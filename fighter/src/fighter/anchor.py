"""Anchored fine tuning: keep the weights a fighter's own play leans on close to where they started.

Opt in, read by uhc_train.train_fight after the start model is loaded:
  UHC_ANCHOR=<importance .pt>  the map of tools/importance.py (its "fisher" entry: per parameter diagonal Fisher
                               information of the start model over its own panel play, every head masked as in play)
  UHC_ANCHOR_MODE=ewc|lr|both  ewc: Elastic Weight Consolidation, the loss gets
                               lambda/2 * sum_i F_i (theta_i - theta*_i)^2, added as its gradient in a parameter hook.
                               Because F is the per decision Fisher, the term is about lambda times the mean KL
                               between the start policy and the current one on the start model's own play.
                               lr: every optimiser step of parameter i is scaled by 1 / (1 + c * F_i / mean F), so
                               conserved weights move slowly and the rest at the full rate (Adam would cancel a plain
                               gradient scale, so the step itself is scaled).
  UHC_EWC=<lambda>             default 20
  UHC_LR_C=<c>                 default 10
Nothing changes without UHC_ANCHOR. Only parameters in the map (the policy path) are anchored, the value layers
train freely.
"""

from __future__ import annotations

import json
import os

import torch


class Anchor:
    def __init__(self, model, path: str, mode: str = "ewc", lam: float = 20.0, c: float = 10.0) -> None:
        self.mode = mode
        self.lam = float(lam)
        self.c = float(c)
        imp = torch.load(path, map_location="cpu")
        fisher = imp["fisher"]
        # theta* is the model the map was made from (or UHC_ANCHOR_START), never the chunk a resumed run starts from
        from stable_baselines3.common.save_util import load_from_zip_file

        start = os.environ.get("UHC_ANCHOR_START", "").strip() or imp["model"]
        _data, saved, _vars = load_from_zip_file(start, device="cpu")
        stars = saved["policy"]
        self.start = start
        self.params = {}
        dev = next(model.policy.parameters()).device
        named = dict(model.policy.named_parameters())
        total = sum(float(f.sum()) for f in fisher.values())
        count = sum(f.numel() for f in fisher.values())
        mean_f = total / max(count, 1)
        self.mean_f = mean_f
        for name, f in fisher.items():
            if name not in named:
                raise KeyError(f"importance map names {name!r}, not a policy parameter")
            p = named[name]
            entry = {"p": p, "star": stars[name].to(dev, p.dtype).clone(), "F": f.to(dev, p.dtype)}
            if mode in ("lr", "both"):
                entry["scale"] = 1.0 / (1.0 + self.c * entry["F"] / mean_f)
            self.params[name] = entry
        self.hooks = []
        if mode in ("ewc", "both"):
            for e in self.params.values():
                self.hooks.append(e["p"].register_hook(self._ewc_hook(e)))
        if mode in ("lr", "both"):
            opt = model.policy.optimizer
            self.hooks.append(opt.register_step_pre_hook(self._pre))
            self.hooks.append(opt.register_step_post_hook(self._post))
        self._before = None

    def _ewc_hook(self, e):
        lam = self.lam

        def hook(grad):
            return grad + lam * e["F"] * (e["p"].detach() - e["star"])

        return hook

    def _pre(self, opt, args, kwargs):
        self._before = {n: e["p"].detach().clone() for n, e in self.params.items()}

    def _post(self, opt, args, kwargs):
        if self._before is None:
            return
        with torch.no_grad():
            for n, e in self.params.items():
                old = self._before[n]
                e["p"].copy_(old + (e["p"] - old) * e["scale"])
        self._before = None

    def report(self) -> dict:
        """The anchor term now: 1/2 sum F (theta - theta*)^2 (about the mean KL to the start policy) and the drift."""
        with torch.no_grad():
            quad = sum(float((e["F"] * (e["p"] - e["star"]) ** 2).sum()) for e in self.params.values())
            drift = sum(float(((e["p"] - e["star"]) ** 2).sum()) for e in self.params.values()) ** 0.5
        return {"anchor_start": self.start, "anchor_mode": self.mode, "ewc_lambda": self.lam, "lr_c": self.c, "half_F_dtheta2": 0.5 * quad,
                "l2_drift": drift}


def from_env(model):
    path = os.environ.get("UHC_ANCHOR", "").strip()
    if not path:
        return None
    anchor = Anchor(model, path, os.environ.get("UHC_ANCHOR_MODE", "ewc"),
                    float(os.environ.get("UHC_EWC", "20") or 20), float(os.environ.get("UHC_LR_C", "10") or 10))
    print(json.dumps({"anchor": path, **anchor.report()}), flush=True)
    return anchor
