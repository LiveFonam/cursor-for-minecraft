"""The UHC fighter network, with its own branches for body state and seen blocks.

(research rank 1 and 3): the 12 action heads go through one fused masked
categorical (`FusedMaskedMultiCategorical`) instead of sb3_contrib's 12 per head distribution objects, which made
the GPU slower than the CPU. The same log probabilities and entropies, so saved models are unchanged: the policy
class stays sb3_contrib's `MaskableActorCriticPolicy` and only its `action_dist` object is swapped after building or
loading (`install_fused`). `UhcPPO` runs the PPO update on the GPU when there is one, can act on a CPU copy of the
policy while batches are small, and gives the update its own thread count on the CPU.
"""

from __future__ import annotations

import copy
import os

import gymnasium as gym
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.distributions import MaskableDistribution
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from .uhc_obs import layout

# Threads the PPO update uses while it runs on the CPU (the environment and acting stay on their own budget).
UPDATE_THREADS = int(os.environ.get("UHC_UPDATE_THREADS", "4"))
# UHC_FUSED=0 keeps sb3_contrib's per head distribution and torch's argument checks (A/B runs against the old learner).
FUSED = os.environ.get("UHC_FUSED", "1") != "0"

# torch checks every distribution's arguments by default, which costs about 14 per cent of acting (research, M2).
# The fused head builds no torch distribution, this covers anything else.
if FUSED:
    torch.distributions.Distribution.set_default_validate_args(False)

SHARED_UNITS = (384, 256)
BODY_UNITS = (128, 96)
WORLD_UNITS = (192, 128)
MERGE_UNITS = 512
POLICY_UNITS = (384, 256)
VALUE_UNITS = (512, 256)


def _branch(size: int, units: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in units:
        layers += [nn.Linear(size, width), nn.ReLU()]
        size = width
    return nn.Sequential(*layers)


class UhcExtractor(BaseFeaturesExtractor):
    """Encodes shared inputs, body state and seen blocks apart, then merges them."""

    def __init__(self, observation_space: gym.spaces.Box, history_dim: int = 0):
        super().__init__(observation_space, MERGE_UNITS)
        parts = layout()
        self.shared_slice = parts["shared"]
        self.body_slice = parts["body"]
        self.world_slice = parts["world"]
        # (view_delay.py): the other player's history inputs sit after the 247 and feed the shared branch's
        # first layer next to the 130 shared inputs, so a network widened with zero weights there acts as before.
        self.history_dim = int(history_dim)
        self.history_slice = slice(self.world_slice.stop, self.world_slice.stop + self.history_dim)
        shared_in = self.shared_slice.stop - self.shared_slice.start + self.history_dim
        self.shared = _branch(shared_in, SHARED_UNITS)
        self.body = _branch(self.body_slice.stop - self.body_slice.start, BODY_UNITS)
        self.world = _branch(self.world_slice.stop - self.world_slice.start, WORLD_UNITS)
        joined = SHARED_UNITS[-1] + BODY_UNITS[-1] + WORLD_UNITS[-1]
        self.merge = nn.Sequential(nn.Linear(joined, MERGE_UNITS), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        shared = obs[:, self.shared_slice]
        if self.history_dim:
            shared = torch.cat([shared, obs[:, self.history_slice]], dim=1)
        return self.merge(
            torch.cat(
                [
                    self.shared(shared),
                    self.body(obs[:, self.body_slice]),
                    self.world(obs[:, self.world_slice]),
                ],
                dim=1,
            )
        )


def uhc_policy_kwargs(wide: float = 1.0, history_dim: int = 0) -> dict:
    """Return the network settings of the UHC fighter, with every hidden layer scaled by wide."""
    scale = lambda units: [max(16, int(round(u * wide))) for u in units]
    kwargs = {
        "features_extractor_class": UhcExtractor,
        "net_arch": {"pi": scale(POLICY_UNITS), "vf": scale(VALUE_UNITS)},
        "activation_fn": nn.ReLU,
    }
    if history_dim:
        kwargs["features_extractor_kwargs"] = {"history_dim": int(history_dim)}
    return kwargs


class FusedMaskedMultiCategorical(MaskableDistribution):
    """sb3_contrib's MaskableMultiCategoricalDistribution in a few batched tensor operations.

    The flat logits of all heads are gathered into a (batch, heads, widest head) grid, the pad cells and the masked
    choices get the same -1e8 logit sb3_contrib gives a masked choice, and one log_softmax over the last axis gives
    every head's log probabilities at once. Log probabilities, entropies, samples and modes follow sb3_contrib's
    definitions (a masked choice adds nothing to the entropy), so the loss is the same up to float rounding.
    """

    HUGE_NEG = -1e8

    def __init__(self, action_dims):
        super().__init__()
        self.action_dims = [int(d) for d in action_dims]
        self.flat = sum(self.action_dims)
        heads, widest = len(self.action_dims), max(self.action_dims)
        index = torch.full((heads, widest), self.flat, dtype=torch.long)
        start = 0
        for h, size in enumerate(self.action_dims):
            index[h, :size] = torch.arange(start, start + size)
            start += size
        self._index_cpu = index
        self._on: dict = {}
        self._logits = None
        self.logp = None
        self.keep = None

    def _tables(self, device):
        tables = self._on.get(device)
        if tables is None:
            index = self._index_cpu.to(device)
            tables = (index, index < self.flat)
            self._on[device] = tables
        return tables

    def proba_distribution_net(self, latent_dim: int) -> nn.Module:
        return nn.Linear(latent_dim, self.flat)

    def proba_distribution(self, action_logits: torch.Tensor):
        self._logits = action_logits.view(-1, self.flat)
        self._apply(None)
        return self

    def apply_masking(self, masks) -> None:
        self._apply(masks)

    def _apply(self, masks) -> None:
        logits = self._logits
        index, valid = self._tables(logits.device)
        grid = torch.cat([logits, logits.new_zeros(logits.shape[0], 1)], dim=1)[:, index]
        if masks is None:
            keep = valid.expand(grid.shape)
        else:
            m = torch.as_tensor(masks, dtype=torch.bool, device=logits.device).reshape(-1, self.flat)
            keep = torch.cat([m, m.new_zeros(m.shape[0], 1)], dim=1)[:, index]
        grid = torch.where(keep, grid, torch.tensor(self.HUGE_NEG, dtype=grid.dtype, device=grid.device))
        self.keep = keep
        self.logp = torch.log_softmax(grid, dim=-1)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        actions = actions.reshape(-1, len(self.action_dims)).long()
        return self.logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(dim=1)

    def entropy(self) -> torch.Tensor:
        p_log_p = torch.where(self.keep, self.logp.exp() * self.logp, torch.zeros((), device=self.logp.device))
        return -p_log_p.sum(dim=(1, 2))

    def sample(self) -> torch.Tensor:
        b, h, w = self.logp.shape
        return torch.multinomial(self.logp.exp().reshape(b * h, w), 1).reshape(b, h)

    def mode(self) -> torch.Tensor:
        return self.logp.argmax(dim=-1)

    def actions_from_params(self, action_logits: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits: torch.Tensor):
        actions = self.actions_from_params(action_logits)
        return actions, self.log_prob(actions)


def install_fused(model):
    """Give a masked PPO model's policy the fused multi head distribution. Nothing saved changes."""
    dist = getattr(model.policy, "action_dist", None)
    dims = getattr(dist, "action_dims", None)
    if dims is not None and not isinstance(dist, FusedMaskedMultiCategorical):
        model.policy.action_dist = FusedMaskedMultiCategorical(dims)
    acting = getattr(model, "_act_policy", None)
    if acting is not None and not isinstance(acting.action_dist, FusedMaskedMultiCategorical):
        acting.action_dist = FusedMaskedMultiCategorical(acting.action_dist.action_dims)
    return model


def pick_device(device: str | None) -> str:
    """"auto" (or None) is the GPU when torch sees one, else the CPU."""
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class UhcPPO(MaskablePPO):
    """MaskablePPO with the learner and the actor placed apart.

    The update runs on `device` (the GPU when there is one). `act_device` "cpu" keeps a CPU copy of the policy that
    collects the rollouts (small batches act faster there than through GPU launches), refreshed from the learner
    before every rollout. On the CPU the update runs on UPDATE_THREADS threads and acting keeps the caller's count.
    Saved files are plain MaskablePPO files (the copy is never saved).
    """

    act_device: str | None = None
    _act_policy = None

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "_act_policy", "act_device"]

    def set_act_device(self, act_device: str | None) -> None:
        self.act_device = act_device
        self._act_policy = None
        if act_device is not None and torch.device(act_device) != torch.device(self.device):
            self._act_policy = copy.deepcopy(self.policy).to(act_device)
            install_fused(self)

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps: int, use_masking: bool = True) -> bool:
        if self._act_policy is None:
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps, use_masking)
        self._act_policy.load_state_dict(self.policy.state_dict())
        learner, device = self.policy, self.device
        self.policy, self.device = self._act_policy, torch.device(self.act_device)
        try:
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps, use_masking)
        finally:
            self.policy, self.device = learner, device

    def train(self) -> None:
        if torch.device(self.device).type != "cpu" or UPDATE_THREADS <= 0:
            return super().train()
        before = torch.get_num_threads()
        torch.set_num_threads(UPDATE_THREADS)
        try:
            return super().train()
        finally:
            torch.set_num_threads(before)


def build_uhc_model(env, seed: int = 7, device: str = "cpu", wide: float = 1.0, fused: bool | None = None,
                    act_device: str | None = None, **ppo) -> MaskablePPO:
    """Create a masked PPO model with the UHC network (fused heads unless fused is False)."""
    settings = {
        "learning_rate": 3e-4,
        "n_steps": 256,
        "batch_size": 2048,
        "n_epochs": 4,
        "gamma": 0.995,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
    }
    settings.update(ppo)
    model = UhcPPO(
        "MlpPolicy", env, policy_kwargs=uhc_policy_kwargs(wide), seed=seed, device=pick_device(device), verbose=0,
        **settings
    )
    if FUSED if fused is None else fused:
        install_fused(model)
    model.set_act_device(act_device)
    return model


def load_uhc_model(path, env=None, device: str | None = "auto", act_device: str | None = None,
                   fused: bool | None = None) -> MaskablePPO:
    """Load a saved masked PPO model as UhcPPO on the chosen device, with the fused heads."""
    model = UhcPPO.load(path, env=env, device=pick_device(device))
    if FUSED if fused is None else fused:
        install_fused(model)
    model.set_act_device(act_device)
    return model
