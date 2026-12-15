"""Proves combatsim.training.fast.FastSimVecEnv equal to SimVecEnv on every opponent.

    python -m combatsim.training.fasttest [--steps N] [--arenas N] [--variant-steps N] [--only NAME,...] [--passes P,...] [--out FILE]

For every opponent (scripted levels 0 to 10, every zombie, python self play with a seeded random opponent policy) it
builds SimVecEnv and FastSimVecEnv with the same seed and kwargs, feeds both the same seeded random actions sampled
under the reference's action masks, and compares every step: obs, rewards, dones, every info key (value, type and key
order), the masks, and the world's pos, health and counters. The default pass uses 64 arenas on obstacles, then one pass
each with flat terrain, with every kit on (kits=[]), with a strategy set (Variant A1) and with the extra term weights
on. Run it with every MCSIM_ flag off and again under MCSIM_SIM_V2=1. Exit code 1 on any difference.
"""

import argparse
import math
import os
import sys
import time

import numpy as np

from ..constants import LEVEL_NAMES, ZOMBIE_NAMES
from ..opponent import BLOCKER, PERSON
from .env import SimVecEnv
from .fast import FastSimVecEnv
from .reward import EXTRA_TERMS, TIMEOUT_CHARGE
from .strategies import Variant

MEMORY_NAMES = {6: "switcher", 7: "rhythm turtle", 8: "healer", PERSON: "person", BLOCKER: "blocker"}
OPPONENTS = ([("scripted", lvl, LEVEL_NAMES[lvl] if lvl < len(LEVEL_NAMES) else MEMORY_NAMES[lvl]) for lvl in range(11)]
             + [("zombie", z, ZOMBIE_NAMES[z]) for z in ZOMBIE_NAMES]
             + [("python", 3, "self-play")])
# every extra term on, so ExtraTracker's whole body runs (reward.py EXTRA_TERMS, all 0 by default)
EXTRA_WEIGHTS = {"chaser_timeout": -3.0, "chaser_dealt": 0.5, "engage": -0.01, "mob_ranged_dealt": 0.5, "mob_space_dealt": 0.5}
assert set(EXTRA_WEIGHTS) == set(EXTRA_TERMS)
PASSES = {"default": {}, "flat": dict(terrain="flat"), "kits": dict(kits=[]), "strategy": dict(strategy=Variant("A1")),
          "extra": dict(weights=EXTRA_WEIGHTS),
          # the timeout charge: the extra terms keyed on the brute and the blocker, their timeouts not truncated
          "switch_keys": dict(weights={**EXTRA_WEIGHTS, "switch_keys": 1.0, "chaser_timeout": TIMEOUT_CHARGE})}


def build(cls, kind, detail, arenas, seed, extra, max_steps=1200):
    kwargs = dict(arenas=arenas, seed=seed, max_steps=max_steps, **extra)
    if kind == "scripted":
        kwargs.update(opponent="scripted", level=detail)
    elif kind == "zombie":
        kwargs.update(opponent="zombie", zombie=detail)
    else:
        kwargs.update(opponent="python", level=detail)
    env = cls(**kwargs)
    if kind == "python":
        prng = np.random.default_rng(seed + 1)
        nvec = env.nvec

        def policy(obs):
            return list(prng.integers(0, nvec, size=(len(obs), len(nvec))))

        env.set_opponent("python", level=detail, policy=policy)
    return env


def masked_actions(rng, masks, nvec):
    """One random action per arena among the options the mask allows."""
    offsets = np.concatenate([[0], np.cumsum(nvec)[:-1]])
    cols = []
    for o, n in zip(offsets, nvec):
        allowed = masks[:, o:o + n]
        cols.append(np.argmax(rng.random(allowed.shape) * allowed, axis=1))
    return np.stack(cols, axis=1)


def diff(a, b):
    """The largest absolute difference between two info values, nested lists, tuples, dicts and arrays included, inf
    on a type, length, key or key order mismatch."""
    if type(a) is not type(b):
        return math.inf
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return math.inf
        return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0
    if a is None or isinstance(a, (bool, str)):
        return 0.0 if a == b else math.inf
    if isinstance(a, (int, float)):
        return abs(a - b)
    if isinstance(a, dict):
        if list(a) != list(b):
            return math.inf
        return max((diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return math.inf
        return max((diff(x, y) for x, y in zip(a, b)), default=0.0)
    return 0.0 if a == b else math.inf


class Stats:
    def __init__(self):
        self.max = {"obs": 0.0, "rewards": 0.0, "dones": 0.0, "masks": 0.0, "pos": 0.0, "health": 0.0, "counters": 0.0,
                    "infos": 0.0}
        self.info_keys = {}
        self.key_order = 0
        self.steps = 0
        self.rounds = 0

    def note(self, name, value):
        self.max[name] = max(self.max[name], float(value))

    def ok(self):
        return all(v == 0.0 for v in self.max.values()) and self.key_order == 0


def compare(old, new, rng, steps, stats):
    nvec = old.nvec
    for _ in range(steps):
        m1, m2 = old.action_masks(), new.action_masks()
        stats.note("masks", (m1 != m2).sum())
        actions = masked_actions(rng, m1, nvec)
        o1, r1, d1, i1 = old.step(actions)
        o2, r2, d2, i2 = new.step(actions.copy())
        stats.note("obs", np.abs(o1.astype(np.float64) - o2.astype(np.float64)).max())
        if r1.dtype != r2.dtype or r1.shape != r2.shape:
            stats.note("rewards", math.inf)
        else:
            stats.note("rewards", np.abs(r1.astype(np.float64) - r2.astype(np.float64)).max())
        stats.note("dones", (d1 != d2).sum())
        stats.rounds += int(d1.sum())
        w1, w2 = old.world, new.world
        stats.note("pos", np.abs(w1.pos - w2.pos).max())
        stats.note("health", np.abs(w1.health - w2.health).max())
        stats.note("counters", (w1.steps != w2.steps).sum() + (w1.ticks != w2.ticks).sum() + (w1.decisions != w2.decisions).sum()
                   + (w1.enemy_still != w2.enemy_still).sum() + (w1.max_enemy_still != w2.max_enemy_still).sum())
        for a, b in zip(i1, i2):
            if list(a) != list(b):
                stats.key_order += 1
            for k in set(a) | set(b):
                if k not in a or k not in b:
                    d = math.inf
                else:
                    d = diff(a[k], b[k])
                if d > stats.info_keys.get(k, 0.0):
                    stats.info_keys[k] = d
                stats.note("infos", d)
        stats.steps += 1


def fmt(x):
    if x == math.inf:
        return "MISMATCH"
    return "0" if x == 0 else f"{x:.3g}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=300, help="steps of the default pass per opponent")
    ap.add_argument("--variant-steps", type=int, default=130, help="steps of each other pass (flat, kits, strategy, extra)")
    ap.add_argument("--arenas", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=120, help="the longest round in steps (the environment default is 1200)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="", help="comma separated opponent names to run (default all)")
    ap.add_argument("--passes", default=",".join(PASSES), help="comma separated pass names")
    ap.add_argument("--out", default="", help="write the table to this markdown file too")
    args = ap.parse_args(argv)
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    passes = [p for p in args.passes.split(",") if p]
    flags = ",".join(sorted(k for k, v in os.environ.items() if k.startswith("MCSIM_") and v == "1")) or "none"
    rows = []
    all_ok = True
    t_start = time.time()
    for kind, detail, name in OPPONENTS:
        if only and name not in only and str(detail) not in only:
            continue
        stats = Stats()
        t0 = time.time()
        for p in passes:
            extra = PASSES[p]
            if p == "extra" and kind != "zombie":
                pass  # the mob terms pay nothing without a mob, engage still runs, the pass is kept
            old = build(SimVecEnv, kind, detail, args.arenas, args.seed, extra, args.max_steps)
            new = build(FastSimVecEnv, kind, detail, args.arenas, args.seed, extra, args.max_steps)
            old.reset()
            new.reset()
            rng = np.random.default_rng(args.seed + 7)
            compare(old, new, rng, args.steps if p == "default" else args.variant_steps, stats)
        worst_key = max(stats.info_keys, key=stats.info_keys.get) if stats.info_keys else ""
        worst = stats.info_keys.get(worst_key, 0.0)
        ok = stats.ok()
        all_ok &= ok
        rows.append((name, stats.steps, stats.rounds, fmt(stats.max["obs"]), fmt(stats.max["rewards"]), fmt(stats.max["dones"]),
                     fmt(stats.max["masks"]), fmt(stats.max["pos"]), fmt(stats.max["health"]), fmt(stats.max["counters"]),
                     (fmt(worst) + (f" ({worst_key})" if worst else "")), str(stats.key_order), "pass" if ok else "FAIL",
                     f"{time.time() - t0:.0f}"))
        print(f"{name}: {'pass' if ok else 'FAIL'} after {stats.steps} steps, {stats.rounds} rounds "
              f"(worst info diff {fmt(worst)} {worst_key}), {time.time() - t0:.0f} s", flush=True)
    head = (f"fasttest: arenas={args.arenas} passes={','.join(passes)} steps={args.steps} variant_steps={args.variant_steps} "
            f"max_steps={args.max_steps} "
            f"flags={flags} seed={args.seed} total {time.time() - t_start:.0f} s, {'ALL PASS' if all_ok else 'FAILURES'}")
    table = ["| opponent | steps | rounds | obs | rewards | dones | masks | pos | health | counters | infos (worst key) | key order | result | s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    table += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    text = head + "\n\n" + "\n".join(table) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
