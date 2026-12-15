"""Self play for the UHC fighter: saved versions of the network in the opponent seat.

`uhc_train.FIGHT_MIX` is scripted opponents only, and `uhc_opponents.py` adds the
item rungs to that list, so the best a UHC network can learn from either is how to
beat a script. The axe line stopped being bound by its scripts once it played its
own past versions, and this is that loop for UHC.

3 things make this different from the axe league in `opponents.py`.

1. The snapshot stays a policy. `NumpyPolicy.from_sb3` copies
   `mlp_extractor.policy_net` and nothing else, and `uhc_net.UhcExtractor` puts 3
   branches and a merge in front of that, so a NumpyPolicy copy of a UHC network
   would quietly drop the extractor and play a fighter that never existed. A
   `Snapshot` here holds the policy object itself, in eval mode on the cpu.
2. The opponent seat is driven through `UHC_INTERFACE`, which is the 247 input view
   and the masks with the item head, not the shared axe interface.
3. The item choice goes back through `uhc_opponents.set_item_codes`, the same
   buffer the scripted rungs write, so the environment keeps 1 channel for it.

Self play does not replace the scripted opponents. `SelfPlayPool` draws an opponent
per arena on reset exactly as `OpponentPool` does, and then hands `self_share` of
those arenas to a snapshot instead, weighted by `(1 - learner win rate) ** power`
so the time goes to the versions that beat the learner.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import actions as A
from .combat import RoundRules
from .opponents import MAX_SNAPSHOTS, OpponentPool
from .uhc import UHC_MAX_TICKS, UhcKitRules, uhc_sim_config
from .uhc_obs import UHC_INTERFACE
from .uhc_opponents import UhcLadderEnv, register, set_item_codes

MAX_NETS = MAX_SNAPSHOTS
SELF_SHARE = 0.5
HARD_POWER = 2.0
WEIGHT_FLOOR = 0.05
OBS_CLIP = 5.0


@dataclass
class Snapshot:
    """1 frozen version of the UHC network, kept as its own policy.

    policy: anything with `predict(obs, deterministic=..., action_masks=...)`, which
    is a `MaskableActorCriticPolicy` in eval mode for a real version and a stub in
    the tests.
    steps: the decision count the version was frozen at, for the record only.
    """

    name: str
    policy: object
    steps: int = 0

    def act(self, obs: np.ndarray, masks: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Return 1 full UHC action per row, the item head included."""
        actions, _state = self.policy.predict(obs, deterministic=deterministic, action_masks=masks)
        return np.asarray(actions, dtype=np.int64)


def freeze(model, name: str) -> Snapshot:
    """Return a snapshot of a live model, copied so later training cannot move it.

    The copy goes through the policy's own save and load. `copy.deepcopy` of a live
    policy raises once a backward pass has run, because the module then holds
    tensors that are not graph leaves, so a deepcopy works before the first
    `learn` call and fails after it.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "policy.pt"
        model.policy.save(str(path))
        policy = type(model.policy).load(str(path), device="cpu")
    policy.set_training_mode(False)
    return Snapshot(name=name, policy=policy, steps=int(model.num_timesteps))


def load_snapshot(path: str | Path, name: str | None = None) -> Snapshot:
    """Load a saved UHC run as a snapshot, on the cpu and in eval mode."""
    from sb3_contrib import MaskablePPO

    model = MaskablePPO.load(str(path), device="cpu")
    policy = model.policy
    policy.set_training_mode(False)
    return Snapshot(name=name or Path(path).stem, policy=policy, steps=int(model.num_timesteps))


class SelfPlayPool(OpponentPool):
    """The scripted pool with frozen UHC networks mixed in, 1 opponent per arena.

    The scripted mix is untouched. On every reset the parent draws a scripted
    opponent as usual, and then `self_share` of those arenas are handed to a
    snapshot instead, so turning self play off is 1 number and the scripted rungs
    never leave the curriculum.

    The weight of a snapshot is `(1 - rate) ** power` plus a floor, where rate is
    the learner's win rate against it, which is the rule `_snapshot_probs` uses in
    the axe league. A version that beats the learner is played more often.
    """

    def __init__(
        self,
        n: int,
        seed: int = 0,
        max_ticks: int = UHC_MAX_TICKS,
        self_share: float = SELF_SHARE,
        power: float = HARD_POWER,
        keep: int = MAX_NETS,
        deterministic: bool = False,
    ):
        super().__init__(n, seed=seed, max_ticks=max_ticks, interface=UHC_INTERFACE)
        self.self_share = self_share
        self.power = power
        self.keep = keep
        self.deterministic = deterministic
        self.nets: list[Snapshot] = []
        self.net_of = np.full(n, -1, dtype=np.int64)
        self.net_games = np.zeros(keep)
        self.net_wins = np.zeros(keep)

    def __getstate__(self) -> dict:
        """Leave the frozen policies out of a checkpoint, they are reloaded from runs."""
        state = super().__getstate__()
        state["nets"] = []
        return state

    def net_probs(self) -> np.ndarray:
        """Return the draw weight of each snapshot, highest where the learner loses."""
        count = len(self.nets)
        rate = (self.net_wins[:count] + 1.0) / (self.net_games[:count] + 2.0)
        weight = (1.0 - rate) ** self.power + WEIGHT_FLOOR
        return weight / weight.sum()

    def add(self, snapshot: Snapshot) -> None:
        """Add a frozen version, dropping from the middle once the league is full.

        The oldest version is the only honest check that the fighter has not walked
        in a circle, and the newest is the hardest, so a full league drops the
        second oldest instead of the first.
        """
        if len(self.nets) == self.keep:
            drop = 1
            self.nets.pop(drop)
            for field_name in ("net_games", "net_wins"):
                column = getattr(self, field_name)
                column[drop:-1] = column[drop + 1 :]
                column[-1] = 0.0
            lost = self.net_of == drop
            self.net_of[self.net_of > drop] -= 1
            self.net_of[lost] = -1
            if lost.any():
                self.assign(lost)
        self.nets.append(snapshot)
        self.net_games[len(self.nets) - 1] = 0.0
        self.net_wins[len(self.nets) - 1] = 0.0

    def assign(self, mask: np.ndarray) -> None:
        """Draw a fresh opponent for the selected arenas, snapshots included."""
        super().assign(mask)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return
        self.net_of[idx] = -1
        if not self.nets or self.self_share <= 0.0:
            return
        picks = idx[self.rng.random(len(idx)) < self.self_share]
        if len(picks):
            self.net_of[picks] = self.rng.choice(len(self.nets), size=len(picks), p=self.net_probs())

    def act(self, sim, seat: int) -> np.ndarray:
        """Return 1 action per arena, with the snapshots playing the arenas they hold."""
        out = super().act(sim, seat)
        picked = np.flatnonzero(self.net_of >= 0)
        if len(picked) == 0:
            return out
        obs = np.clip(self.interface.observe(sim, seat, self.max_ticks, picked), -OBS_CLIP, OBS_CLIP)
        masks = self.interface.masks(sim, seat, self.allowed, rows=picked)
        shared = len(A.NVEC)
        chosen = self.net_of[picked]
        for net in np.unique(chosen):
            here = chosen == net
            acted = self.nets[net].act(obs[here], masks[here], self.deterministic)
            rows = picked[here]
            out[rows] = acted[:, :shared]
            set_item_codes(sim, seat, acted[:, shared], rows)
        return out

    def record(self, idx: np.ndarray, won: np.ndarray) -> None:
        """Update the scripted league and the snapshot records of finished rounds."""
        super().record(idx, won)
        for env, result in zip(idx, won):
            net = self.net_of[env]
            if net >= 0:
                self.net_games[net] += 1.0
                self.net_wins[net] += float(result)

    def name_of(self, env: int) -> str:
        """Return the opponent name of 1 arena, with the version name for a snapshot."""
        net = self.net_of[env]
        if net >= 0:
            return f"self:{self.nets[net].name}"
        return super().name_of(env)

    def table(self) -> list[dict]:
        """Return the record against every version, for a run report."""
        return [
            {
                "name": net.name,
                "steps": net.steps,
                "games": int(self.net_games[i]),
                "learner_win_rate": round(float(self.net_wins[i] / max(self.net_games[i], 1.0)), 4),
                "weight": round(float(self.net_probs()[i]), 4),
            }
            for i, net in enumerate(self.nets)
        ]


def selfplay_env(
    n_envs: int,
    mix: dict[str, float] | None = None,
    seed: int = 7,
    max_ticks: int = UHC_MAX_TICKS,
    self_share: float = SELF_SHARE,
    world_cache: str | None = None,
    base=None,
    rules: UhcKitRules | None = None,
    keep: int = MAX_NETS,
) -> UhcLadderEnv:
    """Return full UHC rounds whose opponent seat plays the scripted mix and snapshots.

    The environment is `uhc_opponents.UhcLadderEnv`, which is `UhcVecEnv` with the
    1 line that reads the item code buffer. Once that line is in
    `uhc.py::_opponent_actions` itself, `uhc_stats.UhcFightEnv` carries it too and
    this can build the stats environment instead.
    """
    suggested = register()
    pool = SelfPlayPool(n_envs, seed=seed + 1, max_ticks=max_ticks, self_share=self_share, keep=keep)
    pool.set_mix(mix if mix is not None else suggested)
    return UhcLadderEnv(
        n_envs,
        pool,
        base,
        rules if rules is not None else UhcKitRules(),
        uhc_sim_config(),
        max_ticks=max_ticks,
        round_rules=RoundRules(),
        seed=seed,
        world_cache=world_cache,
    )


@dataclass
class CostRow:
    """What 1 setting of self play costs, measured rather than assumed."""

    label: str
    steps: int
    seconds: float
    steps_per_second: float
    rss_mb: float
    snapshots: int
    extra: dict = field(default_factory=dict)


def _rss_mb() -> float:
    """Return this process's resident memory in megabytes."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1]) / 1024.0
    return 0.0


def measure_cost(
    steps: int = 20_000,
    n_envs: int = 64,
    snapshots: int = 3,
    seed: int = 7,
    world_cache: str | None = None,
    wide: float = 1.0,
) -> dict:
    """Train the same network with self play off and on and report what it cost.

    Both settings run the same environment, the same mix and the same step count,
    so the difference is the opponent forward pass and the memory of the frozen
    policies and nothing else.
    """
    from .uhc_net import build_uhc_model

    rows: list[CostRow] = []
    base_rss = _rss_mb()
    for label, share in (("off", 0.0), ("on", SELF_SHARE)):
        env = selfplay_env(n_envs, seed=seed, self_share=share, world_cache=world_cache)
        model = build_uhc_model(env, seed=seed, wide=wide)
        before = _rss_mb()
        added = 0
        if share > 0.0:
            for i in range(snapshots):
                env.pool.add(freeze(model, f"v{i:04d}"))
                added += 1
        loaded = _rss_mb()
        started = time.monotonic()
        model.learn(steps)
        elapsed = time.monotonic() - started
        rows.append(
            CostRow(
                label=label,
                steps=steps,
                seconds=round(elapsed, 1),
                steps_per_second=round(steps / max(elapsed, 1e-6), 1),
                rss_mb=round(_rss_mb(), 1),
                snapshots=added,
                extra={
                    "rss_before_snapshots_mb": round(before, 1),
                    "rss_after_snapshots_mb": round(loaded, 1),
                    "mb_per_snapshot": round((loaded - before) / added, 2) if added else 0.0,
                    "self_rounds": sum(1 for name, _outcome in env.results if name.startswith("self:")),
                    "rounds": len(env.results),
                },
            )
        )
        env.close()
        del model
    slow, fast = rows[1].steps_per_second, rows[0].steps_per_second
    return {
        "n_envs": n_envs,
        "steps": steps,
        "start_rss_mb": round(base_rss, 1),
        "rows": [row.__dict__ for row in rows],
        "cost": round(1.0 - slow / max(fast, 1e-6), 4),
    }


def train_selfplay(
    steps: int,
    n_envs: int = 64,
    seed: int = 7,
    out: str | None = None,
    world_cache: str | None = None,
    resume: str | None = None,
    save_every: int = 1_000_000,
    snapshot_every: int = 1_000_000,
    wide: float = 1.0,
    self_share: float = SELF_SHARE,
    keep: int = MAX_NETS,
    load: tuple[str, ...] = (),
) -> dict:
    """Train in full UHC rounds against the scripted mix and the fighter's own past.

    Resumable the way `uhc_train.train_fight` is. Every `snapshot_every` decisions
    the live policy is frozen and added to the pool, and `--load` adds saved runs
    at the start so a fresh stream has somebody to play before it has a past.
    """
    from sb3_contrib import MaskablePPO

    from .uhc_net import build_uhc_model

    env = selfplay_env(n_envs, seed=seed, self_share=self_share, world_cache=world_cache, keep=keep)
    for path in load:
        env.pool.add(load_snapshot(path))
    folder = Path(out) if out is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    if resume:
        model = MaskablePPO.load(resume, env=env, device="cpu")
        print(json.dumps({"resumed": str(resume), "steps_so_far": int(model.num_timesteps)}), flush=True)
    else:
        model = build_uhc_model(env, seed=seed, wide=wide)
    if not env.pool.nets:
        env.pool.add(freeze(model, f"v{int(model.num_timesteps):010d}"))
    started = time.monotonic()
    done = 0
    while done < steps:
        chunk = min(save_every, snapshot_every, steps - done)
        model.learn(chunk, reset_num_timesteps=False)
        done += chunk
        if done % snapshot_every == 0:
            env.pool.add(freeze(model, f"v{int(model.num_timesteps):010d}"))
        if folder is not None:
            model.save(folder / "fight.zip")
        print(
            json.dumps(
                {
                    "checkpoint": int(model.num_timesteps),
                    "this_run": done,
                    "win_rate": round(env.win_rate(), 4),
                    "steps_per_second": round(done / max(time.monotonic() - started, 1e-6), 1),
                    "versions": env.pool.table(),
                }
            ),
            flush=True,
        )
    row = {
        "steps": steps,
        "total_steps": int(model.num_timesteps),
        "win_rate": round(env.win_rate(), 4),
        "steps_per_second": round(steps / max(time.monotonic() - started, 1e-6), 1),
        "illegal_items": int(env.hands.illegal_items[0]),
        "illegal_weapons": int(env.hands.illegal_weapons[0]),
        "versions": env.pool.table(),
    }
    if folder is not None:
        model.save(folder / "fight.zip")
    env.close()
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", help="report the cost of self play and stop")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--share", type=float, default=SELF_SHARE, help="share of arenas playing a past version")
    parser.add_argument("--keep", type=int, default=MAX_NETS)
    parser.add_argument("--snapshot-every", type=int, default=1_000_000)
    parser.add_argument("--save-every", type=int, default=1_000_000)
    parser.add_argument("--resume", default=None, help="a fight.zip to continue from, keeping its step count")
    parser.add_argument("--load", default="", help="comma separated saved runs to start the league with")
    parser.add_argument("--wide", type=float, default=1.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--world-cache", default=None)
    parser.add_argument("--snapshots", type=int, default=3, help="how many versions the bench loads")
    args = parser.parse_args()
    from .train import limit_threads

    limit_threads(args.threads)
    if args.bench:
        print(json.dumps(measure_cost(args.steps, args.envs, args.snapshots, args.seed, args.world_cache, args.wide)), flush=True)
        return
    load = tuple(path for path in args.load.split(",") if path)
    print(
        json.dumps(
            train_selfplay(
                args.steps, args.envs, args.seed, args.out, args.world_cache, args.resume,
                args.save_every, args.snapshot_every, args.wide, args.share, args.keep, load,
            )
        ),
        flush=True,
    )


__all__ = [
    "HARD_POWER",
    "MAX_NETS",
    "SELF_SHARE",
    "SelfPlayPool",
    "Snapshot",
    "freeze",
    "load_snapshot",
    "measure_cost",
    "selfplay_env",
    "train_selfplay",
]


if __name__ == "__main__":
    main()
