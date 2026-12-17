"""The UHC fighter against the axe fighter, with the UHC kit taken apart piece by piece.

The goal this answers is a plain one. The UHC network can place blocks, eat, throw a pearl,
drop a web and pour a bucket. The axe network cannot, because its action space has no item
head at all. So the UHC fighter should beat it, and it should keep beating it when the items
that make it comfortable are removed one at a time.

The two networks read different observations, 247 inputs against 130, so they could not share
a seat until now. They can because the UHC layout starts with the axe layout. `uhc_obs.layout`
reports the shared slice as the first `obs.shared_dim()` columns, and both builders take a seat
argument, so seat 1 can be read exactly as the axe network was trained to read it while seat 0
is read as the UHC network expects.

The axe seat gets no items in any case here. It could not press them, and leaving them in the
inventory would only change the item counters the UHC network sees for its enemy.

Run it as

    uv run python -m fighter.cross_match --model ~/uhc-ladder/s2/model/fight.zip
        --axe ~/pipeline/jobs/axe-arena-evolve-4/work/run/members/g02-03/fighter/policy.npz
        --rounds 200

and add --control to put masked random play in the UHC seat instead of the network, which is
the check that the axe network really is playing and not just standing in the shared slice.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import items as I
from .combat import RoundRules
from .evaluate import HELD_OUT_SEED, wilson_interval
from .obs import build_masks, build_obs
from .policy import NumpyPolicy
from .uhc import UhcKitRules, UhcVecEnv, uhc_sim_config
from .uhc_drills import flat_base

# Both seats wear diamond armour and carry a shield, and a short round between two competent
# fighters ends in a draw rather than a knockout. A probe at 1200 ticks drew 32 rounds out of 32
# while the axe seat was plainly ahead on damage, so the round runs as long as a trained one.
MATCH_TICKS = 2400
# Every item type the kit can deal, so one name can ban the lot.
ALL_ITEMS = tuple(code for code, _low, _high in UhcKitRules.counts)

# What the UHC seat is allowed to carry. The axe seat carries nothing in all of them.
CASES: dict[str, tuple[int, ...]] = {
    "full kit": (),
    "no apples": (I.GOLDEN_APPLE,),
    "no blocks": (I.BLOCK,),
    "no pearls or rod": (I.PEARL, I.ROD),
    "no webs or buckets": (I.COBWEB, I.WATER_BUCKET, I.LAVA_BUCKET),
    "no items at all": ALL_ITEMS,
}


def match_rules(banned: tuple[int, ...]) -> UhcKitRules:
    """Full gear, full armour and a complete kit except for the banned codes."""
    return UhcKitRules(
        drop_rate=0.0, full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0, banned=banned
    )


class AxeMatchEnv(UhcVecEnv):
    """A UHC round whose opponent seat is driven by an axe network that has no items.

    Seat 1 is read through the axe observation builder and clipped the way the trainer clips
    the learner view, so the network sees the inputs it was trained on. Its item code is
    always nothing, which is no restriction, as it has no item head to ask with.
    """

    def __init__(self, *args, axe: NumpyPolicy, axe_seed: int = 0, **kwargs):
        self.axe = axe
        self.axe_rng = np.random.default_rng(axe_seed)
        super().__init__(*args, **kwargs)
        # The health of both seats as the round ended, kept because a draw heavy match needs a
        # continuous number to track. A win rate stuck at zero says nothing about getting closer.
        self.end_hp = np.zeros((self.num_envs, 2))

    def _terminal(self) -> tuple[np.ndarray, np.ndarray]:
        ko, timeout = super()._terminal()
        done = ko | timeout
        if done.any():
            self.end_hp[done] = self.sim.hp[done]
        return ko, timeout

    def _on_reset(self, mask: np.ndarray) -> None:
        super()._on_reset(mask)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return
        self.sim.items.count[idx, 1] = 0
        self.sim.items.rod_left[idx, 1] = 0

    def _opponent_actions(self) -> np.ndarray:
        sim = self.sim
        codes = np.zeros(sim.n, dtype=np.int64)
        if self.axe is None:
            # A named scripted opponent instead of a network, which is how the public bots and
            # our own hand written fighters take the seat. They have no item head either.
            return self.hands.apply(1, self.pool.act(sim, 1).copy(), codes)
        obs = np.clip(build_obs(sim, 1, self.max_ticks), -5.0, 5.0)
        masks = build_masks(sim, 1)
        base = self.axe.act(obs, masks, self.axe_rng)
        return self.hands.apply(1, base, codes)


def match_env(
    axe: NumpyPolicy | None,
    n: int = 16,
    seed: int = HELD_OUT_SEED,
    banned: tuple[int, ...] = (),
    max_ticks: int = MATCH_TICKS,
    base=None,
    scripted: str | None = None,
    experts=None,
    scripts: bool = False,
) -> AxeMatchEnv:
    """A flat floor round, the opponent in seat 1, no low health apple for either side.

    `experts` and `scripts` have to be here because a fighter is only itself through the layers it
    trained with. A network trained with the melee slot owning its yaw, pitch, attack, weapon, sprint,
    forward and use inside 4.5 blocks has never had to make those decisions, and asking it to fight
    without them measures something else. Left at their defaults this builds exactly the match the
    earlier numbers were taken on.
    """
    rounds = RoundRules(no_damage_ticks=max_ticks // 2, limit_ticks=max_ticks, overtime_ticks=max_ticks)
    env = AxeMatchEnv(
        n,
        axe=axe,
        axe_seed=seed + 7,
        base=base if base is not None else flat_base(),
        rules=match_rules(banned),
        sim_config=uhc_sim_config(),
        max_ticks=max_ticks,
        round_rules=rounds,
        seed=seed,
        opponent_eats=False,
        experts=experts,
        scripts=scripts,
    )
    if scripted is not None:
        env.pool.set_mix({scripted: 1.0})
    return env


def _uhc_actor(path: str, deterministic: bool = True):
    """Load a saved UHC network and return the action function for the learner seat."""
    from sb3_contrib import MaskablePPO

    from .uhc_train import model_actor

    return model_actor(MaskablePPO.load(path, device="cpu"), deterministic=deterministic)


def _expert_paths(text: str | None) -> dict | None:
    """Turn a slot=source argument into the mapping the environment wants."""
    if not text:
        return None
    out = {}
    for part in text.split(","):
        name, _, source = part.partition("=")
        if not name or not source:
            raise ValueError(f"expected slot=source in --experts, got {part!r}")
        out[name.strip()] = os.path.expanduser(source.strip())
    return out


def _random_actor(env):
    """Masked random play in the UHC seat, the control the axe network should crush."""
    from .uhc_checks import sample_masked

    return sample_masked(env.action_masks(), env.kit_rng)


def play(act, axe: NumpyPolicy | None, rounds: int, n: int, seed: int, banned: tuple[int, ...],
         scripted: str | None = None, experts=None, scripts: bool = False) -> dict:
    """Play one case to completion and return the UHC seat's record."""
    env = match_env(axe, n=n, seed=seed, banned=banned, scripted=scripted,
                    experts=experts, scripts=scripts)
    wins = losses = draws = 0
    presses = 0
    margins: list[float] = []
    ticks: list[int] = []
    started = time.monotonic()
    try:
        env.reset()
        guard = (rounds // n + 4) * MATCH_TICKS
        for _ in range(guard):
            _obs, _reward, _done, infos = env.step(act(env))
            presses += int(env.hands.pressed[:, 0].sum())
            for row, info in enumerate(infos):
                if "outcome" not in info:
                    continue
                outcome = info["outcome"]
                wins += outcome > 0
                losses += outcome < 0
                draws += outcome == 0
                margins.append(float(env.end_hp[row, 0] - env.end_hp[row, 1]))
                ticks.append(int(info["episode"]["l"]))
            if wins + losses + draws >= rounds:
                break
    finally:
        env.close()
    games = wins + losses + draws
    low, high = wilson_interval(wins, games)
    return {
        "games": games,
        "wins": int(wins),
        "losses": int(losses),
        "draws": int(draws),
        "win_rate": round(wins / games, 4) if games else 0.0,
        "low": round(low, 4),
        "high": round(high, 4),
        "decisive_win_rate": round(wins / (wins + losses), 4) if wins + losses else 0.0,
        "hp_margin": round(float(np.mean(margins)), 3) if margins else 0.0,
        "hp_margin_error": round(float(np.std(margins) / max(np.sqrt(len(margins)), 1.0)), 3),
        "round_ticks": round(float(np.mean(ticks)), 1) if ticks else 0.0,
        "item_presses_per_round": round(presses / games, 2) if games else 0.0,
        "seconds": round(time.monotonic() - started, 1),
    }


def run(
    model: str | None,
    axe_path: str | None,
    rounds: int = 200,
    n: int = 16,
    seed: int = HELD_OUT_SEED,
    cases: tuple[str, ...] | None = None,
    scripted: str | None = None,
    experts=None,
    scripts: bool = False,
) -> dict:
    """Play every named case and return the table.

    `experts` and `scripts` decide which layers the UHC seat is served through, and they have to match
    what it trained with. The first re-measurement of this requirement was taken without the melee slot,
    on a network trained with it, and read as a collapse from 100 per cent of decided rounds to 20.
    """
    axe = None if axe_path is None else NumpyPolicy.load(os.path.expanduser(axe_path))
    act = _random_actor if model is None else _uhc_actor(os.path.expanduser(model))
    names = cases if cases is not None else tuple(CASES)
    out = {
        "uhc_seat": "masked random" if model is None else os.path.expanduser(model),
        "opponent_seat": scripted if axe_path is None else os.path.expanduser(axe_path),
        "rounds_per_case": rounds,
        "max_ticks": MATCH_TICKS,
        # Which layers the UHC seat was served through, because a network trained with a slot and
        # tested without it is being asked to do something it never had to learn.
        "uhc_experts": experts or {},
        "uhc_scripts": bool(scripts),
        "cases": {},
    }
    for name in names:
        out["cases"][name] = play(act, axe, rounds, n, seed, CASES[name], scripted=scripted,
                                  experts=experts, scripts=scripts)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="the UHC network against the axe network")
    parser.add_argument("--model", help="a saved UHC network for seat 0")
    parser.add_argument("--axe", help="an axe policy npz for seat 1")
    parser.add_argument("--scripted", help="a scripted opponent name for seat 1 instead of a network")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=HELD_OUT_SEED)
    parser.add_argument("--case", action="append", help="limit to these cases, repeatable")
    parser.add_argument("--control", action="store_true", help="masked random in the UHC seat")
    parser.add_argument("--experts", default=None,
                        help="slot=source pairs for the UHC seat, where a source may be the word scripted")
    parser.add_argument("--scripts", action="store_true", help="the scripted survival layer in the UHC seat")
    parser.add_argument("--out", help="write the table here as well as to standard output")
    args = parser.parse_args()
    if not args.control and not args.model:
        parser.error("give --model, or --control for the random baseline")
    if bool(args.axe) == bool(args.scripted):
        parser.error("give exactly one of --axe and --scripted for seat 1")
    table = run(
        None if args.control else args.model,
        args.axe,
        rounds=args.rounds,
        n=args.envs,
        seed=args.seed,
        cases=tuple(args.case) if args.case else None,
        scripted=args.scripted,
        experts=_expert_paths(args.experts),
        scripts=args.scripts,
    )
    text = json.dumps(table, indent=2)
    print(text)
    if args.out:
        with open(os.path.expanduser(args.out), "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
