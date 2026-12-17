"""Per fight statistics for UHC rounds, and the reward labels the farm watcher needs.

Stage 8 of docs/train-your-own-fighter.md asks for 1 row a fight, a chance count and a
taken count for every technique, the fight split into an opening, a middle and an end, and
no column that cannot change a decision. `column_decisions` names the decision behind every
column, and a row carries exactly those columns.

A chance is a decision where the technique was available. Taken is the press that starts it
while the chance is open. Landed is the result the technique is meant to produce, which for a
pearl, a rod pull or a water bucket arrives several decisions after the press, so landed is
counted when it happens rather than only inside an open chance. A raw press count cannot say
whether the fighter picks its moments, and the ratio of taken to chances is what answers that.

Stage 9 needs every point of UHC reward labelled before `farmwatch.py` can read it. The shared
fight reward of `env.py` labels its own terms. The item press, healing and hazard terms that
`uhc.py` adds on top are labelled here from a snapshot taken before each step, so the ledger
explains the whole reward instead of dropping most of it into `other`. Reading is all this
module does. No reward, action or weight changes here.

the 8 techniques were too thin for UHC, where lava, water, webs, blocks, apples, the bow, the
crossbow, towers and walls all decide rounds. `uhc_moves.MoveTracker` adds the move list of
uhc-techniques.md for both seats (the other player's columns carry a `their_` prefix), the fighter's
answers to the other player's moves, and the stuck, aim, cover and eating totals. Its columns follow
the same chance, taken and landed rule and each names its decision in `uhc_moves.move_columns`.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import actions as A
from . import constants as C
from . import items as I
from .opponents import OpponentPool
from .uhc import UHC_MAX_TICKS, UhcKitRules, uhc_sim_config
from .uhc_moves import MoveTracker, move_columns
from .uhc_obs import KIT_ITEMS, UHC_INTERFACE
from .uhc_opponents import UhcLadderEnv
from .world.kernel import BaseWorld

LOW_HEALTH = 10.0
PEARL_GAP = 16.0        # over half the 24 to 28 block gap a UHC round opens with, so a real crossing
PILLAR_GAP = 6.0        # close enough that climbing out of reach is worth the blocks
ROD_SETUP_TICKS = 20    # a hit this soon after a reel was set up by that reel
FLUSH_ROWS = 256

PHASES = ("open", "mid", "end")
PHASE_NAMES = {"open": "opening", "mid": "middle", "end": "end"}
TRACED = ("damage_dealt", "damage_taken", "hazard_damage", "healed", "item_presses", "hits")
TECHNIQUES = (
    "eat_low",
    "fire_out",
    "water_clutch",
    "lava_escape",
    "web_escape",
    "pearl_cross",
    "rod_pull",
    "block_pillar",
)
TECHNIQUE_NOTES = {
    "eat_low": "eating a golden apple at low health",
    "fire_out": "putting out fire with a water bucket",
    "water_clutch": "landing a water bucket under a fall",
    "lava_escape": "climbing out of lava",
    "web_escape": "getting out of a cobweb",
    "pearl_cross": "crossing a gap with a pearl",
    "rod_pull": "a rod pull that sets up a hit",
    "block_pillar": "pillaring up on placed blocks",
}
USE_ITEMS = {
    "use_golden_apple": I.GOLDEN_APPLE,
    "use_water_bucket": I.WATER_BUCKET,
    "use_lava_bucket": I.LAVA_BUCKET,
    "use_empty_bucket": I.EMPTY_BUCKET,
    "use_cobweb": I.COBWEB,
    "use_block": I.BLOCK,
    "use_pearl": I.PEARL,
    "use_rod": I.ROD,
}
TOTALS = (
    "damage_dealt",
    "damage_taken",
    "hazard_damage",
    "healed",
    "hits",
    "swings",
    "crits",
    "apples_eaten",
    "lava_decisions",
    "web_decisions",
    "burning_decisions",
    *USE_ITEMS,
)
DURABILITY = ("axe_used", "shield_used", "bow_used", "rod_used", "armor_used")

PLAIN_DECISIONS = {
    "fight": "which fight to replay when a number in this row looks wrong",
    "arena": "which arena to replay when a number in this row looks wrong",
    "opponent": "the weight this opponent gets in the training mix",
    "outcome": "whether this version is worth keeping",
    "timeout": "the timeout margin weight and the round limit",
    "ticks": "the round limit and the no damage limit",
    "kit_items": "the item drop rates of UhcKitRules",
    "kit_gear": "the gear drop rate of UhcKitRules",
    "first_hit": "whether the opening of a round needs a drill of its own",
    "damage_dealt": "the damage dealt weight of the reward",
    "damage_taken": "the damage taken weight of the reward",
    "hits": "the weak swing penalty",
    "swings": "the weak swing penalty",
    "crits": "the crit bonus",
    "healed": "the heal weight of the reward",
    "apples_eaten": "how many apples the kit should carry",
    "hazard_damage": "the environment damage weight of the reward",
    "lava_decisions": "the lava hazard weight",
    "web_decisions": "the web hazard weight",
    "burning_decisions": "the burning hazard weight",
    "use_golden_apple": "the item press penalty and how many apples the kit should carry",
    "use_water_bucket": "the item press penalty and whether the water drills pay off in a fight",
    "use_lava_bucket": "whether the hazard weights pay the fighter to pour lava on itself",
    "use_empty_bucket": "whether a place and scoop loop is being run for the item press term",
    "use_cobweb": "the web hazard weight and whether cobwebs earn their kit slot",
    "use_block": "the item press penalty and whether the block pillar drill transfers",
    "use_pearl": "whether pearls earn their kit slot",
    "use_rod": "the item press penalty and whether the rod pull drill transfers",
    "axe_used": "whether axe durability belongs in the inputs",
    "shield_used": "whether shield durability belongs in the inputs",
    "bow_used": "whether the bow earns its kit slot",
    "rod_used": "whether the fighter burns the rod it needs later",
    "armor_used": "whether armor durability belongs in the inputs",
}
TRACED_DECISIONS = {
    "damage_dealt": "the damage dealt weight of the reward",
    "damage_taken": "the damage taken weight of the reward",
    "hazard_damage": "the environment damage weight of the reward",
    "healed": "the heal weight of the reward",
    "item_presses": "the item press penalty",
    "hits": "the weak swing penalty",
    "decisions": "how to read the other numbers of this phase as rates",
}


def column_decisions() -> dict[str, str]:
    """Return the decision every column of a fight row could change."""
    out = dict(PLAIN_DECISIONS)
    for name, note in TECHNIQUE_NOTES.items():
        out[f"{name}_chances"] = f"how much {note} matters, from how often a round offers it"
        out[f"{name}_taken"] = f"whether the drill for {note} needs more training"
        out[f"{name}_landed"] = f"whether {note} works in a fight or only in its drill"
    for phase in PHASES:
        for name, note in TRACED_DECISIONS.items():
            out[f"{phase}_{name}"] = f"{note}, read over the {PHASE_NAMES[phase]} of a fight"
    out.update(move_columns())
    return out


class FightStats:
    """Counters of the running fight of every arena, closed into 1 row when it ends.

    The traced numbers are kept per decision so a finished fight can be cut into 3 equal
    phases from its real length. A fight longer than `cap` decisions, which the default round
    rules do not allow, folds its tail into the last decision of the end phase.
    """

    def __init__(self, n: int, cap: int):
        self.n = n
        self.cap = cap
        self.trace = np.zeros((n, cap, len(TRACED)))
        self.at = np.zeros(n, dtype=np.int64)
        self.ticks = np.zeros(n, dtype=np.int64)
        self.totals = {name: np.zeros(n) for name in TOTALS}
        self.counts = {f"{t}_{k}": np.zeros(n) for t in TECHNIQUES for k in ("chances", "taken", "landed")}
        self.first_hit = np.zeros(n, dtype=np.int64)
        self.kit_items = np.zeros(n, dtype=np.int64)
        self.kit_gear = np.zeros(n, dtype=np.int64)
        self.durability_start = np.zeros((n, len(DURABILITY)))
        self.durability_now = np.zeros((n, len(DURABILITY)))
        self.rod_window = np.full(n, -1, dtype=np.int64)
        self.pillar_from = np.full(n, np.inf)
        self.chances: dict[str, np.ndarray] = {}
        self.taken: dict[str, np.ndarray] = {}
        self.before_state: dict[str, np.ndarray] = {}
        self.moves = MoveTracker(n)

    @staticmethod
    def durability(env) -> np.ndarray:
        """Return what is left of the axe, shield, bow, rod and armor of every fighter."""
        combat = env.sim.combat
        return np.stack(
            [
                combat.weapon_left[:, 0, C.AXE].astype(float),
                combat.shield_left[:, 0].astype(float),
                combat.bow_left[:, 0].astype(float),
                env.sim.items.rod_left[:, 0].astype(float),
                combat.armor_left[:, 0].sum(axis=1).astype(float),
            ],
            axis=1,
        )

    @staticmethod
    def gear_held(env) -> np.ndarray:
        """Return how many of the sword, axe, bow and shield a fighter was dealt."""
        combat = env.sim.combat
        return (
            (combat.weapon_damage[:, 0, C.SWORD] != I.FIST_DAMAGE).astype(np.int64)
            + (combat.weapon_left[:, 0, C.AXE] > 0).astype(np.int64)
            + combat.has_bow[:, 0].astype(np.int64)
            + combat.has_shield[:, 0].astype(np.int64)
        )

    def start(self, env, idx: np.ndarray) -> None:
        """Clear the counters of the named arenas and record the kit of their fresh fight."""
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0:
            return
        for arena in idx.tolist():
            self.trace[arena, : int(self.at[arena])] = 0.0
        self.at[idx] = 0
        self.ticks[idx] = 0
        for values in self.totals.values():
            values[idx] = 0.0
        for values in self.counts.values():
            values[idx] = 0.0
        self.first_hit[idx] = 0
        self.rod_window[idx] = -1
        self.pillar_from[idx] = np.inf
        counts = env.sim.items.count[:, 0, :]
        self.kit_items[idx] = (counts[np.ix_(idx, list(KIT_ITEMS))] > 0).sum(axis=1)
        self.kit_gear[idx] = self.gear_held(env)[idx]
        left = self.durability(env)
        self.durability_start[idx] = left[idx]
        self.durability_now[idx] = left[idx]
        self.moves.start(env, idx)

    def before(self, env) -> None:
        """Count the chances this decision offered and the ones the fighter took.

        Both are read before the step, from the state of the round and the input of this
        decision, which `UhcHands.apply` has already turned into item and key presses.
        """
        sim = env.sim
        items = sim.items
        combat = sim.combat
        base = np.asarray(env._actions, dtype=np.int64)
        gap = np.hypot(sim.pos[:, 1, 0] - sim.pos[:, 0, 0], sim.pos[:, 1, 2] - sim.pos[:, 0, 2])
        pressed = env.hands.pressed[:, 0].copy()
        wanted = items.input[:, 0].copy()
        count = items.count[:, 0, :].copy()
        hooked = items.hook_on[:, 0] & (items.hook_state[:, 0] == I.HOOK_ON_PLAYER)
        moved = (
            (base[:, A.FORWARD] != A.NEUTRAL_FORWARD)
            | (base[:, A.STRAFE] != A.NEUTRAL_STRAFE)
            | (base[:, A.JUMP] != 0)
        )

        def press(code: int) -> np.ndarray:
            return pressed & (wanted == code)

        self.chances = {
            "eat_low": (sim.hp[:, 0] < LOW_HEALTH) & (count[:, I.GOLDEN_APPLE] > 0) & (combat.absorption[:, 0] <= 0.0),
            "fire_out": (combat.fire[:, 0] > 0) & (count[:, I.WATER_BUCKET] > 0),
            "water_clutch": (
                ~sim.on_ground[:, 0]
                & (sim.vel[:, 0, 1] < 0.0)
                & (combat.fall_distance[:, 0] >= C.SAFE_FALL)
                & ~combat.in_water[:, 0]
                & (count[:, I.WATER_BUCKET] > 0)
            ),
            "lava_escape": combat.in_lava[:, 0].copy(),
            "web_escape": combat.in_web[:, 0].copy(),
            "pearl_cross": (
                (count[:, I.PEARL] > 0)
                & ~items.pearl_on[:, 0]
                & (items.pearl_cooldown[:, 0] == 0)
                & (gap >= PEARL_GAP)
            ),
            "rod_pull": (count[:, I.ROD] > 0) & (items.rod_left[:, 0] > 0) & ~items.hook_on[:, 0] & (gap <= I.HOOK_RANGE),
            "block_pillar": (count[:, I.BLOCK] > 0) & (gap <= PILLAR_GAP),
        }
        self.taken = {
            "eat_low": press(I.GOLDEN_APPLE),
            "fire_out": press(I.WATER_BUCKET),
            "water_clutch": press(I.WATER_BUCKET),
            "lava_escape": moved,
            "web_escape": moved,
            "pearl_cross": press(I.PEARL),
            "rod_pull": press(I.ROD) & ~items.hook_on[:, 0],
            "block_pillar": press(I.BLOCK) & ~sim.on_ground[:, 0],
        }
        for name in TECHNIQUES:
            chance = self.chances[name]
            self.counts[f"{name}_chances"] += chance
            self.counts[f"{name}_taken"] += chance & self.taken[name]
        self.before_state = {
            "hp": sim.hp[:, 0].copy(),
            "count": count,
            "fire": combat.fire[:, 0].copy(),
            "in_lava": combat.in_lava[:, 0].copy(),
            "in_web": combat.in_web[:, 0].copy(),
            "pearl_on": items.pearl_on[:, 0].copy(),
            "hooked": hooked,
            "y": sim.pos[:, 0, 1].copy(),
            "pressed": pressed,
        }
        self.moves.before(env, self.first_hit != 0)

    def after(self, env, ev: dict[str, np.ndarray], lost: np.ndarray, healed: np.ndarray) -> None:
        """Add this decision to the counters and the phase trace, after the step."""
        sim = env.sim
        items = sim.items
        combat = sim.combat
        was = self.before_state
        rows = np.arange(self.n)
        hits = ev["hits"][:, 0] > 0
        taken_hits = ev["hits"][:, 1] > 0
        apples = np.maximum(was["count"][:, I.GOLDEN_APPLE] - items.count[:, 0, I.GOLDEN_APPLE], 0.0)

        reeled = was["hooked"] & ~items.hook_on[:, 0]
        self.rod_window[reeled] = sim.ticks[reeled] + ROD_SETUP_TICKS
        rod_landed = hits & (sim.ticks <= self.rod_window)
        self.rod_window[rod_landed] = -1
        fresh_pillar = self.taken["block_pillar"] & self.chances["block_pillar"] & ~np.isfinite(self.pillar_from)
        self.pillar_from[fresh_pillar] = np.floor(was["y"][fresh_pillar])
        grounded = sim.on_ground[:, 0]
        pillar_landed = grounded & np.isfinite(self.pillar_from) & (np.floor(sim.pos[:, 0, 1]) > self.pillar_from)
        self.pillar_from[grounded] = np.inf

        landed = {
            "eat_low": self.chances["eat_low"] & (apples > 0.0),
            "fire_out": (was["fire"] > 0) & (combat.fire[:, 0] <= 0),
            "water_clutch": self.chances["water_clutch"] & (grounded | combat.in_water[:, 0]) & (lost <= 0.0),
            "lava_escape": was["in_lava"] & grounded & ~combat.in_lava[:, 0],
            "web_escape": was["in_web"] & ~combat.in_web[:, 0],
            "pearl_cross": was["pearl_on"] & ~items.pearl_on[:, 0] & (sim.hp[:, 0] > 0.0),
            "rod_pull": rod_landed,
            "block_pillar": pillar_landed,
        }
        for name in TECHNIQUES:
            self.counts[f"{name}_landed"] += landed[name]

        presses = was["pressed"].astype(float)
        add = {
            "damage_dealt": ev["damage_dealt"][:, 0],
            "damage_taken": ev["damage_taken"][:, 0],
            "hazard_damage": lost,
            "healed": healed,
            "hits": hits.astype(float),
            "swings": ev["swings"][:, 0],
            "crits": ev["crits"][:, 0],
            "apples_eaten": apples,
            "lava_decisions": combat.in_lava[:, 0].astype(float),
            "web_decisions": combat.in_web[:, 0].astype(float),
            "burning_decisions": (combat.fire[:, 0] > 0).astype(float),
        }
        for name, code in USE_ITEMS.items():
            add[name] = (was["pressed"] & (items.input[:, 0] == code)).astype(float)
        for name, value in add.items():
            self.totals[name] += value
        add["item_presses"] = presses   # traced by phase only, since the use columns already total it

        first = self.first_hit == 0   # 1 when the fighter lands first, -1 when it is hit first
        self.first_hit[first & hits] = 1
        self.first_hit[first & ~hits & taken_hits] = -1

        slot = np.minimum(self.at, self.cap - 1)
        self.trace[rows, slot] += np.stack([add[name] for name in TRACED], axis=1)
        self.at = np.minimum(self.at + 1, self.cap)
        self.ticks[:] = sim.ticks
        self.durability_now[:] = self.durability(env)
        self.moves.after(env, ev)

    def take(self, arena: int) -> dict | None:
        """Return the numbers of the fight that just ended in 1 arena, or None if it had none."""
        length = int(self.at[arena])
        if length == 0:
            return None
        row: dict = {
            "ticks": int(self.ticks[arena]),
            "kit_items": int(self.kit_items[arena]),
            "kit_gear": int(self.kit_gear[arena]),
            "first_hit": int(self.first_hit[arena]),
        }
        for name, values in self.totals.items():
            row[name] = round(float(values[arena]), 4)
        for name, values in self.counts.items():
            row[name] = int(values[arena])
        used = self.durability_start[arena] - self.durability_now[arena]
        for name, value in zip(DURABILITY, used):
            row[name] = round(float(value), 4)
        for phase, part in zip(PHASES, np.array_split(self.trace[arena, :length], len(PHASES))):
            row[f"{phase}_decisions"] = int(len(part))
            for name, value in zip(TRACED, part.sum(axis=0)):
                row[f"{phase}_{name}"] = round(float(value), 4)
        row.update(self.moves.take(arena))
        return row


class _OnceAim:
    """`sim.aim_hits` for 1 unchanged state: the first call per reach does the work, later calls get a copy."""

    def __init__(self, sim):
        self.work = type(sim).aim_hits.__get__(sim)
        self.seen: dict = {}

    def __call__(self, reach: float = C.ATTACK_REACH) -> np.ndarray:
        hits = self.seen.get(reach)
        if hits is None:
            hits = self.seen[reach] = self.work(reach)
        return hits.copy()


class UhcFightEnv(UhcLadderEnv):
    """A UHC fight that labels every reward term and closes 1 statistics row a fight.

    The labels let the ledger of `farmwatch.py` explain the whole reward of a UHC round,
    the item press, healing and hazard terms included, so a watcher can see which term a
    run is being paid by. The statistics are the stage 8 table. Neither changes a reward.

    The healing, hazard and item press terms stay outside `goal_terms` on purpose. Winning
    a round and the health traded are the goal, and every term that pays for a habit is a
    shaping term the watcher has to be free to flag.
    """

    def __init__(self, *args, track: bool = True, rows: str | Path | None = None, keep: int = 256, **kwargs):
        self._seen: dict = {}
        self._pending: dict[int, dict] = {}
        self._fights = 0
        super().__init__(*args, **kwargs)
        rules = self.round_rules
        limit = max(rules.limit_ticks, rules.overtime_ticks) if rules is not None else self.max_ticks
        cap = int(round(limit * self.sim.cfg.decisions_per_second / C.TICKS_PER_SECOND)) + 2
        self.stats = FightStats(self.num_envs, cap) if track else None
        if self.stats is not None:
            # Who placed a block, a web or a fluid is not kept by the world, so its cell changing calls are
            # wrapped to log it. Only the tracked environment does this, a replay or a probe stays untouched.
            self.stats.moves.attach(self.sim)
        self.fight_rows: deque = deque(maxlen=keep)
        self.rows_path = Path(rows) if rows is not None else None
        self._buffer: list[dict] = []
        if self.stats is not None:
            self.stats.start(self, np.arange(self.num_envs))

    @property
    def fights(self) -> int:
        """Return how many fights have been closed into a row in this run."""
        return self._fights

    def _hazard_parts(self) -> dict[str, np.ndarray]:
        """Return the lava, burning and web pieces of the hazard potential of `uhc.py`."""
        cfg = self.uhc_reward
        combat = self.sim.combat
        return {
            "lava": -cfg.lava * combat.in_lava[:, 0],
            "burning": -cfg.burning * (combat.fire[:, 0] > 0),
            "web": -cfg.web * combat.in_web[:, 0],
        }

    def _before_step(self) -> None:
        if self.stats is None:
            self._before_step_inner()
            return
        # `UhcVecEnv._before_step` and the move chances both want `sim.aim_hits()` of the same state, and it is
        # the dearest call of a decision (a ray per seat through the world). It is worked out once here and handed
        # to both, then the class method is back in place before the simulator moves.
        sim = self.sim
        sim.aim_hits = _OnceAim(sim)
        try:
            self._before_step_inner()
        finally:
            del sim.aim_hits

    def _before_step_inner(self) -> None:
        super()._before_step()
        self._seen = {
            "lost_seen": self._lost_seen.copy(),
            "hp_seen": self._hp_seen.copy(),
            "debt": self._debt.copy(),
            "hazard": self._hazard_parts(),
        }
        if self.stats is not None:
            self.stats.before(self)

    def _hazard_and_heal(self, ev: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the hazard damage, the health regained and the healing the reward credits.

        These are the same numbers `UhcVecEnv._reward` works from, rebuilt from the snapshot
        taken before the step so they can be named without touching the reward itself.
        """
        was = self._seen
        lost = self.sim.combat.environment_damage[:, 0] - was["lost_seen"]
        taken = ev["damage_taken"][:, 0] + lost
        healed = np.maximum(self.sim.hp[:, 0] - was["hp_seen"] + taken, 0.0)
        credit = np.minimum(healed, was["debt"] + taken)
        return lost, healed, credit

    def _behaviour(self, actions: np.ndarray, ev: dict[str, np.ndarray]) -> tuple[dict, dict]:
        counts, edges = super()._behaviour(actions, ev)
        sim = self.sim
        items = sim.items
        combat = sim.combat
        lost, healed, _credit = self._hazard_and_heal(ev)
        pressed = self.hands.pressed[:, 0]
        wanted = items.input[:, 0]
        buckets = (wanted == I.WATER_BUCKET) | (wanted == I.LAVA_BUCKET) | (wanted == I.EMPTY_BUCKET)
        counts.update(
            item_presses=pressed,
            apple_presses=pressed & (wanted == I.GOLDEN_APPLE),
            bucket_presses=pressed & buckets,
            web_presses=pressed & (wanted == I.COBWEB),
            block_presses=pressed & (wanted == I.BLOCK),
            pearl_presses=pressed & (wanted == I.PEARL),
            rod_presses=pressed & (wanted == I.ROD),
            hazard_damage=lost,
        )
        edges.update(
            in_lava=combat.in_lava[:, 0],
            in_web=combat.in_web[:, 0],
            burning=combat.fire[:, 0] > 0,
            eating=items.use_ticks[:, 0] > 0,
            hook_out=items.hook_on[:, 0],
            pearl_in_flight=items.pearl_on[:, 0],
        )
        if self.stats is not None:
            self.stats.after(self, ev, lost, healed)
        return counts, edges

    def _reward(self, ev: dict[str, np.ndarray], actions: np.ndarray) -> np.ndarray:
        reward = super()._reward(ev, actions)
        cfg = self.uhc_reward
        lost, _healed, credit = self._hazard_and_heal(ev)
        after = self._hazard_parts()
        terms = {
            "environment_damage": -cfg.environment_damage * lost / C.MAX_HEALTH,
            "heal": cfg.heal * credit / C.MAX_HEALTH,
            "item_press": -cfg.item_press * self.hands.pressed[:, 0],
        }
        for name, value in after.items():
            terms[name] = value - self._seen["hazard"][name]
        # The contact terms are taken as the environment worked them out rather than worked out
        # again here, because `_contact_now` marks the round's first hit as spent and running it
        # twice would pay for it twice.
        terms.update(getattr(self, "contact_terms", {}))
        self.reward_terms.update(terms)
        return reward

    def _on_reset(self, mask: np.ndarray) -> None:
        stats = self.__dict__.get("stats")
        idx = np.flatnonzero(mask)
        if stats is not None:
            for arena in idx.tolist():
                numbers = stats.take(arena)
                if numbers is not None:
                    self._pending[arena] = numbers
        super()._on_reset(mask)
        if stats is not None:
            stats.start(self, idx)

    def reset(self) -> np.ndarray:
        obs = super().reset()
        self._pending.clear()
        if self.stats is not None:
            self.stats.start(self, np.arange(self.num_envs))
        return obs

    def step_wait(self):
        obs, reward, done, infos = super().step_wait()
        if self.stats is None or not self._pending:
            return obs, reward, done, infos
        for arena, info in enumerate(infos):
            numbers = self._pending.pop(arena, None)
            if numbers is None or "outcome" not in info:
                continue
            row = {
                "fight": self._fights,
                "arena": arena,
                "opponent": info["opponent"],
                "outcome": int(info["outcome"]),
                "timeout": bool(info["TimeLimit.truncated"]),
                **numbers,
            }
            self._fights += 1
            info["fight_stats"] = row
            self.fight_rows.append(row)
            if self.rows_path is not None:
                self._buffer.append(row)
        if len(self._buffer) >= FLUSH_ROWS:
            self.flush_rows()
        return obs, reward, done, infos

    def flush_rows(self) -> int:
        """Append the rows gathered since the last call to the fights file and return how many."""
        rows, self._buffer = self._buffer, []
        if self.rows_path is None or not rows:
            return 0
        self.rows_path.parent.mkdir(parents=True, exist_ok=True)
        with self.rows_path.open("a") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        return len(rows)

    def close(self) -> None:
        self.flush_rows()
        super().close()


def fight_env(
    n_envs: int,
    mix: dict[str, float],
    seed: int = 7,
    max_ticks: int = UHC_MAX_TICKS,
    world_cache: str | None = None,
    base: BaseWorld | None = None,
    rules: UhcKitRules | None = None,
    track: bool = True,
    rows: str | Path | None = None,
    uhc_reward=None,
    scripts: bool = False,
    experts=None,
    reward=None,
    sim_changes: dict | None = None,
) -> UhcFightEnv:
    """Build UHC fight arenas with labelled reward terms and, unless `track` is off, statistics.

    `reward` reprices the shared terms. It exists because the ledger of a trained fighter showed the
    outcome is a rounding error in what it is paid: over 125 rounds against the scripted mineflayer
    fighter, winning was worth 0.048 a round while strafing near the other body paid 0.792 and holding
    the shield up paid 1.168. A policy that stands close, blocks, chips and never finishes is not timid
    under that reward, it is correct, so the price of a win is a thing that has to be testable.
    """
    # The pool is given the UHC interface, not the shared one it defaults to. It only matters for the
    # league seat: `_act_league` asks `self.interface` for the observation and the masks it hands a past
    # version of the fighter, and the default `SHARED` interface is the axe layout at 130 inputs where the
    # UHC network needs 247. With the default a league arena would feed the wrong inputs to the right
    # network, which is the quiet kind of wrong. Nothing else in the pool reads the interface, so this is
    # harmless when no league is in the mix.
    pool = OpponentPool(n_envs, seed=seed + 1, max_ticks=max_ticks, interface=UHC_INTERFACE)
    pool.set_mix(mix)
    return UhcFightEnv(
        n_envs,
        pool,
        base,
        rules or UhcKitRules(),
        # sim_changes: how a round opens, e.g. {"spawn_min": 24, "spawn_max": 24, "face_noise_deg": 180}
        # from uhc_opponents.SCENARIO_SETUP, so the hazard scenarios start the way the live round did
        uhc_sim_config(**(sim_changes or {})),
        reward=reward,
        max_ticks=max_ticks,
        seed=seed,
        world_cache=world_cache,
        track=track,
        rows=rows,
        uhc_reward=uhc_reward,
        scripts=scripts,
        experts=experts,
    )


def replay_fights(
    mix: dict[str, float],
    max_ticks: int = UHC_MAX_TICKS,
    world_cache: str | None = None,
    base: BaseWorld | None = None,
    rules: UhcKitRules | None = None,
) -> Callable[[int, int], UhcFightEnv]:
    """Return the `make_env(n, seed)` the watcher replays a suspected loop on.

    Fresh arenas with the same kits, opponents and world as the run, with the statistics
    table off, because a scripted replay is not a fight of the version being trained.
    """

    def make(n: int, seed: int) -> UhcFightEnv:
        return fight_env(n, mix, seed=seed, max_ticks=max_ticks, world_cache=world_cache, base=base, rules=rules, track=False)

    return make


__all__ = [
    "DURABILITY",
    "FightStats",
    "PHASES",
    "TECHNIQUES",
    "TOTALS",
    "TRACED",
    "UhcFightEnv",
    "column_decisions",
    "fight_env",
    "replay_fights",
]
