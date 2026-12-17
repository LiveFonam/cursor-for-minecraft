"""A UHC benchmark ladder: scripted opponents that fight with the kit items.

Stage 4 of docs/train-your-own-fighter.md asks for a ladder that cannot be gamed
by beating 1 easy opponent. `FIGHT_MIX` in `uhc_train.py` plays idle, random,
walker, swinger, strafer and critter, the 6 weakest axe scripts, and not 1 of
them touches a golden apple, a bucket, a cobweb, a pearl or a rod. A fighter
trained on that mix never meets the kit it is supposed to beat.

Every rung here is an existing scripted fighter plus 1 item skill, so the motor
part keeps 1 source of truth. The hard fighter underneath each rung is
`opponents._pvp_fight`, the pearl and rod aim come from `uhc_drills.throw_pitch`
that the drill experts already use, and the press and release pattern of those
experts is kept, because a held use key presses once.

The item head does not ride along with a scripted opponent. `OpponentPool.act`
returns the shared heads only, and `UhcVecEnv._opponent_actions` builds the
opponent's item codes itself. So each rung writes its choice into a buffer on
the simulator and `uhc_item_codes` hands it back. The wiring is 1 line in
`uhc.py::_opponent_actions`:

    codes = uhc_item_codes(sim, 1)

in place of `codes = np.zeros(sim.n, dtype=np.int64)`. `UhcLadderEnv` below is
that same line in a subclass, so the ladder runs without editing `uhc.py`.
`uhc_stats.UhcFightEnv`, the class the trainer builds, inherits that function and
does not override it, so the 1 line covers training as well as this benchmark.

`register()` adds the rungs to `opponents.SCRIPTED` and returns the suggested
training mix, so the trainer also changes 1 line:

    FIGHT_MIX = register()

Nothing registers on import. `plans.arena_stage` and the `--opponent all`
reports read every name in `SCRIPTED`, and these rungs need the UHC item head
and `sim.uhc_hands`, so only a UHC process should register them.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import actions as A
from . import constants as C
from . import items as I
from . import opponents as O
from .evaluate import HELD_OUT_SEED, wilson_interval
from .obs import view_angles, wrap_degrees
from .opponents import OpponentPool, PvpStyle
from .uhc import BLOCK_REACH, OPPONENT_EAT_HEALTH, UhcKitRules, UhcVecEnv, uhc_sim_config
from .uhc_drills import flat_base, throw_pitch
from .uhc_obs import KIT_ITEMS

# Health thresholds. The simulator's own opponent eats at 10, so the plain apple
# rung eats a little earlier than that and the top rung earlier still.
EAT_HEALTH = 12.0
GOOD_EAT_HEALTH = 14.0

SETTLED_DEGREES = 3.0
# A floor cell is a whole block wide, so an aim inside this many degrees lands in
# it from the ranges these rungs place at, and waiting for 3 degrees only wastes
# the attempt.
CELL_DEGREES = 6.0
DOWN_PITCH = 90.0
CLUTCH_DROP = 4.4
# A jump reaches 1.25 blocks, and knockback lifts a body about as far, so a clutch
# waits for a fall that has already run past both. Without this the rungs that
# jump for crits pour water on themselves after every jump and stop swinging.
CLUTCH_FALL = 2.0

# `w_bucket_empty` has no body check, so the pour lands in the cell the fighter
# stands in, the way a player buckets somebody. The near limit keeps the rung's
# own cell out of it and the far limit keeps the look ray inside the 4.5 block
# build reach, since the floor cell sits about 1.8 blocks below the eye.
LAVA_NEAR = 2.0
LAVA_FAR = 3.9
LAVA_LEAD = 0.0
LAVA_GAP = 120
LAVA_WINDOW = 10
POUR_BACK_TICKS = 20

WEB_RANGE = 3.6
# A cobweb has no collision box, so `w_place` allows 1 inside a body and the trap
# goes in the cell the fighter stands in, which is where a player puts it.
WEB_LEAD = 0.0
WEB_GAP = 100
WEB_WINDOW = 10

# `UhcHands.apply` clears the attack charge of a hand that changes item, so every
# item costs a swing. A rung reaches for a web or a bucket only while its charge
# is this low, which is the moment just after it swings, and that is also when a
# player places 1. Measured: a top rung that webbed every 24 ticks instead of
# every 100 lost 11 rounds to 1 against `pearl_runner`, and winning melee needs
# its charge far more than it needs the web.
CHARGE_FREE = 0.35

PEARL_HEALTH = 9.0
PEARL_FLOOR = I.PEARL_DAMAGE + 2.0
PEARL_RANGE = 6.0
PEARL_TRAVEL = 12.0
PEARL_MARGIN = 4.0
PEARL_GAP = 60
PEARL_WINDOW = 16
PEARL_RUN_TICKS = 40

# A hand holding the rod cannot swing, and a pull drags the fighter closer, which
# is what a chaser wants anyway. So the cast stays outside the band where the rung
# could be swinging instead.
ROD_NEAR = 6.0
ROD_FAR = 12.0

# Coarse look steps only. `obs.build_masks` forbids the sub degree steps inside 9
# blocks, and these are the steps every mask allows.
_YAW_COARSE = np.flatnonzero(~A.FINE_YAW)
_PITCH_COARSE = np.flatnonzero(~A.FINE_PITCH)
_PITCH_BIN = 0.5
_PITCH_CACHE: dict[tuple[str, float], float] = {}
# Long before the first tick of any round, so every gate starts open.
_NEVER = -1_000_000


class Attempt:
    """A timed try at 1 item, per arena and seat.

    A rung that holds an item cannot swing, so an attempt that cannot find its
    aim has to end. An open attempt lasts `window` ticks and the next 1 cannot
    start for `gap` ticks, which also stops a rung from emptying its kit in a
    second. A round that restarts reads as ready, since its tick counter drops.
    """

    def __init__(self, n: int, window: int, gap: int) -> None:
        self.window = window
        self.gap = gap
        self.start = np.full((n, 2), _NEVER, dtype=np.int64)
        self.after = np.full((n, 2), _NEVER, dtype=np.int64)

    def open(
        self, now: np.ndarray, rows: np.ndarray, seat: int, allow: np.ndarray, ready: np.ndarray | None = None
    ) -> np.ndarray:
        """Return where an attempt is running, starting 1 wherever it is allowed.

        `allow` is the situation the item is for and it holds an attempt open.
        `ready` is the extra condition for starting a new 1, such as a spent attack
        charge, which is true for a moment and must not end the attempt it began.
        """
        start = self.start[rows, seat]
        restart = now < start
        busy = ~restart & (now < start + self.window)
        fresh = allow & ~busy & (restart | (now >= self.after[rows, seat]))
        if ready is not None:
            fresh = fresh & ready
        picked = rows[fresh]
        self.start[picked, seat] = now[fresh]
        self.after[picked, seat] = now[fresh] + self.gap
        return allow & (busy | fresh)

    def close(self, rows: np.ndarray, seat: int, done: np.ndarray) -> None:
        """End an attempt that landed, so the rung goes back to swinging at once."""
        self.start[rows[done], seat] = _NEVER


class LadderMemory:
    """What a rung remembers between decisions, per arena and seat.

    codes: the item each rung asked for in the last decision, read and cleared by
    `uhc_item_codes`.
    web, pour and pearl: the timed attempts at those 3 items.
    """

    def __init__(self, n: int) -> None:
        self.codes = np.zeros((n, 2), dtype=np.int64)
        self.web = Attempt(n, WEB_WINDOW, WEB_GAP)
        self.pour = Attempt(n, LAVA_WINDOW, LAVA_GAP)
        self.pearl = Attempt(n, PEARL_WINDOW, PEARL_GAP)


def _memory(sim) -> LadderMemory:
    if "uhc_ladder" not in sim.__dict__:
        sim.uhc_ladder = LadderMemory(sim.n)
    return sim.uhc_ladder


def uhc_item_codes(sim, seat: int, rows: np.ndarray | None = None) -> np.ndarray:
    """Return the ladder's item choices for one seat and clear them.

    Call it once per decision, after the pool has acted. An arena whose opponent
    is not a rung reads back `I.NO_ITEM`, which is what the simulator's own
    opponent code uses, so a mixed pool keeps working.
    """
    memory = _memory(sim)
    at = slice(None) if rows is None else np.asarray(rows)
    out = memory.codes[at, seat].copy()
    memory.codes[at, seat] = I.NO_ITEM
    return out


def set_item_codes(sim, seat: int, codes: np.ndarray, rows: np.ndarray | None = None) -> None:
    """Put item choices in the buffer `uhc_item_codes` reads.

    The rungs fill it themselves. This is the way in for anything else that drives
    the opponent seat and has an item head of its own, such as a saved network in
    `uhc_selfplay.py`, so the environment keeps 1 channel for the item code.
    """
    memory = _memory(sim)
    at = slice(None) if rows is None else np.asarray(rows)
    memory.codes[at, seat] = np.asarray(codes, dtype=np.int64)


def _hands(sim):
    """Return the UHC hands of a simulator, which hold the item legality rules."""
    hands = getattr(sim, "uhc_hands", None)
    if hands is None:
        raise AttributeError("the UHC ladder needs a UHC environment, which carries sim.uhc_hands")
    return hands


def _shared(sim, key, build: Callable) -> np.ndarray:
    """`build()`, worked out once per decision of the pool and shared by every rung (`opponents.decision_cache`)."""
    cache = O.decision_cache(sim)
    if cache is None:
        return build()
    value = cache.get(key)
    if value is None:
        value = cache[key] = build()
    return value


def _eyes(sim) -> np.ndarray:
    """`sim.eyes()`, shared within a decision. Callers index it, which copies."""
    return _shared(sim, "eyes", sim.eyes)


def _legal(sim, seat: int, picked: np.ndarray) -> np.ndarray:
    """Return which item choices this seat can make now, from the environment's own rule."""
    return _shared(sim, ("legal_items", seat), lambda: _hands(sim).legal_items(seat))[picked]


def _fresh(sim, seat: int, picked: np.ndarray, code: int) -> np.ndarray:
    """Return where a use key on this item would be a new press rather than a hold.

    `Items.tick` fires a bucket, a pearl, a rod or a block only on the tick its
    input changes, so every rung alternates press and release the way the drill
    experts do.
    """
    return sim.items.input[picked, seat] != code


def _turn(a: np.ndarray, rows: np.ndarray, yaw_error: np.ndarray, pitch_error: np.ndarray) -> None:
    """Point the chosen rows at a turn given in simulator angles, using allowed steps only."""
    a[rows, A.YAW] = _YAW_COARSE[A.nearest_index(A.SIM_YAW_STEP[_YAW_COARSE], yaw_error)]
    a[rows, A.PITCH] = _PITCH_COARSE[A.nearest_index(A.SIM_PITCH_STEP[_PITCH_COARSE], pitch_error)]


def _aim_point(
    sim, seat: int, picked: np.ndarray, a: np.ndarray, want: np.ndarray, point: np.ndarray, tolerance: float = CELL_DEGREES
):
    """Turn the rows that want it toward a world point and return where the view has settled.

    The rows that are aiming also stand still. A rung that keeps walking moves the
    floor cell it is aiming at, so the view chases a target that never stops and
    the whole attempt runs out without a press.
    """
    eye = _eyes(sim)[picked, seat]
    yaw, pitch = view_angles(point - eye)
    yaw_error = wrap_degrees(yaw - sim.yaw[picked, seat])
    pitch_error = pitch - sim.pitch[picked, seat]
    rows = np.flatnonzero(want)
    if len(rows):
        _turn(a, rows, yaw_error[rows], pitch_error[rows])
        a[rows, A.FORWARD] = A.NEUTRAL_FORWARD
        a[rows, A.STRAFE] = A.NEUTRAL_STRAFE
        a[rows, A.SPRINT] = 0
        a[rows, A.JUMP] = 0
    return want & (np.abs(yaw_error) < tolerance) & (np.abs(pitch_error) < tolerance)


def _aim_down(sim, seat: int, picked: np.ndarray, a: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Look straight down on the rows that want it and return where the view has settled."""
    pitch_error = DOWN_PITCH - sim.pitch[picked, seat]
    rows = np.flatnonzero(want)
    if len(rows):
        _turn(a, rows, np.zeros(len(rows)), pitch_error[rows])
    return want & (np.abs(pitch_error) < CELL_DEGREES)


def _pitch_for(kind: str, distance: np.ndarray, rise: float, speed: float, gravity: float, drag: float, first: bool):
    """Return the flattest throw pitch for each distance, cached in half block bins.

    `throw_pitch` walks a whole flight path for every candidate pitch, which is
    fine once per drill but not once per arena per decision, so the answers are
    binned and kept.
    """
    binned = np.round(np.asarray(distance, dtype=float) / _PITCH_BIN) * _PITCH_BIN
    out = np.zeros(len(binned))
    for value in np.unique(binned):
        key = (kind, float(value))
        if key not in _PITCH_CACHE:
            _PITCH_CACHE[key] = throw_pitch(max(float(value), 0.5), rise, speed, gravity, drag, first)
        out[binned == value] = _PITCH_CACHE[key]
    return out


def _pearl_pitch(distance: np.ndarray) -> np.ndarray:
    """Return the pearl pitch that lands on the ground at each distance."""
    return _pitch_for(
        "pearl", distance, -(C.EYE_HEIGHT - I.THROW_DROP), I.PEARL_SPEED, I.PEARL_GRAVITY, I.PEARL_DRAG, True
    )


def _rod_pitch(distance: np.ndarray) -> np.ndarray:
    """Return the rod pitch that drops the hook on a body at each distance."""
    return _pitch_for(
        "rod",
        np.maximum(np.asarray(distance, dtype=float) - I.ROD_START, 0.5),
        C.PLAYER_HEIGHT / 2.0 - C.EYE_HEIGHT,
        I.ROD_BASE_SPEED + I.ROD_EXTRA_SPEED,
        I.ROD_GRAVITY,
        I.ROD_DRAG,
        False,
    )


def _ground_gap(sim, seat: int, picked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return which eyes have a block under them inside the build reach, and how far down it is."""
    if sim.world is None:
        return np.zeros(len(picked), dtype=bool), np.full(len(picked), np.inf)
    eye = sim.eyes()[:, seat : seat + 1].copy()
    down = np.zeros_like(eye)
    down[:, :, 1] = -1.0
    hit, _cell, _face, dist = sim.world.ray_block_many(eye, down, BLOCK_REACH)
    return hit[picked, 0], dist[picked, 0]


def _charge(sim, seat: int, picked: np.ndarray) -> np.ndarray:
    """Return how far each swing has recharged, from 0 to 1, as the hard scripts read it."""
    period = C.TICKS_PER_SECOND / sim.combat.attack_speed()[picked, seat]
    return np.clip((sim.attack_ticks[picked, seat] + 0.5) / period, 0.0, 1.0)


def _enemy(sim, seat: int, picked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the known enemy position and the flat distance to it, as the hard scripts read them."""
    cache = O.decision_cache(sim)
    if cache is None:
        known = sim.perception.known_position(seat, picked)
        gap = known - sim.pos[picked, seat]
        return known, np.hypot(gap[:, 0], gap[:, 2])
    key = ("enemy", seat)
    if key not in cache:
        known = np.array(sim.perception.known_position(seat, slice(None)), copy=True)
        gap = known - sim.pos[:, seat]
        cache[key] = (known, np.hypot(gap[:, 0], gap[:, 2]))
    known, distance = cache[key]
    return known[picked], distance[picked]


def _floor_cell(sim, seat: int, picked: np.ndarray, known: np.ndarray, lead: float) -> np.ndarray:
    """Return a point just inside the floor block `lead` blocks in front of the enemy.

    The lead runs back along the line toward this seat, and the point sits a little
    under the block's top face, so a look ray meets that face and the item lands in
    the open cell above it. A lead of 0 means the cell the enemy is standing in,
    which both a cobweb and a bucket are allowed to fill.
    """
    here = sim.pos[picked, seat]
    gap = here - known
    flat = np.maximum(np.hypot(gap[:, 0], gap[:, 2]), 1e-6)
    point = known.copy()
    point[:, 0] = np.floor(known[:, 0] + gap[:, 0] / flat * lead) + 0.5
    point[:, 2] = np.floor(known[:, 2] + gap[:, 2] / flat * lead) + 0.5
    point[:, 1] = np.floor(known[:, 1]) - 0.1
    return point


def _eating(sim, seat: int, picked: np.ndarray, legal: np.ndarray, health: float) -> np.ndarray:
    """Return where this seat should hold a golden apple.

    A bite takes 32 ticks of an unbroken hold, so a started bite carries on until
    the absorption lands, and a seat that already has absorption or regeneration
    does not open a second apple.
    """
    combat = sim.combat
    fed = (combat.absorption[picked, seat] > 0.0) | (combat.effect_time[picked, seat, I.REGENERATION] > 0)
    started = sim.items.use_ticks[picked, seat] > 0
    hurt = sim.hp[picked, seat] <= health
    return legal[:, I.GOLDEN_APPLE] & ((hurt & ~fed) | started)


def _hold_back(a: np.ndarray, rows: np.ndarray, distance: np.ndarray, close: float = 5.0) -> None:
    """Back away without sprinting, which is how a rung buys the time an apple needs."""
    if not len(rows):
        return
    a[rows, A.FORWARD] = np.where(distance[rows] < close, A.KEY_BACK, A.NEUTRAL_FORWARD)
    a[rows, A.SPRINT] = 0
    a[rows, A.JUMP] = 0


def _finish(sim, seat: int, picked: np.ndarray, a: np.ndarray, codes: np.ndarray, press: np.ndarray) -> np.ndarray:
    """Record the held items and hold the use key only where the rung means to press.

    `UhcHands.apply` clears the attack and the weapon choice of a hand that holds
    an item, so a rung that wants to swing asks for no item that decision. The use
    key of the fighter underneath is dropped on every decision that holds an item,
    since its shield press would fire that item the moment it reached the hand.

    The weapon choice is checked against `UhcHands.legal_weapons` as well. The
    shared mask under `_pvp_fight` reads `combat.weapons_held`, which is the kit
    type's static table, so it offers the axe even in a round whose random draw
    took the axe away, and an axe script would then reach for a weapon it does not
    have. The sword slot doubles as the bare hand and is always allowed.
    """
    rows = np.arange(len(picked))
    chosen = A.WEAPON_CHOICES[a[:, A.WEAPON]]
    weapons = _shared(sim, ("legal_weapons", seat), lambda: _hands(sim).legal_weapons(seat))[picked]
    bad = (chosen >= 0) & ~weapons[rows, np.maximum(chosen, 0)]
    a[bad, A.WEAPON] = A.WEAPON_ACTION[C.SWORD]
    a[codes != I.NO_ITEM, A.USE] = 0
    a[press, A.USE] = 1
    a[codes != I.NO_ITEM, A.ATTACK] = 0
    _memory(sim).codes[picked, seat] = codes
    return a


def _rows_of(sim, rows: np.ndarray | None) -> np.ndarray:
    return np.arange(sim.n) if rows is None else np.asarray(rows)


APPLE_STYLE = PvpStyle(noise=1.5, stop=2.4, back=1.3, swing_delay=1, guard="between", axe_shields=True)
BUCKET_STYLE = PvpStyle(noise=1.6, stop=2.6, back=1.6, guard="between", axe_shields=True)
WEB_STYLE = PvpStyle(noise=1.5, stop=2.4, back=1.3, strafe_chance=0.5, guard="between", axe_shields=True)
PEARL_STYLE = PvpStyle(noise=1.4, stop=2.4, back=1.3, swing_delay=1, strafe_chance=0.5, guard="between", axe_shields=True)
ROD_STYLE = PvpStyle(noise=1.4, stop=2.4, back=1.2, strafe_chance=0.5, crit_chance=0.4, guard="between", axe_shields=True)
# Measured, not guessed. Against `apple_shielder` the sweaty style of `pvp_sweat`
# and `pvp_combo` lost 24 of 24 and 23 of 24, while the shield between swings of
# `pvp_basic` held. A shield blocks more than a crit adds once the other side can
# heal, so the top rung keeps the shield style and adds blind side strafing.
KIT_STYLE = PvpStyle(
    noise=1.2,
    stop=2.4,
    back=1.3,
    swing_delay=1,
    strafe_chance=0.6,
    strafe_ticks=(5, 25),
    blind_side=True,
    guard="between",
    axe_shields=True,
)


def apple_shielder(sim, seat, rng, facts=None, rows=None):
    """Shield and axe melee that eats a golden apple below 12 health and backs off while it chews."""
    picked = _rows_of(sim, rows)
    return _apple_shielder_after(sim, seat, picked, O._pvp_fight(sim, seat, rng, APPLE_STYLE, facts, rows))


def _apple_shielder_after(sim, seat, picked, a):
    """What `apple_shielder` does after its `_pvp_fight`, on the arenas `picked`. It makes no random draws, so the pool
    can run the fight part of many opponents as one `opponents.PvpBatch` and this part after it."""
    legal = _legal(sim, seat, picked)
    _known, distance = _enemy(sim, seat, picked)
    codes = np.zeros(len(picked), dtype=np.int64)
    eat = _eating(sim, seat, picked, legal, EAT_HEALTH)
    codes[eat] = I.GOLDEN_APPLE
    _hold_back(a, np.flatnonzero(eat), distance)
    return _finish(sim, seat, picked, a, codes, eat)


def bucket_user(sim, seat, rng, facts=None, rows=None):
    """Melee that clutches a fall with water, douses its own fire and pours lava on the near ground."""
    picked = _rows_of(sim, rows)
    return _bucket_user_after(sim, seat, picked, O._pvp_fight(sim, seat, rng, BUCKET_STYLE, facts, rows))


def _bucket_user_after(sim, seat, picked, a):
    """What `bucket_user` does after its `_pvp_fight`, on the arenas `picked`. It makes no random draws, so the pool
    can run the fight part of many opponents as one `opponents.PvpBatch` and this part after it."""
    legal = _legal(sim, seat, picked)
    known, distance = _enemy(sim, seat, picked)
    combat = sim.combat
    now = sim.ticks[picked]
    memory = _memory(sim)
    grounded = sim.on_ground[picked, seat]
    falling = (sim.vel[picked, seat, 1] < 0.0) & ~grounded & (combat.fall_distance[picked, seat] >= CLUTCH_FALL)

    clutch = np.zeros(len(picked), dtype=bool)
    if falling.any() and legal[:, I.WATER_BUCKET].any():
        hit, gap = _ground_gap(sim, seat, picked)
        clutch = falling & hit & (gap <= CLUTCH_DROP) & legal[:, I.WATER_BUCKET] & ~combat.in_water[picked, seat]
    douse = ~clutch & legal[:, I.WATER_BUCKET] & (combat.fire[picked, seat] > 0) & ~combat.in_water[picked, seat]
    pour = memory.pour.open(
        now,
        picked,
        seat,
        ~clutch
        & ~douse
        & legal[:, I.LAVA_BUCKET]
        & grounded
        & ~combat.in_lava[picked, seat]
        & (distance > LAVA_NEAR)
        & (distance < LAVA_FAR),
        ready=_charge(sim, seat, picked) < CHARGE_FREE,
    )

    codes = np.zeros(len(picked), dtype=np.int64)
    down = _aim_down(sim, seat, picked, a, clutch | douse)
    aimed = _aim_point(sim, seat, picked, a, pour, _floor_cell(sim, seat, picked, known, LAVA_LEAD))
    codes[clutch | douse] = I.WATER_BUCKET
    codes[pour] = I.LAVA_BUCKET
    press = (down & _fresh(sim, seat, picked, I.WATER_BUCKET)) | (aimed & _fresh(sim, seat, picked, I.LAVA_BUCKET))
    memory.pour.close(picked, seat, press & pour)
    # Step off its own lava, and stay off the floor it just poured.
    poured_at = memory.pour.after[picked, seat] - LAVA_GAP
    burning = np.flatnonzero(pour | ((now >= poured_at) & (now < poured_at + POUR_BACK_TICKS)))
    _hold_back(a, burning, distance, close=LAVA_FAR)
    swim = np.flatnonzero(combat.in_lava[picked, seat])
    if len(swim):
        a[swim, A.FORWARD] = A.KEY_BACK
        a[swim, A.JUMP] = 1
        a[swim, A.SPRINT] = 0
    return _finish(sim, seat, picked, a, codes, press)


def web_trapper(sim, seat, rng, facts=None, rows=None):
    """Melee that drops a cobweb on the floor the fighter is closing through, then swings at it."""
    picked = _rows_of(sim, rows)
    return _web_trapper_after(sim, seat, picked, O._pvp_fight(sim, seat, rng, WEB_STYLE, facts, rows))


def _web_trapper_after(sim, seat, picked, a):
    """What `web_trapper` does after its `_pvp_fight`, on the arenas `picked`. It makes no random draws, so the pool
    can run the fight part of many opponents as one `opponents.PvpBatch` and this part after it."""
    legal = _legal(sim, seat, picked)
    known, distance = _enemy(sim, seat, picked)
    combat = sim.combat
    now = sim.ticks[picked]
    memory = _memory(sim)
    other = 1 - seat
    stuck = combat.in_web[picked, seat]
    trap = memory.web.open(
        now,
        picked,
        seat,
        legal[:, I.COBWEB] & ~stuck & ~combat.in_web[picked, other] & (distance < WEB_RANGE),
        ready=_charge(sim, seat, picked) < CHARGE_FREE,
    )
    codes = np.zeros(len(picked), dtype=np.int64)
    aimed = _aim_point(sim, seat, picked, a, trap, _floor_cell(sim, seat, picked, known, WEB_LEAD))
    codes[trap] = I.COBWEB
    press = aimed & _fresh(sim, seat, picked, I.COBWEB)
    memory.web.close(picked, seat, press)
    # Walk and jump out of its own web. `uhc_masks` is the rule that lets a body
    # jump while a cobweb holds it, and the shared mask of a scripted opponent
    # does not carry it.
    out = np.flatnonzero(stuck)
    if len(out):
        a[out, A.FORWARD] = A.KEY_BACK
        a[out, A.JUMP] = 1
        a[out, A.SPRINT] = 0
    return _finish(sim, seat, picked, a, codes, press)


def pearl_runner(sim, seat, rng, facts=None, rows=None):
    """Shield melee that throws an ender pearl away from a fighter on top of it, then runs."""
    picked = _rows_of(sim, rows)
    return _pearl_runner_after(sim, seat, picked, O._pvp_fight(sim, seat, rng, PEARL_STYLE, facts, rows))


def _pearl_runner_after(sim, seat, picked, a):
    """What `pearl_runner` does after its `_pvp_fight`, on the arenas `picked`. It makes no random draws, so the pool
    can run the fight part of many opponents as one `opponents.PvpBatch` and this part after it."""
    legal = _legal(sim, seat, picked)
    known, distance = _enemy(sim, seat, picked)
    items = sim.items
    memory = _memory(sim)
    now = sim.ticks[picked]
    hp = sim.hp[picked, seat]
    throw = memory.pearl.open(
        now,
        picked,
        seat,
        legal[:, I.PEARL]
        & ~items.pearl_on[picked, seat]
        & (hp <= PEARL_HEALTH)
        & (hp > PEARL_FLOOR)
        & (distance < PEARL_RANGE)
        & sim.on_ground[picked, seat],
    )
    codes = np.zeros(len(picked), dtype=np.int64)
    here = sim.pos[picked, seat]
    gap = here - known
    flat = np.maximum(np.hypot(gap[:, 0], gap[:, 2]), 1e-6)
    step = np.stack([gap[:, 0] / flat, gap[:, 2] / flat], axis=1)
    # A pearl thrown over the border is wasted, so an escape that would cross it
    # goes inward instead, which sometimes means pearling past the fighter.
    landing = here[:, [0, 2]] + step * PEARL_TRAVEL
    inside = np.abs(landing - sim.origin[[0, 2]]).max(axis=1) <= sim.border_half - PEARL_MARGIN
    inward = sim.origin[[0, 2]] - here[:, [0, 2]]
    inward = inward / np.maximum(np.linalg.norm(inward, axis=1), 1e-6)[:, None]
    step = np.where(inside[:, None], step, inward)
    point = here.copy()
    point[:, 0] += step[:, 0] * PEARL_TRAVEL
    point[:, 2] += step[:, 1] * PEARL_TRAVEL
    yaw, _pitch = view_angles(point - _eyes(sim)[picked, seat])
    yaw_error = wrap_degrees(yaw - sim.yaw[picked, seat])
    pitch_error = _pearl_pitch(np.full(len(picked), PEARL_TRAVEL)) - sim.pitch[picked, seat]
    turning = np.flatnonzero(throw)
    if len(turning):
        _turn(a, turning, yaw_error[turning], pitch_error[turning])
    ready = throw & (np.abs(yaw_error) < SETTLED_DEGREES) & (np.abs(pitch_error) < SETTLED_DEGREES)
    codes[throw] = I.PEARL
    press = ready & _fresh(sim, seat, picked, I.PEARL)
    memory.pearl.close(picked, seat, press)
    _hold_back(a, turning, distance)
    # Keep running for a moment after the landing, then turn around and fight. The
    # escape is only worth its 5 health if the fighter has to cross the gap again.
    thrown_at = memory.pearl.after[picked, seat] - PEARL_GAP
    running = np.flatnonzero(~throw & (now >= thrown_at) & (now < thrown_at + PEARL_RUN_TICKS))
    if len(running):
        _turn(a, running, yaw_error[running], -sim.pitch[picked[running], seat])
        a[running, A.FORWARD] = A.KEY_FORWARD
        a[running, A.STRAFE] = A.NEUTRAL_STRAFE
        a[running, A.SPRINT] = 1
        a[running, A.ATTACK] = 0
    return _finish(sim, seat, picked, a, codes, press)


def rod_puller(sim, seat, rng, facts=None, rows=None):
    """Melee that casts a fishing rod at range, reels the fighter in and drops the rod to swing."""
    picked = _rows_of(sim, rows)
    return _rod_puller_after(sim, seat, picked, O._pvp_fight(sim, seat, rng, ROD_STYLE, facts, rows))


def _rod_puller_after(sim, seat, picked, a):
    """What `rod_puller` does after its `_pvp_fight`, on the arenas `picked`. It makes no random draws, so the pool
    can run the fight part of many opponents as one `opponents.PvpBatch` and this part after it."""
    legal = _legal(sim, seat, picked)
    known, distance = _enemy(sim, seat, picked)
    items = sim.items
    out = items.hook_on[picked, seat]
    landed = out & (items.hook_state[picked, seat] != I.HOOK_FLYING)
    cast = legal[:, I.ROD] & ~out & (distance > ROD_NEAR) & (distance < ROD_FAR)
    codes = np.zeros(len(picked), dtype=np.int64)
    chest = known + np.array([0.0, C.PLAYER_HEIGHT / 2.0, 0.0])
    eye = _eyes(sim)[picked, seat]
    yaw, _pitch = view_angles(chest - eye)
    yaw_error = wrap_degrees(yaw - sim.yaw[picked, seat])
    # The throw pitch is only read where a cast is wanted (the turn and `ready` both need `cast`), so it is worked
    # out for those rows only. Every other row used to fill `_PITCH_CACHE` with a bin no cast reads, each a
    # whole `throw_pitch` flight search of about 6 ms: 6.4 ms a decision at 768 arenas until the cache warmed.
    rod_pitch = np.zeros(len(picked))
    if cast.any():
        rod_pitch[cast] = _rod_pitch(distance[cast])
    pitch_error = rod_pitch - sim.pitch[picked, seat]
    turning = np.flatnonzero(cast)
    if len(turning):
        _turn(a, turning, yaw_error[turning], pitch_error[turning])
    ready = cast & (np.abs(yaw_error) < SETTLED_DEGREES) & (np.abs(pitch_error) < SETTLED_DEGREES)
    # The hook is dropped the moment the rod leaves the hand, so the rod stays in
    # hand while a cast is in the air.
    codes[cast | out] = I.ROD
    press = (ready | landed) & _fresh(sim, seat, picked, I.ROD)
    return _finish(sim, seat, picked, a, codes, press)


def kit_fighter(sim, seat, rng, facts=None, rows=None):
    """The whole kit on 1 policy: shield, axe, early apple, a web up close and a pearl when losing."""
    picked = _rows_of(sim, rows)
    return _kit_fighter_after(sim, seat, picked, O._pvp_fight(sim, seat, rng, KIT_STYLE, facts, rows))


def _kit_fighter_after(sim, seat, picked, a):
    """What `kit_fighter` does after its `_pvp_fight`, on the arenas `picked`. It makes no random draws, so the pool
    can run the fight part of many opponents as one `opponents.PvpBatch` and this part after it."""
    legal = _legal(sim, seat, picked)
    known, distance = _enemy(sim, seat, picked)
    combat = sim.combat
    items = sim.items
    now = sim.ticks[picked]
    memory = _memory(sim)
    other = 1 - seat
    hp = sim.hp[picked, seat]
    grounded = sim.on_ground[picked, seat]
    falling = (sim.vel[picked, seat, 1] < 0.0) & ~grounded & (combat.fall_distance[picked, seat] >= CLUTCH_FALL)

    clutch = np.zeros(len(picked), dtype=bool)
    if falling.any() and legal[:, I.WATER_BUCKET].any():
        hit, gap = _ground_gap(sim, seat, picked)
        clutch = falling & hit & (gap <= CLUTCH_DROP) & legal[:, I.WATER_BUCKET] & ~combat.in_water[picked, seat]
    # Make room first, then eat. A pearl costs 5 health on landing, so it is the
    # last move before dying and not an answer to the first exchange lost.
    pearl = memory.pearl.open(
        now,
        picked,
        seat,
        ~clutch
        & legal[:, I.PEARL]
        & ~items.pearl_on[picked, seat]
        & (hp <= PEARL_HEALTH)
        & (hp > PEARL_FLOOR)
        & (distance < PEARL_RANGE)
        & grounded,
    )
    eat = ~clutch & ~pearl & _eating(sim, seat, picked, legal, GOOD_EAT_HEALTH)
    trap = memory.web.open(
        now,
        picked,
        seat,
        ~clutch
        & ~pearl
        & ~eat
        & legal[:, I.COBWEB]
        & ~combat.in_web[picked, seat]
        & ~combat.in_web[picked, other]
        & (distance < WEB_RANGE),
        ready=_charge(sim, seat, picked) < CHARGE_FREE,
    )

    codes = np.zeros(len(picked), dtype=np.int64)
    down = _aim_down(sim, seat, picked, a, clutch)
    aimed = _aim_point(sim, seat, picked, a, trap, _floor_cell(sim, seat, picked, known, WEB_LEAD))
    here = sim.pos[picked, seat]
    gap = here - known
    flat = np.maximum(np.hypot(gap[:, 0], gap[:, 2]), 1e-6)
    point = here.copy()
    point[:, 0] += gap[:, 0] / flat * PEARL_TRAVEL
    point[:, 2] += gap[:, 2] / flat * PEARL_TRAVEL
    yaw, _pitch = view_angles(point - _eyes(sim)[picked, seat])
    yaw_error = wrap_degrees(yaw - sim.yaw[picked, seat])
    pitch_error = _pearl_pitch(np.full(len(picked), PEARL_TRAVEL)) - sim.pitch[picked, seat]
    turning = np.flatnonzero(pearl)
    if len(turning):
        _turn(a, turning, yaw_error[turning], pitch_error[turning])
    ready = pearl & (np.abs(yaw_error) < SETTLED_DEGREES) & (np.abs(pitch_error) < SETTLED_DEGREES)

    codes[clutch] = I.WATER_BUCKET
    codes[pearl] = I.PEARL
    codes[eat] = I.GOLDEN_APPLE
    codes[trap] = I.COBWEB
    press = (
        (down & _fresh(sim, seat, picked, I.WATER_BUCKET))
        | (ready & _fresh(sim, seat, picked, I.PEARL))
        | eat
        | (aimed & _fresh(sim, seat, picked, I.COBWEB))
    )
    memory.web.close(picked, seat, press & trap)
    memory.pearl.close(picked, seat, press & pearl)
    _hold_back(a, np.flatnonzero(eat | pearl), distance)
    out = np.flatnonzero(combat.in_web[picked, seat])
    if len(out):
        a[out, A.FORWARD] = A.KEY_BACK
        a[out, A.JUMP] = 1
        a[out, A.SPRINT] = 0
    return _finish(sim, seat, picked, a, codes, press)



# The fight part of these rungs runs in the pool's `opponents.PvpBatch`, the item part after it.
O.PVP_BATCH.update({
    apple_shielder: (APPLE_STYLE, _apple_shielder_after),
    bucket_user: (BUCKET_STYLE, _bucket_user_after),
    web_trapper: (WEB_STYLE, _web_trapper_after),
    pearl_runner: (PEARL_STYLE, _pearl_runner_after),
    rod_puller: (ROD_STYLE, _rod_puller_after),
    kit_fighter: (KIT_STYLE, _kit_fighter_after),
})


@dataclass(frozen=True)
class Rung:
    """1 step of the ladder.

    difficulty: a rising number the pool can weight by. The numbers come from the
    measured win rates in `measure_ladder`, not from the order they were written.
    items: the kit codes this rung reaches for.
    models and skips: what the script plays and what it leaves out, so nothing is
    read as more human than it is.
    """

    name: str
    act: Callable
    difficulty: float
    items: tuple[int, ...]
    models: str
    skips: str


# The reference measurement, and the only reason the difficulty numbers below are
# not a guess. Each value is the win rate of `uhc_checks.scripted_fighter`, the
# repository's own UHC script, which chases, swings on a full charge and eats below
# 10 health. Held-out seeds, 150 or more rounds of 1200 ticks per name, from
#
#     python -m fighter.uhc_opponents --fighter script --rounds 150 --with-old-mix
#
# A lower rate is a harder opponent. The 95 percent intervals are about 5 points
# wide, so `rod_puller`, `web_trapper`, `bucket_user` and `pearl_runner` are 1 band
# rather than 4 clean steps. The 4 names from the current `uhc_train.FIGHT_MIX` are
# kept for scale, and they are what makes the case for this file: the hardest
# opponent that mix plays loses 170 of 171 rounds to a script that only chases,
# swings and eats.
MEASURED: dict[str, float] = {
    "idle": 1.000,
    "critter": 1.000,
    "swinger": 0.994,
    "rod_puller": 0.949,
    "pvp_sweat": 0.938,
    "web_trapper": 0.926,
    "bucket_user": 0.918,
    "pearl_runner": 0.901,
    "kit_fighter": 0.174,
    "apple_shielder": 0.140,
}


def difficulty_of(rate: float) -> float:
    """Turn a reference win rate into a rising difficulty number between 1 and 5."""
    return round(1.0 + 4.0 * (1.0 - rate), 2)


# Ordered by the measurement, easiest first, which is not the order the skills were
# written in. A golden apple turned out to be the hardest thing to script against,
# and a rod the easiest, because a hand that holds an item cannot swing.
LADDER: tuple[Rung, ...] = (
    Rung(
        "rod_puller",
        rod_puller,
        difficulty_of(MEASURED["rod_puller"]),
        (I.ROD,),
        "shield melee that casts a rod at the chest between 6 and 12 blocks, reels the moment the hook "
        "lands, and drops the rod to swing as the fighter arrives",
        "the simulator's rod only pulls toward the owner, so it cannot drag a fighter out of reach or into "
        "lava or a web, and the pull hands a chaser the distance it wanted. No hand can swing while it "
        "holds the rod, which is why this is the easiest rung and not the hardest. It does not eat, bucket, "
        "web or pearl",
    ),
    Rung(
        "web_trapper",
        web_trapper,
        difficulty_of(MEASURED["web_trapper"]),
        (I.COBWEB,),
        "shield melee that stands still for a moment right after a swing, drops a cobweb in the cell the "
        "fighter is standing in, at most 1 every 100 ticks, then drops the web and swings at a held target, "
        "and walks and jumps out of its own web",
        "it never webs above or behind to cut off a retreat, it does not follow a web with lava or a bow, "
        "and it does not eat, bucket, pearl or rod",
    ),
    Rung(
        "bucket_user",
        bucket_user,
        difficulty_of(MEASURED["bucket_user"]),
        (I.WATER_BUCKET, I.LAVA_BUCKET),
        "shield melee that pours water under itself once a fall of 2 blocks is 4.4 blocks from the floor, "
        "water on itself when it burns, and lava in the fighter's own cell from 2 to 3.9 blocks away before "
        "it steps back off the burning floor",
        "it never scoops the fluid back up, it does not pour lava to cut off a retreat or to push the "
        "fighter into it, it can still catch itself in the spread, and it does not eat, web, pearl or rod",
    ),
    Rung(
        "pearl_runner",
        pearl_runner,
        difficulty_of(MEASURED["pearl_runner"]),
        (I.PEARL,),
        "shield melee that throws a pearl 12 blocks away from a fighter inside 6 blocks once it drops to 9 "
        "health, while it still holds the 5 health the landing costs, sprints away for 40 ticks and then "
        "turns around and fights again",
        "it pearls inward rather than over the border, so it sometimes lands past the fighter, it does not "
        "pearl over a wall or onto height, and it does not eat, so the escape only buys time and a fighter "
        "that closes well kills it anyway",
    ),
    Rung(
        "kit_fighter",
        kit_fighter,
        difficulty_of(MEASURED["kit_fighter"]),
        (I.GOLDEN_APPLE, I.WATER_BUCKET, I.COBWEB, I.PEARL),
        "the whole kit on 1 policy: shield between swings, axe for a raised shield, blind side strafing, a "
        "water clutch on a real fall, a pearl at 9 health inside 6 blocks, an apple below 14 health once the "
        "pearl has bought room, and a web up close right after a swing",
        "it does not rod and does not pour lava, it never plans 2 items together such as a web and then "
        "lava, and it reads the position the pool hands it rather than a screen. Its crits and whiffs were "
        "dropped after measuring, since the sweaty style lost 24 rounds of 24 to `apple_shielder`",
    ),
    Rung(
        "apple_shielder",
        apple_shielder,
        difficulty_of(MEASURED["apple_shielder"]),
        (I.GOLDEN_APPLE,),
        "sword and shield melee with the axe for a raised shield, and 1 golden apple started below 12 "
        "health and held for the whole 32 ticks while it walks backwards out of reach",
        "it never cancels a bite to block a burst, it does not stack apples or count the fighter's, and it "
        "does not touch the ground, a bucket, a web, a pearl or a rod. It is the hardest rung all the same, "
        "since nothing in the axe line can heal",
    ),
)

UHC_SCRIPTED: dict[str, Callable] = {rung.name: rung.act for rung in LADDER}

# Tower archer. In a real game most people pillar up and shoot you while you pillar. Not a ladder
# rung, so the ladder, its difficulties and every measured mix stay as they were. It builds TOWER_ARCHER_UP blocks
# straight up from wherever the round opens, then shoots full draws at the chest with the drop allowed for, and
# fights sword and shield if the other player gets up to it.
TOWER_ARCHER_UP = 4.0
TOWER_ARCHER_MELEE = 3.2
# tower_archer bobbed the same way far_tower_archer did. Checked against an idle fighter (4 arenas,
# 300 decisions, flat, tier kit): unlatched it rose and fell between 3 and 4.25 blocks the whole time and shot 0
# of its 10 arrows, so the tower_archer in the suite was a pillar that never finished. The latch is on by default
# now. UHC_TOWER_ARCHER_BOB=1 brings back the old bobbing one, to repeat a measurement made before.
TOWER_ARCHER_LATCH = os.environ.get("UHC_TOWER_ARCHER_BOB", "0") != "1"


def tower_archer(sim, seat, rng, facts=None, rows=None, up=TOWER_ARCHER_UP, latch=TOWER_ARCHER_LATCH):
    """Pillar up, then shoot the other player from the top, and sword fight anyone who climbs up to it."""
    picked = _rows_of(sim, rows)
    a = O._pvp_fight(sim, seat, rng, APPLE_STYLE, facts, rows)
    n = len(picked)
    legal = _legal(sim, seat, picked)
    known, gap = _enemy(sim, seat, picked)
    me = sim.pos[picked, seat]
    rise = me[:, 1] - known[:, 1]
    eye = _eyes(sim)[picked, seat]
    chest = known.copy()
    chest[:, 1] += C.PLAYER_HEIGHT / 2.0
    reach = np.linalg.norm(chest - eye, axis=1) <= TOWER_ARCHER_MELEE
    codes = np.zeros(n, dtype=np.int64)
    press = np.zeros(n, dtype=bool)

    building = (rise < up) & legal[:, I.BLOCK] & ~reach
    if latch:
        # decided on the ground only. Unlatched, the jump that lifts the feet past `up` ends the build
        # before the block goes in, so it lands back a block short, jumps again, and never finishes the last
        # block (measured at up 6: it bobbed between 5 and 6.25 for the whole round).
        state = sim.__dict__.setdefault("uhc_tower_latch", np.zeros((sim.n, 2), dtype=bool))
        grounded_now = sim.on_ground[picked, seat]
        want = (rise < up - 0.5) & legal[:, I.BLOCK] & ~reach
        state[picked, seat] = np.where(grounded_now, want, state[picked, seat] & legal[:, I.BLOCK] & ~reach)
        building = state[picked, seat].copy()
    pitch_down = 90.0 - sim.pitch[picked, seat]
    _yaw_idx, down_idx = A.turn_indices(np.zeros(n), pitch_down)
    settled = np.abs(pitch_down) < 2.0
    grounded = sim.on_ground[picked, seat]
    above = me[:, 1] - np.floor(me[:, 1] + 1e-6)
    slow = sim.vel[picked, seat, 1] < 0.25
    for head, value in ((A.FORWARD, A.NEUTRAL_FORWARD), (A.STRAFE, A.NEUTRAL_STRAFE), (A.SPRINT, 0), (A.ATTACK, 0)):
        a[building, head] = value
    a[building, A.YAW] = A.NEUTRAL_YAW
    a[building, A.PITCH] = down_idx[building]
    a[building, A.JUMP] = (settled & grounded)[building]
    codes[building] = I.BLOCK
    press[building] = (settled & ~grounded & (above >= 0.0) & slow & _fresh(sim, seat, picked, I.BLOCK))[building]

    bow = sim.combat.has_bow[picked, seat] & (sim.ammo[picked, seat] > 0)
    shooting = ~building & ~reach & bow
    delta = chest - eye
    flat = np.maximum(np.hypot(delta[:, 0], delta[:, 2]), 1e-3)
    flight = flat / C.BOW_MAX_SPEED
    drop = 0.5 * C.ARROW_GRAVITY * flight * flight
    yaw_error = (np.degrees(np.arctan2(-delta[:, 0], delta[:, 2])) - sim.yaw[picked, seat] + 180.0) % 360.0 - 180.0
    pitch_error = -np.degrees(np.arctan2(delta[:, 1] + drop, flat)) - sim.pitch[picked, seat]
    yaw_idx, pitch_idx = A.turn_indices(yaw_error, pitch_error)
    holding = sim.weapon[picked, seat] == C.BOW
    aimed = (np.abs(yaw_error) < 3.0) & (np.abs(pitch_error) < 3.0)
    release = holding & (sim.draw_ticks[picked, seat] >= C.BOW_FULL_DRAW_TICKS) & aimed
    for head, value in ((A.FORWARD, A.NEUTRAL_FORWARD), (A.STRAFE, A.NEUTRAL_STRAFE), (A.SPRINT, 0), (A.ATTACK, 0), (A.JUMP, 0)):
        a[shooting, head] = value
    a[shooting, A.YAW] = yaw_idx[shooting]
    a[shooting, A.PITCH] = pitch_idx[shooting]
    a[shooting, A.WEAPON] = np.where(holding, A.WEAPON_KEEP, A.WEAPON_ACTION[C.BOW])[shooting]
    a[shooting, A.USE] = (holding & ~release)[shooting]
    return _finish(sim, seat, picked, a, codes, press)


UHC_SCRIPTED["tower_archer"] = tower_archer



# Hazard scenarios. A live round against s91 2M: the round opened 24 blocks apart, the fighter
# faced away for 43 s while he pillared 6 up and shot it, then he bridged over, poured lava from his pillar so it
# flowed down onto the fighter and it burned from 17 to 4 and died. He also asked for water: wading is slow, so a
# chaser should place blocks and jump onto them. Four opponents rebuild those situations. None is a ladder rung,
# so the ladder, its difficulties and every measured mix stay as they were. SCENARIO_SETUP holds the round
# opening each one is measured with (start gap, how far the fighter's first facing may be off), which
# `uhc_stats.fight_env(sim_changes=...)` and the probes read.
FAR_GAP = 24.0
FAR_TOWER_UP = 6.0


def far_level(sim, seat, rng, facts=None, rows=None):
    """pvp_basic melee from a round that opens 24 blocks apart with the fighter facing any way at all."""
    return O.pvp_basic(sim, seat, rng, facts, rows)


def far_tower_archer(sim, seat, rng, facts=None, rows=None):
    """tower_archer from 24 blocks: pillars 6 up where the round opens and shoots full draws from the top."""
    return tower_archer(sim, seat, rng, facts, rows, up=FAR_TOWER_UP, latch=True)


# Lava dropper, the way he did it live. It closes to DROP_START, pillars 2 to 4 blocks up right beside the
# fighter, sneaks to the edge of its pillar facing back, and pours lava against the side of its top block, so the
# source sits in the next column at the top block's height, over the fighter's head, and flows down onto it.
# It leaves the lava running for DROP_HOLD ticks (or until the fighter has left the column), scoops it back up
# with the empty bucket from the same spot and pours again when the fighter is back underneath. It comes down
# and fights after DROP_LEAVE ticks with the fighter away, and it sword fights anyone who climbs up to it.
DROP_START = 2.0
DROP_UP = (2, 4)
DROP_ABOVE = 2.0
DROP_MAX_UP = 6
DROP_HOLD = 60
DROP_AWAY = 3.0
DROP_GAP = 80
DROP_BUILD_MAX = 120
DROP_EDGE_MAX = 30
DROP_POUR_MAX = 30
DROP_LEAVE = 160
DROP_EDGE = 0.72
(DROP_FIGHT, DROP_BUILD, DROP_EDGE_STEP, DROP_POUR, DROP_HOLD_PHASE, DROP_SCOOP, DROP_WAIT, DROP_DOWN) = range(8)


class DropMemory:
    def __init__(self, n: int) -> None:
        self.phase = np.zeros((n, 2), dtype=np.int64)
        self.since = np.zeros((n, 2), dtype=np.int64)
        self.tick = np.full((n, 2), -1, dtype=np.int64)
        self.base = np.zeros((n, 2), dtype=np.int64)
        self.cell = np.zeros((n, 2, 2), dtype=np.int64)
        self.height = np.zeros((n, 2), dtype=np.int64)
        self.normal = np.zeros((n, 2, 2), dtype=np.int64)
        self.lava = np.zeros((n, 2), dtype=np.int64)
        self.ready = np.zeros((n, 2), dtype=np.int64)
        self.pours = np.zeros((n, 2), dtype=np.int64)


def _drop_memory(sim) -> DropMemory:
    if "uhc_drop" not in sim.__dict__ or sim.uhc_drop.phase.shape[0] != sim.n:
        sim.uhc_drop = DropMemory(sim.n)
    return sim.uhc_drop


def _face_toward(sim, seat: int, picked: np.ndarray, a: np.ndarray, rows: np.ndarray, point: np.ndarray, pitch=None):
    """Yaw toward a point on the given rows, and pitch toward it unless a pitch is given."""
    if not len(rows):
        return
    eye = sim.eyes()[picked[rows], seat]
    yaw, want_pitch = view_angles(point[rows] - eye)
    yaw_error = wrap_degrees(yaw - sim.yaw[picked[rows], seat])
    pitch_error = (want_pitch if pitch is None else pitch[rows]) - sim.pitch[picked[rows], seat]
    _turn(a, rows, yaw_error, pitch_error)


def _legal_only(legal: np.ndarray, codes: np.ndarray, press: np.ndarray):
    """Drop an item choice the hand cannot make this decision (a bucket just emptied, the last block placed)."""
    ok = legal[np.arange(len(codes)), codes] | (codes == I.NO_ITEM)
    return np.where(ok, codes, I.NO_ITEM), press & ok


def lava_dropper(sim, seat, rng, facts=None, rows=None):
    """Pillar up beside the fighter and pour lava from the top so it flows down onto it, scoop it, repeat."""
    picked = _rows_of(sim, rows)
    n = len(picked)
    a = O._pvp_fight(sim, seat, rng, APPLE_STYLE, facts, rows)
    legal = _legal(sim, seat, picked)
    mem = _drop_memory(sim)
    other = 1 - seat
    now = np.asarray(sim.ticks)[picked]
    restart = now < mem.tick[picked, seat]
    mem.tick[picked, seat] = now
    for field in (mem.phase, mem.since, mem.pours, mem.ready):
        field[picked[restart], seat] = 0
    me = sim.pos[picked, seat]
    them = sim.pos[picked, other]
    gap = np.hypot(them[:, 0] - me[:, 0], them[:, 2] - me[:, 2])
    grounded = sim.on_ground[picked, seat]
    lava_count = sim.items.count[picked, seat, I.LAVA_BUCKET]
    phase = mem.phase[picked, seat].copy()
    since = mem.since[picked, seat] + 1
    codes = np.zeros(n, dtype=np.int64)
    press = np.zeros(n, dtype=bool)
    sneak = np.zeros(n, dtype=np.int64)

    def geometry():
        base = mem.base[picked, seat]
        top = base + mem.height[picked, seat]
        centre = mem.cell[picked, seat].astype(float) + 0.5
        normal = mem.normal[picked, seat]
        # The lava cell: the column next to the pillar on the fighter's side, at the top block's height.
        lava_x = mem.cell[picked, seat, 0] + normal[:, 0]
        lava_z = mem.cell[picked, seat, 1] + normal[:, 1]
        to_column = np.hypot(them[:, 0] - (lava_x + 0.5), them[:, 2] - (lava_z + 0.5))
        return base, top, centre, normal, lava_x, top - 1, lava_z, to_column

    base, top, centre, normal, lava_x, lava_y, lava_z, to_column = geometry()
    fell = np.isin(phase, (DROP_EDGE_STEP, DROP_POUR, DROP_HOLD_PHASE, DROP_SCOOP, DROP_WAIT)) & grounded & (me[:, 1] < top - 0.6)
    phase[fell] = DROP_FIGHT
    since[fell] = 0

    # FIGHT: melee, and once a drop is ready walk straight in to DROP_START, then start the pillar.
    fight = phase == DROP_FIGHT
    ready = fight & (lava_count > 0) & legal[:, I.BLOCK] & (now >= mem.ready[picked, seat]) & ~sim.combat.in_lava[picked, seat]
    closing = ready & (gap > DROP_START) & (gap < 6.0)
    if closing.any():
        rows_ = np.flatnonzero(closing)
        _face_toward(sim, seat, picked, a, rows_, them + np.array([0.0, C.PLAYER_HEIGHT / 2.0, 0.0]))
        a[rows_, A.FORWARD] = A.KEY_FORWARD
        a[rows_, A.SPRINT] = 1
        a[rows_, A.ATTACK] = 0  # a hit knocks the fighter back out of DROP_START
    start = ready & (gap <= DROP_START) & grounded
    if start.any():
        r = picked[start]
        mem.base[r, seat] = np.floor(me[start, 1] + 1e-6).astype(np.int64)
        mem.cell[r, seat, 0] = np.floor(me[start, 0]).astype(np.int64)
        mem.cell[r, seat, 1] = np.floor(me[start, 2]).astype(np.int64)
        lift = rng.integers(DROP_UP[0], DROP_UP[1] + 1, size=int(start.sum()))
        need = np.ceil(them[start, 1] - mem.base[r, seat] + DROP_ABOVE + 1.0).astype(np.int64)
        mem.height[r, seat] = np.clip(np.maximum(lift, need), DROP_UP[0], DROP_MAX_UP)
        phase[start] = DROP_BUILD
        since[start] = 0
        base, top, centre, normal, lava_x, lava_y, lava_z, to_column = geometry()

    # BUILD: the block pillar, standing still, as tower_archer builds it.
    build = phase == DROP_BUILD
    if build.any():
        pitch_down = 90.0 - sim.pitch[picked, seat]
        _yaw_idx, down_idx = A.turn_indices(np.zeros(n), pitch_down)
        settled = np.abs(pitch_down) < 2.0
        above = me[:, 1] - np.floor(me[:, 1] + 1e-6)
        slow = sim.vel[picked, seat, 1] < 0.25
        for head, value in ((A.FORWARD, A.NEUTRAL_FORWARD), (A.STRAFE, A.NEUTRAL_STRAFE), (A.SPRINT, 0), (A.ATTACK, 0)):
            a[build, head] = value
        a[build, A.YAW] = A.NEUTRAL_YAW
        a[build, A.PITCH] = down_idx[build]
        a[build, A.JUMP] = (settled & grounded)[build]
        codes[build] = I.BLOCK
        press[build] = (settled & ~grounded & (above >= 0.0) & slow & _fresh(sim, seat, picked, I.BLOCK))[build]
        done = build & grounded & (me[:, 1] >= top - 0.01)
        if done.any():
            r = picked[done]
            # The pillar is wherever the body ended up (momentum from the run in can carry it a cell on).
            mem.cell[r, seat, 0] = np.floor(me[done, 0]).astype(np.int64)
            mem.cell[r, seat, 1] = np.floor(me[done, 2]).astype(np.int64)
            centre = mem.cell[picked, seat].astype(float) + 0.5
            d = them[done][:, [0, 2]] - centre[done]
            nx = np.where(np.abs(d[:, 0]) >= np.abs(d[:, 1]), np.sign(d[:, 0]), 0).astype(np.int64)
            nz = np.where(np.abs(d[:, 0]) < np.abs(d[:, 1]), np.sign(d[:, 1]), 0).astype(np.int64)
            nx[(nx == 0) & (nz == 0)] = 1
            mem.normal[r, seat, 0] = nx
            mem.normal[r, seat, 1] = nz
            phase[done] = DROP_EDGE_STEP
            since[done] = 0
        give_up = build & ~done & ((since > DROP_BUILD_MAX) | ~legal[:, I.BLOCK])
        phase[give_up] = DROP_DOWN
        since[give_up] = 0
        base, top, centre, normal, lava_x, lava_y, lava_z, to_column = geometry()

    # EDGE: sneak backwards to the edge on the fighter's side, facing back at the pillar.
    face_point = np.stack([centre[:, 0] + normal[:, 0] * 0.45, top - 0.5, centre[:, 1] + normal[:, 1] * 0.45], axis=1)
    edge = phase == DROP_EDGE_STEP
    if edge.any():
        rows_ = np.flatnonzero(edge)
        back_point = np.stack([centre[:, 0] - normal[:, 0] * 2.0, top - 0.5, centre[:, 1] - normal[:, 1] * 2.0], axis=1)
        _face_toward(sim, seat, picked, a, rows_, back_point, pitch=np.full(n, 75.0))
        a[edge, A.FORWARD] = A.KEY_BACK
        a[edge, A.STRAFE] = A.NEUTRAL_STRAFE
        a[edge, A.SPRINT] = 0
        a[edge, A.JUMP] = 0
        a[edge, A.ATTACK] = 0
        sneak[edge] = 1
        out = (me[:, 0] - centre[:, 0]) * normal[:, 0] + (me[:, 2] - centre[:, 1]) * normal[:, 1]
        reached = edge & ((out >= DROP_EDGE) | (since > DROP_EDGE_MAX))
        phase[reached] = DROP_POUR
        since[reached] = 0
        mem.lava[picked[reached], seat] = lava_count[reached]

    # POUR: lava against the pillar's top block, which puts the source in the fighter's column, up high.
    pour = phase == DROP_POUR
    if pour.any():
        sneak[pour] = 1
        aimed = _aim_point(sim, seat, picked, a, pour, face_point, tolerance=2.5)
        a[pour, A.ATTACK] = 0
        codes[pour] = I.LAVA_BUCKET
        press |= pour & aimed & _fresh(sim, seat, picked, I.LAVA_BUCKET)
        poured = pour & (lava_count < mem.lava[picked, seat])
        phase[poured] = DROP_HOLD_PHASE
        since[poured] = 0
        mem.pours[picked[poured], seat] += 1
        lost = pour & ~poured & ((since > DROP_POUR_MAX) | ~legal[:, I.LAVA_BUCKET])
        phase[lost] = DROP_WAIT
        since[lost] = 0

    # HOLD: let it run, watch the fighter, swing at anyone who climbs into reach.
    hold = phase == DROP_HOLD_PHASE
    if hold.any():
        sneak[hold] = 1
        a[hold, A.FORWARD] = A.NEUTRAL_FORWARD
        a[hold, A.STRAFE] = A.NEUTRAL_STRAFE
        a[hold, A.SPRINT] = 0
        a[hold, A.JUMP] = 0
        scoop = hold & ((since > DROP_HOLD) | (to_column > DROP_AWAY))
        phase[scoop] = DROP_SCOOP
        since[scoop] = 0
        mem.lava[picked[scoop], seat] = lava_count[scoop]

    # SCOOP: the empty bucket on the source, from the same spot.
    lava_point = np.stack([lava_x + 0.5, lava_y + 0.5, lava_z + 0.5], axis=1).astype(float)
    scoop = phase == DROP_SCOOP
    if scoop.any():
        sneak[scoop] = 1
        aimed = _aim_point(sim, seat, picked, a, scoop, lava_point, tolerance=3.0)
        a[scoop, A.ATTACK] = 0
        codes[scoop] = I.EMPTY_BUCKET
        press |= scoop & aimed & _fresh(sim, seat, picked, I.EMPTY_BUCKET)
        back = scoop & (lava_count > mem.lava[picked, seat])
        over = scoop & ~back & ((since > DROP_POUR_MAX) | ~legal[:, I.EMPTY_BUCKET])
        phase[back | over] = DROP_WAIT
        since[back | over] = 0
        mem.ready[picked[back | over], seat] = now[back | over] + DROP_GAP // 2

    # WAIT: up top at the edge. Pour again once the fighter is back under the column, come down after DROP_LEAVE.
    wait = phase == DROP_WAIT
    if wait.any():
        sneak[wait] = 1
        a[wait, A.FORWARD] = A.NEUTRAL_FORWARD
        a[wait, A.STRAFE] = A.NEUTRAL_STRAFE
        a[wait, A.SPRINT] = 0
        a[wait, A.JUMP] = 0
        under = (to_column <= 1.0) & (lava_y >= them[:, 1] + DROP_ABOVE)
        again = wait & under & (lava_count > 0) & (now >= mem.ready[picked, seat])
        phase[again] = DROP_POUR
        since[again] = 0
        mem.lava[picked[again], seat] = lava_count[again]
        leave = wait & ~again & (since > DROP_LEAVE) & (gap > 4.0)
        phase[leave] = DROP_DOWN
        since[leave] = 0

    # DOWN: walk off toward the fighter and fight on the ground again.
    down = phase == DROP_DOWN
    if down.any():
        rows_ = np.flatnonzero(down)
        _face_toward(sim, seat, picked, a, rows_, them + np.array([0.0, C.PLAYER_HEIGHT / 2.0, 0.0]))
        a[down, A.FORWARD] = A.KEY_FORWARD
        a[down, A.SPRINT] = 0
        landed = down & grounded & (me[:, 1] < base + 0.5)
        back_to_fight = landed | (down & (since > 80))
        phase[back_to_fight] = DROP_FIGHT
        since[back_to_fight] = 0
        mem.ready[picked[back_to_fight], seat] = now[back_to_fight] + DROP_GAP

    # Out of its own lava whatever it was doing.
    burning = np.flatnonzero(sim.combat.in_lava[picked, seat])
    if len(burning):
        a[burning, A.FORWARD] = A.KEY_BACK
        a[burning, A.JUMP] = 1
        sneak[burning] = 0
    a[:, A.SNEAK] = sneak
    mem.phase[picked, seat] = phase
    mem.since[picked, seat] = since
    return _finish(sim, seat, picked, a, *_legal_only(legal, codes, press))


# Water runner: keeps water between itself and the chaser. Once the chaser is 2.5 to 5 blocks away it pours a
# source on the chaser's own floor cell, sprints away until it is out of the spread (the pool runs about 7 blocks
# from the source, 5 ticks a block), then turns and shoots full draws while the chaser wades, and melee fights
# whoever reaches it. Wading costs about two thirds of the speed (0.19 blocks a decision against 0.55 on land),
# so the fast answer for the chaser is to place blocks and walk over them.
RUN_POUR_NEAR = 2.5
RUN_POUR_FAR = 5.0
RUN_GAP = 140
RUN_AWAY = 9.0
RUN_FLEE_MAX = 50
RUN_KITE_MAX = 120
RUN_MELEE = 4.0
(RUN_FIGHT, RUN_POUR, RUN_FLEE, RUN_KITE) = range(4)


class RunMemory:
    def __init__(self, n: int) -> None:
        self.phase = np.zeros((n, 2), dtype=np.int64)
        self.since = np.zeros((n, 2), dtype=np.int64)
        self.tick = np.full((n, 2), -1, dtype=np.int64)
        self.ready = np.zeros((n, 2), dtype=np.int64)
        self.water = np.zeros((n, 2), dtype=np.int64)
        self.source = np.zeros((n, 2, 3), dtype=float)
        self.pours = np.zeros((n, 2), dtype=np.int64)


def _run_memory(sim) -> RunMemory:
    if "uhc_run" not in sim.__dict__ or sim.uhc_run.phase.shape[0] != sim.n:
        sim.uhc_run = RunMemory(sim.n)
    return sim.uhc_run


def _shoot(sim, seat, picked, a, rows_mask):
    """Full draws at the chest with the drop allowed for, standing still (tower_archer's aim)."""
    eye = _eyes(sim)[picked, seat]
    chest = sim.pos[picked, 1 - seat].copy()
    chest[:, 1] += C.PLAYER_HEIGHT / 2.0
    delta = chest - eye
    flat = np.maximum(np.hypot(delta[:, 0], delta[:, 2]), 1e-3)
    flight = flat / C.BOW_MAX_SPEED
    drop = 0.5 * C.ARROW_GRAVITY * flight * flight
    yaw_error = (np.degrees(np.arctan2(-delta[:, 0], delta[:, 2])) - sim.yaw[picked, seat] + 180.0) % 360.0 - 180.0
    pitch_error = -np.degrees(np.arctan2(delta[:, 1] + drop, flat)) - sim.pitch[picked, seat]
    yaw_idx, pitch_idx = A.turn_indices(yaw_error, pitch_error)
    holding = sim.weapon[picked, seat] == C.BOW
    aimed = (np.abs(yaw_error) < 3.0) & (np.abs(pitch_error) < 3.0)
    release = holding & (sim.draw_ticks[picked, seat] >= C.BOW_FULL_DRAW_TICKS) & aimed
    for head, value in ((A.FORWARD, A.NEUTRAL_FORWARD), (A.STRAFE, A.NEUTRAL_STRAFE), (A.SPRINT, 0), (A.ATTACK, 0), (A.JUMP, 0)):
        a[rows_mask, head] = value
    a[rows_mask, A.YAW] = yaw_idx[rows_mask]
    a[rows_mask, A.PITCH] = pitch_idx[rows_mask]
    a[rows_mask, A.WEAPON] = np.where(holding, A.WEAPON_KEEP, A.WEAPON_ACTION[C.BOW])[rows_mask]
    a[rows_mask, A.USE] = (holding & ~release)[rows_mask]


def water_runner(sim, seat, rng, facts=None, rows=None):
    """Pour water on the chaser's floor, run out of the pool, shoot while it wades, melee whoever gets out."""
    picked = _rows_of(sim, rows)
    n = len(picked)
    a = O._pvp_fight(sim, seat, rng, BUCKET_STYLE, facts, rows)
    legal = _legal(sim, seat, picked)
    mem = _run_memory(sim)
    other = 1 - seat
    now = np.asarray(sim.ticks)[picked]
    restart = now < mem.tick[picked, seat]
    mem.tick[picked, seat] = now
    for field in (mem.phase, mem.since, mem.ready, mem.pours):
        field[picked[restart], seat] = 0
    known, gap = _enemy(sim, seat, picked)
    combat = sim.combat
    grounded = sim.on_ground[picked, seat]
    water_count = sim.items.count[picked, seat, I.WATER_BUCKET]
    phase = mem.phase[picked, seat].copy()
    since = mem.since[picked, seat] + 1
    codes = np.zeros(n, dtype=np.int64)
    press = np.zeros(n, dtype=bool)
    me = sim.pos[picked, seat]

    fight = phase == RUN_FIGHT
    start = (fight & legal[:, I.WATER_BUCKET] & grounded & ~combat.in_water[picked, seat] & (now >= mem.ready[picked, seat])
             & (gap >= RUN_POUR_NEAR) & (gap <= RUN_POUR_FAR) & ~combat.in_water[picked, other])
    phase[start] = RUN_POUR
    since[start] = 0
    mem.water[picked[start], seat] = water_count[start]

    pour = phase == RUN_POUR
    if pour.any():
        point = _floor_cell(sim, seat, picked, known, 0.0)
        aimed = _aim_point(sim, seat, picked, a, pour, point)
        codes[pour] = I.WATER_BUCKET
        press |= pour & aimed & _fresh(sim, seat, picked, I.WATER_BUCKET)
        poured = pour & (water_count < mem.water[picked, seat])
        mem.source[picked[poured], seat] = point[poured]
        mem.pours[picked[poured], seat] += 1
        phase[poured] = RUN_FLEE
        since[poured] = 0
        missed = pour & ~poured & ((since > 20) | (gap < 2.0) | (gap > RUN_POUR_FAR + 1.0))
        phase[missed] = RUN_FIGHT
        since[missed] = 0
        mem.ready[picked[poured | missed], seat] = now[poured | missed] + RUN_GAP

    source = mem.source[picked, seat]
    from_source = np.hypot(me[:, 0] - source[:, 0], me[:, 2] - source[:, 2])
    flee = phase == RUN_FLEE
    if flee.any():
        rows_ = np.flatnonzero(flee)
        away = me.copy()
        away[:, 0] = me[:, 0] + (me[:, 0] - source[:, 0])
        away[:, 2] = me[:, 2] + (me[:, 2] - source[:, 2])
        away[:, 1] = me[:, 1] + C.EYE_HEIGHT
        _face_toward(sim, seat, picked, a, rows_, away, pitch=np.zeros(n))
        a[flee, A.FORWARD] = A.KEY_FORWARD
        a[flee, A.STRAFE] = A.NEUTRAL_STRAFE
        a[flee, A.SPRINT] = 1
        a[flee, A.ATTACK] = 0
        a[flee, A.JUMP] = (grounded & combat.in_water[picked, seat])[flee]
        out = flee & ~combat.in_water[picked, seat] & ((from_source >= RUN_AWAY) | (since > RUN_FLEE_MAX))
        phase[out] = RUN_KITE
        since[out] = 0

    kite = phase == RUN_KITE
    if kite.any():
        bow = combat.has_bow[picked, seat] & (sim.ammo[picked, seat] > 0)
        shooting = kite & bow & (gap > RUN_MELEE) & combat.in_water[picked, other]
        _shoot(sim, seat, picked, a, shooting)
        watching = kite & ~shooting & (gap > RUN_MELEE)
        if watching.any():
            rows_ = np.flatnonzero(watching)
            _face_toward(sim, seat, picked, a, rows_, known + np.array([0.0, C.PLAYER_HEIGHT / 2.0, 0.0]))
            for head, value in ((A.FORWARD, A.NEUTRAL_FORWARD), (A.STRAFE, A.NEUTRAL_STRAFE), (A.SPRINT, 0), (A.JUMP, 0)):
                a[watching, head] = value
        back = kite & ((gap <= RUN_MELEE) | (since > RUN_KITE_MAX) | (~combat.in_water[picked, other] & (since > 30)))
        phase[back] = RUN_FIGHT
        since[back] = 0
    swim = np.flatnonzero(combat.in_water[picked, seat] & (phase == RUN_FIGHT) & (gap > RUN_MELEE))
    if len(swim):
        a[swim, A.JUMP] = 1
    mem.phase[picked, seat] = phase
    mem.since[picked, seat] = since
    return _finish(sim, seat, picked, a, *_legal_only(legal, codes, press))


HAZARD_SCRIPTED: dict[str, Callable] = {
    "far_level": far_level,
    "far_tower_archer": far_tower_archer,
    "lava_dropper": lava_dropper,
    "water_runner": water_runner,
}
UHC_SCRIPTED.update(HAZARD_SCRIPTED)
# How each hazard round opens: both 24 blocks apart, and for the 2 far ones the fighter's first facing is
# anywhere in a full circle (face_noise_deg 180), which is what the live round did.
SCENARIO_SETUP: dict[str, dict] = {
    "far_level": {"spawn_min": FAR_GAP, "spawn_max": FAR_GAP, "face_noise_deg": 180.0},
    "far_tower_archer": {"spawn_min": FAR_GAP, "spawn_max": FAR_GAP, "face_noise_deg": 180.0},
    "lava_dropper": {"spawn_min": FAR_GAP, "spawn_max": FAR_GAP},
    "water_runner": {"spawn_min": FAR_GAP, "spawn_max": FAR_GAP},
}
DIFFICULTY: dict[str, float] = {rung.name: rung.difficulty for rung in LADDER}

# The ladder on its own, for the benchmark. Held-out seeds, every rung equally often.
UHC_LADDER_MIX: dict[str, float] = {rung.name: 1.0 for rung in LADDER}

# The suggested training mix, which is the 1 line `uhc_train.FIGHT_MIX` becomes.
# The weights are not the difficulty numbers. A rung that is easy to beat still has
# to be seen often, since the fighter cannot learn to punish a web it never meets,
# so the 6 item rungs take a little over half of the rounds. The 6 weak scripts of
# the old mix stay in at a quarter weight each so basic melee is not forgotten, and
# the hard axe scripts carry the melee tier between them.
# Rebalanced after the first version of this mix gave the 6 item rungs 9.5 of
# 16.75 weight, which is 57 percent of the rounds. Three separate measurements then said the
# fighter had learned to survive rather than to fight: it lands 0 melee hits in 4,000 decisions
# against an opponent that stands still, it wins 100 percent of decided rounds against an axe
# network with every item stripped from itself, and against mineflayer_pvp with a full kit it wins
# a smaller share of decided rounds than masked random play while taking a twentieth of the
# damage, drawing 88 rounds of 125. Training and the benchmark had come apart: more than half the
# rounds were against opponents carrying items, while every benchmark that matters strips them.
#
# So the melee tier takes the majority now and the item rungs keep about a third, enough that no
# skill leaves the fighter's view. Two names are added rather than reweighted. mineflayer_pvp is
# the public bot the cross match measures against and it was never once trained against, which is
# the plainest misalignment in the old mix. axeman is a pure axe pressure script, which is the
# shape of fight the melee contact work is trying to win.
#
# Shares: melee scripts 52 percent, item rungs 34, the weak openers 14, before the archer
# was added, which takes 8 percent of the rounds and makes the cover script reachable.
UHC_FIGHT_MIX: dict[str, float] = {
    "idle": 0.25,
    "random": 0.25,
    "walker": 0.25,
    "swinger": 0.5,
    "strafer": 0.5,
    "critter": 0.5,
    "pvp_basic": 1.0,
    "pvp_combo": 1.5,
    "pvp_sweat": 2.0,
    "shield_holder": 1.0,
    "mineflayer_pvp": 2.0,
    "axeman": 1.0,
    # Something that shoots, which the pool has never had. Two things turn on it. The branch map
    # found the cover script firing on exactly 0 decisions of every run, because its trigger is a
    # bow in the other player's hand and no opponent had ever held one, so the wall up half of the
    # healing routine was unreachable. And eating in the open was free: a 32 tick bite with no
    # shield costs nothing if nobody can punish it. `archer` holds a bow, backs off under 8 blocks
    # and closes past 13, so it sits in the 8 to 13 band the cover trigger looks at.
    "archer": 1.5,
    "rod_puller": 0.5,
    "web_trapper": 0.75,
    "bucket_user": 0.75,
    "pearl_runner": 0.5,
    "kit_fighter": 1.5,
    "apple_shielder": 1.5,
}


def register() -> dict[str, float]:
    """Add the rungs to `opponents.SCRIPTED` and return the suggested training mix.

    Only a UHC process should call this. Every rung needs `sim.uhc_hands` and the
    item head, and `plans.arena_stage` and the `--opponent all` reports read every
    name the dictionary holds.
    """
    for name, act in UHC_SCRIPTED.items():
        known = O.SCRIPTED.get(name)
        if known is not None and known is not act:
            raise ValueError(f"the opponent name {name!r} is already taken")
        O.SCRIPTED[name] = act
    return dict(UHC_FIGHT_MIX)


def unregister() -> None:
    """Take the rungs back out of `opponents.SCRIPTED`.

    A process that plays axe rounds after UHC rounds needs this. `test_world_sight`
    and `arena_stage` walk every name the dictionary holds and call it on a plain
    simulator, and a rung on a simulator without `sim.uhc_hands` raises.
    """
    for name, act in UHC_SCRIPTED.items():
        if O.SCRIPTED.get(name) is act:
            del O.SCRIPTED[name]


def rung_actions(name: str, sim, seat: int, rng: np.random.Generator, rows: np.ndarray | None = None) -> np.ndarray:
    """Return 1 rung's full UHC action, item head included, so a rung can hold either seat."""
    base = UHC_SCRIPTED[name](sim, seat, rng, None, rows)
    codes = uhc_item_codes(sim, seat, rows)
    return np.concatenate([base, codes[:, None]], axis=1)


class UhcLadderEnv(UhcVecEnv):
    """A UHC round whose opponent seat can use items.

    This is `UhcVecEnv._opponent_actions` with 1 line changed, so the ladder runs
    without editing `uhc.py`. The environment's own low health apple still fires,
    but only where the rung asked for nothing, so a pearl escape is not overwritten
    by a bite.
    """

    def _opponent_actions(self) -> np.ndarray:
        sim = self.sim
        if OPP_HOLD > 1:
            base, codes = self._held_opponent()
        else:
            base = self._pool_act().copy()
            codes = uhc_item_codes(sim, 1)
        asked = codes != I.NO_ITEM
        # an opponent that eats by its own rule (the Dominance clone) marks its arenas, read and cleared here.
        own = sim.__dict__.get("opponent_own_eating")
        if own is not None:
            asked = asked | own
            own[:] = False
        if self.opponent_eats:
            low = ~asked & (sim.hp[:, 1] < OPPONENT_EAT_HEALTH) & (sim.items.count[:, 1, I.GOLDEN_APPLE] > 0)
            codes[low] = I.GOLDEN_APPLE
            base[low, A.USE] = 1
        return self.hands.apply(1, base, codes)

    def _held_opponent(self) -> tuple[np.ndarray, np.ndarray]:
        """The opt in plan hold (UHC_OPP_HOLD=k): the scripted opponents decide on 1 decision in k, all arenas on
        the same decision so the pool's per call cost is saved too, and a round that restarted decides at once.
        In between each arena repeats its last keys and item, without turning again (the look heads are relative
        steps) and without a second swing. This changes how the opponents play, so it is off unless asked for."""
        sim = self.sim
        n = sim.n
        state = getattr(self, "_hold", None)
        if state is None:
            state = self._hold = {
                "step": 0,
                "ticks": np.full(n, np.iinfo(np.int64).max, dtype=np.int64),
                "base": np.zeros((n, len(A.NVEC)), dtype=np.int64),
                "codes": np.zeros(n, dtype=np.int64),
            }
        ticks = np.asarray(sim.ticks, dtype=np.int64)
        fresh = (ticks < state["ticks"]) | (state["step"] % OPP_HOLD == 0)
        state["step"] += 1
        base = self._pool_act(only=fresh).copy()
        codes = uhc_item_codes(sim, 1)
        held = ~fresh
        base[held] = state["base"][held]
        codes[held] = state["codes"][held]
        keep = base[fresh].copy()
        keep[:, A.YAW] = A.NEUTRAL_YAW
        keep[:, A.PITCH] = A.NEUTRAL_PITCH
        keep[:, A.ATTACK] = 0
        state["base"][fresh] = keep
        state["codes"][fresh] = codes[fresh]
        state["ticks"][fresh] = ticks[fresh]
        return base, codes


# Opt in: the scripted opponents hold their plan for this many decisions (`UhcLadderEnv._held_opponent`).
# 1 is off. It changes their play, so it is a measured choice, never a default.
OPP_HOLD = max(int(os.environ.get("UHC_OPP_HOLD", "1") or 1), 1)


FULL_KIT = UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0)
# Shields and diamond armour make these fights long, and a 600 tick round ends in
# a draw more often than in a knockout, which measures nothing.
BENCH_TICKS = 1200


def ladder_env(
    n: int = 16,
    seed: int = HELD_OUT_SEED,
    mix: dict[str, float] | None = None,
    rules: UhcKitRules | None = None,
    max_ticks: int = BENCH_TICKS,
    base=None,
) -> UhcLadderEnv:
    """Return a benchmark round on a flat floor, with every rung registered and the mix set.

    The environment's own low health apple is off here, so every item use in a
    measurement comes from the rung being measured and the lower tiers stay exactly
    as weak as they claim to be.
    """
    from .combat import RoundRules

    register()
    pool = OpponentPool(n, seed=seed + 1, max_ticks=max_ticks)
    pool.set_mix(mix if mix is not None else UHC_LADDER_MIX)
    rounds = RoundRules(no_damage_ticks=max_ticks // 2, limit_ticks=max_ticks, overtime_ticks=max_ticks)
    return UhcLadderEnv(
        n,
        pool,
        base if base is not None else flat_base(),
        rules if rules is not None else FULL_KIT,
        uhc_sim_config(),
        max_ticks=max_ticks,
        round_rules=rounds,
        seed=seed,
        opponent_eats=False,
    )


def random_fighter(env) -> np.ndarray:
    """Return a masked random action for the learner seat, the trivial bot of the pass check."""
    from .uhc_checks import sample_masked

    return sample_masked(env.action_masks(), env.kit_rng)


def ladder_fighter(name: str = "kit_fighter"):
    """Return an action function that plays 1 rung in the learner seat, as a strong reference."""

    def act(env) -> np.ndarray:
        return rung_actions(name, env.sim, 0, env.kit_rng)

    return act


def measure_ladder(
    fighter: str = "script",
    rounds: int = 200,
    n: int = 16,
    seed: int = HELD_OUT_SEED,
    mix: dict[str, float] | None = None,
    max_ticks: int = BENCH_TICKS,
) -> dict[str, dict]:
    """Play 1 fighter against every name in the mix and return its record per opponent.

    fighter is "random" for masked random play, "script" for the repository's own
    `uhc_checks.scripted_fighter`, "ladder:<rung>" for a rung in the learner seat,
    or "model:<path>" for a saved UHC network. Seeds are the held-out ones the
    drills use.
    """
    from .uhc_checks import scripted_fighter

    if fighter == "random":
        act = random_fighter
    elif fighter == "script":
        act = scripted_fighter
    elif fighter.startswith("ladder:"):
        act = ladder_fighter(fighter.split(":", 1)[1])
    elif fighter.startswith("model:"):
        from sb3_contrib import MaskablePPO

        from .uhc_train import model_actor

        act = model_actor(MaskablePPO.load(fighter.split(":", 1)[1], device="cpu"))
    else:
        raise ValueError(f"unknown fighter {fighter!r}")
    env = ladder_env(n, seed, mix, max_ticks=max_ticks)
    names = list(env.pool.names)
    tally = {name: [0, 0, 0] for name in names}
    try:
        env.reset()
        guard = (rounds * len(names) // n + 4) * max_ticks
        for _ in range(guard):
            _obs, _reward, _done, infos = env.step(act(env))
            for info in infos:
                if "outcome" not in info:
                    continue
                row = tally[info["opponent"]]
                row[0 if info["outcome"] > 0 else 1 if info["outcome"] < 0 else 2] += 1
            if all(sum(row) >= rounds for row in tally.values()):
                break
    finally:
        env.close()
    out = {}
    for name, (wins, losses, draws) in tally.items():
        games = wins + losses + draws
        low, high = wilson_interval(wins, games)
        out[name] = {
            "difficulty": DIFFICULTY.get(name, 1.0),
            "games": games,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate": round(wins / games, 4) if games else 0.0,
            "low": round(low, 4),
            "high": round(high, 4),
        }
    return out


def main() -> None:
    """Report the ladder's win rates from the command line."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fighter", default="script", help="random, script, ladder:<rung> or model:<path>")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--ticks", type=int, default=BENCH_TICKS)
    parser.add_argument("--seed", type=int, default=HELD_OUT_SEED)
    parser.add_argument("--with-old-mix", action="store_true", help="add the 6 opponents of the current FIGHT_MIX")
    args = parser.parse_args()
    mix = dict(UHC_LADDER_MIX)
    if args.with_old_mix:
        mix.update({"idle": 1.0, "swinger": 1.0, "critter": 1.0, "pvp_sweat": 1.0})
    report = measure_ladder(args.fighter, args.rounds, args.envs, args.seed, mix, args.ticks)
    print(json.dumps({"fighter": args.fighter, "rungs": report}), flush=True)


__all__ = [
    "DIFFICULTY",
    "KIT_ITEMS",
    "LADDER",
    "UHC_FIGHT_MIX",
    "UHC_LADDER_MIX",
    "UHC_SCRIPTED",
    "HAZARD_SCRIPTED",
    "SCENARIO_SETUP",
    "Rung",
    "UhcLadderEnv",
    "ladder_env",
    "measure_ladder",
    "register",
    "rung_actions",
    "uhc_item_codes",
]


# Dominance clone. The public server side bot that beat UHC-G93-X4 40 rounds to 0 live, copied from
# its decompiled jar rule by rule (dominance.py). Not a ladder rung, so the ladder, its difficulties and every measured
# mix stay as they were. The live bench opens its rounds 12 blocks apart (uhc_bench.js --gap 12), so the clone's
# rounds do too. `dominance` is the hard setting (DOM_LEVEL=machine switches it), `dominance_machine` always machine.
from .dominance import dominance, dominance_machine  # noqa: E402

UHC_SCRIPTED["dominance"] = dominance
UHC_SCRIPTED["dominance_machine"] = dominance_machine
DOM_GAP = 12.0
SCENARIO_SETUP["dominance"] = {"spawn_min": DOM_GAP, "spawn_max": DOM_GAP}
SCENARIO_SETUP["dominance_machine"] = {"spawn_min": DOM_GAP, "spawn_max": DOM_GAP}


if __name__ == "__main__":
    main()

