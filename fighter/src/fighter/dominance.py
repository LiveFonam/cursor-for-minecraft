"""A simulator clone of Dominance 0.4.3.2, the public server side PvP bot.

Built from its MIT licensed jar (BotBrain.java and the policy classes, notice in fighter/THIRD_PARTY_NOTICES.md)
and checked against the 3D recordings of 40 live rounds against UHC-G93-X4. Settings as the
live bench ran it: every hidden buff off, terrain, lava, webs, water, crits, shield, combos, anti shield spam and
target health on, no pearls or rods (the tier kit has none), and the 3 apple tier kit.

What the jar does, and what this clone copies (method names are BotBrain's):

- Two speeds. Every tick it runs the fast melee lane (`tickFirstMelee`, `tickMeleeOpportunity`) and the contact
  pressure (`tickCommittedPressure`) on the LIVE target. Only the rest (aim between swings, footwork, eating, lava,
  webs, the shield, the bow) waits for a decision tick, which comes every `reactionTicks` (hard 3, machine 1) and also
  reads the live target. So its reaction is a cadence, not a lag. The simulator decides every 2 ticks, so a decision
  here is a full one when one of its 2 ticks is a multiple of the cadence, and between full decisions the footwork
  keys carry over while the melee lane and the contact pressure still run. Its turn is capped at 65 degrees a tick
  on hard (360 on machine), here 2 ticks' worth a decision.
- Melee: a swing at 0.93 charge or more inside 3 blocks (feet to feet, and the eye ray inside 3 of the body), aimed at
  the body's middle. The axe comes out when the other player's shield is up and faces it, and an axe swing on a
  raised shield goes in at any charge (that is how it breaks shields), then the sword comes back. Crit jumps when the
  swing is 2 to 6 ticks from ready and 0.8 to 3.4 blocks away, and it holds the swing while still rising.
- Shield between swings inside 4.8 blocks while the charge is under 0.93, held at least until ready and in reach,
  and dropped for the swing. Not against a visible axe (it side steps an axe instead, `evasiveMovement`).
- Footwork (`updateMovement`): sprint in past 2.7 blocks, back off under 1.8, hold between and strafe, the strafe
  side flipping every 32 ticks. Retreat at 10 health or less for up to 60 ticks (then a 100 tick lockout) unless it can
  finish. Rush a player who looks away (`backPressure`). Contact pressure (inside 3.2 blocks and hit in the last 12
  ticks or the other player swinging) cancels retreat, eating and traps and fights.
- Golden apple (`consume`, `CombatPolicy`): wants one at 16 or less, or with no absorption under 19, or with no
  absorption before its first swing of the fight (so it eats at full health at the start of a round), only 7 (12
  health or less) or 8 blocks away, 20 ticks after its last damage. It stops eating closer than 5.5 blocks or when hit,
  unless 28 ticks are done and it has 12 health.
- Lava (`environmentalAction`, `chooseLava`, `continueTrap`): at 3.25 to 4.25 blocks, with more than 12 health, the
  other player not burning or in water, it plans lava on the floor cell under the other player's feet, aims at the top
  face of the block under it and pours once the look is within 3.6 degrees. The plan dies after 12 ticks, when the
  target moves 1.4 blocks off the cell, or for a swing. 70 ticks between pours. It scoops its own lava back once
  nobody has been within 2.8 blocks of it for 25 ticks and the other player is 5.5 or more away.
- Webs: the same opportunity (2.75 to 4.3 blocks), when lava is not chosen, a web in the other player's feet cell if
  it is in block reach, 32 ticks between webs. The web plan follows the target's cell.
- Water: on fire and out of lava, water at its own feet, scooped back afterwards. In a web it breaks the web with the
  sword. In lava it walks out to the nearest dry cell.
- The bow (8 to 22 blocks, or 5.2 to 18 on a webbed or eating player) is in the code but off by default: in the 40
  live rounds Dominance never held one.
- Also copied: the 4 tick wait after equipping an item on hard (1 on machine), its shield spam and attack shield
  memories (a player who raises the shield right after swinging, or in short pulses, gets sword pressure instead of the
  axe), and the jump over a 1 high block in its way (a 2 high one it side steps, a stand in for the path finder).

Not copied: pearls and rods (no kit item), the free cobblestone of `HunterCage` (needs a pearl thrower) and of the
path finder (bridging and climbing, never needed on the flat bench floor). The live audit's "free cobblestone cages"
were all lava meeting water, and the simulator's fluid rule makes those itself.

Measured, not from the jar: DOM_START_EAT (0.45, the share of rounds that open with the full health apple, live 18 of
40) and DOM_OPEN_EAT_CUT (12,19, that apple is dropped after so many ticks live, the jar's rules do not say why).

Settings (environment): DOM_LEVEL=hard|machine picks the level of the registered name `dominance`
(`dominance_machine` is always machine), DOM_BOW=1 lets it use the bow, DOM_EXACT_LOOK=0 turns with the action heads
instead of setting its look like the jar, DOM_DEBUG=1 counts its branches in `BRANCHES`.
"""

from __future__ import annotations

import os

import numpy as np

from . import actions as A
from . import constants as C
from . import items as I
from . import opponents as O
from .farmwatch import fit_to_mask
from .obs import shared_masks, view_angles, wrap_degrees
from .sim import look_vectors, ray_box_entry

REACTION = {"hard": 3, "machine": 1}
TURN = {"hard": 65.0, "machine": 360.0}
DEFAULT_LEVEL = os.environ.get("DOM_LEVEL", "hard").strip().lower() or "hard"
# The jar draws its bow at 8 to 22 blocks (and on a webbed or eating player at 5.2 to 18), but in the 40 live rounds it
# never held one (tools/live_behaviour.py), so the clone leaves it in the bag unless DOM_BOW=1.
USE_BOW = os.environ.get("DOM_BOW", "0") == "1"
# The jar eats at full health whenever a fight has not started (`wantsApple` with `engaged` false), which live happened
# in the first second of 18 of 40 rounds, not all of them (the bench's stop and start between rounds decide when the
# jar sees a fresh fight). This share of rounds opens with that apple. 1 is the jar's rule read literally.
START_EAT = float(os.environ.get("DOM_START_EAT", "0.45") or 0.45)
# The opening apple. Live, the jar's apple at full health in the first second of a round (18 of 40 rounds) was always
# dropped 12 to 19 ticks in, with nobody near, no arrow and no damage (tools/live_melee.py, the recordings). The jar's
# own rules do not say why (likely the bench's round reset reaching the hand after `start`), so this copies the
# measurement: an eat begun in the first second of a round ends after a uniform draw from this range. "0" turns it off.
_cut = [int(v) for v in (os.environ.get("DOM_OPEN_EAT_CUT", "12,19") or "0").split(",")]
OPEN_EAT_CUT = (_cut[0], _cut[-1]) if _cut[0] > 0 else None
DEBUG = os.environ.get("DOM_DEBUG", "0") == "1"
BRANCHES: dict = {}


def _tally(name: str, mask) -> None:
    if DEBUG:
        BRANCHES[name] = BRANCHES.get(name, 0) + int(np.count_nonzero(mask))

READY = 0.93
REACH = 3.0
BLOCK_RANGE = 4.5
SWING_TICKS = 6
NEVER = -100_000
_YAW_COARSE = np.flatnonzero(~A.FINE_YAW)
_PITCH_COARSE = np.flatnonzero(~A.FINE_PITCH)


class DomMemory:
    """What the clone remembers between decisions, per arena and seat."""

    INT_FIELDS = (
        "last_damage", "pressure_last", "pressure_prev", "last_strike", "retreat_ticks", "retreat_lockout",
        "shield_ready", "consume_ready", "web_ready", "lava_ready", "trap_retry", "trap_item", "trap_expires",
        "trap_pending", "crit_air", "axe_evade_until", "axe_evade_ready", "window_until", "fwd", "strafe", "sprint",
        "reclaim_ready", "reclaim_deadline", "water_deadline", "water_pending", "ranged_ready", "lava_left",
        "web_left", "water_left", "bow_side_until", "bow_side",
        # ShieldSpamMemory and AttackShieldMemory of the jar, on the other player's shield.
        "ss_raised", "ss_raised_at", "ss_seen", "ss_pulse1", "ss_pulse2", "ss_until",
        "as_swinging", "as_raised", "as_swing", "as_last", "as_cycle1", "as_cycle2", "as_until", "t_swing_at",
        "open_eat_until", "swap_until", "eat_pending",
    )

    def __init__(self, n: int) -> None:
        self.n = n
        self.tick = np.full((n, 2), -1, dtype=np.int64)
        self.prev_eff = np.full((n, 2), -1e9)
        for name in self.INT_FIELDS:
            setattr(self, name, np.zeros((n, 2), dtype=np.int64))
        self.engaged = np.zeros((n, 2), dtype=bool)
        self.retreating = np.zeros((n, 2), dtype=bool)
        self.trap_cell = np.zeros((n, 2, 3), dtype=np.int64)
        # Up to 2 lava sources of its own: cell, placed tick, last tick a player was near it, live flag.
        self.src_cell = np.zeros((n, 2, 2, 3), dtype=np.int64)
        self.src_placed = np.zeros((n, 2, 2), dtype=np.int64)
        self.src_useful = np.zeros((n, 2, 2), dtype=np.int64)
        self.src_on = np.zeros((n, 2, 2), dtype=bool)
        self.water_cell = np.zeros((n, 2, 3), dtype=np.int64)
        self.start_eat = np.ones((n, 2), dtype=bool)
        self.rng = np.random.default_rng(0xD0A1)

    def reset(self, rows: np.ndarray, seat: int) -> None:
        if len(rows) == 0:
            return
        self.prev_eff[rows, seat] = -1e9
        for name in self.INT_FIELDS:
            getattr(self, name)[rows, seat] = 0
        for name in ("last_damage", "pressure_last", "pressure_prev", "last_strike", "crit_air", "ss_seen", "ss_pulse1",
                     "ss_pulse2", "ss_until", "as_swing", "as_last", "as_cycle1", "as_cycle2", "as_until", "t_swing_at"):
            getattr(self, name)[rows, seat] = NEVER
        self.engaged[rows, seat] = False
        self.retreating[rows, seat] = False
        self.src_on[rows, seat] = False
        self.bow_side[rows, seat] = 1
        self.start_eat[rows, seat] = self.rng.random(len(rows)) < START_EAT


def _memory(sim) -> DomMemory:
    mem = sim.__dict__.get("dom_memory")
    if mem is None or mem.n != sim.n:
        mem = sim.dom_memory = DomMemory(sim.n)
    return mem


# The jar sets its look outright (`aim` -> `Facing.apply`, capped per tick by the difficulty's turn). The look heads
# of the simulator turn in coarse steps, which would leave the clone up to 10 degrees off where the jar is exact, so by
# default the clone sets its own yaw and pitch at the start of the decision (DOM_EXACT_LOOK=0 uses the heads instead).
EXACT_LOOK = os.environ.get("DOM_EXACT_LOOK", "1") != "0"


def _turn_to(a, rows, sim, seat, picked, point, limit):
    """Turn the given rows toward world points (one per row of `picked`), each axis capped at `limit` degrees."""
    if not len(rows):
        return
    eye = sim.eyes()[picked[rows], seat]
    yaw, pitch = view_angles(point[rows] - eye)
    ye = np.clip(wrap_degrees(yaw - sim.yaw[picked[rows], seat]), -limit, limit)
    pe = np.clip(pitch - sim.pitch[picked[rows], seat], -limit, limit)
    if EXACT_LOOK:
        sim.yaw[picked[rows], seat] = wrap_degrees(sim.yaw[picked[rows], seat] + ye)
        sim.pitch[picked[rows], seat] = np.clip(sim.pitch[picked[rows], seat] + pe, -90.0, 90.0)
        a[rows, A.YAW] = A.NEUTRAL_YAW
        a[rows, A.PITCH] = A.NEUTRAL_PITCH
        return
    a[rows, A.YAW] = _YAW_COARSE[A.nearest_index(A.SIM_YAW_STEP[_YAW_COARSE], ye)]
    a[rows, A.PITCH] = _PITCH_COARSE[A.nearest_index(A.SIM_PITCH_STEP[_PITCH_COARSE], pe)]


def _look_error(sim, seat, picked, point):
    """Angle in degrees between each row's look and the direction to its point."""
    eye = sim.eyes()[picked, seat]
    want = point - eye
    want = want / np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-9)
    look = sim.look()[picked, seat]
    return np.degrees(np.arccos(np.clip((want * look).sum(axis=1), -1.0, 1.0)))


def _first_tick_hits(sim, seat, picked, a):
    """Whether the look after the first tick of this decision's turn (half of it) meets the other body in reach.

    The simulator swings on the first tick of a decision, after half of the turn, so this is the swing that lands.
    """
    other = 1 - seat
    yaw = sim.yaw[picked, seat] + A.SIM_YAW_STEP[a[:, A.YAW]] / 2.0
    pitch = np.clip(sim.pitch[picked, seat] + A.SIM_PITCH_STEP[a[:, A.PITCH]] / 2.0, -90.0, 90.0)
    look = look_vectors(yaw, pitch)
    eye = sim.eyes()[picked, seat]
    half = C.PLAYER_WIDTH / 2.0
    low = sim.pos[picked, other] + np.array([-half, 0.0, -half])
    high = sim.pos[picked, other] + np.array([half, C.PLAYER_HEIGHT, half])
    hits, _entry = ray_box_entry(eye, look, low, high, REACH)
    return hits


def _place_ray(sim, seat, picked, a, rows, support):
    """Whether the look after the first tick of this decision's turn meets the top face of each row's support block.

    That is the jar's own test before it pours or webs (`placementHit`, the ray has to hit the block under the
    target cell on its top face), and it is what decides where the simulator puts the item.
    """
    out = np.zeros(len(picked), dtype=bool)
    if sim.world is None or not len(rows):
        return out
    yaw = sim.yaw[picked, seat] + A.SIM_YAW_STEP[a[:, A.YAW]] / 2.0
    pitch = np.clip(sim.pitch[picked, seat] + A.SIM_PITCH_STEP[a[:, A.PITCH]] / 2.0, -90.0, 90.0)
    eye = np.zeros((sim.n, 1, 3))
    look = np.zeros((sim.n, 1, 3))
    look[:, 0, 1] = -1.0
    eye[:, 0] = sim.eyes()[:, seat]
    eye[picked[rows], 0] = sim.eyes()[picked[rows], seat]
    look[picked[rows], 0] = look_vectors(yaw[rows], pitch[rows])
    hit, cell, _face, dist = sim.world.ray_block_many(eye, look, BLOCK_RANGE)
    got = hit[picked[rows], 0] & (cell[picked[rows], 0] == support[rows]).all(axis=1)
    point_y = eye[picked[rows], 0, 1] + look[picked[rows], 0, 1] * dist[picked[rows], 0]
    out[rows] = got & (point_y >= support[rows, 1] + 0.99)
    return out


def _box_distance(sim, seat, picked):
    """Distance from this seat's eye to the nearest point of the other body (vanilla's interaction reach test)."""
    other = 1 - seat
    eye = sim.eyes()[picked, seat]
    half = C.PLAYER_WIDTH / 2.0
    low = sim.pos[picked, other] + np.array([-half, 0.0, -half])
    high = sim.pos[picked, other] + np.array([half, C.PLAYER_HEIGHT, half])
    nearest = np.clip(eye, low, high)
    return np.linalg.norm(eye - nearest, axis=1)


def _keys(a, rows, fwd, strafe, sprint):
    """Set footwork keys on rows from analog inputs the way the jar sets them (forward over 0.8 sprints)."""
    if not len(rows):
        return
    fwd = np.broadcast_to(np.asarray(fwd, dtype=float), (len(rows),))
    strafe = np.broadcast_to(np.asarray(strafe, dtype=float), (len(rows),))
    a[rows, A.FORWARD] = np.select([fwd >= 0.3, fwd <= -0.3], [A.KEY_FORWARD, A.KEY_BACK], A.NEUTRAL_FORWARD)
    a[rows, A.STRAFE] = np.select([strafe >= 0.3, strafe <= -0.3], [A.KEY_LEFT, A.KEY_RIGHT], A.NEUTRAL_STRAFE)
    a[rows, A.SPRINT] = np.broadcast_to(np.asarray(sprint, dtype=np.int64), (len(rows),))


def _keys_toward(sim, seat, picked, a, rows, direction):
    """Footwork keys that walk the rows along a world direction (x, z) relative to their own facing."""
    if not len(rows):
        return
    yaw = np.radians(sim.yaw[picked[rows], seat])
    fx, fz = -np.sin(yaw), np.cos(yaw)
    rx, rz = -np.cos(yaw), -np.sin(yaw)
    d = direction[rows]
    fwd = d[:, 0] * fx + d[:, 1] * fz
    right = d[:, 0] * rx + d[:, 1] * rz
    a[rows, A.FORWARD] = np.select([fwd > 0.38, fwd < -0.38], [A.KEY_FORWARD, A.KEY_BACK], A.NEUTRAL_FORWARD)
    a[rows, A.STRAFE] = np.select([right > 0.38, right < -0.38], [A.KEY_RIGHT, A.KEY_LEFT], A.NEUTRAL_STRAFE)


def _cell_blocks(sim, picked, rows, cells):
    """Block ids at integer cells, one per row (loops, so only for the few rows that ask)."""
    out = np.zeros(len(picked), dtype=np.int64)
    if sim.world is None:
        return out
    for r in rows:
        x, y, z = (int(v) for v in cells[r])
        out[r] = sim.world.block(x, y, z, arena=int(picked[r]))
    return out


def _cells_get(sim, picked, rows, cells):
    """Raw cell values (block and fluid state) at integer cells, one per row."""
    out = np.zeros(len(picked), dtype=np.int64)
    if sim.world is None:
        return out
    for r in rows:
        x, y, z = (int(v) for v in cells[r])
        out[r] = sim.world.get(x, y, z, arena=int(picked[r]))
    return out


def dominance(sim, seat, rng, facts=None, rows=None, level: str | None = None):
    """One decision of the Dominance clone (hard unless DOM_LEVEL or `level` says machine)."""
    return _act(sim, seat, rng, facts, rows, (level or DEFAULT_LEVEL))


def dominance_machine(sim, seat, rng, facts=None, rows=None):
    """The Dominance clone on its machine setting: a decision every tick and no turn cap."""
    return _act(sim, seat, rng, facts, rows, "machine")


def _act(sim, seat, rng, facts, rows, level):
    from .world import blocks as B
    from .uhc_opponents import _finish, _legal

    picked = np.arange(sim.n) if rows is None else np.asarray(rows)
    n = len(picked)
    level = level if level in REACTION else "hard"
    cadence = REACTION[level]
    limit = TURN[level] * C.TICKS_PER_DECISION
    mem = _memory(sim)
    other = 1 - seat
    combat, items = sim.combat, sim.items
    now = np.asarray(sim.ticks)[picked].astype(np.int64)
    restart = (now < mem.tick[picked, seat]) | (mem.tick[picked, seat] < 0)
    mem.reset(picked[restart], seat)
    mem.tick[picked, seat] = now
    steps = np.zeros(n, dtype=np.int64)
    for k in range(C.TICKS_PER_DECISION):
        steps += (now + k) % cadence == 0
    full = steps > 0
    if facts is None:
        facts = O.read_facts(sim, seat)

    legal = _legal(sim, seat, picked)
    counts = items.count[picked, seat]
    me = sim.pos[picked, seat]
    them = sim.pos[picked, other]
    gap = them - me
    dist = np.linalg.norm(gap, axis=1)
    flat = np.maximum(np.hypot(gap[:, 0], gap[:, 2]), 1e-6)
    dy = gap[:, 1]
    hp = sim.hp[picked, seat]
    eff = hp + combat.absorption[picked, seat]
    t_eff = sim.hp[picked, other] + combat.absorption[picked, other]
    grounded = sim.on_ground[picked, seat]
    in_lava = combat.in_lava[picked, seat]
    in_web = combat.in_web[picked, seat]
    burning = combat.fire[picked, seat] > 0
    hazard = in_lava | in_web | burning

    # Damage taken since the last decision. An attack (not the floor burning) also feeds the combo memory.
    hurt = eff < mem.prev_eff[picked, seat] - 0.01
    mem.prev_eff[picked, seat] = eff
    if hurt.any():
        r = picked[hurt]
        mem.last_damage[r, seat] = now[hurt]
        attacked = hurt & ~in_lava & ~burning
        ra = picked[attacked]
        mem.pressure_prev[ra, seat] = mem.pressure_last[ra, seat]
        mem.pressure_last[ra, seat] = now[attacked]
    since_damage = now - mem.last_damage[picked, seat]
    since_hit = now - mem.pressure_last[picked, seat]
    combo_on = (since_hit <= 12) & (mem.pressure_last[picked, seat] - mem.pressure_prev[picked, seat] <= 24)

    # Placement results of last decision's presses: a bucket or web count that fell.
    lava_now = counts[:, I.LAVA_BUCKET]
    web_now = counts[:, I.COBWEB]
    water_now = counts[:, I.WATER_BUCKET]
    poured = (mem.trap_pending[picked, seat] == I.LAVA_BUCKET) & (lava_now < mem.lava_left[picked, seat])
    webbed = (mem.trap_pending[picked, seat] == I.COBWEB) & (web_now < mem.web_left[picked, seat])
    _tally("poured", poured)
    _tally("webbed", webbed)
    if poured.any():
        r = picked[poured]
        mem.lava_ready[r, seat] = now[poured] + 70
        slot = np.where(~mem.src_on[r, seat, 0], 0, 1)
        mem.src_cell[r, seat, slot] = mem.trap_cell[r, seat]
        mem.src_placed[r, seat, slot] = now[poured]
        mem.src_useful[r, seat, slot] = now[poured]
        mem.src_on[r, seat, slot] = True
    if webbed.any():
        mem.web_ready[picked[webbed], seat] = now[webbed] + 32
    done = poured | webbed
    if done.any():
        r = picked[done]
        mem.trap_item[r, seat] = 0
        mem.trap_retry[r, seat] = now[done] + 4
    watered = (mem.water_pending[picked, seat] == 1) & (water_now < mem.water_left[picked, seat])
    if watered.any():
        r = picked[watered]
        mem.water_pending[r, seat] = 2
        mem.water_deadline[r, seat] = now[watered] + 80
    scooped = (mem.water_pending[picked, seat] == 2) & (water_now > mem.water_left[picked, seat])
    expired = (mem.water_pending[picked, seat] == 2) & (now >= mem.water_deadline[picked, seat])
    unplaced = (mem.water_pending[picked, seat] == 1) & ~watered
    mem.water_pending[picked[scooped | expired | unplaced], seat] = 0
    mem.trap_pending[picked, seat] = 0
    mem.lava_left[picked, seat] = lava_now
    mem.web_left[picked, seat] = web_now
    mem.water_left[picked, seat] = water_now

    # The other player as the jar reads it.
    held_item = sim.uhc_hands.held[picked, seat]
    t_item = sim.uhc_hands.held[picked, other]
    t_weapon = sim.weapon[picked, other]
    t_raised = (sim.shield_ticks[picked, other] > 0) & (t_item == I.NO_ITEM) & (t_weapon <= C.AXE)
    t_blocking = sim.shield_active[picked, other] & t_raised
    t_look = sim.look()[picked, other]
    away = me - them
    shield_faces = t_look[:, 0] * away[:, 0] + t_look[:, 2] * away[:, 2] > 0.0
    t_eye = sim.eyes()[picked, other]
    my_eye = sim.eyes()[picked, seat]
    to_me = my_eye - t_eye
    to_me = to_me / np.maximum(np.linalg.norm(to_me, axis=1, keepdims=True), 1e-9)
    facing_us = (t_look * to_me).sum(axis=1)
    look_flat = t_look[:, [0, 2]] / np.maximum(np.linalg.norm(t_look[:, [0, 2]], axis=1, keepdims=True), 1e-9)
    toward = away[:, [0, 2]] / flat[:, None]
    back_facing = (look_flat * toward).sum(axis=1)
    t_axe = (t_weapon == C.AXE) & (t_item == I.NO_ITEM)
    t_eating = (items.input[picked, other] == I.GOLDEN_APPLE) & (items.use_ticks[picked, other] > 0)
    t_in_web = combat.in_web[picked, other]
    t_burning = (combat.fire[picked, other] > 0) | combat.in_lava[picked, other]
    t_wet = combat.in_water[picked, other]
    grounded_t = sim.on_ground[picked, other]
    ranged_threat = (
        ((t_weapon == C.BOW) & (sim.draw_ticks[picked, other] > 0))
        | ((t_weapon == C.CROSSBOW) & ((sim.load_ticks[picked, other] > 0) | sim.loaded[picked, other]))
    ) & (t_item == I.NO_ITEM)
    t_drawn = (((t_weapon == C.BOW) & (sim.draw_ticks[picked, other] >= 4)) | ((t_weapon == C.CROSSBOW) & sim.loaded[picked, other]))

    # The other player's shield habits (`trackShieldSpam`, `attackShield.observe`), once a decision.
    swung = sim.events["swings"][picked, other] > 0
    mem.t_swing_at[picked[swung], seat] = now[swung]
    t_swinging = now - mem.t_swing_at[picked, seat] < SWING_TICKS
    close6 = dist <= 6.0
    ss_known = close6 & (now - mem.ss_seen[picked, seat] <= 6)
    was = mem.ss_raised[picked, seat] == 1
    rise = ss_known & t_raised & ~was
    mem.ss_raised_at[picked[rise | (close6 & ~ss_known)], seat] = now[rise | (close6 & ~ss_known)]
    pulse = ss_known & ~t_raised & was & (now - mem.ss_raised_at[picked, seat] <= 8)
    if pulse.any():
        r = picked[pulse]
        mem.ss_pulse2[r, seat] = mem.ss_pulse1[r, seat]
        mem.ss_pulse1[r, seat] = now[pulse]
        two = pulse & (now - mem.ss_pulse2[picked, seat] <= 40)
        mem.ss_until[picked[two], seat] = now[two] + 80
    mem.ss_raised[picked[close6], seat] = t_raised[close6]
    mem.ss_seen[picked[close6], seat] = now[close6]
    stale = now - mem.as_last[picked, seat] > 10
    rs = picked[stale]
    mem.as_swing[rs, seat] = NEVER
    mem.as_cycle1[rs, seat] = NEVER
    mem.as_cycle2[rs, seat] = NEVER
    mem.as_until[rs, seat] = NEVER
    mem.as_raised[rs, seat] = 0
    start_swing = swung
    mem.as_swing[picked[start_swing], seat] = now[start_swing]
    cyc = t_raised & (mem.as_raised[picked, seat] == 0) & (now - mem.as_swing[picked, seat] >= 0) & (now - mem.as_swing[picked, seat] <= 10)
    if cyc.any():
        r = picked[cyc]
        mem.as_cycle2[r, seat] = mem.as_cycle1[r, seat]
        mem.as_cycle1[r, seat] = now[cyc]
        mem.as_swing[r, seat] = NEVER
        two = cyc & (now - mem.as_cycle2[picked, seat] <= 60)
        mem.as_until[picked[two], seat] = now[two] + 100
    mem.as_raised[picked, seat] = t_raised
    mem.as_last[picked, seat] = now
    spam_active = now < mem.ss_until[picked, seat]
    rhythm_active = now < mem.as_until[picked, seat]
    spammer = spam_active | rhythm_active
    sustained = t_blocking & t_raised & (now - mem.ss_raised_at[picked, seat] >= 10)

    # Its own hands.
    held = sim.weapon[picked, seat]
    melee_hand = (held <= C.AXE) & (held_item == I.NO_ITEM)
    period = C.TICKS_PER_SECOND / combat.attack_speed()[picked, seat]
    charge = np.clip((sim.attack_ticks[picked, seat] + 0.5) / period, 0.0, 1.0)
    strike_ready = charge >= READY
    has_axe = combat.weapon_left[picked, seat, C.AXE] > 0
    shield_up = (sim.shield_ticks[picked, seat] > 0) & melee_hand
    eating = (items.input[picked, seat] == I.GOLDEN_APPLE) & (items.use_ticks[picked, seat] > 0)
    drawing = (held == C.BOW) & (sim.draw_ticks[picked, seat] > 0) & (held_item == I.NO_ITEM)
    has_shield = combat.has_shield[picked, seat] & (sim.shield_disabled[picked, seat] == 0)
    regen = combat.effect_time[picked, seat, I.REGENERATION]
    absorb = combat.absorption[picked, seat]

    # Axe against a raised shield facing it, sword otherwise (`selectWeapon`).
    shield_chance = np.where(spammer, sustained, t_blocking | t_raised)
    want_axe = shield_faces & shield_chance & has_axe
    want_weapon = np.where(want_axe, C.AXE, C.SWORD)
    window = now < mem.window_until[picked, seat]
    want_weapon = np.where(window & ~t_raised, C.SWORD, want_weapon)
    swap = (held != want_weapon) | (held_item != I.NO_ITEM)
    axe_break = (held == C.AXE) & shield_chance & t_raised & shield_faces & t_blocking
    melee_ready = (dist <= REACH) & (strike_ready | axe_break) & ~(spammer & ~shield_chance & t_blocking & shield_faces)

    finish_adv = (hp > 6.0) & (hp <= 12.0) & (t_eff > 0.0) & (t_eff <= 8.0) & ~(in_lava | burning)
    # Combo mode, the parts that change play here.
    mode_ok = ~hazard & (hp >= 12.0)
    break_shield = mode_ok & want_axe & (dist <= 5.5) & (hp >= 14.0)
    spam_pressure = spam_active & (hp >= 14.0) & ~hazard
    interrupt_mode = mode_ok & ~break_shield & t_eating & (dist <= 18.0) & ~((since_damage < 8) & (hp < 18.0))
    web_mode = mode_ok & ~break_shield & ~interrupt_mode & t_in_web & (dist <= 18.0) & ~((since_damage < 8) & (hp < 18.0))
    finish_mode = mode_ok & ~break_shield & ~interrupt_mode & ~web_mode & (t_eff <= 8.0) & (hp >= 14.0) & (eff >= t_eff + 6.0) & (dist <= 14.0)
    pressure_mode = break_shield | interrupt_mode | web_mode | finish_mode

    a = A.neutral_actions(np.where(held <= C.AXE, held, C.SWORD))
    a[:, A.WEAPON] = A.WEAPON_KEEP
    codes = np.zeros(n, dtype=np.int64)
    press = np.zeros(n, dtype=bool)
    owned = np.zeros(n, dtype=bool)
    keep_use = np.zeros(n, dtype=bool)  # rows whose use key stays held (shield, eating, drawing)

    chest = them + np.array([0.0, C.PLAYER_HEIGHT / 2.0, 0.0])
    eye_target = them + np.array([0.0, C.EYE_HEIGHT, 0.0])
    strafe_slow = np.where((now // 32) % 2 == 0, 0.65, -0.65)
    strafe_fast = np.where((now // 7) % 2 == 0, 0.4, -0.4)
    strafe_press = np.where((now // 7) % 2 == 0, 0.48, -0.48)

    def take_weapon(rows_mask):
        rr = np.flatnonzero(rows_mask)
        a[rr, A.WEAPON] = A.WEAPON_ACTION[want_weapon[rr]]

    def strike(rows_mask, crit_hold_ok=True):
        """`tryMeleeNow` / the fast lane's strike on these rows: weapon first, then the swing when it lands."""
        rr = rows_mask.copy()
        take_weapon(rr)
        swapping = rr & swap
        go = rr & ~swapping & melee_ready
        _turn_to(a, np.flatnonzero(go), sim, seat, picked, chest, limit)
        # Crit hold: rising after a crit jump, close enough, hold the swing for the fall.
        rising = ~grounded & (sim.vel[picked, seat, 1] > -0.08) & (now - mem.crit_air[picked, seat] <= 11) & (dist <= 2.85)
        hold = go & rising & crit_hold_ok
        lands = go & ~hold & _first_tick_hits(sim, seat, picked, a)
        a[lands, A.ATTACK] = A.ATTACK_CLICK
        r = picked[lands]
        mem.last_strike[r, seat] = now[lands]
        mem.engaged[r, seat] = True
        if (lands & axe_break).any():
            mem.window_until[picked[lands & axe_break], seat] = now[lands & axe_break] + 60
        return rr & (swapping | go)

    # ---- 1. The fast melee lane (`tickFirstMelee`), every tick, on the live target.
    reach_ok = _box_distance(sim, seat, picked) <= REACH
    lane = ~in_lava & ~in_web & ~(burning & (hp < 12.0)) & reach_ok & (now > mem.last_strike[picked, seat])
    lane &= melee_ready | swap
    _tally("lane", lane)
    if lane.any():
        acted = strike(lane)
        owned |= lane
        mem.trap_item[picked[lane], seat] = 0
        hit_rows = np.flatnonzero(acted & (a[:, A.ATTACK] > 0))
        _keys(a, hit_rows, np.where(dist[hit_rows] > 2.4, 0.8, 0.15), strafe_fast[hit_rows], 0)

    # ---- 2. Contact pressure (`tickCommittedPressure`), every tick.
    contact = (dist <= 3.2) & (np.abs(dy) <= 1.5) & (hp > 6.0) & ((since_hit <= 12) | t_swinging)
    finish = finish_adv & (dist <= 4.5) & (np.abs(dy) <= 1.5)
    shared_web = in_web & t_in_web & (flat <= 1.2) & (dist <= 3.2)
    rhythm = rhythm_active & (dist <= 4.5) & (np.abs(dy) <= 1.5) & (hp > 6.0)
    press_rows = ~owned & (contact | finish | shared_web | rhythm) & ~in_lava & ~burning
    _tally("pressure", press_rows)
    if press_rows.any():
        r = picked[press_rows]
        mem.retreating[r, seat] = False
        mem.retreat_ticks[r, seat] = 0
        mem.trap_item[r, seat] = 0
        rows_ = np.flatnonzero(press_rows)
        _turn_to(a, rows_, sim, seat, picked, eye_target, limit)
        sw = press_rows & shared_web
        _keys(a, np.flatnonzero(sw), np.where(dist[sw] > 2.3, 0.6, 0.0), 0.0, 0)
        st = np.flatnonzero(press_rows & ~shared_web)
        fwd = np.select([dist[st] > 2.4, dist[st] < 1.5], [1.0, 0.05], 0.3)
        _keys(a, st, fwd, strafe_press[st], (fwd > 0.8).astype(np.int64))
        strike(press_rows & (dist <= 3.2))
        owned |= press_rows

    # ---- 3. Hazards (`tickLocalRescue`, `tickFireResponse`, `recoverFireWater`).
    lava_rows = np.flatnonzero(~owned & in_lava)
    for rr in lava_rows:
        arena = int(picked[rr])
        x0, y0, z0 = (int(np.floor(v)) for v in me[rr])
        best, best_d = None, 1e9
        for dx in range(-3, 4):
            for dz in range(-3, 4):
                if dx == 0 and dz == 0:
                    continue
                cx, cz = x0 + dx, z0 + dz
                feet = sim.world.block(cx, y0, cz, arena=arena) if sim.world is not None else B.AIR
                head = sim.world.block(cx, y0 + 1, cz, arena=arena) if sim.world is not None else B.AIR
                if feet in (B.LAVA,) or head in (B.LAVA,):
                    continue
                d = dx * dx + dz * dz
                if d < best_d:
                    best, best_d = (cx + 0.5 - me[rr, 0], cz + 0.5 - me[rr, 2]), d
        if best is not None:
            v = np.array([best])
            v = v / max(np.linalg.norm(v), 1e-6)
            point = me[rr : rr + 1].copy()
            point[0, 0] += v[0, 0] * 3.0
            point[0, 2] += v[0, 1] * 3.0
            point[0, 1] += 1.4
            pts = np.repeat(point, n, axis=0)
            _turn_to(a, np.array([rr]), sim, seat, picked, pts, 180.0)
            a[rr, A.FORWARD] = A.KEY_FORWARD
            a[rr, A.STRAFE] = A.NEUTRAL_STRAFE
            a[rr, A.SPRINT] = 1
            a[rr, A.JUMP] = 1
        owned[rr] = True
    web_rows = np.flatnonzero(~owned & in_web)
    if len(web_rows):
        # Break the web it stands in with the sword (`TrapRescue` and its miner).
        targets = np.zeros((n, 3))
        for rr in web_rows:
            arena = int(picked[rr])
            x0, y0, z0 = (int(np.floor(v)) for v in me[rr])
            found = None
            for cy in (y0, y0 + 1):
                for cx, cz in ((x0, z0), (x0 + 1, z0), (x0 - 1, z0), (x0, z0 + 1), (x0, z0 - 1)):
                    if sim.world is not None and sim.world.block(cx, cy, cz, arena=arena) == B.COBWEB:
                        if abs(cx + 0.5 - me[rr, 0]) < 0.8 + 0.3 and abs(cz + 0.5 - me[rr, 2]) < 0.8 + 0.3:
                            found = (cx + 0.5, cy + 0.5, cz + 0.5)
                            break
                if found:
                    break
            targets[rr] = found if found else (me[rr, 0], me[rr, 1] + 0.5, me[rr, 2])
        _turn_to(a, web_rows, sim, seat, picked, targets, 180.0)
        a[web_rows, A.WEAPON] = A.WEAPON_ACTION[C.SWORD]
        a[web_rows, A.ATTACK] = A.ATTACK_CLICK
        a[web_rows, A.FORWARD] = A.NEUTRAL_FORWARD
        a[web_rows, A.SPRINT] = 0
        owned[web_rows] = True
    douse = ~owned & burning & ~in_lava & grounded & legal[:, I.WATER_BUCKET] & ~combat.in_water[picked, seat]
    if douse.any():
        rr = np.flatnonzero(douse)
        pitch_err = 90.0 - sim.pitch[picked[rr], seat]
        a[rr, A.PITCH] = _PITCH_COARSE[A.nearest_index(A.SIM_PITCH_STEP[_PITCH_COARSE], pitch_err)]
        a[rr, A.FORWARD] = A.NEUTRAL_FORWARD
        a[rr, A.STRAFE] = A.NEUTRAL_STRAFE
        a[rr, A.SPRINT] = 0
        codes[rr] = I.WATER_BUCKET
        settled = np.abs(pitch_err) < 4.0
        go = rr[settled & (items.input[picked[rr], seat] != I.WATER_BUCKET)]
        press[go] = True
        r = picked[go]
        mem.water_pending[r, seat] = 1
        mem.water_cell[r, seat] = np.floor(me[go]).astype(np.int64)
        owned |= douse
    refill = (
        ~owned & (mem.water_pending[picked, seat] == 2) & ~burning & (now < mem.water_deadline[picked, seat])
        & legal[:, I.EMPTY_BUCKET] & grounded
    )
    if refill.any():
        rr = np.flatnonzero(refill)
        cell = mem.water_cell[picked[rr], seat]
        point = np.zeros((n, 3))
        point[rr] = cell + 0.5
        point[rr, 1] = cell[:, 1] + 0.2
        _turn_to(a, rr, sim, seat, picked, point, 180.0)
        err = _look_error(sim, seat, picked, point)
        codes[rr] = I.EMPTY_BUCKET
        go = rr[(err[rr] < 4.0) & (items.input[picked[rr], seat] != I.EMPTY_BUCKET)]
        press[go] = True
        owned |= refill

    # ---- 4. A trap plan in progress (`continueTrap`), every tick.
    trap = ~owned & (mem.trap_item[picked, seat] != 0)
    if trap.any():
        item = mem.trap_item[picked, seat]
        is_web = item == I.COBWEB
        # A web plan follows the target's feet.
        feet = np.floor(them).astype(np.int64)
        wr = picked[trap & is_web]
        mem.trap_cell[wr, seat] = feet[trap & is_web]
        cell = mem.trap_cell[picked, seat]
        bottom = cell.astype(float) + np.array([0.5, 0.0, 0.5])
        off_cell = np.linalg.norm(them - bottom, axis=1) > np.where(is_web, 2.4, 1.4)
        own_close = (item == I.LAVA_BUCKET) & (np.linalg.norm(me - bottom, axis=1) < 3.25)
        cancel_melee = (dist < 2.5) | ((dist <= 3.0) & melee_hand & melee_ready)
        valid = (
            (now < mem.trap_expires[picked, seat]) & ~off_cell & ~hazard & ~mem.retreating[picked, seat]
            & (hp > 12.0) & ~combo_on & legal[np.arange(n), np.maximum(item, 0)] & ~cancel_melee & ~own_close
        )
        dead = trap & ~valid
        if DEBUG:
            lv = item == I.LAVA_BUCKET
            for nm, m in (("expired", now >= mem.trap_expires[picked, seat]), ("off_cell", off_cell), ("hazard", hazard),
                          ("retreat", mem.retreating[picked, seat]), ("low_hp", hp <= 12.0), ("combo", combo_on),
                          ("melee", cancel_melee), ("own_close", own_close)):
                _tally("trap_dead_%s_%s" % ("lava" if True else "", nm), dead & lv & m)
                _tally("trap_dead_web_%s" % nm, dead & ~lv & m)
        mem.trap_item[picked[dead], seat] = 0
        mem.trap_retry[picked[dead], seat] = now[dead] + 4
        go = trap & valid
        if go.any():
            rr = np.flatnonzero(go)
            hit_point = bottom.copy()
            hit_point[:, 1] = cell[:, 1] - 0.02
            ok = np.linalg.norm(my_eye - hit_point, axis=1) <= BLOCK_RANGE
            blocks = _cells_get(sim, picked, rr, cell)
            ok &= (blocks == B.AIR) | ~np.isin(np.arange(n), rr)
            bad = go & ~ok
            mem.trap_item[picked[bad], seat] = 0
            mem.trap_retry[picked[bad], seat] = now[bad] + 4
            go &= ok
            rr = np.flatnonzero(go)
            _turn_to(a, rr, sim, seat, picked, hit_point, limit)
            _keys(a, rr, 0.0, 0.0, 0)
            codes[rr] = item[rr]
            on_face = _place_ray(sim, seat, picked, a, rr, cell - np.array([0, 1, 0]))
            fire = rr[on_face[rr] & (items.input[picked[rr], seat] != item[rr])]
            press[fire] = True
            mem.trap_pending[picked[fire], seat] = item[fire]
            owned |= go

    # ---- 5. The melee opportunity (`tickMeleeOpportunity`), every tick, inside 3 blocks.
    using_other = eating | drawing
    opp_lane = (
        ~owned & (dist <= REACH) & (hp >= 12.0) & ~hazard & ~mem.retreating[picked, seat] & ~using_other
        & (now > mem.last_strike[picked, seat])
    )
    if opp_lane.any():
        # A raised shield stays up unless the swing is ready (or the other player looks away).
        keep_shield = opp_lane & shield_up & ~(back_facing < -0.15) & ~spam_pressure & ~(break_shield | melee_ready)
        keep_use |= keep_shield
        go = opp_lane & ~keep_shield
        acted = strike(go)
        owned |= opp_lane & (acted | keep_shield)

    # ---- 6. Between decision ticks the footwork carries over.
    cut_open = eating & (mem.open_eat_until[picked, seat] > 0) & (now >= mem.open_eat_until[picked, seat])
    if cut_open.any():
        r = picked[cut_open]
        mem.open_eat_until[r, seat] = 0
        mem.consume_ready[r, seat] = now[cut_open] + 30
        mem.start_eat[r, seat] = False
        eating = eating & ~cut_open
    gap_rows = np.flatnonzero(~owned & ~full)
    _tally("trap", trap)
    _tally("opp_lane", opp_lane & owned)
    _tally("hazard_lava", np.isin(np.arange(n), lava_rows))
    _tally("hazard_web", np.isin(np.arange(n), web_rows))
    _tally("gap", np.isin(np.arange(n), gap_rows))
    if len(gap_rows):
        a[gap_rows, A.FORWARD] = mem.fwd[picked[gap_rows], seat]
        a[gap_rows, A.STRAFE] = mem.strafe[picked[gap_rows], seat]
        a[gap_rows, A.SPRINT] = mem.sprint[picked[gap_rows], seat]
        keep_use[gap_rows] |= (shield_up | eating | drawing)[gap_rows]
        pend = (mem.eat_pending[picked, seat] == 1) & (held_item == I.GOLDEN_APPLE)
        codes[gap_rows] = np.where((eating | pend)[gap_rows], I.GOLDEN_APPLE, codes[gap_rows])
        press[gap_rows] |= (eating | pend)[gap_rows]
        owned[gap_rows] = True

    # ---- 7. A full decision.
    dec = ~owned
    if dec.any():
        rows_ = np.flatnonzero(dec)
        _turn_to(a, rows_, sim, seat, picked, eye_target, limit)
        # Footwork (`updateMovement`).
        wants_retreat = ~finish_adv & (hp <= 10.0) & (now >= mem.retreat_lockout[picked, seat]) & (mem.retreat_ticks[picked, seat] < 60)
        r_on = dec & wants_retreat
        mem.retreating[picked[r_on], seat] = True
        mem.retreat_ticks[picked[r_on], seat] += steps[r_on]
        r_off = dec & ~wants_retreat & mem.retreating[picked, seat]
        mem.retreating[picked[r_off], seat] = False
        mem.retreat_ticks[picked[r_off], seat] = 0
        mem.retreat_lockout[picked[r_off], seat] = now[r_off] + 100
        r_max = dec & (mem.retreat_ticks[picked, seat] >= 60)
        mem.retreating[picked[r_max], seat] = False
        mem.retreat_ticks[picked[r_max], seat] = 0
        mem.retreat_lockout[picked[r_max], seat] = now[r_max] + 100
        retreating = mem.retreating[picked, seat]
        back_pressure = (back_facing < -0.15) & (hp >= 12.0) & ~hazard & ~retreating
        axe_pressure = ~(break_shield & t_raised) & t_axe & (dist < 4.4) & (facing_us > 0.5)
        feint_now = axe_pressure & (now >= mem.axe_evade_ready[picked, seat]) & (shield_up | ~strike_ready | (dist < 2.2) | t_swinging)
        fr = picked[dec & feint_now]
        mem.axe_evade_until[fr, seat] = now[dec & feint_now] + 7
        mem.axe_evade_ready[fr, seat] = now[dec & feint_now] + 22
        evading = axe_pressure & (now < mem.axe_evade_until[picked, seat])
        bow_threat = t_drawn & (dist >= 5.0) & (dist <= 24.0) & (facing_us > 0.65)

        m_spam = np.flatnonzero(dec & spam_pressure & ~retreating)
        _keys(a, m_spam, np.where(dist[m_spam] > 1.8, 1.0, 0.35), 0.0, (dist[m_spam] > 1.8).astype(np.int64))
        back_pressure &= ~(spam_pressure & ~retreating)
        m_back = np.flatnonzero(dec & back_pressure)
        _keys(a, m_back, np.where(dist[m_back] > 2.15, 1.0, 0.25), 0.0, (dist[m_back] > 2.15).astype(np.int64))
        not_spam = ~(spam_pressure & ~retreating)
        m_ret = np.flatnonzero(dec & ~back_pressure & retreating)
        _keys(a, m_ret, np.where(dist[m_ret] < 10.0, -0.9, 0.0), strafe_slow[m_ret] * 0.3, 0)
        m_axe = dec & not_spam & ~back_pressure & ~retreating & evading
        if m_axe.any():
            side = np.stack([-toward[:, 1], toward[:, 0]], axis=1) * mem.bow_side[picked, seat][:, None]
            direction = toward * 0.8 + side
            direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
            _keys_toward(sim, seat, picked, a, np.flatnonzero(m_axe), direction)
            a[m_axe, A.SPRINT] = 0
        m_bow = dec & not_spam & ~back_pressure & ~retreating & ~evading & bow_threat
        if m_bow.any():
            flip = m_bow & (now >= mem.bow_side_until[picked, seat])
            mem.bow_side[picked[flip], seat] *= -1
            mem.bow_side_until[picked[flip], seat] = now[flip] + 9 + rng.integers(0, 9, int(flip.sum()))
            tw = -toward
            side = np.stack([-tw[:, 1], tw[:, 0]], axis=1) * mem.bow_side[picked, seat][:, None]
            direction = side + tw * np.where(dist > 10.0, 0.45, -0.15)[:, None]
            direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
            _keys_toward(sim, seat, picked, a, np.flatnonzero(m_bow), direction)
        m_norm = np.flatnonzero(dec & not_spam & ~back_pressure & ~retreating & ~evading & ~bow_threat)
        d_ = dist[m_norm]
        fwd = np.select([d_ > 2.7, d_ < 1.8], [1.0, -0.35], 0.1)
        st = np.where(d_ > 2.7, strafe_slow[m_norm] * 0.35, strafe_slow[m_norm])
        _keys(a, m_norm, fwd, st, (fwd > 0.8).astype(np.int64))
        # Crit jump.
        to_ready = np.ceil(np.maximum(READY - charge, 0.0) * period)
        crit_jump = (
            dec & grounded & ~hazard & melee_hand & ~retreating & ~(t_raised & shield_faces) & ~break_shield
            & (dist >= 0.8) & (dist <= 3.4) & (to_ready >= 2) & (to_ready <= 6)
        )
        a[crit_jump, A.JUMP] = 1
        mem.crit_air[picked[crit_jump], seat] = now[crit_jump]

        # What its hands are doing (`bot.isUsingItem()` branch).
        threat = (~axe_pressure & (dist < 5.5)) | ranged_threat
        sh = dec & shield_up
        if sh.any():
            elapsed = sim.shield_ticks[picked, seat]
            hold = np.where(elapsed < 12, threat | (dist < 6.0), ~(strike_ready & (dist <= 3.0)) & threat & (elapsed < 28))
            keep = sh & ~back_pressure & ~spam_pressure & ~(break_shield | melee_ready) & ~axe_pressure & hold
            keep_use |= keep
            owned |= keep
            mem.shield_ready[picked[sh & ~keep], seat] = now[sh & ~keep] + 4
        ea = dec & ~owned & eating
        if ea.any():
            elapsed = items.use_ticks[picked, seat]
            combo_cut = (interrupt_mode | False) & (hp >= 18.0) & (elapsed < 24)
            stop = hazard | (~((elapsed >= 28) & (hp >= 12.0)) & ((dist < 5.5) | (since_damage < 12) | ((hp <= 8.0) & (dist < 7.0))))
            go_on = ea & ~combo_cut & ~stop
            codes[go_on] = I.GOLDEN_APPLE
            press[go_on] = True
            stand = go_on & ~mem.engaged[picked, seat]
            _keys(a, np.flatnonzero(stand), 0.0, 0.0, 0)
            a[go_on, A.SPRINT] = 0
            owned |= go_on
            cut = ea & ~go_on
            mem.consume_ready[picked[cut], seat] = now[cut] + 30
        dr = dec & ~owned & drawing
        if dr.any():
            keep_draw = dr & ~(dist < 4.5) & ~hazard & (since_damage >= 8)
            aim_pt = them + np.array([0.0, 1.25, 0.0])
            aim_pt[:, 1] += 0.025 * (dist / 3.0) ** 2
            _turn_to(a, np.flatnonzero(keep_draw), sim, seat, picked, aim_pt, limit)
            release = keep_draw & (sim.draw_ticks[picked, seat] >= 20)
            keep_use |= keep_draw & ~release
            mem.ranged_ready[picked[release], seat] = now[release] + 6
            mem.engaged[picked[release], seat] = True
            owned |= keep_draw
            drop = dr & ~keep_draw
            mem.ranged_ready[picked[drop], seat] = now[drop] + 10

        # tryMeleeNow inside 3 blocks.
        close = dec & ~owned & (dist <= 3.0)
        if close.any():
            acted = strike(close)
            owned |= close & acted
        # Eat (`consume`).
        wants_apple = (regen < 20) & ((hp <= 16.0) | ((absorb < 1.0) & ((hp < 19.0) | (~mem.engaged[picked, seat] & mem.start_eat[picked, seat]))))
        safe = ~hazard & (since_damage >= 20) & (dist >= np.where(hp <= 12.0, 7.0, 8.0))
        defer = mem.engaged[picked, seat] & pressure_mode & (hp >= 18.0)
        eat = dec & ~owned & ~defer & ~(finish_adv & (dist < 14.0)) & (now >= mem.consume_ready[picked, seat]) & wants_apple & safe & legal[:, I.GOLDEN_APPLE]
        if eat.any():
            if OPEN_EAT_CUT is not None:
                first = eat & (now < 20)
                mem.open_eat_until[picked[first], seat] = now[first] + rng.integers(OPEN_EAT_CUT[0], OPEN_EAT_CUT[1] + 1, int(first.sum()))
            codes[eat] = I.GOLDEN_APPLE
            press[eat] = True
            mem.eat_pending[picked[eat], seat] = 1
            _keys(a, np.flatnonzero(eat), 0.0, 0.0, 0)
            owned |= eat
        # Lava or a web (`environmentalAction`).
        chance = (
            dec & ~owned & ~hazard & ~retreating & ~using_other & (hp > 12.0) & (dist >= 2.75) & (dist <= 4.3)
            & (now >= mem.trap_retry[picked, seat]) & (mem.trap_item[picked, seat] == 0)
        )
        if chance.any():
            rr = np.flatnonzero(chance)
            feet = np.floor(them).astype(np.int64)
            bottom = feet.astype(float) + np.array([0.5, 0.0, 0.5])
            hit_point = bottom.copy()
            hit_point[:, 1] = feet[:, 1] - 0.02
            blocks = _cells_get(sim, picked, rr, feet)
            support = _cell_blocks(sim, picked, rr, feet - np.array([0, 1, 0]))
            placeable = np.zeros(n, dtype=bool)
            placeable[rr] = (blocks[rr] == B.AIR) & (support[rr] != B.AIR) & (support[rr] != B.WATER) & (support[rr] != B.LAVA)
            placeable &= np.linalg.norm(my_eye - hit_point, axis=1) <= BLOCK_RANGE
            lava_pick = (
                chance & placeable & legal[:, I.LAVA_BUCKET] & (now >= mem.lava_ready[picked, seat]) & ~t_burning & ~t_wet
                & (dist >= 3.25) & (dist <= 4.25) & (np.linalg.norm(me - bottom, axis=1) >= 3.25)
            )
            web_pick = (
                chance & ~lava_pick & placeable & legal[:, I.COBWEB] & (now >= mem.web_ready[picked, seat]) & ~t_in_web & ~t_wet
                & (np.linalg.norm(my_eye - (bottom + np.array([0.0, 0.5, 0.0])), axis=1) <= BLOCK_RANGE)
            )
            plan = lava_pick | web_pick
            _tally("plan_lava", lava_pick)
            _tally("plan_web", web_pick)
            _tally("chance", chance)
            _tally("chance_placeable", chance & placeable)
            _tally("chance_lava_dist", chance & (dist >= 3.25) & (dist <= 4.25))
            if DEBUG:
                cm = np.zeros(n, dtype=bool); cm[rr] = True
                _tally("chance_cell_air", cm & (blocks == B.AIR))
                _tally("chance_support_ok", cm & (support != B.AIR) & (support != B.WATER) & (support != B.LAVA))
                _tally("chance_in_reach", cm & (np.linalg.norm(my_eye - hit_point, axis=1) <= BLOCK_RANGE))
                _tally("chance_target_air", cm & ~grounded_t)
                for v in np.unique(blocks[rr]):
                    _tally("cellval_%d_%d" % (int(v) & 0xFF, int(v) >> 8), cm & (blocks == v))
            if plan.any():
                r = picked[plan]
                mem.trap_item[r, seat] = np.where(lava_pick[plan], I.LAVA_BUCKET, I.COBWEB)
                mem.trap_cell[r, seat] = feet[plan]
                mem.trap_expires[r, seat] = now[plan] + 12
                rp = np.flatnonzero(plan)
                _turn_to(a, rp, sim, seat, picked, hit_point, limit)
                _keys(a, rp, 0.0, 0.0, 0)
                codes[rp] = mem.trap_item[picked[rp], seat]
                on_face = _place_ray(sim, seat, picked, a, rp, feet - np.array([0, 1, 0]))
                fire = rp[on_face[rp]]
                press[fire] = True
                mem.trap_pending[picked[fire], seat] = codes[fire]
                owned |= plan
        # Combo: the bow on a webbed or eating player at 5.2 to 18, else melee inside 3.2.
        combo = dec & ~owned & (interrupt_mode | web_mode)
        ranged = USE_BOW & combo & (dist >= 5.2) & (dist <= 18.0) & (now >= mem.ranged_ready[picked, seat]) & (sim.ammo[picked, seat] > 0) & combat.has_bow[picked, seat]
        if ranged.any():
            a[ranged, A.WEAPON] = A.WEAPON_ACTION[C.BOW]
            keep_use |= ranged & (held == C.BOW)
            aim_pt = them + np.array([0.0, 1.25, 0.0])
            _turn_to(a, np.flatnonzero(ranged), sim, seat, picked, aim_pt, limit)
            owned |= ranged
        cm = dec & ~owned & pressure_mode & (dist <= 3.2)
        if cm.any():
            owned |= cm & strike(cm)
        # Scoop its own lava back (`recoverFluid`).
        rec = dec & ~owned & grounded & ~hazard & (now >= mem.reclaim_ready[picked, seat]) & legal[:, I.EMPTY_BUCKET] & (hp > 8.0) & ~((dist < 7.0) & (hp < 14.0)) & (dist >= 5.5) & (since_damage >= 25)
        if rec.any() or mem.src_on[picked, seat].any():
            for s in (0, 1):
                on = mem.src_on[picked, seat, s]
                if not on.any():
                    continue
                cell = mem.src_cell[picked, seat, s]
                centre = cell.astype(float) + 0.5
                bottom = cell.astype(float) + np.array([0.5, 0.0, 0.5])
                near = on & ((np.linalg.norm(them - bottom, axis=1) < 2.8) | (np.linalg.norm(me - bottom, axis=1) < 2.8))
                mem.src_useful[picked[near], seat, s] = now[near]
                live = np.zeros(n, dtype=bool)
                rr = np.flatnonzero(on)
                got = _cells_get(sim, picked, rr, cell)
                live[rr] = got[rr] == B.LAVA_SOURCE
                gone_src = on & ~live
                mem.src_on[picked[gone_src], seat, s] = False
                ok = (
                    rec & live & (now - mem.src_placed[picked, seat, s] >= 30) & (now - mem.src_useful[picked, seat, s] >= 25)
                    & (np.linalg.norm(my_eye - centre, axis=1) <= BLOCK_RANGE - 0.1)
                )
                if ok.any():
                    rr = np.flatnonzero(ok)
                    _turn_to(a, rr, sim, seat, picked, centre, limit)
                    _keys(a, rr, 0.0, 0.0, 0)
                    codes[rr] = I.EMPTY_BUCKET
                    err = _look_error(sim, seat, picked, centre)
                    fire = rr[(err[rr] < 4.0) & (items.input[picked[rr], seat] != I.EMPTY_BUCKET)]
                    press[fire] = True
                    owned |= ok
                    rec &= ~ok
        # The shield between swings, or the bow at range, or melee.
        guard = ((~axe_pressure & (dist < 4.8) & ~strike_ready) | (ranged_threat & (dist < 18.0))) & ~back_pressure & ~spam_pressure
        sh_go = dec & ~owned & guard & (now >= mem.shield_ready[picked, seat]) & has_shield
        if sh_go.any():
            need = sh_go & (dist < 5.5) & swap
            take_weapon(need)
            up = sh_go & ~need
            keep_use |= up
            owned |= sh_go
        far_bow = (
            USE_BOW & dec & ~owned & (now >= mem.ranged_ready[picked, seat]) & (dist > 8.0) & (dist < 22.0)
            & (sim.ammo[picked, seat] > 0) & combat.has_bow[picked, seat]
        )
        if far_bow.any():
            a[far_bow, A.WEAPON] = A.WEAPON_ACTION[C.BOW]
            keep_use |= far_bow & (held == C.BOW)
            aim_pt = them + np.array([0.0, 1.25, 0.0])
            aim_pt[:, 1] += 0.025 * (dist / 3.0) ** 2
            _turn_to(a, np.flatnonzero(far_bow), sim, seat, picked, aim_pt, limit)
            owned |= far_bow
        rest = dec & ~owned
        _tally("full", dec)
        _tally("full_eat_start", eat)
        _tally("full_guard", sh_go)
        _tally("full_rest", rest)
        _tally("full_retreat", dec & retreating)
        _tally("full_axe_evade", m_axe)
        _tally("full_spam", np.isin(np.arange(n), m_spam))
        near = dec & (dist < 4.8)
        _tally("dbg_near", near)
        _tally("dbg_near_t_axe", near & t_axe)
        _tally("dbg_near_axe_pressure", near & axe_pressure)
        _tally("dbg_near_facing", near & (facing_us > 0.5))
        _tally("dbg_shield_keep", sh & keep_use)
        _tally("dbg_shield_up_dec", dec & shield_up)
        _tally("dbg_gap_shield", np.isin(np.arange(n), gap_rows) & shield_up)
        if rest.any():
            strike(rest)
        # Keep the footwork of this full decision for the ticks until the next one.
        rd = picked[dec]
        mem.fwd[rd, seat] = a[dec, A.FORWARD]
        mem.strafe[rd, seat] = a[dec, A.STRAFE]
        mem.sprint[rd, seat] = a[dec, A.SPRINT]

    if DEBUG:
        ready_reach = reach_ok & strike_ready & melee_hand & (dist <= REACH)
        swung = a[:, A.ATTACK] > 0
        _tally("dbg_rr", ready_reach)
        _tally("dbg_rr_swung", ready_reach & swung)
        _tally("dbg_rr_shield", ready_reach & ~swung & keep_use)
        _tally("dbg_rr_retreat", ready_reach & ~swung & mem.retreating[picked, seat])
        _tally("dbg_rr_hazard", ready_reach & ~swung & hazard)
        _tally("dbg_rr_crithold", ready_reach & ~swung & ~grounded)
        _tally("dbg_rr_lowhp", ready_reach & ~swung & (hp < 12.0))
        _tally("dbg_rr_owned_gap", ready_reach & ~swung & np.isin(np.arange(n), gap_rows))
        _tally("dbg_any_reach", reach_ok)
        _tally("dbg_swung", swung)
        _tally("dbg_decisions", np.ones(n, dtype=bool))
    # `move`: walking into a block, the jar jumps (a 1 high block), and its path finder walks round a 2 high one. The
    # clone has no path finder, so it side steps a 2 high block toward the target's side.
    if sim.world is not None:
        speed = np.hypot(sim.vel[picked, seat, 0], sim.vel[picked, seat, 2])
        pushing = (a[:, A.FORWARD] == A.KEY_FORWARD) & grounded & (speed < 0.12) & (dist > 1.5)
        for rr in np.flatnonzero(pushing):
            arena = int(picked[rr])
            ahead = me[rr, [0, 2]] + toward[rr] * -0.8
            cx, cz = int(np.floor(ahead[0])), int(np.floor(ahead[1]))
            fy = int(np.floor(me[rr, 1] + 1e-6))
            low = sim.world.block(cx, fy, cz, arena=arena)
            high = sim.world.block(cx, fy + 1, cz, arena=arena)
            solid_low = low not in (B.AIR, B.WATER, B.LAVA, B.COBWEB)
            solid_high = high not in (B.AIR, B.WATER, B.LAVA, B.COBWEB)
            if solid_low and not solid_high:
                a[rr, A.JUMP] = 1
            elif solid_low or solid_high:
                a[rr, A.STRAFE] = A.KEY_LEFT if (now[rr] // 20) % 2 == 0 else A.KEY_RIGHT
                a[rr, A.JUMP] = 1
    # An apple held while the jar waits out its equip counts as a pending eat until it bites or the apple goes away.
    mem.eat_pending[picked[(codes != I.GOLDEN_APPLE) | eating], seat] = 0
    # `equip` of a non weapon item makes the jar wait 4 ticks on hard (1 on machine) before it can use it.
    newly = (codes != I.NO_ITEM) & (codes != held_item)
    mem.swap_until[picked[newly], seat] = now[newly] + (4 if level == "hard" else 1)
    waiting = (codes != I.NO_ITEM) & (now < mem.swap_until[picked, seat])
    press &= ~waiting
    mem.trap_pending[picked[waiting], seat] = 0
    # The use key: shield, eating and a bow draw are holds. An item press comes from `press`.
    a[:, A.USE] = 0
    a[keep_use & (codes == I.NO_ITEM), A.USE] = 1
    a[codes != I.NO_ITEM, A.ATTACK] = 0
    a[a[:, A.USE] == 1, A.SPRINT] = 0
    masks = shared_masks(sim, seat, picked, facts)
    # The jar can jump out of lava wherever it stands, and the masks only allow a jump on the ground or in water.
    jump = a[:, A.JUMP].copy()
    a = fit_to_mask(a, masks, A.NVEC)
    a[:, A.JUMP] = np.where(grounded | combat.in_water[picked, seat] | in_lava, jump, a[:, A.JUMP])
    # The environment's own low health apple must not fire under the clone (it eats by its own rule).
    flags = sim.__dict__.setdefault("opponent_own_eating", np.zeros(sim.n, dtype=bool))
    flags[picked] = True
    return _finish(sim, seat, picked, a, codes, press)
