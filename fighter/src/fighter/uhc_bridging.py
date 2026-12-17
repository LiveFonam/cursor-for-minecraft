"""God bridge toward the other player across a real gap, or up to them on higher ground (opt in with
UHC_GOD_BRIDGE=1). A scripted move to show and test only, never in a training run.

What the method is. The ask was for the bot to god bridge at the player, fast, the way good players do. The bridging
guides agree on what that is once the numbers are read closely. God bridging is done with no sneak, at full walking
speed, and the player faces back over the bridge: "going sideways (Holding A and S or D and S) at a constant speed
without crouching/sneaking and jumping every 7 - 8 blocks" (sites.google.com/view/minecraft-best-bridging-method,
4.6 blocks a second, 66.67 per cent success in its test), aim "135 (or 45) / 75" (yaw, pitch), 4.4 blocks a second,
which takes "about 5 CPS" of perfectly timed single clicks or 12 CPS of drag clicking (Pika Network guide, post
412439). The Sportskeeda 1.19 comparison lists shift bridging 1.83, ninja 2.31, breezily 3.46, god bridging 4.6,
telly 5.24 and andromeda 6.72 blocks a second. Telly is the only one that faces forward, and it does so by jumping
forward and turning round in the air to place (Lunar Client guide, "quickly looking straight down to place a block
and then snapping your view back up").

Why the bot faces back. In Java a block goes against the face the look ray hits, and the only face that holds the
next walkway cell is the front face of the last block, the one facing the opponent. A ray looking toward the
opponent travels the same way that face points, so it can never hit it. Every forward bridging method has to turn
round at the moment of the click, which is what telly does. Here that costs too much: a 180 degree turn takes a
whole decision and the press fires on the decision's first tick with only half the turn applied, so a telly
cycle is turn, press, turn back, 3 decisions a block (3.3 blocks a second at best), and a sprint jump covers about
4 blocks in its 12 airborne ticks while the 4 tick placement wait allows 3 placements in that time.

So the move is the god bridge with one timed press a block, which is what the 5 CPS version of the Pika guide is.
Back to the opponent, look down over the edge (UHC_GOD_BRIDGE_YAW sets how far the look turns off straight back,
0 by default, 45 is the guides' stance), walk backward at full speed with no sneak and no jump, and press on the
decision when the body centre has passed the front face of the last block, aimed so the ray meets that face. The
press is exact: it fires on the decision's first tick, from the eye where the body stands now, along the look
after half this decision's turn, so the plan tests its candidate turns against the world's own ray before it
presses and never presses when the block would land anywhere but the next walkway cell.

Why it keeps up. Walking is 0.2158 blocks a tick (4.3 a second) and the wait allows a block every 4 ticks (5 a
second), and a block can go in while the body is up to 0.3 past the edge plus the tick it took to get there, since
the fall starts on the tick after the hitbox leaves the block (the world moves Y before X and Z). A 4 decision
lookahead of the body along the bridge (on or off for the move keys, greedy presses) picks the fastest key
pattern that never starts a tick past the support line, and sneaks to stop at the edge if none is safe. Sprinting
(5.6 a second) outruns 5 placements a second, so the run up sprints and the bridge itself walks. No jump: the
guides jump every 7 or 8 blocks to resync a human's click timing, which an exact press does not need.

Trigger (scope): blocks in the kit, the other player 3 or more blocks away, the bot standing on
dry ground (or already bridging), and one of 2 things. A real gap on the straight line toward them within 5 blocks:
air at the walking layer over air under it, with them not more than 1.5 below us. Or them standing on higher
ground within 12 blocks: feet 1.5 or more above ours (a ledge or hill top a jump does not reach), on the ground and
not on a pillar of placed blocks, which the anti tower scripts own. Never just to cross water (UHC_WATER_BRIDGE
covers that) and never on flat open ground. For higher ground it first pillars up to their height on the spot
(the block pillar: look down, jump, place under the feet once airborne and slow, stepping back over a block first
if the body hangs past an edge), then god bridges across at that height until the walkway meets ground.

The bridge runs along the cardinal axis closest to the line toward them, in the column the body stands in, so
every new block sits on the side face of the last one and the walkway has no holes. Far from the edge it runs
facing them and sprints, 1.6 blocks from the edge it turns round.
"""

from __future__ import annotations

import itertools
import os

import numpy as np

from . import actions as A
from . import constants as C
from . import items as I

GOD_BRIDGE = os.environ.get("UHC_GOD_BRIDGE", "0") == "1"
STANCE_DEG = float(os.environ.get("UHC_GOD_BRIDGE_YAW", "0") or 0)
MIN_GAP = 3.0  # the other player at least this far away, flat
MAX_BELOW = 1.5  # not when they stand lower than this, walking down beats bridging out at our height
HIGHER = 1.5  # they stand this much higher: a ledge or hill a jump (1.25) does not clear, so pillar up to them first
HIGH_RANGE = 12.0  # and no further than this, flat
LOOK_AHEAD = 5.0  # how far along the line a gap is looked for
STALL = 30  # decisions with no progress (along the bridge or up the pillar) before the move gives up for a while
STALL_REST = 50  # decisions it then stays off
APPROACH = 1.6  # run facing them until the body is this close behind the edge, then turn round
SUPPORT = 0.29  # body centre this far past the front face is the last place a tick can start without falling
PRESS_LO = 0.10  # a press is planned only with the body centre this far past the face (the pitch window shrinks to 0)
PRESS_HI = 0.52  # and no further than this (0.3 of support plus one tick of walking)
DEPTH = 4  # decisions of lookahead
TURNING = 25.0  # degrees off the stance at which a decision is a turn rather than a bridge decision
LATERAL = 0.12  # off the lane centre by more than this, the move keys steer back
REACH = 4.5
SCAN_CELLS = 8
_FACE_DELTA = np.array([[0, -1, 0], [0, 1, 0], [0, 0, -1], [1, 0, 0], [0, 0, 1], [-1, 0, 0]])  # kernel DX6/DY6/DZ6
_COARSE_YAW = np.flatnonzero(~A.FINE_YAW)
_COARSE_PITCH = np.flatnonzero(~A.FINE_PITCH)
_ALL_YAW = np.arange(len(A.YAW_DELTAS))
_ALL_PITCH = np.arange(len(A.PITCH_DELTAS))
_PRESS_YAW = np.flatnonzero((np.abs(A.SIM_YAW_STEP) <= 4.0) & ~A.FINE_YAW)  # yaw candidates for the press
_PRESS_YAW_FINE = np.flatnonzero(np.abs(A.SIM_YAW_STEP) <= 4.0)  # with the fine turns, allowed from 9 blocks out
_KEYS = [(f, s) for f in range(3) for s in range(3)]


class BridgeMemory:
    """Per arena and seat: the bridge being built and what the plan saw last decision."""

    def __init__(self, n: int) -> None:
        self.when_tick = np.full((n, 2), -1, dtype=np.int64)
        self.when_val = np.zeros((n, 2), dtype=bool)
        self.tick = np.full((n, 2), -10, dtype=np.int64)
        self.active = np.zeros((n, 2), dtype=bool)
        self.axis = np.zeros((n, 2, 2), dtype=np.int64)
        self.lane = np.zeros((n, 2), dtype=np.int64)
        self.layer = np.zeros((n, 2), dtype=np.int64)
        self.locked = np.zeros((n, 2), dtype=bool)
        self.pressed = np.zeros((n, 2), dtype=bool)
        self.count = np.zeros((n, 2), dtype=np.int64)
        self.base = np.zeros((n, 2))  # feet height when the session started
        self.best = np.zeros((n, 2))  # most progress so far (along the axis plus height)
        self.best_tick = np.zeros((n, 2), dtype=np.int64)
        self.rest_until = np.full((n, 2), -1, dtype=np.int64)
        self.climbing = np.zeros((n, 2), dtype=bool)  # up the pillar until standing at the goal height
        # tallies a probe reads
        self.presses = np.zeros((n, 2), dtype=np.int64)
        self.placed = np.zeros((n, 2), dtype=np.int64)
        self.sneaks = np.zeros((n, 2), dtype=np.int64)


def memory(sim) -> BridgeMemory:
    if "uhc_godbridge" not in sim.__dict__ or sim.uhc_godbridge.active.shape[0] != sim.n:
        sim.uhc_godbridge = BridgeMemory(sim.n)
    return sim.uhc_godbridge


def _step_ticks(sim) -> int:
    return C.TICKS_PER_SECOND // sim.cfg.decisions_per_second


def _block(sim, x, y, z, arena) -> int:
    return sim.world.block(int(np.floor(x)), int(y), int(np.floor(z)), arena=arena)


def _solid(sim, x, y, z, arena) -> bool:
    from .world import blocks as B

    block = _block(sim, x, y, z, arena)
    return bool(block) and block not in (B.WATER, B.LAVA)


def _air(sim, x, y, z, arena) -> bool:
    """Nothing to stand on and no fluid either."""
    return _block(sim, x, y, z, arena) == 0


def _real_gap(sim, x, layer, z, arena) -> bool:
    """A real gap in the walking layer: air there and air under it, so a walker drops 2 or more (
    a gap of air or void only, never water, which the water bridge covers, and never a 1 block dip)."""
    return _air(sim, x, layer, z, arena) and _air(sim, x, layer - 1, z, arena)


def _open(sim, x, layer, z, arena) -> bool:
    """Anything a walkway block can go into (air or fluid), for a bridge already under way."""
    return not _solid(sim, x, layer, z, arena)


def _gap_on_line(sim, seat: int, arena: int, layer: int, test=_real_gap) -> bool:
    x, _y, z = sim.pos[arena, seat]
    dx = sim.pos[arena, 1 - seat, 0] - x
    dz = sim.pos[arena, 1 - seat, 2] - z
    flat = max(np.hypot(dx, dz), 1e-6)
    far = min(LOOK_AHEAD, flat - 0.3)
    for d in np.arange(0.3, far + 1e-9, 0.5):
        if test(sim, x + dx / flat * d, layer, z + dz / flat * d, arena):
            return True
    return False


def _narrow(sim, seat: int, arena: int, layer: int) -> bool:
    """Whether the body is on a 1 wide walkway (open cells on both sides across it), so a session holds on."""
    x, _y, z = sim.pos[arena, seat]
    cx, cz = int(np.floor(x)), int(np.floor(z))
    across_x = _open(sim, cx - 1, layer, cz, arena) and _open(sim, cx + 1, layer, cz, arena)
    across_z = _open(sim, cx, layer, cz - 1, arena) and _open(sim, cx, layer, cz + 1, arena)
    return across_x or across_z


def _higher(sim, seat: int) -> np.ndarray:
    """They stand on higher ground close by: a ledge or hill top a jump does not reach, their feet on the ground
    (a player falling off a tower read as higher ground for a moment)."""
    rise = sim.pos[:, 1 - seat, 1] - sim.pos[:, seat, 1]
    out = (rise >= HIGHER) & (_gap(sim, seat) <= HIGH_RANGE) & sim.on_ground[:, 1 - seat]
    if out.any():
        # terrain only: a player standing on a pillar of placed blocks is a tower, which the anti tower scripts own
        # (far_tower_archer on flat ground: 1398 of 12000 decisions went to this move before this line)
        out &= ~_on_tower(sim, 1 - seat)
    return out


def _on_tower(sim, who: int) -> np.ndarray:
    """Whether body `who` stands on placed blocks (cobblestone or planks) under any corner of its hitbox, so a player
    at the edge of its pillar still counts (uhc_scripts._on_placed_block reads the centre column only)."""
    from .world import blocks as B

    placed = {B.BLOCK_ID["cobblestone"], B.BLOCK_ID["oak_planks"]}
    out = np.zeros(sim.n, dtype=bool)
    half = C.PLAYER_WIDTH / 2.0 - 1e-3
    for arena in range(sim.n):
        x, y, z = sim.pos[arena, who]
        for cx, cz in {(int(np.floor(x + sx)), int(np.floor(z + sz))) for sx in (-half, half) for sz in (-half, half)}:
            for down in range(0, 3):
                block = sim.world.block(cx, int(np.floor(y - 0.05)) - down, cz, arena=arena)
                if block and block not in (B.WATER, B.LAVA):
                    out[arena] |= block in placed
                    break
    return out


def _gap(sim, seat: int) -> np.ndarray:
    delta = sim.pos[:, 1 - seat] - sim.pos[:, seat]
    return np.hypot(delta[:, 0], delta[:, 2])


def when(sim, seat: int) -> np.ndarray:
    """Blocks, the other player 3 or more away, and either a real gap (air over air, never water) on the line to
    them close ahead, or them on higher ground close by. Never on flat open ground and never just for water."""
    out = np.zeros(sim.n, dtype=bool)
    if not GOD_BRIDGE or sim.world is None:
        return out
    mem = memory(sim)
    now = np.asarray(sim.ticks)
    if (mem.when_tick[:, seat] == now).all():
        return mem.when_val[:, seat].copy()
    # A new round restarts the tick count: drop what the last round left (a rest left over from it blocked the move
    # for a whole round, void_high 28 of 64 fell with close_in running them into the gap)
    restart = now < mem.when_tick[:, seat]
    if restart.any():
        for field in (mem.active, mem.climbing, mem.locked):
            field[restart, seat] = False
        mem.rest_until[restart, seat] = -1
        mem.tick[restart, seat] = -10
    base = (
        (sim.items.count[:, seat, I.BLOCK] > 0)
        & (_gap(sim, seat) >= MIN_GAP)
        & ~sim.combat.in_water[:, seat]
        & ~sim.combat.in_lava[:, seat]
        & (now >= mem.rest_until[:, seat])
    )
    higher = _higher(sim, seat)
    tower = None
    session = mem.active[:, seat] & (mem.tick[:, seat] >= now - 2 * _step_ticks(sim))
    for arena in np.flatnonzero(base):
        feet = sim.pos[arena, seat, 1]
        theirs = sim.pos[arena, 1 - seat, 1]
        if session[arena]:
            layer = int(mem.layer[arena, seat])
            if feet < mem.base[arena, seat] - 0.5 or theirs < layer + 1 - MAX_BELOW:
                continue  # fell off the walkway, or they went down: nothing left to bridge toward
            climbing = feet < layer + 1 - 0.01 or mem.climbing[arena, seat]
            if climbing:
                # the reason to climb has to hold: them still about at the goal height, and not on a tower
                if tower is None:
                    tower = _on_tower(sim, 1 - seat)
                if theirs < layer + 1 - 1.0 or tower[arena]:
                    continue
            # still on the 1 wide walkway once it has reached the far side: walk off it before handing back (the
            # first version let go 1 block short and the network spent 6 decisions turning and jumping there)
            out[arena] = (climbing or higher[arena] or _gap_on_line(sim, seat, arena, layer, _open)
                          or _narrow(sim, seat, arena, layer))
            continue
        if not sim.on_ground[arena, seat]:
            continue
        layer = int(np.floor(feet + 1e-6)) - 1
        out[arena] = higher[arena] or (theirs >= feet - MAX_BELOW and _gap_on_line(sim, seat, arena, layer))
    mem.when_tick[:, seat] = now
    mem.when_val[:, seat] = out
    return out


# Geometry along the bridge. The axis is a cardinal unit (ax, az), `w` a world cell index along it, `lane` the
# cell index across it, and `s` how far the body centre is past the front face of the last block (negative behind).


def _cell(axis, w: int, layer: int, lane: int) -> tuple[int, int, int]:
    return (int(w), int(layer), int(lane)) if axis[0] != 0 else (int(lane), int(layer), int(w))


def _along(axis, pos) -> float:
    return float(pos[0] if axis[0] != 0 else pos[2])


def _across(axis, pos) -> float:
    return float(pos[2] if axis[0] != 0 else pos[0])


def _sign(axis) -> int:
    return int(axis[0] + axis[1])


def _front(axis, w: int) -> float:
    return float(w + 1 if _sign(axis) > 0 else w)


def _solid_cell(sim, arena, axis, w, layer, lane) -> bool:
    x, y, z = _cell(axis, w, layer, lane)
    return _solid(sim, x, y, z, arena)


def edge(sim, seat: int, arena: int, axis, layer: int, lane: int):
    """The last solid walkway cell ahead of the body along the lane, and s. None when the lane has no cell here."""
    sign = _sign(axis)
    along = _along(axis, sim.pos[arena, seat])
    w0 = int(np.floor(along))
    if _solid_cell(sim, arena, axis, w0, layer, lane):
        w = w0
        for _ in range(SCAN_CELLS):
            if not _solid_cell(sim, arena, axis, w + sign, layer, lane):
                break
            w += sign
    elif _solid_cell(sim, arena, axis, w0 - sign, layer, lane):
        w = w0 - sign
    else:
        return None, 0.0
    return w, sign * (along - _front(axis, w))


def _support_centre(sim, seat: int, arena: int):
    """Centre (x, z) of the block the body stands on, the one under its centre if any, else the nearest one under
    its hitbox. None when nothing solid is underfoot."""
    x, y, z = sim.pos[arena, seat]
    below = int(np.floor(y + 1e-6)) - 1
    cx, cz = int(np.floor(x)), int(np.floor(z))
    if _solid(sim, cx, below, cz, arena):
        return np.array([cx + 0.5, cz + 0.5])
    half = C.PLAYER_WIDTH / 2.0
    best = None
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            bx, bz = cx + dx, cz + dz
            if not (bx < x + half and bx + 1 > x - half and bz < z + half and bz + 1 > z - half):
                continue
            if not _solid(sim, bx, below, bz, arena):
                continue
            centre = np.array([bx + 0.5, bz + 0.5])
            dist = float(np.hypot(centre[0] - x, centre[1] - z))
            if best is None or dist < best[0]:
                best = (dist, centre)
    return None if best is None else best[1]


def _axis_toward(sim, seat: int, arena: int) -> np.ndarray:
    dx = sim.pos[arena, 1 - seat, 0] - sim.pos[arena, seat, 0]
    dz = sim.pos[arena, 1 - seat, 2] - sim.pos[arena, seat, 2]
    if abs(dx) >= abs(dz):
        return np.array([1 if dx >= 0 else -1, 0])
    return np.array([0, 1 if dz >= 0 else -1])


def _axis_yaw(axis) -> float:
    """Simulator yaw that looks along the axis (yaw 0 faces +Z, look x is -sin)."""
    return float(np.degrees(np.arctan2(-axis[0], axis[1])))


def _wrap(angle):
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


def _nearest_yaw(error: float, allowed: np.ndarray) -> int:
    steps = A.SIM_YAW_STEP[allowed]
    return int(allowed[np.argmin(np.abs(_wrap(error - steps)))])


def _nearest_pitch(error: float, allowed: np.ndarray) -> int:
    steps = A.SIM_PITCH_STEP[allowed]
    return int(allowed[np.argmin(np.abs(error - steps))])


def _key_input(yaw_deg: float, f_idx: int, s_idx: int) -> np.ndarray:
    """World (x, z) input of a move key pair at this yaw, the way movement.move_bodies builds it."""
    from .movement import MOVE_FORWARD, MOVE_STRAFE

    mf = MOVE_FORWARD[f_idx, s_idx, 0]
    ms = MOVE_STRAFE[f_idx, s_idx, 0]
    y = np.radians(yaw_deg)
    return np.array([-np.sin(y) * mf - np.cos(y) * ms, np.cos(y) * mf - np.sin(y) * ms])


def _keys_toward(yaw_deg: float, want: np.ndarray, forward_only: bool = False) -> tuple[int, int, np.ndarray]:
    """The move key pair whose input points closest to `want` (world x, z), and that input."""
    best, best_dot, best_in = (0, 0), -1e9, np.zeros(2)
    unit = want / max(np.linalg.norm(want), 1e-9)
    for f_idx, s_idx in _KEYS:
        if (f_idx, s_idx) == (0, 0):
            continue
        if forward_only and f_idx != A.KEY_FORWARD:
            continue
        vec = _key_input(yaw_deg, f_idx, s_idx)
        norm = np.linalg.norm(vec)
        if norm < 1e-9:
            continue
        dot = float(vec @ unit) / norm
        if dot > best_dot + 1e-9:
            best, best_dot, best_in = (f_idx, s_idx), dot, vec
    return best[0], best[1], best_in


def schedule(s: float, v: float, ready: bool, press_now: bool, accel: float, depth: int = DEPTH):
    """Pick the move keys for this decision from a lookahead of the body along the bridge.

    s and v are the distance past the front face and the velocity along the axis (after drag, as the simulator
    keeps it), `accel` the along axis push of the keys this decision. Future decisions hold the keys straight. A
    press goes in at a decision start whenever it is allowed (use not held the decision before) and s is inside
    the press window, which moves the face 1 block on. A tick that starts past SUPPORT with no press falls.
    Returns (keys on, safe, the s of the next press after this decision or None).
    """
    full = C.MOVEMENT_SPEED * C.INPUT_SCALE
    best = None
    for seq in itertools.product((1, 0), repeat=depth):
        ss, vv, rd = s, v, ready
        placed = 0
        safe = True
        first_next = None
        for j, k in enumerate(seq):
            can = rd and (press_now if j == 0 else PRESS_LO < ss <= PRESS_HI)
            if can:
                ss -= 1.0
                placed += 1
                rd = False
                if j > 0 and first_next is None:
                    first_next = ss + 1.0
            else:
                rd = True
            push = (accel if j == 0 else full) * k
            for _ in range(2):
                if ss > SUPPORT:
                    safe = False
                    break
                move = vv + push
                ss += move
                vv = move * C.GROUND_DRAG
            if not safe:
                break
        if not safe:
            continue
        # it must be able to stop from where the lookahead ends
        ts, tv, trd = ss, vv, rd
        for _ in range(3):
            if trd and PRESS_LO < ts <= PRESS_HI:
                ts -= 1.0
                trd = False
            else:
                trd = True
            for _ in range(2):
                if ts > SUPPORT:
                    safe = False
                    break
                ts += tv
                tv *= C.GROUND_DRAG
            if not safe:
                break
        if not safe:
            continue
        score = (ss + placed, seq[0])
        if best is None or score > best[0]:
            best = (score, seq[0], first_next)
    if best is None:
        return 0, False, None
    return best[1], True, best[2]


def _eye_height(sim, arena, seat, sneak: bool) -> float:
    from .movement import SNEAK_EYE

    return SNEAK_EYE if sneak else C.EYE_HEIGHT


def plan(sim, seat: int):
    """Run at the edge facing them, then turn round and walk backward placing one block per edge crossing."""
    from .sim import look_vectors

    n = sim.n
    mem = memory(sim)
    now = np.asarray(sim.ticks)
    wanted = when(sim, seat)
    step = _step_ticks(sim)
    zeros = np.zeros(n, dtype=np.int64)
    heads = {
        A.FORWARD: zeros + A.NEUTRAL_FORWARD, A.STRAFE: zeros + A.NEUTRAL_STRAFE, A.SPRINT: zeros.copy(),
        A.JUMP: zeros.copy(), A.YAW: zeros + A.NEUTRAL_YAW, A.PITCH: zeros + A.NEUTRAL_PITCH, A.USE: zeros.copy(),
        A.SNEAK: zeros.copy(), A.LOCK_AIM: zeros.copy(), A.ATTACK: zeros.copy(),
    }
    items = np.full(n, I.BLOCK, dtype=np.int64)
    rows = np.flatnonzero(wanted)
    if len(rows) == 0:
        return items, heads
    known = sim.perception.known_position(seat, slice(None))
    close = np.hypot(known[:, 0] - sim.pos[:, seat, 0], known[:, 2] - sim.pos[:, seat, 2]) < A.FINE_TURN_RANGE
    held = sim.uhc_hands.use_held(seat) if getattr(sim, "uhc_hands", None) is not None else np.zeros(n, dtype=bool)
    count = sim.items.count[:, seat, I.BLOCK]
    plans = {}
    high = _higher(sim, seat)
    for arena in rows:
        fresh = not (mem.active[arena, seat] and mem.tick[arena, seat] == now[arena] - step)
        if not fresh and mem.pressed[arena, seat] and count[arena] < mem.count[arena, seat]:
            mem.placed[arena, seat] += 1
        feet = float(sim.pos[arena, seat, 1])
        if fresh:
            mem.axis[arena, seat] = _axis_toward(sim, seat, arena)
            mem.layer[arena, seat] = int(np.floor(feet + 1e-6)) - 1
            mem.locked[arena, seat] = False
            mem.base[arena, seat] = feet
            mem.best[arena, seat] = -1e9
            mem.best_tick[arena, seat] = now[arena]
            mem.climbing[arena, seat] = False
        # Higher ground (a ledge or a hill top): the walkway goes at their height, so pillar up to it first. Raised
        # from solid footing only, and a raise picks the lane afresh once up.
        theirs = float(sim.pos[arena, 1 - seat, 1])
        if sim.on_ground[arena, seat] and high[arena]:
            goal = int(np.floor(theirs + 1e-6)) - 1
            if goal > mem.layer[arena, seat]:
                mem.layer[arena, seat] = goal
                mem.locked[arena, seat] = False
        axis = mem.axis[arena, seat]
        # a new axis only from solid ground, when they have moved well off the one being built
        to = sim.pos[arena, 1 - seat, [0, 2]] - sim.pos[arena, seat, [0, 2]]
        if np.dot(to, axis) < 0.34 * max(np.linalg.norm(to), 1e-6) and not mem.locked[arena, seat]:
            axis = mem.axis[arena, seat] = _axis_toward(sim, seat, arena)
        layer = int(mem.layer[arena, seat])
        # Stall guard: no progress along the bridge or up the pillar for STALL decisions (a roof over a pillar, a
        # place that will not take a block) and the move stands down for STALL_REST decisions.
        progress = _along(axis, sim.pos[arena, seat]) * _sign(axis) + feet
        if progress > mem.best[arena, seat] + 0.3:
            mem.best[arena, seat] = progress
            mem.best_tick[arena, seat] = now[arena]
        elif now[arena] - mem.best_tick[arena, seat] > STALL * step:
            mem.rest_until[arena, seat] = now[arena] + STALL_REST * step
        # a jump carries the feet over the goal height before the last block is in, so climbing holds until the
        # body stands there (the first version flipped to bridging in the air and bobbed under the last block)
        standing = bool(sim.on_ground[arena, seat]) and feet >= layer + 1 - 0.01
        if feet < layer + 1 - 0.01 or (mem.climbing[arena, seat] and not standing):
            mem.climbing[arena, seat] = True
            mem.active[arena, seat] = True
            mem.tick[arena, seat] = now[arena]
            mem.count[arena, seat] = count[arena]
            mem.pressed[arena, seat] = False
            plans[arena] = dict(axis=axis, layer=layer, lane=0, w_end=None, s=0.0, climb=True)
            continue
        mem.climbing[arena, seat] = False
        if not mem.locked[arena, seat]:
            mem.lane[arena, seat] = int(np.floor(_across(axis, sim.pos[arena, seat])))
        lane = int(mem.lane[arena, seat])
        w_end, s = edge(sim, seat, arena, axis, layer, lane)
        if w_end is None and not mem.locked[arena, seat]:
            # the body straddles 2 columns at the edge: take the one under the body that has floor
            for other in (lane - 1, lane + 1):
                w_try, s_try = edge(sim, seat, arena, axis, layer, other)
                if w_try is not None:
                    lane, w_end, s = other, w_try, s_try
                    mem.lane[arena, seat] = other
                    break
        mem.active[arena, seat] = True
        mem.tick[arena, seat] = now[arena]
        mem.count[arena, seat] = count[arena]
        mem.pressed[arena, seat] = False
        plans[arena] = dict(axis=axis, layer=layer, lane=lane, w_end=w_end, s=s, climb=False)

    # Which arenas test a press this decision, and their candidate rays.
    eye_all = sim.eyes()[:, seat].copy()
    cand_yaw = {}
    cand_pitch = {}
    testing = []
    for arena, p in plans.items():
        axis, s = p["axis"], p["s"]
        stance = _axis_yaw(axis) + 180.0 + STANCE_DEG
        p["stance"] = stance
        p["yaw_err"] = float(_wrap(stance - sim.yaw[arena, seat]))
        if p["climb"]:
            p["mode"] = "climb"
        else:
            p["mode"] = "none" if p["w_end"] is None else ("approach" if s < -APPROACH and not mem.locked[arena, seat] else "bridge")
        if p["mode"] == "bridge":
            mem.locked[arena, seat] = True
        p["ready"] = not bool(held[arena])
        if (p["mode"] == "bridge" and abs(p["yaw_err"]) < TURNING and p["ready"] and PRESS_LO * 0.5 < s <= PRESS_HI + 0.05
                and count[arena] > 0):
            yaws = _PRESS_YAW if close[arena] else _PRESS_YAW_FINE
            pitches = _COARSE_PITCH if close[arena] else _ALL_PITCH
            cand_yaw[arena] = yaws
            cand_pitch[arena] = pitches
            testing.append(arena)
    press_pick = {}
    if testing:
        k = max(len(cand_yaw[a]) * len(cand_pitch[a]) for a in testing)
        eyes = np.zeros((n, k, 3))
        eyes[:, :, 1] = 1e3
        dirs = np.zeros((n, k, 3))
        dirs[:, :, 1] = 1.0
        combos = {}
        for arena in testing:
            pairs = [(yi, pi) for yi in cand_yaw[arena] for pi in cand_pitch[arena]]
            combos[arena] = pairs
            yi = np.array([q[0] for q in pairs])
            pi = np.array([q[1] for q in pairs])
            yaw = sim.yaw[arena, seat] + A.SIM_YAW_STEP[yi] / step
            pitch = np.clip(sim.pitch[arena, seat] + A.SIM_PITCH_STEP[pi] / step, -90.0, 90.0)
            eyes[arena, : len(pairs)] = eye_all[arena]
            dirs[arena, : len(pairs)] = look_vectors(yaw, pitch)
        hit, cell, face, _dist = sim.world.ray_block_many(np.ascontiguousarray(eyes), np.ascontiguousarray(dirs), REACH)
        for arena in testing:
            p = plans[arena]
            axis = p["axis"]
            want = np.array(_cell(axis, p["w_end"] + _sign(axis), p["layer"], p["lane"]))
            best = None
            for j, (yi, pi) in enumerate(combos[arena]):
                if not hit[arena, j] or face[arena, j] < 0:
                    continue
                put = cell[arena, j] + _FACE_DELTA[int(face[arena, j])]
                if not np.array_equal(put, want):
                    continue
                cost = abs(A.SIM_PITCH_STEP[pi]) + 2.0 * abs(A.SIM_YAW_STEP[yi])
                if best is None or cost < best[0]:
                    best = (cost, yi, pi)
            if best is not None:
                press_pick[arena] = (best[1], best[2])

    for arena, p in plans.items():
        axis = p["axis"]
        yaws_ok = _COARSE_YAW if close[arena] else _ALL_YAW
        pitch_ok = _COARSE_PITCH if close[arena] else _ALL_PITCH
        across_unit = np.array([0.0, 1.0]) if axis[0] != 0 else np.array([1.0, 0.0])
        axis_vec = np.array([float(axis[0]), float(axis[1])])
        if p["mode"] == "climb":
            # The block pillar (uhc_scripts._block_plan, the pillar drill's reference expert): look straight down,
            # jump from the ground, press once airborne and no longer rising fast, so the cell underfoot is empty.
            pitch_err = 90.0 - float(sim.pitch[arena, seat])
            heads[A.PITCH][arena] = _nearest_pitch(pitch_err, pitch_ok)
            settled = abs(pitch_err) < 2.0
            grounded = bool(sim.on_ground[arena, seat])
            if grounded:
                # The straight down ray needs a block under the body centre. Out on a fresh walkway the centre often
                # hangs past the last block (it is how god bridging moves), and the pillar then placed nothing for
                # 30 decisions (void_high, 61 of 64 fell). Step back over the block, sneaking so it cannot slip off.
                spot = _support_centre(sim, seat, arena)
                if spot is not None:
                    off = spot - sim.pos[arena, seat, [0, 2]]
                    speed = float(np.hypot(sim.vel[arena, seat, 0], sim.vel[arena, seat, 2]))
                    if np.max(np.abs(off)) > 0.2 or speed > 0.06:
                        if np.max(np.abs(off)) > 0.05:
                            f_idx, s_idx, _vec = _keys_toward(float(sim.yaw[arena, seat]), off)
                            heads[A.FORWARD][arena] = f_idx
                            heads[A.STRAFE][arena] = s_idx
                        heads[A.SNEAK][arena] = 1
                        continue
            above = float(sim.pos[arena, seat, 1] - np.floor(sim.pos[arena, seat, 1] + 1e-6))
            slow = float(sim.vel[arena, seat, 1]) < 0.25
            heads[A.JUMP][arena] = int(settled and grounded)
            if settled and not grounded and above >= 0.0 and slow and p["ready"] and count[arena] > 0:
                heads[A.USE][arena] = 1
                mem.pressed[arena, seat] = True
                mem.presses[arena, seat] += 1
            continue
        lateral = (p["lane"] + 0.5) - _across(axis, sim.pos[arena, seat])
        steer = across_unit * float(np.clip(2.0 * lateral, -1.0, 1.0)) if abs(lateral) > LATERAL else np.zeros(2)
        if p["mode"] in ("approach", "none"):
            # run at the edge facing them, sprinting, centred on the lane
            want_yaw = _axis_yaw(axis)
            yaw_err = float(_wrap(want_yaw - sim.yaw[arena, seat]))
            heads[A.YAW][arena] = _nearest_yaw(yaw_err, yaws_ok)
            heads[A.PITCH][arena] = _nearest_pitch(20.0 - sim.pitch[arena, seat], pitch_ok)
            if p["mode"] == "none" or abs(yaw_err) > 60.0:
                continue  # turning hard, or off the lane: stand
            new_yaw = sim.yaw[arena, seat] + A.SIM_YAW_STEP[heads[A.YAW][arena]]
            f_idx, s_idx, _vec = _keys_toward(new_yaw, axis_vec + steer, forward_only=True)
            heads[A.FORWARD][arena] = f_idx
            heads[A.STRAFE][arena] = s_idx
            heads[A.SPRINT][arena] = 1
            continue
        s = p["s"]
        v = float(sim.vel[arena, seat, 0] * axis[0] + sim.vel[arena, seat, 2] * axis[1])
        turning = abs(p["yaw_err"]) >= TURNING
        pick = press_pick.get(arena)
        press_now = pick is not None
        if turning:
            yaw_idx = _nearest_yaw(p["yaw_err"], yaws_ok)
            accel = 0.0
            f_idx = s_idx = 0
        else:
            yaw_idx = pick[0] if press_now else _nearest_yaw(p["yaw_err"], yaws_ok)
            new_yaw = sim.yaw[arena, seat] + A.SIM_YAW_STEP[yaw_idx]
            f_idx, s_idx, vec = _keys_toward(new_yaw, axis_vec + steer)
            accel = C.MOVEMENT_SPEED * float(vec @ axis_vec)
        keys, safe, next_s = schedule(s, v, p["ready"], press_now, accel)
        if turning:
            keys = 0
        grounded = bool(sim.on_ground[arena, seat])
        sneak = (not safe) and (not press_now) and grounded
        if keys:
            heads[A.FORWARD][arena] = f_idx
            heads[A.STRAFE][arena] = s_idx
        heads[A.SNEAK][arena] = int(sneak)
        if sneak:
            mem.sneaks[arena, seat] += 1
        heads[A.YAW][arena] = yaw_idx
        if press_now:
            heads[A.PITCH][arena] = pick[1]
            heads[A.USE][arena] = 1
            mem.pressed[arena, seat] = True
            mem.presses[arena, seat] += 1
        else:
            # aim for the next press: the face centre seen from where the body will be
            s_aim = next_s if next_s is not None else max(s + 0.43, PRESS_LO + 0.15)
            s_aim = float(np.clip(s_aim, PRESS_LO, PRESS_HI))
            drop = _eye_height(sim, arena, seat, sneak) + 0.5
            flat = s_aim / max(np.cos(np.radians(STANCE_DEG)), 0.2)
            want_pitch = float(np.degrees(np.arctan2(drop, flat)))
            heads[A.PITCH][arena] = _nearest_pitch(want_pitch - sim.pitch[arena, seat], pitch_ok)
    return items, heads


# ---------------------------------------------------------------------------------------------------------------
# The test scenario: a stone platform, a 12 to 16 block gap (void or a water moat) and a far platform, the fighter
# 3.5 blocks behind its edge and the other player 3.5 blocks onto the far side, standing still or with a bow out.

GAP_NEAR = 24  # x where the gap starts for the widest band
GAP_FAR = 40  # x where the far platform starts
BAND = 8  # z bands, each with the near platform pushed out 0 to 4 cells, so gaps run 16 down to 12
BACK = 3.5
AHEAD = 3.5
ARCHER_MELEE = 4.0
FAR_TOP = {"void_high": 3, "cliff": 4}  # far side raised this many blocks (higher ground)
CLIFF_BACK = 7.5  # the fighter starts this far from the cliff face


def band_extension(z_cell: int) -> int:
    return (int(z_cell) // BAND) % 5


def gap_width(z_cell: int) -> int:
    return GAP_FAR - (GAP_NEAR + band_extension(z_cell))


def gap_world(kind: str = "void", size: int = 64):
    """Grass at Y -1 over stone, like `uhc.flat_world`, with a gap across the whole world between 2 platforms."""
    from .world import blocks as B
    from .world.kernel import BaseWorld

    raw = np.zeros((size, size, B.WORLD_HEIGHT), dtype=np.uint16)
    raw[:, :, 0 - 16 - B.Y_MIN : -1 - B.Y_MIN] = B.STONE
    raw[:, :, -1 - B.Y_MIN] = B.GRASS
    top = FAR_TOP.get(kind, 0)
    if top > 0:
        # the far side raised: a ledge, `top` blocks over the near floor, grass on top
        raw[GAP_FAR:, :, -1 - B.Y_MIN : top - 1 - B.Y_MIN] = B.STONE
        raw[GAP_FAR:, :, top - 1 - B.Y_MIN] = B.GRASS
    for z in range(size):
        x0 = GAP_NEAR + band_extension(z)
        if kind in ("void", "void_high"):
            raw[x0:GAP_FAR, z, 0 - 16 - B.Y_MIN : 0 - B.Y_MIN] = B.AIR
        elif kind == "cliff":
            pass
        elif kind == "water":
            raw[x0:GAP_FAR, z, -4 - B.Y_MIN : 0 - B.Y_MIN] = B.WATER_SOURCE
        elif kind == "shallow":
            # 1 deep, like a poured spread on the floor (water_runner), the case UHC_WATER_BRIDGE was built for
            raw[x0:GAP_FAR, z, -1 - B.Y_MIN] = B.WATER_SOURCE
        else:
            raise ValueError(f"unknown gap kind {kind!r}")
    world = BaseWorld.from_array(raw, band=(-16, 32))
    world.flat = True
    return world


def near_edge(kind: str, z_cell: int) -> int:
    """x of the near platform's front face for this lane (the cliff has no gap, its face is GAP_FAR)."""
    return GAP_FAR if kind == "cliff" else GAP_NEAR + band_extension(z_cell)


def install_spawn(sim, size: int = 64, kind: str = "void") -> None:
    """Stand the fighter behind the near edge and the other player on the far platform in every reset."""
    top = float(FAR_TOP.get(kind, 0))

    def spawn(idx, room, distance):
        for env in np.asarray(idx).tolist():
            band = int(sim.rng.integers(0, size // BAND))
            z = band * BAND + float(sim.rng.uniform(2.0, BAND - 2.0))
            near = near_edge(kind, int(np.floor(z)))
            back = CLIFF_BACK if kind == "cliff" else BACK
            sim.pos[env, 0] = (near - back, 0.0, z)
            sim.pos[env, 1] = (GAP_FAR + AHEAD, top, float(np.clip(z + sim.rng.uniform(-2.0, 2.0), 1.0, size - 1.0)))

    sim._spawn_on_ground = spawn


def gap_archer(sim, seat, rng, facts=None, rows=None):
    """Keeps a bow out and shoots full draws at the chaser from where it stands, fights anyone who reaches it."""
    from . import opponents as O
    from . import uhc_opponents as U

    picked = U._rows_of(sim, rows)
    n = len(picked)
    a = O._pvp_fight(sim, seat, rng, U.APPLE_STYLE, facts, rows)
    _known, gap = U._enemy(sim, seat, picked)
    bow = sim.combat.has_bow[picked, seat] & (sim.ammo[picked, seat] > 0)
    shooting = bow & (gap > ARCHER_MELEE)
    U._shoot(sim, seat, picked, a, shooting)
    wait = ~shooting & (gap > ARCHER_MELEE)
    for head, value in ((A.FORWARD, A.NEUTRAL_FORWARD), (A.STRAFE, A.NEUTRAL_STRAFE), (A.SPRINT, 0), (A.JUMP, 0)):
        a[wait, head] = value
    return U._finish(sim, seat, picked, a, np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))


GAP_SCENARIOS = {
    "void_still": ("void", "gap_still"),
    "void_archer": ("void", "gap_archer"),
    "water_still": ("water", "gap_still"),
    "water_archer": ("water", "gap_archer"),
    "shallow_still": ("shallow", "gap_still"),
    "shallow_archer": ("shallow", "gap_archer"),
    "void_high_still": ("void_high", "gap_still"),
    "cliff_still": ("cliff", "gap_still"),
    "cliff_archer": ("cliff", "gap_archer"),
}


def register_scenarios() -> None:
    """Add the 2 gap opponents to `opponents.SCRIPTED` (the UHC ladder must be registered first or after, either)."""
    from . import opponents as O

    for name, act in (("gap_still", O.SCRIPTED.get("idle") or O.idle), ("gap_archer", gap_archer)):
        known = O.SCRIPTED.get(name)
        if known is not None and known is not act:
            raise ValueError(f"the opponent name {name!r} is already taken")
        O.SCRIPTED[name] = act


def measure(scenario: str, model: str, trials: int = 48, envs: int = 8, seed: int = 11, limit: int = 400,
            slot: str = "scripted-guard") -> dict:
    """Run trials of one gap scenario and return crossing times, speeds, blocks and failures.

    A trial runs from the spawn until the fighter stands on the far platform (crossed), drops below the walking
    level over a void (fell), or `limit` decisions pass (timeout). In the water moat wading is a way across, not a
    failure, so a trial there ends only when it crosses or times out, and `wet` says whether it went in.
    """
    import time

    from .uhc import TIER_KIT_RULES
    from .uhc_experts import UhcExpertSet, torch_actor
    from .uhc_opponents import register
    from .uhc_stats import fight_env
    from . import uhc_scripts as US

    kind, opponent = GAP_SCENARIOS[scenario]
    register()
    register_scenarios()
    if os.environ.get("GB_BEFORE_EAT") == "1":
        # what if only, for this process: god_bridge ahead of eat, so a bite never hands the move keys to the
        # network on a 1 wide walkway (uhc_scripts.py itself keeps it next to wade_bridge)
        rest = [s for s in US.SCRIPTS if s.name != "god_bridge"]
        bridge = [s for s in US.SCRIPTS if s.name == "god_bridge"]
        at = [s.name for s in rest].index("eat")
        US.SCRIPTS = tuple(rest[:at] + bridge + rest[at:])
    experts = None
    if slot and slot != "none":
        experts = UhcExpertSet()
        experts.load_from({"melee": slot})
    changes = {"spawn_min": 20.0, "spawn_max": 20.0, "face_noise_deg": 30.0}
    env = fight_env(envs, {opponent: 1.0}, seed=seed, track=False, scripts=True, experts=experts,
                    base=gap_world(kind), rules=TIER_KIT_RULES, sim_changes=changes)
    sim = env.sim
    install_spawn(sim, kind=kind)
    top = float(FAR_TOP.get(kind, 0))
    act = torch_actor(model, deterministic=True)
    obs = env.reset()
    step_s = _step_ticks(sim) / C.TICKS_PER_SECOND

    def start(arena):
        z = sim.pos[arena, 0, 2]
        return {
            "t": 0, "near": near_edge(kind, int(np.floor(z))), "width": GAP_FAR - near_edge(kind, int(np.floor(z))),
            "blocks": int(sim.items.count[arena, 0, I.BLOCK]), "enter": None, "first": None, "wet": False,
            "owned": {}, "hp": float(sim.hp[arena, 0]), "path": {}, "done": False,
        }

    trial = [start(a) for a in range(envs)]
    dump = os.environ.get("GB_DUMP_FAILS", "")
    rows = []
    started = time.time()
    while len(rows) < trials:
        owned = US.which(sim, 0, US.SCRIPTS)
        masks = env.action_masks()
        action = np.asarray(act(np.clip(obs, -5.0, 5.0), masks))
        obs, _reward, done, infos = env.step(action)
        for arena in range(envs):
            tr = trial[arena]
            if done[arena]:
                if not tr["done"]:
                    info = infos[arena]
                    rows.append(dict(scenario=scenario, outcome="ended", width=tr["width"], t=tr["t"] * step_s,
                                     note="round ended (outcome %s) before a crossing" % info.get("outcome", 0)))
                trial[arena] = start(arena)
                continue
            if tr["done"]:
                continue
            tr["t"] += 1
            for name, flags in owned.items():
                if flags[arena]:
                    tr["owned"][name] = tr["owned"].get(name, 0) + 1
            x, y, z = sim.pos[arena, 0]
            if dump:
                who = ",".join(k for k, v in owned.items() if v[arena]) or "-"
                tr.setdefault("hist", []).append("%3d %-12s x=%6.2f y=%5.2f z=%5.2f vy=%5.2f g=%d yaw=%7.1f pitch=%5.1f F=%d S=%d J=%d U=%d N=%d" % (
                    tr["t"], who, x, y, z, sim.vel[arena, 0, 1], sim.on_ground[arena, 0], sim.yaw[arena, 0], sim.pitch[arena, 0],
                    action[arena, A.FORWARD], action[arena, A.STRAFE], action[arena, A.JUMP], action[arena, A.USE], action[arena, A.SNEAK]))
            used = tr["blocks"] - int(sim.items.count[arena, 0, I.BLOCK])
            if used > 0 and tr["first"] is None:
                tr["first"] = tr["t"]
            if used > tr.get("used", 0):
                tr["used"], tr["last"] = used, tr["t"]
            if x > tr["near"] and tr["enter"] is None:
                tr["enter"] = tr["t"]
            if tr["near"] <= x < GAP_FAR and sim.on_ground[arena, 0]:
                tr["path"].setdefault(int(np.floor(x)), (int(np.floor(z)), int(np.floor(y + 1e-6)) - 1))
            tr["wet"] |= bool(sim.combat.in_water[arena, 0])
            outcome = None
            if x >= GAP_FAR + 0.3 and y > top - 0.05 and sim.on_ground[arena, 0]:
                outcome = "crossed"
            elif kind in ("void", "void_high") and y < -0.6:
                outcome = "fell"
            elif tr["t"] >= limit:
                outcome = "timeout"
            if outcome is None:
                continue
            row = dict(scenario=scenario, outcome=outcome, width=tr["width"], t=tr["t"] * step_s, blocks=used,
                       wet=tr["wet"], hp_lost=round(tr["hp"] - float(sim.hp[arena, 0]), 2),
                       owned={k: v for k, v in tr["owned"].items() if v})
            if outcome == "crossed":
                enter = tr["enter"] if tr["enter"] is not None else tr["t"]
                over = max(tr["t"] - enter, 1) * step_s
                row["t_gap"] = over
                row["speed"] = tr["width"] / over
                row["bps"] = used / over if used else 0.0
                # the placement rate itself, first block to last
                row["bps_core"] = (used - 1) / ((tr["last"] - tr["first"]) * step_s) if used > 1 and tr["last"] > tr["first"] else 0.0
                holes = 0
                for cx in range(tr["near"], GAP_FAR):
                    walked = tr["path"].get(cx)
                    if walked is None or not _solid(sim, cx, walked[1], walked[0], arena):
                        holes += 1
                row["holes"] = holes
                row["stray"] = max(used - tr["width"], 0)
            rows.append(row)
            if dump and outcome != "crossed":
                with open(dump, "a") as fh:
                    fh.write("== %s %s width %d\n" % (scenario, outcome, tr["width"]))
                    fh.write("\n".join(tr.get("hist", [])[-45:]) + "\n")
            tr["done"] = True
            sim.ticks[arena] = 10 ** 7  # ends the round on the next step, so the arena respawns
    env.close()
    rows = rows[:trials]
    return summarise(rows, time.time() - started)


def summarise(rows: list[dict], seconds: float = 0.0) -> dict:
    out = {"trials": len(rows), "seconds": round(seconds, 1)}
    for kind in ("crossed", "fell", "timeout", "ended"):
        out[kind] = sum(r["outcome"] == kind for r in rows)
    crossed = [r for r in rows if r["outcome"] == "crossed"]
    if crossed:
        for key in ("t", "t_gap", "speed", "bps", "bps_core", "blocks", "holes", "stray", "hp_lost"):
            vals = np.array([r[key] for r in crossed], dtype=float)
            out[key + "_mean"] = round(float(vals.mean()), 3)
            out[key + "_median"] = round(float(np.median(vals)), 3)
        out["wet"] = sum(bool(r.get("wet")) for r in crossed)
    owned = {}
    for r in rows:
        for k, v in r.get("owned", {}).items():
            owned[k] = owned.get(k, 0) + v
    out["owned_decisions"] = owned
    out["success_rate"] = round(out["crossed"] / max(len(rows), 1), 3)
    return out


def main(argv=None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="god bridge gap scenarios")
    parser.add_argument("scenario", choices=sorted(GAP_SCENARIOS))
    parser.add_argument("--model", required=True)
    parser.add_argument("--trials", type=int, default=48)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--slot", default="scripted-guard")
    args = parser.parse_args(argv)
    result = measure(args.scenario, args.model, args.trials, args.envs, args.seed, args.limit, args.slot)
    flags = {k: os.environ.get(k, "") for k in ("UHC_GOD_BRIDGE", "UHC_WATER_BRIDGE", "UHC_GOD_BRIDGE_YAW", "UHC_EAT_UNDER_FIRE", "GB_BEFORE_EAT")}
    print(json.dumps({"scenario": args.scenario, "flags": flags, **result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
