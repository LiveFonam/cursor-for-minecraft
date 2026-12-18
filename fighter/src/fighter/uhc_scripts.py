"""Scripted survival moves that take a few heads in their own situation, and nothing else.

Why these are scripts rather than learned behaviour. The statistics rows say the network is not
learning them and is not close. Over one sampled fight it had 46 decisions where it was low enough
for a golden apple to matter and ate on none of them, 80 decisions where pillaring up was worth
the blocks and took none, and 124 rod chances of which it took 2. Each move is a short rule with
an unambiguous trigger. Spending a monolithic network's capacity on them is the wrong trade when
the same network cannot yet land a melee hit.

What stays learned. Approach, spacing, aim at the other player, swing timing, shield timing,
weapon choice, when to disengage and when to throw a pearl all depend on what the other player is
doing, so they belong to the network. These scripts hold a few heads only while a trigger holds,
and hand them straight back.

A lesson that cost a measurement. The first version of this module owned the item head and the use
key and nothing else, which is enough for a golden apple, since a bite needs no aim. It is not
enough for anything poured out of a bucket, which has to go at your feet, and the conditions got
worse rather than better: putting out fire fell from 8.3 percent to 0 and climbing out of lava
from 25.0 to 11.5, because the press was being spent while the view pointed anywhere. Every
pouring script now owns the pitch as well, looks straight down, and presses on an edge once the
aim has settled, which is what each drill's own reference expert does.

Every field a rule reads is one a real client can see: its own health, inventory, fire and fall
state, whether it stands in lava or a web, how far the other player is and what is in their hand.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import actions as A
from . import constants as C
from . import items as I
from . import loops
from .uhc_obs import UHC_INTERFACE, UhcInterface

# When a golden apple is worth the 32 ticks it costs.
LOW_HEALTH = 12.0
# Closer than this and eating hands over free hits, so the routine breaks off first.
EAT_SAFE_RANGE = float(os.environ.get("UHC_EAT_RANGE", "8.0") or 8.0)
# with UHC_SCRIPTS_WIN=1 (uhc_experts.py) the bite really happens, and against the synth copy on flat
# ground UHC_EAT_RANGE=0 (eat whenever low) lifted s52 from 17.2 to 26.5 and 28.4 per cent decided on 2 seeds
# A wall worth standing behind is 2 blocks, which is what hides a standing player's body.
COVER_BLOCKS = 2
# A fall worth a bucket. Below this the landing is cheaper than the press.
CLUTCH_FALL = 4.0
# Water goes at your feet, so every pour looks straight down.
POUR_PITCH = 90.0
# The aim counts as settled inside this, the same figure the drills use.
SETTLED_DEGREES = 2.0
# Distance from the eye to the ground at which a clutch press still lands in time.
CLUTCH_EYE = 4.4
# How far down to look for the ground. Past this the fall is not close to over.
CLUTCH_LOOK = 24.0
# Tower then eat (opt in, 0 is off so every older run is unchanged). Low, apple and blocks in hand and
# the other player too close to eat: pillar up until the feet are this many blocks above theirs, then eat up
# there. Melee reach is 3 from the eye, and 4 blocks puts the feet 2.4 above a standing player's eye, so a
# player right underneath has to look nearly straight up to reach. Set with UHC_TOWER_UP.
TOWER_UP = float(os.environ.get("UHC_TOWER_UP", "0") or 0)
# Close in (opt in, 0 is off). The fighter times out 56 per cent of rounds against pvp_basic at 15 or more
# health on both sides and is in reach on 6 per cent of decisions, so it hangs back. When it is not low and the
# other player is between CLOSE_IN_FROM and CLOSE_IN_TO blocks away, walk and sprint straight at them, the turn
# included. Inside CLOSE_IN_FROM the melee slot has the fight. Set with UHC_CLOSE_IN (the far edge, try 12).
CLOSE_IN_TO = float(os.environ.get("UHC_CLOSE_IN", "0") or 0)
CLOSE_IN_FROM = 4.5  # the melee slot takes over at 4.5 and closes the last step itself (was 3.5)
STUCK_SPEED = 0.08  # blocks a tick, a sprint is about 0.28, so under this with forward held it is blocked
# A block goes in once the jump is no longer carrying the body up fast, which is the same figure the
# block pillar drill's reference expert uses.
BLOCK_PLACE_VY = 0.25


def _gap(sim, seat: int) -> np.ndarray:
    """Horizontal distance to the other player, which any client can read off the screen."""
    delta = sim.pos[:, 1 - seat] - sim.pos[:, seat]
    return np.hypot(delta[:, 0], delta[:, 2])


def _has(sim, seat: int, code: int) -> np.ndarray:
    return sim.items.count[:, seat, code] > 0


def _using(sim, seat: int) -> np.ndarray:
    """Whether the use key was already held on an item last decision, so a press is an edge."""
    hands = getattr(sim, "uhc_hands", None)
    if hands is None:
        return np.zeros(sim.n, dtype=bool)
    return hands.use_held(seat)


# Pillar fix (opt in with UHC_PILLAR_FIX=1). Within SETTLED_DEGREES of straight down the step
# closest to the rest is a fine one (under 1 degree), and fine steps are masked within 9 blocks of the other player,
# so the script's narrowing was skipped and the melee slot's aim at their chest took the pitch head. Next to a tower
# the look went 40 up and 40 down every other decision and the pillar never grew (traced against tower_archer: 120
# decisions of jumps at the tower's foot, 1 block placed). Settled now holds the pitch (the neutral step, always legal).
PILLAR_FIX = os.environ.get("UHC_PILLAR_FIX", "0") == "1"


def _look_down(sim, seat: int) -> tuple[np.ndarray, np.ndarray]:
    """The pitch head choice that turns toward straight down, and whether it is there yet."""
    error = POUR_PITCH - sim.pitch[:, seat]
    _yaw_index, pitch_index = A.turn_indices(np.zeros(sim.n), error)
    settled = np.abs(error) < SETTLED_DEGREES
    if PILLAR_FIX:
        pitch_index = np.where(settled, A.NEUTRAL_PITCH, pitch_index)
    return pitch_index, settled


def _cover_height(sim, seat: int, want: np.ndarray | None = None) -> np.ndarray:
    """How many solid blocks stand in the cell between this player and the other one.

    Counted from the world rather than from a memory of what was placed, so cover someone else
    built, or terrain, counts the same as cover this player made.

    `want`: count only these arenas and read 0 for the rest. The callers pass the arenas where every other
    condition of their trigger already holds, since the count decides nothing anywhere else.
    """
    if sim.world is None:
        return np.zeros(sim.n, dtype=np.int64)
    if want is not None and not want.any():
        return np.zeros(sim.n, dtype=np.int64)
    delta = sim.pos[:, 1 - seat] - sim.pos[:, seat]
    flat = np.hypot(delta[:, 0], delta[:, 2])
    step = np.where(flat[:, None] > 1e-6, delta[:, [0, 2]] / np.maximum(flat, 1e-6)[:, None], 0.0)
    cell_x = np.floor(sim.pos[:, seat, 0] + step[:, 0]).astype(int)
    cell_z = np.floor(sim.pos[:, seat, 2] + step[:, 1]).astype(int)
    foot = np.floor(sim.pos[:, seat, 1]).astype(int)
    out = np.zeros(sim.n, dtype=np.int64)
    picked = np.arange(sim.n) if want is None else np.flatnonzero(want)
    if loops.world_reads_plain(sim.world):
        # The same world.block reads, all in one C call, with the per arena loop below as the fallback.
        arena = np.repeat(picked, COVER_BLOCKS)
        up = np.tile(np.arange(COVER_BLOCKS), len(picked))
        cells = loops.get_cells(sim.world, arena, np.repeat(cell_x[picked], COVER_BLOCKS),
                                np.repeat(foot[picked], COVER_BLOCKS) + up, np.repeat(cell_z[picked], COVER_BLOCKS))
        out[picked] = ((cells & 0xFF) != 0).reshape(len(picked), COVER_BLOCKS).sum(axis=1)
        return out
    for arena in picked.tolist():
        for up in range(COVER_BLOCKS):
            if sim.world.block(int(cell_x[arena]), int(foot[arena] + up), int(cell_z[arena]), arena=arena):
                out[arena] += 1
    return out


def _aiming_at_me(sim, seat: int) -> np.ndarray:
    """Whether the other player is holding a bow or a crossbow.

    Read from their hand rather than their inventory, because a hand is what a real client sees.
    """
    held = sim.weapon[:, 1 - seat]
    return (held == C.BOW) | (held == C.CROSSBOW)


@dataclass(frozen=True)
class Script:
    """One scripted move.

    when: the trigger, 1 flag per arena.
    plan: returns the item code and a head to choice mapping for the heads this script holds.
    note: what it is for.
    """

    name: str
    when: Callable
    plan: Callable
    note: str


def _pour_plan(sim, seat: int):
    """Look straight down and press once settled, which is how water reaches your feet."""
    pitch, settled = _look_down(sim, seat)
    press = (settled & ~_using(sim, seat)).astype(np.int64)
    return np.full(sim.n, I.WATER_BUCKET, dtype=np.int64), {A.PITCH: pitch, A.USE: press}


def _ground_below(sim, seat: int) -> np.ndarray:
    """Distance from the eye to the first block straight down, or far if there is none.

    Measured rather than assumed. The first version of this subtracted a hardcoded floor height,
    which is only right in a drill with a flat floor at a known level and wrong in any real
    world, and it is why the clutch scored 0 on every round: the press condition was being
    compared against the wrong datum. A player judging a fall looks down and sees the ground, so
    a ray straight down is both correct and something a client can do.
    """
    if sim.world is None:
        return np.full(sim.n, 1e3)
    eyes = sim.eyes()[:, seat : seat + 1].copy()
    down = np.zeros_like(eyes)
    down[:, :, 1] = -1.0
    hit, _cell, _face, distance = sim.world.ray_block_many(eyes, down, CLUTCH_LOOK)
    return np.where(hit[:, 0], distance[:, 0], 1e3)


def _clutch_plan(sim, seat: int):
    """The same pour, held until the ground is close enough for the water to land in time."""
    pitch, settled = _look_down(sim, seat)
    press = (settled & (_ground_below(sim, seat) <= CLUTCH_EYE) & ~_using(sim, seat)).astype(np.int64)
    return np.full(sim.n, I.WATER_BUCKET, dtype=np.int64), {A.PITCH: pitch, A.USE: press}


def _block_plan(sim, seat: int):
    """Look down, jump, and place while airborne, which is the only way a block gets underfoot.

    The first version looked down and pressed, and placed nothing at all: a solid block cannot go in
    the cell the body is standing in, so every press failed silently while still being billed. A farm
    hunt measured 0 blocks across 120 presses, costing up to 6.0 reward a round, which is more than
    winning the round pays, and the script was retired over it.

    The pitch was never the problem. What was missing is the jump and the timing, which the block
    pillar drill's own reference expert has always had, at uhc_drills.py:500. Jump from the ground, then
    press once airborne and no longer rising quickly, so the cell underfoot is empty when the block
    goes in. `above` guards the case where the body is below the cell boundary it is about to fill.
    """
    pitch, settled = _look_down(sim, seat)
    grounded = sim.on_ground[:, seat]
    above = sim.pos[:, seat, 1] - np.floor(sim.pos[:, seat, 1] + 1e-6)
    slow = sim.vel[:, seat, 1] < BLOCK_PLACE_VY
    heads = {}
    if PILLAR_FIX:
        yaw, edge_pitch, edge, edge_settled = _edge_aim(sim, seat)
        if edge.any():
            pitch = np.where(edge, edge_pitch, pitch)
            settled = np.where(edge, edge_settled, settled)
            heads[A.YAW] = np.where(edge, yaw, -1)
    jump = (settled & grounded).astype(np.int64)
    press = (settled & ~grounded & (above >= 0.0) & slow & ~_using(sim, seat)).astype(np.int64)
    heads.update({A.PITCH: pitch, A.JUMP: jump, A.USE: press})
    return np.full(sim.n, I.BLOCK, dtype=np.int64), heads


def _edge_aim(sim, seat: int):
    """Part of the pillar fix (UHC_PILLAR_FIX=1). A body on the edge of its pillar, with air under its centre, looks
    straight down at nothing within reach and every press fails (traced: 545 of 5867 pillar decisions at a tower's
    foot under the human profile). Those rows look at the top of the block the body stands on instead, so the new
    block goes on top of it and the pillar grows off centre. Returns the yaw and pitch head choices, which rows
    stand on an edge, and whether the look is there (within 2 degrees)."""
    n = sim.n
    yaw = np.full(n, A.NEUTRAL_YAW, dtype=np.int64)
    pitch = np.full(n, A.NEUTRAL_PITCH, dtype=np.int64)
    edge = np.zeros(n, dtype=bool)
    settled = np.zeros(n, dtype=bool)
    if sim.world is None:
        return yaw, pitch, edge, settled
    half = C.PLAYER_WIDTH / 2.0 - 1e-3
    eyes = sim.eyes()[:, seat]
    for arena in range(n):
        x, y, z = sim.pos[arena, seat]
        # the block the body stands on, or (in a jump) the one it will land on, within 2 below the feet
        best = None
        for down in range(0, 3):
            cy = int(np.floor(y - 0.05)) - down
            if _solid(sim, x, cy, z, arena):
                break
            for dx in (-half, half):
                for dz in (-half, half):
                    cx, cz = int(np.floor(x + dx)), int(np.floor(z + dz))
                    if _solid(sim, cx + 0.5, cy, cz + 0.5, arena):
                        d = (cx + 0.5 - x) ** 2 + (cz + 0.5 - z) ** 2
                        if best is None or d < best[0]:
                            best = (d, cx, cz, cy)
            if best is not None:
                break
        if best is None:
            continue
        cy = best[3]
        delta = np.array([best[1] + 0.5, cy + 1.0, best[2] + 0.5]) - eyes[arena]
        want_yaw = np.degrees(np.arctan2(-delta[0], delta[2]))
        want_pitch = -np.degrees(np.arctan2(delta[1], np.hypot(delta[0], delta[2])))
        yaw_error = (want_yaw - sim.yaw[arena, seat] + 180.0) % 360.0 - 180.0
        pitch_error = want_pitch - sim.pitch[arena, seat]
        yi, pi = A.turn_indices(np.array([yaw_error]), np.array([pitch_error]))
        # under a degree the closest step is a fine one, masked near the other player: hold instead
        yaw[arena] = A.NEUTRAL_YAW if abs(yaw_error) < 1.0 else int(yi[0])
        pitch[arena] = A.NEUTRAL_PITCH if abs(pitch_error) < 1.0 else int(pi[0])
        edge[arena] = True
        settled[arena] = abs(yaw_error) < SETTLED_DEGREES and abs(pitch_error) < SETTLED_DEGREES
    return yaw, pitch, edge, settled


def _eat_plan(sim, seat: int):
    """A bite needs no aim, and the key is held rather than tapped, since eating takes 32 ticks."""
    return np.full(sim.n, I.GOLDEN_APPLE, dtype=np.int64), {A.USE: np.ones(sim.n, dtype=np.int64)}


# No cover (opt in, UHC_NO_COVER=1). The cover script's plan is the block pillar, which builds under the body,
# while its trigger waits for 2 blocks in the cell between the players, which a pillar never builds. So it pillars
# under fire until the round ends: it owned 55 per cent of the decisions of rounds lost to the archer, with the eat
# range at 0 letting it fire at any distance.
NO_COVER = os.environ.get("UHC_NO_COVER", "0") == "1"


def _needs_cover(sim, seat: int) -> np.ndarray:
    """Low, out of melee, a bow in their hand, and not enough cover standing yet.

    Distance on its own is not a reason to wall up, it is a reason to eat, since crossing 8 blocks
    takes longer than the 32 ticks a bite costs. Only a bow in their hand makes the ground
    worthless.
    """
    if NO_COVER:
        return np.zeros(sim.n, dtype=bool)
    rest = (
        (sim.hp[:, seat] <= LOW_HEALTH)
        & _has(sim, seat, I.GOLDEN_APPLE)
        & _has(sim, seat, I.BLOCK)
        & (_gap(sim, seat) >= EAT_SAFE_RANGE)
        & _aiming_at_me(sim, seat)
    )
    return rest & (_cover_height(sim, seat, rest) < COVER_BLOCKS)


def _above_them(sim, seat: int) -> np.ndarray:
    """How far this player's feet are above the other player's."""
    return sim.pos[:, seat, 1] - sim.pos[:, 1 - seat, 1]


def _needs_tower(sim, seat: int) -> np.ndarray:
    """Low, apple and blocks in hand, too close to eat, and not yet high enough above them (TOWER_UP)."""
    if TOWER_UP <= 0:
        return np.zeros(sim.n, dtype=bool)
    return (
        (sim.hp[:, seat] <= LOW_HEALTH)
        & _has(sim, seat, I.GOLDEN_APPLE)
        & _has(sim, seat, I.BLOCK)
        & (_gap(sim, seat) < EAT_SAFE_RANGE)
        & (_above_them(sim, seat) < TOWER_UP)
    )


# Not under fire (opt in, UHC_EAT_UNDER_FIRE=<health>). Against the archer (bow out from 3.5 to 13 blocks)
# the fighter ate 167 decisions a round standing in its arrows. While their bow is out and they are past
# CLOSE_IN_FROM, only eat at this health or less, and close in otherwise.
EAT_UNDER_FIRE = float(os.environ.get("UHC_EAT_UNDER_FIRE", "0") or 0)


def _eat_now(sim, seat: int) -> np.ndarray:
    """Low, holding an apple, and either far enough or already behind cover (or up a tower)."""
    if FIX_EAT_SAFE > 0:
        # (a) the bite only with the other player FIX_EAT_SAFE or more away, or held by a web or water.
        base = _eat_now_plain(sim, seat)
        return base & ((_gap(sim, seat) >= FIX_EAT_SAFE) | _held_down(sim, seat))
    return _eat_now_plain(sim, seat)


def _eat_now_plain(sim, seat: int) -> np.ndarray:
    # Every branch below ands with low and holding an apple, so the cover count is only needed there.
    low_with_apple = (sim.hp[:, seat] <= LOW_HEALTH) & _has(sim, seat, I.GOLDEN_APPLE)
    sheltered = _cover_height(sim, seat, low_with_apple) >= COVER_BLOCKS
    if WALL_WIDTH > 0:
        sheltered = sheltered | _wall_up(sim, seat)
    if TOWER_UP > 0:
        sheltered = sheltered | (_above_them(sim, seat) >= TOWER_UP)
    if EAT_UNDER_FIRE > 0:
        shot_at = _aiming_at_me(sim, seat) & (_gap(sim, seat) > CLOSE_IN_FROM) & (sim.hp[:, seat] > EAT_UNDER_FIRE)
        return (sim.hp[:, seat] <= LOW_HEALTH) & _has(sim, seat, I.GOLDEN_APPLE) & ~shot_at & (
            sheltered | (_gap(sim, seat) >= EAT_SAFE_RANGE))
    return (
        (sim.hp[:, seat] <= LOW_HEALTH)
        & _has(sim, seat, I.GOLDEN_APPLE)
        & (sheltered | (_gap(sim, seat) >= EAT_SAFE_RANGE))
    )


def _close_in(sim, seat: int) -> np.ndarray:
    """Not low, the other player in the CLOSE_IN band, and no bow drawn or crossbow loading on our side."""
    if CLOSE_IN_TO <= 0:
        return np.zeros(sim.n, dtype=bool)
    gap = _gap(sim, seat)
    return (
        (sim.hp[:, seat] > LOW_HEALTH)
        & (gap >= CLOSE_IN_FROM)
        & (gap <= CLOSE_IN_TO)
        & (sim.draw_ticks[:, seat] <= 0)
        & (sim.load_ticks[:, seat] <= 0)
    )


def _close_in_plan(sim, seat: int):
    """Face them and run at them: yaw toward their body, forward and sprint held, the hand left alone."""
    delta = sim.pos[:, 1 - seat] - sim.pos[:, seat]
    want = np.degrees(np.arctan2(-delta[:, 0], delta[:, 2]))
    error = (want - sim.yaw[:, seat] + 180.0) % 360.0 - 180.0
    yaw, _pitch = A.turn_indices(error, np.zeros(sim.n))
    ones = np.ones(sim.n, dtype=np.int64)
    # Jump when pressing on and not moving. On the generated terrain timed out rounds spent 43 per cent of
    # their decisions 8+ blocks apart with forward held on every one of them: a 1 block step stops a walk dead and
    # this plan never jumped, so it ran into the hill for the rest of the round.
    speed = np.hypot(sim.vel[:, seat, 0], sim.vel[:, seat, 2])
    stuck = sim.on_ground[:, seat] & (speed < STUCK_SPEED)
    return np.full(sim.n, I.NO_ITEM, dtype=np.int64), {
        A.YAW: yaw, A.FORWARD: ones * A.KEY_FORWARD, A.SPRINT: ones, A.JUMP: stuck.astype(np.int64)}


# No bow up close (opt in, UHC_NO_BOW_CLOSE=1). Against the synth copy s81 at 4M was in reach, aimed and
# charged without swinging on 906 decisions in 60 rounds, and 64 per cent of them it held a bow, whose draw locks
# the weapon switch so the melee slot could not pull the axe. Inside this gap: let go of the draw, take the axe.
NO_BOW_CLOSE = os.environ.get("UHC_NO_BOW_CLOSE", "0") == "1"
NO_BOW_GAP = 4.5


def _bow_close(sim, seat: int) -> np.ndarray:
    if not NO_BOW_CLOSE:
        return np.zeros(sim.n, dtype=bool)
    return (sim.weapon[:, seat] == C.BOW) & (_gap(sim, seat) <= NO_BOW_GAP)


def _bow_close_plan(sim, seat: int):
    """Release the use key, which ends the draw, and ask for the axe, which is legal once the draw is over."""
    zeros = np.zeros(sim.n, dtype=np.int64)
    axe = np.full(sim.n, int(A.WEAPON_ACTION[C.AXE]), dtype=np.int64)
    return np.full(sim.n, I.NO_ITEM, dtype=np.int64), {A.USE: zeros, A.WEAPON: axe}


# Anti tower (opt in, UHC_ANTI_TOWER=1). A player pillared up in the first live round and the fighter did
# nothing for 2 minutes: no shot, no blocks. Once the other player's feet are TOWER_ABOVE or more above ours
# (higher than any jump), it either pillars up after them when close and holding blocks, or draws the bow and
# shoots them down. Both hand back as soon as they are level again.
ANTI_TOWER = os.environ.get("UHC_ANTI_TOWER", "0") == "1"
TOWER_ABOVE = 1.3  # a jump lifts the feet 1.25, so this is a ledge or a tower, never a jump
CHASE_GAP = 2.5  # build right beside the tower, inside reach once level
APPROACH_GAP = 8.0  # walk up to the tower from this far, then build
AIM_SETTLED = 3.0


TOWER_KEEP = 0.5  # once chasing, keep climbing until the feet are within this of theirs


def _on_placed_block(sim, who: int, want: np.ndarray | None = None) -> np.ndarray:
    """Whether body `who` stands on a block players place (cobblestone or planks), read from the world.

    `want`: read only these arenas, False for the rest. The callers pass the arenas where the answer can
    change their trigger, so the per arena world reads are skipped wherever the bodies are level.
    """
    if sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    from .world import blocks as B

    placed = {B.BLOCK_ID["cobblestone"], B.BLOCK_ID["oak_planks"]}
    out = np.zeros(sim.n, dtype=bool)
    half = C.PLAYER_WIDTH / 2.0 - 1e-3
    for arena in (range(sim.n) if want is None else np.flatnonzero(want).tolist()):
        x, y, z = sim.pos[arena, who]
        bx, bz = int(np.floor(x)), int(np.floor(z))
        # the first block under the feet within 3, so a jump while building does not read as standing on air
        for down in range(0, 3):
            block = sim.world.block(bx, int(np.floor(y - 0.05)) - down, bz, arena=arena)
            if block:
                out[arena] = block in placed
                break
        if TOWER_FIRST and not out[arena]:
            # at the edge of a pillar the body centre hangs over the next column, so the centre read
            # found air or the lava he pours down there and said no tower. lava_dropper sneaks to that edge to pour,
            # so chase_up never started against it (traced in a unit round: 175 decisions idle under him, burning).
            # With TOWER_FIRST every column under the body counts, fluids skipped.
            for cx, cz in {(int(np.floor(x + sx)), int(np.floor(z + sz))) for sx in (-half, half) for sz in (-half, half)}:
                for down in range(0, 3):
                    block = sim.world.block(cx, int(np.floor(y - 0.05)) - down, cz, arena=arena)
                    if block and block not in (B.WATER, B.LAVA):
                        out[arena] |= block in placed
                        break
    return out


def _they_tower(sim, seat: int) -> np.ndarray:
    """They are on a tower and we are still below it.

    Starts when their feet are TOWER_ABOVE over ours (more than any jump) and keeps going until ours are within
    TOWER_KEEP, so the climb ends level with them where the melee slot's aim at the chest is inside reach. The
    state only changes while we stand on something. Re-deciding in the air was a loop: each jump took the gap
    under the margin, the script let go, the landing took it back, and every switch to blocks and back zeroed
    the swing charge, so at the top it never swung. A reach based stop had the same trouble, ending about 3
    blocks under them where the chest was just out of reach."""
    rise = sim.pos[:, 1 - seat, 1] - sim.pos[:, seat, 1]
    # Only a built tower, never a hill: on the generated terrain the chase fired on natural height for 9 per
    # cent of timed out rounds. Players build with cobblestone or planks, the terrain is made of neither.
    # Below TOWER_KEEP (under TOWER_ABOVE too) the rise and the 0.0 it would become decide the same, so only those
    # arenas read the world.
    rise = np.where(_on_placed_block(sim, 1 - seat, rise >= TOWER_KEEP), rise, 0.0)
    state = getattr(sim, "_tower_chase", None)
    if state is None or state.shape != (sim.n, 2):
        state = np.zeros((sim.n, 2), dtype=bool)
        sim._tower_chase = state
    grounded = sim.on_ground[:, seat]
    decided = np.where(state[:, seat], rise >= TOWER_KEEP, rise >= TOWER_ABOVE)
    state[:, seat] = np.where(grounded, decided, state[:, seat] & (rise >= TOWER_KEEP))
    return state[:, seat]


# Shooting instead of racing a tower archer (SHOOT_ABOVE 3) went from 42 won to 28 won and 97 timeouts of 125: 10
# arrows do not kill through the kit's armour. Left in for later, off at infinity.
SHOOT_ABOVE = float(os.environ.get("UHC_SHOOT_ABOVE", "inf"))


# No tower race (UHC_TOWER_RACE=1). Traced against far_tower_archer (s91 2M, flat, tier kit, 40 rounds, old flags plus
# UHC_TOWER_FIRST): in the rounds not won the fighter pillared after it and it built on to stay 6 above, both up to
# 33 blocks, 30 blocks of cobblestone each, until the fighter fell off. Once their feet have risen RACE_GROWN while
# we climbed after them, they are a racer for the rest of the round: no chase_up or approach_tower against them
# while they are up, shoot_up takes it if we have arrows, and the fight goes on when they come down.
TOWER_RACE = os.environ.get("UHC_TOWER_RACE", "0") == "1"
RACE_GROWN = 2.0


def _race_state(sim):
    st = getattr(sim, "_tower_race", None)
    if st is None or st["racer"].shape[0] != sim.n:
        st = {"racer": np.zeros((sim.n, 2), dtype=bool), "on": np.zeros((sim.n, 2), dtype=bool),
              "them": np.zeros((sim.n, 2)), "me": np.zeros((sim.n, 2)), "tick": np.full((sim.n, 2), -1, dtype=np.int64)}
        sim._tower_race = st
    return st


def _racer(sim, seat: int) -> np.ndarray:
    st = _race_state(sim)
    ticks = np.asarray(sim.ticks).reshape(-1) if np.ndim(sim.ticks) else np.full(sim.n, int(sim.ticks))
    new_round = ticks < st["tick"][:, seat]
    st["tick"][:, seat] = ticks
    st["racer"][new_round, seat] = False
    st["on"][new_round, seat] = False
    them_y = sim.pos[:, 1 - seat, 1]
    me_y = sim.pos[:, seat, 1]
    rise = them_y - me_y
    up = rise >= TOWER_ABOVE
    start = up & ~st["on"][:, seat]
    st["on"][start, seat] = True
    st["them"][start, seat] = them_y[start]
    st["me"][start, seat] = me_y[start]
    st["on"][~up & sim.on_ground[:, seat], seat] = False
    grown = st["on"][:, seat] & (them_y - st["them"][:, seat] >= RACE_GROWN) & (me_y - st["me"][:, seat] >= 1.0)
    st["racer"][grown, seat] = True
    return st["racer"][:, seat] & up


def _too_high_to_race(sim, seat: int) -> np.ndarray:
    """A tower archer keeps building to stay above, so racing it up only ends in a timeout (66 per cent of rounds
    against tower_archer timed out). From SHOOT_ABOVE up, with a bow, the bow is the answer."""
    rise = sim.pos[:, 1 - seat, 1] - sim.pos[:, seat, 1]
    out = (rise >= SHOOT_ABOVE) & _can_shoot(sim, seat)
    if TOWER_RACE:
        out = out | _racer(sim, seat)
    return out


# Lava free climb (UHC_LAVA_CLIMB=1, with UHC_ANTI_TOWER). The 2 rounds s91 lost to lava_dropper were lost
# pillaring inside the lava column: approach_tower stops 2.5 from his body, which hangs over the column he pours
# down, and chase_up builds wherever it stands. With lava near his tower, the climb goes up a column beside his
# pillar with no lava from our feet to above his: approach walks to that cell, chase_up starts once on it.
LAVA_CLIMB = os.environ.get("UHC_LAVA_CLIMB", "0") == "1"
CLIMB_AT = 0.4  # the body centre this close to the cell centre puts the pillar block in that cell
# Climb next to any tower (UHC_CLIMB_NEXT=1, with UHC_ANTI_TOWER). tower_archer builds while the fighter is out of
# its sword reach (3.2 from its eye to the chest), so a pillar 2.5 out races it up without end (traced against
# far_tower_archer: both to 33 blocks). From the cell right beside its pillar the chest is in that reach about 2
# blocks under its feet, it stops building to sword fight, and the climb catches up.
CLIMB_NEXT = os.environ.get("UHC_CLIMB_NEXT", "0") == "1"
_RING8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def _their_pillar(sim, seat: int, arena: int):
    """The block column the other player stands on (x, z, top y), or None."""
    from .world import blocks as B

    x, y, z = sim.pos[arena, 1 - seat]
    below = int(np.floor(y - 0.05))
    half = C.PLAYER_WIDTH / 2.0 - 1e-3
    spots = [(int(np.floor(x)), int(np.floor(z)))] + sorted(
        {(int(np.floor(x + sx)), int(np.floor(z + sz))) for sx in (-half, half) for sz in (-half, half)})
    for cx, cz in spots:
        block = sim.world.block(cx, below, cz, arena=arena)
        if block and block not in (B.WATER, B.LAVA):
            return cx, cz, below
    return None


def _climb_cells(sim, seat: int):
    """Per arena, whether lava is near his pillar and a lava free cell beside it exists, and that cell's centre."""
    found = np.zeros(sim.n, dtype=bool)
    cell = np.zeros((sim.n, 2))
    if not ((LAVA_CLIMB or CLIMB_NEXT) and ANTI_TOWER) or sim.world is None:
        return found, cell
    from .world import blocks as B

    for arena in range(sim.n):
        pillar = _their_pillar(sim, seat, arena)
        if pillar is None:
            continue
        px, pz, top = pillar
        feet = int(np.floor(sim.pos[arena, seat, 1] + 1e-6))
        span = range(feet - 1, top + 4)

        def lava_in(cx, cz):
            return any(_lava_at(sim, arena, cx, yy, cz) for yy in span)

        if not CLIMB_NEXT and not any(lava_in(px + dx, pz + dz) for dx in range(-2, 3) for dz in range(-2, 3)):
            continue  # no lava near his tower: the climb stays as it was
        hx, hz = int(np.floor(sim.pos[arena, 1 - seat, 0])), int(np.floor(sim.pos[arena, 1 - seat, 2]))
        mx, mz = sim.pos[arena, seat, 0], sim.pos[arena, seat, 2]
        best, best_score = None, None
        for dx, dz in _RING8:
            cx, cz = px + dx, pz + dz
            if (cx, cz) == (hx, hz) or lava_in(cx, cz):
                continue  # the column under his body (he pours down it) or any lava in it
            if any(sim.world.block(cx, yy, cz, arena=arena) not in (0, B.WATER) for yy in (feet, feet + 1)):
                continue  # a wall where the body would stand
            score = float(np.hypot(cx + 0.5 - mx, cz + 0.5 - mz))
            score += 2.0 * sum(lava_in(cx + ex, cz + ez) for ex, ez in _RING8[:4])  # the floor flow spreads
            if best_score is None or score < best_score:
                best, best_score = (cx + 0.5, cz + 0.5), score
        if best is not None:
            found[arena] = True
            cell[arena] = best
    return found, cell


def _climb_state(sim, seat: int):
    """(lava near his tower and a free cell, the cell centre, our distance to it, already up our own pillar)"""
    found, cell = _climb_cells(sim, seat)
    away = np.hypot(sim.pos[:, seat, 0] - cell[:, 0], sim.pos[:, seat, 2] - cell[:, 1])
    return found, cell, away, _on_placed_block(sim, seat)


def _chase_up(sim, seat: int) -> np.ndarray:
    if not ANTI_TOWER:
        return np.zeros(sim.n, dtype=bool)
    near = _gap(sim, seat) <= CHASE_GAP
    if LAVA_CLIMB or CLIMB_NEXT:
        tower = _they_tower(sim, seat)
        if tower.any():
            found, _cell, away, climbing = _climb_state(sim, seat)
            near = np.where(found, (away <= CLIMB_AT) | climbing, near)
    return _they_tower(sim, seat) & near & _has(sim, seat, I.BLOCK) & ~_too_high_to_race(sim, seat)


def _chase_up_plan(sim, seat: int):
    """The block pillar, standing still: walking while placing puts the blocks beside the body, not under it."""
    item, heads = _block_plan(sim, seat)
    heads = dict(heads)
    heads[A.FORWARD] = np.full(sim.n, A.NEUTRAL_FORWARD, dtype=np.int64)
    heads[A.STRAFE] = np.full(sim.n, A.NEUTRAL_STRAFE, dtype=np.int64)
    heads[A.SPRINT] = np.zeros(sim.n, dtype=np.int64)
    return item, heads


def _approach_tower(sim, seat: int) -> np.ndarray:
    if not ANTI_TOWER:
        return np.zeros(sim.n, dtype=bool)
    gap = _gap(sim, seat)
    far = gap > CHASE_GAP
    if LAVA_CLIMB or CLIMB_NEXT:
        tower = _they_tower(sim, seat)
        if tower.any():
            found, _cell, away, climbing = _climb_state(sim, seat)
            far = np.where(found, (away > CLIMB_AT) & ~climbing, far)
    return (_they_tower(sim, seat) & far & (gap <= APPROACH_GAP) & _has(sim, seat, I.BLOCK)
            & ~_too_high_to_race(sim, seat))


def _approach_tower_plan(sim, seat: int):
    """close_in's run at them, or with lava near the tower a walk onto the lava free cell beside it."""
    item, heads = _close_in_plan(sim, seat)
    if not (LAVA_CLIMB or CLIMB_NEXT):
        return item, heads
    found, cell, away, _climbing = _climb_state(sim, seat)
    if not found.any():
        return item, heads
    heads = dict(heads)
    delta_x = cell[:, 0] - sim.pos[:, seat, 0]
    delta_z = cell[:, 1] - sim.pos[:, seat, 2]
    want = np.degrees(np.arctan2(-delta_x, delta_z))
    error = (want - sim.yaw[:, seat] + 180.0) % 360.0 - 180.0
    yaw, _pitch = A.turn_indices(error, np.zeros(sim.n))
    lined_up = np.abs(error) < 30.0
    heads[A.YAW] = np.where(found, yaw, heads[A.YAW])
    # walk, not sprint, for the last 2 blocks so it stops on the cell, and hold still while turning toward it
    go = np.where(lined_up & (away > CLIMB_AT * 0.6), A.KEY_FORWARD, A.NEUTRAL_FORWARD)
    heads[A.FORWARD] = np.where(found, go, heads[A.FORWARD]).astype(np.int64)
    heads[A.SPRINT] = np.where(found, (away > 2.0).astype(np.int64), heads[A.SPRINT])
    return item, heads


COME_DOWN = 2.0  # our feet this far above theirs, after a knock off, and we step off toward them


def _come_down(sim, seat: int) -> np.ndarray:
    """Up a pillar of our own with them below: walk off toward them rather than stand up there."""
    if not ANTI_TOWER:
        return np.zeros(sim.n, dtype=bool)
    above = (sim.pos[:, seat, 1] - sim.pos[:, 1 - seat, 1]) >= COME_DOWN
    return above & _on_placed_block(sim, seat, above)


def _can_shoot(sim, seat: int) -> np.ndarray:
    return sim.combat.has_bow[:, seat] & (sim.ammo[:, seat] > 0)


def _shoot_up(sim, seat: int) -> np.ndarray:
    if not ANTI_TOWER:
        return np.zeros(sim.n, dtype=bool)
    return _they_tower(sim, seat) & _can_shoot(sim, seat) & ~_chase_up(sim, seat) & ~_approach_tower(sim, seat)


def _shoot_up_plan(sim, seat: int):
    """Bow out, aim at the chest with the drop allowed for, draw to full and let go once the aim has settled."""
    eye = sim.eyes()[:, seat]
    chest = sim.pos[:, 1 - seat].copy()
    chest[:, 1] += C.PLAYER_HEIGHT / 2.0
    delta = chest - eye
    flat = np.maximum(np.hypot(delta[:, 0], delta[:, 2]), 1e-3)
    flight = flat / C.BOW_MAX_SPEED
    drop = 0.5 * C.ARROW_GRAVITY * flight * flight
    want_yaw = np.degrees(np.arctan2(-delta[:, 0], delta[:, 2]))
    want_pitch = -np.degrees(np.arctan2(delta[:, 1] + drop, flat))
    yaw_error = (want_yaw - sim.yaw[:, seat] + 180.0) % 360.0 - 180.0
    pitch_error = want_pitch - sim.pitch[:, seat]
    yaw, pitch = A.turn_indices(yaw_error, pitch_error)
    holding = sim.weapon[:, seat] == C.BOW
    settled = (np.abs(yaw_error) < AIM_SETTLED) & (np.abs(pitch_error) < AIM_SETTLED)
    release = holding & (sim.draw_ticks[:, seat] >= C.BOW_FULL_DRAW_TICKS) & settled
    use = (holding & ~release).astype(np.int64)
    weapon = np.where(holding, A.WEAPON_KEEP, int(A.WEAPON_ACTION[C.BOW])).astype(np.int64)
    return np.full(sim.n, I.NO_ITEM, dtype=np.int64), {A.YAW: yaw, A.PITCH: pitch, A.USE: use, A.WEAPON: weapon}


# Unstick (opt in, UHC_UNSTICK=1). Timed out rounds against the shield holder on the generated terrain spent
# 42 per cent of their decisions 8+ blocks apart, forward held on all of them and the body barely moving on 94 per
# cent, mostly level with the other player: walking into something taller than a jump, a tree trunk most likely.
# Moved under UNSTICK_MOVED blocks over the last UNSTICK_WINDOW decisions while more than CLOSE_IN_FROM apart: run
# sideways, jumping, for UNSTICK_FOR decisions, switching side each time it happens again.
UNSTICK = os.environ.get("UHC_UNSTICK", "0") == "1"
UNSTICK_WINDOW = 20
UNSTICK_MOVED = 1.0
UNSTICK_FOR = 15


# Shoot back (opt in, UHC_SHOOT_BACK=1). Against the archer on flat ground, which holds a bow and keeps 8 to 13
# blocks away, the fighter won 41.6 per cent of all rounds with 14 per cent timeouts: it chased and never shot.
# With a bow in their hand and SHOOT_BACK_FROM or more between us, draw ours and shoot, same aim as shoot_up.
SHOOT_BACK = os.environ.get("UHC_SHOOT_BACK", "0") == "1"
SHOOT_BACK_FROM = 8.0


def _shoot_back(sim, seat: int) -> np.ndarray:
    if not SHOOT_BACK:
        return np.zeros(sim.n, dtype=bool)
    return _aiming_at_me(sim, seat) & (_gap(sim, seat) >= SHOOT_BACK_FROM) & _can_shoot(sim, seat)


# Block arrows (opt in, UHC_BLOCK_ARROWS=1). Shooting back lost the bow duel to the archer (19 won, 94 lost),
# so instead: while they draw a bow or load a crossbow from 4.5+ away, face them with the shield up and keep walking
# in. Their draw takes 20 ticks and the shield 6, so it is up before the arrow. Off as soon as the draw ends.
BLOCK_ARROWS = os.environ.get("UHC_BLOCK_ARROWS", "0") == "1"
DRAW_SEEN = int(os.environ.get("UHC_DRAW_SEEN", "4") or 4)  # ticks into their draw before raising; 14 raises it just in time for a full draw (20 ticks, shield 6)


def _block_arrows(sim, seat: int) -> np.ndarray:
    if not BLOCK_ARROWS:
        return np.zeros(sim.n, dtype=bool)
    other = 1 - seat
    drawing = (sim.draw_ticks[:, other] >= DRAW_SEEN) | (sim.load_ticks[:, other] >= DRAW_SEEN) | sim.loaded[:, other]
    ready = sim.combat.has_shield[:, seat] & (sim.shield_disabled[:, seat] <= 0) & (sim.weapon[:, seat] <= C.AXE)
    return drawing & _aiming_at_me(sim, seat) & ready & (_gap(sim, seat) >= CLOSE_IN_FROM)


def _block_arrows_plan(sim, seat: int):
    item, heads = _close_in_plan(sim, seat)
    heads = dict(heads)
    heads[A.USE] = np.ones(sim.n, dtype=np.int64)
    heads[A.SPRINT] = np.zeros(sim.n, dtype=np.int64)  # a raised shield and a sprint cannot coexist
    heads[A.JUMP] = np.zeros(sim.n, dtype=np.int64)
    return item, heads


# Smart axe (opt in, UHC_SMART_AXE=1). Dropping the shield whenever their axe is out lifted kit_fighter 74.2 to
# 93.6 and apple_shielder 84.3 to 88.0 but took synth from 97.6 to 49.6: those scripts only take the axe out for a
# raised shield, synth swings it all the time and the shield is what beats it. So watch them each round: while our
# shield is down, which weapon do they hold? A player that holds the sword then is a reactive axer, and against
# their axe the shield only hands over a 5 second window, so it stays down. Anyone else keeps the guard.
SMART_AXE = os.environ.get("UHC_SMART_AXE", "0") == "1"
SMART_AXE_SEEN = 20  # decisions of evidence first
SMART_AXE_SWORD_SEEN = 10  # decisions holding a sword near us while our shield was down


def _axe_state(sim):
    st = getattr(sim, "_smart_axe", None)
    if st is None or st["sword"].shape != (sim.n, 2):
        st = {"sword": np.zeros((sim.n, 2)), "axe": np.zeros((sim.n, 2)), "tick": np.full((sim.n, 2), -1, dtype=np.int64)}
        sim._smart_axe = st
    return st


def _drop_vs_axer(sim, seat: int) -> np.ndarray:
    if not SMART_AXE:
        return np.zeros(sim.n, dtype=bool)
    st = _axe_state(sim)
    other = 1 - seat
    ticks = np.asarray(sim.ticks).reshape(-1)
    fresh = ticks != st["tick"][:, seat]
    st["tick"][fresh, seat] = ticks[fresh]
    new_round = fresh & (ticks < 4)
    st["sword"][new_round, seat] = 0
    st["axe"][new_round, seat] = 0
    near = _gap(sim, seat) <= 6.0
    ours_down = sim.shield_ticks[:, seat] <= 0
    look = fresh & near & ours_down
    st["sword"][look, seat] += sim.weapon[look, other] == C.SWORD
    st["axe"][look, seat] += sim.weapon[look, other] == C.AXE
    seen = st["sword"][:, seat] + st["axe"][:, seat]
    # Measured (scratchpad axe_diag.py): the kit scripts hold the sword 12 to 40 per cent of the decisions our shield
    # is down near them, the synth copy 0 of 5555. So any real sword use marks a player that switches to the axe for
    # shields, and the synth copy never qualifies.
    reactive = (seen >= SMART_AXE_SEEN) & (st["sword"][:, seat] >= SMART_AXE_SWORD_SEEN)
    fire = reactive & (sim.weapon[:, other] == C.AXE) & (_gap(sim, seat) <= CLOSE_IN_FROM)
    if TOWER_FIRST and ANTI_TOWER and fire.any():
        fire &= ~_they_tower(sim, seat)  # a player up a tower is chase_up's, not a melee axer
    return fire


# Sword against no shield (opt in, UHC_SWORD_OPEN=1). The melee slot always takes the axe. Against a player
# who never raises a shield (the archer) the sword is the faster damage, 7 every 12.5 ticks against 9 every 20, and
# the archer's timed out rounds ended with it on 6.9 health after 21 dealt. So once SWORD_OPEN_AFTER decisions of a
# round have passed with their shield never up, take the sword in melee range. Synth and every shield script raise
# theirs, so for them this never fires.
SWORD_OPEN = os.environ.get("UHC_SWORD_OPEN", "0") == "1"
SWORD_OPEN_AFTER = 40


def _sword_open_state(sim):
    st = getattr(sim, "_sword_open", None)
    if st is None or st["seen"].shape != (sim.n, 2):
        st = {"seen": np.zeros((sim.n, 2), dtype=bool), "count": np.zeros((sim.n, 2), dtype=np.int64),
              "tick": np.full((sim.n, 2), -1, dtype=np.int64)}
        sim._sword_open = st
    return st


def _sword_open(sim, seat: int) -> np.ndarray:
    if not SWORD_OPEN:
        return np.zeros(sim.n, dtype=bool)
    st = _sword_open_state(sim)
    other = 1 - seat
    ticks = np.asarray(sim.ticks).reshape(-1)
    fresh = ticks != st["tick"][:, seat]
    st["tick"][fresh, seat] = ticks[fresh]
    new_round = fresh & (ticks < 4)
    st["seen"][new_round, seat] = False
    st["count"][new_round, seat] = 0
    st["count"][fresh, seat] += 1
    st["seen"][:, seat] |= sim.shield_ticks[:, other] > 0
    open_player = ~st["seen"][:, seat] & (st["count"][:, seat] >= SWORD_OPEN_AFTER)
    # held for as long as it applies, sword in hand or not, or the slot's axe would swap back and zero the charge
    return open_player & (_gap(sim, seat) <= 6.0) & (sim.weapon[:, seat] <= C.AXE)


def _sword_open_plan(sim, seat: int):
    sword = np.full(sim.n, int(A.WEAPON_ACTION[C.SWORD]), dtype=np.int64)
    return np.full(sim.n, I.NO_ITEM, dtype=np.int64), {A.WEAPON: sword}


def _drop_vs_axer_plan(sim, seat: int):
    return np.full(sim.n, I.NO_ITEM, dtype=np.int64), {A.USE: np.zeros(sim.n, dtype=np.int64)}


def _swim_out(sim, seat: int) -> np.ndarray:
    """In water and not next to them: the unstick trace found the body swimming on 76 per cent of its stuck far
    decisions, mostly off the ground, so it never left a lake or the water it poured itself."""
    if not UNSTICK:
        return np.zeros(sim.n, dtype=bool)
    return sim.combat.in_water[:, seat] & (_gap(sim, seat) > 3.0)


def _swim_out_plan(sim, seat: int):
    """Face them, swim at them and hold jump, which rises in water and climbs out at the bank."""
    item, heads = _close_in_plan(sim, seat)
    heads = dict(heads)
    heads[A.JUMP] = np.ones(sim.n, dtype=np.int64)
    return item, heads


def _unstick_state(sim):
    st = getattr(sim, "_unstick", None)
    if st is None or st["hist"].shape[0] != sim.n:
        st = {"hist": np.zeros((sim.n, 2, UNSTICK_WINDOW, 2)), "filled": np.zeros((sim.n, 2), dtype=np.int64),
              "left": np.zeros((sim.n, 2), dtype=np.int64), "side": np.ones((sim.n, 2), dtype=np.int64),
              "tick": np.full((sim.n, 2), -1, dtype=np.int64)}
        sim._unstick = st
    return st


def _unstick(sim, seat: int) -> np.ndarray:
    if not UNSTICK:
        return np.zeros(sim.n, dtype=bool)
    st = _unstick_state(sim)
    ticks = np.asarray(sim.ticks).reshape(-1) if np.ndim(sim.ticks) else np.full(sim.n, int(sim.ticks))
    fresh = ticks != st["tick"][:, seat]  # advance once a decision, however often the scripts are asked
    st["tick"][fresh, seat] = ticks[fresh]
    reset = fresh & (ticks < 4)  # a new round
    st["filled"][reset, seat] = 0
    st["left"][reset, seat] = 0
    here = sim.pos[:, seat][:, [0, 2]]
    slot = st["filled"][:, seat] % UNSTICK_WINDOW
    rows = np.flatnonzero(fresh)
    oldest = st["hist"][rows, seat, slot[rows]].copy()
    full = st["filled"][rows, seat] >= UNSTICK_WINDOW
    st["hist"][rows, seat, slot[rows]] = here[rows]
    st["filled"][rows, seat] += 1
    moved = np.linalg.norm(here[rows] - oldest, axis=1)
    far = _gap(sim, seat)[rows] > CLOSE_IN_FROM
    start = full & (moved < UNSTICK_MOVED) & far & (st["left"][rows, seat] == 0)
    st["side"][rows[start], seat] *= -1
    st["left"][rows[start], seat] = UNSTICK_FOR
    st["filled"][rows[start], seat] = 0  # check the next stall on fresh positions
    active = st["left"][:, seat] > 0
    st["left"][rows, seat] = np.maximum(st["left"][rows, seat] - 1, 0)
    return active


def _unstick_plan(sim, seat: int):
    st = _unstick_state(sim)
    ones = np.ones(sim.n, dtype=np.int64)
    side = np.where(st["side"][:, seat] > 0, A.KEY_RIGHT, A.KEY_LEFT).astype(np.int64)
    return np.full(sim.n, I.NO_ITEM, dtype=np.int64), {
        A.FORWARD: ones * A.KEY_FORWARD, A.STRAFE: side, A.SPRINT: ones,
        A.JUMP: sim.on_ground[:, seat].astype(np.int64)}


def _clutch(sim, seat: int) -> np.ndarray:
    """Airborne, falling, and far enough up that the landing would hurt.

    It claims the arena as soon as the fall is real, not when the ground is close, because
    turning to look straight down takes several decisions and a press that arrives after the
    landing is a wasted bucket. The plan then holds the press until the ground is in range.
    """
    return (
        ~sim.on_ground[:, seat]
        & (sim.vel[:, seat, 1] < 0.0)
        & (sim.combat.fall_distance[:, seat] >= CLUTCH_FALL)
        & (_spare_water(sim, seat) | (_has(sim, seat, I.WATER_BUCKET)
                                     & (sim.combat.fall_distance[:, seat] - 3.0 >= sim.hp[:, seat] - 1.0)))
    )


# Water reserve (UHC_WATER_RESERVE=1). The 2 rounds s91 lost to lava_dropper had used all 4 water buckets before the
# lava that killed it (on fire, falls, the network's own pours), and leave_lava needs one. With this on the last
# bucket is kept for lava and fire: the clutch only pours while 2 or more are left (it still pours its last one
# under a fall that would kill), the network cannot pick the water bucket while only 1 is left and it is not in
# lava, and the refill script scoops poured water back up.
WATER_RESERVE = os.environ.get("UHC_WATER_RESERVE", "0") == "1"


def _spare_water(sim, seat: int) -> np.ndarray:
    if not WATER_RESERVE:
        return _has(sim, seat, I.WATER_BUCKET)
    return sim.items.count[:, seat, I.WATER_BUCKET] >= 2


def reserve_water(sim, seat: int) -> np.ndarray:
    """Arenas where the network must not press the water bucket: the last one, kept for lava."""
    if not WATER_RESERVE:
        return np.zeros(sim.n, dtype=bool)
    return (sim.items.count[:, seat, I.WATER_BUCKET] == 1) & ~sim.combat.in_lava[:, seat]


def _douse(sim, seat: int) -> np.ndarray:
    # the last bucket too: measured in the no water unit round, fire alone burned 12.8 health after the body was out
    # of the lava, so the reserve is for lava and fire both
    return (sim.combat.fire[:, seat] > 0) & _has(sim, seat, I.WATER_BUCKET)


# Refill (with UHC_WATER_RESERVE). Every pour at the feet (leave_lava, douse, clutch) leaves the source there and an
# empty bucket in hand, and nothing picked it back up, so 4 pours used up the water for the round. Out of fire and
# lava, more than 3 blocks from him, with an empty bucket and a water source in a cell the body stands in or right
# under it: look straight down and scoop it.
def _water_here(sim, seat: int) -> np.ndarray:
    out = np.zeros(sim.n, dtype=bool)
    if sim.world is None:
        return out
    from .world import blocks as B

    source = B.fluid(B.WATER)
    half = C.PLAYER_WIDTH / 2.0 - 1e-3
    for arena in range(sim.n):
        x, y, z = sim.pos[arena, seat]
        feet = int(np.floor(y + 1e-6))
        cols = {(int(np.floor(x + sx)), int(np.floor(z + sz))) for sx in (-half, half) for sz in (-half, half)}
        out[arena] = any(sim.world.get(cx, yy, cz, arena) == source for cx, cz in cols for yy in (feet, feet - 1))
    return out


def _refill(sim, seat: int) -> np.ndarray:
    if not WATER_RESERVE:
        return np.zeros(sim.n, dtype=bool)
    ready = (_has(sim, seat, I.EMPTY_BUCKET) & (sim.combat.fire[:, seat] <= 0) & ~sim.combat.in_lava[:, seat]
             & (_gap(sim, seat) > 3.0) & (sim.items.count[:, seat, I.WATER_BUCKET] < 4))
    if not ready.any():
        return ready
    return ready & _water_here(sim, seat)


def _refill_plan(sim, seat: int):
    pitch, settled = _look_down(sim, seat)
    press = (settled & ~_using(sim, seat)).astype(np.int64)
    return np.full(sim.n, I.EMPTY_BUCKET, dtype=np.int64), {A.PITCH: pitch, A.USE: press}


def _leave_lava(sim, seat: int) -> np.ndarray:
    return sim.combat.in_lava[:, seat] & _has(sim, seat, I.WATER_BUCKET)


# ---------------------------------------------------------------------------------------------------------------
# from a live round against s91 2M (4 points: look at him, his pillar then a wall, lava from above,
# water slows a chase). Each is opt in, so every older run and measurement is unchanged with the flag off.
# ---------------------------------------------------------------------------------------------------------------

# Face him (UHC_FACE=1). Live, the fighter spent 43 s 24 blocks away facing 140 to 180 degrees off him, looking at
# its feet. Whenever no script holds the yaw (or the pitch) and he is out of the melee slot's range, those heads
# turn toward his chest. An arena no script owns gets the look only, with the item head left to the network
# (code -1 in `claims`), so this never takes a hand away. While its own bow or crossbow is drawing the pitch stays
# with the network, which aims the arc.
FACE = os.environ.get("UHC_FACE", "0") == "1"
FACE_FROM = 5.0  # the melee slot owns the look inside 4.5 (TAKEOVER_RANGE), with a margin for its read of the gap


def _face_angles(sim, seat: int):
    """Yaw and pitch head choices that turn toward the other player's chest."""
    eye = sim.eyes()[:, seat]
    chest = sim.pos[:, 1 - seat].copy()
    chest[:, 1] += C.PLAYER_HEIGHT / 2.0
    delta = chest - eye
    want_yaw = np.degrees(np.arctan2(-delta[:, 0], delta[:, 2]))
    want_pitch = -np.degrees(np.arctan2(delta[:, 1], np.maximum(np.hypot(delta[:, 0], delta[:, 2]), 1e-6)))
    yaw_error = (want_yaw - sim.yaw[:, seat] + 180.0) % 360.0 - 180.0
    pitch_error = want_pitch - sim.pitch[:, seat]
    return A.turn_indices(yaw_error, pitch_error)


def _face_wanted(sim, seat: int) -> np.ndarray:
    if not FACE:
        return np.zeros(sim.n, dtype=bool)
    return _gap(sim, seat) > FACE_FROM


# Bridge over water (UHC_WATER_BRIDGE=1). Wading costs about two thirds of the speed (measured: 0.19 blocks a
# decision in 1 deep water against 0.55 sprinting on land), and swim_out only holds forward and jump. Player feedback: to
# catch up, place blocks and jump onto them. In water (or standing on a block with water ahead at the layer
# below the feet) with him 3 or more away: face him, look at the floor about 1.3 blocks ahead, and place a block
# into the water cell there whenever the look ray would put it in the water layer, then jump onto it.
WATER_BRIDGE = os.environ.get("UHC_WATER_BRIDGE", "0") == "1"
BRIDGE_FROM = 5.0  # was 3.0: inside the melee slot's 4.5 it held blocks in hand through the fight (water_runner 125 won of 125 without the flag, 114 with it at 3.0)
BRIDGE_AHEAD = 1.3
BRIDGE_PITCH = 72.0
_FACE_DELTA = np.array([[0, -1, 0], [0, 1, 0], [0, 0, -1], [1, 0, 0], [0, 0, 1], [-1, 0, 0]])  # kernel DX6/DY6/DZ6


def _toward(sim, seat: int) -> np.ndarray:
    """Unit horizontal direction to the other player."""
    delta = sim.pos[:, 1 - seat] - sim.pos[:, seat]
    flat = np.maximum(np.hypot(delta[:, 0], delta[:, 2]), 1e-6)
    return np.stack([delta[:, 0] / flat, delta[:, 2] / flat], axis=1)


def _is_water(sim, x, y, z, arena) -> bool:
    from .world import blocks as B

    return sim.world.block(int(x), int(y), int(z), arena=arena) == B.WATER


def _solid(sim, x, y, z, arena) -> bool:
    from .world import blocks as B

    block = sim.world.block(int(np.floor(x)), int(y), int(np.floor(z)), arena=arena)
    return bool(block) and block not in (B.WATER, B.LAVA)


def _in_body(sim, seat: int, arena: int, cx, cy, cz) -> bool:
    """Whether block cell (cx, cy, cz) overlaps this body's box, where no block can go."""
    x, y, z = sim.pos[arena, seat]
    half = C.PLAYER_WIDTH / 2.0
    return (cx < x + half and cx + 1 > x - half and cz < z + half and cz + 1 > z - half
            and cy < y + C.PLAYER_HEIGHT and cy + 1 > y + 1e-6)


def _water_layer(sim, seat: int) -> tuple[np.ndarray, np.ndarray]:
    """Where a bridge block belongs: the water cell at the feet when wading, the one below the feet when on (or
    hopping over) a bridge with water ahead. Returns whether there is water to bridge and the layer's height."""
    out = np.zeros(sim.n, dtype=bool)
    layer = np.floor(sim.pos[:, seat, 1] + 1e-6).astype(np.int64)
    if sim.world is None:
        return out, layer
    step = _toward(sim, seat)
    wading = sim.combat.in_water[:, seat]
    for arena in range(sim.n):
        x, y, z = sim.pos[arena, seat]
        feet = int(np.floor(y + 1e-6))
        if wading[arena]:
            out[arena] = True
            layer[arena] = feet
            continue
        for low in (feet - 1, feet - 2):
            if any(_is_water(sim, np.floor(x + step[arena, 0] * d), low, np.floor(z + step[arena, 1] * d), arena)
                   for d in (0.0, 0.9, 1.9)):
                out[arena] = True
                layer[arena] = low
                break
    return out, layer


def _wade_bridge(sim, seat: int) -> np.ndarray:
    if not WATER_BRIDGE:
        return np.zeros(sim.n, dtype=bool)
    base = _has(sim, seat, I.BLOCK) & (_gap(sim, seat) >= BRIDGE_FROM)
    if not base.any():
        return base
    wet, _layer = _water_layer(sim, seat)
    return base & wet


def _wade_bridge_plan(sim, seat: int):
    """Face him, place into the first open water cell ahead in the layer, walk on only over solid blocks.

    Each block goes in the cell right after the last solid one, so the walkway has no gaps, and the body stops at
    the edge until the next block is in (a hop over a 1 block gap measured 0.25 blocks a decision, no faster than
    wading). Wading, the first block goes in at the feet level ahead and the body jumps onto it.
    """
    _wet, layer = _water_layer(sim, seat)
    step = _toward(sim, seat)
    eye = sim.eyes()[:, seat]
    wading = sim.combat.in_water[:, seat]
    target = np.zeros((sim.n, 3))
    walk = np.ones(sim.n, dtype=bool)
    jump = np.zeros(sim.n, dtype=np.int64)
    for arena in range(sim.n):
        x, y, z = sim.pos[arena, seat]
        feet = int(np.floor(y + 1e-6))
        level = int(layer[arena])
        free = None
        # the first open cell of the layer along the line, the one under the body included when the feet are
        # above the layer (a gap there is what stops the walk), never a cell the body stands in
        for d in np.arange(0.0, 3.0, 0.25):
            cx, cz = np.floor(x + step[arena, 0] * d), np.floor(z + step[arena, 1] * d)
            if _solid(sim, cx, level, cz, arena) or _in_body(sim, seat, arena, cx, level, cz):
                continue
            if (cx + 0.5 - x) * step[arena, 0] + (cz + 0.5 - z) * step[arena, 1] < 0.1:
                continue  # behind the body centre: the look along his direction cannot reach it
            free = (cx, cz)
            break
        if free is None:
            free = (np.floor(x + step[arena, 0] * 2.9), np.floor(z + step[arena, 1] * 2.9))
        target[arena] = (free[0] + 0.5, level + 0.02, free[1] + 0.5)
        if wading[arena]:
            # climb the block in front at the feet level once it is there
            jump[arena] = int(_solid(sim, x + step[arena, 0] * 0.8, feet, z + step[arena, 1] * 0.8, arena))
        else:
            # on the bridge: only step on while the cell ahead under the feet is solid
            walk[arena] = _solid(sim, x + step[arena, 0] * 0.6, level, z + step[arena, 1] * 0.6, arena)
    delta = target - eye
    # yaw always along his direction (so forward closes on him), pitch down to the target cell's floor
    want_yaw = np.degrees(np.arctan2(-step[:, 0], step[:, 1]))
    along = np.maximum(delta[:, 0] * step[:, 0] + delta[:, 2] * step[:, 1], 0.05)
    want_pitch = -np.degrees(np.arctan2(delta[:, 1], along))
    # On the bridge a fixed look: the ray clears the last block and meets the next cell's floor once the body is
    # within about half a block of the end, so the press comes on its own while walking (re-aiming every block
    # measured 0.18 blocks a decision, slower than wading).
    want_pitch = np.where(wading, want_pitch, BRIDGE_PITCH)
    yaw_error = (want_yaw - sim.yaw[:, seat] + 180.0) % 360.0 - 180.0
    pitch_error = want_pitch - sim.pitch[:, seat]
    yaw, pitch = A.turn_indices(yaw_error, pitch_error)
    # Where a press would put the block right now, read off the same ray the world uses.
    press = np.zeros(sim.n, dtype=bool)
    if sim.world is not None:
        from .sim import look_vectors

        # The press fires after this decision's turn, so read the ray along the look the turn will leave, and
        # only once the aim has nearly settled (a press mid turn put a block on top of the last one, a wall).
        new_yaw = sim.yaw[:, seat] + A.SIM_YAW_STEP[yaw]
        new_pitch = np.clip(sim.pitch[:, seat] + A.SIM_PITCH_STEP[pitch], -90.0, 90.0)
        look = look_vectors(new_yaw[:, None], new_pitch[:, None])
        hit, cell, face, _dist = sim.world.ray_block_many(eye[:, None, :].copy(), np.ascontiguousarray(look), 4.5)
        put = cell[:, 0] + _FACE_DELTA[face[:, 0].astype(np.int64)]
        ahead = (put[:, 0] + 0.5 - sim.pos[:, seat, 0]) * step[:, 0] + (put[:, 2] + 0.5 - sim.pos[:, seat, 2]) * step[:, 1]
        settled = (np.abs(yaw_error) < 4.0) & (np.abs(pitch_error) < 4.0)
        for arena in np.flatnonzero(hit[:, 0] & settled):
            if put[arena, 1] != layer[arena] or ahead[arena] < -0.2:
                continue
            if _in_body(sim, seat, arena, put[arena, 0], put[arena, 1], put[arena, 2]):
                continue
            if not _solid(sim, put[arena, 0], put[arena, 1], put[arena, 2], arena):
                press[arena] = True
    press &= ~_using(sim, seat)
    forward = np.where(walk, A.KEY_FORWARD, A.NEUTRAL_FORWARD).astype(np.int64)
    return np.full(sim.n, I.BLOCK, dtype=np.int64), {
        A.YAW: yaw, A.PITCH: pitch, A.USE: press.astype(np.int64), A.FORWARD: forward,
        A.SPRINT: walk.astype(np.int64), A.JUMP: jump}


# Lava from above (UHC_LAVA_DODGE=1). Live, a player poured lava from a pillar so it flowed down onto the fighter,
# which burned from 17 to 4 and died. In the simulator against lava_dropper (s91 2M, 48 traced rounds) the 2 lost
# rounds spent 403 decisions in lava, pillaring up beside the dropper inside its lava column (chase_up builds where
# it stands, which is the column the lava falls down), with no water left for leave_lava. leave_lava pours water
# at the feet, which answers lava on the floor but not a column falling on the head. With lava in the body's own
# column above the feet: if a lava source sits right over the head and a solid block stands next to the cell
# above the head, put a block in that cell (it cuts the flow), otherwise step sideways to the nearest column with
# no lava, 1 or 2 cells away, away from the flow. douse and leave_lava take over once it is out from under.
LAVA_DODGE = os.environ.get("UHC_LAVA_DODGE", "0") == "1"
DODGE_UP = 5
_DIRS8 = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)], dtype=float)
_DIRS8 = _DIRS8 / np.linalg.norm(_DIRS8, axis=1)[:, None]


def _lava_at(sim, arena: int, x, y, z) -> bool:
    from .world import blocks as B

    return sim.world.block(int(np.floor(x)), int(y), int(np.floor(z)), arena=arena) == B.LAVA


def _body_columns(sim, seat: int, arena: int):
    x, _y, z = sim.pos[arena, seat]
    half = C.PLAYER_WIDTH / 2.0 - 1e-3
    return {(int(np.floor(x + sx)), int(np.floor(z + sz))) for sx in (-half, half) for sz in (-half, half)}


def _lava_over(sim, seat: int) -> np.ndarray:
    """Lava in a column the body stands in, from the head up (a column falling on it, or a source over it)."""
    out = np.zeros(sim.n, dtype=bool)
    if sim.world is None:
        return out
    for arena in range(sim.n):
        feet = int(np.floor(sim.pos[arena, seat, 1] + 1e-6))
        for cx, cz in _body_columns(sim, seat, arena):
            if any(_lava_at(sim, arena, cx, y, cz) for y in range(feet + 1, feet + DODGE_UP + 1)):
                out[arena] = True
                break
    return out


def _lava_dodge(sim, seat: int) -> np.ndarray:
    if not LAVA_DODGE:
        return np.zeros(sim.n, dtype=bool)
    # Also lava at the feet with no water left: leave_lava needs a bucket, and without one the body
    # stood in the flow that spread from the column it had just stepped out of (49 decisions in lava of 150).
    over = _lava_over(sim, seat)
    if over.any():
        # Up our own pillar a step sideways is a fall into the pool at the bottom, which the solo measurement of
        # the first version points at (lava_dropper 95 won 17 lost of 125 with it, 102 won 2 lost without). There
        # the dodge only caps, and only where a block can go over the head.
        up = over & _on_placed_block(sim, seat) & sim.on_ground[:, seat]
        for arena in np.flatnonzero(up):
            if not (_has(sim, seat, I.BLOCK)[arena] and _cap_target(sim, seat, int(arena)) is not None):
                over[arena] = False
    return over | (sim.combat.in_lava[:, seat] & ~_has(sim, seat, I.WATER_BUCKET))


def _cap_target(sim, seat: int, arena: int):
    """A lava source 2 to 4 over the feet in the body's column, and a solid block beside the cell over the head:
    return (that cell, the neighbour) so a block can go in over the head, or None."""
    from .world import blocks as B

    x, y, z = sim.pos[arena, seat]
    feet = int(np.floor(y + 1e-6))
    cx, cz = int(np.floor(x)), int(np.floor(z))
    source = B.fluid(B.LAVA)
    if not any(sim.world.get(cx, up, cz, arena) == source for up in range(feet + 2, feet + 5)):
        return None
    cell = (cx, feet + 2, cz)
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        block = sim.world.block(cx + dx, feet + 2, cz + dz, arena=arena)
        if block and block not in (B.WATER, B.LAVA):
            return cell, (cx + dx, feet + 2, cz + dz)
    return None


DODGE_HOLD = 12  # ticks a chosen step keeps its direction (a walk covers about 2 blocks in that time)


def _dodge_state(sim):
    st = getattr(sim, "_lava_dodge_step", None)
    if st is None or st["dir"].shape[0] != sim.n:
        st = {"dir": np.zeros((sim.n, 2, 2)), "left": np.zeros((sim.n, 2), dtype=np.int64),
              "tick": np.full((sim.n, 2), -1, dtype=np.int64)}
        sim._lava_dodge_step = st
    return st


def _blocked(sim, arena: int, x, feet: int, z, dx, dz) -> bool:
    """A solid block at the feet or the head 0.6 or 1 block out along (dx, dz)."""
    from .world import blocks as B

    for dist in (0.6, 1.0):
        px, pz = int(np.floor(x + dx * dist)), int(np.floor(z + dz * dist))
        for yy in (feet, feet + 1):
            block = sim.world.block(px, yy, pz, arena=arena)
            if block and block not in (B.WATER, B.LAVA):
                return True
    return False


def _footprint_lava(sim, arena: int, x, feet: int, z) -> int:
    """Lava cells in the columns a body centred at (x, z) would stand in, from under the feet to DODGE_UP over."""
    half = C.PLAYER_WIDTH / 2.0 - 1e-3
    cols = {(int(np.floor(x + sx)), int(np.floor(z + sz))) for sx in (-half, half) for sz in (-half, half)}
    return sum(_lava_at(sim, arena, cx, yy, cz) for cx, cz in cols for yy in range(feet - 1, feet + DODGE_UP + 1))


def _dodge_direction(sim, seat: int, arena: int, x, feet: int, z, him) -> tuple[float, float]:
    """The step that leaves the lava soonest: footprint 1 and 2 blocks out free of lava, no wall, away from it."""
    # where the lava over the body is, to break ties away from it
    lava_cells = [(cx + 0.5, cz + 0.5) for cx in range(int(np.floor(x)) - 1, int(np.floor(x)) + 2)
                  for cz in range(int(np.floor(z)) - 1, int(np.floor(z)) + 2)
                  if any(_lava_at(sim, arena, cx, yy, cz) for yy in range(feet, feet + DODGE_UP + 1))]
    away = np.zeros(2)
    if lava_cells:
        away = np.array([x, z]) - np.mean(lava_cells, axis=0)
        away = away / max(float(np.hypot(*away)), 1e-6)
    best, best_score = (1.0, 0.0), None
    for dx, dz in _DIRS8:
        score = 10.0 * _footprint_lava(sim, arena, x + dx * 1.0, feet, z + dz * 1.0)
        score += 4.0 * _footprint_lava(sim, arena, x + dx * 2.0, feet, z + dz * 2.0)
        score += 2.0 * _footprint_lava(sim, arena, x + dx * 3.0, feet, z + dz * 3.0)  # the floor flow runs 3 out
        if _blocked(sim, arena, x, feet, z, dx, dz):
            score += 50.0
        score -= 2.0 * float(dx * away[0] + dz * away[1])
        score += 0.1 * float(np.hypot(x + dx * 1.5 - him[0], z + dz * 1.5 - him[1]))
        if best_score is None or score < best_score:
            best, best_score = (float(dx), float(dz)), score
    return best


def _lava_dodge_plan(sim, seat: int):
    n = sim.n
    codes = np.full(n, I.NO_ITEM, dtype=np.int64)
    forward = np.full(n, A.NEUTRAL_FORWARD, dtype=np.int64)
    strafe = np.full(n, A.NEUTRAL_STRAFE, dtype=np.int64)
    zeros = np.zeros(n, dtype=np.int64)
    yaw_head = np.full(n, -1, dtype=np.int64)
    pitch_head = np.full(n, -1, dtype=np.int64)
    use = np.full(n, -1, dtype=np.int64)
    has_block = _has(sim, seat, I.BLOCK)
    other = sim.pos[:, 1 - seat]
    from .sim import look_vectors

    on_pillar = _on_placed_block(sim, seat) & (sim.pos[:, seat, 1] - np.floor(sim.pos[:, 1 - seat, 1] + 1e-6) >= 0.9)
    st = _dodge_state(sim)
    jump = np.zeros(n, dtype=np.int64)
    ticks = np.asarray(sim.ticks).reshape(-1) if np.ndim(sim.ticks) else np.full(n, int(sim.ticks))
    for arena in range(n):
        if sim.world is None:
            break
        x, y, z = sim.pos[arena, seat]
        feet = int(np.floor(y + 1e-6))
        # Cap only up on a pillar, where a step sideways is a fall. On the ground the step is faster and sure (the
        # first version capped first, the cap aim kept it standing in the flow, and lava_dropper fell from 102 to
        # 59 won of 125).
        cap = (_cap_target(sim, seat, arena) if (has_block[arena] and sim.on_ground[arena, seat] and on_pillar[arena])
               else None)
        if cap is not None:
            cell, near = cap
            point = np.array([near[0] + 0.5 - (near[0] - cell[0]) * 0.49, cell[1] + 0.5, near[2] + 0.5 - (near[2] - cell[2]) * 0.49])
            eye = sim.eyes()[arena, seat]
            d = point - eye
            want_yaw = np.degrees(np.arctan2(-d[0], d[2]))
            want_pitch = -np.degrees(np.arctan2(d[1], max(np.hypot(d[0], d[2]), 1e-6)))
            ye = (want_yaw - sim.yaw[arena, seat] + 180.0) % 360.0 - 180.0
            pe = want_pitch - sim.pitch[arena, seat]
            yi, pi = A.turn_indices(np.array([ye]), np.array([pe]))
            yaw_head[arena], pitch_head[arena] = int(yi[0]), int(pi[0])
            codes[arena] = I.BLOCK
            # press on the look the turn leaves, once it meets the neighbour's face toward the cell
            ny = sim.yaw[arena, seat] + A.SIM_YAW_STEP[yi[0]]
            npitch = np.clip(sim.pitch[arena, seat] + A.SIM_PITCH_STEP[pi[0]], -90.0, 90.0)
            look = look_vectors(np.array([[ny]]), np.array([[npitch]]))
            ray_eye = np.zeros((n, 1, 3))
            ray_eye[arena, 0] = eye
            dirs = np.zeros((n, 1, 3))
            dirs[:, 0, 1] = -1.0
            dirs[arena, 0] = look[0, 0]
            hit, hcell, face, _dist = sim.world.ray_block_many(ray_eye, dirs, 4.5)
            put = hcell[arena, 0] + _FACE_DELTA[int(face[arena, 0])]
            use[arena] = int(bool(hit[arena, 0]) and tuple(int(v) for v in put) == cell and abs(ye) < 4 and abs(pe) < 4
                             and not _using(sim, seat)[arena])
            continue
        # Step sideways, keeping 1 direction for DODGE_HOLD decisions. Re-choosing every decision
        # dithered: with him straight overhead every direction scored within a hundredth of the others, so it
        # strafed left and right inside the column until the lava landed (79 decisions in lava with the dodge
        # against 79 without, no water). The choice scores the body's footprint 1 and 2 blocks out for lava,
        # refuses solid cells, and breaks ties away from the lava it is under.
        now = int(ticks[arena])
        # keep the step only while the dodge has run without a break (a new round or a later dodge chooses again)
        keep = 0 <= now - int(st["tick"][arena, seat]) <= 3 and now < int(st["left"][arena, seat])
        st["tick"][arena, seat] = now
        if keep:
            kx, kz = st["dir"][arena, seat]
            if _blocked(sim, arena, x, feet, z, kx, kz):
                keep = False
        if not keep:
            kx, kz = _dodge_direction(sim, seat, arena, x, feet, z, other[arena, [0, 2]])
            st["dir"][arena, seat] = (kx, kz)
            st["left"][arena, seat] = now + DODGE_HOLD  # the tick the step ends
        yaw = np.radians(sim.yaw[arena, seat])
        f = kx * -np.sin(yaw) + kz * np.cos(yaw)
        s = kx * -np.cos(yaw) + kz * -np.sin(yaw)
        forward[arena] = A.KEY_FORWARD if f > 0.38 else (A.KEY_BACK if f < -0.38 else A.NEUTRAL_FORWARD)
        strafe[arena] = A.KEY_RIGHT if s > 0.38 else (A.KEY_LEFT if s < -0.38 else A.NEUTRAL_STRAFE)
        # hold the facing still while stepping, so the keys (worked out from this yaw) go where they were meant to
        yaw_head[arena] = A.NEUTRAL_YAW
        jump[arena] = int(sim.combat.in_lava[arena, seat])  # wading lava, a jump gets the feet out of the flow
    heads = {A.FORWARD: forward, A.STRAFE: strafe, A.SPRINT: zeros, A.JUMP: jump, A.YAW: yaw_head,
             A.PITCH: pitch_head, A.USE: use}
    return codes, heads


# Wall cover (UHC_WALL=<width>, 0 is off). Player feedback: the bot never builds to block arrows or to heal, and "a
# wall can be more than a thin 2 blocks and can be 2 by 2". The old cover script pillared and never made a wall
# (UHC_NO_COVER). Low, an apple and enough blocks left, their bow or crossbow out and them WALL_FROM or more away:
# stand still and build a wall WIDTH wide and 2 high in the row of cells in front of the body toward them, then the
# eat script eats behind it, since a finished wall counts as shelter. The row runs across the axis nearer the line
# to them, the side column toward their side first (and for width 3 the other side next), the middle last, bottom
# row before top row, so no placed block stands in the ray to the next one. Each block is aimed at the middle of the
# top face it goes on (the floor or the block below it) and the press waits until the ray along the settled look
# would put it in that cell, read off the world's own ray like the water bridge.
WALL_WIDTH = int(os.environ.get("UHC_WALL", "0") or 0)
WALL_HIGH = 2
# v2 settings from the block research (4 sources): a 1 wide, 2 high column
# right in front of the face, started only from 8 or more blocks (a sprinting player covers about 5.6 a second and
# the column plus a bite take about 2 s), and never against someone 2 or more blocks above us, whose eye line is
# over the column. UHC_WALL_FROM sets the distance (5 when unset, the v1 value) and UHC_WALL_MAX_ABOVE the height.
WALL_FROM = float(os.environ.get("UHC_WALL_FROM", "5.0") or 5.0)
WALL_MAX_ABOVE = float(os.environ.get("UHC_WALL_MAX_ABOVE", "99") or 99)


def _wall_cells(sim, seat: int, arena: int) -> list[tuple[int, int, int]]:
    """The wall's cells for one arena, in build order."""
    x, y, z = sim.pos[arena, seat]
    feet = int(np.floor(y + 1e-6))
    dx = sim.pos[arena, 1 - seat, 0] - x
    dz = sim.pos[arena, 1 - seat, 2] - z
    if abs(dx) >= abs(dz):
        ax, az, sx, sz = (1 if dx >= 0 else -1), 0, 0, (1 if dz >= 0 else -1)
    else:
        ax, az, sx, sz = 0, (1 if dz >= 0 else -1), (1 if dx >= 0 else -1), 0
    cx, cz = int(np.floor(x)) + ax, int(np.floor(z)) + az
    width = max(1, min(WALL_WIDTH, 3))
    for _ in range(2):
        cols = [(cx + sx, cz + sz), (cx - sx, cz - sz), (cx, cz)] if width >= 3 else (
            [(cx + sx, cz + sz), (cx, cz)] if width == 2 else [(cx, cz)])
        if not any(_in_body(sim, seat, arena, px, feet + up, pz) for px, pz in cols for up in range(WALL_HIGH)):
            break
        cx, cz = cx + ax, cz + az  # the body pokes into the front row, build one row further out
    return [(px, feet + up, pz) for up in range(WALL_HIGH) for px, pz in cols]


def _wall_next(sim, seat: int) -> list:
    """The first cell of each arena's wall that is still open, or None when the wall is up."""
    out = [None] * sim.n
    if sim.world is None:
        return out
    for arena in range(sim.n):
        for cell in _wall_cells(sim, seat, arena):
            if not _solid(sim, cell[0], cell[1], cell[2], arena):
                out[arena] = cell
                break
    return out


def _wall_up(sim, seat: int) -> np.ndarray:
    if WALL_WIDTH <= 0 or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    return np.array([cell is None for cell in _wall_next(sim, seat)], dtype=bool)


def _needs_wall(sim, seat: int) -> np.ndarray:
    if WALL_WIDTH <= 0 or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    base = (
        (sim.hp[:, seat] <= LOW_HEALTH)
        & _has(sim, seat, I.GOLDEN_APPLE)
        & (sim.items.count[:, seat, I.BLOCK] >= WALL_WIDTH * WALL_HIGH)
        & _aiming_at_me(sim, seat)
        & (_gap(sim, seat) >= WALL_FROM)
        & sim.on_ground[:, seat]
        & (sim.pos[:, 1 - seat, 1] - sim.pos[:, seat, 1] < WALL_MAX_ABOVE)
    )
    if not base.any():
        return base
    return base & ~_wall_up(sim, seat)


def _wall_plan(sim, seat: int):
    """Stand still, aim at the next open cell's support face, press once the ray would fill that cell."""
    from .sim import look_vectors

    eye = sim.eyes()[:, seat]
    nxt = _wall_next(sim, seat)
    target = eye.copy()
    for arena, cell in enumerate(nxt):
        if cell is not None:
            target[arena] = (cell[0] + 0.5, cell[1] + 0.001, cell[2] + 0.5)
    delta = target - eye
    want_yaw = np.degrees(np.arctan2(-delta[:, 0], delta[:, 2]))
    want_pitch = -np.degrees(np.arctan2(delta[:, 1], np.maximum(np.hypot(delta[:, 0], delta[:, 2]), 1e-6)))
    yaw_error = (want_yaw - sim.yaw[:, seat] + 180.0) % 360.0 - 180.0
    pitch_error = want_pitch - sim.pitch[:, seat]
    yaw, pitch = A.turn_indices(yaw_error, pitch_error)
    press = np.zeros(sim.n, dtype=bool)
    if sim.world is not None:
        new_yaw = sim.yaw[:, seat] + A.SIM_YAW_STEP[yaw]
        new_pitch = np.clip(sim.pitch[:, seat] + A.SIM_PITCH_STEP[pitch], -90.0, 90.0)
        look = look_vectors(new_yaw[:, None], new_pitch[:, None])
        hit, cell, face, _dist = sim.world.ray_block_many(eye[:, None, :].copy(), np.ascontiguousarray(look), 4.5)
        put = cell[:, 0] + _FACE_DELTA[face[:, 0].astype(np.int64)]
        settled = (np.abs(yaw_error) < 4.0) & (np.abs(pitch_error) < 4.0)
        for arena in np.flatnonzero(hit[:, 0] & settled):
            want = nxt[arena]
            if want is not None and tuple(int(v) for v in put[arena]) == want:
                press[arena] = True
    press &= ~_using(sim, seat)
    zeros = np.zeros(sim.n, dtype=np.int64)
    # Aim lock off: with the bow still the weapon, a lock the network left on snaps the look back to them every tick
    # (sim._turn), which is how the first version aimed for 3471 decisions and placed nothing.
    return np.full(sim.n, I.BLOCK, dtype=np.int64), {
        A.YAW: yaw, A.PITCH: pitch, A.USE: press.astype(np.int64), A.FORWARD: zeros + A.NEUTRAL_FORWARD,
        A.STRAFE: zeros + A.NEUTRAL_STRAFE, A.SPRINT: zeros, A.JUMP: zeros, A.LOCK_AIM: zeros}


# Tower first (UHC_TOWER_FIRST=1, with UHC_ANTI_TOWER and UHC_SMART_AXE). drop_vs_axer comes before chase_up in
# SCRIPTS and only reads the flat gap, so with the lava dropper up its pillar 3 to 4 blocks over the fighter and
# within 4.5 flat, it owned the arena (221 decisions a timed out round, traced) and the climb never started. With
# this on it only fires when they are not standing on a tower above us.
TOWER_FIRST = os.environ.get("UHC_TOWER_FIRST", "0") == "1"


# Dominance fixes. Each is opt in and measured alone against the Dominance clone
# (uhc_opponents `dominance`, with UHC_ACT_DELAY=3,5 UHC_LIVE_KIT=1) and against the usual panel.
#   FIX_WEB_OUT=1      (b) caught in a cobweb: look at the web and cut it with the sword (a sword cuts a web in 0.4 s,
#                      uhc-techniques.md, Cobwebs), unless the other player is in reach and our swing is ready.
#   FIX_EAT_SAFE=<gap> (a) eat only when the other player is at least this far, or held by a web or water (the research
#                      heal window: beyond about 8 blocks or held by a web, water or a wall). 0 is off.
#   FIX_EAT_WEB=1      (a) low with an apple and the other player close and free: web their feet first, then eat.
#   FIX_PUNISH_EAT=1   (c) the other player eating 5 to 24 blocks away: bow out and shoot once the draw reaches
#                      FIX_PUNISH_DRAW ticks. Dominance drops its apple when it takes damage (`CombatPolicy.interrupt`,
#                      damage in the last 12 ticks), so one arrow costs it the bite.
#   FIX_BLOCK_STOP=1   (d) the other player sprinting straight at us 2.8 to 5.5 blocks away: a block in the cell in
#                      front of their feet on their path, so the rush stops on it (block stop, research-uhc-blocks.md 1.12).
FIX_WEB_OUT = os.environ.get("FIX_WEB_OUT", "0") == "1"
FIX_WEB_FAR = float(os.environ.get("FIX_WEB_FAR", "0") or 0)
FIX_EAT_SAFE = float(os.environ.get("FIX_EAT_SAFE", "0") or 0)
FIX_EAT_WEB = os.environ.get("FIX_EAT_WEB", "0") == "1"
FIX_PUNISH_EAT = os.environ.get("FIX_PUNISH_EAT", "0") == "1"
FIX_PUNISH_DRAW = int(os.environ.get("FIX_PUNISH_DRAW", "12") or 12)
FIX_BLOCK_STOP = os.environ.get("FIX_BLOCK_STOP", "0") == "1"
FIX_PLACE_REACH = 4.5


def _held_down(sim, seat: int) -> np.ndarray:
    """The other player held by a web or water, the two holds the heal window research names (a wall is the third)."""
    other = 1 - seat
    return sim.combat.in_web[:, other] | sim.combat.in_water[:, other]


def _touching_web(sim, seat: int, arena: int):
    """A cobweb cell our body overlaps, feet level first, or None."""
    from .world import blocks as B

    x, y, z = sim.pos[arena, seat]
    half = C.PLAYER_WIDTH / 2.0 - 1e-3
    feet = int(np.floor(y + 1e-6))
    cols = sorted({(int(np.floor(x + sx)), int(np.floor(z + sz))) for sx in (-half, half) for sz in (-half, half)})
    for cy in (feet, feet + 1):
        for cx, cz in cols:
            if sim.world.block(cx, cy, cz, arena=arena) == B.COBWEB:
                return cx, cy, cz
    return None


def _web_out(sim, seat: int) -> np.ndarray:
    if not FIX_WEB_OUT or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    caught = sim.combat.in_web[:, seat]
    if not caught.any():
        return caught
    # Let the swing go first when they are in reach and it is charged. FIX_WEB_FAR (default 0): only cut the web when
    # they are at least that far ("hit them away first, then wash the web out", uhc-techniques.md, Water).
    other = 1 - seat
    gap = np.linalg.norm(sim.pos[:, other] - sim.pos[:, seat], axis=1)
    ready = sim.attack_multiplier()[:, seat] >= C.FULL_CHARGE_THRESHOLD
    swing_first = (gap <= C.ATTACK_REACH) & ready
    out = caught & ~swing_first & (gap >= FIX_WEB_FAR)
    for arena in np.flatnonzero(out):
        if _touching_web(sim, seat, int(arena)) is None:
            out[arena] = False
    return out


def _web_out_plan(sim, seat: int):
    """Look at the web the body is in and hold attack with the sword, which digs it (the simulator digs a block the
    swing ray meets when it does not meet the other body)."""
    eye = sim.eyes()[:, seat]
    target = eye.copy()
    target[:, 1] -= 1.0
    for arena in range(sim.n):
        if sim.combat.in_web[arena, seat]:
            cell = _touching_web(sim, seat, arena)
            if cell is not None:
                target[arena] = (cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5)
    delta = target - eye
    want_yaw = np.degrees(np.arctan2(-delta[:, 0], delta[:, 2]))
    want_pitch = -np.degrees(np.arctan2(delta[:, 1], np.maximum(np.hypot(delta[:, 0], delta[:, 2]), 1e-6)))
    yaw_error = (want_yaw - sim.yaw[:, seat] + 180.0) % 360.0 - 180.0
    pitch_error = want_pitch - sim.pitch[:, seat]
    yaw, pitch = A.turn_indices(yaw_error, pitch_error)
    ones = np.ones(sim.n, dtype=np.int64)
    sword = np.full(sim.n, int(A.WEAPON_ACTION[C.SWORD]), dtype=np.int64)
    holding = (sim.weapon[:, seat] == C.SWORD)
    weapon = np.where(holding, A.WEAPON_KEEP, sword).astype(np.int64)
    return np.full(sim.n, I.NO_ITEM, dtype=np.int64), {
        A.YAW: yaw, A.PITCH: pitch, A.ATTACK: ones * A.ATTACK_CLICK, A.USE: ones * 0, A.WEAPON: weapon,
        A.SPRINT: ones * 0, A.LOCK_AIM: ones * 0}


def _place_plan(sim, seat: int, cells: list, code: int):
    """Stand still, aim at the top face of the block under each wanted cell, press once the ray would fill that cell.

    `cells` holds one (x, y, z) or None per arena. The press is an edge, as every placing script's.
    """
    from .sim import look_vectors

    eye = sim.eyes()[:, seat]
    target = eye.copy()
    target[:, 1] -= 1.0
    for arena, cell in enumerate(cells):
        if cell is not None:
            target[arena] = (cell[0] + 0.5, cell[1] - 0.001, cell[2] + 0.5)
    delta = target - eye
    want_yaw = np.degrees(np.arctan2(-delta[:, 0], delta[:, 2]))
    want_pitch = -np.degrees(np.arctan2(delta[:, 1], np.maximum(np.hypot(delta[:, 0], delta[:, 2]), 1e-6)))
    yaw_error = (want_yaw - sim.yaw[:, seat] + 180.0) % 360.0 - 180.0
    pitch_error = want_pitch - sim.pitch[:, seat]
    yaw, pitch = A.turn_indices(yaw_error, pitch_error)
    press = np.zeros(sim.n, dtype=bool)
    if sim.world is not None:
        new_yaw = sim.yaw[:, seat] + A.SIM_YAW_STEP[yaw]
        new_pitch = np.clip(sim.pitch[:, seat] + A.SIM_PITCH_STEP[pitch], -90.0, 90.0)
        look = look_vectors(new_yaw[:, None], new_pitch[:, None])
        hit, cell, face, _dist = sim.world.ray_block_many(eye[:, None, :].copy(), np.ascontiguousarray(look), FIX_PLACE_REACH)
        put = cell[:, 0] + _FACE_DELTA[face[:, 0].astype(np.int64)]
        for arena in np.flatnonzero(hit[:, 0]):
            want = cells[arena]
            if want is not None and tuple(int(v) for v in put[arena]) == tuple(want):
                press[arena] = True
    press &= ~_using(sim, seat)
    zeros = np.zeros(sim.n, dtype=np.int64)
    return np.full(sim.n, code, dtype=np.int64), {
        A.YAW: yaw, A.PITCH: pitch, A.USE: press.astype(np.int64), A.FORWARD: zeros + A.NEUTRAL_FORWARD,
        A.STRAFE: zeros + A.NEUTRAL_STRAFE, A.SPRINT: zeros, A.JUMP: zeros, A.LOCK_AIM: zeros}


def _free_cell(sim, arena: int, cell, solid_below: bool = True) -> bool:
    """An air cell with a solid block under it, inside place reach of the placer's eye is checked by the caller."""
    from .world import blocks as B

    x, y, z = cell
    if sim.world.block(x, y, z, arena=arena) != B.AIR:
        return False
    if solid_below and not _solid(sim, x + 0.5, y - 1, z + 0.5, arena):
        return False
    return True


def _feet_cells(sim, seat: int, want: np.ndarray) -> list:
    """Each wanted arena's other player feet cell, when a web can go there (air, solid under it, in place reach)."""
    out = [None] * sim.n
    other = 1 - seat
    eye = sim.eyes()[:, seat]
    for arena in np.flatnonzero(want):
        x, y, z = sim.pos[arena, other]
        cell = (int(np.floor(x)), int(np.floor(y + 1e-6)), int(np.floor(z)))
        top = np.array([cell[0] + 0.5, cell[1], cell[2] + 0.5])
        if np.linalg.norm(top - eye[arena]) > FIX_PLACE_REACH - 0.1:
            continue
        if _free_cell(sim, int(arena), cell):
            out[arena] = cell
    return out


def _eat_web(sim, seat: int) -> np.ndarray:
    if not FIX_EAT_WEB or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    gap = _gap(sim, seat)
    want = (
        (sim.hp[:, seat] <= LOW_HEALTH) & _has(sim, seat, I.GOLDEN_APPLE) & _has(sim, seat, I.COBWEB)
        & ~_held_down(sim, seat) & (gap <= 4.4) & (gap >= 1.2) & ~sim.combat.in_web[:, seat]
    )
    if not want.any():
        return want
    cells = _feet_cells(sim, seat, want)
    return want & np.array([c is not None for c in cells], dtype=bool)


def _eat_web_plan(sim, seat: int):
    gap = _gap(sim, seat)
    want = (gap <= 4.4) & (gap >= 1.2)
    return _place_plan(sim, seat, _feet_cells(sim, seat, want), I.COBWEB)


def _they_eat(sim, seat: int) -> np.ndarray:
    other = 1 - seat
    return (sim.items.input[:, other] == I.GOLDEN_APPLE) & (sim.items.use_ticks[:, other] > 0)


def _punish_eat(sim, seat: int) -> np.ndarray:
    if not FIX_PUNISH_EAT:
        return np.zeros(sim.n, dtype=bool)
    gap = _gap(sim, seat)
    return _they_eat(sim, seat) & (gap >= 5.0) & (gap <= 24.0) & _can_shoot(sim, seat)


def _punish_eat_plan(sim, seat: int):
    """`_shoot_up_plan` with an early release: any arrow that lands makes the eater drop the apple."""
    item, heads = _shoot_up_plan(sim, seat)
    heads = dict(heads)
    holding = sim.weapon[:, seat] == C.BOW
    release = holding & (sim.draw_ticks[:, seat] >= FIX_PUNISH_DRAW)
    heads[A.USE] = (holding & ~release).astype(np.int64)
    zeros = np.zeros(sim.n, dtype=np.int64)
    heads[A.SPRINT] = zeros
    heads[A.LOCK_AIM] = zeros
    return item, heads


def _rush_cells(sim, seat: int, want: np.ndarray) -> list:
    """The cell in front of the other player's feet on their way to us (the dominant axis), when a block can go there."""
    out = [None] * sim.n
    other = 1 - seat
    eye = sim.eyes()[:, seat]
    for arena in np.flatnonzero(want):
        x, y, z = sim.pos[arena, other]
        dx, dz = sim.pos[arena, seat, 0] - x, sim.pos[arena, seat, 2] - z
        step = (1 if dx >= 0 else -1, 0) if abs(dx) >= abs(dz) else (0, 1 if dz >= 0 else -1)
        cell = (int(np.floor(x)) + step[0], int(np.floor(y + 1e-6)), int(np.floor(z)) + step[1])
        top = np.array([cell[0] + 0.5, cell[1], cell[2] + 0.5])
        if np.linalg.norm(top - eye[arena]) > FIX_PLACE_REACH - 0.1:
            continue
        if any(_in_body(sim, s, int(arena), cell[0], cell[1], cell[2]) for s in (0, 1)):
            continue
        if _free_cell(sim, int(arena), cell):
            out[arena] = cell
    return out


def _block_stop(sim, seat: int) -> np.ndarray:
    if not FIX_BLOCK_STOP or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    other = 1 - seat
    gap = _gap(sim, seat)
    to_us = sim.pos[:, seat] - sim.pos[:, other]
    flat = np.maximum(np.hypot(to_us[:, 0], to_us[:, 2]), 1e-6)
    closing = (sim.vel[:, other, 0] * to_us[:, 0] + sim.vel[:, other, 2] * to_us[:, 2]) / flat
    want = (
        (gap >= 2.8) & (gap <= 5.5) & (closing >= 0.15) & sim.sprinting[:, other] & _has(sim, seat, I.BLOCK)
        & sim.on_ground[:, seat] & ~sim.combat.in_web[:, seat]
    )
    if not want.any():
        return want
    cells = _rush_cells(sim, seat, want)
    return want & np.array([c is not None for c in cells], dtype=bool)


def _block_stop_plan(sim, seat: int):
    gap = _gap(sim, seat)
    return _place_plan(sim, seat, _rush_cells(sim, seat, (gap >= 2.8) & (gap <= 5.5)), I.BLOCK)


def _util(name: str):
    """A function of uhc_utility.py (lava, webs, web escape, heal punish), imported on use."""
    def call(sim, seat):
        from . import uhc_utility as U

        return getattr(U, name)(sim, seat)

    return call


# Priority order, first match wins. Dying in lava or to a fall beats being low, and getting
# behind cover comes before the bite the cover is for.
SCRIPTS: tuple[Script, ...] = (
    Script("leave_lava", _leave_lava, _pour_plan, "pour water to climb out of lava"),
    Script("clutch", _clutch, _clutch_plan, "water under a fall that would hurt"),
    Script("douse", _douse, _pour_plan, "put out fire"),
    # After the pours: in lava with water, leave_lava's pour at the feet turns a column falling on the head
    # into cobblestone and was measured better than stepping out (15 decisions in lava against 66). First in the
    # list, the dodge kept the bucket from being used and lava_dropper fell from 102 to 59 won of 125.
    Script("lava_dodge", _lava_dodge, _lava_dodge_plan, "lava over the head: block over it up a pillar, else step out (off unless UHC_LAVA_DODGE)"),
    Script("refill", _refill, _refill_plan, "scoop our own water back into the empty bucket (off unless UHC_WATER_RESERVE)"),
    Script("web_escape", _util("web_escape"), _util("web_escape_plan"), "in a web: water on top of it, else the sword (off unless UHC_WEB_ESCAPE)"),
    Script("web_out", _web_out, _web_out_plan, "cut the cobweb we are caught in with the sword (off unless FIX_WEB_OUT)"),
    # Cover goes before eat on purpose, because `which` is first match wins and the point of the move is
    # to be behind something before spending 32 ticks on a bite. `_eat_now` fires whenever it is low and
    # either sheltered or far, so with the order the other way round it would eat in the open every time
    # and this script would never run at all.
    Script("wall", _needs_wall, _wall_plan, "build a 2 high wall toward their bow before eating (off unless UHC_WALL)"),
    Script("cover", _needs_cover, _block_plan, "pillar up for cover before eating"),
    Script("tower", _needs_tower, _block_plan, "pillar up out of reach before eating (off unless UHC_TOWER_UP)"),
    Script("god_bridge", lambda sim, seat: __import__(__package__ + ".uhc_bridging", fromlist=["when"]).when(sim, seat), lambda sim, seat: __import__(__package__ + ".uhc_bridging", fromlist=["plan"]).plan(sim, seat), "god bridge toward them over a real gap or up to higher ground, ahead of eat so a bite under arrows does not hand the walk back to the network on a 1 wide bridge, one timed press a block (off unless UHC_GOD_BRIDGE, uhc_bridging.py)"),
    Script("eat_web", _eat_web, _eat_web_plan, "low and they are close and free: web their feet before the bite (off unless FIX_EAT_WEB)"),
    Script("punish_heal", _util("punish_heal"), _util("punish_heal_plan"), "they eat 3.5 to 16 away: run at them, the bow past 12 (off unless UHC_PUNISH_HEAL)"),
    Script("eat", _eat_now, _eat_plan, "eat a golden apple once it is safe to"),
    Script("punish_eat", _punish_eat, _punish_eat_plan, "they eat 5 to 24 blocks away: an arrow costs them the bite (off unless FIX_PUNISH_EAT)"),
    Script("lava_on", _util("lava_on"), _util("lava_on_plan"), "lava under their feet at 3 to 4.4 blocks (off unless UHC_LAVA_OFF)"),
    Script("lava_wait", _util("lava_wait"), _util("lava_wait_plan"), "they stand in lava or burn close by: do not walk in after them (off unless UHC_LAVA_WAIT)"),
    Script("web_on", _util("web_on"), _util("web_on_plan"), "a cobweb on their feet at 2.75 to 4.3 blocks (off unless UHC_WEB_OFF)"),
    Script("lava_back", _util("lava_back"), _util("lava_back_plan"), "scoop our own lava back once they left it (with UHC_LAVA_OFF)"),
    Script("water_back", _util("water_back"), _util("water_back_plan"), "scoop the web escape water back (with UHC_WEB_ESCAPE)"),
    Script("block_stop", _block_stop, _block_stop_plan, "they sprint straight in from 2.8 to 5.5: a block in front of their feet (off unless FIX_BLOCK_STOP)"),
    Script("sword_open", _sword_open, _sword_open_plan, "the sword against a player who never shields (off unless UHC_SWORD_OPEN)"),
    Script("drop_vs_axer", _drop_vs_axer, _drop_vs_axer_plan, "no shield against a reactive axer's axe (off unless UHC_SMART_AXE)"),
    Script("chase_up", _chase_up, _chase_up_plan, "pillar up after a player on a tower (off unless UHC_ANTI_TOWER)"),
    Script("approach_tower", _approach_tower, _approach_tower_plan, "walk up to a tower to build beside it (off unless UHC_ANTI_TOWER)"),
    Script("come_down", _come_down, _close_in_plan, "step off our pillar toward them once they are below (off unless UHC_ANTI_TOWER)"),
    Script("shoot_up", _shoot_up, _shoot_up_plan, "shoot a player on a tower down (off unless UHC_ANTI_TOWER)"),
    Script("bow_close", _bow_close, _bow_close_plan, "no bow inside 4.5 blocks, back to the axe (off unless UHC_NO_BOW_CLOSE)"),
    Script("block_arrows", _block_arrows, _block_arrows_plan, "shield up walking in while they draw (off unless UHC_BLOCK_ARROWS)"),
    Script("shoot_back", _shoot_back, _shoot_up_plan, "shoot an archer that keeps its distance (off unless UHC_SHOOT_BACK)"),
    Script("wade_bridge", _wade_bridge, _wade_bridge_plan, "place blocks into the water ahead and walk over them (off unless UHC_WATER_BRIDGE)"),
    Script("swim_out", _swim_out, _swim_out_plan, "get out of water toward them (off unless UHC_UNSTICK)"),
    Script("unstick", _unstick, _unstick_plan, "sidestep round whatever blocks the way (off unless UHC_UNSTICK)"),
    Script("close_in", _close_in, _close_in_plan, "run at them from mid range (off unless UHC_CLOSE_IN)"),
)

# Nothing is retired now. `cover` was out of the list because `_block_plan` placed no blocks at all,
# pressing into the cell the body was standing in, and the press was billed every time: 0 blocks across
# 120 presses, claiming the arena on 236 of 240 decisions, costing up to 6.0 reward a round, which is
# more than winning the round pays. The plan now jumps and places while airborne, which is what the
# block pillar drill's reference expert has always done, so the press lands somewhere a block can go.
#
# This matters more than one script. Blocks are the only thing the UHC fighter has that the opponents
# it is measured against cannot use at all, and until now it has never placed one in a fight.
RETIRED: tuple[Script, ...] = ()


def which(sim, seat: int, scripts: tuple[Script, ...] = SCRIPTS) -> dict[str, np.ndarray]:
    """Return the arenas each script owns. First match wins."""
    held = np.zeros(sim.n, dtype=bool)
    out: dict[str, np.ndarray] = {}
    for script in scripts:
        here = ~held & script.when(sim, seat)
        out[script.name] = here
        held |= here
    return out


def claims(sim, seat: int, scripts: tuple[Script, ...] = SCRIPTS):
    """Return the owned arenas, the item code per arena, and the head choices per arena."""
    owned = which(sim, seat, scripts)
    held = np.zeros(sim.n, dtype=bool)
    codes = np.full(sim.n, I.NO_ITEM, dtype=np.int64)
    heads: dict[int, np.ndarray] = {}
    for script in scripts:
        here = owned[script.name]
        if not here.any():
            continue
        item, planned = script.plan(sim, seat)
        codes[here] = item[here]
        for head, choice in planned.items():
            if head not in heads:
                heads[head] = np.full(sim.n, -1, dtype=np.int64)
            heads[head][here] = np.asarray(choice)[here]
        held |= here
    if FACE:
        # Face him: the look heads no script holds turn toward his chest once he is out of melee range.
        wanted = _face_wanted(sim, seat)
        if wanted.any():
            yaw, pitch = _face_angles(sim, seat)
            drawing = (sim.draw_ticks[:, seat] > 0) | (sim.load_ticks[:, seat] > 0)
            for head, choice, ok in ((A.YAW, yaw, wanted), (A.PITCH, pitch, wanted & ~drawing)):
                if head not in heads:
                    heads[head] = np.full(sim.n, -1, dtype=np.int64)
                free = ok & (heads[head] < 0)
                heads[head][free] = np.asarray(choice)[free]
            new = wanted & ~held
            codes[new] = -1  # the look only, the item head stays with the network
            held |= new
    return held, codes, heads


class UhcScriptedInterface(UhcInterface):
    """The UHC interface with a few heads handed to the scripts in their own situation.

    The masks are narrowed rather than the action replaced, which is how `experts.py` does a
    takeover: each head a script holds keeps exactly 1 legal choice, so the network samples that
    choice with probability one and it adds nothing to the log probability or the entropy.
    Everything no script holds is left alone.
    """

    def __init__(self, scripts: tuple[Script, ...] = SCRIPTS):
        super().__init__()
        self.scripts = scripts

    def masks(self, sim, seat: int, allowed_weapons=None, rows=None) -> np.ndarray:
        mask = super().masks(sim, seat, allowed_weapons, rows)
        if not self.scripts:
            return mask
        held, codes, heads = claims(sim, seat, self.scripts)
        if not held.any():
            return mask
        picked = np.arange(sim.n) if rows is None else np.asarray(rows)
        item_start = int(np.sum(UHC_INTERFACE.nvec[:-1]))
        item_width = int(UHC_INTERFACE.nvec[-1])
        for row, arena in enumerate(picked):
            if not held[arena]:
                continue
            code = int(codes[arena])
            # Only take the head where the press is legal, so a script can never make the
            # environment count an illegal item against the fighter. Code -1 (face) leaves the item head alone.
            if code >= 0:
                if not mask[row, item_start + code]:
                    continue
                mask[row, item_start : item_start + item_width] = False
                mask[row, item_start + code] = True
            for head, choices in heads.items():
                choice = int(choices[arena])
                if choice < 0:
                    continue
                start = A.HEAD_OFFSETS[head]
                width = int(A.NVEC[head])
                if not mask[row, start + choice]:
                    continue
                mask[row, start : start + width] = False
                mask[row, start + choice] = True
        return mask


def report(sim, seat: int = 0) -> dict:
    """Return how many arenas each script owns right now, for a one line check."""
    return {name: int(flags.sum()) for name, flags in which(sim, seat).items()}
