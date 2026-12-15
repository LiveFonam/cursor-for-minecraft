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
from .uhc_obs import UHC_INTERFACE, UhcInterface

# When a golden apple is worth the 32 ticks it costs.
LOW_HEALTH = 12.0
# Closer than this and eating hands over free hits, so the routine breaks off first.
EAT_SAFE_RANGE = float(os.environ.get("UHC_EAT_RANGE", "8.0") or 8.0)
# With UHC_SCRIPTS_WIN=1 (uhc_experts.py) the bite really happens, and against the synth copy on flat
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


def _look_down(sim, seat: int) -> tuple[np.ndarray, np.ndarray]:
    """The pitch head choice that turns toward straight down, and whether it is there yet."""
    error = POUR_PITCH - sim.pitch[:, seat]
    _yaw_index, pitch_index = A.turn_indices(np.zeros(sim.n), error)
    return pitch_index, np.abs(error) < SETTLED_DEGREES


def _cover_height(sim, seat: int) -> np.ndarray:
    """How many solid blocks stand in the cell between this player and the other one.

    Counted from the world rather than from a memory of what was placed, so cover someone else
    built, or terrain, counts the same as cover this player made.
    """
    if sim.world is None:
        return np.zeros(sim.n, dtype=np.int64)
    delta = sim.pos[:, 1 - seat] - sim.pos[:, seat]
    flat = np.hypot(delta[:, 0], delta[:, 2])
    step = np.where(flat[:, None] > 1e-6, delta[:, [0, 2]] / np.maximum(flat, 1e-6)[:, None], 0.0)
    cell_x = np.floor(sim.pos[:, seat, 0] + step[:, 0]).astype(int)
    cell_z = np.floor(sim.pos[:, seat, 2] + step[:, 1]).astype(int)
    foot = np.floor(sim.pos[:, seat, 1]).astype(int)
    out = np.zeros(sim.n, dtype=np.int64)
    for arena in range(sim.n):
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
    jump = (settled & grounded).astype(np.int64)
    press = (settled & ~grounded & (above >= 0.0) & slow & ~_using(sim, seat)).astype(np.int64)
    return np.full(sim.n, I.BLOCK, dtype=np.int64), {A.PITCH: pitch, A.JUMP: jump, A.USE: press}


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
    return (
        (sim.hp[:, seat] <= LOW_HEALTH)
        & _has(sim, seat, I.GOLDEN_APPLE)
        & _has(sim, seat, I.BLOCK)
        & (_gap(sim, seat) >= EAT_SAFE_RANGE)
        & _aiming_at_me(sim, seat)
        & (_cover_height(sim, seat) < COVER_BLOCKS)
    )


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
    sheltered = _cover_height(sim, seat) >= COVER_BLOCKS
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


# Anti tower (opt in, UHC_ANTI_TOWER=1). A tester pillared up in their first live round and the fighter did
# nothing for 2 minutes: no shot, no blocks. Once the other player's feet are TOWER_ABOVE or more above ours
# (higher than any jump), it either pillars up after them when close and holding blocks, or draws the bow and
# shoots them down. Both hand back as soon as they are level again.
ANTI_TOWER = os.environ.get("UHC_ANTI_TOWER", "0") == "1"
TOWER_ABOVE = 1.3  # a jump lifts the feet 1.25, so this is a ledge or a tower, never a jump
CHASE_GAP = 2.5  # build right beside the tower, inside reach once level
APPROACH_GAP = 8.0  # walk up to the tower from this far, then build
AIM_SETTLED = 3.0


TOWER_KEEP = 0.5  # once chasing, keep climbing until the feet are within this of theirs


def _on_placed_block(sim, who: int) -> np.ndarray:
    """Whether body `who` stands on a block players place (cobblestone or planks), read from the world."""
    if sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    from .world import blocks as B

    placed = {B.BLOCK_ID["cobblestone"], B.BLOCK_ID["oak_planks"]}
    out = np.zeros(sim.n, dtype=bool)
    for arena in range(sim.n):
        x, y, z = sim.pos[arena, who]
        bx, bz = int(np.floor(x)), int(np.floor(z))
        # the first block under the feet within 3, so a jump while building does not read as standing on air
        for down in range(0, 3):
            block = sim.world.block(bx, int(np.floor(y - 0.05)) - down, bz, arena=arena)
            if block:
                out[arena] = block in placed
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
    rise = np.where(_on_placed_block(sim, 1 - seat), rise, 0.0)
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


def _too_high_to_race(sim, seat: int) -> np.ndarray:
    """A tower archer keeps building to stay above, so racing it up only ends in a timeout (66 per cent of rounds
    against tower_archer timed out). From SHOOT_ABOVE up, with a bow, the bow is the answer."""
    rise = sim.pos[:, 1 - seat, 1] - sim.pos[:, seat, 1]
    return (rise >= SHOOT_ABOVE) & _can_shoot(sim, seat)


def _chase_up(sim, seat: int) -> np.ndarray:
    if not ANTI_TOWER:
        return np.zeros(sim.n, dtype=bool)
    return _they_tower(sim, seat) & (_gap(sim, seat) <= CHASE_GAP) & _has(sim, seat, I.BLOCK) & ~_too_high_to_race(sim, seat)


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
    return (_they_tower(sim, seat) & (gap > CHASE_GAP) & (gap <= APPROACH_GAP) & _has(sim, seat, I.BLOCK)
            & ~_too_high_to_race(sim, seat))


COME_DOWN = 2.0  # our feet this far above theirs, after a knock off, and we step off toward them


def _come_down(sim, seat: int) -> np.ndarray:
    """Up a pillar of our own with them below: walk off toward them rather than stand up there."""
    if not ANTI_TOWER:
        return np.zeros(sim.n, dtype=bool)
    return ((sim.pos[:, seat, 1] - sim.pos[:, 1 - seat, 1]) >= COME_DOWN) & _on_placed_block(sim, seat)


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
    return reactive & (sim.weapon[:, other] == C.AXE) & (_gap(sim, seat) <= CLOSE_IN_FROM)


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
    st["filled"][rows[start], seat] = 0  # assess the next stall on fresh positions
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
        & _has(sim, seat, I.WATER_BUCKET)
    )


def _douse(sim, seat: int) -> np.ndarray:
    return (sim.combat.fire[:, seat] > 0) & _has(sim, seat, I.WATER_BUCKET)


def _leave_lava(sim, seat: int) -> np.ndarray:
    return sim.combat.in_lava[:, seat] & _has(sim, seat, I.WATER_BUCKET)


# Priority order, first match wins. Dying in lava or to a fall beats being low, and getting
# behind cover comes before the bite the cover is for.
SCRIPTS: tuple[Script, ...] = (
    Script("leave_lava", _leave_lava, _pour_plan, "pour water to climb out of lava"),
    Script("clutch", _clutch, _clutch_plan, "water under a fall that would hurt"),
    Script("douse", _douse, _pour_plan, "put out fire"),
    # Cover goes before eat on purpose, because `which` is first match wins and the point of the move is
    # to be behind something before spending 32 ticks on a bite. `_eat_now` fires whenever it is low and
    # either sheltered or far, so with the order the other way round it would eat in the open every time
    # and this script would never run at all.
    Script("cover", _needs_cover, _block_plan, "pillar up for cover before eating"),
    Script("tower", _needs_tower, _block_plan, "pillar up out of reach before eating (off unless UHC_TOWER_UP)"),
    Script("eat", _eat_now, _eat_plan, "eat a golden apple once it is safe to"),
    Script("sword_open", _sword_open, _sword_open_plan, "the sword against a player who never shields (off unless UHC_SWORD_OPEN)"),
    Script("drop_vs_axer", _drop_vs_axer, _drop_vs_axer_plan, "no shield against a reactive axer's axe (off unless UHC_SMART_AXE)"),
    Script("chase_up", _chase_up, _chase_up_plan, "pillar up after a player on a tower (off unless UHC_ANTI_TOWER)"),
    Script("approach_tower", _approach_tower, _close_in_plan, "walk up to a tower to build beside it (off unless UHC_ANTI_TOWER)"),
    Script("come_down", _come_down, _close_in_plan, "step off our pillar toward them once they are below (off unless UHC_ANTI_TOWER)"),
    Script("shoot_up", _shoot_up, _shoot_up_plan, "shoot a player on a tower down (off unless UHC_ANTI_TOWER)"),
    Script("bow_close", _bow_close, _bow_close_plan, "no bow inside 4.5 blocks, back to the axe (off unless UHC_NO_BOW_CLOSE)"),
    Script("block_arrows", _block_arrows, _block_arrows_plan, "shield up walking in while they draw (off unless UHC_BLOCK_ARROWS)"),
    Script("shoot_back", _shoot_back, _shoot_up_plan, "shoot an archer that keeps its distance (off unless UHC_SHOOT_BACK)"),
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
            # environment count an illegal item against the fighter.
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
