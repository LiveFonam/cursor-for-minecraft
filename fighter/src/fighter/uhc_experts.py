"""Expert slots for the UHC network, so it stops being one network that learns everything.

The axe line has had slots since the beginning, in `experts.py`: a few heads are handed to a
small network inside its own situation, and the top network never sees those decisions. The UHC
network had none of that. It was a single 2 million parameter network being asked to learn
approach, spacing, aim, swing timing, shield timing, weapon choice, 8 item choices and hazard
survival at once, and after 55 million decisions it lands 0 melee hits in 4,000 decisions
against an opponent that stands still. This is the missing half of the plan.

Why this is a separate module from `experts.py` rather than a reuse of it. That framework fixes a
head by asking a `NumpyPolicy` for its choice, and a UHC expert cannot be a `NumpyPolicy`: the
UHC network's 3 branch features extractor would be silently dropped by the numpy conversion, so
the expert has to stay a saved torch policy and be called directly. The situation tests are
reused unchanged, because the UHC observation's first 130 inputs are exactly the axe layout, so a
predicate written against that layout reads the same column either way.

How a slot acts. It narrows the masks, the same as the axe line does. Each head the slot owns
keeps exactly 1 legal choice, so the top network samples that choice with probability one and it
adds nothing to its log probability or its entropy. Earlier slots win when 2 situations overlap,
and the scripts of `uhc_scripts.py` run after the slots, since a bucket for a fall beats anything
a fight expert wants.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import actions as A
from . import constants as C
from . import items as I
from .experts import ENEMY_DISTANCE, RANGE_SCALE, TAKEOVER_RANGE
from .uhc import ITEM_HEAD

# opt in (UHC_SCRIPTS_WIN=1). The scripts are meant to beat the slots ("a bite at 4 health beats
# whatever a fight expert wanted"), but a script's head choice was checked against the mask after the slot
# had narrowed it. The melee slot owns the use key, so in melee range the eat script picked the apple and the
# slot's use choice stayed: the fighter held an apple it could neither eat nor swing. Against the synth copy
# it ate 0.01 apples a round while at 12 health or less for 59 decisions a round. With this on, a script's
# choice is checked against what is legal before the slots, so the script really wins the heads it holds.
SCRIPTS_WIN = os.environ.get("UHC_SCRIPTS_WIN", "0") == "1"
# opt in (UHC_ITEMS_SCRIPTED_ONLY=1, needs SCRIPTS_WIN): only the scripts (eat, buckets, cover) and the
# expert slots use items, the network does not. In lost rounds against the synth copy it pressed cobwebs 8.2 times
# a round against 4.7 in won ones, plus blocks, rods and buckets, and a press zeroes the swing that decision.
ITEMS_SCRIPTED_ONLY = os.environ.get("UHC_ITEMS_SCRIPTED_ONLY", "0") == "1"
from .uhc_obs import INVENTORY_DIM, KIT_ITEMS, UHC_INTERFACE, UhcInterface, layout
from .uhc_scripts import SCRIPTS, Script, claims, reserve_water

# Where a melee expert takes over. Slightly beyond reach, so it owns the closing step as well as
# the swing, which is where the measured failure is: 64.9 percent of swings are thrown out of
# reach and 32.0 percent inside reach with the view pointed away.
MELEE_RANGE = TAKEOVER_RANGE
# A pearl is an escape, so its slot only opens when low and far enough for the throw to buy
# anything. Reading its own health and the gap is what a player does.
PEARL_HEALTH = 8.0
PEARL_RANGE = 10.0
# A rod pulls someone in from mid range. Closer than this the axe is the answer.
ROD_MIN = 6.0
ROD_MAX = 20.0

OWN_HEALTH = 0


def _gap(obs: np.ndarray) -> np.ndarray:
    return obs[:, ENEMY_DISTANCE] * RANGE_SCALE


def melee_active(obs: np.ndarray) -> np.ndarray:
    """In or near melee range, which is where swinging is the decision that matters."""
    return _gap(obs) <= MELEE_RANGE


def pearl_active(obs: np.ndarray) -> np.ndarray:
    """Low and far, the only situation where throwing a pearl is an escape and not a waste."""
    return (obs[:, OWN_HEALTH] * C.MAX_HEALTH <= PEARL_HEALTH) & (_gap(obs) >= PEARL_RANGE)


def rod_active(obs: np.ndarray) -> np.ndarray:
    """Mid range, where a rod pull closes ground an axe cannot."""
    gap = _gap(obs)
    return (gap >= ROD_MIN) & (gap <= ROD_MAX)


@dataclass(frozen=True)
class UhcSlot:
    """One UHC expert slot.

    heads: the action heads this slot owns while it is active. `ITEM_HEAD` is allowed, which the
        axe line's slots cannot own because its action space has no item head.
    active: the situation test, over the UHC observation.
    note: what the slot is for.
    """

    name: str
    heads: tuple[int, ...]
    active: Callable
    note: str


# The use key is in this slot and that is not a detail. The simulator discards an attack press while
# an item is in use, `self._melee(((clicks > 0) | second_click) & ~using)`, so a slot that owns the
# attack head without the use key presses attack into its own raised shield and nothing happens. It
# was measured: with a melee controller installed that aims at the body on 87.5 per cent of decisions
# in reach and swings on 84.6 per cent of those, the fighter's own shield was up on 64.6 per cent of
# its decisions against 34.7 without it, and the damage it dealt fell from 9.19 health a round to
# 5.40. A better aim dealt less damage, because almost none of those perfect presses became a swing.
MELEE = UhcSlot(
    "melee",
    (A.YAW, A.PITCH, A.ATTACK, A.WEAPON, A.SPRINT, A.FORWARD, A.USE),
    melee_active,
    "closing the last few blocks, aiming, dropping the shield and swinging on schedule",
)
PEARL = UhcSlot(
    "pearl",
    (A.YAW, A.PITCH, A.USE, ITEM_HEAD),
    pearl_active,
    "throwing a pearl to break off when low and far",
)
ROD = UhcSlot(
    "rod",
    (A.YAW, A.PITCH, A.USE, ITEM_HEAD),
    rod_active,
    "casting and reeling at mid range",
)
SLOTS: tuple[UhcSlot, ...] = (MELEE, PEARL, ROD)
SLOT_NAMES = tuple(slot.name for slot in SLOTS)


def torch_actor(path: str, deterministic: bool = True) -> Callable:
    """Load a saved UHC network and return a function from inputs and masks to actions.

    Kept as the torch policy rather than converted, because `NumpyPolicy.from_sb3` walks only
    `mlp_extractor.policy_net` and would drop the shared, body and world branches without
    complaining, handing back an expert that looks loaded and acts wrong.
    """
    from sb3_contrib import MaskablePPO

    model = MaskablePPO.load(path, device="cpu")

    def act(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, action_masks=masks, deterministic=deterministic)
        return np.asarray(action)

    return act



# Where the shared observation keeps what a melee controller needs. These are the axe layout, which the
# first 130 UHC inputs are a copy of, so the same column numbers read the same thing in either space.
OWN_CHARGE = 16
OWN_READY = 17
AIM_SIN = 26
AIM_COS = 27
PITCH_ERROR = 28
BODY_DISTANCE = 33
CROSSHAIR_IN_REACH = 35
ENEMY_IN_SIGHT = 38
# Their shield, fully raised, and whether it is pointed at us. The simulator only blocks a hit that arrives
# in front, `blocked = lands & (sim.shield_active & front)` at combat.py:426, and only an axe breaks one,
# `breaks = blocked & (sim.weapon == C.AXE)` at combat.py:427. So a sword swing into a facing raised shield
# is a swing thrown away and nothing else, which is his point and a real gap in this controller: it swung
# whenever the ray was on the body with no check on their shield at all. Against SynthSarcasm, who uses his,
# that measured as 3.32 damage dealt a round holding the sword against 19.28 holding the axe.
THEIR_SHIELD_FULL = 53
THEIR_AXE = 48  # obs.py: their weapon is the axe
GUARD_NOT_VS_AXE = os.environ.get("UHC_GUARD_NOT_VS_AXE", "0") == "1"
THEIR_SHIELD_COOLDOWN = 54  # obs.py: their shield's disabled timer over SHIELD_DISABLE_TICKS
MELEE_SWORD_RULE = os.environ.get("UHC_MELEE_SWORD", "0") == "1"
# Sword first (opt in FIX_SWORD=1): Dominance's own weapon rule. The sword by default, the axe only
# while their shield is up and facing us, and an axe swing into that shield goes in at any charge (the break needs no
# charge, combat.py `breaks`). On the live kit the sword (Sharpness 3, 12.5 ticks) out damages the axe (no Sharpness,
# 20 ticks) and live the bot held the axe 64 per cent of the time against a player whose shield was up 5 per cent.
FIX_SWORD = os.environ.get("FIX_SWORD", "0") == "1"
OWN_AXE = 12
THEIR_FACING = 55
BODY_SCALE = 4.0
PITCH_SCALE = 90.0


# Where the body block keeps what a rod controller needs. Computed from the layout, never written down:
# `_all_body_features` fills the kit counts, then the inventory tail, then the status block, and the status
# block carries the hook 13 and 14 inputs in. `test_scripted_rod.py` checks every one of these against a
# real observation, because an offset that is quietly wrong reads as a controller that does nothing.
_BODY_START = layout()["body"].start
_STATUS_START = _BODY_START + INVENTORY_DIM
ROD_HELD_INPUT = _BODY_START + 2 * list(KIT_ITEMS).index(I.ROD)
ROD_LEFT_INPUT = _BODY_START + 2 * len(KIT_ITEMS)
HOOK_OUT_INPUT = _STATUS_START + 13
HOOK_ON_PLAYER_INPUT = _STATUS_START + 14
USE_PREV_INPUT = 74
# How straight the aim has to be before the hook is worth spending. A cast that misses costs 2 durability
# of 64 and a pull costs 5, so there are about 12 pulls in a rod and they should not be thrown away.
ROD_AIM_YAW = 6.0
ROD_AIM_PITCH = 10.0


def _closest_legal(deltas: np.ndarray, wanted: np.ndarray, legal: np.ndarray, neutral: int) -> np.ndarray:
    """Pick, per row, the legal step closest to the turn each row wants.

    The mask has to be consulted rather than the step table, because a slot's choice is applied by
    narrowing the mask and a choice the mask already forbids is dropped on the floor. Picking an
    illegal step is therefore the same as not acting, which is the quiet way an expert does nothing.
    """
    cost = np.abs(deltas[None, :] - wanted[:, None])
    cost = np.where(legal, cost, np.inf)
    out = np.argmin(cost, axis=1)
    dead = ~np.isfinite(cost[np.arange(len(out)), out])
    out[dead] = neutral
    return out


# How the melee controller spends the shield. The 2 rules are kept side by side because the first one
# is what the first training run was given and the comparison is still open.
#
#   cooldown   up whenever the body is in reach and this fighter's own swing is still rebuilding. It
#              ignores the other fighter entirely, which is its weakness.
#   react      up only when the other fighter's swing is nearly ready and this one's is not, so the
#              shield answers an incoming hit instead of filling every gap.
#   sprint     up only when a sprint hit can actually land, which means they are sprinting and their own
#              swing is charged. This one is written against a measurement rather than a guess. The floor
#              of the whole scripted ladder is `pvp_basic`, 42.6 per cent of decided rounds against 100.0
#              for the mineflayer fighter on the same weights, and the cause is not its shield, which
#              faces us less often than the other's and blocks 0.9 per cent of our swings. It lands 6.52
#              sprint hits a round against 3.00, at 97.7 per cent accuracy, and that single term carries
#              the rest: our own criticals fall from 0.43 a round to 0.03 because a body being knocked
#              around is never settled and falling when its swing comes ready, and we deal 17.65 against
#              19.22 while hitting almost everything, because we are hit while charging. A blocked hit
#              carries neither damage nor knockback, so the shield is the counter to exactly this.
SHIELD_RULES = ("cooldown", "react", "sprint", "guard")
# guard: up whenever they are inside reach plus GUARD_MARGIN, down only on the decision a swing lands.
# Against the synth copy s81 at 4M took 10.2 a round open with a weapon out and 0.25 through a raised shield;
# `cooldown` drops the shield as soon as the charge is full and stays open until the crosshair lands.
GUARD_MARGIN = 0.5
THEIR_SWING_READY = 47
SWING_IMMINENT = 0.75
# Their sprint flag, which with their charge is the whole precondition of a sprint hit landing on us.
THEIR_SPRINTING = 43
ON_GROUND = 4
# A jump takes about 8 ticks to start falling and an axe swing takes 20 to charge, so a jump started
# around 6 tenths of a charge is on its way down by the time the swing is ready. Those are the numbers
# the axe fighter's own crit rule uses, MELEE_CRIT_JUMP_CHARGE 0.6 and MELEE_CRIT_RANGE 3.6.
CRIT_JUMP_CHARGE = 0.55
CRIT_JUMP_LATEST = 0.95
CRIT_JUMP_RANGE = 3.6

# How the melee controller spends its feet, and this is the single largest measured change in the project.
#
#   close  forward inside 2.5 blocks, sprint outside 3.0, which is what this slot did for every number
#          reported before now
#   edge   hold a band at the edge of reach, step in only once the swing is nearly ready, give ground when
#          they are closer than the band, and spend the decision after a landed hit backing off
#
# Why `close` is broken, which took far too long to see. The sprint key needs forward held,
# `key = (a[..., A.SPRINT] == 1) & (forward > 0.0)` at movement.py:407, and `close` releases forward at 2.5
# while reach is 3.0. So in the band where it actually swings it is never sprinting, `sprint_hit = lands &
# sim.sprinting & charged` at combat.py:413 is never true, and every hit it lands carries BASE_KNOCKBACK 0.4
# instead of that plus SPRINT_KNOCKBACK_BONUS 0.5. It had never landed a sprint hit. The comment that used to
# sit here said the sprint was off inside reach on purpose, to keep the critical hit, since `crit = lands &
# charged & falling & ~sim.sprinting`. That trade is wrong: it buys 1.5 times damage on one hit and gives up
# the knockback on every hit, and the knockback is what stops the other fighter standing in its own reach.
#
# The reset is the other half, and it is modelled. A sprint hit clears the server flag at combat.py:526 and
# `start = key & ~sim.sprint_held` at movement.py:414 means only a fresh press brings it back, so a held key
# gives one sprint hit a round and no more. `edge` releases the key between swings because the step in is
# gated on the charge, and a landed hit resets the charge, so the tap falls out of the rule rather than
# needing to be remembered. The scripted opponents have always done this, at opponents.py:504.
#
# What it is worth, and where it is not yet worth anything. On its own, with no network and no shield, the
# same aim and the same swing rule over 125 rounds a cell against 7 scripted opponents, with an independent
# rerun on fresh seeds: the mean win rate among decided rounds goes from 33.3 and 34.2 to 84.6 and 85.6,
# ahead against every one of them by at least 33.7 points, and `pvp_basic` goes from 1.4 to 90.1. Against
# SynthSarcasm's own stage 6 network it goes from 1.2 to 42.5, and 2.4 to 46.7 on the rerun.
#
# Through this slot, with a trained network on top, the first version measured 22.5 points WORSE over 5
# opponents. Two causes were found and both were mine. It dropped the shield for the run in, which the
# network leans on and which bought nothing, and the standoff was set outside reach so the sprint never
# fired. Both are fixed above and below. Until the slot comparison is rerun, treat the ladder numbers as a
# property of the bare controller and not a promise about the fighter.
#
# The standoff is calibrated in the body distance input, not in the centre gap the test controller used,
# because reach itself is tested against that input and the two differ by about 0.35 blocks.
#
# The first calibration chose 2.85 on win rate alone and that was a mistake, because at 2.85 the hold band
# runs 2.70 to 3.00 and the step in fires above 3.00, which is outside `C.ATTACK_REACH`. The slot only
# presses attack when `CROSSHAIR_IN_REACH` is already true, so on the decision it steps in it does not swing,
# and on the decision it swings it is not sprinting. The live bench measured the consequence directly: 0
# sprint hits out of 197 charged hits. Pulling the standoff in puts the whole band inside reach, so the two
# can happen on the same decision.
#
# Re-calibrated with sprint share read next to win rate, 125 rounds a cell over 2 seeds, win rate then share
# of our hits that are sprint hits:
#
#   standoff   synth        pvp_sweat     mineflayer_pvp
#   close       1.2  33%     44.4  14%     42.4  12%
#   2.25       34.8  84%     95.8  73%     91.0  73%
#   2.40       43.3  83%     98.7  78%     97.4  67%
#   2.55       47.5  81%     96.6  76%     94.3  62%
#   2.70       47.8  75%     97.5  73%     92.7  48%
#   2.85       44.2  67%     96.1  62%     91.6  36%
#
# 2.40 to 2.70 are the same within noise on the mean and all three beat 2.85. 2.55 is taken because it has
# the best health margin of them against the mineflayer fighter, plus 6.02, and keeps the sprint share high.
FEET_RULES = ("close", "edge")
EDGE_STANDOFF = 2.55
EDGE_BAND = 0.15
# Step in once the swing is better than half charged, which is late enough that the press lands as a sprint
# hit and early enough to cover the ground.
STEP_IN_CHARGE = 0.55
# Their hurt timer, which is how a memoryless controller knows a hit just landed. A hit sets it to
# `C.HURT_TICKS` and a decision is `C.TICKS_PER_DECISION` ticks, so anything near full means this decision or
# the one before. Reading it back matches a controller that remembers the hit, 85.6 against 85.1 on the
# ladder, so the slot gives up nothing by being a pure function of one observation.
THEIR_HURT = 46
HURT_FRESH = (C.HURT_TICKS - C.TICKS_PER_DECISION) / C.HURT_TICKS


# Lead for a late view (view_delay.py, opt in with UHC_SLOT_LEAD=<ticks>, 0 is off and every older run is
# unchanged). When the other player is seen k ticks late, this slot aims at and swings on where they were. A person
# leads a moving target instead: the slot moves the seen body forward along its seen motion (inputs 39 to 41, the
# last tick of movement in our own facing) by this many ticks, then aims at that point, and swings when the look
# ray meets the moved body inside reach (a box test in our own facing, the same 0.6 by 1.8 body).
SLOT_LEAD = float(os.environ.get("UHC_SLOT_LEAD", "0") or 0)
OWN_PITCH_SIN = 7
SEEN_MOVE_FORWARD = 39
SEEN_MOVE_RIGHT = 40
SEEN_MOVE_UP = 41
FLAT_DISTANCE = 31
FLAT_SCALE = 8.0
CHEST_CLEAR = 37
LEAD_MAX_RISE = 1.0


def _lead_target(obs: np.ndarray, yaw_error, pitch_error, body, lead: float):
    """The aim errors, body distance and crosshair test for the seen body moved `lead` ticks along its motion."""
    flat = obs[:, FLAT_DISTANCE] * FLAT_SCALE
    yaw = np.radians(yaw_error)
    forward = flat * np.cos(yaw)
    right = -flat * np.sin(yaw)
    my_pitch = np.degrees(np.arcsin(np.clip(obs[:, OWN_PITCH_SIN], -1.0, 1.0)))
    want_pitch = my_pitch - pitch_error
    up = -flat * np.tan(np.radians(np.clip(want_pitch, -89.0, 89.0)))
    forward2 = forward + obs[:, SEEN_MOVE_FORWARD] / 3.0 * lead
    right2 = right + obs[:, SEEN_MOVE_RIGHT] / 3.0 * lead
    up2 = up + np.clip(obs[:, SEEN_MOVE_UP] / 3.0 * lead, -LEAD_MAX_RISE, LEAD_MAX_RISE)
    flat2 = np.hypot(forward2, right2)
    # The same definitions as obs.py: yaw error = held yaw minus wanted yaw, pitch error = held minus wanted, with
    # wanted pitch = -atan2(rise, flat). Fed the unmoved point these give back the inputs' own errors.
    yaw_error2 = np.degrees(np.arctan2(-right2, forward2))
    pitch_error2 = my_pitch + np.degrees(np.arctan2(up2, np.maximum(flat2, 1e-6)))
    body2 = np.maximum(body + (flat2 - flat), 0.0)
    # The look ray in our own facing: along forward, dropping tan(pitch) per block. The body's centre sits at
    # (forward2, right2), its feet CHEST_HEIGHT below the chest point and its top PLAYER_HEIGHT above the feet.
    half = C.PLAYER_WIDTH / 2.0
    slope = -np.tan(np.radians(np.clip(my_pitch, -89.0, 89.0)))
    across = np.abs(right2) <= half * 1.2
    near = np.maximum(forward2 - half, 0.0)
    far = forward2 + half
    feet = up2 - 1.2
    top = feet + C.PLAYER_HEIGHT
    low = np.minimum(slope * near, slope * far)
    high = np.maximum(slope * near, slope * far)
    meets = across & (far > 0.0) & (high >= feet) & (low <= top)
    entry = near / np.maximum(np.cos(np.radians(my_pitch)), 1e-6)
    hit = meets & (entry <= C.ATTACK_REACH) & (obs[:, CHEST_CLEAR] > 0.5)
    return yaw_error2, pitch_error2, body2, hit


def scripted_melee(
    obs: np.ndarray,
    mask: np.ndarray,
    shield: str = "cooldown",
    crit: bool = False,
    feet: str = "close",
    keep_shield: bool = True,
) -> np.ndarray:
    """Point the crosshair at the body, close the last step, and swing only when it would land.

    Why this is written out instead of trained. The melee drill already contains this controller as
    its reference, and the measurements say the trained fighter is not short of aggression but short
    of aim: with the body really inside reach the view ray meets it on 35 per cent of decisions, the
    error is pitch rather than yaw at 28 degrees against 14, and the body is crossing the view at a
    median of 0.00 degrees a decision, so there is nothing to track and nothing to predict. An aim
    that is a closed form answer to a stationary target is a script, not a skill, and the expert
    drilled for it instead learned to spam: with it installed the swing rate doubles to 92 per cent
    while a third of those swings are thrown with no charge, which is worse than not swinging.

    What it does not own. Only the heads the melee slot owns, so the top network keeps the strafe,
    the jump, the sneak, the use key and every item choice. The jump matters: the fighter is airborne
    on 64 per cent of its decisions in reach and 78 per cent of the hits it lands come from the air,
    which is a critical hit and is correct play, so nothing here interferes with it.
    """
    rows = len(obs)
    out = np.zeros((rows, len(UHC_INTERFACE.nvec)), dtype=np.int64)
    out[:, A.YAW] = A.NEUTRAL_YAW
    out[:, A.PITCH] = A.NEUTRAL_PITCH
    if rows == 0:
        return out

    # The exact aim error, taken from the sine and cosine pair rather than the clipped degrees, so it
    # stays right past the 10 degrees at which the plain yaw error input saturates.
    yaw_error = np.degrees(np.arctan2(obs[:, AIM_SIN], obs[:, AIM_COS]))
    pitch_error = obs[:, PITCH_ERROR] * PITCH_SCALE
    body = obs[:, BODY_DISTANCE] * BODY_SCALE
    predicted_hit = None
    if SLOT_LEAD > 0.0:
        yaw_error, pitch_error, body, predicted_hit = _lead_target(obs, yaw_error, pitch_error, body, SLOT_LEAD)

    # The turn tables are read in simulator angles, not in the client facing deltas. `A.SIM_YAW_STEP`
    # is minus `A.YAW_DELTAS`, because the published table is what a client adds to its own yaw and the
    # simulator turns the other way, and the observation's error is the held angle minus the wanted one.
    # So the simulator turn wanted is minus that error, and it is looked up in the simulator table. The
    # first version of this searched the client table for the same number and came out inverted: it
    # pointed the crosshair away from the body on every decision, which measured as the ray meeting the
    # body on exactly 0.00 per cent of the decisions it was in reach against 97.11 for the drill's own
    # reference controller. `A.turn_indices` is the 1 place this convention lives and the test compares
    # against it rather than against a number worked out by hand.
    yaw_start = _head_start(A.YAW)
    pitch_start = _head_start(A.PITCH)
    out[:, A.YAW] = _closest_legal(
        A.SIM_YAW_STEP, -yaw_error,
        mask[:, yaw_start : yaw_start + _head_width(A.YAW)], A.NEUTRAL_YAW,
    )
    out[:, A.PITCH] = _closest_legal(
        A.SIM_PITCH_STEP, -pitch_error,
        mask[:, pitch_start : pitch_start + _head_width(A.PITCH)], A.NEUTRAL_PITCH,
    )

    # Swing only when the ray already meets the body and the charge is full. A swing thrown off the
    # body is a wasted cooldown, and an uncharged one does a fraction of the damage and resets it.
    on_body = obs[:, CROSSHAIR_IN_REACH] > 0.5 if predicted_hit is None else predicted_hit
    landing = on_body & (obs[:, OWN_READY] > 0.5)
    # Never throw a sword into a raised shield that is facing us. An axe swing there is worth making,
    # because it is the only thing that breaks a shield and the break opens a 100 tick window. A sword
    # swing there is blocked, deals nothing, and spends the cooldown.
    guarded = (obs[:, THEIR_SHIELD_FULL] > 0.5) & (obs[:, THEIR_FACING] > 0.0)
    holding_axe = mask[:, _head_start(A.WEAPON) + int(A.WEAPON_ACTION[C.AXE])]
    landing = landing & ~(guarded & ~holding_axe)
    if FIX_SWORD:
        # The axe in hand and their shield up in front: swing now, the break needs no charge.
        landing = landing | (on_body & guarded & (obs[:, OWN_AXE] > 0.5))
    out[:, A.ATTACK] = np.where(landing, A.ATTACK_CLICK, 0)

    # The shield goes up between hits and comes down to swing, which is how the game is played and is
    # the only way the press above becomes a swing at all. Up only while the body is in reach and the
    # charge is still rebuilding: on the approach the hand has to be free, because using an item
    # cancels a sprint, and raising it takes 6 ticks, which the cooldown between swings leaves room
    # for. The scripts run after the slots, so a bucket under a fall or a bite at 4 health still wins
    # this key when one of them fires.
    rebuilding = (body <= C.ATTACK_REACH) & (obs[:, OWN_READY] <= 0.5)
    if shield == "react":
        rebuilding = rebuilding & (obs[:, THEIR_SWING_READY] >= SWING_IMMINENT)
    elif shield == "sprint":
        # A sprint hit needs them sprinting and charged, `sprint_hit = lands & sim.sprinting & charged`
        # at combat.py:413, and both are inputs. So the shield goes up for the hit that actually hurts
        # and comes down the rest of the time, where `cooldown` spends it on our own schedule and
        # `react` spends it on any charged swing whether it carries knockback or not.
        incoming = (obs[:, THEIR_SPRINTING] > 0.5) & (obs[:, THEIR_SWING_READY] >= SWING_IMMINENT)
        rebuilding = (body <= C.ATTACK_REACH) & incoming
    elif shield == "guard":
        rebuilding = (body <= C.ATTACK_REACH + GUARD_MARGIN) & ~landing
        if GUARD_NOT_VS_AXE:
            # opt in (UHC_GUARD_NOT_VS_AXE=1): no shield against an axe in their hand. Against the apple
            # shielder (an axe for a raised shield) our shield was broken 251 decisions a round, 18.6 damage taken
            # in those windows, so raising it only handed them the window
            rebuilding = rebuilding & ~(obs[:, THEIR_AXE] > 0.5)
    elif shield != "cooldown":
        raise ValueError(f"unknown shield rule {shield!r}, expected one of {SHIELD_RULES}")
    if feet == "edge" and not keep_shield:
        # Dropping the shield for the run in was my idea and it was wrong. The reasoning was sound as far
        # as it went: `obs.py:359` masks the sprint key off while an item is in use, `mask[:, off[A.SPRINT]
        # + 1] = ~using`, and the step in below wants that key through the late part of the cooldown. What
        # it missed is that the step in fires at a body distance above `EDGE_STANDOFF + EDGE_BAND`, which
        # at the calibrated standoff is outside `C.ATTACK_REACH`, so the sprint can never be live on the
        # decision a hit lands and the key was being bought for nothing. The live bench settled it, 0
        # sprint hits out of 197 charged hits with these feet installed.
        #
        # And the shield was not free. Through the real slot with a trained network on top, dropping it
        # cost 71 points against the shield holder, 83.2 down to 12.2, 23 against the strafer and 17
        # against `pvp_basic`, for a mean of 22.5 points worse across 5 opponents. The network holds the
        # shield as part of how it fights and taking it away breaks that, so `keep_shield` is the default
        # and this branch is kept only so the two can still be compared.
        rebuilding = rebuilding & (obs[:, OWN_CHARGE] < STEP_IN_CHARGE)
    out[:, A.USE] = np.where(rebuilding, 1, 0)

    if crit:
        # Jump while the swing is part charged, so the hit lands on the way down and pays 1.5 times.
        # Sprinting cancels a critical hit in this simulator, `crit = lands & charged & falling &
        # ~sim.sprinting`, so this does not combine with the `edge` feet, which exist to make every hit a
        # sprint hit. The two are alternatives and the measurements prefer the knockback. A jump is also
        # only worth starting from the ground.
        charge = obs[:, OWN_CHARGE]
        leap = (
            (body <= CRIT_JUMP_RANGE)
            & (obs[:, ON_GROUND] > 0.5)
            & (charge >= CRIT_JUMP_CHARGE)
            & (charge <= CRIT_JUMP_LATEST)
        )
        out[:, A.JUMP] = np.where(leap, 1, 0)

    # The feet. See FEET_RULES above for why `close` is wrong and what `edge` is worth.
    if feet == "close":
        closing = body > C.ATTACK_REACH - 0.5
        out[:, A.FORWARD] = np.where(closing, A.KEY_FORWARD, A.NEUTRAL_FORWARD)
        out[:, A.SPRINT] = (body > C.ATTACK_REACH).astype(np.int64)
    elif feet == "edge":
        # A hit landed this decision or the last one, read off their hurt timer rather than remembered.
        struck = obs[:, THEIR_HURT] >= HURT_FRESH
        step_in = (
            (body > EDGE_STANDOFF + EDGE_BAND)
            & (obs[:, OWN_CHARGE] >= STEP_IN_CHARGE)
            & ~struck
        )
        give = (body < EDGE_STANDOFF - EDGE_BAND) | struck
        out[:, A.FORWARD] = np.select(
            [give, step_in], [A.KEY_BACK, A.KEY_FORWARD], A.NEUTRAL_FORWARD
        )
        out[:, A.SPRINT] = step_in.astype(np.int64)
    else:
        raise ValueError(f"unknown feet rule {feet!r}, expected one of {FEET_RULES}")

    # The axe if the kit has one, otherwise whatever is in hand.
    weapon_start = _head_start(A.WEAPON)
    axe = int(A.WEAPON_ACTION[C.AXE])
    out[:, A.WEAPON] = np.where(mask[:, weapon_start + axe], axe, A.WEAPON_KEEP)
    if MELEE_SWORD_RULE:
        # The axe line's rule D: the sword while their shield is broken, the axe the rest
        # of the time. The sword recharges in 12.5 ticks against the axe's 20, so inside the 5 s window it deals
        # more, and only the axe breaks a shield. Opt in with UHC_MELEE_SWORD=1
        sword = int(A.WEAPON_ACTION[C.SWORD])
        broken = obs[:, THEIR_SHIELD_COOLDOWN] > 0
        out[:, A.WEAPON] = np.where(broken & mask[:, weapon_start + sword], sword, out[:, A.WEAPON])
    if FIX_SWORD:
        sword = int(A.WEAPON_ACTION[C.SWORD])
        shield_up = (obs[:, THEIR_SHIELD_FULL] > 0.5) & (obs[:, THEIR_FACING] > 0.0)
        out[:, A.WEAPON] = np.where(~shield_up & mask[:, weapon_start + sword], sword, out[:, A.WEAPON])
    return out


def scripted_melee_guard(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The same controller with the shield up in reach except on the decision a swing lands."""
    return scripted_melee(obs, mask, shield="guard")


def scripted_melee_react(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The same controller with the shield answering their swing instead of filling every gap."""
    return scripted_melee(obs, mask, shield="react")


def scripted_melee_crit(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The same controller, jumping so the swing lands on the way down and pays 1.5 times."""
    return scripted_melee(obs, mask, crit=True)


def scripted_melee_nojump(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The same controller with the jump held down. Kept as an arm, no longer an improvement.

    It was found by mistake, as a confound in the crit comparison, and on the network of the time it
    measured well: the fighter went from 28.0 to 37.0 against the strafer, 24.8 to 31.2 against
    `pvp_basic` and 28.9 to 41.5 against the shield holder, while getting worse against `pvp_combo` and
    `pvp_sweat`.

    None of that holds on the network that exists now. Over 5 opponents and 2 seeds at 125 rounds a case
    it is 39.3 against the default's 39.8 on `pvp_basic`, 90.5 against 88.6 on the strafer and 70.7
    against 83.2 on the shield holder, for a mean of 79.6 against 80.8 and a worst case of 39.3 against
    39.8. So the earlier numbers belonged to a policy that no longer exists. They are left here because
    a measurement that has expired is worth more than a blank space, as long as it says so.
    """
    return scripted_melee(obs, mask)


def scripted_melee_sprintguard(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The feet it has always had, with the shield spent on the hit that actually hurts.

    Written against the floor measurement rather than a theory. See SHIELD_RULES for the numbers: the
    opponent the fighter does worst against is the one landing more than twice the sprint hits, and a
    blocked hit carries neither damage nor knockback.
    """
    return scripted_melee(obs, mask, shield="sprint")


def scripted_melee_edge(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The edge band feet with the shield rule left alone, which is the version worth measuring.

    What is established. On its own, with no network and no shield, a controller that holds a band at the
    edge of reach beats one that walks in and stands there by a wide margin: across 7 scripted opponents the
    mean win rate among decided rounds goes from 33.3 to 84.6, better against every one of them, and against
    SynthSarcasm's own stage 6 network it goes from 1.2 to 42.5 and then 2.4 to 46.7 on an independent rerun.

    What is not established, and was overstated before. That gain does not carry through this slot. With a
    trained network on top and the shield dropped for the run in it measured 22.5 points worse across 5
    opponents and 71 worse against the shield holder. The sprint reset the gain was credited to never fires
    here either, because the step in sits outside `C.ATTACK_REACH`, and the live bench recorded 0 sprint hits
    out of 197 charged ones. So the spacing is doing the work, not the knockback, and this version keeps the
    shield rule the network was trained around while the spacing is tested on its own.
    """
    return scripted_melee(obs, mask, feet="edge", keep_shield=True)


def scripted_melee_edge_noshield(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The edge feet with the shield dropped for the run in, kept only as the arm that measured worse."""
    return scripted_melee(obs, mask, feet="edge", keep_shield=False)


# The evolvable melee slot. The scripted guard slot with its fixed numbers turned
# into parameters, plus a few moves it never had (w tap and sprint reset after a landed hit, crit jumps, scripted
# strafing, the sword while their shield is down, a lower shield against their axe). With the defaults below it is
# the guard slot decision for decision (tools/evo_parity.py checks that on recorded play). Parameters come from
# UHC_MELEE_PARAMS (a JSON object or a path to one) or `set_evo_params`. Name: "scripted-evo".
EVO_DEFAULTS = {
    "lead": 0.0,           # ticks to lead the seen body along its seen motion (as UHC_SLOT_LEAD)
    "swing_charge": -1.0,  # below 0: swing on the ready input, else swing at own charge >= this
    "axe_break": 0.0,      # above 0.5: an axe swing on a raised shield in front at any charge
    "guard_margin": 0.5,   # shield up inside reach + this (body distance), except the decision a swing lands
    "guard_swing": 0.0,    # shield only while their swing charge is at least this (0: always)
    "guard_axe": 1.0,      # below 0.5: no shield while their axe is out
    "close_dist": 2.5,     # forward key while the body is farther than this
    "sprint_dist": 3.0,    # sprint key while the body is farther than this
    "back_dist": 0.0,      # back key while the body is closer than this
    "step_charge": 0.0,    # forward only once our own charge is at least this
    "wtap": 0.0,           # above 0.5: forward and sprint released on a fresh landed hit, above 1.5: back key too
    "crit": 0.0,           # above 0.5: the slot owns the jump and jumps for crits
    "crit_lo": 0.55,       # crit jump window on own charge
    "crit_hi": 0.95,
    "crit_range": 3.6,     # crit jumps only inside this body distance
    "strafe": 0.0,         # below 0.5: the network strafes, 0.5 to 1.5: away from their aim, above 1.5: flip by time
    "strafe_sign": 1.0,    # which way the scripted strafe goes (sign)
    "strafe_period": 32.0, # ticks between flips for the timed strafe
    "sword": 0.0,          # above 0.5: the sword while their shield is down, the axe while it is up
    # melee gaps seen in live rounds: sprint hits 0.41 a round against Dominance's 3.13,
    # 0 sword hits in 187 shield disable windows.
    "sprint_in": 0.0,      # above 0.5: step into the swing with forward and sprint once our charge is sprint_charge
    "sprint_charge": 0.7,  # (with wtap the sprint is released on the hit and pressed fresh again: the sprint reset)
    "sword_window": 0.0,   # above 0.5: the sword while their shield is disabled (after our axe broke it), then the axe
    # the shield distance while they hold a bow or crossbow (below 0: the same as guard_margin). A shield raised
    # from 4.5 blocks slows the chase of a backing archer (the archer fell 10 to 20 points with guard_margin 1.5).
    "guard_margin_bow": -1.0,
}
EVO_PARAMS = dict(EVO_DEFAULTS)
# Who owns the jump between crit leaps: "hold" the slot keeps it at 0 inside crit range (as CMA-ES tuned it,
# lava_dropper fell to 44 because the bot could not jump up after it), "leap" the slot owns only the leap (the archer
# fell to 56 with 31 per cent timeouts), "level" (default) hold while they stand within a block of our height and
# leave the jump to the network and the climbing scripts when they are above or below. UHC_CRIT_JUMP=hold|leap|level.
CRIT_JUMP = os.environ.get("UHC_CRIT_JUMP", "level").strip() or "level"
if os.environ.get("UHC_CRIT_LEAP_ONLY", "") == "0":
    CRIT_JUMP = "hold"
THEIR_AIM_OFFSET = 56
ROUND_CLOCK = 67
THEIR_CROSSBOW = 50
THEIR_BOW = 51


def set_evo_params(params: dict | None) -> dict:
    """Replace the evolvable slot's parameters (missing names keep their defaults) and its owned heads."""
    global EVO_PARAMS
    merged = dict(EVO_DEFAULTS)
    for key, value in (params or {}).items():
        if key not in EVO_DEFAULTS:
            raise ValueError(f"unknown melee parameter {key!r}")
        merged[key] = float(value)
    EVO_PARAMS = merged
    heads = MELEE_HEADS
    if merged["crit"] > 0.5:
        heads = heads + (A.JUMP,)
    if merged["strafe"] > 0.5:
        heads = heads + (A.STRAFE,)
    scripted_melee_evo.heads = heads
    return merged


def scripted_melee_evo(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The guard slot with every number a parameter (EVO_PARAMS)."""
    P = EVO_PARAMS
    rows = len(obs)
    out = np.zeros((rows, len(UHC_INTERFACE.nvec)), dtype=np.int64)
    out[:, A.YAW] = A.NEUTRAL_YAW
    out[:, A.PITCH] = A.NEUTRAL_PITCH
    if rows == 0:
        return out
    yaw_error = np.degrees(np.arctan2(obs[:, AIM_SIN], obs[:, AIM_COS]))
    pitch_error = obs[:, PITCH_ERROR] * PITCH_SCALE
    body = obs[:, BODY_DISTANCE] * BODY_SCALE
    predicted_hit = None
    if P["lead"] > 0.0:
        yaw_error, pitch_error, body, predicted_hit = _lead_target(obs, yaw_error, pitch_error, body, P["lead"])
    yaw_start = _head_start(A.YAW)
    pitch_start = _head_start(A.PITCH)
    out[:, A.YAW] = _closest_legal(
        A.SIM_YAW_STEP, -yaw_error, mask[:, yaw_start : yaw_start + _head_width(A.YAW)], A.NEUTRAL_YAW,
    )
    out[:, A.PITCH] = _closest_legal(
        A.SIM_PITCH_STEP, -pitch_error, mask[:, pitch_start : pitch_start + _head_width(A.PITCH)], A.NEUTRAL_PITCH,
    )
    on_body = obs[:, CROSSHAIR_IN_REACH] > 0.5 if predicted_hit is None else predicted_hit
    charge = obs[:, OWN_CHARGE]
    ready = obs[:, OWN_READY] > 0.5 if P["swing_charge"] < 0.0 else charge >= P["swing_charge"]
    landing = on_body & ready
    guarded = (obs[:, THEIR_SHIELD_FULL] > 0.5) & (obs[:, THEIR_FACING] > 0.0)
    weapon_start = _head_start(A.WEAPON)
    axe = int(A.WEAPON_ACTION[C.AXE])
    sword = int(A.WEAPON_ACTION[C.SWORD])
    holding_axe = mask[:, weapon_start + axe]
    landing = landing & ~(guarded & ~holding_axe)
    if P["axe_break"] > 0.5:
        landing = landing | (on_body & guarded & (obs[:, OWN_AXE] > 0.5))
    out[:, A.ATTACK] = np.where(landing, A.ATTACK_CLICK, 0)

    margin = np.full(rows, P["guard_margin"])
    if P["guard_margin_bow"] >= 0.0:
        bow = (obs[:, THEIR_BOW] > 0.5) | (obs[:, THEIR_CROSSBOW] > 0.5)
        margin = np.where(bow, P["guard_margin_bow"], margin)
    shield = (body <= C.ATTACK_REACH + margin) & ~landing
    if P["guard_swing"] > 0.0:
        shield = shield & (obs[:, THEIR_SWING_READY] >= P["guard_swing"])
    if P["guard_axe"] < 0.5:
        shield = shield & ~(obs[:, THEIR_AXE] > 0.5)
    out[:, A.USE] = np.where(shield, 1, 0)

    struck = obs[:, THEIR_HURT] >= HURT_FRESH
    forward = (body > P["close_dist"]) & (charge >= P["step_charge"])
    back = body < P["back_dist"]
    sprint = body > P["sprint_dist"]
    if P["wtap"] > 0.5:
        forward = forward & ~struck
        sprint = sprint & ~struck
        if P["wtap"] > 1.5:
            back = back | struck
    if P["sprint_in"] > 0.5:
        go = (body <= C.ATTACK_REACH + 0.6) & (charge >= P["sprint_charge"]) & ~struck
        forward = forward | go
        back = back & ~go
        sprint = sprint | go
    out[:, A.FORWARD] = np.select([back, forward], [A.KEY_BACK, A.KEY_FORWARD], A.NEUTRAL_FORWARD)
    out[:, A.SPRINT] = sprint.astype(np.int64)

    if P["crit"] > 0.5:
        leap = (body <= P["crit_range"]) & (obs[:, ON_GROUND] > 0.5) & (charge >= P["crit_lo"]) & (charge <= P["crit_hi"])
        # only the leap is the slot's: elsewhere the jump stays with the network and the scripts (-1, see _narrow).
        # Owning it on every decision in range cost lava_dropper 44 points (no jumping up after it).
        if CRIT_JUMP == "hold":
            rest = np.zeros(rows, dtype=np.int64)
        elif CRIT_JUMP == "leap":
            rest = np.full(rows, -1, dtype=np.int64)
        else:
            flat = obs[:, FLAT_DISTANCE] * FLAT_SCALE
            my_pitch = np.degrees(np.arcsin(np.clip(obs[:, OWN_PITCH_SIN], -1.0, 1.0)))
            rise = -flat * np.tan(np.radians(np.clip(my_pitch - obs[:, PITCH_ERROR] * PITCH_SCALE, -89.0, 89.0)))
            # their chest against our eye: about -0.72 on level ground, so a block up or down is past 0.3 or -1.7
            level = (rise > -1.7) & (rise < 0.3)
            rest = np.where(level, 0, -1).astype(np.int64)
        out[:, A.JUMP] = np.where(leap, 1, rest)
    if P["strafe"] > 0.5:
        if P["strafe"] <= 1.5:
            side = np.sign(obs[:, THEIR_AIM_OFFSET])
            side = np.where(side == 0, 1.0, side) * np.sign(P["strafe_sign"] or 1.0)
        else:
            t = obs[:, ROUND_CLOCK] * 1200.0
            side = np.where((t // max(P["strafe_period"], 2.0)) % 2 == 0, 1.0, -1.0) * np.sign(P["strafe_sign"] or 1.0)
        out[:, A.STRAFE] = np.where(side > 0, A.KEY_RIGHT, A.KEY_LEFT)

    out[:, A.WEAPON] = np.where(mask[:, weapon_start + axe], axe, A.WEAPON_KEEP)
    if P["sword"] > 0.5:
        up = (obs[:, THEIR_SHIELD_FULL] > 0.5) & (obs[:, THEIR_FACING] > 0.0)
        out[:, A.WEAPON] = np.where(~up & mask[:, weapon_start + sword], sword, out[:, A.WEAPON])
    if P["sword_window"] > 0.5:
        broken = obs[:, THEIR_SHIELD_COOLDOWN] > 0
        out[:, A.WEAPON] = np.where(broken & mask[:, weapon_start + sword], sword, out[:, A.WEAPON])
    return out


MELEE_HEADS = (A.YAW, A.PITCH, A.ATTACK, A.WEAPON, A.SPRINT, A.FORWARD, A.USE)
scripted_melee_evo.heads = MELEE_HEADS
_evo_env = os.environ.get("UHC_MELEE_PARAMS", "").strip()
if _evo_env:
    import json as _json

    _text = open(_evo_env).read() if not _evo_env.startswith("{") else _evo_env
    _loaded = _json.loads(_text)
    set_evo_params(_loaded.get("params", _loaded) if isinstance(_loaded, dict) else None)
scripted_melee.heads = MELEE_HEADS
scripted_melee_react.heads = MELEE_HEADS
scripted_melee_guard.heads = MELEE_HEADS
scripted_melee_sprintguard.heads = MELEE_HEADS
scripted_melee_crit.heads = MELEE_HEADS + (A.JUMP,)
scripted_melee_nojump.heads = MELEE_HEADS + (A.JUMP,)
scripted_melee_edge.heads = MELEE_HEADS
scripted_melee_edge_noshield.heads = MELEE_HEADS


def scripted_rod(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Aim at the body, cast the hook, and reel when it lands on them.

    MEASURED WORSE THAN AN EMPTY SLOT. It is kept so the next person does not write it again, and it is not
    installed anywhere by default. Over 125 rounds a cell against the 6 rungs that use their kit, filling the
    rod slot with this took the mean decided win rate from 39.1 to 30.4, clearly worse on 3 of them: the kit
    fighter 40.9 to 28.3, the pearl runner 43.5 to 32.2, the web trapper 42.0 to 28.1.

    2 reasons, and the second is the one that matters. The hook lands on the body on 0.13 per cent of
    decisions, which is never, because a hook is a projectile with its own speed and gravity and this aims
    straight at the chest with no lead and no elevation. And the slot owns the yaw, the pitch, the use key and
    the item head across 6 to 20 blocks, which is a quarter to a third of the fight, so the top network loses
    its aim and its whole kit for that long. The second cost is structural: even a hook that never missed
    would have to be worth more than a third of the fight's aim and items, and a pull is 0.1 of a velocity
    nudge. A slot narrow enough to be worth it would own the use key only while the hook is already on the
    body, and then it could never cast.

    The key has to be released between presses. The simulator fires an item on a change of the item input,
    so a held key casts once and never pulls, and input 74 is what the key did last decision.
    """
    rows = len(obs)
    out = np.zeros((rows, len(UHC_INTERFACE.nvec)), dtype=np.int64)
    out[:, A.YAW] = A.NEUTRAL_YAW
    out[:, A.PITCH] = A.NEUTRAL_PITCH
    if rows == 0:
        return out

    item_start = _head_start(ITEM_HEAD)
    legal = mask[:, item_start + I.ROD]
    out[:, ITEM_HEAD] = np.where(legal, I.ROD, I.NO_ITEM)

    yaw_error = np.degrees(np.arctan2(obs[:, AIM_SIN], obs[:, AIM_COS]))
    pitch_error = obs[:, PITCH_ERROR] * PITCH_SCALE
    yaw_start = _head_start(A.YAW)
    pitch_start = _head_start(A.PITCH)
    out[:, A.YAW] = _closest_legal(
        A.SIM_YAW_STEP, -yaw_error,
        mask[:, yaw_start : yaw_start + _head_width(A.YAW)], A.NEUTRAL_YAW,
    )
    out[:, A.PITCH] = _closest_legal(
        A.SIM_PITCH_STEP, -pitch_error,
        mask[:, pitch_start : pitch_start + _head_width(A.PITCH)], A.NEUTRAL_PITCH,
    )

    on_player = obs[:, HOOK_ON_PLAYER_INPUT] > 0.5
    hook_out = obs[:, HOOK_OUT_INPUT] > 0.5
    settled = (np.abs(yaw_error) <= ROD_AIM_YAW) & (np.abs(pitch_error) <= ROD_AIM_PITCH)
    wants = legal & (on_player | (~hook_out & settled))
    # Only on an edge, and only while the rod has something left in it.
    fresh = obs[:, USE_PREV_INPUT] <= 0.5
    alive = obs[:, ROD_LEFT_INPUT] > 0.0
    out[:, A.USE] = np.where(wants & fresh & alive, 1, 0)
    return out


ROD_HEADS = (A.YAW, A.PITCH, A.USE, ITEM_HEAD)
scripted_rod.heads = ROD_HEADS


SCRIPTED_ACTORS = {"melee": scripted_melee, "rod": scripted_rod}
# Named sources a run or a bench can ask for by name, so the 2 shield rules can be compared without
# either of them being the only one reachable.
# `scripted` is the melee controller alone, which is the only hand written slot that has measured better
# than an empty one. The rod is reachable by name for whoever wants to retry it, with the note above.
NAMED_ACTORS = {
    "scripted": {"melee": scripted_melee},
    "scripted-rod": {"rod": scripted_rod},
    "scripted-react": {"melee": scripted_melee_react},
    "scripted-guard": {"melee": scripted_melee_guard},
    "scripted-sprintguard": {"melee": scripted_melee_sprintguard},
    "scripted-crit": {"melee": scripted_melee_crit},
    "scripted-nojump": {"melee": scripted_melee_nojump},
    # The feet fix. It is a separate name rather than a change to `scripted` so the training already in
    # flight keeps the expert it started with, and so the two can be read side by side.
    "scripted-edge": {"melee": scripted_melee_edge},
    "scripted-edge-noshield": {"melee": scripted_melee_edge_noshield},
    # the guard slot with its numbers as parameters, see EVO_DEFAULTS.
    "scripted-evo": {"melee": scripted_melee_evo},
}


class UhcExpertSet:
    """The slots of one environment, and whichever experts are loaded into them."""

    def __init__(self, slots: tuple[UhcSlot, ...] = SLOTS, max_ticks: int = 2400):
        self.slots = tuple(slots)
        self.by_name = {slot.name: slot for slot in self.slots}
        self.max_ticks = max_ticks
        self.loaded: dict[str, Callable] = {}

    def install(self, loaded: dict[str, Callable]) -> None:
        for name in loaded:
            if name not in self.by_name:
                raise ValueError(f"unknown UHC expert slot {name!r}")
        self.loaded = dict(loaded)

    def load_from(self, paths: dict[str, str]) -> None:
        """Install saved networks by slot name.

        The name `scripted` loads the hand written controller for that slot instead of a file, so a
        run can be given a correct melee aim without a drill behind it and the 2 can be compared on
        the same footing.
        """
        loaded = {}
        for name, path in paths.items():
            source = str(path)
            if source in NAMED_ACTORS:
                actors = NAMED_ACTORS[source]
                if name not in actors:
                    raise ValueError(f"the {source!r} controller does not fill the {name!r} slot")
                loaded[name] = actors[name]
            else:
                loaded[name] = torch_actor(path)
        self.install(loaded)

    def filled(self) -> dict[str, bool]:
        return {slot.name: slot.name in self.loaded for slot in self.slots}

    def situations(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Which slot holds each row. Earlier slots win when situations overlap."""
        taken = np.zeros(len(obs), dtype=bool)
        out: dict[str, np.ndarray] = {}
        for slot in self.slots:
            here = ~taken & slot.active(obs)
            out[slot.name] = here
            taken |= here
        return out

    def constrain(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Narrow `mask` to each active expert's choice on the heads that expert owns."""
        if not self.loaded:
            return mask
        where = self.situations(obs)
        for slot in self.slots:
            act = self.loaded.get(slot.name)
            here = where[slot.name]
            if act is None or not here.any():
                continue
            rows = np.flatnonzero(here)
            chosen = act(obs[rows], mask[rows])
            # An actor may own a different set of heads from its slot's default. A controller that fills
            # fewer heads must say so, because every head it does not fill comes back as 0 and the slot
            # would narrow that head to 0 with probability one. That is how the plain melee controller
            # silently became a no jump controller when the jump was added to the slot for a variant.
            for head in getattr(act, "heads", slot.heads):
                # All rows of the head at once, where it was one Python pass per row. The rows are
                # distinct and each touches only its own row, so the order never mattered.
                _narrow(mask, rows, _head_start(head), _head_width(head), np.asarray(chosen[:, head], dtype=np.int64))
        return mask


def _narrow(mask: np.ndarray, rows: np.ndarray, start: int, width: int, choice: np.ndarray, legal=None) -> None:
    """On each row whose choice `legal` (the mask itself when None) allows, leave only that choice of the head.

    The same as, per row, `if legal[row, start + choice]: mask[row, start:start + width] = False` and then
    `mask[row, start + choice] = True`, for distinct rows, with every check read before any write, as the loop read
    each row's check before writing that row (and no row writes another's)."""
    if len(rows) == 0:
        return
    #: a negative choice leaves that row's head alone (the evolvable slot's crit jump owns the
    # jump only on the decisions it leaps, so the network and the climbing scripts keep it otherwise).
    keep = choice >= 0
    if not keep.all():
        rows, choice = rows[keep], choice[keep]
        if len(rows) == 0:
            return
    legal = mask if legal is None else legal
    ok = legal[rows, start + choice].astype(bool)
    if not ok.any():
        return
    rows, choice = rows[ok], choice[ok]
    mask[rows, start : start + width] = False
    mask[rows, start + choice] = True


def _head_start(head: int) -> int:
    """Where a head begins in a UHC mask, which has the item head after the shared ones."""
    if head == ITEM_HEAD:
        return int(np.sum(UHC_INTERFACE.nvec[:-1]))
    return int(A.HEAD_OFFSETS[head])


def _head_width(head: int) -> int:
    if head == ITEM_HEAD:
        return int(UHC_INTERFACE.nvec[-1])
    return int(A.NVEC[head])


class UhcLayeredInterface(UhcInterface):
    """The UHC interface with expert slots and then the scripts applied to its masks.

    Order matters and it is deliberate. The slots act first, because they own the fight. The
    scripts act last, because a bucket under a fall or a bite at 4 health beats whatever a fight
    expert wanted to do with that hand.
    """

    def __init__(self, experts: UhcExpertSet | None = None,
                 scripts: tuple[Script, ...] = SCRIPTS, max_ticks: int = 2400, history: int = 0):
        super().__init__(history=history)
        self.experts = experts if experts is not None else UhcExpertSet(max_ticks=max_ticks)
        self.scripts = scripts
        self.max_ticks = max_ticks

    # The env may hand `masks` the observation it just built for this state (env.ArenaVecEnv._remembered_obs).
    reuses_obs = True

    def masks(self, sim, seat: int, allowed_weapons=None, rows=None, obs=None) -> np.ndarray:
        """The masks of one seat. `obs`, when given, is this seat's clipped observation of every arena in the
        current state, which the env already built, so the expert slots read it instead of building it again."""
        mask = super().masks(sim, seat, allowed_weapons, rows)
        # Before the slots narrow anything, kept so a script can win a head a slot already took (SCRIPTS_WIN)
        legal = mask.copy() if SCRIPTS_WIN else mask
        if self.experts.loaded:
            if obs is None or rows is not None:
                obs = np.clip(self.observe(sim, seat, self.max_ticks, rows), -5.0, 5.0)
            mask = self.experts.constrain(obs, mask)
        item_start = _head_start(ITEM_HEAD)
        item_width = _head_width(ITEM_HEAD)
        if ITEMS_SCRIPTED_ONLY:
            # the network keeps its hand on the weapon, where an expert left the item head open
            free = mask[:, item_start : item_start + item_width].sum(axis=1) > 1
            mask[free, item_start + 1 : item_start + item_width] = False
        if not self.scripts:
            return mask
        picked = np.arange(sim.n) if rows is None else np.asarray(rows)
        keep = reserve_water(sim, seat)  # UHC_WATER_RESERVE: the last water bucket waits for lava
        if keep.any():
            spare = keep[picked] & (mask[:, item_start : item_start + item_width].sum(axis=1) > 1)
            mask[spare, item_start + I.WATER_BUCKET] = False
        held, codes, heads = claims(sim, seat, self.scripts)
        if not held.any():
            return mask
        # Every held row at once, head by head, where it was one Python pass per row. Rows are distinct,
        # a row only reads and writes its own entries, and the heads use separate columns, so the result is the
        # loop's. A row whose item press is not legal is skipped whole, as the loop's `continue` did.
        at = np.flatnonzero(held[picked])
        code = np.asarray(codes[picked[at]], dtype=np.int64)
        item = code >= 0  # code -1 (uhc_scripts FACE) holds the look only and leaves the item head alone
        item_ok = np.ones(len(at), dtype=bool)
        item_ok[item] = legal[at[item], item_start + code[item]]
        at, code, item = at[item_ok], code[item_ok], item[item_ok]
        if item.any():
            take = at[item]
            mask[take, item_start : item_start + item_width] = False
            mask[take, item_start + code[item]] = True
        for head, choices in heads.items():
            choice = np.asarray(choices[picked[at]], dtype=np.int64)
            chosen = choice >= 0
            _narrow(mask, at[chosen], _head_start(head), _head_width(head), choice[chosen], legal)
        return mask


def report(experts: UhcExpertSet) -> dict:
    """What each slot is for and whether it is filled, for a one line check."""
    return {
        slot.name: {
            "heads": [int(h) for h in slot.heads],
            "filled": slot.name in experts.loaded,
            "note": slot.note,
        }
        for slot in experts.slots
    }
