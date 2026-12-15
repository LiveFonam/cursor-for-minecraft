"""Scripted player against player probes for the side by side tool: the same two scripted players fight in the simulator
(simreal_pvp.py) and on the real server (bridge/simreal_pvp.js), and the two worlds are diffed tick by tick.

Each script drives both players. Every 100 ms step a side reads its own position (x, y, z) and yaw and the other
player's position as its client sees it (the same 8 numbers in both worlds) and returns the 11 number action that
bridge/probe_client.js act() and world.py client_act() both decode. bridge/probes_pvp.js is a line for line copy in
JavaScript and combatsim/probepvptest.py checks the two agree. Side 0 is A, the one that attacks or shoots. Side 1 is B,
the target.

  sprint_hit    A sprints in, hits on a full axe charge and backs off for 1 s. B stands still
  crit          A walks in, jumps and hits on the way down (a critical hit). B stands still
  sprint_reset  A hits on every full charge while sprinting, lets go of forward for one step after each hit (the
                sprint reset) and keeps about 2 blocks away. B stands still
  shield_axe    A as in sprint_hit. B holds the shield up facing A, so the axe disables it
  sword         A walks in with the sword and hits on every full charge, never sprinting, on the ground (the sweep
                conditions). B stands still
  bow_still, bow_walk, bow_strafe, bow_shield    A shoots fully drawn bow arrows at B's chest from 14 blocks. B
                stands still, walks toward A and back, strafes left and right, or holds the shield up facing A
  xbow_still, xbow_strafe, xbow_shield           the same with the crossbow (loaded while holding use, fired on the
                next press)
"""

import math

from .constants import PITCH_STEPS
from .probes import face_yaw, turn_id, wrap

SCRIPTS = ("sprint_hit", "crit", "sprint_reset", "shield_axe", "sword",
           "bow_still", "bow_walk", "bow_strafe", "bow_shield", "xbow_still", "xbow_strafe", "xbow_shield",
           "rod_pull", "rod_miss")
MELEE = SCRIPTS[:5]
RANGED = SCRIPTS[5:12]
# The fishing rod: A casts at step 2 and reels at step 12, B stands still. In rod_pull B is 5 blocks away and gets
# hooked, in rod_miss 12 blocks away and the hook lands on the floor first. The cast and the reel go through st["extra"]
# = "rod", which simreal_pvp.py and bridge/simreal_pvp.js read after act().
ROD = SCRIPTS[12:]
ROD_CAST_STEP = 2
ROD_REEL_STEP = 12
TICKS = 300  # 15 s a round
STEPS = TICKS // 2
# Start spots relative to the arena centre, A first: 12 blocks apart for melee, 14 for arrows
START = {s: ((6.0, 0.0), (-6.0, 0.0)) for s in MELEE}
START.update({s: ((7.0, 0.0), (-7.0, 0.0)) for s in RANGED})
START["rod_pull"] = ((2.5, 0.0), (-2.5, 0.0))
START["rod_miss"] = ((6.0, 0.0), (-6.0, 0.0))
FLOOR = 100.0  # feet on the arena floor in both worlds
CHARGE_STEPS = 10  # a full axe charge, 20 ticks
SWORD_CHARGE_STEPS = 7  # a full sword charge is 12.5 ticks
REACH_IN = 2.8
NEAR = 2.0  # sprint_reset and sword step back inside this
BACK_OFF_STEPS = 10
DRAW_STEPS = 11  # 22 ticks of bow draw, full power from 20
LOAD_STEPS = 14  # 28 ticks of crossbow charge, loaded at 25
WAIT_STEPS = 8  # after a shot
WALK_STEPS = 20  # B walks toward A for 2 s, then back for 2 s
STRAFE_STEPS = 15  # B strafes left for 1.5 s, then right
SHOTS = 6  # the kit's arrows
PITCH_IDS = list(range(11))  # the coarse pitch steps
EYE = 1.62
CHEST = 0.9  # where the crit script aims on B, so a jumping A looks down at the box instead of over it
AIM_AT = 1.2  # where the bow and crossbow scripts look on B: the middle of the box, seen from the eye


def weapon_slot(script):
    """The hotbar action A selects at step 0 (the bot client slot action: 1 axe, 2 sword, 3 crossbow, 4 bow)."""
    if script == "sword":
        return 2
    if script.startswith("bow"):
        return 4
    if script.startswith("xbow"):
        return 3
    return 1


def pitch_id(err):
    """The coarse pitch step closest to a turn of err radians, the first one on a tie."""
    best, best_gap = 5, None
    for i in PITCH_IDS:
        gap = abs(err - math.radians(PITCH_STEPS[i]))
        if best_gap is None or gap < best_gap:
            best, best_gap = i, gap
    return best


def new_state():
    return {"n": 0, "last": -100, "phase": "in", "until": 0, "py": 0.0, "jumped": False, "shots": 0}


def shooting(bow, st, n, a):
    """A's bow or crossbow cycle. The bow: hold use for DRAW_STEPS, let go (the shot), wait. The crossbow: hold use for
    LOAD_STEPS (it loads at 25 ticks while held), let go, press once more (the shot), wait. Step 0 selects the weapon, so
    the aim and the first draw start at step 1. Nothing after the kit's arrows are gone."""
    if n == 0 or st["shots"] >= SHOTS:
        return
    if st["phase"] == "in":
        st["phase"], st["until"] = "hold", n + (DRAW_STEPS if bow else LOAD_STEPS)
    ph = st["phase"]
    if ph == "hold":
        a[7] = 1
        if n + 1 >= st["until"]:
            st["phase"] = "release"
    elif ph == "release":
        if bow:
            st["shots"] += 1
            st["phase"], st["until"] = "wait", n + WAIT_STEPS
        else:
            st["phase"] = "fire"
    elif ph == "fire":
        a[7] = 1
        st["shots"] += 1
        st["phase"], st["until"] = "wait", n + WAIT_STEPS
    elif ph == "wait" and n >= st["until"]:
        a[7] = 1
        st["phase"], st["until"] = "hold", n + (DRAW_STEPS if bow else LOAD_STEPS)


def target_act(script, n, a):
    """B: faces A (the turn is already in a), and holds the shield, walks or strafes where the script says."""
    if script in ("shield_axe", "bow_shield", "xbow_shield"):
        a[7] = 1
    elif script == "bow_walk":
        a[0] = 1 if (n // WALK_STEPS) % 2 == 0 else 2
    elif script in ("bow_strafe", "xbow_strafe"):
        a[1] = 1 if (n // STRAFE_STEPS) % 2 == 0 else 2
    return a


def act(script, side, st, x, y, z, yaw, pitch, ox, oy, oz):
    """One step of a script for one side. st is that side's state dict (new_state() at the start of a round), changed
    in place. (x, y, z, yaw, pitch) is the side's own client position and look, (ox, oy, oz) the other player as this
    client sees it."""
    n = st["n"]
    st["n"] = n + 1
    d = math.hypot(ox - x, oz - z)
    a = [0, 0, 0, 0, 6, 5, 0, 0, 0, 0, 0]
    a[4] = turn_id(wrap(face_yaw(x, z, ox, oz) - yaw))
    if n == 0:
        a[8] = weapon_slot(script) if side == 0 else 1
    if side == 1:
        return target_act(script, n, a)
    ready = n - st["last"] >= (SWORD_CHARGE_STEPS if script == "sword" else CHARGE_STEPS)
    if script in ("sprint_hit", "shield_axe"):
        if st["phase"] == "out" and n >= st["until"]:
            st["phase"] = "in"
        if st["phase"] == "in":
            a[0] = 1
            a[2] = 1
            if ready and d < REACH_IN:
                a[6] = 1
                st["last"] = n
                st["phase"] = "out"
                st["until"] = n + BACK_OFF_STEPS
        else:
            a[0] = 2
    elif script == "crit":
        a[5] = pitch_id(math.atan2(oy + CHEST - (y + EYE), d) - pitch)
        if st["jumped"]:
            falling = y < st["py"]
            st["py"] = y
            if falling and y > FLOOR + 0.3:
                a[6] = 1
                st["last"] = n
                st["jumped"] = False
            elif y <= FLOOR + 1e-6:
                st["jumped"] = False
        elif d > 2.6:
            a[0] = 1
        elif ready and d < REACH_IN:
            a[3] = 1
            st["jumped"] = True
            st["py"] = y
    elif script == "sprint_reset":
        if st["phase"] == "tap":
            st["phase"] = "in"
        else:
            if d < NEAR:
                a[0] = 2
            else:
                a[0] = 1
                a[2] = 1
            if ready and NEAR <= d < REACH_IN:
                a[6] = 1
                st["last"] = n
                st["phase"] = "tap"
    elif script == "sword":
        if d > 2.6:
            a[0] = 1
        elif d < NEAR:
            a[0] = 2
        if ready and d < REACH_IN:
            a[6] = 1
            st["last"] = n
    elif script in RANGED:
        a[5] = pitch_id(math.atan2(oy + AIM_AT - (y + EYE), d) - pitch)
        shooting(script.startswith("bow"), st, n, a)
    elif script in ROD:
        if n in (ROD_CAST_STEP, ROD_REEL_STEP):
            st["extra"] = "rod"
    else:
        raise ValueError(f"no script {script}")
    return a
