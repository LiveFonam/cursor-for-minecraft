"""5 scripted bots that act the same in the simulator and in real Minecraft, so the two worlds can be diffed tick by tick
(simreal.py runs and compares them, bridge/simreal.js plays them on the server).

Each script is a tiny controller. Every 100 ms step it reads only the bot's position and yaw and the mob's position (the
same 4 numbers in both worlds) and returns the 11 number action bridge/probe_client.js act() and world.py client_act()
both decode. bridge/probes.js is a line for line copy in JavaScript, and combatsim/probetest.py checks the two agree.

  still       stands with the axe and faces the mob
  backwards   walks backwards in a straight line, never turning, from 4 blocks in front of the mob
  circle      strafes left around the mob, keeping 2.7 to 3.3 blocks
  shield      holds the shield up, drops it for one step and swings when the axe is charged and the mob is in reach
  sprint_hit  sprints in, hits on a full charge, backs off for 1 s, again
"""

import math

from .constants import YAW_STEPS

SCRIPTS = ("still", "backwards", "circle", "shield", "sprint_hit")
MOBS = ("apex", "gad")
TICKS = 300  # 15 s a round
STEPS = TICKS // 2
# Start spots relative to the arena center (the real side and world.py share the layout), bot first. Backwards starts
# near the west wall so it has 24 blocks of room behind it
START = {s: ((6.0, 0.0), (-6.0, 0.0)) for s in SCRIPTS}
START["backwards"] = ((-9.0, 0.0), (-13.0, 0.0))
TURN_IDS = list(range(14))  # the coarse turns, the fine ones only work beyond 9 blocks
CHARGE_STEPS = 10  # a full axe charge, 20 ticks
REACH_IN = 2.8
CIRCLE = (2.7, 3.3)
BACK_OFF_STEPS = 10


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def face_yaw(bx, bz, mx, mz):
    """The yaw that looks from the bot at the mob, Mineflayer's convention (0 looks toward -z)."""
    return math.atan2(-(mx - bx), -(mz - bz))


def turn_id(err):
    """The coarse yaw step closest to a turn of err radians, the first one on a tie."""
    best, best_gap = 6, None
    for i in TURN_IDS:
        gap = abs(wrap(err - math.radians(YAW_STEPS[i])))
        if best_gap is None or gap < best_gap:
            best, best_gap = i, gap
    return best


def new_state():
    return {"n": 0, "last": -100, "phase": "in", "until": 0, "lowered": False}


def act(script, st, bx, bz, yaw, mx, mz):
    """One step of a script. st is its state dict (new_state() at the start of a round), changed in place."""
    n = st["n"]
    st["n"] = n + 1
    d = math.hypot(mx - bx, mz - bz)
    turn = turn_id(wrap(face_yaw(bx, bz, mx, mz) - yaw))
    a = [0, 0, 0, 0, 6, 5, 0, 0, 1 if n == 0 else 0, 0, 0]
    ready = n - st["last"] >= CHARGE_STEPS
    if script == "still":
        a[4] = turn
    elif script == "backwards":
        a[0] = 2
    elif script == "circle":
        a[4] = turn
        a[1] = 1
        a[0] = 1 if d > CIRCLE[1] else (2 if d < CIRCLE[0] else 0)
    elif script == "shield":
        a[4] = turn
        if st["lowered"]:
            a[6] = 1
            st["last"] = n
            st["lowered"] = False
        elif ready and d < REACH_IN:
            st["lowered"] = True
        else:
            a[7] = 1
    elif script == "sprint_hit":
        a[4] = turn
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
    else:
        raise ValueError(f"no script {script}")
    return a
