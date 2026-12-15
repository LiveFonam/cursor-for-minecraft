"""Side by side probes for the new mechanics (combatsim/terrain.py), one scripted bot alone in both worlds, as the tool
does for mob fights (probes.py). simterrain.py runs and diffs them, bridge/simterrain.js plays them on the server,
bridge/probes_terrain.js is this file line for line in JavaScript.

Every script is a tiny controller: each 100 ms step it reads the bot's own position, yaw, ground flag and health (the
same numbers in both worlds) and returns the 11 number action bridge/probe_client.js act() and world.py client_act()
decode, plus an extra command, None or (kind, spot): ("place", spot) puts a cobblestone block at one of the 9 spots of
terrain.py, ("water", spot) empties the water bucket there. The layouts are fixed block lists both worlds build before
the round, in arena block coordinates (the real side adds the arena's x).

  step       a 1 block step ahead: the walker stops against it, then holds jump and climbs it (ticks 60 on)
  step_z     the same wall along x with the walker going plus z
  slab       a slab ahead: climbed without a jump
  hole       a 2 by 2 hole, 1 deep, ahead: the walker drops in, walks against its wall, jumps out
  fall4, fall8, fall12   walks off a cobblestone tower that high onto the floor (no damage, 5, 9)
  clutch     the fall12 tower with a water bucket: water goes under the feet within reach of the floor
  pool       a 5 by 5 pool of water sources 1 deep ahead, the bot sprints through it
  lava       a lava source in a 1 deep hole ahead, the bot walks in, stands 2 s once in, walks and jumps out
  fire       a fire block ahead on the floor, the bot walks in, stands 20 ticks, walks out
  place8     standing still, a block at spots 0 to 7 every 5 ticks, then a jump and a block under the feet
  lava_bucket  a lava bucket emptied on the east spot, the bot backs off 3 blocks while it spreads
"""

import math

SCRIPTS = ("step", "step_z", "slab", "hole", "fall4", "fall8", "fall12", "clutch", "pool", "lava", "fire", "place8", "lava_bucket")
TICKS = 300
STEPS = TICKS // 2
# The arena the real side builds for these: walls and a ceiling at CEILING (fall12 needs 112 plus the player)
CEILING = 118
FLOOR = 100
TOWER = {"fall4": 4, "fall8": 8, "fall12": 12, "clutch": 12}
EAST_YAW = -math.pi / 2  # looks toward plus x (mineflayer: yaw 0 is minus z)

# Fixed layouts, (kind, x, y, z, w, d, h) as terrain.Terrain.build reads them: "step" and "slab" blocks, "hole"
# removes the floor, "water" and "lava" put sources, "fire" a fire block. The start spot and yaw per script
LAYOUTS = {
    "step": [("step", 3, FLOOR, -2, 1, 5, 1)],
    "step_z": [("step", -2, FLOOR, 3, 5, 1, 1)],
    "slab": [("slab", 3, FLOOR, -2, 1, 5, 1)],
    "hole": [("hole", 3, FLOOR - 1, -1, 2, 2, 1)],
    "pool": [("hole", 3, FLOOR - 1, -2, 5, 5, 1), ("water", 3, FLOOR - 1, -2, 5, 5, 1)],
    "lava": [("hole", 3, FLOOR - 1, 0, 1, 1, 1), ("lava", 3, FLOOR - 1, 0, 1, 1, 1)],
    "fire": [("fire", 6, FLOOR, 0, 1, 1, 1)],  # where the walker stands from step 15 to 35
    "place8": [],
    "lava_bucket": [],
}
for name, h in TOWER.items():
    LAYOUTS[name] = [("step", -1, FLOOR, -1, 3, 3, h)]  # a 3 by 3 tower, its top at FLOOR + h
START = {s: ((0.5, 0.5), EAST_YAW) for s in SCRIPTS}
for name, h in TOWER.items():
    START[name] = ((0.5, 0.5), EAST_YAW)  # the runner lifts the bot onto the tower: y FLOOR + h
START["place8"] = ((0.5, 0.5), EAST_YAW)
START["step_z"] = ((0.5, 0.5), math.pi)  # looks toward plus z: the same wall turned 90 degrees
START["lava_bucket"] = ((0.5, 0.5), EAST_YAW)
KIT = {"place8": dict(blocks=64), "clutch": dict(water=1), "lava_bucket": dict(lava=1)}
CLUTCH_Y = FLOOR + 2.8  # the floor's top is within the 4.5 block reach of the eye from here down


def start_y(script):
    return FLOOR + TOWER.get(script, 0)


def new_state():
    return {"n": 0, "placed": 0, "done": False, "in_at": -1}


def act(script, st, x, y, z, yaw, ground, hp):
    """One step of a script. Returns (action, extra) with extra None, ("place", spot) or ("water", spot) or
    ("lava", spot)."""
    n = st["n"]
    st["n"] = n + 1
    a = [0, 0, 0, 0, 6, 5, 0, 0, 1 if n == 0 else 0, 0, 0]
    extra = None
    if script in ("step", "step_z", "slab"):
        a[0] = 1
        if script != "slab" and n >= 30:
            a[3] = 1
    elif script == "hole":
        a[0] = 1
        if n >= 40:
            a[3] = 1
    elif script in ("fall4", "fall8", "fall12"):
        a[0] = 1 if n < 15 else 0  # 1.5 s of walking takes it off the 3 wide top
    elif script == "clutch":
        a[0] = 1 if n < 15 else 0
        if not st["done"] and not ground and y < CLUTCH_Y:
            extra = ("water", 8)
            st["done"] = True
    elif script == "pool":
        a[0] = 1
        a[2] = 1
    elif script == "lava":
        if st["in_at"] < 0 and y < FLOOR - 0.05:
            st["in_at"] = n  # in the hole
        if st["in_at"] < 0:
            a[0] = 1  # walks in (the hole starts 2.2 blocks ahead)
        elif n < st["in_at"] + 20:
            a[0] = 0  # stands in the lava 2 s
        else:
            a[0] = 1
            a[3] = 1  # walks and jumps out toward plus x
    elif script == "fire":
        a[0] = 1 if (n < 15 or n >= 35) else 0
    elif script == "place8":
        if n % 5 == 0 and st["placed"] < 8:
            extra = ("place", st["placed"])
            st["placed"] += 1
        elif st["placed"] >= 8 and not st["done"]:
            a[3] = 1  # jumps, and places under the feet once above the block it stood on
            if not ground and y >= FLOOR + 1.0:
                extra = ("place", 8)
                st["done"] = True
    elif script == "lava_bucket":
        if n == 5:
            extra = ("lava", 0)
        elif 5 < n <= 20:
            a[0] = 2  # backs off 3 blocks, the lava reaches 3 blocks from its source
    else:
        raise ValueError(f"no script {script}")
    return a, extra
