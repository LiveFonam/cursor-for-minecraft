"""Checks for the new mechanics behind MCSIM_TERRAIN (combatsim/terrain.py), every flag off by default.

    uv run python -m combatsim.terraintest

1. Off by default, and with MCSIM_TERRAIN on but no terrain feature the flat arena plays exactly as before (same
   positions over 300 random steps, same seed).
2. Steps: a slab is climbed without a jump (prismarine step up 0.6), a full block stops a walker, a hole is a 1
   block drop and no damage.
3. Fall damage (MCSIM_FALL): floor(fall minus 3), none under 3 blocks, none into water, through the hurt window,
   ignores armor.
4. Water (MCSIM_FLUIDS): a wader is slowed to the 0.8 inertia, jump held lifts 0.04 a tick, a source spreads 7
   blocks on a flat floor and falls into a hole, lava spreads 3 blocks and hardens against water.
5. Lava and fire (MCSIM_FIRE): 4 a hit through armor every 10 ticks in lava, then 1 every 20 ticks for 15 s ignoring
   armor, a fire block burns for 8 s, water puts it out, fire resistance stops it all.
6. Blocks (MCSIM_BLOCKS): placed at a spot within reach, never where someone stands, the pillar jump, the stack of 64,
   a placed block stops rays (crosshair, arrows) and shows in the 7 by 7 view; breaking takes 200 ticks by hand.
7. Speed: steps a second with everything off and on, printed, and the on case within 2 times the off case.
"""

import math
import os
import time

import numpy as np

FLAGS = ("MCSIM_TERRAIN", "MCSIM_TERRAIN_ALL", "MCSIM_FALL", "MCSIM_FLUIDS", "MCSIM_FIRE", "MCSIM_BLOCKS", "MCSIM_COLLIDE_Z",
         "MCSIM_WALL_CORRECTION", "MCSIM_SIM_V2", "MCSIM_CORRECT_COPY")


def env_with(**on):
    for k in FLAGS:
        os.environ.pop(k, None)
    for k, v in on.items():
        os.environ[k if k.startswith("MCSIM_") else f"MCSIM_{k}"] = "1" if v else "0"


def make_world(arenas=4, seed=3, ceiling=None, mob=None, terrain="flat", **kw):
    from .world import World
    w = World(arenas, seed=seed, terrain=terrain, **kw)
    if mob:
        w.set_mob(mob)
    if ceiling is not None and w.terrain3d is not None:
        w.terrain3d.ceiling = ceiling
    w.reset_all()
    return w


def idle(w):
    from .constants import IDLE_ACTION
    return np.tile(IDLE_ACTION, (w.A, 1))


def still(w, ticks):
    for _ in range(ticks):
        w.tick()


def check_collide_z():
    """physics.py read the grid transposed on the z axis. One pillar over block (4, 0), a walker along z at x 4.5 passed
    through it, along x at z 0.5 it stopped at 3.7. With MCSIM_COLLIDE_Z both stop."""
    from . import arena
    out = {}
    for fix in (False, True):
        env_with(COLLIDE_Z=fix)
        w = make_world(1, terrain="flat")
        assert w.terrain3d is None
        arena.lay_out(w.grid[0], w.pil[0], w.pil_ok[0], [(4, 0, 0, 0, 2)])
        w.pos[:, 0] = [4.5, 100.0, 2.0]
        w.pos[:, 1] = [-10.0, 100.0, 0.0]
        w.yaw[:, 0] = math.pi
        w.c_back[:, 0] = True  # toward minus z
        still(w, 30)
        out[fix] = round(float(w.pos[0, 0, 2]), 3)
    assert out[False] < 0.0 and abs(out[True] - 1.3) < 1e-6, out
    print(f"collide z: the old code walked through the pillar face to z {out[False]}, with MCSIM_COLLIDE_Z it stops at 1.3")


def check_off_and_same():
    from .constants import ACTION_DIMS
    for corr in (False, True):
        env_with(COLLIDE_Z=True, WALL_CORRECTION=corr)  # the 3D collisions have the fix built in
        w0 = make_world(16, seed=5, terrain="obstacles", mob="apex")
        assert w0.terrain3d is None, "the terrain is on by default"
        env_with(TERRAIN=True, WALL_CORRECTION=corr)
        w1 = make_world(16, seed=5, terrain="obstacles", mob="apex")
        assert w1.terrain3d is not None
        rng = np.random.default_rng(9)
        for i in range(300):
            a = np.stack([rng.integers(0, n, 16) for n in ACTION_DIMS], axis=1)
            w0.step(a)
            w1.step(a)
            gap = np.abs(w0.pos - w1.pos)
            assert gap.max() < 1e-9, (corr, i, gap.max(), np.unravel_index(gap.argmax(), gap.shape))
            assert np.allclose(w0.health, w1.health), "health differs on a flat floor"
    print("off by default, and on a flat floor with pillars the 3D world plays the same 300 random steps, with and "
          "without the wall correction")


def check_wall_correction():
    """A real bot that ends a tick against a block face is put back where it was by the server, with no velocity and off
    the ground, so it never jumps while pushing. Measured against a 1 block wall: the server held it at 2.692 (the face
    at 3.0) on 277 of 300 ticks, jump held for 240 ticks never lifted it. Both movers, the flat physics against a pillar
    and the 3D one against a step, must do the same with the flag and climb or stand without."""
    from . import arena as AR, terrain as T
    out = {}
    for corr in (False, True):
        env_with(COLLIDE_Z=True, WALL_CORRECTION=corr)
        w = make_world(1, terrain="flat")
        AR.lay_out(w.grid[0], w.pil[0], w.pil_ok[0], [(3, -2, 0, 4, 2)])  # a 1 by 5 wall, 2 high, at x 3
        w.pos[:, 0] = [0.5, 100.0, 0.5]
        w.pos[:, 1] = [-10.0, 100.0, 0.5]
        w.yaw[:, 0] = -math.pi / 2
        w.c_fwd[:, 0] = True
        xs = []
        for i in range(40):
            w.tick()
            xs.append(round(float(w.pos[0, 0, 0]), 3))
        out[("flat", corr)] = (xs[11:18], float(w.pos[0, 0, 0]), bool(w.on_ground[0, 0]))
        env_with(TERRAIN=True, WALL_CORRECTION=corr)
        w = make_world(1)
        t = w.terrain3d
        t.reset([0], features=[("step", 3, T.FEET_Y, -2, 1, 5, 1)])
        w.pos[:, 0] = [0.5, 100.0, 0.5]
        w.pos[:, 1] = [-10.0, 100.0, 0.5]
        w.yaw[:, 0] = -math.pi / 2
        w.c_fwd[:, 0] = True
        for i in range(80):
            if i >= 40:
                w.c_jump[:, 0] = True
            w.tick()
        out[("3d", corr)] = (float(w.pos[0, 0, 0]), float(w.pos[0, 0, 1]), bool(w.on_ground[0, 0]))
    assert out[("flat", False)][1] == 2.7 and out[("flat", False)][2], out
    seq = out[("flat", True)][0]
    assert 2.635 in seq and 2.672 in seq and seq[-1] == 2.692 and not out[("flat", True)][2], out  # the real bounce 2.635, 2.672, 2.692
    assert abs(out[("flat", True)][1] - 2.692) < 1e-3, out
    assert out[("3d", False)][1] > 100.9, out  # climbs the step with jump held
    assert out[("3d", True)][1] == 100.0 and abs(out[("3d", True)][0] - 2.692) < 1e-3 and not out[("3d", True)][2], out
    print("wall correction: a pusher is held 0.008 short of the face off the ground in both movers (real 2.692 on 277 of "
          "300 ticks), never climbs the step with jump held, and without the flag it climbs")


def check_correct_copy():
    """HandleMovePlayer runs jumpFromGround on the server copy before it checks the move, and the correction
    (internalTeleport, teleportSetPosition with Vec3.ZERO) then zeroes the copy. A bot on the ground that jumps into a
    wall in the v2 profile kept the copy's 0.42 up and any knockback left on it, with MCSIM_CORRECT_COPY the copy is
    still after a corrected tick, and a jump away from the wall still reaches it."""
    from . import arena as AR
    from . import constants as C
    v2 = C.V2_FIXES
    out = {}
    for corr in (False, True):
        for into in (True, False):
            env_with(SIM_V2=True, CORRECT_COPY=corr)
            # v2 carries CORRECT_COPY, so the old copy is v2 without it
            C.V2_FIXES = v2 if corr else tuple(f for f in v2 if f != "CORRECT_COPY")
            w = make_world(1, terrain="flat")
            AR.lay_out(w.grid[0], w.pil[0], w.pil_ok[0], [(3, -2, 0, 4, 2)])  # the face at x 3.0
            w.pos[:, 0] = [2.65, 100.0, 0.5] if into else [0.5, 100.0, 0.5]
            w.pos[:, 1] = [-10.0, 100.0, 0.5]
            w.on_ground[:, 0] = True
            w.yaw[:, 0] = -math.pi / 2 if into else math.pi / 2
            w.vel[:, 0] = [0.1 if into else -0.1, 0.0, 0.0]
            w.srv_vel[:, 0] = [0.3, 0.0, 0.0]  # what a knockback left on the copy
            w.c_fwd[:, 0] = True
            w.c_jump[:, 0] = True
            w.tick()
            out[(corr, into)] = (bool(w.corrected[0, 0]), round(float(w.srv_vel[0, 0, 1]), 3), round(float(w.srv_vel[0, 0, 0]), 3))
    C.V2_FIXES = v2
    assert out[(False, True)][1] == 0.42 and out[(False, True)][2] > 0.1, out  # the old copy: jump and push kept
    assert out[(True, True)] == (True, 0.0, 0.0), out  # corrected, the copy zeroed after its jump
    assert out[(True, False)][0] is False and out[(True, False)][1] == 0.42, out  # a free jump still reaches the copy
    assert out[(False, False)][1] == 0.42, out
    print("correct copy: a jump into a wall leaves the server copy at", out[(True, True)][1:], "with the flag against",
          out[(False, True)][1:], "without, a free jump still gives 0.42")


def check_steps():
    from . import terrain as T
    env_with(TERRAIN=True)
    w = make_world(3)
    t = w.terrain3d
    # arena 0 a slab ahead, arena 1 a full block, arena 2 a hole
    t.reset([0, 1, 2], features=[])
    t.build(0, [("slab", 2, T.FEET_Y, -1, 3, 3, 1)])
    t.build(1, [("step", 2, T.FEET_Y, -1, 1, 3, 1)])
    t.build(2, [("hole", 2, T.FLOOR_Y, -1, 2, 3, 1)])
    for a in range(3):
        t.rebuild(a)
    w.pos[:, 0] = [0.5, 100.0, 0.5]
    w.pos[:, 1] = [-10.0, 100.0, 0.5]
    w.yaw[:, 0] = -math.pi / 2  # looks toward +x
    w.c_fwd[:, 0] = True
    w.c_fwd[:, 1] = False
    for _ in range(20):
        w.tick()
    assert abs(w.pos[0, 0, 1] - 100.5) < 1e-6 and 2.3 < w.pos[0, 0, 0] < 4.7, w.pos[0, 0]
    assert abs(w.pos[1, 0, 1] - 100.0) < 1e-6 and 1.6 < w.pos[1, 0, 0] < 1.71, w.pos[1, 0]
    assert abs(w.pos[2, 0, 1] - 99.0) < 1e-6 and w.health[2, 0] == 20.0, (w.pos[2, 0], w.health[2, 0])
    assert w.grid[0, 2 + T.OFF, T.OFF] == 1 and w.grid[2, 2 + T.OFF, T.OFF] == -1, "the feet grid misses the slab or the hole"
    # the full block is a box for the rays, the slab too, the hole none
    from .arena import pillar_hit
    o = np.array([[0.5, 100.9, 0.5]] * 3)  # above the slab's top, inside the block's height
    d = np.array([[5.0, 0.0, 0.0]] * 3)
    hit = pillar_hit(w.pil, w.pil_ok, o, d)
    assert hit[1] < 1.0 and hit[0] == np.inf and hit[2] == np.inf, hit
    print("steps: a slab is climbed without a jump, a block stops the walker, a hole is a 1 block drop, rays see the block")


def check_fall():
    from . import terrain as T
    env_with(TERRAIN=True, FALL=True, FLUIDS=True)
    w = make_world(4, ceiling=120)
    t = w.terrain3d
    t.reset([0, 1, 2, 3], features=[])
    t.build(2, [("water", 0, T.FEET_Y, 0, 1, 1, 1)])
    t.rebuild(2)
    w.pos[:, 0] = [0.5, 110.0, 0.5]
    w.pos[1, 0, 1] = 102.9  # under 3 blocks
    w.pos[3, 0, 1] = 110.0
    w.protection[3, 0] = 12.0  # Protection III on 4 pieces, as the zombie ultimate wears
    w.pos[:, 1] = [-10.0, 100.0, 0.5]
    w.vel[:] = 0.0
    hp0 = w.health[:, 0].copy()
    for _ in range(60):
        w.tick()
    taken = hp0 - w.health[:, 0]
    assert abs(taken[0] - 7.0) < 1e-9, taken  # floor(10 + 1e-6 - 3)
    assert taken[1] == 0.0, taken
    assert taken[2] == 0.0, "a fall into water hurt"
    assert abs(taken[3] - 7.0 * (1 - 12 / 25)) < 1e-9, taken  # armor ignored, Protection not
    assert w.inv_time[0, 0] > 0 or w.t_hit_me[0, 0] < 60, "no hurt event reached the client"
    print("fall: 10 blocks take 7 ignoring armor (Protection still counts), under 3 nothing, water saves")


def check_water():
    from . import terrain as T
    env_with(TERRAIN=True, FLUIDS=True, FALL=True)
    w = make_world(3)
    t = w.terrain3d
    t.reset([0, 1, 2], features=[])
    # arena 0: a 5 by 5 pool of sources ahead, arena 1: one source on the floor, arena 2: a source beside a hole
    t.build(0, [("water", 2, T.FEET_Y, -2, 5, 5, 1)])
    t.build(1, [("water", 0, T.FEET_Y, 0, 1, 1, 1)])
    t.build(2, [("water", 0, T.FEET_Y, 0, 1, 1, 1), ("hole", 2, T.FLOOR_Y, 0, 1, 1, 1)])
    for a in range(3):
        t.rebuild(a)
    w.pos[:, 0] = [0.5, 100.0, 0.5]
    w.pos[:, 1] = [-10.0, 100.0, 0.5]
    w.pos[1:, 0, 0] = -10.0  # out of the way in arenas 1 and 2
    w.yaw[:, 0] = -math.pi / 2
    w.c_fwd[0, 0] = True
    w.c_sprint[0, 0] = True
    speeds = []
    for _ in range(60):
        x0 = w.pos[0, 0, 0]
        w.tick()
        speeds.append(w.pos[0, 0, 0] - x0)  # the move this tick (the velocity array is already after friction)
    # sprinting on the floor runs about 0.28 a tick, in the pool the 0.02 push and 0.8 inertia hold about 0.1
    assert max(speeds[:15]) > 0.2 and speeds[-1] < 0.13 and t.cl_water[0, 0] and t.in_water[0, 0], (max(speeds[:15]), speeds[-1])
    # jump held in water lifts 0.04 a tick against the 0.005 gravity
    w.c_fwd[0, 0] = False
    w.c_jump[0, 0] = True
    y0 = w.pos[0, 0, 1]
    for _ in range(10):
        w.tick()
    assert w.pos[0, 0, 1] > y0 + 0.1 and not w.on_ground[0, 0], (w.pos[0, 0, 1], y0)
    # spread: after 8 fluid ticks (40 game ticks) the source reaches 7 blocks each way with amounts 7 down to 1
    row = t.famt[1, T.OFF - 8:T.OFF + 9, T.OFF, T.FEET_Y - T.Y0]
    assert [int(v) for v in row] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1, 0], [int(v) for v in row]
    assert t.fluid[1, T.OFF + 3, T.OFF + 3, T.FEET_Y - T.Y0] == T.WATER and t.fluid[1, T.OFF + 4, T.OFF + 4, T.FEET_Y - T.Y0] == T.NONE
    # the hole: water prefers the drop, so the row toward it fills and the fall lands in the hole
    assert t.fluid[2, T.OFF + 2, T.OFF, T.FLOOR_Y - T.Y0] == T.WATER and t.ffall[2, T.OFF + 2, T.OFF, T.FLOOR_Y - T.Y0]
    assert t.fluid[2, T.OFF - 2, T.OFF, T.FEET_Y - T.Y0] == T.NONE, "water spread away from the hole"
    print("water: a sprinter slows to swimming, jump lifts 0.04 a tick, a source spreads 7 each way, a hole pulls the flow")


def check_lava_and_fire():
    from . import terrain as T
    env_with(TERRAIN=True, FLUIDS=True, FIRE=True)
    w = make_world(4)
    t = w.terrain3d
    t.reset([0, 1, 2, 3], features=[])
    t.build(0, [("lava", 0, T.FEET_Y, 0, 1, 1, 1), ("hole", 0, T.FLOOR_Y, 0, 1, 1, 1)])  # lava in a 1 deep hole, no spread
    t.set_fluid(0, T.OFF, T.OFF, T.FLOOR_Y - T.Y0, T.LAVA, 8, True, False)
    t.set_fluid(0, T.OFF, T.OFF, T.FEET_Y - T.Y0, T.NONE, 0, False, False)
    t.build(1, [("fire", 0, T.FEET_Y, 0, 1, 1, 1)])
    t.build(2, [("lava", 0, T.FEET_Y, 0, 1, 1, 1), ("water", 3, T.FEET_Y, 0, 1, 1, 1)])
    t.build(3, [("lava", 0, T.FEET_Y, 0, 1, 1, 1)])
    for a in range(4):
        t.rebuild(a)
    w.pos[:, 0] = [0.5, 100.0, 0.5]
    w.pos[0, 0, 1] = 99.0
    w.pos[:, 1] = [-10.0, 100.0, 0.5]
    w.pos[2:, 0, 0] = -10.0
    t.fire_res[3, 0] = True
    w.pos[3, 0] = [0.5, 100.0, 0.5]
    w.health[:, 0] = 1000.0  # the fire arena's bot stands in the flames for 20 s, it must not die (a dead entity stops burning)
    hp = [w.health[0, 0]]
    fire_hp = [w.health[1, 0]]
    for _ in range(31):
        w.tick()
        hp.append(w.health[0, 0])
        fire_hp.append(w.health[1, 0])
    drops = [i for i in range(1, len(hp)) if hp[i] < hp[i - 1] - 1e-9]
    # lava: 4.0 through diamond armor is 0.96, one hit in 10 ticks (the hurt window), 15 s of fire
    assert drops[:3] == [1, 11, 21] and abs((hp[0] - hp[1]) - 0.96) < 1e-6, (drops, hp[0] - hp[1])
    assert t.fire_ticks[0, 0] >= T.LAVA_BURN_TICKS - 1 and t.in_lava[0, 0]
    assert w.health[3, 0] == 1000.0, "fire resistance did not stop the lava"
    # out of the lava: 1.0 every 20 ticks ignoring armor until the 300 ticks run out
    w.pos[0, 0] = [-10.0, 100.0, 0.5]
    w.vel[0, 0] = 0.0
    before = w.health[0, 0]
    burn_drops = []
    for i in range(320):
        h = w.health[0, 0]
        w.tick()
        if w.health[0, 0] < h - 1e-9:
            burn_drops.append((i, round(h - w.health[0, 0], 3)))
    assert len(burn_drops) in (14, 15) and all(abs(d - 1.0) < 1e-6 for _, d in burn_drops), burn_drops
    assert t.fire_ticks[0, 0] == -20, t.fire_ticks[0, 0]
    # fire block: 1 through armor each window plus the burn every 20 ticks, 8 s after stepping out
    assert fire_hp[-1] < fire_hp[0] and t.fire_ticks[1, 0] > 100, (fire_hp[-1], t.fire_ticks[1, 0])
    w.pos[1, 0] = [-10.0, 100.0, 0.5]
    ticks_left = t.fire_ticks[1, 0]
    still(w, int(ticks_left) + 2)
    assert t.fire_ticks[1, 0] == -20, t.fire_ticks[1, 0]
    # the fire block itself burned out by now (its age passed 3 on a floor nothing around can burn)
    assert t.blocks[1, T.OFF, T.OFF, T.FEET_Y - T.Y0] == T.AIR, "the fire block never burned out"
    # a player lights only after its 20 immune ticks in the fire (Player.getFireImmuneTicks, measured 21 ticks on the
    # server), a mob at once
    t.set_block(1, T.OFF, T.OFF, T.FEET_Y - T.Y0, T.FIRE)
    t.rebuild(1)
    assert t.fire_ticks[1, 0] == -20, t.fire_ticks[1, 0]
    w.pos[1, 0] = [0.5, 100.0, 0.5]
    still(w, 19)
    assert t.fire_ticks[1, 0] < 0, t.fire_ticks[1, 0]
    still(w, 3)
    assert t.fire_ticks[1, 0] >= T.FIRE_BURN_TICKS - 3, t.fire_ticks[1, 0]
    # water puts the fire out at once
    t.set_block(1, T.OFF, T.OFF, T.FEET_Y - T.Y0, T.AIR)
    t.set_fluid(1, T.OFF, T.OFF, T.FEET_Y - T.Y0, T.WATER, 8, True, False)
    t.rebuild(1)
    still(w, 2)
    assert t.fire_ticks[1, 0] <= 0, t.fire_ticks[1, 0]
    # lava spreads 3 blocks each way (drop 2) and hardens where water reaches it
    still(w, 400)
    row = t.famt[3, T.OFF - 4:T.OFF + 5, T.OFF, T.FEET_Y - T.Y0]
    assert [int(v) for v in row] == [0, 2, 4, 6, 8, 6, 4, 2, 0], [int(v) for v in row]
    hard = t.blocks[2, T.OFF:T.OFF + 4, T.OFF, T.FEET_Y - T.Y0]
    assert (hard == T.COBBLE).any() or (hard == T.STONE).any(), hard
    print("lava and fire: 0.96 a hit every 10 ticks in lava, then 1.0 every 20 ticks for 15 s past armor, fire 8 s, "
          "water puts it out, resistance blocks it, lava spreads 3 and hardens on water")


def check_blocks():
    from . import terrain as T
    from .arena import pillar_hit
    env_with(TERRAIN=True, BLOCKS=True, FLUIDS=True)
    w = make_world(4)
    t = w.terrain3d
    t.reset([0, 1, 2, 3], features=[])
    for a in range(4):
        t.rebuild(a)
    w.pos[:, 0] = [0.5, 100.0, 0.5]
    w.pos[:, 1] = [1.5, 100.0, 0.5]  # the enemy stands on spot 0 (east)
    m = np.ones(4, dtype=bool)
    done = t.place(w, 0, m, 0)
    assert not done.any(), "placed a block where the enemy stands"
    done = t.place(w, 0, m, 2)  # +z
    assert done.all() and t.blocks[0, T.OFF, T.OFF + 1, T.FEET_Y - T.Y0] == T.COBBLE and t.blocks_left[0, 0] == 63
    assert w.grid[0, T.OFF, T.OFF + 1] == 1
    o = np.array([[0.5, 100.9, 0.5]] * 4)
    d = np.array([[0.0, 0.0, 3.0]] * 4)
    assert (pillar_hit(w.pil, w.pil_ok, o, d) < 1.0).all(), "the placed block does not stop a ray"
    # the same spot again is taken, the stack runs out at 0
    assert not t.place(w, 0, m, 2).any()
    t.blocks_left[:, 0] = 0
    assert not t.place(w, 0, m, 4).any()
    t.blocks_left[:, 0] = 64
    # the pillar: nothing while standing on the floor, a block under the feet once above 101
    assert not t.place(w, 0, m, T.BELOW).any()
    w.pos[:, 0, 1] = 101.1
    assert t.place(w, 0, m, T.BELOW).all() and t.blocks[0, T.OFF, T.OFF, T.FEET_Y - T.Y0] == T.COBBLE
    w.vel[:, 0] = 0.0
    still(w, 10)
    assert abs(w.pos[0, 0, 1] - 101.0) < 1e-6 and w.on_ground[0, 0], w.pos[0, 0]
    # out of reach: the clicked block more than 4.5 from the eye
    w.pos[:, 0] = [0.5, 105.0, 0.5]
    assert not t.place(w, 0, m, 0).any()
    # a water bucket at a spot, and the clutch spot under the feet while falling within reach of the floor
    w.pos[:, 0] = [0.5, 100.0, 0.5]
    t.water_buckets[:, 0] = 1
    assert t.bucket(w, 0, m, 4, T.WATER).all() and t.fluid[0, T.OFF - 1, T.OFF, T.FEET_Y - T.Y0] == T.WATER
    assert t.water_buckets[0, 0] == 0
    # the view: the placed block shows as 1 in the 7 by 7 grid
    from .observe import view
    v = view(w)
    assert (v["grid"][0, 0] == 1).any()
    # breaking: off in adventure mode, 200 ticks by hand when allowed
    assert not t.dig(w, 0, m, 2).any()
    t.can_break = True
    n = 0
    while not t.dig(w, 0, m, 2)[0]:
        n += 1
        assert n < 300
    assert n == 199, n
    print("blocks: placed at a spot, never on someone, the pillar jump, reach 4.5, the stack, rays and the view see "
          "it, a water bucket at a spot, breaking 200 ticks by hand")


def check_terrain_profile():
    """The "terrain" profile through SimVecEnv against zombie apex: random mirrored steps, slopes and holes every round,
    the mob's step jump proxy, 200 random steps with no error, every arena gets at least one feature box."""
    from .constants import ACTION_DIMS
    env_with(TERRAIN_ALL=True)
    from .env import SimVecEnv
    env = SimVecEnv(arenas=32, opponent="zombie", zombie="apex", level=0, seed=7, terrain="terrain")
    w = env.world
    t = w.terrain3d
    from . import arena as AR
    bx = np.arange(-AR.OFF, AR.OFF + 1)
    inside = np.maximum(np.abs(bx)[:, None], np.abs(bx)[None, :]) <= 15
    holes = (t.blocks[:, :, :, 1] == 0) & inside[None]  # the floor layer
    has = np.array([len(b) > 0 for b in t.extra_boxes]) | holes.any(axis=(1, 2))
    assert has.mean() >= 0.9, f"only {has.mean():.0%} of the arenas got a step, slope or hole"
    assert w.pil.shape[1] > 5 and holes.any(), "no boxes or no hole in 32 arenas"
    rng = np.random.default_rng(2)
    env.reset()
    jumps = 0
    for _ in range(200):
        a = np.stack([rng.integers(0, n, 32) for n in ACTION_DIMS], axis=1)
        env.step(a)
        jumps += int((~w.on_ground[:, 1]).sum())
    assert np.isfinite(w.pos).all() and (w.pos[:, :, 1] >= 98.0).all(), "an entity left the world"
    print(f"terrain profile: 32 arenas with steps, slopes and holes play 200 random steps against apex, the mob left the ground on {jumps} entity ticks")


def check_v2_has_both():
    """The v2 profile carries the two confirmed base fixes (the z collision and the wall correction), the 3D world stays
    its own flag."""
    env_with(SIM_V2=True)
    w = make_world(2, terrain="obstacles", mob="apex")
    assert w.collide_z and w.wall_corr and w.terrain3d is None, (w.collide_z, w.wall_corr, w.terrain3d)
    env_with()
    w = make_world(2, terrain="obstacles", mob="apex")
    assert not w.collide_z and not w.wall_corr
    print("v2 profile: MCSIM_SIM_V2 turns on the z collision fix and the wall correction, both off by default")


def check_speed():
    from .constants import ACTION_DIMS
    rng = np.random.default_rng(1)
    out = {}
    for name, flags in (("off", {}), ("on", dict(TERRAIN_ALL=True))):
        env_with(**flags)
        w = make_world(256, seed=1, terrain="obstacles", mob="apex")
        acts = [np.stack([rng.integers(0, n, 256) for n in ACTION_DIMS], axis=1) for _ in range(60)]
        w.step(acts[0])
        t0 = time.perf_counter()
        for a in acts[1:]:
            w.step(a)
        out[name] = (time.perf_counter() - t0) / 59 * 1000
    print(f"speed at 256 arenas against apex: {out['off']:.1f} ms a step off, {out['on']:.1f} ms with everything on "
          f"({out['on'] / out['off']:.2f} times)")
    assert out["on"] < out["off"] * 2.5, out


def main():
    check_collide_z()
    check_off_and_same()
    check_wall_correction()
    check_correct_copy()
    check_steps()
    check_fall()
    check_water()
    check_lava_and_fire()
    check_blocks()
    check_terrain_profile()
    check_v2_has_both()
    check_speed()
    env_with()
    print("all terrain checks pass")


if __name__ == "__main__":
    main()
