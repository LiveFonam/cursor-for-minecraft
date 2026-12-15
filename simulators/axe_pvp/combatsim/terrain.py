"""New mechanics behind flags: blocks in 3D, placing and breaking, water and lava, fire, fall damage and terrain beyond the
flat floor (steps, slopes, holes).

Nothing here runs unless MCSIM_TERRAIN=1 (or the profile MCSIM_TERRAIN_ALL=1): World then keeps a block grid per
arena (x, z, y from 98 up), moves every entity with the 3D collisions and the 0.6 step up of the bot's own client
(prismarine-physics), and applies the server's rules after each tick. The parts inside it have their own flags, each
off unless MCSIM_<name>=1 or the profile is on:
  FALL    fall damage (LivingEntity.causeFallDamage, the fall distance from the client's movement, reset in water)
  FLUIDS  water and lava as fluids (FlowingFluid spread, buckets, swimming, flow push, lava slows and halves a fall)
  FIRE    lava and fire damage, burning (Entity.lavaHurt, BaseFireBlock, the on fire ticks that ignore armor)
  BLOCKS  placing cobblestone at 8 spots around the feet and under them (BlockItem.place rules), breaking blocks
The server's wall correction (physics.wall_correction, MCSIM_WALL_CORRECTION) applies here too: a client that ends a
tick against a block face is put back where it was with no velocity and off the ground.
The rules are written up in our own words in docs/terrain-ledger.md, with class and method names. Every number comes
from the Paper 1.21.11 server or from prismarine-physics 1.11.1 (what the bots run).

Block grid codes (int8): AIR, BARRIER (the arena's walls and ceiling), STONE (y 98, the probe arena floor),
TILE (the fight arena's concrete floor), BRICK (pillars and terrain steps), COBBLE (placed), SLAB (a bottom half
block, 0.5 tall) and FIRE (no collision). Fluids live in their own arrays: kind, amount 1 to 8, source and falling
flags, and the scheduled tick countdown. Solid blocks above the floor also go into the world's box list (w.pil), so
the existing ray tests (crosshair, mob sight, arrows, cover) see them without any change.

The placed block and bucket "spots" are the placing interface: 0 to 7 are the 8 neighbours of the feet block at feet
height (east, then counter clockwise seen from above), 8 is under the feet (the pillar jump, or the water bucket clutch
while falling).
"""

import math
import os

import numpy as np

from . import arena, combat, physics
from .constants import (AIRDRAG, AIR_ACCEL, AIR_INERTIA, AIR_SPRINT_ACCEL, CEILING_Y, EYE, GRAVITY, GROUND_ACCEL,
                        GROUND_INERTIA, HALF, JUMP_COOLDOWN, JUMP_VEL, NEGLIGIBLE, PLAYER_H, PLAYER_W, SNEAK_INPUT,
                        SPAWN_X, SPRINT_JUMP_BOOST, SPRINT_MULT, SWORD, USE_ITEM_INPUT, WALK_SPEED)

FEATURES = ("FALL", "FLUIDS", "FIRE", "BLOCKS")


def on():
    """True when the 3D block world is on for this process."""
    return os.environ.get("MCSIM_TERRAIN") == "1" or os.environ.get("MCSIM_TERRAIN_ALL") == "1" or os.environ.get("MCSIM_UHC_ALL") == "1"


def feature(name):
    return os.environ.get(f"MCSIM_{name}") == "1" or os.environ.get("MCSIM_TERRAIN_ALL") == "1" or os.environ.get("MCSIM_UHC_ALL") == "1"


# Block codes
AIR, BARRIER, STONE, TILE, BRICK, COBBLE, SLAB, FIRE, WEB = range(9)  # WEB is the cobweb (uhc_items.py, MCSIM_COBWEB)
SOLID = np.array([False, True, True, True, True, True, False, False, False])  # full cubes
PLACE_ON = np.array([False, False, False, True, True, True, False, False, False])  # the kit's can_place_on list (the real side)
REPLACEABLE = np.array([True, False, False, False, False, False, False, True, False])  # air and fire give way to a block
HEIGHT = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0])  # collision height of each code
# Fluids
NONE, WATER, LAVA = 0, 1, 2
# The grid: x and z from arena.py (block 0 at index OFF), y layers from Y0 up
OFF = arena.OFF
SIZE = arena.SIZE
Y0 = 98
NY = 24  # y 98 to 121, room for the tall probe arena
FLOOR_Y = 99
FEET_Y = 100
STONE_LAYER = 0  # y 98, the stone under the floor
EXTRA_BOXES = 48  # box slots after the pillars for steps, slabs and placed blocks

HW = PLAYER_W / 2
EPS = 1e-7
STEP_HEIGHT = 0.6  # Attributes.STEP_HEIGHT default, prismarine stepHeight
SAFE_FALL = 3.0  # Attributes.SAFE_FALL_DISTANCE
# prismarine-physics liquids (proportionalLiquidGravity for 1.13 and later)
WATER_INERTIA = 0.8
LAVA_INERTIA = 0.5
LIQUID_ACCEL = 0.02
WATER_GRAVITY = GRAVITY / 16
LAVA_GRAVITY = GRAVITY / 4
OUT_OF_LIQUID = 0.3
LIQUID_JUMP = 0.04
WATER_FLOW_PUSH = 0.014  # Entity.updateInWaterStateAndDoWaterCurrentPushing, prismarine isInWaterApplyCurrent
LAVA_FLOW_PUSH = 0.0023333333333333335  # the server's copy only
# Fire and lava (Entity, BaseFireBlock, LavaFluid)
LAVA_DAMAGE = 4.0
FIRE_BLOCK_DAMAGE = 1.0
BURN_DAMAGE = 1.0
LAVA_BURN_TICKS = 300  # igniteForSeconds(15)
FIRE_BURN_TICKS = 160  # igniteForSeconds(8)
# Entity.getFireImmuneTicks: a player's fire count rests at minus 20 and a fire block raises it 1 a tick before it can light
# (Player.getFireImmuneTicks 20, measured: lit 21 ticks after stepping into the fire), a mob's rests at 0 and lights at once
FIRE_IMMUNE_PLAYER = 20
FIRE_IMMUNE_MOB = 0
FIRE_TICK_DELAY = 30  # paper fire-tick-delay default, plus nextInt(10)
# FlowingFluid: water drops 1 a block and ticks every 5, lava drops 2 and ticks every 30 in the overworld
FLUID_RULES = {WATER: dict(drop=1, delay=5, slope=4, source_conv=True), LAVA: dict(drop=2, delay=30, slope=2, source_conv=False)}
# Blocks: hardness (BlockBehaviour strength) and the dig rule, a block needing a pickaxe takes 100 times longer by hand
HARDNESS = {TILE: 1.8, BRICK: 1.5, COBBLE: 2.0, SLAB: 2.0, STONE: 2.0, WEB: 4.0}
WEB_SWORD_SPEED = 15.0  # a sword on a cobweb (the sword's tool rule for Blocks.COBWEB), the correct tool divisor is 30
WEB_MOVE = np.array([0.25, 0.05, 0.25])  # WebBlock.entityInside makeStuckInBlock, prismarine isInWeb
BLOCK_REACH = 4.5  # Attributes.BLOCK_INTERACTION_RANGE, the server allows 1.0 more
PLACE_COUNT = 64  # the kit's cobblestone stack (the real kit, hotbar 5)
SPOTS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)])  # feet level neighbours
BELOW = 8


class Terrain:
    def __init__(self, w):
        A = w.A
        self.A = A
        self.fall_on = feature("FALL")
        self.fluids_on = feature("FLUIDS")
        self.fire_on = feature("FIRE")
        self.blocks_on = feature("BLOCKS")
        self.can_break = False  # adventure mode: the kit has no can_break list, so nobody breaks a block
        self.ceiling = CEILING_Y
        self.blocks = np.zeros((A, SIZE, SIZE, NY), dtype=np.int8)
        self.fluid = np.zeros((A, SIZE, SIZE, NY), dtype=np.int8)
        self.famt = np.zeros((A, SIZE, SIZE, NY), dtype=np.int8)
        self.fsrc = np.zeros((A, SIZE, SIZE, NY), dtype=bool)
        self.ffall = np.zeros((A, SIZE, SIZE, NY), dtype=bool)
        self.fdelay = np.full((A, SIZE, SIZE, NY), -1, dtype=np.int16)
        self.fire_age = np.zeros((A, SIZE, SIZE, NY), dtype=np.int8)
        self.fire_delay = np.full((A, SIZE, SIZE, NY), -1, dtype=np.int16)
        self.any_fluid = np.zeros(A, dtype=bool)
        self.any_fire = np.zeros(A, dtype=bool)
        # per entity (A, 2)
        self.fire_ticks = np.full((A, 2), -FIRE_IMMUNE_PLAYER, dtype=np.int64)  # Entity.remainingFireTicks, rests below 0
        self.fire_res = np.zeros((A, 2), dtype=bool)
        self.in_water = np.zeros((A, 2), dtype=bool)  # the server's view
        self.in_lava = np.zeros((A, 2), dtype=bool)
        self.water_h = np.zeros((A, 2))
        self.lava_h = np.zeros((A, 2))
        self.cl_water = np.zeros((A, 2), dtype=bool)  # the client's view (prismarine)
        self.cl_lava = np.zeros((A, 2), dtype=bool)
        self.last_dy = np.zeros((A, 2))
        self.hit_xz = np.zeros((A, 2), dtype=bool)
        self.blocks_left = np.full((A, 2), PLACE_COUNT, dtype=np.int64)
        self.water_buckets = np.zeros((A, 2), dtype=np.int64)
        self.lava_buckets = np.zeros((A, 2), dtype=np.int64)
        # buckets bucket() emptied, which scoop() can fill again, and where the last one went. Bookkeeping only,
        # nothing else reads them, so a run that never scoops plays as before
        self.empty_buckets = np.zeros((A, 2), dtype=np.int64)
        self.bucket_at = np.full((A, 2, 3), -1000, dtype=np.int64)
        self.dig_at = np.full((A, 2, 3), -1000, dtype=np.int64)
        self.dig_prog = np.zeros((A, 2))
        self.webs_left = np.zeros((A, 2), dtype=np.int64)  # cobwebs in the kit (uhc_items.Items.reset fills it)
        self.in_web = np.zeros((A, 2), dtype=bool)  # prismarine's isInWeb, from the box at the end of each move
        from . import uhc as uhclib
        self.web_on = uhclib.feature("COBWEB")
        self.placed = np.zeros(A, dtype=np.int64)  # events for the probes
        # rebuild() reads only the blocks and the lava, so a fluid tick that moved only water and changed no block skips
        # it
        self.block_changes = 0
        self.fall_damage = np.zeros((A, 2))  # last tick's fall damage, for the probes and tests
        self.env_damage = np.zeros((A, 2))  # last tick's lava, fire and burn damage
        # The world's box list grows (sync_boxes) only as far as the busiest arena needs, so steps and placed blocks
        # block rays like pillars do while a flat floor keeps the 5 pillar slots and the rays their speed
        self.extra_boxes = [[] for _ in range(A)]
        # seeded from the world's generator without drawing from it, so every other random draw stays as it was
        self.feature_rng = np.random.default_rng(int(w.rng.bit_generator.state["state"]["state"]) & 0xFFFFFFFF)
        self.full_boxes = True
        self._w = w
        self.step_rows = 0  # entities that tried a step up in the last tick, for the speed check

    # Layout

    def reset(self, idx, features=None):
        """The arena's blocks for a new round: the barrier ring and ceiling, the floor, the stone under it, the
        pillars arena.lay_out drew (stamped from w.pil), and with the "terrain" profile mirrored steps, slopes and
        holes (make_features). Fluids, fire and every entity's state start clean."""
        w = self.w
        for a in np.atleast_1d(idx):
            b = self.blocks[a]
            b[:] = AIR
            bx = np.arange(-OFF, OFF + 1)
            m = np.maximum(np.abs(bx)[:, None], np.abs(bx)[None, :])
            inside = m <= HALF
            ring = m == HALF + 1
            b[:, :, FLOOR_Y - Y0][inside] = TILE
            b[:, :, STONE_LAYER][inside] = STONE
            top = int(self.ceiling) - Y0
            b[:, :, FLOOR_Y - Y0:top + 1][ring] = BARRIER
            b[:, :, top][inside] = BARRIER
            self.fluid[a] = NONE
            self.famt[a] = 0
            self.fsrc[a] = False
            self.ffall[a] = False
            self.fdelay[a] = -1
            self.fire_age[a] = 0
            self.fire_delay[a] = -1
            self.any_fluid[a] = False
            self.any_fire[a] = False
            self.stamp_pillars(a)
            if features is not None:
                self.build(a, features)
            elif w.terrain == "terrain":
                self.build(a, make_features(self.feature_rng))
            self.rebuild(a)
        idx = np.asarray(idx)
        self.fire_ticks[idx] = -self.fire_immune(self.w)[idx]
        self.in_water[idx] = False
        self.in_lava[idx] = False
        self.water_h[idx] = 0.0
        self.lava_h[idx] = 0.0
        self.cl_water[idx] = False
        self.cl_lava[idx] = False
        self.last_dy[idx] = 0.0
        self.hit_xz[idx] = False
        self.blocks_left[idx] = PLACE_COUNT
        self.water_buckets[idx] = 0
        self.lava_buckets[idx] = 0
        self.empty_buckets[idx] = 0
        self.bucket_at[idx] = -1000
        self.dig_at[idx] = -1000
        self.dig_prog[idx] = 0.0
        self.webs_left[idx] = 0
        self.in_web[idx] = False
        self.placed[idx] = 0
        self.fall_damage[idx] = 0.0
        self.env_damage[idx] = 0.0

    @property
    def w(self):
        return self._w

    def stamp_pillars(self, a):
        w = self.w
        for k in range(arena.MAX_PILLARS):
            if not w.pil_ok[a, k]:
                continue
            x0, y0, z0, x1, y1, z1 = w.pil[a, k]
            self.blocks[a, int(x0) + OFF:int(x1) + OFF, int(z0) + OFF:int(z1) + OFF, int(y0) - Y0:int(y1) - Y0] = BRICK

    def build(self, a, features):
        """Writes a list of (kind, x, y, z, w, d, h) features: "step" and "slab" blocks (w by d by h, slabs 1 high),
        "hole" removes the floor (y 99) over w by d. Coordinates are block corners in arena space."""
        b = self.blocks[a]
        for kind, x, y, z, wd, dp, h in features:
            xs = slice(x + OFF, x + wd + OFF)
            zs = slice(z + OFF, z + dp + OFF)
            if kind == "hole":
                b[xs, zs, FLOOR_Y - Y0] = AIR
            elif kind == "slab":
                b[xs, zs, y - Y0] = SLAB
            elif kind == "web":
                b[xs, zs, y - Y0:y + h - Y0] = WEB
            elif kind == "fire":
                b[xs, zs, y - Y0] = FIRE
                self.fire_delay[a, xs, zs, y - Y0] = FIRE_TICK_DELAY
                self.any_fire[a] = True
            elif kind in ("water", "lava"):
                self.fluid[a, xs, zs, y - Y0] = WATER if kind == "water" else LAVA
                self.famt[a, xs, zs, y - Y0] = 8
                self.fsrc[a, xs, zs, y - Y0] = True
                self.ffall[a, xs, zs, y - Y0] = False
                self.fdelay[a, xs, zs, y - Y0] = FLUID_RULES[WATER if kind == "water" else LAVA]["delay"]
                self.any_fluid[a] = True
            else:
                b[xs, zs, y - Y0:y + h - Y0] = BRICK

    def rebuild(self, a):
        """After a block change in arena a: the feet level grid codes the bot client and observe.py read (1 a solid block
        at feet height, -1 lava, fire or no floor, 0 open) and the box list for the rays."""
        w = self.w
        b = self.blocks[a]
        feet = b[:, :, FEET_Y - Y0]
        floor = b[:, :, FLOOR_Y - Y0]
        grid = np.zeros((SIZE, SIZE), dtype=np.int8)
        grid[SOLID[feet] | (feet == SLAB)] = 1
        bad = (self.fluid[a, :, :, FEET_Y - Y0] == LAVA) | (feet == FIRE) | ~(SOLID[floor] | (floor == SLAB))
        grid[bad & (grid == 0)] = -1
        bx = np.arange(-OFF, OFF + 1)
        m = np.maximum(np.abs(bx)[:, None], np.abs(bx)[None, :])
        grid[m == HALF + 1] = 1
        grid[m > HALF + 1] = -1
        w.grid[a] = grid
        # boxes: solid blocks and slabs above the floor inside the ring, merged along x, pillars left as they are
        pillar = np.zeros((SIZE, SIZE, NY), dtype=bool)
        for p in range(arena.MAX_PILLARS):
            if w.pil_ok[a, p]:
                x0, y0, z0, x1, y1, z1 = w.pil[a, p]
                pillar[int(x0) + OFF:int(x1) + OFF, int(z0) + OFF:int(z1) + OFF, int(y0) - Y0:int(y1) - Y0] = True
        top = int(self.ceiling) - Y0
        cand = (SOLID[b] | (b == SLAB)) & ~pillar
        cand[:, :, :FEET_Y - Y0] = False
        cand[:, :, top:] = False
        cand[m > HALF] = False
        boxes = []
        for ix, iz, iy in np.argwhere(cand):
            if ix > 0 and cand[ix - 1, iz, iy] and b[ix - 1, iz, iy] == b[ix, iz, iy]:
                continue  # part of a run that started to the west
            x1 = ix
            while x1 + 1 < SIZE and cand[x1 + 1, iz, iy] and b[x1 + 1, iz, iy] == b[ix, iz, iy]:
                x1 += 1
            if len(boxes) >= EXTRA_BOXES:
                break
            h = HEIGHT[b[ix, iz, iy]]
            boxes.append((ix - OFF, iy + Y0, iz - OFF, x1 + 1 - OFF, iy + Y0 + h, iz + 1 - OFF))
        self.extra_boxes[a] = boxes
        self.full_boxes = len(boxes) < EXTRA_BOXES  # out of slots: rays no longer see every block, placement refuses
        self.sync_boxes()

    def sync_boxes(self):
        """w.pil and w.pil_ok hold the pillars in the first MAX_PILLARS slots and this module's boxes after them, sized
        to the busiest arena. Every ray test reads them fresh, so resizing between ticks is safe."""
        w = self.w
        n = max((len(b) for b in self.extra_boxes), default=0)
        k = arena.MAX_PILLARS
        if w.pil.shape[1] != k + n:
            pil = np.zeros((self.A, k + n, 6))
            ok = np.zeros((self.A, k + n), dtype=bool)
            pil[:, :k] = w.pil[:, :k]
            ok[:, :k] = w.pil_ok[:, :k]
            w.pil, w.pil_ok = pil, ok
        else:
            w.pil_ok[:, k:] = False
        for a, boxes in enumerate(self.extra_boxes):
            if boxes:
                w.pil[a, k:k + len(boxes)] = boxes
                w.pil_ok[a, k:k + len(boxes)] = True

    # Cell helpers

    def _gather(self, a, ix, iz, iy):
        """Block codes and fluid data at integer arena coordinates (any shape), out of range reads as air."""
        okx = (ix >= 0) & (ix < SIZE)
        okz = (iz >= 0) & (iz < SIZE)
        oky = (iy >= 0) & (iy < NY)
        ok = okx & okz & oky
        cx = np.clip(ix, 0, SIZE - 1)
        cz = np.clip(iz, 0, SIZE - 1)
        cy = np.clip(iy, 0, NY - 1)
        code = np.where(ok, self.blocks[a, cx, cz, cy], AIR)
        return code, ok, (cx, cz, cy)

    def _fluid_at(self, a, cx, cz, cy, ok):
        kind = np.where(ok, self.fluid[a, cx, cz, cy], NONE)
        amt = np.where(ok, self.famt[a, cx, cz, cy], 0)
        above = (cy + 1 < NY) & ok
        cya = np.clip(cy + 1, 0, NY - 1)
        kind_above = np.where(above, self.fluid[a, cx, cz, cya], NONE)
        # FlowingFluid.getHeight: a full block when the same fluid sits on top, else amount over 9
        h = np.where(kind_above == kind, 1.0, amt / 9.0)
        return kind, amt, h

    # Movement: prismarine-physics simulatePlayer with liquids and 3D collisions (the bot's own client)

    def move(self, w):
        A = w.A
        vel = w.vel
        pos = w.pos
        ar = w.arena_col
        self.client_fluids(w)
        liquid = self.cl_water | self.cl_lava
        vel[np.abs(vel) < NEGLIGIBLE] = 0.0
        yaw = w.yaw
        sin_y = np.sin(yaw)
        cos_y = np.cos(yaw)

        jump = w.c_jump
        if w.mob and self.hit_xz.any():
            # a proxy for the mob pathfinder's JumpControl: a mob that walked into a 1 block step jumps up it (a
            # taller block is a wall the real one paths around, the stuck rule in zombie_tick does that here)
            z = 1
            up = self.hit_xz[:, z] & w.c_fwd[:, z] & w.on_ground[:, z]
            if up.any():
                jump = jump.copy()
                jump[:, z] |= up & self.step_ahead(ar[:, z], pos[:, z], yaw[:, z])
        jt = np.where(jump & (w.jump_ticks > 0), w.jump_ticks - 1, w.jump_ticks)
        vel[..., 1] += np.where(jump & liquid, LIQUID_JUMP, 0.0)
        do_jump = jump & ~liquid & w.on_ground & (jt == 0)
        vel[..., 1] = np.where(do_jump, JUMP_VEL, vel[..., 1])
        boost = do_jump & w.c_sprint
        vel[..., 0] -= np.where(boost, sin_y * SPRINT_JUMP_BOOST, 0.0)
        vel[..., 2] -= np.where(boost, cos_y * SPRINT_JUMP_BOOST, 0.0)
        w.jump_ticks = np.where(do_jump, JUMP_COOLDOWN, np.where(jump, jt, 0))

        strafe = (w.c_right.astype(np.float64) - w.c_left) * 0.98
        forward = (w.c_fwd.astype(np.float64) - w.c_back) * 0.98
        scale = np.where(w.c_sneak, SNEAK_INPUT, 1.0)
        scale = scale * np.where(w.item_slow & (w.shield_up | w.charging | w.drawing | w.use_slow), USE_ITEM_INPUT, 1.0)
        ground = w.on_ground
        scale = scale * np.where(ground, w.ground_scale, w.air_scale)
        strafe *= scale
        forward *= scale
        sprint = w.c_sprint
        inertia = np.where(ground, GROUND_INERTIA, AIR_INERTIA)
        u = getattr(w, "uhc", None)
        walk = WALK_SPEED if u is None else WALK_SPEED * u.speed_mult  # the Speed effect, uhc.py
        accel = np.where(ground, walk * np.where(sprint, SPRINT_MULT, 1.0) * GROUND_ACCEL,
                         AIR_ACCEL + np.where(sprint, AIR_SPRINT_ACCEL, 0.0))
        accel = np.where(liquid, LIQUID_ACCEL, accel)
        speed = np.sqrt(strafe * strafe + forward * forward)
        mult = np.where(speed >= 0.01, accel / np.maximum(speed, 1.0), 0.0)
        strafe *= mult
        forward *= mult
        vel[..., 0] += strafe * cos_y - forward * sin_y
        vel[..., 2] += -forward * cos_y - strafe * sin_y

        last_y = pos[..., 1].copy()
        before = pos.copy() if w.wall_corr else None
        d = vel.copy()
        if self.web_on and self.in_web.any():
            # prismarine moveEntity isInWeb (Entity.makeStuckInBlock): the move shrinks to a quarter sideways and a
            # twentieth up or down, and the client keeps none of its velocity
            d[self.in_web] *= WEB_MOVE
            vel[self.in_web] = 0.0
        ndx, ndy, ndz, hit_x, hit_y, hit_z = self.collide(ar, pos, d, ground)
        pos[..., 0] += ndx
        pos[..., 1] += ndy
        pos[..., 2] += ndz
        w.on_ground = hit_y & (d[..., 1] < 0)
        if self.web_on:
            self.in_web = self.in_block(ar, pos, WEB, shrink=0.001)  # the box contracted 0.001 as prismarine does
        self.last_dy = ndy
        self.hit_xz = hit_x | hit_z
        vel[..., 0] = np.where(hit_x, 0.0, vel[..., 0])
        vel[..., 2] = np.where(hit_z, 0.0, vel[..., 2])
        vel[..., 1] = np.where(hit_y, 0.0, vel[..., 1])

        if liquid.any():
            inert = np.where(self.cl_water, WATER_INERTIA, LAVA_INERTIA)
            grav = np.where(self.cl_water, WATER_GRAVITY, LAVA_GRAVITY)
            ly = vel[..., 1] * inert - grav
            lx = vel[..., 0] * inert
            lz = vel[..., 2] * inert
            # the jump out of a liquid: against a wall with a free spot 0.6 higher, the client pops up
            out = liquid & self.hit_xz
            if out.any():
                probe = pos.copy()
                probe[..., 0] += lx
                probe[..., 1] += ly + 0.6 - pos[..., 1] + last_y
                probe[..., 2] += lz
                free = self.free_box(ar, probe)
                ly = np.where(out & free, OUT_OF_LIQUID, ly)
            vel[..., 0] = np.where(liquid, lx, vel[..., 0] * inertia)
            vel[..., 2] = np.where(liquid, lz, vel[..., 2] * inertia)
            vel[..., 1] = np.where(liquid, ly, (vel[..., 1] - GRAVITY) * AIRDRAG)
        else:
            vel[..., 1] = (vel[..., 1] - GRAVITY) * AIRDRAG
            vel[..., 0] *= inertia
            vel[..., 2] *= inertia
        if before is not None:
            # the server's correction of a client that ended the tick against a block face: back where it was, no
            # velocity, not on the ground, so it cannot jump or pop out of a liquid
            physics.wall_correct(w, before, self.hit_xz)

    def step_ahead(self, a, pos, yaw):
        """True where the column 0.7 ahead holds a block at feet height with 2 free blocks above it (a step)."""
        fx = np.floor(pos[:, 0] - np.sin(yaw) * 0.7).astype(np.int64) + OFF
        fz = np.floor(pos[:, 2] - np.cos(yaw) * 0.7).astype(np.int64) + OFF
        fy = np.floor(pos[:, 1]).astype(np.int64) - Y0
        feet, ok, _ = self._gather(a, fx, fz, fy)
        one, ok1, _ = self._gather(a, fx, fz, fy + 1)
        two, _, _ = self._gather(a, fx, fz, fy + 2)
        return ok & ok1 & (SOLID[feet] | (feet == SLAB)) & (HEIGHT[one] == 0) & (HEIGHT[two] == 0)

    def client_fluids(self, w):
        """prismarine simulatePlayer: in water when a water block lies in the box shrunk by 0.401 top and bottom, in
        lava for the box shrunk 0.1 sideways and 0.4 top and bottom, and the water current pushes 0.014 along the
        summed flow of those blocks."""
        if not self.fluids_on or not self.any_fluid.any():
            self.cl_water[:] = False
            self.cl_lava[:] = False
            return
        pos = w.pos
        ar = w.arena_col
        kind, amt, _, ok, cells = self.box_fluids(ar, pos, 0.001, 0.401)
        water = (kind == WATER) & ok
        self.cl_water = water.any(axis=-1) & self.any_fluid[ar]
        kind_l, _, _, ok_l, _ = self.box_fluids(ar, pos, 0.1, 0.4)
        self.cl_lava = ((kind_l == LAVA) & ok_l).any(axis=-1) & self.any_fluid[ar]
        if self.cl_water.any():
            cx, cz, cy = cells
            for a, s in np.argwhere(self.cl_water):
                flow = np.zeros(3)
                for k in np.flatnonzero(water[a, s]):
                    flow += self.flow(a, int(cx[a, s, k]), int(cz[a, s, k]), int(cy[a, s, k]))
                n = np.linalg.norm(flow)
                if n > 0:
                    w.vel[a, s] += flow / n * WATER_FLOW_PUSH

    def box_fluids(self, ar, pos, dxz, dy, height=PLAYER_H):
        """Fluid kind, amount and height for the cells of each entity's box shrunk by dxz sideways and dy top and
        bottom, as prismarine's getWaterInBB walks them: floor(min) to floor(max) on each axis (2 by 3 by 2 cells)."""
        x0 = np.floor(pos[..., 0] - HW + dxz).astype(np.int64)
        x1 = np.floor(pos[..., 0] + HW - dxz).astype(np.int64)
        z0 = np.floor(pos[..., 2] - HW + dxz).astype(np.int64)
        z1 = np.floor(pos[..., 2] + HW - dxz).astype(np.int64)
        y0 = np.floor(pos[..., 1] + dy).astype(np.int64)
        y1 = np.floor(pos[..., 1] + height - dy).astype(np.int64)
        gx = x0[..., None, None, None] + np.array([0, 1])[:, None, None]
        gy = y0[..., None, None, None] + np.array([0, 1, 2])[None, :, None]
        gz = z0[..., None, None, None] + np.array([0, 1])[None, None, :]
        gx, gy, gz = np.broadcast_arrays(gx, gy, gz)
        ok = (gx <= x1[..., None, None, None]) & (gy <= y1[..., None, None, None]) & (gz <= z1[..., None, None, None])
        shape = gx.shape[:-3] + (12,)
        gx, gy, gz, ok = (v.reshape(shape) for v in (gx, gy, gz, ok))
        code, inb, (cx, cz, cy) = self._gather(ar[..., None], gx + OFF, gz + OFF, gy - Y0)
        kind, amt, h = self._fluid_at(ar[..., None], cx, cz, cy, inb)
        return kind, amt, h, ok & inb, (cx, cz, cy)

    def flow(self, a, ix, iz, iy):
        """prismarine getFlow for one water cell (the client's copy of FlowingFluid.getFlow), unit vector or 0."""
        lvl = 8 - int(self.famt[a, ix, iz, iy])  # the block's level value: 0 a source, 7 the thinnest
        if self.ffall[a, ix, iz, iy]:
            lvl = 8
        cur = 0 if lvl >= 8 else lvl
        fx = fz = 0.0
        for dx, dz in ((0, 1), (-1, 0), (0, -1), (1, 0)):
            jx, jz = ix + dx, iz + dz
            if not (0 <= jx < SIZE and 0 <= jz < SIZE):
                continue
            adj = self.level_at(a, jx, jz, iy)
            if adj < 0:
                if SOLID[self.blocks[a, jx, jz, iy]] or self.blocks[a, jx, jz, iy] == SLAB:
                    below = self.level_at(a, jx, jz, iy - 1) if iy > 0 else -1
                    if below >= 0:
                        f = below - (cur - 8)
                        fx += dx * f
                        fz += dz * f
            else:
                f = adj - cur
                fx += dx * f
                fz += dz * f
        v = np.array([fx, 0.0, fz])
        if lvl >= 8:
            for dx, dz in ((0, 1), (-1, 0), (0, -1), (1, 0)):
                jx, jz = ix + dx, iz + dz
                if 0 <= jx < SIZE and 0 <= jz < SIZE:
                    side = self.blocks[a, jx, jz, iy]
                    up = self.blocks[a, jx, jz, iy + 1] if iy + 1 < NY else AIR
                    if SOLID[side] or side == SLAB or SOLID[up] or up == SLAB:
                        n = np.linalg.norm(v)
                        v = (v / n if n > 0 else v) + np.array([0.0, -6.0, 0.0])
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def level_at(self, a, ix, iz, iy):
        """prismarine getRenderedDepth: 0 for a source or falling water, the level 1 to 7 for flowing, -1 if no water."""
        if iy < 0 or iy >= NY or self.fluid[a, ix, iz, iy] != WATER:
            return -1
        if self.ffall[a, ix, iz, iy] or self.fsrc[a, ix, iz, iy]:
            return 0
        return 8 - int(self.famt[a, ix, iz, iy])

    def _cells_around(self, ar, pos, d):
        """The 3 by 5 by 3 block window a moving entity box can touch: codes, their boxes and a validity mask."""
        x0 = np.floor(pos[..., 0] - HW + np.minimum(d[..., 0], 0.0)).astype(np.int64)
        z0 = np.floor(pos[..., 2] - HW + np.minimum(d[..., 2], 0.0)).astype(np.int64)
        y0 = np.floor(pos[..., 1] + np.minimum(d[..., 1], 0.0)).astype(np.int64) - 1
        ox = np.array([0, 1, 2])
        oy = np.array([0, 1, 2, 3, 4])
        oz = np.array([0, 1, 2])
        gx = x0[..., None, None, None] + ox[:, None, None]
        gy = y0[..., None, None, None] + oy[None, :, None]
        gz = z0[..., None, None, None] + oz[None, None, :]
        gx, gy, gz = np.broadcast_arrays(gx, gy, gz)
        shape = gx.shape[:-3] + (45,)
        gx = gx.reshape(shape)
        gy = gy.reshape(shape)
        gz = gz.reshape(shape)
        code, ok, _ = self._gather(ar[..., None], gx + OFF, gz + OFF, gy - Y0)
        h = HEIGHT[code]
        valid = ok & (h > 0)
        cmin = np.stack([gx, gy, gz], axis=-1).astype(np.float64)
        cmax = cmin + np.stack([np.ones_like(h), h, np.ones_like(h)], axis=-1)
        return cmin, cmax, valid

    @staticmethod
    def _offset(axis, bmin, bmax, cmin, cmax, valid, delta):
        """AABB.computeOffset<axis>: shortens delta so the entity box (bmin, bmax) never enters a valid cell box.
        The 1e-7 slack is vanilla's Shapes.collide epsilon: a box flush against a face drifts an ulp when it is
        rebuilt from the position each tick, and must still count as touching, not inside."""
        e = EPS
        o1, o2 = [k for k in range(3) if k != axis]
        over = valid & (bmax[..., None, o1] > cmin[..., o1] + e) & (bmin[..., None, o1] < cmax[..., o1] - e) \
            & (bmax[..., None, o2] > cmin[..., o2] + e) & (bmin[..., None, o2] < cmax[..., o2] - e)
        pos = over & (delta[..., None] > 0) & (bmax[..., None, axis] <= cmin[..., axis] + e)
        neg = over & (delta[..., None] < 0) & (bmin[..., None, axis] >= cmax[..., axis] - e)
        up = np.where(pos, cmin[..., axis] - bmax[..., None, axis], np.inf).min(axis=-1)
        down = np.where(neg, cmax[..., axis] - bmin[..., None, axis], -np.inf).max(axis=-1)
        out = np.where(delta > 0, np.minimum(delta, up), delta)
        return np.where(delta < 0, np.maximum(out, down), out)

    def _sweep(self, bmin, bmax, cmin, cmax, valid, dx, dy, dz):
        """y, then x, then z (prismarine moveEntity), returns the moves and the moved box."""
        bmin, bmax = bmin.copy(), bmax.copy()
        ny = self._offset(1, bmin, bmax, cmin, cmax, valid, dy)
        bmin[..., 1] += ny
        bmax[..., 1] += ny
        nx = self._offset(0, bmin, bmax, cmin, cmax, valid, dx)
        bmin[..., 0] += nx
        bmax[..., 0] += nx
        nz = self._offset(2, bmin, bmax, cmin, cmax, valid, dz)
        bmin[..., 2] += nz
        bmax[..., 2] += nz
        return nx, ny, nz, bmin, bmax

    def collide(self, ar, pos, d, on_ground):
        """prismarine moveEntity: the box moves y, x, z against the blocks, then tries the 0.6 step up when it hit
        something sideways while on the ground (or landing). Returns the allowed moves and the collision flags."""
        cmin, cmax, valid = self._cells_around(ar, pos, d)
        bmin = np.stack([pos[..., 0] - HW, pos[..., 1], pos[..., 2] - HW], axis=-1)
        bmax = np.stack([pos[..., 0] + HW, pos[..., 1] + PLAYER_H, pos[..., 2] + HW], axis=-1)
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        nx, ny, nz, mmin, mmax = self._sweep(bmin, bmax, cmin, cmax, valid, dx, dy, dz)
        step = (on_ground | ((ny != dy) & (dy < 0))) & ((nx != dx) | (nz != dz))
        self.step_rows = int(step.sum())
        if step.any():
            # only the entities that hit something try the step, the rest keep the first pass
            rows = np.nonzero(step)
            sx, sy_total, sz, better = self._step_up(bmin[rows], bmax[rows], cmin[rows], cmax[rows], valid[rows],
                                                      dx[rows], dy[rows], dz[rows], nx[rows], nz[rows])
            nx[rows] = np.where(better, sx, nx[rows])
            nz[rows] = np.where(better, sz, nz[rows])
            ny[rows] = np.where(better, sy_total, ny[rows])
        return nx, ny, nz, nx != dx, ny != dy, nz != dz

    def _step_up(self, bmin, bmax, cmin, cmax, valid, dx, dy, dz, nx, nz):
        """prismarine's step attempt for a set of boxes: variant 1 measures the headroom over the spot the box would
        reach, variant 2 over its own column, the one that gets further sideways is settled back down and kept when
        it beats the plain collided move. Returns the step moves, the total y move and the keep mask."""
        s = np.full_like(dy, STEP_HEIGHT)
        ext_min = bmin.copy()
        ext_max = bmax.copy()
        ext_min[..., 0] += np.minimum(nx, 0.0)
        ext_max[..., 0] += np.maximum(nx, 0.0)
        ext_min[..., 2] += np.minimum(nz, 0.0)
        ext_max[..., 2] += np.maximum(nz, 0.0)
        dy1 = self._offset(1, ext_min, ext_max, cmin, cmax, valid, s)
        dy2 = self._offset(1, bmin, bmax, cmin, cmax, valid, s)
        b1min, b1max = bmin.copy(), bmax.copy()
        b1min[..., 1] += dy1
        b1max[..., 1] += dy1
        b2min, b2max = bmin.copy(), bmax.copy()
        b2min[..., 1] += dy2
        b2max[..., 1] += dy2
        dx1 = self._offset(0, b1min, b1max, cmin, cmax, valid, dx)
        dx2 = self._offset(0, b2min, b2max, cmin, cmax, valid, dx)
        b1min[..., 0] += dx1
        b1max[..., 0] += dx1
        b2min[..., 0] += dx2
        b2max[..., 0] += dx2
        dz1 = self._offset(2, b1min, b1max, cmin, cmax, valid, dz)
        dz2 = self._offset(2, b2min, b2max, cmin, cmax, valid, dz)
        b1min[..., 2] += dz1
        b1max[..., 2] += dz1
        b2min[..., 2] += dz2
        b2max[..., 2] += dz2
        one = (dx1 * dx1 + dz1 * dz1) > (dx2 * dx2 + dz2 * dz2)
        sx = np.where(one, dx1, dx2)
        sz = np.where(one, dz1, dz2)
        sy = np.where(one, dy1, dy2)
        smin = np.where(one[..., None], b1min, b2min)
        smax = np.where(one[..., None], b1max, b2max)
        down = self._offset(1, smin, smax, cmin, cmax, valid, -sy)
        better = (nx * nx + nz * nz) < (sx * sx + sz * sz)
        return sx, sy + down, sz, better

    def free_box(self, ar, pos):
        """prismarine doesNotCollide: no block in the entity box there and no water."""
        zero = np.zeros_like(pos)
        cmin, cmax, valid = self._cells_around(ar, pos, zero)
        bmin = np.stack([pos[..., 0] - HW, pos[..., 1], pos[..., 2] - HW], axis=-1)
        bmax = np.stack([pos[..., 0] + HW, pos[..., 1] + PLAYER_H, pos[..., 2] + HW], axis=-1)
        over = valid
        for k in range(3):
            over = over & (bmax[..., None, k] > cmin[..., k]) & (bmin[..., None, k] < cmax[..., k])
        kind, _, _, ok, _ = self.box_fluids(ar, pos, 0.0, 0.0)
        return ~over.any(axis=-1) & ~((kind == WATER) & ok).any(axis=-1)

    # The server's side of the tick

    def effects(self, w):
        """After the clients moved: fluid state (Entity.updateFluidHeightAndDoFluidPushing), the fall distance and
        fall damage (Entity.checkFallDamage, LivingEntity.causeFallDamage), burning (Entity.baseTick), lava, fire and
        water contact (Entity.applyEffectsFromBlocks), then the scheduled fluid and fire block ticks."""
        A = w.A
        ar = w.arena_col
        pos = w.pos
        alive = w.health > 0
        self.fall_damage[:] = 0.0
        self.env_damage[:] = 0.0
        if self.fluids_on and self.any_fluid.any():
            kind, amt, h, ok, cells = self.box_fluids(ar, pos, 0.001, 0.001)
            cy = cells[2] + Y0
            diff = cy + h - pos[..., 1][..., None]
            water = ok & (kind == WATER) & (diff >= 0)
            lava = ok & (kind == LAVA) & (diff >= 0)
            self.in_water = water.any(axis=-1)
            self.in_lava = lava.any(axis=-1)
            self.water_h = np.where(water, diff, 0.0).max(axis=-1)
            self.lava_h = np.where(lava, diff, 0.0).max(axis=-1)
            if getattr(w, "kb_server", False) and (self.in_water | self.in_lava).any():
                self.push_copy(w, water, lava, cells)
        else:
            self.in_water[:] = False
            self.in_lava[:] = False
            self.water_h[:] = 0.0
            self.lava_h[:] = 0.0
        # the fall distance the server keeps from the client's moves: no count while in water, reset in water,
        # halved every tick in lava, damage on landing beyond 3 blocks (the fall type ignores armor)
        fall = w.fall_dist
        fall = np.where(~self.in_water & (self.last_dy < 0), fall - self.last_dy, fall)
        fall = np.where(self.in_water, 0.0, fall)
        land = w.on_ground & (fall > 0) & alive
        if self.fall_on and land.any():
            dmg = np.floor(fall + 1e-6 - SAFE_FALL)
            m = land & (dmg > 0)
            if m.any():
                for s in (0, 1):
                    self.hurt_env(w, s, m[:, s], np.where(m[:, s], dmg[:, s], 0.0), armor=False)
                self.fall_damage = np.where(m, dmg, 0.0)
        fall = np.where(w.on_ground, 0.0, fall)
        fall = np.where(self.in_lava, fall * 0.5, fall)
        if self.web_on:
            fall = np.where(self.in_block(ar, pos, WEB), 0.0, fall)  # WebBlock.entityInside: makeStuckInBlock resets it
        w.fall_dist = fall
        if not self.fire_on:
            self.tick_blocks(w)
            return
        # Entity.baseTick: a burning entity takes 1 every 20 ticks, never while in lava, the count runs down
        burning = (self.fire_ticks > 0) & alive
        tick_dmg = burning & (self.fire_ticks % 20 == 0) & ~self.in_lava
        if tick_dmg.any():
            for s in (0, 1):
                self.hurt_env(w, s, tick_dmg[:, s], np.full(A, BURN_DAMAGE), armor=False, fire=True)
        self.fire_ticks = np.where(burning, self.fire_ticks - 1, self.fire_ticks)
        before = self.fire_ticks.copy()
        # applyEffectsFromBlocks: lava ignites for 15 s and hurts 4 through armor every tick (the hurt window keeps
        # one hit in 10 ticks), a fire block ignites for 8 s and hurts 1, water puts the fire out
        if self.in_lava.any():
            m = self.in_lava & alive
            self.fire_ticks = np.where(m, np.maximum(self.fire_ticks, LAVA_BURN_TICKS), self.fire_ticks)
            for s in (0, 1):
                self.hurt_env(w, s, m[:, s], np.full(A, LAVA_DAMAGE), armor=True, fire=True)
        if self.any_fire.any():
            in_fire = self.in_block(ar, pos, FIRE) & alive
            if in_fire.any():
                # BaseFireBlock.fireIgnite: a count below 0 climbs 1 a tick (a player's 20 immune ticks), a player's
                # count at 0 or more climbs 1 or 2, then at 0 or more the entity lights for 8 s
                bump = np.where(self.fire_ticks < 0, 1, np.where(w.is_mob, 0, w.rng.integers(1, 3, (A, 2))))
                self.fire_ticks = np.where(in_fire, self.fire_ticks + bump, self.fire_ticks)
                lit = in_fire & (self.fire_ticks >= 0)
                self.fire_ticks = np.where(lit, np.maximum(self.fire_ticks, FIRE_BURN_TICKS), self.fire_ticks)
                for s in (0, 1):
                    self.hurt_env(w, s, in_fire[:, s], np.full(A, FIRE_BLOCK_DAMAGE), armor=True, fire=True)
        if self.fluids_on and self.any_fluid.any():
            wet = self.in_block_fluid(ar, pos, WATER)
            self.fire_ticks = np.where(wet, np.minimum(self.fire_ticks, 0), self.fire_ticks)
        self.fire_ticks = np.where((self.fire_ticks <= 0) & ~(self.fire_ticks > before), -self.fire_immune(w), self.fire_ticks)
        self.tick_blocks(w)

    @staticmethod
    def fire_immune(w):
        return np.where(w.is_mob, FIRE_IMMUNE_MOB, FIRE_IMMUNE_PLAYER)

    def in_block(self, ar, pos, code, shrink=1e-7):
        """True where a block of this code overlaps the entity box (Entity.checkInsideBlocks), the box shrunk by
        `shrink` on every side (the server's 1e-7, prismarine's 0.001 for the web check)."""
        kind_cells = self._box_codes(ar, pos, shrink)
        return (kind_cells == code).any(axis=-1)

    def _box_codes(self, ar, pos, shrink=1e-7):
        x0 = np.floor(pos[..., 0] - HW + shrink).astype(np.int64)
        x1 = np.ceil(pos[..., 0] + HW - shrink).astype(np.int64) - 1
        z0 = np.floor(pos[..., 2] - HW + shrink).astype(np.int64)
        z1 = np.ceil(pos[..., 2] + HW - shrink).astype(np.int64) - 1
        y0 = np.floor(pos[..., 1] + shrink).astype(np.int64)
        y1 = np.ceil(pos[..., 1] + PLAYER_H - shrink).astype(np.int64) - 1
        gx = x0[..., None, None, None] + np.array([0, 1])[:, None, None]
        gy = y0[..., None, None, None] + np.array([0, 1, 2])[None, :, None]
        gz = z0[..., None, None, None] + np.array([0, 1])[None, None, :]
        gx, gy, gz = np.broadcast_arrays(gx, gy, gz)
        ok = (gx <= x1[..., None, None, None]) & (gy <= y1[..., None, None, None]) & (gz <= z1[..., None, None, None])
        shape = gx.shape[:-3] + (12,)
        code, inb, _ = self._gather(ar[..., None], gx.reshape(shape) + OFF, gz.reshape(shape) + OFF, gy.reshape(shape) - Y0)
        return np.where(ok.reshape(shape) & inb, code, -1)

    def in_block_fluid(self, ar, pos, kind):
        k, _, _, ok, _ = self.box_fluids(ar, pos, 0.0, 0.0)
        return ((k == kind) & ok).any(axis=-1)

    def push_copy(self, w, water, lava, cells):
        """The flow pushes the server's copy of a player's velocity (0.014 water, 0.0023 lava a tick), never the
        client itself, which is why it only matters for the knockback base with MCSIM_KB_SERVER."""
        cx, cz, cy = cells
        for a, s in np.argwhere((water | lava).any(axis=-1) & ~w.is_mob):
            push = np.zeros(3)
            n = 0
            for k in np.flatnonzero(water[a, s]):
                push += self.flow(a, int(cx[a, s, k]), int(cz[a, s, k]), int(cy[a, s, k]))
                n += 1
            if n:
                v = push / n * WATER_FLOW_PUSH
                if abs(w.srv_vel[a, s, 0]) < 0.003 and abs(w.srv_vel[a, s, 2]) < 0.003 and np.linalg.norm(v) < 0.0045:
                    nv = np.linalg.norm(v)
                    v = v / nv * 0.0045 if nv > 0 else v
                w.srv_vel[a, s] += v

    def ignite(self, w, d, m, ticks):
        """Entity.igniteForTicks on side d where m: the fire count only ever goes up (Fire Aspect and Flame through
        enchant.py). ticks is per arena (A,). The burn itself runs in effects (Entity.baseTick), so it needs MCSIM_FIRE."""
        cur = self.fire_ticks[:, d]
        self.fire_ticks[:, d] = np.where(m & (cur < ticks), ticks, cur)

    def hurt_env(self, w, d, m, amount, armor=True, fire=False):
        """LivingEntity.hurtServer for damage with no attacker: the 10 tick window (only a bigger amount counts,
        by the difference), armor unless the type bypasses it (fall and on fire do), Protection always, fire
        resistance stops any fire type. The hurt event reaches both clients and, with MCSIM_KB_SERVER, the server
        sends its copy of the velocity (markHurt) so the client's own speed is replaced like after any hit."""
        m = m & (w.health[:, d] > 0)
        if fire:
            m = m & ~self.fire_res[:, d]
        if not m.any():
            return
        inv = w.inv_time[:, d] > 10
        last = w.last_hurt[:, d]
        partial = m & inv
        skip = partial & (amount <= last)
        full = m & ~inv
        raw = np.where(partial, amount - last, amount)
        took = m & ~skip
        w.last_hurt[:, d] = np.where(took, amount, last)
        w.inv_time[:, d] = np.where(full, 20, w.inv_time[:, d])
        dmg = took & (raw > 0)
        u = getattr(w, "uhc", None)
        if u is None:
            left = combat.armor(raw, w.armor_points[:, d], w.armor_toughness[:, d]) if armor else raw
            left = left * (1.0 - w.protection[:, d] / 25.0)
        else:
            left = u.reduce(w, d, dmg, raw, "fire" if fire else "fall", armor=armor)
        w.health[:, d] = np.where(dmg, np.maximum(w.health[:, d] - left, 0.0), w.health[:, d])
        self.env_damage[:, d] += np.where(dmg, left, 0.0)
        if full.any():
            combat.on_hurt(w, d, full)
            if getattr(w, "kb_server", False):
                combat.schedule_velocity(w, d, full & ~w.is_mob[:, d], w.srv_vel[:, d].copy(), tracker=True)

    # Blocks and fluids changing

    def tick_blocks(self, w):
        """Scheduled ticks: fluids spread (FlowingFluid.tick) and fire ages and burns out (FireBlock.tick)."""
        if self.fluids_on and self.any_fluid.any():
            due = self.fdelay == 0
            self.fdelay = np.where(self.fdelay > 0, self.fdelay - 1, self.fdelay)
            for a, ix, iz, iy in np.argwhere(due):
                self.fdelay[a, ix, iz, iy] = -1
                self.fluid_tick(a, int(ix), int(iz), int(iy), w)
        if self.any_fire.any():
            due = self.fire_delay == 0
            self.fire_delay = np.where(self.fire_delay > 0, self.fire_delay - 1, self.fire_delay)
            for a, ix, iz, iy in np.argwhere(due):
                self.fire_tick(a, int(ix), int(iz), int(iy), w)

    def fire_tick(self, a, ix, iz, iy, w):
        """FireBlock.tick on a floor nothing around can burn: the age climbs 1 with a 1 in 3 chance each tick, the
        fire goes out once its age passes 3 (or at once when the block under it has no sturdy top)."""
        if self.blocks[a, ix, iz, iy] != FIRE:
            return
        rng = w.rng
        self.fire_delay[a, ix, iz, iy] = FIRE_TICK_DELAY + int(rng.integers(0, 10))
        age = int(self.fire_age[a, ix, iz, iy])
        age = min(15, age + int(rng.integers(0, 3)) // 2)
        self.fire_age[a, ix, iz, iy] = age
        below = self.blocks[a, ix, iz, iy - 1] if iy > 0 else AIR
        if not SOLID[below] or age > 3:
            self.set_block(a, ix, iz, iy, AIR)
            self.rebuild(a)

    def rebuild_after(self, a, kind, before):
        """rebuild(a) unless only water moved: the grid codes and the box list read the blocks and the lava only."""
        if kind != WATER or self.block_changes != before:
            self.rebuild(a)

    def fluid_tick(self, a, ix, iz, iy, w):
        kind = int(self.fluid[a, ix, iz, iy])
        if kind == NONE:
            return
        before = self.block_changes
        rules = FLUID_RULES[kind]
        if not self.fsrc[a, ix, iz, iy]:
            new_amt, new_src, new_fall = self.new_liquid(a, ix, iz, iy, kind)
            cur_amt = int(self.famt[a, ix, iz, iy])
            cur_fall = bool(self.ffall[a, ix, iz, iy])
            delay = rules["delay"]
            if kind == LAVA and not cur_fall and not new_fall and new_amt > cur_amt and w.rng.integers(0, 4) != 0:
                delay *= 4  # LavaFluid.getSpreadDelay: lava rising again is slow 3 times in 4
            if new_amt <= 0:
                self.set_fluid(a, ix, iz, iy, NONE, 0, False, False)
                self.rebuild_after(a, kind, before)
                return
            if (new_amt, new_src, new_fall) != (cur_amt, False, cur_fall):
                self.set_fluid(a, ix, iz, iy, kind, new_amt, new_src, new_fall)
                self.fdelay[a, ix, iz, iy] = delay
                self.rebuild_after(a, kind, before)
        self.spread(a, ix, iz, iy, kind, w)

    def holds_fluid(self, a, ix, iz, iy, kind):
        """canHoldFluid: air, fire, or the same fluid when it is not a source."""
        if not (0 <= ix < SIZE and 0 <= iz < SIZE and 0 <= iy < NY):
            return False
        code = self.blocks[a, ix, iz, iy]
        if not REPLACEABLE[code] and code != WEB:
            return False  # FlowingFluid.canHoldAnyFluid: a cobweb does not block motion, so a fluid flows into it
        f = self.fluid[a, ix, iz, iy]
        if f == NONE or f != kind:
            return True  # the other fluid gives way by other_fluid_ok
        return not self.fsrc[a, ix, iz, iy]

    def new_liquid(self, a, ix, iz, iy, kind):
        """FlowingFluid.getNewLiquid: the biggest same fluid neighbour minus the drop, a source when 2 source
        neighbours sit on solid ground or a source (water only), falling 8 under the same fluid."""
        rules = FLUID_RULES[kind]
        best = 0
        sources = 0
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jx, jz = ix + dx, iz + dz
            if 0 <= jx < SIZE and 0 <= jz < SIZE and self.fluid[a, jx, jz, iy] == kind:
                if self.fsrc[a, jx, jz, iy]:
                    sources += 1
                best = max(best, int(self.famt[a, jx, jz, iy]))
        if sources >= 2 and rules["source_conv"] and iy > 0:
            below_code = self.blocks[a, ix, iz, iy - 1]
            if SOLID[below_code] or (self.fluid[a, ix, iz, iy - 1] == kind and self.fsrc[a, ix, iz, iy - 1]):
                return 8, True, False
        if iy + 1 < NY and self.fluid[a, ix, iz, iy + 1] == kind:
            return 8, False, True
        amt = best - rules["drop"]
        return (amt if amt > 0 else 0), False, False

    def spread(self, a, ix, iz, iy, kind, w):
        """FlowingFluid.spread: down first when the block below can take it, else sideways toward the nearest hole
        within the slope distance, each neighbour getting getNewLiquid's amount."""
        rules = FLUID_RULES[kind]
        amt = int(self.famt[a, ix, iz, iy])
        src = bool(self.fsrc[a, ix, iz, iy])
        fall = bool(self.ffall[a, ix, iz, iy])
        if iy > 0 and self.holds_fluid(a, ix, iz, iy - 1, kind) and self.other_fluid_ok(a, ix, iz, iy - 1, kind, down=True):
            n_amt, n_src, n_fall = self.new_liquid(a, ix, iz, iy - 1, kind)
            self.spread_to(a, ix, iz, iy - 1, kind, n_amt, n_src, n_fall, w)
            if self.source_neighbours(a, ix, iz, iy, kind) >= 3:
                self.spread_sides(a, ix, iz, iy, kind, amt, fall, w)
            return
        if src or not self.is_hole(a, ix, iz, iy, kind):
            self.spread_sides(a, ix, iz, iy, kind, amt, fall, w)

    def other_fluid_ok(self, a, ix, iz, iy, kind, down=False):
        """canBeReplacedWith for the fluid already there: water gives way to lava only from above, lava gives way to
        water when it is 4 deep or more. Meeting the other fluid turns lava to stone (LiquidBlock)."""
        f = self.fluid[a, ix, iz, iy]
        if f == NONE or f == kind:
            return True
        if f == WATER:
            return down  # WaterFluid.canBeReplacedWith: only from above, and lava meeting water becomes stone
        return self.famt[a, ix, iz, iy] >= 4

    def source_neighbours(self, a, ix, iz, iy, kind):
        n = 0
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jx, jz = ix + dx, iz + dz
            if 0 <= jx < SIZE and 0 <= jz < SIZE and self.fluid[a, jx, jz, iy] == kind and self.fsrc[a, jx, jz, iy]:
                n += 1
        return n

    def is_hole(self, a, ix, iz, iy, kind):
        """isWaterHole: the block below holds this fluid or already has it."""
        if iy == 0:
            return False
        below = self.fluid[a, ix, iz, iy - 1]
        return below == kind or self.holds_fluid(a, ix, iz, iy - 1, kind)

    def spread_sides(self, a, ix, iz, iy, kind, amt, fall, w):
        rules = FLUID_RULES[kind]
        i = 7 if fall else amt - rules["drop"]
        if i <= 0:
            return
        best = 1000
        targets = []
        for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            jx, jz = ix + dx, iz + dz
            if not self.holds_fluid(a, jx, jz, iy, kind):
                continue
            n_amt, n_src, n_fall = self.new_liquid(a, jx, jz, iy, kind)
            if n_amt <= 0:
                continue
            dist = 0 if self.is_hole(a, jx, jz, iy, kind) else self.slope_distance(a, jx, jz, iy, kind, 1, (-dx, -dz), rules["slope"])
            if dist < best:
                targets = []
            if dist <= best:
                if self.other_fluid_ok(a, jx, jz, iy, kind):
                    targets.append((jx, jz, n_amt, n_src, n_fall))
                best = dist
        for jx, jz, n_amt, n_src, n_fall in targets:
            self.spread_to(a, jx, jz, iy, kind, n_amt, n_src, n_fall, w)

    def slope_distance(self, a, ix, iz, iy, kind, depth, came_from, limit):
        """getSlopeDistance: how far through open blocks the nearest drop is, 1000 when none within the limit."""
        best = 1000
        for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            if (dx, dz) == came_from:
                continue
            jx, jz = ix + dx, iz + dz
            if not self.holds_fluid(a, jx, jz, iy, kind):
                continue
            if self.fluid[a, jx, jz, iy] == kind and self.fsrc[a, jx, jz, iy]:
                continue
            if self.is_hole(a, jx, jz, iy, kind):
                return depth
            if depth < limit:
                best = min(best, self.slope_distance(a, jx, jz, iy, kind, depth + 1, (-dx, -dz), limit))
        return best

    def spread_to(self, a, ix, iz, iy, kind, amt, src, fall, w):
        """spreadTo. Lava falling onto water leaves stone there (LavaFluid.spreadTo), water flowing into lava takes
        the cell and the lava around it hardens through set_fluid (LiquidBlock.shouldSpreadLiquid)."""
        other = self.fluid[a, ix, iz, iy]
        if kind == LAVA and other == WATER:
            self.set_fluid(a, ix, iz, iy, NONE, 0, False, False)
            self.set_block(a, ix, iz, iy, STONE)
            self.rebuild(a)
            return
        before = self.block_changes
        if self.blocks[a, ix, iz, iy] in (FIRE, WEB):
            self.set_block(a, ix, iz, iy, AIR)  # spreadTo destroys the block there (beforeDestroyingBlock)
        self.set_fluid(a, ix, iz, iy, kind, amt, src, fall)
        self.fdelay[a, ix, iz, iy] = FLUID_RULES[kind]["delay"]
        self.rebuild_after(a, LAVA if other == LAVA else kind, before)  # water over lava changes the lava map

    def set_fluid(self, a, ix, iz, iy, kind, amt, src, fall):
        self.fluid[a, ix, iz, iy] = kind
        self.famt[a, ix, iz, iy] = amt
        self.fsrc[a, ix, iz, iy] = src
        self.ffall[a, ix, iz, iy] = fall
        if kind == NONE:
            self.fdelay[a, ix, iz, iy] = -1
        # LiquidBlock.shouldSpreadLiquid: lava with water above or beside it hardens (obsidian for a source, here
        # STONE, cobblestone for a flow), checked for a new lava cell and for the lava cells around new water
        sides = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1))
        if kind == LAVA:
            for dx, dz, dy in sides:
                jx, jz, jy = ix + dx, iz + dz, iy + dy
                if 0 <= jx < SIZE and 0 <= jz < SIZE and 0 <= jy < NY and self.fluid[a, jx, jz, jy] == WATER:
                    self.harden(a, ix, iz, iy)
                    break
        elif kind == WATER:
            for dx, dz, dy in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)):
                jx, jz, jy = ix + dx, iz + dz, iy + dy
                if 0 <= jx < SIZE and 0 <= jz < SIZE and 0 <= jy < NY and self.fluid[a, jx, jz, jy] == LAVA:
                    self.harden(a, jx, jz, jy)
        self.any_fluid[a] = bool((self.fluid[a] != NONE).any())
        # LiquidBlock.neighborChanged: the fluids around get a tick
        for dx, dz, dy in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            jx, jz, jy = ix + dx, iz + dz, iy + dy
            if 0 <= jx < SIZE and 0 <= jz < SIZE and 0 <= jy < NY:
                f = self.fluid[a, jx, jz, jy]
                if f != NONE and self.fdelay[a, jx, jz, jy] < 0:
                    self.fdelay[a, jx, jz, jy] = FLUID_RULES[int(f)]["delay"]

    def harden(self, a, ix, iz, iy):
        self.block_changes += 1
        code = STONE if self.fsrc[a, ix, iz, iy] else COBBLE
        self.fluid[a, ix, iz, iy] = NONE
        self.famt[a, ix, iz, iy] = 0
        self.fsrc[a, ix, iz, iy] = False
        self.ffall[a, ix, iz, iy] = False
        self.fdelay[a, ix, iz, iy] = -1
        self.blocks[a, ix, iz, iy] = code

    def set_block(self, a, ix, iz, iy, code):
        self.block_changes += 1
        self.blocks[a, ix, iz, iy] = code
        if code == FIRE:
            self.fire_age[a, ix, iz, iy] = 0
            self.fire_delay[a, ix, iz, iy] = FIRE_TICK_DELAY
        else:
            self.fire_delay[a, ix, iz, iy] = -1
        self.any_fire[a] = bool((self.blocks[a] == FIRE).any())
        for dx, dz, dy in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            jx, jz, jy = ix + dx, iz + dz, iy + dy
            if 0 <= jx < SIZE and 0 <= jz < SIZE and 0 <= jy < NY:
                f = self.fluid[a, jx, jz, jy]
                if f != NONE and self.fdelay[a, jx, jz, jy] < 0:
                    self.fdelay[a, jx, jz, jy] = FLUID_RULES[int(f)]["delay"]

    # Placing, buckets and breaking: the spots interface

    def spot_target(self, w, s, a, spot):
        """The block a spot names for entity s in arena a, and the block it is placed against (clicked, face up),
        as arena block coordinates (bx, by, bz), or None. Spots 0 to 7 sit beside the feet block at feet height
        over the floor block below them, spot 8 is the first open block under the feet (the player clicks the top
        face of the ground below)."""
        x, y, z = w.pos[a, s]
        fx, fy, fz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        if spot == BELOW:
            gy = fy - 1
            while gy >= Y0 and not SOLID[self.blocks[a, fx + OFF, fz + OFF, gy - Y0]] \
                    and self.blocks[a, fx + OFF, fz + OFF, gy - Y0] != SLAB:
                gy -= 1
            if gy < Y0:
                return None
            return (fx, gy + 1, fz), (fx, gy, fz)
        dx, dz = SPOTS[spot]
        return (fx + dx, fy, fz + dz), (fx + dx, fy - 1, fz + dz)

    def reach_ok(self, w, s, a, clicked):
        """Player.isWithinBlockInteractionRange: the eye to the clicked block's box within 4.5 (the client's own
        limit, the server allows 1.0 more)."""
        eye = w.pos[a, s] + np.array([0.0, EYE, 0.0])
        bmin = np.array(clicked, dtype=np.float64)
        gap = np.maximum(np.maximum(bmin - eye, eye - (bmin + 1.0)), 0.0)
        return float(np.sqrt((gap * gap).sum())) < BLOCK_REACH

    def entity_in(self, w, a, target):
        """Level.checkEntityCollision: any living entity whose box overlaps the block stops a placement."""
        bx, by, bz = target
        for s in (0, 1):
            if w.health[a, s] <= 0:
                continue
            x, y, z = w.pos[a, s]
            if x + HW > bx and x - HW < bx + 1 and z + HW > bz and z - HW < bz + 1 and y + PLAYER_H > by and y < by + 1:
                return True
        return False

    def place(self, w, s, m, spot, code=COBBLE):
        """BlockItem.place for cobblestone (or a cobweb, code WEB, from the kit's webs) at a spot: reach, the clicked
        block in the can_place_on list (adventure), the target replaceable (air, fire, a fluid) and no entity inside
        it (a cobweb has no collision shape, so Level.checkEntityCollision lets it go onto a player). Returns the
        mask of placements made."""
        done = np.zeros(w.A, dtype=bool)
        if not (self.web_on if code == WEB else self.blocks_on):
            return done
        held = self.webs_left if code == WEB else self.blocks_left
        for a in np.flatnonzero(m):
            if held[a, s] <= 0 or not self.full_boxes:
                continue
            spots = self.spot_target(w, s, a, int(spot[a]) if np.ndim(spot) else int(spot))
            if spots is None:
                continue
            target, clicked = spots
            if not self.reach_ok(w, s, a, clicked):
                continue
            cx, cy, cz = clicked[0] + OFF, clicked[1] - Y0, clicked[2] + OFF
            tx, ty, tz = target[0] + OFF, target[1] - Y0, target[2] + OFF
            if not (0 <= cx < SIZE and 0 <= cz < SIZE and 0 <= cy < NY and 0 <= tx < SIZE and 0 <= tz < SIZE and 0 <= ty < NY):
                continue
            if not PLACE_ON[self.blocks[a, cx, cz, cy]] or not REPLACEABLE[self.blocks[a, tx, tz, ty]]:
                continue
            if code != WEB and self.entity_in(w, a, target):
                continue
            if self.fluid[a, tx, tz, ty] != NONE:
                self.set_fluid(a, tx, tz, ty, NONE, 0, False, False)
            self.set_block(a, tx, tz, ty, code)
            held[a, s] -= 1
            self.placed[a] += 1
            self.rebuild(a)
            done[a] = True
        return done

    def bucket(self, w, s, m, spot, kind):
        """BucketItem.use at a spot: the clicked block (the ground under the spot) must be in the can_place_on list,
        the spot air, fire or a fluid, within reach, then a source appears and spreads from its first tick. kind is
        WATER or LAVA. Returns the mask of placements made."""
        done = np.zeros(w.A, dtype=bool)
        if not self.fluids_on:
            return done
        held = self.water_buckets if kind == WATER else self.lava_buckets
        for a in np.flatnonzero(m):
            if held[a, s] <= 0:
                continue
            spots = self.spot_target(w, s, a, int(spot[a]) if np.ndim(spot) else int(spot))
            if spots is None:
                continue
            target, clicked = spots
            if not self.reach_ok(w, s, a, clicked):
                continue
            cx, cy, cz = clicked[0] + OFF, clicked[1] - Y0, clicked[2] + OFF
            tx, ty, tz = target[0] + OFF, target[1] - Y0, target[2] + OFF
            if not (0 <= cx < SIZE and 0 <= cz < SIZE and 0 <= cy < NY and 0 <= tx < SIZE and 0 <= tz < SIZE and 0 <= ty < NY):
                continue
            if not PLACE_ON[self.blocks[a, cx, cz, cy]] or not REPLACEABLE[self.blocks[a, tx, tz, ty]]:
                continue
            if self.fluid[a, tx, tz, ty] != NONE and self.fluid[a, tx, tz, ty] != kind:
                continue
            if self.blocks[a, tx, tz, ty] == FIRE:
                self.set_block(a, tx, tz, ty, AIR)
            self.set_fluid(a, tx, tz, ty, kind, 8, True, False)
            self.fdelay[a, tx, tz, ty] = FLUID_RULES[kind]["delay"]
            held[a, s] -= 1
            self.empty_buckets[a, s] += 1
            self.bucket_at[a, s] = target
            self.placed[a] += 1
            self.rebuild(a)
            done[a] = True
        return done

    def scoop_ok(self, w, s, a, cell, kind=WATER):
        """A source of `kind` in the block cell (arena block coordinates) that entity s of arena a can reach."""
        bx, by, bz = cell
        tx, ty, tz = bx + OFF, by - Y0, bz + OFF
        if not (0 <= tx < SIZE and 0 <= tz < SIZE and 0 <= ty < NY):
            return False
        if self.fluid[a, tx, tz, ty] != kind or not self.fsrc[a, tx, tz, ty]:
            return False
        return bool(self.reach_ok(w, s, a, (bx, by, bz)))

    def scoop(self, w, s, m, cells, kind=WATER):
        """BucketItem.use with an empty bucket: its ray meets only a fluid source (ClipContext.Fluid.SOURCE_ONLY), so a
        source of `kind` in the block cells[a] (arena block coordinates, as bucket_at holds them) within reach goes back
        into a bucket (BucketPickup.pickupBlock) and the flow around it dries up on its next ticks (neighborChanged
        through set_fluid). Needs a bucket bucket() emptied.
        The look turn is left out as in bucket(), and so is any adventure mode rule for a pickup on the
        real server. Returns the mask of pickups made."""
        done = np.zeros(w.A, dtype=bool)
        if not self.fluids_on:
            return done
        held = self.water_buckets if kind == WATER else self.lava_buckets
        for a in np.flatnonzero(m):
            if self.empty_buckets[a, s] <= 0:
                continue
            bx, by, bz = (int(v) for v in cells[a])
            if not self.scoop_ok(w, s, a, (bx, by, bz), kind):
                continue
            tx, ty, tz = bx + OFF, by - Y0, bz + OFF
            self.set_fluid(a, tx, tz, ty, NONE, 0, False, False)
            held[a, s] += 1
            self.empty_buckets[a, s] -= 1
            self.rebuild(a)
            done[a] = True
        return done

    def dig(self, w, s, m, spot):
        """Breaking the block at a spot with the item in hand (BlockBehaviour.getDestroyProgress): progress a tick is
        the tool speed over the hardness over 100 without the right tool (an axe on stone), a fifth of that in the
        air, the block goes at 1.0. Adventure mode never lets our kit break anything (can_break), so this is off
        unless can_break is set. Returns the mask of blocks broken this tick."""
        done = np.zeros(w.A, dtype=bool)
        if not (self.blocks_on and self.can_break) and not self.web_on:
            return done
        for a in np.flatnonzero(m):
            spots = self.spot_target(w, s, a, int(spot[a]) if np.ndim(spot) else int(spot))
            if spots is None:
                continue
            target, _ = spots
            tx, ty, tz = target[0] + OFF, target[1] - Y0, target[2] + OFF
            if not (0 <= tx < SIZE and 0 <= tz < SIZE and 0 <= ty < NY):
                continue
            code = self.blocks[a, tx, tz, ty]
            # adventure mode: a UHC kit's can_break covers cobwebs only (uhc_items.py), anything else needs can_break
            allowed = self.web_on if code == WEB else self.can_break
            if code not in HARDNESS or not allowed or not self.reach_ok(w, s, a, target):
                self.dig_prog[a, s] = 0.0
                continue
            if tuple(self.dig_at[a, s]) != target:
                self.dig_at[a, s] = target
                self.dig_prog[a, s] = 0.0
            speed = 1.0 / (5.0 if not w.on_ground[a, s] else 1.0)
            if code == WEB and w.weapon[a, s] == SWORD:
                self.dig_prog[a, s] += speed * WEB_SWORD_SPEED / HARDNESS[code] / 30.0  # the right tool: over 30
            else:
                self.dig_prog[a, s] += speed / HARDNESS[code] / 100.0
            if self.dig_prog[a, s] >= 1.0 - 1e-9:  # 400 steps of 1/400 sum to just under 1.0, the client counts 400
                self.set_block(a, tx, tz, ty, AIR)
                self.dig_prog[a, s] = 0.0
                self.rebuild(a)
                done[a] = True
        return done


def make_features(rng, pairs=None):
    """Random terrain for the "terrain" profile, mirrored across the middle like the pillars (arena.make_pillars):
    1 or 2 pairs of a step (a 1 block high platform, 2 to 3 wide), a slope (a slab row, then a block row, then a
    block with a slab on it, 2 wide) or a hole (1 deep, 1 to 2 wide), kept 2.5 blocks clear of both spawns."""
    out = []
    spots = [SPAWN_X, -SPAWN_X]

    def clear(x, z, w, d):
        return all(x + w < sx - 2.5 or x > sx + 2.5 or z + d < -6 or z > 6 for sx in spots)

    n = arena.rand_int(rng, 1, 2) if pairs is None else pairs
    for _ in range(n):
        kind = ("step", "slope", "hole")[arena.rand_int(rng, 0, 2)]
        if kind == "step":
            w = arena.rand_int(rng, 2, 3)
            d = arena.rand_int(rng, 2, 3)
        elif kind == "slope":
            w, d = 3, 2
        else:
            w = arena.rand_int(rng, 1, 2)
            d = arena.rand_int(rng, 1, 2)
        for _ in range(30):
            x = arena.rand_int(rng, -HALF + 1, HALF - 2 - w)
            z = arena.rand_int(rng, -HALF + 1, HALF - 1 - d)
            mx = -x - w
            apart = mx >= x + w or mx + w <= x
            if apart and clear(x, z, w, d) and clear(mx, z, w, d):
                for px in (x, mx):
                    if kind == "step":
                        out.append(("step", px, FEET_Y, z, w, d, 1))
                    elif kind == "hole":
                        out.append(("hole", px, FLOOR_Y, z, w, d, 1))
                    else:
                        # a slab, a block, a block with a slab on top: 0.5, 1.0, 1.5 high along x
                        lo, mid, hi = (px, px + 1, px + 2) if px == x else (px + 2, px + 1, px)
                        out.append(("slab", lo, FEET_Y, z, 1, d, 1))
                        out.append(("step", mid, FEET_Y, z, 1, d, 1))
                        out.append(("step", hi, FEET_Y, z, 1, d, 1))
                        out.append(("slab", hi, FEET_Y + 1, z, 1, d, 1))
                break
    return out

