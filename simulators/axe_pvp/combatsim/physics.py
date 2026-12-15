"""Player movement for one tick, ported from prismarine-physics (what the Mineflayer bots run).

Only the parts an arena needs: walking, sprinting, sneaking, jumping with the sprint boost, gravity,
air and ground drag, and collisions with the floor, the barrier walls and the pillars. Pillars are 2
or 3 blocks tall and a jump only reaches 1.25 blocks, so nobody can stand on one, and the floor is
flat everywhere: step-up, sneak edge guarding and slipperiness never come into play.

Every array is (A, 2): one row per arena, the agent in column 0 and the opponent in column 1.
"""

import os

import numpy as np

from . import arena
from .constants import (AIR_ACCEL, AIR_INERTIA, AIR_SPRINT_ACCEL, AIRDRAG, CEILING_Y, FLOOR_Y, GRAVITY,
                        GROUND_ACCEL, GROUND_INERTIA, JUMP_COOLDOWN, JUMP_VEL, NEGLIGIBLE, PLAYER_H, PLAYER_W,
                        SNEAK_INPUT, SPRINT_JUMP_BOOST, SPRINT_MULT, USE_ITEM_INPUT, WALK_SPEED, sim_v2)

HW = PLAYER_W / 2
EPS = 1e-7


def collide_z_fix():
    """The z axis collision read the block grid transposed (x and z swapped), so a bot walking along z passed straight
    through a pillar face while the x axis stopped it. Fixed behind MCSIM_COLLIDE_Z=1 (the terrain profile
    MCSIM_TERRAIN_ALL turns it on too), off by default.
    Confirmed in the real game (the server stops a bot at 2.70 on z as on x, the step_z probe), so the v2 profile
    (MCSIM_SIM_V2) has it as well."""
    return os.environ.get("MCSIM_COLLIDE_Z") == "1" or os.environ.get("MCSIM_TERRAIN_ALL") == "1" or sim_v2()


def wall_correction():
    """When a mineflayer bot ends a tick with its box against a block face, the server refuses the move and teleports it to
    its last accepted spot (measured: 277 corrections in 300 ticks against a wall), and the client's position handler
    zeroes its velocity and clears onGround, so a real bot pushing a wall never jumps and keeps no speed. Behind
    MCSIM_WALL_CORRECTION=1 (on with MCSIM_TERRAIN_ALL), off by default. Mobs live on the server and are never
    corrected. Confirmed by the real trace (the bounce 2.615, 2.672, 2.692 reproduced tick for tick), so the v2 profile
    (MCSIM_SIM_V2) has it as well."""
    return os.environ.get("MCSIM_WALL_CORRECTION") == "1" or os.environ.get("MCSIM_TERRAIN_ALL") == "1" or sim_v2()


def _solid(w, ar, bx, bz):
    return w.grid[ar, np.clip(bx + arena.OFF, 0, arena.SIZE - 1), np.clip(bz + arena.OFF, 0, arena.SIZE - 1)] == 1


def _collide_axis(w, ar, lead, side, delta, z_axis=False):
    """Shortens a move along one axis so the player box stops at the first solid block.
    lead is the box center on the moving axis, side the center on the other axis. Returns the allowed move and whether
    it was cut short. z_axis says the lead is z, so the grid is read as (side, lead) once the fix is on."""
    s0 = np.floor(side - HW + EPS).astype(np.int64)
    s1 = np.ceil(side + HW - EPS).astype(np.int64) - 1
    swap = z_axis and getattr(w, "collide_z", False)  # read once when the World is built, like the other fixes

    def solid(kk):
        if swap:
            return _solid(w, ar, s0, kk) | _solid(w, ar, s1, kk)
        return _solid(w, ar, kk, s0) | _solid(w, ar, kk, s1)

    out = delta.copy()
    fwd = delta > 0
    face = lead + HW
    k = np.ceil(face - EPS).astype(np.int64)
    for step in (0, 1):
        kk = k + step
        blocked = fwd & solid(kk)
        out = np.where(blocked, np.minimum(out, kk - face), out)
    back = delta < 0
    face = lead - HW
    k = np.floor(face + EPS).astype(np.int64) - 1
    for step in (0, -1):
        kk = k + step
        blocked = back & solid(kk)
        out = np.where(blocked, np.maximum(out, kk + 1 - face), out)
    return out, out != delta


def move(w):
    """One physics tick for every player (prismarine simulatePlayer, normal movement branch)."""
    vel = w.vel
    vel[np.abs(vel) < NEGLIGIBLE] = 0.0
    yaw = w.yaw
    sin_y = np.sin(yaw)
    cos_y = np.cos(yaw)

    # Jumping: holding jump on the ground jumps, with a 10 tick cooldown while it stays held
    jump = w.c_jump
    jt = np.where(jump & (w.jump_ticks > 0), w.jump_ticks - 1, w.jump_ticks)
    do_jump = jump & w.on_ground & (jt == 0)
    vel[..., 1] = np.where(do_jump, JUMP_VEL, vel[..., 1])
    boost = do_jump & w.c_sprint
    vel[..., 0] -= np.where(boost, sin_y * SPRINT_JUMP_BOOST, 0.0)
    vel[..., 2] -= np.where(boost, cos_y * SPRINT_JUMP_BOOST, 0.0)
    w.jump_ticks = np.where(do_jump, JUMP_COOLDOWN, np.where(jump, jt, 0))

    # Inputs, scaled like the client does
    strafe = (w.c_right.astype(np.float64) - w.c_left) * 0.98
    forward = (w.c_fwd.astype(np.float64) - w.c_back) * 0.98
    scale = np.where(w.c_sneak, SNEAK_INPUT, 1.0)
    scale = scale * np.where(w.item_slow & (w.shield_up | w.charging | w.drawing | w.use_slow), USE_ITEM_INPUT, 1.0)
    ground = w.on_ground
    # A zombie walks slower than a player (constants.py ZOMBIE_GROUND_SCALE)
    scale = scale * np.where(ground, w.ground_scale, w.air_scale)
    strafe *= scale
    forward *= scale

    sprint = w.c_sprint
    inertia = np.where(ground, GROUND_INERTIA, AIR_INERTIA)
    u = getattr(w, "uhc", None)
    walk = WALK_SPEED if u is None else WALK_SPEED * u.speed_mult  # the Speed effect, uhc.py
    accel = np.where(ground, walk * np.where(sprint, SPRINT_MULT, 1.0) * GROUND_ACCEL,
                     AIR_ACCEL + np.where(sprint, AIR_SPRINT_ACCEL, 0.0))
    speed = np.sqrt(strafe * strafe + forward * forward)
    mult = np.where(speed >= 0.01, accel / np.maximum(speed, 1.0), 0.0)
    strafe *= mult
    forward *= mult
    vel[..., 0] += strafe * cos_y - forward * sin_y
    vel[..., 2] += -forward * cos_y - strafe * sin_y

    # Move: up and down first, then x, then z (prismarine order)
    pos = w.pos
    ar = w.arena_col
    before = pos.copy() if getattr(w, "wall_corr", False) else None
    dx, dy, dz = vel[..., 0].copy(), vel[..., 1].copy(), vel[..., 2].copy()
    y = pos[..., 1]
    new_dy = np.where((dy < 0) & (y + dy < FLOOR_Y), FLOOR_Y - y, dy)
    new_dy = np.where((new_dy > 0) & (y + PLAYER_H + new_dy > CEILING_Y), CEILING_Y - PLAYER_H - y, new_dy)
    hit_y = new_dy != dy
    new_dx, hit_x = _collide_axis(w, ar, pos[..., 0], pos[..., 2], dx)
    nx = pos[..., 0] + new_dx
    new_dz, hit_z = _collide_axis(w, ar, pos[..., 2], nx, dz, z_axis=True)
    pos[..., 0] = nx
    pos[..., 1] = np.where(hit_y & (dy < 0), FLOOR_Y, y + new_dy)
    pos[..., 2] += new_dz
    w.on_ground = hit_y & (dy < 0)
    # Fall distance as the server tracks it, for its crit check
    w.fall_dist = np.where(w.on_ground, 0.0, np.where(new_dy < 0, w.fall_dist - new_dy, w.fall_dist))

    vel[..., 0] = np.where(hit_x, 0.0, vel[..., 0])
    vel[..., 2] = np.where(hit_z, 0.0, vel[..., 2])
    vel[..., 1] = np.where(hit_y, 0.0, vel[..., 1])

    # Gravity and drag
    vel[..., 1] = (vel[..., 1] - GRAVITY) * AIRDRAG
    vel[..., 0] *= inertia
    vel[..., 2] *= inertia
    if before is not None:
        wall_correct(w, before, hit_x | hit_z)


def wall_correct(w, before, hit):
    """The server's correction of a player whose client ended the tick against a block face (wall_correction): back to
    where it was, no velocity, not on the ground. A mob is never corrected."""
    corr = hit & ~w.is_mob
    if getattr(w, "correct_copy", False):
        # InternalTeleport's teleportSetPosition zeroes the server copy too, after any jumpFromGround
        w.corrected = corr
        w.srv_vel[corr] = 0.0
    if corr.any():
        w.pos[corr] = before[corr]
        w.vel[corr] = 0.0
        w.on_ground[corr] = False
