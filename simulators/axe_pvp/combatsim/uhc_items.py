"""Fishing rod, ender pearls and cobwebs behind MCSIM_ROD, MCSIM_PEARL and MCSIM_COBWEB. Plugged into uhc.Uhc as .items,
only built when one of its flags is on. The rules and their 1.21.11 sources are in docs/uhc-ledger.md rows 23 to 39, the
checks in combatsim/uhctest_items.py, the real game side by side through simterrain.py --probes items (pearls and webs,
arena 33) and simreal_pvp.py rod_pull and rod_miss (the rod, arena 34).

  ROD     FishingRodItem.use: a cast spawns the hook 0.3 blocks ahead at eye height (the FishingHook constructor), it
          flies at about 1.1 blocks a tick with gravity 0.03 and drag 0.92 (FishingHook.tick), stops on the block it
          meets (onHitBlock), hooks the first player its path crosses (checkCollision, onHitEntity) and rides it at
          0.8 of its height. The second use retrieves (FishingHook.retrieve): a hooked player gets (owner minus hook)
          times 0.1 added to its velocity (pullEntity) and the rod takes 5 damage, 2 when the hook lay on the ground.
          A vanilla client applies the pull itself on entity event 31, which mineflayer never handles, so a bot's
          client keeps its speed and only the server's velocity copy moves (w.srv_vel, the knockback base with
          MCSIM_KB_SERVER). MCSIM_ROD_CLIENT_PULL=1 applies the pull to the client too, for a vanilla opponent.
  PEARL   EnderpearlItem.use: a 20 tick cooldown (the item's use_cooldown component), the pearl leaves the eye minus
          0.1 at 1.5 blocks a tick along the look with the triangle noise of inaccuracy 1.0 plus the thrower's own
          movement (Projectile.shootFromRotation), each tick gravity 0.03 then drag 0.99 before the move
          (ThrowableProjectile.tick). On a hit the thrower's feet go to the hit point, a mineflayer client drops its
          velocity on the forced move, the fall distance resets and 5.0 of ender_pearl damage lands
          (ThrownEnderpearl.onHit), a type in is_fall and bypasses_armor: no armor, Protection and Feather Falling
          count (uhc.hurt_env and enchant.py).
  COBWEB  terrain.py WEB: no collision, a client whose box overlaps a web moves (0.25, 0.05, 0.25) of its velocity
          and keeps none of it (prismarine moveEntity isInWeb, Entity.makeStuckInBlock), the server resets its fall
          distance every tick inside (WebBlock.entityInside), a sword cuts it in 8 ticks and a hand in 400
          (hardness 4.0, Terrain.dig), flowing water destroys it (FlowingFluid.canHoldAnyFluid, a cobweb does not
          block motion), Terrain.place(..., code=WEB) places one from the kit's webs count, onto a player too.
"""

import os

import numpy as np

from . import uhc
from .constants import EYE, PLAYER_H, PLAYER_W

# FishingHook
HOOK_AHEAD = 0.3  # the hook spawns 0.3 blocks ahead of the owner's x and z, at eye height
HOOK_SPEED_BASE = 0.6  # each component: 0.6 over the direction's length plus triangle(0.5, 0.0103365)
HOOK_SPEED_ADD = 0.5
HOOK_GRAVITY = 0.03
HOOK_DRAG = 0.92
HOOK_PULL = 0.1  # pullEntity: (owner minus hook) times 0.1
HOOK_FOLLOW_H = 0.8  # the hook rides at 0.8 of the hooked entity's height
HOOK_RANGE_SQ = 1024.0  # shouldStopFishing: the hook dies 32 blocks from the owner
HOOK_W = 0.25  # EntityType.FISHING_BOBBER box
ROD_DAMAGE_PULL = 5
ROD_DAMAGE_GROUND = 2
# ThrownEnderpearl
PEARL_SPEED = 1.5  # EnderpearlItem.PROJECTILE_SHOOT_POWER
PEARL_INACCURACY = 0.0172275  # Projectile.getMovementToShoot triangle spread times the inaccuracy 1.0
PEARL_GRAVITY = 0.03  # ThrowableProjectile.getDefaultGravity
PEARL_DRAG = 0.99  # applyInertia out of water
PEARL_COOLDOWN = 20  # the ender pearl's use_cooldown component, 1 second
PEARL_DAMAGE = 5.0  # ThrownEnderpearl.onHit hurtServer 5.0F
PEARL_W = 0.25


def on():
    return uhc.feature("ROD") or uhc.feature("PEARL") or uhc.feature("COBWEB")


def look_dir(yaw, pitch):
    """The unit look vector of mineflayer's yaw (0 toward minus z, pi/2 toward minus x) and pitch (positive up)."""
    cp = np.cos(pitch)
    return np.stack([-np.sin(yaw) * cp, np.sin(pitch), -np.cos(yaw) * cp], axis=-1)


def seg_aabb(p, v, lo, hi):
    """Where the segment p to p plus v enters the box lo to hi: (fraction, entry axis), (0.0, -1) when p starts
    inside, (2.0, -1) for a miss."""
    vv = np.where(v == 0, 1e-12, v)
    t1 = (lo - p) / vv
    t2 = (hi - p) / vv
    tn = np.minimum(t1, t2)
    tf = np.maximum(t1, t2)
    tmin = float(tn.max())
    tmax = float(tf.min())
    if tmax < max(tmin, 0.0) or tmin > 1.0:
        return 2.0, -1
    if tmin < 0.0:
        return 0.0, -1
    return tmin, int(tn.argmax())


def player_hit(p, v, pos, grow):
    """ProjectileUtil.getEntityHitResult: the segment against a player's box grown by the projectile margin."""
    lo = pos - np.array([PLAYER_W / 2 + grow, grow, PLAYER_W / 2 + grow])
    hi = pos + np.array([PLAYER_W / 2 + grow, PLAYER_H + grow, PLAYER_W / 2 + grow])
    f, _ = seg_aabb(p, v, lo, hi)
    return f


def block_hit(t3, w, a, p, v):
    """The first block face the segment p to p plus v crosses (Level.clip for a projectile): (fraction or 2.0 for
    none, True when it is a block's top face). From the 3D grid when terrain is on, else the flat floor at y 100,
    the arena's walls and the pillars."""
    q = p + v
    best, top = 2.0, False
    if t3 is not None:
        from . import terrain as T
        b = t3.blocks[a]
        lo = np.floor(np.minimum(p, q)).astype(np.int64)
        hi = np.floor(np.maximum(p, q)).astype(np.int64)
        for ix in range(int(lo[0]), int(hi[0]) + 1):
            for iz in range(int(lo[2]), int(hi[2]) + 1):
                for iy in range(int(lo[1]) - 1, int(hi[1]) + 1):
                    gx, gz, gy = ix + T.OFF, iz + T.OFF, iy - T.Y0
                    if not (0 <= gx < T.SIZE and 0 <= gz < T.SIZE and 0 <= gy < T.NY):
                        continue
                    h = float(T.HEIGHT[b[gx, gz, gy]])
                    if h <= 0.0:
                        continue
                    f, ax = seg_aabb(p, v, np.array([ix, iy, iz], dtype=np.float64), np.array([ix + 1, iy + h, iz + 1], dtype=np.float64))
                    if 0.0 < f < best:
                        best, top = f, (ax == 1 and v[1] < 0)
        return best, top
    from . import arena
    if v[1] < 0 and q[1] <= 100.0:
        best, top = (100.0 - p[1]) / v[1], True
    for axis in (0, 2):
        lim = arena.HALF + 1.0 if v[axis] > 0 else -arena.HALF
        if (v[axis] > 0 and q[axis] >= lim) or (v[axis] < 0 and q[axis] <= lim):
            f = (lim - p[axis]) / v[axis]
            if f < best:
                best, top = f, False
    if w.pil_ok[a].any():
        f = float(arena.pillar_hit(w.pil[a:a + 1], w.pil_ok[a:a + 1], p[None], v[None])[0])
        if f < best:
            best, top = f, False
    return best, top


class Items:
    def __init__(self, w, u):
        A = w.A
        self.rod = uhc.feature("ROD")
        self.pearl = uhc.feature("PEARL")
        self.cobweb = uhc.feature("COBWEB")
        self.client_pull = os.environ.get("MCSIM_ROD_CLIENT_PULL") == "1"
        self.u = u
        self._w = w
        z = lambda dt=np.float64: np.zeros((A, 2), dtype=dt)  # noqa: E731
        # the kit
        self.rods = z(np.int64)
        self.pearls = z(np.int64)
        self.webs = z(np.int64)
        # the hook of each owner
        self.hook_alive = z(bool)
        self.hook_pos = np.zeros((A, 2, 3))
        self.hook_vel = np.zeros((A, 2, 3))
        self.hook_hooked = np.full((A, 2), -1, dtype=np.int64)  # the side the hook holds, -1 none
        self.hook_ground = z(bool)
        self.hook_age = z(np.int64)
        self.hook_left = z(bool)  # Projectile.leftOwner
        self.rod_damage = z(np.int64)
        self.pulls = z(np.int64)
        self.pull_vel = np.zeros((A, 2, 3))  # the last pull's velocity added to the hooked player
        # the pearl of each thrower (one in flight, the cooldown keeps it so)
        self.pearl_alive = z(bool)
        self.pearl_pos = np.zeros((A, 2, 3))
        self.pearl_vel = np.zeros((A, 2, 3))
        self.pearl_age = z(np.int64)
        self.pearl_left = z(bool)
        self.pearl_cd = z(np.int64)
        self.teleports = z(np.int64)
        self.pearl_damage = z()
        self.dig_spot = np.full((A, 2), -1, dtype=np.int64)  # the web spot a player keeps digging, -1 none

    def reset(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0:
            return
        w = self._w
        for name in ("hook_alive", "hook_ground", "hook_left", "pearl_alive", "pearl_left"):
            getattr(self, name)[idx] = False
        for name in ("hook_pos", "hook_vel", "pull_vel", "pearl_pos", "pearl_vel", "pearl_damage"):
            getattr(self, name)[idx] = 0.0
        for name in ("hook_age", "rod_damage", "pulls", "pearl_age", "pearl_cd", "teleports", "rods", "pearls", "webs"):
            getattr(self, name)[idx] = 0
        self.hook_hooked[idx] = -1
        self.dig_spot[idx] = -1
        for a in idx:
            for s in (0, 1):
                if w.is_mob[a, s]:
                    continue
                kit = self.u.kit_of(a, s)
                if self.rod:
                    self.rods[a, s] = kit.get("rod", uhc.DEFAULT_ITEMS["rod"])
                if self.pearl:
                    self.pearls[a, s] = kit.get("pearls", uhc.DEFAULT_ITEMS["pearls"])
                if self.cobweb:
                    self.webs[a, s] = kit.get("webs", uhc.DEFAULT_ITEMS["webs"])
        t = w.terrain3d
        if t is not None and self.cobweb:
            t.webs_left[idx] = self.webs[idx]

    # The fishing rod

    def use_rod(self, w, s, m):
        """FishingRodItem.use for side s where m: a hook out is retrieved (the pull when it holds a player, the rod's
        damage), else a rod in the kit casts one. Returns the mask of uses."""
        m = np.asarray(m, dtype=bool) & (w.health[:, s] > 0) & (self.rods[:, s] > 0)
        if not self.rod or not m.any():
            return m & False
        back = m & self.hook_alive[:, s]
        for a in np.flatnonzero(back):
            self.retrieve(w, s, a)
        cast = m & ~back
        if cast.any():
            yaw = w.yaw_srv[:, s]
            pitch = w.pitch[:, s]
            # the FishingHook constructor: the look's level direction with tan(pitch) up, each component times 0.6
            # over the vector's length plus 0.5 (the middle of triangle(0.5, 0.0103365)), from 0.3 ahead at the eye
            horiz = np.stack([-np.sin(yaw), np.zeros_like(yaw), -np.cos(yaw)], axis=-1)
            v = horiz.copy()
            v[:, 1] = np.clip(np.tan(pitch), -5.0, 5.0)
            length = np.linalg.norm(v, axis=-1, keepdims=True)
            v = v * (HOOK_SPEED_BASE / length + HOOK_SPEED_ADD)
            start = w.pos[:, s] + horiz * HOOK_AHEAD
            start[:, 1] = w.pos[:, s, 1] + EYE
            for a in np.flatnonzero(cast):
                self.hook_alive[a, s] = True
                self.hook_pos[a, s] = start[a]
                self.hook_vel[a, s] = v[a]
                self.hook_hooked[a, s] = -1
                self.hook_ground[a, s] = False
                self.hook_age[a, s] = 0
                self.hook_left[a, s] = False
        return m

    def retrieve(self, w, s, a):
        """FishingHook.retrieve: the pull on a hooked player (pullEntity), the rod's damage, the hook gone."""
        t = int(self.hook_hooked[a, s])
        if t >= 0 and w.health[a, t] > 0:
            add = (w.pos[a, s] - self.hook_pos[a, s]) * HOOK_PULL
            w.srv_vel[a, t] += add  # the server's copy of the hooked player's velocity
            if self.client_pull:
                w.vel[a, t] += add  # a vanilla client pulls itself on entity event 31
            self.pull_vel[a, s] = add
            self.pulls[a, s] += 1
            self.rod_damage[a, s] += ROD_DAMAGE_PULL
        elif self.hook_ground[a, s]:
            self.rod_damage[a, s] += ROD_DAMAGE_GROUND
        self.hook_alive[a, s] = False
        self.hook_hooked[a, s] = -1

    def left_owner(self, p, v, half, owner):
        """Projectile.checkLeftOwner: the owner's box no longer meets the projectile's box grown by its move and 1.0."""
        lo = np.minimum(p, p + v) - half - 1.0
        hi = np.maximum(p, p + v) + half + 1.0
        olo = owner - np.array([PLAYER_W / 2, 0.0, PLAYER_W / 2])
        ohi = owner + np.array([PLAYER_W / 2, PLAYER_H, PLAYER_W / 2])
        return bool((lo > ohi).any() or (hi < olo).any())

    @staticmethod
    def margin(age):
        """ProjectileUtil.computeMargin, as combat.arrows_tick and uhc.splash read it: 0 to 0.3 over the first ticks."""
        return min(max((age - 2) / 20.0, 0.0), 0.3)

    def tick_hooks(self, w):
        t3 = w.terrain3d
        for s in (0, 1):
            for a in np.flatnonzero(self.hook_alive[:, s]):
                self.tick_hook(w, s, a, t3)

    def tick_hook(self, w, s, a, t3):
        """FishingHook.tick for owner s in arena a."""
        p = self.hook_pos[a, s].copy()
        v = self.hook_vel[a, s].copy()
        owner = w.pos[a, s]
        if self.rods[a, s] <= 0 or w.health[a, s] <= 0 or float(((p - owner) ** 2).sum()) > HOOK_RANGE_SQ:
            self.hook_alive[a, s] = False  # shouldStopFishing
            self.hook_hooked[a, s] = -1
            return
        self.hook_age[a, s] += 1
        t = int(self.hook_hooked[a, s])
        if t >= 0:
            # HOOKED_IN_ENTITY: no motion of its own, the hook rides the player at 0.8 of its height
            if w.health[a, t] <= 0:
                self.hook_hooked[a, s] = -1
                return
            self.hook_pos[a, s] = w.pos[a, t] + np.array([0.0, HOOK_FOLLOW_H * PLAYER_H, 0.0])
            self.hook_vel[a, s] = 0.0
            return
        if not self.hook_left[a, s]:
            self.hook_left[a, s] = self.left_owner(p, v, HOOK_W / 2, owner)
        # checkCollision along this tick's move: a player's box (grown by the margin) or a block face, whichever first
        frac_b, top = block_hit(t3, w, a, p, v)
        hit_t, frac_e = -1, 2.0
        grow = self.margin(int(self.hook_age[a, s]))
        for cand in (0, 1):
            if (cand == s and not self.hook_left[a, s]) or w.health[a, cand] <= 0:
                continue
            f = player_hit(p, v, w.pos[a, cand], grow)
            if f <= 1.0 and f < frac_e:
                hit_t, frac_e = cand, f
        if hit_t >= 0 and frac_e <= frac_b:
            # onHitEntity: hooked from the next tick on, this tick's move still happens with no gravity
            self.hook_hooked[a, s] = hit_t
            self.hook_pos[a, s] = p + v
            self.hook_vel[a, s] = v * HOOK_DRAG
            return
        if frac_b <= 1.0:
            # onHitBlock cuts the velocity to the distance of the hit, the move then collides with that block:
            # on its top the hook lies on the ground, on its side it stops and falls from the next tick
            self.hook_pos[a, s] = p + v * frac_b
            self.hook_vel[a, s] = 0.0
            self.hook_ground[a, s] = bool(top)
            return
        if not self.hook_ground[a, s]:
            v[1] -= HOOK_GRAVITY
        self.hook_pos[a, s] = p + v
        self.hook_vel[a, s] = v * HOOK_DRAG

    # Ender pearls

    def throw_pearl(self, w, s, m):
        """EnderpearlItem.use for side s where m: needs a pearl, no cooldown and no pearl of its own in flight.
        Returns the mask of throws."""
        m = np.asarray(m, dtype=bool) & (w.health[:, s] > 0) & (self.pearls[:, s] > 0) & (self.pearl_cd[:, s] == 0) & ~self.pearl_alive[:, s]
        if not self.pearl or not m.any():
            return m & False
        d = look_dir(w.yaw_srv[:, s], w.pitch[:, s])
        noise = w.rng.triangular(-PEARL_INACCURACY, 0.0, PEARL_INACCURACY, (w.A, 3))
        v = (d + noise) * PEARL_SPEED
        v[:, 0] += w.vel[:, s, 0]
        v[:, 2] += w.vel[:, s, 2]
        v[:, 1] += np.where(w.on_ground[:, s], 0.0, w.vel[:, s, 1])
        start = w.pos[:, s].copy()
        start[:, 1] += EYE - 0.1
        for a in np.flatnonzero(m):
            self.pearl_alive[a, s] = True
            self.pearl_pos[a, s] = start[a]
            self.pearl_vel[a, s] = v[a]
            self.pearl_age[a, s] = 0
            self.pearl_left[a, s] = False
            self.pearl_cd[a, s] = PEARL_COOLDOWN
            self.pearls[a, s] -= 1
        return m

    def tick_pearls(self, w):
        self.pearl_cd[:] = np.maximum(self.pearl_cd - 1, 0)
        t3 = w.terrain3d
        for s in (0, 1):
            for a in np.flatnonzero(self.pearl_alive[:, s]):
                self.tick_pearl(w, s, a, t3)

    def tick_pearl(self, w, s, a, t3):
        """ThrowableProjectile.tick: gravity, drag, the hit test along the move, then ThrownEnderpearl.onHit."""
        p = self.pearl_pos[a, s].copy()
        v = self.pearl_vel[a, s].copy()
        v[1] -= PEARL_GRAVITY
        v *= PEARL_DRAG
        self.pearl_age[a, s] += 1
        if not self.pearl_left[a, s]:
            self.pearl_left[a, s] = self.left_owner(p, v, PEARL_W / 2, w.pos[a, s])
        frac_b, _ = block_hit(t3, w, a, p, v)
        frac_e = 2.0
        grow = self.margin(int(self.pearl_age[a, s]))
        for cand in (0, 1):
            if (cand == s and not self.pearl_left[a, s]) or w.health[a, cand] <= 0:
                continue
            frac_e = min(frac_e, player_hit(p, v, w.pos[a, cand], grow))
        frac = min(frac_b, frac_e)
        if frac <= 1.0:
            # ThrownEnderpearl.onHit teleports the owner to this.oldPosition(), the pearl's spot at the start of the
            # tick that hit, never into the block or player it met (the hit point only ends the flight)
            self.pearl_alive[a, s] = False
            self.teleport(w, s, a, p)
            return
        self.pearl_pos[a, s] = p + v
        self.pearl_vel[a, s] = v

    def teleport(self, w, s, a, where):
        """ThrownEnderpearl.onHit for a ServerPlayer: the thrower's feet go to the hit point, a mineflayer client drops its
        velocity and ground flag on the forced move, the fall distance resets, then 5.0 of ender_pearl damage (no armor,
        Protection and Feather Falling through uhc.reduce)."""
        if w.health[a, s] <= 0:
            return
        w.pos[a, s] = where
        w.vel[a, s] = 0.0
        w.on_ground[a, s] = False
        if hasattr(w, "fall_dist"):
            w.fall_dist[a, s] = 0.0
        self.teleports[a, s] += 1
        m = np.zeros(w.A, dtype=bool)
        m[a] = True
        before = float(w.health[a, s])
        self.u.hurt_env(w, s, m, PEARL_DAMAGE, "ender_pearl")
        self.pearl_damage[a, s] += before - float(w.health[a, s])

    # Cobwebs: the blocks live in terrain.py, the digging state here

    def start_dig(self, a, s, spot):
        """The client starts digging the block at a terrain spot and keeps at it (mineflayer bot.dig)."""
        self.dig_spot[a, s] = spot

    def tick_digs(self, w):
        from . import terrain as T
        t3 = w.terrain3d
        for a, s in np.argwhere(self.dig_spot >= 0):
            spot = int(self.dig_spot[a, s])
            spots = t3.spot_target(w, s, a, spot)
            stop = spots is None
            if not stop:
                tx, ty, tz = spots[0][0] + T.OFF, spots[0][1] - T.Y0, spots[0][2] + T.OFF
                stop = not (0 <= tx < T.SIZE and 0 <= tz < T.SIZE and 0 <= ty < T.NY) or t3.blocks[a, tx, tz, ty] != T.WEB
            if stop:
                self.dig_spot[a, s] = -1
                continue
            m = np.zeros(w.A, dtype=bool)
            m[a] = True
            if t3.dig(w, s, m, spot)[a]:
                self.dig_spot[a, s] = -1

    # The server tick

    def server_tick(self, w):
        if self.pearl:
            self.tick_pearls(w)
        if self.rod:
            self.tick_hooks(w)
        if self.cobweb and w.terrain3d is not None and (self.dig_spot >= 0).any():
            self.tick_digs(w)
