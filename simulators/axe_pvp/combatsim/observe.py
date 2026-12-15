"""What each fighter sees: a bot client's view of the fight and its observation, for both sides of many arenas at once.

A view is a dict of arrays shaped (n, 2), column 0 the agent and column 1 the opponent, each seeing
the other through its own client: the enemy's position and look come late (see World.update_seen),
its velocity is an average of those late positions, and its on-ground flag is always true because
Mineflayer never updates it for other players.
"""

import numpy as np

from . import arena, habits as habitlib, kits as kitlib
from .arena import VIEW_D, VIEW_DIR, VIEW_I, VIEW_J
from .constants import (CLOCK_STEPS, ARROW_GRAVITY, ARROW_HIT_INFLATE, ARROW_SPEED, ARROWS, AXE, BOW, BOW_FULL_TICKS, BOW_SPEED,
                        CHARGE_TICKS, CROSSBOW, CROSSBOW_CHARGE_TICKS, EYE, HALF, LONG_REACH, OBS_DIM,
                        PLAYER_H, PLAYER_W, REACH, SHIELD_DELAY_TICKS, SHIELD_DISABLE_TICKS, SWORD, YAW_STEPS,
                        ARROW_SEE_BLOCKS, ARROW_SEEN_AFTER, PICKUP_ABOVE, PICKUP_BELOW, TICKS_PER_STEP)

HW = PLAYER_W / 2
GEAR_AT = OBS_DIM - 4  # where the gear inputs go, right before the 4 trailing inputs


def habit_at(gear_inputs):
    """Where the habit inputs go (A4 slice 2): after the gear inputs when there are some, always right before the 4
    trailing inputs, so every older slot keeps its index."""
    return GEAR_AT + (kitlib.GEAR_INPUTS if gear_inputs else 0)


# The enemy kind input: 1 when the enemy is a mob, 0 for a player. Off by default (kind_inputs=True)
KIND_INPUTS = 1


def kind_at(gear_inputs, habit_inputs):
    """Where the kind input goes: after the gear and habit inputs when there are some, right before the 4 trailing inputs,
    so every older slot keeps its index."""
    return habit_at(gear_inputs) + (habitlib.HABIT_INPUTS if habit_inputs else 0)


def obs_size(gear_inputs, habit_inputs, kind_inputs=False):
    return (OBS_DIM + (kitlib.GEAR_INPUTS if gear_inputs else 0) + (habitlib.HABIT_INPUTS if habit_inputs else 0)
            + (KIND_INPUTS if kind_inputs else 0))


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def look_dir(yaw, pitch):
    cp = np.cos(pitch)
    return np.stack([-np.sin(yaw) * cp, np.sin(pitch), -np.cos(yaw) * cp], axis=-1)


def crosshair_t(w, ar, pos, yaw, pitch, enemy):
    """Distance along the crosshair ray to the enemy box (inf on a miss) and to the nearest pillar."""
    eye = pos.copy()
    eye[..., 1] += EYE
    d = look_dir(yaw, pitch)
    bmin = enemy - np.array([HW, 0.0, HW])
    bmax = enemy + np.array([HW, PLAYER_H, HW])
    t = arena.ray_box(eye, d, bmin, bmax)
    occ = arena.pillar_hit(w.pil[ar], w.pil_ok[ar], eye, d)
    return t, occ


def crosshair_side(w, s, reach=REACH):
    """bridge/probe_client.js crosshairOnEnemy for one side in every arena."""
    t, occ = crosshair_t(w, slice(None), w.pos[:, s], w.yaw[:, s], w.pitch[:, s], w.seen_pos[:, s])
    return (t <= reach) & ~(occ < t)


def facing_angle(w, s):
    """Signed angle between where the enemy looks and where we are, over pi."""
    to = w.pos[:, s] - w.seen_pos[:, s]
    return wrap(np.arctan2(-to[:, 0], -to[:, 2]) - w.seen_yaw[:, s]) / np.pi


def _arrow_flight(dh, dy, speed, theta):
    """Launch angle and flight ticks for an arrow to cover dh blocks across and dy up, on the real tick rule
    (move, then speed times 0.99, then 0.05 down) rather than the textbook drop, which comes out about 1 degree
    high at 26 blocks. With drag the horizontal distance after k ticks is 100 v (1 - 0.99^k) and the height
    (vy + 5) 100 (1 - 0.99^k) - 5 k."""
    for _ in range(4):
        vh = speed * np.cos(theta)
        q = np.maximum(1 - dh / (100 * np.maximum(vh, 1e-3)), 0.05)
        k = np.log(q) / np.log(0.99)
        vy = (dy + 5 * k) / (100 * (1 - q)) - 5
        theta = np.arctan2(vy, vh)
    return theta, k


def _shot_error(dx, dy, dz, evel, mvel, yaw, pitch, bow, drawing, bow_ticks, on_ground, enemy_y, enemy_ground):
    """For shot_aim: how far a shot fired now leaves from the point where its arrow would meet the target. The
    arrow flies at the weapon's speed (crossbow 3.15, bow 3 times the draw power), the target moves on for the
    flight time, the arrow drops (0.05 a tick squared), and a bow arrow carries the shooter's movement (vanilla
    shootFromRotation, a crossbow arrow does not). Gives the error sideways in target widths (half a box plus the
    arrow hit margin, seen from there), up or down in radians, and up or down in target heights."""
    f = np.where(drawing, np.minimum(bow_ticks / BOW_FULL_TICKS, 1.0), 1.0)
    power = np.minimum((f * f + 2 * f) / 3, 1.0)
    speed = np.where(bow, BOW_SPEED * np.maximum(power, 0.1), ARROW_SPEED)
    inherit_y = np.where(bow & ~on_ground, mvel[..., 1], 0.0)
    rx = evel[..., 0] - np.where(bow, mvel[..., 0], 0.0)
    ry = evel[..., 1] - inherit_y
    rz = evel[..., 2] - np.where(bow, mvel[..., 2], 0.0)
    dy = dy + 0.1  # arrows leave 0.1 below the eye
    dist2 = dx * dx + dy * dy + dz * dz
    t = np.sqrt(dist2) / speed
    theta = np.arctan2(dy, np.hypot(dx, dz))
    floor = np.minimum(enemy_y, 100.0)
    for _ in range(3):
        # a target on the ground stays at its height, one in the air falls (0.08 a tick squared) and stops at the
        # floor: a straight line put falling targets underground and aimed mid air shots low (seen in a trace)
        fall = np.where(enemy_ground, 0.0, ry * t - 0.04 * t * t)
        rise = np.maximum(enemy_y + fall, floor) - enemy_y
        px, py, pz = dx + rx * t, dy + rise, dz + rz * t
        ph = np.maximum(np.hypot(px, pz), 0.5)
        theta, t = _arrow_flight(ph, py, speed, theta)
    yaw_err = wrap(np.arctan2(-px, -pz) - yaw)
    pitch_err = np.abs(theta - pitch)
    half = np.arctan((HW + ARROW_HIT_INFLATE) / ph)
    # and up or down in target heights (half the box height plus the margin), so a shot into the floor straight
    # in front of the target is still off
    half_h = np.arctan((PLAYER_H / 2 + ARROW_HIT_INFLATE) / ph)
    # An arrow too weak to get there (a short bow draw) has no real meeting point: the solver then points almost
    # straight up, so such a shot counts as far off
    reach = (1 - ph / (100 * np.maximum(speed * np.cos(theta), 1e-3)) > 0.05) & (theta < 1.4)
    return np.where(reach, np.abs(yaw_err) / half, 99.0), pitch_err, np.where(reach, pitch_err / half_h, 99.0)


def shot_aim(w, s, rows, bow):
    """Side s's aim error at the tick its arrow leaves, for the arenas in rows (measured then, not from the view
    after the step, 2 ticks later): sideways in target widths and up or down in degrees, against where the arrow
    would meet the target as the shooter's client sees it, plus up or down in target heights. A bow's power comes
    from the draw that just ended. combat.fire_arrow calls it for side 0 and the step's info carries it as
    shot_aim. A measurement only: nothing in the physics reads it."""
    pos = w.pos[rows, s]
    e = w.seen_pos[rows, s]
    evel = w.ev_vel[rows, s]
    widths, pitch, heights = _shot_error(e[:, 0] - pos[:, 0], e[:, 1] + 1.2 - (pos[:, 1] + EYE),
                                         e[:, 2] - pos[:, 2], evel, w.vel[rows, s], w.yaw[rows, s],
                                         w.pitch[rows, s], bow, bow, w.bow_ticks[rows, s], w.on_ground[rows, s],
                                         e[:, 1], np.abs(evel[:, 1]) < 0.005)
    return widths, np.degrees(pitch), heights


def near_arrow(w, ar, pos, fx, fz, rx, rz):
    """The nearest arrow lying within ARROW_SEE_BLOCKS that a player could reach: shown
    ARROW_SEEN_AFTER ticks after it lands, about when the bridge learns its spot. Offsets forward and right of the look."""
    g = w.gr_pos[ar][:, None]  # (n, 1, G, 3)
    d = g - pos[..., None, :]
    horiz = np.hypot(d[..., 0], d[..., 2])
    seen = (w.gr_alive[ar] & (w.gr_age[ar] >= ARROW_SEEN_AFTER))[:, None]
    ok = seen & (horiz <= ARROW_SEE_BLOCKS) & (d[..., 1] >= -PICKUP_BELOW) & (d[..., 1] <= PLAYER_H + PICKUP_ABOVE)
    horiz = np.where(ok, horiz, np.inf)
    k = np.argmin(horiz, axis=-1)
    near = np.isfinite(np.take_along_axis(horiz, k[..., None], axis=-1)[..., 0])
    dx = np.take_along_axis(d[..., 0], k[..., None], axis=-1)[..., 0]
    dz = np.take_along_axis(d[..., 2], k[..., None], axis=-1)[..., 0]
    return {"arrowNear": near, "arrowFwd": np.where(near, dx * fx + dz * fz, 0.0),
            "arrowRight": np.where(near, dx * rx + dz * rz, 0.0)}


def loaded_both(w):
    """Each side holding a loaded crossbow, a pillager's from its state (charged or ready to shoot). A real client only
    sees the arrow on a crossbow in hand, so one loaded and put away for the axe reads 0."""
    loaded = w.loaded & (w.weapon == CROSSBOW)
    if w.mob == "pillager":
        loaded[:, 1] |= w.mob_state >= 2
    return loaded


def view(w, idx=slice(None)):
    """A bot client's view of the fight for both sides of the arenas in idx."""
    # Copies, so a view never changes when the world moves on
    def g(x):
        return np.array(x[idx])

    def en(x):
        return np.array(x[idx][:, ::-1])

    ar = np.arange(w.A)[idx]
    pos = g(w.pos)
    yaw = g(w.yaw)
    pitch = g(w.pitch)
    fx, fz = -np.sin(yaw), -np.cos(yaw)
    rx, rz = np.cos(yaw), -np.sin(yaw)

    def local(vx, vz):
        return vx * fx + vz * fz, vx * rx + vz * rz

    e = g(w.seen_pos)
    ey = g(w.seen_yaw)
    eye_y = pos[..., 1] + EYE
    dx = e[..., 0] - pos[..., 0]
    dz = e[..., 2] - pos[..., 2]
    dyy = e[..., 1] + 1.2 - eye_y
    horiz = np.hypot(dx, dz)
    # Shortest distance from our eye to their box, how reach is measured
    bx = np.maximum.reduce([e[..., 0] - HW - pos[..., 0], np.zeros_like(dx), pos[..., 0] - e[..., 0] - HW])
    by = np.maximum.reduce([e[..., 1] - eye_y, np.zeros_like(dx), eye_y - e[..., 1] - PLAYER_H])
    bz = np.maximum.reduce([e[..., 2] - HW - pos[..., 2], np.zeros_like(dx), pos[..., 2] - e[..., 2] - HW])
    t, occ = crosshair_t(w, ar, pos, yaw, pitch, e)
    clear = ~(occ < t)
    vel = g(w.vel)
    evel = g(w.ev_vel)
    to_x = pos[..., 0] - e[..., 0]
    to_z = pos[..., 2] - e[..., 2]
    n = np.hypot(to_x, to_z)
    n = np.where(n == 0, 1.0, n)
    weapon = g(w.weapon)
    eweapon = en(w.weapon)
    shield_up = g(w.shield_up)
    # The bridge sees "using an item" plus the held item. At first any item use counted as a raised shield, so an enemy
    # loading a crossbow looked like it was blocking (fixed in the bot client the same way)
    using_e = en(w.using)
    eshield_up = (using_e == 1) & (g(w.ev_shield_cd) <= 0)
    charging = g(w.charging)
    drawing = g(w.drawing)
    v = {
        "yawErr": wrap(np.arctan2(-dx, -dz) - yaw),
        "pitchErr": np.arctan2(dyy, horiz) - pitch,
        "dist": horiz,
        "reachDist": np.sqrt(bx * bx + by * by + bz * bz),
        "dy": e[..., 1] - pos[..., 1],
        "crosshair": (t <= REACH) & clear,
        "longShot": (t <= LONG_REACH) & clear,
        "myVel": local(vel[..., 0], vel[..., 2]),
        "myVelY": vel[..., 1],
        "enemyVel": local(evel[..., 0], evel[..., 2]),
        "enemyVelY": evel[..., 1],
        "onGround": g(w.on_ground),
        "hp": g(w.health),
        # fair health: own estimate of the enemy's health, never its real health (combat.estimate_hit)
        "enemyHp": g(w.enemy_est) if w.fair_health else en(w.health),
        "charge": np.clip((g(w.tss) + 0.5) / CHARGE_TICKS[weapon], 0.0, 1.0),
        "enemyCharge": np.clip((np.minimum(g(w.ev_since_swing), g(w.ev_since_switch)) + 0.5) / CHARGE_TICKS[eweapon],
                               0.0, 1.0),
        "weapon": weapon,
        "enemyWeapon": eweapon,
        "shieldUp": shield_up,
        "shieldActive": shield_up & (g(w.shield_ticks) >= SHIELD_DELAY_TICKS),
        "shieldCooldown": g(w.shield_cd),
        "enemyShieldUp": eshield_up,
        "enemyShieldActive": eshield_up & (g(w.ev_shield_ticks) >= SHIELD_DELAY_TICKS),
        "enemyShieldCooldown": g(w.ev_shield_cd),
        "enemyFacing": (-np.sin(ey) * to_x - np.cos(ey) * to_z) / n,
        "enemyFacingAngle": wrap(np.arctan2(-to_x, -to_z) - ey) / np.pi,
        "enemySprinting": en(w.c_sprint),
        "sinceIHit": g(w.t_i_hit),
        "sinceHitMe": g(w.t_hit_me),
        "sinceShieldDisabled": g(w.t_shield_disabled),
        "enemySinceSwing": g(w.ev_since_swing),
        "sinceEnemyWhiff": g(w.t_enemy_whiff),
        "combo": g(w.combo),
        "pos": local(pos[..., 0], pos[..., 2]),
        "wallDist": HALF - np.maximum(np.abs(pos[..., 0]), np.abs(pos[..., 2])),
        "sprinting": g(w.c_sprint),
        "crossbowLoaded": g(w.loaded),
        "crossbowCharge": np.where(charging, np.minimum(g(w.crossbow_ticks) / CROSSBOW_CHARGE_TICKS, 1.0), 0.0),
        "bowDraw": np.where(drawing, np.minimum(g(w.bow_ticks) / BOW_FULL_TICKS, 1.0), 0.0),
        "enemyRangedUse": (using_e == 2) | (using_e == 3),
        "enemyLoaded": en(loaded_both(w)),
        "enemyStill": np.hypot(evel[..., 0], evel[..., 2]) < 0.02,
        **near_arrow(w, ar, pos, fx, fz, rx, rz),
        # nothing between the eye and their chest (the bot client raycasts the same line)
        "clearShot": arena.pillar_hit(w.pil[ar], w.pil_ok[ar], np.stack([pos[..., 0], eye_y, pos[..., 2]], axis=-1),
                                      np.stack([dx, dyy, dz], axis=-1)) >= 1.0,
        # a pillar between our eyes and theirs: out of their sight, cover.
        "covered": arena.sight_blocked(w.pil[ar], w.pil_ok[ar], np.stack([pos[..., 0], eye_y, pos[..., 2]], axis=-1),
                                       np.stack([e[..., 0], e[..., 1] + EYE, e[..., 2]], axis=-1)),
        "arrows": g(w.arrows),
        "sinceMeleeHit": g(w.t_melee_hit),
    }
    v.update(terrain(w, ar, pos, fx, fz, rx, rz))
    if w.kits is not None:
        # with random kits a fighter can hold an empty slot (the empty hands kit), and swings at its own kit's speed
        held = np.take_along_axis(g(w.has_slot), weapon[..., None], axis=-1)[..., 0]
        eheld = np.take_along_axis(en(w.has_slot), eweapon[..., None], axis=-1)[..., 0]
        v["holding"], v["enemyHolding"] = held, eheld
        full = np.take_along_axis(g(w.slot_charge), weapon[..., None], axis=-1)[..., 0]
        efull = np.take_along_axis(en(w.slot_charge), eweapon[..., None], axis=-1)[..., 0]
        v["charge"] = np.clip((g(w.tss) + 0.5) / full, 0.0, 1.0)
        v["enemyCharge"] = np.clip((np.minimum(g(w.ev_since_swing), g(w.ev_since_switch)) + 0.5) / efull, 0.0, 1.0)
    if w.gear_inputs:
        v["gear"] = gear(w, ar, idx, pos, fx, fz, rx, rz, weapon, eweapon)
    if w.habit_inputs:
        v["habit"] = w.habits.features(w, idx)
    return v


def gear(w, ar, idx, pos, fx, fz, rx, rz, weapon, eweapon):
    """The gear inputs (kits.py GEAR_INPUTS numbers per side): own inventory table, own armor, the enemy's visible
    gear, and the nearest weapon on the ground. Shape (n, 2, GEAR_INPUTS)."""
    has = np.array(w.has_slot[idx])
    tier = np.array(w.slot_tier[idx])
    shield = np.array(w.has_shield[idx])
    arrows = np.array(w.arrows[idx]).astype(np.float64)
    armor = np.array(w.armor_tier[idx])
    n = has.shape[0]
    rows = np.zeros((n, 2, kitlib.INVENTORY_ROWS, kitlib.ROW_FEATURES))
    rows[:, :, :4, 0] = has
    rows[:, :, :4, 1] = tier * has
    rows[:, :, :4, 2] = has
    rows[:, :, :4, 3] = has  # durability is not simulated yet, every item is new
    rows[:, :, 4, 0] = arrows > 0
    rows[:, :, 4, 2] = np.minimum(arrows / kitlib.ARROW_COUNT_SCALE, 2.0)
    rows[:, :, 4, 3] = arrows > 0
    rows[:, :, 9, 0] = shield
    rows[:, :, 9, 2] = shield
    rows[:, :, 9, 3] = shield
    ehas = has[:, ::-1]
    eheld = np.take_along_axis(ehas, eweapon[..., None], axis=-1)[..., 0]
    hand = np.zeros((n, 2, 5))
    hand[..., 0] = ~eheld
    for k in range(4):
        hand[..., k + 1] = eheld & (eweapon == k)
    etier = np.take_along_axis(tier[:, ::-1], eweapon[..., None], axis=-1)[..., 0] * eheld
    # the weapon on the ground nearest to each fighter, within GROUND_SEE blocks
    gp = np.array(w.gw_pos[idx])[:, None]  # (n, 1, 2, 3)
    d = gp - pos[..., None, :]
    dist = np.hypot(d[..., 0], d[..., 2])
    ok = np.array(w.gw_alive[idx])[:, None] & (dist <= kitlib.GROUND_SEE)
    dist = np.where(ok, dist, np.inf)
    k = np.argmin(dist, axis=-1)[..., None]
    near = np.isfinite(np.take_along_axis(dist, k, axis=-1)[..., 0])
    dx = np.take_along_axis(d[..., 0], k, axis=-1)[..., 0]
    dz = np.take_along_axis(d[..., 2], k, axis=-1)[..., 0]
    ground = np.stack([near, np.where(near, (dx * fx + dz * fz) / kitlib.GROUND_SEE, 0.0),
                       np.where(near, (dx * rx + dz * rz) / kitlib.GROUND_SEE, 0.0)], axis=-1)
    return np.concatenate([rows.reshape(n, 2, -1), armor, hand, etier[..., None], shield[:, ::-1, None],
                           armor[:, ::-1], ground], axis=-1)


def terrain(w, ar, pos, fx, fz, rx, rz):
    """The 7 by 7 grid turned to the look direction, the nearest hole or lava, and the danger probes."""
    x = pos[..., 0, None]
    z = pos[..., 2, None]
    sx = x + fx[..., None] * VIEW_I + rx[..., None] * VIEW_J
    sz = z + fz[..., None] * VIEW_I + rz[..., None] * VIEW_J
    grid = arena.cells(w.grid, ar[:, None, None], sx, sz)
    lava = grid == -1
    has = lava.any(axis=-1)
    k = np.argmin(np.where(lava, VIEW_D, np.inf), axis=-1)

    def danger(di, dj):
        px = pos[..., 0] + (fx * di + rx * dj) * 1.2
        pz = pos[..., 2] + (fz * di + rz * dj) * 1.2
        return arena.cells(w.grid, ar[:, None], px, pz) == -1

    return {
        "grid": grid,
        "lavaDist": np.where(has, VIEW_D[k], 5.0),
        "lavaDir": np.where(has, VIEW_DIR[k], 0.0),
        "lavaAhead": danger(1, 0),
        "lavaBehind": danger(-1, 0),
        "lavaLeft": danger(0, -1),
        "lavaRight": danger(0, 1),
    }


def observation(w, v, idx=slice(None)):
    """A bot client's observation: OBS_DIM (114) numbers per side, the 4 trailing slots left at zero. Shape (n, 2, 114)."""
    p = w.prev_action[idx]
    # 60 s scale, rounds can run longer. Counted in ticks so it means the same time at every decision rate
    round_time = np.minimum(w.ticks[idx] / (CLOCK_STEPS * TICKS_PER_STEP), 1.0)[:, None]
    shape = v["dist"].shape
    kind = getattr(w, "kind_inputs", False)
    o = np.zeros(shape + (obs_size(w.gear_inputs, w.habit_inputs, kind),), dtype=np.float64)
    cols = [
        v["yawErr"] / np.pi,
        np.clip(v["pitchErr"] / (np.pi / 2), -1, 1),
        np.clip(v["dist"] / 8, 0, 2),
        np.clip(v["reachDist"] / 4, 0, 2),
        np.clip(v["dy"] / 3, -2, 2),
        v["crosshair"],
        np.clip(v["myVel"][0] * 3, -3, 3),
        np.clip(v["myVel"][1] * 3, -3, 3),
        np.clip(v["myVelY"] * 3, -3, 3),
        np.clip(v["enemyVel"][0] * 3, -3, 3),
        np.clip(v["enemyVel"][1] * 3, -3, 3),
        np.clip(v["enemyVelY"] * 3, -3, 3),
        v["onGround"],
        # enemyOnGround: the bridge infers it from the seen height not changing
        (np.abs(v["enemyVelY"]) < 0.005).astype(np.float32),
        v["hp"] / 20,
        v["enemyHp"] / 20,
        v["charge"],
        v["enemyCharge"],
        v["weapon"] == AXE,
        v["weapon"] == SWORD,
        v["enemyWeapon"] == AXE,
        v["enemyWeapon"] == SWORD,
        v["shieldUp"],
        v["shieldActive"],
        v["shieldCooldown"] / SHIELD_DISABLE_TICKS,
        v["enemyShieldUp"],
        v["enemyShieldActive"],
        v["enemyShieldCooldown"] / SHIELD_DISABLE_TICKS,
        v["enemyFacing"],
        v["enemyFacingAngle"],
        v["enemySprinting"],
        np.minimum(v["sinceIHit"], 40) / 40,
        np.minimum(v["sinceHitMe"], 40) / 40,
        np.minimum(v["sinceShieldDisabled"], 40) / 40,
        np.minimum(v["enemySinceSwing"], 40) / 40,
        np.minimum(v["sinceEnemyWhiff"], 40) / 40,
        np.minimum(v["combo"], 5) / 5,
        np.clip(v["pos"][0] / 12, -1.5, 1.5),
        np.clip(v["pos"][1] / 12, -1.5, 1.5),
        np.clip(v["wallDist"] / 12, 0, 1),
        v["sprinting"],
        round_time,
        np.choose(p[..., 0], [0, 1, -1]),
        np.choose(p[..., 1], [0, -1, 1]),
        p[..., 2],
        p[..., 3],
        YAW_STEPS[p[..., 4]] / 90,
        p[..., 6] / 2,
        p[..., 7],
    ]
    for k, c in enumerate(cols):
        o[..., k] = c
    o[..., 49:98] = v["grid"]
    o[..., 98] = np.minimum(v["lavaDist"], 5) / 5
    o[..., 99] = np.sin(v["lavaDir"])
    o[..., 100] = np.cos(v["lavaDir"])
    o[..., 101] = v["weapon"] == CROSSBOW
    o[..., 102] = v["crossbowLoaded"]
    o[..., 103] = v["crossbowCharge"]
    o[..., 104] = np.minimum(v["arrows"], ARROWS) / ARROWS  # the aim drill's extra arrows look like a normal game
    o[..., 105] = v["enemyWeapon"] == CROSSBOW
    o[..., 106] = v["weapon"] == BOW
    o[..., 107] = v["bowDraw"]
    o[..., 108] = v["enemyWeapon"] == BOW
    o[..., 109] = v["enemyRangedUse"]
    o[..., 110] = np.minimum(v["dist"] / 32, 1.5)
    # 111 to 114 stay 0 in this simulator
    o[..., 115] = v["enemyStill"]
    o[..., 116] = v["clearShot"]
    o[..., 117] = v["arrowNear"]
    o[..., 118] = v["arrowFwd"] / ARROW_SEE_BLOCKS
    o[..., 119] = v["arrowRight"] / ARROW_SEE_BLOCKS
    o[..., 120] = v["enemyLoaded"]
    if "holding" in v:
        # an empty hand on the axe slot holds no axe (the only slot a kit can leave empty in hand, kits.first_slot)
        o[..., 18] *= v["holding"]
        o[..., 20] *= v["enemyHolding"]
    if w.gear_inputs:
        # the gear inputs sit before the 4 trailing inputs, which stay at the end of every observation
        o[..., GEAR_AT:GEAR_AT + kitlib.GEAR_INPUTS] = v["gear"]
    if w.habit_inputs:
        # the enemy habit counters, after the gear inputs and still before the 4 trailing inputs
        at = habit_at(w.gear_inputs)
        o[..., at:at + habitlib.HABIT_INPUTS] = v["habit"]
    if getattr(w, "kind_inputs", False):
        # side 0 meets a mob when the arena has one, side 1 (the mob's own side, or a player) always meets a player
        o[..., 0, kind_at(w.gear_inputs, w.habit_inputs)] = float(w.mob is not None)
    o[~np.isfinite(o)] = 0.0
    return o.astype(np.float32)
