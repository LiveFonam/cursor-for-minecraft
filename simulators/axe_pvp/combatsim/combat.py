"""The server's side of a fight (vanilla 1.21 rules) and the client events each outcome sends back.

Every function works on all arenas at once, with a mask for the arenas where something happens.
Side s is the attacker, d = 1 - s the one being hit. Arrays on the world are (A, 2).
"""

import numpy as np

from .arena import interior_exit, pillar_hit, ray_box
from .observe import shot_aim
from .constants import (SHOT_MISS_TICKS, ARMOR, ARROW_BASE_DAMAGE, ARROW_DRAG, ARROW_GRAVITY, ARROW_HIT_INFLATE, ARROW_INACCURACY,
                        ARROW_SPEED, AXE, BASE_DAMAGE, CHARGE_TICKS, EV, EYE, KNOCKBACK, MOVE_STATES,
                        MOVE_STILL_SPEED, MOVE_WALK_SPEED, PLAYER_H, PLAYER_W,
                        SHIELD_DELAY_TICKS, SHIELD_DISABLE_TICKS, SNEAK_EYE, SNEAK_H,
                        ARROW_SHAKE_TICKS, BOUNCE_BACK, GROUND_ARROWS, HALF, MOB_ARROW_SPEED, MOB_SPREAD,
                        SPRINT_KNOCKBACK, TOUGHNESS, SRV_GROUND_FRICTION, SRV_AIR_FRICTION, SRV_GRAVITY, SRV_Y_DRAG,
                        KB_TRACKER_DELAY)

BLOCK, BREAK = 0, 1
NEAR = 1.5  # the bot client counts a sound as theirs or ours within 1.5 blocks


def armor(dmg, points=ARMOR, toughness=TOUGHNESS):
    """Damage left after armor, full unenchanted diamond unless told otherwise (CombatRules.getDamageAfterAbsorb)."""
    f = np.clip(points - dmg / (2.0 + toughness / 4.0), points * 0.2, 20.0)
    return dmg * (1.0 - f / 25.0)


def attack_damage(weapon, ticks, crit, base=None, full=None):
    """Melee damage before armor from the server's attack strength (ticks since its last reset). base and full are
    the weapon's damage and ticks to a full swing per row when a fighter's kit decides them (kits.py), else the axe
    kit's numbers for each weapon."""
    c = np.clip((ticks + 0.5) / (CHARGE_TICKS[weapon] if full is None else full), 0.0, 1.0)
    dmg = (BASE_DAMAGE[weapon] if base is None else base) * (0.2 + c * c * 0.8)
    return np.where(crit & (c > 0.9), dmg * 1.5, dmg), c


def knockback(vel, on_ground, strength, x, z):
    """LivingEntity.knockback: halve the velocity, push away from direction (x, z), pop up if grounded."""
    n = np.hypot(x, z)
    tiny = n < np.sqrt(1e-5)
    nx = np.where(tiny, 0.0, x / np.where(tiny, 1.0, n)) * strength
    nz = np.where(tiny, 0.0, z / np.where(tiny, 1.0, n)) * strength
    out = vel.copy()
    out[..., 0] = vel[..., 0] / 2 - nx
    out[..., 2] = vel[..., 2] / 2 - nz
    out[..., 1] = np.where(on_ground, np.minimum(0.4, vel[..., 1] / 2 + strength), vel[..., 1])
    return out


def kb_base(w, d):
    """The velocity knockback starts from. A mob lives on the server, its own velocity is that copy. For a player: with
    MCSIM_KB_SERVER or the older MCSIM_SRV_VELOCITY the server's copy of its velocity (world.srv_vel), else the client's
    own velocity as before."""
    if not (getattr(w, "kb_server", False) or getattr(w, "srv_velocity", False)):
        return w.vel[:, d]
    return np.where(w.is_mob[:, d][:, None], w.vel[:, d], w.srv_vel[:, d])


def srv_travel(w, d, v):
    """One server tick of LivingEntity.travel on the server's copy of player d's velocity v (A, 3): ground friction or air
    drag sideways from the ground state the client reported, a floor landing zeroes the height speed, then gravity and
    the 0.98 drag."""
    ground = w.on_ground[:, d]
    out = v.copy()
    f = np.where(ground, SRV_GROUND_FRICTION, SRV_AIR_FRICTION)
    out[:, 0] = v[:, 0] * f
    out[:, 2] = v[:, 2] * f
    y = np.where(ground & (v[:, 1] <= 0.0), 0.0, v[:, 1])
    out[:, 1] = (y - SRV_GRAVITY) * SRV_Y_DRAG
    return out


def schedule_velocity(w, d, m, new_vel, tracker=False):
    """The server's velocity packet for side d. A zombie lives on the server, so its push starts on the next tick. A
    player's packet from a player hit is sent inside the attack and reaches the client before its next tick or the one
    after. With MCSIM_KB_SERVER a mob or arrow hit (tracker) is sent by the entity tracker one tick later, after the
    server ran its own travel on the copy, so the client gets the travelled value 1 or 2 ticks after the hit, and the
    copy keeps it; a player hit leaves the copy as it was (Player.causeExtraKnockback restores it)."""
    kb_server = getattr(w, "kb_server", False)
    if kb_server and tracker:
        new_vel = np.where(w.is_mob[:, d][:, None], new_vel, srv_travel(w, d, new_vel))
        delay = np.where(w.is_mob[:, d], 0, w.rng.integers(KB_TRACKER_DELAY[0], KB_TRACKER_DELAY[1] + 1, w.A))
    else:
        delay = np.where(w.is_mob[:, d], 0, w.rng.integers(0, 2, w.A))
    w.kb_timer[:, d] = np.where(m, delay, w.kb_timer[:, d])
    w.kb_vel[:, d] = np.where(m[:, None], new_vel, w.kb_vel[:, d])
    if getattr(w, "tracker_dirty", False):
        # a knocked mob needs a sync (ServerEntity.sendChanges), so its position goes out at the next tick's start
        w.mob_dirty |= m & w.is_mob[:, d]
    if (kb_server and tracker) or getattr(w, "srv_velocity", False):
        w.srv_vel[:, d] = np.where(m[:, None], new_vel, w.srv_vel[:, d])


def blocked_copy_push(w, d, m, src):
    """A blocked melee hit on player d still moves the server's copy (MCSIM_KB_SERVER): blockedByItem pulls it 0.5
    toward the attacker at src, then hurtServer pushes it 0.4 away, and nothing is sent (ledger row 20)."""
    if not getattr(w, "kb_server", False) or not m.any():
        return
    p = w.pos[:, d]
    v = knockback(w.srv_vel[:, d], w.on_ground[:, d], 0.5, p[:, 0] - src[:, 0], p[:, 2] - src[:, 2])
    v = knockback(v, w.on_ground[:, d], KNOCKBACK, src[:, 0] - p[:, 0], src[:, 2] - p[:, 2])
    keep = m & ~w.is_mob[:, d]
    w.srv_vel[:, d] = np.where(keep[:, None], v, w.srv_vel[:, d])


def equip_event(w, target, m):
    """The other client sees an equipment packet for target (weapon switch, armor or shield durability, crossbow loaded or
    fired). enemy view restarts its switch timer when the weapon kind changed, and after a reset its last weapon is
    unknown, so the first packet of a round always restarts it."""
    o = 1 - target
    wpn = w.weapon[:, target]
    changed = m & (w.ev_last_weapon[:, o] != wpn)
    w.ev_since_switch[:, o] = np.where(changed, 0, w.ev_since_switch[:, o])
    w.ev_last_weapon[:, o] = np.where(m, wpn, w.ev_last_weapon[:, o])


def sound(w, kind, at, m, arrow=False):
    """A shield block or break sound at player `at`. Each client files it under whoever is nearer, the enemy where it sees
    them or itself, when that one is within 1.5 blocks (bridge/probe_client.js onSound). Our arrow into their shield is
    arrows_wasted (arrow_hit), never blocked, which counts melee only as in the bot client."""
    p = w.pos[:, at]
    for listener in (0, 1):
        d_enemy = np.linalg.norm(p - w.seen_pos[:, listener], axis=-1)
        d_me = np.linalg.norm(p - w.pos[:, listener], axis=-1)
        theirs = d_enemy < d_me
        near_enemy = m & theirs & (d_enemy < NEAR)
        near_me = m & ~theirs & (d_me < NEAR)
        ev = w.events[:, listener]
        if kind == BREAK:
            ev[:, EV["shield_breaks"]] += near_enemy
            w.ev_shield_cd[:, listener] = np.where(near_enemy, SHIELD_DISABLE_TICKS, w.ev_shield_cd[:, listener])
        else:
            if not arrow:
                ev[:, EV["blocked"]] += near_enemy
            ev[:, EV["my_blocks"]] += near_me
            w.t_my_block[:, listener] = np.where(near_me, 0, w.t_my_block[:, listener])


def on_hurt(w, d, m):
    """A damage_event for player d reaches both clients (the bot client handler)."""
    s = 1 - d
    w.t_hit_me[:, d] = np.where(m, 0, w.t_hit_me[:, d])
    w.combo[:, d] = np.where(m, 0, w.combo[:, d])
    w.hit_since_my_hit[:, d] |= m
    w.t_i_hit[:, s] = np.where(m, 0, w.t_i_hit[:, s])
    combo = np.where(w.hit_since_my_hit[:, s], 1, w.combo[:, s] + 1)
    w.combo[:, s] = np.where(m, combo, w.combo[:, s])
    w.events[:, s, EV["combo_hits"]] += m & (combo >= 2)
    w.hit_since_my_hit[:, s] &= ~m
    punish = m & (w.t_enemy_whiff[:, s] <= 20)
    w.events[:, s, EV["whiff_punish"]] += punish
    w.t_enemy_whiff[:, s] = np.where(punish, 100, w.t_enemy_whiff[:, s])


def shield_blocks(w, d, src):
    """Whether d's shield stops a hit coming from point src: raised for 5 ticks on the server and the
    source within the front 180 degrees of where d looks."""
    up = (w.using[:, d] == 1) & (w.use_ticks[:, d] >= SHIELD_DELAY_TICKS)
    tx = src[:, 0] - w.pos[:, d, 0]
    tz = src[:, 2] - w.pos[:, d, 2]
    yaw = w.yaw_srv[:, d]
    # The angle test is acos(dot) <= 90 degrees, so only the sign of the dot product matters
    dot = tx * -np.sin(yaw) + tz * -np.cos(yaw)
    return up & (dot >= 0)


def disable_shield(w, d, m):
    """An axe hit on a raised shield: the server drops it for 100 ticks and tells the owner."""
    w.using[:, d] = np.where(m, 0, w.using[:, d])
    w.srv_shield_cd[:, d] = np.where(m, SHIELD_DISABLE_TICKS, w.srv_shield_cd[:, d])
    w.shield_up[:, d] &= ~m
    w.shield_cd[:, d] = np.where(m, SHIELD_DISABLE_TICKS, w.shield_cd[:, d])
    w.t_shield_disabled[:, d] = np.where(m, 0, w.t_shield_disabled[:, d])
    w.events[:, d, EV["my_shield_broken"]] += m
    sound(w, BREAK, d, m)


def estimate_hit(w, d, m, known, blocked):
    """Fair health: side s = 1 - d updates its estimate of d's health from its own hit, using only what a player knows.
    known is the damage before armor it believes it dealt (exact for melee: its weapon, charge and crit, the average
    crit bonus for an arrow). The hurt window comes from its own count since its last full hit (vanilla hurtServer:
    inside the window only a bigger hit counts, by the difference), a shield block deals 0, then the enemy's visible
    armor and the protection its kind is known to wear. Never reads the real health. The simulator has no healing (no
    regeneration, food, golden apples or absorption), so nothing is ever added back."""
    s = 1 - d
    k = np.where(blocked, 0.0, known)
    inside = w.est_win[:, s] > 10
    partial = m & inside
    last = w.est_last[:, s]
    took = m & ~(partial & (k <= last))
    raw = np.where(partial, k - last, k)
    w.est_last[:, s] = np.where(took, k, last)
    w.est_win[:, s] = np.where(m & ~inside, 20, w.est_win[:, s])
    loss = armor(raw, w.armor_points[:, d], w.armor_toughness[:, d]) * (1.0 - w.protection[:, d] / 25.0)
    hit = took & (raw > 0)
    w.enemy_est[:, s] = np.where(hit, np.maximum(w.enemy_est[:, s] - loss, 0.0), w.enemy_est[:, s])


def hurt(w, d, m, amount, blocked, arrow=False, known=None, kind=None):
    """LivingEntity.hurtServer after blocking: hurt invulnerability, armor, and what gets sent back.
    Returns (damage_event, landed). damage_event is a full hit outside the invulnerability window,
    the only kind that sends the hurt event and the velocity packet. landed means the attacker sees
    the hit as successful (not blocked, not ignored). known is what the attacker believes the amount was, for the fair
    health estimate (the amount itself unless told otherwise)."""
    if w.fair_health:
        estimate_hit(w, d, m, amount if known is None else known, blocked)
    inv = w.inv_time[:, d] > 10
    last = w.last_hurt[:, d]
    partial = m & inv
    skip = partial & (amount <= last)
    full_hit = m & ~inv
    raw = np.where(partial, amount - last, amount)
    took = m & ~skip
    w.last_hurt[:, d] = np.where(took, amount, last)
    # A blocked hit still starts the window (with nothing dealt), like vanilla
    w.inv_time[:, d] = np.where(full_hit, 20, w.inv_time[:, d])
    dmg = took & (raw > 0)
    # Protection enchantments come off after armor (getDamageAfterMagicAbsorb), 4% per point
    u = getattr(w, "uhc", None)
    if u is None:
        left = armor(raw, w.armor_points[:, d], w.armor_toughness[:, d]) * (1.0 - w.protection[:, d] / 25.0)
    else:
        # absorption, Protection by damage kind, armor durability and the hurt's exhaustion (uhc.py reduce)
        left = u.reduce(w, d, dmg, raw, kind or ("arrow" if arrow else "melee"))
    w.health[:, d] = np.where(dmg, np.maximum(w.health[:, d] - left, 0.0), w.health[:, d])
    if dmg.any():
        equip_event(w, d, dmg)
    event = full_hit & ~blocked
    block_sound = full_hit & blocked
    if block_sound.any():
        sound(w, BLOCK, d, block_sound, arrow)
    if event.any():
        on_hurt(w, d, event)
    return event, took & ~blocked


def melee(w, s, m, srv_weapon, srv_ticks, sprinting, fall_ok):
    """The server handles an attack packet from side s (Player.attack)."""
    d = 1 - s
    # Only the target has to be alive: the server has no check on the attacker, so an attack sent in the
    # same step as the attacker's own death still lands and both can die (a draw)
    m = m & (w.health[:, d] > 0)
    if not m.any():
        return
    if w.kits is None:
        dmg, c = attack_damage(srv_weapon, srv_ticks, fall_ok)
    else:
        dmg, c = attack_damage(srv_weapon, srv_ticks, fall_ok, base=w.held(w.slot_damage, s, srv_weapon),
                               full=w.held(w.slot_charge, s, srv_weapon))
    if getattr(w, "boosted", False):
        dmg = dmg * w.strength[:, s]  # the memory bots hit harder (opponent.MEMORY_BOOST)
    u = getattr(w, "uhc", None)
    if u is not None:
        dmg = u.melee_damage(w, s, dmg, c, fall_ok & (c > 0.9))  # Strength and Sharpness
    sprint_kb = sprinting & (c > 0.9)
    src = w.pos[:, s]
    blocked = m & shield_blocks(w, d, src)
    # The shield takes durability damage from hits of 3 or more, which other clients see as an equipment change
    worn = blocked & (dmg >= 3)
    if worn.any():
        equip_event(w, d, worn)
    # Disabling uses the item now in hand, even when the damage still comes from the last one
    axe = blocked & (w.weapon[:, s] == AXE)
    if w.kits is not None:
        axe &= w.has_slot[:, s, AXE]  # an empty hand on the axe slot disables nothing
    if axe.any():
        disable_shield(w, d, axe)
    blocked_copy_push(w, d, blocked, src)
    event, landed = hurt(w, d, m, np.where(blocked, 0.0, dmg), blocked)
    if u is not None:
        u.post_attack(w, s, d, landed, event)  # the attacker's exhaustion, Fire Aspect, weapon durability
    if event.any():
        v = knockback(kb_base(w, d), w.on_ground[:, d], KNOCKBACK, w.pos[:, s, 0] - w.pos[:, d, 0],
                      w.pos[:, s, 2] - w.pos[:, d, 2])
        # Player.attack: causeExtraKnockback(getKnockback plus 0.5 on a sprint hit), and getKnockback is the weapon's
        # Knockback levels (enchant.py melee_knockback), so an enchanted hit knocks along the look without a sprint too
        extra = np.where(sprint_kb, SPRINT_KNOCKBACK, 0.0) + (0.0 if u is None else u.melee_knockback(w, s))
        bonus = event & (extra > 0)
        yaw = w.yaw_srv[:, s]
        v2 = knockback(v, w.on_ground[:, d], extra, np.sin(yaw), np.cos(yaw))
        v = np.where(bonus[:, None], v2, v)
        schedule_velocity(w, d, event, v)
    # Player.causeExtraKnockback scales the attacker's velocity by 0.6 after a sprint hit. On the real server that is
    # the attacker's server copy, which its own client never hears about (ledger row 15), so with MCSIM_PLAYER_FIX a
    # player's client keeps its speed. A mob attacker never sprints
    slow = landed & sprint_kb & ~getattr(w, "player_fix", False)
    w.vel[:, s, 0] = np.where(slow, w.vel[:, s, 0] * 0.6, w.vel[:, s, 0])
    w.vel[:, s, 2] = np.where(slow, w.vel[:, s, 2] * 0.6, w.vel[:, s, 2])
    # A blocked hit moves nobody. In 1.21.11 LivingEntity.blockedByItem pushes only the shield holder (0.5, toward the
    # attacker), and only on the server: hurtServer skips markHurt on a blocked hit and returns false, so
    # Player.attack sends no velocity packet and a player's own client never moves


def mob_melee(w, s, m, damage):
    """A zombie on side s hits d (Mob.doHurtTarget): fixed damage with no charge or crit, the shield
    stops it but its axe disables the shield for 5 s (1.21.5+ weapon rules), a blocked hit moves
    nobody, and a hit knocks d back like any hurt."""
    d = 1 - s
    m = m & (w.health[:, d] > 0)
    if not m.any():
        return
    w.events[:, s, EV["hits"]] += m  # a melee hit, like a player's landed swing
    # The swing animation reaches our client like a player's swing
    w.ev_since_swing[:, d] = np.where(m, 0, w.ev_since_swing[:, d])
    w.whiff_check[:, d] = np.where(m, 4, w.whiff_check[:, d])
    blocked = m & shield_blocks(w, d, w.pos[:, s])
    if blocked.any():
        equip_event(w, d, blocked)
        disable_shield(w, d, blocked)
    blocked_copy_push(w, d, blocked, w.pos[:, s])
    event, _ = hurt(w, d, m, np.where(blocked, 0.0, damage), blocked)
    if event.any():
        v = knockback(kb_base(w, d), w.on_ground[:, d], KNOCKBACK, w.pos[:, s, 0] - w.pos[:, d, 0],
                      w.pos[:, s, 2] - w.pos[:, d, 2])
        # a mob's hit reaches the client through the entity tracker (ledger row 1)
        schedule_velocity(w, d, event, v, tracker=True)
    # A blocked zombie is not pushed back either: vanilla has no override of blockedByItem for mobs, so only the player
    # behind the shield gets the server side push that never reaches its client


def fire_arrow(w, s, m, speed=None, crit=None, inherit=False):
    """The crossbow shoots from the eye along the look, at 3.15 blocks a tick with a little spread, always a crit
    arrow. The bow passes its own speed (3 times the draw power) and crit (full draw only)."""
    eye = np.where(w.c_sneak[:, s], SNEAK_EYE, EYE) - 0.1
    yaw, pitch = w.yaw[:, s], w.pitch[:, s]
    look = np.stack([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)], axis=-1)
    spread = ARROW_INACCURACY * (w.rng.random((w.A, 3)) - w.rng.random((w.A, 3)))
    vel = (look + spread) * (ARROW_SPEED if speed is None else np.asarray(speed)[:, None])
    if inherit:
        # vanilla shootFromRotation (the bow): the arrow also gets the shooter's movement, the vertical part only
        # in the air. The crossbow shoots without it (CrossbowItem calls shoot directly)
        mv = w.vel[:, s].copy()
        mv[:, 1] = np.where(w.on_ground[:, s], 0.0, mv[:, 1])
        vel = vel + mv
    if s == 0:
        rows = np.flatnonzero(m)
        widths, pitch, heights = shot_aim(w, 0, rows, np.full(len(rows), inherit))
        # the target's shield raised toward us when the arrow leaves: a shot that will be blocked is not on target
        eye_pos = w.pos[:, 0].copy()
        eye_pos[:, 1] += EYE
        shielded = shield_blocks(w, 1, eye_pos)
        # a pillar between our eye and their chest (observe.py clearShot) stops the arrow too, so the shot is not
        # on target either
        chest = w.pos[:, 1].copy()
        chest[:, 1] += 1.2
        shielded = shielded | (pillar_hit(w.pil, w.pil_ok, eye_pos, chest - eye_pos) < 1.0)
        for i, (a, wd, pt) in enumerate(zip(rows, widths, pitch)):
            w.shot_aim[a] = [round(float(wd), 3), round(float(pt), 3), round(float(heights[i]), 3), int(shielded[a])]
    p = w.pos[:, s].copy()
    p[:, 1] += eye
    # a free slot (no arrow flying, no miss pending), else the oldest one, whose shot then counts as a miss
    busy = w.arr_alive[:, s] | (w.shot_timer[:, s] > 0)
    k = np.where(busy.all(axis=1), np.argmax(w.arr_age[:, s], axis=1), np.argmin(busy, axis=1))
    rows = np.flatnonzero(m)
    ks = k[rows]
    reused = np.zeros_like(w.shot_timer[:, s], dtype=bool)
    reused[rows, ks] = w.shot_timer[rows, s, ks] > 0
    if reused.any():
        w.events[:, s, EV["arrow_misses"]] += reused.sum(axis=1)
        if s == 0:
            log_shots(w, reused, 0)
    d = 1 - s
    w.arr_dist[rows, s, ks] = np.hypot(w.pos[rows, s, 0] - w.pos[rows, d, 0], w.pos[rows, s, 2] - w.pos[rows, d, 2])
    speed = np.hypot(w.vel[rows, s, 0], w.vel[rows, s, 2])
    w.arr_move[rows, s, ks] = np.where(~w.on_ground[rows, s], 3, np.where(speed < MOVE_STILL_SPEED, 0,
                                                                           np.where(speed < MOVE_WALK_SPEED, 1, 2)))
    w.arr_pos[rows, s, ks] = p[rows]
    w.arr_vel[rows, s, ks] = vel[rows]
    w.arr_age[rows, s, ks] = 0
    w.arr_alive[rows, s, ks] = True
    w.arr_crit[rows, s, ks] = True if crit is None else np.asarray(crit)[rows]
    w.arr_bow[rows, s, ks] = inherit  # the bow passes inherit, the crossbow does not
    u = getattr(w, "uhc", None)
    w.arr_base[rows, s, ks] = ARROW_BASE_DAMAGE if u is None else u.arrow_base(w, s, ARROW_BASE_DAMAGE)[rows]  # Power
    if u is not None and u.ench is not None and inherit:
        u.ench.bow_shot(w, s, m)  # the bow pays 1 durability a shot (enchant.py)
    w.arr_pickup[rows, s, ks] = True
    w.shot_timer[rows, s, ks] = SHOT_MISS_TICKS


def fire_mob_arrow(w, m, spec):
    """A skeleton's or pillager's arrow from side 1 (World.ranged_mob_tick): from 0.1 under its eye toward a third
    of the target's height, a fifth of the horizontal distance higher, 1.6 blocks a tick with triangle spread. Base
    damage 2 plus triangle(0.22, 0.574) for a skeleton (NORMAL), a flat 2 for a pillager, Power adds 0.5 per level
    plus 0.5 at impact. Never a crit, never picked up."""
    s, d = 1, 0
    rows = np.flatnonzero(m)
    origin = w.pos[rows, s].copy()
    origin[:, 1] += spec["eye"] - 0.1
    target = w.pos[rows, d].copy()
    target[:, 1] += PLAYER_H / 3
    aim = target - origin
    aim[:, 1] += 0.2 * np.hypot(aim[:, 0], aim[:, 2])
    aim /= np.maximum(np.linalg.norm(aim, axis=1, keepdims=True), 1e-9)
    aim += MOB_SPREAD * (w.rng.random((len(rows), 3)) - w.rng.random((len(rows), 3)))
    vel = aim * MOB_ARROW_SPEED
    busy = w.arr_alive[rows, s]
    k = np.where(busy.all(axis=1), np.argmax(w.arr_age[rows, s], axis=1), np.argmin(busy, axis=1))
    base = 2.0 + (0.22 + 0.57425 * (w.rng.random(len(rows)) - w.rng.random(len(rows))) if spec["weapon"] == "bow" else 0.0)
    if spec["power"]:
        base = base + 0.5 * spec["power"] + 0.5
    w.arr_pos[rows, s, k] = origin
    w.arr_vel[rows, s, k] = vel
    w.arr_age[rows, s, k] = 0
    w.arr_alive[rows, s, k] = True
    w.arr_crit[rows, s, k] = False
    w.arr_bow[rows, s, k] = spec["weapon"] == "bow"
    w.arr_base[rows, s, k] = base
    w.arr_pickup[rows, s, k] = False


def arrow_hit(w, s, k, m, p, v):
    """Side s's arrow in slot k hits d: crit arrow damage from its speed, then the same hurt rules as melee.
    Returns where the arrow did no damage (a shield, or the hurt cooldown): vanilla bounces those back."""
    d = 1 - s
    base = np.ceil(np.linalg.norm(v, axis=-1) * w.arr_base[:, s, k])
    # Crossbow arrows shot by players are always crit arrows, bow arrows only at full draw: up to half again plus 1
    bonus = np.where(w.arr_crit[:, s, k], np.floor(w.rng.random(w.A) * (np.floor(base / 2) + 2)), 0.0)
    amount = base + bonus
    # the shooter can not know the random crit bonus, a player counts its average (0 up to half the base plus 1)
    known = base + np.where(w.arr_crit[:, s, k], (np.floor(base / 2) + 1) / 2, 0.0)
    blocked = m & shield_blocks(w, d, p)
    worn = blocked & (amount >= 3)
    if worn.any():
        equip_event(w, d, worn)
    full, event = hurt(w, d, m, np.where(blocked, 0.0, amount), blocked, arrow=True, known=known)
    u = getattr(w, "uhc", None)
    if u is not None:
        u.arrow_post(w, s, d, full, v)  # Punch, Flame, the bow's durability
    # vanilla LivingEntity.hurt returns true for a partial hit inside the hurt window too, so the arrow is used up and
    # its damage counts as a hit. Only a full hit knocks back
    w.events[:, d, EV["arrows_blocked"]] += m & blocked  # the block drill pays for these
    w.events[:, s, EV["arrows_wasted"]] += m & blocked  # the shooter put it into a raised shield
    bow = w.arr_bow[:, s, k]
    w.events[:, d, EV["arrows_blocked_bow"]] += m & blocked & bow
    w.events[:, s, EV["arrows_wasted_bow"]] += m & blocked & bow
    if event.any():
        w.events[:, s, EV["arrow_hits"]] += event
        w.events[:, s, EV["arrow_hits_bow"]] += event & bow
        w.events[:, s, EV["arrow_hits_weak_bow"]] += event & bow & ~w.arr_crit[:, s, k]
        w.events[:, s, EV["arrow_hits_full"]] += full
        # a combo is the arrow that follows a melee hit and knocks back, a partial hit inside its hurt window does not
        w.events[:, s, EV["arrow_combos"]] += full & (w.t_melee_hit[:, s] <= 20)
        if s == 0:
            hit_slot = np.zeros_like(w.shot_timer[:, s], dtype=bool)
            hit_slot[:, k] = event & (w.shot_timer[:, s, k] > 0)
            log_shots(w, hit_slot, 1)
        w.shot_timer[:, s, k] = np.where(event, 0, w.shot_timer[:, s, k])
        w.events[:, d, EV["arrow_hit_me"]] += event
        w.events[:, d, EV["arrow_hit_me_bow"]] += event & bow
        raised = w.using[:, d] == 1
        late = raised & (w.use_ticks[:, d] < SHIELD_DELAY_TICKS)
        behind = (p[:, 0] - w.pos[:, d, 0]) * -np.sin(w.yaw_srv[:, d]) + (p[:, 2] - w.pos[:, d, 2]) * -np.cos(w.yaw_srv[:, d]) < 0
        w.events[:, d, EV["arrow_hit_me_down"]] += event & ~raised
        w.events[:, d, EV["arrow_hit_me_late"]] += event & late
        w.events[:, d, EV["arrow_hit_me_side"]] += event & raised & ~late & behind
        nv = knockback(kb_base(w, d), w.on_ground[:, d], KNOCKBACK, -v[:, 0], -v[:, 2])
        if u is not None and u.ench is not None:
            nv = u.ench.arrow_knockback(w, s, d, k, full, event, v, nv)  # Punch after the base knockback, and Flame
        # an arrow's hit on a player also goes through hurtServer and the tracker (ledger row 1)
        schedule_velocity(w, d, full, nv, tracker=True)
    return m & ~event


def land_arrows(w, m, at, owner):
    """Arrows of side `owner` that stopped at `at` (A, 3) in arenas m now lie there and can be picked up once they
    settle."""
    rows = np.flatnonzero(m)
    if not len(rows):
        return
    k = w.gr_next[rows] % GROUND_ARROWS
    w.gr_pos[rows, k] = at[rows]
    w.gr_alive[rows, k] = True
    w.gr_shake[rows, k] = ARROW_SHAKE_TICKS
    w.gr_age[rows, k] = 0
    w.gr_owner[rows, k] = owner
    w.gr_next[rows] += 1


def log_shots(w, slots, hit):
    """Adds the agent's (side 0) shots in the marked slots (arenas by arrow slots) to w.shot_log as (distance at the shot,
    shooter movement, hit), each arrow with its own shot."""
    for a, k in zip(*np.nonzero(slots)):
        w.shot_log[a].append([round(float(w.arr_dist[a, 0, k]), 2), MOVE_STATES[w.arr_move[a, 0, k]], hit])


def arrows_tick(w):
    """Moves arrows one server tick: stop on a block, hit the other player if the path crosses their
    box grown by 0.3, then drag and gravity."""
    if not w.arr_alive.any():
        return
    for s, k in ((s, k) for s in (0, 1) for k in range(w.arr_alive.shape[2])):
        m = w.arr_alive[:, s, k]
        if not m.any():
            continue
        d = 1 - s
        p = w.arr_pos[:, s, k].copy()
        v = w.arr_vel[:, s, k].copy()
        t_block = np.minimum(pillar_hit(w.pil, w.pil_ok, p, v), interior_exit(p, v))
        tp = w.pos[:, d]
        h = np.where(w.c_sneak[:, d], SNEAK_H, PLAYER_H)
        inflate = ARROW_HIT_INFLATE
        if getattr(w, "arrow_margin", False):
            # MCSIM_ARROW_MARGIN (ledger row 22, ProjectileUtil.computeMargin): the target box grows by (tickCount
            # minus 2) over 20 up to 0.3, so an arrow's first 3 ticks hit only the box itself and the full margin
            # comes from its 9th tick. arr_age counts the ticks moved so far, which is the arrow's tickCount at the check
            inflate = np.clip((w.arr_age[:, s, k] - 2) / 20.0, 0.0, ARROW_HIT_INFLATE)
        g = inflate + PLAYER_W / 2
        bmin = np.stack([tp[:, 0] - g, tp[:, 1] - inflate, tp[:, 2] - g], axis=-1)
        bmax = np.stack([tp[:, 0] + g, tp[:, 1] + h + inflate, tp[:, 2] + g], axis=-1)
        t_hit = ray_box(p, v, bmin, bmax)
        hit = m & (t_hit <= 1.0) & (t_hit <= t_block) & (w.health[:, d] > 0)
        stop = m & ~hit & (t_block <= 1.0)
        if hit.any():
            bounced = arrow_hit(w, s, k, hit, p, v)
            bounced &= w.arr_pickup[:, s, k]  # a mob's arrow can never be picked up, so it does not lie around
            if bounced.any():
                # back toward the shooter, down on the floor
                back = -v[:, [0, 2]] / np.maximum(np.hypot(v[:, 0], v[:, 2]), 1e-6)[:, None]
                at = p + v * np.minimum(t_hit, 1.0)[:, None]
                at[:, 0] += back[:, 0] * BOUNCE_BACK
                at[:, 2] += back[:, 1] * BOUNCE_BACK
                at[:, 0] = np.clip(at[:, 0], -HALF + 0.2, HALF + 0.8)
                at[:, 2] = np.clip(at[:, 2], -HALF + 0.2, HALF + 0.8)
                at[:, 1] = 100.0
                land_arrows(w, bounced, at, s)
        stop_pick = stop & w.arr_pickup[:, s, k]
        if stop_pick.any():
            land_arrows(w, stop_pick, p + v * np.minimum(t_block, 1.0)[:, None], s)
        np_ = p + v
        nv = v * ARROW_DRAG
        nv[:, 1] -= ARROW_GRAVITY
        w.arr_pos[:, s, k] = np.where(m[:, None], np_, p)
        w.arr_vel[:, s, k] = np.where(m[:, None], nv, v)
        w.arr_age[:, s, k] += m
        w.arr_alive[:, s, k] = m & ~hit & ~stop & (w.arr_age[:, s, k] < 200)
