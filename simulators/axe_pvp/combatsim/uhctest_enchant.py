"""Checks for the enchantments, durability and ping of the UHC modules (combatsim/enchant.py, world.py
MCSIM_PING), the rules of docs/uhc-ledger.md rows 12 and up.
Run: uv run python -m combatsim.uhctest_enchant"""

import os

import numpy as np

from combatsim.uhctest import IDLE, world

PING_VARS = ("MCSIM_PING_TICKS", "MCSIM_PING_JITTER")


def clean():
    for k in PING_VARS:
        os.environ.pop(k, None)


def check_off():
    clean()
    w = world()
    assert w.uhc is None, "no flag, no UHC module"
    w = world(ENCHANTS=1)
    assert w.uhc.ench is not None and w.uhc.items is None
    assert w.uhc.ench.enchants and not w.uhc.ench.durability
    w = world(DURABILITY=1)
    assert not w.uhc.ench.enchants and w.uhc.ench.durability
    from combatsim import enchant, kits
    lv = enchant.kit_levels(kits.KITS["uhc"])
    assert lv[enchant.E["protection"]] == 2 and lv[enchant.E["sharpness"]] == 2 and lv[enchant.E["unbreaking"]] == 3, lv
    assert enchant.kit_levels(kits.KITS["axe"]).sum() == 0
    print("ok   off by default, ENCHANTS and DURABILITY build the module, the uhc kit carries protection 2, sharpness 2, power 1, unbreaking 3")


def check_protection():
    clean()
    w = world(ENCHANTS=1)
    e = w.uhc.ench
    base = w.protection[:, 1].copy()
    e.set_levels(1, protection=4)
    assert np.allclose(e.protection(w, 1, "melee"), base + 16), "Protection IV on 4 pieces is 16 points"
    assert np.allclose(e.protection(w, 1, "arrow"), base + 16)
    e.set_levels(1, protection=4, fire_protection=4)
    assert np.allclose(e.protection(w, 1, "melee"), base + 16) and np.allclose(e.protection(w, 1, "fire"), 20.0), "the cap is 20"
    e.set_levels(1, protection=0, fire_protection=0, feather_falling=4)
    assert np.allclose(e.protection(w, 1, "fall"), base + 12) and np.allclose(e.protection(w, 1, "ender_pearl"), base + 12)
    assert np.allclose(e.protection(w, 1, "melee"), base), "Feather Falling counts on is_fall only"
    e.set_levels(1, projectile_protection=2, blast_protection=1, feather_falling=0)
    assert np.allclose(e.protection(w, 1, "arrow"), base + 16) and np.allclose(e.protection(w, 1, "thrown"), base + 16)
    assert np.allclose(e.protection(w, 1, "explosion"), base + 8) and np.allclose(e.protection(w, 1, "melee"), base)
    e.set_levels(1, projectile_protection=3)
    assert np.allclose(e.protection(w, 1, "arrow"), 20.0), "Projectile Protection III on 4 pieces is 24, capped"
    # through uhc.reduce: a 10.0 fall with Protection IV and Feather Falling IV (28 points, capped at 20) takes 2.0
    e.set_levels(1, protection=4, feather_falling=4, projectile_protection=0, blast_protection=0)
    assert base[0] == 0.0, "the check below assumes the kit's base is 0"
    hp = w.health[:, 1].copy()
    w.uhc.hurt_env(w, 1, np.ones(w.A, dtype=bool), 10.0, "fall")
    assert np.allclose(hp - w.health[:, 1], 2.0), hp - w.health[:, 1]
    # burning time: 1 minus 0.15 a Fire Protection level on each piece, never below 0
    e.set_levels(1, fire_protection=1)
    assert np.allclose(e.burning_time(w, 1), 0.4)
    e.set_levels(1, fire_protection=4)
    assert np.allclose(e.burning_time(w, 1), 0.0)
    print("ok   protection: 1, 2, 2, 2 and 3 points a level on their tags, capped at 20, damage times 1 minus points over 25, burning time 1 minus 0.15 a level a piece")


def check_weapon_enchants():
    clean()
    from combatsim.constants import AXE, BOW, SWORD
    w = world(ENCHANTS=1, TERRAIN=1, FIRE=1)
    e = w.uhc.ench
    w.srv_weapon[:, 0] = SWORD
    dmg = np.full(w.A, 9.0)
    assert np.allclose(e.melee_damage(w, 0, dmg, np.ones(w.A)), 9.0), "no enchantment, no bonus"
    e.set_levels(0, sharpness=5)
    assert np.allclose(e.melee_damage(w, 0, dmg, np.ones(w.A)), 12.0), "Sharpness V adds 1 plus 0.5 times 4 at full charge"
    assert np.allclose(e.melee_damage(w, 0, dmg, np.full(w.A, 0.5)), 10.5), "the charge alone scales the bonus"
    w.srv_weapon[:, 0] = BOW
    assert np.allclose(e.melee_damage(w, 0, dmg, np.ones(w.A)), 9.0), "a bow in hand has no Sharpness"
    w.srv_weapon[:, 0] = AXE
    e.set_levels(0, knockback=2)
    assert np.allclose(e.melee_knockback(w, 0), 2.0), "Knockback II adds 1.0 of strength a level"
    e.set_levels(0, knockback=0, fire_aspect=2)
    t = w.terrain3d
    landed = np.ones(w.A, dtype=bool)
    e.post_attack(w, 0, 1, landed, landed)
    assert (t.fire_ticks[:, 1] == 160).all(), t.fire_ticks[:, 1]
    e.set_levels(0, fire_aspect=1)
    e.post_attack(w, 0, 1, landed, landed)
    assert (t.fire_ticks[:, 1] == 160).all(), "igniteForTicks only ever raises the count"
    t.fire_ticks[:, 1] = 0
    e.set_levels(1, fire_protection=4)
    e.set_levels(0, fire_aspect=2)
    e.post_attack(w, 0, 1, landed, landed)
    assert (t.fire_ticks[:, 1] == 0).all(), "Fire Protection IV on 4 pieces puts the burning time at 0"
    e.set_levels(1, fire_protection=1)
    e.post_attack(w, 0, 1, landed, landed)
    assert (t.fire_ticks[:, 1] == 64).all(), t.fire_ticks[:, 1]  # ceil(160 times 0.4)
    # the bow: Power on the base damage, Punch along the arrow's direction, Flame lights the target 100 ticks
    w.weapon[:, 0] = BOW
    assert np.allclose(e.arrow_base(w, 0, 2.0), 2.0)
    e.set_levels(0, power=5)
    assert np.allclose(e.arrow_base(w, 0, 2.0), 5.0), "Power V adds 1 plus 0.5 times 4"
    e.set_levels(0, power=1)
    assert np.allclose(e.arrow_base(w, 0, 2.0), 3.0)
    t.fire_ticks[:, 1] = 0
    e.set_levels(1, fire_protection=0)
    e.set_levels(0, punch=2, flame=1)
    w.arr_bow[:, 0, 0] = True
    w.arr_age[:, 0, 0] = 10
    v = np.tile([0.5, -0.1, 0.0], (w.A, 1))
    nv = np.zeros((w.A, 3))
    out = e.arrow_knockback(w, 0, 1, 0, landed, landed, v, nv)
    assert np.allclose(out[:, 0], 1.2) and np.allclose(out[:, 1], 0.1) and np.allclose(out[:, 2], 0.0), out[0]
    assert (t.fire_ticks[:, 1] == 100).all(), t.fire_ticks[:, 1]
    w.arr_bow[:, 0, 0] = False
    assert np.allclose(e.arrow_knockback(w, 0, 1, 0, landed, landed, v, nv), 0.0), "a crossbow arrow has neither"
    print("ok   Sharpness 1 plus 0.5 a level times the charge, Knockback 1.0 a level, Fire Aspect 80 ticks a level through the burning time, Power 1 plus 0.5 a level, Punch 0.6 a level, Flame 100 ticks")


def check_durability():
    clean()
    from combatsim import enchant, kits
    from combatsim.constants import AXE, BOW, SWORD
    I = enchant.I
    w = world(DURABILITY=1)
    e = w.uhc.ench
    e._ensure(w)
    assert list(e.dura[0, 0]) == [363, 528, 495, 429, 1561, 1561, 384, 336, 0], list(e.dura[0, 0])
    assert e.alive[0, 0, :8].all() and not e.alive[0, 0, I["rod"]]
    m = np.ones(w.A, dtype=bool)
    e.hurt_armor(w, 0, m, np.full(w.A, 8.0), "melee")
    assert list(e.dura[0, 0, :4]) == [361, 526, 493, 427], "each piece pays max(1, floor(8 over 4))"
    e.hurt_armor(w, 0, m, np.full(w.A, 1.0), "melee")
    assert list(e.dura[0, 0, :4]) == [360, 525, 492, 426], "at least 1"
    w.srv_weapon[:, 0] = SWORD
    e.post_attack(w, 0, 1, m, m)
    assert e.dura[0, 0, I["sword"]] == 1560 and e.dura[0, 0, I["axe"]] == 1561
    w.srv_weapon[:, 0] = AXE
    e.post_attack(w, 0, 1, m, m)
    assert e.dura[0, 0, I["axe"]] == 1559, "the axe pays 2 a hit"
    w.weapon[:, 0] = BOW
    e.bow_shot(w, 0, m)
    assert e.dura[0, 0, I["bow"]] == 383
    # a broken helmet leaves the armor: diamond 3, 8, 6, 3 become 17 points and 6 toughness
    pts, tough = w.armor_points[0, 0], w.armor_toughness[0, 0]
    assert pts == 20 and tough == 8.0, (pts, tough)
    e.dura[:, 0, I["helmet"]] = 1
    e.hurt_armor(w, 0, m, np.full(w.A, 4.0), "melee")
    assert not e.alive[0, 0, I["helmet"]] and e.dura[0, 0, I["helmet"]] == 0
    assert w.armor_points[0, 0] == 17 and w.armor_toughness[0, 0] == 6.0, (w.armor_points[0, 0], w.armor_toughness[0, 0])
    # a broken sword fights as a fist
    w.srv_weapon[:, 0] = SWORD
    e.dura[:, 0, I["sword"]] = 1
    e.post_attack(w, 0, 1, m, m)
    assert not e.alive[0, 0, I["sword"]] and not w.has_slot[0, 0, SWORD] and w.slot_damage[0, 0, SWORD] == kits.FIST[0]
    assert (e.melee_item(w, 0) == -1).all(), "a broken sword is no weapon for the enchantments either"
    # the next round restores the kit
    w.reset_all()
    e._ensure(w)
    assert e.alive[0, 0, :8].all() and e.dura[0, 0, I["helmet"]] == 363 and w.armor_points[0, 0] == 20
    # Unbreaking: armor keeps a point with chance 2L over (5L plus 5), the rest with L over (L plus 1)
    e.set_levels(0, unbreaking=3)
    take = e.unbreaking_keep(w, 0, I["helmet"], np.full(w.A, 1000), m)
    assert abs(take.mean() - 700) < 40, take.mean()  # 0.3 removed
    take = e.unbreaking_keep(w, 0, I["sword"], np.full(w.A, 1000), m)
    assert abs(take.mean() - 250) < 40, take.mean()  # 0.75 removed
    e.set_levels(0, unbreaking=1)
    take = e.unbreaking_keep(w, 0, I["boots"], np.full(w.A, 1000), m)
    assert abs(take.mean() - 800) < 40, take.mean()  # 2 over 10
    print("ok   durability: diamond 363, 528, 495, 429, 1561, 384, 336, armor pays max(1, floor(d over 4)), sword 1, axe 2, bow 1, a broken piece leaves 17 points, a broken sword a fist, Unbreaking 0.3 and 0.75 at III")


def first_move_step(w):
    a = np.tile(IDLE, (w.A, 1))
    a[:, 0] = 1
    x0 = w.pos[0, 0, 0]
    for i in range(1, 12):
        w.step(a)
        if abs(w.pos[0, 0, 0] - x0) > 1e-9:
            return i
    return None


def view_lag(w, n):
    """Mean age in ticks of side 0's view of side 1 over n ticks, side 1 moved 0.01 a tick by hand."""
    w.vel[:] = 0.0  # no momentum from earlier steps, and 10 ticks fill the history before the first reading
    lags = []
    for i in range(n + 10):
        w.pos[:, 1, 0] += 0.01
        w.tick()
        if i >= 10:
            lags.append((w.pos[0, 1, 0] - w.seen_pos[0, 0, 0]) / 0.01)
    return float(np.mean(lags))


def check_ping():
    clean()
    from combatsim.world import HIST
    w = world()
    assert w.ping_ticks is None and w.hist == HIST
    w.delay[:] = 0
    assert first_move_step(w) == 1
    w = world(PING=1, PING_TICKS="4,4", PING_JITTER=0)
    assert w.ping_ticks == (4, 4) and w.ping_jitter == 0 and w.hist == HIST + 4
    assert (w.delay_ticks == 4).all()
    # the view first (step() lets the opponent brain move side 1, which would spoil the lag reading)
    w.delay_ticks[:] = 0
    lag0 = view_lag(w, 8)
    w.delay_ticks[:] = 4
    lag4 = view_lag(w, 8)
    assert abs(lag4 - lag0 - 4.0) < 1e-6, (lag0, lag4)
    w.delay[:] = 0
    assert first_move_step(w) == 3, "4 ticks of ping are 2 decisions at 10 a second"
    clean()
    os.environ["MCSIM_PING_JITTER"] = "2"
    os.environ["MCSIM_PING_TICKS"] = "4,4"
    w = world(PING=1, PING_TICKS="4,4", PING_JITTER=2)
    assert w.hist == HIST + 6 and w.qbuf.shape[2] >= 8
    w.delay_ticks[:] = 0
    lag0 = view_lag(w, 40)
    w.delay_ticks[:] = 4
    lag4 = view_lag(w, 40)
    # the jitter of 0 to 2 (mean 1) ages every reading, so the base lag is about 1.5 and the baseline still adds 4
    assert abs(lag0 - 1.5) < 0.5 and abs(lag4 - lag0 - 4.0) < 0.6, (lag0, lag4)
    clean()
    print("ok   ping: MCSIM_PING_TICKS=4,4 delays the action 2 decisions and ages the view 4 ticks, jitter 0 to 2 adds 1 on average")


def main():
    check_off()
    check_protection()
    check_weapon_enchants()
    check_durability()
    check_ping()
    print("all uhc enchant checks pass")


if __name__ == "__main__":
    main()
