"""Checks for the UHC status mechanics (combatsim/uhc.py): off by default, and on, the rules of docs/uhc-ledger.md.
Run: uv run python -m combatsim.uhctest"""

import os

import numpy as np

IDLE = np.array([0, 0, 0, 0, 6, 5, 0, 0, 0, 0, 0])
FLAGS = ("MCSIM_HUNGER", "MCSIM_REGEN", "MCSIM_GAPPLE", "MCSIM_POTIONS", "MCSIM_UHC_ALL", "MCSIM_TERRAIN", "MCSIM_FLUIDS",
         "MCSIM_FIRE", "MCSIM_FALL", "MCSIM_BLOCKS", "MCSIM_ROD", "MCSIM_PEARL", "MCSIM_COBWEB", "MCSIM_ENCHANTS",
         "MCSIM_DURABILITY", "MCSIM_PING")


def world(n=4, **flags):
    for k in FLAGS:
        os.environ.pop(k, None)
    for k, v in flags.items():
        os.environ[f"MCSIM_{k}"] = str(v)
    from combatsim.world import World
    w = World(n, seed=3, terrain="flat", max_steps=10_000)
    w.reset_all()
    w.set_mob(None)
    w.pos[:, 0] = [0.5, 100.0, 0.5]
    w.pos[:, 1] = [-12.0, 100.0, -12.0]
    w.vel[:] = 0.0
    return w


def ticks(w, n, acts=None):
    a = np.tile(IDLE, (w.A, 1)) if acts is None else acts
    for _ in range(n // 2):
        w.step(a)


def hp_events(w, n, side=0):
    """Health changes of side 0 over n ticks as (tick, delta)."""
    out = []
    last = w.health[:, side].copy()
    for t in range(1, n + 1):
        w.tick()
        d = w.health[0, side] - last[0]
        if abs(d) > 1e-9:
            out.append((t, round(float(d), 3)))
        last = w.health[:, side].copy()
    return out


def check_off():
    w = world()
    assert w.uhc is None, "every flag off must leave World.uhc None"
    assert not w.use_slow.any()
    w.health[:, 0] = 10.0
    ticks(w, 200)
    assert w.health[0, 0] == 10.0, "no healing without the flags"
    print("ok   off by default: no uhc object, no healing, no slowdown")


def check_gapple():
    w = world(GAPPLE=1)
    u = w.uhc
    w.health[:, 0] = 10.0
    m = np.ones(w.A, dtype=bool)
    assert u.start_eat(w, 0, m).all() and u.gapples[0, 0] == 8, "the apple leaves the stack when the eat completes"
    assert w.use_slow[0, 0] and w.using[0, 0] == 4
    ev = hp_events(w, 120)
    assert ev == [(33, 1.0), (58, 1.0), (83, 1.0), (108, 1.0)], ev
    assert u.absorption[0, 0] == 4.0 and u.duration[0, 0, 1] > 0 and u.gapples[0, 0] == 7, (u.absorption[0, 0], u.duration[0, 0])
    assert u.food[0, 0] == 20 and abs(u.saturation[0, 0] - 14.6) < 1e-9, (u.food[0, 0], u.saturation[0, 0])
    assert not w.use_slow[0, 0] and w.using[0, 0] == 0
    # absorption goes first: a 6.0 magic hit takes 4 of absorption and 2 of health, and the effect ends with it
    hp = w.health[0, 0]
    u.hurt_env(w, 0, m, 6.0, "magic")
    assert u.absorption[0, 0] == 0.0 and abs(w.health[0, 0] - (hp - 2.0)) < 1e-9, (u.absorption[0, 0], w.health[0, 0])
    w.tick()
    assert u.duration[0, 0, 1] == 0, "the absorption effect ends when its amount is gone"
    # a second apple refills the absorption
    u.start_eat(w, 0, m)
    ticks(w, 34)
    assert u.absorption[0, 0] == 4.0
    print("ok   golden apple: 32 ticks, 4 food and 9.6 saturation, Regeneration II heals at 33, 58, 83 and 108, absorption 4 goes first and refills")


def check_regen_and_hunger():
    w = world(REGEN=1)
    u = w.uhc
    assert u.hunger, "REGEN needs the food state"
    w.health[:, 0] = 10.0
    u.saturation[:, 0] = 20.0
    ev = hp_events(w, 100)
    assert ev == [(10 * k, 1.0) for k in range(1, 11)], ev
    # each saturated heal costs 6 exhaustion, 4 of which take 1 saturation per tick
    assert u.saturation[0, 0] < 20.0 - 10 and u.saturation[0, 0] >= 20.0 - 16, u.saturation[0, 0]
    # the unsaturated heal: 1 every 80 ticks at food 18 or more, 6 exhaustion each
    w.health[:, 0] = 10.0
    u.saturation[:, 0] = 0.0
    u.food[:, 0] = 18
    u.exhaustion[:, 0] = 0.0
    u.food_timer[:, 0] = 0
    ev = hp_events(w, 160)
    # the heal's 6 exhaustion takes the last saturation then 1 food, and at 17 food the branch closes
    assert ev == [(80, 1.0)], ev
    assert u.food[0, 0] == 17 and u.exhaustion[0, 0] == 2.0, (u.food[0, 0], u.exhaustion[0, 0])
    # starvation: 1 damage every 80 ticks at 0 food, never below 1
    w.health[:, 0] = 2.0
    u.food[:, 0] = 0
    u.food_timer[:, 0] = 0
    ev = hp_events(w, 170)
    assert ev == [(80, -1.0)], ev
    # sprinting costs 0.1 a block, a sprint jump 0.2
    w = world(HUNGER=1)
    u = w.uhc
    a = np.tile(IDLE, (w.A, 1))
    a[:, 0] = 1
    a[:, 2] = 1
    x0 = w.pos[0, 0, 0]
    ticks(w, 40, a)
    walked = abs(w.pos[0, 0, 0] - x0)
    assert walked > 8 and abs(u.exhaustion[0, 0] - 0.1 * walked) < 0.05, (walked, u.exhaustion[0, 0])
    print("ok   natural regeneration: saturated 1 every 10 ticks, unsaturated 1 every 80 at food 18, starvation 1 every 80, sprint exhaustion 0.1 a block")


def check_potions():
    from combatsim import uhc
    w = world(POTIONS=1, TERRAIN=1, FIRE=1)
    u = w.uhc
    m = np.ones(w.A, dtype=bool)
    u.potion_count[:, 0, uhc.POTION_ID["healing"]] = 1
    w.health[:, 0] = 10.0
    assert u.start_drink(w, 0, m, "healing").all()
    ev = hp_events(w, 40)
    assert ev == [(32, 4.0)], ev
    # poison: 1 every 25 ticks from the first tick, stops at 1 health
    u.potion_count[:, 0, uhc.POTION_ID["strong_poison"]] = 1
    w.health[:, 0] = 3.0
    u.start_drink(w, 0, m, "strong_poison")
    ev = hp_events(w, 100)
    assert ev == [(33, -1.0), (45, -1.0)], ev
    # speed: 1.2 times the ground speed
    u.potion_count[:, 0, uhc.POTION_ID["swiftness"]] = 1
    w.health[:, 0] = 20.0
    u.start_drink(w, 0, m, "swiftness")
    ticks(w, 34)
    assert abs(u.speed_mult[0, 0] - 1.2) < 1e-9
    a = np.tile(IDLE, (w.A, 1))
    a[:, 0] = 1
    x0 = w.pos[0, 0, 0]
    ticks(w, 40, a)
    fast = abs(w.pos[0, 0, 0] - x0)
    w2 = world(POTIONS=1)
    ticks(w2, 40, a)
    slow = abs(w2.pos[0, 0, 0] - 0.5)
    assert abs(fast / slow - 1.2) < 0.03, (fast, slow)
    # strength: plus 3 on the attribute, scaled by the charge
    from combatsim import combat
    w = world(POTIONS=1)
    u = w.uhc
    u.apply_effect(w, 0, m, uhc.STRENGTH, 3600, 0)
    dmg = u.melee_damage(w, 0, np.full(w.A, 9.0), np.ones(w.A), np.zeros(w.A, dtype=bool))
    assert np.allclose(dmg, 12.0), dmg
    # fire resistance: no lava damage, still burning
    w = world(POTIONS=1, TERRAIN=1, FLUIDS=1, FIRE=1)
    u = w.uhc
    u.apply_effect(w, 0, m, uhc.FIRE_RESISTANCE, 3600, 0)
    w.tick()
    assert w.terrain3d.fire_res[0, 0]
    # splash scaling: a hit at the feet heals 4, one 2.3 blocks away about 2
    w = world(POTIONS=1)
    u = w.uhc
    w.health[:, 0] = 10.0
    kinds = np.full(w.A, uhc.POTION_ID["healing"])
    at = w.pos[:, 0].copy()
    u.splash(w, 0, m, at, kinds, np.full(w.A, 5))
    assert np.allclose(w.health[:, 0], 14.0), w.health[:, 0]
    at[:, 0] += 2.3
    u.splash(w, 0, m, at, kinds, np.full(w.A, 5))
    assert np.allclose(w.health[:, 0], 16.0), w.health[:, 0]
    _ = combat
    print("ok   potions: healing 4 at tick 32, strong poison 1 every 12 ticks to 1 health, swiftness 1.2 speed, strength plus 3, fire resistance, splash scaled by distance")


def check_profile():
    w = world(UHC_ALL=1, REGEN=0)
    u = w.uhc
    assert u is not None and w.terrain3d is not None and u.gapple and u.potions and u.hunger and not u.regen
    print("ok   MCSIM_UHC_ALL turns every flag and the terrain profile on, an explicit MCSIM_REGEN=0 wins")


if __name__ == "__main__":
    check_off()
    check_gapple()
    check_regen_and_hunger()
    check_potions()
    check_profile()
    print("all uhc checks pass")
