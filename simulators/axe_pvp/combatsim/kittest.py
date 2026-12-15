"""Checks for the random kits and the gear inputs. Run with uv run python -m combatsim.kittest

Covers the kit draws (every kit appears, uneven gear in about a third of rounds), the observation size with the flags
off (exactly the old 125) and on, the weapon slot masks, empty slots and the shield in the world, fist and wooden
weapon damage, and the wooden axe pickup.
"""

import sys

import numpy as np

from . import SimVecEnv
from .constants import ACTION_DIMS, AXE, BOW, CROSSBOW, IDLE_ACTION, OBS_DIM, SWORD
from .kits import GEAR_INPUTS, KIT_NAMES, KITS, UNEVEN, check_floor, draw_kits, kit_list, slot_stats
from .observe import GEAR_AT
from .selftest import act, check, close, place, step, FAILS
from .world import World

WEAPON_AT = int(np.sum(ACTION_DIMS[:8]))


def kit_world(kit0, kit1, flat=True):
    """One arena, both fighters 2 blocks apart facing each other, side 0 on kit0 and side 1 on kit1."""
    w = World(1, terrain="flat" if flat else "obstacles", seed=0, ping=(0, 0), kits=[kit0, kit1], kit_uneven=0.0)
    w.reset_all()
    for s, name in ((0, kit0), (1, kit1)):
        force_kit(w, s, name)
    place(w, [-1.0, 100, 0.5], [1.0, 100, 0.5])
    return w


def force_kit(w, s, name):
    from . import kits
    kit = KITS[name]
    has, dmg, charge, tier = slot_stats(kit)
    w.kit_id[0, s] = w.kits.index(name)
    w.has_slot[0, s], w.slot_damage[0, s], w.slot_charge[0, s], w.slot_tier[0, s] = has, dmg, charge, tier
    w.has_shield[0, s] = bool(kit.get("shield"))
    w.arrows[0, s] = kit.get("arrows", 0)
    _, points, tough, tiers = kits.armor_of(kit)
    w.armor_points[0, s], w.armor_toughness[0, s], w.armor_tier[0, s] = points, tough, tiers
    w.weapon[0, s] = w.srv_weapon[0, s] = kits.first_slot(has)
    w.gw_alive[0, s] = False


def test_draws():
    rng = np.random.default_rng(0)
    names = kit_list(None)
    check("no names means all six kits", names == list(KIT_NAMES) and len(names) == 6)
    d = draw_kits(rng, names, 60000)
    counts = np.bincount(d[:, 0], minlength=6) / len(d)
    check("every kit drawn about equally for side 0", np.all(np.abs(counts - 1 / 6) < 0.01), str(np.round(counts, 3)))
    counts1 = np.bincount(d[:, 1], minlength=6) / len(d)
    check("and for side 1", np.all(np.abs(counts1 - 1 / 6) < 0.01), str(np.round(counts1, 3)))
    uneven = np.mean(d[:, 0] != d[:, 1])
    check("different kits in about a third of rounds", abs(uneven - UNEVEN) < 0.01, f"{uneven:.3f}")
    one = draw_kits(rng, ["sword"], 100)
    check("a single kit is always even", np.all(one == 0))
    none = draw_kits(rng, names, 10000, uneven=0.0)
    check("uneven 0 gives both sides the same kit", np.all(none[:, 0] == none[:, 1]))
    try:
        kit_list(["laser"])
        check("an unknown kit name is refused", False)
    except ValueError:
        check("an unknown kit name is refused", True)
    w = World(64, seed=1, kits=[])
    w.reset_all()
    check("a world draws kits for both sides", (w.kit_id >= 0).all())
    w2 = World(64, seed=1, kits=[])
    w2.reset_all()
    check("same seed, same kits", np.array_equal(w.kit_id, w2.kit_id))
    plain = World(64, seed=1)
    plain.reset_all()
    check("the arenas draw the same terrain with kits on or off", np.array_equal(plain.grid, w.grid)
          and np.array_equal(plain.pos, w.pos))
    sword = w.kits.index("sword")
    rows = np.flatnonzero(w.kit_id[:, 0] == sword)
    check("a sword kit has only the sword", len(rows) > 0 and (w.has_slot[rows, 0] == [False, True, False, False]).all()
          and (w.weapon[rows, 0] == SWORD).all() and not w.has_shield[rows, 0].any() and (w.arrows[rows, 0] == 0).all())
    empty = w.kits.index("empty")
    rows = np.flatnonzero(w.kit_id[:, 0] == empty)
    check("an empty hands kit gets a wooden axe on the ground and no armor", len(rows) > 0
          and w.gw_alive[rows, 0].all() and (w.armor_points[rows, 0] == 0).all())
    check("the axe lies on a floor block between the spawn and the middle", len(rows) > 0 and all(
        abs(w.gw_pos[a, 0, 0]) < abs(w.pos[a, 0, 0]) and w.grid[a, int(np.floor(w.gw_pos[a, 0, 0])) + 20,
                                                                   int(np.floor(w.gw_pos[a, 0, 2])) + 20] == 0
        for a in rows))


def test_floor():
    """The kit floor: 10,000 rounds at floor 0.4 give the axe duel about 0.4 plus its share inside the random draw (a sixth
    of rounds times the two thirds that are even, so 0.4 + 0.6 / 9)."""
    names = kit_list(None)
    axe = names.index("axe")
    n, floor = 10000, 0.4
    d = draw_kits(np.random.default_rng(7), names, n, floor=floor)
    duel = np.mean((d[:, 0] == axe) & (d[:, 1] == axe))
    inside = (1 - UNEVEN) / len(names)
    want = floor + (1 - floor) * inside
    print(f"    axe against axe {duel:.4f} of {n:,} rounds, expected {want:.4f} (floor {floor} plus {1 - floor:.1f} "
          f"times {inside:.4f} inside the draw)")
    check("floor 0.4 gives the axe duel about 0.4 plus its share inside the draw", abs(duel - want) < 0.015)
    rest = d[~((d[:, 0] == axe) & (d[:, 1] == axe))]
    check("the other rounds still use every kit", set(np.unique(rest[:, 0])) == set(range(len(names))))
    plain = draw_kits(np.random.default_rng(7), names, n)
    zero = draw_kits(np.random.default_rng(7), names, n, floor=0.0)
    base = np.mean((plain[:, 0] == axe) & (plain[:, 1] == axe))
    print(f"    floor 0: axe against axe {base:.4f}, expected {inside:.4f}")
    check("floor 0 draws exactly the same kits as before", np.array_equal(plain, zero))
    full = draw_kits(np.random.default_rng(7), names, 1000, floor=1.0)
    check("floor 1 is always the axe duel", np.all(full == axe))
    for bad_names, bad_floor in ((["sword", "bow"], 0.4), (names, 1.5)):
        try:
            check_floor(bad_names, bad_floor)
            check(f"a floor of {bad_floor} with {', '.join(bad_names)} is refused", False)
        except ValueError:
            check(f"a floor of {bad_floor} with {', '.join(bad_names)} is refused", True)
    w = World(256, seed=3, kits=[], kit_floor=0.4)
    w.reset_all()
    wd = np.mean((w.kit_id[:, 0] == axe) & (w.kit_id[:, 1] == axe))
    check("a world with kit_floor 0.4 hands out the axe duel near that share", abs(wd - want) < 0.1, f"{wd:.3f}")


def test_obs_size():
    off = SimVecEnv(arenas=4, seed=2)
    o = off.reset()
    check("flags off: 125 numbers, as before", o.shape == (4, 125) and off.obs_dim == OBS_DIM
          and OBS_DIM == 125)
    on = SimVecEnv(arenas=4, seed=2, kits=[])
    o2 = on.reset()
    check("kits on: 125 plus the gear inputs", o2.shape == (4, OBS_DIM + GEAR_INPUTS) and GEAR_INPUTS == 58
          and on.obs_dim == OBS_DIM + GEAR_INPUTS)
    gear = SimVecEnv(arenas=4, seed=2, gear_inputs=True)
    o3 = gear.reset()
    check("gear inputs alone, same size, axe kit everywhere", o3.shape == o2.shape and (gear.world.has_slot.all()))
    check("gear inputs alone keep the old 121 numbers exactly",
          np.array_equal(o3[:, :GEAR_AT], o[:, :GEAR_AT]) and np.array_equal(o3[:, -4:], o[:, -4:]))
    for _ in range(30):
        a = np.tile(IDLE_ACTION, (4, 1))
        o, *_ = off.step(a)
        o3, *_ = gear.step(a)
    check("and still after 30 steps", np.array_equal(o3[:, :GEAR_AT], o[:, :GEAR_AT]))
    g = o3[0, GEAR_AT:GEAR_AT + GEAR_INPUTS]
    inv = g[:40].reshape(10, 4)
    check("axe kit inventory: 4 weapons, 6 arrows, the shield, 4 empty rows",
          inv[:4, 0].tolist() == [1, 1, 1, 1] and close(inv[4, 2], 6 / 16, 1e-6) and inv[9, 0] == 1
          and not inv[5:9].any(), str(inv))
    check("diamond armor reads 1 on every piece, own and enemy", (g[40:44] == 1).all() and (g[51:55] == 1).all())
    check("enemy holds the axe (one hot) with a diamond tier, and a shield",
          g[44:49].tolist() == [0, 1, 0, 0, 0] and g[49] == 1 and g[50] == 1)
    check("no weapon on the ground", not g[55:].any())
    check("the 4 trailing inputs stay last", on.obs_dim - 4 == GEAR_AT + GEAR_INPUTS)


def test_masks():
    env = SimVecEnv(arenas=32, seed=4, kits=["sword", "bow", "axe"])
    env.reset()
    m = env.action_masks()
    w = env.world
    ok = True
    for i in range(32):
        weapons = m[i, WEAPON_AT:WEAPON_AT + 5]
        ok &= weapons[0] and (weapons[1:] == w.has_slot[i, 0]).all()
    check("empty slots are masked, keep is always allowed", ok)
    check("other action parts are not masked", m[:, :WEAPON_AT].all() and m[:, WEAPON_AT + 5:].all())
    env = SimVecEnv(arenas=32, seed=4, kits=["sword", "bow"])
    env.reset()
    m = env.action_masks()
    check("every weapon choice row still has an option", m[:, WEAPON_AT:WEAPON_AT + 5].any(axis=1).all())
    check("and empty slots stay hidden", not (m[:, WEAPON_AT + 1:WEAPON_AT + 5] & ~env.world.has_slot[:, 0]).any())
    # the world refuses a switch to an empty slot (scripted bots and copies get no mask)
    w = kit_world("sword", "sword")
    step(w, act(slot=1), act(slot=4))
    check("the world ignores a switch to an empty slot", w.weapon[0, 0] == SWORD and w.weapon[0, 1] == SWORD)
    w = kit_world("axe", "axe")
    step(w, act(slot=2))
    check("a switch to a slot the kit has works", w.weapon[0, 0] == SWORD)
    w = kit_world("sword", "axe")
    for _ in range(4):
        step(w, act(use=1))
    check("no shield, no block", not w.shield_up[0, 0] and w.using[0, 0] == 0)
    w = kit_world("crossbow_shield", "axe")
    step(w, act(slot=3))
    for _ in range(4):
        step(w, act(use=1))
    check("the crossbow kit loads its crossbow", w.weapon[0, 0] == CROSSBOW and (w.charging[0, 0] or w.loaded[0, 0]))


def melee_damage(kit0, ticks=40):
    """Health side 1 loses from one full charge hit by side 0 (no crit), on its kit (side 1 wears no armor)."""
    w = kit_world(kit0, "empty")
    w.gw_alive[0] = False
    for _ in range(ticks // 2):
        step(w)
    before = w.health[0, 1]
    step(w, act(attack=1))
    return before - w.health[0, 1]


def test_damage():
    check("diamond sword on no armor deals 7", close(melee_damage("sword"), 7.0, 1e-6), f"{melee_damage('sword')}")
    check("diamond axe deals 9", close(melee_damage("axe"), 9.0, 1e-6))
    check("wooden axe deals 7", close(melee_damage("wooden"), 7.0, 1e-6))
    check("a fist deals 1", close(melee_damage("empty"), 1.0, 1e-6), f"{melee_damage('empty')}")
    check("the bow kit punches with a fist too", close(melee_damage("bow"), 1.0, 1e-6))
    # leather armor (7 points) against a diamond sword, against diamond armor (20 points, 8 toughness)
    w = kit_world("sword", "wooden")
    for _ in range(20):
        step(w)
    before = w.health[0, 1]
    step(w, act(attack=1))
    leather = before - w.health[0, 1]
    check("leather armor (7 points) turns a 7 damage hit into 7 x (1 - 3.5 / 25) = 6.02",
          close(leather, 7 * (1 - (7 - 7 / 2) / 25), 1e-6), f"{leather}")
    w = kit_world("empty", "axe")
    w.gw_alive[0] = False
    w.weapon[0, 0] = AXE
    for _ in range(20):
        step(w, opp=act(use=1))
    shield_cd = w.srv_shield_cd[0, 1]
    step(w, act(attack=1), act(use=1))
    check("an empty hand on a raised shield disables nothing", w.srv_shield_cd[0, 1] == shield_cd == 0)
    obs, opp = w.observe_all()
    check("an empty hand does not read as holding an axe", obs[0, 18] == 0 and opp[0, 20] == 0
          and opp[0, GEAR_AT + 44] == 1 and opp[0, GEAR_AT + 45] == 0)


def test_pickup():
    w = kit_world("empty", "sword")
    w.gw_pos[0, 0] = [-3.0, 100.0, 0.5]
    w.gw_alive[0, 0] = True
    obs, _ = w.observe_all()
    g = obs[0, GEAR_AT:]
    check("the axe on the ground shows, behind (it is 2 blocks away from the side facing the enemy)",
          g[55] == 1 and g[56] < 0, str(g[55:58]))
    check("no axe in the inventory yet", not w.has_slot[0, 0, AXE] and g[0] == 0)
    # walk back to it: face away and walk forward
    w.yaw[0, 0] += np.pi
    for _ in range(10):
        step(w, act(fb=1))
        if w.has_slot[0, 0, AXE]:
            break
    check("walking over it picks it up into the axe slot", w.has_slot[0, 0, AXE] and not w.gw_alive[0, 0])
    check("now it hits for a wooden axe", close(w.slot_damage[0, 0, AXE], 7.0, 1e-9) and w.weapon[0, 0] == AXE)
    obs, opp = w.observe_all()
    check("its own table shows a wooden axe", obs[0, GEAR_AT] == 1 and close(obs[0, GEAR_AT + 1], 0.25, 1e-6))
    check("the enemy sees an axe in its hand", opp[0, GEAR_AT + 44:GEAR_AT + 49].tolist() == [0, 1, 0, 0, 0])
    w2 = kit_world("axe", "sword")
    w2.gw_pos[0, 0] = w2.pos[0, 0] + [0.3, 0, 0]
    w2.gw_alive[0, 0] = True
    step(w2)
    check("a fighter that has an axe leaves it lying", w2.gw_alive[0, 0] and close(w2.slot_damage[0, 0, AXE], 9.0, 1e-9))
    env = SimVecEnv(arenas=8, seed=6, kits=["empty"])
    env.reset()
    check("in the env the empty kit masks every weapon choice but keep",
          not env.action_masks()[:, WEAPON_AT + 1:WEAPON_AT + 5].any())


def test_env_runs():
    env = SimVecEnv(arenas=16, seed=8, kits=[])
    env.reset()
    rng = np.random.default_rng(0)
    kits_seen, done = set(), 0
    for _ in range(1500):
        m = env.action_masks()
        a = np.zeros((16, len(ACTION_DIMS)), dtype=np.int64)
        at = 0
        for k, n in enumerate(ACTION_DIMS):
            for i in range(16):
                a[i, k] = rng.choice(np.flatnonzero(m[i, at:at + n]))
            at += n
        obs, r, d, infos = env.step(a)
        for i in np.flatnonzero(d):
            kits_seen.add((infos[i]["kit"], infos[i]["enemy_kit"]))
            done += 1
        assert np.isfinite(obs).all() and np.isfinite(r).all()
    check("random masked play runs, rounds end", done > 0, f"{done} rounds")
    check("finished rounds report both kits", all(k in KIT_NAMES and e in KIT_NAMES for k, e in kits_seen),
          f"{len(kits_seen)} pairs")
    env = SimVecEnv(arenas=8, seed=8, kits=[], opponent="zombie", zombie="plus")
    env.reset()
    for _ in range(50):
        env.step(np.tile(IDLE_ACTION, (8, 1)))
    check("a zombie keeps its own diamond armor with kits on", (env.world.armor_points[:, 1] == 22).all()
          and (env.world.kit_id[:, 1] == -1).all())


def main():
    for t in (test_draws, test_floor, test_obs_size, test_masks, test_damage, test_pickup, test_env_runs):
        print(f"\n{t.__name__[5:].replace('_', ' ')}")
        t()
    print(f"\n{len(FAILS)} failed" if FAILS else "\nall checks passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
