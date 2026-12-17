"""The hazard scenarios of really do what they are named for.

A live round against s91 2M: it opened 24 blocks apart with the fighter facing away, he pillared 6 up
and shot it, then poured lava from his pillar so it flowed down onto the fighter, which burned to death. He
also asked for water, which slows a chaser. Each opponent here is checked against the world it leaves behind,
not against its own bookkeeping: the lava source is read from the world above the fighter's head, the water from
the floor the fighter walks on, the tower from the blocks under the archer.
"""

import numpy as np
import pytest

from fighter import actions as A
from fighter import constants as C
from fighter import items as I
from fighter import opponents as O
from fighter import uhc_opponents as U
from fighter.uhc import TIER_KIT_RULES, flat_world, uhc_sim_config
from fighter.uhc_stats import fight_env
from fighter.world import blocks as B

CENTER = 32.5
LAVA_SOURCE = B.fluid(B.LAVA)
WATER_SOURCE = B.fluid(B.WATER)


@pytest.fixture(scope="module")
def world():
    flat = flat_world()
    yield flat
    flat.close()


@pytest.fixture(scope="module", autouse=True)
def clean_names():
    before = dict(O.SCRIPTED)
    yield
    U.unregister()
    assert dict(O.SCRIPTED) == before


def arena(world, name, n=1, max_ticks=2400, seed=5):
    return U.ladder_env(n, seed=seed, mix={name: 1.0}, rules=TIER_KIT_RULES, max_ticks=max_ticks, base=world)


def _put(sim, seat, x, y, z):
    rest = -C.GRAVITY * C.VERTICAL_DRAG
    sim.pos[:, seat] = (x, y, z)
    sim.vel[:, seat] = (0.0, rest, 0.0)
    sim.on_ground[:, seat] = True
    sim.body.last_move[:, seat] = 0.0
    sim.combat.server_vel[:, seat] = (0.0, rest, 0.0)
    sim.combat.server_ground[:, seat] = True
    sim.combat.fall_distance[:, seat] = 0.0
    sim.combat._last_xz[:, seat] = (x, z)


def place(env, gap):
    sim = env.sim
    _put(sim, 0, CENTER, 0.0, CENTER)
    _put(sim, 1, CENTER, 0.0, CENTER + gap)
    sim.yaw[:, 0] = 0.0
    sim.yaw[:, 1] = 180.0
    sim.pitch[:, :] = 0.0
    sim.update_sight()
    sim.perception.seen_pos[:, 0] = sim.pos[:, 1]
    sim.perception.seen_pos[:, 1] = sim.pos[:, 0]


def idle(env):
    sim = env.sim
    heads = A.neutral_actions(sim.weapon[:, 0].copy())
    return np.concatenate([heads, np.zeros((sim.n, 1), dtype=np.int64)], axis=1)


def chaser(env):
    """Walk and sprint straight at the opponent, no swing, no item."""
    sim = env.sim
    heads = O.walker(sim, 0, env.kit_rng)
    heads[:, A.ATTACK] = 0
    heads[:, A.SPRINT] = 1
    return np.concatenate([heads, np.zeros((sim.n, 1), dtype=np.int64)], axis=1)


def lava_over(sim, arena_index=0):
    """Lava sources in the fighter's own column, from 2 blocks over its feet up (above its head)."""
    x, y, z = sim.pos[arena_index, 0]
    cx, cz, feet = int(np.floor(x)), int(np.floor(z)), int(np.floor(y + 1e-6))
    return [up for up in range(feet + 2, feet + 9) if sim.world.get(cx, up, cz, arena_index) == LAVA_SOURCE]


def test_the_hazards_are_registered_with_a_round_opening():
    mix = U.register()
    assert set(U.HAZARD_SCRIPTED) <= set(O.SCRIPTED)
    # The Dominance clone is no hazard, but its rounds open 12 blocks apart, so it has a round opening as well.
    assert set(U.SCENARIO_SETUP) == set(U.HAZARD_SCRIPTED) | {"dominance", "dominance_machine"}
    for name in ("dominance", "dominance_machine"):
        assert name not in U.HAZARD_SCRIPTED and U.SCENARIO_SETUP[name]["spawn_min"] == 12.0
    for name in U.HAZARD_SCRIPTED:
        assert name not in mix  # not in the default training mix unless asked for (--focus)
        assert U.SCENARIO_SETUP[name]["spawn_min"] == 24.0


def test_far_rounds_open_24_apart_facing_any_way(world):
    env = fight_env(16, {"far_level": 1.0}, seed=3, track=False, base=world, rules=TIER_KIT_RULES,
                    sim_changes=U.SCENARIO_SETUP["far_level"])
    try:
        sim = env.sim
        delta = sim.pos[:, 1] - sim.pos[:, 0]
        assert np.allclose(np.hypot(delta[:, 0], delta[:, 2]), 24.0, atol=0.6)
        facing = np.degrees(np.arctan2(-delta[:, 0], delta[:, 2]))
        off = np.abs((sim.yaw[:, 0] - facing + 180.0) % 360.0 - 180.0)
        # The default opening keeps the first facing within 60 degrees, this one is a full circle.
        assert off.max() > 90.0
        assert uhc_sim_config().face_noise_deg == 60.0
    finally:
        env.close()


def test_the_far_tower_archer_pillars_6_up_and_shoots(world):
    env = arena(world, "far_tower_archer")
    try:
        place(env, 24.0)
        sim = env.sim
        arrows = int(sim.ammo[0, 1])
        under = None
        for _ in range(120):
            env.step(idle(env))
            x, y, z = sim.pos[0, 1]
            if sim.on_ground[0, 1] and y >= 6.0 - 0.05:
                under = sim.world.block(int(np.floor(x)), int(np.floor(y - 0.05)), int(np.floor(z)), 0)
                break
        assert under == B.COBBLESTONE  # 6 up, standing on its own pillar
        shot = False
        for _ in range(100):
            env.step(idle(env))
            shot |= bool(sim.draw_ticks[0, 1] > 0)
            if int(sim.ammo[0, 1]) < arrows:
                break
        assert shot
        assert int(sim.ammo[0, 1]) < arrows  # full draws released from the top
    finally:
        env.close()


def test_the_lava_dropper_pours_from_above_scoops_and_pours_again(world):
    env = arena(world, "lava_dropper")
    try:
        place(env, 3.0)
        sim = env.sim
        first = None
        for step in range(80):
            env.step(idle(env))
            if lava_over(sim):
                first = step
                break
        assert first is not None, "no lava source over the fighter's head"
        # its own pillar, built of placed blocks, and the source is above the fighter's head
        assert int(sim.items.count[0, 1, I.LAVA_BUCKET]) == 1
        assert sim.pos[0, 1, 1] >= 2.0
        assert min(lava_over(sim)) >= np.floor(sim.pos[0, 0, 1]) + 2
        # it flows down onto the fighter
        burned = False
        for _ in range(60):
            env.step(idle(env))
            burned |= bool(sim.combat.in_lava[0, 0])
        assert burned
        # the fighter walks away: the dropper scoops the source back up
        _put(sim, 0, CENTER + 6.0, 0.0, CENTER - 6.0)
        sim.combat.fire[:, 0] = 0
        sim.hp[:, 0] = C.MAX_HEALTH
        for _ in range(40):
            env.step(idle(env))
            if sim.items.count[0, 1, I.LAVA_BUCKET] == 2:
                break
        assert sim.items.count[0, 1, I.LAVA_BUCKET] == 2
        # back under the column, and it pours again
        lx = int(sim.uhc_drop.cell[0, 1, 0] + sim.uhc_drop.normal[0, 1, 0])
        lz = int(sim.uhc_drop.cell[0, 1, 1] + sim.uhc_drop.normal[0, 1, 1])
        for _ in range(60):  # the flowing lava left on the floor drains first
            env.step(idle(env))
        _put(sim, 0, lx + 0.5, 0.0, lz + 0.5)
        again = False
        for _ in range(80):
            env.step(idle(env))
            if lava_over(sim):
                again = True
                break
        assert again
        assert int(sim.items.count[0, 1, I.LAVA_BUCKET]) == 1  # the same bucket, poured a second time
    finally:
        env.close()


def test_the_water_runner_puts_water_in_the_chasers_path(world):
    env = arena(world, "water_runner")
    try:
        place(env, 8.0)
        sim = env.sim
        waded = False
        runner_dry_while_wading = False
        for _ in range(200):
            env.step(chaser(env))
            if sim.combat.in_water[0, 0]:
                waded = True
                runner_dry_while_wading |= not bool(sim.combat.in_water[0, 1])
        assert int(sim.uhc_run.pours[0, 1]) >= 1
        assert sim.items.count[0, 1, I.WATER_BUCKET] <= 3
        assert waded
        assert runner_dry_while_wading
        sources = [
            (x, z)
            for x in range(16, 49)
            for z in range(16, 49)
            if sim.world.get(x, 0, z, 0) == WATER_SOURCE
        ]
        assert sources
    finally:
        env.close()


def test_wading_is_slower_than_walking(world):
    """The point of the water scenario: 1 deep water costs a chaser most of its speed."""
    env = arena(world, "far_level")
    try:
        sim = env.sim
        speeds = []
        for wet in (False, True):
            env.reset()
            for x in range(8, 56):
                for z in range(28, 37):
                    sim.world.set(x, 0, z, WATER_SOURCE if wet else B.AIR, arena=0)
            for _ in range(10):
                sim.world.tick(1)
            _put(sim, 0, 10.5, 0.0, 32.5)
            _put(sim, 1, 60.5, 0.0, 60.5)
            sim.yaw[:, 0] = -90.0
            start = float(sim.pos[0, 0, 0])
            for _ in range(30):
                heads = A.neutral_actions(sim.weapon[:, 0].copy())
                heads[:, A.FORWARD] = A.KEY_FORWARD
                heads[:, A.SPRINT] = 1
                env.step(np.concatenate([heads, np.zeros((1, 1), dtype=np.int64)], axis=1))
            speeds.append(float(sim.pos[0, 0, 0]) - start)
        assert speeds[1] < 0.5 * speeds[0], speeds
    finally:
        env.close()


HAZARDS = tuple(U.HAZARD_SCRIPTED)
NO_ITEMS = U.UhcKitRules(full_rate=0.0, empty_rate=1.0, gear_drop=0.0, armor_drop=0.0, banned=tuple(U.KIT_ITEMS))


def play(env, act, rounds):
    tally = [0, 0, 0]
    env.reset()
    for _ in range(rounds * env.max_ticks):
        _obs, _reward, _done, infos = env.step(act(env))
        for info in infos:
            if "outcome" in info:
                tally[0 if info["outcome"] > 0 else 1 if info["outcome"] < 0 else 2] += 1
        if sum(tally) >= rounds:
            break
    return tally


@pytest.mark.parametrize("name", HAZARDS)
def test_no_hazard_reaches_for_an_item_it_does_not_have(world, name):
    env = U.ladder_env(4, seed=5, mix={name: 1.0}, rules=NO_ITEMS, max_ticks=200, base=world)
    try:
        env.reset()
        for _ in range(120):
            env.step(chaser(env))
            assert not (env.sim.items.input[:, 1] != I.NO_ITEM).any()
        assert int(env.hands.illegal_items[1]) == 0
        assert int(env.hands.illegal_weapons[1]) == 0
    finally:
        env.close()


@pytest.mark.parametrize("name", HAZARDS)
def test_every_hazard_keeps_inside_the_item_and_weapon_rules(world, name):
    env = U.ladder_env(4, seed=5, mix={name: 1.0}, rules=U.UhcKitRules(), max_ticks=400, base=world)
    try:
        env.reset()
        for _ in range(500):
            env.step(chaser(env))
        assert int(env.hands.illegal_items[1]) == 0
        assert int(env.hands.illegal_weapons[1]) == 0
    finally:
        env.close()


@pytest.mark.parametrize("name", HAZARDS)
def test_every_hazard_kills_a_fighter_that_does_nothing(world, name):
    """Full 2400 tick rounds with the tier kit, since building and pouring take time."""
    env = U.ladder_env(8, seed=17, mix={name: 1.0}, rules=TIER_KIT_RULES, max_ticks=2400, base=world)
    try:
        wins, losses, draws = play(env, idle, 8)
        assert wins == 0, (name, wins, losses, draws)
        assert losses >= 7, (name, wins, losses, draws)
    finally:
        env.close()
