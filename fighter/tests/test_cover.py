"""A placed block is cover in melee, not only against arrows.

Vanilla resolves an attack against whichever of the body and the world the view ray meets first,
so a wall between two players stops the swing. Without that rule a block is cover against arrows,
which already stop on the world, and no cover at all in melee, which makes walling up before a
heal worthless to learn and makes every pillar in a UHC fight decorative.
"""

import numpy as np

from fighter import constants as C
from fighter.sim import ray_box, ray_box_entry
from fighter.uhc import UhcKitRules, UhcVecEnv, uhc_sim_config
from fighter.uhc_drills import flat_base


def face_off(env, gap: float = 2.0) -> None:
    """Stand both players on the floor, `gap` apart, looking straight at each other."""
    sim = env.sim
    ground = float(sim.pos[0, 0, 1])
    sim.pos[:, 0] = np.array([8.0, ground, 8.0])
    sim.pos[:, 1] = np.array([8.0 + gap, ground, 8.0])
    sim.yaw[:, 0] = -90.0
    sim.yaw[:, 1] = 90.0
    sim.pitch[:] = 0.0


def build(n: int = 2, seed: int = 3) -> UhcVecEnv:
    return UhcVecEnv(
        n,
        base=flat_base(),
        rules=UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0),
        sim_config=uhc_sim_config(),
        seed=seed,
    )


def test_the_entry_distance_agrees_with_the_plain_test():
    """`ray_box` is now a wrapper, so it has to answer exactly as it did before."""
    rng = np.random.default_rng(0)
    origin = rng.normal(size=(32, 2, 3))
    direction = rng.normal(size=(32, 2, 3))
    low = rng.normal(size=(32, 2, 3))
    high = low + 1.0
    plain = ray_box(origin, direction, low, high, 3.0)
    hit, entry = ray_box_entry(origin, direction, low, high, 3.0)
    assert np.array_equal(plain, hit)
    assert (entry[hit] <= 3.0 + 1e-9).all()
    assert (entry >= 0.0).all()


def test_two_players_face_to_face_can_hit_each_other():
    """The control. Without a wall the swing has to land, or the test below proves nothing."""
    env = build()
    try:
        face_off(env, gap=2.0)
        assert env.sim.aim_hits()[:, 0].all()
        assert env.sim.aim_hits()[:, 1].all()
    finally:
        env.close()


def test_a_wall_between_them_stops_the_swing_both_ways():
    env = build()
    try:
        face_off(env, gap=2.0)
        sim = env.sim
        ground = int(np.floor(sim.pos[0, 0, 1]))
        # A column in the cell between them, from their feet to above their eyes.
        for arena in range(sim.n):
            for height in (ground, ground + 1):
                sim.world.set(9, height, 8, 1, arena=arena)
        hits = sim.aim_hits()
        assert not hits[:, 0].any(), "a swing should not pass through a solid wall"
        assert not hits[:, 1].any(), "and it should not pass through from the other side either"
    finally:
        env.close()


def test_the_wall_only_blocks_while_it_is_in_the_way():
    """Clearing the wall gives the swing back, so the rule is the wall and not the position."""
    env = build()
    try:
        face_off(env, gap=2.0)
        sim = env.sim
        ground = int(np.floor(sim.pos[0, 0, 1]))
        for arena in range(sim.n):
            for height in (ground, ground + 1):
                sim.world.set(9, height, 8, 1, arena=arena)
        assert not sim.aim_hits()[:, 0].any()
        for arena in range(sim.n):
            for height in (ground, ground + 1):
                sim.world.set(9, height, 8, 0, arena=arena)
        assert sim.aim_hits()[:, 0].all()
    finally:
        env.close()


def test_a_block_behind_the_target_does_not_block():
    """Only a block nearer than the body counts, which is why the entry distance is needed."""
    env = build()
    try:
        face_off(env, gap=2.0)
        sim = env.sim
        ground = int(np.floor(sim.pos[0, 0, 1]))
        for arena in range(sim.n):
            for height in (ground, ground + 1):
                sim.world.set(11, height, 8, 1, arena=arena)
        assert sim.aim_hits()[:, 0].all(), "a wall past the target is not in the way"
    finally:
        env.close()


def test_reach_still_applies_with_a_world_attached():
    env = build()
    try:
        face_off(env, gap=C.ATTACK_REACH + 2.0)
        assert not env.sim.aim_hits()[:, 0].any()
    finally:
        env.close()
