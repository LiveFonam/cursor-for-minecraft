"""The scripts that answer a live round: face him, bridge over water, get out from under lava.

Each script is driven through the real masks with a stand in network that takes whatever a script forces and
otherwise does nothing, so what moves the body is the script alone.
"""

import numpy as np
import pytest

from fighter import actions as A
from fighter import constants as C
from fighter import items as I
from fighter import uhc_scripts as US
from fighter.uhc import TIER_KIT_RULES, flat_world
from fighter.uhc_obs import UHC_INTERFACE
from fighter.uhc_opponents import register, unregister
from fighter.uhc_stats import fight_env
from fighter.world import blocks as B

WATER_SOURCE = B.fluid(B.WATER)
LAVA_SOURCE = B.fluid(B.LAVA)
NVEC = np.asarray(UHC_INTERFACE.nvec)
STARTS = np.concatenate([[0], np.cumsum(NVEC)[:-1]])
NEUTRAL = {A.FORWARD: A.NEUTRAL_FORWARD, A.STRAFE: A.NEUTRAL_STRAFE, A.YAW: A.NEUTRAL_YAW,
           A.PITCH: int(np.flatnonzero(A.PITCH_DELTAS == 0.0)[0]) if hasattr(A, "PITCH_DELTAS") else None}


@pytest.fixture(scope="module")
def world():
    flat = flat_world()
    yield flat
    flat.close()


@pytest.fixture(autouse=True)
def names():
    register()
    yield
    unregister()


def scripted_only(env):
    """Take every head a script narrowed to 1 choice, leave the rest neutral (no item, no keys)."""
    masks = env.action_masks()
    sim = env.sim
    out = np.zeros((sim.n, len(NVEC)), dtype=np.int64)
    neutral = A.neutral_actions(sim.weapon[:, 0].copy())
    for head, (start, width) in enumerate(zip(STARTS, NVEC)):
        part = masks[:, start : start + width]
        for arena in range(sim.n):
            legal = np.flatnonzero(part[arena])
            if len(legal) == 1:
                out[arena, head] = legal[0]
            elif head < neutral.shape[1] and part[arena, neutral[arena, head]]:
                out[arena, head] = neutral[arena, head]
            else:
                out[arena, head] = legal[0] if head < neutral.shape[1] else 0
    return out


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


def make(world, monkeypatch, **flags):
    for name, value in flags.items():
        monkeypatch.setattr(US, name, value)
    env = fight_env(1, {"idle": 1.0}, seed=3, track=False, scripts=True, base=world, rules=TIER_KIT_RULES)
    env.reset()
    return env


def test_face_turns_toward_him_from_behind_and_leaves_the_hand_alone(world, monkeypatch):
    env = make(world, monkeypatch, FACE=True, CLOSE_IN_TO=0.0)
    try:
        sim = env.sim
        _put(sim, 0, 20.5, 0.0, 32.5)
        _put(sim, 1, 44.5, 0.0, 32.5)
        sim.yaw[:, 0] = 90.0  # facing -x, he is at +x: 180 degrees off
        sim.pitch[:, 0] = 80.0  # staring at its feet, as it did live
        held, codes, heads = US.claims(sim, 0)
        assert held[0] and codes[0] == -1
        masks = env.action_masks()
        item = masks[0, STARTS[-1] : STARTS[-1] + NVEC[-1]]
        assert item[I.BLOCK] and item[I.NO_ITEM]  # the network keeps its hand
        assert masks[0, STARTS[A.YAW] : STARTS[A.YAW] + NVEC[A.YAW]].sum() == 1
        for _ in range(20):
            env.step(scripted_only(env))
        facing = np.degrees(np.arctan2(-(sim.pos[0, 1, 0] - sim.pos[0, 0, 0]), sim.pos[0, 1, 2] - sim.pos[0, 0, 2]))
        assert abs((sim.yaw[0, 0] - facing + 180.0) % 360.0 - 180.0) < 10.0
        assert abs(float(sim.pitch[0, 0])) < 15.0
    finally:
        env.close()


def test_face_is_off_by_default_and_never_inside_melee_range(world, monkeypatch):
    env = make(world, monkeypatch, FACE=False, CLOSE_IN_TO=0.0)
    try:
        sim = env.sim
        _put(sim, 0, 20.5, 0.0, 32.5)
        _put(sim, 1, 44.5, 0.0, 32.5)
        held, _codes, _heads = US.claims(sim, 0)
        assert not held[0]
        monkeypatch.setattr(US, "FACE", True)
        _put(sim, 1, 23.5, 0.0, 32.5)  # 3 blocks: the melee slot's
        held, _codes, _heads = US.claims(sim, 0)
        assert not held[0]
    finally:
        env.close()


def lane(sim, x0, x1, z0=28, z1=37):
    for x in range(x0, x1):
        for z in range(z0, z1):
            sim.world.set(x, 0, z, WATER_SOURCE, arena=0)
    for _ in range(10):
        sim.world.tick(1)


def cross(world, monkeypatch, decisions=60, **flags):
    env = make(world, monkeypatch, CLOSE_IN_TO=64.0, **flags)
    try:
        sim = env.sim
        lane(sim, 12, 30)
        _put(sim, 0, 13.5, 0.0, 32.5)
        _put(sim, 1, 40.5, 0.0, 32.5)
        sim.yaw[:, 0] = -90.0
        start = float(sim.pos[0, 0, 0])
        for _ in range(decisions):
            env.step(scripted_only(env))
        placed = sum(sim.world.block(x, 0, z, 0) == B.COBBLESTONE for x in range(12, 30) for z in range(28, 37))
        return float(sim.pos[0, 0, 0]) - start, placed, float(sim.pos[0, 0, 1])
    finally:
        env.close()


def test_bridging_crosses_water_faster_than_wading(world, monkeypatch):
    waded, placed_wading, _ = cross(world, monkeypatch, UNSTICK=True, WATER_BRIDGE=False)
    bridged, placed, _ = cross(world, monkeypatch, UNSTICK=True, WATER_BRIDGE=True)
    assert placed_wading == 0
    assert placed >= 3  # blocks went into the water layer
    assert bridged > waded + 2.0, (bridged, waded)


def lava_round(world, monkeypatch, dodge, decisions=150):
    for name, value in dict(LAVA_DODGE=dodge, CLOSE_IN_TO=0.0, ANTI_TOWER=False, FACE=False).items():
        monkeypatch.setattr(US, name, value)
    env = fight_env(1, {"lava_dropper": 1.0}, seed=3, track=False, scripts=True, base=world, rules=TIER_KIT_RULES)
    try:
        env.reset()
        sim = env.sim
        _put(sim, 0, 32.5, 0.0, 32.5)
        _put(sim, 1, 32.5, 0.0, 35.5)
        sim.yaw[:, 0] = 0.0
        sim.yaw[:, 1] = 180.0
        sim.update_sight()
        # out of water, as in the 2 rounds s91 lost to lava_dropper: leave_lava and douse cannot fire, and with
        # water in hand their pour at the feet already beats stepping out (15 decisions in lava against 17)
        sim.items.count[:, 0, I.WATER_BUCKET] = 0
        in_lava = 0
        over = 0
        hp_start = float(sim.hp[0, 0])
        lowest = hp_start
        for _ in range(decisions):
            env.step(scripted_only(env))
            in_lava += int(sim.combat.in_lava[0, 0])
            over += int(US._lava_over(sim, 0)[0])
            lowest = min(lowest, float(sim.hp[0, 0]) + float(sim.combat.absorption[0, 0]))
        return in_lava, over, hp_start - lowest, int(sim.uhc_drop.pours[0, 1])
    finally:
        env.close()


def test_without_water_lava_from_above_steps_out_of_the_flow(world, monkeypatch):
    lava_off, over_off, lost_off, pours_off = lava_round(world, monkeypatch, False)
    lava_on, over_on, lost_on, pours_on = lava_round(world, monkeypatch, True)
    assert pours_off >= 1 and pours_on >= 1  # the dropper really poured from above in both
    assert over_off > 0
    assert lava_on < lava_off, (lava_on, lava_off)
    assert lost_on < lost_off, (lost_on, lost_off)


def test_a_source_right_overhead_gets_a_block_under_it(world, monkeypatch):
    env = make(world, monkeypatch, LAVA_DODGE=True, CLOSE_IN_TO=0.0, FACE=False)
    try:
        sim = env.sim
        # the fighter 2 up its own pillar (a step sideways would be a fall), his pillar beside it, and a lava
        # source 3 over its feet, still falling
        for y in range(0, 2):
            sim.world.set(32, y, 32, B.COBBLESTONE, arena=0)
        for y in range(0, 6):
            sim.world.set(33, y, 32, B.COBBLESTONE, arena=0)
        _put(sim, 0, 32.5, 2.0, 32.5)
        _put(sim, 1, 50.5, 0.0, 50.5)
        sim.world.set(32, 5, 32, LAVA_SOURCE, arena=0)
        capped = False
        for _ in range(20):
            env.step(scripted_only(env))
            if sim.world.block(32, 4, 32, 0) == B.COBBLESTONE:
                capped = True
                break
        assert capped
    finally:
        env.close()
