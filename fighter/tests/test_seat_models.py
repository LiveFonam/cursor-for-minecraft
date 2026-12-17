"""A fight between two clients: each seat moves by its own client's rules (physics bench work).

Our live bot is a mineflayer client and a person plays on the vanilla client, so
`client_model=("mineflayer", "vanilla")` puts each in its own seat. Each seat of a mixed fight
must move exactly as that seat does in a fight where both seats run its client.
"""

import numpy as np
import pytest
from world_helpers import FLOOR, flat_raw, make, yi

from fighter import actions as A
from fighter import constants as C
from fighter import movement as M
from fighter.sim import Sim, SimConfig
from fighter.world import blocks as B

Y = FLOOR + 1
REST_VY = -C.GRAVITY * C.VERTICAL_DRAG
MIXED = ("mineflayer", "vanilla")


def test_the_default_is_our_mineflayer_bot_against_a_person_with_drawn_timing():
    cfg = SimConfig()
    assert cfg.client_model == MIXED
    assert cfg.move.drawn
    assert SimConfig.uhc().client_model == MIXED
    old = SimConfig(client_model="vanilla", knockback_timing="fixed")
    assert old.move.vanilla and not old.move.drawn
    assert SimConfig(knockback_delay=1).move.drawn is False


def test_drawn_knockback_lands_with_the_measured_split():
    n = 20000
    sim = Sim(n, SimConfig(uneven_rate=0.0), seed=7)
    sim.pos[:, 0] = [0.0, 0.0, 0.0]
    sim.pos[:, 1] = [0.0, 0.0, 2.0]
    sim.yaw[:] = [0.0, 180.0]
    sim.pitch[:] = 0.0
    sim.vel[:, :, 1] = REST_VY
    mask = np.zeros((n, 2), dtype=bool)
    mask[:, 0] = True
    sim._melee(mask)
    idle = A.neutral_actions(sim.weapon.copy())
    start = sim.pos[:, 1, 2].copy()
    landed = np.full(n, -1)
    for tick in range(4):
        sim._tick(idle, first=False)
        moved = (np.abs(sim.pos[:, 1, 2] - start) > 1e-9) & (landed < 0)
        landed[moved] = tick
        # every hit flies the same once it lands
        assert np.allclose(sim.pos[landed == 0, 1, 2], sim.pos[landed == 0, 1, 2][:1])
    shares = [float((landed == k).mean()) for k in range(3)]
    assert shares == pytest.approx(list(C.KNOCKBACK_DELAY_SPLIT), abs=0.015)


def test_a_pair_of_one_client_is_that_client():
    assert SimConfig(client_model=("vanilla", "vanilla")).client_model == "vanilla"
    assert SimConfig(client_model=["mineflayer", "vanilla"]).client_model == MIXED
    assert SimConfig(client_model=MIXED).move.delays == (C.MINEFLAYER_KNOCKBACK_DELAY, 0)
    with pytest.raises(ValueError):
        SimConfig(client_model=("mineflayer", "forge"))


def _duel(model, timing="fixed"):
    sim = Sim(1, SimConfig(client_model=model, uneven_rate=0.0, knockback_timing=timing))
    sim.pos[0, 0] = [0.0, 0.0, 0.0]
    sim.pos[0, 1] = [0.0, 0.0, 2.0]
    sim.yaw[0] = [0.0, 180.0]
    sim.pitch[0] = 0.0
    sim.vel[0, :, 1] = REST_VY
    return sim


def _sprint_hit(sim, attacker):
    victim = 1 - attacker
    sim.sprinting[0, attacker] = True
    sim.sprint_held[0, attacker] = True
    sim.vel[0, attacker, 2] = 0.2 if attacker == 0 else -0.2
    sim.attack_ticks[0, attacker] = 1000.0
    mask = np.zeros((1, 2), dtype=bool)
    mask[0, attacker] = True
    sim._melee(mask)
    return victim


@pytest.mark.parametrize("attacker, scale", [(0, 1.0), (1, C.ATTACKER_SLOWDOWN)])
def test_each_seat_slows_by_its_own_client(attacker, scale):
    sim = _duel(MIXED)
    _sprint_hit(sim, attacker)
    assert abs(sim.vel[0, attacker, 2]) == pytest.approx(0.2 * scale)


@pytest.mark.parametrize("attacker", [0, 1])
def test_knockback_reaches_each_victim_after_its_own_delay(attacker):
    sim = _duel(MIXED)
    victim = _sprint_hit(sim, attacker)
    delay = sim.cfg.move.delays[victim]
    start = sim.pos[0, victim, 2]
    idle = A.neutral_actions(sim.weapon.copy())
    for _ in range(delay):
        sim._tick(idle, first=False)
        assert sim.pos[0, victim, 2] == pytest.approx(start)
    sim._tick(idle, first=False)
    assert abs(sim.pos[0, victim, 2] - start) == pytest.approx(0.7, abs=1e-6)


def _flat_run(model, seed=4, ticks=160):
    """Two bodies far apart on the flat plane, each on its own random keys, never touching."""
    sim = Sim(1, SimConfig(client_model=model, arena_half=200.0, hunger=True), seed=0)
    sim.pos[0, 0] = [-60.0, 0.0, 0.0]
    sim.pos[0, 1] = [60.0, 0.0, 0.0]
    sim.yaw[0] = [90.0, -90.0]
    rng = np.random.default_rng(seed)
    track = []
    for _ in range(ticks):
        a = A.neutral_actions(sim.weapon.copy())
        a[0, :, A.FORWARD] = rng.integers(0, 3, size=2)
        a[0, :, A.STRAFE] = rng.integers(0, 3, size=2)
        a[0, :, A.SPRINT] = rng.integers(0, 2, size=2)
        a[0, :, A.JUMP] = rng.random(2) < 0.2
        a[0, :, A.SNEAK] = rng.random(2) < 0.1
        a[0, :, A.USE] = rng.random(2) < 0.15
        sim._tick(a, first=True)
        track.append((sim.pos[0].copy(), sim.combat.server_vel[0].copy(), sim.sprinting[0].copy()))
    return track


def _compare(mixed, alone, seat):
    for (p_mix, s_mix, run_mix), (p_one, s_one, run_one) in zip(mixed, alone):
        assert p_mix[seat] == pytest.approx(p_one[seat], abs=1e-12)
        assert s_mix[seat] == pytest.approx(s_one[seat], abs=1e-12)
        assert run_mix[seat] == run_one[seat]


def test_mixed_flat_fight_moves_each_seat_as_its_own_client():
    mixed = _flat_run(MIXED)
    _compare(mixed, _flat_run("mineflayer"), 0)
    _compare(mixed, _flat_run("vanilla"), 1)
    assert not np.allclose([m[0][0] for m in mixed], [v[0][0] for v in _flat_run("vanilla")])


def _world_run(model, raw, starts, vel, keys, ticks):
    sim = Sim(1, SimConfig(armor="none", move=M.MoveConfig(client_model=model)))
    sim.world = make(raw, client_model=model)
    sim.pos[0] = starts
    sim.yaw[0] = [0.0, 0.0]
    sim.vel[0] = vel
    track = []
    for _ in range(ticks):
        a = A.neutral_actions(sim.weapon.copy())
        for name, value in keys.items():
            a[0, :, A.HEADS.index(name)] = value
        sim._tick(a, first=False)
        track.append((sim.pos[0].copy(), sim.combat.server_vel[0].copy(), sim.sprinting[0].copy()))
    return track


def test_collision_axis_order_is_per_seat():
    raw = flat_raw()
    raw[10, 10, yi(Y) : yi(Y) + 2] = B.STONE
    raw[20, 20, yi(Y) : yi(Y) + 2] = B.STONE
    starts = [[9.6, Y, 9.6], [19.6, Y, 19.6]]
    vel = [[0.3, REST_VY, 0.5], [0.3, REST_VY, 0.5]]
    track = _world_run(MIXED, raw, starts, vel, {}, 1)
    seat0, seat1 = track[0][0]
    assert seat0[[0, 2]] == pytest.approx([9.9, 9.7], abs=1e-6)
    assert seat1[[0, 2]] == pytest.approx([19.7, 20.1], abs=1e-6)


def test_mixed_swimmers_move_each_seat_as_its_own_client():
    raw = flat_raw()
    raw[:, :, yi(Y) : yi(Y + 16)] = B.WATER_SOURCE
    starts = [[6.5, Y + 3, 6.5], [24.5, Y + 3, 6.5]]
    vel = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    keys = {"forward": A.KEY_FORWARD, "sprint": 1, "jump": 1}
    mixed = _world_run(MIXED, raw, starts, vel, keys, 60)
    _compare(mixed, _world_run("mineflayer", raw, starts, vel, keys, 60), 0)
    _compare(mixed, _world_run("vanilla", raw, starts, vel, keys, 60), 1)


def test_world_must_match_the_seat_models():
    from fighter.world.kernel import Arenas, BaseWorld

    base = BaseWorld.from_array(flat_raw())
    sim = Sim(1, SimConfig(client_model=MIXED))
    with pytest.raises(ValueError):
        sim.attach_world(Arenas(base, 1, client_model="mineflayer"))
    sim.attach_world(Arenas(base, 1, client_model=MIXED))
