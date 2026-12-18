"""The human profile (human.py): turn cap with carry, click limit, lock aim, field of view with sight memory, sound
cues, hidden item switches, the delay with the ping, and the kernel against NumPy with the per tick turn."""

import numpy as np
import pytest

from fighter import actions as A
from fighter import constants as C
from fighter import items as I
from fighter.human import HumanLimits, HumanProfile, HumanView, in_view, sound_place
from fighter.obs import ENEMY_IN_SIGHT
from fighter.opponents import OpponentPool
from fighter.uhc import UhcKitRules, UhcVecEnv, uhc_sim_config
from fighter.uhc_drills import FLOOR_Y, flat_base

FULL = UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0)
TOP = FLOOR_Y + 1.0
HUMAN_VARS = ("UHC_HUMAN", "UHC_HUMAN_OPP", "UHC_HUMAN_REACT", "UHC_HUMAN_PING_MS", "UHC_HUMAN_FOV",
              "UHC_HUMAN_SOUND", "UHC_HUMAN_SECTOR", "UHC_HUMAN_CPS", "UHC_HUMAN_GAP", "UHC_HUMAN_YAW",
              "UHC_HUMAN_PITCH", "UHC_VIEW_DELAY", "UHC_VIEW_PING", "UHC_VIEW_ZERO", "UHC_VIEW_OPP",
              "UHC_VIEW_HISTORY", "UHC_ACT_DELAY")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in HUMAN_VARS:
        monkeypatch.delenv(name, raising=False)


def make_env(monkeypatch, n=1, seed=0, **flags):
    for name, value in flags.items():
        monkeypatch.setenv(name, str(value))
    pool = OpponentPool(n, seed=seed + 1, max_ticks=600)
    pool.set_mix({"idle": 1.0})
    return UhcVecEnv(n, pool, flat_base(), FULL, uhc_sim_config(), max_ticks=600, seed=seed, opponent_eats=False)


def place(env, me=(32.5, 32.5), other=(36.5, 32.5), yaw=0.0, pitch=0.0, other_yaw=0.0):
    sim = env.sim
    for seat, (px, pz) in enumerate((me, other)):
        sim.pos[:, seat] = (px, TOP, pz)
        sim.vel[:, seat] = (0.0, -C.GRAVITY * C.VERTICAL_DRAG, 0.0)
        sim.on_ground[:, seat] = True
        sim.body.last_move[:, seat] = 0.0
        sim.combat._last_xz[:, seat] = (px, pz)
    sim.yaw[:, 0] = yaw
    sim.pitch[:, 0] = pitch
    sim.yaw[:, 1] = other_yaw
    sim.update_sight()
    # the profile's memory starts over from this placement, as at a round start
    idx = np.arange(sim.n)
    for name in ("opp_view", "opp_seat_view"):
        view = env.__dict__.get(name)
        if view is not None:
            view.start(idx)
    limits = env.__dict__.get("human_limits")
    if limits is not None:
        limits.start(sim, idx)


def full_action(env, yaw=A.NEUTRAL_YAW, pitch=A.NEUTRAL_PITCH, attack=0, lock=0, item=I.NO_ITEM):
    sim = env.sim
    base = A.neutral_actions(sim.weapon[:, 0].copy())
    base[:, A.YAW] = yaw
    base[:, A.PITCH] = pitch
    base[:, A.ATTACK] = attack
    base[:, A.LOCK_AIM] = lock
    return np.concatenate([base, np.full((sim.n, 1), item, dtype=np.int64)], axis=1)


def yaw_index(delta):
    return int(np.flatnonzero(A.YAW_DELTAS == delta)[0])


def pitch_index(delta):
    return int(np.flatnonzero(A.PITCH_DELTAS == delta)[0])


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------------------------- switches


def test_off_builds_nothing(monkeypatch):
    env = make_env(monkeypatch)
    assert env.__dict__.get("human_limits") is None
    assert env.__dict__.get("opp_view") is None
    assert env.sim.turn_tick is None


def test_two_delay_models_at_once_is_an_error(monkeypatch):
    with pytest.raises(ValueError):
        make_env(monkeypatch, UHC_HUMAN=1, UHC_VIEW_DELAY="3,5")
    with pytest.raises(ValueError):
        make_env(monkeypatch, UHC_HUMAN=1, UHC_ACT_DELAY="3,5")


def test_profile_reads_its_overrides(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1, UHC_HUMAN_OPP=1, UHC_HUMAN_YAW=30, UHC_HUMAN_FOV=110,
                   UHC_HUMAN_REACT="4,4")
    prof = env.human_limits.profile
    assert prof.yaw == 30.0 and prof.fov == 110.0 and prof.react == (4, 4) and prof.pitch == 15.0
    assert isinstance(env.opp_view, HumanView) and isinstance(env.opp_seat_view, HumanView)
    assert env.opp_view.me == 0 and env.opp_seat_view.me == 1
    # 4 ticks of reaction plus 35 ms of ping
    assert np.allclose(env.opp_view.delay, 4.7)


# ---------------------------------------------------------------------------------------------- the turn cap


def test_big_turn_is_capped_and_the_rest_carries_on(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1)
    place(env, yaw=0.0)
    sim = env.sim
    start = sim.yaw[0, 0]
    env.step(full_action(env, yaw=yaw_index(180.0)))
    assert abs(wrap(sim.yaw[0, 0] - start)) == pytest.approx(80.0)
    env.step(full_action(env))  # neutral: the rest of the 180 carries on
    assert abs(wrap(sim.yaw[0, 0] - start)) == pytest.approx(160.0)
    env.step(full_action(env))
    assert abs(wrap(sim.yaw[0, 0] - start)) == pytest.approx(180.0)
    env.step(full_action(env))
    assert abs(wrap(sim.yaw[0, 0] - start)) == pytest.approx(180.0)


def test_a_new_turn_replaces_the_carried_one(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1)
    place(env, yaw=0.0)
    sim = env.sim
    start = sim.yaw[0, 0]
    env.step(full_action(env, yaw=yaw_index(180.0)))  # 80 done, 100 pending
    turned = wrap(sim.yaw[0, 0] - start)
    env.step(full_action(env, yaw=yaw_index(10.0)))  # replaces: 10 now, nothing more
    second = wrap(sim.yaw[0, 0] - start) - turned
    assert abs(second) == pytest.approx(10.0)
    before = sim.yaw[0, 0]
    env.step(full_action(env))
    assert sim.yaw[0, 0] == pytest.approx(before)


def test_small_turns_are_unchanged(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1)
    place(env, yaw=0.0)
    sim = env.sim
    for delta in (45.0, -20.0, 4.0, -1.5):
        before = sim.yaw[0, 0]
        env.step(full_action(env, yaw=yaw_index(delta)))
        assert wrap(sim.yaw[0, 0] - before) == pytest.approx(-delta)


def test_pitch_cap_and_the_straight_up_limit(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1)
    place(env, pitch=0.0)
    sim = env.sim
    env.step(full_action(env, pitch=pitch_index(40.0)))  # look up 40: 30 now, 10 carried
    assert sim.pitch[0, 0] == pytest.approx(-30.0)
    env.step(full_action(env))
    assert sim.pitch[0, 0] == pytest.approx(-40.0)
    place(env, pitch=-85.0)
    env.step(full_action(env, pitch=pitch_index(40.0)))
    assert sim.pitch[0, 0] == pytest.approx(-90.0)
    env.step(full_action(env))
    assert sim.pitch[0, 0] == pytest.approx(-90.0)
    assert env.human_limits.pending[0, 0, 1] == pytest.approx(0.0)


def test_lock_aim_turns_at_human_speed(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1)
    place(env, yaw=0.0, other=(32.5, 25.5))  # the opponent is straight behind (yaw 0 faces +Z)
    sim = env.sim
    sim.weapon[:, 0] = C.BOW
    before = sim.yaw[0, 0]
    env.step(full_action(env, lock=1))
    assert abs(wrap(sim.yaw[0, 0] - before)) == pytest.approx(80.0)
    assert env.human_limits.stats["locks"] == 1


def test_a_look_written_by_an_opponent_is_capped(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN_OPP=1)
    place(env, other_yaw=0.0)
    sim = env.sim

    def snap(sim_, seat, aim=None, only=None):
        sim_.yaw[:, seat] = wrap(sim_.yaw[:, seat] + 170.0)
        return A.neutral_actions(sim_.weapon[:, seat].copy())

    env.pool.act = snap
    before = sim.yaw[0, 1]
    env.step(full_action(env))
    assert abs(wrap(sim.yaw[0, 1] - before)) == pytest.approx(80.0)
    # the learner, not profiled here, turns as before
    assert env.human_limits.on == (False, True)


# ---------------------------------------------------------------------------------------------- clicks


def test_double_click_is_one_swing_and_masked(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1)
    place(env)
    masks = env.action_masks()
    off = int(A.HEAD_OFFSETS[A.ATTACK])
    assert not masks[0, off + A.ATTACK_DOUBLE]
    env.step(full_action(env, attack=A.ATTACK_DOUBLE))
    assert env.sim.events["swings"][0, 0] == 1
    assert env.human_limits.stats["doubles"] == 1


def test_at_most_8_swings_in_a_second(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1)
    place(env)
    off = int(A.HEAD_OFFSETS[A.ATTACK])
    swings, masked = 0, 0
    for _ in range(10):  # 20 ticks
        masks = env.action_masks()
        masked += int(not masks[0, off + A.ATTACK_CLICK])
        env.step(full_action(env, attack=A.ATTACK_CLICK))
        swings += int(env.sim.events["swings"][0, 0])
    assert swings == 8
    assert masked == 2
    assert env.human_limits.stats["clicks_dropped"] == 2
    # 20 ticks after the first swing a click is allowed again
    masks = env.action_masks()
    assert masks[0, off + A.ATTACK_CLICK]


def test_limits_off_parts_with_zero(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1, UHC_HUMAN_CPS=0, UHC_HUMAN_GAP=0, UHC_HUMAN_YAW=0)
    place(env)
    sim = env.sim
    before = sim.yaw[0, 0]
    env.step(full_action(env, yaw=yaw_index(180.0), attack=A.ATTACK_DOUBLE))
    assert abs(wrap(sim.yaw[0, 0] - before)) == pytest.approx(180.0)
    assert sim.events["swings"][0, 0] == 2


# ---------------------------------------------------------------------------------------------- the view


def test_frustum_geometry():
    eye = np.zeros((1, 3))
    yaw = np.zeros(1)
    pitch = np.zeros(1)
    ahead = np.array([[[0.0, 0.0, 5.0], [0.0, 0.0, -5.0], [5.0, 0.0, 5.0], [6.5, 0.0, 5.0], [0.0, 3.4, 5.0],
                       [0.0, 3.6, 5.0]]])
    got = in_view(eye, yaw, pitch, ahead, 70.0, 16.0 / 9.0)[0]
    # straight ahead yes, behind no, 45 degrees to the side yes (51.2 is the edge), 52.4 no, 34.2 up yes, 35.8 no
    assert got.tolist() == [True, False, True, False, True, False]
    assert in_view(eye, yaw, pitch, ahead, 0.0, 1.0).all()


def test_sound_place_rounds_bearing_and_distance():
    listener = np.array([[0.0, 0.0, 0.0]])
    # a source 5 blocks away at 30 degrees to the left of a listener facing +Z (yaw 0)
    left = np.radians(30.0)
    source = np.array([[-np.sin(left) * 5.0, 0.0, np.cos(left) * 5.0]])
    xyz = sound_place(listener, np.zeros(1), source, 45.0)[0]
    # rounded to 45 degrees, distance band 3 to 6 is placed at 4.5, level (its chest at the listener's eye)
    assert xyz[0] == pytest.approx(-np.sin(np.radians(45.0)) * 4.5)
    assert xyz[2] == pytest.approx(np.cos(np.radians(45.0)) * 4.5)
    assert xyz[1] == pytest.approx(-1.2)
    # 10 above: placed 6 above
    high = source.copy()
    high[0, 1] = 10.0
    assert sound_place(listener, np.zeros(1), high, 45.0)[0, 1] == pytest.approx(6.0 - 1.2)


def step_neutral(env, k=1):
    for _ in range(k):
        env.step(full_action(env))


def shown(env, path="pos"):
    view = env.opp_view
    with view.seen():
        if path == "pos":
            return env.sim.pos[:, 1].copy()
        if path == "weapon":
            return env.sim.weapon[:, 1].copy()
        if path == "held":
            return env.sim.uhc_hands.held[:, 1].copy()


def test_opponent_behind_is_not_seen_and_stays_where_last_seen(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1, UHC_HUMAN_SOUND=0)
    place(env, yaw=0.0, other=(32.5, 37.5))  # 5 blocks straight ahead
    sim = env.sim
    step_neutral(env, 4)
    obs = env.observe()
    assert obs[0, ENEMY_IN_SIGHT] == 1.0
    seen_at = shown(env)[0].copy()
    assert seen_at[2] == pytest.approx(37.5)
    # it walks behind the learner and on
    sim.pos[:, 1] = (32.5, TOP, 27.5)
    sim.combat._last_xz[:, 1] = (32.5, 27.5)
    step_neutral(env, 4)
    obs = env.observe()
    assert obs[0, ENEMY_IN_SIGHT] == 0.0
    assert shown(env)[0, 2] == pytest.approx(37.5)
    sim.pos[:, 1] = (28.5, TOP, 27.5)
    sim.combat._last_xz[:, 1] = (28.5, 27.5)
    step_neutral(env, 4)
    assert shown(env)[0, 0] == pytest.approx(32.5)
    # the true state is back after the swap
    assert sim.pos[0, 1, 0] == pytest.approx(28.5)


def test_item_switch_out_of_view_stays_hidden_until_seen(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1, UHC_HUMAN_SOUND=0)
    place(env, yaw=180.0, other=(32.5, 37.5))  # the learner faces away
    sim = env.sim
    # an opponent that keeps whatever weapon it holds (the idle one goes back to the sword)
    env.pool.act = lambda sim_, seat, aim=None, only=None: A.neutral_actions(sim_.weapon[:, seat].copy())
    sim.weapon[:, 1] = C.SWORD
    view = env.opp_view
    view.start(np.arange(sim.n))
    step_neutral(env, 3)
    assert shown(env, "weapon")[0] == C.SWORD
    sim.weapon[:, 1] = C.AXE
    step_neutral(env, 6)
    assert shown(env, "weapon")[0] == C.SWORD
    # turn to face it: 180 takes 3 decisions, then the delay (3.7 to 5.7 ticks)
    env.step(full_action(env, yaw=yaw_index(180.0)))
    step_neutral(env, 6)
    assert env.observe()[0, ENEMY_IN_SIGHT] == 1.0
    assert shown(env, "weapon")[0] == C.AXE


def test_a_swing_heard_from_behind_moves_the_belief(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1)
    place(env, yaw=0.0, other=(32.5, 27.5))  # 5 blocks straight behind, never seen
    sim = env.sim

    def swing(sim_, seat, aim=None, only=None):
        a = A.neutral_actions(sim_.weapon[:, seat].copy())
        a[:, A.ATTACK] = A.ATTACK_CLICK
        return a

    step_neutral(env, 2)
    assert shown(env)[0, 2] == pytest.approx(27.5)
    # it moves to the learner's right side, 5 blocks away, and swings there
    sim.pos[:, 1] = (27.5, TOP, 32.5)
    sim.combat._last_xz[:, 1] = (27.5, 32.5)
    env.pool.act = swing
    step_neutral(env, 1)
    env.pool.act = lambda sim_, seat, aim=None, only=None: A.neutral_actions(sim_.weapon[:, seat].copy())
    step_neutral(env, 4)
    belief = shown(env)[0]
    # bearing 90 degrees (a multiple of 45), distance 5 is placed at 4.5
    assert belief[0] == pytest.approx(32.5 - 4.5, abs=1e-6)
    assert belief[2] == pytest.approx(32.5, abs=1e-6)
    assert env.opp_view.stats["sound_moves"] >= 1


def test_delay_is_reaction_plus_ping_and_interpolates(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1, UHC_HUMAN_REACT="4,4")
    place(env, yaw=0.0, other=(32.5, 40.5))
    sim = env.sim
    for t in range(12):
        x = 32.5 + 0.1 * float(sim.ticks[0])  # set before the step, kept through it (standing)
        sim.pos[:, 1, 0] = x
        sim.combat._last_xz[:, 1, 0] = x
        env.step(full_action(env))
    # the snapshot stamped S holds the position set at S - 2, the view is 4.7 ticks late
    target = float(sim.ticks[0]) - 4.7
    assert shown(env)[0, 0] == pytest.approx(32.5 + 0.1 * (target - 2.0), abs=1e-6)


def test_swap_puts_everything_back(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1, UHC_HUMAN_OPP=1)
    place(env, yaw=0.0, other=(32.5, 27.5))
    step_neutral(env, 6)
    before = env._state_bytes()
    env.observe()
    env.action_masks()
    with env.opp_seat_view.seen():
        pass
    assert env._state_bytes() == before
    assert "enemy" not in env.sim.perception.__dict__


def test_kernel_and_numpy_agree_with_the_per_tick_turn(monkeypatch):
    runs = []
    for fast_off in (False, True):
        env = make_env(monkeypatch, n=4, seed=3, UHC_HUMAN=1, UHC_HUMAN_OPP=1)
        if fast_off:
            env.sim._fast_off = True
        rng = np.random.default_rng(9)
        env.reset()
        nvec = env.action_space.nvec
        for _ in range(60):
            masks = env.action_masks()
            act = np.zeros((4, len(nvec)), dtype=np.int64)
            off = 0
            for h, size in enumerate(nvec):
                m = masks[:, off:off + size].astype(float)
                u = rng.random((4, 1))
                act[:, h] = (np.cumsum(m / m.sum(axis=1, keepdims=True), axis=1) < u).sum(axis=1).clip(0, size - 1)
                off += size
            env.step(act)
        runs.append((env.sim.yaw.copy(), env.sim.pitch.copy(), env.sim.pos.copy(), env.sim.hp.copy()))
    for a, b in zip(*runs):
        assert a.tobytes() == b.tobytes()


def test_a_sound_that_agrees_with_the_belief_does_not_move_it(monkeypatch):
    env = make_env(monkeypatch, UHC_HUMAN=1)
    place(env, yaw=0.0, other=(31.3, 27.9))  # behind, slightly off the rounded bearing, known from the spawn
    sim = env.sim

    def swing(sim_, seat, aim=None, only=None):
        a = A.neutral_actions(sim_.weapon[:, seat].copy())
        a[:, A.ATTACK] = A.ATTACK_CLICK
        return a

    env.pool.act = swing
    step_neutral(env, 6)
    belief = shown(env)[0]
    # it swings from where it was last known, so the exact position is kept, not the rounded one
    assert belief[0] == pytest.approx(31.3) and belief[2] == pytest.approx(27.9)
    assert env.opp_view.stats["sounds_agreeing"] >= 1
    assert env.opp_view.stats["sound_moves"] == 0
