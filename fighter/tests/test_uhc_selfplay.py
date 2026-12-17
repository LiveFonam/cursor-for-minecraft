"""UHC self play: the snapshot view, the item channel, the draw weights and the league cap."""

import pickle

import numpy as np
import pytest

from fighter import actions as A
from fighter import items as I
from fighter import opponents as O
from fighter import uhc_opponents as U
from fighter import uhc_selfplay as S
from fighter.uhc_drills import flat_base
from fighter.uhc_obs import NUM_ITEM_ACTIONS, UHC_INTERFACE


class StubPolicy:
    """A policy that records what it was asked for and answers inside the mask.

    It takes the highest item the mask allows and holds the use key, so a round
    with this snapshot in the opponent seat proves the view, the masks and the item
    channel all arrive, without loading torch.
    """

    def __init__(self):
        self.obs_shapes: list[tuple[int, ...]] = []
        self.mask_shapes: list[tuple[int, ...]] = []
        self.seen: list[np.ndarray] = []

    def predict(self, obs, deterministic=False, action_masks=None):
        self.obs_shapes.append(tuple(obs.shape))
        self.mask_shapes.append(tuple(action_masks.shape))
        self.seen.append(np.asarray(obs).copy())
        rows = len(obs)
        items = np.asarray(action_masks)[:, A.MASK_SIZE :]
        codes = (items * np.arange(NUM_ITEM_ACTIONS)).argmax(axis=1)
        out = np.zeros((rows, len(A.NVEC) + 1), dtype=np.int64)
        out[:, A.YAW] = A.NEUTRAL_YAW
        out[:, A.PITCH] = A.NEUTRAL_PITCH
        out[:, A.FORWARD] = A.KEY_FORWARD
        out[:, A.USE] = 1
        out[:, len(A.NVEC)] = codes
        return out, None


def stub(name="stub", steps=0):
    return S.Snapshot(name=name, policy=StubPolicy(), steps=steps)


@pytest.fixture(scope="module")
def world():
    flat = flat_base()
    yield flat
    flat.close()


@pytest.fixture(scope="module", autouse=True)
def clean_names():
    before = dict(O.SCRIPTED)
    yield
    U.unregister()
    assert dict(O.SCRIPTED) == before


def arena(world, n=4, share=1.0, mix=None, seed=5, max_ticks=200, keep=S.MAX_NETS):
    env = S.selfplay_env(
        n, mix=mix if mix is not None else {"idle": 1.0}, seed=seed, max_ticks=max_ticks,
        self_share=share, base=world, keep=keep,
    )
    return env


def learner(env):
    sim = env.sim
    heads = A.neutral_actions(sim.weapon[:, 0].copy())
    return np.concatenate([heads, np.zeros((sim.n, 1), dtype=np.int64)], axis=1)


def test_a_snapshot_reads_the_uhc_view_and_the_item_masks(world):
    env = arena(world)
    try:
        policy = stub()
        env.pool.add(policy)
        env.reset()
        for _ in range(10):
            env.step(learner(env))
        seen = policy.policy
        assert seen.obs_shapes, "the snapshot never acted"
        assert {shape[1] for shape in seen.obs_shapes} == {UHC_INTERFACE.obs_dim}
        assert {shape[1] for shape in seen.mask_shapes} == {UHC_INTERFACE.mask_size}
        assert UHC_INTERFACE.obs_dim == 247
        stacked = np.concatenate(seen.seen)
        assert np.isfinite(stacked).all()
        assert np.abs(stacked).max() <= S.OBS_CLIP
    finally:
        env.close()


def test_the_item_choice_of_a_snapshot_reaches_the_simulator(world):
    env = arena(world)
    try:
        env.pool.add(stub())
        env.reset()
        used = np.zeros(I.NUM_ITEMS, dtype=np.int64)
        for _ in range(40):
            env.step(learner(env))
            for code in np.unique(env.sim.items.input[:, 1]):
                if code != I.NO_ITEM:
                    used[int(code)] += 1
        assert used.sum() > 0, "no item ever reached the simulator"
        assert int(env.hands.illegal_items[1]) == 0
        assert int(env.hands.illegal_weapons[1]) == 0
    finally:
        env.close()


def test_the_scripted_opponents_keep_their_share_of_the_arenas(world):
    env = arena(world, n=32, share=0.5, mix=U.UHC_LADDER_MIX, seed=9)
    try:
        env.pool.add(stub())
        env.reset()
        nets = env.pool.net_of >= 0
        assert nets.any() and (~nets).any(), nets.sum()
        names = {env.pool.name_of(i) for i in range(env.num_envs)}
        assert any(name.startswith("self:") for name in names)
        assert any(name in U.UHC_SCRIPTED for name in names)
        for _ in range(5):
            env.step(learner(env))
        assert int(env.hands.illegal_items[1]) == 0
    finally:
        env.close()


def test_self_play_turns_off_with_its_share(world):
    env = arena(world, share=0.0)
    try:
        env.pool.add(stub())
        env.reset()
        assert (env.pool.net_of < 0).all()
        for _ in range(5):
            env.step(learner(env))
        assert env.pool.nets[0].policy.obs_shapes == []
    finally:
        env.close()


def test_the_versions_that_beat_the_learner_are_played_more():
    pool = S.SelfPlayPool(8, seed=3)
    pool.add(stub("loser"))
    pool.add(stub("winner"))
    pool.net_of[:] = -1
    pool.net_of[0] = 0
    pool.net_of[1] = 1
    for _ in range(10):
        pool.record(np.array([0, 1]), np.array([True, False]))
    probs = pool.net_probs()
    assert probs[1] > probs[0]
    rate = (pool.net_wins[:2] + 1.0) / (pool.net_games[:2] + 2.0)
    weight = (1.0 - rate) ** S.HARD_POWER + S.WEIGHT_FLOOR
    assert np.allclose(probs, weight / weight.sum())


def test_a_full_league_keeps_the_oldest_and_the_newest():
    pool = S.SelfPlayPool(8, seed=3, keep=4)
    for i in range(7):
        pool.add(stub(f"v{i}"))
    assert [net.name for net in pool.nets] == ["v0", "v4", "v5", "v6"]
    assert len(pool.nets) == pool.keep


def test_an_arena_that_loses_its_version_is_given_another():
    pool = S.SelfPlayPool(8, seed=3, keep=3)
    for i in range(3):
        pool.add(stub(f"v{i}"))
    pool.net_of[:] = 1
    pool.net_games[1] = 4.0
    pool.net_wins[1] = 1.0
    pool.add(stub("v3"))
    assert [net.name for net in pool.nets] == ["v0", "v2", "v3"]
    assert (pool.net_of < len(pool.nets)).all()
    assert (pool.net_of >= 0).any()


def test_the_pool_leaves_its_policies_out_of_a_checkpoint():
    """A torch policy must never be the thing that breaks a checkpoint.

    The UHC interface holds its input blocks as lambdas, so a UHC pool does not
    pickle today whatever is in it, and `__getstate__` keeps the policies out so
    that stays the only reason.
    """
    pool = S.SelfPlayPool(4, seed=3)
    pool.add(stub())
    assert pool.__getstate__()["nets"] == []
    assert pool.__getstate__()["rivals"] == []
    with pytest.raises((AttributeError, pickle.PicklingError)):
        pickle.dumps(pool)


@pytest.mark.parametrize("deterministic", (False, True))
def test_a_saved_run_loads_and_plays_the_opponent_seat(world, tmp_path, deterministic):
    """The slow one. A real UHC network, saved, reloaded and put in the other seat."""
    from fighter.uhc_net import build_uhc_model

    env = arena(world, n=4, share=1.0, max_ticks=120)
    try:
        model = build_uhc_model(env, seed=1, n_steps=16, batch_size=32)
        path = tmp_path / "run.zip"
        model.save(path)
        frozen = S.freeze(model, "live")
        loaded = S.load_snapshot(path, "saved")
        assert loaded.steps == frozen.steps == int(model.num_timesteps)
        env.pool.deterministic = deterministic
        env.pool.add(loaded)
        env.reset()
        for _ in range(30):
            env.step(learner(env))
        assert int(env.hands.illegal_items[1]) == 0
        assert int(env.hands.illegal_weapons[1]) == 0
        assert env.sim.ticks.max() > 0
    finally:
        env.close()
