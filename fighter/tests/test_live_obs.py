"""The live input path has to agree with the training one, or a bench measures the wrong thing.

The argument this file makes. A simulator is driven tick by tick, every tick is handed to the
live path as if a client had reported it, and the inputs that come back are required to match
what the simulator's own observation says, at every tick. If they ever diverge, this fails
instead of the model looking mysteriously worse on a real server.

Why it is a trajectory and not a snapshot, which is the thing this file originally got wrong.
Two of these tests used to inject one state and require the whole vector back, and they were
marked as expected failures with a note saying 40 inputs were missing from the contract. The
note was wrong about the cause. The block inputs come from the body's seen block memory, which
is the history of everywhere it has looked, and the sight sampler is jittered on a 4 phase
counter that advances on every look. So no single state can rebuild them, however complete the
contract is, and a snapshot test could never have passed. The claim worth making, and the one a
live bench actually needs, is about a trajectory: fed the same ticks in the same order from the
same spawn, the live path produces the same 247 numbers every time.

What closing it needed, in the order the parity harness gave it up.

  The arena's cover is drawn fresh per arena and per round, so sharing the world seed does not
  share it, and it is what the sight rays stop against.

  A dump is indexed with its y counted from the bottom of the world, so reported block changes
  were landing 64 blocks above where they happened. That was a silent miss rather than an error
  and it looked exactly like a memory bug.

  The posture, hands and event counters. These were found by diffing every field of a live arena
  against the arena it was mirroring, under random legal play, rather than by reading the feature
  code. 44 of 144 fields drifted and the ones the inputs read are now in the contract.

  Whether the eyes are under water, which is its own input and is not standing in water.
"""

import numpy as np
import pytest

from fighter import items as I
from fighter.live_obs import OPTIONAL, REQUIRED, LiveObs, SimClient, state_from_sim
from fighter.uhc import UhcKitRules, UhcVecEnv, uhc_sim_config
from fighter.uhc_obs import UHC_INTERFACE, layout

WORLD_SEED = 0
WORLD_SIZE = 128
NVEC = np.asarray(UHC_INTERFACE.nvec)
EDGES = np.cumsum(np.concatenate([[0], NVEC]))


@pytest.fixture(scope="module")
def live():
    bridge = LiveObs(world_seed=WORLD_SEED, world_size=WORLD_SIZE)
    yield bridge
    bridge.close()


def source(n: int = 4, seed: int = 9) -> UhcVecEnv:
    """A source of states, running the same world the live path loads.

    Matching the world by seed is not a convenience for the test, it is the design. The world
    rays reach 8 blocks and the seen block crop is 3, so reporting a volume would mean nearly
    5,000 block ids every decision. Sharing the terrain and reporting only what changed reduces
    that to a handful of entries, and this is where that assumption gets checked.
    """
    return UhcVecEnv(
        n,
        rules=UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0),
        sim_config=uhc_sim_config(),
        seed=seed,
        world_seed=WORLD_SEED,
        world_size=WORLD_SIZE,
    )


def legal_actions(sim, rng) -> np.ndarray:
    """Sample one legal choice per head, so the play reaches the states a mask allows."""
    masks = UHC_INTERFACE.masks(sim, 0)
    out = np.zeros((masks.shape[0], len(NVEC)), dtype=np.int64)
    for row in range(masks.shape[0]):
        for head in range(len(NVEC)):
            ok = np.flatnonzero(masks[row, EDGES[head] : EDGES[head + 1]])
            out[row, head] = rng.choice(ok) if len(ok) else 0
    return out


def walk(live, seed: int, ticks: int, random_play: bool, head: int = 6):
    """Drive a round and return the worst tick, as (how many inputs differed, which, when)."""
    env = source(2, seed=seed)
    rng = np.random.default_rng(seed)
    try:
        env.reset()
        live.new_round()
        client = SimClient(env.sim, seat=0, arena=0)
        worst = (0, [], -1)
        for tick in range(ticks):
            got = live.observe(client.state())["obs"]
            wanted = np.clip(UHC_INTERFACE.observe(env.sim, 0, env.max_ticks), -5.0, 5.0)[0]
            off = np.flatnonzero(~np.isclose(got, wanted, atol=1e-5))
            if len(off) > worst[0]:
                worst = (len(off), off.tolist(), tick)
            if random_play:
                action = legal_actions(env.sim, rng)
            else:
                action = np.zeros((env.num_envs, len(NVEC)), dtype=np.int64)
                action[:, head] = 1
            env.step_async(action)
            _obs, _rew, done, _info = env.step_wait()
            if bool(np.asarray(done).reshape(-1)[0]):
                live.new_round()
                client = SimClient(env.sim, seat=0, arena=0)
        return worst
    finally:
        env.close()


def test_a_whole_round_rebuilds_the_same_inputs(live):
    """The whole point. Same ticks, same 247 numbers, every tick."""
    count, which, tick = walk(live, seed=21, ticks=80, random_play=False)
    assert count == 0, f"tick {tick} differed at inputs {which[:16]}"


def test_it_agrees_under_random_legal_play(live):
    """Turning in place never pours a bucket or throws a pearl. This does.

    Random legal play is what reaches the states the posture and hand fields were missing from,
    so this is the test that would have caught them, and the one that catches the next one.
    """
    for seed in (3, 44):
        count, which, tick = walk(live, seed=seed, ticks=120, random_play=True)
        assert count == 0, f"seed {seed} tick {tick} differed at inputs {which[:16]}"


def test_a_spawn_state_needs_no_history(live):
    """One state is enough at the spawn, because there is no history yet to disagree about."""
    env = source()
    try:
        wanted = np.clip(UHC_INTERFACE.observe(env.sim, 0, env.max_ticks), -5.0, 5.0)
        for arena in range(env.num_envs):
            live.new_round()
            state = state_from_sim(env.sim, seat=0, arena=arena)
            got = live.observe(state)["obs"]
            where = np.flatnonzero(~np.isclose(got, wanted[arena], atol=1e-5))
            assert len(where) == 0, f"arena {arena} differs at inputs {where.tolist()}"
    finally:
        env.close()


def test_a_mid_fight_snapshot_is_short_exactly_the_block_inputs(live):
    """The record of why a snapshot cannot carry a fought round, so nobody tries it again.

    A live path that never saw the round remembers no blocks, so the block inputs are the ones
    that cannot agree. Everything else still has to, which is what makes this a useful test
    rather than a note: if a snapshot ever starts missing a body input, that is a real defect.
    """
    env = source(seed=21)
    try:
        env.reset()
        rng = np.random.default_rng(21)
        for _ in range(60):
            env.step_async(legal_actions(env.sim, rng))
            env.step_wait()
        wanted = np.clip(UHC_INTERFACE.observe(env.sim, 0, env.max_ticks), -5.0, 5.0)[0]
        live.new_round()
        got = live.observe(state_from_sim(env.sim, seat=0, arena=0))["obs"]
        off = set(np.flatnonzero(~np.isclose(got, wanted, atol=1e-5)).tolist())
        body = layout()["body"]
        assert not (off & set(range(body.start, body.stop))), "a body input disagreed, which is a bug"
    finally:
        env.close()


def test_the_masks_agree_through_a_round(live):
    """A wrong mask is as bad as a wrong input, since it decides what the network may do."""
    env = source(seed=33)
    rng = np.random.default_rng(33)
    try:
        env.reset()
        live.new_round()
        client = SimClient(env.sim, seat=0, arena=0)
        for tick in range(60):
            got = live.observe(client.state())["masks"]
            wanted = UHC_INTERFACE.masks(env.sim, 0)[0]
            assert np.array_equal(got, wanted), f"tick {tick} masks differ"
            env.step_async(legal_actions(env.sim, rng))
            _obs, _rew, done, _info = env.step_wait()
            if bool(np.asarray(done).reshape(-1)[0]):
                live.new_round()
                client = SimClient(env.sim, seat=0, arena=0)
    finally:
        env.close()


def test_a_skipped_tick_is_countable(live):
    """A skipped report is a slow drift in the block inputs, which is the hard kind to notice.

    It cannot be prevented from in here, so it is made visible: the bench compares the ticks the
    bridge was shown against the server's own count and refuses to trust a round that drifted.
    """
    env = source(seed=5)
    try:
        live.new_round()
        assert live.ticks_seen == 0
        for _ in range(3):
            live.observe(state_from_sim(env.sim, seat=0, arena=0))
        assert live.ticks_seen == 3
        live.new_round()
        assert live.ticks_seen == 0, "a new round starts the count again"
    finally:
        env.close()


def test_a_reported_change_lands_at_the_world_height_it_names(live):
    """The dump offset bug, pinned. A change at y is applied at y and not 64 blocks above it."""
    env = source(seed=19)
    try:
        live.new_round()
        state = state_from_sim(env.sim, seat=0, arena=0)
        x, y, z = (int(v) for v in np.floor(np.asarray(state["self_pos"])))
        state["block_changes"] = [[x + 2, y, z, 1]]
        live.observe(state)
        assert live.sim.world.get(x + 2, y, z, 0) & 0xFF == 1
        assert live.sim.world.get(x + 2, y + 64, z, 0) & 0xFF != 1, "it went 64 blocks up"
    finally:
        env.close()


def test_the_inventory_reaches_the_inputs(live):
    """An item the client reports has to show up, or the item head is choosing blind."""
    env = source(seed=5)
    try:
        state = state_from_sim(env.sim, seat=0, arena=0)
        state["self_items"] = {int(I.GOLDEN_APPLE): 7, int(I.PEARL): 1}
        first = live.observe(state)["obs"]
        state["self_items"] = {}
        second = live.observe(state)["obs"]
        assert not np.allclose(first, second), "the reported inventory changed nothing"
    finally:
        env.close()


def test_a_missing_required_field_is_an_error_not_a_zero(live):
    env = source(seed=7)
    try:
        state = state_from_sim(env.sim, seat=0, arena=0)
        del state["enemy_pos"]
        with pytest.raises(KeyError, match="enemy_pos"):
            live.observe(state)
    finally:
        env.close()


def test_a_missing_optional_field_is_named_rather_than_hidden(live):
    """So a bench can refuse to run against a client that is not reporting enough."""
    env = source(seed=11)
    try:
        state = state_from_sim(env.sim, seat=0, arena=0)
        del state["self_food"]
        del state["self_sneak"]
        out = live.observe(state)
        assert "self_food" in out["missing"]
        assert "self_sneak" in out["missing"]
    finally:
        env.close()


def test_a_full_report_leaves_nothing_missing(live):
    env = source(seed=13)
    try:
        out = live.observe(state_from_sim(env.sim, seat=0, arena=0))
        assert out["missing"] == [], f"a complete state should fall back on nothing, got {out['missing']}"
    finally:
        env.close()


def test_the_required_and_optional_lists_cover_what_a_perfect_client_sends():
    """The lists are the contract with the client, so they have to match what is used."""
    env = source(seed=17)
    try:
        state = state_from_sim(env.sim, seat=0, arena=0)
    finally:
        env.close()
    known = set(REQUIRED) | set(OPTIONAL)
    unexpected = sorted(set(state) - known)
    assert unexpected == [], f"the state carries fields the contract does not name: {unexpected}"
    for name in REQUIRED:
        assert name in state, f"a perfect client has to send {name}"
    unsent = sorted(known - set(state))
    assert unsent == [], f"the contract names fields a perfect client never sends: {unsent}"


def test_blocks_reported_by_the_client_change_the_world_inputs(live):
    """The 54 world inputs come from blocks, so reporting them has to matter."""
    env = source(seed=19)
    try:
        live.new_round()
        state = state_from_sim(env.sim, seat=0, arena=0)
        bare = live.observe(state)["obs"]
        x, y, z = (int(v) for v in np.floor(np.asarray(state["self_pos"])))
        state["blocks"] = [[x + 1, y, z, 1], [x + 1, y + 1, z, 1], [x + 1, y + 2, z, 1]]
        walled = live.observe(state)["obs"]
        assert not np.allclose(bare, walled), "a reported wall changed none of the inputs"
    finally:
        env.close()


def test_the_body_block_agrees_from_one_state(live):
    """The 63 body inputs carry no history, so a single state has to rebuild them exactly."""
    env = source(seed=23)
    try:
        wanted = np.clip(UHC_INTERFACE.observe(env.sim, 0, env.max_ticks), -5.0, 5.0)
        body = layout()["body"]
        for arena in range(env.num_envs):
            state = state_from_sim(env.sim, seat=0, arena=arena)
            got = live.observe(state)["obs"]
            where = np.flatnonzero(~np.isclose(got[body], wanted[arena][body], atol=1e-5))
            assert len(where) == 0, f"arena {arena} body inputs differ at {where.tolist()}"
    finally:
        env.close()
