"""The UHC benchmark ladder: item use, item legality, and the order of the rungs."""

import numpy as np
import pytest

from fighter import actions as A
from fighter import constants as C
from fighter import items as I
from fighter import opponents as O
from fighter import uhc_opponents as U
from fighter.uhc_drills import FLOOR_Y, flat_base
from fighter.world import blocks as B

TOP = FLOOR_Y + 1.0
CENTER = 32.5
MELEE_GAP = 4.0
NO_ITEMS = U.UhcKitRules(full_rate=0.0, empty_rate=1.0, gear_drop=0.0, armor_drop=0.0, banned=tuple(U.KIT_ITEMS))
# The ladder rungs. UHC_SCRIPTED also holds tower_archer, which is deliberately not a rung (see
# test_tower_archer_is_scripted_but_outside_the_ladder), so the rung tests run on the ladder itself.
NAMES = tuple(rung.name for rung in U.LADDER)


@pytest.fixture(scope="module")
def world():
    flat = flat_base()
    yield flat
    flat.close()


@pytest.fixture(scope="module", autouse=True)
def clean_names():
    """Leave `opponents.SCRIPTED` as it was found.

    Later test files walk every name in it and call them on a plain simulator, and
    a rung needs the UHC hands, so the names cannot be left behind.
    """
    before = dict(O.SCRIPTED)
    yield
    U.unregister()
    assert dict(O.SCRIPTED) == before


def arena(world, name, n=1, rules=None, max_ticks=400, seed=5):
    """Return a round whose opponent seat is 1 rung of the ladder."""
    return U.ladder_env(n, seed=seed, mix={name: 1.0}, rules=rules, max_ticks=max_ticks, base=world)


def _put(sim, seat, x, y, z, ground=True):
    rest = -C.GRAVITY * C.VERTICAL_DRAG if ground else 0.0
    sim.pos[:, seat] = (x, y, z)
    sim.vel[:, seat] = (0.0, rest, 0.0)
    sim.on_ground[:, seat] = ground
    sim.body.last_move[:, seat] = 0.0
    sim.combat.server_vel[:, seat] = (0.0, rest, 0.0)
    sim.combat.server_ground[:, seat] = ground
    sim.combat.fall_distance[:, seat] = 0.0
    sim.combat._last_xz[:, seat] = (x, z)


def place(env, gap=3.0, hp=None, height=0.0):
    """Put the fighter in the middle and the rung `gap` blocks away, both facing each other."""
    sim = env.sim
    _put(sim, 0, CENTER, TOP, CENTER)
    _put(sim, 1, CENTER, TOP + height, CENTER + gap, ground=height == 0.0)
    sim.yaw[:, 0] = 0.0
    sim.yaw[:, 1] = 180.0
    sim.pitch[:, :] = 0.0
    if hp is not None:
        sim.hp[:, 1] = hp
    sim.update_sight()
    # Both scripts read the last seen position, so start them with the true one.
    sim.perception.seen_pos[:, 0] = sim.pos[:, 1]
    sim.perception.seen_pos[:, 1] = sim.pos[:, 0]


def idle_fighter(env):
    """Return a learner action that does nothing and holds no item."""
    sim = env.sim
    heads = A.neutral_actions(sim.weapon[:, 0].copy())
    return np.concatenate([heads, np.zeros((sim.n, 1), dtype=np.int64)], axis=1)


def walking_fighter(env):
    """Return a learner action that walks at the rung without swinging."""
    sim = env.sim
    heads = O.walker(sim, 0, env.kit_rng)
    heads[:, A.ATTACK] = 0
    return np.concatenate([heads, np.zeros((sim.n, 1), dtype=np.int64)], axis=1)


def swinging_fighter(env):
    """Return the action of `swinger`, the heaviest weight in the current fight mix."""
    sim = env.sim
    heads = O.swinger(sim, 0, env.kit_rng)
    return np.concatenate([heads, np.zeros((sim.n, 1), dtype=np.int64)], axis=1)


def watch(env, act, steps):
    """Step a round and return what the rung held, what it changed and when."""
    sim = env.sim
    seen = {
        "used": np.zeros(I.NUM_ITEMS, dtype=np.int64),
        "first": {},
        "in_web": False,
        "in_lava": False,
        "wet": False,
        "hooked": False,
        "reeled": False,
        "pearl": False,
        "absorption": 0.0,
        "pull_move": 0.0,
        "gap": [],
    }
    for step in range(steps):
        hooked = sim.items.hook_on[:, 1] & (sim.items.hook_state[:, 1] == I.HOOK_ON_PLAYER)
        seen["hooked"] |= bool(hooked.any())
        was = sim.pos[:, 0].copy()
        env.step(act(env))
        reeled = hooked & ~sim.items.hook_on[:, 1]
        seen["reeled"] |= bool(reeled.any())
        if reeled.any():
            moved = np.linalg.norm(sim.pos[:, 0] - was, axis=1)
            seen["pull_move"] = max(seen["pull_move"], float(moved[reeled].max()))
        for code in np.unique(sim.items.input[:, 1]):
            if code == I.NO_ITEM:
                continue
            seen["used"][int(code)] += int((sim.items.input[:, 1] == code).sum())
            seen["first"].setdefault(int(code), step)
        seen["in_web"] |= bool(sim.combat.in_web[:, 0].any())
        seen["in_lava"] |= bool(sim.combat.in_lava[:, 0].any())
        seen["wet"] |= bool(sim.combat.in_water[:, 1].any())
        seen["pearl"] |= bool(sim.items.pearl_on[:, 1].any())
        seen["absorption"] = max(seen["absorption"], float(sim.combat.absorption[:, 1].max()))
        flat = sim.pos[:, 1] - sim.pos[:, 0]
        seen["gap"].append(float(np.hypot(flat[0, 0], flat[0, 2])))
    return seen


def cells(env, value, radius=6, arena_index=0):
    """Count blocks of 1 kind on and just above the floor around the middle."""
    world = env.sim.world
    found = 0
    for x in range(int(CENTER) - radius, int(CENTER) + radius + 1):
        for z in range(int(CENTER) - radius, int(CENTER) + radius + 1):
            for y in (FLOOR_Y, FLOOR_Y + 1, FLOOR_Y + 2):
                if world.block(x, y, z, arena_index) == value:
                    found += 1
    return found


def play(env, act, rounds):
    """Play until `rounds` rounds have finished and return the learner's wins, losses and draws."""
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


def test_the_ladder_is_ordered_and_says_what_it_leaves_out():
    assert [rung.name for rung in U.LADDER] == list(NAMES)
    assert len(set(NAMES)) == len(NAMES)
    steps = [rung.difficulty for rung in U.LADDER]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    for rung in U.LADDER:
        assert rung.items, rung.name
        assert len(rung.models.split()) >= 10, rung.name
        assert len(rung.skips.split()) >= 10, rung.name
        assert "does not" in rung.skips or "never" in rung.skips or "cannot" in rung.skips, rung.name


def test_tower_archer_is_scripted_but_outside_the_ladder():
    assert "tower_archer" in U.UHC_SCRIPTED
    assert "tower_archer" not in NAMES
    assert "tower_archer" not in U.UHC_LADDER_MIX
    # The hazard scenarios and the Dominance clone are scripted opponents outside the ladder too.
    others = {"tower_archer", "dominance", "dominance_machine"} | set(U.HAZARD_SCRIPTED)
    assert not others & set(NAMES)
    assert set(U.UHC_SCRIPTED) == set(NAMES) | others


def test_register_adds_the_rungs_and_returns_a_mix_the_pool_can_read():
    mix = U.register()
    assert U.register() == mix
    for name in NAMES:
        assert O.SCRIPTED[name] is U.UHC_SCRIPTED[name]
    assert set(mix) <= set(O.SCRIPTED)
    assert set(NAMES) <= set(mix)
    assert all(weight > 0 for weight in mix.values())
    assert set(U.UHC_LADDER_MIX) == set(NAMES)


def test_a_rung_returns_the_shared_heads_and_hands_its_item_over_once(world):
    env = arena(world, "apple_shielder")
    try:
        place(env, gap=4.0, hp=5.0)
        heads = U.UHC_SCRIPTED["apple_shielder"](env.sim, 1, env.kit_rng)
        assert heads.shape == (env.num_envs, len(A.NVEC))
        assert heads.dtype == np.int64
        assert U.uhc_item_codes(env.sim, 1)[0] == I.GOLDEN_APPLE
        assert U.uhc_item_codes(env.sim, 1)[0] == I.NO_ITEM
        assert U.rung_actions("apple_shielder", env.sim, 1, env.kit_rng).shape == (env.num_envs, len(A.NVEC) + 1)
    finally:
        env.close()


def test_the_apple_rung_eats_and_gains_absorption(world):
    env = arena(world, "apple_shielder")
    try:
        place(env, gap=4.0, hp=5.0)
        before = int(env.sim.items.count[0, 1, I.GOLDEN_APPLE])
        seen = watch(env, idle_fighter, 60)
        assert seen["used"][I.GOLDEN_APPLE] >= I.USE_DURATION // 2
        assert int(env.sim.items.count[0, 1, I.GOLDEN_APPLE]) == before - 1
        assert seen["absorption"] > 0.0
        assert env.sim.hp[0, 1] > 5.0
    finally:
        env.close()


def test_the_apple_rung_keeps_fighting_without_an_apple(world):
    env = arena(world, "apple_shielder", rules=NO_ITEMS)
    try:
        place(env, gap=4.0, hp=5.0)
        seen = watch(env, idle_fighter, 80)
        assert seen["used"].sum() == 0
        assert int(env.hands.illegal_items[1]) == 0
        assert env.sim.hp[0, 0] < C.MAX_HEALTH
    finally:
        env.close()


def test_the_bucket_rung_breaks_its_own_fall(world):
    env = arena(world, "bucket_user")
    try:
        place(env, gap=6.0, height=11.0)
        before = int(env.sim.items.count[0, 1, I.WATER_BUCKET])
        empty = int(env.sim.items.count[0, 1, I.EMPTY_BUCKET])
        seen = watch(env, idle_fighter, 40)
        assert seen["used"][I.WATER_BUCKET] >= 1
        assert int(env.sim.items.count[0, 1, I.WATER_BUCKET]) == before - 1
        assert int(env.sim.items.count[0, 1, I.EMPTY_BUCKET]) >= empty + 1
        assert seen["wet"]
        assert cells(env, B.WATER) >= 1
        assert float(env.sim.combat.environment_damage[0, 1]) == 0.0
    finally:
        env.close()


def test_the_bucket_rung_pours_lava_on_the_near_ground(world):
    env = arena(world, "bucket_user")
    try:
        place(env, gap=3.2)
        before = int(env.sim.items.count[0, 1, I.LAVA_BUCKET])
        seen = watch(env, walking_fighter, 60)
        assert seen["used"][I.LAVA_BUCKET] >= 1
        after = int(env.sim.items.count[0, 1, I.LAVA_BUCKET])
        assert after <= before - 1
        assert int(env.sim.items.count[0, 1, I.EMPTY_BUCKET]) >= before - after
        assert cells(env, B.LAVA) >= 1
        assert seen["in_lava"] or float(env.sim.combat.environment_damage[0, 0]) > 0.0
    finally:
        env.close()


def test_the_web_rung_traps_the_fighter_on_its_way_in(world):
    env = arena(world, "web_trapper")
    try:
        place(env, gap=3.0)
        before = int(env.sim.items.count[0, 1, I.COBWEB])
        seen = watch(env, walking_fighter, 80)
        assert seen["used"][I.COBWEB] >= 1
        assert int(env.sim.items.count[0, 1, I.COBWEB]) < before
        assert cells(env, B.COBWEB) >= 1
        assert seen["in_web"]
    finally:
        env.close()


def test_the_web_rung_waits_between_webs(world):
    steps = 60
    env = arena(world, "web_trapper")
    try:
        place(env, gap=3.0)
        seen = watch(env, idle_fighter, steps)
        # 1 press per gap at most, counted in decisions rather than in the kit,
        # since a round that ends inside the window deals a fresh kit.
        assert 1 <= seen["used"][I.COBWEB] <= 2 * steps // U.WEB_GAP + 1
    finally:
        env.close()


def test_the_pearl_rung_escapes_when_it_is_losing(world):
    env = arena(world, "pearl_runner")
    try:
        place(env, gap=2.5, hp=8.0)
        before = int(env.sim.items.count[0, 1, I.PEARL])
        seen = watch(env, idle_fighter, 60)
        assert seen["used"][I.PEARL] >= 1
        assert int(env.sim.items.count[0, 1, I.PEARL]) == before - 1
        assert seen["pearl"]
        assert max(seen["gap"]) >= min(seen["gap"]) + 6.0
    finally:
        env.close()


def test_the_pearl_rung_does_not_pearl_at_full_health(world):
    env = arena(world, "pearl_runner")
    try:
        place(env, gap=2.5, hp=C.MAX_HEALTH)
        before = int(env.sim.items.count[0, 1, I.PEARL])
        seen = watch(env, idle_fighter, 30)
        assert seen["used"][I.PEARL] == 0
        assert int(env.sim.items.count[0, 1, I.PEARL]) == before
    finally:
        env.close()


def test_the_rod_rung_hooks_the_fighter_and_reels_it_in(world):
    env = arena(world, "rod_puller")
    try:
        place(env, gap=10.0)
        left = int(env.sim.items.rod_left[0, 1])
        seen = watch(env, idle_fighter, 30)
        assert seen["used"][I.ROD] >= 2
        assert seen["hooked"]
        assert seen["reeled"]
        # The fighter does nothing, so the reel is the only force that could move it
        # on the decision the hook comes off. The reel moves only the server's copy
        # (18 of 18 real reels left the hooked player where it stood), so it stays put.
        # Unbreaking 3 makes the durability cost a coin flip, so the cost is only allowed to drop.
        assert seen["pull_move"] < 0.05
        assert int(env.sim.items.rod_left[0, 1]) <= left
    finally:
        env.close()


def test_the_top_rung_pearls_before_it_eats(world):
    env = arena(world, "kit_fighter")
    try:
        place(env, gap=3.0, hp=U.PEARL_HEALTH - 0.5)
        seen = watch(env, idle_fighter, 60)
        assert seen["used"][I.PEARL] >= 1
        assert seen["used"][I.GOLDEN_APPLE] >= I.USE_DURATION // 2
        assert seen["first"][I.PEARL] < seen["first"][I.GOLDEN_APPLE]
        assert seen["absorption"] > 0.0
    finally:
        env.close()


def test_the_suggested_training_mix_runs_and_uses_items(world):
    """Play the mix the trainer would pick up, with the random kits of a real run."""
    env = U.ladder_env(
        16, seed=29, mix=U.register(), rules=U.UhcKitRules(), max_ticks=400, base=world
    )
    try:
        env.reset()
        used = np.zeros(I.NUM_ITEMS, dtype=np.int64)
        for _ in range(200):
            env.step(walking_fighter(env))
            for code in np.unique(env.sim.items.input[:, 1]):
                if code != I.NO_ITEM:
                    used[int(code)] += 1
        # Only the rungs ask for items, so the item count stays clean. The weapon
        # count does not, because the axe scripts of the shared mix read the kit
        # type's weapon table and reach for an axe this round's draw removed. That
        # is their own behaviour, and `test_every_rung_keeps_inside_the_item_and_weapon_rules`
        # holds the rungs to the stricter rule.
        assert int(env.hands.illegal_items[1]) == 0
        assert used[[I.GOLDEN_APPLE, I.WATER_BUCKET, I.LAVA_BUCKET, I.COBWEB, I.PEARL, I.ROD]].sum() > 0
    finally:
        env.close()


@pytest.mark.parametrize("name", NAMES)
def test_no_rung_reaches_for_an_item_it_does_not_have(world, name):
    env = arena(world, name, n=4, rules=NO_ITEMS, max_ticks=200)
    try:
        env.reset()
        for _ in range(120):
            env.step(walking_fighter(env))
            assert not (env.sim.items.input[:, 1] != I.NO_ITEM).any()
        assert int(env.hands.illegal_items[1]) == 0
        assert int(env.hands.illegal_weapons[1]) == 0
    finally:
        env.close()


@pytest.mark.parametrize("name", NAMES)
def test_every_rung_keeps_inside_the_item_and_weapon_rules(world, name):
    """Random kits, so some rounds take the axe, the bow, the shield or an item away."""
    env = arena(world, name, n=4, rules=U.UhcKitRules(), max_ticks=200)
    try:
        env.reset()
        for _ in range(300):
            env.step(walking_fighter(env))
        assert int(env.hands.illegal_items[1]) == 0
        assert int(env.hands.illegal_weapons[1]) == 0
    finally:
        env.close()


@pytest.mark.parametrize("name", NAMES)
def test_every_rung_beats_a_fighter_that_does_nothing(world, name):
    env = arena(world, name, n=8, max_ticks=600, seed=17)
    try:
        wins, losses, draws = play(env, idle_fighter, 16)
        assert wins == 0, (name, wins, losses, draws)
        # A rung that spends part of the round placing a web or pouring lava lets
        # some rounds run out of time, so the gate is 3 knockouts in 4.
        assert losses >= 12, (name, wins, losses, draws)
    finally:
        env.close()


@pytest.mark.parametrize("name", NAMES)
def test_every_rung_beats_the_strongest_opponent_of_the_current_mix(world, name):
    """The point of the ladder. `swinger` carries the weight of `uhc_train.FIGHT_MIX`."""
    env = arena(world, name, n=8, max_ticks=600, seed=31)
    try:
        wins, losses, draws = play(env, swinging_fighter, 16)
        assert losses > wins, (name, wins, losses, draws)
    finally:
        env.close()


def test_the_difficulty_numbers_come_from_the_measurement(world):
    """The numbers in `LADDER` are the measured reference rates, not a guess."""
    for rung in U.LADDER:
        assert rung.difficulty == U.difficulty_of(U.MEASURED[rung.name]), rung.name
    ranked = sorted(U.MEASURED, key=lambda name: -U.MEASURED[name])
    assert [name for name in ranked if name in NAMES] == list(NAMES)


def test_the_focus_flag_reweights_only_what_it_names():
    """Which is the knob for a floor no fixed rule could lift.

    `UHC_FIGHT_MIX` gives `pvp_basic` a weight of 1.0 out of about 16, so roughly 6 per cent of rounds,
    and it is the opponent the fighter does worst against by a wide margin: 39.8 per cent of decided
    rounds through the melee slot against 100.0 for the mineflayer fighter and 92.6 for `pvp_sweat`, over
    2 seeds at 125 rounds a case. Four hand written rules each lifted some opponents and dropped others
    without ever moving that floor, so the remaining lever is how often it is met.

    A typo has to be refused rather than accepted. Adding an unknown name to the mix would train against
    an opponent that does not exist, which shows up as a weight that simply never fires and reads like a
    mix that was never applied.
    """
    from fighter.uhc_train import FIGHT_MIX, _focus_mix

    assert _focus_mix(None) is None
    assert _focus_mix("") is None
    base = dict(FIGHT_MIX)
    out = _focus_mix("pvp_basic=4.0,shield_holder=2.0")
    assert out["pvp_basic"] == 4.0
    assert out["shield_holder"] == 2.0
    untouched = {name: weight for name, weight in base.items()
                 if name not in ("pvp_basic", "shield_holder")}
    assert all(out[name] == weight for name, weight in untouched.items())
    assert set(out) == set(base), "the focus must not add or drop opponents"
    for bad in ("pvp_bassic=4.0", "pvp_basic", "=4.0"):
        try:
            _focus_mix(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"--focus should refuse {bad!r}")


def test_a_league_snapshot_is_detached_from_the_live_fighter():
    """A snapshot that shares weights is the fighter playing itself as it is now, which teaches nothing.

    This line has never had self play. The axe trainer adds `NumpyPolicy.from_sb3(self.model)` to its pool
    every 250 thousand steps and every axe mix carries `LEAGUE` at 2.0 to 4.0. `UHC_FIGHT_MIX` has no league
    entry and the UHC trainer never took a snapshot, so the UHC fighter has only ever fought fixed scripts,
    which caps it at the strongest script in its mix.

    It could not reuse the axe mechanism, because `NumpyPolicy.from_sb3` walks only
    `mlp_extractor.policy_net` and would silently drop the UHC network's shared, body and world branches.
    So the snapshot stays a torch policy and is copied through a file. This pins that the copy is real, and
    that it still answers the only call the pool ever makes on it.
    """
    import numpy as np
    import torch

    from fighter.uhc_train import TorchSnapshot, build_uhc_model
    from fighter.uhc_obs import UHC_INTERFACE
    from fighter.uhc_stats import fight_env

    env = fight_env(2, {"idle": 1.0}, seed=3, track=False)
    try:
        model = build_uhc_model(env, seed=3)
        snap = TorchSnapshot(model)
        before = [p.detach().clone() for p in snap.model.policy.parameters()]

        # Move the live model somewhere the snapshot must not follow.
        with torch.no_grad():
            for p in model.policy.parameters():
                p.add_(1.0)
        after = [p.detach().clone() for p in snap.model.policy.parameters()]
        assert all(torch.equal(a, b) for a, b in zip(before, after)), (
            "the snapshot moved with the live model, so it is not a past version of anything"
        )
        moved = [p.detach().clone() for p in model.policy.parameters()]
        assert not all(torch.equal(a, b) for a, b in zip(before, moved)), "the test did not move the model"

        # And it answers the one call the pool makes, at the width the pool slices.
        obs = env.observe()
        masks = env.action_masks()
        acted = snap.act(obs, masks, np.random.default_rng(0))
        assert acted.shape == (2, len(UHC_INTERFACE.nvec)), acted.shape
        assert (acted >= 0).all()
    finally:
        env.close()


def test_the_league_weight_is_off_unless_asked_for():
    """Because every run before this one trained without it, and a silent change makes them incomparable."""
    import inspect

    from fighter.uhc_train import train_fight

    assert inspect.signature(train_fight).parameters["league"].default == 0.0


def test_an_empty_league_quietly_plays_a_script():
    """The flaw the seeding fixes, pinned so nobody re-introduces it.

    `_act_league` sends every arena whose snapshot index is still -1 to `swinger`. That is a sensible
    fallback, and it means an empty league is indistinguishable from self play in the fight rows, which
    label the opponent "league" either way. Measured on the first self play arm: 123 of its first 1536
    fights were marked league before a single snapshot existed. So the trainer now adds a snapshot of the
    fighter before the first chunk rather than only at chunk boundaries.
    """
    import numpy as np

    from fighter.opponents import LEAGUE, OpponentPool

    pool = OpponentPool(4, seed=1)
    pool.set_mix({LEAGUE: 1.0})
    assert pool.snapshots == [], "a fresh pool has no past versions"
    pool.assign(np.ones(4, dtype=bool))
    assert (pool.snapshot_of == -1).all(), (
        "with no snapshots every league arena falls back to a script, which is why the trainer seeds it"
    )
