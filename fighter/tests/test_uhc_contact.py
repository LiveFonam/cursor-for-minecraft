"""Tests of the contact reward terms, the ones that answer why it never lands a hit.

Each test pins 1 claim the measurements made, so a later change that quietly undoes one of them
fails here rather than in a week of training.
"""

from dataclasses import replace

import numpy as np

from fighter import actions as A
from fighter import constants as C
from fighter.uhc import UHC_CONTACT, UhcKitRules, UhcRewardConfig, UhcVecEnv, uhc_sim_config
from fighter.uhc_drills import flat_base


def build(reward: UhcRewardConfig, n: int = 4, seed: int = 5) -> UhcVecEnv:
    return UhcVecEnv(
        n,
        base=flat_base(),
        rules=UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0),
        sim_config=uhc_sim_config(),
        uhc_reward=reward,
        seed=seed,
    )


def neutral(env: UhcVecEnv) -> np.ndarray:
    """A legal do nothing action for the learner, item head included."""
    base = A.neutral_actions(env.sim.weapon[:, 0].copy())
    return np.concatenate([base, np.zeros((env.num_envs, 1), dtype=np.int64)], axis=1)


def test_the_contact_terms_are_off_by_default():
    """The default reward is exactly what every run before these terms used."""
    default = UhcRewardConfig()
    assert default.approach == 0.0
    assert default.on_target == 0.0
    assert default.wild_swing == 0.0
    assert default.first_hit == 0.0

    env = build(default)
    try:
        env.step_async(neutral(env))
        env.step_wait()
        assert all(float(np.abs(v).sum()) == 0.0 for v in env.contact_terms.values())
    finally:
        env.close()


WITH_APPROACH = replace(UHC_CONTACT, approach=1.6)


def test_closing_the_opening_pays_about_what_it_is_priced_at():
    """The maths of the approach term, which still has to be right though it ships switched off.

    It is off because it paid for the other player's chasing and leaked over a round, not because
    the arithmetic was wrong, so the arithmetic stays under test against a config that enables it.
    """
    env = build(WITH_APPROACH)
    try:
        env.step_async(neutral(env))
        env.step_wait()
        far = env._contact_parts()["approach"].copy()
        # Put the learner on top of the other player, which is the end of the approach.
        env.sim.pos[:, 0] = env.sim.pos[:, 1]
        near = env._contact_parts()["approach"]
        gain = float(np.mean(near - far))
        assert 0.8 * WITH_APPROACH.approach < gain <= WITH_APPROACH.approach + 1e-6
    finally:
        env.close()


def test_the_approach_is_scaled_by_the_opening_not_the_arena():
    """The claim directly: widening the arena must not change what closing pays, widening the
    opening must. The term the measurements blamed divided by the arena, so a 26 block walk in a
    31 block box paid the same per block as a 7 block walk in a 24 block one."""
    env = build(WITH_APPROACH)
    try:
        env.sim.pos[:, 0] = env.sim.pos[:, 1] + np.array([20.0, 0.0, 0.0])
        before = env._contact_parts()["approach"].copy()
        env.sim.cfg = replace(env.sim.cfg, arena_half=env.sim.cfg.arena_half * 2.0)
        assert np.allclose(env._contact_parts()["approach"], before), "the arena must not matter"
        env.sim.cfg = replace(env.sim.cfg, spawn_max=env.sim.cfg.spawn_max * 2.0)
        assert not np.allclose(env._contact_parts()["approach"], before), "the opening must"
    finally:
        env.close()


def test_pointing_at_the_body_pays_once_and_losing_it_costs_the_same():
    """A potential, so staring cannot farm it."""
    env = build(UHC_CONTACT)
    try:
        env.step_async(neutral(env))
        env.step_wait()
        on = env._contact_parts()["on_target"]
        assert float(on.max()) <= UHC_CONTACT.on_target + 1e-9
        assert float(on.min()) >= 0.0
        # Walk the same state twice. A potential pays nothing for standing still.
        env.step_async(neutral(env))
        env.step_wait()
        first = float(env.contact_terms["on_target"].sum())
        env.step_async(neutral(env))
        env.step_wait()
        second = float(env.contact_terms["on_target"].sum())
        assert abs(first) < 1e-9 or abs(second) < 1e-9 or abs(first + second) < 1e-6
    finally:
        env.close()


def test_a_swing_that_cannot_land_costs_something():
    """96.7 percent of measured swings were out of reach or pointed away and were free."""
    env = build(UHC_CONTACT)
    try:
        action = neutral(env)
        action[:, A.ATTACK] = A.ATTACK_CLICK
        env.sim.pos[:, 0] = env.sim.pos[:, 1] + np.array([20.0, 0.0, 0.0])
        env.step_async(action)
        env.step_wait()
        wild = env.contact_terms["wild_swing"]
        assert float(wild.sum()) < 0.0
        assert np.allclose(wild, -UHC_CONTACT.wild_swing)
    finally:
        env.close()


def test_the_first_hit_of_a_round_is_paid_once():
    """The statistics rows showed the opening third producing no hits at all."""
    env = build(UHC_CONTACT)
    try:
        events = {"hits": np.ones((env.num_envs, 2))}
        env._aim_before = np.ones(env.num_envs, dtype=bool)
        action = neutral(env)
        paid = env._contact_now(events, action)["first_hit"]
        again = env._contact_now(events, action)["first_hit"]
        assert np.allclose(paid, UHC_CONTACT.first_hit)
        assert float(np.abs(again).sum()) == 0.0
    finally:
        env.close()


def test_a_fresh_round_can_be_paid_for_its_first_hit_again():
    env = build(UHC_CONTACT)
    try:
        events = {"hits": np.ones((env.num_envs, 2))}
        env._aim_before = np.ones(env.num_envs, dtype=bool)
        env._contact_now(events, neutral(env))
        env.sim.reset(np.ones(env.num_envs, dtype=bool))
        env._on_reset(np.ones(env.num_envs, dtype=bool))
        again = env._contact_now(events, neutral(env))["first_hit"]
        assert np.allclose(again, UHC_CONTACT.first_hit)
    finally:
        env.close()


def test_the_item_press_cost_rose_rather_than_appeared():
    """Hazard spam was close to free at 0.002 a press, which is what the kit ablation exposed."""
    assert UHC_CONTACT.item_press > UhcRewardConfig().item_press
    assert UHC_CONTACT.item_press <= 0.05, "a press should cost something, not everything"


def test_every_contact_term_is_labelled_for_the_watcher():
    """A term the farm watcher cannot see is a term that can be farmed unseen."""
    env = build(UHC_CONTACT)
    try:
        env.step_async(neutral(env))
        env.step_wait()
        assert set(env.contact_terms) == {"approach", "on_target", "wild_swing", "first_hit"}
        for value in env.contact_terms.values():
            assert value.shape == (env.num_envs,)
    finally:
        env.close()


def test_the_shipped_preset_has_the_approach_term_switched_off():
    """A farm hunt found 3 faults in it and the A/B found no benefit, so it ships at zero.

    It pays for the other player's work, banking +1.817 a round for standing still while a chaser
    walks in against +0.014 against an opponent that does not move. It leaked over a round even
    though it telescoped within one, +1.477 a round, and a quiet round leaked faster than a round
    with hits in it. And three paired chunks across six arms showed the spread between seeds wider
    than the gap between arms. The weight is kept rather than deleted so old runs can be rebuilt.
    """
    assert UHC_CONTACT.approach == 0.0
    assert UHC_CONTACT.on_target > 0.0, "the target term survived the hunt"
    assert UHC_CONTACT.first_hit > 0.0
    assert UHC_CONTACT.wild_swing > 0.0


def test_a_round_banks_only_what_its_spawn_decided():
    """The property that matters. A round's shaping sums to minus the potential it opened on, so
    the total depends on where the round started and on nothing the fighter chose. Before the
    terminal payback it summed to the terminal potential minus the spawn one, and the terminal
    half was farmable by closing the ground and stalling."""
    env = build(WITH_APPROACH, n=8, seed=11)
    try:
        env.reset()
        banked = np.zeros(env.num_envs)
        spawn = env._contact_spawn.copy()
        seen = 0
        for _ in range(1600):
            action = neutral(env)
            action[:, A.FORWARD] = A.KEY_FORWARD
            env.step_async(action)
            _obs, _reward, done, _infos = env.step_wait()
            # The per step gains plus the payback at the end. The gains alone legitimately sum to
            # the terminal potential minus the spawn one, which is the leak, and the payback is
            # what cancels it, so the test has to read both.
            banked += sum(env.contact_terms[k] for k in ("approach", "on_target"))
            banked += env.outcome_terms.get("contact_settled", 0.0)
            if done.any():
                wanted = -spawn[done]
                assert np.allclose(banked[done], wanted, atol=1e-5), (banked[done], wanted)
                banked[done] = 0.0
                spawn[done] = env._contact_spawn[done]
                seen += int(done.sum())
                if seen >= 4:
                    break
        assert seen >= 4, "no round finished, so nothing was checked"
    finally:
        env.close()
