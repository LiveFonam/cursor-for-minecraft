"""Tests of the UHC expert slots, the half of the plan the UHC network was missing.

Each test pins one property a slot has to have: it only acts in its own situation, it only takes
the heads it owns, an empty slot changes nothing, the scripts still win over a fight expert, and
a slot can own the item head, which the axe line's slots cannot.
"""

import numpy as np

from fighter import actions as A
from fighter import items as I
from fighter import uhc_experts as X
from fighter.uhc import ITEM_HEAD, UhcKitRules, UhcVecEnv, uhc_sim_config
from fighter.uhc_drills import flat_base
from fighter.uhc_obs import UHC_INTERFACE


def build(n: int = 4, seed: int = 3) -> UhcVecEnv:
    env = UhcVecEnv(
        n,
        base=flat_base(),
        rules=UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0),
        sim_config=uhc_sim_config(),
        seed=seed,
    )
    env.sim.items.count[:, :, I.GOLDEN_APPLE] = 4
    env.sim.items.count[:, :, I.WATER_BUCKET] = 2
    env.sim.items.count[:, :, I.BLOCK] = 32
    env.sim.items.count[:, :, I.PEARL] = 2
    env.sim.items.count[:, :, I.ROD] = 1
    env.sim.items.rod_left[:, :] = I.ROD_DURABILITY
    return env


def apart(env, gap: float) -> None:
    sim = env.sim
    ground = float(sim.pos[0, 0, 1])
    sim.pos[:, 0] = np.array([30.0, ground, 30.0])
    sim.pos[:, 1] = np.array([30.0 + gap, ground, 30.0])
    sim.update_sight()


def obs_of(env) -> np.ndarray:
    return np.clip(UHC_INTERFACE.observe(env.sim, 0, 2400), -5.0, 5.0)


def fixed(head_values: dict) -> callable:
    """An expert that always picks the same choice per head, so the narrowing is checkable."""

    def act(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        out = np.zeros((len(obs), len(UHC_INTERFACE.nvec)), dtype=np.int64)
        for head, value in head_values.items():
            out[:, head] = value
        return out

    return act


def test_the_slots_exist_and_say_what_they_are_for():
    experts = X.UhcExpertSet()
    rows = X.report(experts)
    assert set(rows) == {"melee", "pearl", "rod"}
    assert all(not row["filled"] for row in rows.values())
    assert all(row["note"] for row in rows.values())


def test_a_slot_can_own_the_item_head_which_the_axe_slots_cannot():
    """The UHC action space has a 12th head, and an item expert is useless without it."""
    assert ITEM_HEAD in X.PEARL.heads
    assert ITEM_HEAD in X.ROD.heads
    assert ITEM_HEAD not in X.MELEE.heads


def test_the_melee_slot_only_holds_the_arena_in_melee_range():
    env = build()
    try:
        experts = X.UhcExpertSet()
        apart(env, 2.0)
        assert experts.situations(obs_of(env))["melee"].all()
        apart(env, 20.0)
        assert not experts.situations(obs_of(env))["melee"].any()
    finally:
        env.close()


def test_the_pearl_slot_needs_low_health_and_distance():
    env = build()
    try:
        experts = X.UhcExpertSet()
        apart(env, 20.0)
        env.sim.hp[:, 0] = 20.0
        assert not experts.situations(obs_of(env))["pearl"].any(), "not while healthy"
        env.sim.hp[:, 0] = 4.0
        assert experts.situations(obs_of(env))["pearl"].all(), "low and far is its situation"
        apart(env, 2.0)
        assert not experts.situations(obs_of(env))["pearl"].any(), "not in melee"
    finally:
        env.close()


def test_only_one_slot_holds_an_arena():
    env = build()
    try:
        experts = X.UhcExpertSet()
        apart(env, 12.0)
        env.sim.hp[:, 0] = 4.0
        where = experts.situations(obs_of(env))
        stacked = sum(flags.astype(int) for flags in where.values())
        assert (stacked <= 1).all()
    finally:
        env.close()


def test_an_empty_slot_changes_no_mask():
    env = build()
    try:
        apart(env, 2.0)
        plain = UHC_INTERFACE.masks(env.sim, 0)
        layered = X.UhcLayeredInterface(scripts=()).masks(env.sim, 0)
        assert np.array_equal(plain, layered)
    finally:
        env.close()


def test_a_filled_slot_fixes_the_heads_it_owns_and_nothing_else():
    env = build()
    try:
        apart(env, 2.0)
        experts = X.UhcExpertSet()
        experts.install({"melee": fixed({A.ATTACK: 1, A.WEAPON: A.WEAPON_KEEP})})
        plain = UHC_INTERFACE.masks(env.sim, 0)
        layered = X.UhcLayeredInterface(experts=experts, scripts=()).masks(env.sim, 0)

        start = A.HEAD_OFFSETS[A.ATTACK]
        width = int(A.NVEC[A.ATTACK])
        assert (layered[:, start : start + width].sum(axis=1) == 1).all(), "its head is fixed"
        assert layered[:, start + 1].all(), "to the choice it made"

        # A head no slot owns has to be untouched.
        sneak = A.HEAD_OFFSETS[A.SNEAK]
        sneak_width = int(A.NVEC[A.SNEAK])
        assert np.array_equal(plain[:, sneak : sneak + sneak_width],
                              layered[:, sneak : sneak + sneak_width])
    finally:
        env.close()


def test_a_slot_does_not_act_outside_its_situation():
    env = build()
    try:
        apart(env, 20.0)
        env.sim.hp[:, 0] = 20.0
        experts = X.UhcExpertSet()
        experts.install({"melee": fixed({A.ATTACK: 1})})
        plain = UHC_INTERFACE.masks(env.sim, 0)
        layered = X.UhcLayeredInterface(experts=experts, scripts=()).masks(env.sim, 0)
        start = A.HEAD_OFFSETS[A.ATTACK]
        width = int(A.NVEC[A.ATTACK])
        assert np.array_equal(plain[:, start : start + width], layered[:, start : start + width])
    finally:
        env.close()


def test_the_scripts_win_over_a_fight_expert():
    """A bucket under a fall beats whatever a fight expert wanted that hand for."""
    env = build()
    try:
        apart(env, 2.0)
        env.sim.on_ground[:, 0] = False
        env.sim.vel[:, 0, 1] = -0.6
        env.sim.combat.fall_distance[:, 0] = 8.0
        experts = X.UhcExpertSet()
        experts.install({"melee": fixed({A.ATTACK: 1, A.PITCH: 0})})
        layered = X.UhcLayeredInterface(experts=experts).masks(env.sim, 0)
        item_start = X._head_start(ITEM_HEAD)
        item_width = X._head_width(ITEM_HEAD)
        legal = layered[:, item_start : item_start + item_width]
        assert (legal.sum(axis=1) == 1).all()
        assert legal[:, I.WATER_BUCKET].all(), "the clutch took the hand"
    finally:
        env.close()


def test_a_slot_cannot_choose_something_the_masks_forbid():
    """An expert may narrow the legal set, never widen it, or it would cheat the kit rules."""
    env = build()
    try:
        apart(env, 2.0)
        env.sim.items.count[:, 0, I.PEARL] = 0
        experts = X.UhcExpertSet()
        experts.install({"melee": fixed({A.ATTACK: 1})})
        layered = X.UhcLayeredInterface(experts=experts, scripts=()).masks(env.sim, 0)
        item_start = X._head_start(ITEM_HEAD)
        assert not layered[:, item_start + I.PEARL].any(), "an item it does not hold stays illegal"
    finally:
        env.close()
