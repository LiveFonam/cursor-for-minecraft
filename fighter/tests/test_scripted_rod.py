"""The hand written rod controller, and the input offsets it reads.

The controller itself measured worse than an empty slot and is not installed by default. Its docstring
carries the numbers. These tests stay because the offsets they pin are read by anything that looks at the
hook, and because a controller kept as a record has to keep working or the record is worthless.

Why the offsets get their own test. The controller reads the hook state out of the body block, whose layout
is the kit counts, then an inventory tail, then a status block. That is exactly the kind of arithmetic that
is wrong silently: an offset off by one reads a neighbouring input, the controller never casts, and nothing
raises. So every offset is checked against an observation taken from a real simulator with the state forced,
rather than against a number worked out by hand. The melee controller's inverted turn table is the reason
this file is written this way.
"""

import numpy as np

from fighter import actions as A
from fighter import items as I
from fighter.uhc import UhcKitRules, UhcVecEnv, uhc_sim_config
from fighter.uhc_experts import (
    HOOK_ON_PLAYER_INPUT,
    HOOK_OUT_INPUT,
    ROD_HEADS,
    ROD_LEFT_INPUT,
    USE_PREV_INPUT,
    UhcExpertSet,
    scripted_rod,
)
from fighter.uhc import ITEM_HEAD
from fighter.uhc_obs import UHC_INTERFACE


def arena():
    env = UhcVecEnv(
        2,
        rules=UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0),
        sim_config=uhc_sim_config(),
        seed=4,
    )
    env.sim.items.count[:, :, I.ROD] = 1
    return env


def look(env):
    return np.clip(UHC_INTERFACE.observe(env.sim, 0, env.max_ticks), -5.0, 5.0)


def test_the_hook_inputs_are_where_the_controller_thinks_they_are():
    """Forced in the simulator, read back out of the observation."""
    env = arena()
    try:
        sim = env.sim
        sim.items.hook_on[:, 0] = False
        sim.items.hook_state[:, 0] = 0
        quiet = look(env)
        assert (quiet[:, HOOK_OUT_INPUT] < 0.5).all(), "no hook is out and the input says there is"
        assert (quiet[:, HOOK_ON_PLAYER_INPUT] < 0.5).all()

        sim.items.hook_on[:, 0] = True
        sim.items.hook_state[:, 0] = I.HOOK_FLYING
        flying = look(env)
        assert (flying[:, HOOK_OUT_INPUT] > 0.5).all(), "a flying hook has to read as out"
        assert (flying[:, HOOK_ON_PLAYER_INPUT] < 0.5).all(), "a flying hook is not on the body"

        sim.items.hook_state[:, 0] = I.HOOK_ON_PLAYER
        landed = look(env)
        assert (landed[:, HOOK_OUT_INPUT] > 0.5).all()
        assert (landed[:, HOOK_ON_PLAYER_INPUT] > 0.5).all(), "a hook on the body has to read as such"
    finally:
        env.close()


def test_the_rod_durability_input_is_where_the_controller_thinks_it_is():
    env = arena()
    try:
        sim = env.sim
        sim.items.rod_left[:, 0] = I.ROD_DURABILITY
        assert (look(env)[:, ROD_LEFT_INPUT] > 0.9).all()
        sim.items.rod_left[:, 0] = 0
        assert (look(env)[:, ROD_LEFT_INPUT] == 0.0).all(), "a spent rod has to read as spent"
    finally:
        env.close()


def test_the_use_prev_input_is_where_the_controller_thinks_it_is():
    env = arena()
    try:
        env.sim.use_prev[:, 0] = False
        assert (look(env)[:, USE_PREV_INPUT] < 0.5).all()
        env.sim.use_prev[:, 0] = True
        assert (look(env)[:, USE_PREV_INPUT] > 0.5).all()
    finally:
        env.close()


def forced(env, *, hook_out, on_player, use_prev, rod_left=I.ROD_DURABILITY):
    sim = env.sim
    sim.items.hook_on[:, 0] = hook_out
    sim.items.hook_state[:, 0] = I.HOOK_ON_PLAYER if on_player else I.HOOK_FLYING
    sim.use_prev[:, 0] = use_prev
    sim.items.rod_left[:, 0] = rod_left
    # Stand the bodies in line, so the aim is already settled and the press is the only question.
    ground = float(sim.pos[0, 0, 1])
    sim.pos[:, 0] = np.array([30.0, ground, 30.0])
    sim.pos[:, 1] = np.array([30.0, ground, 42.0])
    sim.yaw[:, 0] = 0.0
    sim.pitch[:, 0] = 0.0
    sim.update_sight()
    obs = look(env)
    mask = UHC_INTERFACE.masks(env.sim, 0)
    return scripted_rod(obs, mask)


def test_it_casts_when_nothing_is_out_and_the_aim_is_settled():
    env = arena()
    try:
        action = forced(env, hook_out=False, on_player=False, use_prev=False)
        assert int(action[0, A.USE]) == 1, "it should cast"
        assert int(action[0, ITEM_HEAD]) == I.ROD, "with the rod selected"
    finally:
        env.close()


def test_it_releases_the_key_so_the_next_press_registers():
    """The simulator fires an item on a change of the item input, so a held key casts once and never pulls."""
    env = arena()
    try:
        action = forced(env, hook_out=False, on_player=False, use_prev=True)
        assert int(action[0, A.USE]) == 0, "the key was already down, so this decision has to let go"
    finally:
        env.close()


def test_it_reels_when_the_hook_is_on_the_body():
    env = arena()
    try:
        action = forced(env, hook_out=True, on_player=True, use_prev=False)
        assert int(action[0, A.USE]) == 1
    finally:
        env.close()


def test_it_waits_while_the_hook_is_still_flying():
    env = arena()
    try:
        action = forced(env, hook_out=True, on_player=False, use_prev=False)
        assert int(action[0, A.USE]) == 0, "a second cast while one is in the air throws the first away"
    finally:
        env.close()


def test_a_spent_rod_is_not_pressed():
    env = arena()
    try:
        action = forced(env, hook_out=False, on_player=False, use_prev=False, rod_left=0)
        assert int(action[0, A.USE]) == 0
    finally:
        env.close()


def test_it_owns_only_its_slot_heads():
    env = arena()
    try:
        action = forced(env, hook_out=True, on_player=True, use_prev=False)
        for which in range(len(UHC_INTERFACE.nvec)):
            if which in ROD_HEADS:
                continue
            assert int(action[0, which]) == 0, f"it filled head {which}, which the rod slot does not own"
        assert A.FORWARD not in ROD_HEADS, "the feet stay with the top network while the hook is in the air"
    finally:
        env.close()


def test_the_rod_slot_can_be_filled_by_name():
    experts = UhcExpertSet()
    experts.load_from({"rod": "scripted-rod"})
    assert experts.filled()["rod"]
    assert experts.loaded["rod"] is scripted_rod
