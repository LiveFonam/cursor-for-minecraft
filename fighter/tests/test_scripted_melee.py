"""The hand written melee controller that can fill the melee slot without a drill behind it.

Why it is written out rather than trained, which is what these tests pin. The measurements say the melee
aim is a closed form answer to a stationary target: with the body really inside attack reach the trained
fighter aims at it on 35 per cent of decisions, the error is pitch rather than yaw at 28 degrees against 14,
and the body crosses the view at a median of 0.00 degrees a decision, so there is nothing to track and
nothing to predict. The expert drilled for it learned to spam instead, doubling the swing rate to 92 per
cent while throwing a third of those swings with no charge, which does a fraction of the damage and resets
the cooldown.

Each test pins one thing the controller must not get wrong, because a slot acts by narrowing the mask and a
wrong narrowing is worse than an empty slot: the top network then samples a bad choice with probability one.
"""

import numpy as np

from fighter import actions as A
from fighter import constants as C
from fighter.uhc_experts import (
    AIM_COS,
    AIM_SIN,
    BODY_DISTANCE,
    BODY_SCALE,
    CROSSHAIR_IN_REACH,
    EDGE_BAND,
    EDGE_STANDOFF,
    MELEE_HEADS,
    OWN_CHARGE,
    OWN_READY,
    PITCH_ERROR,
    PITCH_SCALE,
    STEP_IN_CHARGE,
    THEIR_HURT,
    THEIR_SWING_READY,
    UhcExpertSet,
    scripted_melee,
)
from fighter.uhc_obs import UHC_INTERFACE


def blank(rows: int = 1):
    """One row of inputs and a mask with everything legal, the state every test starts from."""
    obs = np.zeros((rows, int(UHC_INTERFACE.nvec.sum() * 0 + 247)), dtype=np.float32)
    obs[:, AIM_COS] = 1.0
    obs[:, BODY_DISTANCE] = 2.0 / BODY_SCALE
    mask = np.ones((rows, int(sum(UHC_INTERFACE.nvec))), dtype=bool)
    return obs, mask


def head(action, which):
    return int(action[0, which])


def aim(obs, error_degrees):
    """Write a yaw error into the sine and cosine pair the observation carries it in."""
    obs[:, AIM_SIN] = np.sin(np.radians(error_degrees))
    obs[:, AIM_COS] = np.cos(np.radians(error_degrees))


def test_it_turns_the_way_the_simulator_turns():
    """Against `A.turn_indices`, which is the only place the turn convention lives.

    This is the test that would have caught the first version of the controller. It searched the
    client facing delta table for the turn it wanted, and the simulator turns the other way, so it
    pointed the crosshair away from the body on every decision. Written against a number worked out
    by hand, the test agreed with the bug, because it shared the bug's assumption. Written against
    the function the drill's own reference controller uses, it cannot.
    """
    for error in (-80.0, -30.0, -5.0, -0.6, 0.6, 5.0, 30.0, 80.0):
        obs, mask = blank()
        aim(obs, error)
        wanted_yaw, wanted_pitch = A.turn_indices(np.array([-error]), np.array([0.0]))
        action = scripted_melee(obs, mask)
        assert head(action, A.YAW) == int(wanted_yaw[0]), (
            f"an error of {error} should pick step {A.YAW_DELTAS[int(wanted_yaw[0])]}, "
            f"it picked {A.YAW_DELTAS[head(action, A.YAW)]}"
        )
        assert head(action, A.PITCH) == int(wanted_pitch[0])


def test_the_turn_closes_the_error_in_the_simulator():
    """Independently of any table, the turn it picks has to reduce the error, not grow it."""
    for error in (-45.0, -12.0, -2.0, 2.0, 12.0, 45.0):
        obs, mask = blank()
        aim(obs, error)
        step = float(A.SIM_YAW_STEP[head(scripted_melee(obs, mask), A.YAW)])
        # The held angle moves by `step` in simulator angles, and the error is held minus wanted.
        assert abs(error + step) < abs(error), f"an error of {error} was answered by {step}"


def test_it_reads_the_aim_past_the_point_the_plain_input_saturates():
    """The sine and cosine pair is exact. The plain yaw error input clips at 10 degrees.

    This is the reason the controller does not read input 29. An error of 80 degrees and an error of
    12 degrees both arrive there as the same number, and a controller built on it would make the same
    small turn for both.
    """
    picks = []
    for error in (12.0, 80.0):
        obs, mask = blank()
        aim(obs, error)
        picks.append(float(A.SIM_YAW_STEP[head(scripted_melee(obs, mask), A.YAW)]))
    assert picks[0] != picks[1], "it answered a 12 degree error and an 80 degree one the same way"
    assert abs(picks[1]) > abs(picks[0])


def test_it_answers_a_pitch_error_the_way_the_simulator_turns():
    """The measured error is pitch, and 69 per cent of reachable moments have the body below."""
    for error in (-40.0, -12.0, 12.0, 40.0):
        obs, mask = blank()
        obs[:, PITCH_ERROR] = error / PITCH_SCALE
        _wy, wanted = A.turn_indices(np.array([0.0]), np.array([-error]))
        assert head(scripted_melee(obs, mask), A.PITCH) == int(wanted[0])
        step = float(A.SIM_PITCH_STEP[head(scripted_melee(obs, mask), A.PITCH)])
        assert abs(error + step) < abs(error), f"a pitch error of {error} was answered by {step}"


def test_it_swings_only_when_the_swing_would_land():
    obs, mask = blank()
    for in_reach, ready, wanted in ((0.0, 0.0, 0), (1.0, 0.0, 0), (0.0, 1.0, 0), (1.0, 1.0, A.ATTACK_CLICK)):
        obs[:, CROSSHAIR_IN_REACH] = in_reach
        obs[:, OWN_READY] = ready
        got = head(scripted_melee(obs, mask), A.ATTACK)
        assert got == wanted, f"in reach {in_reach} ready {ready} gave attack {got}"


def test_it_never_picks_a_step_the_mask_forbids():
    """A slot acts by narrowing the mask, so a forbidden pick is silently dropped and the slot does nothing."""
    obs, mask = blank()
    error = 45.0
    aim(obs, error)
    start = int(A.HEAD_OFFSETS[A.YAW])
    width = int(A.NVEC[A.YAW])
    # Only the gentle turns are legal, which is what a fine turn rule does near the body.
    allowed = np.abs(A.YAW_DELTAS) <= 4.0
    mask[:, start : start + width] = allowed
    action = scripted_melee(obs, mask)
    pick = head(action, A.YAW)
    assert allowed[pick], "it chose a turn the mask forbids"
    legal_steps = A.SIM_YAW_STEP[allowed]
    best = legal_steps[np.argmin(np.abs(-error - legal_steps))]
    assert float(A.SIM_YAW_STEP[pick]) == best, "it should take the closest legal turn toward the body"


def test_it_falls_back_to_neutral_when_a_head_has_nothing_legal():
    obs, mask = blank()
    start = int(A.HEAD_OFFSETS[A.PITCH])
    width = int(A.NVEC[A.PITCH])
    mask[:, start : start + width] = False
    action = scripted_melee(obs, mask)
    assert head(action, A.PITCH) == A.NEUTRAL_PITCH


def test_it_closes_the_ground_and_stops_closing_in_reach():
    far, mask = blank()
    far[:, BODY_DISTANCE] = 4.0 / BODY_SCALE
    close, _ = blank()
    close[:, BODY_DISTANCE] = 1.0 / BODY_SCALE
    assert head(scripted_melee(far, mask), A.FORWARD) == A.KEY_FORWARD
    assert head(scripted_melee(far, mask), A.SPRINT) == 1
    assert head(scripted_melee(close, mask), A.FORWARD) == A.NEUTRAL_FORWARD
    assert head(scripted_melee(close, mask), A.SPRINT) == 0


def test_it_takes_the_axe_when_the_kit_has_one_and_keeps_otherwise():
    obs, mask = blank()
    axe = int(A.WEAPON_ACTION[C.AXE])
    assert head(scripted_melee(obs, mask), A.WEAPON) == axe
    start = int(A.HEAD_OFFSETS[A.WEAPON])
    mask[:, start + axe] = False
    assert head(scripted_melee(obs, mask), A.WEAPON) == A.WEAPON_KEEP


def test_it_answers_a_whole_batch_at_once():
    """Every arena is answered in 1 call, so a per row mistake would show as a shape error here."""
    obs, mask = blank(rows=7)
    errors = np.linspace(-60.0, 60.0, 7)
    aim(obs, errors)
    action = scripted_melee(obs, mask)
    assert action.shape == (7, len(UHC_INTERFACE.nvec))
    turns = A.SIM_YAW_STEP[action[:, A.YAW]]
    # In simulator angles the turn has to run the other way from the error, monotonically.
    assert np.all(np.diff(turns) <= 0.0), f"the turns do not follow the errors: {turns}"
    assert np.all(np.abs(errors + turns) <= np.abs(errors) + 1e-9)


def test_the_slot_can_be_filled_with_it_by_name():
    """So a run can be given a correct melee aim from the command line, with no drill behind it."""
    experts = UhcExpertSet()
    experts.load_from({"melee": "scripted"})
    assert experts.filled()["melee"]
    assert experts.loaded["melee"] is scripted_melee


def test_it_only_ever_fills_the_heads_its_slot_owns():
    """The jump is the top network's. 78 per cent of the hits this fighter lands come from the air."""
    from fighter.uhc_experts import MELEE

    obs, mask = blank()
    obs[:, CROSSHAIR_IN_REACH] = 1.0
    obs[:, OWN_READY] = 1.0
    action = scripted_melee(obs, mask)
    for which in range(len(UHC_INTERFACE.nvec)):
        if which in MELEE.heads:
            continue
        assert int(action[0, which]) == 0, f"it filled head {which}, which the melee slot does not own"


def test_the_crit_variant_jumps_while_the_swing_is_part_charged():
    """A hit landed while falling pays 1.5 times, and a jump takes about 8 ticks to start falling.

    So the jump has to start before the swing is ready, not when it is. The scripted fighters this one
    loses to plan a crit on 60 to 75 per cent of their swings, and the simulator's rule is
    `crit = lands & charged & falling & ~sim.sprinting`, which is also why the sprint is off in reach.
    """
    from fighter.uhc_experts import CRIT_JUMP_CHARGE, ON_GROUND, OWN_CHARGE, scripted_melee_crit

    for charge, wanted in ((0.1, 0), (CRIT_JUMP_CHARGE + 0.05, 1), (0.99, 0)):
        obs, mask = blank()
        obs[:, ON_GROUND] = 1.0
        obs[:, OWN_CHARGE] = charge
        got = head(scripted_melee_crit(obs, mask), A.JUMP)
        assert got == wanted, f"at charge {charge} it chose jump {got}"


def test_the_crit_variant_does_not_jump_off_the_ground_or_out_of_range():
    from fighter.uhc_experts import CRIT_JUMP_CHARGE, CRIT_JUMP_RANGE, ON_GROUND, OWN_CHARGE, scripted_melee_crit

    obs, mask = blank()
    obs[:, OWN_CHARGE] = CRIT_JUMP_CHARGE + 0.05
    obs[:, ON_GROUND] = 0.0
    assert head(scripted_melee_crit(obs, mask), A.JUMP) == 0, "it cannot jump while already in the air"
    obs[:, ON_GROUND] = 1.0
    obs[:, BODY_DISTANCE] = (CRIT_JUMP_RANGE + 1.0) / BODY_SCALE
    assert head(scripted_melee_crit(obs, mask), A.JUMP) == 0, "a jump from out of range lands on nothing"


def test_the_plain_controller_leaves_the_jump_alone():
    """The 2 variants are kept side by side so a run already training on 1 is not changed underneath."""
    from fighter.uhc_experts import ON_GROUND, OWN_CHARGE

    obs, mask = blank()
    obs[:, ON_GROUND] = 1.0
    obs[:, OWN_CHARGE] = 0.6
    assert head(scripted_melee(obs, mask), A.JUMP) == 0


def test_every_named_controller_fills_the_slots_it_claims():
    """And only those. A name that fills a slot it was not written for would install the wrong controller."""
    from fighter.uhc_experts import NAMED_ACTORS

    for name, actors in NAMED_ACTORS.items():
        for slot in actors:
            experts = UhcExpertSet()
            experts.load_from({slot: name})
            assert experts.filled()[slot], f"{name} should fill {slot}"
        for slot in ("melee", "rod", "pearl"):
            if slot in actors:
                continue
            experts = UhcExpertSet()
            try:
                experts.load_from({slot: name})
            except ValueError:
                continue
            raise AssertionError(f"{name} filled {slot}, which it does not provide")


def test_an_actor_declares_the_heads_it_owns():
    """The jump has to be a variable, not a confound.

    Every head a controller does not fill comes back as 0, and a slot narrows each head it owns to the
    controller's choice with probability one. So a controller that fills fewer heads than its slot
    silently forces 0 on the rest. That is exactly how the plain melee controller became a no jump
    controller when the jump was added to the slot for the crit variant, and it moved 3 rungs.
    """
    from fighter import actions as A
    from fighter.uhc_experts import (
        MELEE,
        scripted_melee,
        scripted_melee_crit,
        scripted_melee_nojump,
    )

    assert A.JUMP not in MELEE.heads, "the slot's default must not take the jump"
    assert A.JUMP not in scripted_melee.heads
    assert A.JUMP in scripted_melee_crit.heads
    assert A.JUMP in scripted_melee_nojump.heads
    for owned in (scripted_melee.heads, scripted_melee_crit.heads):
        assert A.USE in owned, "the use key is what makes a press become a swing"


def test_a_slot_only_narrows_the_heads_its_actor_declares():
    """The behaviour the attribute buys, checked through the set rather than by reading it."""
    import numpy as np

    from fighter import actions as A
    from fighter.uhc_experts import UhcExpertSet, scripted_melee

    obs, mask = blank()
    experts = UhcExpertSet()
    experts.install({"melee": scripted_melee})
    narrowed = experts.constrain(obs.copy(), mask.copy())
    start = int(A.HEAD_OFFSETS[A.JUMP])
    width = int(A.NVEC[A.JUMP])
    assert narrowed[:, start : start + width].sum() == width, "the jump was narrowed and should not be"
    use = int(A.HEAD_OFFSETS[A.USE])
    assert narrowed[0, use : use + int(A.NVEC[A.USE])].sum() == 1, "the use key should be decided"


def edged(obs, mask):
    return scripted_melee(obs, mask, feet="edge")


def test_the_close_feet_walk_inside_reach_and_the_edge_feet_refuse_to():
    """The defect this rule exists to fix.

    The sprint key needs forward held, `key = (a[..., A.SPRINT] == 1) & (forward > 0.0)` at
    movement.py:407, and nothing sprints once the body is inside `C.ATTACK_REACH`. So where a controller
    chooses to stand decides whether it can ever land a sprint hit. `close` presses forward from reach
    down to 2.5 blocks and then simply stands where it ends up, with the sprint key only ever down beyond
    reach, so `sprint_hit = lands & sim.sprinting & charged` at combat.py:413 is never true for it. `edge`
    gives ground back to the standoff instead, so every approach it makes is a sprinting one.
    """
    obs, mask = blank()
    # Written against the constants, not against a distance typed in by hand, so re-calibrating the
    # standoff cannot quietly turn this test into a test of something else. It did exactly that once.
    obs[:, OWN_CHARGE] = 0.9
    # Closer than either rule wants to be: the old one stands still, the new one backs out.
    obs[:, BODY_DISTANCE] = (EDGE_STANDOFF - EDGE_BAND - 0.2) / BODY_SCALE
    assert head(scripted_melee(obs, mask), A.FORWARD) == A.NEUTRAL_FORWARD
    assert head(scripted_melee(obs, mask), A.SPRINT) == 0
    assert head(edged(obs, mask), A.FORWARD) == A.KEY_BACK
    assert head(edged(obs, mask), A.SPRINT) == 0
    # Inside reach but past the old rule's stopping point: it walks in with the sprint key up, which is
    # the decision where a hit lands and cannot be a sprint hit.
    obs[:, BODY_DISTANCE] = (C.ATTACK_REACH - 0.25) / BODY_SCALE
    assert head(scripted_melee(obs, mask), A.FORWARD) == A.KEY_FORWARD
    assert head(scripted_melee(obs, mask), A.SPRINT) == 0
    # And out past the standoff the edge rule runs in with the key down, so the hit is a sprint hit.
    obs[:, BODY_DISTANCE] = (EDGE_STANDOFF + EDGE_BAND + 0.2) / BODY_SCALE
    assert head(edged(obs, mask), A.FORWARD) == A.KEY_FORWARD
    assert head(edged(obs, mask), A.SPRINT) == 1


def test_the_whole_edge_band_sits_inside_reach():
    """Which is the condition that lets a sprint press and a landed hit fall on the same decision.

    The slot presses attack only when `CROSSHAIR_IN_REACH` is already true, so if the step in fires from
    outside `C.ATTACK_REACH` then the decision it sprints on is never the decision it swings on, and no hit
    it lands can be a sprint hit. That is not a theory, it is what the live bench recorded with the first
    standoff of 2.85: 0 sprint hits out of 197 charged hits. This pins the geometry so it cannot come back.
    """
    assert EDGE_STANDOFF + EDGE_BAND < C.ATTACK_REACH, (
        "the step in has to fire from inside reach, or the sprint and the swing never meet"
    )
    assert EDGE_STANDOFF - EDGE_BAND > 0.0


def test_the_edge_feet_wait_for_the_charge_before_stepping_in():
    """Which is also the sprint reset, without anything being remembered.

    A sprint hit clears the server flag at combat.py:526 and only a fresh press raises it again at
    movement.py:414, so the key has to be released between swings. The step in is gated on the charge and
    a landed hit resets the charge, so the release happens on its own.
    """
    obs, mask = blank()
    obs[:, BODY_DISTANCE] = 3.4 / BODY_SCALE
    obs[:, OWN_CHARGE] = 0.1
    assert head(edged(obs, mask), A.SPRINT) == 0
    assert head(edged(obs, mask), A.FORWARD) == A.NEUTRAL_FORWARD
    obs[:, OWN_CHARGE] = STEP_IN_CHARGE
    assert head(edged(obs, mask), A.SPRINT) == 1
    assert head(edged(obs, mask), A.FORWARD) == A.KEY_FORWARD


def test_the_edge_feet_give_ground_when_they_are_inside_the_band():
    obs, mask = blank()
    obs[:, BODY_DISTANCE] = (EDGE_STANDOFF - EDGE_BAND - 0.2) / BODY_SCALE
    obs[:, OWN_CHARGE] = 1.0
    assert head(edged(obs, mask), A.FORWARD) == A.KEY_BACK
    assert head(edged(obs, mask), A.SPRINT) == 0


def test_the_edge_feet_hold_the_band_without_pressing_anything():
    obs, mask = blank()
    obs[:, BODY_DISTANCE] = EDGE_STANDOFF / BODY_SCALE
    obs[:, OWN_CHARGE] = 1.0
    assert head(edged(obs, mask), A.FORWARD) == A.NEUTRAL_FORWARD
    assert head(edged(obs, mask), A.SPRINT) == 0


def test_the_edge_feet_back_off_for_the_decision_after_a_hit_lands():
    """Read off their hurt timer, which is input 46, so the controller stays a function of one observation.

    A hit sets the timer to `C.HURT_TICKS` and a decision is `C.TICKS_PER_DECISION` ticks, so a timer near
    full means the hit was this decision or the one before. Without this the controller walks straight back
    into their reach after every knockback, which measured as the whole gain being thrown away.
    """
    obs, mask = blank()
    obs[:, BODY_DISTANCE] = 3.4 / BODY_SCALE
    obs[:, OWN_CHARGE] = 1.0
    assert head(edged(obs, mask), A.FORWARD) == A.KEY_FORWARD
    obs[:, THEIR_HURT] = 1.0
    assert head(edged(obs, mask), A.FORWARD) == A.KEY_BACK
    assert head(edged(obs, mask), A.SPRINT) == 0


def test_the_edge_feet_keep_the_shield_up_through_the_whole_rebuild():
    """The shield stays, and this test exists because I took it away and it cost 22 points.

    The reasoning for dropping it was that `obs.py:359` masks the sprint key off while an item is in use,
    `mask[:, off[A.SPRINT] + 1] = ~using`, so holding the shield through the cooldown blocks the run in.
    True as far as it goes, and beside the point: the step in fires above `EDGE_STANDOFF + EDGE_BAND`,
    which is outside `C.ATTACK_REACH`, so the sprint is never live on the decision a hit lands and the key
    was being bought for nothing. The live bench recorded 0 sprint hits out of 197 charged ones with these
    feet in the slot.

    The shield was not free. Through the real slot with a trained network on top, dropping it measured 71
    points worse against the shield holder, 83.2 down to 12.2, 23 worse against the strafer and 17 against
    `pvp_basic`, a mean of 22.5 worse over 5 opponents. So both feet rules now hold the shield for the whole
    rebuild, and the arm that drops it is kept only to keep that comparison runnable.
    """
    obs, mask = blank()
    obs[:, BODY_DISTANCE] = 2.6 / BODY_SCALE
    obs[:, OWN_READY] = 0.0
    for charge in (0.1, 0.9):
        obs[:, OWN_CHARGE] = charge
        assert head(edged(obs, mask), A.USE) == 1
        assert head(scripted_melee(obs, mask), A.USE) == 1
        assert head(scripted_melee(obs, mask, feet="edge", keep_shield=False), A.USE) == (
            1 if charge < STEP_IN_CHARGE else 0
        )


def test_the_edge_feet_never_pick_a_step_the_mask_forbids():
    obs, mask = blank()
    obs[:, BODY_DISTANCE] = (EDGE_STANDOFF - EDGE_BAND - 0.2) / BODY_SCALE
    obs[:, OWN_CHARGE] = 1.0
    start = int(A.HEAD_OFFSETS[A.SPRINT])
    mask[:, start + 1] = False
    out = edged(obs, mask)
    assert mask[0, int(A.HEAD_OFFSETS[A.FORWARD]) + head(out, A.FORWARD)]


def test_an_unknown_feet_rule_is_refused():
    obs, mask = blank()
    try:
        scripted_melee(obs, mask, feet="tiptoe")
    except ValueError as err:
        assert "tiptoe" in str(err)
    else:
        raise AssertionError("an unknown feet rule has to be refused, not quietly ignored")


def test_the_edge_actor_is_reachable_by_name_and_owns_the_same_heads():
    from fighter.uhc_experts import NAMED_ACTORS, scripted_melee_edge

    assert NAMED_ACTORS["scripted-edge"]["melee"] is scripted_melee_edge
    assert scripted_melee_edge.heads == MELEE_HEADS


def test_the_sprint_guard_spends_the_shield_on_the_hit_that_hurts():
    """Written against the floor measurement, not a theory about shields.

    The opponent the fighter does worst against, `pvp_basic` at 42.6 per cent of decided rounds against
    100.0 for the mineflayer fighter on the same weights, does not beat it with its shield: that faces us
    on 13.4 per cent of decisions against the other's 26.5 and blocks 0.9 per cent of our swings. It lands
    6.52 sprint hits a round against 3.00 at 97.7 per cent accuracy, and a blocked hit carries neither
    damage nor knockback. So this rule holds the shield for exactly the precondition of a sprint hit,
    `sprint_hit = lands & sim.sprinting & charged` at combat.py:413, and not for our own cooldown.
    """
    from fighter.uhc_experts import THEIR_SPRINTING

    obs, mask = blank()
    obs[:, BODY_DISTANCE] = 2.0 / BODY_SCALE
    obs[:, OWN_READY] = 0.0
    guard = lambda o: scripted_melee(o, mask, shield="sprint")
    # Neither sprinting nor charged: the hand stays free, where the cooldown rule would raise it.
    assert head(guard(obs), A.USE) == 0
    assert head(scripted_melee(obs, mask), A.USE) == 1
    # Sprinting but not charged yet, so no sprint hit can land and the shield stays down.
    obs[:, THEIR_SPRINTING] = 1.0
    assert head(guard(obs), A.USE) == 0
    # Sprinting and charged, which is the hit worth blocking.
    obs[:, THEIR_SWING_READY] = 1.0
    assert head(guard(obs), A.USE) == 1
    # Charged but no longer sprinting, which is a hit with no knockback behind it.
    obs[:, THEIR_SPRINTING] = 0.0
    assert head(guard(obs), A.USE) == 0
    # And out of reach nothing can land at all.
    obs[:, THEIR_SPRINTING] = 1.0
    obs[:, BODY_DISTANCE] = (C.ATTACK_REACH + 1.0) / BODY_SCALE
    assert head(guard(obs), A.USE) == 0


def test_an_unknown_shield_rule_is_still_refused():
    obs, mask = blank()
    try:
        scripted_melee(obs, mask, shield="parry")
    except ValueError as err:
        assert "parry" in str(err)
    else:
        raise AssertionError("an unknown shield rule has to be refused, not quietly ignored")


def test_it_never_throws_a_sword_into_a_facing_shield():
    """His point, and a real gap. It used to swing whenever the ray was on the body.

    The simulator blocks only a hit arriving in front, `blocked = lands & (sim.shield_active & front)`, and
    only an axe breaks a shield, `breaks = blocked & (sim.weapon == C.AXE)`. So an axe swing into a raised
    shield is worth making, since the break opens a 100 tick window, and a sword swing there is blocked,
    deals nothing and spends the cooldown. Holding the sword against SynthSarcasm, who uses his shield, that
    measured as 3.32 damage dealt a round against 19.28 holding the axe.
    """
    from fighter.uhc_experts import THEIR_FACING, THEIR_SHIELD_FULL

    obs, mask = blank()
    obs[:, CROSSHAIR_IN_REACH] = 1.0
    obs[:, OWN_READY] = 1.0
    # No shield up, so it swings whatever it holds.
    assert head(scripted_melee(obs, mask), A.ATTACK) == A.ATTACK_CLICK

    # Their shield up and facing. With an axe in the kit it still swings, because that is the break.
    obs[:, THEIR_SHIELD_FULL] = 1.0
    obs[:, THEIR_FACING] = 0.8
    assert head(scripted_melee(obs, mask), A.ATTACK) == A.ATTACK_CLICK

    # With no axe in the kit it is holding a sword, and then the swing is held back.
    no_axe = mask.copy()
    no_axe[:, int(A.HEAD_OFFSETS[A.WEAPON]) + int(A.WEAPON_ACTION[C.AXE])] = False
    assert head(scripted_melee(obs, no_axe), A.ATTACK) == 0

    # A shield that is up but pointed away blocks nothing, so the sword swings.
    obs[:, THEIR_FACING] = -0.8
    assert head(scripted_melee(obs, no_axe), A.ATTACK) == A.ATTACK_CLICK
