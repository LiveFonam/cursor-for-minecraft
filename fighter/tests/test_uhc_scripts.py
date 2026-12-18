"""Tests of the scripted survival layer.

Each test pins one trigger, because a script that fires in the wrong situation is worse than no
script at all: it spends the item head and the use key on nothing.
"""

import numpy as np

from fighter import actions as A
from fighter import constants as C
from fighter import items as I
from fighter import uhc_scripts as S

# Cover is live again now that its placement is fixed, so `RETIRED` is empty and this ordering is the
# same as `S.SCRIPTS`. It is kept as it is because the ordering is the thing that matters and saying so
# once here is cheaper than finding out again: first match wins, and cover has to sit ahead of eat or eat
# claims the arena and quietly turns every cover test into an eat test.
ALL = tuple(
    [script for script in S.SCRIPTS if script.name != "eat"]
    + list(S.RETIRED)
    + [script for script in S.SCRIPTS if script.name == "eat"]
)
from fighter.uhc import UhcKitRules, UhcVecEnv, uhc_sim_config
from fighter.uhc_drills import flat_base
from fighter.uhc_obs import UHC_INTERFACE


def build(n: int = 4, seed: int = 7) -> UhcVecEnv:
    env = UhcVecEnv(
        n,
        base=flat_base(),
        rules=UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0),
        sim_config=uhc_sim_config(),
        seed=seed,
    )
    # A full kit, so a trigger is never refused for an empty inventory.
    env.sim.items.count[:, :, I.GOLDEN_APPLE] = 4
    env.sim.items.count[:, :, I.WATER_BUCKET] = 2
    env.sim.items.count[:, :, I.BLOCK] = 32
    return env


def apart(env, gap: float) -> None:
    sim = env.sim
    ground = float(sim.pos[0, 0, 1])
    sim.pos[:, 0] = np.array([30.0, ground, 30.0])
    sim.pos[:, 1] = np.array([30.0 + gap, ground, 30.0])


def test_nothing_fires_at_full_health():
    env = build()
    try:
        apart(env, 12.0)
        assert S.report(env.sim, 0) == {name: 0 for name in S.report(env.sim, 0)}
    finally:
        env.close()


def test_low_and_far_with_a_shooter_builds_cover_first():
    env = build()
    try:
        apart(env, 12.0)
        env.sim.hp[:, 0] = 6.0
        env.sim.weapon[:, 1] = C.BOW
        owned = S.which(env.sim, 0, ALL)
        assert owned["cover"].all(), "it should wall up before biting"
        assert not owned["eat"].any(), "and not bite in the same decision"
    finally:
        env.close()


def test_with_cover_standing_it_eats_instead_of_building_more():
    env = build()
    try:
        apart(env, 12.0)
        env.sim.hp[:, 0] = 6.0
        env.sim.weapon[:, 1] = C.BOW
        sim = env.sim
        foot = int(np.floor(sim.pos[0, 0, 1]))
        for arena in range(sim.n):
            for up in range(S.COVER_BLOCKS):
                sim.world.set(31, foot + up, 30, 1, arena=arena)
        owned = S.which(sim, 0, ALL)
        assert not owned["cover"].any(), "cover already stands"
        assert owned["eat"].all()
    finally:
        env.close()


def test_it_does_not_eat_inside_melee_range():
    """Eating takes 32 ticks with no shield, so eating in reach hands over free hits."""
    env = build()
    try:
        apart(env, 2.0)
        env.sim.hp[:, 0] = 6.0
        owned = S.which(env.sim, 0)
        assert not owned["eat"].any()
    finally:
        env.close()


def test_far_enough_it_eats_without_cover():
    env = build()
    try:
        apart(env, 20.0)
        env.sim.hp[:, 0] = 6.0
        env.sim.weapon[:, 1] = C.AXE
        owned = S.which(env.sim, 0)
        assert owned["eat"].all()
    finally:
        env.close()


def test_lava_beats_being_low():
    """Priority order. Climbing out of lava is more urgent than a bite."""
    env = build()
    try:
        apart(env, 20.0)
        env.sim.hp[:, 0] = 4.0
        env.sim.combat.in_lava[:, 0] = True
        owned = S.which(env.sim, 0)
        assert owned["leave_lava"].all()
        assert not owned["eat"].any()
    finally:
        env.close()


def test_a_fall_worth_a_bucket_claims_the_head():
    env = build()
    try:
        apart(env, 20.0)
        env.sim.on_ground[:, 0] = False
        env.sim.vel[:, 0, 1] = -0.5
        env.sim.combat.fall_distance[:, 0] = S.CLUTCH_FALL + 2.0
        assert S.which(env.sim, 0)["clutch"].all()
        # Rising rather than falling is not a clutch, it is a jump.
        env.sim.vel[:, 0, 1] = 0.4
        assert not S.which(env.sim, 0)["clutch"].any()
    finally:
        env.close()


def test_fire_is_doused():
    env = build()
    try:
        apart(env, 20.0)
        env.sim.combat.fire[:, 0] = 40
        assert S.which(env.sim, 0)["douse"].all()
    finally:
        env.close()


def test_a_script_without_the_item_does_not_fire():
    env = build()
    try:
        apart(env, 20.0)
        env.sim.hp[:, 0] = 4.0
        env.sim.items.count[:, 0, I.GOLDEN_APPLE] = 0
        owned = S.which(env.sim, 0)
        assert not owned["eat"].any()
    finally:
        env.close()


def test_only_one_script_owns_an_arena():
    env = build()
    try:
        apart(env, 20.0)
        env.sim.hp[:, 0] = 4.0
        env.sim.combat.in_lava[:, 0] = True
        env.sim.combat.fire[:, 0] = 40
        owned = S.which(env.sim, 0)
        stacked = sum(flags.astype(int) for flags in owned.values())
        assert (stacked <= 1).all()
    finally:
        env.close()


def test_the_interface_narrows_the_item_head_to_the_scripted_choice():
    """Which item it reaches for is the whole point of the layer.

    With cover live again the two bow states now differ, which is the behaviour the move exists for. A
    bow pointed at a low fighter makes the open ground worthless, so it reaches for a block and builds
    before it spends 32 ticks on a bite. With an axe in their hand the ground is fine and it eats.
    """
    item_start = int(np.sum(UHC_INTERFACE.nvec[:-1]))
    width = int(UHC_INTERFACE.nvec[-1])
    use = A.HEAD_OFFSETS[A.USE]
    for bow in (True, False):
        env = build()
        try:
            apart(env, 20.0)
            env.sim.hp[:, 0] = 4.0
            env.sim.weapon[:, 1] = C.BOW if bow else C.AXE
            plain = UHC_INTERFACE.masks(env.sim, 0)
            scripted = S.UhcScriptedInterface().masks(env.sim, 0)
            assert plain[:, item_start : item_start + width].sum(axis=1).min() > 1, "the kit is full"
            legal = scripted[:, item_start : item_start + width]
            assert (legal.sum(axis=1) == 1).all(), "the script leaves exactly 1 item choice"
            wanted = I.BLOCK if bow else I.GOLDEN_APPLE
            assert legal[:, wanted].all(), (
                "with bow %s it should reach for %s" % (bow, "a block" if bow else "the apple")
            )
            # A bite needs no aim, so the key goes down at once and stays down. A block does need aim
            # and a jump, so on the ground the key is deliberately up and the press comes while airborne.
            if bow:
                assert scripted[:, use].all() and not scripted[:, use + 1].any(), (
                    "standing on the ground the block press has to be held back"
                )
            else:
                assert scripted[:, use + 1].all() and not scripted[:, use].any()
        finally:
            env.close()


def test_the_interface_leaves_every_other_head_alone():
    env = build()
    try:
        apart(env, 20.0)
        env.sim.hp[:, 0] = 4.0
        plain = UHC_INTERFACE.masks(env.sim, 0)
        scripted = S.UhcScriptedInterface().masks(env.sim, 0)
        item_start = int(np.sum(UHC_INTERFACE.nvec[:-1]))
        use = A.HEAD_OFFSETS[A.USE]
        width = int(A.NVEC[A.USE])
        untouched = np.ones(plain.shape[1], dtype=bool)
        untouched[item_start:] = False
        untouched[use : use + width] = False
        assert np.array_equal(plain[:, untouched], scripted[:, untouched])
    finally:
        env.close()


def test_nothing_is_narrowed_when_no_script_holds_the_arena():
    env = build()
    try:
        apart(env, 20.0)
        plain = UHC_INTERFACE.masks(env.sim, 0)
        scripted = S.UhcScriptedInterface().masks(env.sim, 0)
        assert np.array_equal(plain, scripted)
    finally:
        env.close()


def test_cover_is_live_and_places_blocks_where_it_used_to_place_none():
    """It was retired for pressing into the cell it was standing in, and that is fixed and measured.

    The plan now jumps and presses while airborne, the shape the block pillar drill's own reference expert
    has always used. Driven through that drill, which only counts a round when the body ends up standing 2
    blocks higher, the retired plan passes 0.0 per cent of 128 rounds and this one passes 100.0.

    Blocks matter more than one script. They are the only thing the UHC fighter carries that the opponents
    it is measured against cannot use at all, and until this was fixed it had never placed one in a fight.
    """
    assert "cover" in [script.name for script in S.SCRIPTS]
    assert S.RETIRED == ()
    # Cover has to come before eat, because `which` is first match wins and `_eat_now` fires whenever it
    # is low and either sheltered or far, which covers every case cover wants.
    names = [script.name for script in S.SCRIPTS]
    assert names.index("cover") < names.index("eat")


def test_the_block_plan_presses_only_while_airborne():
    """Which is the whole fix, so it is pinned rather than left to the drill to notice."""
    env = build()
    try:
        apart(env, 20.0)
        sim = env.sim
        # The plan only acts once the view has settled on straight down, so the pitch is set here the
        # way a decision or two of looking down would leave it.
        sim.pitch[:, 0] = S.POUR_PITCH
        sim.on_ground[:, 0] = True
        _item, heads = S._block_plan(sim, 0)
        assert int(heads[A.JUMP][0]) == 1, "it has to jump off the ground first"
        assert int(heads[A.USE][0]) == 0, "a block cannot go in the cell the body is standing in"
        sim.on_ground[:, 0] = False
        sim.vel[:, 0, 1] = 0.0
        _item, heads = S._block_plan(sim, 0)
        assert int(heads[A.USE][0]) == 1, "airborne and no longer rising is when the block goes in"
        sim.vel[:, 0, 1] = 1.0
        _item, heads = S._block_plan(sim, 0)
        assert int(heads[A.USE][0]) == 0, "still climbing fast, so the cell underfoot is not the target yet"
    finally:
        env.close()


def test_every_live_script_presses_an_item_that_actually_does_something():
    """The cover failure was a press that cost reward and changed nothing. Pin the rest."""
    env = build()
    try:
        apart(env, 20.0)
        sim = env.sim
        # Every live script now presses an item that does something where it points it. The buckets and
        # the apple always did. The block does since the press moved to the airborne part of a jump,
        # measured at 100.0 per cent of the block pillar drill against 0.0 for the version it replaced.
        # The movement, weapon and shield scripts (sword_open among them) press no item at all and only
        # hold heads, so they are pinned to pressing nothing and to holding something.
        # Some opt in scripts press another item that acts where it points: refill, lava_back and
        # water_back scoop our own fluid back with the empty bucket (looking down at it), eat_web and
        # web_on place a cobweb at their feet, lava_on pours lava at their feet. lava_wait leaves the
        # item head to the network (-1) and only holds movement heads.
        own_item = {"refill": I.EMPTY_BUCKET, "lava_back": I.EMPTY_BUCKET, "water_back": I.EMPTY_BUCKET,
                    "eat_web": I.COBWEB, "web_on": I.COBWEB, "lava_on": I.LAVA_BUCKET}
        item_free = []
        for script in S.SCRIPTS:
            item, heads = script.plan(sim, 0)
            if int(item[0]) in (I.NO_ITEM, -1):
                assert heads, script.name
                item_free.append(script.name)
                continue
            allowed = (I.WATER_BUCKET, I.GOLDEN_APPLE, I.BLOCK, own_item.get(script.name, I.NO_ITEM))
            assert int(item[0]) in allowed, script.name
            assert script.name not in own_item or int(item[0]) == own_item[script.name], script.name
        assert "sword_open" in item_free
    finally:
        env.close()
