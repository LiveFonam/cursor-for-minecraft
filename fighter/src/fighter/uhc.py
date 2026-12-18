"""UHC rounds: random kits, the item action head, per step masks and the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

import numpy as np

from . import actions as A
from . import constants as C
from . import items as I
from .combat import RoundRules
from .env import ArenaVecEnv, RewardConfig
from .opponents import OpponentPool
from .sim import SimConfig
from .uhc_obs import NUM_ITEM_ACTIONS, UHC_INTERFACE
from .world import pool as world_pool
from .world.config import WorldConfig
from .world.kernel import Arenas, BaseWorld

UHC_WORLD = WorldConfig(fluids=True, fire=True, depth=False, trees=True)
UHC_MAX_TICKS = 2400
BLOCK_REACH = 4.5
RIGHT_CLICK_TICKS = 4
OPPONENT_EAT_HEALTH = 10.0
REPEATING = np.zeros(I.NUM_ITEMS, dtype=bool)
REPEATING[[I.BLOCK, I.COBWEB]] = True
ITEM_HEAD = len(A.NVEC)
GEAR = ("sword", "axe", "bow", "shield")


@dataclass(frozen=True)
class UhcKitRules:
    """How a round's kit is drawn for each player.

    drop_rate: chance that one item type is missing.
    full_rate: chance that a player keeps every item.
    empty_rate: chance that a player has no items at all.
    gear_drop: chance that the sword, axe, bow or shield is missing.
    armor_drop: chance that one armor piece is missing.
    forced: item codes that are always present.
    banned: item codes that are always missing.
    removed_gear: any of "sword", "axe", "bow" and "shield" that are always missing.
    """

    drop_rate: float = 0.35
    full_rate: float = 0.15
    empty_rate: float = 0.10
    gear_drop: float = 0.15
    armor_drop: float = 0.10
    counts: tuple[tuple[int, int, int], ...] = (
        (I.GOLDEN_APPLE, 1, 8),
        (I.WATER_BUCKET, 1, 4),
        (I.LAVA_BUCKET, 1, 2),
        (I.COBWEB, 1, 8),
        (I.PEARL, 1, 2),
        (I.ROD, 1, 1),
        (I.BLOCK, 8, 64),
    )
    forced: tuple[int, ...] = ()
    banned: tuple[int, ...] = ()
    removed_gear: tuple[str, ...] = ()
    # both off by default so every older run deals the same kits: a crossbow next to the bow, and a fixed
    # arrow count instead of the kit's own.
    crossbow: bool = False
    arrows: int | None = None


def _remove_weapon(combat, env: int, seat: int, slot: int) -> None:
    combat.weapon_damage[env, seat, slot] = I.FIST_DAMAGE
    combat.weapon_speed[env, seat, slot] = I.FIST_SPEED
    combat.weapon_sharpness[env, seat, slot] = 0.0
    combat.weapon_left[env, seat, slot] = 0
    combat._uniform_speed = False


def deal_kits(sim, idx: np.ndarray, rules: UhcKitRules, rng: np.random.Generator) -> None:
    """Draw a fresh kit for both players of the selected arenas."""
    items = sim.items
    combat = sim.combat
    for env in np.asarray(idx).tolist():
        for seat in (0, 1):
            items.count[env, seat] = 0
            items.rod_left[env, seat] = 0
            style = rng.random()
            keep_all = style < rules.full_rate
            keep_none = not keep_all and style < rules.full_rate + rules.empty_rate
            for code, low, high in rules.counts:
                if code in rules.banned:
                    continue
                dropped = keep_none or (not keep_all and rng.random() < rules.drop_rate)
                if dropped and code not in rules.forced:
                    continue
                items.count[env, seat, code] = int(rng.integers(low, high + 1))
                if code == I.ROD:
                    items.rod_left[env, seat] = I.ROD_DURABILITY
            lost = {name for name in GEAR if name in rules.removed_gear or rng.random() < rules.gear_drop}
            if "sword" in lost:
                _remove_weapon(combat, env, seat, C.SWORD)
            if "axe" in lost:
                _remove_weapon(combat, env, seat, C.AXE)
            if "bow" in lost:
                combat.has_bow[env, seat] = False
                sim.ammo[env, seat] = 0
            if "shield" in lost:
                combat.has_shield[env, seat] = False
            if rules.crossbow and getattr(sim, "uhc_hands", None) is not None:
                sim.uhc_hands.crossbow[env, seat] = True
                sim.loaded[env, seat] = False
            if rules.arrows is not None and combat.has_bow[env, seat]:
                sim.ammo[env, seat] = rules.arrows
            pieces = rng.random(4) < rules.armor_drop
            if pieces.any():
                combat.armor_left[env, seat, pieces] = 0
                combat._refresh_armor(env, seat)


class UhcHands:
    """What each player holds, with the legality rules recomputed every step."""

    def __init__(self, sim) -> None:
        n = sim.n
        self.sim = sim
        self.held = np.zeros((n, 2), dtype=np.int64)
        self.since = np.zeros((n, 2), dtype=np.int64)
        self.pressed = np.zeros((n, 2), dtype=bool)
        self.crossbow = np.zeros((n, 2), dtype=bool)
        self._last_input = np.zeros((n, 2), dtype=np.int16)
        self.illegal_items = np.zeros(2, dtype=np.int64)
        self.illegal_weapons = np.zeros(2, dtype=np.int64)

    def reset(self, idx: np.ndarray) -> None:
        self.held[idx] = I.NO_ITEM
        self.since[idx] = 0
        self.pressed[idx] = False
        self._last_input[idx] = I.NO_ITEM

    def use_held(self, seat: int) -> np.ndarray:
        """Return whether each player held the use key on an item in the last decision."""
        return self._last_input[:, seat] != I.NO_ITEM

    def legal_items(self, seat: int) -> np.ndarray:
        """Return which item choices each player can make now, shape (n, items)."""
        items = self.sim.items
        out = items.count[:, seat, : NUM_ITEM_ACTIONS] > 0
        out[:, I.NO_ITEM] = True
        out[:, I.PEARL] &= (items.pearl_cooldown[:, seat] == 0) & ~items.pearl_on[:, seat]
        out[:, I.ROD] &= items.rod_left[:, seat] > 0
        return out

    def legal_weapons(self, seat: int) -> np.ndarray:
        """Return which weapon slots are usable. The first slot doubles as the bare hand."""
        sim = self.sim
        combat = sim.combat
        out = np.ones((sim.n, C.NUM_WEAPONS), dtype=bool)
        out[:, C.AXE] = combat.weapon_left[:, seat, C.AXE] > 0
        out[:, C.BOW] = combat.has_bow[:, seat] & (sim.ammo[:, seat] > 0)
        out[:, C.CROSSBOW] = self.crossbow[:, seat] & ((sim.ammo[:, seat] > 0) | sim.loaded[:, seat])
        return out

    def apply(self, seat: int, actions: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Turn one seat's choices into simulator input and return its legal base actions."""
        sim = self.sim
        rows = np.arange(sim.n)
        base = np.array(actions, dtype=np.int64)
        codes = np.asarray(codes, dtype=np.int64).copy()

        bad_item = ~self.legal_items(seat)[rows, codes]
        if bad_item.any():
            self.illegal_items[seat] += int(bad_item.sum())
            codes[bad_item] = I.NO_ITEM
        chosen = A.WEAPON_CHOICES[base[:, A.WEAPON]]
        bad_weapon = (chosen >= 0) & ~self.legal_weapons(seat)[rows, np.maximum(chosen, 0)]
        if bad_weapon.any():
            self.illegal_weapons[seat] += int(bad_weapon.sum())
            base[bad_weapon, A.WEAPON] = A.WEAPON_ACTION[C.SWORD]

        holding = codes != I.NO_ITEM
        swapped = codes != self.held[:, seat]
        if swapped.any():
            sim.attack_ticks[swapped, seat] = 0.0
        if holding.any():
            sim.draw_ticks[holding, seat] = 0
            sim.load_ticks[holding, seat] = 0
            base[holding, A.WEAPON] = A.WEAPON_KEEP
        use = base[:, A.USE] == 1
        wanted = np.where(use & holding, codes, I.NO_ITEM).astype(np.int16)
        base[holding, A.USE] = 0
        base[holding, A.ATTACK] = 0

        items = sim.items
        items.input[:, seat] = wanted
        same = (wanted != I.NO_ITEM) & (wanted == self._last_input[:, seat])
        ticks = C.TICKS_PER_SECOND // sim.cfg.decisions_per_second
        self.since[:, seat] = np.where(same, self.since[:, seat] + ticks, 0)
        again = same & REPEATING[wanted] & (self.since[:, seat] >= RIGHT_CLICK_TICKS)
        if again.any():
            items.repeat_press(again, seat)
            self.since[again, seat] = 0
        self.pressed[:, seat] = (wanted != I.NO_ITEM) & (~same | again)
        self._last_input[:, seat] = wanted

        lost_hook = items.hook_on[:, seat] & (codes != I.ROD)
        if lost_hook.any():
            items.hook_on[lost_hook, seat] = False

        dig = np.zeros(sim.n, dtype=bool)
        attack = (base[:, A.ATTACK] >= A.ATTACK_CLICK) & ~holding & (sim.weapon[:, seat] <= C.AXE)
        if attack.any() and sim.world is not None:
            eye = sim.eyes()[:, seat : seat + 1].copy()
            look = sim.look()[:, seat : seat + 1].copy()
            hit, _cell, _face, _dist = sim.world.ray_block_many(eye, look, BLOCK_REACH)
            dig = attack & hit[:, 0] & ~sim.aim_hits()[:, seat]
            base[dig, A.ATTACK] = 0
        items.dig_input[:, seat] = dig
        self.held[:, seat] = codes
        return base


def _interface(scripts: bool, experts=None, max_ticks: int = UHC_MAX_TICKS, history: int | None = None):
    """The plain UHC interface, or the layered one with expert slots and the scripts.

    `experts` is a `uhc_experts.UhcExpertSet`, or a mapping of slot name to a saved network path.
    Either layer alone is enough to want the layered interface, since both act by narrowing the
    masks and both are no-ops when empty. `history` (view_delay.py) adds that many past snapshots of
    the other player as inputs after the 247, 0 keeps the old layout, None reads UHC_VIEW_HISTORY (so a caller
    that predates it, such as the live bench's uhc_policy.py, serves the layout the variables ask for).
    """
    if history is None:
        from .view_delay import ViewDelay

        setting = ViewDelay.from_env()
        history = 0 if setting is None else int(setting.history)
    if not scripts and experts is None:
        if history:
            from .uhc_obs import UhcInterface

            return UhcInterface(history=history)
        return UHC_INTERFACE
    from .uhc_experts import UhcExpertSet, UhcLayeredInterface
    from .uhc_scripts import SCRIPTS

    if experts is None or isinstance(experts, dict):
        loaded = UhcExpertSet(max_ticks=max_ticks)
        if experts:
            loaded.load_from(experts)
        experts = loaded
    return UhcLayeredInterface(experts=experts, scripts=SCRIPTS if scripts else (), max_ticks=max_ticks,
                               history=history)


def uhc_nvec() -> np.ndarray:
    """Return the shared head sizes followed by the item head."""
    return UHC_INTERFACE.nvec


def uhc_sim_config(**changes) -> SimConfig:
    """Return the round setup with hunger on and natural regeneration off."""
    return replace(SimConfig.uhc(), natural_regen=False, **changes)


def load_uhc_world(seed: int = 0, size: int = 128, cache: str | None = None) -> BaseWorld:
    """Return a surface world with fluids and fire on and depth off."""
    return world_pool.load(seed, size, cache, UHC_WORLD)


# The tier test UHC kit (the real kit). Two independent sources agree on it: the
# HelixCraft Minecraft-PVP-Kits UHC shulker (github.com/HelixCraft/Minecraft-PVP-Kits) and the 12 UHC tutorials in
# axe-pvp-bot docs/uhc-techniques.md (4 water, 2 lava, about 8 apples plus 2 golden heads, bow and crossbow,
# blocks, webs). Fixed counts, every item every round: 8 golden apples plus the 2 golden heads as 2 more apples
# (the simulator has no head item), 4 water, 2 lava, 8 cobwebs, 128 blocks (the kit's 2 stacks of planks), a
# crossbow beside the bow, 10 arrows. No pearl and no rod, the tier kit has neither. Not modelled: the diamond
# pickaxe (blocks here dig by hand), Sharpness 3 and Protection 3/2/2/3 (the simulator kit is Sharpness 2,
# Protection 2), the crossbow's Piercing.
# UHC_TIER_APPLES sets the apple count (the live bench now deals 3), 10 when unset.
TIER_APPLES = int(os.environ.get("UHC_TIER_APPLES", "10"))
TIER_KIT_RULES = UhcKitRules(
    drop_rate=0.0, full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0,
    counts=((I.GOLDEN_APPLE, TIER_APPLES, TIER_APPLES), (I.WATER_BUCKET, 4, 4), (I.LAVA_BUCKET, 2, 2), (I.COBWEB, 8, 8), (I.BLOCK, 128, 128)),
    banned=(I.PEARL, I.ROD),
    crossbow=True,
    arrows=10,
)


def flat_world(size: int = 64) -> BaseWorld:
    """Return a flat world, grass at Y -1 over stone and air from Y 0 up, flagged `flat`.

    When the UHC fighter fights SynthSarcasm the ground is flat. The copy of its network
    (synth_bot.py) only knows a flat floor below Y 0, so this is the one world it plays in, and the UHC
    kit, items and heals all still work on it because it is an ordinary block world.
    """
    from .world import blocks as B

    raw = np.zeros((size, size, B.WORLD_HEIGHT), dtype=np.uint16)
    raw[:, :, 0 - 16 - B.Y_MIN : -1 - B.Y_MIN] = B.STONE
    raw[:, :, -1 - B.Y_MIN] = B.GRASS
    # The band must reach above the floor (fix). With (-16, 0) every cell from Y 0 up read as air and a
    # write there was dropped, so blocks, cobwebs and buckets placed nothing and the fighter could not pillar.
    world = BaseWorld.from_array(raw, band=(-16, 32))
    world.flat = True
    return world


@dataclass
class UhcRewardConfig:
    """Reward terms added to the shared fight reward. `uhc_checks.py` tests each one.

    The last 4 are the contact terms and they are off at zero, so the default reward is exactly
    what every run before them used. `UHC_CONTACT` below turns them on with the weights the
    measurements argued for.
    """

    environment_damage: float = 3.0
    heal: float = 1.0
    lava: float = 0.10
    burning: float = 0.05
    web: float = 0.02
    item_press: float = 0.002
    approach: float = 0.0
    on_target: float = 0.0
    wild_swing: float = 0.0
    first_hit: float = 0.0


# What the measurements said, and what each weight answers.
#
# The approach was priced wrong. The shared spacing potential divides by twice the arena half
# width, which is 31 blocks here, so closing the whole 26 block opening of a UHC round paid 0.376
# reward, 0.016 a block, where 1 health of damage pays 0.2 and a poured lava bucket pays about
# 1.6. Walking the entire length of the fight was worth less than 2 health. `approach` prices
# closing the opening at 1.6 instead, so reaching the enemy is worth about as much as the hazard
# that was beating it.
#
# Aiming was priced almost flat. The shared aim term is the cosine of the angle error, and at the
# measured median error of 33 degrees its cosine is 0.84, so correcting the whole error earned
# 0.016. `on_target` pays for the thing that actually decides a hit, which is whether the view ray
# meets the other hitbox inside reach. It is a potential, so acquiring the target pays once and
# losing it costs the same, and staring cannot farm it.
#
# A swing that cannot land was free. Of the swings measured, 64.9 percent were out of reach and
# another 32.0 percent were inside reach with the view pointed away, leaving 3.3 percent with the
# ray on the body. `wild_swing` charges for the other 96.7 percent, at a quarter of what the
# existing uncharged swing penalty charges.
#
# Nothing happened in the opening. The statistics rows show the first third of a round producing
# 0 hits and 0 damage while pressing 14 items. `first_hit` pays once for the round's first landed
# hit, which is the cheapest way to say that contact early is the point.
# `approach` is set to 0 and kept only so old runs can be reproduced. An adversarial farm hunt
# found 3 things wrong with it and no measured upside.
#
# It pays for the other player's work. Standing perfectly still while a chaser walks in banks
# +1.817 a round, against +0.014 for the same pose against an opponent that does not move. The
# gap is a joint quantity and the term never asked who closed it.
#
# It leaks over a round even though it telescopes perfectly within one. Toggling it per decision
# pays +0.000000, but the sum across a round is the terminal potential minus the spawn one, and
# nothing zeroed the terminal. That is +1.477 a round, and because a quiet round ends at 1200
# ticks while a round with hits runs to 2400, making contact halves the leak per decision. A term
# meant to buy contact was paying more for avoiding it.
#
# And the A/B found nothing. Three paired chunks, six arms, and the spread between seeds was wider
# than the gap between arms at every checkpoint.
#
# The melee skill it was meant to buy is now trained by the drill ladder instead, which is the
# right place for it: one seed passed the contact drill in a million decisions through the ladder
# where the shaped fight spent 18 million and never landed a hit.
UHC_CONTACT = UhcRewardConfig(
    approach=0.0,
    on_target=0.15,
    wild_swing=0.005,
    first_hit=0.5,
    item_press=0.01,
)


class UhcVecEnv(ArenaVecEnv):
    """A UHC fight in a world with fluids and fire, with a separate item head."""

    def __init__(
        self,
        n_envs: int,
        pool: OpponentPool | None = None,
        base: BaseWorld | None = None,
        rules: UhcKitRules | None = None,
        sim_config: SimConfig | None = None,
        reward: RewardConfig | None = None,
        uhc_reward: UhcRewardConfig | None = None,
        max_ticks: int = UHC_MAX_TICKS,
        round_rules: RoundRules | None = None,
        seed: int = 0,
        world_seed: int = 0,
        world_size: int = 128,
        world_cache: str | None = None,
        opponent_eats: bool = True,
        scripts: bool = False,
        experts=None,
        view_delay="env",
    ):
        config = sim_config or uhc_sim_config()
        if pool is None:
            pool = OpponentPool(n_envs, seed=seed + 1, max_ticks=max_ticks)
        # (view_delay.py): the other player seen late. "env" reads the UHC_VIEW_* variables, None is off.
        from .view_delay import ViewDelay

        self.view_delay = ViewDelay.from_env() if view_delay == "env" else view_delay
        history = 0 if self.view_delay is None else int(self.view_delay.history)
        super().__init__(
            n_envs, pool, config, reward, max_ticks=max_ticks, seed=seed,
            round_rules=round_rules if round_rules is not None else RoundRules(),
            interface=_interface(scripts, experts, max_ticks, history),
        )
        self.rules = rules or UhcKitRules()
        self.uhc_reward = uhc_reward or UhcRewardConfig()
        self.opponent_eats = opponent_eats
        self.kit_rng = np.random.default_rng(seed + 3)
        world = base if base is not None else load_uhc_world(world_seed, world_size, world_cache)
        self.sim.attach_world(
            Arenas(world, n_envs, seed=seed, client_model=self.sim.cfg.client_model, config=UHC_WORLD)
        )
        self.hands = UhcHands(self.sim)
        self.sim.uhc_hands = self.hands
        if self.view_delay is not None:
            from .view_delay import OpponentView

            self.opp_view = OpponentView(self.sim, self.view_delay, seed=seed)
            self.sim.opp_view = self.opp_view
        # diagnostic, off unless UHC_VIEW_OPP=min,max is set: the scripted opponent (seat 1) sees the learner
        # that many ticks late too, so both sides play at human speed. Not used in training.
        from .view_delay import ViewDelay as _ViewDelay

        # (act_delay.py): the learner's actions land late the way the live bench's --reaction does it.
        # Off unless UHC_ACT_DELAY=min,max (ticks) is set.
        from .act_delay import ActionDelay as _ActionDelay

        self.act_delay = _ActionDelay.from_env(n_envs, seed)
        opp_cfg = _ViewDelay.opponent_from_env()
        if opp_cfg is not None:
            from .view_delay import OpponentView

            self.opp_seat_view = OpponentView(self.sim, opp_cfg, seed=seed + 101, me=1)
        # (human.py): the human profile, off unless UHC_HUMAN=1 (learner) or UHC_HUMAN_OPP=1 (the
        # scripted opponent) is set. It replaces the learner's view above with its own (the same delay plus the field
        # of view, sight memory and sounds) and adds the body limits (turn cap, clicks, lock aim) to the step.
        from .human import HumanProfile as _HumanProfile

        human = _HumanProfile.from_env() if view_delay == "env" else None
        if human is not None:
            from .human import build as _build_human

            _build_human(self, human, seed, history)
        self._lost_seen = np.zeros(n_envs)
        self._hp_seen = np.zeros(n_envs)
        self._debt = np.zeros(n_envs)
        self._hazard = np.zeros(n_envs)
        self._contact_seen = {name: np.zeros(n_envs) for name in ("approach", "on_target")}
        # The potential the round opened on. A round's shaping sums to minus this and to nothing
        # else, which is the property that makes it unfarmable: it depends on where the round
        # started and on nothing the fighter chose.
        self._contact_spawn = np.zeros(n_envs)
        self._hit_yet = np.zeros(n_envs, dtype=bool)
        self._aim_before = np.zeros(n_envs, dtype=bool)
        everyone = np.ones(n_envs, dtype=bool)
        self.sim.reset(everyone)
        self._on_reset(everyone)
        self._phi = self._potential()

    def _hazard_potential(self) -> np.ndarray:
        cfg = self.uhc_reward
        combat = self.sim.combat
        return -(
            cfg.lava * combat.in_lava[:, 0]
            + cfg.burning * (combat.fire[:, 0] > 0)
            + cfg.web * combat.in_web[:, 0]
        )

    def _contact_parts(self) -> dict[str, np.ndarray]:
        """The approach and target potentials, named so a watcher can see each one separately.

        Both are potentials rather than rates. The reward is the change from one decision to the
        next, so closing ground pays once and giving it back costs the same, and neither can be
        farmed by holding a position.
        """
        cfg = self.uhc_reward
        sim = self.sim
        if cfg.approach == 0.0 and cfg.on_target == 0.0:
            zero = np.zeros(sim.n)
            return {"approach": zero, "on_target": zero.copy()}
        delta = sim.pos[:, 1] - sim.pos[:, 0]
        distance = np.hypot(delta[:, 0], delta[:, 2])
        # Scaled by the ground the round actually opens with rather than by the arena, which is
        # what diluted this term, and one sided so standing inside reach is not punished.
        span = max(sim.cfg.spawn_max - self.reward_cfg.best_range, 1.0)
        far = np.clip(distance - self.reward_cfg.best_range, 0.0, span) / span
        return {
            "approach": -cfg.approach * far,
            "on_target": cfg.on_target * sim.aim_hits()[:, 0].astype(float),
        }

    def _contact_now(self, ev: dict[str, np.ndarray], actions: np.ndarray) -> dict[str, np.ndarray]:
        """The 2 contact terms that are events rather than potentials."""
        cfg = self.uhc_reward
        sim = self.sim
        swinging = actions[:, A.ATTACK] > 0
        # The aim as it was when the swing was thrown, captured before the simulator stepped,
        # because by the time a reward is worked out both players have already moved.
        wild = swinging & ~self._aim_before
        landed = ev["hits"][:, 0] > 0
        first = landed & ~self._hit_yet
        self._hit_yet |= landed
        return {
            "wild_swing": -cfg.wild_swing * wild,
            "first_hit": cfg.first_hit * first,
        }

    def _sync_reward_state(self, idx: np.ndarray) -> None:
        self._lost_seen[idx] = self.sim.combat.environment_damage[idx, 0]
        self._hp_seen[idx] = self.sim.hp[idx, 0]
        self._debt[idx] = 0.0
        self._hazard[idx] = self._hazard_potential()[idx]
        parts = self._contact_parts()
        for name, value in parts.items():
            self._contact_seen[name][idx] = value[idx]
        self._contact_spawn[idx] = sum(value[idx] for value in parts.values())
        self._hit_yet[idx] = False

    def _on_reset(self, mask: np.ndarray) -> None:
        super()._on_reset(mask)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return
        deal_kits(self.sim, idx, self.rules, self.kit_rng)
        self.hands.reset(idx)
        self._sync_reward_state(idx)
        view = self.__dict__.get("opp_view")
        if view is not None:
            view.start(idx)
        seat_view = self.__dict__.get("opp_seat_view")
        if seat_view is not None:
            seat_view.start(idx)
        act_delay = self.__dict__.get("act_delay")
        if act_delay is not None:
            act_delay.start(idx)
            if act_delay.only is not None:
                act_delay.filter_arenas(idx, [self.pool.name_of(int(a)) for a in idx])
        limits = self.__dict__.get("human_limits")
        if limits is not None:
            limits.start(self.sim, idx)

    def step_async(self, actions: np.ndarray) -> None:
        self._obs_memo = None
        joined = np.asarray(actions, dtype=np.int64)
        act_delay = self.__dict__.get("act_delay")
        if act_delay is not None:
            joined = act_delay.apply(self.sim, joined)
        self._actions = self.hands.apply(0, joined[:, :ITEM_HEAD], joined[:, ITEM_HEAD])

    def _before_step(self) -> None:
        super()._before_step()
        hits = self.sim.aim_hits()
        self._aim_before = hits[:, 0].copy()
        # Seat 1's half goes to the opponents, which act on this same state next (`_opponent_actions`) and used to
        # work out the same rays again in `opponents.read_facts`. Dropped once they have it.
        self._aim_opponent = hits[:, 1].copy()

    def _pool_act(self, only: np.ndarray | None = None) -> np.ndarray:
        """`self.pool.act(sim, 1)`, handing it seat 1's aim from `_before_step` (and `only`) when the pool's act is
        `OpponentPool.act`, which takes them. A pool with its own act (uhc_selfplay.SelfPlayPool) is called plainly."""
        aim, self._aim_opponent = getattr(self, "_aim_opponent", None), None
        seat_view = self.__dict__.get("opp_seat_view")
        if seat_view is not None and seat_view.active():
            # diagnostic (UHC_VIEW_OPP, off by default): the scripted opponent sees the learner late too. Its
            # aim is worked out again inside the view, from where it sees the learner.
            with seat_view.seen():
                if type(self.pool).act is OpponentPool.act:
                    return self.pool.act(self.sim, 1, None, only)
                return self.pool.act(self.sim, 1)
        if type(self.pool).act is OpponentPool.act:
            return self.pool.act(self.sim, 1, aim, only)
        return self.pool.act(self.sim, 1)

    def _opponent_actions(self) -> np.ndarray:
        sim = self.sim
        base = self._pool_act().copy()
        codes = np.zeros(sim.n, dtype=np.int64)
        if self.opponent_eats:
            low = (sim.hp[:, 1] < OPPONENT_EAT_HEALTH) & (sim.items.count[:, 1, I.GOLDEN_APPLE] > 0)
            codes[low] = I.GOLDEN_APPLE
            base[low, A.USE] = 1
        return self.hands.apply(1, base, codes)

    def _outcome_reward(self, ko: np.ndarray, timeout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The parent's outcome, with the end of round potential paid back.

        Shaping by a potential only leaves the best policy alone if the potential is zero at the
        end. Ours was not, so a round's shaping summed to the terminal potential minus the spawn
        one, and the terminal half is something the fighter chooses: close the ground, stall, and
        bank it. A farm hunt measured +1.816 a round that way, and because a quiet round ends at
        1200 ticks while a round with hits runs to 2400, avoiding contact paid better per decision
        than making it.

        Paying the terminal potential back leaves minus the spawn potential, which depends only on
        where the round opened and on nothing the fighter did, so there is nothing left to farm.
        """
        bonus, outcome = super()._outcome_reward(ko, timeout)
        held = sum(self._contact_seen.values())
        settled = -np.where(ko | timeout, held, 0.0)
        # Named in the outcome terms so the farm watcher can see it. A payback the ledger cannot
        # explain is a payback nobody can audit, which is how the leak survived in the first place.
        self.outcome_terms["contact_settled"] = settled
        return bonus + settled, outcome

    def _reward(self, ev: dict[str, np.ndarray], actions: np.ndarray) -> np.ndarray:
        reward = super()._reward(ev, actions)
        cfg = self.uhc_reward
        sim = self.sim
        lost_total = sim.combat.environment_damage[:, 0]
        lost = lost_total - self._lost_seen
        self._lost_seen = lost_total.copy()
        taken = ev["damage_taken"][:, 0] + lost
        healed = np.maximum(sim.hp[:, 0] - self._hp_seen + taken, 0.0)
        self._hp_seen = sim.hp[:, 0].copy()
        self._debt += taken
        credit = np.minimum(healed, self._debt)
        self._debt -= credit
        hazard = self._hazard_potential()
        hazard_gain = hazard - self._hazard
        self._hazard = hazard
        parts = self._contact_parts()
        gains = {name: value - self._contact_seen[name] for name, value in parts.items()}
        self._contact_seen = parts
        now = self._contact_now(ev, actions)
        contact_gain = sum(gains.values())
        # Kept so `uhc_stats.UhcFightEnv` can label each one for the watcher without working any
        # of it out a second time, which would count the round's first hit twice.
        self.contact_terms = {**gains, **now}
        return (
            reward
            - cfg.environment_damage * lost / C.MAX_HEALTH
            + cfg.heal * credit / C.MAX_HEALTH
            + hazard_gain
            - cfg.item_press * self.hands.pressed[:, 0]
            + contact_gain
            + now["wild_swing"]
            + now["first_hit"]
        )

    def close(self) -> None:
        self.sim.close()
