"""The physics environment with the rewards on: the training layer's SimVecEnv.

It is combatsim.env.SimVecEnv (same World, same physics, same observations and info dicts) plus what turns a step into
a reward: reward() and the four trackers of reward.py, the fight phases of phases.py and, when a strategy letter is
set, its inputs, action masks and bonus from strategies.py. The reward of a step is, per arena and in this order,
reward() + SpacingTracker + RoundTracker + TechniqueTracker + ExtraTracker in float64, cast to float32, plus the
strategy bonus. The trackers also write their derived values into the info dicts (see TRAINING.md).

sim_env() returns this class, or its faster copy FastSimVecEnv (fast.py, same numbers bit for bit, fasttest.py) with
fast=True or MCSIM_SIM_FAST=1.
"""

import os

import numpy as np

from ..constants import BASE_RATE, TICKS_PER_STEP
from ..env import INFO_KEYS, as_obs, make_infos
from ..env import SimVecEnv as PhysicsVecEnv
from ..opponent import BLOCKER
from .phases import FightPhases
from .reward import (PASSIVE_LEVELS, WEIGHTS, ExtraTracker, RoundTracker, SpacingTracker, TechniqueTracker,
                     hard_timeout, reward)
from .strategies import N_STRATEGY_INPUTS, StrategyRuntime

__all__ = ["INFO_KEYS", "SimVecEnv", "as_obs", "sim_env"]


class SimVecEnv(PhysicsVecEnv):
    """combatsim.env.SimVecEnv with rewards. Extra arguments: weights, a dict that overrides entries of
    reward.WEIGHTS (None keeps them all), and strategy, a strategies.Variant such as Variant("J1") (None for no
    letter). Everything else is passed on to the physics environment."""

    def __init__(self, arenas=256, opponent="scripted", level=0, max_steps=1200, weights=None, strategy=None, **kwargs):
        self.weights = weights
        self.spacing = SpacingTracker()
        self.round_tracker = RoundTracker()
        self.technique = TechniqueTracker()
        self.extra = ExtraTracker()  # 0 unless the weights turn its terms on
        self.phases = FightPhases()  # who wins the opening, middle and end of each fight
        # the letter's runtime exists before the physics environment's first reset, which asks for the masks
        self.strategy = strategy
        self.runtime = StrategyRuntime(strategy, max_steps) if strategy else None
        super().__init__(arenas=arenas, opponent=opponent, level=level, max_steps=max_steps, **kwargs)
        # a timeout against these scripted players is scored as a loss of its own (reward.PASSIVE_LEVELS)
        self.passive = opponent == "scripted" and level in PASSIVE_LEVELS

    def set_strategy(self, strategy):
        """The strategy letter (a Variant), or None for none."""
        self.strategy = strategy
        self.runtime = StrategyRuntime(strategy, self.max_steps) if strategy else None
        self._masks = np.ones((self.num_envs, int(np.sum(self.nvec))), dtype=bool)

    def _with_masks(self, obs):
        return self._with_strategy(obs)

    def _with_strategy(self, obs):
        obs = self._strategy_inputs(obs)
        if self.world.kits is not None:
            self._masks = self._kit_masks(self._masks)
        return obs

    def _kit_masks(self, masks=None):
        """Hides the weapon choices for slots this round's kit left empty. Where a letter allowed only empty slots,
        keeping the weapon in hand is allowed instead, so no choice is ever left empty."""
        if masks is None or self.runtime is None:
            # recomputed every step, an axe picked up opens its slot again
            masks = np.ones((self.num_envs, int(np.sum(self.nvec))), dtype=bool)
        at = self.WEAPON_MASK_AT
        masks[:, at + 1:at + 5] &= self.world.has_slot[:, 0]
        stuck = ~masks[:, at:at + 5].any(axis=1)
        masks[stuck, at] = True
        return masks

    def _strategy_inputs(self, obs):
        """The letter's 4 inputs into the last 4 observation slots and its masks, per arena."""
        if self.runtime is None:
            return obs
        self.runtime.step_time = self.world.step_ticks / TICKS_PER_STEP  # for its counters in 100 ms steps
        for i in range(len(obs)):
            inputs, self._masks[i] = self.runtime.step(i, obs[i])
            obs[i, -N_STRATEGY_INPUTS:] = inputs
        return obs

    def set_opponent(self, opponent, level=None, policy=None, zombie=None, rate=None):
        super().set_opponent(opponent, level=level, policy=policy, zombie=zombie, rate=rate)
        self.passive = opponent == "scripted" and getattr(self, "level", None) in PASSIVE_LEVELS

    def reset(self):
        # rounds start over, so the trackers and the letter's state do too
        for t in (self.spacing, self.round_tracker, self.technique, self.phases, self.extra):
            t.reset()
        if self.runtime:
            self.runtime.state.clear()
        return super().reset()

    def mob_kind(self):
        """What info["opponent_mob"] names for ExtraTracker: the mob's kind against a mob, under the switch_keys weight
        also "blocker" against the good-player blocker, else None."""
        if self.opponent == "zombie":
            return self.zombie
        if (self.weights or {}).get("switch_keys") and self.opponent == "scripted":
            if getattr(self, "level", None) == BLOCKER:
                return "blocker"
        return None

    def step_wait(self):
        opp_actions = None
        if self.opponent == "python" and self.opponent_policy is not None and self.deciding()[:, 1].any():
            # a slower opponent is asked only on its own decision steps, and holds in between
            chosen = self.opponent_policy(as_obs(self._opp_obs))
            opp_actions = [None if a is None else np.asarray(a).astype(int) for a in chosen]
        obs, opp_obs, fields, dones, terminal, _ = self.world.step(self._actions, opp_actions)
        self._opp_obs = opp_obs
        raw = make_infos(fields)
        if self.decision_rate != BASE_RATE:
            # this step's length in 100 ms steps: per step rewards and counters scale with it
            step_time = self.world.step_ticks / TICKS_PER_STEP
            for info in raw:
                info["step_time"] = step_time
        if self.passive:
            for info in raw:
                info["opponent_passive"] = 1
        mob = self.mob_kind()
        if mob:
            for info in raw:
                info["opponent_mob"] = mob
        if self.world.kits is not None:
            # which kit each side had this step (a round's last step reports the finished round's kits)
            names = self.world.kits
            for i, info in enumerate(raw):
                info["kit"] = names[self._kit_ids[i, 0]]
                k = self._kit_ids[i, 1]
                info["enemy_kit"] = names[k] if k >= 0 else "mob"
            self._kit_ids = self.world.kit_id.copy()
        rewards = np.asarray([reward(info, self.weights) + self.spacing.penalty(i, info, self.weights)
                              + self.round_tracker.penalty(i, info, self.weights)
                              + self.technique.step(i, info, self.weights, obs[i])
                              + self.extra.step(i, info, self.weights)
                              for i, info in enumerate(raw)], dtype=np.float32)
        for i, info in enumerate(raw):
            self.phases.step(i, info)
        if self.runtime:
            # the bonus for the current phase of the letter's plan, scored before a finished round resets its state
            rewards += np.asarray([self.runtime.bonus(i, info) for i, info in enumerate(raw)], dtype=np.float32)
            strategy_inputs = self._obs[:, -N_STRATEGY_INPUTS:].copy()
        self._obs = self._with_strategy(obs)
        hard = hard_timeout({**WEIGHTS, **(self.weights or {})}, mob)
        for k, i in enumerate(np.flatnonzero(dones)):
            info = raw[i]
            info["terminal_observation"] = as_obs(terminal[k])
            if self.runtime:
                info["terminal_observation"][-N_STRATEGY_INPUTS:] = strategy_inputs[i]
            # a timeout against an opponent that never comes to fight is a real end, as a loss is, so a learner must
            # not add the value of the last state to it (the same under switch_keys against the brute or the blocker)
            info["TimeLimit.truncated"] = (info["result"] in ("timeout", "aborted", "cutoff")
                                           and not (info["result"] == "timeout" and (info.get("opponent_passive") or hard)))
        return self._obs, rewards, dones, raw


def sim_env(fast=None, **kwargs):
    """SimVecEnv, or FastSimVecEnv (fast.py) when fast is True, or when fast is None and MCSIM_SIM_FAST=1. Both take
    the same arguments and give the same numbers."""
    if fast is None:
        fast = os.environ.get("MCSIM_SIM_FAST") == "1"
    if fast:
        from .fast import FastSimVecEnv
        return FastSimVecEnv(**kwargs)
    return SimVecEnv(**kwargs)
