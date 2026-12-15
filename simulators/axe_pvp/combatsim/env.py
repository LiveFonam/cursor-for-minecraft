"""Many arenas behind one small vectorised interface: actions in, observations, done flags and info dicts out.

SimVecEnv wraps World (world.py). Each step takes one 11 number action per arena for side 0 (see constants.ACTION_DIMS)
and returns (observations, rewards, dones, infos). There is no reward function here, so the rewards are always 0, and a
learning setup adds its own from the info dicts. A finished round resets by itself, and its last observation is in
infos[i]["terminal_observation"].

Opponents: "scripted" (the scripted players of opponent.py, picked by level), "python" (side 1 acts from a function you
pass as opponent_policy, which gets side 1's observations and returns one action or None per arena, None falling back to
the scripted player) and "zombie" (a mob from constants.ZOMBIES or constants.RANGED_MOBS, named by zombie=, the brute
among them). Scripted level 10 is the good-player blocker (opponent.BLOCKER).
"""

import numpy as np

from .constants import ACTION_DIMS, BASE_RATE, IDLE_ACTION, LEVEL_NAMES, TICKS_PER_STEP, ZOMBIE_NAMES
from .kits import UNEVEN
from .observe import obs_size
from .opponent import BLOCKER
from .world import World

INFO_KEYS = ["hp", "enemy_hp", "dealt", "taken", "enemy_healed", "hits", "swings", "crits", "blocked", "shield_breaks",
             "toggles", "my_blocks", "auto_hits", "auto_crits", "combo_hits", "jump_resets", "whiff_punish",
             "punish_dealt", "dist", "corner_dist", "back_hits", "my_shield_broken", "shots", "arrow_hits",
             "arrow_misses", "arrow_combos", "arrow_hit_me", "sword_hits", "loads", "arrows_blocked", "arrows_wasted",
             "shield_up", "enemy_weapon", "enemy_shield_active", "enemy_still", "max_enemy_still", "finisher",
             "wall_dist", "steps", "crosshair", "action", "result", "shot_results",
             # side 0's aim when its arrow left this step, else None: target widths off, degrees off, target heights
             # off, and 1 when a raised shield or a pillar stops the shot (observe.shot_aim)
             "shot_aim",
             "arrow_pickups", "full_hits", "full_sword_hits", "enemy_threat", "enemy_hits", "enemy_arrow_pickups",
             "full_draws", "shots_bow", "arrow_hits_bow", "arrows_wasted_bow", "arrow_hit_me_bow", "arrows_blocked_bow",
             "arrow_hit_me_down", "arrow_hit_me_late", "arrow_hit_me_side", "arrow_hits_weak_bow", "arrow_hits_full",
             # critical hits side 1 landed on side 0, and side 0's crossbow loaded
             "enemy_crits", "crossbow_loaded",
             # how side 0 moves and looks: the weapon in hand, horizontal speed in blocks a second, sprinting, off the
             # ground, looking at the enemy, speed away from the enemy
             "weapon", "speed", "sprinting", "airborne", "looking_at", "away_speed",
             # a pillar between side 0's eyes and the enemy's
             "covered"]

OPPONENTS = ("scripted", "python", "zombie")
MEMORY_LEVELS = {6: "switcher", 7: "rhythm turtle", 8: "healer"}  # opponent.py SWITCHER, RHYTHM, HEALER


def as_obs(x):
    return np.asarray(x, dtype=np.float32)


class SimVecEnv:
    """arenas fights at once. opponent is "scripted" (level picks the scripted player), "python" or "zombie"."""

    def __init__(self, arenas=256, opponent="scripted", level=0, max_steps=1200, ping=(0, 1), agent_level=None,
                 terrain="obstacles", finisher=False, seed=None, client="vanilla", zombie="basic", arrows=None,
                 end_within=None, decision_rate=BASE_RATE, kits=None, kit_uneven=None, kit_floor=0.0,
                 gear_inputs=False, habit_inputs=False, fair_health=False, kind_inputs=False):
        if opponent not in OPPONENTS:
            raise ValueError(f"the simulator has no {opponent} opponent, only {', '.join(OPPONENTS)}")
        # kits: None (everyone has the axe kit) or a list of kit names (empty for all of them, kits.py), which also
        # turns the gear inputs on
        self.world = World(arenas, max_steps=max_steps, ping=ping, terrain=terrain, client=client, seed=seed,
                           level=level, agent_level=agent_level, finisher=finisher, kits=kits,
                           kit_uneven=UNEVEN if kit_uneven is None else kit_uneven, kit_floor=kit_floor,
                           gear_inputs=gear_inputs, habit_inputs=habit_inputs, fair_health=fair_health,
                           kind_inputs=kind_inputs)
        if arrows:
            self.world.arrows_per_round = arrows
        self.world.end_within = end_within
        self.num_envs = int(arenas)
        self.nvec = np.asarray(ACTION_DIMS, dtype=np.int64)
        self.set_decision_rate(decision_rate, opponent=decision_rate if opponent == "python" else None)
        self.obs_dim = obs_size(self.world.gear_inputs, self.world.habit_inputs, self.world.kind_inputs)
        self.opponent = opponent
        self.level = level
        self.zombie = zombie
        if opponent == "zombie":
            self.world.set_mob(zombie)
        if opponent == "scripted" and level in MEMORY_LEVELS:
            from .opponent import MEMORY_BOOST
            self.world.boost_opponent(**MEMORY_BOOST)
            self.world.health[:, 1] = self.world.max_health[:, 1]
        if opponent == "scripted" and level == BLOCKER:
            self.boost_blocker()
        self.opponent_policy = None
        self.idle_action = IDLE_ACTION.copy()
        self.max_steps = max_steps
        self._masks = np.ones((self.num_envs, int(np.sum(self.nvec))), dtype=bool)
        obs, opp_obs = self.world.reset_all()
        self._kit_ids = self.world.kit_id.copy()
        self._obs = self._with_masks(obs)
        self._opp_obs = opp_obs
        self._actions = None

    @property
    def decision_rate(self):
        return self.world.rate

    def set_decision_rate(self, rate, opponent=None):
        """Side 0's decisions a second (1 to 20): one step is that long. The opponent decides at its own rate
        (default 10, the scripted players' rate)."""
        if not 0 < int(rate) <= 20:
            raise ValueError("a decision rate is 1 to 20 decisions a second (one tick at most)")
        self.world.rate = int(rate)
        self.world.rates[:, 0] = int(rate)
        if opponent is not None:
            self.world.rates[:, 1] = opponent

    def set_side_rates(self, agent=None, opponent=None):
        """Each arena's own decision rates for the two sides (a number or one per arena). A side decides only on its
        own schedule and holds its keys in between."""
        if agent is not None:
            self.world.rates[:, 0] = agent
        if opponent is not None:
            self.world.rates[:, 1] = opponent

    def deciding(self):
        """(arenas, 2) which sides decide on the next step, column 0 side 0, column 1 the opponent."""
        return self.world.plan()[1]

    # where the weapon choices sit in the flat mask: option 0 keeps the weapon, 1 to 4 pick axe, sword, crossbow, bow
    WEAPON_MASK_AT = int(np.sum(ACTION_DIMS[:8]))

    def _with_masks(self, obs):
        if self.world.kits is not None:
            self._masks = self._kit_masks()
        return obs

    def _kit_masks(self):
        """Hides the weapon choices for slots this round's kit left empty. Where only empty slots would be left,
        keeping the weapon in hand is allowed instead, so no choice is ever left empty."""
        masks = np.ones((self.num_envs, int(np.sum(self.nvec))), dtype=bool)
        at = self.WEAPON_MASK_AT
        masks[:, at + 1:at + 5] &= self.world.has_slot[:, 0]
        stuck = ~masks[:, at:at + 5].any(axis=1)
        masks[stuck, at] = True
        return masks

    def action_masks(self):
        """(arenas, sum of ACTION_DIMS) the choices side 0 may make this step, all True without kits."""
        return self._masks.copy()

    def set_opponent(self, opponent, level=None, policy=None, zombie=None, rate=None):
        if opponent not in OPPONENTS:
            raise ValueError(f"the simulator has no {opponent} opponent, only {', '.join(OPPONENTS)}")
        # every arena gets a fresh scripted player, which also plays where a python policy returns None
        self.world.set_brain(level)
        if opponent == "zombie":
            self.zombie = zombie or self.zombie
        # switching to or from a mob ends the rounds under way as aborted (World.set_mob)
        self.world.set_mob(self.zombie if opponent == "zombie" else None)
        if opponent == "scripted" and level in MEMORY_LEVELS:
            from .opponent import MEMORY_BOOST
            self.world.boost_opponent(**MEMORY_BOOST)
        if opponent == "scripted" and level == BLOCKER:
            # the blocker's full health lands at once, mid round, in the rounds under way
            self.boost_blocker()
        self.opponent = opponent
        if level is not None:
            self.level = level
        self.opponent_policy = policy
        # a python policy decides as often as side 0 unless told otherwise, the scripted players 10 times a second
        self.world.rates[:, 1] = rate or (self.decision_rate if opponent == "python" else BASE_RATE)

    def boost_blocker(self):
        """The good-player blocker (opponent.BLOCKER, level 10) gets opponent.BLOCKER_BOOST and its full health."""
        from .opponent import BLOCKER_BOOST
        self.world.boost_opponent(**BLOCKER_BOOST)
        self.world.health[:, 1] = self.world.max_health[:, 1]

    def pause(self):
        """Lets go of every key. Time does not pass in the simulator, so nothing else happens."""
        self.world.stop_everything()

    def reset(self):
        obs, opp_obs = self.world.reset_all()
        self._kit_ids = self.world.kit_id.copy()
        self._obs = self._with_masks(obs)
        self._opp_obs = opp_obs
        return self._obs

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()

    def step_async(self, actions):
        self._actions = np.asarray(actions).astype(int)

    def step_wait(self):
        opp_actions = None
        if self.opponent == "python" and self.opponent_policy is not None and self.deciding()[:, 1].any():
            # a slower opponent is asked only on its own decision steps, and holds in between
            chosen = self.opponent_policy(as_obs(self._opp_obs))
            opp_actions = [None if a is None else np.asarray(a).astype(int) for a in chosen]
        obs, opp_obs, fields, dones, terminal, _ = self.world.step(self._actions, opp_actions)
        self._opp_obs = opp_obs
        infos = make_infos(fields)
        if self.decision_rate != BASE_RATE:
            # this step's length in 100 ms steps
            step_time = self.world.step_ticks / TICKS_PER_STEP
            for info in infos:
                info["step_time"] = step_time
        if self.opponent == "zombie":
            for info in infos:
                info["opponent_mob"] = self.zombie
        if self.world.kits is not None:
            # which kit each side had this step (a round's last step reports the finished round's kits)
            names = self.world.kits
            for i, info in enumerate(infos):
                info["kit"] = names[self._kit_ids[i, 0]]
                k = self._kit_ids[i, 1]
                info["enemy_kit"] = names[k] if k >= 0 else "mob"
            self._kit_ids = self.world.kit_id.copy()
        self._obs = self._with_masks(obs)
        for k, i in enumerate(np.flatnonzero(dones)):
            infos[i]["terminal_observation"] = as_obs(terminal[k])
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        return self._obs, rewards, dones, infos

    def close(self):
        pass

    def level_name(self):
        if self.opponent == "zombie":
            return ZOMBIE_NAMES[self.zombie]
        if self.opponent == "scripted" and self.level in MEMORY_LEVELS:
            return MEMORY_LEVELS[self.level]
        from .opponent import PERSON
        if self.opponent == "scripted" and self.level == PERSON:
            return "person"
        if self.opponent == "scripted" and self.level == BLOCKER:
            return "blocker"
        return LEVEL_NAMES[self.level] if self.opponent == "scripted" else "python"


def make_infos(fields):
    """One info dict per arena with plain Python values."""
    cols = [fields[k].tolist() for k in INFO_KEYS]
    return [dict(zip(INFO_KEYS, row)) for row in zip(*cols)]
