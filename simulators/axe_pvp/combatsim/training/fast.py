"""A faster copy of SimVecEnv.step_wait behind MCSIM_SIM_FAST=1.

The reference stays untouched: World, SimVecEnv (env.py), reward.py and phases.py keep every number. This copy
replaces the per arena Python of step_wait (reward(), the 4 trackers, FightPhases.step and make_infos, about a quarter
of a step at 256 arenas) with array math over the `fields` dict World.step returns, one (arenas,) array per info key,
with each tracker's per arena state as a row of arrays. Every formula is the one in reward.py and phases.py, applied in
the same order with the same float64 operations, so the float32 rewards and every info value come out equal bit for
bit (fasttest.py proves it on every opponent). The infos stay a list of plain dicts with the same keys in
the same order and the same plain Python types, built from the columns in one pass.

Use through combatsim.training.env.sim_env(**kwargs), which picks this class when MCSIM_SIM_FAST=1.
"""

import numpy as np

from .phases import FightPhases
from .reward import (BLOCK_FIGHT_RANGE, BREAK_PUSH_STEPS, EARLY_LOAD_STEPS, ENGAGE_AFTER, EXTRA_TERMS,
                      FAR_BLOCKS, FAR_STEPS, PASSIVE_TIMEOUT, RANGED_BLOCKS, RESULT, SPACE_BLOCKS, SPACE_STEPS,
                      STILL_TICKS, WEIGHTS, ExtraTracker, RoundTracker, SpacingTracker, TechniqueTracker, dist_bucket,
                      extra_kinds, hard_timeout)
from ..constants import BASE_RATE, TICKS_PER_STEP
from .strategies import N_STRATEGY_INPUTS
from .env import INFO_KEYS, SimVecEnv, as_obs

# the keys TechniqueTracker.step adds to every arena's info, in the order it sets them
TECH_KEYS = ("early_load", "sword_into_shield", "right_weapon_hits", "axe_open", "sword_open", "break_push", "ranged_hits",
             "aimed_shot", "loose_shot", "range_shots", "open_shot", "shield_idle", "paid_blocks", "resolved_shots",
             "hit_while_loading", "safe_load", "resolved_loads")
# the keys set only when a round ends, after the technique keys (round_* by TechniqueTracker, then FightPhases)
END_KEYS = ("round_shots", "round_early", "round_shield_share", "phase_net", "melee_dist")


class ArrayTrackers:
    """SpacingTracker, RoundTracker, TechniqueTracker, ExtraTracker and FightPhases for every arena at once.

    step() returns the float64 sum reward + spacing + round + technique + extra per arena (the order env.py adds them
    in), the derived info columns, and the round end values per finished arena. State lives in (arenas,) arrays, reset
    to the trackers' starting values where a round ends, which is what their dict pop did."""

    def __init__(self, arenas):
        self.A = arenas
        self.reset()

    def reset(self):
        A = self.A
        self.far = np.zeros(A)  # SpacingTracker.far
        # RoundTracker.rounds
        self.rt_breaks = np.zeros(A, np.int64)
        self.rt_arrows = np.zeros(A, np.int64)
        self.rt_crits = np.zeros(A, np.int64)
        self.rt_hits = np.zeros(A, np.int64)
        self.rt_shield = np.zeros(A, bool)
        # TechniqueTracker.rounds
        self.early = np.zeros(A, bool)
        self.last_break = np.full(A, -999.0)
        self.shots = np.zeros(A, np.int64)
        self.aimed_shots = np.zeros(A, np.int64)
        self.block_dist = np.full(A, 99.0)
        self.threat_steps = np.zeros(A)
        self.shield_threat_steps = np.zeros(A)
        self.prep = np.zeros(A, bool)
        self.prep_hit = np.zeros(A, bool)
        self.prep_from = np.zeros(A)
        # ExtraTracker.state
        self.ex_t = np.zeros(A)
        self.ex_dealt = np.zeros(A)
        self.since_space = np.full(A, 1e9)
        # FightPhases.rounds: the per round lists stay lists (their length sets the thirds), only live arenas append
        self.net = [[] for _ in range(A)]
        self.net_on = np.zeros(A, bool)
        self.dists = [[] for _ in range(A)]
        self.dists_on = np.zeros(A, bool)

    def step(self, f, obs, done, w, dt, mob, passive):
        """f: the fields dict from World.step. obs: the agent observation (arenas, obs_dim). done: result != None.
        w: the merged weights. dt: 1 at the base rate, else step_time. mob: the zombie kind or "". passive: the
        opponent never comes to fight (PASSIVE_LEVELS)."""
        A = self.A
        result = f["result"]
        dealt, taken, dist = f["dealt"], f["taken"], f["dist"]
        hits, swings, crits, breaks = f["hits"], f["swings"], f["crits"], f["shield_breaks"]
        arrows, weak_bow = f["arrow_hits"], f["arrow_hits_weak_bow"]
        is_timeout = result == "timeout"
        is_loss = result == "loss"
        cut = (result == "aborted") | (result == "cutoff")
        done_idx = np.flatnonzero(done)
        ends = {int(i): {} for i in done_idx}

        # reward.reward, line by line
        r = np.zeros(A)
        for name, val in RESULT.items():
            if name is not None and val:
                r = np.where(result == name, val, r)
        if passive:
            r = np.where(is_timeout, PASSIVE_TIMEOUT, r)
        r = r + w["dealt"] * dealt
        r = r + w["taken"] * taken
        r = r + w["enemy_healed"] * f["enemy_healed"]
        r = r + w["hits"] * f["full_hits"]
        r = r + w["shield_breaks"] * breaks
        r = r + w["crits"] * crits
        r = r + w["whiffs"] * (swings - hits)
        r = r + w["toggles"] * f["toggles"]
        r = r + w["crosshair"] * f["crosshair"] * dt
        r = r + w["arrow_hits"] * (arrows - weak_bow)
        r = r + w["arrow_misses"] * f["arrow_misses"]
        idle = (f["enemy_still"] >= STILL_TICKS) & (dealt == 0)
        r = np.where(idle, r + w["idle_enemy"] * dt, r)
        r = r + w["finisher"] * f["finisher"] * dt
        total = r

        # SpacingTracker.penalty
        far = np.where(dist > FAR_BLOCKS, self.far + dt, 0)
        self.far = np.where(done, 0, far)
        total = total + np.where(far > FAR_STEPS, w["far_away"] * dt, 0.0)

        # RoundTracker.penalty: the counts include this step, the penalty is charged on a loss, the state is dropped
        # at every round end
        self.rt_breaks += breaks
        self.rt_arrows += arrows
        self.rt_crits += crits
        self.rt_hits += hits
        self.rt_shield |= f["enemy_shield_active"].astype(bool)
        no_shield_break = self.rt_shield & (self.rt_breaks == 0)
        no_arrow_hit = self.rt_arrows == 0
        no_crit = (self.rt_hits > 0) & (self.rt_crits == 0)
        p = w["loss_margin"] * f["enemy_hp"]
        p = np.where(no_shield_break, p + w["loss_no_shield_break"], p)
        p = np.where(no_arrow_hit, p + w["loss_no_arrow_hit"], p)
        p = np.where(no_crit, p + w["loss_no_crit"], p)
        total = total + np.where(is_loss, p, 0.0)
        for i in np.flatnonzero(is_loss).tolist():
            ends[i]["loss_reasons"] = {"no_shield_break": bool(no_shield_break[i]), "no_arrow_hit": bool(no_arrow_hit[i]),
                                       "no_crit": bool(no_crit[i])}
        for arr in (self.rt_breaks, self.rt_arrows, self.rt_crits, self.rt_hits, self.rt_shield):
            arr[done_idx] = 0

        # TechniqueTracker.step
        steps = f["steps"].astype(np.float64)
        sword = f["sword_hits"]
        shield = f["enemy_shield_active"].astype(bool)
        full_arrows = f["arrow_hits_full"]
        paid_arrows = arrows - weak_bow
        early = (f["loads"] > 0) & ~self.early & (steps <= EARLY_LOAD_STEPS)
        self.early |= early
        self.last_break = np.where(breaks != 0, steps, self.last_break)
        cols = {}
        cols["early_load"] = early.astype(np.int64)
        cols["sword_into_shield"] = np.where(shield, sword, 0)
        cols["right_weapon_hits"] = breaks + np.where(shield, 0, sword)
        cols["axe_open"] = np.where(shield, 0, np.maximum(hits - sword, 0))
        cols["sword_open"] = np.where(shield, 0, sword)
        cols["break_push"] = ((full_arrows > 0) & (steps - self.last_break <= BREAK_PUSH_STEPS)).astype(np.int64)
        cols["ranged_hits"] = np.where(dist > RANGED_BLOCKS, paid_arrows, 0)
        shots = f["shots"]
        self.shots += shots
        aimed = np.zeros(A, np.int64)
        loose = np.zeros(A, np.int64)
        shot_aim = f["shot_aim"]
        for i in np.flatnonzero(shots).tolist():
            aim = shot_aim[i]
            if aim:
                widths, heights = aim[0], aim[2]
                shielded = len(aim) > 3 and aim[3]
                aimed[i] = int(widths < 1 and heights < 1 and not shielded)
                loose[i] = int(widths >= 3 or heights >= 3)
        weak = np.maximum(0, f["shots_bow"] - f["full_draws"])
        paid = np.where(aimed != 0, np.maximum(0, shots - weak), 0)
        aimed = np.where(paid == 0, 0, aimed)  # a tap is not an aimed shot either
        self.aimed_shots += paid
        cols["aimed_shot"] = aimed
        cols["loose_shot"] = loose
        cols["range_shots"] = np.where(dist >= RANGED_BLOCKS, paid, 0)
        # observation 27 enemy shield cooldown, 13 enemy on the ground, 109 enemy loading or drawing
        window = (obs[:, 27] > 0) | (obs[:, 13] < 0.5) | (obs[:, 109] > 0.5)
        open_shot = np.where((paid != 0) & window, paid, 0)
        cols["open_shot"] = open_shot
        shield_up = f["shield_up"].astype(bool)
        threat = f["enemy_threat"].astype(bool)
        cols["shield_idle"] = (shield_up & ~threat).astype(np.int64)
        self.threat_steps = np.where(threat, self.threat_steps + dt, self.threat_steps)
        self.shield_threat_steps = np.where(threat, self.shield_threat_steps + shield_up.astype(np.int64) * dt,
                                            self.shield_threat_steps)
        blocks = f["arrows_blocked"]
        pay_block = (blocks != 0) & ((dist < BLOCK_FIGHT_RANGE) | (dist <= self.block_dist - 1.0))
        paid_blocks = np.where(pay_block, blocks, 0)
        self.block_dist = np.where(pay_block, dist, self.block_dist)
        cols["paid_blocks"] = paid_blocks
        te = (w["arrows_blocked"] * paid_blocks + w["early_load"] * cols["early_load"]
              + w["sword_into_shield"] * cols["sword_into_shield"]
              + w["sword_open"] * np.where(shield, 0, f["full_sword_hits"]) + w["shot_fired"] * paid
              + w["open_shot"] * open_shot + w["wasted_shot"] * f["arrows_wasted"]
              + w["aimed_shot"] * aimed + w["loose_shot"] * loose
              + w["arrow_pickups"] * f["enemy_arrow_pickups"])
        resolved_shots = [[] for _ in range(A)]
        for i, logged in enumerate(f["shot_results"]):
            if logged:
                resolved_shots[i] = [(dist_bucket(d), st, int(hit)) for d, st, hit in logged]
        cols["resolved_shots"] = resolved_shots
        # observation 103 crossbow charge, 102 crossbow loaded, 107 bow draw
        preparing = ((obs[:, 103] > 0) & (obs[:, 102] < 0.5)) | (obs[:, 107] > 0)
        start = preparing & ~self.prep
        self.prep = self.prep | start
        self.prep_hit = np.where(start, False, self.prep_hit)
        self.prep_from = np.where(start, dist, self.prep_from)
        hit_loading = self.prep & (taken > 0)
        cols["hit_while_loading"] = hit_loading.astype(np.int64)
        self.prep_hit = self.prep_hit | hit_loading
        finished = (f["loads"] > 0) | (f["full_draws"] > 0)
        end = self.prep & (finished | ~preparing)
        safe = end & finished
        cols["safe_load"] = np.where(safe, (~self.prep_hit).astype(np.int64), 0)
        resolved_loads = [[] for _ in range(A)]
        for i in np.flatnonzero(safe).tolist():
            resolved_loads[i] = [(dist_bucket(float(self.prep_from[i])), int(not self.prep_hit[i]))]
        cols["resolved_loads"] = resolved_loads
        self.prep = np.where(end, False, self.prep)
        te = te + (w["hit_while_loading"] * cols["hit_while_loading"] + w["safe_load"] * cols["safe_load"])
        no_shot = done & ~cut & (self.aimed_shots == 0) & (steps > 30)
        te = np.where(no_shot, te + w["no_shot"], te)
        total = total + te
        share_ok = self.threat_steps >= 5
        for i in done_idx.tolist():
            e = ends[i]
            e["round_shots"], e["round_early"] = int(self.shots[i]), int(self.early[i])
            e["round_shield_share"] = float(self.shield_threat_steps[i] / self.threat_steps[i]) if share_ok[i] else None
        self.early[done_idx] = False
        self.last_break[done_idx] = -999.0
        self.shots[done_idx] = 0
        self.aimed_shots[done_idx] = 0
        self.block_dist[done_idx] = 99.0
        self.threat_steps[done_idx] = 0
        self.shield_threat_steps[done_idx] = 0
        self.prep[done_idx] = False
        self.prep_hit[done_idx] = False
        self.prep_from[done_idx] = 0.0

        # ExtraTracker.step, 0 unless an extra term's weight is on (then even the state stands still)
        if any(w[k] for k in EXTRA_TERMS):
            self.ex_t = self.ex_t + dt
            ex = np.zeros(A)
            engage = (self.ex_dealt <= 0) & (self.ex_t > ENGAGE_AFTER)
            ex = np.where(engage, ex + w["engage"] * dt, ex)
            chasers, melee = extra_kinds(w)  # the zombies, or the brute and the blocker under switch_keys
            if mob in chasers:
                ex = ex + w["chaser_dealt"] * dealt
                ex = np.where(is_timeout, ex + w["chaser_timeout"], ex)
            if mob in melee:
                has = dealt > 0
                ranged = arrows > 0
                ex = np.where(has & ranged, ex + w["mob_ranged_dealt"] * dealt, ex)
                ex = np.where(has & ~ranged & (self.since_space <= SPACE_STEPS), ex + w["mob_space_dealt"] * dealt, ex)
            self.since_space = np.where(dist >= SPACE_BLOCKS, 0.0, self.since_space + dt)
            self.ex_dealt = self.ex_dealt + dealt
            self.ex_t[done_idx] = 0.0
            self.ex_dealt[done_idx] = 0.0
            self.since_space[done_idx] = 1e9
            total = total + ex
        else:
            total = total + 0.0

        # FightPhases.step: the fight from the first damage, the distance from the first melee hit
        net_now = self.net_on | (dealt != 0) | (taken != 0)
        idx = np.flatnonzero(net_now)
        for i, v in zip(idx.tolist(), (dealt - taken)[idx].tolist()):
            self.net[i].append(v)
        self.net_on[idx] = True
        dist_now = self.dists_on | (hits > 0) | (f["enemy_hits"] > 0)
        idx = np.flatnonzero(dist_now)
        for i, v in zip(idx.tolist(), dist[idx].tolist()):
            self.dists[i].append(v)
        self.dists_on[idx] = True
        for i in done_idx.tolist():
            e = ends[i]
            e["phase_net"] = e["melee_dist"] = None
            if not cut[i]:
                if self.net[i]:
                    e["phase_net"] = [round(float(t.sum()), 2) for t in np.array_split(np.asarray(self.net[i]), 3)]
                if len(self.dists[i]) >= 3:
                    e["melee_dist"] = [round(float(t.mean()), 2) for t in np.array_split(np.asarray(self.dists[i]), 3)]
            self.net[i] = []
            self.dists[i] = []
        self.net_on[done_idx] = False
        self.dists_on[done_idx] = False
        return total, cols, ends


class FastSimVecEnv(SimVecEnv):
    """SimVecEnv with step_wait's per arena Python replaced by ArrayTrackers. Same constructor, same interface, same
    numbers (fasttest.py)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trackers = ArrayTrackers(self.num_envs)
        # the reference trackers stay as attributes for anything that reads them, but step_wait no longer feeds them
        assert isinstance(self.spacing, SpacingTracker) and isinstance(self.round_tracker, RoundTracker)
        assert isinstance(self.technique, TechniqueTracker) and isinstance(self.extra, ExtraTracker)
        assert isinstance(self.phases, FightPhases)

    def reset(self):
        self.trackers.reset()
        return super().reset()

    def step_wait(self):
        opp_actions = None
        if self.opponent == "python" and self.deciding()[:, 1].any():
            chosen = self.opponent_policy(as_obs(self._opp_obs))
            opp_actions = [None if a is None else np.asarray(a).astype(int) for a in chosen]
        obs, opp_obs, fields, dones, terminal, _ = self.world.step(self._actions, opp_actions)
        self._opp_obs = opp_obs
        A = self.num_envs
        w = {**WEIGHTS, **(self.weights or {})}
        base_rate = self.decision_rate == BASE_RATE
        step_time = self.world.step_ticks / TICKS_PER_STEP
        dt = 1 if base_rate else step_time
        passive = bool(getattr(self, "passive", False))
        mob = self.mob_kind() or ""
        total, cols, ends = self.trackers.step(fields, obs, dones, w, dt, mob, passive)
        hard = hard_timeout(w, mob)
        rewards = total.astype(np.float32)
        # the infos: the INFO_KEYS columns, the step's extras, then the technique keys, one dict per arena in one pass
        keys = list(INFO_KEYS)
        columns = [fields[k].tolist() for k in INFO_KEYS]
        if not base_rate:
            keys.append("step_time")
            columns.append([step_time] * A)
        if passive:
            keys.append("opponent_passive")
            columns.append([1] * A)
        if mob:
            keys.append("opponent_mob")
            columns.append([mob] * A)
        if self.world.kits is not None:
            names = self.world.kits
            keys += ["kit", "enemy_kit"]
            columns.append([names[k] for k in self._kit_ids[:, 0].tolist()])
            columns.append([names[k] if k >= 0 else "mob" for k in self._kit_ids[:, 1].tolist()])
            self._kit_ids = self.world.kit_id.copy()
        n_base = len(keys)
        keys += TECH_KEYS
        columns += [cols[k].tolist() if isinstance(cols[k], np.ndarray) else cols[k] for k in TECH_KEYS]
        raw = [dict(zip(keys, row)) for row in zip(*columns)]
        done_rows = np.flatnonzero(dones)
        for i in done_rows.tolist():
            # a finished round's dict in the reference order: loss_reasons before the technique keys, the round keys after
            row = [c[i] for c in columns]
            e = ends[i]
            items = list(zip(keys[:n_base], row[:n_base]))
            if "loss_reasons" in e:
                items.append(("loss_reasons", e["loss_reasons"]))
            items += zip(keys[n_base:], row[n_base:])
            items += [(k, e[k]) for k in END_KEYS]
            raw[i] = dict(items)
        if self.runtime:
            # Bonus for the current phase of the plan, scored before a finished round resets its state
            rewards += np.asarray([self.runtime.bonus(i, info) for i, info in enumerate(raw)], dtype=np.float32)
            strategy_inputs = self._obs[:, -N_STRATEGY_INPUTS:].copy()
        self._obs = self._with_strategy(obs)
        for k, i in enumerate(done_rows):
            info = raw[i]
            info["terminal_observation"] = as_obs(terminal[k])
            if self.runtime:
                info["terminal_observation"][-N_STRATEGY_INPUTS:] = strategy_inputs[i]
            info["TimeLimit.truncated"] = (info["result"] in ("timeout", "aborted", "cutoff")
                                           and not (info["result"] == "timeout" and (info.get("opponent_passive") or hard)))
        return self._obs, rewards, dones, raw
