"""Turns what happened in one step into a score for the bot. Tweak the weights here."""

import numpy as np

WEIGHTS = {
    "dealt": 1.0,  # per health point (half a heart) of damage dealt
    "taken": -1.0,  # per health point lost
    "hits": 0.1,  # landing a full charge swing on the enemy, even a blocked one
    "shield_breaks": 2.0,  # breaking their shield with the axe
    "crits": 0.5,  # critical hits (full charge, falling, not sprinting)
    "whiffs": -0.02,  # swinging at air
    "toggles": -0.005,  # flicking movement keys on and off, which looks jittery
    "crosshair": 0.002,  # keeping the crosshair on the enemy
    "arrow_hits": 1.5,  # landing the one crossbow arrow
    "arrow_misses": -1.0,  # wasting it, with shot_fired at 0 an aimed miss nets -0.2
    "idle_enemy": -0.05,  # every step the enemy has stood still 10+ s and we are not hitting them
    "finisher": -0.2,  # every step the built-in finisher had to take over (play sessions only)
    "far_away": -0.05,  # every step after 6 s spent more than 15 blocks from the opponent
    # How badly a round was lost, charged once when the bot dies
    "loss_no_shield_break": -4.0,  # died without ever disabling their shield (when they used one)
    "loss_no_arrow_hit": -4.0,  # died without ever landing the crossbow
    "loss_no_crit": -2.0,  # died having landed hits but never a crit
    "loss_margin": -0.15,  # per health point the opponent still had
    # Technique: load the crossbow in the first 2 s while they are still far, axe on a raised shield and sword on an
    # open one (a sword hit into a shield does nothing)
    "early_load": 3.0,  # once per round
    # per shot at the target, now 0: an aimed miss paid shot 0.5, aim 0.5 and safe load 0.3 against a miss of 0.5,
    # +0.8, so the pay moved onto hits through the larger miss cost
    "shot_fired": 0.0,
    "no_shot": -2.0,  # a round over 3 s that ended without a single crossbow shot
    # Scored when the arrow leaves, against where the target will be
    "aimed_shot": 0.5,  # inside the target's width and height (10 degrees up or down used to pass, 3.5 blocks at 20)
    "loose_shot": -0.5,  # 3 or more target widths sideways or target heights up or down
    # Safe loading: a crossbow load takes 1.25 s and a full bow draw 1 s, both slow you to 20%, so load or draw only
    # when they can not reach you first (about 10 blocks from a sprinting player, 4.5 from a zombie).
    # Learned from experience per opponent, with the load start distance logged as safe or hit
    "hit_while_loading": -0.5,  # per hit taken while loading the crossbow or drawing the bow
    "safe_load": 0.3,  # a crossbow load or a full power bow shot finished without being hit during it
    # When to shoot: real players block arrows they see coming, so shoot when they can not: right after their shield is
    # disabled, mid air while they rush in, or while they load a crossbow or draw a bow
    "open_shot": 0.5,  # per shot fired in one of those windows
    "wasted_shot": -0.5,  # per arrow that hit a raised shield
    "sword_into_shield": -0.3,  # per sword hit landing on a raised shield
    "sword_open": 0.05,  # per full charge sword hit on an opponent whose shield is down
    # Arrow pickups: pick up arrows lying near you, they are more shots. Small, and the bot only sees arrows within 4
    # blocks, so it grabs close ones without chasing far ones.
    "arrow_pickups": 0.3,
    # Blocking: a shield held up while nothing threatens costs a little (it stops you attacking), and is free while
    # something does (the enemy drawing or loading, a loaded crossbow, an arrow in flight, the enemy within 4.5 blocks).
    # A blocked arrow pays well, more than the shield time spent closing in, but only while closing in or within
    # fighting range, so standing back and blocking forever does not pay
    "shield_idle": -0.02,  # per step, letters with the shield_free rule (A, auto crit) skip it (strategies.py)
    "arrows_blocked": 2.0,  # per blocked arrow while closing in (1 block nearer than the last paid block) or within 6
    # Per health point the enemy wins back (only the simulator's healer bot heals), the mirror of dealt. Health it won
    # back also pays no dealt reward when hit off again (world.py, the round's lowest enemy health), so the only loop
    # left, letting it heal to land more hits and crits on it, costs 8 for its 8 health against about 4 of hit bonuses
    # and nets negative
    "enemy_healed": -1.0,
    # The extra terms (EXTRA_TERMS), all 0 unless the weights turn them on, then switch_keys
    "chaser_timeout": 0.0,  # extra on a timeout against zombie apex or Gad (running the clock out is a loss)
    "chaser_dealt": 0.0,  # extra per health point dealt to zombie apex or Gad (closing in pays)
    "engage": 0.0,  # per step from 3 s on while this round has seen no damage dealt by us (time pressure: open the fight)
    "mob_ranged_dealt": 0.0,  # extra per health point an arrow deals to a melee mob (keep range, shoot)
    "mob_space_dealt": 0.0,  # extra per health point dealt to a melee mob within 3 s of standing 5+ blocks from it
    # 0 or 1: at 1 the terms above key on SWITCH_KINDS (the brute and the blocker) in place of the zombies, and a
    # timeout against them ends the round for a learner like a loss
    "switch_keys": 0.0,
}
# The melee zombies (constants.ZOMBIES without the ranged mobs) and the two chasers, zombie apex and Gad
MELEE_MOBS = ("minus", "basic", "plus", "ultimate", "apex", "gad")
CHASERS = ("apex", "gad")
# Under the switch_keys weight the extra terms key on these two in place of the zombies above
SWITCH_KINDS = ("brute", "blocker")
# chaser_timeout for the timeout charge (with switch_keys at 1): with RESULT's -2 a timeout against the brute or
# the blocker costs 18, a loss's -10 plus the 8 of its usual loss terms (no arrow hit, no shield break)
TIMEOUT_CHARGE = -16.0
ENGAGE_AFTER = 30  # 3 s in 100 ms steps
SPACE_BLOCKS = 5.0
SPACE_STEPS = 30  # 3 s
EXTRA_TERMS = ("chaser_timeout", "chaser_dealt", "engage", "mob_ranged_dealt", "mob_space_dealt")
BLOCK_FIGHT_RANGE = 6.0

EARLY_LOAD_STEPS = 20  # 2 s at 10 decisions a second
EARLY_LOAD_BLOCKS = 6  # "while the person is still far", not checked: spawns 26 apart leave them over 6 at 2 s
ARROW_SPEED = 3.15  # blocks a tick, a crossbow arrow
# shots are tracked per 3 block distance band: 0-3, 3-6, ... 21-24, 24+ (spawns are 26 apart)
DIST_BUCKETS = (3, 6, 9, 12, 15, 18, 21, 24)
DIST_BUCKET_NAMES = [f"{a}-{b}" for a, b in zip((0,) + DIST_BUCKETS, DIST_BUCKETS)] + [f"{DIST_BUCKETS[-1]}+"]
BREAK_PUSH_STEPS = 10  # an arrow within 1 s of breaking their shield pushes them out of the auto crit reply
RANGED_BLOCKS = 6

FAR_BLOCKS = 15
FAR_STEPS = 60  # 6 s at 10 decisions a second

STILL_TICKS = 200  # 10 s, matches the real side

# aborted = cut short by an opponent switch or a chat reset, nothing the bot did (these used to
# count as timeouts and cost 2 points every time training switched to or from a zombie)
# cutoff = the aim drill's hidden distance cutoff ended the round, no reward either way
RESULT = {"win": 10.0, "loss": -10.0, "draw": 0.0, "timeout": -2.0, "aborted": 0.0, "cutoff": 0.0, None: 0.0}


class SpacingTracker:
    """The rule: there is no reason to be more than 15 blocks from the opponent for more than
    6 seconds. Counts each arena's streak of far steps and charges every step past 6 seconds."""

    def __init__(self):
        self.far = {}

    def reset(self):
        self.far.clear()

    def penalty(self, key, info, weights=None):
        # counted in 100 ms steps (step_time, set by the simulator at other decision rates), charged per 100 ms
        dt = info.get("step_time", 1)
        far = self.far.get(key, 0) + dt if info.get("dist", 0) > FAR_BLOCKS else 0
        self.far[key] = 0 if info.get("result") else far
        if far > FAR_STEPS:
            return {**WEIGHTS, **(weights or {})}["far_away"] * dt
        return 0.0


class RoundTracker:
    """What the bot achieved over the whole round, to measure how badly it lost."""

    def __init__(self):
        self.rounds = {}

    def reset(self):
        self.rounds.clear()

    def penalty(self, key, info, weights=None):
        r = self.rounds.setdefault(key, {"breaks": 0, "arrows": 0, "crits": 0, "hits": 0, "enemy_shield": False})
        r["breaks"] += info.get("shield_breaks", 0)
        r["arrows"] += info.get("arrow_hits", 0)
        r["crits"] += info.get("crits", 0)
        r["hits"] += info.get("hits", 0)
        r["enemy_shield"] = r["enemy_shield"] or bool(info.get("enemy_shield_active"))
        result = info.get("result")
        if not result:
            return 0.0
        self.rounds.pop(key)
        if result != "loss":
            return 0.0
        w = {**WEIGHTS, **(weights or {})}
        p = w["loss_margin"] * info.get("enemy_hp", 0)
        if r["enemy_shield"] and r["breaks"] == 0:
            p += w["loss_no_shield_break"]
        if r["arrows"] == 0:
            p += w["loss_no_arrow_hit"]
        if r["hits"] > 0 and r["crits"] == 0:
            p += w["loss_no_crit"]
        # Reported in the round's info so the stats can count why it lost
        info["loss_reasons"] = {"no_shield_break": r["enemy_shield"] and r["breaks"] == 0,
                                "no_arrow_hit": r["arrows"] == 0, "no_crit": r["hits"] > 0 and r["crits"] == 0}
        return p


class TechniqueTracker:
    """Adds derived events to the step's info, so the stats and the strategy bonuses can use them, and returns their base
    reward:
      early_load         the crossbow finished loading in the first 2 s of the round
      sword_into_shield  sword hits that landed on a raised shield (wasted)
      right_weapon_hits  shield breaks with the axe plus sword hits on an open opponent
      break_push         an arrow hit within 1 s of breaking their shield
      ranged_hits        arrow hits from over 6 blocks"""

    def __init__(self):
        self.rounds = {}

    def reset(self):
        self.rounds.clear()

    def step(self, key, info, weights=None, obs_row=None):
        r = self.rounds.setdefault(key, {"early": False, "last_break": -999, "shots": 0, "aimed_shots": 0, "block_dist": 99.0,
                                         "threat_steps": 0, "shield_threat_steps": 0,
                                         "prep": False, "prep_hit": False, "prep_from": 0.0})
        steps = float(info.get("steps", 0))  # round time in 100 ms steps, whatever the decision rate
        sword = int(info.get("sword_hits", 0))
        shield = bool(info.get("enemy_shield_active"))
        breaks = int(info.get("shield_breaks", 0))
        arrows = int(info.get("arrow_hits", 0))
        full_arrows = int(info.get("arrow_hits_full", arrows))  # the real side counts only these
        paid_arrows = arrows - int(info.get("arrow_hits_weak_bow", 0))  # no pay for bow taps
        dist = float(info.get("dist", 0))
        # rounds start about 26 blocks apart (25 to 27), so a load finished in the first 2 s was started while they
        # were far
        early = int(info.get("loads", 0)) > 0 and not r["early"] and steps <= EARLY_LOAD_STEPS
        r["early"] = r["early"] or early
        if breaks:
            r["last_break"] = steps
        info["early_load"] = int(early)
        info["sword_into_shield"] = sword if shield else 0
        info["right_weapon_hits"] = breaks + (0 if shield else sword)
        info["axe_open"] = 0 if shield else max(int(info.get("hits", 0)) - sword, 0)
        info["sword_open"] = 0 if shield else sword
        info["break_push"] = int(full_arrows > 0 and steps - r["last_break"] <= BREAK_PUSH_STEPS)
        info["ranged_hits"] = paid_arrows if dist > RANGED_BLOCKS else 0
        shots = int(info.get("shots", 0))
        r["shots"] += shots
        info["aimed_shot"] = info["loose_shot"] = 0
        if shots and info.get("shot_aim"):
            # the aim when the arrow left, measured by the simulator and the real side at that tick: inside the target's
            # width and close vertically, at any distance
            widths, heights = info["shot_aim"][0], info["shot_aim"][2]
            shielded = len(info["shot_aim"]) > 3 and info["shot_aim"][3]
            # into a raised shield is not aimed: it will be blocked
            info["aimed_shot"] = int(widths < 1 and heights < 1 and not shielded)
            info["loose_shot"] = int(widths >= 3 or heights >= 3)
        # The shot rewards only pay for shots at the target: with arrow pickups, firing into the floor and picking the
        # arrow back up would otherwise earn shot_fired, range_shots and open_shot forever.
        # a bow shot short of a full draw is not paid either: a point blank tap passed the aim test and earned shot and
        # aim pay plus a full arrow hit for 0.2 health of damage, +2.7 a tap
        weak = max(0, int(info.get("shots_bow", 0)) - int(info.get("full_draws", 0)))
        paid = max(0, shots - weak) if info["aimed_shot"] else 0
        if not paid:
            info["aimed_shot"] = 0  # a tap is not an aimed shot either (no aim pay, and it does not clear no_shot)
        r["aimed_shots"] += paid
        info["range_shots"] = paid if dist >= RANGED_BLOCKS else 0  # the aim drill pays for practice
        info["open_shot"] = 0
        if obs_row is not None and paid:
            # observation 27 enemy shield cooldown, 13 enemy on the ground, 109 enemy loading or drawing
            window = float(obs_row[27]) > 0 or float(obs_row[13]) < 0.5 or float(obs_row[109]) > 0.5
            info["open_shot"] = paid if window else 0
        w = {**WEIGHTS, **(weights or {})}
        # Blocking: the shield up with nothing to block (the cost is applied per letter in StrategyRuntime.bonus), and
        # blocked arrows paid only while closing in or within fighting range
        info["shield_idle"] = int(bool(info.get("shield_up")) and not info.get("enemy_threat", 1))
        # how often the shield is up when something threatens, per round
        if info.get("enemy_threat"):
            dt = info.get("step_time", 1)
            r["threat_steps"] += dt
            r["shield_threat_steps"] += int(bool(info.get("shield_up"))) * dt
        info["paid_blocks"] = 0
        blocks = int(info.get("arrows_blocked", 0))
        if blocks and (dist < BLOCK_FIGHT_RANGE or dist <= r["block_dist"] - 1.0):
            info["paid_blocks"] = blocks
            r["block_dist"] = dist
        total = (w["arrows_blocked"] * info["paid_blocks"] + w["early_load"] * info["early_load"] + w["sword_into_shield"] * info["sword_into_shield"]
                 + w["sword_open"] * (0 if shield else int(info.get("full_sword_hits", sword))) + w["shot_fired"] * paid
                 + w["open_shot"] * info["open_shot"] + w["wasted_shot"] * int(info.get("arrows_wasted", 0))
                 + w["aimed_shot"] * info["aimed_shot"] + w["loose_shot"] * info["loose_shot"]
                 + w["arrow_pickups"] * int(info.get("enemy_arrow_pickups", 0)))  # the enemy's arrows only
        # Every shot's distance and how the shooter itself was moving, resolved to hit or miss when that arrow lands
        # (the hit rate tables by distance and by own movement). The simulator and the real side follow each arrow and
        # send (distance at the shot, movement, hit). this used to pair each hit with the oldest arrow in flight, which
        # moved hits between distance bands
        info["resolved_shots"] = [(dist_bucket(d), st, int(hit)) for d, st, hit in info.get("shot_results") or ()]
        # Loading the crossbow or drawing the bow: started where, hit during it or not
        info["hit_while_loading"] = info["safe_load"] = 0
        info["resolved_loads"] = []
        if obs_row is not None:
            # observation 103 crossbow charge, 102 crossbow loaded, 107 bow draw. The charge stays up while use is
            # held after the load, so a loaded crossbow is not a new load (each hit there cost hit_while_loading)
            preparing = (float(obs_row[103]) > 0 and float(obs_row[102]) < 0.5) or float(obs_row[107]) > 0
            if preparing and not r["prep"]:
                r["prep"], r["prep_hit"], r["prep_from"] = True, False, dist
            if r["prep"] and float(info.get("taken", 0)) > 0:
                info["hit_while_loading"] = 1
                r["prep_hit"] = True
            # a crossbow load, or a bow shot at full power
            finished = int(info.get("loads", 0)) > 0 or int(info.get("full_draws", 0)) > 0
            if r["prep"] and (finished or not preparing):
                if finished:
                    info["safe_load"] = int(not r["prep_hit"])
                    info["resolved_loads"] = [(dist_bucket(r["prep_from"]), int(not r["prep_hit"]))]
                r["prep"] = False
            total += w["hit_while_loading"] * info["hit_while_loading"] + w["safe_load"] * info["safe_load"]
        if info.get("result"):
            # per finished round, so rounds still running when a stats row is written do not count (they did)
            info["round_shots"], info["round_early"] = r["shots"], int(r["early"])
            info["round_shield_share"] = (r["shield_threat_steps"] / r["threat_steps"]) if r["threat_steps"] >= 5 else None
            # a floor shot does not count as using the crossbow
            if info["result"] not in ("aborted", "cutoff") and r["aimed_shots"] == 0 and steps > 30:
                total += w["no_shot"]
            self.rounds.pop(key, None)
        return total


def dist_bucket(d):
    for i, edge in enumerate(DIST_BUCKETS):
        if d < edge:
            return f"{DIST_BUCKETS[i - 1] if i else 0}-{edge}"
    return f"{DIST_BUCKETS[-1]}+"


# Scripted levels that never come to fight: punching bag, archer (keeps its distance), runner. A round against them that
# times out costs more than an ordinary timeout: the bot had to go and finish them. Stats still call it a timeout
PASSIVE_LEVELS = (0, 4, 5)
# Softened from a full loss (-10) to -6, an ordinary timeout is -2
PASSIVE_TIMEOUT = -6.0


def reward(info, weights=None):
    w = {**WEIGHTS, **(weights or {})}
    result = info["result"]
    r = PASSIVE_TIMEOUT if result == "timeout" and info.get("opponent_passive") else RESULT[result]
    r += w["dealt"] * info["dealt"]
    r += w["taken"] * info["taken"]
    r += w["enemy_healed"] * info.get("enemy_healed", 0)
    r += w["hits"] * info.get("full_hits", info["hits"])
    r += w["shield_breaks"] * info["shield_breaks"]
    r += w["crits"] * info["crits"]
    r += w["whiffs"] * (info["swings"] - info["hits"])
    r += w["toggles"] * info["toggles"]
    # per step terms are per 100 ms: at 20 decisions a second a step is half as long (step_time 0.5)
    dt = info.get("step_time", 1)
    r += w["crosshair"] * info["crosshair"] * dt
    r += w["arrow_hits"] * (info.get("arrow_hits", 0) - info.get("arrow_hits_weak_bow", 0))
    r += w["arrow_misses"] * info.get("arrow_misses", 0)
    if info.get("enemy_still", 0) >= STILL_TICKS and info["dealt"] == 0:
        r += w["idle_enemy"] * dt
    r += w["finisher"] * info.get("finisher", 0) * dt
    return r


def extra_kinds(w):
    """The opponent kinds (chasers, melee mobs) the extra terms key on under the merged weights w: the zombies, or
    the brute and the blocker under switch_keys."""
    return (SWITCH_KINDS, SWITCH_KINDS) if w.get("switch_keys") else (CHASERS, MELEE_MOBS)


def hard_timeout(w, mob):
    """Under switch_keys a timeout against the brute or the blocker is a real end for a learner, as a loss is, so the value
    of the last state is not added to it."""
    return bool(w.get("switch_keys")) and mob in SWITCH_KINDS


class ExtraTracker:
    """The extra terms (EXTRA_TERMS, all 0 by default). Per arena: steps into the round, damage dealt so far, and steps since it
    last stood SPACE_BLOCKS or more from a melee mob. Every term but engage pays only on damage dealt, each health point
    once (world.py: dealt counts down to the round's lowest enemy health), so it is capped by the enemy's health."""

    def __init__(self):
        self.state = {}

    def reset(self):
        self.state.clear()

    def step(self, key, info, weights=None):
        w = {**WEIGHTS, **(weights or {})}
        if not any(w[k] for k in EXTRA_TERMS):
            return 0.0
        st = self.state.setdefault(key, {"t": 0.0, "dealt": 0.0, "since_space": 1e9})
        dt = info.get("step_time", 1)
        st["t"] += dt
        mob = info.get("opponent_mob", "")
        chasers, melee = extra_kinds(w)
        dealt = float(info.get("dealt", 0) or 0)
        r = 0.0
        if st["dealt"] <= 0 and st["t"] > ENGAGE_AFTER:
            r += w["engage"] * dt
        if mob in chasers:
            r += w["chaser_dealt"] * dealt
            if info.get("result") == "timeout":
                r += w["chaser_timeout"]
        if mob in melee and dealt > 0:
            if info.get("arrow_hits", 0) > 0:
                r += w["mob_ranged_dealt"] * dealt
            elif st["since_space"] <= SPACE_STEPS:
                r += w["mob_space_dealt"] * dealt
        st["since_space"] = 0.0 if info.get("dist", 0) >= SPACE_BLOCKS else st["since_space"] + dt
        st["dealt"] += dealt
        if info.get("result"):
            self.state.pop(key, None)
        return r
