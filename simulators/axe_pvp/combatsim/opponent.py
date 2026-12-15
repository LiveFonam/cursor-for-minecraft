"""The scripted opponents of the real game side, one brain per arena, all stepped together.

Each JavaScript branch that returns early becomes a mask of the arenas still being decided, so the
rules and their order stay the same. Random draws come from numpy instead of Math.random.
"""

import numpy as np

from .constants import AXE, BOW, CROSSBOW, IDLE_ACTION, PITCH_STEPS, SWORD, YAW_STEPS

ARCHER, RUNNER = 4, 5
RUNNER_MOVES = 6  # stop, strafe left, strafe right, sprint at you, jump in place, back off
# Shield fighters with a hidden state that only shows over a few seconds of play, so only a player who remembers can
# read it. Simulator only. Levels 0 to 5 draw exactly the random numbers they always did
SWITCHER, RHYTHM, HEALER = 6, 7, 8
MEMORY_LEVELS = (SWITCHER, RHYTHM, HEALER)
RUSH, TURTLE, KITE = 0, 1, 2  # the switcher's modes, always in this order, each held 2.5 to 4.5 s
HEAL_BUDGET = 8.0  # health a healer can win back in one round
HEAL_PER_TICK = 0.1  # 2 health a second while it is away and unhurt for 1 s
HEAL_AWAY = 5.0  # blocks from us before it heals
# Targets that move like a person.
# Each round draws one kind from the brain's kinds. PERSON mixes every move, shoots its own bow and keeps moving
# after it, raises its shield when we draw or hold a loaded crossbow, and fights like the shield fighter up close.
# Simulator only, and levels 0 to 8 draw exactly the random numbers they always did
PERSON = 9
STILL, STRAIGHT, STRAFE, TURNS, STOPGO, JUMPER, SHIELDER, MIXED = range(8)
TARGET_KINDS = ("still", "straight", "strafe", "turns", "stop and go", "jumping", "shield", "person")
M_STILL, M_RUN, M_STRAFE, M_WALK = range(4)  # the movement under each kind
PERSON_MELEE = 3.5  # closer than this the person fights like the shield fighter
# Under the hidden state they are the shield fighter, so they get more
# Protection than zombie apex (16 points against its 12) and 1.5 times the hits.
MEMORY_BOOST = dict(protection=16, strength=1.5, health=20.0)
# The good-player blocker. The shield fighter's movement and aim, its shield up whenever we are within BLOCK_REACH
# except for its own swing, and up against our drawn bow, loading or loaded crossbow at any distance after 1 or 2
# decisions. It keeps the axe out, hits our raised shield with it at any charge, and takes the sword only while our
# shield is down. A sword hit into its shield and an arrow into it do nothing, so switching to the axe is what beats it.
# Our kit, plus
# BLOCKER_BOOST below. Levels 0 to 9 draw exactly the random numbers they always did
BLOCKER = 10
BLOCK_REACH = 4.5  # our 3 block reach plus a step
# Protection IV on every piece (16 points), no extra damage, 20 health.
# The real blocker wears Protection IV armor (the real scripted opponent)
BLOCKER_BOOST = dict(protection=16, strength=1.0, health=20.0)


def nearest(steps, value):
    """Index of the closest step, the first one on a tie (the real scripted opponent nearest)."""
    return np.argmin(np.abs(steps[None, :] - value[:, None]), axis=1)


class ScriptedBrain:
    """level 0 punching bag, 1 dodger, 2 sword fighter, 3 shield fighter, for n arenas."""

    def __init__(self, n, level, rng):
        self.n = n
        self.level = 0 if level is None else int(level)
        self.rng = rng
        self.strafe = np.ones(n, dtype=np.int64)
        self.strafe_timer = np.zeros(n, dtype=np.int64)
        self.wtap = np.zeros(n, dtype=np.int64)
        self.aim = np.zeros(n)
        self.reaction = np.zeros(n, dtype=np.int64)
        self.shield_timer = np.zeros(n, dtype=np.int64)
        self.has_prev = np.zeros(n, dtype=bool)
        self.prev_yaw = np.zeros((n, 2))
        self.prev_pitch = np.zeros((n, 2))
        self.step = np.zeros(n, dtype=np.int64)
        self.loading = np.zeros(n, dtype=bool)
        self.fire_pressed = np.zeros(n, dtype=bool)
        self.draw_goal = np.zeros(n)
        self.move = np.zeros(n, dtype=np.int64)
        self.move_timer = np.zeros(n, dtype=np.int64)
        # Memory bots: the hidden mode, its timer, the rhythm's two lengths, the healer's threshold and budget
        self.mode = np.zeros(n, dtype=np.int64)
        self.mode_timer = np.zeros(n, dtype=np.int64)
        self.up_len = np.zeros(n, dtype=np.int64)
        self.down_len = np.zeros(n, dtype=np.int64)
        self.threshold = np.zeros(n)
        self.heal_left = np.zeros(n)
        self.no_heal = np.zeros(n, dtype=np.int64)
        self.last_hp = np.zeros(n)
        self.dist = np.zeros(n)
        self.heals = self.level == HEALER  # World.step calls regen() for these
        # Person kinds: which kinds a round may draw (the drill sets one), and each round's movement state
        self.kinds = (MIXED,)
        self.p_kind = np.zeros(n, dtype=np.int64)
        self.p_mode = np.zeros(n, dtype=np.int64)
        self.p_timer = np.zeros(n, dtype=np.int64)
        self.p_fix = np.zeros(n, dtype=np.int64)
        self.p_yaw = np.zeros(n)  # its own yaw in degrees since the round started, from the turns it made
        self.p_head = np.zeros(n)  # where it runs, in the same frame
        self.p_strafe = np.ones(n, dtype=np.int64)
        self.p_jump = np.zeros(n, dtype=bool)
        self.p_walk = np.zeros(n, dtype=bool)
        self.p_lo = np.zeros(n)
        self.p_hi = np.zeros(n)
        self.p_skill = np.zeros(n)
        self.p_react = np.full(n, -1, dtype=np.int64)
        self.p_hold = np.zeros(n, dtype=np.int64)
        self.p_linger = np.zeros(n, dtype=np.int64)
        self.p_threat = np.zeros(n, dtype=bool)
        self.p_bow_cd = np.zeros(n, dtype=np.int64)
        self.p_drawing = np.zeros(n, dtype=bool)
        self.p_goal = np.zeros(n)
        self.p_after = np.zeros(n, dtype=np.int64)
        self.b_react = np.full(n, -1, dtype=np.int64)  # the blocker's reaction to a ranged threat, -1 when none
        self.b_delay = np.ones(n, dtype=np.int64)
        self.reset(np.arange(n))

    def reset(self, idx):
        k = len(idx)
        r = self.rng.random
        self.strafe[idx] = np.where(r(k) < 0.5, 1, 2)
        self.strafe_timer[idx] = 0
        self.wtap[idx] = 0
        # Each round gets a slightly different skill so the bot does not overfit one style
        self.aim[idx] = 0.55 + r(k) * 0.3
        self.reaction[idx] = np.where(r(k) < 0.5, 0, 1)
        self.shield_timer[idx] = 0
        self.has_prev[idx] = False
        self.step[idx] = 0
        self.loading[idx] = False
        self.fire_pressed[idx] = False
        self.draw_goal[idx] = 0.6 + r(k) * 0.4
        self.move[idx] = 0
        self.move_timer[idx] = 0
        if self.level in MEMORY_LEVELS:  # only these draw more, so levels 0 to 5 replay exactly as before
            self.reset_memory(idx)
        if self.level == PERSON:
            self.reset_person(idx)
        if self.level == BLOCKER:
            self.b_react[idx] = -1
            self.b_delay[idx] = 1 + (r(k) * 2).astype(np.int64)

    def reset_person(self, idx):
        """A new round for the targets: a kind, a distance band, a shield reaction and fresh timers."""
        k = len(idx)
        r = self.rng.random
        kinds = np.asarray(self.kinds, dtype=np.int64)
        self.p_kind[idx] = kinds[(r(k) * len(kinds)).astype(np.int64)]
        self.p_mode[idx] = M_STILL
        self.p_timer[idx] = 0
        self.p_fix[idx] = 0
        self.p_yaw[idx] = 0.0
        self.p_head[idx] = 0.0
        self.p_strafe[idx] = np.where(r(k) < 0.5, 1, 2)
        self.p_jump[idx] = False
        self.p_walk[idx] = r(k) < 0.5  # a straight runner walks or sprints all round
        # the distance it keeps: from 6 to 10 blocks out to 6 to 14 more, at most 26
        self.p_lo[idx] = 6.0 + r(k) * 4.0
        self.p_hi[idx] = np.minimum(self.p_lo[idx] + 6.0 + r(k) * 8.0, 26.0)
        # how often it answers a drawn bow or a loaded crossbow with its shield: always for the shield kind
        self.p_skill[idx] = np.where(self.p_kind[idx] == SHIELDER, 1.0, 0.5 + r(k) * 0.5)
        self.p_react[idx] = -1
        self.p_hold[idx] = 0
        self.p_linger[idx] = 0
        self.p_threat[idx] = False
        self.p_bow_cd[idx] = 20 + (r(k) * 40).astype(np.int64)
        self.p_drawing[idx] = False
        self.p_goal[idx] = 0.7 + r(k) * 0.3
        self.p_after[idx] = 0

    def reset_memory(self, idx):
        k = len(idx)
        r = self.rng.random
        # switcher: a random first mode, then rush, turtle, kite, rush ... (the order is the thing to remember)
        self.mode[idx] = (r(k) * 3).astype(np.int64)
        self.mode_timer[idx] = 25 + (r(k) * 21).astype(np.int64)
        # rhythm turtle: shield up 0.8 to 1.4 s, down 0.5 to 0.9 s, the same two lengths all round, a random phase
        self.up_len[idx] = 8 + (r(k) * 7).astype(np.int64)
        self.down_len[idx] = 5 + (r(k) * 5).astype(np.int64)
        if self.level == RHYTHM:
            self.mode[idx] = (r(k) < 0.5).astype(np.int64)  # 1 shield up, 0 down
            self.mode_timer[idx] = 1 + (r(k) * self.up_len[idx]).astype(np.int64)
        # healer: runs to heal at a hidden health between 6 and 11, comes back 6 higher, 8 health a round at most
        self.threshold[idx] = 6.0 + r(k) * 5.0
        self.heal_left[idx] = HEAL_BUDGET
        self.no_heal[idx] = 0
        self.last_hp[idx] = 20.0
        if self.level == HEALER:
            self.mode[idx] = 0

    def act(self, v, idx):
        """Actions for the arenas idx, from one side's view (a dict of (len(idx),) arrays)."""
        k = len(idx)
        a = np.tile(IDLE_ACTION, (k, 1))
        if self.level <= 0 or k == 0:
            return a
        if self.level == PERSON:
            return self.person(v, idx)
        r = self.rng.random
        L = self.level
        if L in MEMORY_LEVELS or L == BLOCKER:
            L = 3  # the shield fighter underneath, its hidden state (memory_bot) or the blocker's guard on top

        # Aim: close part of the gap each step, plus lead for how fast the target slides across the view
        yaw_err = np.degrees(v["yawErr"])
        pitch_err = np.degrees(v["pitchErr"])
        hp = self.has_prev[idx]
        py, pp = self.prev_yaw[idx], self.prev_pitch[idx]
        lead_y = np.where(hp, np.clip(yaw_err - (py[:, 0] - py[:, 1]), -15, 15), 0.0)
        lead_p = np.where(hp, np.clip(pitch_err - (pp[:, 0] - pp[:, 1]), -15, 15), 0.0)
        aim = self.aim[idx]
        a[:, 4] = nearest(YAW_STEPS, yaw_err * aim + 0.8 * lead_y + (r(k) - 0.5) * 3)
        a[:, 5] = nearest(PITCH_STEPS, pitch_err * aim + 0.5 * lead_p + (r(k) - 0.5) * 1.5)
        self.prev_yaw[idx] = np.stack([yaw_err, YAW_STEPS[a[:, 4]]], axis=1)
        self.prev_pitch[idx] = np.stack([pitch_err, PITCH_STEPS[a[:, 5]]], axis=1)
        self.has_prev[idx] = True

        if L == ARCHER:
            return self.archer(a, v, idx, yaw_err)
        if L == RUNNER:
            return self.runner(a, v, idx)

        dist = v["dist"]
        charge = v["charge"]
        cross = v["crosshair"]
        ground = v["onGround"]
        falling = ~ground & (v["myVelY"] < 0)

        # Someone standing still and not swinging is not a threat: walk straight in and finish them
        speed = np.hypot(v["enemyVel"][0], v["enemyVel"][1])
        passive = (L >= 2) & (speed < 0.04) & (v["enemySinceSwing"] > 30) & ~v["enemyShieldActive"]
        if passive.any():
            m = passive
            a[m, 4] = nearest(YAW_STEPS, yaw_err[m] * 0.9)
            a[m, 5] = nearest(PITCH_STEPS, pitch_err[m] * 0.9)
            a[m, 0] = np.where(dist[m] > 2.6, 1, 0)
            a[m, 2] = a[m, 0]
            a[m, 8] = 2
            a[m & (charge > 0.92) & cross, 6] = 1
            jump = m & (dist < 3.0) & (charge > 0.8) & ground & (r(k) < 0.15)
            a[jump, 3] = 1
            a[jump, 2] = 0
            a[m & falling & (charge > 0.9) & cross, 6] = 1
            self.avoid_lava(a, v, idx, m)

        # Movement: close the distance, then circle
        live = ~passive
        using_crossbow = np.zeros(k, dtype=bool)
        if L >= 2 and self.level != BLOCKER:
            using_crossbow = self.crossbow(a, v, idx, live)
        timer = self.strafe_timer[idx] - live
        refresh = live & (timer <= 0)
        strafe = self.strafe[idx]
        strafe = np.where(refresh, np.where(r(k) < 0.5, 1, 2), strafe)
        timer = np.where(refresh, 10 + np.floor(r(k) * 25).astype(np.int64), timer)
        self.strafe_timer[idx] = timer
        self.strafe[idx] = strafe
        far = live & (dist > 2.8)
        close = live & ~far & (dist < 1.8)
        a[far, 0] = 1
        a[far, 2] = 1
        a[close, 0] = 2
        a[live, 1] = strafe[live]
        a[live & (r(k) < 0.03), 3] = 1
        self.avoid_lava(a, v, idx, live)
        if L == 1:
            return a
        live &= ~using_crossbow

        # Sword fighter: swing on a full charge when the crosshair is on target, w-tap after hits
        a[live, 8] = 2
        wtap = self.wtap[idx]
        tap = live & (wtap > 0)
        wtap = np.where(tap, wtap - 1, wtap)
        a[tap, 0] = 0
        a[tap, 2] = 0
        ready = (charge > 0.92) & cross
        react = self.reaction[idx]
        try_swing = live & ready
        swing = try_swing & (react <= 0)
        react = np.where(try_swing, react - 1, react)
        a[swing, 6] = 1
        wtap = np.where(swing, 1, wtap)
        react = np.where(swing, np.where(r(k) < 0.5, 0, 1), react)
        self.wtap[idx] = wtap
        self.reaction[idx] = react
        if L == 2:
            return a

        # Shield fighter: axe their shield, punish with the sword, block when they are about to swing
        axe_them = live & v["enemyShieldUp"] & (dist < 3.5)
        a[axe_them, 8] = 1
        a[axe_them, 6] = np.where((v["weapon"] == AXE) & cross, 1, 0)[axe_them]
        live &= ~axe_them
        punish = live & (v["enemyShieldCooldown"] > 0)
        a[punish, 8] = 2
        a[punish, 6] = np.where(ready, 1, 0)[punish]
        live &= ~punish
        threatened = (dist < 3.5) & (v["enemyFacing"] > 0.6) & (v["enemySinceSwing"] > 8)
        st = self.shield_timer[idx]
        st = np.where(live & (st > 0), st - 1, st)
        block = live & threatened & (charge < 0.7) & (v["shieldCooldown"] <= 0) & (r(k) < 0.6)
        st = np.where(block, 4, st)
        self.shield_timer[idx] = st
        hold = live & (st > 0)
        a[hold, 7] = 1
        a[hold, 6] = 0
        a[hold, 2] = 0
        free = live & (a[:, 7] == 0)
        # Crit: jump on a full charge, swing while falling
        a[free & (dist < 3.0) & (charge > 0.8) & ground & (r(k) < 0.08), 3] = 1
        a[free & falling & (charge > 0.9) & cross, 6] = 1
        if self.level in MEMORY_LEVELS:
            return self.memory_bot(a, v, idx, yaw_err)
        if self.level == BLOCKER:
            return self.blocker(a, v, idx)
        return a

    def blocker(self, a, v, idx):
        """The good-player blocker's guard and weapon on top of the shield fighter (BLOCKER above)."""
        dist, charge, cross = v["dist"], v["charge"], v["crosshair"]
        threat = v["enemyRangedUse"] | v["enemyLoaded"]
        react = self.b_react[idx]
        react = np.where(threat, np.where(react < 0, self.b_delay[idx], np.maximum(react - 1, 0)), -1)
        self.b_react[idx] = react
        ranged = threat & (react == 0)
        ours_down = v["enemyShieldCooldown"] > 0
        a[:, 8] = np.where(ours_down, SWORD + 1, AXE + 1)
        right = v["weapon"] == np.where(ours_down, SWORD, AXE)
        axe_ours = v["enemyShieldUp"] & (v["weapon"] == AXE)
        swing = (dist < 3.0) & cross & right & (axe_ours | (charge > 0.92))
        up = (v["shieldCooldown"] <= 0) & ~swing & (ranged | (dist < BLOCK_REACH))
        a[:, 6] = swing.astype(np.int64)
        a[:, 7] = up.astype(np.int64)
        a[up, 2] = 0
        a[up, 3] = 0
        return a

    def memory_bot(self, a, v, idx, yaw_err):
        """The bots on top of the shield fighter's actions a. A disabled shield of theirs (our axe) leaves the shield
        fighter in charge until it is back, so the axe still works against all three."""
        k = len(idx)
        r = self.rng.random
        dist = v["dist"]
        self.dist[idx] = dist
        charge = v["charge"]
        cross = v["crosshair"]
        ground = v["onGround"]
        ready = (charge > 0.92) & cross & (dist < 3.3)
        own = v["shieldCooldown"] > 0  # their own shield disabled by our axe
        if self.level == SWITCHER:
            t = self.mode_timer[idx] - 1
            nxt = t <= 0
            mode = np.where(nxt, (self.mode[idx] + 1) % 3, self.mode[idx])
            self.mode[idx] = mode
            self.mode_timer[idx] = np.where(nxt, 25 + (r(k) * 21).astype(np.int64), t)
            rush = mode == RUSH
            # rush: sprint in, never block, swing on every full charge, jump for crits often
            a[rush, 0] = np.where(dist > 1.8, 1, 0)[rush]
            a[rush, 2] = (dist > 2.2)[rush]
            a[rush, 7] = 0
            a[rush, 8] = SWORD + 1
            a[rush, 6] = ready[rush]
            a[rush & (dist < 3.0) & (charge > 0.8) & ground & (r(k) < 0.3), 3] = 1
            self.turtle(a, v, idx, (mode == TURTLE) & ~own, dist, charge, cross)
            self.kite(a, v, idx, mode == KITE, dist, ready)
        elif self.level == RHYTHM:
            t = self.mode_timer[idx] - 1
            flip = t <= 0
            up = np.where(flip, 1 - self.mode[idx], self.mode[idx])
            self.mode[idx] = up
            self.mode_timer[idx] = np.where(flip, np.where(up == 1, self.up_len[idx], self.down_len[idx]), t)
            hold = (up == 1) & ~own
            # up: walk in behind the shield and answer only right after our swing (a counter hit, like the
            # switcher's turtle). down: sprint in and swing on a full charge
            self.turtle(a, v, idx, hold, dist, charge, cross)
            a[hold, 0] = np.where(dist > 2.6, 1, np.where(dist < 1.8, 2, 0))[hold]
            down = up == 0
            a[down, 7] = 0
            a[down, 8] = SWORD + 1
            a[down, 6] = ready[down]
            a[down, 0] = np.where(dist > 2.4, 1, 0)[down]
            a[down, 2] = (dist > 2.8)[down]
            a[down & (dist < 3.0) & (charge > 0.8) & ground & (r(k) < 0.25), 3] = 1
        else:  # HEALER
            hp = v["hp"]
            hurt = hp < self.last_hp[idx] - 1e-6
            self.last_hp[idx] = hp
            self.no_heal[idx] = np.where(hurt, 10, np.maximum(self.no_heal[idx] - 1, 0))
            mode = self.mode[idx]
            left = self.heal_left[idx] > 1e-6
            go = (mode == 0) & (hp <= self.threshold[idx]) & left & (hp > 0)
            back = (mode == 1) & ((hp >= np.minimum(self.threshold[idx] + 6.0, 20.0)) | ~left)
            mode = np.where(go, 1, np.where(back, 0, mode))
            self.mode[idx] = mode
            run = mode == 1
            # turn away and sprint off, no swings, no shield, then come back and fight as the shield fighter
            away = (yaw_err - 180.0 + 180.0) % 360.0 - 180.0
            a[run, 4] = nearest(YAW_STEPS, away[run])
            a[run, 5] = 5
            a[run, 0] = 1
            a[run, 1] = 0
            a[run, 2] = 1
            a[run, 3] = 0
            a[run, 6] = 0
            a[run, 7] = 0
            a[run, 8] = SWORD + 1
        return a

    def turtle(self, a, v, idx, rows, dist, charge, cross):
        """Switcher's turtle mode: shield up, walk in, and only answer right after our swing (a counter hit)."""
        a[rows, 7] = 1
        a[rows, 2] = 0
        a[rows, 8] = SWORD + 1
        a[rows, 0] = np.where(dist > 2.8, 1, np.where(dist < 1.8, 2, 0))[rows]
        counter = rows & (v["enemySinceSwing"] <= 3) & (charge > 0.9) & cross & (dist < 3.3)
        a[rows, 6] = 0
        a[counter, 7] = 0
        a[counter, 6] = 1

    def kite(self, a, v, idx, rows, dist, ready):
        """Switcher's kite mode: keep 8 to 13 blocks away, strafing, load the crossbow and shoot from range, swing only
        when caught."""
        a[rows, 0] = np.where(dist < 8, 2, np.where(dist > 13, 1, 0))[rows]
        a[rows, 2] = (a[:, 0] == 1)[rows]
        a[rows, 1] = self.strafe[idx][rows]
        a[rows, 7] = 0
        a[rows, 6] = 0
        loaded = v["crossbowLoaded"]
        holding = v["weapon"] == CROSSBOW
        load = rows & (v["arrows"] > 0) & ~loaded & (dist > 4)
        a[load, 8] = CROSSBOW + 1
        a[load, 7] = (v["crossbowCharge"] < 1)[load]
        fire = rows & loaded & (dist > 4) & (dist < 16)
        fp = self.fire_pressed[idx]
        press = fire & holding & v["longShot"] & ~fp
        a[fire, 8] = CROSSBOW + 1
        a[fire, 7] = press[fire]
        self.fire_pressed[idx] = np.where(fire, press, np.where(rows, False, fp))
        close = rows & ~load & ~fire & (dist < 3.3)
        a[close, 8] = SWORD + 1
        a[close, 6] = ready[close]

    def person(self, v, idx):
        """Targets for the arenas idx (see PERSON). Turns are tracked in its own frame (p_yaw, the sum of the turns it
        made), so a straight run stays straight in the world while we move."""
        k = len(idx)
        r = self.rng.random
        a = np.tile(IDLE_ACTION, (k, 1))
        kind = self.p_kind[idx]
        dist = v["dist"]
        yaw_err = np.degrees(v["yawErr"])
        own = self.p_yaw[idx]
        mode = self.p_mode[idx].copy()
        timer = self.p_timer[idx] - 1
        head = self.p_head[idx].copy()
        fix = self.p_fix[idx] - 1
        lo, hi = self.p_lo[idx], self.p_hi[idx]
        # the shooter's direction in its own frame, then headings around it: across (about 90 off), all round, away
        to_us = own + yaw_err

        def across(width=45.0):
            return to_us + np.where(r(k) < 0.5, 1.0, -1.0) * (90.0 + (r(k) * 2 - 1) * width)

        new = timer <= 0
        # leaving its distance band or nearing a wall ends a run early (once a second at most)
        moving = (mode == M_RUN) | (mode == M_WALK)
        out = moving & ((dist < lo - 1.0) | (dist > hi + 2.0)) & (fix <= 0)
        wall = moving & (v["wallDist"] < 2.5) & (fix <= 0)
        new |= out | wall
        fix = np.where(out | wall, 10, fix)
        if new.any():
            n_mode, n_timer, n_head = mode.copy(), timer.copy(), head.copy()
            u = r(k)
            # each kind's next move
            n_mode = np.select([kind == STILL, kind == STRAIGHT, (kind == STRAFE) | (kind == SHIELDER), kind == TURNS,
                                kind == STOPGO, kind == JUMPER],
                               [M_STILL, np.where(self.p_walk[idx], M_WALK, M_RUN), M_STRAFE, M_RUN,
                                np.where(mode == M_RUN, M_STILL, M_RUN), M_RUN],
                               np.select([u < 0.35, u < 0.65, u < 0.8], [M_RUN, M_STRAFE, M_WALK], M_STILL))
            n_timer = np.select([kind == STILL, kind == STRAIGHT, (kind == STRAFE) | (kind == SHIELDER), kind == TURNS,
                                 kind == STOPGO, kind == JUMPER],
                                [50 + 0 * u, 40 + r(k) * 40, 5 + r(k) * 15, 3 + r(k) * 12,
                                 np.where(n_mode == M_STILL, 3 + r(k) * 7, 5 + r(k) * 15), 10 + r(k) * 20],
                                np.where(n_mode == M_STILL, 2 + r(k) * 6, 5 + r(k) * 20)).astype(np.int64)
            n_head = np.where(kind == TURNS, to_us + r(k) * 360.0, across())
            # back inside the band: away from us when too close, toward us when too far, to the middle near a wall
            n_head = np.where(dist < lo, to_us + 180.0 + (r(k) * 2 - 1) * 50.0, n_head)
            n_head = np.where(dist > hi, to_us + (r(k) * 2 - 1) * 50.0, n_head)
            center = own + np.degrees(np.arctan2(v["pos"][1], -v["pos"][0]))
            n_head = np.where(v["wallDist"] < 2.5, center + (r(k) * 2 - 1) * 45.0, n_head)
            flip = r(k) < 0.5
            self.p_strafe[idx] = np.where(new & flip, 3 - self.p_strafe[idx], self.p_strafe[idx])
            jump = np.where(kind == JUMPER, True, (kind == MIXED) & (n_mode == M_RUN) & (r(k) < 0.3))
            self.p_jump[idx] = np.where(new, jump, self.p_jump[idx])
            mode = np.where(new, n_mode, mode)
            timer = np.where(new, np.maximum(n_timer, 1), timer)
            head = np.where(new, n_head, head)
        # its own shot: keeps running right after it
        after = self.p_after[idx] > 0
        mode = np.where(after, M_RUN, mode)

        ground = v["onGround"]
        turn_head = (head - own + 180.0) % 360.0 - 180.0
        run = (mode == M_RUN) | (mode == M_WALK)
        a[:, 4] = np.where(run, nearest(YAW_STEPS, turn_head), nearest(YAW_STEPS, yaw_err * 0.8 + (r(k) - 0.5) * 4))
        a[:, 0] = np.where(run, 1, 0)
        a[:, 2] = (mode == M_RUN).astype(np.int64)
        a[:, 3] = (run & self.p_jump[idx] & ground).astype(np.int64)
        strafe = mode == M_STRAFE
        a[strafe, 1] = self.p_strafe[idx][strafe]
        a[strafe, 0] = np.select([dist < lo, dist > hi], [2, 1], 0)[strafe]
        a[:, 8] = SWORD + 1
        a[:, 7] = 0

        # shield: the shield and person kinds answer a drawn bow, a loading or a loaded crossbow of ours
        threat = v["enemyRangedUse"] | v["enemyLoaded"]
        onset = threat & ~self.p_threat[idx]
        self.p_threat[idx] = threat
        can = (kind == SHIELDER) | (kind == MIXED)
        # p_react: -1 idle, above 0 the reaction counting down, 0 raised. Up 3 s at most, and 1 to 5 decisions more
        # once the threat is gone (our shot, or the bow put away)
        react = self.p_react[idx]
        start = can & onset & (react < 0) & (r(k) < self.p_skill[idx])
        react = np.where(start, 1 + (r(k) * 3).astype(np.int64), react)  # 2 to 6 ticks to react
        counting = react > 0
        react = np.where(counting, react - 1, react)
        hold = np.where(counting & (react == 0), 30, self.p_hold[idx])
        linger = np.where(threat, 2 + (r(k) * 4).astype(np.int64), self.p_linger[idx] - 1)
        up = (react == 0) & (hold > 0) & (linger > 0) & (v["shieldCooldown"] <= 0)
        done = (react == 0) & ~up
        hold = np.where(up, hold - 1, np.where(done, 0, hold))
        react = np.where(done, -1, react)
        self.p_react[idx], self.p_hold[idx], self.p_linger[idx] = react, hold, np.maximum(linger, 0)
        a[up, 7] = 1
        a[up, 2] = 0
        a[up, 4] = nearest(YAW_STEPS, yaw_err[up] + (r(int(up.sum())) - 0.5) * 6)
        a[up & run, 0] = 0
        a[up & run, 1] = self.p_strafe[idx][up & run]

        # its own bow, the person only: draws while strafing (slowed), lets go roughly on target, then runs on
        mixed = kind == MIXED
        drawing = self.p_drawing[idx] & mixed & ~up
        cd = self.p_bow_cd[idx] - 1
        begin = mixed & ~up & ~drawing & (cd <= 0) & (dist > 7) & (dist < 22) & (v["arrows"] > 0)
        drawing |= begin
        holding_bow = v["weapon"] == BOW
        aim_yaw = np.degrees(v["yawErr"])
        let_go = drawing & holding_bow & (v["bowDraw"] >= self.p_goal[idx]) & (np.abs(aim_yaw) < 3.0)
        aiming = drawing & ~let_go
        a[drawing, 8] = BOW + 1
        a[aiming, 7] = 1
        a[let_go, 7] = 0
        a[drawing, 2] = 0
        a[drawing & run, 0] = 0
        a[drawing & run, 1] = self.p_strafe[idx][drawing & run]
        a[drawing, 4] = nearest(YAW_STEPS, aim_yaw[drawing] + (r(int(drawing.sum())) - 0.5) * 3)
        a[drawing, 5] = nearest(PITCH_STEPS, np.degrees(v["pitchErr"][drawing]) + (r(int(drawing.sum())) - 0.5) * 2)
        new_after = np.where(let_go, 4 + (r(k) * 7).astype(np.int64), self.p_after[idx] - 1)
        head = np.where(let_go, across(), head)
        self.p_after[idx] = np.maximum(new_after, 0)
        self.p_bow_cd[idx] = np.where(let_go, 30 + (r(k) * 50).astype(np.int64), np.where(drawing, cd + 1, cd))
        self.p_drawing[idx] = drawing & ~let_go
        self.p_goal[idx] = np.where(let_go, 0.7 + r(k) * 0.3, self.p_goal[idx])

        # up close the person fights like the shield fighter (its own timers, so the moves above are untouched)
        close = mixed & (dist < PERSON_MELEE) & ~up & ~drawing
        if close.any():
            rows = np.flatnonzero(close)
            sub = {key: (tuple(x[rows] for x in val) if isinstance(val, tuple) else val[rows]) for key, val in v.items()}
            self.level = 3
            try:
                a[rows] = self.act(sub, idx[rows])
            finally:
                self.level = PERSON
        self.p_yaw[idx] = own + YAW_STEPS[a[:, 4]]
        self.p_mode[idx], self.p_timer[idx], self.p_head[idx], self.p_fix[idx] = mode, timer, head, fix
        return a

    def regen(self, world, rows, ticks):
        """The healer's health back while it is away (World.step, after the step's ticks): 2 a second at 5 blocks or
        more, after 1 s without a hit, until its budget runs out. rows marks the arenas this brain plays."""
        if not self.heals:
            return
        side = 1
        ok = (rows & (self.mode == 1) & (self.no_heal == 0) & (self.dist >= HEAL_AWAY)
              & (world.health[:, side] > 0) & (world.health[:, 0] > 0))
        if not ok.any():
            return
        room = np.maximum(world.max_health[:, side] - world.health[:, side], 0.0)
        amount = np.where(ok, np.minimum(np.minimum(HEAL_PER_TICK * ticks, self.heal_left), room), 0.0)
        world.health[:, side] += amount
        self.heal_left -= amount

    def archer(self, a, v, idx, yaw_err):
        """Archer at range: keeps 10 to 16 blocks away, strafes, draws the bow to a random power and lets go once roughly
        on target. Never swings, never blocks."""
        k = len(idx)
        r = self.rng.random
        dist = v["dist"]
        a[:, 0] = np.where(dist < 10, 2, np.where(dist > 16, 1, 0))
        a[:, 2] = (a[:, 0] == 1).astype(np.int64)
        t = self.strafe_timer[idx] - 1
        flip = t <= 0
        self.strafe[idx] = np.where(flip, np.where(r(k) < 0.5, 1, 2), self.strafe[idx])
        self.strafe_timer[idx] = np.where(flip, 10 + (r(k) * 30).astype(np.int64), t)
        a[:, 1] = self.strafe[idx]
        a[:, 8] = BOW + 1
        holding = v["weapon"] == BOW
        draw = v["bowDraw"]
        goal = self.draw_goal[idx]
        let_go = holding & (draw >= goal) & (np.abs(yaw_err) < 4)
        a[:, 7] = (holding & (v["arrows"] > 0) & ~let_go).astype(np.int64)
        self.draw_goal[idx] = np.where(let_go, 0.6 + r(k) * 0.4, goal)
        a[:, 6] = 0
        return a

    def runner(self, a, v, idx):
        """Moving target: never attacks, every 1 to 3 s picks a new move: stop, strafe left or right, sprint at you, jump
        in place or back off. Faces you, so "at you" and "back" mean what they say."""
        k = len(idx)
        r = self.rng.random
        t = self.move_timer[idx] - 1
        new = t <= 0
        self.move[idx] = np.where(new, (r(k) * RUNNER_MOVES).astype(np.int64), self.move[idx])
        self.move_timer[idx] = np.where(new, 10 + (r(k) * 20).astype(np.int64), t)
        mv = self.move[idx]
        ground = v["onGround"]
        a[:, 0] = np.select([mv == 3, mv == 5], [1, 2], 0)
        a[:, 1] = np.select([mv == 1, mv == 2], [1, 2], 0)
        a[:, 2] = (mv == 3).astype(np.int64)
        a[:, 3] = ((mv == 4) & ground).astype(np.int64)
        a[:, 6] = 0
        a[:, 7] = 0
        a[:, 8] = AXE + 1
        return a

    def crossbow(self, a, v, idx, rows):
        """Load the crossbow early while it is safe, then fire right after a melee hit or at range.
        Returns the arenas where the crossbow took over this step."""
        step = self.step[idx] + rows
        self.step[idx] = step
        dist = v["dist"]
        safe = (dist > 5) | (v["enemySinceSwing"] > 30)
        loaded = v["crossbowLoaded"]
        charge = v["crossbowCharge"]
        loading = self.loading[idx]
        load = rows & (v["arrows"] > 0) & ~loaded & (loading | ((step < 60) & safe))
        loading = np.where(load, charge < 1, loading)
        self.loading[idx] = loading
        a[load, 8] = CROSSBOW + 1
        a[load, 6] = 0
        a[load, 7] = np.where(charge >= 1, 0, 1)[load]
        holding = v["weapon"] == CROSSBOW
        # the real scripted opponent waits out the target's hurt window (10 ticks) before the combo shot
        combo = (v["sinceMeleeHit"] >= 10) & (v["sinceMeleeHit"] <= 22) & (dist > 2.5)
        at_range = (dist > 6) & (dist < 16)
        shoot = rows & ~load & loaded & (combo | at_range) & (v["longShot"] | ~holding)
        fp = self.fire_pressed[idx]
        press = shoot & holding & v["longShot"] & ~fp
        a[shoot, 8] = CROSSBOW + 1
        a[shoot, 6] = 0
        a[shoot, 7] = press[shoot]
        fp = np.where(shoot, press, fp)
        fp = np.where(rows & ~load & ~shoot, False, fp)
        self.fire_pressed[idx] = fp
        return load | shoot

    def avoid_lava(self, a, v, idx, rows):
        """The real scripted opponent's avoidLava. With pillars only the probes never find a hole, so this changes nothing
        in the current arenas, it is here so lava arenas work the day they come back."""
        ahead = rows & v["lavaAhead"] & (a[:, 0] == 1)
        a[ahead, 0] = 0
        a[ahead, 2] = 0
        a[ahead, 3] = 0
        a[rows & v["lavaBehind"] & (a[:, 0] == 2), 0] = 0
        left = rows & v["lavaLeft"] & (a[:, 1] == 1)
        a[left, 1] = np.where(v["lavaRight"], 0, 2)[left]
        right = rows & v["lavaRight"] & (a[:, 1] == 2)
        a[right, 1] = np.where(v["lavaLeft"], 0, 1)[right]
        strafe = self.strafe[idx]
        change = rows & (a[:, 1] != strafe) & (a[:, 1] != 0)
        self.strafe[idx] = np.where(change, a[:, 1], strafe)
