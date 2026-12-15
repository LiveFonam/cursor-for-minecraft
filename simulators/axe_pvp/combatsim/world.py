"""Many arenas at once: both fighters' state, the bridge's step order, and round resets.

One step does what a real step does for every arena:
  1. pick actions (the caller's, a scripted brain's or the finisher's) and push them through the ping delay
  2. each client acts (bridge/probe_client.js act: keys, look, weapon, swing, shield or crossbow), agent first
  3. the server handles each player's packets in order: weapon switch, attack, item use
  4. 2 ticks: server timers and arrows, then movement, then each client's per tick bookkeeping
  5. the info dict and observations, and a fresh round where one ended

Arrays are (A, 2): column 0 the agent, column 1 the opponent. Where the server and the client can
disagree there are two copies (srv_ for the server), for example the swing charge after a weapon
switch, which the server restarts one tick later than the client.
"""

import math
import os

import numpy as np

from . import arena, combat, habits as habitlib, kits as kitlib, physics, terrain as terrainlib
from . import uhc as uhclib
from .constants import (BASE_RATE, CLOCK_STEPS, OVERTIME_HP, TICKS_PER_SECOND, ROUND_STEPS, THREAT_REACH, RANGED_MOBS, SKELETON_DRAW, SKELETON_FAR, SKELETON_FOLLOW, SKELETON_INTERVAL, SKELETON_NEAR, SKELETON_RADIUS,
                        SKELETON_STRAFE_SCALE, SKELETON_WALK_SCALE, PILLAGER_CHARGE, PILLAGER_RADIUS,
                        PILLAGER_SLOW_SCALE, PILLAGER_WALK_SCALE,
                        AIRDRAG, ARMOR, ARROWS, AXE, BASE_DAMAGE, BOW, EYE, BOW_FULL_TICKS, BOW_MIN_TICKS, BOW_SPEED, CHARGE_TICKS,
                        CROSSBOW, CROSSBOW_CHARGE_TICKS, EV, EVENTS,
                        GRAVITY, GROUND_ARROWS, HALF, IDLE_ACTION, LOOK_STEP, N_ACTIONS, PICKUP_ABOVE, PICKUP_BELOW, PICKUP_REACH_XZ, PLAYER_H, PLAYER_W, PITCH_STEPS, SHOT_MISS_TICKS, ARROW_SLOTS, SPAWN_JITTER_X, SPAWN_JITTER_Z,
                        SPAWN_X, STILL_TICKS, SWORD,
                        TICKS_PER_STEP, TOUGHNESS, WEAPON_NAMES, YAW_STEPS, ZOMBIE_AIR_SCALE, ZOMBIE_ATTACK_TICKS,
                        ZOMBIE_GROUND_SCALE, ZOMBIE_REACH, ZOMBIES, CHASER_RESTART_TICKS, chaser_box,
                        CHASER_STOP, MOB_PUSH, sim_fix, SRV_JUMP, GOAL_CHECK_GAP, TARGET_CHANCE, REPATH_MIN,
                        REPATH_SPREAD, REPATH_FAR, REPATH_VERY_FAR, REPATH_CHANCE, STROLL_CHANCE, STROLL_NO_ACTION,
                        GAD_ATTR_SCALE, REPATH_FAILED)
from .observe import crosshair_side, facing_angle, observation, view
from .opponent import ScriptedBrain

HIST = 4  # ticks of position history kept for what the other client sees
YAW_BYTE = 2 * math.pi / 256  # the server sends look angles as 1/256 of a turn


def js_round(x):
    """Math.round: halves go up."""
    return np.floor(x + 0.5)


class World:
    def __init__(self, arenas, max_steps=ROUND_STEPS, ping=(0, 1), terrain="obstacles", client="vanilla", seed=None,
                 level=0, agent_level=None, finisher=False, kits=None, kit_uneven=kitlib.UNEVEN, kit_floor=0.0, gear_inputs=False,
                 habit_inputs=False, fair_health=False, kind_inputs=False):
        if client != "vanilla":
            # the "mineflayer" mode copied an older bridge (no player knockback, no shield slowdown), nothing used it
            # any more, and the bridge now moves like the vanilla physics here
            raise ValueError("the only client is vanilla, the old mineflayer physics mode was removed")
        self.A = A = int(arenas)
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.damaged = np.zeros(arenas, dtype=bool)  # any damage either way this round (the 60 s no damage timeout)
        self.ping = (int(ping[0]), int(ping[1]))
        # MCSIM_PING: on top of the 100 ms steps above, a per arena and side baseline in ticks drawn each round from
        # MCSIM_PING_TICKS="lo,hi" plus a per tick jitter of 0 to MCSIM_PING_JITTER ticks, delaying each action and
        # ageing the view of the other player by that many ticks
        self.ping_ticks = None
        self.ping_jitter = 0
        if uhclib.feature("PING"):
            lo, hi = (int(v) for v in os.environ.get("MCSIM_PING_TICKS", "0,0").split(",")[:2])
            self.ping_ticks = (lo, hi)
            self.ping_jitter = int(os.environ.get("MCSIM_PING_JITTER", "0"))
        # position history long enough for the oldest view a client can hold
        self.hist = HIST if self.ping_ticks is None else HIST + self.ping_ticks[1] + self.ping_jitter
        self.terrain = terrain
        self.T = 0
        self.arena_col = np.repeat(np.arange(A)[:, None], 2, axis=1)
        z = lambda dt=np.int64: np.zeros((A, 2), dtype=dt)  # noqa: E731

        # Movement
        self.pos = np.zeros((A, 2, 3))
        self.vel = np.zeros((A, 2, 3))
        self.yaw = z(np.float64)
        self.pitch = z(np.float64)
        self.on_ground = z(bool)
        self.jump_ticks = z()
        self.fall_dist = z(np.float64)
        self.c_fwd, self.c_back, self.c_left, self.c_right = z(bool), z(bool), z(bool), z(bool)
        self.c_sprint, self.c_jump, self.c_sneak = z(bool), z(bool), z(bool)

        # Server side
        self.health = z(np.float64)
        self.inv_time = z()
        self.last_hurt = z(np.float64)
        self.using = z()  # 0 nothing, 1 shield, 2 crossbow
        self.use_ticks = z()
        self.srv_shield_cd = z()
        self.srv_weapon = z()
        self.srv_tss = z()
        self.yaw_srv = z(np.float64)
        self.weapon = z()

        # Client side
        self.tss = z()
        self.shield_up = z(bool)
        self.shield_ticks = z()
        self.shield_cd = z()
        self.t_i_hit, self.t_hit_me, self.t_shield_disabled = z(), z(), z()
        self.t_enemy_whiff, self.t_my_block, self.whiff_check = z(), z(), z()
        self.charging = z(bool)
        self.drawing = z(bool)  # the bow
        self.bow_ticks = z()
        self.crossbow_ticks = z()
        self.loaded = z(bool)
        self.arrows = z()
        self.arrows_per_round = ARROWS
        self.end_within = None  # (closest, farthest), each round ends (cutoff) at a random distance in it
        self.end_dist = np.zeros(A)
        self.use_held = z(bool)
        self.shot_timer = np.zeros((A, 2, ARROW_SLOTS), dtype=np.int64)  # one miss timer per arrow in flight
        self.t_melee_hit = z()
        self.combo = z()
        self.hit_since_my_hit = z(bool)
        self.prev_action = np.zeros((A, 2, N_ACTIONS), dtype=np.int64)
        self.second_click = z(bool)
        self.events = np.zeros((A, 2, len(EVENTS)), dtype=np.int64)

        # What each client sees of the other (the bot client's enemy view)
        self.ev_since_swing, self.ev_since_switch = z(), z()
        self.ev_last_weapon = z()
        self.ev_shield_cd, self.ev_shield_ticks = z(), z()
        self.ev_hist = np.zeros((A, 2, 4, 3))
        self.ev_count = z()
        self.ev_vel = np.zeros((A, 2, 3))
        self.lat, self.phase = z(), z()
        self.hist_pos = np.zeros((A, 2, self.hist, 3))
        self.hist_yaw = np.zeros((A, 2, self.hist))
        self.seen_pos = np.zeros((A, 2, 3))
        self.seen_yaw = z(np.float64)

        # Velocity packets on their way to a client, and arrows in flight
        self.kb_timer = z()
        self.kb_vel = np.zeros((A, 2, 3))
        self.arr_alive = np.zeros((A, 2, ARROW_SLOTS), dtype=bool)
        self.arr_crit = np.zeros((A, 2, ARROW_SLOTS), dtype=bool)
        self.arr_pos = np.zeros((A, 2, ARROW_SLOTS, 3))
        self.arr_vel = np.zeros((A, 2, ARROW_SLOTS, 3))
        self.arr_age = np.zeros((A, 2, ARROW_SLOTS), dtype=np.int64)
        self.arr_base = np.full((A, 2, ARROW_SLOTS), 2.0)  # base damage, times the speed at impact, rounded up
        self.arr_pickup = np.ones((A, 2, ARROW_SLOTS), dtype=bool)  # players' arrows can be picked up, mobs' not
        self.arr_bow = np.zeros((A, 2, ARROW_SLOTS), dtype=bool)  # shot from a bow (else a crossbow)
        # Each arrow's own shot: horizontal distance and shooter movement when fired, and the agent's resolved shots
        # this step as (distance, movement, hit). Hits used to go to the oldest arrow in flight
        self.arr_dist = np.zeros((A, 2, ARROW_SLOTS))
        self.arr_move = np.zeros((A, 2, ARROW_SLOTS), dtype=np.int64)
        self.shot_log = [[] for _ in range(A)]
        # side 0's aim when its arrow left this step (observe.shot_aim, set in combat.fire_arrow), else None:
        # [target widths off, degrees off, target heights off, 1 when a raised shield or a pillar stops the shot]
        self.shot_aim = [None] * A
        # Arrows lying in the arena that a player can pick up (combat.land_arrows, pick_up_arrows)
        self.gr_pos = np.zeros((A, GROUND_ARROWS, 3))
        self.gr_alive = np.zeros((A, GROUND_ARROWS), dtype=bool)
        self.gr_shake = np.zeros((A, GROUND_ARROWS), dtype=np.int64)
        self.gr_age = np.zeros((A, GROUND_ARROWS), dtype=np.int64)  # ticks since it landed
        self.gr_owner = np.zeros((A, GROUND_ARROWS), dtype=np.int64)  # who shot it
        self.gr_next = np.zeros(A, dtype=np.int64)

        # Arenas
        self.grid = np.repeat(arena.EMPTY[None], A, axis=0)
        self.pil = np.zeros((A, arena.MAX_PILLARS, 6))
        self.pil_ok = np.zeros((A, arena.MAX_PILLARS), dtype=bool)
        # Blocks in 3D, fluids, fire, fall damage and terrain beyond the flat floor (combatsim/terrain.py), off
        # unless MCSIM_TERRAIN=1. It grows the box list above so placed blocks and steps block rays like pillars
        self.terrain3d = None
        self.steps = np.zeros(A, dtype=np.int64)
        # Decision rates (decisions a second, constants.BASE_RATE is 10). The world steps on self.rate's schedule, and
        # each side of each arena decides on its own (rates), holding its keys between its decisions: a 10 a second
        # side in a 20 a second world acts every other step. Round rules and the time input count ticks
        self.rate = BASE_RATE
        self.rates = np.full((A, 2), BASE_RATE, dtype=np.int64)
        self.ticks = np.zeros(A, dtype=np.int64)  # ticks since the round started
        self.decisions = z()  # each side's decisions this round, for its ping queue
        # where a ping is not a whole number of a side's decisions (100 ms is 1.5 at 15 a second), each round rounds it
        # down or up at random so the mean stays the same. A separate generator, so the arenas draw what they always did
        self.delay_rng = np.random.default_rng(None if seed is None else seed + 1)
        self.delay_u = np.zeros((A, 2))
        self.step_ticks = TICKS_PER_STEP  # ticks in the last step
        self.enemy_still = np.zeros(A, dtype=np.int64)
        self.max_enemy_still = np.zeros(A, dtype=np.int64)
        self.finishing = np.zeros(A, dtype=bool)
        self.last_hp = np.zeros(A)
        self.last_enemy_hp = np.zeros(A)
        self.prev_enemy_hp = np.zeros(A)  # the enemy's health a step ago, for the health it wins back
        self.delay = z()
        self.delay_ticks = z(np.int64)  # the MCSIM_PING baseline of the round, in ticks
        # ping is in 100 ms steps, a 20 a second side waits twice as many of its own decisions
        depth = 2 * self.ping[1] + 1
        if self.ping_ticks is not None:
            depth = max(depth, self.ping_ticks[1] + self.ping_jitter + 2)  # a 20 a second side waits a decision a tick
        self.qbuf = np.zeros((A, 2, depth, N_ACTIONS), dtype=np.int64)
        self.chosen = np.tile(IDLE_ACTION, (A, 1))

        self.agent_level = agent_level
        self.finisher = finisher
        self.brain = ScriptedBrain(A, level, self.rng)
        self.agent_brain = ScriptedBrain(A, agent_level, self.rng) if agent_level is not None else None
        self.finisher_brain = ScriptedBrain(A, 3, self.rng)
        self.view = None
        self.bench = None
        self.bench_look = np.full((A, 2), np.nan)
        self.bench_attack = np.zeros(A, dtype=bool)

        # Zombie tests: the opponent column can be a zombie instead of a player (set_mob)
        self.mob = None
        self.is_mob = z(bool)
        self.armor_points = np.full((A, 2), ARMOR)
        self.armor_toughness = np.full((A, 2), TOUGHNESS)
        self.protection = np.zeros((A, 2))
        self.max_health = np.full((A, 2), 20.0)
        self.ground_scale = np.ones((A, 2))
        # The item use slowdown (input times 0.2) comes from the bridge's prismarine-physics patch, which reads
        # bot.probeUsingItem, so only bot clients get it.
        self.item_slow = np.ones((A, 2), dtype=bool)
        self.air_scale = np.ones((A, 2))
        self.mob_damage = 0.0
        self.mob_cd = np.zeros(A, dtype=np.int64)
        # The vanilla box reach and the goal restart hit for zombie apex and Gad, off unless MCSIM_CHASER_BOX is 1
        self.chaser_box = chaser_box()
        self.mob_restart = np.full(A, 10 ** 6, dtype=np.int64)
        self.mob_walking = np.zeros(A, dtype=bool)
        # The source read fixes (constants.sim_fix), each off unless its variable is set
        self.chaser_close = sim_fix("CHASER_CLOSE")
        self.chaser_goal = sim_fix("CHASER_GOAL")
        self.srv_velocity = sim_fix("SRV_VELOCITY")
        self.goal_on = np.ones(A, dtype=bool)
        self.goal_check = np.zeros(A, dtype=np.int64)  # ticks since canUse last ran
        self.mob_clock = 0
        self.srv_vel = np.zeros((A, 2, 3))  # the server's copy of each player's velocity (MCSIM_SRV_VELOCITY)
        # Fixes (constants.py, docs/sim-ledger.md), each off unless its variable or MCSIM_SIM_V2 is 1
        self.kb_server = sim_fix("KB_SERVER")  # knockback from the server's copy, sent after its travel, 1 to 2 ticks late
        self.chaser_ai = sim_fix("CHASER_AI")  # the vanilla goal cycle below (zombie_tick_ai)
        self.player_fix = sim_fix("PLAYER_FIX")  # no attacker slowdown, switch reset at the packet, no 0 tick view lag
        self.arrow_margin = sim_fix("ARROW_MARGIN")  # the arrow hit margin grows from 0 to 0.3 over its first 9 ticks
        if self.chaser_ai:
            self.chaser_close = True  # the 0.45 waypoint rule is part of the goal cycle
        # Later fixes (constants.py), each off unless its variable is 1
        self.gad_attr = sim_fix("GAD_ATTR")  # Gad's speed through the bridge's attribute, 3.37 not 3.57
        self.tracker_dirty = sim_fix("TRACKER_DIRTY")  # a mob's position sent at once on a data change or a knock
        self.chaser_air = sim_fix("CHASER_AIR")  # no path work in the air (GroundPathNavigation.canUpdatePath)
        self.tracker_hold = sim_fix("TRACKER_HOLD")
        self.seen_t = np.full((A, 2), -(1 << 40), dtype=np.int64)  # the tick of the position each client holds
        self.mob_dirty = np.zeros(A, dtype=bool)  # the tracker sends the mob's position at the next tick's start
        self.target_on = np.zeros(A, dtype=bool)  # NearestAttackableTargetGoal found us
        self.has_path = np.zeros(A, dtype=bool)
        self.path_done = np.zeros(A, dtype=bool)
        self.path_goal = np.zeros((A, 2))  # the last node's centre (x, z)
        self.path_block = np.zeros((A, 2))  # the block the path was made for
        self.pathed = np.full((A, 2), np.nan)  # our position at the last path recalculation (none yet is NaN)
        self.repath_t = np.zeros(A, dtype=np.int64)
        self.stroll = np.full((A, 2), np.nan)  # a random stroll's spot while the attack goal is off
        self.no_action = np.zeros(A, dtype=np.int64)  # Mob.noActionTime, ticks since the mob was last hurt
        self.mob_hp_prev = np.zeros(A)
        self.mob_side = np.ones(A, dtype=np.int64)
        self.mob_stuck = np.zeros(A, dtype=np.int64)
        self.mob_repath = np.zeros(A, dtype=np.int64)
        self.mob_pathed = np.zeros((A, 2))
        self.mob_goal = np.zeros((A, 2))
        # Ranged mobs (ranged_mob_tick): sight time, skeleton strafing and bow, pillager crossbow state
        self.mob_see = np.zeros(A, dtype=np.int64)
        self.mob_saw = np.zeros(A, dtype=bool)
        self.mob_strafe_t = np.full(A, -1, dtype=np.int64)
        self.mob_cw = np.zeros(A, dtype=bool)
        self.mob_back = np.zeros(A, dtype=bool)
        self.mob_drawing = np.zeros(A, dtype=bool)
        self.mob_draw_t = np.zeros(A, dtype=np.int64)
        self.mob_attack_t = np.full(A, -1, dtype=np.int64)
        self.mob_state = np.zeros(A, dtype=np.int64)  # pillager: 0 uncharged, 1 charging, 2 charged, 3 ready
        self.mob_charge_t = np.zeros(A, dtype=np.int64)
        self.mob_delay = np.zeros(A, dtype=np.int64)
        self.force_end = np.zeros(A, dtype=bool)

        # Random kits and gear inputs, both off by default. With kits off every fighter has the full axe kit below and
        # nothing here changes a step. A separate generator, so the arenas draw what they always did
        self.kits = None if kits is None else kitlib.kit_list(kits)
        self.kit_uneven = kit_uneven
        self.kit_floor = float(kit_floor or 0.0)  # share of rounds with the axe kit on both sides
        if self.kit_floor and self.kits is not None:
            kitlib.check_floor(self.kits, self.kit_floor)
        self.gear_inputs = bool(gear_inputs) or self.kits is not None
        self.kit_rng = np.random.default_rng(None if seed is None else seed + 2)
        self.kit_id = np.full((A, 2), -1, dtype=np.int64)  # index into self.kits, -1 without kits
        self.has_slot = np.ones((A, 2, 4), dtype=bool)  # axe, sword, crossbow, bow
        self.has_shield = np.ones((A, 2), dtype=bool)
        self.slot_damage = np.tile(BASE_DAMAGE, (A, 2, 1))
        self.slot_charge = np.tile(CHARGE_TICKS, (A, 2, 1))
        self.slot_tier = np.tile(np.array([1.0, 1.0, 0.0, 0.0]), (A, 2, 1))
        self.armor_tier = np.ones((A, 2, 4))
        # a weapon lying on the ground near each spawn (the empty hands kit), the one near side s's spawn in column s
        self.gw_pos = np.zeros((A, 2, 3))
        self.gw_alive = np.zeros((A, 2), dtype=bool)
        # Enemy habit counters as inputs (A4 slice 2, habits.py), off by default. Off, they are never updated or read
        self.habit_inputs = bool(habit_inputs)
        # The enemy kind input, off by default
        self.kind_inputs = bool(kind_inputs)
        self.habits = habitlib.Habits(A)
        # Fair health: the enemyHp input becomes each side's own estimate of the other's health, kept the way a player
        # keeps it in their head (combat.py estimate_hit), never read from self.health.
        # Off, nothing here is updated or read. Column s holds side s's estimate of side 1 - s, with the pre armor
        # amount of its last hit that took and its own count of the enemy's hurt window (20 ticks from a full hit)
        self.fair_health = bool(fair_health)
        self.enemy_est = np.full((A, 2), 20.0)
        self.est_last = np.zeros((A, 2))
        self.est_win = np.zeros((A, 2), dtype=np.int64)
        self.collide_z = physics.collide_z_fix()  # MCSIM_COLLIDE_Z
        self.wall_corr = physics.wall_correction()  # MCSIM_WALL_CORRECTION
        # The correction is ServerGamePacketListenerImpl.internalTeleport, whose teleportSetPosition sets the copy's
        # deltaMovement to Vec3.ZERO after handleMovePlayer already ran jumpFromGround, so a corrected tick leaves the
        # server copy still (MCSIM_CORRECT_COPY, off by default)
        self.correct_copy = sim_fix("CORRECT_COPY")
        self.corrected = np.zeros((A, 2), dtype=bool)  # players the correction sent back this tick
        # The client's shield count and the enemy estimate carry across a reset for a survivor, as the bot client does
        # under the bridge's MCSIM_SHIELD_CARRY (MCSIM_SIM_SHIELD_CARRY, off by default)
        self.shield_carry = sim_fix("SIM_SHIELD_CARRY")
        if terrainlib.on():
            self.terrain3d = terrainlib.Terrain(self)
        # UHC mechanics (combatsim/uhc.py, uhc_items.py, enchant.py), off unless one of their flags is 1. Eating or
        # drinking slows the inputs like a raised shield (use_slow), the module sets it
        self.use_slow = np.zeros((A, 2), dtype=bool)
        self.uhc = uhclib.Uhc(self) if uhclib.on() else None

    # Rounds

    def reset(self, idx):
        """The real side for the arenas in idx: fresh pillars, kit, spawn spots facing each other."""
        idx = np.asarray(idx, dtype=np.int64)
        n = len(idx)
        if n == 0:
            return
        rng = self.rng
        for a in idx:
            arena.lay_out(self.grid[a], self.pil[a], self.pil_ok[a], arena.make_pillars(rng, self.terrain))
        if self.terrain3d is not None:
            self.terrain3d.reset(idx)
        side = np.where(rng.random(n) < 0.5, 1.0, -1.0)
        spot = np.stack([side * SPAWN_X, -side * SPAWN_X], axis=1)
        pos = np.zeros((n, 2, 3))
        pos[..., 0] = np.round(spot + (rng.random((n, 2)) * 2 - 1) * SPAWN_JITTER_X, 2)
        pos[..., 1] = 100.0
        pos[..., 2] = np.round((rng.random((n, 2)) * 2 - 1) * SPAWN_JITTER_Z, 2)
        yaw = np.where(spot > 0, math.pi / 2, 3 * math.pi / 2)
        dead = self.health[idx] <= 0

        self.pos[idx] = pos
        # The round starts 4 ticks after the teleport, standing on the floor
        vel = np.zeros((n, 2, 3))
        vel[..., 1] = -GRAVITY * AIRDRAG
        self.vel[idx] = vel
        self.yaw[idx] = yaw
        self.yaw_srv[idx] = yaw
        self.pitch[idx] = 0.0
        self.on_ground[idx] = True
        self.jump_ticks[idx] = 0
        self.fall_dist[idx] = 0.0
        for c in (self.c_fwd, self.c_back, self.c_left, self.c_right, self.c_sprint, self.c_jump, self.c_sneak):
            c[idx] = False

        self.health[idx] = self.max_health[idx]
        if self.fair_health:
            # the enemy's full health is known from its kind (20 for every player), not read from its health
            self.enemy_est[idx] = self.max_health[idx][:, ::-1]
            self.est_last[idx] = 0.0
            self.est_win[idx] = 0
        self.inv_time[idx] = 0
        self.last_hurt[idx] = 0.0
        self.using[idx] = 0
        self.use_ticks[idx] = 0
        self.use_slow[idx] = False
        if self.uhc is not None:
            self.uhc.reset(idx)
        # Item cooldowns survive /clear, so a survivor whose shield was disabled near the end of the round still has it
        # on the server, while its client forgets (the bot client's reset sets it to 0)
        self.srv_shield_cd[idx] = np.where(dead, 0, np.maximum(self.srv_shield_cd[idx] - 4, 0))
        self.weapon[idx] = 0
        self.srv_weapon[idx] = 0
        self.srv_tss[idx] = 100

        self.tss[idx] = 100
        self.shield_up[idx] = False
        self.shield_ticks[idx] = 0
        if self.shield_carry:
            # MCSIM_SIM_SHIELD_CARRY: the client keeps counting its own cooldown down through the reset like the server
            # above (bridge/probe_client.js reset under MCSIM_SHIELD_CARRY), a death clears it
            self.shield_cd[idx] = np.where(dead, 0, np.maximum(self.shield_cd[idx] - 4, 0))
        else:
            self.shield_cd[idx] = 0
        for t in (self.t_i_hit, self.t_hit_me, self.t_shield_disabled, self.t_enemy_whiff, self.t_my_block,
                  self.t_melee_hit):
            t[idx] = 100
        self.whiff_check[idx] = 0
        self.charging[idx] = False
        self.drawing[idx] = False
        self.bow_ticks[idx] = 0
        self.crossbow_ticks[idx] = 0
        self.loaded[idx] = False
        self.arrows[idx] = self.arrows_per_round
        if self.end_within:
            # a cutoff the bot can not see: waiting for a point blank shot often means no shot at all
            self.end_dist[idx] = self.rng.uniform(*self.end_within, size=len(np.atleast_1d(self.end_dist[idx])))
        if self.kits is not None:
            self.give_kits(idx)
        self.use_held[idx] = False
        self.shot_timer[idx] = 0
        self.combo[idx] = 0
        self.hit_since_my_hit[idx] = True
        self.prev_action[idx] = IDLE_ACTION
        self.second_click[idx] = False
        self.events[idx] = 0

        self.ev_since_swing[idx] = 100
        self.ev_since_switch[idx] = 100
        self.ev_last_weapon[idx] = -1
        if self.shield_carry:
            # the estimate of the enemy's cooldown stays unless that enemy died (enemy view.reset under the flag)
            self.ev_shield_cd[idx] = np.where(dead[:, ::-1], 0, np.maximum(self.ev_shield_cd[idx] - 4, 0))
        else:
            self.ev_shield_cd[idx] = 0
        self.ev_shield_ticks[idx] = 0
        self.ev_count[idx] = 0
        self.ev_vel[idx] = 0.0
        self.habits.reset(idx)
        # Network timing of the other player's position, new every round
        self.lat[idx] = rng.integers(0, 2, (n, 2))
        self.phase[idx] = rng.integers(0, 2, (n, 2))
        self.hist_pos[idx] = pos[:, :, None, :]
        self.seen_t[idx] = -(1 << 40)  # the history was refilled, any slot of it is the new round's spawn
        self.hist_yaw[idx] = yaw[:, :, None]
        self.seen_pos[idx] = pos[:, ::-1]
        self.seen_yaw[idx] = self.quantize_yaw(yaw[:, ::-1])

        self.kb_timer[idx] = -1
        self.srv_vel[idx] = 0.0
        self.goal_on[idx] = True
        self.goal_check[idx] = 0
        self.mob_dirty[idx] = False
        if self.chaser_ai:
            # the goal cycle: no target yet, the first canUse was consumed at the mob's first tick, no path
            self.goal_on[idx] = False
            self.target_on[idx] = False
            self.has_path[idx] = False
            self.path_done[idx] = False
            self.pathed[idx] = np.nan
            self.repath_t[idx] = 0
            self.stroll[idx] = np.nan
            self.no_action[idx] = 0
            self.mob_hp_prev[idx] = self.max_health[idx, 1]
        self.arr_alive[idx] = False
        self.gr_alive[idx] = False

        if self.mob == "gad":
            self.gad_rounds = getattr(self, "gad_rounds", 0) + n  # Gad speeds up over rounds
        self.steps[idx] = 0
        self.ticks[idx] = 0
        self.decisions[idx] = 0
        self.delay_u[idx] = self.delay_rng.random((n, 2))
        self.damaged[idx] = False
        self.enemy_still[idx] = 0
        self.max_enemy_still[idx] = 0
        self.finishing[idx] = False
        self.last_hp[idx] = self.max_health[idx, 0]
        self.last_enemy_hp[idx] = self.max_health[idx, 1]
        self.prev_enemy_hp[idx] = self.max_health[idx, 1]
        self.delay[idx] = rng.integers(self.ping[0], self.ping[1] + 1, (n, 2))
        if self.ping_ticks is not None:
            self.delay_ticks[idx] = self.delay_rng.integers(self.ping_ticks[0], self.ping_ticks[1] + 1, (n, 2))
        self.qbuf[idx] = 0
        self.chosen[idx] = IDLE_ACTION
        self.brain.reset(idx)
        if self.agent_brain is not None:
            self.agent_brain.reset(idx)
        self.mob_cd[idx] = 0
        self.mob_restart[idx] = 10 ** 6
        self.mob_walking[idx] = False
        self.mob_side[idx] = np.where(rng.random(n) < 0.5, 1, -1)
        self.mob_stuck[idx] = 0
        self.mob_repath[idx] = 0
        self.mob_pathed[idx] = 1e9
        self.mob_goal[idx] = pos[:, 1][:, [0, 2]]
        for arr, value in ((self.mob_see, 0), (self.mob_saw, False), (self.mob_strafe_t, -1), (self.mob_cw, False),
                           (self.mob_back, False), (self.mob_drawing, False), (self.mob_draw_t, 0),
                           (self.mob_attack_t, -1), (self.mob_state, 0), (self.mob_charge_t, 0), (self.mob_delay, 0)):
            arr[idx] = value
        self.mob_cw[idx] = rng.random(n) < 0.5
        self.force_end[idx] = False

    def give_kits(self, idx):
        """Draws this round's kit for each side (kits.py) and hands it out: weapon slots, shield, arrows, armor, the
        first weapon in hand, and a wooden axe on the ground for the empty hands kit. A zombie or ranged mob keeps its own
        gear (set_mob), only the agent side gets a kit then."""
        n = len(idx)
        draws = kitlib.draw_kits(self.kit_rng, self.kits, n, self.kit_uneven, self.kit_floor)
        self.kit_id[idx] = draws
        self.gw_alive[idx] = False
        for j, a in enumerate(idx):
            for s in (0, 1):
                if s == 1 and self.mob:
                    self.kit_id[a, 1] = -1
                    self.has_slot[a, 1] = True
                    self.has_shield[a, 1] = False
                    self.slot_damage[a, 1] = BASE_DAMAGE
                    self.slot_charge[a, 1] = CHARGE_TICKS
                    self.slot_tier[a, 1] = (1.0, 1.0, 0.0, 0.0)
                    self.armor_tier[a, 1] = min(self.armor_points[a, 1] / 20.0, 1.0)
                    continue
                kit = kitlib.KITS[self.kits[draws[j, s]]]
                has, dmg, charge, tier = kitlib.slot_stats(kit)
                self.has_slot[a, s] = has
                self.slot_damage[a, s] = dmg
                self.slot_charge[a, s] = charge
                self.slot_tier[a, s] = tier
                self.has_shield[a, s] = bool(kit.get("shield"))
                self.arrows[a, s] = kit.get("arrows", 0)
                _, points, tough, tiers = kitlib.armor_of(kit)
                self.armor_points[a, s] = points
                self.armor_toughness[a, s] = tough
                self.armor_tier[a, s] = tiers
                first = kitlib.first_slot(has)
                self.weapon[a, s] = first
                self.srv_weapon[a, s] = first
                if kit.get("ground_axe"):
                    self.gw_pos[a, s] = self.ground_spot(a, self.pos[a, s])
                    self.gw_alive[a, s] = True

    def ground_spot(self, a, spawn):
        """Where the wooden axe lies for a fighter spawning at `spawn`: 4 to 7 blocks toward the middle and up to 3
        sideways, on a floor block (pillars are kept off the 2.5 blocks around each spawn column, so 2 blocks toward the
        middle is always clear)."""
        rng = self.kit_rng
        toward = -np.sign(spawn[0]) or 1.0
        for _ in range(10):
            x = spawn[0] + toward * rng.uniform(*kitlib.GROUND_TOWARD_MIDDLE)
            z = np.clip(spawn[2] + rng.uniform(-kitlib.GROUND_SIDEWAYS, kitlib.GROUND_SIDEWAYS), -HALF + 1, HALF - 1)
            if arena.cells(self.grid, a, np.array(x), np.array(z)) == 0:
                return np.array([x, 100.0, z])
        return np.array([spawn[0] + toward * 2.0, 100.0, spawn[2]])

    def pick_up_weapons(self):
        """A fighter without an axe that walks over a wooden axe on the ground picks it up (the vanilla item pickup
        box, as for arrows), into its axe slot. Who checks first alternates every tick, as for arrows."""
        order = (0, 1) if self.T % 2 == 0 else (1, 0)
        for s in order:
            if s == 1 and self.mob:
                continue
            d = self.gw_pos - self.pos[:, s, None, :]
            near = (self.gw_alive & (np.abs(d[..., 0]) <= PICKUP_REACH_XZ) & (np.abs(d[..., 2]) <= PICKUP_REACH_XZ)
                    & (d[..., 1] >= -PICKUP_BELOW) & (d[..., 1] <= PLAYER_H + PICKUP_ABOVE)
                    & (self.health[:, s, None] > 0) & ~self.has_slot[:, s, AXE, None])
            if not near.any():
                continue
            # one axe each, the first one in reach
            k = np.argmax(near, axis=1)
            got = near.any(axis=1)
            rows = np.flatnonzero(got)
            self.gw_alive[rows, k[rows]] = False
            dmg, charge = kitlib.MELEE[("axe", kitlib.GROUND_AXE)]
            self.has_slot[rows, s, AXE] = True
            self.slot_damage[rows, s, AXE] = dmg
            self.slot_charge[rows, s, AXE] = charge
            self.slot_tier[rows, s, AXE] = kitlib.TIERS[kitlib.GROUND_AXE]
            # held right away when the hand was on the empty axe slot, which the other player sees
            shown = got & (self.weapon[:, s] == AXE)
            if shown.any():
                combat.equip_event(self, s, shown)

    def reset_all(self):
        self.health[:] = 0.0
        self.srv_shield_cd[:] = 0
        self.reset(np.arange(self.A))
        return self.observe_all()

    def stop_everything(self):
        """bridge/probe_client.js stopEverything for every bot: keys up, shield down, crossbow charge dropped."""
        for c in (self.c_fwd, self.c_back, self.c_left, self.c_right, self.c_sprint, self.c_jump, self.c_sneak):
            c[:] = False
        self.using[self.shield_up | self.charging | self.drawing] = 0
        self.shield_up[:] = False
        self.charging[:] = False
        self.drawing[:] = False
        self.second_click[:] = False

    def set_brain(self, level):
        """A real opponent switch makes a new scripted brain for every arena."""
        self.brain = ScriptedBrain(self.A, level, self.rng)
        self.bench = None
        self.item_slow[:, 1] = True

    def set_mob(self, kind):
        """Makes the opponent in every arena a zombie ("basic" or "plus", see constants.ZOMBIES), or a
        player again with None. Like the bridge, rounds under way end as aborted when this changes."""
        if kind != self.mob:
            self.force_end[:] = True
        self.mob = kind
        self.is_mob[:, 1] = kind is not None
        z = ZOMBIES.get(kind) or RANGED_MOBS.get(kind) or dict(armor=ARMOR, toughness=TOUGHNESS, protection=0, health=20.0)
        z = {"armor": 0.0, "toughness": 0.0, "protection": 0, **z}  # skeletons and pillagers wear nothing
        self.armor_points[:, 1] = z["armor"]
        self.armor_toughness[:, 1] = z["toughness"]
        self.protection[:, 1] = z["protection"]
        self.max_health[:, 1] = z["health"]
        speed = z.get("speed", 1.0)
        if kind == "gad" and self.gad_attr:
            speed *= GAD_ATTR_SCALE  # MCSIM_GAD_ATTR: the bridge's attribute, squared (gad_speed does the same)
        # a mob's forward input is its speed attribute as is, a player's key input is scaled 0.98 (physics.move), so
        # with MCSIM_CHASER_AI the mob's scale undoes that factor (ledger row 9)
        unscale = 1.0 / 0.98 if (kind and self.chaser_ai) else 1.0
        self.ground_scale[:, 1] = ZOMBIE_GROUND_SCALE * speed * unscale if kind else 1.0
        self.air_scale[:, 1] = ZOMBIE_AIR_SCALE * speed ** 0.5 * unscale if kind else 1.0
        self.mob_damage = z.get("damage", 0.0)
        self.boosted = False  # a player opponent again, any boost (boost_opponent) is gone
        self.mob_reach = z.get("reach")  # a player's reach for zombie apex, None for the vanilla attack box

    def boost_opponent(self, protection, strength, health):
        """The memory bots (opponent.MEMORY_BOOST): the player opponent gets Protection on its armor, hits harder by
        `strength` times and has `health`. Undone by the next set_mob."""
        self.protection[:, 1] = protection
        self.max_health[:, 1] = health
        self.strength = np.ones((self.A, 2))
        self.strength[:, 1] = strength
        self.boosted = True

    # One step

    def step(self, actions, opp_actions=None):
        """actions (A, N_ACTIONS) for the agent. opp_actions is None (scripted opponents) or a list with an action or None
        per arena (None falls back to the scripted brain, like the real side)."""
        A = self.A
        v = self.view
        n_ticks, decide = self.plan()
        chosen = np.asarray(actions, dtype=np.int64).reshape(A, N_ACTIONS).copy()
        if self.agent_brain is not None:
            chosen = self.agent_brain.act(side(v, 0), np.arange(A))
            self.finishing[:] = False
        else:
            self.finishing = self.finisher & (self.enemy_still >= STILL_TICKS)
            if self.finishing.any():
                f = np.flatnonzero(self.finishing)
                chosen[f] = self.finisher_brain.act(side(v, 0, f), f)
        self.chosen = np.where(decide[:, :1], chosen, self.chosen)  # a side holding keeps its last action

        opp = np.tile(IDLE_ACTION, (A, 1))
        scripted = np.ones(A, dtype=bool)
        if opp_actions is not None:
            for i, act in enumerate(opp_actions):
                if act is not None:
                    opp[i] = np.asarray(act, dtype=np.int64)
                    scripted[i] = False
        bench_ticks = self.bench is not None
        if self.mob or bench_ticks:
            # The zombie moves and attacks on its own every server tick (zombie_tick)
            pass
        elif (scripted & decide[:, 1]).any():
            # the scripted brains decide 10 times a second (their timers count their own decisions)
            s_idx = np.flatnonzero(scripted & decide[:, 1])
            opp[s_idx] = self.brain.act(side(v, 1, s_idx), s_idx)

        acts = [self.delayed(0, chosen, decide[:, 0]), self.delayed(1, opp, decide[:, 1])]
        if bench_ticks:
            self.server_packets(0, self.client_act_some(0, acts[0], decide[:, 0]))
        else:
            packets = [self.client_act_some(0, acts[0], decide[:, 0]), self.client_act_some(1, acts[1], decide[:, 1])]
            for s in (0, 1):
                self.server_packets(s, packets[s])
        for _ in range(n_ticks):
            if bench_ticks:
                self.server_packets(1, self.client_act(1, self.brain.act_tick()))
            self.tick()
        if getattr(self.brain, "heals", False) and not self.mob and not bench_ticks:
            # the healer wins health back while it is away, only where the scripted brain plays
            self.brain.regen(self, scripted, n_ticks)
        self.steps += 1
        self.ticks += n_ticks
        self.decisions += decide
        self.step_ticks = n_ticks
        return self.finish_step()

    def plan(self):
        """The next step: its length in ticks (the world's schedule at self.rate, 2 ticks at 10 a second, 1 at 20,
        2, 1 and 1 at 15) and which sides decide in it, (A, 2): a side decides when one of its own decision ticks
        falls inside the step. Decision k of a rate R schedule is at tick ceil(k * 20 / R) of the world clock, so
        every 10 a second tick is also a 15 and a 20 a second one, and slower sides are exact in a faster world."""
        T, F = self.T, TICKS_PER_SECOND
        k = T * self.rate // F + 1
        n_ticks = -(-k * F // self.rate) - T
        k_side = -(-T * self.rates // F)  # each side's first decision from tick T on
        first = -(-k_side * F // self.rates)  # and its tick
        return n_ticks, first < T + n_ticks

    def delayed(self, s, action, decide):
        """Simulated ping: the action chosen `delay` steps ago, idle before that (the real ping delay). The delay is in 100
        ms steps, so a side deciding R times a second waits delay * R / 10 of its own decisions, rounded down or up per
        round (delay_u) where that is not whole."""
        D = self.qbuf.shape[2]
        t = self.decisions[:, s]
        ar = np.arange(self.A)
        self.qbuf[ar[decide], s, t[decide] % D] = action[decide]
        # in twentieths of a decision: a 100 ms step is 2 ticks, a tick of MCSIM_PING is rate over 20 decisions
        x = 2 * self.delay[:, s] * self.rates[:, s]
        if self.ping_ticks is not None:
            jitter = self.delay_rng.integers(0, self.ping_jitter + 1, self.A) if self.ping_jitter else 0
            x = x + (self.delay_ticks[:, s] + jitter) * self.rates[:, s]
        if s == 1 and self.bench is not None:
            x = np.zeros_like(x)
        d = x // (2 * BASE_RATE) + (self.delay_u[:, s] < (x % (2 * BASE_RATE)) / (2 * BASE_RATE))
        out = self.qbuf[ar, s, (t - d) % D]
        return np.where((t >= d)[:, None], out, IDLE_ACTION)

    # Everything client_act changes on the client, put back for a side that holds this step
    HELD = ("c_fwd", "c_back", "c_left", "c_right", "c_sprint", "c_jump", "c_sneak", "yaw", "pitch", "weapon", "tss",
            "srv_tss", "charging", "drawing", "shield_up", "second_click", "loaded", "crossbow_ticks", "use_held", "arrows",
            "bow_ticks", "prev_action", "t_melee_hit", "events")

    def client_act_some(self, s, a, decide):
        """client_act for the arenas where side s decides this step. Where it holds, nothing changes on its client
        (keys stay down, no turn, click or switch) and no packet goes out, as between two 10 a second decisions."""
        if decide.all():
            return self.client_act(s, a)
        hold = ~decide
        saved = {k: getattr(self, k)[hold, s].copy() for k in self.HELD}
        p = self.client_act(s, a)
        for k, val in saved.items():
            getattr(self, k)[hold, s] = val
        for val in list(p.values()) + list((p["attack"] or {}).values()):
            if isinstance(val, np.ndarray) and val.dtype == bool:
                val[hold] = False
        return p

    def client_act(self, s, a):
        """bridge/probe_client.js act() for side s in every arena. Changes only what the client knows, and returns the
        packets the server will handle."""
        fb, lr, sprint, jump, yi, pi_, attack, use, slot, sneak, _ = (a[:, k] for k in range(N_ACTIONS))
        prev = self.prev_action[:, s]
        ev = self.events[:, s]
        ev[:, EV["toggles"]] += (prev[:, 0] != fb).astype(np.int64) + (prev[:, 1] != lr)
        ev[:, EV["jump_resets"]] += (jump == 1) & self.on_ground[:, s] & (self.t_hit_me[:, s] <= 3)
        self.c_fwd[:, s] = fb == 1
        self.c_back[:, s] = fb == 2
        self.c_left[:, s] = lr == 1
        self.c_right[:, s] = lr == 2
        self.c_sprint[:, s] = (sprint == 1) & (fb == 1)
        self.c_jump[:, s] = jump == 1
        self.c_sneak[:, s] = sneak == 1

        # Look, rounded to mouse steps like bot.look
        yaw, pitch = self.yaw[:, s], self.pitch[:, s]
        ty = yaw + np.radians(YAW_STEPS[yi])
        tp = np.clip(pitch + np.radians(PITCH_STEPS[pi_]), -math.pi / 2, math.pi / 2)
        bench = s == 1 and self.bench is not None
        if bench:
            turn = ~np.isnan(self.bench_look[:, 0])
            ty = np.where(turn, yaw + np.arctan2(np.sin(self.bench_look[:, 0] - yaw), np.cos(self.bench_look[:, 0] - yaw)), ty)
            tp = np.where(turn, self.bench_look[:, 1], tp)
        self.yaw[:, s] = yaw + js_round((ty - yaw) / LOOK_STEP) * LOOK_STEP
        self.pitch[:, s] = pitch + js_round((tp - pitch) / LOOK_STEP) * LOOK_STEP

        # Weapon switch: restarts the swing charge and drops a crossbow charge or a bow draw
        want = slot - 1
        switch = (slot > 0) & (self.weapon[:, s] != want)
        if self.kits is not None:
            # an empty slot can not be selected (the action mask hides it, scripted bots and copies are held here)
            switch &= self.has_slot[np.arange(self.A), s, np.clip(want, 0, 3)]
        cancel = switch & (self.charging[:, s] | self.drawing[:, s])
        self.charging[:, s] &= ~cancel
        self.drawing[:, s] &= ~cancel
        self.weapon[:, s] = np.where(switch, want, self.weapon[:, s])
        self.tss[:, s] = np.where(switch, 0, self.tss[:, s])

        # Swing first (only with the shield down), then the shield or crossbow
        do = (attack > 0) & (~self.shield_up[:, s] | bench) & ~self.charging[:, s] & ~self.drawing[:, s]
        swing = self.swing(s, do) if do.any() else None
        self.second_click[:, s] |= do & (attack == 2)

        pressed = use == 1
        cb = self.weapon[:, s] == CROSSBOW
        bw = self.weapon[:, s] == BOW
        ranged = cb | bw  # the main hand item takes priority over the offhand shield
        lower = (ranged & self.shield_up[:, s]) | (~ranged & ~pressed & self.shield_up[:, s])
        raise_ = ~ranged & pressed & ~self.shield_up[:, s] & (self.shield_cd[:, s] <= 0)
        if self.kits is not None:
            raise_ &= self.has_shield[:, s]
        self.shield_up[:, s] = (self.shield_up[:, s] & ~lower) | raise_
        edge = cb & pressed & ~self.use_held[:, s]
        fire = edge & self.loaded[:, s]
        start = edge & ~self.loaded[:, s] & (self.arrows[:, s] > 0)
        # Letting go stops the charge. The load itself happens while holding, once the charge is full (tick())
        release = cb & ~pressed & self.charging[:, s]
        self.loaded[:, s] &= ~fire
        ev[:, EV["shots"]] += fire
        self.charging[:, s] = (self.charging[:, s] | start) & ~release
        self.crossbow_ticks[:, s] = np.where(start, 0, self.crossbow_ticks[:, s])
        self.use_held[:, s] = np.where(cb, pressed, self.use_held[:, s])
        # Bow: hold to draw, let go to shoot (a draw under 3 ticks shoots nothing), power from the draw time
        draw = bw & pressed & ~self.drawing[:, s] & (self.arrows[:, s] > 0)
        let_go = bw & ~pressed & self.drawing[:, s]
        bow_fire = let_go & (self.bow_ticks[:, s] >= BOW_MIN_TICKS)
        f = self.bow_ticks[:, s] / BOW_FULL_TICKS
        power = np.minimum((f * f + 2 * f) / 3, 1.0)
        self.arrows[:, s] -= bow_fire
        ev[:, EV["shots"]] += bow_fire
        ev[:, EV["full_draws"]] += bow_fire & (power >= 1.0)  # a bow shot at full power (safe_load counts only these)
        ev[:, EV["shots_bow"]] += bow_fire
        self.drawing[:, s] = (self.drawing[:, s] | draw) & ~let_go
        self.bow_ticks[:, s] = np.where(draw, 0, self.bow_ticks[:, s])
        self.prev_action[:, s] = a
        return dict(cancel=cancel, switch=switch, swing=do, attack=swing, lower=lower, raise_=raise_,
                    fire=fire, start=start, release=release, draw=draw, let_go=let_go,
                    bow_fire=bow_fire, bow_power=power)

    def swing(self, s, m):
        """bridge/probe_client.js swing(): counts the swing, and on a crosshair hit the events and an attack packet.
        Returns what the server needs to resolve the attack."""
        ev = self.events[:, s]
        ev[:, EV["swings"]] += m
        if s == 1 and self.bench is not None:
            # bot.attack(entity) sends the attack packet with no crosshair check, and the server takes it when the
            # target's box is within about 6 blocks of the eye (its interaction range of 3 plus a 3 block allowance)
            eye = self.pos[:, s] + np.array([0.0, EYE, 0.0])
            lo = self.pos[:, 0] - np.array([PLAYER_W / 2, 0.0, PLAYER_W / 2])
            hi = self.pos[:, 0] + np.array([PLAYER_W / 2, PLAYER_H, PLAYER_W / 2])
            gap = np.maximum(np.maximum(lo - eye, eye - hi), 0.0)
            hit = m & self.bench_attack & (np.sqrt((gap * gap).sum(axis=1)) < 6.0)
        else:
            hit = m & crosshair_side(self, s)
        if self.kits is None:
            charge = np.clip((self.tss[:, s] + 0.5) / CHARGE_TICKS[self.weapon[:, s]], 0.0, 1.0)
        else:
            charge = np.clip((self.tss[:, s] + 0.5) / self.held(self.slot_charge, s), 0.0, 1.0)
        sprinting = self.c_sprint[:, s].copy()
        full = charge > 0.9
        ground = self.on_ground[:, s]
        crit = full & ~ground & (self.vel[:, s, 1] < 0) & ~sprinting
        # the bot client counts a crit only after 2 ticks of falling, when vertical speed is below about -0.12
        counted = crit & (self.vel[:, s, 1] < -0.12)
        ev[:, EV["crits"]] += hit & counted
        ev[:, EV["back_hits"]] += hit & (np.abs(facing_angle(self, s)) > 0.5)
        auto = hit & (self.t_shield_disabled[:, s] <= 4)
        ev[:, EV["auto_hits"]] += auto
        ev[:, EV["auto_crits"]] += auto & counted
        ev[:, EV["hits"]] += hit
        ev[:, EV["sword_hits"]] += hit & (self.weapon[:, s] == SWORD)
        ev[:, EV["full_hits"]] += hit & full
        ev[:, EV["full_sword_hits"]] += hit & full & (self.weapon[:, s] == SWORD)
        packet = dict(hit=hit, weapon=self.srv_weapon[:, s].copy(), ticks=self.srv_tss[:, s].copy(),
                      sprinting=sprinting, fall_ok=(self.fall_dist[:, s] > 0) & ~ground & ~sprinting)
        self.t_melee_hit[:, s] = np.where(hit, 0, self.t_melee_hit[:, s])
        # A vanilla client drops sprint after a sprint hit, so keeping sprint needs a reset
        self.c_sprint[:, s] &= ~(hit & sprinting & full)
        # The swing restarts the charge on both ends (the server does it on the swing packet)
        self.tss[:, s] = np.where(m, 0, self.tss[:, s])
        self.srv_tss[:, s] = np.where(m, 0, self.srv_tss[:, s])
        return packet

    def server_packets(self, s, p):
        """The server handles side s's packets from this step, in the order they were sent."""
        d = 1 - s
        self.using[:, s] = np.where(p["cancel"], 0, self.using[:, s])
        if p["switch"].any():
            combat.equip_event(self, s, p["switch"])
            if self.player_fix:
                # Paper's detectEquipmentUpdates at the carried item packet restarts the server charge in the same
                # tick as the client's (ledger row 14), server_tick then sees no change
                self.srv_weapon[:, s] = np.where(p["switch"], self.weapon[:, s], self.srv_weapon[:, s])
                self.srv_tss[:, s] = np.where(p["switch"], 0, self.srv_tss[:, s])
        if p["swing"].any():
            # The swing animation reaches the other client: its enemy view swing timer and whiff check
            self.ev_since_swing[:, d] = np.where(p["swing"], 0, self.ev_since_swing[:, d])
            self.whiff_check[:, d] = np.where(p["swing"], 4, self.whiff_check[:, d])
        atk = p["attack"]
        if atk is not None and atk["hit"].any():
            combat.melee(self, s, atk["hit"], atk["weapon"], atk["ticks"], atk["sprinting"], atk["fall_ok"])
        self.using[:, s] = np.where(p["lower"] & (self.using[:, s] == 1), 0, self.using[:, s])
        up = p["raise_"] & (self.srv_shield_cd[:, s] <= 0)
        self.using[:, s] = np.where(up, 1, self.using[:, s])
        self.use_ticks[:, s] = np.where(up, 0, self.use_ticks[:, s])
        if p["fire"].any():
            combat.fire_arrow(self, s, p["fire"])
            combat.equip_event(self, s, p["fire"])
        self.using[:, s] = np.where(p["start"], 2, self.using[:, s])
        self.use_ticks[:, s] = np.where(p["start"], 0, self.use_ticks[:, s])
        self.using[:, s] = np.where(p["release"] & (self.using[:, s] == 2), 0, self.using[:, s])
        self.using[:, s] = np.where(p["draw"], 3, self.using[:, s])
        self.use_ticks[:, s] = np.where(p["draw"], 0, self.use_ticks[:, s])
        if p["bow_fire"].any():
            combat.fire_arrow(self, s, p["bow_fire"], speed=BOW_SPEED * p["bow_power"], crit=p["bow_power"] >= 1.0,
                              inherit=True)
        self.using[:, s] = np.where(p["let_go"] & (self.using[:, s] == 3), 0, self.using[:, s])

    # Ticks

    def tick(self):
        self.server_tick()
        if self.mob in RANGED_MOBS:
            self.ranged_mob_tick()
        elif self.mob:
            self.zombie_tick()
        # Velocity packets that arrived since the last tick
        due = self.kb_timer == 0
        if due.any():
            self.vel[due] = self.kb_vel[due]
        self.kb_timer = np.where(self.kb_timer >= 0, self.kb_timer - 1, -1)
        # the server copy learns of a jump when the client leaves the ground going up (jumpFromGround, ledger row 4)
        jumping = self.c_jump & self.on_ground & (self.jump_ticks == 0) & ~self.is_mob if self.kb_server else None
        if self.uhc is not None:
            self.uhc.before_move(self)
        if self.terrain3d is None:
            physics.move(self)
        else:
            self.terrain3d.move(self)
        if self.uhc is not None:
            self.uhc.after_move(self)
        if self.kb_server and self.correct_copy:
            jumping = jumping & ~self.corrected  # the teleport zeroed the copy after its jump (physics.wall_correct)
        if self.kb_server and jumping.any():
            self.srv_vel[..., 1] = np.where(jumping, np.maximum(SRV_JUMP, self.srv_vel[..., 1]), self.srv_vel[..., 1])
        if self.terrain3d is not None:
            self.terrain3d.effects(self)  # the server's side: fall damage, lava, fire, fluids spreading
        self.pick_up_arrows()
        if self.kits is not None:
            self.pick_up_weapons()
        # Each client sends its new position and look after its tick
        self.yaw_srv = self.yaw.copy()
        self.T += 1
        slot = self.T % self.hist
        self.hist_pos[:, :, slot] = self.pos
        self.hist_yaw[:, :, slot] = self.yaw
        self.update_seen()
        self.client_tick()

    def pick_up_arrows(self):
        """Vanilla arrow pickup: settled ground arrows inside a player's grown box go to that player. When both
        could take the same arrow, who checks first alternates every tick."""
        self.gr_shake = np.maximum(self.gr_shake - 1, 0)
        self.gr_age += 1
        ready = self.gr_alive & (self.gr_shake == 0)
        if not ready.any():
            return
        order = (0, 1) if self.T % 2 == 0 else (1, 0)
        for s in order:
            if s == 1 and self.mob:
                continue
            p = self.pos[:, s, None, :]
            d = self.gr_pos - p
            near = (ready & (np.abs(d[..., 0]) <= PICKUP_REACH_XZ) & (np.abs(d[..., 2]) <= PICKUP_REACH_XZ)
                    & (d[..., 1] >= -PICKUP_BELOW) & (d[..., 1] <= PLAYER_H + PICKUP_ABOVE)
                    & (self.health[:, s, None] > 0))
            if near.any():
                got = near.sum(axis=1)
                self.arrows[:, s] += got
                self.events[:, s, EV["arrow_pickups"]] += got
                self.events[:, s, EV["enemy_arrow_pickups"]] += (near & (self.gr_owner != s)).sum(axis=1)
                self.gr_alive &= ~near
                ready &= ~near

    def held(self, table, s, weapon=None):
        """A per slot table (A, 2, 4) read at side s's weapon in hand (or the weapon given), one value per arena."""
        weapon = self.weapon[:, s] if weapon is None else weapon
        return table[np.arange(self.A), s, weapon]

    def server_tick(self):
        self.srv_tss += 1
        # The server notices a new item in hand during its tick and only then restarts the charge
        changed = self.srv_weapon != self.weapon
        self.srv_weapon = self.weapon.copy()
        self.srv_tss[changed] = 0
        self.inv_time = np.maximum(self.inv_time - 1, 0)
        if self.fair_health:
            self.est_win = np.maximum(self.est_win - 1, 0)
        self.srv_shield_cd = np.maximum(self.srv_shield_cd - 1, 0)
        self.use_ticks += self.using != 0
        if self.srv_velocity:
            # LivingEntity.aiStep on a ServerPlayer: only knockback sets it, it decays 0.98 a tick, tiny values snap to 0
            self.srv_vel *= 0.98
            small = np.hypot(self.srv_vel[..., 0], self.srv_vel[..., 2]) < 0.003
            self.srv_vel[..., 0][small] = 0.0
            self.srv_vel[..., 2][small] = 0.0
        elif self.kb_server:
            # the server runs its own travel on each player's copy every tick (ledger row 4): friction from the
            # ground state the client reported, a landing zeroes the height speed, gravity, tiny values snap to 0
            for s in (0, 1):
                player = ~self.is_mob[:, s]
                if player.any():
                    v = combat.srv_travel(self, s, self.srv_vel[:, s])
                    small = np.hypot(v[:, 0], v[:, 2]) < 0.003
                    v[:, 0] = np.where(small, 0.0, v[:, 0])
                    v[:, 2] = np.where(small, 0.0, v[:, 2])
                    self.srv_vel[:, s] = np.where(player[:, None], v, self.srv_vel[:, s])
        combat.arrows_tick(self)
        if self.uhc is not None:
            self.uhc.server_tick(self)

    def gad_speed(self, spec, z):
        """Gad: faster as the round goes on, and a rare sprint burst at any distance. Sets the mob's input scales for this
        tick."""
        if not hasattr(self, "gad_sprint"):
            self.gad_sprint = np.zeros(self.A, dtype=np.int64)
        start = (self.gad_sprint == 0) & (self.rng.random(self.A) < spec["sprint_chance"] / 2)
        self.gad_sprint = np.where(start, self.rng.integers(20, 31, self.A), np.maximum(self.gad_sprint - 1, 0))
        # rounds per arena: gad_rounds sums resets over all A arenas, so 256 arenas hit the cap in 2 batches
        walk = min(spec["speed"] + spec["ramp"] * (getattr(self, "gad_rounds", 0) // (self.A * spec["ramp_rounds"])),
                   spec["top"])
        speed = np.where(self.gad_sprint > 0, spec["sprint"], walk)
        if self.gad_attr:
            speed = speed * GAD_ATTR_SCALE  # MCSIM_GAD_ATTR: every Gad speed through the bridge's attribute, squared
        unscale = 1.0 / 0.98 if self.chaser_ai else 1.0  # ledger row 9, see set_mob
        self.ground_scale[:, z] = ZOMBIE_GROUND_SCALE * speed * unscale
        self.air_scale[:, z] = ZOMBIE_AIR_SCALE * speed ** 0.5 * unscale

    def new_path(self, m, them, me, reach):
        """PathNavigation.createPath for the arenas in m (MCSIM_CHASER_AI, ledger row 5). reach 0 (the goal's start)
        paths to our block. reach 1 (MeleeAttackGoal.tick's moveTo) stops at the first node within one block of ours:
        the mob's own block when it is already that close, our block when a diagonal neighbour of ours is expanded
        first (its A* cost 1.5 times sqrt 2 beats a side block's 1.5 plus the extra step), else the side block nearest
        the mob. A path that is not done and was made for the same block is kept."""
        tb = np.floor(them[:, [0, 2]])
        zb = np.floor(me[:, [0, 2]])
        goal = tb + 0.5
        fresh = m.copy()
        if reach == 1:
            same = self.has_path & ~self.path_done & (self.path_block == tb).all(axis=1)
            fresh &= ~same
            own = np.abs(zb - tb).sum(axis=1) <= 1
            r2 = math.sqrt(2.0)

            def g8(ax, az):
                dx_ = np.abs(zb[:, 0] - ax)
                dz_ = np.abs(zb[:, 1] - az)
                return np.maximum(dx_, dz_) + (r2 - 1.0) * np.minimum(dx_, dz_)

            sides = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            fc = np.stack([g8(tb[:, 0] + sx, tb[:, 1] + sz) for sx, sz in sides], axis=1) + 1.5
            fd = np.stack([g8(tb[:, 0] + sx, tb[:, 1] + sz) for sx in (1, -1) for sz in (1, -1)], axis=1) + 1.5 * r2
            best = np.argmin(fc, axis=1)
            side = np.array(sides, dtype=np.float64)[best]
            into = fd.min(axis=1) < fc.min(axis=1)
            goal = np.where(into[:, None], tb + 0.5, tb + side + 0.5)
            goal = np.where(own[:, None], zb + 0.5, goal)
        self.path_goal[fresh] = goal[fresh]
        self.path_block[fresh] = tb[fresh]
        self.has_path[fresh] = True
        self.path_done[fresh] = False

    def zombie_tick_ai(self):
        """The zombie's turn with MCSIM_CHASER_AI: Mob.serverAiStep's order (target selector and goal selector on full
        ticks, the running goal every tick, then navigation and move control), see docs/sim-ledger.md rows 3, 5, 6, 9
        and 11."""
        z = 1  # the mob's column
        A = self.A
        spec = ZOMBIES.get(self.mob, {})
        if "ramp" in spec:
            self.gad_speed(spec, z)
        me, them = self.pos[:, z], self.pos[:, 0]
        dx = them[:, 0] - me[:, 0]
        dz = them[:, 2] - me[:, 2]
        self.pitch[:, z] = 0.0
        self.weapon[:, z] = AXE
        eye = me.copy()
        eye[:, 1] += 1.74
        seg = them - me
        seg[:, 1] = 0.0
        blocked = arena.pillar_hit(self.pil, self.pil_ok, eye, seg) < 1.0  # no line of sight (Sensing)
        alive = (self.health[:, z] > 0) & (self.health[:, 0] > 0)
        hurt = self.health[:, z] < self.mob_hp_prev
        self.mob_hp_prev = self.health[:, z].copy()
        self.no_action = np.where(hurt, 0, self.no_action + 1)
        self.mob_clock += 1
        self.goal_check += 1
        full = ((self.mob_clock + np.arange(A)) % 2) == 0  # the selectors' full tick (tickCount plus id even)
        # MCSIM_CHASER_AIR: the navigation only works on the ground (GroundPathNavigation.canUpdatePath), with the
        # flag off every tick counts as grounded, as before
        grounded = self.on_ground[:, z] | (not self.chaser_air)
        dy = them[:, 1] - me[:, 1]
        if getattr(self, "mob_reach", None) and self.chaser_box:
            r = self.mob_reach + PLAYER_W / 2
            reach = (np.abs(dx) <= r) & (np.abs(dz) <= r) & (dy < 1.95) & (dy > -1.8)
        elif getattr(self, "mob_reach", None):
            reach = (np.hypot(dx, dz) - PLAYER_W / 2 <= self.mob_reach) & (dy < 1.95) & (dy > -1.8)
        else:
            reach = (np.abs(dx) < ZOMBIE_REACH) & (np.abs(dz) < ZOMBIE_REACH) & (dy < 1.95) & (dy > -1.8)

        # target selector: NearestAttackableTargetGoal, 1 in 5 on each full tick, line of sight needed
        found = full & ~self.target_on & ~blocked & alive & (self.rng.random(A) < TARGET_CHANCE)
        self.target_on |= found

        # goal selector, full ticks: stop a goal whose navigation is done, then canUse (once per 20 ticks, consumed
        # whether or not it starts) and start with the path to our block and the attack ready
        stop = full & self.goal_on & (self.path_done | ~self.has_path)
        self.goal_on &= ~stop
        self.has_path &= ~stop
        gate = full & ~self.goal_on & (self.goal_check >= GOAL_CHECK_GAP)
        self.goal_check[gate] = 0
        start = gate & self.target_on & alive
        # MCSIM_CHASER_AIR: canUse's createPath is null in the air, so the gate passes only on the ground or when the
        # box already reaches (isWithinMeleeAttackRange), and an airborne start has no path: one attack, then the stop
        start &= grounded | reach
        if start.any():
            self.goal_on |= start
            self.mob_cd[start] = 0
            self.repath_t[start] = 0
            self.pathed[start] = np.nan
            self.stroll[start] = np.nan  # the attack goal takes the move flag back from a stroll
            self.new_path(start & grounded, them, me, reach=0)
        # MCSIM_TRACKER_DIRTY: setAggressive flips at the start and the stop, so the tracker sends the position at once
        self.mob_dirty |= start | stop
        # WaterAvoidingRandomStrollGoal while the attack goal is off: 1 in 60 on a full tick, only while hurt recently
        idle = full & ~self.goal_on & np.isnan(self.stroll[:, 0]) & (self.no_action < STROLL_NO_ACTION) & alive
        roll = idle & (self.rng.random(A) < STROLL_CHANCE)
        if roll.any():
            ang = self.rng.random(A) * 2 * math.pi
            dist = self.rng.random(A) * 10.0
            spot = np.stack([me[:, 0] + np.sin(ang) * dist, me[:, 2] + np.cos(ang) * dist], axis=1)
            spot = np.clip(spot, -HALF + 0.5, HALF + 0.5)
            self.stroll[roll] = spot[roll]

        # the running goal's tick: re-path with line of sight every 4 to 10 ticks when we moved a block (or 5%), the
        # attack timer, the attack
        on = self.goal_on
        self.repath_t = np.maximum(self.repath_t - 1, 0)
        moved = (np.isnan(self.pathed[:, 0]) | (np.hypot(them[:, 0] - self.pathed[:, 0], them[:, 2] - self.pathed[:, 1]) >= 1.0)
                 | (self.rng.random(A) < REPATH_CHANCE))
        repath = on & ~blocked & (self.repath_t == 0) & moved
        if repath.any():
            self.pathed[repath] = them[repath][:, [0, 2]]
            d2 = dx * dx + dz * dz
            extra = np.where(d2 > 1024.0, REPATH_VERY_FAR, np.where(d2 > 256.0, REPATH_FAR, 0))
            # MCSIM_CHASER_AIR: a re-path in the air fails (moveTo false) and the next try waits 15 ticks more
            wait = REPATH_MIN + self.rng.integers(0, REPATH_SPREAD, A) + extra + np.where(grounded, 0, REPATH_FAILED)
            self.repath_t[repath] = wait[repath]
            self.new_path(repath & grounded, them, me, reach=1)
        self.mob_cd = np.maximum(self.mob_cd - 1, 0)
        # MCSIM_TRACKER_DIRTY: ZombieAttackGoal.tick raises the aggressive flag once the timer is under 10
        self.mob_dirty |= on & (self.mob_cd == ZOMBIE_ATTACK_TICKS // 2 - 1)
        hit = on & reach & ~blocked & (self.mob_cd == 0) & alive
        if hit.any():
            combat.mob_melee(self, z, hit, self.mob_damage)
            self.mob_cd[hit] = ZOMBIE_ATTACK_TICKS
            self.mob_dirty |= hit  # the aggressive flag drops at the attack

        # navigation: the path is done within 0.45 of its last node on each axis, the move control then gets no
        # wanted position and the mob stands (MoveControl WAIT sets the forward input to 0). Only on the ground with
        # MCSIM_CHASER_AIR (followThePath runs when canUpdatePath)
        gx = self.path_goal[:, 0] - me[:, 0]
        gz = self.path_goal[:, 1] - me[:, 2]
        self.path_done |= self.has_path & grounded & (np.abs(gx) < CHASER_STOP) & (np.abs(gz) < CHASER_STOP)
        walking = self.has_path & ~self.path_done
        strolling = ~self.goal_on & ~np.isnan(self.stroll[:, 0])
        sx = np.where(strolling, self.stroll[:, 0] - me[:, 0], 0.0)
        sz = np.where(strolling, self.stroll[:, 1] - me[:, 2], 0.0)
        arrived = strolling & (np.abs(sx) < CHASER_STOP) & (np.abs(sz) < CHASER_STOP)
        self.stroll[arrived] = np.nan
        strolling &= ~arrived
        wx = np.where(walking, gx, sx)
        wz = np.where(walking, gz, sz)
        moving = walking | strolling
        # MoveControl turns the body up to 90 degrees a tick toward the waypoint, LookControl turns the head toward us
        # while the goal runs (the body follows slowly when standing)
        want = np.where(moving, np.arctan2(-wx, -wz), np.arctan2(-dx, -dz))
        turn = np.arctan2(np.sin(want - self.yaw[:, z]), np.cos(want - self.yaw[:, z]))
        limit = np.where(moving, math.pi / 2, math.radians(10))
        self.yaw[:, z] += np.clip(turn, -limit, limit)
        # Stuck on a pillar for a second: go around the other side (the real zombie paths around it, a proxy)
        speed = np.hypot(self.vel[:, z, 0], self.vel[:, z, 2])
        self.mob_stuck = np.where(blocked & on & (speed < 0.02), self.mob_stuck + 1, 0)
        flip = self.mob_stuck >= 20
        self.mob_side = np.where(flip, -self.mob_side, self.mob_side)
        self.mob_stuck[flip] = 0
        self.c_fwd[:, z] = moving | (blocked & on)
        self.c_back[:, z] = False
        self.c_left[:, z] = blocked & on & (self.mob_side < 0)
        self.c_right[:, z] = blocked & on & (self.mob_side > 0)
        self.c_sprint[:, z] = False
        self.c_jump[:, z] = False
        self.c_sneak[:, z] = False
        # Entity.push, from both entities' pushEntities so twice a tick, 0.05 along d over sqrt(absMax) and once more
        # over sqrt(absMax) beyond 1 (ledger row 11): the mob is pushed off us, our server copy is pushed the other way
        over = (np.abs(dx) < PLAYER_W) & (np.abs(dz) < PLAYER_W) & alive
        if over.any():
            am = np.maximum(np.abs(dx), np.abs(dz))
            over &= am >= 0.01
            f = np.sqrt(np.maximum(am, 1e-9))
            g = np.minimum(1.0, 1.0 / f)
            px = dx / f * g * MOB_PUSH * 2
            pz = dz / f * g * MOB_PUSH * 2
            self.vel[:, z, 0] -= np.where(over, px, 0.0)
            self.vel[:, z, 2] -= np.where(over, pz, 0.0)
            if self.kb_server:
                self.srv_vel[:, 0, 0] += np.where(over, px, 0.0)
                self.srv_vel[:, 0, 2] += np.where(over, pz, 0.0)
        self.mob_walking = walking.copy()

    def zombie_tick(self):
        """The zombie's turn in a server tick, like vanilla's ZombieAttackGoal and path following. Every 4
        to 10 ticks, if it can see the target and the target moved a block or more since the last path,
        it paths to the center of the target's block. It walks there turning up to 90 degrees a tick and
        stops near the target (real zombies stood about 1.1 to 1.4 blocks from an idle bot), sidesteps a
        pillar in the way, and hits whenever it is in reach, can see the target, and 20 ticks have passed."""
        if self.chaser_ai:
            return self.zombie_tick_ai()
        z = 1
        spec = ZOMBIES.get(self.mob, {})
        if "ramp" in spec:
            self.gad_speed(spec, z)
        me, them = self.pos[:, z], self.pos[:, 0]
        dx = them[:, 0] - me[:, 0]
        dz = them[:, 2] - me[:, 2]
        self.pitch[:, z] = 0.0
        self.weapon[:, z] = AXE
        eye = me.copy()
        eye[:, 1] += 1.6
        seg = them - me
        seg[:, 1] = 0.0
        blocked = arena.pillar_hit(self.pil, self.pil_ok, eye, seg) < 1.0
        self.mob_repath = np.maximum(self.mob_repath - 1, 0)
        moved = np.hypot(them[:, 0] - self.mob_pathed[:, 0], them[:, 2] - self.mob_pathed[:, 1]) >= 1.0
        repath = (self.mob_repath == 0) & ~blocked & (moved | (self.rng.random(self.A) < 0.05))
        if repath.any():
            self.mob_goal[repath] = np.floor(them[repath][:, [0, 2]]) + 0.5
            self.mob_pathed[repath] = them[repath][:, [0, 2]]
            self.mob_repath[repath] = 4 + self.rng.integers(0, 7, int(repath.sum()))
        gx = self.mob_goal[:, 0] - me[:, 0]
        gz = self.mob_goal[:, 1] - me[:, 2]
        if self.chaser_close:
            # PathNavigation: the waypoint (our block's center) counts as reached within 0.45 on each axis, no stop rule
            walking = (np.abs(gx) > CHASER_STOP) | (np.abs(gz) > CHASER_STOP)
        else:
            walking = (np.hypot(gx, gz) > 0.45) & (np.hypot(dx, dz) > 1.3)
        if self.chaser_goal:
            # MeleeAttackGoal: off once its path is done, standing still, canUse again 20 ticks after its last check
            # on ticks of the right parity (tickCount + id even), start() readies the attack and paths again
            self.mob_clock += 1
            self.goal_check += 1
            self.goal_on &= walking  # navigation done: canContinueToUse is false
            parity = ((self.mob_clock + np.arange(self.A)) % 2) == 0
            again = ~self.goal_on & (self.goal_check >= CHASER_RESTART_TICKS) & parity
            self.goal_check[again] = 0
            self.goal_on |= again
            self.mob_cd[again] = 0
            self.mob_repath[again] = 0
            walking = walking & self.goal_on
        # MoveControl turns the body toward the waypoint up to 90 degrees a tick, standing still it turns
        # slowly toward the target it looks at
        want = np.where(walking, np.arctan2(-gx, -gz), np.arctan2(-dx, -dz))
        turn = np.arctan2(np.sin(want - self.yaw[:, z]), np.cos(want - self.yaw[:, z]))
        limit = np.where(walking, math.pi / 2, math.radians(10))
        self.yaw[:, z] += np.clip(turn, -limit, limit)
        # Stuck on a pillar for a second: go around the other side
        speed = np.hypot(self.vel[:, z, 0], self.vel[:, z, 2])
        self.mob_stuck = np.where(blocked & (speed < 0.02), self.mob_stuck + 1, 0)
        flip = self.mob_stuck >= 20
        self.mob_side = np.where(flip, -self.mob_side, self.mob_side)
        self.mob_stuck[flip] = 0
        self.c_fwd[:, z] = walking | (blocked & (self.goal_on if self.chaser_goal else True))
        if self.chaser_close:
            # Entity.push: a zombie overlapping us is pushed off 0.05 a tick, a Mineflayer client never pushes itself
            over = (np.abs(dx) < PLAYER_W) & (np.abs(dz) < PLAYER_W) & (self.health[:, z] > 0)
            if over.any():
                n = np.maximum(np.hypot(dx, dz), 1e-6)
                self.vel[:, z, 0] -= np.where(over, MOB_PUSH * dx / n, 0.0)
                self.vel[:, z, 2] -= np.where(over, MOB_PUSH * dz / n, 0.0)
        self.c_back[:, z] = False
        self.c_left[:, z] = blocked & (self.mob_side < 0)
        self.c_right[:, z] = blocked & (self.mob_side > 0)
        self.c_sprint[:, z] = False
        self.c_jump[:, z] = False
        self.c_sneak[:, z] = False

        self.mob_cd = np.maximum(self.mob_cd - 1, 0)
        dy = them[:, 1] - me[:, 1]
        box = getattr(self, "mob_reach", None) and self.chaser_box
        if box and not self.chaser_goal:
            # Its path done (it stopped walking), MeleeAttackGoal starts again with the attack ready
            self.mob_restart += 1
            again = self.mob_walking & ~walking & (self.mob_restart >= CHASER_RESTART_TICKS)
            self.mob_cd[again] = 0
            self.mob_restart[again] = 0
        self.mob_walking = walking.copy()
        if box:
            # the axe's attack_range checked box to box, so 2.6 center to center along each axis
            r = self.mob_reach + PLAYER_W / 2
            reach = (np.abs(dx) <= r) & (np.abs(dz) <= r) & (dy < 1.95) & (dy > -1.8)
        elif getattr(self, "mob_reach", None):
            # like a player: from its eye to the nearest point of our box, about the center distance minus half a width
            reach = (np.hypot(dx, dz) - PLAYER_W / 2 <= self.mob_reach) & (dy < 1.95) & (dy > -1.8)
        else:
            reach = (np.abs(dx) < ZOMBIE_REACH) & (np.abs(dz) < ZOMBIE_REACH) & (dy < 1.95) & (dy > -1.8)
        hit = reach & ~blocked & (self.mob_cd == 0) & (self.health[:, z] > 0) & (self.health[:, 0] > 0)
        if self.chaser_goal:
            hit &= self.goal_on  # the attack lives in the goal's tick
        if hit.any():
            combat.mob_melee(self, z, hit, self.mob_damage)
            self.mob_cd[hit] = ZOMBIE_ATTACK_TICKS

    def ranged_mob_tick(self):
        """A skeleton (RangedBowAttackGoal) or pillager (RangedCrossbowAttackGoal) on side 1, vanilla 1.21.11 on
        NORMAL. Both count ticks of sight (reset when sight flips, negative while unseen) and never shoot without it.
        The skeleton walks in until 15 blocks and 20 ticks of sight, then strafes, flipping direction and backwards
        with a 0.3 chance each a second, always backing off under 7.5 blocks and coming in beyond 13. It draws for 20
        ticks and shoots, then waits 40. The pillager walks in until 8 blocks and 5 ticks of sight, then stands,
        charges 25 ticks, waits 20 to 39 ticks, and shoots on the next tick it sees the target, walking at half
        speed while loaded. Arrows aim at a third of the target's height plus a fifth of the distance, 1.6 blocks a
        tick with triangle spread, never crits, and can not be picked up."""
        z = 1
        spec = RANGED_MOBS[self.mob]
        bow = spec["weapon"] == "bow"
        me, them = self.pos[:, z], self.pos[:, 0]
        dx, dz = them[:, 0] - me[:, 0], them[:, 2] - me[:, 2]
        dist = np.sqrt(dx * dx + dz * dz + (them[:, 1] - me[:, 1]) ** 2)
        eye = me.copy()
        eye[:, 1] += spec["eye"]
        seg = them + np.array([0.0, EYE, 0.0]) - eye
        seen = (arena.pillar_hit(self.pil, self.pil_ok, eye, seg) >= 1.0) & (self.health[:, 0] > 0)
        self.mob_see = np.where(seen != self.mob_saw, 0, self.mob_see)
        self.mob_see = np.where(seen, self.mob_see + 1, self.mob_see - 1)
        self.mob_saw = seen
        self.yaw[:, z] = np.arctan2(-dx, -dz)  # looks at the target
        self.pitch[:, z] = 0.0
        self.weapon[:, z] = BOW if bow else CROSSBOW
        self.c_sprint[:, z] = self.c_jump[:, z] = self.c_sneak[:, z] = False
        alive = self.health[:, z] > 0
        fire = np.zeros(self.A, dtype=bool)
        if bow:
            # a skeleton only targets a player within its 16 block follow range (the fighters spawn 25 to 27 apart)
            active = dist <= SKELETON_FOLLOW
            strafing = active & (dist <= SKELETON_RADIUS) & (self.mob_see >= 20)
            self.mob_strafe_t = np.where(strafing, self.mob_strafe_t + 1, -1)
            flip = strafing & (self.mob_strafe_t >= 20)
            self.mob_cw ^= flip & (self.rng.random(self.A) < 0.3)
            self.mob_back ^= flip & (self.rng.random(self.A) < 0.3)
            self.mob_strafe_t = np.where(flip, 0, self.mob_strafe_t)
            self.mob_back = np.where(dist > SKELETON_FAR, False, np.where(dist < SKELETON_NEAR, True, self.mob_back))
            self.c_fwd[:, z] = active & (~strafing | ~self.mob_back)
            self.c_back[:, z] = strafing & self.mob_back
            self.c_right[:, z] = strafing & self.mob_cw
            self.c_left[:, z] = strafing & ~self.mob_cw
            self.ground_scale[:, z] = np.where(strafing, SKELETON_STRAFE_SCALE, SKELETON_WALK_SCALE)
            # the bow: a draw starts once the wait is over (also unseen, up to 3 s), shoots at 20 ticks with sight
            drop = self.mob_drawing & ((self.mob_see < -60) | ~active)
            fire = self.mob_drawing & ~drop & seen & (self.mob_draw_t >= SKELETON_DRAW) & alive
            self.mob_drawing &= ~drop & ~fire
            self.mob_attack_t = np.where(fire, SKELETON_INTERVAL, self.mob_attack_t)
            idle = ~self.mob_drawing & ~fire
            self.mob_attack_t = np.where(idle, self.mob_attack_t - 1, self.mob_attack_t)
            start = idle & (self.mob_attack_t <= 0) & (self.mob_see >= -60) & alive & active
            self.mob_drawing |= start
            self.mob_draw_t = np.where(start, 0, np.where(self.mob_drawing, self.mob_draw_t + 1, 0))
            self.using[:, z] = np.where(self.mob_drawing, 3, 0)
        else:
            st = self.mob_state
            needs_move = ((dist > PILLAGER_RADIUS) | (self.mob_see < 5)) & (self.mob_delay == 0)
            self.c_fwd[:, z] = needs_move
            self.c_back[:, z] = self.c_left[:, z] = self.c_right[:, z] = False
            self.ground_scale[:, z] = np.where(st == 0, PILLAGER_WALK_SCALE, PILLAGER_SLOW_SCALE)
            start = (st == 0) & ~needs_move & alive
            self.mob_charge_t = np.where(start, 0, np.where(st == 1, self.mob_charge_t + 1, self.mob_charge_t))
            loaded = (st == 1) & (self.mob_charge_t >= PILLAGER_CHARGE)
            self.mob_delay = np.where(loaded, 20 + self.rng.integers(0, 20, self.A), self.mob_delay)
            charged = st == 2
            self.mob_delay = np.where(charged, np.maximum(self.mob_delay - 1, 0), self.mob_delay)
            ready = charged & (self.mob_delay == 0)
            fire = (st == 3) & seen & alive
            st = np.where(start, 1, np.where(loaded, 2, np.where(ready, 3, np.where(fire, 0, st))))
            self.mob_state = st
            self.using[:, z] = np.where(st == 1, 2, 0)
        # the air control of a mob is the zombie's, scaled by its speed
        self.air_scale[:, z] = ZOMBIE_AIR_SCALE * (spec["speed"] / 0.23) ** 0.5
        if fire.any():
            combat.fire_mob_arrow(self, fire, spec)

    def quantize_yaw(self, yaw):
        """The yaw another client receives: degrees packed into a byte, rounded down."""
        deg = 180.0 - np.degrees(yaw)
        q = np.floor(deg / 360.0 * 256.0) * (360.0 / 256.0)
        return math.pi - np.radians(q)

    def update_seen(self):
        """The other player's position and look as each client has them. The server sends player
        positions every 2 ticks and they arrive 0 or 1 tick late (both drawn per round), so what a
        client sees is 0 to 2 ticks old, and refreshes in steps."""
        # A zombie's position goes out every 3 ticks instead of 2
        period = np.where(self.is_mob[:, ::-1], 3, 2)
        # the tracker sends a position at the start of the next tick, so a client never holds one 0 ticks old: with
        # MCSIM_PLAYER_FIX the latency is 1 and a mob's position is 1 to 3 ticks old, a player's 1 to 2 (ledger row 24)
        lat = np.ones_like(self.lat) if self.player_fix else self.lat
        k = lat + (self.T - lat + self.phase) % period
        if self.tracker_dirty:
            # a mob whose synched data changed or that was knocked this tick is sent at the next tick's start, so the
            # bot (column 0) sees it 1 tick old (ServerEntity.sendChanges: isDirty or needsSync)
            k[:, 0] = np.where(self.mob_dirty & self.is_mob[:, 1], 1, k[:, 0])
            self.mob_dirty[:] = False
        if self.ping_ticks is not None:
            # MCSIM_PING: the baseline plus this tick's jitter ages the view of the other player
            k = k + self.delay_ticks
            if self.ping_jitter:
                k = k + self.delay_rng.integers(0, self.ping_jitter + 1, (self.A, 2))
        t_seen = self.T - k
        if self.tracker_hold:
            # MCSIM_TRACKER_HOLD: the client holds the newest position it received, so after an early send (a dirty
            # mob, or a short ping jitter) the next regular send cannot show an older one (ServerEntity.sendChanges
            # sends on tickCount % updateInterval or at once when dirty, and one connection keeps them in order)
            t_seen = np.maximum(t_seen, self.seen_t)
        self.seen_t = t_seen  # kept with the flag off too, so a check can read the age of each view
        slot = t_seen % self.hist
        other = self.hist_pos[:, ::-1]
        self.seen_pos = np.take_along_axis(other, slot[:, :, None, None], axis=2)[:, :, 0]
        oy = self.hist_yaw[:, ::-1]
        self.seen_yaw = self.quantize_yaw(np.take_along_axis(oy, slot[:, :, None], axis=2)[:, :, 0])

    def client_tick(self):
        """The enemy view's tick, then the client's own tick, for every bot."""
        if self.habit_inputs:
            self.habits.tick(self)
        self.ev_since_swing += 1
        self.ev_since_switch += 1
        self.ev_shield_cd = np.maximum(self.ev_shield_cd - 1, 0)
        enemy_up = (self.using[:, ::-1] != 0) & (self.ev_shield_cd <= 0)
        self.ev_shield_ticks = np.where(enemy_up, self.ev_shield_ticks + 1, 0)
        # Velocity estimate: average movement over the last few positions received
        slot = self.T % 4
        self.ev_hist[:, :, slot] = self.seen_pos
        self.ev_count = np.minimum(self.ev_count + 1, 4)
        c = self.ev_count
        first = np.take_along_axis(self.ev_hist, ((self.T - (c - 1)) % 4)[:, :, None, None], axis=2)[:, :, 0]
        n = c - 1
        est = (self.seen_pos - first) / np.maximum(n, 1)[:, :, None]
        self.ev_vel = np.where((n > 0)[:, :, None], est, self.ev_vel)

        self.tss += 1
        self.t_i_hit += 1
        self.t_hit_me += 1
        self.t_shield_disabled += 1
        self.t_enemy_whiff += 1
        self.t_my_block += 1
        self.shield_cd = np.maximum(self.shield_cd - 1, 0)
        self.shield_ticks = np.where(self.shield_up, self.shield_ticks + 1, 0)
        wc = self.whiff_check > 0
        self.whiff_check = self.whiff_check - wc
        whiff = wc & (self.whiff_check == 0) & (self.t_hit_me > 4) & (self.t_my_block > 4)
        self.t_enemy_whiff[whiff] = 0
        self.crossbow_ticks += self.charging
        # The crossbow loads once the charge is full, while use is still held (1.21.11, checked on our server: it loaded
        # at 25 ticks without letting go, the simulator and the bot client used to load on release)
        load = self.charging & ~self.loaded & (self.crossbow_ticks >= CROSSBOW_CHARGE_TICKS) & (self.arrows > 0)
        if load.any():
            self.loaded |= load
            self.arrows -= load
            self.events[:, :, EV["loads"]] += load
            for s in (0, 1):
                combat.equip_event(self, s, load[:, s])
        self.bow_ticks += self.drawing
        self.t_melee_hit += 1
        st = self.shot_timer > 0
        self.shot_timer = self.shot_timer - st
        missed = st & (self.shot_timer == 0)
        self.events[:, :, EV["arrow_misses"]] += missed.sum(axis=2)
        if missed[:, 0].any():
            combat.log_shots(self, missed[:, 0], 0)
        clicks = self.second_click & ~self.shield_up
        self.second_click[:] = False
        for s in (0, 1):
            m = clicks[:, s]
            if m.any():
                atk = self.swing(s, m)
                d = 1 - s
                self.ev_since_swing[:, d] = np.where(m, 0, self.ev_since_swing[:, d])
                self.whiff_check[:, d] = np.where(m, 4, self.whiff_check[:, d])
                if atk["hit"].any():
                    combat.melee(self, s, atk["hit"], atk["weapon"], atk["ticks"], atk["sprinting"], atk["fall_ok"])

    # After the ticks

    def observe_all(self):
        self.view = view(self)
        obs = observation(self, self.view)
        return obs[:, 0], obs[:, 1]

    def finish_step(self):
        """The real info and observe() for every arena, then a new round where one ended.
        Returns agent obs, opponent obs, info fields as arrays, done flags and terminal obs."""
        A = self.A
        # How long the opponent has stood still without swinging, as the agent sees it
        still = (np.hypot(self.ev_vel[:, 0, 0], self.ev_vel[:, 0, 2]) < 0.02) & (self.ev_since_swing[:, 0] > 20)
        self.enemy_still = np.where(still, self.enemy_still + self.step_ticks, 0)
        self.max_enemy_still = np.maximum(self.max_enemy_still, self.enemy_still)
        agent_dead = self.health[:, 0] <= 0
        enemy_dead = self.health[:, 1] <= 0
        result = np.full(A, None, dtype=object)
        self.damaged |= (self.health < self.max_health - 1e-9).any(axis=1)
        low = (self.health[:, 0] <= OVERTIME_HP) & (self.health[:, 1] <= OVERTIME_HP)
        # the round rules count game time (ticks), so a round lasts as long at every decision rate
        S = TICKS_PER_STEP
        result[((self.ticks >= min(CLOCK_STEPS, self.max_steps) * S) & ~self.damaged)
               | ((self.ticks >= self.max_steps * S) & ~low) | (self.ticks >= self.max_steps * 3 // 2 * S)] = "timeout"
        result[enemy_dead] = "win"
        result[agent_dead] = "loss"
        result[agent_dead & enemy_dead] = "draw"
        result[self.force_end & (result == None)] = "aborted"  # noqa: E711
        if self.end_within:
            close = np.hypot(self.pos[:, 0, 0] - self.pos[:, 1, 0], self.pos[:, 0, 2] - self.pos[:, 1, 2]) < self.end_dist
            result[close & (result == None)] = "cutoff"  # noqa: E711
        done = result != None  # noqa: E711
        hp = np.maximum(self.health[:, 0], 0.0)
        enemy_hp = np.maximum(self.health[:, 1], 0.0)
        dealt = np.maximum(self.last_enemy_hp - enemy_hp, 0.0)
        healed = np.maximum(enemy_hp - self.prev_enemy_hp, 0.0)
        self.prev_enemy_hp = enemy_hp.copy()
        taken = np.maximum(self.last_hp - hp, 0.0)
        self.last_hp = hp.copy()
        # No other opponent ever gains health, so for them this is the same as the health a step ago
        self.last_enemy_hp = np.minimum(self.last_enemy_hp, enemy_hp)

        obs, opp_obs = self.observe_all()
        v = self.view
        x, z = self.pos[:, 0, 0], self.pos[:, 0, 2]
        fields = {
            "hp": hp,
            "enemy_hp": enemy_hp,
            "dealt": dealt,
            "taken": taken,
            "enemy_healed": healed,
        }
        ev = self.events[:, 0].copy()
        # the enemy's melee hits on us, axe, sword or a zombie, landed or blocked
        fields["enemy_hits"] = self.events[:, 1, EV["hits"]].copy()
        # recording only: their crits on us and our crossbow held loaded
        fields["enemy_crits"] = self.events[:, 1, EV["crits"]].copy()
        fields["crossbow_loaded"] = self.loaded[:, 0].astype(np.int64)
        for name in ("hits", "swings", "crits", "blocked", "shield_breaks", "toggles", "my_blocks", "auto_hits",
                     "auto_crits", "combo_hits", "jump_resets", "whiff_punish"):
            fields[name] = ev[:, EV[name]]
        fields["punish_dealt"] = np.where(self.ev_shield_cd[:, 0] > 0, dealt, 0.0)
        fields["dist"] = js_round(v["dist"][:, 0] * 100) / 100
        # The floor is blocks -15 to 15, so the walls stand at -15 and 16 and the middle is 0.5. Measured from 0 the +x
        # and +z walls and their corners read a block too close
        to_x, to_z = HALF + 0.5 - np.abs(x - 0.5), HALF + 0.5 - np.abs(z - 0.5)
        fields["corner_dist"] = js_round(np.hypot(to_x, to_z) * 100) / 100
        for name in ("back_hits", "my_shield_broken", "shots", "arrow_hits", "arrow_misses", "arrow_combos",
                     "arrow_hit_me", "sword_hits", "loads", "arrows_blocked",
                     "arrows_wasted", "arrow_pickups", "full_hits", "full_sword_hits", "enemy_arrow_pickups",
                     "full_draws", "shots_bow", "arrow_hits_bow", "arrows_wasted_bow", "arrow_hit_me_bow",
                     "arrows_blocked_bow", "arrow_hit_me_down", "arrow_hit_me_late", "arrow_hit_me_side",
                     "arrow_hits_weak_bow", "arrow_hits_full"):
            fields[name] = ev[:, EV[name]]
        fields["shield_up"] = self.shield_up[:, 0].astype(np.int64)
        fields["enemy_weapon"] = WEAPON_NAMES[v["enemyWeapon"][:, 0]]
        fields["enemy_shield_active"] = v["enemyShieldActive"][:, 0].astype(np.int64)
        fields["enemy_still"] = self.enemy_still.copy()
        fields["max_enemy_still"] = self.max_enemy_still.copy()
        fields["finisher"] = self.finishing.astype(np.int64)
        fields["wall_dist"] = js_round(np.minimum(to_x, to_z) * 100) / 100
        # round time in 100 ms steps (decisions at 10 a second)
        fields["steps"] = self.steps.copy() if self.rate == BASE_RATE else self.ticks / TICKS_PER_STEP
        fields["crosshair"] = v["crosshair"][:, 0].astype(np.int64)
        fields["weapon"] = self.weapon[:, 0].astype(np.int64)
        fields["speed"] = np.round(np.hypot(self.vel[:, 0, 0], self.vel[:, 0, 2]) * 20, 2)
        # its own horizontal speed straight away from the enemy where it sees them, blocks a second (minus is toward)
        ax, az = x - self.seen_pos[:, 0, 0], z - self.seen_pos[:, 0, 2]
        gap = np.maximum(np.hypot(ax, az), 1e-9)
        fields["away_speed"] = np.round((self.vel[:, 0, 0] * ax + self.vel[:, 0, 2] * az) / gap * 20, 2)
        fields["sprinting"] = self.c_sprint[:, 0].astype(np.int64)
        fields["airborne"] = (~self.on_ground[:, 0]).astype(np.int64)
        # the look ray meets the enemy within long reach with a clear line (aimed at them, any weapon)
        fields["looking_at"] = v["longShot"][:, 0].astype(np.int64)
        fields["covered"] = v["covered"][:, 0].astype(np.int64)  # behind a pillar from the enemy's eyes
        fields["action"] = self.chosen.copy()
        fields["result"] = result
        # Something to block right now
        enemy_loaded = (self.loaded[:, 1] & (self.weapon[:, 1] == CROSSBOW)) | ((self.mob == "pillager") & (self.mob_state >= 2))
        fields["enemy_threat"] = (v["enemyRangedUse"][:, 0] | enemy_loaded | (v["dist"][:, 0] < THREAT_REACH)
                                  | self.arr_alive[:, 1].any(axis=1)).astype(np.int64)
        # Arrows still flying when a round ends are left out of the hit rates: neither a hit nor a miss is known
        # (they used to count as misses, and the aim drill's distance cutoff ends rounds mid flight). Arrows that
        # already stopped on a block or a shield missed
        if done.any():
            stopped = np.zeros((A, ARROW_SLOTS), dtype=bool)
            stopped[done] = (self.shot_timer[done, 0] > 0) & ~self.arr_alive[done, 0]
            combat.log_shots(self, stopped, 0)
            fields["arrow_misses"] = fields["arrow_misses"] + stopped.sum(axis=1)  # as the bot client
        fields["shot_results"] = np.empty(A, dtype=object)
        fields["shot_aim"] = np.empty(A, dtype=object)
        for a in range(A):
            fields["shot_results"][a] = self.shot_log[a]
            fields["shot_aim"][a] = self.shot_aim[a]
            self.shot_log[a] = []
            self.shot_aim[a] = None
        if self.habit_inputs:
            self.habits.end_step(self)
        self.events[:] = 0

        terminal = terminal_opp = None
        if done.any():
            d_idx = np.flatnonzero(done)
            terminal = obs[d_idx].copy()
            terminal_opp = opp_obs[d_idx].copy()
            self.reset(d_idx)
            sub = view(self, d_idx)
            fresh = observation(self, sub, d_idx)
            obs[d_idx] = fresh[:, 0]
            opp_obs[d_idx] = fresh[:, 1]
            for k, val in sub.items():
                if isinstance(val, tuple):
                    for full, part in zip(v[k], val):
                        full[d_idx] = part
                else:
                    v[k][d_idx] = val
        return obs, opp_obs, fields, done, terminal, terminal_opp


def side(v, s, idx=None):
    """One side's view for the brains, optionally for some arenas only."""
    out = {}
    for k, val in v.items():
        if isinstance(val, tuple):
            out[k] = tuple(x[:, s] if idx is None else x[idx, s] for x in val)
        else:
            out[k] = val[:, s] if idx is None else val[idx, s]
    return out
