"""Numbers the simulator shares with the real game.

Taken from the real game side (the bot client, the arena setup, the scripted players) and from
prismarine-physics, so a change there has to be made here too.
"""

import math
import os

import numpy as np

# Action layout, 11 numbers: forward or back (1 forward, 2 back), left or right (1 left, 2 right), sprint, jump, a yaw
# step, a pitch step, attack (1 a click, 2 two clicks a tick apart), use (shield, bow or crossbow), hotbar slot,
# sneak, and an 11th number this simulator ignores. The fine turns sit at the end of the step lists and work only
# beyond FINE_AIM_BLOCKS: at 25 blocks a player is about 1.4 degrees each side, about one 1.5 degree step
YAW_STEPS = np.array([-90, -45, -20, -10, -4, -1.5, 0, 1.5, 4, 10, 20, 45, 90, 180, -0.5, 0.5, -0.25, 0.25],
                     dtype=np.float64)
PITCH_STEPS = np.array([-40, -20, -8, -3, -1, 0, 1, 3, 8, 20, 40, -0.5, 0.5, -0.25, 0.25], dtype=np.float64)
FINE_STEPS = 4  # the last 4 of each
FINE_AIM_BLOCKS = 9
# weapon (8): 0 keep, 1 axe, 2 sword, 3 crossbow, 4 bow
ACTION_DIMS = [3, 3, 2, 2, len(YAW_STEPS), len(PITCH_STEPS), 3, 2, 5, 2, 2]
IDLE_ACTION = np.array([0, 0, 0, 0, 6, 5, 0, 0, 0, 0, 0], dtype=np.int64)
N_ACTIONS = len(ACTION_DIMS)
# 4 and 5 are simulator only: the archer only shoots (blocking practice), the runner never attacks and moves
# unpredictably (a moving target)
LEVEL_NAMES = ["punching bag", "dodger", "sword fighter", "shield fighter", "archer", "runner"]
ZOMBIE_NAMES = {"minus": "zombie-", "basic": "zombie", "plus": "zombie+", "ultimate": "zombie ultimate", "apex": "zombie apex", "gad": "Gad",
                "skeleton": "skeleton", "skeleton_power": "skeleton Power III", "pillager": "pillager",
                "brute": "brute"}

# Observation layout
GRID = 3
# 9 ranged slots: crossbow 5 (101-105), bow 2 (106 holding, 107 draw), enemy 2 (108 holding a bow, 109 loading
# or drawing). A loading or drawing opponent is a chance to shoot or rush, or bait, so the bot sees it.
# 110 the distance up to 48 blocks (slot 2 stops at 16), 111 to 114 always 0 in this simulator, 115 the enemy
# standing still, 116 the straight line from the eye to the enemy's chest clear of pillars.
# 117 to 119: the nearest arrow lying within 4 blocks that a player could pick up, 117 one if there is one, 118 how
# far forward and 119 how far right, divided by 4. Arrows farther away are not shown
ARROW_SEE_BLOCKS = 4.0
ARROW_SEEN_AFTER = 20  # ticks after landing: the real bridge learned the spot after 21 ticks
# 120: the enemy holds a loaded crossbow. A pillager or player can hold a loaded crossbow for seconds
# before shooting, and without this the bot could not tell a loaded one from an empty one (the blocker blocked 17% of
# the pillager's arrows). Real clients see it on the crossbow item, the bridge reads it the same way
OBS_DIM = 49 + (2 * GRID + 1) ** 2 + 3 + 9 + 7 + 3 + 1 + 4
N_STRATEGY = 4

# Weapons are hotbar slots: 0 axe, 1 sword, 2 crossbow
AXE, SWORD, CROSSBOW, BOW = 0, 1, 2, 3
CHARGE_TICKS = np.array([20.0, 12.5, 5.0, 5.0])  # 20 / attack speed (axe 1.0, sword 1.6, crossbow and bow count as a fist)
BASE_DAMAGE = np.array([9.0, 7.0, 1.0, 1.0])  # diamond axe, diamond sword, fist (crossbow), fist (bow)
ARMOR = 20.0  # full unenchanted diamond
TOUGHNESS = 8.0

# Fight rules from the bot client
REACH = 3.0
LONG_REACH = 30.0
EYE = 1.62
SNEAK_EYE = 1.27  # only used where the server decides (arrow spawn), the bridge always uses 1.62
PLAYER_W = 0.6
PLAYER_H = 1.8
SNEAK_H = 1.5
SHIELD_DISABLE_TICKS = 100
SHIELD_DELAY_TICKS = 5
CROSSBOW_CHARGE_TICKS = 25
# Axe kit: unenchanted diamond armor, diamond axe and sword, shield, bow, crossbow, 6 arrows shared between the bow and
# the crossbow
ARROWS = 6
# Bow: draw by holding use, shoot on release. Vanilla power from draw time t: f = t / 20, (f^2 + 2f) / 3, capped
# at 1, arrow speed 3 blocks a tick at full power, a crit arrow only at full draw
BOW_FULL_TICKS = 20
# Vanilla shoots from 3 ticks, but the server times the draw from when the packets arrive, so a 2 or 3 tick draw on the
# client sometimes shot in real Minecraft and sometimes not. From 4 ticks it always does, below that the bridge cancels
# the draw, and the simulator matches
BOW_MIN_TICKS = 4
BOW_SPEED = 3.0
# Arrows in flight per side, each with its own miss timer (a quick second bow shot used to delete the first arrow)
ARROW_SLOTS = 4
SHOT_MISS_TICKS = 40
# Arrow pickups. Vanilla: an arrow stuck in a block can be
# picked up by any player once it stops shaking (7 ticks), when it is within the player's box grown by 1 block
# sideways and half a block up and down (the arrow's own box is half a block). An arrow that hits a player is
# gone, one stopped by a shield bounces back and drops (about 1.5 blocks toward the shooter here). Zombies never
# pick arrows up.
GROUND_ARROWS = 24  # per arena, the oldest is replaced when full
ARROW_SHAKE_TICKS = 7
PICKUP_REACH_XZ = 1.0 + 0.3 + 0.25  # grown by 1, half the player's width, half the arrow's
PICKUP_BELOW = 0.5 + 0.5  # an arrow (half a block tall, position at its bottom) as far as 1 block below the feet
PICKUP_ABOVE = 0.5  # or up to half a block over the head
BOUNCE_BACK = 1.5
# How the shooter moved at the shot, from its horizontal speed in blocks a tick
MOVE_STATES = ("still", "walking", "sprinting", "airborne")
MOVE_STILL_SPEED = 0.03
MOVE_WALK_SPEED = 0.2

# Rounds, from the real side
TICKS_PER_STEP = 2
STILL_TICKS = 200
# Decision rate: how many decisions a second a bot makes. The real side decides 10 times a second (TICKS_PER_STEP), the
# simulator can also step 1 tick (20 a second) or 2, 1 and 1 ticks (15 a second).
# Every rule below that counts steps is in steps of TICKS_PER_STEP ticks (100 ms), whatever the rate
TICKS_PER_SECOND = 20
BASE_RATE = TICKS_PER_SECOND // TICKS_PER_STEP
DECISION_RATES = (10, 15, 20)
# Round length (good fights can last longer than 60 s). A round with no damage at all after
# CLOCK_STEPS (60 s) is a timeout, otherwise it runs to max_steps (2 min, 1200), and past that only while both fighters
# are at OVERTIME_HP or less, up to half as long again (3 min). The time input stays on the 60 s scale, capped at 1
CLOCK_STEPS = 600
ROUND_STEPS = 1200
OVERTIME_HP = 6.0
# Arenas about 30 by 30 (31 so there is a center block, was 25) and fighters starting at opposite ends, 25 to 27 blocks
# apart (was 10, a crossbow load did not fit before a rusher arrived)
HALF = 15  # the floor is blocks -15..15, so feet stand in x, z from -14.7 to 15.7
SPAWN_X = 13
SPAWN_JITTER_X = 0.5  # 26 +- 1 blocks apart along the arena
SPAWN_JITTER_Z = 2.0
# Mineflayer rounds every look change to 0.15 degree mouse steps (bot.look)
LOOK_STEP = -math.radians(0.15)

# Movement, from prismarine-physics (vanilla values)
GRAVITY = 0.08
AIRDRAG = float(np.float32(0.98))
JUMP_VEL = float(np.float32(0.42))
SPRINT_JUMP_BOOST = 0.2
WALK_SPEED = 0.1
SPRINT_MULT = 1.3
SNEAK_INPUT = 0.3
USE_ITEM_INPUT = 0.2  # the bridge's prismarine-physics patch, for bot clients only (World.item_slow)
GROUND_INERTIA = 0.6 * 0.91
GROUND_ACCEL = 0.1627714 / GROUND_INERTIA ** 3
AIR_INERTIA = 0.91
AIR_ACCEL = 0.02
AIR_SPRINT_ACCEL = 0.02 * 0.3
NEGLIGIBLE = 0.003
JUMP_COOLDOWN = 10
FLOOR_Y = 100.0
CEILING_Y = 105.0

# Arrows, from vanilla AbstractArrow and CrossbowItem
ARROW_SPEED = 3.15
ARROW_GRAVITY = 0.05
ARROW_DRAG = 0.99
ARROW_INACCURACY = 0.0172275
ARROW_BASE_DAMAGE = 2.0
ARROW_HIT_INFLATE = 0.3

# Knockback, from vanilla LivingEntity.knockback and Player.attack
KNOCKBACK = 0.4
SPRINT_KNOCKBACK = 0.5

# Event counters, in the order of the bot client, named like the info keys the real side sends
EVENTS = ["hits", "swings", "crits", "blocked", "shield_breaks", "toggles", "my_blocks", "auto_hits", "auto_crits",
          "combo_hits", "jump_resets", "whiff_punish", "back_hits", "my_shield_broken", "shots", "arrow_hits",
          "arrow_misses", "arrow_combos", "arrow_hit_me", "sword_hits", "loads", "arrows_blocked",
          "arrows_wasted", "arrow_pickups", "full_hits", "full_sword_hits", "enemy_arrow_pickups", "full_draws",
          # the bow's share of the arrow counts, the crossbow's is the total minus these
          "shots_bow", "arrow_hits_bow", "arrows_wasted_bow", "arrow_hit_me_bow", "arrows_blocked_bow",
          # why an arrow that hit us was not blocked: the shield down, raised under 5 ticks (too late, a near block), or
          # up but the arrow came from the back half (a shield covers the front 180 degrees)
          "arrow_hit_me_down", "arrow_hit_me_late", "arrow_hit_me_side",
          # bow arrows that hit without a full draw: a point blank tap is not paid as an arrow hit
          "arrow_hits_weak_bow",
          # arrow hits outside the hurt window, the ones that knock back
          "arrow_hits_full"]
EV = {name: i for i, name in enumerate(EVENTS)}
WEAPON_NAMES = np.array(["axe", "sword", "crossbow", "bow"])

# Zombie apex and Gad hit 15% softer: 16.5 to 14.0. Reach stays 2.3 (a player reaches 3).
CHASER_DAMAGE = 14.0


# Zombie tests (realbot.js MOB_NBT), vanilla 1.21 Zombie and Mob rules on normal difficulty.
# Damage is the zombie's 3 plus the axe (wooden +6, diamond +8), never scaled by a swing charge or a crit.
# Armor counts the zombie's own 2 points: basic adds a leather helmet, plus adds full diamond
# Ultimate: zombie+ with 2 extra hearts, Protection III on all 4 pieces (12 points, so 48% less damage after armor) and
# Strength I for good (+3 damage).
# Zombie-: the negative control to calibrate crossbow and bow aim. No armor at all (its natural 2 points removed), half
# the health (10), 25% slower, wooden axe. speed scales the walking attribute's effect: ground speed goes with the
# attribute squared, so the attribute is 0.23 * sqrt(0.75) and the ground speed is 75%

ZOMBIES = {
    "minus": dict(damage=9.0, armor=0.0, toughness=0.0, protection=0, health=10.0, speed=0.75),
    "basic": dict(damage=9.0, armor=3.0, toughness=0.0, protection=0, health=20.0),
    "plus": dict(damage=11.0, armor=22.0, toughness=8.0, protection=0, health=20.0),
    # 10% less health
    "ultimate": dict(damage=14.0, armor=22.0, toughness=8.0, protection=12, health=21.6),
    # Zombie apex: ultimate's armor and Protection III, 12% faster on the ground.
    "apex": dict(damage=CHASER_DAMAGE, armor=22.0, toughness=8.0, protection=12, health=17.0, speed=1.12, reach=2.3),
    # Gad: zombie apex's armor, health, damage and reach in a chaser that moves like a player. It walks at 3.5 blocks a
    # second (a zombie walks 2.28) and gets faster across rounds, 0.1 blocks a second more every 50 rounds an
    # environment has played, up to 4.2. Now and then it sprints at 5.6 for 1 to 1.5 s, close or far, at random
    "gad": dict(damage=CHASER_DAMAGE, armor=22.0, toughness=8.0, protection=12, health=17.0, speed=3.5 / 2.28, reach=2.3,
                ramp=0.1 / 2.28, ramp_rounds=50, top=4.2 / 2.28, sprint=5.6 / 2.28, sprint_chance=0.004),  # about one sprint every 25 s
    # The brute. It walks straight in and swings every second like any zombie. 20 damage (attack_damage 12 plus the
    # diamond axe's 8) is 8 through our diamond armor, so 3 hits kill us. It walks 3.0 blocks a second (we walk 4.3 and
    # sprint 5.6).
    # Iron armor and no Protection (17 points with its own 2) and 30 health, so our full axe hit takes 4.5.
    "brute": dict(damage=20.0, armor=17.0, toughness=0.0, protection=0, health=30.0, speed=3.0 / 2.28, reach=2.65),
}
UNLOCK_ULTIMATE = 0.8
# Ranged mobs (blocking practice against skeleton like mobs, a plain bow, an enchanted bow and a pillager's crossbow).
# Vanilla 1.21.11 on NORMAL, from the source
RANGED_MOBS = {
    "skeleton": dict(weapon="bow", health=20.0, speed=0.25, eye=1.74, power=0),
    "skeleton_power": dict(weapon="bow", health=20.0, speed=0.25, eye=1.74, power=3),  # Power III
    "pillager": dict(weapon="crossbow", health=24.0, speed=0.35, eye=1.6575, power=0),
}
# A raised shield costs a little while nothing threatens (it stops you attacking), and is free while something does: the
# enemy drawing or loading, holding a loaded crossbow, one of its arrows in flight, or the enemy within this many blocks
# (melee)
THREAT_REACH = 4.5
SKELETON_INTERVAL = 40  # ticks from a shot to the next draw on NORMAL (20 on HARD), then a 20 tick draw
SKELETON_DRAW = 20
SKELETON_RADIUS = 15.0  # stops walking in and strafes within this, with 20 ticks of sight
SKELETON_FOLLOW = 16.0  # follow range: no target beyond it (a pillager's is 32, more than the arena)
SKELETON_FAR, SKELETON_NEAR = 12.99, 7.5  # strafes forward beyond, backward under
PILLAGER_CHARGE = 25
PILLAGER_RADIUS = 8.0  # stands still within this once it has seen the target for 5 ticks
MOB_ARROW_SPEED = 1.6
MOB_SPREAD = 0.0172275 * 6  # inaccuracy 14 - 4 x difficulty, triangle noise per axis on the unit direction
# A mob's push is its input times its speed (a player's is 1 times 0.1): walking in 0.25 x 0.25, strafing 0.5 x
# 0.0625 on each axis, a pillager 0.35 x 0.35 (capped at a walking player's here, the simulator normalizes input
# over 1, so it chases at about 4.3 blocks a second instead of 5.3) or 0.175 x 0.175 while charged
SKELETON_WALK_SCALE = 0.25 * 0.25 / WALK_SPEED
SKELETON_STRAFE_SCALE = 0.5 * 0.0625 / WALK_SPEED
PILLAGER_WALK_SCALE = 1.0
PILLAGER_SLOW_SCALE = 0.175 * 0.175 / WALK_SPEED
ZOMBIE_ATTACK_TICKS = 20  # MeleeAttackGoal waits 20 ticks between attacks
# The real zombie apex and Gad reach with a box, like every vanilla zombie. Their axe's attack_range (max_reach 2.0) is
# checked box to box, so the server lets them hit while our center is within 2.6 blocks on each axis (0.3 + 2.0 + 0.3),
# which is 2.6 straight ahead and up to 3.68 on a diagonal (measured with true server positions: 22 hits, the larger
# axis at most 2.58, the center distance up to 2.90 at 28 degrees). The simulator drew a circle of 2.6 instead. Also
# behind it: the goal restart hit (vanilla MeleeAttackGoal stops when its path is done, starts again on the next tick
# with the attack ready, at most once per 20 ticks), measured as a second hit 11 to 12 ticks after the first in 6 of 9
# real rounds against a still bot
def chaser_box():
    """True when the box reach is on for this process: MCSIM_CHASER_BOX=1, or the v2 profile below."""
    return os.environ.get("MCSIM_CHASER_BOX") == "1" or sim_v2()


CHASER_RESTART_TICKS = 20


# A source read of the 1.21.11 server, each off unless its variable is 1:
# MCSIM_CHASER_CLOSE (rank 1): a zombie walks until it is within 0.45 of its waypoint on each axis (PathNavigation),
#   with no 1.3 stop rule, and an overlapping zombie is pushed off us 0.05 a tick (Entity.push, mob side only).
#   Measured on this server: a still bot, real apex 10 ticks after each hit at 1.27 center to center
#   (76 hits, max 2.42), the simulator 1.89 with 24% beyond 2.6
# MCSIM_CHASER_GOAL (rank 2): MeleeAttackGoal stops when its path is done, the zombie then stands still and does not
#   attack, canUse runs again 20 ticks after its last check on ticks of the right parity, and start() readies the attack
# MCSIM_SRV_VELOCITY (rank 3): knockback on a player starts from the server's copy of its velocity (set by knockback,
#   times 0.98 a tick, zero under 0.003), never from the client's own movement
def sim_fix(name):
    """True when MCSIM_<name>=1, or when the v2 profile (MCSIM_SIM_V2=1) includes the fix."""
    return os.environ.get(f"MCSIM_{name}") == "1" or (sim_v2() and name in V2_FIXES)


# Each off unless its variable is 1:
# MCSIM_KB_SERVER (ledger rows 1, 2, 4): knockback on a player starts from the server's copy of its velocity, which the
#   server runs through its own travel every tick (ground friction 0.546, air 0.91, gravity, zero on landing, the
#   client's jump sets 0.42). A mob or arrow hit is sent by the entity tracker one tick later, after that travel, so a
#   standing bot gets (0.4 x 0.546, (0.361 - 0.08) x 0.98) = (0.218, 0.275), measured packet for packet on this server,
#   and it moves 1 or 2 ticks after the health drop. A player hit is sent at once with the copy restored after it
# MCSIM_CHASER_AI (rows 3, 5, 6, 9, 11): the vanilla goal cycle. The target is found on every other tick with a 1 in 5
#   chance, the attack goal's canUse runs at most once per 20 ticks and is consumed at the mob's first tick, it paths to
#   our block (reach 0) and starts with the attack ready, re-paths every 4 to 10 ticks when we moved a block (reach 1:
#   the block next to ours on its side, or our block on a diagonal approach), stops when the path is done (within 0.45
#   of the last node on each axis), stands still until the next canUse, and attacks on the restart tick. Also the
#   unscaled mob input and Entity.push twice a tick with its real shape. Implies the 0.45 rule of CHASER_CLOSE
# MCSIM_PLAYER_FIX (rows 14, 15, 24): no 0.6 slowdown of the attacker's own client after a sprint hit (only its
#   server copy is slowed), the server's charge restarts at the item switch packet, and a client never sees another
#   entity's position 0 ticks old (1 to 3 for a mob, 1 to 2 for a player)
# MCSIM_ARROW_MARGIN: an arrow's hit box margin grows from 0 to 0.3 over its first 9
#   ticks (ProjectileUtil.computeMargin), instead of the fixed 0.3, so point blank and short shots need the box itself.
#   Confirmed by the pvp side by side tool: the hit rate on a strafing player at 14 blocks moves from 0.52 and
#   0.55 to 0.36 and 0.45 against 0.42 and 0.35 for real, still and walking targets stay at 1.00 in both worlds
# MCSIM_SIM_V2 turns on every fix in V2_FIXES plus the box reach (the one profile flag, --sim-v2 on the tools).
# CHASER_AIR joined the profile: on the 3 real traces it cut the attack interval gap from 0.83 to 0.53 ticks and the
# distance gap from 0.38 to 0.36 blocks with nothing worse (traces/zombie/pushA/sweep-*.md).
# ARROW_MARGIN joined it the same morning
V2_FIXES = ("CHASER_CLOSE", "KB_SERVER", "CHASER_AI", "PLAYER_FIX", "CHASER_AIR", "ARROW_MARGIN", "CORRECT_COPY")
# MCSIM_SIM_SHIELD_CARRY: at a
#   round reset the side that did not die keeps its own shield cooldown count and its estimate of a surviving enemy's
#   (less the 4 teleport ticks), as the bot client does under MCSIM_SHIELD_CARRY, and the dead side starts at 0. The
#   server's count (srv_shield_cd) has always carried for the survivor (an item cooldown survives the teleport that
#   ends a won round, ItemCooldowns is per ServerPlayer). Goes on only together with the bridge flag
# Later fixes, each off unless its variable is 1 (GAD_ATTR and TRACKER_DIRTY stay out of the profile: the tool reads
# them as neutral, GAD_ATTR even 0.4 ticks worse on the first attack, because the real Gad's slower walk is hidden by
# its earlier start in the traces):
# MCSIM_GAD_ATTR: Gad's speeds go through the attribute the bridge sets (gadAttr: 0.23 times the square root of the
#   blocks a second over 2.42) and the attribute squared like apex, so the nominal 3.5 walks 3.37 blocks a second. The
#   real Gad walked 3.33 to 3.45 in every trace and script, the simulated one 3.57 (speed=3.5 / 2.28 in ZOMBIES)
# MCSIM_TRACKER_DIRTY: the entity tracker sends a mob's position at once, not only every 3 ticks, whenever its synched
#   data changed or it was knocked (ServerEntity.sendChanges: isDirty or needsSync): the goal start and stop, the
#   aggressive flag ZombieAttackGoal.tick flips 10 ticks before each attack and at the attack, and our hit. Those ticks
#   the bot sees the mob 1 tick old (the first move seen at 20 to 21 as in the real traces, not 21 to 25)
# MCSIM_TRACKER_HOLD: a client holds the newest position the
#   server sent it. ServerEntity.sendChanges sends on tickCount % updateInterval, or at once when the entity
#   is dirty or needs a sync, and one connection delivers the packets in order, so the view never steps back in time.
#   Without it MCSIM_TRACKER_DIRTY's early send at a 2 tick old phase is followed by a 3 tick old view on the next
#   tick (the plain period resumes), which the real client cannot show. Matters only with TRACKER_DIRTY or a ping
#   jitter (MCSIM_PING_JITTER), the plain period is monotonic already
# MCSIM_CHASER_AIR: GroundPathNavigation.canUpdatePath needs the ground, so while the mob is in the air (knocked by our
#   hit) canUse finds no path and the gate is consumed unless the box already reaches (then one attack with no path and
#   the goal stops at the next full tick), a re-path fails and the next comes 15 ticks later (MeleeAttackGoal.tick), and
#   the path cannot complete (followThePath is skipped), so the mob keeps its forward input until it lands
GAD_ATTR_SCALE = 2.28 / 2.42


def sim_v2():
    return os.environ.get("MCSIM_SIM_V2") == "1"


CHASER_STOP = 0.45  # PathNavigation's per axis waypoint test
MOB_PUSH = 0.05  # Entity.push a tick when the boxes overlap
# The server copy's travel (LivingEntity.travelInAir on a ServerPlayer): friction on the ground, drag in the air
SRV_GROUND_FRICTION = 0.6 * 0.91
SRV_AIR_FRICTION = 0.91
SRV_GRAVITY = 0.08
SRV_Y_DRAG = 0.98
SRV_JUMP = 0.42  # jumpFromGround on the copy when the client leaves the ground going up
KB_TRACKER_DELAY = (1, 2)  # ticks after the hit before a tracker sent velocity packet moves the client
# The goal cycle (MeleeAttackGoal, GoalSelector, NearestAttackableTargetGoal)
GOAL_CHECK_GAP = 20  # canUse at most once per 20 game ticks
TARGET_CHANCE = 0.2  # NearestAttackableTargetGoal interval 10, halved for the every other tick selector
REPATH_MIN, REPATH_SPREAD = 4, 7  # ticks until the next path recalculation, 4 + nextInt(7)
REPATH_FAR, REPATH_VERY_FAR = 5, 10  # added beyond 16 and 32 blocks
REPATH_FAILED = 15  # added when moveTo fails (no path, the mob in the air with MCSIM_CHASER_AIR)
REPATH_CHANCE = 0.05
STROLL_CHANCE = 1 / 60  # WaterAvoidingRandomStrollGoal, interval 120 halved, per full tick while the attack goal is off
STROLL_NO_ACTION = 100  # no stroll once the mob has not been hurt for this many ticks
# Mob.getAttackBoundingBox grows the zombie's box by sqrt(2.04) - 0.6 sideways, and a hit needs that box
# to touch ours, so it reaches about 1.43 blocks center to center along each axis (our reach is 3 from the eye)
ZOMBIE_REACH = math.sqrt(2.04) - 0.6 + PLAYER_W
# A mob's walking input is its speed (0.23) where a player's is 1, times its speed again on the ground
# (0.23 against a walking player's 0.1) and the fixed 0.02 in the air, so it walks at about 53% of a
# walking player (2.3 blocks a second)
ZOMBIE_GROUND_SCALE = 0.23 * 0.23 / WALK_SPEED
ZOMBIE_AIR_SCALE = 0.23
