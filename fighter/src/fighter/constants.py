"""Game constants. SIM_NOTES.md lists the source page for each value."""

from __future__ import annotations

import numpy as np

TICKS_PER_SECOND = 20
TICKS_PER_DECISION = 2

# Player body.
PLAYER_WIDTH = 0.6
PLAYER_HEIGHT = 1.8
EYE_HEIGHT = 1.62
MAX_HEALTH = 20.0
ATTACK_REACH = 3.0

# Living entity motion, in blocks and ticks.
GRAVITY = 0.08
VERTICAL_DRAG = 0.98
AIR_DRAG = 0.91
GROUND_FRICTION = 0.6
GROUND_DRAG = AIR_DRAG * GROUND_FRICTION
MOVEMENT_SPEED = 0.1
SPRINT_MULTIPLIER = 1.3
SNEAK_MULTIPLIER = 0.3
INPUT_SCALE = 0.98
JUMP_VELOCITY = 0.42
SPRINT_JUMP_BOOST = 0.2
AIR_ACCEL = 0.02
AIR_ACCEL_SPRINT = 0.026

# Melee.
FULL_CHARGE_THRESHOLD = 0.848
CRIT_MULTIPLIER = 1.5
HURT_TICKS = 10

# Knockback and falls. Every value fitted to knockback or fall recordings is here.
BASE_KNOCKBACK = 0.4
SPRINT_KNOCKBACK_BONUS = 0.5
KNOCKBACK_ENCHANT_STRENGTH = 0.5
KNOCKBACK_VERTICAL_CAP = 0.4
KNOCKBACK_FROM_SERVER_COPY = True
MINEFLAYER_KNOCKBACK_DELAY = 1
# Share of melee hits whose knockback first moves the victim 0, 1 and 2 ticks after the hit, read directly (the first
# attacker tick after the hit at which the still victim has moved) from 133 real hits with mineflayer clients on the
# bench PC: 52, 35, 10 of 97 in the fight recording (Paper), 13, 4, 1 of 18 on a clean Paper 1.21.11 and
# 8, 6, 4 of 18 on the vanilla 1.21.11 server jar, 73, 45, 15 in all (adapters/landing_split.py in the physics bench).
KNOCKBACK_DELAY_SPLIT = (0.55, 0.34, 0.11)
# Share of projectile and mob hits whose knockback first moves the victim 2 and 3 ticks after the hit under the opt in
# "tracked" timing (movement.MoveConfig.knockback_timing). Such a hit happens in the server's entity tick, after the
# players moved, and the server sends its velocity with the entity tracker of the next tick, so the victim's move
# reaches the server 2 ticks after the hit at the earliest (the tick of a hit read from the arrow's own rows). Read
# from 96 arrow hits on a still mineflayer victim at 5 to 14 blocks on Paper 1.21.11: 78 at 2 and 18 at 3, never 4. The vanilla server jar gave 59, 36 and 1 at 2, 3 and 4 (mean 2.40, Paper 2.19), the live bot plays on Paper.
KNOCKBACK_PROJECTILE_SPLIT = (0.8125, 0.1875)
ATTACKER_SLOWDOWN = 0.6
SHIELD_KNOCKBACK = 0.5
SAFE_FALL = 3.0
FALL_EPSILON = 1e-6
FEATHER_FALLING_POINTS = 3.0

# Shield. The raise count includes the tick of the press, so a shield blocks
# from the fifth tick after it.
SHIELD_RAISE_TICKS = 6
SHIELD_DISABLE_TICKS = 100
# Share of raises that block one tick sooner, from the fourth tick after the press. The server counts its own ticks
# between the raise packet and the hit packet (5 needed), and two clients' packets reach it on timers with their own
# phase and jitter, so a hit sent 4 client ticks after the raise met 5 server ticks in 6 of 17 real runs (physics bench
# 2 of 5 on the bench, 2 of 6 on a clean Paper 1.21.11, 2 of 6 on the vanilla 1.21.11 server jar). Each
# raise draws its own phase.
SHIELD_FAST_RAISE_CHANCE = 0.35
# Attack charge phase (opt in, SimConfig.charge_phase or FIGHTER_CHARGE_PHASE=1). The server counts its own ticks of
# charge between the swing that reset it and the hit packet, so a hit sent k client ticks after the swing met k - 1,
# k or k + 1 server ticks. Shares of -1, 0 and +1 ticks from the c4m-fidelity check (k = 2 to 12, 132
# hits: Paper 8, 51, 7 and the vanilla server jar 14, 28, 24, the one +2 counted as +1).
CHARGE_PHASE_SPLIT = (0.167, 0.598, 0.235)

# Arrows.
ARROW_GRAVITY = 0.05
ARROW_DRAG = 0.99
ARROW_BASE_DAMAGE = 2.0
BOW_MAX_SPEED = 3.0
BOW_FULL_DRAW_TICKS = 20
BOW_MIN_DRAW_TICKS = 3
CROSSBOW_SPEED = 3.15
CROSSBOW_LOAD_TICKS = 25
CROSSBOW_RELOAD_DELAY = 4
POWER_DAMAGE_PER_LEVEL = 0.5
PUNCH_PER_LEVEL = 0.6
PUNCH_LIFT = 0.1
FLAME_TICKS = 100

# Weapon indices, in the order of the weapon action head.
SWORD = 0
AXE = 1
BOW = 2
CROSSBOW = 3
NUM_WEAPONS = 4

# Melee stats per weapon index. Ranged weapons hit like an empty hand.
WEAPON_DAMAGE = np.array([7.0, 9.0, 1.0, 1.0])
WEAPON_ATTACK_SPEED = np.array([1.6, 1.0, 4.0, 4.0])

# Armor sets as (armor points, toughness).
ARMOR_SETS = {
    "none": (0.0, 0.0),
    "iron": (15.0, 0.0),
    "diamond": (20.0, 8.0),
    "netherite": (20.0, 12.0),
}

# Arena half width in blocks. The floor is at y = 0.
ARENA_HALF_WIDTH = 12.0
