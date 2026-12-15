"""UHC mechanics behind flags: the healing, food and status effect economy of a UHC fight, plus the hooks the other UHC
modules plug into (uhc_items.py: fishing rod, ender pearls, cobwebs, enchant.py: enchantments and durability). The rules
are written up with their 1.21.11 sources in docs/uhc-ledger.md and checked side by side against the real server by
simterrain.py --probes uhc.

Nothing here runs unless one of the flags below is 1, or the profile MCSIM_UHC_ALL=1, which turns every UHC flag on and
the terrain profile with it. An explicit MCSIM_<name>=0 wins over the profile, so a UHC server (natural regeneration
off) runs MCSIM_UHC_ALL=1 MCSIM_REGEN=0. With every flag off World never builds this object (World.uhc is None) and no
step changes.
  HUNGER      FoodData: food, saturation and exhaustion from sprinting, jumping, swimming, attacking and being hurt,
              starvation at 0 food (the sprint gate on 6 food lives in the vanilla client, a mineflayer bot has none)
  REGEN       the gamerule natural_health_regeneration true: FoodData.tick's two heal branches (needs the food state)
  GAPPLE      golden apples: 32 ticks of eating that slows the inputs to 0.2, then 4 food and 9.6 saturation,
              Regeneration II for 100 ticks (1 health every 25 ticks, the first at once) and Absorption I (4 hearts
              of absorption for 2400 ticks, used up before health, refilled by the next apple)
  POTIONS     drinkable potions (32 ticks) and splash potions (thrown at 0.5 blocks a tick, 20 degrees up, gravity
              0.05, drag 0.99, the splash scales by the distance to its box) of healing, regeneration, swiftness,
              strength, poison and fire resistance, in their plain and strong forms
  ROD, PEARL, COBWEB        in uhc_items.py
  ENCHANTS, DURABILITY      in enchant.py
  PING        a per arena ping baseline above 1 tick with per tick jitter
"""

import math
import os

import numpy as np

from . import combat
from .constants import ARROW_INACCURACY, EYE, PLAYER_H, PLAYER_W

FEATURES = ("HUNGER", "REGEN", "GAPPLE", "POTIONS", "ROD", "PEARL", "COBWEB", "ENCHANTS", "DURABILITY", "PING")


def profile():
    return os.environ.get("MCSIM_UHC_ALL") == "1"


def feature(name):
    """MCSIM_<name>: an explicit 1 or 0 decides, else the profile."""
    v = os.environ.get(f"MCSIM_{name}")
    if v is not None:
        return v == "1"
    return profile()


def on():
    return any(feature(n) for n in FEATURES)


# World.using codes beyond the shield (1), crossbow (2) and bow (3)
EATING, DRINKING = 4, 5
USE_TICKS = 32  # Consumables.defaultFood and defaultDrink: consumeSeconds 1.6
# FoodData (1.21.11) and the server's spigot.yml hunger section (defaults)
FOOD_MAX = 20
SATURATED_REGEN_RATE = 10
UNSATURATED_REGEN_RATE = 80
STARVATION_RATE = 80
EXHAUSTION_CAP = 40.0
EXHAUST_SPRINT = 0.1  # per block sprinted on the ground (sprint-multiplier 0.1 times the centimetres times 0.01)
EXHAUST_SWIM = 0.01  # per block in water
EXHAUST_WALK = 0.0  # other-multiplier
EXHAUST_JUMP = 0.05
EXHAUST_SPRINT_JUMP = 0.2
EXHAUST_ATTACK = 0.1  # combat-exhaustion, the attacker per landed hit
EXHAUST_REGEN = 6.0  # regen-exhaustion, the unsaturated heal
EXHAUST_HURT = {"melee": 0.1, "arrow": 0.1, "thrown": 0.1, "lava": 0.1, "in_fire": 0.1}  # DamageType exhaustion
# Golden apple: Foods.GOLDEN_APPLE nutrition 4, saturation modifier 1.2 (4 times 1.2 times 2), Consumables.GOLDEN_APPLE
GAPPLE_FOOD = 4
GAPPLE_SATURATION = 9.6
# Status effects (MobEffects, MobEffectInstance.tickServer). Index into the duration and amplifier tables
REGENERATION, ABSORPTION, SPEED, STRENGTH, POISON, FIRE_RESISTANCE = range(6)
N_EFFECTS = 6
EFFECT_NAMES = ("regeneration", "absorption", "speed", "strength", "poison", "fire_resistance")
INSTANT_HEALTH = -1
ABSORPTION_PER_LEVEL = 4.0  # AbsorptionMobEffect.onEffectStarted: 4 times (1 plus amplifier)
SPEED_PER_LEVEL = 0.2  # MOVEMENT_SPEED add_multiplied_total 0.2 per level
STRENGTH_PER_LEVEL = 3.0  # ATTACK_DAMAGE add_value 3 per level
# Instant health has no duration (applied at once)
POTIONS = {
    "healing": (INSTANT_HEALTH, 0, 0),
    "strong_healing": (INSTANT_HEALTH, 0, 1),
    "regeneration": (REGENERATION, 900, 0),
    "strong_regeneration": (REGENERATION, 450, 1),
    "swiftness": (SPEED, 3600, 0),
    "strong_swiftness": (SPEED, 1800, 1),
    "strength": (STRENGTH, 3600, 0),
    "strong_strength": (STRENGTH, 1800, 1),
    "poison": (POISON, 900, 0),
    "strong_poison": (POISON, 432, 1),
    "fire_resistance": (FIRE_RESISTANCE, 3600, 0),
}
POTION_NAMES = tuple(POTIONS)
POTION_ID = {n: i for i, n in enumerate(POTION_NAMES)}
# Splash potions (ThrowablePotionItem, AbstractThrownPotion, ThrowableProjectile, ThrownSplashPotion.onHitAsPotion)
SPLASH_SPEED = 0.5
SPLASH_PITCH_UP = 20.0  # degrees added to the look (the pitch offset -20)
SPLASH_GRAVITY = 0.05
SPLASH_DRAG = 0.99
SPLASH_BOX = 0.25
SPLASH_REACH_SQ = 16.0  # a target whose box is within 4 blocks of the potion's box
SPLASH_SLOTS = 4
# Damage kinds and the tags that decide armor and the hurt's exhaustion (the game's damage_type tags)
BYPASSES_ARMOR = frozenset(("fall", "ender_pearl", "magic", "on_fire", "starve"))
DEFAULT_ITEMS = dict(gapples=8, potions={}, pearls=0, rod=0, webs=0)


class Uhc:
    def __init__(self, w):
        A = w.A
        z = lambda dt=np.float64: np.zeros((A, 2), dtype=dt)  # noqa: E731
        self.regen = feature("REGEN")
        self.hunger = feature("HUNGER") or self.regen
        self.gapple = feature("GAPPLE")
        self.potions = feature("POTIONS")
        self.effects_on = self.gapple or self.potions
        # FoodData
        self.food = np.full((A, 2), FOOD_MAX, dtype=np.int64)
        self.saturation = np.full((A, 2), 5.0)
        self.exhaustion = z()
        self.food_timer = z(np.int64)
        # Status effects and absorption
        self.duration = np.zeros((A, 2, N_EFFECTS), dtype=np.int64)
        self.amplifier = np.zeros((A, 2, N_EFFECTS), dtype=np.int64)
        self.absorption = z()
        self.speed_mult = np.ones((A, 2))
        # Items in the hotbar
        self.gapples = z(np.int64)
        self.potion_count = np.zeros((A, 2, len(POTION_NAMES)), dtype=np.int64)
        self.splash_count = np.zeros((A, 2, len(POTION_NAMES)), dtype=np.int64)
        self.use_item = np.full((A, 2), -1, dtype=np.int64)  # -1 nothing, 0 the apple, 1 plus the potion id
        # Splash potions in flight per side: position, velocity, alive, potion id, age
        self.sp_pos = np.zeros((A, 2, SPLASH_SLOTS, 3))
        self.sp_vel = np.zeros((A, 2, SPLASH_SLOTS, 3))
        self.sp_alive = np.zeros((A, 2, SPLASH_SLOTS), dtype=bool)
        self.sp_kind = np.zeros((A, 2, SPLASH_SLOTS), dtype=np.int64)
        self.sp_age = np.zeros((A, 2, SPLASH_SLOTS), dtype=np.int64)
        self.sp_left = np.zeros((A, 2, SPLASH_SLOTS), dtype=bool)  # Projectile.leftOwner
        self.sp_next = z(np.int64)
        # Counters the probes and the ledger read
        self.healed = z()
        self.env_damage = z()
        # the client's move, for the exhaustion of sprinting and jumping (ServerPlayer.checkMovementStatistics)
        self._pos = np.zeros((A, 2, 3))
        self._jumped = np.zeros((A, 2), dtype=bool)
        # The other UHC modules plug in here (each is None unless its flags are on)
        from . import enchant, uhc_items
        self.items = uhc_items.Items(w, self) if uhc_items.on() else None
        self.ench = enchant.Enchant(w, self) if enchant.on() else None
        self._w = w
        self.reset(np.arange(A))

    # Rounds

    def reset(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0:
            return
        self.food[idx] = FOOD_MAX
        self.saturation[idx] = 5.0
        self.exhaustion[idx] = 0.0
        self.food_timer[idx] = 0
        self.duration[idx] = 0
        self.amplifier[idx] = 0
        self.absorption[idx] = 0.0
        self.speed_mult[idx] = 1.0
        self.use_item[idx] = -1
        self.sp_alive[idx] = False
        self.sp_next[idx] = 0
        self.healed[idx] = 0.0
        self.env_damage[idx] = 0.0
        self.give_items(idx)
        if self.items is not None:
            self.items.reset(idx)
        if self.ench is not None:
            self.ench.reset(idx)

    def give_items(self, idx):
        """The UHC items of each side's kit (kits.py KITS entries gapples, potions, splash), the defaults where the
        kit says nothing. A mob gets nothing."""
        w = self.w
        self.gapples[idx] = 0
        self.potion_count[idx] = 0
        self.splash_count[idx] = 0
        for a in idx:
            for s in (0, 1):
                if w.is_mob[a, s]:
                    continue
                kit = self.kit_of(a, s)
                self.gapples[a, s] = kit.get("gapples", DEFAULT_ITEMS["gapples"]) if self.gapple else 0
                if self.potions:
                    for name, n in kit.get("potions", {}).items():
                        self.potion_count[a, s, POTION_ID[name]] = n
                    for name, n in kit.get("splash", {}).items():
                        self.splash_count[a, s, POTION_ID[name]] = n

    def kit_of(self, a, s):
        w = self.w
        if w.kits is None or w.kit_id[a, s] < 0:
            return {}
        from . import kits as kitlib
        return kitlib.KITS[w.kits[w.kit_id[a, s]]]

    @property
    def w(self):
        return self._w

    def bind(self, w):
        self._w = w


    def start_eat(self, w, s, m):
        """Starts eating a golden apple for the players in m that hold one and use nothing. Returns who started."""
        ok = m & (self.gapples[:, s] > 0) & (w.using[:, s] == 0) & (w.health[:, s] > 0)
        if ok.any():
            w.using[:, s] = np.where(ok, EATING, w.using[:, s])
            w.use_ticks[:, s] = np.where(ok, 0, w.use_ticks[:, s])
            w.use_slow[:, s] |= ok
            self.use_item[:, s] = np.where(ok, 0, self.use_item[:, s])
        return ok

    def start_drink(self, w, s, m, potion):
        pid = POTION_ID[potion]
        ok = m & (self.potion_count[:, s, pid] > 0) & (w.using[:, s] == 0) & (w.health[:, s] > 0)
        if ok.any():
            w.using[:, s] = np.where(ok, DRINKING, w.using[:, s])
            w.use_ticks[:, s] = np.where(ok, 0, w.use_ticks[:, s])
            w.use_slow[:, s] |= ok
            self.use_item[:, s] = np.where(ok, 1 + pid, self.use_item[:, s])
        return ok

    def throw_splash(self, w, s, m, potion):
        """ThrowablePotionItem.use: the potion leaves the eye (minus 0.1) along the look turned 20 degrees up at 0.5
        blocks a tick with the arrow's triangle noise, plus the thrower's own velocity (its y only in the air)."""
        pid = POTION_ID[potion]
        ok = m & (self.splash_count[:, s, pid] > 0) & (w.health[:, s] > 0)
        if not ok.any():
            return ok
        A = w.A
        ar = np.arange(A)
        k = self.sp_next[:, s] % SPLASH_SLOTS
        self.sp_next[:, s] = np.where(ok, self.sp_next[:, s] + 1, self.sp_next[:, s])
        self.splash_count[:, s, pid] -= ok
        yaw = w.yaw_srv[:, s]
        pitch = w.pitch[:, s] + math.radians(SPLASH_PITCH_UP)  # the server pitch offset -20 is 20 degrees up
        # mineflayer yaw: 0 looks toward minus z, pi/2 toward minus x (constants.py), pitch positive looks up
        d = np.stack([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)], axis=-1)
        d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
        noise = w.rng.triangular(-ARROW_INACCURACY, 0.0, ARROW_INACCURACY, (A, 3))
        v = (d + noise) * SPLASH_SPEED
        v[:, 0] += w.vel[:, s, 0]
        v[:, 2] += w.vel[:, s, 2]
        v[:, 1] += np.where(w.on_ground[:, s], 0.0, w.vel[:, s, 1])
        start = w.pos[:, s].copy()
        start[:, 1] += EYE - 0.1
        self.sp_pos[ar[ok], s, k[ok]] = start[ok]
        self.sp_vel[ar[ok], s, k[ok]] = v[ok]
        self.sp_alive[ar[ok], s, k[ok]] = True
        self.sp_kind[ar[ok], s, k[ok]] = pid
        self.sp_age[ar[ok], s, k[ok]] = 0
        self.sp_left[ar[ok], s, k[ok]] = False
        return ok

    # Hooks called from World and combat

    def before_move(self, w):
        self._pos[:] = w.pos
        self._jumped[:] = w.c_jump & w.on_ground & (w.jump_ticks == 0) & ~w.is_mob

    def after_move(self, w):
        """ServerPlayer.checkMovementStatistics and jumpFromGround, from the move the client just reported."""
        if not self.hunger:
            return
        d = w.pos - self._pos
        cm = np.round(np.hypot(d[..., 0], d[..., 2]) * 100.0)
        t = w.terrain3d
        in_water = t.cl_water if t is not None else np.zeros_like(w.on_ground)
        cm3 = np.round(np.linalg.norm(d, axis=-1) * 100.0)
        exh = np.where(in_water, EXHAUST_SWIM * cm3 * 0.01,
                       np.where(w.on_ground & w.c_sprint, EXHAUST_SPRINT * cm * 0.01,
                                np.where(w.on_ground, EXHAUST_WALK * cm * 0.01, 0.0)))
        exh = exh + np.where(self._jumped, np.where(w.c_sprint, EXHAUST_SPRINT_JUMP, EXHAUST_JUMP), 0.0)
        self.add_exhaustion(np.where(w.is_mob, 0.0, exh))

    def add_exhaustion(self, amount):
        self.exhaustion[:] = np.minimum(self.exhaustion + amount, EXHAUSTION_CAP)

    def server_tick(self, w):
        for s in (0, 1):
            if self.effects_on:
                self.tick_effects(w, s)
            self.tick_use(w, s)
            if self.hunger:
                self.tick_food(w, s)
        if self.potions:
            self.tick_splash(w)
        if self.items is not None:
            self.items.server_tick(w)
        if self.ench is not None:
            self.ench.server_tick(w)
        if self.effects_on:
            self.speed_mult[:] = 1.0 + SPEED_PER_LEVEL * (self.amplifier[..., SPEED] + 1) * (self.duration[..., SPEED] > 0)
            if w.terrain3d is not None:
                w.terrain3d.fire_res[:] = self.duration[..., FIRE_RESISTANCE] > 0

    def tick_effects(self, w, s):
        """LivingEntity.tickEffects: each active effect applies when shouldApplyEffectTickThisTick(duration) says so,
        then its duration counts down, and it ends at 0 (absorption ends early when the absorption is used up)."""
        D = self.duration[:, s]
        amp = self.amplifier[:, s]
        alive = w.health[:, s] > 0
        # Regeneration: 1 health every 50 >> amplifier ticks while hurt
        every = 50 >> amp[:, REGENERATION]
        regen = (D[:, REGENERATION] > 0) & (D[:, REGENERATION] % every == 0) & (w.health[:, s] < w.max_health[:, s]) & alive
        if regen.any():
            self.heal(w, s, regen, 1.0)
        # Poison: 1 magic damage every 25 >> amplifier ticks, never below 1 health
        every = 25 >> amp[:, POISON]
        poison = (D[:, POISON] > 0) & (D[:, POISON] % every == 0) & (w.health[:, s] > 1.0) & alive
        if poison.any():
            self.hurt_env(w, s, poison, 1.0, "magic")
        # Absorption ends the tick its amount is gone
        gone = (D[:, ABSORPTION] > 0) & (self.absorption[:, s] <= 0.0)
        D[:, ABSORPTION] = np.where(gone, 0, D[:, ABSORPTION])
        D[:] = np.maximum(D - 1, 0)

    def apply_effect(self, w, s, m, effect, duration, amplifier):
        """LivingEntity.addEffect: a new effect starts, a stronger one replaces, a longer one of the same strength
        extends. Absorption refills to its level's amount when it starts or is refreshed (onEffectStarted)."""
        if effect == INSTANT_HEALTH:
            self.heal(w, s, m, float(4 << amplifier))
            return
        D = self.duration[:, s, effect]
        A_ = self.amplifier[:, s, effect]
        stronger = m & (amplifier > A_)
        longer = m & (amplifier == A_) & (duration > D)
        fresh = m & (D <= 0)
        take = stronger | longer | fresh
        self.duration[:, s, effect] = np.where(take, duration, D)
        self.amplifier[:, s, effect] = np.where(take, amplifier, A_)
        if effect == ABSORPTION:
            amount = ABSORPTION_PER_LEVEL * (1 + amplifier)
            self.absorption[:, s] = np.where(take, np.maximum(self.absorption[:, s], amount), self.absorption[:, s])

    def heal(self, w, s, m, amount):
        m = m & (w.health[:, s] > 0)
        new = np.minimum(w.health[:, s] + amount, w.max_health[:, s])
        self.healed[:, s] += np.where(m, new - w.health[:, s], 0.0)
        w.health[:, s] = np.where(m, new, w.health[:, s])

    def tick_use(self, w, s):
        """The 32nd server tick of an eat or drink completes it (LivingEntity.completeUsingItem): the apple feeds and
        gives its effects, the potion gives its effect, the hand is free again."""
        using = w.using[:, s]
        done = ((using == EATING) | (using == DRINKING)) & (w.use_ticks[:, s] >= USE_TICKS) & (w.health[:, s] > 0)
        cancelled = ((using != EATING) & (using != DRINKING)) & (self.use_item[:, s] >= 0)
        if cancelled.any():
            self.use_item[:, s] = np.where(cancelled, -1, self.use_item[:, s])
            w.use_slow[:, s] &= ~cancelled
        if not done.any():
            return
        item = self.use_item[:, s]
        apple = done & (item == 0)
        if apple.any():
            self.gapples[:, s] -= apple
            self.eat_food(s, apple, GAPPLE_FOOD, GAPPLE_SATURATION)
            self.apply_effect(w, s, apple, REGENERATION, 100, 1)
            self.apply_effect(w, s, apple, ABSORPTION, 2400, 0)
        for pid, name in enumerate(POTION_NAMES):
            drink = done & (item == 1 + pid)
            if drink.any():
                self.potion_count[:, s, pid] -= drink
                effect, duration, amp = POTIONS[name]
                self.apply_effect(w, s, drink, effect, duration, amp)
        w.using[:, s] = np.where(done, 0, w.using[:, s])
        w.use_ticks[:, s] = np.where(done, 0, w.use_ticks[:, s])
        w.use_slow[:, s] &= ~done
        self.use_item[:, s] = np.where(done, -1, self.use_item[:, s])

    def eat_food(self, s, m, nutrition, saturation):
        """FoodData.add: food up to 20, saturation up to the food level."""
        food = np.clip(self.food[:, s] + nutrition, 0, FOOD_MAX)
        sat = np.clip(self.saturation[:, s] + saturation, 0.0, food)
        self.food[:, s] = np.where(m, food, self.food[:, s])
        self.saturation[:, s] = np.where(m, sat, self.saturation[:, s])

    def tick_food(self, w, s):
        """FoodData.tick on a normal difficulty server."""
        player = ~w.is_mob[:, s] & (w.health[:, s] > 0)
        exh = self.exhaustion[:, s]
        over = player & (exh > 4.0)
        if over.any():
            self.exhaustion[:, s] = np.where(over, exh - 4.0, exh)
            sat = self.saturation[:, s]
            has_sat = over & (sat > 0.0)
            self.saturation[:, s] = np.where(has_sat, np.maximum(sat - 1.0, 0.0), sat)
            self.food[:, s] = np.where(over & ~has_sat, np.maximum(self.food[:, s] - 1, 0), self.food[:, s])
        hurt = w.health[:, s] < w.max_health[:, s]
        food, sat = self.food[:, s], self.saturation[:, s]
        a = self.regen & (sat > 0.0) & hurt & (food >= FOOD_MAX) & player
        b = ~a & self.regen & (food >= 18) & hurt & player
        c = ~a & ~b & (food <= 0) & player
        timer = self.food_timer[:, s]
        timer = np.where(a | b | c, timer + 1, 0)
        heal_a = a & (timer >= SATURATED_REGEN_RATE)
        if heal_a.any():
            f = np.minimum(sat, 6.0)
            self.heal(w, s, heal_a, f / 6.0)
            self.exhaustion[:, s] = np.minimum(self.exhaustion[:, s] + np.where(heal_a, f, 0.0), EXHAUSTION_CAP)
        heal_b = b & (timer >= UNSATURATED_REGEN_RATE)
        if heal_b.any():
            self.heal(w, s, heal_b, 1.0)
            self.exhaustion[:, s] = np.minimum(self.exhaustion[:, s] + np.where(heal_b, EXHAUST_REGEN, 0.0), EXHAUSTION_CAP)
        starve = c & (timer >= STARVATION_RATE)
        if starve.any():
            # normal difficulty: starvation stops at 1 health
            self.hurt_env(w, s, starve & (w.health[:, s] > 1.0), 1.0, "starve")
        self.food_timer[:, s] = np.where(heal_a | heal_b | starve, 0, timer)

    def tick_splash(self, w):
        """ThrowableProjectile.tick for the splash potions in flight: the hit test along this tick's move against the
        floor, the walls, the blocks and the players, then the move, drag 0.99 and gravity 0.05. A hit splashes
        (ThrownSplashPotion.onHitAsPotion) on every player whose box is within 4 blocks of the potion's box."""
        from . import arena
        for s in (0, 1):
            alive = self.sp_alive[:, s]
            if not alive.any():
                continue
            for k in range(SPLASH_SLOTS):
                m = alive[:, k]
                if not m.any():
                    continue
                p = self.sp_pos[:, s, k]
                v = self.sp_vel[:, s, k]
                q = p + v
                hit = np.zeros(w.A, dtype=bool)
                where = q.copy()
                # the floor (y 100 in the arena) and the ceiling
                floor_y = 100.0  # the arena floor (the probes play on the flat floor)
                below = m & (q[:, 1] <= floor_y)
                f = np.where(v[:, 1] < 0, (floor_y - p[:, 1]) / np.where(v[:, 1] == 0, -1e-9, v[:, 1]), 1.0)
                where[below] = (p + v * np.clip(f, 0.0, 1.0)[:, None])[below]
                hit |= below
                # the walls of the arena
                lim = arena.HALF + 0.7
                wall = m & ~hit & ((np.abs(q[:, 0]) > lim) | (np.abs(q[:, 2]) > lim))
                where[wall] = p[wall]
                hit |= wall
                # pillars and placed blocks
                if w.pil_ok.any():
                    frac = arena.pillar_hit(w.pil, w.pil_ok, p, v)
                    pill = m & ~hit & (frac < 1.0)
                    where[pill] = (p + v * frac[:, None])[pill]
                    hit |= pill
                # the players: the other side always, the thrower once the potion has left its box
                for t in (0, 1):
                    box_hit, frac = self.box_hit(w, t, p, v)
                    own = t == s
                    left = self.sp_left[:, s, k]
                    if own:
                        # Projectile.checkLeftOwner: the thrower can be hit only once the potion has left its box
                        self.sp_left[:, s, k] = np.where(m & ~box_hit, True, left)
                    ok = m & ~hit & box_hit & (left if own else np.ones(w.A, dtype=bool)) & (w.health[:, t] > 0)
                    where[ok] = (p + v * frac[:, None])[ok]
                    hit |= ok
                if hit.any():
                    self.splash(w, s, hit, where, self.sp_kind[:, s, k], self.sp_age[:, s, k])
                    self.sp_alive[:, s, k] &= ~hit
                move = m & ~hit
                self.sp_pos[move, s, k] = q[move]
                nv = v * SPLASH_DRAG
                nv[:, 1] -= SPLASH_GRAVITY
                self.sp_vel[move, s, k] = nv[move]
                self.sp_age[:, s, k] += m

    def box_hit(self, w, t, p, v):
        """Where the segment p to p plus v enters player t's box grown by the potion's half width (0.125). Returns
        (hit, fraction along the segment)."""
        hw = PLAYER_W / 2 + SPLASH_BOX / 2
        lo = w.pos[:, t] - [hw, SPLASH_BOX / 2, hw]
        hi = w.pos[:, t] + [hw, PLAYER_H + SPLASH_BOX / 2, hw]
        vv = np.where(v == 0, 1e-12, v)
        t1 = (lo - p) / vv
        t2 = (hi - p) / vv
        tmin = np.max(np.minimum(t1, t2), axis=-1)
        tmax = np.min(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin <= 1.0)
        return hit, np.clip(tmin, 0.0, 1.0)

    def splash(self, w, s, m, where, kinds, ages):
        """ThrownSplashPotion.onHitAsPotion at the hit point: the potion's box there, grown 4, 2, 4 for the search,
        each player whose box (grown by the projectile margin, 0 to 0.3 over the potion's first 9 ticks) lies within
        4 blocks of the potion's box gets the effect scaled by 1 minus distance over 4 (instant health rounded,
        durations rounded and dropped at 20 ticks or less)."""
        margin = np.clip((ages - 2) / 20.0, 0.0, 0.3)  # ProjectileUtil.computeMargin, as combat.arrows_tick reads it
        half = SPLASH_BOX / 2
        for t in (0, 1):
            hw = PLAYER_W / 2 + margin
            dx = np.maximum(0.0, np.maximum((where[:, 0] - half) - (w.pos[:, t, 0] + hw), (w.pos[:, t, 0] - hw) - (where[:, 0] + half)))
            dy = np.maximum(0.0, np.maximum(where[:, 1] - (w.pos[:, t, 1] + PLAYER_H + margin), (w.pos[:, t, 1] - margin) - (where[:, 1] + SPLASH_BOX)))
            dz = np.maximum(0.0, np.maximum((where[:, 2] - half) - (w.pos[:, t, 2] + hw), (w.pos[:, t, 2] - hw) - (where[:, 2] + half)))
            d2 = dx * dx + dy * dy + dz * dz
            reached = m & (d2 < SPLASH_REACH_SQ) & (w.health[:, t] > 0) & ~w.is_mob[:, t]
            if not reached.any():
                continue
            scale = 1.0 - np.sqrt(d2) / 4.0
            for pid, name in enumerate(POTION_NAMES):
                mm = reached & (kinds == pid)
                if not mm.any():
                    continue
                effect, duration, amp = POTIONS[name]
                if effect == INSTANT_HEALTH:
                    amount = np.floor(scale * (4 << amp) + 0.5)
                    self.heal(w, t, mm & (amount > 0), amount)
                else:
                    dur = np.floor(scale * duration + 0.5).astype(np.int64)
                    ok = mm & (dur > 20)
                    # one amplifier per potion kind, so the durations differ per arena only
                    for a in np.flatnonzero(ok):
                        one = np.zeros(w.A, dtype=bool)
                        one[a] = True
                        self.apply_effect(w, t, one, effect, int(dur[a]), amp)

    # Damage

    def reduce(self, w, d, dmg, raw, kind, armor=True):
        """What a hit of `raw` (before armor) takes off player d's health: armor unless the damage type bypasses it,
        the Protection points of its kind (enchant.py, else the kit's flat Protection), absorption first
        (LivingEntity.actuallyHurt), the hurt's exhaustion and the armor's durability. dmg marks the arenas where the
        hit took (the hurt window let it through)."""
        bypass = kind in BYPASSES_ARMOR or not armor
        left = raw if bypass else combat.armor(raw, w.armor_points[:, d], w.armor_toughness[:, d])
        prot = w.protection[:, d] if self.ench is None else self.ench.protection(w, d, kind)
        left = left * (1.0 - prot / 25.0)
        if self.effects_on:
            take = np.where(dmg, np.minimum(left, self.absorption[:, d]), 0.0)
            self.absorption[:, d] = self.absorption[:, d] - take
            left = left - take
        if self.hunger and kind in EXHAUST_HURT:
            self.exhaustion[:, d] = np.minimum(self.exhaustion[:, d] + np.where(dmg & ~w.is_mob[:, d], EXHAUST_HURT[kind], 0.0), EXHAUSTION_CAP)
        if self.ench is not None and not bypass:
            self.ench.hurt_armor(w, d, dmg, raw, kind)
        return left

    def hurt_env(self, w, d, m, amount, kind):
        """LivingEntity.hurtServer for damage with no attacker and no knockback (magic, starvation): the 10 tick
        window, reduce, the hurt event, and with MCSIM_KB_SERVER the server's velocity copy (markHurt)."""
        m = m & (w.health[:, d] > 0)
        if not m.any():
            return
        inv = w.inv_time[:, d] > 10
        last = w.last_hurt[:, d]
        partial = m & inv
        skip = partial & (amount <= last)
        full = m & ~inv
        raw = np.where(partial, amount - last, amount)
        took = m & ~skip
        w.last_hurt[:, d] = np.where(took, amount, last)
        w.inv_time[:, d] = np.where(full, 20, w.inv_time[:, d])
        dmg = took & (raw > 0)
        left = self.reduce(w, d, dmg, raw, kind)
        w.health[:, d] = np.where(dmg, np.maximum(w.health[:, d] - left, 0.0), w.health[:, d])
        self.env_damage[:, d] += np.where(dmg, left, 0.0)
        if full.any():
            combat.on_hurt(w, d, full)
            if w.kb_server:
                combat.schedule_velocity(w, d, full & ~w.is_mob[:, d], w.srv_vel[:, d].copy(), tracker=True)

    def melee_damage(self, w, s, dmg, c, crit):
        """Player.attack: Strength adds 3 a level to the attack damage attribute, so it is scaled by the charge and
        the crit like the weapon's own damage. Sharpness adds after, scaled by the charge alone (enchant.py)."""
        if self.effects_on:
            level = (self.amplifier[:, s, STRENGTH] + 1) * (self.duration[:, s, STRENGTH] > 0)
            extra = STRENGTH_PER_LEVEL * level * (0.2 + c * c * 0.8) * np.where(crit, 1.5, 1.0)
            dmg = dmg + extra
        if self.ench is not None:
            dmg = self.ench.melee_damage(w, s, dmg, c)
        return dmg

    def melee_knockback(self, w, s):
        """Extra knockback strength (Knockback levels, 1.0 each) from the attacker's weapon, (A,)."""
        if self.ench is None:
            return np.zeros(w.A)
        return self.ench.melee_knockback(w, s)

    def post_attack(self, w, s, d, landed, event):
        """After a melee hit from s on d: the attacker's exhaustion, Fire Aspect and the weapon's durability."""
        if self.hunger:
            self.exhaustion[:, s] = np.minimum(self.exhaustion[:, s] + np.where(landed & ~w.is_mob[:, s], EXHAUST_ATTACK, 0.0), EXHAUSTION_CAP)
        if self.ench is not None:
            self.ench.post_attack(w, s, d, landed, event)

    def arrow_base(self, w, s, base):
        """The arrow's damage per block a tick of speed (2.0, plus Power's bonus)."""
        if self.ench is None:
            # per arena like enchant.py's (combat.fire_arrow indexes it), a float crashed every shot under a UHC flag
            # with MCSIM_ENCHANTS off
            return np.full(w.A, base, dtype=np.float64)
        return self.ench.arrow_base(w, s, base)

    def arrow_post(self, w, s, d, full, v):
        """After an arrow from s hit d: Punch, Flame and the bow's durability (enchant.py)."""
        if self.ench is not None:
            self.ench.arrow_post(w, s, d, full, v)

    def protection(self, w, d, kind):
        if self.ench is None:
            return w.protection[:, d]
        return self.ench.protection(w, d, kind)
