"""Enchantments and durability behind MCSIM_ENCHANTS and MCSIM_DURABILITY.
Plugged into uhc.Uhc as .ench and only built when one of its two flags is on, so with both off nothing here runs.

Levels come from the kit: a kits.py KITS entry carries enchants=dict(protection=4, sharpness=5, ...). An armor level
counts on each of the 4 worn pieces (feather_falling on the boots only), a weapon level on the sword and the axe
(sharpness, knockback, fire_aspect), a bow level on the bow (power, punch, flame), unbreaking on every item. A probe
sets a side's levels directly with set_levels (probes_pvp.py, probes_enchant.py). w.protection stays the base the kit's
points add to.

Durability (MCSIM_DURABILITY) is per item and side: diamond helmet 363, chestplate 528, leggings 495, boots 429 (the
ArmorType multipliers 11, 16, 15, 13 times the material's 33, leather 5, iron 15), sword and axe 1561 (ToolMaterial
A hurt that does not bypass armor costs each worn piece max(1, floor(damage over 4)) (LivingEntity.doHurtEquipment
through Player.hurtArmor), a landed melee hit costs the sword 1 and the axe 2 (the Weapon component, ToolMaterial lines
59 and 90), a shot costs the bow 1 (BowItem). Unbreaking skips each point with chance 2L over (5L plus 5) on armor and L
over (L plus 1) on the rest (unbreaking.json remove_binomial). A piece at 0 vanishes: the armor points and toughness are
recomputed from the pieces left, a broken weapon leaves the hand empty (a fist). The shield's and the rod's costs belong
to their own modules, hurt_item is their entry.
"""
import numpy as np

from . import kits as kitlib, uhc
from .constants import AXE, BOW, SWORD

ENCHANTS = ("protection", "fire_protection", "projectile_protection", "blast_protection", "feather_falling",
            "sharpness", "knockback", "fire_aspect", "power", "punch", "flame", "unbreaking")
E = {n: i for i, n in enumerate(ENCHANTS)}
MAX_LEVEL = dict(protection=4, fire_protection=4, projectile_protection=4, blast_protection=4, feather_falling=4,
                 sharpness=5, knockback=2, fire_aspect=2, power=5, punch=2, flame=1, unbreaking=3)
# the damage type tags of the kinds uhc.reduce passes (the game's damage_type tags)
IS_FIRE = ("fire",)
IS_PROJECTILE = ("arrow", "thrown")
IS_FALL = ("fall", "ender_pearl")
IS_EXPLOSION = ("explosion",)
PROTECTION_CAP = 20.0  # CombatRules.getDamageAfterMagicAbsorb: points clamped to 20, then damage times 1 minus points over 25
FIRE_ASPECT_TICKS = 80  # fire_aspect.json ignite 4 s a level, Entity.igniteForSeconds is floor(seconds times 20)
FLAME_TICKS = 100  # the arrow burns 100 ticks (flame.json projectile_spawned) and lights its target 5 s (AbstractArrow.onHitEntity)
PUNCH_PUSH = 0.6  # AbstractArrow.doKnockback: level times 0.6 along the arrow's horizontal direction, 0.1 up
BURNING_TIME_PER_LEVEL = 0.15  # fire_protection.json burning_time add_multiplied_base, on each piece

ITEMS = ("helmet", "chestplate", "leggings", "boots", "sword", "axe", "bow", "shield", "rod")
I = {n: i for i, n in enumerate(ITEMS)}
ARMOR = slice(0, 4)
ARMOR_MULT = (11, 16, 15, 13)
ARMOR_MATERIAL = {"leather": 5, "iron": 15, "diamond": 33}
TOOL = {"wood": 59, "diamond": 1561}
BOW_DURABILITY, SHIELD_DURABILITY, ROD_DURABILITY = 384, 336, 64
WEAPON_COST = {SWORD: 1, AXE: 2}
WEAPON_ITEM = {SWORD: I["sword"], AXE: I["axe"]}


def on():
    return uhc.feature("ENCHANTS") or uhc.feature("DURABILITY")


def kit_levels(kit):
    lv = np.zeros(len(ENCHANTS))
    for name, level in (kit or {}).get("enchants", {}).items():
        if name not in E:
            raise ValueError(f"unknown enchantment {name}")
        lv[E[name]] = min(int(level), MAX_LEVEL[name])
    return lv


def kit_durability(kit):
    """Max durability per item of a kit, 0 where the kit has no such item."""
    d = np.zeros(len(ITEMS))
    if not kit:
        return d
    a = kit.get("armor")
    if a:
        d[ARMOR] = np.array(ARMOR_MULT) * ARMOR_MATERIAL[a]
    for name in ("sword", "axe"):
        if kit.get(name):
            d[I[name]] = TOOL[kit[name]]
    if kit.get("bow"):
        d[I["bow"]] = BOW_DURABILITY
    if kit.get("shield"):
        d[I["shield"]] = SHIELD_DURABILITY
    if kit.get("rod"):
        d[I["rod"]] = ROD_DURABILITY
    return d


def kit_pieces(kit):
    """Armor points and toughness per piece of a kit, (4,) each."""
    a = (kit or {}).get("armor")
    return np.array(kitlib.ARMOR_PIECES[a], dtype=np.float64), np.full(4, kitlib.TOUGHNESS_PER_PIECE.get(a, 0.0))


class Enchant:
    def __init__(self, w, u):
        self.enchants = uhc.feature("ENCHANTS")
        self.durability = uhc.feature("DURABILITY")
        A = w.A
        names = list(w.kits) if w.kits is not None else ["axe"]
        kits = [kitlib.KITS[n] for n in names]
        # per kit tables, the last row is a mob (no enchantments, no items)
        self.levels_table = np.array([kit_levels(k) for k in kits] + [np.zeros(len(ENCHANTS))])
        self.dura_table = np.array([kit_durability(k) for k in kits] + [np.zeros(len(ITEMS))])
        pieces = [kit_pieces(k) for k in kits] + [(np.zeros(4), np.zeros(4))]
        self.piece_points = np.array([p for p, _ in pieces])
        self.piece_tough = np.array([t for _, t in pieces])
        self.override = np.full((A, 2, len(ENCHANTS)), -1.0)  # set_levels, -1 means the kit's level
        self.dura = np.zeros((A, 2, len(ITEMS)))
        self.alive = np.zeros((A, 2, len(ITEMS)), dtype=bool)
        self.fresh = np.ones(A, dtype=bool)  # rows reset since their kit was read (World.reset gives kits after uhc.reset)
        self.burn_given = np.zeros((A, 2), dtype=np.int64)  # burning ticks handed out this round (probes and the ledger)
        self.points_used = np.zeros((A, 2, len(ITEMS)), dtype=np.int64)  # durability points taken this round

    # Rounds

    def reset(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        self.fresh[idx] = True
        self.override[idx] = -1.0
        self.burn_given[idx] = 0
        self.points_used[idx] = 0

    def kit_idx(self, w):
        """(A, 2) row of each side in the tables: its kit, the last row for a mob."""
        if w.kits is None:
            return np.where(w.is_mob, -1, 0)
        return np.where(w.is_mob, -1, w.kit_id)

    def _ensure(self, w):
        """The per round state of the rows reset since the last call, now that World.reset gave them their kits."""
        if not self.fresh.any():
            return
        rows = np.flatnonzero(self.fresh)
        ki = self.kit_idx(w)[rows]
        self.dura[rows] = self.dura_table[ki]
        self.alive[rows] = self.dura[rows] > 0
        self.fresh[rows] = False
        if self.durability:
            # the kit's armor back in full after a piece broke last round (World.reset sets the points only with kits)
            for s in (0, 1):
                m = ~w.is_mob[rows, s]
                r = rows[m]
                if len(r):
                    w.armor_points[r, s] = self.piece_points[ki[m, s]].sum(axis=1)
                    w.armor_toughness[r, s] = self.piece_tough[ki[m, s]].sum(axis=1)

    def server_tick(self, w):
        self._ensure(w)

    def set_levels(self, s, **levels):
        """A probe's levels for side s in every arena (sharpness=5, feather_falling=4, ...), until the next reset."""
        for name, level in levels.items():
            self.override[:, s, E[name]] = min(int(level), MAX_LEVEL[name])

    def lv(self, w, s):
        """(A, N) enchantment levels of side s."""
        self._ensure(w)
        base = self.levels_table[self.kit_idx(w)[:, s]]
        o = self.override[:, s]
        return np.where(o >= 0, o, base)

    # Armor

    def protection(self, w, d, kind):
        """Protection points against damage of this kind: the kit's base plus the worn pieces' enchantments
        (EnchantmentHelper.getDamageProtection: Protection 1 a level, Fire, Projectile and Blast Protection 2 on their
        tags, Feather Falling 3 on is_fall from the boots), capped at 20."""
        base = w.protection[:, d]
        if not self.enchants:
            return base
        lv = self.lv(w, d)
        n = self.alive[:, d, ARMOR].sum(axis=1)
        pts = lv[:, E["protection"]] * n
        if kind in IS_FIRE:
            pts = pts + 2.0 * lv[:, E["fire_protection"]] * n
        if kind in IS_PROJECTILE:
            pts = pts + 2.0 * lv[:, E["projectile_protection"]] * n
        if kind in IS_EXPLOSION:
            pts = pts + 2.0 * lv[:, E["blast_protection"]] * n
        if kind in IS_FALL:
            pts = pts + 3.0 * lv[:, E["feather_falling"]] * self.alive[:, d, I["boots"]]
        return np.minimum(base + pts, PROTECTION_CAP)

    def burning_time(self, w, d):
        """The BURNING_TIME attribute: 1 minus 0.15 a Fire Protection level on each worn piece, never below 0."""
        if not self.enchants:
            return np.ones(w.A)
        n = self.alive[:, d, ARMOR].sum(axis=1)
        return np.maximum(0.0, 1.0 - BURNING_TIME_PER_LEVEL * self.lv(w, d)[:, E["fire_protection"]] * n)

    def ignite(self, w, d, m, ticks):
        """Entity.igniteForTicks on side d where m: LivingEntity scales the ticks by its burning time (ceil) and the
        count only ever goes up. Burning lives in terrain.py, so without MCSIM_TERRAIN nothing burns (the ledger says so)."""
        t = getattr(w, "terrain3d", None)
        if t is None or not m.any():
            return
        eff = np.ceil(np.asarray(ticks, dtype=np.float64) * self.burning_time(w, d)).astype(np.int64)
        lit = m & (eff > 0)
        self.burn_given[:, d] += np.where(lit, eff, 0)
        t.ignite(w, d, lit, eff)

    def hurt_armor(self, w, d, dmg, raw, kind):
        """LivingEntity.doHurtEquipment through Player.hurtArmor: a hurt that reached the armor costs each worn piece
        max(1, floor(damage over 4)), Unbreaking rolled per piece."""
        if not self.durability:
            return
        m = dmg & ~w.is_mob[:, d]
        if not m.any():
            return
        i = np.maximum(1, np.floor(np.where(m, raw, 0.0) / 4.0)).astype(np.int64)
        for item in range(4):
            self.hurt_item(w, d, item, i, m)

    # Items

    def unbreaking_keep(self, w, s, item, amount, m):
        """ItemStack.hurtAndBreak: of `amount` points Unbreaking removes each with its chance (remove_binomial), the
        points left are taken."""
        L = self.lv(w, s)[:, E["unbreaking"]]
        chance = np.where(item < 4, 2.0 * L / (5.0 * L + 5.0), L / (L + 1.0))
        n = np.where(m & (L > 0), amount, 0)
        removed = w.rng.binomial(n, np.where(L > 0, chance, 0.0))
        return np.where(m, amount - removed, 0)

    def hurt_item(self, w, s, item, amount, m):
        """Take `amount` durability from side s's item (an index into ITEMS, a scalar or (A,)) where m, with the
        Unbreaking roll, and break it at 0 (ItemStack.applyDamage, LivingEntity.onEquippedItemBroken)."""
        if not self.durability:
            return
        self._ensure(w)
        A = w.A
        ar = np.arange(A)
        item = np.broadcast_to(np.asarray(item, dtype=np.int64), (A,))
        amount = np.broadcast_to(np.asarray(amount, dtype=np.int64), (A,))
        it = np.maximum(item, 0)
        m = m & (item >= 0) & self.alive[ar, s, it] & ~w.is_mob[:, s]
        if not m.any():
            return
        take = self.unbreaking_keep(w, s, it, amount, m)
        self.dura[ar, s, it] = np.where(m, self.dura[ar, s, it] - take, self.dura[ar, s, it])
        self.points_used[ar, s, it] += np.where(m, take, 0)
        broke = m & (self.dura[ar, s, it] <= 0)
        if broke.any():
            self.alive[ar[broke], s, it[broke]] = False
            self.dura[ar[broke], s, it[broke]] = 0.0
            self.recompute(w, s, broke, it)

    def recompute(self, w, s, broke, item):
        """A broken piece leaves the armor (points and toughness from the pieces still worn), a broken weapon or bow
        leaves an empty hand (kits.py: the slot is gone and fights as a fist)."""
        ki = self.kit_idx(w)[:, s]
        rows = np.flatnonzero(broke & (item < 4))
        if len(rows):
            al = self.alive[rows, s, ARMOR]
            w.armor_points[rows, s] = (self.piece_points[ki[rows]] * al).sum(axis=1)
            w.armor_toughness[rows, s] = (self.piece_tough[ki[rows]] * al).sum(axis=1)
        for slot, idx in WEAPON_ITEM.items():
            rows = np.flatnonzero(broke & (item == idx))
            if len(rows):
                w.has_slot[rows, s, slot] = False
                w.slot_damage[rows, s, slot] = kitlib.FIST[0]
                w.slot_charge[rows, s, slot] = kitlib.FIST[1]
        rows = np.flatnonzero(broke & (item == I["bow"]))
        if len(rows):
            w.has_slot[rows, s, BOW] = False

    # Melee

    def melee_item(self, w, s):
        """The sword or axe side s swings with on the server, (A,) index into ITEMS or -1 (a fist, a bow, a crossbow,
        a broken weapon, a mob)."""
        self._ensure(w)
        wpn = w.srv_weapon[:, s]
        item = np.where(wpn == SWORD, I["sword"], np.where(wpn == AXE, I["axe"], -1))
        held = (item >= 0) & self.alive[np.arange(w.A), s, np.maximum(item, 0)] & ~w.is_mob[:, s]
        return np.where(held, item, -1)

    def melee_damage(self, w, s, dmg, c):
        """Player.attack: f1 = attackStrengthScale times the Sharpness bonus (1, then 0.5 a level), added after the
        crit, whose 1.5 touches only the weapon's damage."""
        if not self.enchants:
            return dmg
        item = self.melee_item(w, s)
        L = self.lv(w, s)[:, E["sharpness"]]
        bonus = np.where((item >= 0) & (L > 0), 1.0 + 0.5 * (L - 1), 0.0)
        return dmg + c * bonus

    def melee_knockback(self, w, s):
        """Player.attack: getKnockback is EnchantmentHelper.modifyKnockback from 0, so Knockback adds 1.0 of strength a
        level to the sprint bonus, and knocks without a sprint (causeExtraKnockback runs for any strength above 0)."""
        if not self.enchants:
            return np.zeros(w.A)
        item = self.melee_item(w, s)
        return np.where(item >= 0, self.lv(w, s)[:, E["knockback"]], 0.0)

    def post_attack(self, w, s, d, landed, event):
        """After Player.attack hurt d: Fire Aspect lights the victim 80 ticks a level on a direct landed hit
        (doPostAttackEffects, fire_aspect.json is_direct) and the weapon pays its Weapon cost (ItemStack.postHurtEnemy)."""
        item = self.melee_item(w, s)
        held = landed & (item >= 0)
        if not held.any():
            return
        if self.enchants:
            L = self.lv(w, s)[:, E["fire_aspect"]]
            self.ignite(w, d, held & (L > 0), FIRE_ASPECT_TICKS * L)
        if self.durability:
            cost = np.where(w.srv_weapon[:, s] == AXE, WEAPON_COST[AXE], WEAPON_COST[SWORD])
            self.hurt_item(w, s, item, cost, held)

    # Arrows

    def bow_item(self, w, s):
        self._ensure(w)
        return (w.weapon[:, s] == BOW) & self.alive[:, s, I["bow"]] & ~w.is_mob[:, s]

    def arrow_base(self, w, s, base):
        """AbstractArrow.onHitEntity: Power adds 1, then 0.5 a level, to the arrow's damage per block a tick of speed
        (EnchantmentHelper.modifyDamage on baseDamage 2.0, before ceil(speed times damage))."""
        base = np.full(w.A, base) if np.ndim(base) == 0 else np.asarray(base)
        if not self.enchants:
            return base
        L = self.lv(w, s)[:, E["power"]]
        return base + np.where(self.bow_item(w, s) & (L > 0), 1.0 + 0.5 * (L - 1), 0.0)

    def bow_shot(self, w, s, m):
        """BowItem.releaseUsing: the bow pays 1 for the shot (combat.fire_arrow)."""
        if self.durability and m is not None:
            self.hurt_item(w, s, I["bow"], 1, m & (w.weapon[:, s] == BOW))

    def arrow_post(self, w, s, d, full, v):
        """uhc.py's hook: Punch and Flame need the arrow's slot and the base knockback, so combat.arrow_hit calls
        arrow_knockback instead and the bow's durability is paid at the shot (bow_shot)."""
        return

    def arrow_knockback(self, w, s, d, k, full, landed, v, nv):
        """After the arrow's base knockback in combat.arrow_hit: Flame lights the target 100 ticks on a hit that hurt
        (igniteForSeconds(5) before the hurt, kept when it took, the arrow itself burning for 100 ticks) and Punch pushes
        it 0.6 a level along the arrow's horizontal direction with 0.1 up (doKnockback, Entity.push on the server's copy,
        so it rides in the same velocity packet). A Punch arrow inside the hurt window pushes in vanilla, here only a full
        hit does. Returns the velocity to schedule."""
        if not self.enchants:
            return nv
        bow = w.arr_bow[:, s, k] & ~w.is_mob[:, s]
        lv = self.lv(w, s)
        flame = landed & bow & (lv[:, E["flame"]] > 0) & (w.arr_age[:, s, k] < FLAME_TICKS)
        self.ignite(w, d, flame, np.full(w.A, FLAME_TICKS))
        L = lv[:, E["punch"]]
        push = full & bow & (L > 0)
        if not push.any():
            return nv
        h = np.hypot(v[:, 0], v[:, 2])
        h = np.where(h > 0, h, 1.0)
        out = nv.copy()
        out[:, 0] = np.where(push, nv[:, 0] + v[:, 0] / h * PUNCH_PUSH * L, nv[:, 0])
        out[:, 1] = np.where(push, nv[:, 1] + 0.1, nv[:, 1])
        out[:, 2] = np.where(push, nv[:, 2] + v[:, 2] / h * PUNCH_PUSH * L, nv[:, 2])
        return out
