"""Random kits and the gear inputs.

Everything here is opt in. A World without kits (World.kits is None, the default) gives every fighter the axe kit
exactly as before, and an environment without gear inputs keeps its 125 number observation.

Kits: each round draws a kit for each side from the chosen list. In about a third of rounds (UNEVEN) the two sides draw
different kits, otherwise both get the same one. A kit fills the 4 weapon slots of the action layout (axe, sword,
crossbow, bow), the offhand shield, the arrows and the armor. A slot the kit leaves empty can not be selected (the
action mask hides it from a learning agent, and the world ignores the switch for scripted bots and copies), and holding
an empty slot fights with a fist (1 damage, 4 attacks a second, like the crossbow and the bow in melee).
The empty hands kit has no weapon at all and a wooden axe lies on the ground between its spawn and the middle of the
arena. Any fighter without an axe that walks over it picks it up (the vanilla item pickup box, the same as arrows), and
it goes into the axe slot.

Weapon numbers are vanilla 1.21: wooden axe 7 damage at 0.8 attacks a second (25 ticks to a full swing), wooden sword
4 at 1.6, diamond axe 9 at 1.0, diamond sword 7 at 1.6, fist 1 at 4. Armor points per piece (helmet, chestplate,
leggings, boots): leather 1 3 2 1, iron 2 6 5 2, diamond 3 8 6 3 plus 2 toughness each.
Durability is not simulated yet, so every item shows full durability.

Gear inputs (GEAR_INPUTS numbers, inserted before the 4 trailing inputs so every older slot keeps its index):
  own inventory table, 10 rows of 4 (present, tier, count, durability), in a fixed order: hotbar slots 1 to 9 hold
    axe, sword, crossbow, bow, arrows and 4 empty rows kept for blocks, buckets and golden apples, then the offhand
    shield. Tier is 0.25 wood or leather, 0.75 iron, 1 diamond (0 for items without one). Count is arrows over 16,
    1 for any other item
  own armor tier per piece, 4
  enemy visible gear: main hand item as 5 flags (fist, axe, sword, crossbow, bow), the main hand tier, the offhand
    shield, the armor tier per piece (4). Real Minecraft shows all of these to every player
  the nearest weapon lying on the ground within GROUND_SEE blocks: there is one, how far forward and how far right
"""

import numpy as np

from .constants import AXE, BOW, CROSSBOW, SWORD

KIT_NAMES = ("axe", "sword", "bow", "crossbow_shield", "wooden", "empty")
UNEVEN = 1 / 3

TIERS = {None: 0.0, "wood": 0.25, "leather": 0.25, "iron": 0.75, "diamond": 1.0}
# (damage, ticks to a full swing) per weapon and tier, 20 / attack speed
MELEE = {("axe", "diamond"): (9.0, 20.0), ("axe", "wood"): (7.0, 25.0),
         ("sword", "diamond"): (7.0, 12.5), ("sword", "wood"): (4.0, 12.5)}
FIST = (1.0, 5.0)
ARMOR_PIECES = {None: (0, 0, 0, 0), "leather": (1, 3, 2, 1), "iron": (2, 6, 5, 2), "diamond": (3, 8, 6, 3)}
TOUGHNESS_PER_PIECE = {"diamond": 2.0}
ARROW_COUNT_SCALE = 16.0

# Each kit: the tier of each of the 4 weapon slots (None for empty, True for the crossbow and the bow), the shield,
# arrows, armor, and whether a wooden axe lies on the ground for it
KITS = {
    "axe": dict(axe="diamond", sword="diamond", crossbow=True, bow=True, shield=True, arrows=6, armor="diamond"),
    "sword": dict(sword="diamond", armor="diamond"),
    "bow": dict(bow=True, arrows=12, armor="diamond"),
    "crossbow_shield": dict(crossbow=True, shield=True, arrows=6, armor="diamond"),
    "wooden": dict(axe="wood", sword="wood", armor="leather"),
    "empty": dict(ground_axe=True),
    # the UHC kit (enchant.py): a kit carries enchantment levels, an armor level on every piece, a weapon level
    # on the sword and the axe, a bow level on the bow, unbreaking on every item
    "uhc": dict(axe="diamond", sword="diamond", crossbow=True, bow=True, shield=True, arrows=6, armor="diamond",
                enchants=dict(protection=2, sharpness=2, power=1, unbreaking=3)),
}
GROUND_AXE = "wood"
GROUND_TOWARD_MIDDLE = (4.0, 7.0)  # blocks from the spawn toward the middle
GROUND_SIDEWAYS = 3.0
GROUND_SEE = 16.0

INVENTORY_ROWS = 10
ROW_FEATURES = 4
GEAR_INPUTS = INVENTORY_ROWS * ROW_FEATURES + 4 + (5 + 1 + 1 + 4) + 3  # 58


def kit_list(names):
    """The kits to draw from: all of them for None or an empty list, else the names given (checked)."""
    if not names:
        return list(KIT_NAMES)
    bad = [n for n in names if n not in KITS]
    if bad:
        raise ValueError(f"no kit called {', '.join(bad)}, the kits are {', '.join(KIT_NAMES)}")
    return list(names)


def draw_kits(rng, names, n, uneven=UNEVEN, floor=0.0):
    """(n, 2) kit numbers (indices into names) for n rounds: side 0 draws any kit, side 1 the same one, except in about
    `uneven` of rounds where it draws a different one (when there is more than one kit to draw from). floor: in about
    that share of rounds both sides get the axe kit, the plain axe duel, and the rest keep the draw above. At 0 (the
    default) the generator is used exactly as before, so old seeds draw the same kits."""
    k = len(names)
    first = rng.integers(0, k, n)
    second = first.copy()
    if k > 1:
        diff = rng.random(n) < uneven
        other = (first + 1 + rng.integers(0, k - 1, n)) % k  # any kit but the first, each equally likely
        second = np.where(diff, other, first)
    if floor > 0:
        axe = check_floor(names, floor)
        duel = rng.random(n) < floor
        first = np.where(duel, axe, first)
        second = np.where(duel, axe, second)
    return np.stack([first, second], axis=1)


def check_floor(names, floor):
    """The axe kit's index in names for a kit floor between 0 and 1, an error when the floor cannot be met."""
    if not 0.0 <= floor <= 1.0:
        raise ValueError(f"the kit floor is a share between 0 and 1, got {floor}")
    if "axe" not in names:
        raise ValueError("a kit floor needs the axe kit among the kits drawn")
    return list(names).index("axe")


def slot_stats(kit):
    """For one kit: has (4,) bool, damage (4,), charge ticks (4,), tier (4,)."""
    has = np.zeros(4, dtype=bool)
    dmg = np.full(4, FIST[0])
    charge = np.full(4, FIST[1])
    tier = np.zeros(4)
    for slot, name in ((AXE, "axe"), (SWORD, "sword")):
        t = kit.get(name)
        if t:
            has[slot] = True
            dmg[slot], charge[slot] = MELEE[(name, t)]
            tier[slot] = TIERS[t]
    for slot, name in ((CROSSBOW, "crossbow"), (BOW, "bow")):
        if kit.get(name):
            has[slot] = True
    return has, dmg, charge, tier


def armor_of(kit):
    """(points per piece (4,), total points, total toughness, tier per piece (4,))."""
    a = kit.get("armor")
    pieces = np.array(ARMOR_PIECES[a], dtype=np.float64)
    tough = TOUGHNESS_PER_PIECE.get(a, 0.0) * 4
    return pieces, float(pieces.sum()), tough, np.full(4, TIERS[a])


def first_slot(has):
    """The slot a fighter holds at the round start: its first weapon in slot order, the axe slot when it has none."""
    return int(np.argmax(has)) if has.any() else AXE
