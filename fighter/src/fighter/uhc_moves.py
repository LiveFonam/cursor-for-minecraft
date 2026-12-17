"""The UHC move list of the per fight statistics: what each side does with the kit, and our answers.

The first statistics row (`uhc_stats.FightStats`) counted 8 techniques. A review found the gaps that
mattered by fighting the bot himself: it never built cover, could not handle lava poured from above,
could not counter a player pillaring up, did not look at him and ate in the open under arrows. None
of that could show in 8 columns. This module adds the moves of `docs/uhc-techniques.md` (axe-pvp-bot)
that the simulator can observe, counted the same way as the first 8, for both seats.

Every move is a chance, a taken and a landed count. A chance is a decision where the move was
available, read from the state before the step. Taken is the press, swing or placement that starts
it while the chance is open. Landed is the result the move is for, counted when it happens, which
for a pour or a web can be several decisions after the press. The same counts are kept for the other
seat under a `their_` prefix, so a row says both what the fighter did and what was done to it. The
`answer_` columns are the fighter's counter to a move of theirs, read against the base column named
in `ANSWERS`.

Blocks, webs and fluids do not record who placed them, so the world calls that change a cell
(`place`, `bucket_empty`, `bucket_fill`, `dig`) are wrapped while the statistics are on. A wrapper
only writes 1 tuple to a list when a call succeeds, and `MoveTracker.after` reads that list once per
decision. Nothing here changes a reward, an action or the world.
"""

from __future__ import annotations

import ctypes as ct
import math

import numpy as np

from . import actions as A
from . import constants as C
from . import items as I
from .world import blocks as B

# Windows, in game ticks (20 a second).
LAVA_CREDIT = 100       # a pour lands if the victim touches lava or catches fire this soon after it
WEB_CREDIT = 40         # a placed web lands if the victim is caught this soon after it
WATER_CREDIT = 30       # water at the feet lands if the victim is in water this soon after it
BURN_CREDIT = 300       # fire lit by lava lasts 15 s, so damage and a follow up web stay ours that long
FLIGHT_TICKS = 20       # an arrow this soon after a crossbow stop shot belongs to that shot
ESCAPE_TICKS = 20       # out of enemy lava (and standing) or an enemy web inside 1 s counts as an escape
DOUSE_TICKS = 60        # fire from enemy lava out inside 3 s means water was used
WATER_ESCAPE_TICKS = 40  # out of enemy water and standing on something inside 2 s
ANSWER_TICKS = 40       # what the fighter does in the 2 s after an arrow at range
CROSS_TICKS = 60        # a block placed in water counts toward a crossing for 3 s
WEB_CUT_HOLD = 100      # an enemy web keeps its credit this long for the escape count

# Distances in blocks.
PLACE_REACH = 4.5       # the build reach of uhc.BLOCK_REACH
LAVA_NEAR = 1.5         # the tutorials place lava from about 4 blocks, never inside the own cell
WEB_NEAR = 0.5
WATER_NEAR = 1.5
WATER_FAR = 5.0         # water_runner pours from 2.5 to 5
FEET_SIDE = 2.5         # a water source this close to the victim counts as at its feet
ABOVE_RISE = 1          # a lava source at the victim's head cell or higher flows down onto it
ABOVE_SIDE = 3.0
HEAD_SIDE = 0.8
TOWER_RISE = 1.3        # a jump lifts the feet 1.25, so this much higher is a ledge or a tower
TOWER_GAP = 24.0
LEVEL = 0.5             # feet this close to theirs is level with them
BESIDE = 3.0
HIGH_RISE = 1.5
HIGH_GAP = 12.0
RANGE = 8.0             # an arrow from beyond this is ranged pressure, not a melee exchange
CLOSE_BY = 4.0          # closing this much of the gap after an arrow counts as closing in
AIM_RANGE = 12.0
AIM_OFF = 30.0          # degrees off the chest
FACE_RANGE = 32.0
FACE_AWAY = 90.0        # degrees of yaw, the other player is behind the view (pitch left out, so pillaring is not it)
STUCK_MOVE = 0.05       # forward held and less than this moved in a decision
STUCK_SPELL = 10        # decisions in a row that make a stuck spell
COVER_HEALTH = 12.0     # uhc_scripts.LOW_HEALTH, where the eat and cover scripts start
COVER_GAP = 4.0
PREGAP_GAP = 8.0
APPLE_HIGH = 18.0
APPLE_NEAR = 6.0
XBOW_NEAR = 4.0
XBOW_FAR = 16.0
CLOSING = 0.2           # blocks a decision the gap has to shrink by for a chaser
CROSS_GAP = 3.0
RAY_REACH = 48.0
DEFER = 32              # decisions of aim, facing, height and stuck state folded together in 1 numpy pass
CHEST = C.PLAYER_HEIGHT / 2.0
FULL_CHARGE = 0.848     # the damage multiplier behaviour.py treats as a charged swing

PLACE, POUR, SCOOP, DIG = range(4)

BOTH = (
    "lava_on",
    "stun_lava",
    "lava_above",
    "lava_web",
    "web_on",
    "stun_web",
    "head_web",
    "crit",
    "axe_disable",
    "punish_heal",
    "crossbow_stop",
    "water_on",
    "tower",
    "drain",
    "cap",
    "refill",
    "pregap",
)
OURS = (
    "heal_cover",
    "cover_wall",
    "web_cut",
    "water_cross",
    "tower_climb",
    "tower_shoot",
    "tower_approach",
)
KINDS = ("chances", "taken", "landed")
ANSWERS = {
    "answer_lava_escaped": "their_lava_contacts",
    "answer_lava_doused": "their_lava_on_landed",
    "answer_lava_above_escaped": "their_lava_above_contacts",
    "answer_lava_above_capped": "their_lava_above_landed",
    "answer_web_escaped": "their_web_contacts",
    "answer_water_escaped": "their_water_on_landed",
    "answer_arrows_closed": "range_hit_spells",
    "answer_arrows_covered": "range_hit_spells",
}
TOTALS = (
    "their_lava_contacts",
    "their_lava_above_contacts",
    "their_web_contacts",
    "range_hit_spells",
    "arrows_range_taken",
    "range_damage_taken",
    "fire_damage_dealt",
    "fire_damage_taken",
    "own_lava_burns",
    "eat_decisions",
    "eat_damage",
    "eat_open_bow_decisions",
    "eat_cover_bow_decisions",
    "eat_open_bow_damage",
    "apple_high_hp",
    "apple_near_start",
    "covered_decisions",
    "wall_decisions",
    "water_decisions",
    "stuck_decisions",
    "stuck_spells",
    "aim_checks",
    "aim_error_sum",
    "aim_off_decisions",
    "facing_checks",
    "facing_away_decisions",
)
SIDE_TOTALS = (
    "high_ground_decisions",
    "tower_decisions",
    "placed_blocks",
    "placed_webs",
    "poured_lava",
    "poured_water",
    "scooped",
    "arrows_fired",
    "arrow_hits",
)
KIT = ("kit_apples", "kit_water", "kit_lava", "kit_webs", "kit_blocks", "kit_arrows", "kit_crossbow")
KIT_CODES = (I.GOLDEN_APPLE, I.WATER_BUCKET, I.LAVA_BUCKET, I.COBWEB, I.BLOCK)
FLOAT_TOTALS = {"range_damage_taken", "fire_damage_dealt", "fire_damage_taken", "eat_damage",
                "eat_open_bow_damage", "aim_error_sum"}

MOVE_NOTES = {
    "lava_on": "pouring lava on the other player from 1.5 to 4.5 blocks",
    "stun_lava": "lava poured on a player who is airborne, hurt or shield disabled (the stun lava opener)",
    "lava_above": "lava poured at the other player's head cell or higher so it flows down onto them",
    "lava_web": "a cobweb on a player already in or burning from our lava (the lava web combo)",
    "web_on": "a cobweb placed on the other player",
    "stun_web": "a cobweb placed on a player who is airborne, hurt or shield disabled",
    "head_web": "a cobweb in the other player's head cell",
    "crit": "a falling, charged, aimed swing at a player outside its hurt window",
    "axe_disable": "an axe swing on a raised shield",
    "punish_heal": "damage dealt to a player while it eats",
    "crossbow_stop": "a crossbow shot at a chaser closing from 4 to 16 blocks",
    "water_on": "water poured at the other player's feet",
    "tower": "pillaring onto own blocks until 1.3 blocks or more over the other player",
    "drain": "scooping the other player's poured water or lava with an empty bucket",
    "cap": "a block placed into the other player's poured water or lava (the block cap)",
    "refill": "scooping a source back into an empty bucket",
    "pregap": "a golden apple eaten before first contact",
    "heal_cover": "eating behind cover while low and the other player holds a bow or crossbow",
    "cover_wall": "a wall of own blocks between the fighter and a player holding a bow or crossbow",
    "web_cut": "cutting out of a cobweb with the sword or axe",
    "water_cross": "placing blocks out of water and standing on them",
    "tower_climb": "pillaring up beside a player on a tower until level with it",
    "tower_shoot": "shooting a player who stands on a tower",
    "tower_approach": "walking to the foot of a player's tower",
}

# The decision each column could change. A move without its own entry falls back on the generic
# wording of `uhc_stats.column_decisions`, which names the drill and the move.
OUR_DECISIONS = {
    "lava_on": (
        "how much the lava drills matter, from how often a round puts lava in reach",
        "whether the lava pour needs a drill or a script of its own",
        "whether a poured bucket reaches the body in a fight, or the aim of the pour needs work",
    ),
    "stun_lava": (
        "whether the stun lava combo is worth a drill, from how often a stun and lava in reach meet",
        "whether the fighter links the axe stun to the pour or needs a scripted follow up",
        "whether the stun lava combo works once tried",
    ),
    "lava_above": (
        "how often a round gives the fighter height with lava in hand",
        "whether pouring from height is learned or needs a script",
        "whether lava from height reaches the body",
    ),
    "lava_web": (
        "whether the lava web combo is worth a drill",
        "whether the fighter follows its lava with a web or needs a scripted follow up",
        "whether the lava web combo holds a burning player in place",
    ),
    "web_on": (
        "how much the cobweb drills matter, from how often a web is in reach",
        "whether webbing needs a drill when the fighter holds webs in reach",
        "whether a placed web catches the body or the aim of the web needs work",
    ),
    "stun_web": (
        "whether the stun web is worth a drill of its own",
        "whether the fighter webs on a stun or needs a scripted follow up",
        "whether the stun web catches the body",
    ),
    "head_web": (
        "whether head webs can be learned, from how often a web is in reach",
        "whether the fighter aims webs at the head cell",
        "whether head webs catch the body",
    ),
    "crit": (
        "whether jump timing needs a drill, from how often a crit is possible",
        "whether the melee slot swings on its crit chances",
        "the crit bonus of the reward",
    ),
    "axe_disable": (
        "the weight of the shield opponents in the mix",
        "whether the axe switch on a raised shield (UHC_SMART_AXE) needs training",
        "whether axe swings at shields disable them",
    ),
    "punish_heal": (
        "how often the fighter sees the other player eat, and the weight of apple_shielder",
        "whether the fighter attacks a player who is eating",
        "whether a heal punish lands",
    ),
    "crossbow_stop": (
        "whether a loaded crossbow and a chaser meet often enough to train for",
        "whether the fighter fires its loaded crossbow at a chaser",
        "whether the crossbow stop hits",
    ),
    "water_on": (
        "how often a round puts water in reach of the other player's feet",
        "whether pouring water at the feet is learned or needs a script",
        "whether water at the feet catches the other player",
    ),
    "tower": (
        "whether towering belongs in the fighter's options",
        "whether the fighter pillars when it holds blocks",
        "whether a started tower gets the fighter above the other player",
    ),
    "drain": (
        "whether bucket drains come up often enough to train for",
        "whether the fighter scoops the other player's water",
        "the drain terms of the reward plan in uhc-techniques.md",
    ),
    "cap": (
        "whether block caps come up often enough to train for",
        "whether the fighter blocks over the other player's water or lava",
        "the cap terms of the reward plan in uhc-techniques.md",
    ),
    "refill": (
        "whether the water reserve script (UHC_WATER_RESERVE) has anything to do",
        "whether the fighter picks its buckets back up",
        "the bucket economy term of the reward plan (net buckets lost)",
    ),
    "pregap": (
        "how often a round leaves time to eat before contact",
        "whether a pregap script is needed",
        "the pregap term of the reward plan",
    ),
    "heal_cover": (
        "whether the cover and eat scripts have a situation to fire in",
        "whether the fighter eats behind cover or in the open under a bow",
        "whether eating behind cover finishes the apple, and so the eat safe range (UHC_EAT_RANGE)",
    ),
    "cover_wall": (
        "whether the cover script (off with UHC_NO_COVER) has a situation to fire in",
        "whether the cover script or the network places blocks toward the archer",
        "whether a built wall blocks the line of fire, and so whether the cover script should come back on",
    ),
    "web_cut": (
        "how often the fighter sits in a web with a blade in hand",
        "whether the fighter digs at the web instead of walking",
        "whether cutting webs belongs in the web escape drill",
    ),
    "water_cross": (
        "how often the fighter wades with blocks in hand",
        "whether the water bridge script (UHC_WATER_BRIDGE) or the network places blocks in water",
        "whether placed blocks get the fighter out of the water",
    ),
    "tower_climb": (
        "the weight of tower_archer, far_tower_archer and lava_dropper in the mix",
        "whether the chase up script (UHC_ANTI_TOWER) fires against a tower",
        "whether the chase up script ends level with the player on the tower",
    ),
    "tower_shoot": (
        "how often the fighter holds a loaded bow or crossbow under a tower",
        "whether the shoot up script (UHC_ANTI_TOWER) fires against a tower",
        "whether arrows at a tower land, and so whether shooting should replace climbing",
    ),
    "tower_approach": (
        "how often the fighter is away from a tower it should reach",
        "whether the approach tower script (UHC_ANTI_TOWER) walks to the tower",
        "whether the fighter reaches the foot of a tower",
    ),
}
THEIR_DECISIONS = {
    "lava_on": (
        "the weight of the lava pouring opponents (bucket_user, lava_dropper) in the mix",
        "whether the lava pouring opponents really pour, before a win rate against them is trusted",
        "whether lava escape and douse need more training, from how often lava reaches the fighter",
    ),
    "stun_lava": (
        "whether any opponent in the mix models the stun lava opener",
        "whether a stun lava opponent pours on the stun",
        "whether the fighter needs a drill against lava under a stun",
    ),
    "lava_above": (
        "the weight of lava_dropper in the mix",
        "whether lava_dropper really pours from its pillar",
        "whether the lava dodge script (UHC_LAVA_DODGE) belongs on in training",
    ),
    "lava_web": (
        "whether any opponent in the mix models the lava web combo",
        "whether a lava web opponent follows its lava with a web",
        "whether the fighter needs a drill against the lava web combo",
    ),
    "web_on": (
        "the weight of web_trapper and kit_fighter in the mix",
        "whether the web opponents really place webs",
        "whether web escape needs more training",
    ),
    "stun_web": (
        "whether the web opponents web on a stun",
        "whether the web opponents web on a stun",
        "whether the fighter needs a drill against the stun web",
    ),
    "head_web": (
        "whether any opponent models the head web",
        "whether any opponent aims webs at the head cell",
        "whether the fighter needs a drill against head webs",
    ),
    "crit": (
        "whether the melee opponents give the fighter crits to defend against",
        "whether the melee opponents jump for crits",
        "whether shield timing against crits needs training",
    ),
    "axe_disable": (
        "how often the fighter holds a raised shield into an axe",
        "whether the opponents punish a raised shield with the axe",
        "whether the drop shield against an axer script (UHC_SMART_AXE) belongs on",
    ),
    "punish_heal": (
        "how often the fighter eats where it can be hit",
        "whether the opponents punish a heal",
        "the eat safe range of the eat script (UHC_EAT_RANGE) and whether the cover script belongs on",
    ),
    "crossbow_stop": (
        "how often the fighter chases a player holding a loaded crossbow",
        "whether any opponent fires a crossbow at a chaser",
        "whether the fighter needs to weave in on a loaded crossbow",
    ),
    "water_on": (
        "the weight of water_runner in the mix",
        "whether water_runner really pours at the fighter's feet",
        "whether the water bridge (UHC_WATER_BRIDGE) and swim out scripts belong on in training",
    ),
    "tower": (
        "the weight of tower_archer, far_tower_archer and lava_dropper in the mix",
        "whether the tower opponents really pillar",
        "whether the anti tower scripts (UHC_ANTI_TOWER) belong on in training",
    ),
    "drain": (
        "how often the fighter leaves its own water in reach of the other player",
        "whether any opponent drains the fighter's water",
        "whether the fighter needs to guard its water source",
    ),
    "cap": (
        "how often the fighter leaves its own fluid in reach of the other player",
        "whether any opponent blocks over the fighter's fluids",
        "whether the fighter needs to guard its fluids",
    ),
    "refill": (
        "whether the opponents carry a bucket economy",
        "whether the opponents pick their buckets back up (lava_dropper scoops)",
        "whether the opponents' buckets last the round",
    ),
    "pregap": (
        "how often an opponent has time to eat before contact",
        "whether any opponent pregaps",
        "whether the fighter should rush a pregapping opponent",
    ),
}
ANSWER_DECISIONS = {
    "answer_lava_escaped": "whether the leave lava script and the lava escape drill work against poured lava",
    "answer_lava_doused": "whether the douse script fires after enemy lava",
    "answer_lava_above_escaped": "whether the lava dodge script (UHC_LAVA_DODGE) gets the fighter out from under lava poured from height",
    "answer_lava_above_capped": "whether the fighter blocks over lava poured from height, and so whether the cap move needs a drill",
    "answer_web_escaped": "whether the web escape drill transfers to enemy webs",
    "answer_water_escaped": "whether the swim out and water bridge scripts work against water poured at the feet",
    "answer_arrows_closed": "whether the close in script (UHC_CLOSE_IN) answers an archer",
    "answer_arrows_covered": "whether the cover script answers an archer",
}
TOTAL_DECISIONS = {
    "their_lava_contacts": "the base the lava escape rate is read against, and the weight of the lava opponents",
    "their_lava_above_contacts": "the base the lava from height escape rate is read against",
    "their_web_contacts": "the base the web escape rate is read against",
    "range_hit_spells": "the base the archer answers are read against, and the weight of the archers in the mix",
    "arrows_range_taken": "the weight of archer, tower_archer and water_runner in the mix",
    "range_damage_taken": "whether arrows at range decide rounds, and so whether the cover and close in scripts belong on",
    "fire_damage_dealt": "the fire damage dealt term of the reward plan (credited to whoever placed the lava)",
    "fire_damage_taken": "the burning hazard weight and the douse script",
    "own_lava_burns": "whether the fighter sets itself on fire, and the own lava penalty of the reward plan",
    "eat_decisions": "how many apples the kit should carry and the eat script thresholds",
    "eat_damage": "the damage taken while eating term of the reward plan",
    "eat_open_bow_decisions": "whether the cover script belongs on, from how long the fighter eats in the open under a bow",
    "eat_cover_bow_decisions": "whether the cover script gets used once it is on",
    "eat_open_bow_damage": "whether eating in the open under a bow costs rounds",
    "apple_high_hp": "the wasted heal term of the reward plan (an apple at 18 health or more)",
    "apple_near_start": "the eat safe range (UHC_EAT_RANGE), from apples started with the enemy free within 6 blocks",
    "covered_decisions": "whether cover from the bow is there when it matters (low or eating under a bow, or after an arrow at range), before building a wall is trained",
    "wall_decisions": "whether a wall the fighter built stands while it is low or eating under a bow",
    "water_decisions": "the weight of water_runner and whether the swim out script belongs on",
    "stuck_decisions": "whether the unstick script (UHC_UNSTICK) belongs on in training",
    "stuck_spells": "whether the unstick script (UHC_UNSTICK) belongs on in training",
    "aim_checks": "how to read the aim error columns as rates",
    "aim_error_sum": "whether the network's aim at the chest within 12 blocks needs a drill or the face script (UHC_FACE)",
    "aim_off_decisions": "whether the network's aim at the chest within 12 blocks needs a drill or the face script (UHC_FACE)",
    "facing_checks": "how to read the facing away column as a rate",
    "facing_away_decisions": "whether the face script (UHC_FACE) belongs on in training, since a fighter with the other player behind it (more than 90 degrees of yaw) cannot see a tower start",
}
SIDE_DECISIONS = {
    "high_ground_decisions": "whether the fighter takes the high ground, and the weight of the tower opponents",
    "tower_decisions": "how long the fighter stands on its own tower",
    "placed_blocks": "how many blocks the kit should carry, tracked only and never paid for",
    "placed_webs": "how many cobwebs the kit should carry, tracked only and never paid for",
    "poured_lava": "how many lava buckets the kit should carry, tracked only and never paid for",
    "poured_water": "how many water buckets the kit should carry, tracked only and never paid for",
    "scooped": "the bucket economy term of the reward plan, tracked only and never paid for",
    "arrows_fired": "how many arrows the kit should carry and whether the bow earns its slot",
    "arrow_hits": "whether shots land, and so whether the bow earns its slot",
}
THEIR_SIDE_DECISIONS = {
    "high_ground_decisions": "the weight of the tower opponents and whether the anti tower scripts belong on",
    "tower_decisions": "whether the anti tower scripts (UHC_ANTI_TOWER) belong on in training",
    "placed_blocks": "whether the tower and wall opponents really build",
    "placed_webs": "whether the web opponents really place webs",
    "poured_lava": "whether the lava opponents really pour",
    "poured_water": "whether water_runner really pours",
    "scooped": "whether lava_dropper really scoops its lava back up",
    "arrows_fired": "the weight of the archers in the mix",
    "arrow_hits": "whether the cover and close in scripts belong on in training",
}
KIT_DECISIONS = {
    "kit_apples": "whether a never used apple means the kit lacked it or the fighter ignored it",
    "kit_water": "whether a never used water bucket means the kit lacked it or the fighter ignored it",
    "kit_lava": "whether a never used lava bucket means the kit lacked it or the fighter ignored it",
    "kit_webs": "whether a never used cobweb means the kit lacked it or the fighter ignored it",
    "kit_blocks": "whether a never used block means the kit lacked it or the fighter ignored it",
    "kit_arrows": "whether a never used bow means the kit lacked arrows or the fighter ignored it",
    "kit_crossbow": "whether a never used crossbow means the kit lacked it or the fighter ignored it",
}

# Item codes 1 to 6 are the apple, water, lava, the empty bucket, the cobweb and the block, so 1 slice reads them all.
assert (I.GOLDEN_APPLE, I.WATER_BUCKET, I.LAVA_BUCKET, I.EMPTY_BUCKET, I.COBWEB, I.BLOCK) == (1, 2, 3, 4, 5, 6)
_INV = slice(1, 7)
_B = {name: i for i, name in enumerate(BOTH)}
_O = {name: i for i, name in enumerate(OURS)}
_A = {name: i for i, name in enumerate(ANSWERS)}
_T = {name: i for i, name in enumerate(TOTALS)}
_S = {name: i for i, name in enumerate(SIDE_TOTALS)}
_LAST = -1
_LAVA_COLS = [_B["lava_on"], _B["stun_lava"], _B["lava_above"]]
_WEB_COLS = [_B["lava_web"], _B["web_on"], _B["stun_web"]]
_HEAD_COLS = [_B["web_on"], _B["head_web"]]
_EMPTY_COLS = [_B["drain"], _B["refill"]]
_TOWER_COUNTERS = [_O["tower_climb"], _O["tower_shoot"], _O["tower_approach"]]
_AIM_COLS = [_T[name] for name in ("aim_checks", "aim_error_sum", "aim_off_decisions", "facing_checks",
                                   "facing_away_decisions")]
_STUCK_COLS = [_T["stuck_decisions"], _T["stuck_spells"]]
_CHEST_LIFT = np.array([0.0, CHEST - C.EYE_HEIGHT, 0.0])


def move_columns() -> dict[str, str]:
    """Return every column this module adds to a row, with the decision it could change."""
    out: dict[str, str] = {}
    for name in BOTH:
        for kind, decision in zip(KINDS, OUR_DECISIONS[name]):
            out[f"{name}_{kind}"] = decision
        for kind, decision in zip(KINDS, THEIR_DECISIONS[name]):
            out[f"their_{name}_{kind}"] = decision
    for name in OURS:
        for kind, decision in zip(KINDS, OUR_DECISIONS[name]):
            out[f"{name}_{kind}"] = decision
    out.update(ANSWER_DECISIONS)
    out.update(TOTAL_DECISIONS)
    for name in SIDE_TOTALS:
        out[name] = SIDE_DECISIONS[name]
        out[f"their_{name}"] = THEIR_SIDE_DECISIONS[name]
    out.update(KIT_DECISIONS)
    return out


_HALF = C.PLAYER_WIDTH / 2.0 - 1e-3


def _stands_on(cells: set, x: float, feet: float, z: float) -> bool:
    """Whether 1 of the cells is under the body: the columns under its corners, up to 2 blocks down."""
    top = math.floor(feet - 0.05)
    for cx in {math.floor(x - _HALF), math.floor(x + _HALF)}:
        for cz in {math.floor(z - _HALF), math.floor(z + _HALF)}:
            if (cx, top, cz) in cells or (cx, top - 1, cz) in cells or (cx, top - 2, cz) in cells:
                return True
    return False


class MoveTracker:
    """The move counters of every arena, for both seats, closed into the row of `FightStats.take`.

    Arrays with a seat axis hold seat 0 (the fighter) in column 0 and the other player in column 1.
    The python sets and dicts hold the cells each seat placed, which is what tells a tower, a wall
    and a capped source apart from terrain.
    """

    def __init__(self, n: int):
        self.n = n
        self.both = np.zeros((n, 2, len(BOTH), 3))
        self.ours = np.zeros((n, len(OURS), 3))
        self.answers = np.zeros((n, len(ANSWERS)))
        self.totals = np.zeros((n, len(TOTALS)))
        self.side = np.zeros((n, 2, len(SIDE_TOTALS)))
        self.kit = np.zeros((n, len(KIT)))
        self.log: list[tuple] = []
        self.blocks = [[set() for _ in range(n)] for _ in range(2)]
        self.sources = [[{} for _ in range(n)] for _ in range(2)]
        self.n_blocks = np.zeros((n, 2), dtype=np.int64)
        self.src_live = np.zeros((n, 2), dtype=bool)
        self.src_pos = np.zeros((n, 2, 3))
        self.lava_open = np.zeros((n, 2), dtype=bool)
        self.lava_until = np.full((n, 2), _LAST, dtype=np.int64)
        self.lava_stun = np.zeros((n, 2), dtype=bool)
        self.lava_above = np.zeros((n, 2), dtype=bool)
        self.burn_until = np.full((n, 2), _LAST, dtype=np.int64)
        self.burn_above = np.zeros((n, 2), dtype=bool)
        self.web_open = np.zeros((n, 2), dtype=bool)
        self.web_until = np.full((n, 2), _LAST, dtype=np.int64)
        self.web_stun = np.zeros((n, 2), dtype=bool)
        self.web_head = np.zeros((n, 2), dtype=bool)
        self.web_hold = np.full((n, 2), _LAST, dtype=np.int64)
        self.water_open = np.zeros((n, 2), dtype=bool)
        self.water_until = np.full((n, 2), _LAST, dtype=np.int64)
        self.xbow_until = np.full((n, 2), _LAST, dtype=np.int64)
        self.on_tower = np.zeros((n, 2), dtype=bool)
        self.level = np.zeros(n, dtype=bool)
        self.wall = np.zeros(n, dtype=bool)
        self.gap_prev = np.zeros(n)
        self.lava_at = np.full(n, _LAST, dtype=np.int64)
        self.lava_at_above = np.zeros(n, dtype=bool)
        self.douse_at = np.full(n, _LAST, dtype=np.int64)
        self.web_at = np.full(n, _LAST, dtype=np.int64)
        self.water_at = np.full(n, _LAST, dtype=np.int64)
        self.range_at = np.full(n, _LAST, dtype=np.int64)
        self.range_gap = np.zeros(n)
        self.cross_until = np.full(n, _LAST, dtype=np.int64)
        self.stuck_run = np.zeros(n, dtype=np.int64)
        self.rays: dict | None = None
        self.was: dict = {}
        # Per decision state that only feeds sums, kept raw and folded every DEFER decisions or when a fight
        # closes, since 1 pass over (DEFER, n) arrays costs what 1 decision costs.
        self.k = 0
        self.buf_yaw = np.zeros((DEFER, n))
        self.buf_pitch = np.zeros((DEFER, n))
        self.buf_d = np.zeros((DEFER, n, 3))
        self.buf_gap = np.zeros((DEFER, n))
        self.buf_live = np.zeros((DEFER, n), dtype=bool)
        self.buf_stuck = np.zeros((DEFER, n), dtype=bool)

    # The world calls that change a cell, wrapped once per simulator.

    def attach(self, sim) -> None:
        """Wrap the world's cell changing calls so every successful one is logged with its seat."""
        world = sim.world
        if world is None or "place" in world.__dict__:
            return
        log = self.log
        place, empty, fill, dig = world.place, world.bucket_empty, world.bucket_fill, world.dig

        def placed(block, eye, look, yaw, bodies=None, seat=0, arena=0):
            code, cell = place(block, eye, look, yaw, bodies=bodies, seat=seat, arena=arena)
            if code == 1:
                log.append((arena, seat, PLACE, block, cell))
            return code, cell

        def poured(kind, eye, look, seat=0, arena=0):
            code, cell = empty(kind, eye, look, seat=seat, arena=arena)
            if code == 1:
                log.append((arena, seat, POUR, kind, cell))
            return code, cell

        def scooped(eye, look, seat=0, arena=0):
            kind, cell = fill(eye, look, seat=seat, arena=arena)
            if kind == B.WATER or kind == B.LAVA:
                log.append((arena, seat, SCOOP, kind, cell))
            return kind, cell

        def dug(eye, look, **kw):
            code, out = dig(eye, look, **kw)
            if code == 1:
                log.append((kw.get("arena", 0), kw.get("seat", 0), DIG, out[3] & 0xFF, (out[0], out[1], out[2])))
            return code, out

        world.place = placed
        world.bucket_empty = poured
        world.bucket_fill = scooped
        world.dig = dug
        n = self.n
        rays = {
            "start": np.zeros((n, 2, 3)),
            "ray": np.zeros((n, 2, 3)),
            "direction": np.zeros((n, 2, 3)),
            "hit": np.zeros((n, 2), dtype=np.uint8),
            "cell": np.zeros((n, 2, 3), dtype=np.int32),
            "face": np.zeros((n, 2), dtype=np.int8),
            "dist": np.zeros((n, 2)),
        }
        kinds = {"start": ct.c_double, "direction": ct.c_double, "hit": ct.c_uint8, "cell": ct.c_int32,
                 "face": ct.c_int8, "dist": ct.c_double}
        for name, kind in kinds.items():
            rays[f"p_{name}"] = rays[name].ctypes.data_as(ct.POINTER(kind))
        self.rays = rays

    def start(self, env, idx: np.ndarray) -> None:
        """Clear the named arenas and record the kit of their fresh fight."""
        self.flush()
        sim = env.sim
        for values in (self.both, self.ours, self.answers, self.totals, self.side):
            values[idx] = 0.0
        for values in (self.lava_until, self.burn_until, self.web_until, self.web_hold, self.water_until,
                       self.xbow_until):
            values[idx] = _LAST
        for values in (self.lava_at, self.douse_at, self.web_at, self.water_at, self.range_at, self.cross_until):
            values[idx] = _LAST
        for values in (self.src_live, self.lava_open, self.lava_stun, self.lava_above, self.burn_above,
                       self.web_open, self.web_stun, self.web_head, self.water_open, self.on_tower):
            values[idx] = False
        self.level[idx] = False
        self.wall[idx] = False
        self.lava_at_above[idx] = False
        self.n_blocks[idx] = 0
        self.stuck_run[idx] = 0
        for arena in np.asarray(idx).tolist():
            for seat in (0, 1):
                self.blocks[seat][arena].clear()
                self.sources[seat][arena].clear()
        d = sim.pos[idx, 1] - sim.pos[idx, 0]
        self.gap_prev[idx] = np.hypot(d[:, 0], d[:, 2])
        counts = sim.items.count[idx, 0]
        self.kit[idx, :5] = counts[:, list(KIT_CODES)]
        self.kit[idx, 5] = sim.ammo[idx, 0]
        hands = getattr(sim, "uhc_hands", None)
        self.kit[idx, 6] = hands.crossbow[idx, 0] if hands is not None else 0.0

    # Chances, from the state before the step. Every group is skipped when no arena can offer it, since
    # the cost of this module is the count of small numpy calls a decision and not their size.

    def before(self, env, contact: np.ndarray) -> None:
        sim = env.sim
        items = sim.items
        combat = sim.combat
        now = sim.ticks
        pos = sim.pos
        d = pos[:, 1] - pos[:, 0]
        gap = np.hypot(d[:, 0], d[:, 2])
        g = gap[:, None]
        held = items.count[:, :, _INV] > 0
        has_lava = held[:, :, 2]
        has_web = held[:, :, 4]
        has_block = held[:, :, 5]
        alive = sim.hp > 0.0
        live = alive[:, 0] & alive[:, 1]
        both = live[:, None]
        in_lava = combat.in_lava.copy()
        in_web = combat.in_web.copy()
        in_water = combat.in_water.copy()
        fire = combat.fire.copy()
        ground = sim.on_ground.copy()
        eating = items.use_ticks > 0
        reach = (g <= PLACE_REACH) & both

        chance = np.zeros((self.n, 2, len(BOTH)), dtype=bool)
        if (reach & (has_lava | has_web)).any():
            stunned = (~ground | (sim.hurt_timer > 0) | (sim.shield_disabled > 0))[:, ::-1]
            lava_reach = has_lava & reach
            if lava_reach.any():
                on = lava_reach & (g >= LAVA_NEAR) & ~in_lava[:, ::-1]
                chance[:, :, _B["lava_on"]] = on
                chance[:, :, _B["stun_lava"]] = on & stunned
                chance[:, :, _B["lava_above"]] = lava_reach & ((pos[:, :, 1] - pos[:, ::-1, 1]) >= 1.0)
            web_reach = has_web & reach
            if web_reach.any():
                burned = self.burn_until >= now[:, None]
                if burned.any():
                    chance[:, :, _B["lava_web"]] = web_reach & burned & (in_lava | (fire > 0))[:, ::-1]
                on = web_reach & (g >= WEB_NEAR) & ~in_web[:, ::-1]
                chance[:, :, _HEAD_COLS] = on[:, :, None]
                chance[:, :, _B["stun_web"]] = on & stunned
        if (live & (gap <= C.ATTACK_REACH + 1.0)).any():
            # Free inside `UhcFightEnv._before_step`, which works it out once for the reward and for this.
            aimed = sim.aim_hits() & both
            if aimed.any():
                hurt = sim.hurt_timer > 0
                charged = sim.attack_multiplier() >= FULL_CHARGE
                falling = ~ground & (sim.vel[:, :, 1] < 0.0)
                chance[:, :, _B["crit"]] = aimed & charged & falling & ~hurt[:, ::-1]
                raised = (sim.shield_ticks >= C.SHIELD_RAISE_TICKS) & (sim.shield_disabled == 0) & combat.has_shield
                chance[:, :, _B["axe_disable"]] = aimed & raised[:, ::-1] & (combat.weapon_left[:, :, C.AXE] > 0)
        if eating.any():
            chance[:, :, _B["punish_heal"]] = eating[:, ::-1] & both
        hands = getattr(sim, "uhc_hands", None)
        if hands is not None and sim.loaded.any():
            chaser = ((self.gap_prev - gap) >= CLOSING) & (gap >= XBOW_NEAR) & (gap <= XBOW_FAR)
            chance[:, :, _B["crossbow_stop"]] = sim.loaded & hands.crossbow & chaser[:, None] & both
        chance[:, :, _B["water_on"]] = held[:, :, 1] & (g >= WATER_NEAR) & (g <= WATER_FAR) & ~in_water[:, ::-1] & both
        chance[:, :, _B["tower"]] = has_block & (g <= TOWER_GAP) & ~self.on_tower & both
        if self.src_live.any():
            eyes = sim.eyes()
            near = ((self.src_pos - eyes) ** 2).sum(axis=2) <= PLACE_REACH * PLACE_REACH
            far = ((self.src_pos[:, ::-1] - eyes) ** 2).sum(axis=2) <= PLACE_REACH * PLACE_REACH
            own = self.src_live & near
            theirs = self.src_live[:, ::-1] & far
            chance[:, :, _B["drain"]] = theirs & held[:, :, 3] & both
            chance[:, :, _B["cap"]] = theirs & has_block & both
            chance[:, :, _B["refill"]] = own & held[:, :, 3] & both
        fresh = ~contact
        if fresh.any():
            chance[:, :, _B["pregap"]] = fresh[:, None] & held[:, :, 0] & (combat.absorption <= 0.0) & (g >= PREGAP_GAP) & both

        ours = np.zeros((self.n, len(OURS)), dtype=bool)
        ranged_them = sim.weapon[:, 1] >= C.BOW
        if ranged_them.any():
            shot_at = ranged_them & (gap >= COVER_GAP) & live & (sim.hp[:, 0] <= COVER_HEALTH)
            ours[:, _O["heal_cover"]] = shot_at & held[:, 0, 0]
            ours[:, _O["cover_wall"]] = shot_at & has_block[:, 0]
        if in_web[:, 0].any():
            ours[:, _O["web_cut"]] = in_web[:, 0] & (sim.weapon[:, 0] <= C.AXE) & alive[:, 0]
        if in_water[:, 0].any():
            ours[:, _O["water_cross"]] = in_water[:, 0] & has_block[:, 0] & (gap > CROSS_GAP) & live
        they_tower = self.on_tower[:, 1] & live
        if they_tower.any():
            arrows = sim.ammo[:, 0] > 0
            crossbow = hands.crossbow[:, 0] if hands is not None else np.zeros(self.n, dtype=bool)
            can_shoot = (combat.has_bow[:, 0] & arrows) | (crossbow & (arrows | sim.loaded[:, 0]))
            ours[:, _O["tower_climb"]] = they_tower & has_block[:, 0]
            ours[:, _O["tower_shoot"]] = they_tower & can_shoot
            ours[:, _O["tower_approach"]] = they_tower & (gap > BESIDE)

        self.both[:, :, :, 0] += chance
        self.ours[:, :, 0] += ours
        self.was = {
            "chance": chance,
            "ours": ours,
            "gap": gap,
            "pos": pos.copy(),
            "in_lava": in_lava,
            "in_web": in_web,
            "in_water": in_water,
            "fire": fire,
            "ground": ground,
            "hp": sim.hp.copy(),
            "apples": items.count[:, :, I.GOLDEN_APPLE].copy(),
            "lost": combat.environment_damage.copy(),
            "contact": contact,
            "forward": (np.asarray(env._actions)[:, A.FORWARD] == A.KEY_FORWARD) & ground[:, 0] & ~in_web[:, 0],
        }

    # Taken and landed, from the state after the step and the world log.

    def _stands_on_own(self, arena: int, seat: int, pos) -> bool:
        cells = self.blocks[seat][arena]
        if not cells:
            return False
        x, feet, z = pos.tolist()
        return _stands_on(cells, x, feet, z)

    def _refresh_source(self, arena: int, seat: int) -> None:
        pool = self.sources[seat][arena]
        if pool:
            cell = next(reversed(pool))
            self.src_live[arena, seat] = True
            self.src_pos[arena, seat] = (cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5)
        else:
            self.src_live[arena, seat] = False

    def _read_log(self, sim, now, taken, landed, ours_landed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Turn the world calls of this step into counts and open windows.

        Returns where each seat placed a block under its own body (a pillar), where the fighter placed
        one toward the other player (cover) and where it placed one while in water (a crossing).
        """
        was = self.was
        chance = was["chance"]
        pos = sim.pos
        pillar = np.zeros((self.n, 2), dtype=bool)
        cover = np.zeros(self.n, dtype=bool)
        wet = np.zeros(self.n, dtype=bool)
        side = self.side
        for arena, seat, op, kind, cell in self.log:
            other = 1 - seat
            cx, cy, cz = (int(v) for v in cell)
            ox, ofeet, oz = pos[arena, other]
            if op == PLACE and kind == B.COBWEB:
                side[arena, seat, _S["placed_webs"]] += 1
                if chance[arena, seat, _B["web_on"]]:
                    head = cy == int(np.floor(ofeet)) + 1 and np.hypot(cx + 0.5 - ox, cz + 0.5 - oz) <= HEAD_SIDE
                    self.web_open[arena, seat] = True
                    self.web_until[arena, seat] = now[arena] + WEB_CREDIT
                    self.web_stun[arena, seat] = chance[arena, seat, _B["stun_web"]]
                    self.web_head[arena, seat] = head
                    if head:
                        taken[arena, seat, _B["head_web"]] = True
            elif op == PLACE:
                side[arena, seat, _S["placed_blocks"]] += 1
                self.blocks[seat][arena].add((cx, cy, cz))
                self.n_blocks[arena, seat] += 1
                hit = self.sources[other][arena].pop((cx, cy, cz), None)
                if hit is not None:
                    landed[arena, seat, _B["cap"]] += 1
                    if seat == 0 and hit[1]:
                        self.answers[arena, _A["answer_lava_above_capped"]] += 1
                    self._refresh_source(arena, other)
                if self.sources[seat][arena].pop((cx, cy, cz), None) is not None:
                    self._refresh_source(arena, seat)
                px, pfeet, pz = pos[arena, seat]
                if cx == int(np.floor(px)) and cz == int(np.floor(pz)) and cy < pfeet:
                    pillar[arena, seat] = True
                elif seat == 0:
                    toward = (ox - px) * (cx + 0.5 - px) + (oz - pz) * (cz + 0.5 - pz)
                    if toward > 0.0 and np.hypot(cx + 0.5 - px, cz + 0.5 - pz) <= BESIDE:
                        cover[arena] = True
                if seat == 0 and was["in_water"][arena, 0]:
                    self.cross_until[arena] = now[arena] + CROSS_TICKS
                    wet[arena] = True
            elif op == POUR:
                lava = kind == B.LAVA
                side[arena, seat, _S["poured_lava" if lava else "poured_water"]] += 1
                near = np.hypot(cx + 0.5 - ox, cz + 0.5 - oz)
                above = lava and cy >= int(np.floor(ofeet)) + ABOVE_RISE and near <= ABOVE_SIDE
                self.sources[seat][arena][(cx, cy, cz)] = (lava, above)
                self._refresh_source(arena, seat)
                if lava:
                    self.lava_open[arena, seat] = True
                    self.lava_until[arena, seat] = now[arena] + LAVA_CREDIT
                    self.lava_stun[arena, seat] = chance[arena, seat, _B["stun_lava"]]
                    self.lava_above[arena, seat] = above
                else:
                    px, _pfeet, pz = pos[arena, seat]
                    if near <= FEET_SIDE and np.hypot(cx + 0.5 - px, cz + 0.5 - pz) >= 1.0:
                        self.water_open[arena, seat] = True
                        self.water_until[arena, seat] = now[arena] + WATER_CREDIT
            elif op == SCOOP:
                side[arena, seat, _S["scooped"]] += 1
                if self.sources[other][arena].pop((cx, cy, cz), None) is not None:
                    landed[arena, seat, _B["drain"]] += 1
                    self._refresh_source(arena, other)
                else:
                    landed[arena, seat, _B["refill"]] += 1
                    if self.sources[seat][arena].pop((cx, cy, cz), None) is not None:
                        self._refresh_source(arena, seat)
            elif op == DIG:
                if kind == B.COBWEB:
                    if seat == 0:
                        ours_landed[arena, _O["web_cut"]] += 1
                else:
                    for owner in (0, 1):
                        if (cx, cy, cz) in self.blocks[owner][arena]:
                            self.blocks[owner][arena].discard((cx, cy, cz))
                            self.n_blocks[arena, owner] -= 1
        self.log.clear()
        return pillar, cover, wet

    def _cover(self, sim, need: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Whether blocks stand between their eye and both our eye and our legs, and whether ours do.

        The rays go straight to the kernel with buffers made once, because the wrapper of
        `Arenas.ray_block_many` spends most of its time building pointers rather than tracing.
        """
        wall = np.zeros(self.n, dtype=bool)
        rays = self.rays
        if rays is None:
            return np.zeros(self.n, dtype=bool), wall
        eyes = sim.eyes()
        start = rays["start"]
        start[:, 0] = eyes[:, 1]
        start[:, 1] = eyes[:, 1]
        ray = rays["ray"]
        ray[:, 0] = eyes[:, 0]
        ray[:, 1] = sim.pos[:, 0]
        ray[:, 1, 1] += 0.5
        ray -= start
        length = np.sqrt((ray * ray).sum(axis=2))
        direction = rays["direction"]
        np.divide(ray, np.maximum(length, 1e-6)[:, :, None], out=direction)
        direction[~need] = 0.0
        world = sim.world
        world._lib.ray_block_many(world.handles, self.n, 2, rays["p_start"], rays["p_direction"], RAY_REACH,
                                  rays["p_hit"], rays["p_cell"], rays["p_face"], rays["p_dist"])
        blocked = (rays["hit"] > 0) & (rays["dist"] < length - 0.25)
        covered = blocked[:, 0] & blocked[:, 1] & need
        rows = np.flatnonzero(covered & (self.n_blocks[:, 0] >= 2))
        if len(rows):
            cell = rays["cell"]
            for arena in rows.tolist():
                mine = self.blocks[0][arena]
                wall[arena] = tuple(cell[arena, 0].tolist()) in mine and tuple(cell[arena, 1].tolist()) in mine
        return covered, wall

    def after(self, env, ev: dict[str, np.ndarray]) -> None:
        sim = env.sim
        items = sim.items
        combat = sim.combat
        was = self.was
        chance = was["chance"]
        n = self.n
        now = sim.ticks
        nowc = now[:, None]
        pos = sim.pos
        d = pos[:, 1] - pos[:, 0]
        gap = np.hypot(d[:, 0], d[:, 2])
        alive = sim.hp > 0.0
        live = alive[:, 0] & alive[:, 1]
        in_lava = combat.in_lava
        in_web = combat.in_web
        in_water = combat.in_water
        fire_on = combat.fire > 0
        ate = (was["apples"] - items.count[:, :, I.GOLDEN_APPLE]) > 0
        lost = combat.environment_damage - was["lost"]
        side = self.side
        totals = self.totals
        answers = self.answers

        taken = np.zeros((n, 2, len(BOTH)), dtype=bool)
        landed = np.zeros((n, 2, len(BOTH)))
        ours_landed = np.zeros((n, len(OURS)))
        pillar = cover_place = wet_place = None
        if self.log:
            pillar, cover_place, wet_place = self._read_log(sim, now, taken, landed, ours_landed)

        pressed = env.hands.pressed
        press_lava = press_web = press_apple = None
        if pressed.any():
            code = np.where(pressed, items.input, I.NO_ITEM)
            press_lava = code == I.LAVA_BUCKET
            press_web = code == I.COBWEB
            press_apple = code == I.GOLDEN_APPLE
            taken[:, :, _LAVA_COLS] = press_lava[:, :, None]
            taken[:, :, _WEB_COLS] = press_web[:, :, None]
            taken[:, :, _EMPTY_COLS] = (code == I.EMPTY_BUCKET)[:, :, None]
            taken[:, :, _B["water_on"]] = code == I.WATER_BUCKET
            taken[:, :, _B["cap"]] = code == I.BLOCK
            taken[:, :, _B["pregap"]] = press_apple
        swung = ev["swings"] > 0
        fired = ev["arrows_fired"] > 0
        fired_any = fired.any()
        punish = swung | fired
        if swung.any():
            taken[:, :, _B["crit"]] = swung
            taken[:, :, _B["axe_disable"]] = swung & (sim.weapon == C.AXE)
        if press_lava is not None:
            punish = punish | press_lava | press_web
        taken[:, :, _B["punish_heal"]] = punish
        if fired_any:
            taken[:, :, _B["crossbow_stop"]] = fired & (sim.weapon == C.CROSSBOW)
        if pillar is not None:
            taken[:, :, _B["tower"]] = pillar
        taken &= chance

        # Lava: a pour lands once, on the first decision its victim is in lava or newly on fire.
        lit = fire_on & (was["fire"] <= 0)
        lava_hit = None
        if self.lava_open.any():
            lava_live = self.lava_open & (nowc <= self.lava_until)
            lava_hit = lava_live & (in_lava | lit)[:, ::-1]
            landed[:, :, _B["lava_on"]] += lava_hit
            landed[:, :, _B["stun_lava"]] += lava_hit & self.lava_stun
            landed[:, :, _B["lava_above"]] += lava_hit & self.lava_above
            self.lava_open = lava_live & ~lava_hit
            if lava_hit.any():
                self.burn_until = np.where(lava_hit, nowc + BURN_CREDIT, self.burn_until)
                self.burn_above = np.where(lava_hit, self.lava_above, self.burn_above)
        web_hit = None
        if in_web.any():
            new_web = in_web & ~was["in_web"]
            if new_web.any():
                burned = self.burn_until >= nowc
                if burned.any():
                    landed[:, :, _B["lava_web"]] += (new_web & (in_lava | fire_on))[:, ::-1] & burned
                if self.web_open.any():
                    web_hit = self.web_open & (nowc <= self.web_until) & new_web[:, ::-1]
                    landed[:, :, _B["web_on"]] += web_hit
                    landed[:, :, _B["stun_web"]] += web_hit & self.web_stun
                    landed[:, :, _B["head_web"]] += web_hit & self.web_head
                    self.web_open &= ~web_hit
                    self.web_hold = np.where(web_hit, nowc + WEB_CUT_HOLD, self.web_hold)
        if self.web_open.any():
            self.web_open &= nowc <= self.web_until
        water_hit = None
        if self.water_open.any():
            water_live = self.water_open & (nowc <= self.water_until)
            water_hit = water_live & (in_water & ~was["in_water"])[:, ::-1]
            landed[:, :, _B["water_on"]] += water_hit
            self.water_open = water_live & ~water_hit
        crits = ev["crits"] > 0
        if crits.any():
            landed[:, :, _B["crit"]] += chance[:, :, _B["crit"]] & crits
        breaks = ev["shield_breaks"] > 0
        if breaks.any():
            landed[:, :, _B["axe_disable"]] += breaks
        dealt = ev["damage_dealt"] > 0
        if dealt.any():
            landed[:, :, _B["punish_heal"]] += chance[:, :, _B["punish_heal"]] & dealt
        if fired_any:
            self.xbow_until = np.where(taken[:, :, _B["crossbow_stop"]], nowc + FLIGHT_TICKS, self.xbow_until)
        arrow_hit = ev["arrow_hits"] > 0
        if arrow_hit.any():
            xbow_hit = (nowc <= self.xbow_until) & arrow_hit
            landed[:, :, _B["crossbow_stop"]] += xbow_hit
            self.xbow_until[xbow_hit] = _LAST
            side[:, :, _S["arrow_hits"]] += ev["arrow_hits"]
        if fired_any:
            side[:, :, _S["arrows_fired"]] += ev["arrows_fired"]
        if ate.any():
            landed[:, :, _B["pregap"]] += chance[:, :, _B["pregap"]] & ate

        # Towers: standing on own placed blocks 1.3 or more over the other player.
        rise = pos[:, :, 1] - pos[:, ::-1, 1]
        # A tower holds until the other player is level (LEVEL), so a climber crossing the 1.3 line does not
        # start and end it on every jump.
        maybe = ((rise >= TOWER_RISE) | (self.on_tower & (rise >= LEVEL))) & (self.n_blocks > 0) & alive
        if maybe.any():
            tower = np.zeros((n, 2), dtype=bool)
            for arena, seat in zip(*(where.tolist() for where in np.nonzero(maybe))):
                tower[arena, seat] = self._stands_on_own(arena, seat, pos[arena, seat])
            landed[:, :, _B["tower"]] += tower & ~self.on_tower
            side[:, :, _S["tower_decisions"]] += tower
            self.on_tower = tower
        elif self.on_tower.any():
            self.on_tower = np.zeros((n, 2), dtype=bool)
        self.both[:, :, :, 1] += taken
        self.both[:, :, :, 2] += landed

        # Ours only: cover, eating under a bow, the tower counters, webs and water.
        ours = was["ours"]
        ours_taken = np.zeros((n, len(OURS)), dtype=bool)
        ranged_them = sim.weapon[:, 1] >= C.BOW
        eating = (items.use_ticks[:, 0] > 0) | ate[:, 0]
        open_range = self.range_at >= 0
        # Cover is traced only where it can change a count: low or eating under a bow, or after an arrow at range.
        need = ((ranged_them & (eating | (sim.hp[:, 0] <= COVER_HEALTH))) | open_range) & live & (gap <= FACE_RANGE)
        covered = wall = None
        if need.any():
            covered, wall = self._cover(sim, need)
            totals[:, _T["covered_decisions"]] += covered
            totals[:, _T["wall_decisions"]] += wall
            ours_taken[:, _O["heal_cover"]] = eating & covered
            if ate[:, 0].any():
                ours_landed[:, _O["heal_cover"]] += ate[:, 0] & covered & ranged_them
            ours_landed[:, _O["cover_wall"]] += wall & ~self.wall
            self.wall = wall
        elif self.wall.any():
            self.wall = np.zeros(n, dtype=bool)
        if eating.any():
            hurt = ev["damage_taken"][:, 0] + lost[:, 0]
            totals[:, _T["eat_decisions"]] += eating
            totals[:, _T["eat_damage"]] += hurt * eating
            under_bow = eating & ranged_them & (gap >= BESIDE)
            if under_bow.any():
                shelter = covered if covered is not None else np.zeros(n, dtype=bool)
                totals[:, _T["eat_open_bow_decisions"]] += under_bow & ~shelter
                totals[:, _T["eat_cover_bow_decisions"]] += under_bow & shelter
                totals[:, _T["eat_open_bow_damage"]] += hurt * (under_bow & ~shelter)
            if ate[:, 0].any():
                totals[:, _T["apple_high_hp"]] += ate[:, 0] & (was["hp"][:, 0] >= APPLE_HIGH) & was["contact"]
        if press_apple is not None and press_apple[:, 0].any():
            free = ~(in_web[:, 1] | in_water[:, 1])
            totals[:, _T["apple_near_start"]] += press_apple[:, 0] & (gap <= APPLE_NEAR) & free & live
        if cover_place is not None:
            ours_taken[:, _O["cover_wall"]] = cover_place
            ours_taken[:, _O["water_cross"]] = wet_place
        if ours[:, _O["web_cut"]].any():
            ours_taken[:, _O["web_cut"]] = items.dig_input[:, 0]
        armed = self.cross_until >= now
        if armed.any():
            rows = np.flatnonzero(armed & sim.on_ground[:, 0] & ~in_water[:, 0])
            for arena in rows.tolist():
                if self._stands_on_own(arena, 0, pos[arena, 0]):
                    ours_landed[arena, _O["water_cross"]] += 1
                    self.cross_until[arena] = _LAST
        if ours[:, _TOWER_COUNTERS].any():
            if pillar is not None:
                ours_taken[:, _O["tower_climb"]] = pillar[:, 0]
            level = (pos[:, 0, 1] >= pos[:, 1, 1] - LEVEL) & (gap <= BESIDE)
            ours_landed[:, _O["tower_climb"]] += ours[:, _O["tower_climb"]] & level & ~self.level
            self.level = level
            ours_taken[:, _O["tower_shoot"]] = fired[:, 0]
            if arrow_hit[:, 0].any():
                ours_landed[:, _O["tower_shoot"]] += ours[:, _O["tower_shoot"]] & arrow_hit[:, 0]
            ours_taken[:, _O["tower_approach"]] = gap < was["gap"] - 0.1
            ours_landed[:, _O["tower_approach"]] += ours[:, _O["tower_approach"]] & (gap <= BESIDE)
        elif self.level.any():
            self.level = np.zeros(n, dtype=bool)
        self.ours[:, :, 1] += ours_taken & ours
        self.ours[:, :, 2] += ours_landed

        # Answers to their lava, webs, water and arrows.
        if in_lava[:, 0].any() or (self.lava_at >= 0).any():
            their_lava = in_lava[:, 0] & (self.burn_until[:, 1] >= now)
            enter = their_lava & (self.lava_at < 0)
            if enter.any():
                self.lava_at[enter] = now[enter]
                self.lava_at_above[enter] = self.burn_above[enter, 1]
                totals[:, _T["their_lava_contacts"]] += enter
                totals[:, _T["their_lava_above_contacts"]] += enter & self.burn_above[:, 1]
            # Out means standing on something again, since a swim jump lifts the body clear for a tick.
            out = (self.lava_at >= 0) & ~in_lava[:, 0] & sim.on_ground[:, 0]
            if out.any():
                quick = out & (now - self.lava_at <= ESCAPE_TICKS)
                answers[:, _A["answer_lava_escaped"]] += quick
                answers[:, _A["answer_lava_above_escaped"]] += quick & self.lava_at_above
                self.lava_at[out] = _LAST
        if (lava_hit is not None and lava_hit[:, 1].any()) or (self.douse_at >= 0).any():
            if lava_hit is not None:
                start = lava_hit[:, 1] & fire_on[:, 0] & (self.douse_at < 0)
                self.douse_at[start] = now[start]
            opened = self.douse_at >= 0
            out = opened & ~fire_on[:, 0]
            answers[:, _A["answer_lava_doused"]] += out & (now - self.douse_at <= DOUSE_TICKS)
            self.douse_at[out | (opened & (now - self.douse_at > DOUSE_TICKS))] = _LAST
        if in_web[:, 0].any() or (self.web_at >= 0).any():
            enter = in_web[:, 0] & (self.web_hold[:, 1] >= now) & (self.web_at < 0)
            if enter.any():
                self.web_at[enter] = now[enter]
                totals[:, _T["their_web_contacts"]] += enter
            out = (self.web_at >= 0) & ~in_web[:, 0]
            if out.any():
                answers[:, _A["answer_web_escaped"]] += out & (now - self.web_at <= ESCAPE_TICKS)
                self.web_at[out] = _LAST
        if (water_hit is not None and water_hit[:, 1].any()) or (self.water_at >= 0).any():
            if water_hit is not None:
                start = water_hit[:, 1] & (self.water_at < 0)
                self.water_at[start] = now[start]
            opened = self.water_at >= 0
            out = opened & ~in_water[:, 0] & sim.on_ground[:, 0]
            answers[:, _A["answer_water_escaped"]] += out & (now - self.water_at <= WATER_ESCAPE_TICKS)
            self.water_at[out | (opened & (now - self.water_at > WATER_ESCAPE_TICKS))] = _LAST
        far = was["gap"] > RANGE
        arrows_in = ev["arrows_taken"][:, 0] * far
        if arrows_in.any():
            totals[:, _T["arrows_range_taken"]] += arrows_in
            start = (arrows_in > 0) & (self.range_at < 0)
            self.range_at[start] = now[start]
            self.range_gap[start] = was["gap"][start]
            totals[:, _T["range_hit_spells"]] += start
        hit_far = ev["damage_taken"][:, 0] * far
        if hit_far.any():
            totals[:, _T["range_damage_taken"]] += hit_far
        opened = self.range_at >= 0
        if opened.any():
            closed = opened & (gap <= np.maximum(self.range_gap - CLOSE_BY, PLACE_REACH))
            hidden = opened & ~closed & (covered if covered is not None else False)
            answers[:, _A["answer_arrows_closed"]] += closed
            answers[:, _A["answer_arrows_covered"]] += hidden
            self.range_at[closed | hidden | (opened & (now - self.range_at > ANSWER_TICKS))] = _LAST

        # Fire, water, stuck time and aim.
        if lost.any():
            burning = in_lava | fire_on | was["in_lava"] | (was["fire"] > 0)
            totals[:, _T["fire_damage_taken"]] += lost[:, 0] * burning[:, 0]
            totals[:, _T["fire_damage_dealt"]] += lost[:, 1] * burning[:, 1] * (self.burn_until[:, 0] >= now)
        entered = lit[:, 0] | (in_lava[:, 0] & ~was["in_lava"][:, 0])
        if entered.any():
            totals[:, _T["own_lava_burns"]] += entered & (self.lava_until[:, 0] >= now) & (self.burn_until[:, 1] < now)
        if in_water[:, 0].any():
            totals[:, _T["water_decisions"]] += in_water[:, 0]
        k = self.k
        forward = was["forward"] & sim.on_ground[:, 0] & ~eating
        if forward.any():
            step = pos[:, 0] - was["pos"][:, 0]
            self.buf_stuck[k] = forward & (step[:, 0] * step[:, 0] + step[:, 2] * step[:, 2] < STUCK_MOVE * STUCK_MOVE)
        else:
            self.buf_stuck[k] = False
        self.buf_yaw[k] = sim.yaw[:, 0]
        self.buf_pitch[k] = sim.pitch[:, 0]
        self.buf_d[k] = d
        self.buf_gap[k] = gap
        self.buf_live[k] = live
        self.k = k + 1
        if self.k == DEFER:
            self.flush()
        self.gap_prev = gap

    def flush(self) -> None:
        """Fold the buffered decisions into the aim, facing, high ground and stuck sums."""
        k = self.k
        if k == 0:
            return
        self.k = 0
        totals = self.totals
        live = self.buf_live[:k]
        gap = self.buf_gap[:k]
        d = self.buf_d[:k]
        yaw = np.radians(self.buf_yaw[:k])
        pitch = np.radians(self.buf_pitch[:k])
        cp = np.cos(pitch)
        to = d + _CHEST_LIFT
        dot = -np.sin(yaw) * cp * to[..., 0] - np.sin(pitch) * to[..., 1] + np.cos(yaw) * cp * to[..., 2]
        cosine = dot / np.maximum(np.sqrt((to * to).sum(axis=2)), 1e-6)
        error = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        seen = live & (gap <= FACE_RANGE)
        close = seen & (gap <= AIM_RANGE)
        behind = (-np.sin(yaw) * d[..., 0] + np.cos(yaw) * d[..., 2]) < 0.0
        totals[:, _AIM_COLS] += np.stack([close.sum(axis=0), (error * close).sum(axis=0),
                                          (close & (error > AIM_OFF)).sum(axis=0), seen.sum(axis=0),
                                          (seen & behind).sum(axis=0)], axis=1)
        near = live & (gap <= HIGH_GAP)
        self.side[:, 0, _S["high_ground_decisions"]] += (near & (-d[..., 1] >= HIGH_RISE)).sum(axis=0)
        self.side[:, 1, _S["high_ground_decisions"]] += (near & (d[..., 1] >= HIGH_RISE)).sum(axis=0)
        stuck = self.buf_stuck[:k] & live
        if stuck.any() or self.stuck_run.any():
            run = self.stuck_run
            spells = np.zeros(self.n)
            for t in range(k):
                run = (run + 1) * stuck[t]
                spells += run == STUCK_SPELL
            self.stuck_run = run
            totals[:, _STUCK_COLS] += np.stack([stuck.sum(axis=0), spells], axis=1)

    def take(self, arena: int) -> dict:
        """Return the move columns of 1 arena's fight."""
        self.flush()
        row: dict = {}
        both = self.both[arena]
        for i, name in enumerate(BOTH):
            for k, kind in enumerate(KINDS):
                row[f"{name}_{kind}"] = int(both[0, i, k])
                row[f"their_{name}_{kind}"] = int(both[1, i, k])
        for i, name in enumerate(OURS):
            for k, kind in enumerate(KINDS):
                row[f"{name}_{kind}"] = int(self.ours[arena, i, k])
        for i, name in enumerate(ANSWERS):
            row[name] = int(self.answers[arena, i])
        for i, name in enumerate(TOTALS):
            value = float(self.totals[arena, i])
            row[name] = round(value, 3) if name in FLOAT_TOTALS else int(value)
        for i, name in enumerate(SIDE_TOTALS):
            row[name] = int(self.side[arena, 0, i])
            row[f"their_{name}"] = int(self.side[arena, 1, i])
        for i, name in enumerate(KIT):
            row[name] = int(self.kit[arena, i])
        return row


__all__ = ["ANSWERS", "BOTH", "MoveTracker", "OURS", "move_columns"]
