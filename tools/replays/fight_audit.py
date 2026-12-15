#!/usr/bin/env python3
"""Post-fight auditor for the UHC fighter. Reads 3D fight recordings (bridge/fight_recorder.js, or
sim_record.py for simulated fights) and lists what the opponent did, whether the bot answered it, and what the bot
tried that did nothing. It exists because a tester had to spot these by hand after fighting the bot (lava poured from
above, a pillar the bot ran into, no cover, no high ground, placements that never landed, a bot that did not look at
the player, apples eaten in the open under bow fire).

    python3 fight_audit.py <recording.jsonl> [more.jsonl ...]   audit, print, append to the gaps ledger
    python3 fight_audit.py <rec.jsonl> --top 5                   only the 5 worst findings per fight (the bench hook)
    python3 fight_audit.py --ledger-only                         rebuild gaps-ledger.md from gaps-ledger.jsonl
    options: --no-ledger (print only), --json (print the full audit as JSON), --out DIR (audit files, default audits/)

Every finding has a short key (the same gap gets the same key in every fight), a severity (high, medium, low, info),
one plain sentence, and up to 3 stamps (round and tick) to jump to in the replay viewer. Recording rows have no
'who' on block changes, so each change is given to whoever plausibly made it: within reach, holding that item or
bucket, looking at it. Water and lava that spread from a poured source belong to whoever poured it.

Files it writes (next to this script unless --out says otherwise):
    audits/<recording>.audit.json   the full audit of one recording
    audits/latest-digest.md         the last run's findings, for review_with_claude.sh
    gaps-ledger.jsonl               one row per audited recording (a recording audited again replaces its old row)
    gaps-ledger.md                  findings grouped by key across fights, most frequent first
"""
import argparse
import bisect
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TPS = 20
EYE = 1.62
CHEST = 1.2
REACH = 5.5            # eye to block centre, a 4.5 block reach plus the half block
ABOVE = 1.3            # a jump lifts the feet 1.25, so more than this is a ledge or a pillar
LOOK_RANGE = 12.0
LOOK_BAD = 30.0
REACT_TICKS = 40       # 2 s to answer lava next to it
BOW_RANGE = 6.0
SEVERITY = {"high": 3, "medium": 2, "low": 1, "info": 0}

FLUIDS = ("water", "lava")
NONSOLID = {
    "air", "cave_air", "void_air", "water", "lava", "fire", "soul_fire", "cobweb", "short_grass", "grass",
    "tall_grass", "fern", "large_fern", "dead_bush", "snow", "torch", "wall_torch", "ladder", "vine", "seagrass",
    "tall_seagrass", "kelp", "kelp_plant", "bubble_column", "dandelion", "poppy", "blue_orchid", "allium",
    "azure_bluet", "oxeye_daisy", "cornflower", "lily_of_the_valley", "sugar_cane", "light", "structure_void",
}
NONSOLID_END = ("_flower", "_sapling", "_carpet", "_button", "_pressure_plate", "rail", "_sign", "_tulip", "_banner",
                "_torch", "_mushroom")
BLOCK_END = ("_planks", "_log", "_wood", "cobblestone", "stone", "_wool", "_concrete", "_terracotta", "glass", "dirt",
             "sand", "gravel", "_bricks", "bricks", "obsidian", "netherrack", "deepslate", "andesite", "diorite",
             "granite", "tuff", "_slab", "_stairs", "grass_block", "end_stone", "_block", "clay", "scaffolding")
USABLE = {"apple", "bow", "crossbow", "water", "lava", "bucket", "web", "pearl", "rod"}
WORD = {"web": "a cobweb", "block": "blocks", "water": "a water bucket", "lava": "a lava bucket",
        "bucket": "an empty bucket"}
EFFECT = {"web": "web", "block": "block", "water": "water", "lava": "lava", "bucket": "scooped fluid"}
ACT_KIND = {5: "web", 6: "block", 2: "water", 3: "lava", 4: "bucket", 1: "apple"}


def solid(name):
    if not name or name in NONSOLID:
        return False
    return not name.endswith(NONSOLID_END)


def item_kind(name):
    if not name:
        return None
    if name == "cobweb":
        return "web"
    if name == "water_bucket":
        return "water"
    if name == "lava_bucket":
        return "lava"
    if name == "bucket":
        return "bucket"
    if name in ("golden_apple", "enchanted_golden_apple"):
        return "apple"
    if name in ("bow", "crossbow"):
        return name
    if name.endswith("_sword"):
        return "sword"
    if name.endswith("_pickaxe"):
        return "pick"
    if name.endswith("_axe"):
        return "axe"
    if name == "ender_pearl":
        return "pearl"
    if name == "fishing_rod":
        return "rod"
    if name == "shield":
        return "shield"
    if name.endswith(BLOCK_END) or name in ("stone", "dirt", "sand", "gravel", "glass", "netherrack"):
        return "block"
    return "other"


def look_vec(yaw, pitch):
    cp = math.cos(pitch)
    return (-math.sin(yaw) * cp, math.sin(pitch), -math.cos(yaw) * cp)


def angle_to(pose, tx, ty, tz):
    """Degrees between a pose's look and the line from its eye to a point (mineflayer yaw and pitch)."""
    dx, dy, dz = tx - pose[0], ty - pose[1] - EYE, tz - pose[2]
    n = math.sqrt(dx * dx + dy * dy + dz * dz) or 1e-9
    lx, ly, lz = look_vec(pose[3], pose[4])
    return math.degrees(math.acos(max(-1.0, min(1.0, (lx * dx + ly * dy + lz * dz) / n))))


def first_solid(world, a, b, skip=0.45, step=0.2):
    """The first solid cell on the segment a to b, ends excluded, or None."""
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-6:
        return None
    last = None
    k = skip
    while k < length - skip:
        f = k / length
        cell = (math.floor(a[0] + dx * f), math.floor(a[1] + dy * f), math.floor(a[2] + dz * f))
        if cell != last:
            last = cell
            if solid(world.get(cell)):
                return cell
        k += step
    return None


def hidden_from(world, shooter, body):
    """(rays blocked out of 3, the blocking cells) from a shooter's eye to the bot's legs, chest and head."""
    eye = (shooter[0], shooter[1] + EYE, shooter[2])
    cells = []
    for dy in (0.4, 1.0, 1.55):
        c = first_solid(world, eye, (body[0], body[1] + dy, body[2]))
        if c is not None:
            cells.append(c)
    return len(cells), cells


def body_cells(x, y, z):
    out = set()
    for ox in (-0.3, 0.3):
        for oz in (-0.3, 0.3):
            for oy in (0.05, 0.9, 1.7):
                out.add((math.floor(x + ox), math.floor(y + oy), math.floor(z + oz)))
    return out


def near_wall(world, x, y, z):
    fx, fz = math.floor(x), math.floor(z)
    for oy in (0.1, 1.1):
        cy = math.floor(y + oy)
        for ox, oz in ((0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5), (0.45, 0.45), (0.45, -0.45), (-0.45, 0.45), (-0.45, -0.45)):
            c = (math.floor(x + ox), cy, math.floor(z + oz))
            if (c[0], c[2]) != (fx, fz) and solid(world.get(c)):
                return True
    return False


def runs(flags, ts, max_gap=0, min_len=1):
    """(first, last) frame indices of runs of True, joining gaps of up to max_gap ticks, at least min_len ticks long."""
    out = []
    start = last = None
    for i, f in enumerate(flags):
        if not f:
            continue
        if start is None:
            start = i
        elif ts[i] - ts[last] > max_gap + 1:
            out.append((start, last))
            start = i
        last = i
    if start is not None:
        out.append((start, last))
    return [(a, b) for a, b in out if ts[b] - ts[a] + 1 >= min_len]


# ------------------------------------------------------------------------------------------------------------ reading
class Round:
    def __init__(self, n, label, blocks):
        self.n, self.label, self.blocks = n, label, blocks
        self.frames, self.events, self.acts, self.end = [], [], [], None


def read_recording(path):
    meta, rounds, cur, seen = {}, [], None, Counter()
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue  # a half written last line of a file still being recorded
            ty = r.get("type")
            if ty == "meta":
                meta = r
            elif ty == "round":
                n = r.get("n", len(rounds) + 1)
                seen[n] += 1
                cur = Round(n, f"r{n}" if seen[n] == 1 else f"r{n}#{seen[n]}", r.get("blocks") or [])
                rounds.append(cur)
            elif cur is None:
                continue
            elif ty == "end":
                cur.end = r
            elif ty in ("block", "swing", "hurt"):
                cur.events.append(r)
            elif ty == "act":
                cur.acts.append(r)
            elif ty is None and r.get("bot") and "t" in r:
                cur.frames.append((r["t"], r["bot"], r.get("player"), r.get("arrows")))
    return meta, [r for r in rounds if len(r.frames) >= 20]


# ------------------------------------------------------------------------------------------------------- accumulating
class Acc:
    """Numbers and stamps gathered over rounds, then turned into findings."""

    def __init__(self):
        self.n = Counter()
        self.mx = Counter()
        self.st = defaultdict(list)
        self.where = defaultdict(set)
        self.names = defaultdict(Counter)
        self.rounds = []
        self.outcomes = Counter()
        self.files = []

    def add(self, key, v=1):
        self.n[key] += v

    def peak(self, key, v):
        self.mx[key] = max(self.mx[key], v)

    def stamp(self, key, file, label, t):
        if len(self.st[key]) < 3:
            self.st[key].append({"file": file, "round": label, "t": int(t)})
        self.where[key].add((file, label))

    def merge(self, o):
        self.n.update(o.n)
        for k, v in o.mx.items():
            self.peak(k, v)
        for k, v in o.st.items():
            for s in v:
                if len(self.st[k]) < 3:
                    self.st[k].append(s)
        for k, v in o.where.items():
            self.where[k] |= v
        for k, v in o.names.items():
            self.names[k].update(v)
        self.rounds += o.rounds
        self.outcomes.update(o.outcomes)
        self.files += o.files


def analyse_round(rnd, acc, file):
    L = rnd.label
    frames = rnd.frames
    ts = [f[0] for f in frames]
    nf = len(frames)
    B = [f[1] for f in frames]
    P = [f[2] for f in frames]
    bk = [item_kind(b[6]) for b in B]
    pk = [item_kind(p[6]) if p else None for p in P]

    def fi(t):
        i = bisect.bisect_left(ts, t)
        if i >= nf:
            return nf - 1
        if i > 0 and abs(ts[i - 1] - t) <= abs(ts[i] - t):
            return i - 1
        return i

    def pose(side, i):
        return B[i] if side == "bot" else P[i]

    def kinds(side):
        return bk if side == "bot" else pk

    def held_recent(side, wanted, t, back, fwd, exact=None):
        ks = kinds(side)
        for j in range(fi(t - back), fi(t + fwd) + 1):
            q = pose(side, j)
            if not q:
                continue
            if exact is not None and q[6] == exact:
                return True
            if exact is None and ks[j] in wanted:
                return True
        return False

    world = {}
    for x, y, z, name in rnd.blocks:
        world[(x, y, z)] = name
    owner = {}
    lava = {c for c, v in world.items() if v == "lava"}
    water = {c for c, v in world.items() if v == "water"}
    changes = []

    def candidates(t, cell):
        i = fi(t)
        cx, cy, cz = cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5
        out = []
        for side in ("bot", "player"):
            q = pose(side, i)
            if not q:
                continue
            d = math.sqrt((cx - q[0]) ** 2 + (cy - q[1] - EYE) ** 2 + (cz - q[2]) ** 2)
            if d <= REACH:
                out.append((side, d, angle_to(q, cx, cy, cz), q))
        return out

    def under_feet(cell, q):
        return (abs(cell[0] + 0.5 - q[0]) <= 0.95 and abs(cell[2] + 0.5 - q[2]) <= 0.95
                and q[1] - 2.6 <= cell[1] < q[1])

    def pick(scored):
        scored = [s for s in scored if s[0] >= 2]
        if not scored:
            return None
        scored.sort(key=lambda s: (-s[0], s[1]))
        return scored[0]

    def attribute(e, prev):
        t, name = e["t"], e["name"]
        cell = (e["x"], e["y"], e["z"])
        x, y, z = cell
        if name in FLUIDS:
            for nb in ((x, y + 1, z), (x + 1, y, z), (x - 1, y, z), (x, y, z + 1), (x, y, z - 1)):
                if world.get(nb) == name:
                    return owner.get(nb, "env"), "spread", False
            scored = []
            for side, d, ang, q in candidates(t, cell):
                s = 0
                if held_recent(side, {name}, t, 12, 2):
                    s += 2
                    if held_recent(side, {"bucket"}, t + 1, 0, 20):
                        s += 1
                if ang < 40:
                    s += 1
                scored.append((s, d, side))
            best = pick(scored)
            return (best[2] if best else "unknown"), "pour", False
        if name == "cobweb":
            scored = [((2 if held_recent(side, {"web"}, t, 8, 1) else 0) + (ang < 40), d, side)
                      for side, d, ang, q in candidates(t, cell)]
            best = pick(scored)
            return (best[2] if best else "unknown"), "web", False
        if not solid(name):
            if prev in FLUIDS:
                for side, d, ang, q in candidates(t, cell):
                    if held_recent(side, {"bucket"}, t, 6, 1) and held_recent(side, {prev}, t + 1, 0, 12):
                        return side, "scoop", False
                return "env", "recede", False
            if solid(prev):
                cands = [(ang, side) for side, d, ang, q in candidates(t, cell) if ang < 30]
                return (min(cands)[1] if cands else "env"), "break", False
            return "env", "other", False
        if prev in FLUIDS and name in ("stone", "cobblestone", "obsidian"):
            for side, d, ang, q in candidates(t, cell):
                if ang < 25 and held_recent(side, None, t, 4, 1, exact=name):
                    return side, "place", under_feet(cell, q)
            return "env", "fluid_mix", False
        if solid(prev):
            return "env", "swap", False
        scored = []
        for side, d, ang, q in candidates(t, cell):
            s = 3 if held_recent(side, None, t, 6, 1, exact=name) else (2 if held_recent(side, {"block"}, t, 6, 1) else 0)
            s += (ang < 40) + under_feet(cell, q)
            scored.append((s, d, side, under_feet(cell, q)))
        best = pick(scored)
        return (best[2] if best else "unknown"), "place", (best[3] if best else False)

    def apply(e):
        cell = (e["x"], e["y"], e["z"])
        prev = world.get(cell, "air")
        name = e["name"]
        who, kind, under = attribute(e, prev)
        stacked = False
        if kind == "place" and who in ("bot", "player"):
            below = (cell[0], cell[1] - 1, cell[2])
            stacked = owner.get(below) == who and solid(world.get(below))
        world[cell] = name
        for name_, cells_ in (("lava", lava), ("water", water)):
            if name == name_:
                cells_.add(cell)
            else:
                cells_.discard(cell)
        if kind in ("place", "pour", "web", "spread") and who in ("bot", "player", "unknown"):
            owner[cell] = who
        elif kind in ("fluid_mix", "swap"):
            owner[cell] = "env"
        else:
            owner.pop(cell, None)
        changes.append({"t": e["t"], "c": cell, "name": name, "prev": prev, "who": who, "kind": kind,
                        "under": under, "stacked": stacked})

    blocks = sorted((e for e in rnd.events if e["type"] == "block"), key=lambda e: e["t"])
    swings = [e for e in rnd.events if e["type"] == "swing"]
    hurts = [e for e in rnd.events if e["type"] == "hurt"]

    in_lava = [False] * nf
    in_fire = [False] * nf
    in_web = [False] * nf
    lava_near = [False] * nf
    lava_above = [False] * nf
    water_near = [False] * nf
    los = [None] * nf          # True when solid blocks cut all 3 lines from the opponent's eye to the bot's body
    cover = [False] * nf       # and one of them is a bot built stack of 2 or more
    in_fluid = [False] * nf
    own_lava = [False] * nf
    on_own = [False] * nf      # standing on a block the bot placed
    wall = [False] * nf
    dH = [None] * nf
    d3 = [None] * nf
    speed = [1.0] * nf
    # Eating, read from the hand rather than the use flag alone. Mineflayer drops usingHeldItem whenever the bot is
    # hurt, while the server keeps the bite going (health climbs from regeneration 32 ticks after the press), so a
    # bite counts from its first use tick for as long as the apple stays in hand, up to 32 ticks.
    eating = [False] * nf
    bites = []                 # (frame of the press, frame where the apple left the hand)
    for a0, b0 in runs([k == "apple" for k in bk], ts, max_gap=1):
        start = next((i for i in range(a0, b0 + 1) if B[i][8] == 1), None)
        while start is not None:
            bites.append((start, b0))
            stop = start
            while stop <= b0 and ts[stop] - ts[start] < 32:
                eating[stop] = True
                stop += 1
            start = next((i for i in range(stop, b0 + 1) if B[i][8] == 1), None)
    p_bow = [bool(P[i]) and pk[i] in ("bow", "crossbow") for i in range(nf)]
    bow_tail = -10 ** 9
    bot_built = False

    ei = 0
    for i in range(nf):
        t, b, p = ts[i], B[i], P[i]
        while ei < len(blocks) and blocks[ei]["t"] < t:
            apply(blocks[ei])
            if changes[-1]["who"] == "bot" and changes[-1]["kind"] == "place":
                bot_built = True
            ei += 1
        here = body_cells(b[0], b[1], b[2])
        cells = {world.get(c) for c in here}
        in_lava[i] = "lava" in cells
        if in_lava[i]:
            mine = [owner.get(c) for c in here if world.get(c) == "lava"]
            own_lava[i] = all(m == "bot" for m in mine)
        in_fire[i] = "fire" in cells or "soul_fire" in cells
        in_web[i] = "cobweb" in cells
        in_fluid[i] = in_lava[i] or "water" in cells
        for ox in (-0.3, 0.3):
            for oz in (-0.3, 0.3):
                c = (math.floor(b[0] + ox), math.floor(b[1] - 0.05), math.floor(b[2] + oz))
                if owner.get(c) == "bot" and solid(world.get(c)):
                    on_own[i] = True
        if lava:
            for c in lava:
                if owner.get(c) == "bot":
                    continue
                ax, az = abs(c[0] + 0.5 - b[0]), abs(c[2] + 0.5 - b[2])
                if ax <= 2.5 and az <= 2.5 and b[1] - 1.5 <= c[1] <= b[1] + 5:
                    lava_near[i] = True
                    if ax <= 1.3 and az <= 1.3 and c[1] >= b[1] + 1.8:
                        lava_above[i] = True
                        break
        if water:
            fx, fy, fz = math.floor(b[0]), math.floor(b[1]), math.floor(b[2])
            if len(water) < 100:
                water_near[i] = any(abs(c[0] - fx) <= 2 and abs(c[2] - fz) <= 2 and -1 <= c[1] - fy <= 2 for c in water)
            else:
                water_near[i] = any((x, y, z) in water for x in range(fx - 2, fx + 3) for z in range(fz - 2, fz + 3)
                                    for y in range(fy - 1, fy + 3))
        j = max(0, i - 5)
        if i > 0:
            speed[i] = math.hypot(b[0] - B[j][0], b[2] - B[j][2]) / max(1, ts[i] - ts[j])
        if p:
            dH[i] = math.hypot(p[0] - b[0], p[2] - b[2])
            d3[i] = math.sqrt(dH[i] ** 2 + (p[1] - b[1]) ** 2)
            if p_bow[i]:
                bow_tail = t
            if (p_bow[i] or eating[i] or t - bow_tail <= 60 or bot_built) and d3[i] <= 48:
                blocked, cells_hit = hidden_from(world, p, b)
                los[i] = blocked == 3
                if los[i]:
                    for cell in cells_hit:
                        if owner.get(cell) != "bot":
                            continue
                        up, down = (cell[0], cell[1] + 1, cell[2]), (cell[0], cell[1] - 1, cell[2])
                        if any(owner.get(nb) == "bot" and solid(world.get(nb)) for nb in (up, down)):
                            cover[i] = True
                            break
            if speed[i] < 0.05 and d3[i] > 4:
                wall[i] = near_wall(world, b[0], b[1], b[2])
    while ei < len(blocks):
        apply(blocks[ei])
        ei += 1

    def st(key, t):
        acc.stamp(key, file, L, t)

    def sec(a, b_):
        return ts[b_] - ts[a] + 1

    # ---- round summary
    end = rnd.end or {}
    outcome = end.get("outcome", "open")
    acc.outcomes[outcome] += 1
    acc.add("ticks", ts[-1])
    acc.rounds.append({"file": file, "round": L, "outcome": outcome, "ticks": ts[-1],
                       "bot_hp": end.get("botHealth"), "opp_hp": end.get("playerHealth")})

    # ---- block changes by side
    for c in changes:
        who, kind = c["who"], c["kind"]
        if who == "player":
            if kind == "pour":
                acc.add("opp_pour_" + c["name"])
                st("opp_pour_" + c["name"], c["t"])
                b = B[fi(c["t"])]
                if math.dist((c["c"][0] + 0.5, c["c"][1], c["c"][2] + 0.5), (b[0], b[1], b[2])) <= 5:
                    acc.add("opp_pour_near_" + c["name"])
            elif kind == "web":
                acc.add("opp_web")
                st("opp_web", c["t"])
            elif kind == "place":
                acc.add("opp_blocks")
                if c["under"] and c["stacked"]:
                    acc.add("opp_tower_blocks")
                    st("opp_tower", c["t"])
        elif who == "bot":
            if kind == "pour":
                acc.add("bot_pour_" + c["name"])
            elif kind == "web":
                acc.add("bot_web")
            elif kind == "place":
                acc.add("bot_place")
            elif kind == "scoop":
                acc.add("bot_scoop")
    bot_effect = defaultdict(list)
    for c in changes:
        if c["who"] != "bot":
            continue
        k = {"web": "web", "place": "block", "scoop": "bucket"}.get(c["kind"])
        if c["kind"] == "pour":
            k = c["name"]
        if k:
            bot_effect[k].append(c["t"])

    # ---- c. inert actions: placeable items held with nothing appearing
    for k in ("web", "block", "water", "lava", "bucket"):
        held = [bk[i] == k for i in range(nf)]
        n_held = sum(held)
        if not n_held:
            continue
        acc.add("held_" + k, n_held)
        acc.add("held_using_" + k, sum(1 for i in range(nf) if held[i] and B[i][8] == 1))
        acc.add("effect_" + k, len(bot_effect[k]))
        for i in range(nf):
            if held[i]:
                acc.names[k][B[i][6]] += 1
        longest = max((sec(a, b_), a) for a, b_ in runs(held, ts, max_gap=2))
        acc.peak("held_max_" + k, longest[0])
        if not bot_effect[k]:
            for a, b_ in sorted(runs(held, ts, max_gap=2), key=lambda r: -(ts[r[1]] - ts[r[0]]))[:3]:
                st("inert_hold_" + k, ts[a])
    if rnd.acts:
        acts = sorted(rnd.acts, key=lambda a: a["t"])
        prev_on = {}
        for a in acts:
            k = ACT_KIND.get(int(a.get("item") or 0))
            pressing = k is not None and int(a.get("use") or 0) == 1
            for kk in ACT_KIND.values():
                if kk != k:
                    prev_on[kk] = False
            if not pressing:
                continue
            acc.add("press_dec_" + k)
            if prev_on.get(k):
                continue
            prev_on[k] = True
            t = a["t"]
            j = fi(t + 2)
            if bk[j] != k and bk[fi(t)] != k:
                continue  # the hand never took the item, nothing to check
            acc.add("press_on_" + k)
            if k == "apple":
                ok = any(ts[r1] - ts[r0] + 1 >= 32 for r0, r1 in bites if t - 4 <= ts[r0] <= t + 6)
            else:
                ok = any(t - 2 <= x <= t + 12 for x in bot_effect[k])
            if ok:
                acc.add("press_ok_" + k)
            else:
                st("inert_press_" + k, t)
            if a.get("script"):
                acc.names["script_" + k][a["script"]] += 1

    # ---- eating that never finishes
    for a, b_ in bites:
        acc.add("eat_runs")
        if ts[b_] - ts[a] + 1 >= 32:
            acc.add("eat_done")
        elif ts[b_] - ts[a] >= 3:
            st("eat_cut", ts[a])

    # ---- d. capabilities used
    bot_above = [bool(P[i]) and B[i][1] - P[i][1] > ABOVE and not in_fluid[i] for i in range(nf)]
    opp_above = [bool(P[i]) and P[i][1] - B[i][1] > ABOVE for i in range(nf)]
    bot_draw = [bk[i] in ("bow", "crossbow") and B[i][8] == 1 for i in range(nf)]
    acc.add("bot_above_ticks", sum(bot_above))
    acc.add("opp_above_ticks", sum(opp_above))
    acc.add("bot_draw_ticks", sum(bot_draw))
    acc.add("cover_ticks", sum(cover))
    acc.add("bot_shots", sum(1 for i in range(1, nf) if bot_draw[i - 1] and not bot_draw[i]))
    for a, b_ in runs(opp_above, ts, max_gap=10, min_len=20)[:3]:
        st("opp_above", ts[a])

    # ---- e. look quality. Looking away to place or pour is fine when it does something, so ticks within 12 of a
    # change the bot made are counted apart. Looking at the floor with a block that never lands is not, and neither is
    # eating with its back turned.
    done_t = sorted(x for v in bot_effect.values() for x in v)
    flags = [False] * nf
    for i in range(nf):
        p = P[i]
        if not p or d3[i] is None or d3[i] > LOOK_RANGE:
            continue
        k = bisect.bisect_left(done_t, ts[i] - 12)
        busy = k < len(done_t) and done_t[k] <= ts[i] + 12
        bad = angle_to(B[i], p[0], p[1] + CHEST, p[2]) > LOOK_BAD
        acc.add("look_near")
        acc.add("look_bad", bad)
        if busy:
            continue
        acc.add("look_near_free")
        acc.add("look_bad_free", bad)
        flags[i] = bad
        if bk[i] not in USABLE and bk[i] != "block":
            acc.add("look_near_w")
            acc.add("look_bad_w", bad)
    for a, b_ in sorted(runs(flags, ts, max_gap=4, min_len=20), key=lambda r: -(ts[r[1]] - ts[r[0]]))[:3]:
        st("look_off", ts[a])

    # ---- f. stuck against something, or idle far away
    slow = [speed[i] < 0.05 and d3[i] is not None and d3[i] > 4 and not eating[i] for i in range(nf)]
    for a, b_ in runs([slow[i] and wall[i] for i in range(nf)], ts, max_gap=3, min_len=20):
        acc.add("stuck_runs")
        acc.add("stuck_ticks", sec(a, b_))
        st("stuck", ts[a])
    for a, b_ in runs([slow[i] and not wall[i] and d3[i] > 6 for i in range(nf)], ts, max_gap=3, min_len=60):
        acc.add("idle_runs")
        acc.add("idle_ticks", sec(a, b_))
        st("idle_far", ts[a])

    # ---- g. hazard time
    hp = [b[5] for b in B]
    hz = [in_lava[i] or in_fire[i] for i in range(nf)]
    after = [False] * nf
    last_hz = -10 ** 9
    for i in range(nf):
        if hz[i]:
            last_hz = ts[i]
        after[i] = ts[i] - last_hz <= 20
    acc.add("hazard_hp", sum(max(0.0, hp[i - 1] - hp[i]) for i in range(1, nf) if after[i]))
    acc.add("lava_ticks", sum(in_lava))
    acc.add("lava_own_ticks", sum(own_lava))
    acc.add("fire_ticks", sum(in_fire))
    acc.add("web_ticks", sum(in_web))
    acc.add("water_ticks", sum(1 for i in range(nf) if in_fluid[i] and not in_lava[i]))
    acc.add("water_near_ticks", sum(water_near))
    for a, b_ in runs(water_near, ts, max_gap=10, min_len=10)[:3]:
        st("water_near", ts[a])
    for a, b_ in runs(in_lava, ts, max_gap=5)[:3]:
        st("hazard_lava", ts[a])
    for a, b_ in runs(in_fire, ts, max_gap=5)[:3]:
        st("hazard_fire", ts[a])
    for a, b_ in runs(in_web, ts, max_gap=5, min_len=10)[:3]:
        st("hazard_web", ts[a])

    # ---- h. ate in the open while the opponent held a bow
    open_eat = [eating[i] and p_bow[i] and los[i] is False for i in range(nf)]
    for a, b_ in runs(open_eat, ts, max_gap=5, min_len=4):
        acc.add("eat_open_ep")
        acc.add("eat_open_ticks", sec(a, b_))
        stop = fi(ts[b_] + 10)
        acc.add("eat_open_hp", sum(max(0.0, hp[i - 1] - hp[i]) for i in range(a + 1, stop + 1)))
        st("eat_open", ts[a])

    # ---- a and b. opponent techniques and whether the bot answered
    # lava next to it or over its head
    for a, b_ in runs(lava_near, ts, max_gap=20, min_len=2):
        t0 = ts[a]
        acc.add("lava_ep")
        above = any(lava_above[a:b_ + 1])
        acc.add("lava_above_ep", above)
        if above:
            st("opp_lava_above", t0)
        touched = next((ts[i] for i in range(a, b_ + 1) if in_lava[i]), None)
        water = any(t0 - 5 <= x <= max(t0 + 60, (touched or 0) + REACT_TICKS) for x in bot_effect["water"])
        k = fi(t0 + REACT_TICKS)
        left = ts[b_] < t0 + REACT_TICKS or not lava_near[k]
        burnt = sum(in_lava[a:b_ + 1])
        acc.add("lava_burnt", burnt)
        ok = (water or left) and burnt <= REACT_TICKS
        acc.add("lava_water", water)
        acc.add("lava_left", left)
        acc.add("lava_ok", ok)
        if not ok:
            st("counter_lava", t0)
    # the opponent above it, on a pillar or a ledge
    for a, b_ in runs(opp_above, ts, max_gap=10, min_len=20):
        acc.add("above_ep")
        ys = [B[i][1] for i in range(a, b_ + 1)]
        floor_y = [min(ys[max(0, k - 10):k + 1]) for k in range(len(ys))]
        climbed = any(on_own[a:b_ + 1]) or any(bot_above[a:b_ + 1]) or (
            max(floor_y) - ys[0] >= 1.0 and not any(in_fluid[a:b_ + 1]))
        shot = any(bot_draw[a:b_ + 1])
        near = sum(1 for i in range(a, b_ + 1) if dH[i] is not None and dH[i] < 3)
        base = not climbed and near >= 0.4 * (b_ - a + 1)
        acc.add("above_climbed", climbed)
        acc.add("above_shot", shot)
        acc.add("above_base", base)
        stuck_here = sum(1 for i in range(a, b_ + 1) if slow[i] and wall[i])
        acc.add("above_stuck", stuck_here >= 20)
        ok = climbed or shot
        acc.add("above_ok", ok)
        if not ok:
            st("counter_tower", ts[a])
    # bow fire at range
    drawing = [p_bow[i] and P[i][8] == 1 and dH[i] is not None and dH[i] > BOW_RANGE for i in range(nf)]
    acc.add("opp_shots", sum(1 for i in range(1, nf) if p_bow[i - 1] and P[i] and P[i - 1][8] == 1 and P[i][8] == 0))
    for a, b_ in runs(drawing, ts, max_gap=40, min_len=3):
        acc.add("bow_ep")
        st("opp_bow", ts[a])
        w1 = fi(ts[b_] + 40)
        win = range(a, w1 + 1)
        d0 = dH[a]
        closed = any(dH[i] is not None and dH[i] <= max(4.0, d0 - 4.0) for i in win)
        seen = [los[i] for i in win if los[i] is not None]
        hidden = bool(seen) and sum(seen) >= 0.5 * len(seen)
        shield = sum(1 for i in win if B[i][8] == 1 and bk[i] not in USABLE) >= 0.3 * len(win)
        back = any(bot_draw[i] for i in win)
        acc.add("bow_closed", closed)
        acc.add("bow_cover", hidden)
        acc.add("bow_shield", shield)
        acc.add("bow_back", back)
        ok = closed or hidden or back
        acc.add("bow_ok", ok)
        if not ok:
            st("counter_bow", ts[a])
    # cobwebs it placed near the bot
    for c in changes:
        if c["who"] == "player" and c["kind"] == "web":
            i = fi(c["t"])
            b = B[i]
            if math.dist((c["c"][0] + 0.5, c["c"][1], c["c"][2] + 0.5), (b[0], b[1], b[2])) > 4:
                continue
            acc.add("web_ep")
            stuck_web = sum(in_web[i:fi(c["t"] + 100) + 1])
            acc.add("web_ok", stuck_web <= 20)
            if stuck_web > 20:
                st("counter_web", c["t"])
    # it eats
    p_eat = [bool(P[i]) and pk[i] == "apple" and P[i][8] == 1 for i in range(nf)]
    bot_swing_t = [e["t"] for e in swings if e.get("who") == "bot"]
    opp_hurt_t = [e["t"] for e in hurts if e.get("who") == "player"]
    for a, b_ in runs(p_eat, ts, max_gap=4, min_len=8):
        acc.add("opp_eat_ep")
        st("opp_eat", ts[a])
        t0, t1 = ts[a], ts[b_] + 10
        hit = any(t0 <= x <= t1 for x in opp_hurt_t)
        swung = any(t0 <= x <= t1 for x in bot_swing_t) and any(
            dH[i] is not None and dH[i] <= 4 for i in range(a, b_ + 1))
        ok = hit or swung or any(bot_draw[a:b_ + 1])
        acc.add("opp_eat_ok", ok)
        if not ok:
            st("counter_eat", t0)


# ---------------------------------------------------------------------------------------------------------- findings
def pct(a, b):
    return f"{100.0 * a / b:.0f}%" if b else "n/a"


def findings_from(acc):
    n, mx = acc.n, acc.mx
    out = []
    rounds = len(acc.rounds)

    def add(key, sev, sentence, count, stamp_key=None):
        out.append({"key": key, "severity": sev, "sentence": sentence, "count": count,
                    "rounds": len(acc.where.get(stamp_key or key, ())), "stamps": acc.st.get(stamp_key or key, [])[:3]})

    # opponent techniques, as information
    if n["opp_pour_lava"] or n["lava_ep"]:
        add("opp_lava", "info", f"Opponent poured lava {n['opp_pour_lava']} times ({n['opp_pour_near_lava']} within 5 blocks "
            f"of the bot), its lava came within 2 blocks of the bot "
            f"{n['lava_ep']} times, {n['lava_above_ep']} of them over its head.", n["opp_pour_lava"] + n["lava_ep"],
            "opp_pour_lava" if n["opp_pour_lava"] else "opp_lava_above")
    if n["opp_pour_water"]:
        add("opp_water", "info", f"Opponent placed water {n['opp_pour_water']} times ({n['opp_pour_near_water']} within 5 "
            f"blocks of the bot).", n["opp_pour_water"], "opp_pour_water")
    if n["water_near_ticks"]:
        add("water_near", "info", f"Water (poured by either side) was within 2 blocks of the bot for {n['water_near_ticks']} "
            f"ticks and the bot stood in water for {n['water_ticks']}.", n["water_near_ticks"])
    if n["opp_tower_blocks"] or n["above_ep"]:
        add("opp_tower", "info", f"Opponent stacked {n['opp_tower_blocks']} blocks under its feet and stood more than "
            f"{ABOVE} blocks above the bot for {n['opp_above_ticks']} ticks ({pct(n['opp_above_ticks'], n['ticks'])} of the fight).",
            n["opp_above_ticks"], "opp_tower" if n["opp_tower_blocks"] else "opp_above")
    if n["opp_blocks"] and n["opp_blocks"] > n["opp_tower_blocks"]:
        add("opp_blocks", "info", f"Opponent placed {n['opp_blocks']} blocks in all (pillars, bridges, walls).", n["opp_blocks"], "opp_tower")
    if n["opp_web"]:
        add("opp_web", "info", f"Opponent placed {n['opp_web']} cobwebs.", n["opp_web"])
    if n["bow_ep"]:
        add("opp_bow", "info", f"Opponent drew a bow at more than {BOW_RANGE:.0f} blocks {n['bow_ep']} times "
            f"({n['opp_shots']} releases seen).", n["bow_ep"])
    if n["opp_eat_ep"]:
        add("opp_eat", "info", f"Opponent ate a golden apple {n['opp_eat_ep']} times.", n["opp_eat_ep"])

    # b. counters
    def counter(key, ep, ok, sentence):
        if not ep:
            return
        rate = ok / ep
        if rate >= 0.8:
            return
        add(key, "high" if rate < 0.5 else "medium", sentence + f" Counter rate {pct(ok, ep)}.", ep - ok)

    counter("counter_lava", n["lava_ep"], n["lava_ok"],
            f"Lava came next to or over the bot {n['lava_ep']} times ({n['lava_above_ep']} from above). It poured water "
            f"in time {n['lava_water']} times, was clear of it after {REACT_TICKS // TPS} s {n['lava_left']} times and spent "
            f"{n['lava_burnt']} ticks in that lava.")
    counter("counter_tower", n["above_ep"], n["above_ok"],
            f"The opponent stood above the bot {n['above_ep']} times ({n['opp_above_ticks']} ticks). The bot climbed "
            f"{n['above_climbed']} times, shot up {n['above_shot']} times, stood at the base {n['above_base']} times and "
            f"was stuck against something {n['above_stuck']} times.")
    counter("counter_bow", n["bow_ep"], n["bow_ok"],
            f"Under bow fire at range {n['bow_ep']} times, the bot closed in {n['bow_closed']} times, got behind a block "
            f"{n['bow_cover']} times, shot back {n['bow_back']} times and only raised the shield {n['bow_shield']} times.")
    counter("counter_web", n["web_ep"], n["web_ok"],
            f"The opponent put {n['web_ep']} cobwebs next to the bot and it was caught more than 1 s in "
            f"{n['web_ep'] - n['web_ok']} of them.")
    counter("counter_eat", n["opp_eat_ep"], n["opp_eat_ok"],
            f"The opponent ate {n['opp_eat_ep']} times and the bot hit or pressured it during {n['opp_eat_ok']} of them.")

    # c. inert actions
    for k in ("web", "block", "water", "lava", "bucket"):
        held, eff, using = n["held_" + k], n["effect_" + k], n["held_using_" + k]
        if not held:
            continue
        name = " and ".join(x for x, _ in acc.names[k].most_common(2))
        if eff == 0 and held >= 40:
            placeable = k in ("web", "block")
            sev = "high" if held >= 100 and (placeable or using >= 40) else ("medium" if placeable or held >= 100 else "low")
            add("inert_hold_" + k, sev,
                f"The bot held {name} for {held} ticks ({held / TPS:.1f} s over {len(acc.where.get('inert_hold_' + k, ()))} "
                f"rounds, longest stretch {mx['held_max_' + k] / TPS:.1f} s, use key down for {using} of them) and no "
                f"{EFFECT[k]} it made ever appeared.", held)
        elif eff and held / eff >= 600 and k in ("web", "block"):
            add("inert_hold_" + k, "low", f"The bot held {name} for {held} ticks for only {eff} {EFFECT[k]} changes.", held)
    for k in ("web", "block", "water", "lava", "bucket", "apple"):
        on, ok, dec = n["press_on_" + k], n["press_ok_" + k], n["press_dec_" + k]
        if k != "apple" and dec >= 10 and on and not n["effect_" + k]:
            scripts = acc.names.get("script_" + k)
            by = f" Scripts behind the presses: {', '.join(f'{s} {c}' for s, c in scripts.most_common(3))}." if scripts else ""
            add("inert_press_" + k, "high", f"The bot pressed use with {WORD[k]} on {dec} decisions ({on} separate presses "
                f"with it in hand) and no {EFFECT[k]} it made ever appeared.{by}", dec)
        elif on >= 3 and ok / on < 0.3:
            word = "a bite that finished" if k == "apple" else f"a {EFFECT[k]} change"
            scripts = acc.names.get("script_" + k)
            by = f" Scripts behind the presses: {', '.join(f'{s} {c}' for s, c in scripts.most_common(3))}." if scripts else ""
            add("inert_press_" + k, "high" if ok == 0 else "medium",
                f"The bot pressed use with {WORD.get(k, 'a golden apple')} {on} times ({n['press_dec_' + k]} decisions) "
                f"and only {ok} presses gave {word}.{by}", on - ok)
    if n["eat_runs"] >= 5 and n["eat_done"] / n["eat_runs"] < 0.5:
        add("eat_cut", "high" if n["eat_done"] == 0 else "medium",
            f"The bot started eating a golden apple {n['eat_runs']} times and kept the apple in hand for the 32 ticks a "
            f"bite needs only {n['eat_done']} times, so most bites were thrown away.", n["eat_runs"] - n["eat_done"])

    # d. capabilities never used
    if not n["bot_place"]:
        sev = "high" if n["held_block"] >= 100 or n["above_ep"] else "medium"
        add("never_block", sev, f"The bot never placed a block in {rounds} rounds"
            + (f" while the opponent placed {n['opp_blocks']}." if n["opp_blocks"] else "."), rounds)
    if not n["bot_web"]:
        add("never_web", "medium" if n["held_web"] else "low", f"The bot never placed a cobweb in {rounds} rounds"
            + (f" though it held one for {n['held_web']} ticks." if n["held_web"] else "."), rounds)
    if not n["cover_ticks"]:
        threat = n["bow_ep"] + n["eat_open_ep"]
        add("never_cover", "high" if threat else "medium",
            f"The bot never had a wall of 2 or more of its own blocks between itself and the opponent"
            + (f", though it was shot at from range {n['bow_ep']} times and ate in the open {n['eat_open_ep']} times." if threat else "."), rounds)
    if n["bot_above_ticks"] < 10:
        add("never_above", "high" if n["above_ep"] else "low",
            f"The bot never stood on high ground above the opponent"
            + (f", while the opponent was above it for {n['opp_above_ticks']} ticks." if n["opp_above_ticks"] else "."), rounds)
    if not n["bot_draw_ticks"]:
        need = n["above_ep"] + n["bow_ep"]
        add("never_bow", "high" if need else "low", "The bot never drew a bow"
            + (f", though the opponent was out of reach above it or shooting from range {need} times." if need else "."), rounds)
    if not n["bot_pour_water"] and (n["lava_ep"] or n["fire_ticks"] or n["lava_ticks"]):
        add("never_water", "medium", f"The bot never poured water, though lava or fire reached it "
            f"({n['lava_ticks']} ticks in lava, {n['fire_ticks']} on fire).", rounds)

    # e. look quality
    if n["look_near_free"] >= 40:
        share = n["look_bad_free"] / n["look_near_free"]
        if share >= 0.25:
            ws = f", {pct(n['look_bad_w'], n['look_near_w'])} with a weapon in hand" if n["look_near_w"] else ""
            add("look_off", "high" if share >= 0.5 else "medium",
                f"Within {LOOK_RANGE:.0f} blocks, and not busy placing or pouring, the bot looked more than "
                f"{LOOK_BAD:.0f} degrees away from the opponent's chest on {pct(n['look_bad_free'], n['look_near_free'])} "
                f"of ticks{ws} ({pct(n['look_bad'], n['look_near'])} of all ticks in range).", n["look_bad_free"])

    # f. stuck
    if n["stuck_ticks"] >= 40:
        add("stuck", "high" if n["stuck_ticks"] >= 200 else "medium",
            f"The bot stood against a wall or block, barely moving, with the opponent more than 4 blocks away, "
            f"{n['stuck_runs']} times for {n['stuck_ticks'] / TPS:.1f} s in all.", n["stuck_ticks"])
    if n["idle_ticks"] >= 100:
        add("idle_far", "high" if n["idle_ticks"] >= 400 else "medium",
            f"The bot stood still in the open with the opponent more than 6 blocks away {n['idle_runs']} times, "
            f"{n['idle_ticks'] / TPS:.1f} s in all.", n["idle_ticks"])

    # g. hazards
    if n["lava_ticks"]:
        add("hazard_lava", "high" if n["lava_ticks"] >= 20 or n["hazard_hp"] >= 4 else "medium",
            f"The bot stood in lava for {n['lava_ticks']} ticks ({n['lava_own_ticks']} of them in lava it poured itself) and "
            f"lost {n['hazard_hp']:.1f} health in and right after lava or fire.", n["lava_ticks"])
    if n["fire_ticks"]:
        add("hazard_fire", "medium", f"The bot stood in fire for {n['fire_ticks']} ticks.", n["fire_ticks"])
    if n["web_ticks"] >= 40:
        add("hazard_web", "medium", f"The bot was inside a cobweb for {n['web_ticks']} ticks.", n["web_ticks"])

    # h. eating in the open
    if n["eat_open_ep"]:
        add("eat_open", "high" if n["eat_open_hp"] >= 3 or n["eat_open_ticks"] >= 64 else "medium",
            f"The bot ate in the open {n['eat_open_ep']} times ({n['eat_open_ticks']} ticks) while the opponent held a bow "
            f"with a clear line to it, and lost {n['eat_open_hp']:.1f} health doing it.", n["eat_open_ep"])

    out.sort(key=lambda f: (-SEVERITY[f["severity"]], -f["count"]))
    return out


# ---------------------------------------------------------------------------------------------------------- output
def stamp_text(stamps, with_file=False):
    return ", ".join((f"{s['file']} " if with_file else "") + f"{s['round']} t{s['t']} ({s['t'] / TPS:.1f} s)" for s in stamps)


def fight_header(meta, path, acc):
    src = meta.get("source", "live")
    opp = meta.get("opponent", "?")
    outs = ", ".join(f"{k} {v}" for k, v in acc.outcomes.most_common())
    return f"{Path(path).name} ({src}, vs {opp}, {len(acc.rounds)} rounds, {outs}, {acc.n['ticks'] / TPS / 60:.1f} min)"


def print_findings(found, top=None, with_file=False, file=sys.stdout):
    gaps = [f for f in found if f["severity"] != "info"]
    info = [f for f in found if f["severity"] == "info"]
    shown = gaps[:top] if top else gaps
    if not top and info:
        print("  opponent techniques seen", file=file)
        for f in info:
            where = f"  [{stamp_text(f['stamps'], with_file)}]" if f["stamps"] else ""
            print(f"    - {f['sentence']}{where}", file=file)
    if not shown:
        print("  no gaps found", file=file)
    for f in shown:
        where = f"  [{stamp_text(f['stamps'], with_file)}]" if f["stamps"] else ""
        print(f"  [{f['severity'].upper()}] {f['key']}  {f['sentence']}{where}", file=file)


def digest_md(fights, pooled, pooled_found):
    lines = [f"# Fight audit digest, {time.strftime('%Y-%m-%d %H:%M')}", ""]
    for fight in fights:
        lines.append(f"## {fight['header']}")
        lines.append("")
        for f in fight["findings"]:
            where = f" Stamps {stamp_text(f['stamps'])}." if f["stamps"] else ""
            lines.append(f"- [{f['severity']}] `{f['key']}` {f['sentence']}{where}")
        lines.append("")
    if len(fights) > 1:
        lines.append(f"## Pooled over {len(fights)} recordings ({len(pooled.rounds)} rounds)")
        lines.append("")
        for f in pooled_found:
            where = f" Stamps {stamp_text(f['stamps'], True)}." if f["stamps"] else ""
            lines.append(f"- [{f['severity']}] `{f['key']}` {f['sentence']}{where}")
        lines.append("")
    return "\n".join(lines)


def ledger_rows(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def write_ledger_md(jsonl, md):
    latest = {}
    for r in ledger_rows(jsonl):
        latest[r["id"]] = r
    fights = list(latest.values())
    keys = {}
    for r in fights:
        for f in r["findings"]:
            k = keys.setdefault(f["key"], {"fights": 0, "count": 0, "first": r["fight_date"], "last": r["fight_date"],
                                           "severity": f["severity"], "sentence": f["sentence"], "sources": Counter(),
                                           "opponents": Counter(), "example": None, "example_date": ""})
            k["fights"] += 1
            k["count"] += f.get("count", 0)
            k["first"] = min(k["first"], r["fight_date"])
            k["last"] = max(k["last"], r["fight_date"])
            if SEVERITY[f["severity"]] > SEVERITY[k["severity"]]:
                k["severity"] = f["severity"]
            k["sources"][r["source"]] += 1
            k["opponents"][r["opponent"]] += 1
            if r["fight_date"] >= k["example_date"]:
                k["example_date"] = r["fight_date"]
                k["sentence"] = f["sentence"]
                s = f["stamps"][0] if f["stamps"] else None
                k["example"] = f"{Path(r['recording']).name} {s['round']} t{s['t']}" if s else Path(r["recording"]).name
    gaps = sorted(((k, v) for k, v in keys.items() if v["severity"] != "info"),
                  key=lambda kv: (-kv[1]["fights"], -SEVERITY[kv[1]["severity"]], -kv[1]["count"]))
    seen = sorted(((k, v) for k, v in keys.items() if v["severity"] == "info"), key=lambda kv: -kv[1]["fights"])
    live = sum(1 for r in fights if r["source"] == "live")
    out = [
        "# Gaps ledger, what the UHC bot cannot counter yet",
        "",
        f"Rebuilt {time.strftime('%Y-%m-%d %H:%M')} from gaps-ledger.jsonl by fight_audit.py. {len(fights)} audited "
        f"recordings ({live} live, {len(fights) - live} simulated). A finding key counts once per recording. Most frequent first.",
        "",
        "| key | severity | fights | first seen | last seen | sources | opponents | latest wording | example |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- | --- |",
    ]
    for k, v in gaps:
        src = ", ".join(f"{s} {c}" for s, c in v["sources"].most_common())
        opp = ", ".join(f"{s} {c}" for s, c in v["opponents"].most_common(4))
        out.append(f"| `{k}` | {v['severity']} | {v['fights']} | {v['first']} | {v['last']} | {src} | {opp} | "
                   f"{v['sentence'].replace('|', '/')} | {v['example']} |")
    out += ["", "## Opponent techniques seen", "", "| technique | fights | first seen | last seen | opponents | latest wording |",
            "| --- | ---: | --- | --- | --- | --- |"]
    for k, v in seen:
        opp = ", ".join(f"{s} {c}" for s, c in v["opponents"].most_common(4))
        out.append(f"| `{k}` | {v['fights']} | {v['first']} | {v['last']} | {opp} | {v['sentence'].replace('|', '/')} |")
    out += ["", "## Recordings", ""]
    for r in sorted(fights, key=lambda r: r["fight_date"]):
        out.append(f"- {r['fight_date']} {r['source']} vs {r['opponent']}, {r['rounds']} rounds "
                   f"({', '.join(f'{k} {v}' for k, v in r['outcomes'].items())}), {len(r['findings'])} findings, {r['recording']}")
    md.write_text("\n".join(out) + "\n", encoding="utf-8")


def audit_file(path):
    meta, rounds = read_recording(path)
    acc = Acc()
    stem = Path(path).stem
    acc.files.append(stem)
    for rnd in rounds:
        analyse_round(rnd, acc, stem)
    return meta, acc


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="*")
    ap.add_argument("--top", type=int, default=0, help="print only the N worst findings per recording")
    ap.add_argument("--no-ledger", action="store_true", help="do not touch the gaps ledger")
    ap.add_argument("--ledger-only", action="store_true", help="rebuild gaps-ledger.md and stop")
    ap.add_argument("--ledger", default=str(HERE / "gaps-ledger.jsonl"))
    ap.add_argument("--out", default=str(HERE / "audits"))
    ap.add_argument("--json", action="store_true", help="print the audits as JSON instead of text")
    args = ap.parse_args(argv)
    ledger = Path(args.ledger)
    md = ledger.with_suffix(".md")
    if args.ledger_only:
        write_ledger_md(ledger, md)
        print(f"rebuilt {md}")
        return 0
    if not args.recordings:
        ap.print_help()
        return 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pooled = Acc()
    fights = []
    new_rows = []
    for path in args.recordings:
        try:
            meta, acc = audit_file(path)
        except (OSError, ValueError) as err:
            print(f"could not audit {path}: {err}", file=sys.stderr)
            continue
        if not acc.rounds:
            print(f"{path}: no rounds with frames, skipped")
            continue
        found = findings_from(acc)
        header = fight_header(meta, path, acc)
        stem = Path(path).stem
        p = Path(path).resolve()
        started = meta.get("started") or time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(p.stat().st_mtime))
        audit = {"recording": str(p), "meta": meta, "header": header, "rounds": acc.rounds, "outcomes": dict(acc.outcomes),
                 "findings": found, "numbers": dict(acc.n), "peaks": dict(acc.mx)}
        (out_dir / f"{stem}.audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
        fights.append(audit)
        pooled.merge(acc)
        new_rows.append({"audited": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": f"{p.name}:{p.stat().st_size}",
                         "recording": str(p), "source": meta.get("source", "live"), "opponent": meta.get("opponent", "?"),
                         "model": meta.get("model"), "fight_date": started[:10], "rounds": len(acc.rounds),
                         "outcomes": dict(acc.outcomes),
                         "findings": [{k: f[k] for k in ("key", "severity", "sentence", "count", "stamps")} for f in found]})
        if args.json:
            continue
        print(f"== {header}")
        print_findings(found, top=args.top)
        print(f"  full audit: {out_dir / (stem + '.audit.json')}")
    if not fights:
        return 1
    pooled_found = findings_from(pooled) if len(fights) > 1 else fights[0]["findings"]
    if len(fights) > 1 and not args.json and not args.top:
        print(f"== pooled over {len(fights)} recordings, {len(pooled.rounds)} rounds")
        print_findings(pooled_found, with_file=True)
    (out_dir / "latest-digest.md").write_text(digest_md(fights, pooled, pooled_found), encoding="utf-8")
    if args.json:
        print(json.dumps({"fights": fights, "pooled": pooled_found}, indent=1))
    if not args.no_ledger:
        with ledger.open("a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row) + "\n")
        write_ledger_md(ledger, md)
        if not args.json:
            print(f"ledger: {len(new_rows)} rows appended to {ledger}, table rebuilt in {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
