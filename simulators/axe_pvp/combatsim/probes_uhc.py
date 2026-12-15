"""Scripted probes for the UHC status mechanics (uhc.py: golden apples, natural regeneration, hunger, potions), played
alone by simterrain.py --probes uhc and bridge/simterrain.js --probes uhc (bridge/probes_uhc.js mirrors this file).
The harness gives 1000 max health, heals to full and gives food 20 and saturation 20 (the saturation effect for 1 s)
before setup(), which then takes 10 health off where a heal is measured.

  gapple       eats a golden apple at once: 32 ticks later food and saturation jump, absorption 4 appears, and
               Regeneration II heals 1 at once and every 25 ticks (4 in all)
  regen        natural regeneration on (the gamerule), at 990 of 1000 health with saturation 20: the saturated heal
               of 1 every 10 ticks, each costing 6 exhaustion
  hunger       sprint jumping back and forth with regeneration off: saturation falls 1 per 4 exhaustion
  drink_heal   drinks a potion of healing: 4 health at the 32nd tick
  splash_heal  throws a splash potion of healing straight up: it falls back on the bot, a full 4
  splash_far   throws one at the floor 2 blocks ahead: the splash scaled by the distance (about 2)
  poison       drinks poison: 1 magic damage at once and every 25 ticks for 900 ticks
  speed        drinks swiftness, then walks: 1.2 times the walking speed
  fire_res     drinks fire resistance, then walks into the terrain probes' lava hole: no damage, still burning
"""

import json
from pathlib import Path

from . import probes_terrain as PT, uhc
from .constants import EYE  # noqa: F401

SCRIPTS = ("gapple", "regen", "hunger", "drink_heal", "splash_heal", "splash_far", "poison", "speed", "fire_res")
TICKS = 300
STEPS = TICKS // 2
CEILING = PT.CEILING
FLOOR = PT.FLOOR
TOWER = {}
EAST_YAW = PT.EAST_YAW
LAYOUTS = {s: [] for s in SCRIPTS}
LAYOUTS["fire_res"] = PT.LAYOUTS["lava"]
START = {s: ((0.5, 0.5), EAST_YAW) for s in SCRIPTS}
KIT = {}
HEALTH = 1000.0
DAMAGED = {"gapple", "regen", "drink_heal", "splash_heal", "splash_far"}
DAMAGE_STEP = 30  # the gapple script takes 6 magic damage at tick 60, through the absorption (ledger row 11)
POTION_OF = {"drink_heal": "healing", "poison": "poison", "speed": "swiftness", "fire_res": "fire_resistance"}
SPLASH = {"splash_heal", "splash_far"}
WAIT = 17  # steps (34 ticks) before the drinker moves, the drink takes 32 ticks


def start_y(script):
    return FLOOR


def new_state():
    return {"n": 0, "done": False, "in_at": -1}


def setup(w, script):
    """The start state the real harness has after its heal, saturation and the script's damage."""
    u = w.uhc
    if u is None:
        raise SystemExit("MCSIM_HUNGER, MCSIM_GAPPLE or MCSIM_POTIONS is off, nothing to probe")
    w.max_health[:, 0] = HEALTH
    w.health[:, 0] = HEALTH  # the DAMAGED scripts take 10 at tick 0 through the extra, on both sides
    u.food[:, 0] = 20
    u.saturation[:, 0] = 20.0
    u.exhaustion[:, 0] = 0.0
    u.food_timer[:, 0] = 0
    u.regen = script == "regen"  # the gamerule the real side sets for this script alone
    u.gapples[:, 0] = 8 if script == "gapple" else 0
    u.potion_count[:, 0] = 0
    u.splash_count[:, 0] = 0
    if script in POTION_OF:
        u.potion_count[:, 0, uhc.POTION_ID[POTION_OF[script]]] = 1
    if script in SPLASH:
        u.splash_count[:, 0, uhc.POTION_ID["healing"]] = 4


def act(script, st, x, y, z, yaw, ground, hp):
    """One step of a script. Returns (action, extra) with extra None, ("eat",), ("drink", potion) or ("throw", potion)."""
    n = st["n"]
    st["n"] = n + 1
    a = [0, 0, 0, 0, 6, 5, 0, 0, 1 if n == 0 else 0, 0, 0]
    extra = None
    if script in DAMAGED and n == 0:
        extra = ("damage", 10.0)  # both sides start the round 10 down (the real side: rcon damage)
    if script == "gapple":
        if n == 1:
            extra = ("eat",)
        elif n == DAMAGE_STEP:
            extra = ("damage", 6.0)
    elif script == "regen":
        pass
    elif script == "hunger":
        a[0] = 1
        a[2] = 1
        a[3] = 1
        if n in (20, 60, 100, 140):
            a[4] = 13  # turn 180 degrees, about 10 blocks each way
    elif script in POTION_OF:
        if n == (1 if script in DAMAGED else 0):
            extra = ("drink", POTION_OF[script])
        elif script == "speed" and n >= WAIT:
            a[0] = 1
        elif script == "fire_res" and n >= WAIT:
            m = n - WAIT
            if st["in_at"] < 0 and y < FLOOR - 0.05:
                st["in_at"] = m
            if st["in_at"] < 0:
                a[0] = 1
            elif m < st["in_at"] + 20:
                a[0] = 0
            else:
                a[0] = 1
                a[3] = 1
    elif script == "splash_heal":
        if n in (0, 1):
            a[5] = 10  # 40 degrees up twice, the throw adds 20 more
        elif n == 2:
            extra = ("throw", "healing")
    elif script == "splash_far":
        if n == 0:
            a[5] = 0  # 40 degrees down, the throw's 20 up leaves 20 down
        elif n == 1:
            extra = ("throw", "healing")
    else:
        raise ValueError(f"no script {script}")
    return a, extra


def extra(w, a, e):
    """The simulator side of an extra command for arena a. Returns whether it was taken."""
    import numpy as np
    m = np.zeros(w.A, dtype=bool)
    m[a] = True
    u = w.uhc
    if e[0] == "eat":
        return bool(u.start_eat(w, 0, m)[a])
    if e[0] == "drink":
        return bool(u.start_drink(w, 0, m, e[1])[a])
    if e[0] == "throw":
        return bool(u.throw_splash(w, 0, m, e[1])[a])
    if e[0] == "damage":
        u.hurt_env(w, 0, m, float(e[1]), "magic")  # the real side: rcon damage <name> 6 minecraft:magic
        return True
    return False


def fields(w, a, tick):
    u = w.uhc
    eff = " ".join(uhc.EFFECT_NAMES[i] for i in range(uhc.N_EFFECTS) if u.duration[a, 0, i] > 0)
    return {"food": int(u.food[a, 0]), "sat": round(float(u.saturation[a, 0]), 3), "absorb": round(float(u.absorption[a, 0]), 3),
            "eff": eff, "using": int(w.using[a, 0])}


# The report

def rows_by_round(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out.setdefault(r["s"], {}).setdefault(r["r"], []).append(r)
    return out


def measures(rows):
    """One round's numbers: health changes as (tick, delta) events, food and saturation at the end, the absorption
    seen, the distance walked after the drink, fire ticks."""
    rows = sorted(rows, key=lambda r: r["t"])
    hp = [r["hp"] for r in rows]
    events = [(rows[i]["t"], round(hp[i] - hp[i - 1], 3)) for i in range(1, len(rows)) if abs(hp[i] - hp[i - 1]) > 1e-6]
    heals = [e for e in events if e[1] > 0]
    hurts = [e for e in events if e[1] < 0]
    absorb = [r.get("absorb") for r in rows if r.get("absorb") is not None]
    x0 = rows[min(WAIT * 2, len(rows) - 1)]["bx"]
    return {
        "healed": round(sum(d for _, d in heals), 3), "heals": len(heals), "first_heal": heals[0][0] if heals else None,
        "last_heal": heals[-1][0] if heals else None, "hurt": round(-sum(d for _, d in hurts), 3), "hurts": len(hurts),
        "first_hurt": hurts[0][0] if hurts else None, "food_end": rows[-1].get("food"), "sat_end": rows[-1].get("sat"),
        "sat_min": min((r["sat"] for r in rows if r.get("sat") is not None), default=None),
        "absorb_max": max(absorb) if absorb else None, "walked": round(rows[-1]["bx"] - x0, 3),
        "fire_ticks": sum(r.get("fire", 0) for r in rows), "min_y": round(min(r["by"] for r in rows), 3),
    }


KEYS = ("healed", "heals", "first_heal", "last_heal", "hurt", "hurts", "first_hurt", "food_end", "sat_end", "sat_min",
        "absorb_max", "walked", "fire_ticks", "min_y")


def mean(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 3)


def fmt(v):
    return "" if v is None else (str(v) if isinstance(v, int) else f"{v:g}")


def report(args):
    import time
    d = Path(args.dir)
    real_paths = [d / p if not Path(p).is_absolute() else Path(p) for p in args.real]
    sim_paths = [d / p if not Path(p).is_absolute() else Path(p) for p in args.sim]
    real = {}
    for p in real_paths:
        for s, rounds in rows_by_round(p).items():
            real.setdefault(s, {}).update({f"{p.stem}-{k}": v for k, v in rounds.items()})
    sims = {p.stem: rows_by_round(p) for p in sim_paths}
    lines = [f"# UHC status probes, the simulator against the real game ({time.strftime('%b %d %H:%M')})", "",
             "Each row is one script: the mean over its rounds of the measure in the real game, then in each simulator run, then the gap. "
             "Health in health points (1000 max in the probes), times in ticks from the round's first tick, walked in blocks."]
    for script in SCRIPTS:
        if script not in real and not any(script in sm for sm in sims.values()):
            continue
        rm = {k: mean([measures(r)[k] for r in real.get(script, {}).values()]) for k in KEYS}
        lines += ["", f"## {script}", "", "| measure | real | " + " | ".join(sims) + " | gap |", "|---|---|" + "---|" * len(sims) + "---|"]
        for key in KEYS:
            cells = [fmt(rm[key])]
            gap = ""
            for name, sm in sims.items():
                v = mean([measures(r)[key] for r in sm.get(script, {}).values()])
                cells.append(fmt(v))
                if v is not None and rm[key] is not None:
                    gap = f"{v - rm[key]:+g}"
            lines.append(f"| {key} | " + " | ".join(cells) + f" | {gap} |")
    out = Path(args.out) if getattr(args, "out", None) else d / "report.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")
