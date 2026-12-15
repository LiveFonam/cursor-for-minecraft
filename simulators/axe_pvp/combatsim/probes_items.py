"""Side by side probes for the UHC items (combatsim/uhc_items.py): ender pearls and cobwebs, one scripted bot alone in
both worlds through simterrain.py --probes items (the simulator) and bridge/simterrain.js --probes items --arena 33
(the real server). bridge/probes_items.js is this file line for line, combatsim/uhctest_items.py checks they agree.
The fishing rod needs two players and lives in the two bot tool (probes_pvp.py rod_pull and rod_miss).

Each 100 ms step a script reads the bot's position, yaw, ground flag and health and returns the 11 number action plus
an extra command: ("pearl", 0) throws an ender pearl, ("dig", spot) starts digging the block at a terrain.py spot with
the item in hand, ("web", spot) places a cobweb there, ("water", spot) empties the bucket there.

  pearl_flat   stands still looking level toward plus x, throws a pearl at step 2: the flight, the landing on the
               floor about 14 blocks out, the teleport, the 5 damage
  pearl_up     the same looking 45 degrees up: the pearl meets the far wall or the ceiling, the teleport, the fall
  pearl_wall   a 3 tall wall 2.5 blocks ahead: the pearl hits its face at eye height, the bot lands against it
  web_walk     a cobweb 2.5 blocks ahead at feet height: the walker enters it, holds jump from tick 40, never gets out
               upward
  web_head     cobwebs at the feet and the head from the start: the walk out of them
  web_place    stands still, places a cobweb on the block ahead at step 5, walks into it from step 8
  web_cut      a cobweb on the block ahead, the sword cuts it from step 5 (8 ticks)
  web_water    a cobweb 2 blocks ahead, the water bucket on the block between at step 5: the flow destroys it (the
               bucket beside a web failed for real: the ray to the floor's top face ran along the web's edge, and a
               cobweb's outline is a full block, so the server met the web first and refused the use)
"""

import math

SCRIPTS = ("pearl_flat", "pearl_up", "pearl_wall", "web_walk", "web_head", "web_place", "web_cut", "web_water")
TICKS = 200
STEPS = TICKS // 2
CEILING = 118
FLOOR = 100
EAST_YAW = -math.pi / 2  # looks toward plus x (mineflayer: yaw 0 is minus z)
UP_PITCH = math.pi / 4  # mineflayer pitch, positive looks up
PEARLS = 16
WEBS = 8
WEB_AHEAD = [("web", 1, FLOOR, 0, 1, 1, 1)]  # the block east of the feet block, terrain.py spot 0
LAYOUTS = {
    "pearl_flat": [],
    "pearl_up": [],
    "pearl_wall": [("step", 3, FLOOR, -2, 1, 5, 3)],
    "web_walk": [("web", 3, FLOOR, 0, 1, 1, 1)],
    "web_head": [("web", 0, FLOOR, 0, 1, 1, 2)],
    "web_place": [],
    "web_cut": WEB_AHEAD,
    "web_water": [("web", 2, FLOOR, 0, 1, 1, 1)],
}
START = {s: ((0.5, 0.5), EAST_YAW) for s in SCRIPTS}
KIT = {"web_water": dict(water=1)}
PITCH = {"pearl_up": UP_PITCH}
PEARL_STEP = 2
WEB_PLACE_STEP = 5
DIG_STEP = 5
WATER_STEP = 5
JUMP_FROM_STEP = 20


def start_y(script):
    return FLOOR


def new_state():
    return {"n": 0, "done": False}


def setup(w, script):
    """The simulator's start state: the look of the pearl scripts, the items of the kit."""
    it = w.uhc.items
    if script.startswith("pearl"):
        it.pearls[:, 0] = PEARLS
    if script == "web_place":
        w.terrain3d.webs_left[:, 0] = WEBS
    if script in PITCH:
        w.pitch[:, 0] = PITCH[script]


def extra(w, a, e):
    """The simulator side of the extra commands the terrain harness does not know."""
    import numpy as np
    from combatsim import terrain as T
    m = np.zeros(w.A, dtype=bool)
    m[a] = True
    kind, spot = e
    it = w.uhc.items
    if kind == "pearl":
        return bool(it.throw_pearl(w, 0, m)[a])
    if kind == "dig":
        it.start_dig(a, 0, spot)
        return True
    if kind == "web":
        return bool(w.terrain3d.place(w, 0, m, spot, code=T.WEB)[a])
    raise ValueError(f"no extra {kind}")


def fields(w, a, tick):
    """What the log keeps beyond the terrain harness's fields: the cobwebs left in the arena, the client's web flag,
    the pearl's position while it flies, the teleports and pearl damage so far."""
    from combatsim import terrain as T
    it = w.uhc.items
    t = w.terrain3d
    out = {"webs": int((t.blocks[a] == T.WEB).sum()), "inweb": int(t.in_web[a, 0]),
           "tps": int(it.teleports[a, 0]), "pdmg": round(float(it.pearl_damage[a, 0]), 3)}
    if it.pearl_alive[a, 0]:
        p = it.pearl_pos[a, 0]
        out["px"], out["py"], out["pz"] = round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)
    else:
        out["px"] = out["py"] = out["pz"] = None
    return out


def act(script, st, x, y, z, yaw, ground, hp):
    """One step of a script. Returns (action, extra) with extra None or (kind, spot)."""
    n = st["n"]
    st["n"] = n + 1
    a = [0, 0, 0, 0, 6, 5, 0, 0, 1 if n == 0 else 0, 0, 0]
    extra = None
    if script.startswith("pearl"):
        if n == PEARL_STEP and not st["done"]:
            extra = ("pearl", 0)
            st["done"] = True
    elif script == "web_walk":
        a[0] = 1
        if n >= JUMP_FROM_STEP:
            a[3] = 1
    elif script == "web_head":
        a[0] = 1
    elif script == "web_place":
        if n == WEB_PLACE_STEP:
            extra = ("web", 0)
        elif n > WEB_PLACE_STEP + 2:
            a[0] = 1
    elif script == "web_cut":
        if n == 0:
            a[8] = 2  # the sword in hand
        if n == DIG_STEP:
            extra = ("dig", 0)
    elif script == "web_water":
        if n == WATER_STEP:
            extra = ("water", 0)
    else:
        raise ValueError(f"no script {script}")
    return a, extra



def _mean(vals):
    import numpy as np
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def measures(rounds):
    """Per script over its rounds, the numbers the ledger needs: when the pearl flew and landed and where the thrower
    came down and what it cost, when the walker met the web, its crawl a tick inside and its peak height, when a web
    was placed or went and how long after the command."""
    import numpy as np
    per = [sorted(r, key=lambda q: q["t"]) for r in rounds.values()]
    out = {k: [] for k in ("throw_t", "land_t", "pearl_max_x", "pearl_peak_y", "tele_t", "land_x", "land_y", "dmg", "dmg_t",
                           "first_in_t", "in_ticks", "crawl_a_tick", "peak_y", "final_x", "webs_0", "placed_t", "gone_t", "cmd_t",
                           "gone_after_cmd")}
    for r in per:
        flying = [q.get("px") is not None for q in r]
        tt = next((q["t"] for q, f in zip(r, flying) if f), None)
        lt = next((q["t"] for q, f in zip(r, flying) if tt is not None and q["t"] > tt and not f), None)
        out["throw_t"].append(tt)
        out["land_t"].append(lt)
        out["pearl_max_x"].append(max((q["px"] for q, f in zip(r, flying) if f), default=None))
        out["pearl_peak_y"].append(max((q["py"] for q, f in zip(r, flying) if f), default=None))
        out["tele_t"].append(next((q["t"] for q in r if (q.get("tp") or 0) > 0 or (q.get("tps") or 0) > 0), None))
        if lt is not None:
            q = next(q for q in r if q["t"] == lt)
            out["land_x"].append(q["bx"])
            out["land_y"].append(q["by"])
        hp0 = r[0]["hp"]
        out["dmg"].append(hp0 - min(q["hp"] for q in r))
        out["dmg_t"].append(next((q["t"] for q in r if q["hp"] < hp0 - 1e-6), None))
        iw = [q.get("inweb") or 0 for q in r]
        out["first_in_t"].append(next((q["t"] for q, i in zip(r, iw) if i), None))
        out["in_ticks"].append(sum(1 for i in iw if i))
        dx = [r[i + 1]["bx"] - r[i]["bx"] for i in range(len(r) - 1) if iw[i] and iw[i + 1]]
        out["crawl_a_tick"].append(float(np.median(dx)) if len(dx) >= 5 else None)
        out["peak_y"].append(max(q["by"] for q in r))
        out["final_x"].append(r[-1]["bx"])
        webs = [q.get("webs") or 0 for q in r]
        out["webs_0"].append(webs[0])
        out["placed_t"].append(next((q["t"] for q, n in zip(r, webs) if n > webs[0]), None))
        top, gone = webs[0], None
        for q, n in zip(r, webs):
            if n < top:
                gone = q["t"]
                break
            top = max(top, n)
        out["gone_t"].append(gone)
        cmd = next((q["t"] for q in r if q.get("a") and q["a"][0] in ("dig", "water", "web", "pearl")), None)
        out["cmd_t"].append(cmd)
        out["gone_after_cmd"].append(gone - cmd if gone is not None and cmd is not None else None)
    return {k: _mean(v) for k, v in out.items()}


PEARL_KEYS = ("cmd_t", "throw_t", "land_t", "pearl_max_x", "pearl_peak_y", "tele_t", "land_x", "land_y", "dmg", "dmg_t")
WEB_KEYS = ("first_in_t", "in_ticks", "crawl_a_tick", "peak_y", "final_x", "webs_0", "cmd_t", "placed_t", "gone_t", "gone_after_cmd")


def report(args):
    """The simulator traces against the real one, a table a script. Writes <dir>/report.md (or --out)."""
    import os
    import sys
    import time
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import simterrain as S
    d = Path(args.dir)
    real = S.load_real(args.real, d)
    sims = {Path(p).stem: S.load(d / p if not os.path.isabs(p) else p) for p in args.sim}
    lines = [f"# UHC items probes, the simulator against the real game ({time.strftime('%b %d %H:%M')})", "",
             "Ticks are server ticks from the round's start, positions arena relative, a mean over the rounds, blank when a "
             "trace never saw the event. crawl_a_tick is the median x move a tick while the client flags itself in a web.", ""]
    for script in SCRIPTS:
        cols = {name: measures(sm.get(script, {})) for name, sm in sims.items()}
        cols["real"] = measures(real.get(script, {}))
        lines += [f"## {script}", "", "| measure | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for k in PEARL_KEYS if script.startswith("pearl") else WEB_KEYS:
            lines.append(f"| {k} | " + " | ".join("" if c.get(k) is None else f"{c[k]:.3f}" for c in cols.values()) + " |")
        lines.append("")
    out = Path(args.out) if getattr(args, "out", None) else d / "report.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
