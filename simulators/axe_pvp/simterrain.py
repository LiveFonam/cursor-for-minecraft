"""The new mechanics against real Minecraft, tick by tick, on the scripted bots of combatsim/probes_terrain.py. Same shape
as the tool (simreal.py) with one bot alone and no mob.

  uv run simterrain.py sim [--flags TERRAIN FALL FLUIDS FIRE BLOCKS] [--tag NAME] [--scripts step,slab] [--dir traces/terrain]
      one simulator run, writes <dir>/sim-<tag>.jsonl (one line a tick, the real side's fields) and sim-<tag>.json
  node bridge/simterrain.js --arena 32 --rounds 2 --out traces/terrain/real.jsonl [--scripts step,slab]
      the real side (needs a server you run), the trace stays on disk, an older one is renamed
  uv run simterrain.py report [--sim sim-a.jsonl ...] [--real real.jsonl] [--dir traces/terrain]
      the diff per script: position, height, health, fire, water and block measures, writes <dir>/report.md

--settled-start: the bot starts each round with the resting fall speed of a player who stands on the floor, (0 - 0.08)
times 0.98 = -0.0784 a tick, as World.reset gives every entity and as the real side's bot has at its tick 0 (it stood
still before the round). Without it the runner zeroes the velocity, the first tick's move of 0 down finds no floor, so
the second tick runs with the air's 0.02 push instead of the ground's 0.1: the walker falls 0.08 blocks behind the real
one by tick 2 and stays behind (every terrain, UHC and items probe that walks).

Without --flags the run turns on MCSIM_TERRAIN_ALL. Each inherited
MCSIM_ variable is cleared first, so the run's json lists exactly what was on.

Logged every tick in both worlds: t, bx, by, bz (the bot), bvx, bvy, bvz (its velocity from the position change in
the report, the client's own value in the trace), hp, ground, fire (burning), water, lava, the feet level blocks
along x from minus 6 to plus 6 at z 0 as a string (a: air, s: solid, h: half, f: fire, w1 to w8: water amount,
l1 to l8: lava amount) and the block under the bot. The extra command the script issued (place, water, lava) and
whether the world took it.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELDS = ("bx", "by", "bz", "hp", "ground", "fire", "water", "lava")
HEALTH = 1000.0
N_ACT = 11
ROW_X = range(-6, 7)
DEFAULT_FLAGS = ("TERRAIN_ALL",)
SPLIT_RUN = 5


def set_env(flags):
    for k in [k for k in os.environ if k.startswith("MCSIM_")]:
        del os.environ[k]
    on = {}
    for f in flags:
        name = f.strip().lstrip("-").upper().replace("-", "_")
        if not name:
            continue
        name = name if name.startswith("MCSIM_") else f"MCSIM_{name}"
        on[name] = "1"
    os.environ.update(on)
    return on


def row_string(t, a, y):
    """The feet level row along x at z 0 of arena a as the real side logs it."""
    from combatsim import terrain as T
    out = []
    for x in ROW_X:
        ix, iz, iy = x + T.OFF, T.OFF, y - T.Y0
        f = int(t.fluid[a, ix, iz, iy])
        if f == T.WATER:
            out.append(f"w{int(t.famt[a, ix, iz, iy])}")
        elif f == T.LAVA:
            out.append(f"l{int(t.famt[a, ix, iz, iy])}")
        else:
            c = int(t.blocks[a, ix, iz, iy])
            out.append({T.AIR: "a", T.SLAB: "h", T.FIRE: "f"}.get(c, "s"))
    return " ".join(out)


SETTLED = False  # --settled-start: the bot starts with the resting fall speed, not 0 (the module doc)
PROBES = "terrain"  # --probes NAME: combatsim/probes_NAME.py and bridge/probes_NAME.js (uhc, items, ... for the UHC wave)


def run_sim(script, rounds, seed, out_file):
    """The script alone in `rounds` arenas, each its own round, logged a line per tick."""
    import importlib
    from combatsim import terrain as T
    P = importlib.import_module(f"combatsim.probes_{PROBES}")
    from combatsim.world import World
    w = World(rounds, seed=seed, terrain="flat", max_steps=10_000)
    t = w.terrain3d
    if t is None:
        raise SystemExit("MCSIM_TERRAIN is off, nothing to probe")
    t.ceiling = P.CEILING
    w.reset_all()
    w.set_mob(None)
    (bx, bz), yaw = P.START[script]
    for a in range(rounds):
        t.reset([a], features=P.LAYOUTS[script])
    w.pos[:, 0] = [bx, P.start_y(script), bz]
    w.pos[:, 1] = [-12.0, 100.0, -12.0]  # the other side out of the way, never acting
    w.vel[:] = 0.0
    if SETTLED:
        from combatsim.constants import AIRDRAG, GRAVITY
        w.vel[:, :, 1] = -GRAVITY * AIRDRAG  # the resting fall speed of a player on the floor (World.reset)
    w.yaw[:, 0] = yaw
    w.yaw_srv[:, 0] = yaw
    w.on_ground[:] = True
    w.health[:, :] = HEALTH  # 1000 as on the real side, nobody dies, the damage rhythm is what is compared
    kit = P.KIT.get(script, {})
    t.blocks_left[:, 0] = kit.get("blocks", 0)
    t.water_buckets[:, 0] = kit.get("water", 0)
    t.lava_buckets[:, 0] = kit.get("lava", 0)
    if hasattr(P, "setup"):
        P.setup(w, script)  # the probe module's own start state (health, food, items, effects)
    w.observe_all()
    states = [P.new_state() for _ in range(rounds)]
    idle = np.tile(np.array([0, 0, 0, 0, 6, 5, 0, 0, 0, 0, 0]), (rounds, 1))
    for tick in range(P.TICKS + 1):
        extra_rows = [None] * rounds
        taken = [0] * rounds
        if tick % 2 == 0 and tick < P.TICKS:
            acts = np.zeros((rounds, N_ACT), dtype=np.int64)
            for a in range(rounds):
                act, extra = P.act(script, states[a], float(w.pos[a, 0, 0]), float(w.pos[a, 0, 1]), float(w.pos[a, 0, 2]),
                                   float(w.yaw[a, 0]), bool(w.on_ground[a, 0]), float(w.health[a, 0]))
                acts[a] = act
                extra_rows[a] = extra
            # the client acts (keys, look, slot) through client_act, then the extra command lands at once
            p = w.client_act(0, acts)
            w.server_packets(0, p)
            for a in range(rounds):
                e = extra_rows[a]
                if e is None:
                    continue
                m = np.zeros(rounds, dtype=bool)
                m[a] = True
                if e[0] == "place":
                    taken[a] = int(t.place(w, 0, m, e[1])[a])
                elif e[0] == "water":
                    taken[a] = int(t.bucket(w, 0, m, e[1], T.WATER)[a])
                elif e[0] == "lava":
                    taken[a] = int(t.bucket(w, 0, m, e[1], T.LAVA)[a])
                elif hasattr(P, "extra"):
                    taken[a] = int(P.extra(w, a, e))
        for a in range(rounds):
            x, y, z = (float(v) for v in w.pos[a, 0])
            fx, fz = int(math.floor(x)), int(math.floor(z))
            under = int(t.blocks[a, fx + T.OFF, fz + T.OFF, int(math.floor(y)) - 1 - T.Y0]) if 0 <= fx + T.OFF < T.SIZE else -1
            row = {"s": script, "r": a, "t": tick, "bx": round(x, 3), "by": round(y, 3), "bz": round(z, 3),
                   "bvx": round(float(w.vel[a, 0, 0]), 4), "bvy": round(float(w.vel[a, 0, 1]), 4), "bvz": round(float(w.vel[a, 0, 2]), 4),
                   "hp": round(float(w.health[a, 0]), 3), "ground": int(w.on_ground[a, 0]), "fire": int(t.fire_ticks[a, 0] > 0),
                   "water": int(t.cl_water[a, 0]), "lava": int(t.cl_lava[a, 0]), "row": row_string(t, a, 100),
                   "under": "s" if T.SOLID[under] else ("h" if under == T.SLAB else "a"),
                   "a": extra_rows[a], "taken": taken[a]}
            if hasattr(P, "fields"):
                row.update(P.fields(w, a, tick))
            out_file.write(json.dumps(row) + "\n")
        if tick < P.TICKS:
            w.tick()
            if tick % 2 == 1:
                w.T += 0  # ticks already counted inside tick()


def cmd_sim(args):
    global PROBES, SETTLED
    PROBES = getattr(args, "probes", "terrain")
    SETTLED = bool(getattr(args, "settled_start", False))
    import importlib
    P = importlib.import_module(f"combatsim.probes_{PROBES}")
    on = set_env(args.flags if args.flags is not None else DEFAULT_FLAGS)
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    tag = args.tag or "-".join(sorted(k.replace("MCSIM_", "").lower() for k in on)) or "none"
    out = d / f"sim-{tag}.jsonl"
    scripts = args.scripts.split(",") if args.scripts else list(P.SCRIPTS)
    t0 = time.time()
    with open(out, "w") as f:
        for s in scripts:
            run_sim(s, args.rounds, args.seed, f)
    meta = dict(flags=on, seconds=round(time.time() - t0, 1), rounds=args.rounds, scripts=scripts, settled_start=SETTLED)
    (d / f"sim-{tag}.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out} ({meta['seconds']} s)")


# The report

def load(path, drop_away=False):
    """One trace. drop_away leaves out rounds where the bot was ever more than 20 blocks from the arena's middle (dead
    and respawned at the world spawn, as in the first real run), and reports how many."""
    rows = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["s"]][r["r"]].append(r)
    if drop_away:
        for s in list(rows):
            for k in list(rows[s]):
                if any(abs(q["bx"]) > 20 or abs(q["bz"]) > 20 for q in rows[s][k]):
                    print(f"dropped {s} round {k}: the bot left the arena (dead or respawned)", file=sys.stderr)
                    del rows[s][k]
            if not rows[s]:
                del rows[s]
    return rows


def load_real(paths, d):
    """Several real traces, a later file's scripts replace an earlier file's."""
    out = {}
    for p in paths:
        part = load(d / p if not os.path.isabs(p) else p, drop_away=True)
        for s, rounds in part.items():
            out[s] = rounds
    return out


def measures(rounds):
    """Per script summaries over its rounds: the mean trajectory and the events that matter."""
    out = {}
    per = [sorted(r, key=lambda q: q["t"]) for r in rounds.values()]
    T = min(len(r) for r in per)
    xs = np.array([[q["bx"] for q in r[:T]] for r in per])
    ys = np.array([[q["by"] for q in r[:T]] for r in per])
    hp = np.array([[q["hp"] for q in r[:T]] for r in per])
    fire = np.array([[q["fire"] for q in r[:T]] for r in per])
    water = np.array([[q["water"] for q in r[:T]] for r in per])
    out["x"] = xs.mean(axis=0)
    out["y"] = ys.mean(axis=0)
    out["hp"] = hp.mean(axis=0)
    out["final_x"] = float(xs[:, -1].mean())
    out["max_y"] = float(ys.max(axis=1).mean())
    out["min_y"] = float(ys.min(axis=1).mean())
    out["damage"] = float((hp[:, 0] - hp[:, -1]).mean())
    drops = []
    for r in per:
        d = [(q["t"], round(prev["hp"] - q["hp"], 3)) for prev, q in zip(r, r[1:]) if q["hp"] < prev["hp"] - 1e-6]
        drops.append(d)
    out["first_drop"] = float(np.mean([d[0][0] if d else -1 for d in drops]))
    out["drops"] = float(np.mean([len(d) for d in drops]))
    out["fire_ticks"] = float(fire.sum(axis=1).mean())
    out["water_ticks"] = float(water.sum(axis=1).mean())
    out["taken"] = float(np.mean([sum(q.get("taken", 0) for q in r) for r in per]))
    out["rows"] = {t: per[0][t]["row"] for t in (0, 50, 100, 200, 300) if t < T}
    return out


def fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def cmd_report(args):
    if getattr(args, "probes", "terrain") != "terrain":
        import importlib
        return importlib.import_module(f"combatsim.probes_{args.probes}").report(args)
    d = Path(args.dir)
    real = load_real(args.real, d)
    sims = {Path(p).stem: load(d / p if not os.path.isabs(p) else p) for p in args.sim}
    lines = [f"# Terrain probes, the simulator against the real game ({time.strftime('%b %d %H:%M')})", ""]
    lines.append("Each row is one script: the mean over its rounds of the measure in the real game, then in each simulator run, "
                 "then the gap. Position measures in blocks, damage in health, times in ticks.")
    for script in real:
        rm = measures(real[script])
        lines += ["", f"## {script}", "", "| measure | real | " + " | ".join(sims) + " |", "|---|---|" + "---|" * len(sims)]
        for key in ("final_x", "max_y", "min_y", "damage", "first_drop", "drops", "fire_ticks", "water_ticks", "taken"):
            cells = [fmt(rm[key])]
            for name, sm in sims.items():
                if script in sm:
                    v = measures(sm[script])[key]
                    cells.append(f"{fmt(v)} (gap {fmt(abs(v - rm[key]))})")
                else:
                    cells.append("")
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        # the trajectory gap: mean absolute difference in x and y over the round
        for name, sm in sims.items():
            if script in sm:
                s = measures(sm[script])
                n = min(len(s["x"]), len(rm["x"]))
                gx = np.abs(s["x"][:n] - rm["x"][:n]).mean()
                gy = np.abs(s["y"][:n] - rm["y"][:n]).mean()
                gh = np.abs((s["hp"][0] - s["hp"][:n]) - (rm["hp"][0] - rm["hp"][:n])).mean()  # damage so far
                lines.append(f"| trajectory gap ({name}) | | x {gx:.2f}, y {gy:.2f}, health {gh:.2f} |")
        lines.append("")
        lines.append("Feet level row along x (minus 6 to plus 6 at z 0), real then simulator, at ticks 0, 50, 100, 200, 300:")
        for t in rm["rows"]:
            lines.append(f"- t {t} real: `{rm['rows'][t]}`")
            for name, sm in sims.items():
                if script in sm:
                    lines.append(f"- t {t} {name}: `{measures(sm[script])['rows'].get(t, '')}`")
    text = "\n".join(lines) + "\n"
    (d / "report.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--flags", nargs="*", default=None)
    s.add_argument("--tag")
    s.add_argument("--scripts")
    s.add_argument("--rounds", type=int, default=4)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--dir", default="traces/terrain")
    s.add_argument("--probes", default="terrain")
    s.add_argument("--settled-start", action="store_true",
                   help="start the bot with the resting fall speed -0.0784 like the real side, off by default")
    s.set_defaults(fn=cmd_sim)
    r = sub.add_parser("report")
    r.add_argument("--sim", nargs="+", default=["sim-terrain_all.jsonl"])
    r.add_argument("--real", nargs="+", default=["real.jsonl"])
    r.add_argument("--dir", default="traces/terrain")
    r.add_argument("--probes", default="terrain")
    r.add_argument("--out")
    r.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
