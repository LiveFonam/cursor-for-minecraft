"""The simulator against real Minecraft, tick by tick, on the same 5 scripted bots (combatsim/probes.py).

  uv run simreal.py sim [--sim-flags chaser-box chaser-close] [--env MCSIM_X=1] [--sim-kwargs '{"ping": [0, 0]}']
                        [--tag NAME] [--rounds 64] [--replay traces/zombie/real.jsonl] [--dir traces/zombie]
      one simulator run, writes <dir>/sim-<tag>.npz and sim-<tag>.json (its flags, seconds)
  node bridge/simreal.js --arena 30 --rounds 6 --out traces/zombie/real.jsonl
      the real side (needs the server), the trace stays on disk, an older trace is renamed, never overwritten
  uv run simreal.py report [--sim sim-a.npz sim-b.npz] [--real real.jsonl] [--dir traces/zombie]
      the diff of every simulator run given against the real trace, writes <dir>/report.md, prints it
  uv run simreal.py sweep --sets "chaser-box chaser-close" "chaser-box chaser-close chaser-goal" "" [--replay ...]
      one simulator run per flag set (each in its own process), then one report ranking them against the real trace

Simulator flags. --sim-flags names MCSIM_ variables to set to 1 (chaser-box, CHASER_CLOSE and MCSIM_CHASER_CLOSE all
mean MCSIM_CHASER_CLOSE=1), --env sets any variable to any value, --sim-kwargs passes extra SimVecEnv arguments. Every
inherited MCSIM_ variable is cleared first, so the run's json lists exactly what was on. Without --sim-flags the run
uses the box reach and the 0.45 waypoint rule (chaser-box chaser-close), the confirmed fixes.

Two ways to play the simulator side. Closed loop (the default): the same scripts decide from the simulator's own state,
64 rounds a pair. Replay (--replay a real trace): each simulated round plays, step by step, the exact actions the bot
sent in one real round, so a gap cannot come from the script reacting to a different state.

Both sides play each script against zombie apex and Gad for 300 ticks (15 s) from the same start spots on a flat
arena, with 1000 health on both sides so nobody dies and every round lasts the full 15 s. Gad never sprints and never
ramps in either world (a random burst would drown the per tick comparison).

Logged every tick: bot and mob position (the mob as the bot's client sees it, in both worlds), health of both,
the mob's attacks (a swing in the real game, the attack timer in the simulator, plus any damage taken) and whether
the shield is up. Velocities come from the position change, so both worlds measure them the same way.
"""

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELDS = ("bx", "bz", "mx", "mz", "bhp", "mhp", "matk", "shield")
F = {k: i for i, k in enumerate(FIELDS)}
HEALTH = 1000.0
DEFAULT_FLAGS = ("chaser-box", "chaser-close")
MERGE_TICKS = 3  # a swing and the damage it does, a tick apart, are one attack
KB_TICKS = 10
# A split is the first tick where the two worlds' round means differ by more than this for 5 ticks in a row
SPLIT = {"distance": (0.5, "blocks"), "bot speed": (1.0, "blocks a second"), "mob speed": (1.0, "blocks a second"),
         "damage taken": (3.0, "health"), "mob attacks": (1.0, "attacks"), "damage dealt": (3.0, "health")}
SPLIT_RUN = 5
N_ACT = 11


def flag_var(name):
    """chaser-box, --chaser-box, CHASER_BOX and MCSIM_CHASER_BOX all name MCSIM_CHASER_BOX."""
    name = name.strip().lstrip("-").upper().replace("-", "_")
    return name if name.startswith("MCSIM_") else f"MCSIM_{name}"


def set_sim_env(flags, env_pairs, keep=False):
    """Sets this process's MCSIM_ variables to exactly the flags (each 1) and the KEY=VALUE pairs. Returns them."""
    if not keep:
        for k in [k for k in os.environ if k.startswith("MCSIM_")]:
            del os.environ[k]
    on = {flag_var(f): "1" for f in flags if f.strip()}
    for pair in env_pairs or ():
        k, _, v = pair.partition("=")
        on[k.strip()] = v
    os.environ.update(on)
    return on


# The simulator side

def real_actions(trace, mob, script, steps):
    """The actions the real bot sent, (rounds, steps, 11), from a real trace's rows. A step with no action (the mob out of
    sight) holds the last controls with no swing, no turn and no slot change, like the bot client not being called."""
    rounds = defaultdict(dict)
    for row in trace:
        if row["m"] == mob and row["s"] == script and row.get("a") is not None and row["t"] % 2 == 0:
            rounds[row["r"]][row["t"] // 2] = row["a"]
    out = []
    for r in sorted(rounds):
        seq, last = [], [0, 0, 0, 0, 6, 5, 0, 0, 0, 0, 0]
        for n in range(steps):
            a = rounds[r].get(n)
            if a is None:
                a = list(last)
                a[4], a[5], a[6], a[8] = 6, 5, 0, 0
            seq.append(a)
            last = a
        out.append(seq)
    return np.asarray(out, dtype=np.int64).reshape(len(out), steps, N_ACT)


def run_sim_pair(mob, script, rounds, seed, kwargs=None, replay=None):
    """One script against one mob in the simulator. replay is None (the script decides) or (rounds, steps, 11) actions
    to play as they are. Returns the per tick log (rounds, 301, fields), the actions (rounds, 150, 11) and how many
    rounds ended early (dropped, it should be none)."""
    from combatsim import probes
    from combatsim.constants import ZOMBIE_ATTACK_TICKS, ZOMBIES
    from combatsim.env import SimVecEnv

    if replay is not None:
        rounds = len(replay)
    ZOMBIES["gad"]["sprint_chance"] = 0.0
    args = dict(arenas=rounds, opponent="zombie", zombie=mob, level=0, seed=seed, terrain="flat", max_steps=10_000)
    args.update(kwargs or {})
    env = SimVecEnv(**args)
    w = env.world
    w.max_health[:, :] = HEALTH
    env.reset()
    w.gad_rounds = 0
    (bx, bz), (mx, mz) = probes.START[script]
    w.pos[:, 0, 0], w.pos[:, 0, 2] = bx, bz
    w.pos[:, 1, 0], w.pos[:, 1, 2] = mx, mz
    for s, yaw in ((0, probes.face_yaw(bx, bz, mx, mz)), (1, probes.face_yaw(mx, mz, bx, bz))):
        w.yaw[:, s] = yaw
        w.yaw_srv[:, s] = yaw
    w.mob_goal[:] = (mx, mz)
    w.hist_pos[:] = w.pos[:, :, None, :]
    w.hist_yaw[:] = w.yaw[:, :, None]
    w.update_seen()
    w.observe_all()

    T = probes.TICKS
    log = np.full((rounds, T + 1, len(FIELDS)), np.nan)
    acts_log = np.zeros((rounds, probes.STEPS, N_ACT), dtype=np.int64)
    clock = {"t": 0}

    def record(t):
        log[:, t, F["bx"]] = w.pos[:, 0, 0]
        log[:, t, F["bz"]] = w.pos[:, 0, 2]
        log[:, t, F["mx"]] = w.seen_pos[:, 0, 0]
        log[:, t, F["mz"]] = w.seen_pos[:, 0, 2]
        log[:, t, F["bhp"]] = w.health[:, 0]
        log[:, t, F["mhp"]] = w.health[:, 1]
        log[:, t, F["matk"]] = (w.mob_cd == ZOMBIE_ATTACK_TICKS).astype(float)
        log[:, t, F["shield"]] = w.shield_up[:, 0].astype(float)

    tick = w.tick

    def logged_tick():
        tick()
        clock["t"] += 1
        if clock["t"] <= T:
            record(clock["t"])

    w.tick = logged_tick
    record(0)
    log[:, 0, F["matk"]] = 0.0
    states = [probes.new_state() for _ in range(rounds)]
    ended = np.zeros(rounds, dtype=bool)
    n = 0
    while clock["t"] < T:
        if replay is not None:
            acts = replay[:, min(n, replay.shape[1] - 1)]
        else:
            seen = w.seen_pos[:, 0]
            acts = np.array([probes.act(script, states[i], w.pos[i, 0, 0], w.pos[i, 0, 2], w.yaw[i, 0],
                                        seen[i, 0], seen[i, 2]) for i in range(rounds)], dtype=np.int64)
        if n < probes.STEPS:
            acts_log[:, n] = acts
        _, _, dones, _ = env.step(acts)
        ended |= np.asarray(dones, dtype=bool)
        n += 1
    return log[~ended], acts_log[~ended], int(ended.sum())


def cmd_sim(args):
    flags = DEFAULT_FLAGS if args.sim_flags is None else args.sim_flags
    on = set_sim_env(flags, args.env, keep=args.keep_env)
    kwargs = json.loads(args.sim_kwargs) if args.sim_kwargs else {}
    from combatsim import probes
    trace = read_trace(args.replay) if args.replay else None
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or ("replay" if trace else "default")
    arrays, notes = {}, {}
    start = time.time()
    for mob in args.mobs or probes.MOBS:
        for script in args.scripts or probes.SCRIPTS:
            replay = None
            if trace is not None:
                replay = real_actions(trace, mob, script, probes.STEPS)
                if not len(replay):
                    print(f"{mob:5s} {script:11s} not in the real trace, skipped")
                    continue
            log, acts, ended = run_sim_pair(mob, script, args.rounds, args.seed, kwargs, replay)
            arrays[f"{mob}/{script}"] = log
            arrays[f"acts:{mob}/{script}"] = acts
            notes[f"{mob}/{script}"] = ended
            print(f"{mob:5s} {script:11s} {len(log)} rounds" + (f", {ended} ended early and dropped" if ended else ""))
    np.savez_compressed(out / f"sim-{tag}.npz", **arrays)
    meta = {"tag": tag, "env": on, "sim_kwargs": kwargs, "replay": args.replay, "rounds": args.rounds,
            "seed": args.seed, "ended": notes, "seconds": round(time.time() - start, 1),
            "when": time.strftime("%Y-%m-%d %H:%M")}
    (out / f"sim-{tag}.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out / f'sim-{tag}.npz'} with {', '.join(f'{k}={v}' for k, v in on.items()) or 'no simulator flags'}"
          f" in {time.time() - start:.0f} s")


# Loading

def read_trace(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                rows.append(json.loads(line))
    return rows


def load_sim(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files if not k.startswith("acts:")}


def load_real(path):
    """bridge/simreal.js rows: {s, m, r, t, bx, bz, mx, mz, bhp, mhp, matk, shield, a, ...}, one per tick."""
    rows = defaultdict(dict)
    for row in read_trace(path):
        rows[(row["m"], row["s"], row["r"])][row["t"]] = row
    out = defaultdict(list)
    for (m, s, r), ticks in sorted(rows.items()):
        log = np.full((max(ticks) + 1, len(FIELDS)), np.nan)
        for t, row in ticks.items():
            log[t] = [np.nan if row.get(k) is None else float(row[k]) for k in FIELDS]
        out[f"{m}/{s}"].append(log)
    result = {}
    for k, v in out.items():
        T = min(len(x) for x in v)
        result[k] = np.stack([x[:T] for x in v])
    return result


# Measures

def drops(series):
    """Ticks where a health series fell, and by how much."""
    d = -np.diff(series)
    t = np.flatnonzero(d > 0.01) + 1
    return t, d[t - 1]


def merged(ticks):
    out = []
    for t in sorted(ticks):
        if not out or t - out[-1] > MERGE_TICKS:
            out.append(int(t))
    return out


def moved(log, t, x, z):
    if t + KB_TICKS > log.shape[0] - 1:
        return None
    a, b = log[t], log[t + KB_TICKS]
    return math.hypot(b[F[x]] - a[F[x]], b[F[z]] - a[F[z]])


def measure(logs):
    """Per round events and per tick curves of one world, one mob, one script. logs is (rounds, ticks, fields)."""
    m = defaultdict(list)
    curves = defaultdict(list)
    for log in logs:
        log = log.copy()
        for k in ("bx", "bz", "mx", "mz", "bhp", "mhp"):
            col = log[:, F[k]]  # a tick the real client missed keeps the last value
            for t in range(1, len(col)):
                if np.isnan(col[t]):
                    col[t] = col[t - 1]
        dist = np.hypot(log[:, F["bx"]] - log[:, F["mx"]], log[:, F["bz"]] - log[:, F["mz"]])
        bspeed = np.r_[0.0, np.hypot(np.diff(log[:, F["bx"]]), np.diff(log[:, F["bz"]])) * 20]
        mspeed = np.r_[0.0, np.hypot(np.diff(log[:, F["mx"]]), np.diff(log[:, F["mz"]])) * 20]
        taken_t, taken = drops(log[:, F["bhp"]])
        dealt_t, dealt = drops(log[:, F["mhp"]])
        attacks = merged(list(np.flatnonzero(np.nan_to_num(log[:, F["matk"]]) > 0)) + list(taken_t))
        m["first attack"].append(attacks[0] if attacks else np.nan)
        m["attack interval"] += list(np.diff(attacks))
        m["attacks"].append(len(attacks))
        m["damage per mob hit"] += list(taken)
        m["damage per bot hit"] += list(dealt)
        m["first bot hit"].append(dealt_t[0] if len(dealt_t) else np.nan)
        m["distance at mob hit"] += [dist[t] for t in taken_t]
        m["distance 10 ticks after"] += [dist[t + KB_TICKS] for t in taken_t if t + KB_TICKS < len(dist)]
        m["bot knockback"] += [v for v in (moved(log, t, "bx", "bz") for t in taken_t) if v is not None]
        m["mob knockback"] += [v for v in (moved(log, t, "mx", "mz") for t in dealt_t) if v is not None]
        curves["distance"].append(dist)
        curves["bot speed"].append(bspeed)
        curves["mob speed"].append(mspeed)
        curves["damage taken"].append(log[0, F["bhp"]] - log[:, F["bhp"]])
        curves["damage dealt"].append(log[0, F["mhp"]] - log[:, F["mhp"]])
        att = np.zeros(len(dist))
        for t in attacks:
            att[t:] += 1
        curves["mob attacks"].append(att)
    return {k: np.asarray(v, dtype=float) for k, v in m.items()}, {k: np.mean(v, axis=0) for k, v in curves.items()}


SCALARS = [("first attack", "ticks"), ("attack interval", "ticks"), ("damage per mob hit", "health"),
           ("distance at mob hit", "blocks"), ("distance 10 ticks after", "blocks"), ("bot knockback", "blocks"),
           ("first bot hit", "ticks"), ("damage per bot hit", "health"), ("mob knockback", "blocks")]


def mean(a):
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else float("nan")


def worst_gap(a, b):
    """The largest gap between the two worlds at the 10th, 50th and 90th percentile."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if not len(a) or not len(b):
        return float("nan")
    return float(max(abs(np.percentile(a, q) - np.percentile(b, q)) for q in (10, 50, 90)))


def first_split(cs, cr):
    """Per curve, the first tick where the two worlds differ past its threshold for SPLIT_RUN ticks, or None."""
    out = {}
    for name, (thr, _) in SPLIT.items():
        T = min(len(cs[name]), len(cr[name]))
        run, hit = 0, None
        for t, o in enumerate(np.abs(cs[name][:T] - cr[name][:T]) > thr):
            run = run + 1 if o else 0
            if run >= SPLIT_RUN:
                hit = t - SPLIT_RUN + 1
                break
        out[name] = hit
    return out


def compare(sim, real):
    """Every gap between one simulator run and the real trace: {pair: {...}}, pairs both sides played."""
    out = {}
    for key in sim:
        if key not in real:
            continue
        ms, cs = measure(sim[key])
        mr, cr = measure(real[key])
        T = min(len(cs["distance"]), len(cr["distance"]))
        gap = np.abs(cs["distance"][:T] - cr["distance"][:T])
        row = {"ms": ms, "mr": mr, "cs": cs, "cr": cr, "dist_gap": float(gap.mean()), "dist_worst": float(gap.max()),
               "dist_worst_t": int(gap.argmax()), "split": first_split(cs, cr)}
        row["gaps"] = {name: mean(ms[name]) - mean(mr[name]) for name, _ in SCALARS}
        out[key] = row
    return out


def fmt(x, digits=2):
    return "none" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def mob_name(mob):
    return "zombie apex" if mob == "apex" else "Gad"


def pair_section(key, sim, cmp_row):
    mob, script = key.split("/")
    lines = [f"### {script} against {mob_name(mob)}", ""]
    if cmp_row is None:
        ms, cs = measure(sim[key])
        lines += ["| measure | simulator |", "|---|---|", f"| distance every tick (blocks) | {fmt(cs['distance'].mean())} |"]
        lines += [f"| {name} ({unit}) | {fmt(mean(ms[name]))} |" for name, unit in SCALARS]
        return lines + [f"| mob attacks a round | {fmt(mean(ms['attacks']), 1)} |", ""]
    ms, mr, cs, cr = cmp_row["ms"], cmp_row["mr"], cmp_row["cs"], cmp_row["cr"]
    lines += ["| measure | simulator | real | mean gap | worst gap |", "|---|---|---|---|---|",
              f"| distance every tick (blocks) | {fmt(cs['distance'].mean())} | {fmt(cr['distance'].mean())} | "
              f"{fmt(cmp_row['dist_gap'])} | {fmt(cmp_row['dist_worst'])} at tick {cmp_row['dist_worst_t']} |"]
    for name, unit in SCALARS:
        lines.append(f"| {name} ({unit}) | {fmt(mean(ms[name]))} | {fmt(mean(mr[name]))} | "
                     f"{fmt(cmp_row['gaps'][name])} | {fmt(worst_gap(ms[name], mr[name]))} |")
    lines.append(f"| mob attacks a round | {fmt(mean(ms['attacks']), 1)} | {fmt(mean(mr['attacks']), 1)} | "
                 f"{fmt(mean(ms['attacks']) - mean(mr['attacks']), 1)} | {fmt(worst_gap(ms['attacks'], mr['attacks']), 1)} |")
    first = min(((t, n) for n, t in cmp_row["split"].items() if t is not None), default=None)
    lines += ["", f"First split: {first[1]} at tick {first[0]}." if first else "No split past the thresholds.", ""]
    return lines


def cmd_report(args):
    d = Path(args.dir)
    sims = [Path(p) if Path(p).exists() else d / p for p in (args.sim or ["sim-default.npz"])]
    real_path = Path(args.real) if args.real else d / "real.jsonl"
    real = load_real(real_path) if real_path.exists() else {}
    lines = [f"# Simulator against real Minecraft, {time.strftime('%b %d %H:%M')}", ""]
    if real:
        lines += [f"Real trace: {real_path}, {sum(len(v) for v in real.values())} rounds.", ""]
    else:
        lines += ["No real trace yet, so only the simulator's numbers show.", ""]
    ranking = []
    for path in sims:
        sim = load_sim(path)
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        flags = ", ".join(f"{k}={v}" for k, v in meta.get("env", {}).items()) or "no simulator flags"
        if meta.get("sim_kwargs"):
            flags += f", SimVecEnv {json.dumps(meta['sim_kwargs'])}"
        mode = "replaying the real actions" if meta.get("replay") else f"{meta.get('rounds', '?')} rounds a pair"
        lines += [f"## {path.name}: {flags}, {mode}", ""]
        cmp = compare(sim, real) if real else {}
        splits = []
        for key in sim:
            lines += pair_section(key, sim, cmp.get(key))
            if key in cmp:
                mob, script = key.split("/")
                for name, t in cmp[key]["split"].items():
                    if t is not None:
                        splits.append((t, script, mob, name, float(cmp[key]["cs"][name][t]), float(cmp[key]["cr"][name][t])))
        if cmp:
            lines += [f"### Where this run splits from the real game, earliest first", "",
                      "Thresholds: " + ", ".join(f"{n} {t} {u}" for n, (t, u) in SPLIT.items()) + f", held {SPLIT_RUN} ticks.", "",
                      "| rank | tick | script | mob | signal | simulator | real |", "|---|---|---|---|---|---|---|"]
            for i, (t, script, mob, name, a, b) in enumerate(sorted(splits), 1):
                lines.append(f"| {i} | {t} | {script} | {mob} | {name} | {a:.2f} | {b:.2f} |")
            lines.append("")
            ranking.append((path.name, cmp, min((s[0] for s in splits), default=None)))
    if len(ranking) > 1:
        lines[2:2] = ranking_table(ranking)
    text = "\n".join(lines) + "\n"
    out = Path(args.out) if args.out else d / "report.md"
    out.write_text(text)
    print(text)


def ranking_table(ranking):
    """Simulator runs ranked by their mean distance gap over every pair, smallest first."""
    head = ["simulator run", "distance gap", "first attack", "attack interval", "damage per mob hit",
            "distance 10 ticks after", "bot knockback", "mob knockback", "earliest split"]
    rows = []
    for name, cmp, split in ranking:
        g = lambda k: float(np.nanmean([abs(r["gaps"][k]) for r in cmp.values()]))  # noqa: E731
        rows.append((float(np.mean([r["dist_gap"] for r in cmp.values()])), name, g("first attack"), g("attack interval"),
                     g("damage per mob hit"), g("distance 10 ticks after"), g("bot knockback"), g("mob knockback"), split))
    lines = ["## Simulator runs ranked, closest to the real game first", "",
             "Mean absolute gaps over every script and mob, in blocks, ticks or health.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in sorted(rows, key=lambda r: r[0]):
        lines.append(f"| {r[1]} | {fmt(r[0])} | {fmt(r[2], 1)} | {fmt(r[3], 1)} | {fmt(r[4])} | {fmt(r[5])} | "
                     f"{fmt(r[6])} | {fmt(r[7])} | {r[8] if r[8] is not None else 'none'} |")
    return lines + [""]


def cmd_sweep(args):
    tags = []
    for spec in args.sets:
        flags = [f.lstrip("-") for f in shlex.split(spec)]
        tag = "-".join(f.lower().replace("mcsim_", "").replace("_", "-") for f in flags) or "bare"
        if args.replay:
            tag += "-replay"
        cmd = [sys.executable, __file__, "sim", "--dir", args.dir, "--tag", tag, "--rounds", str(args.rounds),
               "--seed", str(args.seed), "--sim-flags", *flags]
        if args.replay:
            cmd += ["--replay", args.replay]
        if args.env:
            cmd += ["--env", *args.env]
        if args.sim_kwargs:
            cmd += ["--sim-kwargs", args.sim_kwargs]
        print("running", " ".join(shlex.quote(c) for c in cmd), flush=True)
        subprocess.run(cmd, check=True)
        tags.append(f"sim-{tag}.npz")
    cmd_report(argparse.Namespace(dir=args.dir, sim=tags, real=args.real, out=args.out))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def sim_args(s):
        s.add_argument("--rounds", type=int, default=64, help="closed loop rounds a pair (a replay plays the real ones)")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--dir", default="traces/zombie")
        s.add_argument("--env", nargs="*", default=[], help="extra KEY=VALUE variables")
        s.add_argument("--sim-kwargs", help="extra SimVecEnv arguments as JSON")
        s.add_argument("--replay", help="a real trace whose actions the simulator plays as they are")

    s = sub.add_parser("sim")
    sim_args(s)
    s.add_argument("--sim-flags", nargs="*",
                   help=f"MCSIM_ variables set to 1, names without dashes (default {' '.join(DEFAULT_FLAGS)})")
    s.add_argument("--tag", help="names the output sim-<tag>.npz (default, or replay)")
    s.add_argument("--mobs", nargs="*")
    s.add_argument("--scripts", nargs="*")
    s.add_argument("--keep-env", action="store_true", help="keep inherited MCSIM_ variables")
    r = sub.add_parser("report")
    r.add_argument("--dir", default="traces/zombie")
    r.add_argument("--sim", nargs="*", help="simulator runs (default sim-default.npz)")
    r.add_argument("--real", help="the real trace (default <dir>/real.jsonl)")
    r.add_argument("--out", help="default <dir>/report.md")
    w = sub.add_parser("sweep")
    sim_args(w)
    w.add_argument("--sets", nargs="+", required=True,
                   help='flag sets, each one quoted string of names without dashes ("chaser-box chaser-goal"), "" for none')
    w.add_argument("--real")
    w.add_argument("--out")
    args = p.parse_args(argv)
    {"sim": cmd_sim, "report": cmd_report, "sweep": cmd_sweep}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
