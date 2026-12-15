"""The side by side tool for player against player fights and arrows, built on simreal.py. Two scripted players
(combatsim/probes_pvp.py) fight in the simulator and on the real server (bridge/simreal_pvp.js, the same scripts in
bridge/probes_pvp.js) and the two worlds are diffed tick by tick.

  uv run simreal_pvp.py sim [--sim-flags player-fix kb-server] [--env MCSIM_X=1] [--sim-kwargs '{"ping": [0, 0]}']
                            [--tag NAME] [--rounds 64] [--scripts sprint_hit crit] [--dir traces/pvp]
      one simulator run, writes <dir>/sim-<tag>.npz and sim-<tag>.json (its flags, seconds)
  node bridge/simreal_pvp.js --arena 33 --rounds 6 --out traces/pvp/real.jsonl
      the real side
  uv run simreal_pvp.py report [--sim sim-a.npz sim-b.npz] [--real real.jsonl] [--dir traces/pvp]
      the diff of every simulator run given against the real trace, writes <dir>/report.md
  uv run simreal_pvp.py sweep --sets "" "player-fix" "kb-server player-fix" "sim-v2" [--real ...]
      one simulator run per flag set (each in its own process), then one report ranking them

Simulator flags as in simreal.py (--sim-flags names MCSIM_ variables set to 1, every inherited one cleared first). The
default is no flag at all, so the sweep compares each fix against the plain simulator. Both sides play each script for
300 ticks (15 s) from the same start spots on a flat arena with 1000 health on both players, no simulated ping (the real
side acts straight from the bot client, so the simulator does too), A deciding every 2 ticks like B.

Logged every tick in both worlds: both players' position, velocity and health, A's look, A's swings, hits, crits and
blocked hits, A's shots and arrow hits, B's shield (up, cooldown, blocks, breaks, arrow hits and blocks), A's charge and
sprint (the key and the server's flag), the velocity packets each client received (horizontal and up), and every arrow
of A's: position, velocity and whether it is in the ground, each tick it exists (the simulator's own arrays, the real
server's entity data through rcon).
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

import simreal
from simreal import fmt, mean, read_trace, set_sim_env, worst_gap

SHIELD_DISABLE = 100  # the axe's item cooldown on a shield, in server ticks (constants.SHIELD_DISABLE_TICKS)
FIELDS = ("ax", "ay", "az", "avx", "avy", "avz", "ahp", "ayaw", "apitch",
          "bx", "by", "bz", "bvx", "bvy", "bvz", "bhp",
          "aswing", "ahit", "acrit", "ablocked", "ashot", "ahitarrow",
          "bshield", "bscd", "bblock", "bbroken", "bhitme", "bblockarrow",
          "atss", "asprint", "asprs", "akb", "akby", "bkb", "bkby",
          "hx", "hy", "hz", "hooked")  # A's fishing hook (uhc_items.py), NaN when none, hooked 1 while it holds B
F = {k: i for i, k in enumerate(FIELDS)}
AFIELDS = ("x", "y", "z", "vx", "vy", "vz", "g")
AF = {k: i for i, k in enumerate(AFIELDS)}
ARROWN = 8  # arrows a round at most (the kit has 6)
HEALTH = 1000.0
KB_TICKS = 10
N_ACT = 11
DEFAULT_DIR = "traces/pvp"
# A critical axe hit does 1.5 times 9 before armor (4.52 after full diamond against 2.61), a sword crit 3.20 against 1.89
CRIT_ABOVE = {"sword": 2.5}
CRIT_DEFAULT = 3.5
SPLIT = {"distance": (0.5, "blocks"), "a speed": (1.0, "blocks a second"), "b speed": (1.0, "blocks a second"),
         "damage taken": (3.0, "health"), "hits": (1.0, "hits")}
MELEE_SCALARS = [("first hit", "ticks"), ("hit interval", "ticks"), ("hits a round", "hits"), ("damage per hit", "health"),
                 ("crit share", "share"), ("distance at hit", "blocks"), ("b knockback", "blocks"), ("b packet", "blocks a tick"),
                 ("b packet up", "blocks a tick"), ("a speed before hit", "blocks a second"),
                 ("a speed after hit", "blocks a second"), ("sprint hits", "share"), ("blocked a round", "blocks"),
                 ("shield disabled ticks", "ticks")]
RANGED_SCALARS = [("shots a round", "arrows"), ("arrow hits a round", "arrows"), ("arrows blocked a round", "arrows"),
                  ("arrows landed a round", "arrows"), ("hit rate", "share"), ("flight ticks", "ticks from the shot"),
                  ("launch speed", "blocks a tick"), ("drag", "ratio a tick"), ("gravity", "blocks a tick each tick"),
                  ("yaw spread", "degrees"), ("damage per arrow hit", "health"), ("b knockback per arrow hit", "blocks"),
                  ("b packet per arrow hit", "blocks a tick"), ("landing from b", "blocks")]
RANK_COLUMNS = ["damage per hit", "b knockback", "b packet", "crit share", "blocked a round", "hit rate", "flight ticks",
                "launch speed", "landing from b"]


def is_ranged(script):
    return script.startswith("bow") or script.startswith("xbow")


# The simulator side

def run_sim_script(script, rounds, seed, kwargs=None):
    """One script with both scripted players in the simulator. Returns the per tick log (rounds, 301, fields), the
    arrows (rounds, 301, ARROWN, 7), both sides' actions (rounds, 2, 150, 11) and how many rounds ended early."""
    from combatsim import probes_pvp as P
    from combatsim.constants import ARROW_SLOTS, EV, GROUND_ARROWS
    from combatsim.env import SimVecEnv

    args = dict(arenas=rounds, opponent="python", level=0, seed=seed, terrain="flat", max_steps=10_000, ping=(0, 0))
    args.update(kwargs or {})
    env = SimVecEnv(**args)
    w = env.world
    w.max_health[:, :] = HEALTH
    env.reset()
    items = w.uhc.items if getattr(w, "uhc", None) is not None else None
    if script in P.ROD:
        if items is None or not items.rod:
            raise SystemExit("the rod scripts need MCSIM_ROD=1 (simreal_pvp.py sim --env MCSIM_ROD=1)")
        items.rods[:, 0] = 1
    (ax, az), (bx, bz) = P.START[script]
    w.pos[:, 0, 0], w.pos[:, 0, 2] = ax, az
    w.pos[:, 1, 0], w.pos[:, 1, 2] = bx, bz
    for s, yaw in ((0, P.face_yaw(ax, az, bx, bz)), (1, P.face_yaw(bx, bz, ax, az))):
        w.yaw[:, s] = yaw
        w.yaw_srv[:, s] = yaw
    w.hist_pos[:] = w.pos[:, :, None, :]
    w.hist_yaw[:] = w.yaw[:, :, None]
    w.update_seen()
    w.observe_all()

    T = P.TICKS
    log = np.full((rounds, T + 1, len(FIELDS)), np.nan)
    arrows = np.full((rounds, T + 1, ARROWN, len(AFIELDS)), np.nan)
    acts_log = np.zeros((rounds, 2, P.STEPS, N_ACT), dtype=np.int64)
    clock = {"t": 0}
    st = {"ev": w.events.copy(), "kb": np.full((rounds, 2, 3), np.nan), "n_arrows": np.zeros(rounds, dtype=np.int64),
          "slot_arrow": np.full((rounds, ARROW_SLOTS), -1, dtype=np.int64)}
    ar = np.arange(rounds)

    def record(t):
        row = log[:, t]
        for s, pre in ((0, "a"), (1, "b")):
            for i, axis in enumerate("xyz"):
                row[:, F[pre + axis]] = w.pos[:, s, i]
                row[:, F[pre + "v" + axis]] = w.vel[:, s, i]
            row[:, F[pre + "hp"]] = w.health[:, s]
        row[:, F["ayaw"]] = w.yaw[:, 0]
        row[:, F["apitch"]] = w.pitch[:, 0]
        d = w.events - st["ev"]
        st["ev"] = w.events.copy()
        for name, side, ev in (("aswing", 0, "swings"), ("ahit", 0, "hits"), ("acrit", 0, "crits"), ("ablocked", 0, "blocked"),
                               ("ashot", 0, "shots"), ("ahitarrow", 0, "arrow_hits"), ("bblock", 1, "my_blocks"),
                               ("bbroken", 1, "my_shield_broken"), ("bhitme", 1, "arrow_hit_me"), ("bblockarrow", 1, "arrows_blocked")):
            row[:, F[name]] = d[:, side, EV[ev]]
        row[:, F["bshield"]] = w.shield_up[:, 1]
        # B's count after the clients' tick, B's own decision frame. The real logger (bridge/simreal_pvp.js) reads
        # fb.shieldCooldown on A's physics tick, on either side of B's own tick depending on the two bots' timer phase
        # that session, so a real full disable reads 99 or 100 rows positive against 99 here (sim-shield-nov5.md)
        row[:, F["bscd"]] = w.shield_cd[:, 1]
        row[:, F["atss"]] = w.tss[:, 0]
        row[:, F["asprint"]] = w.c_sprint[:, 0]
        row[:, F["asprs"]] = w.c_sprint[:, 0]  # the simulator's server flag is the client's key
        if items is not None and items.rod:
            out = items.hook_alive[:, 0]
            for i, axis in enumerate("xyz"):
                row[:, F["h" + axis]] = np.where(out, items.hook_pos[:, 0, i], np.nan)
            row[:, F["hooked"]] = np.where(out, items.hook_hooked[:, 0] >= 0, np.nan)
        kb = st["kb"]
        row[:, F["akb"]] = np.hypot(kb[:, 0, 0], kb[:, 0, 2])
        row[:, F["akby"]] = kb[:, 0, 1]
        row[:, F["bkb"]] = np.hypot(kb[:, 1, 0], kb[:, 1, 2])
        row[:, F["bkby"]] = kb[:, 1, 1]
        for k in range(ARROW_SLOTS):
            num = st["slot_arrow"][:, k]
            m = w.arr_alive[:, 0, k] & (num >= 0)
            if m.any():
                rows = ar[m]
                arrows[rows, t, num[m], :3] = w.arr_pos[rows, 0, k]
                arrows[rows, t, num[m], 3:6] = w.arr_vel[rows, 0, k]
                arrows[rows, t, num[m], AF["g"]] = 0.0

    tick = w.tick

    def logged_tick():
        # velocity packets the clients apply in this tick
        due = w.kb_timer == 0
        kb = np.full((rounds, 2, 3), np.nan)
        kb[due] = w.kb_vel[due]
        st["kb"] = kb
        # arrows fired by this step's packets exist with age 0 before the first tick: number them, log where they left
        t0 = clock["t"]
        new = w.arr_alive[:, 0] & (w.arr_age[:, 0] == 0)
        for k in range(ARROW_SLOTS):
            m = new[:, k] & (st["n_arrows"] < ARROWN)
            if m.any():
                rows = ar[m]
                num = st["n_arrows"][rows]
                st["slot_arrow"][rows, k] = num
                st["n_arrows"][rows] += 1
                arrows[rows, t0, num, :3] = w.arr_pos[rows, 0, k]
                arrows[rows, t0, num, 3:6] = w.arr_vel[rows, 0, k]
                arrows[rows, t0, num, AF["g"]] = 0.0
        before = w.arr_alive[:, 0].copy()
        gr_before = w.gr_next.copy()
        tick()
        clock["t"] += 1
        t1 = clock["t"]
        ended = before & ~w.arr_alive[:, 0]
        for k in range(ARROW_SLOTS):
            m = ended[:, k] & (st["slot_arrow"][:, k] >= 0)
            if m.any():
                rows = ar[m]
                num = st["slot_arrow"][rows, k]
                landed = w.gr_next[rows] > gr_before[rows]  # a ground arrow appeared: it stopped or bounced off a shield
                if landed.any() and t1 <= T:
                    lr = rows[landed]
                    g = w.gr_pos[lr, (w.gr_next[lr] - 1) % GROUND_ARROWS]
                    arrows[lr, t1, num[landed], :3] = g
                    arrows[lr, t1, num[landed], 3:6] = 0.0
                    arrows[lr, t1, num[landed], AF["g"]] = 1.0
                st["slot_arrow"][rows, k] = -1
        if t1 <= T:
            record(t1)

    w.tick = logged_tick
    record(0)
    for name in ("aswing", "ahit", "acrit", "ablocked", "ashot", "ahitarrow", "bblock", "bbroken", "bhitme", "bblockarrow"):
        log[:, 0, F[name]] = 0.0
    sta = [P.new_state() for _ in range(rounds)]
    stb = [P.new_state() for _ in range(rounds)]
    holder = {"opp": None}
    env.opponent_policy = lambda obs: holder["opp"]
    ended_rounds = np.zeros(rounds, dtype=bool)
    n = 0
    while clock["t"] < T:
        seen = w.seen_pos
        acts_a = np.array([P.act(script, 0, sta[i], w.pos[i, 0, 0], w.pos[i, 0, 1], w.pos[i, 0, 2], w.yaw[i, 0], w.pitch[i, 0],
                                 seen[i, 0, 0], seen[i, 0, 1], seen[i, 0, 2]) for i in range(rounds)], dtype=np.int64)
        acts_b = np.array([P.act(script, 1, stb[i], w.pos[i, 1, 0], w.pos[i, 1, 1], w.pos[i, 1, 2], w.yaw[i, 1], w.pitch[i, 1],
                                 seen[i, 1, 0], seen[i, 1, 1], seen[i, 1, 2]) for i in range(rounds)], dtype=np.int64)
        if n < P.STEPS:
            acts_log[:, 0, n] = acts_a
            acts_log[:, 1, n] = acts_b
        holder["opp"] = list(acts_b)
        for i in range(rounds):
            if sta[i].pop("extra", None) == "rod":
                m = np.zeros(rounds, dtype=bool)
                m[i] = True
                items.use_rod(w, 0, m)
        _, _, dones, _ = env.step(acts_a)
        st["ev"][:] = 0  # finish_step zeroed the world's counters, the next tick's events count from there
        ended_rounds |= np.asarray(dones, dtype=bool)
        n += 1
    keep = ~ended_rounds
    return log[keep], arrows[keep], acts_log[keep], int(ended_rounds.sum())


def cmd_sim(args):
    flags = args.sim_flags or []
    on = set_sim_env(flags, args.env, keep=args.keep_env)
    kwargs = json.loads(args.sim_kwargs) if args.sim_kwargs else {}
    from combatsim import probes_pvp as P
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or "default"
    arrays, notes = {}, {}
    start = time.time()
    for script in args.scripts or P.SCRIPTS:
        log, arrows, acts, ended = run_sim_script(script, args.rounds, args.seed, kwargs)
        arrays[script] = log
        arrays[f"arrows:{script}"] = arrows
        arrays[f"acts:{script}"] = acts
        notes[script] = ended
        print(f"{script:12s} {len(log)} rounds" + (f", {ended} ended early and dropped" if ended else ""), flush=True)
    np.savez_compressed(out / f"sim-{tag}.npz", **arrays)
    meta = {"tag": tag, "env": on, "sim_kwargs": kwargs, "rounds": args.rounds, "seed": args.seed, "ended": notes,
            "seconds": round(time.time() - start, 1), "when": time.strftime("%Y-%m-%d %H:%M")}
    (out / f"sim-{tag}.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out / f'sim-{tag}.npz'} with {', '.join(f'{k}={v}' for k, v in on.items()) or 'no simulator flags'}"
          f" in {time.time() - start:.0f} s")


# Loading

def track_arrows(samples):
    """Gives the real side's arrow samples their arrow numbers. bridge/simreal_pvp.js reads every arrow in the arena
    each tick without an identity (the server shortens a full data get), so a sample belongs to the known arrow whose
    last position, or last position moved on by its velocity, is nearest within a tolerance that grows with the ticks
    since that arrow was last seen, else it starts a new arrow. A blocked arrow bounces back from its last spot, so the
    plain position test keeps it. Samples are [t, id, x, y, z, vx, vy, vz, g] and come back with id replaced."""
    known = []  # [num, t, x, y, z, vx, vy, vz]
    out = []
    by_tick = defaultdict(list)
    for smp in samples:
        by_tick[int(smp[0])].append(smp)
    for t in sorted(by_tick):
        taken = set()
        for smp in by_tick[t]:
            x, y, z = (float(v) for v in smp[2:5])
            best, best_d = None, None
            for k in known:
                if k[0] in taken:
                    continue
                dt = max(t - k[1], 1)
                d = min(math.hypot(x - k[2], y - k[3], z - k[4]),
                        math.hypot(x - (k[2] + k[5] * dt), y - (k[3] + k[6] * dt), z - (k[4] + k[7] * dt)))
                if d <= 0.5 + 0.35 * dt and (best is None or d < best_d):
                    best, best_d = k, d
            if best is None:
                best = [len(known), t, x, y, z, 0.0, 0.0, 0.0]
                known.append(best)
            taken.add(best[0])
            best[1:] = [t, x, y, z, float(smp[5]), float(smp[6]), float(smp[7])]
            out.append([smp[0], best[0], *smp[2:]])
    return out


def load_sim(path):
    with np.load(path) as z:
        return {k: (z[k], z[f"arrows:{k}"]) for k in z.files if ":" not in k}


def carried_rounds(ticks, gaps=None):
    """B's client showed it up). The simulator starts every side by side round clean, so these rounds are no measure.
    gaps holds each round's header row value (t -2, the client ticks between the round before and this one, the fixed
    probe waits the cooldown out inside that gap), so a trace from the fixed probe drops nothing."""
    out = set()
    for (script, r), rows in ticks.items():
        prev = ticks.get((script, r - 1))
        if not prev:
            continue
        broken = [t for t, row in prev.items() if row.get("bbroken")]
        gap = (gaps or {}).get((script, r), 0)
        if broken and max(prev) + 1 + gap - max(broken) < SHIELD_DISABLE:
            out.add((script, r))
    return out


def load_real(path, drop_carried=False):
    """bridge/simreal_pvp.js rows: one per tick with the FIELDS keys plus s, r, t, aa, ba, and one per round with t -1
    and arrows [[t, id, x, y, z, vx, vy, vz, g], ...] from the server's entity data (id "?" when the bridge could not
    tell the arrows apart, track_arrows then does). Returns {script: (log, arrows)}."""
    ticks = defaultdict(dict)
    arrow_rows = defaultdict(list)
    gaps = {}
    for row in read_trace(path):
        key = (row["s"], row["r"])
        if row["t"] == -2:
            gaps[key] = int(row.get("gap", 0))  # the round's header row
        elif row["t"] < 0:
            arrow_rows[key] += row.get("arrows", [])
        else:
            ticks[key][row["t"]] = row
    by_script = defaultdict(list)
    skip = carried_rounds(ticks, gaps) if drop_carried else set()
    if skip:
        print(f"dropped {len(skip)} real rounds that start on a carried shield cooldown:",
              ", ".join(f"{s} {r}" for s, r in sorted(skip)), flush=True)
    for key in sorted(ticks):
        if key in skip:
            continue
        rows = ticks[key]
        T = max(rows) + 1
        log = np.full((T, len(FIELDS)), np.nan)
        for t, row in rows.items():
            log[t] = [np.nan if row.get(k) is None else float(row[k]) for k in FIELDS]
        arrows = np.full((T, ARROWN, len(AFIELDS)), np.nan)
        ids = {}
        samples = arrow_rows.get(key, [])
        if any(s[1] == "?" for s in samples):
            samples = track_arrows(samples)
        for t, aid, x, y, z, vx, vy, vz, g in sorted(samples, key=lambda s: s[0]):
            if aid not in ids:
                if len(ids) >= ARROWN:
                    continue
                ids[aid] = len(ids)
            if 0 <= t < T:
                arrows[t, ids[aid]] = [x, y, z, vx, vy, vz, g]
        by_script[key[0]].append((log, arrows))
    out = {}
    for s, items in by_script.items():
        T = min(len(log) for log, _ in items)
        out[s] = (np.stack([log[:T] for log, _ in items]), np.stack([arr[:T] for _, arr in items]))
    return out


# Measures

def drops(series):
    d = -np.diff(series)
    t = np.flatnonzero(d > 0.01) + 1
    return t, d[t - 1]


def fill_forward(log, keys):
    log = log.copy()
    for k in keys:
        col = log[:, F[k]]
        for t in range(1, len(col)):
            if np.isnan(col[t]):
                col[t] = col[t - 1]
    return log


def moved(log, t, x, z):
    if t + KB_TICKS > log.shape[0] - 1:
        return None
    a, b = log[t], log[t + KB_TICKS]
    return math.hypot(b[F[x]] - a[F[x]], b[F[z]] - a[F[z]])


def near_max(col, t, before=1, after=2):
    """The largest value of a column within a few ticks of t (a packet logged the tick it arrived), or NaN."""
    seg = col[max(t - before, 0):t + after + 1]
    seg = seg[~np.isnan(seg)]
    return float(seg.max()) if len(seg) else float("nan")


def arrow_events(log, arr):
    """Every arrow of one round: its first sample, flying samples, when and how it ended. kind is hit, blocked, landed
    or flying (still in the air at the end). Both worlds give the same raw samples, so one rule reads them."""
    T = log.shape[0]
    hp_drop_t, _ = drops(log[:, F["bhp"]])
    block_t = np.flatnonzero(np.nan_to_num(log[:, F["bblockarrow"]]) + np.nan_to_num(log[:, F["bblock"]]) > 0)
    out = []
    for k in range(arr.shape[1]):
        present = ~np.isnan(arr[:, k, AF["x"]])
        if not present.any():
            continue
        ts = np.flatnonzero(present)
        flying = ts[np.nan_to_num(arr[ts, k, AF["g"]]) == 0]
        ground = ts[np.nan_to_num(arr[ts, k, AF["g"]]) == 1]
        if not len(flying):
            continue
        t0 = int(flying[0])
        tf = int(flying[-1])
        kind = "flying"
        land = None
        if ((hp_drop_t >= tf) & (hp_drop_t <= tf + 3)).any():
            kind = "hit"
        elif ((block_t >= t0) & (block_t <= tf + 3)).any():
            kind = "blocked"
        elif len(ground):
            kind = "landed"
        if len(ground):
            land = arr[ground[0], k, :3]
        elif kind == "blocked" and tf + 1 < T:
            land = None
        out.append({"t0": t0, "tf": tf, "kind": kind, "land": land, "land_t": int(ground[0]) if len(ground) else tf,
                    "first": arr[t0, k], "flying": arr[flying, k]})
    return out


def measure(logs, arrows, script):
    """Per round events and per tick curves of one world for one script. logs is (rounds, ticks, fields), arrows
    (rounds, ticks, ARROWN, 7)."""
    m = defaultdict(list)
    curves = defaultdict(list)
    ranged = is_ranged(script)
    crit_above = CRIT_ABOVE.get(script, CRIT_DEFAULT)
    for log, arr in zip(logs, arrows):
        log = fill_forward(log, ("ax", "ay", "az", "bx", "by", "bz", "ahp", "bhp", "avx", "avz", "bvx", "bvz", "bscd"))
        dist = np.hypot(log[:, F["ax"]] - log[:, F["bx"]], log[:, F["az"]] - log[:, F["bz"]])
        # speeds from the position change over each tick, in blocks a second (a client's stored velocity is the
        # post friction value, 0.153 a tick for a sprint that moves 0.28), so both worlds measure them the same way
        a_speed = np.r_[0.0, np.hypot(np.diff(log[:, F["ax"]]), np.diff(log[:, F["az"]])) * 20]
        b_speed = np.r_[0.0, np.hypot(np.diff(log[:, F["bx"]]), np.diff(log[:, F["bz"]])) * 20]
        taken_t, taken = drops(log[:, F["bhp"]])
        curves["distance"].append(dist)
        curves["a speed"].append(a_speed)
        curves["b speed"].append(b_speed)
        curves["damage taken"].append(log[0, F["bhp"]] - log[:, F["bhp"]])
        hits = np.zeros(len(dist))
        for t in taken_t:
            hits[t:] += 1
        curves["hits"].append(hits)
        kb_col, kby_col = log[:, F["bkb"]], log[:, F["bkby"]]
        if not ranged:
            m["first hit"].append(taken_t[0] if len(taken_t) else np.nan)
            m["hit interval"] += list(np.diff(taken_t))
            m["hits a round"].append(len(taken_t))
            m["damage per hit"] += list(taken)
            m["crit share"] += [float(v > crit_above) for v in taken]
            m["distance at hit"] += [dist[t] for t in taken_t]
            m["b knockback"] += [v for v in (moved(log, t, "bx", "bz") for t in taken_t) if v is not None]
            m["b packet"] += [near_max(kb_col, t) for t in taken_t]
            m["b packet up"] += [near_max(kby_col, t) for t in taken_t]
            # the attacker's move in the tick before the hit and in the hit tick itself (ledger row 15: the server
            # scales its copy of the attacker by 0.6 after a sprint hit, the question is whether the client moves less)
            m["a speed before hit"] += [a_speed[t - 1] for t in taken_t if t >= 1]
            m["a speed after hit"] += [a_speed[t] for t in taken_t]
            # a sprint hit sends 0.7 sideways (0.4 then 0.5 on the halved copy), a plain one 0.4
            m["sprint hits"] += [float(near_max(kb_col, t) > 0.55) for t in taken_t]
            m["blocked a round"].append(float(np.nan_to_num(log[:, F["bblock"]]).sum()))
            m["shield disabled ticks"].append(float((np.nan_to_num(log[:, F["bscd"]]) > 0).sum()))
        else:
            # counts from the clients' own events, which both worlds log every tick (the real arrow samples can miss
            # ticks), the flight physics from the arrows' server samples
            shots_t = np.flatnonzero(np.nan_to_num(log[:, F["ashot"]]) > 0)
            m["shots a round"].append(len(shots_t))
            m["arrow hits a round"].append(len(taken_t))
            m["arrows blocked a round"].append(float(np.nan_to_num(log[:, F["bblockarrow"]]).sum()))
            m["arrows landed a round"].append(max(len(shots_t) - len(taken_t) - float(np.nan_to_num(log[:, F["bblockarrow"]]).sum()), 0.0))
            if len(shots_t):
                m["hit rate"].append(len(taken_t) / len(shots_t))
            # ticks from the shot that caused each hit (the last shot before it) to the health drop
            for t in taken_t:
                before = shots_t[shots_t < t]
                if len(before):
                    m["flight ticks"].append(float(t - before[-1]))
            m["damage per arrow hit"] += list(taken)
            m["b knockback per arrow hit"] += [v for v in (moved(log, t, "bx", "bz") for t in taken_t) if v is not None]
            m["b packet per arrow hit"] += [near_max(kb_col, t) for t in taken_t]
            for e in arrow_events(log, arr):
                fl = e["flying"]
                v0 = e["first"][3:6]
                if np.linalg.norm(v0) < 2.0:
                    continue  # first seen after a shield bounced it (the real reads can miss its flight), no launch to measure
                m["launch speed"].append(float(np.linalg.norm(v0)))
                if len(fl) >= 2:
                    vh0 = np.hypot(fl[:-1, 3], fl[:-1, 5])
                    vh1 = np.hypot(fl[1:, 3], fl[1:, 5])
                    ok = vh0 > 0.05
                    if ok.any():
                        m["drag"].append(float(np.median(vh1[ok] / vh0[ok])))
                        m["gravity"].append(float(np.median(0.99 * fl[:-1, 4][ok] - fl[1:, 4][ok])))
                # the arrow's heading against A's look when it left (the bow carries A's own movement, taken off). The
                # look is read one tick after the spawn sample: the simulator's spawn sample sits on the record before
                # the step's turn, and A turns every 2 ticks in both worlds
                t0 = e["t0"]
                vx, vz = float(v0[0]), float(v0[2])
                if script.startswith("bow"):
                    vx -= float(np.nan_to_num(log[t0, F["avx"]]))
                    vz -= float(np.nan_to_num(log[t0, F["avz"]]))
                yaw = log[min(t0 + 1, len(log) - 1), F["ayaw"]]
                if not np.isnan(yaw) and math.hypot(vx, vz) > 0.1:
                    heading = math.atan2(-vx, -vz)
                    m["yaw spread"].append(abs(math.degrees(math.atan2(math.sin(heading - yaw), math.cos(heading - yaw)))))
                if e["land"] is not None and e["kind"] in ("landed", "blocked"):
                    lt = min(e["land_t"], len(dist) - 1)
                    m["landing from b"].append(math.hypot(e["land"][0] - log[lt, F["bx"]], e["land"][2] - log[lt, F["bz"]]))
    return {k: np.asarray(v, dtype=float) for k, v in m.items()}, {k: np.mean(v, axis=0) for k, v in curves.items()}


def compare(sim, real):
    out = {}
    for script in sim:
        if script not in real:
            continue
        ms, cs = measure(*sim[script], script)
        mr, cr = measure(*real[script], script)
        T = min(len(cs["distance"]), len(cr["distance"]))
        gap = np.abs(cs["distance"][:T] - cr["distance"][:T])
        scal = RANGED_SCALARS if is_ranged(script) else MELEE_SCALARS
        row = {"ms": ms, "mr": mr, "cs": cs, "cr": cr, "dist_gap": float(gap.mean()), "dist_worst": float(gap.max()),
               "dist_worst_t": int(gap.argmax()), "split": split(cs, cr)}
        row["gaps"] = {name: mean(ms.get(name, np.array([]))) - mean(mr.get(name, np.array([]))) for name, _ in scal}
        out[script] = row
    return out


def split(cs, cr):
    out = {}
    for name, (thr, _) in SPLIT.items():
        T = min(len(cs[name]), len(cr[name]))
        run, hit = 0, None
        for t, o in enumerate(np.abs(cs[name][:T] - cr[name][:T]) > thr):
            run = run + 1 if o else 0
            if run >= simreal.SPLIT_RUN:
                hit = t - simreal.SPLIT_RUN + 1
                break
        out[name] = hit
    return out


def section(script, sim, cmp_row):
    scal = RANGED_SCALARS if is_ranged(script) else MELEE_SCALARS
    lines = [f"### {script}", ""]
    if cmp_row is None:
        ms, cs = measure(*sim[script], script)
        lines += ["| measure | simulator |", "|---|---|", f"| distance every tick (blocks) | {fmt(cs['distance'].mean())} |"]
        lines += [f"| {name} ({unit}) | {fmt(mean(ms.get(name, np.array([]))))} |" for name, unit in scal]
        return lines + [""]
    ms, mr, cs, cr = cmp_row["ms"], cmp_row["mr"], cmp_row["cs"], cmp_row["cr"]
    lines += ["| measure | simulator | real | mean gap | worst gap |", "|---|---|---|---|---|",
              f"| distance every tick (blocks) | {fmt(cs['distance'].mean())} | {fmt(cr['distance'].mean())} | "
              f"{fmt(cmp_row['dist_gap'])} | {fmt(cmp_row['dist_worst'])} at tick {cmp_row['dist_worst_t']} |"]
    for name, unit in scal:
        a, b = ms.get(name, np.array([])), mr.get(name, np.array([]))
        lines.append(f"| {name} ({unit}) | {fmt(mean(a))} | {fmt(mean(b))} | {fmt(cmp_row['gaps'][name])} | {fmt(worst_gap(a, b))} |")
    first = min(((t, n) for n, t in cmp_row["split"].items() if t is not None), default=None)
    lines += ["", f"First split: {first[1]} at tick {first[0]}." if first else "No split past the thresholds.", ""]
    return lines


def ranking_table(ranking):
    head = ["simulator run", "distance gap"] + RANK_COLUMNS + ["earliest split"]
    rows = []
    for name, cmp, sp in ranking:
        def g(k):
            vals = [abs(r["gaps"][k]) for r in cmp.values() if k in r["gaps"] and not math.isnan(r["gaps"][k])]
            return float(np.mean(vals)) if vals else float("nan")
        rows.append((float(np.mean([r["dist_gap"] for r in cmp.values()])), name, [g(k) for k in RANK_COLUMNS], sp))
    lines = ["## Simulator runs ranked, closest to the real game first", "",
             "Mean absolute gaps over the scripts that have each measure (blocks, health, ticks or shares).", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for dist, name, gaps, sp in sorted(rows, key=lambda r: r[0]):
        lines.append(f"| {name} | {fmt(dist)} | " + " | ".join(fmt(x) for x in gaps) + f" | {sp if sp is not None else 'none'} |")
    return lines + [""]


def cmd_report(args):
    d = Path(args.dir)
    sims = [Path(p) if Path(p).exists() else d / p for p in (args.sim or ["sim-default.npz"])]
    real_path = Path(args.real) if args.real else d / "real.jsonl"
    real = load_real(real_path, getattr(args, "drop_carried", False)) if real_path.exists() else {}
    lines = [f"# Simulator against real Minecraft, player fights and arrows, {time.strftime('%b %d %H:%M')}", ""]
    if real:
        lines += [f"Real trace: {real_path}, {sum(len(v[0]) for v in real.values())} rounds.", ""]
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
        lines += [f"## {path.name}: {flags}, {meta.get('rounds', '?')} rounds a script", ""]
        cmp = compare(sim, real) if real else {}
        splits = []
        for script in sim:
            lines += section(script, sim, cmp.get(script))
            if script in cmp:
                for name, t in cmp[script]["split"].items():
                    if t is not None:
                        splits.append((t, script, name, float(cmp[script]["cs"][name][t]), float(cmp[script]["cr"][name][t])))
        if cmp:
            lines += ["### Where this run splits from the real game, earliest first", "",
                      "Thresholds: " + ", ".join(f"{n} {t} {u}" for n, (t, u) in SPLIT.items()) + f", held {simreal.SPLIT_RUN} ticks.", "",
                      "| rank | tick | script | signal | simulator | real |", "|---|---|---|---|---|---|"]
            for i, (t, script, name, a, b) in enumerate(sorted(splits), 1):
                lines.append(f"| {i} | {t} | {script} | {name} | {a:.2f} | {b:.2f} |")
            lines.append("")
            ranking.append((path.name, cmp, min((s[0] for s in splits), default=None)))
    if len(ranking) > 1:
        lines[2:2] = ranking_table(ranking)
    text = "\n".join(lines) + "\n"
    out = Path(args.out) if args.out else d / "report.md"
    out.write_text(text)
    print(text)


def cmd_sweep(args):
    tags = []
    for spec in args.sets:
        flags = [f.lstrip("-") for f in shlex.split(spec)]
        tag = "-".join(f.lower().replace("mcsim_", "").replace("_", "-") for f in flags) or "bare"
        cmd = [sys.executable, __file__, "sim", "--dir", args.dir, "--tag", tag, "--rounds", str(args.rounds),
               "--seed", str(args.seed), "--sim-flags", *flags]
        if args.env:
            cmd += ["--env", *args.env]
        if args.sim_kwargs:
            cmd += ["--sim-kwargs", args.sim_kwargs]
        if args.scripts:
            cmd += ["--scripts", *args.scripts]
        print("running", " ".join(shlex.quote(c) for c in cmd), flush=True)
        subprocess.run(cmd, check=True)
        tags.append(f"sim-{tag}.npz")
    cmd_report(argparse.Namespace(dir=args.dir, sim=tags, real=args.real, out=args.out, drop_carried=args.drop_carried))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def sim_args(s):
        s.add_argument("--rounds", type=int, default=64)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--dir", default=DEFAULT_DIR)
        s.add_argument("--env", nargs="*", default=[], help="extra KEY=VALUE variables")
        s.add_argument("--sim-kwargs", help="extra SimVecEnv arguments as JSON")
        s.add_argument("--scripts", nargs="*")

    s = sub.add_parser("sim")
    sim_args(s)
    s.add_argument("--sim-flags", nargs="*", help="MCSIM_ variables set to 1, names without dashes (default none)")
    s.add_argument("--tag", help="names the output sim-<tag>.npz (default)")
    s.add_argument("--keep-env", action="store_true", help="keep inherited MCSIM_ variables")
    r = sub.add_parser("report")
    r.add_argument("--dir", default=DEFAULT_DIR)
    r.add_argument("--sim", nargs="*", help="simulator runs (default sim-default.npz)")
    r.add_argument("--real", help="the real trace (default <dir>/real.jsonl)")
    r.add_argument("--out", help="default <dir>/report.md")
    carry_help = "leave out real rounds that start on a shield cooldown carried from the round before"
    r.add_argument("--drop-carried", action="store_true", help=carry_help)
    w = sub.add_parser("sweep")
    sim_args(w)
    w.add_argument("--sets", nargs="+", required=True, help='flag sets, each one quoted string ("kb-server player-fix"), "" for none')
    w.add_argument("--real")
    w.add_argument("--out")
    w.add_argument("--drop-carried", action="store_true", help=carry_help)
    args = p.parse_args(argv)
    {"sim": cmd_sim, "report": cmd_report, "sweep": cmd_sweep}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
