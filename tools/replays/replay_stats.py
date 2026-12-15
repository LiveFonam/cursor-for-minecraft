"""Per round stats from 3D fight recordings (bridge/fight_recorder.js), to compare a live fight with the simulator.

    python3 replay_stats.py <recording.jsonl> [more.jsonl ...]

For every round: outcome, length, swings and hits for each side (a hit is a hurt event on the other side within
10 ticks of a swing), the horizontal gap at each swing, the bot's aim error at its swings, how the bot spent its
time (item in hand, shield up), and the time each side spent above the other. Then the same pooled over rounds.
"""
import json
import math
import sys
from collections import Counter, defaultdict


def look(yaw, pitch):
    return (-math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch))


def aim_error(b, p):
    dx, dy, dz = p[0] - b[0], p[1] - b[1], p[2] - b[2]
    n = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    lx, ly, lz = look(b[3], b[4])
    dot = (lx * dx + ly * dy + lz * dz) / n
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def rounds_of(path):
    cur = None
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("type") == "round":
            if cur:
                yield cur
            cur = {"n": r["n"], "frames": {}, "events": [], "end": None}
        elif cur is None:
            continue
        elif r.get("type") == "end":
            cur["end"] = r
        elif r.get("type") in ("swing", "hurt", "block"):
            cur["events"].append(r)
        elif "bot" in r and r.get("player") is not None:
            cur["frames"][r["t"]] = r
    if cur:
        yield cur


def stats(rnd):
    s = Counter()
    gaps = defaultdict(list)
    aims = []
    held = Counter()
    frames = rnd["frames"]
    ticks = sorted(frames)
    if not ticks:
        return None, None, None, None
    for t in ticks:
        b, p = frames[t]["bot"], frames[t]["player"]
        held[b[6] or "empty"] += 1
        if b[8]:
            s["bot_using_ticks"] += 1
        if p[1] - b[1] > 1.3:
            s["player_above_ticks"] += 1
        if b[1] - p[1] > 1.3:
            s["bot_above_ticks"] += 1
    s["ticks"] = len(ticks)
    swings = [e for e in rnd["events"] if e["type"] == "swing" and e["who"] in ("bot", "player")]
    hurts = [e for e in rnd["events"] if e["type"] == "hurt" and e["who"] in ("bot", "player")]
    for e in swings:
        who = e["who"]
        other = "player" if who == "bot" else "bot"
        s[f"{who}_swings"] += 1
        f = frames.get(e["t"]) or frames.get(min(ticks, key=lambda t: abs(t - e["t"])))
        b, p = f["bot"], f["player"]
        gap = math.hypot(p[0] - b[0], p[2] - b[2])
        gaps[who].append(gap)
        if who == "bot":
            aims.append(aim_error(b, p))
        if any(h["who"] == other and 0 <= h["t"] - e["t"] <= 10 for h in hurts):
            s[f"{who}_hits"] += 1
    for h in hurts:
        s[f"{h['who']}_hurt"] += 1
    return s, gaps, aims, held


def main(paths):
    pooled = Counter()
    pooled_gaps = defaultdict(list)
    pooled_aims = []
    pooled_held = Counter()
    outcomes = Counter()
    for path in paths:
        for rnd in rounds_of(path):
            s, gaps, aims, held = stats(rnd)
            if s is None:
                continue
            end = rnd["end"] or {}
            outcome = end.get("outcome", "open")
            outcomes[outcome] += 1
            pooled.update(s)
            for k, v in gaps.items():
                pooled_gaps[k].extend(v)
            pooled_aims.extend(aims)
            pooled_held.update(held)
            acc_b = s["bot_hits"] / s["bot_swings"] if s["bot_swings"] else 0
            acc_p = s["player_hits"] / s["player_swings"] if s["player_swings"] else 0
            print(f"round {rnd['n']:>2} {outcome:5s} {s['ticks'] / 20:5.1f} s  bot {s['bot_swings']:3d} swings {s['bot_hits']:3d} hits "
                  f"({acc_b:4.0%})  them {s['player_swings']:3d} swings {s['player_hits']:3d} hits ({acc_p:4.0%})  "
                  f"health end {end.get('botHealth', '-')} vs {end.get('playerHealth', '-')}")
    if not pooled:
        print("no rounds")
        return
    print()
    print("outcomes (bot side):", dict(outcomes))
    for who in ("bot", "player"):
        sw, hi = pooled[f"{who}_swings"], pooled[f"{who}_hits"]
        g = sorted(pooled_gaps[who])
        med = g[len(g) // 2] if g else float("nan")
        print(f"{who:6s} swings {sw}, hits {hi} ({hi / sw if sw else 0:.0%}), swings a second {sw / (pooled['ticks'] / 20):.2f}, "
              f"median gap at swing {med:.2f}, swings past 3.0 blocks {sum(x > 3.0 for x in g)}")
    if pooled_aims:
        a = sorted(pooled_aims)
        print(f"bot aim error at its swings: median {a[len(a) // 2]:.0f} degrees, over 30 degrees {sum(x > 30 for x in a)} of {len(a)}")
    tot = pooled["ticks"]
    print("bot holding:", ", ".join(f"{k} {v / tot:.0%}" for k, v in pooled_held.most_common(8)))
    print(f"bot item in use {pooled['bot_using_ticks'] / tot:.0%} of ticks, them above {pooled['player_above_ticks'] / tot:.0%}, "
          f"bot above {pooled['bot_above_ticks'] / tot:.0%}")


if __name__ == "__main__":
    main(sys.argv[1:])
