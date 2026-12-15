"""Score every contestant's results/<name>.json against the real server's results (real-scenarios.json plus the
crit and shield reruns in real-extra-critlag*.json). Writes results/scores.json and prints a markdown table.

  python3 tools/physics-bench/adapters/score.py
"""
import glob
import json
import math
import os

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
real = json.load(open(f"{R}/real-scenarios.json"))["scenarios"]
extra = {}
for p in sorted(glob.glob(f"{R}/real-extra-critlag*.json")):
    lag = int(p.split("critlag")[1].split(".")[0])
    extra[lag] = json.load(open(p))["scenarios"]


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def series_gap(a, b, lo=1, hi=40):
    if not a or not b or len(a) <= hi or len(b) <= hi:
        return None
    return mean([abs(a[k] - b[k]) for k in range(lo, hi + 1)])


def hits(s, name):
    sc = s.get(name)
    return sc.get("hits") if sc else None


def travel(h):
    if "travel10_pos" in h:
        return math.hypot(*h["travel10_pos"])
    return h.get("travel")


# the real reference values per measure
ref = {}
for m in ("walk", "sprint", "sprint_jump", "stop"):
    ref[m] = real[m]
ks = real["kb_still"]["hits"]
ref["kb_still"] = {"kb_h": mean([h["kb_h"] for h in ks]), "kb_y": mean([h["kb_y"] for h in ks]), "travel": mean([travel(h) for h in ks])}
first = [r[0] for r in real["kb_sprint"]["reps"]] + [r[0] for r in real["kb_sprint_held"]["reps"]]
ref["kb_sprint"] = {k: mean([h.get(k) for h in first]) for k in ("kb_h", "kb_y", "travel", "a_after", "a_before", "dist")}
second = [r[1] for r in real["kb_sprint_held"]["reps"] if len(r) > 1]
ref["kb_second"] = {k: mean([h.get(k) for h in second]) for k in ("kb_h", "kb_y", "a_after", "tick", "dist")}
for d in ("dmg_full", "dmg_half", "dmg_quarter", "dmg_armor", "dmg_prot", "dmg_axe"):
    ref[d] = real[d]["damage"]
crit_by_lag = {1: real["dmg_crit"]["damage"]}
for lag, sc in extra.items():
    if "dmg_crit" in sc:
        crit_by_lag[lag] = sc["dmg_crit"]["damage"]
ref["crit_by_lag"] = crit_by_lag
raises = [real["shield_raise"]["blocked"]] + [sc["shield_raise"]["blocked"] for sc in extra.values() if "shield_raise" in sc]
first_blocked = [b.index(1) + 1 for b in raises if 1 in b]
ref["shield_raise"] = mean(first_blocked)
ref["shield_raise_runs"] = first_blocked
ref["shield_disable"] = mean(real["shield_disable"]["disable_ticks"])
bow = real["bow_full"]
ref["bow_speed0"] = bow["speed0"]
# real arrow path: per game tick from the first sample, [dt, dx, dy]
rows = bow["first_tick_samples"][0]
ref["bow_path"] = {r[0] - rows[0][0]: (r[1] - rows[0][1], r[2] - rows[0][2]) for r in rows}


def score(res):
    s = res.get("scenarios", {})
    out = {}
    for m in ("walk", "sprint", "sprint_jump"):
        if m in s and "d" in s[m]:
            out[f"{m} position (blocks)"] = series_gap(s[m]["d"], ref[m]["d"])
            if m == "sprint_jump" and "y" in s[m]:
                out["sprint_jump height (blocks)"] = series_gap(s[m]["y"], ref[m]["y"])
    if "stop" in s and "d" in s["stop"] and len(s["stop"]["d"]) > 40:
        sd = s["stop"]["d"][40] - s["stop"]["d"][20]
        rd = ref["stop"]["d"][40] - ref["stop"]["d"][20]
        out["stopping distance (blocks)"] = abs(sd - rd)
    h = hits(s, "kb_still")
    if h:
        out["normal hit kb horizontal (blocks/tick)"] = abs(h[0]["kb_h"] - ref["kb_still"]["kb_h"]) if h[0].get("kb_h") is not None else None
        out["normal hit kb vertical (blocks/tick)"] = abs(h[0]["kb_y"] - ref["kb_still"]["kb_y"]) if h[0].get("kb_y") is not None else None
        t = travel(h[0])
        out["normal hit travel 10 ticks (blocks)"] = abs(t - ref["kb_still"]["travel"]) if t is not None else None
    h = hits(s, "kb_sprint")
    if h:
        g = lambda k: abs(h[0][k] - ref["kb_sprint"][k]) if h[0].get(k) is not None else None
        out["sprint hit kb horizontal (blocks/tick)"] = g("kb_h")
        out["sprint hit kb vertical (blocks/tick)"] = g("kb_y")
        out["sprint hit travel 10 ticks (blocks)"] = g("travel")
        out["attacker speed after sprint hit (blocks/tick)"] = g("a_after")
    h = hits(s, "kb_sprint_held")
    if h and len(h) > 1:
        out["2nd hit, sprint held: kb horizontal (blocks/tick)"] = abs(h[1]["kb_h"] - ref["kb_second"]["kb_h"]) if h[1].get("kb_h") is not None else None
    elif h is not None:
        out["2nd hit, sprint held: kb horizontal (blocks/tick)"] = None
    for d, label in (("dmg_full", "sword full charge"), ("dmg_half", "sword half charge"), ("dmg_quarter", "sword quarter charge"),
                     ("dmg_armor", "sword vs diamond armour"), ("dmg_prot", "sword vs diamond Prot IV"), ("dmg_axe", "axe full charge")):
        if d in s and s[d].get("damage") is not None:
            out[f"damage {label} (health)"] = abs(s[d]["damage"] - ref[d])
    if "dmg_crit" in s and s["dmg_crit"].get("damage") is not None:
        lag = s["dmg_crit"].get("critlag", 1)
        out["damage crit, first falling tick (health)"] = abs(s["dmg_crit"]["damage"] - ref["crit_by_lag"].get(lag, ref["crit_by_lag"][1]))
    if "dmg_crit_late" in s:
        out["damage crit, later in the fall (health)"] = abs(s["dmg_crit_late"]["damage"] - ref["crit_by_lag"][2])
    if "shield_raise" in s and 1 in s["shield_raise"].get("blocked", []):
        out["shield raise delay (ticks)"] = abs(s["shield_raise"]["blocked"].index(1) + 1 - ref["shield_raise"])
    if "shield_disable" in s and s["shield_disable"].get("disable_ticks"):
        v = s["shield_disable"]["disable_ticks"]
        dt = s["shield_disable"].get("ticks_until_counter_zero") or (v[0] if isinstance(v, list) else v)
        out["axe shield disable length (ticks)"] = abs(dt - ref["shield_disable"])
    if "bow_full" in s and s["bow_full"].get("speed0") is not None:
        out["bow launch speed (blocks/tick)"] = abs(s["bow_full"]["speed0"] - ref["bow_speed0"])
        path = s["bow_full"].get("path") or []
        gaps = []
        for k, row in enumerate(path[:31]):
            if k in ref["bow_path"]:
                rx, ry = ref["bow_path"][k]
                gaps.append(math.hypot(row[0] - rx, row[1] - ry))
        if gaps:
            out["arrow path over 30 ticks (blocks)"] = mean(gaps)
    return out


if __name__ == "__main__":
    table = {}
    for p in sorted(glob.glob(f"{R}/*.json")):
        name = os.path.basename(p)[:-5]
        if name.startswith("real") or name.startswith("scores") or name.startswith("uhc-crit"):
            continue
        res = json.load(open(p))
        table[name] = {"gaps": score(res), "speed": res.get("speed"), "unsupported": list(res.get("unsupported", {}).keys())}
    json.dump({"ref": {k: v for k, v in ref.items() if k not in ("walk", "sprint", "sprint_jump", "stop", "bow_path")},
               "table": table}, open(f"{R}/scores.json", "w"), indent=1, default=str)
    rows = []
    for c in table.values():
        for k in c["gaps"]:
            if k not in rows:
                rows.append(k)
    names = list(table)
    print("| measure | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for r in rows:
        cells = []
        for n in names:
            v = table[n]["gaps"].get(r, "n/a")
            cells.append("n/a" if v == "n/a" else ("not run" if v is None else f"{v:.3f}"))
        print(f"| {r} | " + " | ".join(cells) + " |")
    print("ref", json.dumps({k: ref[k] for k in ("kb_still", "kb_sprint", "kb_second", "crit_by_lag", "shield_raise_runs", "shield_disable", "bow_speed0")}))
