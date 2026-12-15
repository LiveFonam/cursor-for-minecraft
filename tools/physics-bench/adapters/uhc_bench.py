"""Standard scenarios (adapters/SCENARIOS.txt) in the UHC simulator (fighter/src/fighter/sim.py).

Run from the repository root with a Python that has the fighter package's dependencies:
  PYTHONPATH=fighter/src python tools/physics-bench/adapters/uhc_bench.py [--model vanilla|mineflayer]

The simulator is driven through its own Sim class with 20 decisions a second (one game tick per step), players placed
by writing sim.pos and sim.yaw after a reset and then settled with 10 idle ticks. The velocity a hit sets is read by
wrapping movement.take_knockback (the one place a melee hit writes it). Nothing in the repo is changed.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from fighter import actions as A
from fighter import constants as C
from fighter import movement as M
from fighter import sim as S
from fighter.items import Kit, full_set

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="vanilla")
ap.add_argument("--out", default=None)
ap.add_argument("--critlag", type=int, default=1)
ap.add_argument("--only", default="")
args = ap.parse_args()
MODEL = args.model
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUT = args.out or os.path.join(RESULTS, f"uhc-sim{'' if MODEL == 'vanilla' else '-' + MODEL}.json")

CAPTURE = []
_orig_kb = M.take_knockback


def _kb_spy(sim, fresh, victim, direction, strength, sprint=None, level=None, punch=None):
    _orig_kb(sim, fresh, victim, direction, strength, sprint, level, punch)
    idx = np.flatnonzero(fresh)
    body = sim.body
    for i in idx:
        if body.cfg.delay > 0:
            v = body.pending[i, victim].copy()
        else:
            v = sim.vel[i, victim].copy()
        CAPTURE.append((int(i), int(victim), v, None if sprint is None else bool(sprint[i])))


M.take_knockback = _kb_spy
r4 = lambda x: None if x is None else round(float(x), 4)


def idle_actions(n=1):
    a = np.zeros((n, 2, 11), dtype=np.int64)
    a[..., A.YAW] = A.NEUTRAL_YAW
    a[..., A.PITCH] = A.NEUTRAL_PITCH
    return a


def make(kit=None, n=1):
    kit = kit or Kit(armor=full_set("none"))
    cfg = S.SimConfig(kits=(kit,), arena_half=40.0, spawn_min=4.0, spawn_max=6.0, decisions_per_second=20,
                      face_noise_deg=0.0, client_model=MODEL)
    return S.Sim(n, cfg, seed=0)


def place(sim, ax, bx, weapon=2, settle=10):
    """A at (ax, 0) facing +X, B at (bx, 0) facing -X (bx > ax), then idle ticks with A choosing the weapon."""
    sim.pos[:, 0] = [ax, 0.0, 0.0]
    sim.pos[:, 1] = [bx, 0.0, 0.0]
    sim.vel[:] = 0.0
    sim.yaw[:, 0] = -90.0
    sim.yaw[:, 1] = 90.0
    sim.pitch[:] = 0.0
    a = idle_actions(sim.n)
    a[:, 0, A.WEAPON] = weapon
    sim.step(a)
    for _ in range(settle - 1):
        sim.step(idle_actions(sim.n))
    sim.attack_ticks[:] = 1000.0


def hdist(sim):
    return float(np.hypot(*(sim.pos[0, 0, [0, 2]] - sim.pos[0, 1, [0, 2]])))


def movement(name):
    sim = make()
    place(sim, -14.0, 16.0)
    sim.pos[:, 1] = [-14.0, 0.0, 30.0]
    for _ in range(5):
        sim.step(idle_actions())
    p0 = sim.pos[0, 0].copy()
    d, y = [0.0], [0.0]
    for k in range(40):
        a = idle_actions()
        held = name != "stop" or k < 20
        a[0, 0, A.FORWARD] = 1 if held else 0
        a[0, 0, A.SPRINT] = 1 if (held and name != "walk") else 0
        a[0, 0, A.JUMP] = 1 if name == "sprint_jump" else 0
        sim.step(a)
        p = sim.pos[0, 0]
        d.append(r4(np.hypot(p[0] - p0[0], p[2] - p0[2])))
        y.append(r4(p[1] - p0[1]))
    return {"d": d, "y": y}


def run_hits(sim, start_gap, run, held, ticks, weapon_charge=13):
    """A runs (forward + sprint when run) at B and attacks within 2.8 when charged. Returns the hits."""
    hits, pend = [], []
    last = -100
    prev = sim.pos[0, 0].copy()
    speed_prev = 0.0
    for t in range(ticks):
        d = hdist(sim)
        a = idle_actions()
        want = run and (held or not hits)
        a[0, 0, A.FORWARD] = 1 if want else 0
        a[0, 0, A.SPRINT] = 1 if want else 0
        attack = (d <= 2.8 and t - last >= weapon_charge and (held or not hits)) if run else (t == 0)
        rec = None
        if attack:
            a[0, 0, A.ATTACK] = A.ATTACK_CLICK
            CAPTURE.clear()
            rec = {"tick": t, "dist": r4(d), "a_before": r4(speed_prev)}
            hp0 = float(sim.hp[0, 1])
            b0 = sim.pos[0, 1].copy()
            last = t
        sim.step(a)
        p = sim.pos[0, 0].copy()
        speed = float(np.hypot(p[0] - prev[0], p[2] - prev[2]))
        prev = p
        if rec is not None:
            kb = [c for c in CAPTURE if c[1] == 1]
            rec["kb_h"] = r4(np.hypot(kb[0][2][0], kb[0][2][2])) if kb else None
            rec["kb_y"] = r4(kb[0][2][1]) if kb else None
            rec["sprint_kb_bonus_applied"] = kb[0][3] if kb else None
            rec["a_after"] = r4(speed)
            rec["a_sprint_after"] = int(sim.sprinting[0, 0])
            rec["a_key_after"] = int(sim.sprint_held[0, 0])
            rec["damage"] = r4(hp0 - float(sim.hp[0, 1]))
            hits.append(rec)
            pend.append([rec, b0, 0])
        for item in pend:
            item[2] += 1
            if item[2] == 10:
                b = sim.pos[0, 1]
                item[0]["travel"] = r4(np.hypot(b[0] - item[1][0], b[2] - item[1][2]))
        speed_prev = speed
    for item in pend:
        if "travel" not in item[0]:
            item[0]["travel"] = None
    return hits


def kb_still():
    sim = make()
    place(sim, -1.25, 1.25)
    return {"hits": run_hits(sim, 2.5, run=False, held=False, ticks=12)}


def kb_sprint(held):
    sim = make()
    place(sim, -6.0, 0.0)
    return {"hits": run_hits(sim, 6.0, run=True, held=held, ticks=100 if held else 40)}


def damage(kind):
    if kind == "dmg_armor":
        kit = Kit(armor=full_set("diamond"))
    elif kind == "dmg_prot":
        kit = Kit(armor=full_set("diamond"), protection=(4, 4, 4, 4))
    else:
        kit = Kit(armor=full_set("none"))
    sim = make(kit)
    place(sim, -1.25, 1.25, weapon=1 if kind == "dmg_axe" else 2)
    hp0 = float(sim.hp[0, 1])
    if kind in ("dmg_half", "dmg_quarter"):
        sim.attack_ticks[0, 0] = 6.0 if kind == "dmg_half" else 3.0
        a = idle_actions()
        a[0, 0, A.ATTACK] = A.ATTACK_CLICK
        sim.step(a)
    elif kind == "dmg_crit":
        a = idle_actions()
        a[0, 0, A.JUMP] = 1
        sim.step(a)
        for _ in range(20):
            a = idle_actions()
            falling = not sim.on_ground[0, 0] and sim.vel[0, 0, 1] < 0 and sim.pos[0, 0, 1] > 0.3
            falls = locals().get("falls", 0) + (1 if falling else 0)
            if falling and falls >= args.critlag:
                # the simulator needs the look ray on B (the real server does not check aim): look at B's chest
                eye = sim.pos[0, 0, 1] + C.EYE_HEIGHT
                sim.pitch[0, 0] = np.degrees(np.arctan2(eye - (sim.pos[0, 1, 1] + 0.9), hdist(sim)))
                a[0, 0, A.ATTACK] = A.ATTACK_CLICK
                sim.step(a)
                break
            sim.step(a)
    else:
        a = idle_actions()
        a[0, 0, A.ATTACK] = A.ATTACK_CLICK
        sim.step(a)
    for _ in range(3):
        sim.step(idle_actions())
    return {"damage": r4(hp0 - float(sim.hp[0, 1]))}


def shield_raise():
    blocked = []
    for k in range(1, 11):
        sim = make()
        place(sim, -1.25, 1.25)
        hp0 = float(sim.hp[0, 1])
        for t in range(k + 1):
            a = idle_actions()
            a[0, 1, A.USE] = 1
            if t == k:
                a[0, 0, A.ATTACK] = A.ATTACK_CLICK
            sim.step(a)
        blocked.append(int(hp0 - float(sim.hp[0, 1]) < 0.01))
    return {"blocked": blocked}


def shield_disable():
    sim = make()
    place(sim, -1.25, 1.25, weapon=1)
    for t in range(20):
        a = idle_actions()
        a[0, 1, A.USE] = 1
        sim.step(a)
    a = idle_actions()
    a[0, 1, A.USE] = 1
    a[0, 0, A.ATTACK] = A.ATTACK_CLICK
    sim.step(a)
    first = int(sim.shield_disabled[0, 1])
    n = 0
    while sim.shield_disabled[0, 1] > 0 and n < 300:
        a = idle_actions()
        a[0, 1, A.USE] = 1
        sim.step(a)
        n += 1
    return {"disable_ticks": [first], "ticks_until_counter_zero": n + 1}


def bow_full():
    sim = make(Kit(armor=full_set("none"), arrows=8))
    place(sim, -14.0, 16.0, weapon=4)
    sim.pos[:, 1] = [-14.0, 0.0, 30.0]
    for _ in range(5):
        sim.step(idle_actions())
    for t in range(25):
        a = idle_actions()
        a[0, 0, A.USE] = 1
        sim.step(a)
    sim.step(idle_actions())
    path, speed0, start = [], None, None
    for t in range(31):
        on = np.flatnonzero(sim.arrow_on[0])
        if len(on):
            p = sim.arrow_pos[0, on[0]]
            v = sim.arrow_vel[0, on[0]]
            if start is None:
                start = p.copy()
                speed0 = float(np.linalg.norm(v))
            path.append([r4(p[0] - start[0]), r4(p[1] - start[1]), r4(v[0]), r4(v[1])])
        sim.step(idle_actions())
    return {"speed0": r4(speed0), "path": path, "note": "path rows: dx, dy from the first sample, vx, vy"}


def speed_test():
    out = {}
    for n in (1, 4096):
        sim = make(n=n)
        rng = np.random.default_rng(0)
        acts = idle_actions(n)
        steps = 200 if n == 1 else 60
        t0 = time.perf_counter()
        for _ in range(steps):
            acts[..., A.FORWARD] = rng.integers(0, 3, size=(n, 2))
            acts[..., A.SPRINT] = rng.integers(0, 2, size=(n, 2))
            acts[..., A.ATTACK] = rng.integers(0, 2, size=(n, 2))
            sim.step(acts)
        out[n] = steps * n / (time.perf_counter() - t0)
    return out


res = {"contestant": "uhc-sim", "version": f"cursor-for-minecraft fighter sim.py, client_model={MODEL}", "scenarios": {},
       "unsupported": {}, "notes": []}
plan = [("walk", lambda: movement("walk")), ("sprint", lambda: movement("sprint")),
        ("sprint_jump", lambda: movement("sprint_jump")), ("stop", lambda: movement("stop")),
        ("kb_still", kb_still), ("kb_sprint", lambda: kb_sprint(False)), ("kb_sprint_held", lambda: kb_sprint(True))]
plan += [(k, (lambda k=k: damage(k))) for k in ("dmg_full", "dmg_half", "dmg_quarter", "dmg_crit", "dmg_armor", "dmg_prot", "dmg_axe")]
plan += [("shield_raise", shield_raise), ("shield_disable", shield_disable), ("bow_full", bow_full)]
ONLY = [x for x in args.only.split(',') if x]
for name, fn in plan:
    if ONLY and name not in ONLY:
        continue
    try:
        res["scenarios"][name] = fn()
    except Exception as e:  # noqa: BLE001
        import traceback
        res["unsupported"][name] = "error: " + traceback.format_exc()[-600:]
    print(name, json.dumps(res["scenarios"].get(name, res["unsupported"].get(name)))[:300], flush=True)
sp = speed_test() if not ONLY else {4096: 0, 1: 0}
res["speed"] = {"arena_ticks_per_s": round(sp[4096]), "batch": 4096, "batch1_arena_ticks_per_s": round(sp[1]),
                "hardware": "1 CPU process (numpy), WSL, while 7 training jobs share the CPU"}
res["notes"] = [
    "one game tick per step (decisions_per_second=20), players placed by writing sim.pos and sim.yaw then 10 idle ticks",
    "kb_h and kb_y are the velocity movement.take_knockback writes for the victim (or queues, for the mineflayer client model)",
    "dmg_half and dmg_quarter set A's attack_ticks to 6 and 3 before the hit",
    "speed: random forward, sprint and attack inputs, arena profile, no world",
]
open(OUT, "w").write(json.dumps(res, indent=1))
print("wrote", OUT, res["speed"])
