"""Checks for the simulator against real tool (simreal.py, combatsim/probes.py, bridge/probes.js).

    uv run python -m combatsim.probetest

1. Every script returns a legal 11 number action for any state.
2. bridge/probes.js chooses the same action as probes.py for the same states, step after step (skipped without node).
3. The simulator side: each script plays 300 ticks against zombie apex with no round ending early, and does what it says
   (the still bot moves only once hit, the backwards bot gets away, the circling bot stays near 3 blocks, the shield
   and sprint scripts land hits).
4. Flags: --sim-flags names map to MCSIM_ variables, inherited ones are cleared, the run's json records them.
5. A trace diffed against itself has no gap and no split, and replaying a trace's actions plays the same rounds.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import simreal  # noqa: E402

from . import probes  # noqa: E402
from .constants import ACTION_DIMS  # noqa: E402


def random_states(rng, n):
    return [[float(rng.uniform(-14, 14)), float(rng.uniform(-14, 14)), float(rng.uniform(-math.pi, math.pi)),
             float(rng.uniform(-14, 14)), float(rng.uniform(-14, 14))] for _ in range(n)]


def check_actions():
    rng = np.random.default_rng(0)
    for script in probes.SCRIPTS:
        st = probes.new_state()
        for s in random_states(rng, 300):
            a = probes.act(script, st, *s)
            assert len(a) == len(ACTION_DIMS), a
            assert all(0 <= v < d for v, d in zip(a, ACTION_DIMS)), (script, a)
    print("1 ok: legal actions for every script")


def check_js():
    if not shutil.which("node"):
        print("2 skipped: no node")
        return
    rng = np.random.default_rng(1)
    jobs = []
    for script in probes.SCRIPTS:
        # mostly near the mob so the reach, charge and back off branches all run
        states = random_states(rng, 100)
        for s in states[::2]:
            s[3], s[4] = s[0] + float(rng.uniform(-3.5, 3.5)), s[1] + float(rng.uniform(-3.5, 3.5))
        jobs.append({"script": script, "states": states})
    out = subprocess.run(["node", str(ROOT / "bridge" / "probes.js"), "--check"], input=json.dumps(jobs),
                         capture_output=True, text=True, check=True).stdout
    js = json.loads(out)
    for job, got in zip(jobs, js):
        st = probes.new_state()
        want = [probes.act(job["script"], st, *s) for s in job["states"]]
        assert want == got, (job["script"], next(i for i, (a, b) in enumerate(zip(want, got)) if a != b))
    print("2 ok: bridge/probes.js matches probes.py on 500 states")


def sim_logs(rounds=6):
    simreal.set_sim_env(simreal.DEFAULT_FLAGS, [])
    return {s: simreal.run_sim_pair("apex", s, rounds, 0) for s in probes.SCRIPTS}


def check_sim(runs):
    F = simreal.F
    for script, (log, acts, ended) in runs.items():
        assert ended == 0, (script, ended)
        assert log.shape == (6, probes.TICKS + 1, len(simreal.FIELDS)), log.shape
        assert acts.shape == (6, probes.STEPS, simreal.N_ACT), acts.shape
        assert not np.isnan(log).any(), script
    ms, cs = simreal.measure(runs["still"][0])
    first = int(np.nanmin(ms["first attack"]))
    still = runs["still"][0]
    drift = np.hypot(still[:, first - 1, F["bx"]] - still[:, 0, F["bx"]], still[:, first - 1, F["bz"]] - still[:, 0, F["bz"]])
    assert drift.max() < 0.05, drift
    assert ms["attacks"].mean() > 5, ms["attacks"]
    back = runs["backwards"][0]
    assert (back[:, 100, F["bx"]] - back[:, 0, F["bx"]]).min() > 5, back[:, 100, F["bx"]]
    _, cc = simreal.measure(runs["circle"][0])
    assert 1.5 < cc["distance"][100:].mean() < 5, cc["distance"][100:].mean()
    for script in ("shield", "sprint_hit"):
        m, _ = simreal.measure(runs[script][0])
        assert len(m["damage per bot hit"]) > 0, script
    print(f"3 ok: 5 scripts against apex, still bot first hit at tick {first}, "
          f"{ms['attacks'].mean():.1f} attacks a round, circle at {cc['distance'][100:].mean():.2f} blocks")


def check_flags(tmp):
    os.environ["MCSIM_SRV_VELOCITY"] = "1"
    on = simreal.set_sim_env(["chaser-box", "CHASER_GOAL", "--chaser-close", "MCSIM_X_Y"], ["MCSIM_Z=2"])
    assert on == {"MCSIM_CHASER_BOX": "1", "MCSIM_CHASER_GOAL": "1", "MCSIM_CHASER_CLOSE": "1", "MCSIM_X_Y": "1",
                  "MCSIM_Z": "2"}, on
    assert "MCSIM_SRV_VELOCITY" not in os.environ
    simreal.main(["sim", "--dir", tmp, "--tag", "goal", "--rounds", "2", "--mobs", "apex", "--scripts", "still",
                  "--sim-flags", "chaser-goal", "--sim-kwargs", '{"ping": [0, 0]}'])
    meta = json.loads((Path(tmp) / "sim-goal.json").read_text())
    assert meta["env"] == {"MCSIM_CHASER_GOAL": "1"} and meta["sim_kwargs"] == {"ping": [0, 0]}, meta
    print("4 ok: flag names, cleared inherited variables, recorded flags and SimVecEnv arguments")


def fake_trace(runs, path):
    """Writes simulator rounds as a real trace (bridge/simreal.js rows), actions on even ticks."""
    with open(path, "w") as f:
        for script, (log, acts, _) in runs.items():
            for r in range(len(log)):
                for t in range(log.shape[1]):
                    row = {"s": script, "m": "apex", "r": r, "t": t}
                    row.update({k: float(log[r, t, i]) for i, k in enumerate(simreal.FIELDS)})
                    row["a"] = acts[r, t // 2].tolist() if t % 2 == 0 and t // 2 < acts.shape[1] else None
                    f.write(json.dumps(row) + "\n")


def check_self_and_replay(runs, tmp):
    arrays = {f"apex/{s}": v[0] for s, v in runs.items()}
    np.savez_compressed(Path(tmp) / "sim-self.npz", **arrays)
    fake_trace(runs, Path(tmp) / "real.jsonl")
    real = simreal.load_real(Path(tmp) / "real.jsonl")
    cmp = simreal.compare(arrays, real)
    assert len(cmp) == 5
    for key, row in cmp.items():
        assert row["dist_gap"] < 1e-9 and all(t is None for t in row["split"].values()), (key, row["dist_gap"])
        assert all(abs(g) < 1e-9 or math.isnan(g) for g in row["gaps"].values()), (key, row["gaps"])
    trace = simreal.read_trace(Path(tmp) / "real.jsonl")
    acts = simreal.real_actions(trace, "apex", "sprint_hit", probes.STEPS)
    assert np.array_equal(acts, runs["sprint_hit"][1]), "replayed actions differ from the recorded ones"
    simreal.main(["sim", "--dir", tmp, "--replay", str(Path(tmp) / "real.jsonl"), "--mobs", "apex",
                  "--scripts", "still", "sprint_hit"])
    with np.load(Path(tmp) / "sim-replay.npz") as z:
        assert z["apex/sprint_hit"].shape[0] == 6 and np.array_equal(z["acts:apex/sprint_hit"], acts)
        # same seed and arenas: replaying the closed loop run's own actions gives back the same rounds tick for tick
        assert np.allclose(z["apex/sprint_hit"], runs["sprint_hit"][0]), "replay does not reproduce the rounds"
    simreal.main(["report", "--dir", tmp, "--sim", "sim-self.npz", "sim-replay.npz"])
    text = (Path(tmp) / "report.md").read_text()
    assert "ranked, closest to the real game first" in text and "No split past the thresholds." in text
    print("5 ok: a trace against itself has no gap or split, replay plays the recorded actions and reproduces the "
          "rounds, report ranks runs")


def main():
    check_actions()
    check_js()
    runs = sim_logs()
    check_sim(runs)
    tmp = tempfile.mkdtemp(prefix="probetest-")
    try:
        check_flags(tmp)
        check_self_and_replay(runs, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all probe checks pass")


if __name__ == "__main__":
    main()
