"""Checks for the player against player side by side tool (simreal_pvp.py, combatsim/probes_pvp.py, bridge/probes_pvp.js).

    uv run python -m combatsim.probepvptest

1. Every script returns a legal 11 number action for both sides on any state.
2. bridge/probes_pvp.js chooses the same actions as probes_pvp.py for the same states, step after step (skipped without node).
3. The simulator side with no flag: every script plays 300 ticks with no round ending early and does what it says. The
   sprint hits send B the 0.7 packet (0.4 then 0.5 on the halved copy) and do 2.61 after armor, the crit script lands
   critical hits (4.52), the sprint reset keeps hitting with the bonus, the shield blocks the first axe hit and is
   disabled for 100 ticks, the sword hits 1.89 every 14 ticks, the bow and the crossbow shoot the kit's 6 arrows (3.0 and
   3.15 blocks a tick, drag 0.99, 0.05 of gravity a tick) and a shield facing the shooter blocks them all.
4. Flags are recorded, and a trace diffed against itself has no gap and no split (the real trace loader reads the
   same rows bridge/simreal_pvp.js writes).
5. MCSIM_ARROW_MARGIN (off by default): an arrow passing 0.45 beside the target's centre line hits at any age without
   the flag, and with it only from the 9th tick (margin 0.3), not at age 0 (margin 0) or 4 (0.1), as
   ProjectileUtil.computeMargin does.
6. bridge/probe_client.js follows the server's hand active flag: a shield raise the server refused (the shield's
   item cooldown outlives a round) is dropped after 4 ticks and asked again, one the server took stays up. Skipped
   without node.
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

import simreal_pvp as S  # noqa: E402

from . import probes_pvp as P  # noqa: E402
from .constants import ACTION_DIMS  # noqa: E402

ROUNDS = 6


def random_states(rng, n, near=False):
    out = []
    for _ in range(n):
        x, z = float(rng.uniform(-14, 14)), float(rng.uniform(-14, 14))
        if near:
            ox, oz = x + float(rng.uniform(-3.5, 3.5)), z + float(rng.uniform(-3.5, 3.5))
        else:
            ox, oz = float(rng.uniform(-14, 14)), float(rng.uniform(-14, 14))
        out.append([x, float(rng.uniform(100, 101.3)), z, float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(-1.2, 1.2)),
                    ox, float(rng.uniform(100, 101.3)), oz])
    return out


def check_actions():
    rng = np.random.default_rng(0)
    for script in P.SCRIPTS:
        for side in (0, 1):
            st = P.new_state()
            for s in random_states(rng, 200, near=bool(rng.integers(2))):
                a = P.act(script, side, st, *s)
                assert len(a) == len(ACTION_DIMS), a
                assert all(0 <= v < d for v, d in zip(a, ACTION_DIMS)), (script, side, a)
    print("1 ok: legal actions for every script and side")


def check_js():
    if not shutil.which("node"):
        print("2 skipped: no node")
        return
    rng = np.random.default_rng(1)
    jobs = []
    for script in P.SCRIPTS:
        for side in (0, 1):
            jobs.append({"script": script, "side": side, "states": random_states(rng, 60, near=True) + random_states(rng, 20)})
    out = subprocess.run(["node", str(ROOT / "bridge" / "probes_pvp.js"), "--check"], input=json.dumps(jobs),
                         capture_output=True, text=True, check=True).stdout
    js = json.loads(out)
    for job, got in zip(jobs, js):
        st = P.new_state()
        want = [P.act(job["script"], job["side"], st, *s) for s in job["states"]]
        assert want == got, (job["script"], job["side"], next(i for i, (a, b) in enumerate(zip(want, got)) if a != b))
    print(f"2 ok: bridge/probes_pvp.js matches probes_pvp.py on {sum(len(j['states']) for j in jobs)} states")


# the rod scripts (uhc_items.py) need MCSIM_ROD=1, the default run leaves them to combatsim/uhctest_items.py
SIM_SCRIPTS = tuple(s for s in P.SCRIPTS if s not in getattr(P, "ROD", ()))


def sim_logs():
    S.set_sim_env([], [])
    return {s: S.run_sim_script(s, ROUNDS, 0) for s in SIM_SCRIPTS}


def near(a, b, tol):
    return abs(a - b) <= tol


def check_sim(runs):
    F = S.F
    ms = {}
    for script, (log, arrows, acts, ended) in runs.items():
        assert ended == 0, (script, ended)
        assert log.shape == (ROUNDS, P.TICKS + 1, len(S.FIELDS)), log.shape
        assert arrows.shape == (ROUNDS, P.TICKS + 1, S.ARROWN, len(S.AFIELDS)), arrows.shape
        assert acts.shape == (ROUNDS, 2, P.STEPS, S.N_ACT), acts.shape
        for k in ("ax", "ay", "az", "bx", "by", "bz", "ahp", "bhp", "ayaw", "atss", "bscd"):
            assert not np.isnan(log[:, :, F[k]]).any(), (script, k)
        ms[script] = S.measure(log, arrows, script)[0]
    m = ms["sprint_hit"]
    assert m["hits a round"].mean() >= 5 and near(np.median(m["damage per hit"]), 2.61, 0.02), (m["hits a round"], np.median(m["damage per hit"]))
    assert near(np.median(m["b packet"]), 0.7, 0.01) and m["sprint hits"].mean() > 0.9, (np.median(m["b packet"]), m["sprint hits"].mean())
    assert m["a speed after hit"].mean() < m["a speed before hit"].mean() * 0.85, "no attacker slowdown without the player fix"
    m = ms["crit"]
    assert m["hits a round"].mean() >= 3 and m["crit share"].mean() >= 0.8, (m["hits a round"], m["crit share"].mean())
    assert near(np.median(m["damage per hit"]), 4.52, 0.05), np.median(m["damage per hit"])
    m = ms["sprint_reset"]
    assert m["hits a round"].mean() >= 8 and m["sprint hits"].mean() > 0.9, (m["hits a round"], m["sprint hits"].mean())
    m = ms["shield_axe"]
    assert m["blocked a round"].mean() >= 1 and m["shield disabled ticks"].mean() >= 100, (m["blocked a round"], m["shield disabled ticks"])
    assert m["hits a round"].mean() >= 2, m["hits a round"]
    m = ms["sword"]
    assert near(np.median(m["damage per hit"]), 1.89, 0.02) and near(np.median(m["hit interval"]), 14, 1), (np.median(m["damage per hit"]), np.median(m["hit interval"]))
    assert m["sprint hits"].mean() == 0 and m["crit share"].mean() == 0
    for script, speed in (("bow_still", 3.0), ("xbow_still", 3.15)):
        m = ms[script]
        assert m["shots a round"].mean() >= 5 and m["hit rate"].mean() >= 0.8, (script, m["shots a round"], m["hit rate"])
        assert near(np.median(m["launch speed"]), speed, 0.03), (script, np.median(m["launch speed"]))
        assert near(np.median(m["drag"]), 0.99, 0.002) and near(np.median(m["gravity"]), 0.05, 0.002), (script, np.median(m["drag"]), np.median(m["gravity"]))
        assert len(m["damage per arrow hit"]) > 0 and m["damage per arrow hit"].mean() > 1.0
    for script in ("bow_shield", "xbow_shield"):
        m = ms[script]
        assert m["arrows blocked a round"].mean() >= 4 and m["arrow hits a round"].sum() == 0, (script, m["arrows blocked a round"], m["arrow hits a round"])
        assert len(m["landing from b"]) > 0, script
    for script in ("bow_walk", "bow_strafe", "xbow_strafe"):
        assert ms[script]["shots a round"].mean() >= 5, (script, ms[script]["shots a round"])
    b = ms["bow_strafe"]
    print(f"3 ok: {len(P.SCRIPTS)} scripts, sprint hit packet {np.median(ms['sprint_hit']['b packet']):.2f}, crit damage "
          f"{np.median(ms['crit']['damage per hit']):.2f}, shield blocks {ms['shield_axe']['blocked a round'].mean():.1f} a round, bow still "
          f"hit rate {ms['bow_still']['hit rate'].mean():.2f}, strafing {b['hit rate'].mean():.2f}, shield blocks all arrows")


def fake_trace(runs, path):
    """Writes simulator rounds as a real trace (bridge/simreal_pvp.js rows): one row a tick, one arrows row a round."""
    with open(path, "w") as f:
        for script, (log, arrows, acts, _) in runs.items():
            for r in range(len(log)):
                for t in range(log.shape[1]):
                    row = {"s": script, "r": r, "t": t}
                    row.update({k: None if np.isnan(log[r, t, i]) else float(log[r, t, i]) for i, k in enumerate(S.FIELDS)})
                    row["aa"] = acts[r, 0, t // 2].tolist() if t % 2 == 0 and t // 2 < acts.shape[2] else None
                    row["ba"] = acts[r, 1, t // 2].tolist() if t % 2 == 0 and t // 2 < acts.shape[2] else None
                    f.write(json.dumps(row) + "\n")
                samples = []
                for k in range(S.ARROWN):
                    for t in np.flatnonzero(~np.isnan(arrows[r, :, k, 0])):
                        v = arrows[r, t, k]
                        samples.append([int(t), f"arrow{k}", *[float(x) for x in v[:6]], int(v[6])])
                f.write(json.dumps({"s": script, "r": r, "t": -1, "arrows": samples}) + "\n")


def check_flags_self(runs, tmp):
    os.environ["MCSIM_SRV_VELOCITY"] = "1"
    on = S.set_sim_env(["player-fix", "KB_SERVER"], ["MCSIM_Z=2"])
    assert on == {"MCSIM_PLAYER_FIX": "1", "MCSIM_KB_SERVER": "1", "MCSIM_Z": "2"} and "MCSIM_SRV_VELOCITY" not in os.environ, on
    S.main(["sim", "--dir", tmp, "--tag", "fix", "--rounds", "2", "--scripts", "sprint_hit", "--sim-flags", "player-fix"])
    meta = json.loads((Path(tmp) / "sim-fix.json").read_text())
    assert meta["env"] == {"MCSIM_PLAYER_FIX": "1"}, meta
    arrays = {}
    for script, (log, arrows, acts, _) in runs.items():
        arrays[script], arrays[f"arrows:{script}"], arrays[f"acts:{script}"] = log, arrows, acts
    np.savez_compressed(Path(tmp) / "sim-self.npz", **arrays)
    fake_trace(runs, Path(tmp) / "real.jsonl")
    real = S.load_real(Path(tmp) / "real.jsonl")
    assert set(real) == set(SIM_SCRIPTS)
    cmp = S.compare({k: (v[0], v[1]) for k, v in runs.items()}, real)
    for script, row in cmp.items():
        assert row["dist_gap"] < 1e-9 and all(t is None for t in row["split"].values()), (script, row["dist_gap"], row["split"])
        bad = {k: g for k, g in row["gaps"].items() if not (abs(g) < 1e-6 or math.isnan(g))}
        assert not bad, (script, bad)
    S.main(["report", "--dir", tmp, "--sim", "sim-self.npz", "sim-fix.npz", "--real", str(Path(tmp) / "real.jsonl")])
    text = (Path(tmp) / "report.md").read_text()
    assert "ranked, closest to the real game first" in text and "No split past the thresholds." in text
    print("4 ok: flags recorded, a trace against itself has no gap or split through the real trace loader, the report ranks runs")


def check_arrow_margin():
    from . import combat

    def hits(flag):
        for k in [k for k in os.environ if k.startswith("MCSIM_")]:
            del os.environ[k]
        if flag:
            os.environ["MCSIM_ARROW_MARGIN"] = "1"
        from .env import SimVecEnv
        env = SimVecEnv(arenas=3, opponent="python", level=0, seed=3, ping=(0, 0), terrain="flat")
        w = env.world
        env.reset()
        assert w.arrow_margin == flag
        w.health[:, :] = 1000.0
        w.using[:, 1] = 0
        w.shield_up[:, 1] = False
        w.pos[:, 0] = [-3.0, 100.0, 0.0]
        w.pos[:, 1] = [3.0, 100.0, 0.0]
        w.arr_alive[:] = False
        for i, age in enumerate((0, 4, 10)):
            w.arr_pos[i, 0, 0] = [1.0, 101.0, 0.45]  # 0.45 beside B's centre line, 2 blocks short, flying along x
            w.arr_vel[i, 0, 0] = [3.0, 0.0, 0.0]
            w.arr_age[i, 0, 0] = age
            w.arr_alive[i, 0, 0] = True
        hp = w.health[:, 1].copy()
        combat.arrows_tick(w)
        return (w.health[:, 1] < hp).tolist()

    assert hits(False) == [True, True, True], hits(False)
    assert hits(True) == [False, False, True], hits(True)
    # the v2 profile carries it since the real trace confirmed it
    os.environ["MCSIM_SIM_V2"] = "1"
    from .env import SimVecEnv
    from .constants import V2_FIXES
    assert "ARROW_MARGIN" in V2_FIXES and SimVecEnv(arenas=1, opponent="python", level=0, seed=1).world.arrow_margin
    for k in [k for k in os.environ if k.startswith("MCSIM_")]:
        del os.environ[k]
    print("5 ok: arrow margin off hits at every age, on misses at age 0 and 4 and hits at age 10, and the v2 profile has it")


SHIELD_JS = r"""
const { ProbeClient } = require(process.env.PVP_ROOT + '/bridge/probe_client.js')
const noop = () => {}
const me = { position: { x: 3, y: 100, z: 0, offset () { return this } }, yaw: 0, pitch: 0, metadata: { 8: 0 },
  onGround: true, velocity: { x: 0, y: 0, z: 0 } }
const bot = { on: noop, _client: { on: noop }, players: {}, entity: me, entities: {}, getControlState: () => false,
  inventory: { items: () => [], slots: [], hotbarStart: 36 } }
const f = new ProbeClient(bot, 'foe')
f.arrows = 0
f.shieldUp = true
for (let i = 0; i < 3; i++) f.tick()
if (!f.shieldUp) { console.error('shield dropped before the resync ticks'); process.exit(1) }
for (let i = 0; i < 3; i++) f.tick()
if (f.shieldUp || f.shieldResyncs !== 1) { console.error(`shield not resynced: up ${f.shieldUp}, resyncs ${f.shieldResyncs}`); process.exit(1) }
f.shieldUp = true
f.shieldTicks = 0
me.metadata = { 8: 1 }
for (let i = 0; i < 8; i++) f.tick()
if (!f.shieldUp) { console.error('a shield the server took was dropped'); process.exit(1) }
console.log('ok')
"""


def check_shield_eating():
    if not shutil.which("node"):
        print("6 skipped: no node")
        return
    out = subprocess.run(["node", "-e", SHIELD_JS], capture_output=True, text=True, env={**os.environ, "PVP_ROOT": str(ROOT)})
    assert out.returncode == 0 and out.stdout.strip() == "ok", (out.stdout, out.stderr)
    print("6 ok: the probe client's shield follows the server's hand active flag")


def main():
    check_actions()
    check_js()
    runs = sim_logs()
    check_sim(runs)
    tmp = tempfile.mkdtemp(prefix="probepvptest-")
    try:
        check_flags_self(runs, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check_arrow_margin()
    check_shield_eating()
    print("all pvp probe checks pass")


if __name__ == "__main__":
    main()
