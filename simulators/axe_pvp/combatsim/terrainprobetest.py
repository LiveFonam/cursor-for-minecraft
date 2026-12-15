"""The terrain probe scripts agree in both languages: combatsim/probes_terrain.py and bridge/probes_terrain.js fed
the same states choose the same actions and extra commands, and the layouts match.

    uv run python -m combatsim.terrainprobetest
"""

import json
import math
import subprocess
from pathlib import Path

import numpy as np

from . import probes_terrain as P

BRIDGE = Path(__file__).resolve().parents[1] / "bridge"


def main():
    rng = np.random.default_rng(4)
    cases = []
    for script in P.SCRIPTS:
        states = []
        y = P.start_y(script)
        for n in range(P.STEPS):
            x = 0.5 + n * 0.1
            y = max(100.0, y - 0.3) if n > 15 else y
            ground = bool(rng.random() < 0.6)
            states.append([round(x, 3), round(y, 3), 0.5, P.EAST_YAW, ground, 20.0])
        cases.append({"script": script, "states": states})
    js = subprocess.run(["node", str(BRIDGE / "probes_terrain.js"), "--check"], input=json.dumps(cases), capture_output=True,
                        text=True, check=True).stdout
    js_out = json.loads(js)
    for case, js_actions in zip(cases, js_out):
        st = P.new_state()
        for state, (ja, je) in zip(case["states"], js_actions):
            a, e = P.act(case["script"], st, *state)
            assert a == ja and (list(e) if e else None) == je, (case["script"], state, a, e, ja, je)
    # the layouts and starts match line for line
    js_layouts = json.loads(subprocess.run(["node", "-e", "const P=require('%s');process.stdout.write(JSON.stringify({layouts:P.LAYOUTS,start:P.START,kit:P.KIT,ceiling:P.CEILING,ticks:P.TICKS}))" % (BRIDGE / "probes_terrain.js")],
                                           capture_output=True, text=True, check=True).stdout)
    for s in P.SCRIPTS:
        assert [list(f) for f in P.LAYOUTS[s]] == js_layouts["layouts"][s], s
        (bx, bz), yaw = P.START[s]
        assert js_layouts["start"][s] == [[bx, bz], yaw], s
    assert js_layouts["kit"] == {k: v for k, v in P.KIT.items()} and js_layouts["ceiling"] == P.CEILING and js_layouts["ticks"] == P.TICKS
    print(f"terrain probes: {len(P.SCRIPTS)} scripts choose the same actions in Python and JavaScript, layouts match")
    check_settled_start()


def check_settled_start():
    """simterrain.py --settled-start: the real step probe's walker moves 0.098 then 0.152 blocks in its first 2 ticks
    (traces/terrain/real.jsonl, every round, the ground push 0.1 times 0.98 and then that plus the carried 0.0535). The
    runner's zeroed velocity gave 0.098 then 0.073 (the second tick on the air's 0.02 push), the settled start gives the
    real pair. Off by default, so the old runs replay as they were."""
    import io
    import os
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import simterrain as ST
    keep = {k: v for k, v in os.environ.items() if k.startswith("MCSIM_")}
    moves = {}
    try:
        for settled in (False, True):
            ST.set_env(["TERRAIN_ALL"])
            ST.PROBES, ST.SETTLED = "terrain", settled
            buf = io.StringIO()
            ST.run_sim("step", 2, 1, buf)
            rows = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
            xs = [r["bx"] for r in rows if r["r"] == 0][:3]
            moves[settled] = (round(xs[1] - xs[0], 3), round(xs[2] - xs[1], 3))
    finally:
        ST.SETTLED = False
        for k in [k for k in os.environ if k.startswith("MCSIM_")]:
            del os.environ[k]
        os.environ.update(keep)
    assert moves[False] == (0.098, 0.073), moves
    assert moves[True] == (0.098, 0.152), moves
    print(f"settled start: the walker's first 2 ticks move {moves[True]} like the real trace, {moves[False]} without")


if __name__ == "__main__":
    main()
