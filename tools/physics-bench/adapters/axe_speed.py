"""Arena ticks per second of the axe simulator (simulators/axe_pvp, combatsim SimVecEnv), random melee inputs, flat
terrain. Run with any Python that has numpy: python tools/physics-bench/adapters/axe_speed.py"""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "simulators" / "axe_pvp"))
from combatsim.env import SimVecEnv
out = {}
for n in (1, 1024):
    env = SimVecEnv(arenas=n, opponent="python", level=0, seed=0, terrain="flat", max_steps=10_000, ping=(0, 0))
    env.reset()
    rng = np.random.default_rng(0)
    def acts():
        a = np.zeros((n, 11), dtype=np.int64)
        a[:, 4] = 6; a[:, 5] = 5
        a[:, 0] = rng.integers(0, 3, n); a[:, 2] = rng.integers(0, 2, n); a[:, 6] = rng.integers(0, 2, n)
        return a
    env.opponent_policy = lambda obs: list(acts())
    steps = 100 if n == 1 else 40
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(acts())
    dt = time.perf_counter() - t0
    out[n] = steps * 2 * n / dt  # one env step is 2 game ticks
print(json.dumps(out))
