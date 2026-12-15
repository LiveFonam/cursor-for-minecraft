# Physics benchmark

How close each Minecraft PvP simulator is to real Minecraft: our 2 simulators, 2 public ones, headless Minecraft and a real server. The results and the findings are in [report.md](report.md), the scored table in [results/scores-table.md](results/scores-table.md).

## Ground truth

Real Minecraft is a PaperMC 1.21.11 server with 2 Mineflayer bots. Positions are the clients' own, since the server takes a player's movement from the client, and the server's own position, read over RCON, is logged next to them. Knockback is the server's velocity packet, damage its health update, the shield disable its cooldown packet, and arrows are read over RCON every tick.

## Contestants

1. Real Minecraft, the reference.
2. Headless Minecraft: prismarine-physics, the client side physics every Mineflayer bot runs. It moved the real players, so it has no column of its own.
3. Our axe simulator, `simulators/axe_pvp`, scored with its fight replay (`simulators/axe_pvp/simreal_pvp.py`).
4. Our UHC simulator, `fighter/src/fighter/sim.py`, with its 2 client models, `vanilla` (the training default) and `mineflayer`.
5. [therohero/rl-minecraft-ai](https://github.com/therohero/rl-minecraft-ai), Rust, through a harness that compiles its sources unchanged.
6. [NotFabii/MCSim](https://github.com/NotFabii/MCSim), CUDA, through its C API.

Every contestant runs the scenarios in [adapters/SCENARIOS.txt](adapters/SCENARIOS.txt): movement, knockback after a normal and a sprint hit, damage at full, half and quarter charge, crits, armour and Protection, the shield raise delay and the axe disable, and the arrow from a full draw. Each one scores the mean absolute gap to real Minecraft per measure, in blocks, ticks or health. Speed is reported next to it, since fast and wrong is not useful.

## Running it

The adapters write `results/<contestant>.json`, and `score.py` turns them into `results/scores.json` and the table. Run everything from the repository root. The 2 public simulators are cloned into `tools/physics-bench/ext/`, which git ignores, and nothing of theirs is committed here.

| Contestant | Command |
|---|---|
| Real server | `AXE_BRIDGE=<axe bridge folder> NODE_PATH=<its node_modules> node tools/physics-bench/adapters/real_scenarios.js --arena 34`, then `AXE_BRIDGE=... bash tools/physics-bench/adapters/run_real_extra.sh` for the crit and shield reruns. The server comes from `simulators/axe_pvp/config.json` or `MCSIM_CONFIG`. |
| UHC simulator | `PYTHONPATH=fighter/src python tools/physics-bench/adapters/uhc_bench.py`, and again with `--model mineflayer` |
| Axe simulator speed | `python tools/physics-bench/adapters/axe_speed.py` |
| rl-minecraft-ai | Clone it into `ext/rl-minecraft-ai`, build its `mc_pvp_sim` server with `CARGO_TARGET_DIR` set to `RL_SIM_TARGET` (default `~/.cache/rl-sim-target`), then `python3 tools/physics-bench/adapters/rl_sim_bench.py` on Linux. |
| MCSim | Clone it into `ext/MCSim`, build `libmcsim_cuda.so` into `ext/MCSim-build`, then `python3 tools/physics-bench/adapters/mcsim_bench.py` on Linux with an NVIDIA GPU. `MCSIM_LIB` and `MCSIM_CUDART` point at the library and the CUDA runtime if they live elsewhere. |
| Scores | `python3 tools/physics-bench/adapters/score.py` |

`AXE_BRIDGE` is the axe bot's Mineflayer bridge, a folder with `bridge.js`, `fighter.js` and `rcon.js`. It is not part of this repository, so the real side cannot run from here alone. The committed results are what it measured.
