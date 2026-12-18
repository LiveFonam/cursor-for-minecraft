# UHC simulator notes: fidelity and speed

These notes cover the larger simulator in `fighter/` (package `fighter`): how closely it matches real Minecraft 1.21.11, what was fixed, and the faster C and GPU paths. The per rule table lives in [fighter/SIM_NOTES.md](../fighter/SIM_NOTES.md).

## Fidelity against real 1.21.11

30 mechanics that had never been measured were checked against a real Paper 1.21.11 server and the vanilla 1.21.11 server jar, 6 repeats each, with the real vanilla client where the client decides.

- Before any change 18 of the 30 matched on Paper (17 on vanilla). After the fixes that are on by default, 28 of 30 match on Paper and 27 on vanilla.
- Fixes on by default, each in the NumPy simulator and the C kernel: burning in water and the fire counter's rest rule with Fire Protection rounding, eaten or drunk effects first ticking the tick after the meal, food exhaustion by the server's own rules (sprint jumping used to cost 2.7 times too much), a blocked arrow moving only the server's copy of the player, vanilla launch spread plus the thrower's motion for pearls and splash potions, a fishing rod pull moving only the server's copy, the sprint rule with item use for our client, no body push for Mineflayer seats, and Mineflayer's own water and lava sense.
- Water, cobwebs and buckets: a bucket ray that starts inside a block (the eye in a web) hits that block on the far face, a fluid never flows down into its own kind, and the pickup ray meets a source as its 8/9 high shape. Measured: a sword breaks a web in 8 ticks (hand and axe about 400), water frees a player from a web in 11 to 16 ticks when aimed down or ahead.
- Still different, behind opt in flags so trained networks keep their default: `FIGHTER_KB_TIMING=tracked` (arrow and mob knockback land 2 or 3 ticks after the hit, 81 and 19 per cent, the split measured from 96 arrow hits on a Paper 1.21.11 server) and `FIGHTER_CHARGE_PHASE=1` (a melee hit's charge counts one server tick less or more). Both match the server with the flag on.

## Speed

- `fighter/src/fighter/fast/`: the batched fight tick in C (OpenMP threads), used by `Sim.step` when it builds. It gives the same bytes as the NumPy simulator after every decision.
- `fast/gpu.cu` and `fast/gpu.py`: the flat arena tick on an NVIDIA GPU from the same `tick*.c` source, float64 and exact (no precision was lowered for speed). Exact `exp`, `log` and random draws come from the headers in `fast/gpu/`. Build needs `nvcc` on the PATH (or `FIGHTER_NVCC`). On a laptop RTX 4050 it ran about 42 M arena ticks a second at 16K to 64K arenas, about 11.7 times the C kernel on one thread and 3.5 times on 16 threads. Block worlds and items in use still run on the CPU. Optional kernel inputs (the human profile's per tick turn, the model codes) stay unset on the GPU until the host sends them and are cleared when the host has none, so the GPU gives the same bytes as the C kernel with them on or off.
- The UHC learner (`uhc_net.py`) fuses its 12 masked action heads and can learn on the GPU while acting on the CPU (`uhc_train --device`, `--act-device`). In a short A/B it trained about 1.5 times faster with the same training curve within noise.

## Checking it yourself

```sh
cd fighter
PYTHONPATH=src python -m pytest -q tests
```

The test suite needs Linux or WSL (`evolve.py` imports `fcntl` and `resource`) and a C compiler for the kernel.
