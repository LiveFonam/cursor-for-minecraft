# Simulators

The project has 2 Minecraft simulators, each built for a different job.

| Simulator | Where | Built for | What it models |
|---|---|---|---|
| Axe PvP | [`simulators/axe_pvp`](axe_pvp/README.md) | 1 versus 1 fights with an axe, shield, crossbow and bow | A small Python and NumPy simulator of movement, melee, shields, projectiles and knockback, checked tick by tick against a real server. Terrain and UHC (Ultra Hardcore) rules are optional flags. |
| Full world | [`fighter/src/fighter`](../fighter/README.md), with its block world in `fighter/src/fighter/world` | Gathering and UHC | A larger simulator with a block world in C: fluids, fire, terrain, trees, building, mobs, items and the UHC rules. |
