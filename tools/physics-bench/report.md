# Physics bench: how close each Minecraft PvP simulator is to real Minecraft

Question: how accurate is the physics of our two simulators compared with other public simulators, headless Minecraft and real Minecraft itself.

Short answer. Both of our simulators reproduce the server's knockback and damage exactly (gap 0.000 on every knockback packet and damage case measured). The UHC simulator also matches player movement to 4 decimals and copies the real sprint hit rule (a held sprint key gives only the first sprint hit). Its one physics difference from a live fight is the attacker's own slowdown after a hit. Its default "vanilla" client model, which training uses, cuts the attacker to 0.6 speed after every charged running hit, and a Mineflayer client never does that live. MCSim is the most accurate public simulator but treats every hit with sprint held as a sprint hit, which bot fights on the real server do not do. rl-minecraft-ai uses older knockback and jump numbers and is off by up to 3.1 blocks of knockback travel.

## Contestants

1. Real Minecraft: a PaperMC 1.21.11 bench server, two Mineflayer 4.39 bots with the axe bridge's sprint packet and velocity packet fixes, arenas 33 and 34.
2. Headless Minecraft: prismarine-physics 1.11.1, the client physics every Mineflayer bot runs.
3. Axe simulator (simulators/axe_pvp), scored with the existing fight replay simulators/axe_pvp/simreal_pvp.py (16 sim rounds against 4 real rounds a script).
4. UHC simulator (fighter/src/fighter/sim.py), default client model "vanilla" (the training default) and the optional "mineflayer".
5. therohero/rl-minecraft-ai, Rust, commit 3d3b561, driven through a harness that compiles its sources unchanged.
6. NotFabii/MCSim, CUDA, commit 4f10193, built with pip nvcc 13.5 for sm_89 in WSL, its own 8 tests pass.

## Results, gap to real Minecraft

vanilla and mineflayer are the UHC simulator's two client models. n/r means not run.

| measure | real | axe (fight replay) | UHC vanilla | UHC mineflayer | rl-minecraft-ai | MCSim |
|---|---|---|---|---|---|---|
| walk, sprint, sprint jump, stop (blocks) | 8.375, 10.887, 12.771, 0.333 | 0.10 to 0.30 in fights | 0.000 | 0.000 | 0.085, 0.111, 1.416, 0.012 | 0.000 |
| sprint jump height (blocks) | apex 1.2522 | n/r | 0.000 | 0.000 | 0.536 | 0.000 |
| normal hit knockback, sideways and up (blocks a tick) | 0.400, 0.3608 | 0.000, 0.000 | 0.000 | 0.000 | 0.000, 0.039 | 0.000 |
| normal hit travel after 10 ticks (blocks) | 1.819 | 0.00 | 0.031 | 0.134 | 0.826 | 0.031 |
| sprint hit knockback, sideways and up (blocks a tick) | 0.700, 0.400 | 0.000 | 0.000 | 0.000 | 0.200, 0.100 | 0.000 |
| sprint hit travel after 10 ticks (blocks) | 2.974 | 0.04 | 0.156 | 0.024 | 3.132 | 0.156 |
| attacker speed after a sprint hit (blocks a tick) | 0.281 | 0.058 | 0.061 | 0.000 | 0.087 | 0.189 |
| 2nd hit with sprint still held, knockback (blocks a tick) | 0.400 | n/r | 0.000 | 0.000 | 0.500 | 0.311 |
| damage: full, half, quarter, armour, Protection IV, axe (health) | 7, 2.914, 1.839, 1.890, 0.680, 9 | 0.00 where run | 0.000 | 0.000 | 0.000 | 0.000 |
| crit swung on the first falling tick (health) | 7.0 (no crit) | n/r | 0.000 | 0.000 | 3.500 | 3.500 |
| crit swung later in the fall (health) | 10.5 | 0.00 | 0.000 | 0.000 | n/r | n/r |
| shield raise delay (ticks) | 4.6 (4, 5, 4, 5, 5) | n/r | 0.4 | 0.4 | 0.6 | 0.6 |
| axe shield disable (ticks) | 100 | 1.25 | 0 | 0 | not separated (104 to block again) | 0 |
| bow launch speed (blocks a tick) | 3.022 | 0.06 | 0.068 | 0.068 | 0.022 | 0.022 |
| arrow path (blocks) | | gravity 0.01, drag 0.00 | 0.33 (8 ticks) | 0.33 (8 ticks) | 0.92 (30 ticks) | 0.12 (8 ticks) |

Headless Minecraft has no column. Its physics moved the real players, so its movement and knockback travel gaps are zero by construction. Knockback packets, damage, shield and arrows are decided by the server. Independent check: walk 0.2159 blocks a tick (4.317 m/s), sprint 0.2806 (5.612 m/s), jump apex 1.2522, the vanilla values.

## Speed (arena ticks per second)

CPU numbers are lower bounds, 7 training jobs were running.

Real and headless: 20, real time.
Axe simulator: 22,751 at 1,024 arenas and 271 at 1, observations included.
UHC simulator: about 470,000 to 510,000 at 4,096 arenas and 1,200 to 2,200 at 1, raw physics step only.
rl-minecraft-ai: 744,000 at 16,384 and 284,000 at 1 in process, 70,800 at 1,024 through its UDP server.
MCSim: 69,960,000 at 262,144 on the RTX 4050 (359 million physics only), 41,000 to 76,000 at 1.
These are not like for like: the UHC number has no observation or policy cost, the axe number has both.

## Main finding, knockback and sprint hits

Our UHC simulator does not differ from real Minecraft on knockback or the sprint hit rule. A normal hit gives 0.400 sideways and 0.3608 up, a sprint hit 0.700 and 0.400, and the simulator matches all four exactly. With the sprint key held after a sprint hit, the real next hit is a plain 0.400 hit (3 of 3 runs), because the server clears its sprint flag and a Mineflayer client never resends it, and the simulator does the same. All 7 damage cases match exactly, and the crit timing matches (no crit on the first falling tick, 10.5 from the second).

The one real difference is the attacker's own speed after a hit. The default "vanilla" client model, which training uses (nothing in the repo sets another), cuts the attacker to 0.6 speed after every charged running hit, 0.219 blocks a tick. Live Mineflayer clients never slow down, so they keep 0.281, about 28 per cent more. The axe simulator has the same gap (3.80 against 4.95 blocks a second). With client_model="mineflayer" the UHC simulator matches, and its second hit even lands on the same tick (26) at the same distance (2.483) as the real run. This is a plausible part of the 3 of 21 live rounds against the real mineflayer-pvp bot, not yet tested.

## How it was measured

Real: adapters/real_scenarios.js runs adapters/SCENARIOS.txt on arena 34, 3 repetitions each. Positions are the clients' own (the server's Pos read by rcon agreed to 4 decimals). Knockback is the server's entity_velocity packet, damage the server's health update, the shield disable the server's set_cooldown packet (100 ticks, 3 of 3), and the arrow is read by rcon each tick on an open lane at y 200. The crit and the shield raise were repeated with the swing 1 to 4 falling ticks in (results/real-extra-critlag*.json). A fight recording (4 rounds each of sprint_hit, crit, sprint_reset, shield_axe, sword, bow_still, xbow_still) is the axe simulator's reference, scored with simulators/axe_pvp/simreal_pvp.py. UHC: adapters/uhc_bench.py, one tick per step, players placed by writing sim.pos and sim.yaw, hit velocity read by wrapping movement.take_knockback. rl-minecraft-ai: adapters/rl_sim_bench.py plus adapters/rl-sim-harness (its UDP protocol cannot place players). MCSim: adapters/mcsim_bench.py through its C API, build in ext/MCSim-build, log in ext/mcsim-build.log. Scores: adapters/score.py, results/scores.json and results/scores-table.md.

## Caveats

1. The reference is PaperMC with Mineflayer clients. A vanilla client restarts sprint while the key is held and slows itself after a hit, so MCSim's held sprint and attacker numbers are right for a human on a vanilla client and wrong for a bot fight. No vanilla server jar was run.
2. Movement ground truth is Mineflayer's own physics, because the server trusts client movement. The vanilla constants and MCSim (bytecode audited, identical 40 tick curves) are the independent check.
3. Real knockback travel varies by 0.1 to 0.4 blocks between runs, because the velocity packet lands 0 or 1 client tick after the swing.
4. The real shield raise delay is 4 or 5 ticks depending on the bots' timer phase. Each simulator uses one fixed value.
5. The real bow speed includes vanilla's random spread (3.016 to 3.024). The UHC simulator's first arrow sample is one tick after the spawn, and the arrow paths in the UHC simulator and MCSim end after 8 ticks. MCSim and rl-minecraft-ai paths were aligned one tick later.
6. The rl-minecraft-ai shield number (104) is ticks until it blocks again, which includes re-raising, so it is not directly comparable with the 100 tick cooldown.
7. Speeds were taken while 7 training jobs used the CPU.
8. The axe simulator has no scenario adapter yet, so its column comes from the fight replay.

## Left undone

1. A scenario adapter for the axe simulator (its movement, half and quarter charge, Protection, shield raise and held sprint rows are not run).
2. Headless prismarine was not timed offline.
3. No vanilla server jar comparison.
4. The live re-test with client_model="mineflayer", and a check of how the simulator's mineflayer-pvp copy re-arms sprint, to explain the 3 of 21 live rounds.
