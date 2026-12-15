# Minecraft combat simulator

A fast simulator of Minecraft 1.21.11 combat (Java Edition, as a Paper server runs it), written in Python with NumPy. It steps hundreds of arenas at once, tick by tick, and it is checked against a real server with scripted bots that play the same scripts in both worlds.

Each arena holds two sides. Side 0 is a player driven by your actions. Side 1 is a scripted player, another player driven by a Python function of yours, or a mob. One step takes an action of 11 numbers per arena, plays 2 game ticks (100 ms), and returns an observation of what side 0's client could know plus a dictionary of the round's counters.

## What it models

| Part | What the simulator does |
|---|---|
| Movement | The physics of a mineflayer bot client (prismarine-physics): walking, sprinting, jumping, air control, drag, the 20% input cut while a shield, bow or crossbow is in use, collisions with walls and pillars |
| Melee | The attack charge and its reset on every swing, critical hits from a fall, the sprint knockback bonus, the 10 tick hurt window and its bigger hit rule, armor, toughness and Protection, the axe and the sword, item switches |
| Shields | The 5 tick raise delay, the front half that blocks, the axe's 5 s disable, what a blocked hit does on the server and on the client, the cooldown that outlives the teleport ending a won round |
| Bow and crossbow | Draw power, launch speed, spread, gravity, drag, the hit box margin that grows over an arrow's first ticks, critical arrows, arrows into a shield or the hurt window, arrows lying on the floor and their pickup |
| Knockback | The server's own copy of each player's velocity, when its velocity packet reaches the client, and the server's reset of that copy when it corrects a bot pushing a wall |
| Mobs and scripted players | The zombie's goal cycle (target search, paths, the 20 tick gates, the restart hit, box reach), its turning and pushing, the test mobs zombie apex, Gad and the brute, plain and armored zombies, skeletons and pillagers, and 11 scripted players up to the good-player blocker |
| What a client sees | The other entity's position as the server's tracker sends it (every 2 or 3 ticks, a tick or more old), an optional simulated ping with jitter |
| Terrain, behind flags | Blocks in 3 dimensions with the step up, slabs and holes, placing blocks, emptying and refilling buckets, water and lava that flow, swimming, fire and burning, fall damage, and the server's correction of a bot that pushes a wall |
| UHC, behind flags | The mechanics of UHC (Ultra Hardcore, the game mode where health only comes back through food, golden apples and potions): food, saturation and exhaustion, natural regeneration, golden apples with Regeneration II and Absorption, drinkable and splash potions, the fishing rod, ender pearls, cobwebs, enchantments (the Protection kinds, Sharpness, Knockback, Fire Aspect, Power, Punch, Flame, Unbreaking) and durability |

The rules, each with the class and method names where the game keeps it, are in docs/sim-ledger.md, docs/terrain-ledger.md and docs/uhc-ledger.md.

## How close it is to the real game

The side by side tools play scripted bots in the simulator and on a real Paper 1.21.11 server, log both worlds every tick, and report the gaps. The numbers below come from the first real traces, and from later reruns and new traces where marked.

Zombie fights, 5 scripts (standing still, walking backwards, circling, holding a shield, sprint hits) against zombie apex and Gad, 3 real traces of 60 rounds each, mean absolute gaps. The last column reruns the same 3 traces later with the current MCSIM_SIM_V2 (64 simulated rounds a pair, one value a trace):

| measure | plain simulator, first traces | MCSIM_SIM_V2, first traces | MCSIM_SIM_V2, later rerun |
|---|---|---|---|
| distance between bot and mob, every tick | 1.04 blocks | 0.36 to 0.37 blocks | 0.35 to 0.37 blocks |
| tick of the mob's first attack | 17.2 ticks | 2.0 ticks | 2.1 to 4.1 ticks |
| ticks between mob attacks | 1.6 ticks | 0.5 to 0.9 ticks | 0.4 to 0.6 ticks |
| distance 10 ticks after a hit | 0.39 blocks | 0.09 blocks | 0.07 to 0.08 blocks |
| bot knockback | 0.56 blocks | 0.13 blocks | 0.04 to 0.06 blocks |

The real recorder starts 0 to 4 ticks after the mob is summoned, so the first attack and the early distance carry that much noise. In the later rerun a bot walking backwards into a wall takes no knockback in either world (0.32 and 0.55 blocks in the first run), the work of MCSIM_WALL_CORRECTION.

Player fights and arrows, 12 scripts with two players (sprint hits, critical hits, sprint resets, the axe against a raised shield, the sword, and bow and crossbow shots at still, walking, strafing and shielded targets), 72 real rounds against 64 simulated rounds a script. The simulator with MCSIM_SIM_V2 sits 0.14 blocks from the real distance curve on average (1.06 for the plain simulator). These match the real server to the decimal:

| measure | both worlds |
|---|---|
| velocity sent to a standing player by a sprint hit, sideways and up | 0.70 and 0.40 blocks a tick |
| the same for a plain hit | 0.40 and 0.40 blocks a tick |
| a full diamond axe hit on full diamond armor | 2.61 health |
| a critical axe hit from a jump | 4.52 health |
| diamond sword hits | 1.89 health every 14 ticks |
| shield disabled by an axe hit | 100 ticks |
| launch speed of a full bow and of a crossbow | 3.0 and 3.15 blocks a tick |
| drag and gravity on an arrow | 0.99 and 0.05 a tick |
| arrows blocked by a shield facing the shooter | all of them |

On a strafing player 14 blocks away the real arrows hit 42% (bow) and 35% (crossbow) of the time, and the simulator with the growing hit margin 27% to 45% over two seeds (52% and 55% with a fixed margin). Hit rates depend on how the shooter aims, so a rerun with the scripts of this repository gives its own rates, in both worlds alike.

Shields, a clean later real trace (12 rounds each of the axe against a raised shield and of bow and crossbow shots into one, against 64 simulated rounds under MCSIM_SIM_V2, the real side now waiting out the server's shield cooldown between rounds): the first axe hit at tick 69.00 against 69.08 for real, 48.00 against 48.02 ticks between hits, 5 hits, 3 blocked hits and 3 disables a round in both, 206.00 against 206.75 disabled ticks a round (the two loggers read the count at different moments), every arrow blocked in both, 6.00 against 5.83 crossbow shots a round.

Terrain, 13 scripts: falls of 4, 8 and 12 blocks took 1, 5 and 9 health on the same ticks in both worlds, the water clutch, a pool, a lava bucket and the spread of each fluid were identical, all 9 placed blocks landed in both, lava did 0.96 every 10 ticks in both, and with the server's wall correction every probe ends within 0.04 blocks of the real one.

UHC status effects, 9 scripts in the later traces, 2 rounds a script in both worlds: the golden apple's heals landed at ticks 35, 60, 85 and 110 against 35.5, 60.5, 85.5 and 111 for real (the real log samples every 2 ticks) with 4 absorption in both, natural regeneration healed 1 every 10 ticks 10 times in both, a drunk healing potion healed 4 at tick 34 against 34.5, a splash potion at the feet healed 3 at tick 27 in both, poison hurt 1 every 25 ticks 11 times from tick 33 in both, swiftness walked 15.2 blocks in both, and fire resistance took no damage in either world while burning 250 ticks against 246. Under the v2 profile the bot under fire resistance walks 3.19 blocks through the lava hole against 3.2 for real (measured in the last audit).

UHC items, in the later traces, 2 rounds a script: ender pearls thrown level and at a wall landed within 0.08 blocks of the real landing on the same tick, with 5 damage at the teleport in both. In a cobweb both walkers crawled 0.024 blocks a tick and met the web on the same tick, a sword cut a web 8 ticks after the dig began and a bucket's water broke one 6 ticks after the pour in both, and a placed web appeared at tick 10 against 11 (the real side's one tick of packet lag). The fishing rod's hook spawned at the same spots, hooked a player at tick 9 against 10 for real, and a missed cast landed 0.1 blocks from the real hook.

Still open after the last audit: a zombie's knockback after our hit is 0.11 to 0.22 blocks short in every pair (it needs a new real trace with the server's mob position), Gad's chase step is 6% fast (0.5365 against 0.5058 blocks per tracker update), which MCSIM_GAD_ATTR fixes while it widens the distance gap, so it stays out until the real side logs the summon tick, the real client sees damage 1 tick after the server applies it, a mob walks straight at its waypoint and never paths around a block (no real trace has a pillar between the two yet), the real client ticks on its own clock so 23 of 54 real hit intervals land a tick off the server's rule while the simulator runs both in lock step, a level splash potion lands about half a block off (it healed 3 for real against 2), a pearl thrown upwards lands 0.48 blocks further and a tick later for real, a pearl landing next to a wall leaves the real player stuck in the wall taking suffocation damage, which the simulator does not model, and Strength, the enchantments, durability, the ping and the rod's pull on a vanilla client have no real check yet.

One step of 256 arenas takes about 7 ms against zombie apex or a scripted player and about 8 ms against zombie apex under MCSIM_SIM_V2, on one core of a 6 core laptop with random actions.

## Setup and the checks

You need Python 3.11 to 3.13 and uv. Node.js (any recent version) lets the checks compare the Python probe scripts with their JavaScript copies, and they skip that part without it.

```
uv run python -m combatsim.check
```

That runs every check, each in its own process, in about a minute: the physics and combat self checks (selftest), the confirmed fixes (fixtest), kits, the enemy health estimate (fairtest), terrain (terraintest), the three side by side tools with their probes (probetest, probepvptest, terrainprobetest), and the UHC mechanics, enchantments and items (uhctest, uhctest_enchant, uhctest_items). None of them needs a Minecraft server. Name one or more to run only those, for example `uv run python -m combatsim.check selftest`.

## Using the simulator

```python
import numpy as np
from combatsim import SimVecEnv
from combatsim.constants import IDLE_ACTION

env = SimVecEnv(arenas=64, opponent="zombie", zombie="apex", seed=1)
obs = env.reset()
results = []
for _ in range(600):
    actions = np.tile(IDLE_ACTION, (env.num_envs, 1))
    actions[:, 0] = 1  # walk forward into the mob
    obs, _, dones, infos = env.step(actions)
    results += [infos[i]["result"] for i in np.flatnonzero(dones)]
print(len(results), "rounds ended", {r: results.count(r) for r in set(results)})
```

The rewards it returns are always 0. A learning setup computes its own from the info dictionaries.

Among the info keys, `shot_aim` measures each shot of side 0 at the tick its arrow leaves (None in a step without one): how far it left from the point where the arrow would meet the target, sideways in target widths, up or down in degrees and up or down in target heights, then 1 when the target's raised shield or a pillar stands in the way, else 0.

The action, 11 numbers per arena:

| index | meaning | choices |
|---|---|---|
| 0 | forward or back | 0 none, 1 forward, 2 back |
| 1 | left or right | 0 none, 1 left, 2 right |
| 2 | sprint | 0 or 1, only while going forward |
| 3 | jump | 0 or 1 |
| 4 | turn | an index into constants.YAW_STEPS (6 keeps the yaw) |
| 5 | look up or down | an index into constants.PITCH_STEPS (5 keeps the pitch) |
| 6 | attack | 0 none, 1 a swing, 2 two swings a tick apart |
| 7 | use | 0 or 1, held for the shield, the bow's draw or the crossbow's charge |
| 8 | hotbar | 0 keep, 1 axe, 2 sword, 3 crossbow, 4 bow |
| 9 | sneak | 0 or 1 |
| 10 | unused | keep it 0 |

Opponents: `opponent="scripted"` with `level` 0 to 10 (a punching bag, a dodger, a sword fighter, a shield fighter, an archer, a runner, three shield fighters with a hidden habit, a target that moves like a person, and at 10 the good-player blocker, a shield fighter that keeps its shield up within 4.5 blocks and against a drawn bow or a loaded crossbow and answers a raised shield with its axe), `opponent="python"` with `env.opponent_policy` set to a function that gets side 1's observations and returns an action or None for each arena, or `opponent="zombie"` with `zombie` one of minus, basic, plus, ultimate, apex, gad, brute, skeleton, skeleton_power and pillager. The brute walks 3.0 blocks a second, hits for 20 before armor and has 30 health in iron armor. The arena is 31 by 31 blocks inside barrier walls with the players starting 25 to 27 blocks apart, on a flat floor (`terrain="flat"`), among random pillars (`terrain="obstacles"`, the default), or among steps, slabs and holes (`terrain="terrain"` with MCSIM_TERRAIN=1).

The observation has 125 numbers for side 0: its own state, the enemy as its client sees it, a 7 by 7 terrain view, the ranged weapons, arrows nearby, and slots 111 to 114 and the last 4 always 0. `SimVecEnv.world` is the World underneath (combatsim/world.py) with every array of both sides, shaped (arenas, 2).

The UHC items are outside the 11 number action. Under their flags each round gives 8 golden apples and the kit's own counts of potions, pearls, a rod and webs (a kit in combatsim/kits.py may set gapples, potions, pearls, rod and webs, and the uhc kit carries enchantment levels). A script uses them through `env.world.uhc` (start_eat, start_drink, throw_splash) and `env.world.uhc.items` (use_rod, throw_pearl), with one True per arena in the mask it passes, as combatsim/probes_uhc.py and combatsim/probes_items.py do.

## The training layer

This package adds `combatsim/training/` on top of the physics: the rewards, the trackers that work out the pay over a round, the fight phases, the strategy letters and a faster copy of the environment that gives the same numbers. The physics package never imports it, so everything above works as before. `combatsim.training.SimVecEnv` takes the arguments of `combatsim.SimVecEnv` plus `weights` and `strategy`, and returns real rewards in place of the 0s. TRAINING.md explains the reward table, the trackers, the letters, the fast environment and how to train with it, and `uv run python -m combatsim.check` runs the two training checks after the physics ones (about 3 minutes more).

## Flags

Each fix and mechanic is an environment variable, off unless set to 1, so the plain simulator stays as it was. The ledgers say what each one changes and how it was confirmed. "v2" marks the 10 flags MCSIM_SIM_V2=1 turns on, and the last column says whether a real trace confirmed the flag.

| flag | what it turns on | v2 | checked against the real game |
|---|---|---|---|
| MCSIM_SIM_V2 | the profile of the 10 flags marked v2 | | |
| MCSIM_CHASER_BOX | the mob's box reach | v2 | yes, first traces |
| MCSIM_CHASER_CLOSE | a mob reaches a waypoint within 0.45 blocks, and pushes off an overlapping player | v2 | yes, first traces |
| MCSIM_CHASER_AI | the zombie's real goal cycle | v2 | yes, first traces |
| MCSIM_CHASER_AIR | no path work while the mob is in the air | v2 | yes, first traces |
| MCSIM_KB_SERVER | knockback from the server's copy of the velocity, sent a tick later | v2 | yes, first traces |
| MCSIM_PLAYER_FIX | the attacker keeps its speed after a sprint hit, the switch reset at the packet, no position 0 ticks old | v2 | yes, first traces |
| MCSIM_ARROW_MARGIN | the arrow's hit margin grows over its first ticks | v2 | yes, first traces |
| MCSIM_CORRECT_COPY | the server's wall correction also zeroes its copy of the player's velocity, so a jump into a wall leaves no 0.42 behind | v2 | follows the server's code, the 3 zombie traces read the same with and without it in the later rerun |
| MCSIM_COLLIDE_Z | the z axis collision with pillars | v2 | yes, first traces |
| MCSIM_WALL_CORRECTION | the server's correction of a bot pushing a block face | v2 | yes, first and later traces |
| MCSIM_SIM_SHIELD_CARRY | at a round's reset the survivor's client keeps its own shield cooldown count and its estimate of a surviving enemy's (the server's count always carries) | | partly: the real server kept the cooldown across every round end in the later traces, the tools play one round an arena so they read the same with and without the flag |
| MCSIM_TRACKER_DIRTY | a mob's position sent at once on a data change or a knock | | neutral on the zombie traces |
| MCSIM_TRACKER_HOLD | a client keeps the newest mob position it was sent (one connection keeps the packets in order), so an early send never makes its view step back a tick | | not in v2, within noise on 2 seeds in the last audit |
| MCSIM_GAD_ATTR | Gad's speeds through its movement speed attribute | | neutral on the zombie traces, the recorder's start hides Gad's walk |
| MCSIM_TERRAIN | blocks in 3 dimensions and their collisions, with MCSIM_FALL, MCSIM_FLUIDS, MCSIM_FIRE and MCSIM_BLOCKS inside it | | yes, first traces |
| MCSIM_TERRAIN_ALL | all of the terrain flags plus MCSIM_COLLIDE_Z and MCSIM_WALL_CORRECTION | | yes, first traces |
| MCSIM_UHC_ALL | every UHC flag below with the terrain flags (MCSIM_TERRAIN and the four inside it), and an explicit MCSIM_NAME=0 still wins, so a server with natural regeneration off runs MCSIM_UHC_ALL=1 MCSIM_REGEN=0 | | see the flags below |
| MCSIM_HUNGER | food, saturation and exhaustion from sprinting, jumping, swimming, attacks and hurts, starvation at 0 food | | yes, later traces (the real drain runs a little ahead, 18.5 against 19 saturation after 300 ticks of sprint jumps) |
| MCSIM_REGEN | natural regeneration from a full food bar (needs MCSIM_HUNGER's food state) | | yes, later traces (it ends at saturation 6 against 5 for real) |
| MCSIM_GAPPLE | golden apples: 32 ticks of eating, 4 food, Regeneration II and Absorption | | yes, later traces |
| MCSIM_POTIONS | drinkable and splash potions of healing, regeneration, swiftness, strength, poison and fire resistance | | yes, later traces, except Strength (no real check yet) and a level splash throw (half a block off) |
| MCSIM_ROD | the fishing rod: the cast, the hook's flight, hooking a player, the pull on the server's copy of the victim's velocity, the rod's damage | | yes for the cast, flight and hook, later traces |
| MCSIM_ROD_CLIENT_PULL | the rod's pull also moves the victim's own client, as a vanilla client would | | no real check |
| MCSIM_PEARL | ender pearls: the throw, the flight, the teleport with its 5 damage, the item cooldown | | yes for level and wall throws, later traces, a throw upwards lands 0.48 blocks off |
| MCSIM_COBWEB | cobwebs: the slow crawl, no jump out, cutting with a sword, water breaking a web, placing webs | | yes, later traces |
| MCSIM_ENCHANTS | the kit's enchantments: the Protection kinds, Sharpness, Knockback, Fire Aspect, Power, Punch and Flame | | by the server's code only |
| MCSIM_DURABILITY | armor and weapon durability with Unbreaking, a broken piece stops counting | | by the server's code only |
| MCSIM_PING | a ping above 1 tick: a per arena baseline drawn each round between the two numbers of MCSIM_PING_TICKS (for example 2,6), plus 0 to MCSIM_PING_JITTER ticks each tick, delays each action and ages the view of the other player | | no real check |

MCSIM_SRV_VELOCITY and MCSIM_CHASER_GOAL are two earlier attempts that moved the simulator away from the real game, kept as a record.

## The side by side tools

Each tool has a simulator side, a real side and a report:

| tool | scripts | simulator side | real side | report |
|---|---|---|---|---|
| zombie fights | combatsim/probes.py and bridge/probes.js | `uv run simreal.py sim --tag v2 --sim-flags sim-v2` | `node bridge/simreal.js --arena 30 --rounds 6` | `uv run simreal.py report --sim sim-v2.npz` |
| player fights and arrows | combatsim/probes_pvp.py and bridge/probes_pvp.js | `uv run simreal_pvp.py sim --tag v2 --sim-flags sim-v2` | `node bridge/simreal_pvp.js --arena 33 --rounds 6` | `uv run simreal_pvp.py report --sim sim-v2.npz` |
| the fishing rod | rod_pull and rod_miss in the player scripts | `uv run simreal_pvp.py sim --tag rod --env MCSIM_ROD=1 --scripts rod_pull rod_miss` | `node bridge/simreal_pvp.js --arena 34 --rounds 2 --scripts rod_pull,rod_miss` | `uv run simreal_pvp.py report --sim sim-rod.npz` |
| terrain | combatsim/probes_terrain.py and bridge/probes_terrain.js | `uv run simterrain.py sim`, with `--settled-start` the bot starts at the resting fall speed of a player on the floor (-0.0784 blocks a tick) like the real side's bot, off by default | `node bridge/simterrain.js --arena 32 --rounds 2` | `uv run simterrain.py report` |
| UHC status effects | combatsim/probes_uhc.py and bridge/probes_uhc.js | `uv run simterrain.py sim --probes uhc --flags UHC_ALL --tag uhc` | `node bridge/simterrain.js --probes uhc --arena 32 --rounds 2` | `uv run simterrain.py report --probes uhc --sim sim-uhc.jsonl` |
| UHC items | combatsim/probes_items.py and bridge/probes_items.js | `uv run simterrain.py sim --probes items --flags UHC_ALL --tag items` | `node bridge/simterrain.js --probes items --arena 33 --rounds 2` | `uv run simterrain.py report --probes items --sim sim-items.jsonl` |

The traces and reports go to traces/zombie, traces/pvp and traces/terrain. `sweep` runs the simulator side once per set of flags and ranks the sets against a real trace, and `--replay` plays back the exact actions of a real trace. `uv run simreal_pvp.py report --drop-carried` leaves out rounds that began while a shield cooldown from the round before still ran on the server, which only older traces have. Each script file has a line for line copy in JavaScript, and the checks hold the two to the same choices.

## Running a probe against a server you own

The real side joins a server as one or two bots and rebuilds an arena there, so run it only on a server you run yourself, in a test world. It needs a Paper 1.21.11 server in offline mode with RCON (the server's remote console) on.

1. In server.properties set online-mode=false, enable-rcon=true, an rcon.port and an rcon.password, then start the server.
2. Copy config.example.json to config.json and fill in the host, port, rcon_port, rcon_password and version. MCSIM_CONFIG can name another file.
3. Install the bot side: `cd bridge && npm install`. The first start patches prismarine-physics with the item use slowdown (bridge/patch-physics.js).
4. Run a real side, for example `node bridge/simreal.js --arena 30 --rounds 6 --out traces/zombie/real.jsonl`. It writes one line per tick and keeps any older trace under a new name.
5. Compare it with a simulator run: `uv run simreal.py sim --tag v2 --sim-flags sim-v2`, then `uv run simreal.py report --sim sim-v2.npz --real traces/zombie/real.jsonl`, or `uv run simreal.py sweep --sets "" "sim-v2" --real traces/zombie/real.jsonl` to rank flag sets in one go.

What the real side does on the server: it whitelists its bots, turns natural regeneration off, turns damage between players on for the player tool, force loads the arena's chunks, fills the arena at x = 64 times the arena number with barrier walls and a new floor (up to y 105, or higher for the falls of the terrain tool), removes zombies, arrows and items within about 45 blocks of its centre, gives its bots gear and effects, and summons the test mobs. The UHC probes also hand out golden apples, potions, pearls, a rod and cobwebs, and heal the bot to full before each round. Pick an arena number that nothing else in the world uses.

bridge/realbot.js holds the two fixes mineflayer 4.39 needs on a 1.21.11 server: the velocity packet already carries blocks a tick, and the sprint toggle needs the action ids of 1.21.6 and later (bridge/sprint_fix.js). bridge/probe_client.js turns the 11 number actions into the bot's keys, look, slot, swing and item use the same way the simulator decodes them.

## License

MIT, see [LICENSE](../../LICENSE).
