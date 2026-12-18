# Simulator notes

The simulator models 1 versus 1 Minecraft Java 1.21 combat on a flat walled arena.
It runs 20 game ticks per second and the agent decides every 2 ticks.
All values live in `src/fighter/constants.py`.

Source pages are on the [Minecraft Wiki](https://minecraft.wiki). A value marked
"model choice" was not stated on the pages read. Those values are listed with the
reason for each one, and with the wiki figure they were checked against when there is one.

## Constants from the wiki

| Constant | Value | Source page |
| --- | --- | --- |
| Player width | 0.6 blocks | [Player](https://minecraft.wiki/w/Player) |
| Player height | 1.8 blocks | [Player](https://minecraft.wiki/w/Player) |
| Eye height | 1.62 blocks | [Player](https://minecraft.wiki/w/Player) |
| Max health | 20 HP | [Player](https://minecraft.wiki/w/Player) |
| Attack reach | 3 blocks | [Melee attack](https://minecraft.wiki/w/Melee_attack) |
| Movement speed attribute | 0.1 | [Player](https://minecraft.wiki/w/Player) |
| Walking speed | 4.317 m/s (test target) | [Walking](https://minecraft.wiki/w/Walking) |
| Sprinting speed | 5.612 m/s, 1.3 times walking | [Sprinting](https://minecraft.wiki/w/Sprinting) |
| Sprint jumping speed | 7.127 m/s (test target) | [Sprinting](https://minecraft.wiki/w/Sprinting) |
| Sneaking speed multiplier | 0.3 | [Attribute](https://minecraft.wiki/w/Attribute) |
| Sneaking speed | about 1.3 m/s (test target) | [Sneaking](https://minecraft.wiki/w/Sneaking) |
| Gravity | 0.08 blocks per tick squared | [Entity](https://minecraft.wiki/w/Entity) |
| Vertical drag | 0.98 | [Entity](https://minecraft.wiki/w/Entity) |
| Horizontal air drag | 0.91 | [Entity](https://minecraft.wiki/w/Entity) |
| Ground friction | 0.6, so ground drag is 0.546 | [Entity](https://minecraft.wiki/w/Entity) |
| Terminal fall speed | 3.92 blocks per tick (test target) | [Entity](https://minecraft.wiki/w/Entity) |
| Jump strength | 0.42 blocks per tick | [Attribute](https://minecraft.wiki/w/Attribute) |
| Jump height | 1.2522 blocks (test target) | [Jumping](https://minecraft.wiki/w/Jumping) |
| Attack cooldown length | 20 / attack speed ticks | [Damage](https://minecraft.wiki/w/Damage) |
| Cooldown damage multiplier | 0.2 + ((t + 0.5) / T)^2 * 0.8, clamped to 0.2 to 1 | [Damage](https://minecraft.wiki/w/Damage) |
| Charge needed for crit and sprint hit | charge above 0.9, a damage multiplier of 84.8% | [Damage](https://minecraft.wiki/w/Damage) |
| Critical multiplier | 1.5 | [Damage](https://minecraft.wiki/w/Damage) |
| Hurt window | 10 ticks | [Damage](https://minecraft.wiki/w/Damage) |
| Knockback halves target speed | 0.5 | [Melee attack](https://minecraft.wiki/w/Melee_attack) |
| Vertical knockback cap | 0.4 blocks per tick | [Melee attack](https://minecraft.wiki/w/Melee_attack) |
| Attacker slowdown after a sprint hit | 0.6 | [Melee attack](https://minecraft.wiki/w/Melee_attack) |
| Armor formula | damage * (1 - min(20, max(a / 5, a - 4 * damage / (min(t, 20) + 8))) / 25) | [Armor](https://minecraft.wiki/w/Armor) |
| Iron armor set | 15 armor, 0 toughness | [Armor](https://minecraft.wiki/w/Armor) |
| Diamond armor set | 20 armor, 8 toughness | [Armor](https://minecraft.wiki/w/Armor) |
| Netherite armor set | 20 armor, 12 toughness | [Armor](https://minecraft.wiki/w/Armor) |
| Diamond sword | 7 damage, 1.6 attack speed | [Sword](https://minecraft.wiki/w/Sword) |
| Diamond axe | 9 damage, 1.0 attack speed | [Axe](https://minecraft.wiki/w/Axe) |
| Empty hand attack speed | 4 | [Attribute](https://minecraft.wiki/w/Attribute) |
| Shield raise delay | blocks from the 5th tick after the press, or from the 4th in 35% of raises (see Model choices) | [Shield](https://minecraft.wiki/w/Shield) |
| Shield arc | the half circle in front, pitch ignored | [Shield](https://minecraft.wiki/w/Shield) |
| Axe disables shield | 100 ticks | [Shield](https://minecraft.wiki/w/Shield) |
| Arrow gravity | 0.05 blocks per tick squared | [Arrow](https://minecraft.wiki/w/Arrow) |
| Arrow drag | 0.99 | [Arrow](https://minecraft.wiki/w/Arrow) |
| Arrow terminal speed | 5.00 blocks per tick (test target) | [Entity](https://minecraft.wiki/w/Entity) |
| Arrow base damage | 2 times speed, rounded up | [Arrow](https://minecraft.wiki/w/Arrow) |
| Arrow hitbox | 0.5 blocks | [Arrow](https://minecraft.wiki/w/Arrow) |
| Bow full speed | 3 blocks per tick | [Arrow](https://minecraft.wiki/w/Arrow) |
| Bow critical draw | 20 ticks | [Bow](https://minecraft.wiki/w/Bow) |
| Bow minimum draw | 3 ticks, a shorter release fires nothing and spends nothing | Recorded server shots |
| Crossbow arrow speed | 3.15 blocks per tick | [Arrow](https://minecraft.wiki/w/Arrow) |
| Crossbow load time | 25 ticks | [Crossbow](https://minecraft.wiki/w/Crossbow) |

## Model choices

| Value | Choice | Reason |
| --- | --- | --- |
| Base knockback speed | 0.4 along the line from attacker to victim | From rest on the ground this launches at 0.4 and 0.3608. |
| Sprint knockback bonus | a second knockback call of 0.5 along the attacker's view | From rest on the ground the two calls launch at 0.7 and 0.4. |
| Air acceleration | 0.02, or 0.026 while sprinting | Checked against the wiki sprint jump speed of 7.127 m/s, within 2%. |
| Sprint jump boost | 0.2 blocks per tick along the view | Checked against the same 7.127 m/s figure. |
| Bow speed curve | 3 * min((f^2 + 2f) / 3, 1), f = ticks / 20 | Reproduces the 1 HP, 5 HP and 6 HP draw tiers at 2, 16 and 18 ticks. |
| Critical arrow bonus | random whole number from 0 up to floor(base / 2) + 1 | The wiki text was hard to read here. This gives the 7 to 11 HP crossbow range. |
| Hit charge for crits | charge must be above 0.9 | Matches the 84.8% damage multiplier on the wiki. |
| Diagonal movement | input is scaled to length 1 | Not stated on the pages read. |
| Item use slowdown | input times 0.2 | Gives 0.863 m/s while a shield, bow or crossbow is in use. |
| Shield raise phase | each raise blocks from the 5th tick after the press, or from the 4th with chance 0.35 (`SimConfig.shield_fast_raise`, `constants.SHIELD_FAST_RAISE_CHANCE`) | The server blocks once it has run 5 of its own ticks between the raise packet and the hit packet. Two clients' packets reach it on timers with their own phase and jitter, so counted in client ticks the delay was 4 in 6 of 17 real runs and 5 in 11 (physics bench, Paper and the vanilla server jar alike). Tick parity plays no part. Earlier recordings (tests/data/recorded_combat.json) gave 5 in 5 of 5 runs and replay with the chance at 0. What a player sees of a shield (the observation) keeps the fixed count. |
| Knockback delivery | each melee hit's velocity first moves the victim 0, 1 or 2 ticks after the hit, drawn with shares 0.55, 0.34 and 0.11 (`constants.KNOCKBACK_DELAY_SPLIT`, `MoveConfig.knockback_timing="drawn"`, the default). `knockback_timing="fixed"` gives the old rule, 0 ticks for a vanilla client and 1 for mineflayer (`constants.MINEFLAYER_KNOCKBACK_DELAY`), and `knockback_delay` fixes it outright | When the packet moves the victim depends on the server's load and the clients' timers, not on the client. 133 real melee hits on a still victim, read directly (physics bench): 73 at 0, 45 at 1, 15 at 2. The victim's flight after it lands matches the simulator's to 0.0001 blocks on Paper and on the vanilla server jar. Projectile and mob hits land with no further delay under the drawn timing, as the vanilla client had them. Measured (c4m-fidelity): an arrow's knockback first moved the still victim 1, 2, 1, 1, 2, 2 server ticks after the hit on Paper 1.21.11 and 1, 1, 1, 1, 1, 2 on the vanilla server (standing melee 1, 0, 1, 1, 0, 1 and 1, 1, 1, 1, 2, 1). The drawn timing lands every projectile hit 1 tick after it, which is early by 0.33 ticks on average. `knockback_timing="tracked"` (opt in, or `FIGHTER_KB_TIMING=tracked`) lands projectile and mob hits 2 or 3 ticks after the hit with shares 0.8125 and 0.1875 (`constants.KNOCKBACK_PROJECTILE_SPLIT`). Measured (c4m-fidelity kbsplit, 96 arrows at 5 to 14 blocks on a still mineflayer victim, Paper 1.21.11): the victim's move reached the server 2 ticks after the hit 78 times and 3 ticks 18 times, the hit's tick read from the arrow's own rows (an arrow hits in the entity tick, the fidlog row prints before it, so the hurt shows one row later). The vanilla server jar: 59, 36, 1 at 2, 3, 4. The 6 hit numbers above compared the hurt row without that shift. The first tracked rule (the melee draw on top, 1, 2 or 3 ticks) was replaced by this one. |
| Client per seat | `client_model` takes one name or a pair, seat 0 then seat 1. The default is ("mineflayer", "vanilla") (`movement.DEFAULT_CLIENT_MODEL`): seat 0 is our bot, a mineflayer client live, seat 1 a person on the vanilla client. "vanilla" gives the old default | Each seat moves, sprints, swims, collides, takes knockback and slows after its own hits by its own client's rules. The world's items, mobs and the server's copy of a player use the vanilla rules in a mixed fight. |
| Sprint restart | a held key keeps the body running after a sprint hit, and the next sprint hit needs a new press | The server clears its sprint flag on the hit and sets it again only when the client starts a new sprint. Each later charged hit still slows the running client by 0.6, with no sprint knockback. `MoveConfig.sprint_restart` turns the running part off. |
| Knockback inside the hurt window | only the hit that opens the window pushes | Matches recorded hits at every gap from 1 to 12 ticks. |
| Player collision | overlapping boxes push apart by 0.05, scaled by the larger axis offset, only for vanilla seats | Applied after drag. Each client pushes only its own player and mineflayer never does (a mineflayer bot walked straight through a still mineflayer bot). |
| Arrow launch | the unit look plus the spread below, times the draw speed, plus the shooter movement below | Vanilla's Projectile.getMovementToShoot and shootFromRotation. The physics bench read 3.016 to 3.024 blocks a tick for 3 real full draws, the simulator 2.950 to 3.051 over 400 shots, mean 3.000. |
| Arrow launch point | feet plus eye height minus 0.1 | Matches recorded server shots. |
| Arrow launch spread | each axis of the unit look gains 0.0172275 * (U1 - U2) before scaling by speed | Matches the spread of recorded server shots. |
| Shooter movement in a launch | a bow adds the shooter's x and z speed, and y speed when airborne. A crossbow adds nothing | Matches recorded shots from walking, strafing, sprinting and jumping shooters. |
| Ammunition | 6 arrows shared by both weapons. A bow pays when it fires, a crossbow when it finishes loading | Drills use a large quiver so that they measure aim and timing. |
| Arrows in flight | 6 per side, a new shot replaces that side's oldest | Keeps the batch arrays a fixed size. |
| Hit margin | the target box grows by (age - 2) / 20 on each side, at most 0.3 | Recorded blocked arrows stop on the bare box at age 2. Larger ages are not separated by the recordings. |
| Segment entry | a segment that starts inside a box does not hit it | Recorded blocked arrows fly out of the grown box without a second hit. |
| Blocked or undamaging hit | the arrow stays at the contact point and continues with velocity times -0.1 | Matches recorded blocked arrows. |
| Blocked hit on the player | the hurt window applies and remembered damage stays 0, the knockback reaches only the server's copy | The server never marks a fully blocked player hurt, so no velocity packet goes out (0 of 19 blocked arrows moved the player on Paper 1.21.11). |
| Landing | the arrow stops at the contact point minus 0.05 times the sign of each velocity axis | Matches 103 recorded landings. |
| Arrows in the ground | 24 per arena, the oldest is replaced, removed after 1200 ticks | The limit is a batch size. The lifetime follows the wiki. |
| Shake before pickup | 7 ticks | Matches recorded pickups. |
| Pickup box | 1.55 sideways, from 1.0 below the feet to 0.5 over the head | Recorded pickups succeed at 1.54 and miss at 1.56. |
| Water drag | 0.6 instead of 0.99 | From the wiki. Applies only with a world object. |
| Block contact | the first collision box on the arrow segment. With no world object, the arena floor and walls | Torches, fire and cobwebs have no collision box and do not stop arrows. |

## Combat rules

`src/fighter/combat.py` and `src/fighter/items.py` hold these rules. `tests/test_recorded_combat.py`
replays real server recordings stored in `tests/data/recorded_combat.json`.

| Rule | Value |
| --- | --- |
| Knockback push | x and z halve, then add strength along the push. On the ground y becomes min(0.4, y / 2 + strength) |
| Melee knockback | 0.4 from attacker to victim, then a push along the attacker view of 0.5 for a sprint hit plus the Knockback enchantment strength |
| Server velocity | Each player has a server copy that knockback starts from. A player hit restores it afterward |
| Server copy lift-off | With the vanilla client on every profile, a key jump from standing reaches the copy 2 ticks later, and a knockback lift or a jump right after landing reaches it after 1 tick. The copy takes 0.42 with no gravity step on that tick. It lands when the previous client height plus its vertical speed reaches the ground, which `surface` and `full` find with a downward collision query |
| Sprint and items | On both clients a running sprint continues through item use, and item use blocks a new sprint start (the live bot's bridge copies the vanilla rule, measured with mineflayer) |
| Sprint in water | Starting a sprint needs the eye under water on the previous tick. A swimmer keeps sprinting against a wall and its vertical speed is pulled toward its look |
| Crossbow reload | After a shot, loading can start 4 ticks later, with the key held or pressed again |
| Sprint and food | With hunger on, the vanilla client needs more than 6 food to sprint |
| Sneak timing | Box and eye height change with the key. The vanilla slowdown starts one tick later |
| Blocked hit | Pulls the server copy 0.5 toward the attacker, pushes it 0.4 away, and opens the hurt window with stored damage 0 |
| Shield durability | 1 + floor(damage) for a blocked hit of 3 or more, out of 336 |
| Crit | Charge above 0.9, fall distance above 0, off the ground, not sprinting, not in water or a web |
| Damage order | Weapon and Strength, charge, crit, Sharpness, hurt window, armor, Protection, absorption, health |
| Protection | 4% a point, at most 20 points |
| Thrown pearl and potion | Start 0.1 under the eye and first move on the next tick. Each tick applies gravity, then drag, then moves. The launch follows shootFromRotation: the look (a potion lifted 20 degrees in height only), normalized, plus an arrow's random spread, times the speed, plus the thrower's last move |
| Fishing rod pull | Reeling in a hooked player changes only the server's copy, the client never moves (18 of 18 reels) |
| Break delay | 5 ticks after a slow break, counted only on ticks spent digging at a block. A block that breaks at once ignores it |
| Shallow current | Below 0.4 blocks of fluid, the push is scaled by the depth |
| Fall damage | floor(distance - 3), ignoring armor |
| Lava | 4 damage through armor, burning for 300 ticks. Fire Protection scales a fire's length by 1 plus the float32 modifiers (-0.15 a level a piece), rounded up |
| Fire block | 1 damage, burning for 160 ticks once the fire count reaches 0 |
| Burning | 1 damage whenever the fire count is divisible by 20, ignoring armor. The fire tick runs before the blocks a body is in, so a burning body that enters water takes that tick's damage first. A body that is not on fire and did not just catch fire rests at -20 |
| Hunger | Food 20, saturation 5, spent 1 for every 4 exhaustion. A move costs its length in whole centimetres times 0.1 a block when sprinting on the ground, 0.01 in water, nothing in the air. Leaving the ground upward costs 0.2 sprinting, else 0.05. Float32 rates |
| Golden apple | 32 ticks, food 4, saturation 9.6, Regeneration II for 100 ticks, Absorption I for 2400 ticks. An eaten or drunk effect first ticks on the tick after the meal |

Item use goes through `Sim.items.input`, an array of item codes that defaults to no item.
Items that change blocks call the world API and do nothing when the simulator has no world.

## World rules

| Rule | Value |
| --- | --- |
| Random ticks | 3 per 16 block cube section each game tick, only in sections holding leaves, grass or lava. `WorldConfig.random_ticks` turns them off |
| Leaf decay | Natural leaves more than 6 steps through leaves from a log are removed on a random tick and roll their drops. Placed leaves stay |
| Grass | Turns to dirt under an opaque block, a full bottom face or full water. Spreads to dirt 1 sideways, 3 down to 1 up, when that dirt has open sky. Open sky stands in for light, which is not modeled |
| Lava and fire | On a random tick, lava lights air beside a flammable block up to 2 layers up, or the top of a flammable block beside it. The chances follow the wiki description and are not measured |
| Stacks | 64 items in a stack, 36 stacks carried of one kind. What does not fit stays on the ground |
| Item merging | Every 40 ticks of an item's age, items of one kind within 0.5 sideways and 0.25 up or down join, up to 64 |
| Items and heat | An item in a fire block lasts 5 ticks. Lava removes it at once |
| Falling blocks | Wait 2 ticks, ignore fluids, and become an item after 600 ticks, or 100 at the bottom layer |
| Fortune | Ores multiply by 1 plus a bonus. Redstone adds up to the level. Gravel and leaves use the wiki chance tables |
| Silk Touch and shears | Silk Touch drops the block itself. Shears keep leaves and cobwebs. Neither gives experience |
| Experience | Coal 0 to 2, redstone 1 to 5, lapis 2 to 5, diamond 3 to 7. Raw metal ores give none |
| Held tools | `Items.give_tool` holds a tool that digs in place of the weapon until it breaks. A held axe cuts at its own tier |
| Bucket rays | A bucket ray that starts inside a block's outline (the eye in a cobweb) hits that block on the face opposite the look's main axis, so water goes above or behind the head and an empty bucket scoops nothing. The pickup ray meets a source as its 8/9 high fluid shape (the whole cell under the same fluid), 4.5 blocks from the eye, and passes flowing fluid. Measured on Paper and vanilla 1.21.11 (c4m-fidelity, 31 and 34) |
| Fluid flow down | A fluid never flows down into its own kind, so a source over its own fluid spreads to the sides (WaterFluid and LavaFluid canBeReplacedWith). Flowing water washes a cobweb away and drops 1 string (measured) |

## Tick order

Each tick runs these steps.

1. Run the world when there is one: block ticks, fluid ticks, random ticks, then falling blocks and items. Inside each queue, ticks run in the order they were scheduled.
2. Rotate the view.
3. Switch weapons. A switch resets the attack cooldown and cancels item use.
4. Update shields, bow draw and crossbow loading. Fire arrows.
5. Run held items and thrown objects. Block actions run one body after the other, with the first body chosen at random.
6. Resolve melee on the first tick of each decision. The second click of a double click lands on the next tick. A player holding up an item cannot swing.
7. Move players through `movement.py`. Horizontal order is acceleration, position, drag. Vertical order is position, gravity, drag. A body at rest holds a vertical velocity of -0.0784.
8. Update the server velocity copy, fall distance, hazards, hunger and effects.
9. Collect dropped items in reach.
10. Move arrows. The order is contact test, position, drag, gravity, which gives the wiki terminal speed of 5.00. Arrows in the ground age and can be picked up.
11. Advance timers.
12. On the last tick of a decision, update what each body has seen. Observations and masks read only that memory.

## World profiles

`SimConfig.profile` selects `arena` (a flat fight with no world object), `surface` (gentle terrain and light forest) or `full` (terrain, caves, ores and fluids). `client_model` goes to both the bodies and the world, and ("mineflayer", "vanilla") is the default. A pair of models gives each seat its own client, and the world then takes each body's model in its collision and current calls. A mineflayer body senses water and lava by its own client's rule (the world's fluid code 3): any water cell its box (raised 0.4) reaches counts whatever the surface height, with the full current, and a lava cell counts inside the box narrowed by 0.1 (prismarine-physics, measured against mineflayer on Paper 1.21.11).

The attack charge phase is opt in (`SimConfig.charge_phase` or `FIGHTER_CHARGE_PHASE=1`): each melee hit counts its charge one tick less or more with shares 0.167, 0.598, 0.235 (`constants.CHARGE_PHASE_SPLIT`, 132 real hits k = 2 to 12 client ticks after a swing on Paper and the vanilla server). The GPU leaves those decisions to the CPU.

## Inputs and sight

| Rule | Value |
| --- | --- |
| Block rays | 26 rays from the eye, turned with the body's yaw: 8 directions at 55 degrees down, 20 degrees down and level, then straight up and down. Range 8 |
| Ray answers | A ray stops at a remembered solid block, lava, fire or an unknown cell. Water is reported at its surface and does not stop it |
| `arena` rays | Computed from the floor and walls, equal to the kernel on a flat walled world |
| Enemy sight | Lines from the eye to the head, chest and feet. Inside the 110 by 70 degree view a line stops at the first opaque block. Outside it only remembered opaque blocks stop the line |
| Hidden enemy | Aim errors, distances, height, speed and lead slots use the last seen position and motion |
| Masks | Read inventory, body state and the last known enemy position |

## Not modeled

Sweep attacks, light levels, and the Resistance, Slowness, Weakness and Harming effects. Digging and held items are simulator inputs that default to off, because the shared action heads have no choice for them.
