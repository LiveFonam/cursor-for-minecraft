# Live demo walkthrough

This is the full show, in one world, on a real Minecraft server. You start in your own small base with the agent in front of you. You ask it for a diamond pickaxe in plain English. It walks off to do the job while you watch as a spectator. Then it comes back and hands you the pickaxe.

```mermaid
flowchart LR
    A["!reset or !chest<br/>You and the agent in your base"] --> B["Type: make me a diamond pickaxe"]
    B --> C["The agent leaves through the iron door<br/>You stay and become a spectator"]
    C --> D["Wood, stone, food, mobs,<br/>iron, diamonds"]
    D --> E["The agent comes back<br/>and hands you the pickaxe"]
    E --> F["!1v1<br/>The agent fights you where you stand"]
```

## The corner display

`bridge/danger_sensing_agents/demo/corner_display.js` keeps a small text file up to date with the agent's health, food, distance from the base, time gone on the job, model calls and cost, ready and raw food, building blocks, tools with durability, and other items. Point an on-screen overlay at that file.

```sh
DEMO_PLAYER=<your Minecraft name> \
DEMO_HUD_FILE=<text file> \
DEMO_JOB_LOG=<the demo's log> \
node bridge/danger_sensing_agents/demo/corner_display.js
```

## Start it

You need the agents server from [the setup guide](danger-sensing-agents-setup.md), running on this machine. Plain English needs an Anthropic API (application programming interface) key, which `./set-key.sh` saves on this computer. Every `!` command except `!design` works without one.

```sh
DEMO_PLAYER=<your Minecraft name> \
node bridge/danger_sensing_agents/demo/run.js
```

Join the server. When the log says the demo is ready, type `!reset` in chat.

The 1 versus 1 (1v1) fight uses the best aggressive fighter by default. For the plain fighter, add `DEMO_DUEL=plain` and `DEMO_FIGHTER_RUN=<folder of a trained fighter>`.

The demo runs 1 agent. The world and gathering agents have only ever been tested 1 at a time. Their networks are small, so in theory you could run a whole army of them, but that is untested.

## The walkthrough

### 1. Start in your base

Type `!reset`. You stand in first person inside a small base. It has a bed, a chest, a furnace and cobblestone walls. The way in is an iron door in the south wall, with a lever on each side. The agent stands in front of you, facing you.

You can flip either lever yourself. The door stays open while either lever is on.

The agent starts with very little:

- A stone axe
- A shield
- 16 bread
- No armor

### 2. Ask for something in plain English

Type this in normal chat, with no command:

```text
make me a diamond pickaxe
```

Claude Haiku only reads your words and turns them into one request. A script plans every step from there. If your request is too vague, the agent asks what you mean. If it can't be done, the agent says so.

### 3. Watch it work

The agent answers and walks to the door. It flips its lever, walks through and flips the lever back to close the door behind it. It does the same on the way home. If it lands too far from the lever, it leaves the door open and keeps going. If you left the door open, it walks through and leaves it that way. It never breaks the door or the levers.

You stay exactly where you are and become a spectator. Your body keeps standing at your spot, so you can see yourself in the base. Your camera is your own, so you can look around or fly after it.

To see through the agent's eyes during a task, type `!pov` or `!follow`, or say something like `lemme see your pov`. To fly free again, type `!spec` or `!unfollow`, or say `back to spectator`.

If the agent dies during a task, you keep flying free. If you asked for its view with `!pov`, your camera moves to its new body.

Haste is off unless you ask for it. `!haste` switches it, and `!haste on` or `!haste off` sets it. You can also say `use haste` or `mine faster`. Once on, it stays on through tasks, deaths and resets until you turn it off.

Watch for these along the way:

- **Tools:** it chops wood with the axe. The wooden pickaxe only digs 3 cobblestone, then it makes a stone pickaxe. Dirt is dug by hand or with a shovel, so the pickaxe doesn't wear out.
- **Food:** it kills close animals on the way, before it gets hungry. It eats ready food like bread first and cooks raw meat in a furnace with coal or wood.
- **Torches:** it makes a small stock from spare coal and places only a few.
- **Fights:** zombies, skeletons, endermen and creepers switch it to the trained mob network when its weights are installed, and to scripted melee otherwise.
- **Lava:** it won't break a block that is holding lava back, its paths stay clear of lava, and it swims to the nearest bank if it falls in.
- **Mobs that can't reach it:** it ignores a mob with no walking route to it, like one sealed in a cave under its floor, and keeps digging. The mob counts again once a route opens. Endermen, flying mobs, skeletons with a clear shot and anything that hits it always count.
- **Tunnels:** it remembers the tunnels it dug and walks back through them on the next ore trip.
- **Ores:** it only knows about ore it can actually see, with no seeing through walls.
- **Dropped ore:** it keeps track of every ore it breaks and goes back for the drop, even after a fight.
- **Easy iron:** when it mines iron for a plan and sees more right in front of it, it takes that too, up to 12 for the job. It walks a step or two at most for it, and never digs or searches for the extra.
- **Diamonds, gold and lapis:** if it spots these on a job that doesn't need them, it leaves them in the ground and marks the spot. It tells you the coordinates once, asks if you want them, and keeps working. Say `get the gold` and it goes for them after the job it is on.

### 4. Show a feature on cue

During a task, a zombie arrives at about 60 seconds and an animal at about 120 seconds. You can also send them yourself:

```text
!mob skeleton
!animal cow
```

### 5. Get your pickaxe

The agent walks back to the base and through the door. Once it arrives, you return to your body's spot in creative mode, even if you flew far away. The standing body disappears. The agent faces you and hands over the pickaxe. The demo checks your inventory and tells you if the item reached you.

### 6. Try the short version

Type `!chest`. This is the same start, but the base chest already holds 3 diamonds, 2 sticks and 4 oak planks. Ask for a diamond pickaxe again. The agent takes what it needs from the chest, crafts the pickaxe and hands it to you. It skips the long pathway.

Plain `!reset` always empties the chest, so the agent does the whole job.

### 7. Fight it yourself

```text
!1v1
```

The agent fights you right where you are, with the best aggressive fighter. There is no arena and nobody is teleported to one.

1. Whatever is running stops, and you stay on your spot. If you were spectating, you land on open ground by the agent.
2. The agent walks away from you, aiming for about 16 blocks, for up to 10 seconds. The fight starts from wherever it got to.
3. You both turn to face each other, and a 3, 2, 1 countdown on a boss bar holds you still. Health points (HP) show under each name.
4. You fight once, for up to 3 minutes. It ends on a death, the time limit or `!stop`. The demo then says the result and restores your health.

Nothing is lost. Keep inventory is on during the fight. You only get the fight gear you are missing, in empty slots, and you keep it afterwards. The agent's whole bag is saved in 2 barrels at the top of the world while it holds the fight kit, then put back. Game modes and rules return to what they were, even if the fighter crashes.

The fighter is not good at chasing anyone, and the open world has no walls, so you can get away from it here by running.

With `DEMO_FIGHT_SERVER` set, the fight is on its own server instead. `!1v1`, or words like `fight me`, `let's fight` or `take me to the fight`, stops whatever is running, puts you back at your spot, and sends you to [the 1v1 server](#a-match-in-its-own-world) with the game's `transfer` command. Type `!back` there to come back.

To watch the fighter think, see [the live neuron screen](#the-live-neuron-screen).

### 8. Run it again

`!reset` rebuilds the base for another go. `!stop` stops whatever is happening and brings you back to the base.

## A match in its own world

This is the arena fight, and the one `./play.sh` runs. One command starts a separate Paper server with its own flat world, which stays up between matches. Type `go` in chat to start a best of 3 (first to 2 wins). A drawn fight gives the point to the fighter. When the match ends, the score resets and the server waits for your next `go`.

You and the best aggressive fighter, shown as `FNNs`, go to a yellow and black 20 by 20 arena in full diamond with an axe, sword, shield, crossbow and bow. Your crossbow starts loaded, and the fighter plays with 0 or 100 ms of added delay, picked at random for each fight. Both of you are in adventure mode, so nothing can be broken or placed. You start 16 blocks apart, and a 3, 2, 1 countdown holds you both still. Each fight lasts up to 3 minutes.

The fighter is not good at chasing anyone. That is why the platform is small and you start on low hunger, 4.5 of 10 bars, so you cannot sprint away for long.

`./play.sh` keeps the arena open. Started by hand, this server adds 1 or 2 mirrored pairs of solid gray pillars to each fight unless you set `DEMO_PILLARS=0`.

These commands work on this server:

| Type this | What happens |
|---|---|
| `!level [early, middle, late, best]` | Chooses the fighter for the next match. Alone, it says the current one |
| `!stats` | Your last match: damage dealt and taken, hits, crits, shield disables, arrow hits, time the fighter held its axe and average distance |
| `!rematch` | Starts another match once one has been played |

Before the first run:

1. Put a Paper 1.21.11 jar at `runs/one-v-one/paper.jar`, or set `ONE_V_ONE_PAPER` to its path. You need Java 21, and `ONE_V_ONE_JAVA` can point to it.
2. Read the [Minecraft EULA](https://aka.ms/MinecraftEULA). If you agree, create `runs/one-v-one/eula.txt` with the line `eula=true`. The command never accepts it for you. Without that line it stops and tells you what to do.

Then start it:

```sh
DEMO_PLAYER=<your Minecraft name> \
node bridge/danger_sensing_agents/demo/one_v_one.js
```

Join `localhost:25570` when the log asks you to, or come over from the walkthrough with `!1v1`. The console uses port 25571. `ONE_V_ONE_PORT` and `ONE_V_ONE_CONSOLE_PORT` change them. The server only accepts connections from this machine, and everything it writes stays in `runs/one-v-one`, which git ignores. Press Ctrl-C to stop early. Only the server process this run started is stopped.

To run it back to back with the walkthrough, start both and link them with the addresses your game connects to:

- `DEMO_FIGHT_SERVER=<host:port>` on the walkthrough points at this server. `!1v1` then sends you here.
- `ONE_V_ONE_RETURN=<host:port>` here points at the walkthrough's server. `!back`, or `back to the base`, then sends you back. It only works between matches, never during a fight.
- This server accepts transfers on its own. The walkthrough's server needs `accepts-transfers=true` in its `server.properties` for the way back.

## The live neuron screen

While a fight runs, in either version, open <http://127.0.0.1:8770>. The page keeps trying to reconnect between fights, so you can leave it open.

It has 4 columns: the input groups, 40 neurons from layer 1, 40 from layer 2, and the decisions with the choice each one picked. The plain fighter shows 32 neurons per layer. A brighter blue node is more active. Lines are the strongest connections at this moment, blue when they excite and red when they inhibit, and thicker lines are stronger. Hover over anything to read its name, live value, what it is high and low on, what it reads and what it pushes.

With the plain fighter, neurons are grouped into named clusters, such as crits and jumps, shields, crossbow and the sprint jump crit range. The names are labels for what each group was measured tracking, and they only appear on the exact network they were measured on. Otherwise the page says so and shows `Neuron <id>`, with the live connections but no made-up meaning.

The fight never waits for the page. Set `DEMO_NEURONS_PORT` to use another port, or to 0 for no screen.

## Commands

| Type this | What happens |
|---|---|
| Plain words | A task for the agent, like `make me a diamond pickaxe` |
| `!reset` or `!start` | Your base with an empty chest and the agent's starting kit |
| `!chest` | The same, with the chest stocked for a diamond pickaxe |
| `!pov` or `!follow` | During a task, shows you the agent's view |
| `!spec` or `!unfollow` | Lets go of the agent so you can fly free |
| `lemme see your pov`, `back to spectator` | The same camera moves in plain words |
| `!haste` | Switches Haste on or off for the agent |
| `!haste on`, `!haste off` | Sets Haste on or off |
| `use haste`, `mine faster` | Turns Haste on in plain words |
| `!mob [zombie, skeleton, enderman, creeper]` | Sends a mob at the agent |
| `!animal [cow, pig, sheep, chicken]` | Puts an animal next to the agent |
| `!1v1` | The agent walks about 16 blocks away and fights you once where you stand, with the best aggressive fighter. With `DEMO_FIGHT_SERVER` set, it sends you to the 1v1 server |
| `fight me`, `let's fight`, `take me to the fight` | The same as `!1v1`, only when `DEMO_FIGHT_SERVER` is set |
| `!back` or `back to the base` | On the 1v1 server, between matches: back to the walkthrough, when `ONE_V_ONE_RETURN` is set |
| `!stance [kill, defend, defendall, mobs, passive]` | Sets what the agent fights on its own (default `defend`) |
| `!spare [player]`, `!unspare [player]` | Puts a player on the friend list, or takes them off. `!spare` alone lists them |
| `!escort <player>` or `!escort off` | Follows 1 player and protects them |
| `!patrol [radius]` | Walks around this spot, fighting by the stance |
| `!retreat <health>` or `!retreat off` | Backs off from a fight at or below that health (1 to 19) |
| `!goto <x> <y> <z>` | Walks to those coordinates |
| `!sethome`, `!home` | Remembers where it stands as home, or walks back there |
| `!bag` | Says what it carries |
| `!giveme <item> [count]` | Hands you an item from its bag |
| `!equip <item>` | Holds an item, or wears it if it is armor |
| `!drop <item> [count]` | Drops an item |
| `!store [item]` | Puts an item, or everything but its tools, armor and food, in a chest nearby |
| `!take <item> [count]` | Takes an item from a chest nearby |
| `!light [radius]` | Places the torches it carries around the area |
| `!nightvision [on, off]` | Gives the agent Night Vision, or takes it away |
| `!stop` | Stops everything and brings you back to the base |
| `!help` | Lists the commands |

Only the player named in `DEMO_PLAYER` can run these.

## Mobs in the demo

The demo keeps the 4 hostile mobs the network trained against: zombie, skeleton, enderman and creeper. Every other hostile mob is removed. Animals stay, so the agent can hunt them.

## When the agent dies

Every death adds a line to `runs/demo/deaths.jsonl` with the cause, place, health, food, job, held item, nearby mobs and nearby lava. To count deaths by cause:

```sh
node bridge/danger_sensing_agents/tools/deaths_summary.js runs/demo
```

## Settings

Every setting is listed at the top of `bridge/danger_sensing_agents/demo/settings.js`.
