# Cursor for Minecraft

AI agents that play Minecraft with you and against you.

## Play it in your own world

The trained axe fighters come as a Fabric mod. It works the same on Windows, macOS and Linux, in single player or on a server, and it needs no Python, no Node and no account. The fighters' networks are inside the mod's jar, so the jar and Fabric API are all you add.

1. Install the Fabric Loader for Minecraft Java Edition 1.21.11 with the [official Fabric installer](https://fabricmc.net/use/installer/). On Windows, take the `.exe`. On macOS and Linux, take the universal `.jar`. Choose Client, Minecraft version 1.21.11 and the latest loader, then Install. For Minecraft 26.4, choose 26.4 instead.
2. Download [Fabric API](https://modrinth.com/mod/fabric-api) for the same Minecraft version. The mod was tested with Fabric API 0.141.7+1.21.11 and 0.169.4+26.4, and newer builds for that version should work too.
3. Download the mod from the [release page](../../releases/tag/weights-v1): `fighting-neural-networks-0.1.0+mc1.21.11.jar` for 1.21.11, or `fighting-neural-networks-0.1.0+mc26.4.jar` for 26.4.
4. Put both jars in your `mods` folder, and make the folder if it is not there yet.
   - Windows: `%APPDATA%\.minecraft\mods` (paste it in the File Explorer address bar or in Win+R)
   - macOS: `~/Library/Application Support/minecraft/mods`
   - Linux: `~/.minecraft/mods`
5. Open the Minecraft Launcher, pick the `fabric-loader-1.21.11` profile (or the 26.4 one) and press Play.
6. Make a world with Allow Cheats on, or open your world to LAN with cheats on, and try these in chat.

| Command | What it does |
|---|---|
| `/fnn duel hard bestof 3 arena` | A best of 3 against the hardest fighter in a 31 by 31 arena, and every block is put back afterwards. `easy` and `medium` are the other levels |
| `/fnn duel stop` | Ends the duel and gives your things back |
| `/fnn join` | A fighter joins at your side as a player, in the tab list, and comes back every time you join. Add `npc` to have it join without the tab list and join message |
| `/fnn join Ally hard defensive npc` | The same with a name, a level and a stance of your choice |
| `/fnn leave all` | The joined fighters leave and are forgotten |
| `/fnn summon medium aggressive 2` | 2 bodyguards that fight hostile mobs and what you attack |
| `/fnn levels`, `/fnn help` | The 3 fighters, and every command |

On a server, put both jars in the `mods` folder of a Fabric server for the same version (the Fabric installer has a Server tab) and restart it. Players need nothing installed. Duels, bodyguards and orders are for operators by default, so give them `/op <name>`, or change `who_can_play` in `config/fnn.properties`. Every command and setting is in the [mod's README](mods/fabric/README.md).

## Play against the bot

This is the best of 3 against the UHC (Ultra Hardcore) fighter on a small server of its own. You need Minecraft Java Edition 1.21.11, Node 22 or newer, Java 21 or newer and Python 3.

```sh
git clone https://github.com/LiveFonam/cursor-for-minecraft
cd cursor-for-minecraft
```

Without git, use Code, then Download ZIP on this page, unzip it and open that folder in a terminal. Then start it.

On Windows, in Command Prompt or PowerShell, with no WSL needed:

```bat
.\play.bat <your Minecraft name>
```

`play.bat` runs `play.ps1`, and `powershell -ExecutionPolicy Bypass -File play.ps1 <your Minecraft name>` does the same. If no Java 21 is installed, it uses the Java that the Minecraft Launcher installs.

On macOS or Linux:

```sh
./play.sh <your Minecraft name>
```

The first run installs what it needs inside this folder, downloads a Paper server and asks you to accept the [Minecraft End User License Agreement (EULA)](https://aka.ms/MinecraftEULA). When it is ready, open Minecraft 1.21.11, choose Multiplayer, then Direct Connection, and join `localhost:25570`. Type `go` in chat to start a best of 3. Type `go` again for a rematch, and press Ctrl-C in the terminal to stop.

On macOS and Linux, <http://127.0.0.1:8770> shows the fighter's neurons live while you fight. That page is not on Windows yet, and the fight there is the same.

To fight an earlier version from its training, add `early`, `middle` or `late` to the command. See [the training stages](weights/training_stages/README.md).

The best fighter is strong and still beatable. An avid Minecraft player beat it in a best of 3 after about 30 attempts, and its creator did after about 100, so it can be used as a training partner for skilled players.

The fighter is not good at chasing anyone. That is why this 1 versus 1 (1v1) uses a small 20 by 20 platform and starts you on low hunger, 4.5 of 10 bars, so you cannot sprint away for long.

On this server, type `!level [early|middle|late|best]` to choose the fighter for the next match, `!stats` to see your last match and `!rematch` to play again.

The [live demo walkthrough](docs/demo-walkthrough.md) has its own `!1v1`, with no arena. The agent walks about 16 blocks away and fights you where you stand, and your items and the agent's are kept.

## Benchmark

Arena Bench ([docs/arena-bench.html](docs/arena-bench.html), open it on this repository's GitHub Pages site to see the charts) shows our best UHC and axe bots against every public PvP bot from GitHub, as decided win rates on real servers, and our simulator against 11 public simulators for speed and physics accuracy.

## Download

Every trained fighter we have kept, for UHC and for the axe duel, from the best to the weak early ones and the human versions, plus the built Fabric mod for Minecraft 1.21.11 and 26.4, is on the [release page](../../releases/tag/weights-v1). One zip per fighter, each with its weights, its results and how to load it. [WEIGHTS.md](WEIGHTS.md) lists them all with what each one beats.

## How the agents work

This is the "Cursor for Minecraft" idea. You say what you want in chat, and the language model does the smallest part of the job.

```text
your chat message                         a typed ! command
        |                                         |
        v                                         |
Claude Haiku writes 1 request                     |
        |                                         |
        +--------------------+--------------------+
                             v
                 the same command parser
                             |
                             v
         scripts and trained networks do the work
```

Claude Haiku turns a message into 1 JSON (JavaScript Object Notation) object with 1 of 4 answers: a goal, a command, a short question when the message is vague, or the reason it is impossible. It never plans, never sees the world and never controls the bot.

- **What it receives:** the chat message, the bot names, the command list and the blueprint names and descriptions. It gets no position, health, inventory, blocks or mobs.
- **What it returns:** 1 JSON object, capped at 1,024 tokens. A line the parser rejects is dropped, so nothing runs.
- **What does the rest:** `goal_plan.js` works out every step. Scripts handle movement, mining, crafting and building. Trained networks and scripted melee handle fighting.

## No API key needed

Every command except `!design` works without an API (application programming interface) key. A key only adds plain English, and a few plain lines like `make me an iron pickaxe` and `gather wood` work without one too. To use your own Anthropic key:

```sh
./set-key.sh
```

It asks for the key with hidden input and saves it in a git-ignored `.env` file. The key stays on this computer. `!design` needs a key because it draws new blueprints with a larger model, Claude Sonnet.

## Agent commands

Type these in Minecraft chat. Put a bot name after the `!` to talk to 1 bot, like `!Agent1 mine iron 10`.

| Command | What it does |
|---|---|
| `!get <item> [count]` | Plans every step to get an item, then hands it to you |
| `!craft <item> [keep]` | Crafts a pickaxe, furnace or crafting table for you, or for itself with `keep` |
| `!gather <wood\|cobblestone\|iron\|diamonds> [count]` | Gathers a raw material into its bag |
| `!mine <block> [count]` | Mines a resource |
| `!give` | Walks to you and drops what it collected |
| `!come`, `!follow`, `!stay` | Walks to you once, keeps following you, or stands still |
| `!kill [radius] [name]` | Attacks every non-friend in range, or only the player or mob named |
| `!guard [radius]` | Holds this spot against hostile mobs and non-friend players |
| `!stance [kill\|defend\|defendall\|mobs\|passive]` | Sets what it fights on its own, see below. Alone it says the current one |
| `!spare [player]`, `!unspare [player]` | Puts a player on the friend list so no agent can hit them, or takes them off. `!spare` alone lists them |
| `!escort <player> \| off` | Follows 1 player and protects them |
| `!patrol [radius]` | Walks around this spot, fighting by the stance, until `!stop` |
| `!retreat <health> \| off` | Backs off from a fight at or below that health (1 to 19) |
| `!goto <x> <y> <z>` | Walks to those coordinates |
| `!sethome`, `!home` | Remembers where it stands as home, or walks back there |
| `!bag` | Says what it carries |
| `!giveme <item> [count]` | Walks to you and hands over an item from its bag |
| `!equip <item>` | Holds an item, or wears it if it is armor |
| `!drop <item> [count]` | Drops an item |
| `!store [item]` | Puts an item, or everything but its tools, armor and food, in a chest nearby |
| `!take <item> [count]` | Takes an item from a chest nearby |
| `!light [radius]` | Places the torches it carries around the area |
| `!nightvision [on\|off]` | Switches Night Vision for every agent |
| `!haste [on\|off]` | Switches Haste for every agent |
| `!build <blueprint> [here \| x y z] [north\|east\|south\|west]` | Builds a blueprint |
| `!farm [wheat\|carrot\|potato] [here]` | Builds a farm where you stand, or tends the nearest one |
| `!expand <build>` | Adds 1 module to a farm or wall the agents built |
| `!explore [radius]` | Scouts around, reports what it finds, then comes back |
| `!design <name> <description>` | Draws a new blueprint from your words (needs a key) |
| `!blueprints` | Lists what it can build |
| `!status`, `!doing`, `!plan`, `!danger` | Says its state, its task, the steps left, or the dangers it sees |
| `!human off\|light\|full` | Sets how human its mining looks |
| `!quiet`, `!verbose` | Sets how much news it says in chat |
| `!stop` | Drops everything at once |
| `!help [command]` | Lists the commands, or explains 1 |

Each stance sets what the agents fight on their own. A direct `!kill` or `!guard` works in every stance.

| Stance | What it fights |
|---|---|
| `kill` | Every non-friend player and hostile mob near the owner |
| `defend` | Only what attacks the agent or the owner (the default) |
| `defendall` | What attacks the agent, the owner or any other player |
| `mobs` | Hostile mobs nearby, and it leaves players alone even when they hit it |
| `passive` | Nothing, and it still gets itself out of danger |

## What it can and cannot do

It gathered from nothing all the way to a diamond pickaxe and brought it back to its owner.

- **Crafting:** it knows a small set of recipes. On request it makes a wooden, stone, iron or diamond pickaxe, a furnace or a crafting table. It can also be sent for wood, cobblestone, iron, diamonds or coal. Any other item it can only bring from its bag or a chest it knows. For builds and farms it crafts simple parts like planks, sticks, slabs, doors, torches, chests, a hoe, a composter and bread.
- **Dimensions:** it was not trained for the Nether or the End, and a request to go there is answered as impossible.
- **Fighting:** it was only trained to fight on land, against zombies, skeletons, creepers and endermen. The mob network also takes 5 variants that move and hit the same way: husks, zombie villagers, strays, bogged and parched. It needs an axe and its weights file. Every other mob gets scripted melee, and it runs from a warden or a wither within 32 blocks.
- **Natural play:** its mining and movement do not look very natural. `!human` adds random pauses, eased looks and small detours, and it still moves like a bot.
- **Enchanting and brewing:** it cannot really do either. No command covers them, and a request for them is answered as impossible.
- **New commands:** these have not been tested in a real game, so many may not work perfectly: `!stance`, `!spare`, `!unspare`, `!escort`, `!goto`, `!sethome`, `!home`, `!patrol`, `!retreat`, `!bag`, `!giveme`, `!equip`, `!drop`, `!store`, `!take`, `!light`, `!nightvision`, `!haste`, the fight in the world with `!1v1`, and `!level`, `!stats` and `!rematch` on the 1v1 server. So far they have only run in automated tests against simulated bots.
- **Many agents:** the world and gathering agents have only ever been tested 1 at a time. `agents.js` starts 2 by default, so use `--bots 1` for the tested setup. The networks are small, with 47,289 parameters for the mob fighter and 113,977 for the player fighter, so in theory you could run a whole army of them. That is untested.

## What is here

- [simulators](simulators/README.md): the 2 Minecraft simulators, a small one for axe PvP and a larger one for gathering and UHC (Ultra Hardcore)
- [fighter](fighter/README.md): the larger simulator and the masked PPO (Proximal Policy Optimization) trainer
- [danger sensing agents](docs/danger-sensing-agents.md): helper bots in `bridge/danger_sensing_agents/` that fight, gather, mine, craft, build, farm and explore from chat commands or plain words
- [director](director/README.md): the mob director, a Paper plugin that turns hostile mobs against one player
- [mods/fabric](mods/fabric/README.md): the Fabric mod (mod id `fnn`) that runs the axe fighters inside Minecraft 1.21.11 with `/fnn` commands, and [mods/fabric-mc26.4](mods/fabric-mc26.4/README.md), the same mod for 26.4
- [simulator notes](docs/simulator-notes.md): how closely the UHC simulator matches real 1.21.11, the default fixes, the opt in timing flags and the C and GPU speed work
- `bridge/fighter.js` connects a trained fighting network to a Mineflayer bot on a real server.
- `tools/bt_ratings.py`: Bradley-Terry ratings on an Elo scale with bootstrap intervals from head to head win, loss and draw counts, plain Python.
- `agents_policy.py` runs a saved fighting network for the agents.
- [live demo walkthrough](docs/demo-walkthrough.md): the full show, from asking for a diamond pickaxe in plain English to a 1 versus 1.
- `docs/` also covers the agents' setup and the danger assessor, with a plan for the goal agent.

The crafting planner reads a recipe file generated from a local Minecraft server when one exists, and otherwise uses the recipes in minecraft-data.

## Tests

```sh
cd bridge
npm ci
node --test danger_sensing_agents/test/*.test.js
```

## Credits

The agents are built on these npm packages:

- [mineflayer](https://github.com/PrismarineJS/mineflayer) (MIT)
- [mineflayer-pathfinder](https://github.com/PrismarineJS/mineflayer-pathfinder) (MIT)
- [minecraft-data](https://github.com/PrismarineJS/node-minecraft-data) (MIT)
- [minecraft-protocol](https://github.com/PrismarineJS/node-minecraft-protocol) (BSD-3-Clause)
- [prismarine-block](https://github.com/PrismarineJS/prismarine-block) (MIT)
- [prismarine-item](https://github.com/PrismarineJS/prismarine-item) (MIT)
- [prismarine-nbt](https://github.com/PrismarineJS/prismarine-nbt) (MIT)
- [prismarine-physics](https://github.com/PrismarineJS/prismarine-physics) (MIT)
- [prismarine-recipe](https://github.com/PrismarineJS/prismarine-recipe) (MIT)
- [prismarine-registry](https://github.com/PrismarineJS/prismarine-registry) (MIT)
- [vec3](https://github.com/PrismarineJS/node-vec3) (BSD)
- [Anthropic TypeScript SDK](https://github.com/anthropics/anthropic-sdk-typescript) (Apache-2.0)

The setup script downloads [Paper](https://papermc.io), which is not part of this repository.

Minecraft is a trademark of Mojang. This project is not affiliated with Mojang or Microsoft.

## License

MIT, see [LICENSE](LICENSE).
