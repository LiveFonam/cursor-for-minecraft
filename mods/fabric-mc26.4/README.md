# Fighting Neural Networks for Minecraft (Fabric mod)

The trained axe fighters of this repository as a Fabric mod for Minecraft Java 26.4. Players duel them in rounds or summon them as bodyguards in their own world, single player or on a server. Everything runs inside the game: the networks run in plain Java (a hand written forward pass, logits within 2e-5 of PyTorch on recorded fights), there is no Python, no external process and no account.

The mod is server side. Players on a server need nothing installed.

## Build

You need a JDK 25 to run Gradle (Fabric Loom 1.19 requires it). Minecraft 26.4 runs on Java 25, and the mod is compiled to Java 25 bytecode. Minecraft 26.x ships with Mojang's own names, so the build uses Loom with no mappings and no remapping.

```
./gradlew build          # Windows: gradlew.bat build
```

The jar is `build/libs/fighting-neural-networks-0.1.0+mc26.4.jar`. Put it with Fabric API (0.169.4+26.4 or newer for 26.4) into the `mods` folder of a Fabric 26.4 client or server. The same bots for Minecraft 1.21.11 are built from the 1.21.11 source folder.

A development server with the mod: `./gradlew runServer` (accept the EULA in `run/eula.txt` the first time).

## Commands

All under `/fnn`, `/fnn help` lists them in game.

| Command | What it does |
|---|---|
| `/fnn duel [easy\|medium\|hard] [bestof N] [arena]` | A best of N duel against a bot, in place or in a built 31 by 31 arena (every block is put back afterwards). Also `reaction 150-250\|off` and `ping <ms>` |
| `/fnn duel stop` | Ends the duel, the player's things come back |
| `/fnn summon [easy\|medium\|hard] [aggressive\|defensive\|passive\|guard] [count]` | Bodyguards, several at once, any mix of levels |
| `/fnn attack [target] [bot\|all]` | No target: what the player looks at |
| `/fnn follow\|stay\|stop\|dismiss [bot\|all]` | Orders to all bodyguards, one by name, or all of one level |
| `/fnn stance <stance> [bot\|all]`, `/fnn retreat <health>\|off [bot\|all]` | Stance and retreat health |
| `/fnn join [name] [easy\|medium\|hard] [stance] [player\|npc]` | A bot joins at your side and is saved: it comes back every time you join. Also `with <player>` (joins the moment that player joins), `after <player> [seconds]`, `skin <account>`, `ping <ms>` and `once` (not saved) |
| `/fnn leave [name\|all]` | The joined bot leaves and its setup is forgotten |
| `/fnn join list`, `/fnn join default player\|npc` (operators) | Every saved setup and where it is, and the mode a join uses when it does not say |
| `/fnn duel <bot name>` | A duel against one of your own joined bots, it guards you again after |
| `/fnn list`, `/fnn levels` | Your bodyguards, the 3 bots |
| `/fnn reload` (operators) | Reads `config/fnn.properties` again |

Stances: aggressive attacks hostile mobs and whatever its owner attacks (players who come close only with `aggressive_attacks_players=true`), defensive fights whoever hits its owner or itself, passive never fights, guard holds its spot and defends it. Bodyguards never hurt their owner, each other, or other players' bodyguards (unless `bodyguards_fight_bodyguards=true`). The bots react 150 to 250 ms after they decide and play with a 35 ms ping, both settings.

Settings are in `config/fnn.properties`, written with comments the first time the mod starts. Duel, summon and the orders are for operators by default (`who_can_play`).

A joined bot comes in one of 2 ways. `player`: it is in the tab list, the server list counts it and the game shows its join and leave lines, like a real player. `npc`: none of that, it is still seen and has its skin. Either way it takes no player slot in the sleep vote. The join settings are `join_as`, `join_after_seconds` and `skin_lookup` (looks up a skin by name, off with `false`), and each saved setup is one `join.<name>` line that the commands write and remove.

The join commands build for 26.4 but have only been tested in a live game on 1.21.11 so far.

## The 3 bots

| Level | Bot | Version |
|---|---|---|
| easy | AXE-G20-X97 | an early axe fighter |
| medium (default) | AXE-G22-X97 | the reference axe fighter |
| hard | AXE-G70-X145 | the newest axe fighter, with the strict sword rule |

The shield blocker network `x1-blocker` raises the shield against arrows for all three. The weights are in `src/main/resources/assets/fnn/models`, in the binary format described at the top of `PolicyNet.java`.

## Layout

| Path | What it is |
|---|---|
| `src/main/java/fnn/FnnMod.java` | Commands |
| `src/main/java/fnn/Names.java`, `Config.java` | Names (filled from `gradle.properties`) and the settings file |
| `src/main/java/fnn/bot` | The server side player body, its fake connection, its tick order and the deferred knockback |
| `src/main/java/fnn/fighter` | The Java port of the bridge's `fighter.js` and `fair_health.js`: the 126 inputs, the actions, ballistics. `Replay.java` checks it against recorded bridge fights |
| `src/main/java/fnn/fight` | Duels, bodyguards, joined bots (`Joins.java`), the network brain (decision clock, reaction delay, ping), the client view built from packets, strategy masks and skill experts |
| `src/main/java/fnn/net` | The network forward pass (`PolicyNet`) and its check against PyTorch (`NetCheck`) |
| `src/main/java/fnn/mixin` | 9 small mixins (connection accessors, a read only packet tap, no advancements for bots and duel players, and for joined bots the tab list, the server list count and the sleep vote) |

To rename the mod, its command or its bots, change the names block in `gradle.properties` and rebuild.

## Licence

MIT, see `LICENSE`. The licence text also ships inside the jar.
