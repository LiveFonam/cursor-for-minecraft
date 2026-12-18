package fnn;

import java.io.IOException;
import java.io.Reader;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.Properties;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.CommandPermissionLevels;
import net.minecraft.commands.Commands;
import net.minecraft.server.permissions.PermissionCheck;
import fnn.fight.Models;

/**
 * The server owner's settings, config/<mod id>.properties. Written with the defaults and a comment per line the first
 * time the mod starts, read again at every server start and by /<root> reload. A bad value is reported in the log and
 * its default is used.
 */
public final class Config {
    /** Who may start duels and summon bodyguards: 0 everyone, 2 operators (and single player with cheats on), up to 4 */
    public static int permissionLevel = 2;
    public static String defaultLevel = "medium";
    public static int pingMs = 35;
    public static int reactionLo = 150, reactionHi = 250;
    public static int bestOf = 3;
    public static boolean allowArena = true;
    public static int maxBots = 8;
    public static int maxBodyguards = 3;
    public static String defaultStance = "defensive";
    public static boolean aggressiveAttacksPlayers = false;
    public static int aggressivePlayerRadius = 6;
    public static boolean bodyguardsFightBodyguards = false;
    public static int guardRadius = 16;
    public static String joinAs = "player";
    public static int joinAfterSeconds = 10;
    public static boolean skinLookup = true;
    private static Map<String, String> joins = new TreeMap<>();

    private static final String HEADER = """
        # Settings of %s (mod id %s). Delete a line to get its default back, then restart the server or run /%s reload.
        #
        # who_can_play: who may use duel, summon and the orders. "operators" (the default: server operators, and the
        #   player in a single player world with cheats on) or "everyone", or a permission level from 0 (everyone) to 4.
        # default_level: the bot when none is named, easy, medium or hard.
        # bot_ping_ms: the bot's network delay in ms, 0 to 500. What it sees reaches it half of this late and its actions
        #   reach the server half of this late, like a player with this ping. A duel or summon command can override it.
        # reaction_ms: the bot's human reaction delay, a range like 150-250 drawn each duel round and each bodyguard
        #   fight, or off.
        # best_of: rounds in a duel when none is given, 1 to 9.
        # allow_arena: true lets players build the temporary 31 by 31 arena (duel arena), false refuses it.
        # max_bots: the most bots (duels and bodyguards together) on the server at once.
        # max_bodyguards_per_player: how many bodyguards one player may have at once, 1 to 20.
        # default_stance: a new bodyguard's stance when none is given, aggressive, defensive, passive or guard.
        # aggressive_attacks_players: true lets aggressive and guard bodyguards attack players who come close to their
        #   owner (within aggressive_player_radius) or into the guarded spot, false keeps them to hostile mobs.
        # aggressive_player_radius: how close a player has to come for that, in blocks, 2 to 32.
        # bodyguards_fight_bodyguards: true lets a bodyguard fight other players' bodyguards, false never.
        # guard_radius: how far from its spot a guard bodyguard defends, in blocks, 4 to 64.
        # join_as: how /%3$s join brings a bot in when the command does not say, "player" (in the tab list, with a join
        #   and leave line, takes a player slot) or "npc" (the same body, but none of those). /%3$s join default <player|npc>
        #   sets it.
        # join_after_seconds: the delay of /%3$s join after <player> when no seconds are given, 0 to 3600.
        # skin_lookup: true looks up the skin of a joined bot's name (or of skin <account>) from Mojang, false never.
        # join.<name>: a bot set up with /%3$s join, it joins with its player every time they join. /%3$s leave <name> removes it.
        """;

    private Config() {
    }

    public static Path file() {
        return FabricLoader.getInstance().getConfigDir().resolve(Names.MOD_ID + ".properties");
    }

    /** Reads the file (writing it with the defaults first if it is missing). Returns the problems found, empty if none. */
    public static synchronized List<String> load() {
        List<String> problems = new ArrayList<>();
        Path f = file();
        Properties p = new Properties();
        if (Files.exists(f)) {
            try (Reader r = Files.newBufferedReader(f, StandardCharsets.UTF_8)) {
                p.load(r);
            } catch (IOException e) {
                problems.add("cannot read " + f + ": " + e.getMessage());
            }
        }
        int perm = 2;
        String who = p.getProperty("who_can_play", "operators").trim().toLowerCase(Locale.ROOT);
        switch (who) {
            case "operators", "ops", "op" -> perm = 2;
            case "everyone", "all" -> perm = 0;
            default -> {
                try {
                    perm = Integer.parseInt(who);
                    if (perm < 0 || perm > 4) {
                        throw new NumberFormatException();
                    }
                } catch (NumberFormatException e) {
                    problems.add("who_can_play must be operators, everyone or 0 to 4, not " + who);
                    perm = 2;
                }
            }
        }
        String level = p.getProperty("default_level", "medium").trim().toLowerCase(Locale.ROOT);
        if (Models.level(level) == null) {
            problems.add("default_level must be easy, medium or hard, not " + level);
            level = "medium";
        }
        int ping = intIn(p, "bot_ping_ms", 35, 0, 500, problems);
        int lo = 150, hi = 250;
        String reaction = p.getProperty("reaction_ms", "150-250").trim().toLowerCase(Locale.ROOT);
        if (reaction.equals("off") || reaction.equals("0")) {
            lo = 0;
            hi = 0;
        } else {
            try {
                String[] parts = reaction.split("-");
                lo = Integer.parseInt(parts[0].trim());
                hi = parts.length > 1 ? Integer.parseInt(parts[1].trim()) : lo;
                if (lo < 0 || hi < lo || hi > 2000) {
                    throw new NumberFormatException();
                }
            } catch (RuntimeException e) {
                problems.add("reaction_ms must be a range in ms like 150-250 (at most 2000) or off, not " + reaction);
                lo = 150;
                hi = 250;
            }
        }
        int best = intIn(p, "best_of", 3, 1, 9, problems);
        String arena = p.getProperty("allow_arena", "true").trim().toLowerCase(Locale.ROOT);
        if (!arena.equals("true") && !arena.equals("false")) {
            problems.add("allow_arena must be true or false, not " + arena);
            arena = "true";
        }
        int max = intIn(p, "max_bots", 8, 1, 100, problems);
        int maxGuards = intIn(p, "max_bodyguards_per_player", 3, 1, 20, problems);
        String stance = p.getProperty("default_stance", "defensive").trim().toLowerCase(Locale.ROOT);
        if (fnn.fight.Bodyguard.Stance.parse(stance) == null) {
            problems.add("default_stance must be aggressive, defensive, passive or guard, not " + stance);
            stance = "defensive";
        }
        boolean aggPlayers = bool(p, "aggressive_attacks_players", false, problems);
        int aggRadius = intIn(p, "aggressive_player_radius", 6, 2, 32, problems);
        boolean guardsFight = bool(p, "bodyguards_fight_bodyguards", false, problems);
        int guardR = intIn(p, "guard_radius", 16, 4, 64, problems);
        String as = p.getProperty("join_as", "player").trim().toLowerCase(Locale.ROOT);
        if (!as.equals("player") && !as.equals("npc")) {
            problems.add("join_as must be player or npc, not " + as);
            as = "player";
        }
        int after = intIn(p, "join_after_seconds", 10, 0, 3600, problems);
        boolean skins = bool(p, "skin_lookup", true, problems);
        Map<String, String> js = new TreeMap<>();
        for (String k : p.stringPropertyNames()) {
            if (k.startsWith("join.") && k.length() > 5) {
                js.put(k.substring(5), p.getProperty(k).trim());
            }
        }

        permissionLevel = perm;
        defaultLevel = level;
        pingMs = ping;
        reactionLo = lo;
        reactionHi = hi;
        bestOf = best;
        allowArena = arena.equals("true");
        maxBots = max;
        maxBodyguards = maxGuards;
        defaultStance = stance;
        aggressiveAttacksPlayers = aggPlayers;
        aggressivePlayerRadius = aggRadius;
        bodyguardsFightBodyguards = guardsFight;
        guardRadius = guardR;
        joinAs = as;
        joinAfterSeconds = after;
        skinLookup = skins;
        joins = js;
        if (!Files.exists(f)) {
            write(f, problems);
        }
        for (String s : problems) {
            FnnMod.LOG.warn(Names.TAG + "config: {}, using the default", s);
        }
        return problems;
    }

    private static boolean bool(Properties p, String key, boolean def, List<String> problems) {
        String v = p.getProperty(key);
        if (v == null) {
            return def;
        }
        v = v.trim().toLowerCase(Locale.ROOT);
        if (!v.equals("true") && !v.equals("false")) {
            problems.add(key + " must be true or false, not " + v);
            return def;
        }
        return v.equals("true");
    }

    private static int intIn(Properties p, String key, int def, int lo, int hi, List<String> problems) {
        String v = p.getProperty(key);
        if (v == null) {
            return def;
        }
        try {
            int n = Integer.parseInt(v.trim());
            if (n < lo || n > hi) {
                throw new NumberFormatException();
            }
            return n;
        } catch (NumberFormatException e) {
            problems.add(key + " must be a whole number from " + lo + " to " + hi + ", not " + v.trim());
            return def;
        }
    }

    private static void write(Path f, List<String> problems) {
        try {
            Files.createDirectories(f.getParent());
            try (Writer w = Files.newBufferedWriter(f, StandardCharsets.UTF_8)) {
                w.write(HEADER.formatted(Names.MOD_NAME, Names.MOD_ID, Names.COMMAND));
                w.write("who_can_play=" + (permissionLevel == 2 ? "operators" : permissionLevel == 0 ? "everyone" : String.valueOf(permissionLevel)) + "\n");
                w.write("default_level=" + defaultLevel + "\n");
                w.write("bot_ping_ms=" + pingMs + "\n");
                w.write("reaction_ms=" + (reactionHi <= 0 ? "off" : reactionLo + "-" + reactionHi) + "\n");
                w.write("best_of=" + bestOf + "\n");
                w.write("allow_arena=" + allowArena + "\n");
                w.write("max_bots=" + maxBots + "\n");
                w.write("max_bodyguards_per_player=" + maxBodyguards + "\n");
                w.write("default_stance=" + defaultStance + "\n");
                w.write("aggressive_attacks_players=" + aggressiveAttacksPlayers + "\n");
                w.write("aggressive_player_radius=" + aggressivePlayerRadius + "\n");
                w.write("bodyguards_fight_bodyguards=" + bodyguardsFightBodyguards + "\n");
                w.write("guard_radius=" + guardRadius + "\n");
                w.write("join_as=" + joinAs + "\n");
                w.write("join_after_seconds=" + joinAfterSeconds + "\n");
                w.write("skin_lookup=" + skinLookup + "\n");
            }
        } catch (IOException e) {
            problems.add("cannot write " + f + ": " + e.getMessage());
        }
    }

    /** The join.<name> lines of the file as read by the last load, by bot name */
    public static synchronized Map<String, String> joinLines() {
        return new TreeMap<>(joins);
    }

    /** Sets one key=value line of the file in place (or appends it), value null removes the line. Comments and the
     *  other lines stay as they are. */
    public static synchronized void setLine(String key, String value) {
        Path f = file();
        try {
            List<String> lines = Files.exists(f) ? new ArrayList<>(Files.readAllLines(f, StandardCharsets.UTF_8)) : new ArrayList<>();
            boolean done = false;
            for (int i = 0; i < lines.size(); i++) {
                String l = lines.get(i).trim();
                if (l.startsWith(key + "=") || l.startsWith(key + " =") || l.startsWith(key + ":")) {
                    if (done || value == null) {
                        lines.remove(i--);
                    } else {
                        lines.set(i, key + "=" + value);
                        done = true;
                    }
                }
            }
            if (!done && value != null) {
                lines.add(key + "=" + value);
            }
            Files.createDirectories(f.getParent());
            Files.write(f, lines, StandardCharsets.UTF_8);
            if (key.startsWith("join.")) {
                if (value == null) {
                    joins.remove(key.substring(5));
                } else {
                    joins.put(key.substring(5), value);
                }
            }
        } catch (IOException e) {
            FnnMod.LOG.warn(Names.TAG + "could not write {} to {}: {}", key, f, e.getMessage());
        }
    }

    /** Whether this command source may use duel, summon and the orders */
    public static boolean mayPlay(CommandSourceStack src) {
        PermissionCheck check = switch (permissionLevel) {
            case 0 -> CommandPermissionLevels.LEVEL_ALL;
            case 1 -> CommandPermissionLevels.LEVEL_MODERATORS;
            case 3 -> CommandPermissionLevels.LEVEL_ADMINS;
            case 4 -> CommandPermissionLevels.LEVEL_OWNERS;
            default -> CommandPermissionLevels.LEVEL_GAMEMASTERS;  // 26.4 keeps the levels in CommandPermissionLevels
        };
        return Commands.hasPermission(check).test(src);
    }

    /** Why a player may not play, for the error message */
    public static String notAllowed() {
        return "Only operators can use " + Names.CMD + " here. In single player, turn cheats on (Open to LAN, Allow Cheats: ON). "
            + "A server owner can open it to everyone with who_can_play=everyone in config/" + Names.MOD_ID + ".properties";
    }
}
