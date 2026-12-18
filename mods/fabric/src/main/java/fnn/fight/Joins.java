package fnn.fight;

import com.mojang.authlib.GameProfile;
import com.mojang.authlib.properties.PropertyMap;
import com.mojang.authlib.yggdrasil.ProfileResult;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Pattern;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.fabricmc.fabric.api.networking.v1.ServerPlayConnectionEvents;
import net.minecraft.network.chat.Component;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import fnn.Config;
import fnn.Names;
import fnn.FnnMod;
import fnn.bot.BotPlayer;

/**
 * Bots that join the world as someone. A setup names the bot, the player it joins with (its owner, whom it then guards
 * like a summoned bodyguard), when it joins (the moment the owner joins, or some seconds after) and how: as a player
 * (tab list, join and leave lines, a player slot) or as an npc (the same body, but no tab list entry, no join or leave
 * line, no slot). Setups are kept in the mod config as join.<name>=<options> lines, so they survive restarts, and the
 * bot comes back every time its owner joins until /<root> leave.
 */
public final class Joins {
    /** Player names Mojang accepts, the only ones a skin can be looked up for */
    static final Pattern ACCOUNT = Pattern.compile("[A-Za-z0-9_]{3,16}");
    /** Names a bot may take (the level bots have a hyphen in theirs) */
    public static final Pattern BOT_NAME = Pattern.compile("[A-Za-z0-9_-]{3,16}");

    public static final class Setup {
        public String name;
        public String owner;
        public boolean after;      // false: the moment the owner joins, true: delay seconds after
        public int delay;
        public Models.Level level;
        public Bodyguard.Stance stance;
        public boolean npc;
        public String skin;        // the account whose skin it wears, null: its own name
        public int ping;
        public boolean keep = true;  // false for "once": not saved, gone after it leaves

        /** The options that rebuild this setup, the value of its join.<name> line */
        String options() {
            return (after ? "after " + owner + " " + delay : "with " + owner) + " " + level.word() + " " + stance.word() + " "
                + (npc ? "npc" : "player") + " ping " + ping + (skin != null ? " skin " + skin : "");
        }

        public String describe() {
            return name + ": " + level.word() + ", " + stance.word() + ", as " + (npc ? "an npc" : "a player") + ", joins "
                + (after ? delay + " s after " : "with ") + owner + (keep ? "" : " (once)") + (skin != null ? ", skin of " + skin : "");
        }
    }

    record Pending(Setup setup, long due) {
    }

    static final Map<String, Setup> SETUPS = new LinkedHashMap<>();  // by lower case name
    static final List<Pending> PENDING = new ArrayList<>();
    static final Map<String, CompletableFuture<PropertyMap>> SKINS = new ConcurrentHashMap<>();
    private static final ExecutorService LOOKUP = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, Names.MOD_ID + "-skin-lookup");
        t.setDaemon(true);
        return t;
    });

    private Joins() {
    }

    public static void init() {
        ServerLifecycleEvents.SERVER_STARTED.register(Joins::loadSetups);
        ServerLifecycleEvents.SERVER_STOPPED.register(s -> {
            PENDING.clear();
            SETUPS.clear();
        });
        ServerPlayConnectionEvents.JOIN.register((handler, sender, server) -> onJoin(server, handler.getPlayer()));
        ServerPlayConnectionEvents.DISCONNECT.register((handler, server) -> {
            String who = handler.getPlayer().getGameProfile().name();
            PENDING.removeIf(p -> p.setup.owner.equalsIgnoreCase(who));
            if (handler.getPlayer() instanceof BotPlayer b) {
                Setup s = SETUPS.get(b.getGameProfile().name().toLowerCase(Locale.ROOT));
                if (s != null && !s.keep) {
                    SETUPS.remove(s.name.toLowerCase(Locale.ROOT));
                }
            }
        });
        ServerTickEvents.END_SERVER_TICK.register(Joins::tick);
    }

    /** The UUID of a joined bot: its own namespace, so it never shares saved player data with a real player of that name */
    public static UUID uuidOf(String name) {
        return UUID.nameUUIDFromBytes(("FnnBot:" + name).getBytes(StandardCharsets.UTF_8));
    }

    static void loadSetups(MinecraftServer server) {
        SETUPS.clear();
        PENDING.clear();
        for (Map.Entry<String, String> e : Config.joinLines().entrySet()) {
            try {
                Setup s = parse(e.getKey(), e.getValue(), null);
                SETUPS.put(s.name.toLowerCase(Locale.ROOT), s);
                prefetch(server, s);
            } catch (IllegalArgumentException ex) {
                FnnMod.LOG.warn(Names.TAG + "config: join.{} is not a setup I understand ({}), skipped", e.getKey(), ex.getMessage());
            }
        }
        if (!SETUPS.isEmpty()) {
            FnnMod.LOG.info(Names.TAG + "{} join setup{} loaded: {}", SETUPS.size(), SETUPS.size() == 1 ? "" : "s", String.join(", ", SETUPS.keySet()));
        }
        // owners already online (single player after a reload of the config, or a restart with an open LAN world)
        for (ServerPlayer p : server.getPlayerList().getPlayers()) {
            onJoin(server, p);
        }
    }

    /**
     * Parses join options in any order: a name, easy | medium | hard, a stance, player | npc, with <player>,
     * after <player> [seconds], skin <account>, ping <ms>, once. Without with or after the bot joins with `self` now.
     */
    static Setup parse(String name, String options, String self) {
        Setup s = new Setup();
        s.name = name;
        s.level = Models.level(Config.defaultLevel);
        s.stance = Bodyguard.Stance.parse(Config.defaultStance);
        s.npc = Config.joinAs.equals("npc");
        s.ping = Config.pingMs;
        s.delay = Config.joinAfterSeconds;
        s.owner = self;
        String[] t = options.trim().isEmpty() ? new String[0] : options.trim().split(" +");
        for (int i = 0; i < t.length; i++) {
            String w = t[i].toLowerCase(Locale.ROOT);
            String next = i + 1 < t.length ? t[i + 1] : null;
            if (Models.level(w) != null) {
                s.level = Models.level(w);
            } else if (Bodyguard.Stance.parse(w) != null) {
                s.stance = Bodyguard.Stance.parse(w);
            } else if (w.equals("player") || w.equals("npc")) {
                s.npc = w.equals("npc");
            } else if (w.equals("as")) {
                if (next == null || !(next.equalsIgnoreCase("player") || next.equalsIgnoreCase("npc"))) {
                    throw new IllegalArgumentException("as takes player or npc");
                }
            } else if (w.equals("with") || w.equals("after")) {
                if (next == null || !ACCOUNT.matcher(next).matches()) {
                    throw new IllegalArgumentException(w + " takes a player's name, like " + w + " Steve");
                }
                s.owner = next;
                s.after = w.equals("after");
                i++;
                if (s.after && i + 1 < t.length && t[i + 1].matches("[0-9]+")) {
                    s.delay = Integer.parseInt(t[i + 1]);
                    if (s.delay > 3600) {
                        throw new IllegalArgumentException("after takes at most 3600 seconds");
                    }
                    i++;
                }
            } else if (w.equals("skin")) {
                if (next == null || !ACCOUNT.matcher(next).matches()) {
                    throw new IllegalArgumentException("skin takes a Minecraft account name, like skin Notch");
                }
                s.skin = next;
                i++;
            } else if (w.equals("ping")) {
                try {
                    s.ping = Integer.parseInt(next);
                } catch (NumberFormatException | NullPointerException e) {
                    s.ping = -1;
                }
                if (s.ping < 0 || s.ping > 500) {
                    throw new IllegalArgumentException("ping takes the bot's ping in ms, 0 to 500");
                }
                i++;
            } else if (w.equals("once")) {
                s.keep = false;
            } else if (s.name == null && BOT_NAME.matcher(t[i]).matches()) {
                s.name = t[i];
            } else {
                throw new IllegalArgumentException("I do not know the option \"" + t[i] + "\"");
            }
        }
        if (s.owner == null) {
            throw new IllegalArgumentException("From the console, say who it joins with: with <player> or after <player>");
        }
        return s;
    }

    /** /<root> join <options>: makes a setup and starts it if the owner is online. Returns the reply, or throws why not. */
    public static String create(MinecraftServer server, String options, ServerPlayer sender, boolean isOperator) {
        Setup s = parse(null, options, sender == null ? null : sender.getGameProfile().name());
        if (sender != null && !s.owner.equalsIgnoreCase(sender.getGameProfile().name()) && !isOperator) {
            throw new IllegalArgumentException("Only operators can make a bot join with someone else, use it without with or after");
        }
        if (s.name == null) {
            s.name = freeName(server, s.level.botName());
        } else if (SETUPS.containsKey(s.name.toLowerCase(Locale.ROOT))) {
            throw new IllegalArgumentException(s.name + " is already set up to join, " + Names.CMD + " leave " + s.name + " first");
        } else if (server.getPlayerList().getPlayerByName(s.name) != null) {
            throw new IllegalArgumentException(s.name + " is already in this world, pick another name");
        }
        long mine = SETUPS.values().stream().filter(x -> x.owner.equalsIgnoreCase(s.owner)).count();
        if (mine >= Config.maxBodyguards) {
            throw new IllegalArgumentException(s.owner + " already has " + mine + " bots set up to join (max_bodyguards_per_player), "
                + Names.CMD + " leave <name> frees one");
        }
        // a player bot that would join now into a full world is refused before anything is saved (found in the 26.4 live
        // test: the refused setup stayed saved, took one of the owner's bodyguard places and a slot at his next join)
        if (!s.npc && !s.after && server.getPlayerList().getPlayerByName(s.owner) != null
            && server.getPlayerList().getPlayerCount() >= server.getPlayerList().getMaxPlayers()) {
            throw new IllegalArgumentException(s.name + " cannot join: the world is full (" + server.getPlayerList().getMaxPlayers()
                + " players), nothing was saved. As an npc it would not take a slot");
        }
        SETUPS.put(s.name.toLowerCase(Locale.ROOT), s);
        if (s.keep) {
            Config.setLine("join." + s.name, s.options());
        }
        prefetch(server, s);
        ServerPlayer owner = server.getPlayerList().getPlayerByName(s.owner);
        String how = s.npc ? "an npc (no tab list entry, no join message, no player slot)" : "a player";
        String again = s.keep ? ". It comes back every time " + s.owner + " joins, " + Names.CMD + " leave " + s.name + " stops that" : "";
        if (owner == null) {
            return s.name + " will join " + (s.after ? s.delay + " s after " : "the moment ") + s.owner + (s.after ? " joins" : " joins")
                + " as " + how + again;
        }
        schedule(server, s);
        return s.name + " " + (s.after ? "joins in " + s.delay + " s" : "joins now") + " as " + how + ", " + s.level.word() + ", "
            + s.stance.word() + (owner == sender ? "" : ", with " + s.owner) + again;
    }

    static String freeName(MinecraftServer server, String base) {
        String name = base;
        for (int i = 2; SETUPS.containsKey(name.toLowerCase(Locale.ROOT)) || server.getPlayerList().getPlayerByName(name) != null; i++) {
            String suffix = "_" + i;
            name = (base.length() + suffix.length() > 16 ? base.substring(0, 16 - suffix.length()) : base) + suffix;
        }
        return name;
    }

    static void schedule(MinecraftServer server, Setup s) {
        PENDING.removeIf(p -> p.setup == s);
        PENDING.add(new Pending(s, server.getTickCount() + (s.after ? s.delay * 20L : 0)));
    }

    static void onJoin(MinecraftServer server, ServerPlayer p) {
        if (p instanceof BotPlayer) {
            return;
        }
        String who = p.getGameProfile().name();
        // a real player with a joined bot's name: the bot steps aside, so there are never two of one name
        ServerPlayer same = null;
        for (ServerPlayer other : server.getPlayerList().getPlayers()) {
            if (other != p && other instanceof BotPlayer && other.getGameProfile().name().equalsIgnoreCase(who)) {
                same = other;
            }
        }
        if (same != null) {
            ((BotPlayer) same).remove(Component.literal("the real " + who + " joined"));
            FnnMod.LOG.info(Names.TAG + "bot {} left, the real {} joined", same.getGameProfile().name(), who);
        }
        for (Setup s : SETUPS.values()) {
            if (s.owner.equalsIgnoreCase(who)) {
                schedule(server, s);
            }
        }
    }

    static void tick(MinecraftServer server) {
        if (PENDING.isEmpty()) {
            return;
        }
        long now = server.getTickCount();
        for (Pending p : new ArrayList<>(PENDING)) {
            if (p.due > now) {
                continue;
            }
            CompletableFuture<PropertyMap> skin = SKINS.get(skinAccount(p.setup));
            // wait up to 5 s for a skin lookup still running, then join without it
            if (skin != null && !skin.isDone() && now - p.due < 100) {
                continue;
            }
            PENDING.remove(p);
            if (SETUPS.get(p.setup.name.toLowerCase(Locale.ROOT)) != p.setup) {
                continue;  // left in the meantime
            }
            ServerPlayer owner = server.getPlayerList().getPlayerByName(p.setup.owner);
            if (owner == null) {
                continue;
            }
            String why;
            try {
                why = join(server, p.setup, owner, skin == null ? PropertyMap.EMPTY : skin.getNow(PropertyMap.EMPTY));
            } catch (RuntimeException e) {
                FnnMod.LOG.error(Names.TAG + "{} could not join", p.setup.name, e);
                why = "something went wrong (" + e.getMessage() + ")";
            }
            if (why != null) {
                owner.sendSystemMessage(Component.literal(p.setup.name + " could not join: " + why));
                FnnMod.LOG.info(Names.TAG + "{} could not join: {}", p.setup.name, why);
            }
        }
    }

    static String join(MinecraftServer server, Setup s, ServerPlayer owner, PropertyMap skin) {
        ServerPlayer there = server.getPlayerList().getPlayerByName(s.name);
        if (there != null) {
            return there instanceof BotPlayer ? null : "a player called " + s.name + " is online";  // already in: nothing to do
        }
        if (!s.npc && server.getPlayerList().getPlayerCount() >= server.getPlayerList().getMaxPlayers()) {
            return "the world is full (" + server.getPlayerList().getMaxPlayers() + " players), as an npc it would not take a slot";
        }
        GameProfile profile = new GameProfile(uuidOf(s.name), s.name, skin);
        Models.Model model;
        try {
            model = Models.get(s.level.model());
        } catch (java.io.IOException e) {
            return "its network could not be loaded (" + e.getMessage() + ")";
        }
        Object r = Matches.place(owner, s.level, model, s.stance, s.ping, profile, s.npc);
        if (r instanceof String why) {
            return why;
        }
        ((Bodyguard) r).joined = s;
        FnnMod.LOG.info(Names.TAG + "{} joined with {} as {} ({}, {}), skin {}", s.name, owner.getGameProfile().name(), s.npc ? "an npc" : "a player",
            s.level.word(), s.stance.word(), skin.isEmpty() ? "none" : skinAccount(s));
        if (s.npc) {
            owner.sendSystemMessage(Component.literal(s.name + " is here (as an npc, " + s.level.word() + ", " + s.stance.word() + ")"));
        }
        return null;
    }

    static String skinAccount(Setup s) {
        String a = s.skin != null ? s.skin : s.name;
        return ACCOUNT.matcher(a).matches() ? a.toLowerCase(Locale.ROOT) : null;
    }

    /** Starts the skin lookup for a setup in the background (once per account per run), when skin_lookup allows */
    static void prefetch(MinecraftServer server, Setup s) {
        String account = skinAccount(s);
        if (account == null || !Config.skinLookup) {
            return;
        }
        SKINS.computeIfAbsent(account, a -> CompletableFuture.supplyAsync(() -> lookup(server, a), LOOKUP));
    }

    /** The account's signed skin textures from Mojang (works on offline mode servers too, it only needs the internet) */
    static PropertyMap lookup(MinecraftServer server, String account) {
        try {
            Optional<com.mojang.authlib.yggdrasil.response.NameAndId> id = server.services().profileRepository().findProfileByName(account);
            if (id.isEmpty()) {
                FnnMod.LOG.info(Names.TAG + "no Minecraft account called {}, the bot keeps the default skin", account);
                return PropertyMap.EMPTY;
            }
            ProfileResult r = server.services().sessionService().fetchProfile(id.get().id(), true);
            PropertyMap props = r == null ? PropertyMap.EMPTY : r.profile().properties();
            FnnMod.LOG.info(Names.TAG + "skin of {}: {}", account, props.containsKey("textures") ? "found" : "none");
            return props;
        } catch (RuntimeException e) {
            FnnMod.LOG.info(Names.TAG + "skin lookup for {} failed ({}), the bot keeps the default skin", account, e.toString());
            return PropertyMap.EMPTY;
        }
    }

    /** /<root> leave <name|all>: the bots leave now and their setups are forgotten. Returns the names that left. */
    public static List<String> leave(MinecraftServer server, String which, ServerPlayer sender, boolean isOperator) {
        List<String> gone = new ArrayList<>();
        for (Setup s : new ArrayList<>(SETUPS.values())) {
            boolean mine = sender == null || isOperator || s.owner.equalsIgnoreCase(sender.getGameProfile().name());
            boolean picked = which.equalsIgnoreCase("all") ? (sender == null || s.owner.equalsIgnoreCase(sender.getGameProfile().name()))
                : s.name.equalsIgnoreCase(which);
            if (mine && picked) {
                forget(server, s);
                gone.add(s.name);
            }
        }
        return gone;
    }

    /** Forgets a setup and makes its bot leave if it is in */
    static void forget(MinecraftServer server, Setup s) {
        SETUPS.remove(s.name.toLowerCase(Locale.ROOT));
        PENDING.removeIf(p -> p.setup == s);
        if (s.keep) {
            Config.setLine("join." + s.name, null);
        }
        ServerPlayer p = server.getPlayerList().getPlayerByName(s.name);
        if (p instanceof BotPlayer b) {
            Matches.leave(b);
        }
    }

    /** A joined bodyguard was dismissed: it leaves for good, like /<root> leave */
    static void dismissed(MinecraftServer server, Setup s) {
        if (SETUPS.get(s.name.toLowerCase(Locale.ROOT)) == s) {
            SETUPS.remove(s.name.toLowerCase(Locale.ROOT));
            PENDING.removeIf(p -> p.setup == s);
            if (s.keep) {
                Config.setLine("join." + s.name, null);
            }
        }
    }

    /** The setups a sender may see (their own, or all for operators and the console), with where each one is */
    public static List<String> list(MinecraftServer server, ServerPlayer sender, boolean isOperator) {
        List<String> out = new ArrayList<>();
        long now = server.getTickCount();
        for (Setup s : SETUPS.values()) {
            if (sender != null && !isOperator && !s.owner.equalsIgnoreCase(sender.getGameProfile().name())) {
                continue;
            }
            String state;
            ServerPlayer p = server.getPlayerList().getPlayerByName(s.name);
            Pending due = PENDING.stream().filter(x -> x.setup == s).findFirst().orElse(null);
            if (p instanceof BotPlayer) {
                state = "in the world";
            } else if (due != null) {
                state = "joining in " + Math.max(0, (due.due - now + 19) / 20) + " s";
            } else {
                state = "waiting for " + s.owner;
            }
            out.add(s.describe() + ". Now: " + state);
        }
        return out;
    }

    public static Setup setupOf(String name) {
        return SETUPS.get(name.toLowerCase(Locale.ROOT));
    }
}
