package fnn;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import com.mojang.brigadier.suggestion.SuggestionProvider;
import com.mojang.brigadier.suggestion.SuggestionsBuilder;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Consumer;
import java.util.function.Predicate;
import java.util.regex.Pattern;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.minecraft.ChatFormatting;
import net.minecraft.commands.CommandPermissionLevels;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.arguments.EntityArgument;
import net.minecraft.commands.arguments.FloatArgument;
import net.minecraft.commands.arguments.IntegerArgument;
import net.minecraft.commands.arguments.StringArgument;
import net.minecraft.commands.suggestions.ServerOnlyCustomSuggestion;
import net.minecraft.commands.suggestions.SuggestLiteralString;
import net.minecraft.commands.suggestions.SuggestionContext;
import net.minecraft.network.chat.ClickEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.MutableComponent;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.phys.Vec3;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import fnn.bot.BotPlayer;
import fnn.bot.ChaseBrain;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import java.util.function.Function;
import fnn.fight.Bodyguard;
import fnn.fight.Matches;
import fnn.fight.Models;
import fnn.net.PolicyNet;

/**
 * The commands, under the root in Names.COMMAND (a placeholder, renamed in gradle.properties):
 *   help                          what everything does (also the root alone)
 *   duel [options]                a best of N duel against a bot. Options in any order: easy | medium | hard,
 *                                 bestof N, arena, reaction 150-250 | reaction off, ping <ms>
 *   duel stop                     ends it, the player's things come back
 *   fight [easy | medium | hard] [ping <ms>]   a bot at your side that fights for you
 *   attack [target] (no target: what you look at) | follow | stay | stop | guard [radius] | retreat <health> | retreat off | dismiss
 *   levels | list
 *   operators: reload, spawn [name] [idle] (the scripted chase bot), remove [name], net, spar, shadow (test tools)
 * Duel, fight and the orders are for operators by default (config who_can_play), help, levels and list for everyone.
 */
public class FnnMod implements ModInitializer {
    public static final Logger LOG = LoggerFactory.getLogger(Names.MOD_ID);
    private static final Pattern NAME = Pattern.compile("[A-Za-z0-9_]{3,16}");

    @Override
    public void onInitialize() {
        Config.load();
        CommandRegistrationCallback.EVENT.register((dispatcher, registry, environment) -> register(dispatcher));
        Matches.init();
        fnn.fight.Joins.init();
        LOG.info(Names.TAG + "{} loaded, {} help lists the commands", Names.MOD_NAME, Names.CMD);
    }

    // ------------------------------------------------------------------ the command tree

    private static void register(CommandDispatcher<CommandSourceStack> d) {
        Predicate<CommandSourceStack> ops = Commands.hasPermission(CommandPermissionLevels.LEVEL_GAMEMASTERS);
        d.register(Commands.literal(Names.COMMAND)
            .executes(FnnMod::help)
            .then(Commands.literal("help").executes(FnnMod::help))
            .then(Commands.literal("duel")
                .executes(c -> duelOptions(c, ""))
                .then(Commands.literal("stop").executes(FnnMod::duelStop))
                .then(Commands.argument("options", StringArgument.greedyString()).suggests(DUEL_WORDS)
                    .executes(c -> duelOptions(c, StringArgument.getString(c, "options")))))
            .then(Commands.literal("summon")
                .executes(c -> summonOptions(c, ""))
                .then(Commands.argument("options", StringArgument.greedyString()).suggests(SUMMON_WORDS)
                    .executes(c -> summonOptions(c, StringArgument.getString(c, "options")))))
            .then(Commands.literal("join")
                .executes(c -> join(c, ""))
                .then(Commands.literal("list").executes(FnnMod::joinList))
                .then(Commands.literal("default").requires(ops)
                    .then(Commands.argument("as", StringArgument.word()).suggests(SuggestLiteralString.suggestLiteral("player", "npc"))
                        .executes(c -> joinDefault(c, StringArgument.getString(c, "as")))))
                .then(Commands.argument("options", StringArgument.greedyString()).suggests(JOIN_WORDS)
                    .executes(c -> join(c, StringArgument.getString(c, "options")))))
            .then(Commands.literal("leave")
                .executes(c -> leave(c, "all"))
                .then(Commands.argument("bot", StringArgument.word()).suggests(JOINED)
                    .executes(c -> leave(c, StringArgument.getString(c, "bot")))))
            .then(Commands.literal("attack")
                .executes(c -> attackLookedAt(c, "all"))
                .then(Commands.literal("look")
                    .executes(c -> attackLookedAt(c, "all"))
                    .then(Commands.argument("bot", StringArgument.word()).suggests(MY_BOTS)
                        .executes(c -> attackLookedAt(c, StringArgument.getString(c, "bot")))))
                .then(Commands.argument("target", EntityArgument.entity())
                    .executes(c -> attack(c, "all"))
                    .then(Commands.argument("bot", StringArgument.word()).suggests(MY_BOTS)
                        .executes(c -> attack(c, StringArgument.getString(c, "bot"))))))
            .then(orderNode("follow", Bodyguard::follow))
            .then(orderNode("stay", Bodyguard::stay))
            .then(orderNode("stop", Bodyguard::stop))
            .then(orderNode("dismiss", g -> {
                Matches.dismiss(g);
                return "dismissed";
            }))
            .then(Commands.literal("retreat")
                .executes(c -> fail(c, "Say at what health your bodyguards back off: " + Names.CMD + " retreat <1 to 19> [bot|all], or " + Names.CMD + " retreat off"))
                .then(orderNode("off", g -> g.retreat(0)))
                .then(Commands.argument("health", FloatArgument.floatArg(1, 19))
                    .executes(c -> order(c, "all", g -> g.retreat(FloatArgument.getFloat(c, "health"))))
                    .then(Commands.argument("bot", StringArgument.word()).suggests(MY_BOTS)
                        .executes(c -> order(c, StringArgument.getString(c, "bot"), g -> g.retreat(FloatArgument.getFloat(c, "health")))))))
            .then(Commands.literal("stance")
                .executes(c -> fail(c, "Name a stance: " + Names.CMD + " stance <aggressive|defensive|passive|guard> [bot|all]"))
                .then(Commands.argument("stance", StringArgument.word()).suggests(STANCES)
                    .executes(c -> stance(c, "all"))
                    .then(Commands.argument("bot", StringArgument.word()).suggests(MY_BOTS)
                        .executes(c -> stance(c, StringArgument.getString(c, "bot"))))))
            .then(Commands.literal("levels").executes(FnnMod::levels))
            .then(Commands.literal("models").executes(FnnMod::levels))
            .then(Commands.literal("list").executes(FnnMod::list))
            .then(Commands.literal("reload").requires(ops).executes(FnnMod::reload))
            .then(Commands.literal("spawn").requires(ops)
                .executes(c -> spawn(c, "ChaseBot", true))
                .then(Commands.argument("name", StringArgument.word())
                    .executes(c -> spawn(c, StringArgument.getString(c, "name"), true))
                    .then(Commands.literal("idle")
                        .executes(c -> spawn(c, StringArgument.getString(c, "name"), false)))))
            .then(Commands.literal("remove").requires(ops)
                .executes(c -> remove(c, null))
                .then(Commands.argument("name", StringArgument.word())
                    .executes(c -> remove(c, StringArgument.getString(c, "name")))))
            .then(Commands.literal("net").requires(ops).executes(FnnMod::net))
            .then(Commands.literal("spar").requires(ops)
                .then(Commands.argument("name", StringArgument.word())
                    .then(Commands.argument("target", StringArgument.word())
                        .executes(c -> spar(c, 0, false))
                        .then(Commands.argument("arena", IntegerArgument.integer(0, 63))
                            .executes(c -> spar(c, IntegerArgument.getInteger(c, "arena"), false))
                            .then(Commands.literal("legacy").executes(c -> spar(c, IntegerArgument.getInteger(c, "arena"), true)))
                            .then(Commands.literal("lag").then(Commands.argument("ticks", IntegerArgument.integer(0, 4))
                                .executes(c -> spar(c, IntegerArgument.getInteger(c, "arena"), false, IntegerArgument.getInteger(c, "ticks")))))))))
            .then(Commands.literal("shadow").requires(ops)
                .then(Commands.literal("stop").executes(c -> {
                    int n = fnn.fight.Shadow.stopAll();
                    tell(c.getSource(), Component.literal("Stopped " + n + " shadow" + (n == 1 ? "" : "s")));
                    return n;
                }))
                .then(Commands.argument("player", StringArgument.word())
                    .then(Commands.argument("enemy", StringArgument.word()).executes(FnnMod::shadow)))));
    }

    /**
     * Suggests the next option word of a greedy options string. 26.4 sends every argument type and suggestion to the
     * client as data, and plain Brigadier types or lambdas throw when the command tree is sent, so the commands use
     * Minecraft's own StringArgument, IntegerArgument and FloatArgument, and the suggestions here run on the server
     * (ServerOnlyCustomSuggestion, the client asks for them as the player types) or are fixed lists (SuggestLiteralString).
     */
    private static SuggestionProvider<CommandSourceStack> words(String... candidates) {
        return ((ServerOnlyCustomSuggestion) (server, c, b) -> {
            String all = b.getRemaining();
            int cut = all.lastIndexOf(' ') + 1;
            String last = all.substring(cut).toLowerCase(Locale.ROOT);
            String previous = all.substring(0, cut).trim().toLowerCase(Locale.ROOT);
            String before = previous.isEmpty() ? "" : previous.substring(previous.lastIndexOf(' ') + 1);
            SuggestionsBuilder at = b.createOffset(b.getStart() + cut);
            List<String> next = switch (before) {
                case "bestof" -> List.of("1", "3", "5", "7");
                case "reaction" -> List.of("150-250", "off");
                case "ping" -> List.of("0", "35", "80");
                case "level" -> Models.LEVEL_WORDS;
                default -> List.of(candidates);
            };
            for (String w : next) {
                if (w.startsWith(last) && (before.equals("bestof") || before.equals("reaction") || before.equals("ping")
                    || !(" " + previous + " ").contains(" " + w + " "))) {
                    at.suggest(w);
                }
            }
            return at.buildFuture();
        }).toBrigadier();
    }

    private static final SuggestionProvider<CommandSourceStack> DUEL_WORDS =
        words("easy", "medium", "hard", "bestof", "arena", "reaction", "ping", "stop");
    private static final SuggestionProvider<CommandSourceStack> SUMMON_WORDS =
        words("easy", "medium", "hard", "aggressive", "defensive", "passive", "guard", "ping", "2", "3");
    private static final SuggestionProvider<CommandSourceStack> JOIN_WORDS =
        words("easy", "medium", "hard", "aggressive", "defensive", "passive", "guard", "player", "npc", "with", "after", "skin", "ping", "once");
    /** all and the joined bots the sender may send away */
    private static final SuggestionProvider<CommandSourceStack> JOINED = ((ServerOnlyCustomSuggestion) (server, c, b) -> {
        List<String> out = new ArrayList<>(List.of("all"));
        ServerPlayer p = ((SuggestionContext) c.getSource()).entity() instanceof ServerPlayer sp ? sp : null;
        boolean op = Commands.hasPermission(CommandPermissionLevels.LEVEL_GAMEMASTERS).test(c.getSource());
        for (String line : fnn.fight.Joins.list(server, p, op)) {
            out.add(line.substring(0, line.indexOf(':')));
        }
        return SuggestionContext.suggest(out, b);
    }).toBrigadier();
    private static final SuggestionProvider<CommandSourceStack> STANCES =
        SuggestLiteralString.suggestLiteral("aggressive", "defensive", "passive", "guard");
    /** all, the player's own bodyguards by name, and the level words of the ones they have */
    private static final SuggestionProvider<CommandSourceStack> MY_BOTS = ((ServerOnlyCustomSuggestion) (server, c, b) -> {
        List<String> out = new ArrayList<>(List.of("all"));
        if (((SuggestionContext) c.getSource()).entity() instanceof ServerPlayer p) {
            for (Bodyguard g : Matches.bodyguardsOf(p)) {
                out.add(g.name());
                if (!out.contains(g.level.word())) {
                    out.add(g.level.word());
                }
            }
        }
        return SuggestionContext.suggest(out, b);
    }).toBrigadier();

    /** An order with an optional bot argument: all of the player's bodyguards, one by name, or all of one level */
    private static LiteralArgumentBuilder<CommandSourceStack> orderNode(String word, Function<Bodyguard, String> what) {
        return Commands.literal(word)
            .executes(c -> order(c, "all", what))
            .then(Commands.argument("bot", StringArgument.word()).suggests(MY_BOTS)
                .executes(c -> order(c, StringArgument.getString(c, "bot"), what)));
    }

    // ------------------------------------------------------------------ help and small replies

    static MutableComponent cmd(String text) {
        return Component.literal(text).withStyle(s -> s.withColor(ChatFormatting.GOLD)
            .withClickEvent(new ClickEvent.SuggestCommand(text.contains("<") || text.contains("[") ? text.substring(0, Math.max(text.indexOf(" <"), text.indexOf(" ["))).trim() + " " : text)));
    }

    static MutableComponent plain(String text) {
        return Component.literal(text).withStyle(ChatFormatting.GRAY);
    }

    private static int help(CommandContext<CommandSourceStack> c) {
        CommandSourceStack src = c.getSource();
        String r = Names.CMD;
        List<Component> lines = new ArrayList<>();
        lines.add(Component.literal(Names.MOD_NAME).withStyle(ChatFormatting.AQUA, ChatFormatting.BOLD)
            .append(plain(", trained neural network fighters (axe, sword, crossbow, bow and shield). Click a command to type it.")));
        lines.add(cmd(r + " duel [easy|medium|hard]").append(plain(" fight a bot, best of 3, right where you stand")));
        lines.add(plain("   more options, any order: ").append(cmd(r + " duel hard bestof 5 arena"))
            .append(plain(". arena builds a 31 by 31 floor with glass walls and puts every block back after. reaction 150-250 or off sets the bot's reaction time, ping <ms> its ping (default " + Config.pingMs + ")")));
        lines.add(cmd(r + " duel stop").append(plain(" ends your duel. Your inventory, armor, effects and position come back after every duel, also after a crash (on your next join)")));
        lines.add(cmd(r + " summon [easy|medium|hard] [aggressive|defensive|passive|guard]").append(plain(" a bodyguard joins you, up to "
            + Config.maxBodyguards + " at once, any mix of levels")));
        lines.add(plain("   stances: aggressive attacks hostile mobs and what you attack, defensive fights whoever hits you or it, passive never fights, guard holds its spot and defends it"));
        lines.add(plain("   orders, to all or one (add a name or a level at the end): ").append(cmd(r + " attack")).append(plain(" (what you look at, or name a target), "))
            .append(cmd(r + " follow")).append(plain(", ")).append(cmd(r + " stay")).append(plain(", "))
            .append(cmd(r + " stop")).append(plain(", ")).append(cmd(r + " stance <stance>")).append(plain(", "))
            .append(cmd(r + " retreat <health>")).append(plain(", ")).append(cmd(r + " dismiss")));
        lines.add(cmd(r + " join [name] [easy|medium|hard] [stance] [player|npc]").append(plain(" a bot joins the world as someone, now, at your side, and again every time you join. ")
            .append(cmd(r + " join <name> with <player>")).append(plain(" joins the moment that player joins, "))
            .append(cmd(r + " join <name> after <player> [seconds]")).append(plain(" some seconds after. player: in the tab list with join and leave lines, npc: none of that. "))
            .append(cmd(r + " leave [name|all]")).append(plain(" sends it away for good, ")).append(cmd(r + " join list")).append(plain(" shows who joins when"))));
        lines.add(cmd(r + " duel <your bodyguard's name>").append(plain(" duels one of your own bots, it guards you again after")));
        lines.add(cmd(r + " list").append(plain(" your bodyguards, ")).append(cmd(r + " levels")).append(plain(" the 3 bots")));
        lines.add(plain("Duelists get the kit the bots trained with: diamond armor, axe, sword, crossbow, bow, shield, 6 arrows. Nobody dies or drops anything, a round just ends."));
        if (!Config.mayPlay(src)) {
            lines.add(Component.literal(Config.notAllowed()).withStyle(ChatFormatting.YELLOW));
        }
        for (Component line : lines) {
            tell(src, line);
        }
        return 1;
    }

    private static int levels(CommandContext<CommandSourceStack> c) {
        String def = Config.defaultLevel;
        tell(c.getSource(), Component.literal("The 3 bots (default " + def + "), the same axe fighter at 3 stages of its training:"));
        String[][] rows = {
            {"easy", Names.BOT_EASY, "an early version, it still makes plenty of mistakes"},
            {"medium", Names.BOT_MEDIUM, "a solid fighter, opens with the crossbow, breaks shields with the axe"},
            {"hard", Names.BOT_HARD, "the newest and strongest, also switches to the sword once your shield is down"},
        };
        for (String[] row : rows) {
            tell(c.getSource(), cmd(Names.CMD + " duel " + row[0]).append(plain(" or ")).append(cmd(Names.CMD + " summon " + row[0]))
                .append(plain("  " + row[1] + ": " + row[2])));
        }
        tell(c.getSource(), plain("The bots react " + (Config.reactionHi > 0 ? Config.reactionLo + " to " + Config.reactionHi + " ms" : "with no added delay")
            + " late (drawn each round or fight) and play with a " + Config.pingMs + " ms ping, so they do not win on reflexes."));
        return 1;
    }

    /** A reply that always reaches a player, even in worlds where the send_command_feedback game rule is off */
    static void tell(CommandSourceStack src, Component text) {
        ServerPlayer p = src.getPlayer();
        if (p != null) {
            p.sendSystemMessage(text);
        } else {
            src.sendSuccess(() -> text, false);
        }
    }

    static int fail(CommandContext<CommandSourceStack> c, String why) {
        c.getSource().sendFailure(Component.literal(why));
        return 0;
    }

    /** The player who ran the command, or null after telling the console why not */
    private static ServerPlayer playerOf(CommandContext<CommandSourceStack> c) {
        ServerPlayer p = c.getSource().getPlayer();
        if (p == null) {
            c.getSource().sendFailure(Component.literal("Run this as a player in the game, the bot needs someone to fight"));
        }
        return p;
    }

    private static boolean allowed(CommandContext<CommandSourceStack> c) {
        if (Config.mayPlay(c.getSource())) {
            return true;
        }
        c.getSource().sendFailure(Component.literal(Config.notAllowed()));
        return false;
    }

    private static int reload(CommandContext<CommandSourceStack> c) {
        List<String> problems = Config.load();
        if (problems.isEmpty()) {
            c.getSource().sendSuccess(() -> Component.literal("Reloaded config/" + Names.MOD_ID + ".properties"), true);
        } else {
            c.getSource().sendFailure(Component.literal("Reloaded with defaults for: " + String.join("; ", problems).replace(';', ',')));
        }
        return 1;
    }

    // ------------------------------------------------------------------ duel and fight

    /** What the options of duel or summon picked */
    public record Picked(Models.Level level, Models.Model model, String botName, int bestOf, boolean arena, int reactionLo, int reactionHi, int ping,
                         boolean oldLook, Bodyguard.Stance stance, int count) {
    }

    /** Parses options in any order: easy | medium | hard | level <word>, a version name, ping <ms>, and for a duel bestof N,
     *  arena, reaction lo-hi | reaction off, for a summon a stance and how many. Throws IllegalArgumentException with a
     *  friendly reason. */
    static Picked parse(String options, boolean duel) throws IOException {
        Models.Level level = Models.level(Config.defaultLevel);
        String model = null;
        int bestOf = Config.bestOf, lo = Config.reactionLo, hi = Config.reactionHi, ping = Config.pingMs;
        boolean arena = false, oldLook = false;
        Bodyguard.Stance stance = Bodyguard.Stance.parse(Config.defaultStance);
        int count = 1;
        String[] t = options.trim().isEmpty() ? new String[0] : options.trim().split(" +");
        for (int i = 0; i < t.length; i++) {
            String w = t[i].toLowerCase(Locale.ROOT);
            String next = i + 1 < t.length ? t[i + 1].toLowerCase(Locale.ROOT) : null;
            if (Models.level(w) != null) {
                level = Models.level(w);
                model = null;
            } else if (w.equals("level")) {
                if (Models.level(next) == null) {
                    throw new IllegalArgumentException("level takes easy, medium or hard");
                }
                level = Models.level(next);
                model = null;
                i++;
            } else if (w.equals("ping")) {
                ping = number(next, "ping takes the bot's ping in ms, 0 to 500, like ping 35", 0, 500);
                i++;
            } else if (duel && w.equals("bestof")) {
                bestOf = number(next, "bestof takes 1 to 9, like bestof 3", 1, 9);
                i++;
            } else if (duel && w.equals("reaction")) {
                if (next == null) {
                    throw new IllegalArgumentException("reaction takes a range in ms like 150-250, or off");
                }
                if (next.equals("off")) {
                    lo = 0;
                    hi = 0;
                } else {
                    try {
                        String[] p = next.split("-");
                        lo = Integer.parseInt(p[0]);
                        hi = p.length > 1 ? Integer.parseInt(p[1]) : lo;
                    } catch (NumberFormatException e) {
                        lo = -1;
                    }
                    if (lo < 0 || hi < lo || hi > 2000) {
                        throw new IllegalArgumentException("reaction takes a range in ms like 150-250 (at most 2000), or off");
                    }
                }
                i++;
            } else if (duel && w.equals("arena")) {
                arena = true;
            } else if (!duel && Bodyguard.Stance.parse(w) != null) {
                stance = Bodyguard.Stance.parse(w);
            } else if (!duel && w.matches("[0-9]+")) {
                count = number(w, "say how many bodyguards, 1 to " + Config.maxBodyguards, 1, Config.maxBodyguards);
            } else if (w.equals("oldlook")) {
                oldLook = true;  // test only, not in the help: delayed look steps taken from the look when they land
            } else if (Models.NAMES.contains(t[i].toUpperCase(Locale.ROOT))) {
                model = t[i].toUpperCase(Locale.ROOT);  // a version by name, for tests
            } else {
                throw new IllegalArgumentException("I do not know the option \"" + t[i] + "\"");
            }
        }
        if (model != null && Models.levelOf(model) != null) {
            level = Models.levelOf(model);
        }
        Models.Model m = Models.get(model != null ? model : level.model());
        return new Picked(level, m, level.botName(), bestOf, arena, lo, hi, ping, oldLook, stance, count);
    }

    private static int number(String s, String why, int lo, int hi) {
        try {
            int n = Integer.parseInt(s);
            if (n >= lo && n <= hi) {
                return n;
            }
        } catch (NumberFormatException | NullPointerException e) {
            // falls through to the friendly reason
        }
        throw new IllegalArgumentException(why);
    }

    static final String DUEL_USAGE = "/" + Names.COMMAND + " duel [easy|medium|hard] [bestof N] [arena] [reaction 150-250|off] [ping <ms>]";
    static final String SUMMON_USAGE = "/" + Names.COMMAND + " summon [easy|medium|hard] [aggressive|defensive|passive|guard] [how many] [ping <ms>]";

    private static int duelOptions(CommandContext<CommandSourceStack> c, String options) {
        ServerPlayer p = playerOf(c);
        if (p == null || !allowed(c)) {
            return 0;
        }
        // the first word may name one of the player's own bodyguards (a joined bot, say): the duel is against it
        Bodyguard lent = null;
        String first = options.trim().split(" +")[0];
        for (Bodyguard g : Matches.bodyguardsOf(p)) {
            if (!first.isEmpty() && g.name().equalsIgnoreCase(first)) {
                lent = g;
            }
        }
        if (lent != null) {
            options = lent.level.word() + " " + options.trim().substring(first.length()).trim();
        }
        Picked k;
        try {
            k = parse(options, true);
        } catch (IllegalArgumentException e) {
            return fail(c, e.getMessage() + ". Usage: " + DUEL_USAGE);
        } catch (IOException e) {
            LOG.error(Names.TAG + "cannot load a bot", e);
            return fail(c, "This bot could not be loaded (" + e.getMessage() + "), the jar may be damaged");
        }
        if (k.arena() && !Config.allowArena) {
            return fail(c, "Building the arena is turned off on this server (allow_arena in config/" + Names.MOD_ID + ".properties), duel without arena");
        }
        String why = Matches.duel(p, k, lent);
        return why != null ? fail(c, why) : 1;
    }

    private static int duelStop(CommandContext<CommandSourceStack> c) {
        ServerPlayer p = playerOf(c);
        if (p == null) {
            return 0;
        }
        if (!Matches.stopDuel(p)) {
            return fail(c, "You are not in a duel. Start one with " + Names.CMD + " duel");
        }
        return 1;
    }

    private static int summonOptions(CommandContext<CommandSourceStack> c, String options) {
        ServerPlayer p = playerOf(c);
        if (p == null || !allowed(c)) {
            return 0;
        }
        Picked k;
        try {
            k = parse(options, false);
        } catch (IllegalArgumentException e) {
            return fail(c, e.getMessage() + ". Usage: " + SUMMON_USAGE);
        } catch (IOException e) {
            LOG.error(Names.TAG + "cannot load a bot", e);
            return fail(c, "This bot could not be loaded (" + e.getMessage() + "), the jar may be damaged");
        }
        List<String> joined = new ArrayList<>();
        String why = null;
        for (int i = 0; i < k.count() && why == null; i++) {
            why = Matches.summon(p, k.level(), k.model(), k.stance(), k.ping());
            if (why == null) {
                List<Bodyguard> mine = Matches.bodyguardsOf(p);
                joined.add(mine.get(mine.size() - 1).name());
            }
        }
        if (!joined.isEmpty()) {
            tell(c.getSource(), Component.literal(String.join(", ", joined) + (joined.size() == 1 ? " joins" : " join") + " you as "
                + (joined.size() == 1 ? (k.stance() == Bodyguard.Stance.AGGRESSIVE ? "an " : "a ") : "") + k.stance().word() + " bodyguard" + (joined.size() == 1 ? "" : "s") + " (" + k.level().word()
                + "). You have " + Matches.bodyguardsOf(p).size() + " of " + Config.maxBodyguards + ". ")
                .append(cmd(Names.CMD + " list")).append(plain(", ")).append(cmd(Names.CMD + " stance <stance> [bot|all]"))
                .append(plain(", ")).append(cmd(Names.CMD + " dismiss [bot|all]")));
        }
        return why != null ? fail(c, why) : joined.size();
    }

    /** Runs an order on all the player's bodyguards, one by name, or all of one level, and reports in one message */
    private static int order(CommandContext<CommandSourceStack> c, String which, Function<Bodyguard, String> what) {
        ServerPlayer p = playerOf(c);
        if (p == null || !allowed(c)) {
            return 0;
        }
        List<Bodyguard> mine = Matches.bodyguardsOf(p);
        if (mine.isEmpty()) {
            return fail(c, "You have no bodyguards, " + Names.CMD + " summon brings one");
        }
        List<Bodyguard> picked = Matches.pick(p, which);
        if (picked.isEmpty()) {
            List<String> names = new ArrayList<>();
            for (Bodyguard g : mine) {
                names.add(g.name());
            }
            return fail(c, "None of your bodyguards is called " + which + ". Yours: " + String.join(", ", names) + " (or all, easy, medium, hard)");
        }
        Map<String, List<String>> byResult = new LinkedHashMap<>();
        for (Bodyguard g : picked) {
            byResult.computeIfAbsent(what.apply(g), r -> new ArrayList<>()).add(g.name());
        }
        for (Map.Entry<String, List<String>> e : byResult.entrySet()) {
            tell(c.getSource(), Component.literal(String.join(", ", e.getValue()) + ": " + e.getKey()));
        }
        return picked.size();
    }

    private static int stance(CommandContext<CommandSourceStack> c, String which) {
        String w = StringArgument.getString(c, "stance");
        Bodyguard.Stance s = Bodyguard.Stance.parse(w);
        if (s == null) {
            return fail(c, "A stance is aggressive, defensive, passive or guard, not " + w);
        }
        return order(c, which, g -> g.setStance(s));
    }

    private static int attack(CommandContext<CommandSourceStack> c, String which) throws CommandSyntaxException {
        Entity e = EntityArgument.getEntity(c, "target");
        if (!(e instanceof LivingEntity t)) {
            return fail(c, "That is not something that can be fought");
        }
        return order(c, which, g -> g.attack(t));
    }

    /** attack with no target: whatever the player is looking at within 32 blocks, looking past its own bodyguards
     *  (players without operator rights cannot use entity selectors like @e, so this is how they point at a mob) */
    private static int attackLookedAt(CommandContext<CommandSourceStack> c, String which) {
        ServerPlayer p = playerOf(c);
        if (p == null || !allowed(c)) {
            return 0;
        }
        if (Matches.bodyguardsOf(p).isEmpty()) {
            return fail(c, "You have no bodyguards, " + Names.CMD + " summon brings one");
        }
        Vec3 eye = p.getEyePosition();
        Vec3 end = eye.add(p.getViewVector(1f).scale(32));
        var blockHit = p.level().clip(new net.minecraft.world.level.ClipContext(eye, end, net.minecraft.world.level.ClipContext.Block.COLLIDER,
            net.minecraft.world.level.ClipContext.Fluid.NONE, p));
        Vec3 reach = blockHit.getType() == net.minecraft.world.phys.HitResult.Type.MISS ? end : blockHit.getLocation();
        var hit = net.minecraft.world.entity.projectile.ProjectileUtil.getEntityHitResult(p, eye, reach,
            p.getBoundingBox().expandTowards(reach.subtract(eye)).inflate(1),
            e -> e instanceof LivingEntity && e.isAlive() && !e.isSpectator()
                && !(e instanceof BotPlayer b && Matches.bodyguardOf(b) != null && Matches.bodyguardOf(b).owner == p),
            eye.distanceToSqr(reach));
        if (hit == null || !(hit.getEntity() instanceof LivingEntity t)) {
            return fail(c, "Look at a player or mob within 32 blocks, or name one: " + Names.CMD + " attack <player>");
        }
        return order(c, which, g -> g.attack(t));
    }

    /** A mod bot that plays the axe bridge's rounds as its "human" opponent, for the A/B test (operators, works over RCON) */
    private static int spar(CommandContext<CommandSourceStack> c, int arena, boolean legacy) {
        return spar(c, arena, legacy, 0);
    }

    private static int spar(CommandContext<CommandSourceStack> c, int arena, boolean legacy, int latency) {
        CommandSourceStack src = c.getSource();
        String name = StringArgument.getString(c, "name");
        String target = StringArgument.getString(c, "target");
        MinecraftServer server = src.getServer();
        if (!NAME.matcher(name).matches() || server.getPlayerList().getPlayerByName(name) != null) {
            src.sendFailure(Component.literal("Bad or taken bot name " + name));
            return 0;
        }
        try {
            Models.Model model = Models.get(Models.DEFAULT);
            // the bridge's lobby, it teleports its human into the arena at every round
            BotPlayer bot = BotPlayer.spawn(server, server.overworld(), name, new Vec3(0.5, 100, -63.5), 0f);
            fnn.fight.Spar spar = new fnn.fight.Spar(bot, target, arena, model, legacy, latency);
            bot.setBrain(spar);
            src.sendSuccess(() -> Component.literal("Spar bot " + name + " (" + model.name() + (legacy ? ", legacy view and timing" : "") + (latency > 0 ? ", action latency " + latency + " tick" : "")
                + ") waits for " + target + "'s rounds in arena " + arena), true);
            return 1;
        } catch (IOException e) {
            src.sendFailure(Component.literal(e.getMessage()));
            return 0;
        }
    }

    private static int shadow(CommandContext<CommandSourceStack> c) {
        String player = StringArgument.getString(c, "player");
        String enemy = StringArgument.getString(c, "enemy");
        java.nio.file.Path file = c.getSource().getServer().getServerDirectory().resolve("shadow-" + player + ".jsonl");
        String why = fnn.fight.Shadow.start(c.getSource().getServer(), player, enemy, file);
        if (why != null) {
            c.getSource().sendFailure(Component.literal(why));
            return 0;
        }
        tell(c.getSource(), Component.literal("Shadowing " + player + " against " + enemy + " to " + file));
        return 1;
    }

    private static Map<String, BotPlayer> bots(MinecraftServer server) {
        Map<String, BotPlayer> out = new LinkedHashMap<>();
        for (ServerPlayer p : server.getPlayerList().getPlayers()) {
            if (p instanceof BotPlayer b) {
                out.put(b.getGameProfile().name(), b);
            }
        }
        return out;
    }

    private static int spawn(CommandContext<CommandSourceStack> c, String name, boolean chase) throws CommandSyntaxException {
        CommandSourceStack src = c.getSource();
        ServerPlayer caller = src.getPlayerOrException();
        if (!NAME.matcher(name).matches()) {
            src.sendFailure(Component.literal("A bot name is 3 to 16 letters, digits or _"));
            return 0;
        }
        MinecraftServer server = src.getServer();
        if (server.getPlayerList().getPlayerByName(name) != null) {
            src.sendFailure(Component.literal(name + " is already on the server"));
            return 0;
        }
        Vec3 ahead = Vec3.directionFromRotation(0f, caller.getYRot());
        Vec3 pos = caller.position().add(ahead.x * 3.0, 0.0, ahead.z * 3.0);
        BotPlayer bot = BotPlayer.spawn(server, caller.level(), name, pos, caller.getYRot() + 180f);
        bot.setItemInHand(InteractionHand.MAIN_HAND, new ItemStack(Items.DIAMOND_SWORD));
        if (chase) {
            bot.setBrain(new ChaseBrain());
        }
        src.sendSuccess(() -> Component.literal("Spawned " + name + " with a diamond sword, " + (chase ? "it goes for the nearest player" : "standing still")), true);
        return 1;
    }

    private static int remove(CommandContext<CommandSourceStack> c, String name) {
        CommandSourceStack src = c.getSource();
        int n = 0;
        for (Map.Entry<String, BotPlayer> e : bots(src.getServer()).entrySet()) {
            if (name == null || e.getKey().equalsIgnoreCase(name)) {
                e.getValue().remove(Component.literal("removed by " + src.getTextName()));
                n++;
            }
        }
        int removed = n;
        src.sendSuccess(() -> Component.literal("Removing " + removed + " bot" + (removed == 1 ? "" : "s")), true);
        return n;
    }

    /** The player's own bodyguards, one line each, then how many bots the world has (the console gets every bot) */
    private static int list(CommandContext<CommandSourceStack> c) {
        Map<String, BotPlayer> bots = bots(c.getSource().getServer());
        ServerPlayer p = c.getSource().getPlayer();
        if (p != null) {
            List<Bodyguard> mine = Matches.bodyguardsOf(p);
            tell(c.getSource(), Component.literal(mine.isEmpty() ? "You have no bodyguards (" + Names.CMD + " summon brings one)"
                : "Your bodyguards, " + mine.size() + " of " + Config.maxBodyguards + ":"));
            for (Bodyguard g : mine) {
                tell(c.getSource(), plain("  " + g.describe()));
            }
            tell(c.getSource(), plain(bots.size() + " bot" + (bots.size() == 1 ? "" : "s") + " in this world"));
            for (String line : fnn.fight.Joins.list(c.getSource().getServer(), p, false)) {
                tell(c.getSource(), plain("  joins: " + line));
            }
            return mine.size();
        }
        StringBuilder s = new StringBuilder(bots.size() + " bots");
        for (Map.Entry<String, BotPlayer> e : bots.entrySet()) {
            BotPlayer b = e.getValue();
            s.append(String.format(", %s (%s, health %.1f)", e.getKey(), b.brain() == null ? "idle" : b.brain().describe(), b.getHealth()));
        }
        tell(c.getSource(), Component.literal(s.toString()));
        return bots.size();
    }

    // ------------------------------------------------------------------ join and leave

    static final String JOIN_USAGE = "/" + Names.COMMAND + " join [name] [easy|medium|hard] [aggressive|defensive|passive|guard] [player|npc] "
        + "[with <player> | after <player> [seconds]] [skin <account>] [ping <ms>] [once]";

    private static boolean isOperator(CommandSourceStack src) {
        return Commands.hasPermission(CommandPermissionLevels.LEVEL_GAMEMASTERS).test(src);
    }

    private static int join(CommandContext<CommandSourceStack> c, String options) {
        if (!allowed(c)) {
            return 0;
        }
        try {
            String reply = fnn.fight.Joins.create(c.getSource().getServer(), options, c.getSource().getPlayer(), isOperator(c.getSource()));
            tell(c.getSource(), Component.literal(reply + ". ").append(cmd(Names.CMD + " join list")).append(plain(", "))
                .append(cmd(Names.CMD + " leave [name|all]")));
            return 1;
        } catch (IllegalArgumentException e) {
            return fail(c, e.getMessage() + ". Usage: " + JOIN_USAGE);
        }
    }

    private static int joinList(CommandContext<CommandSourceStack> c) {
        List<String> lines = fnn.fight.Joins.list(c.getSource().getServer(), c.getSource().getPlayer(), isOperator(c.getSource()));
        tell(c.getSource(), Component.literal(lines.isEmpty() ? "No bot is set up to join (" + Names.CMD + " join brings one). New ones join as "
            + Config.joinAs + "s" : "Bots that join (new ones as " + Config.joinAs + "s, " + Names.CMD + " join default <player|npc> changes that):"));
        for (String line : lines) {
            tell(c.getSource(), plain("  " + line));
        }
        return lines.size();
    }

    private static int joinDefault(CommandContext<CommandSourceStack> c, String as) {
        String w = as.toLowerCase(Locale.ROOT);
        if (!w.equals("player") && !w.equals("npc")) {
            return fail(c, "join default takes player or npc");
        }
        Config.joinAs = w;
        Config.setLine("join_as", w);
        tell(c.getSource(), Component.literal("New joined bots come in as " + (w.equals("npc") ? "npcs (no tab list entry, no join or leave line, no player slot)"
            : "players (tab list, join and leave lines, a player slot)") + ", saved in config/" + Names.MOD_ID + ".properties"));
        return 1;
    }

    private static int leave(CommandContext<CommandSourceStack> c, String which) {
        if (!allowed(c)) {
            return 0;
        }
        List<String> gone = fnn.fight.Joins.leave(c.getSource().getServer(), which, c.getSource().getPlayer(), isOperator(c.getSource()));
        if (gone.isEmpty()) {
            return fail(c, which.equalsIgnoreCase("all") ? "You have no bots set up to join (" + Names.CMD + " join brings one)"
                : "No joined bot of yours is called " + which + ", " + Names.CMD + " join list shows them");
        }
        tell(c.getSource(), Component.literal(String.join(", ", gone) + (gone.size() == 1 ? " leaves" : " leave") + " and will not join again"));
        return gone.size();
    }

    private static int net(CommandContext<CommandSourceStack> c) {
        CommandSourceStack src = c.getSource();
        for (String model : new String[]{"axe-g20-x97", "axe-g22-x97", "axe-g70-x145", "x1-blocker"}) {
            try (InputStream in = FnnMod.class.getResourceAsStream("/assets/fnn/models/" + model + ".bin")) {
                if (in == null) {
                    src.sendFailure(Component.literal(model + ": not bundled in this jar"));
                    continue;
                }
                long t0 = System.nanoTime();
                PolicyNet net = PolicyNet.load(in);
                double loadMs = (System.nanoTime() - t0) / 1e6;
                float[] obs = new float[net.obsDim];
                for (int i = 0; i < 5000; i++) {
                    obs[i % net.obsDim] = (i % 7) * 0.1f;
                    net.logits(obs);
                }
                int reps = 20000;
                float sink = 0;
                t0 = System.nanoTime();
                for (int i = 0; i < reps; i++) {
                    obs[i % net.obsDim] = (i % 5) * 0.1f;
                    sink += net.logits(obs)[0];
                }
                double us = (System.nanoTime() - t0) / 1000.0 / reps;
                String line = String.format("%s: %d inputs, %d heads, %d actor parameters, loaded in %.1f ms, %.1f us per decision (sink %.0f)",
                    net.name, net.obsDim, net.heads.length, net.parameters(), loadMs, us, sink);
                LOG.info(fnn.Names.TAG + "{}", line);
                src.sendSuccess(() -> Component.literal(line), false);
            } catch (IOException e) {
                src.sendFailure(Component.literal(model + ": " + e.getMessage()));
            }
        }
        return 1;
    }
}
