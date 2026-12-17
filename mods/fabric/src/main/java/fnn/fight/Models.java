package fnn.fight;

import java.io.IOException;
import java.io.InputStream;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import fnn.Names;
import fnn.net.PolicyNet;

/**
 * The bundled networks, the strategy knobs each was trained with (runs/versus/cycle-NN/strategies.json, L1), and the 3
 * difficulty levels a player picks from. Every level is a different trained version of the same axe bot, nothing else
 * changes between them (same kit, same skill experts, same reaction delay and ping).
 *
 *   easy    AXE-G20-X97   V20v6, cycle 20 step 97.6 M, won 10 of 40 real rounds against SynthSarcasm (benched.txt)
 *   medium  AXE-G22-X97   V22v6, cycle 22 step 97.6 M, the reference version, 14 to 18 of 40 in each bench
 *   hard    AXE-G70-X145  cycle 70 step 145.6 M, sword rule 2 (strict), the newest and strongest
 */
public final class Models {
    public record Model(String name, String file, PolicyNet net, List<String> phases, String switchOn, int jumpAfter,
                        int rush, int patience, int arrowReserve, int swordRule) {
        public StrategyRuntime runtime() {
            return new StrategyRuntime(phases, switchOn, jumpAfter, rush, patience, arrowReserve, swordRule);
        }
    }

    /** A difficulty level: its word, the version it plays and the bot's player name */
    public record Level(String word, String model, String botName) {
    }

    public static final Level EASY = new Level("easy", "AXE-G20-X97", Names.BOT_EASY);
    public static final Level MEDIUM = new Level("medium", "AXE-G22-X97", Names.BOT_MEDIUM);
    public static final Level HARD = new Level("hard", "AXE-G70-X145", Names.BOT_HARD);
    public static final List<Level> LEVELS = List.of(EASY, MEDIUM, HARD);
    public static final List<String> LEVEL_WORDS = List.of("easy", "medium", "hard");

    private static final Map<String, Model> CACHE = new HashMap<>();
    public static final List<String> NAMES = List.of("AXE-G70-X145", "AXE-G22-X97", "AXE-G20-X97");
    /** The version tests and the operator tools use when none is named */
    public static final String DEFAULT = "AXE-G70-X145";

    /** easy, medium or hard (any case), or null */
    public static Level level(String word) {
        if (word == null) {
            return null;
        }
        for (Level l : LEVELS) {
            if (l.word().equalsIgnoreCase(word)) {
                return l;
            }
        }
        return null;
    }

    /** The level that plays this version, or null */
    public static Level levelOf(String model) {
        for (Level l : LEVELS) {
            if (l.model().equalsIgnoreCase(model)) {
                return l;
            }
        }
        return null;
    }

    public static synchronized Model get(String name) throws IOException {
        String key = name.toUpperCase(Locale.ROOT);
        Model m = CACHE.get(key);
        if (m != null) {
            return m;
        }
        // L1 Sharpshooter: L until the arrows are gone, then its melee letter G. Knobs from each cycle's strategies.json,
        // the same for all 3 (jump_after 20, rush 20, patience 100, arrow_reserve 3). Only cycle 70 trained with the
        // strict sword rule (plan.env --sword-rule-strict), cycles 20 and 22 with none.
        m = switch (key) {
            case "AXE-G70-X145" -> new Model(key, "axe-g70-x145", load("axe-g70-x145"), List.of("L", "G"), "out_of_arrows", 20, 20, 100, 3, 2);
            case "AXE-G22-X97" -> new Model(key, "axe-g22-x97", load("axe-g22-x97"), List.of("L", "G"), "out_of_arrows", 20, 20, 100, 3, 0);
            case "AXE-G20-X97" -> new Model(key, "axe-g20-x97", load("axe-g20-x97"), List.of("L", "G"), "out_of_arrows", 20, 20, 100, 3, 0);
            default -> throw new IOException("unknown model " + name + ", known: " + NAMES);
        };
        CACHE.put(key, m);
        return m;
    }

    private static PolicyNet blocker;

    /** The X1 block drill network the shielding expert plays (runs/block-drill-2/X1, v0008 drill end) */
    public static synchronized PolicyNet blocker() throws IOException {
        if (blocker == null) {
            blocker = load("x1-blocker");
        }
        return blocker;
    }

    static PolicyNet load(String file) throws IOException {
        try (InputStream in = Models.class.getResourceAsStream("/assets/fnn/models/" + file + ".bin")) {
            if (in == null) {
                throw new IOException(file + " is not bundled in this jar");
            }
            return PolicyNet.load(in);
        }
    }
}
