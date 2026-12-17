package fnn;

import java.io.InputStream;
import java.util.Properties;

/**
 * Every name a player sees, read from fnn/names.properties, which the build fills from gradle.properties. To rename
 * the mod, its command or its bots, edit gradle.properties and rebuild, nothing in the Java code changes. The values
 * after each fallback are what a build without the filled file (the offline parity tools) uses.
 */
public final class Names {
    private static final Properties P = new Properties();

    static {
        try (InputStream in = Names.class.getResourceAsStream("/fnn/names.properties")) {
            if (in != null) {
                P.load(new java.io.InputStreamReader(in, java.nio.charset.StandardCharsets.UTF_8));
            }
        } catch (java.io.IOException e) {
            // the fallbacks below stay
        }
    }

    private static String get(String key, String fallback) {
        String v = P.getProperty(key);
        return v == null || v.isBlank() || v.startsWith("${") ? fallback : v.trim();
    }

    /** The mod id: the config file name, the save folder name, the log tag and the namespace of the mod's ids */
    public static final String MOD_ID = get("mod_id", "fnn");
    /** The display name, in help and messages */
    public static final String MOD_NAME = get("mod_name", "Fighting Neural Networks for Minecraft");
    /** The command root, without the slash */
    public static final String COMMAND = get("command_root", "fnn");
    /** The slash and the root, for messages: "/arenabot" */
    public static final String CMD = "/" + COMMAND;
    /** The log tag every log line of the mod starts with */
    public static final String TAG = "[" + MOD_ID + "] ";
    public static final String BOT_EASY = get("bot_name_easy", "AXE-G20-X97");
    public static final String BOT_MEDIUM = get("bot_name_medium", "AXE-G22-X97");
    public static final String BOT_HARD = get("bot_name_hard", "AXE-G70-X145");

    private Names() {
    }
}
