package fnn.fighter;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import fnn.net.PolicyNet;

/**
 * Phase 1 parity: replays a bridge recording (parity/hook.js) through the Java Fighter and compares every observation
 * the Java port builds with the one fighter.js built, input by input. With the Python side of the same run
 * (parity/record_fight.py) and a model file it also checks the decisions: the masked top choice per head from the Java
 * observation against the one from the bridge's observation, under Python's own action mask.
 *
 *   java -cp <classes>;<gson.jar> fnn.fighter.Replay <client.jsonl> [<python.jsonl> <model.bin>]
 */
public final class Replay {
    static final String[] NAMES = names();

    // ------------------------------------------------------------------ the recorded client
    static final class ReplayBody implements Body {
        Snap cur = new Snap();
        final Map<String, Boolean> controls = new HashMap<>();
        MapBlocks map = new MapBlocks();

        public Snap now() {
            return cur;
        }

        public Blocks blocks() {
            return map;
        }

        public void setControl(String key, boolean on) {
            controls.put(key, on);
        }

        public boolean control(String key) {
            return controls.getOrDefault(key, false);
        }

        public void clearControls() {
            controls.clear();
        }

        public void look(double yaw, double pitch) {
            double yc = Geometry.jsRound((yaw - cur.yaw) / Fighter.LOOK_STEP) * Fighter.LOOK_STEP;
            double pc = Geometry.jsRound((pitch - cur.pitch) / Fighter.LOOK_STEP) * Fighter.LOOK_STEP;
            if (yc == 0 && pc == 0) {
                return;
            }
            cur.yaw += yc;
            cur.pitch += pc;
        }

        public void setQuickBarSlot(int slot) {
            cur.slot = slot;
            cur.held = cur.hotbar[slot];
        }

        public void activateItem(boolean offhand) {
            cur.usingHeldItem = true;
        }

        public void deactivateItem() {
            cur.usingHeldItem = false;
        }

        public void clearUsingHeldItem() {
            cur.usingHeldItem = false;
        }

        public void attack() {
        }

        public void swingArm() {
        }

        public void sendLook() {
        }

        public void setUsingItemSlowdown(boolean on) {
        }
    }

    static final class MapBlocks implements Blocks {
        int x0, y0, z0, nx, ny, nz;
        String[] names = {"air"};
        boolean[] solids = {false};
        int[] codes = new int[0];

        int code(int x, int y, int z) {
            int i = x - x0, j = y - y0, k = z - z0;
            if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) {
                return 0;
            }
            return codes[(j * nx + i) * nz + k];
        }

        public String name(int x, int y, int z) {
            return names[code(x, y, z)];
        }

        public boolean solid(int x, int y, int z) {
            return solids[code(x, y, z)];
        }
    }

    static Snap snap(JsonArray a) {
        Snap s = new Snap();
        s.x = a.get(0).getAsDouble();
        s.y = a.get(1).getAsDouble();
        s.z = a.get(2).getAsDouble();
        s.vx = a.get(3).getAsDouble();
        s.vy = a.get(4).getAsDouble();
        s.vz = a.get(5).getAsDouble();
        s.yaw = a.get(6).getAsDouble();
        s.pitch = a.get(7).getAsDouble();
        s.onGround = a.get(8).getAsInt() == 1;
        s.health = a.get(9).getAsDouble();
        s.slot = a.get(10).getAsInt();
        s.sprintControl = a.get(11).getAsInt() == 1;
        s.flags8 = a.get(12).getAsInt();
        s.invArrows = a.get(13).getAsInt();
        s.invCrossbowLoaded = a.get(14).getAsInt() == 1;
        s.id = a.get(15).getAsInt();
        JsonArray hot = a.get(16).getAsJsonArray();
        for (int i = 0; i < 9; i++) {
            s.hotbar[i] = str(hot.get(i));
        }
        if (!a.get(17).isJsonNull()) {
            JsonArray e = a.get(17).getAsJsonArray();
            Snap.Enemy en = new Snap.Enemy();
            en.x = e.get(0).getAsDouble();
            en.y = e.get(1).getAsDouble();
            en.z = e.get(2).getAsDouble();
            en.yaw = e.get(3).getAsDouble();
            en.held = str(e.get(4));
            en.heldCrossbowLoaded = e.get(5).getAsInt() == 1;
            en.flags8 = e.get(6).getAsInt();
            en.flags0 = e.get(7).getAsInt();
            en.health = e.get(8).isJsonNull() ? null : e.get(8).getAsDouble();
            en.offhand = str(e.get(9));
            en.type = str(e.get(10));
            en.id = e.get(11).getAsInt();
            s.enemy = en;
        }
        for (JsonElement el : a.get(18).getAsJsonArray()) {
            JsonArray r = el.getAsJsonArray();
            Snap.Arrow ar = new Snap.Arrow();
            ar.id = r.get(0).getAsInt();
            ar.x = r.get(1).getAsDouble();
            ar.y = r.get(2).getAsDouble();
            ar.z = r.get(3).getAsDouble();
            ar.inGround = r.get(4).getAsInt() == 1;
            s.arrows.add(ar);
        }
        s.held = str(a.get(19));
        s.usingHeldItem = a.get(20).getAsInt() == 1;
        if (a.size() > 21) {
            s.height = a.get(21).getAsDouble();
        }
        return s;
    }

    // ------------------------------------------------------------------ the mod's shadow observer as the enemy source
    static long[] shadowT;
    static Snap.Enemy[] shadowView, shadowTruth;
    static String shadowMode;   // null: the client's own view, "view": the mod's packet built view, "truth": the server's state
    static long shadowOffset;   // added to the client's clock
    static int subMissing;

    static Snap.Enemy enemyFrom(JsonElement e, int id, String type) {
        if (e == null || e.isJsonNull()) {
            return null;
        }
        JsonArray a = e.getAsJsonArray();
        Snap.Enemy en = new Snap.Enemy();
        en.x = a.get(0).getAsDouble();
        en.y = a.get(1).getAsDouble();
        en.z = a.get(2).getAsDouble();
        en.yaw = a.get(3).getAsDouble();
        en.flags0 = a.get(4).getAsInt();
        en.flags8 = a.get(5).getAsInt();
        en.health = a.get(6).isJsonNull() ? null : a.get(6).getAsDouble();
        en.held = str(a.get(7));
        en.heldCrossbowLoaded = a.get(8).getAsInt() == 1;
        en.offhand = str(a.get(9));
        en.id = id;
        en.type = type;
        return en;
    }

    static void loadShadow(String file) throws IOException {
        List<String> lines = Files.readAllLines(Path.of(file), StandardCharsets.UTF_8);
        shadowT = new long[lines.size()];
        shadowView = new Snap.Enemy[lines.size()];
        shadowTruth = new Snap.Enemy[lines.size()];
        for (int i = 0; i < lines.size(); i++) {
            JsonArray a = JsonParser.parseString(lines.get(i)).getAsJsonArray();
            shadowT[i] = a.get(0).getAsLong();
            shadowView[i] = enemyFrom(a.get(5), -1, "player");
            shadowTruth[i] = enemyFrom(a.get(6), -1, "player");
        }
    }

    /** the shadow line written at the end of the last server tick before this client moment */
    static int shadowAt(long t) {
        long target = t + shadowOffset;
        int lo = 0, hi = shadowT.length - 1, best = -1;
        while (lo <= hi) {
            int mid = (lo + hi) >>> 1;
            if (shadowT[mid] <= target) {
                best = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        return best;
    }

    // enemy field comparison at the observation moments: client view against the mod's view and the server's state
    static long cmpN, cmpViewPos, cmpTruthPos, cmpViewYaw, cmpTruthYaw, cmpViewFlags, cmpTruthFlags, cmpViewItems, cmpTruthItems,
        cmpViewHp, cmpTruthHp;
    static double sumViewErr, sumTruthErr, maxViewErr, maxTruthErr;

    static void compareEnemy(Snap s, long t) {
        if (shadowT == null || s.enemy == null) {
            return;
        }
        int i = shadowAt(t);
        if (i < 0) {
            return;
        }
        Snap.Enemy c = s.enemy, v = shadowView[i], tr = shadowTruth[i];
        if (v == null || tr == null) {
            return;
        }
        cmpN++;
        double ev = Geometry.hypot(c.x - v.x, c.y - v.y, c.z - v.z), et = Geometry.hypot(c.x - tr.x, c.y - tr.y, c.z - tr.z);
        sumViewErr += ev;
        sumTruthErr += et;
        maxViewErr = Math.max(maxViewErr, ev);
        maxTruthErr = Math.max(maxTruthErr, et);
        cmpViewPos += ev < 1e-6 ? 1 : 0;
        cmpTruthPos += et < 1e-6 ? 1 : 0;
        cmpViewYaw += Math.abs(Geometry.wrap(c.yaw - v.yaw)) < 1e-6 ? 1 : 0;
        cmpTruthYaw += Math.abs(Geometry.wrap(c.yaw - tr.yaw)) < 1e-6 ? 1 : 0;
        cmpViewFlags += (c.flags8 == v.flags8 && (c.flags0 & 8) == (v.flags0 & 8)) ? 1 : 0;
        cmpTruthFlags += (c.flags8 == tr.flags8 && (c.flags0 & 8) == (tr.flags0 & 8)) ? 1 : 0;
        cmpViewItems += java.util.Objects.equals(c.held, v.held) && java.util.Objects.equals(c.offhand, v.offhand) && c.heldCrossbowLoaded == v.heldCrossbowLoaded ? 1 : 0;
        cmpTruthItems += java.util.Objects.equals(c.held, tr.held) && java.util.Objects.equals(c.offhand, tr.offhand) && c.heldCrossbowLoaded == tr.heldCrossbowLoaded ? 1 : 0;
        cmpViewHp += c.health != null && v.health != null && Math.abs(c.health - v.health) < 1e-4 ? 1 : 0;
        cmpTruthHp += c.health != null && tr.health != null && Math.abs(c.health - tr.health) < 1e-4 ? 1 : 0;
    }

    /** replaces the client's view of the enemy with the shadow's, keeping its id and kind */
    static void substitute(Snap s, long t) {
        if (shadowMode == null || shadowT == null) {
            return;
        }
        int i = shadowAt(t);
        Snap.Enemy src = i < 0 ? null : shadowMode.equals("view") ? shadowView[i] : shadowTruth[i];
        if (src == null || s.enemy == null) {
            if (s.enemy != null) {
                subMissing++;
            }
            return;
        }
        Snap.Enemy e = new Snap.Enemy();
        e.x = src.x;
        e.y = src.y;
        e.z = src.z;
        e.yaw = src.yaw;
        e.flags0 = src.flags0;
        e.flags8 = src.flags8;
        e.health = src.health;
        e.held = src.held;
        e.heldCrossbowLoaded = src.heldCrossbowLoaded;
        e.offhand = src.offhand;
        e.id = s.enemy.id;
        e.type = s.enemy.type;
        s.enemy = e;
    }

    static Snap snapAt(JsonArray rec, int index, boolean observation) {
        Snap s = snap(rec.get(index).getAsJsonArray());
        JsonElement last = rec.get(rec.size() - 1);
        if (shadowT != null && last.isJsonPrimitive() && last.getAsJsonPrimitive().isNumber()) {
            long t = last.getAsLong();
            if (observation) {
                compareEnemy(s, t);
            }
            substitute(s, t);
        }
        return s;
    }

    static String str(JsonElement e) {
        return e == null || e.isJsonNull() ? null : e.getAsString();
    }

    // ------------------------------------------------------------------ the comparison
    public static void main(String[] args) throws IOException {
        if (args.length >= 5) {
            loadShadow(args[4]);
            shadowMode = System.getenv("REPLAY_SHADOW_MODE");
            if (shadowMode != null && shadowMode.isBlank()) {
                shadowMode = null;
            }
            String off = System.getenv("REPLAY_SHADOW_OFFSET");
            shadowOffset = off == null ? 0 : Long.parseLong(off);
        }
        List<JsonArray> recs = new ArrayList<>();
        try (BufferedReader r = Files.newBufferedReader(Path.of(args[0]), StandardCharsets.UTF_8)) {
            for (String line; (line = r.readLine()) != null; ) {
                if (!line.isBlank()) {
                    recs.add(JsonParser.parseString(line).getAsJsonArray());
                }
            }
        }
        ReplayBody body = new ReplayBody();
        Fighter f = null;
        int dims = 0;
        long[] exact = null, close = null;
        double[] maxDiff = null;
        int[] worstFrame = null;
        long[] active = null;
        int frames = 0, frameAllExact = 0, frameAllClose = 0;
        int lookChecks = 0, lookAgree = 0, slotAgree = 0, sprintAgree = 0;
        List<double[]> javaObs = new ArrayList<>();   // the Java observation at each decision (last 'o' before each 'a')
        List<double[]> bridgeObs = new ArrayList<>();
        double[] lastJava = null, lastBridge = null;
        Snap pendingCheck = null;
        boolean pendingSprint = false;
        for (JsonArray rec : recs) {
            String kind = rec.get(0).getAsString();
            if (pendingCheck != null && rec.size() > 2 && rec.get(2).isJsonArray() && !kind.equals("m")) {
                // after an act(): the client's next state must show the same look, slot and sprint key as the Java act
                Snap next = snap(rec.get(2).getAsJsonArray());
                lookChecks++;
                if (Math.abs(next.yaw - pendingCheck.yaw) < 1e-9 && Math.abs(next.pitch - pendingCheck.pitch) < 1e-9) {
                    lookAgree++;
                }
                if (next.slot == pendingCheck.slot) {
                    slotAgree++;
                }
                if (next.sprintControl == pendingSprint) {
                    sprintAgree++;
                }
                pendingCheck = null;
            }
            switch (kind) {
                case "c" -> {
                    body.cur = snap(rec.get(3).getAsJsonArray());
                    f = new Fighter(body);
                }
                case "f" -> {
                    JsonObject o = rec.get(2).getAsJsonObject();
                    f.setFairHealth(o.get("on").getAsBoolean(), o.get("kind").getAsString(), o.get("naturalRegen").getAsBoolean());
                }
                case "m" -> {
                    JsonObject o = rec.get(2).getAsJsonObject();
                    MapBlocks m = new MapBlocks();
                    m.x0 = o.get("x0").getAsInt();
                    m.y0 = o.get("y0").getAsInt();
                    m.z0 = o.get("z0").getAsInt();
                    m.nx = o.get("nx").getAsInt();
                    m.ny = o.get("ny").getAsInt();
                    m.nz = o.get("nz").getAsInt();
                    JsonArray pal = o.get("palette").getAsJsonArray();
                    m.names = new String[pal.size()];
                    m.solids = new boolean[pal.size()];
                    for (int i = 0; i < pal.size(); i++) {
                        String[] parts = pal.get(i).getAsString().split("\\|");
                        m.names[i] = parts[0];
                        m.solids[i] = parts.length > 1 && parts[1].equals("block");
                    }
                    String[] cs = o.get("codes").getAsString().split(",");
                    m.codes = new int[cs.length];
                    for (int i = 0; i < cs.length; i++) {
                        m.codes[i] = Integer.parseInt(cs[i]);
                    }
                    body.map = m;
                }
                case "t" -> {
                    body.cur = snapAt(rec, 2, false);
                    f.tickAll();
                }
                case "e" -> {
                    body.cur = snapAt(rec, 4, false);
                    JsonObject d = rec.get(3).getAsJsonObject();
                    switch (rec.get(2).getAsString()) {
                        case "swing" -> f.onSwing(d.get("enemy").getAsBoolean());
                        case "dead" -> f.onDead(d.get("enemy").getAsBoolean());
                        case "equip" -> f.onEquip(d.get("enemy").getAsBoolean());
                        case "hurt" -> f.onHurt(d.get("me").getAsBoolean(), d.get("enemy").getAsBoolean());
                        case "collect" -> f.onCollect(d.get("me").getAsBoolean(), d.get("arrow").getAsBoolean());
                        case "sound" -> f.onSound(d.get("name").getAsString(), d.get("x").getAsDouble(), d.get("y").getAsDouble(), d.get("z").getAsDouble());
                        case "cooldown" -> f.onCooldown(d.get("group").getAsString(), d.get("ticks").getAsInt());
                        case "damage" -> f.onDamage(d.get("target").getAsInt(), d.get("source").getAsInt(), str(d.get("directName")),
                            d.get("directId") == null || d.get("directId").isJsonNull() ? null : d.get("directId").getAsInt());
                        case "spawn" -> f.onArrowSpawn(d.get("owner").getAsInt(), d.get("id").getAsInt());
                        default -> { }
                    }
                }
                case "o" -> {
                    body.cur = snapAt(rec, 2, true);
                    JsonObject c = rec.get(3).getAsJsonObject();
                    JsonArray out = rec.get(4).getAsJsonArray();
                    if (dims == 0) {
                        dims = out.size();
                        f.kindInput = dims == Fighter.OBS_DIM + 1;
                        exact = new long[dims];
                        close = new long[dims];
                        maxDiff = new double[dims];
                        worstFrame = new int[dims];
                        active = new long[dims];
                    }
                    double[] js = new double[dims];
                    for (int i = 0; i < dims; i++) {
                        js[i] = out.get(i).getAsDouble();
                    }
                    double[] jv = f.observe(c.get("cx").getAsDouble(), c.get("cz").getAsDouble(), c.get("rt").getAsDouble(), new double[4]);
                    if (String.valueOf(frames).equals(System.getenv("REPLAY_DEBUG"))) {
                        Snap m = body.cur;
                        Snap.Enemy en = m.enemy;
                        double ddx = -Math.sin(m.yaw) * Math.cos(m.pitch), ddy = Math.sin(m.pitch), ddz = -Math.cos(m.yaw) * Math.cos(m.pitch);
                        double t = Geometry.rayBox(m.x, m.y + Geometry.EYE, m.z, ddx, ddy, ddz, en.x - 0.3, en.y, en.z - 0.3, en.x + 0.3, en.y + 1.8, en.z + 0.3);
                        double blk = body.map.raycast(m.x, m.y + Geometry.EYE, m.z, ddx, ddy, ddz, t + 0.01);
                        System.out.printf("DEBUG obs %d: me %.6f %.6f %.6f yaw %.6f pitch %.6f, enemy %.6f %.6f %.6f, box t %.6f, block hit %.6f, js crosshair %s java %s%n",
                            frames, m.x, m.y, m.z, m.yaw, m.pitch, en.x, en.y, en.z, t, blk, js[5], jv[5]);
                        int ex = (int) Math.floor(m.x), ez = (int) Math.floor(m.z);
                        for (int yy = 99; yy <= 103; yy++) {
                            StringBuilder row = new StringBuilder("  y " + yy + ":");
                            for (int xx = Math.min(ex, (int) Math.floor(en.x)) - 1; xx <= Math.max(ex, (int) Math.floor(en.x)) + 1; xx++) {
                                for (int zz = Math.min(ez, (int) Math.floor(en.z)) - 1; zz <= Math.max(ez, (int) Math.floor(en.z)) + 1; zz++) {
                                    if (body.map.solid(xx, yy, zz) && yy > 99) {
                                        row.append(" ").append(xx).append(",").append(zz).append("=").append(body.map.name(xx, yy, zz));
                                    }
                                }
                            }
                            System.out.println(row);
                        }
                    }
                    boolean allExact = true, allClose = true;
                    for (int i = 0; i < dims; i++) {
                        double d = Math.abs(jv[i] - js[i]);
                        if (js[i] != 0) {
                            active[i]++;
                        }
                        if (d <= 1e-9) {
                            exact[i]++;
                        } else {
                            allExact = false;
                        }
                        if (d <= 1e-6) {
                            close[i]++;
                        } else {
                            allClose = false;
                        }
                        if (d > maxDiff[i]) {
                            maxDiff[i] = d;
                            worstFrame[i] = frames;
                        }
                    }
                    frameAllExact += allExact ? 1 : 0;
                    frameAllClose += allClose ? 1 : 0;
                    frames++;
                    lastJava = jv;
                    lastBridge = js;
                }
                case "a" -> {
                    body.cur = snapAt(rec, 2, false);
                    JsonArray a = rec.get(3).getAsJsonArray();
                    int[] act = new int[a.size()];
                    for (int i = 0; i < act.length; i++) {
                        act[i] = a.get(i).getAsInt();
                    }
                    javaObs.add(lastJava);
                    bridgeObs.add(lastBridge);
                    f.act(act);
                    pendingCheck = body.cur.copy();
                    pendingSprint = body.control("sprint");
                }
                case "r" -> {
                    body.cur = snapAt(rec, 2, false);
                    f.reset(rec.get(3).getAsJsonObject().get("stop").getAsBoolean());
                }
                default -> { }
            }
        }
        System.out.printf("recording %s: %d records, %d observations of %d inputs, %d decisions%n", args[0], recs.size(), frames, dims, javaObs.size());
        System.out.printf("observations with every input equal: %d of %d exactly (1e-9), %d of %d within 1e-6%n", frameAllExact, frames, frameAllClose, frames);
        System.out.println("input by input (index name: exact, within 1e-6, frames where it was not 0, max abs difference, worst observation)");
        for (int i = 0; i < dims; i++) {
            System.out.printf("  %3d %-22s %5d %5d %5d  %.3g  %d%n", i, i < NAMES.length ? NAMES[i] : "?", exact[i], close[i], active[i], maxDiff[i], worstFrame[i]);
        }
        System.out.printf("act() parity: the client's next state after %d actions had the same look %d, slot %d, sprint key %d%n",
            lookChecks, lookAgree, slotAgree, sprintAgree);
        if (shadowT != null) {
            System.out.printf("shadow source %s (offset %d ms), enemy views the shadow had no line for: %d%n",
                shadowMode == null ? "not substituted" : shadowMode, shadowOffset, subMissing);
            System.out.printf("enemy as the mineflayer client saw it, at %d observation moments, against the mod's packet view and the server's state:%n", cmpN);
            System.out.printf("  same position %d and %d, mean distance %.4f and %.4f blocks, max %.3f and %.3f%n", cmpViewPos, cmpTruthPos,
                sumViewErr / Math.max(cmpN, 1), sumTruthErr / Math.max(cmpN, 1), maxViewErr, maxTruthErr);
            System.out.printf("  same yaw %d and %d, same hand and sprint flags %d and %d, same items %d and %d, same health %d and %d%n",
                cmpViewYaw, cmpTruthYaw, cmpViewFlags, cmpTruthFlags, cmpViewItems, cmpTruthItems, cmpViewHp, cmpTruthHp);
        }

        if (args.length >= 3) {
            decisions(args[1], args[2], args.length >= 4 ? args[3] : null, javaObs, bridgeObs, dims);
        }
    }

    /** Masked top choice per head, Java observation against the bridge's, with Python's mask and strategy inputs. */
    static void decisions(String pyFile, String modelFile, String blockerFile, List<double[]> javaObs, List<double[]> bridgeObs, int dims) throws IOException {
        fnn.fight.Skills skills = null;
        if (blockerFile != null) {
            try (FileInputStream in = new FileInputStream(blockerFile)) {
                skills = new fnn.fight.Skills(new fnn.fight.Skills.Blocker(PolicyNet.load(in), new java.util.Random(1)));
            }
        }
        int fullSame = 0, plainRows = 0, gateRows = 0, shootRows = 0, shieldRows = 0, shieldOtherHeadsSame = 0,
            shieldPicks = 0, shieldPicksAllowed = 0, shieldHeadsUntouched = 0;
        double shieldPickProb = 0, shieldPickExpected = 0;
        PolicyNet net;
        try (FileInputStream in = new FileInputStream(modelFile)) {
            net = PolicyNet.load(in);
        }
        List<JsonObject> steps = new ArrayList<>();
        for (String line : Files.readAllLines(Path.of(pyFile), StandardCharsets.UTF_8)) {
            JsonObject o = JsonParser.parseString(line).getAsJsonObject();
            if (o.has("obs")) {
                steps.add(o);
            }
        }
        int n = Math.min(steps.size(), javaObs.size());
        // the ported strategy runtime (fight.StrategyRuntime, AXE-G70-X145's knobs) on the bridge's observations
        fnn.fight.StrategyRuntime rt = new fnn.fight.StrategyRuntime(List.of("L", "G"), "out_of_arrows", 20, 20, 100, 3, 2);
        int inputsSame = 0, maskSame = 0, javaWider = 0, pythonWider = 0;
        int all = 0, bridgeMatchesPython = 0, sampledAllowed = 0;
        int[] perHead = new int[net.heads.length];
        double maxObsVsPython = 0;
        double sumTv = 0;
        for (int i = 0; i < n; i++) {
            JsonObject s = steps.get(i);
            JsonArray po = s.get("obs").getAsJsonArray();
            JsonArray pm = s.get("mask").getAsJsonArray();
            JsonArray pa = s.get("action").getAsJsonArray();
            boolean[] mask = new boolean[pm.size()];
            for (int k = 0; k < mask.length; k++) {
                mask[k] = pm.get(k).getAsInt() == 1;
            }
            float[] fromPython = new float[dims];
            float[] fromJava = new float[dims];
            float[] fromBridge = new float[dims];
            for (int k = 0; k < dims; k++) {
                fromPython[k] = po.get(k).getAsFloat();
                boolean strategy = k >= dims - 4;
                fromJava[k] = strategy ? fromPython[k] : (float) javaObs.get(i)[k];
                fromBridge[k] = strategy ? fromPython[k] : (float) bridgeObs.get(i)[k];
                maxObsVsPython = Math.max(maxObsVsPython, Math.abs(fromBridge[k] - fromPython[k]));
            }
            double[] in4 = new double[4];
            double[] raw32 = new double[dims];
            for (int k = 0; k < dims; k++) {
                raw32[k] = fromBridge[k];
            }
            boolean[] jm = rt.step(raw32, in4);
            if (skills != null) {
                boolean[] full = skills.apply(raw32, jm.clone(), rt.rulesOf(rt.letter()));
                switch (skills.last) {
                    case "gate" -> gateRows++;
                    case "shoot" -> shootRows++;
                    case "shield" -> shieldRows++;
                    default -> plainRows++;
                }
                if (!skills.last.equals("shield")) {
                    fullSame += java.util.Arrays.equals(full, mask) ? 1 : 0;
                } else {
                    // the blocker samples: its 3 heads hold a random pick in Python's mask, the rest must match exactly
                    int[] expertHeads = {4, 5, 7};
                    boolean others = true;
                    int at = 0;
                    for (int h = 0; h < net.heads.length; h++) {
                        boolean expert = h == 4 || h == 5 || h == 7;
                        for (int k = at; k < at + net.heads[h]; k++) {
                            if (!expert && full[k] != mask[k]) {
                                others = false;
                            }
                        }
                        if (expert) {
                            int allowed = 0, pick = -1;
                            for (int k = at; k < at + net.heads[h]; k++) {
                                if (mask[k]) {
                                    allowed++;
                                    pick = k;
                                }
                            }
                            boolean preSingle = true;
                            int preAllowed = 0;
                            for (int k = at; k < at + net.heads[h]; k++) {
                                preAllowed += jm[k] ? 1 : 0;
                            }
                            if (allowed == 1 && preAllowed > 1) {
                                shieldPicks++;
                                if (skills.blocker.lastMask[pick]) {
                                    shieldPicksAllowed++;
                                }
                                double[] pb = soft(skills.blocker.lastLogits, skills.blocker.lastMask, at, net.heads[h]);
                                shieldPickProb += pb[pick - at];
                                for (double q : pb) {
                                    shieldPickExpected += q * q;  // the same quantity if Python drew from this distribution
                                }
                            } else {
                                boolean same = true;
                                for (int k = at; k < at + net.heads[h]; k++) {
                                    same &= mask[k] == jm[k];
                                }
                                shieldHeadsUntouched += same ? 1 : 0;
                            }
                        }
                        at += net.heads[h];
                    }
                    shieldOtherHeadsSame += others ? 1 : 0;
                }
            }
            boolean same4 = true;
            for (int k = 0; k < 4; k++) {
                same4 &= Math.abs(in4[k] - po.get(dims - 4 + k).getAsDouble()) < 1e-6;
            }
            inputsSame += same4 ? 1 : 0;
            boolean mSame = true, wider = false, narrower = false;
            for (int k = 0; k < mask.length; k++) {
                if (jm[k] != mask[k]) {
                    mSame = false;
                    if (jm[k]) {
                        wider = true;
                    } else {
                        narrower = true;
                    }
                }
            }
            maskSame += mSame ? 1 : 0;
            javaWider += wider ? 1 : 0;
            pythonWider += narrower ? 1 : 0;
            float[] lj = net.logits(fromJava);
            float[] lb = net.logits(fromBridge);
            int[] aj = net.argmax(lj, mask);
            int[] ab = net.argmax(lb, mask);
            int[] ap = net.argmax(net.logits(fromPython), mask);
            boolean same = true, sameBp = true;
            for (int h = 0; h < aj.length; h++) {
                if (aj[h] == ab[h]) {
                    perHead[h]++;
                } else {
                    same = false;
                }
                sameBp &= ab[h] == ap[h];
            }
            all += same ? 1 : 0;
            bridgeMatchesPython += sameBp ? 1 : 0;
            boolean ok = true;
            int at = 0;
            for (int h = 0; h < net.heads.length; h++) {
                ok &= mask[at + pa.get(h).getAsInt()];
                at += net.heads[h];
            }
            sampledAllowed += ok ? 1 : 0;
            sumTv += tv(net, lj, lb, mask);
        }
        StringBuilder ph = new StringBuilder();
        for (int h = 0; h < perHead.length; h++) {
            ph.append(h == 0 ? "" : " ").append(perHead[h]);
        }
        System.out.printf("decisions: %d aligned with the Python run (bridge observation vs Python's recorded one, max abs difference %.3g, the float32 cast)%n", n, maxObsVsPython);
        System.out.printf("  masked top choice on all 11 heads, Java observation vs bridge observation: %d of %d (per head %s)%n", all, n, ph);
        System.out.printf("  same check, bridge observation vs Python's own observation: %d of %d%n", bridgeMatchesPython, n);
        System.out.printf("  mean total variation between the two action distributions, summed over heads: %.3g%n", sumTv / Math.max(n, 1));
        System.out.printf("  Python's sampled actions allowed by its own mask: %d of %d%n", sampledAllowed, n);
        System.out.printf("strategy runtime port: strategy inputs equal on %d of %d decisions, whole mask equal on %d; where they differ the%n"
            + "  Java strategy mask allows more on %d decisions (the skill experts narrow Python's) and less on %d%n", inputsSame, n, maskSame, javaWider, pythonWider);
        if (skills != null) {
            System.out.printf("skill layer port: %d decisions with no expert, %d shield gate, %d shooting expert, %d shielding expert%n",
                plainRows, gateRows, shootRows, shieldRows);
            System.out.printf("  whole mask (strategy and skills) equal to Python's: %d of %d decisions without the shielding expert%n",
                fullSame, n - shieldRows);
            System.out.printf("  shielding expert decisions: the 8 heads it does not touch equal on %d of %d, its sampled picks (turn, look, shield)%n"
                + "  allowed by the Java blocker's own mask on %d of %d, mean probability the Java blocker gives Python's pick %.3f%n"
                + "  (expected %.3f if Python sampled from the same distribution), heads left to the network where the pick was not%n"
                + "  allowed by the letter's mask %d%n",
                shieldOtherHeadsSame, shieldRows, shieldPicksAllowed, shieldPicks, shieldPicks == 0 ? 0 : shieldPickProb / shieldPicks,
                shieldPicks == 0 ? 0 : shieldPickExpected / shieldPicks, shieldHeadsUntouched);
        }
    }

    static double tv(PolicyNet net, float[] a, float[] b, boolean[] mask) {
        double sum = 0;
        int at = 0;
        for (int h : net.heads) {
            double[] pa = soft(a, mask, at, h), pb = soft(b, mask, at, h);
            for (int k = 0; k < h; k++) {
                sum += Math.abs(pa[k] - pb[k]) / 2;
            }
            at += h;
        }
        return sum;
    }

    static double[] soft(float[] z, boolean[] mask, int at, int n) {
        double m = Double.NEGATIVE_INFINITY;
        for (int k = 0; k < n; k++) {
            if (mask[at + k]) {
                m = Math.max(m, z[at + k]);
            }
        }
        double s = 0;
        double[] p = new double[n];
        for (int k = 0; k < n; k++) {
            p[k] = mask[at + k] ? Math.exp(z[at + k] - m) : 0;
            s += p[k];
        }
        for (int k = 0; k < n; k++) {
            p[k] /= s;
        }
        return p;
    }

    static String[] names() {
        List<String> n = new ArrayList<>(List.of("yawErr", "pitchErr", "dist", "reachDist", "dy", "crosshair", "myVelF",
            "myVelR", "myVelY", "enemyVelF", "enemyVelR", "enemyVelY", "onGround", "enemyOnGround", "hp", "enemyHp", "charge",
            "enemyCharge", "axe", "sword", "enemyAxe", "enemySword", "shieldUp", "shieldActive", "shieldCooldown",
            "enemyShieldUp", "enemyShieldActive", "enemyShieldCooldown", "enemyFacing", "enemyFacingAngle", "enemySprinting",
            "sinceIHit", "sinceHitMe", "sinceShieldDisabled", "enemySinceSwing", "sinceEnemyWhiff", "combo", "posF", "posR",
            "wallDist", "sprinting", "roundTime", "prevMove", "prevStrafe", "prevSprint", "prevJump", "prevYaw", "prevAttack",
            "prevUse"));
        for (int i = 0; i < 49; i++) {
            n.add("grid" + i);
        }
        n.addAll(List.of("lavaDist", "lavaSin", "lavaCos", "crossbow", "crossbowLoaded", "crossbowCharge", "arrows",
            "enemyCrossbow", "bow", "bowDraw", "enemyBow", "enemyRangedUse", "dist32", "leadYawErr", "leadPitchErr",
            "aimWidths", "flightTicks", "enemyStill", "clearShot", "arrowNear", "arrowFwd", "arrowRight", "enemyLoaded",
            "kindMob", "strategy0", "strategy1", "strategy2", "strategy3"));
        return n.toArray(new String[0]);
    }
}
