package fnn.fight;

import static fnn.fight.StrategyRuntime.OFF;

import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import fnn.net.PolicyNet;

/**
 * Port of pvpbot/skills.py Skills.apply as play.py runs it (every AXEBOT switch at its default): the shield gate, the
 * shooting expert (LockShooter, scripted) and the shielding expert (the X1 block drill network). Each expert works
 * through the mask: in its moments the mask of each handed over decision allows only the expert's choice, when the
 * letter's own mask allows that choice. The breaker, preload, break and shoot and follow up experts are off by default
 * and are not ported.
 */
public final class Skills {
    static final double RANGE = 4.5;
    static final int YAW = 4, PITCH = 5, ATTACK = 6, USE = 7, WEAPON = 8, LOCK = 10;
    static final int AXE_CHOICE = 1, CROSSBOW_CHOICE = 3, BOW_CHOICE = 4;
    static final int OBS_HOLDING_CROSSBOW = 101, OBS_ENEMY_CROSSBOW = 105, OBS_HOLDING_BOW = 106, OBS_ENEMY_BOW = 108,
        OBS_ENEMY_RANGED_USE = 109, OBS_TRUE_DIST = 110, OBS_ENEMY_SHIELD_UP = 25, OBS_ENEMY_FACING_ANGLE = 29;

    public final Blocker blocker;
    /** What the last apply() did, for the tests: "shoot", "shield", "gate" or "" */
    public String last = "";
    public int[] lastExpertAction;
    public boolean[] lastExpertMask;

    public Skills(Blocker blocker) {
        this.blocker = blocker;
    }

    /** aim.py hold_fire: their shield is raised and faces us (within the 90 degree blocking angle) */
    static boolean holdFire(double[] raw) {
        return raw[OBS_ENEMY_SHIELD_UP] > 0.5 && Math.abs(raw[OBS_ENEMY_FACING_ANGLE]) <= 0.5;
    }

    static boolean only(boolean[] m, int dim, int choice) {
        int c = OFF[dim] + choice;
        if (!m[c]) {
            return false;
        }
        for (int k = OFF[dim]; k < OFF[dim + 1]; k++) {
            m[k] = false;
        }
        m[c] = true;
        return true;
    }

    /** raw: the observation with the strategy inputs, as float32 values. mask: the letter's mask, changed in place. */
    public boolean[] apply(double[] raw, boolean[] mask, Set<String> rules) {
        last = "";
        lastExpertAction = null;
        double dist = raw[OBS_TRUE_DIST] * 32;
        boolean ranged = raw[OBS_HOLDING_CROSSBOW] > 0.5 || raw[OBS_HOLDING_BOW] > 0.5;
        boolean enemyRanged = raw[OBS_ENEMY_CROSSBOW] > 0.5 || raw[OBS_ENEMY_BOW] > 0.5 || raw[OBS_ENEMY_RANGED_USE] > 0.5;
        boolean shoot = ranged && dist >= RANGE && !rules.contains("no_ranged");
        // the shield gate (DEC-116, on by default): a raised shield facing us far out, no shot into it
        if (holdFire(raw) && dist >= RANGE) {
            shoot = false;
            last = "gate";
            if (ranged) {
                only(mask, WEAPON, AXE_CHOICE);
            } else {
                boolean[] w = new boolean[OFF[WEAPON + 1] - OFF[WEAPON]];
                System.arraycopy(mask, OFF[WEAPON], w, 0, w.length);
                mask[OFF[WEAPON] + CROSSBOW_CHOICE] = false;
                mask[OFF[WEAPON] + BOW_CHOICE] = false;
                boolean any = false;
                for (int k = OFF[WEAPON]; k < OFF[WEAPON + 1]; k++) {
                    any |= mask[k];
                }
                if (!any) {
                    System.arraycopy(w, 0, mask, OFF[WEAPON], w.length);
                }
            }
        }
        boolean shield = !ranged && enemyRanged && dist >= RANGE && !rules.contains("no_shield");
        if (shoot) {
            last = "shoot";
            force(mask, lockShooter(raw), new int[]{YAW, PITCH, USE, LOCK});
        } else if (shield) {
            last = "shield";
            force(mask, blocker.act(raw), new int[]{YAW, PITCH, USE});
        }
        return mask;
    }

    void force(boolean[] mask, int[] act, int[] dims) {
        lastExpertAction = act;
        for (int d : dims) {
            int c = OFF[d] + act[d];
            if (mask[c]) {
                for (int k = OFF[d]; k < OFF[d + 1]; k++) {
                    mask[k] = false;
                }
                mask[c] = true;
            }
        }
    }

    /**
     * skills.py LockShooter: lock aim always, load whenever empty (let go once loaded, a shot needs a fresh press),
     * shoot only when the aim is inside the target's width and the line is clear. A bow is drawn to full and let go
     * when aimed.
     */
    static int[] lockShooter(double[] raw) {
        int[] a = new int[StrategyRuntime.DIMS.length];
        a[YAW] = 6;
        a[PITCH] = 5;
        a[LOCK] = 1;
        boolean bow = raw[106] > 0.5;
        boolean loaded = raw[102] > 0.5;
        boolean charging = raw[103] > 0;
        boolean held = raw[48] > 0.5;
        boolean aimed = raw[113] * 5 < 1 && raw[116] > 0.5;
        int crossbowUse = !loaded ? (held && !charging ? 0 : 1) : (held ? 0 : (aimed ? 1 : 0));
        boolean drawn = raw[107] >= 1.0;
        int bowUse = drawn && aimed ? 0 : 1;
        a[USE] = bow ? bowUse : crossbowUse;
        return a;
    }

    /**
     * The shielding expert: the X1 block drill network as versions.Player plays it. It sees the observation without
     * the kind input (125 numbers), with its own strategy inputs and mask (letter X: no melee, no ranged weapons, no
     * crossbow opening), and samples its action.
     */
    public static final class Blocker {
        public final PolicyNet net;
        final StrategyRuntime runtime;
        final Random rng;
        public boolean[] lastMask;
        public float[] lastLogits;

        public Blocker(PolicyNet net, Random rng) {
            this.net = net;
            this.rng = rng;
            this.runtime = new StrategyRuntime(List.of("X"), null, 0, 0, 0, 1, 0,
                Map.of("X", Set.of("no_melee", "no_ranged", "no_opening")));
        }

        public int[] act(double[] raw126) {
            double[] raw = new double[net.obsDim];
            int kindAt = 121;
            for (int i = 0, j = 0; i < raw126.length; i++) {
                if (raw126.length == net.obsDim + 1 && i == kindAt) {
                    continue;
                }
                raw[j++] = raw126[i];
            }
            double[] inputs = new double[4];
            boolean[] mask = runtime.step(raw, inputs);
            for (int k = 0; k < 4; k++) {
                raw[raw.length - 4 + k] = (float) inputs[k];
            }
            float[] x = new float[raw.length];
            for (int i = 0; i < raw.length; i++) {
                x[i] = (float) raw[i];
            }
            lastMask = mask;
            lastLogits = net.logits(x);
            return net.sample(lastLogits, mask, rng);
        }

        public static Blocker load(Random rng) throws IOException {
            return new Blocker(Models.load("x1-blocker"), rng);
        }
    }
}
