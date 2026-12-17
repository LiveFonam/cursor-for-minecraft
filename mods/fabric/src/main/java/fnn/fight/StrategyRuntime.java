package fnn.fight;

import java.util.List;

/**
 * Port of pvpbot/strategies.py StrategyRuntime for the letters the bundled networks play: the 4 strategy inputs and the
 * action mask of a letter's rules and knobs. The L1 Sharpshooter variants (L, then the melee letter G) have no rules,
 * the X1 blocker's letter X has no_melee, no_ranged and no_opening. The crossbow_only, auto_reload and aim_wait rules
 * of the drill letters are not ported. AXEBOT_SHIELD_HOLD is off, its default. The skill experts are a separate layer.
 */
public final class StrategyRuntime {
    // action layout, strategies.py OFFSETS
    static final int[] DIMS = {3, 3, 2, 2, 18, 15, 3, 2, 5, 2, 2};
    static final int[] OFF = new int[DIMS.length + 1];
    static {
        for (int i = 0; i < DIMS.length; i++) {
            OFF[i + 1] = OFF[i] + DIMS[i];
        }
    }
    static final int JUMP = 3, YAW = 4, PITCH = 5, ATTACK = 6, USE = 7, WEAPON = 8, LOCK = 10;
    static final int AXE = 1, SWORD = 2, CROSSBOW = 3, BOW = 4;
    static final int FINE_STEPS = 4;
    static final double FINE_AIM_BLOCKS = 9, SWORD_RULE_CLOSE = 5.0;
    static final int OPENING_LOAD_STEPS = 20;
    static final double OPENING_LOAD_BLOCKS = 6;
    static final int MAX_STEPS = 600;
    // observation columns
    static final int OBS_DIST = 2, OBS_HOLDING_AXE = 18, OBS_HOLDING_SWORD = 19, OBS_MY_SHIELD_CD = 24,
        OBS_ENEMY_SHIELD_UP = 25, OBS_ENEMY_SHIELD_CD = 27, OBS_ROUND_TIME = 41, OBS_LAST_USE = 48,
        OBS_HOLDING_CROSSBOW = 101, OBS_CROSSBOW_LOADED = 102, OBS_CROSSBOW_CHARGE = 103, OBS_ARROWS = 104,
        OBS_HOLDING_BOW = 106, OBS_BOW_DRAW = 107, OBS_TRUE_DIST = 110;

    public final List<String> phases;    // first letter, then the letter after the switch
    public final String switchOn;        // "out_of_arrows", "patience" or null
    public final int jumpAfter, rush, patience, arrowReserve, swordRule;
    /** strategies.py FAMILIES[letter]["rules"], by letter */
    public final java.util.Map<String, java.util.Set<String>> rules;

    // per round state
    int phase;
    double switchedAt, minDist = 99, t = Double.NaN;
    int loadedFor;
    boolean shieldSeen, started;

    public StrategyRuntime(List<String> phases, String switchOn, int jumpAfter, int rush, int patience, int arrowReserve, int swordRule) {
        this(phases, switchOn, jumpAfter, rush, patience, arrowReserve, swordRule, java.util.Map.of());
    }

    public StrategyRuntime(List<String> phases, String switchOn, int jumpAfter, int rush, int patience, int arrowReserve,
                           int swordRule, java.util.Map<String, java.util.Set<String>> rules) {
        this.rules = rules;
        this.phases = phases;
        this.switchOn = switchOn;
        this.jumpAfter = jumpAfter;
        this.rush = rush;
        this.patience = patience;
        this.arrowReserve = arrowReserve;
        this.swordRule = swordRule;
    }

    /** Updates from the newest raw observation (its last 4 numbers are ignored) and returns the mask; inputs[4] gets the strategy inputs. */
    public boolean[] step(double[] o, double[] inputs) {
        double now = o[OBS_ROUND_TIME] * MAX_STEPS;
        if (!started || now < t - 1) {
            phase = 0;
            switchedAt = 0;
            minDist = 99;
            loadedFor = 0;
            shieldSeen = false;
            started = true;
        }
        t = now;
        loadedFor = o[OBS_CROSSBOW_LOADED] >= 0.5 ? loadedFor + 1 : 0;
        shieldSeen = shieldSeen || o[OBS_ENEMY_SHIELD_UP] > 0.5 || o[OBS_ENEMY_SHIELD_CD] > 0;
        double dist = o[OBS_DIST] * 8;
        minDist = Math.min(minDist, dist);
        if (phase == 0 && phases.size() > 1) {
            boolean broke = o[OBS_MY_SHIELD_CD] > 0 || o[OBS_ENEMY_SHIELD_CD] > 0;
            boolean gaveUp = patience > 0 && t >= patience && minDist > 5;
            boolean empty = o[OBS_ARROWS] <= 0 && o[OBS_CROSSBOW_LOADED] < 0.5;
            if (("shield_break".equals(switchOn) && broke) || ("patience".equals(switchOn) && gaveUp)
                || ("out_of_arrows".equals(switchOn) && empty)) {
                phase = 1;
                switchedAt = t;
            }
        }
        inputs[0] = phase;
        inputs[1] = Math.min((t - switchedAt) / MAX_STEPS, 1.0);
        inputs[2] = t < rush ? 1 : 0;
        inputs[3] = t >= jumpAfter ? 1 : 0;
        return mask(o);
    }

    public String letter() {
        return phases.get(phase);
    }

    public java.util.Set<String> rulesOf(String letter) {
        return rules.getOrDefault(letter, java.util.Set.of());
    }

    boolean[] mask(double[] o) {
        boolean[] m = new boolean[OFF[OFF.length - 1]];
        java.util.Arrays.fill(m, true);
        java.util.Set<String> r = rulesOf(letter());
        boolean holdingCrossbow = o[OBS_HOLDING_CROSSBOW] > 0.5;
        boolean holdingBow = o[OBS_HOLDING_BOW] > 0.5;
        if (r.contains("no_shield") && !(holdingCrossbow || holdingBow)) {
            m[OFF[USE] + 1] = false;
        }
        if (r.contains("no_axe")) {
            m[OFF[WEAPON] + AXE] = false;
        }
        if (swordRule > 0 && shieldSeen) {
            if (o[OBS_ENEMY_SHIELD_CD] > 0) {
                m[OFF[WEAPON] + AXE] = false;
                if (o[OBS_HOLDING_AXE] > 0.5) {
                    m[OFF[ATTACK] + 1] = false;
                    m[OFF[ATTACK] + 2] = false;
                }
                if (swordRule >= 2 && o[OBS_DIST] * 8 <= SWORD_RULE_CLOSE) {
                    m[OFF[WEAPON] + CROSSBOW] = false;
                    m[OFF[WEAPON] + BOW] = false;
                    if (holdingCrossbow || holdingBow) {
                        m[OFF[USE] + 1] = false;
                    }
                }
            } else {
                m[OFF[WEAPON] + SWORD] = false;
                if (o[OBS_HOLDING_SWORD] > 0.5) {
                    m[OFF[ATTACK] + 1] = false;
                    m[OFF[ATTACK] + 2] = false;
                }
            }
        }
        if (t < jumpAfter) {
            m[OFF[JUMP] + 1] = false;
        }
        if (o[OBS_TRUE_DIST] * 32 <= FINE_AIM_BLOCKS) {
            for (int k = 0; k < FINE_STEPS; k++) {
                m[OFF[YAW + 1] - FINE_STEPS + k] = false;
                m[OFF[PITCH + 1] - FINE_STEPS + k] = false;
            }
        }
        boolean drawing = o[OBS_BOW_DRAW] > 0;
        if (holdingBow && !drawing && Math.round(o[OBS_ARROWS] * 6) <= arrowReserve) {
            m[OFF[USE] + 1] = false;
        }
        if (!(holdingCrossbow || holdingBow)) {
            m[OFF[LOCK] + 1] = false;
        }
        if (holdingCrossbow || holdingBow) {
            m[OFF[ATTACK] + 1] = false;
            m[OFF[ATTACK] + 2] = false;
        }
        if (r.contains("no_melee")) {
            m[OFF[ATTACK] + 1] = false;
            m[OFF[ATTACK] + 2] = false;
        }
        double dist = o[OBS_DIST] * 8;
        boolean charging = o[OBS_CROSSBOW_CHARGE] > 0;
        if (r.contains("no_ranged")) {
            m[OFF[WEAPON] + CROSSBOW] = false;
            m[OFF[WEAPON] + BOW] = false;
        }
        if (holdingCrossbow && o[OBS_CROSSBOW_LOADED] >= 0.5 && charging) {
            m[OFF[USE]] = true;
            m[OFF[USE] + 1] = false;
        }
        if (!r.contains("no_opening") && t < OPENING_LOAD_STEPS && o[OBS_CROSSBOW_LOADED] < 0.5 && o[OBS_ARROWS] > 0 && (dist > OPENING_LOAD_BLOCKS || charging)) {
            for (int k = OFF[WEAPON]; k < OFF[WEAPON + 1]; k++) {
                m[k] = false;
            }
            m[OFF[WEAPON] + CROSSBOW] = true;
            m[OFF[WEAPON]] = holdingCrossbow;
            m[OFF[USE]] = false;
            m[OFF[USE] + 1] = false;
            boolean charged = o[OBS_CROSSBOW_CHARGE] >= 1.0;
            boolean staleHold = !charging && o[OBS_LAST_USE] >= 0.5;
            m[OFF[USE] + (holdingCrossbow && !charged && !staleHold ? 1 : 0)] = true;
        }
        return m;
    }
}
