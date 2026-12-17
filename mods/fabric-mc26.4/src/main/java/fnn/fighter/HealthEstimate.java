package fnn.fighter;

/** bridge/fair_health.js: the bot's own estimate of the enemy's health from what it saw (DEC-076). */
public final class HealthEstimate {
    // armor, toughness, protection, health per kind (fair_health.js ENEMY_KINDS)
    private static final java.util.Map<String, double[]> KINDS = java.util.Map.of(
        "player", new double[]{20, 8, 0, 20},
        "minus", new double[]{0, 0, 0, 10},
        "basic", new double[]{3, 0, 0, 20},
        "plus", new double[]{22, 8, 0, 20},
        "ultimate", new double[]{22, 8, 12, 21.6},
        "apex", new double[]{22, 8, 12, 17},
        "gad", new double[]{22, 8, 12, 17},
        "skeleton", new double[]{0, 0, 0, 20},
        "skeleton_power", new double[]{0, 0, 0, 20},
        "pillager", new double[]{0, 0, 0, 24});
    public static final int EAT_TICKS = 32;
    private static final int NATURAL_REGEN_TICKS = 80;

    public boolean naturalRegen;
    private String kind = "player";
    private double max, hp, absorption, last;
    private int window, regenLeft, regenEvery = 25, resistLeft, sinceRegen;

    public HealthEstimate() {
        reset("player");
    }

    public void reset(String k) {
        kind = KINDS.containsKey(k) ? k : "player";
        double[] d = KINDS.get(kind);
        max = d[3];
        hp = d[3];
        absorption = 0;
        last = 0;
        window = 0;
        regenLeft = 0;
        regenEvery = 25;
        resistLeft = 0;
        sinceRegen = 0;
    }

    public void reset() {
        reset(kind);
    }

    public double value() {
        return hp + absorption;
    }

    public boolean inside() {
        return window > 10;
    }

    public static double afterArmor(double dmg, double points, double toughness) {
        double f = Math.max(points * 0.2, Math.min(20, points - dmg / (2 + toughness / 4)));
        return dmg * (1 - f / 25);
    }

    public static double meleeDamage(String weapon, double charge, boolean crit) {
        double base = weapon.equals("axe") ? 9 : weapon.equals("sword") ? 7 : 1;
        double dmg = base * (0.2 + charge * charge * 0.8);
        return crit && charge > 0.9 ? dmg * 1.5 : dmg;
    }

    public static double arrowDamage(double launchSpeed, double flightTicks, boolean crit) {
        double base = Math.ceil(launchSpeed * Math.pow(0.99, Math.max(flightTicks, 0)) * 2);
        return base + (crit ? (Math.floor(base / 2) + 1) / 2 : 0);
    }

    /** full: TRUE a full hit, FALSE a hit inside the window, null decide from our own count */
    public double hit(double known, boolean blocked, Boolean full) {
        double[] k = KINDS.get(kind);
        double amount = blocked ? 0 : known;
        boolean partial = full == null ? inside() : !full;
        if (partial && amount <= last) {
            return 0;
        }
        double raw = partial ? amount - last : amount;
        last = amount;
        if (!partial) {
            window = 20;
        }
        if (raw <= 0) {
            return 0;
        }
        double loss = afterArmor(raw, k[0], k[1]) * (1 - k[2] / 25);
        if (resistLeft > 0) {
            loss *= 0.8;
        }
        double fromAbsorption = Math.min(absorption, loss);
        absorption -= fromAbsorption;
        hp = Math.max(hp - (loss - fromAbsorption), 0);
        return loss;
    }

    public void ate(String item) {
        int regenTicks, every, resist;
        double abs;
        if ("golden_apple".equals(item)) {
            regenTicks = 100; every = 25; abs = 4; resist = 0;
        } else if ("enchanted_golden_apple".equals(item)) {
            regenTicks = 400; every = 25; abs = 16; resist = 6000;
        } else {
            return;
        }
        regenLeft = Math.max(regenLeft, regenTicks);
        regenEvery = every;
        absorption = Math.max(absorption, abs);
        resistLeft = Math.max(resistLeft, resist);
    }

    public static boolean isApple(String item) {
        return "golden_apple".equals(item) || "enchanted_golden_apple".equals(item);
    }

    public void tick() {
        if (window > 0) {
            window--;
        }
        if (resistLeft > 0) {
            resistLeft--;
        }
        if (regenLeft > 0) {
            regenLeft--;
            if (regenLeft % regenEvery == 0) {
                hp = Math.min(hp + 1, max);
            }
        }
        if (naturalRegen && ++sinceRegen >= NATURAL_REGEN_TICKS) {
            sinceRegen = 0;
            hp = Math.min(hp + 1, max);
        }
    }
}
