package fnn.fighter;

/** The small math helpers of fighter.js, in the same order and with the same rounding. */
public final class Geometry {
    public static final double EYE = 1.62;
    public static final double PLAYER_W = 0.6;
    public static final double PLAYER_H = 1.8;

    private Geometry() {
    }

    public static double rad(double d) {
        return d * Math.PI / 180;
    }

    public static double clamp(double v, double lo, double hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    public static double wrap(double a) {
        return Math.atan2(Math.sin(a), Math.cos(a));
    }

    public static double hypot(double a, double b) {
        return Math.sqrt(a * a + b * b);
    }

    public static double hypot(double a, double b, double c) {
        return Math.sqrt(a * a + b * b + c * c);
    }

    /** Distance along the ray to the box, or -1 if it misses (fighter.js rayBox, the slab method). */
    public static double rayBox(double ox, double oy, double oz, double dx, double dy, double dz,
                                double x0, double y0, double z0, double x1, double y1, double z1) {
        double tmin = Double.NEGATIVE_INFINITY, tmax = Double.POSITIVE_INFINITY;
        double[] o = {ox, oy, oz}, d = {dx, dy, dz}, lo = {x0, y0, z0}, hi = {x1, y1, z1};
        for (int k = 0; k < 3; k++) {
            if (Math.abs(d[k]) < 1e-9) {
                if (o[k] < lo[k] || o[k] > hi[k]) {
                    return -1;
                }
                continue;
            }
            double t1 = (lo[k] - o[k]) / d[k];
            double t2 = (hi[k] - o[k]) / d[k];
            tmin = Math.max(tmin, Math.min(t1, t2));
            tmax = Math.min(tmax, Math.max(t1, t2));
            if (tmin > tmax) {
                return -1;
            }
        }
        if (tmax < 0) {
            return -1;
        }
        return Math.max(tmin, 0);
    }

    /** Shortest distance from a point to a player's hitbox at feet position (px, py, pz) */
    public static double pointBoxDistance(double x, double y, double z, double px, double py, double pz) {
        double w = PLAYER_W / 2;
        double dx = Math.max(Math.max(px - w - x, 0), x - px - w);
        double dy = Math.max(Math.max(py - y, 0), y - py - PLAYER_H);
        double dz = Math.max(Math.max(pz - w - z, 0), z - pz - w);
        return hypot(dx, dy, dz);
    }

    /** fighter.js weaponOf, from an item name */
    public static String weaponOf(String item) {
        if (item == null) {
            return "none";
        }
        if (item.endsWith("_axe")) {
            return "axe";
        }
        if (item.endsWith("_sword")) {
            return "sword";
        }
        if (item.equals("crossbow")) {
            return "crossbow";
        }
        if (item.equals("bow")) {
            return "bow";
        }
        return "none";
    }

    /** JavaScript Math.round: halves go up */
    public static double jsRound(double v) {
        return Math.floor(v + 0.5);
    }
}
