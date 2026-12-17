package fnn.fighter;

import static fnn.fighter.Geometry.*;

/** fighter.js arrowPath and ballistics: where an arrow fired now would meet the target, the same math as the simulator. */
public final class Ballistics {
    public static final double ARROW_SPEED = 3.15;
    public static final double BOW_SPEED = 3.0;
    public static final double ARROW_HIT_INFLATE = 0.3;
    public static final int BOW_FULL_TICKS = 20;

    public double leadYawErr, leadPitchErr, aimWidths, aimHeights, flightTicks;

    private Ballistics() {
    }

    /** returns {theta, k} */
    static double[] arrowPath(double dh, double dy, double speed, double theta) {
        double k = 0;
        for (int i = 0; i < 4; i++) {
            double vh = speed * Math.cos(theta);
            double q = Math.max(1 - dh / (100 * Math.max(vh, 1e-3)), 0.05);
            k = Math.log(q) / Math.log(0.99);
            double vy = (dy + 5 * k) / (100 * (1 - q)) - 5;
            theta = Math.atan2(vy, vh);
        }
        return new double[]{theta, k};
    }

    /**
     * d: eye to the enemy's chest (feet plus 1.2), ev: enemy velocity, mv: own velocity. floorY is the arena floor the
     * fall stops at (fighter.js uses 100, the bridge arena's floor).
     */
    public static Ballistics solve(double dx, double dy, double dz, double evx, double evy, double evz,
                                   double mvx, double mvy, double mvz, double yaw, double pitch, boolean bow,
                                   boolean drawing, int bowTicks, boolean onGround, double enemyY, boolean enemyGround,
                                   double extra, double floorY) {
        double f = drawing ? Math.min((double) bowTicks / BOW_FULL_TICKS, 1) : 1;
        double power = Math.min((f * f + 2 * f) / 3, 1);
        double speed = bow ? BOW_SPEED * Math.max(power, 0.1) : ARROW_SPEED;
        double rx = evx - (bow ? mvx : 0);
        double ry = evy - (bow && !onGround ? mvy : 0);
        double rz = evz - (bow ? mvz : 0);
        double ddy = dy + 0.1;
        double ddx = dx + evx * extra;
        double ddz = dz + evz * extra;
        double t = hypot(ddx, ddy, ddz) / speed;
        double theta = Math.atan2(ddy, hypot(ddx, ddz));
        double px = 0, py = 0, pz = 0, ph = 0;
        double floor = Math.min(enemyY, floorY);
        for (int i = 0; i < 3; i++) {
            double fall = enemyGround ? 0 : ry * t - 0.04 * t * t;
            double rise = Math.max(enemyY + fall, floor) - enemyY;
            px = ddx + rx * t;
            py = ddy + rise;
            pz = ddz + rz * t;
            ph = Math.max(hypot(px, pz), 0.5);
            double[] r = arrowPath(ph, py, speed, theta);
            theta = r[0];
            t = r[1];
        }
        Ballistics b = new Ballistics();
        b.leadYawErr = wrap(Math.atan2(-px, -pz) - yaw);
        b.leadPitchErr = theta - pitch;
        double half = Math.atan((0.3 + ARROW_HIT_INFLATE) / ph);
        double halfH = Math.atan((PLAYER_H / 2 + ARROW_HIT_INFLATE) / ph);
        boolean reach = 1 - ph / (100 * Math.max(speed * Math.cos(theta), 1e-3)) > 0.05 && theta < 1.4;
        b.aimWidths = reach ? Math.abs(b.leadYawErr) / half : 99;
        b.aimHeights = reach ? Math.abs(b.leadPitchErr) / halfH : 99;
        b.flightTicks = t;
        return b;
    }
}
