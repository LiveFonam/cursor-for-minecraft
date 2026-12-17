package fnn.fighter;

import java.util.ArrayList;
import java.util.List;

/** fighter.js EnemyView: what this client can see of the other player, tracked tick by tick (lead aim off, its default). */
public final class EnemyView {
    static final int SHIELD_DISABLE_TICKS = 100;
    static final int SHIELD_DELAY_TICKS = 5;
    private static final java.util.Map<String, Double> CHARGE_TICKS = java.util.Map.of(
        "axe", 20.0, "sword", 12.5, "crossbow", 5.0, "bow", 5.0, "none", 5.0);

    private final Body body;
    final List<double[]> history = new ArrayList<>();
    double vx, vy, vz;
    public int ticksSinceSwing, ticksSinceSwitch, shieldCooldown, shieldTicks;
    String lastWeapon;
    boolean dead;

    EnemyView(Body body) {
        this.body = body;
        reset();
    }

    Snap.Enemy entity() {
        return body.now().enemy;
    }

    void tick() {
        ticksSinceSwing++;
        ticksSinceSwitch++;
        if (shieldCooldown > 0) {
            shieldCooldown--;
        }
        shieldTicks = shieldUp() ? shieldTicks + 1 : 0;
        Snap.Enemy e = entity();
        if (e == null) {
            return;
        }
        // Position packets do not line up exactly with our ticks, so average over the last few
        history.add(new double[]{e.x, e.y, e.z});
        if (history.size() > 4) {
            history.remove(0);
        }
        double[] first = history.get(0);
        int n = history.size() - 1;
        if (n > 0) {
            vx = (e.x - first[0]) / n;
            vy = (e.y - first[1]) / n;
            vz = (e.z - first[2]) / n;
        }
    }

    // events, in the order fighter.js registers them
    void onSwing(boolean isEnemy) {
        if (isEnemy) {
            ticksSinceSwing = 0;
        }
    }

    void onDead(boolean isEnemy) {
        if (isEnemy) {
            dead = true;
        }
    }

    void onEquip(boolean isEnemy) {
        if (!isEnemy) {
            return;
        }
        Snap.Enemy e = entity();
        String w = Geometry.weaponOf(e == null ? null : e.held);
        if (!w.equals(lastWeapon)) {
            ticksSinceSwitch = 0;
        }
        lastWeapon = w;
    }

    void onSound(String name, double x, double y, double z) {
        Snap.Enemy e = entity();
        Snap me = body.now();
        boolean closer = e != null && Geometry.hypot(x - e.x, y - e.y, z - e.z) < Geometry.hypot(x - me.x, y - me.y, z - me.z);
        if (name.equals("item.shield.break") && closer && Geometry.hypot(x - e.x, y - e.y, z - e.z) < 1.5) {
            shieldCooldown = SHIELD_DISABLE_TICKS;
        }
    }

    Double health() {
        Snap.Enemy e = entity();
        return e == null ? null : e.health;
    }

    boolean handActive() {
        Snap.Enemy e = entity();
        return e != null && (e.flags8 & 1) == 1;
    }

    String usedItem() {
        Snap.Enemy e = entity();
        if (e == null || !handActive()) {
            return null;
        }
        boolean offhand = (e.flags8 & 2) == 2;
        return offhand ? e.offhand : e.held;
    }

    boolean holdsRanged() {
        Snap.Enemy e = entity();
        String w = Geometry.weaponOf(e == null ? null : e.held);
        return w.equals("crossbow") || w.equals("bow");
    }

    boolean shieldUp() {
        return handActive() && !holdsRanged() && "shield".equals(usedItem()) && shieldCooldown <= 0;
    }

    boolean rangedUse() {
        return handActive() && holdsRanged();
    }

    boolean crossbowLoaded() {
        Snap.Enemy e = entity();
        return e != null && "crossbow".equals(e.held) && e.heldCrossbowLoaded;
    }

    boolean shieldActive() {
        return shieldUp() && shieldTicks >= SHIELD_DELAY_TICKS;
    }

    boolean sprinting() {
        Snap.Enemy e = entity();
        return e != null && (e.flags0 & 0x08) != 0;
    }

    /** Mineflayer never updates onGround for other players, so infer it from their height not changing */
    boolean onGround() {
        return history.size() >= 2 && Math.abs(vy) < 0.005;
    }

    double chargeEstimate() {
        Snap.Enemy e = entity();
        String w = Geometry.weaponOf(e == null ? null : e.held);
        return Geometry.clamp((Math.min(ticksSinceSwing, ticksSinceSwitch) + 0.5) / CHARGE_TICKS.get(w), 0, 1);
    }

    void reset() {
        history.clear();
        vx = 0;
        vy = 0;
        vz = 0;
        ticksSinceSwing = 100;
        ticksSinceSwitch = 100;
        lastWeapon = null;
        shieldCooldown = 0;
        shieldTicks = 0;
        dead = false;
    }
}
