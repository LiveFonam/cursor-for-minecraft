package fnn.fighter;

import static fnn.fighter.Geometry.*;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Port of the axe bridge's bridge/fighter.js Fighter: the observation (view, observe) and the action (act and its item
 * use) of one fighter, with every counter and state machine that feeds the 126 inputs. Reward bookkeeping that never
 * reaches an input is left out. Defaults of the live bot only: lead aim, aim offset and shield carry are off, the block
 * grid input is not built. Everything the client knows comes from body.now() and body.blocks(), so the same code runs
 * in the replay against a recording and in the mod on a server side bot.
 */
public final class Fighter {
    public static final double REACH = 3.0;
    static final int SHIELD_DISABLE_TICKS = 100;
    static final int SHIELD_DELAY_TICKS = 5;
    static final int SHIELD_RESYNC_TICKS = 4;
    public static final double[] YAW_STEPS = {-90, -45, -20, -10, -4, -1.5, 0, 1.5, 4, 10, 20, 45, 90, 180, -0.5, 0.5, -0.25, 0.25};
    public static final double[] PITCH_STEPS = {-40, -20, -8, -3, -1, 0, 1, 3, 8, 20, 40, -0.5, 0.5, -0.25, 0.25};
    public static final int[] ACTION_DIMS = {3, 3, 2, 2, YAW_STEPS.length, PITCH_STEPS.length, 3, 2, 5, 2, 2};
    public static final int[] IDLE_ACTION = {0, 0, 0, 0, 6, 5, 0, 0, 0, 0, 0};
    public static final int SLOT_AXE = 0, SLOT_SWORD = 1, SLOT_CROSSBOW = 2, SLOT_BOW = 3;
    static final int BOW_FULL_TICKS = 20;
    static final int BOW_MIN_TICKS = 4;
    static final int CROSSBOW_CHARGE_TICKS = 25;
    public static final int ARROWS = 6;
    static final int SHOT_MISS_TICKS = 40;
    static final int ARROW_SPOT_TICKS = 20;
    static final double ARROW_SEE_BLOCKS = 4;
    static final double PICKUP_BELOW = 1.0;
    static final double PICKUP_ABOVE = 0.5;
    static final int DESYNC_TICKS = 20;
    static final int GRID = 3;
    public static final int OBS_DIM = 49 + (2 * GRID + 1) * (2 * GRID + 1) + 3 + 9 + 7 + 3 + 1 + 4;
    static final Map<String, Double> CHARGE_TICKS = Map.of("axe", 20.0, "sword", 12.5, "crossbow", 5.0, "bow", 5.0, "none", 5.0);
    /** mineflayer's look sensitivity, conv.fromNotchianPitch(0.15) */
    public static final double LOOK_STEP = -rad(0.15);

    public final Body body;
    public final EnemyView enemy;
    public boolean fairHealth;
    public boolean kindInput;
    public final HealthEstimate hpEst = new HealthEstimate();
    /** The arena's feet level and floor: fighter.js reads blocks at y 100 and 99 and stops a falling target at 100.
     *  null means the bot's own feet level, for fights outside the bridge arena. */
    public Integer terrainFeetY = 100;
    public double ballisticFloorY = 100;
    /** the round's enemy is a mob (an arena zombie found by lookup in the bridge) */
    public boolean enemyIsLookupMob;

    public boolean shieldUp, secondClick, charging, drawing, loaded, useHeld, hitSinceMyHit;
    public int ticksSinceSwing, shieldTicks, shieldCooldown, shieldResyncs, ticksSinceIHit, ticksSinceHitMe,
        ticksSinceShieldDisabled, ticksSinceEnemyWhiff, ticksSinceMyBlock, whiffCheck, ticksFalling, crossbowTicks,
        bowTicks, arrows, desyncTicks, awaitLoad, ticksSinceMeleeHit, combo, enemyEating;
    public int[] prevAction = IDLE_ACTION;
    final List<Shot> shots = new ArrayList<>();
    Map<Integer, GroundArrow> groundArrows = new HashMap<>();
    final Set<Integer> enemyArrows = new HashSet<>();
    Melee pendingMelee;
    Double prevEnemyHp;
    Integer ticksSinceDrop;

    static final class Shot {
        int timer = SHOT_MISS_TICKS;
        Integer id;
        String weapon;
        int bowTicks;
        boolean flying, gone;
    }

    static final class GroundArrow {
        double x, y, z;
        int since;
        boolean known;
    }

    static final class Melee {
        double amount;
        int ticks;
    }

    public Fighter(Body body) {
        this.body = body;
        this.enemy = new EnemyView(body);
        reset(false);
    }

    // ---------------------------------------------------------------- events, in fighter.js registration order

    /** set_cooldown packet */
    public void onCooldown(String group, int ticks) {
        if (group != null && group.contains("shield") && ticks > 0) {
            shieldCooldown = ticks;
            shieldUp = false;
            ticksSinceShieldDisabled = 0;
        }
    }

    /** entityHurt */
    public void onHurt(boolean me, boolean isEnemy) {
        if (me) {
            ticksSinceHitMe = 0;
            combo = 0;
            hitSinceMyHit = true;
        } else if (isEnemy) {
            ticksSinceIHit = 0;
            combo = hitSinceMyHit ? 1 : combo + 1;
            hitSinceMyHit = false;
            if (ticksSinceEnemyWhiff <= 20) {
                ticksSinceEnemyWhiff = 100;
            }
        }
    }

    /** damage_event: target entity, the direct source entity id, and that entity's name when this client knows it */
    public void onDamage(int target, int source, String directName, Integer directId) {
        Snap.Enemy e = enemy.entity();
        // fair health: our swing or our arrow hit them in full (the first damage_event handler)
        if (fairHealth && e != null && target == e.id) {
            if (source == body.now().id) {
                if (pendingMelee != null) {
                    hpEst.hit(pendingMelee.amount, false, true);
                }
                pendingMelee = null;
            } else {
                Shot shot = "arrow".equals(directName) ? shotWithId(directId) : null;
                if (shot != null) {
                    hpEst.hit(shotDamage(shot), false, true);
                }
            }
        }
        // the second handler: our arrow that hit them is resolved (taken out of the list)
        if ("arrow".equals(directName) && e != null && target == e.id) {
            for (int i = 0; i < shots.size(); i++) {
                if (directId != null && directId.equals(shots.get(i).id)) {
                    shots.remove(i);
                    break;
                }
            }
        }
    }

    /** spawn_entity of an arrow: its owner and its id */
    public void onArrowSpawn(int owner, int id) {
        Snap.Enemy e = enemy.entity();
        if (e != null && owner == e.id) {
            enemyArrows.add(id);
        }
        if (owner != body.now().id) {
            return;
        }
        for (Shot s : shots) {
            if (s.id == null) {
                s.id = id;
                return;
            }
        }
    }

    /** playerCollect */
    public void onCollect(boolean me, boolean arrow) {
        if (me && arrow) {
            arrows++;
        }
    }

    /** entitySwingArm: EnemyView first, then the Fighter's whiff check */
    public void onSwing(boolean isEnemy) {
        enemy.onSwing(isEnemy);
        if (isEnemy) {
            whiffCheck = 4;
        }
    }

    public void onEquip(boolean isEnemy) {
        enemy.onEquip(isEnemy);
    }

    public void onDead(boolean isEnemy) {
        enemy.onDead(isEnemy);
    }

    /** sound_effect of a shield break or block: EnemyView first, then the Fighter */
    public void onSound(String name, double x, double y, double z) {
        enemy.onSound(name, x, y, z);
        if (!name.equals("item.shield.break") && !name.equals("item.shield.block")) {
            return;
        }
        Snap.Enemy e = enemy.entity();
        Snap me = body.now();
        double de = e == null ? 99 : hypot(x - e.x, y - e.y, z - e.z);
        double dm = hypot(x - me.x, y - me.y, z - me.z);
        boolean theirs = de < dm;
        if (theirs && de < 1.5) {
            if (fairHealth && (pendingMelee != null || name.equals("item.shield.block"))) {
                hpEst.hit(0, true, true);
                pendingMelee = null;
            }
        } else if (!theirs && dm < 1.5 && name.equals("item.shield.block")) {
            ticksSinceMyBlock = 0;
        }
    }

    // ---------------------------------------------------------------- the client tick (physicsTick)

    /** One client tick: EnemyView first, then the Fighter, as fighter.js registers them. */
    public void tickAll() {
        enemy.tick();
        tick();
    }

    void tick() {
        Snap me = body.now();
        ticksSinceSwing++;
        ticksSinceIHit++;
        ticksSinceHitMe++;
        ticksSinceShieldDisabled++;
        ticksSinceEnemyWhiff++;
        ticksSinceMyBlock++;
        if (shieldCooldown > 0) {
            shieldCooldown--;
        }
        shieldTicks = shieldUp ? shieldTicks + 1 : 0;
        if (shieldUp && shieldTicks >= SHIELD_RESYNC_TICKS && !ownHandActive()) {
            shieldUp = false;
            shieldResyncs++;
        }
        if (whiffCheck > 0 && --whiffCheck == 0 && ticksSinceHitMe > 4 && ticksSinceMyBlock > 4) {
            ticksSinceEnemyWhiff = 0;
        }
        if (charging) {
            crossbowTicks++;
        }
        if (charging && crossbowTicks >= CROSSBOW_CHARGE_TICKS - 1) {
            awaitLoad = 10;
        }
        confirmLoad();
        if (awaitLoad > 0 && !charging) {
            awaitLoad--;
        }
        if (drawing) {
            bowTicks++;
        }
        ticksFalling = !me.onGround && me.vy < 0 ? ticksFalling + 1 : 0;
        body.setUsingItemSlowdown(shieldUp || charging || drawing || me.usingHeldItem);
        ticksSinceMeleeHit++;
        if (fairHealth) {
            fairHealthTick();
        }
        Double hp = enemy.health();
        boolean dropped = prevEnemyHp != null && hp != null && hp < prevEnemyHp - 1e-6;
        ticksSinceDrop = dropped ? 0 : (ticksSinceDrop == null ? 99 : ticksSinceDrop) + 1;
        Snap.Enemy target = enemy.entity();
        for (int i = shots.size() - 1; i >= 0; i--) {
            Shot s = shots.get(i);
            if (s.id == null || s.gone) {
                continue;
            }
            Snap.Arrow arrow = body.now().arrow(s.id);
            if (arrow != null && !arrow.inGround) {
                s.flying = true;
            } else if (arrow != null) {
                s.flying = false;
            } else if (s.flying) {
                s.gone = true;
                if (fairHealth && target != null && hpEst.inside()) {
                    hpEst.hit(shotDamage(s), false, false);
                }
                if (target == null || ticksSinceMeleeHit <= 3 || ticksSinceDrop > 2) {
                    continue;
                }
                shots.remove(i);  // resolveShot, a hit
            }
        }
        prevEnemyHp = hp;
        for (int i = shots.size() - 1; i >= 0; i--) {
            Shot s = shots.get(i);
            if (--s.timer <= 0 && s.id == null) {
                shots.remove(i);
            } else if (s.timer <= 0) {
                shots.remove(i);  // a miss
            }
        }
        syncWithServer();
        watchArrows();
        if (secondClick) {
            secondClick = false;
            if (!shieldUp) {
                swing();
            }
        }
    }

    public String weapon() {
        return weaponOf(body.now().held);
    }

    boolean ownHandActive() {
        return (body.now().flags8 & 1) == 1;
    }

    public boolean enemyIsMob() {
        if (enemyIsLookupMob) {
            return true;
        }
        Snap.Enemy e = enemy.entity();
        return e != null && !"player".equals(e.type);
    }

    public void setFairHealth(boolean on, String kind, boolean naturalRegen) {
        fairHealth = on;
        hpEst.naturalRegen = naturalRegen;
        hpEst.reset(kind);
        pendingMelee = null;
        enemyEating = 0;
    }

    void fairHealthTick() {
        hpEst.tick();
        if (pendingMelee != null && --pendingMelee.ticks <= 0) {
            if (hpEst.inside()) {
                hpEst.hit(pendingMelee.amount, false, false);
            }
            pendingMelee = null;
        }
        String item = enemy.usedItem();
        if (item != null && HealthEstimate.isApple(item)) {
            if (++enemyEating == HealthEstimate.EAT_TICKS) {
                hpEst.ate(item);
            }
        } else {
            enemyEating = 0;
        }
    }

    double shotDamage(Shot s) {
        boolean bow = s.weapon.startsWith("bow");
        double f = Math.min((double) s.bowTicks / BOW_FULL_TICKS, 1);
        double speed = bow ? Ballistics.BOW_SPEED * Math.max(Math.min((f * f + 2 * f) / 3, 1), 0.1) : Ballistics.ARROW_SPEED;
        return HealthEstimate.arrowDamage(speed, SHOT_MISS_TICKS - s.timer, !bow || s.bowTicks >= BOW_FULL_TICKS);
    }

    private Shot shotWithId(Integer id) {
        if (id == null) {
            return null;
        }
        for (Shot s : shots) {
            if (id.equals(s.id)) {
                return s;
            }
        }
        return null;
    }

    public double charge() {
        return clamp((ticksSinceSwing + 0.5) / CHARGE_TICKS.get(weapon()), 0, 1);
    }

    public boolean crosshairOnEnemy(double reach) {
        Snap.Enemy e = enemy.entity();
        if (e == null) {
            return false;
        }
        Snap me = body.now();
        double ex = me.x, ey = me.y + EYE, ez = me.z;
        double dx = -Math.sin(me.yaw) * Math.cos(me.pitch);
        double dy = Math.sin(me.pitch);
        double dz = -Math.cos(me.yaw) * Math.cos(me.pitch);
        double w = PLAYER_W / 2;
        double t = rayBox(ex, ey, ez, dx, dy, dz, e.x - w, e.y, e.z - w, e.x + w, e.y + PLAYER_H, e.z + w);
        if (t < 0 || t > reach) {
            return false;
        }
        // A pillar between us blocks the hit, like on a real client. mineflayer's blockAtCursor casts the same
        // direction from position plus entity.height (1.8, or 1.5 crouching, found by the parity replay) and finds no
        // block at all when pitch or yaw is exactly 0. The distance to the block is measured from the 1.62 eye
        if (me.pitch == 0 || me.yaw == 0) {
            return true;
        }
        double cy = me.y + me.height;
        double block = body.blocks().raycast(ex, cy, ez, dx, dy, dz, t + 0.01);
        if (block < 0) {
            return true;
        }
        return hypot(dx * block, cy + dy * block - ey, dz * block) >= t;
    }

    /** 1 a wall, pillar or placed block, -1 lava or a hole, 0 open floor */
    int cell(double x, double z, int feetY) {
        Blocks b = body.blocks();
        int bx = (int) Math.floor(x), bz = (int) Math.floor(z);
        String feet = b.name(bx, feetY, bz);
        if (feet != null && b.solid(bx, feetY, bz)) {
            return 1;
        }
        if (feet != null && (feet.equals("lava") || feet.equals("fire"))) {
            return -1;
        }
        String floor = b.name(bx, feetY - 1, bz);
        if (floor == null || floor.equals("lava") || floor.equals("air")) {
            return -1;
        }
        return 0;
    }

    int feetY() {
        return terrainFeetY != null ? terrainFeetY : (int) Math.floor(body.now().y + 0.01);
    }

    /** grid[49], lavaDist, lavaDir */
    double[] terrain() {
        Snap me = body.now();
        double fx = -Math.sin(me.yaw), fz = -Math.cos(me.yaw);
        double rx = Math.cos(me.yaw), rz = -Math.sin(me.yaw);
        int feet = feetY();
        double[] out = new double[49 + 2];
        int k = 0;
        double lavaD = -1, lavaI = 0, lavaJ = 0;
        for (int i = GRID; i >= -GRID; i--) {
            for (int j = -GRID; j <= GRID; j++) {
                double x = me.x + fx * i + rx * j;
                double z = me.z + fz * i + rz * j;
                int c = cell(x, z, feet);
                out[k++] = c;
                double d = hypot(i, j);
                if (c == -1 && (lavaD < 0 || d < lavaD)) {
                    lavaD = d;
                    lavaI = i;
                    lavaJ = j;
                }
            }
        }
        out[49] = lavaD >= 0 ? lavaD : 5;
        out[50] = lavaD >= 0 ? Math.atan2(lavaJ, lavaI) : 0;
        return out;
    }

    // ---------------------------------------------------------------- the action

    public void act(int[] a) {
        act(a, Double.NaN, Double.NaN);
    }

    /**
     * The action, with the look step taken from baseYaw and basePitch (mineflayer radians) when they are numbers. A
     * delayed action passes the look it had when it was decided, so its step turns toward the target it saw then. Taken
     * from the look at the moment it lands instead, every decision still in flight would correct the same aim error
     * again, and with the 150 to 250 ms reaction delay (2 or 3 decisions in flight) the aim overshoots and swings
     * around a moving target.
     */
    public void act(int[] a, double baseYaw, double basePitch) {
        int fb = a[0], lr = a[1], sprint = a[2], jump = a[3], yawI = a[4], pitchI = a[5], attack = a[6], shield = a[7],
            slot = a[8], sneak = a[9], lock = a[10];
        body.setControl("forward", fb == 1);
        body.setControl("back", fb == 2);
        body.setControl("left", lr == 1);
        body.setControl("right", lr == 2);
        body.setControl("sprint", sprint == 1 && fb == 1);
        body.setControl("jump", jump == 1);
        body.setControl("sneak", sneak == 1);

        Snap me = body.now();
        double fromYaw = Double.isNaN(baseYaw) ? me.yaw : baseYaw, fromPitch = Double.isNaN(basePitch) ? me.pitch : basePitch;
        double yaw = fromYaw + rad(YAW_STEPS[yawI]);
        double pitch = clamp(fromPitch + rad(PITCH_STEPS[pitchI]), -Math.PI / 2, Math.PI / 2);
        String w = weapon();
        Ballistics aim = lock == 1 && (w.equals("crossbow") || w.equals("bow")) ? aimPoint(w.equals("bow"), drawing) : null;
        if (aim != null) {
            // Lock aim (DEC-030): straight to the meeting point (no aim offset, its default)
            yaw = me.yaw + aim.leadYawErr;
            if (aim.aimWidths < 99) {
                pitch = clamp(me.pitch + aim.leadPitchErr, -Math.PI / 2, Math.PI / 2);
            }
        }
        body.look(yaw, pitch);

        int quick = body.now().slot;
        if (slot == 1 && quick != SLOT_AXE) {
            selectSlot(SLOT_AXE);
        }
        if (slot == 2 && quick != SLOT_SWORD) {
            selectSlot(SLOT_SWORD);
        }
        if (slot == 3 && quick != SLOT_CROSSBOW) {
            selectSlot(SLOT_CROSSBOW);
        }
        if (slot == 4 && quick != SLOT_BOW) {
            selectSlot(SLOT_BOW);
        }

        if (attack > 0 && !shieldUp && !charging && !drawing) {
            swing();
            if (attack == 2) {
                secondClick = true;
            }
        }
        String now = weapon();
        if (now.equals("crossbow")) {
            useCrossbow(shield == 1);
        } else if (now.equals("bow")) {
            useBow(shield == 1);
        } else if (shield == 1 && !shieldUp && shieldCooldown <= 0) {
            body.activateItem(true);
            shieldUp = true;
        } else if (shield == 0 && shieldUp) {
            body.deactivateItem();
            shieldUp = false;
        }
        prevAction = a.clone();
    }

    public void selectSlot(int slot) {
        body.setQuickBarSlot(slot);
        if (charging || drawing) {
            body.clearUsingHeldItem();
            charging = false;
            drawing = false;
        }
        ticksSinceSwing = 0;
    }

    void confirmLoad() {
        if (loaded || awaitLoad <= 0) {
            return;
        }
        Snap me = body.now();
        if (!me.invCrossbowLoaded) {
            return;
        }
        loaded = true;
        arrows = me.invArrows;
        awaitLoad = 0;
    }

    void recordShot(boolean bow) {
        Shot s = new Shot();
        s.weapon = bow ? "bow " + bowTicks + " ticks" : "crossbow";
        s.bowTicks = bow ? bowTicks : 0;
        shots.add(s);
    }

    void watchArrows() {
        Snap me = body.now();
        Map<Integer, GroundArrow> seen = new HashMap<>();
        for (Snap.Arrow a : me.arrows) {
            if (Math.abs(a.x - me.x) > 8 || Math.abs(a.z - me.z) > 8 || !a.inGround) {
                continue;
            }
            GroundArrow old = groundArrows.get(a.id);
            GroundArrow g = new GroundArrow();
            g.since = old != null ? old.since + 1 : 0;
            g.known = old != null && (old.known || old.x != a.x || old.y != a.y || old.z != a.z || g.since >= ARROW_SPOT_TICKS);
            g.x = a.x;
            g.y = a.y;
            g.z = a.z;
            seen.put(a.id, g);
        }
        groundArrows = seen;
    }

    void syncWithServer() {
        if (charging || drawing) {
            desyncTicks = 0;
            return;
        }
        Snap me = body.now();
        if (me.invArrows == arrows && me.invCrossbowLoaded == loaded) {
            desyncTicks = 0;
            return;
        }
        if (++desyncTicks < DESYNC_TICKS) {
            return;
        }
        arrows = me.invArrows;
        loaded = me.invCrossbowLoaded;
        desyncTicks = 0;
    }

    void useCrossbow(boolean pressed) {
        if (shieldUp) {
            body.deactivateItem();
            shieldUp = false;
        }
        if (pressed && !useHeld) {
            confirmLoad();
            if (loaded) {
                body.activateItem(false);
                loaded = false;
                recordShot(false);
            } else if (arrows > 0) {
                body.activateItem(false);
                charging = true;
                crossbowTicks = 0;
            }
        } else if (!pressed && charging) {
            body.deactivateItem();
            charging = false;
        }
        useHeld = pressed;
    }

    void useBow(boolean pressed) {
        if (shieldUp) {
            body.deactivateItem();
            shieldUp = false;
        }
        if (pressed && !drawing && arrows > 0) {
            body.activateItem(false);
            drawing = true;
            bowTicks = 0;
        } else if (!pressed && drawing && bowTicks < BOW_MIN_TICKS) {
            // a short draw is cancelled by switching away and back, which stops the use without a shot
            body.setQuickBarSlot(body.now().slot == SLOT_AXE ? SLOT_SWORD : SLOT_AXE);
            body.setQuickBarSlot(SLOT_BOW);
            body.clearUsingHeldItem();
            drawing = false;
        } else if (!pressed && drawing) {
            body.sendLook();
            body.deactivateItem();
            drawing = false;
            arrows--;
            recordShot(true);
        }
    }

    void swing() {
        Snap.Enemy e = enemy.entity();
        if (e != null && crosshairOnEnemy(REACH)) {
            boolean sprinting = body.control("sprint");
            boolean sprintHit = sprinting && charge() > 0.9;
            boolean crit = charge() > 0.9 && ticksFalling >= 2 && !sprinting;
            if (fairHealth) {
                pendingMelee = new Melee();
                pendingMelee.amount = HealthEstimate.meleeDamage(weapon(), charge(), crit);
                pendingMelee.ticks = 6;
            }
            body.attack();
            ticksSinceMeleeHit = 0;
            if (sprintHit) {
                body.setControl("sprint", false);
            }
        } else {
            body.swingArm();
        }
        ticksSinceSwing = 0;
    }

    public void stopEverything() {
        body.clearControls();
        if (charging || drawing) {
            selectSlot(SLOT_AXE);
        }
        if (shieldUp) {
            body.deactivateItem();
        }
        shieldUp = false;
        secondClick = false;
    }

    public void reset(boolean stop) {
        if (stop) {
            stopEverything();
        }
        shieldUp = false;
        secondClick = false;
        ticksSinceSwing = 100;
        shieldTicks = 0;
        shieldCooldown = 0;
        shieldResyncs = 0;
        ticksSinceIHit = 100;
        ticksSinceHitMe = 100;
        ticksSinceShieldDisabled = 100;
        ticksSinceEnemyWhiff = 100;
        ticksSinceMyBlock = 100;
        whiffCheck = 0;
        ticksFalling = 0;
        charging = false;
        crossbowTicks = 0;
        drawing = false;
        bowTicks = 0;
        loaded = false;
        arrows = ARROWS;
        useHeld = false;
        shots.clear();
        desyncTicks = 0;
        awaitLoad = 0;
        groundArrows = new HashMap<>();
        enemyArrows.clear();
        ticksSinceMeleeHit = 100;
        combo = 0;
        hitSinceMyHit = true;
        prevAction = IDLE_ACTION;
        hpEst.reset();
        pendingMelee = null;
        enemyEating = 0;
        if (stop) {
            enemy.reset();
        }
    }

    // ---------------------------------------------------------------- the observation

    Ballistics aimPoint(boolean bow, boolean drawingNow) {
        Snap me = body.now();
        Snap.Enemy e = enemy.entity();
        if (e == null) {
            return null;
        }
        double eyeY = me.y + EYE;
        return Ballistics.solve(e.x - me.x, e.y + 1.2 - eyeY, e.z - me.z, enemy.vx, enemy.vy, enemy.vz,
            me.vx, me.vy, me.vz, me.yaw, me.pitch, bow, drawingNow, bowTicks, me.onGround, e.y, enemy.onGround(), 0,
            ballisticFloorY);
    }

    /** The view fighter.js builds, only the fields the observation uses. */
    public static final class View {
        public double yawErr, pitchErr, dist = 8, reachDist = 8, dy, myVelF, myVelR, myVelY, enemyVelF, enemyVelR,
            enemyVelY, hp, enemyHp, charge, enemyCharge, shieldCooldown, enemyShieldCooldown, enemyFacing,
            enemyFacingAngle = 1, sinceIHit, sinceHitMe, sinceShieldDisabled, enemySinceSwing, sinceEnemyWhiff, combo,
            posF, posR, wallDist, crossbowCharge, bowDraw, arrows, leadYawErr, leadPitchErr, aimWidths = 5, flightTicks,
            arrowFwd, arrowRight;
        public boolean visible, crosshair, onGround, enemyOnGround = true, shieldUp, shieldActive, enemyShieldUp,
            enemyRangedUse, enemyLoaded, enemyShieldActive, enemySprinting, sprinting, crossbowLoaded, enemyStill,
            clearShot, arrowNear;
        public String weapon, enemyWeapon = "none";
        public double[] terrain;
    }

    public View view(double cx, double cz) {
        Snap me = body.now();
        Snap.Enemy e = enemy.entity();
        double fx = -Math.sin(me.yaw), fz = -Math.cos(me.yaw);
        double rx = Math.cos(me.yaw), rz = -Math.sin(me.yaw);
        double half = 15;
        View v = new View();
        v.visible = e != null;
        v.myVelF = me.vx * fx + me.vz * fz;
        v.myVelR = me.vx * rx + me.vz * rz;
        v.myVelY = me.vy;
        v.onGround = me.onGround;
        v.hp = me.health;
        Double eh = enemy.health();
        v.enemyHp = fairHealth ? hpEst.value() : eh != null ? eh : 20;
        v.charge = charge();
        v.enemyCharge = enemy.chargeEstimate();
        v.weapon = weapon();
        v.shieldUp = shieldUp;
        v.shieldActive = shieldUp && shieldTicks >= SHIELD_DELAY_TICKS;
        v.shieldCooldown = shieldCooldown;
        v.enemyShieldUp = enemy.shieldUp();
        v.enemyRangedUse = enemy.rangedUse();
        v.enemyLoaded = enemy.crossbowLoaded();
        v.enemyShieldActive = enemy.shieldActive();
        v.enemyShieldCooldown = enemy.shieldCooldown;
        v.enemySprinting = enemy.sprinting();
        v.sinceIHit = ticksSinceIHit;
        v.sinceHitMe = ticksSinceHitMe;
        v.sinceShieldDisabled = ticksSinceShieldDisabled;
        v.enemySinceSwing = enemy.ticksSinceSwing;
        v.sinceEnemyWhiff = ticksSinceEnemyWhiff;
        v.combo = combo;
        double px = me.x - cx, pz = me.z - cz;
        v.posF = px * fx + pz * fz;
        v.posR = px * rx + pz * rz;
        v.wallDist = half - Math.max(Math.abs(me.x - cx), Math.abs(me.z - cz));
        v.sprinting = body.control("sprint");
        v.crossbowLoaded = loaded;
        v.crossbowCharge = charging ? Math.min((double) crossbowTicks / CROSSBOW_CHARGE_TICKS, 1) : 0;
        v.bowDraw = drawing ? Math.min((double) bowTicks / BOW_FULL_TICKS, 1) : 0;
        v.arrows = arrows;
        v.terrain = terrain();
        nearArrow(v, fx, fz, rx, rz);
        if (e == null) {
            return v;
        }
        double eyeY = me.y + EYE;
        double dx = e.x - me.x, dy = e.y + 1.2 - eyeY, dz = e.z - me.z;
        double horiz = hypot(dx, dz);
        v.yawErr = wrap(Math.atan2(-dx, -dz) - me.yaw);
        v.pitchErr = Math.atan2(dy, horiz) - me.pitch;
        v.dist = horiz;
        v.reachDist = pointBoxDistance(me.x, eyeY, me.z, e.x, e.y, e.z);
        v.dy = e.y - me.y;
        v.crosshair = crosshairOnEnemy(REACH);
        v.enemyVelF = enemy.vx * fx + enemy.vz * fz;
        v.enemyVelR = enemy.vx * rx + enemy.vz * rz;
        v.enemyVelY = enemy.vy;
        Ballistics b = Ballistics.solve(dx, dy, dz, enemy.vx, enemy.vy, enemy.vz, me.vx, me.vy, me.vz, me.yaw, me.pitch,
            "bow".equals(v.weapon), drawing, bowTicks, me.onGround, e.y, enemy.onGround(), 0, ballisticFloorY);
        v.leadYawErr = b.leadYawErr;
        v.leadPitchErr = b.leadPitchErr;
        v.aimWidths = b.aimWidths;
        v.flightTicks = b.flightTicks;
        v.enemyStill = hypot(enemy.vx, enemy.vz) < 0.02;
        double len = hypot(dx, dy, dz);
        v.clearShot = len < 0.01 || body.blocks().raycast(me.x, eyeY, me.z, dx / len, dy / len, dz / len, len) < 0;
        v.enemyOnGround = enemy.onGround();
        v.enemyWeapon = weaponOf(e.held);
        double tx = me.x - e.x, tz = me.z - e.z;
        double n = hypot(tx, tz);
        if (n == 0) {
            n = 1;
        }
        v.enemyFacing = (-Math.sin(e.yaw) * tx + -Math.cos(e.yaw) * tz) / n;
        v.enemyFacingAngle = wrap(Math.atan2(-tx, -tz) - e.yaw) / Math.PI;
        return v;
    }

    void nearArrow(View v, double fx, double fz, double rx, double rz) {
        Snap me = body.now();
        double bestD = Double.POSITIVE_INFINITY;
        double[] best = null;
        for (GroundArrow a : groundArrows.values()) {
            double ddx = a.x - me.x, ddy = a.y - me.y, ddz = a.z - me.z;
            double h = hypot(ddx, ddz);
            if (!a.known || h > ARROW_SEE_BLOCKS || ddy < -PICKUP_BELOW || ddy > PLAYER_H + PICKUP_ABOVE || h >= bestD) {
                continue;
            }
            best = new double[]{ddx, ddz};
            bestD = h;
        }
        if (best == null) {
            v.arrowNear = false;
            v.arrowFwd = 0;
            v.arrowRight = 0;
            return;
        }
        v.arrowNear = true;
        v.arrowFwd = best[0] * fx + best[1] * fz;
        v.arrowRight = best[0] * rx + best[1] * rz;
    }

    /** The 126 inputs (125 without the kind input), the last 4 are the strategy inputs as given. */
    public double[] observe(double cx, double cz, double roundTime, double[] strategy) {
        View v = view(cx, cz);
        int[] p = prevAction;
        double[] o = new double[OBS_DIM + (kindInput ? 1 : 0)];
        int k = 0;
        o[k++] = v.yawErr / Math.PI;
        o[k++] = clamp(v.pitchErr / (Math.PI / 2), -1, 1);
        o[k++] = clamp(v.dist / 8, 0, 2);
        o[k++] = clamp(v.reachDist / 4, 0, 2);
        o[k++] = clamp(v.dy / 3, -2, 2);
        o[k++] = v.crosshair ? 1 : 0;
        o[k++] = clamp(v.myVelF * 3, -3, 3);
        o[k++] = clamp(v.myVelR * 3, -3, 3);
        o[k++] = clamp(v.myVelY * 3, -3, 3);
        o[k++] = clamp(v.enemyVelF * 3, -3, 3);
        o[k++] = clamp(v.enemyVelR * 3, -3, 3);
        o[k++] = clamp(v.enemyVelY * 3, -3, 3);
        o[k++] = v.onGround ? 1 : 0;
        o[k++] = v.enemyOnGround ? 1 : 0;
        o[k++] = v.hp / 20;
        o[k++] = v.enemyHp / 20;
        o[k++] = v.charge;
        o[k++] = v.enemyCharge;
        o[k++] = v.weapon.equals("axe") ? 1 : 0;
        o[k++] = v.weapon.equals("sword") ? 1 : 0;
        o[k++] = v.enemyWeapon.equals("axe") ? 1 : 0;
        o[k++] = v.enemyWeapon.equals("sword") ? 1 : 0;
        o[k++] = v.shieldUp ? 1 : 0;
        o[k++] = v.shieldActive ? 1 : 0;
        o[k++] = v.shieldCooldown / SHIELD_DISABLE_TICKS;
        o[k++] = v.enemyShieldUp ? 1 : 0;
        o[k++] = v.enemyShieldActive ? 1 : 0;
        o[k++] = v.enemyShieldCooldown / SHIELD_DISABLE_TICKS;
        o[k++] = v.enemyFacing;
        o[k++] = v.enemyFacingAngle;
        o[k++] = v.enemySprinting ? 1 : 0;
        o[k++] = Math.min(v.sinceIHit, 40) / 40;
        o[k++] = Math.min(v.sinceHitMe, 40) / 40;
        o[k++] = Math.min(v.sinceShieldDisabled, 40) / 40;
        o[k++] = Math.min(v.enemySinceSwing, 40) / 40;
        o[k++] = Math.min(v.sinceEnemyWhiff, 40) / 40;
        o[k++] = Math.min(v.combo, 5) / 5;
        o[k++] = clamp(v.posF / 12, -1.5, 1.5);
        o[k++] = clamp(v.posR / 12, -1.5, 1.5);
        o[k++] = clamp(v.wallDist / 12, 0, 1);
        o[k++] = v.sprinting ? 1 : 0;
        o[k++] = roundTime;
        o[k++] = new double[]{0, 1, -1}[p[0]];
        o[k++] = new double[]{0, -1, 1}[p[1]];
        o[k++] = p[2];
        o[k++] = p[3];
        o[k++] = YAW_STEPS[p[4]] / 90;
        o[k++] = p[6] / 2.0;
        o[k++] = p[7];
        for (int i = 0; i < 49; i++) {
            o[k++] = v.terrain[i];
        }
        o[k++] = Math.min(v.terrain[49], 5) / 5;
        o[k++] = Math.sin(v.terrain[50]);
        o[k++] = Math.cos(v.terrain[50]);
        o[k++] = v.weapon.equals("crossbow") ? 1 : 0;
        o[k++] = v.crossbowLoaded ? 1 : 0;
        o[k++] = v.crossbowCharge;
        o[k++] = Math.min(v.arrows, ARROWS) / (double) ARROWS;
        o[k++] = v.enemyWeapon.equals("crossbow") ? 1 : 0;
        o[k++] = v.weapon.equals("bow") ? 1 : 0;
        o[k++] = v.bowDraw;
        o[k++] = v.enemyWeapon.equals("bow") ? 1 : 0;
        o[k++] = v.enemyRangedUse ? 1 : 0;
        o[k++] = Math.min(v.dist / 32, 1.5);
        o[k++] = clamp(v.leadYawErr / (Math.PI / 6), -2, 2);
        o[k++] = clamp(v.leadPitchErr / (Math.PI / 6), -2, 2);
        o[k++] = Math.min(v.aimWidths, 5) / 5;
        o[k++] = Math.min(v.flightTicks / 20, 2);
        o[k++] = v.enemyStill ? 1 : 0;
        o[k++] = v.clearShot ? 1 : 0;
        o[k++] = v.arrowNear ? 1 : 0;
        o[k++] = v.arrowFwd / ARROW_SEE_BLOCKS;
        o[k++] = v.arrowRight / ARROW_SEE_BLOCKS;
        o[k++] = v.enemyLoaded ? 1 : 0;
        if (kindInput) {
            o[k++] = enemyIsMob() ? 1 : 0;
        }
        for (int i = 0; i < 4; i++) {
            o[k++] = strategy[i];
        }
        for (int i = 0; i < o.length; i++) {
            if (!Double.isFinite(o[i])) {
                o[i] = 0;
            }
        }
        return o;
    }
}
