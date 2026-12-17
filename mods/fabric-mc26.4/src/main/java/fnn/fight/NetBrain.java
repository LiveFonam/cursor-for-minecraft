package fnn.fight;

import java.util.Random;
import net.minecraft.network.protocol.Packet;
import net.minecraft.world.entity.LivingEntity;
import fnn.bot.BotPlayer;
import fnn.bot.Brain;
import fnn.fighter.Fighter;

/**
 * The trained network driving a bot through the ported Fighter, on the bridge's clock: a decision every 2 ticks
 * (observe, strategy mask, network, a sampled action, act), the Fighter's own tick after every physics tick, and the
 * bot's packets as its events. The mask is the strategy runtime's, narrowed by the skill experts (shield gate, the
 * scripted shooter, the X1 blocker network), as play.py runs them.
 */
public final class NetBrain implements Brain {
    public static final int TICKS_PER_STEP = 2;
    public static final int CLOCK_STEPS = 600;

    public final Models.Model model;
    public final ServerBody body;
    public final Fighter fighter;
    private final Random rng = new Random();
    private StrategyRuntime strategy;
    private final Skills skills;
    public int shootingDecisions, shieldingDecisions, gateDecisions;
    /** Phase 3: play.py's per round action delay (bridge.js PingQueue with ping (0, 1)): each round draws 0 or 1
     *  decision, and with 1 every action takes effect one decision after it was chosen (idle first). */
    public boolean pingDelay = true;
    public int delay;
    private int[] previous = Fighter.IDLE_ACTION;
    /** Phase 3: server ticks between a decision and its effect. A mineflayer client's keys reach its own physics on its
     *  next client tick and its clicks reach the server on the next server tick, so its action lands 1 or 2 ticks after
     *  what it saw, where this bot's would land in the same tick. 0 keeps the same tick. */
    public int actionLatencyTicks = 0;
    /** The human reaction delay (duels against a person, on by default there, so the bot never wins on reflexes): each round draws reactionMs between
     *  reactionLo and reactionHi, and every action the network chooses lands that long after its decision, rounded to
     *  ticks, plus 0 or 1 tick of jitter. 0 and 0 is off. */
    public int reactionLo, reactionHi, reactionMs;
    /** The bot's network ping in ms (0 is off, 35 by default in duels and fights, config bot_ping_ms). What the bot sees
     *  reaches it pingMs / 2 late and its actions reach the server pingMs / 2 late, like a client with this ping whose
     *  clock is not locked to the server's. Before each decision the moment of the bot's client tick inside the 50 ms
     *  server tick is drawn (phi, uniform in 0 to 50 ms after the server tick). A packet the server sent at the end of
     *  the last tick has arrived when phi is at least pingMs / 2, else that tick's packets are held one more tick. The
     *  action reaches the server at phi + pingMs / 2 and lands one tick later when that passes the next tick. With 35 ms
     *  that is 35% of decisions seeing one tick late, 35% acting one tick late and 30% neither, so the expected extra
     *  delay from what happened to its effect is exactly the ping. The bot's own body stays instant (a client simulates
     *  its own movement), only the packets about everything else and the actions are delayed. Separate from the reaction
     *  delay, which adds on top. */
    public int pingMs;
    private int holdNext, extraNext, holdNow, extraNow;
    /** packets held for the ping: {Integer tick stamp, Packet} */
    private final java.util.ArrayDeque<Object[]> inbox = new java.util.ArrayDeque<>();
    public int pingDecisions, viewLateDecisions, actionLateDecisions;
    /** How far the enemy the bot sees is from where the server has it, summed over the round's decisions (blocks) */
    public double viewErrorSum;
    public int viewErrorCount;
    /** The server's own enemy position at the start of each of the last 8 bot ticks, newest first, to measure how many
     *  ticks old the bot's view is (the lag that fits best while the enemy moves) */
    private final double[][] truth = new double[8][];
    public double viewLagSum;
    public int viewLagCount;
    /** decided actions waiting for their tick: {tick it lands, action...}. A queue, so a latency of 2 or more ticks
     *  never drops an action when the next decision comes before the last one has landed (A/B run 3 found this) */
    private final java.util.ArrayDeque<Pending> queue = new java.util.ArrayDeque<>();

    /** A decided action waiting for its tick, with the look the bot had when it decided */
    private record Pending(int tick, int[] action, double yaw, double pitch) {
    }

    /** Delayed actions turn from the look they were decided at (see Fighter.act). False is the old behavior, every
     *  step taken from the look at the moment it lands. */
    public boolean lookFromDecision = true;
    public double centerX, centerZ;
    public int steps;          // decisions this round, the round time input is steps / 600
    private int ticks;
    public boolean paused;     // frozen, for a countdown
    public int decisions;
    public double lastDecisionMicros;

    public NetBrain(BotPlayer bot, LivingEntity enemy, Models.Model model, boolean naturalRegen) {
        this.model = model;
        this.body = new ServerBody(bot, enemy);
        this.fighter = new Fighter(body);
        body.fighter = fighter;
        fighter.kindInput = model.net().obsDim == Fighter.OBS_DIM + 1;
        fighter.terrainFeetY = null;  // the bot's own feet level, not the bridge arena's y 100
        fighter.setFairHealth(true, kindOf(enemy), naturalRegen);
        this.strategy = model.runtime();
        Skills sk = null;
        try {
            sk = new Skills(new Skills.Blocker(Models.blocker(), rng));
        } catch (java.io.IOException e) {
            fnn.FnnMod.LOG.error(fnn.Names.TAG + "the X1 blocker network is missing, playing without the skill experts", e);
        }
        this.skills = sk;
        centerX = bot.getX();
        centerZ = bot.getZ();
    }

    static String kindOf(LivingEntity e) {
        return e == null || e instanceof net.minecraft.world.entity.player.Player ? "player" : "basic";
    }

    /** A fresh round: the Fighter's state, the strategy state and the clock, around a new arena center. */
    public void newRound(double cx, double cz, double floorY) {
        flushInbox();  // anything still held from before belongs to the old round
        body.refresh();
        fighter.reset(true);
        fighter.ballisticFloorY = floorY;
        strategy = model.runtime();
        centerX = cx;
        centerZ = cz;
        steps = 0;
        ticks = 0;
        shootingDecisions = 0;
        shieldingDecisions = 0;
        gateDecisions = 0;
        delay = pingDelay ? rng.nextInt(2) : 0;
        queue.clear();
        pingDecisions = 0;
        viewLateDecisions = 0;
        actionLateDecisions = 0;
        viewErrorSum = 0;
        viewErrorCount = 0;
        viewLagSum = 0;
        viewLagCount = 0;
        java.util.Arrays.fill(truth, null);
        drawPhase();
        body.attacks = 0;
        body.attackerSlowdownsUndone = 0;
        previous = Fighter.IDLE_ACTION;
    }

    public void setEnemy(LivingEntity e) {
        body.setEnemy(e);
    }

    /** Draws where the bot's next decision falls inside the server tick, see pingMs. 0 and 0 when off or paused. */
    private void drawPhase() {
        if (pingMs <= 0 || paused || ticks % TICKS_PER_STEP != 0) {
            holdNext = 0;
            extraNext = 0;
            return;
        }
        double oneWay = pingMs / 2.0;
        double phi = 50.0 * (1.0 - rng.nextDouble());  // (0, 50] ms after the server tick
        holdNext = Math.max(0, (int) Math.ceil((oneWay - phi) / 50.0));
        extraNext = (int) Math.ceil((phi + oneWay) / 50.0) - 1;
    }

    /** Hands the held packets to the bot's view, all but those that arrived in the last holdNow ticks */
    private void deliver() {
        while (!inbox.isEmpty() && (int) inbox.peekFirst()[0] <= ticks - holdNow) {
            body.onPacket((Packet<?>) inbox.pollFirst()[1]);
        }
    }

    private void flushInbox() {
        while (!inbox.isEmpty()) {
            body.onPacket((Packet<?>) inbox.pollFirst()[1]);
        }
    }

    @Override
    public void tick(BotPlayer bot) {
        net.minecraft.world.entity.LivingEntity e = body.enemy;
        System.arraycopy(truth, 0, truth, 1, truth.length - 1);
        truth[0] = e == null ? null : new double[]{e.getX(), e.getY(), e.getZ()};
        holdNow = paused ? 0 : holdNext;
        extraNow = paused ? 0 : extraNext;
        deliver();
        tickInner(bot);
        drawPhase();
    }

    private void tickInner(BotPlayer bot) {
        body.refresh();
        if (paused) {
            fighter.stopEverything();
            body.applyControls();
            return;
        }
        if (ticks % TICKS_PER_STEP == 0) {
            long t0 = System.nanoTime();
            double[] obs = fighter.observe(centerX, centerZ, Math.min(1.0, steps / (double) CLOCK_STEPS), new double[4]);
            for (int i = 0; i < obs.length; i++) {
                obs[i] = (float) obs[i];  // Python's runtime and experts read the float32 observation
            }
            double[] inputs = new double[4];
            boolean[] mask = strategy.step(obs, inputs);
            for (int k = 0; k < 4; k++) {
                obs[obs.length - 4 + k] = (float) inputs[k];
            }
            if (skills != null) {
                mask = skills.apply(obs, mask, strategy.rulesOf(strategy.letter()));
                switch (skills.last) {
                    case "shoot" -> shootingDecisions++;
                    case "shield" -> shieldingDecisions++;
                    case "gate" -> gateDecisions++;
                    default -> { }
                }
            }
            float[] x = new float[obs.length];
            for (int i = 0; i < obs.length; i++) {
                x[i] = (float) obs[i];
            }
            int[] action = model.net().sample(model.net().logits(x), mask, rng);
            int[] applied = delay == 0 ? action : previous;
            previous = action;
            net.minecraft.world.entity.LivingEntity en = body.enemy;
            if (en != null && body.clientView && body.view.present && body.view.enemyId == en.getId()) {
                viewErrorSum += Math.sqrt(en.distanceToSqr(body.view.x, body.view.y, body.view.z));
                viewErrorCount++;
                measureLag();
            }
            if (pingMs > 0) {
                pingDecisions++;
                viewLateDecisions += holdNow > 0 ? 1 : 0;
                actionLateDecisions += extraNow > 0 ? 1 : 0;
            }
            int latency = actionLatencyTicks + extraNow + (reactionMs > 0 ? (int) Math.round(reactionMs / 50.0) + rng.nextInt(2) : 0);
            if (latency > 0) {
                fnn.fighter.Snap me = body.now();
                queue.addLast(new Pending(ticks + latency, applied, me.yaw, me.pitch));
            } else {
                fighter.act(applied);
            }
            lastDecisionMicros = (System.nanoTime() - t0) / 1000.0;
            steps++;
            decisions++;
        }
        while (!queue.isEmpty() && ticks >= queue.peekFirst().tick()) {
            Pending item = queue.pollFirst();
            if (lookFromDecision) {
                fighter.act(item.action(), item.yaw(), item.pitch());
            } else {
                fighter.act(item.action());
            }
        }
        ticks++;
        body.applyControls();
    }

    /** Which of the last 8 server positions the view matches best, counted only while the enemy moved more than 0.3
     *  blocks over them, so a standing enemy never counts */
    private void measureLag() {
        if (truth[truth.length - 1] == null) {
            return;
        }
        double moved = Math.hypot(truth[0][0] - truth[truth.length - 1][0], truth[0][2] - truth[truth.length - 1][2]);
        if (moved < 0.3) {
            return;
        }
        int best = 0;
        double bestD = Double.MAX_VALUE;
        for (int k = 0; k < truth.length; k++) {
            double d = Math.hypot(truth[k][0] - body.view.x, truth[k][2] - body.view.z);
            if (d < bestD - 1e-9) {
                bestD = d;
                best = k;
            }
        }
        viewLagSum += best;
        viewLagCount++;
    }

    /** Mean ticks between the server's own position of the enemy and the one the bot sees, this round */
    public double meanViewLag() {
        return viewLagCount == 0 ? 0 : viewLagSum / viewLagCount;
    }

    /** Mean distance in blocks between the enemy the bot sees and the server's own position of it, this round */
    public double meanViewError() {
        return viewErrorCount == 0 ? 0 : viewErrorSum / viewErrorCount;
    }

    /** Draws this round's reaction time (call before newRound), returns it in ms, 0 when off */
    public int drawReaction() {
        reactionMs = reactionHi > 0 ? reactionLo + rng.nextInt(reactionHi - reactionLo + 1) : 0;
        return reactionMs;
    }

    @Override
    public void afterPhysics(BotPlayer bot) {
        body.refresh();
        if (!paused) {
            fighter.tickAll();
        }
    }

    @Override
    public void onPacket(BotPlayer bot, Packet<?> packet) {
        if (holdNext > 0 || !inbox.isEmpty()) {
            inbox.addLast(new Object[]{ticks, packet});  // held for the ping, in order
        } else {
            body.onPacket(packet);  // no hold before the next decision: exactly as without a ping
        }
    }

    @Override
    public String describe() {
        return model.name() + (paused ? " (waiting)" : "");
    }
}
