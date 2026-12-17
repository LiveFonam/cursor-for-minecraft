package fnn.fight;

import net.minecraft.network.protocol.Packet;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.ai.attributes.AttributeInstance;
import net.minecraft.world.entity.ai.attributes.Attributes;
import fnn.FnnMod;
import fnn.bot.BotPlayer;
import fnn.bot.Brain;

/**
 * The mod bot as the "human" of the axe bridge (play.py's opponent mode), for the A/B test against the bridge bot: the
 * bridge runs the rounds (kit, heal, teleport, its 3, 2, 1 that freezes the human with the axebot:countdown modifier,
 * the result), this bot fights its agent in the bridge's arena with the arena's own center and heights. A round starts
 * for the bot when the countdown freeze comes off, it dies like a player (the bridge reads the death) and waits for
 * the next countdown.
 */
public final class Spar implements Brain {
    static final Identifier FREEZE = Identifier.fromNamespaceAndPath("axebot", "countdown");
    public final NetBrain net;
    final String targetName;
    final double cx, cz;
    boolean waiting = true, sawFreeze;
    int lastDeaths;
    public int rounds;

    public Spar(BotPlayer bot, String targetName, int arena, Models.Model model, boolean legacy) {
        this(bot, targetName, arena, model, legacy, 0);
    }

    public Spar(BotPlayer bot, String targetName, int arena, Models.Model model, boolean legacy, int latency) {
        this.net = new NetBrain(bot, null, model, false);
        this.targetName = targetName;
        this.cx = arena * 64;
        this.cz = 0;
        net.fighter.terrainFeetY = 100;
        if (legacy) {
            net.body.clientView = false;
            net.body.noAttackerSlowdown = false;
            net.pingDelay = false;
        }
        net.actionLatencyTicks = latency;
        net.lookFromDecision = false;  // the A/B arms ran with every look step taken from the look when it landed
        bot.reviveOnDeath = true;
    }

    @Override
    public void tick(BotPlayer bot) {
        AttributeInstance speed = bot.getAttribute(Attributes.MOVEMENT_SPEED);
        boolean frozen = speed != null && speed.hasModifier(FREEZE);
        if (bot.deaths != lastDeaths) {
            lastDeaths = bot.deaths;
            waiting = true;
            sawFreeze = false;
        }
        ServerPlayer target = bot.level().getServer().getPlayerList().getPlayerByName(targetName);
        if (frozen) {
            sawFreeze = true;
            waiting = true;  // a countdown always starts a new round, whoever won the last one (A/B run 1 found this)
        }
        if (waiting && sawFreeze && !frozen && target != null) {
            if (rounds > 0) {
                FnnMod.LOG.info(fnn.Names.TAG + "spar {} round {} done: {} decisions, {} attacks, experts shooting {} shielding {} gate {}, "
                    + "slowdowns undone {}", bot.getGameProfile().name(), rounds, net.steps, net.body.attacks, net.shootingDecisions,
                    net.shieldingDecisions, net.gateDecisions, net.body.attackerSlowdownsUndone);
            }
            waiting = false;
            // the bridge gives its human a kit in another layout (a loaded crossbow in slot 1), this network knows the
            // agent's: axe, sword, crossbow, bow in hotbar slots 1 to 4, 6 arrows
            Kit.give(bot);
            net.setEnemy(target);
            net.newRound(cx, cz, 100);
            net.paused = false;
            rounds++;
            FnnMod.LOG.info(fnn.Names.TAG + "spar {} round {} starts against {}, action delay {}", bot.getGameProfile().name(), rounds,
                targetName, net.delay);
        }
        if (waiting || frozen || target == null) {
            net.paused = true;
        }
        net.tick(bot);
    }

    @Override
    public void afterPhysics(BotPlayer bot) {
        net.afterPhysics(bot);
    }

    @Override
    public void onPacket(BotPlayer bot, Packet<?> packet) {
        net.onPacket(bot, packet);
    }

    @Override
    public String describe() {
        return "spar vs " + targetName + ", round " + rounds + (waiting ? " (waiting)" : "");
    }
}
