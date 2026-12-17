package fnn.bot;

import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.Mth;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.phys.Vec3;

/**
 * The prototype's scripted fighter: face the nearest other player, walk at them, sprint when far, jump over a step
 * it walks into, and swing when they are in reach and the vanilla attack cooldown is full.
 */
public class ChaseBrain implements Brain {
    private static final double SEE = 48.0;           // blocks, players farther away are ignored
    private static final double STOP = 1.6;           // blocks, closer than this it stops walking forward
    private static final double SPRINT_FROM = 3.5;    // blocks

    public int swings;
    public int ticks;
    private String lastTarget;

    @Override
    public void tick(BotPlayer bot) {
        ticks++;
        ServerPlayer target = nearest(bot);
        if (target == null) {
            bot.zza = 0;
            bot.xxa = 0;
            bot.setJumping(false);
            bot.setSprinting(false);
            lastTarget = null;
            return;
        }
        String name = target.getGameProfile().name();
        if (!name.equals(lastTarget)) {
            BotPlayer.LOG.info(fnn.Names.TAG + "{} targets {}", bot.getGameProfile().name(), name);
            lastTarget = name;
        }
        // look at their chest, the way the axe bots aim (fighter.js: their feet plus 1.2)
        Vec3 eye = bot.getEyePosition();
        double dx = target.getX() - eye.x;
        double dy = target.getY() + 1.2 - eye.y;
        double dz = target.getZ() - eye.z;
        double horiz = Math.sqrt(dx * dx + dz * dz);
        float yaw = (float) (Mth.atan2(dz, dx) * Mth.RAD_TO_DEG) - 90f;
        float pitch = (float) (-(Mth.atan2(dy, horiz) * Mth.RAD_TO_DEG));
        bot.setYRot(yaw);
        bot.setYHeadRot(yaw);
        bot.setXRot(Math.clamp(pitch, -90f, 90f));

        bot.zza = horiz > STOP ? 1f : 0f;
        bot.xxa = 0f;
        bot.setSprinting(horiz > SPRINT_FROM && bot.zza > 0);
        bot.setJumping(bot.horizontalCollision && bot.onGround());

        // Full charge. Not >= 1.0: on 1.21.11 the sword's -2.4 attack speed modifier is a float, the attribute reads
        // 1.5999999 and the scale at 12 ticks is 0.99999994, so a strict 1.0 waited a 13th tick (measured on a real server)
        float charge = bot.getAttackStrengthScale(0.5f);
        if (charge > 0.999f && bot.isWithinEntityInteractionRange(target, 0.0) && bot.hasLineOfSight(target)) {
            float before = target.getHealth();
            bot.attack(target);
            // 26.4: what the server does for the client's punch packet (the swing with the item's attack animation,
            // then the charge restarts)
            bot.swing(InteractionHand.MAIN_HAND, bot.getMainHandItem().getAttackAnimation(), false);
            bot.resetAttackStrengthTicker();
            swings++;
            BotPlayer.LOG.info(fnn.Names.TAG + "{} swing {} at {} tick {} charge {} reach {} target health {} -> {}",
                bot.getGameProfile().name(), swings, name, ticks, String.format("%.2f", charge),
                String.format("%.2f", Math.sqrt(target.getBoundingBox().distanceToSqr(eye))),
                String.format("%.1f", before), String.format("%.1f", target.getHealth()));
        }
    }

    private static ServerPlayer nearest(BotPlayer bot) {
        ServerPlayer best = null;
        double bestD = SEE * SEE;
        for (ServerPlayer p : bot.level().players()) {
            if (p == bot || p instanceof BotPlayer || !p.isAlive() || p.isSpectator() || p.isCreative()) {
                continue;
            }
            double d = p.distanceToSqr(bot);
            if (d < bestD) {
                bestD = d;
                best = p;
            }
        }
        return best;
    }
}
