package fnn.fight;

import java.util.Comparator;
import java.util.Locale;
import java.util.Set;
import net.minecraft.network.chat.Component;
import net.minecraft.network.protocol.Packet;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.phys.Vec3;
import fnn.Config;
import fnn.FnnMod;
import fnn.bot.BotPlayer;
import fnn.bot.Brain;

/**
 * A bodyguard: a bot that belongs to one player, follows or holds a spot, and fights with the trained network according
 * to its stance. A player may have several at once, of any level. Out of a fight a scripted follower walks it.
 *
 *   aggressive  attacks hostile mobs near it, whatever its owner attacks, and (only with the setting
 *               aggressive_attacks_players) players who come close to its owner. Also defends.
 *   defensive   fights only whoever hits its owner or itself (the default)
 *   passive     follows and never attacks, not even on an order
 *   guard       holds a spot and fights hostile mobs that come within guard_radius of it, and whoever hits it or its
 *               owner nearby (players who come close only with aggressive_attacks_players)
 *
 * It never targets its owner, its owner's other bodyguards, or other players' bodyguards (unless the setting
 * bodyguards_fight_bodyguards allows it), and Matches blocks any damage between them as well. It keeps the human
 * reaction delay and the ping of duels.
 */
public final class Bodyguard implements Brain {
    static final double ENGAGE = 16, GIVE_UP = 32, TELEPORT = 32, FOLLOW_STOP = 2.5, SPRINT_FROM = 6;
    static final int RECENT = 100;  // ticks an attack on the owner or the bot counts, 5 s

    public enum Stance {
        AGGRESSIVE, DEFENSIVE, PASSIVE, GUARD;

        public String word() {
            return name().toLowerCase(Locale.ROOT);
        }

        public static Stance parse(String w) {
            for (Stance s : values()) {
                if (s.word().equalsIgnoreCase(w)) {
                    return s;
                }
            }
            return null;
        }
    }

    public final ServerPlayer owner;
    public final BotPlayer bot;
    public final Models.Level level;
    final NetBrain net;
    Stance stance;
    boolean staying;      // holds a spot (stay, or the guard stance) instead of following
    Vec3 post;
    LivingEntity target;  // an explicit attack order
    boolean engaged;
    float retreatHp = 0;  // 0: never
    int retreatTicks;
    int slot;             // its place around the owner while following
    public int engagements;
    public Joins.Setup joined;  // set for a bot that joined as someone (/<root> join), null for a summoned one

    Bodyguard(ServerPlayer owner, BotPlayer bot, Models.Level level, Models.Model model, boolean regen, Stance stance, int pingMs) {
        this.owner = owner;
        this.bot = bot;
        this.level = level;
        this.net = new NetBrain(bot, null, model, regen);
        net.pingMs = pingMs;
        net.pingDelay = false;  // the flat ping and the reaction delay, as in duels
        net.reactionLo = Config.reactionLo;
        net.reactionHi = Config.reactionHi;
        setStance(stance);
    }

    public String name() {
        return bot.getGameProfile().name();
    }

    void say(String text) {
        owner.sendSystemMessage(Component.literal("<" + name() + "> " + text));
    }

    public Stance stance() {
        return stance;
    }

    // ------------------------------------------------------------------ orders, each returns what it did

    public String follow() {
        staying = false;
        if (stance == Stance.GUARD) {
            stance = Stance.DEFENSIVE;
            return "following you, stance defensive";
        }
        return "following you";
    }

    public String stay() {
        staying = true;
        post = bot.position();
        target = null;
        return "staying here";
    }

    public String stop() {
        target = null;
        disengage();
        return "stopped";
    }

    public String attack(LivingEntity t) {
        if (stance == Stance.PASSIVE) {
            return "passive, it never attacks (" + fnn.Names.CMD + " stance defensive changes that)";
        }
        if (!allowed(t)) {
            return "will not attack that one";
        }
        target = t;
        return "going for " + t.getName().getString();
    }

    public String retreat(float hp) {
        retreatHp = hp;
        return hp <= 0 ? "no retreat limit" : "backs off at " + hp + " health or less";
    }

    public String setStance(Stance s) {
        boolean wasGuard = stance == Stance.GUARD;
        stance = s;
        if (wasGuard && s != Stance.GUARD) {
            staying = false;  // leaving the guard stance, back to following
        }
        if (s == Stance.GUARD) {
            staying = true;
            post = bot.position();
        }
        if (s == Stance.PASSIVE) {
            target = null;
            disengage();
        }
        return "stance " + s.word() + (s == Stance.GUARD ? ", guarding this spot (radius " + Config.guardRadius + ")"
            : wasGuard ? ", following you again" : "");
    }

    // ------------------------------------------------------------------ who it may fight

    /** Never its owner, its owner's other bodyguards, players in creative or spectator, or other players' bodyguards
     *  unless bodyguards_fight_bodyguards is on. Any other bot (a duel's) only with that setting too. */
    boolean allowed(LivingEntity e) {
        if (e == null || e == owner || e == bot || !e.isAlive() || e.isRemoved()) {
            return false;
        }
        if (e instanceof BotPlayer b) {
            Bodyguard other = Matches.bodyguardOf(b);
            if (other != null && other.owner == owner) {
                return false;
            }
            return Config.bodyguardsFightBodyguards;
        }
        if (e instanceof Player p && (p.isCreative() || p.isSpectator())) {
            return false;
        }
        return true;
    }

    boolean usable(LivingEntity e, double from) {
        return allowed(e) && e.level() == bot.level() && e.distanceTo(bot) <= from;
    }

    LivingEntity pickTarget() {
        if (stance == Stance.PASSIVE) {
            target = null;
            return null;
        }
        if (target != null && !usable(target, GIVE_UP)) {
            target = null;
        }
        if (target != null) {
            return target;
        }
        // defend: whoever hit the owner or the bot in the last 5 s (a guard only near its spot)
        for (LivingEntity who : new LivingEntity[]{owner, bot}) {
            LivingEntity by = who.getLastHurtByMob();
            if (by != null && who.tickCount - who.getLastHurtByMobTimestamp() < RECENT && usable(by, GIVE_UP)
                && (stance != Stance.GUARD || post == null || by.position().distanceTo(post) <= Config.guardRadius + ENGAGE)) {
                return by;
            }
        }
        ServerLevel lv = bot.level();
        if (stance == Stance.AGGRESSIVE) {
            // whatever the owner just attacked
            LivingEntity hit = owner.getLastHurtMob();
            if (hit != null && owner.tickCount - owner.getLastHurtMobTimestamp() < RECENT && usable(hit, GIVE_UP)) {
                return hit;
            }
            LivingEntity mob = nearest(lv, bot.position(), ENGAGE, e -> e instanceof Enemy);
            if (mob != null) {
                return mob;
            }
            if (Config.aggressiveAttacksPlayers && owner.level() == lv) {
                return nearest(lv, owner.position(), Config.aggressivePlayerRadius, e -> e instanceof Player);
            }
        }
        if (stance == Stance.GUARD && post != null) {
            LivingEntity mob = nearest(lv, post, Config.guardRadius, e -> e instanceof Enemy);
            if (mob != null) {
                return mob;
            }
            if (Config.aggressiveAttacksPlayers) {
                return nearest(lv, post, Config.guardRadius, e -> e instanceof Player);
            }
        }
        return null;
    }

    LivingEntity nearest(ServerLevel lv, Vec3 around, double radius, java.util.function.Predicate<LivingEntity> kind) {
        return lv.getEntitiesOfClass(LivingEntity.class, new net.minecraft.world.phys.AABB(around, around).inflate(radius),
                e -> kind.test(e) && allowed(e) && e.position().distanceTo(around) <= radius)
            .stream().min(Comparator.comparingDouble(e -> e.distanceToSqr(bot))).orElse(null);
    }

    // ------------------------------------------------------------------ every tick

    void disengage() {
        if (engaged) {
            net.fighter.stopEverything();
            net.body.applyControls();
            engaged = false;
            Kit.give(bot);  // a fresh kit, arrows back to 6, the crossbow unloaded, the slots the network knows
        }
    }

    @Override
    public void tick(BotPlayer b) {
        if (retreatTicks > 0) {
            retreatTicks--;
        }
        LivingEntity t = pickTarget();
        boolean retreating = retreatHp > 0 && bot.getHealth() <= retreatHp;
        if (retreating && engaged) {
            say("Low on health, backing off");
            retreatTicks = 200;
            disengage();
        }
        if (t != null && !retreating && retreatTicks == 0 && t.distanceTo(bot) <= ENGAGE) {
            if (!engaged || net.body.enemy != t) {
                engaged = true;
                engagements++;
                net.setEnemy(t);
                net.drawReaction();
                net.newRound(bot.getX(), bot.getZ(), Math.floor(bot.getY()));
                net.fighter.setFairHealth(true, NetBrain.kindOf(t), net.fighter.hpEst.naturalRegen);
                FnnMod.LOG.info(fnn.Names.TAG + "{} ({}) engages {}, reaction {} ms, ping {} ms", name(), stance.word(),
                    t.getName().getString(), net.reactionMs, net.pingMs);
            }
            net.tick(bot);
            return;
        }
        if (engaged) {
            disengage();
        }
        // out of a fight: to an ordered target out of reach, else back to its spot or after its owner
        boolean chase = t != null && t == target && !retreating;
        if (!staying && !chase && (owner.level() != bot.level() || owner.distanceTo(bot) > TELEPORT)) {
            bot.teleportTo(owner.level(), owner.getX(), owner.getY(), owner.getZ(), Set.of(), owner.getYRot(), 0f, true);
            return;
        }
        Vec3 goal = chase ? t.position() : staying ? post : followSpot();
        walkTo(goal, chase ? 1.5 : staying ? 0.8 : FOLLOW_STOP);
    }

    /** Its own spot next to the owner, so several bodyguards spread out instead of standing in one place */
    Vec3 followSpot() {
        double angle = Math.toRadians(owner.getYRot() + 90 + 50 * slot);
        return owner.position().add(-Math.sin(angle) * 2.2, 0, Math.cos(angle) * 2.2);
    }

    void walkTo(Vec3 goal, double stop) {
        double dx = goal.x - bot.getX(), dz = goal.z - bot.getZ();
        double d = Math.sqrt(dx * dx + dz * dz);
        float yaw = (float) (Mth.atan2(dz, dx) * Mth.RAD_TO_DEG) - 90f;
        if (d > 0.3) {
            bot.setYRot(yaw);
            bot.setYHeadRot(yaw);
        }
        bot.setXRot(0);
        bot.zza = d > stop ? 1f : 0f;
        bot.xxa = 0;
        bot.setSprinting(d > SPRINT_FROM);
        bot.setJumping(bot.horizontalCollision && bot.onGround() && d > stop);
    }

    @Override
    public void afterPhysics(BotPlayer b) {
        if (engaged) {
            net.afterPhysics(b);
        } else {
            net.body.refresh();
        }
    }

    @Override
    public void onPacket(BotPlayer b, Packet<?> packet) {
        if (engaged) {
            net.onPacket(b, packet);
        }
    }

    /** One line for /fnn list */
    @Override
    public String describe() {
        String fighting = engaged && net.body.enemy != null ? ", fighting " + net.body.enemy.getName().getString() : "";
        return name() + " (" + level.word() + ", " + stance.word() + ", " + (staying ? "holding a spot" : "following")
            + String.format(", health %.1f", bot.getHealth()) + fighting + ")";
    }
}
