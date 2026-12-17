package fnn.fight;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.List;
import java.util.Set;
import java.util.UUID;
import net.fabricmc.fabric.api.entity.event.v1.ServerLivingEntityEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerEntityEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.fabricmc.fabric.api.networking.v1.ServerPlayConnectionEvents;
import net.minecraft.network.chat.Component;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.level.gamerules.GameRules;
import fnn.FnnMod;
import fnn.bot.BotPlayer;

/** Every running duel and bodyguard, their server tick, and the death, damage, leave and shutdown hooks. */
public final class Matches {
    static final Map<UUID, Duel> DUELS = new HashMap<>();             // by the player's UUID
    static final Map<UUID, List<Bodyguard>> GUARDS = new HashMap<>();  // by the owner's UUID, in summon order
    static final java.util.List<ItemEntity> DROPPED_KIT = new ArrayList<>();

    private Matches() {
    }

    public static void init() {
        ServerTickEvents.END_SERVER_TICK.register(server -> {
            for (Duel d : new ArrayList<>(DUELS.values())) {
                try {
                    d.tick();
                } catch (RuntimeException e) {
                    // never take the server down: end this duel and give the player's things back
                    FnnMod.LOG.error(fnn.Names.TAG + "a duel failed, ending it", e);
                    try {
                        d.finish("Something went wrong in the duel, it was ended");
                    } catch (RuntimeException e2) {
                        FnnMod.LOG.error(fnn.Names.TAG + "ending the failed duel failed too, the crash safe copy is kept", e2);
                        d.state = Duel.State.DONE;
                    }
                }
            }
            DUELS.values().removeIf(Duel::done);
            try {
                Shadow.tickAll(server);
            } catch (RuntimeException e) {
                FnnMod.LOG.error(fnn.Names.TAG + "the shadow observer failed", e);
                Shadow.stopAll();
            }
            for (List<Bodyguard> list : GUARDS.values()) {
                list.removeIf(g -> g.bot.isRemoved());
            }
            GUARDS.values().removeIf(List::isEmpty);
            for (ItemEntity item : DROPPED_KIT) {
                if (!item.isRemoved()) {
                    item.discard();
                }
            }
            DROPPED_KIT.clear();
        });
        // a kit item thrown or dropped during a duel disappears, the duel never hands out free diamond gear
        ServerEntityEvents.ENTITY_LOAD.register((entity, level) -> {
            if (entity instanceof ItemEntity item && Kit.isKit(item.getItem())) {
                DROPPED_KIT.add(item);
            }
        });
        ServerLifecycleEvents.SERVER_STARTED.register(DuelSaves::restoreArenas);
        ServerPlayConnectionEvents.JOIN.register((handler, sender, server) -> DuelSaves.restoreOnJoin(handler.getPlayer()));
        ServerLivingEntityEvents.ALLOW_DEATH.register((entity, source, amount) -> {
            for (Duel d : DUELS.values()) {
                if (!d.done() && (entity == d.player || entity == d.bot)) {
                    return d.onFatal(entity);
                }
            }
            Bodyguard g = entity instanceof BotPlayer b ? bodyguardOf(b) : null;
            if (g != null) {
                // beaten: back at its owner's side (or its spot) at full health instead of dying
                g.bot.setHealth(g.bot.getMaxHealth());
                g.target = null;
                g.disengage();
                if (g.staying && g.post != null) {
                    g.bot.teleportTo(g.bot.level(), g.post.x, g.post.y, g.post.z, Set.of(), g.bot.getYRot(), 0f, true);
                } else {
                    g.bot.teleportTo(g.owner.level(), g.owner.getX(), g.owner.getY(), g.owner.getZ(), Set.of(), g.owner.getYRot(), 0f, true);
                }
                g.say("I was beaten, back " + (g.staying ? "at my spot" : "at your side"));
                return false;
            }
            return true;
        });
        // no friendly fire: an owner and its bodyguards never hurt each other, bodyguards of one owner never hurt each
        // other, and bodyguards of different owners only with bodyguards_fight_bodyguards. Covers sweeps and arrows.
        ServerLivingEntityEvents.ALLOW_DAMAGE.register((victim, source, amount) -> {
            net.minecraft.world.entity.Entity attacker = source.getEntity();
            if (attacker == null || attacker == victim) {
                return true;
            }
            Bodyguard a = attacker instanceof BotPlayer ab ? bodyguardOf(ab) : null;
            Bodyguard v = victim instanceof BotPlayer vb ? bodyguardOf(vb) : null;
            if (a != null && victim == a.owner) {
                return false;
            }
            if (v != null && attacker == v.owner) {
                return false;
            }
            if (a != null && v != null) {
                return a.owner != v.owner && fnn.Config.bodyguardsFightBodyguards;
            }
            return true;
        });
        ServerPlayConnectionEvents.DISCONNECT.register((handler, server) -> {
            ServerPlayer p = handler.getPlayer();
            Duel d = DUELS.get(p.getUUID());
            if (d != null) {
                d.finish("you left the duel");  // gives their things back before the player is saved
            }
            for (Duel other : DUELS.values()) {
                if (other.bot == p) {
                    other.finish("the bot left");
                }
            }
            List<Bodyguard> mine = GUARDS.remove(p.getUUID());
            if (mine != null) {
                for (Bodyguard g : mine) {
                    g.bot.remove(Component.literal("owner left"));
                }
            }
        });
        ServerLifecycleEvents.SERVER_STOPPING.register(server -> {
            for (Duel d : DUELS.values()) {
                d.finish("the server is stopping");
            }
            DUELS.clear();
            for (List<Bodyguard> list : GUARDS.values()) {
                for (Bodyguard g : list) {
                    g.bot.remove(Component.literal("server stopping"));
                }
            }
            GUARDS.clear();
        });
    }

    public static String freeName(MinecraftServer server, String base) {
        String name = base.length() > 16 ? base.substring(0, 16) : base;
        for (int i = 2; server.getPlayerList().getPlayerByName(name) != null; i++) {
            String suffix = "_" + i;
            name = (base.length() + suffix.length() > 16 ? base.substring(0, 16 - suffix.length()) : base) + suffix;
        }
        return name;
    }

    public static int botCount(MinecraftServer server) {
        int n = 0;
        for (ServerPlayer p : server.getPlayerList().getPlayers()) {
            n += p instanceof BotPlayer ? 1 : 0;
        }
        return n;
    }

    public static String duel(ServerPlayer player, fnn.FnnMod.Picked k) {
        if (DUELS.containsKey(player.getUUID())) {
            return "You are already in a duel, " + fnn.Names.CMD + " duel stop ends it";
        }
        if (!bodyguardsOf(player).isEmpty()) {
            return "Your bodyguards would join in, send them away first with " + fnn.Names.CMD + " dismiss";
        }
        if (botCount(player.level().getServer()) >= fnn.Config.maxBots) {
            return "This world already has " + fnn.Config.maxBots + " bots, the most it allows (max_bots), try again later";
        }
        Object r = Duel.start(player, k);
        if (r instanceof String why) {
            return why;
        }
        Duel d = (Duel) r;
        DUELS.put(player.getUUID(), d);
        d.startRound();
        return null;
    }

    public static boolean stopDuel(ServerPlayer player) {
        Duel d = DUELS.get(player.getUUID());
        if (d == null) {
            return false;
        }
        d.finish("Duel stopped");
        return true;
    }

    /** Whether this player is in a duel that has not ended */
    public static boolean inDuel(ServerPlayer player) {
        Duel d = DUELS.get(player.getUUID());
        return d != null && !d.done();
    }

    public static Duel duelOf(ServerPlayer player) {
        return DUELS.get(player.getUUID());
    }

    /** Summons one bodyguard for this player, or returns why not */
    public static String summon(ServerPlayer owner, Models.Level level, Models.Model model, Bodyguard.Stance stance, int pingMs) {
        if (DUELS.containsKey(owner.getUUID())) {
            return "Finish your duel first, or end it with " + fnn.Names.CMD + " duel stop";
        }
        List<Bodyguard> mine = GUARDS.computeIfAbsent(owner.getUUID(), k -> new ArrayList<>());
        if (mine.size() >= fnn.Config.maxBodyguards) {
            return "You already have " + mine.size() + " bodyguards, the most this world allows (max_bodyguards_per_player). "
                + fnn.Names.CMD + " dismiss <name> sends one away";
        }
        MinecraftServer server = owner.level().getServer();
        if (botCount(server) >= fnn.Config.maxBots) {
            return "This world already has " + fnn.Config.maxBots + " bots, the most it allows (max_bots), try again later";
        }
        String name = freeName(server, level.botName());
        int slot = 0;
        while (true) {
            int s = slot;
            if (mine.stream().noneMatch(g -> g.slot == s)) {
                break;
            }
            slot++;
        }
        double angle = Math.toRadians(owner.getYRot() + 90 + 50 * slot);
        var pos = owner.position().add(-Math.sin(angle) * 1.8, 0, Math.cos(angle) * 1.8);
        BotPlayer bot = BotPlayer.spawn(server, owner.level(), name, pos, owner.getYRot());
        Kit.give(bot);
        Kit.heal(bot);
        boolean regen = owner.level().getGameRules().get(GameRules.NATURAL_HEALTH_REGENERATION);
        Bodyguard g = new Bodyguard(owner, bot, level, model, regen, stance, pingMs);
        g.slot = slot;
        bot.setBrain(g);
        mine.add(g);
        FnnMod.LOG.info(fnn.Names.TAG + "{} summons {} ({}, {}), stance {}, ping {} ms", owner.getGameProfile().name(), name, level.word(),
            model.name(), stance.word(), pingMs);
        return null;
    }

    public static List<Bodyguard> bodyguardsOf(ServerPlayer owner) {
        List<Bodyguard> mine = GUARDS.get(owner.getUUID());
        return mine == null ? List.of() : mine;
    }

    /** The bodyguards a selector picks: all, a bot name, or a level word (easy, medium, hard) for all of that level */
    public static List<Bodyguard> pick(ServerPlayer owner, String which) {
        List<Bodyguard> mine = bodyguardsOf(owner);
        if (which == null || which.equalsIgnoreCase("all")) {
            return new ArrayList<>(mine);
        }
        List<Bodyguard> out = new ArrayList<>();
        for (Bodyguard g : mine) {
            if (g.name().equalsIgnoreCase(which) || g.level.word().equalsIgnoreCase(which)) {
                out.add(g);
            }
        }
        return out;
    }

    public static void dismiss(Bodyguard g) {
        List<Bodyguard> mine = GUARDS.get(g.owner.getUUID());
        if (mine != null) {
            mine.remove(g);
        }
        g.bot.remove(Component.literal("dismissed"));
    }

    public static Bodyguard bodyguardOf(BotPlayer bot) {
        for (List<Bodyguard> list : GUARDS.values()) {
            for (Bodyguard g : list) {
                if (g.bot == bot) {
                    return g;
                }
            }
        }
        return null;
    }
}
