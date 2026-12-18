package fnn.bot;

import com.mojang.authlib.GameProfile;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import net.minecraft.core.UUIDUtil;
import net.minecraft.network.DisconnectionDetails;
import net.minecraft.network.chat.Component;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.game.ClientboundBundlePacket;
import net.minecraft.network.protocol.game.ClientboundEntityPositionSyncPacket;
import net.minecraft.network.protocol.game.ClientboundRotateHeadPacket;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.TickTask;
import net.minecraft.server.level.ClientInformation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.network.ClientDebugInfo;
import net.minecraft.server.network.CommonListenerCookie;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.level.GameType;
import net.minecraft.world.phys.Vec3;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * A player that lives only on the server. It joins through a FakeConnection, so every other player sees an ordinary
 * player, and it runs its own movement physics every server tick (a real player's movement comes from its client).
 * Its Brain sets the keys, the look and the clicks before the physics of each tick, like a client's input step.
 */
public class BotPlayer extends ServerPlayer {
    static final Logger LOG = LoggerFactory.getLogger(fnn.Names.MOD_ID);

    private Brain brain;
    // Knockback as a client receives it: the server's velocity packet lands at the start of the bot's next tick
    private Vec3 pendingVelocity;
    private boolean removing;

    /** The UUIDs of the bots in the world that joined as npcs: no tab list entry, no join or leave line, no player slot */
    public static final Set<UUID> HIDDEN = ConcurrentHashMap.newKeySet();
    /** True while an npc bot joins or leaves, so PlayerListMixin drops the "joined the game" and "left the game" lines */
    public static boolean muteJoinLeave;

    private boolean hidden;

    private BotPlayer(MinecraftServer server, ServerLevel level, GameProfile profile, ClientInformation info) {
        super(server, level, profile, info);
    }

    /** Spawns a bot at pos, looking along yaw. Offline mode UUID from the name, so nothing is looked up online. */
    public static BotPlayer spawn(MinecraftServer server, ServerLevel level, String name, Vec3 pos, float yaw) {
        return spawn(server, level, new GameProfile(UUIDUtil.createOfflinePlayerUUID(name), name), pos, yaw, ClientInformation.createDefault(), false);
    }

    /** The client options a joined bot reports: every skin layer shown, and listed in the server list unless it is an npc */
    public static ClientInformation joinedInfo(boolean hidden) {
        ClientInformation d = ClientInformation.createDefault();
        return new ClientInformation(d.language(), d.viewDistance(), d.chatVisibility(), d.chatColors(), 0x7F, d.mainHand(),
            false, !hidden, d.particleStatus());
    }

    /** Spawns a bot with this profile (its skin travels in the profile's properties). hidden: as an npc. */
    public static BotPlayer spawn(MinecraftServer server, ServerLevel level, GameProfile profile, Vec3 pos, float yaw, ClientInformation info, boolean hidden) {
        String name = profile.name();
        BotPlayer bot = new BotPlayer(server, level, profile, info);
        bot.hidden = hidden;
        bot.snapTo(pos.x, pos.y, pos.z, yaw, 0f);
        FakeConnection connection = new FakeConnection();
        // 26.4: the cookie also carries the client's debug info (brand and mod list), empty for a bot
        CommonListenerCookie cookie = new CommonListenerCookie(profile, 0, bot.clientInformation(), false, new ClientDebugInfo());
        if (hidden) {
            HIDDEN.add(profile.id());
            muteJoinLeave = true;
        }
        try {
            server.getPlayerList().placeNewPlayer(connection, bot, cookie);
        } catch (RuntimeException e) {
            HIDDEN.remove(profile.id());
            throw e;
        } finally {
            muteJoinLeave = false;
        }
        // Replaces the vanilla listener placeNewPlayer made (its constructor sets bot.connection), no mixin needed,
        // so this mod and Carpet can sit on the same server
        new FakeGameListener(server, connection, bot, cookie);
        bot.teleportTo(level, pos.x, pos.y, pos.z, Set.of(), yaw, 0f, true);
        bot.setHealth(20f);
        bot.unsetRemoved();
        bot.getAttribute(Attributes.STEP_HEIGHT).setBaseValue(0.6);
        bot.gameMode.changeGameModeForPlayer(GameType.SURVIVAL);
        server.getPlayerList().broadcastAll(new ClientboundRotateHeadPacket(bot, (byte) (bot.yHeadRot * 256 / 360)), level.dimension());
        server.getPlayerList().broadcastAll(ClientboundEntityPositionSyncPacket.of(bot), level.dimension());
        LOG.info(fnn.Names.TAG + "spawned bot {} at {} {} {}", name, String.format("%.2f", pos.x), String.format("%.2f", pos.y), String.format("%.2f", pos.z));
        return bot;
    }

    public void setBrain(Brain brain) {
        this.brain = brain;
    }

    public Brain brain() {
        return brain;
    }

    @Override
    public void tick() {
        MinecraftServer server = this.level().getServer();
        if (server.getTickCount() % 10 == 0) {
            // what the vanilla connection tick does for a real player, so chunk tracking follows the bot
            this.connection.resetPosition();
            this.level().getChunkSource().move(this);
        }
        // the client load timeout the vanilla connection tick runs for a real player (a player is invulnerable until
        // its client has loaded)
        this.connection.tickClientLoadTimeout();
        if (pendingVelocity != null) {
            setDeltaMovement(pendingVelocity);
            // debug level, info with the test aid -Dourmod.debugAttacks=true (the knockback checks read it)
            String landed = fnn.Names.TAG + getGameProfile().name() + " knockback lands: sideways "
                + String.format("%.4f", Math.hypot(pendingVelocity.x, pendingVelocity.z)) + " up " + String.format("%.4f", pendingVelocity.y) + " blocks a tick";
            if (fnn.fight.ServerBody.DEBUG_ATTACKS) {
                LOG.info(landed);
            } else {
                LOG.debug(landed);
            }
            pendingVelocity = null;
        }
        if (brain != null && isAlive() && !removing) {
            try {
                brain.tick(this);
            } catch (RuntimeException e) {
                LOG.error(fnn.Names.TAG + "brain of {} failed, bot stops", getGameProfile().name(), e);
                brain = null;
            }
        }
        super.tick();   // ServerPlayer.tick: game mode, containers, stats
        this.doTick();  // Player.tick and so LivingEntity.aiStep and travel: the movement a client would simulate
        if (brain != null && isAlive() && !removing) {
            try {
                brain.afterPhysics(this);
            } catch (RuntimeException e) {
                LOG.error(fnn.Names.TAG + "brain of {} failed after physics, bot stops", getGameProfile().name(), e);
                brain = null;
            }
        }
    }

    /** Every packet the server sends this bot, unwrapped from bundles (called from FakeGameListener). */
    void onPacket(Packet<?> packet) {
        if (packet instanceof ClientboundBundlePacket bundle) {
            for (Packet<?> p : bundle.subPackets()) {
                onPacket(p);
            }
            return;
        }
        Brain b = brain;
        if (b != null && !removing) {
            try {
                b.onPacket(this, packet);
            } catch (RuntimeException e) {
                LOG.error(fnn.Names.TAG + "brain of {} failed on a packet", getGameProfile().name(), e);
            }
        }
    }

    /**
     * Knockback is computed as vanilla does, but held back to the next tick. On a real player the server sends the
     * new velocity and the client applies it on its next tick, the timing the networks were trained against. Without
     * this a sprint hit's extra knockback is lost: Player.causeExtraKnockback puts the victim's old velocity back
     * right after sending the packet, expecting a client to apply it.
     * 26.4: knockback carries the damage source, the damage and whether it comes from an effect (the 5 argument form
     * calls this one), the velocity math is the same as on 1.21.11.
     */
    @Override
    public void knockback(double strength, double x, double z, DamageSource source, float damage, boolean comesFromEffect) {
        Vec3 before = getDeltaMovement();
        // the client load timeout the vanilla connection tick runs for a real player (a player is invulnerable until
        // its client has loaded)
        this.connection.tickClientLoadTimeout();
        if (pendingVelocity != null) {
            setDeltaMovement(pendingVelocity);  // a second knockback in the same tick stacks on the first
        }
        if (fnn.fight.ServerBody.DEBUG_ATTACKS) {
            LOG.info(fnn.Names.TAG + "{} knockback {} from {} damage {}", getGameProfile().name(), String.format("%.2f", strength),
                source == null ? "?" : source.type().msgId() + (source.getEntity() == null ? "" : " by " + source.getEntity().getName().getString()),
                String.format("%.2f", damage));
        }
        super.knockback(strength, x, z, source, damage, comesFromEffect);
        pendingVelocity = getDeltaMovement();
        setDeltaMovement(before);
    }

    /** Spar bots die like a player (the death event and message go out, so the bridge sees the round end) and are back
     *  on their feet at once, where a player would press respawn. Other bots leave the server when they die. */
    public boolean reviveOnDeath;
    public int deaths;

    @Override
    public void die(DamageSource cause) {
        String how = getCombatTracker().getDeathMessage().getString();
        super.die(cause);
        deaths++;
        LOG.info(fnn.Names.TAG + "bot {} died: {}", getGameProfile().name(), how);
        if (reviveOnDeath) {
            this.dead = false;
            this.deathTime = 0;
            setHealth(getMaxHealth());
            setPose(net.minecraft.world.entity.Pose.STANDING);
            clearFire();
            // ServerPlayer.die marks the client as not loaded until it respawns, and an unloaded player takes no damage
            // at all. The first A/B runs found a revived bot invulnerable after its first death. Respawn's own reset,
            // then the load confirmation a client sends
            ((fnn.mixin.GameListenerInvoker) this.connection).fnn$restartClientLoadTimer();
            this.connection.handleAcceptPlayerLoad(new net.minecraft.network.protocol.game.ServerboundPlayerLoadedPacket());
            LOG.info(fnn.Names.TAG + "bot {} back on its feet, client loaded {}", getGameProfile().name(), this.connection.hasClientLoaded());
            return;
        }
        remove(Component.literal("died"));
    }

    @Override
    public String getIpAddress() {
        return "127.0.0.1";
    }

    /** Leaves the server on the next tick (never inside the entity loop that is ticking it). */
    public void remove(Component reason) {
        if (removing) {
            return;
        }
        removing = true;
        brain = null;
        MinecraftServer server = this.level().getServer();
        server.schedule(new TickTask(server.getTickCount(), () -> leaveNow(reason)));
    }

    public boolean hidden() {
        return hidden;
    }

    /** Leaves the server at once (an npc without the "left the game" line) */
    void leaveNow(Component reason) {
        muteJoinLeave = hidden;
        try {
            this.connection.onDisconnect(new DisconnectionDetails(reason));
        } finally {
            muteJoinLeave = false;
            HIDDEN.remove(getUUID());
        }
    }
}
