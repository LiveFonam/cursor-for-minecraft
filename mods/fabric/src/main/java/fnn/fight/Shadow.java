package fnn.fight;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.game.ClientboundBundlePacket;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.LivingEntity;
import fnn.FnnMod;

/**
 * The shadow observer: for a real player (the bridge's mineflayer agent) the mod keeps the same ClientView the bot
 * uses, fed from that player's own outgoing packets (PacketTapMixin), and writes every server tick what that view says
 * next to the server's exact state of the enemy. Compared offline with what the mineflayer client itself recorded
 * (parity/hook.js), it shows how close the bot's view is to a real client's.
 */
public final class Shadow {
    static final Map<UUID, Shadow> ACTIVE = new HashMap<>();
    final ServerPlayer player;
    final String enemyName;
    final ClientView view;
    final BufferedWriter out;
    public int lines;

    Shadow(ServerPlayer player, String enemyName, Path file) throws IOException {
        this.player = player;
        this.enemyName = enemyName;
        this.view = new ClientView(player.getId());
        this.out = Files.newBufferedWriter(file, StandardCharsets.UTF_8);
    }

    public static String start(MinecraftServer server, String playerName, String enemyName, Path file) {
        ServerPlayer p = server.getPlayerList().getPlayerByName(playerName);
        if (p == null) {
            return playerName + " is not online";
        }
        stop(p.getUUID());
        try {
            Shadow s = new Shadow(p, enemyName, file);
            LivingEntity e = server.getPlayerList().getPlayerByName(enemyName);
            s.view.reset(e);
            s.view.initOwn(p);
            ACTIVE.put(p.getUUID(), s);
            FnnMod.LOG.info(fnn.Names.TAG + "shadow on {} (enemy {}) to {}", playerName, enemyName, file);
            return null;
        } catch (IOException e) {
            return e.getMessage();
        }
    }

    public static void stop(UUID id) {
        Shadow s = ACTIVE.remove(id);
        if (s != null) {
            try {
                s.out.close();
            } catch (IOException ignored) {
            }
        }
    }

    public static int stopAll() {
        int n = ACTIVE.size();
        for (UUID id : java.util.List.copyOf(ACTIVE.keySet())) {
            stop(id);
        }
        return n;
    }

    /** From PacketTapMixin, every packet sent to any player */
    public static void onPacket(ServerPlayer to, Packet<?> packet) {
        if (ACTIVE.isEmpty()) {
            return;
        }
        Shadow s = ACTIVE.get(to.getUUID());
        if (s == null) {
            return;
        }
        if (packet instanceof ClientboundBundlePacket b) {
            for (Packet<?> p : b.subPackets()) {
                s.view.onPacket(p, to.level());
            }
        } else {
            s.view.onPacket(packet, to.level());
        }
    }

    /** End of every server tick: one line per shadowed player */
    public static void tickAll(MinecraftServer server) {
        for (Shadow s : java.util.List.copyOf(ACTIVE.values())) {
            s.tick(server);
        }
    }

    void tick(MinecraftServer server) {
        ServerPlayer e = server.getPlayerList().getPlayerByName(enemyName);
        if (e != null && e.getId() != view.enemyId) {
            view.reset(e);  // the enemy respawned as a new entity, a client gets its spawn packets
        }
        StringBuilder b = new StringBuilder(256);
        b.append('[').append(System.currentTimeMillis()).append(',').append(server.getTickCount()).append(',')
            .append(d(player.getX())).append(',').append(d(player.getY())).append(',').append(d(player.getZ())).append(',');
        if (view.present) {
            b.append('[').append(d(view.x)).append(',').append(d(view.y)).append(',').append(d(view.z)).append(',')
                .append(d(view.yawMf)).append(',').append(view.flags0).append(',').append(view.flags8).append(',')
                .append(view.health == null ? "null" : d(view.health)).append(',').append(q(ServerBody.name(view.main)))
                .append(',').append(ServerBody.loaded(view.main) ? 1 : 0).append(',').append(q(ServerBody.name(view.off))).append(']');
        } else {
            b.append("null");
        }
        b.append(',');
        if (e != null) {
            int f8 = e.isUsingItem() ? 1 | (e.getUsedItemHand() == InteractionHand.OFF_HAND ? 2 : 0) : 0;
            b.append('[').append(d(e.getX())).append(',').append(d(e.getY())).append(',').append(d(e.getZ())).append(',')
                .append(d(Math.PI - Math.toRadians(e.getYRot()))).append(',').append(e.isSprinting() ? 8 : 0).append(',')
                .append(f8).append(',').append(d(e.getHealth())).append(',').append(q(ServerBody.name(e.getMainHandItem())))
                .append(',').append(ServerBody.loaded(e.getMainHandItem()) ? 1 : 0).append(',').append(q(ServerBody.name(e.getOffhandItem()))).append(']');
        } else {
            b.append("null");
        }
        b.append(',').append(view.ownFlags8).append(']');
        try {
            out.write(b.toString());
            out.newLine();
            out.flush();
            lines++;
        } catch (IOException ex) {
            FnnMod.LOG.error(fnn.Names.TAG + "shadow write failed", ex);
            stop(player.getUUID());
        }
    }

    static String d(double v) {
        return Double.toString(v);
    }

    static String q(String s) {
        return s == null ? "null" : "\"" + s + "\"";
    }
}
