package fnn.bot;

import java.util.Set;
import net.minecraft.network.Connection;
import net.minecraft.network.DisconnectionDetails;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.contents.TranslatableContents;
import net.minecraft.network.protocol.Packet;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.CommonListenerCookie;
import net.minecraft.server.network.ServerGamePacketListenerImpl;
import net.minecraft.world.entity.PositionMoveRotation;
import net.minecraft.world.entity.Relative;

/**
 * The bot's side of the play connection. Built right after PlayerList.placeNewPlayer, which makes it the bot's
 * connection (the constructor sets player.connection). Nothing is sent anywhere, the FakeConnection drops it all.
 */
public class FakeGameListener extends ServerGamePacketListenerImpl {
    private final BotPlayer bot;

    public FakeGameListener(MinecraftServer server, Connection connection, BotPlayer bot, CommonListenerCookie cookie) {
        super(server, connection, bot, cookie);
        this.bot = bot;
    }

    @Override
    public void disconnect(Component reason) {
        String key = reason.getContents() instanceof TranslatableContents t ? t.getKey() : "";
        if (key.equals("multiplayer.disconnect.idling")) {
            return;  // a bot never idles out
        }
        if (key.equals("multiplayer.disconnect.duplicate_login")) {
            onDisconnect(new DisconnectionDetails(reason));  // at once, so the real player with this name can join
            return;
        }
        bot.remove(reason);  // /kick and the rest: leave on the next tick
    }

    /** Every packet a client would receive goes to the bot's brain (the FakeConnection still drops it afterwards). */
    @Override
    public void send(Packet<?> packet) {
        bot.onPacket(packet);
        super.send(packet);
    }

    @Override
    public void teleport(PositionMoveRotation pos, Set<Relative> relatives) {
        super.teleport(pos, relatives);
        // A real client would confirm the teleport, the bot takes it at once
        if (player.level().getPlayerByUUID(player.getUUID()) != null) {
            resetPosition();
            player.level().getChunkSource().move(player);
        }
    }
}
