package fnn.bot;

import net.minecraft.network.protocol.Packet;

/**
 * What drives a bot. tick() runs once per server tick before the bot's own physics (keys, look, clicks, like a client's
 * input step), afterPhysics() right after them (where mineflayer fires physicsTick), and onPacket() for every packet
 * the server sends the bot, the same stream a real client would receive.
 */
public interface Brain {
    void tick(BotPlayer bot);

    default void afterPhysics(BotPlayer bot) {
    }

    default void onPacket(BotPlayer bot, Packet<?> packet) {
    }

    default String describe() {
        return getClass().getSimpleName();
    }
}
