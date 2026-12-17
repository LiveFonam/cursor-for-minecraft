package fnn.mixin;

import io.netty.channel.Channel;
import net.minecraft.network.Connection;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

// Lets the fake connection hold an embedded channel, so Connection.isConnected() is true for the bot
// (ender pearls and a few other checks refuse players whose connection looks closed). Same idea as Carpet.
@Mixin(Connection.class)
public interface ConnectionAccessor {
    @Accessor("channel")
    void fnn$setChannel(Channel channel);
}
