package fnn.mixin;

import io.netty.channel.ChannelFutureListener;
import net.minecraft.network.protocol.Packet;
import net.minecraft.server.network.ServerCommonPacketListenerImpl;
import net.minecraft.server.network.ServerGamePacketListenerImpl;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import fnn.fight.Shadow;

// The shadow observer's tap: every packet sent to a player in the play phase, before it leaves. Does nothing unless
// a shadow is running (/arenabot shadow), and never changes or stops a packet.
@Mixin(ServerCommonPacketListenerImpl.class)
public abstract class PacketTapMixin {
    @Inject(method = "send(Lnet/minecraft/network/protocol/Packet;Lio/netty/channel/ChannelFutureListener;)V", at = @At("HEAD"))
    private void fnn$tap(Packet<?> packet, ChannelFutureListener listener, CallbackInfo ci) {
        if ((Object) this instanceof ServerGamePacketListenerImpl game && game.player != null) {
            Shadow.onPacket(game.player, packet);
        }
    }
}
