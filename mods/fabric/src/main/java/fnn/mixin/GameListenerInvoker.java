package fnn.mixin;

import net.minecraft.server.network.ServerGamePacketListenerImpl;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Invoker;

// What a respawn does to the client load state (1.21.11: a player is invulnerable while waitingForRespawn is set or
// its load timer runs). A revived bot never respawns, so it calls this, then confirms the load like a client would.
@Mixin(ServerGamePacketListenerImpl.class)
public interface GameListenerInvoker {
    @Invoker("restartClientLoadTimerAfterRespawn")
    void fnn$restartClientLoadTimer();
}
