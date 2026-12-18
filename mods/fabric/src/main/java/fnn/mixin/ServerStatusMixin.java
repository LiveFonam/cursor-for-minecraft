package fnn.mixin;

import net.minecraft.server.MinecraftServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyArg;
import fnn.bot.BotPlayer;

/** The player count in the server list leaves out bots that joined as npcs (they are not listed in the sample either). */
@Mixin(MinecraftServer.class)
public abstract class ServerStatusMixin {
    @ModifyArg(method = "buildPlayerStatus", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/network/protocol/status/ServerStatus$Players;<init>(IILjava/util/List;)V"), index = 1)
    private int fnn$onlineWithoutNpcs(int online) {
        return Math.max(0, online - BotPlayer.HIDDEN.size());
    }
}
