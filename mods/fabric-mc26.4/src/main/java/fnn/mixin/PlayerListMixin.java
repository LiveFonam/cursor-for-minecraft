package fnn.mixin;

import java.util.List;
import net.minecraft.network.chat.Component;
import net.minecraft.server.players.PlayerList;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import fnn.bot.BotPlayer;

/** Bots that joined as npcs: no "joined the game" or "left the game" line, and they take no player slot. */
@Mixin(PlayerList.class)
public abstract class PlayerListMixin {
    @Inject(method = "broadcastSystemMessage(Lnet/minecraft/network/chat/Component;Z)V", at = @At("HEAD"), cancellable = true)
    private void fnn$muteNpcJoinLeave(Component message, boolean overlay, CallbackInfo ci) {
        if (BotPlayer.muteJoinLeave) {
            ci.cancel();
        }
    }

    /** The player count the server list shows */
    @Inject(method = "getPlayerCount", at = @At("RETURN"), cancellable = true)
    private void fnn$countWithoutNpcs(CallbackInfoReturnable<Integer> cir) {
        if (!BotPlayer.HIDDEN.isEmpty()) {
            cir.setReturnValue(Math.max(0, cir.getReturnValueI() - BotPlayer.HIDDEN.size()));
        }
    }

    /** The "server is full" check at login */
    @Redirect(method = "canPlayerLogin", at = @At(value = "INVOKE", target = "Ljava/util/List;size()I"))
    private int fnn$slotsWithoutNpcs(List<?> players) {
        return Math.max(0, players.size() - BotPlayer.HIDDEN.size());
    }
}
