package fnn.mixin;

import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.players.SleepStatus;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import fnn.bot.BotPlayer;

/** A bot never sleeps, so it never keeps the night from being skipped: the sleep count skips it like a spectator. */
@Mixin(SleepStatus.class)
public abstract class SleepStatusMixin {
    @Redirect(method = "update", at = @At(value = "INVOKE", target = "Lnet/minecraft/server/level/ServerPlayer;isSpectator()Z"))
    private boolean fnn$botsDoNotCount(ServerPlayer player) {
        return player.isSpectator() || player instanceof BotPlayer;
    }
}
