package fnn.mixin;

import net.minecraft.advancements.AdvancementHolder;
import net.minecraft.server.PlayerAdvancements;
import net.minecraft.server.level.ServerPlayer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * No advancements (and so no recipe unlocks or chat announcements) for the bots, or for a player during a duel: the
 * duel kit would otherwise hand out "Cover Me with Diamonds" and the rest in a survival world.
 */
@Mixin(PlayerAdvancements.class)
public class AdvancementsMixin {
    @Shadow
    private ServerPlayer player;

    @Inject(method = "award", at = @At("HEAD"), cancellable = true)
    private void fnn$noDuelAdvancements(AdvancementHolder advancement, String criterion, CallbackInfoReturnable<Boolean> cir) {
        if (player instanceof fnn.bot.BotPlayer || fnn.fight.Matches.inDuel(player)) {
            cir.setReturnValue(false);
        }
    }
}
