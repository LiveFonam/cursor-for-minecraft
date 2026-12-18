package fnn.mixin;

import java.util.ArrayList;
import java.util.Collection;
import java.util.EnumSet;
import java.util.List;
import net.minecraft.network.protocol.game.ClientboundPlayerInfoUpdatePacket;
import net.minecraft.server.level.ServerPlayer;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import fnn.bot.BotPlayer;

/**
 * Bots that joined as npcs stay out of the tab list. Every player info packet that carries one marks it unlisted, the
 * one sent when it joins and the full list a player gets when they join later. The client still gets its profile (so
 * the body and the skin render), only the tab list entry is gone.
 */
@Mixin(ClientboundPlayerInfoUpdatePacket.class)
public abstract class PlayerInfoMixin {
    @Shadow @Final @Mutable private List<ClientboundPlayerInfoUpdatePacket.Entry> entries;

    @Inject(method = "<init>(Ljava/util/EnumSet;Ljava/util/Collection;)V", at = @At("RETURN"))
    private void fnn$unlistMany(EnumSet<ClientboundPlayerInfoUpdatePacket.Action> actions, Collection<ServerPlayer> players, CallbackInfo ci) {
        fnn$unlist();
    }

    @Inject(method = "<init>(Lnet/minecraft/network/protocol/game/ClientboundPlayerInfoUpdatePacket$Action;Lnet/minecraft/server/level/ServerPlayer;)V", at = @At("RETURN"))
    private void fnn$unlistOne(ClientboundPlayerInfoUpdatePacket.Action action, ServerPlayer player, CallbackInfo ci) {
        fnn$unlist();
    }

    private void fnn$unlist() {
        if (BotPlayer.HIDDEN.isEmpty()) {
            return;
        }
        List<ClientboundPlayerInfoUpdatePacket.Entry> out = new ArrayList<>(entries.size());
        boolean changed = false;
        for (ClientboundPlayerInfoUpdatePacket.Entry e : entries) {
            if (e.listed() && BotPlayer.HIDDEN.contains(e.profileId())) {
                out.add(new ClientboundPlayerInfoUpdatePacket.Entry(e.profileId(), e.profile(), false, e.latency(), e.gameMode(), e.displayName(),
                    e.showHat(), e.listOrder(), e.chatSession()));
                changed = true;
            } else {
                out.add(e);
            }
        }
        if (changed) {
            entries = out;
        }
    }
}
