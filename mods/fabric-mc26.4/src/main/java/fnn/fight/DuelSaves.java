package fnn.fight;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.UUID;
import java.util.stream.Stream;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.NbtAccounter;
import net.minecraft.nbt.NbtIo;
import net.minecraft.nbt.NbtUtils;
import net.minecraft.nbt.Tag;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.storage.LevelResource;
import fnn.Names;
import fnn.FnnMod;

/**
 * The crash safe copy of a duel: the player's own things and every block the arena replaced, written to
 * <world>/data/<mod id>/duel-saves/<player uuid>.dat when the duel starts and deleted when it ends normally. If the game
 * or server stops without ending the duel (a crash, a killed process), the next start puts the arena's blocks back and
 * the player's next join gives back their things.
 */
public final class DuelSaves {
    private DuelSaves() {
    }

    static Path folder(MinecraftServer server) {
        return server.getWorldPath(LevelResource.ROOT).resolve("data").resolve(Names.MOD_ID).resolve("duel-saves").normalize();
    }

    static Path file(MinecraftServer server, UUID player) {
        return folder(server).resolve(player + ".dat");
    }

    /** Writes the copy, first to a temporary file and then moved into place, so a crash mid write never leaves half a file */
    static void write(MinecraftServer server, UUID player, Kit.Saved saved, String dimension, List<Object[]> blocks) {
        try {
            CompoundTag t = new CompoundTag();
            t.putInt("version", 1);
            t.put("player", saved.toTag(server.registryAccess()));
            t.putString("arena_dimension", dimension);
            ListTag list = new ListTag();
            for (Object[] b : blocks) {
                BlockPos p = (BlockPos) b[0];
                CompoundTag e = new CompoundTag();
                e.putInt("x", p.getX());
                e.putInt("y", p.getY());
                e.putInt("z", p.getZ());
                e.put("state", NbtUtils.writeBlockState((BlockState) b[1]));
                list.add(e);
            }
            t.put("arena_blocks", list);
            Path f = file(server, player);
            Files.createDirectories(f.getParent());
            Path tmp = f.resolveSibling(f.getFileName() + ".tmp");
            NbtIo.writeCompressed(t, tmp);
            Files.move(tmp, f, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException | RuntimeException e) {
            FnnMod.LOG.error(Names.TAG + "could not write the crash safe copy of a duel", e);
        }
    }

    static void delete(MinecraftServer server, UUID player) {
        try {
            Files.deleteIfExists(file(server, player));
        } catch (IOException e) {
            FnnMod.LOG.warn(Names.TAG + "could not delete a finished duel's copy {}", file(server, player), e);
        }
    }

    /** At server start: puts back the blocks of every arena a crash left standing (the player part waits for the join) */
    static void restoreArenas(MinecraftServer server) {
        Path dir = folder(server);
        if (!Files.isDirectory(dir)) {
            return;
        }
        try (Stream<Path> files = Files.list(dir)) {
            for (Path f : files.filter(p -> p.toString().endsWith(".dat")).toList()) {
                try {
                    CompoundTag t = NbtIo.readCompressed(f, NbtAccounter.unlimitedHeap());
                    ListTag list = t.getListOrEmpty("arena_blocks");
                    if (list.isEmpty()) {
                        continue;
                    }
                    ServerLevel level = server.getLevel(ResourceKey.create(Registries.DIMENSION, Identifier.parse(t.getStringOr("arena_dimension", "minecraft:overworld"))));
                    if (level == null) {
                        continue;
                    }
                    var blocks = server.registryAccess().lookupOrThrow(Registries.BLOCK);
                    for (int i = list.size() - 1; i >= 0; i--) {
                        CompoundTag e = (CompoundTag) list.get(i);
                        BlockPos p = new BlockPos(e.getIntOr("x", 0), e.getIntOr("y", 0), e.getIntOr("z", 0));
                        level.setBlock(p, NbtUtils.readBlockState(blocks, e.getCompoundOrEmpty("state")), 2);
                    }
                    t.put("arena_blocks", new ListTag());
                    Path tmp = f.resolveSibling(f.getFileName() + ".tmp");
                    NbtIo.writeCompressed(t, tmp);
                    Files.move(tmp, f, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                    FnnMod.LOG.info(Names.TAG + "put back {} blocks of an arena a crash left standing ({})", list.size(), f.getFileName());
                } catch (IOException | RuntimeException e) {
                    FnnMod.LOG.error(Names.TAG + "could not put back the arena in {}", f, e);
                }
            }
        } catch (IOException e) {
            FnnMod.LOG.error(Names.TAG + "could not read {}", dir, e);
        }
    }

    /** At a join: a duel that never ended gives the player's things back */
    static void restoreOnJoin(ServerPlayer player) {
        MinecraftServer server = player.level().getServer();
        Path f = file(server, player.getUUID());
        if (!Files.exists(f) || Matches.duelOf(player) != null) {
            return;
        }
        try {
            CompoundTag t = NbtIo.readCompressed(f, NbtAccounter.unlimitedHeap());
            Kit.Saved saved = Kit.Saved.fromTag(t.getCompoundOrEmpty("player"), server.registryAccess(), player.getInventory().getContainerSize());
            saved.restore(player);
            Files.deleteIfExists(f);
            player.sendSystemMessage(Component.literal("Your last duel was cut off (the game stopped during it). Your things, health and position are back."));
            FnnMod.LOG.info(Names.TAG + "gave {} their things back from a duel a crash cut off", player.getGameProfile().name());
        } catch (IOException | RuntimeException e) {
            FnnMod.LOG.error(Names.TAG + "could not give {} their things back from {}", player.getGameProfile().name(), f, e);
            player.sendSystemMessage(Component.literal("Your things from a duel that was cut off could not be read back. They are kept in " + f
                + ", ask the server owner"));
        }
    }

    static boolean has(MinecraftServer server, UUID player) {
        return Files.exists(file(server, player));
    }
}
