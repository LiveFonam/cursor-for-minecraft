package fnn.fight;

import java.util.ArrayList;
import java.util.List;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.Registries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.NbtOps;
import net.minecraft.nbt.Tag;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.RegistryOps;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.component.CustomData;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import fnn.Names;

/** The MCTiers axe kit the bots trained with (bridge.js KIT), and a player's own state saved around a duel. */
public final class Kit {
    /** Every kit item carries this marker in its custom data, so kit items dropped during a duel can be removed and
     *  the duel never hands out free diamond gear */
    public static final String MARK = Names.MOD_ID + "_duel_kit";

    private Kit() {
    }

    static ItemStack kit(Item item, int count) {
        ItemStack s = new ItemStack(item, count);
        CustomData.update(DataComponents.CUSTOM_DATA, s, t -> t.putBoolean(MARK, true));
        return s;
    }

    public static boolean isKit(ItemStack s) {
        CustomData d = s.get(DataComponents.CUSTOM_DATA);
        return d != null && d.copyTag().getBooleanOr(MARK, false);
    }

    /** Unenchanted diamond armor, axe in slot 1, sword 2, crossbow 3, bow 4 (hotbar 0 to 3), shield, 6 arrows. */
    public static void give(ServerPlayer p) {
        Inventory inv = p.getInventory();
        inv.clearContent();
        p.setItemSlot(EquipmentSlot.HEAD, kit(Items.DIAMOND_HELMET, 1));
        p.setItemSlot(EquipmentSlot.CHEST, kit(Items.DIAMOND_CHESTPLATE, 1));
        p.setItemSlot(EquipmentSlot.LEGS, kit(Items.DIAMOND_LEGGINGS, 1));
        p.setItemSlot(EquipmentSlot.FEET, kit(Items.DIAMOND_BOOTS, 1));
        inv.setItem(0, kit(Items.DIAMOND_AXE, 1));
        inv.setItem(1, kit(Items.DIAMOND_SWORD, 1));
        inv.setItem(2, kit(Items.CROSSBOW, 1));
        inv.setItem(3, kit(Items.BOW, 1));
        inv.setItem(9, kit(Items.ARROW, 6));
        p.setItemSlot(EquipmentSlot.OFFHAND, kit(Items.SHIELD, 1));
        inv.setSelectedSlot(0);
        p.stopUsingItem();
        p.getCooldowns().removeCooldown(p.getCooldowns().getCooldownGroup(new ItemStack(Items.SHIELD)));
        p.inventoryMenu.broadcastChanges();
    }

    /** Full health, a full food bar, no effects, no fire */
    public static void heal(ServerPlayer p) {
        p.removeAllEffects();
        p.setHealth(p.getMaxHealth());
        p.getFoodData().setFoodLevel(20);
        p.getFoodData().setSaturation(5f);
        p.clearFire();
        p.setAbsorptionAmount(0);
    }

    /** Everything a duel changes on the player, put back at the end. Also written to the world's save folder at the
     *  start of a duel (DuelSaves), so a crash or a killed server gives it back on the player's next join. */
    public static final class Saved {
        final List<ItemStack> items = new ArrayList<>();
        final List<MobEffectInstance> effects = new ArrayList<>();
        int selected, food;
        float health, saturation;
        GameType mode;
        String dimension;
        double x, y, z;
        float yaw, pitch;

        public Saved(ServerPlayer p) {
            Inventory inv = p.getInventory();
            for (int i = 0; i < inv.getContainerSize(); i++) {
                items.add(inv.getItem(i).copy());
            }
            for (MobEffectInstance e : p.getActiveEffects()) {
                effects.add(new MobEffectInstance(e));
            }
            selected = inv.getSelectedSlot();
            health = p.getHealth();
            food = p.getFoodData().getFoodLevel();
            saturation = p.getFoodData().getSaturationLevel();
            mode = p.gameMode.getGameModeForPlayer();
            dimension = p.level().dimension().identifier().toString();
            x = p.getX();
            y = p.getY();
            z = p.getZ();
            yaw = p.getYRot();
            pitch = p.getXRot();
        }

        private Saved() {
        }

        public void restore(ServerPlayer p) {
            Inventory inv = p.getInventory();
            p.stopUsingItem();
            p.closeContainer();
            inv.clearContent();
            for (int i = 0; i < items.size() && i < inv.getContainerSize(); i++) {
                inv.setItem(i, items.get(i).copy());
            }
            inv.setSelectedSlot(selected);
            p.removeAllEffects();
            for (MobEffectInstance e : effects) {
                p.addEffect(new MobEffectInstance(e));
            }
            p.setHealth(Math.max(1f, health));
            p.getFoodData().setFoodLevel(food);
            p.getFoodData().setSaturation(saturation);
            p.setGameMode(mode);
            MinecraftServer server = p.level().getServer();
            ServerLevel level = server.getLevel(ResourceKey.create(Registries.DIMENSION, Identifier.parse(dimension)));
            p.teleportTo(level == null ? server.overworld() : level, x, y, z, java.util.Set.of(), yaw, pitch, true);
            p.inventoryMenu.broadcastChanges();
        }

        public CompoundTag toTag(HolderLookup.Provider registries) {
            RegistryOps<Tag> ops = registries.createSerializationContext(NbtOps.INSTANCE);
            CompoundTag t = new CompoundTag();
            ListTag list = new ListTag();
            for (int i = 0; i < items.size(); i++) {
                ItemStack s = items.get(i);
                if (!s.isEmpty()) {
                    CompoundTag e = new CompoundTag();
                    e.putInt("slot", i);
                    e.put("item", ItemStack.CODEC.encodeStart(ops, s).getOrThrow());
                    list.add(e);
                }
            }
            t.put("items", list);
            ListTag fx = new ListTag();
            for (MobEffectInstance e : effects) {
                fx.add(MobEffectInstance.CODEC.encodeStart(ops, e).getOrThrow());
            }
            t.put("effects", fx);
            t.putInt("selected", selected);
            t.putInt("food", food);
            t.putFloat("health", health);
            t.putFloat("saturation", saturation);
            t.putInt("mode", mode.getId());
            t.putString("dimension", dimension);
            t.putDouble("x", x);
            t.putDouble("y", y);
            t.putDouble("z", z);
            t.putFloat("yaw", yaw);
            t.putFloat("pitch", pitch);
            return t;
        }

        /** The saved state back from toTag. Items that no longer exist (a removed mod) are left out and logged. */
        public static Saved fromTag(CompoundTag t, HolderLookup.Provider registries, int slots) {
            RegistryOps<Tag> ops = registries.createSerializationContext(NbtOps.INSTANCE);
            Saved s = new Saved();
            for (int i = 0; i < slots; i++) {
                s.items.add(ItemStack.EMPTY);
            }
            for (Tag e : t.getListOrEmpty("items")) {
                CompoundTag c = (CompoundTag) e;
                int slot = c.getIntOr("slot", -1);
                Tag item = c.get("item");
                if (slot < 0 || slot >= slots || item == null) {
                    continue;
                }
                ItemStack.CODEC.parse(ops, item).resultOrPartial(err -> fnn.FnnMod.LOG.warn(Names.TAG + "a saved item could not be read: {}", err))
                    .ifPresent(st -> s.items.set(slot, st));
            }
            for (Tag e : t.getListOrEmpty("effects")) {
                MobEffectInstance.CODEC.parse(ops, e).resultOrPartial(err -> { }).ifPresent(s.effects::add);
            }
            s.selected = t.getIntOr("selected", 0);
            s.food = t.getIntOr("food", 20);
            s.health = t.getFloatOr("health", 20f);
            s.saturation = t.getFloatOr("saturation", 5f);
            s.mode = GameType.byId(t.getIntOr("mode", 0));
            s.dimension = t.getStringOr("dimension", Level.OVERWORLD.identifier().toString());
            s.x = t.getDoubleOr("x", 0);
            s.y = t.getDoubleOr("y", 64);
            s.z = t.getDoubleOr("z", 0);
            s.yaw = t.getFloatOr("yaw", 0);
            s.pitch = t.getFloatOr("pitch", 0);
            return s;
        }
    }
}
