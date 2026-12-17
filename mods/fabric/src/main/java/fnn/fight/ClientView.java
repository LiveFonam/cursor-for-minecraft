package fnn.fight;

import com.mojang.datafixers.util.Pair;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.game.ClientboundAddEntityPacket;
import net.minecraft.network.protocol.game.ClientboundEntityPositionSyncPacket;
import net.minecraft.network.protocol.game.ClientboundMoveEntityPacket;
import net.minecraft.network.protocol.game.ClientboundRemoveEntitiesPacket;
import net.minecraft.network.protocol.game.ClientboundSetEntityDataPacket;
import net.minecraft.network.protocol.game.ClientboundSetEquipmentPacket;
import net.minecraft.network.protocol.game.ClientboundTeleportEntityPacket;
import net.minecraft.network.syncher.SynchedEntityData;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.Relative;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

/**
 * What a mineflayer client knows about its enemy and about its own entity data, rebuilt from the packets the server
 * sends it, applied the way mineflayer's entities plugin applies them: relative moves add delta / 4096, position syncs
 * set the position, looks come as packed byte angles, entity data indices 0 (shared flags), 8 (living flags) and 9
 * (health), and the equipment packets. So the position the bot reads is the one the tracker last sent (players every
 * 2 ticks, 1 to 2 ticks old), as in training (the simulator's PLAYER_FIX) and in the bridge.
 */
public final class ClientView {
    private final int selfId;
    public int enemyId = Integer.MIN_VALUE;
    public boolean present;
    public double x, y, z, yawMf;
    public int flags0, flags8;
    public Float health;
    public ItemStack main = ItemStack.EMPTY, off = ItemStack.EMPTY;
    public int ownFlags8;
    public int packets;
    /** arrows this client knows: id to {x, y, z, in ground (entity data 10)}, from their spawn, move and data packets */
    public final java.util.Map<Integer, double[]> arrows = new java.util.HashMap<>();

    public ClientView(int selfId) {
        this.selfId = selfId;
    }

    /** mineflayer conv.fromNotchianYaw */
    static double fromNotchianYaw(double deg) {
        double a = Math.PI - Math.toRadians(deg);
        double m = 2 * Math.PI;
        return ((a % m) + m) % m;
    }

    /** As if the spawn packets of this enemy had just arrived (a bot that starts watching someone already in sight) */
    public void reset(LivingEntity enemy) {
        if (enemy == null) {
            enemyId = Integer.MIN_VALUE;
            present = false;
            return;
        }
        enemyId = enemy.getId();
        present = true;
        x = enemy.getX();
        y = enemy.getY();
        z = enemy.getZ();
        yawMf = fromNotchianYaw(net.minecraft.util.Mth.unpackDegrees(net.minecraft.util.Mth.packDegrees(enemy.getYRot())));
        flags0 = enemy.isSprinting() ? 0x08 : 0;
        flags8 = enemy.isUsingItem() ? 1 | (enemy.getUsedItemHand() == InteractionHand.OFF_HAND ? 2 : 0) : 0;
        health = enemy.getHealth();
        main = enemy.getMainHandItem().copy();
        off = enemy.getOffhandItem().copy();
    }

    public void initOwn(LivingEntity self) {
        ownFlags8 = self.isUsingItem() ? 1 | (self.getUsedItemHand() == InteractionHand.OFF_HAND ? 2 : 0) : 0;
    }

    public void onPacket(Packet<?> packet, Level level) {
        if (packet instanceof ClientboundMoveEntityPacket p) {
            Entity e = p.getEntity(level);
            if (e != null && p.hasPosition() && arrows.containsKey(e.getId())) {
                double[] a = arrows.get(e.getId());
                a[0] += p.getXa() / 4096.0;
                a[1] += p.getYa() / 4096.0;
                a[2] += p.getZa() / 4096.0;
                return;
            }
            if (e == null || e.getId() != enemyId) {
                return;
            }
            packets++;
            if (p.hasPosition()) {
                x += p.getXa() / 4096.0;
                y += p.getYa() / 4096.0;
                z += p.getZa() / 4096.0;
            }
            if (p.hasRotation()) {
                yawMf = fromNotchianYaw(p.getYRot());
            }
        } else if (packet instanceof ClientboundEntityPositionSyncPacket p) {
            double[] a = arrows.get(p.id());
            if (a != null) {
                Vec3 v = p.values().position();
                a[0] = v.x;
                a[1] = v.y;
                a[2] = v.z;
            }
            if (p.id() == enemyId) {
                packets++;
                Vec3 v = p.values().position();
                x = v.x;
                y = v.y;
                z = v.z;
                yawMf = fromNotchianYaw(p.values().yRot());
            }
        } else if (packet instanceof ClientboundTeleportEntityPacket p) {
            if (p.id() == enemyId) {
                packets++;
                Vec3 v = p.change().position();
                var rel = p.relatives();
                x = rel.contains(Relative.X) ? x + v.x : v.x;
                y = rel.contains(Relative.Y) ? y + v.y : v.y;
                z = rel.contains(Relative.Z) ? z + v.z : v.z;
                yawMf = fromNotchianYaw(p.change().yRot());
            }
        } else if (packet instanceof ClientboundAddEntityPacket p) {
            if (p.getType() == net.minecraft.world.entity.EntityType.ARROW) {
                arrows.put(p.getId(), new double[]{p.getX(), p.getY(), p.getZ(), 0});
            }
            if (p.getId() == enemyId) {
                present = true;
                x = p.getX();
                y = p.getY();
                z = p.getZ();
                yawMf = fromNotchianYaw(p.getYRot());
            }
        } else if (packet instanceof ClientboundRemoveEntitiesPacket p) {
            if (p.getEntityIds().contains(enemyId)) {
                present = false;
            }
            for (int id : p.getEntityIds()) {
                arrows.remove(id);
            }
        } else if (packet instanceof ClientboundSetEntityDataPacket p) {
            double[] arrow = arrows.get(p.id());
            if (arrow != null) {
                for (SynchedEntityData.DataValue<?> dv : p.packedItems()) {
                    if (dv.id() == 10 && dv.value() instanceof Boolean g) {
                        arrow[3] = g ? 1 : 0;
                    }
                }
                return;
            }
            boolean enemy = p.id() == enemyId, self = p.id() == selfId;
            if (!enemy && !self) {
                return;
            }
            for (SynchedEntityData.DataValue<?> dv : p.packedItems()) {
                Object v = dv.value();
                if (enemy && dv.id() == 0 && v instanceof Byte b) {
                    flags0 = b & 0xff;
                } else if (dv.id() == 8 && v instanceof Byte b) {
                    if (enemy) {
                        flags8 = b & 0xff;
                    } else {
                        ownFlags8 = b & 0xff;
                    }
                } else if (enemy && dv.id() == 9 && v instanceof Float f) {
                    health = f;
                }
            }
        } else if (packet instanceof ClientboundSetEquipmentPacket p) {
            if (p.getEntity() != enemyId) {
                return;
            }
            for (Pair<EquipmentSlot, ItemStack> s : p.getSlots()) {
                if (s.getFirst() == EquipmentSlot.MAINHAND) {
                    main = s.getSecond().copy();
                } else if (s.getFirst() == EquipmentSlot.OFFHAND) {
                    off = s.getSecond().copy();
                }
            }
        }
    }
}
