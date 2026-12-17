package fnn.fight;

import java.util.HashMap;
import java.util.Map;
import net.minecraft.core.BlockPos;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.game.ClientboundAddEntityPacket;
import net.minecraft.network.protocol.game.ClientboundCooldownPacket;
import net.minecraft.network.protocol.game.ClientboundDamageEventPacket;
import net.minecraft.network.protocol.game.ClientboundEntityEventPacket;
import net.minecraft.network.protocol.game.ClientboundSetEquipmentPacket;
import net.minecraft.network.protocol.game.ClientboundSoundPacket;
import net.minecraft.network.protocol.game.ClientboundSwingAnimationPacket;
import net.minecraft.network.protocol.game.ClientboundTakeItemEntityPacket;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.Mth;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityTypes;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.entity.projectile.arrow.AbstractArrow;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.component.ChargedProjectiles;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import fnn.bot.BotPlayer;
import fnn.fighter.Blocks;
import fnn.fighter.Body;
import fnn.fighter.Fighter;
import fnn.fighter.Snap;
import fnn.mixin.ArrowAccessor;

/**
 * The ported Fighter's body on the server: it reads the bot and its enemy as the bot's own client would know them,
 * turns the Fighter's key presses, looks and clicks into what the server does for a real client's packets, and turns
 * the packets the server sends the bot into the Fighter's events. Yaw and pitch are kept in mineflayer's convention.
 */
public final class ServerBody implements Body {
    public final BotPlayer bot;
    public LivingEntity enemy;
    private final Map<String, Boolean> controls = new HashMap<>();
    private Snap snap;
    private double yawMf, pitchMf;
    private boolean usingHeld, slowdown, lastSentSprint;
    private final ServerBlocks blocks;
    public Fighter fighter;
    /** Phase 3 switches. clientView: the enemy and our own entity flags as the packets show them (1 to 2 ticks old),
     *  never the server's exact state. noAttackerSlowdown: undo the 0.6 slowdown the server puts on an attacker after a
     *  sprint hit, which a real client never applies to itself (both axe versions trained with the simulator's
     *  PLAYER_FIX, no slowdown, and the live bridge never had it). */
    public boolean clientView = true, noAttackerSlowdown = true;
    public final ClientView view;

    public ServerBody(BotPlayer bot, LivingEntity enemy) {
        this.bot = bot;
        this.enemy = enemy;
        this.blocks = new ServerBlocks(bot.level());
        // mineflayer's fromNotchianYaw and fromNotchianPitch
        this.yawMf = Math.PI - Math.toRadians(bot.getYRot());
        this.pitchMf = -Math.toRadians(bot.getXRot());
        this.view = new ClientView(bot.getId());
        view.reset(enemy);
        view.initOwn(bot);
        refresh();
    }

    // ------------------------------------------------------------------ what the client knows

    public Snap now() {
        return snap;
    }

    public Blocks blocks() {
        return blocks;
    }

    /** Rebuilds the snapshot from the server, at every moment fighter.js would read mineflayer's state. */
    public void refresh() {
        Snap s = new Snap();
        s.x = bot.getX();
        s.y = bot.getY();
        s.z = bot.getZ();
        var v = bot.getDeltaMovement();
        s.vx = v.x;
        s.vy = v.y;
        s.vz = v.z;
        s.yaw = yawMf;
        s.pitch = pitchMf;
        s.onGround = bot.onGround();
        s.health = bot.getHealth();
        Inventory inv = bot.getInventory();
        s.slot = inv.getSelectedSlot();
        s.sprintControl = control("sprint");
        s.flags8 = clientView ? view.ownFlags8
            : bot.isUsingItem() ? 1 | (bot.getUsedItemHand() == InteractionHand.OFF_HAND ? 2 : 0) : 0;
        int arrows = 0;
        for (int i = 0; i < inv.getContainerSize(); i++) {
            ItemStack st = inv.getItem(i);
            if (st.is(Items.ARROW)) {
                arrows += st.getCount();
            }
        }
        s.invArrows = arrows;
        s.invCrossbowLoaded = loaded(inv.getItem(Fighter.SLOT_CROSSBOW));
        s.id = bot.getId();
        for (int i = 0; i < 9; i++) {
            s.hotbar[i] = name(inv.getItem(i));
        }
        s.held = name(bot.getMainHandItem());
        s.usingHeldItem = usingHeld;
        s.height = bot.isCrouching() ? 1.5 : 1.8;
        LivingEntity e = enemy;
        if (clientView && e != null && view.present && view.enemyId == e.getId()) {
            Snap.Enemy en = new Snap.Enemy();
            en.x = view.x;
            en.y = view.y;
            en.z = view.z;
            en.yaw = view.yawMf;
            en.held = name(view.main);
            en.heldCrossbowLoaded = loaded(view.main);
            en.flags8 = view.flags8;
            en.flags0 = view.flags0;
            en.health = view.health == null ? null : (double) view.health;
            en.offhand = name(view.off);
            en.type = e instanceof Player ? "player" : BuiltInRegistries.ENTITY_TYPE.getKey(e.getType()).getPath();
            en.id = e.getId();
            s.enemy = en;
        } else if (!clientView && e != null && e.isAlive() && !e.isRemoved() && e.level() == bot.level()) {
            Snap.Enemy en = new Snap.Enemy();
            en.x = e.getX();
            en.y = e.getY();
            en.z = e.getZ();
            en.yaw = Math.PI - Math.toRadians(e.getYRot());
            en.held = name(e.getMainHandItem());
            en.heldCrossbowLoaded = loaded(e.getMainHandItem());
            en.flags8 = e.isUsingItem() ? 1 | (e.getUsedItemHand() == InteractionHand.OFF_HAND ? 2 : 0) : 0;
            en.flags0 = e.isSprinting() ? 0x08 : 0;
            en.health = (double) e.getHealth();
            en.offhand = name(e.getOffhandItem());
            en.type = e instanceof Player ? "player" : BuiltInRegistries.ENTITY_TYPE.getKey(e.getType()).getPath();
            en.id = e.getId();
            s.enemy = en;
        }
        if (clientView) {
            for (var en : view.arrows.entrySet()) {
                double[] av = en.getValue();
                Snap.Arrow ar = new Snap.Arrow();
                ar.id = en.getKey();
                ar.x = av[0];
                ar.y = av[1];
                ar.z = av[2];
                ar.inGround = av[3] > 0.5;
                s.arrows.add(ar);
            }
        }
        AABB around = bot.getBoundingBox().inflate(48);
        for (AbstractArrow a : clientView ? java.util.List.<AbstractArrow>of()
            : bot.level().getEntitiesOfClass(AbstractArrow.class, around, a -> a.getType() == EntityTypes.ARROW)) {
            Snap.Arrow ar = new Snap.Arrow();
            ar.id = a.getId();
            ar.x = a.getX();
            ar.y = a.getY();
            ar.z = a.getZ();
            ar.inGround = ((ArrowAccessor) a).fnn$isInGround();
            s.arrows.add(ar);
        }
        snap = s;
    }

    static String name(ItemStack st) {
        return st == null || st.isEmpty() ? null : BuiltInRegistries.ITEM.getKey(st.getItem()).getPath();
    }

    static boolean loaded(ItemStack st) {
        if (st == null || !st.is(Items.CROSSBOW)) {
            return false;
        }
        ChargedProjectiles c = st.get(DataComponents.CHARGED_PROJECTILES);
        return c != null && !c.isEmpty();
    }

    // ------------------------------------------------------------------ the client's inputs

    public void setControl(String key, boolean on) {
        controls.put(key, on);
        snap.sprintControl = control("sprint");
    }

    public boolean control(String key) {
        return controls.getOrDefault(key, false);
    }

    public void clearControls() {
        controls.clear();
        snap.sprintControl = false;
    }

    /** bot.look(yaw, pitch, true), with mineflayer's 0.15 degree mouse steps */
    public void look(double yaw, double pitch) {
        double yc = Math.floor((yaw - yawMf) / Fighter.LOOK_STEP + 0.5) * Fighter.LOOK_STEP;
        double pc = Math.floor((pitch - pitchMf) / Fighter.LOOK_STEP + 0.5) * Fighter.LOOK_STEP;
        if (yc == 0 && pc == 0) {
            return;
        }
        yawMf += yc;
        pitchMf += pc;
        float mcYaw = Mth.wrapDegrees((float) Math.toDegrees(Math.PI - yawMf));
        float mcPitch = (float) Math.toDegrees(-pitchMf);
        bot.setYRot(mcYaw);
        bot.setYHeadRot(mcYaw);
        bot.setYBodyRot(mcYaw);
        bot.setXRot(Math.clamp(mcPitch, -90f, 90f));
        snap.yaw = yawMf;
        snap.pitch = pitchMf;
    }

    /** What the server does for a ServerboundSetCarriedItemPacket */
    public void setQuickBarSlot(int slot) {
        Inventory inv = bot.getInventory();
        if (inv.getSelectedSlot() != slot && bot.getUsedItemHand() == InteractionHand.MAIN_HAND) {
            bot.stopUsingItem();
        }
        inv.setSelectedSlot(slot);
        snap.slot = slot;
        snap.held = name(bot.getMainHandItem());
    }

    /** A use item packet: the shield in the offhand, the crossbow or bow in the main hand */
    public void activateItem(boolean offhand) {
        InteractionHand hand = offhand ? InteractionHand.OFF_HAND : InteractionHand.MAIN_HAND;
        bot.gameMode.useItem(bot, bot.level(), bot.getItemInHand(hand), hand);
        usingHeld = true;
        snap.usingHeldItem = true;
    }

    /** The release use item action */
    public void deactivateItem() {
        bot.releaseUsingItem();
        usingHeld = false;
        snap.usingHeldItem = false;
    }

    public void clearUsingHeldItem() {
        usingHeld = false;
        snap.usingHeldItem = false;
    }

    /** bot.attack(enemy): the attack packet, then the arm swing packet */
    public int attacks;

    public void attack() {
        attacks++;
        if (enemy != null && enemy.isAlive()) {
            net.minecraft.world.phys.Vec3 v0 = bot.getDeltaMovement();
            if (DEBUG_ATTACKS) {
                // test aid (-Dourmod.debugAttacks=true): where the bot swings from, as the server and as its view see it
                fnn.FnnMod.LOG.info(fnn.Names.TAG + "{} attacks {} at server distance {} view distance {} charge {} enemy health {}",
                    bot.getGameProfile().name(), enemy.getName().getString(), String.format("%.2f", bot.distanceTo(enemy)),
                    String.format("%.2f", Math.sqrt(Math.pow(view.x - bot.getX(), 2) + Math.pow(view.y - bot.getY(), 2) + Math.pow(view.z - bot.getZ(), 2))),
                    String.format("%.2f", bot.getAttackStrengthScale(0.5f)), String.format("%.2f", enemy.getHealth()));
            }
            bot.attack(enemy);
            net.minecraft.world.phys.Vec3 v1 = bot.getDeltaMovement();
            if (noAttackerSlowdown && (v1.x != v0.x || v1.z != v0.z)) {
                bot.setDeltaMovement(v0.x, v1.y, v0.z);  // Player.causeExtraKnockback's 0.6, a client keeps its speed
                attackerSlowdownsUndone++;
            }
        }
        punch();
    }

    /**
     * The arm swing packet. On 1.21.11 ServerPlayer.swing sent the animation and restarted the attack charge. On 26.4
     * the client sends a punch packet instead, and the server swings with the held item's attack animation (not sent
     * back to the swinging player) and restarts the charge, the same effect (ServerGamePacketListenerImpl.handlePunch).
     */
    private void punch() {
        bot.swing(InteractionHand.MAIN_HAND, bot.getMainHandItem().getAttackAnimation(), false);
        bot.resetAttackStrengthTicker();
    }

    public int attackerSlowdownsUndone;
    public static final boolean DEBUG_ATTACKS = Boolean.getBoolean("fnn.debugAttacks");

    public void setEnemy(LivingEntity e) {
        enemy = e;
        view.reset(e);
        refresh();
    }

    public void swingArm() {
        punch();
    }

    public void sendLook() {
    }

    public void setUsingItemSlowdown(boolean on) {
        slowdown = on;
    }

    /**
     * The keys become movement input before the physics, scaled the way the bridge's patched prismarine-physics does
     * (0.3 sneaking, 0.2 using an item). Sprint goes to the server only when the key changes, like mineflayer's sprint
     * packets, so the server's own sprint reset after a sprint hit is not undone by a held key.
     */
    public void applyControls() {
        float fwd = (control("forward") ? 1 : 0) - (control("back") ? 1 : 0);
        float side = (control("left") ? 1 : 0) - (control("right") ? 1 : 0);
        if (control("sneak")) {
            fwd *= 0.3f;
            side *= 0.3f;
        }
        if (slowdown) {
            fwd *= 0.2f;
            side *= 0.2f;
        }
        bot.zza = fwd;
        bot.xxa = side;
        bot.setJumping(control("jump"));
        bot.setShiftKeyDown(control("sneak"));
        boolean sprint = control("sprint") && control("forward");
        if (sprint != lastSentSprint) {
            bot.setSprinting(sprint);
            lastSentSprint = sprint;
        }
    }

    // ------------------------------------------------------------------ packets become the Fighter's events

    public void onPacket(Packet<?> packet) {
        view.onPacket(packet, bot.level());  // mineflayer updates its entities before it emits the events
        Fighter f = fighter;
        if (f == null) {
            return;
        }
        int enemyId = enemy == null ? Integer.MIN_VALUE : enemy.getId();
        int me = bot.getId();
        ServerLevel level = bot.level();
        if (packet instanceof ClientboundSwingAnimationPacket p) {
            // 26.4 sends arm swings in their own packet (1.21.11: the animate packet, action 0 for the main hand)
            if (p.hand() == InteractionHand.MAIN_HAND) {
                refresh();
                f.onSwing(p.entityId() == enemyId);
            }
        } else if (packet instanceof ClientboundSetEquipmentPacket p) {
            refresh();
            f.onEquip(p.getEntity() == enemyId);
        } else if (packet instanceof ClientboundDamageEventPacket p) {
            refresh();
            // mineflayer emits entityHurt from the damage event first, then the Fighter's own damage_event handlers run
            f.onHurt(p.entityId() == me, p.entityId() == enemyId);
            Entity direct = p.sourceDirectId() >= 0 ? level.getEntity(p.sourceDirectId()) : null;
            String directName = direct == null ? null : BuiltInRegistries.ENTITY_TYPE.getKey(direct.getType()).getPath();
            f.onDamage(p.entityId(), p.sourceDirectId(), directName, direct == null ? null : direct.getId());
        } else if (packet instanceof ClientboundSoundPacket p) {
            String name = p.getSound().value().location().getPath();
            if (name.equals("item.shield.block") || name.equals("item.shield.break")) {
                refresh();
                f.onSound(name, p.getX(), p.getY(), p.getZ());
            }
        } else if (packet instanceof ClientboundCooldownPacket p) {
            refresh();
            f.onCooldown(p.cooldownGroup().toString(), p.duration());
        } else if (packet instanceof ClientboundAddEntityPacket p) {
            if (p.getType() == EntityTypes.ARROW) {
                refresh();
                f.onArrowSpawn(p.getData(), p.getId());
            }
        } else if (packet instanceof ClientboundTakeItemEntityPacket p) {
            Entity taken = level.getEntity(p.itemId());
            refresh();
            f.onCollect(p.playerId() == me, taken != null && taken.getType() == EntityTypes.ARROW);
        } else if (packet instanceof ClientboundEntityEventPacket p) {
            if (p.getEventId() == 3) {
                Entity e = p.getEntity(level);
                refresh();
                f.onDead(e != null && e.getId() == enemyId);
            }
        }
    }

    /** Block lookups the way mineflayer answers them: the block's name, and whether it has a collision box. */
    static final class ServerBlocks implements Blocks {
        private final ServerLevel level;
        private final BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();

        ServerBlocks(ServerLevel level) {
            this.level = level;
        }

        public String name(int x, int y, int z) {
            pos.set(x, y, z);
            if (!level.hasChunkAt(pos)) {
                return null;
            }
            BlockState st = level.getBlockState(pos);
            return BuiltInRegistries.BLOCK.getKey(st.getBlock()).getPath();
        }

        public boolean solid(int x, int y, int z) {
            pos.set(x, y, z);
            if (!level.hasChunkAt(pos)) {
                return false;
            }
            BlockState st = level.getBlockState(pos);
            return !st.getCollisionShape(level, pos).isEmpty();
        }
    }
}
