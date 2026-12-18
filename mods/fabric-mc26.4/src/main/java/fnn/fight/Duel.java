package fnn.fight;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.network.protocol.game.ClientboundSetTitleTextPacket;
import net.minecraft.network.protocol.game.ClientboundSetTitlesAnimationPacket;
import net.minecraft.resources.Identifier;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerBossEvent;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.BossEvent;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.ai.attributes.AttributeInstance;
import net.minecraft.world.entity.ai.attributes.AttributeModifier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.gamerules.GameRules;
import net.minecraft.world.phys.Vec3;
import fnn.FnnMod;
import fnn.bot.BotPlayer;

/**
 * A best of N match between a player and a bot, the round rules of the axe bridge (bridge.js): both get the axe kit,
 * full health and a 3, 2, 1 countdown frozen in place. A round ends when one of them would die (the death is cancelled,
 * nothing drops), after 60 s with no damage, or at 120 s unless both are at 6 health or less (then up to 180 s).
 * In place by default (a virtual 31 by 31 arena around the two). With arena, a real 31 by 31 floor with glass walls,
 * the size the bots trained in, is built around them and every changed block is put back at the end.
 */
public final class Duel {
    static final Identifier FREEZE = Identifier.fromNamespaceAndPath(fnn.Names.MOD_ID, "countdown");
    static final int APART = 16;            // blocks between them at the start (world_duel.js APART)
    static final int HALF = 15;             // the arena's half size, the network's wall distance input assumes it
    static final int COUNTDOWN_TICKS = 60, BETWEEN_TICKS = 60;
    static final int CLOCK_STEPS = 600, ROUND_STEPS = 1200, OVERTIME_STEPS = 1800;
    static final float OVERTIME_HP = 6f;

    enum State { COUNTDOWN, FIGHT, BETWEEN, DONE }

    final ServerPlayer player;
    final BotPlayer bot;
    Bodyguard lent;  // the duel is against this bodyguard's bot, given back after
    final NetBrain brain;
    final int bestOf;
    final Kit.Saved saved;
    /** Against a person the bot must not win on reflexes. Default 150 to 250 ms a round, 0 and 0 is off */
    public static final int REACTION_LO = 150, REACTION_HI = 250;
    final ServerLevel level;
    final Vec3 playerSpot, botSpot;
    final float playerYaw, botYaw;
    final double cx, cz, floorY;
    final List<Object[]> changedBlocks = new ArrayList<>();  // {BlockPos, BlockState before}
    State state = State.COUNTDOWN;
    int timer, round, playerWins, botWins, draws;
    float lastPlayerHp, lastBotHp;
    boolean damaged;
    String lastResult = "";
    String levelWord = "";
    final String dimension;
    /** Round, score, the bot's reaction time and ping at the top of the screen. The action bar shows both healths. */
    // 26.4: the boss bar takes its id from the caller (1.21.11 made one inside)
    final ServerBossEvent bar = new ServerBossEvent(java.util.UUID.randomUUID(), Component.literal(""), BossEvent.BossBarColor.YELLOW, BossEvent.BossBarOverlay.PROGRESS);

    private Duel(ServerPlayer player, BotPlayer bot, NetBrain brain, int bestOf, Kit.Saved saved, Vec3 playerSpot,
                 Vec3 botSpot, double floorY) {
        this.player = player;
        this.bot = bot;
        this.brain = brain;
        this.bestOf = bestOf;
        this.saved = saved;
        this.level = player.level();
        this.playerSpot = playerSpot;
        this.botSpot = botSpot;
        this.cx = (playerSpot.x + botSpot.x) / 2;
        this.cz = (playerSpot.z + botSpot.z) / 2;
        this.floorY = floorY;
        this.playerYaw = yawFacing(playerSpot, botSpot);
        this.botYaw = yawFacing(botSpot, playerSpot);
        this.dimension = level.dimension().identifier().toString();
    }

    static float yawFacing(Vec3 from, Vec3 to) {
        return (float) Math.toDegrees(Math.atan2(-(to.x - from.x), to.z - from.z));
    }

    /** Starts a duel, or returns why it cannot start */
    public static Object start(ServerPlayer player, fnn.FnnMod.Picked k) {
        return start(player, k, null);
    }

    /** Starts a duel against a new bot, or against this bot already in the world (useBot), or returns why it cannot */
    public static Object start(ServerPlayer player, fnn.FnnMod.Picked k, BotPlayer useBot) {
        Models.Model model = k.model();
        int bestOf = k.bestOf(), reactionLo = k.reactionLo(), reactionHi = k.reactionHi();
        boolean arena = k.arena();
        ServerLevel level = player.level();
        if (!level.getGameRules().get(GameRules.PVP)) {
            return "PvP is off in this world, so the bot could not hurt you. Turn it on with /gamerule pvp true";
        }
        if (player.isDeadOrDying()) {
            return "You are dead, respawn first";
        }
        if (player.isSleeping()) {
            return "Get out of bed first";
        }
        if (player.isSpectator()) {
            return "Spectators cannot duel, switch to survival or creative first";
        }
        player.stopRiding();
        Vec3 dir = Vec3.directionFromRotation(0f, player.getYRot());
        Vec3 playerSpot = new Vec3(player.getBlockX() + 0.5, player.getY(), player.getBlockZ() + 0.5);
        Vec3 botSpot = null;
        for (int d = APART; d >= 6 && botSpot == null; d -= 2) {
            botSpot = ground(level, playerSpot.x + dir.x * d, playerSpot.z + dir.z * d, playerSpot.y, arena);
        }
        if (botSpot == null) {
            return "No clear ground in front of you for the bot, face an open area and try again";
        }
        double floorY = Math.floor(player.getY());
        Duel duel;
        String name = useBot != null ? useBot.getGameProfile().name() : Matches.freeName(player.level().getServer(), k.botName());
        Kit.Saved saved = new Kit.Saved(player);
        List<Object[]> built = new ArrayList<>();
        if (arena) {
            String why = buildArena(level, playerSpot, botSpot, (int) floorY, built);
            if (why != null) {
                return why;
            }
            botSpot = new Vec3(botSpot.x, floorY, botSpot.z);
        }
        // the crash safe copy goes to disk before the player's things are touched
        DuelSaves.write(level.getServer(), player.getUUID(), saved, level.dimension().identifier().toString(), built);
        if (!player.gameMode.getGameModeForPlayer().isSurvival()) {
            player.setGameMode(net.minecraft.world.level.GameType.SURVIVAL);  // creative takes no damage, given back at the end
        }
        BotPlayer bot = useBot;
        if (bot == null) {
            bot = BotPlayer.spawn(level.getServer(), level, name, botSpot, yawFacing(botSpot, playerSpot));
        } else {
            bot.teleportTo(level, botSpot.x, botSpot.y, botSpot.z, Set.of(), yawFacing(botSpot, playerSpot), 0f, true);
        }
        boolean regen = level.getGameRules().get(GameRules.NATURAL_HEALTH_REGENERATION);
        NetBrain brain = new NetBrain(bot, player, model, regen);
        brain.reactionLo = reactionLo;
        brain.reactionHi = reactionHi;
        brain.pingDelay = false;  // the flat ping and the reaction delay replace play.py's 0 or 1 decision ping
        brain.pingMs = k.ping();
        brain.lookFromDecision = !k.oldLook();
        bot.setBrain(brain);
        duel = new Duel(player, bot, brain, bestOf, saved, playerSpot, botSpot, floorY);
        duel.changedBlocks.addAll(built);
        duel.levelWord = k.level().word();
        duel.bar.addPlayer(player);
        // round 1 starts in Matches.duel once the duel is registered, so the kit never counts for advancements
        FnnMod.LOG.info(fnn.Names.TAG + "duel {} vs {} ({}, {}), best of {}, {}, ping {} ms, reaction {}", player.getGameProfile().name(), name,
            k.level().word(), model.name(), bestOf, arena ? "arena built" : "in place", k.ping(), reactionHi > 0 ? reactionLo + " to " + reactionHi + " ms" : "off");
        return duel;
    }

    /** Feet position on solid ground near (x, z), with 2 free blocks above, or null */
    static Vec3 ground(ServerLevel level, double x, double z, double nearY, boolean arena) {
        int bx = (int) Math.floor(x), bz = (int) Math.floor(z);
        if (arena) {
            return new Vec3(bx + 0.5, nearY, bz + 0.5);
        }
        for (int dy = 3; dy >= -6; dy--) {
            int y = (int) Math.floor(nearY) + dy;
            BlockPos feet = new BlockPos(bx, y, bz);
            if (!level.getBlockState(feet.below()).getCollisionShape(level, feet.below()).isEmpty()
                && level.getBlockState(feet).getCollisionShape(level, feet).isEmpty()
                && level.getBlockState(feet.above()).getCollisionShape(level, feet.above()).isEmpty()) {
                return new Vec3(bx + 0.5, y, bz + 0.5);
            }
        }
        return null;
    }

    /** A 31 by 31 smooth stone floor under them, glass walls 4 high, air inside. Refuses where a block entity would be lost. */
    static String buildArena(ServerLevel level, Vec3 a, Vec3 b, int feetY, List<Object[]> built) {
        int cx = (int) Math.floor((a.x + b.x) / 2), cz = (int) Math.floor((a.z + b.z) / 2);
        int r = HALF + 1;
        for (int x = cx - r; x <= cx + r; x++) {
            for (int z = cz - r; z <= cz + r; z++) {
                for (int y = feetY - 1; y <= feetY + 4; y++) {
                    BlockPos p = new BlockPos(x, y, z);
                    if (level.getBlockState(p).hasBlockEntity()) {
                        return "A chest or other block entity is in the way of the arena at " + x + " " + y + " " + z;
                    }
                }
            }
        }
        for (int x = cx - r; x <= cx + r; x++) {
            for (int z = cz - r; z <= cz + r; z++) {
                boolean wall = Math.abs(x - cx) == r || Math.abs(z - cz) == r;
                for (int y = feetY - 1; y <= feetY + 4; y++) {
                    BlockState want = y == feetY - 1 ? net.minecraft.world.level.block.Blocks.SMOOTH_STONE.defaultBlockState()
                        : wall && y <= feetY + 3 ? net.minecraft.world.level.block.Blocks.GLASS.defaultBlockState()
                        : net.minecraft.world.level.block.Blocks.AIR.defaultBlockState();
                    BlockPos p = new BlockPos(x, y, z);
                    BlockState before = level.getBlockState(p);
                    if (before != want) {
                        built.add(new Object[]{p, before});
                        level.setBlock(p, want, 2);
                    }
                }
            }
        }
        return null;
    }

    void freeze(boolean on) {
        for (var attr : List.of(Attributes.MOVEMENT_SPEED, Attributes.JUMP_STRENGTH)) {
            AttributeInstance inst = player.getAttribute(attr);
            if (inst == null) {
                continue;
            }
            inst.removeModifier(FREEZE);
            if (on) {
                inst.addTransientModifier(new AttributeModifier(FREEZE, -1, AttributeModifier.Operation.ADD_MULTIPLIED_TOTAL));
            }
        }
    }

    void title(String text) {
        player.connection.send(new ClientboundSetTitlesAnimationPacket(0, 25, 5));
        player.connection.send(new ClientboundSetTitleTextPacket(Component.literal(text)));
    }

    void startRound() {
        round++;
        for (ServerPlayer p : List.of(player, bot)) {
            Kit.give(p);
            Kit.heal(p);
        }
        player.teleportTo(level, playerSpot.x, playerSpot.y, playerSpot.z, Set.of(), playerYaw, 0f, true);
        bot.teleportTo(level, botSpot.x, botSpot.y, botSpot.z, Set.of(), botYaw, 0f, true);
        player.setDeltaMovement(Vec3.ZERO);
        bot.setDeltaMovement(Vec3.ZERO);
        freeze(true);
        bot.addEffect(new MobEffectInstance(MobEffects.RESISTANCE, COUNTDOWN_TICKS + 20, 255, false, false));
        brain.paused = true;
        state = State.COUNTDOWN;
        timer = 0;
        player.sendSystemMessage(Component.literal("Round " + round + " of best of " + bestOf + " against " + bot.getGameProfile().name() + " (" + levelWord + ")"
            + ". Score: you " + playerWins + ", bot " + botWins + (draws > 0 ? ", draws " + draws : "")));
        int reaction = brain.drawReaction();
        player.sendSystemMessage(Component.literal(reaction > 0 ? "Bot reaction time this round: " + reaction + " ms"
            : "Bot reaction time this round: off"));
        FnnMod.LOG.info(fnn.Names.TAG + "duel {} round {}: bot reaction {} ms", player.getGameProfile().name(), round, reaction);
        updateBar();
    }

    void updateBar() {
        String reaction = brain.reactionMs > 0 ? brain.reactionMs + " ms" : "off";
        bar.setName(Component.literal("Round " + round + " of " + bestOf + "    You " + playerWins + " : " + botWins + " "
            + bot.getGameProfile().name() + (draws > 0 ? " (" + draws + " drawn)" : "") + "    reaction " + reaction + ", ping " + brain.pingMs + " ms"));
        switch (state) {
            case COUNTDOWN -> {
                bar.setColor(BossEvent.BossBarColor.YELLOW);
                bar.setProgress(Math.max(0f, 1f - timer / (float) COUNTDOWN_TICKS));
            }
            case FIGHT -> {
                int steps = brain.steps;
                boolean overtime = steps >= ROUND_STEPS;
                bar.setColor(overtime ? BossEvent.BossBarColor.PURPLE : BossEvent.BossBarColor.RED);
                float left = overtime ? (OVERTIME_STEPS - steps) / (float) (OVERTIME_STEPS - ROUND_STEPS) : 1f - steps / (float) ROUND_STEPS;
                bar.setProgress(Math.max(0f, Math.min(1f, left)));
            }
            default -> {
                bar.setColor(BossEvent.BossBarColor.GREEN);
                bar.setProgress(1f);
            }
        }
    }

    /** Called every server tick */
    void tick() {
        if (player.isRemoved() || bot.isRemoved()) {
            finish(player.isRemoved() ? "you left" : "the bot left");
            return;
        }
        timer++;
        if (player.containerMenu != player.inventoryMenu) {
            player.closeContainer();  // no chests during a duel, the kit stays in the duel
            player.sendSystemMessage(Component.literal("Containers stay closed during a duel"), true);
        }
        if (timer % 5 == 0) {
            updateBar();
        }
        switch (state) {
            case COUNTDOWN -> {
                if (timer == 1) {
                    title("3");
                } else if (timer == 21) {
                    title("2");
                } else if (timer == 41) {
                    title("1");
                } else if (timer >= COUNTDOWN_TICKS) {
                    freeze(false);
                    bot.removeEffect(MobEffects.RESISTANCE);
                    // the bot's view starts the round fresh, its own feet as the floor the aim stops a fall at
                    bot.teleportTo(level, botSpot.x, botSpot.y, botSpot.z, Set.of(), botYaw, 0f, true);
                    brain.newRound(cx, cz, floorY);
                    brain.setEnemy(player);
                    brain.paused = false;
                    title("Fight!");
                    state = State.FIGHT;
                    updateBar();
                    timer = 0;
                    damaged = false;
                    lastPlayerHp = player.getHealth();
                    lastBotHp = bot.getHealth();
                }
            }
            case FIGHT -> {
                if (player.getHealth() < lastPlayerHp - 1e-4 || bot.getHealth() < lastBotHp - 1e-4) {
                    damaged = true;
                }
                lastPlayerHp = player.getHealth();
                lastBotHp = bot.getHealth();
                int steps = brain.steps;
                boolean low = player.getHealth() <= OVERTIME_HP && bot.getHealth() <= OVERTIME_HP;
                if ((steps >= CLOCK_STEPS && !damaged) || (steps >= ROUND_STEPS && !low) || steps >= OVERTIME_STEPS) {
                    endRound("draw", "Time is up, a draw");
                } else if (timer % 20 == 0) {
                    player.sendSystemMessage(Component.literal(String.format("You %.1f   %s %.1f   %d s",
                        player.getHealth(), bot.getGameProfile().name(), bot.getHealth(), steps / 10)), true);
                }
            }
            case BETWEEN -> {
                if (timer >= BETWEEN_TICKS) {
                    int needed = bestOf / 2 + 1;
                    if (playerWins >= needed || botWins >= needed || round >= bestOf) {
                        String who = playerWins > botWins ? "You win the match" : botWins > playerWins ? bot.getGameProfile().name() + " wins the match" : "The match is a draw";
                        finish(who + ", " + playerWins + " to " + botWins + (draws > 0 ? " with " + draws + " draws" : ""));
                    } else {
                        startRound();
                    }
                }
            }
            case DONE -> { }
        }
    }

    /** ALLOW_DEATH for the two fighters: a fatal hit ends the round instead. Returns false to cancel the death. */
    boolean onFatal(LivingEntity e) {
        if (state != State.FIGHT) {
            e.setHealth(e.getMaxHealth());
            return false;
        }
        e.setHealth(e.getMaxHealth());
        if (e == player) {
            endRound("bot", bot.getGameProfile().name() + " wins the round");
        } else {
            endRound("player", "You win the round");
        }
        return false;
    }

    void endRound(String winner, String text) {
        switch (winner) {
            case "player" -> playerWins++;
            case "bot" -> botWins++;
            default -> draws++;
        }
        lastResult = winner;
        brain.paused = true;
        bot.stopUsingItem();
        title(text);
        player.sendSystemMessage(Component.literal(text + ". Score: you " + playerWins + ", bot " + botWins + (draws > 0 ? ", draws " + draws : "")));
        FnnMod.LOG.info(fnn.Names.TAG + "duel round {} {} vs {}: {} (you {} bot {} draws {}), {} decisions, experts: shooting {} shielding {} gate {}, "
            + "ping {} ms: view late {} and action late {} of {} decisions, mean view error {} blocks, view lag {} ticks over {} moving decisions",
            round, player.getGameProfile().name(), bot.getGameProfile().name(), winner, playerWins, botWins, draws, brain.steps,
            brain.shootingDecisions, brain.shieldingDecisions, brain.gateDecisions, brain.pingMs, brain.viewLateDecisions,
            brain.actionLateDecisions, brain.pingDecisions, String.format("%.4f", brain.meanViewError()),
            String.format("%.3f", brain.meanViewLag()), brain.viewLagCount);
        state = State.BETWEEN;
        timer = 0;
        updateBar();
    }

    void finish(String text) {
        if (state == State.DONE) {
            return;
        }
        state = State.DONE;
        bar.removeAllPlayers();
        freeze(false);
        boolean restored = false;
        if (!player.isRemoved()) {
            try {
                Kit.heal(player);
                saved.restore(player);
                restored = true;
                player.sendSystemMessage(Component.literal(text + ". Your things are back."));
                title(text.length() > 40 ? "Match over" : text);
            } catch (RuntimeException e) {
                FnnMod.LOG.error(fnn.Names.TAG + "could not give {} their things back, the crash safe copy is kept", player.getGameProfile().name(), e);
            }
        }
        for (int i = changedBlocks.size() - 1; i >= 0; i--) {
            Object[] c = changedBlocks.get(i);
            level.setBlock((BlockPos) c[0], (BlockState) c[1], 2);
        }
        changedBlocks.clear();
        if (restored) {
            DuelSaves.delete(level.getServer(), player.getUUID());
        } else {
            // the arena is back, the player's part waits for their next join
            DuelSaves.write(level.getServer(), player.getUUID(), saved, dimension, List.of());
        }
        if (lent != null && !bot.isRemoved() && bot.isAlive()) {
            // a joined bodyguard that duelled its owner goes back to guarding them
            Kit.give(bot);
            Kit.heal(bot);
            bot.setBrain(lent);
            lent.disengage();
            Matches.GUARDS.computeIfAbsent(lent.owner.getUUID(), x -> new ArrayList<>()).add(lent);
        } else {
            bot.remove(Component.literal("duel over"));
        }
        FnnMod.LOG.info(fnn.Names.TAG + "duel over for {}: {}", player.getGameProfile().name(), text);
    }

    public boolean done() {
        return state == State.DONE;
    }
}
