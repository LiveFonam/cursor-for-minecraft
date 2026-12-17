package fnn.fighter;

/**
 * What fighter.js asks of mineflayer. The replay implements it from a recording, the mod from its server side bot.
 * now() is the client state at this moment and must reflect look() and selectSlot() at once, like mineflayer does.
 */
public interface Body {
    Snap now();

    Blocks blocks();

    /** forward, back, left, right, sprint, jump, sneak */
    void setControl(String key, boolean on);

    boolean control(String key);

    void clearControls();

    /** bot.look(yaw, pitch, true): mineflayer moves yaw and pitch in 0.15 degree mouse steps, then sets them. */
    void look(double yaw, double pitch);

    /** bot.setQuickBarSlot */
    void setQuickBarSlot(int slot);

    /** bot.activateItem(offhand) */
    void activateItem(boolean offhand);

    /** bot.deactivateItem() */
    void deactivateItem();

    /** bot.usingHeldItem = false */
    void clearUsingHeldItem();

    /** bot.attack(enemy) */
    void attack();

    /** bot.swingArm() */
    void swingArm();

    /** the bow release sends the current look first (fighter.js useBow) */
    void sendLook();

    /** bot.fighterUsingItem, the item use slowdown of the patched physics */
    void setUsingItemSlowdown(boolean on);
}
