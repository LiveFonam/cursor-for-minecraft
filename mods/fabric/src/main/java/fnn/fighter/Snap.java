package fnn.fighter;

import java.util.ArrayList;
import java.util.List;

/**
 * What a mineflayer client knows at one moment, the exact fields fighter.js reads. Yaw and pitch are in mineflayer's
 * convention (radians, yaw 0 looks toward negative z and grows to the left, pitch positive looks up).
 */
public final class Snap {
    public double x, y, z, vx, vy, vz, yaw, pitch;
    public boolean onGround;
    public double health;
    public int slot;
    public boolean sprintControl;
    public int flags8;            // own living entity flags (bit 1: using an item)
    public int invArrows;         // arrows in the inventory
    public boolean invCrossbowLoaded;  // the crossbow in hotbar slot 2 holds an arrow
    public int id;
    public String[] hotbar = new String[9];
    public String held;
    public boolean usingHeldItem;
    /** mineflayer's entity.height: 1.8, or 1.5 while the server shows it crouching. blockAtCursor casts from here */
    public double height = 1.8;
    public Enemy enemy;           // null while the enemy is not seen
    public List<Arrow> arrows = new ArrayList<>();

    public static final class Enemy {
        public double x, y, z, yaw;
        public String held;
        public boolean heldCrossbowLoaded;
        public int flags8;        // bit 1 using an item, bit 2 the offhand
        public int flags0;        // bit 0x08 sprinting
        public Double health;     // health metadata, null when not sent
        public String offhand;
        public String type;       // "player" or a mob kind
        public int id;
    }

    public static final class Arrow {
        public int id;
        public double x, y, z;
        public boolean inGround;
    }

    public Arrow arrow(int id) {
        for (Arrow a : arrows) {
            if (a.id == id) {
                return a;
            }
        }
        return null;
    }

    public Snap copy() {
        Snap s = new Snap();
        s.x = x; s.y = y; s.z = z; s.vx = vx; s.vy = vy; s.vz = vz; s.yaw = yaw; s.pitch = pitch;
        s.onGround = onGround; s.health = health; s.slot = slot; s.sprintControl = sprintControl; s.flags8 = flags8;
        s.invArrows = invArrows; s.invCrossbowLoaded = invCrossbowLoaded; s.id = id; s.hotbar = hotbar.clone();
        s.held = held; s.usingHeldItem = usingHeldItem; s.height = height; s.enemy = enemy; s.arrows = arrows;
        return s;
    }
}
