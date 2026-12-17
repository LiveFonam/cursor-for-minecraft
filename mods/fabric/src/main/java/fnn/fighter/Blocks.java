package fnn.fighter;

/** Block lookups as mineflayer answers them: the name, and whether its bounding box is a full block. */
public interface Blocks {
    /** null for an unloaded block */
    String name(int x, int y, int z);

    boolean solid(int x, int y, int z);

    /**
     * Distance from origin along dir (unit) to the first solid block, or -1 if none within max. mineflayer's
     * world.raycast and blockAtCursor, for full cube shapes.
     */
    default double raycast(double ox, double oy, double oz, double dx, double dy, double dz, double max) {
        int x = (int) Math.floor(ox), y = (int) Math.floor(oy), z = (int) Math.floor(oz);
        int sx = dx > 0 ? 1 : dx < 0 ? -1 : 0;
        int sy = dy > 0 ? 1 : dy < 0 ? -1 : 0;
        int sz = dz > 0 ? 1 : dz < 0 ? -1 : 0;
        double tdx = sx != 0 ? Math.abs(1.0 / dx) : Double.POSITIVE_INFINITY;
        double tdy = sy != 0 ? Math.abs(1.0 / dy) : Double.POSITIVE_INFINITY;
        double tdz = sz != 0 ? Math.abs(1.0 / dz) : Double.POSITIVE_INFINITY;
        double tmx = sx > 0 ? (x + 1 - ox) * tdx : sx < 0 ? (ox - x) * tdx : Double.POSITIVE_INFINITY;
        double tmy = sy > 0 ? (y + 1 - oy) * tdy : sy < 0 ? (oy - y) * tdy : Double.POSITIVE_INFINITY;
        double tmz = sz > 0 ? (z + 1 - oz) * tdz : sz < 0 ? (oz - z) * tdz : Double.POSITIVE_INFINITY;
        double t = 0;
        while (t <= max) {
            if (solid(x, y, z)) {
                double hit = Geometry.rayBox(ox, oy, oz, dx, dy, dz, x, y, z, x + 1, y + 1, z + 1);
                if (hit >= 0 && hit <= max) {
                    return hit;
                }
            }
            if (tmx < tmy && tmx < tmz) {
                t = tmx; x += sx; tmx += tdx;
            } else if (tmy < tmz) {
                t = tmy; y += sy; tmy += tdy;
            } else {
                t = tmz; z += sz; tmz += tdz;
            }
        }
        return -1;
    }
}
