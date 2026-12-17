/* Per arena loops of the code above the simulator, moved out of Python.

   target_rows and get_cells compute no world answer themselves. Each calls the world kernel's own function
   (view_target, w_get) through a pointer handed over from world/kernel.py's loaded library, with the very arguments
   the Python loop passed one call at a time, so every answer is the one the Python loop got. What is saved is the
   interpreter and ctypes work of one call per arena. world_cells (below) replaces NumPy table walks with the same
   integer lookups. */
#include <stddef.h>
#include <stdint.h>

typedef int (*target_fn)(void *, int, const double *, const double *);
typedef uint16_t (*get_fn)(void *, int, int, int);

/* view_target for each row: arena rows[i], eye eyes[3i..], look looks[3i..]. */
void target_rows(void *fn, void **arenas, const int64_t *rows, int n, int seat, const double *eyes,
                 const double *looks, int32_t *out) {
    target_fn f = (target_fn)fn;
    for (int i = 0; i < n; i++) out[i] = f(arenas[rows[i]], seat, eyes + 3 * i, looks + 3 * i);
}

/* w_get for each cell: arena arena[i] at (x[i], y[i], z[i]). */
void get_cells(void *fn, void **arenas, const int64_t *arena, const int64_t *x, const int64_t *y, const int64_t *z,
               int n, int32_t *out) {
    get_fn f = (get_fn)fn;
    for (int i = 0; i < n; i++) out[i] = (int32_t)f(arenas[arena[i]], (int)x[i], (int)y[i], (int)z[i]);
}

/* uhc_obs.world_features from each body's seen block crop, all but the crosshair. The crop of row i is 7 x 7 x 7
   cells in (x, z, y) order around the body (radius 3). For every row this works out, exactly as the NumPy code in
   uhc_obs (_fan, _column, _nearest) does with the same tables: the free run and the unknown stop of the 8 body
   relative directions at the feet layer and at the eye layer, the cell 1 step out at the feet layer, the free run
   down and up the body's column, and the nearest seen cell of each of 3 classes. Only integer table lookups, one
   division by 3.0 and a minimum, so the doubles are the ones NumPy gets. */
static inline int64_t clip06(int64_t v) { return v < 0 ? 0 : (v > 6 ? 6 : v); }

void world_cells(const uint8_t *crop, int n, const int64_t *shift, const int64_t *feet, const uint8_t *solid,
                 const double *grid, double limit, const int64_t *dir_x, const int64_t *dir_z, const int32_t *kinds,
                 double *fan_free, uint8_t *fan_unknown, uint8_t *first_cell, double *col_free, uint8_t *col_unknown,
                 double *nearest) {
    for (int i = 0; i < n; i++) {
        const uint8_t *c = crop + (size_t)i * 343;
        for (int layer = 0; layer < 2; layer++) {
            int64_t y = clip06(3 + (layer == 0 ? feet[i] : 0));
            for (int d = 0; d < 8; d++) {
                int64_t w = ((d + shift[i]) % 8 + 8) % 8;
                int hit = 0, first = 0;
                uint8_t stop = 0, cell0 = 0;
                for (int s = 0; s < 3; s++) {
                    int64_t x = 3 + dir_x[w] * (s + 1), z = 3 + dir_z[w] * (s + 1);
                    uint8_t cell = c[(x * 7 + z) * 7 + y];
                    if (s == 0) cell0 = cell;
                    if (solid[cell] || cell == 0) { hit = 1; first = s; stop = cell; break; }
                }
                if (!hit) stop = cell0;
                size_t k = ((size_t)i * 2 + layer) * 8 + d;
                fan_free[k] = (double)(hit ? first : 3) / 3.0;
                fan_unknown[k] = (uint8_t)(hit && stop == 0);
                if (layer == 0) first_cell[(size_t)i * 8 + d] = cell0;
            }
        }
        for (int col = 0; col < 2; col++) {
            int64_t start = col == 0 ? feet[i] - 1 : 1, step = col == 0 ? -1 : 1;
            int hit = 0, first = 0;
            uint8_t stop = 0, cell0 = 0;
            for (int k = 0; k < 3; k++) {
                int64_t off = start + step * k;
                uint8_t cell = (off >= -3 && off <= 3) ? c[(3 * 7 + 3) * 7 + clip06(off + 3)] : 0;
                if (k == 0) cell0 = cell;
                if (solid[cell] || cell == 0) { hit = 1; first = k; stop = cell; break; }
            }
            if (!hit) stop = cell0;
            col_free[(size_t)i * 2 + col] = (double)(hit ? first : 3) / 3.0;
            col_unknown[(size_t)i * 2 + col] = (uint8_t)(hit && stop == 0);
        }
        for (int k = 0; k < 3; k++) {
            double m = limit;
            for (int j = 0; j < 343; j++) {
                double v = c[j] == (uint8_t)kinds[k] ? grid[j] : limit;
                if (v < m) m = v;
            }
            nearest[(size_t)i * 3 + k] = m / limit;
        }
    }
}
