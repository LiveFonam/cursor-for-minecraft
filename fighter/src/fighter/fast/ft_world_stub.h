/* The GPU build has no world (the flat arena profile): these stand in for the world kernel's types and the
   functions the shared tick code names. FT_WORLD(f) is 0 there, so every call below is dead code. */
#ifndef FT_WORLD_STUB_H
#define FT_WORLD_STUB_H

typedef struct { int nx, nz; } Base;
typedef struct { int client_model, nitems; const Base *b; } Arena;
typedef struct { int hit, x, y, z, face; double t; } Hit;

static __device__ void fluid_box_many(void **arenas, int n, int seats, const double *pos, const double *width,
                                      const double *height, const double *eye_height, uint8_t *flags, double *depth,
                                      double *flow, int32_t *count, const uint8_t *models) {
    __trap();
}
static __device__ void contact_many(void **arenas, int n, int seats, const double *pos, const double *width,
                                    const double *height, uint8_t *flags) {
    __trap();
}
static __device__ void collide_model(const Arena *a, int model, const double *pos, double w, double h, const double *d,
                                     int was_ground, double step, double *out, uint8_t *contact, uint8_t *ground) {
    __trap();
}
static __device__ Hit ray_block(const Arena *a, const double *o, const double *d, double reach, int mode) {
    __trap();
    Hit h = {0, 0, 0, 0, 0, 0.0};
    return h;
}

#endif
