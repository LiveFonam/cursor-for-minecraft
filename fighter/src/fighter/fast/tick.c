/* The fight tick in C, one call for all arenas. Included by fast.c after the world kernel (kernel.c), whose
   collision, fluid, contact and ray functions it calls per body, and by gpu.cu (FT_GPU) for the device.

   Reading guide. Each function below names the Python function it reproduces. Python computes over whole
   (n, 2) arrays one statement at a time; here each statement block becomes one loop over arenas, in the same
   order, with the same float64 operations in the same order (compiled without contraction or fast math), so
   every value matches bit for bit. Where NumPy draws random numbers the loops stop, and a serial section
   draws them through NumPy's own bit generator and distribution code (libnpyrandom), in NumPy's order.

   Stage 2 (GPU): the body of every parallel loop is an FT_HD function of one arena (`..._body`), which the CPU
   loop calls and a GPU kernel calls with one thread per arena. The serial sections are FT_HD functions too: the
   GPU runs them on one thread, or (the draws of a fixed count) per arena after jumping its stream ahead by the
   draws of the arenas before it. The CPU drivers (the stage functions with the OpenMP loops) are not compiled
   for the GPU, gpu.cu has its own driver with the same order.

   Global tests such as `if mask.any():` are kept wherever skipping work would change a value (a -0.0 can
   become +0.0 when 0.0 is added), and dropped where the per element result is the same either way. */
#include <math.h>
#include <stdbool.h>
#include <string.h>

#include "tick.h"
#include "fast_consts.h"

#define IX(i, s) ((size_t)(i) * 2 + (size_t)(s))

#ifdef FT_GPU
/* glibc's exact sin, cos and hypot on the device (gpu/ft_math.h) */
#define FT_SIN ft_sin
#define FT_COS ft_cos
#define FT_HYPOT ft_hypot
#else
#define FT_SIN sin
#define FT_COS cos
#define FT_HYPOT hypot
#endif

/* np.maximum and np.minimum on float64: NaN wins, and a tie returns the second operand. */
static inline FT_HD double max2(double a, double b) { return (a > b || isnan(a)) ? a : b; }
static inline FT_HD double min2(double a, double b) { return (a < b || isnan(a)) ? a : b; }
static inline FT_HD i64 imax(i64 a, i64 b) { return a > b ? a : b; }
static inline FT_HD i64 imin(i64 a, i64 b) { return a < b ? a : b; }
/* np.clip: minimum(maximum(x, lo), hi). */
static inline FT_HD double clip2(double x, double lo, double hi) { return min2(max2(x, lo), hi); }
/* Python's builtin max(a, b) for floats: the first unless the second is larger. */
static inline FT_HD double pymax(double a, double b) { return b > a ? b : a; }
/* np.remainder(a, 360.0) for the yaw wrap, with an exact short path for -360 < a < 720 */
static inline FT_HD double yaw_mod(double a) {
    if (a > 0.0 && a < 360.0) return a;
    if (a >= 360.0 && a < 720.0) return a - 360.0;
    if (a > -360.0 && a < 0.0) return a + 360.0;
    double mod = fmod(a, 360.0);
    if (mod) {
        if (mod < 0) mod += 360.0;
    } else {
        mod = copysign(0.0, 360.0);
    }
    return mod;
}

/* np.remainder on float64 (npy_divmod's modulus). */
static inline FT_HD double py_mod(double a, double b) {
    double mod = fmod(a, b);
    if (!b) return mod;
    if (mod) {
        if ((b < 0) != (mod < 0)) mod += b;
    } else {
        mod = copysign(0.0, b);
    }
    return mod;
}
#define DEG2RAD (3.141592653589793 / 180.0)

static inline FT_HD const i64 *act_of(const FS *f, size_t k) { return f->act + k * (size_t)f->act_width; }

/* ------------------------------------------------------------------ random draws, NumPy's order */

#ifdef FT_GPU
typedef ft_binomial_t binomial_t;
static inline FT_HD double draw_double(bitgen_t *g) { return ft_pcg64_next_double(g); }
static inline FT_HD i64 draw_binomial(FS *f, binomial_t *bt, i64 n, double p) {
    return (i64)ft_random_binomial(f->rng, p, (int64_t)n, bt);
}
#define FT_BOUNDED(g, off, rng) ft_random_bounded_uint64(g, off, rng, 0, 0)
#define FT_BOUNDED_FILL(g, off, rng, cnt, out) ft_random_bounded_uint64_fill(g, off, rng, (int64_t)(cnt), 0, out)
#define FT_UNIFORM_FILL(g, cnt, out) ft_random_standard_uniform_fill(g, cnt, out)
#else
static inline double draw_double(bitgen_t *g) { return g->next_double(g->state); }
static inline i64 draw_binomial(FS *f, binomial_t *bt, i64 n, double p) {
    return (i64)random_binomial(f->rng, p, (int64_t)n, bt);
}
#define FT_BOUNDED(g, off, rng) random_bounded_uint64(g, off, rng, 0, false)
#define FT_BOUNDED_FILL(g, off, rng, cnt, out) random_bounded_uint64_fill(g, off, rng, (npy_intp)(cnt), false, out)
#define FT_UNIFORM_FILL(g, cnt, out) random_standard_uniform_fill(g, cnt, out)
#endif

/* ------------------------------------------------------------------ small shared pieces */

static inline FT_HD double body_height(const FS *f, size_t k) { return f->sneak[k] ? C_SNEAK_HEIGHT : C_PLAYER_HEIGHT; }
static inline FT_HD double body_eye(const FS *f, size_t k) { return f->sneak[k] ? C_SNEAK_EYE : C_EYE_HEIGHT; }

/* The sines and cosines of every body's yaw and pitch, as np.sin(np.radians(yaw)) and so on. (The GPU driver
   always has them from the turn stage, so trig_ok is 1 there.) */
static FT_HD void ensure_trig(FS *f) {
    if (f->trig_ok) return;
    int n = f->n, par = f->threads_ok;
    (void)par;
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) {
        for (int s = 0; s < 2; s++) {
            size_t k = IX(i, s);
            double y = f->yaw[k] * DEG2RAD, p = f->pitch[k] * DEG2RAD;
            f->sin_yaw[k] = FT_SIN(y);
            f->cos_yaw[k] = FT_COS(y);
            f->sin_pitch[k] = FT_SIN(p);
            f->cos_pitch[k] = FT_COS(p);
        }
    }
    f->trig_ok = 1;
}

/* sim.look_vectors for one body (ensure_trig first) */
static inline FT_HD void look_of(const FS *f, size_t k, double *out) {
    double cp = f->cos_pitch[k];
    out[0] = -f->sin_yaw[k] * cp;
    out[1] = -f->sin_pitch[k];
    out[2] = f->cos_yaw[k] * cp;
}

/* sim.ray_box_entry / combat._ray_entry for one ray against one box. Returns reached, writes entry. */
static inline FT_HD int ray_entry(const double *o, const double *dir, const double *lo, const double *hi,
                                  double reach, double *entry) {
    double near = 0, far = 0;
    for (int c = 0; c < 3; c++) {
        double d = fabs(dir[c]) < 1e-9 ? 1e-9 : dir[c];
        double t1 = (lo[c] - o[c]) / d;
        double t2 = (hi[c] - o[c]) / d;
        double mn = min2(t1, t2), mx = max2(t1, t2);
        if (c == 0) { near = mn; far = mx; }
        else { near = max2(near, mn); far = min2(far, mx); }
    }
    double e = max2(near, 0.0);
    *entry = e;
    return (far >= e) && (e <= reach);
}

/* ------------------------------------------------------------------ world access (kernel.c) */

static inline FT_HD const Arena *arena_of(const FS *f, int i) { return (const Arena *)f->arenas[i]; }

static FT_HD void w_fluid(const FS *f, int i, const double *pos, double w, double h, double eye, int model,
                          uint8_t *flags, double *depth, double *flow, int32_t *count) {
    void *one[1] = {f->arenas[i]};
    uint8_t m = (uint8_t)model;
    fluid_box_many(one, 1, 1, pos, &w, &h, &eye, flags, depth, flow, count, model >= 0 ? &m : NULL);
}
static FT_HD uint8_t w_contact(const FS *f, int i, const double *pos, double w, double h) {
    void *one[1] = {f->arenas[i]};
    uint8_t flags = 0;
    contact_many(one, 1, 1, pos, &w, &h, &flags);
    return flags;
}
static FT_HD void w_collide(const FS *f, int i, const double *pos, const double *delta, double w, double h,
                            int was_ground, double step, int model, double *out, uint8_t *contact, uint8_t *ground) {
    const Arena *a = arena_of(f, i);
    collide_model(a, model >= 0 ? model : a->client_model, pos, w, h, delta, was_ground, step, out, contact, ground);
}

/* the client model code of a body for world calls, or -1 for the arena's own model */
static inline FT_HD int body_model(const FS *f, size_t k) { return f->model_codes ? (int)f->model_codes[k] : -1; }

/* ================================================================== stages */

/* Sim._turn, then Sim._press_sneak and Sim._switch_weapons, for one arena (they touch different arrays). The
   sines and cosines of the new angles are worked out in the same pass. */
static inline FT_HD void turn_body(FS *f, int i, int do_turn, double rot) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        const i64 *a = act_of(f, k);
        if (do_turn) {
            double ys, ps;
            if (f->turn_tick) {
                /* the human profile's capped turn of this tick (human.py), set per decision by Python */
                ys = f->turn_tick[2 * k];
                ps = f->turn_tick[2 * k + 1];
            } else {
                ys = SIM_YAW_STEP[a[A_YAW]] / rot;
                ps = SIM_PITCH_STEP[a[A_PITCH]] / rot;
            }
            double y = f->yaw[k] + ys;
            f->yaw[k] = yaw_mod(y + 180.0) - 180.0;
            f->pitch[k] = clip2(f->pitch[k] + ps, -90.0, 90.0);
        }
        double yr = f->yaw[k] * DEG2RAD, pr = f->pitch[k] * DEG2RAD;
#ifdef FT_GPU
        /* the device keeps the sines and cosines from tick to tick (the C kernel works them out for every tick): an
           angle with the same bits as the last one keeps them, since they are a pure function of those bits */
        f64 *src = f->trig_src + 2 * k;
        if (ftm_bits(src[0]) != ftm_bits(f->yaw[k])) {
            f->sin_yaw[k] = FT_SIN(yr);
            f->cos_yaw[k] = FT_COS(yr);
            src[0] = f->yaw[k];
        }
        if (ftm_bits(src[1]) != ftm_bits(f->pitch[k])) {
            f->sin_pitch[k] = FT_SIN(pr);
            f->cos_pitch[k] = FT_COS(pr);
            src[1] = f->pitch[k];
        }
#else
        f->sin_yaw[k] = FT_SIN(yr);
        f->cos_yaw[k] = FT_COS(yr);
        f->sin_pitch[k] = FT_SIN(pr);
        f->cos_pitch[k] = FT_COS(pr);
#endif
        /* _press_sneak */
        u8 key = a[A_SNEAK] == 1;
        if (key) f->sneak[k] = 1;
        else if (f->sneak_key[k]) f->sneak[k] = 0;
        f->sneak_key[k] = key;
        /* _switch_weapons */
        i64 wanted = WEAPON_CHOICES[a[A_WEAPON]];
        if (wanted >= 0 && wanted != f->weapon[k]) {
            f->weapon[k] = wanted;
            f->attack_ticks[k] = 0.0;
            f->draw_ticks[k] = 0;
            f->load_ticks[k] = 0;
            f->shield_ticks[k] = 0;
            f->load_wait[k] = 0;
        }
    }
}

#ifndef FT_GPU
/* Sim._turn without lock aim (a pressed lock aim hands the stage to Python) */
static int turn_needs_python(const FS *f) {
    for (size_t k = 0; k < (size_t)f->n * 2; k++)
        if (act_of(f, k)[A_LOCK_AIM] == 1) return 1;
    return 0;
}

static void stage_turn(FS *f, int do_turn) {
    int n = f->n, par = f->threads_ok;
    double rot = (double)f->rot_ticks;
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) turn_body(f, i, do_turn, rot);
    f->trig_ok = 1;
}

/* Sim._press_sneak */
static void stage_sneak(FS *f) {
    int n = f->n, par = f->threads_ok;
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) {
        for (int s = 0; s < 2; s++) {
            size_t k = IX(i, s);
            u8 key = act_of(f, k)[A_SNEAK] == 1;
            if (key) f->sneak[k] = 1;
            else if (f->sneak_key[k]) f->sneak[k] = 0;
            f->sneak_key[k] = key;
        }
    }
}

/* Sim._switch_weapons */
static void stage_switch(FS *f) {
    int n = f->n, par = f->threads_ok;
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) {
        for (int s = 0; s < 2; s++) {
            size_t k = IX(i, s);
            i64 wanted = WEAPON_CHOICES[act_of(f, k)[A_WEAPON]];
            if (wanted >= 0 && wanted != f->weapon[k]) {
                f->weapon[k] = wanted;
                f->attack_ticks[k] = 0.0;
                f->draw_ticks[k] = 0;
                f->load_ticks[k] = 0;
                f->shield_ticks[k] = 0;
                f->load_wait[k] = 0;
            }
        }
    }
}

/* Sim.no_ranged */
static int no_ranged(const FS *f) {
    if (!f->melee_only) return 0;
    size_t n = (size_t)f->n;
    for (size_t k = 0; k < 2 * n; k++) if (f->ammo[k]) return 0;
    for (size_t k = 0; k < 2 * n; k++) if (f->loaded[k]) return 0;
    for (size_t k = 0; k < 12 * n; k++) if (f->arrow_on[k]) return 0;
    for (size_t k = 0; k < 24 * n; k++) if (f->stuck_on[k]) return 0;
    return 1;
}
#endif

/* whether one arena holds anything ranged (Sim.no_ranged is melee_only and no arena holding any) */
static inline FT_HD int ranged_arena(const FS *f, int i) {
    for (int s = 0; s < 2; s++) if (f->ammo[IX(i, s)] || f->loaded[IX(i, s)]) return 1;
    for (int j = 0; j < 12; j++) if (f->arrow_on[(size_t)i * 12 + j]) return 1;
    for (int j = 0; j < 24; j++) if (f->stuck_on[(size_t)i * 24 + j]) return 1;
    return 0;
}

/* the random spread of one shooter: 6 doubles (random_standard_uniform_fill) */
static inline FT_HD void fire_noise_body(bitgen_t *g, size_t k, double *noise) { FT_UNIFORM_FILL(g, 6, noise + 6 * k); }

/* arrows.fire for the shooters of one arena (fire[k] set), the noise already drawn. speed[k] and crit[k] per body. */
static inline FT_HD void fire_body(FS *f, int i, const u8 *fire, const double *speed, const u8 *crit,
                                   const double *noise) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        if (!fire[k]) continue;
        /* slot: the first free slot, or this seat's oldest arrow when it has 6 out */
        int owned = 0, oldest = 0, free_slot = 0, found_free = 0;
        i64 best = -2;
        for (int j = 0; j < 12; j++) {
            size_t a = (size_t)i * 12 + j;
            int own = f->arrow_on[a] && f->arrow_owner[a] == s;
            i64 age = own ? f->arrow_age[a] : -1;
            if (age > best) { best = age; oldest = j; }
            owned += own;
            if (!f->arrow_on[a] && !found_free) { free_slot = j; found_free = 1; }
        }
        int slot = owned >= C_ARROWS_PER_SIDE ? oldest : free_slot;
        size_t a = (size_t)i * 12 + slot;
        double look[3];
        look_of(f, k, look);
        const double *nz = noise + 6 * k;
        double v[3], carried[3];
        for (int c = 0; c < 3; c++) {
            double spread = C_LAUNCH_SPREAD * (nz[c] - nz[c + 3]);
            v[c] = (look[c] + spread) * speed[k];
            carried[c] = f->last_move[3 * k + c];
        }
        if (f->on_ground[k]) carried[1] = 0.0;
        if (f->weapon[k] != W_BOW) carried[0] = carried[1] = carried[2] = 0.0;
        for (int c = 0; c < 3; c++) v[c] += carried[c];
        double height = body_eye(f, k) - C_SPAWN_BELOW_EYE;
        f->arrow_on[a] = 1;
        f->arrow_pos[3 * a] = f->pos[3 * k];
        f->arrow_pos[3 * a + 1] = f->pos[3 * k + 1] + height;
        f->arrow_pos[3 * a + 2] = f->pos[3 * k + 2];
        for (int c = 0; c < 3; c++) f->arrow_vel[3 * a + c] = v[c];
        f->arrow_owner[a] = s;
        f->arrow_crit[a] = crit[k];
        f->arrow_age[a] = 0;
        f->arrow_bounced[a] = 0;
        f->arrow_pickup[a] = 1;
        i64 kit = f->kit_id[k];
        i64 power = f->t_power[kit], punch = f->t_punch[kit], flame = f->t_flame[kit];
        int bow = f->weapon[k] == W_BOW;
        double bonus = (bow && power > 0) ? C_POWER_DAMAGE_PER_LEVEL * (double)(power + 1) : 0.0;
        f->arrow_damage[a] = C_ARROW_BASE_DAMAGE + bonus;
        f->arrow_punch[a] = punch * bow;
        f->arrow_flame[a] = (flame > 0) && bow;
        f->ev[EV_ARROWS_FIRED][k] += 1.0;
    }
}

#ifndef FT_GPU
/* arrows.fire for the bodies with fire[k] set, one seat after the other, noise drawn in NumPy's order:
   all seat 0 shooters by arena, then all seat 1 shooters. speed[k] and crit[k] per body. */
static void fire_arrows(FS *f, const u8 *fire, const double *speed, const u8 *crit, double *noise) {
    int n = f->n, par = f->threads_ok;
    ensure_trig(f);
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < n; i++) {
            size_t k = IX(i, s);
            if (fire[k]) fire_noise_body(f->rng, k, noise);
        }
    }
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) fire_body(f, i, fire, speed, crit, noise);
}
#endif

/* Sim._use_items, the shield part for one arena. Returns 1 when a shield went up this tick. */
static inline FT_HD int use_shield_body(FS *f, int i, u8 *can_block) {
    int fresh = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        int use = act_of(f, k)[A_USE] == 1;
        int cb = f->weapon[k] <= W_AXE && use && f->shield_disabled[k] == 0 && f->has_shield[k];
        can_block[k] = (u8)cb;
        f->shield_ticks[k] = cb ? f->shield_ticks[k] + 1 : 0;
        if (f->shield_ticks[k] == 1) fresh = 1;
    }
    return fresh;
}

/* the shield raise draws of one arena (sim._raise_rng), in seat order */
static inline FT_HD int use_raise_count(const FS *f, int i) {
    return (f->shield_ticks[IX(i, 0)] == 1) + (f->shield_ticks[IX(i, 1)] == 1);
}
static inline FT_HD void use_raise_arena(FS *f, int i, bitgen_t *g, double chance) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        if (f->shield_ticks[k] != 1) continue;
        double u = draw_double(g);
        f->shield_ready[k] = u < chance ? C_SHIELD_RAISE_TICKS - 1 : C_SHIELD_RAISE_TICKS;
    }
}

/* the end of Sim._use_items when nothing is ranged (no_ranged) */
static inline FT_HD void use_plain_body(FS *f, int i, u8 *in_use, const u8 *can_block) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        u8 use = act_of(f, k)[A_USE] == 1;
        f->load_wait[k] &= use;
        f->use_prev[k] = use;
        in_use[k] = can_block[k];
    }
}

/* the bow release test of one arena. Returns 1 when a bow was released. */
static inline FT_HD int use_bow_body(FS *f, int i, u8 *holding_bow, u8 *released) {
    int any = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        int use = act_of(f, k)[A_USE] == 1;
        holding_bow[k] = f->weapon[k] == W_BOW && f->has_bow[k];
        released[k] = holding_bow[k] && !use && f->draw_ticks[k] >= C_BOW_MIN_DRAW_TICKS && f->ammo[k] > 0;
        if (released[k]) any = 1;
    }
    return any;
}

/* sim.bow_speed for one body, crit = draw >= full */
static inline FT_HD void bow_speed_body(const FS *f, size_t k, double *speed, u8 *crit) {
    double fr = min2((double)f->draw_ticks[k] / C_BOW_FULL_DRAW_TICKS, 1.0);
    speed[k] = C_BOW_MAX_SPEED * min2((fr * fr + 2.0 * fr) / 3.0, 1.0);
    crit[k] = f->draw_ticks[k] >= C_BOW_FULL_DRAW_TICKS;
}

/* whether any body's kit has unbreaking (Combat.wear_bow's `levels.any()`) */
static FT_HD int any_unbreaking(const FS *f) {
    for (size_t k = 0; k < (size_t)f->n * 2; k++) if (f->t_unbreaking[f->kit_id[k]]) return 1;
    return 0;
}

static inline FT_HD void wear_bow_body(FS *f, size_t k, i64 cost) {
    f->bow_left[k] -= cost;
    f->has_bow[k] &= f->bow_left[k] > 0;
}

/* Combat.wear_bow: with any unbreaking level, one binomial per body (bodies that did not shoot draw nothing) */
static FT_HD void wear_bow(FS *f, const u8 *released, int any_level) {
    binomial_t bt;
    memset(&bt, 0, sizeof bt);
    for (size_t k = 0; k < (size_t)f->n * 2; k++) {
        i64 cost = released[k];
        if (any_level) {
            i64 level = f->t_unbreaking[f->kit_id[k]];
            cost = draw_binomial(f, &bt, cost, 1.0 / ((double)level + 1.0));
        }
        wear_bow_body(f, k, cost);
    }
}

/* the bow draw and the crossbow trigger of one arena. Returns 1 when a crossbow fires. */
static inline FT_HD int use_draw_body(FS *f, int i, const u8 *holding_bow, u8 *drawing, u8 *shoot) {
    int any = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        int use = act_of(f, k)[A_USE] == 1;
        drawing[k] = holding_bow[k] && use && f->ammo[k] > 0;
        f->draw_ticks[k] = drawing[k] ? f->draw_ticks[k] + 1 : 0;
        int rising = use && !f->use_prev[k];
        shoot[k] = f->weapon[k] == W_CROSSBOW && rising && f->loaded[k];
        if (shoot[k]) any = 1;
    }
    return any;
}

/* the crossbow state after a shot, one arena */
static inline FT_HD void crossbow_shot_body(FS *f, int i, const u8 *shoot) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        if (!shoot[k]) continue;
        f->loaded[k] = 0;
        f->load_wait[k] = 1;
        f->shot_wait[k] = 1;
        f->reload_delay[k] = C_CROSSBOW_RELOAD_DELAY;
    }
}

/* the end of Sim._use_items: crossbow loading and `in_use`, one arena */
static inline FT_HD void use_end_body(FS *f, int i, u8 *in_use, const u8 *can_block, const u8 *drawing) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        u8 use = act_of(f, k)[A_USE] == 1;
        int holding_crossbow = f->weapon[k] == W_CROSSBOW;
        f->load_wait[k] &= use;
        u8 ready = f->shot_wait[k] && f->reload_delay[k] == 0;
        f->load_wait[k] &= !ready;
        f->shot_wait[k] &= (!ready) & f->load_wait[k];
        int loading = holding_crossbow && use && !f->loaded[k] && !f->load_wait[k] && f->reload_delay[k] == 0 &&
                      f->ammo[k] > 0;
        f->load_ticks[k] = loading ? f->load_ticks[k] + 1 : 0;
        if (f->load_ticks[k] >= C_CROSSBOW_LOAD_TICKS) {
            f->loaded[k] = 1;
            f->load_wait[k] = 1;
            f->load_ticks[k] = 0;
            f->ammo[k] -= 1;
        }
        f->use_prev[k] = use;
        in_use[k] = can_block[k] | drawing[k] | (u8)loading;
    }
}

#ifndef FT_GPU
/* Sim._use_items. Writes the result into in_use[k]. */
static void stage_use(FS *f, u8 *in_use, u8 *tmp, double *dtmp) {
    int n = f->n, par = f->threads_ok;
    size_t nb = (size_t)n * 2;
    double chance = f->shield_fast_raise;
    u8 *can_block = tmp;
    int any_fresh = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : any_fresh)
    for (int i = 0; i < n; i++) any_fresh |= use_shield_body(f, i, can_block);
    if (chance > 0.0 && any_fresh) {
        for (int i = 0; i < n; i++) use_raise_arena(f, i, f->raise_rng, chance);
    }
    if (no_ranged(f)) {
#pragma omp parallel for schedule(static) if (par)
        for (int i = 0; i < n; i++) use_plain_body(f, i, in_use, can_block);
        return;
    }
    u8 *holding_bow = tmp + nb, *released = tmp + 2 * nb, *crit = tmp + 3 * nb, *drawing = tmp + 4 * nb;
    u8 *shoot = tmp + 5 * nb, *crossbow_crit = tmp + 6 * nb;
    double *speed = dtmp, *noise = dtmp + nb;
    int any_released = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : any_released)
    for (int i = 0; i < n; i++) any_released |= use_bow_body(f, i, holding_bow, released);
    if (any_released) {
        /* bow_speed over every body, crit = draw >= full */
        for (size_t k = 0; k < nb; k++) bow_speed_body(f, k, speed, crit);
        fire_arrows(f, released, speed, crit, noise);
        for (size_t k = 0; k < nb; k++) if (released[k]) f->ammo[k] -= 1;
        wear_bow(f, released, any_unbreaking(f));
    }
    int any_shoot = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : any_shoot)
    for (int i = 0; i < n; i++) any_shoot |= use_draw_body(f, i, holding_bow, drawing, shoot);
    if (any_shoot) {
        for (size_t k = 0; k < nb; k++) { speed[k] = C_CROSSBOW_SPEED; crossbow_crit[k] = 1; }
        fire_arrows(f, shoot, speed, crossbow_crit, noise);
        for (int i = 0; i < n; i++) crossbow_shot_body(f, i, shoot);
    }
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) use_end_body(f, i, in_use, can_block, drawing);
}

/* Items.tick when nothing is in use: returns 1 when it did the work, 0 when Python must run Items.tick */
static int stage_items_idle(FS *f) {
    size_t nb = (size_t)f->n * 2;
    for (size_t k = 0; k < nb; k++) if (f->it_input[k] != C_NO_ITEM) return 0;
    for (size_t k = 0; k < nb; k++) if (f->it_dig_input[k]) return 0;
    for (size_t k = 0; k < nb; k++) if (f->it_digging[k]) return 0;
    if (f->items_live) {
        /* Items._flying refreshes _live */
        int live = 0;
        for (size_t k = 0; k < nb && !live; k++) live = f->it_pearl_on[k] || f->it_splash_on[k] || f->it_hook_on[k];
        for (size_t k = 0; k < nb && !live; k++) live = f->it_pearl_cooldown[k] != 0;
        for (size_t i = 0; i < (size_t)f->n && !live; i++) live = f->it_ground_on[i] != 0;
        f->items_live = live;
        if (live) return 0;
    }
    int any_prev = 0;
    for (size_t k = 0; k < nb; k++) if (f->it_prev[k] != C_NO_ITEM) { any_prev = 1; break; }
    if (any_prev) {
        for (size_t k = 0; k < nb; k++) { f->it_prev[k] = C_NO_ITEM; f->it_use_ticks[k] = 0; }
    }
    return 1;
}
#endif

/* ------------------------------------------------------------------ damage */

/* combat.armor_scale */
static inline FT_HD double armor_scale(double damage, double armor, double toughness) {
    double effective = min2(20.0, max2(armor / 5.0, armor - 4.0 * damage / (min2(toughness, 20.0) + 8.0)));
    return damage * (1.0 - effective / 25.0);
}

/* Combat._refresh_armor */
static FT_HD void refresh_armor(FS *f, size_t k) {
    i64 kit = f->kit_id[k];
    double live[4];
    i64 ilive[4];
    for (int p = 0; p < 4; p++) { ilive[p] = f->armor_left[4 * k + p] > 0; live[p] = (double)ilive[p]; }
    const double *pt = f->t_points + 4 * kit, *tt = f->t_tough + 4 * kit, *rt = f->t_resist + 4 * kit,
                 *ft = f->t_fire + 4 * kit;
    f->armor[k] = ((pt[0] * live[0] + pt[1] * live[1]) + pt[2] * live[2]) + pt[3] * live[3];
    f->toughness[k] = ((tt[0] * live[0] + tt[1] * live[1]) + tt[2] * live[2]) + tt[3] * live[3];
    f->kb_resist[k] = ((rt[0] * live[0] + rt[1] * live[1]) + rt[2] * live[2]) + rt[3] * live[3];
    f->fire_levels[k] = ((ft[0] * live[0] + ft[1] * live[1]) + ft[2] * live[2]) + ft[3] * live[3];
    /* _protection_points: integer sums */
    const double *pr = f->t_prot + 24 * kit;
    double prot = 0, fire = 0, blast = 0, proj = 0;
    for (int p = 0; p < 4; p++) {
        if (!ilive[p]) continue;
        prot += pr[p];
        fire += pr[4 + p];
        blast += pr[8 + p];
        proj += pr[12 + p];
    }
    double feather = ilive[3] ? pr[16] : 0.0;
    double *out = f->protection + (size_t)K_NUM * k;
    for (int j = 0; j < K_NUM; j++) out[j] = prot;
    out[K_STARVE] = 0.0;
    out[K_IN_FIRE] += 2.0 * fire;
    out[K_ON_FIRE] += 2.0 * fire;
    out[K_LAVA] += 2.0 * fire;
    out[K_PROJECTILE] += 2.0 * proj;
    out[K_BLAST] += 2.0 * blast;
    out[K_FALL] += C_FEATHER_FALLING_POINTS * feather;
    out[K_PEARL_LANDING] += C_FEATHER_FALLING_POINTS * feather;
}

/* Scratch for one Combat.hurt call over one seat, per arena. */
typedef struct {
    u8 *mask;       /* hurt's mask */
    double *raw;    /* hurt's raw */
    double *dealt;
    u8 *applied;
    u8 *in_window;
    double *reduced;
    double *effective;
    i64 *cost;      /* 4 per arena */
} Hurt;

/* Combat.hurt, up to the armor wear draws */
static inline FT_HD int hurt_pre(FS *f, int i, int victim, int kind, Hurt *h) {
    size_t k = IX(i, victim);
    h->applied[i] = 0;
    h->dealt[i] = 0.0;
    if (!h->mask[i]) return 0;
    if (IS_FIRE[kind] && FT_FLAG(f, effects_live) && f->effect_time[(size_t)E_NUM * k + E_FIRE_RESISTANCE] > 0) return 0;
    double amount = h->raw[i];
    int in_window = f->hurt_timer[k] > 0;
    double effective = in_window ? amount - f->last_damage[k] : amount;
    if (!(effective > 0.0)) return 0;
    h->applied[i] = 1;
    h->in_window[i] = (u8)in_window;
    f->last_damage[k] = amount;
    if (!in_window) f->hurt_timer[k] = C_HURT_TICKS;
    double reduced = effective;
    int need_level = 0;
    if (USES_ARMOR[kind]) {
        reduced = armor_scale(reduced, f->armor[k], f->toughness[k]);
        if (FT_FLAG(f, has_armor)) {
            i64 cost = (i64)max2(floor(effective / 4.0), 1.0);
            for (int p = 0; p < 4; p++) h->cost[4 * (size_t)i + p] = cost;
            need_level = f->t_unbreaking[f->kit_id[k]] > 0;
        }
    }
    h->reduced[i] = reduced;
    h->effective[i] = effective;
    return need_level;
}

/* the armor wear draws of Combat._wear_armor, arenas in order, 4 pieces each */
static FT_HD void hurt_draw(FS *f, int victim, Hurt *h) {
    binomial_t bt;
    memset(&bt, 0, sizeof bt);
    for (int i = 0; i < f->n; i++) {
        if (!h->applied[i]) continue;
        i64 level = f->t_unbreaking[f->kit_id[IX(i, victim)]];
        double keep = 1.0 - 2.0 * (double)level / (5.0 * (double)level + 5.0);
        for (int p = 0; p < 4; p++) h->cost[4 * (size_t)i + p] = draw_binomial(f, &bt, h->cost[4 * (size_t)i + p], keep);
    }
}

/* Combat.hurt from the armor wear on: _wear_armor's write, protection, _take, the hit tick and exhaustion */
static inline FT_HD void hurt_post(FS *f, int i, int victim, int kind, Hurt *h) {
    if (!h->applied[i]) return;
    size_t k = IX(i, victim);
    double reduced = h->reduced[i];
    if (USES_ARMOR[kind] && FT_FLAG(f, has_armor)) {
        int gone = 0;
        for (int p = 0; p < 4; p++) {
            i64 left = f->armor_left[4 * k + p];
            int worn = left > 0;
            i64 after = worn ? imax(left - h->cost[4 * (size_t)i + p], 0) : 0;
            f->armor_left[4 * k + p] = after;
            if (worn && after == 0) gone = 1;
        }
        if (gone) refresh_armor(f, k);
    }
    double points = f->protection[(size_t)K_NUM * k + kind];
    reduced = reduced * (1.0 - min2(points, 20.0) / 25.0);
    /* _take */
    double shield = f->absorption[k];
    double soaked = min2(shield, reduced);
    f->absorption[k] = shield - soaked;
    double removed = min2(reduced - soaked, f->hp[k]);
    f->hp[k] -= removed;
    h->dealt[i] = removed;
    f->last_hit_tick[i] = f->ticks[i];
    if (f->hunger) f->exhaustion[k] += HURT_EXHAUSTION[kind];
}

/* Combat.hurt over all arenas for one seat: mask and raw per arena, dealt per arena out. */
static FT_HD void hurt_batch(FS *f, int victim, int kind, Hurt *h) {
    int n = f->n, par = f->threads_ok;
    int need = 0;
    (void)par;
#pragma omp parallel for schedule(static) if (par) reduction(| : need)
    for (int i = 0; i < n; i++) need |= hurt_pre(f, i, victim, kind, h);
    if (need) hurt_draw(f, victim, h);
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) hurt_post(f, i, victim, kind, h);
}

/* Combat._hurt_many: for each seat with any body in the mask, hurt it and add to environment_damage. */
static FT_HD void hurt_many(FS *f, const u8 *mask2, double amount, int kind, Hurt *h) {
    int n = f->n;
    for (int seat = 0; seat < 2; seat++) {
        int any = 0;
        for (int i = 0; i < n; i++) {
            h->mask[i] = mask2[IX(i, seat)];
            h->raw[i] = amount;
            any |= h->mask[i];
        }
        if (!any) continue;
        hurt_batch(f, seat, kind, h);
        for (int i = 0; i < n; i++) f->env_damage[IX(i, seat)] += h->dealt[i];
    }
}

/* Combat.ignite for one body */
static inline FT_HD void ignite(FS *f, size_t k, i64 ticks) {
    /* Combat.ignite: fire_levels holds the summed burning time modifiers of the pieces worn */
    double scale = min2(max2(1.0 + f->fire_levels[k], 0.0), C_FIRE_BURN_CAP);
    i64 scaled = (i64)ceil((double)ticks * scale);
    f->fire[k] = imax(f->fire[k], scaled);
}

/* movement._impulse */
static inline FT_HD void impulse(double *hx, double *vy, double *hz, int grounded, double strength, double px,
                                 double pz) {
    int on = strength > 0.0;
    double nx = on ? *hx * 0.5 + px * strength : *hx;
    double nz = on ? *hz * 0.5 + pz * strength : *hz;
    double lifted = min2(C_KNOCKBACK_VERTICAL_CAP, *vy * 0.5 + strength);
    double ny = (on && grounded) ? lifted : *vy;
    *hx = nx;
    *vy = ny;
    *hz = nz;
}

/* combat._unit of the attacker to victim offset */
static inline FT_HD void away_unit(const FS *f, int i, int attacker, int victim, double *ux, double *uz) {
    double dx = f->pos[3 * IX(i, victim)] - f->pos[3 * IX(i, attacker)];
    double dz = f->pos[3 * IX(i, victim) + 2] - f->pos[3 * IX(i, attacker) + 2];
    double squared = dx * dx + dz * dz;
    double length = sqrt(max2(squared, 1e-12));
    int valid = squared >= C_DIRECTION_EPSILON;
    *ux = valid ? dx / length : 0.0;
    *uz = valid ? dz / length : 0.0;
}

/* the knockback base: movement._server_base */
static inline FT_HD void server_base(const FS *f, size_t k, double *hx, double *vy, double *hz, int *grounded) {
    const double *v = f->tracks_server ? f->server_vel + 3 * k : f->vel + 3 * k;
    *hx = v[0];
    *vy = v[1];
    *hz = v[2];
    *grounded = f->tracks_server ? f->server_ground[k] : f->on_ground[k];
}

/* movement.take_knockback for a melee hit on one arena (sprint given). With drawn timing (kb not NULL) the
   knockback is only worked out and stored in kb, and land_drawn below delivers it. */
static FT_HD int melee_knockback(FS *f, int i, int victim, double px, double pz, double strength, int sprint,
                                 double level, double *kb) {
    size_t k = IX(i, victim);
    int attacker = 1 - victim;
    size_t ka = IX(i, attacker);
    double keep = 1.0 - f->kb_resist[k];
    double hx, vy, hz;
    int grounded;
    server_base(f, k, &hx, &vy, &hz, &grounded);
    impulse(&hx, &vy, &hz, grounded, strength * keep, px, pz);
    double levels = (double)f->knockback_level[ka] + level;
    double bonus = ((double)sprint * C_SPRINT_KNOCKBACK_BONUS + levels * C_KNOCKBACK_ENCHANT_STRENGTH) * keep;
    if (bonus > 0.0) impulse(&hx, &vy, &hz, grounded, bonus, -f->sin_yaw[ka], f->cos_yaw[ka]);
    if (kb) {
        /* drawn timing: the landing tick is drawn afterwards, in a serial section in NumPy's order */
        kb[0] = hx;
        kb[1] = vy;
        kb[2] = hz;
        return 0;
    }
    int delay = f->delays[victim];
    if (delay > 0) {
        f->pending[3 * k] = hx;
        f->pending[3 * k + 1] = vy;
        f->pending[3 * k + 2] = hz;
        f->pending_ticks[k] = delay + 1;
        return 1;
    }
    f->vel[3 * k] = hx;
    f->vel[3 * k + 1] = vy;
    f->vel[3 * k + 2] = hz;
    return 0;
}

/* movement.blocked_knockback for one arena */
static FT_HD void shield_knockback(FS *f, int i, int victim, double px, double pz) {
    size_t k = IX(i, victim);
    double keep = 1.0 - f->kb_resist[k];
    double hx, vy, hz;
    int grounded;
    server_base(f, k, &hx, &vy, &hz, &grounded);
    impulse(&hx, &vy, &hz, grounded, C_SHIELD_KNOCKBACK * keep, -px, -pz);
    int closed = f->hurt_timer[k] == 0;
    double push = closed ? C_BASE_KNOCKBACK * keep : 0.0;
    impulse(&hx, &vy, &hz, grounded, push, px, pz);
    f->server_vel[3 * k] = hx;
    f->server_vel[3 * k + 1] = vy;
    f->server_vel[3 * k + 2] = hz;
    f->server_ground[k] = (u8)grounded;
}

/* Per body melee values that Combat.melee works out before its attacker loop. */
typedef struct {
    u8 *attack, *lands, *blocked, *breaks, *charged, *sprint_hit, *crit;
    double *raw;
    /* per arena, one attacker at a time */
    u8 *guarded, *hit, *closed, *kb_on, *tool;
    i64 *wear, *wcost;
    double *dealt;
    double *kb;   /* (n, 3) a drawn melee knockback waiting for its landing tick draw */
} Melee;

/* Combat._aim for one body */
static FT_HD int aim_one(const FS *f, int i, int s) {
    size_t k = IX(i, s), o = IX(i, 1 - s);
    double eye[3] = {f->pos[3 * k], f->pos[3 * k + 1], f->pos[3 * k + 2]};
    eye[1] += f->sneak[k] ? C_SNEAK_EYE : C_EYE_HEIGHT;
    double look[3];
    look_of(f, k, look);
    double half = C_PLAYER_WIDTH / 2.0;
    double lo[3] = {f->pos[3 * o] + -half, f->pos[3 * o + 1] + 0.0, f->pos[3 * o + 2] + -half};
    double hi[3] = {f->pos[3 * o] + half, f->pos[3 * o + 1] + C_PLAYER_HEIGHT, f->pos[3 * o + 2] + half};
    if (f->sneak[o]) hi[1] = f->pos[3 * o + 1] + C_SNEAK_HEIGHT;
    double entry;
    int reached = ray_entry(eye, look, lo, hi, C_ATTACK_REACH, &entry);
    if (FT_WORLD(f)) {
        Hit h = ray_block(arena_of(f, i), eye, look, C_ATTACK_REACH, 0);
        double dist = h.hit ? h.t : C_ATTACK_REACH;
        reached = reached && !(h.hit && dist < entry);
    }
    return reached;
}

/* The drawn timing part of movement.take_knockback for one arena of one melee call (one attacker seat): the
   draw of body.timing_rng (NumPy's `timing_rng.random(len(idx))` takes one per knocked back arena, in arena
   order), the landing tick `searchsorted(_landing_cut, u, side="right")`, then the knockback now or as a
   pending one. Returns 1 when one was queued for a later tick. */
static inline FT_HD int land_drawn_arena(FS *f, int i, int victim, const Melee *m, bitgen_t *g) {
    if (!m->kb_on[i]) return 0;
    double u = draw_double(g);
    int delay = 0;
    for (int c = 0; c < N_LANDING_CUT; c++) delay += LANDING_CUT[c] <= u;
    size_t k = IX(i, victim);
    const double *kb = m->kb + 3 * (size_t)i;
    if (delay == 0) {
        f->vel[3 * k] = kb[0];
        f->vel[3 * k + 1] = kb[1];
        f->vel[3 * k + 2] = kb[2];
        return 0;
    }
    f->pending[3 * k] = kb[0];
    f->pending[3 * k + 1] = kb[1];
    f->pending[3 * k + 2] = kb[2];
    f->pending_ticks[k] = delay + 1;
    return 1;
}

/* the drawn landing ticks of one melee call, serially in arena order */
static FT_HD int land_drawn(FS *f, int victim, const Melee *m) {
    int n = f->n, queued = 0;
    for (int i = 0; i < n; i++) queued |= land_drawn_arena(f, i, victim, m, f->timing_rng);
    return queued;
}

/* the attack mask of the melee block of Sim._tick for one arena: the first tick takes the clicks and a pending
   second click, a later tick only the second click. Returns 1 when a body attacks. */
static inline FT_HD int melee_attack_body(FS *f, int i, const u8 *in_use, Melee *m, int first) {
    int any = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        if (first) m->attack[k] = ((act_of(f, k)[A_ATTACK] > 0) || f->second_click[k]) && !in_use[k];
        else m->attack[k] = f->second_click[k] && !in_use[k];
        any |= m->attack[k];
    }
    return any;
}

/* Combat.melee before its attacker loop, one arena: charge, aim, crits, raw damage, blocks and the events */
static inline FT_HD void melee_swing_body(FS *f, int i, Melee *m) {
    double charge2[2], front2[2];
    u8 aim2[2];
    if (!m->attack[IX(i, 0)] && !m->attack[IX(i, 1)]) {
        /* nobody swings here: every event would get +0.0 and nothing else changes */
        for (int s = 0; s < 2; s++) {
            size_t k = IX(i, s);
            m->lands[k] = m->blocked[k] = m->breaks[k] = m->sprint_hit[k] = m->crit[k] = m->charged[k] = 0;
        }
        return;
    }
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        i64 w = f->weapon[k];
        double speed = FT_FLAG(f, uniform_speed) ? f->t_speed0[w] : f->weapon_speed[4 * k + w];
        double period = C_TICKS_PER_SECOND / speed;
        charge2[s] = clip2((f->attack_ticks[k] + 0.5) / period, 0.0, 1.0);
        aim2[s] = m->attack[k] ? (u8)aim_one(f, i, s) : 0;
    }
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s), o = IX(i, 1 - s);
        double gx = f->pos[3 * o] - f->pos[3 * k];
        double gz = f->pos[3 * o + 2] - f->pos[3 * k + 2];
        front2[s] = -f->sin_yaw[k] * gx + f->cos_yaw[k] * gz > 0.0;
    }
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s), o = IX(i, 1 - s);
        double charge = charge2[s];
        double multiplier = 0.2 + 0.8 * charge * charge;
        u8 charged = charge > C_CHARGE_GATE;
        u8 lands = m->attack[k] && aim2[s] && f->hp[o] > 0.0;
        u8 sprint_hit = lands && f->sprinting[k] && charged;
        u8 falling = f->fall[k] > 0.0 && !f->on_ground[k] && !f->no_crit[k];
        u8 crit = lands && charged && falling && !f->sprinting[k];
        i64 w = f->weapon[k];
        double base = f->weapon_damage[4 * k + w];
        if (FT_FLAG(f, effects_live)) base = base + 3.0 * (double)(f->effect_amp[(size_t)E_NUM * k + E_STRENGTH] + 1);
        double raw = base * multiplier * (crit ? C_CRIT_MULTIPLIER : 1.0);
        raw = raw + f->weapon_sharpness[4 * k + w] * charge;
        u8 shield_active = f->shield_ticks[o] >= f->shield_ready[o];
        u8 blocked = lands && shield_active && front2[1 - s];
        u8 breaks = blocked && w == W_AXE;
        m->lands[k] = lands;
        m->charged[k] = charged;
        m->sprint_hit[k] = sprint_hit;
        m->crit[k] = crit;
        m->raw[k] = raw;
        m->blocked[k] = blocked;
        m->breaks[k] = breaks;
        u8 attack = m->attack[k];
        f->ev[EV_SWINGS][k] += (double)attack;
        f->ev[EV_WEAK_SWINGS][k] += (double)(attack && !charged);
        f->ev[EV_HITS][k] += (double)(lands && !blocked);
        f->ev[EV_CRITS][k] += (double)(crit && !blocked);
        f->ev[EV_SPRINT_HITS][k] += (double)(sprint_hit && !blocked);
        f->ev[EV_MELEE_BLOCKED][k] += (double)blocked;
        f->ev[EV_SHIELD_BREAKS][k] += (double)breaks;
    }
    for (int s = 0; s < 2; s++)
        if (m->attack[IX(i, s)]) f->attack_ticks[IX(i, s)] = 0.0;
}

/* bits of the per arena melee results that the attacker loop ORs together */
#define MB_GUARDED 1
#define MB_GUARD_LEVEL 2
#define MB_HIT 4
#define MB_WEAPON_LEVEL 8
#define MB_APPLIED 16
#define MB_QUEUED 32
#define MB_DRAWN 64
#define MB_BURN 128

/* one attacker seat, one arena: axe breaks, then Combat._blocked_hit up to the shield wear draws.
   Returns MB_GUARDED, MB_GUARD_LEVEL and MB_HIT bits. */
static inline FT_HD int melee_guard_body(FS *f, int i, int attacker, Melee *m) {
    int victim = 1 - attacker, bits = 0;
    size_t ka = IX(i, attacker), kv = IX(i, victim);
    if (m->breaks[ka]) {
        f->shield_disabled[kv] = C_SHIELD_DISABLE_TICKS;
        f->shield_ticks[kv] = 0;
        f->followup[ka] = C_FOLLOWUP_TICKS;
    }
    u8 guarded = m->blocked[ka];
    m->guarded[i] = guarded;
    m->hit[i] = m->lands[ka] && !guarded;
    if (m->hit[i]) bits |= MB_HIT;
    if (!guarded) return bits;
    bits |= MB_GUARDED;
    double ux, uz;
    away_unit(f, i, attacker, victim, &ux, &uz);
    if (f->tracks_server) shield_knockback(f, i, victim, ux, uz);
    if (f->hurt_timer[kv] == 0) {
        f->hurt_timer[kv] = C_HURT_TICKS;
        f->last_damage[kv] = 0.0;
    }
    double amount = m->raw[ka];
    m->wear[i] = amount >= C_SHIELD_MIN_DAMAGE ? (i64)(1.0 + floor(amount)) : 0;
    if (f->t_unbreaking[f->kit_id[kv]] > 0) bits |= MB_GUARD_LEVEL;
    return bits;
}

/* the shield wear draws of the guarded arenas, in arena order */
static FT_HD void melee_guard_draws(FS *f, int victim, Melee *m) {
    binomial_t bt;
    memset(&bt, 0, sizeof bt);
    for (int i = 0; i < f->n; i++) {
        if (!m->guarded[i]) continue;
        i64 level = f->t_unbreaking[f->kit_id[IX(i, victim)]];
        m->wear[i] = draw_binomial(f, &bt, m->wear[i], 1.0 / ((double)level + 1.0));
    }
}

/* the shield wear of one guarded arena */
static inline FT_HD void melee_shield_body(FS *f, int i, int victim, const Melee *m) {
    if (!m->guarded[i]) return;
    size_t kv = IX(i, victim);
    f->shield_left[kv] -= m->wear[i];
    if (f->shield_left[kv] <= 0) {
        f->has_shield[kv] = 0;
        f->shield_ticks[kv] = 0;
    }
}

/* Combat._strike for one arena up to the armor wear draws: closed, then Combat.hurt's first part.
   Returns 1 when the armor wear needs draws. */
static inline FT_HD int melee_hurt_body(FS *f, int i, int attacker, int victim, Melee *m, Hurt *h) {
    size_t ka = IX(i, attacker);
    m->closed[i] = f->hurt_timer[IX(i, victim)] == 0;
    h->mask[i] = m->hit[i];
    h->raw[i] = m->raw[ka];
    return hurt_pre(f, i, victim, K_MELEE, h);
}

/* the rest of Combat.hurt, the knockback (kept for the landing tick draw under drawn timing), the sprint
   reset, the attacker slowdown, fire aspect and Combat._wear_weapon up to the draws, one arena.
   Returns MB_WEAPON_LEVEL, MB_APPLIED, MB_QUEUED, MB_DRAWN and MB_BURN bits. */
static inline FT_HD int melee_strike_body(FS *f, int i, int attacker, int victim, Melee *m, Hurt *h) {
    int bits = 0;
    hurt_post(f, i, victim, K_MELEE, h);
    m->tool[i] = 0;
    m->kb_on[i] = 0;
    if (!h->applied[i]) return 0;
    bits |= MB_APPLIED;
    size_t ka = IX(i, attacker), kv = IX(i, victim);
    /* Sim._tick works out `running` before _strike clears the sprint */
    u8 running = m->charged[ka] && (f->sprint_held[ka] || f->sprinting[ka]);
    i64 kit = f->kit_id[ka];
    double level = f->t_knockback[kit];
    if (m->closed[i]) {
        double ux, uz;
        away_unit(f, i, attacker, victim, &ux, &uz);
        double *kb = f->drawn ? m->kb + 3 * (size_t)i : NULL;
        if (melee_knockback(f, i, victim, ux, uz, C_BASE_KNOCKBACK, m->sprint_hit[ka], level, kb)) bits |= MB_QUEUED;
        if (kb) {
            m->kb_on[i] = 1;
            bits |= MB_DRAWN;
        }
    }
    if (m->sprint_hit[ka]) f->sprinting[ka] = 0;
    if (f->seat_vanilla[attacker] && running) {
        f->vel[3 * ka] *= C_ATTACKER_SLOWDOWN;
        f->vel[3 * ka + 2] *= C_ATTACKER_SLOWDOWN;
    }
    i64 aspect = f->t_fire_aspect[kit];
    if (aspect > 0) {
        ignite(f, kv, C_FIRE_ASPECT_TICKS * aspect);
        bits |= MB_BURN;
    }
    /* Combat._wear_weapon, up to the draws */
    i64 held = f->weapon[ka];
    if (held <= W_AXE && f->weapon_left[2 * ka + held] > 0) {
        m->tool[i] = 1;
        m->wcost[i] = held == W_AXE ? 2 : 1;
        if (f->t_unbreaking[kit] > 0) bits |= MB_WEAPON_LEVEL;
    }
    return bits;
}

/* the weapon wear draws of the arenas whose tool wears, in arena order */
static FT_HD void melee_weapon_draws(FS *f, int attacker, Melee *m) {
    binomial_t bt;
    memset(&bt, 0, sizeof bt);
    for (int i = 0; i < f->n; i++) {
        if (!m->tool[i]) continue;
        i64 level = f->t_unbreaking[f->kit_id[IX(i, attacker)]];
        m->wcost[i] = draw_binomial(f, &bt, m->wcost[i], 1.0 / ((double)level + 1.0));
    }
}

/* the weapon wear, attack exhaustion and the damage events of one arena. Returns 1 when a tool broke. */
static inline FT_HD int melee_wear_body(FS *f, int i, int attacker, int victim, Melee *m, Hurt *h) {
    int broke = 0;
    size_t ka = IX(i, attacker), kv = IX(i, victim);
    if (m->tool[i]) {
        i64 held = f->weapon[ka];
        f->weapon_left[2 * ka + held] -= m->wcost[i];
        if (f->weapon_left[2 * ka + held] <= 0) {
            f->weapon_damage[4 * ka + held] = C_FIST_DAMAGE;
            f->weapon_speed[4 * ka + held] = C_FIST_SPEED;
            f->weapon_sharpness[4 * ka + held] = 0.0;
            broke = 1;
        }
    }
    if (h->applied[i] && f->hunger) f->exhaustion[ka] += C_EXHAUST_ATTACK;
    double dealt = h->dealt[i];
    f->ev[EV_DAMAGE_DEALT][ka] += dealt;
    f->ev[EV_DAMAGE_TAKEN][kv] += dealt;
    f->ev[EV_FOLLOWUP_DAMAGE][ka] += dealt * (double)(f->followup[ka] > 0);
    return broke;
}

#ifndef FT_GPU
/* Combat.melee */
static void combat_melee(FS *f, Melee *m, Hurt *h) {
    int n = f->n, par = f->threads_ok;
    int any = 0;
    for (size_t k = 0; k < (size_t)n * 2 && !any; k++) any = m->attack[k];
    if (!any) return;
    if (f->charge_phase) {
        /* Combat.melee's charge phase: one draw of sim._charge_rng per swinging body, arena then seat order */
        for (size_t k = 0; k < (size_t)n * 2; k++) {
            if (!m->attack[k]) continue;
            double u = draw_double(f->charge_rng);
            int shift = -1;
            for (int c = 0; c < N_CHARGE_CUT; c++) shift += CHARGE_CUT[c] <= u;
            f->attack_ticks[k] = max2(f->attack_ticks[k] + (double)shift, 0.0);
        }
    }
    ensure_trig(f);
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) melee_swing_body(f, i, m);
    for (int attacker = 0; attacker < 2; attacker++) {
        int victim = 1 - attacker;
        /* breaks, then Combat._blocked_hit up to the shield wear draws */
        int bits = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : bits)
        for (int i = 0; i < n; i++) bits |= melee_guard_body(f, i, attacker, m);
        if (bits & MB_GUARDED) {
            if (f->tracks_server) f->copy_sliding = 1;
            if (bits & MB_GUARD_LEVEL) melee_guard_draws(f, victim, m);
#pragma omp parallel for schedule(static) if (par)
            for (int i = 0; i < n; i++) melee_shield_body(f, i, victim, m);
        }
        if (!(bits & MB_HIT)) continue;
        /* Combat._strike: closed, then Combat.hurt */
        int need = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : need)
        for (int i = 0; i < n; i++) need |= melee_hurt_body(f, i, attacker, victim, m, h);
        if (need) hurt_draw(f, victim, h);
        int sbits = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : sbits)
        for (int i = 0; i < n; i++) sbits |= melee_strike_body(f, i, attacker, victim, m, h);
        if ((sbits & MB_DRAWN) && land_drawn(f, victim, m)) sbits |= MB_QUEUED;
        if (sbits & MB_QUEUED) f->pending_any = 1;
        if (sbits & MB_BURN) f->burning = 1;
        if (sbits & MB_WEAPON_LEVEL) melee_weapon_draws(f, attacker, m);
        int broke_tool = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : broke_tool)
        for (int i = 0; i < n; i++) broke_tool |= melee_wear_body(f, i, attacker, victim, m, h);
        if (broke_tool) f->uniform_speed = 0;
    }
}

/* the melee block of Sim._tick */
static void stage_melee(FS *f, const u8 *in_use, Melee *m, Hurt *h) {
    int n = f->n;
    size_t nb = (size_t)n * 2;
    if (f->first) {
        for (size_t k = 0; k < nb; k++) {
            i64 clicks = act_of(f, k)[A_ATTACK];
            m->attack[k] = ((clicks > 0) || f->second_click[k]) && !in_use[k];
        }
        combat_melee(f, m, h);
        for (size_t k = 0; k < nb; k++) f->second_click[k] = act_of(f, k)[A_ATTACK] == A_ATTACK_DOUBLE;
        return;
    }
    int any = 0;
    for (size_t k = 0; k < nb && !any; k++) any = f->second_click[k];
    if (!any) return;
    for (size_t k = 0; k < nb; k++) {
        m->attack[k] = f->second_click[k] && !in_use[k];
    }
    combat_melee(f, m, h);
    for (size_t k = 0; k < nb; k++) f->second_click[k] = 0;
}
#endif
