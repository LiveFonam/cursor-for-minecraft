/* fighter.fast on the GPU (stage 2, step B4): the flat arena profile of the fight tick, float64, giving the same
   bytes as the C kernel (fast.c) after every decision.

   One source: this file includes the same tick*.c as fast.c with FT_GPU defined, so every per arena loop body
   (`..._body`) and every serial section is the C kernel's own code, compiled for the device with nvcc -fmad=false
   (no contraction, like gcc -ffp-contract=off), glibc's exact sin, cos and hypot (gpu/ft_math.h) and NumPy's
   PCG64, binomial and bounded integer draws (gpu/ft_pcg64.h, gpu/ft_random.h).

   The driver below replaces ft_run: the same stages in the same order, one kernel per parallel loop (one thread
   per arena), the loop reductions as atomicOr into g_red (read by the next kernels, so no host sync inside a
   decision), the simulator wide flags in device memory (FT_FLAG), the serial sections with a fixed count of
   doubles (shield raise phases, arrow spread, drawn knockback landing ticks) as scan and jump: each arena counts
   its draws, an exclusive scan gives its offset in the shared stream, it jumps there (ft_pcg64_advance) and draws,
   and the stream ends advanced by the total, exactly NumPy's serial order. The draws with rejection (binomials,
   bounded integers) and the rare serial stages (burning, falls, starvation, effects, arrow pickups and strikes)
   run the C kernel's serial functions on one device thread.

   Not covered (the host checks each decision and steps it on the CPU instead): a world, items in use, a pressed
   lock aim, aim delay history, replaced Python functions. */
#define FT_GPU 1
#define FT_HD __device__

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include "ft_pcg64.h"
#include "ft_math.h"
#include "ft_random.h"
#include "tick.h"
#include "ft_world_stub.h"

#include "tick.c"
#include "tick_move.c"
#include "tick_after.c"
#include "tick_arrows.c"
#include "tick_driver.c"

#include "gpu_fields.h"

/* ------------------------------------------------------------------ device state */

__constant__ FS c_fs;
__constant__ Work c_w;

/* loop reductions: R_DEC and R_ERR per decision, the rest cleared at the start of every tick */
enum {
    R_DEC, R_ERR, R_TICK0,
    R_USE = R_TICK0, R_USE2, R_USE3, R_MATK, R_MG0, R_MG1, R_MN0, R_MN1, R_MS0, R_MS1, R_MQ0, R_MQ1, R_MW0, R_MW1,
    R_MV0, R_MV1, R_MV2, R_SLIDE, R_LAND, R_STARVE, R_AR, R_PICK, R_STRIKE, R_COUNT
};
__device__ unsigned g_red[R_COUNT];
__device__ ft_pcg64 g_rng_start[3];

#define TPB 128
#define SCAN_TPB 256

static __device__ __forceinline__ FS *F() { return const_cast<FS *>(&c_fs); }
static __device__ __forceinline__ Work *W() { return const_cast<Work *>(&c_w); }
static __device__ __forceinline__ int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
/* OR bits into a reduction word, one atomic per warp. Every lane of the warp must get here. */
static __device__ __forceinline__ void red_or(int slot, unsigned bits) {
    unsigned v = __reduce_or_sync(0xffffffffu, bits);
    if ((threadIdx.x & 31) == 0 && v) atomicOr(&g_red[slot], v);
}
static __device__ __forceinline__ unsigned R(int slot) { return *(volatile unsigned *)&g_red[slot]; }
static __device__ __forceinline__ bitgen_t *rng_of(int which) {
    return which == 0 ? c_fs.rng : (which == 1 ? c_fs.raise_rng : c_fs.timing_rng);
}

/* ------------------------------------------------------------------ the decision start */

/* events cleared, and the checks that are the same for the whole decision: any unbreaking (Combat.wear_bow), and
   the item state that Items.tick reads (nothing in use, else the decision belongs on the CPU). Run by the first
   tick's turn kernel (it reads and writes none of these). */
static __device__ __forceinline__ unsigned dec_start_arena(FS *f, int i) {
    unsigned bits = 0;
    for (int e = 0; e < 16; e++) {
        f->ev[e][IX(i, 0)] = 0.0;
        f->ev[e][IX(i, 1)] = 0.0;
    }
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        if (f->t_unbreaking[f->kit_id[k]]) bits |= 1;
        if (f->it_input[k] != C_NO_ITEM || f->it_dig_input[k] || f->it_digging[k]) bits |= 2;
        if (f->it_pearl_on[k] || f->it_splash_on[k] || f->it_hook_on[k] || f->it_pearl_cooldown[k] != 0) bits |= 4;
        if (f->it_prev[k] != C_NO_ITEM) bits |= 8;
    }
    if (f->it_ground_on[i]) bits |= 4;
    return bits;
}

/* Items.tick with nothing in use (stage_items_idle). It reads and writes only item arrays that no earlier stage of
   the first tick touches, and does nothing on later ticks, so it runs once at the decision start. */
static __device__ __forceinline__ void dec_items(FS *f, int i) {
    unsigned b = R(R_DEC);
    if (i == 0) {
        int err = (b & 2) != 0;
        if (FT_FLAG(f, items_live)) {
            int live = (b & 4) != 0;
            FT_FLAG(f, items_live) = live;
            if (live) err = 1;
        }
        if (err) atomicOr(&g_red[R_ERR], 1u);
    }
    if ((b & 8) && i < f->n) {
        for (int s = 0; s < 2; s++) {
            f->it_prev[IX(i, s)] = C_NO_ITEM;
            f->it_use_ticks[IX(i, s)] = 0;
        }
    }
}

/* ------------------------------------------------------------------ scan and jump draws */

/* The draws of one serial section with a fixed count per item, in item order. A site gives on() (whether the
   section runs, read from the reductions), items(), count(f, j) and draw(f, j, g), and the stream it uses. */
template <class S>
__global__ void k_sd_sums(int *bsum) {
    if (!S::on()) return;
    FS *f = F();
    int j = blockIdx.x * SCAN_TPB + threadIdx.x;
    int c = j < S::items() ? S::count(f, j) : 0;
    typedef cub::BlockReduce<int, SCAN_TPB> Red;
    __shared__ typename Red::TempStorage t;
    int sum = Red(t).Sum(c);
    if (threadIdx.x == 0) bsum[blockIdx.x] = sum;
}

template <class S>
__global__ void k_sd_top(int *bsum, int nblocks) {
    if (!S::on()) return;
    typedef cub::BlockScan<long long, 1024> Scan;
    __shared__ typename Scan::TempStorage t;
    __shared__ long long carry;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < nblocks; base += 1024) {
        int j = base + threadIdx.x;
        long long v = j < nblocks ? bsum[j] : 0, ex, agg;
        Scan(t).ExclusiveSum(v, ex, agg);
        if (j < nblocks) bsum[j] = (int)(carry + ex);
        __syncthreads();
        if (threadIdx.x == 0) carry += agg;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        bitgen_t *g = rng_of(S::RNG);
        g_rng_start[S::RNG] = *g;
        ft_pcg64_advance(g, (uint64_t)carry);
    }
}

template <class S>
__global__ void k_sd_draw(const int *boff) {
    if (!S::on()) return;
    FS *f = F();
    int j = blockIdx.x * SCAN_TPB + threadIdx.x;
    int c = j < S::items() ? S::count(f, j) : 0;
    typedef cub::BlockScan<int, SCAN_TPB> Scan;
    __shared__ typename Scan::TempStorage t;
    int ex;
    Scan(t).ExclusiveSum(c, ex);
    if (c) {
        bitgen_t g = g_rng_start[S::RNG];
        ft_pcg64_advance(&g, (uint64_t)(boff[blockIdx.x] + ex));
        S::draw(f, j, &g);
    }
}

static __device__ __forceinline__ int use_nr() { return c_fs.melee_only && !(R(R_USE) & 2); }

/* sim._raise_rng: the raise phase of each fresh shield, arenas in order, seats in order */
struct SiteRaise {
    enum { RNG = 1 };
    static __device__ int on() { return c_fs.shield_fast_raise > 0.0 && (R(R_USE) & 1); }
    static __device__ int items() { return c_fs.n; }
    static __device__ int count(FS *f, int j) { return use_raise_count(f, j); }
    static __device__ void draw(FS *f, int j, bitgen_t *g) { use_raise_arena(f, j, g, f->shield_fast_raise); }
};

/* sim.rng: the spread of each shooter, all seat 0 shooters by arena, then all seat 1 shooters */
template <int XBOW>
struct SiteFire {
    enum { RNG = 0 };
    static __device__ int on() { return !use_nr() && (R(XBOW ? R_USE3 : R_USE2) & 1); }
    static __device__ int items() { return 2 * c_fs.n; }
    static __device__ size_t body(int j) {
        int s = j >= c_fs.n, i = j - s * c_fs.n;
        return IX(i, s);
    }
    static __device__ const u8 *mask() {
        size_t nb = (size_t)c_fs.n * 2;
        return c_w.tmp + (XBOW ? 5 * nb : 2 * nb); /* shoot or released, as stage_use lays them out */
    }
    static __device__ int count(FS *f, int j) { return mask()[body(j)] ? 6 : 0; }
    static __device__ void draw(FS *f, int j, bitgen_t *g) { fire_noise_body(g, body(j), c_w.dtmp + (size_t)c_fs.n * 2); }
};

/* body.timing_rng: the landing tick of each drawn melee knockback of one attacker seat, arenas in order */
template <int ATT>
struct SiteLand {
    enum { RNG = 2 };
    static __device__ int on() {
        return (R(R_MATK) & 1) && (R(R_MG0 + ATT) & MB_HIT) && (R(R_MS0 + ATT) & MB_DRAWN);
    }
    static __device__ int items() { return c_fs.n; }
    static __device__ int count(FS *f, int j) { return c_w.m.kb_on[j] ? 1 : 0; }
    static __device__ void draw(FS *f, int j, bitgen_t *g) {
        if (land_drawn_arena(f, j, 1 - ATT, &W()->m, g)) atomicOr(&g_red[R_MQ0 + ATT], 1u);
    }
};

/* ------------------------------------------------------------------ Sim._turn, _press_sneak, _switch_weapons */

__global__ void k_turn(double rot, int dec_first) {
    FS *f = F();
    int i = tid();
    unsigned bits = 0;
    if (i < f->n) {
        if (dec_first) bits = dec_start_arena(f, i);
        turn_body(f, i, 1, rot);
    }
    if (dec_first) red_or(R_DEC, bits);
}

/* ------------------------------------------------------------------ Sim._use_items */

__global__ void k_use_shield(int dec_first) {
    FS *f = F();
    int i = tid();
    if (dec_first) dec_items(f, i);
    unsigned bits = 0;
    if (i < f->n) {
        bits = use_shield_body(f, i, c_w.tmp) ? 1 : 0;
        if (f->melee_only && ranged_arena(f, i)) bits |= 2;
    }
    red_or(R_USE, bits);
}

__global__ void k_use_bow(u8 *in_use) {
    FS *f = F();
    int i = tid();
    size_t nb = (size_t)f->n * 2;
    unsigned bits = 0;
    int nr = use_nr();
    if (i < f->n) {
        if (nr) use_plain_body(f, i, in_use, c_w.tmp);
        else bits = use_bow_body(f, i, c_w.tmp + nb, c_w.tmp + 2 * nb) ? 1 : 0;
    }
    red_or(R_USE2, bits);
}

__global__ void k_bow_speed() {
    FS *f = F();
    int i = tid();
    if (use_nr() || !(R(R_USE2) & 1) || i >= f->n) return;
    size_t nb = (size_t)f->n * 2;
    for (int s = 0; s < 2; s++) bow_speed_body(f, IX(i, s), c_w.dtmp, c_w.tmp + 3 * nb);
}

__global__ void k_fire_bow() {
    FS *f = F();
    int i = tid();
    if (use_nr() || !(R(R_USE2) & 1) || i >= f->n) return;
    size_t nb = (size_t)f->n * 2;
    const u8 *released = c_w.tmp + 2 * nb;
    fire_body(f, i, released, c_w.dtmp, c_w.tmp + 3 * nb, c_w.dtmp + nb);
    for (int s = 0; s < 2; s++) if (released[IX(i, s)]) f->ammo[IX(i, s)] -= 1;
    if (!(R(R_DEC) & 1))
        for (int s = 0; s < 2; s++) wear_bow_body(f, IX(i, s), released[IX(i, s)]);
}

/* Combat.wear_bow when some kit has unbreaking: one binomial per body, in order, on one thread */
__global__ void k_wear_bow1() {
    FS *f = F();
    if (use_nr() || !(R(R_USE2) & 1) || !(R(R_DEC) & 1)) return;
    wear_bow(f, c_w.tmp + 2 * (size_t)f->n * 2, 1);
}

__global__ void k_use_draw() {
    FS *f = F();
    int i = tid();
    size_t nb = (size_t)f->n * 2;
    unsigned bits = 0;
    if (!use_nr() && i < f->n) bits = use_draw_body(f, i, c_w.tmp + nb, c_w.tmp + 4 * nb, c_w.tmp + 5 * nb) ? 1 : 0;
    red_or(R_USE3, bits);
}

__global__ void k_xbow_prep() {
    FS *f = F();
    int i = tid();
    if (use_nr() || !(R(R_USE3) & 1) || i >= f->n) return;
    size_t nb = (size_t)f->n * 2;
    for (int s = 0; s < 2; s++) {
        c_w.dtmp[IX(i, s)] = C_CROSSBOW_SPEED;
        c_w.tmp[6 * nb + IX(i, s)] = 1;
    }
}

__global__ void k_fire_xbow() {
    FS *f = F();
    int i = tid();
    if (use_nr() || !(R(R_USE3) & 1) || i >= f->n) return;
    size_t nb = (size_t)f->n * 2;
    const u8 *shoot = c_w.tmp + 5 * nb;
    fire_body(f, i, shoot, c_w.dtmp, c_w.tmp + 6 * nb, c_w.dtmp + nb);
    crossbow_shot_body(f, i, shoot);
}

__global__ void k_use_end(u8 *in_use) {
    FS *f = F();
    int i = tid();
    if (use_nr() || i >= f->n) return;
    size_t nb = (size_t)f->n * 2;
    use_end_body(f, i, in_use, c_w.tmp, c_w.tmp + 4 * nb);
}

/* ------------------------------------------------------------------ the melee block */

static __device__ __forceinline__ int atk() { return R(R_MATK) & 1; }
static __device__ __forceinline__ int atk_hit(int att) { return atk() && (R(R_MG0 + att) & MB_HIT); }

__global__ void k_melee_attack(const u8 *in_use, int first) {
    FS *f = F();
    int i = tid();
    unsigned bits = 0;
    if (i < f->n) {
        bits = melee_attack_body(f, i, in_use, &W()->m, first) ? 1 : 0;
        if (!first && (f->second_click[IX(i, 0)] || f->second_click[IX(i, 1)])) bits |= 2;
    }
    red_or(R_MATK, bits);
}

__global__ void k_melee_swing() {
    FS *f = F();
    int i = tid();
    if (!atk() || i >= f->n) return;
    melee_swing_body(f, i, &W()->m);
}

__global__ void k_melee_guard(int att) {
    FS *f = F();
    int i = tid();
    if (!atk()) return;
    unsigned bits = i < f->n ? (unsigned)melee_guard_body(f, i, att, &W()->m) : 0u;
    red_or(R_MG0 + att, bits);
}

__global__ void k_melee_guard1(int att) {
    FS *f = F();
    if (!atk()) return;
    unsigned b = R(R_MG0 + att);
    if (!(b & MB_GUARDED)) return;
    if (f->tracks_server) FT_FLAG(f, copy_sliding) = 1;
    if (b & MB_GUARD_LEVEL) melee_guard_draws(f, 1 - att, &W()->m);
}

__global__ void k_melee_shield(int att) {
    FS *f = F();
    int i = tid();
    if (!atk() || !(R(R_MG0 + att) & MB_GUARDED) || i >= f->n) return;
    melee_shield_body(f, i, 1 - att, &W()->m);
}

__global__ void k_melee_hurt(int att) {
    FS *f = F();
    int i = tid();
    if (!atk_hit(att)) return;
    unsigned bits = i < f->n ? (unsigned)melee_hurt_body(f, i, att, 1 - att, &W()->m, &W()->h) : 0u;
    red_or(R_MN0 + att, bits);
}

__global__ void k_melee_hurt1(int att) {
    FS *f = F();
    if (!atk_hit(att) || !R(R_MN0 + att)) return;
    hurt_draw(f, 1 - att, &W()->h);
}

__global__ void k_melee_strike(int att) {
    FS *f = F();
    int i = tid();
    if (!atk_hit(att)) return;
    unsigned bits = i < f->n ? (unsigned)melee_strike_body(f, i, att, 1 - att, &W()->m, &W()->h) : 0u;
    red_or(R_MS0 + att, bits);
}

/* after the landing draws: pending_any, burning, and the weapon wear draws */
__global__ void k_melee_glue1(int att) {
    FS *f = F();
    if (!atk_hit(att)) return;
    unsigned sb = R(R_MS0 + att);
    if ((sb & MB_QUEUED) || R(R_MQ0 + att)) FT_FLAG(f, pending_any) = 1;
    if (sb & MB_BURN) FT_FLAG(f, burning) = 1;
    if (sb & MB_WEAPON_LEVEL) melee_weapon_draws(f, att, &W()->m);
}

__global__ void k_melee_wear(int att) {
    FS *f = F();
    int i = tid();
    if (!atk_hit(att)) return;
    unsigned bits = i < f->n ? (unsigned)melee_wear_body(f, i, att, 1 - att, &W()->m, &W()->h) : 0u;
    red_or(R_MW0 + att, bits);
}

/* ------------------------------------------------------------------ movement.move_bodies */

static __device__ __forceinline__ int jumping() { return FT_FLAG(F(), cooldown_live) || (R(R_MV0) & MV_HELD); }

/* the end of the melee block (the second click, and _uniform_speed after a broken tool, read only by the next
   tick's swing), then move_bodies' prelude */
__global__ void k_melee_end_move_pre(int first) {
    FS *f = F();
    int i = tid();
    if (i == 0 && atk() && (R(R_MW0) | R(R_MW1))) FT_FLAG(f, uniform_speed) = 0;
    unsigned bits = 0;
    if (i < f->n) {
        for (int s = 0; s < 2; s++) {
            size_t k = IX(i, s);
            if (first) f->second_click[k] = act_of(f, k)[A_ATTACK] == A_ATTACK_DOUBLE;
            else if (R(R_MATK) & 2) f->second_click[k] = 0;
        }
        bits = move_pre_body(f, i, &W()->mv);
    }
    red_or(R_MV0, bits);
}

__global__ void k_move_input(const u8 *in_use) {
    FS *f = F();
    int i = tid();
    unsigned bits = 0;
    if (i < f->n)
        bits = move_input_body(f, i, in_use, &W()->mv, FT_FLAG(f, pending_any), jumping(), (R(R_MV0) & MV_SPEED) != 0);
    red_or(R_MV1, bits);
}

__global__ void k_move_jump() {
    FS *f = F();
    int i = tid();
    unsigned bits = 0;
    unsigned b1 = R(R_MV1);
    if (i < f->n) bits = move_jump_body(f, i, &W()->mv, jumping(), (b1 & MV_TAKEOFF) != 0, (b1 & MV_BOOST) != 0, 0);
    red_or(R_MV2, bits);
}

/* the move, then the sliding server copy of Combat._server_tick (it touches only server_vel and reads
   server_ground, which the move leaves alone) */
__global__ void k_move_body() {
    FS *f = F();
    int i = tid();
    if (i == 0) {
        /* move_bodies' flag updates (nothing in this kernel reads them) */
        int jp = jumping();
        if (FT_FLAG(f, pending_any)) FT_FLAG(f, pending_any) = (R(R_MV1) & MV_PENDING) != 0;
        if (jp) FT_FLAG(f, cooldown_live) = (R(R_MV2) & MV_LIVE) != 0;
    }
    int sliding = FT_FLAG(f, copy_sliding);
    unsigned bits = 0;
    if (i < f->n) {
        move_body(f, i, &W()->mv, 0, 0);
        if (sliding) bits = after_slide_body(f, i);
    }
    if (sliding) red_or(R_SLIDE, bits);
}

/* ------------------------------------------------------------------ Combat.after_move */

__global__ void k_after_server() {
    FS *f = F();
    int i = tid();
    if (i == 0 && FT_FLAG(f, copy_sliding)) FT_FLAG(f, copy_sliding) = R(R_SLIDE) != 0;
    size_t nb = (size_t)f->n * 2;
    unsigned bits = 0;
    if (i < f->n) {
        after_server_body(f, i, (R(R_MV2) & MV_JUMPED) != 0, c_w.tmp, c_w.tmp + nb);
        /* the landing test: the burn in between changes neither on_ground nor the fall distance */
        bits = after_landed_body(f, i, c_w.tmp + 2 * nb);
    }
    red_or(R_LAND, bits);
}

/* Combat._burn and Combat._land, on one thread */
__global__ void k_after_burn_land1() {
    FS *f = F();
    size_t nb = (size_t)f->n * 2;
    u8 *tmp = c_w.tmp;
    if (FT_FLAG(f, burning)) burn(f, tmp, tmp + nb, tmp + 3 * nb, &W()->h);
    if (R(R_LAND)) land(f, tmp + 2 * nb, &W()->h);
}

/* the fall reset, Combat._food_tick, and the any tests at the start of Sim._step_arrows (ammo, loaded, arrows
   in flight or in the ground: nothing in after_move changes them) */
__global__ void k_after_food() {
    FS *f = F();
    int i = tid();
    unsigned bits = 0, abits = 0;
    if (i < f->n) {
        after_fall_body(f, i);
        if (f->hunger)
            bits = food_body(f, i, (R(R_MV2) & MV_JUMPED) != 0, f->natural_regen, c_w.tmp + 3 * (size_t)f->n * 2);
        if (ranged_arena(f, i)) abits |= 1;
        for (int j = 0; j < 24; j++) if (f->stuck_on[(size_t)i * 24 + j]) abits |= 2;
        for (int j = 0; j < 12; j++) if (f->arrow_on[(size_t)i * 12 + j]) abits |= 4;
    }
    red_or(R_STARVE, bits);
    red_or(R_AR, abits);
}

/* starvation's hurt and Combat._effects_tick, on one thread */
__global__ void k_after_starve_effects1() {
    FS *f = F();
    u8 *work = c_w.tmp + 3 * (size_t)f->n * 2;
    if (f->hunger && R(R_STARVE)) hurt_many(f, work, 1.0, K_STARVE, &W()->h);
    if (FT_FLAG(f, effects_live)) effects_tick(f, work, &W()->h);
}

/* ------------------------------------------------------------------ Sim._step_arrows */

static __device__ __forceinline__ int ar_nr() { return c_fs.melee_only && !(R(R_AR) & 1); }

__global__ void k_arrows_stuck() {
    FS *f = F();
    int i = tid();
    if (ar_nr() || !(R(R_AR) & 2)) return;
    unsigned bits = i < f->n ? (unsigned)stuck_arena(f, i, &W()->ar) : 0u;
    red_or(R_PICK, bits);
}

__global__ void k_arrows_pick1() {
    FS *f = F();
    if (ar_nr() || !(R(R_AR) & 2) || !R(R_PICK)) return;
    pick_up_all(f, &W()->ar);
}

__global__ void k_arrows_fly() {
    FS *f = F();
    int i = tid();
    if (ar_nr() || !(R(R_AR) & 4)) return;
    unsigned bits = i < f->n ? (unsigned)fly_arena(f, i, 0.0, &W()->ar) : 0u;
    red_or(R_STRIKE, bits);
}

__global__ void k_arrows_strike1() {
    FS *f = F();
    if (ar_nr() || !(R(R_AR) & 4) || !R(R_STRIKE)) return;
    strike_all(f, &W()->ar, &W()->h);
}

/* the arrows' move, Sim._advance_timers, and on the last tick Perception.after_step */
__global__ void k_arrows_end_timers(int last, int count) {
    FS *f = F();
    int i = tid();
    if (i >= f->n) return;
    if (!ar_nr() && (R(R_AR) & 4)) arrows_end_body(f, i, &W()->ar);
    timers_body(f, i);
    if (last) after_step_body(f, i, count);
}

/* ------------------------------------------------------------------ the bench: actions and resets on the device */

/* the physics bench's random actions (bench/common.py draw_actions for the arena): forward 0..2, sprint 0..1,
   attack 0..1, the look heads neutral, everything else 0. A counter based hash of (seed, decision, body), so no host
   work per decision. full writes every head (once), otherwise only the three random ones change. */
__device__ unsigned long long g_bench_base;
__global__ void k_bench_actions(i64 *act, int width, unsigned long long seed, int d, long long yaw0, long long pitch0,
                                int full, int turn) {
    int k = tid();
    if (k >= 2 * c_fs.n) return;
    unsigned long long dd = g_bench_base + (unsigned long long)d;
    unsigned long long x = seed ^ (dd * 0x9E3779B97F4A7C15ull) ^ ((unsigned long long)k * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
    i64 *a = act + (size_t)k * width;
    if (full) {
        for (int h = 0; h < width; h++) a[h] = 0;
        a[A_YAW] = yaw0;
        a[A_PITCH] = pitch0;
    }
    a[A_FORWARD] = (i64)((x & 0xffff) % 3);
    a[A_SPRINT] = (i64)((x >> 16) & 1);
    a[A_ATTACK] = (i64)((x >> 17) & 1);
    if (turn) {
        /* the turning variant: a random yaw and pitch step every decision, so the trig runs every tick */
        a[A_YAW] = (i64)((x >> 20) % N_YAW_STEPS);
        a[A_PITCH] = (i64)((x >> 40) % N_PITCH_STEPS);
    }
}
__global__ void k_bench_advance(int r) { g_bench_base += (unsigned long long)r; }

/* the bench's respawn: an arena with a dead body gets every field of its starting state back (the snapshot) */
struct FieldDev { u8 *live; const u8 *snap; int bytes; };
__global__ void k_bench_reset(const FieldDev *fd, int nf, int period) {
    FS *f = F();
    int i = tid();
    if (i >= f->n) return;
    if (!(f->hp[IX(i, 0)] <= 0.0 || f->hp[IX(i, 1)] <= 0.0)) return;
    size_t from = (size_t)(i % period);
    for (int j = 0; j < nf; j++) {
        size_t off = (size_t)i * fd[j].bytes, src = from * fd[j].bytes;
        for (int b = 0; b < fd[j].bytes; b++) fd[j].live[off + b] = fd[j].snap[src + b];
    }
}

/* ================================================================== host side */

struct Gpu {
    int n, act_width, nkits;
    FS fs;
    Work w;
    void *field[NFIELDS_G];
    size_t field_bytes[NFIELDS_G];
    double *ev;
    FFlags *flags;
    ft_pcg64 *rng;
    u8 *in_use, *scratch;
    double *trig_src;
    i64 *act;        /* actions of the decisions of one run, (D, n, 2, width) */
    int act_cap;     /* decisions that fit */
    i64 **act_ptr;   /* pinned host copies of each decision's action pointer, for c_fs.act */
    void *tables;
    int *bsum;
    int bsum_cap;
    u8 *snap;
    FieldDev *fdev;
    int snap_period; /* arenas kept in the snapshot: arena i restarts from snapshot arena i % snap_period */
    unsigned *red;   /* g_red */
    cudaStream_t st;
    char err[512];
    /* profiling (ftg_profile): an event after every launch, summed per launch name */
    int prof, pidx, nkeys;
    cudaEvent_t pev[160];
    const char *pname[160];
    const char *pkey[96];
    double pms[96];
};

static void mark(Gpu *g, const char *name) {
    if (!g->prof || g->pidx >= 160) return;
    cudaEventRecord(g->pev[g->pidx], g->st);
    g->pname[g->pidx++] = name;
}

static int gpu_fail(Gpu *g, const char *what, cudaError_t e) {
    snprintf(g->err, sizeof g->err, "%s: %s", what, cudaGetErrorString(e));
    return -1;
}
#define CK(call)                                         \
    do {                                                 \
        cudaError_t e_ = (call);                         \
        if (e_ != cudaSuccess) return gpu_fail(g, #call, e_); \
    } while (0)

static int nblk(int n) { return (n + TPB - 1) / TPB; }

/* the scan and jump draws of one site */
template <class S>
static void sd_launch(Gpu *g, int items) {
    int nb = (items + SCAN_TPB - 1) / SCAN_TPB;
    k_sd_sums<S><<<nb, SCAN_TPB, 0, g->st>>>(g->bsum);
    mark(g, "scan_sums");
    k_sd_top<S><<<1, 1024, 0, g->st>>>(g->bsum, nb);
    mark(g, "scan_top");
    k_sd_draw<S><<<nb, SCAN_TPB, 0, g->st>>>(g->bsum);
    mark(g, "scan_draw");
}

/* one tick, the stages of Sim._tick in order (ft_run) */
static void launch_tick(Gpu *g, int tick, int count) {
    int n = g->n, B = nblk(n);
    cudaStream_t st = g->st;
    int first = tick == 0, last = tick == count - 1;
    cudaMemsetAsync(g->red + R_TICK0, 0, sizeof(unsigned) * (R_COUNT - R_TICK0), st);
    mark(g, "memset");
    k_turn<<<B, TPB, 0, st>>>((double)count, first);
    mark(g, "k_turn");
    /* use */
    k_use_shield<<<B, TPB, 0, st>>>(first);
    mark(g, "k_use_shield");
    if (g->fs.shield_fast_raise > 0.0) sd_launch<SiteRaise>(g, n);
    k_use_bow<<<B, TPB, 0, st>>>(g->in_use);
    mark(g, "k_use_bow");
    k_bow_speed<<<B, TPB, 0, st>>>();
    mark(g, "k_bow_speed");
    sd_launch<SiteFire<0>>(g, 2 * n);
    k_fire_bow<<<B, TPB, 0, st>>>();
    mark(g, "k_fire_bow");
    k_wear_bow1<<<1, 1, 0, st>>>();
    mark(g, "k_wear_bow1");
    k_use_draw<<<B, TPB, 0, st>>>();
    mark(g, "k_use_draw");
    k_xbow_prep<<<B, TPB, 0, st>>>();
    mark(g, "k_xbow_prep");
    sd_launch<SiteFire<1>>(g, 2 * n);
    k_fire_xbow<<<B, TPB, 0, st>>>();
    mark(g, "k_fire_xbow");
    k_use_end<<<B, TPB, 0, st>>>(g->in_use);
    mark(g, "k_use_end");
    /* melee */
    k_melee_attack<<<B, TPB, 0, st>>>(g->in_use, first);
    mark(g, "k_melee_attack");
    k_melee_swing<<<B, TPB, 0, st>>>();
    mark(g, "k_melee_swing");
    for (int att = 0; att < 2; att++) {
        k_melee_guard<<<B, TPB, 0, st>>>(att);
        mark(g, "k_melee_guard");
        k_melee_guard1<<<1, 1, 0, st>>>(att);
        mark(g, "k_melee_guard1");
        k_melee_shield<<<B, TPB, 0, st>>>(att);
        mark(g, "k_melee_shield");
        k_melee_hurt<<<B, TPB, 0, st>>>(att);
        mark(g, "k_melee_hurt");
        k_melee_hurt1<<<1, 1, 0, st>>>(att);
        mark(g, "k_melee_hurt1");
        k_melee_strike<<<B, TPB, 0, st>>>(att);
        mark(g, "k_melee_strike");
        if (att == 0) sd_launch<SiteLand<0>>(g, n);
        else sd_launch<SiteLand<1>>(g, n);
        k_melee_glue1<<<1, 1, 0, st>>>(att);
        mark(g, "k_melee_glue1");
        k_melee_wear<<<B, TPB, 0, st>>>(att);
        mark(g, "k_melee_wear");
    }
    k_melee_end_move_pre<<<B, TPB, 0, st>>>(first);
    mark(g, "k_melee_end_move_pre");
    /* move */
    k_move_input<<<B, TPB, 0, st>>>(g->in_use);
    mark(g, "k_move_input");
    k_move_jump<<<B, TPB, 0, st>>>();
    mark(g, "k_move_jump");
    k_move_body<<<B, TPB, 0, st>>>();
    mark(g, "k_move_body");
    /* after move */
    k_after_server<<<B, TPB, 0, st>>>();
    mark(g, "k_after_server");
    k_after_burn_land1<<<1, 1, 0, st>>>();
    mark(g, "k_after_burn_land1");
    k_after_food<<<B, TPB, 0, st>>>();
    mark(g, "k_after_food");
    k_after_starve_effects1<<<1, 1, 0, st>>>();
    mark(g, "k_after_starve_effects1");
    /* arrows, timers */
    k_arrows_stuck<<<B, TPB, 0, st>>>();
    mark(g, "k_arrows_stuck");
    k_arrows_pick1<<<1, 1, 0, st>>>();
    mark(g, "k_arrows_pick1");
    k_arrows_fly<<<B, TPB, 0, st>>>();
    mark(g, "k_arrows_fly");
    k_arrows_strike1<<<1, 1, 0, st>>>();
    mark(g, "k_arrows_strike1");
    k_arrows_end_timers<<<B, TPB, 0, st>>>(last, count);
    mark(g, "k_arrows_end_timers");
}

static void launch_decision(Gpu *g, int count) {
    int B = nblk(g->n);
    cudaMemsetAsync(g->red + R_DEC, 0, sizeof(unsigned), g->st);
    for (int t = 0; t < count; t++) launch_tick(g, t, count);
}

static int set_act(Gpu *g, int slot, i64 *dev_ptr) {
    g->act_ptr[slot] = dev_ptr;
    CK(cudaMemcpyToSymbolAsync(c_fs, &g->act_ptr[slot], sizeof(i64 *), offsetof(FS, act), cudaMemcpyHostToDevice,
                               g->st));
    return 0;
}

extern "C" {

const char *ftg_error(void *h) { return ((Gpu *)h)->err; }
int ftg_nfields(void) { return (int)NFIELDS_G; }

/* n arenas, the action width, cfg as fast._prep's (18 doubles), nkits, and the 12 kit tables of fast._prep in order */
void *ftg_new(int n, int act_width, const double *cfg, int nkits, const void *const *tables) {
    Gpu *g = (Gpu *)calloc(1, sizeof(Gpu));
    if (!g) return NULL;
    /* a host thread waiting for the GPU sleeps instead of spinning a core (it only takes before the first CUDA
       call of the process, later calls return an error that is ignored) */
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    cudaGetLastError();
    g->n = n;
    g->act_width = act_width;
    g->nkits = nkits;
    FS *f = &g->fs;
    memset(f, 0, sizeof *f);
    f->n = n;
    f->threads_ok = 0;
    f->sight_par = 0;
    f->trig_ok = 1; /* the turn stage always fills the sines and cosines first */
    f->arena_half = cfg[0];
    f->ceiling = cfg[1];
    f->has_ceiling = cfg[2] != 0.0;
    f->hunger = cfg[3] != 0.0;
    f->natural_regen = cfg[4] != 0.0;
    f->shield_fast_raise = cfg[5];
    f->melee_only = cfg[6] != 0.0;
    f->world_fluids = cfg[7] != 0.0;
    f->mixed = cfg[8] != 0.0;
    f->all_vanilla = cfg[9] != 0.0;
    f->seat_vanilla[0] = cfg[10] != 0.0;
    f->seat_vanilla[1] = cfg[11] != 0.0;
    f->sprint_restart = cfg[12] != 0.0;
    f->delays[0] = (int)cfg[13];
    f->delays[1] = (int)cfg[14];
    f->tracks_server = cfg[15] != 0.0;
    f->nkits = (int)cfg[16];
    f->drawn = cfg[17] != 0.0;
    f->tracked = cfg[18] != 0.0;
    f->charge_phase = cfg[19] != 0.0; /* gpu_ok keeps these decisions on the CPU */
    f->act_width = act_width;
    f->has_world = 0;
    f->arenas = NULL;
    size_t nb = (size_t)n * 2;
    if (cudaStreamCreateWithFlags(&g->st, cudaStreamNonBlocking) != cudaSuccess) goto bad;
    for (int j = 0; j < (int)NFIELDS_G; j++) {
        size_t bytes = (size_t)FIELDS_G[j].esize * FIELDS_G[j].width * FIELDS_G[j].per * n;
        g->field_bytes[j] = bytes;
        if (cudaMalloc(&g->field[j], bytes) != cudaSuccess) goto bad;
        cudaMemset(g->field[j], 0, bytes);
        /* an optional field (fast.c F_OPT) stays NULL until the host uploads it, as fast.c leaves None */
        *(void **)((char *)f + FIELDS_G[j].off) = FIELDS_G[j].opt ? NULL : g->field[j];
    }
    if (cudaMalloc(&g->ev, 16 * nb * sizeof(double)) != cudaSuccess) goto bad;
    for (int e = 0; e < 16; e++) f->ev[e] = g->ev + e * nb;
    if (cudaMalloc(&g->flags, sizeof(FFlags)) != cudaSuccess) goto bad;
    f->gfl = g->flags;
    if (cudaMalloc(&g->rng, 3 * sizeof(ft_pcg64)) != cudaSuccess) goto bad;
    f->rng = g->rng;
    f->raise_rng = g->rng + 1;
    f->timing_rng = g->rng + 2;
    if (cudaMalloc(&g->trig_src, 2 * nb * sizeof(double)) != cudaSuccess) goto bad;
    cudaMemset(g->trig_src, 0xff, 2 * nb * sizeof(double)); /* a NaN no angle has: every first turn works them out */
    f->trig_src = g->trig_src;
    if (cudaMalloc(&g->in_use, nb) != cudaSuccess) goto bad;
    cudaMemset(g->in_use, 0, nb);
    {
        size_t need = ft_scratch_size(n);
        if (cudaMalloc(&g->scratch, need) != cudaSuccess) goto bad;
        cudaMemset(g->scratch, 0, need);
        f->scratch = g->scratch;
        f->scratch_size = need;
        carve(f, &g->w); /* pointer arithmetic only: the same layout as the C kernel, in device memory */
    }
    {
        /* kit tables, one block */
        size_t k = (size_t)nkits;
        size_t sizes[12] = {k * 8, k * 8, k * 8, k * 8, k * 8, k * 8, 4 * 8, 4 * k * 8, 4 * k * 8, 4 * k * 8,
                            4 * k * 8, 24 * k * 8};
        size_t total = 0;
        for (int t = 0; t < 12; t++) total += sizes[t];
        if (cudaMalloc(&g->tables, total) != cudaSuccess) goto bad;
        char *p = (char *)g->tables;
        const void **slots[12] = {(const void **)&f->t_unbreaking, (const void **)&f->t_knockback,
                                  (const void **)&f->t_fire_aspect, (const void **)&f->t_power,
                                  (const void **)&f->t_punch, (const void **)&f->t_flame,
                                  (const void **)&f->t_speed0, (const void **)&f->t_points,
                                  (const void **)&f->t_tough, (const void **)&f->t_resist,
                                  (const void **)&f->t_fire, (const void **)&f->t_prot};
        for (int t = 0; t < 12; t++) {
            cudaMemcpy(p, tables[t], sizes[t], cudaMemcpyHostToDevice);
            *slots[t] = p;
            p += sizes[t];
        }
    }
    g->bsum_cap = (int)((2 * nb + SCAN_TPB - 1) / SCAN_TPB) + 1;
    if (cudaMalloc(&g->bsum, sizeof(int) * g->bsum_cap) != cudaSuccess) goto bad;
    if (cudaGetSymbolAddress((void **)&g->red, g_red) != cudaSuccess) goto bad;
    cudaMemset(g->red, 0, sizeof(unsigned) * R_COUNT);
    g->act_cap = 0;
    if (cudaMallocHost(&g->act_ptr, sizeof(i64 *) * 4096) != cudaSuccess) goto bad;
    if (cudaDeviceSynchronize() != cudaSuccess) goto bad;
    return g;
bad:
    snprintf(g->err, sizeof g->err, "ftg_new: %s", cudaGetErrorString(cudaGetLastError()));
    return g; /* the caller checks ftg_error */
}

void ftg_free(void *h) {
    Gpu *g = (Gpu *)h;
    if (!g) return;
    cudaDeviceSynchronize();
    for (int j = 0; j < (int)NFIELDS_G; j++) cudaFree(g->field[j]);
    cudaFree(g->ev);
    cudaFree(g->flags);
    cudaFree(g->rng);
    cudaFree(g->in_use);
    cudaFree(g->trig_src);
    cudaFree(g->scratch);
    cudaFree(g->act);
    cudaFree(g->tables);
    cudaFree(g->bsum);
    cudaFree(g->snap);
    cudaFree(g->fdev);
    cudaFreeHost(g->act_ptr);
    cudaStreamDestroy(g->st);
    free(g);
}

long long ftg_field_bytes(void *h, int j) { return (long long)((Gpu *)h)->field_bytes[j]; }

int ftg_put_field(void *h, int j, const void *src) {
    Gpu *g = (Gpu *)h;
    CK(cudaMemcpy(g->field[j], src, g->field_bytes[j], cudaMemcpyHostToDevice));
    *(void **)((char *)&g->fs + FIELDS_G[j].off) = g->field[j]; /* present (push_consts sends it) */
    return 0;
}
/* an optional field the host holds as None: NULL on the device, as fast.c gives the C kernel */
int ftg_clear_field(void *h, int j) {
    Gpu *g = (Gpu *)h;
    if (FIELDS_G[j].opt) *(void **)((char *)&g->fs + FIELDS_G[j].off) = NULL;
    return 0;
}
int ftg_get_field(void *h, int j, void *dst) {
    Gpu *g = (Gpu *)h;
    CK(cudaMemcpy(dst, g->field[j], g->field_bytes[j], cudaMemcpyDeviceToHost));
    return 0;
}
int ftg_put_event(void *h, int e, const double *src) {
    Gpu *g = (Gpu *)h;
    CK(cudaMemcpy(g->ev + (size_t)e * g->n * 2, src, sizeof(double) * g->n * 2, cudaMemcpyHostToDevice));
    return 0;
}
int ftg_get_event(void *h, int e, double *dst) {
    Gpu *g = (Gpu *)h;
    CK(cudaMemcpy(dst, g->ev + (size_t)e * g->n * 2, sizeof(double) * g->n * 2, cudaMemcpyDeviceToHost));
    return 0;
}
int ftg_put_using(void *h, const u8 *src) {
    Gpu *g = (Gpu *)h;
    CK(cudaMemcpy(g->in_use, src, (size_t)g->n * 2, cudaMemcpyHostToDevice));
    return 0;
}
int ftg_get_using(void *h, u8 *dst) {
    Gpu *g = (Gpu *)h;
    CK(cudaMemcpy(dst, g->in_use, (size_t)g->n * 2, cudaMemcpyDeviceToHost));
    return 0;
}
/* the 8 flags in fast.c's FLAGS_PY order */
int ftg_put_flags(void *h, const int *src) {
    Gpu *g = (Gpu *)h;
    CK(cudaMemcpy(g->flags, src, sizeof(FFlags), cudaMemcpyHostToDevice));
    return 0;
}
int ftg_get_flags(void *h, int *dst) {
    Gpu *g = (Gpu *)h;
    CK(cudaMemcpy(dst, g->flags, sizeof(FFlags), cudaMemcpyDeviceToHost));
    return 0;
}
/* a stream as 6 words: state high, state low, inc high, inc low, has_uint32, uinteger */
int ftg_put_rng(void *h, int which, const uint64_t *w6) {
    Gpu *g = (Gpu *)h;
    ft_pcg64 r;
    memset(&r, 0, sizeof r);
    r.state = ((ft_u128)w6[0] << 64) | w6[1];
    r.inc = ((ft_u128)w6[2] << 64) | w6[3];
    r.has_uint32 = (int)w6[4];
    r.uinteger = (uint32_t)w6[5];
    CK(cudaMemcpy(g->rng + which, &r, sizeof r, cudaMemcpyHostToDevice));
    return 0;
}
int ftg_get_rng(void *h, int which, uint64_t *w6) {
    Gpu *g = (Gpu *)h;
    ft_pcg64 r;
    CK(cudaMemcpy(&r, g->rng + which, sizeof r, cudaMemcpyDeviceToHost));
    w6[0] = (uint64_t)(r.state >> 64);
    w6[1] = (uint64_t)r.state;
    w6[2] = (uint64_t)(r.inc >> 64);
    w6[3] = (uint64_t)r.inc;
    w6[4] = (uint64_t)r.has_uint32;
    w6[5] = (uint64_t)r.uinteger;
    return 0;
}

static int ensure_act(Gpu *g, int decisions) {
    if (decisions <= g->act_cap) return 0;
    if (decisions > 4096) {
        snprintf(g->err, sizeof g->err, "at most 4096 decisions a run");
        return -1;
    }
    cudaFree(g->act);
    g->act = NULL;
    CK(cudaMalloc(&g->act, sizeof(i64) * (size_t)decisions * g->n * 2 * g->act_width));
    g->act_cap = decisions;
    return 0;
}

static int push_consts(Gpu *g) {
    CK(cudaMemcpyToSymbolAsync(c_fs, &g->fs, sizeof(FS), 0, cudaMemcpyHostToDevice, g->st));
    CK(cudaMemcpyToSymbolAsync(c_w, &g->w, sizeof(Work), 0, cudaMemcpyHostToDevice, g->st));
    return 0;
}

/* D decisions with the actions given (int64 (D, n, 2, width)) and counts[d] ticks each. Asynchronous: ftg_sync
   waits and reports. */
int ftg_run(void *h, const i64 *acts, int D, const i64 *counts) {
    Gpu *g = (Gpu *)h;
    if (ensure_act(g, D) < 0) return -1;
    size_t per = (size_t)g->n * 2 * g->act_width;
    CK(cudaMemcpyAsync(g->act, acts, sizeof(i64) * per * D, cudaMemcpyHostToDevice, g->st));
    if (push_consts(g) < 0) return -1;
    CK(cudaMemsetAsync(g->red + R_ERR, 0, sizeof(unsigned), g->st));
    for (int d = 0; d < D; d++) {
        if (set_act(g, d, g->act + per * d) < 0) return -1;
        launch_decision(g, (int)counts[d]);
    }
    CK(cudaGetLastError());
    return 0;
}

/* wait for the stream: 0, 1 when a decision found work that belongs on the CPU (items), -1 on a CUDA error */
int ftg_sync(void *h) {
    Gpu *g = (Gpu *)h;
    CK(cudaStreamSynchronize(g->st));
    CK(cudaGetLastError());
    unsigned err = 0;
    CK(cudaMemcpy(&err, g->red + R_ERR, sizeof err, cudaMemcpyDeviceToHost));
    return err ? 1 : 0;
}

/* keep the current state as the bench's respawn snapshot */
int ftg_snapshot(void *h, int period) {
    Gpu *g = (Gpu *)h;
    if (period <= 0 || period > g->n) period = g->n;
    g->snap_period = period;
    size_t total = 0;
    for (int j = 0; j < (int)NFIELDS_G; j++) total += g->field_bytes[j] / g->n * period;
    if (!g->snap) {
        CK(cudaMalloc(&g->snap, total));
        CK(cudaMalloc(&g->fdev, sizeof(FieldDev) * NFIELDS_G));
    }
    FieldDev hd[NFIELDS_G];
    size_t at = 0;
    for (int j = 0; j < (int)NFIELDS_G; j++) {
        size_t part = g->field_bytes[j] / g->n * period;
        CK(cudaMemcpy(g->snap + at, g->field[j], part, cudaMemcpyDeviceToDevice));
        hd[j].live = (u8 *)g->field[j];
        hd[j].snap = g->snap + at;
        hd[j].bytes = (int)(g->field_bytes[j] / g->n);
        at += part;
    }
    CK(cudaMemcpy(g->fdev, hd, sizeof hd, cudaMemcpyHostToDevice));
    return 0;
}

/* The speed bench: D decisions of `count` ticks with the bench's random actions drawn on the device, arenas with
   a dead body respawned from the snapshot every reset_every decisions (0: never). Returns the GPU seconds of the
   run (CUDA events) through *seconds. */
int ftg_bench(void *h, int D, int count, unsigned long long seed, long long yaw0, long long pitch0, int reset_every,
              int turn, double *seconds) {
    Gpu *g = (Gpu *)h;
    if (ensure_act(g, 1) < 0) return -1;
    if (push_consts(g) < 0) return -1;
    if (set_act(g, 0, g->act) < 0) return -1;
    int B = nblk(g->n), B2 = nblk(2 * g->n);
    unsigned long long zero = 0;
    CK(cudaMemcpyToSymbolAsync(g_bench_base, &zero, sizeof zero, 0, cudaMemcpyHostToDevice, g->st));
    k_bench_actions<<<B2, TPB, 0, g->st>>>(g->act, g->act_width, seed, 0, yaw0, pitch0, 1, turn);
    /* one CUDA graph of R decisions (a respawn period), launched until D decisions are done */
    int R = reset_every > 0 ? reset_every : 20;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(g->st, cudaStreamCaptureModeThreadLocal));
    if (reset_every > 0 && g->fdev) k_bench_reset<<<B, TPB, 0, g->st>>>(g->fdev, (int)NFIELDS_G, g->snap_period);
    for (int d = 0; d < R; d++) {
        k_bench_actions<<<B2, TPB, 0, g->st>>>(g->act, g->act_width, seed, d, yaw0, pitch0, 0, turn);
        launch_decision(g, count);
    }
    k_bench_advance<<<1, 1, 0, g->st>>>(R);
    CK(cudaStreamEndCapture(g->st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, g->st));
    int launches = (D + R - 1) / R;
    for (int r = 0; r < launches; r++) CK(cudaGraphLaunch(exec, g->st));
    CK(cudaEventRecord(b, g->st));
    CK(cudaEventSynchronize(b));
    CK(cudaGetLastError());
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    *seconds = ms / 1000.0 * (double)D / (double)(launches * R);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return 0;
}

/* the bench with an event after every launch: per launch name, the milliseconds summed over D decisions, into
   names (newline separated) and ms. Returns the number of names. */
int ftg_profile(void *h, int D, int count, unsigned long long seed, long long yaw0, long long pitch0, char *names,
                int names_len, double *ms) {
    Gpu *g = (Gpu *)h;
    if (ensure_act(g, 1) < 0) return -1;
    if (push_consts(g) < 0) return -1;
    if (set_act(g, 0, g->act) < 0) return -1;
    for (int j = 0; j < 160; j++) CK(cudaEventCreate(&g->pev[j]));
    g->nkeys = 0;
    int B2 = nblk(2 * g->n);
    for (int d = 0; d < D; d++) {
        g->prof = 1;
        g->pidx = 0;
        mark(g, "start");
        k_bench_actions<<<B2, TPB, 0, g->st>>>(g->act, g->act_width, seed, d, yaw0, pitch0, d == 0, 0);
        mark(g, "k_bench_actions");
        launch_decision(g, count);
        g->prof = 0;
        CK(cudaStreamSynchronize(g->st));
        for (int j = 1; j < g->pidx; j++) {
            float t = 0;
            cudaEventElapsedTime(&t, g->pev[j - 1], g->pev[j]);
            int q = 0;
            while (q < g->nkeys && strcmp(g->pkey[q], g->pname[j])) q++;
            if (q == g->nkeys && q < 96) { g->pkey[q] = g->pname[j]; g->pms[q] = 0; g->nkeys++; }
            if (q < 96) g->pms[q] += t;
        }
    }
    for (int j = 0; j < 160; j++) cudaEventDestroy(g->pev[j]);
    int at = 0;
    for (int q = 0; q < g->nkeys; q++) {
        int len = (int)strlen(g->pkey[q]);
        if (at + len + 2 >= names_len) break;
        memcpy(names + at, g->pkey[q], len);
        at += len;
        names[at++] = 10;
        ms[q] = g->pms[q];
    }
    names[at] = 0;
    return g->nkeys;
}

} /* extern "C" */
