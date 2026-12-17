/* NumPy's PCG64 bit generator (numpy/random/src/pcg64, MIT licensed) as FT_HD code, for random draws on the GPU in
   NumPy's exact order (stage 2, step B3).

   NumPy's default_rng is PCG64: a 128 bit LCG (multiplier 0x2360ED051FC65DA44385DF649FCCF645, odd increment) whose
   output is XSL RR of the new state. next_double is (next64 >> 11) * 2^-53 (random_standard_uniform), next32 hands
   out the low then the high half of one next64 (the has_uint32 buffer of NumPy's pcg64_state).

   The simulator's random streams are shared by all arenas and drawn arena by arena in a serial order. On the GPU each
   arena counts the draws it needs, an exclusive scan of the counts gives its offset in the stream, and the arena
   jumps there with ft_pcg64_advance (O(log delta)) and draws by itself. The stream ends at state advanced by the
   total. That holds for draws of a fixed count (next_double, next64). Draws with rejection (bounded integers,
   binomials) need a serial pass. */
#ifndef FT_PCG64_H
#define FT_PCG64_H

#include <stdint.h>

#ifndef FT_HD
#ifdef __CUDACC__
#define FT_HD __host__ __device__
#else
#define FT_HD
#endif
#endif

typedef unsigned __int128 ft_u128;

typedef struct {
    ft_u128 state;
    ft_u128 inc;
    int has_uint32;
    uint32_t uinteger;
} ft_pcg64;

#define FT_PCG_MULT ((((ft_u128)0x2360ED051FC65DA4ULL) << 64) | (ft_u128)0x4385DF649FCCF645ULL)

static inline FT_HD uint64_t ft_pcg64_next64(ft_pcg64 *g) {
    g->state = g->state * FT_PCG_MULT + g->inc;
    uint64_t hi = (uint64_t)(g->state >> 64), lo = (uint64_t)g->state;
    unsigned rot = (unsigned)(g->state >> 122);
    uint64_t x = hi ^ lo;
    return (x >> rot) | (x << ((-rot) & 63));
}

static inline FT_HD double ft_pcg64_next_double(ft_pcg64 *g) {
    return (double)(ft_pcg64_next64(g) >> 11) * (1.0 / 9007199254740992.0);
}

static inline FT_HD uint32_t ft_pcg64_next32(ft_pcg64 *g) {
    if (g->has_uint32) {
        g->has_uint32 = 0;
        return g->uinteger;
    }
    uint64_t next = ft_pcg64_next64(g);
    g->has_uint32 = 1;
    g->uinteger = (uint32_t)(next >> 32);
    return (uint32_t)(next & 0xffffffffu);
}

/* Advance the LCG by delta steps (Brown, "Random number generation with arbitrary strides", as pcg_advance_lcg_128).
   Leaves the next32 buffer alone, as NumPy's advance does not touch it either. */
static inline FT_HD void ft_pcg64_advance(ft_pcg64 *g, uint64_t delta) {
    ft_u128 cur_mult = FT_PCG_MULT, cur_plus = g->inc, acc_mult = 1, acc_plus = 0;
    while (delta > 0) {
        if (delta & 1) {
            acc_mult *= cur_mult;
            acc_plus = acc_plus * cur_mult + cur_plus;
        }
        cur_plus = (cur_mult + 1) * cur_plus;
        cur_mult *= cur_mult;
        delta >>= 1;
    }
    g->state = acc_mult * g->state + acc_plus;
}

#endif
