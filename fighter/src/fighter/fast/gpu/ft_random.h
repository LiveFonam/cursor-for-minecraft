/* NumPy 2.5.5's binomial, bounded integer and uniform fill draws (numpy/random/src/distributions/distributions.c,
   BSD licensed) as FT_HD code over ft_pcg64 (stage 2, step B4), for running the simulator's random draws on the GPU
   in NumPy's exact order with NumPy's exact values.

   API: ft_binomial_t (the fields of binomial_t), ft_random_binomial (with ft_random_binomial_inversion and
   ft_random_binomial_btpe), ft_random_bounded_uint64, ft_random_bounded_uint64_fill, ft_random_standard_uniform_fill.
   The functions are copied statement for statement (same operation order, same integer and double types,
   RAND_INT_TYPE is int64_t, FTR_MIN is NumPy's MIN macro), with bitgen_t replaced by ft_pcg64 (next_double,
   next_uint32 with the has_uint32 buffer, next_uint64) and libm's exp, log, log1p replaced by ft_exp, ft_log,
   ft_log1p (ft_libm2.h, this machine's glibc bit for bit). floor, sqrt, fabs and llabs are exact on both sides.
   NumPy's installed build has no fused multiply adds here (objdump of libnpyrandom.a and _generator*.so shows no
   vfmadd), so compile this without contraction too: gcc -ffp-contract=off, nvcc -fmad=false. The 64 bit Lemire uses
   unsigned __int128, as NumPy does when __SIZEOF_INT128__ is defined. The uint32 buf and bcnt arguments of NumPy's
   32 bit helpers are unused there and left out. One ft_binomial_t is meant to be reused for a whole serial loop, as
   Generator._binomial is: it caches the setup of the last (n, p) for both the inversion and BTPE, exactly as
   binomial_t does. Start it zeroed (has_binomial = 0).

   Verification (WSL, gcc 15.2, NumPy 2.5.5, CUDA 13.3, RTX 4050), NP = <numpy>/random/lib/libnpyrandom.a:
     python random_ref.py random_ref.txt   (NumPy's own Generator.binomial, Generator.integers, RandomState.randint
                                            and Generator.random on one shared PCG64 per stream, with end states)
     gcc -O2 -ffp-contract=off -fno-strict-aliasing -o test_random test_random.c $NP -lm
     ./test_random random_ref.txt [streams] [ops per stream] [seed]
     nvcc -arch=sm_89 -fmad=false -O3 -Xcompiler -fno-strict-aliasing -o test_random_gpu test_random_gpu.cu $NP -lm
     ./test_random_gpu random_ref.txt [streams] [ops per stream] [seed]
   Results, all 0 differ:
     Part 1, NumPy's Python level results, 7 streams: 413971 binomials (n 0..2000 over the p grid with 3 draws per
     case, random n up to 1e7, 300031 BTPE, 107780 inversion, 273196 cache hits), 349113 Lemire and 330134 masked
     bounded values (rng 0, 1, 2..100, 2^32-2, 2^32-1, 2^32, 2^k+-1, large 64 bit, fills of 1 to 1001, rng 1 odd and
     even counts from a buffered has_uint32 state), 51928 uniform values. ft_random.h on the CPU, libnpyrandom.a on
     the CPU and ft_random.h on the GPU: every value and all 7 end states (state, has_uint32, uinteger) equal NumPy's.
     The 9648 single integers() draws repeated through ft_random_bounded_uint64 and random_bounded_uint64: equal.
     Part 2, random streams against libnpyrandom.a, seed 1 (128 x 10000 ops) and seed 2 (256 x 10000 ops), 9.1 M
     values in all (2847028 binomials, 452142 single bounded, 2223211 Lemire fill, 2195828 masked fill, 1390314
     uniform): CPU and GPU values, end states and final binomial caches (every field) equal. GPU also built with
     FT_HD as __device__ only (seed 1): 0 differ. */
#ifndef FT_RANDOM_H
#define FT_RANDOM_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "ft_libm2.h"
#include "ft_pcg64.h"

/* NumPy's MIN macro (distributions.h), under a private name */
#define FTR_MIN(x, y) (((x) < (y)) ? x : y)

typedef struct {
    int has_binomial; /* != 0: following parameters initialized for binomial */
    double psave;
    int64_t nsave;
    double r;
    double q;
    double fm;
    int64_t m;
    double p1;
    double xm;
    double xl;
    double xr;
    double c;
    double laml;
    double lamr;
    double p2;
    double p3;
    double p4;
} ft_binomial_t;

/* ---- uniform ---- */

static inline FT_HD void ft_random_standard_uniform_fill(ft_pcg64 *g, int64_t cnt, double *out) {
    int64_t i;
    for (i = 0; i < cnt; i++) {
        out[i] = ft_pcg64_next_double(g);
    }
}

/* ---- binomial ---- */

static inline FT_HD int64_t ft_random_binomial_btpe(ft_pcg64 *g, int64_t n, double p, ft_binomial_t *binomial) {
    double r, q, fm, p1, xm, xl, xr, c, laml, lamr, p2, p3, p4;
    double a, u, v, s, F, rho, t, A, nrq, x1, x2, f1, f2, z, z2, w, w2, x;
    int64_t m, y, k, i;

    if (!(binomial->has_binomial) || (binomial->nsave != n) || (binomial->psave != p)) {
        /* initialize */
        binomial->nsave = n;
        binomial->psave = p;
        binomial->has_binomial = 1;
        binomial->r = r = FTR_MIN(p, 1.0 - p);
        binomial->q = q = 1.0 - r;
        binomial->fm = fm = n * r + r;
        binomial->m = m = (int64_t)floor(binomial->fm);
        binomial->p1 = p1 = floor(2.195 * sqrt(n * r * q) - 4.6 * q) + 0.5;
        binomial->xm = xm = m + 0.5;
        binomial->xl = xl = xm - p1;
        binomial->xr = xr = xm + p1;
        binomial->c = c = 0.134 + 20.5 / (15.3 + m);
        a = (fm - xl) / (fm - xl * r);
        binomial->laml = laml = a * (1.0 + a / 2.0);
        a = (xr - fm) / (xr * q);
        binomial->lamr = lamr = a * (1.0 + a / 2.0);
        binomial->p2 = p2 = p1 * (1.0 + 2.0 * c);
        binomial->p3 = p3 = p2 + c / laml;
        binomial->p4 = p4 = p3 + c / lamr;
    } else {
        r = binomial->r;
        q = binomial->q;
        fm = binomial->fm;
        m = binomial->m;
        p1 = binomial->p1;
        xm = binomial->xm;
        xl = binomial->xl;
        xr = binomial->xr;
        c = binomial->c;
        laml = binomial->laml;
        lamr = binomial->lamr;
        p2 = binomial->p2;
        p3 = binomial->p3;
        p4 = binomial->p4;
    }

/* sigh ... */
Step10:
    nrq = n * r * q;
    u = ft_pcg64_next_double(g) * p4;
    v = ft_pcg64_next_double(g);
    if (u > p1) goto Step20;
    y = (int64_t)floor(xm - p1 * v + u);
    goto Step60;

Step20:
    if (u > p2) goto Step30;
    x = xl + (u - p1) / c;
    v = v * c + 1.0 - fabs(m - x + 0.5) / p1;
    if (v > 1.0) goto Step10;
    y = (int64_t)floor(x);
    goto Step50;

Step30:
    if (u > p3) goto Step40;
    y = (int64_t)floor(xl + ft_log(v) / laml);
    /* Reject if v==0.0 since previous cast is undefined */
    if ((y < 0) || (v == 0.0)) goto Step10;
    v = v * (u - p2) * laml;
    goto Step50;

Step40:
    y = (int64_t)floor(xr - ft_log(v) / lamr);
    /* Reject if v==0.0 since previous cast is undefined */
    if ((y > n) || (v == 0.0)) goto Step10;
    v = v * (u - p3) * lamr;

Step50:
    k = llabs(y - m);
    if ((k > 20) && (k < ((nrq) / 2.0 - 1))) goto Step52;

    s = r / q;
    a = s * (n + 1);
    F = 1.0;
    if (m < y) {
        for (i = m + 1; i <= y; i++) {
            F *= (a / i - s);
        }
    } else if (m > y) {
        for (i = y + 1; i <= m; i++) {
            F /= (a / i - s);
        }
    }
    if (v > F) goto Step10;
    goto Step60;

Step52:
    rho = (k / (nrq)) * ((k * (k / 3.0 + 0.625) + 0.16666666666666666) / nrq + 0.5);
    t = -k * k / (2 * nrq);
    /* log(0.0) ok here */
    A = ft_log(v);
    if (A < (t - rho)) goto Step60;
    if (A > (t + rho)) goto Step10;

    x1 = (double)y + 1;
    f1 = (double)m + 1;
    z = (double)n + 1 - (double)m;
    w = (double)n - (double)y + 1;
    x2 = x1 * x1;
    f2 = f1 * f1;
    z2 = z * z;
    w2 = w * w;
    /* the third and fourth error terms are subtracted (NumPy's correction of the 1988 paper) */
    if (A > (xm * ft_log(f1 / x1) + (n - m + 0.5) * ft_log(z / w) + (y - m) * ft_log(w * r / (x1 * q)) +
             (13860. - (462. - (132. - (99. - 140. / f2) / f2) / f2) / f2) / f1 / 166320. +
             (13860. - (462. - (132. - (99. - 140. / z2) / z2) / z2) / z2) / z / 166320. -
             (13860. - (462. - (132. - (99. - 140. / x2) / x2) / x2) / x2) / x1 / 166320. -
             (13860. - (462. - (132. - (99. - 140. / w2) / w2) / w2) / w2) / w / 166320.)) {
        goto Step10;
    }

Step60:
    if (p > 0.5) {
        y = n - y;
    }

    return y;
}

static inline FT_HD int64_t ft_random_binomial_inversion(ft_pcg64 *g, int64_t n, double p, ft_binomial_t *binomial) {
    double q, qn, np, px, U;
    int64_t X, bound;

    if (!(binomial->has_binomial) || (binomial->nsave != n) || (binomial->psave != p)) {
        binomial->nsave = n;
        binomial->psave = p;
        binomial->has_binomial = 1;
        binomial->q = q = 1.0 - p;
        binomial->r = qn = ft_exp(n * ft_log1p(-p));
        binomial->c = np = n * p;
        binomial->m = bound = (int64_t)FTR_MIN(n, np + 10.0 * sqrt(np * q + 1));
    } else {
        q = binomial->q;
        qn = binomial->r;
        np = binomial->c;
        bound = binomial->m;
    }
    X = 0;
    px = qn;
    U = ft_pcg64_next_double(g);
    while (U > px) {
        X++;
        if (X > bound) {
            X = 0;
            px = qn;
            U = ft_pcg64_next_double(g);
        } else {
            U -= px;
            px = ((n - X + 1) * p * px) / (X * q);
        }
    }
    return X;
}

static inline FT_HD int64_t ft_random_binomial(ft_pcg64 *g, double p, int64_t n, ft_binomial_t *binomial) {
    double q;

    if ((n == 0LL) || (p == 0.0f)) return 0;

    if (p <= 0.5) {
        if (p * n <= 30.0) {
            return ft_random_binomial_inversion(g, n, p, binomial);
        } else {
            return ft_random_binomial_btpe(g, n, p, binomial);
        }
    } else {
        q = 1.0 - p;
        if (q * n <= 30.0) {
            return n - ft_random_binomial_inversion(g, n, q, binomial);
        } else {
            return n - ft_random_binomial_btpe(g, n, q, binomial);
        }
    }
}

/* ---- bounded integers ---- */

static inline FT_HD uint64_t ftr_gen_mask(uint64_t max) {
    uint64_t mask = max;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;
    return mask;
}

static inline FT_HD uint64_t ftr_bounded_masked_uint64(ft_pcg64 *g, uint64_t rng, uint64_t mask) {
    uint64_t val;
    while ((val = (ft_pcg64_next64(g) & mask)) > rng)
        ;
    return val;
}

static inline FT_HD uint32_t ftr_buffered_bounded_masked_uint32(ft_pcg64 *g, uint32_t rng, uint32_t mask) {
    uint32_t val;
    while ((val = (ft_pcg64_next32(g) & mask)) > rng)
        ;
    return val;
}

/* Lemire's algorithm with the 128 bit product (NumPy's __SIZEOF_INT128__ branch), for rng < 0xFFFFFFFFFFFFFFFF */
static inline FT_HD uint64_t ftr_bounded_lemire_uint64(ft_pcg64 *g, uint64_t rng) {
    const uint64_t rng_excl = rng + 1;
    ft_u128 m;
    uint64_t leftover;

    m = ((ft_u128)ft_pcg64_next64(g)) * rng_excl;
    leftover = (uint64_t)(m & 0xFFFFFFFFFFFFFFFFULL);
    if (leftover < rng_excl) {
        const uint64_t threshold = (UINT64_MAX - rng) % rng_excl;
        while (leftover < threshold) {
            m = ((ft_u128)ft_pcg64_next64(g)) * rng_excl;
            leftover = (uint64_t)(m & 0xFFFFFFFFFFFFFFFFULL);
        }
    }
    return (uint64_t)(m >> 64);
}

/* rng < 0xFFFFFFFF */
static inline FT_HD uint32_t ftr_buffered_bounded_lemire_uint32(ft_pcg64 *g, uint32_t rng) {
    const uint32_t rng_excl = rng + 1;
    uint64_t m;
    uint32_t leftover;

    m = ((uint64_t)ft_pcg64_next32(g)) * rng_excl;
    leftover = (uint32_t)(m & 0xFFFFFFFFUL);
    if (leftover < rng_excl) {
        const uint32_t threshold = (UINT32_MAX - rng) % rng_excl;
        while (leftover < threshold) {
            m = ((uint64_t)ft_pcg64_next32(g)) * rng_excl;
            leftover = (uint32_t)(m & 0xFFFFFFFFUL);
        }
    }
    return (uint32_t)(m >> 32);
}

/* a value in off .. off + rng inclusive (wrapping), as random_bounded_uint64. mask is gen_mask(rng) for the masked
   method (truncated to 32 bits on the 32 bit path, as NumPy's call does) and unused by Lemire */
static inline FT_HD uint64_t ft_random_bounded_uint64(ft_pcg64 *g, uint64_t off, uint64_t rng, uint64_t mask,
                                                      int use_masked) {
    if (rng == 0) {
        return off;
    } else if (rng <= 0xFFFFFFFFUL) {
        /* the 32 bit Lemire method does not handle rng = 0xFFFFFFFF, call next_uint32 directly */
        if (rng == 0xFFFFFFFFUL) {
            return off + (uint64_t)ft_pcg64_next32(g);
        }
        if (use_masked) {
            return off + ftr_buffered_bounded_masked_uint32(g, (uint32_t)rng, (uint32_t)mask);
        } else {
            return off + ftr_buffered_bounded_lemire_uint32(g, (uint32_t)rng);
        }
    } else if (rng == 0xFFFFFFFFFFFFFFFFULL) {
        return off + ft_pcg64_next64(g);
    } else {
        if (use_masked) {
            return off + ftr_bounded_masked_uint64(g, rng, mask);
        } else {
            return off + ftr_bounded_lemire_uint64(g, rng);
        }
    }
}

/* cnt values in off .. off + rng inclusive, as random_bounded_uint64_fill (Generator.integers, RandomState.randint) */
static inline FT_HD void ft_random_bounded_uint64_fill(ft_pcg64 *g, uint64_t off, uint64_t rng, int64_t cnt,
                                                       int use_masked, uint64_t *out) {
    int64_t i;

    if (rng == 0) {
        for (i = 0; i < cnt; i++) {
            out[i] = off;
        }
    } else if (rng <= 0xFFFFFFFFUL) {
        if (rng == 0xFFFFFFFFUL) {
            for (i = 0; i < cnt; i++) {
                out[i] = off + (uint64_t)ft_pcg64_next32(g);
            }
        } else {
            /* NumPy's uint32 buf and bcnt are unused by the 32 bit functions and left out */
            if (use_masked) {
                uint64_t mask = ftr_gen_mask(rng);
                for (i = 0; i < cnt; i++) {
                    out[i] = off + ftr_buffered_bounded_masked_uint32(g, (uint32_t)rng, (uint32_t)mask);
                }
            } else {
                for (i = 0; i < cnt; i++) {
                    out[i] = off + ftr_buffered_bounded_lemire_uint32(g, (uint32_t)rng);
                }
            }
        }
    } else if (rng == 0xFFFFFFFFFFFFFFFFULL) {
        for (i = 0; i < cnt; i++) {
            out[i] = off + ft_pcg64_next64(g);
        }
    } else {
        if (use_masked) {
            uint64_t mask = ftr_gen_mask(rng);
            for (i = 0; i < cnt; i++) {
                out[i] = off + ftr_bounded_masked_uint64(g, rng, mask);
            }
        } else {
            for (i = 0; i < cnt; i++) {
                out[i] = off + ftr_bounded_lemire_uint64(g, rng);
            }
        }
    }
}

#endif
