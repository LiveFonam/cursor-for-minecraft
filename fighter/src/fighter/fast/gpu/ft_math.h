/* Exact device math (stage 2, step B2): copies of this machine's glibc 2.43 sin, cos and hypot that give the same
   bits on the CPU and on the GPU.

   NumPy calls glibc's libm, and on this CPU glibc picks __sin_fma and __cos_fma: sysdeps/ieee754/dbl-64/s_sin.c
   (IBM Accurate Mathematical Library, LGPL 2.1 or later, glibc 2.43) compiled by GCC with -mfma -mavx2, where GCC
   fuses a multiply into the add or subtract that is its only use. The functions below are that source with every
   fused pair written as an explicit fma() (found in GCC's GIMPLE dump of ft_math_plain.h, the plain copy, which
   matches libm bit for bit when compiled the way glibc is). fma() rounds once on both a CPU and a GPU, so compiled
   without contraction (gcc -ffp-contract=off, nvcc -fmad=false) these give libm's values on either.
   gpu/sweep_sin.c checks them against libm over many millions of inputs, gpu/sweep_gpu.cu against the GPU.

   hypot is glibc 2.43 sysdeps/ieee754/dbl-64/e_hypot.c without __FP_FAST_FMA (x86_64 has no FMA variant of hypot),
   so it has no fused operations at all.

   Range: sin and cos cover |x| < 105414350 (glibc's own reduce_sincos range), and return NaN above it, where glibc
   uses its big table reduction (__branred). The simulator's angles are below 7. */
#ifndef FT_MATH_H
#define FT_MATH_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef FT_HD
#ifdef __CUDACC__
#define FT_HD __host__ __device__
#else
#define FT_HD
#endif
#endif

#include "ft_sincostab.h"

/* the table once for the CPU and once in GPU global memory (each thread reads its own entry, so not __constant__) */
static const double ftm_tab_host[440] = FT_SINCOSTAB_VALUES;
#ifdef __CUDACC__
__device__ static const double ftm_tab_dev[440] = FT_SINCOSTAB_VALUES;
#endif
#ifdef __CUDA_ARCH__
#define FT_SINCOSTAB ftm_tab_dev
#else
#define FT_SINCOSTAB ftm_tab_host
#endif

#define FTM_S1 (-0x1.5555555555555p-3)
#define FTM_S2 (0x1.1111111110ECEp-7)
#define FTM_S3 (-0x1.A01A019DB08B8p-13)
#define FTM_S4 (0x1.71DE27B9A7ED9p-19)
#define FTM_S5 (-0x1.ADDFFC2FCDF59p-26)
#define FTM_BIG (0x1.8000000000000p45)
#define FTM_HP0 (0x1.921FB54442D18p0)
#define FTM_HP1 (0x1.1A62633145C07p-54)
#define FTM_MP1 (0x1.921FB58000000p0)
#define FTM_MP2 (-0x1.DDE973C000000p-27)
#define FTM_PP3 (-0x1.CB3B398000000p-55)
#define FTM_PP4 (-0x1.d747f23e32ed7p-83)
#define FTM_HPINV (0x1.45F306DC9C883p-1)
#define FTM_TOINT (0x1.8000000000000p52)
#define FTM_SN3 (-1.66666666666664880952546298448555E-01)
#define FTM_SN5 (8.33333214285722277379541354343671E-03)
#define FTM_CS2 (4.99999999999999999999950396842453E-01)
#define FTM_CS4 (-4.16666666666664434524222570944589E-02)
#define FTM_CS6 (1.38888874007937613028114285595617E-03)

static inline FT_HD uint64_t ftm_bits(double x) {
    uint64_t b;
    memcpy(&b, &x, 8);
    return b;
}

/* TAYLOR_SIN(xx, x, dx): t = ((POLYNOMIAL (xx) * x - 0.5 * dx) * xx + dx), x + t */
static inline FT_HD double ftm_taylor_sin(double xx, double x, double dx) {
    double p = fma(fma(fma(fma(xx, FTM_S5, FTM_S4), xx, FTM_S3), xx, FTM_S2), xx, FTM_S1);
    double t = fma(xx, fma(p, x, -(0.5 * dx)), dx);
    return x + t;
}

static inline FT_HD double ftm_do_cos(double x, double dx) {
    if (x < 0) dx = -dx;
    double ux = FTM_BIG + fabs(x);
    x = fabs(x) - (ux - FTM_BIG) + dx;
    double xx = x * x;
    /* s = x + x * xx * (sn3 + xx * sn5) */
    double s = fma(x * xx, fma(xx, FTM_SN5, FTM_SN3), x);
    /* c = xx * (cs2 + xx * (cs4 + xx * cs6)) */
    double c = xx * fma(xx, fma(xx, FTM_CS6, FTM_CS4), FTM_CS2);
    int k = (int)((uint32_t)ftm_bits(ux) << 2);
    double sn = FT_SINCOSTAB[k], ssn = FT_SINCOSTAB[k + 1], cs = FT_SINCOSTAB[k + 2], ccs = FT_SINCOSTAB[k + 3];
    /* cor = (ccs - s * ssn - cs * c) - sn * s */
    double cor = fma(-s, sn, fma(-c, cs, fma(-s, ssn, ccs)));
    return cs + cor;
}

static inline FT_HD double ftm_do_sin(double x, double dx) {
    double xold = x;
    if (fabs(x) < 0.126) return ftm_taylor_sin(x * x, x, dx);
    if (x <= 0) dx = -dx;
    double ux = FTM_BIG + fabs(x);
    x = fabs(x) - (ux - FTM_BIG);
    double xx = x * x;
    /* s = x + (dx + x * xx * (sn3 + xx * sn5)) */
    double s = x + fma(x * xx, fma(xx, FTM_SN5, FTM_SN3), dx);
    /* c = x * dx + xx * (cs2 + xx * (cs4 + xx * cs6)), GCC fuses the first product */
    double c = fma(x, dx, xx * fma(xx, fma(xx, FTM_CS6, FTM_CS4), FTM_CS2));
    int k = (int)((uint32_t)ftm_bits(ux) << 2);
    double sn = FT_SINCOSTAB[k], ssn = FT_SINCOSTAB[k + 1], cs = FT_SINCOSTAB[k + 2], ccs = FT_SINCOSTAB[k + 3];
    /* cor = (ssn + s * ccs - sn * c) + cs * s */
    double cor = fma(s, cs, fma(-c, sn, fma(s, ccs, ssn)));
    return copysign(sn + cor, xold);
}

static inline FT_HD int ftm_reduce_sincos(double x, double *a, double *da) {
    double t = fma(x, FTM_HPINV, FTM_TOINT);
    double xn = t - FTM_TOINT;
    /* y = (x - xn * mp1) - xn * mp2 */
    double y = fma(-xn, FTM_MP2, fma(-xn, FTM_MP1, x));
    int n = (int)((uint32_t)ftm_bits(t) & 3);
    /* t1 = xn * pp3, t2 = y - t1, db = (y - t2) - t1: the product is fused into both of its uses */
    double t2 = fma(-xn, FTM_PP3, y);
    double db = fma(-xn, FTM_PP3, y - t2);
    /* t1 = xn * pp4, b = t2 - t1, db += (t2 - b) - t1 */
    double b = fma(-xn, FTM_PP4, t2);
    db += fma(-xn, FTM_PP4, t2 - b);
    *a = b;
    *da = db;
    return n;
}

static inline FT_HD double ftm_do_sincos(double a, double da, int n) {
    double r = (n & 1) ? ftm_do_cos(a, da) : ftm_do_sin(a, da);
    return (n & 2) ? -r : r;
}

static inline FT_HD double ft_sin(double x) {
    double a, da;
    uint32_t k = 0x7fffffffu & (uint32_t)(ftm_bits(x) >> 32);
    if (k < 0x3e500000u) return x;
    if (k < 0x3feb6000u) return ftm_do_sin(x, 0);
    if (k < 0x400368fdu) return copysign(ftm_do_cos(FTM_HP0 - fabs(x), FTM_HP1), x);
    if (k < 0x419921FBu) {
        int n = ftm_reduce_sincos(x, &a, &da);
        return ftm_do_sincos(a, da, n);
    }
    if (k < 0x7ff00000u) return NAN; /* glibc reduces with __branred here, not copied */
    return x - x;
}

static inline FT_HD double ft_cos(double x) {
    double a, da;
    uint32_t k = 0x7fffffffu & (uint32_t)(ftm_bits(x) >> 32);
    if (k < 0x3e400000u) return 1.0;
    if (k < 0x3feb6000u) return ftm_do_cos(x, 0);
    if (k < 0x400368fdu) {
        double y = FTM_HP0 - fabs(x);
        a = y + FTM_HP1;
        da = (y - a) + FTM_HP1;
        return ftm_do_sin(a, da);
    }
    if (k < 0x419921FBu) {
        int n = ftm_reduce_sincos(x, &a, &da);
        return ftm_do_sincos(a, da, n + 1);
    }
    if (k < 0x7ff00000u) return NAN;
    return x - x;
}

/* glibc 2.43 e_hypot.c, the kernel without __FP_FAST_FMA */
static inline FT_HD double ftm_hypot_kernel(double ax, double ay) {
    double t1, t2;
    double h = sqrt(ax * ax + ay * ay);
    if (h <= 2.0 * ay) {
        double delta = h - ay;
        t1 = ax * (2.0 * delta - ax);
        t2 = (delta - 2.0 * (ax - ay)) * delta;
    } else {
        double delta = h - ax;
        t1 = 2.0 * delta * (ax - 2.0 * ay);
        t2 = (4.0 * delta - ay) * ay + delta * delta;
    }
    h -= (t1 + t2) / (2.0 * h);
    return h;
}

static inline FT_HD double ft_hypot(double x, double y) {
    if (!isfinite(x) || !isfinite(y)) {
        if (isinf(x) || isinf(y)) return INFINITY;
        return x + y;
    }
    x = fabs(x);
    y = fabs(y);
    double ax = x < y ? y : x;
    double ay = x < y ? x : y;
    if (ax > 0x1p+511) {
        if (ay <= ax * 0x1p-54) return ax + ay;
        return ftm_hypot_kernel(ax * 0x1p-600, ay * 0x1p-600) / 0x1p-600;
    }
    if (ay < 0x1p-459) {
        if (ax >= ay / 0x1p-54) return ax + ay;
        return ftm_hypot_kernel(ax / 0x1p-600, ay / 0x1p-600) * 0x1p-600;
    }
    if (ay <= ax * 0x1p-54) return ax + ay;
    return ftm_hypot_kernel(ax, ay);
}

#endif
