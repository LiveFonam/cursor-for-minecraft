/* Exact exp, log and log1p (stage 2, step B4): copies of this machine's glibc 2.43 exp, log and log1p that give the
   same bits on the CPU and on the GPU, for NumPy's binomial (exp(n * log1p(-p)) in the inversion, log in BTPE).

   Sources (LGPL 2.1 or later, fdlibm notice for log1p): glibc 2.43 sysdeps/ieee754/dbl-64/e_exp.c with
   e_exp_data.c, e_log.c with e_log_data.c, s_log1p.c. On x86_64 glibc builds them a second time as
   sysdeps/x86_64/fpu/multiarch/e_exp-fma.c, e_log-fma.c and s_log1p-fma.c with -mfma -mavx2, and the ifunc picks
   that build when the CPU has FMA and AVX2 (ifunc-avx-fma4.h, ifunc-fma.h). This i5-13500H has both, and the sweep
   confirms libm is the FMA build: ft_libm2_plain.h (the plain copy) built with -mfma -mavx2 matches libm on every
   input, built without -mfma (the sse2 variant) it does not. In the FMA build __FP_FAST_FMA is defined, so log
   computes r = fma(z, invc, -1.0) and never reads __log_data.tab2. The functions below are the plain copy with every
   multiply add that GCC 15.2 fuses there (its GIMPLE dump, -fdump-tree-optimized, .FMA/.FMS/.FNMA/.FNMS) written as
   an explicit fma(), so compiled without contraction (gcc -ffp-contract=off, nvcc -fmad=false) they give libm's
   values on either side. Tables: gpu/gen_libm2tab.py writes ft_libm2tab.h from the glibc data files.

   Deviations from glibc: errno and floating point exceptions are not set. A NaN result is built from bits as x86
   makes it (a NaN input comes back quieted, an invalid operation gives the default NaN 0xfff8000000000000), because
   the GPU does not propagate NaN payloads the way SSE does. ft_log follows __ieee754_log, which is log@@GLIBC_2.29
   (what C code built on this machine calls). NumPy's _generator binds the old log@GLIBC_2.2.5 wrapper, which returns
   +NaN (0x7ff8000000000000) instead of -NaN for x < 0 and x = -inf. That is the only difference between the two
   symbols (exp@GLIBC_2.2.5 gives the same values as exp@@GLIBC_2.29), and NumPy's binomial never calls log there.

   Fused sites: the GIMPLE dump of a file that wraps p_exp, p_log and p_log1p (ft_libm2_plain.h) in plain functions,
     gcc -O2 -mfma -mavx2 -frounding-math -c dump_tu.c -fdump-tree-optimized=dump_fma.txt
   shows 45 fused operations (exp 9, log 22, log1p 14), the same without -frounding-math. Each is marked below.

   Verification (WSL, i5-13500H, gcc 15.2, glibc 2.43, CUDA 13.3, RTX 4050), inputs in sweep_libm2_inputs.h
   (8 ranges per function: log spaced magnitudes of both signs, near 0, near 1 for log, near 0 and -1 for log1p,
   subnormals, random bit patterns with NaN and inf, edges +-64 ulps, n * log1p(-p) products for exp, n up to 1e6):
     gcc -O2 -ffp-contract=off -DUSE_FT -o sweep_libm2_ft sweep_libm2.c -lm && ./sweep_libm2_ft 8 [seed]
     nvcc -arch=sm_89 -fmad=false -O3 -o sweep_libm2_gpu sweep_libm2_gpu.cu && ./sweep_libm2_gpu 8 [seed]
   Results, 64 M values per function per run, bit for bit against libm:
     CPU seeds 1 and 2: exp, log, log1p 0 differ (128 M values each). Built -O3 -march=native, seed 3: 0 differ.
     GPU seeds 1 and 2: exp, log, log1p 0 differ (128 M values each). FT_HD as __device__ only, seed 1: 0 differ.
     Which variant libm runs (seed 1): ft_libm2_plain.h built -mfma -mavx2 0 differ, built as the sse2 variant
     41873 differ (exp 23128, log 2801, log1p 15944), so libm runs __exp_fma, __log_fma and __log1p_fma.
     exp@GLIBC_2.2.5 0 differ from ft_exp. log@GLIBC_2.2.5 differs from ft_log only by the NaN sign for x < 0. */
#ifndef FT_LIBM2_H
#define FT_LIBM2_H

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

#include "ft_libm2tab.h"

/* the tables once for the CPU and once in GPU global memory */
static const uint64_t ftl_exptab_host[256] = FT_EXPTAB_VALUES;
static const double ftl_logtab_host[256] = FT_LOGTAB_VALUES;
#ifdef __CUDACC__
__device__ static const uint64_t ftl_exptab_dev[256] = FT_EXPTAB_VALUES;
__device__ static const double ftl_logtab_dev[256] = FT_LOGTAB_VALUES;
#endif
#ifdef __CUDA_ARCH__
#define FTL_EXPTAB ftl_exptab_dev
#define FTL_LOGTAB ftl_logtab_dev
#else
#define FTL_EXPTAB ftl_exptab_host
#define FTL_LOGTAB ftl_logtab_host
#endif

/* e_exp_data.c (N = 128, EXP_POLY_ORDER 5) */
#define FTL_EXP_INVLN2N (0x1.71547652b82fep0 * 128)
#define FTL_EXP_NEGLN2HIN (-0x1.62e42fefa0000p-8)
#define FTL_EXP_NEGLN2LON (-0x1.cf79abc9e3b3ap-47)
#define FTL_EXP_SHIFT (0x1.8p52)
#define FTL_EXP_C2 (0x1.ffffffffffdbdp-2)
#define FTL_EXP_C3 (0x1.555555555543cp-3)
#define FTL_EXP_C4 (0x1.55555cf172b91p-5)
#define FTL_EXP_C5 (0x1.1111167a4d017p-7)
/* e_log_data.c (LOG_TABLE_BITS 7, LOG_POLY_ORDER 6, LOG_POLY1_ORDER 12) */
#define FTL_LOG_LN2HI (0x1.62e42fefa3800p-1)
#define FTL_LOG_LN2LO (0x1.ef35793c76730p-45)
#define FTL_LOG_A0 (-0x1.0000000000001p-1)
#define FTL_LOG_A1 (0x1.555555551305bp-2)
#define FTL_LOG_A2 (-0x1.fffffffeb459p-3)
#define FTL_LOG_A3 (0x1.999b324f10111p-3)
#define FTL_LOG_A4 (-0x1.55575e506c89fp-3)
#define FTL_LOG_B0 (-0x1p-1)
#define FTL_LOG_B1 (0x1.5555555555577p-2)
#define FTL_LOG_B2 (-0x1.ffffffffffdcbp-3)
#define FTL_LOG_B3 (0x1.999999995dd0cp-3)
#define FTL_LOG_B4 (-0x1.55555556745a7p-3)
#define FTL_LOG_B5 (0x1.24924a344de3p-3)
#define FTL_LOG_B6 (-0x1.fffffa4423d65p-4)
#define FTL_LOG_B7 (0x1.c7184282ad6cap-4)
#define FTL_LOG_B8 (-0x1.999eb43b068ffp-4)
#define FTL_LOG_B9 (0x1.78182f7afd085p-4)
#define FTL_LOG_B10 (-0x1.5521375d145cdp-4)
/* s_log1p.c */
#define FTL_L1P_LN2_HI (6.93147180369123816490e-01)
#define FTL_L1P_LN2_LO (1.90821492927058770002e-10)
#define FTL_L1P_TWO54 (1.80143985094819840000e+16)
#define FTL_L1P_LP1 (6.666666666666735130e-01)
#define FTL_L1P_LP2 (3.999999999940941908e-01)
#define FTL_L1P_LP3 (2.857142874366239149e-01)
#define FTL_L1P_LP4 (2.222219843214978396e-01)
#define FTL_L1P_LP5 (1.818357216161805012e-01)
#define FTL_L1P_LP6 (1.531383769920937332e-01)
#define FTL_L1P_LP7 (1.479819860511658591e-01)

static inline FT_HD uint64_t ftl_asuint64(double f) {
    uint64_t i;
    memcpy(&i, &f, 8);
    return i;
}
static inline FT_HD double ftl_asdouble(uint64_t i) {
    double f;
    memcpy(&f, &i, 8);
    return f;
}
static inline FT_HD int ftl_isnan_bits(uint64_t ix) { return (ix & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL; }
/* x86 SSE NaN results: a NaN operand comes back with its quiet bit set */
static inline FT_HD double ftl_quiet(uint64_t ix) { return ftl_asdouble(ix | 0x0008000000000000ULL); }
/* (x - x) / (x - x) on x86: the input NaN quieted, else the default NaN */
static inline FT_HD double ftl_invalid(double x) {
    uint64_t ix = ftl_asuint64(x);
    return ftl_isnan_bits(ix) ? ftl_quiet(ix) : ftl_asdouble(0xfff8000000000000ULL);
}

/* ---- exp: e_exp.c (TOINT_INTRINSICS 0, WANT_ROUNDING 1) ---- */

static inline FT_HD double ftl_exp_specialcase(double tmp, uint64_t sbits, uint64_t ki) {
    double scale, y;
    if ((ki & 0x80000000) == 0) {
        /* k > 0, the exponent of scale might have overflowed by <= 460 */
        sbits -= 1009ull << 52;
        scale = ftl_asdouble(sbits);
        y = 0x1p1009 * fma(scale, tmp, scale); /* scale + scale * tmp */
        return y;
    }
    /* k < 0, need special care in the subnormal range (scale * tmp has two uses, GCC fuses neither) */
    sbits += 1022ull << 52;
    scale = ftl_asdouble(sbits);
    y = scale + scale * tmp;
    if (y < 1.0) {
        double hi, lo;
        lo = scale - y + scale * tmp;
        hi = 1.0 + y;
        lo = 1.0 - hi + y + lo;
        y = (hi + lo) - 1.0;
        if (y == 0.0) y = 0.0;
    }
    y = 0x1p-1022 * y;
    return y;
}

static inline FT_HD uint32_t ftl_top12(double x) { return (uint32_t)(ftl_asuint64(x) >> 52); }

static inline FT_HD double ft_exp(double x) {
    uint32_t abstop;
    uint64_t ki, idx, top, sbits;
    double kd, r, r2, scale, tail, tmp;

    abstop = ftl_top12(x) & 0x7ff;
    if (abstop - ftl_top12(0x1p-54) >= ftl_top12(512.0) - ftl_top12(0x1p-54)) {
        if (abstop - ftl_top12(0x1p-54) >= 0x80000000) return 1.0 + x; /* tiny x, 0 included */
        if (abstop >= ftl_top12(1024.0)) {
            if (ftl_asuint64(x) == ftl_asuint64(-INFINITY)) return 0.0;
            if (abstop >= ftl_top12(INFINITY)) /* 1.0 + x: +inf, or the NaN quieted */
                return ftl_isnan_bits(ftl_asuint64(x)) ? ftl_quiet(ftl_asuint64(x)) : 1.0 + x;
            /* __math_uflow (0) is 0x1p-767 * 0x1p-767 = +0, __math_oflow (0) is 0x1p769 * 0x1p769 = +inf */
            if (ftl_asuint64(x) >> 63) return 0.0;
            else return INFINITY;
        }
        abstop = 0; /* large x is special cased below */
    }
    /* z = InvLn2N * x, kd = z + Shift: fused */
    kd = fma(x, FTL_EXP_INVLN2N, FTL_EXP_SHIFT);
    ki = ftl_asuint64(kd);
    kd -= FTL_EXP_SHIFT;
    /* r = x + kd * NegLn2hiN + kd * NegLn2loN */
    r = fma(kd, FTL_EXP_NEGLN2LON, fma(kd, FTL_EXP_NEGLN2HIN, x));
    idx = 2 * (ki % 128);
    top = ki << (52 - 7);
    tail = ftl_asdouble(FTL_EXPTAB[idx]);
    sbits = FTL_EXPTAB[idx + 1] + top;
    r2 = r * r;
    /* tmp = tail + r + r2 * (C2 + r * C3) + r2 * r2 * (C4 + r * C5) */
    tmp = fma(r2 * r2, fma(r, FTL_EXP_C5, FTL_EXP_C4), fma(r2, fma(r, FTL_EXP_C3, FTL_EXP_C2), tail + r));
    if (abstop == 0) return ftl_exp_specialcase(tmp, sbits, ki);
    scale = ftl_asdouble(sbits);
    return fma(scale, tmp, scale); /* scale + scale * tmp */
}

/* ---- log: e_log.c with __FP_FAST_FMA ---- */

static inline FT_HD double ft_log(double x) {
    double w, z, r, r2, r3, y, invc, logc, kd, hi, lo;
    uint64_t ix, iz, tmp;
    uint32_t top;
    int k, i;

    ix = ftl_asuint64(x);
    top = (uint32_t)(ix >> 48);
    if (ix - 0x3fee000000000000ULL < 0x3ff1090000000000ULL - 0x3fee000000000000ULL) {
        /* close to 1.0: x in [1 - 0x1p-4, 1 + 0x1.09p-4) */
        if (ix == 0x3ff0000000000000ULL) return 0;
        r = x - 1.0;
        r2 = r * r;
        r3 = r * r2;
        /* y = r3 * (B1 + r * B2 + r2 * B3 + r3 * (B4 + r * B5 + r2 * B6 + r3 * (B7 + r * B8 + r2 * B9 + r3 * B10))) */
        double p7 = fma(r3, FTL_LOG_B10, fma(r2, FTL_LOG_B9, fma(r, FTL_LOG_B8, FTL_LOG_B7)));
        double p4 = fma(r3, p7, fma(r2, FTL_LOG_B6, fma(r, FTL_LOG_B5, FTL_LOG_B4)));
        double p1 = fma(r3, p4, fma(r2, FTL_LOG_B3, fma(r, FTL_LOG_B2, FTL_LOG_B1)));
        /* w = r * 0x1p27, rhi = r + w - w: the product is fused into both of its uses */
        double rhi = fma(-r, 0x1p27, fma(r, 0x1p27, r));
        double rlo = r - rhi;
        /* w = rhi * rhi * B0, hi = r + w, lo = r - hi + w: rhi * rhi times B0 fused into both */
        double rr = rhi * rhi;
        hi = fma(rr, FTL_LOG_B0, r);
        lo = fma(rr, FTL_LOG_B0, r - hi);
        /* lo += B0 * rlo * (rhi + r) */
        lo = fma(FTL_LOG_B0 * rlo, rhi + r, lo);
        /* y += lo (y = r3 * p1 fused in), y += hi */
        y = fma(r3, p1, lo);
        y = hi + y;
        return y;
    }
    if (top - 0x0010 >= 0x7ff0 - 0x0010) {
        /* x < 0x1p-1022 or inf or nan */
        if (ix * 2 == 0) return -1.0 / 0.0; /* __math_divzero (1) */
        if (ix == 0x7ff0000000000000ULL) return x;
        if ((top & 0x8000) || (top & 0x7ff0) == 0x7ff0) return ftl_invalid(x); /* __math_invalid (x) */
        /* subnormal, normalize it */
        ix = ftl_asuint64(x * 0x1p52);
        ix -= 52ULL << 52;
    }
    tmp = ix - 0x3fe6000000000000ULL;
    i = (int)((tmp >> (52 - 7)) % 128);
    k = (int)((int64_t)tmp >> 52);
    iz = ix - (tmp & 0xfffULL << 52);
    invc = FTL_LOGTAB[2 * i];
    logc = FTL_LOGTAB[2 * i + 1];
    z = ftl_asdouble(iz);
    r = fma(z, invc, -1.0);
    kd = (double)k;
    /* w = kd * Ln2hi + logc, hi = w + r, lo = w - hi + r + kd * Ln2lo */
    w = fma(kd, FTL_LOG_LN2HI, logc);
    hi = w + r;
    lo = fma(kd, FTL_LOG_LN2LO, w - hi + r);
    r2 = r * r;
    /* y = lo + r2 * A0 + r * r2 * (A1 + r * A2 + r2 * (A3 + r * A4)) + hi */
    y = fma(r * r2, fma(r2, fma(r, FTL_LOG_A4, FTL_LOG_A3), fma(r, FTL_LOG_A2, FTL_LOG_A1)), fma(r2, FTL_LOG_A0, lo));
    return y + hi;
}

/* ---- log1p: s_log1p.c ---- */

static inline FT_HD double ft_log1p(double x) {
    double hfsq, f, c = 0, s, z, R, u, z2, z4, z6, R2, R3, R4;
    int32_t k, hx, hu = 0, ax;

    hx = (int32_t)(ftl_asuint64(x) >> 32);
    ax = hx & 0x7fffffff;
    k = 1;
    f = 0;
    if (hx < 0x3FDA827A) { /* x < 0.41422 */
        if (ax >= 0x3ff00000) { /* x <= -1.0 */
            if (x == -1.0) return -FTL_L1P_TWO54 / 0.0; /* log1p(-1) = -inf */
            else return ftl_invalid(x);                 /* log1p(x < -1) = NaN */
        }
        if (ax < 0x3e200000) { /* |x| < 2**-29 */
            if (ax < 0x3c900000) return x; /* |x| < 2**-54 */
            else return fma(-(x * x), 0.5, x); /* x - x * x * 0.5 */
        }
        if (hx > 0 || hx <= ((int32_t)0xbfd2bec3)) {
            k = 0;
            f = x;
            hu = 1;
        } /* -0.2929 < x < 0.41422 */
    } else if (hx >= 0x7ff00000)
        return ftl_isnan_bits(ftl_asuint64(x)) ? ftl_quiet(ftl_asuint64(x)) : x + x;
    if (k != 0) {
        if (hx < 0x43400000) {
            u = 1.0 + x;
            hu = (int32_t)(ftl_asuint64(u) >> 32);
            k = (hu >> 20) - 1023;
            c = (k > 0) ? 1.0 - (u - x) : x - (u - 1.0); /* correction term */
            c /= u;
        } else {
            u = x;
            hu = (int32_t)(ftl_asuint64(u) >> 32);
            k = (hu >> 20) - 1023;
            c = 0;
        }
        hu &= 0x000fffff;
        if (hu < 0x6a09e) {
            u = ftl_asdouble(((uint64_t)(uint32_t)(hu | 0x3ff00000) << 32) | (ftl_asuint64(u) & 0xffffffffULL));
        } else {
            k += 1;
            u = ftl_asdouble(((uint64_t)(uint32_t)(hu | 0x3fe00000) << 32) | (ftl_asuint64(u) & 0xffffffffULL));
            hu = (0x00100000 - hu) >> 2;
        }
        f = u - 1.0;
    }
    hfsq = 0.5 * f * f;
    if (hu == 0) { /* |f| < 2**-20 */
        if (f == 0.0) {
            if (k == 0) return 0.0;
            /* c += k * ln2_lo, return k * ln2_hi + c */
            c = fma((double)k, FTL_L1P_LN2_LO, c);
            return fma((double)k, FTL_L1P_LN2_HI, c);
        }
        R = hfsq * fma(-f, 0.66666666666666666, 1.0); /* hfsq * (1.0 - 0.66666666666666666 * f) */
        if (k == 0) return f - R;
        /* k * ln2_hi - ((R - (k * ln2_lo + c)) - f) */
        return fma((double)k, FTL_L1P_LN2_HI, -((R - fma((double)k, FTL_L1P_LN2_LO, c)) - f));
    }
    s = f / (2.0 + f);
    z = s * s;
    z2 = z * z;
    R2 = fma(z, FTL_L1P_LP3, FTL_L1P_LP2);
    z4 = z2 * z2;
    R3 = fma(z, FTL_L1P_LP5, FTL_L1P_LP4);
    z6 = z4 * z2;
    R4 = fma(z, FTL_L1P_LP7, FTL_L1P_LP6);
    /* R = R1 + z2 * R2 + z4 * R3 + z6 * R4 with R1 = z * Lp1: GCC fuses R1 into the add with z2 * R2 */
    R = fma(z6, R4, fma(z4, R3, fma(z, FTL_L1P_LP1, z2 * R2)));
    if (k == 0) return f - (hfsq - s * (hfsq + R));
    /* k * ln2_hi - ((hfsq - (s * (hfsq + R) + (k * ln2_lo + c))) - f) */
    return fma((double)k, FTL_L1P_LN2_HI, -((hfsq - (s * (hfsq + R) + fma((double)k, FTL_L1P_LN2_LO, c))) - f));
}

#endif
