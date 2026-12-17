/* The stage loop: runs ticks and stages until a stage needs Python or the decision is done
   (included by fast.c after tick_after.c). */

typedef struct {
    u8 *tmp;      /* 8 per body */
    double *dtmp; /* 7 per body */
    Melee m;
    Hurt h;
    Move mv;
    Arrows ar;
} Work;

#define ALIGN8(x) (((x) + 7) & ~(size_t)7)

/* bytes of scratch for n arenas */
static size_t ft_scratch_size(int n) {
    size_t nb = (size_t)n * 2, a = (size_t)n;
    size_t bytes = 0;
    bytes += ALIGN8(8 * nb);                       /* tmp */
    bytes += ALIGN8(7 * nb * sizeof(double));      /* dtmp */
    bytes += ALIGN8(7 * nb) + ALIGN8(nb * sizeof(double)) + ALIGN8(5 * a) + ALIGN8(2 * a * sizeof(i64)) +
             ALIGN8(a * sizeof(double)) + ALIGN8(3 * a * sizeof(double)); /* melee */
    bytes += ALIGN8(3 * a) + ALIGN8(4 * a * sizeof(double)) + ALIGN8(4 * a * sizeof(i64)); /* hurt */
    bytes += ALIGN8(6 * nb) + ALIGN8(5 * nb * sizeof(double)) + ALIGN8(nb * sizeof(SenseB)); /* move */
    bytes += ALIGN8(36 * a) + ALIGN8(24 * a * sizeof(double)) + ALIGN8(72 * a * sizeof(double)) +
             ALIGN8(72 * a) + ALIGN8(24 * a * sizeof(uint64_t)) + ALIGN8(6 * a * sizeof(int)) + ALIGN8(6 * a) +
             ALIGN8(9 * a * sizeof(double)) + ALIGN8(6 * a * sizeof(double)); /* arrows */
    bytes += ALIGN8(4 * nb * sizeof(double)); /* trig */
    return bytes + 128;
}

static void carve(FS *f, Work *w) {
    size_t nb = (size_t)f->n * 2, a = (size_t)f->n;
    u8 *p = (u8 *)ALIGN8((size_t)f->scratch);
#define TAKE(ptr, type, count)               \
    do {                                     \
        ptr = (type *)p;                     \
        p += ALIGN8((count) * sizeof(type)); \
    } while (0)
    TAKE(w->tmp, u8, 8 * nb);
    TAKE(w->dtmp, double, 7 * nb);
    u8 *mb;
    TAKE(mb, u8, 7 * nb);
    w->m.attack = mb; w->m.lands = mb + nb; w->m.blocked = mb + 2 * nb; w->m.breaks = mb + 3 * nb;
    w->m.charged = mb + 4 * nb; w->m.sprint_hit = mb + 5 * nb; w->m.crit = mb + 6 * nb;
    TAKE(w->m.raw, double, nb);
    u8 *ma;
    TAKE(ma, u8, 5 * a);
    w->m.guarded = ma; w->m.hit = ma + a; w->m.closed = ma + 2 * a; w->m.kb_on = ma + 3 * a; w->m.tool = ma + 4 * a;
    i64 *mi;
    TAKE(mi, i64, 2 * a);
    w->m.wear = mi; w->m.wcost = mi + a;
    TAKE(w->m.dealt, double, a);
    TAKE(w->m.kb, double, 3 * a);
    u8 *hb;
    TAKE(hb, u8, 3 * a);
    w->h.mask = hb; w->h.applied = hb + a; w->h.in_window = hb + 2 * a;
    double *hd;
    TAKE(hd, double, 4 * a);
    w->h.raw = hd; w->h.dealt = hd + a; w->h.reduced = hd + 2 * a; w->h.effective = hd + 3 * a;
    TAKE(w->h.cost, i64, 4 * a);
    u8 *vb;
    TAKE(vb, u8, 6 * nb);
    w->mv.grounded = vb; w->mv.run = vb + nb; w->mv.held = vb + 2 * nb; w->mv.takeoff = vb + 3 * nb;
    w->mv.pull = vb + 4 * nb; w->mv.blocked = vb + 5 * nb;
    double *vd;
    TAKE(vd, double, 5 * nb);
    w->mv.input_x = vd; w->mv.input_z = vd + nb; w->mv.sin_y = vd + 2 * nb; w->mv.cos_y = vd + 3 * nb;
    w->mv.moved_y = vd + 4 * nb;
    TAKE(w->mv.sense, SenseB, nb);
    u8 *ab;
    TAKE(ab, u8, 36 * a);
    w->ar.live = ab; w->ar.strike = ab + 12 * a; w->ar.gone = ab + 24 * a;
    double *adb;
    TAKE(adb, double, 24 * a);
    w->ar.body_at = adb; w->ar.drag = adb + 12 * a;
    double *aev;
    TAKE(aev, double, 72 * a);
    w->ar.end = aev; w->ar.vel = aev + 36 * a;
    u8 *pk;
    TAKE(pk, u8, 72 * a);
    w->ar.pick = pk; w->ar.pick_near = pk + 24 * a;
    TAKE(w->ar.seats, uint64_t, 24 * a);
    int *ai;
    TAKE(ai, int, 6 * a);
    w->ar.env = ai; w->ar.victim = ai + 4 * a;
    u8 *abk;
    TAKE(abk, u8, 6 * a);
    w->ar.blocked = abk; w->ar.survives = abk + 2 * a; w->ar.in_window = abk + 4 * a;
    double *ar2;
    TAKE(ar2, double, 9 * a);
    w->ar.raw = ar2; w->ar.entry = ar2 + 3 * a;
    TAKE(w->ar.push, double, 6 * a);
    double *tg;
    TAKE(tg, double, 4 * nb);
    f->sin_yaw = tg; f->cos_yaw = tg + nb; f->sin_pitch = tg + 2 * nb; f->cos_pitch = tg + 3 * nb;
#undef TAKE
}

#ifndef FT_GPU
/* Sim.world.tick(1) */
static void stage_world(FS *f) {
    int n = f->n, par = f->threads_ok;
    if (!f->has_world) return;
#pragma omp parallel for schedule(dynamic, 16) if (par)
    for (int i = 0; i < n; i++) w_tick(f->arenas[i], 1);
}

#ifdef FT_TIMING
#include <time.h>
static double stage_ns[ST_COUNT + 1];
static long stage_calls[ST_COUNT + 1];
static inline double now_ns_ft(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}
#endif

/* Run from (*tick, *stage). Returns 0 when the decision is done, or 1 with (*tick, *stage) at the stage that
   Python must run. `in_use` is Sim._tick's `using`, (n, 2), kept by Python between calls. */
static int ft_run(FS *f, int *tick_io, int *stage_io, u8 *in_use) {
    Work w;
    carve(f, &w);
    f->trig_ok = 0;
    for (int tick = *tick_io; tick < f->count; tick++) {
        f->tick = tick;
        f->first = tick == 0;
        for (int stage = tick == *tick_io ? *stage_io : 0; stage < ST_COUNT; stage++) {
            int py = 0;
#ifdef FT_TIMING
            double t0 = now_ns_ft();
#endif
            switch (stage) {
            case ST_WORLD: stage_world(f); break;
            case ST_TURN:
                if (turn_needs_python(f)) py = 1;
                else {
                    stage_turn(f, 1);
                    stage = ST_SWITCH; /* sneak and switch ran in the same pass */
                }
                break;
            case ST_SNEAK:
                /* after a turn that ran in Python: sneak and switch in one pass, angles as they are now */
                f->trig_ok = 0;
                stage_turn(f, 0);
                stage = ST_SWITCH;
                break;
            case ST_SWITCH: stage_switch(f); break;
            case ST_USE:
                if (f->pyflags & PY_USE) py = 1;
                else stage_use(f, in_use, w.tmp, w.dtmp);
                break;
            case ST_ITEMS:
                if (!stage_items_idle(f)) py = 1;
                break;
            case ST_MELEE:
                if (f->pyflags & PY_MELEE) py = 1;
                else stage_melee(f, in_use, &w.m, &w.h);
                break;
            case ST_MOVE:
                if (f->pyflags & PY_MOVE) py = 1;
                else stage_move(f, in_use, &w.mv);
                break;
            case ST_AFTER:
                if (f->pyflags & PY_AFTER) py = 1;
                else stage_after(f, w.tmp, &w.h);
                break;
            case ST_COLLECT:
                if (!stage_collect_idle(f)) py = 1;
                break;
            case ST_ARROWS:
                if (f->pyflags & PY_ARROWS) {
                    if (!stage_arrows_idle(f)) py = 1;
                } else {
                    stage_arrows(f, &w.ar, &w.h);
                }
                break;
            case ST_TIMERS: stage_timers(f); break;
            }
#ifdef FT_TIMING
            stage_ns[stage] += now_ns_ft() - t0;
            stage_calls[stage] += 1;
#endif
            if (py) {
                *tick_io = tick;
                *stage_io = stage;
                return 1;
            }
        }
    }
    *tick_io = f->count;
    *stage_io = 0;
    return 0;
}
#endif
