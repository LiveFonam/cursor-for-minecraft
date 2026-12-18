/* arrows.step_arrows in C (included by fast.c after tick_after.c, before tick_driver.c).

   Ground arrows, the flight of each arrow and its block contact run per arena in parallel. The random draws
   (who picks up an arrow both bodies reach, the damage roll of an arrow that strikes) and everything that
   depends on them run serially in NumPy's order: by slot, then by arena, as arrows._strike groups them. */

/* movement.take_knockback for a projectile (no sprint), for one arena. punch_any is NumPy's `punch[idx].any()`
   over the bodies knocked back by the same call. Returns 1 when the knockback was queued for a delayed client. */
static FT_HD int projectile_knockback(FS *f, int i, int victim, double px, double pz, double strength, i64 punch,
                                int punch_any, int client) {
    size_t k = IX(i, victim);
    double keep = 1.0 - f->kb_resist[k];
    double hx, vy, hz;
    int grounded;
    server_base(f, k, &hx, &vy, &hz, &grounded);
    impulse(&hx, &vy, &hz, grounded, strength * keep, px, pz);
    if (punch_any) {
        double size = (double)punch * C_PUNCH_PER_LEVEL * keep;
        hx = hx + px * size;
        hz = hz + pz * size;
        vy = vy + (size > 0.0 ? C_PUNCH_LIFT : 0.0);
    }
    double drag = grounded ? C_GROUND_DRAG : C_AIR_DRAG;
    hx = hx * drag;
    hz = hz * drag;
    vy = (vy - C_GRAVITY) * C_VERTICAL_DRAG;
    if (f->tracks_server) {
        f->server_vel[3 * k] = hx;
        f->server_vel[3 * k + 1] = vy;
        f->server_vel[3 * k + 2] = hz;
        f->server_ground[k] = 0;
        FT_FLAG(f, copy_sliding) = 1;
    }
    /* an arrow stopped by a shield moves only the server copy (no velocity packet reaches the client) */
    if (!client) return 0;
    /* drawn timing lands projectile hits with no further delay (the tick after the hit), tracked timing 2 or 3 ticks
       after it (KNOCKBACK_PROJECTILE_SPLIT, body.timing_rng, one draw an arena in NumPy's order), fixed timing each
       client's delay */
    int delay;
    if (f->tracked) {
        double u = draw_double(f->timing_rng);
        delay = 1;
        for (int c = 0; c < N_PROJ_LANDING_CUT; c++) delay += PROJ_LANDING_CUT[c] <= u;
    } else {
        delay = f->drawn ? 0 : f->delays[victim];
    }
    if (delay > 0) {
        f->pending[3 * k] = hx;
        f->pending[3 * k + 1] = vy;
        f->pending[3 * k + 2] = hz;
        f->pending_ticks[k] = delay + 1;
        FT_FLAG(f, pending_any) = 1;
        return 1;
    }
    f->vel[3 * k] = hx;
    f->vel[3 * k + 1] = vy;
    f->vel[3 * k + 2] = hz;
    return 0;
}

/* arrows.entry_fraction for one segment */
static inline FT_HD double entry_fraction(const double *start, const double *delta, const double *lo, const double *hi) {
    double near = 0, far = 0;
    for (int c = 0; c < 3; c++) {
        double safe = fabs(delta[c]) < 1e-12 ? 1e-12 : delta[c];
        double t1 = (lo[c] - start[c]) / safe;
        double t2 = (hi[c] - start[c]) / safe;
        double mn = min2(t1, t2), mx = max2(t1, t2);
        if (c == 0) { near = mn; far = mx; }
        else { near = max2(near, mn); far = min2(far, mx); }
    }
    int enters = near <= far && near > 0.0 && near <= 1.0;
    return enters ? near : INFINITY;
}

/* arrows._arena_contact for one arrow */
static inline FT_HD double arena_contact(const FS *f, const double *start, const double *vel) {
    double half = f->arena_half;
    double fraction = INFINITY;
    if (vel[1] < 0.0) fraction = -start[1] / vel[1];
    for (int axis = 0; axis < 3; axis += 2) {
        double crossing = INFINITY;
        if (vel[axis] != 0.0) {
            double wall = vel[axis] > 0.0 ? half : -half;
            crossing = (wall - start[axis]) / vel[axis];
        }
        fraction = min2(fraction, crossing);
    }
    fraction = max2(fraction, 0.0);
    return fraction <= 1.0 ? fraction : INFINITY;
}

/* Per arrow values carried between the loops of step_arrows, (n, 12). */
typedef struct {
    u8 *live, *strike, *gone;
    double *body_at, *drag, *end, *vel;
    u8 *pick;       /* (n, 24) ground arrows picked up this tick */
    u8 *pick_near;  /* (n, 24, 2) */
    uint64_t *seats; /* (n, 24) pickup draws */
    /* one slot group of strikes, up to 2n entries */
    int *env, *victim;
    u8 *blocked, *survives, *in_window;
    double *raw, *push, *entry;
} Arrows;

/* arrows._update_stuck up to the pickup draws, and _drop_unsupported, for one arena */
static FT_HD int stuck_arena(FS *f, int i, Arrows *ar) {
    int any_pick = 0;
    double heights[2] = {body_height(f, IX(i, 0)), body_height(f, IX(i, 1))};
    for (int j = 0; j < 24; j++) ar->pick[(size_t)i * 24 + j] = 0;
    u8 expired[24], had[24];
    for (int j = 0; j < 24; j++) {
        size_t sj = (size_t)i * 24 + j;
        had[j] = f->stuck_on[sj];
        expired[j] = 0;
        if (!had[j]) continue;
        i64 age = f->stuck_age[sj] + 1;
        f->stuck_age[sj] = age;
        if (age >= C_DESPAWN_TICKS) {
            expired[j] = 1;
            f->stuck_on[sj] = 0;
        }
    }
    if (FT_WORLD(f)) {
        /* _drop_unsupported */
        double reach = 2.0 * C_STICK_BACKOFF * sqrt(3.0);
        for (int j = 0; j < 24; j++) {
            size_t sj = (size_t)i * 24 + j;
            if (!f->stuck_on[sj]) continue;
            Hit h = ray_block(arena_of(f, i), f->stuck_pos + 3 * sj, f->stuck_into + 3 * sj, reach, 2);
            if (h.hit) continue;
            f->stuck_on[sj] = 0;
            int target = -1;
            for (int q = 0; q < 12; q++) if (!f->arrow_on[(size_t)i * 12 + q]) { target = q; break; }
            if (target < 0) continue;
            size_t a = (size_t)i * 12 + target;
            f->arrow_on[a] = 1;
            for (int c = 0; c < 3; c++) { f->arrow_pos[3 * a + c] = f->stuck_pos[3 * sj + c]; f->arrow_vel[3 * a + c] = 0.0; }
            f->arrow_owner[a] = f->stuck_owner[sj];
            f->arrow_crit[a] = 0;
            f->arrow_age[a] = C_HIT_MARGIN_START_AGE;
            f->arrow_bounced[a] = 1;
            f->arrow_pickup[a] = f->stuck_pickup[sj];
            f->arrow_damage[a] = f->stuck_damage[sj];
            f->arrow_punch[a] = f->stuck_punch[sj];
            f->arrow_flame[a] = f->stuck_flame[sj];
        }
    }
    /* ready ground arrows and who reaches them */
    for (int j = 0; j < 24; j++) {
        size_t sj = (size_t)i * 24 + j;
        if (!had[j]) continue;
        u8 ready = f->stuck_age[sj] >= C_SHAKE_TICKS && !expired[j] && f->stuck_pickup[sj] && f->stuck_on[sj];
        if (!ready) continue;
        int near_any = 0;
        for (int s = 0; s < 2; s++) {
            size_t k = IX(i, s);
            double dx = f->stuck_pos[3 * sj] - f->pos[3 * k];
            double above = f->stuck_pos[3 * sj + 1] - f->pos[3 * k + 1];
            double dz = f->stuck_pos[3 * sj + 2] - f->pos[3 * k + 2];
            u8 near = fabs(dx) <= C_PICKUP_HALF_WIDTH && fabs(dz) <= C_PICKUP_HALF_WIDTH && above >= -C_PICKUP_BELOW &&
                      above <= heights[s] + C_PICKUP_ABOVE_HEAD && f->hp[k] > 0.0;
            ar->pick_near[2 * sj + s] = near;
            near_any |= near;
        }
        if (near_any) {
            ar->pick[sj] = 1;
            any_pick = 1;
        }
    }
    return any_pick;
}

/* arrows._stick for the arrows of one arena that met a block, in slot order */
static FT_HD void stick_arrow(FS *f, int i, int slot, const double *where, const double *vel) {
    size_t a = (size_t)i * 12 + slot;
    double into[3];
    for (int c = 0; c < 3; c++) into[c] = vel[c] > 0 ? 1.0 : (vel[c] < 0 ? -1.0 : vel[c]);
    double norm = max2(sqrt(into[0] * into[0] + into[1] * into[1] + into[2] * into[2]), 1e-9);
    for (int c = 0; c < 3; c++) into[c] /= norm;
    int full = 1, free_slot = 0, oldest = 0;
    i64 best = 0;
    for (int j = 0; j < 24; j++) {
        size_t sj = (size_t)i * 24 + j;
        if (!f->stuck_on[sj] && full) { full = 0; free_slot = j; }
    }
    if (full) {
        best = f->stuck_age[(size_t)i * 24];
        for (int j = 1; j < 24; j++)
            if (f->stuck_age[(size_t)i * 24 + j] > best) { best = f->stuck_age[(size_t)i * 24 + j]; oldest = j; }
    }
    size_t t = (size_t)i * 24 + (full ? oldest : free_slot);
    f->stuck_on[t] = 1;
    for (int c = 0; c < 3; c++) { f->stuck_pos[3 * t + c] = where[c]; f->stuck_into[3 * t + c] = into[c]; }
    f->stuck_age[t] = 0;
    f->stuck_owner[t] = f->arrow_owner[a];
    f->stuck_pickup[t] = f->arrow_pickup[a];
    f->stuck_damage[t] = f->arrow_damage[a];
    f->stuck_punch[t] = f->arrow_punch[a];
    f->stuck_flame[t] = f->arrow_flame[a];
}

/* the flight of the arrows of one arena up to the strikes: age, drag, block and body contact, landing */
static FT_HD int fly_arena(FS *f, int i, double world_reach, Arrows *ar) {
    int any_strike = 0;
    for (int q = 0; q < 12; q++) {
        size_t a = (size_t)i * 12 + q;
        ar->live[a] = f->arrow_on[a];
        ar->strike[a] = 0;
        ar->gone[a] = 0;
        if (!ar->live[a]) continue;
        double *start = f->arrow_pos + 3 * a, *vel = f->arrow_vel + 3 * a;
        double drag = C_ARROW_DRAG;
        if (FT_WORLD(f)) {
            uint8_t flags;
            double depth[2], flow[6];
            int32_t count[2];
            w_fluid(f, i, start, C_ARROW_BOX, C_ARROW_BOX, C_ARROW_EYE, -1, &flags, depth, flow, count);
            if (flags & 1) drag = C_ARROW_WATER_DRAG;
        }
        ar->drag[a] = drag;
        i64 age = f->arrow_age[a] + 1;
        f->arrow_age[a] = age;
        int owner = (int)f->arrow_owner[a], victim = 1 - owner;
        double block_at;
        if (!FT_WORLD(f)) {
            block_at = arena_contact(f, start, vel);
        } else {
            double speed = sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
            block_at = INFINITY;
            if (speed > 1e-9) {
                double heading[3] = {vel[0] / speed, vel[1] / speed, vel[2] / speed};
                Hit h = ray_block(arena_of(f, i), start, heading, world_reach, 2);
                double along = h.hit ? h.t : world_reach;
                if (h.hit && along <= speed) block_at = along / speed;
            }
        }
        double half = C_PLAYER_WIDTH / 2.0;
        double grown = (double)(age - C_HIT_MARGIN_START_AGE) * C_HIT_MARGIN_PER_TICK;
        double margin = min2(max2(grown, 0.0), C_HIT_MARGIN_MAX);
        size_t kv = IX(i, victim);
        const double *feet = f->pos + 3 * kv;
        double lo[3], hi[3];
        for (int c = 0; c < 3; c++) { lo[c] = feet[c] - margin; hi[c] = feet[c] + margin; }
        lo[0] -= half; lo[2] -= half;
        hi[0] += half; hi[2] += half;
        hi[1] += body_height(f, kv);
        double body_at = entry_fraction(start, vel, lo, hi);
        u8 strikes = isfinite(body_at) && body_at <= block_at;
        u8 lands = isfinite(block_at) && !strikes;
        for (int c = 0; c < 3; c++) { ar->end[3 * a + c] = start[c] + vel[c]; ar->vel[3 * a + c] = vel[c]; }
        ar->body_at[a] = body_at;
        if (strikes) {
            ar->strike[a] = 1;
            any_strike = 1;
        }
        if (lands) {
            double where[3];
            for (int c = 0; c < 3; c++) {
                double contact = start[c] + vel[c] * block_at;
                double sign = vel[c] > 0 ? 1.0 : (vel[c] < 0 ? -1.0 : vel[c]);
                where[c] = contact - C_STICK_BACKOFF * sign;
            }
            stick_arrow(f, i, q, where, vel);
            ar->gone[a] = 1;
        }
    }
    return any_strike;
}

/* combat.block_arrow for one slot group and one seat, then the shield wear draws */
static FT_HD void block_arrows(FS *f, int seat, const int *env, int count, const double *raw, const double *push) {
    binomial_t bt;
    memset(&bt, 0, sizeof bt);
    int level_any = 0;
    for (int j = 0; j < count; j++) {
        int i = env[j];
        size_t k = IX(i, seat);
        if (f->hurt_timer[k] == 0) {
            projectile_knockback(f, i, seat, push[2 * j], push[2 * j + 1], C_BASE_KNOCKBACK, 0, 0, 0);
            f->hurt_timer[k] = C_HURT_TICKS;
            f->last_damage[k] = 0.0;
        }
        if (f->t_unbreaking[f->kit_id[k]] > 0) level_any = 1;
    }
    for (int j = 0; j < count; j++) {
        int i = env[j];
        size_t k = IX(i, seat);
        double amount = raw[j];
        i64 wear = amount >= C_SHIELD_MIN_DAMAGE ? (i64)(1.0 + floor(amount)) : 0;
        if (level_any) wear = draw_binomial(f, &bt, wear, 1.0 / ((double)f->t_unbreaking[f->kit_id[k]] + 1.0));
        f->shield_left[k] -= wear;
        if (f->shield_left[k] <= 0) {
            f->has_shield[k] = 0;
            f->shield_ticks[k] = 0;
        }
    }
}

/* arrows._strike and _strike_slot, serially in NumPy's order */
static FT_HD void strike_all(FS *f, Arrows *ar, Hurt *h) {
    int n = f->n;
    int *env = ar->env, *victim = ar->victim;
    double *raw = ar->raw, *push = ar->push, *entry = ar->entry;
    u8 *blocked = ar->blocked, *survives = ar->survives;
    for (int slot = 0; slot < 12; slot++) {
        int count = 0;
        for (int i = 0; i < n; i++) if (ar->strike[(size_t)i * 12 + slot]) env[count++] = i;
        if (!count) continue;
        /* damage rolls: integers(0, floor(base / 2) + 2) over the group */
        for (int j = 0; j < count; j++) {
            size_t a = (size_t)env[j] * 12 + slot;
            const double *vel = f->arrow_vel + 3 * a;
            double speed = sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
            double base = ceil(f->arrow_damage[a] * speed);
            i64 high = (i64)floor(base / 2.0) + 2;
            i64 extra = (i64)FT_BOUNDED(f->rng, 0, (uint64_t)(high - 1));
            raw[j] = base + (double)(extra * (i64)f->arrow_crit[a]);
            victim[j] = 1 - (int)f->arrow_owner[a];
            double horizontal = max2(FT_HYPOT(vel[0], vel[2]), 1e-6);
            push[2 * j] = vel[0] / horizontal;
            push[2 * j + 1] = vel[2] / horizontal;
            for (int c = 0; c < 3; c++) entry[3 * j + c] = f->arrow_pos[3 * a + c] + vel[c] * ar->body_at[a];
            size_t kv = IX(env[j], victim[j]);
            ensure_trig(f);
            double tx = entry[3 * j] - f->pos[3 * kv], tz = entry[3 * j + 2] - f->pos[3 * kv + 2];
            u8 front = -f->sin_yaw[kv] * tx + f->cos_yaw[kv] * tz > 0.0;
            blocked[j] = (f->shield_ticks[kv] >= f->shield_ready[kv]) && front;
            if (blocked[j] && !f->arrow_bounced[a]) f->ev[EV_ARROWS_BLOCKED][kv] += 1.0;
            survives[j] = blocked[j];
        }
        for (int seat = 0; seat < 2; seat++) {
            /* the guarded arrows of this seat */
            int gcount = 0;
            int *genv = env + n;
            double *graw = raw + n, *gpush = push + 2 * n;
            for (int j = 0; j < count; j++) {
                if (victim[j] != seat || !blocked[j]) continue;
                genv[gcount] = env[j];
                graw[gcount] = raw[j];
                gpush[2 * gcount] = push[2 * j];
                gpush[2 * gcount + 1] = push[2 * j + 1];
                gcount++;
            }
            if (gcount) block_arrows(f, seat, genv, gcount, graw, gpush);
            /* the open hits: Combat.hurt with knockback and punch */
            int open = 0;
            for (int i = 0; i < n; i++) { h->mask[i] = 0; h->raw[i] = 0.0; }
            for (int j = 0; j < count; j++) {
                if (victim[j] != seat || blocked[j]) continue;
                h->mask[env[j]] = 1;
                h->raw[env[j]] = raw[j];
                open = 1;
            }
            if (!open) continue;
            /* in_window, read before the hurt */
            for (int j = 0; j < count; j++) {
                if (victim[j] != seat || blocked[j]) continue;
                ar->in_window[j] = (u8)(f->hurt_timer[IX(env[j], seat)] > 0);
            }
            int need = 0;
            for (int i = 0; i < n; i++) need |= hurt_pre(f, i, seat, K_PROJECTILE, h);
            if (need) hurt_draw(f, seat, h);
            for (int i = 0; i < n; i++) hurt_post(f, i, seat, K_PROJECTILE, h);
            /* the knockback of the hits outside the hurt window, as one take_knockback call */
            int punch_any = 0;
            for (int j = 0; j < count; j++) {
                if (victim[j] != seat || blocked[j]) continue;
                int i = env[j];
                if (h->applied[i] && !h->in_window[i] && f->arrow_punch[(size_t)i * 12 + slot]) punch_any = 1;
            }
            for (int j = 0; j < count; j++) {
                if (victim[j] != seat || blocked[j]) continue;
                int i = env[j];
                if (!(h->applied[i] && !h->in_window[i])) continue;
                projectile_knockback(f, i, seat, push[2 * j], push[2 * j + 1], C_BASE_KNOCKBACK,
                                     f->arrow_punch[(size_t)i * 12 + slot], punch_any, 1);
            }
            int lit_any = 0;
            for (int j = 0; j < count; j++) {
                if (victim[j] != seat || blocked[j]) continue;
                int i = env[j];
                size_t a = (size_t)i * 12 + slot;
                size_t kv = IX(i, seat), ka = IX(i, 1 - seat);
                double dealt = h->dealt[i];
                u8 landed = dealt > 0.0;
                u8 in_window = ar->in_window[j];
                u8 first_touch = !f->arrow_bounced[a];
                f->ev[EV_ARROWS_WASTED][ka] += (double)(first_touch && in_window && !landed);
                if (landed && f->arrow_flame[a]) {
                    ignite(f, kv, C_FLAME_TICKS);
                    lit_any = 1;
                }
                survives[j] = !landed;
                f->ev[EV_DAMAGE_TAKEN][kv] += dealt;
                f->ev[EV_DAMAGE_DEALT][ka] += dealt;
                f->ev[EV_ARROW_HITS][ka] += (double)landed;
                f->ev[EV_ARROWS_TAKEN][kv] += (double)landed;
                f->ev[EV_FOLLOWUP_DAMAGE][ka] += dealt * (double)(f->followup[ka] > 0);
            }
            if (lit_any) FT_FLAG(f, burning) = 1;
        }
        for (int j = 0; j < count; j++) {
            size_t a = (size_t)env[j] * 12 + slot;
            if (survives[j]) {
                f->arrow_bounced[a] = 1;
                for (int c = 0; c < 3; c++) {
                    ar->end[3 * a + c] = entry[3 * j + c];
                    ar->vel[3 * a + c] *= C_DEFLECT_FACTOR;
                }
            } else {
                ar->gone[a] = 1;
            }
        }
    }
}

/* arrows._pick_up: one draw per arrow that someone reaches (sim.rng, all arenas in order), then the ammo */
static FT_HD void pick_up_all(FS *f, Arrows *ar) {
    size_t total = 0;
    for (size_t sj = 0; sj < 24 * (size_t)f->n; sj++) total += ar->pick[sj];
    uint64_t *seats = ar->seats;
    if (total) FT_BOUNDED_FILL(f->rng, 0, 1, total, seats);
    size_t q = 0;
    for (size_t sj = 0; sj < 24 * (size_t)f->n; sj++) {
        if (!ar->pick[sj]) continue;
        int i = (int)(sj / 24);
        u8 n0 = ar->pick_near[2 * sj], n1 = ar->pick_near[2 * sj + 1];
        int seat = (n0 && n1) ? (int)seats[q] : (n0 ? 0 : 1);
        q++;
        f->stuck_on[sj] = 0;
        f->ammo[IX(i, seat)] += 1;
        f->ev[EV_ARROWS_PICKED][IX(i, seat)] += 1.0;
    }
}

/* the end of arrows.step_arrows for one arena: arrows that left, the move and the drag */
static inline FT_HD void arrows_end_body(FS *f, int i, Arrows *ar) {
    for (int q = 0; q < 12; q++) {
        size_t a = (size_t)i * 12 + q;
        if (!ar->live[a]) continue;
        double *end = ar->end + 3 * a;
        if (FT_WORLD(f)) {
            const Base *b = arena_of(f, i)->b;
            if (end[0] < 0.0 || end[0] >= (double)b->nx || end[2] < 0.0 || end[2] >= (double)b->nz ||
                end[1] < (double)C_Y_MIN - C_BELOW_WORLD)
                ar->gone[a] = 1;
        }
        if (ar->gone[a]) {
            f->arrow_on[a] = 0;
            continue;
        }
        double *vel = ar->vel + 3 * a;
        for (int c = 0; c < 3; c++) {
            f->arrow_pos[3 * a + c] = end[c];
            f->arrow_vel[3 * a + c] = vel[c] * ar->drag[a];
        }
        f->arrow_vel[3 * a + 1] -= C_ARROW_GRAVITY;
    }
}

#ifndef FT_GPU
/* Sim._step_arrows: 1 when the kernel did it, 0 when Python must */
static int stage_arrows(FS *f, Arrows *ar, Hurt *h) {
    int n = f->n, par = f->threads_ok;
    if (no_ranged(f)) return 1;
    int any_stuck = 0;
    for (size_t k = 0; k < 24 * (size_t)n && !any_stuck; k++) any_stuck = f->stuck_on[k];
    if (any_stuck) {
        int any_pick = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : any_pick)
        for (int i = 0; i < n; i++) any_pick |= stuck_arena(f, i, ar);
        if (any_pick) pick_up_all(f, ar);
    }
    int any_flying = 0;
    for (size_t a = 0; a < 12 * (size_t)n && !any_flying; a++) any_flying = f->arrow_on[a];
    if (!any_flying) return 1;
    double world_reach = 0.0;
    if (f->has_world) {
        double fastest = 0.0;
        int first = 1;
        for (size_t a = 0; a < 12 * (size_t)n; a++) {
            if (!f->arrow_on[a]) continue;
            const double *v = f->arrow_vel + 3 * a;
            double speed = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            fastest = first ? speed : max2(fastest, speed);
            first = 0;
        }
        world_reach = fastest + 1e-6;
    }
    int any_strike = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : any_strike)
    for (int i = 0; i < n; i++) any_strike |= fly_arena(f, i, world_reach, ar);
    if (any_strike) strike_all(f, ar, h);
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) arrows_end_body(f, i, ar);
    return 1;
}
#endif
