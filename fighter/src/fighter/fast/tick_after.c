/* Combat.after_move, Sim._advance_timers and Perception.after_step in C (included by fast.c after tick_move.c). */

/* combat._copy_reaches_floor for one body (the world needs the query only for a body that just landed) */
static inline FT_HD u8 copy_reaches_floor(const FS *f, int i, int s, double vy, u8 body, u8 was_ground) {
    size_t k = IX(i, s);
    const double *before = f->before + 3 * k;
    if (!FT_WORLD(f)) return before[1] + vy <= 0.0 + 1e-9;
    u8 wanted = body && !was_ground && vy < 0.0;
    if (!wanted) return 0;
    double delta[3] = {0.0, vy - 1e-9, 0.0};
    double out[3];
    uint8_t contact, ground;
    w_collide(f, i, before, delta, C_PLAYER_WIDTH, body_height(f, k), 0, 0.0, -1, out, &contact, &ground);
    return ground != 0;
}

/* Combat._server_tick and _server_tick_mixed, after the sliding part */
static inline FT_HD void server_tick_body(FS *f, int i, int s, int any_jumped) {
    size_t k = IX(i, s);
    double *vel = f->server_vel + 3 * k;
    u8 was_ground = f->server_ground[k];
    u8 body = f->on_ground[k];
    double vy = vel[1];
    u8 jumped = f->jumped[k];
    u8 settled = (was_ground && vy <= 0.0) || (body && vy < 0.0);
    int lift = f->mixed ? f->seat_vanilla[s] : f->all_vanilla;
    if (lift) {
        u8 reaches = copy_reaches_floor(f, i, s, vy, body, was_ground);
        u8 settled_v = (was_ground && vy <= 0.0) || (body && reaches && vy < 0.0);
        double y = settled_v ? 0.0 : vy;
        u8 lifted = was_ground && f->was_ground[k] && !body && f->moved_y[k] > 0.0;
        u8 late = jumped && f->was_still[k];
        u8 due = (lifted && !late) || f->lift_pending[k];
        f->lift_pending[k] = late;
        double new_y = (y - C_GRAVITY) * C_VERTICAL_DRAG;
        vel[1] = due ? max2(y, C_JUMP_MIN_SPEED) : new_y;
        f->server_ground[k] = (settled_v && !due) && (body || late);
    } else {
        double y = settled ? 0.0 : vy;
        if (f->mixed) {
            y = jumped ? max2(y, C_JUMP_MIN_SPEED) : y;
            f->lift_pending[k] = 0;
        } else if (any_jumped) {
            y = jumped ? max2(y, C_JUMP_MIN_SPEED) : y;
        }
        u8 ground = settled && !jumped && body;
        vel[1] = (y - C_GRAVITY) * C_VERTICAL_DRAG;
        f->server_ground[k] = ground;
    }
    if (f->mixed || f->all_vanilla) {
        f->was_ground[k] = body;
        const double *lm = f->last_move + 3 * k;
        f->was_still[k] = lm[0] * lm[0] + lm[1] * lm[1] + lm[2] * lm[2] < 1e-12;
    }
}

/* Combat._world_contacts for one body. Writes the contact flags and returns in_lava | in_fire << 1. */
static inline FT_HD int world_contacts(FS *f, int i, int s) {
    size_t k = IX(i, s);
    double height = f->sneak[k] ? C_SNEAK_HEIGHT : C_PLAYER_HEIGHT;
    double eye = f->sneak[k] ? C_SNEAK_EYE : C_EYE_HEIGHT;
    const double *pos = f->pos + 3 * k;
    uint8_t flags;
    double depth[2], flow[6];
    int32_t count[2];
    w_fluid(f, i, pos, C_PLAYER_WIDTH, height, eye, -1, &flags, depth, flow, count);
    uint8_t contact = w_contact(f, i, pos, C_PLAYER_WIDTH, height);
    u8 in_water = (flags & 1) != 0, in_lava = (flags & 2) != 0, web = (contact & 1) != 0;
    u8 in_fire = (contact & 2) != 0 && !in_water && !in_lava;
    f->in_water[k] = in_water;
    f->in_lava[k] = in_lava;
    f->in_web[k] = web;
    f->eyes_in_water[k] = (flags & 4) != 0;
    f->no_crit[k] = in_water || web;
    if (f->no_crit[k]) f->fall[k] = 0.0;
    if (in_lava) f->fall[k] *= 0.5;
    return in_lava | (in_fire << 1);
}

/* Combat._burn. tmp holds 2 bytes a body: the due and rising masks, then the raised flags. */
static FT_HD void burn(FS *f, const u8 *in_lava, const u8 *in_fire, u8 *tmp, Hurt *h) {
    int n = f->n;
    size_t nb = (size_t)n * 2;
    u8 *raised = tmp + nb;
    int lit_any = 0, due_any = 0;
    for (size_t k = 0; k < nb; k++) if (f->fire[k] > 0) { lit_any = 1; break; }
    if (lit_any) {
        u8 *due = tmp;
        for (size_t k = 0; k < nb; k++) {
            due[k] = f->fire[k] > 0 && f->fire[k] % C_FIRE_PERIOD == 0 && !in_lava[k];
            due_any |= due[k];
        }
        if (due_any) hurt_many(f, due, C_BURN_DAMAGE, K_ON_FIRE, h);
        for (size_t k = 0; k < nb; k++) {
            u8 running = f->fire[k] > 0 && !in_lava[k] && !in_fire[k];
            if (running) {
                f->fire[k] -= 1;
                if (f->fire[k] == 0) f->fire[k] = C_FIRE_REST;
            }
        }
    }
    int lava_any = 0, fire_any = 0;
    for (size_t k = 0; k < nb; k++) { lava_any |= in_lava[k]; fire_any |= in_fire[k]; raised[k] = 0; }
    if (lava_any) {
        hurt_many(f, in_lava, C_LAVA_DAMAGE, K_LAVA, h);
        for (int s = 0; s < 2; s++)
            for (int i = 0; i < n; i++)
                if (in_lava[IX(i, s)]) {
                    i64 before = f->fire[IX(i, s)];
                    ignite(f, IX(i, s), C_LAVA_IGNITE);
                    raised[IX(i, s)] = f->fire[IX(i, s)] > before;
                }
    }
    if (fire_any) {
        hurt_many(f, in_fire, C_FIRE_BLOCK_DAMAGE, K_IN_FIRE, h);
        u8 *rising = tmp;
        for (int i = 0; i < n; i++) {
            for (int s = 0; s < 2; s++) {
                size_t k = IX(i, s);
                rising[k] = in_fire[k] && f->fire[k] < 0;
                u8 growing = in_fire[k] && f->fire[k] > 0 && f->ticks[i] % 2 == 1;
                if (rising[k]) f->fire[k] += 1;
                if (growing) f->fire[k] += 1;
                raised[k] |= rising[k] | growing;
            }
        }
        for (int s = 0; s < 2; s++)
            for (int i = 0; i < n; i++)
                if (rising[IX(i, s)] && f->fire[IX(i, s)] == 0) ignite(f, IX(i, s), C_FIRE_BLOCK_IGNITE);
    }
    /* water puts a fire out after the effects that light or feed it, then a body neither on fire nor just lit rests */
    int burning = 0;
    for (size_t k = 0; k < nb; k++) {
        if (FT_WORLD(f) && f->in_water[k] && f->fire[k] > 0) f->fire[k] = 0;
        if (f->fire[k] <= 0 && !raised[k]) f->fire[k] = C_FIRE_REST;
        burning |= f->fire[k] > 0 || f->fire[k] != C_FIRE_REST;
    }
    FT_FLAG(f, burning) = burning;
}

/* Combat._land */
static FT_HD void land(FS *f, const u8 *landed, Hurt *h) {
    int n = f->n;
    for (int seat = 0; seat < 2; seat++) {
        int any = 0;
        for (int i = 0; i < n; i++) {
            size_t k = IX(i, seat);
            double amount = max2(floor(f->fall[k] + C_FALL_EPSILON - C_SAFE_FALL), 0.0);
            h->mask[i] = landed[k] && amount > 0.0;
            h->raw[i] = amount;
            any |= h->mask[i];
        }
        if (!any) continue;
        hurt_batch(f, seat, K_FALL, h);
        for (int i = 0; i < n; i++) f->env_damage[IX(i, seat)] += h->dealt[i];
    }
}

/* combat.centimetres: Math.round((float)distance * 100F) */
static inline FT_HD double centimetres(double distance) {
    float scaled = (float)distance * 100.0f;
    return floor((double)scaled + 0.5);
}

/* combat.distance_exhaustion: rate * cm * 0.01 in float */
static inline FT_HD double distance_exhaustion(double rate, double cm) {
    float amount = ((float)rate * (float)cm) * (float)C_EXHAUST_CM;
    return (double)amount;
}

/* Combat._food_tick for one arena, up to the starvation hurt. Returns 1 when a body starves this tick. */
static inline FT_HD int food_body(FS *f, int i, int any_jumped, int natural, u8 *starve_due) {
    int starve_any = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        double x = f->pos[3 * k], z = f->pos[3 * k + 2];
        double dx = x - f->last_xz[2 * k], dz = z - f->last_xz[2 * k + 1];
        f->last_xz[2 * k] = x;
        f->last_xz[2 * k + 1] = z;
        double ex = f->exhaustion[k];
        u8 ground = f->on_ground[k];
        (void)any_jumped;
        /* Combat._food_tick: the server's jump, then the water or the sprint distance, all in the game's floats */
        if (f->food_ground[k] && !ground && f->moved_y[k] > 0.0)
            ex += f->sprinting[k] ? C_EXHAUST_SPRINT_JUMP : C_EXHAUST_JUMP;
        double flat = centimetres(sqrt(dx * dx + dz * dz));
        u8 wet = FT_WORLD(f) ? f->in_water[k] : 0;
        if (wet) {
            double dy = f->moved_y[k];
            u8 deep = f->swimming[k] || f->eyes_in_water[k];
            double spatial = centimetres(sqrt((dx * dx + dy * dy) + dz * dz));
            ex += distance_exhaustion(C_EXHAUST_SWIM, deep ? spatial : flat);
        } else if (ground && f->sprinting[k]) {
            ex += distance_exhaustion(C_EXHAUST_SPRINT, flat);
        }
        f->food_ground[k] = ground;
        if (ex > C_EXHAUSTION_STEP) {
            ex -= C_EXHAUSTION_STEP;
            if (f->saturation[k] > 0.0) f->saturation[k] = max2(f->saturation[k] - 1.0, 0.0);
            else f->food[k] = imax(f->food[k] - 1, 0);
        }
        u8 alive = f->hp[k] > 0.0;
        u8 injured = alive && f->hp[k] < C_MAX_HEALTH;
        u8 fast = natural && injured && f->saturation[k] > 0.0 && f->food[k] >= C_START_FOOD;
        u8 slow = natural && injured && !fast && f->food[k] >= C_SLOW_REGEN_FOOD;
        u8 starving = !fast && !slow && f->food[k] <= 0;
        u8 ticking = fast || slow || starving;
        f->food_timer[k] = ticking ? f->food_timer[k] + 1 : 0;
        if (fast && f->food_timer[k] >= C_FAST_REGEN_TICKS) {
            double spent = min2(f->saturation[k], 6.0);
            f->hp[k] = min2(f->hp[k] + spent / 6.0, C_MAX_HEALTH);
            ex += spent;
            f->food_timer[k] = 0;
        }
        if (slow && f->food_timer[k] >= C_SLOW_REGEN_TICKS) {
            f->hp[k] = min2(f->hp[k] + 1.0, C_MAX_HEALTH);
            ex += C_SLOW_REGEN_EXHAUSTION;
            f->food_timer[k] = 0;
        }
        starve_due[k] = 0;
        if (starving && f->food_timer[k] >= C_STARVE_TICKS) {
            f->food_timer[k] = 0;
            starve_due[k] = f->hp[k] > 1.0;
            starve_any = 1;
        }
        f->exhaustion[k] = ex;
    }
    return starve_any;
}

#ifndef FT_GPU
/* Combat._food_tick */
static void food_tick(FS *f, u8 *tmp, Hurt *h) {
    int n = f->n, par = f->threads_ok;
    size_t nb = (size_t)n * 2;
    int any_jumped = 0;
    for (size_t k = 0; k < nb; k++) any_jumped |= f->jumped[k];
    int natural = f->natural_regen;
    int starve_any = 0;
    u8 *starve_due = tmp;
#pragma omp parallel for schedule(static) if (par) reduction(| : starve_any)
    for (int i = 0; i < n; i++) starve_any |= food_body(f, i, any_jumped, natural, starve_due);
    if (starve_any) hurt_many(f, starve_due, 1.0, K_STARVE, h);
}
#endif

/* Combat._sync_speed */
static FT_HD void sync_speed(FS *f) {
    size_t nb = (size_t)f->n * 2;
    for (size_t k = 0; k < nb; k++) {
        size_t e = (size_t)E_NUM * k + E_SPEED;
        f->speed_level[k] = f->effect_time[e] > 0 ? f->effect_amp[e] + 1 : 0;
    }
}

/* Combat._effects_tick */
static FT_HD void effects_tick(FS *f, u8 *tmp, Hurt *h) {
    int n = f->n;
    size_t nb = (size_t)n * 2;
    int regen_any = 0, poison_any = 0;
    for (size_t k = 0; k < nb; k++) {
        regen_any |= f->effect_time[(size_t)E_NUM * k + E_REGENERATION] != 0;
        poison_any |= f->effect_time[(size_t)E_NUM * k + E_POISON] != 0;
    }
    if (regen_any) {
        for (size_t k = 0; k < nb; k++) {
            i64 t = f->effect_time[(size_t)E_NUM * k + E_REGENERATION];
            i64 amp = imax(f->effect_amp[(size_t)E_NUM * k + E_REGENERATION], 0);
            i64 period = imax(amp >= 64 ? 0 : ((i64)C_REGEN_PERIOD >> amp), 1);
            if (t > 0 && t % period == 0 && f->hp[k] > 0.0) f->hp[k] = min2(f->hp[k] + 1.0, C_MAX_HEALTH);
        }
    }
    if (poison_any) {
        u8 *due = tmp;
        int any = 0;
        for (size_t k = 0; k < nb; k++) {
            i64 t = f->effect_time[(size_t)E_NUM * k + E_POISON];
            i64 amp = imax(f->effect_amp[(size_t)E_NUM * k + E_POISON], 0);
            i64 period = imax(amp >= 64 ? 0 : ((i64)C_POISON_PERIOD >> amp), 1);
            due[k] = t > 0 && t % period == 0 && f->hp[k] > 1.0;
            any |= due[k];
        }
        if (any) hurt_many(f, due, 1.0, K_MAGIC, h);
    }
    int speed_ended = 0, live = 0;
    for (size_t k = 0; k < nb; k++) {
        for (int e = 0; e < E_NUM; e++) {
            size_t j = (size_t)E_NUM * k + e;
            u8 running = f->effect_time[j] > 0;
            if (running) f->effect_time[j] -= 1;
            if (f->stored_time[j] > 0) f->stored_time[j] -= 1;
            if (running && f->effect_time[j] == 0) {
                if (e == E_ABSORPTION) {
                    double amount = C_ABSORPTION_PER_LEVEL * (double)(f->effect_amp[j] + 1);
                    f->absorption[k] = pymax(f->absorption[k] - amount, 0.0);
                }
                f->effect_amp[j] = f->stored_amp[j];
                f->effect_time[j] = f->stored_time[j];
                f->stored_amp[j] = -1;
                f->stored_time[j] = 0;
                if (e == E_SPEED) speed_ended = 1;
            }
        }
    }
    if (speed_ended) sync_speed(f);
    for (size_t j = 0; j < nb * E_NUM; j++) if (f->effect_time[j]) { live = 1; break; }
    FT_FLAG(f, effects_live) = live;
}

/* the sliding server copy of Combat._server_tick for one arena. Returns 1 when a copy still moves. */
static inline FT_HD int after_slide_body(FS *f, int i) {
    int moving_any = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        double *vel = f->server_vel + 3 * k;
        double vx = vel[0], vz = vel[2];
        u8 moving = vx * vx + vz * vz >= C_TINY_SPEED_SQUARED;
        double drag = (f->server_ground[k] ? C_GROUND_DRAG : C_AIR_DRAG) * (double)moving;
        vel[0] = vx * drag;
        vel[2] = vz * drag;
        moving_any |= moving;
    }
    return moving_any;
}

/* the rest of Combat._server_tick, the fall distance and the world contacts of one arena */
static inline FT_HD void after_server_body(FS *f, int i, int any_jumped, u8 *in_lava, u8 *in_fire) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        server_tick_body(f, i, s, any_jumped);
        f->fall[k] -= min2(f->moved_y[k], 0.0);
        in_lava[k] = in_fire[k] = 0;
        if (FT_WORLD(f)) {
            int c = world_contacts(f, i, s);
            in_lava[k] = (u8)(c & 1);
            in_fire[k] = (u8)((c >> 1) & 1);
        }
    }
}

/* Combat.after_move's landing test for one arena. Returns 1 when a body landed from a fall. */
static inline FT_HD int after_landed_body(FS *f, int i, u8 *landed) {
    int any = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        landed[k] = f->on_ground[k] && f->fall[k] > C_SAFE_FALL;
        any |= landed[k];
    }
    return any;
}

static inline FT_HD void after_fall_body(FS *f, int i) {
    for (int s = 0; s < 2; s++) f->fall[IX(i, s)] *= (double)!f->on_ground[IX(i, s)];
}

#ifndef FT_GPU
/* Combat.after_move */
static void stage_after(FS *f, u8 *tmp, Hurt *h) {
    int n = f->n, par = f->threads_ok;
    size_t nb = (size_t)n * 2;
    u8 *in_lava = tmp, *in_fire = tmp + nb, *landed = tmp + 2 * nb, *work = tmp + 3 * nb;
    int any_jumped = 0;
    for (size_t k = 0; k < nb; k++) any_jumped |= f->jumped[k];
    /* _server_tick: the sliding server copy */
    if (f->copy_sliding) {
        int moving_any = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : moving_any)
        for (int i = 0; i < n; i++) moving_any |= after_slide_body(f, i);
        f->copy_sliding = moving_any;
    }
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) after_server_body(f, i, any_jumped, in_lava, in_fire);
    if (f->burning || f->has_world) burn(f, in_lava, in_fire, work, h);
    int landed_any = 0;
    for (int i = 0; i < n; i++) landed_any |= after_landed_body(f, i, landed);
    if (landed_any) land(f, landed, h);
    for (int i = 0; i < n; i++) after_fall_body(f, i);
    if (f->hunger) food_tick(f, work, h);
    if (f->effects_live) effects_tick(f, work, h);
}

/* Items.collect when nothing is in reach: 1 when done, 0 when Python must collect */
static int stage_collect_idle(FS *f) {
    if (!FT_WORLD(f)) return 1;
    for (int i = 0; i < f->n; i++) {
        const Arena *a = arena_of(f, i);
        if (!a->nitems) continue;
        for (int s = 0; s < 2; s++) {
            size_t k = IX(i, s);
            double w = C_PLAYER_WIDTH, hgt = body_height(f, k);
            uint8_t out = 0;
            void *one[1] = {f->arenas[i]};
            pickup_ready_many(one, 1, 1, f->pos + 3 * k, &w, &hgt, &out);
            if (out && f->hp[k] > 0.0) return 0;
        }
    }
    return 1;
}

/* Sim._step_arrows when no arrow is in the air or in the ground: 1 when done, 0 when Python must step arrows */
static int stage_arrows_idle(FS *f) {
    if (no_ranged(f)) return 1;
    size_t n = (size_t)f->n;
    for (size_t k = 0; k < 24 * n; k++) if (f->stuck_on[k]) return 0;
    for (size_t k = 0; k < 12 * n; k++) if (f->arrow_on[k]) return 0;
    return 1;
}

#endif

/* Sim._advance_timers for one arena */
static inline FT_HD void timers_body(FS *f, int i) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        f->attack_ticks[k] += 1.0;
        f->hurt_timer[k] = imax(f->hurt_timer[k] - 1, 0);
        f->shield_disabled[k] = imax(f->shield_disabled[k] - 1, 0);
        f->reload_delay[k] = imax(f->reload_delay[k] - 1, 0);
        f->followup[k] = imax(f->followup[k] - 1, 0);
    }
    f->ticks[i] += 1;
}

/* Perception.after_step for one arena */
static inline FT_HD void after_step_body(FS *f, int i, int ticks) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s), o = IX(i, 1 - s);
        f->since_hit[k] += ticks;
        f->since_hurt[k] += ticks;
        f->since_disabled[k] += ticks;
        f->since_enemy_swing[k] += ticks;
        f->since_whiff[k] += ticks;
        u8 hurt = f->ev[EV_DAMAGE_TAKEN][k] > 0.0;
        u8 hit = (f->ev[EV_HITS][k] + f->ev[EV_ARROW_HITS][k]) > 0.0;
        u8 swung = f->ev[EV_SWINGS][o] > 0.0;
        u8 landed = (f->ev[EV_HITS][o] + f->ev[EV_MELEE_BLOCKED][o]) > 0.0;
        if (f->ev[EV_SHIELD_BREAKS][o] > 0.0) f->since_disabled[k] = 0;
        if (swung) f->since_enemy_swing[k] = 0;
        if (hurt) {
            f->since_hurt[k] = 0;
            f->combo[k] = 0;
            f->fresh_combo[k] = 1;
        }
        if (hit) {
            f->since_hit[k] = 0;
            f->combo[k] = f->fresh_combo[k] ? 1 : f->combo[k] + 1;
            f->fresh_combo[k] = 0;
            if (f->since_whiff[k] <= C_WHIFF_PUNISH_WINDOW) f->since_whiff[k] = C_NEVER;
        }
        if (swung && !landed) f->since_whiff[k] = 0;
        f->enemy_health[k] = max2(f->enemy_health[k] - f->ev[EV_DAMAGE_DEALT][k], 0.0);
        for (int j = 0; j < A_NUM_HEADS; j++) f->last_action[(size_t)A_NUM_HEADS * k + j] = act_of(f, k)[j];
    }
}

#ifndef FT_GPU
/* Sim._advance_timers */
static void stage_timers(FS *f) {
    int n = f->n, par = f->threads_ok;
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) timers_body(f, i);
}

/* Perception.after_step */
static void after_step(FS *f, int ticks) {
    int n = f->n, par = f->threads_ok;
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) after_step_body(f, i, ticks);
}

/* Sim.update_sight: WorldView.update_all (see_many) and Perception.refresh, per arena. The order inside an arena
   is NumPy's (both seats see, then both seats' sight lines), and arenas do not share memory. */
static void sight_arena(FS *f, int i, int r) {
    double eyes[6], yaw[2] = {f->yaw[IX(i, 0)], f->yaw[IX(i, 1)]}, pitch[2] = {f->pitch[IX(i, 0)], f->pitch[IX(i, 1)]};
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        eyes[3 * s] = f->pos[3 * k];
        eyes[3 * s + 1] = f->pos[3 * k + 1] + body_eye(f, k);
        eyes[3 * s + 2] = f->pos[3 * k + 2];
    }
    for (int s = 0; s < 2; s++) w_see(f->arenas[i], s, eyes[3 * s], eyes[3 * s + 1], eyes[3 * s + 2], yaw[s], pitch[s], r);
    /* Perception.refresh: the four sight lines of each seat */
    double targets[2 * C_SIGHT_LINES * 3];
    double half = C_PLAYER_WIDTH / 2.0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s), o = IX(i, 1 - s);
        double look[3];
        look_of(f, k, look);
        const double *e = eyes + 3 * s;
        double lo[3] = {f->pos[3 * o] + -half, f->pos[3 * o + 1] + 0.0, f->pos[3 * o + 2] + -half};
        double hi[3] = {f->pos[3 * o] + half, f->pos[3 * o + 1] + C_PLAYER_HEIGHT, f->pos[3 * o + 2] + half};
        if (f->any_sneak) hi[1] = f->pos[3 * o + 1] + body_height(f, o);
        double near = 0, far = 0;
        for (int c = 0; c < 3; c++) {
            double step = fabs(look[c]) < 1e-9 ? 1e-9 : look[c];
            double t1 = (lo[c] - e[c]) / step, t2 = (hi[c] - e[c]) / step;
            double mn = min2(t1, t2), mx = max2(t1, t2);
            if (c == 0) { near = mn; far = mx; }
            else { near = max2(near, mn); far = min2(far, mx); }
        }
        double entry = max2(near, 0.0);
        int aimed = far >= entry && entry <= C_CROSSHAIR_REACH;
        double *t = targets + 3 * C_SIGHT_LINES * s;
        for (int l = 0; l < C_SIGHT_LINES; l++)
            for (int c = 0; c < 3; c++) t[3 * l + c] = f->pos[3 * o + c];
        t[1] += C_CHEST_HEIGHT;
        t[3 + 1] += body_eye(f, o);
        t[6 + 1] += C_FEET_HEIGHT;
        t[9 + 1] += C_CHEST_HEIGHT;
        if (aimed)
            for (int c = 0; c < 3; c++) t[9 + c] = e[c] + look[c] * entry;
    }
    int32_t row = i;
    see_lines_many(f->arenas, &row, 1, 2, eyes, yaw, pitch, targets, C_SIGHT_LINES);
    for (int s = 0; s < 2; s++) {
        const Mem *t = seat_mem(f->arenas[i], s);
        if (t->line_bits & ((1u << C_BODY_LINES) - 1)) {
            size_t k = IX(i, s), o = IX(i, 1 - s);
            for (int c = 0; c < 3; c++) {
                f->seen_pos[3 * k + c] = f->pos[3 * o + c];
                f->seen_move[3 * k + c] = f->last_move[3 * o + c];
            }
        }
    }
}

static void stage_sight(FS *f, int r) {
    int n = f->n, par = f->sight_par;
    ensure_trig(f);
    if (r > SIGHT_MAX) r = SIGHT_MAX;
    sight_build(r);
    f->any_sneak = 0;
    for (size_t k = 0; k < (size_t)n * 2; k++) if (f->sneak[k]) { f->any_sneak = 1; break; }
#pragma omp parallel for schedule(dynamic, 8) if (par)
    for (int i = 0; i < n; i++) sight_arena(f, i, r);
}
#endif
