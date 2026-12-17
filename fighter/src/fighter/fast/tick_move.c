/* movement.move_bodies in C (included by fast.c after tick.c). */

/* What movement.Sense reads for one body. */
typedef struct {
    u8 web, water, lava, fluid, eye_water;
    double depth;
    double flow[6];
    int32_t count[2];
} SenseB;

/* movement.Sense.__init__ for one body */
static FT_HD void sense_body(const FS *f, int i, int s, SenseB *out) {
    size_t k = IX(i, s);
    const double *pos = f->pos + 3 * k;
    double h = body_height(f, k), e = body_eye(f, k), w = f->width[k];
    memset(out, 0, sizeof *out);
    out->web = (w_contact(f, i, pos, w, h) & 1) != 0;
    if (!f->world_fluids) return;
    uint8_t flags;
    double depth[2];
    double lifted[3] = {pos[0], pos[1], pos[2]};
    if (f->mixed) {
        double inset = f->seat_vanilla[s] ? 0.0 : C_MINEFLAYER_FLUID_INSET;
        lifted[1] += inset;
        /* a mineflayer body senses fluids by its own client's rule, the world's code 3 */
        int sense = f->model_codes[k] == 1 ? 3 : (int)f->model_codes[k];
        w_fluid(f, i, lifted, w, h - 2.0 * inset, e - inset, sense, &flags, depth, out->flow, out->count);
    } else if (f->all_vanilla) {
        w_fluid(f, i, pos, w, h, e, -1, &flags, depth, out->flow, out->count);
    } else {
        lifted[1] += C_MINEFLAYER_FLUID_INSET;
        w_fluid(f, i, lifted, w, h - 2.0 * C_MINEFLAYER_FLUID_INSET, e - C_MINEFLAYER_FLUID_INSET, 3, &flags, depth,
                out->flow, out->count);
    }
    out->water = (flags & 1) != 0;
    out->lava = (flags & 2) != 0 && !out->water;
    out->fluid = out->water || out->lava;
    out->eye_water = (flags & 4) != 0;
    out->depth = out->water ? depth[0] : depth[1];
}

/* movement._flow_push for one body and one fluid */
static FT_HD void flow_push(double *vel, const double *flow, int32_t count, double scale, int vanilla) {
    int live = count > 0 && (fabs(flow[0]) + fabs(flow[1]) + fabs(flow[2])) > 0.0;
    if (!live) return;
    if (!vanilla) {
        double norm = sqrt(flow[0] * flow[0] + flow[1] * flow[1] + flow[2] * flow[2]);
        for (int c = 0; c < 3; c++) vel[c] += flow[c] / norm * scale;
        return;
    }
    double push[3];
    for (int c = 0; c < 3; c++) push[c] = flow[c] / (double)count * scale;
    double size = sqrt(push[0] * push[0] + push[1] * push[1] + push[2] * push[2]);
    int slow = fabs(vel[0]) < C_TINY_VELOCITY && fabs(vel[2]) < C_TINY_VELOCITY;
    if (slow && size < C_MIN_FLOW_PUSH && size > 0.0)
        for (int c = 0; c < 3; c++) push[c] = push[c] / size * C_MIN_FLOW_PUSH;
    for (int c = 0; c < 3; c++) vel[c] = vel[c] + push[c];
}

/* movement._cut_tiny for one body under one client rule */
static inline FT_HD void cut_tiny(double *v, int vanilla) {
    if (vanilla) {
        int moving = v[0] * v[0] + v[2] * v[2] >= C_TINY_HORIZONTAL_SQ;
        if (!moving) {
            v[0] *= 0.0;
            v[2] *= 0.0;
        }
    } else {
        v[0] *= (double)(fabs(v[0]) >= C_TINY_VELOCITY);
        v[2] *= (double)(fabs(v[2]) >= C_TINY_VELOCITY);
    }
    if (!(fabs(v[1]) >= C_TINY_VELOCITY)) v[1] *= 0.0;
}

/* movement._wall_stop for one blocked body */
static inline FT_HD void wall_stop(FS *f, size_t k, double mx, double mz, double wx, double wz) {
    double wish = wx * wx + wz * wz;
    double moved = mx * mx + mz * mz;
    int aligned = wx * mx + wz * mz > C_MINOR_WALL_COSINE * sqrt(wish * moved);
    u8 stop = !((wish >= 1e-5) && (moved >= 1e-5) && aligned);
    stop = stop && !f->swimming[k];
    f->wall_block[k] = stop;
    f->sprinting[k] &= !stop;
}

/* movement._edge_guard for one body */
static FT_HD void edge_guard(const FS *f, int i, int s, double *delta, double height) {
    size_t k = IX(i, s);
    double down[3] = {0.0, -C_STEP_HEIGHT, 0.0};
    const double *pos = f->pos + 3 * k;
    int model = body_model(f, k);
    static const int groups[3][2] = {{0, -1}, {2, -1}, {0, 2}};
    for (int g = 0; g < 3; g++) {
        for (int step = 0; step < C_EDGE_MAX_STEPS; step++) {
            double trial[3] = {0.0, 0.0, 0.0};
            for (int j = 0; j < 2; j++) if (groups[g][j] >= 0) trial[groups[g][j]] = delta[groups[g][j]];
            if (!(fabs(trial[0]) + fabs(trial[2]) > 0.0)) break;
            double probe[3] = {pos[0] + trial[0], pos[1] + trial[1], pos[2] + trial[2]};
            double landed[3];
            uint8_t contact, ground;
            w_collide(f, i, probe, down, f->width[k], height, 0, 0.0, model, landed, &contact, &ground);
            if (!(landed[1] - probe[1] <= -C_STEP_HEIGHT + 1e-9)) break;
            for (int j = 0; j < 2; j++) {
                int axis = groups[g][j];
                if (axis < 0) continue;
                double value = delta[axis];
                double sign = value > 0 ? 1.0 : (value < 0 ? -1.0 : value);
                delta[axis] = fabs(value) < C_EDGE_STEP ? 0.0 : value - sign * C_EDGE_STEP;
            }
        }
    }
}

/* movement._hop for one wet blocked body */
static FT_HD void hop(FS *f, int i, int s, double moved_y, double height) {
    size_t k = IX(i, s);
    double *vel = f->vel + 3 * k;
    const double *pos = f->pos + 3 * k;
    double offset[3] = {vel[0], vel[1] + C_HOP_CLEARANCE - moved_y, vel[2]};
    double out[3];
    uint8_t contact, ground;
    int model = body_model(f, k);
    w_collide(f, i, pos, offset, f->width[k], height, 0, 0.0, model, out, &contact, &ground);
    if (contact != 0) return;
    double moved[3] = {pos[0] + offset[0], pos[1] + offset[1], pos[2] + offset[2]};
    uint8_t flags;
    double depth[2], flow[6];
    int32_t count[2];
    w_fluid(f, i, moved, f->width[k], height, body_eye(f, k), model, &flags, depth, flow, count);
    if (flags & 3) return;
    vel[1] = C_HOP_VELOCITY;
}

/* Per body values that move_bodies carries between its loops. */
typedef struct {
    u8 *grounded, *run, *held, *takeoff, *pull, *blocked;
    double *input_x, *input_z, *sin_y, *cos_y, *moved_y;
    SenseB *sense;
} Move;

/* bits of the per arena move results that the loops OR together */
#define MV_SPEED 1
#define MV_HELD 2
#define MV_PENDING 4
#define MV_TAKEOFF 8
#define MV_BOOST 16
#define MV_FLUID 32
#define MV_LIVE 64
#define MV_SWIM 128
#define MV_JUMPED 256

/* the serial prelude of move_bodies for one arena: any speed effect, the jump key. Returns MV_SPEED, MV_HELD. */
static inline FT_HD int move_pre_body(FS *f, int i, Move *mv) {
    int bits = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        if (f->speed_level[k]) bits |= MV_SPEED;
        mv->held[k] = act_of(f, k)[A_JUMP] == 1;
        if (mv->held[k]) bits |= MV_HELD;
    }
    return bits;
}

/* move_bodies' first loop for one arena: pending knockback, fluids, tiny velocity cut, sprint state, input
   acceleration, the jump up to the takeoff. Returns MV_PENDING, MV_TAKEOFF, MV_BOOST, MV_FLUID. */
static inline FT_HD int move_input_body(FS *f, int i, const u8 *in_use, Move *mv, int pending_in, int jumping,
                                        int speed_any) {
    int bits = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        double *vel = f->vel + 3 * k;
        const i64 *a = act_of(f, k);
        /* _deliver_pending */
        if (pending_in) {
            if (f->pending_ticks[k] > 0) {
                f->pending_ticks[k] -= 1;
                if (f->pending_ticks[k] == 0)
                    for (int c = 0; c < 3; c++) vel[c] = f->pending[3 * k + c];
            }
            if (f->pending_ticks[k] > 0) bits |= MV_PENDING;
        }
        int vanilla = f->mixed ? f->seat_vanilla[s] : f->all_vanilla;
        SenseB *sn = mv->sense + k;
        if (FT_WORLD(f)) {
            sense_body(f, i, s, sn);
            if (sn->fluid) bits |= MV_FLUID;
            flow_push(vel, sn->flow, sn->count[0], C_WATER_FLOW_PUSH, vanilla);
            flow_push(vel, sn->flow + 3, sn->count[1], C_LAVA_FLOW_PUSH, vanilla);
        } else {
#ifndef FT_GPU
            memset(sn, 0, sizeof *sn);
#endif
            /* (the GPU build has no world: its sense scratch is zeroed once when it is made and never written) */
        }
        cut_tiny(vel, vanilla);
        u8 grounded = f->on_ground[k];
        mv->grounded[k] = grounded;
        double forward = FORWARD_VALUES[a[A_FORWARD]];
        u8 was_running = f->sprint_held[k];
        /* _sprint_state */
        u8 key = a[A_SPRINT] == 1 && forward > 0.0 && !f->wall_block[k] && !f->sneak[k];
        /* item use blocks a new sprint and lets a running one go on, on both clients */
        key = key && (f->sprint_held[k] || !in_use[k]);
        if (f->mixed) {
            if (f->hunger) key = key && (!vanilla || f->food[k] > C_SPRINT_MIN_FOOD);
        } else {
            if (f->hunger && f->all_vanilla) key = key && f->food[k] > C_SPRINT_MIN_FOOD;
        }
        if (FT_WORLD(f)) {
            u8 under = (vanilla ? f->eye_was_wet[k] : sn->eye_water) && sn->water;
            key = key && !(sn->water && !under);
        }
        u8 start = key && !f->sprint_held[k];
        f->sprinting[k] = (f->sprinting[k] || start) && key;
        f->sprint_held[k] = key;
        u8 run = f->sprint_restart ? key : f->sprinting[k];
        mv->run[k] = run;
        /* acceleration */
        double accel;
        if (speed_any) {
            double walk = C_MOVEMENT_SPEED * (1.0 + C_SPEED_PER_LEVEL * (double)f->speed_level[k]);
            accel = grounded ? walk * (run ? C_SPRINT_MULTIPLIER : 1.0) : (run ? C_AIR_ACCEL_SPRINT : C_AIR_ACCEL);
        } else {
            accel = GROUND_ACCEL[grounded][run];
        }
        if (FT_WORLD(f) && sn->fluid) accel = C_FLUID_ACCEL;
        u8 slow = vanilla ? f->sneak_slow[k] : f->sneak[k];
        int mode = (int)in_use[k] + 2 * (int)slow;
        f->sneak_slow[k] = f->sneak[k];
        double move_f = MOVE_FORWARD[a[A_FORWARD]][a[A_STRAFE]][mode];
        double move_s = MOVE_STRAFE[a[A_FORWARD]][a[A_STRAFE]][mode];
        double sin_y = f->sin_yaw[k], cos_y = f->cos_yaw[k];
        double input_x = -sin_y * move_f - cos_y * move_s;
        double input_z = cos_y * move_f - sin_y * move_s;
        mv->input_x[k] = input_x;
        mv->input_z[k] = input_z;
        mv->sin_y[k] = sin_y;
        mv->cos_y[k] = cos_y;
        vel[0] += input_x * accel;
        vel[2] += input_z * accel;
        (void)was_running;
        /* _jump, up to the takeoff */
        mv->takeoff[k] = 0;
        if (jumping) {
            i64 cooldown = imax(f->jump_cooldown[k] - 1, 0);
            u8 held = mv->held[k];
            u8 takeoff = held && grounded && cooldown == 0;
            if (FT_WORLD(f)) {
                u8 swim = held && sn->fluid && !(grounded && sn->depth <= C_FLUID_JUMP_DEPTH);
                if (swim) vel[1] += C_FLUID_JUMP;
                takeoff = takeoff && !swim;
            }
            mv->takeoff[k] = takeoff;
            if (takeoff) {
                bits |= MV_TAKEOFF;
                if (run) bits |= MV_BOOST;
            }
            f->jump_cooldown[k] = takeoff ? C_JUMP_COOLDOWN : (held ? cooldown : 0);
        }
        mv->pull[k] = (u8)was_running; /* kept for the swim pull */
    }
    return bits;
}

/* move_bodies' second loop for one arena: the takeoff, the sprint jump boost, the swimming state.
   Returns MV_LIVE, MV_SWIM and MV_JUMPED (body.jumped set, for after_move's any). */
static inline FT_HD int move_jump_body(FS *f, int i, Move *mv, int jumping, int any_takeoff, int any_boost,
                                       int vanilla_swims) {
    int bits = 0;
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        double *vel = f->vel + 3 * k;
        if (jumping) {
            u8 takeoff = mv->takeoff[k];
            if (any_takeoff) {
                if (takeoff) vel[1] = max2(C_JUMP_VELOCITY, vel[1]);
                if (any_boost) {
                    u8 boost = takeoff && mv->run[k];
                    vel[0] -= (double)boost * mv->sin_y[k] * C_SPRINT_JUMP_BOOST;
                    vel[2] += (double)boost * mv->cos_y[k] * C_SPRINT_JUMP_BOOST;
                }
            }
            f->jumped[k] = takeoff;
            if (f->jump_cooldown[k]) bits |= MV_LIVE;
        } else {
            f->jumped[k] = 0;
        }
        if (f->jumped[k]) bits |= MV_JUMPED;
        if (vanilla_swims) {
            /* _swim_pull, the swimming state */
            SenseB *sn = mv->sense + k;
            u8 was_running = mv->pull[k] && (f->mixed ? (u8)f->seat_vanilla[s] : 1);
            u8 stay = f->swimming[k] && was_running && sn->water;
            u8 begin = !f->swimming[k] && was_running && f->eye_was_wet[k] && sn->water;
            f->swimming[k] = stay || begin;
            if (f->swimming[k]) bits |= MV_SWIM;
        }
    }
    return bits;
}

/* move_bodies' last loop for one arena: the swim pull, the move itself, settle, push apart */
static inline FT_HD void move_body(FS *f, int i, Move *mv, int vanilla_swims, int any_swim) {
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        double *vel = f->vel + 3 * k;
        SenseB *sn = mv->sense + k;
        if (vanilla_swims) {
            if (any_swim) {
                double look_y = -f->sin_pitch[k];
                double rate = look_y < C_SWIM_PULL_DOWN_LOOK ? C_SWIM_PULL_DOWN : C_SWIM_PULL;
                u8 pull = f->swimming[k] && ((look_y <= 0.0) || mv->held[k]);
                u8 rising = f->swimming[k] && !pull;
                if (rising) {
                    double head[3] = {f->pos[3 * k], f->pos[3 * k + 1] + C_SWIM_HEAD_PROBE, f->pos[3 * k + 2]};
                    uint8_t flags;
                    double depth[2], flow[6];
                    int32_t count[2];
                    w_fluid(f, i, head, 1e-3, 1e-3, 1e-3, -1, &flags, depth, flow, count);
                    if (flags & 3) pull = 1;
                }
                vel[1] += pull ? (look_y - vel[1]) * rate : 0.0;
            }
            f->eye_was_wet[k] = sn->eye_water && (f->mixed ? (u8)f->seat_vanilla[s] : 1);
        } else {
            f->eye_was_wet[k] = 0;
            f->swimming[k] = 0;
        }
        for (int c = 0; c < 3; c++) f->before[3 * k + c] = f->pos[3 * k + c];
    }
    /* the move itself */
    for (int s = 0; s < 2; s++) {
        size_t k = IX(i, s);
        double *pos = f->pos + 3 * k, *vel = f->vel + 3 * k;
        double height = body_height(f, k);
        SenseB *sn = mv->sense + k;
        if (!FT_WORLD(f)) {
            /* _move_flat */
            double old_y = pos[1];
            for (int c = 0; c < 3; c++) pos[c] += vel[c];
            u8 landed = pos[1] <= 0.0 && vel[1] <= 0.0;
            pos[1] = max2(pos[1], 0.0);
            vel[1] = landed ? 0.0 : vel[1];
            f->on_ground[k] = landed;
            if (f->has_ceiling) {
                double top = f->ceiling - height;
                if (pos[1] > top) {
                    pos[1] = top;
                    vel[1] = vel[1] > 0.0 ? 0.0 : vel[1];
                }
            }
            double limit = f->arena_half - C_PLAYER_WIDTH / 2.0;
            u8 over_x = fabs(pos[0]) > limit, over_z = fabs(pos[2]) > limit;
            if (over_x || over_z) {
                double cx = min2(max2(pos[0], -limit), limit);
                double cz = min2(max2(pos[2], -limit), limit);
                double moved_x = vel[0] - (pos[0] - cx);
                double moved_z = vel[2] - (pos[2] - cz);
                pos[0] = cx;
                pos[2] = cz;
                if (over_x) vel[0] = 0.0;
                if (over_z) vel[2] = 0.0;
                wall_stop(f, k, moved_x, moved_z, mv->input_x[k], mv->input_z[k]);
            } else {
                f->wall_block[k] = 0;
            }
            mv->moved_y[k] = pos[1] - old_y;
            mv->blocked[k] = 0;
        } else {
            /* _move_world */
            double delta[3] = {vel[0], vel[1], vel[2]};
            if (sn->web) {
                for (int c = 0; c < 3; c++) delta[c] *= WEB_SCALE[c];
                vel[0] = vel[1] = vel[2] = 0.0;
            }
            if (f->sneak[k] && mv->grounded[k] && delta[1] <= 0.0) edge_guard(f, i, s, delta, height);
            double out[3];
            uint8_t contact, ground;
            w_collide(f, i, pos, delta, f->width[k], height, mv->grounded[k], C_STEP_HEIGHT, body_model(f, k), out,
                      &contact, &ground);
            double moved[3] = {out[0] - pos[0], out[1] - pos[1], out[2] - pos[2]};
            for (int c = 0; c < 3; c++) pos[c] = out[c];
            f->on_ground[k] = ground != 0;
            u8 hit_x = (contact & 1) != 0, hit_y = (contact & 2) != 0, hit_z = (contact & 4) != 0;
            if (hit_x) vel[0] = 0.0;
            if (hit_y) vel[1] = 0.0;
            if (hit_z) vel[2] = 0.0;
            u8 blocked = hit_x || hit_z;
            if (blocked) wall_stop(f, k, moved[0], moved[2], mv->input_x[k], mv->input_z[k]);
            else f->wall_block[k] = 0;
            mv->moved_y[k] = moved[1];
            mv->blocked[k] = blocked;
        }
        for (int c = 0; c < 3; c++) f->last_move[3 * k + c] = pos[c] - f->before[3 * k + c];
        /* _settle */
        double drag = mv->grounded[k] ? C_GROUND_DRAG : C_AIR_DRAG;
        if (!(FT_WORLD(f) && sn->fluid)) {
            vel[1] = (vel[1] - C_GRAVITY) * C_VERTICAL_DRAG;
            vel[0] *= drag;
            vel[2] *= drag;
        } else {
            int vanilla = f->mixed ? f->seat_vanilla[s] : f->all_vanilla;
            u8 swimming = mv->run[k] && sn->water && vanilla;
            double water_h = swimming ? C_WATER_SPRINT_DRAG : C_WATER_DRAG;
            u8 shallow = sn->depth <= C_FLUID_JUMP_DEPTH;
            double lava_y = shallow ? C_LAVA_SHALLOW_VERTICAL_DRAG : C_LAVA_DRAG;
            double lava_sink = C_LAVA_SINK + (shallow ? C_WATER_SINK : 0.0);
            double water_y = vel[1] * C_WATER_DRAG - (swimming ? 0.0 : C_WATER_SINK);
            double lava_vy = vel[1] * lava_y - lava_sink;
            double air_y = (vel[1] - C_GRAVITY) * C_VERTICAL_DRAG;
            vel[1] = sn->water ? water_y : (sn->lava ? lava_vy : air_y);
            double horizontal = sn->water ? water_h : (sn->lava ? C_LAVA_DRAG : drag);
            vel[0] *= horizontal;
            vel[2] *= horizontal;
            if (mv->blocked[k]) hop(f, i, s, mv->moved_y[k], height);
        }
        f->moved_y[k] = mv->moved_y[k];
    }
    /* _push_apart */
    {
        size_t k0 = IX(i, 0), k1 = IX(i, 1);
        double dx = f->pos[3 * k1] - f->pos[3 * k0];
        double dy = f->pos[3 * k1 + 1] - f->pos[3 * k0 + 1];
        double dz = f->pos[3 * k1 + 2] - f->pos[3 * k0 + 2];
        double ax = fabs(dx), az = fabs(dz);
        if (ax < C_PLAYER_WIDTH && az < C_PLAYER_WIDTH) {
            double reach = dy >= 0.0 ? body_height(f, k0) : body_height(f, k1);
            double largest = max2(ax, az);
            if (fabs(dy) < reach && largest >= C_PUSH_MIN_AXIS) {
                double root = sqrt(largest);
                double scale = min2(1.0, 1.0 / root) / root * C_PUSH_STRENGTH;
                double px = dx * scale, pz = dz * scale;
                /* each client pushes only its own player, and mineflayer never does */
                if (f->seat_vanilla[0]) {
                    f->vel[3 * k0] -= px;
                    f->vel[3 * k0 + 2] -= pz;
                }
                if (f->seat_vanilla[1]) {
                    f->vel[3 * k1] += px;
                    f->vel[3 * k1 + 2] += pz;
                }
            }
        }
    }
}

#ifndef FT_GPU
static void stage_move(FS *f, const u8 *in_use, Move *mv) {
    int n = f->n, par = f->threads_ok;
    int pre = 0;
    for (int i = 0; i < n; i++) pre |= move_pre_body(f, i, mv);
    int speed_any = (pre & MV_SPEED) != 0, any_held = (pre & MV_HELD) != 0;
    ensure_trig(f);
    int pending_in = f->pending_any, jumping = f->cooldown_live || any_held;
    int bits = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : bits)
    for (int i = 0; i < n; i++) bits |= move_input_body(f, i, in_use, mv, pending_in, jumping, speed_any);
    f->pending_any = pending_in ? (bits & MV_PENDING) != 0 : f->pending_any;
    int vanilla_swims = f->has_world && (bits & MV_FLUID) && (f->all_vanilla || f->mixed);
    int jbits = 0;
#pragma omp parallel for schedule(static) if (par) reduction(| : jbits)
    for (int i = 0; i < n; i++)
        jbits |= move_jump_body(f, i, mv, jumping, (bits & MV_TAKEOFF) != 0, (bits & MV_BOOST) != 0, vanilla_swims);
    if (jumping) f->cooldown_live = (jbits & MV_LIVE) != 0;
    int any_swim = (jbits & MV_SWIM) != 0;
#pragma omp parallel for schedule(static) if (par)
    for (int i = 0; i < n; i++) move_body(f, i, mv, vanilla_swims, any_swim);
}
#endif
