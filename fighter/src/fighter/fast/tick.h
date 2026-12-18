/* Batched fight tick: the state the C kernel reads and writes, shared by the C build and a later CUDA build.

   Every array is a NumPy array owned by the Python simulator, passed by pointer, in its own layout:
   player arrays are (n, 2, ...) with the arena first and the seat second, arrow arrays (n, 12, ...) and
   ground arrow arrays (n, 24, ...). Nothing is copied in or out. bool arrays are one byte per value.

   The kernel reproduces the NumPy code of sim.py, movement.py and combat.py operation by operation, in
   the same float64 order, so its results are bitwise the same. Constants come from fast_consts.h, which
   Python generates from the live module values (see fighter/fast/__init__.py). */
#ifndef FIGHTER_FAST_TICK_H
#define FIGHTER_FAST_TICK_H

#include <stddef.h>
#include <stdint.h>

/* One source for the CPU and the GPU (stage 2). The C build (fast.c, gcc) sees plain C. The GPU build (gpu.cu,
   nvcc, FT_GPU defined) compiles every FT_HD function for the device, reads the simulator wide flags through
   FT_FLAG from device memory, has no world (FT_WORLD is 0, the flat arena profile) and draws with ft_pcg64 and
   gpu/ft_random.h instead of NumPy's bit generators and libnpyrandom. */
#ifdef FT_GPU
#ifndef FT_HD
#define FT_HD __device__
#endif
#define FT_CONST_TBL __device__
#else
#define FT_HD
#define FT_CONST_TBL
#endif

typedef uint8_t u8;
typedef int16_t i16;
typedef int32_t i32;
typedef int64_t i64;
typedef double f64;

/* Stages of one tick, in the order of Sim._tick. A stage that the kernel cannot run for every arena is handed
   back to Python, which runs the original NumPy code for it and resumes the kernel at the next stage. */
enum {
    ST_WORLD,    /* world.tick(1) */
    ST_TURN,     /* Sim._turn */
    ST_SNEAK,    /* Sim._press_sneak */
    ST_SWITCH,   /* Sim._switch_weapons */
    ST_USE,      /* Sim._use_items */
    ST_ITEMS,    /* Items.tick, ORed into using */
    ST_MELEE,    /* the melee block of Sim._tick */
    ST_MOVE,     /* movement.move_bodies */
    ST_AFTER,    /* Combat.after_move */
    ST_COLLECT,  /* Items.collect (world only) */
    ST_ARROWS,   /* Sim._step_arrows */
    ST_TIMERS,   /* Sim._advance_timers */
    ST_COUNT
};

/* Python-side flags passed in each call: a stage named here always runs in Python. */
#define PY_MELEE (1u << 0)   /* a knockback function is replaced (a spy) or melee needs Python */
#define PY_USE (1u << 1)     /* arrows.fire is replaced */
#define PY_ARROWS (1u << 2)
#define PY_AFTER (1u << 3)
#define PY_MOVE (1u << 4)

#ifdef FT_GPU
typedef ft_pcg64 bitgen_t; /* gpu/ft_pcg64.h, included by gpu.cu before this header */
/* the simulator wide flags in device memory (the Python bools of fast.c's FLAGS_PY) */
typedef struct FFlags {
    int cooldown_live, pending_any, copy_sliding, uniform_speed, effects_live, burning, has_armor, items_live;
} FFlags;
#define FT_FLAG(f, x) ((f)->gfl->x)
#define FT_WORLD(f) 0
#else
typedef struct bitgen bitgen_t;
#define FT_FLAG(f, x) ((f)->x)
#define FT_WORLD(f) ((f)->has_world)
#endif

typedef struct FS {
    int n;
    int count;        /* ticks in this decision */
    int rot_ticks;    /* Sim._rotation_ticks */
    int threads_ok;   /* run loops in parallel */
    unsigned pyflags;

    /* config */
    double arena_half;
    double ceiling;
    int has_ceiling;
    int hunger;
    int natural_regen;
    double shield_fast_raise;
    int melee_only;
    int has_world;
    int world_fluids;
    int mixed;          /* the two seats run different clients */
    int all_vanilla;    /* body.cfg.vanilla, both seats vanilla */
    int seat_vanilla[2];
    int sprint_restart;
    int delays[2];
    int drawn;          /* body.cfg.drawn: a melee hit's knockback lands 0, 1 or 2 ticks late, drawn per hit */
    int tracked;        /* body.cfg.tracked: a projectile hit lands the melee draw's 0, 1 or 2 ticks later */
    int charge_phase;   /* sim.cfg.charge_phase: each melee hit's charge count moves by -1, 0 or +1, drawn (CPU only) */
    int tracks_server;
    int nkits;

    /* kit tables, (nkits, ...) */
    const i64 *t_unbreaking;
    const f64 *t_knockback;
    const i64 *t_fire_aspect;
    const i64 *t_power;
    const i64 *t_punch;
    const i64 *t_flame;
    const f64 *t_speed0;      /* _t_speed[0], (4,) */
    const f64 *t_points;      /* (nkits, 4) */
    const f64 *t_tough;
    const f64 *t_resist;
    const f64 *t_fire;
    const f64 *t_prot;        /* (nkits, 6, 4): protection, fire, blast, projectile per piece, feather (piece 3), pad */

    /* Python bool flags, read and written back */
    int cooldown_live;   /* body.cooldown_live */
    int pending_any;     /* body.pending_any */
    int copy_sliding;    /* combat._copy_sliding */
    int uniform_speed;   /* combat._uniform_speed */
    int effects_live;    /* combat._effects_live */
    int burning;         /* combat._burning */
    int has_armor;       /* combat._has_armor */
    int items_live;      /* items._live */

    /* actions (n, 2, width) int64 */
    const i64 *act;
    int act_width;

    /* sim */
    f64 *pos, *vel, *yaw, *pitch, *hp, *attack_ticks, *last_damage;
    u8 *on_ground, *sprinting, *sprint_held, *loaded, *load_wait, *shot_wait, *use_prev, *sneak_key;
    i64 *weapon, *hurt_timer, *shield_ticks, *shield_disabled, *shield_ready, *draw_ticks, *load_ticks;
    i64 *reload_delay, *followup, *ammo, *ticks;
    const f64 *turn_tick; /* (n, 2, 2) the turn of each tick, yaw then pitch, or NULL (human.py) */
    /* arrows */
    u8 *arrow_on, *arrow_crit, *arrow_bounced, *arrow_pickup, *arrow_flame, *stuck_on;
    f64 *arrow_pos, *arrow_vel, *arrow_damage;
    i64 *arrow_owner, *arrow_age, *arrow_punch;
    u8 *stuck_pickup, *stuck_flame;
    f64 *stuck_pos, *stuck_into, *stuck_damage;
    i64 *stuck_age, *stuck_owner, *stuck_punch;
    /* events, (n, 2) each */
    f64 *ev[16];

    /* body */
    u8 *sneak, *sneak_slow, *wall_block, *jumped, *eye_was_wet, *swimming;
    i64 *speed_level, *knockback_level, *jump_cooldown, *pending_ticks;
    f64 *fall, *moved_y, *last_move, *before, *pending, *width;
    const u8 *model_codes;   /* (n, 2) or NULL */

    /* combat */
    i64 *kit_id, *armor_left, *shield_left, *weapon_left, *fire, *food, *food_timer, *effect_amp, *effect_time;
    i64 *stored_amp, *stored_time, *last_hit_tick, *bow_left;
    f64 *armor, *toughness, *kb_resist, *protection, *fire_levels, *weapon_damage, *weapon_speed, *weapon_sharpness;
    f64 *server_vel, *last_xz, *absorption, *saturation, *exhaustion, *env_damage;
    u8 *has_shield, *server_ground, *lift_pending, *was_ground, *was_still, *no_crit, *in_water, *in_lava;
    u8 *in_web, *eyes_in_water, *second_click, *applied, *has_bow, *food_ground;

    /* items */
    i16 *it_input, *it_prev;
    u8 *it_dig_input, *it_digging, *it_pearl_on, *it_splash_on, *it_hook_on, *it_ground_on;
    i32 *it_use_ticks, *it_pearl_cooldown;

    /* perception */
    i64 *since_hit, *since_hurt, *since_disabled, *since_enemy_swing, *since_whiff, *combo;
    u8 *fresh_combo;
    f64 *enemy_health;
    i64 *last_action;
    f64 *seen_pos, *seen_move;
    int any_sneak;

    /* world */
    void **arenas;

    /* random streams: sim.rng, sim._raise_rng and body.timing_rng */
    bitgen_t *rng;
    bitgen_t *raise_rng;
    bitgen_t *timing_rng;
    bitgen_t *charge_rng;

    /* per call scratch, owned by Python (sim._fast_scratch) */
    u8 *scratch;
    size_t scratch_size;

    /* sin and cos of yaw and pitch in radians, (n, 2) each, valid while trig_ok */
    f64 *sin_yaw, *cos_yaw, *sin_pitch, *cos_pitch;
    int trig_ok;
    int sight_par;  /* run the sight stage on threads */

    /* state carried between stages of one tick */
    int tick;
    int first;
    int need_python;   /* set by a stage that found it cannot run */
#ifdef FT_GPU
    FFlags *gfl;       /* the flags above that the kernel changes, in device memory */
    f64 *trig_src;     /* (n, 2, 2) the yaw and pitch that sin_yaw ... cos_pitch were worked out from */
#endif
} FS;

#endif
