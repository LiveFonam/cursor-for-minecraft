/* fighter.fast._fast: the batched fight tick as a CPython extension.

   One translation unit: the world kernel (kernel.c, for its collision, fluid, contact and ray functions and
   the world tick), the tick kernel (tick*.c) and this binding, which reads the simulator's NumPy arrays by
   attribute name, checks their dtype, layout and size, and hands their memory to the kernel. Nothing is
   copied, except an array that something outside the simulator still holds, which is replaced by a copy at the
   start of a decision so that holder keeps the values it saw (NumPy's own step replaces such arrays too). */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#include <numpy/arrayobject.h>
#include <numpy/random/distributions.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* arenas from which the stage loops run on OpenMP threads (set from Python) */
static int PARALLEL_MIN_ARENAS = 512;

#include "kernel.c"

#include "tick.c"
#include "tick_move.c"
#include "tick_after.c"
#include "tick_arrows.c"
#include "tick_driver.c"

enum { O_SIM, O_BODY, O_COMBAT, O_ITEMS, O_PERC, O_COUNT };
enum { T_F64, T_I64, T_U8, T_I16, T_I32, T_RAW8 };
enum { L_NB, L_N };
#define F_COPY 1 /* NumPy's step assigns a new array to it */
#define F_OPT 2  /* may be None */

typedef struct {
    int owner;
    const char *name;
    size_t off;
    int type;
    int width;
    int layout;
    int flags;
} FieldSpec;

#define F(owner, name, field, type, width, layout, flags) {owner, name, offsetof(FS, field), type, width, layout, flags}

static const FieldSpec FIELDS[] = {
    F(O_SIM, "pos", pos, T_F64, 3, L_NB, 0),
    F(O_SIM, "vel", vel, T_F64, 3, L_NB, 0),
    F(O_SIM, "yaw", yaw, T_F64, 1, L_NB, F_COPY),
    F(O_SIM, "pitch", pitch, T_F64, 1, L_NB, F_COPY),
    F(O_SIM, "hp", hp, T_F64, 1, L_NB, 0),
    F(O_SIM, "attack_ticks", attack_ticks, T_F64, 1, L_NB, 0),
    F(O_SIM, "last_damage", last_damage, T_F64, 1, L_NB, 0),
    F(O_SIM, "on_ground", on_ground, T_U8, 1, L_NB, F_COPY),
    F(O_SIM, "sprinting", sprinting, T_U8, 1, L_NB, F_COPY),
    F(O_SIM, "sprint_held", sprint_held, T_U8, 1, L_NB, F_COPY),
    F(O_SIM, "loaded", loaded, T_U8, 1, L_NB, 0),
    F(O_SIM, "load_wait", load_wait, T_U8, 1, L_NB, 0),
    F(O_SIM, "_shot_wait", shot_wait, T_U8, 1, L_NB, 0),
    F(O_SIM, "use_prev", use_prev, T_U8, 1, L_NB, F_COPY),
    F(O_SIM, "_sneak_key", sneak_key, T_U8, 1, L_NB, F_COPY),
    F(O_SIM, "weapon", weapon, T_I64, 1, L_NB, 0),
    F(O_SIM, "hurt_timer", hurt_timer, T_I64, 1, L_NB, F_COPY),
    F(O_SIM, "shield_ticks", shield_ticks, T_I64, 1, L_NB, F_COPY),
    F(O_SIM, "shield_disabled", shield_disabled, T_I64, 1, L_NB, F_COPY),
    F(O_SIM, "shield_ready", shield_ready, T_I64, 1, L_NB, 0),
    F(O_SIM, "draw_ticks", draw_ticks, T_I64, 1, L_NB, F_COPY),
    F(O_SIM, "load_ticks", load_ticks, T_I64, 1, L_NB, F_COPY),
    F(O_SIM, "reload_delay", reload_delay, T_I64, 1, L_NB, F_COPY),
    F(O_SIM, "followup", followup, T_I64, 1, L_NB, F_COPY),
    F(O_SIM, "ammo", ammo, T_I64, 1, L_NB, 0),
    F(O_SIM, "ticks", ticks, T_I64, 1, L_N, 0),
    F(O_SIM, "turn_tick", turn_tick, T_F64, 2, L_NB, F_OPT),
    F(O_SIM, "arrow_on", arrow_on, T_U8, 12, L_N, 0),
    F(O_SIM, "arrow_crit", arrow_crit, T_U8, 12, L_N, 0),
    F(O_SIM, "arrow_bounced", arrow_bounced, T_U8, 12, L_N, 0),
    F(O_SIM, "arrow_pickup", arrow_pickup, T_U8, 12, L_N, 0),
    F(O_SIM, "arrow_flame", arrow_flame, T_U8, 12, L_N, 0),
    F(O_SIM, "stuck_on", stuck_on, T_U8, 24, L_N, 0),
    F(O_SIM, "arrow_pos", arrow_pos, T_F64, 36, L_N, 0),
    F(O_SIM, "arrow_vel", arrow_vel, T_F64, 36, L_N, 0),
    F(O_SIM, "arrow_damage", arrow_damage, T_F64, 12, L_N, 0),
    F(O_SIM, "arrow_owner", arrow_owner, T_I64, 12, L_N, 0),
    F(O_SIM, "arrow_age", arrow_age, T_I64, 12, L_N, 0),
    F(O_SIM, "arrow_punch", arrow_punch, T_I64, 12, L_N, 0),
    F(O_SIM, "stuck_pickup", stuck_pickup, T_U8, 24, L_N, 0),
    F(O_SIM, "stuck_flame", stuck_flame, T_U8, 24, L_N, 0),
    F(O_SIM, "stuck_pos", stuck_pos, T_F64, 72, L_N, 0),
    F(O_SIM, "stuck_into", stuck_into, T_F64, 72, L_N, 0),
    F(O_SIM, "stuck_damage", stuck_damage, T_F64, 24, L_N, 0),
    F(O_SIM, "stuck_age", stuck_age, T_I64, 24, L_N, 0),
    F(O_SIM, "stuck_owner", stuck_owner, T_I64, 24, L_N, 0),
    F(O_SIM, "stuck_punch", stuck_punch, T_I64, 24, L_N, 0),

    F(O_BODY, "sneak", sneak, T_U8, 1, L_NB, 0),
    F(O_BODY, "sneak_slow", sneak_slow, T_U8, 1, L_NB, F_COPY),
    F(O_BODY, "wall_block", wall_block, T_U8, 1, L_NB, F_COPY),
    F(O_BODY, "jumped", jumped, T_U8, 1, L_NB, F_COPY),
    F(O_BODY, "eye_was_wet", eye_was_wet, T_U8, 1, L_NB, F_COPY),
    F(O_BODY, "swimming", swimming, T_U8, 1, L_NB, F_COPY),
    F(O_BODY, "speed_level", speed_level, T_I64, 1, L_NB, F_COPY),
    F(O_BODY, "knockback_level", knockback_level, T_I64, 1, L_NB, 0),
    F(O_BODY, "jump_cooldown", jump_cooldown, T_I64, 1, L_NB, F_COPY),
    F(O_BODY, "pending_ticks", pending_ticks, T_I64, 1, L_NB, 0),
    F(O_BODY, "fall", fall, T_F64, 1, L_NB, 0),
    F(O_BODY, "moved_y", moved_y, T_F64, 1, L_NB, F_COPY),
    F(O_BODY, "last_move", last_move, T_F64, 3, L_NB, 0),
    F(O_BODY, "_before", before, T_F64, 3, L_NB, 0),
    F(O_BODY, "pending", pending, T_F64, 3, L_NB, 0),
    F(O_BODY, "width", width, T_F64, 1, L_NB, 0),
    F(O_BODY, "model_codes", model_codes, T_RAW8, 1, L_NB, F_OPT),

    F(O_COMBAT, "kit_id", kit_id, T_I64, 1, L_NB, 0),
    F(O_COMBAT, "armor_left", armor_left, T_I64, 4, L_NB, 0),
    F(O_COMBAT, "shield_left", shield_left, T_I64, 1, L_NB, 0),
    F(O_COMBAT, "weapon_left", weapon_left, T_I64, 2, L_NB, 0),
    F(O_COMBAT, "fire", fire, T_I64, 1, L_NB, 0),
    F(O_COMBAT, "food", food, T_I64, 1, L_NB, 0),
    F(O_COMBAT, "food_timer", food_timer, T_I64, 1, L_NB, F_COPY),
    F(O_COMBAT, "effect_amp", effect_amp, T_I64, E_NUM, L_NB, 0),
    F(O_COMBAT, "effect_time", effect_time, T_I64, E_NUM, L_NB, 0),
    F(O_COMBAT, "stored_amp", stored_amp, T_I64, E_NUM, L_NB, 0),
    F(O_COMBAT, "stored_time", stored_time, T_I64, E_NUM, L_NB, 0),
    F(O_COMBAT, "last_hit_tick", last_hit_tick, T_I64, 1, L_N, 0),
    F(O_COMBAT, "bow_left", bow_left, T_I64, 1, L_NB, 0),
    F(O_COMBAT, "armor", armor, T_F64, 1, L_NB, 0),
    F(O_COMBAT, "toughness", toughness, T_F64, 1, L_NB, 0),
    F(O_COMBAT, "knockback_resistance", kb_resist, T_F64, 1, L_NB, 0),
    F(O_COMBAT, "protection", protection, T_F64, K_NUM, L_NB, 0),
    F(O_COMBAT, "fire_levels", fire_levels, T_F64, 1, L_NB, 0),
    F(O_COMBAT, "weapon_damage", weapon_damage, T_F64, 4, L_NB, 0),
    F(O_COMBAT, "weapon_speed", weapon_speed, T_F64, 4, L_NB, 0),
    F(O_COMBAT, "weapon_sharpness", weapon_sharpness, T_F64, 4, L_NB, 0),
    F(O_COMBAT, "server_vel", server_vel, T_F64, 3, L_NB, 0),
    F(O_COMBAT, "_last_xz", last_xz, T_F64, 2, L_NB, 0),
    F(O_COMBAT, "_food_ground", food_ground, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "absorption", absorption, T_F64, 1, L_NB, 0),
    F(O_COMBAT, "saturation", saturation, T_F64, 1, L_NB, 0),
    F(O_COMBAT, "exhaustion", exhaustion, T_F64, 1, L_NB, 0),
    F(O_COMBAT, "environment_damage", env_damage, T_F64, 1, L_NB, 0),
    F(O_COMBAT, "has_shield", has_shield, T_U8, 1, L_NB, 0),
    F(O_COMBAT, "server_ground", server_ground, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "_lift_pending", lift_pending, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "_was_ground", was_ground, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "_was_still", was_still, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "no_crit", no_crit, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "in_water", in_water, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "in_lava", in_lava, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "in_web", in_web, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "eyes_in_water", eyes_in_water, T_U8, 1, L_NB, F_COPY),
    F(O_COMBAT, "second_click", second_click, T_U8, 1, L_NB, 0),
    F(O_COMBAT, "has_bow", has_bow, T_U8, 1, L_NB, 0),

    F(O_ITEMS, "input", it_input, T_I16, 1, L_NB, 0),
    F(O_ITEMS, "_prev", it_prev, T_I16, 1, L_NB, 0),
    F(O_ITEMS, "dig_input", it_dig_input, T_U8, 1, L_NB, 0),
    F(O_ITEMS, "_digging", it_digging, T_U8, 1, L_NB, 0),
    F(O_ITEMS, "pearl_on", it_pearl_on, T_U8, 1, L_NB, 0),
    F(O_ITEMS, "splash_on", it_splash_on, T_U8, 1, L_NB, 0),
    F(O_ITEMS, "hook_on", it_hook_on, T_U8, 1, L_NB, 0),
    F(O_ITEMS, "ground_on", it_ground_on, T_U8, 1, L_N, 0),
    F(O_ITEMS, "use_ticks", it_use_ticks, T_I32, 1, L_NB, 0),
    F(O_ITEMS, "pearl_cooldown", it_pearl_cooldown, T_I32, 1, L_NB, 0),

    F(O_PERC, "since_hit", since_hit, T_I64, 1, L_NB, 0),
    F(O_PERC, "since_hurt", since_hurt, T_I64, 1, L_NB, 0),
    F(O_PERC, "since_disabled", since_disabled, T_I64, 1, L_NB, 0),
    F(O_PERC, "since_enemy_swing", since_enemy_swing, T_I64, 1, L_NB, 0),
    F(O_PERC, "since_whiff", since_whiff, T_I64, 1, L_NB, 0),
    F(O_PERC, "combo", combo, T_I64, 1, L_NB, 0),
    F(O_PERC, "fresh_combo", fresh_combo, T_U8, 1, L_NB, 0),
    F(O_PERC, "enemy_health", enemy_health, T_F64, 1, L_NB, F_COPY),
    F(O_PERC, "last_action", last_action, T_I64, A_NUM_HEADS, L_NB, 0),
    F(O_PERC, "seen_pos", seen_pos, T_F64, 3, L_NB, 0),
    F(O_PERC, "seen_move", seen_move, T_F64, 3, L_NB, 0),
};
#define NFIELDS ((int)(sizeof FIELDS / sizeof FIELDS[0]))

static const char *EVENT_NAMES[16] = {
    "damage_dealt", "damage_taken", "swings", "weak_swings", "hits", "crits", "sprint_hits", "melee_blocked",
    "shield_breaks", "followup_damage", "arrows_fired", "arrow_hits", "arrows_blocked", "arrows_taken",
    "arrows_picked", "arrows_wasted"};

static const int TYPE_NUM[] = {NPY_FLOAT64, NPY_INT64, NPY_BOOL, NPY_INT16, NPY_INT32, NPY_UINT8};

/* Flags held as Python bools: (owner, attribute, FS offset, written back) */
typedef struct {
    int owner;
    const char *name;
    size_t off;
    int out;
} FlagSpec;
static const FlagSpec FLAGS_PY[] = {
    {O_BODY, "cooldown_live", offsetof(FS, cooldown_live), 1},
    {O_BODY, "pending_any", offsetof(FS, pending_any), 1},
    {O_COMBAT, "_copy_sliding", offsetof(FS, copy_sliding), 1},
    {O_COMBAT, "_uniform_speed", offsetof(FS, uniform_speed), 1},
    {O_COMBAT, "_effects_live", offsetof(FS, effects_live), 1},
    {O_COMBAT, "_burning", offsetof(FS, burning), 1},
    {O_COMBAT, "_has_armor", offsetof(FS, has_armor), 0},
    {O_ITEMS, "_live", offsetof(FS, items_live), 1},
};
#define NFLAGS ((int)(sizeof FLAGS_PY / sizeof FLAGS_PY[0]))

static PyObject *Invalid; /* exception type for a state the kernel cannot take */
#define DEFAULT_SIGHT 8 /* world/view.py DEFAULT_SIGHT_RANGE, checked by fighter.fast before a rollout */
static PyObject *FIELD_NAMES[256];
static PyObject *FLAG_NAMES[16];
static PyObject *EVENT_KEYS[16];
static PyObject *CHARGE_NAME;
static PyObject *N_NAME, *ROT_NAME, *WORLD_NAME, *HANDLES_NAME, *RNG_NAME, *RAISE_NAME, *TIMING_NAME, *SCRATCH_NAME,
    *USING_NAME, *EVENTS_NAME, *FALL_NAME, *JUMPED_NAME, *NOJUMP_NAME, *BITGEN_NAME, *CAPSULE_NAME;
static PyObject *OWNER_NAMES[O_COUNT];

static int fail(const char *what, const char *name) {
    PyErr_Format(Invalid, "%s: %s", what, name);
    return -1;
}

/* the data pointer of a contiguous array with the expected dtype and size, or -1 */
static int array_ptr(PyObject *obj, int type, npy_intp count, const char *name, void **out) {
    if (!PyArray_Check(obj)) return fail("not an ndarray", name);
    PyArrayObject *arr = (PyArrayObject *)obj;
    if (PyArray_TYPE(arr) != TYPE_NUM[type]) return fail("unexpected dtype", name);
    if (!PyArray_IS_C_CONTIGUOUS(arr) || !PyArray_ISALIGNED(arr) || !PyArray_ISWRITEABLE(arr))
        return fail("not a writable C contiguous array", name);
    if (PyArray_SIZE(arr) != count) return fail("unexpected size", name);
    *out = PyArray_DATA(arr);
    return 0;
}

/* Fill the state from the simulator. `fresh` replaces arrays that NumPy's step would replace and that
   something else still holds. Returns 0 or -1 with an exception set. */
static int gather(FS *f, PyObject *sim, PyObject *owners[O_COUNT], int fresh) {
    for (int j = 0; j < NFIELDS; j++) {
        const FieldSpec *spec = &FIELDS[j];
        PyObject *owner = owners[spec->owner];
        PyObject *obj = PyObject_GetAttr(owner, FIELD_NAMES[j]);
        if (!obj) return -1;
        void **slot = (void **)((char *)f + spec->off);
        if (obj == Py_None && (spec->flags & F_OPT)) {
            *slot = NULL;
            Py_DECREF(obj);
            continue;
        }
        if ((spec->flags & F_COPY) && fresh && PyArray_Check(obj) && Py_REFCNT(obj) > 2) {
            PyObject *copy = PyArray_NewCopy((PyArrayObject *)obj, NPY_CORDER);
            Py_DECREF(obj);
            if (!copy) return -1;
            if (PyObject_SetAttr(owner, FIELD_NAMES[j], copy) < 0) { Py_DECREF(copy); return -1; }
            obj = copy;
        }
        npy_intp count = (npy_intp)f->n * (spec->layout == L_NB ? 2 : 1) * spec->width;
        int rc = array_ptr(obj, spec->type, count, spec->name, slot);
        Py_DECREF(obj);
        if (rc < 0) return -1;
    }
    /* combat.fall_distance is body.fall */
    PyObject *fd = PyObject_GetAttr(owners[O_COMBAT], FALL_NAME);
    if (!fd) return -1;
    int same = PyArray_Check(fd) && PyArray_DATA((PyArrayObject *)fd) == (void *)f->fall;
    Py_DECREF(fd);
    if (!same) return fail("combat.fall_distance is not body.fall", "fall_distance");
    /* events */
    PyObject *events = PyObject_GetAttr(sim, EVENTS_NAME);
    if (!events) return -1;
    for (int e = 0; e < 16; e++) {
        PyObject *arr = PyDict_Check(events) ? PyDict_GetItem(events, EVENT_KEYS[e]) : NULL;
        if (!arr) { Py_DECREF(events); return fail("missing event", EVENT_NAMES[e]); }
        void *p;
        if (array_ptr(arr, T_F64, (npy_intp)f->n * 2, EVENT_NAMES[e], &p) < 0) { Py_DECREF(events); return -1; }
        f->ev[e] = (f64 *)p;
    }
    Py_DECREF(events);
    for (int j = 0; j < NFLAGS; j++) {
        PyObject *v = PyObject_GetAttr(owners[FLAGS_PY[j].owner], FLAG_NAMES[j]);
        if (!v) return -1;
        int b = PyObject_IsTrue(v);
        Py_DECREF(v);
        if (b < 0) return -1;
        *(int *)((char *)f + FLAGS_PY[j].off) = b;
    }
    return 0;
}

static int put_flags(FS *f, PyObject *owners[O_COUNT], const FS *before) {
    for (int j = 0; j < NFLAGS; j++) {
        if (!FLAGS_PY[j].out) continue;
        int now = *(const int *)((const char *)f + FLAGS_PY[j].off);
        int was = *(const int *)((const char *)before + FLAGS_PY[j].off);
        if (now == was) continue;
        if (PyObject_SetAttr(owners[FLAGS_PY[j].owner], FLAG_NAMES[j], now ? Py_True : Py_False) < 0)
            return -1;
    }
    return 0;
}

static bitgen_t *bitgen_of(PyObject *generator) {
    PyObject *bg = PyObject_GetAttr(generator, BITGEN_NAME);
    if (!bg) return NULL;
    PyObject *cap = PyObject_GetAttr(bg, CAPSULE_NAME);
    Py_DECREF(bg);
    if (!cap) return NULL;
    bitgen_t *g = (bitgen_t *)PyCapsule_GetPointer(cap, "BitGenerator");
    Py_DECREF(cap);
    return g;
}

static int array_of(PyObject *obj, int type, npy_intp count, const char *name, void **out) {
    return array_ptr(obj, type, count, name, out);
}

/* The config and kit tables that fighter.fast prepares once per simulator. */
static int read_prep(FS *f, PyObject *prep) {
    if (!PyTuple_Check(prep) || PyTuple_GET_SIZE(prep) != 13) { PyErr_SetString(Invalid, "bad prep"); return -1; }
    double *cfg;
    if (array_of(PyTuple_GET_ITEM(prep, 0), T_F64, 20, "cfg", (void **)&cfg) < 0) return -1;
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
    f->charge_phase = cfg[19] != 0.0;
    npy_intp k = f->nkits;
    if (array_of(PyTuple_GET_ITEM(prep, 1), T_I64, k, "t_unbreaking", (void **)&f->t_unbreaking) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 2), T_F64, k, "t_knockback", (void **)&f->t_knockback) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 3), T_I64, k, "t_fire_aspect", (void **)&f->t_fire_aspect) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 4), T_I64, k, "t_power", (void **)&f->t_power) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 5), T_I64, k, "t_punch", (void **)&f->t_punch) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 6), T_I64, k, "t_flame", (void **)&f->t_flame) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 7), T_F64, 4, "t_speed0", (void **)&f->t_speed0) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 8), T_F64, 4 * k, "t_points", (void **)&f->t_points) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 9), T_F64, 4 * k, "t_tough", (void **)&f->t_tough) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 10), T_F64, 4 * k, "t_resist", (void **)&f->t_resist) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 11), T_F64, 4 * k, "t_fire", (void **)&f->t_fire) < 0) return -1;
    if (array_of(PyTuple_GET_ITEM(prep, 12), T_F64, 24 * k, "t_prot", (void **)&f->t_prot) < 0) return -1;
    return 0;
}

static const int HEAD_SIZE[A_NUM_HEADS] = {
    [A_FORWARD] = 3, [A_STRAFE] = 3, [A_YAW] = N_YAW_STEPS, [A_PITCH] = N_PITCH_STEPS, [A_WEAPON] = 5};

/* the indexed heads must hold a valid index, as NumPy would read it without wrapping */
static int actions_ok(const FS *f) {
    size_t nb = (size_t)f->n * 2;
    for (size_t k = 0; k < nb; k++) {
        const i64 *a = act_of(f, k);
        for (int h = 0; h < A_NUM_HEADS; h++) {
            if (!HEAD_SIZE[h]) continue;
            if (a[h] < 0 || a[h] >= HEAD_SIZE[h]) return 0;
        }
    }
    return 1;
}

static int owners_of(PyObject *sim, PyObject *owners[O_COUNT]) {
    owners[O_SIM] = sim;
    Py_INCREF(sim);
    for (int j = 1; j < O_COUNT; j++) {
        owners[j] = PyObject_GetAttr(sim, OWNER_NAMES[j]);
        if (!owners[j]) {
            for (int q = 0; q < j; q++) Py_DECREF(owners[q]);
            return -1;
        }
    }
    return 0;
}
static void owners_free(PyObject *owners[O_COUNT]) {
    for (int j = 0; j < O_COUNT; j++) Py_XDECREF(owners[j]);
}

/* Set up FS for a call. Returns 0, or -1 with an exception. */
static int setup(FS *f, PyObject *sim, PyArrayObject *act, int count, int fresh, unsigned pyflags, PyObject *prep,
                 PyObject *owners[O_COUNT], PyArrayObject **using_out, PyObject **world_buf_owner, Py_buffer *wbuf) {
    memset(f, 0, sizeof *f);
    PyObject *nobj = PyObject_GetAttr(sim, N_NAME);
    if (!nobj) return -1;
    f->n = (int)PyLong_AsLong(nobj);
    Py_DECREF(nobj);
    if (f->n <= 0) { PyErr_SetString(Invalid, "no arenas"); return -1; }
    f->count = count;
    PyObject *rot = PyObject_GetAttr(sim, ROT_NAME);
    if (!rot) return -1;
    f->rot_ticks = (int)PyLong_AsLong(rot);
    Py_DECREF(rot);
    f->pyflags = pyflags;
    f->threads_ok = f->n >= PARALLEL_MIN_ARENAS;
    f->sight_par = f->n >= 16;
    if (PyArray_TYPE(act) != NPY_INT64 || PyArray_NDIM(act) != 3 || PyArray_DIM(act, 0) != f->n ||
        PyArray_DIM(act, 1) != 2 || PyArray_DIM(act, 2) < A_NUM_HEADS || !PyArray_IS_C_CONTIGUOUS(act)) {
        PyErr_SetString(Invalid, "actions must be int64 (n, 2, heads) C contiguous");
        return -1;
    }
    f->act = (const i64 *)PyArray_DATA(act);
    f->act_width = (int)PyArray_DIM(act, 2);
    if (read_prep(f, prep) < 0) return -1;
    if (gather(f, sim, owners, fresh) < 0) return -1;
    /* the world */
    PyObject *world = PyObject_GetAttr(sim, WORLD_NAME);
    if (!world) return -1;
    if (world != Py_None) {
        PyObject *handles = PyObject_GetAttr(world, HANDLES_NAME);
        Py_DECREF(world);
        if (!handles) return -1;
        if (PyObject_GetBuffer(handles, wbuf, PyBUF_SIMPLE) < 0) { Py_DECREF(handles); return -1; }
        if ((size_t)wbuf->len < (size_t)f->n * sizeof(void *)) {
            PyBuffer_Release(wbuf);
            Py_DECREF(handles);
            PyErr_SetString(Invalid, "world handles");
            return -1;
        }
        f->arenas = (void **)wbuf->buf;
        f->has_world = 1;
        *world_buf_owner = handles;
    } else {
        Py_DECREF(world);
    }
    /* random streams */
    PyObject *rng = PyObject_GetAttr(sim, RNG_NAME);
    if (!rng) return -1;
    f->rng = bitgen_of(rng);
    Py_DECREF(rng);
    if (!f->rng) return -1;
    PyObject *charge_rng = PyObject_GetAttr(sim, CHARGE_NAME);
    if (!charge_rng) return -1;
    f->charge_rng = bitgen_of(charge_rng);
    Py_DECREF(charge_rng);
    if (!f->charge_rng) return -1;
    PyObject *raise_rng = PyObject_GetAttr(sim, RAISE_NAME);
    if (!raise_rng) return -1;
    f->raise_rng = bitgen_of(raise_rng);
    Py_DECREF(raise_rng);
    if (!f->raise_rng) return -1;
    PyObject *timing_rng = PyObject_GetAttr(owners[O_BODY], TIMING_NAME);
    if (!timing_rng) return -1;
    f->timing_rng = bitgen_of(timing_rng);
    Py_DECREF(timing_rng);
    if (!f->timing_rng) return -1;
    /* scratch and using */
    PyObject *scratch = PyObject_GetAttr(sim, SCRATCH_NAME);
    if (!scratch) return -1;
    size_t need = ft_scratch_size(f->n);
    if (!PyArray_Check(scratch) || PyArray_TYPE((PyArrayObject *)scratch) != NPY_UINT8 ||
        (size_t)PyArray_NBYTES((PyArrayObject *)scratch) < need || !PyArray_IS_C_CONTIGUOUS((PyArrayObject *)scratch)) {
        Py_DECREF(scratch);
        PyErr_SetString(Invalid, "scratch");
        return -1;
    }
    f->scratch = PyArray_DATA((PyArrayObject *)scratch);
    f->scratch_size = need;
    Py_DECREF(scratch);
    PyObject *using = PyObject_GetAttr(sim, USING_NAME);
    if (!using) return -1;
    void *up;
    int rc = array_ptr(using, T_U8, (npy_intp)f->n * 2, "_fast_using", &up);
    if (rc < 0) { Py_DECREF(using); return -1; }
    *using_out = (PyArrayObject *)using;
    return 0;
}

/* break an alias between body.jumped and body._no_jump: NumPy's step points jumped at the shared zeros */
static int unalias_jumped(PyObject *body) {
    PyObject *j = PyObject_GetAttr(body, JUMPED_NAME);
    if (!j) return -1;
    PyObject *z = PyObject_GetAttr(body, NOJUMP_NAME);
    if (!z) { Py_DECREF(j); return -1; }
    int rc = 0;
    if (j == z) {
        PyObject *copy = PyArray_NewCopy((PyArrayObject *)j, NPY_CORDER);
        if (!copy) rc = -1;
        else {
            rc = PyObject_SetAttr(body, JUMPED_NAME, copy);
            Py_DECREF(copy);
        }
    }
    Py_DECREF(j);
    Py_DECREF(z);
    return rc;
}

/* run(sim, actions, count, tick, stage, start, pyflags, prep) -> (done, tick, stage) or raises fast.Invalid */
static PyObject *py_run(PyObject *self, PyObject *args) {
    PyObject *sim, *act_obj, *prep;
    int count, tick, stage, start;
    unsigned int pyflags;
    int sight = 0;
    if (!PyArg_ParseTuple(args, "OOiiipIOi", &sim, &act_obj, &count, &tick, &stage, &start, &pyflags, &prep, &sight))
        return NULL;
    int with_after = 1;
    if (!PyArray_Check(act_obj)) { PyErr_SetString(Invalid, "actions"); return NULL; }
    PyObject *owners[O_COUNT] = {0};
    if (owners_of(sim, owners) < 0) return NULL;
    if (unalias_jumped(owners[O_BODY]) < 0) { owners_free(owners); return NULL; }
    FS f;
    PyArrayObject *using = NULL;
    PyObject *handles = NULL;
    Py_buffer wbuf;
    memset(&wbuf, 0, sizeof wbuf);
    PyObject *result = NULL;
    if (setup(&f, sim, (PyArrayObject *)act_obj, count, start, pyflags, prep, owners, &using, &handles, &wbuf) < 0)
        goto done;
    if (start) {
        if (!actions_ok(&f)) { PyErr_SetString(Invalid, "action index out of range"); goto done; }
        for (int e = 0; e < 16; e++) memset(f.ev[e], 0, sizeof(double) * (size_t)f.n * 2);
    }
    FS before = f;
    u8 *using_data = (u8 *)PyArray_DATA(using);
    int more;
    if (sight > 0 && f.has_world) sight_build(sight > SIGHT_MAX ? SIGHT_MAX : sight);
    /* the kernel touches only this simulator's arrays and arenas, so other Python threads may run meanwhile */
    Py_BEGIN_ALLOW_THREADS
    more = ft_run(&f, &tick, &stage, using_data);
    if (!more && sight > 0 && f.has_world) stage_sight(&f, sight);
    if (!more && with_after) after_step(&f, count);
    Py_END_ALLOW_THREADS
    if (put_flags(&f, owners, &before) < 0) goto done;
    result = Py_BuildValue("(iii)", more ? 0 : 1, tick, stage);
done:
    if (handles) {
        PyBuffer_Release(&wbuf);
        Py_DECREF(handles);
    }
    Py_XDECREF(using);
    owners_free(owners);
    return result;
}

/* run_many(sims, actions, counts, flags, preps, sights) -> [(done, tick, stage) or None]

   Several independent simulators, one decision each. The state of every simulator is gathered first (with the
   interpreter lock held), then each simulator runs its whole decision on one OpenMP thread with the lock released,
   so the threads never wait for each other. Inside a simulator nothing runs in parallel, which keeps its random
   draws in NumPy's order. A simulator whose state the kernel cannot take gets None (nothing of it was changed)
   and runs NumPy's step instead; one that needs a Python stage gets (0, tick, stage) like run(). */
static PyObject *py_run_many(PyObject *self, PyObject *args) {
    PyObject *sims, *acts, *counts, *flagsl, *preps, *sights;
    if (!PyArg_ParseTuple(args, "O!O!O!O!O!O!", &PyList_Type, &sims, &PyList_Type, &acts, &PyList_Type, &counts,
                          &PyList_Type, &flagsl, &PyList_Type, &preps, &PyList_Type, &sights))
        return NULL;
    Py_ssize_t m = PyList_GET_SIZE(sims);
    FS *fs = calloc((size_t)m > 0 ? (size_t)m : 1, sizeof(FS));
    FS *before = calloc((size_t)m > 0 ? (size_t)m : 1, sizeof(FS));
    int *ok = calloc((size_t)m > 0 ? (size_t)m : 1, sizeof(int)), *tick = calloc((size_t)m + 1, sizeof(int));
    int *stage = calloc((size_t)m + 1, sizeof(int)), *more = calloc((size_t)m + 1, sizeof(int));
    int *sight = calloc((size_t)m + 1, sizeof(int));
    u8 **using = calloc((size_t)m + 1, sizeof(u8 *));
    PyObject **owners = calloc((size_t)m * O_COUNT + 1, sizeof(PyObject *));
    PyObject **handles = calloc((size_t)m + 1, sizeof(PyObject *));
    Py_buffer *wbuf = calloc((size_t)m + 1, sizeof(Py_buffer));
    PyArrayObject **usings = calloc((size_t)m + 1, sizeof(PyArrayObject *));
    PyObject *result = NULL;
    if (!fs || !before || !ok || !tick || !stage || !more || !sight || !using || !owners || !handles || !wbuf || !usings) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t j = 0; j < m; j++) {
        PyObject *sim = PyList_GET_ITEM(sims, j);
        PyObject **own = owners + j * O_COUNT;
        if (owners_of(sim, own) < 0) goto done;
        int count = (int)PyLong_AsLong(PyList_GET_ITEM(counts, j));
        unsigned pyflags = (unsigned)PyLong_AsUnsignedLong(PyList_GET_ITEM(flagsl, j));
        sight[j] = (int)PyLong_AsLong(PyList_GET_ITEM(sights, j));
        if (PyErr_Occurred()) goto done;
        PyObject *act = PyList_GET_ITEM(acts, j);
        if (unalias_jumped(own[O_BODY]) < 0) goto done;
        if (!PyArray_Check(act) ||
            setup(&fs[j], sim, (PyArrayObject *)act, count, 1, pyflags, PyList_GET_ITEM(preps, j), own, &usings[j],
                  &handles[j], &wbuf[j]) < 0 ||
            !actions_ok(&fs[j])) {
            if (PyErr_Occurred() && !PyErr_ExceptionMatches(Invalid)) goto done;
            PyErr_Clear();
            ok[j] = 0;
            continue;
        }
        ok[j] = 1;
        fs[j].threads_ok = 0;
        fs[j].sight_par = 0;
        using[j] = (u8 *)PyArray_DATA(usings[j]);
        for (int e = 0; e < 16; e++) memset(fs[j].ev[e], 0, sizeof(double) * (size_t)fs[j].n * 2);
        before[j] = fs[j];
        if (sight[j] > 0 && fs[j].has_world) sight_build(sight[j] > SIGHT_MAX ? SIGHT_MAX : sight[j]);
    }
    Py_BEGIN_ALLOW_THREADS
#pragma omp parallel for schedule(dynamic, 1)
    for (Py_ssize_t j = 0; j < m; j++) {
        if (!ok[j]) continue;
        FS *f = &fs[j];
        more[j] = ft_run(f, &tick[j], &stage[j], using[j]);
        if (!more[j]) {
            if (sight[j] > 0 && f->has_world) stage_sight(f, sight[j]);
            after_step(f, f->count);
        }
    }
    Py_END_ALLOW_THREADS
    result = PyList_New(m);
    if (!result) goto done;
    for (Py_ssize_t j = 0; j < m; j++) {
        if (!ok[j]) {
            Py_INCREF(Py_None);
            PyList_SET_ITEM(result, j, Py_None);
            continue;
        }
        if (put_flags(&fs[j], owners + j * O_COUNT, &before[j]) < 0) { Py_CLEAR(result); goto done; }
        PyList_SET_ITEM(result, j, Py_BuildValue("(iii)", more[j] ? 0 : 1, tick[j], stage[j]));
    }
done:
    if (handles) for (Py_ssize_t j = 0; j < m; j++) if (handles[j]) { PyBuffer_Release(&wbuf[j]); Py_DECREF(handles[j]); }
    if (usings) for (Py_ssize_t j = 0; j < m; j++) Py_XDECREF(usings[j]);
    if (owners) for (Py_ssize_t j = 0; j < m * O_COUNT; j++) Py_XDECREF(owners[j]);
    free(fs); free(before); free(ok); free(tick); free(stage); free(more); free(sight); free(using); free(owners);
    free(handles); free(wbuf); free(usings);
    return result;
}

/* run_rollout(sims, actions, counts, flags, preps) -> [(decisions_done, tick, stage) or None]

   Many decisions of several independent simulators, actions given up front: actions[j] is int64 (D, n, 2, heads)
   and counts[j] int64 (D,) the ticks of each decision (from Sim._decision_ticks). Each simulator runs on one thread
   from its first decision to its last without coming back to Python, each decision exactly as Sim.step runs it
   (events cleared, ticks, sight update in a world, perception). A decision that needs a Python stage stops that
   simulator there: decisions_done < D and (tick, stage) say where, as run() does. */
static PyObject *py_run_rollout(PyObject *self, PyObject *args) {
    PyObject *sims, *acts, *counts, *flagsl, *preps;
    if (!PyArg_ParseTuple(args, "O!O!O!O!O!", &PyList_Type, &sims, &PyList_Type, &acts, &PyList_Type, &counts,
                          &PyList_Type, &flagsl, &PyList_Type, &preps))
        return NULL;
    Py_ssize_t m = PyList_GET_SIZE(sims);
    size_t mm = (size_t)m + 1;
    FS *fs = calloc(mm, sizeof(FS)), *before = calloc(mm, sizeof(FS));
    int *ok = calloc(mm, sizeof(int)), *tick = calloc(mm, sizeof(int)), *stage = calloc(mm, sizeof(int));
    int *done_n = calloc(mm, sizeof(int)), *dec = calloc(mm, sizeof(int));
    const i64 **cnt = calloc(mm, sizeof(i64 *));
    const i64 **base = calloc(mm, sizeof(i64 *));
    u8 **using = calloc(mm, sizeof(u8 *));
    PyObject **owners = calloc(mm * O_COUNT, sizeof(PyObject *));
    PyObject **handles = calloc(mm, sizeof(PyObject *)), **first = calloc(mm, sizeof(PyObject *));
    Py_buffer *wbuf = calloc(mm, sizeof(Py_buffer));
    PyArrayObject **usings = calloc(mm, sizeof(PyArrayObject *));
    PyObject *result = NULL;
    if (!fs || !before || !ok || !tick || !stage || !done_n || !dec || !cnt || !base || !using || !owners || !handles ||
        !first || !wbuf || !usings) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t j = 0; j < m; j++) {
        PyObject *sim = PyList_GET_ITEM(sims, j), *all = PyList_GET_ITEM(acts, j), *c = PyList_GET_ITEM(counts, j);
        PyObject **own = owners + j * O_COUNT;
        if (owners_of(sim, own) < 0) goto done;
        if (!PyArray_Check(all) || PyArray_TYPE((PyArrayObject *)all) != NPY_INT64 ||
            PyArray_NDIM((PyArrayObject *)all) != 4 || !PyArray_IS_C_CONTIGUOUS((PyArrayObject *)all) ||
            !PyArray_Check(c) || PyArray_TYPE((PyArrayObject *)c) != NPY_INT64 || !PyArray_IS_C_CONTIGUOUS((PyArrayObject *)c) ||
            PyArray_SIZE((PyArrayObject *)c) != PyArray_DIM((PyArrayObject *)all, 0)) {
            PyErr_SetString(Invalid, "rollout actions must be int64 (D, n, 2, heads), counts int64 (D,)");
            goto done;
        }
        dec[j] = (int)PyArray_DIM((PyArrayObject *)all, 0);
        if (dec[j] == 0) { ok[j] = 0; continue; }
        cnt[j] = (const i64 *)PyArray_DATA((PyArrayObject *)c);
        first[j] = PySequence_GetItem(all, 0);
        if (!first[j]) goto done;
        unsigned pyflags = (unsigned)PyLong_AsUnsignedLong(PyList_GET_ITEM(flagsl, j));
        if (PyErr_Occurred()) goto done;
        if (unalias_jumped(own[O_BODY]) < 0) goto done;
        if (setup(&fs[j], sim, (PyArrayObject *)first[j], (int)cnt[j][0], 1, pyflags, PyList_GET_ITEM(preps, j), own,
                  &usings[j], &handles[j], &wbuf[j]) < 0) {
            if (!PyErr_ExceptionMatches(Invalid)) goto done;
            PyErr_Clear();
            ok[j] = 0;
            continue;
        }
        base[j] = fs[j].act;
        size_t stride = (size_t)fs[j].n * 2 * (size_t)fs[j].act_width;
        ok[j] = 1;
        for (int d = 0; d < dec[j] && ok[j]; d++) {
            fs[j].act = base[j] + stride * (size_t)d;
            if (!actions_ok(&fs[j]) || cnt[j][d] < 1) ok[j] = 0;
        }
        fs[j].act = base[j];
        if (!ok[j]) continue;
        fs[j].threads_ok = 0;
        fs[j].sight_par = 0;
        using[j] = (u8 *)PyArray_DATA(usings[j]);
        before[j] = fs[j];
        if (fs[j].has_world) sight_build(DEFAULT_SIGHT);
    }
    Py_BEGIN_ALLOW_THREADS
#pragma omp parallel for schedule(dynamic, 1)
    for (Py_ssize_t j = 0; j < m; j++) {
        if (!ok[j]) continue;
        FS *f = &fs[j];
        size_t stride = (size_t)f->n * 2 * (size_t)f->act_width;
        done_n[j] = dec[j];
        for (int d = 0; d < dec[j]; d++) {
            f->act = base[j] + stride * (size_t)d;
            f->count = (int)cnt[j][d];
            f->rot_ticks = (int)cnt[j][d];
            for (int e = 0; e < 16; e++) memset(f->ev[e], 0, sizeof(double) * (size_t)f->n * 2);
            tick[j] = stage[j] = 0;
            if (ft_run(f, &tick[j], &stage[j], using[j])) {
                done_n[j] = d;
                break;
            }
            if (f->has_world) stage_sight(f, DEFAULT_SIGHT);
            after_step(f, f->count);
        }
    }
    Py_END_ALLOW_THREADS
    result = PyList_New(m);
    if (!result) goto done;
    for (Py_ssize_t j = 0; j < m; j++) {
        if (!ok[j]) {
            Py_INCREF(Py_None);
            PyList_SET_ITEM(result, j, Py_None);
            continue;
        }
        if (put_flags(&fs[j], owners + j * O_COUNT, &before[j]) < 0) { Py_CLEAR(result); goto done; }
        PyList_SET_ITEM(result, j, Py_BuildValue("(iii)", done_n[j], tick[j], stage[j]));
    }
done:
    if (handles) for (Py_ssize_t j = 0; j < m; j++) if (handles[j]) { PyBuffer_Release(&wbuf[j]); Py_DECREF(handles[j]); }
    if (usings) for (Py_ssize_t j = 0; j < m; j++) Py_XDECREF(usings[j]);
    if (first) for (Py_ssize_t j = 0; j < m; j++) Py_XDECREF(first[j]);
    if (owners) for (size_t j = 0; j < (size_t)m * O_COUNT; j++) Py_XDECREF(owners[j]);
    free(fs); free(before); free(ok); free(tick); free(stage); free(done_n); free(dec); free(cnt); free(base);
    free(using); free(owners); free(handles); free(first); free(wbuf); free(usings);
    return result;
}

/* after_step(sim, actions, count): Perception.after_step */
static PyObject *py_after_step(PyObject *self, PyObject *args) {
    PyObject *sim, *act_obj;
    int count;
    if (!PyArg_ParseTuple(args, "OOi", &sim, &act_obj, &count)) return NULL;
    PyObject *owners[O_COUNT] = {0};
    if (owners_of(sim, owners) < 0) return NULL;
    PyArrayObject *act = (PyArrayObject *)act_obj;
    FS f;
    memset(&f, 0, sizeof f);
    PyObject *result = NULL;
    PyObject *nobj = PyObject_GetAttr(sim, N_NAME);
    if (!nobj) goto done;
    f.n = (int)PyLong_AsLong(nobj);
    Py_DECREF(nobj);
    f.threads_ok = f.n >= PARALLEL_MIN_ARENAS;
    f.act = (const i64 *)PyArray_DATA(act);
    f.act_width = (int)PyArray_DIM(act, 2);
    static const char *pnames[] = {"since_hit", "since_hurt", "since_disabled", "since_enemy_swing", "since_whiff",
                                   "combo", "fresh_combo", "enemy_health", "last_action"};
    for (int j = 0; j < NFIELDS; j++) {
        const FieldSpec *spec = &FIELDS[j];
        if (spec->owner != O_PERC) continue;
        PyObject *obj = PyObject_GetAttrString(owners[O_PERC], spec->name);
        if (!obj) goto done;
        if ((spec->flags & F_COPY) && PyArray_Check(obj) && Py_REFCNT(obj) > 2) {
            PyObject *copy = PyArray_NewCopy((PyArrayObject *)obj, NPY_CORDER);
            Py_DECREF(obj);
            if (!copy) goto done;
            if (PyObject_SetAttrString(owners[O_PERC], spec->name, copy) < 0) { Py_DECREF(copy); goto done; }
            obj = copy;
        }
        int rc = array_ptr(obj, spec->type, (npy_intp)f.n * 2 * spec->width, spec->name,
                           (void **)((char *)&f + spec->off));
        Py_DECREF(obj);
        if (rc < 0) goto done;
    }
    (void)pnames;
    PyObject *events = PyObject_GetAttrString(sim, "events");
    if (!events) goto done;
    for (int e = 0; e < 16; e++) {
        PyObject *arr = PyDict_GetItemString(events, EVENT_NAMES[e]);
        void *p;
        if (!arr || array_ptr(arr, T_F64, (npy_intp)f.n * 2, EVENT_NAMES[e], &p) < 0) {
            if (!PyErr_Occurred()) PyErr_SetString(Invalid, "events");
            Py_DECREF(events);
            goto done;
        }
        f.ev[e] = (f64 *)p;
    }
    Py_DECREF(events);
    after_step(&f, count);
    result = Py_None;
    Py_INCREF(result);
done:
    owners_free(owners);
    return result;
}

/* same_attrs(objects, names, expected): whether getattr(objects[i], names[i]) is expected[i] for every i */
static PyObject *py_same_attrs(PyObject *self, PyObject *args) {
    PyObject *objs, *names, *expected;
    if (!PyArg_ParseTuple(args, "O!O!O!", &PyTuple_Type, &objs, &PyTuple_Type, &names, &PyTuple_Type, &expected))
        return NULL;
    Py_ssize_t count = PyTuple_GET_SIZE(objs);
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *v = PyObject_GetAttr(PyTuple_GET_ITEM(objs, i), PyTuple_GET_ITEM(names, i));
        if (!v) { PyErr_Clear(); Py_RETURN_FALSE; }
        int same = v == PyTuple_GET_ITEM(expected, i);
        Py_DECREF(v);
        if (!same) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

static PyObject *py_scratch_size(PyObject *self, PyObject *args) {
    int n;
    if (!PyArg_ParseTuple(args, "i", &n)) return NULL;
    return PyLong_FromSize_t(ft_scratch_size(n));
}

static PyObject *py_set_parallel_min(PyObject *self, PyObject *args) {
    int n;
    if (!PyArg_ParseTuple(args, "i", &n)) return NULL;
    PARALLEL_MIN_ARENAS = n;
    Py_RETURN_NONE;
}

static PyObject *py_threads(PyObject *self, PyObject *args) {
#ifdef _OPENMP
    return PyLong_FromLong(omp_get_max_threads());
#else
    return PyLong_FromLong(1);
#endif
}

static PyObject *py_timing(PyObject *self, PyObject *args) {
#ifdef FT_TIMING
    PyObject *out = PyList_New(ST_COUNT);
    for (int i = 0; i < ST_COUNT; i++) {
        PyList_SET_ITEM(out, i, Py_BuildValue("(dl)", stage_ns[i], stage_calls[i]));
        stage_ns[i] = 0;
        stage_calls[i] = 0;
    }
    return out;
#else
    Py_RETURN_NONE;
#endif
}

static PyMethodDef METHODS[] = {
    {"timing", py_timing, METH_NOARGS, "Per stage nanoseconds and calls since the last read (FT_TIMING builds)."},
    {"run", py_run, METH_VARARGS, "Run the fight tick stages until Python is needed or the decision is done."},
    {"after_step", py_after_step, METH_VARARGS, "Perception.after_step."},
    {"run_rollout", py_run_rollout, METH_VARARGS, "Many decisions of several simulators, actions given up front."},
    {"run_many", py_run_many, METH_VARARGS, "One decision of several simulators, one OpenMP thread each."},
    {"same_attrs", py_same_attrs, METH_VARARGS, "Identity check of attributes against expected objects."},
    {"scratch_size", py_scratch_size, METH_VARARGS, "Bytes of scratch for n arenas."},
    {"threads", py_threads, METH_NOARGS, "OpenMP threads available."},
    {"set_parallel_min", py_set_parallel_min, METH_VARARGS, "Arenas from which loops run in parallel."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef MODULE = {PyModuleDef_HEAD_INIT, "_fast", NULL, -1, METHODS};

PyMODINIT_FUNC PyInit__fast(void) {
    import_array();
    PyObject *m = PyModule_Create(&MODULE);
    if (!m) return NULL;
    for (int j = 0; j < NFIELDS; j++) FIELD_NAMES[j] = PyUnicode_InternFromString(FIELDS[j].name);
    for (int j = 0; j < NFLAGS; j++) FLAG_NAMES[j] = PyUnicode_InternFromString(FLAGS_PY[j].name);
    for (int e = 0; e < 16; e++) EVENT_KEYS[e] = PyUnicode_InternFromString(EVENT_NAMES[e]);
    N_NAME = PyUnicode_InternFromString("n");
    ROT_NAME = PyUnicode_InternFromString("_rotation_ticks");
    WORLD_NAME = PyUnicode_InternFromString("world");
    HANDLES_NAME = PyUnicode_InternFromString("handles");
    RNG_NAME = PyUnicode_InternFromString("rng");
    RAISE_NAME = PyUnicode_InternFromString("_raise_rng");
    CHARGE_NAME = PyUnicode_InternFromString("_charge_rng");
    TIMING_NAME = PyUnicode_InternFromString("timing_rng");
    SCRATCH_NAME = PyUnicode_InternFromString("_fast_scratch");
    USING_NAME = PyUnicode_InternFromString("_fast_using");
    EVENTS_NAME = PyUnicode_InternFromString("events");
    FALL_NAME = PyUnicode_InternFromString("fall_distance");
    JUMPED_NAME = PyUnicode_InternFromString("jumped");
    NOJUMP_NAME = PyUnicode_InternFromString("_no_jump");
    BITGEN_NAME = PyUnicode_InternFromString("bit_generator");
    CAPSULE_NAME = PyUnicode_InternFromString("capsule");
    OWNER_NAMES[O_SIM] = NULL;
    OWNER_NAMES[O_BODY] = PyUnicode_InternFromString("body");
    OWNER_NAMES[O_COMBAT] = PyUnicode_InternFromString("combat");
    OWNER_NAMES[O_ITEMS] = PyUnicode_InternFromString("items");
    OWNER_NAMES[O_PERC] = PyUnicode_InternFromString("perception");
    Invalid = PyErr_NewException("fighter.fast._fast.Invalid", PyExc_ValueError, NULL);
    Py_INCREF(Invalid);
    PyModule_AddObject(m, "Invalid", Invalid);
    PyModule_AddIntConstant(m, "ST_COUNT", ST_COUNT);
    PyModule_AddIntConstant(m, "PY_MELEE", PY_MELEE);
    PyModule_AddIntConstant(m, "PY_USE", PY_USE);
    PyModule_AddIntConstant(m, "PY_ARROWS", PY_ARROWS);
    PyModule_AddIntConstant(m, "PY_AFTER", PY_AFTER);
    PyModule_AddIntConstant(m, "PY_MOVE", PY_MOVE);
    return m;
}
