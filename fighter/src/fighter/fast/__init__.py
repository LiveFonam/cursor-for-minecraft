"""The batched fight tick in C (stage 1 of the speed work).

`Sim.step` hands each decision to `step` below. It runs every tick of the decision in one C call over all
arenas (OpenMP across arenas from PARALLEL_MIN_ARENAS up), and gives a stage back to the NumPy code in
sim.py, movement.py, combat.py, items.py or arrows.py whenever the kernel does not cover what that stage
has to do this tick (an item in use, an arrow in flight, a pressed lock aim, a replaced function). The
kernel reproduces the NumPy code operation by operation in float64, so results are bitwise the same.

FIGHTER_FAST=0 turns it off for the whole process, and `sim._fast_off = True` for one simulator.
"""

from __future__ import annotations

import collections
import hashlib
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np

from .. import actions as A
from .. import arrows as AR
from .. import combat as CB
from .. import constants as C
from .. import items as I
from .. import movement as M
from .. import perception as P
from .. import sim as S

HERE = Path(__file__).resolve().parent
WORLD = HERE.parent / "world"
SOURCES = ("fast.c", "tick.h", "tick.c", "tick_move.c", "tick_after.c", "tick_arrows.c", "tick_driver.c")
CFLAGS = ["-O2", "-std=c11", "-fPIC", "-shared", "-fopenmp", "-ffp-contract=off", "-fno-fast-math",
          "-fvisibility=hidden"]
if os.environ.get("FIGHTER_FAST_OPENMP", "1") == "0":
    CFLAGS.remove("-fopenmp")
if os.environ.get("FIGHTER_FAST_TIMING") == "1":
    CFLAGS.append("-DFT_TIMING")
PARALLEL_MIN_ARENAS = int(os.environ.get("FIGHTER_FAST_PAR_MIN", "512"))
ENABLED = os.environ.get("FIGHTER_FAST", "1") != "0"

# Counts of decisions run through the kernel and of stages handed to Python, for the checks and the report.
STATS: collections.Counter = collections.Counter()
STAGE_NAMES = ("world", "turn", "sneak", "switch", "use", "items", "melee", "move", "after", "collect", "arrows",
               "timers")

# Stage numbers, as in tick.h.
(ST_WORLD, ST_TURN, ST_SNEAK, ST_SWITCH, ST_USE, ST_ITEMS, ST_MELEE, ST_MOVE, ST_AFTER, ST_COLLECT, ST_ARROWS,
 ST_TIMERS, ST_COUNT) = range(13)


def _num(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return f"((int64_t){int(value)})"
    return f"({float(value).hex()})"


def _table(name: str, ctype: str, values) -> str:
    arr = np.asarray(values)
    dims = "".join(f"[{d}]" for d in arr.shape)

    def body(a):
        if a.ndim == 1:
            return "{" + ", ".join(_num(v.item()) if ctype != "int" else str(int(v)) for v in a) + "}"
        return "{" + ", ".join(body(x) for x in a) + "}"

    # FT_CONST_TBL is empty in the C build and __device__ in the GPU build (tick.h)
    return f"static FT_CONST_TBL const {ctype} {name}{dims} = {body(arr)};\n"


def _y_min() -> int:
    from ..world import blocks as B

    return B.Y_MIN


def consts_header() -> str:
    """The constants of the live modules as C, so the kernel always uses the values the NumPy code uses."""
    c = {
        # constants.py
        "TICKS_PER_SECOND": C.TICKS_PER_SECOND, "PLAYER_WIDTH": C.PLAYER_WIDTH, "PLAYER_HEIGHT": C.PLAYER_HEIGHT,
        "EYE_HEIGHT": C.EYE_HEIGHT, "MAX_HEALTH": C.MAX_HEALTH, "ATTACK_REACH": C.ATTACK_REACH,
        "GRAVITY": C.GRAVITY, "VERTICAL_DRAG": C.VERTICAL_DRAG, "AIR_DRAG": C.AIR_DRAG, "GROUND_DRAG": C.GROUND_DRAG,
        "MOVEMENT_SPEED": C.MOVEMENT_SPEED, "SPRINT_MULTIPLIER": C.SPRINT_MULTIPLIER,
        "JUMP_VELOCITY": C.JUMP_VELOCITY, "SPRINT_JUMP_BOOST": C.SPRINT_JUMP_BOOST, "AIR_ACCEL": C.AIR_ACCEL,
        "AIR_ACCEL_SPRINT": C.AIR_ACCEL_SPRINT, "CRIT_MULTIPLIER": C.CRIT_MULTIPLIER, "HURT_TICKS": C.HURT_TICKS,
        "BASE_KNOCKBACK": C.BASE_KNOCKBACK, "SPRINT_KNOCKBACK_BONUS": C.SPRINT_KNOCKBACK_BONUS,
        "KNOCKBACK_ENCHANT_STRENGTH": C.KNOCKBACK_ENCHANT_STRENGTH,
        "KNOCKBACK_VERTICAL_CAP": C.KNOCKBACK_VERTICAL_CAP, "ATTACKER_SLOWDOWN": C.ATTACKER_SLOWDOWN,
        "SHIELD_KNOCKBACK": C.SHIELD_KNOCKBACK, "SAFE_FALL": C.SAFE_FALL, "FALL_EPSILON": C.FALL_EPSILON,
        "FEATHER_FALLING_POINTS": C.FEATHER_FALLING_POINTS, "SHIELD_RAISE_TICKS": C.SHIELD_RAISE_TICKS,
        "SHIELD_DISABLE_TICKS": C.SHIELD_DISABLE_TICKS, "BOW_MAX_SPEED": C.BOW_MAX_SPEED,
        "BOW_FULL_DRAW_TICKS": C.BOW_FULL_DRAW_TICKS, "BOW_MIN_DRAW_TICKS": C.BOW_MIN_DRAW_TICKS,
        "CROSSBOW_SPEED": C.CROSSBOW_SPEED, "CROSSBOW_LOAD_TICKS": C.CROSSBOW_LOAD_TICKS,
        "CROSSBOW_RELOAD_DELAY": C.CROSSBOW_RELOAD_DELAY, "POWER_DAMAGE_PER_LEVEL": C.POWER_DAMAGE_PER_LEVEL,
        "ARROW_BASE_DAMAGE": C.ARROW_BASE_DAMAGE,
        # movement.py
        "SNEAK_HEIGHT": M.SNEAK_HEIGHT, "SNEAK_EYE": M.SNEAK_EYE, "STEP_HEIGHT": M.STEP_HEIGHT,
        "JUMP_COOLDOWN": M.JUMP_COOLDOWN, "TINY_VELOCITY": M.TINY_VELOCITY, "TINY_HORIZONTAL_SQ": M.TINY_HORIZONTAL_SQ,
        "MINOR_WALL_COSINE": M.MINOR_WALL_COSINE, "SPEED_PER_LEVEL": M.SPEED_PER_LEVEL,
        "SPRINT_MIN_FOOD": M.SPRINT_MIN_FOOD, "SWIM_PULL": M.SWIM_PULL, "SWIM_PULL_DOWN": M.SWIM_PULL_DOWN,
        "SWIM_PULL_DOWN_LOOK": M.SWIM_PULL_DOWN_LOOK, "SWIM_HEAD_PROBE": M.SWIM_HEAD_PROBE, "EDGE_STEP": M.EDGE_STEP,
        "EDGE_MAX_STEPS": M.EDGE_MAX_STEPS, "FLUID_ACCEL": M.FLUID_ACCEL, "FLUID_JUMP": M.FLUID_JUMP,
        "FLUID_JUMP_DEPTH": M.FLUID_JUMP_DEPTH, "WATER_DRAG": M.WATER_DRAG, "WATER_SPRINT_DRAG": M.WATER_SPRINT_DRAG,
        "WATER_SINK": M.WATER_SINK, "LAVA_DRAG": M.LAVA_DRAG, "LAVA_SHALLOW_VERTICAL_DRAG": M.LAVA_SHALLOW_VERTICAL_DRAG,
        "LAVA_SINK": M.LAVA_SINK, "HOP_VELOCITY": M.HOP_VELOCITY, "HOP_CLEARANCE": M.HOP_CLEARANCE,
        "WATER_FLOW_PUSH": M.WATER_FLOW_PUSH, "LAVA_FLOW_PUSH": M.LAVA_FLOW_PUSH, "MIN_FLOW_PUSH": M.MIN_FLOW_PUSH,
        "MINEFLAYER_FLUID_INSET": M.MINEFLAYER_FLUID_INSET, "PUSH_STRENGTH": M.PUSH_STRENGTH,
        "PUSH_MIN_AXIS": M.PUSH_MIN_AXIS,
        # combat.py
        "CHARGE_GATE": CB.CHARGE_GATE, "SHIELD_MIN_DAMAGE": CB.SHIELD_MIN_DAMAGE,
        "TINY_SPEED_SQUARED": CB.TINY_SPEED_SQUARED, "JUMP_MIN_SPEED": CB.JUMP_MIN_SPEED,
        "FOLLOWUP_TICKS": CB.FOLLOWUP_TICKS, "DIRECTION_EPSILON": CB.DIRECTION_EPSILON, "FIRE_REST": CB.FIRE_REST,
        "FIRE_PERIOD": CB.FIRE_PERIOD, "LAVA_DAMAGE": CB.LAVA_DAMAGE, "LAVA_IGNITE": CB.LAVA_IGNITE,
        "FIRE_BLOCK_DAMAGE": CB.FIRE_BLOCK_DAMAGE, "FIRE_BLOCK_IGNITE": CB.FIRE_BLOCK_IGNITE,
        "BURN_DAMAGE": CB.BURN_DAMAGE, "FIRE_ASPECT_TICKS": CB.FIRE_ASPECT_TICKS,
        "FIRE_PROTECTION_CUT": CB.FIRE_PROTECTION_CUT, "FIRE_BURN_CAP": CB.FIRE_BURN_CAP, "START_FOOD": CB.START_FOOD,
        "EXHAUSTION_STEP": CB.EXHAUSTION_STEP, "EXHAUST_SPRINT": CB.EXHAUST_SPRINT, "EXHAUST_SWIM": CB.EXHAUST_SWIM,
        "EXHAUST_JUMP": CB.EXHAUST_JUMP, "EXHAUST_SPRINT_JUMP": CB.EXHAUST_SPRINT_JUMP,
        "EXHAUST_ATTACK": CB.EXHAUST_ATTACK, "EXHAUST_CM": CB.EXHAUST_CM, "FAST_REGEN_TICKS": CB.FAST_REGEN_TICKS,
        "SLOW_REGEN_TICKS": CB.SLOW_REGEN_TICKS, "SLOW_REGEN_FOOD": CB.SLOW_REGEN_FOOD,
        "SLOW_REGEN_EXHAUSTION": CB.SLOW_REGEN_EXHAUSTION, "STARVE_TICKS": CB.STARVE_TICKS,
        "REGEN_PERIOD": CB.REGEN_PERIOD, "POISON_PERIOD": CB.POISON_PERIOD,
        "ABSORPTION_PER_LEVEL": CB.ABSORPTION_PER_LEVEL,
        # items.py, arrows.py, perception.py
        "FIST_DAMAGE": I.FIST_DAMAGE, "FIST_SPEED": I.FIST_SPEED, "NO_ITEM": I.NO_ITEM,
        "ARROWS_PER_SIDE": AR.ARROWS_PER_SIDE, "LAUNCH_SPREAD": AR.LAUNCH_SPREAD,
        "SPAWN_BELOW_EYE": AR.SPAWN_BELOW_EYE, "WHIFF_PUNISH_WINDOW": P.WHIFF_PUNISH_WINDOW, "NEVER": P.NEVER,
        "ARROW_DRAG": C.ARROW_DRAG, "ARROW_WATER_DRAG": AR.WATER_DRAG, "DEFLECT_FACTOR": AR.DEFLECT_FACTOR,
        "STICK_BACKOFF": AR.STICK_BACKOFF, "HIT_MARGIN_MAX": AR.HIT_MARGIN_MAX,
        "HIT_MARGIN_START_AGE": AR.HIT_MARGIN_START_AGE, "HIT_MARGIN_PER_TICK": AR.HIT_MARGIN_PER_TICK,
        "SHAKE_TICKS": AR.SHAKE_TICKS, "DESPAWN_TICKS": AR.DESPAWN_TICKS, "PICKUP_HALF_WIDTH": AR.PICKUP_HALF_WIDTH,
        "PICKUP_BELOW": AR.PICKUP_BELOW, "PICKUP_ABOVE_HEAD": AR.PICKUP_ABOVE_HEAD, "ARROW_BOX": AR.ARROW_BOX,
        "ARROW_EYE": AR.ARROW_EYE, "BELOW_WORLD": AR.BELOW_WORLD, "ARROW_GRAVITY": C.ARROW_GRAVITY,
        "PUNCH_PER_LEVEL": C.PUNCH_PER_LEVEL, "PUNCH_LIFT": C.PUNCH_LIFT, "FLAME_TICKS": C.FLAME_TICKS,
        "Y_MIN": _y_min(), "SIGHT_LINES": P.SIGHT_LINES, "BODY_LINES": P.BODY_LINES, "CHEST_HEIGHT": P.CHEST_HEIGHT,
        "FEET_HEIGHT": P.FEET_HEIGHT, "CROSSHAIR_REACH": P.CROSSHAIR_REACH,
    }
    out = ["/* generated by fighter/fast/__init__.py from the live module values: do not edit */\n"]
    out += [f"#define C_{name} {_num(value)}\n" for name, value in c.items()]
    heads = dict(zip(("FORWARD", "STRAFE", "SPRINT", "JUMP", "YAW", "PITCH", "ATTACK", "USE", "WEAPON", "SNEAK",
                      "LOCK_AIM"), (A.FORWARD, A.STRAFE, A.SPRINT, A.JUMP, A.YAW, A.PITCH, A.ATTACK, A.USE, A.WEAPON,
                                    A.SNEAK, A.LOCK_AIM)))
    out += [f"#define A_{name} {value}\n" for name, value in heads.items()]
    out.append(f"#define A_NUM_HEADS {len(A.NVEC)}\n#define A_ATTACK_DOUBLE {A.ATTACK_DOUBLE}\n")
    out.append(f"#define N_YAW_STEPS {len(A.SIM_YAW_STEP)}\n#define N_PITCH_STEPS {len(A.SIM_PITCH_STEP)}\n")
    for name in ("SWORD", "AXE", "BOW", "CROSSBOW"):
        out.append(f"#define W_{name} {getattr(C, name)}\n")
    kinds = ("MELEE", "PROJECTILE", "IN_FIRE", "ON_FIRE", "LAVA", "FALL", "STARVE", "PEARL_LANDING", "MAGIC", "BLAST")
    out += [f"#define K_{name} {getattr(I, name)}\n" for name in kinds]
    out.append(f"#define K_NUM {I.NUM_KINDS}\n")
    effects = ("REGENERATION", "ABSORPTION", "STRENGTH", "SPEED", "POISON", "FIRE_RESISTANCE")
    out += [f"#define E_{name} {getattr(I, name)}\n" for name in effects]
    out.append(f"#define E_NUM {I.NUM_EFFECTS}\n")
    out += [f"#define EV_{name.upper()} {i}\n" for i, name in enumerate(S.EVENT_NAMES)]
    out.append(_table("SIM_YAW_STEP", "double", A.SIM_YAW_STEP))
    out.append(_table("SIM_PITCH_STEP", "double", A.SIM_PITCH_STEP))
    out.append(_table("WEAPON_CHOICES", "int64_t", A.WEAPON_CHOICES))
    out.append(_table("FORWARD_VALUES", "double", A.FORWARD_VALUES))
    out.append(_table("MOVE_FORWARD", "double", M.MOVE_FORWARD))
    out.append(_table("MOVE_STRAFE", "double", M.MOVE_STRAFE))
    out.append(_table("GROUND_ACCEL", "double", M.GROUND_ACCEL))
    out.append(_table("WEB_SCALE", "double", M.WEB_SCALE))
    out.append(_table("USES_ARMOR", "int", CB.USES_ARMOR.astype(int)))
    out.append(_table("IS_FIRE", "int", CB.IS_FIRE.astype(int)))
    out.append(_table("HURT_EXHAUSTION", "double", CB.HURT_EXHAUSTION))
    # the drawn knockback landing tick, as Bodies._landing_cut is made
    cut = np.cumsum(C.KNOCKBACK_DELAY_SPLIT)[:-1]
    out.append(f"#define N_LANDING_CUT {len(cut)}\n")
    charge_cut = np.cumsum(C.CHARGE_PHASE_SPLIT)[:-1]
    out.append(f"#define N_CHARGE_CUT {len(charge_cut)}\n")
    out.append(_table("CHARGE_CUT", "double", charge_cut))
    out.append(_table("LANDING_CUT", "double", cut))
    # the tracked timing's projectile landing tick, as Bodies._projectile_cut is made
    proj_cut = np.cumsum(C.KNOCKBACK_PROJECTILE_SPLIT)[:-1]
    out.append(f"#define N_PROJ_LANDING_CUT {len(proj_cut)}\n")
    out.append(_table("PROJ_LANDING_CUT", "double", proj_cut))
    return "".join(out)


def _numpy_random_lib() -> Path:
    return Path(np.__file__).resolve().parent / "random" / "lib"


def build_extension() -> Path:
    """Compile the extension if needed and return its path. Named by a hash of every input."""
    from ..world import blocks as B

    consts = consts_header()
    blocks = B.header_text()
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update((HERE / name).read_bytes())
    digest.update((WORLD / "kernel.c").read_bytes())
    digest.update(consts.encode() + blocks.encode() + " ".join(CFLAGS).encode())
    digest.update(np.__version__.encode() + sys.version.encode())
    tag = digest.hexdigest()[:16]
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    folder = HERE / "_build"
    out = folder / f"_fast-{tag}{suffix}"
    if out.exists():
        return out
    compiler = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        raise RuntimeError("fighter.fast needs a C compiler")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as work:
        (Path(work) / "blocks_gen.h").write_text(blocks)
        (Path(work) / "fast_consts.h").write_text(consts)
        tmp = Path(work) / out.name
        cmd = [compiler, *CFLAGS, f"-I{work}", f"-I{HERE}", f"-I{WORLD}",
               f"-I{sysconfig.get_paths()['include']}", f"-I{np.get_include()}",
               "-o", str(tmp), str(HERE / "fast.c"), f"-L{_numpy_random_lib()}", "-lnpyrandom", "-lm"]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"building fighter.fast failed:\n{done.stderr}")
        os.replace(tmp, out)
    return out


_ext = None
_load_error: Exception | None = None


def ext():
    """Return the loaded extension, or None when it cannot be built."""
    global _ext, _load_error
    if _ext is None and _load_error is None:
        try:
            path = build_extension()
            loader = importlib.machinery.ExtensionFileLoader("fighter.fast._fast", str(path))
            spec = importlib.util.spec_from_file_location("fighter.fast._fast", str(path), loader=loader)
            module = importlib.util.module_from_spec(spec)
            loader.exec_module(module)
            module.set_parallel_min(PARALLEL_MIN_ARENAS)
            _ext = module
        except Exception as error:  # noqa: BLE001  any build problem leaves the NumPy path in charge
            _load_error = error
    return _ext


# ------------------------------------------------------------------ what must stay as it was imported

_MODULE_FUNCTIONS = {
    M: ("move_bodies", "_impulse", "_server_base", "_store_server_copy", "blocked_knockback", "_deliver_pending",
        "_cut_tiny", "_sprint_state", "_swim_pull", "_jump", "_wall_stop", "_move_flat", "_move_walled",
        "_edge_guard", "_hop", "_move_world", "_settle", "_push_apart", "_flow_push", "Sense"),
    CB: ("armor_scale", "shield_wear", "fall_damage", "_unit", "_protection_points", "_ray_entry"),
    AR: ("step_arrows", "spawn_heights", "carried_velocity", "init_state", "reset_state", "entry_fraction",
         "hit_margin", "_arena_contact", "_world_contact", "_in_water", "_left_world", "_strike", "_strike_slot",
         "_stick", "_update_stuck", "_pick_up", "_drop_unsupported", "body_heights"),
    S: ("look_vectors", "ray_box_entry", "bow_speed"),
}
_METHODS = {
    S.Sim: ("world_view", "step", "_tick", "_turn", "_lock_aim", "_press_sneak", "_switch_weapons", "_use_items", "_melee", "_hurt",
            "_move", "arrow_hit_damage", "_step_arrows", "_advance_timers", "no_ranged", "look", "eyes", "boxes",
            "aim_hits", "update_sight", "_decision_ticks"),
    CB.Combat: ("block_arrow", "melee", "_aim", "charge", "attack_speed", "_pick", "_away", "_blocked_hit", "_wear_shield",
                "_strike", "_push", "hurt", "_take", "_wear_armor", "_refresh_armor", "_wear_weapon", "after_move",
                "_server_tick", "_server_tick_mixed", "_copy_reaches_floor", "_world_contacts", "_burn", "ignite",
                "_land", "_food_tick", "_effects_tick", "_sync_speed", "_hurt_many", "wear_bow", "bow_enchants",
                "body_boxes", "wake_server_copy"),
    M.Bodies: ("heights", "eyes"),
    I.Items: ("tick", "_flying", "collect"),
    P.Perception: ("after_step", "refresh"),
}


def _attr_pairs():
    objs, names = [], []
    for mod, attrs in _MODULE_FUNCTIONS.items():
        for name in attrs:
            objs.append(mod)
            names.append(name)
    for cls, attrs in _METHODS.items():
        for name in attrs:
            objs.append(cls)
            names.append(name)
    return tuple(objs), tuple(names)


_PAIR_OBJECTS, _PAIR_NAMES = _attr_pairs()
_ORIGINAL = tuple(getattr(obj, name) for obj, name in zip(_PAIR_OBJECTS, _PAIR_NAMES))
_TAKE_KNOCKBACK = M.take_knockback
_FIRE = AR.fire


def _unchanged() -> bool:
    """Whether every function the kernel stands in for is still the one imported."""
    return _ext.same_attrs(_PAIR_OBJECTS, _PAIR_NAMES, _ORIGINAL)


_VIEW_METHODS = ("update_all", "update_lines", "lines_seen")


def _view_unchanged(view) -> bool:
    """Whether the world view still runs world/view.py's own sight methods. Checked by origin, since
    fighter.world is imported only once a world is used (`import fighter.sim` must not load it)."""
    cls = type(view)
    if cls.__name__ != "WorldView" or cls.__module__ != __package__.rsplit(".", 1)[0] + ".world.view":
        return False
    for name in _VIEW_METHODS:
        if name in getattr(view, "__dict__", {}):
            return False
        fn = vars(cls).get(name)
        if fn is None or getattr(fn, "__qualname__", "") != f"WorldView.{name}" or fn.__module__ != cls.__module__:
            return False
    return True


def _prep(sim):
    """The config and kit tables the kernel reads, made once per simulator and config."""
    cfg, body, combat = sim.cfg, sim.body, sim.combat
    key = (id(cfg), id(body.cfg), id(combat), cfg.hunger, cfg.natural_regen, cfg.shield_fast_raise, cfg.arena_half,
           sim.melee_only, body.cfg.ceiling, body.cfg.sprint_restart, body.cfg.client_model, body.cfg.knockback_delay,
           body.cfg.knockback_timing, body.cfg.server_copy, len(combat.kits), cfg.charge_phase,
           None if sim.world is None else id(sim.world))
    cached = sim.__dict__.get("_fast_prep")
    if cached is not None and cached[0] == key:
        return cached[1]
    world_fluids = sim.world is not None and bool(sim.world.config.fluids)
    vanilla = body.cfg.vanilla_seats
    delays = body.cfg.delays
    cfgv = np.array([
        float(cfg.arena_half), np.nan if body.cfg.ceiling is None else float(body.cfg.ceiling),
        float(body.cfg.ceiling is not None), float(bool(cfg.hunger)), float(bool(cfg.natural_regen)),
        float(cfg.shield_fast_raise), float(bool(sim.melee_only)), float(world_fluids), float(body.cfg.mixed),
        float(body.cfg.vanilla), float(vanilla[0]), float(vanilla[1]), float(body.cfg.sprint_restart),
        float(delays[0]), float(delays[1]), float(body.cfg.tracks_server), float(len(combat.kits)),
        float(bool(body.cfg.drawn)), float(bool(body.cfg.tracked)), float(bool(cfg.charge_phase)),
    ])
    kits = combat.kits
    prot = np.zeros((len(kits), 6, 4))
    for j, kit in enumerate(kits):
        prot[j, 0] = kit.protection
        prot[j, 1] = kit.fire_protection
        prot[j, 2] = kit.blast_protection
        prot[j, 3] = kit.projectile_protection
        prot[j, 4, 0] = kit.feather_falling

    def as64(x, dtype):
        return np.ascontiguousarray(np.asarray(x, dtype=dtype))

    prep = (
        cfgv,
        as64(combat._t_unbreaking, np.int64), as64(combat._t_knockback, np.float64),
        as64(combat._t_fire_aspect, np.int64), as64(combat._t_power, np.int64), as64(combat._t_punch, np.int64),
        as64(combat._t_flame, np.int64), as64(combat._t_speed[0], np.float64), as64(combat._t_points, np.float64),
        as64(combat._t_tough, np.float64), as64(combat._t_resist, np.float64), as64(combat._t_fire, np.float64),
        as64(prot, np.float64),
    )
    sim.__dict__["_fast_prep"] = (key, prep)
    return prep


def _pyflags_global() -> int | None:
    """Stages that must run in Python for every simulator, or None when whole decisions must."""
    if not _unchanged():
        return None
    flags = 0
    if M.take_knockback is not _TAKE_KNOCKBACK:
        flags |= _ext.PY_MELEE
    if AR.fire is not _FIRE:
        flags |= _ext.PY_USE
    return flags


def _sim_flags(sim, flags: int) -> int:
    if sim.combat._history is not None:
        flags |= _ext.PY_MELEE | _ext.PY_AFTER
    return flags


def _pyflags(sim) -> int | None:
    """Stages that must run in Python this decision, or None when the whole decision must."""
    flags = _pyflags_global()
    if flags is None:
        return None
    return _sim_flags(sim, flags)


def eligible(sim) -> bool:
    return (
        ENABLED
        and type(sim) is S.Sim
        and not sim.__dict__.get("_fast_off", False)
        and sim.pillars is None
        and type(sim.combat) is CB.Combat
        and type(sim.body) is M.Bodies
        and type(sim.items) is I.Items
        and type(sim.perception) is P.Perception
        and ext() is not None
    )


def _ensure_scratch(sim) -> None:
    need = _ext.scratch_size(sim.n)
    scratch = sim.__dict__.get("_fast_scratch")
    if scratch is None or scratch.nbytes < need:
        sim.__dict__["_fast_scratch"] = np.zeros(need, dtype=np.uint8)
    using = sim.__dict__.get("_fast_using")
    if using is None or using.shape != (sim.n, 2):
        sim.__dict__["_fast_using"] = np.zeros((sim.n, 2), dtype=bool)


def _python_stage(sim, a: np.ndarray, tick: int, stage: int, using: np.ndarray) -> None:
    """Run one stage of Sim._tick with the NumPy code, exactly as Sim._tick does."""
    first = tick == 0
    if stage == ST_WORLD:
        if sim.world is not None:
            sim.world.tick(1)
    elif stage == ST_TURN:
        sim._turn(a, first)
    elif stage == ST_SNEAK:
        sim._press_sneak(a[..., A.SNEAK] == 1)
    elif stage == ST_SWITCH:
        sim._switch_weapons(A.WEAPON_CHOICES[a[..., A.WEAPON]])
    elif stage == ST_USE:
        using[...] = sim._use_items(a[..., A.USE] == 1)
    elif stage == ST_ITEMS:
        using |= sim.items.tick()
    elif stage == ST_MELEE:
        clicks = a[..., A.ATTACK]
        held = using.copy()
        if first:
            sim._melee(((clicks > 0) | sim.combat.second_click) & ~held)
            sim.combat.second_click[...] = clicks == A.ATTACK_DOUBLE
        elif sim.combat.second_click.any():
            sim._melee(sim.combat.second_click & ~held)
            sim.combat.second_click[...] = False
    elif stage == ST_MOVE:
        sim._move(a, using.copy())
    elif stage == ST_AFTER:
        sim.combat.after_move(sim.body.jumped)
    elif stage == ST_COLLECT:
        if sim.world is not None:
            sim.items.collect()
    elif stage == ST_ARROWS:
        sim._step_arrows()
    elif stage == ST_TIMERS:
        sim._advance_timers()


def _sight_of(sim) -> int:
    """The sight range the kernel updates the world view with, or 0 when Python's update_sight must run."""
    if sim.world is None:
        return 0
    view = sim.world_view()
    return int(view.sight_range) if _view_unchanged(view) else 0


def _finish(sim, a, count, tick, stage, start, flags, prep, sight) -> bool:
    """Run one decision from (tick, stage), handing stages to Python as the kernel asks. False when the kernel
    refused the state at the start (nothing changed then)."""
    using = sim.__dict__["_fast_using"]
    while True:
        try:
            done, tick, stage = _ext.run(sim, a, count, tick, stage, start, flags, prep, sight)
        except _ext.Invalid:
            if not start:
                raise
            return False
        start = False
        if done:
            break
        STATS["python_" + STAGE_NAMES[stage]] += 1
        _python_stage(sim, a, tick, stage, using)
        stage += 1
        if stage == ST_COUNT:
            tick, stage = tick + 1, 0
    STATS["decisions"] += 1
    if sim.world is not None and not sight:
        sim.update_sight()
    return True


def step(sim, actions: np.ndarray):
    """Sim.step through the kernel. Returns the events, or None when NumPy's step must run instead."""
    flags = _pyflags(sim)
    if flags is None:
        STATS["numpy_patched"] += 1
        return None
    a = actions
    if not (isinstance(a, np.ndarray) and a.dtype == np.int64 and a.flags.c_contiguous):
        a = np.ascontiguousarray(actions, dtype=np.int64)
    if a.ndim != 3 or a.shape[0] != sim.n or a.shape[1] != 2 or a.shape[2] < len(A.NVEC):
        return None
    _ensure_scratch(sim)
    prep = _prep(sim)
    phase = sim._decision_phase
    count = sim._decision_ticks()
    previous = sim._rotation_ticks
    sim._rotation_ticks = count
    sight = _sight_of(sim)
    if not _finish(sim, a, count, 0, 0, True, flags, prep, sight):
        sim._decision_phase = phase
        sim._rotation_ticks = previous
        STATS["numpy_invalid"] += 1
        return None
    return sim.events


def rollout(sims, actions) -> None:
    """Run several decisions for each of several independent simulators, actions given up front: actions[j] has shape
    (decisions, n, 2, heads). Each simulator runs on one OpenMP thread (OMP_NUM_THREADS of them) through all its
    decisions without coming back to Python, so the threads never wait for each other or for the interpreter. Every
    decision is exactly sim.step with that decision's actions, in order. A simulator the kernel cannot take, or a
    decision that needs a Python stage, carries on through the Python path from there."""
    flags_all = _pyflags_global() if ENABLED and ext() is not None else None
    jobs = []
    for sim, acts in zip(sims, actions):
        acts = np.ascontiguousarray(acts, dtype=np.int64)
        fits = (flags_all is not None and eligible(sim) and acts.ndim == 4 and acts.shape[1:3] == (sim.n, 2)
                and acts.shape[3] >= len(A.NVEC) and _sight_of(sim) in (0, _ROLLOUT_SIGHT)
                and (sim.world is None or _sight_of(sim) == _ROLLOUT_SIGHT))
        if not fits:
            for d in range(len(acts)):
                sim.step(acts[d])
            continue
        flags = _sim_flags(sim, flags_all)
        _ensure_scratch(sim)
        prep = _prep(sim)
        state = (sim._decision_phase, sim._rotation_ticks)
        counts = np.array([sim._decision_ticks() for _ in range(len(acts))], dtype=np.int64)
        jobs.append((sim, acts, counts, flags, prep, state))
    if not jobs:
        return
    res = _ext.run_rollout([j[0] for j in jobs], [j[1] for j in jobs], [j[2] for j in jobs], [j[3] for j in jobs],
                           [j[4] for j in jobs])
    for (sim, acts, counts, flags, prep, state), r in zip(jobs, res):
        if r is None:
            sim._decision_phase, sim._rotation_ticks = state
            STATS["numpy_invalid"] += 1
            for d in range(len(acts)):
                sim.step(acts[d])
            continue
        done_n, tick, stage = r
        STATS["decisions"] += done_n
        sight = _sight_of(sim)
        if done_n < len(acts):
            sim._rotation_ticks = int(counts[done_n])
            STATS["python_" + STAGE_NAMES[stage]] += 1
            _python_stage(sim, acts[done_n], tick, stage, sim.__dict__["_fast_using"])
            stage += 1
            if stage == ST_COUNT:
                tick, stage = tick + 1, 0
            _finish(sim, acts[done_n], int(counts[done_n]), tick, stage, False, flags, prep, sight)
            for d in range(done_n + 1, len(acts)):
                sim._rotation_ticks = int(counts[d])
                if not _finish(sim, acts[d], int(counts[d]), 0, 0, True, flags, prep, sight):
                    raise RuntimeError("fighter.fast refused a simulator in the middle of a rollout")
        sim._rotation_ticks = int(counts[-1])


_ROLLOUT_SIGHT = 8  # the sight range fast.c runs rollouts with (world/view.py DEFAULT_SIGHT_RANGE)


def step_many(sims, actions) -> list:
    """One decision for each of several independent simulators, in parallel: each simulator's whole decision runs
    on one OpenMP thread (OMP_NUM_THREADS of them) with the interpreter lock released. Every simulator gets exactly
    what its own `step` gives. Simulators the kernel cannot take run NumPy's step afterwards, one by one, and so do
    the Python stages of the others. Returns the events of each simulator."""
    if not ENABLED or ext() is None:
        return [sim.step(a) for sim, a in zip(sims, actions)]
    flags_all = _pyflags_global()
    jobs, out = [], [None] * len(sims)
    for j, (sim, actions_j) in enumerate(zip(sims, actions)):
        if flags_all is None or not eligible(sim) or (flags := _sim_flags(sim, flags_all)) is None:
            continue
        a = actions_j
        if not (isinstance(a, np.ndarray) and a.dtype == np.int64 and a.flags.c_contiguous):
            a = np.ascontiguousarray(actions_j, dtype=np.int64)
        if a.ndim != 3 or a.shape[0] != sim.n or a.shape[1] != 2 or a.shape[2] < len(A.NVEC):
            continue
        _ensure_scratch(sim)
        prep = _prep(sim)
        phase, previous = sim._decision_phase, sim._rotation_ticks
        count = sim._decision_ticks()
        sim._rotation_ticks = count
        sight = 0
        if sim.world is not None:
            view = sim.world_view()
            sight = int(view.sight_range) if _view_unchanged(view) else 0
        jobs.append((j, sim, a, count, flags, prep, sight, phase, previous))
    if jobs:
        res = _ext.run_many([x[1] for x in jobs], [x[2] for x in jobs], [x[3] for x in jobs], [x[4] for x in jobs],
                            [x[5] for x in jobs], [x[6] for x in jobs])
        for (j, sim, a, count, flags, prep, sight, phase, previous), r in zip(jobs, res):
            if r is None:
                sim._decision_phase, sim._rotation_ticks = phase, previous
                STATS["numpy_invalid"] += 1
                continue
            done, tick, stage = r
            using = sim.__dict__["_fast_using"]
            while not done:
                STATS["python_" + STAGE_NAMES[stage]] += 1
                _python_stage(sim, a, tick, stage, using)
                stage += 1
                if stage == ST_COUNT:
                    tick, stage = tick + 1, 0
                done, tick, stage = _ext.run(sim, a, count, tick, stage, False, flags, prep, sight)
            STATS["decisions"] += 1
            if sim.world is not None and not sight:
                sim.update_sight()
            out[j] = sim.events
    for j, sim in enumerate(sims):
        if out[j] is None:
            out[j] = sim.step(actions[j])
    return out
