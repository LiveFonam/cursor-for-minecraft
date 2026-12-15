#!/usr/bin/env python3
"""MCSim (NotFabii/MCSim) adapter for the pvp physics bench.

Runs inside WSL against the nvcc-built libmcsim_cuda.so through the C ABI in include/mcsim/api.h
(ctypes only, no numpy or torch). Every scenario places the players with mcsim_set_states_host,
lets them settle, then drives them through mcsim_step_host and reads mcsim_get_states_host after
every tick. Writes results/mcsim.json in tools/physics-bench.

MCSIM_LIB and MCSIM_CUDART name the built library and the CUDA runtime when they are not in the default places
below, ext/MCSim-build and cache/cudatk.
"""
import ctypes as C
import json
import math
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_PATH = os.environ.get("MCSIM_LIB", f"{ROOT}/ext/MCSim-build/libmcsim_cuda.so")
CUDART_PATH = os.environ.get("MCSIM_CUDART", f"{ROOT}/cache/cudatk/nvidia/cu13/lib/libcudart.so.13")
BENCH_TXT = f"{ROOT}/ext/MCSim-build/benchmark.txt"
OUT_PATH = f"{ROOT}/results/mcsim.json"

# Flags and kinds copied from include/mcsim/constants.hpp
FLAG_SWUNG, FLAG_LANDED, FLAG_CRIT, FLAG_SPRINT_KB, FLAG_BLOCKED = 1, 2, 4, 8, 16
FLAG_SPECIAL = 128
USE_SHIELD = 1
PROJ_ARROW = 1
EYE_STANDING = 1.62  # mc::PLAYER_EYE_STANDING, used only to locate the arrow launch point


class Cfg(C.Structure):
    _fields_ = [("arena_half_x", C.c_float), ("arena_half_z", C.c_float), ("arena_height", C.c_float),
                ("max_ticks", C.c_int32), ("spawn_distance_min", C.c_float),
                ("spawn_distance_max", C.c_float), ("spawn_yaw_noise_deg", C.c_float),
                ("auto_reset", C.c_uint8), ("weapon_damage", C.c_float),
                ("weapon_attack_speed", C.c_float), ("armor_points", C.c_float),
                ("armor_toughness", C.c_float), ("armor_kb_resistance", C.c_float),
                ("protection_epf", C.c_float), ("attack_reach", C.c_float),
                ("max_turn_deg_per_tick", C.c_float), ("enable_natural_regen", C.c_uint8),
                ("enable_entity_push", C.c_uint8), ("enable_fall_damage", C.c_uint8),
                ("randomize_attack_order", C.c_uint8), ("initial_food_level", C.c_int32),
                ("initial_saturation", C.c_float), ("seed", C.c_uint64), ("kit_id", C.c_uint8),
                ("enable_shield", C.c_uint8), ("initial_arrows", C.c_int16),
                ("initial_heal_pots", C.c_int16), ("initial_speed_pots", C.c_int16),
                ("initial_strength_pots", C.c_int16), ("initial_food_items", C.c_int16)]


class State(C.Structure):
    _fields_ = [(n, C.c_float) for n in ("x", "y", "z", "vx", "vy", "vz", "yaw", "pitch", "health",
                                          "fall_distance", "last_hurt", "saturation", "exhaustion")] + \
               [(n, C.c_int32) for n in ("attack_ticker", "hurt_time", "damage_cooldown", "no_jump_delay",
                                          "food_level", "food_tick_timer")] + \
               [(n, C.c_uint8) for n in ("on_ground", "is_sprinting", "is_crouching", "horiz_collision",
                                          "selected_slot", "use_kind", "crossbow_loaded", "item_cooldown")] + \
               [(n, C.c_int16) for n in ("use_ticks", "shield_cooldown", "arrows", "heal_pots", "speed_pots",
                                          "strength_pots", "food_items", "speed_ticks", "strength_ticks")]


class Proj(C.Structure):
    _fields_ = [(n, C.c_float) for n in ("x", "y", "z", "vx", "vy", "vz")] + \
               [("owner", C.c_uint8), ("kind", C.c_uint8), ("is_crit", C.c_uint8), ("age", C.c_int16)]


lib = C.CDLL(LIB_PATH)
P = C.POINTER
lib.mcsim_default_config.argtypes = [P(Cfg)]
lib.mcsim_axe_config.argtypes = [P(Cfg)]
lib.mcsim_create.argtypes = [C.c_int32, P(Cfg), C.c_int32]
lib.mcsim_create.restype = C.c_void_p
lib.mcsim_destroy.argtypes = [C.c_void_p]
lib.mcsim_reset_host.argtypes = [C.c_void_p, P(C.c_float)]
lib.mcsim_step_host.argtypes = [C.c_void_p, P(C.c_int8), P(C.c_float), P(C.c_float), P(C.c_float),
                                P(C.c_float), P(C.c_uint8), P(C.c_uint8)]
lib.mcsim_step_gpu.argtypes = [C.c_void_p] + [C.c_void_p] * 7
lib.mcsim_get_states_host.argtypes = [C.c_void_p, P(State), P(C.c_int32)]
lib.mcsim_set_states_host.argtypes = [C.c_void_p, P(State), P(C.c_int32)]
lib.mcsim_get_projectiles_host.argtypes = [C.c_void_p, P(Proj)]
lib.mcsim_sync.argtypes = [C.c_void_p]
DDIM = lib.mcsim_discrete_action_dim()
ODIM = lib.mcsim_obs_dim()
NPROJ = lib.mcsim_max_projectiles()
assert C.sizeof(State) > 0 and DDIM == 8, DDIM


def act(fwd=0, strafe=0, jump=0, sprint=0, sneak=0, attack=0, use=0, slot=-1, dyaw=0.0, dpitch=0.0):
    return (fwd, strafe, jump, sprint, sneak, attack, use, slot, dyaw, dpitch)


IDLE = act()


def make_cfg(kit="sword", armor=False, prot=False):
    cfg = Cfg()
    (lib.mcsim_axe_config if kit == "axe" else lib.mcsim_default_config)(C.byref(cfg))
    cfg.arena_half_x = cfg.arena_half_z = 200.0   # walls 200 blocks away: "no walls nearby"
    cfg.arena_height = 100.0
    cfg.max_ticks = 1000000
    cfg.auto_reset = 0
    cfg.enable_natural_regen = 0                  # no regen, so health lost is exact
    cfg.randomize_attack_order = 0                # only A attacks, keep it deterministic
    if not armor:
        cfg.armor_points = 0.0
        cfg.armor_toughness = 0.0
    cfg.protection_epf = 16.0 if prot else 0.0
    return cfg


class Sim:
    def __init__(self, n, cfg):
        self.n = n
        self.h = lib.mcsim_create(n, C.byref(cfg), 0)
        assert self.h, "mcsim_create failed"
        self.disc = (C.c_int8 * (n * 2 * DDIM))()
        self.aim = (C.c_float * (n * 4))()
        self.obs = (C.c_float * (n * 2 * ODIM))()
        self.dealt = (C.c_float * (n * 2))()
        self.taken = (C.c_float * (n * 2))()
        self.flags = (C.c_uint8 * (n * 2))()
        self.dones = (C.c_uint8 * n)()
        self.st = (State * (n * 2))()
        self.pr = (Proj * (n * NPROJ))()
        assert lib.mcsim_reset_host(self.h, self.obs) == 0

    def close(self):
        lib.mcsim_destroy(self.h)

    def states(self):
        assert lib.mcsim_get_states_host(self.h, self.st, None) == 0
        return [(State.from_buffer_copy(self.st[2 * e]), State.from_buffer_copy(self.st[2 * e + 1]))
                for e in range(self.n)]

    def projectiles(self):
        assert lib.mcsim_get_projectiles_host(self.h, self.pr) == 0
        return [[Proj.from_buffer_copy(self.pr[e * NPROJ + k]) for k in range(NPROJ)] for e in range(self.n)]

    def place(self, specs):
        assert lib.mcsim_get_states_host(self.h, self.st, None) == 0
        for e, pair in enumerate(specs):
            for p, over in enumerate(pair):
                s = self.st[2 * e + p]
                base = dict(x=0.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0, yaw=0.0, pitch=0.0, health=1000.0,
                            fall_distance=0.0, last_hurt=0.0, attack_ticker=100, hurt_time=0,
                            damage_cooldown=0, no_jump_delay=0, on_ground=1, is_sprinting=0, is_crouching=0,
                            horiz_collision=0, selected_slot=0, use_kind=0, use_ticks=0, shield_cooldown=0,
                            item_cooldown=0)
                base.update(over)
                for k, v in base.items():
                    setattr(s, k, v)
        assert lib.mcsim_set_states_host(self.h, self.st, None) == 0

    def step(self, actions):
        for e, pair in enumerate(actions):
            for p, a in enumerate(pair):
                i = 2 * e + p
                for j in range(8):
                    self.disc[i * DDIM + j] = a[j]
                self.aim[2 * i] = a[8]
                self.aim[2 * i + 1] = a[9]
        rc = lib.mcsim_step_host(self.h, self.disc, self.aim, self.obs, self.dealt, self.taken, self.flags,
                                 self.dones)
        assert rc == 0, rc
        return ([(self.flags[2 * e], self.flags[2 * e + 1]) for e in range(self.n)],
                [(self.dealt[2 * e], self.dealt[2 * e + 1]) for e in range(self.n)])


def run(cfg, specs, ctrl, n_ticks, settle=10, settle_ctrl=None, want_proj=False, hook=None):
    """hist[e][t] = (A, B) states before tick t (hist[e][0] = after settling). ev[e][t] = (flagsA, flagsB, dealtA)."""
    sim = Sim(len(specs), cfg)
    sim.place(specs)
    for s in range(settle):
        S = sim.states()
        sim.step([settle_ctrl(e, s, S[e]) if settle_ctrl else (IDLE, IDLE) for e in range(len(specs))])
    hist = [[x] for x in sim.states()]
    ev = [[] for _ in specs]
    projs = [[] for _ in specs]
    for t in range(n_ticks):
        if hook:
            hook(t, sim)
        fl, dl = sim.step([ctrl(e, t, hist[e][-1]) for e in range(len(specs))])
        S = sim.states()
        PR = sim.projectiles() if want_proj else None
        for e in range(len(specs)):
            hist[e].append(S[e])
            ev[e].append((fl[e][0], fl[e][1], dl[e][0]))
            if want_proj:
                projs[e].append(PR[e])
    sim.close()
    return hist, ev, projs


def hdist(a, b):
    return math.hypot(a.x - b.x, a.z - b.z)


def r6(v):
    return round(float(v), 6) + 0.0


# A faces +X (yaw -90 in MCSim: forward = (-sin yaw, cos yaw)), B faces -X (yaw 90).
A_POS = dict(x=0.0, z=0.0, yaw=-90.0)


def b_at(d, **kw):
    out = dict(x=d, z=0.0, yaw=90.0)
    out.update(kw)
    return out


notes = []
scen = {}
unsupported = {}

# ---------------------------------------------------------------- movement
names = ["walk", "sprint", "sprint_jump", "stop"]


def move_ctrl(e, t, S):
    n = names[e]
    if n == "walk":
        return act(fwd=1), IDLE
    if n == "sprint":
        return act(fwd=1, sprint=1), IDLE
    if n == "sprint_jump":
        return act(fwd=1, sprint=1, jump=1), IDLE
    return (act(fwd=1, sprint=1) if t < 20 else IDLE), IDLE


hist, ev, _ = run(make_cfg(), [(A_POS, dict(x=0.0, z=30.0, yaw=0.0))] * 4, move_ctrl, 40)
for e, n in enumerate(names):
    a0 = hist[e][0][0]
    d = [r6(math.hypot(h[0].x - a0.x, h[0].z - a0.z)) for h in hist[e]]
    y = [r6(h[0].y - a0.y) for h in hist[e]]
    scen[n] = {"d": d, "y": y}
scen["stop"]["stop_distance"] = r6(scen["stop"]["d"][40] - scen["stop"]["d"][20])
scen["stop"]["sprint_flag_at_tick_19"] = int(hist[3][20][0].is_sprinting)
notes.append("Movement: one arena per scenario, A at the origin facing +X (yaw -90), B parked 30 blocks away on +Z "
             "with no input, walls 200 blocks away, 10 idle settle ticks. d[k] and y[k] are read from "
             "mcsim_get_states_host after k ticks. stop_distance = d[40] - d[20].")

# ---------------------------------------------------------------- knockback


def hit_records(h, e_ev, max_t=None):
    out = []
    for t, (fa, fb, dealt) in enumerate(e_ev):
        if not fa & FLAG_LANDED or (max_t is not None and t >= max_t):
            continue
        A1, B1 = h[t + 1]
        rec = {"tick": t, "dist": r6(hdist(A1, B1)),
               "kb_h": r6(math.hypot(B1.vx, B1.vz)), "kb_y": r6(B1.vy),
               "travel": r6(hdist(h[t + 11][1], B1)) if t + 11 < len(h) else None,
               "a_before": r6(hdist(h[t + 1][0], h[t][0])),
               "a_after": r6(hdist(h[t + 2][0], h[t + 1][0])) if t + 2 < len(h) else None,
               "a_sprint_after": int(A1.is_sprinting),
               "damage": r6(dealt),
               "dist_at_decision": r6(hdist(h[t][0], h[t][1])),
               "sprint_kb_flag": int(bool(fa & FLAG_SPRINT_KB)),
               "a_sprint_next_tick": int(h[t + 2][0].is_sprinting) if t + 2 < len(h) else None}
        out.append(rec)
    return out


hist, ev, _ = run(make_cfg(), [(A_POS, b_at(2.5))],
                  lambda e, t, S: ((act(attack=1) if t == 0 else IDLE), IDLE), 15)
scen["kb_still"] = {"hits": hit_records(hist[0], ev[0])}

state = {"hit": False}


def kb_sprint_ctrl(e, t, S):
    A, B = S
    if state["hit"]:
        return IDLE, IDLE
    if hdist(A, B) <= 2.8:
        state["hit"] = True
        return act(fwd=1, sprint=1, attack=1), IDLE
    return act(fwd=1, sprint=1), IDLE


hist, ev, _ = run(make_cfg(), [(A_POS, b_at(6.0))], kb_sprint_ctrl, 40)
scen["kb_sprint"] = {"hits": hit_records(hist[0], ev[0])}


def kb_held_ctrl(e, t, S):
    A, B = S
    atk = 1 if (t < 100 and A.attack_ticker >= 13 and hdist(A, B) <= 2.8) else 0
    return act(fwd=1, sprint=1, attack=atk), IDLE


hist, ev, _ = run(make_cfg(), [(A_POS, b_at(6.0))], kb_held_ctrl, 112)
scen["kb_sprint_held"] = {"hits": hit_records(hist[0], ev[0], max_t=100),
                          "attack_attempts": sum(1 for t in range(100) if ev[0][t][0] & FLAG_SWUNG)}
notes.append("Knockback: no armour (armor_points and armor_toughness set to 0 in the config, diamond has 0 knockback "
             "resistance anyway). The controller decides every tick from the state at the start of that tick. MCSim "
             "moves both players before it resolves attacks inside a tick, so 'dist' is the distance when the hit "
             "resolves (after that tick's movement) and 'dist_at_decision' is the distance the controller saw. "
             "kb_h and kb_y are B's velocity read right after the hit tick. travel = B's horizontal displacement "
             "from the end of the hit tick to 10 ticks later. a_before = A's horizontal displacement during the hit "
             "tick (movement happens before the attack resolves), a_after = during the next tick. "
             "a_sprint_after = A's sprint flag at the end of the hit tick, a_sprint_next_tick = one tick later. "
             "kb_sprint: A holds forward + sprint up to and including the hit tick, then no input. "
             "kb_sprint_held: A holds forward + sprint for all ticks and attacks when attack_ticker >= 13 and the "
             "start-of-tick distance is at most 2.8 (ticks 0..99), 12 extra ticks are run so travel exists for late "
             "hits. sprint_kb_flag is MCSim's own FLAG_WAS_SPRINT_KB for that hit. Decisions every tick.")

# ---------------------------------------------------------------- damage


def single_hit(cfg, t_hit, a_over=None, ctrl=None, settle=10, settle_ctrl=None, n=None):
    a = dict(A_POS)
    a.update(a_over or {})
    c = ctrl or (lambda e, t, S: ((act(attack=1) if t == t_hit else IDLE), IDLE))
    hist, ev, _ = run(cfg, [(a, b_at(2.5))], c, n or (t_hit + 3), settle=settle, settle_ctrl=settle_ctrl)
    h, e = hist[0], ev[0]
    fa, fb, dealt = e[t_hit]
    lost = h[t_hit][1].health - h[t_hit + 1][1].health
    return {"landed": bool(fa & FLAG_LANDED), "dealt": dealt, "lost": lost, "crit": bool(fa & FLAG_CRIT),
            "ticker": h[t_hit][0].attack_ticker, "A": h[t_hit + 1][0], "flags": fa}


r = single_hit(make_cfg(), 0)
assert r["landed"]
scen["dmg_full"] = {"damage": r6(r["lost"]), "attack_ticker_at_hit": r["ticker"]}


def swing_then_hit(t_hit):
    # A starts facing away (-X, yaw 90), swings at air at tick 0 (a miss resets MCSim's attack ticker),
    # turns 60 degrees a tick on ticks 1..3 to face B, then attacks at tick t_hit.
    def ctrl(e, t, S):
        if t == 0:
            return act(attack=1), IDLE
        if t == t_hit:
            return act(attack=1, dyaw=60.0 if t <= 3 else 0.0), IDLE
        if t <= 3:
            return act(dyaw=60.0), IDLE
        return IDLE, IDLE
    return single_hit(make_cfg(), t_hit, a_over=dict(yaw=90.0), ctrl=ctrl)


for name, k in (("dmg_half", 6), ("dmg_quarter", 3)):
    r = swing_then_hit(k)
    assert r["landed"], name
    scen[name] = {"damage": r6(r["lost"]), "attack_ticker_at_hit": r["ticker"],
                  "attack_strength": r6(min(1.0, (r["ticker"] + 0.5) / 12.5))}

# crit: one arena per attack tick, A jumps at tick 0 and attacks once at tick t
crit_rows = {}
for pitch in (0.0, 30.0):
    ts = list(range(1, 15))
    hist, ev, _ = run(make_cfg(), [(dict(A_POS, pitch=pitch), b_at(2.5))] * len(ts),
                      lambda e, t, S: ((act(jump=1) if t == 0 else (act(attack=1) if t == ts[e] else IDLE)),
                                       IDLE), 17)
    rows = []
    for e, t in enumerate(ts):
        fa, fb, dealt = ev[e][t]
        A1 = hist[e][t + 1][0]
        rows.append({"attack_tick": t, "landed": int(bool(fa & FLAG_LANDED)), "crit": int(bool(fa & FLAG_CRIT)),
                     "damage": r6(hist[e][t][1].health - hist[e][t + 1][1].health), "a_y": r6(A1.y),
                     "a_fall_distance": r6(A1.fall_distance), "a_on_ground": int(A1.on_ground)})
    crit_rows[pitch] = rows
first0 = next((x for x in crit_rows[0.0] if x["crit"]), None)
first30 = next((x for x in crit_rows[30.0] if x["crit"]), None)
pick, pick_pitch = (first0, 0.0) if first0 else (first30, 30.0)
if pick:
    scen["dmg_crit"] = {"damage": pick["damage"], "attack_tick": pick["attack_tick"], "pitch": pick_pitch,
                        "first_crit_tick_pitch0": first0["attack_tick"] if first0 else None,
                        "first_crit_tick_pitch30": first30["attack_tick"] if first30 else None,
                        "trials_pitch0": crit_rows[0.0], "trials_pitch30": crit_rows[30.0]}
else:
    unsupported["dmg_crit"] = "no attack tick 1..14 after a jump produced a crit in MCSim"

r = single_hit(make_cfg(armor=True), 0)
scen["dmg_armor"] = {"damage": r6(r["lost"])}
r = single_hit(make_cfg(armor=True, prot=True), 0)
scen["dmg_prot"] = {"damage": r6(r["lost"])}

# axe: MCTiers axe kit, slot 1 = diamond axe. Select it on the first settle tick, then 30 idle ticks to charge.
r = single_hit(make_cfg(kit="axe"), 0, settle=31,
               settle_ctrl=lambda e, s, S: ((act(slot=1) if s == 0 else IDLE), IDLE))
assert r["A"].selected_slot == 1
scen["dmg_axe"] = {"damage": r6(r["lost"]), "attack_ticker_at_hit": r["ticker"]}
notes.append("Damage: B health set to 1000 so nobody dies, natural regen off, damage = B's health drop over the hit "
             "tick (matches MCSim's damage_dealt telemetry). No armour = armor_points and armor_toughness 0 in "
             "the config. dmg_armor uses the kit default 20 armour + 8 toughness. dmg_prot adds protection_epf 16 "
             "(MCSim models Prot IV x4 as EPF 16, a flat 64% cut after armour). dmg_half and dmg_quarter: A faces "
             "away, swings at air at tick 0 (MCSim resets the attack ticker on a miss), turns 60 deg a tick to face "
             "B (the default turn clamp), then hits 6 or 3 ticks after the swing, attack_ticker at the hit is "
             "reported. dmg_crit: one arena per attack tick, A jumps at tick 0 and attacks once. With pitch 0 the "
             "eye ray passes over B's 1.8 high box near the apex, so trials with a 30 deg downward pitch are also "
             "run. The reported crit is the earliest MCSim-flagged crit with pitch 0 if any, else pitch 30. "
             "dmg_axe uses MCSim's axe kit (kit_id 1, slot 1 = diamond axe, 9 damage, speed 1.0), armour removed.")

# ---------------------------------------------------------------- shield
# shield_raise: B (axe kit, shield in off hand) holds use from tick 0, A hits with a charged sword at tick k.
ks = list(range(1, 11))
hist, ev, _ = run(make_cfg(kit="axe"), [(A_POS, b_at(2.5))] * len(ks),
                  lambda e, t, S: ((act(attack=1) if t == ks[e] else IDLE), act(use=1)), 12)
blocked, raise_rows = [], []
for e, k in enumerate(ks):
    fa, fb, dealt = ev[e][k]
    b = int(bool(fa & FLAG_BLOCKED) and not fa & FLAG_LANDED and dealt == 0.0)
    blocked.append(b)
    Bk = hist[e][k + 1][1]
    raise_rows.append({"k": k, "blocked": b, "damage": r6(dealt), "b_use_ticks": Bk.use_ticks})
scen["shield_raise"] = {"blocked": blocked,
                        "raise_delay": next((ks[i] for i, b in enumerate(blocked) if b), None),
                        "trials": raise_rows}

# shield_disable: A selects the axe on settle tick 0, B raises the shield on settle tick 10 and holds use forever,
# so at tick 0 B has held it 20 ticks and A's axe is charged (30 ticks). A hits at tick 0. Probe arenas: A hits
# again at tick j (axe naturally recharged when j >= 25). The first j that is blocked = disable_ticks.
js = list(range(1, 131))
nprobe = len(js)


def dis_settle(e, s, S):
    return (act(slot=1) if s == 0 else IDLE), (act(use=1) if s >= 10 else IDLE)


def dis_ctrl(e, t, S):
    hit = t == 0 or (e < nprobe and t == js[e])
    return (act(attack=1) if hit else IDLE), act(use=1)


def dis_hook(t, sim):
    # The blocked axe hit knocks A back (MCSim applies 0.25 recoil to a blocked attacker), which carries A out of
    # reach. Right before its probe tick, each probe arena puts A back on its start spot with zero velocity.
    targets = [e for e in range(nprobe) if js[e] == t]
    if not targets:
        return
    assert lib.mcsim_get_states_host(sim.h, sim.st, None) == 0
    for e in targets:
        s = sim.st[2 * e]
        s.x, s.y, s.z, s.vx, s.vy, s.vz, s.on_ground = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1
    assert lib.mcsim_set_states_host(sim.h, sim.st, None) == 0


hist, ev, _ = run(make_cfg(kit="axe"), [(A_POS, b_at(2.5))] * (nprobe + 1), dis_ctrl, 135, settle=30,
                  settle_ctrl=dis_settle, hook=dis_hook)
a_recoil_dist = hdist(hist[nprobe][30][0], hist[nprobe][30][1])
B_before = hist[nprobe][0][1]
fa0 = ev[nprobe][0][0]
B_after = hist[nprobe][1][1]
probe, probe_rows = [], []
for e, j in enumerate(js):
    fa, fb, dealt = ev[e][j]
    probe.append(int(bool(fa & FLAG_BLOCKED) and not fa & FLAG_LANDED and dealt == 0.0))
    if 95 <= j <= 112:
        probe_rows.append({"j": j, "swung": int(bool(fa & FLAG_SWUNG)), "landed": int(bool(fa & FLAG_LANDED)),
                           "blocked": probe[-1], "damage": r6(dealt),
                           "b_shield_cooldown_before": hist[e][j][1].shield_cooldown,
                           "b_use_ticks_after": hist[e][j + 1][1].use_ticks})
first_block = next((js[i] for i, b in enumerate(probe) if b), None)
ref = hist[nprobe]
cd_zero = next((t for t in range(1, len(ref)) if ref[t][1].shield_cooldown == 0), None)
can_block = next((t for t in range(1, len(ref)) if ref[t][1].use_kind == USE_SHIELD and ref[t][1].use_ticks >= 5
                  and ref[t][1].shield_cooldown == 0), None)
scen["shield_disable"] = {
    "disable_ticks": first_block,
    "first_hit_blocked_and_disabled": int(bool(fa0 & FLAG_BLOCKED) and B_after.shield_cooldown > 0),
    "b_use_ticks_before_hit": B_before.use_ticks, "a_slot": hist[nprobe][0][0].selected_slot,
    "shield_cooldown_after_hit": B_after.shield_cooldown,
    "state_cooldown_zero_after_tick": cd_zero - 1 if cd_zero else None,
    "state_blocking_condition_after_tick": can_block - 1 if can_block else None,
    "probe_unblocked_ticks_range": [js[0], first_block - 1] if first_block else None,
    "a_dist_30_ticks_after_blocked_hit_no_reset": r6(a_recoil_dist),
    "probes_j95_to_112": probe_rows}
notes.append("Shield: MCSim axe kit (kit_id 1) with enable_shield 1, armour removed. B faces A and holds use_item "
             "with the sword slot selected (the shield is the off hand item). shield_raise: one arena per k, B starts "
             "use at tick 0, A hits with a charged sword at tick k, blocked = MCSim's blocked flag with 0 damage. "
             "shield_disable: B has held use for 20 ticks when A hits with a charged diamond axe at tick 0, B keeps "
             "holding use afterwards. disable_ticks is measured with 130 probe arenas (A hits again at tick j), the "
             "first blocked j is reported. The blocked axe hit gives A a 0.25 recoil in MCSim that carries it out of reach, so "
             "each probe arena puts A back on its start spot (2.5 from B, zero velocity) through "
             "mcsim_set_states_host right before its probe tick. Ticks are counted from the disabling hit's tick. The state columns give "
             "the tick when shield_cooldown reaches 0 and when MCSim's blocking condition holds again in an arena "
             "with no probe hit, as the tick at the end of which the condition first holds (MCSim runs item use before "
             "attacks inside a tick, so a hit on the tick right after that is blocked).")

# ---------------------------------------------------------------- bow
# Axe kit slot 3 = bow (6 arrows). A alone, faces +X with pitch 0, draws 25 ticks (ticks 0..24), releases at tick 25.
hist, ev, projs = run(make_cfg(kit="axe"), [(A_POS, dict(x=0.0, z=30.0, yaw=0.0))],
                      lambda e, t, S: ((act(use=1) if t < 25 else IDLE), IDLE), 25 + 31, settle=11,
                      settle_ctrl=lambda e, s, S: ((act(slot=3) if s == 0 else IDLE), IDLE), want_proj=True)
A = hist[0][25][0]
launch = (A.x, A.y + EYE_STANDING - 0.1, A.z)
path, first_v = [], None
for t in range(25, 25 + 30):
    arrows = [p for p in projs[0][t] if p.kind == PROJ_ARROW and p.owner == 0]
    if not arrows:
        break
    p = arrows[0]
    if first_v is None:
        first_v = (p.vx, p.vy, p.vz)
        first_pos = (p.x, p.y, p.z)
    path.append([r6(p.x - launch[0]), r6(p.y - launch[1])])
if path:
    speed0 = math.sqrt(sum((first_pos[i] - launch[i]) ** 2 for i in range(3)))
    scen["bow_full"] = {"speed0": r6(speed0), "path": path, "path_ticks_alive": len(path),
                        "velocity_after_first_tick": [r6(v) for v in first_v],
                        "a_arrows_left": hist[0][-1][0].arrows, "a_slot": A.selected_slot}
    notes.append("bow_full: MCSim axe kit, slot 3 = bow, A draws (use_item held) on ticks 0..24 and releases on tick "
                 "25, which spawns and moves the arrow in the same tick. The launch point is A's eye height minus "
                 "0.1 (MCSim's spawn_projectile, eye 1.62 from constants.hpp), speed0 = length of the arrow's first "
                 "tick displacement from that point. path = [dx, dy] from the launch point after each tick while "
                 "the arrow exists. MCSim deletes an arrow when it reaches y <= 0 (the arena floor), so the path "
                 "stops when it hits the ground (path_ticks_alive entries) instead of running 30 ticks.")
else:
    unsupported["bow_full"] = "no arrow was spawned by the bow release"

# ---------------------------------------------------------------- speed
speed = {}
try:
    bench = open(BENCH_TXT).read()
    best = None
    for line in bench.splitlines():
        if line.startswith("envs="):
            envs = int(line.split("|")[0].split("=")[1])
            full = float(line.split("Full+Obs:")[1].split("M")[0]) * 1e6
            phys = float(line.split("Phys-only:")[1].split("M")[0]) * 1e6
            if best is None or full > best[1]:
                best = (envs, full, phys)
    speed_bench = best
except OSError:
    speed_bench = None

cudart = C.CDLL(CUDART_PATH)
cudart.cudaMalloc.argtypes = [P(C.c_void_p), C.c_size_t]
cudart.cudaMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
cudart.cudaFree.argtypes = [C.c_void_p]


def gpu_loop(n, steps):
    cfg = make_cfg(armor=True)
    cfg.arena_half_x = cfg.arena_half_z = 12.0  # stock arena for the speed test
    cfg.auto_reset = 1
    cfg.max_ticks = 2400
    sim = Sim(n, cfg)
    bufs = []
    sizes = [n * 2 * DDIM, n * 4 * 4, n * 2 * ODIM * 4, n * 8, n * 8, n * 2, n]
    for sz in sizes:
        ptr = C.c_void_p()
        assert cudart.cudaMalloc(C.byref(ptr), sz) == 0
        bufs.append(ptr)
    host_disc = (C.c_int8 * (n * 2 * DDIM))()
    for i in range(n * 2):
        host_disc[i * DDIM + 0] = 1   # W
        host_disc[i * DDIM + 3] = 1   # sprint
        host_disc[i * DDIM + 7] = -1  # keep slot
    host_aim = (C.c_float * (n * 4))()
    assert cudart.cudaMemcpy(bufs[0], host_disc, sizes[0], 1) == 0
    assert cudart.cudaMemcpy(bufs[1], host_aim, sizes[1], 1) == 0
    for _ in range(50):
        lib.mcsim_step_gpu(sim.h, *bufs)
    lib.mcsim_sync(sim.h)
    t0 = time.perf_counter()
    for _ in range(steps):
        lib.mcsim_step_gpu(sim.h, *bufs)
    lib.mcsim_sync(sim.h)
    dt = time.perf_counter() - t0
    for b in bufs:
        cudart.cudaFree(b)
    sim.close()
    return n * steps / dt


def host_loop(n, steps):
    cfg = make_cfg(armor=True)
    cfg.arena_half_x = cfg.arena_half_z = 12.0
    cfg.auto_reset = 1
    cfg.max_ticks = 2400
    sim = Sim(n, cfg)
    acts = [(act(fwd=1, sprint=1), act(fwd=1, sprint=1))] * n
    sim.step(acts)
    t0 = time.perf_counter()
    for _ in range(steps):
        lib.mcsim_step_host(sim.h, sim.disc, sim.aim, sim.obs, sim.dealt, sim.taken, sim.flags, sim.dones)
    dt = time.perf_counter() - t0
    sim.close()
    return n * steps / dt


b1_gpu = gpu_loop(1, 20000)
b1_host = host_loop(1, 5000)
big_gpu = gpu_loop(65536, 300)
gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
if speed_bench:
    speed = {"arena_ticks_per_s": round(speed_bench[1]), "batch": speed_bench[0],
             "hardware": f"GPU {gpu_name}, 20 SMs, 6 GB, CUDA 13.5 build for sm_89, FP32, WSL2",
             "source": "MCSim's own mcsim_benchmark (full step + 76-float obs + telemetry, scripted W+sprint+strafe+"
                       "jump actions with a sword swing every 13 steps), see ext/MCSim-build/benchmark.txt",
             "physics_only_ticks_per_s_same_batch": round(speed_bench[2]),
             "batch1_arena_ticks_per_s_gpu_api": round(b1_gpu),
             "batch1_arena_ticks_per_s_host_api": round(b1_host),
             "batch65536_arena_ticks_per_s_python_loop_gpu_api": round(big_gpu)}
notes.append("Speed: best batch from MCSim's bundled benchmark binary. Batch 1 measured by this adapter: "
             "mcsim_step_gpu called from Python ctypes with device-resident constant actions (W + sprint), 20000 "
             "steps, and mcsim_step_host (host to device and back every tick) 5000 steps. A 65536 batch through "
             "the same Python ctypes loop is also given as a cross-check of the benchmark.")

commit = subprocess.run(["git", "-c", "safe.directory=*", "-C", f"{ROOT}/ext/MCSim", "rev-parse", "--short",
                         "HEAD"], capture_output=True, text=True).stdout.strip()
notes.append("Kit and armour: the README says sword kit only, but this commit also ships the MCTiers axe kit (diamond "
             "axe, off hand shield, bow, crossbow) and exposes armor_points, armor_toughness and protection_epf in "
             "the config, so the no-armour versions were run as the spec asks. The armour fields are one config for "
             "the whole arena (both players), they are not per player. Health is a plain float, set to 1000 through "
             "mcsim_set_states_host.")
notes.append("kb_sprint_held answer: every hit in 100 ticks carried MCSim's sprint knockback flag. The sprint hit clears "
             "A's sprint flag at the end of the hit tick, and with forward + sprint still held MCSim sets it again on "
             "the next tick, so later hits are sprint hits too.")
notes.append("Batch 1 speed is CPU bound (Python ctypes call plus kernel launch) and was measured while other training "
             "jobs ran on this machine, so it varies from run to run, the JSON holds the last run.")
notes.append("Build: nvcc 13.5 from the NVIDIA pip wheels (unzipped on D, no venv), g++ 15.2, glibc 2.43, -O3 "
             "--use_fast_math -std=c++17 -arch=sm_89, same flags as CMakeLists.txt. The test and benchmark needed "
             "--pre-include cstring because g++ 15 no longer pulls in <cstring> for std::memcpy. MCSim sources were "
             "not edited. mcsim_test_physics passed all 8 tests including CPU vs CUDA parity.")
result = {"contestant": "mcsim",
          "version": f"NotFabii/MCSim {commit or 'unknown'}, nvcc 13.5 sm_89 FP32 --use_fast_math, WSL2 g++ 15.2",
          "scenarios": scen, "unsupported": unsupported, "speed": speed, "notes": notes}
with open(OUT_PATH, "w") as f:
    json.dump(result, f, indent=1)
print("wrote", OUT_PATH)
