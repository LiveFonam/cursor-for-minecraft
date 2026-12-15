from pathlib import Path

import numpy as np

import os

from .aim import hold_fire, shield_hold_on
from .strategies import FAMILIES, OBS_ROUND_TIME, OFFSETS

YAW, PITCH, ATTACK, USE, WEAPON, LOCK = 4, 5, 6, 7, 8, 10
AXE_CHOICE, CROSSBOW_CHOICE, BOW_CHOICE = 1, 3, 4
OBS_CROSSHAIR, OBS_HOLDING_AXE, OBS_MY_SHIELD_UP, OBS_ENEMY_SHIELD_CD = 5, 18, 22, 27
OBS_CHARGE, OBS_ENEMY_CHARGE, OBS_HOLDING_SWORD, OBS_ENEMY_HOLDING_SWORD = 16, 17, 19, 21
OBS_ENEMY_SHIELD_UP, OBS_ENEMY_SHIELD_ACTIVE, OBS_ENEMY_FACING_ANGLE = 25, 26, 29
OBS_MY_SHIELD_CD = 24
FULL_CHARGE = 0.9
GUARD_CHARGE = 0.8
GATE_DEFAULT = True
BREAKER_DEFAULT = False
BREAKER_HOLD = "0"
PRELOAD_DEFAULT = False
BREAK_SHOOT_DEFAULT = False
PRELOAD_WINDOW_DEFAULT = False
CB_USE0_DEFAULT = False
SAFE_LOAD = 8.0


def _flag(name, default):
    v = os.environ.get(name)
    return default if v in (None, "") else v == "1"


def shield_gate_on():
    return _flag("DEMO_SHOOTER_SHIELD_GATE", GATE_DEFAULT)


def breaker_on():
    return _flag("DEMO_SHIELD_BREAKER", BREAKER_DEFAULT)


def preload_on():
    return _flag("DEMO_PRELOAD", PRELOAD_DEFAULT)


def break_shoot_on():
    return _flag("DEMO_BREAK_SHOOT", BREAK_SHOOT_DEFAULT)


def preload_window_on():
    return _flag("DEMO_PRELOAD_WINDOW", PRELOAD_WINDOW_DEFAULT)


def cb_use0_on():
    return _flag("DEMO_CB_USE0", CB_USE0_DEFAULT)


def safe_load():
    return float(os.environ.get("DEMO_SAFE_LOAD") or SAFE_LOAD)


def _drop(masks, row, dim, choice):
    c = OFFSETS[dim] + choice
    if masks[row, c] and masks[row, OFFSETS[dim]:OFFSETS[dim + 1]].sum() > 1:
        masks[row, c] = False


def _force(masks, given, row, dim, choice):
    c = OFFSETS[dim] + choice
    if not given[row, c]:
        return False
    masks[row, OFFSETS[dim]:OFFSETS[dim + 1]] = False
    masks[row, c] = True
    return True


def _only(masks, row, dim, choice):
    c = OFFSETS[dim] + choice
    if not masks[row, c]:
        return False
    masks[row, OFFSETS[dim]:OFFSETS[dim + 1]] = False
    masks[row, c] = True
    return True
OBS_HOLDING_CROSSBOW, OBS_ENEMY_CROSSBOW, OBS_HOLDING_BOW, OBS_ENEMY_BOW, OBS_ENEMY_RANGED_USE = 101, 105, 106, 108, 109
OBS_TRUE_DIST = 110
OBS_LOADED, OBS_CB_CHARGE, OBS_ARROWS, OBS_LAST_USE = 102, 103, 104, 48
RANGE = 4.5
BLOCK_RANGE = RANGE

ROOT = Path(__file__).resolve().parent.parent
SHOOTER = ROOT / "runs/aim-drill-3/Y1"
BLOCKER = ROOT / "runs/block-drill-2/X1"


class LockShooter:

    OBS_LOADED, OBS_CHARGE, OBS_LAST_USE, OBS_BOW_DRAW, OBS_AIM_WIDTHS, OBS_CLEAR = 102, 103, 48, 107, 113, 116

    def act(self, raw, keys=None):
        raw = np.asarray(raw)
        from .strategies import ACTION_DIMS
        a = np.zeros((len(raw), len(ACTION_DIMS)), dtype=np.int64)
        a[:, YAW] = 6
        a[:, PITCH] = 5
        a[:, LOCK] = 1
        bow = raw[:, OBS_HOLDING_BOW] > 0.5
        loaded = raw[:, self.OBS_LOADED] > 0.5
        charging = raw[:, self.OBS_CHARGE] > 0
        held = raw[:, self.OBS_LAST_USE] > 0.5
        aimed = (raw[:, self.OBS_AIM_WIDTHS] * 5 < 1) & (raw[:, self.OBS_CLEAR] > 0.5)
        if shield_hold_on():
            aimed &= ~hold_fire(raw)
        crossbow_use = np.where(~loaded, np.where(held & ~charging, 0, 1),
                                np.where(held, 0, aimed.astype(np.int64)))
        drawn = raw[:, self.OBS_BOW_DRAW] >= 1.0
        bow_use = np.where(drawn & aimed, 0, 1)
        a[:, USE] = np.where(bow, bow_use, crossbow_use)
        return a


def newest(folder):
    return sorted((Path(folder) / "checkpoints").glob("v*"))[-1]


class Skills:
    def __init__(self, shooter=None, blocker=None):
        from .versions import Player
        from .shooter import shooter_from_env
        learned = shooter_from_env() if shooter is None else None
        self.shooter = learned or (LockShooter() if shooter in (None, "lock") else
                                   Player(newest(SHOOTER) if shooter == "drill" else shooter))
        self.blocker = Player(blocker or newest(BLOCKER))
        self.used = {"shooting": 0, "shielding": 0, "gated": 0, "breaker": 0, "breaker_swings": 0}
        self.axed = {}
        self.follow_up = None
        self.lock = LockShooter()
        self.shield_seen = {}
        self.used.update(preload=0, close_load_stops=0, saved=0, break_shots=0, window_loads=0)

    def apply(self, raw, masks, letters, keys):
        raw = np.asarray(raw)
        given = masks.copy()
        dist = raw[:, OBS_TRUE_DIST] * 32
        ranged = (raw[:, OBS_HOLDING_CROSSBOW] > 0.5) | (raw[:, OBS_HOLDING_BOW] > 0.5)
        enemy_ranged = ((raw[:, OBS_ENEMY_CROSSBOW] > 0.5) | (raw[:, OBS_ENEMY_BOW] > 0.5)
                        | (raw[:, OBS_ENEMY_RANGED_USE] > 0.5))
        rules = [FAMILIES[letter].get("rules", {}) for letter in letters]
        shoot = ranged & (dist >= RANGE) & np.array([not r.get("no_ranged") for r in rules], dtype=bool)
        facing_shield = hold_fire(raw)
        if shield_gate_on():
            far = facing_shield & (dist >= RANGE)
            shoot &= ~far
            for row in np.flatnonzero(far):
                self.used["gated"] += 1
                if ranged[row]:
                    _only(masks, row, WEAPON, AXE_CHOICE)
                else:
                    w = masks[row, OFFSETS[WEAPON]:OFFSETS[WEAPON + 1]].copy()
                    masks[row, OFFSETS[WEAPON] + CROSSBOW_CHOICE] = False
                    masks[row, OFFSETS[WEAPON] + BOW_CHOICE] = False
                    if not masks[row, OFFSETS[WEAPON]:OFFSETS[WEAPON + 1]].any():
                        masks[row, OFFSETS[WEAPON]:OFFSETS[WEAPON + 1]] = w
        if breaker_on():
            facing = np.abs(raw[:, OBS_ENEMY_FACING_ANGLE]) <= 0.5
            near = facing & (dist < RANGE) & np.array([not r.get("no_axe") for r in rules], dtype=bool)
            active = near & (raw[:, OBS_ENEMY_SHIELD_ACTIVE] > 0.5)
            rising = near & (raw[:, OBS_ENEMY_SHIELD_UP] > 0.5) & ~active
            sword_ready = ((raw[:, OBS_HOLDING_SWORD] > 0.5) & (raw[:, OBS_CHARGE] >= FULL_CHARGE)
                           & (raw[:, OBS_CROSSHAIR] > 0.5))
            for row in np.flatnonzero(rising & ~sword_ready):
                if _only(masks, row, WEAPON, AXE_CHOICE):
                    self.used["breaker"] += 1
            guard = ((raw[:, OBS_MY_SHIELD_UP] > 0.5) & (raw[:, OBS_ENEMY_HOLDING_SWORD] > 0.5)
                     & (raw[:, OBS_ENEMY_CHARGE] >= GUARD_CHARGE))
            hold = os.environ.get("DEMO_BREAKER_HOLD") or BREAKER_HOLD
            keys = list(keys)
            if hold == "3":
                for row, key in enumerate(keys):
                    t = float(raw[row, OBS_ROUND_TIME])
                    last, axed = self.axed.get(key, (t, False))
                    axed = (axed and t >= last) or bool(raw[row, OBS_MY_SHIELD_CD] > 0)
                    self.axed[key] = (t, axed)
            for row in np.flatnonzero(active):
                if not _only(masks, row, WEAPON, AXE_CHOICE):
                    continue
                self.used["breaker"] += 1
                if raw[row, OBS_HOLDING_AXE] > 0.5 and raw[row, OBS_CROSSHAIR] > 0.5 and not guard[row]:
                    if _only(masks, row, ATTACK, 1):
                        self.used["breaker_swings"] += 1
                        if raw[row, OBS_MY_SHIELD_UP] > 0.5:
                            _only(masks, row, USE, 0)
                else:
                    _only(masks, row, ATTACK, 0)
                    if (hold == "1" or (hold == "2" and raw[row, OBS_MY_SHIELD_UP] > 0.5)
                            or (hold == "3" and not self.axed[keys[row]][1])):
                        _only(masks, row, USE, 1)
        shield = ~ranged & enemy_ranged & (dist >= BLOCK_RANGE) & np.array([not r.get("no_shield") for r in rules], dtype=bool)
        keys = list(keys)
        if hasattr(self.shooter, "observe"):
            self.shooter.observe(raw, keys)
        for gate, expert, dims, name in ((shoot, self.shooter, (YAW, PITCH, USE, LOCK), "shooting"),
                                         (shield, self.blocker, (YAW, PITCH, USE), "shielding")):
            rows = np.flatnonzero(gate)
            if not len(rows):
                continue
            actions = np.asarray(expert.act(raw[rows], keys=[keys[i] for i in rows]))
            self.used[name] += len(rows)
            for row, act in zip(rows, actions):
                for d in dims:
                    choice = OFFSETS[d] + int(act[d])
                    if masks[row, choice]:
                        masks[row, OFFSETS[d]:OFFSETS[d + 1]] = False
                        masks[row, choice] = True
        pre, bs = preload_on(), break_shoot_on()
        if pre or bs:
            self._crossbow(raw, masks, given, rules, enemy_ranged, dist, list(keys), pre, bs)
        if self.follow_up is not None:
            rows = np.flatnonzero(raw[:, OBS_ENEMY_SHIELD_CD] > 0)
            if len(rows):
                self.follow_up.apply(raw, masks, rows, [keys[i] for i in rows])
        return masks

    def _crossbow(self, raw, masks, given, rules, enemy_ranged, dist, keys, pre, bs):
        safe = safe_load()
        use0, pwin = cb_use0_on(), preload_window_on()
        crossbow = raw[:, OBS_HOLDING_CROSSBOW] > 0.5
        loaded = raw[:, OBS_LOADED] > 0.5
        charging = raw[:, OBS_CB_CHARGE] > 0
        window = raw[:, OBS_ENEMY_SHIELD_CD] > 0
        can = np.array([not r.get("no_ranged") and not r.get("no_axe") for r in rules], dtype=bool)
        can &= given[:, OFFSETS[WEAPON] + CROSSBOW_CHOICE]
        if bs:
            for row, key in enumerate(keys):
                t = float(raw[row, OBS_ROUND_TIME])
                last, seen = self.shield_seen.get(key, (t, False))
                seen = (seen and t >= last) or bool(raw[row, OBS_ENEMY_SHIELD_UP] > 0.5)
                self.shield_seen[key] = (t, seen)
            seen = np.array([self.shield_seen[k][1] for k in keys], dtype=bool)
            fire = can & window & loaded
            if fire.any():
                rows = np.flatnonzero(fire & crossbow)
                acts = np.asarray(self.lock.act(raw[rows])) if len(rows) else []
                for row, act in zip(rows, acts):
                    _force(masks, given, row, WEAPON, 0)
                    for d in (YAW, PITCH, USE, LOCK):
                        _force(masks, given, row, d, int(act[d]))
                    self.used["break_shots"] += int(act[USE] == 1 and raw[row, OBS_LAST_USE] <= 0.5)
                for row in np.flatnonzero(fire & ~crossbow):
                    _force(masks, given, row, WEAPON, CROSSBOW_CHOICE)
                    if use0:
                        _force(masks, given, row, USE, 0)
            for row in np.flatnonzero(can & window & crossbow & ~loaded & ~charging):
                _only(masks, row, WEAPON, AXE_CHOICE)
            save = can & ~window & loaded & seen & (dist < safe)
            for row in np.flatnonzero(save):
                self.used["saved"] += 1
                if crossbow[row]:
                    _force(masks, given, row, WEAPON, AXE_CHOICE)
                    _force(masks, given, row, USE, 0)
                else:
                    _drop(masks, row, WEAPON, CROSSBOW_CHOICE)
        if pre:
            empty = can & ~loaded
            near = empty & ~charging & (dist < safe)
            if pwin:
                go = near & window & ~enemy_ranged & (raw[:, OBS_ARROWS] > 0)
                for row in np.flatnonzero(go):
                    self.used["window_loads"] += 1
                    if not crossbow[row]:
                        _force(masks, given, row, WEAPON, CROSSBOW_CHOICE)
                        if use0:
                            _force(masks, given, row, USE, 0)
                        continue
                    _force(masks, given, row, WEAPON, 0)
                    stuck = raw[row, OBS_LAST_USE] > 0.5 and not charging[row]
                    _force(masks, given, row, USE, 0 if stuck else 1)
                near &= ~go
            for row in np.flatnonzero(near):
                self.used["close_load_stops"] += 1
                if crossbow[row]:
                    if not _force(masks, given, row, WEAPON, AXE_CHOICE):
                        _force(masks, given, row, USE, 0)
                else:
                    _drop(masks, row, WEAPON, CROSSBOW_CHOICE)
            far = empty & (dist >= safe) & ~enemy_ranged & (raw[:, OBS_ARROWS] > 0)
            for row in np.flatnonzero(far):
                self.used["preload"] += 1
                if not crossbow[row]:
                    _force(masks, given, row, WEAPON, CROSSBOW_CHOICE)
                    if use0:
                        _force(masks, given, row, USE, 0)
                    continue
                _force(masks, given, row, WEAPON, 0)
                stuck = raw[row, OBS_LAST_USE] > 0.5 and not charging[row]
                _force(masks, given, row, USE, 0 if stuck else 1)
        return masks
