"""Utility moves the UHC bot never made against Dominance (from a live round
against Dominance machine and the mirror check of the live audits). Every one is opt in, with every flag off nothing
here runs and the scripts list behaves exactly as before.

  UHC_LAVA_OFF=1     offensive lava, the way Dominance and the tutorials pour it (uhc-techniques.md, Lava; the live
                     audit: within 5 blocks, first pour at a median 2.6 to 4.5 s): with a lava bucket, the other player
                     3.0 to 4.4 blocks away, not burning, not in water, lava or a web, a free floor cell under their
                     feet in place reach and our health above LAVA_MIN_HP: aim at the top of the block under their feet
                     and pour (one attempt lasts at most LAVA_TRY ticks, LAVA_EVERY ticks between pours, never with our
                     swing ready and the crosshair on them, a ready hit is worth more).
  UHC_LAVA_BACK=1    picking our own lava back up (on with UHC_LAVA_OFF unless set to 0): once the other player has been
                     2.8 or more blocks from our source for 25 ticks and is 4 or more away, scoop it with the empty
                     bucket (Dominance's own rule), so the second bucket comes back for the next pour.
  UHC_WEB_ESCAPE=1   leaving a cobweb fast: inside a web (other player in reach with our swing ready swings first), pour
                     water on top of the web we stand in (it flows down and washes the web away) when we have water,
                     the cell above the web is free, our eye is not inside a web and the other player is within
                     WEB_WATER_GAP or we burn; otherwise cut the web with the sword (8 ticks). With the eye inside a web
                     (2 high) look straight down: the game puts the water above the head (needs the merged world
                     kernel with the fidelity fix F12, the old kernel places nothing there). Water poured this way is
                     scooped back once out of the web and 3.5 or more away from them.
  UHC_WEB_OFF=1      cobweb offense (Dominance's band): the other player 2.75 to 4.3 blocks away, free, a free floor cell
                     under their feet in reach, 32 ticks since our last web: web their feet (heal bait and chase stop
                     follow from the same rule, it fires whenever they come close while we hold webs).
  UHC_PUNISH_HEAL=1  punish their heal: while they eat a golden apple 3.5 to PUNISH_TO blocks away, only when our state
                     allows it (our health 2+ above theirs or 14+, never while we are low with an apple,
                     since then their eat time is our eat time and the eat script heals us), run straight at them (Dominance drops an apple when someone comes inside 5.5
                     blocks or hits it), the bow only beyond PUNISH_RUN blocks. Lava in reach goes first when
                     UHC_LAVA_OFF is on (its script is earlier). This replaces the older FIX_PUNISH_EAT, which
                     stood still and shot: the arrows landed (24 and 41 eats hit in 200 rounds) but the clone simply
                     ate again 20 ticks later out of our reach and finished MORE apples (25 to 35, 47 to 87).

Counters for the probes: `report(sim)`.
"""

from __future__ import annotations

import os

import numpy as np

from . import actions as A
from . import constants as C
from . import items as I

# UHC_LAVA_OFF=1: Dominance's band rule. =smart (after the panel lost 4 to 20 points with the band rule
# against synth, apple_shielder and the archer): the band rule only when their swing is not charged (under
# LAVA_THEIR_CHARGE), they stand on the ground and they are not backing away from us (a pour on a retreating archer
# misses and costs the chase), or whenever they eat (a 32 tick bite in the lava).
LAVA_MODE = os.environ.get("UHC_LAVA_OFF", "0").strip()
LAVA_OFF = LAVA_MODE not in ("", "0")
LAVA_THEIR_CHARGE = float(os.environ.get("UHC_LAVA_THEIR_CHARGE", "0.6") or 0.6)
LAVA_AWAY_SPEED = 0.08
# UHC_LAVA_WAIT=1: while the other player stands in lava or burns within LAVA_WAIT_GAP, our feet do not walk
# into the pool after them: forward is released (the back key inside LAVA_WAIT_NEAR) and the sprint dropped, aim,
# swing and shield stay with the melee slot. Against apple_shielder the pours alone cost 11 points (our water pours
# and steps into its lava pool).
LAVA_WAIT = os.environ.get("UHC_LAVA_WAIT", "0") == "1"
LAVA_WAIT_GAP = 4.0
LAVA_WAIT_NEAR = 2.6
LAVA_BACK = os.environ.get("UHC_LAVA_BACK", "1" if LAVA_OFF else "0") == "1"
WEB_ESCAPE = os.environ.get("UHC_WEB_ESCAPE", "0") == "1"
# UHC_WEB_OFF=1: Dominance's band. =hit: only in the 6 ticks after we land a hit (they fly back into the band while
# our swing recharges anyway, the "stun web"). The heal bait web (web them, then eat) is the older FIX_EAT_WEB=1,
# which sits before the eat script in the list.
WEB_OFF_MODE = os.environ.get("UHC_WEB_OFF", "0").strip()
WEB_OFF = WEB_OFF_MODE not in ("", "0")
PUNISH_HEAL = os.environ.get("UHC_PUNISH_HEAL", "0") == "1"
ANY = LAVA_OFF or LAVA_BACK or WEB_ESCAPE or WEB_OFF or PUNISH_HEAL

LAVA_MIN, LAVA_MAX = 3.0, 4.4
LAVA_MIN_HP = float(os.environ.get("UHC_LAVA_MIN_HP", "8") or 8)
LAVA_EVERY = int(os.environ.get("UHC_LAVA_EVERY", "60") or 60)
LAVA_TRY = 12
LAVA_RETRY = 20
LAVA_FREE_DIST = 2.8
LAVA_FREE_TICKS = 25
LAVA_SCOOP_GAP = 4.0
WEB_MIN, WEB_MAX = 2.75, 4.3
WEB_EVERY = 32
WEB_TRY = 8
WEB_RETRY = 16
WEB_WATER_GAP = float(os.environ.get("UHC_WEB_WATER_GAP", "6") or 6)
WATER_SCOOP_GAP = 3.5
PUNISH_FROM = 3.5
PUNISH_TO = float(os.environ.get("UHC_PUNISH_TO", "16") or 16)
PUNISH_RUN = 12.0
PUNISH_MIN_HP = float(os.environ.get("UHC_PUNISH_MIN_HP", "6") or 6)
# Pressure their heal only when our own state allows it, our health clearly above theirs or above a
# safe level, and never while we need the heal ourselves (low with an apple): then their eat time is our eat time.
PUNISH_MARGIN = float(os.environ.get("UHC_PUNISH_MARGIN", "2") or 2)
PUNISH_SAFE_HP = float(os.environ.get("UHC_PUNISH_SAFE_HP", "14") or 14)
SWING_SAVE = 0.75  # our charge at or above this with the crosshair on them: the swing goes first
SCOOP_AIM = 4.0  # degrees


class UtilState:
    """Per arena memory of the utility scripts (our sources, cooldowns, attempts) and counters."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.last_tick = np.full(n, -1, dtype=np.int64)
        self.lava_last = np.full(n, -10_000, dtype=np.int64)
        self.lava_try = np.full(n, -10_000, dtype=np.int64)
        self.lava_pending: list = [None] * n
        self.lava_src: list = [[] for _ in range(n)]  # [cell, poured tick, last tick someone was near]
        self.web_last = np.full(n, -10_000, dtype=np.int64)
        self.web_try = np.full(n, -10_000, dtype=np.int64)
        self.web_pending: list = [None] * n
        self.water_pending: list = [None] * n
        self.water_src: list = [None] * n
        self.prev_lava = None
        self.prev_water = None
        self.count = {k: 0 for k in ("lava_pours", "lava_scoops", "webs", "web_water", "web_sword", "water_scoops",
                                     "punish_run", "punish_bow", "lava_hold", "web_hold", "escape_hold", "scoop_hold")}

    def roll(self, sim) -> None:
        """Forget an arena's memory when its round restarted."""
        ticks = np.asarray(sim.ticks, dtype=np.int64)
        fresh = ticks < self.last_tick
        for a in np.flatnonzero(fresh):
            self.lava_last[a] = self.lava_try[a] = self.web_last[a] = self.web_try[a] = -10_000
            self.lava_pending[a] = self.web_pending[a] = self.water_pending[a] = self.water_src[a] = None
            self.lava_src[a] = []
        self.last_tick = ticks.copy()


def state(sim) -> UtilState:
    st = sim.__dict__.get("_util_state")
    if st is None or st.n != sim.n:
        st = UtilState(sim.n)
        sim.__dict__["_util_state"] = st
    if not np.array_equal(st.last_tick, np.asarray(sim.ticks)):
        st.roll(sim)
        _settle(sim, st)
    return st


def report(sim) -> dict:
    st = sim.__dict__.get("_util_state")
    return dict(st.count) if st is not None else {}


def _B():
    from .world import blocks as B

    return B


def _settle(sim, st: UtilState) -> None:
    """Once a decision: turn pending pours and webs that landed into our sources and cooldowns."""
    if sim.world is None:
        return
    B = _B()
    lava_now = sim.items.count[:, 0, I.LAVA_BUCKET].copy()
    water_now = sim.items.count[:, 0, I.WATER_BUCKET].copy()
    if st.prev_lava is not None:
        same = np.asarray(sim.ticks) > 0
        st.count["lava_scoops"] += int(((lava_now > st.prev_lava) & same).sum())
        st.count["water_scoops"] += int(((water_now > st.prev_water) & same).sum())
    # Fluid cells are matched by block family, not by the source state: the live mirror (live_obs.py) only learns the
    # block name, so a live source and a flowing cell look alike there. A pour is also confirmed by the bucket count.
    poured = np.zeros(sim.n, dtype=bool) if st.prev_lava is None else (lava_now < st.prev_lava)
    filled = np.zeros(sim.n, dtype=bool) if st.prev_water is None else (water_now < st.prev_water)
    for a in range(sim.n):
        t = int(sim.ticks[a])
        cell = st.lava_pending[a]
        if cell is not None and (sim.world.block(*cell, arena=a) == B.LAVA or poured[a]):
            st.lava_src[a].append([cell, t, t])
            st.lava_last[a] = t
            st.lava_pending[a] = None
            st.count["lava_pours"] += 1
        cell = st.web_pending[a]
        if cell is not None and sim.world.block(*cell, arena=a) == B.COBWEB:
            st.web_last[a] = t
            st.web_pending[a] = None
            st.count["webs"] += 1
        cell = st.water_pending[a]
        if cell is not None and (sim.world.block(*cell, arena=a) == B.WATER or filled[a]):
            st.water_src[a] = cell
            st.water_pending[a] = None
            st.count["web_water"] += 1
        # our lava sources: drop the gone ones, note when someone was near
        keep = []
        for src in st.lava_src[a]:
            c = src[0]
            if sim.world.block(*c, arena=a) != B.LAVA and t - src[1] > 4:
                continue
            centre = np.array([c[0] + 0.5, c[1], c[2] + 0.5])
            near = min(np.hypot(*(sim.pos[a, s, [0, 2]] - centre[[0, 2]])) for s in (0, 1))
            if near < LAVA_FREE_DIST:
                src[2] = t
            keep.append(src)
        st.lava_src[a] = keep
        if st.water_src[a] is not None and sim.world.block(*st.water_src[a], arena=a) != B.WATER:
            st.water_src[a] = None
    st.prev_lava, st.prev_water = lava_now, water_now


def _aim(sim, seat: int, target: np.ndarray):
    eye = sim.eyes()[:, seat]
    delta = target - eye
    want_yaw = np.degrees(np.arctan2(-delta[:, 0], delta[:, 2]))
    want_pitch = -np.degrees(np.arctan2(delta[:, 1], np.maximum(np.hypot(delta[:, 0], delta[:, 2]), 1e-6)))
    yaw_error = (want_yaw - sim.yaw[:, seat] + 180.0) % 360.0 - 180.0
    pitch_error = want_pitch - sim.pitch[:, seat]
    yaw, pitch = A.turn_indices(yaw_error, pitch_error)
    after_yaw = yaw_error - A.SIM_YAW_STEP[yaw]
    after_pitch = pitch_error - A.SIM_PITCH_STEP[pitch]
    return yaw, pitch, np.hypot(after_yaw, after_pitch)


def _swing_ready(sim, seat: int) -> np.ndarray:
    """Our swing charged and the other body in reach: a hit is worth more than a placement this decision."""
    other = 1 - seat
    gap = np.linalg.norm(sim.pos[:, other] - sim.pos[:, seat], axis=1)
    return (sim.attack_multiplier()[:, seat] >= SWING_SAVE) & (gap <= C.ATTACK_REACH + 0.3)


def _target_cells(sim, seat: int, want: np.ndarray) -> list:
    from .uhc_scripts import _feet_cells

    return _feet_cells(sim, seat, want)


# ---------------------------------------------------------------------------------------------------------- lava
def lava_on(sim, seat: int) -> np.ndarray:
    if not LAVA_OFF or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    from .uhc_scripts import _gap, _has

    st = state(sim)
    other = 1 - seat
    t = np.asarray(sim.ticks, dtype=np.int64)
    gap = _gap(sim, seat)
    free = ~(sim.combat.in_water[:, other] | sim.combat.in_lava[:, other] | sim.combat.in_web[:, other]
             | (sim.combat.fire[:, other] > 0))
    trying = (t - st.lava_try) <= LAVA_TRY
    can = (_has(sim, seat, I.LAVA_BUCKET) & (gap >= LAVA_MIN) & (gap <= LAVA_MAX) & free
           & (sim.hp[:, seat] > LAVA_MIN_HP) & ((t - st.lava_last) >= LAVA_EVERY) & ~_swing_ready(sim, seat)
           & ~sim.combat.in_web[:, seat] & ~sim.combat.in_lava[:, seat]
           & (trying | ((t - st.lava_try) >= LAVA_TRY + LAVA_RETRY)))
    if LAVA_MODE == "smart":
        from .uhc_scripts import _they_eat

        to_us = sim.pos[:, seat] - sim.pos[:, other]
        flat = np.maximum(np.hypot(to_us[:, 0], to_us[:, 2]), 1e-6)
        away = -(sim.vel[:, other, 0] * to_us[:, 0] + sim.vel[:, other, 2] * to_us[:, 2]) / flat
        calm = ((sim.attack_multiplier()[:, other] < LAVA_THEIR_CHARGE) & sim.on_ground[:, other]
                & (away < LAVA_AWAY_SPEED))
        can &= calm | _they_eat(sim, seat) | trying
    cells = _target_cells(sim, seat, can)
    out = np.array([c is not None for c in cells]) & can
    for a in np.flatnonzero(out):
        if not trying[a]:
            st.lava_try[a] = t[a]
        st.lava_pending[a] = cells[a]
    st.count["lava_hold"] += int(out.sum())
    sim.__dict__["_util_lava_cells"] = cells
    return out


def lava_on_plan(sim, seat: int):
    from .uhc_scripts import _place_plan

    item, heads = _place_plan(sim, seat, sim.__dict__.get("_util_lava_cells") or [None] * sim.n, I.LAVA_BUCKET)
    heads = dict(heads)
    heads[A.ATTACK] = np.zeros(sim.n, dtype=np.int64)
    return item, heads


def lava_back(sim, seat: int) -> np.ndarray:
    if not LAVA_BACK or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    from .uhc_scripts import _gap, _has

    st = state(sim)
    gap = _gap(sim, seat)
    eye = sim.eyes()[:, seat]
    out = np.zeros(sim.n, dtype=bool)
    pick = [None] * sim.n
    base = _has(sim, seat, I.EMPTY_BUCKET) & (gap >= LAVA_SCOOP_GAP) & ~sim.combat.in_web[:, seat] \
        & ~sim.combat.in_lava[:, seat] & ~_swing_ready(sim, seat)
    for a in np.flatnonzero(base):
        t = int(sim.ticks[a])
        for c, _poured, near in st.lava_src[a]:
            centre = np.array([c[0] + 0.5, c[1] + 0.5, c[2] + 0.5])
            if t - near >= LAVA_FREE_TICKS and np.linalg.norm(centre - eye[a]) <= 4.2:
                pick[a] = centre
                out[a] = True
                break
    st.count["scoop_hold"] += int(out.sum())
    sim.__dict__["_util_scoop"] = pick
    return out


def _scoop_plan(sim, seat: int, picks: list):
    target = sim.eyes()[:, seat].copy()
    target[:, 1] -= 1.0
    for a, c in enumerate(picks):
        if c is not None:
            target[a] = c
    yaw, pitch, left = _aim(sim, seat, target)
    from .uhc_scripts import _using

    press = (left < SCOOP_AIM) & ~_using(sim, seat)
    zeros = np.zeros(sim.n, dtype=np.int64)
    return np.full(sim.n, I.EMPTY_BUCKET, dtype=np.int64), {
        A.YAW: yaw, A.PITCH: pitch, A.USE: press.astype(np.int64), A.ATTACK: zeros, A.FORWARD: zeros,
        A.SPRINT: zeros, A.LOCK_AIM: zeros}


def lava_back_plan(sim, seat: int):
    return _scoop_plan(sim, seat, sim.__dict__.get("_util_scoop") or [None] * sim.n)


def _merge(first: np.ndarray, item_a, heads_a: dict, item_b, heads_b: dict):
    """Rows where `first` is set take plan a, the rest plan b. A head a plan does not hold is -1 there (not held)."""
    item = np.where(first, item_a, item_b).astype(np.int64)
    heads = {}
    none = np.full(len(first), -1, dtype=np.int64)
    for h in set(heads_a) | set(heads_b):
        heads[h] = np.where(first, heads_a.get(h, none), heads_b.get(h, none)).astype(np.int64)
    return item, heads


def lava_wait(sim, seat: int) -> np.ndarray:
    if not LAVA_WAIT:
        return np.zeros(sim.n, dtype=bool)
    from .uhc_scripts import _gap

    other = 1 - seat
    gap = _gap(sim, seat)
    return (sim.combat.in_lava[:, other] | (sim.combat.fire[:, other] > 0)) & (gap < LAVA_WAIT_GAP)         & ~sim.combat.in_lava[:, seat]


def lava_wait_plan(sim, seat: int):
    from .uhc_scripts import _gap

    gap = _gap(sim, seat)
    fwd = np.where(gap < LAVA_WAIT_NEAR, A.KEY_BACK, A.NEUTRAL_FORWARD).astype(np.int64)
    none = np.full(sim.n, -1, dtype=np.int64)
    return none, {A.FORWARD: fwd, A.SPRINT: np.zeros(sim.n, dtype=np.int64)}


# ----------------------------------------------------------------------------------------------------------- webs
def _eye_in_web(sim, seat: int, a: int) -> bool:
    B = _B()
    e = sim.eyes()[a, seat]
    return sim.world.block(int(np.floor(e[0])), int(np.floor(e[1])), int(np.floor(e[2])), arena=a) == B.COBWEB


def web_escape(sim, seat: int) -> np.ndarray:
    if not WEB_ESCAPE or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    from .uhc_scripts import _gap, _has, _touching_web

    B = _B()
    st = state(sim)
    caught = sim.combat.in_web[:, seat] & ~_swing_ready(sim, seat)
    gap = _gap(sim, seat)
    water_cells = [None] * sim.n
    out = np.zeros(sim.n, dtype=bool)
    eye = sim.eyes()[:, seat]
    for a in np.flatnonzero(caught):
        web = _touching_web(sim, seat, int(a))
        if web is None:
            continue
        out[a] = True
        want_water = _has(sim, seat, I.WATER_BUCKET)[a] and (gap[a] <= WEB_WATER_GAP or sim.combat.fire[a, seat] > 0)
        if not want_water:
            continue
        if _eye_in_web(sim, seat, int(a)):
            # The eye inside a web (a web 2 high): the game's bucket ray hits that web on the face opposite the look
            # (the simulator's world kernel F12), so looking straight down puts the water
            # above the head, which washes the head web after 5 ticks and the feet web after 10 (free in 16 ticks).
            e = sim.eyes()[a, seat]
            top = (int(np.floor(e[0])), int(np.floor(e[1])) + 1, int(np.floor(e[2])))
            if sim.world.block(*top, arena=int(a)) == B.AIR:
                water_cells[a] = ("down", top)
                st.water_pending[a] = top
            continue
        above = (web[0], web[1] + 1, web[2])
        top = np.array([web[0] + 0.5, web[1] + 1.0, web[2] + 0.5])
        if sim.world.block(*above, arena=int(a)) == B.AIR and np.linalg.norm(top - eye[a]) <= 4.3:
            water_cells[a] = above
            st.water_pending[a] = above
    st.count["escape_hold"] += int(out.sum())
    sim.__dict__["_util_escape_water"] = water_cells
    return out


def web_escape_plan(sim, seat: int):
    from .uhc_scripts import _place_plan, _web_out_plan

    cells = sim.__dict__.get("_util_escape_water") or [None] * sim.n
    use_water = np.array([c is not None for c in cells])
    down = np.array([isinstance(c, tuple) and len(c) == 2 and c[0] == "down" for c in cells])
    flat = [None if (c is None or (len(c) == 2 and c[0] == "down")) else c for c in cells]
    item_w, heads_w = _place_plan(sim, seat, flat, I.WATER_BUCKET)
    if down.any():
        from .uhc_scripts import _pour_plan

        item_d, heads_d = _pour_plan(sim, seat)  # look straight down, press once settled
        heads_w = dict(heads_w)
        for h, v in heads_d.items():
            heads_w[h] = np.where(down, v, heads_w.get(h, np.full(sim.n, -1, dtype=np.int64))).astype(np.int64)
        heads_w[A.YAW] = np.where(down, A.NEUTRAL_YAW, heads_w[A.YAW]).astype(np.int64)
    item_s, heads_s = _web_out_plan(sim, seat)
    st = state(sim)
    st.count["web_sword"] += int((sim.combat.in_web[:, seat] & ~use_water).sum())
    heads_w = dict(heads_w)
    heads_w[A.ATTACK] = np.zeros(sim.n, dtype=np.int64)  # the water plan aims down, it must not swing
    return _merge(use_water, item_w, heads_w, item_s, heads_s)


def water_back(sim, seat: int) -> np.ndarray:
    if not WEB_ESCAPE or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    from .uhc_scripts import _gap, _has

    st = state(sim)
    gap = _gap(sim, seat)
    eye = sim.eyes()[:, seat]
    picks = [None] * sim.n
    out = np.zeros(sim.n, dtype=bool)
    base = _has(sim, seat, I.EMPTY_BUCKET) & ~sim.combat.in_web[:, seat] & (gap >= WATER_SCOOP_GAP) \
        & (sim.combat.fire[:, seat] <= 0) & ~sim.combat.in_lava[:, seat]
    for a in np.flatnonzero(base):
        c = st.water_src[a]
        if c is None:
            continue
        centre = np.array([c[0] + 0.5, c[1] + 0.5, c[2] + 0.5])
        if np.linalg.norm(centre - eye[a]) <= 4.2:
            picks[a] = centre
            out[a] = True
    sim.__dict__["_util_water_scoop"] = picks
    return out


def water_back_plan(sim, seat: int):
    return _scoop_plan(sim, seat, sim.__dict__.get("_util_water_scoop") or [None] * sim.n)


def web_on(sim, seat: int) -> np.ndarray:
    if not WEB_OFF or sim.world is None:
        return np.zeros(sim.n, dtype=bool)
    from .uhc_scripts import _gap, _has

    st = state(sim)
    other = 1 - seat
    t = np.asarray(sim.ticks, dtype=np.int64)
    gap = _gap(sim, seat)
    free = ~(sim.combat.in_water[:, other] | sim.combat.in_lava[:, other] | sim.combat.in_web[:, other])
    trying = (t - st.web_try) <= WEB_TRY
    can = (_has(sim, seat, I.COBWEB) & (gap >= WEB_MIN) & (gap <= WEB_MAX) & free & ((t - st.web_last) >= WEB_EVERY)
           & ~_swing_ready(sim, seat) & ~sim.combat.in_web[:, seat] & ~sim.combat.in_lava[:, seat]
           & (trying | ((t - st.web_try) >= WEB_TRY + WEB_RETRY)))
    if WEB_OFF_MODE == "hit":
        can &= (sim.hurt_timer[:, other] >= C.HURT_TICKS - 6) | trying
    cells = _target_cells(sim, seat, can)
    out = np.array([c is not None for c in cells]) & can
    for a in np.flatnonzero(out):
        if not trying[a]:
            st.web_try[a] = t[a]
        st.web_pending[a] = cells[a]
    st.count["web_hold"] += int(out.sum())
    sim.__dict__["_util_web_cells"] = cells
    return out


def web_on_plan(sim, seat: int):
    from .uhc_scripts import _place_plan

    item, heads = _place_plan(sim, seat, sim.__dict__.get("_util_web_cells") or [None] * sim.n, I.COBWEB)
    heads = dict(heads)
    heads[A.ATTACK] = np.zeros(sim.n, dtype=np.int64)
    return item, heads


# --------------------------------------------------------------------------------------------------- punish heal
def punish_heal(sim, seat: int) -> np.ndarray:
    if not PUNISH_HEAL:
        return np.zeros(sim.n, dtype=bool)
    from .uhc_scripts import _can_shoot, _gap, _they_eat

    from .uhc_scripts import LOW_HEALTH, _has

    gap = _gap(sim, seat)
    mine, theirs = sim.hp[:, seat], sim.hp[:, 1 - seat]
    need_heal = (mine <= LOW_HEALTH) & _has(sim, seat, I.GOLDEN_APPLE)
    allowed = ((mine >= theirs + PUNISH_MARGIN) | (mine >= PUNISH_SAFE_HP)) & (mine >= PUNISH_MIN_HP) & ~need_heal
    out = (_they_eat(sim, seat) & (gap >= PUNISH_FROM) & (gap <= PUNISH_TO) & allowed
           & ~sim.combat.in_web[:, seat] & ~sim.combat.in_lava[:, seat])
    out &= (gap <= PUNISH_RUN) | _can_shoot(sim, seat)
    return out


def punish_heal_plan(sim, seat: int):
    from .uhc_scripts import _can_shoot, _close_in_plan, _gap, _punish_eat_plan

    gap = _gap(sim, seat)
    bow = (gap > PUNISH_RUN) & _can_shoot(sim, seat)
    item_r, heads_r = _close_in_plan(sim, seat)
    item_b, heads_b = _punish_eat_plan(sim, seat)
    st = state(sim)
    st.count["punish_run"] += int((~bow & punish_heal(sim, seat)).sum())
    st.count["punish_bow"] += int((bow & punish_heal(sim, seat)).sum())
    return _merge(bow, item_b, heads_b, item_r, heads_r)
