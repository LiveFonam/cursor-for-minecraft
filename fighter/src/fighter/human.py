"""The human profile: the bot plays good but beatable, never through reflexes or knowledge a
person does not have.

Measured (item B) from recorded fights and published numbers: a click
limit, a turn speed cap, knowing only what is on screen, a reaction delay and a 35 ms ping. No aim wobble: nothing
here adds random noise to anything.

Opt in. `UHC_HUMAN=1` gives the learner seat (seat 0) the whole profile, `UHC_HUMAN_OPP=1` gives the scripted opponent
seat (seat 1) the same one. With neither set nothing here is built and every environment runs exactly as before.
Overrides, 0 turns that part off:
    UHC_HUMAN_REACT=3,5      reaction ticks, drawn once per round (150 to 250 ms)
    UHC_HUMAN_PING_MS=35     added to the reaction, so 185 to 285 ms in all
    UHC_HUMAN_FOV=70         vertical field of view in degrees, 16:9 (UHC_HUMAN_ASPECT), so 102.4 across
    UHC_HUMAN_SOUND=16       blocks a sound is heard from
    UHC_HUMAN_SECTOR=45      degrees a sound's bearing is rounded to
    UHC_HUMAN_CPS=8          swings in any 20 ticks
    UHC_HUMAN_GAP=2          ticks between two swings
    UHC_HUMAN_YAW=40         yaw degrees a tick
    UHC_HUMAN_PITCH=15       pitch degrees a tick
UHC_VIEW_HISTORY still sets the history inputs of the learner (h96 was trained with 4).

Two parts:
- `HumanView` is what a seat knows of the other player: the view delay of view_delay.py (the other player seen late,
  the own body live), plus the field of view with line of sight, the memory of the last sighting, sound cues and the
  hidden item switches. It swaps the other player's arrays (and the seat's memory of them) for the believed ones
  while that seat builds its observation, its masks, its scripts and its melee slot, or (seat 1) its scripted moves.
- `HumanLimits` is what a seat's body can do: the turn cap with carry, the click limit, and lock aim as a capped turn
  toward where the seat believes the other player is. Applied to the final actions right before `sim.step`.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np

from . import actions as A
from . import arrows as AR
from . import constants as C
from . import items as I
from .perception import BODY_LINES, CHEST_HEIGHT, FEET_HEIGHT, SIGHT_LINES, EnemySight
from .view_delay import OpponentView, ViewDelay, _pair, _wrap

TICK_MS = 1000.0 / C.TICKS_PER_SECOND
SECOND_TICKS = C.TICKS_PER_SECOND
# Sound distance bands: a cue at a true horizontal distance below each edge is placed at the band's middle.
SOUND_EDGES = (3.0, 6.0, 10.0)
SOUND_PLACES = (2.0, 4.5, 8.0, 13.0)
# Height bands of a sound (the source's chest against the listener's eye) and where each places it.
SOUND_V_EDGES = (-4.0, -1.5, 1.5, 4.0)
SOUND_V_PLACES = (-6.0, -2.75, 0.0, 2.75, 6.0)
# Item counts whose change makes a sound (a block or web placed, a bucket poured or filled).
SOUND_ITEMS = (I.BLOCK, I.COBWEB, I.WATER_BUCKET, I.LAVA_BUCKET, I.EMPTY_BUCKET)
FOOTSTEP_SPEED = 0.08  # blocks a tick, about a third of walking speed
CONFLICTS = ("UHC_VIEW_DELAY", "UHC_VIEW_PING", "UHC_VIEW_ZERO", "UHC_VIEW_OPP", "UHC_ACT_DELAY")


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip() not in ("", "0")


def _num(name: str, default: float) -> float:
    text = os.environ.get(name, "").strip()
    return float(text) if text else float(default)


@dataclass(frozen=True)
class HumanProfile:
    """The caps of item B. `learner` and `opponent` say which seats get them."""

    react: tuple[int, int] = (3, 5)
    ping_ms: float = 35.0
    fov: float = 70.0
    aspect: float = 16.0 / 9.0
    sound: float = 16.0
    sector: float = 45.0
    cps: int = 8
    gap: int = 2
    yaw: float = 40.0
    pitch: float = 15.0
    history: int = 0
    footstep_ticks: int = 8
    learner: bool = True
    opponent: bool = False

    @property
    def ping_ticks(self) -> float:
        return self.ping_ms / TICK_MS

    def seats(self) -> tuple[bool, bool]:
        return (self.learner, self.opponent)

    @classmethod
    def from_env(cls) -> "HumanProfile | None":
        """The profile UHC_HUMAN and UHC_HUMAN_OPP ask for, or None when neither is set (the old behaviour)."""
        learner, opponent = _flag("UHC_HUMAN"), _flag("UHC_HUMAN_OPP")
        if not (learner or opponent):
            return None
        clash = [name for name in CONFLICTS if os.environ.get(name, "").strip()]
        if clash:
            raise ValueError(f"UHC_HUMAN brings its own delay, unset {', '.join(clash)}")
        return cls(
            react=_pair(os.environ.get("UHC_HUMAN_REACT"), (3, 5)),
            ping_ms=_num("UHC_HUMAN_PING_MS", 35.0),
            fov=_num("UHC_HUMAN_FOV", 70.0),
            aspect=_num("UHC_HUMAN_ASPECT", 16.0 / 9.0),
            sound=_num("UHC_HUMAN_SOUND", 16.0),
            sector=_num("UHC_HUMAN_SECTOR", 45.0),
            cps=int(_num("UHC_HUMAN_CPS", 8)),
            gap=int(_num("UHC_HUMAN_GAP", 2)),
            yaw=_num("UHC_HUMAN_YAW", 40.0),
            pitch=_num("UHC_HUMAN_PITCH", 15.0),
            history=int(os.environ.get("UHC_VIEW_HISTORY", "0") or 0),
            learner=learner,
            opponent=opponent,
        )


# ---------------------------------------------------------------------------------------------- geometry


def look_basis(yaw: np.ndarray, pitch: np.ndarray):
    """Forward, right and up unit vectors of a look (yaw 0 faces +Z, positive pitch looks down)."""
    y = np.radians(yaw)
    p = np.radians(pitch)
    sy, cy, sp, cp = np.sin(y), np.cos(y), np.sin(p), np.cos(p)
    forward = np.stack([-sy * cp, -sp, cy * cp], axis=-1)
    right = np.stack([cy, np.zeros_like(cy), sy], axis=-1)
    up = np.stack([-sy * sp, cp, cy * sp], axis=-1)
    return forward, right, up


def in_view(eye: np.ndarray, yaw: np.ndarray, pitch: np.ndarray, points: np.ndarray, fov: float, aspect: float):
    """Whether each point is inside the view frustum of an eye. eye (n, 3), yaw and pitch (n,), points (n, ..., 3).
    A fov of 0 or less sees all around."""
    if fov <= 0.0:
        return np.ones(points.shape[:-1], dtype=bool)
    tan_v = math.tan(math.radians(fov) / 2.0)
    tan_h = tan_v * aspect
    forward, right, up = look_basis(yaw, pitch)
    extra = points.ndim - 2
    shape = (len(eye),) + (1,) * extra + (3,)
    d = points - eye.reshape(shape)
    f = (d * forward.reshape(shape)).sum(axis=-1)
    r = (d * right.reshape(shape)).sum(axis=-1)
    u = (d * up.reshape(shape)).sum(axis=-1)
    ahead = f > 1e-6
    safe = np.where(ahead, f, 1.0)
    return ahead & (np.abs(r) <= tan_h * safe) & (np.abs(u) <= tan_v * safe)


def body_points(sim, who: int) -> np.ndarray:
    """The chest, head and feet points of one seat's body (the first 3 sight lines of perception.py), (n, 3, 3)."""
    feet = sim.pos[:, who]
    heads = np.broadcast_to(sim.body.eyes(), (sim.n, 2))[:, who]
    out = np.repeat(feet[:, None, :], BODY_LINES, axis=1)
    out[:, 0, 1] += CHEST_HEIGHT
    out[:, 1, 1] += heads
    out[:, 2, 1] += FEET_HEIGHT
    return out


def sound_place(listener: np.ndarray, listener_yaw: np.ndarray, source: np.ndarray, sector: float) -> np.ndarray:
    """Where a sound places its source (a chest point) for a listener (an eye): the bearing rounded to `sector`
    degrees of the listener's facing, the horizontal distance rounded to a band, the height difference rounded to a
    band (below, a little below, level, a little above, above, as directional audio tells it). Returns the feet
    position it implies (n, 3). Deterministic, no noise."""
    dx = source[:, 0] - listener[:, 0]
    dz = source[:, 2] - listener[:, 2]
    bearing = np.degrees(np.arctan2(-dx, dz))
    rel = _wrap(bearing - listener_yaw)
    if sector > 0.0:
        rel = np.round(rel / sector) * sector
    heading = np.radians(listener_yaw + rel)
    dist = np.hypot(dx, dz)
    band = np.asarray(SOUND_PLACES)[np.digitize(dist, SOUND_EDGES)]
    rise = np.asarray(SOUND_V_PLACES)[np.digitize(source[:, 1] - listener[:, 1], SOUND_V_EDGES)]
    return np.stack([listener[:, 0] - np.sin(heading) * band, listener[:, 1] + rise - CHEST_HEIGHT,
                     listener[:, 2] + np.cos(heading) * band], axis=-1)


def sound_cell(listener: np.ndarray, listener_yaw: np.ndarray, point: np.ndarray, sector: float) -> np.ndarray:
    """Which rounded bearing and distance band a point falls in for a listener, as one integer per row (what a sound
    from there would say). Two points with the same cell cannot be told apart by ear."""
    dx = point[:, 0] - listener[:, 0]
    dz = point[:, 2] - listener[:, 2]
    rel = _wrap(np.degrees(np.arctan2(-dx, dz)) - listener_yaw)
    slots = int(round(360.0 / sector)) if sector > 0.0 else 1
    turn = np.mod(np.round(rel / sector).astype(np.int64), slots) if sector > 0.0 else np.zeros(len(rel), np.int64)
    band = np.digitize(np.hypot(dx, dz), SOUND_EDGES)
    rise = np.digitize(point[:, 1] - listener[:, 1], SOUND_V_EDGES)
    return (turn * 8 + band) * 8 + rise


# ---------------------------------------------------------------------------------------------- the view

# How a field of the other player is shown while they are not seen. "hold" keeps the last seen value, "up" counts on
# from it (their cooldown), "down" counts down to 0 from it, "heard" shows the delayed value only within sound range
# (eating), "belief" is the believed position.
UNSEEN = {
    "pos": "belief",
    "attack_ticks": "up",
    "hurt_timer": "down",
    "shield_disabled": "down",
    "combat.fire": "down",
    "items.use_ticks": "heard",
    "perception.seen_pos": "belief",
}
# The seat's own memory fields that stay the delayed value (its own hits, its combo, the health it believes they
# have, when it last saw or heard them swing).
OWN_MEMORY = ("perception.since_enemy_swing", "perception.since_hit", "perception.combo", "perception.enemy_health")


class HumanView(OpponentView):
    """`OpponentView` with the field of view, line of sight, the memory of the last sighting and sound cues.

    Everything is recorded live at the end of each decision and read through the same delay, so a sighting or a
    sound reaches the seat 185 to 285 ms after it happened. The memory advances exactly once per decision, in
    `record`, along that delayed timeline.
    """

    def __init__(self, sim, profile: HumanProfile, seed: int = 0, me: int = 0, history: int = 0):
        ping_slots = int(math.ceil(profile.ping_ticks))
        cfg = ViewDelay(react=tuple(profile.react), ping=(ping_slots, ping_slots), history=int(history), step=2,
                        arrows=True)
        super().__init__(sim, cfg, seed=seed, me=me)
        self.profile = profile
        n = sim.n
        self.delay = np.zeros(n, dtype=np.float64)
        self.vis = np.zeros((self.depth, n, SIGHT_LINES), dtype=bool)
        self.arrow_vis = np.zeros((self.depth, n, sim.arrow_on.shape[1]), dtype=bool)
        self.heard = np.zeros((self.depth, n), dtype=bool)
        self.heard_xz = np.zeros((self.depth, n, 3))  # where each sound placed the other player's feet
        # where the listener was and faced when it heard, and the cell the sound said (sound_cell)
        self.heard_at = np.zeros((self.depth, n, 3))
        self.heard_yaw = np.zeros((self.depth, n))
        self.heard_cell = np.zeros((self.depth, n), dtype=np.int64)
        self.shown_pos = np.zeros((self.depth, n, 3))
        self.shown_yaw = np.zeros((self.depth, n))
        self.mem = {path: np.array(self._slice(path, seat)) for path, _kind, seat in self.specs if seat is not None}
        self.mem_tick = np.zeros(n)
        self.belief = np.zeros((n, 3))
        self.seen_now_flag = np.ones(n, dtype=bool)
        self.lines_now = np.ones((n, SIGHT_LINES), dtype=bool)
        self.arrows_now = np.ones((n, sim.arrow_on.shape[1]), dtype=bool)
        self.heard_upto = np.zeros(n)
        self.last_step = np.full(n, -(10**9), dtype=np.int64)
        self.item_seen = np.zeros((n, len(SOUND_ITEMS)), dtype=np.int64)
        self._delayed = None
        self.stats = {"decisions": 0, "unseen": 0, "sounds": 0, "sound_moves": 0}
        # Live (fighter.live_obs): nothing steps the simulator, so its events stay 0. The live client's reports give
        # the other player's swing (their attack ticks start over) and a hit taken (the seat's own health falls).
        self.live = False
        self.prev_tick = np.array(sim.ticks, dtype=np.int64)
        self.prev_hp = np.array(sim.hp[:, me], dtype=np.float64)

    # ------------------------------------------------------------------ what is seen and heard now (live)
    def _lines(self) -> np.ndarray:
        sim = self.sim
        if sim.world is not None:
            return sim.world_view().lines_seen(np.arange(sim.n), self.me, SIGHT_LINES)
        if sim.pillars is not None:
            return sim.perception.open_lines[:, self.me].copy()
        return np.ones((sim.n, SIGHT_LINES), dtype=bool)

    def _sight_now(self) -> tuple[np.ndarray, np.ndarray]:
        """The seen sight lines (inside the view and open) and the seen arrow slots, for the live state."""
        sim, me, prof = self.sim, self.me, self.profile
        eye = sim.eyes()[:, me]
        yaw, pitch = sim.yaw[:, me], sim.pitch[:, me]
        lines = self._lines()
        inside = in_view(eye, yaw, pitch, body_points(sim, self.you), prof.fov, prof.aspect)
        seen = np.zeros_like(lines)
        seen[:, :BODY_LINES] = lines[:, :BODY_LINES] & inside
        seen[:, BODY_LINES:] = lines[:, BODY_LINES:] & seen[:, :BODY_LINES].any(axis=1, keepdims=True)
        arrows = in_view(eye, yaw, pitch, sim.arrow_pos, prof.fov, prof.aspect)
        return seen, arrows

    def _sounds_now(self) -> tuple[np.ndarray, np.ndarray]:
        """Which arenas heard the other player this decision, and where each sound places them (x, z)."""
        sim, me, you, prof = self.sim, self.me, self.you, self.profile
        n = sim.n
        if prof.sound <= 0.0:
            return np.zeros(n, dtype=bool), np.zeros((n, 3))
        ev = sim.events
        items = sim.items
        counts = items.count[:, you][:, list(SOUND_ITEMS)].astype(np.int64)
        changed = (counts != self.item_seen).any(axis=1)
        self.item_seen = counts
        moving = np.hypot(sim.body.last_move[:, you, 0], sim.body.last_move[:, you, 2]) > FOOTSTEP_SPEED
        # footsteps of a sprint only (item B's list), at most every `footstep_ticks`: walking and sneaking are quiet
        walking = moving & sim.on_ground[:, you] & ~sim.body.sneak[:, you] & sim.sprinting[:, you]
        steady = walking | (items.use_ticks[:, you] > 0) | items.dig_input[:, you]
        due = steady & (sim.ticks - self.last_step >= prof.footstep_ticks)
        self.last_step = np.where(due, sim.ticks, self.last_step)
        loud = (ev["swings"][:, you] > 0) | (ev["hits"][:, you] > 0) | (ev["arrow_hits"][:, you] > 0)
        loud = loud | (ev["arrows_fired"][:, you] > 0) | changed | due
        if self.live:
            gone = np.maximum(sim.ticks - self.prev_tick, 1)
            loud = loud | (sim.attack_ticks[:, you] <= gone) | (sim.hp[:, me] < self.prev_hp)
        self.prev_tick = np.array(sim.ticks, dtype=np.int64)
        self.prev_hp = np.array(sim.hp[:, me], dtype=np.float64)
        listener = sim.eyes()[:, me]
        source = sim.pos[:, you] + np.array([0.0, CHEST_HEIGHT, 0.0])
        near = np.linalg.norm(source - listener, axis=1) <= prof.sound
        heard = loud & near
        self._heard_from = (listener, sim.yaw[:, me].copy(), sound_cell(listener, sim.yaw[:, me], source, prof.sector))
        return heard, sound_place(listener, sim.yaw[:, me], source, prof.sector)

    def _note(self, slot: int, idx=None) -> None:
        """Record what was seen and heard into a ring slot (every arena, or `idx` for a round start)."""
        seen, arrows = self._sight_now()
        if idx is None:
            heard, xz = self._sounds_now()
            self.vis[slot] = seen
            self.arrow_vis[slot] = arrows
            self.heard[slot] = heard
            self.heard_xz[slot] = xz
            if heard.any():
                at, yaw, cell = self._heard_from
                self.heard_at[slot] = at
                self.heard_yaw[slot] = yaw
                self.heard_cell[slot] = cell
            self.stats["sounds"] += int(heard.sum())
        else:
            self.vis[:, idx] = seen[idx]
            self.arrow_vis[:, idx] = arrows[idx]
            self.heard[:, idx] = False

    # ------------------------------------------------------------------ the ring and the memory
    def at(self, target, paths=None) -> dict[str, np.ndarray]:
        """`OpponentView.at` with a fractional target tick (the ping is 0.7 of a tick)."""
        older, newer, weight, span = self._locate(np.asarray(target, dtype=np.float64))
        cols = np.arange(self.sim.n)
        out = {}
        for path, kind, _seat in self.specs:
            if paths is None or path in paths:
                out[path] = self._value(path, kind, older, newer, weight, span, cols)
        return out

    def start(self, idx) -> None:
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        if len(idx) == 0:
            return
        super().start(idx)
        sim, prof = self.sim, self.profile
        # The parent drew whole ticks of reaction plus whole ping ticks, the profile wants the exact ping.
        react = self.delay[idx] - self.cfg.ping[0]
        self.delay[idx] = np.maximum(react + prof.ping_ticks, 0.0)
        self._note(self.head, idx)
        # The opening is known (both players spawn where the round puts them), as if seen at the spawn.
        for path, _kind, seat in self.specs:
            if seat is not None:
                self.mem[path][idx] = self._slice(path, seat)[idx]
        self.mem_tick[idx] = sim.ticks[idx]
        self.belief[idx] = sim.pos[idx, self.you]
        self.shown_pos[:, idx] = sim.pos[idx, self.you]
        self.shown_yaw[:, idx] = sim.yaw[idx, self.you]
        self.heard_upto[idx] = sim.ticks[idx]
        self.last_step[idx] = -(10**9)
        self.item_seen[idx] = sim.items.count[idx, self.you][:, list(SOUND_ITEMS)]
        self.prev_tick[idx] = sim.ticks[idx]
        self.prev_hp[idx] = sim.hp[idx, self.me]
        self._refresh_now(idx)

    def record(self) -> None:
        super().record()
        self._note(self.head)
        self._advance()

    def _advance(self) -> None:
        """Move the memory one decision along the delayed timeline."""
        sim = self.sim
        n = sim.n
        cols = np.arange(n)
        target = sim.ticks - self.delay
        older, newer, weight, span = self._locate(target)
        seen = self.vis[older, cols, :BODY_LINES].any(axis=1)
        # Between two snapshots the view moves toward the newer one only when that one was seen too, so nothing of
        # a body that has just left the screen leaks into the last sighting.
        weight = np.where(seen & self.vis[newer, cols, :BODY_LINES].any(axis=1), weight, 0.0)
        delayed = {path: self._value(path, kind, older, newer, weight, span, cols) for path, kind, _seat in self.specs}
        # Sounds heard between the last decision's point on the timeline and this one, the latest wins.
        stamps = self.stamp[:, cols]
        older_stamp = self.stamp[older, cols]
        window = (stamps > self.heard_upto[None, :]) & (stamps <= older_stamp[None, :]) & self.heard
        if window.any():
            latest = np.where(window, stamps, -(10**18)).argmax(axis=0)
            got = window.any(axis=0) & ~seen
            # A sound moves the belief only when the belief disagrees with it (another rounded bearing or another
            # distance band from where it was heard). One that agrees adds nothing, so an exact last sighting (a
            # tower archer last seen on top of its tower and heard shooting from there) is kept.
            chest = self.belief + np.array([0.0, CHEST_HEIGHT, 0.0])
            agrees = sound_cell(self.heard_at[latest, cols], self.heard_yaw[latest, cols], chest,
                                self.profile.sector) == self.heard_cell[latest, cols]
            self.stats["sounds_agreeing"] = self.stats.get("sounds_agreeing", 0) + int((got & agrees).sum())
            got = got & ~agrees
            if got.any():
                self.belief[got] = self.heard_xz[latest, cols][got]
                self.stats["sound_moves"] += int(got.sum())
        self.heard_upto = np.maximum(self.heard_upto, older_stamp.astype(np.float64))
        if seen.any():
            for path, _kind, seat in self.specs:
                if seat is not None:
                    self.mem[path][seen] = delayed[path][seen]
            self.mem_tick[seen] = target[seen]
            self.belief[seen] = delayed["pos"][seen]
        self.seen_now_flag = seen
        self.lines_now = np.where(seen[:, None], self.vis[older, cols], False)
        self.arrows_now = self.arrow_vis[older, cols]
        self._delayed = delayed
        self._cache = None
        self.stats["decisions"] += n
        self.stats["unseen"] += int((~seen).sum())
        shown = self.seen_now()
        self.shown_pos[self.head] = shown["pos"]
        self.shown_yaw[self.head] = shown["yaw"]

    def _refresh_now(self, idx) -> None:
        """A round start: the delayed view of those arenas is their opening state, seen."""
        sim = self.sim
        cols = np.arange(sim.n)
        target = sim.ticks - self.delay
        delayed = self.at(target)
        if self._delayed is None:
            self._delayed = delayed
        else:
            for path in self._delayed:
                self._delayed[path][idx] = delayed[path][idx]
        older = self._locate(target)[0]
        # Shown as the opening state (known, as if seen at the spawn), visible only if it really is on screen.
        self.seen_now_flag[idx] = True
        self.lines_now[idx] = self.vis[older, cols][idx]
        self.arrows_now[idx] = True
        self._cache = None

    def seen_now(self) -> dict[str, np.ndarray]:
        """What the seat believes now: the delayed state where it is seen, the memory where it is not."""
        if self._cache is not None:
            return self._cache
        sim = self.sim
        if self._delayed is None:
            self._delayed = self.at(sim.ticks - self.delay)
        delayed = self._delayed
        seen = self.seen_now_flag
        hidden = ~seen
        elapsed = np.maximum(sim.ticks - self.delay - self.mem_tick, 0.0)
        out = {}
        listener = sim.eyes()[:, self.me]
        near = np.linalg.norm(delayed["pos"] + np.array([0.0, CHEST_HEIGHT, 0.0]) - listener, axis=1) \
            <= self.profile.sound
        for path, kind, seat in self.specs:
            value = delayed[path]
            if seat is None or path in OWN_MEMORY or not hidden.any():
                out[path] = value
                continue
            rule = UNSEEN.get(path, "hold")
            mem = self.mem[path]
            shape = (len(hidden),) + (1,) * (value.ndim - 1)
            if rule == "belief":
                unseen_value = self.belief.astype(value.dtype)
            elif rule == "up":
                unseen_value = (mem + elapsed).astype(value.dtype)
            elif rule == "down":
                step = np.floor(elapsed).astype(np.int64) if np.issubdtype(value.dtype, np.integer) else elapsed
                unseen_value = np.maximum(mem - step, 0).astype(value.dtype)
            elif rule == "heard":
                unseen_value = np.where(near, value, 0).astype(value.dtype)
            else:
                unseen_value = mem
            out[path] = np.where(hidden.reshape(shape), unseen_value, value)
        if "arrow_on" in out:
            theirs = out["arrow_owner"] != self.me
            out["arrow_on"] = out["arrow_on"] & (~theirs | self.arrows_now)
        self._cache = out
        return out

    def active(self) -> bool:
        return True

    # ------------------------------------------------------------------ the swap
    @contextmanager
    def seen(self):
        """Inside this block every array of the other player (and the seat's memory of them) holds the believed
        value, in every arena, and `perception.enemy` answers for this seat from the same belief. Everything is
        put back exactly afterwards."""
        sim = self.sim
        values = self.seen_now()
        perception = sim.perception
        saved = []
        had_enemy = "enemy" in perception.__dict__
        old_enemy = perception.__dict__.get("enemy")
        try:
            for path, _kind, seat in self.specs:
                array = self._array(path)
                if seat is None:
                    saved.append((array, (slice(None),), array.copy()))
                    array[...] = values[path]
                else:
                    saved.append((array, (slice(None), seat), array[:, seat].copy()))
                    array[:, seat] = values[path]
            perception.enemy = self._enemy_for(old_enemy if had_enemy else type(perception).enemy.__get__(perception))
            self.swaps += 1
            yield
        finally:
            if had_enemy:
                perception.enemy = old_enemy
            else:
                perception.__dict__.pop("enemy", None)
            for array, index, old in reversed(saved):
                array[index] = old

    def _enemy_for(self, original):
        me = self.me

        def enemy(seat: int, at) -> EnemySight:
            if seat != me:
                return original(seat, at)
            sim = self.sim
            rows = np.arange(sim.n)[at]
            memory = sim.perception
            lines = self.lines_now[rows]
            return EnemySight(memory.seen_pos[rows, seat].copy(), memory.seen_move[rows, seat].copy(),
                              lines[:, :BODY_LINES].any(axis=1), lines[:, 0], lines[:, BODY_LINES])

        return enemy

    # ------------------------------------------------------------------ the history inputs
    def history_features(self, rows=None) -> np.ndarray:
        """As `OpponentView.history_features`, from the believed positions of the last decisions."""
        from .view_delay import HISTORY_FEATURES, HISTORY_SCALE

        cfg = self.cfg
        sim = self.sim
        out = np.zeros((sim.n, cfg.history * HISTORY_FEATURES), dtype=np.float32)
        count = sim.n if rows is None else len(np.asarray(rows))
        if cfg.history <= 0:
            return out[:count]
        here = self.shown_pos[self.head]
        here_yaw = self.shown_yaw[self.head]
        rad = np.radians(sim.yaw[:, self.me])
        sin_y, cos_y = np.sin(rad), np.cos(rad)
        per = max(int(round(cfg.step / 2)), 1)  # ring slots per history step (one slot a 2 tick decision)
        for j in range(1, cfg.history + 1):
            slot = (self.head - j * per) % self.depth
            d = self.shown_pos[slot] - here
            forward = d[:, 0] * -sin_y + d[:, 2] * cos_y
            right = d[:, 0] * -cos_y + d[:, 2] * -sin_y
            at = (j - 1) * HISTORY_FEATURES
            out[:, at] = forward / HISTORY_SCALE
            out[:, at + 1] = right / HISTORY_SCALE
            out[:, at + 2] = d[:, 1] / HISTORY_SCALE
            out[:, at + 3] = _wrap(self.shown_yaw[slot] - here_yaw) / 180.0
        out = np.clip(out, -5.0, 5.0)
        return out if rows is None else out[np.asarray(rows)]


# ---------------------------------------------------------------------------------------------- the body


def decision_ticks(sim) -> int:
    """How many ticks the next decision covers, as `Sim._decision_ticks` will say, without advancing its phase."""
    rate = sim.cfg.decisions_per_second
    if rate == 10:
        return C.TICKS_PER_DECISION
    if rate == 20:
        return 1
    phase = sim._decision_phase
    return (phase + 1) * 4 // 3 - phase * 4 // 3


class HumanLimits:
    """The turn cap with carry, the click limit and lock aim as a capped turn, for the profiled seats."""

    def __init__(self, sim, profile: HumanProfile):
        n = sim.n
        self.profile = profile
        self.on = profile.seats()
        self.pending = np.zeros((n, 2, 2))
        self.look = np.stack([sim.yaw, sim.pitch], axis=-1).copy()
        keep = max(int(profile.cps), 1)
        self.swings = np.full((n, 2, keep), -(10**9), dtype=np.int64)
        self.stats = {"decisions": 0, "yaw_capped": 0, "pitch_capped": 0, "carried": 0, "doubles": 0,
                      "clicks_dropped": 0, "locks": 0, "direct_turns": 0, "swings": 0}

    def start(self, sim, idx) -> None:
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        self.pending[idx] = 0.0
        self.swings[idx] = -(10**9)
        self.look[idx, :, 0] = sim.yaw[idx]
        self.look[idx, :, 1] = sim.pitch[idx]

    # ------------------------------------------------------------------ clicks
    def click_ok(self, sim, seat: int) -> np.ndarray:
        """Whether a swing now keeps the gap and the per second count."""
        prof = self.profile
        now = np.asarray(sim.ticks, dtype=np.int64)
        ok = np.ones(sim.n, dtype=bool)
        if prof.gap > 0:
            ok &= now - self.swings[:, seat].max(axis=1) >= prof.gap
        if prof.cps > 0:
            ok &= now - self.swings[:, seat].min(axis=1) >= SECOND_TICKS
        return ok

    def mask(self, sim, mask: np.ndarray, seat: int = 0) -> np.ndarray:
        """The attack head of a seat's mask with the click limit applied (a double click needs 1 tick between)."""
        if not self.on[seat]:
            return mask
        off = int(A.HEAD_OFFSETS[A.ATTACK])
        mask = mask.copy()
        if self.profile.gap >= 2:
            mask[:, off + A.ATTACK_DOUBLE] = False
        ok = self.click_ok(sim, seat)
        mask[~ok, off + A.ATTACK_CLICK] = False
        mask[~ok, off + A.ATTACK_DOUBLE] = False
        empty = ~mask[:, off : off + int(A.NVEC[A.ATTACK])].any(axis=1)
        mask[empty, off] = True
        return mask

    # ------------------------------------------------------------------ the decision
    def before(self, env, joined: np.ndarray, direct_looks: bool = True) -> np.ndarray:
        """Return the actions the bodies really carry out, and set `sim.turn_tick` for this decision."""
        sim = env.sim
        prof = self.profile
        joined = np.array(joined, dtype=np.int64, copy=True)
        count = decision_ticks(sim)
        turn = np.zeros((sim.n, 2, 2))
        # Looks written straight onto the simulator since the last step (scripted opponents that aim by setting
        # their look) are taken back here and become a turn request like the heads. Live there are none: the look
        # is the client's own and only this profile turns it.
        direct = np.zeros((sim.n, 2, 2))
        for seat in (0, 1):
            if self.on[seat] and direct_looks:
                direct[:, seat, 0] = _wrap(sim.yaw[:, seat] - self.look[:, seat, 0])
                direct[:, seat, 1] = sim.pitch[:, seat] - self.look[:, seat, 1]
                sim.yaw[:, seat] = self.look[:, seat, 0]
                sim.pitch[:, seat] = self.look[:, seat, 1]
                self.stats["direct_turns"] += int((direct[:, seat] != 0.0).any(axis=1).sum())
        for seat in (0, 1):
            a = joined[:, seat]
            yaw_step = A.SIM_YAW_STEP[a[:, A.YAW]]
            pitch_step = A.SIM_PITCH_STEP[a[:, A.PITCH]]
            if not self.on[seat]:
                # exactly what the kernel works out from the heads
                turn[:, seat, 0] = yaw_step / count
                turn[:, seat, 1] = pitch_step / count
                continue
            yaw_req = direct[:, seat, 0] + yaw_step
            pitch_req = direct[:, seat, 1] + pitch_step
            lock = (a[:, A.LOCK_AIM] == 1) & (sim.weapon[:, seat] >= C.BOW)
            if lock.any():
                rows = np.flatnonzero(lock)
                yaw_to, pitch_to, reach = self._lock_target(env, seat, rows)
                yaw_req[rows] = _wrap(yaw_to - sim.yaw[rows, seat])
                pitch_req[rows] = np.where(reach, pitch_to - sim.pitch[rows, seat], pitch_req[rows])
                self.stats["locks"] += len(rows)
            a[:, A.LOCK_AIM] = 0
            pend = self.pending[:, seat]
            new_yaw = yaw_req != 0.0
            new_pitch = pitch_req != 0.0
            self.stats["carried"] += int(((~new_yaw & (pend[:, 0] != 0.0)) | (~new_pitch & (pend[:, 1] != 0.0))).sum())
            pend[:, 0] = np.where(new_yaw, yaw_req, pend[:, 0])
            pend[:, 1] = np.where(new_pitch, pitch_req, pend[:, 1])
            pend[:, 1] = np.clip(sim.pitch[:, seat] + pend[:, 1], -90.0, 90.0) - sim.pitch[:, seat]
            yaw_cap = prof.yaw * count if prof.yaw > 0 else np.inf
            pitch_cap = prof.pitch * count if prof.pitch > 0 else np.inf
            done_yaw = np.clip(pend[:, 0], -yaw_cap, yaw_cap)
            done_pitch = np.clip(pend[:, 1], -pitch_cap, pitch_cap)
            self.stats["yaw_capped"] += int((done_yaw != pend[:, 0]).sum())
            self.stats["pitch_capped"] += int((done_pitch != pend[:, 1]).sum())
            pend[:, 0] -= done_yaw
            pend[:, 1] -= done_pitch
            # a remainder below a thousandth of a degree is rounding, not a turn
            pend[np.abs(pend) < 1e-9] = 0.0
            turn[:, seat, 0] = done_yaw / count
            turn[:, seat, 1] = done_pitch / count
            # clicks
            attack = a[:, A.ATTACK]
            if prof.gap >= 2:
                double = attack == A.ATTACK_DOUBLE
                self.stats["doubles"] += int(double.sum())
                attack[double] = A.ATTACK_CLICK
            drop = (attack > 0) & ~self.click_ok(sim, seat)
            self.stats["clicks_dropped"] += int(drop.sum())
            attack[drop] = 0
        self.stats["decisions"] += sim.n
        sim.turn_tick = turn
        return joined

    def after(self, env, events) -> None:
        """Keep the looks the step ended on and the ticks of the swings it made."""
        sim = env.sim
        count = decision_ticks(sim)
        sim.turn_tick = None
        self.look[..., 0] = sim.yaw
        self.look[..., 1] = sim.pitch
        start = np.asarray(sim.ticks, dtype=np.int64) - count
        keep = self.swings.shape[2]
        for seat in (0, 1):
            if not self.on[seat]:
                continue
            swung = np.flatnonzero(events["swings"][:, seat] > 0)
            if len(swung):
                ring = self.swings[swung, seat]
                # drop the oldest, add this one (the ring stays sorted oldest first)
                ring[:, : keep - 1] = ring[:, 1:]
                ring[:, keep - 1] = start[swung]
                self.swings[swung, seat] = ring
                self.stats["swings"] += len(swung)

    def _lock_target(self, env, seat: int, rows: np.ndarray):
        """Where a lock aim would point, worked out inside the seat's own view (the believed other player)."""
        sim = env.sim
        view = env.__dict__.get("opp_view") if seat == 0 else env.__dict__.get("opp_seat_view")
        with (view.seen() if view is not None else _nothing()):
            sight = sim.perception.enemy(seat, rows)
            motion = np.where(sight.visible[:, None], AR.target_motion(sim, 1 - seat, rows), sight.move)
            speed = AR.aim_speed(sim, seat, rows)
            yaw, pitch, flight = AR.intercept(sim, seat, speed, rows=rows, seen=(sight.pos, motion, sight.visible))
        reach = (C.ARROW_DRAG**flight > AR.AIM_MIN_REACH) & (-np.radians(pitch) < AR.AIM_MAX_LOFT)
        return yaw, pitch, reach


@contextmanager
def _nothing():
    yield


class LiveHuman:
    """The profile for a live client (uhc_policy.py), built on `fighter.live_obs.LiveObs` when UHC_HUMAN=1.

    LiveObs already builds the HumanView (its UhcVecEnv reads the same variables), so the inputs, the masks, the
    scripts and the melee slot read the believed other player. This adds the body: the click limit on the attack
    head, and after the network chose, the turn this decision really makes (capped, with carry, lock aim turned
    into a capped turn toward the believed other player), given as degrees per tick in the simulator's frame for
    the client to apply on each of the decision's 2 ticks. Swings are taken from the client's own attack ticks.
    """

    def __init__(self, bridge):
        self.bridge = bridge
        env = bridge.env
        self.env = env
        self.limits = env.__dict__.get("human_limits")
        view = env.__dict__.get("opp_view")
        if isinstance(view, HumanView):
            view.live = True
        self.last_total = None
        self.counted = False

    @classmethod
    def attach(cls, bridge) -> "LiveHuman | None":
        limits = bridge.env.__dict__.get("human_limits")
        if limits is None or not limits.on[0]:
            return None
        return cls(bridge)

    def new_round(self) -> None:
        self.limits.start(self.env.sim, np.array([0]))
        self.last_total = None

    def _swung(self, tick: int) -> None:
        ring = self.limits.swings[0, 0]
        ring[:-1] = ring[1:].copy()
        ring[-1] = tick
        self.limits.stats["swings"] += 1

    def note_report(self, state: dict) -> None:
        """Record the client's own swings of the last decision. Call after `LiveObs.observe`, before `masks`.

        With `self_swings` in the report (the client's running count of its swings, hits and misses alike) a rise is
        a swing on the last decision's first tick, as the simulator stamps it. Without it every click this wrapper
        handed the client counts as a swing (`decide`), which can only make the limit stricter."""
        total = state.get("self_swings")
        if total is None:
            return
        self.counted = True
        total = int(total)
        if self.last_total is not None and total > self.last_total:
            tick = int(self.env.sim.ticks[0]) - C.TICKS_PER_DECISION
            for _ in range(min(total - self.last_total, 2)):
                self._swung(tick)
        self.last_total = total

    def masks(self, masks: np.ndarray) -> np.ndarray:
        return self.limits.mask(self.env.sim, masks, 0)

    def decide(self, action) -> tuple[list[int], list[float]]:
        """The action the client should carry out and the turn of each of its 2 ticks (yaw, pitch degrees in the
        simulator's frame, as `sim.turn_tick`: added to the simulator's yaw and pitch on each tick)."""
        sim = self.env.sim
        base = np.asarray(action, dtype=np.int64).reshape(1, -1)
        heads = len(A.NVEC)
        joined = np.zeros((1, 2, heads), dtype=np.int64)
        joined[0, 0] = base[0, :heads]
        joined[0, 1] = A.idle_action()
        # As the training step does (uhc.UhcHands.apply runs first): an item in the hand takes the swing away and a
        # bow draw or crossbow load starts over, which a lock aim's arrow speed reads.
        holding = base.shape[1] > heads and int(base[0, heads]) != I.NO_ITEM
        saved = (sim.draw_ticks[0, 0], sim.load_ticks[0, 0])
        if holding:
            joined[0, 0, A.ATTACK] = 0
            sim.draw_ticks[0, 0] = 0
            sim.load_ticks[0, 0] = 0
        try:
            out = self.limits.before(self.env, joined, direct_looks=False)
        finally:
            sim.draw_ticks[0, 0], sim.load_ticks[0, 0] = saved
        turn = sim.turn_tick[0, 0].copy()
        sim.turn_tick = None
        done = base[0].copy()
        done[:heads] = out[0, 0]
        if not self.counted and done[A.ATTACK] > 0:
            self._swung(int(sim.ticks[0]))
        return [int(v) for v in done], [float(turn[0]), float(turn[1])]


def build(env, profile: HumanProfile, seed: int, history: int) -> None:
    """Attach the profile to a UhcVecEnv: a HumanView per profiled seat and the HumanLimits."""
    sim = env.sim
    if profile.learner:
        env.opp_view = HumanView(sim, replace(profile, history=history), seed=seed, me=0, history=history)
        sim.opp_view = env.opp_view
    if profile.opponent:
        env.opp_seat_view = HumanView(sim, profile, seed=seed + 101, me=1, history=0)
    env.human_limits = HumanLimits(sim, profile)


def report(env) -> dict:
    """The counters of the profile's parts, for a probe's log."""
    out = {}
    limits = env.__dict__.get("human_limits")
    if limits is not None:
        out["limits"] = dict(limits.stats)
    for name in ("opp_view", "opp_seat_view"):
        view = env.__dict__.get(name)
        if isinstance(view, HumanView):
            out[name] = dict(view.stats)
    return out
