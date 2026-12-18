"""The opponent seen late, the bot's own body seen live (a human speed design).

A person reacts to what the other player did 150 to 250 ms ago (3 to 5 ticks at 20 ticks a second), plus the
network ping where there is one, but knows their own cooldown, position, speed and hotbar at once and acts on time.
This module gives the learner seat exactly that view. Every tick ends with a snapshot of what the learner can see of
the other player (their body, their hand and shield, the learner's memory of where it last saw them, and the arrows
in the air), and while the learner builds its observation, its masks and its scripts, those values are swapped in
from k ticks ago, k drawn once per round. The learner's own arrays are never touched, so everything about its own
body stays live. The opponent seat, the rewards and the physics always read the true state.

Snapshots are taken once per decision (the C kernel runs a whole decision at a time). A delay that falls between two
decisions reads the two snapshots around it: positions, motion and look are interpolated, counters that ran
steadily are interpolated and rounded toward the older value, and everything else (held item, flags, health, a
counter that reset) takes the older snapshot, so the view is never fresher than k ticks.

Opt in. `ViewDelay.from_env()` reads UHC_VIEW_DELAY (reaction "min,max" ticks), UHC_VIEW_PING ("min,max" ticks added),
UHC_VIEW_ZERO (share of rounds with no delay at all), UHC_VIEW_HISTORY (past opponent snapshots as extra inputs),
UHC_VIEW_STEP (ticks between history snapshots, 2) and UHC_VIEW_ARROWS (1 delays arrows in flight too, the default).
With none of the first 4 set there is no view object and every environment runs exactly as before.
"""

from __future__ import annotations

import functools
import os
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

# (path from the simulator, kind). Kinds: "lerp" interpolates, "angle" interpolates a yaw in degrees, "count" is a
# counter that interpolates while it runs one step a tick and holds the older value across a reset, "hold" always
# takes the older snapshot.
OPPONENT_FIELDS = (
    ("pos", "lerp"),
    ("vel", "lerp"),
    ("yaw", "angle"),
    ("pitch", "lerp"),
    ("on_ground", "hold"),
    ("sprinting", "hold"),
    ("hp", "hold"),
    ("weapon", "hold"),
    ("attack_ticks", "count"),
    ("hurt_timer", "count"),
    ("shield_ticks", "count"),
    ("shield_disabled", "count"),
    ("shield_ready", "hold"),
    ("draw_ticks", "count"),
    ("load_ticks", "count"),
    ("loaded", "hold"),
    ("body.last_move", "lerp"),
    ("combat.fire", "count"),
    ("combat.in_water", "hold"),
    ("combat.in_lava", "hold"),
    ("combat.in_web", "hold"),
    ("items.use_ticks", "count"),
    ("items.pearl_on", "hold"),
    ("uhc_hands.held", "hold"),
)
# The learner's own memory of the other player (perception, the learner's row): where it last saw them, how they
# moved, when they last swung, when its own hit last showed on them, its combo and the health it believes they have.
MEMORY_FIELDS = (
    ("perception.seen_pos", "lerp"),
    ("perception.seen_move", "lerp"),
    ("perception.since_enemy_swing", "count"),
    ("perception.since_hit", "count"),
    ("perception.combo", "hold"),
    ("perception.enemy_health", "hold"),
)
# Arrows in flight, every slot. Position and speed interpolate only while the same arrow is in the slot.
ARROW_FIELDS = (
    ("arrow_on", "hold"),
    ("arrow_owner", "hold"),
    ("arrow_age", "hold"),
    ("arrow_pos", "arrow"),
    ("arrow_vel", "arrow"),
)
HISTORY_FEATURES = 4  # forward, right and up offset from the latest seen position, and the change of their yaw
HISTORY_SCALE = 2.0


def _pair(text: str | None, default: tuple[int, int]) -> tuple[int, int]:
    if text is None or text.strip() == "":
        return default
    parts = [int(p) for p in text.replace(" ", "").split(",") if p != ""]
    if len(parts) == 1:
        parts = parts * 2
    low, high = parts[0], parts[1]
    if low < 0 or high < low:
        raise ValueError(f"expected min,max ticks with 0 <= min <= max, got {text!r}")
    return low, high


@dataclass(frozen=True)
class ViewDelay:
    """How late the learner sees the other player, drawn once per round in ticks.

    react: reaction ticks (min, max), uniform, both ends included. 3 to 5 is 150 to 250 ms.
    ping: extra ticks (min, max) added for the network, uniform.
    zero_share: share of rounds seen with no delay at all.
    history: how many past snapshots of the other player go into the observation as extra inputs (0 for none).
    step: ticks between those snapshots.
    arrows: whether arrows in flight are seen late too.
    """

    react: tuple[int, int] = (3, 5)
    ping: tuple[int, int] = (0, 0)
    zero_share: float = 0.0
    history: int = 0
    step: int = 2
    arrows: bool = True

    def max_ticks(self) -> int:
        return int(self.react[1] + self.ping[1])

    @classmethod
    def from_env(cls) -> "ViewDelay | None":
        """The setting the UHC_VIEW_* variables ask for, or None when none of them is set (the old behaviour)."""
        names = ("UHC_VIEW_DELAY", "UHC_VIEW_PING", "UHC_VIEW_ZERO", "UHC_VIEW_HISTORY")
        if not any(os.environ.get(name, "").strip() for name in names):
            return None
        return cls(
            react=_pair(os.environ.get("UHC_VIEW_DELAY"), (0, 0)),
            ping=_pair(os.environ.get("UHC_VIEW_PING"), (0, 0)),
            zero_share=float(os.environ.get("UHC_VIEW_ZERO", "0") or 0),
            history=int(os.environ.get("UHC_VIEW_HISTORY", "0") or 0),
            step=max(int(os.environ.get("UHC_VIEW_STEP", "2") or 2), 1),
            arrows=os.environ.get("UHC_VIEW_ARROWS", "1") != "0",
        )


def opponent_from_env() -> "ViewDelay | None":
    """The diagnostic setting UHC_VIEW_OPP=min,max: the scripted opponent seat sees the learner that late too."""
    text = os.environ.get("UHC_VIEW_OPP", "").strip()
    if not text:
        return None
    return ViewDelay(react=_pair(text, (0, 0)), history=0)


ViewDelay.opponent_from_env = staticmethod(opponent_from_env)


def _wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


class OpponentView:
    """The snapshot ring of one simulator and the swap that shows the learner the other player late."""

    def __init__(self, sim, cfg: ViewDelay, seed: int = 0, me: int = 0):
        self.sim = sim
        self.cfg = cfg
        self.me = me
        self.you = 1 - me
        self.rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x5EE1A7])
        # One slot a decision, sized for 1 tick a decision so any decision rate has the history it needs.
        self.depth = cfg.max_ticks() + max(cfg.history, 0) * cfg.step + 3
        self.delay = np.zeros(sim.n, dtype=np.int64)
        specs = [(path, kind, self.you) for path, kind in OPPONENT_FIELDS]
        specs += [(path, kind, self.me) for path, kind in MEMORY_FIELDS]
        if cfg.arrows:
            specs += [(path, kind, None) for path, kind in ARROW_FIELDS]
        self.specs = tuple(specs)
        self.ring: dict[str, np.ndarray] = {}
        for path, _kind, seat in self.specs:
            now = self._slice(path, seat)
            self.ring[path] = np.zeros((self.depth,) + now.shape, dtype=now.dtype)
        self.stamp = np.zeros((self.depth, sim.n), dtype=np.int64)
        self.head = 0
        self._cache = None
        self.swaps = 0

    # ------------------------------------------------------------------ reading the live state
    def _array(self, path: str) -> np.ndarray:
        return functools.reduce(getattr, path.split("."), self.sim)

    def _slice(self, path: str, seat: int | None) -> np.ndarray:
        array = self._array(path)
        return array if seat is None else array[:, seat]

    # ------------------------------------------------------------------ the ring
    def start(self, idx) -> None:
        """A round opened in these arenas: every slot holds the opening state, and a new delay is drawn."""
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        if len(idx) == 0:
            return
        for path, _kind, seat in self.specs:
            self.ring[path][:, idx] = self._slice(path, seat)[idx]
        self.stamp[:, idx] = self.sim.ticks[idx]
        cfg = self.cfg
        count = len(idx)
        react = self.rng.integers(cfg.react[0], cfg.react[1] + 1, size=count)
        ping = self.rng.integers(cfg.ping[0], cfg.ping[1] + 1, size=count)
        zero = self.rng.random(count) < cfg.zero_share
        self.delay[idx] = np.where(zero, 0, react + ping)
        self._cache = None

    def record(self) -> None:
        """Keep the state every arena ends this decision in."""
        self.head = (self.head + 1) % self.depth
        for path, _kind, seat in self.specs:
            self.ring[path][self.head] = self._slice(path, seat)
        self.stamp[self.head] = self.sim.ticks
        self._cache = None

    def _locate(self, target: np.ndarray):
        """The older and newer slot around each arena's target tick, and how far between them it falls."""
        cols = np.arange(self.sim.n)
        slots = (self.head - np.arange(self.depth)) % self.depth
        stamps = self.stamp[slots]
        ok = stamps <= target[None, :]
        found = ok.any(axis=0)
        age = np.where(found, ok.argmax(axis=0), self.depth - 1)
        newer = np.maximum(age - 1, 0)
        older_stamp = stamps[age, cols]
        newer_stamp = stamps[newer, cols]
        span = newer_stamp - older_stamp
        between = found & (age > 0) & (span > 0)
        weight = np.where(between, (target - older_stamp) / np.where(span > 0, span, 1), 0.0)
        return slots[age], slots[newer], np.clip(weight, 0.0, 1.0), span

    def _value(self, path: str, kind: str, older, newer, weight, span, cols) -> np.ndarray:
        ring = self.ring[path]
        a = ring[older, cols]
        if kind == "hold":
            return a
        b = ring[newer, cols]
        shape = (len(cols),) + (1,) * (a.ndim - 1)
        w = weight.reshape(shape)
        moving = w > 0.0
        if kind == "lerp":
            return np.where(moving, a + (b - a) * w, a)
        if kind == "angle":
            return np.where(moving, _wrap(a + _wrap(b - a) * w), a)
        if kind == "count":
            delta = b.astype(np.float64) - a.astype(np.float64)
            steady = moving & (np.abs(delta) <= span.reshape(shape))
            if np.issubdtype(a.dtype, np.integer):
                return np.where(steady, a + np.trunc(delta * w).astype(a.dtype), a)
            return np.where(steady, a + delta * w, a)
        if kind == "arrow":
            on, owner, age = self.ring["arrow_on"], self.ring["arrow_owner"], self.ring["arrow_age"]
            same = (
                on[older, cols] & on[newer, cols] & (owner[older, cols] == owner[newer, cols])
                & ((age[newer, cols] - age[older, cols]) == span[:, None])
            )
            return np.where(moving & same[..., None], a + (b - a) * w, a)
        raise ValueError(kind)

    def at(self, target: np.ndarray, paths=None) -> dict[str, np.ndarray]:
        """Every field (or the named ones) as it was at each arena's target tick."""
        older, newer, weight, span = self._locate(np.asarray(target, dtype=np.int64))
        cols = np.arange(self.sim.n)
        out = {}
        for path, kind, _seat in self.specs:
            if paths is None or path in paths:
                out[path] = self._value(path, kind, older, newer, weight, span, cols)
        return out

    def seen_now(self) -> dict[str, np.ndarray]:
        """The delayed view of the current decision, worked out once per decision."""
        if self._cache is None:
            self._cache = self.at(self.sim.ticks - self.delay)
        return self._cache

    def active(self) -> bool:
        """Whether any arena sees the other player late (the swap does nothing otherwise)."""
        return bool((self.delay > 0).any())

    # ------------------------------------------------------------------ the swap
    @contextmanager
    def seen(self):
        """Inside this block the other player's arrays (and the learner's memory of them) hold the delayed view in
        every arena with a delay. They are put back exactly afterwards, whatever happens inside."""
        late = self.delay > 0
        if not late.any():
            yield
            return
        values = self.seen_now()
        rows = np.flatnonzero(late)
        saved = []
        try:
            for path, _kind, seat in self.specs:
                array = self._array(path)
                if seat is None:
                    saved.append((array, (rows,), array[rows].copy()))
                    array[rows] = values[path][rows]
                else:
                    saved.append((array, (rows, seat), array[rows, seat].copy()))
                    array[rows, seat] = values[path][rows]
            self.swaps += 1
            yield
        finally:
            for array, index, old in reversed(saved):
                array[index] = old

    # ------------------------------------------------------------------ the history inputs
    def history_features(self, rows=None) -> np.ndarray:
        """The other player's last few seen positions, as the learner can know them, shape (arenas, 4 * history).

        Snapshot j (1 to history) is the seen position `j * step` ticks before the delayed one the observation
        already shows, given as its forward, right and up offset from that position in the learner's own facing,
        over 2, plus the change of their yaw over 180. All of it is at least the round's delay old.
        """
        cfg = self.cfg
        sim = self.sim
        count = sim.n if rows is None else len(np.asarray(rows))
        out = np.zeros((sim.n, cfg.history * HISTORY_FEATURES), dtype=np.float32)
        if cfg.history <= 0:
            return out[:count]
        base_t = sim.ticks - self.delay
        want = ("perception.seen_pos", "yaw")
        base = self.seen_now()
        here = base["perception.seen_pos"]
        here_yaw = base["yaw"]
        rad = np.radians(sim.yaw[:, self.me])
        sin_y, cos_y = np.sin(rad), np.cos(rad)
        for j in range(1, cfg.history + 1):
            past = self.at(base_t - j * cfg.step, paths=want)
            d = past["perception.seen_pos"] - here
            forward = d[:, 0] * -sin_y + d[:, 2] * cos_y
            right = d[:, 0] * -cos_y + d[:, 2] * -sin_y
            at = (j - 1) * HISTORY_FEATURES
            out[:, at] = forward / HISTORY_SCALE
            out[:, at + 1] = right / HISTORY_SCALE
            out[:, at + 2] = d[:, 1] / HISTORY_SCALE
            out[:, at + 3] = _wrap(past["yaw"] - here_yaw) / 180.0
        out = np.clip(out, -5.0, 5.0)
        return out if rows is None else out[np.asarray(rows)]


def history_dim(cfg: ViewDelay | None) -> int:
    return 0 if cfg is None else int(cfg.history) * HISTORY_FEATURES


def history_block(sim, seat, rows=None) -> np.ndarray:
    """The InputBlock builder of the history inputs. Needs the simulator's view, which UhcVecEnv attaches."""
    view = getattr(sim, "opp_view", None)
    if view is None:
        raise RuntimeError("history inputs need the simulator's opponent view (UhcVecEnv with a ViewDelay)")
    if seat != view.me:
        raise RuntimeError("history inputs exist for the learner seat only")
    return view.history_features(rows)
