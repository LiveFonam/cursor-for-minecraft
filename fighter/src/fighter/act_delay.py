"""The learner's actions landing late, the way the live bench's --reaction does it.

The live bench (bridge/uhc_bench.js --reaction MIN,MAX) lets the bot decide on what it sees now and queues each
decision's action to land a per round delay of MIN to MAX ms later plus 0 or 1 tick of jitter, in order. A queued
action keeps the look it was decided with: its turn is applied as "the look at decision time plus the step", so a late
action sets an absolute look and steps never pile up. Between landings the keys, the held item and the use key stay as
the last landed action left them (mineflayer's control states persist), with no new swing and no new turn.

The simulator's own view delay (view_delay.py, UHC_VIEW_DELAY) shows the learner the other player late but lets it act
at once on its own live body. The live bench does something else: everything, its own body included, is acted on late.
This module is that, for the learner seat only. Opt in with UHC_ACT_DELAY=min,max (ticks, 3,5 is the live 150 to 250
ms) and UHC_ACT_JITTER=1 (the extra 0 or 1 tick, default 1). Nothing changes without UHC_ACT_DELAY.

In ticks: an action decided on tick t is due on t + k + j (k drawn per round, j 0 or 1 per action, never earlier than
the action before it). The simulator decides every 2 ticks, so an action lands on the first decision that starts at or
after its due tick, or the one before when the due tick is the second tick of that decision with an even chance, so the
average delay matches the live one (k plus a half tick).
"""

from __future__ import annotations

import os
from collections import deque

import numpy as np

from . import actions as A


def _pair(text: str | None):
    if not text or not text.strip():
        return None
    parts = [int(p) for p in text.replace(" ", "").split(",") if p != ""]
    if len(parts) == 1:
        parts = parts * 2
    return parts[0], parts[1]


class ActionDelay:
    def __init__(self, n: int, react: tuple[int, int], jitter: int = 1, seed: int = 0) -> None:
        self.n = n
        self.react = react
        self.jitter = jitter
        self.rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0xAC7DE1])
        self.k = np.zeros(n, dtype=np.int64)
        self.queue = [deque() for _ in range(n)]
        self.last_due = np.zeros(n, dtype=np.int64)
        self.held = None
        self.applied = 0
        # (opt in UHC_ACT_DELAY_ONLY=name,name): only arenas against these opponents get the
        # delay, the rest act at once (k 0, no jitter), so one training run mixes delayed clone rounds and plain panel
        # rounds. Empty: every arena is delayed as before.
        only = os.environ.get("UHC_ACT_DELAY_ONLY", "").strip()
        self.only = {name.strip() for name in only.split(",") if name.strip()} or None
        self.instant = np.zeros(n, dtype=bool)

    @classmethod
    def from_env(cls, n: int, seed: int = 0) -> "ActionDelay | None":
        react = _pair(os.environ.get("UHC_ACT_DELAY"))
        if react is None:
            return None
        return cls(n, react, int(os.environ.get("UHC_ACT_JITTER", "1") or 1), seed)

    def start(self, idx: np.ndarray) -> None:
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        for a in idx:
            self.queue[int(a)].clear()
        self.k[idx] = self.rng.integers(self.react[0], self.react[1] + 1, size=len(idx))
        self.last_due[idx] = 0
        if self.held is not None:
            self.held[idx] = self._idle(len(idx))

    def filter_arenas(self, idx: np.ndarray, names: list[str]) -> None:
        """With UHC_ACT_DELAY_ONLY, arenas whose opponent is not listed act at once (called after start)."""
        if self.only is None:
            return
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        for a, name in zip(idx, names):
            plain = name not in self.only
            self.instant[int(a)] = plain
            if plain:
                self.k[int(a)] = 0

    def _idle(self, count: int) -> np.ndarray:
        out = np.zeros((count, self.held.shape[1]), dtype=np.int64)
        out[:, A.YAW] = A.NEUTRAL_YAW
        out[:, A.PITCH] = A.NEUTRAL_PITCH
        return out

    def apply(self, sim, joined: np.ndarray) -> np.ndarray:
        """Queue this decision's actions (seat 0) and return the ones that land now, with the look set absolutely."""
        joined = np.asarray(joined, dtype=np.int64)
        n = len(joined)
        if self.held is None:
            self.held = np.zeros_like(joined)
            self.held[:] = self._idle(n)
        now = np.asarray(sim.ticks, dtype=np.int64)
        yaw_target = sim.yaw[:, 0] + A.SIM_YAW_STEP[joined[:, A.YAW]]
        yaw_target = (yaw_target + 180.0) % 360.0 - 180.0
        pitch_target = np.clip(sim.pitch[:, 0] + A.SIM_PITCH_STEP[joined[:, A.PITCH]], -90.0, 90.0)
        jit = self.rng.integers(0, self.jitter + 1, size=n) if self.jitter > 0 else np.zeros(n, dtype=np.int64)
        early = self.rng.integers(0, 2, size=n)
        if self.only is not None:
            jit = np.where(self.instant, 0, jit)
        due = np.maximum(now + self.k + jit, self.last_due)
        self.last_due = due
        out = self.held.copy()
        out[:, A.YAW] = A.NEUTRAL_YAW
        out[:, A.PITCH] = A.NEUTRAL_PITCH
        out[:, A.ATTACK] = 0
        for a in range(n):
            q = self.queue[a]
            q.append((int(due[a]) - int(early[a]), joined[a].copy(), float(yaw_target[a]), float(pitch_target[a])))
            landed = None
            swing = 0
            while q and q[0][0] <= now[a]:
                entry = q.popleft()
                landed = entry
                swing = max(swing, int(entry[1][A.ATTACK]))
            if landed is None:
                continue
            _due, action, yaw, pitch = landed
            out[a] = action
            out[a, A.ATTACK] = swing
            out[a, A.YAW] = A.NEUTRAL_YAW
            out[a, A.PITCH] = A.NEUTRAL_PITCH
            sim.yaw[a, 0] = yaw
            sim.pitch[a, 0] = pitch
            self.applied += 1
            held = action.copy()
            held[A.ATTACK] = 0
            held[A.YAW] = A.NEUTRAL_YAW
            held[A.PITCH] = A.NEUTRAL_PITCH
            self.held[a] = held
        return out
