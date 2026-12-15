import os

import numpy as np

LEAD_PERIODS = 2
LEAD_HIST = 8
PLAYER_PERIOD, MOB_PERIOD = 2, 3
OFFSET_YAW_MAX, OFFSET_PITCH_MAX = 4.0, 3.0


def lead_latency():
    raw = os.environ.get("DEMO_LEAD_LATENCY")
    if raw:
        return float(raw)
    from .sim.constants import sim_fix
    return 1.0 if sim_fix("PLAYER_FIX") else 0.5


def lead_on():
    return os.environ.get("DEMO_LEAD") == "1"


def shield_hold_on():
    return os.environ.get("DEMO_SHIELD_HOLD") == "1"


def aim_offset_on():
    return os.environ.get("DEMO_AIM_OFFSET") == "1"


class LeadTracker:

    def __init__(self, A):
        self.hist = np.zeros((A, 2, LEAD_HIST, 3))
        self.count = np.zeros((A, 2), dtype=np.int64)
        self.vel = np.zeros((A, 2, 3))
        self.since = np.zeros((A, 2), dtype=np.int64)

    def reset(self, idx):
        self.hist[idx] = 0.0
        self.count[idx] = 0
        self.vel[idx] = 0.0
        self.since[idx] = 0

    def tick(self, T, seen, other_is_mob, fallback):
        slot = T % LEAD_HIST
        last = self.hist[:, :, (T - 1) % LEAD_HIST]
        moved = np.any(np.abs(seen - last) > 1e-9, axis=-1) | (self.count == 0)
        self.since = np.where(moved, 0, self.since + 1)
        self.hist[:, :, slot] = seen
        self.count = np.minimum(self.count + 1, LEAD_HIST)
        L = LEAD_PERIODS * np.where(other_is_mob, MOB_PERIOD, PLAYER_PERIOD)
        first = np.take_along_axis(self.hist, ((T - L) % LEAD_HIST)[:, :, None, None], axis=2)[:, :, 0]
        full = self.count > L
        self.vel = np.where(full[:, :, None], (seen - first) / L[:, :, None], fallback)

    def extra(self, other_is_mob):
        period = np.where(other_is_mob, MOB_PERIOD, PLAYER_PERIOD)
        return np.minimum(self.since, period - 1) + lead_latency()


def hold_fire(raw):
    raw = np.atleast_2d(raw)
    return (raw[:, 25] > 0.5) & (np.abs(raw[:, 29]) <= 0.5)
