"""Enemy habit counters as inputs, off unless asked for (habit_inputs=True).

Each fighter keeps, for the enemy it sees, running averages over the round of how that enemy plays: whether it waits
for a full attack cooldown or clicks early, how often it swings, raises its shield and for how long, how much it
sprints and closes in, how much it draws or loads, and how many arrows it has fired. A turtle, a rusher and a spammer
look the same in one frame, these numbers tell them apart after a few seconds.

The averages are exponential moving averages updated every tick (so they mean the same game time at every decision
rate) with a time constant of TAU ticks (the averages over swings and raises per event instead), bias corrected like Adam so the first seconds of a round read as the plain
average so far and an unseen habit reads 0. They use only what a client sees of the other player (its swing
animation, raised item, sprint flag and late position) and draw no random numbers, so with the flag off every step is
exactly what it was.

The HABIT_INPUTS numbers per side, each about 0 to 1:
    0  the enemy's attack cooldown fraction when it swings (average over its swings): 1 waits for full charge, low spams
    1  time since the enemy's last swing, on a 10 second scale (slot 34 covers only 2 seconds)
    2  the enemy's swings a second, over 4
    3  the enemy's shield raises a second
    4  how long the enemy holds its shield up per raise (average over finished raises), over 3 seconds
    5  share of time the enemy's shield is up
    6  share of time the enemy sprints
    7  share of time the enemy closes in (moving toward us faster than 0.1 blocks a tick)
    8  share of time the enemy draws a bow or loads a crossbow
    9  the enemy's ranged shots this round, over 6
"""

import numpy as np

from .constants import EV

HABIT_INPUTS = 10
TAU = 200  # ticks, 10 seconds
ALPHA = 1.0 - np.exp(-1.0 / TAU)
EVENT_ALPHA = 0.2  # the averages over swings and raises weigh about the last 5
SINCE_SCALE = 200  # ticks
SWINGS_SCALE = 4.0  # swings a second
HOLD_SCALE = 60  # ticks
SHOTS_SCALE = 6
CLOSING = 0.1  # blocks a tick
# per tick shares and rates, in this order: swings, raises, shield up, sprinting, closing in, ranged use
RATES = 6


class Habits:
    """The habit state of every arena, (A, 2): column s is what side s has seen of its enemy."""

    def __init__(self, A):
        self.n = np.zeros((A, 2))  # ticks averaged so far this round
        self.rates = np.zeros((A, 2, RATES))
        self.charge = np.zeros((A, 2))  # average cooldown fraction at the enemy's swings
        self.charge_n = np.zeros((A, 2))
        self.hold = np.zeros((A, 2))  # average ticks per finished raise
        self.hold_n = np.zeros((A, 2))
        self.up_ticks = np.zeros((A, 2))  # length of the raise going on now
        self.was_up = np.zeros((A, 2), dtype=bool)
        self.since = np.full((A, 2), 100.0)  # the enemy view's swing timer at the end of the last tick
        self.shots = np.zeros((A, 2))  # the enemy's shots in earlier steps of the round (World.events holds this step's)

    def reset(self, idx):
        for a in (self.n, self.rates, self.charge, self.charge_n, self.hold, self.hold_n, self.up_ticks, self.shots):
            a[idx] = 0.0
        self.was_up[idx] = False
        self.since[idx] = 100.0

    def tick(self, w):
        """One client tick, called at its start, before the enemy view's timers move on. A swing timer at 0 means the
        enemy swung since the last tick (the server packets and the second clicks both set it to 0)."""
        swung = w.ev_since_swing == 0
        eweapon = w.weapon[:, ::-1]
        full = np.take_along_axis(w.slot_charge[:, ::-1], eweapon[..., None], axis=-1)[..., 0]
        gap = np.minimum(self.since + 1, w.ev_since_switch + 1)
        frac = np.clip((gap + 0.5) / full, 0.0, 1.0)
        self.charge_n += swung
        self.charge = np.where(swung, self.charge + EVENT_ALPHA * (frac - self.charge), self.charge)

        using = w.using[:, ::-1]
        up = using == 1
        raised = up & ~self.was_up
        lowered = ~up & self.was_up
        self.hold_n += lowered
        self.hold = np.where(lowered, self.hold + EVENT_ALPHA * (self.up_ticks - self.hold), self.hold)
        self.up_ticks = np.where(up, self.up_ticks + 1, 0.0)
        self.was_up = up

        # closing in: the enemy's estimated velocity toward us
        to = w.pos[..., [0, 2]] - w.seen_pos[..., [0, 2]]
        norm = np.maximum(np.hypot(to[..., 0], to[..., 1]), 1e-6)
        closing = (w.ev_vel[..., 0] * to[..., 0] + w.ev_vel[..., 2] * to[..., 1]) / norm > CLOSING
        now = np.stack([swung, raised, up, w.c_sprint[:, ::-1], closing, (using == 2) | (using == 3)], axis=-1)
        self.rates += ALPHA * (now - self.rates)
        self.n += 1
        self.since = w.ev_since_swing + 1.0  # what the timer reads after this tick's increment

    def end_step(self, w):
        """Called right before World.finish_step clears the step's events: keeps the enemy's shots."""
        self.shots += w.events[:, ::-1, EV["shots"]]

    def features(self, w, idx):
        """(n, 2, HABIT_INPUTS) for the arenas in idx."""
        def debias(avg, count, alpha=ALPHA):
            c = 1.0 - (1.0 - alpha) ** count
            return np.where(count > 0, avg / np.maximum(c, 1e-12), 0.0)

        rates = debias(self.rates[idx], self.n[idx][..., None])
        out = np.stack([
            debias(self.charge[idx], self.charge_n[idx], EVENT_ALPHA),
            np.minimum(np.array(w.ev_since_swing[idx], dtype=np.float64), SINCE_SCALE) / SINCE_SCALE,
            np.minimum(rates[..., 0] * 20 / SWINGS_SCALE, 1.0),
            np.minimum(rates[..., 1] * 20, 1.0),
            np.minimum(debias(self.hold[idx], self.hold_n[idx], EVENT_ALPHA) / HOLD_SCALE, 1.0),
            rates[..., 2],
            rates[..., 3],
            rates[..., 4],
            rates[..., 5],
            np.minimum((self.shots[idx] + w.events[idx][:, ::-1, EV["shots"]]) / SHOTS_SCALE, 1.0),
        ], axis=-1)
        return np.clip(out, 0.0, 1.0)
