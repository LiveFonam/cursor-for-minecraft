"""Checks that the training layer pays real rewards: nonzero, and equal bit for bit to the recorded
reference runs on the same seeds and actions.

    uv run python -m combatsim.training.rewardtest

Each case runs 64 arenas for 300 steps on the plain environment and on the fast one. A SHA-256 (Secure Hash Algorithm)
digest of every step's float32 rewards and done flags, a second one of every step's info dicts (every key and value,
the exact bits of each number), the reward total, the count of nonzero rewards, the rounds that ended and the counts
of shots, on target shots and far off shots must equal the record in EXPECTED. The plain and the fast environment
both reproduce those values.

The melee cases draw seeded random actions with the weapon kept to the axe and the sword: a plain fight, a strategy
letter's bonus and masks, the extra terms against a mob, and short rounds at 20 decisions a second against an
opponent that never comes to fight. The shooting cases hold the crossbow or the bow, turn toward the target from what
side 0 sees with seeded noise of 0.3 to 6 degrees per arena, and hold and let go of the use button in seeded runs,
so shots leave on, near and far off the target, against a target that stands still and against the good-player blocker,
whose shield goes up against a drawn bow or a loaded crossbow. They check the shot pay (aimed_shot, loose_shot,
open_shot, range_shots, no_shot) and the shot_aim measurement it reads. Every case leaves the last action number at 0.
Observation slots 111 to 114 hold aiming inputs this simulator leaves at 0, so the info digest reads each
terminal observation with those 4 slots set to 0.
"""

import hashlib
import sys

import numpy as np

from ..constants import ACTION_DIMS, PITCH_STEPS, YAW_STEPS

ARENAS, STEPS = 64, 300
# every extra term on, so ExtraTracker's whole body runs (reward.EXTRA_TERMS, all 0 by default)
EXTRA_WEIGHTS = {"chaser_timeout": -3.0, "chaser_dealt": 0.5, "engage": -0.01, "mob_ranged_dealt": 0.5,
                 "mob_space_dealt": 0.5}
# the hotbar action of each ranged weapon (README, the action table)
SHOOT_SLOTS = {"crossbow": 3, "bow": 4}
CASES = {
    "shield fighter, short rounds": dict(opponent="scripted", level=3, seed=11, max_steps=200),
    "sword fighter, letter J1, short rounds": dict(opponent="scripted", level=2, seed=12, strategy="J1", max_steps=200),
    "zombie, extra terms": dict(opponent="zombie", zombie="basic", seed=13, weights=EXTRA_WEIGHTS),
    "punching bag, 20 decisions a second, short rounds": dict(opponent="scripted", level=0, seed=14, decision_rate=20,
                                                              max_steps=150),
    "crossbow at a target standing still": dict(opponent="scripted", level=0, seed=21, max_steps=200,
                                                shoot="crossbow"),
    "bow at a target standing still": dict(opponent="scripted", level=0, seed=22, max_steps=200, shoot="bow"),
    "crossbow at the blocker's shield": dict(opponent="scripted", level=10, seed=23, max_steps=200, shoot="crossbow"),
    "bow at the blocker's shield": dict(opponent="scripted", level=10, seed=24, max_steps=200, shoot="bow"),
}
# aiming inputs this simulator leaves at 0
ZERO_SLOTS = slice(111, 115)
PLAIN = (int, float, bool, str, type(None))

EXPECTED = {
    'shield fighter, short rounds': {'sha256': 'e5021ce3e916ce17cfae21fffbde27550ec840500634e3be2ed435f1ef26de0f', 'info_sha256': '67f123cb9ff1e74812e5590dc1e28294214b4005f4294ec226c5766de0f92970', 'total': -640.4091, 'nonzero': 17785, 'rounds': 64, 'shots': 0, 'aimed': 0, 'loose': 0},
    'sword fighter, letter J1, short rounds': {'sha256': '511684ced8611194372467d5e4d187396c4f688a221fb9acbe0138127ded6ce6', 'info_sha256': '8001c0326a7352e3251ca0cb57be3d905c9ae8aebe883951ce1c0592686f45b1', 'total': -721.6571, 'nonzero': 17948, 'rounds': 64, 'shots': 0, 'aimed': 0, 'loose': 0},
    'zombie, extra terms': {'sha256': '215b65700fbb17bb54446869787e03562b3206bc91528cbb91994eba6550e51f', 'info_sha256': '50cd4712f139b08d1c290d1c13c893b5ad5a661accfa1e6eeda209d5d7f3eb62', 'total': -2946.712, 'nonzero': 18808, 'rounds': 63, 'shots': 0, 'aimed': 0, 'loose': 0},
    'punching bag, 20 decisions a second, short rounds': {'sha256': 'fb1da2b982fbe6d56ac8bc77e7859eb9add6ee21d2a74ed96188b48cda6e75b5', 'info_sha256': '639efa8bf33f3625a55469aa07ffe35d8772506171987b1c8f2bcca7c01aa608', 'total': -1249.495, 'nonzero': 18599, 'rounds': 64, 'shots': 0, 'aimed': 0, 'loose': 0},
    'crossbow at a target standing still': {'sha256': 'abb29e350bced1d9ce272c067ea5f5c3c48ad15ccd6e232d4b3fd086fdf69621', 'info_sha256': 'b9af4d41f536156500218a1110305acae7e65f256e99e40831814312d415caae', 'total': -1374.65, 'nonzero': 18281, 'rounds': 64, 'shots': 291, 'aimed': 50, 'loose': 147},
    'bow at a target standing still': {'sha256': '0f52b743f597cd5d7a65d0db13263b82906ef3ee7d19e6f36fa9b725d00ef16a', 'info_sha256': 'e0055daad413b283a5ac6318acf049710c66728637e70ef581de2d4adcb63ad2', 'total': -2252.45, 'nonzero': 18400, 'rounds': 64, 'shots': 861, 'aimed': 61, 'loose': 581},
    "crossbow at the blocker's shield": {'sha256': 'd80aae7732da36dbb04e8216f55a6f3d9a60dfbc694ad1a500646663dce485ad', 'info_sha256': '79db6bface975b5405badc0de2d5f7fee9d77a33d24b9572bf9c3eebb360449a', 'total': -1156.7351, 'nonzero': 17387, 'rounds': 64, 'shots': 287, 'aimed': 20, 'loose': 48},
    "bow at the blocker's shield": {'sha256': '0dcbbe639337b36007aad59349a5c38caa23f10bd0be381d8f50204ddb6cfe9f', 'info_sha256': '038418832ad611f61c442d0c56200a0c2e5fc2dffe9b49fbd92d6a5dd9c4cacf', 'total': -1673.9061, 'nonzero': 17426, 'rounds': 64, 'shots': 889, 'aimed': 9, 'loose': 366},
}


def canon(v):
    """Text for an info value that equal values share and different ones never do: the type and the exact bits."""
    if type(v) in PLAIN:
        return repr(v)  # a float's repr gives back the same bits, and 1, 1.0 and True read differently
    if isinstance(v, np.ndarray):
        data = hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        return f"array({v.dtype.str},{v.shape},{data})"
    if isinstance(v, np.generic):
        return f"{v.dtype.str}:{v.tobytes().hex()}"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k!r}:{canon(v[k])}" for k in sorted(v, key=repr)) + "}"
    if isinstance(v, (list, tuple)):
        return type(v).__name__ + "(" + ",".join(canon(x) for x in v) + ")"
    return f"{type(v).__name__}:{v!r}"


def info_text(info):
    """One info dict as text, its keys sorted, with the 4 slots of ZERO_SLOTS set to 0 in a terminal observation."""
    parts = []
    for k in sorted(info):
        v = info[k]
        if k == "terminal_observation":
            v = np.array(v)
            v[ZERO_SLOTS] = 0
        parts.append(f"{k}={canon(v)}")
    return ";".join(parts).encode()


def nearest(steps, degrees):
    """The index of the look step closest to each turn in degrees."""
    return np.abs(steps[None, :] - degrees[:, None]).argmin(axis=1)


class Shooter:
    """Side 0 with a ranged weapon: turns toward the target from its observation (slot 0 the yaw error over pi, slot
    1 the pitch error over 90 degrees, slot 110 the distance over 32 blocks), 0.15 degrees higher a block for the
    arrow's drop, with seeded noise, and holds the use button for 1 to 16 steps, then lets go for 1 to 3. With the
    crossbow a long enough hold loads it and the next press shoots, with the bow letting go shoots. Moving,
    sprinting, jumping and sneaking stay random, it never attacks."""

    def __init__(self, rng, arenas, weapon):
        self.rng = rng
        self.slot = SHOOT_SLOTS[weapon]
        self.noise = rng.uniform(0.3, 6.0, size=arenas)  # degrees, so each arena shoots well or badly
        self.hold = np.zeros(arenas, dtype=np.int64)
        self.rest = np.zeros(arenas, dtype=np.int64)

    def actions(self, obs, nvec):
        rng, n = self.rng, len(self.noise)
        a = rng.integers(0, nvec, size=(n, len(nvec)))
        yaw = obs[:, 0].astype(np.float64) * 180.0 + rng.normal(0.0, 1.0, n) * self.noise
        drop = 0.15 * 32.0 * obs[:, 110].astype(np.float64)
        pitch = obs[:, 1].astype(np.float64) * 90.0 + drop + rng.normal(0.0, 1.0, n) * self.noise
        a[:, 4] = nearest(YAW_STEPS, yaw)
        a[:, 5] = nearest(PITCH_STEPS, pitch)
        a[:, 6] = 0
        held = self.hold > 0
        a[:, 7] = held
        self.hold = np.where(held, self.hold - 1, 0)
        resting = ~held & (self.rest > 0)
        self.rest = np.where(resting, self.rest - 1, self.rest)
        start = ~held & ~resting
        self.hold = np.where(start, rng.integers(1, 17, size=n), self.hold)
        self.rest = np.where(held & (self.hold == 0), rng.integers(1, 4, size=n), self.rest)
        a[:, 8] = self.slot
        return a


def run_case(env_cls, variant_cls, case, arenas=ARENAS, steps=STEPS):
    """Runs one case on env_cls (any SimVecEnv with rewards, strategy letters made with variant_cls) and returns its
    digests, reward total, nonzero count, rounds ended and shot counts."""
    kwargs = dict(case)
    seed = kwargs["seed"]
    letter = kwargs.pop("strategy", None)
    weapon = kwargs.pop("shoot", None)
    if letter:
        kwargs["strategy"] = variant_cls(letter)
    env = env_cls(arenas=arenas, **kwargs)
    obs = env.reset()
    rng = np.random.default_rng(seed)
    nvec = np.asarray(ACTION_DIMS)
    shooter = Shooter(rng, arenas, weapon) if weapon else None
    digest, info_digest = hashlib.sha256(), hashlib.sha256()
    total, nonzero, rounds, shots, aimed, loose = 0.0, 0, 0, 0, 0, 0
    for _ in range(steps):
        if shooter:
            actions = shooter.actions(np.asarray(obs), nvec)
        else:
            actions = rng.integers(0, nvec, size=(arenas, len(nvec)))
            actions[:, 8] = rng.integers(0, 3, size=arenas)  # keep the weapon, the axe or the sword
        actions[:, 10] = 0
        obs, rewards, dones, infos = env.step(actions)
        digest.update(np.asarray(rewards, dtype=np.float32).tobytes())
        digest.update(np.asarray(dones, dtype=bool).tobytes())
        for info in infos:
            info_digest.update(info_text(info))
            shots += int(info["shots"])
            aimed += int(info["aimed_shot"])
            loose += int(info["loose_shot"])
        total += float(np.sum(rewards, dtype=np.float64))
        nonzero += int(np.count_nonzero(rewards))
        rounds += int(np.sum(dones))
    env.close()
    return {"sha256": digest.hexdigest(), "info_sha256": info_digest.hexdigest(), "total": round(total, 4),
            "nonzero": nonzero, "rounds": rounds, "shots": shots, "aimed": aimed, "loose": loose}


def main():
    from .env import SimVecEnv
    from .fast import FastSimVecEnv
    from .strategies import Variant
    if not EXPECTED:
        print("FAIL  no recorded rewards in EXPECTED")
        return 1
    failed = 0
    for name, case in CASES.items():
        want = EXPECTED.get(name)
        for label, cls in (("plain", SimVecEnv), ("fast", FastSimVecEnv)):
            got = run_case(cls, Variant, case)
            ok = want is not None and got == want and got["nonzero"] > 0
            if "shoot" in case:
                ok = ok and got["aimed"] > 0 and got["loose"] > 0
            failed += not ok
            print(f"{'pass' if ok else 'FAIL'}  {name}, {label} environment: reward total {got['total']}, "
                  f"{got['nonzero']} nonzero rewards, {got['rounds']} rounds, {got['shots']} shots "
                  f"({got['aimed']} on target, {got['loose']} far off)" + ("" if ok else f" (recorded: {want})"))
    print(f"{2 * len(CASES) - failed} of {2 * len(CASES)} reward runs match the reference")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
