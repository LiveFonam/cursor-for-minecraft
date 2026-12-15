"""Checks for fair health. Run with uv run python -m combatsim.fairtest

Real Minecraft shows no hearts above other players, so with fair_health the enemyHp input (slot 15) holds each side's
own estimate: full health minus the damage of every hit it landed, after the enemy's visible armor, a shield block
counting 0, the average crit bonus for an arrow. Covers: with the flag off every observation is the old one, the slot
reads the real health and the flag changes no other slot or step. The estimate equals 20 minus the landed damage with
no healing (melee is exact, inside the hurt window too), it never reads the real health, shield blocks count 0, an
arrow counts its average crit bonus, a zombie's known health and protection, both sides keep their own estimate, it
resets with the round, and the environment takes the flag.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import SimVecEnv, combat
from .constants import ACTION_DIMS
from .selftest import act, check, close, face, place, step, FAILS
from .world import World

HP = 15  # the enemyHp slot, the same index with the flag on or off


def scene(fair=True):
    w = World(1, terrain="flat", seed=0, ping=(0, 0), fair_health=fair)
    w.reset_all()
    place(w, [-1.0, 100, 0.5], [1.0, 100, 0.5])
    return w


def est(w, s=0):
    return float(w.enemy_est[0, s])


def obs_hp(w, s=0):
    from .observe import observation, view
    return float(observation(w, view(w))[0, s, HP]) * 20


def random_actions(rng, n):
    a = np.zeros((n, len(ACTION_DIMS)), dtype=np.int64)
    for k, d in enumerate(ACTION_DIMS):
        a[:, k] = rng.integers(0, d, n)
    return a


def test_flag_off_unchanged():
    """The same random play with the flag off and on: every slot but enemyHp identical, steps identical, and with the flag
    off the slot is the real health as before."""
    outs = {}
    for fair in (False, True):
        env = SimVecEnv(arenas=32, seed=3, opponent="scripted", level=3, fair_health=fair)
        obs = [env.reset()]
        rng = np.random.default_rng(5)
        rews, dones, hps = [], [], []
        for _ in range(400):
            o, r, d, _ = env.step(random_actions(rng, 32))
            obs.append(o)
            rews.append(r)
            dones.append(d)
            hps.append(env.world.health[:, 1].copy())
        outs[fair] = (np.array(obs), np.array(rews), np.array(dones), np.array(hps), env)
    off, on = outs[False], outs[True]
    other = [k for k in range(off[0].shape[-1]) if k != HP]
    check("flag off and on: every slot but enemyHp identical over 400 random steps",
          np.array_equal(off[0][..., other], on[0][..., other]))
    check("and the same round ends", np.array_equal(off[1], on[1]) and np.array_equal(off[2], on[2]))
    check("observation size unchanged", off[0].shape == on[0].shape, str(off[0].shape))
    check("flag off: the World keeps nothing for the estimate", not off[4].world.fair_health
          and (off[4].world.enemy_est == 20).all() and (off[4].world.est_win == 0).all())
    # the agent's enemyHp after each step was the real health of side 1 (or a fresh round's full health)
    hp_seen = off[0][1:, :, HP] * 20
    fresh = off[2]
    real = np.where(fresh, 20.0, off[3])
    check("flag off: enemyHp is the enemy's real health, as before", np.allclose(hp_seen, real, atol=1e-5))
    hits = (off[3] < 20).sum()
    check("the random play landed hits to compare", hits > 100, f"{hits} arena steps with damage")


def test_melee_exact():
    w = scene()
    step(w, act(attack=1))
    landed = 20 - w.health[0, 1]
    check("one full axe hit: estimate is 20 minus its 2.61", close(est(w), 20 - 2.61, 0.01) and
          close(est(w), w.health[0, 1], 1e-9), f"{est(w):.3f}")
    check("the observation's enemyHp slot holds the estimate", close(obs_hp(w), est(w), 1e-4), f"{obs_hp(w):.3f}")
    check("the other side's own estimate of side 0 is untouched", est(w, 1) == 20.0)
    # a weaker hit inside the hurt window does nothing, a stronger one adds the difference (selftest's sequences)
    w = scene()
    step(w, act(slot=2))
    for _ in range(6):
        step(w)
    step(w, act(attack=1))
    after = est(w)
    step(w, act(slot=1))
    step(w, act(attack=1))
    check("a weaker hit inside the window: no change, like the real health", est(w) == after
          and close(est(w), w.health[0, 1], 1e-9))
    w = scene()
    step(w, act(slot=2))
    step(w, act(attack=1))  # a weak sword hit 2 ticks after the switch starts the window
    weak = w.health[0, 1]
    for _ in range(3):
        step(w)
    place(w, [-1.0, 100, 0.5], [1.0, 100, 0.5])
    step(w, act(attack=1))  # a stronger one 8 ticks later, still inside it
    check("a stronger hit inside the window counts the difference, equal to the real health",
          w.health[0, 1] < weak < 20 and close(est(w), w.health[0, 1], 1e-9),
          f"{est(w):.3f} vs {w.health[0, 1]:.3f}, after the weak hit {weak:.3f}")
    # a long exchange: both swing whenever charged, the estimate tracks every landed hit with no healing
    w = scene()
    total = 0.0
    for t in range(120):
        place(w, [-1.0, 100, 0.5], [1.0, 100, 0.5])
        h0 = w.health[0, 1]
        step(w, act(attack=1) if t % 7 == 0 else None, act(attack=1) if t % 9 == 0 else None)
        total += h0 - w.health[0, 1]
        if w.health[0, 1] <= 0 or w.health[0, 0] <= 0:
            break
    check("a long exchange: estimate is 20 minus the landed damage", close(est(w), 20 - total, 1e-9)
          and close(est(w, 1), w.health[0, 0], 1e-9), f"{est(w):.3f}, {20 - total:.3f}")


def test_never_reads_health():
    w = scene()
    step(w, act(attack=1))
    before = est(w)
    w.health[0, 1] = 13.37  # the real health changes with no hit of ours (a stand in for anything unseen)
    check("a change of the real health with no hit leaves the estimate", est(w) == before
          and close(obs_hp(w), before, 1e-4))
    # the update itself, with the health array replaced by NaN: same numbers, so it is never read
    a, b = scene(), scene()
    b.health[:] = np.nan
    m = np.array([True])
    for amount in (7.0, 3.0, 12.0):
        combat.estimate_hit(a, 1, m, np.array([amount]), np.array([False]))
        combat.estimate_hit(b, 1, m, np.array([amount]), np.array([False]))
    check("estimate_hit with the real health set to NaN gives the same estimate", est(a) == est(b)
          and np.isfinite(est(b)), f"{est(b):.3f}")
    src = Path(combat.__file__).read_text().split("def estimate_hit")[1].split("\ndef ")[0]
    check("estimate_hit's code has no w.health in it", "w.health" not in src)


def test_shield_and_arrows():
    w = scene()
    for _ in range(3):
        step(w, opp=act(use=1))
    step(w, act(slot=2), act(use=1))
    for _ in range(6):
        step(w, opp=act(use=1))
    step(w, act(attack=1), act(use=1))
    check("a sword hit into a raised shield counts 0", est(w) == 20.0 and w.health[0, 1] == 20)
    # a crossbow bolt at 4 blocks: base damage from its speed plus the average crit bonus, not the rolled one
    w = scene()
    place(w, [-4.0, 100, 0.5], [4.0, 100, 0.5])
    step(w, act(slot=3))
    for _ in range(13):
        step(w, act(use=1))
    step(w)
    face(w)
    step(w, act(use=1))
    for _ in range(4):
        step(w)
    real = 20 - w.health[0, 1]
    guess = 20 - est(w)
    # the rolled bonus is 0 up to half the base plus 1, so after armor the two differ by under 2.5
    check("a crossbow hit counts its average crit bonus", real > 0 and guess > 0 and abs(real - guess) < 2.5,
          f"real {real:.2f}, estimated {guess:.2f}")
    base = guess  # the estimate's own amount, the same in any rerun with another rolled bonus
    w2 = World(1, terrain="flat", seed=99, ping=(0, 0), fair_health=True)
    w2.reset_all()
    place(w2, [-4.0, 100, 0.5], [4.0, 100, 0.5])
    step(w2, act(slot=3))
    for _ in range(13):
        step(w2, act(use=1))
    step(w2)
    face(w2)
    step(w2, act(use=1))
    for _ in range(4):
        step(w2)
    check("and the estimate does not depend on the rolled bonus", close(20 - est(w2), base, 0.05),
          f"{20 - est(w2):.2f}")


def test_mob_and_reset():
    w = World(1, terrain="flat", seed=0, ping=(0, 0), fair_health=True)
    w.set_mob("ultimate")
    w.reset_all()
    check("against zombie ultimate it starts at its known 21.6", close(est(w), 21.6, 1e-9), f"{est(w):.2f}")
    place(w, [-1.0, 100, 0.5], [1.0, 100, 0.5])
    w.mob_cd[:] = 1000  # the zombie waits, so only our hit counts
    step(w, act(attack=1))
    check("an axe hit through its Protection III: estimate equals its real health", est(w) < 21.6
          and close(est(w), w.health[0, 1], 1e-9), f"{est(w):.3f} vs {w.health[0, 1]:.3f}")
    w = scene()
    step(w, act(attack=1))
    w.reset(np.arange(1))
    check("a new round starts the estimate at 20 again", est(w) == 20 and est(w, 1) == 20
          and (w.est_win == 0).all() and (w.est_last == 0).all())


def test_env_and_flag():
    env = SimVecEnv(arenas=8, seed=1, fair_health=True)
    o = env.reset()
    check("SimVecEnv(fair_health=True) starts every enemyHp at 1 (20 / 20)", np.allclose(o[:, HP], 1.0))


def main():
    for t in (test_flag_off_unchanged, test_melee_exact, test_never_reads_health, test_shield_and_arrows,
              test_mob_and_reset, test_env_and_flag):
        print(f"\n{t.__name__[5:].replace('_', ' ')}")
        t()
    print(f"\n{len(FAILS)} failed" if FAILS else "\nall checks passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
