"""UHC fight statistics, the labelled reward terms and the farming watcher of a fight run.

The technique counters are checked against recorded fights. Each of those tests scripts a
fight, records the state before every decision, counts the chances and the presses by hand
from that recording, and only then compares the counters with the hand count.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from fighter import actions as A
from fighter import constants as C
from fighter import items as I
from fighter.combat import RoundRules
from fighter.farmwatch import FarmWatch, WatchSettings, fit_to_mask, idle_pattern
from fighter.opponents import OpponentPool
from fighter.uhc import UhcKitRules, uhc_nvec, uhc_sim_config
from fighter.uhc_drills import FLOOR_Y, flat_base
from fighter.uhc_stats import (
    DURABILITY,
    LOW_HEALTH,
    PHASES,
    TECHNIQUES,
    UhcFightEnv,
    column_decisions,
    replay_fights,
)
from fighter.uhc_train import FightWatcher, load_farm_state, save_farm_state, train_fight
from fighter.world import blocks as B

FULL = UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0)
TOP = FLOOR_Y + 1.0
LONG = 10_000
SHORT_TICKS = 60
FAST = WatchSettings(min_episodes=8, replay_envs=2, replay_episodes=1)
WIDTH = len(uhc_nvec())


def fights(n=1, ticks=LONG, mix=None, seed=0, rows=None, cls=UhcFightEnv, rules=FULL):
    """Build UHC fight arenas on a flat world, with rounds long enough to script by hand."""
    pool = OpponentPool(n, seed=seed + 1, max_ticks=ticks)
    pool.set_mix(mix or {"idle": 1.0})
    rounds = RoundRules(no_damage_ticks=ticks, limit_ticks=ticks, overtime_ticks=ticks)
    return cls(
        n, pool, flat_base(), rules, uhc_sim_config(), max_ticks=ticks,
        round_rules=rounds, seed=seed, opponent_eats=False, rows=rows,
    )


def stand(env, x=32.5, z=32.5, yaw=0.0, pitch=0.0, other=(50.5, 50.5)):
    """Put both players on the floor, the learner at (x, z) and the other one far away."""
    sim = env.sim
    for seat, (px, pz) in enumerate(((x, z), other)):
        sim.pos[:, seat] = (px, TOP, pz)
        sim.vel[:, seat] = (0.0, -C.GRAVITY * C.VERTICAL_DRAG, 0.0)
        sim.on_ground[:, seat] = True
        sim.body.last_move[:, seat] = 0.0
        sim.combat._last_xz[:, seat] = (px, pz)
    sim.yaw[:, 0] = yaw
    sim.pitch[:, 0] = pitch
    sim.update_sight()


def act(env, item=I.NO_ITEM, use=0, attack=0, **heads):
    """Step every arena once with 1 item choice and 1 set of key presses."""
    sim = env.sim
    base = A.neutral_actions(sim.weapon[:, 0].copy())
    base[:, A.USE] = use
    base[:, A.ATTACK] = attack
    for name, value in heads.items():
        base[:, getattr(A, name)] = value
    codes = np.full((sim.n, 1), item, dtype=np.int64)
    return env.step(np.concatenate([base, codes], axis=1))


def give(env, code, amount):
    """Put an item in the learner's kit."""
    env.sim.items.count[:, 0, code] = amount
    if code == I.ROD:
        env.sim.items.rod_left[:, 0] = I.ROD_DURABILITY


def counter(env, name):
    """Return 1 technique counter of the first arena."""
    return float(env.stats.counts[name][0])


def total(env, name):
    """Return 1 fight total of the first arena."""
    return float(env.stats.totals[name][0])


def ticks_per_decision(env) -> int:
    """Return how many ticks 1 decision lasts."""
    return C.TICKS_PER_SECOND // env.sim.cfg.decisions_per_second


def hold(pattern_use: int = 1) -> np.ndarray:
    """Return a 1 decision cycle that holds the use key with no item in hand."""
    pattern = idle_pattern(WIDTH)
    pattern[0, A.USE] = pattern_use
    return pattern


def play_scripted(env, pattern, steps: int) -> np.ndarray:
    """Step an environment with 1 action cycle and return the actions taken."""
    sizes = np.asarray(env.action_space.nvec)
    taken = []
    for t in range(steps):
        want = np.repeat(pattern[t % len(pattern)][None], env.num_envs, axis=0)
        chosen = fit_to_mask(want, env.action_masks(), sizes)
        env.step_async(chosen)
        env.step_wait()
        taken.append(chosen)
    return np.stack(taken)


class PlantedFightEnv(UhcFightEnv):
    """A UHC fight that pays a planted bonus for holding the use key, to farm on purpose."""

    def _reward(self, ev, actions):
        base = super()._reward(ev, actions)
        bonus = 0.25 * (actions[:, A.USE] > 0)
        self.reward_terms["planted"] = bonus
        return base + bonus


def test_every_point_of_uhc_reward_is_labelled():
    env = fights()
    stand(env, pitch=90.0)
    give(env, I.LAVA_BUCKET, 2)
    give(env, I.GOLDEN_APPLE, 2)
    env.sim.hp[:, 0] = 8.0
    for step in range(24):
        act(env, I.LAVA_BUCKET if step % 4 == 0 else I.GOLDEN_APPLE, use=1)
        terms = env.ledger.last_terms
        assert "other" not in terms
        labelled = sum(value[0] for value in terms.values())
        assert labelled == pytest.approx(float(env.ledger.last_reward[0]), abs=1e-9)
    env.close()


def test_the_item_healing_and_hazard_terms_are_shaping_terms():
    env = fights()
    stand(env)
    act(env)
    names = set(env.ledger.last_terms)
    uhc_terms = {"environment_damage", "heal", "lava", "burning", "web", "item_press"}
    assert uhc_terms <= names
    assert set(env.goal_terms) == {"damage_dealt", "damage_taken", "win", "timeout_margin"}
    assert uhc_terms.isdisjoint(env.goal_terms)
    env.close()


def test_the_drained_tally_covers_every_term_of_a_finished_round():
    env = fights(2, ticks=SHORT_TICKS, mix={"walker": 1.0})
    env.reset()
    play_scripted(env, hold(), 2 * SHORT_TICKS)
    tally = env.farm_tally()
    assert tally["episodes"] > 0
    assert sum(tally["terms"].values()) == pytest.approx(tally["reward"][0], abs=1e-6)
    assert "other" not in tally["terms"]
    assert {"heal", "item_press", "lava", "burning", "web", "environment_damage"} <= set(tally["terms"])
    env.close()


def test_the_eat_counters_match_a_recorded_apple_fight():
    env = fights()
    stand(env)
    give(env, I.GOLDEN_APPLE, 2)
    env.sim.hp[:, 0] = 5.0
    chances = 0
    for _ in range(20):
        sim = env.sim
        chances += bool(
            sim.hp[0, 0] < LOW_HEALTH
            and sim.items.count[0, 0, I.GOLDEN_APPLE] > 0
            and sim.combat.absorption[0, 0] <= 0.0
        )
        act(env, I.GOLDEN_APPLE, use=1)
    eaten = I.USE_DURATION // ticks_per_decision(env)
    assert chances == eaten == 16
    assert counter(env, "eat_low_chances") == chances
    assert counter(env, "eat_low_taken") == 1
    assert counter(env, "eat_low_landed") == 1
    assert total(env, "apples_eaten") == 1
    assert total(env, "use_golden_apple") == 1
    assert total(env, "healed") > 0.0
    env.close()


def test_the_web_counters_match_a_recorded_web_fight():
    env = fights()
    stand(env)
    env.sim.world.poke(32, FLOOR_Y + 1, 32, B.COBWEB, 0)
    env.sim.world.poke(32, FLOOR_Y + 2, 32, B.COBWEB, 0)
    chances = 0
    inside = 0
    for _ in range(12):
        chances += bool(env.sim.combat.in_web[0, 0])
        act(env)
        inside += bool(env.sim.combat.in_web[0, 0])
    assert chances >= 8
    assert counter(env, "web_escape_chances") == chances
    assert counter(env, "web_escape_taken") == 0
    assert counter(env, "web_escape_landed") == 0
    assert total(env, "web_decisions") == inside
    env.close()


def test_the_lava_counters_match_a_recorded_lava_fight():
    env = fights()
    stand(env)
    for x in range(31, 34):
        for z in range(31, 34):
            env.sim.world.poke(x, FLOOR_Y, z, B.LAVA_SOURCE, 0)
    env.sim.pos[:, 0] = (32.5, float(FLOOR_Y), 32.5)
    chances = 0
    hazard = 0.0
    burning = 0
    for _ in range(10):
        chances += bool(env.sim.combat.in_lava[0, 0])
        before = float(env.sim.combat.environment_damage[0, 0])
        act(env)
        hazard += float(env.sim.combat.environment_damage[0, 0]) - before
        burning += bool(env.sim.combat.fire[0, 0] > 0)
    assert chances >= 8
    assert hazard > 0.0
    assert counter(env, "lava_escape_chances") == chances
    assert counter(env, "lava_escape_taken") == 0
    assert counter(env, "lava_escape_landed") == 0
    assert total(env, "hazard_damage") == pytest.approx(hazard, abs=1e-6)
    assert total(env, "burning_decisions") == burning
    env.close()


def test_the_fire_counters_match_a_recorded_burning_fight():
    env = fights()
    stand(env, pitch=90.0)
    give(env, I.WATER_BUCKET, 1)
    env.sim.items.count[:, 0, I.EMPTY_BUCKET] = 0
    env.sim.combat.fire[:, 0] = 200
    env.sim.combat._burning = True
    chances = 0
    presses = 0
    held = False
    for step in range(8):
        burning = bool(env.sim.combat.fire[0, 0] > 0)
        water = int(env.sim.items.count[0, 0, I.WATER_BUCKET])
        chances += bool(burning and water > 0)
        use = step % 2 == 0
        presses += bool(burning and water > 0 and use and not held)
        held = use
        act(env, I.WATER_BUCKET, use=int(use))
    assert chances >= 1
    assert env.sim.combat.fire[0, 0] <= 0
    assert counter(env, "fire_out_chances") == chances
    assert counter(env, "fire_out_taken") == presses
    assert counter(env, "fire_out_landed") == 1
    env.close()


def test_a_finished_fight_closes_1_row_with_every_column_named():
    env = fights(2, mix={"walker": 1.0})
    env.reset()
    for _ in range(6):
        act(env, FORWARD=A.KEY_FORWARD)
    env.sim.hp[:, 1] = 0.0
    _obs, _reward, done, infos = act(env, attack=A.ATTACK_CLICK)
    assert done.all()
    rows = [info["fight_stats"] for info in infos]
    assert len(rows) == 2
    wanted = set(column_decisions())
    for row in rows:
        assert set(row) == wanted
        assert row["outcome"] == 1
        assert row["ticks"] > 0
        assert row["opponent"] == "walker"
        assert json.dumps(row)
    assert len(env.fight_rows) == 2
    assert env.fights == 2
    env.close()


def test_the_phases_add_up_to_the_fight():
    env = fights(1, mix={"walker": 1.0})
    env.reset()
    for _ in range(30):
        act(env, attack=A.ATTACK_CLICK, FORWARD=A.KEY_FORWARD)
    env.sim.hp[:, 1] = 0.0
    _obs, _reward, _done, infos = act(env, attack=A.ATTACK_CLICK)
    row = infos[0]["fight_stats"]
    decisions = sum(row[f"{phase}_decisions"] for phase in PHASES)
    assert decisions * ticks_per_decision(env) == row["ticks"]
    assert max(row[f"{phase}_decisions"] for phase in PHASES) - min(
        row[f"{phase}_decisions"] for phase in PHASES
    ) <= 1
    for name in ("damage_dealt", "damage_taken", "hazard_damage", "healed", "hits"):
        parts = sum(row[f"{phase}_{name}"] for phase in PHASES)
        assert parts == pytest.approx(row[name], abs=1e-3)
    env.close()


def test_every_column_names_a_decision_and_every_technique_is_counted():
    named = column_decisions()
    assert len(set(named.values())) > 1
    for name, decision in named.items():
        assert decision and not decision.endswith(".")
    for technique in TECHNIQUES:
        for kind in ("chances", "taken", "landed"):
            assert f"{technique}_{kind}" in named
    for name in DURABILITY:
        assert name in named


def test_rows_reach_the_fights_file(tmp_path):
    path = tmp_path / "fights.jsonl"
    env = fights(2, ticks=SHORT_TICKS, mix={"walker": 1.0}, rows=path)
    env.reset()
    play_scripted(env, idle_pattern(WIDTH), 3 * SHORT_TICKS)
    written = env.flush_rows()
    env.close()
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert written > 0
    assert len(lines) == written
    assert set(lines[0]) == set(column_decisions())


def test_a_planted_farm_is_confirmed_and_holds_publishing(tmp_path):
    env = fights(4, ticks=SHORT_TICKS, mix={"walker": 1.0}, cls=PlantedFightEnv)
    env.reset()

    def planted_replay(n: int, seed: int):
        return fights(n, ticks=SHORT_TICKS, mix={"walker": 1.0}, seed=seed, cls=PlantedFightEnv)

    watcher = FightWatcher(tmp_path, env, {"walker": 1.0}, FAST, make_env=planted_replay)
    play_scripted(env, idle_pattern(WIDTH), 3 * SHORT_TICKS)
    watcher.absorb()
    assert watcher.check(1_000, None) is None
    assert not watcher.held
    actions = play_scripted(env, hold(), 3 * SHORT_TICKS)
    watcher.absorb()
    report = watcher.check(2_000, actions)
    env.close()
    assert report is not None
    assert report["rewards_changed"] is False
    assert report["verdict"]["confirmed"] is True
    assert watcher.held
    assert watcher.summary()["publishing"] == "held"
    assert (tmp_path / "farm" / "windows.jsonl").exists()

    save_farm_state(tmp_path, watcher.watch.state)
    again = FarmWatch(tmp_path, "uhc_fight", settings=FAST)
    again.restore(load_farm_state(tmp_path))
    assert again.confirmed
    assert again.summary()["publishing"] == "held"


def small_run(n: int, seed: int, rows):
    """Build short rounds on a flat world, so a test run finishes fights and closes a window."""
    return fights(n, ticks=SHORT_TICKS, mix={"walker": 1.0}, seed=seed, rows=rows)


def test_a_short_fight_run_watches_itself_and_publishes(tmp_path):
    row = train_fight(
        2048, n_envs=4, seed=3, out=str(tmp_path), watch_settings=FAST, env_factory=small_run,
        make_replay=replay_fights({"walker": 1.0}, max_ticks=SHORT_TICKS, base=flat_base()),
    )
    assert row["total_steps"] >= 2048
    assert row["fights"] > 0
    assert row["farm"]["checks"] >= 1
    assert row["farm"]["flagged"] == 0
    assert row["farm"]["publishing"] == "open"
    assert row["farm"]["watch_error"] == ""
    assert (tmp_path / "fight.zip").exists()
    assert (tmp_path / "published.zip").exists()
    assert (tmp_path / "farm" / "windows.jsonl").exists()
    state = load_farm_state(tmp_path)
    assert state["checks"] == row["farm"]["checks"]
    lines = [json.loads(line) for line in (tmp_path / "fights.jsonl").read_text().splitlines()]
    assert len(lines) == row["fights"]
    assert set(lines[0]) == set(column_decisions())


def test_a_resumed_run_keeps_its_steps_and_its_watcher(tmp_path):
    settings = dict(
        n_envs=4, seed=3, out=str(tmp_path), watch_settings=FAST, env_factory=small_run,
        make_replay=replay_fights({"walker": 1.0}, max_ticks=SHORT_TICKS, base=flat_base()),
    )
    first = train_fight(2048, **settings)
    again = train_fight(2048, resume=str(tmp_path / "fight.zip"), **settings)
    assert again["total_steps"] >= first["total_steps"] + 2048
    assert again["farm"]["checks"] == first["farm"]["checks"] + 1
    assert again["farm"]["last"]["steps"] > first["farm"]["last"]["steps"]
