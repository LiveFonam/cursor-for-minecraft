"""Train the UHC network on one drill, on all drills, or in full fights.

The fight path runs the farming watcher of `farmwatch.py` the way a campaign role runs it
for the axe fighter. Stage 9 of docs/train-your-own-fighter.md says why, and `uhc_stats.py`
holds the labelled fight environment it reads.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from .evaluate import HELD_OUT_SEED
from .farmwatch import FarmWatch, WatchSettings
from .opponents import OpponentPool
from .uhc import UHC_CONTACT, UhcKitRules, UhcVecEnv
from .uhc_checks import every_missing_choice, network_missing
from .uhc_drills import DRILLS, PASS_RATE, run_drill
from .uhc_net import build_uhc_model, load_uhc_model
from .opponents import LEAGUE, OPEN_SOURCE_BOTS
from .uhc_opponents import UHC_FIGHT_MIX, UHC_SCRIPTED, register as register_ladder, unregister as unregister_ladder
from .uhc_stats import fight_env, replay_fights
from .train import limit_threads

# The training mix now includes the 6 item rungs. The old mix was 6 scripts whose hardest member,
# the swinger, loses 170 rounds out of 171 to a script that only chases, swings and eats, and not
# one of them could throw a pearl, cast a rod, drop a web, pour a bucket or heal. A fighter that
# never meets those moves cannot learn to answer them, which is the ceiling this lifts.
#
# The names are taken as data here and the rungs are registered inside the functions that train,
# not at import. Registering adds them to the shared `opponents.SCRIPTED` dictionary, and doing
# that on import leaked them into every other process that imports this module, including tests
# that walk every scripted name on a plain arena. Those rungs need `sim.uhc_hands` and raise
# without it, which is exactly how the leak showed up.
FIGHT_MIX = dict(UHC_FIGHT_MIX)
FIGHT_ROLE = "uhc_fight"
FIGHT_MODEL = "fight.zip"
PUBLISHED_MODEL = "published.zip"
FARM_STATE = "farm_state.json"
FIGHT_ROWS = "fights.jsonl"


def model_actor(model, deterministic: bool = True):
    """Return an action function that reads the drill's inputs and masks."""

    def act(env) -> np.ndarray:
        action, _ = model.predict(env.observe(), action_masks=env.action_masks(), deterministic=deterministic)
        return action

    return act


def held_out_score(model, name: str, rounds: int = 128, n_envs: int = 16) -> float:
    """Return the model's success rate on the drill's held-out seeds."""
    drill = DRILLS[name](n_envs, seed=HELD_OUT_SEED)
    try:
        return run_drill(drill, model_actor(model), rounds)
    finally:
        drill.close()


def train_drill(name: str, steps: int, n_envs: int = 32, seed: int = 7, out: str | None = None,
                resume: bool = True) -> dict:
    """Train on one drill and report its held-out pass test.

    With `resume` and a saved network already in `out`, it carries on from that network rather
    than from fresh weights, so a long drill run survives a reboot or a dropped mount the way the
    fight runs do, and `total_steps` is the count across every chunk.
    """
    env = DRILLS[name](n_envs, seed=seed)
    saved = None if out is None else Path(out) / f"{name}.zip"
    if resume and saved is not None and saved.exists():
        model = MaskablePPO.load(saved, env=env, device="cpu")
    else:
        model = build_uhc_model(env, seed=seed, n_steps=128, batch_size=1024)
    started = time.monotonic()
    before = int(model.num_timesteps)
    model.learn(steps, reset_num_timesteps=False)
    elapsed = time.monotonic() - started
    # SB3 finishes whole rollouts, so the steps done can pass the steps asked for: the rate counts the steps done.
    done_steps = int(model.num_timesteps) - before
    score = held_out_score(model, name)
    row = {
        "drill": name,
        "steps": steps,
        "total_steps": int(model.num_timesteps),
        "held_out": round(score, 4),
        "passed": score >= PASS_RATE,
        "steps_done": done_steps,
        "steps_per_second": round(done_steps / max(elapsed, 1e-6), 1),
        "illegal_items": int(env.hands.illegal_items[0]),
        "illegal_weapons": int(env.hands.illegal_weapons[0]),
    }
    if out is not None:
        folder = Path(out)
        folder.mkdir(parents=True, exist_ok=True)
        model.save(folder / f"{name}.zip")
    env.close()
    return row


class DrillMix(VecEnv):
    """Every drill and a block of full fights side by side, so one network learns them all."""

    render_mode = None

    def __init__(self, per_drill: int = 16, fights: int = 32, seed: int = 7, world_cache: str | None = None):
        self.parts: list[UhcVecEnv] = [DRILLS[name](per_drill, seed=seed + 11 * k) for k, name in enumerate(DRILLS)]
        if fights > 0:
            pool = OpponentPool(fights, seed=seed + 101, max_ticks=2400)
            pool.set_mix(FIGHT_MIX)
            self.parts.append(UhcVecEnv(fights, pool, rules=UhcKitRules(), seed=seed + 103, world_cache=world_cache))
        sizes = [part.num_envs for part in self.parts]
        self.cuts = np.cumsum(sizes)[:-1]
        super().__init__(sum(sizes), self.parts[0].observation_space, self.parts[0].action_space)

    def reset(self) -> np.ndarray:
        return np.concatenate([part.reset() for part in self.parts])

    def step_async(self, actions: np.ndarray) -> None:
        for part, chunk in zip(self.parts, np.split(np.asarray(actions), self.cuts)):
            part.step_async(chunk)

    def step_wait(self):
        rows = [part.step_wait() for part in self.parts]
        infos: list[dict] = []
        for row in rows:
            infos += list(row[3])
        return (
            np.concatenate([row[0] for row in rows]),
            np.concatenate([row[1] for row in rows]),
            np.concatenate([row[2] for row in rows]),
            infos,
        )

    def action_masks(self) -> np.ndarray:
        return np.concatenate([part.action_masks() for part in self.parts])

    def close(self) -> None:
        for part in self.parts:
            part.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        result = getattr(self, method_name)(*method_args, **method_kwargs)
        if method_name == "action_masks":
            return list(result)
        return [result] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def has_attr(self, attr_name):
        return hasattr(self, attr_name)


def missing_report(model, rounds: int = 64, n: int = 16) -> dict:
    """Play the network with the full kit and with each item or piece of gear left out."""
    rows = {"full kit": network_missing(model, None, rounds, n)}
    for missing in every_missing_choice():
        rows[str(missing)] = network_missing(model, missing, rounds, n)
    return rows


def _with_ladder(fn):
    """Hold the UHC rungs in `opponents.SCRIPTED` for the length of a call and take them out after.

    `uhc_opponents.unregister` exists for exactly this and its docstring names the test that
    catches the leak. Both training entry points registered the rungs and never removed them, so
    every later arena in the process held opponents that need `sim.uhc_hands`, and a plain
    simulator raises on them. The suite found it as `test_world_sight` failing only when it ran
    after a training test, which is the worst kind of failure to chase: it passes on its own.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        register_ladder()
        try:
            return fn(*args, **kwargs)
        finally:
            unregister_ladder()

    return wrapper


@_with_ladder
def train_mix(
    steps: int, per_drill: int = 16, fights: int = 32, seed: int = 7, out: str | None = None,
    world_cache: str | None = None, wide: float = 1.0,
) -> dict:
    """Train one network on all drills and fights, then report each drill and the missing item test."""
    env = DrillMix(per_drill, fights, seed, world_cache)
    model = build_uhc_model(env, seed=seed, n_steps=64, batch_size=2048, wide=wide)
    started = time.monotonic()
    model.learn(steps)
    elapsed = time.monotonic() - started
    row = {
        "seed": seed,
        "steps": steps,
        "steps_done": int(model.num_timesteps),
        "steps_per_second": round(int(model.num_timesteps) / max(elapsed, 1e-6), 1),
        "wide": wide,
        "parameters": sum(p.numel() for p in model.policy.parameters()),
        "held_out": {name: round(held_out_score(model, name), 4) for name in DRILLS},
    }
    row["passed"] = all(score >= PASS_RATE for score in row["held_out"].values())
    if out is not None:
        folder = Path(out)
        folder.mkdir(parents=True, exist_ok=True)
        model.save(folder / "mix.zip")
    row["missing"] = missing_report(model)
    env.close()
    return row


def _expert_paths(text: str | None) -> dict | None:
    """Turn a name=path,name=path argument into the mapping the environment wants."""
    if not text:
        return None
    out = {}
    for part in text.split(","):
        name, _, path = part.partition("=")
        if not name or not path:
            raise ValueError(f"expected name=path in --experts, got {part!r}")
        out[name.strip()] = os.path.expanduser(path.strip())
    return out


def print_event(event: str, steps: int, **fields) -> None:
    """Print 1 json line for a watcher event, which is how a fight run reports."""
    print(json.dumps({"event": event, "steps": int(steps), **fields}), flush=True)


def recent_actions(model) -> np.ndarray:
    """Return the actions of the latest rollout, shaped (decisions, arenas, heads)."""
    return np.rint(model.rollout_buffer.actions).astype(np.int64)


def save_farm_state(folder: Path, state: dict) -> None:
    """Write the watcher state beside the checkpoint, so a resumed run keeps its window and its hold."""
    path = folder / FARM_STATE
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state))
    os.replace(temporary, path)


def load_farm_state(*folders) -> dict | None:
    """Return the saved watcher state from the first of these folders that has one."""
    for folder in folders:
        if folder is None:
            continue
        path = Path(folder) / FARM_STATE
        if path.exists():
            return json.loads(path.read_text())
    return None


def save_run(folder: Path, model, watcher: "FightWatcher") -> None:
    """Write the resume checkpoint and the watcher state, and refresh the published copy.

    `fight.zip` is written whatever the watcher found, so a reboot costs 1 chunk rather than
    the run. `published.zip` is only refreshed while publishing is open.
    """
    model.save(folder / FIGHT_MODEL)
    save_farm_state(folder, watcher.watch.state)
    if not watcher.held:
        shutil.copyfile(folder / FIGHT_MODEL, folder / PUBLISHED_MODEL)


class FightWatcher:
    """The farming watcher of a UHC fight run, wired the way a campaign role wires it.

    The ledger of every arena is drained into the open window after each rollout. At every
    checkpoint the window is closed, compared with the window before it and read next to the
    actions of the last rollout. A flag replays the suspected loop on fresh arenas beside a bot
    that does nothing, and a confirmed farm holds publishing for the rest of the run while
    training goes on. A watcher that breaks holds publishing too, since a run nobody is
    watching is a run nobody should publish. No reward is ever changed from here.
    """

    def __init__(
        self,
        folder: Path,
        env,
        mix: dict[str, float],
        settings: WatchSettings | None = None,
        world_cache: str | None = None,
        make_env: Callable | None = None,
    ):
        self.watch = FarmWatch(folder, FIGHT_ROLE, print_event, settings)
        self.env = env
        self.make_env = make_env or replay_fights(mix, max_ticks=env.max_ticks, world_cache=world_cache)
        self.context = ["fight", " ".join(f"{name}={weight}" for name, weight in sorted(mix.items()))]
        self.error = ""

    @property
    def held(self) -> bool:
        """Return whether this run may not publish its network."""
        return self.watch.confirmed or bool(self.error)

    def absorb(self) -> None:
        """Drain the episodes finished since the last rollout into the open window."""
        try:
            self.watch.absorb(self.env.farm_tally(), self.context)
        except Exception as error:
            self._broke(0, error)

    def check(self, steps: int, actions) -> dict | None:
        """Close the window, flag farming and investigate anything flagged."""
        try:
            return self.watch.check(steps, actions, self.make_env)
        except Exception as error:
            self._broke(steps, error)
            return None

    def _broke(self, steps: int, error: Exception) -> None:
        if not self.error:
            print_event("farm watch failed, publishing held", steps, error=repr(error))
        self.error = repr(error)

    def summary(self) -> dict:
        """Return what a checkpoint line and the final row show about farming."""
        return {
            **self.watch.summary(),
            "publishing": "held" if self.held else "open",
            "watch_error": self.error,
        }


class TorchSnapshot:
    """A detached copy of the fighter, playable as a league opponent.

    Why this exists at all. The axe line has had self play since the beginning: `train.py` adds
    `NumpyPolicy.from_sb3(self.model)` to its pool every 250 thousand steps, and `LEAGUE` carries a weight
    of 2.0 to 4.0 in every one of its mixes. The UHC line has never had any. `UHC_FIGHT_MIX` has no league
    entry and this module has never taken a snapshot, so the UHC fighter has only ever fought fixed
    scripts. That caps it at the strongest script in its mix, which is exactly the shape of its results: it
    beats the mineflayer fighter 100 per cent of the time, beats everything else in the mix between 67 and
    100, and loses every round to SynthSarcasm's network, which is stronger than anything it trains on.

    Why it could not simply reuse the axe mechanism. `NumpyPolicy.from_sb3` walks only
    `mlp_extractor.policy_net`, so on the UHC network it would silently drop the shared, body and world
    branches and hand back a snapshot that loads cleanly and plays wrong. The same note is in
    `uhc_experts.torch_actor`, which is why experts there stay torch policies. So a snapshot stays torch
    too, and the pool only ever asks a snapshot for `.act(obs, masks, rng)`.

    The copy is taken through a file rather than by reference. A snapshot that shares weights with the
    live model is not a past version of anything, it is the fighter playing itself as it is right now,
    which teaches nothing and would look like self play in every log.
    """

    def __init__(self, model, folder: Path | None = None) -> None:
        from sb3_contrib import MaskablePPO

        handle, path = tempfile.mkstemp(prefix="uhc-snap-", suffix=".zip", dir=folder)
        os.close(handle)
        try:
            model.save(path)
            self.model = MaskablePPO.load(path, device="cpu")
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def act(self, obs: np.ndarray, masks: np.ndarray, rng) -> np.ndarray:
        """Sample, not argmax, so a league opponent is not a single fixed line of play."""
        action, _ = self.model.predict(obs, action_masks=masks, deterministic=False)
        return np.asarray(action)


class LedgerDrain(BaseCallback):
    """Drain the ledger of the arenas into the open window at the end of every rollout."""

    def __init__(self, watcher: FightWatcher):
        super().__init__()
        self.watcher = watcher

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        self.watcher.absorb()


@_with_ladder
def train_fight(
    steps: int, n_envs: int = 32, seed: int = 7, out: str | None = None, world_cache: str | None = None,
    resume: str | None = None, save_every: int = 1_000_000, wide: float = 1.0,
    watch_settings: WatchSettings | None = None, base=None,
    env_factory: Callable | None = None, make_replay: Callable | None = None,
    contact: bool = False,
    scripts: bool = False,
    experts: dict | None = None,
    reward=None,
    mix: dict[str, float] | None = None,
    league: float = 0.0,
    kit_rules=None,
    device: str | None = "auto",
    act_device: str | None = None,
    lr: float | None = None,
    n_epochs: int | None = None,
) -> dict:
    """Train in full UHC rounds with random kits, resumable, checkpointed and watched for farming.

    `device` is where the PPO update runs ("auto": the GPU when torch sees one) and `act_device` where the rollouts
    are acted (None: the same device). The 12 heads go through the fused masked distribution (uhc_net).

    A fighter good enough to beat the strongest opponent needs far more decisions than 1 sitting,
    and the axe line took 1,264 million of them. So this loads an earlier model when resume names
    one, keeps its step count, and writes a checkpoint every save_every decisions, which means a
    machine that reboots or a mount that drops costs 1 chunk rather than the whole run.

    Every rollout drains the per arena ledger into the open window of the farming watcher, and
    every checkpoint closes that window, so a shaping term being farmed shows up within 1
    checkpoint rather than hours later. `fight.zip` stays the resume checkpoint in every case.
    `published.zip` is the copy a release may take, and it stops being refreshed once a farm is
    confirmed, while training carries on to the end of the budget.

    `env_factory` and `make_replay` build the arenas of the run and the arenas a suspected loop
    is replayed on. The tests pass their own to plant a term and to keep rounds short.
    """
    folder = Path(out) if out is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    rows = None if folder is None else folder / FIGHT_ROWS
    chosen = dict(mix or FIGHT_MIX)
    if league > 0.0:
        # Self play, which this line has never had. The weight is the share of rounds played against a
        # past version rather than a script, on the same scale as every other entry in the mix.
        chosen[LEAGUE] = league
    if env_factory is None:
        env = fight_env(n_envs, chosen, seed=seed, world_cache=world_cache, base=base,
                        rules=kit_rules or UhcKitRules(), rows=rows,
                        uhc_reward=UHC_CONTACT if contact else None,
                        scripts=scripts, experts=experts, reward=reward)
    else:
        env = env_factory(n_envs, seed, rows)
    farm_folder = folder if folder is not None else Path(tempfile.mkdtemp(prefix="uhc-farm-"))
    if folder is None:
        print_event("farm reports go to a temporary folder", 0, folder=str(farm_folder / "farm"))
    watcher = FightWatcher(farm_folder, env, FIGHT_MIX, watch_settings, world_cache, make_replay)
    if resume:
        model = load_uhc_model(resume, env=env, device=device, act_device=act_device)
        watcher.watch.restore(load_farm_state(folder, Path(resume).parent))
        print(json.dumps({
            "resumed": str(resume), "steps_so_far": int(model.num_timesteps),
            "farm": watcher.summary()["confirmed"],
        }), flush=True)
    else:
        model = build_uhc_model(env, seed=seed, wide=wide, device=device, act_device=act_device)
    print(json.dumps({"learner": str(model.device), "acting": str(model.act_device or model.device)}), flush=True)
    if lr is not None or n_epochs is not None:
        # Fine tuning a trained fighter at the default 3e-4 lost 10 to 35 points on
        # matchups outside the changed mix within 100 to 300 K steps, 5e-5 kept them
        if lr is not None:
            model.learning_rate = float(lr)
            model._setup_lr_schedule()
        if n_epochs is not None:
            model.n_epochs = int(n_epochs)
        print(json.dumps({"learning_rate": float(model.learning_rate), "n_epochs": int(model.n_epochs)}), flush=True)
    # (anchor.py): anchored fine tuning, off unless UHC_ANCHOR is set
    from .anchor import from_env as _anchor_from_env

    anchor = _anchor_from_env(model)
    if league > 0.0:
        # Seed the league with the fighter as it starts, or the first chunk is not self play at all.
        # `_act_league` falls back to `swinger` for any arena whose snapshot index is -1, so with an empty
        # league the seat quietly plays a weak script while the rows still label it "league". That was
        # measured: 123 of the first 1536 fights were marked league before a single snapshot existed.
        env.pool.add_snapshot(TorchSnapshot(model, folder))
        print(json.dumps({"league": len(env.pool.snapshots), "at": int(model.num_timesteps),
                          "seeded": True}), flush=True)
    callback = LedgerDrain(watcher)
    started = time.monotonic()
    first_step = int(model.num_timesteps)
    done = 0
    while done < steps:
        chunk = min(save_every, steps - done)
        model.learn(chunk, reset_num_timesteps=False, callback=callback)
        done += chunk
        at = int(model.num_timesteps)
        if league > 0.0:
            # One snapshot a chunk, which at the default save_every is every million steps. The axe line
            # takes one every 250 thousand, and this is deliberately slower: a UHC snapshot is a torch
            # policy that runs a forward pass for its arenas every decision, where the axe line's is a
            # numpy policy, so they cost more to keep and more to play.
            env.pool.add_snapshot(TorchSnapshot(model, folder))
            print(json.dumps({"league": len(env.pool.snapshots), "at": at}), flush=True)
        watcher.check(at, recent_actions(model))
        env.flush_rows()
        if folder is not None:
            save_run(folder, model, watcher)
        print(json.dumps({
            "checkpoint": at, "this_run": done,
            "win_rate": round(env.win_rate(), 4),
            # SB3 finishes whole rollouts, so count the steps done rather than the steps asked for
            "steps_per_second": round((at - first_step) / max(time.monotonic() - started, 1e-6), 1),
            "fights": env.fights,
            "farm": watcher.summary(),
            **({"anchor": anchor.report()} if anchor is not None else {}),
        }), flush=True)
    elapsed = time.monotonic() - started
    row = {
        "steps": steps,
        "steps_done": int(model.num_timesteps) - first_step,
        "total_steps": int(model.num_timesteps),
        "win_rate": round(env.win_rate(), 4),
        "steps_per_second": round((int(model.num_timesteps) - first_step) / max(elapsed, 1e-6), 1),
        "illegal_items": int(env.hands.illegal_items[0]),
        "illegal_weapons": int(env.hands.illegal_weapons[0]),
        "fights": env.fights,
        "farm": watcher.summary(),
    }
    if folder is not None:
        save_run(folder, model, watcher)
    env.close()
    return row


def _focus_mix(text: str | None) -> dict[str, float] | None:
    """Return the fight mix with some weights replaced, or None when nothing was asked for.

    Names are checked against the mix rather than added to it, because a typo that silently creates a
    new opponent name would train against nothing at all and read as a mix that simply never fired.
    """
    if not text:
        return None
    mix = dict(FIGHT_MIX)
    for part in text.split(","):
        name, _, weight = part.partition("=")
        name = name.strip()
        if not name or not weight:
            raise ValueError(f"expected name=weight in --focus, got {part!r}")
        if name not in mix and name not in OPEN_SOURCE_BOTS and name not in UHC_SCRIPTED:
            # the open source bots and the UHC scripts outside the mix may be added (synth on --flat
            # ground, tower_archer), anything else is a typo
            raise ValueError(f"{name!r} is not in the fight mix, which holds {sorted(mix)}")
        mix[name] = float(weight)
    return mix


def _tier_rules(tier: bool):
    """Return uhc.TIER_KIT_RULES for --tier-kit, or None for the usual random kits."""
    if not tier:
        return None
    from .uhc import TIER_KIT_RULES

    return TIER_KIT_RULES


def _flat_base(flat: bool):
    """Return uhc.flat_world() for --flat, or None for the usual generated world."""
    if not flat:
        return None
    from .uhc import flat_world

    return flat_world()


def _reward_override(args):
    """Return a repriced shared reward, or None when every price was left alone.

    Why these 4 and not a general override. The ledger of a trained fighter, read over 125 rounds
    against the scripted mineflayer fighter, pays 0.048 a round for winning, 0.792 for strafing near
    the other body, 1.168 for holding the shield up and 1.839 for the damage it chips off. So the
    outcome is about 1 per cent of the signal, and these are the terms that decide whether finishing
    is worth more than standing close and blocking.
    """
    from .env import RewardConfig

    picked = {
        name: getattr(args, name.replace("-", "_"))
        for name in ("win", "strafe", "shield_block", "timeout_cost")
    }
    picked = {name: value for name, value in picked.items() if value is not None}
    if not picked:
        return None
    return RewardConfig(**picked)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drill", default=None, help="a drill name or all")
    parser.add_argument("--fight", action="store_true")
    parser.add_argument("--mix", action="store_true", help="one network on every drill and fights")
    parser.add_argument("--per-drill", type=int, default=16)
    parser.add_argument("--fights", type=int, default=32)
    parser.add_argument("--missing", default=None, help="run the missing item test on a saved network")
    parser.add_argument("--steps", type=int, default=600_000)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="auto", help="where the PPO update of --fight runs: auto, cuda or cpu")
    parser.add_argument("--act-device", default=None, help="where --fight acts its rollouts, default the same device")
    parser.add_argument("--resume", default=None, help="a fight.zip to continue from, keeping its step count")
    parser.add_argument("--save-every", type=int, default=1_000_000, help="checkpoint this often")
    parser.add_argument("--experts", default=None,
                        help="fill expert slots, as name=path pairs separated by commas")
    parser.add_argument("--scripts", action="store_true",
                        help="hand the item head to the scripted survival moves when one triggers")
    parser.add_argument("--contact", action="store_true",
                        help="the contact reward terms, which pay for closing the ground and for pointing at the other player")
    parser.add_argument("--wide", type=float, default=1.0, help="scale every hidden layer, so --wide 3 is about 9 times the weights")
    # Repricing the shared reward. The ledger of a trained fighter pays 0.048 a round for winning
    # against 0.792 for strafing near the other body and 1.168 for holding the shield, so these are
    # the 3 numbers an A on finishing has to be able to move. Left alone they are the shipped prices.
    parser.add_argument("--win", type=float, default=None, help="what a won round pays, 2.0 by default")
    parser.add_argument("--strafe", type=float, default=None, help="what strafing near the enemy pays a decision")
    parser.add_argument("--shield-block", type=float, default=None, help="what a blocked hit pays")
    parser.add_argument("--timeout-cost", type=float, default=None, help="what a round nobody wins costs")
    # Weighting the opponents the fighter is worst against. `UHC_FIGHT_MIX` gives `pvp_basic` a weight of
    # 1.0 out of about 16, so roughly 6 per cent of rounds, and it is the opponent the fighter does worst
    # against by a wide margin: 39.8 per cent of decided rounds through the melee slot against 100.0 for
    # the mineflayer fighter, 92.6 for `pvp_sweat` and 88.6 for the strafer, over 2 seeds at 125 rounds a
    # case. His goal asks for a floor, beat any scripted fighter we make, and four separate hand written
    # rules each lifted some opponents while dropping others and never moved that floor. A floor that no
    # fixed rule reaches is a training weight question, and this is the knob for it.
    parser.add_argument(
        "--focus",
        default=None,
        help="reweight opponents in the fight mix, as name=weight pairs separated by commas",
    )
    # Self play. Off by default, because every run before this one trained without it and turning it on
    # silently would make those runs and this one incomparable.
    parser.add_argument(
        "--league",
        type=float,
        default=0.0,
        help="weight of past versions of the fighter in the mix, 0 for none",
    )
    # When it fights SynthSarcasm the ground is flat. The copy of its network only knows a
    # flat floor, so a run with synth in --focus trains every round on uhc.flat_world()
    parser.add_argument("--flat", action="store_true", help="train every round on uhc.flat_world(), flat ground")
    # the tier test UHC kit (uhc.TIER_KIT_RULES), fixed counts and a crossbow, instead of random kits
    parser.add_argument("--tier-kit", action="store_true", help="deal uhc.TIER_KIT_RULES, the tier test UHC kit")
    parser.add_argument("--lr", type=float, default=None, help="learning rate for this run (saved models keep 3e-4 otherwise)")
    parser.add_argument("--n-epochs", type=int, default=None, help="PPO epochs per rollout for this run")
    parser.add_argument("--out", default=None)
    parser.add_argument("--world-cache", default=None)
    args = parser.parse_args()
    limit_threads(args.threads)
    if args.missing is not None:
        print(json.dumps(missing_report(MaskablePPO.load(args.missing, device="cpu"))), flush=True)
    if args.mix:
        print(json.dumps(train_mix(args.steps, args.per_drill, args.fights, args.seed, args.out, args.world_cache, args.wide)), flush=True)
    if args.fight:
        print(json.dumps(train_fight(args.steps, args.envs, args.seed, args.out, args.world_cache,
                                     args.resume, args.save_every, args.wide,
                                     contact=args.contact, scripts=args.scripts,
                                     experts=_expert_paths(args.experts),
                                     reward=_reward_override(args),
                                     mix=_focus_mix(args.focus),
                                     league=args.league,
                                     base=_flat_base(args.flat),
                                     kit_rules=_tier_rules(args.tier_kit),
                                     device=args.device, act_device=args.act_device,
                                     lr=args.lr, n_epochs=args.n_epochs)), flush=True)
    if args.drill is not None:
        names = list(DRILLS) if args.drill == "all" else args.drill.split(",")
        for name in names:
            print(json.dumps(train_drill(name, args.steps, args.envs, args.seed, args.out)), flush=True)


if __name__ == "__main__":
    main()
