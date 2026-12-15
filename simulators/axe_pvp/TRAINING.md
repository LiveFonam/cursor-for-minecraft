# The training layer

This is the training layer on top of the combat simulator. The layer lives in `combatsim/training/`, and nothing in the `combatsim` package imports it. What the layer adds is what a learning agent needs beyond the physics: a reward for every step, the bookkeeping that works that reward out over a whole round, a split of each fight into an opening, a middle and an end, game plans called strategy letters, and a faster copy of the environment that gives the same numbers.

## How it sits on top of the physics

`combatsim.SimVecEnv` steps the arenas through `World`, turns the counters of each step into one info dictionary per arena and returns rewards that are always 0. `combatsim.training.SimVecEnv` is a subclass of it. It takes the same arguments plus two of its own, `weights` (a dictionary that overrides entries of the reward table) and `strategy` (a strategy letter, see below), and after every physics step it does four things, per arena and in this order:

1. It adds up the reward: `reward()` for the step's events, then the four trackers (`SpacingTracker`, `RoundTracker`, `TechniqueTracker`, `ExtraTracker`), summed in 64 bit floats and returned as 32 bit floats.
2. `FightPhases` follows the fight and writes its thirds into the info when a round ends.
3. With a strategy letter set, the letter's bonus is added, and its 4 inputs and its action masks for the next step are worked out.
4. When a round ends, the info also gets `TimeLimit.truncated`, which says whether the round was cut off by the clock (so a learner may still count on the value of the last state) or truly ended.

The trackers write what they work out into the info dictionaries too (the keys are listed below), so the numbers behind every reward can be read back. Observation slots 121 to 124, the last 4, stay 0 without a letter and hold the letter's inputs with one.

| file | what it holds |
|---|---|
| `combatsim/training/env.py` | `SimVecEnv` with the rewards, and `sim_env()`, which picks the plain or the fast environment |
| `combatsim/training/reward.py` | `WEIGHTS` (the reward table), `RESULT`, `reward()` and the four trackers |
| `combatsim/training/phases.py` | `FightPhases` and `summarize()` |
| `combatsim/training/strategies.py` | the letters (`FAMILIES`), their settings (`KNOBS`), `Variant`, and `StrategyRuntime` (inputs, masks and bonus) |
| `combatsim/training/fast.py` | `FastSimVecEnv`, the same reward math as arrays |
| `combatsim/training/fasttest.py` | the check that the fast environment equals the plain one |
| `combatsim/training/rewardtest.py` | the check that the rewards equal the recorded reference runs |

`uv run python -m combatsim.check` runs both checks after the physics ones, and `uv run python -m combatsim.check training.fasttest training.rewardtest` runs only them.

## The reward of a step

When a round ends, its result pays first (`RESULT`): a win +10, a loss -10, a draw 0, a timeout -2, and 0 for a round cut short by an opponent switch (aborted) or a distance cutoff. A timeout against an opponent that never comes to fight (scripted levels 0, 4 and 5: the punching bag, the archer and the runner) costs -6 in place of -2, since side 0 had to go and finish it.

Then every entry of `WEIGHTS` below pays its size times how often the thing happened in the step. A health point is half a heart. Entries marked per step pay every 100 ms the state holds, so at 20 decisions a second each step pays half as much and a second of the state earns the same at every rate. `weights={"dealt": 2.0}` doubles one entry for an environment and leaves the others as they are.

| entry | size | what it pays for |
|---|---|---|
| `dealt` | 1.0 | each health point of damage dealt to the enemy. Health the enemy won back pays nothing when it is taken again |
| `taken` | -1.0 | each health point lost |
| `hits` | 0.1 | each full charge swing that lands on the enemy, a blocked one included (spam clicks do not count) |
| `shield_breaks` | 2.0 | each time the axe disables the enemy's shield |
| `crits` | 0.5 | each critical hit |
| `whiffs` | -0.02 | each swing that hits nothing |
| `toggles` | -0.005 | each movement key flicked on or off, which looks jittery |
| `crosshair` | 0.002 | per step with the crosshair on the enemy |
| `arrow_hits` | 1.5 | each arrow that hits (a bow shot short of a full draw is left out) |
| `arrow_misses` | -1.0 | each arrow that misses |
| `idle_enemy` | -0.05 | per step while the enemy has stood still for 10 s or more and side 0 deals no damage |
| `finisher` | -0.2 | per step the built-in finisher (`finisher=True`) had to take over |
| `far_away` | -0.05 | per step after 6 s in a row spent more than 15 blocks from the opponent (`SpacingTracker`) |
| `loss_no_shield_break` | -4.0 | once, on a loss, when the enemy raised a shield and side 0 never disabled it (`RoundTracker`) |
| `loss_no_arrow_hit` | -4.0 | once, on a loss, when no arrow of side 0 hit |
| `loss_no_crit` | -2.0 | once, on a loss, when side 0 landed hits but never a critical one |
| `loss_margin` | -0.15 | once, on a loss, per health point the enemy still had |
| `early_load` | 3.0 | once a round, a crossbow load finished in the first 2 s (the players start 25 to 27 blocks apart, so the enemy is still far) (`TechniqueTracker`) |
| `shot_fired` | 0.0 | each aimed shot at the target. Off: the pay sits on hits and misses |
| `no_shot` | -2.0 | once, at the end of a round longer than 3 s without a single aimed shot (an aborted round excepted) |
| `aimed_shot` | 0.5 | each shot that left inside the target's width and height with no raised shield or pillar in its way (a bow shot short of a full draw excepted) |
| `loose_shot` | -0.5 | each shot 3 or more target widths or heights off |
| `hit_while_loading` | -0.5 | each hit taken while loading the crossbow or drawing the bow |
| `safe_load` | 0.3 | each crossbow load or full bow draw finished without a hit taken during it |
| `open_shot` | 0.5 | each aimed shot fired while the enemy can not block it: its shield disabled, off the ground, or busy loading or drawing |
| `wasted_shot` | -0.5 | each arrow that hit a raised shield |
| `sword_into_shield` | -0.3 | each sword hit that lands on a raised shield, where it does nothing |
| `sword_open` | 0.05 | each full charge sword hit on an enemy whose shield is down |
| `arrow_pickups` | 0.3 | each of the enemy's arrows picked up from the floor |
| `shield_idle` | -0.02 | per step with the shield up while nothing threatens. Charged only through a strategy letter's bonus, at a fixed 0.02, and letters with the `shield_free` rule skip it, so this entry itself changes nothing |
| `arrows_blocked` | 2.0 | each arrow blocked while closing in (at least 1 block nearer than at the last paid block) or within 6 blocks |
| `enemy_healed` | -1.0 | each health point the enemy wins back, as the healer of level 8 does |
| `chaser_timeout` | 0.0 | extra, on a timeout against zombie apex or Gad (the brute or the blocker under `switch_keys`) |
| `chaser_dealt` | 0.0 | extra, per health point dealt to those opponents |
| `engage` | 0.0 | per step from 3 s on while this round has seen no damage dealt by side 0 |
| `mob_ranged_dealt` | 0.0 | extra, per health point an arrow deals to a melee mob |
| `mob_space_dealt` | 0.0 | extra, per health point dealt to a melee mob within 3 s of standing 5 blocks or more from it |
| `switch_keys` | 0.0 | a switch: at 1 the five extra terms above key on the brute and the blocker in place of the zombies, and a timeout against them counts as a real end of the round |

The five extra terms (`EXTRA_TERMS`) are all 0 by default and turn on through `weights`. `reward.TIMEOUT_CHARGE`, -16, is the `chaser_timeout` size meant for `switch_keys` at 1: with the -2 of the timeout itself, running the clock out against the brute or the blocker then costs 18, a loss plus its usual loss terms.

## The trackers

| tracker | what it follows | what it adds to the info |
|---|---|---|
| `SpacingTracker` | each arena's streak of steps more than 15 blocks from the opponent, and charges `far_away` past 6 s | nothing |
| `RoundTracker` | the round's shield breaks, arrow hits, hits, critical hits and whether the enemy ever raised a shield, and charges the four loss terms on a loss | `loss_reasons` on a loss, with `no_shield_break`, `no_arrow_hit` and `no_crit` |
| `TechniqueTracker` | the technique rules: the early load, the right weapon for the enemy's shield, loads and draws in progress, the shots, blocked arrows and how much of the threatened time the shield was up | every step: `early_load`, `sword_into_shield`, `right_weapon_hits`, `axe_open`, `sword_open`, `break_push`, `ranged_hits`, `aimed_shot`, `loose_shot`, `range_shots`, `open_shot`, `shield_idle`, `paid_blocks`, `resolved_shots`, `hit_while_loading`, `safe_load`, `resolved_loads`. When a round ends: `round_shots`, `round_early`, `round_shield_share` |
| `ExtraTracker` | the time into the round, the damage dealt so far and the time since side 0 last stood 5 blocks or more from a melee mob, for the extra terms | nothing |

The shot terms (`aimed_shot`, `loose_shot`, `range_shots`, `open_shot`, `no_shot`, `shot_fired`) read the physics' own `shot_aim` info value, which a shot of side 0 gets at the tick its arrow leaves: how far it left from the point where the arrow would meet the target, sideways in target widths, up or down in degrees and up or down in target heights, then 1 when the target's raised shield or a pillar stands in the way, else 0. A shot is aimed under 1 width and 1 height with nothing in the way, and loose at 3 widths or 3 heights or more. Only a crossbow shot or a fully drawn bow shot is paid, `range_shots` counts the paid ones from 6 blocks or more, and `no_shot` charges a round that had none.

A few of those keys in plain words: `right_weapon_hits` counts shield breaks with the axe plus sword hits on an open enemy, `break_push` is an arrow hit within 1 s of breaking the enemy's shield (the arrow pushes them out of reach of their reply), `ranged_hits` are arrow hits from more than 6 blocks, `paid_blocks` the blocked arrows that `arrows_blocked` paid for, `resolved_shots` and `resolved_loads` the distance band (3 blocks wide) of each shot or load with its outcome, and `round_shield_share` the share of the threatened time the shield was up (None below 0.5 s of threat).

## Fight phases

`FightPhases` decides who wins each part of a fight. A plan can win the first exchanges and fade later, which means it belongs at the start of a fight with another one taking over. From the first damage either way to the end of the round, the fight is cut into thirds by time, and when the round ends `info["phase_net"]` holds the net damage of each third, `[opening, middle, end]`, as damage dealt minus damage taken by side 0 in health points. The approach before the first damage is left out.

The second measure, `info["melee_dist"]`, starts at the first melee hit by either side (an axe or a sword, or a mob, landed or blocked, never an arrow) and holds the mean distance between the two fighters in each third of the rest of the round. Spacing that drifts out late, or a fighter stuck in the other's face, shows up there. Both are None for a round that was cut short, `phase_net` is None for a round without damage, and `melee_dist` for one with fewer than 3 steps after the first melee hit. `phases.summarize()` turns a list of finished rounds into one line: the mean net damage and the share won per third, how often the round went the other way from the opening, and the mean distance per third. The phases pay nothing, they are only there to be read.

## Strategy letters and variants

A strategy letter (a family) is a game plan: the extra things the agent earns bonus points for, and hard rules it can not break. The rules work through the action masks (`env.action_masks()`, one True per allowed choice), so a policy that samples only allowed choices never even picks a forbidden action. A variant is a letter with a number and its own settings, made with `Variant("J1")`, and `strategy=Variant("J1")` (or `env.set_strategy(...)`) puts it on an environment. Every letter also gets the whole reward table above, and since each letter is paid for different things on purpose, letters are compared by wins, never by reward totals.

| letter | name | the plan | bonus on top of the reward table | rules |
|---|---|---|---|---|
| Z | All-rounder | no fixed plan | none | none |
| A | Auto crit | shield up, keep jumping and clicking, so the first click after their axe breaks the shield lands as a critical hit | `auto_hits` 3, `auto_crits` 4, `my_blocks` 0.3, `crits` 0.5, `shield_vs_axe` 0.01 a step | `shield_free` |
| B | Sword runner | no shield, sword out, strafe, sprint hits with W taps, jump critical hits | `crits` 1, `combo_hits` 0.5, `whiff_punish` 1 | `no_shield`, `no_axe` |
| C | Shield then sword | play A until the first shield break on either side, then B for good | A's bonuses, then B's | A's, then B's |
| D | Momentum breaker | sprint jump in from about 5 blocks, break the shield just after the peak, jump reset their reply, sword and crit | `shield_breaks` 3, `punish_dealt` 0.6, `jump_resets` 0.5, `crits` 0.5 | none |
| E | Corner crit | back into a corner and jump crit over and over | `crits` 1.5, `corner` 0.01 a step within 2.5 blocks of a corner | none |
| F | Spacer | hover around 4.5 blocks, make them swing at air, punish the miss | `whiff_punish` 2.5, `spacing` 0.01 a step at 3.3 to 4.8 blocks, `taken` -0.3 | none |
| G | Three block disabler | break the shield from full reach, back out, punish with the sword in the 5 s window | `shield_breaks` 2, `punish_dealt` 1, `too_close` -0.005 a step under 2.2 blocks | none |
| H | Backstabber | get around their shield and hit their back | `back_hits` 2, `crits` 0.5 | none |
| I | Crossbow combo | load early, land a melee hit, then shoot right after so the arrow sends them flying | `arrow_combos` 4, `arrow_hits` 1.5, `arrow_misses` -1 | none |
| J | Switch hitter | axe while their shield is up, sword the moment it is down, back to the axe when it comes back | `right_weapon_hits` 0.3, `sword_into_shield` -0.5, `shield_breaks` 2, `punish_dealt` 0.6 | none |
| K | Break and push | break the shield and shoot at once, so the arrow pushes them out of reach of their reply | `break_push` 5, `shield_breaks` 2, `early_load` 1, `arrow_hits` 1 | none |
| L | Sharpshooter | load early and land arrows from range, then the melee letter of its `then` setting once the arrows are gone | `ranged_hits` 3, `arrow_hits` 1, `arrow_misses` -0.5, `early_load` 2 | none |
| W | Wall shooter | load behind a pillar out of their sight, step out to shoot, step back, then the `then` letter once the arrows are gone | `cover_loads` 0.5, `cover_hits` 1, `arrow_hits` 1, `arrow_misses` -0.5 | none |
| Y | Aim drill | practice: crossbow only, no melee, reload whenever it is empty, shoot a lot | `arrow_hits` 3, `range_shots` 1, `aimed_shot` 0.5 | `crossbow_only`, `no_melee`, `auto_reload`, `aim_wait` 6 |
| X | Block drill | practice: learn to block arrows, axe or sword only, no swings | `arrows_blocked` 1, `arrow_hit_me` -1.5, `shield_up` -0.02 a step | `no_melee`, `no_ranged`, `no_opening` |
| M | Mix | several letters at once (by default A, B, D, E, F, G, H and I) | every included letter's bonuses, the larger size where two share a term | none, so letters can not block each other |

The bonus terms are counts the physics already reports in the info (`auto_hits` are hits landed within 4 ticks of side 0's own shield being disabled, `punish_dealt` damage dealt while the enemy's shield is disabled, `whiff_punish` hits that answer an enemy swing at air, `combo_hits`, `jump_resets`, `back_hits`, `arrow_combos`, `my_blocks`, `arrow_hit_me`, `shield_up`) or that the trackers add (`right_weapon_hits`, `break_push`, `ranged_hits`, `range_shots`, `aimed_shot`). `cover_loads` pays a crossbow load finished behind cover once its arrow leaves from out of cover as an aimed shot, and takes it back when that arrow misses. `cover_hits` pays an arrow hit within 1.5 s of leaving cover, once per exit.

The rules: `shield_free` skips the `shield_idle` cost, `no_shield` masks the use button unless a bow or crossbow is in hand, `no_axe` masks the axe, `no_melee` masks the attack, `no_ranged` masks the crossbow and the bow, `crossbow_only` allows only the crossbow, `auto_reload` makes it load whenever it is empty and has arrows, `aim_wait` allows no shot for that many steps after a load, and `no_opening` drops the opening load. Every letter also has these masks: no jumping before its `jump_after` step, the 4 fine turn steps only beyond 9 blocks, no swing with a bow or crossbow in hand (it would be a weak fist hit), the bow keeps `arrow_reserve` arrows back for the crossbow combo, and the opening: in the first 2 s, while the enemy is more than 6 blocks away, hold the crossbow and load it. With `MCSIM_HOLD_FIRE=1` a loaded crossbow gets no fresh press and a drawn bow stays drawn while the target holds a raised shield toward side 0 (off by default).

A variant's settings (`KNOBS`), each passed as `Variant("J1", knobs={...})`, and its bonus sizes, as `Variant("J1", bonus={...})`:

| setting | default | what it does |
|---|---|---|
| `jump_after` | 0 | steps into the round before it may jump |
| `rush` | 0 | steps at the start of the round where closing in pays 0.02 per block closed |
| `patience` | 0 | if the enemy never came within 5 blocks by this step, fall back to `fallback` (0 means never) |
| `fallback` | Z | the letter it falls back to |
| `then` | J | for L and W, the melee letter played once the arrows are gone |
| `arrow_reserve` | 1 | arrows the bow may not use, kept for the crossbow combo |
| `aggression` | 1.0 | multiplies the pay for damage dealt (adds `aggression - 1` times `dealt`) |
| `caution` | 1.0 | multiplies the cost of damage taken (adds `caution - 1` times `taken` as a cost) |

The 4 inputs a letter writes into the last 4 observation slots: which part of the plan it is in (0, or 1 after C's shield break, after L and W run out of arrows, or after a fallback), the time since that switch on the 60 s scale, 1 while the rush lasts, and 1 once jumping is allowed. `Variant.describe()` prints a variant's plan and changed settings in one line.

## The fast environment

`FastSimVecEnv` (fast.py) is the same environment with the per arena Python of the step, the reward function, the four trackers, the fight phases and the building of the info dictionaries, replaced by array math over all arenas at once. Every formula is the one of reward.py and phases.py, applied in the same order with the same 64 bit operations, so the 32 bit rewards and every info value come out equal bit for bit, with the same keys in the same order. fasttest.py proves it: it steps both with the same seeded random actions against every opponent (the 11 scripted levels, every mob, a Python opponent), on obstacles, on a flat floor, with every kit, with a letter and with the extra terms on, and compares the observations, rewards, done flags, masks, every info value and the world's positions, health and counters at every step.

Time per step for 256 arenas against the shield fighter, measured in one run on the same machine (best of 3 runs of 300 steps, random actions with the axe or the sword):

| environment | ms per step |
|---|---|
| `combatsim.SimVecEnv`, the physics alone, rewards always 0 | 6.3 |
| `combatsim.training.SimVecEnv`, with the rewards | 8.1 |
| `combatsim.training.FastSimVecEnv`, with the same rewards | 6.7 |

The rewards cost 1.8 ms a step in the plain environment and 0.4 ms in the fast one, so the fast one is about 17% faster overall. A strategy letter still runs per arena in Python in both, so with a letter the gap is the same in ms but smaller in share.

`sim_env(**kwargs)` returns the plain environment, `sim_env(fast=True, **kwargs)` the fast one, and with `fast` left out the environment variable `MCSIM_SIM_FAST=1` picks the fast one.

## How to train with it

The example below trains a small linear policy with a plain policy gradient in NumPy, so it runs with nothing else installed: 64 arenas against the shield fighter in the fast environment, with letter J1 (Switch hitter), sampling only the choices the masks allow. Rounds last at most 150 steps (15 s). It runs in a few seconds and prints the mean reward per step and the rounds that ended after each update. A real run would use a stronger method such as PPO (Proximal Policy Optimization) from a library, through a small adapter that gives the environment the interface of vectorised environments that library expects. That adapter is not part of this package.

```python
import numpy as np

from combatsim.constants import ACTION_DIMS
from combatsim.training import Variant, sim_env

env = sim_env(fast=True, arenas=64, opponent="scripted", level=3, max_steps=150, strategy=Variant("J1"), seed=0)
obs = env.reset()
rng = np.random.default_rng(0)
edges = np.concatenate([[0], np.cumsum(ACTION_DIMS)])
W = np.zeros((obs.shape[1] + 1, edges[-1]))  # one row per input plus a bias, one column per choice of every action number


def act(obs, masks):
    """One action per arena among the allowed choices, with the gradient of its log probability."""
    x = np.hstack([np.clip(obs, -5, 5), np.ones((len(obs), 1))])
    logits = x @ W
    grad = np.zeros_like(logits)
    actions = []
    for k in range(len(ACTION_DIMS)):
        a, b = edges[k], edges[k + 1]
        z = np.where(masks[:, a:b], logits[:, a:b], -1e9)
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        choice = (p.cumsum(axis=1) > rng.random((len(p), 1))).argmax(axis=1)
        grad[:, a:b] = -p
        grad[np.arange(len(p)), a + choice] += 1.0
        actions.append(choice)
    return np.stack(actions, axis=1), x, grad


for update in range(8):
    steps, results = [], []
    for _ in range(64):
        actions, x, grad = act(obs, env.action_masks())
        obs, rewards, dones, infos = env.step(actions)
        steps.append((x, grad, rewards, dones))
        results += [infos[i]["result"] for i in np.flatnonzero(dones)]
    # discounted returns, cut where a round ended, then one step along the policy gradient
    ret = np.zeros(env.num_envs)
    returns = []
    for x, grad, rewards, dones in reversed(steps):
        ret = rewards + 0.99 * ret * (1 - dones)
        returns.append(ret)
    returns = np.array(returns[::-1])
    adv = (returns - returns.mean()) / (returns.std() + 1e-8)
    for (x, grad, rewards, dones), a in zip(steps, adv):
        W += 0.01 * x.T @ (grad * a[:, None]) / (len(steps) * env.num_envs)
    mean = np.mean([s[2] for s in steps])
    print(f"update {update}: mean reward per step {mean:+.3f}, {len(results)} rounds ended, {results.count('win')} won")
```

The info dictionaries carry everything above, so the same loop can log why rounds were lost (`loss_reasons`), how the fight went (`phase_net`, `melee_dist`) or how often each technique happened. `env.set_opponent("scripted", level=10)` switches every arena to another opponent between updates, and `weights=` and `strategy=` change what is paid for.

## What stays out

The scripted person (level 9) aims here with the plain aim error and does not lead a moving target. Observation slots 111 to 114, which hold lead aiming inputs, stay 0. rewardtest.py checks 8 recorded reference runs, 4 of them shooting at a target standing still and at the blocker.

The learned policies and the code that manages a pool of variants are not part of this package. The 2 line `hold_fire()` check reads the target's shield from observation slots 25 and 29 for the hold fire rule.
