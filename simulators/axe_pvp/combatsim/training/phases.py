"""Fight phases: who wins the opening, the middle and the end of a fight.

A strategy can win the first exchanges and fade later. That does not make it bad, it means it belongs at the start
of a fight, with another one taking over (the deployment phase). So every round's fight, from the first damage
either way to the end of the round, is cut into thirds by time, and each third gets its net damage: dealt minus
taken, from the agent's side, in health points. The approach before the first damage is left out.

FightPhases.step adds info["phase_net"] = [opening, middle, end] when a round ends (None for a round with no damage at
all, or one cut short).

Distance after the first melee hit: from the first hit with a melee weapon by either side (an axe or sword, or a zombie,
landed or blocked, never a bow or crossbow) to the end of the round, cut into thirds the same way, with the mean
distance between the two fighters in each, in info["melee_dist"]. Spacing that drifts out late, or a fighter stuck in
the other's face, shows up here.
"""

import numpy as np

PHASES = ("opening", "middle", "end")


class FightPhases:
    def __init__(self):
        self.rounds = {}

    def reset(self):
        self.rounds.clear()

    def step(self, key, info):
        r = self.rounds.setdefault(key, {"net": [], "dist": []})
        dealt, taken = float(info.get("dealt", 0)), float(info.get("taken", 0))
        if r["net"] or dealt or taken:
            r["net"].append(dealt - taken)
        # our landed swings (never with a bow or crossbow in hand, the masks forbid it) or the enemy's melee hits
        if r["dist"] or info.get("hits", 0) > 0 or info.get("enemy_hits", 0) > 0:
            r["dist"].append(float(info.get("dist", 0)))
        if not info.get("result"):
            return
        info["phase_net"] = info["melee_dist"] = None
        if info["result"] not in ("aborted", "cutoff"):
            if r["net"]:
                info["phase_net"] = [round(float(t.sum()), 2) for t in np.array_split(np.asarray(r["net"]), 3)]
            if len(r["dist"]) >= 3:
                info["melee_dist"] = [round(float(t.mean()), 2) for t in np.array_split(np.asarray(r["dist"]), 3)]
        self.rounds.pop(key, None)


def summarize(rounds):
    """rounds: [(phase_net, result, melee_dist)]. One line: mean net damage and share won per third, how often the
    round went the other way from the opening (won the opening and lost, lost it and won), and the mean distance
    per third after the first melee hit."""
    dists = np.array([m for _, _, m in rounds if m]) if any(m for _, _, m in rounds) else None
    rounds = [(p, r) for p, r, _ in rounds if p]
    if not rounds:
        return ""
    nets = np.array([p for p, _ in rounds])
    parts = [f"{name} {nets[:, k].mean():+.1f} (won {np.mean(nets[:, k] > 0):.0%})" for k, name in enumerate(PHASES)]
    won_open = nets[:, 0] > 0
    lost_open = nets[:, 0] < 0
    win = np.array([r == "win" for _, r in rounds])
    loss = np.array([r == "loss" for _, r in rounds])
    parts.append(f"won opening, lost round {np.mean(won_open & loss):.0%}")
    parts.append(f"lost opening, won round {np.mean(lost_open & win):.0%}")
    if dists is not None:
        parts.append("distance after the first melee hit " + " / ".join(f"{d:.2f}" for d in dists.mean(axis=0)))
    return " | ".join(parts) + f" ({len(rounds)} fights)"
