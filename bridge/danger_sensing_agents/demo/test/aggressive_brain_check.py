"""Checks the best aggressive weights against stored outputs on seeded rows."""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXPECTED = HERE / "aggressive_brain_expected.json"
WEIGHTS = ROOT / "weights" / "best_aggressive_1v1_demo" / "policy.npz"
SEED, ROUNDS, STEPS = 20, 15, 40


def make_row(r, step):
    row = [0.0] * 126
    dist = r.uniform(0.2, 20.0)
    coin = lambda p=0.5: 1.0 if r.random() < p else 0.0
    row[0], row[1] = r.uniform(-1, 1), r.uniform(-1, 1)
    row[2], row[3] = min(dist / 8, 2), min(max(dist - 0.3, 0) / 4, 2)
    row[4], row[5] = r.uniform(-1, 1), coin(0.4)
    for i in range(6, 12):
        row[i] = r.uniform(-3, 3) * r.random()
    row[12], row[13] = coin(0.7), coin(0.7)
    row[14], row[15] = r.random(), r.random()
    row[16], row[17] = min(1.0, r.uniform(0, 1.4)), r.random()
    row[r.choice((18, 19, 101, 106))] = 1.0
    enemy = r.choice((20, 21, 105, 108, None))
    if enemy is not None:
        row[enemy] = 1.0
    row[22] = coin(0.3)
    row[23] = row[22] * coin()
    row[24] = r.random() * coin(0.2)
    row[25] = coin(0.35)
    row[26] = row[25] * coin(0.7)
    row[27] = r.random() * coin(0.2)
    row[28], row[29] = r.uniform(-1, 1), r.uniform(-1, 1)
    row[30] = coin()
    for i in range(31, 37):
        row[i] = r.random()
    row[37], row[38], row[39] = r.uniform(-1.5, 1.5), r.uniform(-1.5, 1.5), r.random()
    row[40] = coin()
    row[41] = min(1.0, step / 600)
    row[42], row[43] = r.choice((0, 1, -1)), r.choice((0, 1, -1))
    row[44], row[45] = coin(), coin()
    row[46], row[47], row[48] = r.uniform(-1, 1), r.choice((0, 0.5, 1)), coin(0.3)
    for i in range(49, 98):
        row[i] = r.choice((0, 0, 0, 0, 0, 0, 1, -1))
    row[98], row[99], row[100] = r.random(), r.uniform(-1, 1), r.uniform(-1, 1)
    row[102] = coin(0.4)
    row[103] = r.random() * coin(0.3)
    row[104] = r.randint(0, 6) / 6
    row[107] = r.random() * coin(0.3)
    row[109] = coin(0.3)
    row[110] = min(dist / 32, 1.5)
    row[111], row[112] = r.uniform(-2, 2), r.uniform(-2, 2)
    row[113], row[114] = r.random(), r.uniform(0, 2)
    for i in (115, 116, 117, 120):
        row[i] = coin()
    row[118], row[119] = r.uniform(-1, 1), r.uniform(-1, 1)
    return row


def fights(seed, rounds, steps):
    r = random.Random(seed)
    for _ in range(rounds):
        yield [make_row(r, step) for step in range(steps)]


def outputs(brain, decide, seed=SEED, rounds=ROUNDS, steps=STEPS):
    out = []
    for fight in fights(seed, rounds, steps):
        brain.new_round()
        for row in fight:
            out.extend(decide(brain, row))
    return out


def main():
    sys.path.insert(0, str(HERE.parent / "aggressive_fighter"))
    from brain.brain import BestBrain
    from serve_brain import decide

    brain = BestBrain(WEIGHTS)
    brain.set_blocker_top_choice(True)
    got = outputs(brain, lambda b, row: decide(b, row)[3])
    want = json.loads(EXPECTED.read_text())["actions"]
    if got != want:
        at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        sys.exit(f"outputs differ at value {at} of {len(want)}")
    print(f"ok {len(want) // 11}")


if __name__ == "__main__":
    main()
