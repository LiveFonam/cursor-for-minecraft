"""Runs the best aggressive weights for one fight, one JSON line per decision each way."""

import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from brain.brain import BestBrain  # noqa: E402

SCREEN = HERE.parent / "aggressive_neurons" / "neuron_screen.py"


def decide(brain, row, key=0):
    raw, masks = brain.prepare(row, key)
    x = brain.scaled(raw)
    action = brain.net.top(x, masks)[0]
    return x[0], raw[0], masks[0], [int(v) for v in action]


class Feed:
    """A one-way, never blocking line to the display process. A frame that does not fit is dropped."""

    def __init__(self, weights, port):
        self.sock, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.proc = subprocess.Popen(
            [sys.executable, str(SCREEN), "--weights", str(weights), "--port", str(port), "--feed-fd", str(theirs.fileno())],
            stdin=subprocess.DEVNULL, stdout=sys.stderr, pass_fds=(theirs.fileno(),))
        theirs.close()

    def send(self, x, raw, mask, action):
        try:
            self.sock.send(x.tobytes() + raw.tobytes() + mask.tobytes() + np.asarray(action, dtype=np.int8).tobytes())
        except OSError:
            pass


def serve(brain, lines, write, feed=None):
    for line in lines:
        line = line.strip()
        if not line:
            continue
        msg = {}
        try:
            msg = json.loads(line)
            if msg.get("new_round"):
                brain.new_round()
                continue
            x, raw, mask, action = decide(brain, msg["obs"])
        except Exception as err:
            write({"id": msg.get("id"), "error": str(err)})
            continue
        write({"id": msg["id"], "action": action})
        if feed is not None:
            feed.send(x, raw, mask, action)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args()
    out = sys.stdout
    sys.stdout = sys.stderr

    def write(msg):
        out.write(json.dumps(msg, separators=(",", ":")) + "\n")
        out.flush()

    try:
        brain = BestBrain(args.weights, seed=int.from_bytes(os.urandom(4), "little"))
    except Exception as err:
        write({"error": f"could not load the weights: {err}"})
        return
    feed = None
    if args.port:
        try:
            feed = Feed(args.weights, args.port)
        except Exception as err:
            print(f"no display: {err}", file=sys.stderr)
    write({"hello": {"inputs": brain.dim, "mask": brain.mask_size}})
    serve(brain, sys.stdin, write, feed)


if __name__ == "__main__":
    main()
