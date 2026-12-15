"""The UHC fighter's brain on a real server, one decision per line.

    python uhc_policy.py --model <fight.zip> [--experts <folder>] [--no-scripts]

It reads one JSON line per decision on stdin, {"id": 7, "state": {...}}, and writes
{"id": 7, "action": [12 numbers]} on stdout. A round boundary is {"id": 7, "round": "new"}, which
must be sent at every spawn. The first line it writes is {"hello": {...}} once the network is
loaded, and it carries the rate, the contract and the names of the fields a client has to send.

Why this is shaped differently from `agents_policy.py`. That one receives the inputs, already
built by `bridge/fighter.js` in JavaScript, so there are 2 implementations of the same
observation and nothing holds them together. For 247 inputs that is not a risk worth taking: a
single wrong input is indistinguishable from a bad network. So the client here reports only what
it can see, as plain numbers, and `fighter.live_obs` builds the inputs with the simulator's own
feature code. `tests/test_live_obs.py` is the proof that the 2 paths agree, tick for tick.

The 2 things a client must get right, both of which are in the hello line.

  Send every tick, in order, and send the round boundary. The block inputs come from the body's
  seen block memory, which is history, and the sight sampler advances on every look. A skipped
  decision is a slow drift in those inputs rather than an error, so the reply carries `ticks` and
  the bench is expected to check it against the server's own count.

  Report the world by seed and size, not by volume. The live arena loads the same world the
  server runs, so terrain agrees by construction, and only the blocks players changed are sent.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_WORLD_SIZE = 128


def reply(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


class UhcPlayer:
    """One saved UHC fighter, served through the interface it trained with."""

    def __init__(self, model, experts=None, scripts=True, deterministic=True,
                 world_seed=0, world_size=DEFAULT_WORLD_SIZE, world_cache=None, flat=False):
        from fighter import constants as C
        from fighter.live_obs import OPTIONAL, REQUIRED, LiveObs
        from fighter.uhc import _interface, uhc_nvec
        from fighter.uhc_experts import torch_actor
        from fighter.uhc_obs import total_dim

        slots = dict(experts) if experts else None
        self.bridge = LiveObs(
            world_seed=world_seed,
            world_size=world_size,
            world_cache=world_cache,
            interface=_interface(scripts, slots),
            flat=flat,
        )
        self.actor = torch_actor(str(model), deterministic=deterministic)
        self.inputs = total_dim()
        self.heads = [int(v) for v in uhc_nvec()]
        self.rate = C.TICKS_PER_SECOND // C.TICKS_PER_DECISION
        self.name = Path(model).parent.parent.name + "/" + Path(model).stem
        self.required = list(REQUIRED)
        self.optional = list(OPTIONAL)
        self.scripts = bool(scripts)
        self.slots = sorted(slots) if slots else []

    def new_round(self) -> None:
        self.bridge.new_round()

    def act(self, state):
        """Return the action, and the optional fields this client did not send."""
        out = self.bridge.observe(state)
        action = self.actor(out["obs"][None, :], out["masks"][None, :])
        return [int(v) for v in list(action)[0]], out["missing"]


def expert_paths(spec):
    """Return the slot name to source mapping for an --experts value, or None if there is none.

    3 forms. A folder, whose .zip files fill the slots they are named after. The word `scripted`,
    which fills the melee slot with the hand written controller and takes no drill behind it. Or a
    comma separated list of slot=source pairs, where a source may itself be the word `scripted`.
    """
    if not spec:
        return None
    if spec == "scripted":
        return {"melee": "scripted"}
    if "=" in spec:
        out = {}
        for pair in spec.split(","):
            name, _, source = pair.partition("=")
            out[name.strip()] = source.strip()
        return out
    folder = Path(spec)
    if not folder.is_dir():
        raise FileNotFoundError(f"no experts folder at {folder}")
    found = {path.stem: str(path) for path in sorted(folder.glob("*.zip"))}
    if not found:
        raise FileNotFoundError(f"no saved experts in {folder}")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a saved UHC fight network")
    ap.add_argument("--experts", help="a folder of saved slot networks, the word scripted, or slot=source pairs")
    ap.add_argument("--no-scripts", action="store_true", help="without the scripted survival layer")
    ap.add_argument("--sample", action="store_true", help="sample actions instead of taking the most likely")
    ap.add_argument("--world-seed", type=int, default=0, help="the seed of the world the server runs")
    ap.add_argument("--world-size", type=int, default=DEFAULT_WORLD_SIZE, help="its size in blocks")
    ap.add_argument("--world-cache", help="where the generated world is cached")
    ap.add_argument("--flat", action="store_true",
                    help="the server runs superflat, so build the arena flat instead of from the seed")
    args = ap.parse_args()

    import os

    if "PYTHONPATH" not in os.environ:
        sys.path.insert(0, str(ROOT / "fighter" / "src"))

    try:
        player = UhcPlayer(
            args.model,
            experts=expert_paths(args.experts),
            scripts=not args.no_scripts,
            deterministic=not args.sample,
            world_seed=args.world_seed,
            world_size=args.world_size,
            world_cache=args.world_cache,
            flat=args.flat,
        )
    except Exception as err:  # a missing file or a mismatched network, reported rather than raised
        reply({"error": f"could not load {args.model}: {err}"})
        return

    reply({"hello": {
        "name": player.name,
        "rate": player.rate,
        "inputs": player.inputs,
        "heads": player.heads,
        "scripts": player.scripts,
        "experts": player.slots,
        "world": {"seed": args.world_seed, "size": args.world_size, "flat": bool(args.flat)},
        "required": player.required,
        "optional": player.optional,
    }})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = {}
        try:
            msg = json.loads(line)
            if msg.get("round") == "new":
                player.new_round()
                reply({"id": msg.get("id"), "round": "new", "ticks": 0})
                continue
            action, missing = player.act(msg["state"])
            out = {"id": msg["id"], "action": action, "ticks": player.bridge.ticks_seen}
            if missing:
                out["missing"] = missing
            reply(out)
        except Exception as err:
            reply({"id": msg.get("id"), "error": str(err)})


if __name__ == "__main__":
    main()
