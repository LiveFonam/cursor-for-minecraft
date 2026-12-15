"""Runs every check of the package, each in its own process with no MCSIM_ variable set.

    uv run python -m combatsim.check            all of them (about 4 minutes)
    uv run python -m combatsim.check selftest   only the ones named

The checks that compare the Python probe scripts with their JavaScript copies need node on the PATH and are skipped
without it. None of them needs a Minecraft server.
"""

import os
import subprocess
import sys
import time

CHECKS = ("selftest", "fixtest", "kittest", "fairtest", "terraintest", "probetest", "probepvptest", "terrainprobetest",
          "uhctest", "uhctest_enchant", "uhctest_items",
          # the training layer (TRAINING.md): the fast environment against the plain one, and the rewards
          # against the recorded reference runs
          "training.fasttest", "training.rewardtest")


def main(argv=None):
    names = list(argv if argv is not None else sys.argv[1:]) or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        print(f"no check named {', '.join(unknown)}, the checks are {', '.join(CHECKS)}")
        return 2
    env = {k: v for k, v in os.environ.items() if not k.startswith("MCSIM_")}
    failed = []
    for name in names:
        start = time.time()
        out = subprocess.run([sys.executable, "-m", f"combatsim.{name}"], env=env, capture_output=True, text=True)
        took = time.time() - start
        ok = out.returncode == 0
        print(f"{'pass' if ok else 'FAIL'}  {name}  ({took:.0f} s)")
        if not ok:
            failed.append(name)
            print(out.stdout[-4000:])
            print(out.stderr[-4000:])
    print(f"{len(names) - len(failed)} of {len(names)} checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
