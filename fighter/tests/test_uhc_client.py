"""The live client and the contract it reports against, checked across the 2 languages.

The failure these tests exist to stop. The client is JavaScript and the input builder is Python, so a field
renamed on one side and forgotten on the other does not break anything loudly. It falls back to a default on a
real server, and the fighter looks a little worse for a reason nobody can see. So the field names are compared
as sets, and a report from a fake client is required to build all 247 inputs with nothing falling back.

These need node, which is how the client runs anyway. They skip when it is missing rather than fail, because
the Python side has to stay testable on a machine with no node on it.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fighter.live_obs import OPTIONAL, REQUIRED, LiveObs

BRIDGE = Path(__file__).resolve().parents[2] / "bridge"
CLIENT = BRIDGE / "uhc.js"
STUB = BRIDGE / "uhc_stub.js"
node = pytest.mark.skipif(shutil.which("node") is None, reason="the live client needs node")


def run_node(script: str) -> str:
    out = subprocess.run(
        ["node", "-e", script], cwd=str(BRIDGE.parent), capture_output=True, text=True, timeout=120
    )
    if out.returncode != 0:
        raise AssertionError(f"node failed\n{out.stderr[-2000:]}")
    return out.stdout


@pytest.fixture(scope="module")
def report():
    if shutil.which("node") is None:
        pytest.skip("the live client needs node")
    out = subprocess.run(
        ["node", str(STUB), "--ticks", "40"], cwd=str(BRIDGE.parent),
        capture_output=True, text=True, timeout=120,
    )
    if out.returncode != 0:
        raise AssertionError(f"the stub client failed\n{out.stderr[-2000:]}")
    return json.loads(out.stdout)


@node
def test_the_client_and_the_contract_name_the_same_fields():
    """One set, 2 languages. This is the test that catches a rename."""
    listed = set(json.loads(run_node(
        f"const c = require({str(CLIENT)!r}); console.log(JSON.stringify(c.CONTRACT))"
    )))
    wanted = set(REQUIRED) | set(OPTIONAL)
    assert sorted(wanted - listed) == [], "the client does not report these"
    assert sorted(listed - wanted) == [], "the client reports fields the contract does not name"


@node
def test_a_client_report_builds_every_input(report):
    """The real check. A report from a client, straight into the input builder, nothing falling back."""
    live = LiveObs(world_seed=0, world_size=128)
    try:
        live.new_round()
        out = live.observe(report)
        assert out["missing"] == [], f"the client is not reporting {out['missing']}"
        assert len(out["obs"]) == 247
        assert np.isfinite(out["obs"]).all(), "an input came out as nan or inf"
        assert (out["obs"] != 0).sum() > 40, "most inputs are zero, so the report is probably empty"
    finally:
        live.close()


@node
def test_every_head_still_has_a_legal_choice(report):
    """A head with nothing legal cannot be sampled from, so a live round would die on the first decision."""
    live = LiveObs(world_seed=0, world_size=128)
    try:
        live.new_round()
        masks = live.observe(report)["masks"]
        edges = np.cumsum(live.interface.nvec)[:-1]
        for head, block in enumerate(np.split(masks, edges)):
            assert block.any(), f"head {head} has no legal choice"
    finally:
        live.close()


@node
def test_the_report_carries_the_things_a_fight_puts_in_it(report):
    """A report that is structurally complete but always empty would pass the tests above."""
    assert report["self_items"], "the kit never reached the report"
    assert report["block_changes"], "a block was placed next to the stub and it was not reported"
    assert report["arrows"], "an arrow was fired at the stub and it was not reported"
    assert len(report["self_last_action"]) == 11, "the last action is the 11 shared heads"
    assert len(report["self_weapon_left"]) == 2, "the simulator keeps 2 weapon durabilities, sword then axe"
    assert len(report["self_armor_left"]) == 4
    assert report["self_pos"] != report["enemy_pos"]
