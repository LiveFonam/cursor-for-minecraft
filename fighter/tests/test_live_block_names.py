"""Live block names. The live client used to report blocks with its own numeric codes, which were
not the simulator's ids, so a player's cobblestone pillar arrived as stone and the anti tower scripts never
fired live, water arrived as dirt and lava as a solid block. These pin the name mapping and replay the
situation from a recorded live round: the player pillared 6 up, 24 blocks away, and the bot never reacted."""

import os

import numpy as np
import pytest

from fighter.live_obs import LiveObs, live_block_id, state_from_sim
from fighter.world import blocks as B


def test_names_map_to_simulator_ids():
    assert live_block_id("cobblestone") == B.BLOCK_ID["cobblestone"]
    assert live_block_id("minecraft:oak_planks") == B.BLOCK_ID["oak_planks"]
    assert live_block_id("water") == B.BLOCK_ID["water"]
    assert live_block_id("lava") == B.BLOCK_ID["lava"]
    assert live_block_id("cobweb") == B.BLOCK_ID["cobweb"]
    assert live_block_id("air") == 0
    assert live_block_id("some_new_block", solid=True) == B.STONE
    assert live_block_id("some_new_plant", solid=False) == 0


def _pillar_round(monkeypatch):
    from fighter import uhc_scripts

    monkeypatch.setattr(uhc_scripts, "ANTI_TOWER", True)
    live = LiveObs(world_size=128, flat=True)
    sim = live.sim
    floor = 65.0  # feet on the drill floor, whose top block is at y 64
    # the bot on the floor, the player 24 blocks away on a 6 block cobblestone pillar, as in the replay
    sim.pos[0, 0] = [60.5, floor, 60.5]
    sim.pos[0, 1] = [84.5, floor + 6, 60.5]
    sim.on_ground[0] = True
    state = state_from_sim(sim, seat=0, arena=0)
    state["block_changes"] = [[84, 65 + k, 60, "cobblestone", 1] for k in range(6)]
    state["self_has_bow"] = True
    state["self_ammo"] = 10
    live.observe(state)
    return live, uhc_scripts


def test_pillar_sent_by_name_reads_as_built(monkeypatch):
    live, uhc_scripts = _pillar_round(monkeypatch)
    assert live.sim.world.block(84, 70, 60, arena=0) == B.BLOCK_ID["cobblestone"]
    assert bool(uhc_scripts._on_placed_block(live.sim, 1)[0])
    assert bool(uhc_scripts._they_tower(live.sim, 0)[0])


def test_old_numeric_code_was_the_bug(monkeypatch):
    """The old code 1 is stone, which the anti tower check rightly treats as terrain."""
    assert 1 == B.STONE
    assert B.STONE not in (B.BLOCK_ID["cobblestone"], B.BLOCK_ID["oak_planks"])
