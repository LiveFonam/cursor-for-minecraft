"""Build the UHC network's inputs for a live client, from what that client can see.

The design decision, and why it is not the one the axe demo made. That demo builds its 126 inputs
a second time in JavaScript, in `bridge/fighter.js`, so there are 2 implementations of the same
observation and nothing holds them together. Doing that again for 247 inputs would mean porting
the shared combat block, the 63 body inputs and the 54 world inputs, including the crop fans and
the intercept angles, and then hoping the copy agrees with the original. A single wrong input is
indistinguishable from a bad network, which is the worst kind of bug to carry into a live bench.

So this goes the other way. The client reports only what it can see, as plain numbers, and the
observation is built by the simulator's own feature code after those numbers are written into a
single arena simulator. There is one implementation of the 247 inputs, the live path and the
training path share it, and `test_live_obs.py` proves the agreement by taking a state out of a
real simulator, passing it through here, and requiring the result to match that simulator's own
observation exactly.

What the client has to report is listed in `REQUIRED` and `OPTIONAL` below. Every one of them is
something a player can see on their screen or in their inventory.
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np

from . import constants as C
from . import items as I
from .uhc import UhcKitRules, UhcVecEnv, uhc_sim_config
from .perception import NEVER
from .world.blocks import Y_MIN
from .uhc_obs import UHC_INTERFACE

# What the client must send every decision. A missing one is an error rather than a zero, because
# a silently zeroed input is the bug this module exists to avoid.
REQUIRED = (
    "self_pos", "self_yaw", "self_pitch", "self_vel", "self_on_ground", "self_health",
    "enemy_pos", "enemy_yaw", "enemy_pitch", "enemy_vel", "enemy_on_ground", "enemy_health",
    "tick",
)

# Sent when the client knows them. Each one defaults to the value a fresh round would hold, and
# `missing` in the result names the ones that fell back, so a bench can refuse to run on a client
# that is not reporting enough.
# The four groups the parity harness found missing, all of them client visible.
#
#   self_last_action   the 11 head action this player sent last decision, inputs 68 to 74
#   arrows             arrows in flight that are not ours, inputs 81 to 92
#   pickups            landed arrows within reach to collect, inputs 93 to 95
#   block_changes      blocks players have placed or broken, which feed the 26 world rays of
#                      inputs 96 to 127 and the seen block crop of inputs 193 to 246
#   cover              the solid cover standing in the arena, as boxes, which is what the sight
#                      rays stop against and what the crop reads as solid
#
# The blocks are reported as changes and not as a volume, which is the decision that made this
# tractable. The rays reach 8 blocks and the crop is 3, so a reported volume would be 17 cubed,
# nearly 5,000 ids every decision. Instead the live arena loads the same world the server is
# running, by seed and size, so terrain agrees by construction and only what players put there or
# took away has to be sent. In a real round that is a handful of entries.
#
# The cover is reported for the same reason and not for a different one. The arena's pillars are
# not part of the base world, they are drawn fresh for every arena and every round, so sharing the
# world seed does not share them. A client can see a 2 or 3 block column of cover in front of it,
# so it reports it, and the live path installs the same boxes the round is actually using.
# The posture, hands and event counters below were the second half of the gap, and they were
# found the same way the first half was. Every field of a live arena was diffed against the arena
# it was mirroring, tick by tick, under random legal play, rather than read out of the feature
# code and hoped over. 44 of 144 fields drifted, most of them physics bookkeeping no input ever
# reads, and these are the ones that reach the 247 numbers.
#
# Each is on a player own screen. Sneaking and sprinting are postures, and the sneak flag moves
# the eye by a third of a block, so missing it quietly bends every ray. The draw and load
# counters are the bow and crossbow animations. The last move is how fast the other player was
# seen to move. The hand fields are what is held, for how long, and whether the use key is down.
# The event counters are what a player knows without being told, when they last landed a hit,
# took one, broke a shield, saw a swing, whiffed, and how long their combo is.
#
# Those counters have to be reported and cannot be derived, because nothing steps combat here, so
# no event would ever reach them. The seen enemy health is the same thing, it is what the client
# has watched the other player hearts fall to.
OPTIONAL = (
    "self_last_action", "arrows", "pickups", "block_changes", "cover",
    "self_items", "enemy_items", "self_weapon", "enemy_weapon", "self_shield_ticks",
    "enemy_shield_ticks", "self_shield_disabled", "enemy_shield_disabled", "self_food",
    "self_saturation", "self_absorption", "self_fire", "enemy_fire", "self_in_water",
    "self_in_lava", "self_in_web", "self_fall_distance", "self_ammo", "enemy_ammo",
    "self_eyes_in_water",
    "self_regeneration", "self_absorption_time", "self_pearl_cooldown", "self_use_ticks",
    "self_armor_left", "enemy_armor_left", "self_has_shield", "enemy_has_shield",
    "self_has_bow", "enemy_has_bow", "self_attack_ticks", "enemy_attack_ticks",
    "self_hurt_timer", "enemy_hurt_timer", "blocks",
    "self_sneak", "enemy_sneak", "self_sprinting", "enemy_sprinting",
    "self_draw_ticks", "enemy_draw_ticks", "self_load_ticks", "enemy_load_ticks",
    "self_loaded", "enemy_loaded", "self_last_move", "enemy_last_move",
    "self_fall", "enemy_fall", "enemy_use_ticks",
    "self_pearl_in_flight", "enemy_pearl_in_flight", "self_rod_left", "enemy_rod_left",
    "self_hook_out", "enemy_hook_out", "self_hook_on_player", "enemy_hook_on_player",
    "self_held_item", "enemy_held_item", "self_held_since", "enemy_held_since",
    "self_use_held", "enemy_use_held", "self_weapon_left", "enemy_weapon_left",
    "self_crossbow", "enemy_crossbow", "self_use_prev",
    "self_since_hit", "self_since_hurt", "self_since_disabled", "self_since_enemy_swing",
    "self_since_whiff", "self_combo", "self_fresh_combo", "self_seen_enemy_health",
)


_AIR_NAMES = {"air", "cave_air", "void_air"}


def live_block_id(name: str, solid: bool = True) -> int:
    """The simulator's block id for a block the live client names.

    The client used to send its own numeric codes, which were not the simulator's ids: placed
    cobblestone arrived as stone, so a player's pillar never read as built and the anti tower
    scripts never fired live, water arrived as dirt and lava as a solid block. Names in the
    simulator's table map straight across, water and lava by family, anything else unknown is
    stone when solid and air when not."""
    from .world import blocks as B

    name = name.removeprefix("minecraft:")
    if name in _AIR_NAMES:
        return 0
    if name in B.BLOCK_ID:
        return int(B.BLOCK_ID[name])
    if "water" in name or name == "bubble_column":
        return int(B.BLOCK_ID["water"])
    if "lava" in name:
        return int(B.BLOCK_ID["lava"])
    return int(B.STONE) if solid else 0


class LiveObs:
    """A single arena simulator kept in step with a live client, used only to build inputs.

    It is not a prediction of the game. Nothing here steps physics. Every field the feature code
    reads is overwritten from the client's report before the inputs are built, so what comes out
    describes the live game and not a simulation of it.
    """

    def __init__(self, world_seed: int = 0, world_size: int = 128, world_cache: str | None = None,
                 interface=None, flat: bool = False):
        # The interface decides the inputs and the masks, so it has to be the one the fighter
        # trained with. A fighter trained with scripts and expert slots and then served through
        # the plain interface is a different fighter: its hand is free where training had it
        # narrowed, and the scripts that kept it alive never fire.
        self.interface = interface if interface is not None else UHC_INTERFACE
        # A flat server needs a flat arena. The world inputs are built from the body's seen blocks, so a
        # generated world behind a server running superflat is a disagreement in the 54 world inputs and the
        # 26 rays on every decision, and the fighter would be reading terrain that is not there.
        base = None
        if flat:
            from .uhc_drills import flat_base

            base = flat_base(world_size)
        self.flat = bool(flat)
        self.env = UhcVecEnv(
            1,
            base=base,
            rules=UhcKitRules(full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0),
            sim_config=uhc_sim_config(),
            seed=0,
            world_seed=world_seed,
            world_size=world_size,
            world_cache=world_cache,
        )
        self.sim = self.env.sim
        self.missing: list[str] = []
        # How many decisions this round has been shown, which is also how many times the sight
        # sampler has advanced. The bench compares it against the server's tick to catch a skip.
        self.ticks_seen = 0
        self.new_round()

    def new_round(self) -> None:
        """Start a round the way a client that just spawned does, with nothing remembered.

        This has to be called once per round and it must not build an observation, because the
        seen block memory is history and the sight sampler is jittered on a 4 phase counter that
        advances on every look. The live path and the training path agree input for input only
        while both have looked the same number of times from the same places, so the contract is
        one `observe` per tick, in order, and one `new_round` at the spawn. A skipped tick is not
        a crash, it is a slow drift in the block inputs, which is the harder failure to notice,
        so `ticks_seen` is kept and the bench can check it against the server's own tick.
        """
        self.sim.world.reset(np.ones(1, dtype=bool))
        self.ticks_seen = 0
        self.missing = []
        # The opponent view (view_delay.py, opt in through UHC_VIEW_*): the first report of a round fills its ring.
        self._fresh_round = True

    def close(self) -> None:
        self.env.close()

    def _need(self, state: dict, key: str):
        if key not in state:
            raise KeyError(f"the client did not report {key!r}, which every decision needs")
        return state[key]

    def _maybe(self, state: dict, key: str, default):
        if key in state:
            return state[key]
        if key not in self.missing:
            self.missing.append(key)
        return default

    def _seat(self, state: dict, seat: int, who: str) -> None:
        sim = self.sim
        sim.pos[0, seat] = np.asarray(self._need(state, f"{who}_pos"), dtype=float)
        sim.vel[0, seat] = np.asarray(self._need(state, f"{who}_vel"), dtype=float)
        sim.yaw[0, seat] = float(self._need(state, f"{who}_yaw"))
        sim.pitch[0, seat] = float(self._need(state, f"{who}_pitch"))
        sim.on_ground[0, seat] = bool(self._need(state, f"{who}_on_ground"))
        sim.hp[0, seat] = float(self._need(state, f"{who}_health"))

        combat = sim.combat
        sim.weapon[0, seat] = int(self._maybe(state, f"{who}_weapon", C.SWORD))
        sim.shield_ticks[0, seat] = int(self._maybe(state, f"{who}_shield_ticks", 0))
        sim.shield_disabled[0, seat] = int(self._maybe(state, f"{who}_shield_disabled", 0))
        sim.ammo[0, seat] = int(self._maybe(state, f"{who}_ammo", 0))
        sim.attack_ticks[0, seat] = float(self._maybe(state, f"{who}_attack_ticks", 0.0))
        sim.hurt_timer[0, seat] = int(self._maybe(state, f"{who}_hurt_timer", 0))
        combat.has_shield[0, seat] = bool(self._maybe(state, f"{who}_has_shield", True))
        combat.has_bow[0, seat] = bool(self._maybe(state, f"{who}_has_bow", True))
        combat.fire[0, seat] = int(self._maybe(state, f"{who}_fire", 0))

        items = self._maybe(state, f"{who}_items", None)
        sim.items.count[0, seat] = 0
        if items:
            for code, count in items.items():
                sim.items.count[0, seat, int(code)] = int(count)

        armor = self._maybe(state, f"{who}_armor_left", None)
        if armor is not None:
            combat.armor_left[0, seat] = np.asarray(armor, dtype=combat.armor_left.dtype)
            combat._refresh_armor(0, seat)

        left = self._maybe(state, f"{who}_weapon_left", None)
        if left is not None:
            combat.weapon_left[0, seat] = np.asarray(left, dtype=combat.weapon_left.dtype)

        # Posture. The eye height, the hitbox and every sight ray read the sneak flag.
        sim.body.sneak[0, seat] = bool(self._maybe(state, f"{who}_sneak", False))
        sim.sprinting[0, seat] = bool(self._maybe(state, f"{who}_sprinting", False))
        sim.body.last_move[0, seat] = np.asarray(
            self._maybe(state, f"{who}_last_move", (0.0, 0.0, 0.0)), dtype=float
        )
        sim.body.fall[0, seat] = float(self._maybe(state, f"{who}_fall", 0.0))

        # The ranged animations.
        sim.draw_ticks[0, seat] = float(self._maybe(state, f"{who}_draw_ticks", 0.0))
        sim.load_ticks[0, seat] = float(self._maybe(state, f"{who}_load_ticks", 0.0))
        sim.loaded[0, seat] = bool(self._maybe(state, f"{who}_loaded", False))

        # What is in the hand, and what it is doing.
        kit = sim.items
        kit.use_ticks[0, seat] = int(self._maybe(state, f"{who}_use_ticks", 0))
        kit.pearl_on[0, seat] = bool(self._maybe(state, f"{who}_pearl_in_flight", False))
        kit.rod_left[0, seat] = float(self._maybe(state, f"{who}_rod_left", I.ROD_DURABILITY))
        kit.hook_on[0, seat] = bool(self._maybe(state, f"{who}_hook_out", False))
        kit.hook_state[0, seat] = (
            I.HOOK_ON_PLAYER if self._maybe(state, f"{who}_hook_on_player", False) else 0
        )
        hands = self.env.hands
        hands.held[0, seat] = int(self._maybe(state, f"{who}_held_item", I.NO_ITEM))
        hands.since[0, seat] = int(self._maybe(state, f"{who}_held_since", 0))
        hands._last_input[0, seat] = (
            hands.held[0, seat] if self._maybe(state, f"{who}_use_held", False) else I.NO_ITEM
        )
        hands.crossbow[0, seat] = bool(self._maybe(state, f"{who}_crossbow", False))

    def _own_state(self, state: dict) -> None:
        """The fields only the player whose client this is can report about itself."""
        sim = self.sim
        combat = sim.combat
        combat.food[0, 0] = float(self._maybe(state, "self_food", 20.0))
        combat.saturation[0, 0] = float(self._maybe(state, "self_saturation", 5.0))
        combat.absorption[0, 0] = float(self._maybe(state, "self_absorption", 0.0))
        combat.in_water[0, 0] = bool(self._maybe(state, "self_in_water", False))
        # The screen going blue, which is its own input and not the same as standing in water.
        combat.eyes_in_water[0, 0] = bool(self._maybe(state, "self_eyes_in_water", False))
        combat.in_lava[0, 0] = bool(self._maybe(state, "self_in_lava", False))
        combat.in_web[0, 0] = bool(self._maybe(state, "self_in_web", False))
        combat.fall_distance[0, 0] = float(self._maybe(state, "self_fall_distance", 0.0))
        combat.effect_time[0, 0, I.REGENERATION] = int(self._maybe(state, "self_regeneration", 0))
        combat.effect_time[0, 0, I.ABSORPTION] = int(self._maybe(state, "self_absorption_time", 0))
        sim.items.pearl_cooldown[0, 0] = int(self._maybe(state, "self_pearl_cooldown", 0))
        sim.use_prev[0, 0] = bool(self._maybe(state, "self_use_prev", False))

        # What this player knows because it happened to them. Nothing steps combat here, so no
        # event would ever reach these counters and the client has to send them.
        memory = sim.perception
        memory.since_hit[0, 0] = int(self._maybe(state, "self_since_hit", NEVER))
        memory.since_hurt[0, 0] = int(self._maybe(state, "self_since_hurt", NEVER))
        memory.since_disabled[0, 0] = int(self._maybe(state, "self_since_disabled", NEVER))
        memory.since_enemy_swing[0, 0] = int(self._maybe(state, "self_since_enemy_swing", NEVER))
        memory.since_whiff[0, 0] = int(self._maybe(state, "self_since_whiff", NEVER))
        memory.combo[0, 0] = int(self._maybe(state, "self_combo", 0))
        memory.fresh_combo[0, 0] = bool(self._maybe(state, "self_fresh_combo", True))
        memory.enemy_health[0, 0] = float(
            self._maybe(state, "self_seen_enemy_health", C.MAX_HEALTH)
        )

    def _blocks(self, state: dict) -> None:
        """Apply the blocks players have changed, on top of the world we already share."""
        for key in ("blocks", "block_changes"):
            rows = self._maybe(state, key, None)
            if not rows or self.sim.world is None:
                continue
            for row in rows:
                x, y, z, block = row[:4]
                if isinstance(block, str):
                    block = live_block_id(block, bool(row[4]) if len(row) > 4 else True)
                self.sim.world.set(int(x), int(y), int(z), int(block), arena=0)

    def _cover(self, state: dict) -> None:
        """Install the cover the round is using, as the client reported seeing it."""
        boxes = self._maybe(state, "cover", None)
        if self.sim.pillars is None:
            return
        self.sim.pillars.set_boxes(0, [tuple(int(v) for v in row) for row in (boxes or [])])

    def _last_action(self, state: dict) -> None:
        """What this player sent last decision, which 7 of its own inputs are built from."""
        last = self._maybe(state, "self_last_action", None)
        if last is None:
            return
        self.sim.perception.last_action[0, 0] = np.asarray(last, dtype=np.int64)

    def _projectiles(self, state: dict) -> None:
        """Arrows in flight and landed arrows, as the client can see them."""
        sim = self.sim
        arrows = self._maybe(state, "arrows", None)
        sim.arrow_on[0] = False
        if arrows:
            for slot, row in enumerate(arrows[: sim.arrow_on.shape[1]]):
                sim.arrow_on[0, slot] = True
                sim.arrow_pos[0, slot] = np.asarray(row[:3], dtype=float)
                sim.arrow_vel[0, slot] = np.asarray(row[3:6], dtype=float)
                sim.arrow_owner[0, slot] = int(row[6])
        pickups = self._maybe(state, "pickups", None)
        sim.stuck_on[0] = False
        if pickups:
            for slot, row in enumerate(pickups[: sim.stuck_on.shape[1]]):
                sim.stuck_on[0, slot] = True
                sim.stuck_pos[0, slot] = np.asarray(row[:3], dtype=float)
                sim.stuck_age[0, slot] = int(row[3])
                sim.stuck_pickup[0, slot] = True

    def observe(self, state: dict) -> dict:
        """Return the 247 inputs, the masks and which optional fields had to fall back."""
        self.missing = []
        self.sim.ticks[0] = int(self._need(state, "tick"))
        self._seat(state, 0, "self")
        self._seat(state, 1, "enemy")
        self._own_state(state)
        self._last_action(state)
        self._projectiles(state)
        self._cover(state)
        self._blocks(state)
        self.sim.update_sight()
        self.ticks_seen += 1
        # (view_delay.py): with UHC_VIEW_* set the environment carries an opponent view. Each report is kept,
        # and the inputs, masks and scripts read the other player as reported k ticks ago, the fighter's own body as
        # reported now, exactly as the training environment does. With no view this is the old path.
        view = self.env.__dict__.get("opp_view")
        if view is not None:
            if getattr(self, "_fresh_round", True):
                view.start(np.array([0]))
            else:
                view.record()
        self._fresh_round = False
        with nullcontext() if view is None else view.seen():
            obs = np.clip(self.interface.observe(self.sim, 0, self.env.max_ticks), -5.0, 5.0)
            masks = self.interface.masks(self.sim, 0)
        return {"obs": obs[0], "masks": masks[0], "missing": list(self.missing)}


class SimClient:
    """The perfect client of the parity test, reporting from a simulator instead of a screen.

    Why it needs to exist at all. A single state cannot rebuild the block inputs, because those
    come from the body's seen block memory, which is the whole history of where it has looked, and
    the sight sampler is jittered on a 4 phase counter that advances on every look. So parity is a
    claim about a trajectory, not about a snapshot: fed the same ticks in the same order from the
    same spawn, the live path has to produce the same 247 numbers at every one of them.

    The one thing a state does not carry is what the world did while nobody placed anything. A UHC
    arena has fluids and fire running, so a water column next to the body drains on its own, and a
    client watching that sees the blocks change. This reports those, by diffing the arena it is
    reading against the last diff it took, which is why it holds state.
    """

    def __init__(self, sim, seat: int = 0, arena: int = 0):
        self.sim = sim
        self.seat = seat
        self.arena = arena
        self._last = sim.world.dump(arena) if sim.world is not None else None

    def state(self) -> dict:
        """Return the report for this tick, including the blocks that changed since the last one."""
        out = state_from_sim(self.sim, seat=self.seat, arena=self.arena)
        out["block_changes"] = self._changes()
        return out

    def _changes(self) -> list[list[int]]:
        if self.sim.world is None:
            return []
        now = self.sim.world.dump(self.arena)
        if self._last is None:
            self._last = now
            return []
        # A dump is indexed (x, z, y) with its y counted from the bottom of the world, so the
        # world height floor has to come back off before these are block coordinates. Reporting
        # the raw index instead puts every change 64 blocks up, which is a silent miss rather
        # than an error, and it cost an afternoon.
        rows = [
            [int(x), int(y) + Y_MIN, int(z), int(now[x, z, y])]
            for x, z, y in np.argwhere(now != self._last)
        ]
        self._last = now
        return rows


def cover_boxes(sim, arena: int = 0) -> list[list[int]]:
    """Return the cover of one arena as (x, z, w, d, h) rows, the shape the layout is drawn in."""
    if sim.pillars is None:
        return []
    low = sim.pillars.low[arena]
    high = sim.pillars.high[arena]
    rows = []
    for slot in np.flatnonzero(sim.pillars.on[arena]):
        x, _y, z = low[slot]
        hx, hy, hz = high[slot]
        rows.append([int(x), int(z), int(hx - x - 1), int(hz - z - 1), int(hy)])
    return rows


def state_from_sim(sim, seat: int = 0, arena: int = 0, blocks=None) -> dict:
    """Build the report a perfect client would send, from a simulator.

    This exists for the parity test. If the live path and the training path disagree, the
    disagreement shows up as a mismatch between what this produces and what the simulator's own
    observation says, which is a failing test rather than a mystery at the bench.
    """
    other = 1 - seat
    combat = sim.combat
    out = {
        "tick": int(sim.ticks[arena]),
        "self_pos": sim.pos[arena, seat].tolist(),
        "self_vel": sim.vel[arena, seat].tolist(),
        "self_yaw": float(sim.yaw[arena, seat]),
        "self_pitch": float(sim.pitch[arena, seat]),
        "self_on_ground": bool(sim.on_ground[arena, seat]),
        "self_health": float(sim.hp[arena, seat]),
        "enemy_pos": sim.pos[arena, other].tolist(),
        "enemy_vel": sim.vel[arena, other].tolist(),
        "enemy_yaw": float(sim.yaw[arena, other]),
        "enemy_pitch": float(sim.pitch[arena, other]),
        "enemy_on_ground": bool(sim.on_ground[arena, other]),
        "enemy_health": float(sim.hp[arena, other]),
        "self_food": float(combat.food[arena, seat]),
        "self_saturation": float(combat.saturation[arena, seat]),
        "self_absorption": float(combat.absorption[arena, seat]),
        "self_in_water": bool(combat.in_water[arena, seat]),
        "self_eyes_in_water": bool(combat.eyes_in_water[arena, seat]),
        "self_in_lava": bool(combat.in_lava[arena, seat]),
        "self_in_web": bool(combat.in_web[arena, seat]),
        "self_fall_distance": float(combat.fall_distance[arena, seat]),
        "self_regeneration": int(combat.effect_time[arena, seat, I.REGENERATION]),
        "self_absorption_time": int(combat.effect_time[arena, seat, I.ABSORPTION]),
        "self_pearl_cooldown": int(sim.items.pearl_cooldown[arena, seat]),
        "self_use_ticks": int(sim.items.use_ticks[arena, seat]),
        "blocks": blocks or [],
        "block_changes": [],
        "cover": cover_boxes(sim, arena),
        "self_last_action": sim.perception.last_action[arena, seat].tolist(),
        "arrows": [
            [*sim.arrow_pos[arena, slot].tolist(), *sim.arrow_vel[arena, slot].tolist(),
             int(sim.arrow_owner[arena, slot])]
            for slot in np.flatnonzero(sim.arrow_on[arena])
        ],
        "pickups": [
            [*sim.stuck_pos[arena, slot].tolist(), int(sim.stuck_age[arena, slot])]
            for slot in np.flatnonzero(sim.stuck_on[arena] & sim.stuck_pickup[arena])
        ],
    }
    memory = sim.perception
    out["self_use_prev"] = bool(sim.use_prev[arena, seat])
    out["self_since_hit"] = int(memory.since_hit[arena, seat])
    out["self_since_hurt"] = int(memory.since_hurt[arena, seat])
    out["self_since_disabled"] = int(memory.since_disabled[arena, seat])
    out["self_since_enemy_swing"] = int(memory.since_enemy_swing[arena, seat])
    out["self_since_whiff"] = int(memory.since_whiff[arena, seat])
    out["self_combo"] = int(memory.combo[arena, seat])
    out["self_fresh_combo"] = bool(memory.fresh_combo[arena, seat])
    out["self_seen_enemy_health"] = float(memory.enemy_health[arena, seat])
    hands = getattr(sim, "uhc_hands", None)
    for who, which in (("self", seat), ("enemy", other)):
        out[f"{who}_sneak"] = bool(sim.body.sneak[arena, which])
        out[f"{who}_sprinting"] = bool(sim.sprinting[arena, which])
        out[f"{who}_draw_ticks"] = float(sim.draw_ticks[arena, which])
        out[f"{who}_load_ticks"] = float(sim.load_ticks[arena, which])
        out[f"{who}_loaded"] = bool(sim.loaded[arena, which])
        out[f"{who}_last_move"] = sim.body.last_move[arena, which].tolist()
        out[f"{who}_fall"] = float(sim.body.fall[arena, which])
        out[f"{who}_use_ticks"] = int(sim.items.use_ticks[arena, which])
        out[f"{who}_pearl_in_flight"] = bool(sim.items.pearl_on[arena, which])
        out[f"{who}_rod_left"] = float(sim.items.rod_left[arena, which])
        out[f"{who}_hook_out"] = bool(sim.items.hook_on[arena, which])
        out[f"{who}_hook_on_player"] = bool(sim.items.hook_state[arena, which] == I.HOOK_ON_PLAYER)
        out[f"{who}_weapon_left"] = combat.weapon_left[arena, which].tolist()
        if hands is not None:
            out[f"{who}_held_item"] = int(hands.held[arena, which])
            out[f"{who}_held_since"] = int(hands.since[arena, which])
            out[f"{who}_use_held"] = bool(hands._last_input[arena, which] != I.NO_ITEM)
            out[f"{who}_crossbow"] = bool(hands.crossbow[arena, which])
        out[f"{who}_weapon"] = int(sim.weapon[arena, which])
        out[f"{who}_shield_ticks"] = int(sim.shield_ticks[arena, which])
        out[f"{who}_shield_disabled"] = int(sim.shield_disabled[arena, which])
        out[f"{who}_ammo"] = int(sim.ammo[arena, which])
        out[f"{who}_attack_ticks"] = float(sim.attack_ticks[arena, which])
        out[f"{who}_hurt_timer"] = int(sim.hurt_timer[arena, which])
        out[f"{who}_has_shield"] = bool(combat.has_shield[arena, which])
        out[f"{who}_has_bow"] = bool(combat.has_bow[arena, which])
        out[f"{who}_fire"] = int(combat.fire[arena, which])
        out[f"{who}_armor_left"] = combat.armor_left[arena, which].tolist()
        counts = sim.items.count[arena, which]
        out[f"{who}_items"] = {int(code): int(counts[code]) for code in np.flatnonzero(counts)}
    return out
