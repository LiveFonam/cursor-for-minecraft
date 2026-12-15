"""Simulated UHC fights written in the live recorder's 3D format, so fight_audit.py and the replay viewer
read a sim fight exactly like a live one.

    PYTHONPATH=fighter/src python tools/replays/sim_record.py --model weights/uhc/UHC-G93-X4.zip \
        --opponent tower_archer --rounds 6 --envs 2 --out tools/replays/sim

Normally run through sim_record.sh, which adds the memory guard and the probe settings (UHC_SCRIPTS_WIN=1
UHC_EAT_RANGE=0 UHC_CLOSE_IN=64 SLOT=scripted-guard KIT=tier UHC_ANTI_TOWER=1 UHC_UNSTICK=1 UHC_SMART_AXE=1
UHC_NO_COVER=1 FLAT=1).

Rows, the same as bridge/fight_recorder.js:
    {type:'meta', ..., source:'sim'}
    {type:'round', n, blocks:[[x,y,z,name],...]}   the arena 20 blocks around the midpoint, 3 below to 10 above
    {t, bot:[x,y,z,yaw,pitch,hp,held,offhand,using], player:[...], arrows?}   every game tick, mineflayer yaw and pitch
    {type:'block', t, x,y,z, name}   every cell whose block changed in that tick
    {type:'swing', t, who}  {type:'hurt', t, who}
    {type:'act', t, who:'bot', item, use, script, a}   every decision: the item head, the use press, the scripted move
        that owned the decision (uhc_scripts.which, first match wins, or slot:<name> for an expert slot), the 12 heads
    {type:'end', t, outcome, botHealth, playerHealth}
Arenas run side by side, so each round is buffered and written whole when it ends, numbered in the order they end.
Nothing in the fighter package is edited. The scripts and the tick are watched by wrapping them in this process only.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

SCAN_RADIUS = 20
SCAN_BELOW = 3
SCAN_ABOVE = 10
ARROW_RANGE = 40.0
ITEM_NAMES = {1: "golden_apple", 2: "water_bucket", 3: "lava_bucket", 4: "bucket", 5: "cobweb", 6: "cobblestone",
              7: "ender_pearl", 8: "fishing_rod"}


def r2(x):
    return round(float(x), 2)


class SimRecorder:
    def __init__(self, env, path, meta, rounds_wanted, US, I, C, B, experts=None):
        self.env, self.sim, self.US, self.I, self.C, self.B = env, env.sim, US, I, C, B
        self.n = env.num_envs
        self.out = open(path, "w", encoding="utf-8")
        self.path = path
        self.rounds_wanted = rounds_wanted
        self.written = 0
        self.open = [False] * self.n
        self.buf = [[] for _ in range(self.n)]
        self.scan = [None] * self.n
        self.band = [None] * self.n
        self.t = [0] * self.n
        self.ev_prev = np.zeros((self.n, 2, 2))
        self.hp_prev = self.sim.hp.copy()
        self.env_dmg_prev = self.sim.combat.environment_damage.copy()
        names = [b.name for b in B.BLOCKS]
        self.names = names + ["unknown"] * (256 - len(names))
        world = self.sim.world.base
        self.lo, self.hi = world.y_low - B.Y_MIN, world.y_high - B.Y_MIN
        self.last_which = {}
        self.last_slots = None
        self.experts = experts
        self.write(dict(type="meta", version=1, source="sim", **meta, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        self._wrap()
        for a in range(self.n):
            self.start(a)

    # -- watching the scripts layer and the ticks, in this process only
    def _wrap(self):
        US = self.US
        orig_which = US.which

        def which_spy(sim, seat, scripts=US.SCRIPTS):
            owned = orig_which(sim, seat, scripts)
            self.last_which[seat] = owned
            return owned

        US.which = which_spy
        if self.experts is not None and hasattr(self.experts, "situations"):
            orig_sit = self.experts.situations

            def sit_spy(obs):
                where = orig_sit(obs)
                self.last_slots = where
                return where

            self.experts.situations = sit_spy
        orig_tick = self.sim._tick

        def tick_spy(a, first):
            orig_tick(a, first)
            try:
                self.after_tick(first)
            except Exception as err:  # a recorder fault never stops the fight
                print("recorder tick failed:", err)

        self.sim._tick = tick_spy

    def write(self, row):
        self.out.write(json.dumps(row, separators=(",", ":")) + "\n")

    def owner_of(self, arena):
        owned = self.last_which.get(0) or {}
        for name, flags in owned.items():
            if bool(np.asarray(flags)[arena]):
                return name
        if self.last_slots is not None and self.experts is not None:
            for slot, flags in self.last_slots.items():
                if slot in getattr(self.experts, "loaded", {}) and bool(np.asarray(flags)[arena]):
                    return "slot:" + slot
        return None

    def dump_ids(self, arena):
        return (self.sim.world.dump(arena) & 0xFF).astype(np.uint8)

    def start(self, arena):
        if self.written + sum(self.open) >= self.rounds_wanted:
            self.open[arena] = False
            return
        sim, B = self.sim, self.B
        ids = self.dump_ids(arena)
        self.band[arena] = ids[:, :, self.lo:self.hi].copy()
        me, them = sim.pos[arena, 0], sim.pos[arena, 1]
        cx, cz = int(math.floor((me[0] + them[0]) / 2)), int(math.floor((me[2] + them[2]) / 2))
        cy = int(math.floor(min(me[1], them[1])))
        nx, nz = ids.shape[0], ids.shape[1]
        x0, x1 = max(0, cx - SCAN_RADIUS), min(nx, cx + SCAN_RADIUS + 1)
        z0, z1 = max(0, cz - SCAN_RADIUS), min(nz, cz + SCAN_RADIUS + 1)
        y0, y1 = cy - SCAN_BELOW - B.Y_MIN, cy + SCAN_ABOVE + 1 - B.Y_MIN
        sub = ids[x0:x1, z0:z1, y0:y1]
        xs, zs, ys = np.nonzero(sub)
        self.scan[arena] = [[int(x + x0), int(y + y0 + B.Y_MIN), int(z + z0), self.names[int(sub[x, z, y])]]
                            for x, z, y in zip(xs, zs, ys)]
        self.buf[arena] = []
        self.t[arena] = 0
        self.open[arena] = True
        self.hp_prev[arena] = sim.hp[arena]
        self.env_dmg_prev[arena] = sim.combat.environment_damage[arena]

    def held(self, arena, seat):
        sim, I, C = self.sim, self.I, self.C
        code = int(self.env.hands.held[arena, seat])
        count = sim.items.count[arena, seat]
        if code != I.NO_ITEM:
            if code in (I.WATER_BUCKET, I.LAVA_BUCKET) and count[code] <= 0 and count[I.EMPTY_BUCKET] > 0:
                return "bucket"
            if count[code] > 0 or code == I.EMPTY_BUCKET:
                return ITEM_NAMES.get(code, "potion")
        weapon = int(sim.weapon[arena, seat])
        return {C.SWORD: "diamond_sword", C.AXE: "diamond_axe", C.BOW: "bow", C.CROSSBOW: "crossbow"}.get(weapon, None)

    def pose(self, arena, seat):
        sim = self.sim
        x, y, z = sim.pos[arena, seat]
        yaw = math.pi - math.radians(float(sim.yaw[arena, seat]))
        yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
        pitch = -math.radians(float(sim.pitch[arena, seat]))
        items = sim.items
        using = int(items.input[arena, seat] != 0 or items.use_ticks[arena, seat] > 0 or sim.draw_ticks[arena, seat] > 0
                    or sim.load_ticks[arena, seat] > 0 or sim.shield_ticks[arena, seat] > 0)
        off = "shield" if bool(sim.combat.has_shield[arena, seat]) else None
        return [r2(x), r2(y), r2(z), r2(yaw), r2(pitch), r2(sim.hp[arena, seat]), self.held(arena, seat), off, using]

    def after_tick(self, first):
        sim = self.sim
        if first:
            self.ev_prev[:] = 0.0
        swings = sim.events["swings"]
        taken = sim.events["damage_taken"]
        env_dmg = sim.combat.environment_damage
        for a in range(self.n):
            if not self.open[a]:
                continue
            self.t[a] += 1
            t = self.t[a]
            buf = self.buf[a]
            row = {"t": t, "bot": self.pose(a, 0), "player": self.pose(a, 1)}
            on = np.flatnonzero(sim.arrow_on[a])
            if len(on):
                here = sim.pos[a, 0]
                arrows = [[int(k), r2(sim.arrow_pos[a, k, 0]), r2(sim.arrow_pos[a, k, 1]), r2(sim.arrow_pos[a, k, 2])]
                          for k in on if np.linalg.norm(sim.arrow_pos[a, k] - here) <= ARROW_RANGE]
                if arrows:
                    row["arrows"] = arrows
            buf.append(row)
            for seat, who in ((0, "bot"), (1, "player")):
                if swings[a, seat] > self.ev_prev[a, seat, 0]:
                    buf.append({"type": "swing", "t": t, "who": who})
                hurt = (taken[a, seat] > self.ev_prev[a, seat, 1] or sim.hp[a, seat] < self.hp_prev[a, seat] - 1e-6
                        or env_dmg[a, seat] > self.env_dmg_prev[a, seat] + 1e-6)
                if hurt:
                    buf.append({"type": "hurt", "t": t, "who": who})
                self.ev_prev[a, seat, 0] = swings[a, seat]
                self.ev_prev[a, seat, 1] = taken[a, seat]
            self.hp_prev[a] = sim.hp[a]
            self.env_dmg_prev[a] = env_dmg[a]
            band = self.dump_ids(a)[:, :, self.lo:self.hi]
            diff = np.nonzero(band != self.band[a])
            if len(diff[0]):
                for x, z, yi in zip(*diff):
                    buf.append({"type": "block", "t": t, "x": int(x), "y": int(yi + self.lo + self.B.Y_MIN), "z": int(z),
                                "name": self.names[int(band[x, z, yi])]})
                self.band[a] = band.copy()

    def act(self, action):
        for a in range(self.n):
            if not self.open[a]:
                continue
            row = action[a]
            self.buf[a].append({"type": "act", "t": self.t[a], "who": "bot", "item": int(row[11]), "use": int(row[7]),
                                "script": self.owner_of(a), "a": [int(v) for v in row]})

    def end(self, arena, info):
        if not self.open[arena]:
            self.start(arena)
            return
        outcome = int(info.get("outcome", 0))
        # The health of the last recorded tick, before the arena respawned. The terminal observation's input 45 is the
        # enemy health this side remembers dealing, which is not the enemy's health.
        frames = [row for row in self.buf[arena] if "bot" in row]
        mine = frames[-1]["bot"][5] if frames else float(self.sim.hp[arena, 0])
        theirs = frames[-1]["player"][5] if frames else float(self.sim.hp[arena, 1])
        self.written += 1
        self.write({"type": "round", "n": self.written, "blocks": self.scan[arena]})
        for row in self.buf[arena]:
            self.write(row)
        self.write({"type": "end", "t": self.t[arena], "outcome": "won" if outcome > 0 else "lost" if outcome < 0 else "drawn",
                    "botHealth": r2(max(0.0, mine)), "playerHealth": r2(max(0.0, theirs)),
                    "timeout": bool(info.get("TimeLimit.truncated", False))})
        self.out.flush()
        self.open[arena] = False
        print(f"round {self.written}: {['lost', 'drawn', 'won'][int(np.sign(outcome)) + 1]} after {self.t[arena]} ticks, "
              f"health {mine:.1f} vs {theirs:.1f}", flush=True)
        self.start(arena)

    def close(self):
        self.out.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--opponent", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--envs", type=int, default=2, help="arenas side by side, 1 to 8")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "sim"))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("PSEED", "5")))
    args = ap.parse_args()
    envs = max(1, min(8, args.envs))

    from fighter import constants as C
    from fighter import items as I
    from fighter import uhc_scripts as US
    from fighter.uhc import TIER_KIT_RULES, UhcKitRules, flat_world
    from fighter.uhc_experts import torch_actor
    from fighter import uhc_opponents
    from fighter.uhc_opponents import register as register_ladder
    from fighter.uhc_stats import fight_env
    from fighter.world import blocks as B

    register_ladder()
    # Per opponent arena changes, for packages whose ladder has them. Without them every opponent plays the plain arena.
    SCENARIO_SETUP = getattr(uhc_opponents, "SCENARIO_SETUP", {})
    if os.environ.get("EAT_RANGE"):
        US.EAT_SAFE_RANGE = float(os.environ["EAT_RANGE"])
    slot = os.environ.get("SLOT", "none")
    experts = None
    if slot not in ("none", ""):
        from fighter.uhc_experts import UhcExpertSet

        experts = UhcExpertSet()
        experts.load_from({"melee": slot} if slot.startswith("scripted") else
                          {p.stem: str(p) for p in sorted(Path(slot).glob("*.zip"))})
    base = flat_world() if os.environ.get("FLAT", "0") == "1" else None
    rules = None
    if os.environ.get("KIT") == "tier":
        rules = TIER_KIT_RULES
    elif os.environ.get("FULL_KIT") == "1":
        rules = UhcKitRules(drop_rate=0.0, full_rate=1.0, empty_rate=0.0, gear_drop=0.0, armor_drop=0.0)
    extra = {}
    if os.environ.get("SCEN", "1") == "1" and args.opponent in SCENARIO_SETUP:
        extra["sim_changes"] = dict(SCENARIO_SETUP[args.opponent])
    flags = {k: v for k, v in sorted(os.environ.items()) if k.startswith("UHC_") or k in ("SLOT", "KIT", "FLAT", "EAT_RANGE", "SCEN")}
    env = fight_env(envs, {args.opponent: 1.0}, seed=args.seed, track=False, scripts=True, experts=experts, base=base,
                    rules=rules, **extra)
    act = torch_actor(args.model, deterministic=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H-%M-%S", time.gmtime())
    path = out_dir / f"{stamp}-sim-{args.opponent}.jsonl"
    obs = env.reset()
    rec = SimRecorder(env, path, {"bot": "sim-fighter", "opponent": args.opponent, "model": args.model, "envs": envs,
                                  "seed": args.seed, "flags": flags}, args.rounds, US, I, C, B, experts=experts)
    print(f"recording {args.rounds} rounds of {args.model} against {args.opponent} in {envs} arenas to {path}", flush=True)
    started = time.time()
    try:
        while rec.written < args.rounds and any(rec.open):
            masks = env.action_masks()
            action = np.asarray(act(np.clip(obs, -5.0, 5.0), masks))
            rec.act(action)
            obs, _reward, done, infos = env.step(action)
            for arena in np.flatnonzero(done):
                rec.end(int(arena), infos[int(arena)])
    finally:
        rec.close()
        env.close()
    print(f"wrote {rec.written} rounds to {path} in {time.time() - started:.0f} s", flush=True)
    print(f"RECORDING {path}")


if __name__ == "__main__":
    main()
