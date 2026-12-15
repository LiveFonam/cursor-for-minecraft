"""Checks for the UHC items (combatsim/uhc_items.py and terrain.py's WEB): off by default, and on, the rules of
docs/uhc-ledger.md rows 23 to 39. Run from the repository root:
  MCSIM_PEARL=1 MCSIM_COBWEB=1 MCSIM_ROD=1 MCSIM_TERRAIN=1 uv run python -m combatsim.uhctest_items
Each check builds its own world through uhctest.world, which clears every flag first and sets the ones it names, so the
flags on the command line only say what the run is about."""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from combatsim import probes_items as P
from combatsim import probes_pvp as PP
from combatsim import terrain as T
from combatsim import uhc, uhc_items
from combatsim.constants import EYE, PLAYER_H, SWORD
from combatsim.uhctest import IDLE, world

ROOT = Path(__file__).resolve().parents[1]
EAST = -math.pi / 2  # mineflayer yaw toward plus x
WEST = math.pi / 2


def look(w, yaw, pitch=0.0):
    w.yaw[:, 0] = yaw
    w.yaw_srv[:, 0] = yaw
    w.pitch[:, 0] = pitch


def keys(w, forward=0, jump=0):
    """The client holds these keys from now on (client_act then the packets, as simterrain.run_sim does)."""
    a = np.tile(IDLE, (w.A, 1))
    a[:, 0] = forward
    a[:, 3] = jump
    w.server_packets(0, w.client_act(0, a))


def web_world(features, **flags):
    w = world(COBWEB=1, TERRAIN=1, **flags)
    t = w.terrain3d
    t.reset(range(w.A), features=features)
    w.pos[:, 0] = [0.5, 100.0, 0.5]
    w.vel[:] = 0.0
    w.on_ground[:] = True
    look(w, EAST)
    w.observe_all()
    return w, t


def web_at(t, a, x, y, z):
    return t.blocks[a, x + T.OFF, z + T.OFF, y - T.Y0] == T.WEB


def check_off():
    w = world()
    assert w.uhc is None, "every flag off must leave World.uhc None"
    w = world(TERRAIN=1)
    assert w.uhc is None and not w.terrain3d.web_on, "TERRAIN alone leaves the cobweb rules off"
    assert T.WEB == 8 and not T.SOLID[T.WEB] and not T.PLACE_ON[T.WEB] and not T.REPLACEABLE[T.WEB] and T.HEIGHT[T.WEB] == 0.0
    assert T.HARDNESS[T.WEB] == 4.0
    w = world(ROD=1)
    it = w.uhc.items
    assert it is not None and it.rod and not it.pearl and not it.cobweb
    w = world(UHC_ALL=1, PEARL=0)
    it = w.uhc.items
    assert it.rod and it.cobweb and not it.pearl and w.terrain3d.web_on, "the profile turns the items on, an explicit 0 wins"
    print("ok   off by default: no uhc object, WEB is the last code with no collision, each item needs its own flag")


def pearl_flight(start, v, floor=100.0):
    """ThrowableProjectile.tick by the book, each tick gravity 0.03 then drag 0.99 then the move: the tick the pearl
    reaches the floor and the owner's landing spot, the pearl's position at the start of that tick (oldPosition)."""
    p, v = np.array(start, dtype=float), np.array(v, dtype=float)
    for n in range(1, 200):
        v[1] -= uhc_items.PEARL_GRAVITY
        v *= uhc_items.PEARL_DRAG
        if p[1] + v[1] <= floor:
            return n, p
        p = p + v
    raise AssertionError("the pearl never lands")


def check_pearl():
    assert "ender_pearl" in uhc.BYPASSES_ARMOR, "ender_pearl is in the bypasses_armor tag"
    w = world(PEARL=1)
    it = w.uhc.items
    m = np.ones(w.A, dtype=bool)
    look(w, EAST)
    it.pearls[:, 0] = 16
    w.health[:, 0] = 20.0
    w.fall_dist[:, 0] = 6.0
    w.armor_points[:, 0] = 20.0  # bypassed
    assert it.throw_pearl(w, 0, m).all()
    assert uhc_items.PEARL_COOLDOWN == 20 and (it.pearl_cd[:, 0] == 20).all() and (it.pearls[:, 0] == 15).all() and it.pearl_alive[:, 0].all()
    v0, p0 = it.pearl_vel[0, 0].copy(), it.pearl_pos[0, 0].copy()
    assert abs(v0[0] - 1.5) < 0.03 and abs(v0[1]) < 0.03 and abs(v0[2]) < 0.03, v0  # 1.5 along the look, triangle noise 0.0172 a side
    assert abs(p0[1] - (100.0 + EYE - 0.1)) < 1e-9 and abs(p0[0] - 0.5) < 1e-9, p0
    assert not it.throw_pearl(w, 0, m).any(), "a second throw inside the cooldown is refused"
    want_t, want_p = pearl_flight(p0, v0)
    land = None
    for t in range(1, 80):
        w.tick()
        if not it.pearl_alive[0, 0]:
            land = t
            break
    assert land == want_t, (land, want_t)
    assert np.allclose(w.pos[0, 0], want_p, atol=1e-6), (w.pos[0, 0], want_p)
    assert 11.0 < w.pos[0, 0, 0] < 16.0 and 100.0 < w.pos[0, 0, 1] < 101.0, w.pos[0, 0]  # a tick short of the floor, in the air
    assert it.teleports[0, 0] == 1 and abs(w.health[0, 0] - 15.0) < 1e-9, (it.teleports[0, 0], w.health[0, 0])
    assert abs(it.pearl_damage[0, 0] - 5.0) < 1e-9 and w.fall_dist[0, 0] < 1.0, (it.pearl_damage[0, 0], w.fall_dist[0, 0])
    dist = float(w.pos[0, 0, 0] - 0.5)
    # Protection counts on a bypassing hit: 4 points take 16 percent, 5.0 becomes 4.2
    w = world(PEARL=1)
    it = w.uhc.items
    it.pearls[:, 0] = 16
    w.health[:, 0] = 20.0
    w.protection[:, 0] = 4.0
    look(w, EAST, -math.pi / 2)  # straight down, the floor on the second tick
    assert it.throw_pearl(w, 0, m).all()
    w.tick()
    w.tick()
    assert it.teleports[0, 0] == 1 and abs(w.health[0, 0] - 15.8) < 1e-9, (it.teleports[0, 0], w.health[0, 0])
    assert abs(w.pos[0, 0, 0] - 0.5) < 0.05 and abs(w.pos[0, 0, 2] - 0.5) < 0.05, w.pos[0, 0]
    # the cooldown: 20 ticks after the throw the next one goes
    again = None
    for t in range(3, 40):
        w.tick()
        if it.throw_pearl(w, 0, m)[0]:
            again = t
            break
    assert again == 20, again
    print(f"ok   ender pearl: 1.5 a tick from the eye minus 0.1, lands at tick {land} {dist:.2f} blocks out by the book, "
          f"teleport, 5.0 ender_pearl damage through armor (4.2 under Protection 4), fall distance reset, cooldown 20")


def check_web_walk():
    w, t = web_world([("web", 3, 100, 0, 1, 1, 1)])
    assert t.web_on and web_at(t, 0, 3, 100, 0)
    # the one tick walk from rest in the open, the yardstick of the web's 0.25
    keys(w, forward=1)
    w.tick()
    dx1 = float(w.pos[0, 0, 0] - 0.5)
    assert dx1 > 0.01
    xs, ys, inweb = [float(w.pos[0, 0, 0])], [float(w.pos[0, 0, 1])], [bool(t.in_web[0, 0])]
    for tick in range(2, 201):
        if tick % 2 == 0:
            keys(w, forward=1, jump=1 if tick >= 40 else 0)
        w.tick()
        xs.append(float(w.pos[0, 0, 0]))
        ys.append(float(w.pos[0, 0, 1]))
        inweb.append(bool(t.in_web[0, 0]))
        if inweb[-1] and w.fall_dist[0, 0] == 0.0:
            w.fall_dist[0, 0] = 3.0  # set, the next tick inside must clear it
    first = inweb.index(True)
    assert 10 < first < 60, first
    assert 2.6 < xs[first] < 3.0, xs[first]  # the box (half width 0.3) meets the block at x 3
    inside = [xs[i + 1] - xs[i] for i in range(first, len(xs) - 1) if inweb[i] and inweb[i + 1]]
    assert len(inside) > 20, len(inside)
    ratio = float(np.median(inside)) / dx1
    assert abs(ratio - 0.25) < 0.02, (ratio, dx1, np.median(inside))
    # holding jump from tick 40 never lifts the box out while inside: 0.42 times 0.05 a jump, back down at 0.004 a tick
    peak = max(ys[i + 1] for i in range(first, len(xs) - 1) if inweb[i])
    assert 100.02 < peak < 100.03, peak
    last = max(i for i in range(len(xs)) if inweb[i])
    assert last > 40 and 4.2 < xs[last] < 4.4, (last, xs[last])  # the box leaves the block at x 4.3, then a jump is a jump
    assert max(ys) > 101.0, max(ys)
    print(f"ok   cobweb walk: enters at tick {first} x {xs[first]:.2f}, moves {ratio:.3f} of the open step a tick inside, "
          f"jump held from tick 40 peaks at y {peak:.3f} inside, fall distance reset inside, out at tick {last} x {xs[last]:.2f}")
    # the head web: webs at the feet and the head from the start, the walker crawls out east
    w, t = web_world([("web", 0, 100, 0, 1, 1, 2)])
    w.tick()
    assert t.in_web[0, 0]
    keys(w, forward=1)
    for tick in range(100):
        if tick % 2 == 0:
            keys(w, forward=1)
        w.tick()
    assert w.pos[0, 0, 0] > 0.6, w.pos[0, 0, 0]
    print(f"ok   cobweb head: in both webs from tick 1, {w.pos[0, 0, 0] - 0.5:.2f} blocks east after 100 ticks")


def check_web_cut_and_water():
    for weapon, want in ((SWORD, 8), (0, 400)):
        w, t = web_world([("web", 1, 100, 0, 1, 1, 1)])
        w.weapon[:, 0] = weapon
        it = w.uhc.items
        w.tick()  # a player placed at rest is in the air for its first zero move and grounds on the second,
        w.tick()  # the real digger stands settled
        assert w.on_ground[0, 0]
        it.start_dig(0, 0, 0)
        n = 0
        while web_at(t, 0, 1, 100, 0) and n < 600:
            w.tick()
            n += 1
        assert n == want, (weapon, n, want)
        assert it.dig_spot[0, 0] == -1
    print("ok   cobweb dig: hardness 4.0, a sword (tool speed 15 over 30) cuts it in 8 ticks, a hand (1 over 100) in 400")
    # placing: a cobweb from the kit onto the block ahead, even with a player in it
    w, t = web_world([])
    t.webs_left[:, 0] = 2
    m = np.ones(w.A, dtype=bool)
    assert t.place(w, 0, m, 0, code=T.WEB).all() and web_at(t, 0, 1, 100, 0) and (t.webs_left[:, 0] == 1).all()
    assert not t.place(w, 0, m, 0, code=T.WEB).any(), "a web is not replaceable"
    w.pos[:, 0, 0] = 1.5  # the player stands in the spot behind, a web may go onto a player
    assert t.place(w, 0, m, 4, code=T.WEB).all() and web_at(t, 0, 0, 100, 0)
    assert not t.place(w, 0, m, 2, code=T.WEB).any(), "no webs left"
    print("ok   cobweb place: Terrain.place(code=WEB) from the kit's webs, onto a player too, never onto a web")
    # flowing water destroys the web beside it
    w, t = web_world([("web", 1, 100, 0, 1, 1, 1)], FLUIDS=1)
    t.water_buckets[:, 0] = 1
    assert t.bucket(w, 0, m, 1, T.WATER).all()  # spot 1: the block at (1, 100, 1), beside the web
    n = 0
    while web_at(t, 0, 1, 100, 0) and n < 100:
        w.tick()
        n += 1
    assert 0 < n <= 40, n
    assert t.fluid[0, 1 + T.OFF, 0 + T.OFF, 100 - T.Y0] == T.WATER
    print(f"ok   cobweb water: the flow from the bucket beside it destroys the web after {n} ticks and takes its cell")


def rod_world(bx=-2.5, client_pull=False):
    os.environ.pop("MCSIM_ROD_CLIENT_PULL", None)
    if client_pull:
        os.environ["MCSIM_ROD_CLIENT_PULL"] = "1"
    w = world(ROD=1)
    os.environ.pop("MCSIM_ROD_CLIENT_PULL", None)
    w.pos[:, 0] = [2.5, 100.0, 0.0]
    w.pos[:, 1] = [bx, 100.0, 0.0]
    w.vel[:] = 0.0
    w.srv_vel[:] = 0.0
    w.on_ground[:] = True
    look(w, WEST)
    w.uhc.items.rods[:, 0] = 1
    return w


def check_rod():
    w = rod_world()
    it = w.uhc.items
    m = np.ones(w.A, dtype=bool)
    assert it.use_rod(w, 0, m).all() and it.hook_alive[:, 0].all()
    hp, hv = it.hook_pos[0, 0], it.hook_vel[0, 0]
    assert abs(hp[0] - 2.2) < 1e-9 and abs(hp[1] - (100.0 + EYE)) < 1e-9 and abs(hp[2]) < 1e-9, hp
    assert abs(hv[0] + 1.1) < 1e-9 and abs(hv[1]) < 1e-9 and abs(hv[2]) < 1e-9, hv  # 0.6 over the length plus 0.5
    hooked = None
    for t in range(1, 30):
        w.tick()
        if it.hook_hooked[0, 0] == 1:
            hooked = t
            break
    assert hooked is not None and hooked <= 6, hooked
    w.tick()
    assert np.allclose(it.hook_pos[0, 0], w.pos[0, 1] + [0.0, 0.8 * PLAYER_H, 0.0]), it.hook_pos[0, 0]
    srv0, cl0 = w.srv_vel[0, 1].copy(), w.vel[0, 1].copy()
    want = (w.pos[0, 0] - it.hook_pos[0, 0]) * 0.1
    assert it.use_rod(w, 0, m).all(), "the second use reels"
    assert np.allclose(w.srv_vel[0, 1] - srv0, want) and np.allclose(w.vel[0, 1], cl0), (w.srv_vel[0, 1], w.vel[0, 1])
    assert np.allclose(it.pull_vel[0, 0], want) and abs(want[0] - 0.5) < 0.02 and abs(want[1] + 0.144) < 0.01, want
    assert it.rod_damage[0, 0] == 5 and it.pulls[0, 0] == 1 and not it.hook_alive[0, 0]
    pull = want.copy()
    # a vanilla victim pulls itself on entity event 31: MCSIM_ROD_CLIENT_PULL=1 moves the client too
    w = rod_world(client_pull=True)
    it = w.uhc.items
    it.use_rod(w, 0, m)
    for _ in range(hooked + 1):
        w.tick()
    cl0 = w.vel[0, 1].copy()
    it.use_rod(w, 0, m)
    assert np.allclose(w.vel[0, 1] - cl0, it.pull_vel[0, 0]) and abs(it.pull_vel[0, 0, 0] - 0.5) < 0.02
    # a miss: nobody in the way, the hook lands on the floor and the reel costs 2
    w = rod_world(bx=-12.0)
    w.pos[:, 1, 2] = -12.0
    it = w.uhc.items
    it.use_rod(w, 0, m)
    ground = None
    for t in range(1, 60):
        w.tick()
        if it.hook_ground[0, 0]:
            ground = t
            break
    assert ground is not None and abs(it.hook_pos[0, 0, 1] - 100.0) < 1e-9 and it.hook_hooked[0, 0] == -1, (ground, it.hook_pos[0, 0])
    dist = float(2.5 - it.hook_pos[0, 0, 0])
    assert it.use_rod(w, 0, m).all() and it.rod_damage[0, 0] == 2 and not it.hook_alive[0, 0]
    print(f"ok   fishing rod: cast 0.3 ahead at the eye at 1.1 a tick, hooks a player 5 blocks off at tick {hooked}, the reel adds "
          f"({pull[0]:.3f}, {pull[1]:.3f}, {pull[2]:.3f}) to the server's copy only, rod damage 5, a miss lands at tick {ground} "
          f"{dist:.1f} blocks out and costs 2")


def check_probe_scripts():
    """bridge/probes_items.js chooses what probes_items.py chooses, the way probepvptest check 2 does it, and the rod
    scripts sit at the end of probes_pvp.SCRIPTS with their extra command."""
    assert PP.ROD == ("rod_pull", "rod_miss") and PP.SCRIPTS[-2:] == PP.ROD and PP.SCRIPTS[:12] == PP.MELEE + PP.RANGED
    st = PP.new_state()
    for n in range(14):
        PP.act("rod_pull", 0, st, 2.5, 100.0, 0.0, WEST, 0.0, -2.5, 100.0, 0.0)
        assert (st.get("extra") == "rod") == (n in (PP.ROD_CAST_STEP, PP.ROD_REEL_STEP)), (n, st.get("extra"))
        st.pop("extra", None)
    if not shutil.which("node"):
        print("skip probes js check: no node")
        return
    rng = np.random.default_rng(2)
    jobs = []
    for script in P.SCRIPTS:
        states = [[float(rng.uniform(-14, 14)), float(rng.uniform(100, 101.3)), float(rng.uniform(-14, 14)),
                   float(rng.uniform(-math.pi, math.pi)), int(rng.integers(2)), float(rng.uniform(1, 1000))] for _ in range(60)]
        jobs.append({"script": script, "states": states})
    out = subprocess.run(["node", str(ROOT / "bridge" / "probes_items.js"), "--check"], input=json.dumps(jobs),
                         capture_output=True, text=True, check=True, cwd=ROOT).stdout
    js = json.loads(out)
    n = 0
    for job, got in zip(jobs, js):
        st = P.new_state()
        for s, g in zip(job["states"], got):
            a, e = P.act(job["script"], st, *s)
            want = [list(a), list(e) if e is not None else None]
            assert want == g, (job["script"], s, want, g)
            n += 1
    print(f"ok   probes: bridge/probes_items.js matches probes_items.py on {n} states, the rod scripts end probes_pvp.SCRIPTS")


if __name__ == "__main__":
    check_off()
    check_pearl()
    check_web_walk()
    check_web_cut_and_water()
    check_rod()
    check_probe_scripts()
    print("all uhc items checks pass")
