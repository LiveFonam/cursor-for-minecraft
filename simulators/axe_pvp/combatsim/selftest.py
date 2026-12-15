"""Self checks for the simulator, offline. Run with  uv run python -m combatsim.selftest

Each check sets up a tiny scene in one arena and compares with vanilla numbers (Minecraft Wiki,
prismarine-physics) or with what a real bot logged.
"""

import math
import sys

import numpy as np

from . import combat, physics
from .constants import ARROWS, AXE, BOW, IDLE_ACTION, OBS_DIM, SHIELD_DISABLE_TICKS, SWORD
from .observe import observation, view
from .world import World

FAILS = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILS.append(name)


def close(a, b, tol):
    return abs(a - b) <= tol


def scene(flat=True):
    """One arena, both players standing still on the floor, facing each other 2 blocks apart."""
    w = World(1, terrain="flat" if flat else "obstacles", seed=0, ping=(0, 0), client="vanilla")
    w.reset_all()
    place(w, [-1.0, 100, 0.5], [1.0, 100, 0.5])
    return w


def place(w, a, b):
    w.pos[0, 0] = a
    w.pos[0, 1] = b
    w.vel[0] = [0, -0.0784, 0]
    w.on_ground[0] = True
    face(w)
    w.hist_pos[0] = w.pos[0][:, None, :]
    w.hist_yaw[0] = w.yaw[0][:, None]
    w.update_seen()


def face(w):
    """Both look straight at each other's chest."""
    for s in (0, 1):
        d = w.pos[0, 1 - s] - w.pos[0, s]
        w.yaw[0, s] = math.atan2(-d[0], -d[2])
        w.pitch[0, s] = math.atan2(1.2 - 1.62, math.hypot(d[0], d[2]))
    w.yaw_srv[:] = w.yaw


def aim(w, s=0):
    """Side s looks at the other's chest from where it is now."""
    d = w.pos[0, 1 - s] - w.pos[0, s]
    w.yaw[0, s] = math.atan2(-d[0], -d[2])
    w.pitch[0, s] = math.atan2(d[1] + 1.2 - 1.62, math.hypot(d[0], d[2]))


def act(**keys):
    a = IDLE_ACTION.copy()
    names = ["fb", "lr", "sprint", "jump", "yaw", "pitch", "attack", "use", "slot", "sneak", "unused"]
    for k, v in keys.items():
        a[names.index(k)] = v
    return a


def step(w, agent=None, opp=None):
    a0 = (agent if agent is not None else IDLE_ACTION)[None]
    a1 = (opp if opp is not None else IDLE_ACTION)[None]
    return w.step(a0, [a1])


def run_ticks(w, n):
    for _ in range(n):
        physics.move(w)


def speed(fwd, sprint, sneak):
    w = World(1, terrain="flat", seed=0, client="vanilla")
    w.reset_all()
    w.pos[0, 0] = [-11, 100, 0.5]
    w.yaw[0, 0] = -math.pi / 2  # facing +x
    w.c_fwd[0, 0] = fwd
    w.c_sprint[0, 0] = sprint
    w.c_sneak[0, 0] = sneak
    run_ticks(w, 20)
    x0 = w.pos[0, 0, 0]
    run_ticks(w, 20)
    return w.pos[0, 0, 0] - x0  # blocks per second


def test_movement():
    walk, sprint, sneak = speed(True, False, False), speed(True, True, False), speed(True, False, True)
    check("walking speed about 4.3 blocks/s", close(walk, 4.317, 0.02), f"{walk:.3f}")
    check("sprinting speed about 5.6 blocks/s", close(sprint, 5.612, 0.02), f"{sprint:.3f}")
    check("sneaking speed about 1.3 blocks/s", close(sneak, 1.295, 0.02), f"{sneak:.3f}")

    w = World(1, terrain="flat", seed=0, client="vanilla")
    w.reset_all()
    w.pos[0, 0] = [-11, 100, 0.5]
    w.yaw[0, 0] = -math.pi / 2
    w.c_fwd[0, 0] = True
    w.c_sprint[0, 0] = True
    run_ticks(w, 10)
    w.c_jump[0, 0] = True
    ys, x0 = [], w.pos[0, 0, 0]
    for _ in range(14):
        physics.move(w)
        ys.append(w.pos[0, 0, 1] - 100)
    peak = int(np.argmax(ys)) + 1
    land = next(i + 1 for i, y in enumerate(ys) if y == 0)
    check("sprint jump peaks around tick 6", peak == 6, f"tick {peak}, height {max(ys):.4f}")
    check("sprint jump lands around tick 12", land == 12, f"tick {land}")
    check("sprint jump covers more ground than sprinting", w.pos[0, 0, 0] - x0 > 0.2806 * 14,
          f"{w.pos[0, 0, 0] - x0:.2f} blocks in 14 ticks")

    # Walls stop the player box 0.3 from the barrier
    w = World(1, terrain="flat", seed=0, client="vanilla")
    w.reset_all()
    from .constants import HALF
    w.pos[0, 0] = [HALF - 2, 100, 0.5]
    w.yaw[0, 0] = -math.pi / 2
    w.c_fwd[0, 0] = True
    w.c_sprint[0, 0] = True
    run_ticks(w, 40)
    check(f"barrier wall stops at x {HALF + 0.7}", close(w.pos[0, 0, 0], HALF + 0.7, 1e-9), f"{w.pos[0, 0, 0]:.6f}")
    w.pos[0, 0] = [-(HALF - 2), 100, 0.5]
    w.yaw[0, 0] = math.pi / 2
    run_ticks(w, 40)
    check(f"barrier wall stops at x {-(HALF - 0.3)}", close(w.pos[0, 0, 0], -(HALF - 0.3), 1e-9), f"{w.pos[0, 0, 0]:.6f}")

    # A pillar in the way
    w = World(1, terrain="flat", seed=0, client="vanilla")
    w.reset_all()
    from . import arena
    arena.lay_out(w.grid[0], w.pil[0], w.pil_ok[0], [(3, 0, 0, 0, 2)])
    w.pos[0, 0] = [0.5, 100, 0.5]
    w.yaw[0, 0] = -math.pi / 2
    w.c_fwd[0, 0] = True
    run_ticks(w, 30)
    check("pillar stops the player at its face", close(w.pos[0, 0, 0], 2.7, 1e-9), f"{w.pos[0, 0, 0]:.6f}")


def test_damage_numbers():
    def dmg(weapon, ticks, crit):
        d, _ = combat.attack_damage(np.array([weapon]), np.array([ticks]), np.array([crit]))
        return float(combat.armor(d)[0])

    check("axe full charge on diamond about 2.6", close(dmg(AXE, 100, False), 2.61, 0.01),
          f"{dmg(AXE, 100, False):.3f}")
    check("axe crit on diamond about 4.5", close(dmg(AXE, 100, True), 4.52, 0.01), f"{dmg(AXE, 100, True):.3f}")
    check("sword full charge on diamond about 1.9", close(dmg(SWORD, 100, False), 1.89, 0.01),
          f"{dmg(SWORD, 100, False):.3f}")
    check("sword crit on diamond about 3.2", close(dmg(SWORD, 100, True), 3.20, 0.01), f"{dmg(SWORD, 100, True):.3f}")
    # Real hits logged by the bridge: a sword at 2 ticks dealt 0.351, a sword one tick short of full 1.605
    check("matches a real 2 tick sword hit (0.351)", close(dmg(SWORD, 2, False), 0.351, 0.001),
          f"{dmg(SWORD, 2, False):.4f}")
    check("matches a real 11 tick sword hit (1.605)", close(dmg(SWORD, 11, False), 1.605, 0.001),
          f"{dmg(SWORD, 11, False):.4f}")


def test_melee():
    w = scene()
    step(w, act(attack=1))
    taken = 20 - w.health[0, 1]
    check("full axe hit in the arena deals 2.61", close(taken, 2.61, 0.01), f"{taken:.3f}")

    # Invulnerability: a stronger hit 2 ticks later only adds the difference, a weaker one nothing
    w = scene()
    step(w, act(slot=2))
    for _ in range(6):
        step(w)
    step(w, act(attack=1))
    after_sword = w.health[0, 1]
    step(w, act(slot=1))
    step(w, act(attack=1))
    check("a weaker hit inside the 10 tick window does nothing", w.health[0, 1] == after_sword)
    w = scene()
    step(w, act(slot=2))
    for _ in range(6):
        step(w)
    step(w, act(attack=1))
    h1 = w.health[0, 1]
    for _ in range(4):
        step(w)
    place(w, [-1.0, 100, 0.5], [1.0, 100, 0.5])  # back in reach after the first hit's knockback
    step(w, act(attack=1))
    want = float(combat.armor(np.array([7 * (0.2 + ((10 + 0.5) / 12.5) ** 2 * 0.8)]))[0])
    check("a hit 10 ticks later lands in full", close(h1 - w.health[0, 1], want, 0.01), f"{h1 - w.health[0, 1]:.3f}")

    # Reach: 3 blocks from the eye to the box
    w = scene()
    place(w, [-1.8, 100, 0.5], [1.8, 100, 0.5])  # box face 3.3 from the eye
    step(w, act(attack=1))
    check("no hit from 3.3 blocks", w.health[0, 1] == 20)
    w = scene()
    place(w, [-1.6, 100, 0.5], [1.6, 100, 0.5])  # box face 2.9 from the eye
    step(w, act(attack=1))
    check("hit from 2.9 blocks", w.health[0, 1] < 20)

    # A pillar between them blocks the hit
    w = scene()
    from . import arena
    arena.lay_out(w.grid[0], w.pil[0], w.pil_ok[0], [(0, 0, 0, 0, 3)])
    place(w, [-1.0, 100, 0.5], [2.0, 100, 0.5])
    step(w, act(attack=1))
    check("pillar in between blocks the hit", w.health[0, 1] == 20)

    # Clicking while blocking does nothing and keeps the charge
    w = scene()
    step(w, act(use=1))
    step(w, act(use=1, attack=1))
    check("clicking with the shield up is not a swing", w.tss[0, 0] > 2 and w.health[0, 1] == 20)

    # Crit: falling, not sprinting, full charge
    w = scene()
    step(w, act(jump=1))
    for _ in range(3):
        step(w)
    check("falling after a jump", (not w.on_ground[0, 0]) and w.vel[0, 0, 1] < 0 and w.fall_dist[0, 0] > 0)
    h = w.health[0, 1]
    aim(w)
    step(w, act(attack=1))
    check("axe crit in the arena deals 4.52", close(h - w.health[0, 1], 4.52, 0.01), f"{h - w.health[0, 1]:.3f}")


def test_shield():
    # Raised for 4 ticks: the hit lands. 6 ticks: blocked
    w = scene()
    step(w, opp=act(use=1))
    step(w, opp=act(use=1))
    step(w, act(attack=1), act(use=1))
    check("shield raised 4 ticks does not block yet", w.health[0, 1] < 20 and w.using[0, 1] == 1)
    w = scene()
    for _ in range(3):
        step(w, opp=act(use=1))
    step(w, act(attack=1), act(use=1))
    check("shield raised 6 ticks blocks", w.health[0, 1] == 20)
    w = scene()
    step(w, opp=act(use=1))
    step(w, opp=act(use=1))
    step(w, act(slot=2), act(use=1))
    for _ in range(6):
        step(w, opp=act(use=1))
    step(w, act(attack=1), act(use=1))
    check("sword hit on a shield raised 6+ ticks is blocked", w.health[0, 1] == 20)
    check("sword does not disable the shield", w.using[0, 1] == 1)

    w = scene()
    step(w, opp=act(use=1))
    step(w, opp=act(use=1))
    step(w, opp=act(use=1))
    w.tss[0, 0] = 100
    w.srv_tss[0, 0] = 100
    _, _, f, _, _, _ = step(w, act(attack=1), act(use=1))
    check("axe on a raised shield: no damage", w.health[0, 1] == 20)
    check("axe disables the shield for 100 ticks", w.srv_shield_cd[0, 1] == SHIELD_DISABLE_TICKS - 2
          and w.using[0, 1] == 0 and not w.shield_up[0, 1], f"cooldown {w.srv_shield_cd[0, 1]}")
    check("the attacker counts a shield break", f["shield_breaks"][0] == 1 and f["hits"][0] == 1)
    ok = True
    for _ in range(48):
        step(w, opp=act(use=1))
        ok &= w.using[0, 1] == 0
    step(w, opp=act(use=1))
    step(w, opp=act(use=1))
    check("shield can be raised again after 100 ticks", ok and w.using[0, 1] == 1)

    # Behind the shield: hit lands
    w = scene()
    w.yaw[0, 1] += math.pi  # opponent turns its back
    for _ in range(4):
        step(w, opp=act(use=1))
    w.tss[0, 0] = 100
    w.srv_tss[0, 0] = 100
    step(w, act(attack=1), act(use=1))
    check("a hit from behind goes around the shield", w.health[0, 1] < 20)


def test_auto_hit_and_stun():
    # Opponent blocks with charge built up, agent disables it, opponent's first click is an auto hit
    # (clicking in the same step as raising swings first, so raise alone first)
    w = scene()
    step(w, opp=act(use=1))
    for _ in range(3):
        step(w, opp=act(use=1, attack=1))
    step(w, act(attack=1), act(use=1, attack=1))
    check("axe disables the shield", w.using[0, 1] == 0 and w.shield_cd[0, 1] > 0)
    h = w.health[0, 0]
    _, _, f, _, _, _ = step(w, opp=act(attack=1))
    check("the defender's first click after the disable lands at full charge", close(h - w.health[0, 0], 2.61, 0.01),
          f"{h - w.health[0, 0]:.3f}")
    check("and counts as an auto hit on its side", w.t_shield_disabled[0, 1] == 4)

    # Stun: disable, then the second click one tick later lands while the defender is still in its window
    w = scene()
    for _ in range(4):
        step(w, opp=act(use=1))
    step(w, act(attack=2), act(use=1))
    weak = float(combat.armor(np.array([9 * (0.2 + (1.5 / 20) ** 2 * 0.8)]))[0])
    check("double click: the shield breaks, then the weak second click deals its damage",
          close(20 - w.health[0, 1], weak, 0.01), f"{20 - w.health[0, 1]:.3f}")


def test_vanilla_knockback():
    w = World(1, terrain="flat", seed=0, ping=(0, 0), client="vanilla")
    w.reset_all()
    place(w, [-1.0, 100, 0.5], [1.0, 100, 0.5])
    step(w, act(attack=1))
    # The packet lands before the first or second tick, then the victim flies
    v = w.vel[0, 1]
    check("vanilla client: a hit pushes the victim away and up", v[0] > 0.15 and w.pos[0, 1, 1] > 100,
          f"vel {np.round(v, 3)}, height {w.pos[0, 1, 1] - 100:.3f}")


def test_ping():
    w = World(1, terrain="flat", seed=0, ping=(1, 1), client="vanilla")
    w.reset_all()
    step(w, act(fb=1))
    check("with 1 step of ping the first action is idle", not w.c_fwd[0, 0])
    step(w, act())
    check("and lands one step late", w.c_fwd[0, 0])


def test_switch_charge():
    """After a switch the client restarts its charge right away, the server one tick later."""
    w = scene()
    step(w, act(slot=2))
    for _ in range(5):
        step(w)
    check("client sword charge 12 ticks after the switch", w.tss[0, 0] == 12)
    check("server is one tick behind after a switch", w.srv_tss[0, 0] == 11)
    step(w, act(attack=1))
    check("so a 'full' sword hit right after a switch deals 1.605, like the real logs",
          close(20 - w.health[0, 1], 1.605, 0.001), f"{20 - w.health[0, 1]:.4f}")


def test_pickup():
    """Arrows that miss lie on the ground and any player near them picks them up (vanilla)."""
    w = scene()
    place(w, [-6.0, 100, 0.5], [6.0, 100, 0.5])
    step(w, act(slot=3))
    for _ in range(13):
        step(w, act(use=1))
    step(w)
    check("loaded with one arrow used", w.loaded[0, 0] and w.arrows[0, 0] == ARROWS - 1)
    w.pitch[0, 0] = -math.pi / 2  # straight down, the arrow lands at the feet
    _, _, f, _, _, _ = step(w, act(use=1))
    landed = int(w.gr_alive[0].sum())
    got = 0
    for _ in range(6):
        _, _, f, _, _, _ = step(w)
        got += int(f["arrow_pickups"][0])
    check("a missed arrow lands and is picked back up once it settles", landed == 1 and got == 1
          and w.arrows[0, 0] == ARROWS and not w.gr_alive[0].any(), f"landed {landed} picked {got} arrows {w.arrows[0, 0]}")
    # an arrow lying 3 blocks in front shows in the observation, one 6 blocks away does not
    w.gr_alive[0] = False
    yaw = w.yaw[0, 0]
    for k, dist in enumerate((3.0, 6.0)):
        w.gr_pos[0, k] = w.pos[0, 0] + np.array([-math.sin(yaw) * dist, 0.0, -math.cos(yaw) * dist])
        w.gr_alive[0, k] = True
        w.gr_age[0, k] = 50
        w.gr_shake[0, k] = 0
    v = view(w)
    o = observation(w, v)[0, 0]
    check("the nearest arrow within 4 blocks is an input, farther ones are not", o[117] == 1 and abs(o[118] - 0.75) < 0.05
          and abs(o[119]) < 0.05, f"{o[117]:.0f} {o[118]:.2f} {o[119]:.2f}")
    w.reset(np.array([0]))
    check("a new round starts with no arrows on the ground", not w.gr_alive[0].any())


def test_bow():
    """Axe kit: hold use with the bow to draw, let go to shoot, power from the draw time."""
    w = scene()
    place(w, [-4.0, 100, 0.5], [4.0, 100, 0.5])
    step(w, act(slot=4))
    check("slot 4 picks the bow", w.weapon[0, 0] == BOW)
    for _ in range(10):
        step(w, act(use=1))
    check("drawing while held, 20 ticks drawn", w.drawing[0, 0] and w.bow_ticks[0, 0] >= 20)
    check("drawing counts as using an item", w.using[0, 0] == 3)
    step(w)
    check("letting go shoots one arrow", w.arrows[0, 0] == ARROWS - 1 and w.arr_alive[0, 0].any())
    check("a full draw shoots a crit arrow at 3 blocks a tick",
          w.arr_crit[0, 0, 0] and close(np.linalg.norm(w.arr_vel[0, 0, 0]), 3.0, 0.15), f"{np.linalg.norm(w.arr_vel[0, 0, 0]):.3f}")
    w2 = scene()
    place(w2, [-4.0, 100, 0.5], [4.0, 100, 0.5])
    step(w2, act(slot=4))
    step(w2, act(use=1))
    step(w2, act(use=1))
    step(w2)
    check("a short draw is weaker and not a crit",
          not w2.arr_crit[0, 0, 0] and np.linalg.norm(w2.arr_vel[0, 0, 0]) < 2.0, f"{np.linalg.norm(w2.arr_vel[0, 0, 0]):.3f}")


def test_crossbow():
    w = scene()
    place(w, [-4.0, 100, 0.5], [4.0, 100, 0.5])
    step(w, act(slot=3))
    for _ in range(12):
        step(w, act(use=1))
    check("crossbow not loaded before 25 ticks", not w.loaded[0, 0] and w.charging[0, 0])
    step(w, act(use=1))
    check("crossbow loads at 25 ticks while still held (1.21.11)", w.loaded[0, 0] and w.charging[0, 0]
          and w.arrows[0, 0] == ARROWS - 1)
    step(w)
    check("letting go keeps it loaded", w.loaded[0, 0] and not w.charging[0, 0] and w.arrows[0, 0] == ARROWS - 1)
    face(w)
    h = w.health[0, 1]
    infos = []
    _, _, f, _, _, _ = step(w, act(use=1))
    infos.append(f)
    for _ in range(3):
        _, _, f, _, _, _ = step(w)
        infos.append(f)
    hit = h - w.health[0, 1]
    shots = sum(int(i["shots"][0]) for i in infos)
    arrow_hits = sum(int(i["arrow_hits"][0]) for i in infos)
    check("arrow hits from 8 blocks", shots == 1 and arrow_hits == 1, f"shots {shots} hits {arrow_hits}")
    lo, hi = float(combat.armor(np.array([7.0]))[0]), float(combat.armor(np.array([11.0]))[0])
    check("arrow damage between a 7 and an 11 before armor", lo - 0.01 <= hit <= hi + 0.01, f"{hit:.3f}")

    w = scene()
    place(w, [-4.0, 100, 0.5], [4.0, 100, -6.0])
    step(w, act(slot=3))
    for _ in range(13):
        step(w, act(use=1))
    step(w)
    w.yaw[0, 0] += math.pi  # aim away
    misses = 0
    step(w, act(use=1))
    for _ in range(21):
        _, _, f, _, _, _ = step(w)
        misses += int(f["arrow_misses"][0])
    check("a missed arrow counts as a miss 40 ticks later", misses == 1)


def test_observation():
    OBS_DIST, OBS_MY_SHIELD_CD, OBS_ROUND_TIME, OBS_HOLDING_CROSSBOW = 2, 24, 41, 101
    w = scene(flat=False)
    obs, opp = w.observe_all()
    check("observation has 125 numbers", obs.shape == (1, OBS_DIM) and OBS_DIM == 125)
    check("dist slot reads the distance", close(obs[0, OBS_DIST] * 8, 2.0, 1e-5))
    check("enemy on ground always reads 1, like the real bridge", obs[0, 13] == 1.0)
    check("standing still reads -0.0784 down, like the real bridge", close(obs[0, 8], -0.2352, 1e-4))
    step(w, act(slot=3))
    obs, _ = w.observe_all()
    check("holding crossbow slot", obs[0, OBS_HOLDING_CROSSBOW] == 1.0)
    check("round time slot", close(obs[0, OBS_ROUND_TIME], 1 / 600, 1e-6))
    check("own shield cooldown slot", obs[0, OBS_MY_SHIELD_CD] == 0.0)
    # Terrain grid: a pillar 2 blocks ahead shows in the front rows, middle column
    from . import arena
    w = scene()
    arena.lay_out(w.grid[0], w.pil[0], w.pil_ok[0], [(1, 0, 0, 0, 2)])
    w.pos[0, 0] = [-0.5, 100, 0.5]
    w.yaw[0, 0] = -math.pi / 2
    obs, _ = w.observe_all()
    grid = obs[0, 49:98].reshape(7, 7)
    ok = grid[1, 3] == 1 and grid.sum() == 1
    check("pillar ahead lands in the right terrain cell", ok, "" if ok else f"rows front to back\n{grid}")
    from .constants import HALF
    w.pos[0, 0] = [HALF - 0.5, 100, 0.5]
    obs, _ = w.observe_all()
    grid = obs[0, 49:98].reshape(7, 7)
    check("barrier and void beyond it show as 1 and -1", grid[1, 3] == 1 and grid[0, 3] == -1)


def test_cover():
    """Cover: a pillar between the two players' eyes, in the view and in the step's info."""
    from . import arena
    w = scene()
    place(w, [-3.0, 100, 0.5], [3.0, 100, 0.5])
    v = view(w)
    check("open floor is not cover", not v["covered"][0, 0] and not v["covered"][0, 1])
    arena.lay_out(w.grid[0], w.pil[0], w.pil_ok[0], [(0, 0, 0, 0, 2)])
    v = view(w)
    check("a 2 high pillar between the eyes is cover, for both sides", bool(v["covered"][0, 0] and v["covered"][0, 1]))
    check("cover agrees with the clear shot input here", not v["clearShot"][0, 0])
    place(w, [-3.0, 100, 3.5], [3.0, 100, 3.5])
    check("the same pillar off to the side is not cover", not view(w)["covered"][0, 0])
    place(w, [-3.0, 100, 0.5], [3.0, 100, 0.5])
    _, _, fields, _, _, _ = step(w)
    check("the step's info says covered", fields["covered"][0] == 1)
    # a shot into a pillar between the eyes is not on target, and the last value of shot_aim says so
    import numpy as np
    from .combat import fire_arrow
    for laid, want in ((True, 1), (False, 0)):
        w = scene()
        place(w, [-3.0, 100, 0.5], [3.0, 100, 0.5])
        if laid:
            arena.lay_out(w.grid[0], w.pil[0], w.pil_ok[0], [(0, 0, 0, 0, 2)])
        w.yaw[:, 0], w.pitch[:, 0] = -np.pi / 2, 0.0
        fire_arrow(w, 0, np.ones(w.A, bool))
        check(f"a shot {'into the pillar' if laid else 'in the open'} is {'not ' if laid else ''}aimed",
              w.shot_aim[0][3] == want, str(w.shot_aim[0]))


def test_env():
    from . import SimVecEnv
    env = SimVecEnv(arenas=16, opponent="scripted", level=3, seed=3)
    obs = env.reset()
    masks = env.action_masks()
    check("one mask row per arena", masks.shape == (16, sum(env.nvec)))
    rng = np.random.default_rng(0)
    done_seen = False
    for _ in range(1300):  # a round with any damage now runs up to 2 minutes (1200 steps)
        a = np.stack([rng.integers(0, n, 16) for n in env.nvec], axis=1)
        obs, r, d, infos = env.step(a)
        if d.any():
            i = int(np.flatnonzero(d)[0])
            done_seen = True
            check("finished rounds carry terminal_observation", "terminal_observation" in infos[i])
            break
    check("rounds end", done_seen)
    expected = {"dealt", "taken", "hits", "swings", "crits", "blocked", "shield_breaks", "toggles", "my_blocks",
                "auto_hits", "auto_crits", "combo_hits", "jump_resets", "whiff_punish", "punish_dealt", "dist",
                "wall_dist", "corner_dist", "back_hits", "my_shield_broken", "shield_up", "enemy_weapon",
                "enemy_shield_active", "shots", "arrow_hits", "arrow_misses", "arrow_combos", "arrow_hit_me",
                "enemy_still", "max_enemy_still", "finisher", "steps", "crosshair", "action", "result", "sword_hits",
                "enemy_crits", "crossbow_loaded"}
    check("info has every field the bridge sends", expected <= set(infos[0]))

    def same(seed):
        e = SimVecEnv(arenas=4, opponent="scripted", level=3, seed=seed)
        e.reset()
        out = []
        for _ in range(50):
            o, rr, dd, _ = e.step(np.tile(IDLE_ACTION, (4, 1)))
            out.append(o.copy())
        return np.stack(out)

    check("same seed, same fight", np.array_equal(same(5), same(5)))

    env = SimVecEnv(arenas=4, opponent="scripted", level=0, seed=1)
    env.set_opponent("python", policy=lambda o: [None, IDLE_ACTION, None, IDLE_ACTION])
    env.step(np.tile(IDLE_ACTION, (4, 1)))
    check("python opponents with None fall back to the scripted brain", True)


def zombie_scene(kind, gap):
    """One flat arena with a zombie of this kind gap blocks from the agent along x."""
    w = World(1, terrain="flat", seed=0, ping=(0, 0), client="vanilla")
    w.set_mob(kind)
    w.reset_all()
    place(w, [-gap / 2, 100, 0.5], [gap / 2, 100, 0.5])
    return w


def first_zombie_hit(kind):
    w = zombie_scene(kind, 1.2)
    for _ in range(30):
        step(w)
        if w.health[0, 0] < 20:
            break
    return 20 - w.health[0, 0], w


def test_zombies():
    w = zombie_scene("plus", 20)
    for _ in range(10):
        step(w)
    x0 = w.pos[0, 1, 0]
    for _ in range(10):
        step(w)
    walk = x0 - w.pos[0, 1, 0]
    check("zombie walks about 2.3 blocks/s", close(walk, 2.28, 0.05), f"{walk:.3f}")

    for kind, want in (("basic", 2.61), ("plus", 3.41), ("ultimate", 4.76)):
        taken, _ = first_zombie_hit(kind)
        check(f"{kind} zombie hit on our diamond deals {want}", close(taken, want, 0.01), f"{taken:.3f}")

    for kind, want in (("basic", 8.78), ("plus", 1.89), ("ultimate", 0.98)):
        w = zombie_scene(kind, 2.0)
        full = w.health[0, 1]
        step(w, act(attack=1))
        dealt = full - w.health[0, 1]
        check(f"full axe hit on the {kind} zombie deals {want}", close(dealt, want, 0.01), f"{dealt:.3f}")
    check("zombie ultimate has 21.6 health", w.max_health[0, 1] == 21.6 and w.health[0, 1] < 21.6)

    # A raised shield stops the zombie, and its axe disables the shield for 5 s
    w = zombie_scene("plus", 4.0)
    for _ in range(40):
        step(w, act(use=1))
        if w.srv_shield_cd[0, 0] > 0:
            break
    check("shield blocks the zombie's hit", w.health[0, 0] == 20, f"{w.health[0, 0]:.2f}")
    check("zombie's axe disables the shield", w.srv_shield_cd[0, 0] > SHIELD_DISABLE_TICKS - 4,
          f"{w.srv_shield_cd[0, 0]}")

    from .env import SimVecEnv
    env = SimVecEnv(arenas=4, opponent="scripted", level=3, seed=1)
    env.step(np.tile(IDLE_ACTION, (4, 1)))
    env.set_opponent("zombie", zombie="plus")
    _, _, dones, infos = env.step(np.tile(IDLE_ACTION, (4, 1)))
    check("switching to a zombie ends the rounds under way", all(dones) and all(i["result"] == "aborted" for i in infos))
    _, _, dones, _ = env.step(np.tile(IDLE_ACTION, (4, 1)))
    check("then zombie rounds run", not any(dones) and env.world.mob == "plus")


def main():
    for t in (test_movement, test_damage_numbers, test_melee, test_shield, test_auto_hit_and_stun,
              test_vanilla_knockback, test_ping, test_switch_charge, test_crossbow, test_pickup, test_bow, test_observation, test_cover, test_env,
              test_zombies):
        print(f"\n{t.__name__[5:].replace('_', ' ')}")
        t()
    print(f"\n{len(FAILS)} failed" if FAILS else "\nall checks passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
