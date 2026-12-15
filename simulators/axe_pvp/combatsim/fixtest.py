"""Checks for the source read fixes (constants.sim_fix), each off unless its variable is 1.

    uv run python -m combatsim.fixtest

1. Off by default: a World built with no variable has every fix off.
2. MCSIM_CHASER_CLOSE: against a still bot, real zombie apex stood 1.2 to 1.3 center to center 10 ticks after each
   hit (76 hits, never past 2.42). With the fix the simulator's later hits come closer than without it.
3. MCSIM_SRV_VELOCITY: the server copy decays 0.98 a tick and snaps to 0 under 0.003.
4. MCSIM_CHASER_GOAL: a zombie whose goal is off never attacks and stands still.
5. MCSIM_KB_SERVER gives a standing bot the measured (0.218, 0.275) packet 1 or 2 ticks after a mob hit, MCSIM_CHASER_AI
   reproduces the first move at the 20 tick gate and the restart hits under 20 ticks, its re-path ends where vanilla's
   does, MCSIM_PLAYER_FIX keeps the attacker's speed, resets the switch charge with the packet and never shows a 0 tick
   old position, and MCSIM_SIM_V2 turns them all on.
"""

import math
import os

import numpy as np

FIXES = ("MCSIM_CHASER_CLOSE", "MCSIM_CHASER_GOAL", "MCSIM_SRV_VELOCITY", "MCSIM_KB_SERVER", "MCSIM_CHASER_AI",
         "MCSIM_PLAYER_FIX", "MCSIM_SIM_V2", "MCSIM_GAD_ATTR", "MCSIM_TRACKER_DIRTY", "MCSIM_CHASER_AIR",
         "MCSIM_SIM_SHIELD_CARRY", "MCSIM_TRACKER_HOLD")


def env_with(zombie="apex", arenas=64, **on):
    for k in FIXES:
        os.environ.pop(k, None)
    for k, v in on.items():
        os.environ[f"MCSIM_{k}"] = "1" if v else "0"
    os.environ["MCSIM_CHASER_BOX"] = "1"
    from .env import SimVecEnv
    return SimVecEnv(arenas=arenas, opponent="zombie", zombie=zombie, level=0, seed=3)


def later_hit_gap(env, steps=600):
    """Mean distance 10 ticks after the second and later hits on a still bot."""
    idle = np.tile(env.idle_action, (env.num_envs, 1))
    env.reset()
    n = np.zeros(env.num_envs, int)
    pend, after = [], []
    for step in range(steps):
        _, _, d, infos = env.step(idle)
        for i, inf in enumerate(infos):
            if d[i]:
                n[i] = 0
                pend = [p for p in pend if p[0] != i]
            elif inf["taken"] > 0:
                n[i] += 1
                if n[i] > 1:
                    pend.append((i, step + 5))
        for p in [p for p in pend if p[1] == step]:
            after.append(infos[p[0]]["dist"])
            pend.remove(p)
    return float(np.mean(after)), float(np.mean(np.array(after) > 2.6))


def check_off():
    env = env_with()
    w = env.world
    assert not (w.chaser_close or w.chaser_goal or w.srv_velocity), "a fix is on by default"
    assert not (w.gad_attr or w.tracker_dirty or w.chaser_air or w.tracker_hold), "a later fix is on by default"
    print("off by default: every fix off")
    return later_hit_gap(env)


def check_close(base):
    gap, far = later_hit_gap(env_with(CHASER_CLOSE=True))
    assert gap < base[0] - 0.05 and far < 0.01, (gap, far, base)
    print(f"chaser close: later hits 10 ticks after at {gap:.2f} against {base[0]:.2f} without (real 1.2 to 1.3)")


def check_srv_velocity():
    env = env_with(SRV_VELOCITY=True)
    w = env.world
    w.srv_vel[:] = 0.0
    w.srv_vel[0, 0] = [0.5, 0.0, 0.0]
    w.srv_vel[1, 0] = [0.002, 0.0, 0.001]
    w.server_tick()
    assert abs(w.srv_vel[0, 0, 0] - 0.49) < 1e-9 and w.srv_vel[1, 0, 0] == 0.0
    print("server velocity: 0.98 a tick, snaps to 0 under 0.003")


def check_goal():
    env = env_with(CHASER_GOAL=True)
    w = env.world
    env.reset()
    w.goal_on[:] = False
    w.goal_check[:] = 0
    w.mob_cd[:] = 0
    before = w.events.copy()
    w.zombie_tick()
    assert not w.c_fwd[:, 1].any(), "a zombie with its goal off walked"
    assert (w.events == before).all(), "a zombie with its goal off attacked"
    print("chaser goal: off means still and no attack, back after 20 ticks of the right parity")


def still_run(w, ticks=300, health=1000.0):
    """Ticks a world with an idle bot that cannot die: per arena the ticks of the bot's health drops, the mob's first
    move tick, and the knockback packet (kb_vel) at each hit. Column 0 is the bot."""
    w.health[:, 0] = health
    w.mob_hp_prev[:] = w.health[:, 1]
    A = w.A
    hits = [[] for _ in range(A)]
    packets = [[] for _ in range(A)]
    first_move = np.full(A, -1)
    start = w.pos[:, 1].copy()
    for t in range(ticks):
        before = w.health[:, 0].copy()
        w.tick()
        hit = w.health[:, 0] < before - 0.01
        for i in np.flatnonzero(hit):
            hits[i].append(t)
            packets[i].append(w.kb_vel[i, 0].copy())
        moved = (first_move < 0) & (np.hypot(w.pos[:, 1, 0] - start[:, 0], w.pos[:, 1, 2] - start[:, 2]) > 0.02)
        first_move[moved] = t
    return hits, packets, first_move


def check_kb_server():
    """Ledger row 1: a mob's hit sends the server copy's velocity after one server travel step, (0.218, 0.275) for a
    standing bot (packet logged on this server), and the client moves 1 or 2 ticks after the health drop."""
    env = env_with(KB_SERVER=True)
    w = env.world
    env.reset()
    w.health[:, 0] = 1000.0
    delays, horiz, vert = [], [], []
    pending = {}
    for t in range(400):
        before = w.health[:, 0].copy()
        w.tick()
        for i in np.flatnonzero(w.health[:, 0] < before - 0.01):
            v = w.kb_vel[i, 0]
            horiz.append(math.hypot(v[0], v[2]))
            vert.append(v[1])
            pending[i] = t
        for i in [i for i, t0 in pending.items() if math.hypot(w.vel[i, 0, 0], w.vel[i, 0, 2]) > 0.05]:
            delays.append(t - pending.pop(i))
    horiz, vert, delays = np.array(horiz), np.array(vert), np.array(delays)
    assert len(horiz) > 100, len(horiz)
    assert abs(np.median(horiz) - 0.4 * 0.6 * 0.91) < 0.01, np.median(horiz)
    assert abs(np.median(vert) - (0.4 - 0.0784 / 2 - 0.08) * 0.98) < 0.005, np.median(vert)
    assert set(np.unique(delays)) <= {1, 2} and len(delays) > 50, (np.unique(delays), len(delays))
    print(f"kb server: a standing bot gets ({np.median(horiz):.3f}, {np.median(vert):.3f}) a tick, {sorted(set(delays))} "
          f"ticks after the health drop (real 0.218, 0.275, 1 tick after the hurt event)")


def check_chaser_ai():
    """Ledger rows 3 and 6 against a still bot: the first move waits for the 20 tick canUse gate in most rounds (real
    median 20 to 21 of 60 rounds, 10% earlier, 3% at 38 to 40), hit intervals average 20 with restart hits under 20
    (real 20.5 mean, 11% to 19% under 20), and a mob whose goal is off stands still and never attacks."""
    env = env_with(CHASER_AI=True)
    w = env.world
    assert w.chaser_close, "the goal cycle includes the 0.45 waypoint rule"
    env.reset()
    hits, _, first_move = still_run(w)
    fm = first_move[first_move >= 0]
    assert len(fm) >= 60, len(fm)
    assert 18 <= np.median(fm) <= 24, np.median(fm)
    assert (fm < 18).mean() <= 0.35 and (fm >= 36).mean() <= 0.2, ((fm < 18).mean(), (fm >= 36).mean())
    iv = np.concatenate([np.diff(h) for h in hits if len(h) > 1])
    assert 18.0 <= iv.mean() <= 22.5, iv.mean()
    assert 0.03 <= (iv < 20).mean() <= 0.45 and iv.min() >= 9, ((iv < 20).mean(), iv.min())
    # off means still and silent
    env.reset()
    w.goal_on[:] = False
    w.stroll[:] = np.nan
    w.no_action[:] = 1000  # not hurt for 5 s, so no random stroll either
    w.goal_check[:] = 0
    w.target_on[:] = True
    before = w.events.copy()
    w.zombie_tick()
    assert not w.c_fwd[:, 1].any(), "a mob with its goal off walked"
    assert (w.events == before).all(), "a mob with its goal off attacked"
    print(f"chaser ai: first move median {np.median(fm):.0f} ticks ({(fm < 18).mean():.0%} early, {(fm >= 36).mean():.0%} "
          f"late), hits every {iv.mean():.1f} ticks with {(iv < 20).mean():.0%} restart hits under 20, off means still")


def check_new_path():
    """Ledger row 5: where a re-path (reach 1) ends."""
    env = env_with(CHASER_AI=True)
    w = env.world
    env.reset()
    me = w.pos[:, 1].copy()
    them = w.pos[:, 0].copy()
    me[:, [0, 2]] = 0.3
    them[:, [0, 2]] = [4.4, 0.6]  # along the x axis, 4 blocks away
    m = np.ones(w.A, dtype=bool)
    w.has_path[:] = False
    w.new_path(m, them, me, reach=1)
    assert (w.path_goal[0] == [3.5, 0.5]).all(), w.path_goal[0]  # the side block on the mob's side
    them[:, [0, 2]] = [4.4, 4.6]  # a diagonal approach
    w.has_path[:] = False
    w.new_path(m, them, me, reach=1)
    assert (w.path_goal[0] == [4.5, 4.5]).all(), w.path_goal[0]  # our block itself
    me[:, [0, 2]] = [3.3, 4.6]  # already next to us
    w.has_path[:] = False
    w.new_path(m, them, me, reach=1)
    assert (w.path_goal[0] == [3.5, 4.5]).all(), w.path_goal[0]  # its own block
    w.new_path(m, them, me, reach=1)
    assert (w.path_goal[0] == [3.5, 4.5]).all(), "an unfinished re-path for the same block is kept"
    w.has_path[:] = False
    w.new_path(m, them, me, reach=0)
    assert (w.path_goal[0] == [4.5, 4.5]).all(), w.path_goal[0]  # the goal's start paths into our block
    print("new path: side block on an axis approach, our block on a diagonal, own block when next to us, our block at the start")


def check_player_fix():
    """Ledger rows 15, 14 and 24: no 0.6 slowdown of the attacker's own client after a sprint hit, the server charge
    restarts with the switch packet, a client never sees a position 0 ticks old."""
    from . import combat
    from .constants import AXE
    for fix in (False, True):
        for k in FIXES + ("MCSIM_KB_SERVER", "MCSIM_CHASER_AI", "MCSIM_PLAYER_FIX"):
            os.environ.pop(k, None)
        if fix:
            os.environ["MCSIM_PLAYER_FIX"] = "1"
        from .env import SimVecEnv
        env = SimVecEnv(arenas=4, opponent="scripted", level=0, seed=3, ping=(0, 0))  # no simulated ping, acts at once
        w = env.world
        env.reset()
        w.vel[:, 0] = [0.28, 0.0, 0.0]
        w.pos[:, 1] = w.pos[:, 0] + [2.0, 0.0, 0.0]
        m = np.ones(4, dtype=bool)
        combat.melee(w, 0, m, np.full(4, AXE), np.full(4, 30), np.ones(4, dtype=bool), np.zeros(4, dtype=bool))
        assert abs(w.vel[0, 0, 0] - (0.28 if fix else 0.28 * 0.6)) < 1e-9, (fix, w.vel[0, 0, 0])
        # a weapon switch: both charges equal after the first tick with the fix, the server one tick behind without
        env.reset()
        a = np.tile(env.idle_action, (4, 1))
        a[:, 8] = 2  # the sword
        env.step(a)
        assert (w.tss[:, 0] == 2).all(), w.tss[:, 0]  # a step is 2 ticks
        assert (w.srv_tss[:, 0] == (2 if fix else 1)).all(), (fix, w.srv_tss[:, 0])
        # the seen position of the other side is never this tick's
        env.reset()
        for t in range(12):
            w.pos[:, :, 0] += 0.1
            w.tick()
            now = w.pos[:, 1, 0]
            seen = w.seen_pos[:, 0, 0]
            if fix:
                assert (seen < now - 1e-9).all(), "a 0 tick old position was seen with the fix on"
    os.environ.pop("MCSIM_PLAYER_FIX", None)
    print("player fix: attacker keeps its speed after a sprint hit, switch resets both charges together, no 0 tick view")


def check_v2_profile():
    for k in FIXES + ("MCSIM_KB_SERVER", "MCSIM_CHASER_AI", "MCSIM_PLAYER_FIX", "MCSIM_CHASER_BOX"):
        os.environ.pop(k, None)
    os.environ["MCSIM_SIM_V2"] = "1"
    from .env import SimVecEnv
    from .constants import chaser_box
    env = SimVecEnv(arenas=4, opponent="zombie", zombie="apex", level=0, seed=3)
    w = env.world
    assert chaser_box() and w.chaser_box and w.chaser_close and w.kb_server and w.chaser_ai and w.player_fix
    assert w.chaser_air and not w.gad_attr and not w.tracker_dirty, "the profile holds chaser air, not the other two"
    os.environ.pop("MCSIM_SIM_V2", None)
    print("v2 profile: MCSIM_SIM_V2 turns on the box reach, the 0.45 rule, kb server, chaser ai, the player fix and chaser air")


def mob_speed(w, ticks=(34, 48)):
    """Median speed of the mob over a window of ticks, in blocks a second, from an idle bot's world (gate at 20, so
    the mob walks from about tick 21 and the window sits after its acceleration and before the contact)."""
    env_steps = []
    for t in range(ticks[1]):
        before = w.pos[:, 1].copy()
        w.tick()
        if t >= ticks[0]:
            env_steps.append(np.hypot(w.pos[:, 1, 0] - before[:, 0], w.pos[:, 1, 2] - before[:, 2]) * 20)
    return float(np.median(np.array(env_steps)))


def check_gad_attr():
    """Gad walks 3.57 blocks a second as it was and 3.37 with MCSIM_GAD_ATTR (the bridge's attribute, squared like apex).
    The real Gad walked 3.33 to 3.45 in every trace and script."""
    speeds = {}
    for on in (False, True):
        env = env_with(zombie="gad", arenas=32, CHASER_AI=True, GAD_ATTR=on)
        w = env.world
        env.reset()
        w.health[:, 0] = 1000.0
        speeds[on] = mob_speed(w)
    assert 3.5 <= speeds[False] <= 3.65, speeds
    assert 3.3 <= speeds[True] <= 3.45, speeds
    env = env_with(zombie="apex", arenas=32, CHASER_AI=True, GAD_ATTR=True)
    env.reset()
    env.world.health[:, 0] = 1000.0
    apex = mob_speed(env.world)
    assert 2.5 <= apex <= 2.7, apex  # apex is untouched
    print(f"gad attr: Gad walks {speeds[False]:.2f} blocks a second without, {speeds[True]:.2f} with (real 3.33 to 3.45), apex {apex:.2f}")


def check_tracker_dirty():
    """With MCSIM_TRACKER_DIRTY the bot sees the mob 1 tick old on the tick its goal starts and on the tick it attacks
    (ServerEntity.sendChanges sends at once when the synched data changed), where the plain period gives 1 to 3."""
    ages = {}
    for on in (False, True):
        env = env_with(CHASER_AI=True, TRACKER_DIRTY=on)
        w = env.world
        env.reset()
        w.health[:, 0] = 1000.0
        fresh, events = 0, 0
        for t in range(160):
            prev = w.pos[:, 1].copy()
            goal_before = w.goal_on.copy()
            hp_before = w.health[:, 0].copy()
            w.tick()
            event = (w.goal_on & ~goal_before) | (w.health[:, 0] < hp_before - 0.01)
            for i in np.flatnonzero(event):
                events += 1
                fresh += bool(np.allclose(w.seen_pos[i, 0], prev[i]))
        assert events > 40, events
        ages[on] = fresh / events
    assert ages[True] == 1.0, ages
    assert ages[False] < 0.7, ages
    print(f"tracker dirty: the mob is seen 1 tick old at every goal start and attack ({ages[True]:.0%}), "
          f"{ages[False]:.0%} with the plain 3 tick period")


def check_tracker_hold():
    """MCSIM_TRACKER_HOLD: the bot's view of the mob never steps back in time. With TRACKER_DIRTY alone, an early send on a
    tick whose plain period would show a 2 tick old position is followed by a 3 tick old one on the next tick (the view
    goes back a tick), which one ordered connection cannot do. With the hold the age only grows by 1 a tick between
    sends, and with no early send the hold changes nothing."""
    backs, seen_ages = {}, {}
    for dirty, hold in ((True, False), (True, True), (False, True), (False, False)):
        env = env_with(CHASER_AI=True, TRACKER_DIRTY=dirty, TRACKER_HOLD=hold)
        w = env.world
        env.reset()
        w.health[:, 0] = 1000.0
        assert w.tracker_hold == hold
        prev = w.seen_t[:, 0].copy()
        back, ages = 0, []
        for t in range(200):
            w.tick()
            back += int((w.seen_t[:, 0] < prev).sum())
            ages.append(w.T - w.seen_t[:, 0])
            prev = w.seen_t[:, 0].copy()
        backs[(dirty, hold)] = back
        seen_ages[(dirty, hold)] = np.concatenate(ages)
    assert backs[(True, False)] > 0, backs
    assert backs[(True, True)] == 0 and backs[(False, True)] == 0 and backs[(False, False)] == 0, backs
    assert np.array_equal(seen_ages[(False, True)], seen_ages[(False, False)]), "the hold changed a plain period view"
    assert seen_ages[(True, True)].max() <= 3, "a held view over 3 ticks old"
    print(f"tracker hold: {backs[(True, False)]} backward steps of the mob view with TRACKER_DIRTY alone, 0 with the "
          f"hold, the plain period untouched")


def check_chaser_air():
    """MCSIM_CHASER_AIR: an airborne mob at its gate does not start its goal unless the box reaches (then it attacks
    with no path), its path cannot complete in the air, and a re-path in the air fails and waits 15 ticks more."""
    from .constants import GOAL_CHECK_GAP, REPATH_MIN, REPATH_FAILED
    env = env_with(arenas=16, CHASER_AI=True, CHASER_AIR=True)
    w = env.world
    env.reset()
    w.health[:, 0] = 1000.0
    w.goal_on[:] = False
    w.goal_check[:] = GOAL_CHECK_GAP
    w.target_on[:] = True
    w.pos[:, 1] = w.pos[:, 0] + [6.0, 0.5, 0.0]  # 6 blocks away, half a block up
    w.on_ground[:, 1] = False
    w.zombie_tick()
    full = ((w.mob_clock + np.arange(w.A)) % 2) == 0
    assert full.any() and not w.goal_on.any(), "an airborne mob out of reach started its goal"
    assert (w.goal_check[full] == 0).all(), "the gate was not consumed"
    # in reach: a pathless start, one attack, the stop on the next full tick
    env.reset()
    w.health[:, 0] = 1000.0
    w.goal_on[:] = False
    w.goal_check[:] = GOAL_CHECK_GAP
    w.target_on[:] = True
    w.pos[:, 1] = w.pos[:, 0] + [1.5, 0.5, 0.0]
    w.on_ground[:, 1] = False
    before = w.health[:, 0].copy()
    w.zombie_tick()
    started = w.goal_on.copy()
    assert started.any() and not w.has_path[started].any(), "an airborne start got a path"
    assert (w.health[started, 0] < before[started]).all(), "the pathless start did not attack"
    w.zombie_tick()
    w.zombie_tick()
    assert not w.goal_on[started].any(), "a pathless goal did not stop"
    # no path completion and no re-path in the air
    env.reset()
    w.goal_on[:] = True
    w.has_path[:] = True
    w.path_done[:] = False
    w.path_goal[:] = w.pos[:, 1][:, [0, 2]]  # standing on its last node
    w.repath_t[:] = 0
    w.pathed[:] = -100.0  # we moved far since the last path, so a re-path is due
    w.on_ground[:, 1] = False
    w.mob_cd[:] = 20
    blocks = w.path_block.copy()
    w.zombie_tick()
    assert not w.path_done.any(), "a path completed in the air"
    assert (w.path_block == blocks).all(), "a re-path happened in the air"
    tried = w.repath_t > 0  # arenas with a pillar between the two never re-path (no line of sight)
    assert tried.any() and (w.repath_t[tried] >= REPATH_MIN + REPATH_FAILED).all(), w.repath_t[tried].min()
    w.on_ground[:, 1] = True
    w.zombie_tick()
    assert w.path_done.all(), "a path did not complete on the ground"
    print("chaser air: no goal start in the air unless the box reaches (then pathless, one attack, stop), no path "
          "completion or re-path in the air, the failed re-path waits 15 more")


def check_shield_carry():
    """On the real server the winner keeps its shield cooldown into the next round (an item cooldown survives the teleport
    that ends a won round, a death clears it), and under the bridge's
    MCSIM_SHIELD_CARRY the bot client keeps counting the client's own count and the estimate of a surviving enemy's down
    through the reset too. The simulator has always carried the server's count for the survivor and started the client's
    count and the estimate at 0 (the bridge before its flag). With MCSIM_SIM_SHIELD_CARRY the survivor keeps both, less
    the 4 teleport ticks, and the dead side and the estimate of a dead enemy start at 0."""
    out = {}
    for carry in (False, True):
        w = env_with(arenas=2, SIM_SHIELD_CARRY=carry).world
        w.srv_shield_cd[:] = 60
        w.shield_cd[:] = 60
        w.ev_shield_cd[:] = 50
        w.health[1, 1] = 0.0  # arena 1: side 1 died, side 0 won. Arena 0: both alive (a timeout)
        w.reset(np.array([0, 1]))
        out[carry] = (w.srv_shield_cd.astype(int).tolist(), w.shield_cd.astype(int).tolist(), w.ev_shield_cd.astype(int).tolist())
    srv_off, cd_off, ev_off = out[False]
    srv_on, cd_on, ev_on = out[True]
    assert srv_off == [[56, 56], [56, 0]] and srv_on == srv_off, out  # the server's carry, flag or not
    assert cd_off == [[0, 0], [0, 0]] and ev_off == [[0, 0], [0, 0]], out  # without the flag the client forgets
    assert cd_on == [[56, 56], [56, 0]], out  # the survivor keeps its count, the dead side starts at 0
    assert ev_on == [[46, 46], [0, 46]], out  # the estimate of a dead enemy is 0, of a surviving one kept
    print("shield carry: after a reset the survivor's client count reads", cd_on[1], "with the flag against", cd_off[1],
          "without, the server's", srv_on[1], "either way, the estimate of the enemy", ev_on[1], "against", ev_off[1])


def main():
    base = check_off()
    env = env_with()
    w = env.world
    assert not (w.kb_server or w.chaser_ai or w.player_fix or w.shield_carry), "afix or the shield carry is on by default"
    check_close(base)
    check_srv_velocity()
    check_goal()
    check_kb_server()
    check_chaser_ai()
    check_new_path()
    check_player_fix()
    check_gad_attr()
    check_tracker_dirty()
    check_tracker_hold()
    check_chaser_air()
    check_shield_carry()
    check_v2_profile()
    for k in FIXES + ("MCSIM_CHASER_BOX", "MCSIM_KB_SERVER", "MCSIM_CHASER_AI", "MCSIM_PLAYER_FIX", "MCSIM_SIM_V2"):
        os.environ.pop(k, None)
    print("all source fix checks pass")


if __name__ == "__main__":
    main()
