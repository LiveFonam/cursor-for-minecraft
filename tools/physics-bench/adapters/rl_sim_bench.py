#!/usr/bin/env python3
"""Physics bench adapter for therohero/rl-minecraft-ai (training/sim, Rust).

Run on Linux (or WSL) with the system python3 (no numpy needed):
    python3 tools/physics-bench/adapters/rl_sim_bench.py

It expects the therohero/rl-minecraft-ai clone in tools/physics-bench/ext/rl-minecraft-ai and its mc_pvp_sim server
built into the same cargo target folder, RL_SIM_TARGET (default ~/.cache/rl-sim-target).

What it does
1. Builds (if needed) the harness in adapters/rl-sim-harness. The harness
   compiles the clone's own src/*.rs files unchanged and drives the sim's real
   Arena::step, so it can place players, set kits, armour and health, and read
   exact positions, velocities and health. The UDP protocol only returns
   normalised, ping-delayed observations and cannot place players, so the
   scenarios go through the harness.
2. Runs every scenario in adapters/SCENARIOS.txt through the harness.
3. Measures speed two ways: the harness stepping N arenas in process (rayon,
   same as the server), and the real mc_pvp_sim UDP server driven by a plain
   Python client speaking its wire protocol (10 floats per player per step).
4. Writes results/rl-minecraft-ai.json.

The sim server is started on UDP port 47123, its PID is saved to
cache/rl-sim/sim.pid and only that PID is killed afterwards.
"""
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time

BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLONE = BENCH + "/ext/rl-minecraft-ai"
SIM_SRC = CLONE + "/training/sim"
HARNESS_DIR = BENCH + "/adapters/rl-sim-harness"
TARGET = os.environ.get("RL_SIM_TARGET", os.path.expanduser("~/.cache/rl-sim-target"))
HARNESS = TARGET + "/release/rl_sim_harness"
SIM = TARGET + "/release/mc_pvp_sim"
WORK = BENCH + "/cache/rl-sim"
OUT = BENCH + "/results/rl-minecraft-ai.json"
PORT = 47123
CARGO = shutil.which("cargo") or os.path.expanduser("~/.cargo/bin/cargo")

HARNESS_BATCHES = [1, 16, 64, 256, 1024, 4096, 8192, 16384, 32768]
UDP_BATCHES = [1, 64, 256, 1024]
SPEED_SECONDS = 3.0


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def build_harness():
    src = HARNESS_DIR + "/src/main.rs"
    if os.path.exists(HARNESS) and os.path.getmtime(HARNESS) > os.path.getmtime(src):
        return
    log("building harness")
    env = dict(os.environ, CARGO_TARGET_DIR=TARGET)
    subprocess.run(["nice", "-n", "10", CARGO, "build", "--release", "-j", "4"],
                   cwd=HARNESS_DIR, env=env, check=True)


def harness(*args):
    out = subprocess.run([HARNESS, *args], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def loadavg():
    with open("/proc/loadavg") as f:
        return f.read().split()[:3]


# ---------------------------------------------------------------- UDP client
HDR = struct.Struct("<BBIHH")
MSG_HELLO_REQ, MSG_HELLO_RESP, MSG_ACTION, MSG_STATE = 1, 2, 3, 4
MAX_PAYLOAD = 60_000


def wire_version():
    with open(SIM_SRC + "/src/protocol.rs") as f:
        return int(re.search(r"WIRE_VERSION: u8 = (\d+)", f.read()).group(1))


def frames(wv, msg_type, seq, payload):
    chunks = [payload[i:i + MAX_PAYLOAD] for i in range(0, len(payload), MAX_PAYLOAD)] or [b""]
    return [HDR.pack(msg_type, wv, seq, i, len(chunks)) + c for i, c in enumerate(chunks)]


def recv_msg(sock, want_type, want_seq):
    frags = {}
    while True:
        data = sock.recv(65_536)
        if len(data) < HDR.size:
            continue
        t, _v, seq, idx, cnt = HDR.unpack_from(data)
        if t != want_type or (want_seq is not None and seq != want_seq):
            continue
        frags[idx] = data[HDR.size:]
        if len(frags) == cnt:
            return b"".join(frags[i] for i in range(cnt))


def action_payloads(n_slots, period=52):
    """Scripted fight actions, same pattern as the harness speed test:
    forward + sprint, weaving yaw and strafe, jump every 20 ticks, swing every 13."""
    import math
    pays = []
    for t in range(period):
        row = []
        for s in range(n_slots):
            i = s % 2
            row += [0.3 * math.sin(t * 0.05), 1.0, 0.08 * math.sin(t * 0.1 + i), 0.0,
                    1.0 if t % 20 == 0 else 0.0, 1.0 if t % 13 == i else 0.0, 1.0, 0.0, 0.0, 0.0]
        pays.append(struct.pack("<%df" % len(row), *row))
    return pays


def udp_speed(n_arenas, seconds):
    os.makedirs(WORK, exist_ok=True)
    wv = wire_version()
    logf = open(WORK + "/sim-server-%d.log" % n_arenas, "w")
    proc = subprocess.Popen([SIM, "--port", str(PORT), "--arenas", str(n_arenas), "--seed", "1"],
                            stdout=logf, stderr=logf)
    with open(WORK + "/sim.pid", "w") as f:
        f.write(str(proc.pid))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16 * 1024 * 1024)
    addr = ("127.0.0.1", PORT)
    try:
        sock.settimeout(0.5)
        hello = None
        deadline = time.time() + 20
        while hello is None and time.time() < deadline:
            for fr in frames(wv, MSG_HELLO_REQ, 0, b""):
                sock.sendto(fr, addr)
            try:
                hello = json.loads(recv_msg(sock, MSG_HELLO_RESP, None))
            except socket.timeout:
                pass
        if hello is None:
            raise RuntimeError("no hello from sim")
        n_slots = hello["num_arenas"] * hello["players_per_arena"]
        obs_bytes = n_slots * hello["obs_floats_per_slot"] * 4
        pays = action_payloads(n_slots)
        sock.settimeout(0.25)
        seq = 1
        retrans = 0

        def txn(seq, payload):
            nonlocal retrans
            frs = frames(wv, MSG_ACTION, seq, payload)
            while True:
                for fr in frs:
                    sock.sendto(fr, addr)
                try:
                    got = recv_msg(sock, MSG_STATE, seq)
                    assert len(got) == obs_bytes, (len(got), obs_bytes)
                    return
                except socket.timeout:
                    retrans += 1

        for _ in range(50):  # warm-up
            txn(seq, pays[seq % len(pays)])
            seq += 1
        retrans = 0
        steps = 0
        t0 = time.perf_counter()
        while True:
            txn(seq, pays[seq % len(pays)])
            seq += 1
            steps += 1
            if steps % 8 == 0 and time.perf_counter() - t0 >= seconds:
                break
        el = time.perf_counter() - t0
        return {"arenas": n_arenas, "steps": steps, "seconds": round(el, 3),
                "arena_ticks_per_s": round(n_arenas * steps / el, 1),
                "env_steps_per_s": round(steps / el, 1), "retransmits": retrans,
                "obs_floats_per_slot": hello["obs_floats_per_slot"]}
    finally:
        sock.close()
        os.kill(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait()
        logf.close()
        os.remove(WORK + "/sim.pid")


def port_free(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


# ---------------------------------------------------------------- main
def main():
    os.makedirs(WORK, exist_ok=True)
    build_harness()
    commit = subprocess.run(["git", "-c", "safe.directory=*", "-C", CLONE, "log", "-1", "--format=%H %cd"],
                            capture_output=True, text=True).stdout.strip()

    log("scenarios")
    run0 = harness("scenarios", "--inaccuracy", "0")
    run1 = harness("scenarios", "--inaccuracy", "1")
    s0 = run0["scenarios"]
    sc = {}
    for k in ["walk", "sprint", "sprint_jump", "stop"]:
        sc[k] = {"d": s0[k]["d"], "y": s0[k]["y"], "a_sprinting_per_tick": s0[k]["a_sprinting_per_tick"]}
    sc["stop"]["stop_distance_after_release"] = round(s0["stop"]["d"][40] - s0["stop"]["d"][20], 6)
    for k in ["kb_still", "kb_sprint", "kb_sprint_held"]:
        sc[k] = s0[k]
    for k in ["dmg_full", "dmg_half", "dmg_quarter", "dmg_crit", "dmg_armor", "dmg_prot", "dmg_axe"]:
        sc[k] = s0[k]
    sc["shield_raise"] = s0["shield_raise"]
    sc["shield_disable"] = s0["shield_disable"]
    b = s0["bow_full"]
    g = s0["bow_full_grounded"]
    b1 = run1["scenarios"]["bow_full"]
    sc["bow_full"] = {
        "speed0": b["speed0"],
        "path": [[p[0], p[1]] for p in b["path_xyz"]],
        "launch_vel": b["launch_vel"],
        "first_tick_displacement": b["first_tick_displacement"],
        "bow_draw_seconds_at_release": b["bow_draw_seconds_at_release"],
        "grounded_run_arrow_removed_after_ticks": g["arrow_removed_after_ticks"],
        "grounded_run_path": [[p[0], p[1]] for p in g["path_xyz"]],
        "default_spread_run": {"projectile_inaccuracy": 1.0, "speed0": b1["speed0"],
                               "launch_vel": b1["launch_vel"], "path_xyz_tick30": b1["path_xyz"][-1]},
    }

    log("harness speed")
    la_before = loadavg()
    hs = []
    for n in HARNESS_BATCHES:
        runs = [harness("speed", "--arenas", str(n), "--seconds", str(SPEED_SECONDS)) for _ in range(2)]
        best = max(runs, key=lambda r: r["arena_ticks_per_s"])
        best["all_runs_arena_ticks_per_s"] = [round(r["arena_ticks_per_s"], 1) for r in runs]
        best["arena_ticks_per_s"] = round(best["arena_ticks_per_s"], 1)
        hs.append(best)
        log(n, best["all_runs_arena_ticks_per_s"])

    log("udp speed")
    us = []
    if port_free(PORT):
        for n in UDP_BATCHES:
            r = udp_speed(n, SPEED_SECONDS)
            us.append(r)
            log(n, r)
    else:
        us.append({"error": "port %d busy, UDP speed skipped" % PORT})
    la_after = loadavg()

    best_h = max(hs, key=lambda r: r["arena_ticks_per_s"])
    one_h = [r for r in hs if r["arenas"] == 1][0]
    ok_udp = [r for r in us if "arena_ticks_per_s" in r]
    best_u = max(ok_udp, key=lambda r: r["arena_ticks_per_s"]) if ok_udp else None
    one_u = [r for r in ok_udp if r["arenas"] == 1]
    hardware = ("Intel Core i5-13500H (12 cores, 16 threads), CPU only, WSL2 Ubuntu, rayon pool of %d threads. "
                "The machine was shared with 7 running training jobs (load average %s before and %s after), "
                "so these are lower bounds and noisy."
                % (best_h["rayon_threads"], "/".join(la_before), "/".join(la_after)))
    speed = {
        "arena_ticks_per_s": best_h["arena_ticks_per_s"],
        "batch": best_h["arenas"],
        "hardware": hardware,
        "method": ("In process: the harness builds N Arena objects from the sim's own code (default config, "
                   "sword kit, random terrain, ping on) and calls Arena::step on all of them each tick, "
                   "with rayon par_iter_mut from 8 arenas up exactly like server.rs, observations included. "
                   "Scripted actions: forward + sprint, weaving yaw and strafe, jump every 20 ticks, swing every 13. "
                   "Each batch ran twice for %.0f s after 50 warm-up ticks, best run kept." % SPEED_SECONDS),
        "batch1_arena_ticks_per_s": one_h["arena_ticks_per_s"],
        "batch_note": ("Throughput was still rising at the largest batch tried (%d arenas), so the true best batch "
                       "may be larger. Batch 1 runs serially on one thread and beats batches 16 to 256, where rayon "
                       "hands work to a pool fighting the training jobs for cores." % HARNESS_BATCHES[-1]
                       if best_h["arenas"] == HARNESS_BATCHES[-1] else
                       "Best batch is inside the tested range %s." % HARNESS_BATCHES),
        "harness_sweep": hs,
        "udp_server": {
            "method": ("End to end through the real mc_pvp_sim binary on UDP 127.0.0.1:%d, one server per batch "
                       "size, driven by a plain Python client (no numpy) sending one MSG_ACTION of 10 floats per "
                       "player and reading the whole MSG_STATE reply each step, %.0f s per batch." % (PORT, SPEED_SECONDS)),
            "best_arena_ticks_per_s": best_u["arena_ticks_per_s"] if best_u else None,
            "best_batch": best_u["arenas"] if best_u else None,
            "batch1_arena_ticks_per_s": one_u[0]["arena_ticks_per_s"] if one_u else None,
            "sweep": us,
        },
    }

    notes = [
        "All scenarios ran through a small Rust harness (adapters/rl-sim-harness) that compiles the clone's "
        "src/*.rs unchanged via #[path] and calls the sim's real Arena::step. The UDP protocol cannot place "
        "players and only returns normalised, ping-delayed observations, so it was used for the speed test only.",
        "Bench config for the scenarios: flat terrain (terrain_flat_only), arena_radius 1000 so the rim clamp never "
        "acts, ping 0 with no jitter, natural_regen off, match time 1e6 s. Players are placed by writing their "
        "position, yaw, held item, armour and health (1000) between ticks, then 10 idle ticks settle them.",
        "Tick order inside the sim: input then gravity then move then drag for each player, then melee. So knockback "
        "is the velocity B holds at the end of the hit tick, and A's movement during the hit tick counts as a_before.",
        "Movement: A faces +X, B stands 30 blocks to the side. d and y are A's feet after k whole ticks. "
        "The sim applies gravity before the move, so a jump's first tick rises 0.3332 and the apex is 0.832 blocks.",
        "Knockback: decisions every tick. kb_sprint attacks on the first tick whose start distance is at most 2.8 "
        "(dist_at_decision), dist is the distance when the swing resolves after that tick's movement. In kb_sprint A "
        "keeps W held but lets go of sprint after the hit. In kb_sprint_held A holds W + sprint all 100 ticks and "
        "swings when 13+ ticks have passed and the start distance is at most 2.8. a_sprinting_at_swing is the "
        "sprint flag the swing used, read by running the sim's own apply_input on a copy of A for that tick. "
        "a_sprint_after is A's flag right after the hit tick, a_sprint_next_tick one tick later.",
        "Damage: health lost by B with B at 1000 health. dmg_half and dmg_quarter swing at the air on tick 0 "
        "(A turned to face away) and hit 6 or 3 ticks later facing B. dmg_crit jumps from rest at tick 0 and swings "
        "on the first tick that starts airborne with fall distance above 0, with pitch aimed at B's body centre "
        "because a pitch 0 ray from the top of the jump passes over B. dmg_prot uses EPF 16 (Protection IV x 4).",
        "Shields: B gets an off hand shield and holds use_item while holding the sword. shield_raise is one fresh "
        "trial per k. shield_disable: B raises for 20 ticks, A lands a charged axe hit, then in fresh trials A swings "
        "the axe again k ticks later while B keeps holding use. disable_ticks is the first k whose hit is blocked.",
        "Bow: draw 25 ticks (the sim caps the draw at 1.0 s), release on tick 25. speed0 is the launch velocity from "
        "the sim's own apply_input + projectile::spawn run on a copy of A that tick. The sim applies drag and gravity "
        "before the arrow's first move, so the first tick covers first_tick_displacement. For the 30 tick path A is "
        "lifted to y 200 (standing, zero velocity) on the release tick so the arrow never meets the floor. The "
        "grounded run shows the same shot on the floor, where the arrow is removed when it hits the ground. "
        "Scenario runs use projectile_inaccuracy 0 (no random spread). default_spread_run repeats it with the "
        "sim default 1.0.",
        "Version: clone commit %s, harness and sim built with the sim's release profile (lto, codegen-units 1)." % commit,
    ]

    result = {
        "contestant": "rl-minecraft-ai",
        "version": commit,
        "scenarios": sc,
        "unsupported": {},
        "speed": speed,
        "notes": notes,
        "sim_config_used_for_scenarios": run0["config"],
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    log("wrote", OUT)


if __name__ == "__main__":
    main()
