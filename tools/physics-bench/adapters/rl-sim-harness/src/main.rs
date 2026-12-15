//! Physics bench harness for therohero/rl-minecraft-ai `training/sim`.
//!
//! The sim's own modules are compiled in unchanged (the `#[path]` lines point
//! at the clone in tools/physics-bench/ext/rl-minecraft-ai, relative to this file), so every number below comes from the sim's real
//! `Arena::step`. The harness only places players, sets their kit / armour /
//! health between ticks, picks each tick's 10-float action, and reads state.
//!
//! Usage:
//!   rl_sim_harness scenarios [--inaccuracy X]   -> JSON of every bench scenario
//!   rl_sim_harness speed --arenas N --seconds S -> JSON of arena ticks per second

#![allow(dead_code, unused_imports, unused_variables, unused_mut, unused_must_use)]

#[path = "../../../ext/rl-minecraft-ai/training/sim/src/arena.rs"]
mod arena;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/blocks.rs"]
mod blocks;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/collision.rs"]
mod collision;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/combat.rs"]
mod combat;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/config.rs"]
mod config;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/effects.rs"]
mod effects;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/kit.rs"]
mod kit;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/observation.rs"]
mod observation;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/physics.rs"]
mod physics;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/player.rs"]
mod player;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/projectile.rs"]
mod projectile;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/protocol.rs"]
mod protocol;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/server.rs"]
mod server;
#[path = "../../../ext/rl-minecraft-ai/training/sim/src/terrain.rs"]
mod terrain;

use std::f32::consts::PI;
use std::time::Instant;

use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use serde_json::{json, Value};

use arena::Arena;
use combat::Armor;
use config::SimConfig;
use kit::{Item, HOTBAR_SLOTS, ITEM_COUNT};
use physics::{Vec3, EYE_HEIGHT};
use player::{Player, FULLY_CHARGED};
use protocol::Action;

/// yaw that faces +X (forward = (-sin yaw, 0, cos yaw)).
const YAW_PX: f32 = -PI / 2.0;
/// yaw that faces -X.
const YAW_NX: f32 = PI / 2.0;
const BIG_HP: f32 = 1000.0;

fn r(x: f32) -> f64 {
    ((x as f64) * 1e6).round() / 1e6
}

fn hd(a: Vec3, b: Vec3) -> f32 {
    ((a.x - b.x).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

fn no_armor() -> Armor {
    Armor { points: 0.0, toughness: 0.0, protection_epf: 0.0, knockback_resistance: 0.0 }
}

/// 10-float action row equivalent: [move_x, move_z, yaw_d, pitch_d, jump,
/// attack, sprint, use_item, sneak, held_slot=0].
fn act(fwd: bool, sprint: bool, jump: bool, attack: bool, use_item: bool) -> Action {
    Action::from_wire(&[
        0.0,
        if fwd { 1.0 } else { 0.0 },
        0.0,
        0.0,
        if jump { 1.0 } else { 0.0 },
        if attack { 1.0 } else { 0.0 },
        if sprint { 1.0 } else { 0.0 },
        if use_item { 1.0 } else { 0.0 },
        0.0,
        0.0,
    ])
}

fn idle() -> Action {
    act(false, false, false, false, false)
}

/// Put a player on the flat floor at (x, 0, z) facing `yaw`, holding `held`
/// in hotbar slot 0, no armour, no shield, big health, fully charged.
fn place(p: &mut Player, x: f32, z: f32, yaw: f32, held: Item) {
    p.pos = Vec3::new(x, 0.0, z);
    p.vel = Vec3::ZERO;
    p.yaw = yaw;
    p.pitch = 0.0;
    p.hp = BIG_HP;
    p.absorption = 0.0;
    p.on_ground = true;
    p.hotbar = [Item::Empty; HOTBAR_SLOTS];
    p.hotbar[0] = held;
    p.slot = 0;
    p.held = held;
    p.prev_held = held;
    p.held_changed_this_step = false;
    p.counts = [0; ITEM_COUNT];
    p.counts[held.index()] = 1;
    p.arrows = 0;
    p.has_shield = false;
    p.crossbow_loaded = false;
    p.sharpness = 0;
    p.power = 0;
    p.piercing = 0;
    p.efficiency = 0;
    p.fire_aspect = 0;
    p.knockback = 0;
    p.flame = 0;
    p.punch = 0;
    p.armor = no_armor();
    p.time_since_last_attack = FULLY_CHARGED;
    p.time_since_damage = FULLY_CHARGED;
    p.sprinting = false;
    p.sneaking = false;
    p.shield_time = 0.0;
    p.shield_disabled_time = 0.0;
    p.hurt_time_left = 0.0;
    p.last_damage = 0.0;
    p.fall_distance = 0.0;
    p.bow_draw = 0.0;
    p.crossbow_load = 0.0;
    p.eat_progress = 0.0;
    p.base_ping_ms = 0.0;
    p.ping_ms = 0.0;
    p.history.clear();
}

/// Fresh arena with A and B placed, then 10 idle ticks to settle.
fn new_arena(a: (f32, f32, f32, Item), b: (f32, f32, f32, Item)) -> Arena {
    let mut ar = Arena::new(12345);
    ar.projectiles.clear();
    place(&mut ar.players[0], a.0, a.1, a.2, a.3);
    place(&mut ar.players[1], b.0, b.1, b.2, b.3);
    for _ in 0..10 {
        ar.step(&[idle(), idle()]);
    }
    ar
}

fn movement(kind: &str) -> Value {
    let mut ar = new_arena((0.0, 0.0, YAW_PX, Item::Sword), (0.0, 30.0, YAW_NX, Item::Sword));
    let s = ar.players[0].pos;
    let mut d = vec![0.0f64];
    let mut y = vec![0.0f64];
    let mut sprinting = vec![];
    for t in 0..40 {
        let a = match kind {
            "walk" => act(true, false, false, false, false),
            "sprint" => act(true, true, false, false, false),
            "sprint_jump" => act(true, true, true, false, false),
            "stop" => {
                if t < 20 {
                    act(true, true, false, false, false)
                } else {
                    idle()
                }
            }
            _ => unreachable!(),
        };
        ar.step(&[a, idle()]);
        let p = ar.players[0].pos;
        d.push(r(hd(p, s)));
        y.push(r(p.y - s.y));
        sprinting.push(ar.players[0].sprinting);
    }
    json!({"d": d, "y": y, "a_sprinting_per_tick": sprinting})
}

struct PendingHit {
    idx: usize,
    tick: i32,
    bpos: Vec3,
    apos: Vec3,
}

fn knockback(mode: &str) -> Value {
    let bx = if mode == "still" { 2.5 } else { 6.0 };
    let mut ar = new_arena((0.0, 0.0, YAW_PX, Item::Sword), (bx, 0.0, YAW_NX, Item::Sword));
    let total: i32 = if mode == "held" { 100 } else { 40 };
    let mut hits: Vec<serde_json::Map<String, Value>> = vec![];
    let mut pend: Vec<PendingHit> = vec![];
    let mut swings = 0;
    let mut missed_swings: Vec<i32> = vec![];
    let mut last_attack: Option<i32> = None;
    let mut first_hit_done = false;
    for t in 0..total {
        let a0 = ar.players[0].pos;
        let b0 = ar.players[1].pos;
        let dist0 = hd(a0, b0);
        let charged = last_attack.map_or(true, |l| t - l >= 13);
        let (fwd, sprint, attack) = match mode {
            "still" => (false, false, t == 0),
            "sprint" => {
                if !first_hit_done {
                    (true, true, dist0 <= 2.8)
                } else {
                    // after the hit A keeps W held but lets go of sprint
                    (true, false, false)
                }
            }
            "held" => (true, true, charged && dist0 <= 2.8),
            _ => unreachable!(),
        };
        let a_act = act(fwd, sprint, false, attack, false);
        // The sprint flag melee will read this tick: the sim's own apply_input
        // on a copy (integrate never changes it, so this is the value
        // resolve_melee sees).
        let mut probe = ar.players[0].clone();
        player::apply_input(&mut probe, &a_act);
        let sprint_at_swing = probe.sprinting;
        let hp_before = ar.players[1].hp;
        ar.step(&[a_act, idle()]);
        let a1 = ar.players[0].pos;
        let b1 = ar.players[1].pos;
        for pd in &pend {
            if t == pd.tick + 1 {
                hits[pd.idx].insert("a_after".into(), json!(r(hd(a1, pd.apos))));
                hits[pd.idx].insert("a_sprint_next_tick".into(), json!(ar.players[0].sprinting));
            }
            if t == pd.tick + 10 {
                hits[pd.idx].insert("travel".into(), json!(r(hd(b1, pd.bpos))));
            }
        }
        if attack {
            swings += 1;
            last_attack = Some(t);
            let dmg = hp_before - ar.players[1].hp;
            if dmg > 0.0 {
                first_hit_done = true;
                let bv = ar.players[1].vel;
                let mut h = serde_json::Map::new();
                h.insert("tick".into(), json!(t));
                h.insert("dist".into(), json!(r(hd(a1, b1))));
                h.insert("dist_at_decision".into(), json!(r(dist0)));
                h.insert("kb_h".into(), json!(r((bv.x * bv.x + bv.z * bv.z).sqrt())));
                h.insert("kb_y".into(), json!(r(bv.y)));
                h.insert("a_before".into(), json!(r(hd(a1, a0))));
                h.insert("a_sprint_after".into(), json!(ar.players[0].sprinting));
                h.insert("a_sprinting_at_swing".into(), json!(sprint_at_swing));
                h.insert("damage".into(), json!(r(dmg)));
                pend.push(PendingHit { idx: hits.len(), tick: t, bpos: b1, apos: a1 });
                hits.push(h);
            } else {
                missed_swings.push(t);
            }
        }
    }
    json!({"hits": hits, "swings": swings, "missed_swing_ticks": missed_swings})
}

fn damage(kind: &str) -> Value {
    let held = if kind == "axe" { Item::Axe } else { Item::Sword };
    let mut ar = new_arena((0.0, 0.0, YAW_PX, held), (2.5, 0.0, YAW_NX, Item::Sword));
    match kind {
        "armor" => ar.players[1].armor = Armor { points: 20.0, toughness: 8.0, protection_epf: 0.0, knockback_resistance: 0.0 },
        // Protection IV on 4 pieces: EPF 4 x 4 = 16 (the sim clamps EPF to 20).
        "prot" => ar.players[1].armor = Armor { points: 20.0, toughness: 8.0, protection_epf: 16.0, knockback_resistance: 0.0 },
        _ => {}
    }
    let hp0 = ar.players[1].hp;
    let mut extra = serde_json::Map::new();
    match kind {
        "full" | "armor" | "prot" | "axe" => {
            ar.step(&[act(false, false, false, true, false), idle()]);
        }
        "half" | "quarter" => {
            let k = if kind == "half" { 6 } else { 3 };
            // tick 0: swing at the air (A turned away), so the cooldown resets
            // without giving B hurt-invulnerability.
            ar.players[0].yaw = YAW_NX;
            ar.step(&[act(false, false, false, true, false), idle()]);
            extra.insert("air_swing_damage".into(), json!(r(hp0 - ar.players[1].hp)));
            ar.players[0].yaw = YAW_PX;
            for _ in 1..k {
                ar.step(&[idle(), idle()]);
            }
            ar.step(&[act(false, false, false, true, false), idle()]);
            extra.insert("hit_tick_after_swing".into(), json!(k));
        }
        "crit" => {
            ar.step(&[act(false, false, true, false, false), idle()]);
            let mut t = 1;
            loop {
                let p = &ar.players[0];
                if !p.on_ground && p.fall_distance > 0.0 {
                    // aim at B's body centre (A is above B's head at the top of the jump)
                    let eye_y = p.pos.y + EYE_HEIGHT;
                    let tgt_y = ar.players[1].pos.y + 0.9;
                    let pitch = (eye_y - tgt_y).atan2(hd(p.pos, ar.players[1].pos));
                    ar.players[0].pitch = pitch;
                    ar.step(&[act(false, false, false, true, false), idle()]);
                    let p = &ar.players[0];
                    extra.insert("attack_tick_after_jump".into(), json!(t));
                    extra.insert("a_vel_y_at_hit".into(), json!(r(p.vel.y)));
                    extra.insert("a_on_ground_at_hit".into(), json!(p.on_ground));
                    extra.insert("a_fall_distance_at_hit".into(), json!(r(p.fall_distance)));
                    extra.insert("pitch_used_rad".into(), json!(r(pitch)));
                    break;
                }
                ar.step(&[idle(), idle()]);
                t += 1;
                if t > 30 {
                    break;
                }
            }
        }
        _ => unreachable!(),
    }
    let mut out = serde_json::Map::new();
    out.insert("damage".into(), json!(r(hp0 - ar.players[1].hp)));
    for (k, v) in extra {
        out.insert(k, v);
    }
    Value::Object(out)
}

fn shield_raise() -> Value {
    let mut blocked = vec![];
    let mut lost = vec![];
    for k in 1..=10 {
        let mut ar = new_arena((0.0, 0.0, YAW_PX, Item::Sword), (2.5, 0.0, YAW_NX, Item::Sword));
        ar.players[1].has_shield = true;
        let hp0 = ar.players[1].hp;
        for t in 0..=k {
            ar.step(&[act(false, false, false, t == k, false), act(false, false, false, false, true)]);
        }
        let dmg = hp0 - ar.players[1].hp;
        blocked.push(if dmg == 0.0 { 1 } else { 0 });
        lost.push(r(dmg));
    }
    let delay = blocked.iter().position(|&b| b == 1).map(|i| i + 1);
    json!({"blocked": blocked, "hp_lost_per_k": lost, "raise_delay": delay})
}

fn shield_disable() -> Value {
    let mut first_blocked = None;
    let mut disabled_s = None;
    let mut probes: Vec<Value> = vec![];
    let mut answer = None;
    for k in 1..=160 {
        let mut ar = new_arena((0.0, 0.0, YAW_PX, Item::Axe), (2.5, 0.0, YAW_NX, Item::Sword));
        ar.players[1].has_shield = true;
        let b_use = act(false, false, false, false, true);
        for _ in 0..20 {
            ar.step(&[idle(), b_use]);
        }
        let hp0 = ar.players[1].hp;
        ar.step(&[act(false, false, false, true, false), b_use]);
        if first_blocked.is_none() {
            first_blocked = Some(ar.players[1].hp == hp0);
            disabled_s = Some(r(ar.players[1].shield_disabled_time));
        }
        let hp1 = ar.players[1].hp;
        for j in 1..=k {
            ar.step(&[act(false, false, false, j == k, false), b_use]);
        }
        let blocked = ar.players[1].hp == hp1;
        if k >= 95 && k <= 110 {
            probes.push(json!({"k": k, "blocked": blocked}));
        }
        if blocked {
            answer = Some(k);
            break;
        }
    }
    json!({
        "disable_ticks": answer,
        "disabling_hit_blocked": first_blocked,
        "shield_disabled_time_s_after_hit": disabled_s,
        "probes_k95_to_110": probes
    })
}

fn bow(lift: bool) -> Value {
    let mut ar = new_arena((0.0, 0.0, YAW_PX, Item::Bow), (0.0, 30.0, YAW_NX, Item::Sword));
    ar.players[0].arrows = 10;
    let draw = act(false, false, false, false, true);
    for _ in 0..25 {
        ar.step(&[draw, idle()]);
    }
    let bow_draw_s = ar.players[0].bow_draw;
    if lift {
        // Lift A high in the air (standing, zero velocity) for the release tick
        // only, so the arrow flies 30 ticks without meeting the floor.
        ar.players[0].pos.y = 200.0;
        ar.players[0].vel = Vec3::ZERO;
        ar.players[0].on_ground = true;
    }
    let rel = idle();
    // Launch velocity from the sim's own apply_input + projectile::spawn on a copy.
    let mut c = ar.players[0].clone();
    player::apply_input(&mut c, &rel);
    let launch = c.pending_shot.take().map(|s| {
        let mut v = Vec::new();
        let mut rng = StdRng::seed_from_u64(7);
        projectile::spawn(&mut v, &mut c, 0, s, &mut rng);
        (s.speed, v[0].vel)
    });
    let p0 = ar.players[0].pos;
    let eye = Vec3::new(p0.x, p0.y + EYE_HEIGHT, p0.z);
    ar.step(&[rel, idle()]);
    let mut path = vec![];
    let mut first_disp = None;
    let mut landed_after = None;
    for i in 0..30 {
        if i > 0 {
            ar.step(&[idle(), idle()]);
        }
        if ar.projectiles.is_empty() {
            landed_after = Some(i);
            break;
        }
        let p = ar.projectiles[0].pos;
        if i == 0 {
            let d = Vec3::new(p.x - eye.x, p.y - eye.y, p.z - eye.z);
            first_disp = Some(r(d.length()));
        }
        path.push(json!([r(p.x - eye.x), r(p.y - eye.y), r(p.z - eye.z)]));
    }
    let (shot_speed, lv) = launch.map(|(s, v)| (Some(r(s)), Some(v))).unwrap_or((None, None));
    json!({
        "speed0": lv.map(|v| r(v.length())),
        "launch_vel": lv.map(|v| vec![r(v.x), r(v.y), r(v.z)]),
        "pending_shot_speed": shot_speed,
        "first_tick_displacement": first_disp,
        "bow_draw_seconds_at_release": r(bow_draw_s),
        "path_xyz": path,
        "arrow_removed_after_ticks": landed_after,
        "lifted": lift
    })
}

fn bench_config(inaccuracy: f32) -> SimConfig {
    let j = format!(
        r#"{{"kit":"sword","terrain_flat_only":true,"arena_radius":1000.0,"match_time_seconds":1000000.0,
            "min_ping_ms":0.0,"max_ping_ms":0.0,"ping_jitter_ms":0.0,"natural_regen":false,
            "combat":{{"projectile_inaccuracy":{inaccuracy}}}}}"#
    );
    let mut c: SimConfig = serde_json::from_str(&j).expect("bench config parses");
    c.normalize();
    c.validate().expect("valid");
    c
}

fn scenarios(inaccuracy: f32) -> Value {
    let _ = config::install(bench_config(inaccuracy));
    let mut s = serde_json::Map::new();
    for k in ["walk", "sprint", "sprint_jump", "stop"] {
        s.insert(k.into(), movement(k));
    }
    s.insert("kb_still".into(), knockback("still"));
    s.insert("kb_sprint".into(), knockback("sprint"));
    s.insert("kb_sprint_held".into(), knockback("held"));
    for k in ["full", "half", "quarter", "crit", "armor", "prot", "axe"] {
        s.insert(format!("dmg_{k}"), damage(k));
    }
    s.insert("shield_raise".into(), shield_raise());
    s.insert("shield_disable".into(), shield_disable());
    s.insert("bow_full".into(), bow(true));
    s.insert("bow_full_grounded".into(), bow(false));
    json!({"projectile_inaccuracy": inaccuracy, "scenarios": s, "config": config::cfg()})
}

/// Scripted fight actions for the speed test: both players run forward with
/// sprint, weave their yaw, jump every 20 ticks and swing every 13.
fn speed_actions(t: u64, n_players: usize) -> Vec<Action> {
    (0..n_players)
        .map(|i| {
            let yaw_d = 0.08 * ((t as f32) * 0.1 + i as f32).sin();
            Action::from_wire(&[
                0.3 * ((t as f32) * 0.05).sin(),
                1.0,
                yaw_d,
                0.0,
                if t % 20 == 0 { 1.0 } else { 0.0 },
                if t % 13 == (i as u64) { 1.0 } else { 0.0 },
                1.0,
                0.0,
                0.0,
                0.0,
            ])
        })
        .collect()
}

fn speed(n: usize, secs: f64) -> Value {
    let _ = config::install(SimConfig::default());
    let ppa = config::cfg().players_per_arena();
    let mut arenas: Vec<Arena> = (0..n).map(|i| Arena::new(1000 + i as u64)).collect();
    // warm-up
    for t in 0..50u64 {
        let acts = speed_actions(t, ppa);
        if n >= 8 {
            arenas.par_iter_mut().for_each(|a| {
                let _ = a.step(&acts);
            });
        } else {
            for a in arenas.iter_mut() {
                let _ = a.step(&acts);
            }
        }
    }
    let start = Instant::now();
    let mut steps: u64 = 0;
    loop {
        let acts = speed_actions(steps + 50, ppa);
        if n >= 8 {
            arenas.par_iter_mut().for_each(|a| {
                let _ = a.step(&acts);
            });
        } else {
            for a in arenas.iter_mut() {
                let _ = a.step(&acts);
            }
        }
        steps += 1;
        if steps % 16 == 0 && start.elapsed().as_secs_f64() >= secs {
            break;
        }
    }
    let el = start.elapsed().as_secs_f64();
    json!({
        "arenas": n,
        "steps": steps,
        "seconds": el,
        "arena_ticks_per_s": (n as f64) * (steps as f64) / el,
        "parallel": n >= 8,
        "rayon_threads": rayon::current_num_threads()
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
    };
    let out = match args.get(1).map(|s| s.as_str()) {
        Some("scenarios") => {
            let inacc: f32 = get("--inaccuracy").map(|s| s.parse().unwrap()).unwrap_or(0.0);
            scenarios(inacc)
        }
        Some("speed") => {
            let n: usize = get("--arenas").map(|s| s.parse().unwrap()).unwrap_or(1);
            let secs: f64 = get("--seconds").map(|s| s.parse().unwrap()).unwrap_or(3.0);
            speed(n, secs)
        }
        _ => {
            eprintln!("usage: rl_sim_harness scenarios [--inaccuracy X] | speed --arenas N --seconds S");
            std::process::exit(2);
        }
    };
    println!("{}", serde_json::to_string(&out).unwrap());
}
