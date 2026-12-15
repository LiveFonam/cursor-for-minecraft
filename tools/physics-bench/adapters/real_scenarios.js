// Real Minecraft side of the standard scenarios (adapters/SCENARIOS.txt) on a PaperMC 1.21.11 bench server.
// Two Mineflayer bots (the axe bridge's makeBot, with its sprint packet and velocity packet fixes) in their own flat
// arena. Positions are the clients' own (the server accepts a player's movement from the client), the velocity a hit
// sets is the server's entity_velocity packet, damage is the server's health update, arrows are read from the server
// through rcon. At the end of every movement scenario the server's own Pos is read and logged next to the client's.
//
//   AXE_BRIDGE=<axe bridge folder> NODE_PATH=<its node_modules> node adapters/real_scenarios.js --arena 34
//
// AXE_BRIDGE is the axe bot's Mineflayer bridge, a folder with bridge.js (makeBot), fighter.js and rcon.js. It is not
// part of this repository. The server comes from MCSIM_CONFIG, default simulators/axe_pvp/config.json (copy
// config.example.json there and fill it in). Results go to results/real-scenarios.json unless --out says otherwise.

const fs = require('fs')
const path = require('path')
const BENCH = path.join(__dirname, '..')
const REPO = path.join(BENCH, '..', '..')
const BR = process.env.AXE_BRIDGE
if (!BR) {
  console.error('AXE_BRIDGE is not set. Point it at the axe bridge folder (bridge.js, fighter.js, rcon.js)')
  process.exit(2)
}
const { makeBot, ARENA_SPACING, HALF } = require(path.join(BR, 'bridge'))
const { Rcon } = require(path.join(BR, 'rcon'))
const { Fighter, IDLE_ACTION } = require(path.join(BR, 'fighter'))
const config = require(process.env.MCSIM_CONFIG || path.join(REPO, 'simulators', 'axe_pvp', 'config.json'))

const argv = process.argv.slice(2)
const opt = { arena: 34, out: path.join(BENCH, 'results', 'real-scenarios.json'), reps: 3, only: '' }
for (let i = 0; i < argv.length; i += 2) opt[argv[i].replace(/^--/, '')] = argv[i + 1]
const ARENA = Number(opt.arena)
const REPS = Number(opt.reps)
const NA = `bencha${ARENA}`
const NB = `benchb${ARENA}`
const CX = ARENA * ARENA_SPACING
const r4 = x => (x == null || Number.isNaN(x) ? null : Math.round(x * 10000) / 10000)
const mcYaw = mfYaw => ((Math.PI - mfYaw) * 180 / Math.PI)
const faceYaw = (bx, bz, mx, mz) => Math.atan2(-(mx - bx), -(mz - bz))
const NUM = '(-?[0-9.]+(?:E-?[0-9]+)?)'
const VEC = new RegExp(`\\[${NUM}d, ${NUM}d, ${NUM}d\\]`)
const log = s => process.stdout.write(s + '\n')

let rcon, A, B, fb
const ticks = n => A.waitForTicks(n)

async function place (name, x, z, yaw) {
  await rcon.send(`tp ${name} ${(CX + x).toFixed(3)} 100 ${z.toFixed(3)} ${mcYaw(yaw).toFixed(2)} 0`)
}
async function heal () {
  for (const n of [NA, NB]) await rcon.send(`effect give ${n} minecraft:instant_health 1 40 true`)
}
function idle () {
  A.clearControlStates()
  B.clearControlStates()
}
async function serverPos (name) {
  const m = String(await rcon.send(`data get entity ${name} Pos`)).match(VEC)
  return m ? [Number(m[1]) - CX, Number(m[2]), Number(m[3])] : null
}
async function armorB (kind) {
  for (const s of ['head', 'chest', 'legs', 'feet']) {
    const item = { head: 'helmet', chest: 'chestplate', legs: 'leggings', feet: 'boots' }[s]
    if (kind === 'none') await rcon.send(`item replace entity ${NB} armor.${s} with minecraft:air`)
    else if (kind === 'diamond') await rcon.send(`item replace entity ${NB} armor.${s} with minecraft:diamond_${item}[unbreakable={}]`)
    else await rcon.send(`item replace entity ${NB} armor.${s} with minecraft:diamond_${item}[unbreakable={},enchantments={protection:4}]`)
  }
}
async function weaponA (item) {
  await rcon.send(`item replace entity ${NA} hotbar.0 with minecraft:${item}[unbreakable={}]`)
  A.setQuickBarSlot(0)
}
// A and B at given x on the z = 0 line, facing each other, settled and charged
async function setup (ax, bx, settle = 30) {
  idle()
  fb.act(IDLE_ACTION)
  B.deactivateItem()
  await place(NA, ax, 0, faceYaw(ax, 0, bx, 0))
  await place(NB, bx, 0, faceYaw(bx, 0, ax, 0))
  await heal()
  await ticks(settle)
  await A.look(faceYaw(ax, 0, bx, 0), 0, true)
  await B.look(faceYaw(bx, 0, ax, 0), 0, true)
  await ticks(3)
}
const bEnt = () => A.players[NB]?.entity
const hdist = () => Math.hypot(A.entity.position.x - B.entity.position.x, A.entity.position.z - B.entity.position.z)

async function movement (name) {
  const out = { d: [], y: [], server_final: null, client_final: null }
  const runs = []
  for (let rep = 0; rep < REPS; rep++) {
    idle()
    await place(NA, -14, 0, faceYaw(0, 0, 1, 0))
    await place(NB, -14, 12, 0)
    await ticks(30)
    await A.look(faceYaw(0, 0, 1, 0), 0, true)
    await ticks(5)
    const p0 = A.entity.position.clone()
    const d = [0]
    const y = [0]
    await new Promise(resolve => {
      let k = 0
      const onTick = () => {
        // inputs for tick k are set before the physics of tick k runs (physicsTick fires after a tick's physics)
        if (k > 0) {
          const p = A.entity.position
          d.push(r4(Math.hypot(p.x - p0.x, p.z - p0.z)))
          y.push(r4(p.y - p0.y))
        }
        if (k >= 40) { A.removeListener('physicsTick', onTick); idle(); return resolve() }
        const held = name !== 'stop' || k < 20
        A.setControlState('forward', held)
        A.setControlState('sprint', held && name !== 'walk')
        A.setControlState('jump', name === 'sprint_jump')
        k++
      }
      // set tick 0's inputs right away, then count physics ticks
      A.setControlState('forward', true)
      A.setControlState('sprint', name !== 'walk')
      A.setControlState('jump', name === 'sprint_jump')
      k = 1
      A.on('physicsTick', onTick)
    })
    await ticks(3)
    const sp = await serverPos(NA)
    const cp = A.entity.position
    runs.push({ d, y, server_final: sp, client_final: [r4(cp.x - CX), r4(cp.y), r4(cp.z)] })
  }
  out.runs = runs
  out.d = runs[0].d.map((_, i) => r4(runs.reduce((s, r) => s + r.d[i], 0) / runs.length))
  out.y = runs[0].y.map((_, i) => r4(runs.reduce((s, r) => s + r.y[i], 0) / runs.length))
  return out
}

// Watch B after a hit: the server's velocity packet, B's travel 10 ticks on, A's speed around the hit
function watchHit (hitTick, clock, rec) {
  return new Promise(resolve => {
    let kb = null
    const onVel = p => { if (p.entityId === B.entity.id && kb == null) kb = [p.velocity.x, p.velocity.y, p.velocity.z] }
    B._client.on('entity_velocity', onVel)
    const hp0 = B.health
    const b0 = B.entity.position.clone()
    let n = 0
    const onTick = () => {
      n++
      if (n === 12) {
        A.removeListener('physicsTick', onTick)
        B._client.removeListener('entity_velocity', onVel)
        const b = B.entity.position
        rec.kb_h = kb ? r4(Math.hypot(kb[0], kb[2])) : null
        rec.kb_y = kb ? r4(kb[1]) : null
        rec.travel = r4(Math.hypot(b.x - b0.x, b.z - b0.z))
        rec.damage = r4(hp0 - B.health)
        resolve(rec)
      }
      if (n === 10) rec.travel10_pos = [r4(B.entity.position.x - b0.x), r4(B.entity.position.z - b0.z)]
    }
    A.on('physicsTick', onTick)
  })
}

async function kbStill () {
  const hits = []
  await weaponA('diamond_sword')
  await armorB('none')
  for (let rep = 0; rep < REPS; rep++) {
    await setup(-1.25, 1.25)
    const rec = { tick: 0, dist: r4(hdist()), a_sprint_after: 0 }
    A.attack(bEnt())
    hits.push(await watchHit(0, null, rec))
  }
  return { hits }
}

// kb_sprint and kb_sprint_held: A sprints at still B and attacks within 2.8 when charged, decided every tick
async function kbSprint (held) {
  const all = []
  await weaponA('diamond_sword')
  await armorB('none')
  for (let rep = 0; rep < REPS; rep++) {
    await setup(-9, -3, 30)
    const hits = []
    await new Promise(resolve => {
      let t = 0
      let last = -100
      let prev = A.entity.position.clone()
      let speeds = []
      const pend = []
      let kbOpen = null
      const onVel = p => { if (p.entityId === B.entity.id && kbOpen && kbOpen.kb == null) kbOpen.kb = [p.velocity.x, p.velocity.y, p.velocity.z] }
      B._client.on('entity_velocity', onVel)
      const onTick = () => {
        const p = A.entity.position
        speeds[t] = Math.hypot(p.x - prev.x, p.z - prev.z)
        prev = p.clone()
        for (const h of pend) {
          h.n++
          if (h.n === 1) { h.rec.a_after = r4(speeds[t]); h.rec.a_sprint_after = A.getControlState('sprint') ? 1 : 0; h.rec.a_server_sprint_after = ((A.entity.metadata?.[0] ?? 0) & 0x08) ? 1 : 0 }
          if (h.n === 10) {
            const b = B.entity.position
            h.rec.travel = r4(Math.hypot(b.x - h.b0.x, b.z - h.b0.z))
            h.rec.damage = r4(h.hp0 - B.health)
            h.rec.kb_h = h.kb ? r4(Math.hypot(h.kb[0], h.kb[2])) : null
            h.rec.kb_y = h.kb ? r4(h.kb[1]) : null
          }
        }
        if (t >= (held ? 100 : 40)) {
          A.removeListener('physicsTick', onTick)
          B._client.removeListener('entity_velocity', onVel)
          idle()
          return setTimeout(resolve, 600)
        }
        // keep facing B
        const be = bEnt()
        if (be) A.look(faceYaw(p.x, p.z, be.position.x, be.position.z), 0, true)
        const wantRun = held || hits.length === 0
        A.setControlState('forward', wantRun)
        A.setControlState('sprint', wantRun)
        const d = hdist()
        if (wantRun && be && d <= 2.8 && t - last >= 13 && (held || hits.length === 0)) {
          const rec = { tick: t, dist: r4(d), a_before: r4(speeds[t]) }
          const h = { rec, n: 0, b0: B.entity.position.clone(), hp0: B.health, kb: null }
          kbOpen = h
          pend.push(h)
          hits.push(rec)
          A.attack(be)
          last = t
        }
        t++
      }
      A.on('physicsTick', onTick)
    })
    all.push(hits)
  }
  return { hits: all[0], reps: all }
}

async function damage (kind) {
  const out = []
  await weaponA(kind === 'dmg_axe' ? 'diamond_axe' : 'diamond_sword')
  await armorB(kind === 'dmg_armor' ? 'diamond' : kind === 'dmg_prot' ? 'prot' : 'none')
  await ticks(5)
  for (let rep = 0; rep < REPS; rep++) {
    await setup(-1.25, 1.25, 30)
    const hp0 = B.health
    if (kind === 'dmg_half' || kind === 'dmg_quarter') {
      // a swing first (the server resets the attack charge on the swing packet, measured: 2.9142 = 7 x (0.2 + 0.52^2 x 0.8))
      A.swingArm()
      await ticks(kind === 'dmg_half' ? 6 : 3)
      A.attack(bEnt())
    } else if (kind === 'dmg_crit') {
      A.setControlState('jump', true)
      await ticks(1)
      A.setControlState('jump', false)
      let fired = false
      let falls = 0
      for (let i = 0; i < 20 && !fired; i++) {
        await ticks(1)
        if (!A.entity.onGround && A.entity.velocity.y < 0 && A.entity.position.y > 100.3) {
          falls = (falls || 0) + 1
          if (falls >= Number(opt.critlag || 1)) {
            A.attack(bEnt())
            fired = true
          }
        }
      }
    } else {
      A.attack(bEnt())
    }
    await ticks(8)
    out.push(r4(hp0 - B.health))
  }
  await armorB('none')
  return { damage: r4(out.reduce((s, v) => s + v, 0) / out.length), each: out }
}

async function shieldRaise () {
  const blocked = []
  await weaponA('diamond_sword')
  for (let k = 1; k <= 10; k++) {
    await setup(-1.25, 1.25, 30)
    const hp0 = B.health
    fb.act([0, 0, 0, 0, 6, 5, 0, 1, 0, 0, 0])
    await ticks(k)
    A.attack(bEnt())
    await ticks(6)
    blocked.push(hp0 - B.health < 0.01 ? 1 : 0)
    fb.act(IDLE_ACTION)
    B.deactivateItem()
    await ticks(5)
  }
  return { blocked }
}

async function shieldDisable () {
  const out = []
  await weaponA('diamond_axe')
  for (let rep = 0; rep < REPS; rep++) {
    await setup(-1.25, 1.25, 30)
    await ticks(105)
    const pk = []
    const onCd = p => pk.push(p)
    B._client.on('set_cooldown', onCd)
    fb.act([0, 0, 0, 0, 6, 5, 0, 1, 0, 0, 0])
    await ticks(20)
    const hp0 = B.health
    A.attack(bEnt())
    await ticks(10)
    B._client.removeListener('set_cooldown', onCd)
    out.push({ packets: pk, damage: r4(hp0 - B.health) })
    fb.act(IDLE_ACTION)
    B.deactivateItem()
  }
  const ticksOf = o => { const p = o.packets.find(q => Number(q.cooldownTicks) > 0); return p ? Number(p.cooldownTicks) : null }
  return { disable_ticks: out.map(ticksOf), runs: out, note: 'the cooldown the server sends B in its set_cooldown packet after the axe hit' }
}

const LANE_Z = 40
const LANE_Y = 200
async function readArrows () {
  const sel = `@e[type=minecraft:arrow,x=${CX},y=${LANE_Y},z=${LANE_Z},distance=..120,sort=nearest,limit=1]`
  const p = String(await rcon.send(`execute as ${sel} run data get entity @s Pos`)).match(VEC)
  const m = String(await rcon.send(`execute as ${sel} run data get entity @s Motion`)).match(VEC)
  return p && m ? [Number(p[1]) - CX, Number(p[2]), Number(p[3]), Number(m[1]), Number(m[2]), Number(m[3])] : null
}

// A stands on one block high in the sky outside the arena and shoots along +X over open air
async function bowFull () {
  const runs = []
  await rcon.send(`forceload add ${CX - 30} ${LANE_Z - 8} ${CX + 90} ${LANE_Z + 8}`)
  await rcon.send(`fill ${CX - 16} ${LANE_Y - 1} ${LANE_Z - 1} ${CX - 12} ${LANE_Y - 1} ${LANE_Z + 1} stone`)
  for (let rep = 0; rep < REPS; rep++) {
    await rcon.send(`kill @e[type=minecraft:arrow,x=${CX},y=${LANE_Y},z=${LANE_Z},distance=..120]`)
    idle()
    await rcon.send(`tp ${NA} ${(CX - 13.5).toFixed(3)} ${LANE_Y} ${(LANE_Z + 0.5).toFixed(3)} ${mcYaw(faceYaw(0, 0, 1, 0)).toFixed(2)} 0`)
    await rcon.send(`item replace entity ${NA} hotbar.0 with minecraft:bow[unbreakable={}]`)
    await rcon.send(`item replace entity ${NA} inventory.0 with minecraft:arrow 8`)
    A.setQuickBarSlot(0)
    await ticks(30)
    await A.look(faceYaw(0, 0, 1, 0), 0, true)
    await ticks(3)
    A.activateItem()
    await ticks(25)
    A.deactivateItem()
    const samples = []
    const t0 = Date.now()
    while (Date.now() - t0 < 2200) {
      const tm = String(await rcon.send('time query gametime')).match(/(\d+)/)
      const a = await readArrows()
      if (a) samples.push([Number(tm[1]), ...a.map(r4)])
    }
    runs.push(samples)
  }
  await rcon.send(`forceload remove ${CX - 30} ${LANE_Z - 8} ${CX + 90} ${LANE_Z + 8}`)
  const per = runs.map(s => {
    const seen = new Map()
    for (const row of s) if (!seen.has(row[0])) seen.set(row[0], row)
    return [...seen.values()]
  })
  const r = per[0]
  const speed0 = r.length ? Math.hypot(r[0][4], r[0][5], r[0][6]) : null
  return { speed0: r4(speed0), first_tick_samples: per.map(p => p.slice(0, 35)), note: 'rcon samples [gametime, x, y, z, vx, vy, vz], first sample in each game tick' }
}

async function main () {
  rcon = new Rcon(config.host, config.rcon_port, config.rcon_password)
  await rcon.connect()
  for (const n of [NA, NB]) await rcon.send(`whitelist add ${n}`)
  await rcon.send(`forceload add ${CX - HALF - 2} ${-HALF - 2} ${CX + HALF + 2} ${HALF + 2}`)
  await rcon.send(`fill ${CX - HALF - 1} 99 ${-HALF - 1} ${CX + HALF + 1} 105 ${HALF + 1} barrier hollow`)
  await rcon.send(`fill ${CX - HALF} 98 ${-HALF} ${CX + HALF} 98 ${HALF} stone`)
  await rcon.send(`fill ${CX - HALF} 99 ${-HALF} ${CX + HALF} 99 ${HALF} smooth_stone`)
  await rcon.send(`fill ${CX - HALF} 100 ${-HALF} ${CX + HALF} 104 ${HALF} air`)
  A = await makeBot(NA)
  B = await makeBot(NB)
  for (const n of [NA, NB]) {
    await rcon.send(`gamemode adventure ${n}`)
    await rcon.send(`effect clear ${n}`)
    await rcon.send(`attribute ${n} minecraft:max_health base set 1000`)
    await rcon.send(`clear ${n}`)
  }
  await rcon.send(`item replace entity ${NB} weapon.offhand with minecraft:shield[unbreakable={}]`)
  await rcon.send(`item replace entity ${NB} hotbar.0 with minecraft:diamond_axe[unbreakable={}]`)
  B.setQuickBarSlot(0)
  fb = new Fighter(B, NA)
  await ticks(20)
  const res = { contestant: 'real', version: 'PaperMC 1.21.11 bench server, mineflayer clients with the axe bridge fixes', scenarios: {}, notes: [] }
  const plan = [['walk', () => movement('walk')], ['sprint', () => movement('sprint')], ['sprint_jump', () => movement('sprint_jump')],
    ['stop', () => movement('stop')], ['kb_still', kbStill], ['kb_sprint', () => kbSprint(false)], ['kb_sprint_held', () => kbSprint(true)],
    ['dmg_full', () => damage('dmg_full')], ['dmg_half', () => damage('dmg_half')], ['dmg_quarter', () => damage('dmg_quarter')],
    ['dmg_crit', () => damage('dmg_crit')], ['dmg_armor', () => damage('dmg_armor')], ['dmg_prot', () => damage('dmg_prot')],
    ['dmg_axe', () => damage('dmg_axe')], ['shield_raise', shieldRaise], ['shield_disable', shieldDisable], ['bow_full', bowFull]]
  const only = opt.only ? opt.only.split(',') : null
  for (const [name, fn] of plan) {
    if (only && !only.includes(name)) continue
    const t0 = Date.now()
    try {
      res.scenarios[name] = await fn()
    } catch (e) {
      res.scenarios[name] = { error: String(e && e.stack || e) }
    }
    log(`${name} done in ${((Date.now() - t0) / 1000).toFixed(0)} s: ${JSON.stringify(res.scenarios[name]).slice(0, 300)}`)
    fs.writeFileSync(opt.out, JSON.stringify(res, null, 1))
  }
  idle()
  A.quit('closing')
  B.quit('closing')
  await new Promise(r => setTimeout(r, 500))
  for (const n of [NA, NB]) await rcon.send(`whitelist remove ${n}`)
  await rcon.send(`forceload remove ${CX - HALF - 2} ${-HALF - 2} ${CX + HALF + 2} ${HALF + 2}`)
  rcon.close()
  log(`wrote ${opt.out}`)
  process.exit(0)
}

main().catch(e => { console.error(e); process.exit(1) })
