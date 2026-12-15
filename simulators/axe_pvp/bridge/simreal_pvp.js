// The real side of simreal_pvp.py: two mineflayer bots play the player against player scripts of
// bridge/probes_pvp.js on a server you run and log every tick, one JSON line per tick, for
// `uv run simreal_pvp.py report`.
//
//   node bridge/simreal_pvp.js --arena 33 --rounds 6 --out traces/pvp/real.jsonl [--scripts sprint_hit,crit]
//
// It builds its own flat arena at the arena's spot (31 by 31 inside barrier walls, no pillars), so use an arena
// number nothing else on the server uses. Both players get 1000 health so every round lasts the full 300 ticks,
// unbreakable gear, and 6 arrows for A each round. Both bots act through bridge/probe_client.js every second tick
// of A's client, with no simulated ping (the simulator side runs with ping 0 too). A's arrows are read from the
// server itself each tick (an RCON data get of the position, motion and in ground flag of every arrow in the
// arena), so the arrow paths are compared server against server.

const fs = require('fs')
const path = require('path')
const { makeBot, ARENA_SPACING, HALF, loadConfig } = require('./realbot')
const { Rcon } = require('./rcon')
const { ProbeClient, IDLE_ACTION } = require('./probe_client')
const P = require('./probes_pvp')

const config = loadConfig()
const argv = process.argv.slice(2)
const opt = { arena: 33, rounds: 6, out: 'traces/pvp/real.jsonl', scripts: P.SCRIPTS.join(','), a: null, b: null }
for (let i = 0; i < argv.length; i += 2) opt[argv[i].replace(/^--/, '')] = argv[i + 1]
const ARENA = Number(opt.arena)
const NAME_A = opt.a ?? `pvpa${ARENA}`
const NAME_B = opt.b ?? `pvpb${ARENA}`
const CX = ARENA * ARENA_SPACING
const HEALTH = 1000
const r3 = x => (x == null || Number.isNaN(x) ? null : Math.round(x * 1000) / 1000)
const mcYaw = mfYaw => ((Math.PI - mfYaw) * 180 / Math.PI)
const fx = v => v.toFixed(3) // a decimal point keeps the game from moving a whole number coordinate to the block's centre
const KIT = [['armor.head', 'diamond_helmet'], ['armor.chest', 'diamond_chestplate'], ['armor.legs', 'diamond_leggings'],
  ['armor.feet', 'diamond_boots'], ['hotbar.0', 'diamond_axe'], ['hotbar.1', 'diamond_sword'], ['hotbar.2', 'crossbow'],
  ['hotbar.3', 'bow'], ['weapon.offhand', 'shield']]
// The server shortens any `data get` reply past about 128 characters of data with "...", so each field is its own
// command, over the same arrows in the same order (sort=nearest from the arena centre is deterministic within a tick)
const ARROW_SEL = `@e[type=minecraft:arrow,x=${CX},y=100,z=0,distance=..45,sort=nearest]`
const ARROW_FIELDS = ['Pos', 'Motion', 'inGround']
const NUM = '(-?[0-9.]+(?:E-?[0-9]+)?)'
const VEC = new RegExp(`\\[${NUM}d, ${NUM}d, ${NUM}d\\]`)
const BYTE = /(\d)b/
// the probe client's counters logged per tick as their change since the last tick
const EVENTS_A = { aswing: 'swings', ahit: 'hits', acrit: 'crits', ablocked: 'blocked', ashot: 'shots', ahitarrow: 'arrowHits' }
const EVENTS_B = { bblock: 'myBlocks', bbroken: 'myShieldBroken', bhitme: 'arrowHitMe', bblockarrow: 'arrowsBlocked' }

// One reply holds one "has the following entity data: <value>" message per arrow, joined with no separator
function values (text) {
  return String(text).split(/\w+ has the following entity data: /).slice(1)
}

// The arrows in the arena this tick: [x, y, z, vx, vy, vz, inGround] each, or null when the three replies disagree
// (an arrow vanished between two of them)
async function readArrows (rcon) {
  const replies = []
  for (const f of ARROW_FIELDS) replies.push(values(await rcon.send(`execute as ${ARROW_SEL} run data get entity @s ${f}`)))
  const n = replies[0].length
  if (replies.some(r => r.length !== n)) return null
  const out = []
  for (let i = 0; i < n; i++) {
    const p = replies[0][i].match(VEC)
    const m = replies[1][i].match(VEC)
    const g = replies[2][i].match(BYTE)
    if (!p || !m || !g) return null
    out.push([Number(p[1]) - CX, Number(p[2]), Number(p[3]), Number(m[1]), Number(m[2]), Number(m[3]), Number(g[1])])
  }
  return out
}

async function giveKit (rcon, name, arrows) {
  await rcon.send(`clear ${name}`)
  for (const [slot, item] of KIT) await rcon.send(`item replace entity ${name} ${slot} with minecraft:${item}[unbreakable={}]`)
  if (arrows) await rcon.send(`item replace entity ${name} inventory.0 with minecraft:arrow ${arrows}`)
}

async function main () {
  fs.mkdirSync(path.dirname(opt.out), { recursive: true })
  const part = opt.out + '.part'
  const file = fs.openSync(part, 'w')
  const rcon = new Rcon(config.host, config.rcon_port, config.rcon_password)
  await rcon.connect()
  const killArrows = async () => {
    await rcon.send(`kill @e[type=minecraft:arrow,x=${CX},y=100,z=0,distance=..45]`)
    await rcon.send(`kill @e[type=minecraft:item,x=${CX},y=100,z=0,distance=..45]`)
  }
  for (const n of [NAME_A, NAME_B]) await rcon.send(`whitelist add ${n}`)
  await rcon.send('gamerule natural_health_regeneration false')
  await rcon.send('gamerule pvp true')
  await rcon.send(`forceload add ${CX - HALF - 2} ${-HALF - 2} ${CX + HALF + 2} ${HALF + 2}`)
  await rcon.send(`fill ${CX - HALF - 1} 99 ${-HALF - 1} ${CX + HALF + 1} 105 ${HALF + 1} barrier hollow`)
  await rcon.send(`fill ${CX - HALF} 98 ${-HALF} ${CX + HALF} 98 ${HALF} stone`)
  await rcon.send(`fill ${CX - HALF} 99 ${-HALF} ${CX + HALF} 99 ${HALF} smooth_stone`)
  await rcon.send(`fill ${CX - HALF} 100 ${-HALF} ${CX + HALF} 104 ${HALF} air`)
  await rcon.send(`kill @e[type=minecraft:zombie,x=${CX},y=100,z=0,distance=..45]`)
  await killArrows()
  const botA = await makeBot(NAME_A)
  const botB = await makeBot(NAME_B)
  for (const n of [NAME_A, NAME_B]) {
    await rcon.send(`gamemode adventure ${n}`)
    await rcon.send(`effect clear ${n}`)
    await rcon.send(`attribute ${n} minecraft:max_health base set ${HEALTH}`)
  }
  await giveKit(rcon, NAME_A, 6)
  await giveKit(rcon, NAME_B, 0)
  const fa = new ProbeClient(botA, NAME_B)
  const fb = new ProbeClient(botB, NAME_A)
  // A's client ticks since the start, to measure the gap between one round's last row and the next round's first
  let aTicks = 0
  let lastEnd = 0
  botA.on('physicsTick', () => { aTicks++ })
  const scripts = opt.scripts.split(/[\s,]+/).filter(Boolean)
  for (const script of scripts) {
    for (let round = 0; round < Number(opt.rounds); round++) {
      for (const [f, bot] of [[fa, botA], [fb, botB]]) {
        f.act(IDLE_ACTION)
        bot.deactivateItem()
      }
      // The server's shield cooldown from an axe disable late in the round outlives the round (an item cooldown
      // survives the teleport, and the bot client's reset forgot only the client's count), so every round after a late
      // disable started with B's raises refused for up to 100 ticks. Each fighter's count still runs from the
      // set_cooldown packet, so wait it out before the reset, plus 5 ticks for the packet's lag
      const carried = Math.max(fa.shieldCooldown, fb.shieldCooldown)
      const wait = carried > 0 ? carried + 5 : 0
      if (wait > 0) {
        await botA.waitForTicks(wait)
        process.stdout.write(`${script} round ${round}: waited ${wait} ticks for the server's shield cooldown\n`)
      }
      for (const f of [fa, fb]) f.reset(true)
      await killArrows()
      // a fresh crossbow (an unfired load would carry over) and exactly the kit's arrows
      await rcon.send(`clear ${NAME_A} minecraft:arrow`)
      await rcon.send(`clear ${NAME_B} minecraft:arrow`)
      await rcon.send(`item replace entity ${NAME_A} hotbar.2 with minecraft:crossbow[unbreakable={}]`)
      await rcon.send(`item replace entity ${NAME_A} inventory.0 with minecraft:arrow 6`)
      // the rod scripts (uhc_items.py): a fresh fishing rod in hotbar 4, cast and reeled through st.extra below
      if (script.startsWith('rod')) await rcon.send(`item replace entity ${NAME_A} hotbar.4 with minecraft:fishing_rod`)
      const [[ax, az], [bx, bz]] = P.START[script]
      const yawA = P.faceYaw(ax, az, bx, bz)
      const yawB = P.faceYaw(bx, bz, ax, az)
      for (const [n, x, z, yaw] of [[NAME_A, ax, az, yawA], [NAME_B, bx, bz, yawB]]) {
        await rcon.send(`tp ${n} ${fx(CX + x)} 100 ${fx(z)} ${mcYaw(yaw).toFixed(1)} 0`)
        await rcon.send(`effect give ${n} minecraft:instant_health 1 40 true`)
        await rcon.send(`effect give ${n} minecraft:saturation 1 10 true`)
      }
      botA.setQuickBarSlot(0)
      botB.setQuickBarSlot(0)
      await botA.waitForTicks(20)
      let seen = false
      for (let i = 0; i < 40 && !seen; i++) {
        await botA.waitForTicks(1)
        seen = !!botA.players[NAME_B]?.entity && !!botB.players[NAME_A]?.entity
      }
      if (!seen) throw new Error('the two bots do not see each other')
      // the round's header row: A's client ticks since the last row of the round before (gap) and how many of them
      // were the shield cooldown wait, read by simreal_pvp.py carried_rounds
      fs.writeSync(file, JSON.stringify({ s: script, r: round, t: -2, gap: aTicks - lastEnd, wait }) + '\n')
      await runRound(botA, botB, fa, fb, rcon, file, script, round)
      lastEnd = aTicks
      process.stdout.write(`${script} round ${round} done\n`)
    }
  }
  for (const [f, bot] of [[fa, botA], [fb, botB]]) {
    f.act(IDLE_ACTION)
    f.reset(true)
    bot.deactivateItem()
  }
  await killArrows()
  botA.quit('closing')
  botB.quit('closing')
  await new Promise(r => setTimeout(r, 500))
  for (const n of [NAME_A, NAME_B]) await rcon.send(`whitelist remove ${n}`)
  await rcon.send(`forceload remove ${CX - HALF - 2} ${-HALF - 2} ${CX + HALF + 2} ${HALF + 2}`)
  rcon.close()
  fs.closeSync(file)
  if (fs.existsSync(opt.out)) {
    const stamp = new Date().toISOString().replace(/[:.]/g, '-')
    fs.renameSync(opt.out, opt.out.replace(/\.jsonl$/, '') + `-before-${stamp}.jsonl`)
  }
  fs.renameSync(part, opt.out)
  process.stdout.write(`wrote ${opt.out}\n`)
  process.exit(0)
}

function snapshot (events, names) {
  const out = {}
  for (const k of Object.values(names)) out[k] = events[k]
  return out
}

function runRound (botA, botB, fa, fb, rcon, file, script, round) {
  return new Promise((resolve, reject) => {
    const stA = P.newState()
    const stB = P.newState()
    let t = 0
    let poll = 0
    let pending = 0
    let done = false
    const samples = []
    let akb = null
    let bkb = null
    let evA = snapshot(fa.events, EVENTS_A)
    let evB = snapshot(fb.events, EVENTS_B)
    const onVelA = p => { if (p.entityId === botA.entity.id) akb = [p.velocity.x, p.velocity.y, p.velocity.z] }
    const onVelB = p => { if (p.entityId === botB.entity.id) bkb = [p.velocity.x, p.velocity.y, p.velocity.z] }
    const finish = () => {
      if (done) return
      done = true
      botA.removeListener('physicsTick', onTick)
      botA._client.removeListener('entity_velocity', onVelA)
      botB._client.removeListener('entity_velocity', onVelB)
      // the arrow replies still on their way, then the round's arrow samples as one line
      const flush = () => {
        if (pending > 0) return setTimeout(flush, 50)
        fs.writeSync(file, JSON.stringify({ s: script, r: round, t: -1, arrows: samples }) + '\n')
        resolve()
      }
      flush()
    }
    const onTick = () => {
      try {
        const a = botA.entity
        const b = botB.entity
        const seenB = botA.players[NAME_B]?.entity
        const seenA = botB.players[NAME_A]?.entity
        let aa = null
        let ba = null
        if (t < P.TICKS && t % 2 === 0 && seenB && seenA) {
          aa = P.act(script, 0, stA, a.position.x - CX, a.position.y, a.position.z, a.yaw, a.pitch,
            seenB.position.x - CX, seenB.position.y, seenB.position.z)
          ba = P.act(script, 1, stB, b.position.x - CX, b.position.y, b.position.z, b.yaw, b.pitch,
            seenA.position.x - CX, seenA.position.y, seenA.position.z)
        }
        const nowA = snapshot(fa.events, EVENTS_A)
        const nowB = snapshot(fb.events, EVENTS_B)
        const row = { s: script, r: round, t,
          ax: r3(a.position.x - CX), ay: r3(a.position.y), az: r3(a.position.z),
          avx: r3(a.velocity.x), avy: r3(a.velocity.y), avz: r3(a.velocity.z), ahp: r3(botA.health),
          ayaw: r3(a.yaw), apitch: r3(a.pitch),
          bx: r3(b.position.x - CX), by: r3(b.position.y), bz: r3(b.position.z),
          bvx: r3(b.velocity.x), bvy: r3(b.velocity.y), bvz: r3(b.velocity.z), bhp: r3(botB.health) }
        // A's fishing hook as the client sees it (metadata 8 is the hooked entity's id plus 1, 0 for none)
        const hook = Object.values(botA.entities).find(e => e.name === 'fishing_bobber')
        row.hx = hook ? r3(hook.position.x - CX) : null
        row.hy = hook ? r3(hook.position.y) : null
        row.hz = hook ? r3(hook.position.z) : null
        row.hooked = hook ? ((hook.metadata?.[8] ?? 0) ? 1 : 0) : null
        for (const [k, name] of Object.entries(EVENTS_A)) row[k] = nowA[name] - evA[name]
        for (const [k, name] of Object.entries(EVENTS_B)) row[k] = nowB[name] - evB[name]
        evA = nowA
        evB = nowB
        row.bshield = fb.shieldUp ? 1 : 0
        row.bscd = fb.shieldCooldown
        row.atss = fa.ticksSinceSwing
        row.asprint = botA.getControlState('sprint') ? 1 : 0
        row.asprs = ((a.metadata?.[0] ?? 0) & 0x08) !== 0 ? 1 : 0
        row.akb = akb ? r3(Math.hypot(akb[0], akb[2])) : null
        row.akby = akb ? r3(akb[1]) : null
        row.bkb = bkb ? r3(Math.hypot(bkb[0], bkb[2])) : null
        row.bkby = bkb ? r3(bkb[1]) : null
        row.aa = aa
        row.ba = ba
        fs.writeSync(file, JSON.stringify(row) + '\n')
        akb = null
        bkb = null
        if (row.ashot > 0) poll = 80
        if (poll > 0) {
          poll--
          const tt = t
          pending++
          readArrows(rcon).then(list => {
            pending--
            for (const s of list ?? []) {
              // the arrow's identity is settled by simreal_pvp.py from one tick to the next (id "?")
              samples.push([tt, '?', r3(s[0]), r3(s[1]), r3(s[2]), r3(s[3]), r3(s[4]), r3(s[5]), s[6]])
              if (!s[6]) poll = Math.max(poll, 30)
            }
          }).catch(() => { pending-- })
        }
        if (aa) fa.act(aa)
        if (ba) fb.act(ba)
        if (stA.extra === 'rod') {
          // FishingRodItem.use: the first right click casts, the next one reels (the pull on a hooked player)
          stA.extra = null
          if (botA.quickBarSlot !== 4) botA.setQuickBarSlot(4)
          botA.activateItem()
        }
        if (t++ >= P.TICKS) finish()
      } catch (err) {
        done = true
        botA.removeListener('physicsTick', onTick)
        reject(err)
      }
    }
    botA._client.on('entity_velocity', onVelA)
    botB._client.on('entity_velocity', onVelB)
    botA.on('physicsTick', onTick)
  })
}

main().catch(e => { console.error(e); process.exit(1) })
