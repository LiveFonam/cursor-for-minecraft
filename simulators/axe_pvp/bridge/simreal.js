// The real side of simreal.py: plays the 5 scripted bots of bridge/probes.js against the real zombie apex and Gad
// on a server you run and logs every tick, one JSON line per tick, for `uv run simreal.py report`.
//
//   node bridge/simreal.js --arena 30 --rounds 6 --out traces/zombie/real.jsonl [--mobs apex,gad] [--scripts still,circle]
//
// It builds its own flat arena at the arena's spot (31 by 31 inside barrier walls, no pillars), so use an arena
// number nothing else on the server uses. Both sides get 1000 health so every round lasts the full 300 ticks, as on
// the simulator side. Gad keeps its 3.5 blocks a second walk and never sprints. The bot acts through
// bridge/probe_client.js every second tick.

const fs = require('fs')
const path = require('path')
const { MOB_NBT, makeBot, ARENA_SPACING, HALF, loadConfig } = require('./realbot')
const { Rcon } = require('./rcon')
const { ProbeClient, IDLE_ACTION } = require('./probe_client')
const P = require('./probes')

const config = loadConfig()
const argv = process.argv.slice(2)
const opt = { arena: 30, rounds: 6, out: 'traces/zombie/real.jsonl', mobs: P.MOBS.join(','), scripts: P.SCRIPTS.join(','), name: null }
for (let i = 0; i < argv.length; i += 2) opt[argv[i].replace(/^--/, '')] = argv[i + 1]
const ARENA = Number(opt.arena)
const NAME = opt.name ?? `simreal${ARENA}`
const CX = ARENA * ARENA_SPACING
const HEALTH = 1000
const r3 = x => (x == null ? null : Math.round(x * 1000) / 1000)
const mcYaw = mfYaw => ((Math.PI - mfYaw) * 180 / Math.PI)
// a decimal point keeps the game from moving a whole number coordinate to the block's center
const fx = v => v.toFixed(3)

function mobData (kind, yawDeg) {
  const base = MOB_NBT[kind]
  const data = base.replace('Health:17.0f', `Health:${HEALTH}.0f`)
    .replace('max_health",base:17.0d', `max_health",base:${HEALTH}.0d`)
  if (data === base) throw new Error(`could not raise ${kind}'s health, MOB_NBT changed`)
  return data.slice(0, -1) + `,Rotation:[${yawDeg.toFixed(1)}f,0f]}`
}

async function main () {
  // The trace is written to a .part file and renamed when every round is done, and an older trace at the same path is
  // kept under a timestamped name, so a saved real trace is never lost (simreal.py replays and diffs it later)
  fs.mkdirSync(path.dirname(opt.out), { recursive: true })
  const part = opt.out + '.part'
  const file = fs.openSync(part, 'w')
  const rcon = new Rcon(config.host, config.rcon_port, config.rcon_password)
  await rcon.connect()
  const killMobs = () => rcon.send(`kill @e[type=minecraft:zombie,x=${CX},y=100,z=0,distance=..40]`)
  await rcon.send(`whitelist add ${NAME}`)
  await rcon.send('gamerule natural_health_regeneration false')
  await rcon.send(`forceload add ${CX - HALF - 2} ${-HALF - 2} ${CX + HALF + 2} ${HALF + 2}`)
  await rcon.send(`fill ${CX - HALF - 1} 99 ${-HALF - 1} ${CX + HALF + 1} 105 ${HALF + 1} barrier hollow`)
  await rcon.send(`fill ${CX - HALF} 98 ${-HALF} ${CX + HALF} 98 ${HALF} stone`)
  await rcon.send(`fill ${CX - HALF} 99 ${-HALF} ${CX + HALF} 99 ${HALF} smooth_stone`)
  await rcon.send(`fill ${CX - HALF} 100 ${-HALF} ${CX + HALF} 104 ${HALF} air`)
  await killMobs()
  const bot = await makeBot(NAME)
  await rcon.send(`gamemode survival ${NAME}`)
  await rcon.send(`effect clear ${NAME}`)
  await rcon.send(`clear ${NAME}`)
  // Unbreakable gear: 60 rounds of 1000 health took about 600 hits, the first trace's helmet broke during the fourth
  // script and the damage per mob hit read 14.0 instead of 4.76 from there on
  for (const [slot, item] of [['armor.head', 'diamond_helmet'], ['armor.chest', 'diamond_chestplate'],
    ['armor.legs', 'diamond_leggings'], ['armor.feet', 'diamond_boots'], ['hotbar.0', 'diamond_axe'],
    ['hotbar.1', 'diamond_sword'], ['weapon.offhand', 'shield']]) {
    await rcon.send(`item replace entity ${NAME} ${slot} with minecraft:${item}[unbreakable={}]`)
  }
  await rcon.send(`attribute ${NAME} minecraft:max_health base set ${HEALTH}`)
  const fighter = new ProbeClient(bot, '')
  const inArena = e => e && e.name === 'zombie' && Math.abs(e.position.x - CX) < HALF + 2 && Math.abs(e.position.z) < HALF + 2
  const findMob = () => Object.values(bot.entities).find(inArena) ?? null
  fighter.enemy.lookup = findMob

  const mobs = opt.mobs.split(',')
  const scripts = opt.scripts.split(',')
  for (const mob of mobs) {
    for (const script of scripts) {
      for (let round = 0; round < Number(opt.rounds); round++) {
        fighter.act(IDLE_ACTION)
        fighter.reset(true)
        bot.deactivateItem()
        await killMobs()
        const [[bx, bz], [mx, mz]] = P.START[script]
        const yawBot = P.faceYaw(bx, bz, mx, mz)
        const yawMob = P.faceYaw(mx, mz, bx, bz)
        await rcon.send(`tp ${NAME} ${fx(CX + bx)} 100 ${fx(bz)} ${mcYaw(yawBot).toFixed(1)} 0`)
        await rcon.send(`effect give ${NAME} minecraft:instant_health 1 40 true`)
        await rcon.send(`effect give ${NAME} minecraft:saturation 1 10 true`)
        bot.setQuickBarSlot(0)
        await bot.waitForTicks(20)
        await rcon.send(`summon minecraft:zombie ${fx(CX + mx)} 100 ${fx(mz)} ${mobData(mob, mcYaw(yawMob))}`)
        let seen = null
        for (let i = 0; i < 40 && !seen; i++) {
          await bot.waitForTicks(1)
          seen = findMob()
        }
        if (!seen) throw new Error(`${mob} not seen after its summon`)
        await runRound(bot, fighter, findMob, file, script, mob, round)
        process.stdout.write(`${mob} ${script} round ${round} done\n`)
      }
    }
  }
  fighter.act(IDLE_ACTION)
  fighter.reset(true)
  await killMobs()
  bot.quit('closing')
  await new Promise(r => setTimeout(r, 500))
  await rcon.send(`whitelist remove ${NAME}`)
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

function runRound (bot, fighter, findMob, file, script, mob, round) {
  return new Promise(resolve => {
    const st = P.newState()
    let t = 0
    let swing = 0
    // The velocity packets the server sent this tick: the bot's own (bkb) and the mob's (mkb), in blocks a tick, so a
    // knockback can be compared with the simulator's number and not only with the position change
    let bkb = null
    let mkb = null
    const onSwing = e => { const m = findMob(); if (m && e.id === m.id) swing = 1 }
    const onVelocity = packet => {
      const v = [r3(packet.velocity.x), r3(packet.velocity.y), r3(packet.velocity.z)]
      const m = findMob()
      if (packet.entityId === bot.entity.id) bkb = v
      else if (m && packet.entityId === m.id) mkb = v
    }
    const onTick = () => {
      const me = bot.entity.position
      const v = bot.entity.velocity
      const m = findMob()
      const h = m?.metadata?.[9]
      let a = null
      if (t < P.TICKS && t % 2 === 0 && m) {
        a = P.act(script, st, me.x - CX, me.z, bot.entity.yaw, m.position.x - CX, m.position.z)
      }
      const row = {
        s: script, m: mob, r: round, t, bx: r3(me.x - CX), bz: r3(me.z), by: r3(me.y), bvx: r3(v.x), bvz: r3(v.z),
        bhp: r3(bot.health), mx: m ? r3(m.position.x - CX) : null, mz: m ? r3(m.position.z) : null,
        mhp: typeof h === 'number' ? r3(h) : null, matk: swing, shield: fighter.shieldUp ? 1 : 0, a, bkb, mkb
      }
      fs.writeSync(file, JSON.stringify(row) + '\n')
      swing = 0
      bkb = null
      mkb = null
      if (a) fighter.act(a)
      if (t++ >= P.TICKS) {
        bot.removeListener('physicsTick', onTick)
        bot.removeListener('entitySwingArm', onSwing)
        bot._client.removeListener('entity_velocity', onVelocity)
        resolve()
      }
    }
    bot.on('entitySwingArm', onSwing)
    bot._client.on('entity_velocity', onVelocity)
    bot.on('physicsTick', onTick)
  })
}

main().catch(e => { console.error(e); process.exit(1) })
