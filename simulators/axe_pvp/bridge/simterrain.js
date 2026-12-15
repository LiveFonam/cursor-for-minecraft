// The real side of simterrain.py: plays the scripted bots of bridge/probes_terrain.js alone on a server you run,
// one JSON line per tick, for `uv run simterrain.py report`.
//
//   node bridge/simterrain.js --arena 32 --rounds 2 --out traces/terrain/real.jsonl [--scripts step,slab]
//
// It builds its own arena at the arena's spot (31 by 31 with concrete floor tiles, so adventure mode can place on
// the floor), walls and a ceiling up to CEILING for the fall scripts, no pillars and no mob, so use an arena number
// nothing else on the server uses. The bot is in adventure mode with cobblestone and a bucket that may be placed
// on the same blocks (realbot.js PLACE_ON), and acts through bridge/probe_client.js every second tick, plus
// bridge/terrain_actions.js for placing and buckets.

const fs = require('fs')
const path = require('path')
const { makeBot, ARENA_SPACING, HALF, PLACE_ON, loadConfig } = require('./realbot')
const { Rcon } = require('./rcon')
const { ProbeClient, IDLE_ACTION } = require('./probe_client')
// --probes NAME loads ./probes_NAME.js (terrain by default), with optional setup(rcon, name, script, cx), extra(bot, rcon, e) and fields(bot) hooks
const probesOf = (() => { const i = process.argv.indexOf('--probes'); return i >= 0 ? process.argv[i + 1] : 'terrain' })()
const P = require(`./probes_${probesOf}`)
const TA = require('./terrain_actions')

const config = loadConfig()
const argv = process.argv.slice(2)
const opt = { arena: 32, rounds: 2, out: 'traces/terrain/real.jsonl', scripts: P.SCRIPTS.join(','), name: null }
for (let i = 0; i < argv.length; i += 2) opt[argv[i].replace(/^--/, '')] = argv[i + 1]
const ARENA = Number(opt.arena)
const NAME = opt.name ?? `simterrain${ARENA}`
const CX = ARENA * ARENA_SPACING
const TILE = 4
const HEALTH = 1000
const TILE_BLOCKS = ['yellow_concrete', 'black_concrete']
const r3 = x => (x == null ? null : Math.round(x * 1000) / 1000)
const r4 = x => (x == null ? null : Math.round(x * 10000) / 10000)
const mcYaw = mfYaw => ((Math.PI - mfYaw) * 180 / Math.PI)
const fx = v => v.toFixed(3)
let rcon = null // the round loop's extra commands (probes_uhc.js) use it too

function floorCommands () {
  const cmds = []
  for (let tx = -HALF; tx <= HALF; tx += TILE) {
    for (let tz = -HALF; tz <= HALF; tz += TILE) {
      const block = TILE_BLOCKS[((tx + HALF) / TILE + (tz + HALF) / TILE) % 2]
      const x2 = Math.min(tx + TILE - 1, HALF)
      const z2 = Math.min(tz + TILE - 1, HALF)
      cmds.push(`fill ${CX + tx} 99 ${tz} ${CX + x2} 99 ${z2} ${block}`)
    }
  }
  return cmds
}

// The layout of combatsim/probes_terrain.py as fill commands: (kind, x, y, z, w, d, h) in arena coordinates
function layoutCommands (layout) {
  const cmds = []
  for (const [kind, x, y, z, w, d, h] of layout) {
    const x1 = CX + x
    const x2 = CX + x + w - 1
    const z2 = z + d - 1
    if (kind === 'step') cmds.push(`fill ${x1} ${y} ${z} ${x2} ${y + h - 1} ${z2} stone_bricks`)
    else if (kind === 'slab') cmds.push(`fill ${x1} ${y} ${z} ${x2} ${y} ${z2} stone_brick_slab[type=bottom]`)
    else if (kind === 'hole') cmds.push(`fill ${x1} ${y} ${z} ${x2} ${y} ${z2} air`)
    else if (kind === 'water') cmds.push(`fill ${x1} ${y} ${z} ${x2} ${y} ${z2} water`)
    else if (kind === 'lava') cmds.push(`fill ${x1} ${y} ${z} ${x2} ${y} ${z2} lava`)
    else if (kind === 'fire') cmds.push(`fill ${x1} ${y} ${z} ${x2} ${y} ${z2} fire`)
    else if (kind === 'web') cmds.push(`fill ${x1} ${y} ${z} ${x2} ${y + h - 1} ${z2} cobweb`) // probes_items.js (uhc_items.py)
  }
  return cmds
}

const rowCode = block => {
  if (!block) return 'a'
  if (block.name === 'water') return `w${8 - (block.metadata >= 8 ? 0 : block.metadata)}`
  if (block.name === 'lava') return `l${8 - (block.metadata >= 8 ? 0 : block.metadata)}`
  if (block.name === 'fire') return 'f'
  if (block.name.endsWith('_slab')) return 'h'
  if (block.boundingBox === 'block') return 's'
  return 'a'
}

async function main () {
  fs.mkdirSync(path.dirname(opt.out), { recursive: true })
  const part = opt.out + '.part'
  const file = fs.openSync(part, 'w')
  rcon = new Rcon(config.host, config.rcon_port, config.rcon_password)
  await rcon.connect()
  await rcon.send(`whitelist add ${NAME}`)
  await rcon.send('gamerule natural_health_regeneration false')
  await rcon.send(`forceload add ${CX - HALF - 2} ${-HALF - 2} ${CX + HALF + 2} ${HALF + 2}`)
  const clearArena = async () => {
    await rcon.send(`fill ${CX - HALF - 1} 99 ${-HALF - 1} ${CX + HALF + 1} ${P.CEILING} ${HALF + 1} barrier hollow`)
    await rcon.send(`fill ${CX - HALF} 98 ${-HALF} ${CX + HALF} 98 ${HALF} stone`)
    for (const c of floorCommands()) await rcon.send(c)
    // the fill limit is 32768 blocks, so the inside is cleared in slices
    for (let y = 100; y < P.CEILING; y += 4) {
      await rcon.send(`fill ${CX - HALF} ${y} ${-HALF} ${CX + HALF} ${Math.min(y + 3, P.CEILING - 1)} ${HALF} air`)
    }
    await rcon.send(`kill @e[type=minecraft:item,x=${CX},y=100,z=0,distance=..40]`)
  }
  await clearArena()
  const bot = await makeBot(NAME)
  await rcon.send(`gamemode adventure ${NAME}`)
  await rcon.send(`effect clear ${NAME}`)
  // 1000 health as in simreal.js: a bot that dies in the lava respawns at the world spawn over the void and every
  // later round is lost (the first run), the damage rhythm is what the report compares
  await rcon.send(`attribute ${NAME} minecraft:max_health base set ${HEALTH}`)
  const fighter = new ProbeClient(bot, '')
  fighter.enemy.lookup = () => null

  const scripts = opt.scripts.split(',')
  for (const script of scripts) {
    for (let round = 0; round < Number(opt.rounds); round++) {
      fighter.act(IDLE_ACTION)
      fighter.reset(true)
      bot.deactivateItem()
      await clearArena()
      for (const c of layoutCommands(P.LAYOUTS[script])) await rcon.send(c)
      await rcon.send(`clear ${NAME}`)
      const kit = P.KIT[script] ?? {}
      const on = JSON.stringify(JSON.parse(PLACE_ON))
      const items = [['armor.head', 'diamond_helmet'], ['armor.chest', 'diamond_chestplate'], ['armor.legs', 'diamond_leggings'],
        ['armor.feet', 'diamond_boots'], ['hotbar.0', 'diamond_axe'], ['hotbar.1', 'diamond_sword'], ['weapon.offhand', 'shield']]
      if (kit.blocks) items.push(['hotbar.5', `cobblestone[can_place_on=[{blocks:${on}}]] ${kit.blocks}`])
      if (kit.water) items.push(['hotbar.6', `water_bucket[can_place_on=[{blocks:${on}}]]`])
      if (kit.lava) items.push(['hotbar.6', `lava_bucket[can_place_on=[{blocks:${on}}]]`])
      if (P.items) items.push(...P.items(script)) // the probe module's own kit entries [slot, item]
      for (const [slot, item] of items) {
        const reply = await rcon.send(`item replace entity ${NAME} ${slot} with minecraft:${item}`)
        if (process.env.MCSIM_PROBE_DEBUG) process.stdout.write(`[item] ${slot} ${item}: ${reply}\n`)
      }
      // a dip in water puts out any fire left from the round before (the first run's fire round started burning)
      await rcon.send(`fill ${CX - HALF} 100 ${-HALF} ${CX - HALF} 100 ${-HALF} water`)
      await rcon.send(`tp ${NAME} ${fx(CX - HALF + 0.5)} 100 ${fx(-HALF + 0.5)} 0 0`)
      await bot.waitForTicks(4)
      await rcon.send(`fill ${CX - HALF} 100 ${-HALF} ${CX - HALF} 100 ${-HALF} air`)
      const [[bx, bz], yaw] = P.START[script]
      await rcon.send(`tp ${NAME} ${fx(CX + bx)} ${P.startY(script)} ${fx(bz)} ${mcYaw(yaw).toFixed(1)} 0`)
      await rcon.send(`effect give ${NAME} minecraft:instant_health 1 40 true`)
      await rcon.send(`effect give ${NAME} minecraft:saturation 1 10 true`)
      if (P.setup) await P.setup(rcon, NAME, script, CX, bot)
      bot.setQuickBarSlot(0)
      await bot.waitForTicks(30)
      await runRound(bot, fighter, file, script, round)
      process.stdout.write(`${script} round ${round} done, health ${bot.health}\n`)
    }
  }
  fighter.act(IDLE_ACTION)
  fighter.reset(true)
  await clearArena()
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

function runRound (bot, fighter, file, script, round) {
  const { Vec3 } = require('vec3')
  return new Promise(resolve => {
    const st = P.newState()
    let t = 0
    let pending = null // the extra command in flight: {kind, spot, taken}
    let moved = 0 // server position corrections since the last tick (mineflayer forcedMove, which also clears onGround)
    let movedTo = null // where the last correction put the bot (x relative to the arena)
    const onMoved = () => { moved++; movedTo = r3(bot.entity.position.x - CX) }
    bot.on('forcedMove', onMoved)
    const onTick = () => {
      const me = bot.entity.position
      const v = bot.entity.velocity
      let a = null
      let extra = null
      if (t < P.TICKS && t % 2 === 0) {
        [a, extra] = P.act(script, st, me.x - CX, me.y, me.z, bot.entity.yaw, bot.entity.onGround, bot.health)
      }
      const feet = new Vec3(Math.floor(me.x), Math.floor(me.y), Math.floor(me.z))
      const row = []
      for (let x = -6; x <= 6; x++) row.push(rowCode(bot.blockAt(new Vec3(CX + x, 100, 0))))
      const under = rowCode(bot.blockAt(feet.offset(0, -1, 0)))
      const line = {
        s: script, r: round, t, bx: r3(me.x - CX), by: r3(me.y), bz: r3(me.z), bvx: r4(v.x), bvy: r4(v.y), bvz: r4(v.z),
        hp: r3(bot.health), ground: bot.entity.onGround ? 1 : 0, fire: (bot.entity.metadata?.[0] & 1) ? 1 : 0,
        water: bot.entity.isInWater ? 1 : 0, lava: bot.entity.isInLava ? 1 : 0, row: row.join(' '), under,
        a: extra, taken: pending && pending.done ? (pending.taken ? 1 : 0) : 0, tp: moved, tpx: movedTo
      }
      if (P.fields) Object.assign(line, P.fields(bot, t))
      moved = 0
      movedTo = null
      if (pending && pending.done) pending = null
      fs.writeSync(file, JSON.stringify(line) + '\n')
      if (a) fighter.act(a)
      if (extra) {
        const [kind, spot] = extra
        pending = { kind, spot, done: false, taken: false }
        const p = kind === 'place' ? TA.placeAt(bot, spot) : (kind === 'water' || kind === 'lava') ? TA.bucketAt(bot, spot) : P.extra(bot, rcon, extra)
        p.then(res => { pending.taken = !!res; pending.done = true }).catch(() => { pending.done = true })
      }
      if (t++ >= P.TICKS) {
        bot.removeListener('physicsTick', onTick)
        bot.removeListener('forcedMove', onMoved)
        resolve()
      }
    }
    bot.on('physicsTick', onTick)
  })
}

module.exports = { layoutCommands, floorCommands, rowCode }

if (require.main === module) main().catch(e => { console.error(e); process.exit(1) })
