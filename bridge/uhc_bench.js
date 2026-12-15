// The UHC fighter against one opponent on a real server, and the tally of how it went.
//
//   node uhc_bench.js --model <fight.zip> --host <server> --user <name> --opponent <name> [--rounds 25]
//   node uhc_bench.js --model <fight.zip> --dry                       the whole loop with no server
//
// What it does each decision. It asks the client for a report, sends it to uhc_policy.py, and applies the 12
// head action that comes back. The policy process owns the observation, so this file never builds an input,
// and the round boundary is sent at every spawn because the block inputs are history.
//
// The dry mode is not a toy. It runs the same loop, the same pipe and the same policy process against the
// fake client of uhc_stub.js, so the thing that cannot be checked without a server is only the server. A
// decision that errors, a field that falls back, a mismatched action width or a dropped round boundary all
// show up in dry mode, which is the point of having it.
//
// It does not restart anything and it leaves the server alone apart from the accounts it plays on. It does
// clear the arena between rounds: everything above the floor back to air, the stone floor restored, and every
// dropped item and loose entity removed. That is not tidiness. Water poured in one round is free clutch
// terrain in the next and changes the block inputs, and a dead fighter's kit lying on the floor would hand
// the next round the golden apples the harness had just taken away, which would quietly destroy the no
// apples and no items measurements.

const path = require('path')
// Before anything that can pull in mineflayer. The patch rewrites prismarine-physics on disk so movement is
// cut while an item is in use, which is what vanilla does and what the fighter trained against, and it is a
// side effect module rather than a function. Requiring it late, or calling it, is how this file first failed.
require(path.join(__dirname, 'patch-physics.js'))

const { spawn } = require('child_process')
const readline = require('readline')

const { UhcFighter } = require(path.join(__dirname, 'uhc.js'))
const { Rcon } = require(path.join(__dirname, 'rcon.js'))

const ROOT = path.join(__dirname, '..')
const DEFAULT_ROUNDS = 25
const prepLayout = require('./prep_layout')
const { FightRecorder } = require('./fight_recorder')
const DECISION_TICKS = 2
const JOIN_TIMEOUT_MS = 60000
const ROUND_TIMEOUT_TICKS = 2400

function parseArgs (argv) {
  const out = { rounds: DEFAULT_ROUNDS, port: 25565, host: '127.0.0.1', worldSeed: 0, worldSize: 128 }
  for (let i = 2; i < argv.length; i++) {
    const key = argv[i]
    if (!key.startsWith('--')) continue
    const name = key.slice(2)
    if (name === 'health-floor') { out.healthFloor = argv[++i]; continue }
    if (name === 'dry' || name === 'no-scripts' || name === 'sample' || name === 'flat' || name === 'wait-go' || name === 'extra-time') { out[name] = true; continue }
    if (name === 'arena-half') { out.arenaHalf = argv[++i]; continue }
    out[name] = argv[++i]
  }
  if (!out.model) throw new Error('--model is required, a saved UHC fight network')
  // The policy process runs from the repository root, so a path given relative to here is made absolute first
  out.model = path.resolve(out.model)
  out.rounds = Number(out.rounds)
  out.worldSeed = Number(out.worldSeed ?? out['world-seed'] ?? 0)
  out.worldSize = Number(out.worldSize ?? out['world-size'] ?? 128)
  return out
}

// The policy process, one JSON line each way. It owns the network and the observation.
class Brain {
  constructor (opts) {
    const args = ['uhc_policy.py', '--model', opts.model,
      '--world-seed', String(opts.worldSeed), '--world-size', String(opts.worldSize)]
    if (opts.experts) args.push('--experts', opts.experts)
    if (opts.flat) args.push('--flat')
    if (opts['no-scripts']) args.push('--no-scripts')
    if (opts.sample) args.push('--sample')
    const python = opts.python ?? process.env.UHC_PYTHON ?? 'python3'
    this.proc = spawn(python, args, {
      cwd: ROOT,
      stdio: ['pipe', 'pipe', 'inherit'],
      env: { ...process.env, PYTHONPATH: process.env.PYTHONPATH ?? path.join(ROOT, 'fighter', 'src') }
    })
    this.lines = readline.createInterface({ input: this.proc.stdout })
    this.queue = []
    this.waiting = []
    this.lines.on('line', line => {
      const msg = JSON.parse(line)
      const next = this.waiting.shift()
      if (next) next(msg)
      else this.queue.push(msg)
    })
    this.id = 0
  }

  read () {
    if (this.queue.length) return Promise.resolve(this.queue.shift())
    return new Promise(resolve => this.waiting.push(resolve))
  }

  async hello () {
    const msg = await this.read()
    if (msg.error) throw new Error('the policy process refused to start: ' + msg.error)
    return msg.hello
  }

  send (msg) {
    this.proc.stdin.write(JSON.stringify(msg) + '\n')
    return this.read()
  }

  newRound () {
    return this.send({ id: ++this.id, round: 'new' })
  }

  decide (state) {
    return this.send({ id: ++this.id, state })
  }

  stop () {
    try { this.proc.stdin.end() } catch {}
    this.proc.kill()
  }
}

// The kit both sides get. It is the UHC kit the fighter trained against: a sword and an axe, a shield, a
// bow with arrows, apples, a water bucket, blocks, cobwebs, a pearl and a rod, under full diamond.
// The tier test UHC kit, the real kit players use: the HelixCraft Minecraft-PVP-Kits UHC shulker,
// which 12 published UHC tutorials agree with. The 2 golden heads are 2 more golden
// apples, the server has no head item. Pearls and the rod are gone, the tier kit has neither. The shield goes to
// the off hand below.
// 3 golden apples instead of 10. With 10, each side carries about 100 HP of healing through
// Protection diamond and a fight takes about 40 clean crits, far too slow. Damage stays vanilla.
const KIT = [
  'diamond_sword[enchantments={sharpness:3}]', 'diamond_axe[enchantments={efficiency:3}]', 'golden_apple 3',
  'oak_planks 128', 'water_bucket 4', 'lava_bucket 2', 'crossbow[enchantments={piercing:1}]',
  'cobweb 8', 'bow[enchantments={power:1}]', 'arrow 10', 'diamond_pickaxe[enchantments={efficiency:3}]'
]
// Live bug: the bot was kitted with /give in KIT order, so its hotbar read sword, axe, apples, planks,
// planks, water, water, water, water, while the bridge (fighter.js SLOT_OF) takes the axe from slot 0, the sword
// from 1, the crossbow from 2 and the bow from 3, and only looks for items in the hotbar. Live, its "crossbow"
// was the apples, its "bow" the planks (the audit saw planks held at every round start, looking 40 degrees down),
// axe and sword were swapped, and lava, cobwebs, bow and crossbow sat in the main inventory where it never used
// them. The bot now gets this exact layout, the same items and counts as KIT, with one of each kit item in the
// hotbar and the spares in the inventory (uhc.js swaps a spare in when a hotbar stack runs out).
const BOT_LAYOUT = [
  ['hotbar.0', 'diamond_axe[enchantments={efficiency:3}]', 1], ['hotbar.1', 'diamond_sword[enchantments={sharpness:3}]', 1],
  ['hotbar.2', 'crossbow[enchantments={piercing:1}]', 1], ['hotbar.3', 'bow[enchantments={power:1}]', 1],
  ['hotbar.4', 'golden_apple', 3], ['hotbar.5', 'oak_planks', 64], ['hotbar.6', 'water_bucket', 1],
  ['hotbar.7', 'lava_bucket', 1], ['hotbar.8', 'cobweb', 8],
  ['inventory.0', 'oak_planks', 64], ['inventory.1', 'water_bucket', 1], ['inventory.2', 'water_bucket', 1],
  ['inventory.3', 'water_bucket', 1], ['inventory.4', 'lava_bucket', 1], ['inventory.5', 'arrow', 10],
  ['inventory.6', 'diamond_pickaxe[enchantments={efficiency:3}]', 1]
]
const ARMOUR = [
  ['head', 'diamond_helmet[enchantments={protection:3}]'], ['chest', 'diamond_chestplate[enchantments={protection:2}]'],
  ['legs', 'diamond_leggings[enchantments={protection:2}]'], ['feet', 'diamond_boots[enchantments={protection:3}]']
]
// How far apart a round opens. The simulator opens at 24 to 28 blocks and the fighter closes that, but it
// does not always close it live: against SynthSarcasm, which stands still until something hits it, 5 rounds
// in a row ran the full 120 seconds at 20 health each with the 2 of them 9 blocks apart and neither moving.
// That is a standoff and it measures nothing. A shorter opening puts the fighter inside the melee slot's
// 4.5 blocks almost at once, so a fight actually starts, and the opening is now a setting rather than a
// number buried in the file.
const DEFAULT_GAP = 12
function spotsFor (gap) {
  const half = Math.max(1, Math.round(gap / 2))
  return { me: [64 - half, 65, 64], them: [64 + half, 65, 64] }
}

// Sets a round up over RCON. Everything here works on this build. `gamerule` does not, which is why the
// arena keeper in bench-run.sh holds the world at noon and sweeps mobs instead.
class Arena {
  constructor (opts) {
    // The RCON password comes from --rcon-password or the RCON_PASSWORD environment variable, never a default.
    this.rconPassword = opts.rconPassword ?? opts['rcon-password'] ?? process.env.RCON_PASSWORD
    this.rcon = new Rcon(opts.rconHost ?? opts.host ?? '127.0.0.1',
      Number(opts.rconPort ?? opts['rcon-port'] ?? 25576), this.rconPassword)
    this.me = opts.user ?? 'uhcfighter'
    this.them = opts.opponent ?? 'target'
    this.spots = spotsFor(Number(opts.gap ?? DEFAULT_GAP))
    this.half = Number(opts.arenaHalf ?? opts['arena-half'] ?? 16)
    this.waitRespawn = Number(opts['wait-respawn'] ?? 0)
    this.layout = null  // the opponent's inventory as they arranged it in prep (--wait-go), restored each round
    this.ready = false
  }

  async connect () {
    if (!this.rconPassword) {
      throw new Error('RCON_PASSWORD is not set. Set it (or pass --rcon-password) to the rcon.password in the server.properties of the bench server')
    }
    await this.rcon.connect()
    this.ready = true
    for (const who of [this.me, this.them]) await this.rcon.send('op ' + who)
    const a = await this.buildWalls()
    if (a) {
      console.log('arena walled from %d,%d to %d,%d, %d blocks across, barriers 12 high',
        a.x1, a.z1, a.x2, a.z2, a.half * 2)
    }
  }

  // The arena, centred on 64, 64 with its floor at y 64, which is where the flat training world puts its
  // top layer. `half` is settable: 16 gives a 32 block box, which is a duel rather than a search. The clean
  // box is 1 wider than the walls so a fill cannot leave a ring of rubbish against them.
  arenaBox () {
    const half = Math.max(6, Math.round(Number(this.half ?? 16)))
    return {
      half,
      x1: 64 - half, z1: 64 - half, x2: 64 + half, z2: 64 + half,
      floor: 64, top: 64 + 12
    }
  }

  // Invisible, unbreakable walls on the 4 edges, 12 high, so neither fighter can walk or pillar out of the
  // round. The fighter cannot perceive them: they are on the server and not in the live arena's own
  // simulator world, so its block inputs read open ground where a barrier stands. It will stop at one
  // without knowing why, which is still better than an arena it can wander out of and find nobody in.
  async buildWalls () {
    if (!this.ready) return
    const a = this.arenaBox()
    const top = a.floor + 12
    const walls = [
      [a.x1, a.floor + 1, a.z1, a.x1, top, a.z2],
      [a.x2, a.floor + 1, a.z1, a.x2, top, a.z2],
      [a.x1, a.floor + 1, a.z1, a.x2, top, a.z1],
      [a.x1, a.floor + 1, a.z2, a.x2, top, a.z2]
    ]
    for (const [x1, y1, z1, x2, y2, z2] of walls) {
      await this.rcon.send(`fill ${x1} ${y1} ${z1} ${x2} ${y2} ${z2} minecraft:barrier`)
    }
    return a
  }

  async cleanArena () {
    if (!this.ready) return
    const a = this.arenaBox()
    // Everything inside the walls goes back to air, which removes poured water and lava, cobwebs, and any
    // block either fighter placed. Then the floor is restored in case a bucket or a fire ate it, and the
    // walls go back up, because the air fill takes the inside faces of them with it.
    const inx1 = a.x1 + 1
    const inz1 = a.z1 + 1
    const inx2 = a.x2 - 1
    const inz2 = a.z2 - 1
    await this.rcon.send(`fill ${inx1} ${a.floor + 1} ${inz1} ${inx2} ${a.top} ${inz2} minecraft:air`)
    await this.rcon.send(`fill ${a.x1} ${a.floor} ${a.z1} ${a.x2} ${a.floor} ${a.z2} minecraft:stone`)
    await this.buildWalls()
    // Dropped kits, arrows, thrown pearls, fishing bobbers and anything else loose. A corpse's golden
    // apples lying on the floor would hand the next round a kit the harness had just cleared.
    await this.rcon.send('kill @e[type=minecraft:item]')
    await this.rcon.send('kill @e[type=!minecraft:player]')
  }

  // Whether the opponent is on the server. A round set up before they join hands them nothing.
  // The opponent's deaths from a deathCount scoreboard: a human who dies and respawns was never seen as dead, because
  // the dead body's health never reached the bot before it was removed, so the round ran on to a timeout draw
  async deaths () {
    if (!this.deathBoard) {
      await this.rcon.send('scoreboard objectives add benchdeaths deathCount').catch(() => {})
      this.deathBoard = true
    }
    const reply = String(await this.rcon.send('scoreboard players get ' + this.them + ' benchdeaths').catch(() => ''))
    const m = reply.replace(/§./g, '').match(/has (\d+)/)
    return m ? Number(m[1]) : 0
  }

  async isOnline () {
    const list = await this.rcon.send('list').catch(() => '')
    const names = String(list).replace(/§./g, '').split(':').pop().split(',').map(x => x.trim())
    return names.includes(this.them)
  }

  // Read the opponent's inventory and off hand as they are now, the layout every later round restores.
  async snapshot () {
    // One element at a time: the whole Inventory is longer than one RCON reply, which cut it to 1 slot
    const inventory = []
    for (let i = 0; i < 41; i++) {
      const reply = await this.rcon.send('data get entity ' + this.them + ' Inventory[' + i + ']').catch(() => '')
      const item = prepLayout.parseOne(reply)
      if (!item) break
      inventory.push(item)
    }
    const off = await this.rcon.send('data get entity ' + this.them + ' equipment.offhand').catch(() => '')
    if (inventory.length) this.layout = { inventory, offhand: prepLayout.parseOne(off) }
    return this.layout
  }

  // Both back on their start spots, facing each other, at full health, for the countdown.
  async place () {
    for (const [who, spot, yaw] of [[this.me, this.spots.me, 90], [this.them, this.spots.them, -90]]) {
      await this.rcon.send('effect give ' + who + ' minecraft:instant_health 1 20 true')
      await this.rcon.send('tp ' + who + ' ' + spot.join(' ') + ' ' + yaw + ' 0')
    }
  }

  async resetRound () {
    if (!this.ready) return
    await this.cleanArena()
    // A dead opponent cannot be healed, kitted or teleported, and every round after its death reads as a
    // draw at full health on both sides. That is how 4 rounds of a SynthSarcasm run became 9, with the
    // last 5 played against a corpse. The server will not respawn a client for us, so the check is here
    // and the round says so rather than being recorded.
    let health = await this.rcon.send('data get entity ' + this.them + ' Health').catch(() => '')
    // --wait-respawn N: a human opponent presses Respawn, so they get N seconds before being called dead
    for (let waited = 0; waited < this.waitRespawn && /:\s*0(\.0+)?f?(\s|$)/.test(String(health)); waited++) {
      if (waited === 0) console.log('waiting up to %d s for %s to press Respawn', this.waitRespawn, this.them)
      await new Promise(resolve => setTimeout(resolve, 1000))
      health = await this.rcon.send('data get entity ' + this.them + ' Health').catch(() => '')
    }
    if (/:\s*0(\.0+)?f?(\s|$)/.test(String(health))) {
      this.opponentDead = true
      console.log('the opponent is dead and cannot be reset, so nothing after this is a measurement')
    }
    for (const [who, spot] of [[this.me, this.spots.me], [this.them, this.spots.them]]) {
      await this.rcon.send('gamemode survival ' + who)
      await this.rcon.send('clear ' + who)
      await this.rcon.send('effect clear ' + who)
      // Instant health at a high amplifier fills the bar, and saturation fills the food bar, which is what
      // stops the hunger drain deciding a round.
      await this.rcon.send('effect give ' + who + ' minecraft:instant_health 1 20 true')
      await this.rcon.send('effect give ' + who + ' minecraft:saturation 2 20 true')
      if (who === this.them && this.layout) {
        // the kit back in the arrangement they made in prep (prep_layout.js)
        for (const cmd of prepLayout.restoreCommands(who, this.layout)) await this.rcon.send(cmd)
      } else if (who === this.me) {
        for (const [slot, item, count] of BOT_LAYOUT) await this.rcon.send('item replace entity ' + who + ' ' + slot + ' with ' + item + ' ' + count)
        await this.rcon.send('item replace entity ' + who + ' weapon.offhand with minecraft:shield')
      } else {
        for (const item of KIT) await this.rcon.send('give ' + who + ' ' + item)
        // the shield starts in the off hand: a right click with the sword out only raises it from there,
        // so with it in the inventory the bot's shield never came up in a live round
        await this.rcon.send('item replace entity ' + who + ' weapon.offhand with minecraft:shield')
      }
      for (const [slot, piece] of ARMOUR) await this.rcon.send('item replace entity ' + who + ' armor.' + slot + ' with minecraft:' + piece)
      await this.rcon.send('tp ' + who + ' ' + spot.join(' '))
    }
    // Face each other, so neither opens the round looking the wrong way.
    await this.rcon.send('tp ' + this.me + ' ' + this.spots.me.join(' ') + ' 90 0')
    await this.rcon.send('tp ' + this.them + ' ' + this.spots.them.join(' ') + ' -90 0')
    await this.rcon.send('time set noon')
  }

  close () {
    try { this.rcon.close() } catch {}
  }
}

function average (values) {
  return values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0
}

class Tally {
  constructor () {
    this.rounds = []
    this.errors = 0
    this.missing = new Set()
    this.chargedHits = 0
    this.sprintHits = 0
    this.damageTaken = 0
    this.blocksPlaced = 0
    this.knockSprint = []
    this.knockWalk = []
  }

  note (outcome, myHealth, theirHealth, decisions, events) {
    this.rounds.push({ outcome, myHealth, theirHealth, decisions })
    // The fighter's own counters reset every round, so they are accumulated here. This is the only
    // place the live run can answer whether the sprint reset survives a real connection.
    if (events) {
      this.chargedHits += events.chargedHits ?? 0
      this.sprintHits += events.sprintHits ?? 0
      this.damageTaken += events.damageTaken ?? 0
      this.blocksPlaced += events.blocksPlaced ?? 0
      this.knockSprint.push(...(events.knockSprint ?? []))
      this.knockWalk.push(...(events.knockWalk ?? []))
    }
  }

  get won () { return this.rounds.filter(r => r.outcome === 'won').length }
  get lost () { return this.rounds.filter(r => r.outcome === 'lost').length }
  get drawn () { return this.rounds.filter(r => r.outcome === 'drawn').length }

  // The decided rounds are the ones a win rate can be read from, which is not the same as every round.
  report () {
    const decided = this.won + this.lost
    const rate = decided ? (100 * this.won) / decided : 0
    // The 95 per cent interval of a proportion, so a small sample is not read as a result.
    const half = decided ? 196 * Math.sqrt((rate / 100) * (1 - rate / 100) / decided) / 2 : 0
    const mean = key => (this.rounds.length
      ? this.rounds.reduce((a, r) => a + r[key], 0) / this.rounds.length
      : 0)
    return {
      rounds: this.rounds.length,
      decided,
      won: this.won,
      lost: this.lost,
      drawn: this.drawn,
      winRate: Number(rate.toFixed(1)),
      winRateHalfWidth: Number(half.toFixed(1)),
      meanMyHealth: Number(mean('myHealth').toFixed(2)),
      meanTheirHealth: Number(mean('theirHealth').toFixed(2)),
      decisions: this.rounds.reduce((a, r) => a + r.decisions, 0),
      errors: this.errors,
      missing: [...this.missing],
      chargedHits: this.chargedHits,
      sprintHits: this.sprintHits,
      sprintShare: this.chargedHits
        ? Number(((100 * this.sprintHits) / this.chargedHits).toFixed(1))
        : 0,
      // How far the other body travelled in the 5 ticks after a landed hit. A sprint hit should throw
      // them appreciably further than a walking one. If these two are equal the bonus is not arriving.
      knockSprint: Number(average(this.knockSprint).toFixed(3)),
      knockWalk: Number(average(this.knockWalk).toFixed(3)),
      knockSamples: [this.knockSprint.length, this.knockWalk.length],
      damageTaken: Number(this.damageTaken.toFixed(1)),
      // Blocks are the fighter's one asymmetric advantage, so a run says plainly whether it used any.
      blocksPlaced: this.blocksPlaced,
      opponentDead: !!this.opponentDead,
      // Set from the arena, which is the only thing that can see the other client's health.
      // An opponent that never lands a hit is not an opponent, and a win rate taken against one is
      // worse than no number at all. It happened twice: 16 rounds against SynthSarcasm with its network
      // off, then 9 more with it on but never given a target. So the run says so itself now.
      opponentFought: this.damageTaken > 0,
      verdict: this.opponentDead
        ? 'VOID, the opponent was dead and could not be reset'
        : (this.damageTaken > 0 ? 'a real fight' : 'VOID, the opponent never landed a hit')
    }
  }
}

async function dryRun (opts) {
  const { stubBot } = require(path.join(__dirname, 'uhc_stub.js'))
  const brain = new Brain(opts)
  const hello = await brain.hello()
  console.log('policy %s, %d inputs, %d heads, scripts %s, experts %s',
    hello.name, hello.inputs, hello.heads.length, hello.scripts, (hello.experts ?? []).join(',') || 'none')

  const tally = new Tally()
  const rounds = Math.max(1, Math.min(opts.rounds, 4))
  const perRound = 80
  for (let round = 0; round < rounds; round++) {
    const bot = stubBot()
    const fighter = new UhcFighter(bot, 'rival', {})
    await brain.newRound()
    let decisions = 0
    for (let tick = 0; tick < perRound * DECISION_TICKS; tick++) {
      bot.emit('physicsTick')
      if (tick % DECISION_TICKS) continue
      const got = await brain.decide(fighter.report())
      if (got.error) { tally.errors++; console.log('decision failed:', got.error); break }
      for (const name of got.missing ?? []) tally.missing.add(name)
      if (got.action.length !== hello.heads.length) {
        throw new Error(`the policy returned ${got.action.length} heads, not ${hello.heads.length}`)
      }
      fighter.actUhc(got.action)
      decisions++
      if (got.ticks !== decisions) {
        throw new Error(`the bridge has seen ${got.ticks} decisions, not ${decisions}`)
      }
    }
    tally.note('drawn', bot.health, 20, decisions, fighter.events)
  }
  brain.stop()
  return tally
}

async function liveRun (opts) {
  const mineflayer = require('mineflayer')
  const brain = new Brain(opts)
  const hello = await brain.hello()
  console.log('policy %s, %d inputs, rate %d decisions a second', hello.name, hello.inputs, hello.rate)

  const bot = mineflayer.createBot({
    host: opts.host,
    port: Number(opts.port),
    username: opts.user ?? 'uhcfighter',
    auth: opts.auth ?? 'offline',
    version: opts.version
  })

  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('the bot did not spawn in a minute')), JOIN_TIMEOUT_MS)
    bot.once('spawn', () => { clearTimeout(timer); resolve() })
    bot.once('error', err => { clearTimeout(timer); reject(err) })
  })
  console.log('joined %s:%s as %s, fighting %s', opts.host, opts.port, bot.username, opts.opponent)

  const fighter = new UhcFighter(bot, opts.opponent, {})
  // --record DIR: every round recorded in 3D for a replay viewer. A recorder fault never stops a fight.
  let recorder = null
  if (opts.record) {
    try { recorder = new FightRecorder(bot, opts.record, { opponent: opts.opponent, model: opts.model }) } catch (err) {
      console.log('no 3D recording (%s)', err.message || String(err))
    }
  }
  const recordSafely = fn => { if (!recorder) return; try { fn(recorder) } catch (err) { console.log('3D recorder stopped (%s)', err.message || String(err)); recorder = null } }
  let placedBefore = 0
  let stopNow = false
  const arena = new Arena(opts)
  try {
    await arena.connect()
    console.log('arena control is up over rcon, both players will be kitted and healed each round')
  } catch (err) {
    console.log('no arena control (%s), so rounds will run on whatever the players already have',
      err.message || String(err))
  }
  const tally = new Tally()
  let decisions = 0
  let ticks = 0
  let startHealth = bot.health
  // --extra-time: heals make a fair fight run long, so every EXTRA_EVERY_HP of damage taken by either
  // side adds EXTRA_TICKS to the round, announced in chat, with the time left on the opponent's action bar every second
  const EXTRA_EVERY_HP = 8
  const EXTRA_TICKS = 600
  let roundLimit = ROUND_TIMEOUT_TICKS
  let damageBank = 0
  let lastMine = null
  let lastTheirs = null
  let roundOpen = false
  let deathsAtStart = null
  let deathCheck = false

  const openRound = async () => {
    roundOpen = false
    if (opts['wait-go']) {
      let told = false
      while (!(await arena.isOnline())) {
        if (!told) console.log('waiting for %s to join before setting the round up', opts.opponent)
        told = true
        await new Promise(r => setTimeout(r, 2000))
      }
      if (told) await new Promise(r => setTimeout(r, 2000))
    }
    await arena.resetRound()
    if (arena.opponentDead) {
      // Nothing after this is a measurement, and there is no way back: the opponent's client holds its
      // death screen, its build ignores the mod's respawn key, and this PaperMC build takes no gamerule from
      // RCON or the console, with `help gamerule` listing no arguments at all. So the run ends here and
      // the rounds it did get stay clean, rather than being buried under draws at full health.
      tally.opponentDead = true
      console.log('the opponent is dead and cannot be revived, so the run stops here with %d real rounds',
        tally.rounds.length)
      stopNow = true
      return
    }
    if (opts['wait-go']) {
      // --wait-go: a human opponent says go in chat, then a 3 second countdown on their screen
      const prepLine = 'tellraw ' + opts.opponent + ' "Prep inventory: arrange your kit now, it starts every round from this layout. Type go in chat when you are ready."'
      await arena.rcon.send(prepLine).catch(() => {})
      // once a round, since a 10 s repeat is annoying: the bench already waits for the opponent to be online
      await new Promise(resolve => {
        const onChat = (username, message) => {
          if (username === opts.opponent && /^\s*go\s*$/i.test(String(message))) {
            bot.removeListener('chat', onChat)
            resolve()
          }
        }
        bot.on('chat', onChat)
      })
      const saved = await arena.snapshot()
      console.log('prep layout saved, %d slots%s', saved ? saved.inventory.length : 0,
        saved && saved.offhand ? ', off hand ' + saved.offhand.id : '')
      await arena.place()
      for (const n of ['3', '2', '1', 'FIGHT']) {
        await arena.rcon.send('title ' + opts.opponent + ' title "' + n + '"').catch(() => {})
        await new Promise(r => setTimeout(r, n === 'FIGHT' ? 200 : 1000))
      }
    }
    await new Promise(r => setTimeout(r, 500))
    await brain.newRound()
    fighter.reset(true)
    decisions = 0
    ticks = 0
    startHealth = bot.health
    roundLimit = ROUND_TIMEOUT_TICKS
    damageBank = 0
    lastMine = null
    lastTheirs = null
    deathsAtStart = arena.rcon ? await arena.deaths().catch(() => null) : null
    recordSafely(r => r.startRound(tally.rounds.length + 1, fighter.enemy.entity()))
    roundOpen = true
  }

  const closeRound = outcome => {
    if (!roundOpen) return
    roundOpen = false
    const them = fighter.enemy.health() ?? 20
    // The fighter counts placements for its whole life, so the round's share is the difference. Passing
    // the running total would have counted round 1 twenty times over.
    const placedNow = fighter.blocksPlaced ?? 0
    tally.note(outcome, bot.health ?? 0, them, decisions,
      { ...fighter.events, blocksPlaced: placedNow - placedBefore })
    placedBefore = placedNow
    recordSafely(r => r.endRound(outcome, bot.health, them))
    console.log('round %d %s, %s health left, theirs %s, %d decisions',
      tally.rounds.length, outcome, (bot.health ?? 0).toFixed(1), them.toFixed(1), decisions)
    // the result in the opponent's chat after every round, told from their side
    const mineHp = (bot.health ?? 0).toFixed(1)
    const yours = outcome === 'won' ? 'lost' : outcome === 'lost' ? 'won' : 'drew'
    arena.rcon.send('tellraw ' + opts.opponent + ' {"text":"Round ' + tally.rounds.length + ': you ' + yours +
      ', your health ' + them.toFixed(1) + ', bot health ' + mineHp + '","color":"aqua"}').catch(() => {})
  }

  // A round that ends without a death has to be reopened, or the bench waits for a respawn that never
  // comes. That is why the stand still run only ever recorded 2 rounds.
  const bestOf = Number(opts['best-of'] ?? 0)
  const score = () => {
    const won = tally.rounds.filter(r => r.outcome === 'won').length
    const lost = tally.rounds.filter(r => r.outcome === 'lost').length
    return { won, lost }
  }
  const matchOver = () => {
    if (!bestOf) return false
    const { won, lost } = score()
    return Math.max(won, lost) >= Math.ceil(bestOf / 2)
  }
  const reopenSoon = () => {
    if (bestOf) {
      // --best-of N: the score to the human after every round, and the match ends at a majority
      const { won, lost } = score()
      const over = matchOver()
      const line = over ? (lost > won ? 'You win the match ' : 'The bot wins the match ') + lost + ' to ' + won
        : 'Round ' + tally.rounds.length + ': you ' + lost + ', bot ' + won
      arena.rcon.send('tellraw ' + opts.opponent + ' "' + line + '"').catch(() => {})
      arena.rcon.send('title ' + opts.opponent + ' title "' + lost + ' - ' + won + '"').catch(() => {})
      console.log(line)
      if (over) { stopNow = true; return }
    }
    if (tally.rounds.length >= opts.rounds) return
    setTimeout(() => { if (!roundOpen) openRound() }, 1500)
  }

  // Stop the round before anybody actually dies, when asked to. SynthSarcasm's client keeps the death
  // screen up until something respawns it, that build does not answer the mod's respawn key, and this
  // PaperMC build rejects every `gamerule` from RCON and the console alike, so a dead opponent stays dead and
  // every round after it reads as a draw at full health on both sides. Their own notes name the way out,
  // "have your harness teleport and heal instead of killing". So below the floor the round is called
  // and both are healed and moved, and nobody dies. The floor is a setting, and at 0 this is off and the
  // bench behaves as it always has.
  const floor = Number(opts.healthFloor ?? 0)
  const nearlyOut = () => {
    if (!roundOpen || floor <= 0) return
    const mine = bot.health ?? 20
    const theirs = fighter.enemy.health() ?? 20
    if (theirs <= floor && mine > floor) { closeRound('won'); reopenSoon() }
    else if (mine <= floor && theirs > floor) { closeRound('lost'); reopenSoon() }
    else if (mine <= floor && theirs <= floor) { closeRound('drawn'); reopenSoon() }
  }

  bot.on('death', () => { closeRound('lost'); reopenSoon() })
  bot.on('entityGone', e => {
    if (roundOpen && e && e === fighter.enemy.entity() && (fighter.enemy.health() ?? 20) <= 0) {
      closeRound('won')
      reopenSoon()
    }
  })
  bot.on('respawn', () => reopenSoon())

  await openRound()

  await new Promise(resolve => {
    const onTick = async () => {
      if (stopNow || tally.rounds.length >= opts.rounds) {
        bot.removeListener('physicsTick', onTick); resolve(); return
      }
      if (!roundOpen) return
      recordSafely(r => r.tick(fighter.enemy.entity(), fighter.enemy.health()))
      if (++ticks % DECISION_TICKS) return
      if (ticks % 20 === 0 && deathsAtStart !== null && !deathCheck) {
        deathCheck = true
        arena.deaths().then(n => {
          deathCheck = false
          if (roundOpen && n > deathsAtStart) { closeRound('won'); reopenSoon() }
        }).catch(() => { deathCheck = false })
      }
      if (opts['extra-time']) {
        const mine = bot.health ?? 20
        const theirs = fighter.enemy.health() ?? 20
        if (lastMine !== null) damageBank += Math.max(0, lastMine - mine) + Math.max(0, lastTheirs - theirs)
        lastMine = mine
        lastTheirs = theirs
        while (damageBank >= EXTRA_EVERY_HP) {
          damageBank -= EXTRA_EVERY_HP
          roundLimit += EXTRA_TICKS
          arena.rcon.send('tellraw ' + opts.opponent + ' {"text":"+' + EXTRA_TICKS / 20 + ' s extra time (' + EXTRA_EVERY_HP +
            ' damage dealt), ' + Math.round((roundLimit - ticks) / 20) + ' s left","color":"yellow"}').catch(() => {})
        }
        if (ticks % 20 === 0) {
          arena.rcon.send('title ' + opts.opponent + ' actionbar {"text":"Time left: ' + Math.max(0, Math.round((roundLimit - ticks) / 20)) +
            ' s","color":"white"}').catch(() => {})
        }
      }
      if (ticks > roundLimit) { closeRound('drawn'); reopenSoon(); return }
      // Checked before the decision, so the last swing of a round is never thrown at somebody the
      // bench has already decided is out.
      nearlyOut()
      if (!roundOpen) return
      let got
      try {
        got = await brain.decide(fighter.report())
      } catch (err) {
        tally.errors++
        console.log('the policy process stopped answering:', err.message)
        bot.removeListener('physicsTick', onTick)
        resolve()
        return
      }
      if (got.error) { tally.errors++; return }
      for (const name of got.missing ?? []) tally.missing.add(name)
      fighter.actUhc(got.action)
      recordSafely(r => r.act(got.action))
      decisions++
    }
    bot.on('physicsTick', onTick)
  })

  fighter.stopEverything()
  arena.close()
  brain.stop()
  recordSafely(r => r.close())
  // Block and web placement presses, so a fight where the bot never places anything says why.
  console.log('placement presses %s', JSON.stringify(fighter.placeTally ?? { presses: 0 }))
  try { bot.quit() } catch {}
  await auditRecording(recorder, opts)
  void startHealth
  return tally
}

// After a recorded run: fight_audit.py on the recording, its 5 worst findings printed and the gaps ledger next to
// it updated. It runs once the fights are over, is stopped after AUDIT_TIMEOUT_MS, and a failure is only printed.
// --audit <path to fight_audit.py> or FIGHT_AUDIT picks the script, tools/replays/fight_audit.py is the default,
// and --audit off skips it.
const AUDIT_TIMEOUT_MS = 45000
function auditRecording (recorder, opts) {
  return new Promise(resolve => {
    try {
      if (!recorder || !recorder.file || opts.audit === 'off') { resolve(); return }
      const fs = require('fs')
      const here = path.dirname(path.resolve(recorder.file))
      const script = [opts.audit, process.env.FIGHT_AUDIT, path.join(here, 'fight_audit.py'), path.join(here, '..', 'fight_audit.py'),
        path.join(ROOT, 'tools', 'replays', 'fight_audit.py')].find(p => p && fs.existsSync(p))
      if (!script) { console.log('no fight_audit.py found, the recording was not audited'); resolve(); return }
      const flushed = recorder.closed || Promise.resolve()
      Promise.race([flushed, new Promise(r => setTimeout(r, 5000))]).then(() => {
        const child = spawn(process.env.PYTHON3 || 'python3', [script, recorder.file, '--top', '5'], { stdio: ['ignore', 'pipe', 'pipe'] })
        let out = ''
        let err = ''
        child.stdout.on('data', d => { out += d })
        child.stderr.on('data', d => { err += d })
        const timer = setTimeout(() => {
          try { child.kill('SIGKILL') } catch {}
          console.log('fight audit stopped after %d s', AUDIT_TIMEOUT_MS / 1000)
          resolve()
        }, AUDIT_TIMEOUT_MS)
        child.on('error', e => { clearTimeout(timer); console.log('fight audit did not run (%s)', e.message); resolve() })
        child.on('close', code => {
          clearTimeout(timer)
          if (out.trim()) console.log('\nfight audit, the 5 worst findings:\n' + out.trim())
          if (code !== 0) console.log('fight audit exited %s %s', code, err.trim().split('\n').slice(-2).join(' '))
          resolve()
        })
      }).catch(() => resolve())
    } catch (e) {
      console.log('fight audit skipped (%s)', e.message || String(e))
      resolve()
    }
  })
}

async function main () {
  const opts = parseArgs(process.argv)
  const tally = opts.dry ? await dryRun(opts) : await liveRun(opts)
  const out = tally.report()
  console.log()
  console.log(JSON.stringify(out, null, 2))
  const trouble = out.errors > 0 || out.missing.length > 0
  console.log(trouble
    ? 'NOT A CLEAN BENCH: ' + (out.errors ? out.errors + ' failed decisions. ' : '') +
      (out.missing.length ? 'the client did not report ' + out.missing.join(', ') : '')
    : 'clean bench, every decision answered and every field reported')
  process.exit(trouble ? 1 : 0)
}

if (require.main === module) {
  main().catch(err => { console.error(err.stack ?? String(err)); process.exit(2) })
}
module.exports = { Brain, Tally, parseArgs }
