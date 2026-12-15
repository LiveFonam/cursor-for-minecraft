// The best aggressive fighter in its own process, with the same contract as demo/duel.js.

const path = require('path')
const readline = require('readline')
const { spawn } = require('child_process')
const { EventEmitter } = require('events')

const TICKS_PER_STEP = 2
const CLOCK_STEPS = 600
const STILL_TICKS = 200
const STILL_SPEED = 0.02
const STILL_SWING_TICKS = 20
const FINISHER_LEVEL = 3
const WEIGHTS = path.join('weights', 'best_aggressive_1v1_demo', 'policy.npz')
const STATS_WAIT_MS = 400
const THINK_TIMEOUT_MS = 3500   // a decision that does not come back in this long ends the fight, so a stalled brain cannot win on the clock
const FEET_EPS = 0.01
const SAFE_FLOOR_DEPTH = 4     // the floor up to 3 blocks down, a drop that does no damage
const OFFHAND_SLOT = 45
const USE_ACTION = 7
const HOTBAR_WEAPONS = [/_axe$/, /_sword$/, /^crossbow$/, /^bow$/]   // the slots the network's weapon keys switch to
const WORLD_HAZARDS = new Set(['lava', 'fire', 'soul_fire', 'water', 'magma_block', 'cactus', 'sweet_berry_bush', 'powder_snow', 'campfire', 'soul_campfire'])

// The client and brain read their switches from DEMO_ names, so nothing from the demo's own settings may reach them
function fightEnv (env = process.env) {
  const out = {}
  for (const [key, value] of Object.entries(env)) if (!key.startsWith('DEMO_')) out[key] = value
  out.DEMO_SHOWMATCH = '1'
  out.DEMO_CHASE = env.DEMO_CHASE === '1' ? '1' : '0'
  return out
}

function brainCommand (cfg, env = process.env) {
  const args = [path.join(__dirname, 'serve_brain.py'), '--weights', path.resolve(cfg.sourceRoot, cfg.weights || env.FIGHTER_WEIGHTS || WEIGHTS)]
  if (cfg.neuronsPort) args.push('--port', String(cfg.neuronsPort))
  return { file: cfg.python, args, env, cwd: cfg.sourceRoot }
}

class DelayQueue {
  constructor (delay, idle) {
    this.delay = delay
    this.idle = idle
    this.held = []
  }

  push (action) {
    this.held.push(action)
    return this.held.length > this.delay ? this.held.shift() : this.idle
  }
}

class BrainClient {
  constructor (command, log = () => {}, spawnProcess = spawn) {
    this.command = command
    this.log = log
    this.spawnProcess = spawnProcess
    this.nextId = 1
    this.waiting = new Map()
    this.proc = null
    this.failure = null
  }

  start () {
    const { file, args, env, cwd } = this.command
    return new Promise((resolve, reject) => {
      const proc = this.spawnProcess(file, args, { env, cwd, stdio: ['pipe', 'pipe', 'pipe'] })
      this.proc = proc
      const stopped = why => {
        this.failure = this.failure || new Error(why)
        for (const w of this.waiting.values()) w.reject(this.failure)
        this.waiting.clear()
        reject(this.failure)
      }
      proc.stdin.on('error', () => {})
      proc.on('error', err => stopped(`the brain could not start: ${err.message}`))
      proc.on('exit', code => stopped(`the brain stopped (exit ${code})`))
      proc.stderr.on('data', d => {
        const text = String(d).trim()
        if (text) this.log(text.split('\n').slice(-3).join(' | '))
      })
      readline.createInterface({ input: proc.stdout }).on('line', line => {
        let msg
        try { msg = JSON.parse(line) } catch { return }
        if (msg.hello) return resolve(msg.hello)
        if (msg.id == null) {
          if (msg.error) stopped(msg.error)
          return
        }
        const w = this.waiting.get(msg.id)
        if (!w) return
        this.waiting.delete(msg.id)
        if (msg.error) w.reject(new Error(msg.error))
        else w.resolve(msg.action)
      })
    })
  }

  think (obs) {
    if (this.failure) return Promise.reject(this.failure)
    const id = this.nextId++
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (!this.waiting.delete(id)) return
        reject(new Error(`the brain did not answer in ${THINK_TIMEOUT_MS} ms`))
      }, THINK_TIMEOUT_MS)
      const done = f => value => {
        clearTimeout(timer)
        f(value)
      }
      this.waiting.set(id, { resolve: done(resolve), reject: done(reject) })
      this.proc.stdin.write(JSON.stringify({ id, obs }) + '\n')
    })
  }

  newRound () {
    this.proc.stdin.write('{"new_round":true}\n')
  }

  close () {
    this.failure = this.failure || new Error('closed')
    try { this.proc?.stdin.end() } catch {}
    try { this.proc?.kill('SIGTERM') } catch {}
  }
}

class FightLoop {
  constructor ({ bot, fighter, brain, center, finisher, idle, axeSlot, random = Math.random }) {
    Object.assign(this, { bot, fighter, brain, center, finisher, idle, axeSlot, random })
    this.fighting = false
    this.steps = 0
    this.enemyStill = 0
  }

  trackStillness () {
    const enemy = this.fighter.enemy
    const still = enemy.entity() && Math.hypot(enemy.vel.x, enemy.vel.z) < STILL_SPEED && enemy.ticksSinceSwing > STILL_SWING_TICKS
    this.enemyStill = still ? this.enemyStill + TICKS_PER_STEP : 0
  }

  clock () {
    return Math.min(1, this.steps / CLOCK_STEPS)
  }

  async run () {
    if (this.fighting) return
    const { bot, fighter, brain, center } = this
    fighter.selectSlot(this.axeSlot)
    fighter.reset()
    brain.newRound()
    this.finisher.reset()
    this.steps = 0
    this.enemyStill = 0
    const queue = new DelayQueue(this.random() < 0.5 ? 0 : 1, this.idle)
    this.fighting = true
    let obs = fighter.observe(center, this.clock())
    while (this.fighting) {
      const action = await brain.think(obs)
      if (!this.fighting) break
      if (bot.health <= 0) {
        this.stop()
        break
      }
      const chosen = this.enemyStill >= STILL_TICKS ? this.finisher.act(fighter.view(center)) : action
      fighter.act(queue.push(chosen))
      await bot.waitForTicks(TICKS_PER_STEP)
      if (!this.fighting) break
      if (bot.health <= 0) {
        this.stop()
        break
      }
      this.steps++
      this.trackStillness()
      fighter.takeEvents()
      obs = fighter.observe(center, this.clock())
    }
  }

  stop () {
    if (!this.fighting) return
    this.fighting = false
    this.fighter.stopEverything()
  }
}

// The middle of the two starting spots stands in for the arena's centre
function worldCenter (me, enemy) {
  const other = enemy || me
  return { x: (me.x + other.x) / 2, y: (me.y + other.y) / 2, z: (me.z + other.z) / 2 }
}

// The block level of the feet. Standing on a slab counts as the level above it
const feetLevel = y => Math.ceil(y - FEET_EPS)

// The network's terrain cell at the fighter's own height: 0 to walk on, 1 for a wall, -1 for somewhere to keep out of
function worldCell (blockAt, x, z, ground) {
  const [bx, bz] = [Math.floor(x), Math.floor(z)]
  const feet = blockAt(bx, ground, bz)
  if (!feet || WORLD_HAZARDS.has(feet.name)) return -1
  if (feet.boundingBox === 'block') return 1
  for (let down = 1; down <= SAFE_FLOOR_DEPTH; down++) {
    const b = blockAt(bx, ground - down, bz)
    if (!b || WORLD_HAZARDS.has(b.name)) return -1
    if (b.boundingBox === 'block') return 0
  }
  return -1
}

// The hotbar slot to start on: the first axe, then the first sword, or -1
function firstWeaponSlot (items) {
  for (const weapon of HOTBAR_WEAPONS.slice(0, 2)) {
    const slot = items.findIndex(item => item && weapon.test(item.name))
    if (slot >= 0) return slot
  }
  return -1
}

// The open world has no fixed floor height or kit. Only runs with world on, so the arena fight never reaches this
function fitWorld (bot, fighter, Vec3) {
  let ground = fighter.floorY = feetLevel(bot.entity.position.y)
  const blockAt = (x, y, z) => bot.blockAt(new Vec3(x, y, z))
  fighter.cell = (x, z) => {
    if (bot.entity.onGround) ground = fighter.floorY = feetLevel(bot.entity.position.y)
    return worldCell(blockAt, x, z, ground)
  }
  const hotbar = slot => bot.inventory.slots[bot.inventory.hotbarStart + slot]
  const select = fighter.selectSlot.bind(fighter)
  fighter.selectSlot = slot => {
    const item = hotbar(slot)
    if (item && HOTBAR_WEAPONS[slot]?.test(item.name)) select(slot)
  }
  // without a shield the use key would eat or use whatever is in the off hand
  const act = fighter.act.bind(fighter)
  fighter.act = action => {
    const weapon = fighter.weapon()
    if (action[USE_ACTION] !== 1 || weapon === 'crossbow' || weapon === 'bow' || bot.inventory.slots[OFFHAND_SLOT]?.name === 'shield') return act(action)
    const out = Array.from(action)
    out[USE_ACTION] = 0
    return act(out)
  }
  const reset = fighter.reset.bind(fighter)
  fighter.reset = stop => {
    reset(stop)
    const { arrows, loaded } = fighter.serverRanged()
    fighter.arrows = arrows
    fighter.loaded = loaded
  }
}

function spawnDuel (cfg, { spawnProcess = spawn, env = process.env } = {}) {
  const child = spawnProcess(process.execPath, [__filename, JSON.stringify(cfg)], { stdio: ['pipe', 'pipe', 'inherit'], env: fightEnv(env) })
  const handle = new EventEmitter()
  let statsReply = null
  readline.createInterface({ input: child.stdout }).on('line', line => {
    try {
      const msg = JSON.parse(line)
      if (msg.event === 'ready') handle.emit('ready')
      if (msg.event === 'stats') statsReply?.(msg.stats)
    } catch {}
  })
  child.on('exit', code => handle.emit('exit', code))
  child.on('error', () => handle.emit('exit', 1))
  child.stdin.on('error', () => {})
  handle.go = () => { try { child.stdin.write('go\n') } catch {} }
  handle.hp = value => { try { child.stdin.write(`hp ${Number(value)}\n`) } catch {} }
  handle.stop = () => { if (child.exitCode === null) child.kill('SIGTERM') }
  // What the client counted of the player so far, or null if it does not answer in time
  handle.stats = (waitMs = STATS_WAIT_MS) => new Promise(resolve => {
    const done = value => {
      clearTimeout(timer)
      statsReply = null
      resolve(value)
    }
    const timer = setTimeout(() => done(null), waitMs)
    statsReply = done
    try { child.stdin.write('stats\n') } catch { done(null) }
  })
  return handle
}

async function main (cfg) {
  const emit = event => process.stdout.write(JSON.stringify({ event }) + '\n')
  const log = (...a) => console.error('[duel]', ...a)
  console.log = log
  if (cfg.world && !cfg.enemy) throw new Error('a fight in the open world needs an enemy')

  require('../../../patch-physics')
  const mineflayer = require('mineflayer')
  const { Fighter, IDLE_ACTION, SLOT_AXE } = require('./client/fighter')
  const { ScriptedOpponent } = require('./client/opponent')
  const { fixSprintPackets } = require('./client/sprint_fix')
  const { watchFight } = require('../match_commands')

  const brain = new BrainClient(brainCommand(cfg), log)
  await brain.start()

  const bot = mineflayer.createBot({
    host: cfg.host,
    port: cfg.port,
    username: cfg.name,
    version: cfg.version,
    auth: 'offline',
    viewDistance: 'tiny',
    checkTimeoutInterval: 60000
  })
  bot.setMaxListeners(60)
  let loop = null
  let quitting = false
  const quit = code => {
    if (quitting) return
    quitting = true
    try { loop?.stop() } catch {}
    try { brain.close() } catch {}
    try { bot.quit('closing') } catch {}
    setTimeout(() => process.exit(code), 500)
  }
  process.on('SIGTERM', () => quit(0))
  process.on('SIGINT', () => quit(0))
  bot.on('kicked', r => { log('kicked', JSON.stringify(r).slice(0, 200)); process.exit(3) })
  bot.on('error', e => log(e.message))
  bot.on('end', () => { if (!quitting) process.exit(3) })
  await new Promise(resolve => bot.once('spawn', resolve))
  bot._client.on('entity_velocity', p => {
    const e = bot.entities[p.entityId]
    if (e) e.velocity.set(p.velocity.x, p.velocity.y, p.velocity.z)
  })
  fixSprintPackets(bot)

  const fighter = new Fighter(bot, cfg.enemy)
  fighter.setFairHealth(true, 'player', !!cfg.world)
  fighter.kindInput = true
  if (cfg.world) fitWorld(bot, fighter, require('vec3').Vec3)
  loop = new FightLoop({
    bot,
    fighter,
    brain,
    center: cfg.world ? worldCenter(bot.entity.position) : { x: cfg.arena.x, y: cfg.arena.y, z: cfg.arena.z },
    finisher: new ScriptedOpponent(FINISHER_LEVEL),
    idle: IDLE_ACTION,
    axeSlot: SLOT_AXE
  })
  bot.on('death', () => loop.stop())
  let started = false
  let tap = null
  readline.createInterface({ input: process.stdin }).on('line', line => {
    if (line.trim() === 'stats') {
      process.stdout.write(JSON.stringify({ event: 'stats', stats: tap ? tap.report() : null }) + '\n')
      return
    }
    if (line.trim() !== 'go' || started) return
    started = true
    if (cfg.world) {
      loop.center = worldCenter(bot.entity.position, fighter.enemy.entity()?.position)
      const slot = firstWeaponSlot(bot.inventory.slots.slice(bot.inventory.hotbarStart, bot.inventory.hotbarStart + 9))
      if (slot >= 0 && slot !== bot.quickBarSlot) bot.setQuickBarSlot(slot)
    } else tap = watchFight(bot, cfg.enemy)
    loop.run().catch(err => {
      log(err.stack || err.message)
      quit(1)
    })
  }).on('close', () => quit(0))
  emit('ready')
}

if (require.main === module) {
  main(JSON.parse(process.argv[2])).catch(err => {
    console.error('[duel]', err.stack || err.message)
    process.exit(1)
  })
}

module.exports = {
  spawnDuel, fightEnv, brainCommand, DelayQueue, BrainClient, FightLoop, TICKS_PER_STEP, CLOCK_STEPS, STILL_TICKS,
  worldCenter, worldCell, feetLevel, firstWeaponSlot, fitWorld
}
