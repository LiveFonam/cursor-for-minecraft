// The best aggressive fighter's duel, with fakes for the game and the network.

const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('fs')
const path = require('path')
const { EventEmitter } = require('events')
const { PassThrough } = require('stream')
const { spawnSync } = require('child_process')
const {
  spawnDuel, fightEnv, brainCommand, DelayQueue, BrainClient, FightLoop, TICKS_PER_STEP, CLOCK_STEPS, STILL_TICKS,
  worldCenter, worldCell, feetLevel, firstWeaponSlot, fitWorld
} = require('../aggressive_fighter/duel')

const ROOT = path.resolve(__dirname, '..', '..', '..', '..')
const FAKE_FIGHT = path.join(__dirname, 'aggressive_fake_fight.js')
const CHECK = path.join(__dirname, 'aggressive_brain_check.py')
const IDLE = [0, 0, 0, 0, 6, 5, 0, 0, 0, 0, 0]
const tick = () => new Promise(resolve => setImmediate(resolve))

function fakeChild () {
  const child = new EventEmitter()
  child.stdout = new PassThrough()
  child.stderr = new PassThrough()
  child.written = []
  child.stdin = new EventEmitter()
  child.stdin.write = text => { child.written.push(text); return true }
  child.stdin.end = () => {}
  child.exitCode = null
  child.killed = []
  child.kill = signal => { child.killed.push(signal) }
  return child
}

function fightRig ({ actions = () => IDLE, random = () => 0, stopAfter = 5, still = false, finisherAction = [1, 0, 1, 0, 6, 5, 1, 0, 1, 0, 0] } = {}) {
  const log = { acted: [], observed: [], waits: [], taken: 0, stops: 0, resets: 0, slots: [], rounds: 0 }
  const bot = { health: 20, waitForTicks: async n => { log.waits.push(n) } }
  const fighter = {
    enemy: { entity: () => ({}), vel: { x: still ? 0 : 1, z: 0 }, ticksSinceSwing: still ? 100 : 0 },
    selectSlot: s => log.slots.push(s),
    reset: () => { log.resets++ },
    observe: (center, clock) => { log.observed.push({ center, clock }); return [log.observed.length] },
    view: center => ({ center }),
    act: a => log.acted.push(a),
    takeEvents: () => { log.taken++ },
    stopEverything: () => { log.stops++ }
  }
  let thinks = 0
  const brain = {
    newRound: () => { log.rounds++ },
    think: async () => {
      thinks++
      const action = actions(thinks)
      if (thinks >= stopAfter) loop.stop()
      return action
    }
  }
  const finisher = { reset: () => {}, act: () => finisherAction }
  const loop = new FightLoop({ bot, fighter, brain, center: { x: 4, y: 100, z: 9 }, finisher, idle: IDLE, axeSlot: 0, random })
  return { loop, log, bot, fighter }
}

test('spawnDuel keeps the demo duel contract', async () => {
  const child = fakeChild()
  let call = null
  const handle = spawnDuel({ name: 'F' }, { spawnProcess: (file, args, options) => { call = { file, args, options }; return child }, env: { PATH: 'x' } })
  assert.equal(call.file, process.execPath)
  assert.equal(call.args[0], path.join(__dirname, '..', 'aggressive_fighter', 'duel.js'))
  assert.deepEqual(JSON.parse(call.args[1]), { name: 'F' })
  let ready = 0
  let exit = null
  handle.on('ready', () => ready++)
  handle.on('exit', code => { exit = code })
  child.stdout.write('not json\n{"event":"other"}\n{"event":"ready"}\n')
  await tick()
  await tick()
  assert.equal(ready, 1)
  handle.go()
  handle.hp(12.5)
  assert.deepEqual(child.written, ['go\n', 'hp 12.5\n'])
  handle.stop()
  assert.deepEqual(child.killed, ['SIGTERM'])
  child.exitCode = 0
  handle.stop()
  assert.equal(child.killed.length, 1)
  child.emit('exit', 3)
  assert.equal(exit, 3)
})

test('a child that cannot start counts as an exit', () => {
  const child = fakeChild()
  const handle = spawnDuel({}, { spawnProcess: () => child, env: {} })
  let exit = null
  handle.on('exit', code => { exit = code })
  child.emit('error', new Error('nope'))
  assert.equal(exit, 1)
})

test('the fight sees only its own switches', () => {
  const env = fightEnv({ PATH: 'p', DEMO_PLAYER: 'A', DEMO_LEAD: '1', DEMO_SHIELD_HOLD: '1', DEMO_NEURONS_PORT: '9', DEMO_SHOWMATCH: '0' })
  assert.deepEqual(env, { PATH: 'p', DEMO_SHOWMATCH: '1', DEMO_CHASE: '0' })
  assert.equal(fightEnv({ DEMO_CHASE: '0' }).DEMO_CHASE, '0')
  assert.equal(fightEnv({ DEMO_CHASE: '1' }).DEMO_CHASE, '1')
  assert.equal(fightEnv({ DEMO_CHASE: 'yes' }).DEMO_CHASE, '0')
})

test('the brain command names the weights and the display port', () => {
  const cfg = { python: 'py', sourceRoot: ROOT, neuronsPort: 8770 }
  const on = brainCommand(cfg, { A: '1' })
  assert.equal(on.file, 'py')
  assert.equal(on.cwd, ROOT)
  assert.equal(on.args[0], path.join(__dirname, '..', 'aggressive_fighter', 'serve_brain.py'))
  assert.equal(on.args[2], path.join(ROOT, 'weights', 'best_aggressive_1v1_demo', 'policy.npz'))
  assert.ok(fs.existsSync(on.args[0]))
  assert.ok(fs.existsSync(on.args[2]))
  assert.deepEqual(on.args.slice(3), ['--port', '8770'])
  assert.ok(!brainCommand({ ...cfg, neuronsPort: 0 }, {}).args.includes('--port'))
})

test('the weights in the fight config win over the environment, which wins over the default', () => {
  const cfg = { python: 'py', sourceRoot: ROOT }
  const early = path.join('weights', 'training_stages', 'early', 'policy.npz')
  const late = path.join('weights', 'training_stages', 'late', 'policy.npz')
  assert.equal(brainCommand({ ...cfg, weights: early }, { FIGHTER_WEIGHTS: late }).args[2], path.join(ROOT, early))
  assert.equal(brainCommand(cfg, { FIGHTER_WEIGHTS: late }).args[2], path.join(ROOT, late))
})

test('the stats request gets the client numbers, and null when it does not answer', async () => {
  const child = fakeChild()
  const handle = spawnDuel({ name: 'F' }, { spawnProcess: () => child, env: {} })
  const asked = handle.stats(1000)
  assert.deepEqual(child.written, ['stats\n'])
  child.stdout.write('{"event":"stats","stats":{"hits":3}}\n')
  assert.deepEqual(await asked, { hits: 3 })
  assert.equal(await handle.stats(5), null)
})

test('the delay queue plays a choice the set number of decisions later', () => {
  const now = new DelayQueue(0, 'idle')
  assert.deepEqual(['a', 'b'].map(x => now.push(x)), ['a', 'b'])
  const late = new DelayQueue(1, 'idle')
  assert.deepEqual(['a', 'b', 'c'].map(x => late.push(x)), ['idle', 'a', 'b'])
})

test('the brain client pairs replies by id and waits for a slow network', async () => {
  const child = fakeChild()
  const client = new BrainClient({ file: 'py', args: [], env: {}, cwd: '/' }, () => {}, () => child)
  const started = client.start()
  child.stdout.write('{"hello":{"inputs":126,"mask":57}}\n')
  assert.deepEqual(await started, { inputs: 126, mask: 57 })
  const first = client.think([1])
  const second = client.think([2])
  assert.deepEqual(child.written.map(l => JSON.parse(l)), [{ id: 1, obs: [1] }, { id: 2, obs: [2] }])
  await new Promise(resolve => setTimeout(resolve, 130))
  child.stdout.write('{"id":2,"action":[2]}\n{"id":1,"action":[1]}\n')
  assert.deepEqual(await Promise.all([first, second]), [[1], [2]])
  client.newRound()
  assert.equal(child.written.at(-1), '{"new_round":true}\n')
})

test('a decision that never comes back fails on the deadline, so a stalled brain cannot win on the clock', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const child = fakeChild()
  const client = new BrainClient({ file: 'py', args: [], env: {}, cwd: '/' }, () => {}, () => child)
  const started = client.start()
  child.stdout.write('{"hello":{}}\n')
  await started
  const open = client.think([1])
  t.mock.timers.tick(3500)
  await assert.rejects(open, /did not answer in 3500 ms/)
})

test('the brain client fails open decisions when the network stops', async () => {
  const child = fakeChild()
  const client = new BrainClient({ file: 'py', args: [], env: {}, cwd: '/' }, () => {}, () => child)
  const started = client.start()
  child.stdout.write('{"hello":{}}\n')
  await started
  const open = client.think([1])
  child.emit('exit', 9)
  await assert.rejects(open, /exit 9/)
  await assert.rejects(client.think([2]), /exit 9/)
})

test('the brain client reports weights that do not load', async () => {
  const child = fakeChild()
  const client = new BrainClient({ file: 'py', args: [], env: {}, cwd: '/' }, () => {}, () => child)
  const started = client.start()
  child.stdout.write('{"error":"could not load the weights: bad"}\n')
  await assert.rejects(started, /could not load/)
})

test('a fight starts clean, then observes, thinks, acts and waits two ticks', async () => {
  const { loop, log } = fightRig({ actions: n => [n] })
  await loop.run()
  assert.deepEqual(log.slots, [0])
  assert.equal(log.resets, 1)
  assert.equal(log.rounds, 1)
  assert.deepEqual(log.acted, [[1], [2], [3], [4]])
  assert.ok(log.waits.every(n => n === TICKS_PER_STEP))
  assert.equal(log.taken, 4)
  assert.deepEqual(log.observed.map(o => o.center), Array(5).fill({ x: 4, y: 100, z: 9 }))
  assert.deepEqual(log.observed.map(o => o.clock), [0, 1, 2, 3, 4].map(n => n / CLOCK_STEPS))
  assert.equal(log.stops, 1)
})

test('the round clock input stops at 1', () => {
  const { loop } = fightRig()
  loop.steps = CLOCK_STEPS * 2
  assert.equal(loop.clock(), 1)
})

test('with one decision of ping the first action is idle', async () => {
  const { loop, log } = fightRig({ actions: n => [n], random: () => 0.9, stopAfter: 4 })
  await loop.run()
  assert.deepEqual(log.acted, [IDLE, [1], [2]])
})

test('nothing is played after the fight stops during a decision', async () => {
  const { loop, log } = fightRig({ stopAfter: 1 })
  await loop.run()
  assert.equal(log.acted.length, 0)
})

test('a dead fighter stops acting', async () => {
  const { loop, log, bot } = fightRig({ stopAfter: 99, actions: n => { if (n === 3) bot.health = 0; return [n] } })
  await loop.run()
  assert.equal(log.acted.length, 2)
  assert.equal(log.stops, 1)
  assert.equal(loop.fighting, false)
})

test('a failed decision ends the fight loop with the error', async () => {
  const { loop } = fightRig()
  loop.brain.think = async () => { throw new Error('gone') }
  await assert.rejects(loop.run(), /gone/)
})

test('the finisher takes over only after the enemy stands still long enough', async () => {
  const steps = STILL_TICKS / TICKS_PER_STEP
  const finisherAction = ['finish']
  const { loop, log } = fightRig({ still: true, stopAfter: steps + 3, finisherAction, actions: () => ['net'] })
  await loop.run()
  assert.deepEqual(log.acted.slice(0, steps), Array(steps).fill(['net']))
  assert.deepEqual(log.acted[steps], finisherAction)
})

test('a moving enemy never triggers the finisher', async () => {
  const steps = STILL_TICKS / TICKS_PER_STEP
  const { loop, log } = fightRig({ still: false, stopAfter: steps + 3, actions: () => ['net'] })
  await loop.run()
  assert.ok(log.acted.every(a => a[0] === 'net'))
})

test('the real client runs in the show match profile with the chase when it is asked for', () => {
  const run = spawnSync(process.execPath, [FAKE_FIGHT], { env: fightEnv({ PATH: process.env.PATH, DEMO_CHASE: '1' }), encoding: 'utf8', timeout: 30000 })
  assert.equal(run.status, 0, run.stderr)
  const out = JSON.parse(run.stdout)
  assert.equal(out.showmatch, true)
  assert.equal(out.chase, true)
  assert.equal(out.arenaHalf, 10)
  assert.deepEqual(out.inputs, [126])
  assert.equal(out.decisions, 40)
  assert.equal(out.forwardFar, true, 'far away the chase runs at the enemy')
  assert.notEqual(out.slot, out.swordSlot, 'up close the axe overrules the network')
})

test('the real client plays without the chase by default', () => {
  const run = spawnSync(process.execPath, [FAKE_FIGHT], { env: fightEnv({ PATH: process.env.PATH }), encoding: 'utf8', timeout: 30000 })
  assert.equal(run.status, 0, run.stderr)
  const out = JSON.parse(run.stdout)
  assert.equal(out.showmatch, true)
  assert.equal(out.chase, false)
  assert.equal(out.forwardFar, false)
  assert.notEqual(out.slot, out.swordSlot, 'the axe rule stays on without the chase')
})

// One decision that picks the crossbow and presses use, 8 blocks from the enemy, on the real client
const CROSSBOW_CHECK = `
const { EventEmitter } = require('events')
const { Vec3 } = require('vec3')
const { Fighter, IDLE_ACTION } = require(${JSON.stringify(path.join(__dirname, '..', 'aggressive_fighter', 'client', 'fighter'))})
const items = [{ name: 'diamond_axe' }, { name: 'diamond_sword' }, { name: 'crossbow' }, { name: 'bow' }]
const controls = {}
let used = 0
const bot = Object.assign(new EventEmitter(), {
  username: 'Fighter', health: 20, quickBarSlot: 0, heldItem: items[0],
  entity: { id: 1, position: new Vec3(0, 100, 0), velocity: new Vec3(0, 0, 0), yaw: -Math.PI / 2, pitch: 0, onGround: true, metadata: {} },
  players: { Viewer: { entity: { id: 2, type: 'player', position: new Vec3(8, 100, 0), velocity: new Vec3(0, 0, 0), yaw: Math.PI / 2, pitch: 0, metadata: {} } } },
  entities: {}, _client: new EventEmitter(), registry: { entitiesByName: { arrow: { id: 5 } }, sounds: {} }, world: { raycast: () => null },
  inventory: { slots: [], items: () => [...items, { name: 'arrow', count: 6 }] },
  blockAt: p => (p.y < 100 ? { name: 'stone', boundingBox: 'block' } : { name: 'air', boundingBox: 'empty' }), blockAtCursor: () => null,
  getControlState: k => !!controls[k], setControlState: (k, v) => { controls[k] = v }, clearControlStates: () => {},
  look: (yaw, pitch) => { bot.entity.yaw = yaw; bot.entity.pitch = pitch },
  setQuickBarSlot: s => { bot.quickBarSlot = s; bot.heldItem = items[s] },
  activateItem: () => { used++ }, deactivateItem: () => {}, swingArm: () => {}, attack: () => {}
})
const fighter = new Fighter(bot, 'Viewer')
const action = IDLE_ACTION.slice()
action[7] = 1
action[8] = 3
fighter.act(action)
process.stdout.write(JSON.stringify({ slot: bot.quickBarSlot, used, charging: fighter.charging }))
`

test('with the default settings the network can load the crossbow, and the chase takes it away', () => {
  const play = extra => {
    const run = spawnSync(process.execPath, ['-e', CROSSBOW_CHECK], { cwd: __dirname, env: fightEnv({ PATH: process.env.PATH, ...extra }), encoding: 'utf8', timeout: 30000 })
    assert.equal(run.status, 0, run.stderr)
    return JSON.parse(run.stdout)
  }
  assert.deepEqual(play({}), { slot: 2, used: 1, charging: true })
  assert.deepEqual(play({ DEMO_CHASE: '1' }), { slot: 0, used: 0, charging: false })
})

const flatBlocks = (floorY, extra = {}) => (x, y, z) => {
  const named = extra[`${x},${y},${z}`]
  if (named) return { name: named, boundingBox: named === 'stone' || named === 'cactus' || named === 'magma_block' ? 'block' : 'empty' }
  return y < floorY ? { name: 'stone', boundingBox: 'block' } : { name: 'air', boundingBox: 'empty' }
}

test('world: the centre is the middle of the two starting spots', () => {
  assert.deepEqual(worldCenter({ x: 10, y: 64, z: -4 }, { x: 20, y: 70, z: 6 }), { x: 15, y: 67, z: 1 })
  assert.deepEqual(worldCenter({ x: 10, y: 64, z: -4 }, undefined), { x: 10, y: 64, z: -4 })
})

test('world: terrain is read at the height of the feet, whatever that height is', () => {
  assert.equal(feetLevel(64), 64)
  assert.equal(feetLevel(64.5), 65)
  const at = (extra, floor = 64) => worldCell(flatBlocks(floor, extra), 0.5, 0.5, 64)
  assert.equal(at({}), 0)
  assert.equal(at({ '0,64,0': 'stone' }), 1)
  assert.equal(at({ '0,64,0': 'lava' }), -1)
  assert.equal(at({ '0,64,0': 'cactus' }), -1)
  assert.equal(at({ '0,63,0': 'water' }), -1)
  assert.equal(at({}, 61), 0, 'a 3 block drop is safe')
  assert.equal(at({}, 60), -1, 'a 4 block drop is not')
  assert.equal(worldCell(() => null, 0, 0, 64), -1, 'an unloaded block is kept out of')
})

test('world: the first weapon slot prefers an axe, then a sword', () => {
  assert.equal(firstWeaponSlot([{ name: 'bread' }, { name: 'iron_sword' }, null, { name: 'stone_axe' }]), 3)
  assert.equal(firstWeaponSlot([{ name: 'bread' }, { name: 'iron_sword' }]), 1)
  assert.equal(firstWeaponSlot([{ name: 'bread' }, null]), -1)
})

function worldFighter (slots) {
  const { Vec3 } = require('vec3')
  const { Fighter, IDLE_ACTION } = require('../aggressive_fighter/client/fighter')
  const inventorySlots = []
  slots.forEach((item, i) => { inventorySlots[36 + i] = item })
  const log = { used: 0, selected: [] }
  const bot = new EventEmitter()
  bot.setMaxListeners(60)
  const controls = {}
  Object.assign(bot, {
    username: 'Agent',
    health: 20,
    quickBarSlot: 0,
    heldItem: slots[0],
    entity: { id: 1, position: new Vec3(0.5, 64, 0.5), velocity: new Vec3(0, 0, 0), yaw: 0, pitch: 0, onGround: true, metadata: {} },
    players: { Viewer: { entity: { id: 2, type: 'player', position: new Vec3(30.5, 64, 0.5), velocity: new Vec3(0, 0, 0), yaw: 0, pitch: 0, metadata: {} } } },
    entities: {},
    _client: new EventEmitter(),
    registry: { entitiesByName: { arrow: { id: 5 } }, sounds: {} },
    world: { raycast: () => null },
    inventory: { hotbarStart: 36, slots: inventorySlots, items: () => inventorySlots.filter(Boolean) },
    blockAt: p => flatBlocks(64)(p.x, p.y, p.z),
    blockAtCursor: () => null,
    getControlState: k => !!controls[k],
    setControlState: (k, v) => { controls[k] = v },
    clearControlStates: () => {},
    look: () => {},
    setQuickBarSlot: s => { log.selected.push(s); bot.quickBarSlot = s; bot.heldItem = slots[s] },
    activateItem: () => { log.used++ },
    deactivateItem: () => {},
    swingArm: () => {},
    attack: () => {}
  })
  const fighter = new Fighter(bot, 'Viewer')
  return { bot, fighter, log, Vec3, IDLE_ACTION }
}

test('world: on ground away from the arena height the real client reads open floor, where it would read lava unfitted', () => {
  const plain = worldFighter([{ name: 'stone_axe' }])
  assert.ok(plain.fighter.terrain().grid.every(c => c === -1), 'without the fit, every cell looks like a hole')
  const { bot, fighter, Vec3 } = worldFighter([{ name: 'stone_axe' }])
  fitWorld(bot, fighter, Vec3)
  const t = fighter.terrain()
  assert.ok(t.grid.every(c => c === 0))
  assert.equal(t.lavaDist, 5)
})

test('world: inputs stay in range for players who start 30 blocks apart', () => {
  const { bot, fighter, Vec3 } = worldFighter([{ name: 'stone_axe' }])
  fitWorld(bot, fighter, Vec3)
  fighter.reset()
  const center = worldCenter(bot.entity.position, bot.players.Viewer.entity.position)
  const obs = fighter.observe(center, 0)
  assert.ok(obs.every(Number.isFinite))
  assert.ok(Math.abs(obs[37]) <= 1.5 && Math.abs(obs[38]) <= 1.5)
  assert.ok(obs[39] >= 0 && obs[39] <= 1)
})

test('world: the fighter never switches to a non weapon, and never uses an off hand without a shield', () => {
  const { bot, fighter, log, Vec3, IDLE_ACTION } = worldFighter([{ name: 'stone_axe' }, { name: 'bread' }, null, { name: 'torch' }])
  bot.inventory.slots[45] = { name: 'bread' }
  fitWorld(bot, fighter, Vec3)
  for (const slotKey of [2, 3, 4]) {
    const action = IDLE_ACTION.slice()
    action[8] = slotKey
    fighter.act(action)
  }
  assert.deepEqual(log.selected, [])
  const use = IDLE_ACTION.slice()
  use[7] = 1
  fighter.act(use)
  assert.equal(log.used, 0)
  bot.inventory.slots[45] = { name: 'shield' }
  fighter.act(use)
  assert.equal(log.used, 1)
})

test('world: a fight starts knowing the arrows and loaded crossbow it really has', () => {
  const { bot, fighter, Vec3 } = worldFighter([{ name: 'stone_axe' }])
  fitWorld(bot, fighter, Vec3)
  fighter.reset()
  assert.equal(fighter.arrows, 0)
  assert.equal(fighter.loaded, false)
})

test('world: the option reaches the fight process, and an arena fight has no world fit', () => {
  const child = fakeChild()
  let args = null
  spawnDuel({ name: 'Agent', enemy: 'Viewer', world: true }, { spawnProcess: (file, a) => { args = a; return child }, env: {} })
  assert.deepEqual(JSON.parse(args[1]), { name: 'Agent', enemy: 'Viewer', world: true })
  const { fighter } = worldFighter([{ name: 'stone_axe' }])
  assert.equal(Object.prototype.hasOwnProperty.call(fighter, 'cell'), false)
  assert.equal(Object.prototype.hasOwnProperty.call(fighter, 'act'), false)
})

const python = process.env.DEMO_PYTHON || process.env.AGENTS_POLICY_PYTHON || 'python3'
const hasNumpy = spawnSync(python, ['-c', 'import numpy'], { encoding: 'utf8' }).status === 0

test('the best aggressive weights give their stored outputs', { skip: hasNumpy ? false : 'no Python with numpy' }, () => {
  const run = spawnSync(python, ['-B', CHECK], { encoding: 'utf8', timeout: 60000 })
  assert.equal(run.status, 0, run.stderr)
  assert.match(run.stdout, /^ok 600/)
})

test('the real client and real network play a fight together', { skip: hasNumpy ? false : 'no Python with numpy' }, () => {
  const run = spawnSync(process.execPath, [FAKE_FIGHT, python, ROOT], { env: fightEnv({ PATH: process.env.PATH, PYTHONDONTWRITEBYTECODE: '1' }), encoding: 'utf8', timeout: 60000 })
  assert.equal(run.status, 0, run.stderr)
  const out = JSON.parse(run.stdout)
  assert.deepEqual(out.inputs, [126])
  assert.equal(out.decisions, 40)
})

// The real network and client for 150 decisions against an enemy strafing 12 blocks away. Prints which weapons it held
const RANGED_CHECK = `
const { EventEmitter } = require('events')
const { Vec3 } = require('vec3')
const { Fighter, IDLE_ACTION } = require(${JSON.stringify(path.join(__dirname, '..', 'aggressive_fighter', 'client', 'fighter'))})
const { BrainClient, brainCommand, FightLoop } = require(${JSON.stringify(path.join(__dirname, '..', 'aggressive_fighter', 'duel'))})
const items = [{ name: 'diamond_axe' }, { name: 'diamond_sword' }, { name: 'crossbow' }, { name: 'bow' }]
const controls = {}
const foe = { id: 2, type: 'player', position: new Vec3(12, 100, 0), velocity: new Vec3(0, 0, 0), yaw: Math.PI / 2, pitch: 0, onGround: true, metadata: {}, heldItem: items[0] }
let t = 0
const bot = Object.assign(new EventEmitter(), {
  username: 'Fighter', health: 20, quickBarSlot: 0, heldItem: items[0],
  entity: { id: 1, position: new Vec3(0, 100, 0), velocity: new Vec3(0, 0, 0), yaw: -Math.PI / 2, pitch: 0, onGround: true, metadata: {} },
  players: { Viewer: { entity: foe } }, entities: {}, _client: new EventEmitter(), registry: { entitiesByName: { arrow: { id: 5 } }, sounds: {} },
  world: { raycast: () => null }, inventory: { slots: [], items: () => [...items, { name: 'arrow', count: 6 }] },
  blockAt: p => (p.y < 100 ? { name: 'stone', boundingBox: 'block' } : { name: 'air', boundingBox: 'empty' }), blockAtCursor: () => null,
  getControlState: k => !!controls[k], setControlState: (k, v) => { controls[k] = v }, clearControlStates: () => {},
  look: (yaw, pitch) => { bot.entity.yaw = yaw; bot.entity.pitch = pitch },
  setQuickBarSlot: s => { bot.quickBarSlot = s; bot.heldItem = items[s] },
  activateItem: () => {}, deactivateItem: () => {}, swingArm: () => {}, attack: () => {},
  waitForTicks: async n => { for (let i = 0; i < n; i++) { t++; foe.position.z = 3 * Math.sin(t / 10); bot.emit('physicsTick') } }
})
bot.setMaxListeners(60)
const fighter = new Fighter(bot, 'Viewer')
fighter.setFairHealth(true, 'player', false)
fighter.kindInput = true
const held = {}
let steps = 0
let client = null
const brain = {
  newRound: () => client.newRound(),
  think: async obs => {
    const action = await client.think(obs)
    held[fighter.weapon()] = (held[fighter.weapon()] || 0) + 1
    if (++steps >= 150) loop.stop()
    return action
  }
}
const loop = new FightLoop({ bot, fighter, brain, center: { x: 6, y: 100, z: 0 }, finisher: { reset () {}, act: () => IDLE_ACTION.slice() }, idle: IDLE_ACTION, axeSlot: 0, random: () => 0 })
client = new BrainClient(brainCommand({ python: process.argv[1], sourceRoot: process.argv[2], neuronsPort: 0 }))
client.start().then(() => loop.run()).then(() => {
  client.close()
  process.stdout.write(JSON.stringify(held))
  process.exit(0)
})
`

test('the real network picks a ranged weapon at range by default, and never with the chase on', { skip: hasNumpy ? false : 'no Python with numpy' }, () => {
  const play = extra => {
    const run = spawnSync(process.execPath, ['-e', RANGED_CHECK, python, ROOT], { cwd: __dirname, env: fightEnv({ PATH: process.env.PATH, PYTHONDONTWRITEBYTECODE: '1', ...extra }), encoding: 'utf8', timeout: 60000 })
    assert.equal(run.status, 0, run.stderr)
    return JSON.parse(run.stdout)
  }
  const ranged = held => (held.crossbow || 0) + (held.bow || 0)
  const off = play({})
  const on = play({ DEMO_CHASE: '1' })
  console.error(`held with the chase off ${JSON.stringify(off)}, on ${JSON.stringify(on)}`)
  assert.ok(ranged(off) > 0, JSON.stringify(off))
  assert.equal(ranged(on), 0, JSON.stringify(on))
})
