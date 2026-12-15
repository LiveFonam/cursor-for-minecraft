// The walkthrough's !1v1 in the world, on a fake console: the order of its steps, nothing lost, and the clean up.

const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('fs')
const os = require('os')
const path = require('path')
const { EventEmitter } = require('events')
const { loadSettings } = require('../settings')
const { DemoController } = require('../controller')
const { chatLines } = require('../run')
const world = require('../world_duel')
const scene = require('../scene')

const CONFIG = { host: '127.0.0.1', port: 25566, version: '1.21.11', owner: null, bots: ['Agent1'], fighter_run: 'weights/fighter' }
const S = { ...loadSettings({ DEMO_PLAYER: 'Viewer' }, CONFIG), stage: { x: 10, y: -60, z: 20 } }
const PLAYER_AT = { x: 5.5, y: -60, z: 7.5 }
const AGENT_AT = { x: 21.5, y: -60, z: 7.5 }

function rig ({ playerMode = 0, agentMode = 0, deaths = { Viewer: 2, Agent1: 5 }, saved = null, refuse = () => false } = {}) {
  const sent = []
  const steps = []
  const store = { saved }
  const rules = { keep_inventory: 'false', natural_health_regeneration: 'true', pvp: 'false' }
  const reply = c => {
    if (refuse(c)) return 'No entity was found'
    const w = c.split(' ')
    if (w[0] === 'gamerule' && w.length === 2) return rules[w[1]] === undefined ? 'Incorrect argument' : `Gamerule ${w[1]} is currently set to: ${rules[w[1]]}`
    if (w[0] === 'gamerule') { rules[w[1]] = w[2]; return `Gamerule ${w[1]} is now set to: ${w[2]}` }
    if (c === 'data get entity Viewer playerGameType') return `Viewer has the following entity data: ${playerMode}`
    if (c === 'data get entity Agent1 playerGameType') return `Agent1 has the following entity data: ${agentMode}`
    if (c === 'data get entity Viewer Pos') return `Viewer has the following entity data: [${PLAYER_AT.x}d, ${PLAYER_AT.y}d, ${PLAYER_AT.z}d]`
    if (c.startsWith('forceload query')) return 'Chunk at [0, 0] in minecraft:overworld is not marked for force loading'
    if (c.startsWith('execute if block')) return 'Test passed'
    if (c.startsWith('item replace')) return 'Replaced a slot'
    if (c.startsWith('setblock')) return 'Changed the block'
    if (c.startsWith('data modify storage')) { store.saved = c.slice(c.indexOf("'") + 1, c.lastIndexOf("'")); return 'Modified' }
    if (c.startsWith('data remove storage')) { store.saved = null; return 'Modified' }
    if (c.startsWith('data get storage')) return store.saved ? `Storage demo:world_duel has the following contents: '${store.saved}'` : 'Found no elements matching saved'
    if (c.startsWith('scoreboard players get')) return `${w[3]} has ${deaths[w[3]]} [demo_deaths]`
    return 'ok'
  }
  const rcon = { send: async c => { sent.push(c); steps.push(c); return reply(c) } }
  let id = 0
  const timers = {
    time: 0,
    intervals: new Map(),
    timeouts: new Map(),
    setInterval: fn => { timers.intervals.set(++id, fn); return id },
    clearInterval: i => timers.intervals.delete(i),
    setTimeout: (fn, ms) => { timers.timeouts.set(++id, { fn, ms }); return id },
    clearTimeout: i => timers.timeouts.delete(i),
    now: () => timers.time
  }
  const bot = { entity: { position: { ...AGENT_AT } }, health: 20, blockAt: p => ({ boundingBox: p.y < -60 ? 'block' : 'empty' }) }
  const agents = {
    agentBot: () => bot,
    stopAgent: async () => {},
    runTask: async () => {},
    holdAtBase: () => { steps.push('hold') },
    walkAwayFrom: async (from, blocks, ms) => { steps.push(`walk ${blocks} ${ms}`) },
    suspendBot: async name => { steps.push(`suspend ${name}`) },
    resumeBot: async name => { steps.push(`resume ${name}`) },
    reapplyEffects: async () => { steps.push('effects') }
  }
  const child = new EventEmitter()
  child.went = 0
  child.stopped = 0
  child.go = () => { child.went++ }
  child.stop = () => { child.stopped++; steps.push('fighter stop') }
  const options = []
  const spawnDuel = o => { options.push(o); steps.push('fighter start'); return child }
  const c = new DemoController({ settings: S, rcon, agents, spawnDuel, timers, sleep: async () => {}, log: () => {}, hostile: [] })
  c.stage = S.stage
  const at = text => steps.findIndex(s => s.includes(text))
  return { c, sent, steps, store, rules, timers, bot, agents, child, options, deaths, at }
}

const turn = () => new Promise(resolve => setImmediate(resolve))

async function untilSpawned (r) {
  for (let i = 0; i < 400 && !r.child.listenerCount('ready'); i++) await turn()
  assert.ok(r.child.listenerCount('ready'), 'the fighter was started')
}

async function fight (r) {
  const pending = r.c.handle('!1v1', 'Viewer')
  await untilSpawned(r)
  r.child.emit('ready')
  await pending
  assert.equal(r.child.went, 1)
}

const noClear = r => assert.deepEqual(r.sent.filter(s => /^clear /.test(s)), [])

function assertAllBack (r) {
  assert.equal(r.rules.keep_inventory, 'false')
  assert.equal(r.rules.natural_health_regeneration, 'true')
  assert.equal(r.rules.pvp, 'false')
  assert.equal(r.store.saved, null)
  for (const b of world.BARRELS) assert.ok(r.sent.includes(`setblock ${b.x} ${b.y} ${b.z} air`))
  assert.equal(r.c.duelRun, null)
  assert.equal(r.c.state, 'idle')
}

test('the fight runs in order: walk, save the bag, hand over the name, count down, then the agent comes back', async () => {
  const r = rig()
  await fight(r)
  assert.ok(!r.sent.some(s => s.startsWith('gamerule natural_health_regeneration ') && s.split(' ').length === 3), 'regeneration is left as the world has it')
  const order = ['walk 16 10000', 'gamerule keep_inventory true', world.saveCommands('Agent1')[0], 'suspend Agent1', 'fighter start',
    'item replace entity Agent1 hotbar.0 with diamond_axe', 'bossbar add']
  order.reduce((last, text) => {
    const i = r.at(text)
    assert.ok(i > last, `${text} comes after the step before it`)
    return i
  }, -1)
  const o = r.options[0]
  assert.equal(o.name, 'Agent1')
  assert.equal(o.enemy, 'Viewer')
  assert.equal(o.world, true)
  r.deaths.Viewer = 3
  await r.c.duelTick(r.c.duelRun)
  await r.c.queue
  assert.ok(r.at('fighter stop') < r.at('resume Agent1'))
  assert.ok(r.at('resume Agent1') < r.at(world.restoreCommands('Agent1')[0]))
  assert.ok(r.sent.some(s => s.includes('The agent won')))
  assertAllBack(r)
  noClear(r)
})

test('nobody goes to an arena, and each only turns to face the other on their own spot', async () => {
  const r = rig()
  await fight(r)
  const a = scene.arenaOf(S.stage)
  assert.ok(!r.sent.some(s => s.startsWith('tp ') && s.includes(` ${a.y} `)))
  assert.ok(!r.sent.some(s => s.startsWith('fill ') || s.startsWith('transfer')))
  assert.ok(r.sent.includes(`tp Viewer ${PLAYER_AT.x} ${PLAYER_AT.y} ${PLAYER_AT.z} -90 0`))
  assert.ok(r.sent.includes(`tp Agent1 ${AGENT_AT.x} ${AGENT_AT.y} ${AGENT_AT.z} 90 0`))
  r.c.close()
})

test('the player keeps everything: gear only fills what is empty or missing', () => {
  const gear = world.gearCommands('Viewer')
  assert.equal(gear.length, scene.PLAYER_KIT.length)
  for (const c of gear) assert.match(c, /^execute unless items entity Viewer /)
  assert.ok(gear.includes('execute unless items entity Viewer armor.head * run item replace entity Viewer armor.head with diamond_helmet'))
  assert.ok(gear.includes('execute unless items entity Viewer container.* minecraft:diamond_axe run give Viewer diamond_axe'))
  assert.ok(gear.includes('execute unless items entity Viewer container.* minecraft:arrow run give Viewer arrow 5'))
})

test('the agent\'s whole bag is saved and restored slot for slot', () => {
  assert.equal(world.BAG_SLOTS.length, 41)
  const save = world.saveCommands('Agent1')
  const back = world.restoreCommands('Agent1')
  assert.equal(new Set(save).size, 41)
  assert.equal(back.length, 41)
  assert.equal(save[0], 'item replace block 0 319 0 container.0 from entity Agent1 hotbar.0')
  assert.equal(back[0], 'item replace entity Agent1 hotbar.0 from block 0 319 0 container.0')
  assert.equal(save[40], 'item replace block 1 319 0 container.13 from entity Agent1 weapon.offhand')
  for (const [slot] of scene.FIGHT_KIT) assert.ok(world.BAG_SLOTS.includes(slot), slot)
})

test('game modes go back to what they were', async () => {
  const r = rig({ playerMode: 0, agentMode: 2 })
  await fight(r)
  r.sent.length = 0
  r.timers.time = 181000
  await r.c.duelTick(r.c.duelRun)
  await r.c.queue
  assert.ok(r.sent.includes('gamemode survival Viewer'))
  assert.ok(r.sent.includes('gamemode adventure Agent1'))
  assert.ok(r.sent.some(s => s.includes('a draw')))
  assertAllBack(r)
})

test('a spectator lands on open ground by the agent and ends up in creative', async () => {
  const r = rig({ playerMode: 3 })
  await fight(r)
  const tp = r.sent.find(s => s.startsWith('tp Viewer'))
  assert.ok(!tp.includes(`${PLAYER_AT.x} ${PLAYER_AT.y} ${PLAYER_AT.z}`))
  r.sent.length = 0
  r.deaths.Agent1 = 6
  await r.c.duelTick(r.c.duelRun)
  await r.c.queue
  assert.ok(r.sent.includes('gamemode creative Viewer'))
  assert.ok(r.sent.some(s => s.includes('You beat the agent')))
})

test('!stop during the fight puts everything back and leaves him where he is', async () => {
  const r = rig()
  await fight(r)
  r.sent.length = 0
  await r.c.handle('!stop', 'Viewer')
  await r.c.queue
  assert.ok(r.child.stopped >= 1)
  assert.ok(r.steps.includes('resume Agent1'))
  assert.ok(r.sent.some(s => s.includes('Fight stopped')))
  assert.ok(!r.sent.some(s => s.startsWith('tp Viewer')), 'he is not sent to the base')
  assert.ok(!r.sent.some(s => s.includes('Stopped.')))
  assertAllBack(r)
  noClear(r)
})

test('!stop during the walk ends it before the agent is touched', async () => {
  const r = rig()
  r.agents.walkAwayFrom = async (from, blocks, ms, stopped) => {
    r.c.handle('!stop', 'Viewer')
    await stopped
  }
  await r.c.handle('!1v1', 'Viewer')
  await r.c.queue
  assert.equal(r.at('suspend Agent1'), -1)
  assert.equal(r.options.length, 0)
  assert.equal(r.at('gamerule keep_inventory true'), -1)
  assert.equal(r.c.duelRun, null)
  assert.equal(r.c.state, 'idle')
  assert.ok(r.sent.some(s => s.includes('Fight stopped')))
})

test('a fighter that crashes at load brings the agent back with its bag', async () => {
  const r = rig()
  const pending = r.c.handle('!1v1', 'Viewer')
  await untilSpawned(r)
  r.child.emit('exit', 1)
  await pending
  await r.c.queue
  assert.ok(r.steps.includes('resume Agent1'))
  assert.ok(r.at('resume Agent1') < r.at(world.restoreCommands('Agent1')[0]))
  assert.ok(r.sent.some(s => s.includes('could not run')))
  assertAllBack(r)
  noClear(r)
})

test('a fighter that crashes mid fight is cleaned up too', async () => {
  const r = rig()
  await fight(r)
  r.child.emit('exit', 1)
  await turn()
  await r.c.queue
  assert.equal(r.steps.filter(s => s === 'resume Agent1').length, 1)
  assertAllBack(r)
})

test('a bag that cannot be saved stops the fight before the agent leaves', async () => {
  const r = rig({ refuse: c => c.startsWith('item replace block') })
  await r.c.handle('!1v1', 'Viewer')
  await r.c.queue
  assert.equal(r.at('suspend Agent1'), -1)
  assert.equal(r.options.length, 0)
  assert.equal(r.rules.keep_inventory, 'false')
  assert.equal(r.c.state, 'idle')
})

test('when the agent cannot come back, its bag stays in the barrels and the next fight waits', async () => {
  const r = rig()
  r.agents.resumeBot = async () => { throw new Error('no route') }
  await fight(r)
  r.deaths.Viewer = 3
  await r.c.duelTick(r.c.duelRun)
  await r.c.queue
  assert.ok(r.store.saved, 'the note of what to put back is kept')
  assert.ok(!r.sent.includes('setblock 0 319 0 air'))
  assert.ok(r.sent.some(s => s.includes('safe in the barrels')))
})

test('a demo that died mid fight puts the bag, rules and modes back on its next start', async () => {
  const saved = JSON.stringify({ rules: { keep: ['keep_inventory', 'false'], pvp: ['pvp', 'false'] }, playerMode: 'survival', agentMode: 'survival', chunk: false, bag: true })
  const r = rig({ saved })
  r.rules.keep_inventory = 'true'
  r.rules.pvp = 'true'
  assert.equal(await world.recoverWorldDuel(r.c), true)
  for (const c of world.restoreCommands('Agent1')) assert.ok(r.sent.includes(c))
  assert.equal(r.rules.keep_inventory, 'false')
  assert.equal(r.rules.pvp, 'false')
  assert.ok(r.sent.includes('gamemode survival Viewer'))
  assert.equal(r.store.saved, null)
  assert.ok(r.sent.includes('forceload remove 0 0'))
})

test('a half saved bag is never copied onto the agent', async () => {
  const saved = JSON.stringify({ rules: { keep: ['keep_inventory', 'false'] }, playerMode: 'creative', agentMode: 'survival', chunk: true, bag: false })
  const r = rig({ saved })
  assert.equal(await world.recoverWorldDuel(r.c), true)
  assert.ok(!r.sent.some(s => s.startsWith('item replace entity Agent1')))
  assert.ok(!r.sent.includes('forceload remove 0 0'), 'a chunk that was already kept loaded stays that way')
})

test('without the hand over methods it says so and changes nothing', async () => {
  const r = rig()
  delete r.agents.suspendBot
  await r.c.handle('!1v1', 'Viewer')
  assert.equal(r.options.length, 0)
  assert.equal(r.c.state, 'idle')
  assert.ok(!r.sent.some(s => s.startsWith('gamerule') || s.startsWith('item replace')))
})

test('during the fight his chat comes from the server log, and a line made to look like him does not count', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'world-duel-'))
  const file = path.join(dir, 'latest.log')
  fs.writeFileSync(file, '[10:00:00 INFO]: <Viewer> old line\n')
  const read = chatLines(file, 'Viewer')
  fs.appendFileSync(file, '[10:00:01 INFO]: <Viewer> !stop\n[10:00:02 INFO]: [Not Secure] <Viewer> !help\n[10:00:03 INFO]: [Server] <Viewer> !stop\n[10:00:04 INFO]: <Other> !stop\n[10:00:05 INFO]: <Viewer> half')
  assert.deepEqual(read(), ['!stop', '!help'])
  fs.appendFileSync(file, ' a line\n')
  assert.deepEqual(read(), ['half a line'])
  assert.deepEqual(read(), [])
  assert.deepEqual(chatLines(path.join(dir, 'missing.log'), 'Viewer')(), [])
  fs.rmSync(dir, { recursive: true, force: true })
})
