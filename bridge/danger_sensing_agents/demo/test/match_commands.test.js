// The 1v1 server's !level, !stats and !rematch, with fakes for the server and the game client.

const test = require('node:test')
const assert = require('node:assert/strict')
const crypto = require('crypto')
const fs = require('fs')
const path = require('path')
const { EventEmitter } = require('events')
const { spawnSync } = require('child_process')
const { Vec3 } = require('vec3')
const {
  LEVELS, weightsFor, levelOfWeights, parseMatchCommand, LevelChoice, FightTap, watchFight, entityHealth, deathCount, hpLost,
  fightRow, matchTotals, statLines, MatchTally, hearCommands
} = require('../match_commands')
const { brainCommand, BrainClient } = require('../aggressive_fighter/duel')
const { Fighter } = require('../aggressive_fighter/client/fighter')
const { MatchController, asked, STAGE } = require('../one_v_one')
const { loadSettings } = require('../settings')
const scene = require('../scene')

const ROOT = path.resolve(__dirname, '..', '..', '..', '..')
const CONFIG = { host: '127.0.0.1', port: 25570, rcon_port: 25571, version: '1.21.11', bots: ['Agent'], fighter_run: 'runs/x' }
const python = process.env.DEMO_PYTHON || process.env.AGENTS_POLICY_PYTHON || 'python3'
const hasNumpy = spawnSync(python, ['-c', 'import numpy'], { encoding: 'utf8' }).status === 0

const said = () => {
  const lines = []
  return { lines, tell: async text => { lines.push(text) } }
}

test('commands: the three commands parse, in any case, and other lines are left alone', () => {
  assert.deepEqual(parseMatchCommand('!level'), { name: 'level' })
  assert.deepEqual(parseMatchCommand('  !LEVEL Late '), { name: 'level', level: 'late' })
  for (const level of LEVELS) assert.deepEqual(parseMatchCommand(`!level ${level}`), { name: 'level', level })
  assert.deepEqual(parseMatchCommand('!stats'), { name: 'stats' })
  assert.deepEqual(parseMatchCommand('!Rematch'), { name: 'rematch' })
  assert.match(parseMatchCommand('!level hard').error, /early, middle, late, best/)
  assert.match(parseMatchCommand('!level late now').error, /early/)
  assert.match(parseMatchCommand('!stats all').error, /no options/)
  assert.match(parseMatchCommand('!rematch 2').error, /no options/)
  for (const line of ['go', '!back', 'level late', 'stats', 'rematch', '!levels', '', null]) assert.equal(parseMatchCommand(line), null)
})

test('commands: go and !back read exactly as before, and the new commands are neither', () => {
  assert.deepEqual(asked(['GO ']), { go: true, back: false })
  assert.deepEqual(asked(['!back']), { go: false, back: true })
  assert.deepEqual(asked(['!rematch', '!level late', '!stats']), { go: false, back: false })
})

test('level: the start comes from the weights play.sh set', () => {
  assert.equal(levelOfWeights(undefined, ROOT), 'best')
  assert.equal(levelOfWeights('', ROOT), 'best')
  assert.equal(levelOfWeights('weights/best_aggressive_1v1_demo/policy.npz', ROOT), 'best')
  for (const level of ['early', 'middle', 'late']) {
    assert.equal(levelOfWeights(`weights/training_stages/${level}/policy.npz`, ROOT), level)
    assert.equal(levelOfWeights(path.join(ROOT, 'weights', 'training_stages', level, 'policy.npz'), ROOT), level)
  }
  assert.equal(levelOfWeights('runs/mine/policy.npz', ROOT), null)
  assert.equal(levelOfWeights('/elsewhere/weights/training_stages/late/policy.npz', ROOT), null)
})

test('level: the four levels are four different files on disk', () => {
  const hashes = LEVELS.map(level => crypto.createHash('sha256').update(fs.readFileSync(path.join(ROOT, weightsFor(level)))).digest('hex'))
  assert.equal(new Set(hashes).size, 4)
})

test('level: with no argument it says the level and the options', () => {
  const levels = new LevelChoice({ start: 'middle' })
  assert.equal(levels.ask(undefined, false), 'Level: middle. Options: early, middle, late, best.')
  assert.equal(new LevelChoice({ start: null }).ask(undefined, false), 'Level: custom weights. Options: early, middle, late, best.')
})

test('level: between matches the next spawned fighter really gets the new weights', () => {
  const levels = new LevelChoice({ start: 'best' })
  assert.equal(levels.ask('early', false), 'Next match: early.')
  levels.startMatch()
  const cfg = levels.fightConfig({ name: 'F', python: 'py', sourceRoot: ROOT })
  assert.equal(cfg.weights, path.join('weights', 'training_stages', 'early', 'policy.npz'))
  const brain = brainCommand(cfg, { FIGHTER_WEIGHTS: path.join('weights', 'best_aggressive_1v1_demo', 'policy.npz') })
  assert.equal(brain.args[2], path.join(ROOT, 'weights', 'training_stages', 'early', 'policy.npz'))
})

test('level: a choice during a match waits, so every fight of that match keeps its weights', () => {
  const levels = new LevelChoice({ start: 'late' })
  levels.startMatch()
  const before = levels.fightConfig({}).weights
  assert.equal(levels.ask('early', true), 'Level early applies after this match.')
  assert.equal(levels.fightConfig({}).weights, before)
  assert.equal(levels.ask(undefined, true), 'Level: late. Next match: early. Options: early, middle, late, best.')
  levels.startMatch()
  assert.equal(levels.fightConfig({}).weights, weightsFor('early'))
})

test('level: going back to the level in play during a match cancels the change', () => {
  const levels = new LevelChoice({ start: 'late' })
  levels.startMatch()
  levels.ask('early', true)
  assert.equal(levels.ask('late', true), 'The fighter stays on late.')
  levels.startMatch()
  assert.equal(levels.fightConfig({}).weights, weightsFor('late'))
})

test('level: missing weights, custom weights and a fighter without levels change nothing', () => {
  const missing = new LevelChoice({ start: 'best', exists: level => level !== 'early' })
  assert.match(missing.ask('early', false), /missing/)
  assert.equal(missing.next, 'best')
  const custom = new LevelChoice({ start: null })
  custom.startMatch()
  assert.deepEqual(custom.fightConfig({ name: 'F' }), { name: 'F' })
  const plain = new LevelChoice({ start: 'late', canSwitch: false })
  assert.match(plain.ask('early', false), /one set of weights/)
  plain.startMatch()
  assert.deepEqual(plain.fightConfig({ name: 'F' }), { name: 'F' })
})

for (const level of LEVELS) {
  test(`level: the real brain loads the ${level} weights`, { skip: hasNumpy ? false : 'no Python with numpy' }, async () => {
    const levels = new LevelChoice({ start: level })
    levels.startMatch()
    const cfg = levels.fightConfig({ python, sourceRoot: ROOT, neuronsPort: 0 })
    const client = new BrainClient(brainCommand(cfg, { ...process.env, FIGHTER_WEIGHTS: 'no/such/file.npz', PYTHONDONTWRITEBYTECODE: '1' }))
    const hello = await client.start()
    client.close()
    assert.equal(hello.inputs, 126)
  })
}

test('stats: the server replies parse, and anything else is unknown', () => {
  assert.equal(entityHealth('Viewer has the following entity data: 13.5f'), 13.5)
  assert.equal(entityHealth('FNNs has the following entity data: 20.0f'), 20)
  assert.equal(entityHealth('No entity was found'), null)
  assert.equal(entityHealth(''), null)
  assert.equal(deathCount('Viewer has 3 [demo_deaths]'), 3)
  assert.equal(deathCount("Can't get value of demo_deaths for Viewer; none is set"), 0)
  assert.equal(deathCount(''), null)
})

test('stats: health lost counts a death as everything left, and unknowns stay unknown', () => {
  assert.equal(hpLost(20, 13.5, false), 6.5)
  assert.equal(hpLost(20, null, true), 20)
  assert.equal(hpLost(20, 20, false), 0)
  assert.equal(hpLost(null, 10, false), null)
  assert.equal(hpLost(20, null, false), null)
  assert.equal(hpLost(20, 10, null), null)
})

test('stats: melee and arrows are told apart by the source, and only hits on the fighter count', () => {
  const tap = new FightTap()
  tap.damage({ entityId: 1, sourceDirectId: 3, sourceCauseId: 3 }, 1, 2)
  tap.damage({ entityId: 1, sourceDirectId: 10, sourceCauseId: 3 }, 1, 2)
  tap.damage({ entityId: 2, sourceDirectId: 2, sourceCauseId: 2 }, 1, 2)
  tap.damage({ entityId: 1, sourceDirectId: 0, sourceCauseId: 0 }, 1, 2)
  tap.damage({ entityId: 1, sourceDirectId: 3, sourceCauseId: 3 }, 1, null)
  assert.equal(tap.hits, 1)
  assert.equal(tap.arrowHits, 1)
})

test('stats: axe time and distance are weighted by time, and an unseen stretch counts for neither', () => {
  const tap = new FightTap()
  const me = { x: 0, y: 100, z: 0 }
  const at = (x, name) => ({ position: { x, y: 100, z: 0 }, heldItem: { name } })
  tap.sample(0, me, at(2, 'diamond_axe'))
  tap.sample(1000, me, at(6, 'diamond_sword'))
  tap.sample(4000, me, null)
  tap.sample(9000, me, at(2, 'diamond_axe'))
  tap.sample(10000, me, at(2, 'diamond_axe'))
  const r = tap.report()
  assert.equal(r.seenMs, 5000)
  assert.equal(r.axeMs, 2000)
  assert.equal(r.distanceMs / r.seenMs, (2 * 1000 + 6 * 3000 + 2 * 1000) / 5000)
})

test('stats: nothing is counted after a death', () => {
  const tap = new FightTap()
  const me = { x: 0, y: 100, z: 0 }
  const enemy = { position: { x: 3, y: 100, z: 0 }, heldItem: { name: 'diamond_axe' } }
  tap.sample(0, me, enemy)
  tap.close(1000, me, enemy)
  tap.sample(2000, me, enemy)
  tap.crit()
  tap.shieldDisabled()
  tap.damage({ entityId: 1, sourceDirectId: 3, sourceCauseId: 3 }, 1, 2)
  assert.deepEqual(tap.report(), { hits: 0, crits: 0, shieldDisables: 0, arrowHits: 0, axeMs: 1000, seenMs: 1000, distanceMs: 3000 })
})

const tapOf = (extra = {}) => ({ hits: 5, crits: 2, shieldDisables: 1, arrowHits: 1, axeMs: 30000, seenMs: 60000, distanceMs: 180000, ...extra })
const row = (outcome, dealt, taken, tap = tapOf()) => fightRow({
  outcome,
  tap,
  player: { start: 20, end: 20 - taken, died: false },
  fighter: { start: 20, end: 20 - dealt, died: false }
})

test('stats: a fight row and the match totals add up', () => {
  const a = row('player', 20, 7.5)
  const b = row('fighter', 12, 20, tapOf({ hits: 3, crits: 0, shieldDisables: 2, arrowHits: 0, axeMs: 10000, seenMs: 20000, distanceMs: 100000 }))
  assert.deepEqual([a.dealt, a.taken, a.hits, a.axeSeconds, a.seenSeconds, a.distance], [20, 7.5, 5, 30, 60, 3])
  const t = matchTotals([a, b])
  assert.deepEqual([t.fights, t.won, t.dealt, t.taken, t.hits, t.crits, t.shieldDisables, t.arrows, t.axeSeconds, t.seenSeconds],
    [2, 1, 32, 27.5, 8, 2, 3, 1, 40, 80])
  assert.equal(t.distance, (3 * 60 + 5 * 20) / 80)
})

test('stats: the chat lines give each fight and the total', () => {
  const lines = statLines({ result: 'player', fights: [row('player', 20, 7.5), row('time', 4, 3)] })
  assert.equal(lines.length, 4)
  assert.equal(lines[0], 'Last match: 1 of 2 fights won.')
  assert.equal(lines[1], 'Fight 1 (won): dealt 20 HP, took 7.5 HP, 5 hits, 2 crits, 1 shield disable, 1 arrow hit, axe 30s of 60s, 3.0 blocks away on average')
  assert.match(lines[2], /^Fight 2 \(draw\): dealt 4 HP/)
  assert.match(lines[3], /^Total: dealt 24 HP, took 10.5 HP, 10 hits, 4 crits, 2 shield disables, 2 arrows hit, axe 60s of 120s/)
  assert.deepEqual(statLines(null), ['No finished fight to report yet. Type go.'])
})

test('stats: a number that was not measured is left out, of the fight and of the total', () => {
  const blind = fightRow({ outcome: 'player', tap: null, player: { start: null, end: null, died: false }, fighter: { start: 20, end: null, died: true } })
  const lines = statLines({ result: 'off', fights: [row('player', 20, 7.5), blind] })
  assert.equal(lines[0], 'Last match: 2 of 2 fights won, called off.')
  assert.equal(lines[2], 'Fight 2 (won): dealt 20 HP')
  assert.equal(lines[3], 'Total: dealt 40 HP')
  const none = fightRow({ outcome: 'time', tap: null, player: { start: null, died: null }, fighter: { start: null, died: null } })
  assert.equal(statLines({ result: 'off', fights: [none] })[1], 'Fight 1 (draw): nothing measured')
})

test('rematch and stats: during a match they only say so', async () => {
  const levels = new LevelChoice({ start: 'best' })
  const tally = new MatchTally()
  tally.end('player')
  const { lines, tell } = said()
  const again = await hearCommands(['!rematch', '!stats', '!level early'], { inMatch: true, levels, tally, tell })
  assert.equal(again, false)
  assert.deepEqual(lines, ['A match is on. !rematch works once it is over.', 'Stats come after this match.', 'Level early applies after this match.'])
})

test('rematch: after a match it asks for the next one, and before any match it does not', async () => {
  const levels = new LevelChoice({ start: 'best' })
  const tally = new MatchTally()
  const first = said()
  assert.equal(await hearCommands(['!rematch'], { inMatch: false, levels, tally, tell: first.tell }), false)
  assert.deepEqual(first.lines, ['No match to replay yet. Type go.'])
  tally.end('fighter')
  const second = said()
  assert.equal(await hearCommands(['hello', '!rematch'], { inMatch: false, levels, tally, tell: second.tell }), true)
  assert.deepEqual(second.lines, [])
})

test('tally: a match with no finished fight keeps the last real one', () => {
  const tally = new MatchTally()
  tally.begin()
  tally.add(row('player', 20, 5))
  tally.end('player')
  const kept = tally.last
  tally.begin()
  tally.end('off')
  assert.equal(tally.last, kept)
  assert.equal(tally.played, true)
})

function fightClient () {
  const items = [{ name: 'diamond_axe' }, { name: 'diamond_sword' }, { name: 'crossbow' }, { name: 'bow' }]
  const controls = {}
  const bot = Object.assign(new EventEmitter(), {
    username: 'FNNs',
    health: 20,
    quickBarSlot: 0,
    heldItem: items[0],
    entity: { id: 1, position: new Vec3(0, 100, 0), velocity: new Vec3(0, 0, 0), yaw: -Math.PI / 2, pitch: 0, onGround: true, metadata: {} },
    players: { Viewer: { entity: { id: 2, type: 'player', position: new Vec3(4, 100, 0), velocity: new Vec3(0, 0, 0), yaw: Math.PI / 2, pitch: 0, onGround: true, metadata: {}, heldItem: items[0] } } },
    entities: {},
    _client: new EventEmitter(),
    registry: { entitiesByName: { arrow: { id: 5 } }, sounds: {} },
    world: { raycast: () => null },
    inventory: { slots: [], items: () => [...items, { name: 'arrow', count: 6 }] },
    blockAt: p => (p.y < 100 ? { name: 'stone', boundingBox: 'block' } : { name: 'air', boundingBox: 'empty' }),
    blockAtCursor: () => null,
    getControlState: k => !!controls[k],
    setControlState: (k, v) => { controls[k] = v },
    clearControlStates: () => {},
    look: () => {},
    setQuickBarSlot: s => { bot.quickBarSlot = s; bot.heldItem = items[s] },
    activateItem: () => {},
    deactivateItem: () => {},
    swingArm: () => {},
    attack: () => {}
  })
  bot.setMaxListeners(60)
  bot._client.setMaxListeners(60)
  return bot
}

const playPackets = bot => {
  for (let i = 0; i < 6; i++) {
    bot._client.emit('damage_event', { entityId: 1, sourceTypeId: 1, sourceCauseId: 3, sourceDirectId: 3 })
    bot.emit('entityHurt', bot.entity)
    bot.emit('entityCriticalEffect', bot.entity)
    bot._client.emit('set_cooldown', { cooldownGroup: 'minecraft:shield', cooldownTicks: 100 })
    for (let t = 0; t < 3; t++) bot.emit('physicsTick')
  }
}

test('stats: watching a fight changes nothing the fighter observes', () => {
  const plainBot = fightClient()
  const plain = new Fighter(plainBot, 'Viewer')
  const watchedBot = fightClient()
  const watched = new Fighter(watchedBot, 'Viewer')
  let clock = 0
  const tap = watchFight(watchedBot, 'Viewer', () => { clock += 50; return clock })
  playPackets(plainBot)
  playPackets(watchedBot)
  const center = { x: 0, y: 100, z: 0 }
  assert.deepEqual(watched.observe(center, 0.5), plain.observe(center, 0.5))
  assert.deepEqual(watched.takeEvents(), plain.takeEvents())
  assert.equal(tap.hits, 6)
  assert.equal(tap.crits, 6)
  assert.equal(tap.shieldDisables, 6)
  assert.ok(tap.seenMs > 0)
  assert.equal(tap.distanceMs / tap.seenMs, 4)
})

test('stats: the tap ends when either player dies', () => {
  const bot = fightClient()
  let clock = 0
  const tap = watchFight(bot, 'Viewer', () => { clock += 50; return clock })
  bot.emit('physicsTick')
  bot.emit('entityDead', bot.players.Viewer.entity)
  bot.emit('entityCriticalEffect', bot.entity)
  assert.equal(tap.crits, 0)
  assert.equal(tap.closed, true)
})

test('stats: the packets and events it reads exist in this game version', () => {
  const types = require('minecraft-data')('1.21.11').protocol.play.toClient.types
  const fields = name => JSON.stringify(types[name])
  for (const field of ['entityId', 'sourceCauseId', 'sourceDirectId']) assert.ok(fields('packet_damage_event').includes(`"${field}"`), field)
  for (const field of ['cooldownGroup', 'cooldownTicks']) assert.ok(fields('packet_set_cooldown').includes(`"${field}"`), field)
  const entities = fs.readFileSync(require.resolve('mineflayer/lib/plugins/entities.js'), 'utf8')
  assert.match(entities, /entityCriticalEffect/)
})

function serverFake (replies) {
  const sent = []
  return {
    sent,
    send: async command => {
      sent.push(command)
      for (const [pattern, reply] of replies) if (pattern.test(command)) return typeof reply === 'function' ? reply() : reply
      return ''
    }
  }
}

function matchRig (replies) {
  const rcon = serverFake(replies)
  const settings = { ...loadSettings({ DEMO_PLAYER: 'Viewer' }, CONFIG), stage: STAGE }
  const c = new MatchController({ settings, rcon, agents: {}, spawnDuel: () => null, hostile: [] })
  c.stage = STAGE
  c.tally = new MatchTally()
  const child = new EventEmitter()
  let wentOff = 0
  child.go = () => { wentOff++ }
  child.stats = async () => tapOf()
  c.watchFight(child)
  return { c, rcon, child, went: () => wentOff }
}

test('match: go still reaches the fighter, and the start health is read then', async () => {
  const { c, rcon, child, went } = matchRig([[/data get entity \w+ Health/, 'X has the following entity data: 20.0f']])
  assert.equal(rcon.sent.length, 0)
  child.go()
  assert.equal(went(), 1)
  assert.deepEqual(await c.fightStart, [20, 20])
})

test('match: a fight the player won counts his health left and all of the fighter', async () => {
  const { c, child } = matchRig([
    [/data get entity Viewer Health/, () => (c0.done ? 'V has the following entity data: 12.5f' : 'V has the following entity data: 20.0f')],
    [/data get entity FNNs Health/, 'F has the following entity data: 20.0f'],
    [/scoreboard players get Viewer/, 'Viewer has 1 [demo_deaths]'],
    [/scoreboard players get FNNs/, 'FNNs has 3 [demo_deaths]']
  ])
  const c0 = { done: false }
  child.go()
  await c.fightStart
  c0.done = true
  await c.noteFight({ child, p: 1, f: 2 }, 'player')
  const [f] = c.tally.fights
  assert.deepEqual([f.outcome, f.dealt, f.taken, f.hits], ['player', 20, 7.5, 5])
})

test('match: when both die in the same second, neither respawned body counts as full health', async () => {
  const { c, child } = matchRig([
    [/data get entity \w+ Health/, 'X has the following entity data: 20.0f'],
    [/scoreboard players get Viewer/, 'Viewer has 2 [demo_deaths]'],
    [/scoreboard players get FNNs/, 'FNNs has 3 [demo_deaths]']
  ])
  child.go()
  await c.noteFight({ child, p: 1, f: 2 }, 'fighter')
  assert.deepEqual([c.tally.fights[0].dealt, c.tally.fights[0].taken], [20, 20])
})

test('match: a failed console read leaves the number out', async () => {
  const { c, child } = matchRig([
    [/data get entity \w+ Health/, 'X has the following entity data: 20.0f'],
    [/scoreboard players get Viewer/, 'Viewer has 1 [demo_deaths]'],
    [/scoreboard players get FNNs/, '']
  ])
  child.go()
  await c.noteFight({ child, p: 1, f: 2 }, 'fighter')
  assert.deepEqual([c.tally.fights[0].dealt, c.tally.fights[0].taken], [null, 20])
})

test('match: a fight that never started, crashed or was stopped is not counted', async () => {
  const { c, child } = matchRig([[/data get entity \w+ Health/, 'X has the following entity data: 20.0f']])
  await c.noteFight({ child, p: 0, f: 0 }, 'player')
  child.go()
  await c.noteFight({ child, p: 0, f: 0 }, 'crashed')
  await c.noteFight({ child, p: 0, f: 0 }, 'stopped')
  assert.equal(c.tally.fights.length, 0)
})

test('match: the deaths objective it reads is the one the fight keeps', () => {
  assert.equal(scene.DEATHS, 'demo_deaths')
})
