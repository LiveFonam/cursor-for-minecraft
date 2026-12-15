// The walkthrough hands the player to the 1v1 server and back with the game's transfer command.
const test = require('node:test')
const assert = require('node:assert/strict')
const { EventEmitter } = require('events')
const { loadSettings, parseAddress } = require('../settings')
const { parseFightWords, parseBackWords, HELP_LINES } = require('../words')
const { DemoController } = require('../controller')
const scene = require('../scene')
const match = require('../one_v_one')

const CONFIG = { host: '127.0.0.1', port: 25566, version: '1.21.11', owner: null, bots: ['Agent1'], fighter_run: 'weights/fighter' }
const STAGE = { x: 10, y: -60, z: 20 }
const TO_FIGHT = 'transfer localhost 25587 Viewer'

function fakeChild () {
  const c = new EventEmitter()
  c.go = () => {}
  c.stop = () => {}
  return c
}

function rig (env = {}) {
  const sent = []
  const rcon = { send: async c => { sent.push(c); return '' } }
  let id = 0
  const timeouts = new Map()
  const timers = {
    setInterval: () => ++id,
    clearInterval: () => {},
    setTimeout: (fn, ms) => { timeouts.set(++id, ms); return id },
    clearTimeout: i => timeouts.delete(i),
    now: () => 0
  }
  const bot = { entity: { position: { x: 15.5, y: -60, z: 23.5 } }, health: 20 }
  const agents = { stops: 0, tasks: [], agentBot: () => bot, stopAgent: async () => { agents.stops++ }, runTask: async t => { agents.tasks.push(t) }, forgetChest: () => {} }
  const duels = []
  const child = fakeChild()
  const settings = { ...loadSettings({ DEMO_PLAYER: 'Viewer', ...env }, CONFIG), stage: STAGE }
  const c = new DemoController({ settings, rcon, agents, spawnDuel: o => { duels.push(o); return child }, timers, sleep: async () => {}, log: () => {} })
  const at = text => sent.findIndex(s => s.includes(text))
  return { c, sent, agents, duels, child, timeouts, at }
}

test('settings: DEMO_FIGHT_SERVER is host:port, unset by default, and anything else is refused', () => {
  assert.equal(loadSettings({ DEMO_PLAYER: 'Viewer' }, CONFIG).fightServer, null)
  assert.equal(loadSettings({ DEMO_PLAYER: 'Viewer', DEMO_FIGHT_SERVER: '' }, CONFIG).fightServer, null)
  assert.deepEqual(loadSettings({ DEMO_PLAYER: 'Viewer', DEMO_FIGHT_SERVER: 'localhost:25587' }, CONFIG).fightServer, { host: 'localhost', port: 25587 })
  assert.deepEqual(parseAddress('X', '127.0.0.1:1'), { host: '127.0.0.1', port: 1 })
  assert.deepEqual(parseAddress('X', 'fight-box.example.net:65535'), { host: 'fight-box.example.net', port: 65535 })
  for (const bad of ['localhost', 'localhost:', ':25587', 'localhost:0', 'localhost:65536', 'localhost:25587:1', 'local host:25587',
    'localhost:abc', 'localhost:+25587', 'http://localhost:25587', '[::1]:25587', '-x:25587', 'a..b:25587', 'x.:25587', 'host;stop:25587']) {
    assert.throws(() => loadSettings({ DEMO_PLAYER: 'Viewer', DEMO_FIGHT_SERVER: bad }, CONFIG), /DEMO_FIGHT_SERVER must be host:port/, bad)
  }
})

test('transfer: the hostname, then the port, then the player', () => {
  assert.equal(scene.transferCommand({ host: 'localhost', port: 25587 }, 'Viewer'), TO_FIGHT)
  assert.equal(scene.transferCommand({ host: '127.0.0.1', port: 25586 }, 'Viewer'), 'transfer 127.0.0.1 25586 Viewer')
})

test('controller: without DEMO_FIGHT_SERVER, !1v1 stays in this world and sends nobody anywhere', async () => {
  const r = rig()
  await r.c.handle('!1v1', 'Viewer')
  assert.ok(!r.sent.some(s => s.startsWith('transfer')))
  assert.ok(!r.sent.some(s => s.startsWith('tp ')))
})

test('controller: with DEMO_FIGHT_SERVER, !1v1 ends the task, puts him on his feet at the base, says so and sends him over', async () => {
  const r = rig({ DEMO_FIGHT_SERVER: 'localhost:25587' })
  await r.c.taskStarted('iron_pickaxe')
  await r.c.handle('!pov', 'Viewer')
  assert.equal(r.c.following, true)
  assert.ok(r.timeouts.size > 0)
  r.sent.length = 0
  await r.c.handle('!1v1', 'Viewer')
  assert.equal(r.duels.length, 0)
  assert.equal(r.c.state, 'idle')
  assert.equal(r.c.following, false)
  assert.equal(r.timeouts.size, 0)
  assert.ok(r.agents.stops >= 1)
  const moved = r.at(TO_FIGHT)
  assert.ok(moved > 0)
  assert.equal(r.sent.filter(s => s.startsWith('transfer')).length, 1)
  assert.ok(r.at(scene.REMOVE_BODY) < r.at('gamemode survival Viewer'))
  assert.ok(r.at('gamemode survival Viewer') < r.at('gamemode creative Viewer'))
  assert.ok(r.at('gamemode creative Viewer') < moved)
  assert.ok(r.at('effect clear Viewer') < moved)
  assert.ok(r.at('tellraw Viewer') < moved)
})

test('controller: plain words ask for the fight only when a fight server is set', async () => {
  const on = rig({ DEMO_FIGHT_SERVER: 'localhost:25587' })
  await on.c.handle("let's fight", 'Viewer')
  assert.ok(on.sent.includes(TO_FIGHT))
  assert.deepEqual(on.agents.tasks, [])
  const off = rig()
  await off.c.handle("let's fight", 'Viewer')
  assert.ok(!off.sent.some(s => s.startsWith('transfer')))
  assert.deepEqual(off.agents.tasks, ["let's fight"])
})

test('words: plain words for the fight and for the way back', () => {
  for (const yes of ["let's fight", 'lets fight', 'Let\'s 1v1!', '1v1 me', 'fight me', 'Fight me!', 'take me to the fight',
    'take me to the 1v1', 'ok let\'s fight now', 'please take me to the fight server']) {
    assert.deepEqual(parseFightWords(yes), { name: 'duel' }, yes)
  }
  for (const no of ['fight the zombie', 'make me a sword to fight with', '!1v1', 'get me iron', '', "let's go mining", 'back to the base']) {
    assert.equal(parseFightWords(no), null, no)
  }
  for (const yes of ['!back', '!BACK', 'back to the base', 'Back to the base please', 'take me back', 'back', 'go back',
    'send me back to the base', 'take me back to base']) {
    assert.deepEqual(parseBackWords(yes), { name: 'back' }, yes)
  }
  for (const no of ['go', 'back off', '!backpack', '!back now', 'fight me', 'come back here', 'my back hurts']) {
    assert.equal(parseBackWords(no), null, no)
  }
  assert.ok(HELP_LINES.some(l => l.includes('!1v1') && l.includes('fight me')))
  assert.ok(HELP_LINES.some(l => l.includes('!back')))
})

test('one v one: the server accepts transfers, and ONE_V_ONE_RETURN is host:port', () => {
  const text = match.serverProperties({ gamePort: 25570, consolePort: 25571, password: 'x' })
  assert.match(text, /^accepts-transfers=true$/m)
  assert.equal(match.serverOptions({}).returnTo, null)
  assert.deepEqual(match.serverOptions({ ONE_V_ONE_RETURN: 'localhost:25586' }).returnTo, { host: 'localhost', port: 25586 })
  assert.throws(() => match.serverOptions({ ONE_V_ONE_RETURN: 'localhost' }), /ONE_V_ONE_RETURN must be host:port/)
})

test('one v one: a fight server never sends its own player on, even with DEMO_FIGHT_SERVER set', () => {
  const s = match.matchSettings({ DEMO_PLAYER: 'Viewer', DEMO_FIGHT_SERVER: 'localhost:25587' }, { gamePort: 25570, consolePort: 25571 }, CONFIG)
  assert.equal(s.fightServer, null)
  assert.deepEqual(s.stage, match.STAGE)
})

test('one v one: !back is refused in the middle of a match, and sends him back after', async () => {
  const sent = []
  const s = { ...loadSettings({ DEMO_PLAYER: 'Viewer' }, CONFIG), stage: match.STAGE }
  const c = new match.MatchController({ settings: s, rcon: { send: async x => { sent.push(x); return '' } }, agents: {}, spawnDuel: () => null, hostile: [] })
  assert.equal(await c.goBack(), false)
  assert.ok(!sent.some(x => x.startsWith('transfer')))
  c.returnTo = { host: 'localhost', port: 25586 }
  c.matchOn = true
  assert.equal(await c.goBack(), false)
  c.matchOn = false
  c.duelRun = { child: fakeChild() }
  assert.equal(await c.goBack(), false)
  assert.ok(!sent.some(x => x.startsWith('transfer')))
  assert.ok(sent.some(x => x.startsWith('tellraw Viewer') && /fight/i.test(x)))
  c.duelRun = null
  assert.equal(await c.goBack(), true)
  assert.equal(sent[sent.length - 1], 'transfer localhost 25586 Viewer')
})

test('one v one: the player\'s chat is read from the server log, go and !back alike', () => {
  const log = [
    '[12:00:01 INFO]: <Viewer> go',
    '[12:00:02 INFO]: [Not Secure] <Viewer> back to the base',
    '[12:00:03 INFO]: <Other> !back',
    '[12:00:04 INFO]: Viewer joined the game'
  ].join('\n')
  assert.deepEqual(match.playerLines(log, 'Viewer'), ['go', 'back to the base'])
  assert.deepEqual(match.asked(['GO ']), { go: true, back: false })
  assert.deepEqual(match.asked(['hi', '!back']), { go: false, back: true })
  assert.deepEqual(match.asked(['going']), { go: false, back: false })
})
