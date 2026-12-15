// The stance and the owner's small commands, on fake entities and the fake world (test/mockbot.js), no server needed.
const test = require('node:test')
const assert = require('node:assert/strict')
const EventEmitter = require('node:events')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { Vec3 } = require('vec3')
const mineflayer = require('mineflayer')
const { makeBot } = require('./mockbot')
const { Friends, guardAttacks } = require('../targets')
const { Stance, REMEMBER_MS, stanceFromWords } = require('../stance')
const { COMMANDS, parseMessage, formatCommand, helpText, itemsNamed, bagLine } = require('../commands')
const { systemPrompt } = require('../translator')
const { Agents, Homes } = require('../agents')

const BOTS = ['Agent1']
const CENTER = { x: 0, y: 64, z: 0 }
let nextId = 100

const at = (x, z = 0) => new Vec3(x, 64, z)
const player = (username, x, z = 0, extra = {}) => ({ id: nextId++, type: 'player', username, name: 'player', position: at(x, z), height: 1.8, ...extra })
const mob = (name, x, z = 0) => ({ id: nextId++, type: 'hostile', name, position: at(x, z), height: 1.95, metadata: { 9: 20 } })
const world = (...list) => Object.fromEntries(list.map(e => [e.id, e]))

function stanceWith (mode = 'defend') {
  const clock = { t: 1000 }
  const friends = new Friends('Owner', ['Agent1'], ['Pal'])
  const s = new Stance(friends, { now: () => clock.t })
  s.set(mode)
  return { s, friends, clock }
}

// ---------- what each stance picks ----------

test('kill picks every non-friend player and hostile mob in 16 blocks, nearest first, and no friend', () => {
  const { s } = stanceWith('kill')
  const owner = player('Owner', 1)
  const stranger = player('Steve', 9)
  const zombie = mob('zombie', 5)
  assert.equal(s.pick(world(owner, stranger, zombie), CENTER), zombie)
  assert.equal(s.pick(world(owner, stranger), CENTER), stranger)
  assert.equal(s.pick(world(owner, player('Far', 17)), CENTER), null, 'outside the radius')
  assert.equal(s.pick(world(owner, { id: nextId++, type: 'animal', name: 'cow', position: at(2) }), CENTER), null, 'never an animal')
})

test('defend picks only what attacked the owner', () => {
  const { s } = stanceWith('defend')
  const owner = player('Owner', 0)
  const zombie = mob('zombie', 3)
  const steve = player('Steve', 4)
  const all = world(owner, zombie, steve)
  assert.equal(s.pick(all, CENTER), null, 'nothing has attacked yet')
  assert.equal(s.noteHurt(owner, all), zombie)
  assert.equal(s.pick(all, CENTER), zombie)
})

test('defendall answers a hit on any player, and counts a hostile mob within 6 blocks of any player', () => {
  const { s } = stanceWith('defendall')
  const other = player('Bystander', 10)
  const hitter = player('Steve', 12)
  const calm = world(other, hitter)
  assert.equal(s.pick(calm, CENTER), null)
  assert.equal(s.noteHurt(other, calm), hitter)
  assert.equal(s.pick(calm, CENTER), hitter)

  const b = stanceWith('defendall').s
  const near = mob('zombie', 14)
  assert.equal(b.pick(world(player('Bystander', 10), near), CENTER), near, '4 blocks from a player')
  assert.equal(b.pick(world(player('Bystander', 2), mob('zombie', 14)), CENTER), null, '12 blocks from any player')
})

test('mobs hunts hostile mobs and stays passive to players even when hit', () => {
  const { s } = stanceWith('mobs')
  const me = player('Agent1', 0)
  const steve = player('Steve', 2)
  assert.equal(s.noteHurt(me, world(me, steve)), null, 'its own hit is not tracked here')
  assert.equal(s.pick(world(me, steve), CENTER, me), null)
  const zombie = mob('zombie', 8)
  assert.equal(s.pick(world(me, steve, zombie), CENTER, me), zombie)
  assert.equal(s.fightsPlayers, false)
  assert.equal(s.fightsMobs, true)
})

test('passive picks nothing and tracks nothing', () => {
  const { s } = stanceWith('passive')
  const owner = player('Owner', 0)
  const zombie = mob('zombie', 2)
  assert.equal(s.noteHurt(owner, world(owner, zombie)), null)
  assert.equal(s.pick(world(owner, zombie), CENTER), null)
  assert.equal(s.fightsMobs, false)
  assert.equal(s.fightsPlayers, false)
})

test('bosses are never picked, in any stance, even after they hit the owner', () => {
  for (const name of ['warden', 'wither', 'ender_dragon', 'elder_guardian']) {
    for (const mode of ['kill', 'defend', 'defendall', 'mobs']) {
      const { s } = stanceWith(mode)
      const owner = player('Owner', 0)
      const boss = mob(name, 2)
      s.noteHurt(owner, world(owner, boss), boss)
      assert.equal(s.pick(world(owner, boss), CENTER), null, `${mode} ${name}`)
    }
  }
})

test('it keeps the current target while valid, and canTake rules one out', () => {
  const { s } = stanceWith('kill')
  const far = mob('zombie', 10)
  const near = mob('skeleton', 3)
  assert.equal(s.pick(world(far, near), CENTER, null, far), far, 'keeps the one it is on')
  assert.equal(s.pick(world(near), CENTER, null, far), near, 'gone: the next one')
  const creeper = mob('creeper', 2)
  assert.equal(s.pick(world(creeper, far), CENTER, null, null, e => e.name !== 'creeper'), far)
})

test('a new stance forgets the attackers of the old one', () => {
  const { s } = stanceWith('defend')
  const owner = player('Owner', 0)
  const steve = player('Steve', 2)
  s.noteHurt(owner, world(owner, steve))
  s.set('passive')
  s.set('defend')
  assert.equal(s.pick(world(owner, steve), CENTER), null)
})

// ---------- blame ----------

test('blame: the game\'s own source first, a friend or a bystander is never blamed for it', () => {
  const { s } = stanceWith('defend')
  const owner = player('Owner', 0)
  const bystander = player('Bystander', 1)
  const archer = player('Archer', 20)
  const all = world(owner, bystander, archer)
  assert.equal(s.noteHurt(owner, all, archer), archer)
  assert.equal(s.attackers.has(bystander.id), false)
  const pal = player('Pal', 1)
  const b = stanceWith('defend').s
  assert.equal(b.noteHurt(owner, world(owner, pal), pal), null, 'a friend is no attacker')
})

test('blame with no source: nearest enemy within 5, else the nearest player with a bow within 24', () => {
  const { s } = stanceWith('defend')
  const owner = player('Owner', 0)
  const near = mob('zombie', 3)
  const nearer = player('Steve', 2)
  assert.equal(s.noteHurt(owner, world(owner, near, nearer)), nearer)

  const b = stanceWith('defend').s
  const unarmed = player('Walker', 8)
  const bow = player('Archer', 20, 0, { heldItem: { name: 'bow' } })
  const farBow = player('TooFar', 25, 0, { heldItem: { name: 'crossbow' } })
  assert.equal(b.noteHurt(owner, world(owner, unarmed, bow, farBow)), bow)
  assert.equal(b.pick(world(owner, unarmed, bow), CENTER), bow, 'an archer past 16 blocks is still answered')

  const c = stanceWith('defend').s
  assert.equal(c.noteHurt(owner, world(owner, unarmed)), null)
  const off = player('Offhand', 10, 0, { equipment: [null, { name: 'crossbow' }] })
  assert.equal(c.noteHurt(owner, world(owner, off)), off, 'a crossbow in the offhand counts')
})

test('an attacker is remembered for 20 s', () => {
  const { s, clock } = stanceWith('defend')
  const owner = player('Owner', 0)
  const steve = player('Steve', 3)
  const all = world(owner, steve)
  s.noteHurt(owner, all)
  clock.t += REMEMBER_MS - 1
  assert.equal(s.pick(all, CENTER), steve)
  clock.t += 1
  assert.equal(s.pick(all, CENTER), null)
})

test('defend ignores a hit on someone it does not protect', () => {
  const { s } = stanceWith('defend')
  const other = player('Bystander', 0)
  assert.equal(s.noteHurt(other, world(other, player('Steve', 1))), null)
})

// ---------- spare and escort ----------

test('spare puts a player on the friend list and unspare takes them off', () => {
  const { s, friends } = stanceWith('kill')
  const steve = player('Steve', 3)
  assert.equal(s.pick(world(steve), CENTER), steve)
  assert.equal(s.spare('steve'), 'spared')
  assert.equal(friends.has('Steve'), true)
  assert.equal(s.pick(world(steve), CENTER), null)
  assert.deepEqual(s.sparedNames(), ['steve'])
  assert.equal(s.spare('Steve'), 'already')
  assert.equal(s.unspare('STEVE'), 'removed')
  assert.equal(friends.has('Steve'), false)
  assert.equal(s.pick(world(steve), CENTER), steve)
  assert.equal(s.unspare('Steve'), 'not')
})

test('the owner, a bot and a configured friend can never be removed', () => {
  const { s, friends } = stanceWith()
  for (const name of ['Owner', 'owner', 'Agent1', 'Pal']) {
    assert.equal(s.unspare(name), 'fixed', name)
    assert.equal(friends.remove(name), false, name)
    assert.equal(friends.has(name), true, name)
  }
  assert.equal(s.spare('Owner'), 'already')
  assert.equal(s.unspare('Owner'), 'fixed', 'a spare that did nothing gives no way to remove them')
  assert.equal(friends.has('Owner'), true)
})

test('the swing guard stops a hit on a spared player', () => {
  const { s, friends } = stanceWith('kill')
  const { bot } = makeBot({ groundY: 63 })
  const hits = []
  bot.attack = t => hits.push(t.username)
  guardAttacks(bot, friends)
  const steve = player('Steve', 2.5)
  bot.entities[steve.id] = steve
  bot.attack(steve)
  assert.deepEqual(hits, ['Steve'])
  s.spare('Steve')
  bot.attack(steve)
  assert.deepEqual(hits, ['Steve'], 'the spared player was not hit')
})

test('an escorted player is never a target, and goes back to normal when the escort ends', () => {
  const { s, friends } = stanceWith('kill')
  const steve = player('Steve', 3)
  s.escort('Agent1', 'Steve')
  assert.equal(s.escortOf('Agent1'), 'Steve')
  assert.equal(s.pick(world(steve), CENTER), null)
  assert.equal(s.unspare('Steve'), 'escorted', 'unspare cannot strip an escort')
  assert.equal(friends.has('Steve'), true)
  s.endEscort('Agent1')
  assert.equal(friends.has('Steve'), false)
  assert.equal(s.pick(world(steve), CENTER), steve)
})

test('an escort of a spared player or the owner leaves them on the list after', () => {
  const { s, friends } = stanceWith()
  s.spare('Steve')
  s.escort('Agent1', 'Steve')
  s.endEscort('Agent1')
  assert.equal(friends.has('Steve'), true, 'still spared')
  s.escort('Agent1', 'Owner')
  s.endEscort('Agent1')
  assert.equal(friends.has('Owner'), true)
  s.escort('Agent1', 'Guest')
  s.spare('Guest')
  s.endEscort('Agent1')
  assert.equal(friends.has('Guest'), true, 'spared during the escort')
  assert.equal(s.unspare('Guest'), 'removed')
  assert.equal(friends.has('Guest'), false)
})

test('whatever hits the escorted player is answered, in every stance but passive', () => {
  for (const [mode, wanted] of [['defend', true], ['kill', true], ['defendall', true], ['mobs', true], ['passive', false]]) {
    const { s } = stanceWith(mode)
    s.escort('Agent1', 'Steve')
    const steve = player('Steve', 0)
    const zombie = mob('zombie', 3)
    assert.equal(s.noteHurt(steve, world(steve, zombie)) === zombie, wanted, mode)
  }
})

// ---------- parsing ----------

const parsed = line => parseMessage(line, BOTS)

test('the stance commands parse', () => {
  assert.deepEqual(parsed('!stance').command, { name: 'stance', args: {} })
  for (const w of ['kill', 'defend', 'defendall', 'mobs', 'passive']) assert.equal(parsed(`!stance ${w}`).command.args.stance, w)
  assert.equal(parsed('!stance defend all').command.args.stance, 'defendall')
  assert.equal(parsed('!stance Peaceful').command.args.stance, 'passive')
  assert.equal(parsed('!stance monsters').command.args.stance, 'mobs')
  assert.equal(parsed('!stance constructor').type, 'error')
  assert.equal(parsed('!stance nope').type, 'error')
  assert.equal(stanceFromWords(['toString']), null)
  assert.deepEqual(parsed('!spare Steve').command, { name: 'spare', args: { player: 'Steve' } })
  assert.deepEqual(parsed('!spare').command, { name: 'spare', args: {} })
  assert.deepEqual(parsed('!unspare Steve').command, { name: 'unspare', args: { player: 'Steve' } })
  assert.equal(parsed('!spare two names').type, 'error')
  assert.deepEqual(parsed('!nightvision').command.args, {})
  assert.deepEqual(parsed('!nightvision on').command.args, { on: true })
  assert.deepEqual(parsed('!nightvision OFF').command.args, { on: false })
  assert.equal(parsed('!nightvision maybe').type, 'error')
  assert.deepEqual(parsed('!haste on').command, { name: 'haste', args: { on: true } })
})

test('the other new commands parse, and bad words are errors', () => {
  assert.deepEqual(parsed('!giveme iron pickaxe 2').command.args, { item: 'iron_pickaxe', count: 2 })
  assert.deepEqual(parsed('!giveme torch').command.args, { item: 'torch', count: null })
  assert.equal(parsed('!giveme').type, 'error')
  assert.deepEqual(parsed('!escort Steve').command.args, { player: 'Steve' })
  assert.deepEqual(parsed('!escort off').command.args, { off: true })
  assert.equal(parsed('!escort').type, 'error')
  assert.deepEqual(parsed('!goto 100 64 -20').command.args, { x: 100, y: 64, z: -20 })
  for (const bad of ['!goto 1 2', '!goto a b c', '!goto 1 2 99999999']) assert.equal(parsed(bad).type, 'error', bad)
  assert.deepEqual(parsed('!sethome').command, { name: 'sethome', args: {} })
  assert.deepEqual(parsed('!home').command, { name: 'home', args: {} })
  assert.equal(parsed('!home now').type, 'error')
  assert.equal(parsed('!patrol').command.args.radius, 16)
  assert.equal(parsed('!patrol 30').command.args.radius, 30)
  assert.equal(parsed('!patrol wide').type, 'error')
  assert.deepEqual(parsed('!retreat 6').command.args, { health: 6 })
  assert.deepEqual(parsed('!retreat off').command.args, { health: null })
  for (const bad of ['!retreat', '!retreat 0', '!retreat 20', '!retreat low']) assert.equal(parsed(bad).type, 'error', bad)
  assert.deepEqual(parsed('!bag').command, { name: 'bag', args: {} })
  assert.deepEqual(parsed('!equip iron chestplate').command.args, { item: 'iron_chestplate' })
  assert.equal(parsed('!equip sword 2').type, 'error')
  assert.deepEqual(parsed('!drop dirt 5').command.args, { item: 'dirt', count: 5 })
  assert.deepEqual(parsed('!store').command.args, { item: null })
  assert.deepEqual(parsed('!store cobblestone').command.args, { item: 'cobblestone' })
  assert.deepEqual(parsed('!take bread 3').command.args, { item: 'bread', count: 3 })
  assert.equal(parsed('!light').command.args.radius, 8)
  assert.equal(parsed('!light 12').command.args.radius, 12)
})

test('every new command goes back to the same words', () => {
  for (const line of ['!stance mobs', '!stance', '!spare Steve', '!unspare Steve', '!nightvision on', '!haste off', '!giveme torch 3', '!escort Steve', '!escort off',
    '!goto 1 2 3', '!sethome', '!home', '!patrol', '!patrol 30', '!retreat 6', '!retreat off', '!bag', '!equip shield', '!drop dirt', '!store', '!store dirt', '!take bread 2', '!light', '!light 12']) {
    assert.equal(formatCommand('all', parsed(line).command), line)
  }
})

test('every usage and both help pages fit one chat line, and the translator sees the new commands', () => {
  const pages = `${helpText()} ${helpText('more')}`
  assert.ok(helpText().length <= 250, `${helpText().length}`)
  assert.ok(helpText('more').length <= 250, `${helpText('more').length}`)
  for (const [name, usage] of Object.entries(COMMANDS)) {
    assert.ok(usage.startsWith(`!${name}`), name)
    assert.ok(helpText(name).length <= 250, `${name}: ${helpText(name).length}`)
    assert.match(pages, new RegExp(`!${name}\\b`), name)
  }
  assert.deepEqual(parsed('!help more').command, { name: 'help', args: { topic: 'more' } })
  const prompt = systemPrompt(BOTS, [])
  for (const line of ['"only fight mobs" {"command": "!stance mobs"}', '"don\'t attack anyone" {"command": "!stance passive"}', '"protect everyone" {"command": "!stance defendall"}',
    '"don\'t hurt Steve" {"command": "!spare Steve"}', '"give yourself night vision" {"command": "!nightvision on"}']) assert.ok(prompt.includes(line), line)
  for (const m of prompt.matchAll(/\{"command": "(![^"]+)"\}/g)) assert.equal(parsed(m[1]).type, 'command', m[1])
})

test('a word finds the right stacks, and the bag fits one chat line', () => {
  const items = [{ name: 'iron_pickaxe', count: 1 }, { name: 'torch', count: 5 }, { name: 'torch', count: 3 }, { name: 'cooked_beef', count: 2 }]
  assert.equal(itemsNamed(items, 'torches').length, 0, 'not an English plural parser')
  assert.equal(itemsNamed(items, 'torch').length, 2)
  assert.equal(itemsNamed(items, 'pickaxe')[0].name, 'iron_pickaxe')
  assert.equal(itemsNamed(items, 'beef')[0].name, 'cooked_beef')
  assert.equal(itemsNamed(items, 'diamond').length, 0)
  assert.equal(bagLine(items), 'I carry 8 torch, 2 cooked beef, 1 iron pickaxe')
  assert.equal(bagLine([]), 'My bag is empty')
  const many = Array.from({ length: 36 }, (_, i) => ({ name: `some_long_item_name_number_${i}`, count: 1 }))
  const line = bagLine(many)
  assert.ok(line.length <= 250, `${line.length}`)
  assert.match(line, /and \d+ more$/)
})

// ---------- the agents on the fake world ----------

let crewNo = 0
function crew ({ pos = null } = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), `stance-${process.pid}-${crewNo++}-`))
  const agents = new Agents({ names: ['Agent1'], owner: 'Owner', run: 'weights/fighter', translator: false, builds: path.join(dir, 'agents-builds.json') })
  const { bot, world: blocks } = makeBot({ groundY: 63, ...(pos ? { pos } : {}) })
  bot._client = new EventEmitter()
  agents.setupBot(bot)
  const ctx = agents.ctxs.get('Agent1')
  agents.noDigMoves = agents.digMoves = agents.buildMoves = () => ({})
  let kits = 0
  agents.ensureKit = async () => { kits++ }
  const fights = { player: [], mob: [], stopPlayer: 0, stopMob: 0 }
  bot.agentsFight = { start: t => { fights.player.push(t.id); return new Promise(() => {}) }, stop: () => { fights.stopPlayer++ } }
  bot.agentsMobFight = { start: (t, o) => { fights.mob.push({ id: t.id, useNet: o.useNet }); return new Promise(() => {}) }, stop: () => { fights.stopMob++ } }
  const tick = () => { ctx.danger.update(); ctx.manager.tick() }
  const addOwner = (x = 3) => {
    const e = { id: 50, type: 'player', username: 'Owner', position: bot.entity.position.offset(x, 0, 0), height: 1.8 }
    bot.players.Owner = { username: 'Owner', entity: e }
    bot.entities[e.id] = e
    return e
  }
  const add = e => { e.position = bot.entity.position.plus(e.position.minus(at(0))); bot.entities[e.id] = e; return e }
  // a line from the owner, then ticks until the errand it started has ended
  const say = async line => {
    await agents.onOwnerMessage(line)
    const m = ctx.manager.get('errand')
    for (let i = 0; i < 400 && m.on; i++) {
      tick()
      await new Promise(resolve => setImmediate(resolve))
    }
    assert.equal(m.on, false, `${line} did not end: ${bot.chats.join(' | ')}`)
  }
  return { agents, bot, blocks, ctx, m: ctx.manager, tick, addOwner, add, fights, say, kits: () => kits, dir }
}

test('the mode order: stance after defend, errand after come, escort and patrol around follow', () => {
  const { m } = crew()
  assert.deepEqual(m.modes.map(x => x.name).filter(n => n !== 'goalstep'),
    ['escape', 'kill', 'retreat', 'avoid', 'guard', 'mobfight', 'defend', 'stance', 'findfood', 'eat', 'give', 'come', 'errand', 'resupply', 'craft', 'torches', 'gather', 'build', 'mine', 'explore', 'farm', 'escort', 'follow', 'patrol', 'guardpost', 'idle'])
})

test('a fight routes by target: a mob to the mob fighter, a player to the trained fighter, the other one stopped', async () => {
  const { agents, bot, m, fights, add, kits } = crew()
  agents.stance.set('kill')
  const mode = m.get('stance')
  const zombie = add(mob('zombie', 10))
  assert.ok(mode.wants())
  mode.enter()
  mode.update()
  assert.deepEqual(fights.mob.map(f => f.id), [zombie.id])
  assert.equal(fights.player.length, 0)
  assert.equal(kits(), 0, 'no kit for a mob')
  delete bot.entities[zombie.id]
  const steve = add(player('Steve', 9))
  assert.ok(mode.wants())
  mode.update()
  assert.equal(kits(), 1, 'the kit for a player')
  assert.equal(fights.player.length, 0, 'it waits for the kit')
  await new Promise(resolve => setImmediate(resolve))
  const stopped = fights.stopMob
  mode.update()
  assert.deepEqual(fights.player, [steve.id])
  assert.equal(fights.stopMob, stopped + 1, 'the mob fighter is stopped on the change')
  const before = { p: fights.stopPlayer, m: fights.stopMob }
  mode.exit()
  assert.deepEqual({ p: fights.stopPlayer, m: fights.stopMob }, { p: before.p + 1, m: before.m + 1 }, 'exit stops both')
})

test('!guard and !kill route a mob to the mob fighter too, and a bare bot hits a creeper without the network', async () => {
  const { m, fights, add } = crew()
  const guard = m.get('guard')
  m.setOn('guard', { radius: 16 })
  const creeper = add(mob('creeper', 5))
  assert.ok(guard.wants())
  guard.enter()
  await new Promise(resolve => setImmediate(resolve))
  guard.update()
  assert.deepEqual(fights.mob, [{ id: creeper.id, useNet: false }])
  assert.equal(fights.player.length, 0)
})

test('an explicit !kill still works in passive', async () => {
  const { agents, m, tick, add, fights } = crew()
  agents.stance.set('passive')
  const zombie = add(mob('zombie', 10))
  await agents.onOwnerMessage('!kill 30')
  tick()
  await new Promise(resolve => setImmediate(resolve))
  tick()
  assert.equal(m.active?.name, 'kill')
  assert.equal(fights.mob.at(-1).id, zombie.id)
})

test('the stance gates the always-on fights, and a passive bot keeps away from a creeper handed to the fighter', () => {
  const { agents, ctx, m, add } = crew()
  const zombie = add(mob('zombie', 2))
  const steve = add(player('Steve', 3))
  ctx.danger.report.fight = { entity: zombie, name: 'zombie' }
  assert.equal(m.get('mobfight').wants(), true)
  agents.stance.set('passive')
  assert.equal(m.get('mobfight').wants(), false)
  ctx.danger.report.fight = { entity: steve, name: 'Steve' }
  assert.equal(m.get('defend').wants(), false)
  agents.stance.set('mobs')
  assert.equal(m.get('defend').wants(), false, 'mobs never answers a player')
  agents.stance.set('defend')
  assert.equal(m.get('defend').wants(), true)
  agents.stance.set('passive')
  const creeper = add(mob('creeper', 2))
  ctx.danger.report.avoid = null
  ctx.danger.report.fight = { entity: creeper, name: 'creeper' }
  assert.equal(m.get('mobfight').wants(), false)
  assert.equal(m.get('avoid').wants(), true)
  assert.equal(m.get('avoid').creeper, creeper)
})

test('retreat and avoid outrank the stance, and a food emergency pauses it', () => {
  const { agents, ctx, m, add } = crew()
  agents.stance.set('kill')
  add(mob('zombie', 10))
  const order = n => m.modes.indexOf(m.get(n))
  assert.ok(order('retreat') < order('stance'))
  assert.ok(order('avoid') < order('stance'))
  assert.equal(m.get('stance').wants(), true)
  ctx.findFood.urgent = () => true
  assert.equal(m.get('stance').wants(), false)
})

test('!stop holds the stance for a moment instead of going straight back to the fight', async () => {
  const { agents, ctx, m, add } = crew()
  agents.stance.set('kill')
  add(mob('zombie', 10))
  assert.equal(m.get('stance').wants(), true)
  await agents.onOwnerMessage('!stop')
  assert.equal(m.get('stance').wants(), false)
  ctx.stanceHoldUntil = Date.now() - 1
  assert.equal(m.get('stance').wants(), true)
})

test('the shared orders run once, keep the job and a !stay, and are said once', async () => {
  const { agents, bot, ctx, m } = crew()
  ctx.staying = true
  ctx.seq = 7
  const mine = m.setOn('follow', {})
  for (const line of ['!stance mobs', '!spare Steve', '!unspare Steve', '!bag', '!retreat 6']) await agents.onOwnerMessage(line)
  assert.equal(agents.stance.mode, 'mobs')
  assert.equal(ctx.retreatAt, 6)
  assert.equal(ctx.staying, true)
  assert.equal(ctx.seq, 7)
  assert.equal(m.get('follow').on, true, 'the job carries on')
  assert.equal(bot.chats.filter(c => /^Stance mobs/.test(c)).length, 1, bot.chats.join(' | '))
  assert.ok(!bot.chats.some(c => /^Agent1: /.test(c)), 'no second line')
  m.setOff('follow')
  await mine
})

test('!stance passive says when a !guard order is still running', async () => {
  const { agents, bot } = crew()
  await agents.onOwnerMessage('!guard')
  await agents.onOwnerMessage('!stance passive')
  assert.ok(bot.chats.some(c => /!guard order is still on/.test(c)), bot.chats.join(' | '))
})

test('!nightvision and !haste go through the console, toggle, and come back after a death', async () => {
  const { agents, bot } = crew()
  await agents.onOwnerMessage('!nightvision')
  assert.ok(bot.chats.some(c => /No console access/.test(c)), 'says so with no console')
  assert.equal(agents.effects.size, 0)

  const sent = []
  agents.rcon = { send: async c => { sent.push(c) } }
  await agents.onOwnerMessage('!nightvision')
  await new Promise(resolve => setImmediate(resolve))
  assert.deepEqual(sent, ['effect give Agent1 minecraft:night_vision infinite 0 true'])
  await agents.onOwnerMessage('!nightvision')
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(sent.at(-1), 'effect clear Agent1 minecraft:night_vision')
  await agents.onOwnerMessage('!nightvision on')
  await agents.onOwnerMessage('!haste on')
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(sent.at(-1), 'effect give Agent1 minecraft:haste infinite 1 true')

  sent.length = 0
  bot.emit('spawn')
  await new Promise(resolve => setImmediate(resolve))
  assert.deepEqual(sent.sort(), ['effect give Agent1 minecraft:haste infinite 1 true', 'effect give Agent1 minecraft:night_vision infinite 0 true'])
  sent.length = 0
  await agents.reapplyEffects()
  assert.equal(sent.length, 2)
})

test('a hurt event on the real listener reaches the stance, with the game\'s source', () => {
  const { agents, bot, addOwner, add } = crew()
  const owner = addOwner()
  const steve = add(player('Steve', 20))
  bot.emit('entityHurt', owner, steve)
  assert.equal(agents.stance.attackers.has(steve.id), true)
  bot.emit('entityHurt', undefined, steve)  // an entity the bot has not loaded
})

test('a fall or fire next to a stranger blames nobody, a hit from an entity it cannot see still does', () => {
  const { agents, bot, addOwner, add } = crew()
  const owner = addOwner()
  const stranger = add(player('Stranger', 4))
  bot._client.emit('damage_event', { entityId: owner.id, sourceCauseId: 0 })
  bot.emit('entityHurt', owner, undefined)
  assert.equal(agents.stance.attackers.size, 0, 'nothing caused it')
  bot._client.emit('damage_event', { entityId: owner.id, sourceCauseId: 9999 })
  bot.emit('entityHurt', owner, undefined)
  assert.equal(agents.stance.attackers.has(stranger.id), true, 'something did, and this is who stood closest')
})

test('!giveme hands the item to the owner, says when it lacks it, and refuses in a fight', async () => {
  const { bot, ctx, addOwner, say } = crew()
  addOwner(5)
  bot.give('torch', 10)
  await say('!giveme diamond')
  assert.match(bot.chats.at(-1), /I have no diamond\. !get diamond/)
  await say('!giveme torch 4')
  assert.equal(bot.countOf('torch'), 6)
  assert.match(bot.chats.at(-1), /^Here: 4 torch/)
  ctx.danger.update = () => ctx.danger.report
  ctx.danger.report.fight = { entity: { id: 1 }, name: 'zombie' }
  await say('!giveme torch')
  assert.equal(bot.countOf('torch'), 6, 'nothing left the bag')
  assert.match(bot.chats.at(-1), /in a fight/)
})

test('!drop and !store refuse in a fight, and work after it', async () => {
  const { bot, blocks, ctx, say } = crew()
  bot.give('dirt', 10)
  bot.give('iron_axe', 1)
  bot.give('cooked_beef', 3)
  blocks.fillChest(new Vec3(3, 64, 0), [])
  const real = ctx.danger.update.bind(ctx.danger)
  ctx.danger.update = () => ctx.danger.report
  ctx.danger.report.fight = { entity: { id: 1 }, name: 'zombie' }
  await say('!drop dirt')
  await say('!store')
  assert.equal(bot.countOf('dirt'), 10)
  assert.ok(bot.chats.every(c => /in a fight/.test(c)), bot.chats.join(' | '))
  ctx.danger.update = real
  ctx.danger.report.fight = null
  await say('!drop dirt 3')
  assert.equal(bot.countOf('dirt'), 7)
  await say('!store')
  assert.equal(bot.countOf('dirt'), 0, 'stored')
  assert.equal(bot.countOf('iron_axe'), 1, 'tools stay')
  assert.equal(bot.countOf('cooked_beef'), 3, 'its food stays')
  assert.match(bot.chats.at(-1), /^Stored 7 items/)
})

test('a typed !take is the chest command, the goal planner\'s own take step still goes to the goal mode', async () => {
  const { agents, ctx, m } = crew()
  const step = agents.execute(ctx, { name: 'take', args: { pos: { x: 3, y: 64, z: 0 }, items: [['bread', 1]] } })
  assert.equal(m.get('goalstep').on, true)
  assert.equal(m.get('errand').on, false)
  m.setOff('goalstep', 'replaced')
  await step
  assert.equal(formatCommand('all', { name: 'take', args: { pos: { x: 3, y: 64, z: 0 }, items: [] } }), '!take')
})

test('!store with an item, !take from a chest, and no chest near', async () => {
  const { bot, blocks, say } = crew()
  await say('!take bread')
  assert.match(bot.chats.at(-1), /No chest/)
  blocks.fillChest(new Vec3(3, 64, 0), [['bread', 5]])
  await say('!take bread 3')
  assert.equal(bot.countOf('bread'), 3)
  await say('!take diamond')
  assert.match(bot.chats.at(-1), /No diamond/)
  bot.give('dirt', 2)
  await say('!store bread')
  assert.equal(bot.countOf('bread'), 0)
  assert.equal(bot.countOf('dirt'), 2)
})

test('!equip holds a tool and wears armor', async () => {
  const { bot, say } = crew()
  const worn = []
  const equip = bot.equip
  bot.equip = async (item, dest) => { worn.push([item.name, dest]); return equip(item, dest) }
  bot.give('iron_axe', 1)
  bot.give('iron_chestplate', 1)
  bot.give('shield', 1)
  await say('!equip axe')
  await say('!equip iron chestplate')
  await say('!equip shield')
  await say('!equip diamond_sword')
  assert.deepEqual(worn, [['iron_axe', 'hand'], ['iron_chestplate', 'torso'], ['shield', 'off-hand']])
  assert.match(bot.chats.at(-1), /no diamond sword/)
})

test('!bag says what it carries, armor included', async () => {
  const { agents, bot } = crew()
  bot.give('torch', 4)
  bot.inventory.slots[6] = { name: 'iron_chestplate', count: 1 }
  await agents.onOwnerMessage('!bag')
  assert.equal(bot.chats.at(-1), 'I carry 4 torch, 1 iron chestplate')
})

test('!light places the torches it carries on a grid, and says when it has none', async () => {
  const { bot, blocks, say } = crew()
  await say('!light')
  assert.match(bot.chats.at(-1), /no torches/)
  bot.give('torch', 3)
  await say('!light 8')
  assert.equal(bot.countOf('torch'), 0)
  assert.equal(bot.placed.length, 3)
  assert.ok(bot.placed.every(p => blocks.name(p.pos) === 'torch' && p.pos.y === 64))
  assert.match(bot.chats.at(-1), /^Placed 3 torches/)
})

test('!goto walks there, !sethome and !home come back, and the home outlives the process', async () => {
  const { agents, bot, say, dir } = crew()
  await agents.onOwnerMessage('!home')
  assert.match(bot.chats.at(-1), /no home/)
  await say('!sethome')
  const home = bot.entity.position.floored()
  await say('!goto 5 64 5')
  assert.ok(bot.entity.position.distanceTo(new Vec3(5.5, 64, 5.5)) <= 2, `${bot.entity.position}`)
  await say('!home')
  assert.ok(bot.entity.position.distanceTo(home) <= 2.5, `${bot.entity.position}`)
  assert.equal(bot.chats.at(-1), 'Home')
  const again = new Homes(path.join(dir, 'agents-homes.json'))
  assert.deepEqual(again.get(agents.worldId, 'overworld', 'Agent1'), { x: home.x, y: home.y, z: home.z })
  assert.equal(again.get('another-world', 'overworld', 'Agent1'), null)
})

test('!patrol walks around its spot until !stop', async () => {
  const { agents, bot, m, tick } = crew()
  bot.give('cooked_beef', 8)  // enough food that no food run starts
  const post = bot.entity.position.clone()
  await agents.onOwnerMessage('!patrol 4')
  tick()
  assert.equal(m.active?.name, 'patrol')
  for (let i = 0; i < 5; i++) {
    tick()
    await new Promise(resolve => setImmediate(resolve))
  }
  assert.ok(bot.walks >= 1, 'it walked')
  assert.ok(bot.entity.position.distanceTo(post) <= 8)
  await agents.onOwnerMessage('!stop')
  assert.equal(m.get('patrol').on, false)
})

test('!escort follows the player, keeps them safe, ends on !escort off and on !stop', async () => {
  const { agents, bot, m, tick, add } = crew()
  bot.give('cooked_beef', 8)
  const steve = add(player('Steve', 6))
  bot.players.Steve = { username: 'Steve', entity: steve }
  await agents.onOwnerMessage('!escort steve')
  assert.equal(agents.friends.has('Steve'), true)
  tick()
  assert.equal(m.active?.name, 'escort')
  assert.equal(bot.pathfinder.goal?.entity, steve)
  agents.stance.set('kill')
  assert.equal(m.get('stance').wants(), false, 'the escorted player is no target')
  await agents.onOwnerMessage('!escort off')
  assert.equal(agents.friends.has('Steve'), false)
  assert.equal(m.get('stance').wants(), true)
  agents.stance.set('defend')
  await agents.onOwnerMessage('!escort Steve')
  await agents.onOwnerMessage('!stop')
  assert.equal(agents.friends.has('Steve'), false)
  await agents.onOwnerMessage('!escort Agent1')
  assert.match(bot.chats.at(-1), /can't escort myself/)
})

test('an escort watches around the escorted player when picking a fight', () => {
  const { agents, bot, m, add } = crew()
  const steve = add(player('Steve', 40))
  bot.players.Steve = { username: 'Steve', entity: steve }
  const zombie = add(mob('zombie', 44))
  agents.stance.set('mobs')
  assert.equal(m.get('stance').wants(), false, '44 blocks from the bot')
  m.setOn('escort', { player: 'Steve' })
  assert.equal(m.get('stance').wants(), true)
  assert.equal(m.get('stance').focus, zombie)
})

test('!retreat backs off at the limit through the retreat mode, even from a !kill, and off ends it', async () => {
  const { agents, bot, ctx, m, tick, add } = crew()
  const zombie = add(mob('zombie', 3))
  await agents.onOwnerMessage('!retreat 12')
  await agents.onOwnerMessage('!kill 30')
  ctx.danger.update()
  assert.equal(m.get('retreat').wants(), false, 'full health')
  bot.health = 12
  ctx.danger.update()
  assert.equal(m.get('kill').wants(), false, 'the order waits')
  assert.equal(m.get('kill').on, true, 'and stays on')
  assert.equal(m.get('retreat').wants(), true)
  assert.equal(m.get('retreat').threat, zombie)
  tick()
  assert.equal(m.active?.name, 'retreat')
  await agents.onOwnerMessage('!retreat off')
  assert.equal(ctx.retreatAt, null)
  assert.equal(m.get('kill').wants(), true)
})

test('a giveme for all the agents goes to a bot that has the item', () => {
  const { agents, bot, ctx } = crew()
  const other = { bot: { inventory: { items: () => [] } }, manager: { status: () => 'idle' } }
  bot.give('torch', 1)
  assert.equal(agents.pickSolo([other, ctx], { name: 'giveme', args: { item: 'torch' } }), ctx)
})

// ---------- taking a bot off the server and back ----------

function fakeServer (agents, { refuse = 0 } = {}) {
  const made = []
  const real = mineflayer.createBot
  let refused = 0
  let stops = 0
  mineflayer.createBot = o => {
    const b = new EventEmitter()
    b.username = o.username
    b.loadPlugin = () => {}
    b.quits = 0
    b.quit = () => { b.quits++; setImmediate(() => b.emit('end', 'quit')) }
    made.push(b)
    setImmediate(() => {
      if (refused < refuse) { refused++; b.emit('end', 'refused') } else b.emit('spawn')
    })
    return b
  }
  agents.prepareBot = (bot, name) => {
    agents.ctxs.set(name, { bot, alive: true, manager: { stopNow: () => { stops++ } } })
  }
  agents.reconnectMs = 5
  return { made, stops: () => stops, restore: () => { mineflayer.createBot = real } }
}

const newAgents = () => new Agents({
  names: ['Agent1'],
  owner: 'Owner',
  run: 'weights/fighter',
  translator: false,
  builds: path.join(fs.mkdtempSync(path.join(os.tmpdir(), `suspend-${process.pid}-`)), 'agents-builds.json')
})
const pause = ms => new Promise(resolve => setTimeout(resolve, ms))

test('suspendBot stops it and takes it off with no rejoin, resumeBot brings it back with its settings', async () => {
  const agents = newAgents()
  const s = fakeServer(agents)
  try {
    const first = await agents.connect('Agent1')
    agents.stance.set('mobs')
    agents.stance.spare('Steve')
    agents.effects.add('nightvision')
    agents.homes.set(agents.worldId, 'overworld', 'Agent1', { x: 1, y: 64, z: 2 })
    await agents.suspendBot('Agent1')
    assert.equal(s.stops(), 1, 'its modes were stopped')
    assert.equal(first.quits, 1)
    assert.equal(agents.ctxs.get('Agent1').alive, false)
    assert.equal(agents.bots.has('Agent1'), false)
    await pause(30)
    assert.equal(s.made.length, 1, 'no rejoin')
    await agents.suspendBot('Agent1')
    assert.equal(first.quits, 1, 'suspending twice is harmless')

    const back = await agents.resumeBot('Agent1')
    assert.notEqual(back, first)
    assert.equal(agents.ctxs.get('Agent1').bot, back, 'setup has run')
    assert.equal(agents.suspended.has('Agent1'), false)
    assert.equal(agents.stance.mode, 'mobs')
    assert.equal(agents.friends.has('Steve'), true)
    assert.ok(agents.effects.has('nightvision'))
    assert.deepEqual(agents.homes.get(agents.worldId, 'overworld', 'Agent1'), { x: 1, y: 64, z: 2 })
    assert.equal(await agents.resumeBot('Agent1'), back, 'resuming a bot that is on is harmless')
    assert.equal(s.made.length, 2)

    back.emit('end', 'server restart')  // after a resume it rejoins by itself again
    await pause(30)
    assert.equal(s.made.length, 3)
  } finally {
    agents.closing = true
    s.restore()
  }
})

test('resumeBot retries a refused join by itself, with no second connection from the end handler', async () => {
  const agents = newAgents()
  const s = fakeServer(agents, { refuse: 2 })
  try {
    agents.suspended.add('Agent1')
    const bot = await agents.resumeBot('Agent1')
    assert.equal(s.made.length, 3)
    assert.equal(agents.ctxs.get('Agent1').bot, bot)
    await pause(30)
    assert.equal(s.made.length, 3, 'nothing else joined')
  } finally {
    agents.closing = true
    s.restore()
  }
})

test('a suspend during a resume wins, and the bot stays off', async () => {
  const agents = newAgents()
  const s = fakeServer(agents, { refuse: 1 })
  try {
    agents.suspended.add('Agent1')
    const resuming = agents.resumeBot('Agent1')
    await agents.suspendBot('Agent1')
    await assert.rejects(resuming, /suspended again/)
    await pause(30)
    assert.equal(agents.suspended.has('Agent1'), true)
    assert.equal(agents.bots.size, 0)
  } finally {
    agents.closing = true
    s.restore()
  }
})

test('a retreat limit survives a new connection', () => {
  const { agents, bot, ctx } = crew()
  ctx.retreatAt = 7
  const next = makeBot({ groundY: 63 }).bot
  next._client = new EventEmitter()
  agents.setupBot(next)
  assert.notEqual(agents.ctxs.get(bot.username), ctx)
  assert.equal(agents.ctxs.get(bot.username).retreatAt, 7)
})

test('the stance radius is set with the stance, refused when silly, and said out loud', () => {
  const s = new Stance(new Friends('Owner', []))
  assert.equal(s.radius, 16)
  assert.equal(s.set('kill', 24), true)
  assert.equal(s.radius, 24)
  assert.match(s.describe(), /within 24 blocks/)
  assert.equal(s.set('kill', 2), false)
  assert.equal(s.set('kill', 99), false)
  assert.equal(s.set('kill', 12.5), false)
  assert.equal(s.radius, 24, 'a refused radius leaves the old one alone')
  assert.equal(s.set('kill'), true)
  assert.equal(s.radius, 16, 'no radius means back to the default')
  s.set('defend')
  assert.doesNotMatch(s.describe(), /blocks/, 'defend does not look around, so it says no radius')
})
