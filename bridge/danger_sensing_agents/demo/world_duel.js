// The walkthrough's !1v1: the agent fights the player right where they are, in the world. Nobody is sent to an arena.
//
// The fighter runs in its own process and logs in under the agent's name, so the player sees the same body. The agent walks
// away first, then its bot leaves and the fighter takes its place, and when the fight ends the agent comes back.
//
// Nothing is lost. The player only gets gear he is missing, in empty slots. The agent's whole bag is copied to 2 barrels at
// the top of the world before it gets the fight kit, and copied back after. Keep inventory is on during the fight. What
// was changed is also written to the server's command storage, so a demo that died mid fight puts it all back on its
// next start.

const { Vec3 } = require('vec3')
const scene = require('./scene')
const show = require('./show')

const APART = 16              // blocks between them when the fight starts, the same as the arena
const WALK_MS = 10000
const READY_MS = 90000
const STOP_MS = 5000          // how long the fighter gets to leave before the agent comes back
const RELOG_MS = 1500         // the server refuses quick joins from one address
const CHAT_MS = 500
const FIGHT_AREA = 32         // half the size of the area the fighter is told about
const STORE = 'demo:world_duel saved'
const CHUNK = '0 0'
const BARRELS = Object.freeze([{ x: 0, y: 319, z: 0 }, { x: 1, y: 319, z: 0 }])
const BARREL_SLOTS = 27
const GAME_MODES = Object.freeze(['survival', 'creative', 'adventure', 'spectator'])
// Natural regeneration stays as the world has it, because the fighter's world mode counts on it
const RULES = Object.freeze({ keep: ['keep_inventory', 'keepInventory'], pvp: ['pvp'] })
const DURING = Object.freeze({ keep: 'true', pvp: 'true' })
const BAG_SLOTS = Object.freeze([
  ...Array.from({ length: 9 }, (_, i) => `hotbar.${i}`),
  ...Array.from({ length: 27 }, (_, i) => `inventory.${i}`),
  'armor.head', 'armor.chest', 'armor.legs', 'armor.feet', 'weapon.offhand'
])
const REFUSED = /no entity|no player|no targets|not loaded|did not accept|not a container|could not|cannot|unknown|incorrect|expected/i

const at = p => `${p.x} ${p.y} ${p.z}`
const worked = reply => !!reply && !REFUSED.test(reply)
const facing = (from, to) => Math.round(Math.atan2(-(to.x - from.x), to.z - from.z) * 180 / Math.PI) + 0

function barrelSlot (i) {
  return { barrel: BARRELS[Math.floor(i / BARREL_SLOTS)], slot: `container.${i % BARREL_SLOTS}` }
}

const saveCommands = name => BAG_SLOTS.map((from, i) => {
  const { barrel, slot } = barrelSlot(i)
  return `item replace block ${at(barrel)} ${slot} from entity ${name} ${from}`
})

const restoreCommands = name => BAG_SLOTS.map((to, i) => {
  const { barrel, slot } = barrelSlot(i)
  return `item replace entity ${name} ${to} from block ${at(barrel)} ${slot}`
})

// Armor and the shield only go in an empty slot, and anything else only comes when he has none. Nothing is taken away
function gearCommands (name) {
  return scene.PLAYER_KIT.map(([slot, item]) => {
    if (slot.startsWith('armor.') || slot === 'weapon.offhand') {
      return `execute unless items entity ${name} ${slot} * run item replace entity ${name} ${slot} with ${item}`
    }
    return `execute unless items entity ${name} container.* minecraft:${item.split(/[[\s]/)[0]} run give ${name} ${item}`
  })
}

// The slots the network expects. Every one of them was saved first
const agentKitCommands = name => scene.FIGHT_KIT.map(([slot, item]) => `item replace entity ${name} ${slot} with ${item}`)

function modeOf (reply, fallback) {
  const m = String(reply).match(/data:\s*(\d)\s*$/)
  return GAME_MODES[m ? Number(m[1]) : -1] || fallback
}

function posOf (reply) {
  const m = String(reply).match(/\[(-?[\d.]+)d, (-?[\d.]+)d, (-?[\d.]+)d\]/)
  return m ? { x: +m[1], y: +m[2], z: +m[3] } : null
}

function savedFrom (reply) {
  const m = String(reply).match(/\{.*\}/s)
  if (!m) return null
  try { return JSON.parse(m[0]) } catch { return null }
}

const writeSaved = (c, saved) => c.send(`data modify storage ${STORE} set value '${JSON.stringify(saved)}'`)

async function readRules (c) {
  const out = {}
  for (const [key, names] of Object.entries(RULES)) {
    for (const name of names) {
      const value = await c.ruleValue(name)
      if (value !== null) {
        out[key] = [name, value]
        break
      }
    }
  }
  return out
}

async function removeBarrels (c, saved) {
  for (const b of BARRELS) await c.send(`setblock ${at(b)} air`)
  if (!saved.chunk) await c.send(`forceload remove ${CHUNK}`)
}

// true once the agent holds its own bag again, or when there was nothing to give back
async function restoreBag (c, saved) {
  if (saved.bag) {
    await c.send(`forceload add ${CHUNK}`)
    for (const command of restoreCommands(c.s.agent)) {
      if (!worked(await c.sendLoaded(command))) return false
    }
  }
  await removeBarrels(c, saved)
  return true
}

async function restoreRules (c, saved) {
  for (const [name, value] of Object.values(saved.rules || {})) await c.send(`gamerule ${name} ${value}`)
}

// What a fight that never got to clean up left behind. false when the agent's bag is still waiting in the barrels
async function recoverWorldDuel (c) {
  const saved = savedFrom(await c.send(`data get storage ${STORE}`))
  if (!saved) return true
  try {
    if (!await restoreBag(c, saved)) return false
  } catch (err) {
    c.log(`world duel: ${err.message}`)
    return false
  }
  await restoreRules(c, saved)
  await c.send(`gamemode ${saved.playerMode} ${c.s.player}`)
  await c.send(`gamemode ${saved.agentMode} ${c.s.agent}`)
  await c.send(`data remove storage ${STORE}`)
  c.log('world duel: put back what an interrupted fight left')
  return true
}

const stillOn = (c, run) => c.duelRun === run && !run.stopped

// Everything up to the fight. Returns null once the fight is on, or how it ended before that
async function setUp (c, run, bot, aborted) {
  const { player: P, agent: A } = c.s
  const w = run.world
  const playerMode = modeOf(await c.send(`data get entity ${P} playerGameType`), 'creative')
  const agentMode = modeOf(await c.send(`data get entity ${A} playerGameType`), 'survival')
  let spot = posOf(await c.send(`data get entity ${P} Pos`))
  if (!spot) throw new Error('could not find the player')
  // a spectator can be in the air or inside a wall, so he lands on open ground by the agent
  if (playerMode === 'spectator') {
    spot = scene.openSpot((x, y, z) => bot.blockAt(new Vec3(x, y, z)), bot.entity.position)
    if (!spot) throw new Error('no open ground by the agent')
  }
  w.playerAt = spot

  await c.agents.walkAwayFrom?.(spot, APART, WALK_MS, aborted)
  if (!stillOn(c, run)) return 'stopped'
  const walked = c.agents.agentBot()
  if (!walked?.entity || !(walked.health > 0)) throw new Error('the agent is not ready')
  const { x, y, z } = walked.entity.position
  w.agentAt = { x, y, z }

  const rules = await readRules(c)
  if (!rules.keep) throw new Error('could not read the keep inventory rule')
  const chunk = /is marked/i.test(await c.send(`forceload query ${CHUNK}`))
  w.saved = { rules, playerMode: playerMode === 'spectator' ? 'creative' : playerMode, agentMode, chunk, bag: false }
  await writeSaved(c, w.saved)
  for (const [key, [name]] of Object.entries(rules)) await c.send(`gamerule ${name} ${DURING[key]}`)

  await c.send(`forceload add ${CHUNK}`)
  for (const b of BARRELS) {
    await c.sendLoaded(`setblock ${at(b)} minecraft:barrel keep`)
    if (!/passed/i.test(await c.send(`execute if block ${at(b)} minecraft:barrel`))) throw new Error('could not place the barrels')
  }
  for (const command of saveCommands(A)) {
    if (!worked(await c.sendLoaded(command))) throw new Error('could not save the agent\'s bag')
  }
  w.saved.bag = true
  await writeSaved(c, w.saved)
  if (!stillOn(c, run)) return 'stopped'

  // from here its bot is gone, and with it the demo's ears, so his chat comes from the server's log
  w.suspended = true
  await c.agents.suspendBot(A)
  const readChat = c.agents.fightChat?.()
  if (readChat) {
    run.chatTimer = c.timers.setInterval(() => {
      for (const line of readChat()) if (line.startsWith('!')) c.handle(line, P).catch(() => {})
    }, CHAT_MS)
  }
  await c.sleep(RELOG_MS)
  if (!stillOn(c, run)) return 'stopped'

  await c.send(`scoreboard objectives add ${scene.DEATHS} deathCount`)
  await c.sendAll(show.healthCommands())
  await c.sendAll(show.nameCommands(A, c.s.fighterLabel))
  const child = c.spawnDuel({
    name: A,
    enemy: P,
    host: c.s.host,
    port: c.s.port,
    version: c.s.version,
    arena: { x: (spot.x + x) / 2, y: spot.y, z: (spot.z + z) / 2, half: FIGHT_AREA },
    client: c.s.fighterClient,
    policy: c.s.policyScript,
    run: c.s.fighterRun,
    python: c.s.python,
    sourceRoot: c.s.sourceRoot,
    neuronsPort: c.s.neuronsPort,
    world: true
  })
  w.exited = new Promise(resolve => child.once('exit', resolve))
  w.fighter = child
  const stopNow = run.child.stop
  run.child = {
    stop: () => { stopNow(); child.stop() },
    go: () => child.go(),
    hp: child.hp ? value => child.hp(value) : undefined
  }
  child.once('exit', () => {
    if (c.duelRun === run) c.enqueue(() => c.finishDuel(run, 'crashed'))
  })
  await c.tell('Loading the fighter...')
  const ready = await new Promise(resolve => {
    const timer = c.timers.setTimeout(() => resolve(false), READY_MS)
    const done = ok => { c.timers.clearTimeout(timer); resolve(ok) }
    child.once('ready', () => done(true))
    child.once('exit', () => done(false))
    aborted.then(() => done(false))
  })
  if (!stillOn(c, run)) return 'stopped'
  if (!ready) return 'crashed'

  w.geared = true
  await c.sendAll([
    `gamemode adventure ${A}`,
    `effect clear ${A}`,
    ...agentKitCommands(A),
    `gamemode adventure ${P}`,
    ...gearCommands(P),
    `effect give ${A} instant_health 1 3 true`,
    `effect give ${A} saturation 1 20 true`,
    `effect give ${P} instant_health 1 3 true`,
    `effect give ${P} saturation 1 20 true`,
    `tp ${P} ${at(spot)} ${facing(spot, w.agentAt)} 0`,
    `tp ${A} ${at(w.agentAt)} ${facing(w.agentAt, spot)} 0`
  ])
  run.p = await c.deaths(P)
  run.f = await c.deaths(A)
  await show.seedHealth({ send: command => c.send(command), sleep: c.sleep, name: P })
  const counted = await show.countdown({
    send: command => c.send(command),
    sleep: c.sleep,
    viewer: P,
    names: [P, A],
    pins: [{ name: P, ...spot }, { name: A, ...w.agentAt }],
    live: () => stillOn(c, run)
  })
  if (!counted || !stillOn(c, run)) return 'stopped'
  c.startFightClock(run)
  return null
}

// !1v1 in this world. Whatever goes wrong on the way, the end below puts everything back
async function startWorldDuel (c) {
  await c.quiet()
  if (typeof c.agents.suspendBot !== 'function' || typeof c.agents.resumeBot !== 'function') {
    await c.tell('The 1v1 is not available right now.')
    return
  }
  if (!await recoverWorldDuel(c)) {
    await c.tell(`The agent's bag from the last fight is still in the barrels at ${at(BARRELS[0])}, so no new fight yet.`)
    return
  }
  const bot = c.agents.agentBot()
  if (!bot?.entity || !(bot.health > 0)) {
    await c.tell('The agent is not in the world right now.')
    return
  }
  let abort
  const aborted = new Promise(resolve => { abort = resolve })
  const run = { world: {}, child: { stop: () => abort() }, fighter: c.s.agent, pillars: [], timer: null, p: 0, f: 0, deadline: 0, polling: false }
  c.state = 'duel'
  c.duelRun = run
  let ended = 'crashed'
  try {
    ended = await setUp(c, run, bot, aborted)
  } catch (err) {
    c.log(`world duel: ${err.message}`)
  }
  if (ended) await c.finishDuel(run, ended)
}

// One step of the clean up: a step that fails never keeps the next one from running
async function attempt (c, what, job) {
  try {
    return await job()
  } catch (err) {
    c.log(`world duel, ${what}: ${err.message}`)
    return undefined
  }
}

async function endWorldDuel (c, run, outcome) {
  const { player: P, agent: A } = c.s
  const w = run.world
  c.duelRun = null
  for (const t of [run.timer, run.chatTimer]) if (t) c.timers.clearInterval(t)
  if (run.barTimer) c.timers.clearTimeout(run.barTimer)
  await attempt(c, 'display', () => c.sendAll(show.clearCommands([P, A])))
  if (w.fighter) {
    await attempt(c, 'fighter', async () => {
      w.fighter.stop()
      await Promise.race([w.exited, c.sleep(STOP_MS)])
    })
  }
  let back = !w.suspended
  if (w.suspended) {
    await attempt(c, 'pause', () => c.sleep(RELOG_MS))
    back = await attempt(c, 'agent', async () => { await c.agents.resumeBot(A); return true }) === true
  }
  if (w.saved) await attempt(c, 'rules', () => restoreRules(c, w.saved))
  let bagBack = !w.saved
  if (w.saved && back) bagBack = await attempt(c, 'bag', () => restoreBag(c, w.saved)) === true
  if (w.geared) {
    await attempt(c, 'modes', () => c.sendAll([
      `gamemode ${w.saved.playerMode} ${P}`,
      ...(back ? [`gamemode ${w.saved.agentMode} ${A}`] : []),
      `effect give ${P} instant_health 1 3 true`,
      `effect give ${P} saturation 1 20 true`,
      ...(back ? [`effect give ${A} instant_health 1 3 true`, `effect give ${A} saturation 1 20 true`] : []),
      // a death respawns far away, so whoever lost comes back to where the fight began
      ...(outcome === 'fighter' ? [`tp ${P} ${at(w.playerAt)}`] : []),
      ...(outcome === 'player' && back ? [`tp ${A} ${at(w.agentAt)}`] : [])
    ]))
  }
  if (w.saved && bagBack) await attempt(c, 'storage', () => c.send(`data remove storage ${STORE}`))
  if (back) {
    await attempt(c, 'effects', async () => {
      if (c.hasteOn) await c.send(scene.hasteCommand(A))
      await c.agents.reapplyEffects?.()
    })
    c.agents.holdAtBase?.()
  }
  const words = {
    fighter: 'The agent won.',
    player: 'You beat the agent!',
    time: 'Time is up, a draw.',
    crashed: 'The fighter could not run, so the fight is off.',
    stopped: 'Fight stopped.'
  }
  await c.tell(words[outcome])
  if (!bagBack) await c.tell(`The agent's bag is safe in the barrels at ${at(BARRELS[0])}. It goes back when the agent returns and you type !1v1.`)
  c.onDuelEnd?.(outcome)
}

module.exports = {
  startWorldDuel, endWorldDuel, recoverWorldDuel, saveCommands, restoreCommands, gearCommands, agentKitCommands,
  APART, WALK_MS, BARRELS, BAG_SLOTS, STORE
}
