// Runs the real fight client against a fake bot, and prints what it did as one JSON line.

const { EventEmitter } = require('events')
const { Vec3 } = require('vec3')
const { FightLoop, BrainClient, brainCommand } = require('../aggressive_fighter/duel')
const { Fighter, IDLE_ACTION, SLOT_AXE, SLOT_SWORD } = require('../aggressive_fighter/client/fighter')
const { ScriptedOpponent } = require('../aggressive_fighter/client/opponent')
const showmatch = require('../aggressive_fighter/client/showmatch')
const { SHOWMATCH_ON } = require('../aggressive_fighter/client/showmatch_chase')

const SWORD_ACTION = 2
const STEPS = 40
const NEAR_AT = 20

function fakeBot (enemy) {
  const bot = new EventEmitter()
  bot.setMaxListeners(60)
  const controls = {}
  const items = [{ name: 'diamond_axe' }, { name: 'diamond_sword' }, { name: 'crossbow' }, { name: 'bow' }]
  Object.assign(bot, {
    username: 'Fighter',
    health: 20,
    quickBarSlot: 0,
    heldItem: items[0],
    entity: { position: new Vec3(-3, 100, 0), velocity: new Vec3(0, 0, 0), yaw: -Math.PI / 2, pitch: 0, onGround: true, metadata: {} },
    players: { Viewer: { entity: enemy } },
    entities: {},
    _client: new EventEmitter(),
    registry: { entitiesByName: { arrow: { id: 5 } }, sounds: {} },
    world: { raycast: () => null },
    inventory: { slots: [], items: () => [...items, { name: 'arrow', count: 6 }] },
    controls,
    blockAt: p => (p.y < 100 ? { name: 'stone', boundingBox: 'block' } : { name: 'air', boundingBox: 'empty' }),
    blockAtCursor: () => null,
    getControlState: k => !!controls[k],
    setControlState: (k, v) => { controls[k] = v },
    clearControlStates: () => { for (const k of Object.keys(controls)) controls[k] = false },
    look: (yaw, pitch) => { bot.entity.yaw = yaw; bot.entity.pitch = pitch },
    setQuickBarSlot: s => { bot.quickBarSlot = s; bot.heldItem = items[s] },
    activateItem: () => {},
    deactivateItem: () => {},
    swingArm: () => {},
    attack: () => { bot.attacks = (bot.attacks || 0) + 1 },
    waitForTicks: async n => { for (let i = 0; i < n; i++) bot.emit('physicsTick') }
  })
  return bot
}

async function main () {
  const enemy = { id: 2, type: 'player', position: new Vec3(3, 100, 0), velocity: new Vec3(0, 0, 0), yaw: Math.PI / 2, pitch: 0, onGround: true, metadata: {}, heldItem: { name: 'diamond_axe' } }
  const bot = fakeBot(enemy)
  const fighter = new Fighter(bot, 'Viewer')
  fighter.setFairHealth(true, 'player', false)
  fighter.kindInput = true
  const python = process.argv[2]
  const seen = []
  let forwardFar = false
  let client = null
  if (python) {
    client = new BrainClient(brainCommand({ python, sourceRoot: process.argv[3], neuronsPort: 0 }))
    await client.start()
  }
  const brain = {
    newRound: () => client?.newRound(),
    think: async obs => {
      seen.push(obs.length)
      if (seen.length === NEAR_AT) {
        forwardFar = !!bot.controls.forward
        enemy.position.x = bot.entity.position.x + 3
      }
      if (client) {
        const action = await client.think(obs)
        if (seen.length >= STEPS) loop.stop()
        return action
      }
      const action = IDLE_ACTION.slice()
      action[8] = SWORD_ACTION
      if (seen.length >= STEPS) loop.stop()
      return action
    }
  }
  const loop = new FightLoop({
    bot,
    fighter,
    brain,
    center: { x: 0, y: 100, z: 0 },
    finisher: new ScriptedOpponent(3),
    idle: IDLE_ACTION,
    axeSlot: SLOT_AXE,
    random: () => 0
  })
  await loop.run()
  client?.close()
  process.stdout.write(JSON.stringify({
    showmatch: showmatch.ENABLED,
    chase: SHOWMATCH_ON,
    arenaHalf: showmatch.ARENA_HALF,
    inputs: [...new Set(seen)],
    decisions: seen.length,
    slot: bot.quickBarSlot,
    swordSlot: SLOT_SWORD,
    forwardFar
  }) + '\n')
  process.exit(0)
}

main().catch(err => {
  console.error(err.stack || err.message)
  process.exit(1)
})
