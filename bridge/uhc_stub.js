// A UhcFighter around a fake client, so the report can be checked without a Minecraft server.
//
// It exists because the thing most likely to break on a live server is not the network, it is a field the
// client never fills in. The report this prints is fed straight into fighter.live_obs by the check script,
// which refuses it if anything the inputs need fell back to a default.
//
//   node uhc_stub.js            one report as JSON on stdout
//   node uhc_stub.js --ticks 40 after 40 client ticks, with a block placed and an arrow in the air

const path = require('path')
const { Vec3 } = require('vec3')
const { UhcFighter } = require(path.join(__dirname, 'uhc.js'))

const ME = 1
const THEM = 2
const item = (name, extra = {}) => ({ name, count: 1, components: [], maxDurability: 64, durabilityUsed: 0, ...extra })

function stubBot () {
  const handlers = new Map()
  const clientHandlers = new Map()
  const controls = { sprint: false, sneak: false, forward: false, back: false, left: false, right: false, jump: false }
  const me = {
    id: ME,
    type: 'player',
    yaw: 0.2,
    pitch: -0.1,
    onGround: true,
    position: new Vec3(8.5, 70, 8.5),
    velocity: new Vec3(0, 0, 0),
    isInWater: false,
    onFire: false,
    absorptionAmount: 0,
    effects: {},
    metadata: {}
  }
  const them = {
    id: THEM,
    type: 'player',
    name: 'rival',
    yaw: 3.0,
    pitch: 0.0,
    onGround: true,
    position: new Vec3(12.5, 70, 8.5),
    velocity: new Vec3(0, 0, 0),
    heldItem: item('diamond_sword', { maxDurability: 1561 }),
    equipment: [item('diamond_sword'), item('shield')],
    metadata: { 0: 0, 6: 0, 8: 0, 9: 20 }
  }
  // A plain UHC kit in the hotbar, which is what the item head reaches into.
  const hotbar = [
    item('diamond_sword', { maxDurability: 1561 }),
    item('diamond_axe', { maxDurability: 1561 }),
    item('bow', { maxDurability: 384 }),
    item('golden_apple', { count: 6 }),
    item('water_bucket'),
    item('cobblestone', { count: 64 }),
    item('ender_pearl', { count: 2 }),
    item('fishing_rod', { maxDurability: 64 }),
    item('cobweb', { count: 4 })
  ]
  const slots = {}
  hotbar.forEach((it, i) => { slots[36 + i] = it })
  slots[5] = item('diamond_helmet', { maxDurability: 363 })
  slots[6] = item('diamond_chestplate', { maxDurability: 528 })
  slots[7] = item('diamond_leggings', { maxDurability: 495 })
  slots[8] = item('diamond_boots', { maxDurability: 429 })
  slots[45] = item('shield', { maxDurability: 336 })
  const extras = [item('arrow', { count: 8 }), item('crossbow', { maxDurability: 465 })]

  const bot = {
    entity: me,
    entities: { [ME]: me, [THEM]: them },
    players: { rival: { entity: them } },
    health: 20,
    food: 20,
    foodSaturation: 5,
    heldItem: hotbar[0],
    quickBarSlot: 0,
    registry: { entities: {}, sounds: {}, effects: { 10: { name: 'Regeneration' }, 22: { name: 'Absorption' } } },
    inventory: {
      hotbarStart: 36,
      slots,
      items: () => [...hotbar, ...extras]
    },
    getControlState: k => !!controls[k],
    setControlState: (k, v) => { controls[k] = v },
    setQuickBarSlot: s => { bot.quickBarSlot = s; bot.heldItem = slots[36 + s] ?? null },
    look: (yaw, pitch) => { me.yaw = yaw; me.pitch = pitch },
    activateItem: () => { bot.activated = (bot.activated ?? 0) + 1 },
    deactivateItem: () => {},
    swingArm: () => {},
    attack: () => {},
    blockAt: p => {
      const y = Math.floor(p.y)
      if (y < 70) return { name: 'stone', position: new Vec3(Math.floor(p.x), y, Math.floor(p.z)) }
      return { name: 'air', position: new Vec3(Math.floor(p.x), y, Math.floor(p.z)) }
    },
    on: (event, fn) => { handlers.set(event, [...(handlers.get(event) ?? []), fn]) },
    once: (event, fn) => bot.on(event, fn),
    removeListener: () => {},
    _client: { on: (event, fn) => { clientHandlers.set(event, [...(clientHandlers.get(event) ?? []), fn]) } },
    emit: (event, ...args) => { for (const fn of handlers.get(event) ?? []) fn(...args) },
    emitClient: (event, ...args) => { for (const fn of clientHandlers.get(event) ?? []) fn(...args) },
    controls
  }
  return bot
}

function main () {
  const ticks = Number((process.argv.find(a => a.startsWith('--ticks')) ?? '--ticks 1').split(/[ =]/)[1] ?? 1)
  const bot = stubBot()
  const fighter = new UhcFighter(bot, 'rival', {})
  for (let i = 0; i < ticks; i++) {
    bot.entity.position.x += 0.05
    bot.emit('physicsTick')
    if (i === Math.floor(ticks / 2)) {
      // A block placed next to the bot, and an arrow in the air, so both reports are exercised.
      bot.emit('blockUpdate', { name: 'air' }, { name: 'cobblestone', position: new Vec3(10, 70, 8) })
      bot.registry.entities[60] = { name: 'arrow' }
      bot.emitClient('spawn_entity', {
        type: 60, entityId: 500, objectData: THEM, x: 11, y: 71, z: 8.5,
        velocity: { x: -1.2, y: 0.1, z: 0 }
      })
    }
  }
  process.stdout.write(JSON.stringify(fighter.report()) + '\n')
}

if (require.main === module) main()
module.exports = { stubBot }
