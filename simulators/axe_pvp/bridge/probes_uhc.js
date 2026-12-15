// The real side of combatsim/probes_uhc.py: the same scripts, run by bridge/simterrain.js --probes uhc. Keep both in step.
const PT = require('./probes_terrain')

const SCRIPTS = ['gapple', 'regen', 'hunger', 'drink_heal', 'splash_heal', 'splash_far', 'poison', 'speed', 'fire_res']
const TICKS = 300
const CEILING = PT.CEILING
const FLOOR = PT.FLOOR
const TOWER = {}
const EAST_YAW = PT.EAST_YAW
const LAYOUTS = {}
for (const s of SCRIPTS) LAYOUTS[s] = []
LAYOUTS.fire_res = PT.LAYOUTS.lava
const START = {}
for (const s of SCRIPTS) START[s] = [[0.5, 0.5], EAST_YAW]
const KIT = {}
const DAMAGED = new Set(['gapple', 'regen', 'drink_heal', 'splash_heal', 'splash_far'])
const DAMAGE_STEP = 30
const POTION_OF = { drink_heal: 'healing', poison: 'poison', speed: 'swiftness', fire_res: 'fire_resistance' }
const SPLASH = new Set(['splash_heal', 'splash_far'])
const WAIT = 17
const r3 = x => (x == null ? null : Math.round(x * 1000) / 1000)

const startY = script => FLOOR
const newState = () => ({ n: 0, done: false, in_at: -1 })

const S = { rcon: null, name: null, absorb: null, absorbT: -1, sat: null }

function items (script) {
  const out = []
  if (script === 'gapple') out.push(['hotbar.2', 'golden_apple 8'])
  if (POTION_OF[script]) out.push(['hotbar.2', `potion[potion_contents={potion:"minecraft:${POTION_OF[script]}"}] 1`])
  if (SPLASH.has(script)) out.push(['hotbar.2', 'splash_potion[potion_contents={potion:"minecraft:healing"}] 1']) // stacks to 1, a count of 4 fails
  return out
}

async function setup (rcon, name, script, cx, bot) {
  S.rcon = rcon
  S.name = name
  S.absorb = null
  S.absorbT = -1
  await rcon.send(`gamerule natural_health_regeneration ${script === 'regen' ? 'true' : 'false'}`)
  // the harness's instant health effect would heal the damage back within its second, and a potion from the round
  // before (poison) must not carry over
  await rcon.send(`effect clear ${name}`)
  await rcon.send(`effect give ${name} minecraft:saturation 1 10 true`)
  // back to full health: rounds carry their damage over (natural regeneration is off), 4 << 20 heals anything
  await rcon.send(`effect give ${name} minecraft:instant_health 1 20 true`)
  await bot.waitForTicks(22)
  S.sat = null
}

function act (script, st, x, y, z, yaw, ground, hp) {
  const n = st.n
  st.n = n + 1
  const a = [0, 0, 0, 0, 6, 5, 0, 0, n === 0 ? 1 : 0, 0, 0]
  let extra = null
  if (DAMAGED.has(script) && n === 0) extra = ['damage', 10]
  if (script === 'gapple') {
    if (n === 1) extra = ['eat']
    else if (n === DAMAGE_STEP) extra = ['damage', 6]
  } else if (script === 'regen') {
    // stands still
  } else if (script === 'hunger') {
    a[0] = 1
    a[2] = 1
    a[3] = 1
    if (n === 20 || n === 60 || n === 100 || n === 140) a[4] = 13
  } else if (POTION_OF[script]) {
    if (n === (DAMAGED.has(script) ? 1 : 0)) extra = ['drink', POTION_OF[script]]
    else if (script === 'speed' && n >= WAIT) a[0] = 1
    else if (script === 'fire_res' && n >= WAIT) {
      const m = n - WAIT
      if (st.in_at < 0 && y < FLOOR - 0.05) st.in_at = m
      if (st.in_at < 0) a[0] = 1
      else if (m < st.in_at + 20) a[0] = 0
      else { a[0] = 1; a[3] = 1 }
    }
  } else if (script === 'splash_heal') {
    if (n === 0 || n === 1) a[5] = 10
    else if (n === 2) extra = ['throw', 'healing']
  } else if (script === 'splash_far') {
    if (n === 0) a[5] = 0
    else if (n === 1) extra = ['throw', 'healing']
  } else {
    throw new Error(`no script ${script}`)
  }
  return [a, extra]
}

async function extra (bot, rcon, e) {
  const kind = e[0]
  if (kind === 'damage') {
    await rcon.send(`damage ${S.name} ${e[1]} minecraft:magic`)
    return true
  }
  const want = kind === 'eat' ? 'golden_apple' : kind === 'drink' ? 'potion' : 'splash_potion'
  const item = bot.inventory.items().find(i => i.name === want)
  if (!item) {
    if (process.env.MCSIM_PROBE_DEBUG) console.log(`no ${want} in`, bot.inventory.items().map(i => `${i.slot}:${i.name}x${i.count}`).join(' '))
    return false
  }
  await bot.equip(item, 'hand')
  if (kind === 'throw') {
    bot.activateItem()
    return true
  }
  bot.consume().catch(() => {})
  return true
}

function fields (bot, t) {
  if (S.rcon && t % 10 === 5) {
    // the server sends saturation to the client only when health or food change or it reaches 0 (ServerPlayer.doTick)
    S.rcon.send(`data get entity ${S.name} foodSaturationLevel`).then(r => {
      const m = /(-?[0-9.]+)f/.exec(r)
      if (m) S.sat = Number(m[1])
    }).catch(() => {})
  }
  if (S.rcon && t % 20 === 0) {
    S.rcon.send(`data get entity ${S.name} AbsorptionAmount`).then(r => {
      const m = /(-?[0-9.]+)f/.exec(r)
      if (m) { S.absorb = Number(m[1]); S.absorbT = t }
    }).catch(() => {})
  }
  const eff = bot.entity.effects ? Object.keys(bot.entity.effects).map(Number).sort((p, q) => p - q).join(' ') : ''
  return { food: bot.food, sat: S.sat ?? r3(bot.foodSaturation), absorb: S.absorb, absorbT: S.absorbT, eff, using: bot.usingHeldItem ? 1 : 0 }
}

module.exports = { SCRIPTS, TICKS, CEILING, FLOOR, TOWER, EAST_YAW, LAYOUTS, START, KIT, startY, newState, act, extra, setup, fields, items }
