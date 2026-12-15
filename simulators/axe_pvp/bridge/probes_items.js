// The scripted bots of combatsim/probes_items.py, line for line, for the real side (bridge/simterrain.js --probes items).
// combatsim/uhctest_items.py feeds both the same states and checks they choose the same actions:
//   node bridge/probes_items.js --check < states.json   (prints one [action, extra] per state)

const SCRIPTS = ['pearl_flat', 'pearl_up', 'pearl_wall', 'web_walk', 'web_head', 'web_place', 'web_cut', 'web_water']
const TICKS = 200
const CEILING = 118
const FLOOR = 100
const EAST_YAW = -Math.PI / 2
const UP_PITCH = Math.PI / 4
const PEARLS = 16
const WEBS = 8
const WEB_AHEAD = [['web', 1, FLOOR, 0, 1, 1, 1]]
const LAYOUTS = {
  pearl_flat: [],
  pearl_up: [],
  pearl_wall: [['step', 3, FLOOR, -2, 1, 5, 3]],
  web_walk: [['web', 3, FLOOR, 0, 1, 1, 1]],
  web_head: [['web', 0, FLOOR, 0, 1, 1, 2]],
  web_place: [],
  web_cut: WEB_AHEAD,
  web_water: [['web', 2, FLOOR, 0, 1, 1, 1]]
}
const START = {}
for (const s of SCRIPTS) START[s] = [[0.5, 0.5], EAST_YAW]
const KIT = { web_water: { water: 1 } }
const PITCH = { pearl_up: UP_PITCH }
const PEARL_STEP = 2
const WEB_PLACE_STEP = 5
const DIG_STEP = 5
const WATER_STEP = 5
const JUMP_FROM_STEP = 20
const SLOT_ITEM = 4 // hotbar 4 holds the pearls or the cobwebs
const SLOT_SWORD = 1
const PLACE_ON = '["yellow_concrete","black_concrete","stone_bricks","cobblestone"]' // realbot.js PLACE_ON
const SPOTS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]] // terrain.py feet level neighbours

const startY = script => FLOOR
const newState = () => ({ n: 0, done: false })
const r3 = v => Math.round(v * 1000) / 1000

// what setup() learns from the harness, for fields()
let CX = 0
let SCRIPT = ''

// the kit beyond the harness's own entries: [slot, item] pairs for rcon item replace
function items (script) {
  const out = []
  if (script.startsWith('pearl')) out.push(['hotbar.4', `ender_pearl ${PEARLS}`])
  if (script === 'web_place') out.push(['hotbar.4', `cobweb[can_place_on=[{blocks:${PLACE_ON}}]] ${WEBS}`])
  if (script.startsWith('web')) out.push(['hotbar.1', 'diamond_sword[can_break=[{blocks:"minecraft:cobweb"}]]'])
  return out
}

async function setup (rcon, name, script, cx, bot) {
  CX = cx
  SCRIPT = script
  if (PITCH[script] !== undefined) await bot.look(bot.entity.yaw, PITCH[script], true)
}

async function extra (bot, rcon, e) {
  const { Vec3 } = require('vec3')
  const [kind, spot] = e
  if (kind === 'pearl') {
    if (bot.quickBarSlot !== SLOT_ITEM) bot.setQuickBarSlot(SLOT_ITEM)
    bot.activateItem()
    bot.deactivateItem()
    return true
  }
  if (kind === 'web') return require('./terrain_actions').placeAt(bot, spot, SLOT_ITEM)
  if (kind === 'dig') {
    const p = bot.entity.position
    const [dx, dz] = SPOTS[spot]
    const block = bot.blockAt(new Vec3(Math.floor(p.x) + dx, Math.floor(p.y), Math.floor(p.z) + dz))
    if (!block || block.name !== 'cobweb') return false
    if (bot.quickBarSlot !== SLOT_SWORD) bot.setQuickBarSlot(SLOT_SWORD)
    await bot.dig(block, 'ignore')
    return true
  }
  throw new Error(`no extra ${kind}`)
}

function webCells (script) {
  const cells = []
  for (const [kind, x, y, z, w, d, h] of LAYOUTS[script] ?? []) {
    if (kind !== 'web') continue
    for (let i = 0; i < w; i++) for (let j = 0; j < d; j++) for (let k = 0; k < h; k++) cells.push([x + i, y + k, z + j])
  }
  if (script === 'web_place') cells.push([1, FLOOR, 0])
  return cells
}

function fields (bot, t) {
  const { Vec3 } = require('vec3')
  let webs = 0
  for (const [x, y, z] of webCells(SCRIPT)) if (bot.blockAt(new Vec3(CX + x, y, z))?.name === 'cobweb') webs++
  const pearl = Object.values(bot.entities).find(e => e.name === 'ender_pearl')
  return {
    webs, inweb: bot.entity.isInWeb ? 1 : 0,
    px: pearl ? r3(pearl.position.x - CX) : null, py: pearl ? r3(pearl.position.y) : null, pz: pearl ? r3(pearl.position.z) : null
  }
}

function act (script, st, x, y, z, yaw, ground, hp) {
  const n = st.n
  st.n = n + 1
  const a = [0, 0, 0, 0, 6, 5, 0, 0, n === 0 ? 1 : 0, 0, 0]
  let extra = null
  if (script.startsWith('pearl')) {
    if (n === PEARL_STEP && !st.done) {
      extra = ['pearl', 0]
      st.done = true
    }
  } else if (script === 'web_walk') {
    a[0] = 1
    if (n >= JUMP_FROM_STEP) a[3] = 1
  } else if (script === 'web_head') {
    a[0] = 1
  } else if (script === 'web_place') {
    if (n === WEB_PLACE_STEP) extra = ['web', 0]
    else if (n > WEB_PLACE_STEP + 2) a[0] = 1
  } else if (script === 'web_cut') {
    if (n === 0) a[8] = 2
    if (n === DIG_STEP) extra = ['dig', 0]
  } else if (script === 'web_water') {
    if (n === WATER_STEP) extra = ['water', 0]
  } else {
    throw new Error(`no script ${script}`)
  }
  return [a, extra]
}

module.exports = { SCRIPTS, TICKS, CEILING, FLOOR, LAYOUTS, START, KIT, PITCH, startY, newState, items, setup, extra, fields, act }

if (require.main === module && process.argv.includes('--check')) {
  let input = ''
  process.stdin.on('data', c => { input += c })
  process.stdin.on('end', () => {
    const out = JSON.parse(input).map(({ script, states }) => {
      const st = newState()
      return states.map(s => act(script, st, ...s))
    })
    process.stdout.write(JSON.stringify(out))
  })
}
