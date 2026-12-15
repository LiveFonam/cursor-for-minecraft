// The scripted bots of combatsim/probes_terrain.py, line for line, for the real side (bridge/simterrain.js).
// combatsim/terrainprobetest.py feeds both the same states and checks they choose the same actions:
//   node bridge/probes_terrain.js --check < states.json   (prints one [action, extra] per state)

const SCRIPTS = ['step', 'step_z', 'slab', 'hole', 'fall4', 'fall8', 'fall12', 'clutch', 'pool', 'lava', 'fire', 'place8', 'lava_bucket']
const TICKS = 300
const CEILING = 118
const FLOOR = 100
const TOWER = { fall4: 4, fall8: 8, fall12: 12, clutch: 12 }
const EAST_YAW = -Math.PI / 2

// (kind, x, y, z, w, d, h) as terrain.py build reads them
const LAYOUTS = {
  step: [['step', 3, FLOOR, -2, 1, 5, 1]],
  step_z: [['step', -2, FLOOR, 3, 5, 1, 1]],
  slab: [['slab', 3, FLOOR, -2, 1, 5, 1]],
  hole: [['hole', 3, FLOOR - 1, -1, 2, 2, 1]],
  pool: [['hole', 3, FLOOR - 1, -2, 5, 5, 1], ['water', 3, FLOOR - 1, -2, 5, 5, 1]],
  lava: [['hole', 3, FLOOR - 1, 0, 1, 1, 1], ['lava', 3, FLOOR - 1, 0, 1, 1, 1]],
  fire: [['fire', 6, FLOOR, 0, 1, 1, 1]],
  place8: [],
  lava_bucket: []
}
for (const [name, h] of Object.entries(TOWER)) LAYOUTS[name] = [['step', -1, FLOOR, -1, 3, 3, h]]
const START = {}
for (const s of SCRIPTS) START[s] = [[0.5, 0.5], EAST_YAW]
START.step_z = [[0.5, 0.5], Math.PI]
const KIT = { place8: { blocks: 64 }, clutch: { water: 1 }, lava_bucket: { lava: 1 } }
const CLUTCH_Y = FLOOR + 2.8

const startY = script => FLOOR + (TOWER[script] ?? 0)
const newState = () => ({ n: 0, placed: 0, done: false, in_at: -1 })

function act (script, st, x, y, z, yaw, ground, hp) {
  const n = st.n
  st.n = n + 1
  const a = [0, 0, 0, 0, 6, 5, 0, 0, n === 0 ? 1 : 0, 0, 0]
  let extra = null
  if (script === 'step' || script === 'step_z' || script === 'slab') {
    a[0] = 1
    if (script !== 'slab' && n >= 30) a[3] = 1
  } else if (script === 'hole') {
    a[0] = 1
    if (n >= 40) a[3] = 1
  } else if (script === 'fall4' || script === 'fall8' || script === 'fall12') {
    a[0] = n < 15 ? 1 : 0
  } else if (script === 'clutch') {
    a[0] = n < 15 ? 1 : 0
    if (!st.done && !ground && y < CLUTCH_Y) {
      extra = ['water', 8]
      st.done = true
    }
  } else if (script === 'pool') {
    a[0] = 1
    a[2] = 1
  } else if (script === 'lava') {
    if (st.in_at < 0 && y < FLOOR - 0.05) st.in_at = n
    if (st.in_at < 0) {
      a[0] = 1
    } else if (n < st.in_at + 20) {
      a[0] = 0
    } else {
      a[0] = 1
      a[3] = 1
    }
  } else if (script === 'fire') {
    a[0] = (n < 15 || n >= 35) ? 1 : 0
  } else if (script === 'place8') {
    if (n % 5 === 0 && st.placed < 8) {
      extra = ['place', st.placed]
      st.placed += 1
    } else if (st.placed >= 8 && !st.done) {
      a[3] = 1
      if (!ground && y >= FLOOR + 1.0) {
        extra = ['place', 8]
        st.done = true
      }
    }
  } else if (script === 'lava_bucket') {
    if (n === 5) extra = ['lava', 0]
    else if (n > 5 && n <= 20) a[0] = 2
  } else {
    throw new Error(`no script ${script}`)
  }
  return [a, extra]
}

module.exports = { SCRIPTS, TICKS, CEILING, FLOOR, TOWER, EAST_YAW, LAYOUTS, START, KIT, CLUTCH_Y, startY, act, newState }

if (require.main === module && process.argv.includes('--check')) {
  // Input: [{script, states: [[x, y, z, yaw, ground, hp], ...]}, ...], each list played in order from a fresh state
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
