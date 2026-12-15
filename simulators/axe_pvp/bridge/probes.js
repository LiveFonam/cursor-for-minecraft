// The 5 scripted bots of combatsim/probes.py, line for line, for the real side (bridge/simreal.js).
// combatsim/probetest.py feeds both the same states and checks they choose the same actions:
//   node bridge/probes.js --check < states.json   (prints one action per state)

const YAW_STEPS = [-90, -45, -20, -10, -4, -1.5, 0, 1.5, 4, 10, 20, 45, 90, 180, -0.5, 0.5, -0.25, 0.25]
const SCRIPTS = ['still', 'backwards', 'circle', 'shield', 'sprint_hit']
const MOBS = ['apex', 'gad']
const TICKS = 300
const START = {}
for (const s of SCRIPTS) START[s] = [[6.0, 0.0], [-6.0, 0.0]]
START.backwards = [[-9.0, 0.0], [-13.0, 0.0]]
const TURN_IDS = [...Array(14).keys()]
const CHARGE_STEPS = 10
const REACH_IN = 2.8
const CIRCLE = [2.7, 3.3]
const BACK_OFF_STEPS = 10

const rad = d => d * Math.PI / 180
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a))
const faceYaw = (bx, bz, mx, mz) => Math.atan2(-(mx - bx), -(mz - bz))

function turnId (err) {
  let best = 6
  let bestGap = null
  for (const i of TURN_IDS) {
    const gap = Math.abs(wrap(err - rad(YAW_STEPS[i])))
    if (bestGap === null || gap < bestGap) { best = i; bestGap = gap }
  }
  return best
}

const newState = () => ({ n: 0, last: -100, phase: 'in', until: 0, lowered: false })

function act (script, st, bx, bz, yaw, mx, mz) {
  const n = st.n
  st.n = n + 1
  const d = Math.hypot(mx - bx, mz - bz)
  const turn = turnId(wrap(faceYaw(bx, bz, mx, mz) - yaw))
  const a = [0, 0, 0, 0, 6, 5, 0, 0, n === 0 ? 1 : 0, 0, 0]
  const ready = n - st.last >= CHARGE_STEPS
  if (script === 'still') {
    a[4] = turn
  } else if (script === 'backwards') {
    a[0] = 2
  } else if (script === 'circle') {
    a[4] = turn
    a[1] = 1
    a[0] = d > CIRCLE[1] ? 1 : (d < CIRCLE[0] ? 2 : 0)
  } else if (script === 'shield') {
    a[4] = turn
    if (st.lowered) {
      a[6] = 1
      st.last = n
      st.lowered = false
    } else if (ready && d < REACH_IN) {
      st.lowered = true
    } else {
      a[7] = 1
    }
  } else if (script === 'sprint_hit') {
    a[4] = turn
    if (st.phase === 'out' && n >= st.until) st.phase = 'in'
    if (st.phase === 'in') {
      a[0] = 1
      a[2] = 1
      if (ready && d < REACH_IN) {
        a[6] = 1
        st.last = n
        st.phase = 'out'
        st.until = n + BACK_OFF_STEPS
      }
    } else {
      a[0] = 2
    }
  } else {
    throw new Error(`no script ${script}`)
  }
  return a
}

module.exports = { SCRIPTS, MOBS, TICKS, START, act, newState, faceYaw }

if (require.main === module && process.argv.includes('--check')) {
  // Input: [{script, states: [[bx, bz, yaw, mx, mz], ...]}, ...], each list played in order from a fresh state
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
