// The player against player probes of combatsim/probes_pvp.py, line for line, for the real side (bridge/simreal_pvp.js).
// combatsim/probepvptest.py feeds both the same states and checks they choose the same actions:
//   node bridge/probes_pvp.js --check < states.json   (prints one action per state)

const YAW_STEPS = [-90, -45, -20, -10, -4, -1.5, 0, 1.5, 4, 10, 20, 45, 90, 180, -0.5, 0.5, -0.25, 0.25]
const PITCH_STEPS = [-40, -20, -8, -3, -1, 0, 1, 3, 8, 20, 40, -0.5, 0.5, -0.25, 0.25]
const SCRIPTS = ['sprint_hit', 'crit', 'sprint_reset', 'shield_axe', 'sword',
  'bow_still', 'bow_walk', 'bow_strafe', 'bow_shield', 'xbow_still', 'xbow_strafe', 'xbow_shield',
  'rod_pull', 'rod_miss']
const MELEE = SCRIPTS.slice(0, 5)
const RANGED = SCRIPTS.slice(5, 12)
// The fishing rod (uhc_items.py): A casts at step 2 and reels at step 12 through st.extra = 'rod', B stands still
const ROD = SCRIPTS.slice(12)
const ROD_CAST_STEP = 2
const ROD_REEL_STEP = 12
const TICKS = 300
const STEPS = TICKS / 2
const START = {}
for (const s of MELEE) START[s] = [[6.0, 0.0], [-6.0, 0.0]]
for (const s of RANGED) START[s] = [[7.0, 0.0], [-7.0, 0.0]]
START.rod_pull = [[2.5, 0.0], [-2.5, 0.0]]
START.rod_miss = [[6.0, 0.0], [-6.0, 0.0]]
const FLOOR = 100.0
const TURN_IDS = [...Array(14).keys()]
const CHARGE_STEPS = 10
const SWORD_CHARGE_STEPS = 7
const REACH_IN = 2.8
const NEAR = 2.0
const BACK_OFF_STEPS = 10
const DRAW_STEPS = 11
const LOAD_STEPS = 14
const WAIT_STEPS = 8
const WALK_STEPS = 20
const STRAFE_STEPS = 15
const SHOTS = 6
const PITCH_IDS = [...Array(11).keys()]
const EYE = 1.62
const CHEST = 0.9
const AIM_AT = 1.2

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

function pitchId (err) {
  let best = 5
  let bestGap = null
  for (const i of PITCH_IDS) {
    const gap = Math.abs(err - rad(PITCH_STEPS[i]))
    if (bestGap === null || gap < bestGap) { best = i; bestGap = gap }
  }
  return best
}

function weaponSlot (script) {
  if (script === 'sword') return 2
  if (script.startsWith('bow')) return 4
  if (script.startsWith('xbow')) return 3
  return 1
}

const newState = () => ({ n: 0, last: -100, phase: 'in', until: 0, py: 0.0, jumped: false, shots: 0 })

function shooting (bow, st, n, a) {
  if (n === 0 || st.shots >= SHOTS) return
  if (st.phase === 'in') {
    st.phase = 'hold'
    st.until = n + (bow ? DRAW_STEPS : LOAD_STEPS)
  }
  const ph = st.phase
  if (ph === 'hold') {
    a[7] = 1
    if (n + 1 >= st.until) st.phase = 'release'
  } else if (ph === 'release') {
    if (bow) {
      st.shots += 1
      st.phase = 'wait'
      st.until = n + WAIT_STEPS
    } else {
      st.phase = 'fire'
    }
  } else if (ph === 'fire') {
    a[7] = 1
    st.shots += 1
    st.phase = 'wait'
    st.until = n + WAIT_STEPS
  } else if (ph === 'wait' && n >= st.until) {
    a[7] = 1
    st.phase = 'hold'
    st.until = n + (bow ? DRAW_STEPS : LOAD_STEPS)
  }
}

function targetAct (script, n, a) {
  if (script === 'shield_axe' || script === 'bow_shield' || script === 'xbow_shield') {
    a[7] = 1
  } else if (script === 'bow_walk') {
    a[0] = Math.floor(n / WALK_STEPS) % 2 === 0 ? 1 : 2
  } else if (script === 'bow_strafe' || script === 'xbow_strafe') {
    a[1] = Math.floor(n / STRAFE_STEPS) % 2 === 0 ? 1 : 2
  }
  return a
}

function act (script, side, st, x, y, z, yaw, pitch, ox, oy, oz) {
  const n = st.n
  st.n = n + 1
  const d = Math.hypot(ox - x, oz - z)
  const a = [0, 0, 0, 0, 6, 5, 0, 0, 0, 0, 0]
  a[4] = turnId(wrap(faceYaw(x, z, ox, oz) - yaw))
  if (n === 0) a[8] = side === 0 ? weaponSlot(script) : 1
  if (side === 1) return targetAct(script, n, a)
  const ready = n - st.last >= (script === 'sword' ? SWORD_CHARGE_STEPS : CHARGE_STEPS)
  if (script === 'sprint_hit' || script === 'shield_axe') {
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
  } else if (script === 'crit') {
    a[5] = pitchId(Math.atan2(oy + CHEST - (y + EYE), d) - pitch)
    if (st.jumped) {
      const falling = y < st.py
      st.py = y
      if (falling && y > FLOOR + 0.3) {
        a[6] = 1
        st.last = n
        st.jumped = false
      } else if (y <= FLOOR + 1e-6) {
        st.jumped = false
      }
    } else if (d > 2.6) {
      a[0] = 1
    } else if (ready && d < REACH_IN) {
      a[3] = 1
      st.jumped = true
      st.py = y
    }
  } else if (script === 'sprint_reset') {
    if (st.phase === 'tap') {
      st.phase = 'in'
    } else {
      if (d < NEAR) {
        a[0] = 2
      } else {
        a[0] = 1
        a[2] = 1
      }
      if (ready && NEAR <= d && d < REACH_IN) {
        a[6] = 1
        st.last = n
        st.phase = 'tap'
      }
    }
  } else if (script === 'sword') {
    if (d > 2.6) a[0] = 1
    else if (d < NEAR) a[0] = 2
    if (ready && d < REACH_IN) {
      a[6] = 1
      st.last = n
    }
  } else if (RANGED.includes(script)) {
    a[5] = pitchId(Math.atan2(oy + AIM_AT - (y + EYE), d) - pitch)
    shooting(script.startsWith('bow'), st, n, a)
  } else if (ROD.includes(script)) {
    if (n === ROD_CAST_STEP || n === ROD_REEL_STEP) st.extra = 'rod'
  } else {
    throw new Error(`no script ${script}`)
  }
  return a
}

module.exports = { SCRIPTS, MELEE, RANGED, TICKS, STEPS, START, act, newState, faceYaw, weaponSlot }

if (require.main === module && process.argv.includes('--check')) {
  // Input: [{script, side, states: [[x, y, z, yaw, pitch, ox, oy, oz], ...]}, ...], each list played in order from a fresh state
  let input = ''
  process.stdin.on('data', c => { input += c })
  process.stdin.on('end', () => {
    const out = JSON.parse(input).map(({ script, side, states }) => {
      const st = newState()
      return states.map(s => act(script, side, st, ...s))
    })
    process.stdout.write(JSON.stringify(out))
  })
}
