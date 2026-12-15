// A second player for the bench, so the live report has a real body to describe.
//
// Why a target and not an opponent, for the first live round. The whole live path has never run against a
// real server: the client, the JSON contract, the policy process, the action application and the round
// boundary have only ever been exercised against a fake client. What is being checked first is whether the
// fighter joins, reports 95 fields with nothing falling back, gets a 12 head action back and applies it, tick
// after tick, with a real body in front of it. A body that stands still is the right thing to check that
// against, because every field about the enemy is then a known quantity.
//
// It takes a kit so the fighter sees a UHC opponent rather than an empty one, and it does not fight back
// unless --fight is given, in which case it swings when the fighter is close, which is a crude sparring
// partner and not a measurement.
//
//   node bench_target.js [--host 127.0.0.1] [--port 25566] [--user target] [--x 70] [--z 64] [--fight]

const mineflayer = require('mineflayer')

function arg (name, fallback) {
  const at = process.argv.indexOf('--' + name)
  return at > 0 && process.argv[at + 1] && !process.argv[at + 1].startsWith('--')
    ? process.argv[at + 1]
    : fallback
}
const flag = name => process.argv.includes('--' + name)

const HOST = arg('host', '127.0.0.1')
const PORT = Number(arg('port', '25566'))
const USER = arg('user', 'target')
const X = Number(arg('x', '70'))
const Z = Number(arg('z', '64'))
const FIGHT = flag('fight')
const RIVAL = arg('rival', 'uhcfighter')

const bot = mineflayer.createBot({ host: HOST, port: PORT, username: USER, auth: 'offline' })

bot.once('spawn', () => {
  console.log('%s joined at %s', USER, bot.entity.position)
  // Stand where the simulator's arena is, and carry a UHC kit so the fighter reads a real opponent.
  bot.chat('/gamemode survival')
  bot.chat(`/tp ${X} 65 ${Z}`)
  const kit = [
    'diamond_sword', 'diamond_axe', 'shield', 'bow', 'arrow 8',
    'golden_apple 4', 'water_bucket', 'cobblestone 64', 'cobweb 4', 'ender_pearl 2', 'fishing_rod'
  ]
  for (const item of kit) bot.chat(`/give ${USER} ${item}`)
  for (const piece of ['diamond_helmet', 'diamond_chestplate', 'diamond_leggings', 'diamond_boots']) {
    bot.chat(`/give ${USER} ${piece}`)
  }
  console.log('%s is standing at %d 65 %d with a kit, fighting back: %s', USER, X, Z, FIGHT)
})

let ticks = 0
bot.on('physicsTick', () => {
  ticks++
  if (!FIGHT) return
  const rival = bot.players[RIVAL]?.entity
  if (!rival) return
  bot.lookAt(rival.position.offset(0, 1.2, 0), true)
  const gap = rival.position.distanceTo(bot.entity.position)
  bot.setControlState('forward', gap > 3.0)
  if (gap <= 3.2 && ticks % 12 === 0) bot.attack(rival)
})

bot.on('death', () => console.log('%s died at tick %d', USER, ticks))
bot.on('kicked', why => console.log('%s was kicked: %s', USER, String(why).slice(0, 200)))
bot.on('error', err => console.log('%s error: %s', USER, err.message || String(err)))
bot.on('end', () => { console.log('%s left after %d ticks', USER, ticks); process.exit(0) })

// So a bench script can stop it cleanly.
process.on('SIGTERM', () => { try { bot.quit() } catch {} process.exit(0) })
