// Prepares the bench server over RCON, so a live round needs nobody at a keyboard.
//
// What it sets and why each one. The world spawn goes to the middle of the simulator's 128 by 128 footprint,
// because the live arena is a simulator world of that size and a body outside it reads as standing in
// nothing. Natural regeneration goes off, which is what the UHC in ultra hardcore means and what the trained
// fighter has only ever seen. The daylight cycle stops at noon so sight does not change under it, and mob
// spawning is off so a round is 2 players and nothing else.
//
// It then reads 3 blocks back. The training flat world is stone with its top layer at y 64 and bedrock at the
// world floor, so if those checks do not match, the live block inputs are describing terrain that is not
// there and the bench is worthless before it starts.
//
//   node bench_setup.js [--host 127.0.0.1] [--port 25576] [--password <rcon.password>] [--x 64] [--z 64]
//
// The password comes from --password or the RCON_PASSWORD environment variable. There is no default.

const path = require('path')
const { Rcon } = require(path.join(__dirname, 'rcon.js'))

function arg (name, fallback) {
  const at = process.argv.indexOf('--' + name)
  return at > 0 && process.argv[at + 1] ? process.argv[at + 1] : fallback
}

function oneLine (text) {
  return String(text || '').trim().split('\n').join(' ').slice(0, 100)
}

async function main () {
  const host = arg('host', '127.0.0.1')
  const port = Number(arg('port', '25576'))
  const password = arg('password', process.env.RCON_PASSWORD)
  if (!password) throw new Error('no RCON password. Pass --password or set RCON_PASSWORD to the rcon.password in server.properties')
  const x = Number(arg('x', '64'))
  const z = Number(arg('z', '64'))

  const rcon = new Rcon(host, port, password)
  await rcon.connect()

  const commands = [
    'setworldspawn ' + x + ' 65 ' + z,
    'gamerule naturalRegeneration false',
    'gamerule doDaylightCycle false',
    'gamerule doMobSpawning false',
    'gamerule doWeatherCycle false',
    'gamerule spawnRadius 0',
    'time set noon',
    'weather clear',
    'difficulty normal'
  ]
  for (const command of commands) {
    const reply = await rcon.send(command)
    console.log(command.padEnd(38) + '  ' + (oneLine(reply) || '(no reply)'))
  }

  console.log()
  console.log('reading the world back, each line should report a time if the block matched')
  const checks = [
    ['stone at y 64 ', 'execute if block ' + x + ' 64 ' + z + ' minecraft:stone run time query daytime'],
    ['air at y 65   ', 'execute if block ' + x + ' 65 ' + z + ' minecraft:air run time query daytime'],
    ['bedrock at -64', 'execute if block ' + x + ' -64 ' + z + ' minecraft:bedrock run time query daytime']
  ]
  let matched = 0
  for (const [label, command] of checks) {
    const reply = oneLine(await rcon.send(command))
    const ok = /\d/.test(reply)
    if (ok) matched++
    console.log('  ' + label + '  ' + (ok ? 'matches' : 'DOES NOT MATCH') + '   ' + (reply || '(no reply)'))
  }
  console.log()
  console.log(matched === checks.length
    ? 'the bench world matches the flat world the fighter trained on'
    : 'the bench world does NOT match the training world, so the block inputs would be wrong')
  rcon.close()
  process.exit(matched === checks.length ? 0 : 1)
}

main().catch(err => { console.error(err.message || String(err)); process.exit(2) })
