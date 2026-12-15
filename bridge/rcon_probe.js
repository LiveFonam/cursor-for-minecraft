// Runs whatever commands are given, one per argument after the options, and prints each reply verbatim.
// It exists because `gamerule` and `execute` came back as syntax errors over RCON while `setworldspawn` and
// `time set` worked, and a guess about why is worth less than the server's own answer.
//
//   RCON_PASSWORD=<rcon.password> node rcon_probe.js "gamerule naturalRegeneration" "data get block 64 64 64" ...
//
// RCON_HOST and RCON_PORT default to 127.0.0.1 and 25576. RCON_PASSWORD has no default.

const path = require('path')
const { Rcon } = require(path.join(__dirname, 'rcon.js'))

async function main () {
  const commands = process.argv.slice(2).filter(a => !a.startsWith('--'))
  if (!process.env.RCON_PASSWORD) throw new Error('RCON_PASSWORD is not set. Set it to the rcon.password in the server.properties of the server')
  const rcon = new Rcon(process.env.RCON_HOST || '127.0.0.1', Number(process.env.RCON_PORT || 25576), process.env.RCON_PASSWORD)
  await rcon.connect()
  for (const command of commands) {
    let reply
    try {
      reply = await rcon.send(command)
    } catch (err) {
      reply = 'THREW ' + (err.message || String(err))
    }
    console.log('> ' + command)
    console.log('  ' + String(reply || '(empty reply)').split('\n').join('\n  '))
  }
  rcon.close()
}

main().catch(err => { console.error(err.message || String(err)); process.exit(1) })
