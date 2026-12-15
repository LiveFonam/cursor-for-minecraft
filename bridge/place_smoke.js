'use strict'
// Live smoke test for UhcFighter.placeLooked: on the bench server, away from the arena, a test bot
// places a plank on the floor 2 blocks ahead, a cobweb 2 blocks to the side, and a plank under its feet at the
// top of a jump, then reads each cell back. Prints PASS or FAIL per check, exits 1 on any FAIL.
//   RCON_PASSWORD=<rcon.password> node place_smoke.js [host] [port]
const path = require('path')
const mineflayer = require('mineflayer')
const { Vec3 } = require('vec3')
const { Rcon } = require(path.join(__dirname, 'rcon.js'))
const { UhcFighter } = require(path.join(__dirname, 'uhc.js'))

const host = process.argv[2] || '127.0.0.1'
const port = Number(process.argv[3] || 25566)
const NAME = 'placetest'
const X = 2000
const Y = 100
const Z = 2000
const wait = ms => new Promise(resolve => setTimeout(resolve, ms))
const ticks = (bot, n) => new Promise(resolve => {
  let left = n
  const on = () => { if (--left <= 0) { bot.removeListener('physicsTick', on); resolve() } }
  bot.on('physicsTick', on)
})

async function main () {
  if (!process.env.RCON_PASSWORD) throw new Error('RCON_PASSWORD is not set. Set it to the rcon.password in the server.properties of the bench server')
  const rcon = new Rcon(host, Number(process.env.RCON_PORT || 25576), process.env.RCON_PASSWORD)
  await rcon.connect()
  await rcon.send('whitelist add ' + NAME)
  await rcon.send(`forceload add ${X - 16} ${Z - 16} ${X + 16} ${Z + 16}`)
  await rcon.send(`fill ${X - 6} ${Y - 1} ${Z - 6} ${X + 6} ${Y - 1} ${Z + 6} minecraft:stone`)
  await rcon.send(`fill ${X - 6} ${Y} ${Z - 6} ${X + 6} ${Y + 6} ${Z + 6} minecraft:air`)

  const bot = mineflayer.createBot({ host, port, username: NAME, auth: 'offline', version: '1.21.11' })
  await new Promise((resolve, reject) => { bot.once('spawn', resolve); bot.once('error', reject); bot.once('kicked', r => reject(new Error('kicked ' + r))) })
  await rcon.send(`gamemode survival ${NAME}`)
  await rcon.send(`clear ${NAME}`)
  await rcon.send(`tp ${NAME} ${X + 0.5} ${Y} ${Z + 0.5} 0 0`)
  await rcon.send(`give ${NAME} oak_planks 16`)
  await rcon.send(`give ${NAME} cobweb 4`)
  await wait(1500)
  await ticks(bot, 10)

  const f = Object.create(UhcFighter.prototype)
  f.bot = bot
  let fail = 0
  const check = (label, cell, want) => {
    const b = bot.blockAt(cell)
    const ok = b && b.name === want
    console.log((ok ? 'PASS' : 'FAIL') + `  ${label}: ${cell} is ${b ? b.name : 'unloaded'}, want ${want}`)
    if (!ok) fail = 1
  }
  const hold = async name => { await bot.equip(bot.inventory.items().find(i => i.name === name), 'hand') }
  const aimAt = async point => {
    const eye = bot.entity.position.offset(0, 1.62, 0)
    const d = point.minus(eye)
    const yaw = Math.atan2(-d.x, -d.z)
    const pitch = Math.atan2(d.y, Math.hypot(d.x, d.z))
    await bot.look(yaw, pitch, true)
  }
  const place = async () => {
    f.placing = false
    f.placeCooldown = 0
    f.placeLooked(f.placeTarget())
    await ticks(bot, 10)
  }

  // 1. A plank on the floor 2 blocks north, the start of a wall or a step.
  await hold('oak_planks')
  await aimAt(new Vec3(X + 0.5, Y, Z - 1.5))
  await place()
  check('plank on the floor ahead', new Vec3(X, Y, Z - 2), 'oak_planks')

  // 2. A second plank on that plank's south side, a 2 wide wall at foot height... the side face faces the bot.
  await aimAt(new Vec3(X + 0.5, Y + 0.5, Z - 1.0))
  await place()
  check('plank against the side of the first', new Vec3(X, Y, Z - 1), 'oak_planks')

  // 3. A cobweb on the floor 2 blocks east.
  await hold('cobweb')
  await aimAt(new Vec3(X + 2.5, Y, Z + 0.5))
  await place()
  check('cobweb on the floor to the side', new Vec3(X + 2, Y, Z), 'cobweb')

  // 4. A pillar: look straight down, jump, place at the top of the jump.
  await hold('oak_planks')
  await bot.look(0, -Math.PI / 2, true)
  bot.setControlState('jump', true)
  await ticks(bot, 5)
  bot.setControlState('jump', false)
  f.placing = false
  f.placeCooldown = 0
  f.placeLooked(f.placeTarget())
  await ticks(bot, 20)
  check('pillar block under the feet', new Vec3(X, Y, Z), 'oak_planks')
  const y = bot.entity.position.y
  console.log((y >= Y + 0.99 ? 'PASS' : 'FAIL') + `  standing on the pillar: feet at y ${y.toFixed(2)}, want ${Y + 1}`)
  if (y < Y + 0.99) fail = 1

  bot.quit()
  await rcon.send('whitelist remove ' + NAME)
  await rcon.send(`fill ${X - 6} ${Y} ${Z - 6} ${X + 6} ${Y + 6} ${Z + 6} minecraft:air`)
  await rcon.send(`forceload remove ${X - 16} ${Z - 16} ${X + 16} ${Z + 16}`)
  rcon.close?.()
  process.exit(fail)
}

main().catch(err => { console.error(err); process.exit(1) })
