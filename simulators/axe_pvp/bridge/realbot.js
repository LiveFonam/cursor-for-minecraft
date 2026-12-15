// The real game side's shared pieces: the server settings, the arena layout, the two test mobs, and a mineflayer bot
// with the two fixes mineflayer 4.39 needs on a 1.21.11 server.
//
// The settings come from config.json at the top of the repo (copy config.example.json), or from the file named by
// MCSIM_CONFIG: host, port, rcon_port, rcon_password and version. Use a server you run yourself, in offline mode, with
// RCON (remote console) turned on in server.properties.

const fs = require('fs')
const path = require('path')
require('./patch-physics')
const mineflayer = require('mineflayer')
const { fixSprintPackets } = require('./sprint_fix')

// Arena i is centred on x = i times ARENA_SPACING, z = 0, its floor at y 99, 31 by 31 blocks inside its walls
const ARENA_SPACING = 64
const HALF = 15
// The blocks a placed block or a bucket may be used on in adventure mode (the floor tiles, pillars and cobblestone)
const PLACE_ON = JSON.stringify(['yellow_concrete', 'black_concrete', 'stone_bricks', 'cobblestone'])

function loadConfig () {
  const file = process.env.MCSIM_CONFIG ?? path.join(__dirname, '..', 'config.json')
  if (!fs.existsSync(file)) {
    throw new Error(`no server settings at ${file}: copy config.example.json to config.json and fill it in`)
  }
  return JSON.parse(fs.readFileSync(file, 'utf8'))
}

// Protection III on each armor piece
const PROT3 = ',components:{"minecraft:enchantments":{"minecraft:protection":3}}'

// Zombie apex and Gad: 17 health, attack damage 6 plus the diamond axe's 8, Protection III diamond armor, and the axe's
// attack_range component at 2.0, which gives a mob a reach of 2.0 plus both hit box margins (2.6 centre to centre along
// an axis). They differ only in their walking attribute
function mobNbt (tag, speed) {
  const AXE_REACH = ',components:{"minecraft:attack_range":{max_reach:2.0f}}'
  return `{Tags:["${tag}"],PersistenceRequired:1b,IsBaby:0b,CanPickUpLoot:0b,Health:17.0f,` +
    `attributes:[{id:"minecraft:max_health",base:17.0d},{id:"minecraft:attack_damage",base:6.0d},` +
    `{id:"minecraft:movement_speed",base:${speed.toFixed(4)}d}],` +
    `equipment:{mainhand:{id:"minecraft:diamond_axe",count:1${AXE_REACH}},` +
    `head:{id:"minecraft:diamond_helmet",count:1${PROT3}},chest:{id:"minecraft:diamond_chestplate",count:1${PROT3}},` +
    `legs:{id:"minecraft:diamond_leggings",count:1${PROT3}},feet:{id:"minecraft:diamond_boots",count:1${PROT3}}},` +
    'drop_chances:{mainhand:0.0f,head:0.0f,chest:0.0f,legs:0.0f,feet:0.0f}}'
}

// The walking attribute for a ground speed in blocks a second: a plain zombie walks 2.42 at 0.23 on this version, and
// the ground speed goes with the attribute squared
function gadAttr (blocksPerSecond) {
  return 0.23 * Math.sqrt(blocksPerSecond / 2.42)
}

const MOB_NBT = {
  apex: mobNbt('mcsim_apex', 0.2434), // 12% faster than a plain zombie on the ground
  gad: mobNbt('mcsim_gad', gadAttr(3.5)) // 3.5 blocks a second
}

function makeBot (username, config = loadConfig()) {
  return new Promise((resolve, reject) => {
    const bot = mineflayer.createBot({
      host: config.host,
      port: config.port,
      username,
      version: config.version,
      auth: 'offline',
      viewDistance: 'tiny',
      checkTimeoutInterval: 60000
    })
    bot.once('spawn', () => {
      // Since 1.21.9 the velocity packet already carries blocks a tick, while mineflayer 4.39 still divides it by
      // 8000 as for older versions, so a hit would not move the bot at all. Registered after spawn, so it runs after
      // mineflayer's own handler and wins
      bot._client.on('entity_velocity', p => {
        const e = bot.entities[p.entityId]
        if (e) e.velocity.set(p.velocity.x, p.velocity.y, p.velocity.z)
      })
      fixSprintPackets(bot)
      bot.on('kicked', reason => {
        console.error(`${username} was kicked: ${JSON.stringify(reason)}`)
        process.exit(3)
      })
      bot.on('end', reason => {
        if (reason !== 'closing') {
          console.error(`${username} disconnected: ${reason}`)
          process.exit(3)
        }
      })
      resolve(bot)
    })
    bot.once('kicked', reason => reject(new Error(`${username} kicked while joining: ${JSON.stringify(reason)}`)))
    bot.once('error', reject)
  })
}

module.exports = { ARENA_SPACING, HALF, PLACE_ON, MOB_NBT, gadAttr, loadConfig, makeBot }
