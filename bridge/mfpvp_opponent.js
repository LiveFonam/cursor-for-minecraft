// The real mineflayer-pvp bot (PrismarineJS/mineflayer-pvp) as a live opponent for the UHC bench.
//
// The fidelity benchmark: the same UHC fighter against the same open source bot, here on a real PaperMC server and in
// the simulator through its port (fighter/src/fighter/open_bots.py mineflayer_pvp). The bench kits and heals both
// players each round. This bot holds the sword and attacks the fighter with the plugin's own logic, respawns by itself
// and re-targets after every death.
//
//   node mfpvp_opponent.js [--host 127.0.0.1] [--port 25566] [--user mfpvp] [--rival uhcfighter]
//
// mineflayer-pvp is not a dependency of this bridge. Install it here (npm install mineflayer-pvp), or point
// MINEFLAYER_PVP_MODULES at a node_modules folder that has both mineflayer-pvp and mineflayer-pathfinder.

const path = require('path')
const PVP_MODULES = process.env.MINEFLAYER_PVP_MODULES
const fromModules = name => require(PVP_MODULES ? path.join(PVP_MODULES, name) : name)
const mineflayer = require('mineflayer')
const { pathfinder } = fromModules('mineflayer-pathfinder')
const pvp = fromModules('mineflayer-pvp').plugin

function arg (name, fallback) {
  const at = process.argv.indexOf('--' + name)
  return at > 0 && process.argv[at + 1] ? process.argv[at + 1] : fallback
}
const RIVAL = arg('rival', 'uhcfighter')
const bot = mineflayer.createBot({
  host: arg('host', '127.0.0.1'), port: Number(arg('port', '25566')), username: arg('user', 'mfpvp'), auth: 'offline'
})
bot.loadPlugin(pathfinder)
bot.loadPlugin(pvp)

async function holdSword () {
  const sword = bot.inventory.items().find(i => i.name.endsWith('_sword'))
  if (sword && bot.heldItem?.name !== sword.name) {
    try { await bot.equip(sword, 'hand') } catch {}
  }
}

setInterval(async () => {
  if (!bot.entity) return
  await holdSword()
  const rival = bot.players[RIVAL]?.entity
  if (rival && bot.pvp.target !== rival) bot.pvp.attack(rival)
}, 500)

bot.on('spawn', () => console.log('mfpvp spawned'))
bot.on('death', () => { console.log('mfpvp died'); bot.pvp.stop() })
bot.on('kicked', r => console.log('kicked', r))
bot.on('end', () => { console.log('mfpvp left'); process.exit(0) })
