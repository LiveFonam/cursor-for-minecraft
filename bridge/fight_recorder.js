'use strict'
// 3D fight recorder for the live UHC bench. One JSON line per event into <dir>/<time>-<opponent>.jsonl, enough for a replay viewer to rebuild the
// fight: the arena blocks at the start of each round, both players every tick (position, look, health, held and off
// hand item, item in use), arrows in flight, swings, hits, and every block placed or broken (cobblestone, water,
// lava, cobweb).
//
//   const rec = new FightRecorder(bot, dir, { opponent, model })
//   rec.startRound(n, enemyEntity)   after the countdown, scans the arena
//   rec.tick(enemyEntity, enemyHealth)   every physics tick while the round is open
//   rec.act(action)   after every decision, the 12 head action
//   rec.endRound(outcome, myHealth, theirHealth)
//   rec.close()   returns a promise that settles once the file is flushed

const fs = require('fs')
const path = require('path')

const SCAN_RADIUS = 20
const SCAN_BELOW = 3
const SCAN_ABOVE = 10
const ARROW_RANGE = 40

const r2 = x => Math.round(x * 100) / 100

class FightRecorder {
  constructor (bot, dir, meta) {
    this.bot = bot
    fs.mkdirSync(dir, { recursive: true })
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
    this.file = path.join(dir, stamp + '-' + (meta.opponent || 'player') + '.jsonl')
    this.out = fs.createWriteStream(this.file, { flags: 'a' })
    this.t = 0
    this.open = false
    this.write({ type: 'meta', version: 1, bot: bot.username, ...meta, started: new Date().toISOString() })
    console.log('recording the fight in 3D to %s', this.file)

    bot.on('blockUpdate', (oldBlock, newBlock) => {
      if (!this.open || !newBlock) return
      if (oldBlock && oldBlock.name === newBlock.name) return
      const p = newBlock.position
      this.write({ type: 'block', t: this.t, x: p.x, y: p.y, z: p.z, name: newBlock.name })
    })
    // The server never echoes a client's own swing back to it, so the bot's swings are taken from swingArm itself,
    // which bot.attack calls (the first recording showed the bot with 0 swings).
    // bot.attack swings through mineflayer's own internal function, so both entry points are wrapped, and a swing
    // logged by attack is not logged twice by the swingArm it may call.
    const swingArm = bot.swingArm.bind(bot)
    const attack = bot.attack.bind(bot)
    let inAttack = false
    bot.swingArm = (...args) => {
      if (this.open && !inAttack) this.write({ type: 'swing', t: this.t, who: 'bot' })
      return swingArm(...args)
    }
    bot.attack = (target, swing = true, ...rest) => {
      if (this.open && swing) this.write({ type: 'swing', t: this.t, who: 'bot' })
      inAttack = true
      try { return attack(target, swing, ...rest) } finally { inAttack = false }
    }
    bot.on('entitySwingArm', entity => {
      if (!this.open) return
      this.write({ type: 'swing', t: this.t, who: this.who(entity) })
    })
    bot.on('entityHurt', entity => {
      if (!this.open) return
      this.write({ type: 'hurt', t: this.t, who: this.who(entity) })
    })
  }

  who (entity) {
    if (entity === this.bot.entity) return 'bot'
    if (entity && entity.username) return 'player'
    return entity && entity.name ? entity.name : 'other'
  }

  write (row) {
    try { this.out.write(JSON.stringify(row) + '\n') } catch (_) {}
  }

  // [x, y, z, yaw, pitch, health, held, offhand, using]
  pose (entity, health, isBot) {
    if (!entity || !entity.position) return null
    const p = entity.position
    const held = isBot ? this.bot.heldItem : entity.heldItem
    const eq = entity.equipment || []
    const off = isBot ? this.bot.inventory.slots[45] : eq[1]
    let using = 0
    if (isBot) using = this.bot.usingHeldItem ? 1 : 0
    else if (entity.metadata && typeof entity.metadata[8] === 'number') using = entity.metadata[8] & 1
    return [r2(p.x), r2(p.y), r2(p.z), r2(entity.yaw), r2(entity.pitch), r2(health ?? 0),
      held ? held.name : null, off ? off.name : null, using]
  }

  startRound (n, enemyEntity) {
    this.t = 0
    this.open = true
    const me = this.bot.entity.position
    const them = enemyEntity && enemyEntity.position ? enemyEntity.position : me
    const cx = Math.floor((me.x + them.x) / 2)
    const cz = Math.floor((me.z + them.z) / 2)
    const cy = Math.floor(Math.min(me.y, them.y))
    const blocks = []
    const { Vec3 } = require('vec3')
    for (let x = cx - SCAN_RADIUS; x <= cx + SCAN_RADIUS; x++) {
      for (let z = cz - SCAN_RADIUS; z <= cz + SCAN_RADIUS; z++) {
        for (let y = cy - SCAN_BELOW; y <= cy + SCAN_ABOVE; y++) {
          const b = this.bot.blockAt(new Vec3(x, y, z), false)
          if (b && b.name !== 'air' && b.name !== 'cave_air' && b.name !== 'void_air') blocks.push([x, y, z, b.name])
        }
      }
    }
    this.write({ type: 'round', n, blocks })
  }

  tick (enemyEntity, enemyHealth) {
    if (!this.open) return
    this.t++
    const arrows = []
    for (const e of Object.values(this.bot.entities)) {
      if (e.name !== 'arrow' && e.name !== 'spectral_arrow') continue
      if (e.position.distanceTo(this.bot.entity.position) > ARROW_RANGE) continue
      arrows.push([e.id, r2(e.position.x), r2(e.position.y), r2(e.position.z)])
    }
    const row = { t: this.t, bot: this.pose(this.bot.entity, this.bot.health, true), player: this.pose(enemyEntity, enemyHealth, false) }
    if (arrows.length) row.arrows = arrows
    this.write(row)
  }

  // One row per decision (for fight_audit.py): the item head (index 11, 0 none, 1 golden_apple, 2 water_bucket,
  // 3 lava_bucket, 4 empty bucket, 5 cobweb, 6 block, 7 pearl, 8 rod), the use press (index 7) and the whole 12 head
  // action. A use press with a cobweb and no web appearing after it is the plainest sign a placement does nothing live.
  act (action, script = null) {
    if (!this.open || !action) return
    const a = Array.from(action, v => Number(v))
    this.write({ type: 'act', t: this.t, who: 'bot', item: a[11] ?? 0, use: a[7] ?? 0, script, a })
  }

  endRound (outcome, myHealth, theirHealth) {
    if (!this.open) return
    this.write({ type: 'end', t: this.t, outcome, botHealth: r2(myHealth ?? 0), playerHealth: r2(theirHealth ?? 0) })
    this.open = false
  }

  close () {
    this.open = false
    // `closed` settles once every row is on disk, so an audit started after it reads the whole file
    this.closed = new Promise(resolve => {
      try { this.out.end(resolve) } catch (_) { resolve() }
    })
    return this.closed
  }
}

module.exports = { FightRecorder }
