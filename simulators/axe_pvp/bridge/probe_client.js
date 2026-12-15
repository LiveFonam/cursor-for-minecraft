// A mineflayer bot played from the simulator's 11 number actions (combatsim/constants.py ACTION_DIMS), decoded the
// way combatsim/world.py client_act and swing model a bot client, so the probe scripts mean the same thing in both
// worlds: movement keys, a look turned in fixed steps, a hotbar slot, a swing that attacks only while the crosshair is
// on the target within 3 blocks with no block in between, the shield, the bow and the crossbow. The 11th number is
// ignored. It also counts the events the side by side reports read (swings, hits, crits, blocks, shots, arrow hits).
//
// Actions: [forward or back, left or right, sprint, jump, yaw step, pitch step, attack, use, hotbar slot, sneak, unused]

// the look in the protocol's degrees, as mineflayer's conversions give it
const toNotchianYaw = yaw => (Math.PI - yaw) * 180 / Math.PI
const toNotchianPitch = pitch => -pitch * 180 / Math.PI

const REACH = 3.0
const EYE = 1.62
const PLAYER_W = 0.6
const PLAYER_H = 1.8
// A raise the server refused (the shield still on its item cooldown) leaves our hand inactive: after this many ticks
// the client follows the server and lowers it, so the next action asks again
const SHIELD_RESYNC_TICKS = 4
const YAW_STEPS = [-90, -45, -20, -10, -4, -1.5, 0, 1.5, 4, 10, 20, 45, 90, 180, -0.5, 0.5, -0.25, 0.25]
const PITCH_STEPS = [-40, -20, -8, -3, -1, 0, 1, 3, 8, 20, 40, -0.5, 0.5, -0.25, 0.25]
const IDLE_ACTION = [0, 0, 0, 0, YAW_STEPS.indexOf(0), PITCH_STEPS.indexOf(0), 0, 0, 0, 0, 0]
const SLOT_AXE = 0
const SLOT_SWORD = 1
const SLOT_CROSSBOW = 2
const SLOT_BOW = 3
const BOW_FULL_TICKS = 20
const BOW_MIN_TICKS = 4 // from 4 client ticks the server always shoots, a shorter draw is cancelled
const CROSSBOW_CHARGE_TICKS = 25
const ARROWS = 6
const DESYNC_TICKS = 20
const CHARGE_TICKS = { axe: 20, sword: 12.5, crossbow: 5, bow: 5, none: 5 }
const THREAT_REACH = 4.5
// mineflayer's sound table is one entry off for 1.21.11 (a hit on a raised shield arrives one id after the one the
// table gives item.shield.block), so the raw id is shifted before the lookup
const SOUND_ID_SHIFT = 1

const rad = d => d * Math.PI / 180
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v))
const freshEvents = () => ({
  swings: 0, hits: 0, crits: 0, blocked: 0, shieldBreaks: 0, myBlocks: 0, myShieldBroken: 0, shots: 0,
  arrowHits: 0, arrowHitMe: 0, arrowsBlocked: 0, arrowsWasted: 0, loads: 0
})

function weaponOf (item) {
  if (!item) return 'none'
  if (item.name.endsWith('_axe')) return 'axe'
  if (item.name.endsWith('_sword')) return 'sword'
  if (item.name === 'crossbow') return 'crossbow'
  if (item.name === 'bow') return 'bow'
  return 'none'
}

// Distance along the ray to the box, or null on a miss (the slab method)
function rayBox (origin, dir, min, max) {
  let tmin = -Infinity
  let tmax = Infinity
  for (const k of ['x', 'y', 'z']) {
    if (Math.abs(dir[k]) < 1e-9) {
      if (origin[k] < min[k] || origin[k] > max[k]) return null
      continue
    }
    const t1 = (min[k] - origin[k]) / dir[k]
    const t2 = (max[k] - origin[k]) / dir[k]
    tmin = Math.max(tmin, Math.min(t1, t2))
    tmax = Math.min(tmax, Math.max(t1, t2))
    if (tmin > tmax) return null
  }
  if (tmax < 0) return null
  return Math.max(tmin, 0)
}

function lookDir (yaw, pitch) {
  return { x: -Math.sin(yaw) * Math.cos(pitch), y: Math.sin(pitch), z: -Math.cos(yaw) * Math.cos(pitch) }
}

function onSound (bot, fn) {
  bot._client.on('sound_effect', p => {
    const name = p.sound?.data?.soundName ?? bot.registry.sounds[(p.sound?.soundId ?? p.soundId) + SOUND_ID_SHIFT]?.name ?? ''
    fn(name, { x: p.x / 8, y: p.y / 8, z: p.z / 8 })
  })
}

// The other player (found by name) or a mob (lookup returns it)
class Target {
  constructor (bot, username) {
    this.bot = bot
    this.username = username
    this.lookup = null
  }

  entity () {
    if (this.lookup) return this.lookup()
    return this.bot.players[this.username]?.entity ?? null
  }

  holdsRanged () {
    const w = weaponOf(this.entity()?.heldItem)
    return w === 'crossbow' || w === 'bow'
  }
}

class ProbeClient {
  constructor (bot, enemyName) {
    this.bot = bot
    this.enemy = new Target(bot, enemyName)
    this.reset(false)

    bot.on('physicsTick', () => this.tick())
    bot._client.on('set_cooldown', p => {
      if (/shield/.test(p.cooldownGroup ?? '') && p.cooldownTicks > 0) {
        this.shieldCooldown = p.cooldownTicks
        this.shieldUp = false
        this.events.myShieldBroken++
      }
    })
    bot._client.on('damage_event', p => {
      const direct = bot.entities[p.sourceDirectId - 1]
      if (direct?.name !== 'arrow') return
      const enemy = this.enemy.entity()
      if (enemy && p.entityId === enemy.id) this.events.arrowHits++
      else if (p.entityId === bot.entity.id) this.events.arrowHitMe++
    })
    bot.on('playerCollect', (collector, collected) => {
      if (collector === bot.entity && collected?.name === 'arrow') this.arrows++
    })
    onSound(bot, (name, pos) => {
      if (name !== 'item.shield.break' && name !== 'item.shield.block') return
      // up close both players hear it, so it goes to the nearer one
      const e = this.enemy.entity()
      const dist = ent => ent ? Math.hypot(pos.x - ent.position.x, pos.y - ent.position.y, pos.z - ent.position.z) : 99
      const flat = () => e ? Math.hypot(e.position.x - bot.entity.position.x, e.position.z - bot.entity.position.z) : 99
      if (dist(e) < dist(bot.entity) && dist(e) < 1.5) {
        if (name === 'item.shield.break') this.events.shieldBreaks++
        else if (flat() > THREAT_REACH) this.events.arrowsWasted++ // their shield stopped one of our arrows
        else this.events.blocked++
      } else if (dist(bot.entity) < 1.5 && name === 'item.shield.block') {
        this.events.myBlocks++
        // the enemy out of melee reach or holding a bow or crossbow: it was an arrow
        if (!e || this.enemy.holdsRanged() || flat() > THREAT_REACH) this.events.arrowsBlocked++
      }
    })
  }

  tick () {
    this.ticksSinceSwing++
    if (this.shieldCooldown > 0) this.shieldCooldown--
    this.shieldTicks = this.shieldUp ? this.shieldTicks + 1 : 0
    if (this.shieldUp && this.shieldTicks >= SHIELD_RESYNC_TICKS && !this.ownHandActive()) {
      this.shieldUp = false
      this.shieldResyncs++
    }
    if (this.charging) this.crossbowTicks++
    // The crossbow loads once the charge is full while use is still held. The server counts the charge from when the
    // press arrives, so the client waits for the server's loaded crossbow, which shows about 2 ticks later
    if (this.charging && this.crossbowTicks >= CROSSBOW_CHARGE_TICKS - 1) this.awaitLoad = 10
    this.confirmLoad()
    if (this.awaitLoad > 0 && !this.charging) this.awaitLoad--
    if (this.drawing) this.bowTicks++
    this.ticksFalling = !this.bot.entity.onGround && this.bot.entity.velocity.y < 0 ? this.ticksFalling + 1 : 0
    // read by patch-physics.js: using an item cuts the movement input to 20%, as on a vanilla client
    this.bot.probeUsingItem = this.shieldUp || this.charging || this.drawing || !!this.bot.usingHeldItem
    this.syncWithServer()
    if (this.secondClick) {
      this.secondClick = false
      if (!this.shieldUp) this.swing()
    }
  }

  weapon () {
    return weaponOf(this.bot.heldItem)
  }

  // the server has us using an item: bit 1 of our own entity's living flags
  ownHandActive () {
    return ((this.bot.entity?.metadata?.[8] ?? 0) & 1) === 1
  }

  charge () {
    return clamp((this.ticksSinceSwing + 0.5) / CHARGE_TICKS[this.weapon()], 0, 1)
  }

  crosshairOnEnemy (reach = REACH) {
    const e = this.enemy.entity()
    if (!e) return false
    const me = this.bot.entity
    const eye = me.position.offset(0, EYE, 0)
    const dir = lookDir(me.yaw, me.pitch)
    const w = PLAYER_W / 2
    const min = { x: e.position.x - w, y: e.position.y, z: e.position.z - w }
    const max = { x: e.position.x + w, y: e.position.y + PLAYER_H, z: e.position.z + w }
    const t = rayBox(eye, dir, min, max)
    if (t === null || t > reach) return false
    // a block between us stops the hit, as on a vanilla client
    const block = this.bot.blockAtCursor(t + 0.01)
    return !block || block.intersect.distanceTo(eye) >= t
  }

  act (a) {
    const bot = this.bot
    const [fb, lr, sprint, jump, yawI, pitchI, attack, use, slot, sneak] = a
    bot.setControlState('forward', fb === 1)
    bot.setControlState('back', fb === 2)
    bot.setControlState('left', lr === 1)
    bot.setControlState('right', lr === 2)
    bot.setControlState('sprint', sprint === 1 && fb === 1)
    bot.setControlState('jump', jump === 1)
    bot.setControlState('sneak', sneak === 1)
    const yaw = bot.entity.yaw + rad(YAW_STEPS[yawI])
    const pitch = clamp(bot.entity.pitch + rad(PITCH_STEPS[pitchI]), -Math.PI / 2, Math.PI / 2)
    bot.look(yaw, pitch, true)

    if (slot === 1 && bot.quickBarSlot !== SLOT_AXE) this.selectSlot(SLOT_AXE)
    if (slot === 2 && bot.quickBarSlot !== SLOT_SWORD) this.selectSlot(SLOT_SWORD)
    if (slot === 3 && bot.quickBarSlot !== SLOT_CROSSBOW) this.selectSlot(SLOT_CROSSBOW)
    if (slot === 4 && bot.quickBarSlot !== SLOT_BOW) this.selectSlot(SLOT_BOW)

    // the swing first (only with the shield down), then the shield, the bow or the crossbow
    if (attack > 0 && !this.shieldUp && !this.charging && !this.drawing) {
      this.swing()
      if (attack === 2) this.secondClick = true
    }
    if (this.weapon() === 'crossbow') {
      this.useCrossbow(use === 1)
    } else if (this.weapon() === 'bow') {
      this.useBow(use === 1)
    } else if (use === 1 && !this.shieldUp && this.shieldCooldown <= 0) {
      bot.activateItem(true)
      this.shieldUp = true
    } else if (use === 0 && this.shieldUp) {
      bot.deactivateItem()
      this.shieldUp = false
    }
  }

  selectSlot (slot) {
    this.bot.setQuickBarSlot(slot)
    if (this.charging || this.drawing) {
      // switching away stops a crossbow charge or a bow draw without shooting, as on a vanilla client
      this.bot.usingHeldItem = false
      this.charging = false
      this.drawing = false
    }
    // a new item in hand restarts the swing charge
    this.ticksSinceSwing = 0
  }

  // the crossbow's loaded arrow and the arrow count as the server has them
  serverRanged () {
    const inv = this.bot.inventory
    const arrows = inv.items().filter(i => i.name === 'arrow').reduce((n, i) => n + i.count, 0)
    const cb = inv.slots[inv.hotbarStart + SLOT_CROSSBOW]
    const charged = (cb?.components ?? []).find(c => c.type === 'charged_projectiles')
    const loaded = (charged?.data?.projectiles ?? charged?.data ?? []).length > 0
    return { arrows, loaded }
  }

  confirmLoad () {
    if (this.loaded || this.awaitLoad <= 0) return
    const srv = this.serverRanged()
    if (!srv.loaded) return
    this.loaded = true
    this.arrows = srv.arrows
    this.events.loads++
    this.awaitLoad = 0
  }

  // the client's own count predicts the server's, and after DESYNC_TICKS of disagreement the server's wins
  syncWithServer () {
    if (this.charging || this.drawing) { this.desyncTicks = 0; return }
    const srv = this.serverRanged()
    if (srv.arrows === this.arrows && srv.loaded === this.loaded) { this.desyncTicks = 0; return }
    if (++this.desyncTicks < DESYNC_TICKS) return
    this.arrows = srv.arrows
    this.loaded = srv.loaded
    this.desyncTicks = 0
  }

  // Hold use to charge the crossbow, let go once it is loaded, press again to shoot. The main hand item comes before
  // the shield in the other hand
  useCrossbow (pressed) {
    const bot = this.bot
    if (this.shieldUp) {
      bot.deactivateItem()
      this.shieldUp = false
    }
    if (pressed && !this.useHeld) {
      this.confirmLoad()
      if (this.loaded) {
        bot.activateItem()
        this.loaded = false
        this.events.shots++
      } else if (this.arrows > 0) {
        bot.activateItem()
        this.charging = true
        this.crossbowTicks = 0
      }
    } else if (!pressed && this.charging) {
      bot.deactivateItem()
      this.charging = false
    }
    this.useHeld = pressed
  }

  // Hold use to draw the bow, let go to shoot. The power grows with the draw, full after 20 ticks
  useBow (pressed) {
    const bot = this.bot
    if (this.shieldUp) {
      bot.deactivateItem()
      this.shieldUp = false
    }
    if (pressed && !this.drawing && this.arrows > 0) {
      bot.activateItem()
      this.drawing = true
      this.bowTicks = 0
    } else if (!pressed && this.drawing && this.bowTicks < BOW_MIN_TICKS) {
      // a very short draw might shoot or not depending on packet timing, so it is cancelled by switching away and back
      bot.setQuickBarSlot(bot.quickBarSlot === SLOT_AXE ? SLOT_SWORD : SLOT_AXE)
      bot.setQuickBarSlot(SLOT_BOW)
      bot.usingHeldItem = false
      this.drawing = false
    } else if (!pressed && this.drawing) {
      // the server shoots along the last look it received, and mineflayer sends this step's turn only on its next
      // tick, so the look goes out first
      bot._client.write('look', {
        yaw: toNotchianYaw(bot.entity.yaw),
        pitch: toNotchianPitch(bot.entity.pitch),
        onGround: bot.entity.onGround,
        flags: { onGround: bot.entity.onGround, hasHorizontalCollision: undefined }
      })
      bot.deactivateItem()
      this.drawing = false
      this.arrows--
      this.events.shots++
    }
  }

  swing () {
    const bot = this.bot
    const e = this.enemy.entity()
    this.events.swings++
    if (e && this.crosshairOnEnemy()) {
      const sprinting = bot.getControlState('sprint')
      const full = this.charge() > 0.9
      // a critical hit needs a full charge, falling (the server needs some fall distance, so not on the first tick of
      // the fall) and no sprint
      if (full && this.ticksFalling >= 2 && !sprinting) this.events.crits++
      bot.attack(e)
      this.events.hits++
      // a vanilla client lets go of sprint after a sprint hit
      if (sprinting && full) bot.setControlState('sprint', false)
    } else {
      bot.swingArm()
    }
    this.ticksSinceSwing = 0
  }

  stopEverything () {
    this.bot.clearControlStates()
    if (this.charging || this.drawing) this.selectSlot(SLOT_AXE)
    if (this.shieldUp) this.bot.deactivateItem()
    this.shieldUp = false
    this.secondClick = false
  }

  reset (stop = true) {
    if (stop) this.stopEverything()
    this.shieldUp = false
    this.secondClick = false
    this.ticksSinceSwing = 100
    this.shieldTicks = 0
    this.shieldCooldown = 0
    this.shieldResyncs = 0
    this.ticksFalling = 0
    this.charging = false
    this.crossbowTicks = 0
    this.drawing = false
    this.bowTicks = 0
    this.loaded = false
    this.arrows = ARROWS
    this.useHeld = false
    this.desyncTicks = 0
    this.awaitLoad = 0
    this.events = freshEvents()
  }
}

module.exports = { ProbeClient, IDLE_ACTION, YAW_STEPS, PITCH_STEPS }
