// The UHC fighter on a real server. It reports what this client can see and applies the 12 action heads.
//
// Why this file is short where bridge/fighter.js is long. That one builds the 130 inputs a second time in
// JavaScript, so there are 2 implementations of one observation and nothing holds them together. For the 247
// UHC inputs that trade is not worth taking: a single wrong input is indistinguishable from a bad network. So
// nothing here builds an input. It reports plain numbers, uhc_policy.py writes them into a single arena
// simulator, and the simulator's own feature code builds the inputs. fighter/tests/test_live_obs.py is the
// proof that the live path and the training path agree, tick for tick, over whole rounds.
//
// It extends Fighter rather than replacing it, because Fighter already keeps nearly every raw number the
// contract asks for: the tick counters since a hit, a hurt, a shield break and a whiff, the combo, the shield
// and bow and crossbow timers, the fall, the per tick move, the arrows in flight and the enemy's posture. What
// is added here is the UHC kit, the blocks players change, the counter for the enemy's swing, and the report.
//
// Two rules a caller must keep, both of which the policy process reports in its hello line.
//
//   Call report() and send it every decision, in order, and send the round boundary at every spawn. The block
//   inputs come from the body's seen block memory, which is history, and the sight sampler advances on every
//   look. A skipped decision is a slow drift rather than an error.
//
//   Tell the policy process the world seed and size the server runs. The live arena loads the same world, so
//   terrain agrees by construction and only what players changed has to be sent.

const path = require('path')
const { Vec3 } = require('vec3')
const { Fighter, simYaw, simPitch, weaponOf, IDLE_ACTION } = require(path.join(__dirname, 'fighter.js'))

// The item codes of fighter/src/fighter/items.py, in the order of the 12th action head.
const NO_ITEM = 0
const GOLDEN_APPLE = 1
const WATER_BUCKET = 2
const LAVA_BUCKET = 3
const EMPTY_BUCKET = 4
const COBWEB = 5
const BLOCK = 6
const PEARL = 7
const ROD = 8
const ITEM_CODES = [NO_ITEM, GOLDEN_APPLE, WATER_BUCKET, LAVA_BUCKET, EMPTY_BUCKET, COBWEB, BLOCK, PEARL, ROD]

// What each kit item is on a server. The first name that is in the inventory wins, so a kit built with any of
// them works, which matters because a UHC map maker picks their own blocks.
const ITEM_NAMES = {
  [GOLDEN_APPLE]: ['golden_apple', 'enchanted_golden_apple'],
  [WATER_BUCKET]: ['water_bucket'],
  [LAVA_BUCKET]: ['lava_bucket'],
  [EMPTY_BUCKET]: ['bucket'],
  [COBWEB]: ['cobweb'],
  [BLOCK]: ['dirt', 'cobblestone', 'stone', 'oak_planks', 'netherrack', 'end_stone'],
  [PEARL]: ['ender_pearl'],
  [ROD]: ['fishing_rod']
}

// Where each kit item lives in the hotbar (uhc_bench.js BOT_LAYOUT), slots 0 to 3 being the weapons of fighter.js SLOT_OF.
const HOME_SLOT = { [GOLDEN_APPLE]: 4, [BLOCK]: 5, [WATER_BUCKET]: 6, [EMPTY_BUCKET]: 6, [LAVA_BUCKET]: 7, [COBWEB]: 8 }

// The weapon indices of fighter/src/fighter/constants.py, which are not the hotbar order.
const WEAPON_INDEX = { sword: 0, axe: 1, bow: 2, crossbow: 3, none: 0 }
const NUM_WEAPONS = 4
const WEAPON_ITEMS = [
  ['wooden_sword', 'stone_sword', 'iron_sword', 'golden_sword', 'diamond_sword', 'netherite_sword'],
  ['wooden_axe', 'stone_axe', 'iron_axe', 'golden_axe', 'diamond_axe', 'netherite_axe'],
  ['bow'],
  ['crossbow']
]

const ARMOR_SLOTS = ['helmet', 'chestplate', 'leggings', 'boots']
const ROD_DURABILITY = 64
const PEARL_COOLDOWN = 20
const USE_DURATION = 32
const NEVER = 100
const MAX_HEALTH = 20
const HOOK_ON_PLAYER = 2
const WATER = new Set(['water', 'flowing_water', 'bubble_column'])
const LAVA = new Set(['lava', 'flowing_lava'])
const EYE = 1.62
const SNEAK_EYE = 1.27
const ITEM_HEAD = 11
// Block and cobweb placement, the simulator's numbers (kernel.c REACH and USE_COOLDOWN).
const PLACE_REACH = 4.5
const PLACE_COOLDOWN = 4
// 2 of our own status inputs never matched the simulator. UHC_ABSORB_FIX picks the parts by letter, 1 = both (ae),
// unset or 0 = the old inputs (default).
//   a  self_absorption: mineflayer 4.39 tracks no absorption (absorptionAmount and absorptionHealth are set nowhere),
//      so the report sent 0 on every decision, right after our own golden apple too, where the simulator shows 4.
//      The server sends it as our player's player_absorption metadata (index 15 on 1.21.1, 17 on 1.21.11), read
//      here by its name in the registry.
//   e  self_regeneration and self_absorption_time: mineflayer keeps an effect's duration as the server first sent
//      it, so they stayed at 100 and 2400 until the effect ended. The simulator counts them down, and so does this,
//      from the tick the effect packet came.
const ABSORB_FIX = (() => {
  const v = process.env.UHC_ABSORB_FIX ?? '0'
  return v === '1' ? 'ae' : v === '0' ? '' : v
})()
// UHC_ENEMY_VEL_FIX=1: send the enemy's real motion (EnemyView.vel, its 3 tick average) as enemy_vel and
// enemy_last_move. Before it both read EnemyView.lastMove, which is never set, so every live decision saw the enemy
// standing still. Unset or 0 = the old zero inputs.
const ENEMY_VEL_FIX = process.env.UHC_ENEMY_VEL_FIX === '1'
// prismarine-world raycast faces: 0 bottom, 1 top, 2 north, 3 south, 4 west, 5 east.
const FACE_VECTORS = [new Vec3(0, -1, 0), new Vec3(0, 1, 0), new Vec3(0, 0, -1), new Vec3(0, 0, 1), new Vec3(-1, 0, 0), new Vec3(1, 0, 0)]

// Every field the report carries. uhc_policy.py names the same list in its hello line, and
// fighter/tests/test_uhc_client.py requires the 2 lists to be the same set, so a field added on one side and
// forgotten on the other fails a test instead of silently defaulting on a live server.
const CONTRACT = [
  'tick',
  'self_pos', 'self_vel', 'self_yaw', 'self_pitch', 'self_on_ground', 'self_health',
  'enemy_pos', 'enemy_vel', 'enemy_yaw', 'enemy_pitch', 'enemy_on_ground', 'enemy_health',
  'self_food', 'self_saturation', 'self_absorption', 'self_in_water', 'self_eyes_in_water',
  'self_in_lava', 'self_in_web', 'self_fall_distance', 'self_regeneration', 'self_absorption_time',
  'self_pearl_cooldown', 'self_use_prev',
  'self_since_hit', 'self_since_hurt', 'self_since_disabled', 'self_since_enemy_swing',
  'self_since_whiff', 'self_combo', 'self_fresh_combo', 'self_seen_enemy_health',
  'self_last_action', 'arrows', 'pickups', 'blocks', 'block_changes', 'cover'
]
for (const who of ['self', 'enemy']) {
  CONTRACT.push(
    `${who}_items`, `${who}_weapon`, `${who}_shield_ticks`, `${who}_shield_disabled`, `${who}_fire`,
    `${who}_ammo`, `${who}_armor_left`, `${who}_has_shield`, `${who}_has_bow`, `${who}_attack_ticks`,
    `${who}_hurt_timer`, `${who}_sneak`, `${who}_sprinting`, `${who}_draw_ticks`, `${who}_load_ticks`,
    `${who}_loaded`, `${who}_last_move`, `${who}_fall`, `${who}_use_ticks`, `${who}_pearl_in_flight`,
    `${who}_rod_left`, `${who}_hook_out`, `${who}_hook_on_player`, `${who}_held_item`,
    `${who}_held_since`, `${who}_use_held`, `${who}_weapon_left`, `${who}_crossbow`
  )
}

const vec = v => (v ? [v.x, v.y, v.z] : [0, 0, 0])
const floorVec = v => [Math.floor(v.x), Math.floor(v.y), Math.floor(v.z)]

class UhcFighter extends Fighter {
  constructor (bot, enemyName, options = {}) {
    super(bot, enemyName, options)
    this.ticksSinceEnemySwing = NEVER
    this.heldItem = NO_ITEM
    this.heldSince = 0
    this.itemUseTicks = 0
    this.pearlCooldown = 0
    this.pearlFlying = false
    this.enemyPearlFlying = false
    this.hookId = null
    this.hookState = 0
    this.changes = []
    this.rodSpent = 0
    // The UHC arena has no pillars, so there is never cover to report. The field stays in the contract
    // because the flat arena the drills run in does have it and the same report serves both.
    this.cover = []

    bot.on('entitySwingArm', e => { if (e && e === this.enemy.entity()) this.ticksSinceEnemySwing = 0 })
    bot.on('physicsTick', () => this.uhcTick())
    // When each of our own effects arrived, for the count down (ABSORB_FIX e)
    this.statusTicks = 0
    this.effectGot = new Map()
    if (ABSORB_FIX.includes('e')) {
      bot._client.on('entity_effect', p => {
        if (bot.entity && p.entityId === bot.entity.id) this.effectGot.set(p.effectId, { tick: this.statusTicks, duration: p.duration })
      })
    }
    bot.on('blockUpdate', (before, after) => {
      if (!after) return
      const p = after.position
      // The block's name and whether it is solid, mapped to the simulator's own ids on the Python side.
      // The old numeric codes were not the simulator's: placed cobblestone arrived as stone (so a player's pillar
      // never read as built and the anti tower scripts never fired live), water as dirt and lava as a solid block.
      this.changes.push([p.x, p.y, p.z, after.name ?? 'air', after.boundingBox === 'block' ? 1 : 0])
    })
    bot._client.on('spawn_entity', p => {
      const name = bot.registry.entities[p.type]?.name
      if (name === 'ender_pearl') {
        const mine = p.objectData === bot.entity?.id
        if (mine) { this.pearlFlying = true; this.pearlCooldown = PEARL_COOLDOWN } else this.enemyPearlFlying = true
      }
      if (name === 'fishing_bobber' && p.objectData === bot.entity?.id) {
        this.hookId = p.entityId
        this.hookState = 0
      }
    })
    bot._client.on('entity_destroy', p => {
      const ids = p.entityIds ?? []
      if (this.hookId != null && ids.includes(this.hookId)) { this.hookId = null; this.hookState = 0 }
    })
  }

  // Counters that move by ticks, kept beside Fighter's own so neither has to know about the other.
  uhcTick () {
    this.statusTicks++
    this.ticksSinceEnemySwing++
    this.heldSince++
    if (this.pearlCooldown > 0) this.pearlCooldown--
    this.itemUseTicks = this.itemUse ? Math.min(this.itemUseTicks + 1, USE_DURATION) : 0
    this.useSentTicks = Math.min((this.useSentTicks ?? NEVER) + 1, NEVER)
    if ((this.placeCooldown ?? 0) > 0) this.placeCooldown--
    const pearl = this.findEntity('ender_pearl')
    if (!pearl) { this.pearlFlying = false; this.enemyPearlFlying = false }
    const hook = this.hookId != null ? this.bot.entities[this.hookId] : null
    if (hook) {
      const enemy = this.enemy.entity()
      const close = enemy && hook.position.distanceTo(enemy.position) < 1.5
      this.hookState = close ? HOOK_ON_PLAYER : this.hookState
    }
  }

  findEntity (name) {
    for (const e of Object.values(this.bot.entities ?? {})) {
      if (e && (e.name === name || e.displayName === name)) return e
    }
    return null
  }

  // A block id the live arena can write. The simulator keeps its own ids, so anything solid is sent as the
  // plain solid block and anything see through as air: those are the only 2 answers the block inputs read.
  blockCode (block) {
    const name = block?.name ?? 'air'
    if (name === 'air' || name === 'cave_air' || name === 'void_air') return 0
    if (WATER.has(name)) return 9
    if (LAVA.has(name)) return 11
    if (name === 'cobweb') return 95
    if (name === 'fire' || name === 'soul_fire') return 51
    return 1
  }

  // blockAt wants a Vec3, not a plain object: it calls .floored() on what it is given. Passing an
  // {x, y, z} threw on the first live decision this client ever made.
  blockName (x, y, z) {
    return this.bot.blockAt(new Vec3(Math.floor(x), Math.floor(y), Math.floor(z)))?.name ?? 'air'
  }

  itemSlot (code) {
    const names = ITEM_NAMES[code] ?? []
    const start = this.bot.inventory?.hotbarStart ?? 36
    for (let slot = 0; slot < 9; slot++) {
      const item = this.bot.inventory?.slots?.[start + slot]
      if (item && names.includes(item.name)) return slot
    }
    return -1
  }

  // A kit item that is only in the main inventory (its hotbar stack ran out, or a water bucket was poured and is now
  // an empty bucket) is swapped into its home hotbar slot, the way a player swaps one in from the inventory. It
  // takes a few ticks and the decision that asked for it goes without the item, which is the real cost.
  refillHotbar (code) {
    const home = HOME_SLOT[code]
    if (home === undefined || this.refilling) return
    const names = ITEM_NAMES[code] ?? []
    const start = this.bot.inventory?.hotbarStart ?? 36
    const from = (this.bot.inventory?.slots ?? []).findIndex((item, i) => item && i >= 9 && i < start && names.includes(item.name))
    if (from < 0) return
    this.refilling = true
    Promise.resolve(this.bot.moveSlotItem(from, start + home))
      .then(() => { this.refills = (this.refills ?? 0) + 1 })
      .catch(() => {})
      .finally(() => { this.refilling = false })
  }

  itemCount (code) {
    const names = ITEM_NAMES[code] ?? []
    let total = 0
    for (const item of this.bot.inventory?.items?.() ?? []) {
      if (names.includes(item.name)) total += item.count ?? 1
    }
    return total
  }

  // What is left of the 2 weapons that wear out, in the simulator's order of sword then axe. Only those 2
  // have durability there, which is why this is 2 numbers and not 1 per weapon head.
  weaponDurability () {
    const items = this.bot.inventory?.items?.() ?? []
    const left = names => {
      const found = items.find(item => names.includes(item.name))
      if (!found) return 0
      return Math.max((found.maxDurability ?? 1) - (found.durabilityUsed ?? 0), 0)
    }
    return [left(WEAPON_ITEMS[0]), left(WEAPON_ITEMS[1])]
  }

  armourLeft () {
    const out = []
    for (const name of ARMOR_SLOTS) {
      const item = this.bot.inventory?.slots?.[ARMOR_SLOTS.indexOf(name) + 5]
      if (!item) { out.push(0); continue }
      const max = item.maxDurability ?? 1
      out.push(Math.max(max - (item.durabilityUsed ?? 0), 0))
    }
    return out
  }

  effectTicks (name) {
    const effects = this.bot.entity?.effects ?? {}
    for (const value of Object.values(effects)) {
      const id = value?.id ?? value?.effectId
      const label = this.bot.registry?.effects?.[id]?.name
      if (label === name) {
        const full = value.duration ?? 0
        const got = ABSORB_FIX.includes('e') && full > 0 ? this.effectGot.get(id) : null
        return got && got.duration === full ? Math.max(full - (this.statusTicks - got.tick), 0) : full
      }
    }
    return 0
  }

  absorptionHealth () {
    if (ABSORB_FIX.includes('a')) {
      const keys = this.bot.registry?.entitiesByName?.player?.metadataKeys
      const at = keys ? keys.indexOf('player_absorption') : -1
      const value = at >= 0 ? this.bot.entity?.metadata?.[at] : undefined
      if (typeof value === 'number') return value
    }
    return this.bot.entity?.absorptionAmount ?? this.bot.absorptionHealth ?? 0
  }

  myEyeY () {
    const feet = this.bot.entity.position.y
    return feet + (this.bot.getControlState?.('sneak') ? SNEAK_EYE : EYE)
  }

  // The report. Every number in it is on this player's own screen or in their own inventory.
  report () {
    const bot = this.bot
    const me = bot.entity
    const enemy = this.enemy.entity()
    const feet = me.position
    const footName = this.blockName(feet.x, feet.y, feet.z)
    const eyeName = this.blockName(feet.x, this.myEyeY(), feet.z)
    const changes = this.changes
    this.changes = []

    const out = {
      tick: this.ticks,
      self_pos: vec(feet),
      self_vel: vec(this.lastMove),
      self_yaw: simYaw(me.yaw),
      self_pitch: simPitch(me.pitch),
      self_on_ground: !!me.onGround,
      self_health: bot.health ?? MAX_HEALTH,
      enemy_pos: vec(enemy?.position ?? feet),
      enemy_vel: vec((ENEMY_VEL_FIX ? this.enemy.vel : this.enemy.lastMove) ?? { x: 0, y: 0, z: 0 }),
      enemy_yaw: simYaw(enemy?.yaw ?? 0),
      enemy_pitch: simPitch(enemy?.pitch ?? 0),
      enemy_on_ground: !this.enemy.airborne(),
      enemy_health: this.enemy.health() ?? MAX_HEALTH,

      self_food: bot.food ?? 20,
      self_saturation: bot.foodSaturation ?? 5,
      self_absorption: this.absorptionHealth(),
      self_in_water: WATER.has(footName),
      self_eyes_in_water: WATER.has(eyeName),
      self_in_lava: LAVA.has(footName),
      self_in_web: footName === 'cobweb',
      self_fall_distance: this.fall ?? 0,
      self_regeneration: this.effectTicks('Regeneration'),
      self_absorption_time: this.effectTicks('Absorption'),
      self_pearl_cooldown: this.pearlCooldown,
      self_use_prev: !!this.useHeld,

      self_since_hit: Math.min(this.ticksSinceHit, NEVER),
      self_since_hurt: Math.min(this.ticksSinceHurt, NEVER),
      self_since_disabled: Math.min(this.ticksSinceDisabled, NEVER),
      self_since_enemy_swing: Math.min(this.ticksSinceEnemySwing, NEVER),
      self_since_whiff: Math.min(this.ticksSinceWhiff, NEVER),
      self_combo: this.combo ?? 0,
      self_fresh_combo: this.freshCombo !== false,
      self_seen_enemy_health: this.fairHealth ? this.hpEst.health : (this.enemy.health() ?? MAX_HEALTH),

      self_last_action: (this.prevAction ?? IDLE_ACTION).slice(0, 11),
      arrows: this.arrowReport(),
      pickups: this.pickupReport(),
      blocks: [],
      block_changes: changes,
      cover: this.cover
    }

    for (const [who, side] of [['self', 'me'], ['enemy', 'them']]) {
      const mine = side === 'me'
      const held = mine ? bot.heldItem : enemy?.heldItem
      out[`${who}_items`] = mine ? this.inventoryReport() : {}
      out[`${who}_weapon`] = WEAPON_INDEX[weaponOf(held)] ?? 0
      out[`${who}_shield_ticks`] = mine ? (this.shieldTicks ?? 0) : (this.enemy.shieldUp() ? 6 : 0)
      out[`${who}_shield_disabled`] = mine ? (this.shieldCooldown ?? 0) : (this.enemy.shieldCooldown ?? 0)
      out[`${who}_fire`] = this.onFire(mine ? me : enemy) ? 100 : 0
      out[`${who}_ammo`] = mine ? this.itemCount2('arrow') : 1
      out[`${who}_armor_left`] = mine ? this.armourLeft() : [0, 0, 0, 0]
      out[`${who}_has_shield`] = mine ? this.itemCount2('shield') > 0 : this.enemy.shieldUp() || true
      out[`${who}_has_bow`] = mine ? this.itemCount2('bow') > 0 : this.enemy.holdsRanged()
      out[`${who}_attack_ticks`] = mine ? (this.ticksSinceAttack ?? 0) : (this.enemy.ticksSinceSwing ?? 0)
      out[`${who}_hurt_timer`] = mine ? (this.hurtTimer ?? 0) : (this.enemy.hurtTimer ?? 0)
      out[`${who}_sneak`] = mine ? !!bot.getControlState?.('sneak') : this.enemy.crouching()
      out[`${who}_sprinting`] = mine ? !!this.sprintFlag : this.enemy.sprinting()
      out[`${who}_draw_ticks`] = mine ? (this.drawTicks ?? 0) : (this.enemy.rangedUse() ? 10 : 0)
      out[`${who}_load_ticks`] = mine ? (this.loadTicks ?? 0) : 0
      out[`${who}_loaded`] = mine ? !!this.loaded : this.enemy.crossbowLoaded()
      out[`${who}_last_move`] = mine ? vec(this.lastMove) : (ENEMY_VEL_FIX ? vec(this.enemy.vel ?? { x: 0, y: 0, z: 0 }) : vec(this.enemy.lastMove))
      out[`${who}_fall`] = mine ? (this.fall ?? 0) : 0
      out[`${who}_use_ticks`] = mine ? this.itemUseTicks : (this.enemy.handActive() ? USE_DURATION / 2 : 0)
      out[`${who}_pearl_in_flight`] = mine ? this.pearlFlying : this.enemyPearlFlying
      out[`${who}_rod_left`] = mine ? Math.max(ROD_DURABILITY - this.rodSpent, 0) : ROD_DURABILITY
      out[`${who}_hook_out`] = mine ? this.hookId != null : false
      out[`${who}_hook_on_player`] = mine ? this.hookState === HOOK_ON_PLAYER : false
      out[`${who}_held_item`] = mine ? this.heldItem : this.itemCodeOf(held)
      out[`${who}_held_since`] = mine ? this.heldSince : 0
      out[`${who}_use_held`] = mine ? !!this.itemUse : this.enemy.handActive()
      out[`${who}_weapon_left`] = mine ? this.weaponDurability() : [1, 1]
      out[`${who}_crossbow`] = mine ? this.itemCount2('crossbow') > 0 : weaponOf(held) === 'crossbow'
    }
    return out
  }

  onFire (entity) {
    const flags = entity?.metadata?.[0] ?? 0
    return (flags & 0x01) !== 0
  }

  itemCount2 (name) {
    let total = 0
    for (const item of this.bot.inventory?.items?.() ?? []) if (item.name === name) total += item.count ?? 1
    const off = this.bot.inventory?.slots?.[45]
    if (off && off.name === name) total += off.count ?? 1
    return total
  }

  itemCodeOf (item) {
    if (!item) return NO_ITEM
    for (const code of ITEM_CODES) {
      if (code !== NO_ITEM && (ITEM_NAMES[code] ?? []).includes(item.name)) return code
    }
    return NO_ITEM
  }

  inventoryReport () {
    const out = {}
    for (const code of ITEM_CODES) {
      if (code === NO_ITEM) continue
      const count = this.itemCount(code)
      if (count > 0) out[code] = count
    }
    return out
  }

  arrowReport () {
    const me = this.bot.entity
    const rows = []
    for (const [id, a] of this.arrowsSeen) {
      if (a.groundAge > 0) continue
      const owner = this.arrowOwner.get(id) === me?.id ? 0 : 1
      rows.push([a.pos.x, a.pos.y, a.pos.z, a.vel.x, a.vel.y, a.vel.z, owner])
    }
    return rows
  }

  pickupReport () {
    const rows = []
    for (const a of this.arrowsSeen.values()) {
      if (a.groundAge > 0) rows.push([a.pos.x, a.pos.y, a.pos.z, a.groundAge])
    }
    return rows
  }

  // The 12 heads. The first 11 are the shared action and go straight to Fighter. The 12th is the kit item,
  // and it owns the slot and the use key together, because a bucket poured with a sword in hand does nothing
  // and that was a real bug in the simulator's own scripts.
  // Put a block or a cobweb where the bot is looking, the way the simulator does it (kernel.c w_place): a ray
  // from the eye along the look, 4.5 blocks long, and the new block goes against the face the ray hits.
  // Live bug: this used to place only on the block under the feet, so every block press was a
  // pillar attempt, a wall, a step or a bridge in front could never happen, and cobwebs went out through
  // activateItem, which the server ignores for a block item. The recordings show it: 642 ticks with a cobweb
  // in hand and no web ever placed, 19 s with planks in hand and no block placed. A pillar still works, since
  // the pillar scripts look straight down after the jump. The 4 tick wait between placements is the
  // simulator's USE_COOLDOWN and a vanilla client's right click delay. It is fire and forget on purpose:
  // placing resolves a tick or more later and the decision loop must not wait on it, and a refused
  // placement is a normal outcome worth no noise.
  placeTarget () {
    const bot = this.bot
    const yaw = bot.entity.yaw
    const pitch = bot.entity.pitch
    const sneaking = bot.getControlState('sneak')
    const eye = bot.entity.position.offset(0, sneaking ? SNEAK_EYE : EYE, 0)
    const dir = new Vec3(-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch))
    const hit = bot.world.raycast(eye, dir, PLACE_REACH)
    return hit && FACE_VECTORS[hit.face] ? hit : null
  }

  placeLooked (hit) {
    const bot = this.bot
    const tally = this.placeTally ?? (this.placeTally = { presses: 0, noTarget: 0, busy: 0, sent: 0, failed: 0, lastError: '' })
    tally.presses++
    if (!hit) { tally.noTarget++; return }
    if (this.placing || (this.placeCooldown ?? 0) > 0) { tally.busy++; return }
    tally.sent++
    const face = FACE_VECTORS[hit.face]
    const delta = hit.intersect.minus(hit.position)
    const sent = { dest: floorVec(hit.position.plus(face)), me: floorVec(bot.entity.position), held: bot.heldItem ? bot.heldItem.name : null }
    this.placing = true
    this.placeCooldown = PLACE_COOLDOWN
    Promise.resolve(bot._placeBlockWithOptions(hit, face, { forceLook: 'ignore', delta }))
      .then(() => { this.blocksPlaced = (this.blocksPlaced ?? 0) + 1 })
      .catch(err => {
        tally.failed++
        tally.lastError = String(err && err.message ? err.message : err).slice(0, 160)
        tally.fails = (tally.fails ?? []).concat([sent]).slice(-5)
      })
      .finally(() => { this.placing = false })
  }

  actUhc (action) {
    const code = Number(action[ITEM_HEAD] ?? NO_ITEM)
    const head = action.slice(0, 11)
    if (code !== NO_ITEM) {
      const slot = this.itemSlot(code)
      if (slot < 0) this.refillHotbar(code)
      if (slot >= 0) {
        if (this.bot.quickBarSlot !== slot) this.selectSlot(slot)
        if (this.heldItem !== code) { this.heldItem = code; this.heldSince = 0 }
        // The weapon head must not fight the item head for the hand, so it is held where it is.
        head[8] = 0
      }
    } else if (this.heldItem !== NO_ITEM) {
      this.heldItem = NO_ITEM
      this.heldSince = 0
    }
    const wantUse = code !== NO_ITEM && Number(action[7]) === 1
    // Live bug: the base act read use on any non-ranged item as "raise the off-hand shield", so eating sent
    // the shield up first and the apple never went down. Against the real mineflayer-pvp bot (sword only, so the
    // shield was never disabled) the recordings show 30 s of blocking at 10.6 health with no heal, the shield
    // breaking at about 36 s and the bot dead 5 s later in 20 of 21 rounds. An item use keeps the shield out of it.
    // Like a vanilla right click, a block or a web in the main hand is placed when the look meets a block, and only a
    // press at nothing falls through to the off-hand shield (blocks only, as before).
    const placing = wantUse && (code === BLOCK || code === COBWEB)
    const target = placing ? this.placeTarget() : null
    if (wantUse && (code !== BLOCK || target)) head[7] = 0
    super.act(head)
    this.itemUse = wantUse
    if (!this.itemUse) this.useCode = NO_ITEM
    if (this.itemUse) {
      // A block is the one item that cannot go out through activateItem. That sends use-item-in-hand,
      // which the server reads as using the item in the air, and for a stack of cobblestone that does
      // nothing at all. Placing needs a reference block and a face, so the simulator's own placement,
      // which raycasts from the eye, had no counterpart out here and the whole cover move would have
      // been inert live even with its simulator side fixed. Blocks are the only thing this fighter
      // carries that the bots it is measured against cannot use, so it is worth doing properly.
      // The look this action asked for is applied by now, so the ray is cast again along it.
      if (placing) this.placeLooked(this.placeTarget())
      else {
        if (this.shieldUp) { this.bot.deactivateItem(); this.shieldUp = false }
        // One use packet per apple: a fresh use_item restarts the server's 32 tick eat, so it is sent again only
        // after an eat has had time to finish or when the item changes. Buckets and the rest go out every time.
        const sinceSent = this.useSentTicks ?? NEVER
        if (code !== GOLDEN_APPLE || this.useCode !== code || sinceSent >= USE_DURATION + 4) {
          this.bot.activateItem(false)
          this.useCode = code
          this.useSentTicks = 0
        }
      }
      if (code === ROD) this.rodSpent++
    }
    this.prevAction = action
  }
}

module.exports = { UhcFighter, CONTRACT, ITEM_CODES, ITEM_NAMES, WEAPON_INDEX, ITEM_HEAD }
