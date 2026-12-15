// What the agents fight on their own: one setting shared by every agent, the players they spare or escort, and who
// attacked the ones they protect. No Minecraft in here, so test/stance.test.js runs on fake entities.
//
//   kill       every non-friend player and hostile mob near the owner
//   defend     only what attacks the agent or the owner (the default)
//   defendall  what attacks the agent, the owner or any other player
//   mobs       hostile mobs nearby, players are left alone even when they hit it
//   passive    no fights, the escape, retreat and avoid modes still get it out of danger
//
// The radius is how far from the owner it looks, 16 blocks by default, and !stance kill 24 sets it per stance.
//
// An explicit !kill or !guard is a direct order and works in every stance.

const { isEnemy, isHostile, enemiesNear, dist } = require('./targets')

const STANCES = ['kill', 'defend', 'defendall', 'mobs', 'passive']
const WORDS = { aggressive: 'kill', protect: 'defend', protectall: 'defendall', mob: 'mobs', monsters: 'mobs', peaceful: 'passive' }
const RADIUS = 16             // blocks around the owner, or the bot when the owner is out of sight
const MIN_RADIUS = 4          // !stance kill 2 would have it swing at anything it brushes past
const MAX_RADIUS = 64         // further than this it would walk off after players it can barely see
const HIT_RANGE = 5           // an unknown hit is blamed on the nearest enemy this close to the victim
const BOW_RANGE = 24          // else on the nearest player this far off with a bow or crossbow
const MOB_NEAR_PLAYER = 6     // defendall: a hostile mob this close to any player counts as attacking them
const REMEMBER_MS = 20000
const BOSSES = new Set(['warden', 'wither', 'ender_dragon', 'elder_guardian'])
const RANGED = new Set(['bow', 'crossbow'])
const SAY = {
  kill: 'attacking every enemy near you',
  defend: 'fighting only what attacks me or you',
  defendall: 'fighting what attacks me, you or any player',
  mobs: 'hunting hostile mobs and leaving players alone',
  passive: 'starting no fights, only getting out of danger'
}

const lower = name => String(name).toLowerCase()
const holdsBow = e => [e.heldItem, e.equipment?.[0], e.equipment?.[1]].some(i => RANGED.has(i?.name))

// A stance from the words after !stance ("defend all", "mobs"), or null
function stanceFromWords (words) {
  const w = words.join('').toLowerCase().replace(/[-_]/g, '')
  if (STANCES.includes(w)) return w
  return Object.hasOwn(WORDS, w) ? WORDS[w] : null
}

class Stance {
  constructor (friends, { now = Date.now } = {}) {
    this.friends = friends
    this.now = now
    this.mode = 'defend'
    this.radius = RADIUS
    this.attackers = new Map()  // entity id to { until, username }
    this.spared = new Map()     // lower case name to the name as typed
    this.escorts = new Map()    // lower case name to { name, bots, added }, added: on the friend list only for the escort
  }

  get fightsMobs () { return this.mode !== 'passive' }

  get fightsPlayers () { return this.mode !== 'passive' && this.mode !== 'mobs' }

  set (mode, radius = null) {
    if (!STANCES.includes(mode)) return false
    if (radius !== null && !(Number.isInteger(radius) && radius >= MIN_RADIUS && radius <= MAX_RADIUS)) return false
    if (mode !== this.mode) this.attackers.clear()  // an old grudge does not carry into a new stance
    this.mode = mode
    this.radius = radius === null ? RADIUS : radius
    return true
  }

  // The radius only decides who counts as near, so it is said for the stances that look around
  describe () {
    const near = this.mode === 'kill' || this.mode === 'mobs' || this.mode === 'defendall'
    const far = near ? ` within ${this.radius} blocks` : ''
    return `Stance ${this.mode}: ${SAY[this.mode]}${far}`
  }

  forget (key) {
    for (const [id, a] of this.attackers) if (a.username && lower(a.username) === key) this.attackers.delete(id)
  }

  // 'spared', or 'already' for anyone on the friend list by now
  spare (name) {
    const key = lower(name)
    if (this.spared.has(key) || (this.friends.has(name) && !this.escorts.get(key)?.added)) return 'already'
    this.friends.add(name)
    this.spared.set(key, name)
    this.forget(key)
    return 'spared'
  }

  // 'removed', 'escorted' (stays safe until the escort ends), 'fixed' (the owner, a bot or a configured friend) or 'not'
  unspare (name) {
    const key = lower(name)
    const escort = this.escorts.get(key)
    if (!this.spared.has(key)) return escort ? 'escorted' : this.friends.has(name) ? 'fixed' : 'not'
    this.spared.delete(key)
    if (escort) escort.added = true
    else this.friends.remove(name)
    return 'removed'
  }

  sparedNames () { return [...this.spared.values()] }

  // This bot escorts this player, who is a friend for as long as any bot does
  escort (bot, name) {
    this.endEscort(bot)
    const key = lower(name)
    let entry = this.escorts.get(key)
    if (!entry) {
      entry = { name, bots: new Set(), added: !this.friends.has(name) }
      if (entry.added) this.friends.add(name)
      this.escorts.set(key, entry)
    }
    entry.bots.add(bot)
    this.forget(key)
  }

  endEscort (bot) {
    for (const [key, entry] of this.escorts) {
      if (!entry.bots.delete(bot) || entry.bots.size) continue
      this.escorts.delete(key)
      if (entry.added && !this.spared.has(key)) this.friends.remove(entry.name)
    }
  }

  escortOf (bot) {
    for (const entry of this.escorts.values()) if (entry.bots.has(bot)) return entry.name
    return null
  }

  // Whose attackers it answers under this stance
  protects (victim) {
    if (this.mode === 'passive' || victim?.type !== 'player' || !victim.username) return false
    const key = lower(victim.username)
    if (this.escorts.has(key) || this.mode === 'defendall') return true
    return this.mode === 'defend' && key === lower(this.friends.owner)
  }

  // Nearest enemy within reach of the victim, else the nearest player with a bow or crossbow
  blame (victim, entities) {
    let close = null
    let closeD = HIT_RANGE
    let archer = null
    let archerD = BOW_RANGE
    for (const e of Object.values(entities)) {
      if (e.id === victim.id || !e.position || !isEnemy(e, this.friends)) continue
      const d = dist(e.position, victim.position)
      if (d <= closeD) { close = e; closeD = d }
      if (e.type === 'player' && d <= archerD && holdsBow(e)) { archer = e; archerD = d }
    }
    return close || archer
  }

  // Someone was hurt. source: who the game says did it, when it says. Returns the entity blamed, or null
  noteHurt (victim, entities, source = null) {
    if (!this.protects(victim) || !victim.position) return null
    const attacker = source
      ? (source.id !== victim.id && isEnemy(source, this.friends) ? source : null)
      : this.blame(victim, entities)
    if (attacker) this.attackers.set(attacker.id, { until: this.now() + REMEMBER_MS, username: attacker.username })
    return attacker
  }

  wanted (e, center, entities) {
    const close = dist(e.position, center) <= this.radius
    const attacked = this.attackers.has(e.id)
    switch (this.mode) {
      case 'kill': return close || attacked
      case 'mobs': return isHostile(e) && (close || attacked)
      case 'defend': return attacked
      default:
        return attacked || (close && isHostile(e) && Object.values(entities).some(p =>
          p.type === 'player' && p.position && dist(p.position, e.position) <= MOB_NEAR_PLAYER))
    }
  }

  // The entity to fight, or null. The radius limits what it goes looking for, an attacker it remembers is answered out
  // to bow range. The current target stays while it is still valid. canTake(e): false rules one out
  pick (entities, center, self = null, current = null, canTake = null) {
    if (this.mode === 'passive') return null
    const now = this.now()
    for (const [id, a] of this.attackers) if (a.until <= now) this.attackers.delete(id)
    const list = enemiesNear(entities, center, BOW_RANGE, this.friends, self)
      .filter(e => !BOSSES.has(e.name) && (!canTake || canTake(e)) && this.wanted(e, center, entities))
    if (current) {
      const kept = list.find(e => e.id === current.id)
      if (kept) return kept
    }
    return list[0] || null
  }
}

module.exports = { Stance, STANCES, BOSSES, RADIUS, MIN_RADIUS, MAX_RADIUS, HIT_RANGE, BOW_RANGE, MOB_NEAR_PLAYER, REMEMBER_MS, stanceFromWords }
