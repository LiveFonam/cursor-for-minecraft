// The 1v1 server's chat commands: !level, !stats and !rematch. The parsing and the numbers are plain functions, so all of
// it can be checked without a server. What is counted here goes to the player's chat and never to the fighter's inputs.

const path = require('path')

const LEVELS = Object.freeze(['early', 'middle', 'late', 'best'])
const OPTIONS = LEVELS.join(', ')
const BEST_WEIGHTS = path.join('weights', 'best_aggressive_1v1_demo', 'policy.npz')
const OUTCOME_WORDS = Object.freeze({ player: 'won', fighter: 'lost', time: 'draw' })

const weightsFor = level => (level === 'best' ? BEST_WEIGHTS : path.join('weights', 'training_stages', level, 'policy.npz'))

// The level a weights setting names, best when unset, null for a file that is none of the levels
function levelOfWeights (raw, root) {
  if (!raw) return 'best'
  const file = path.resolve(root, raw)
  return LEVELS.find(level => path.resolve(root, weightsFor(level)) === file) ?? null
}

// null when the line is not one of these commands
function parseMatchCommand (text) {
  const line = String(text ?? '').trim().toLowerCase()
  if (!line.startsWith('!')) return null
  const [word, arg, extra] = line.slice(1).trim().split(/\s+/)
  const noArgs = name => (arg === undefined ? { name } : { error: `!${word} takes no options` })
  switch (word) {
    case 'level':
      if (extra !== undefined || (arg !== undefined && !LEVELS.includes(arg))) return { error: `!level takes one of: ${OPTIONS}` }
      return arg === undefined ? { name: 'level' } : { name: 'level', level: arg }
    case 'stats': return noArgs('stats')
    case 'rematch': return noArgs('rematch')
    default: return null
  }
}

// Which fighter plays. A choice made during a match waits for the next one, so all fights of a match use the same weights
class LevelChoice {
  constructor ({ start, canSwitch = true, exists = () => true }) {
    this.canSwitch = canSwitch
    this.exists = exists
    this.next = start
    this.playing = start
  }

  startMatch () {
    this.playing = this.next
  }

  // A start with unknown weights keeps what the server was launched with until a level is picked
  fightConfig (cfg) {
    return this.canSwitch && this.playing ? { ...cfg, weights: weightsFor(this.playing) } : cfg
  }

  ask (level, inMatch) {
    if (!this.canSwitch) return 'This fighter has one set of weights, so it has no levels.'
    if (level === undefined) {
      const now = inMatch ? this.playing : this.next
      const later = inMatch && this.next !== this.playing ? ` Next match: ${this.next}.` : ''
      return `Level: ${now ?? 'custom weights'}.${later} Options: ${OPTIONS}.`
    }
    if (!this.exists(level)) return `The ${level} fighter's weights are missing, so the level stays as it was.`
    this.next = level
    if (!inMatch) return `Next match: ${level}.`
    return level === this.playing ? `The fighter stays on ${level}.` : `Level ${level} applies after this match.`
  }
}

// What the fighter's game client sees of the player during one fight. It only reads
class FightTap {
  constructor () {
    this.hits = 0
    this.crits = 0
    this.shieldDisables = 0
    this.arrowHits = 0
    this.axeMs = 0
    this.seenMs = 0
    this.distanceMs = 0
    this.at = null
    this.was = null
    this.closed = false
  }

  // The packet numbers an entity id plus 1, with 0 for none. Melee has the player as the direct source, an arrow as the cause
  damage (p, myId, enemyId) {
    if (this.closed || enemyId == null || p.entityId !== myId) return
    if (p.sourceDirectId - 1 === enemyId) this.hits++
    else if (p.sourceCauseId - 1 === enemyId) this.arrowHits++
  }

  crit () {
    if (!this.closed) this.crits++
  }

  shieldDisabled () {
    if (!this.closed) this.shieldDisables++
  }

  // Each stretch of time counts with what was true at its start, so a late tick does not bend the average
  sample (now, me, enemy) {
    if (this.closed) return
    if (this.at !== null && this.was) {
      const ms = Math.max(0, now - this.at)
      this.seenMs += ms
      this.distanceMs += this.was.distance * ms
      if (this.was.axe) this.axeMs += ms
    }
    this.at = now
    this.was = me && enemy
      ? {
          axe: /_axe$/.test(enemy.heldItem?.name ?? ''),
          distance: Math.hypot(enemy.position.x - me.x, enemy.position.y - me.y, enemy.position.z - me.z)
        }
      : null
  }

  // A death ends the count, so a body back at its spawn is not measured
  close (now, me, enemy) {
    this.sample(now, me, enemy)
    this.closed = true
  }

  report () {
    const { hits, crits, shieldDisables, arrowHits, axeMs, seenMs, distanceMs } = this
    return { hits, crits, shieldDisables, arrowHits, axeMs, seenMs, distanceMs }
  }
}

// Listens on the fighter's client for one fight. It adds listeners and changes nothing the fighter reads
function watchFight (bot, enemyName, now = Date.now) {
  const tap = new FightTap()
  const enemy = () => bot.players[enemyName]?.entity ?? null
  bot._client.on('damage_event', p => tap.damage(p, bot.entity?.id, enemy()?.id))
  bot._client.on('set_cooldown', p => {
    if (/shield/.test(p.cooldownGroup ?? '') && p.cooldownTicks > 0) tap.shieldDisabled()
  })
  bot.on('entityCriticalEffect', e => { if (e === bot.entity) tap.crit() })
  bot.on('physicsTick', () => tap.sample(now(), bot.entity?.position, enemy()))
  const end = () => tap.close(now(), bot.entity?.position, enemy())
  bot.on('death', end)
  bot.on('entityDead', e => { if (e && e === enemy()) end() })
  return tap
}

// The reply to data get entity <name> Health, or null
function entityHealth (reply) {
  const m = /entity data:\s*(\d+(?:\.\d+)?)f?\s*$/i.exec(String(reply))
  return m ? Number(m[1]) : null
}

// A deaths score. The server has no score before the first death, and an empty reply means the console failed
function deathCount (reply) {
  const text = String(reply ?? '').trim()
  if (!text) return null
  const m = /has (\d+) \[/.exec(text)
  return m ? Number(m[1]) : 0
}

// Health lost in a fight. Natural regeneration is off and the kits hold no food, so health only goes down
function hpLost (start, end, died) {
  if (start == null || died == null) return null
  if (died) return start
  return end == null ? null : Math.max(0, start - end)
}

function fightRow ({ outcome, player, fighter, tap = null }) {
  const seen = tap && tap.seenMs > 0
  return {
    outcome,
    dealt: hpLost(fighter.start, fighter.end, fighter.died),
    taken: hpLost(player.start, player.end, player.died),
    hits: tap ? tap.hits : null,
    crits: tap ? tap.crits : null,
    shieldDisables: tap ? tap.shieldDisables : null,
    arrows: tap ? tap.arrowHits : null,
    axeSeconds: seen ? tap.axeMs / 1000 : null,
    seenSeconds: seen ? tap.seenMs / 1000 : null,
    distance: seen ? tap.distanceMs / tap.seenMs : null
  }
}

// A total is only given when every fight has that number
const sumAll = (fights, key) => (fights.some(f => f[key] === null) ? null : fights.reduce((n, f) => n + f[key], 0))

function matchTotals (fights) {
  const seenSeconds = sumAll(fights, 'seenSeconds')
  const spread = seenSeconds ? fights.reduce((n, f) => n + f.distance * f.seenSeconds, 0) : null
  return {
    fights: fights.length,
    won: fights.filter(f => f.outcome === 'player').length,
    dealt: sumAll(fights, 'dealt'),
    taken: sumAll(fights, 'taken'),
    hits: sumAll(fights, 'hits'),
    crits: sumAll(fights, 'crits'),
    shieldDisables: sumAll(fights, 'shieldDisables'),
    arrows: sumAll(fights, 'arrows'),
    axeSeconds: sumAll(fights, 'axeSeconds'),
    seenSeconds,
    distance: spread === null ? null : spread / seenSeconds
  }
}

const count = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`
const tenth = x => String(Math.round(x * 10) / 10)

// A number that was not measured is left out
function statText (r) {
  const out = []
  if (r.dealt !== null) out.push(`dealt ${tenth(r.dealt)} HP`)
  if (r.taken !== null) out.push(`took ${tenth(r.taken)} HP`)
  if (r.hits !== null) out.push(count(r.hits, 'hit'))
  if (r.crits !== null) out.push(count(r.crits, 'crit'))
  if (r.shieldDisables !== null) out.push(count(r.shieldDisables, 'shield disable'))
  if (r.arrows !== null) out.push(`${count(r.arrows, 'arrow')} hit`)
  if (r.axeSeconds !== null) out.push(`axe ${Math.round(r.axeSeconds)}s of ${Math.round(r.seenSeconds)}s`)
  if (r.distance !== null) out.push(`${r.distance.toFixed(1)} blocks away on average`)
  return out.length ? out.join(', ') : 'nothing measured'
}

function statLines (last) {
  if (!last) return ['No finished fight to report yet. Type go.']
  const total = matchTotals(last.fights)
  const lines = [`Last match: ${total.won} of ${count(total.fights, 'fight')} won${last.result === 'off' ? ', called off' : ''}.`]
  last.fights.forEach((f, i) => lines.push(`Fight ${i + 1} (${OUTCOME_WORDS[f.outcome]}): ${statText(f)}`))
  if (last.fights.length > 1) lines.push(`Total: ${statText(total)}`)
  return lines
}

// The finished fights of the match going on, and of the last match
class MatchTally {
  constructor () {
    this.fights = []
    this.last = null
    this.played = false
  }

  begin () {
    this.fights = []
  }

  add (row) {
    this.fights.push(row)
  }

  end (result) {
    this.played = true
    if (this.fights.length) this.last = { result, fights: this.fights }
    this.fights = []
  }
}

// Answers one command. true when it asks for the next match to start now
async function runMatchCommand (c, { inMatch, levels, tally, tell }) {
  if (c.error) {
    await tell(c.error)
    return false
  }
  if (c.name === 'level') {
    await tell(levels.ask(c.level, inMatch))
    return false
  }
  if (c.name === 'stats') {
    if (inMatch) await tell('Stats come after this match.')
    else for (const line of statLines(tally.last)) await tell(line)
    return false
  }
  if (inMatch) {
    await tell('A match is on. !rematch works once it is over.')
    return false
  }
  if (!tally.played) {
    await tell('No match to replay yet. Type go.')
    return false
  }
  return true
}

// Goes through what the player said, in order. true when one of the lines asked for a rematch
async function hearCommands (lines, context) {
  let rematch = false
  for (const line of lines) {
    const c = parseMatchCommand(line)
    if (c && await runMatchCommand(c, context)) rematch = true
  }
  return rematch
}

module.exports = {
  LEVELS, weightsFor, levelOfWeights, parseMatchCommand, LevelChoice, FightTap, watchFight, entityHealth, deathCount, hpLost,
  fightRow, matchTotals, statText, statLines, MatchTally, runMatchCommand, hearCommands
}
