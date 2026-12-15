const ENEMY_KINDS = {
  player: { armor: 20, toughness: 8, protection: 0, health: 20 },
  minus: { armor: 0, toughness: 0, protection: 0, health: 10 },
  basic: { armor: 3, toughness: 0, protection: 0, health: 20 },
  plus: { armor: 22, toughness: 8, protection: 0, health: 20 },
  ultimate: { armor: 22, toughness: 8, protection: 12, health: 21.6 },
  apex: { armor: 22, toughness: 8, protection: 12, health: 17 },
  gad: { armor: 22, toughness: 8, protection: 12, health: 17 },
  skeleton: { armor: 0, toughness: 0, protection: 0, health: 20 },
  skeleton_power: { armor: 0, toughness: 0, protection: 0, health: 20 },
  pillager: { armor: 0, toughness: 0, protection: 0, health: 24 }
}

const APPLES = {
  golden_apple: { regenTicks: 100, regenEvery: 25, absorption: 4, resistTicks: 0 },
  enchanted_golden_apple: { regenTicks: 400, regenEvery: 25, absorption: 16, resistTicks: 6000 }
}
const EAT_TICKS = 32
const NATURAL_REGEN_TICKS = 80

const MELEE_DAMAGE = { axe: 9, sword: 7 }

function afterArmor (dmg, points, toughness) {
  const f = Math.max(points * 0.2, Math.min(20, points - dmg / (2 + toughness / 4)))
  return dmg * (1 - f / 25)
}

function meleeDamage (weapon, charge, crit) {
  const dmg = (MELEE_DAMAGE[weapon] ?? 1) * (0.2 + charge * charge * 0.8)
  return crit && charge > 0.9 ? dmg * 1.5 : dmg
}

function arrowDamage (launchSpeed, flightTicks, crit) {
  const base = Math.ceil(launchSpeed * Math.pow(0.99, Math.max(flightTicks, 0)) * 2)
  return base + (crit ? (Math.floor(base / 2) + 1) / 2 : 0)
}

class HealthEstimate {
  constructor (kind = 'player', naturalRegen = false) {
    this.naturalRegen = naturalRegen
    this.reset(kind)
  }

  reset (kind = this.kind) {
    this.kind = ENEMY_KINDS[kind] ? kind : 'player'
    const k = ENEMY_KINDS[this.kind]
    this.max = k.health
    this.hp = k.health
    this.absorption = 0
    this.last = 0
    this.window = 0
    this.regenLeft = 0
    this.regenEvery = 25
    this.resistLeft = 0
    this.sinceRegen = 0
  }

  value () {
    return this.hp + this.absorption
  }

  inside () {
    return this.window > 10
  }

  hit (known, blocked = false, full = null) {
    const k = ENEMY_KINDS[this.kind]
    const amount = blocked ? 0 : known
    const partial = full === null ? this.inside() : !full
    if (partial && amount <= this.last) return 0
    const raw = partial ? amount - this.last : amount
    this.last = amount
    if (!partial) this.window = 20
    if (raw <= 0) return 0
    let loss = afterArmor(raw, k.armor, k.toughness) * (1 - k.protection / 25)
    if (this.resistLeft > 0) loss *= 0.8
    const fromAbsorption = Math.min(this.absorption, loss)
    this.absorption -= fromAbsorption
    this.hp = Math.max(this.hp - (loss - fromAbsorption), 0)
    return loss
  }

  ate (item) {
    const a = APPLES[item]
    if (!a) return
    this.regenLeft = Math.max(this.regenLeft, a.regenTicks)
    this.regenEvery = a.regenEvery
    this.absorption = Math.max(this.absorption, a.absorption)
    this.resistLeft = Math.max(this.resistLeft, a.resistTicks)
  }

  tick () {
    if (this.window > 0) this.window--
    if (this.resistLeft > 0) this.resistLeft--
    if (this.regenLeft > 0) {
      this.regenLeft--
      if (this.regenLeft % this.regenEvery === 0) this.hp = Math.min(this.hp + 1, this.max)
    }
    if (this.naturalRegen && ++this.sinceRegen >= NATURAL_REGEN_TICKS) {
      this.sinceRegen = 0
      this.hp = Math.min(this.hp + 1, this.max)
    }
  }
}

module.exports = { HealthEstimate, ENEMY_KINDS, APPLES, EAT_TICKS, afterArmor, meleeDamage, arrowDamage }
