// A player's inventory layout, read from the server and put back slot by slot.
//
// The prep phase: the kit is handed out, the player arranges it as they like (the crossbow in the off hand, the
// apples on slot 3), types go, and every later round hands the kit back in that arrangement. The server says
// where everything is through `data get entity <name> Inventory` and `... equipment.offhand`, both SNBT, and
// `item replace entity <name> container.<slot> with <item>[<components>] <count>` puts each item back. Durability
// damage is dropped, so every round starts with fresh gear, and everything else, enchantments included, is kept.

// Split an SNBT compound or list body into its top level parts at depth 0 commas.
function splitTop (body) {
  const parts = []
  let depth = 0
  let quoted = false
  let cur = ''
  for (let i = 0; i < body.length; i++) {
    const ch = body[i]
    if (ch === '"' && body[i - 1] !== '\\') quoted = !quoted
    if (!quoted) {
      if (ch === '{' || ch === '[') depth++
      if (ch === '}' || ch === ']') depth--
      if (ch === ',' && depth === 0) { parts.push(cur.trim()); cur = ''; continue }
    }
    cur += ch
  }
  if (cur.trim()) parts.push(cur.trim())
  return parts
}

// The value after `key:` in one compound's top level, or null.
function field (compound, key) {
  const inner = compound.trim().replace(/^\{/, '').replace(/\}$/, '')
  for (const part of splitTop(inner)) {
    const at = part.indexOf(':')
    const name = part.slice(0, at).trim().replace(/^"|"$/g, '')
    if (name === key) return part.slice(at + 1).trim()
  }
  return null
}

// The data part of a server reply, from its first { or [ on.
function payload (reply) {
  let text = String(reply ?? '')
  const marker = text.indexOf('entity data:')
  if (marker >= 0) text = text.slice(marker + 'entity data:'.length)
  const at = text.search(/[[{]/)
  if (at < 0) return ''
  // Up to the bracket that closes the first one. An RCON reply can carry text after it (it ended "}}..." on a
  // sword, which turned the restore into `...3}}...] 1` and the server refused every enchanted item).
  let depth = 0
  let quoted = false
  for (let i = at; i < text.length; i++) {
    const ch = text[i]
    if (ch === '"' && text[i - 1] !== '\\') quoted = !quoted
    if (quoted) continue
    if (ch === '{' || ch === '[') depth++
    if (ch === '}' || ch === ']') {
      depth--
      if (depth === 0) return text.slice(at, i + 1)
    }
  }
  // Never closed: the server shortened the reply and put "..." where the last bracket went (seen over RCON on
  // every enchanted item). Drop the dots and close what is still open.
  const cut = text.slice(at).trim().replace(/\.{3}$/, '').trimEnd()
  let open = []
  quoted = false
  for (let i = 0; i < cut.length; i++) {
    const ch = cut[i]
    if (ch === '"' && cut[i - 1] !== '\\') quoted = !quoted
    if (quoted) continue
    if (ch === '{' || ch === '[') open.push(ch === '{' ? '}' : ']')
    if (ch === '}' || ch === ']') open.pop()
  }
  return cut + open.reverse().join('')
}

// One item compound to { slot, id, count, components }, components as an item argument without the brackets.
function itemOf (compound) {
  const id = (field(compound, 'id') ?? '').replace(/^"|"$/g, '')
  if (!id) return null
  const count = parseInt(field(compound, 'count') ?? '1', 10)
  const slotText = field(compound, 'Slot')
  const slot = slotText == null ? null : parseInt(slotText, 10)
  const raw = field(compound, 'components')
  let components = ''
  if (raw) {
    const kept = splitTop(raw.replace(/^\{/, '').replace(/\}$/, ''))
      .filter(part => !/^"?minecraft:damage"?\s*:/.test(part))
      .map(part => {
        const at = part.indexOf(':', part.startsWith('"') ? part.indexOf('"', 1) : 0)
        return part.slice(0, at).trim().replace(/^"|"$/g, '') + '=' + part.slice(at + 1).trim()
      })
    components = kept.join(',')
  }
  return { slot, id, count, components }
}

// `data get entity <name> Inventory` to a list of items with slots.
function parseInventory (reply) {
  const list = payload(reply)
  if (!list.startsWith('[')) return []
  return splitTop(list.slice(1, -1)).map(itemOf).filter(Boolean)
}

// `data get entity <name> equipment.offhand` to one item, or null.
function parseOne (reply) {
  const compound = payload(reply)
  return compound.startsWith('{') ? itemOf(compound) : null
}

function itemArg (item) {
  return item.id + (item.components ? '[' + item.components + ']' : '') + ' ' + item.count
}

// The commands that rebuild a saved layout, after `clear`.
function restoreCommands (who, layout) {
  const out = []
  for (const item of layout.inventory) {
    if (item.slot == null || item.slot < 0 || item.slot > 35) continue
    out.push('item replace entity ' + who + ' container.' + item.slot + ' with ' + itemArg(item))
  }
  if (layout.offhand) out.push('item replace entity ' + who + ' weapon.offhand with ' + itemArg(layout.offhand))
  return out
}

module.exports = { parseInventory, parseOne, restoreCommands, splitTop }
