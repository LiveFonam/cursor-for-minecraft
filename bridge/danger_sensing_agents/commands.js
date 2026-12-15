// The agents' chat commands: reading a chat line, telling commands from plain words, and checking each command.
// Pure functions with no Minecraft in them, so test/commands.test.js runs without a server.

const { parseCraftRequest, resolveTarget, TARGETS, LABEL } = require('./skills/crafter_plan')
const { parseGatherArgs, parseGatherRequest, KINDS: GATHER_KINDS } = require('./skills/gather_kinds')
const { resolveGoal } = require('./goal_plan')
const { STANCES, MIN_RADIUS: STANCE_MIN, MAX_RADIUS: STANCE_MAX, stanceFromWords } = require('./stance')

const PREFIX = '!'
const DEFAULT_KILL_RADIUS = 50
const DEFAULT_GUARD_RADIUS = 16
const DEFAULT_MINE_COUNT = 5
const DEFAULT_PATROL_RADIUS = 16
const DEFAULT_LIGHT_RADIUS = 8
const MAX_LIGHT_RADIUS = 32
const WORLD_EDGE = 30000000
const MAX_RADIUS = 128
const MAX_MINE_COUNT = 576  // 9 stacks
const HUMAN_LEVELS = ['off', 'light', 'full']
const CHAT_LINE = 250      // the longest line the agents say

// Every command a bot understands, with its arguments, also listed for the translator's system prompt
const COMMANDS = {
  kill: '!kill [radius] [player or mob]  attack every non-friend within the radius (default 50), or only the player or mob named, all on one shared target',
  guard: '!guard [radius]  hold this spot: attack hostile mobs and non-friend players within the radius (default 16), then walk back to it',
  stop: '!stop  drop everything at once',
  come: '!come  walk to the owner once',
  follow: '!follow  keep following the owner',
  stay: '!stay  stop following or mining and stand still',
  mine: '!mine <block> [count]  mine a resource, for example !mine diamond 5',
  status: '!status  say what it is doing',
  doing: '!doing  say the task, the step and how long it has been on each',
  plan: '!plan  say the steps left of the plan it is running',
  danger: '!danger  say what dangers it sees around it and what it does about each',
  give: '!give  walk to the owner and drop what it collected',
  human: '!human off|light|full  how human its mining looks',
  quiet: '!quiet  only the important news in chat (again for normal)',
  verbose: '!verbose  every bit of news in chat (again for normal)',
  build: '!build <blueprint> [here | x y z] [north|east|south|west]  build a blueprint where the owner stands or at x y z, for example !build small_hut here',
  farm: '!farm [wheat|carrot|potato] [here]  build a village wheat farm where the owner stands (here) or tend the nearest farm: harvest, replant, store',
  expand: '!expand <build>  add one module to a farm or a wall the agents built, for example !expand wheat_farm',
  explore: '!explore [radius]  scout around (default 64), report villages, caves, ores, lava, water and animals with coordinates, then come back',
  design: '!design <name> <description>  have Claude Sonnet draw a new blueprint from words, only for something the library does not have',
  blueprints: '!blueprints  list the blueprints the agents can build',
  gather: '!gather <wood|cobblestone|iron|diamonds> [count]  get more of a raw material and keep it in the bag (default 16 logs, 32 cobblestone, 8 raw iron, 3 diamonds), for example !gather iron 10',
  craft: '!craft <item> [keep]  craft a wooden, stone, iron or diamond pickaxe, a furnace or a crafting table and hand it to the player, or with keep leave it in the bot bag (a pickaxe it needs itself), for example !craft stone pickaxe, !craft iron pickaxe keep',
  get: '!get <item> [count]  work out every step to get an item from the bag, chests, the owner or by gathering, then hand it to the owner, for example !get diamond pickaxe',
  stance: '!stance [kill|defend|defendall|mobs|passive] [radius]  what the agents fight on their own: every enemy, what attacks them or the owner (default), what attacks any player, only mobs, or nothing. Alone it says the current one',
  spare: '!spare [player]  put a player on the friend list so no agent can hit them, alone it lists who is spared',
  unspare: '!unspare [player]  take a spared player off the friend list, never the owner, a bot or a configured friend',
  escort: '!escort <player> | off  follow one player and protect them, that player can never be a target',
  patrol: '!patrol [radius]  walk around this spot (default 16), fighting by the stance, until !stop',
  retreat: '!retreat <health> | off  back off from a fight at or below that health (1 to 19)',
  goto: '!goto <x> <y> <z>  walk to those coordinates',
  sethome: '!sethome  remember where it stands as its home',
  home: '!home  walk back to its home',
  bag: '!bag  say what it carries',
  giveme: '!giveme <item> [count]  walk to the owner and hand over that item from its bag (all of it by default), never during a fight',
  equip: '!equip <item>  hold it, or wear it if it is armor',
  drop: '!drop <item> [count]  drop that item (all of it by default), never during a fight',
  store: '!store [item]  put that item, or everything but tools, armor and its food, in a chest nearby, never during a fight',
  take: '!take <item> [count]  take that item from a chest nearby (default 1)',
  light: '!light [radius]  place the torches it carries around the area (default 8)',
  nightvision: '!nightvision [on|off]  night vision for every agent, alone it switches it',
  haste: '!haste [on|off]  Haste for every agent, alone it switches it'
}
// The first page of !help, the rest of COMMANDS is on !help more
const HELP_FIRST = ['kill', 'guard', 'stance', 'spare', 'unspare', 'escort', 'patrol', 'retreat', 'stop', 'come', 'follow', 'stay', 'goto', 'sethome', 'home', 'status', 'doing', 'plan', 'danger', 'bag']
// Jobs one bot takes when the owner asks all the agents (two bots on one site would get in each other's way)
const SOLO = new Set(['build', 'farm', 'expand', 'explore', 'design', 'craft', 'get', 'giveme', 'take', 'light'])
const DEFAULT_EXPLORE_RADIUS = 64
const FACINGS = ['north', 'east', 'south', 'west']
const CROPS = { wheat: 'wheat', wheats: 'wheat', carrot: 'carrot', carrots: 'carrot', potato: 'potato', potatoes: 'potato' }

// Short names for ores and logs. Anything else is taken as a block name and checked against the game's block list
// when the bot runs it
const ORES = ['coal', 'iron', 'copper', 'gold', 'redstone', 'lapis', 'diamond', 'emerald']
const LOGS = ['oak', 'spruce', 'birch', 'jungle', 'acacia', 'dark_oak', 'mangrove', 'cherry', 'pale_oak']
const ALIASES = {
  quartz: ['nether_quartz_ore'],
  nether_quartz: ['nether_quartz_ore'],
  nether_gold: ['nether_gold_ore'],
  debris: ['ancient_debris'],
  ancient_debris: ['ancient_debris'],
  netherite: ['ancient_debris'],
  lapis_lazuli: ['lapis_ore', 'deepslate_lapis_ore'],
  wood: LOGS.map(l => `${l}_log`),
  log: LOGS.map(l => `${l}_log`)
}
for (const ore of ORES) ALIASES[ore] = [`${ore}_ore`, `deepslate_${ore}_ore`]
for (const ore of ORES) ALIASES[`${ore}_ore`] = ALIASES[ore]

// "diamonds", "Iron Ore", "raw iron" all become a list of block names
function resolveBlocks (word) {
  let w = String(word || '').toLowerCase().trim().replace(/[\s-]+/g, '_').replace(/^minecraft:/, '').replace(/^raw_/, '')
  if (!w) return null
  if (ALIASES[w]) return { label: w.replace(/_ore$/, ''), blocks: ALIASES[w] }
  for (const cut of [/s$/, /es$/]) {
    const single = w.replace(cut, '')
    if (ALIASES[single]) return { label: single.replace(/_ore$/, ''), blocks: ALIASES[single] }
  }
  if (!/^[a-z_]+$/.test(w)) return null
  if (w.endsWith('s') && !w.endsWith('ss')) w = w.slice(0, -1)
  return { label: w, blocks: [w] }
}

// A chat line as the bots see it ("<name> text", maybe after a [Not Secure] tag)
function parseChatLine (text) {
  const m = String(text).match(/^(?:\[[^\]]*\] )*<([^>]+)> (.*)$/)
  return m ? { sender: m[1], message: m[2].trim() } : null
}

// The game's format for ordinary player chat, as a translation key or as the text Mineflayer resolves it to. /say,
// /me, /msg and team chat each have their own
const PLAYER_CHAT = new Set(['chat.type.text', '<%s> %s'])
const NIL_UUID = '00000000-0000-0000-0000-000000000000'

// The player who really sent a chat line, or null. The text can be made to look like anyone ("[Fake] <Owner> !stop"
// from /say or a plugin), so this goes by the sender's UUID in the packet: it has to be ordinary player chat, from a
// UUID in the server's player list, and the name in the line has to be that player's. players is bot.players, the rest
// are the arguments of Mineflayer's messagestr event
function chatSender (players, text, position, message, senderUuid) {
  if (position !== 'chat' || !senderUuid || senderUuid === NIL_UUID) return null
  if (!PLAYER_CHAT.has(message?.translate)) return null
  const line = parseChatLine(text)
  if (!line) return null
  const uuid = String(senderUuid).toLowerCase()
  const player = Object.values(players || {}).find(p => String(p?.uuid).toLowerCase() === uuid)
  if (!player?.username || player.username.toLowerCase() !== line.sender.toLowerCase()) return null
  return player.username
}

const intIn = (s, lo, hi) => {
  if (!/^\d+$/.test(s)) return null
  return Math.min(hi, Math.max(lo, parseInt(s, 10)))
}

// "iron pickaxe 3" as { item: 'iron_pickaxe', count: 3 }, count null when none is said, or null for a bad name
function itemWords (rest) {
  const last = rest[rest.length - 1]
  const counted = rest.length > 1 && /^\d+$/.test(last)
  const item = (counted ? rest.slice(0, -1) : rest).join('_').toLowerCase().replace(/^minecraft:/, '')
  if (!/^[a-z0-9_]{1,48}$/.test(item)) return null
  return { item, count: counted ? intIn(last, 1, MAX_MINE_COUNT) : null }
}

// The stacks in a bag that a word means: the exact item, its singular, else one item with that word in its name
function itemsNamed (items, word) {
  const want = String(word).toLowerCase()
  const single = want.replace(/s$/, '')
  for (const name of [want, single]) {
    const exact = items.filter(i => i.name === name)
    if (exact.length) return exact
  }
  const loose = items.filter(i => i.name.split('_').some(p => p === want || p === single))
  return loose.filter(i => i.name === loose[0].name)
}

// What it carries in one chat line, the biggest stacks first
function bagLine (items) {
  const totals = new Map()
  for (const i of items) if (i) totals.set(i.name, (totals.get(i.name) || 0) + i.count)
  if (!totals.size) return 'My bag is empty'
  const parts = [...totals].sort((a, b) => b[1] - a[1]).map(([n, c]) => `${c} ${n.replace(/_/g, ' ')}`)
  let line = `I carry ${parts[0]}`
  let shown = 1
  while (shown < parts.length && `${line}, ${parts[shown]} and ${parts.length} more`.length <= CHAT_LINE) line += `, ${parts[shown++]}`
  return shown < parts.length ? `${line} and ${parts.length - shown} more` : line
}

// The answer to !help, one chat line: the commands in 2 pages, or how one works. A usage too long for a line loses its
// example
function helpText (topic = null) {
  if (topic === 'more') {
    const rest = Object.keys(COMMANDS).filter(n => !HELP_FIRST.includes(n))
    return `More: ${rest.map(n => `!${n}`).join(' ')}. Say !help <command> for one`
  }
  if (!topic || !Object.hasOwn(COMMANDS, topic)) {
    return `Commands: ${HELP_FIRST.map(n => `!${n}`).join(' ')} !help more`
  }
  const usage = COMMANDS[topic]
  return usage.length > CHAT_LINE ? usage.replace(/, for example .*$/, '') : usage
}

// One command from its words (without the "!" and the bot name). Returns { name, args } or { error }
function parseCommand (words) {
  const [head, ...rest] = words
  const name = String(head || '').toLowerCase()
  switch (name) {
    case 'kill': {
      const args = { radius: DEFAULT_KILL_RADIUS, target: null }
      const names = []
      for (const w of rest) {
        const n = intIn(w, 1, MAX_RADIUS)
        if (n !== null) args.radius = n
        else if (/^\w{1,16}$/.test(w)) names.push(w)
        else return { error: `"${w}" is neither a radius nor a player or mob name` }
      }
      if (names.length) args.target = names.join('_')  // "cave spider" is the mob cave_spider
      return { name, args }
    }
    case 'guard': {
      if (rest.length > 1) return { error: 'guard takes one radius' }
      const radius = rest.length ? intIn(rest[0], 1, MAX_RADIUS) : DEFAULT_GUARD_RADIUS
      if (radius === null) return { error: `guard needs a number for the radius, got "${rest[0]}"` }
      return { name, args: { radius } }
    }
    case 'help': {
      // "!help kill" says how one command works, anything else lists them all
      const topic = String(rest[0] || '').toLowerCase().replace(/^!/, '')
      return { name, args: rest.length === 1 && (topic === 'more' || Object.hasOwn(COMMANDS, topic)) ? { topic } : {} }
    }
    case 'stance': {
      if (!rest.length) return { name, args: {} }
      const words = rest.slice()
      let radius = null
      if (/^\d+$/.test(String(words.at(-1)))) radius = Number(words.pop())
      const stance = stanceFromWords(words)
      if (!stance) return { error: `stance takes ${STANCES.join(', ')}` }
      if (radius !== null && (radius < STANCE_MIN || radius > STANCE_MAX)) {
        return { error: `the stance radius is ${STANCE_MIN} to ${STANCE_MAX} blocks` }
      }
      return { name, args: radius === null ? { stance } : { stance, radius } }
    }
    case 'spare': case 'unspare': {
      if (!rest.length) return { name, args: {} }
      if (rest.length > 1 || !/^\w{1,16}$/.test(rest[0])) return { error: `${name} takes one player name` }
      return { name, args: { player: rest[0] } }
    }
    case 'nightvision': case 'haste': {
      if (!rest.length) return { name, args: {} }
      const w = rest[0].toLowerCase()
      if (rest.length > 1 || !['on', 'off'].includes(w)) return { error: `${name} takes on or off` }
      return { name, args: { on: w === 'on' } }
    }
    case 'escort': {
      if (rest.length === 1 && rest[0].toLowerCase() === 'off') return { name, args: { off: true } }
      if (rest.length !== 1 || !/^\w{1,16}$/.test(rest[0])) return { error: 'escort takes one player name, or off' }
      return { name, args: { player: rest[0] } }
    }
    case 'goto': {
      if (rest.length !== 3 || !rest.every(w => /^-?\d+$/.test(w) && Math.abs(Number(w)) <= WORLD_EDGE)) return { error: 'goto takes x y z, for example !goto 100 64 -20' }
      const [x, y, z] = rest.map(Number)
      return { name, args: { x, y, z } }
    }
    case 'patrol': {
      if (rest.length > 1) return { error: 'patrol takes one radius' }
      const radius = rest.length ? intIn(rest[0], 2, MAX_RADIUS) : DEFAULT_PATROL_RADIUS
      if (radius === null) return { error: `patrol needs a number for the radius, got "${rest[0]}"` }
      return { name, args: { radius } }
    }
    case 'light': {
      if (rest.length > 1) return { error: 'light takes one radius' }
      const radius = rest.length ? intIn(rest[0], 1, MAX_LIGHT_RADIUS) : DEFAULT_LIGHT_RADIUS
      if (radius === null) return { error: `light needs a number for the radius, got "${rest[0]}"` }
      return { name, args: { radius } }
    }
    case 'retreat': {
      const w = String(rest[0] || '').toLowerCase()
      if (rest.length === 1 && w === 'off') return { name, args: { health: null } }
      if (rest.length !== 1 || !/^\d+$/.test(w) || Number(w) < 1 || Number(w) > 19) return { error: 'retreat takes a health from 1 to 19, or off' }
      return { name, args: { health: Number(w) } }
    }
    case 'giveme': case 'drop': case 'take': {
      const it = rest.length ? itemWords(rest) : null
      if (!it) return { error: `${name} needs an item, for example !${name} torch 5` }
      return { name, args: it }
    }
    case 'equip': {
      const it = rest.length ? itemWords(rest) : null
      if (!it || it.count !== null) return { error: 'equip needs one item, for example !equip iron chestplate' }
      return { name, args: { item: it.item } }
    }
    case 'store': {
      if (!rest.length) return { name, args: { item: null } }
      const it = itemWords(rest)
      if (!it || it.count !== null) return { error: 'store takes one item, or nothing for everything but its tools, armor and food' }
      return { name, args: { item: it.item } }
    }
    case 'stop': case 'come': case 'follow': case 'stay': case 'status': case 'doing': case 'danger': case 'plan': case 'give': case 'quiet': case 'verbose': case 'blueprints': case 'sethome': case 'home': case 'bag':
      if (rest.length) return { error: `${name} takes nothing after it` }
      return { name, args: {} }
    case 'mine': {
      if (!rest.length) return { error: 'mine needs a block, for example !mine diamond 5' }
      let count = DEFAULT_MINE_COUNT
      let words = rest
      const last = rest[rest.length - 1]
      if (rest.length > 1 && /^\d+$/.test(last)) {
        count = intIn(last, 1, MAX_MINE_COUNT)
        words = rest.slice(0, -1)
      }
      const res = resolveBlocks(words.join('_'))
      if (!res) return { error: `I do not know the block "${words.join(' ')}"` }
      return { name, args: { block: res.label, blocks: res.blocks, count } }
    }
    case 'human': {
      const level = String(rest[0] || '').toLowerCase()
      if (rest.length !== 1 || !HUMAN_LEVELS.includes(level)) return { error: 'human takes off, light or full' }
      return { name, args: { level } }
    }
    case 'build': {
      if (!rest.length) return { error: 'build needs a blueprint, for example !build small_hut here' }
      const blueprint = rest[0].toLowerCase()
      if (!/^[a-z0-9_]{1,32}$/.test(blueprint)) return { error: `"${rest[0]}" is not a blueprint name` }
      let site = 'here'
      let i = 1
      if ((rest[1] || '').toLowerCase() === 'here') i = 2
      else if (rest.length >= 4 && rest.slice(1, 4).every(w => /^-?\d+$/.test(w))) {
        site = rest.slice(1, 4).map(Number)
        i = 4
      }
      let facing = null
      if (rest[i]) {
        facing = rest[i].toLowerCase()
        if (!FACINGS.includes(facing)) return { error: `"${rest[i]}" is not north, east, south or west` }
        i++
      }
      if (rest.length > i) return { error: 'build takes a blueprint, then here or x y z, then a facing' }
      return { name, args: { blueprint, site, facing } }
    }
    case 'farm': {
      const args = { crop: 'wheat', here: false }
      for (const w of rest.map(x => x.toLowerCase())) {
        if (w === 'here') args.here = true
        else if (CROPS[w]) args.crop = CROPS[w]
        else return { error: `I can farm wheat, carrot or potato, not "${w}"` }
      }
      return { name, args }
    }
    case 'expand': {
      if (rest.length !== 1 || !/^[a-z0-9_]{1,32}$/i.test(rest[0])) return { error: 'expand takes one build name, for example !expand wheat_farm' }
      return { name, args: { build: rest[0].toLowerCase() } }
    }
    case 'explore': {
      if (rest.length > 1) return { error: 'explore takes one radius' }
      const radius = rest.length ? intIn(rest[0], 8, 256) : DEFAULT_EXPLORE_RADIUS
      if (radius === null) return { error: `explore needs a number for the radius, got "${rest[0]}"` }
      return { name, args: { radius } }
    }
    case 'design': {
      if (rest.length < 2) return { error: 'design takes a new name and a description, for example !design watchtower a 5 by 5 stone tower 10 high' }
      const blueprint = rest[0].toLowerCase()
      if (!/^[a-z0-9_]{1,32}$/.test(blueprint)) return { error: `"${rest[0]}" is not a blueprint name (letters, digits and _)` }
      return { name, args: { blueprint, words: rest.slice(1).join(' ').slice(0, 1500) } }
    }
    case 'gather': {
      const g = parseGatherArgs(rest)
      if (g.error) return { error: g.error }
      return { name, args: { kind: g.kind, count: g.count } }
    }
    case 'craft': {
      // "keep" at the end: the bot keeps it (a tool for its own next step) instead of handing it over
      const keep = rest.length > 1 && rest[rest.length - 1].toLowerCase() === 'keep'
      const item = resolveTarget((keep ? rest.slice(0, -1) : rest).join(' '))
      if (!item) return { error: `craft takes one of: ${TARGETS.map(t => LABEL[t]).join(', ')}` }
      return { name, args: keep ? { item, keep: true } : { item } }
    }
    case 'get': {
      if (!rest.length) return { error: 'get needs an item, for example !get diamond pickaxe' }
      const last = rest[rest.length - 1]
      const counted = rest.length > 1 && /^\d+$/.test(last)
      const goal = resolveGoal((counted ? rest.slice(0, -1) : rest).join(' '))
      if (!goal) return { error: `I do not know the item "${rest.join(' ')}"` }
      const count = counted ? parseInt(last, 10) : goal.count
      if (count < 1) return { error: 'get needs a count of at least 1' }
      return { name, args: { item: goal.item, count } }
    }
    default:
      return { error: `unknown command "${head || ''}", say !help for the list` }
  }
}

// What a line from the owner asks for:
//   { type: 'command', targets, command }      "!kill 30", "!Agent1 mine iron 10", "!all stop"
//   { type: 'translate', targets, text }       "@agents go get me diamonds", "Agent2 come here please"
//   { type: 'error', targets, error }          a "!" line that is not a valid command
//   null                                        ordinary chat, ignored
// "craft me a stone pickaxe" in plain words is a craft command at once, with no translator in between (the crafter's
// demo line must work without an API key). targets is 'all' or a list with one bot name (as the bot spells it)
// "gather wood", "collect 10 iron" in plain words: a gather command at once, like the crafter's line
function gatherLine (text, targets) {
  const g = parseGatherRequest(text)
  if (!g) return null
  if (g.error) return { type: 'error', targets, error: g.error }
  return { type: 'command', targets, command: { name: 'gather', args: { kind: g.kind, count: g.count } } }
}

const CRAFT_VERB = /^(?:hey |ok |okay )?(?:(?:can|could|would|will) you |please |pls )*craft\b/i

function craftLine (text, targets) {
  const c = parseCraftRequest(text)
  if (!c) return null
  if (c.error) return { type: 'error', targets, error: c.error }
  // "craft ..." is the crafter's own command. "make me ..." names a result, so the goal planner works out the steps
  if (!CRAFT_VERB.test(text.trim())) return { type: 'command', targets, command: { name: 'get', args: { item: c.item, count: 1 } } }
  return { type: 'command', targets, command: { name: 'craft', args: { item: c.item } } }
}

// What the shortcuts make of plain words. With viaTranslator the line goes to the model, and the shortcut's answer
// rides along for when the model fails
function plainLine (text, targets, viaTranslator) {
  const shortcut = craftLine(text, targets) || gatherLine(text, targets)
  if (!shortcut) return null
  return viaTranslator ? { type: 'translate', targets, text, shortcut } : shortcut
}

function parseMessage (message, botNames, { viaTranslator = false } = {}) {
  const text = String(message || '').trim()
  const byLower = new Map(botNames.map(n => [n.toLowerCase(), n]))
  if (text.startsWith(PREFIX)) {
    const words = text.slice(PREFIX.length).trim().split(/\s+/).filter(Boolean)
    let targets = 'all'
    const first = (words[0] || '').toLowerCase()
    if (byLower.has(first)) {
      targets = [byLower.get(first)]
      words.shift()
    } else if (first === 'all' || first === 'agents') {
      words.shift()
    }
    const command = parseCommand(words)
    if (command.error) return { type: 'error', targets, error: command.error }
    return { type: 'command', targets, command }
  }
  const agents = text.match(/^@agents\b[\s,:]*(.*)$/i)
  if (agents) return agents[1] ? (plainLine(agents[1], 'all', viaTranslator) || { type: 'translate', targets: 'all', text: agents[1] }) : null
  const named = text.match(/^@?(\w+)[\s,:]+(.+)$/)
  if (named && byLower.has(named[1].toLowerCase()) && !named[2].trim().startsWith(PREFIX)) {
    const targets = [byLower.get(named[1].toLowerCase())]
    return plainLine(named[2].trim(), targets, viaTranslator) || { type: 'translate', targets, text: named[2].trim() }
  }
  return plainLine(text, 'all', viaTranslator)
}

// A command back to its "!" form, for chat replies and the translator's echo
function formatCommand (target, command) {
  const a = command.args || {}
  const parts = [command.name]
  if (command.name === 'kill') {
    if (a.radius !== DEFAULT_KILL_RADIUS) parts.push(a.radius)
    if (a.target) parts.push(a.target)
  } else if (command.name === 'guard' && a.radius !== DEFAULT_GUARD_RADIUS) {
    parts.push(a.radius)
  } else if (command.name === 'help' && a.topic) {
    parts.push(a.topic)
  } else if (command.name === 'mine') {
    parts.push(a.block, a.count)
  } else if (command.name === 'human') {
    parts.push(a.level)
  } else if (command.name === 'build') {
    parts.push(a.blueprint, ...(Array.isArray(a.site) ? a.site : ['here']))
    if (a.facing) parts.push(a.facing)
  } else if (command.name === 'farm') {
    parts.push(a.crop)
    if (a.here) parts.push('here')
  } else if (command.name === 'expand') {
    parts.push(a.build)
  } else if (command.name === 'explore' && a.radius !== DEFAULT_EXPLORE_RADIUS) {
    parts.push(a.radius)
  } else if (command.name === 'design') {
    parts.push(a.blueprint, a.words)
  } else if (command.name === 'gather') {
    parts.push(GATHER_KINDS[a.kind]?.label || a.kind, a.count)
  } else if (command.name === 'craft') {
    parts.push(LABEL[a.item] || a.item)
    if (a.keep) parts.push('keep')
  } else if (command.name === 'get') {
    parts.push(a.item, a.count)
  } else if (command.name === 'stance') {
    if (a.stance) parts.push(a.stance)
    if (a.radius) parts.push(a.radius)
  } else if (command.name === 'spare' || command.name === 'unspare') {
    if (a.player) parts.push(a.player)
  } else if (command.name === 'nightvision' || command.name === 'haste') {
    if (a.on !== undefined) parts.push(a.on ? 'on' : 'off')
  } else if (command.name === 'escort') {
    parts.push(a.off ? 'off' : a.player)
  } else if (command.name === 'goto') {
    parts.push(a.x, a.y, a.z)
  } else if (command.name === 'patrol' && a.radius !== DEFAULT_PATROL_RADIUS) {
    parts.push(a.radius)
  } else if (command.name === 'light' && a.radius !== DEFAULT_LIGHT_RADIUS) {
    parts.push(a.radius)
  } else if (command.name === 'retreat') {
    parts.push(a.health ?? 'off')
  } else if ((command.name === 'giveme' || command.name === 'drop' || command.name === 'take') && a.item) {
    parts.push(a.item)
    if (a.count !== null && a.count !== undefined) parts.push(a.count)
  } else if (command.name === 'equip' || command.name === 'store') {
    if (a.item) parts.push(a.item)
  }
  return PREFIX + (target && target !== 'all' ? `${target} ` : '') + parts.join(' ')
}

module.exports = {
  COMMANDS,
  SOLO,
  FACINGS,
  DEFAULT_EXPLORE_RADIUS,
  DEFAULT_KILL_RADIUS,
  DEFAULT_GUARD_RADIUS,
  DEFAULT_MINE_COUNT,
  DEFAULT_PATROL_RADIUS,
  DEFAULT_LIGHT_RADIUS,
  HUMAN_LEVELS,
  resolveBlocks,
  parseChatLine,
  chatSender,
  helpText,
  itemsNamed,
  bagLine,
  parseCommand,
  parseMessage,
  formatCommand
}
