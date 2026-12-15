// The demo's chat commands. Any other "!" line goes on to the agents, and plain words are a task for the agent.

const MOBS = Object.freeze(['zombie', 'skeleton', 'enderman', 'creeper'])
const ANIMALS = Object.freeze(['cow', 'pig', 'sheep', 'chicken'])

const HELP_LINES = Object.freeze([
  'Demo commands:',
  '!reset (or !start): back to your base with an empty chest, agent with shield, axe and 16 bread',
  '!chest: the same, with the chest stocked for a diamond pickaxe',
  '!pov: during a task, see through the agent\'s eyes. !spec to go back to flying free',
  '!haste [on|off]: give the agent Haste for faster mining, or take it away',
  '!1v1: fight the agent right where you stand. With a fight server set, it takes you there (or say: fight me), and !back there brings you here',
  `!mob [${MOBS.join('|')}]: send a mob at the agent`,
  `!animal [${ANIMALS.join('|')}]: put an animal by the agent`,
  '!stance [kill|defend|defendall|mobs|passive]: what the agent fights on its own (default defend)',
  '!spare [player], !unspare [player]: keep a player safe from the agent, or end that. !spare alone lists them',
  '!escort <player>|off: follow one player and protect them',
  '!patrol [radius]: walk around this spot, fighting by the stance',
  '!retreat <health>|off: back off from a fight at or below that health',
  '!goto <x> <y> <z>, !sethome, !home: walk there, remember a home, walk back to it',
  '!bag, !equip <item>: say what it carries, hold or wear an item',
  '!giveme <item> [count], !drop <item> [count]: hand you an item, or drop it',
  '!store [item], !take <item> [count]: put items in a chest nearby, or take them out',
  '!light [radius]: place its torches around the area',
  '!nightvision [on|off]: give the agent Night Vision, or take it away',
  '!stop: stop everything and go back to the base',
  '!help: this list',
  'Or say a task in plain words: make me an iron pickaxe'
])

function kindOf (word, kinds, command) {
  if (word === undefined) return { kind: kinds[0] }
  if (kinds.includes(word)) return { kind: word }
  return { error: `!${command} takes one of: ${kinds.join(', ')}` }
}

// null when the line is not one of the demo's commands
function parseDemoCommand (text) {
  const line = String(text ?? '').trim()
  if (!line.startsWith('!')) return null
  const [word, arg, extra] = line.slice(1).trim().toLowerCase().split(/\s+/)
  const noArgs = name => (arg === undefined ? { name } : { error: `!${word} takes no options` })
  switch (word) {
    case 'start':
    case 'reset': return noArgs('reset')
    case 'chest': return noArgs('chest')
    case 'pov':
    case 'follow': return noArgs('follow')
    case 'spec':
    case 'unfollow': return noArgs('unfollow')
    case 'haste': {
      if (extra !== undefined || (arg !== undefined && arg !== 'on' && arg !== 'off')) return { error: '!haste takes on or off' }
      return arg === undefined ? { name: 'haste' } : { name: 'haste', on: arg === 'on' }
    }
    case '1v1': return noArgs('duel')
    case 'stop': return noArgs('stop')
    case 'help': return noArgs('help')
    case 'mob':
    case 'animal': {
      if (extra !== undefined) return { error: `!${word} takes one kind` }
      const r = kindOf(arg, word === 'mob' ? MOBS : ANIMALS, word)
      return r.error ? { error: r.error } : { name: word, kind: r.kind }
    }
    default: return null
  }
}

// Plain words about the camera, like "lemme see your pov" or "back to spectator". A line that names something to make
// or fetch is a task, so "get me iron while I watch your view" still goes to the agent
const TASK_THING = /\b(pickaxe|axe|sword|shovel|iron|diamonds?|wood|logs?|coal|stone|cobblestone|torch(es)?|food|furnace|chest|house|hut|farm)\b/
const TO_SPECTATOR = /\b(spectator|spectate|spec|free ?cam|fly(ing)? (free|around)|my (own )?(pov|view|camera|cam)|stop (following|watching)|unfollow|(leave|exit|get out of) (your|ur|the agent'?s?) (pov|view|eyes|camera|cam))\b/
const TO_AGENT = /\b((your|ur|the agent'?s?|agent'?s?|bot'?s?) (pov|view|perspective|eyes|camera|cam)|pov|point of view|first person|through (your|ur) eyes|what (do |are )?(you|u) (see|seeing|are seeing|r seeing))\b/

function parseCameraWords (text) {
  const line = String(text ?? '').trim().toLowerCase()
  if (!line || line.startsWith('!') || TASK_THING.test(line)) return null
  if (TO_SPECTATOR.test(line)) return { name: 'unfollow' }
  if (TO_AGENT.test(line)) return { name: 'follow' }
  return null
}

// Plain words about Haste, like "use haste" or "turn off haste". A line that also asks for something stays a task too
const FASTER = /\b(mine|dig|mining|digging) (a lot |way |much )?faster\b/
const HASTE_OFF = /\b(off|stop|no|without|remove|disable|lose|drop|don'?t|quit|end)\b/

function parseHasteWords (text) {
  const line = String(text ?? '').trim().toLowerCase()
  if (!line || line.startsWith('!') || !(/\bhaste\b/.test(line) || FASTER.test(line))) return null
  return { name: 'haste', on: !HASTE_OFF.test(line), alsoTask: TASK_THING.test(line) }
}

// Plain words asking for the 1v1, like "let's fight" or "take me to the fight". Only short lines, so "fight the zombie"
// stays a task
const FIGHT = /^((please|ok|okay|alright|now|hey|yo),? )*(let['’]?s (go )?(fight|1v1|duel|pvp)|(fight|1v1|duel) me|take me to the (fight|1v1|duel|arena)( server)?)( now| please)?[.!?]*$/

function parseFightWords (text) {
  const line = String(text ?? '').trim().toLowerCase()
  return line && !line.startsWith('!') && FIGHT.test(line) ? { name: 'duel' } : null
}

// On the 1v1 server: !back, or words like "back to the base" or "take me back"
const BACK = /^((please|ok|okay|alright),? )*(go |take me |send me |bring me )?back( to (the |my )?(base|walkthrough|demo))?( now| please)?[.!?]*$/

function parseBackWords (text) {
  const line = String(text ?? '').trim().toLowerCase()
  if (line.startsWith('!')) return line === '!back' ? { name: 'back' } : null
  return BACK.test(line) ? { name: 'back' } : null
}

module.exports = { parseDemoCommand, parseCameraWords, parseHasteWords, parseFightWords, parseBackWords, HELP_LINES, MOBS, ANIMALS }
