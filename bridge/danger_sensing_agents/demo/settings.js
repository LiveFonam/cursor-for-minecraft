// The live demo's settings, from the environment on top of the agents' config. Nothing about a person lives in source:
//
//   DEMO_PLAYER          the one player who may drive the demo (falls back to the agents' owner)
//   DEMO_AGENT           the agent in the scene (falls back to the first configured bot)
//   DEMO_FIGHTER_NAME    the login of the 1v1 fighter (default FNNs)
//   DEMO_FIGHTER_LABEL   the version shown after its name (default none, or the plain fighter's run folder, like g05-04)
//   DEMO_FIGHTER_RUN     the plain fighter's network (falls back to AGENTS_FIGHTER_RUN)
//   DEMO_AGENT_RUN       the network the agent fights mobs with (falls back to DEMO_FIGHTER_RUN, then the agents' config)
//   DEMO_FIGHTER_CLIENT  the plain fighter's client file (default bridge/fighter.js)
//   DEMO_POLICY          the plain fighter's policy loader file (default demo/neuron_policy.py, with its live neuron screen)
//   DEMO_DUEL            the 1v1 fighter (default demo/aggressive_fighter/duel.js, the best aggressive fighter). plain picks
//                        the plain fighter, and any other value is a module with its own spawnDuel
//   FIGHTER_WEIGHTS      the aggressive fighter's weights (default weights/best_aggressive_1v1_demo/policy.npz)
//   DEMO_MELEE_RULES     1 turns on the experimental forced axe aim and crit jumps, off by default
//   DEMO_NEURONS_PORT    the port of the neuron screen on this machine, 0 for no screen (default 8770)
//   DEMO_PYTHON          the Python that runs the policy loader
//   DEMO_STAGE           x,y,z of the scene, feet level (default: where the agent stands when the demo starts)
//   DEMO_METRICS         the demo's job log. Every death goes to deaths.jsonl beside it (default runs/demo/metrics.jsonl)
//   DEMO_FIGHT_SECONDS   longest 1v1 (default 180)
//   DEMO_PILLARS         0 keeps the match server's arena open, as ./play.sh does. Otherwise that arena gets random pillars
//   DEMO_CUE_MOB         seconds into a task before a mob is sent at the agent, 0 for never (default 60)
//   DEMO_CUE_ANIMAL      seconds into a task before an animal appears by the agent, 0 for never (default 120)
//   DEMO_FIGHT_SERVER    host:port of the 1v1 server as the player's game reaches it. When set, !1v1 sends him there with
//                        transfer instead of fighting in this world (unset by default)

const path = require('path')
const { loadConfig } = require('../config')

const USERNAME = /^[A-Za-z0-9_]{3,16}$/
const LOCAL_HOSTS = new Set(['127.0.0.1', 'localhost', '::1'])
const SOURCE_ROOT = path.resolve(__dirname, '..', '..', '..')
const AGGRESSIVE_DUEL = path.join(__dirname, 'aggressive_fighter', 'duel.js')
const HOST_LABEL = '[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?'
const ADDRESS = new RegExp(`^(${HOST_LABEL}(?:\\.${HOST_LABEL})*):([1-9]\\d{0,4})$`)

function checkName (label, name) {
  if (!USERNAME.test(String(name))) throw new Error(`${label} must be a Minecraft name, got "${name}"`)
  return name
}

function wholeNumber (env, key, fallback) {
  const raw = env[key]
  if (raw === undefined || raw === '') return fallback
  if (!/^\d+$/.test(raw)) throw new Error(`${key} must be a whole number of seconds`)
  return Number(raw)
}

function parseStage (text) {
  if (!text) return null
  const parts = String(text).split(',').map(s => s.trim())
  if (parts.length !== 3 || parts.some(p => !/^-?\d+$/.test(p))) throw new Error('DEMO_STAGE must be x,y,z in whole blocks')
  const [x, y, z] = parts.map(Number)
  return { x, y, z }
}

// Another server as the player's game reaches it, or null when unset
function parseAddress (key, text) {
  if (text === undefined || text === '') return null
  const m = ADDRESS.exec(String(text))
  if (!m || m[1].length > 253 || Number(m[2]) > 65535) throw new Error(`${key} must be host:port, like localhost:25587`)
  return { host: m[1], port: Number(m[2]) }
}

// The module that runs the 1v1 fighter, or null for the plain fighter
function duelModuleFrom (value) {
  if (value === 'plain') return null
  return value ? path.resolve(value) : AGGRESSIVE_DUEL
}

function loadSettings (env = process.env, config = loadConfig({ env, ownerRequired: false })) {
  const player = env.DEMO_PLAYER || config.owner
  if (!player) throw new Error('Set DEMO_PLAYER to the player who drives the demo')
  if (!LOCAL_HOSTS.has(config.host)) throw new Error('The demo only runs against a server on this machine')
  const run = env.DEMO_FIGHTER_RUN || config.fighter_run
  const duelModule = duelModuleFrom(env.DEMO_DUEL)
  const settings = {
    player: checkName('DEMO_PLAYER', player),
    agent: checkName('DEMO_AGENT', env.DEMO_AGENT || config.bots[0]),
    fighterName: checkName('DEMO_FIGHTER_NAME', env.DEMO_FIGHTER_NAME || 'FNNs'),
    fighterRun: path.resolve(SOURCE_ROOT, run),
    fighterLabel: env.DEMO_FIGHTER_LABEL ?? (!duelModule && /^g\d+-\d+$/.test(path.basename(String(run))) ? path.basename(String(run)) : ''),
    agentRun: path.resolve(SOURCE_ROOT, env.DEMO_AGENT_RUN || run),
    fighterClient: path.resolve(env.DEMO_FIGHTER_CLIENT || path.join(SOURCE_ROOT, 'bridge', 'fighter.js')),
    policyScript: path.resolve(env.DEMO_POLICY || path.join(__dirname, 'neuron_policy.py')),
    python: env.DEMO_PYTHON || env.AGENTS_POLICY_PYTHON || 'python3',
    duelModule,
    stage: parseStage(env.DEMO_STAGE),
    metrics: path.resolve(SOURCE_ROOT, env.DEMO_METRICS || path.join('runs', 'demo', 'metrics.jsonl')),
    neuronsPort: wholeNumber(env, 'DEMO_NEURONS_PORT', 8770),
    fightSeconds: wholeNumber(env, 'DEMO_FIGHT_SECONDS', 180),
    pillars: env.DEMO_PILLARS === '1',
    cueMobSeconds: wholeNumber(env, 'DEMO_CUE_MOB', 60),
    cueAnimalSeconds: wholeNumber(env, 'DEMO_CUE_ANIMAL', 120),
    fightServer: parseAddress('DEMO_FIGHT_SERVER', env.DEMO_FIGHT_SERVER),
    host: config.host,
    port: config.port,
    version: config.version,
    sourceRoot: SOURCE_ROOT
  }
  const names = [settings.player, settings.agent, settings.fighterName].map(n => n.toLowerCase())
  if (new Set(names).size !== names.length) throw new Error('The player, agent and fighter need three different names')
  return settings
}

// A folder of a trained network, as the policy loader reads it
function hasNetwork (run, exists = require('fs').existsSync) {
  return exists(path.join(run, 'fighter', 'policy.npz')) || exists(path.join(run, 'policy.npz'))
}

// The files a 1v1 needs, as a list of what is missing
function missingFighterFiles (settings, exists = require('fs').existsSync) {
  if (settings.duelModule) return exists(settings.duelModule) ? [] : [settings.duelModule]
  const dir = path.dirname(settings.fighterClient)
  const files = [settings.fighterClient, path.join(dir, 'fair_health.js'), path.join(dir, 'mineflayer_fixes.js'), settings.policyScript, settings.fighterRun]
  return files.filter(f => !exists(f))
}

module.exports = { loadSettings, parseStage, parseAddress, missingFighterFiles, hasNetwork }
