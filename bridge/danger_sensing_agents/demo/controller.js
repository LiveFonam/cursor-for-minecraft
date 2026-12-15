// Runs the demo: one state at a time (idle, run or duel), every order from the one demo player.

const { parseDemoCommand, parseCameraWords, parseHasteWords, parseFightWords, HELP_LINES } = require('./words')
const scene = require('./scene')
const { namesOf } = require('../goal_plan')
const show = require('./show')
const { startWorldDuel, endWorldDuel, recoverWorldDuel } = require('./world_duel')

const PURGE_MS = 4000
const CAMERA_MS = 3000
const CAMERA_TRIES = 3
const DUEL_POLL_MS = 1000
const DUEL_READY_MS = 90000
const LOAD_TRIES = 10
const LOAD_WAIT_MS = 500
const HANDOVER_TRIES = 12
const HANDOVER_WAIT_MS = 500

const sameName = (a, b) => String(a).toLowerCase() === String(b).toLowerCase()
const defaultSleep = ms => new Promise(resolve => setTimeout(resolve, ms))
const REAL_TIMERS = { setInterval, clearInterval, setTimeout, clearTimeout, now: () => Date.now() }

class DemoController {
  // agents: agentBot(), stopAgent(), runTask(text), forgetChest(pos). spawnDuel(options) gives an emitter of 'ready' and
  // 'exit' with go() and stop()
  constructor ({ settings, rcon, agents, spawnDuel, log = () => {}, sleep = defaultSleep, timers = REAL_TIMERS, hostile, rng = Math.random }) {
    this.rng = rng
    this.s = settings
    this.rcon = rcon
    this.agents = agents
    this.spawnDuel = spawnDuel
    this.log = log
    this.sleep = sleep
    this.timers = timers
    this.hostile = hostile || scene.hostileToRemove(settings.version)
    this.stage = settings.stage
    this.state = 'idle'
    this.queue = Promise.resolve()
    this.purgeTimer = null
    this.cameraTimer = null
    this.cues = []
    this.duelRun = null
    this.taskItem = null
    this.baseLoaded = false
    this.following = false
    this.hasteOn = false
    this.bodyUp = false
    this.playerBack = false
    this.handFrom = 0
    this.taskCount = 1
    this.purging = false
  }

  async send (command) {
    try {
      return String(await this.rcon.send(command))
    } catch (err) {
      this.log(`console: ${command.split(' ')[0]} failed: ${err.message}`)
      return ''
    }
  }

  async sendAll (commands) {
    for (const c of commands) await this.send(c)
  }

  async sendLoaded (command) {
    for (let i = 0; i < LOAD_TRIES; i++) {
      const reply = await this.send(command)
      if (!/not loaded/i.test(reply)) return reply
      await this.sleep(LOAD_WAIT_MS)
    }
    throw new Error('the arena did not load')
  }

  tell (text) {
    return this.send(`tellraw ${this.s.player} ${JSON.stringify(String(text))}`)
  }

  enqueue (job) {
    const next = this.queue.then(job).catch(async err => {
      this.log(`demo: ${err.stack || err.message}`)
      await this.tell(`Demo problem: ${err.message}`)
    })
    this.queue = next
    return next
  }

  async begin (stage) {
    if (!this.stage) this.stage = stage
    await this.sendAll(scene.WORLD_RULES)
    this.purgeTimer = this.timers.setInterval(() => { this.purge().catch(() => {}) }, PURGE_MS)
    await this.enqueue(() => this.reset())
    await this.enqueue(() => recoverWorldDuel(this))
  }

  close () {
    if (this.purgeTimer) this.timers.clearInterval(this.purgeTimer)
    this.purgeTimer = null
    this.clearRun()
    this.removeBody()
    if (this.baseLoaded) this.send(`forceload remove ${scene.baseChunks(this.stage)}`)
    this.baseLoaded = false
    if (this.duelRun) {
      const run = this.duelRun
      this.timers.clearInterval(run.timer)
      if (run.barTimer) this.timers.clearTimeout(run.barTimer)
      if (run.chatTimer) this.timers.clearInterval(run.chatTimer)
      this.sendAll([...show.clearCommands([this.s.player, run.fighter ?? this.s.fighterName]), ...scene.pillarClearCommands(this.stage, run.pillars || [])])
      run.child.stop()
      this.duelRun = null
    }
  }

  async purge () {
    if (this.purging) return
    this.purging = true
    try {
      await this.sendAll(scene.purgeCommands(this.hostile))
    } finally {
      this.purging = false
    }
  }

  // true when the line was the demo's to handle, false when the agents should read it
  async handle (text, sender) {
    if (!sameName(sender, this.s.player)) return true
    const c = parseDemoCommand(text)
    if (c?.error) {
      await this.tell(c.error)
      return true
    }
    if (c) {
      if (c.name === 'stop' && this.duelRun) {
        this.duelRun.stopped = true
        if (this.duelRun.world) this.stayPut = true
        this.duelRun.child.stop()
      }
      // the camera never waits in line behind a task
      if (c.name === 'follow' || c.name === 'unfollow' || c.name === 'haste') await this.dispatch(c)
      else await this.enqueue(() => this.dispatch(c))
      return true
    }
    if (String(text).trim().startsWith('!')) return false
    const fight = this.s.fightServer ? parseFightWords(text) : null
    if (fight) {
      await this.enqueue(() => this.dispatch(fight))
      return true
    }
    const camera = parseCameraWords(text)
    if (camera) {
      await this.dispatch(camera)
      return true
    }
    const speed = parseHasteWords(text)
    if (speed) {
      await this.dispatch(speed)
      if (!speed.alsoTask) return true
    }
    if (this.state !== 'idle') {
      await this.tell(`Busy with the ${this.state}. Type !stop first.`)
      return true
    }
    await this.enqueue(() => this.agents.runTask(text))
    return true
  }

  dispatch (c) {
    switch (c.name) {
      case 'help': return this.help()
      case 'haste': return this.haste(c.on)
      case 'reset': return this.reset()
      case 'chest': return this.reset({ stocked: true })
      case 'follow': return this.followOn()
      case 'unfollow': return this.followOff()
      case 'stop': return this.stop()
      case 'duel': return this.s.fightServer ? this.toFightServer() : startWorldDuel(this)
      case 'mob':
      case 'animal': return this.force(c.kind)
    }
  }

  async help () {
    for (const line of HELP_LINES) await this.tell(line)
  }

  clearRun () {
    this.clearCamera()
    this.clearCues()
    this.following = false
    this.playerBack = false
    this.taskItem = null
  }

  clearCamera () {
    if (this.cameraTimer) this.timers.clearTimeout(this.cameraTimer)
    this.cameraTimer = null
  }

  clearCues () {
    for (const t of this.cues) this.timers.clearTimeout(t)
    this.cues = []
  }

  // Ends whatever is running. The state goes first, so the agent's job ending is not read as a finished task
  async quiet () {
    this.state = 'idle'
    this.clearRun()
    await this.removeBody()
    if (this.duelRun) await this.endDuel('stopped')
    await this.agents.stopAgent()
  }

  // Everyone back in the base. stocked: the chest holds what a diamond pickaxe needs
  async reset ({ stocked = false } = {}) {
    await this.quiet()
    await this.send(`forceload add ${scene.baseChunks(this.stage)}`)
    this.baseLoaded = true
    for (const c of scene.resetCommands(this.s, this.stage, { stocked })) await this.sendLoaded(c)
    if (this.hasteOn) await this.send(scene.hasteCommand(this.s.agent))  // the reset clears effects
    await this.agents.reapplyEffects?.()
    this.agents.holdAtBase?.()
    this.agents.forgetChest?.(scene.baseLayout(this.stage).chest)
    await this.tell(stocked ? 'Scene ready, the chest is stocked for a diamond pickaxe. Say a task, or !help.' : 'Scene ready. The chest is empty, !chest stocks it. Say a task, or !help.')
  }

  async stop () {
    // a fight in the world ends where it is, with everyone's game mode put back
    const stayPut = this.stayPut || !!this.duelRun?.world
    this.stayPut = false
    await this.quiet()
    if (stayPut) return
    const p = scene.spots(this.stage).player
    await this.send(`gamemode creative ${this.s.player}`)
    await this.send(`tp ${this.s.player} ${p.x + 0.5} ${p.y} ${p.z + 0.5}`)
    await this.tell('Stopped.')
  }

  // How many of the item he holds. A count of 0 only reads, it clears nothing
  async heldCount (item) {
    let n = 0
    for (const name of namesOf(item)) {
      const m = (await this.send(`clear ${this.s.player} minecraft:${name} 0`)).match(/Found (\d+)/i)
      if (m) n += Number(m[1])
    }
    return n
  }

  // His body stays where he stood, looking at the agent's start spot. If it cannot be placed the task goes on without it
  async placeBody () {
    const P = this.s.player
    const m = (await this.send(`data get entity ${P} Pos`)).match(/\[(-?[\d.]+)d, (-?[\d.]+)d, (-?[\d.]+)d\]/)
    const home = scene.spots(this.stage).player
    const p = m ? { x: +m[1], y: +m[2], z: +m[3] } : { x: home.x + 0.5, y: home.y, z: home.z + 0.5 }
    this.bodyUp = true
    await this.send(scene.bodyCommand(P, p, scene.yawToAgent(this.stage, p)))
  }

  async removeBody () {
    if (!this.bodyUp) return
    this.bodyUp = false
    await this.send(scene.REMOVE_BODY)
  }

  // The agent began a task: he stays where he is as a spectator, free to look around or fly after it
  async taskStarted (item = null, count = 1) {
    if (this.state !== 'idle') return
    this.state = 'run'
    this.taskItem = item
    this.taskCount = count
    this.playerBack = false
    this.handFrom = item ? await this.heldCount(item) : 0
    if (this.state !== 'run') return
    await this.placeBody()
    if (this.state !== 'run') {
      await this.removeBody()
      return
    }
    await this.send(`gamemode spectator ${this.s.player}`)
    const cue = (seconds, kind) => {
      if (seconds > 0) this.cues.push(this.timers.setTimeout(() => { this.cue(kind).catch(() => {}) }, seconds * 1000))
    }
    cue(this.s.cueMobSeconds, 'zombie')
    cue(this.s.cueAnimalSeconds, 'cow')
  }

  // Off unless asked for. It stays on through tasks, deaths and resets until it is switched off
  async haste (on) {
    this.hasteOn = on ?? !this.hasteOn
    await this.send(this.hasteOn ? scene.hasteCommand(this.s.agent) : scene.endHasteCommand(this.s.agent))
    await this.tell(this.hasteOn ? 'The agent has Haste. !haste to turn it off.' : 'Haste is off.')
  }

  async followOn () {
    if (this.state !== 'run' || this.playerBack) {
      await this.tell('You can take the agent\'s view during a task.')
      return
    }
    this.following = true
    await this.follow()
    await this.tell('You are seeing through the agent. !spec to fly free.')
  }

  async followOff () {
    const was = this.following
    this.following = false
    this.clearCamera()
    if (was && this.state === 'run') await this.send(`execute as ${this.s.player} run spectate`)
    await this.tell('You are free to fly.')
  }

  async follow () {
    if (this.state !== 'run' || !this.following) return
    const bot = this.agents.agentBot()
    if (!bot?.entity || bot.health <= 0) return
    await this.send(`spectate ${this.s.agent} ${this.s.player}`)
  }

  // A new life is a new entity, so a follower's camera is pointed at it again, and once more in case it was too early.
  // A player flying free stays free
  agentSpawned () {
    // effects end with a death, so a new life gets Haste again if it is switched on
    if (this.hasteOn && this.agents.agentBot()?.health > 0) this.send(scene.hasteCommand(this.s.agent)).catch(() => {})
    if (this.state === 'run' && this.following) {
      // tried a few times, since a new body lands late
      this.clearCamera()
      let left = CAMERA_TRIES
      const again = () => {
        this.cameraTimer = this.timers.setTimeout(() => {
          this.cameraTimer = null
          this.follow().catch(() => {})
          if (--left > 0 && this.state === 'run' && this.following) again()
        }, CAMERA_MS)
      }
      again()
    }
    return this.follow()
  }

  cue (kind) {
    if (this.state !== 'run') return Promise.resolve()
    return this.force(kind)
  }

  async playerToBase () {
    const P = this.s.player
    const p = scene.spots(this.stage).player
    await this.removeBody()
    // survival first: it ends a spectator's flight, so he lands on the floor where the item will come
    await this.sendAll([`gamemode survival ${P}`, `gamemode creative ${P}`, `tp ${P} ${p.x + 0.5} ${p.y} ${p.z + 0.5} -90 0`])
  }

  // The agent is back at the base with the item: he comes to his spot from wherever he flew. false when the task is over
  async playerHome () {
    if (this.state !== 'run') return false
    if (this.playerBack) return true
    this.playerBack = true
    this.following = false
    this.clearCamera()
    this.clearCues()
    await this.playerToBase()
    return this.state === 'run'
  }

  async taskEnded (result) {
    if (this.state !== 'run') return
    const [item, want, from, back] = [this.taskItem, this.taskCount, this.handFrom, this.playerBack]
    this.clearRun()
    this.state = 'idle'
    if (!back) await this.playerToBase()
    let gave = false
    if (item && result === 'done') {
      for (let i = 0; i < HANDOVER_TRIES && !gave; i++) {
        gave = (await this.heldCount(item)) - from >= want
        if (!gave) await this.sleep(HANDOVER_WAIT_MS)
      }
    }
    const what = item ? item.replace(/_/g, ' ') : 'task'
    if (gave) await this.tell(`Done: you have the ${what}.`)
    else if (item && result === 'done') await this.tell(`The agent finished, but you did not pick up the ${what}.`)
    else await this.tell(`The ${what} ended: ${result}.`)
    this.agents.holdAtBase?.()
  }

  async force (kind) {
    const bot = this.agents.agentBot()
    if (!bot?.entity) {
      await this.tell('The agent is not in the world right now.')
      return
    }
    const { Vec3 } = require('vec3')
    const spot = scene.openSpot((x, y, z) => bot.blockAt(new Vec3(x, y, z)), bot.entity.position)
    if (!spot) {
      await this.tell(`No open ground by the agent for a ${kind}.`)
      return
    }
    await this.sendAll(scene.forcedCommands(kind, spot))
    await this.tell(`A ${kind} is by the agent.`)
  }

  deaths (name) {
    return this.send(`scoreboard players get ${name} ${scene.DEATHS}`).then(scene.parseScore)
  }

  async ruleValue (rule) {
    const m = (await this.send(`gamerule ${rule}`)).match(/(true|false)\s*$/i)
    return m ? m[1].toLowerCase() : null
  }

  // The 1v1 has its own server: everything here stops, he stands at his spot with no effects, then goes over
  async toFightServer () {
    const P = this.s.player
    await this.quiet()
    this.agents.holdAtBase?.()
    await this.playerToBase()
    await this.send(`effect clear ${P}`)
    await this.tell('Off to the 1v1 server. Type go there to start.')
    const reply = await this.send(scene.transferCommand(this.s.fightServer, P))
    this.log(`1v1 server: ${reply.trim() || 'no reply'}`)
    if (/unknown|incorrect|no player|expected/i.test(reply)) await this.tell(`Could not move you: ${reply.trim()}`)
  }

  // On the way out, a fight in the world still hands everything back
  async finishWorldDuel () {
    const run = this.duelRun
    if (!run?.world) return
    run.stopped = true
    run.child.stop()
    await this.enqueue(() => this.finishDuel(run, 'stopped'))
  }

  // The arena fight of the separate match server
  async duel () {
    await this.quiet()
    this.state = 'duel'
    const { player: P, fighterName: F } = this.s
    const spots = scene.duelSpots(this.stage)
    const arena = scene.arenaOf(this.stage)
    const chunks = scene.arenaChunks(this.stage)
    const regen = await this.ruleValue('natural_health_regeneration')
    await this.send(`forceload add ${chunks}`)
    for (const c of scene.arenaCommands(this.stage)) await this.sendLoaded(c)
    await this.send(`scoreboard objectives add ${scene.DEATHS} deathCount`)
    await this.send(`whitelist add ${F}`)
    await this.send('gamerule pvp true')
    await this.send('gamerule natural_health_regeneration false')
    await this.sendAll(show.healthCommands())
    await this.sendAll(show.nameCommands(F, this.s.fighterLabel))
    const child = this.spawnDuel({
      name: F,
      enemy: P,
      host: this.s.host,
      port: this.s.port,
      version: this.s.version,
      arena,
      client: this.s.fighterClient,
      policy: this.s.policyScript,
      run: this.s.fighterRun,
      python: this.s.python,
      sourceRoot: this.s.sourceRoot,
      neuronsPort: this.s.neuronsPort
    })
    const run = { child, chunks, regen, timer: null, p: 0, f: 0, deadline: 0, polling: false }
    this.duelRun = run
    child.once('exit', () => {
      if (this.duelRun === run) this.enqueue(() => this.finishDuel(run, 'crashed'))
    })
    await this.tell('Loading the fighter...')
    const ready = await new Promise(resolve => {
      const timer = this.timers.setTimeout(() => resolve(false), DUEL_READY_MS)
      child.once('ready', () => { this.timers.clearTimeout(timer); resolve(true) })
      child.once('exit', () => { this.timers.clearTimeout(timer); resolve(false) })
    })
    if (this.duelRun !== run) return
    if (!ready) {
      await this.finishDuel(run, 'crashed')
      return
    }
    run.pillars = this.s.pillars ? scene.pillarLayout(this.stage, this.rng) : []
    try {
      for (const c of scene.pillarCommands(this.stage, run.pillars)) await this.sendLoaded(c)
    } catch (err) {
      this.log(`duel: ${err.message}`)
      await this.finishDuel(run, 'crashed')
      return
    }
    await this.sendAll(scene.fighterKitCommands(P, spots.player, spots.player.yaw, scene.PLAYER_KIT))
    await this.sendAll(scene.fighterKitCommands(F, spots.fighter, spots.fighter.yaw))
    run.p = await this.deaths(P)
    run.f = await this.deaths(F)
    await show.seedHealth({ send: c => this.send(c), sleep: this.sleep, name: P })
    const food = this.startFood?.(P)
    const counted = await show.countdown({
      send: c => this.send(c),
      sleep: this.sleep,
      viewer: P,
      names: [P, F],
      pins: [{ name: P, ...spots.player }, { name: F, ...spots.fighter }],
      live: () => this.duelRun === run
    })
    if (food) await food.catch(() => {})
    if (!counted || this.duelRun !== run) return
    this.startFightClock(run)
  }

  // The count is over: the fighter goes, and the fight runs until a death or the time limit
  startFightClock (run) {
    run.barTimer = this.timers.setTimeout(() => { this.send(`bossbar remove ${show.BAR}`).catch(() => {}) }, show.FIGHT_TEXT_MS)
    run.child.go()
    run.deadline = this.timers.now() + this.s.fightSeconds * 1000
    run.timer = this.timers.setInterval(() => {
      if (run.polling || this.duelRun !== run) return
      run.polling = true
      this.duelTick(run).catch(() => {}).finally(() => { run.polling = false })
    }, DUEL_POLL_MS)
  }

  async duelTick (run) {
    const [p, f] = [await this.deaths(this.s.player), await this.deaths(run.fighter ?? this.s.fighterName)]
    if (this.duelRun !== run) return
    if (p > run.p) await this.enqueue(() => this.finishDuel(run, 'fighter'))
    else if (f > run.f) await this.enqueue(() => this.finishDuel(run, 'player'))
    else if (this.timers.now() >= run.deadline) await this.enqueue(() => this.finishDuel(run, 'time'))
    else await this.sendHealth(run)
  }

  // The opponent's real health for the neuron screen. It goes to the page only and never into the fighter's inputs
  async sendHealth (run) {
    if (!this.s.neuronsPort || !run.child.hp) return
    const hp = scene.parseHealth(await this.send(`scoreboard players get ${this.s.player} ${show.HEALTH}`))
    if (hp !== null && this.duelRun === run) run.child.hp(hp)
  }

  async finishDuel (run, outcome) {
    if (this.duelRun !== run) return
    await this.endDuel(run.stopped ? 'stopped' : outcome)
    if (this.state === 'duel') this.state = 'idle'
  }

  async endDuel (outcome) {
    const run = this.duelRun
    if (!run) return
    if (run.world) return endWorldDuel(this, run, outcome)
    this.duelRun = null
    if (run.timer) this.timers.clearInterval(run.timer)
    if (run.barTimer) this.timers.clearTimeout(run.barTimer)
    const { player: P, fighterName: F } = this.s
    await this.sendAll(show.clearCommands([P, F]))
    run.child.stop()
    const a = scene.arenaOf(this.stage)
    if (run.regen) await this.send(`gamerule natural_health_regeneration ${run.regen}`)
    await this.send(`kill @e[type=minecraft:item,x=${a.x},y=${a.y},z=${a.z},distance=..30]`)
    await this.send(`kill @e[type=minecraft:arrow,x=${a.x},y=${a.y},z=${a.z},distance=..30]`)
    await this.sendAll(scene.pillarClearCommands(this.stage, run.pillars || []))
    await this.send(`forceload remove ${run.chunks}`)
    await this.send(`whitelist remove ${F}`)
    await this.sendAll(this.duelReturnCommands())
    const words = {
      fighter: 'The fighter won.',
      player: 'You beat the fighter!',
      time: 'Time is up, a draw.',
      crashed: 'The fighter could not run, so the fight is off.',
      stopped: 'Fight stopped.'
    }
    await this.tell(words[outcome])
    this.onDuelEnd?.(outcome)
  }

  // Where the player goes when a fight ends: back to his spot in the base
  duelReturnCommands () {
    const P = this.s.player
    const p = scene.spots(this.stage).player
    return [`clear ${P}`, `effect clear ${P}`, `effect give ${P} instant_health 1 3 true`, `gamemode creative ${P}`,
      `tp ${P} ${p.x + 0.5} ${p.y} ${p.z + 0.5} -90 0`]
  }
}

module.exports = { DemoController }
