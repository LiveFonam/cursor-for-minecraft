function fixSprintPackets (bot) {
  const client = bot._client
  const write = client.write.bind(client)
  client.write = (name, params) => {
    if (name === 'entity_action' && params && typeof params.actionId === 'number') {
      if (params.actionId === 3) params = { ...params, actionId: 'start_sprinting' }
      else if (params.actionId === 4) params = { ...params, actionId: 'stop_sprinting' }
    }
    return write(name, params)
  }
}

function selfTest () {
  const sent = []
  const bot = { _client: { write (name, params) { sent.push([name, params]) } } }
  fixSprintPackets(bot)
  bot._client.write('entity_action', { entityId: 7, actionId: 3, jumpBoost: 0 })
  bot._client.write('entity_action', { entityId: 7, actionId: 4, jumpBoost: 0 })
  bot._client.write('entity_action', { entityId: 7, actionId: 'start_sprinting', jumpBoost: 0 })
  bot._client.write('player_input', { inputs: { shift: true } })
  const ids = sent.filter(([n]) => n === 'entity_action').map(([, p]) => p.actionId)
  if (JSON.stringify(ids) !== JSON.stringify(['start_sprinting', 'stop_sprinting', 'start_sprinting'])) {
    throw new Error(`sprint fix sent ${JSON.stringify(ids)}`)
  }
  if (sent[3][0] !== 'player_input' || sent[3][1].inputs.shift !== true) throw new Error('other packets changed')
  console.log('sprint fix: 3 and 4 become start_sprinting and stop_sprinting, other packets untouched')
}

module.exports = { fixSprintPackets }

if (require.main === module) selfTest()
