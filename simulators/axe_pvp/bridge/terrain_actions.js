// Real game actions for the terrain mechanics: a bot places a cobblestone block or empties a bucket at one of the 9
// spots of combatsim/terrain.py (0 to 7 the feet block's neighbours at feet height, east first then counter
// clockwise seen from above, 8 under the feet). bridge/simterrain.js uses it, and realTerrainOn() reads
// MCSIM_REAL_TERRAIN for anything else that wants a switch.
//
// Blocks: the server takes a use_item_on packet with the clicked block and face, no look needed, within 4.5 (plus
// 1.0) of the eye, in adventure mode only on a block of the item's can_place_on list, and never where a living
// entity stands (BlockItem.place). The bot sends it with mineflayer's _genericPlace and forceLook 'ignore', so its
// head stays on the enemy, as the simulator's terrain.place assumes.
// Buckets: BucketItem.use ray traces from the eye along the look, so the bot must look at the clicked face before
// the use_item packet (mineflayer activateItem sends the current look), which the simulator's bucket() leaves out.

const { Vec3 } = require('vec3')

const SPOTS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]]
const BELOW = 8
const BLOCK_REACH = 4.5
const SLOT_BLOCKS = 5 // the kit's cobblestone, hotbar 5
const SLOT_BUCKET = 6 // and its bucket, hotbar 6
const SOLID = b => b && b.boundingBox === 'block'

const realTerrainOn = () => process.env.MCSIM_REAL_TERRAIN === '1'

// The target block and the block it is placed against (clicked, face up) for a spot, as terrain.spot_target
function spotTarget (bot, spot) {
  const p = bot.entity.position
  const fx = Math.floor(p.x)
  const fy = Math.floor(p.y)
  const fz = Math.floor(p.z)
  if (spot === BELOW) {
    let gy = fy - 1
    while (gy > fy - 40 && !SOLID(bot.blockAt(new Vec3(fx, gy, fz)))) gy--
    if (gy <= fy - 40) return null
    return { target: new Vec3(fx, gy + 1, fz), clicked: new Vec3(fx, gy, fz) }
  }
  const [dx, dz] = SPOTS[spot]
  return { target: new Vec3(fx + dx, fy, fz + dz), clicked: new Vec3(fx + dx, fy - 1, fz + dz) }
}

function withinReach (bot, clicked) {
  const eye = bot.entity.position.offset(0, bot.entity.eyeHeight ?? 1.62, 0)
  const gx = Math.max(clicked.x - eye.x, eye.x - (clicked.x + 1), 0)
  const gy = Math.max(clicked.y - eye.y, eye.y - (clicked.y + 1), 0)
  const gz = Math.max(clicked.z - eye.z, eye.z - (clicked.z + 1), 0)
  return Math.sqrt(gx * gx + gy * gy + gz * gz) < BLOCK_REACH
}

// Places the held block at a spot. Resolves to the target position when the server showed the block, null when the
// spot has no ground, is out of reach, or the server refused it (someone stands there, not a can_place_on block)
async function placeAt (bot, spot, slot = SLOT_BLOCKS) {
  const s = spotTarget(bot, spot)
  if (!s) return null
  const clicked = bot.blockAt(s.clicked)
  if (!clicked || !SOLID(clicked) || !withinReach(bot, s.clicked)) return null
  if (bot.quickBarSlot !== slot) bot.setQuickBarSlot(slot)
  try {
    await bot._placeBlockWithOptions(clicked, new Vec3(0, 1, 0), { forceLook: 'ignore', swingArm: 'right' })
  } catch (e) {
    return null
  }
  return s.target
}

// Empties the bucket in hand at a spot: looks at the top face of the clicked block, then uses the item
async function bucketAt (bot, spot, slot = SLOT_BUCKET) {
  const s = spotTarget(bot, spot)
  if (!s) return null
  const clicked = bot.blockAt(s.clicked)
  if (!clicked || !SOLID(clicked) || !withinReach(bot, s.clicked)) return null
  if (bot.quickBarSlot !== slot) bot.setQuickBarSlot(slot)
  await bot.lookAt(s.clicked.offset(0.5, 1.0, 0.5), true)
  bot.activateItem()
  // the bucket's use ends by itself, the server answers with the fluid block and the empty bucket
  bot.deactivateItem()
  return s.target
}

module.exports = { SPOTS, BELOW, BLOCK_REACH, SLOT_BLOCKS, SLOT_BUCKET, realTerrainOn, spotTarget, withinReach, placeAt, bucketAt }
