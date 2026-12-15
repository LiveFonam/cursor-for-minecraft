#!/bin/bash
# The crit and shield raise scenarios again, with the swing 2 to 4 falling ticks in. Needs AXE_BRIDGE (see
# real_scenarios.js). NODE_PATH defaults to the node_modules folder of that bridge.
cd "$(dirname "$0")/.." || exit 1
: "${AXE_BRIDGE:?set AXE_BRIDGE to the axe bridge folder}"
export NODE_PATH=${NODE_PATH:-$AXE_BRIDGE/node_modules}
for L in ${LAGS:-2 3 4}; do
  node adapters/real_scenarios.js --arena 34 --reps 3 --only dmg_crit,shield_raise --critlag $L --out results/real-extra-critlag$L.json
done
