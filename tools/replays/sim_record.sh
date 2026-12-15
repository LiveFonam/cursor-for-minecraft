#!/bin/bash
# Simulated fights recorded in the live 3D format, then audited by fight_audit.py.
#   bash tools/replays/sim_record.sh [model.zip] [opponent] [rounds] [envs]
# Defaults: weights/uhc/UHC-G93-X4.zip, tower_archer, 6 rounds, 2 arenas. It waits up to 30 min for 2000 MB of
# available memory, then gives up. Any probe flag below can be overridden from the caller's environment. Recordings go
# to OUT (default tools/replays/sim). PYTHON is the interpreter with the fighter package's dependencies (default python3).
# SYNTH_HOME and SYNTH_WEIGHTS are only needed for the synth opponent (see fighter/src/fighter/synth_bot.py).
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
MODEL=${1:-$REPO/weights/uhc/UHC-G93-X4.zip}
WHO=${2:-tower_archer}
ROUNDS=${3:-6}
ENVS=${4:-2}
OUT=${OUT:-$HERE/sim}
AUDIT=${AUDIT:-$HERE/fight_audit.py}
PYTHON=${PYTHON:-python3}
set -o pipefail

avail() { free -m | awk 'NR==2 {print $7}'; }
for _ in $(seq 1 30); do
  [ "$(avail)" -ge 2000 ] && break
  echo "only $(avail) MB available, waiting a minute for 2000"
  sleep 60
done
[ "$(avail)" -ge 2000 ] || { echo "still under 2000 MB available, not starting"; exit 3; }

export PYTHONPATH=${PYTHONPATH:-$REPO/fighter/src}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export UHC_SCRIPTS_WIN=${UHC_SCRIPTS_WIN:-1} UHC_EAT_RANGE=${UHC_EAT_RANGE:-0} UHC_CLOSE_IN=${UHC_CLOSE_IN:-64}
export SLOT=${SLOT:-scripted-guard} KIT=${KIT:-tier} UHC_ANTI_TOWER=${UHC_ANTI_TOWER:-1} UHC_UNSTICK=${UHC_UNSTICK:-1}
export UHC_SMART_AXE=${UHC_SMART_AXE:-1} UHC_NO_COVER=${UHC_NO_COVER:-1} FLAT=${FLAT:-1}
if [ -n "${SYNTH_HOME:-}" ]; then
  export SYNTH_HOME SYNTH_WEIGHTS=${SYNTH_WEIGHTS:-$SYNTH_HOME/training/runs/pvp7/champion_stage6.pt}
fi

LOG=$(mktemp "${TMPDIR:-/tmp}/sim_record.XXXXXX")
nice -n 15 timeout 3600 "$PYTHON" "$HERE/sim_record.py" \
  --model "$MODEL" --opponent "$WHO" --rounds "$ROUNDS" --envs "$ENVS" --out "$OUT" 2>&1 | tee "$LOG"
status=$?
REC=$(grep '^RECORDING ' "$LOG" | tail -1 | cut -d' ' -f2-)
rm -f "$LOG"
[ -n "$REC" ] && [ "${NO_AUDIT:-0}" != 1 ] && "$PYTHON" "$AUDIT" "$REC"
exit $status
