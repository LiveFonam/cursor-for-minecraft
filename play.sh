#!/usr/bin/env bash
# Play a best of 3 against the trained fighter on your own computer.
#
#   ./play.sh <your Minecraft name> [best|late|middle|early]
#
# Then open Minecraft 1.21.11, join localhost:25570 and type go in chat. Ctrl-C stops the fight and the server.
# The first run installs what it needs inside this folder and asks you to accept the Minecraft EULA.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SERVER=runs/one-v-one
DUEL=bridge/danger_sensing_agents/demo/aggressive_fighter/duel.js
EULA_URL=https://aka.ms/MinecraftEULA
NODE_MAJOR=22
JAVA_MAJOR=21

fail() {
  echo "Error: $1" >&2
  exit 1
}

need_tool() {
  command -v "$1" >/dev/null 2>&1 || fail "$1 is required. $2"
}

PLAYER="${1:-}"
LEVEL="${2:-best}"
[ -n "$PLAYER" ] || fail "Usage: ./play.sh <your Minecraft name> [best|late|middle|early]"
case "$LEVEL" in
  best) WEIGHTS=weights/best_aggressive_1v1_demo/policy.npz ;;
  late|middle|early) WEIGHTS="weights/training_stages/$LEVEL/policy.npz" ;;
  *) fail "The fighter can be best, late, middle or early, got $LEVEL" ;;
esac

need_tool node "Get Node $NODE_MAJOR or newer from https://nodejs.org"
need_tool npm "It comes with Node, from https://nodejs.org"
need_tool java "Get Java $JAVA_MAJOR or newer from https://adoptium.net"
need_tool python3 "Get Python 3 from https://www.python.org"
need_tool curl "Install it with your system's package manager."
[ "$(node -p 'process.versions.node.split(".")[0]')" -ge "$NODE_MAJOR" ] || fail "Node $NODE_MAJOR or newer is required."
java_found="$(java -version 2>&1 | sed -n 's/.*version "\([0-9]*\).*/\1/p' | head -n 1)"
[ "${java_found:-0}" -ge "$JAVA_MAJOR" ] || fail "Java $JAVA_MAJOR or newer is required."

if [ ! -d bridge/node_modules/mineflayer ]; then
  echo "Installing the bot's packages."
  (cd bridge && npm ci --no-audit --no-fund --loglevel=error)
fi

if ! .venv/bin/python -c 'import numpy' >/dev/null 2>&1; then
  echo "Installing numpy in .venv."
  python3 -m venv .venv
  .venv/bin/python -m pip install --quiet numpy
fi

mkdir -p "$SERVER"
paper="$(ls -t "$SERVER"/paper-*.jar 2>/dev/null | head -n 1 || true)"
if [ -z "$paper" ]; then
  echo "Downloading the Paper 1.21.11 server."
  AGENTS_SERVER_DIR="$PWD/$SERVER" bash bridge/danger_sensing_agents/scripts/setup-server.sh > "$SERVER/setup.log" 2>&1 \
    || { cat "$SERVER/setup.log" >&2; fail "The server could not be downloaded."; }
  paper="$(ls -t "$SERVER"/paper-*.jar | head -n 1)"
fi

if ! grep -qx 'eula=true' "$SERVER/eula.txt" 2>/dev/null; then
  echo "This runs a Minecraft server, which needs you to accept the Minecraft EULA: $EULA_URL"
  read -r -p "Type yes if you have read it and accept it: " answer
  [ "$answer" = yes ] || fail "The EULA was not accepted, so nothing was started."
  echo 'eula=true' > "$SERVER/eula.txt"
fi

echo "Starting the $LEVEL fighter. Join localhost:${ONE_V_ONE_PORT:-25570} in Minecraft 1.21.11 as $PLAYER and type go in chat."
echo "Watch its neurons at http://127.0.0.1:${DEMO_NEURONS_PORT:-8770}"
DEMO_PLAYER="$PLAYER" \
DEMO_PYTHON="$PWD/.venv/bin/python" \
DEMO_DUEL="$PWD/$DUEL" \
DEMO_FIGHTER_LABEL="" \
DEMO_PILLARS=0 \
FIGHTER_WEIGHTS="$WEIGHTS" \
ONE_V_ONE_PAPER="$PWD/$paper" \
exec node bridge/danger_sensing_agents/demo/one_v_one.js
