#!/bin/bash
# A fresh Claude reviewer reads the latest fight audit digest and the gaps ledger and ranks what the bot cannot counter,
# what it never uses, and which sim opponents, drills or scripts are missing to train each gap.
#
#   bash review_with_claude.sh
#
# It needs the claude CLI (Claude Code) on PATH. It uses the default model (no model flag, on purpose), no tools, and no saved session. Run it when a review is
# wanted, never per round. Output: reviews/<date>.md next to this script. Inputs: audits/latest-digest.md and
# gaps-ledger.md, both written by fight_audit.py.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DIGEST=$HERE/audits/latest-digest.md
LEDGER=$HERE/gaps-ledger.md
command -v claude >/dev/null 2>&1 || { echo "the claude CLI is not on PATH"; exit 2; }
[ -f "$DIGEST" ] && [ -f "$LEDGER" ] || { echo "no digest or ledger yet, run fight_audit.py on a recording first"; exit 2; }
mkdir -p "$HERE/reviews"
OUT=$HERE/reviews/$(date +%Y-%m-%d).md
[ -e "$OUT" ] && OUT=$HERE/reviews/$(date +%Y-%m-%d-%H%M).md


PROMPT="You are a fresh reviewer of automatic post-fight audits of a Minecraft UHC PvP bot (a neural network plus scripted
moves, played live through mineflayer and trained in a Python simulator). Use only the text on stdin: the latest audit
digest, then the gaps ledger across fights. Write a short Markdown review with 3 ranked sections.
1. What the opponent did that the bot could not counter, most costly first, citing finding keys and a stamp each.
2. Capabilities the bot never used, or used with no effect (inert presses, items held that never landed).
3. For each gap, the sim opponent, drill or scripted move missing to train it. Name an existing sim opponent when one
fits (tower_archer, far_tower_archer, lava_dropper, water_runner, archer, kit_fighter, mineflayer_pvp, synth) and say
what new one is needed when none does. Rank by the win rate you expect it to buy.
Be concrete and brief. Plain sentences, no em dashes, no semicolons."

{
  echo "# Claude review of the fight audits, $(date '+%Y-%m-%d %H:%M')"
  echo
  echo "Inputs: audits/latest-digest.md and gaps-ledger.md. Reviewer: claude -p, default model, no tools."
  echo
} > "$OUT"
{ cat "$DIGEST"; echo; echo "---"; echo; cat "$LEDGER"; } \
  | claude -p "$PROMPT" --tools "" --no-session-persistence >> "$OUT"
status=$?
if [ $status -ne 0 ]; then
  echo "claude -p exited $status, partial output in $OUT"
  exit $status
fi
echo "review written to $OUT"
