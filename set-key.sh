#!/usr/bin/env bash
# Saves your own Anthropic API key for the agents' plain English and !design.
#
#   ./set-key.sh
#
# The key goes in .env in this folder, which git ignores, readable only by you. It stays on this computer.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

ENV_FILE=.env
KEY_LINE='^[[:space:]]*(export[[:space:]]+)?ANTHROPIC_API_KEY[[:space:]]*='

fail() {
  echo "Error: $1" >&2
  exit 1
}

[ ! -L "$ENV_FILE" ] || fail "$ENV_FILE is a link. Replace it with a normal file first."
[ ! -d "$ENV_FILE" ] || fail "$ENV_FILE is a folder."

echo "Your key is saved in $ENV_FILE and stays on this computer."
printf 'Paste your Anthropic API key (nothing shows as you type): '
key=''
IFS= read -r -s key || [ -n "$key" ] || { echo; fail "No key was entered, so nothing changed."; }
echo

key="${key//[[:space:]]/}"
[ -n "$key" ] || fail "No key was entered, so nothing changed."
[[ "$key" =~ ^[A-Za-z0-9_-]+$ ]] || fail "That does not look like an API key, so nothing changed."

umask 077
tmp="$(mktemp "$ENV_FILE.XXXXXX")"
trap 'rm -f "$tmp"' EXIT
chmod 600 "$tmp"

# printf is a shell builtin, so the key never appears in a process list
written=0
if [ -f "$ENV_FILE" ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    if [[ "$line" =~ $KEY_LINE ]]; then
      [ "$written" -eq 1 ] || printf 'ANTHROPIC_API_KEY=%s\n' "$key" >> "$tmp"
      written=1
    else
      printf '%s\n' "$line" >> "$tmp"
    fi
  done < "$ENV_FILE"
fi
[ "$written" -eq 1 ] || printf 'ANTHROPIC_API_KEY=%s\n' "$key" >> "$tmp"

mv -f "$tmp" "$ENV_FILE"
trap - EXIT
chmod 600 "$ENV_FILE"
echo "Saved. Restart the agents to use it."
