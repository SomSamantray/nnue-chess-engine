#!/usr/bin/env bash
set -euo pipefail

# Hardened launcher for NNUE-Chess on Lichess via lichess-bot (R8).
# Injects LICHESS_BOT_TOKEN strictly from the environment into a 0600 temp config
# and deletes it on exit so credentials never touch the git working tree.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TEMPLATE="$SCRIPT_DIR/config.yml.example"
ENGINE_DIR="${ENGINE_DIR:-$REPO_ROOT/engine/build}"
ENGINE_BIN="$ENGINE_DIR/nnue-chess"
EVAL_FILE="${EVAL_FILE:-<empty>}"
POLYGLOT_BOOK="${POLYGLOT_BOOK:-}"
LICHESS_BOT_DIR="${LICHESS_BOT_DIR:-$REPO_ROOT/../lichess-bot}"

CHECK_ONLY=false
if [ "${1:-}" = "--check" ] || [ "${1:-}" = "--dry-run" ]; then
  CHECK_ONLY=true
fi

if [ -z "${LICHESS_BOT_TOKEN:-}" ]; then
  echo "ERROR: LICHESS_BOT_TOKEN environment variable is required (scope: bot:play)." >&2
  exit 1
fi

if [ ! -f "$TEMPLATE" ]; then
  echo "ERROR: Missing config template at $TEMPLATE" >&2
  exit 1
fi

if [ ! -x "$ENGINE_BIN" ]; then
  echo "ERROR: Compiled engine binary not found or not executable at $ENGINE_BIN" >&2
  echo "Build it first with: make -C engine release" >&2
  exit 1
fi

if [ "$EVAL_FILE" != "<empty>" ] && [ ! -f "$EVAL_FILE" ]; then
  echo "ERROR: Configured EVAL_FILE does not exist: $EVAL_FILE" >&2
  exit 1
fi

RUNTIME_DIR="$(mktemp -d "${TMPDIR:-/tmp}/nnue-lichess-XXXXXX")"
chmod 700 "$RUNTIME_DIR"
cleanup() { rm -rf "$RUNTIME_DIR"; }
trap cleanup EXIT

RUNTIME_CFG="$RUNTIME_DIR/config.yml"
python3 - "$TEMPLATE" "$RUNTIME_CFG" "$ENGINE_DIR" "$EVAL_FILE" "$POLYGLOT_BOOK" <<'PY'
import os, sys
template_path, out_path, engine_dir, eval_file, book = sys.argv[1:6]
token = os.environ["LICHESS_BOT_TOKEN"]
text = open(template_path, "r", encoding="utf-8").read()
text = (
    text.replace("__LICHESS_BOT_TOKEN__", token)
        .replace("__ENGINE_DIR__", engine_dir)
        .replace("__EVAL_FILE__", eval_file)
        .replace("__POLYGLOT_BOOK__", book)
)
fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    fh.write(text)
PY

if [ "$CHECK_ONLY" = true ]; then
  # Verify token was injected without printing it, and confirm strict challenge guards remain intact.
  python3 - "$RUNTIME_CFG" <<'PY'
import sys
cfg = open(sys.argv[1], "r", encoding="utf-8").read()
assert "__LICHESS_BOT_TOKEN__" not in cfg, "Token placeholder was not substituted"
assert "concurrency: 1" in cfg, "concurrency cap missing"
assert "from_position: false" in cfg, "from_position guard missing"
assert "- standard" in cfg, "standard variant restriction missing"
print("PASS: deploy/run_bot.sh config check succeeded (token redacted).")
PY
  exit 0
fi

if [ ! -f "$LICHESS_BOT_DIR/lichess-bot.py" ]; then
  echo "ERROR: lichess-bot not found at $LICHESS_BOT_DIR" >&2
  echo "Clone https://github.com/lichess-bot-devs/lichess-bot and set LICHESS_BOT_DIR." >&2
  exit 1
fi

exec python3 "$LICHESS_BOT_DIR/lichess-bot.py" --config "$RUNTIME_CFG"
