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
SYZYGY_PATH="${SYZYGY_PATH:-}"
ONLINE_EGTB_ENABLED="${ONLINE_EGTB_ENABLED:-false}"
ENGINE_THREADS="${ENGINE_THREADS:-1}"
ENGINE_HASH="${ENGINE_HASH:-256}"
PONDER_ENABLED="${PONDER_ENABLED:-false}"
SYZYGY_PROBE_LIMIT="${SYZYGY_PROBE_LIMIT:-5}"
ENGINE_CONTEMPT="${ENGINE_CONTEMPT:-0}"
POLYGLOT_MAX_DEPTH="${POLYGLOT_MAX_DEPTH:-8}"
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

POLYGLOT_ENABLED="false"
if [ -n "$POLYGLOT_BOOK" ]; then
  if [ ! -f "$POLYGLOT_BOOK" ]; then
    echo "ERROR: Configured POLYGLOT_BOOK does not exist: $POLYGLOT_BOOK" >&2
    exit 1
  fi
  POLYGLOT_ENABLED="true"
fi

SYZYGY_ENABLED="false"
ENGINE_SYZYGY_PATH="<empty>"
if [ -n "$SYZYGY_PATH" ]; then
  if [ ! -d "$SYZYGY_PATH" ]; then
    echo "ERROR: Configured SYZYGY_PATH directory does not exist: $SYZYGY_PATH" >&2
    exit 1
  fi
  SYZYGY_ENABLED="true"
  ENGINE_SYZYGY_PATH="$SYZYGY_PATH"
fi

if [ "$ONLINE_EGTB_ENABLED" != "true" ] && [ "$ONLINE_EGTB_ENABLED" != "false" ]; then
  echo "ERROR: ONLINE_EGTB_ENABLED must be 'true' or 'false' (got '$ONLINE_EGTB_ENABLED')" >&2
  exit 1
fi

if [ "$PONDER_ENABLED" != "true" ] && [ "$PONDER_ENABLED" != "false" ]; then
  echo "ERROR: PONDER_ENABLED must be 'true' or 'false' (got '$PONDER_ENABLED')" >&2
  exit 1
fi

if ! [[ "$ENGINE_CONTEMPT" =~ ^-?[0-9]+$ ]] || [ "$ENGINE_CONTEMPT" -lt -100 ] || [ "$ENGINE_CONTEMPT" -gt 100 ]; then
  echo "ERROR: ENGINE_CONTEMPT must be an integer in [-100, 100] (got '$ENGINE_CONTEMPT')" >&2
  exit 1
fi

if ! [[ "$POLYGLOT_MAX_DEPTH" =~ ^[0-9]+$ ]] || [ "$POLYGLOT_MAX_DEPTH" -lt 1 ]; then
  echo "ERROR: POLYGLOT_MAX_DEPTH must be a positive integer (got '$POLYGLOT_MAX_DEPTH')" >&2
  exit 1
fi

RUNTIME_DIR="$(mktemp -d "${TMPDIR:-/tmp}/nnue-lichess-XXXXXX")"
chmod 700 "$RUNTIME_DIR"
cleanup() { rm -rf "$RUNTIME_DIR"; }
trap cleanup EXIT

RUNTIME_CFG="$RUNTIME_DIR/config.yml"
python3 - "$TEMPLATE" "$RUNTIME_CFG" "$ENGINE_DIR" "$EVAL_FILE" "$POLYGLOT_BOOK" "$POLYGLOT_ENABLED" "$SYZYGY_PATH" "$SYZYGY_ENABLED" "$ONLINE_EGTB_ENABLED" "$ENGINE_THREADS" "$ENGINE_SYZYGY_PATH" "$ENGINE_HASH" "$PONDER_ENABLED" "$SYZYGY_PROBE_LIMIT" "$ENGINE_CONTEMPT" "$POLYGLOT_MAX_DEPTH" <<'PY'
import os, sys
(
    template_path,
    out_path,
    engine_dir,
    eval_file,
    book,
    poly_enabled,
    syzygy_path,
    syzygy_enabled,
    online_egtb_enabled,
    engine_threads,
    engine_syzygy_path,
    engine_hash,
    ponder_enabled,
    syzygy_probe_limit,
    engine_contempt,
    polyglot_max_depth,
) = sys.argv[1:17]
token = os.environ["LICHESS_BOT_TOKEN"]
text = open(template_path, "r", encoding="utf-8").read()
text = (
    text.replace("__LICHESS_BOT_TOKEN__", token)
        .replace("__ENGINE_DIR__", engine_dir)
        .replace("__EVAL_FILE__", eval_file)
        .replace("__POLYGLOT_BOOK__", book)
        .replace("__POLYGLOT_ENABLED__", poly_enabled)
        .replace("__SYZYGY_PATH__", syzygy_path)
        .replace("__SYZYGY_ENABLED__", syzygy_enabled)
        .replace("__ONLINE_EGTB_ENABLED__", online_egtb_enabled)
        .replace("__ENGINE_THREADS__", engine_threads)
        .replace("__ENGINE_SYZYGY_PATH__", engine_syzygy_path)
        .replace("__ENGINE_HASH__", engine_hash)
        .replace("__PONDER_ENABLED__", ponder_enabled)
        .replace("__SYZYGY_PROBE_LIMIT__", syzygy_probe_limit)
        .replace("__ENGINE_CONTEMPT__", engine_contempt)
        .replace("__POLYGLOT_MAX_DEPTH__", polyglot_max_depth)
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
for placeholder in (
    "__LICHESS_BOT_TOKEN__",
    "__POLYGLOT_ENABLED__",
    "__SYZYGY_ENABLED__",
    "__ONLINE_EGTB_ENABLED__",
    "__ENGINE_THREADS__",
    "__ENGINE_SYZYGY_PATH__",
    "__ENGINE_HASH__",
    "__PONDER_ENABLED__",
    "__SYZYGY_PROBE_LIMIT__",
    "__ENGINE_CONTEMPT__",
    "__POLYGLOT_MAX_DEPTH__",
):
    assert placeholder not in cfg, f"Placeholder {placeholder} was not substituted"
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

# Run as a foreground child with signal forwarding so EXIT trap always deletes the token config.
child=""
forward_signal() {
  if [ -n "$child" ]; then
    kill -TERM "$child" 2>/dev/null || true
  fi
}
trap forward_signal INT TERM
python3 "$LICHESS_BOT_DIR/lichess-bot.py" --config "$RUNTIME_CFG" &
child=$!
wait "$child"
