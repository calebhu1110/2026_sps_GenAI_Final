#!/usr/bin/env bash
# Start the local scheduling demo. Everything runs on this machine.
#
#   bash scripts/run_demo.sh            # default port 8000 (next free one if taken)
#   PORT=9000 bash scripts/run_demo.sh
#
# Steps: Ollama running -> fire-parser-v1 present -> free port -> start backend
# -> wait for /api/health -> warm the model with one synthetic sentence -> print URL.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
MODEL="${DEMO_MODEL:-fire-parser-v1}"
PORT="${PORT:-8000}"
PY="${ROOT}/.venv/bin/python"
LOG_DIR="${ROOT}/data/demo"
LOG="${LOG_DIR}/server.log"

fail() { printf '\n✗ %s\n' "$1" >&2; [ $# -gt 1 ] && printf '  → %s\n' "${@:2}" >&2; exit 1; }
ok()   { printf '✓ %s\n' "$1"; }

[ -x "${PY}" ] || fail "Python virtual environment not found: ${PY}" "Run first: uv sync --group demo"
"${PY}" -c "import fastapi, uvicorn" 2>/dev/null \
  || fail "fastapi / uvicorn are missing" "Run once (needs network): uv sync --group demo"
command -v curl >/dev/null || fail "curl not found" "Install curl and try again"

# 1. Ollama running?
if ! curl -sf -m 3 "${OLLAMA_URL}/api/tags" >/dev/null; then
  fail "Ollama is not running (no response from ${OLLAMA_URL})" \
       "In another terminal run: ollama serve (or open the Ollama app), then rerun this script"
fi
ok "Ollama is running (${OLLAMA_URL})"

# 2. Model present?
if command -v ollama >/dev/null; then
  ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -Eq "^${MODEL}(:latest)?$" \
    || fail "Model ${MODEL} not found" \
            "Create it from the fine-tuned GGUF: ollama create ${MODEL} -f <your Modelfile>" \
            "Models available now: $(ollama list 2>/dev/null | awk 'NR>1 {print $1}' | paste -sd ' ' -)"
else
  curl -sf -m 3 "${OLLAMA_URL}/api/tags" | "${PY}" -c \
    "import json,sys; n=[m['name'] for m in json.load(sys.stdin)['models']]; sys.exit(0 if '${MODEL}' in n or '${MODEL}:latest' in n else 1)" \
    || fail "Model ${MODEL} not found" "Run: ollama create ${MODEL} -f <your Modelfile>"
fi
ok "Model ${MODEL} is available"

# 3. Free port (try 20 ports from ${PORT}).
port_free() { "${PY}" -c "import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try: s.bind(('127.0.0.1', int(sys.argv[1])))
except OSError: sys.exit(1)" "$1"; }
CHOSEN=""
for candidate in $(seq "${PORT}" $((PORT + 19))); do
  if port_free "$candidate"; then CHOSEN="$candidate"; break; fi
  echo "  Port $candidate is in use, trying the next one"
done
[ -n "${CHOSEN}" ] || fail "Ports ${PORT} to $((PORT + 19)) are all in use" "Use PORT=<another port> bash scripts/run_demo.sh"
PORT="${CHOSEN}"
ok "Using port ${PORT}"

# 4. Start backend and wait for /api/health.
mkdir -p "${LOG_DIR}"
LOCAL_BASE_URL="${OLLAMA_URL}/v1" DEMO_MODEL="${MODEL}" \
  "${PY}" -m uvicorn --factory app.main:create_app --host 127.0.0.1 --port "${PORT}" >"${LOG}" 2>&1 &
SERVER_PID=$!
cleanup() { kill "${SERVER_PID}" 2>/dev/null; wait "${SERVER_PID}" 2>/dev/null; }
trap 'cleanup; echo; echo "Demo server stopped"; exit 0' INT TERM

BASE="http://127.0.0.1:${PORT}"
for _ in $(seq 1 40); do
  if curl -sf -m 2 "${BASE}/api/health" | grep -q '"ok":true'; then break; fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    tail -n 20 "${LOG}" >&2
    fail "Backend failed to start (last 20 lines of ${LOG} above)" "Fix the error shown and try again"
  fi
  sleep 0.5
done
if ! curl -sf -m 2 "${BASE}/api/health" | grep -q '"ok":true'; then
  tail -n 20 "${LOG}" >&2; cleanup
  fail "Backend did not answer /api/health within 20 seconds" "See ${LOG}"
fi
ok "Backend started (PID ${SERVER_PID}, log: ${LOG})"

# 5. Warm up the model with one synthetic sentence.
echo "  Warming up the model (the first load can take 10–60 seconds)…"
WARM="$(curl -s -m 180 -o /dev/stderr -w '%{http_code}' -X POST "${BASE}/api/warmup" 2>"${LOG_DIR}/warmup.json")"
if [ "${WARM}" != "200" ]; then
  echo "  Response: $(cat "${LOG_DIR}/warmup.json")" >&2
  cleanup
  fail "Model warm-up failed (HTTP ${WARM})" \
       "Check that ollama serve is healthy and ${MODEL} answers: ollama run ${MODEL} \"hello\""
fi
ok "Model responded: $(cat "${LOG_DIR}/warmup.json")"

printf '\n==> Demo ready: %s\n    (Ctrl-C to stop)\n\n' "${BASE}"
wait "${SERVER_PID}"
