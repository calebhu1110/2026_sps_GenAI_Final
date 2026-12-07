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

[ -x "${PY}" ] || fail "找不到 Python 虛擬環境：${PY}" "請先執行：uv sync --group demo"
"${PY}" -c "import fastapi, uvicorn" 2>/dev/null \
  || fail "缺少 fastapi / uvicorn" "請先執行（只需一次，需要網路）：uv sync --group demo"
command -v curl >/dev/null || fail "找不到 curl" "請安裝 curl 後再試"

# 1. Ollama running?
if ! curl -sf -m 3 "${OLLAMA_URL}/api/tags" >/dev/null; then
  fail "Ollama 沒有在跑（${OLLAMA_URL} 無回應）" \
       "請在另一個終端機執行：ollama serve（或打開 Ollama app），再重新執行本腳本"
fi
ok "Ollama 正在執行（${OLLAMA_URL}）"

# 2. Model present?
if command -v ollama >/dev/null; then
  ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -Eq "^${MODEL}(:latest)?$" \
    || fail "找不到模型 ${MODEL}" \
            "請用微調後的 GGUF 建立模型：ollama create ${MODEL} -f <你的 Modelfile>" \
            "目前已有的模型：$(ollama list 2>/dev/null | awk 'NR>1 {print $1}' | paste -sd ' ' -)"
else
  curl -sf -m 3 "${OLLAMA_URL}/api/tags" | "${PY}" -c \
    "import json,sys; n=[m['name'] for m in json.load(sys.stdin)['models']]; sys.exit(0 if '${MODEL}' in n or '${MODEL}:latest' in n else 1)" \
    || fail "找不到模型 ${MODEL}" "請執行：ollama create ${MODEL} -f <你的 Modelfile>"
fi
ok "模型 ${MODEL} 存在"

# 3. Free port (try 20 ports from ${PORT}).
port_free() { "${PY}" -c "import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try: s.bind(('127.0.0.1', int(sys.argv[1])))
except OSError: sys.exit(1)" "$1"; }
CHOSEN=""
for candidate in $(seq "${PORT}" $((PORT + 19))); do
  if port_free "$candidate"; then CHOSEN="$candidate"; break; fi
  echo "  埠號 $candidate 已被佔用，改試下一個"
done
[ -n "${CHOSEN}" ] || fail "埠號 ${PORT} 到 $((PORT + 19)) 都被佔用" "請用 PORT=<其他埠號> bash scripts/run_demo.sh"
PORT="${CHOSEN}"
ok "使用埠號 ${PORT}"

# 4. Start backend and wait for /api/health.
mkdir -p "${LOG_DIR}"
LOCAL_BASE_URL="${OLLAMA_URL}/v1" DEMO_MODEL="${MODEL}" \
  "${PY}" -m uvicorn --factory app.main:create_app --host 127.0.0.1 --port "${PORT}" >"${LOG}" 2>&1 &
SERVER_PID=$!
cleanup() { kill "${SERVER_PID}" 2>/dev/null; wait "${SERVER_PID}" 2>/dev/null; }
trap 'cleanup; echo; echo "已停止 demo 伺服器"; exit 0' INT TERM

BASE="http://127.0.0.1:${PORT}"
for _ in $(seq 1 40); do
  if curl -sf -m 2 "${BASE}/api/health" | grep -q '"ok":true'; then break; fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    tail -n 20 "${LOG}" >&2
    fail "後端啟動失敗（上面是 ${LOG} 的最後 20 行）" "請依錯誤訊息修正後重試"
  fi
  sleep 0.5
done
if ! curl -sf -m 2 "${BASE}/api/health" | grep -q '"ok":true'; then
  tail -n 20 "${LOG}" >&2; cleanup
  fail "後端 20 秒內沒有回應 /api/health" "請查看 ${LOG}"
fi
ok "後端已啟動（PID ${SERVER_PID}，log：${LOG}）"

# 5. Warm up the model with one synthetic sentence.
echo "  預熱模型中（第一次載入可能需要 10–60 秒）…"
WARM="$(curl -s -m 180 -o /dev/stderr -w '%{http_code}' -X POST "${BASE}/api/warmup" 2>"${LOG_DIR}/warmup.json")"
if [ "${WARM}" != "200" ]; then
  echo "  回應：$(cat "${LOG_DIR}/warmup.json")" >&2
  cleanup
  fail "模型預熱失敗（HTTP ${WARM}）" \
       "請確認 ollama serve 正常、模型 ${MODEL} 能回應：ollama run ${MODEL} \"hello\""
fi
ok "模型有回應：$(cat "${LOG_DIR}/warmup.json")"

printf '\n==> Demo 已就緒：%s\n    （Ctrl-C 停止）\n\n' "${BASE}"
wait "${SERVER_PID}"
