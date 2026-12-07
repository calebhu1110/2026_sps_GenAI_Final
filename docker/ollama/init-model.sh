#!/bin/sh
# One-shot: create fire-parser-v1 in the Ollama service from the downloaded GGUF.
# Runs in the ollama/ollama image as a client of the ollama service (OLLAMA_HOST).
# Skips everything when the model already exists in the models volume.
set -eu

MODEL="${DEMO_MODEL:-fire-parser-v1}"
GGUF="/models/Llama-3.2-3B-Instruct.Q4_K_M.gguf"

if ollama list | awk 'NR>1 {print $1}' | grep -Eq "^${MODEL}(:latest)?$"; then
  echo "[ollama-init] ${MODEL} already exists; skipping."
  exit 0
fi
if [ ! -f "${GGUF}" ]; then
  echo "[ollama-init] ERROR: ${GGUF} not found. Did model-download fail? Check MODEL_GGUF_URL." >&2
  exit 1
fi

# The Modelfile is copied unchanged (TEMPLATE, stop tokens, temperature 0); its
# FROM line points at ./Llama-3.2-3B-Instruct.Q4_K_M.gguf, so run from /models.
cp /docker/ollama/Modelfile.v1 /models/Modelfile.v1
cd /models
echo "[ollama-init] creating ${MODEL} (copies ~1.9 GB into the Ollama volume)..."
ollama create "${MODEL}" -f Modelfile.v1
# Ollama now keeps its own copy; free the downloaded file.
rm -f "${GGUF}"
echo "[ollama-init] ${MODEL} is ready."
