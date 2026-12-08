"""One-shot model download for docker compose (live mode). Standard library only.

Skips everything if Ollama already has the model, or if the GGUF is already in
the shared volume. Otherwise downloads MODEL_GGUF_URL (https://, http:// or
file://) to /models, optionally checking MODEL_GGUF_SHA256.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

MODEL = os.environ.get("DEMO_MODEL", "fire-parser-v1")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://ollama:11434").rstrip("/")
TARGET = Path(os.environ.get("GGUF_PATH", "/models/Llama-3.2-3B-Instruct.Q4_K_M.gguf"))
CHUNK = 8 * 1024 * 1024


def model_exists() -> bool:
    with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as response:
        names = [m["name"] for m in json.load(response).get("models", [])]
    return MODEL in names or f"{MODEL}:latest" in names


def main() -> int:
    try:
        if model_exists():
            print(f"[model-download] {MODEL} already exists in Ollama; nothing to download.")
            return 0
    except OSError as error:
        print(f"[model-download] ERROR: cannot reach Ollama at {OLLAMA_URL}: {error}", file=sys.stderr)
        return 1
    if TARGET.exists() and TARGET.stat().st_size > 0:
        print(f"[model-download] {TARGET} already downloaded; skipping.")
        return 0

    url = os.environ.get("MODEL_GGUF_URL", "").strip()
    if not url or "<" in url:
        print(
            "[model-download] ERROR: MODEL_GGUF_URL is not set (or is still the .env.example placeholder).\n"
            "  Live mode needs the fine-tuned GGUF (Llama-3.2-3B-Instruct.Q4_K_M.gguf, ~2.0 GB).\n"
            "  Set it in .env (see .env.example), e.g. MODEL_GGUF_URL=https://huggingface.co/<user>/<repo>/resolve/main/Llama-3.2-3B-Instruct.Q4_K_M.gguf\n"
            "  Or run without a model: PARSER_MODE=precomputed docker compose up api",
            file=sys.stderr,
        )
        return 1

    partial = TARGET.with_suffix(".part")
    digest = hashlib.sha256()
    print(f"[model-download] downloading {url} -> {TARGET}")
    start, done, last = time.time(), 0, 0
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            while chunk := response.read(CHUNK):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if done - last >= 200 * 1024 * 1024:
                    last = done
                    pct = f" ({done / total:.0%})" if total else ""
                    print(f"[model-download] {done / 1e9:.2f} GB{pct}", flush=True)
    except OSError as error:
        partial.unlink(missing_ok=True)
        print(f"[model-download] ERROR: download failed: {error}", file=sys.stderr)
        return 1

    expected = os.environ.get("MODEL_GGUF_SHA256", "").strip().lower()
    if expected and digest.hexdigest() != expected:
        partial.unlink(missing_ok=True)
        print(f"[model-download] ERROR: sha256 mismatch: got {digest.hexdigest()}", file=sys.stderr)
        return 1
    partial.rename(TARGET)
    print(f"[model-download] done: {done / 1e9:.2f} GB in {time.time() - start:.0f} s, "
          f"sha256 {digest.hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
