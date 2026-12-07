"""Run the parser on a dataset split and score it.

    python -m eval.run_parser_eval --backend local --model gemma3:4b --split dev
    python -m eval.run_parser_eval ... --rules off    # model only, no core.rules
    python -m eval.run_parser_eval ... --format-mode json   # local: no schema grammar

Writes <out>.json (config, per-item records, summary) and <out>.md (summary
tables), and prints the table. Records hold only the validated ParseResult
fields; raw model output is never stored. Only dataset sentences are sent.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.llm import FORMAT_MODES, BackendConfigError, LLMBackend
from core.parser import parse_request
from eval.backends import (
    BACKENDS,
    DEFAULT_THIRD_PARTY_INTERVAL_S,
    THIRD_PARTY,
    DatasetNotSynthetic,
    FewShotBackend,
    RateLimitedBackend,
    ThirdPartyNotAllowed,
    build_backend,
    DEFAULT_FEWSHOT_K,
    select_fewshot,
)
from eval.dataset import DATA_DIR, load_manifest, load_split
from eval.scoring import score_item, summarize, summary_table

RESULTS_DIR = Path(__file__).parent / "results"
EVAL_SPLITS = ("dev", "test")


def select_items(items: list[dict], limit: int | None) -> list[dict]:
    """A fixed shuffle, so --limit samples across families instead of taking
    the first family only."""
    ordered = list(items)
    random.Random(0).shuffle(ordered)
    return ordered[:limit] if limit else ordered


def run_items(
    items: list[dict[str, Any]],
    backend: LLMBackend,
    clock: Callable[[], float] = time.perf_counter,
    rules: bool = True,
) -> list[dict[str, Any]]:
    records = []
    for item in items:
        if hasattr(backend, "last_total_tokens"):
            backend.last_total_tokens = None
        start = clock()
        result = parse_request(item["text"], backend, rules=rules)
        latency = clock() - start
        pred = result.model_dump(mode="json", exclude={"requires_supervisor_confirmation"})
        records.append({
            "id": item["id"],
            "template_family": item["template_family"],
            "category": item["category"],
            "tone": item["tone"],
            "gold": item["gold"],
            "pred": pred,
            "score": score_item(item["text"], item["gold"], pred),
            "latency_s": round(latency, 4),
            "tokens": getattr(backend, "last_total_tokens", None),
        })
    return records


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def safe_model_name(model: str) -> str:
    """Model names like llama3.2:3b contain '.' and ':', which break file names
    (a '.' looks like an extension). Keep letters, digits, '_' and '-' only."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", model).strip("-") or "model"


def _fmt_part(config: dict[str, Any]) -> str:
    """Only non-default format modes appear in the name, so schema runs keep
    the file names they always had."""
    mode = config.get("format_mode", "schema")
    return "" if mode == "schema" else f"-fmt{mode}"


def default_out(config: dict[str, Any], now: dt.datetime | None = None) -> Path:
    """<backend>-<model>-<split>-k<N>-rules<on|off>-<timestamp>, for every backend
    and model."""
    stamp = (now or dt.datetime.now()).strftime("%Y%m%d-%H%M%S")
    return RESULTS_DIR / (
        f"{config['backend']}-{safe_model_name(config['model'])}-{config['split']}"
        f"-k{config['fewshot']}-rules{config.get('rules', 'on')}{_fmt_part(config)}-{stamp}"
    )


def output_paths(out: Path) -> tuple[Path, Path]:
    """Append extensions instead of Path.with_suffix, which would cut a name
    such as 'run-llama3.2' at its last '.'."""
    return out.with_name(out.name + ".json"), out.with_name(out.name + ".md")


def evaluate(
    backend: LLMBackend,
    config: dict[str, Any],
    data_dir: Path = DATA_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    items = select_items(load_split(config["split"], data_dir), config["limit"])
    examples = select_fewshot(
        config["fewshot"], seed=config.get("fewshot_seed", 0), data_dir=data_dir
    )
    config["fewshot_ids"] = [e["id"] for e in examples]
    records = run_items(
        items, FewShotBackend(backend, examples), rules=config.get("rules", "on") == "on"
    )
    return records, summarize(records)


def write_outputs(out: Path, config: dict, records: list, summary: dict) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    table = summary_table(summary, config)
    payload = {"config": config, "summary": summary, "records": records}
    json_path, md_path = output_paths(out)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(table, encoding="utf-8")
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the parser on the synthetic dataset.")
    parser.add_argument("--backend", choices=BACKENDS, default="local")
    parser.add_argument("--model", help="model name (default: from .env)")
    parser.add_argument("--split", choices=EVAL_SPLITS, default="dev")
    parser.add_argument("--fewshot", type=int, default=DEFAULT_FEWSHOT_K, metavar="K",
                        help="stratified train examples to add to the prompt "
                             f"(default {DEFAULT_FEWSHOT_K}; 0 for zero-shot)")
    parser.add_argument("--fewshot-seed", type=int, default=0,
                        help="seed for picking and ordering few-shot examples")
    parser.add_argument("--limit", type=int, help="evaluate a fixed sample of N items")
    parser.add_argument("--format-mode", choices=FORMAT_MODES,
                        help="local backend only: schema (strict json_schema), json (format "
                             "json, no schema) or none (no constraint). Default: "
                             "LOCAL_FORMAT_MODE, else the model's default (json for "
                             "fire-parser-v1, schema otherwise)")
    parser.add_argument("--rules", choices=("on", "off"), default="on",
                        help="deterministic rules after the model (core.rules; default on)")
    parser.add_argument("--out", type=Path, help="output path without extension")
    parser.add_argument("--allow-third-party", action="store_true",
                        help="required for gemini and groq; sends synthetic data only")
    parser.add_argument("--min-interval", type=float,
                        help=f"seconds between calls (default {DEFAULT_THIRD_PARTY_INTERVAL_S}"
                             " for third-party backends, 0 for local)")
    args = parser.parse_args(argv)

    try:
        backend, model = build_backend(
            args.backend, args.model, allow_third_party=args.allow_third_party,
            format_mode=args.format_mode,
        )
    except (ThirdPartyNotAllowed, DatasetNotSynthetic, BackendConfigError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    interval = args.min_interval
    if interval is None:
        interval = DEFAULT_THIRD_PARTY_INTERVAL_S if args.backend in THIRD_PARTY else 0.0
    max_output_tokens = getattr(backend, "max_tokens", None)
    # The mode actually used (explicit, env or model default); third-party
    # backends always send the schema.
    format_mode = getattr(backend, "format_mode", "schema")
    if interval > 0:
        backend = RateLimitedBackend(backend, interval)

    config = {
        "backend": args.backend,
        "model": model,
        "split": args.split,
        "fewshot": args.fewshot,
        "fewshot_seed": args.fewshot_seed,
        "limit": args.limit,
        "rules": args.rules,
        "format_mode": format_mode,
        # Output token cap actually sent; None means the backend sets no cap.
        "max_output_tokens": max_output_tokens,
        "min_interval_s": interval,
        "git_commit": _git_commit(),
        "dataset_sha256": load_manifest()["files"][f"{args.split}.jsonl"]["sha256"],
        "started_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    records, summary = evaluate(backend, config)
    out = args.out or default_out(config)
    table = write_outputs(out, config, records, summary)
    print(table)
    json_path, md_path = output_paths(out)
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
