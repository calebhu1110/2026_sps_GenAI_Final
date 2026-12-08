"""Build app/precomputed_parses.json by running the real fire-parser-v1 once.

    .venv/bin/python scripts/build_precomputed.py            # needs local Ollama

Sentences: the demo presets and live-demo sentences (with backups), the example
links on the web page, the warm-up sentence, and every dev-split sentence. The
stored value is the exact ParseResult the live demo would return (json format
mode, rules on), so precomputed mode behaves like live mode on these sentences.
Synthetic data only. Reads eval/data/dev.jsonl; writes nothing else.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import PRECOMPUTED_PATH, WARMUP_SENTENCE, local_parser, model_name  # noqa: E402
from app.people import load_demo_scenario  # noqa: E402
from eval.dataset import load_split  # noqa: E402


def sentences() -> list[str]:
    demo = load_demo_scenario()
    page = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    found = [p["sentence"] for p in demo["presets"]]
    found += [s for item in demo["live"] for s in (item["sentence"], item["backup"])]
    found += [html.unescape(m) for m in re.findall(r'data-ex="([^"]+)"', page)]
    found.append(WARMUP_SENTENCE)
    found += [row["text"] for row in load_split("dev")]
    return list(dict.fromkeys(found))  # de-duplicate, keep order


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=PRECOMPUTED_PATH)
    args = parser.parse_args(argv)

    parse = local_parser()
    parses, failures = {}, []
    todo = sentences()
    for index, text in enumerate(todo, 1):
        result = parse(text)
        if result.status == "backend_error":
            print(f"error: model unavailable ({result.reason_code}); is Ollama running?", file=sys.stderr)
            return 2
        if result.reason_code == "invalid_model_output":
            failures.append(text)  # stored too: the API answers 502, as in live mode
        parses[text] = result.model_dump(mode="json", exclude={"requires_supervisor_confirmation"})
        print(f"[{index}/{len(todo)}] {result.status}/{result.reason_code}: {text[:70]}")

    payload = {
        "meta": {
            "model": model_name(),
            "format_mode": "json",
            "rules": "on",
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "note": "Real fire-parser-v1 output on synthetic sentences (demo presets, page "
                    "examples, warm-up, dev split). Invalid outputs are stored as "
                    "rejected/invalid_model_output, which the API turns into 502 as in live mode.",
            "invalid_model_output": failures,
        },
        "parses": parses,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(parses)} parses to {args.out} ({len(failures)} of them invalid_model_output)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
