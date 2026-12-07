"""Print a model's raw reply for eval dataset sentences. DEVELOPMENT ONLY.

SYNTHETIC DATA ONLY. Sentences can only be picked by id from the generated eval
dataset; there is no way to pass free text. This script is not part of any
production path and must never be pointed at real employee data. It exists to
see why a model's replies fail validation (for example gemma3:4b returning
invalid_model_output), which the parser deliberately never logs.

It sends exactly what the parser sends (same system prompt and schema), prints
the raw reply, whether it is JSON, and the validation errors, and writes nothing.

    python -m eval.diagnose_raw --backend local --model gemma3:4b --limit 3
    python -m eval.diagnose_raw --backend local --ids "pin_assignment.formal.2#00"
    python -m eval.diagnose_raw --backend local --format-mode json --limit 3
"""

from __future__ import annotations

import argparse
import json
import sys

from pydantic import ValidationError

from core.llm import FORMAT_MODES, BackendConfigError, BackendError
from core.parser import SYSTEM_PROMPT, _ModelOutput, provider_schema
from eval.backends import (
    BACKENDS,
    DatasetNotSynthetic,
    FewShotBackend,
    ThirdPartyNotAllowed,
    build_backend,
    DEFAULT_FEWSHOT_K,
    select_fewshot,
)
from eval.dataset import SPLITS, load_split
from eval.run_parser_eval import select_items


def diagnose(backend, items: list[dict], out=sys.stdout) -> None:
    schema = provider_schema()
    for item in items:
        print(f"=== {item['id']}", file=out)
        print(f"text: {item['text']}", file=out)
        print(f"gold: {json.dumps(item['gold'])}", file=out)
        try:
            raw = backend.complete_json(SYSTEM_PROMPT, item["text"], schema)
        except BackendError as error:
            print(f"backend_error: {error.kind}\n", file=out)
            continue
        print(f"raw ({len(raw)} chars):\n{raw}", file=out)
        try:
            json.loads(raw)
            print("json: ok", file=out)
        except json.JSONDecodeError as error:
            print(f"json: INVALID ({error.msg} at char {error.pos})", file=out)
        try:
            _ModelOutput.model_validate_json(raw, strict=True)
            print("validation: ok\n", file=out)
        except ValidationError as error:
            print(f"validation: {error.error_count()} error(s)", file=out)
            for detail in error.errors(include_url=False, include_input=False):
                loc = ".".join(str(part) for part in detail["loc"]) or "<root>"
                print(f"  - {loc}: {detail['type']}: {detail['msg']}", file=out)
            print(file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DEVELOPMENT ONLY, SYNTHETIC DATA ONLY: print raw model replies for "
                    "eval dataset sentences and why they fail validation."
    )
    parser.add_argument("--backend", choices=BACKENDS, default="local")
    parser.add_argument("--model")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--ids", nargs="+", help="dataset item ids from the chosen split")
    pick.add_argument("--limit", type=int, default=3)
    parser.add_argument("--fewshot", type=int, default=DEFAULT_FEWSHOT_K, metavar="K")
    parser.add_argument("--fewshot-seed", type=int, default=0)
    parser.add_argument("--allow-third-party", action="store_true")
    parser.add_argument("--format-mode", choices=FORMAT_MODES,
                        help="local backend only: schema, json or none (default: the "
                             "model's default, json for fire-parser-v1)")
    args = parser.parse_args(argv)

    items = load_split(args.split)
    if args.ids:
        by_id = {item["id"]: item for item in items}
        unknown = [i for i in args.ids if i not in by_id]
        if unknown:
            print(f"error: not in the {args.split} split: {', '.join(unknown)}", file=sys.stderr)
            return 2
        items = [by_id[i] for i in args.ids]
    else:
        items = select_items(items, args.limit)

    try:
        backend, model = build_backend(
            args.backend, args.model, allow_third_party=args.allow_third_party,
            format_mode=args.format_mode,
        )
    except (ThirdPartyNotAllowed, DatasetNotSynthetic, BackendConfigError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"# backend={args.backend} model={model} fewshot={args.fewshot} "
          f"format_mode={getattr(backend, 'format_mode', 'schema')} (synthetic data only)\n")
    examples = select_fewshot(args.fewshot, seed=args.fewshot_seed)
    print(f"# fewshot_seed={args.fewshot_seed} max_output_tokens="
          f"{getattr(backend, 'max_tokens', None)} examples={[e['id'] for e in examples]}\n")
    diagnose(FewShotBackend(backend, examples), items)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
