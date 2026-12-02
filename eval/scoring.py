"""Score parser results against gold answers. Pure functions, no I/O.

Only validated `ParseResult` fields are scored and stored; raw model output is
never seen here.
"""

from __future__ import annotations

import datetime as dt
import itertools
import statistics
from collections import Counter, defaultdict
from typing import Any

from eval.dataset import date_in_text

FAILURES = (
    "backend_error",
    "invalid_model_output",
    "wrong_status",
    "wrong_type",
    "extra_constraints",
    "missing_constraints",
    "wrong_field",
    "date_not_in_text",
)
DATE_FIELDS = ("start_date", "end_date", "date")


def _norm(field: str, value: Any) -> Any:
    if field == "employee_ref" and isinstance(value, str):
        return " ".join(value.split()).casefold()
    return value


def _fields(constraint: dict[str, Any]) -> list[str]:
    return [name for name in constraint if name != "type"]


def _agreement(gold: dict[str, Any], pred: dict[str, Any]) -> int:
    return sum(_norm(f, gold[f]) == _norm(f, pred.get(f)) for f in _fields(gold))


def match_constraints(
    gold: list[dict[str, Any]], pred: list[dict[str, Any]]
) -> tuple[list[tuple[dict, dict]], list[dict], list[dict]]:
    """Pair gold and predicted constraints of the same type, maximizing agreeing
    fields. Returns (pairs, unmatched gold, unmatched predicted)."""
    pairs: list[tuple[dict, dict]] = []
    unmatched_gold: list[dict] = []
    unmatched_pred: list[dict] = []
    for ctype in sorted({c["type"] for c in gold} | {c["type"] for c in pred}):
        g = [c for c in gold if c["type"] == ctype]
        p = [c for c in pred if c["type"] == ctype]
        small, large, gold_is_small = (g, p, True) if len(g) <= len(p) else (p, g, False)
        best: tuple[int, tuple[int, ...]] = (-1, ())
        for chosen in itertools.permutations(range(len(large)), len(small)):
            score = sum(
                _agreement(*((s, large[j]) if gold_is_small else (large[j], s)))
                for s, j in zip(small, chosen)
            )
            if score > best[0]:
                best = (score, chosen)
        chosen = best[1]
        for s, j in zip(small, chosen):
            pairs.append((s, large[j]) if gold_is_small else (large[j], s))
        leftovers = [c for j, c in enumerate(large) if j not in chosen]
        (unmatched_pred if gold_is_small else unmatched_gold).extend(leftovers)
    return pairs, unmatched_gold, unmatched_pred


def score_item(text: str, gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    """Score one prediction.

    `gold` and `pred` both have status, reason_code and constraints (JSON form).
    Returns status_ok, types_ok, per-field [correct, total] and failure labels.
    Field totals always count every gold field, so missing constraints count as
    wrong fields too.
    """
    field_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for constraint in gold["constraints"]:
        for name in _fields(constraint):
            field_counts[name][1] += 1

    def result(failures: list[str], status_ok: bool, types_ok: bool) -> dict[str, Any]:
        return {
            "status_ok": status_ok,
            "types_ok": types_ok,
            "fields": {k: list(v) for k, v in sorted(field_counts.items())},
            "failures": failures,
            "correct": not failures,
        }

    if pred["status"] == "backend_error":
        return result(["backend_error"], False, False)
    if pred["reason_code"] == "invalid_model_output":
        return result(["invalid_model_output"], False, False)

    status_ok = (pred["status"], pred["reason_code"]) == (gold["status"], gold["reason_code"])
    types_ok = Counter(c["type"] for c in gold["constraints"]) == Counter(
        c["type"] for c in pred["constraints"]
    )
    pairs, unmatched_gold, unmatched_pred = match_constraints(
        gold["constraints"], pred["constraints"]
    )
    failures: list[str] = []
    if unmatched_gold and unmatched_pred:
        failures.append("wrong_type")
    elif unmatched_pred:
        failures.append("extra_constraints")
    elif unmatched_gold:
        failures.append("missing_constraints")

    field_wrong = False
    for g, p in pairs:
        for name in _fields(g):
            if _norm(name, g[name]) == _norm(name, p.get(name)):
                field_counts[name][0] += 1
            else:
                field_wrong = True
    if field_wrong:
        failures.append("wrong_field")

    for constraint in pred["constraints"]:
        dates = [constraint[f] for f in DATE_FIELDS if constraint.get(f)]
        if any(not date_in_text(dt.date.fromisoformat(d), text) for d in dates):
            failures.append("date_not_in_text")
            break

    if not status_ok and not failures:
        failures.append("wrong_status")
    return result(failures, status_ok, types_ok)


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return round(ordered[index], 4)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate scored records. Each record has `score`, `latency_s`, `tokens`,
    `category` and `tone`."""
    n = len(records)
    scores = [r["score"] for r in records]
    answered = [s for s in scores if "backend_error" not in s["failures"]]
    fields: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for s in scores:
        for name, (correct, total) in s["fields"].items():
            fields[name][0] += correct
            fields[name][1] += total
    all_correct = sum(c for c, _ in fields.values())
    all_total = sum(t for _, t in fields.values())
    failure_counts = Counter(f for s in scores for f in s["failures"])
    latencies = [r["latency_s"] for r in records]
    tokens = [r["tokens"] for r in records if r["tokens"] is not None]

    def grouped(key: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            groups[r[key]].append(r["score"])
        return {
            name: {
                "n": len(items),
                "status_accuracy": _rate(sum(s["status_ok"] for s in items), len(items)),
                "exact_accuracy": _rate(sum(s["correct"] for s in items), len(items)),
            }
            for name, items in sorted(groups.items())
        }

    return {
        "n": n,
        "status_accuracy": _rate(sum(s["status_ok"] for s in scores), n),
        "type_set_accuracy": _rate(sum(s["types_ok"] for s in scores), n),
        "exact_accuracy": _rate(sum(s["correct"] for s in scores), n),
        "field_accuracy": _rate(all_correct, all_total),
        "field_accuracy_by_field": {
            name: {"correct": c, "total": t, "accuracy": _rate(c, t)}
            for name, (c, t) in sorted(fields.items())
        },
        "schema_valid_rate": _rate(
            sum("invalid_model_output" not in s["failures"] for s in answered), len(answered)
        ),
        "backend_errors": failure_counts.get("backend_error", 0),
        "failures": {name: failure_counts.get(name, 0) for name in FAILURES},
        "latency_s": {
            "mean": round(statistics.fmean(latencies), 4) if latencies else None,
            "p50": _percentile(latencies, 0.5),
            "p95": _percentile(latencies, 0.95),
        },
        "tokens": {
            "known": len(tokens),
            "total": sum(tokens) if tokens else None,
            "mean": round(statistics.fmean(tokens), 1) if tokens else None,
        },
        "by_category": grouped("category"),
        "by_tone": grouped("tone"),
    }


def summary_table(summary: dict[str, Any], config: dict[str, Any]) -> str:
    """A short Markdown summary for humans."""

    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1%}"

    lines = [
        f"# Parser eval: {config['backend']} / {config['model']} / {config['split']}"
        f" / k={config['fewshot']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Items | {summary['n']} |",
        f"| Status accuracy | {pct(summary['status_accuracy'])} |",
        f"| Constraint type-set accuracy | {pct(summary['type_set_accuracy'])} |",
        f"| Field accuracy | {pct(summary['field_accuracy'])} |",
        f"| Exact (no failure) | {pct(summary['exact_accuracy'])} |",
        f"| Schema-valid rate | {pct(summary['schema_valid_rate'])} |",
        f"| Backend errors | {summary['backend_errors']} |",
        f"| Latency mean / p50 / p95 (s) | {summary['latency_s']['mean']} / "
        f"{summary['latency_s']['p50']} / {summary['latency_s']['p95']} |",
        f"| Tokens total / mean | {summary['tokens']['total'] or 'n/a'} / "
        f"{summary['tokens']['mean'] or 'n/a'} |",
        "",
        "| Field | Accuracy |",
        "|---|---|",
        *(f"| {name} | {pct(v['accuracy'])} ({v['correct']}/{v['total']}) |"
          for name, v in summary["field_accuracy_by_field"].items()),
        "",
        "| Failure | Count |",
        "|---|---|",
        *(f"| {name} | {count} |" for name, count in summary["failures"].items()),
    ]
    for key, title in (("by_category", "Category"), ("by_tone", "Tone")):
        lines += ["", f"| {title} | n | Status acc. | Exact acc. |", "|---|---|---|---|"]
        lines += [
            f"| {name} | {v['n']} | {pct(v['status_accuracy'])} | {pct(v['exact_accuracy'])} |"
            for name, v in summary[key].items()
        ]
    return "\n".join(lines) + "\n"
