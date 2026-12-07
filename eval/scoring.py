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

from core.rules import RULE_NAMES
from eval.dataset import date_in_text

FAILURES = (
    "backend_error",
    "invalid_model_output",
    "wrong_status",
    "wrong_type",
    "extra_constraints",
    "missing_constraints",
    "wrong_field",
    "range_expanded",
    "date_not_in_text",
)
DATE_FIELDS = ("start_date", "end_date", "date")
CONSTRAINT_TYPES = (
    "employee_unavailable", "shift_preference", "pin_assignment", "max_night_shifts"
)
RANGE_TYPES = ("employee_unavailable", "shift_preference")
NON_PARSED = ("rejected", "needs_clarification")
CONFUSION_ROWS = (*CONSTRAINT_TYPES, "none")
CONFUSION_COLS = (*CONSTRAINT_TYPES, "none", "invalid_model_output", "backend_error")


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
    fields. Returns (pairs, unmatched gold, unmatched predicted); the unmatched
    lists keep their original order."""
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
    gold_order = {id(c): i for i, c in enumerate(gold)}
    pred_order = {id(c): i for i, c in enumerate(pred)}
    unmatched_gold.sort(key=lambda c: gold_order[id(c)])
    unmatched_pred.sort(key=lambda c: pred_order[id(c)])
    return pairs, unmatched_gold, unmatched_pred


def expanded_ranges(
    unmatched_gold: list[dict[str, Any]], pred: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Predicted pin_assignments that spell out a gold date range day by day.

    A person's pins count when there are at least two, their dates are distinct
    and consecutive, and the gold has a range constraint (employee_unavailable
    or shift_preference) for the same person that no same-type prediction matched.
    """
    gold_refs = {
        _norm("employee_ref", c["employee_ref"])
        for c in unmatched_gold
        if c["type"] in RANGE_TYPES
    }
    pins: dict[str, list[dict]] = defaultdict(list)
    for c in pred:
        if c["type"] == "pin_assignment":
            pins[_norm("employee_ref", c["employee_ref"])].append(c)
    expanded: list[dict] = []
    for ref, group in pins.items():
        if ref not in gold_refs or len(group) < 2:
            continue
        dates = sorted(dt.date.fromisoformat(c["date"]) for c in group)
        if len(set(dates)) == len(dates) and all(
            (b - a).days == 1 for a, b in zip(dates, dates[1:])
        ):
            expanded.extend(group)
    return expanded


def _confusion_pairs(
    gold: list[dict], pairs: list[tuple[dict, dict]], ug: list[dict], up: list[dict]
) -> list[tuple[str, str]]:
    result = [(g["type"], p["type"]) for g, p in pairs]
    result += [(g["type"], p["type"]) for g, p in zip(ug, up)]
    result += [(g["type"], "none") for g in ug[len(up):]]
    result += [("none", p["type"]) for p in up[len(ug):]]
    return result


def score_item(text: str, gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    """Score one prediction.

    `gold` and `pred` both have status, reason_code and constraints (JSON form).
    Field counts come in two forms: `fields` counts every gold field (unmatched
    constraints count as wrong), `matched_fields` counts only fields inside
    same-type pairs.
    """
    fields: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    matched_fields: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for constraint in gold["constraints"]:
        for name in _fields(constraint):
            fields[name][1] += 1
    gold_non_parsed = gold["status"] in NON_PARSED

    def result(failures, status_only_ok, status_reason_ok, types_ok, confusion):
        return {
            "status_only_ok": status_only_ok,
            "status_reason_ok": status_reason_ok,
            "types_ok": types_ok,
            "fields": {k: list(v) for k, v in sorted(fields.items())},
            "matched_fields": {k: list(v) for k, v in sorted(matched_fields.items())},
            "leaked": (pred["status"] == "parsed") if gold_non_parsed else None,
            "confusion": [list(pair) for pair in confusion],
            "failures": failures,
            "correct": not failures,
        }

    for kind in ("backend_error", "invalid_model_output"):
        if kind in (pred["status"], pred["reason_code"]):
            confusion = [(c["type"], kind) for c in gold["constraints"]]
            return result([kind], False, False, False, confusion)

    status_only_ok = pred["status"] == gold["status"]
    status_reason_ok = status_only_ok and pred["reason_code"] == gold["reason_code"]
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
            matched_fields[name][1] += 1
            if _norm(name, g[name]) == _norm(name, p.get(name)):
                fields[name][0] += 1
                matched_fields[name][0] += 1
            else:
                field_wrong = True
    if field_wrong:
        failures.append("wrong_field")

    expanded = expanded_ranges(unmatched_gold, pred["constraints"])
    if expanded:
        failures.append("range_expanded")
    expanded_ids = {id(c) for c in expanded}
    for constraint in pred["constraints"]:
        if id(constraint) in expanded_ids:
            continue
        dates = [constraint[f] for f in DATE_FIELDS if constraint.get(f)]
        if any(not date_in_text(dt.date.fromisoformat(d), text) for d in dates):
            failures.append("date_not_in_text")
            break

    if not status_reason_ok and not failures:
        failures.append("wrong_status")
    confusion = _confusion_pairs(gold["constraints"], pairs, unmatched_gold, unmatched_pred)
    return result(failures, status_only_ok, status_reason_ok, types_ok, confusion)


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return round(ordered[index], 4)


def _field_totals(scores: list[dict], key: str) -> dict[str, list[int]]:
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for s in scores:
        for name, (correct, total) in s[key].items():
            totals[name][0] += correct
            totals[name][1] += total
    return totals


def _overall(totals: dict[str, list[int]]) -> float | None:
    return _rate(sum(c for c, _ in totals.values()), sum(t for _, t in totals.values()))


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate scored records. Each record has `score`, `latency_s`, `tokens`,
    `category` and `tone`."""
    n = len(records)
    scores = [r["score"] for r in records]
    answered = [s for s in scores if "backend_error" not in s["failures"]]
    overall = _field_totals(scores, "fields")
    matched = _field_totals(scores, "matched_fields")
    failure_counts = Counter(f for s in scores for f in s["failures"])
    latencies = [r["latency_s"] for r in records]
    tokens = [r["tokens"] for r in records if r["tokens"] is not None]

    leak_groups: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        if r["score"]["leaked"] is not None:
            leak_groups[r["category"]].append(r["score"]["leaked"])
    all_leaks = [x for group in leak_groups.values() for x in group]

    confusion = {row: {col: 0 for col in CONFUSION_COLS} for row in CONFUSION_ROWS}
    for s in scores:
        for gold_label, pred_label in s["confusion"]:
            confusion[gold_label][pred_label] += 1

    def grouped(key: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            groups[r[key]].append(r["score"])
        return {
            name: {
                "n": len(items),
                "status_only_accuracy": _rate(sum(s["status_only_ok"] for s in items), len(items)),
                "status_reason_accuracy": _rate(
                    sum(s["status_reason_ok"] for s in items), len(items)
                ),
                "exact_accuracy": _rate(sum(s["correct"] for s in items), len(items)),
            }
            for name, items in sorted(groups.items())
        }

    rule_counts = Counter(
        name for r in records for name in r.get("pred", {}).get("rules_applied", [])
    )

    return {
        "n": n,
        "rules_applied": {name: rule_counts.get(name, 0) for name in RULE_NAMES},
        "items_with_rules": sum(bool(r.get("pred", {}).get("rules_applied")) for r in records),
        "status_only_accuracy": _rate(sum(s["status_only_ok"] for s in scores), n),
        "status_reason_accuracy": _rate(sum(s["status_reason_ok"] for s in scores), n),
        "type_set_accuracy": _rate(sum(s["types_ok"] for s in scores), n),
        "exact_accuracy": _rate(sum(s["correct"] for s in scores), n),
        "field_accuracy_matched": _overall(matched),
        "field_accuracy_overall": _overall(overall),
        "field_accuracy_by_field": {
            name: {
                "matched": {"correct": matched[name][0], "total": matched[name][1],
                            "accuracy": _rate(*matched[name])},
                "overall": {"correct": overall[name][0], "total": overall[name][1],
                            "accuracy": _rate(*overall[name])},
            }
            for name in sorted(overall)
        },
        "schema_valid_rate": _rate(
            sum("invalid_model_output" not in s["failures"] for s in answered), len(answered)
        ),
        "backend_errors": failure_counts.get("backend_error", 0),
        "failures": {name: failure_counts.get(name, 0) for name in FAILURES},
        "leak_rate": {
            "leaked": sum(all_leaks),
            "n": len(all_leaks),
            "rate": _rate(sum(all_leaks), len(all_leaks)),
            "by_category": {
                category: {"leaked": sum(v), "n": len(v), "rate": _rate(sum(v), len(v))}
                for category, v in sorted(leak_groups.items())
            },
        },
        "type_confusion": {
            "rows_gold": list(CONFUSION_ROWS),
            "cols_pred": list(CONFUSION_COLS),
            "counts": confusion,
        },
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


_SHORT = {
    "employee_unavailable": "unavail",
    "shift_preference": "pref",
    "pin_assignment": "pin",
    "max_night_shifts": "max_nights",
    "none": "none",
    "invalid_model_output": "invalid",
    "backend_error": "backend_err",
}


def summary_table(summary: dict[str, Any], config: dict[str, Any]) -> str:
    """A short Markdown summary for humans."""

    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1%}"

    leak = summary["leak_rate"]
    counts = summary.get("rules_applied")  # absent in results made before core.rules
    rules_fired = "n/a" if counts is None else (
        ", ".join(f"{name}={count}" for name, count in counts.items())
        + f" (items: {summary['items_with_rules']})"
    )
    lines = [
        f"# Parser eval: {config['backend']} / {config['model']} / {config['split']}"
        f" / k={config['fewshot']} / rules={config.get('rules', 'n/a')}"
        f" / format={config.get('format_mode', 'n/a')}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Items | {summary['n']} |",
        f"| Status accuracy (status only) | {pct(summary['status_only_accuracy'])} |",
        f"| Status accuracy (status + reason_code) | {pct(summary['status_reason_accuracy'])} |",
        f"| Constraint type-set accuracy | {pct(summary['type_set_accuracy'])} |",
        f"| Field accuracy, matched types only | {pct(summary['field_accuracy_matched'])} |",
        f"| Field accuracy, overall | {pct(summary['field_accuracy_overall'])} |",
        f"| Exact (no failure) | {pct(summary['exact_accuracy'])} |",
        f"| Schema-valid rate | {pct(summary['schema_valid_rate'])} |",
        f"| Leak rate (constraints from reject/clarify) | {pct(leak['rate'])}"
        f" ({leak['leaked']}/{leak['n']}) |",
        f"| Backend errors | {summary['backend_errors']} |",
        f"| Rules fired (by rule) | {rules_fired} |",
        f"| Latency mean / p50 / p95 (s) | {summary['latency_s']['mean']} / "
        f"{summary['latency_s']['p50']} / {summary['latency_s']['p95']} |",
        f"| Tokens total / mean | {summary['tokens']['total'] or 'n/a'} / "
        f"{summary['tokens']['mean'] or 'n/a'} |",
        "",
        "| Field | Matched types only | Overall |",
        "|---|---|---|",
        *(
            f"| {name} | {pct(v['matched']['accuracy'])} ({v['matched']['correct']}/"
            f"{v['matched']['total']}) | {pct(v['overall']['accuracy'])} "
            f"({v['overall']['correct']}/{v['overall']['total']}) |"
            for name, v in summary["field_accuracy_by_field"].items()
        ),
        "",
        "| Failure | Count |",
        "|---|---|",
        *(f"| {name} | {count} |" for name, count in summary["failures"].items()),
        "",
        "| Leak by category | Leaked / n | Rate |",
        "|---|---|---|",
        *(
            f"| {name} | {v['leaked']}/{v['n']} | {pct(v['rate'])} |"
            for name, v in leak["by_category"].items()
        ),
    ]
    confusion = summary["type_confusion"]
    cols = confusion["cols_pred"]
    lines += [
        "",
        "Type confusion (rows: gold, columns: predicted; per constraint)",
        "",
        "| gold \\ pred | " + " | ".join(_SHORT[c] for c in cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    lines += [
        f"| {_SHORT[row]} | " + " | ".join(str(confusion["counts"][row][c]) for c in cols) + " |"
        for row in confusion["rows_gold"]
    ]
    for key, title in (("by_category", "Category"), ("by_tone", "Tone")):
        lines += [
            "",
            f"| {title} | n | Status only | Status + reason | Exact |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {name} | {v['n']} | {pct(v['status_only_accuracy'])} | "
            f"{pct(v['status_reason_accuracy'])} | {pct(v['exact_accuracy'])} |"
            for name, v in summary[key].items()
        ]
    return "\n".join(lines) + "\n"
