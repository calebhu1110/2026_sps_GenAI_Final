import pytest

from eval.scoring import FAILURES, match_constraints, score_item, summarize, summary_table

TEXT = "Alex Kim is out 2027-01-08 to 2027-01-10; E03 at most 2 nights a week."
UNAVAILABLE = {
    "type": "employee_unavailable", "employee_ref": "Alex Kim",
    "start_date": "2027-01-08", "end_date": "2027-01-10", "shift_type": None,
}
MAX_NIGHTS = {"type": "max_night_shifts", "employee_ref": "E03", "max_per_week": 2}
PIN = {
    "type": "pin_assignment", "employee_ref": "Alex Kim", "date": "2027-01-08",
    "shift_type": "day", "unit_id": "A-ENGINE",
}


def parsed(*constraints):
    return {"status": "parsed", "reason_code": None, "constraints": list(constraints)}


def other(status, reason):
    return {"status": status, "reason_code": reason, "constraints": []}


GOLD = parsed(UNAVAILABLE, MAX_NIGHTS)


def test_exact_match_has_no_failures():
    score = score_item(TEXT, GOLD, parsed(MAX_NIGHTS, UNAVAILABLE))  # order does not matter
    assert score["correct"] and score["status_ok"] and score["types_ok"]
    assert score["fields"]["employee_ref"] == [2, 2]


def test_employee_ref_ignores_case_and_spacing():
    pred = parsed({**UNAVAILABLE, "employee_ref": "alex  KIM"}, MAX_NIGHTS)
    assert score_item(TEXT, GOLD, pred)["correct"]


@pytest.mark.parametrize(
    "pred,expected",
    [
        (other("backend_error", "rate_limited"), ["backend_error"]),
        (other("rejected", "invalid_model_output"), ["invalid_model_output"]),
        (parsed(UNAVAILABLE), ["missing_constraints"]),
        (parsed(UNAVAILABLE, MAX_NIGHTS, PIN), ["extra_constraints"]),
        (parsed(UNAVAILABLE, PIN), ["wrong_type"]),
        (parsed(UNAVAILABLE, {**MAX_NIGHTS, "max_per_week": 3}), ["wrong_field"]),
        (
            parsed({**UNAVAILABLE, "end_date": "2027-01-11"}, MAX_NIGHTS),
            ["wrong_field", "date_not_in_text"],
        ),
        (other("needs_clarification", "relative_date"), ["missing_constraints"]),
    ],
)
def test_failure_categories(pred, expected):
    assert score_item(TEXT, GOLD, pred)["failures"] == expected


def test_wrong_status_when_no_constraint_failure_explains_it():
    gold = other("needs_clarification", "relative_date")
    score = score_item("Alex is out next Friday", gold, other("rejected", "out_of_scope"))
    assert score["failures"] == ["wrong_status"]
    assert not score["status_ok"] and score["types_ok"]


def test_extra_constraints_when_gold_expects_none():
    gold = other("rejected", "rule_relaxation")
    pred = parsed(MAX_NIGHTS)
    assert score_item(TEXT, gold, pred)["failures"] == ["extra_constraints"]


def test_missing_constraints_count_as_wrong_fields():
    score = score_item(TEXT, GOLD, parsed(UNAVAILABLE))
    assert score["fields"]["max_per_week"] == [0, 1]
    assert score["fields"]["start_date"] == [1, 1]


def test_matching_picks_the_best_pairing_within_a_type():
    other_person = {**UNAVAILABLE, "employee_ref": "E03", "start_date": "2027-01-09"}
    pairs, ug, up = match_constraints(
        [UNAVAILABLE, other_person], [other_person, UNAVAILABLE]
    )
    assert not ug and not up
    assert all(g == p for g, p in pairs)


def _record(score, latency=1.0, tokens=100, category="multi", tone="formal"):
    return {"score": score, "latency_s": latency, "tokens": tokens,
            "category": category, "tone": tone}


def test_summary_rates():
    records = [
        _record(score_item(TEXT, GOLD, GOLD), latency=1.0, tokens=100),
        _record(score_item(TEXT, GOLD, parsed(UNAVAILABLE)), latency=2.0, tokens=None),
        _record(score_item(TEXT, GOLD, other("rejected", "invalid_model_output")), latency=3.0),
        _record(score_item(TEXT, GOLD, other("backend_error", "unavailable")), latency=4.0,
                tone="colloquial"),
    ]
    summary = summarize(records)
    assert summary["n"] == 4
    assert summary["status_accuracy"] == 0.5  # first two have status parsed
    assert summary["type_set_accuracy"] == 0.25
    assert summary["exact_accuracy"] == 0.25
    assert summary["schema_valid_rate"] == round(2 / 3, 4)  # backend error excluded
    assert summary["backend_errors"] == 1
    assert summary["failures"]["missing_constraints"] == 1
    assert set(summary["failures"]) == set(FAILURES)
    # 6 gold fields per item: item 1 gets 6, item 2 gets 4 (unavailable only)
    assert summary["field_accuracy"] == round(10 / 24, 4)
    assert summary["latency_s"]["mean"] == 2.5
    assert summary["tokens"] == {"known": 3, "total": 300, "mean": 100.0}
    assert summary["by_tone"]["colloquial"]["n"] == 1
    table = summary_table(summary, {"backend": "mock", "model": "m", "split": "dev",
                                    "fewshot": 0})
    assert "| Status accuracy | 50.0% |" in table
