import pytest

from eval.scoring import (
    FAILURES,
    expanded_ranges,
    match_constraints,
    score_item,
    summarize,
    summary_table,
)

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


def pin(ref, date, shift="night", unit="A-ENGINE"):
    return {"type": "pin_assignment", "employee_ref": ref, "date": date,
            "shift_type": shift, "unit_id": unit}


GOLD = parsed(UNAVAILABLE, MAX_NIGHTS)
RANGE_GOLD = parsed(UNAVAILABLE)
RANGE_TEXT = "Alex Kim is out 2027-01-08 to 2027-01-10"
EXPANDED = parsed(*(pin("Alex Kim", f"2027-01-{d:02d}") for d in (8, 9, 10)))


def test_exact_match_has_no_failures():
    score = score_item(TEXT, GOLD, parsed(MAX_NIGHTS, UNAVAILABLE))  # order does not matter
    assert score["correct"] and score["status_only_ok"] and score["status_reason_ok"]
    assert score["types_ok"]
    assert score["fields"]["employee_ref"] == [2, 2]
    assert score["matched_fields"]["employee_ref"] == [2, 2]
    assert score["leaked"] is None  # gold is parsed, so leak does not apply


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


def test_status_only_and_status_reason_are_separate():
    gold = other("rejected", "rule_relaxation")
    score = score_item("x", gold, other("rejected", "out_of_scope"))
    assert score["status_only_ok"] is True
    assert score["status_reason_ok"] is False
    assert score["failures"] == ["wrong_status"]


def test_wrong_status_when_no_constraint_failure_explains_it():
    gold = other("needs_clarification", "relative_date")
    score = score_item("Alex is out next Friday", gold, other("rejected", "out_of_scope"))
    assert score["failures"] == ["wrong_status"]
    assert not score["status_only_ok"] and score["types_ok"]


def test_extra_constraints_when_gold_expects_none():
    gold = other("rejected", "rule_relaxation")
    pred = parsed(MAX_NIGHTS)
    assert score_item(TEXT, gold, pred)["failures"] == ["extra_constraints"]


def test_matched_and_overall_field_counts_differ_on_type_errors():
    score = score_item(TEXT, GOLD, parsed(UNAVAILABLE, PIN))
    # overall: max_nights's gold fields are counted and wrong
    assert score["fields"]["max_per_week"] == [0, 1]
    assert score["fields"]["employee_ref"] == [1, 2]
    # matched: only the unavailable pair is counted
    assert "max_per_week" not in score["matched_fields"]
    assert score["matched_fields"]["employee_ref"] == [1, 1]


def test_matching_picks_the_best_pairing_within_a_type():
    other_person = {**UNAVAILABLE, "employee_ref": "E03", "start_date": "2027-01-09"}
    pairs, ug, up = match_constraints(
        [UNAVAILABLE, other_person], [other_person, UNAVAILABLE]
    )
    assert not ug and not up
    assert all(g == p for g, p in pairs)


# --- leak -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "pred,leaked",
    [
        (parsed(MAX_NIGHTS), True),
        (other("rejected", "out_of_scope"), False),
        (other("needs_clarification", "missing_field"), False),
        (other("rejected", "invalid_model_output"), False),
        (other("backend_error", "unavailable"), False),
    ],
)
def test_leak_is_parsed_output_for_reject_or_clarify_gold(pred, leaked):
    gold = other("rejected", "rule_relaxation")
    assert score_item(TEXT, gold, pred)["leaked"] is leaked


# --- range_expanded and date_not_in_text ------------------------------------


def test_range_expanded_flags_consecutive_pins_for_the_range_person():
    score = score_item(RANGE_TEXT, RANGE_GOLD, EXPANDED)
    assert "range_expanded" in score["failures"]
    assert "wrong_type" in score["failures"]  # still a type error too
    assert "date_not_in_text" not in score["failures"]  # 2027-01-09 is not written


@pytest.mark.parametrize(
    "pred",
    [
        parsed(pin("Alex Kim", "2027-01-08"), pin("Alex Kim", "2027-01-10")),  # gap
        parsed(pin("Alex Kim", "2027-01-08"), pin("E03", "2027-01-09")),  # two people
        parsed(pin("Alex Kim", "2027-01-08")),  # single pin
        parsed(pin("Alex Kim", "2027-01-08"), pin("Alex Kim", "2027-01-08")),  # repeated day
    ],
)
def test_range_expanded_needs_two_consecutive_days_for_one_person(pred):
    assert "range_expanded" not in score_item(RANGE_TEXT, RANGE_GOLD, pred)["failures"]


def test_range_expanded_needs_an_unmatched_gold_range():
    gold = parsed(PIN)  # gold has no range constraint
    pred = parsed(pin("Alex Kim", "2027-01-08"), pin("Alex Kim", "2027-01-09"))
    assert "range_expanded" not in score_item(RANGE_TEXT, gold, pred)["failures"]
    # gold range already matched by the same type: not an expansion either
    both = parsed(UNAVAILABLE, *EXPANDED["constraints"])
    assert expanded_ranges([], both["constraints"]) == []


def test_other_wrong_dates_are_still_flagged_alongside_range_expanded():
    gold = parsed(UNAVAILABLE, MAX_NIGHTS)
    wrong_date = {**PIN, "employee_ref": "E03", "date": "2027-02-01"}
    pred = parsed(*EXPANDED["constraints"], wrong_date)
    failures = score_item(TEXT, gold, pred)["failures"]
    assert "range_expanded" in failures
    assert "date_not_in_text" in failures


# --- confusion matrix -------------------------------------------------------------


def test_confusion_for_expanded_range():
    score = score_item(RANGE_TEXT, RANGE_GOLD, EXPANDED)
    assert sorted(map(tuple, score["confusion"])) == [
        ("employee_unavailable", "pin_assignment"),
        ("none", "pin_assignment"),
        ("none", "pin_assignment"),
    ]


def test_confusion_for_matches_missing_and_failures():
    assert sorted(map(tuple, score_item(TEXT, GOLD, parsed(UNAVAILABLE))["confusion"])) == [
        ("employee_unavailable", "employee_unavailable"),
        ("max_night_shifts", "none"),
    ]
    invalid = score_item(TEXT, GOLD, other("rejected", "invalid_model_output"))
    assert {tuple(p) for p in invalid["confusion"]} == {
        ("employee_unavailable", "invalid_model_output"),
        ("max_night_shifts", "invalid_model_output"),
    }
    leak = score_item(TEXT, other("rejected", "out_of_scope"), parsed(MAX_NIGHTS))
    assert leak["confusion"] == [["none", "max_night_shifts"]]


# --- summary ----------------------------------------------------------------------


def _record(score, latency=1.0, tokens=100, category="multi", tone="formal"):
    return {"score": score, "latency_s": latency, "tokens": tokens,
            "category": category, "tone": tone}


def test_summary_rates():
    reject = other("rejected", "rule_relaxation")
    records = [
        _record(score_item(TEXT, GOLD, GOLD), latency=1.0, tokens=100),
        _record(score_item(TEXT, GOLD, parsed(UNAVAILABLE, PIN)), latency=2.0, tokens=None),
        _record(score_item(TEXT, GOLD, other("rejected", "invalid_model_output")), latency=3.0),
        _record(score_item(TEXT, GOLD, other("backend_error", "unavailable")), latency=4.0,
                tone="colloquial"),
        _record(score_item("x", reject, parsed(MAX_NIGHTS)), category="reject_rule_relaxation"),
        _record(score_item("x", reject, other("rejected", "out_of_scope")),
                category="reject_rule_relaxation"),
    ]
    summary = summarize(records)
    assert summary["n"] == 6
    assert summary["status_only_accuracy"] == 0.5  # items 1, 2 and 6
    assert summary["status_reason_accuracy"] == round(2 / 6, 4)  # item 6 has the wrong reason
    assert summary["exact_accuracy"] == round(1 / 6, 4)
    assert summary["schema_valid_rate"] == 0.8  # backend error excluded, 4 of 5
    assert summary["backend_errors"] == 1
    assert set(summary["failures"]) == set(FAILURES)
    # matched: item 1 has 6/6, item 2 has 4/4 for the unavailable pair
    assert summary["field_accuracy_matched"] == 1.0
    # overall: 6 gold fields in each of items 1-4, so 10 of 24 correct
    assert summary["field_accuracy_overall"] == round(10 / 24, 4)
    by_field = summary["field_accuracy_by_field"]["max_per_week"]
    assert by_field["matched"]["total"] == 1 and by_field["overall"]["total"] == 4
    assert summary["leak_rate"]["leaked"] == 1 and summary["leak_rate"]["n"] == 2
    assert summary["leak_rate"]["by_category"]["reject_rule_relaxation"]["rate"] == 0.5
    counts = summary["type_confusion"]["counts"]
    assert counts["max_night_shifts"]["pin_assignment"] == 1
    assert counts["max_night_shifts"]["backend_error"] == 1
    assert counts["none"]["max_night_shifts"] == 1
    assert summary["latency_s"]["mean"] == 2.0
    assert summary["tokens"] == {"known": 5, "total": 500, "mean": 100.0}
    table = summary_table(summary, {"backend": "mock", "model": "m", "split": "dev",
                                    "fewshot": 0})
    assert "| Status accuracy (status only) | 50.0% |" in table
    assert "| Leak rate (constraints from reject/clarify) | 50.0% (1/2) |" in table
    assert "| max_nights | 0 | 0 | 1 | 1 | 0 | 1 | 1 |" in table
