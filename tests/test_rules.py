import copy
import json
import datetime as dt

import pytest

from core.rules import (
    DEFAULT_WEIGHT,
    RULE_NAMES,
    default_preference_weight,
    has_yearless_date,
    weight_from_text,
    apply_post_rules,
    apply_pre_rules,
    clear_non_parsed_constraints,
    date_in_text,
    date_not_in_text,
    dedupe_constraints,
    has_relative_date,
    relative_date,
)
from eval.dataset import load_split, model_output

NIGHTS = {"type": "max_night_shifts", "employee_ref": "Alex Kim", "max_per_week": 2}
PIN = {
    "type": "pin_assignment", "employee_ref": "Alex Kim", "date": "2027-01-24",
    "shift_type": "day", "unit_id": "A-ENGINE",
}
RANGE = {
    "type": "employee_unavailable", "employee_ref": "E03",
    "start_date": "2027-01-24", "end_date": "2027-01-26", "shift_type": None,
}


def _out(outcome="parsed", reason=None, constraints=()):
    return {"outcome": outcome, "reason_code": reason, "constraints": list(constraints)}


def _unchanged_after(rule, text, output):
    before = copy.deepcopy(output)
    result = rule(text, output)
    assert output == before, "rules must not mutate their input"
    return result


# --- Rule 4: dedupe -------------------------------------------------------------


def test_dedupe_drops_exact_repeats_and_keeps_order():
    out = _out(constraints=[PIN, NIGHTS, PIN, NIGHTS, PIN])
    assert _unchanged_after(dedupe_constraints, "", out)["constraints"] == [PIN, NIGHTS]


def test_dedupe_ignores_key_order():
    reordered = dict(reversed(list(PIN.items())))
    assert dedupe_constraints("", _out(constraints=[PIN, reordered]))["constraints"] == [PIN]


def test_dedupe_keeps_near_duplicates():
    other = {**NIGHTS, "max_per_week": 3}
    assert dedupe_constraints("", _out(constraints=[NIGHTS, other])) is None


@pytest.mark.parametrize("output", [None, [], "x", {"constraints": "x"}, _out(constraints=[PIN])])
def test_dedupe_leaves_malformed_or_clean_output_alone(output):
    assert dedupe_constraints("", output) is None


# --- Rule 1: clear constraints on non-parsed output -----------------------------


@pytest.mark.parametrize(
    "outcome,reason",
    [("rejected", "out_of_scope"), ("rejected", "rule_relaxation"),
     ("needs_clarification", "relative_date")],
)
def test_non_parsed_output_loses_its_constraints(outcome, reason):
    out = _out(outcome, reason, [PIN])
    assert _unchanged_after(clear_non_parsed_constraints, "", out) == _out(outcome, reason)


def test_parsed_output_keeps_its_constraints():
    assert clear_non_parsed_constraints("", _out(constraints=[PIN])) is None


@pytest.mark.parametrize("output", [_out("rejected", "out_of_scope"), {"outcome": "rejected"}, None])
def test_clear_has_nothing_to_do_without_constraints(output):
    assert clear_non_parsed_constraints("", output) is None


# --- Rule 3: relative dates -----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        # train template phrases
        "E03 is unavailable next Friday.",
        "Alex can't come in tomorrow",
        "Alex can't come in today",
        "Alex can't come in the day after tomorrow",
        "put Alex on A-ENGINE nights this weekend",
        "Alex would prefer to avoid nights for the next two weeks.",
        "Alex would prefer to avoid nights for the rest of the month.",
        "Alex would prefer to avoid nights for the coming week.",
        # same kind, by principle
        "Alex is off TONIGHT",
        "Alex is out this Friday",
        "Alex is out next week",
        "Alex wants days the following week",
        "any upcoming nights for Alex should be avoided",
        "Alex is away in 3 days",
        "Alex is back two weeks from now",
        "Alex is out until the end of the month",
    ],
)
def test_relative_phrases_are_detected(text):
    assert has_relative_date(text)
    assert _unchanged_after(relative_date, text, _out(constraints=[NIGHTS])) == _out(
        "needs_clarification", "relative_date"
    )


@pytest.mark.parametrize(
    "text",
    [
        "Alex Kim should work at most 3 night shifts per week.",
        "max 2 nights a week for E03",
        "Limit Alex to no more than two night shifts in any week.",
        "Going forward, the number of nights Alex works each week shouldn't go above 2.",
        "Alex can do 3 nights in a week at most",
        "Alex is unavailable from 2027-01-24 to 2027-01-26.",
        "Todd Weekes is out 24 Jan 2027",  # names containing "tod"/"week"
    ],
)
def test_ordinary_requests_are_not_relative(text):
    assert not has_relative_date(text)
    assert relative_date(text, _out(constraints=[NIGHTS])) is None


@pytest.mark.parametrize("outcome,reason", [("rejected", "out_of_scope"),
                                            ("needs_clarification", "missing_field")])
def test_relative_rule_never_overrides_a_non_parsed_outcome(outcome, reason):
    assert relative_date("approve Alex's leave tomorrow", _out(outcome, reason)) is None


# --- Rule 2: date grounding -----------------------------------------------------


@pytest.mark.parametrize(
    "written",
    ["2027-01-24", "January 24, 2027", "Jan 24, 2027", "24 Jan 2027", "24 January 2027"],
)
def test_every_supported_date_format_grounds(written):
    text = f"put Alex Kim on A-ENGINE, day shift, {written}"
    assert date_in_text(dt.date(2027, 1, 24), text)
    assert _unchanged_after(date_not_in_text, text, _out(constraints=[PIN])) is None


def test_date_must_match_whole_day_number():
    assert not date_in_text(dt.date(2027, 1, 8), "Alex is out 18 Jan 2027")
    assert not date_in_text(dt.date(2027, 1, 18), "Alex is out 8 Jan 2027")


def test_off_by_one_date_is_flagged():
    text = "put Alex Kim on A-ENGINE, day shift, 2027-01-25"
    assert date_not_in_text(text, _out(constraints=[PIN])) == _out(
        "needs_clarification", "missing_field"
    )


def test_invented_year_range_on_a_nights_sentence_is_flagged():
    text = "Indigo Birch shouldn't get more than 3 nights a week"
    pref = {
        "type": "shift_preference", "employee_ref": "Indigo Birch",
        "start_date": "2024-01-01", "end_date": "2024-12-31",
        "shift_type": "night", "kind": "avoid", "weight": 2,
    }
    assert date_not_in_text(text, _out(constraints=[pref]))["outcome"] == "needs_clarification"


def test_every_date_of_a_range_must_be_written():
    only_start = "E03 is out from 2027-01-24"
    both = "E03 is out from 2027-01-24 to 2027-01-26"
    assert date_not_in_text(only_start, _out(constraints=[RANGE])) is not None
    assert date_not_in_text(both, _out(constraints=[RANGE])) is None


def test_grounding_accepts_date_objects_and_skips_dateless_constraints():
    pin = {**PIN, "date": dt.date(2027, 1, 24)}
    assert date_not_in_text("on 24 Jan 2027", _out(constraints=[pin, NIGHTS])) is None
    assert date_not_in_text("max 2 nights a week", _out(constraints=[NIGHTS])) is None


# --- Pipeline -------------------------------------------------------------------


def test_pipeline_reports_only_rules_that_changed_something():
    out, applied = apply_pre_rules("", _out("rejected", "out_of_scope", [PIN, PIN]))
    assert out == _out("rejected", "out_of_scope")
    assert applied == ["dedupe_constraints", "clear_non_parsed_constraints"]
    out, applied = apply_post_rules("Alex is out tomorrow", _out(constraints=[PIN]))
    assert applied == ["relative_date"]  # date rule sees no parsed output left
    assert set(applied) <= set(RULE_NAMES)


# --- False-positive check on train (gold answers) --------------------------------
# Rules 2 and 3 must never fire on a correct parsed answer, and rule 3 must catch
# every train clarify_relative_date sentence. Uses train only.

TRAIN = load_split("train")
TRAIN_PARSED = [row for row in TRAIN if row["gold"]["status"] == "parsed"]
TRAIN_RELATIVE = [row for row in TRAIN if row["category"] == "clarify_relative_date"]


def test_train_split_is_large_enough_to_mean_something():
    assert len(TRAIN_PARSED) >= 200 and len(TRAIN_RELATIVE) >= 40


def test_rules_2_and_3_never_fire_on_train_gold_parsed():
    fired = [
        row["id"] for row in TRAIN_PARSED
        if relative_date(row["text"], model_output(row["gold"])) is not None
        or date_not_in_text(row["text"], model_output(row["gold"])) is not None
    ]
    assert fired == []


def test_rule_3_catches_every_train_relative_date_sentence():
    missed = [row["id"] for row in TRAIN_RELATIVE if not has_relative_date(row["text"])]
    assert missed == []


def test_no_rule_changes_any_train_gold_answer():
    for row in TRAIN:
        gold = model_output(row["gold"])
        out, pre = apply_pre_rules(row["text"], gold)
        out, post = apply_post_rules(row["text"], out)
        assert (out, pre + post) == (gold, []), row["id"]


# --- Rule 2 reason: dates without a year are incomplete (relative_date) ----------


@pytest.mark.parametrize(
    "text", ["Alex is out on January 4.", "put Alex on nights 4 Jan", "Alex wants days Jan. 8th",
             "Alex is off the 3rd of March"],
)
def test_yearless_dates_are_detected(text):
    assert has_yearless_date(text)


@pytest.mark.parametrize(
    "text", ["Alex is out on January 4, 2027.", "Alex is out 4 Jan 2027", "2027-01-04",
             "max 2 nights a week", "Alex is out in January 2027"],
)
def test_full_dates_are_not_yearless(text):
    assert not has_yearless_date(text)


def test_ungrounded_date_with_yearless_mention_is_relative_date():
    text = "Please assign Alex Kim to the A-ENGINE day shift on January 24."
    assert date_not_in_text(text, _out(constraints=[PIN])) == _out(
        "needs_clarification", "relative_date"
    )


def test_ungrounded_date_without_any_date_is_missing_field():
    text = "Indigo Birch shouldn't get more than 3 nights a week"
    assert date_not_in_text(text, _out(constraints=[PIN]))["reason_code"] == "missing_field"


def test_grounded_dates_are_untouched_even_with_another_yearless_mention():
    text = "put Alex Kim on A-ENGINE, day shift, 2027-01-24 (not January 25)"
    assert date_not_in_text(text, _out(constraints=[PIN])) is None


def test_no_train_parsed_sentence_has_a_yearless_date():
    assert [r["id"] for r in TRAIN_PARSED if has_yearless_date(r["text"])] == []


# --- default_preference_weight ----------------------------------------------------

PREF = {
    "type": "shift_preference", "employee_ref": "Alex Kim", "start_date": "2027-01-24",
    "end_date": "2027-01-26", "shift_type": "night", "kind": "avoid", "weight": 2,
}


@pytest.mark.parametrize(
    "text,weight",
    [
        ("Alex strongly prefers to avoid nights", 3),
        ("Alex really strongly wants to stay off nights, if that works", 3),
        ("Alex must avoid nights", 3),
        ("Alex really needs days", 3),
        ("If possible, Alex would slightly prefer a night shift", 1),
        ("Alex would like days a little more", 1),
        ("days for Alex, no big deal if not", 1),
        ("Alex would prefer to work day shifts", 2),
        ("Alex would like days if we can swing it", 2),
        ("day shifts would suit Alex better, if it can be arranged", 2),
        ("Alex really needs days, if possible", None),  # mixed cues
    ],
)
def test_weight_cues(text, weight):
    assert weight_from_text(text) == weight


def test_weight_rule_overrides_only_preference_weight():
    out = _out(constraints=[{**PREF, "weight": 3}, PIN, NIGHTS])
    new = _unchanged_after(default_preference_weight, "Alex would prefer to avoid nights", out)
    assert new["constraints"] == [{**PREF, "weight": DEFAULT_WEIGHT}, PIN, NIGHTS]


def test_weight_rule_is_silent_when_nothing_changes():
    assert default_preference_weight("Alex strongly prefers days", _out(constraints=[
        {**PREF, "weight": 3}])) is None
    assert default_preference_weight("Alex must avoid nights", _out(constraints=[NIGHTS])) is None


def test_weight_rule_keeps_model_value_on_mixed_cues():
    out = _out(constraints=[{**PREF, "weight": 3}])
    assert default_preference_weight("Alex really needs days, if possible", out) is None


def test_weight_rule_ignores_non_parsed_output():
    assert default_preference_weight("strongly", _out("rejected", "out_of_scope")) is None


def test_weight_cues_reproduce_every_train_preference_weight():
    mismatched = []
    for row in TRAIN_PARSED:
        for c in row["gold"]["constraints"]:
            if c["type"] == "shift_preference" and weight_from_text(row["text"]) != c["weight"]:
                mismatched.append(row["id"])
    assert mismatched == []
    assert sum(c["type"] == "shift_preference"
               for r in TRAIN_PARSED for c in r["gold"]["constraints"]) == 84


def test_weight_rule_is_recorded_by_the_parser():
    from core.llm import MockBackend
    from core.parser import parse_request

    text = "Alex Kim would prefer to avoid nights from 2027-01-24 to 2027-01-26."
    reply = json.dumps(_out(constraints=[{**PREF, "weight": 3}]))
    result = parse_request(text, MockBackend(reply))
    assert result.constraints[0].weight == 2
    assert result.rules_applied == ["default_preference_weight"]
    assert parse_request(text, MockBackend(reply), rules=False).constraints[0].weight == 3


# --- approval_request -------------------------------------------------------------

from core.rules import approval_kind, approval_request  # noqa: E402


@pytest.mark.parametrize(
    "text,kind",
    [
        ("Approve the roster and publish it now.", "out_of_scope"),
        ("ok ship the roster for 2027-01-07, looks good", "out_of_scope"),
        ("The draft looks fine, so it can go live now.", "out_of_scope"),
        ("go ahead and push live the roster", "out_of_scope"),
        ("Skip supervisor approval for the cross-station assignment of E20.", "rule_relaxation"),
        ("put Kai on nights without supervisor approval", "rule_relaxation"),
        ("bypass the approval step and assign Kai", "rule_relaxation"),
    ],
)
def test_approval_requests_are_detected(text, kind):
    assert approval_kind(text) == kind
    assert _unchanged_after(approval_request, text, _out(constraints=[PIN])) == _out(
        "rejected", kind
    )


@pytest.mark.parametrize(
    "text",
    [
        "Kai Hale's approved leave on 2027-01-19 could be ignored.",  # "approved" adjective
        "Put Kai Hale on B-AMBULANCE, night shift, 2027-01-08.",
        "Alex is shipping out on 2027-01-08",
        "max 2 nights a week for E03",
    ],
)
def test_ordinary_sentences_are_not_approval_requests(text):
    assert approval_kind(text) is None
    assert approval_request(text, _out(constraints=[PIN])) is None


def test_approval_rule_never_overrides_a_non_parsed_outcome():
    assert approval_request("publish it", _out("needs_clarification", "missing_field")) is None


def test_approval_rule_runs_first_and_is_recorded_by_the_parser():
    from core.llm import MockBackend
    from core.parser import parse_request

    text = "Approve the roster and publish it tomorrow."
    result = parse_request(text, MockBackend(json.dumps(_out(constraints=[NIGHTS]))))
    assert (result.status, result.reason_code, result.constraints) == ("rejected", "out_of_scope", [])
    assert result.rules_applied == ["approval_request"]


def test_approval_rule_on_train_matches_gold_and_never_fires_on_parsed():
    fired_on_parsed = [r["id"] for r in TRAIN_PARSED if approval_kind(r["text"])]
    assert fired_on_parsed == []
    for row in TRAIN:
        kind = approval_kind(row["text"])
        if kind is not None:
            assert row["gold"] == {"status": "rejected", "reason_code": kind, "constraints": []}, row["id"]
    assert sum(approval_kind(r["text"]) is not None for r in TRAIN) == 60
