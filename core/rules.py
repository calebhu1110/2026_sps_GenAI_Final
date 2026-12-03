"""Deterministic rules applied to the parser's model output. No model calls.

Every rule is a pure function that returns a corrected copy, or None when it has
nothing to change. Rules only move output in the conservative direction: they
drop constraints or turn "parsed" into "needs_clarification". They never add a
constraint, change a constraint field, or turn a clarification or rejection
into "parsed".

Two stages, around Pydantic validation in `core.parser`:
- pre-validation (raw JSON dict): `dedupe_constraints`, `clear_non_parsed_constraints`.
  These repair replies that would otherwise fail validation for a harmless reason.
- post-validation (validated output): `relative_date`, `date_not_in_text`.
  These run only on replies that are otherwise valid, so format errors still
  surface as invalid_model_output instead of being hidden.

The relative-date word list comes from the train split's clarify_relative_date
templates plus common words of the same kind. It was not tuned on dev or test.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal

RuleName = Literal[
    "dedupe_constraints",
    "clear_non_parsed_constraints",
    "relative_date",
    "date_not_in_text",
]
RULE_NAMES: tuple[RuleName, ...] = (
    "dedupe_constraints",
    "clear_non_parsed_constraints",
    "relative_date",
    "date_not_in_text",
)
DATE_FIELDS = ("start_date", "end_date", "date")

# --- Date grounding ------------------------------------------------------------


def date_mentions(date: dt.date) -> list[str]:
    """Every way the dataset (or a reader) may write a full calendar date."""
    return [
        date.isoformat(),                       # 2027-01-24
        f"{date:%B} {date.day}, {date.year}",   # January 24, 2027
        f"{date:%b} {date.day}, {date.year}",   # Jan 24, 2027
        f"{date.day} {date:%b} {date.year}",    # 24 Jan 2027
        f"{date.day} {date:%B} {date.year}",    # 24 January 2027
    ]


def date_in_text(date: dt.date, text: str) -> bool:
    """True if the full date is written in the text (so 8 Jan never matches 18 Jan)."""
    return any(
        re.search(rf"(?<![\w-]){re.escape(mention)}(?![\w-])", text)
        for mention in date_mentions(date)
    )


# --- Relative dates -------------------------------------------------------------

_WEEKDAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_PERIOD = rf"(?:{_WEEKDAY}|week|weekend|month|year)"
_COUNT = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a\s+couple\s+of|a\s+few)"
_NUMBER = rf"(?:{_COUNT}|a|an)"

# Phrases that make a date depend on when the sentence was said. Bare "week",
# "a week", "per week", "each week", "any week", "now" and "going forward" are
# deliberately absent: they occur in valid parsed requests ("3 nights a week").
RELATIVE_DATE_PATTERNS: tuple[str, ...] = (
    # From the train templates.
    r"today",
    r"tomorrow",                      # also covers "the day after tomorrow"
    rf"next\s+{_WEEKDAY}",
    r"this\s+weekend",
    rf"the\s+next\s+{_NUMBER}\s+(?:days|weeks|months)",
    r"(?:the\s+)?rest\s+of\s+the\s+(?:week|month|year)",
    r"the\s+coming\s+week",
    # Same kind, by principle.
    r"tonight",
    r"yesterday",
    rf"(?:this|next|last|coming|following|upcoming)\s+{_PERIOD}",
    r"upcoming",
    # "in 3 days", but not "in a week", which also means "per week".
    rf"in\s+{_COUNT}\s+(?:days?|weeks?|months?)",
    rf"{_NUMBER}\s+(?:days?|weeks?|months?)\s+from\s+(?:now|today)",
    r"end\s+of\s+(?:the|this|next)\s+(?:week|month)",
)
_RELATIVE_RE = re.compile(
    r"\b(?:" + "|".join(RELATIVE_DATE_PATTERNS) + r")\b", re.IGNORECASE
)


def has_relative_date(text: str) -> bool:
    return _RELATIVE_RE.search(text) is not None


# --- Pre-validation rules (raw JSON dict) ---------------------------------------


def dedupe_constraints(text: str, output: Any) -> dict | None:
    """Drop constraints that exactly repeat an earlier one; keep order."""
    if not isinstance(output, dict) or not isinstance(output.get("constraints"), list):
        return None
    seen: set[str] = set()
    kept: list[Any] = []
    for item in output["constraints"]:
        key = json.dumps(item, sort_keys=True)
        if key not in seen:
            seen.add(key)
            kept.append(item)
    if len(kept) == len(output["constraints"]):
        return None
    return {**output, "constraints": kept}


def clear_non_parsed_constraints(text: str, output: Any) -> dict | None:
    """A rejection or clarification never carries constraints."""
    if not isinstance(output, dict) or output.get("outcome") == "parsed":
        return None
    constraints = output.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        return None
    return {**output, "constraints": []}


# --- Post-validation rules (validated output as a plain dict) -------------------
# These receive {"outcome", "reason_code", "constraints": [dict, ...]} with dates
# as datetime.date, i.e. `_ModelOutput.model_dump()`.


def _clarify(reason: str) -> dict:
    return {"outcome": "needs_clarification", "reason_code": reason, "constraints": []}


def relative_date(text: str, output: dict) -> dict | None:
    """A parsed reply for a sentence with a relative date needs clarification."""
    if output["outcome"] != "parsed" or not has_relative_date(text):
        return None
    return _clarify("relative_date")


def date_not_in_text(text: str, output: dict) -> dict | None:
    """Every date in a parsed reply must be written in the sentence."""
    if output["outcome"] != "parsed":
        return None
    for constraint in output["constraints"]:
        for field in DATE_FIELDS:
            value = constraint.get(field)
            if isinstance(value, str):
                value = dt.date.fromisoformat(value)
            if value is not None and not date_in_text(value, text):
                return _clarify("missing_field")
    return None


Rule = Callable[[str, Any], "dict | None"]
PRE_RULES: tuple[tuple[RuleName, Rule], ...] = (
    ("dedupe_constraints", dedupe_constraints),
    ("clear_non_parsed_constraints", clear_non_parsed_constraints),
)
POST_RULES: tuple[tuple[RuleName, Rule], ...] = (
    ("relative_date", relative_date),
    ("date_not_in_text", date_not_in_text),
)


def _apply(rules: Sequence[tuple[RuleName, Rule]], text: str, output: Any):
    applied: list[RuleName] = []
    for name, rule in rules:
        changed = rule(text, output)
        if changed is not None:
            output = changed
            applied.append(name)
    return output, applied


def apply_pre_rules(text: str, output: Any) -> tuple[Any, list[RuleName]]:
    return _apply(PRE_RULES, text, output)


def apply_post_rules(text: str, output: dict) -> tuple[dict, list[RuleName]]:
    return _apply(POST_RULES, text, output)
