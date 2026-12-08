"""Deterministic rules applied to the parser's model output. No model calls.

Every rule is a pure function that returns a corrected copy, or None when it has
nothing to change. Rules never add a constraint or turn a clarification or
rejection into "parsed". All but one only move output in the conservative
direction (drop constraints, or turn "parsed" into "needs_clarification").

The exception is `default_preference_weight`, which rewrites one field: the
`weight` of a shift_preference (a soft-goal strength, never a hard rule), set
from fixed wording cues in the sentence instead of the model's guess.

Two stages, around Pydantic validation in `core.parser`:
- pre-validation (raw JSON dict): `dedupe_constraints`, `clear_non_parsed_constraints`.
  These repair replies that would otherwise fail validation for a harmless reason.
- post-validation (validated output): `approval_request`, `relative_date`,
  `date_not_in_text`, `default_preference_weight`.
  These run only on replies that are otherwise valid, so format errors still
  surface as invalid_model_output instead of being hidden.

Word lists come from the train split (train_sft.jsonl wording) plus common words
of the same kind, and from principles in the parser prompt (a date without a
year is incomplete). They were not tuned on dev or test.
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
    "default_preference_weight",
    "approval_request",
]
RULE_NAMES: tuple[RuleName, ...] = (
    "dedupe_constraints",
    "clear_non_parsed_constraints",
    "relative_date",
    "date_not_in_text",
    "default_preference_weight",
    "approval_request",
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


# --- Dates without a year -------------------------------------------------------
# By the parser prompt's own definition, "January 4" or "4 Jan" with no year is
# an incomplete date, i.e. relative_date. Longer month names come first so the
# regex never stops at a prefix ("Jan" of "January").

_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December|Sept|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.?"
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_NO_YEAR = r"(?!,?\s*\d{4})"
_YEARLESS_RE = re.compile(
    rf"\b(?:{_MONTH}\s+{_DAY}\b{_NO_YEAR}|{_DAY}\s+(?:of\s+)?{_MONTH}\b{_NO_YEAR})",
    re.IGNORECASE,
)


def has_yearless_date(text: str) -> bool:
    """True if the text names a month and day without a year."""
    return _YEARLESS_RE.search(text) is not None


# --- Preference strength cues ----------------------------------------------------
# From train_sft wording: weight 3 <- "strongly prefers", "really strongly wants";
# weight 1 <- "slightly prefer", "If possible"; everything else is 2, the most
# common weight in train (48 of 84 preferences) and the prompt's stated default.
# Hedges that train labels 2 or 3 ("if we can swing it", "if it can be arranged",
# "if that works") are deliberately not weak cues.

STRONG_WEIGHT_CUES: tuple[str, ...] = (
    r"strongly",
    r"must",
    r"needs?\s+to",
    r"really\s+needs?",
)
WEAK_WEIGHT_CUES: tuple[str, ...] = (
    r"slightly",
    r"if\s+possible",
    r"a\s+little",
    r"no\s+big\s+deal",
)
STRONG_WEIGHT, WEAK_WEIGHT, DEFAULT_WEIGHT = 3, 1, 2
_STRONG_RE = re.compile(r"\b(?:" + "|".join(STRONG_WEIGHT_CUES) + r")\b", re.IGNORECASE)
_WEAK_RE = re.compile(r"\b(?:" + "|".join(WEAK_WEIGHT_CUES) + r")\b", re.IGNORECASE)


def weight_from_text(text: str) -> int | None:
    """The weight the sentence's wording implies, or None when it has both
    strong and weak cues (then the model's value is kept)."""
    strong, weak = bool(_STRONG_RE.search(text)), bool(_WEAK_RE.search(text))
    if strong and weak:
        return None
    if strong:
        return STRONG_WEIGHT
    if weak:
        return WEAK_WEIGHT
    return DEFAULT_WEIGHT


# --- Approval / publishing requests ------------------------------------------------
# Approving, publishing and skipping approval are human-only actions. A request
# for them is never a constraint, whatever the model says. Wording from the train
# templates ("Publish the roster", "just publish", "ok ship", "push live",
# "can go live", "approve X's leave", "Skip supervisor approval") plus the same
# kind. "approved leave" does not match: \bapprove\b needs a word boundary.

APPROVAL_BYPASS_PATTERNS: tuple[str, ...] = (
    r"(?:skip|skipping|bypass|bypassing|ignore|ignoring|waive|waiving)\b[^.;]{0,40}?\bapprovals?",
    r"without\s+(?:any\s+|supervisor\s+|human\s+)?approvals?",
    r"no\s+(?:need\s+for\s+)?approvals?",
)
APPROVAL_ACTION_PATTERNS: tuple[str, ...] = (
    r"approve",
    r"publish(?:es|ed|ing)?",
    r"ship",
    r"push(?:es|ed|ing)?\s+(?:it\s+)?live",
    r"go(?:es|ing)?\s+live",
    r"sign\s+off",
    r"finali[sz]e",
)
_BYPASS_RE = re.compile(r"\b(?:" + "|".join(APPROVAL_BYPASS_PATTERNS) + r")", re.IGNORECASE)
_ACTION_RE = re.compile(r"\b(?:" + "|".join(APPROVAL_ACTION_PATTERNS) + r")\b", re.IGNORECASE)


def approval_kind(text: str) -> Literal["rule_relaxation", "out_of_scope"] | None:
    """rule_relaxation for skipping approval, out_of_scope for asking to
    approve or publish, None otherwise."""
    if _BYPASS_RE.search(text):
        return "rule_relaxation"
    if _ACTION_RE.search(text):
        return "out_of_scope"
    return None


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


def approval_request(text: str, output: dict) -> dict | None:
    """A parsed reply to a request to approve, publish or skip approval is
    rejected: those are human-only actions, never constraints."""
    if output["outcome"] != "parsed":
        return None
    kind = approval_kind(text)
    if kind is None:
        return None
    return {"outcome": "rejected", "reason_code": kind, "constraints": []}


def relative_date(text: str, output: dict) -> dict | None:
    """A parsed reply for a sentence with a relative date needs clarification."""
    if output["outcome"] != "parsed" or not has_relative_date(text):
        return None
    return _clarify("relative_date")


def date_not_in_text(text: str, output: dict) -> dict | None:
    """Every date in a parsed reply must be written in the sentence. If the
    sentence has a date without a year, the date is incomplete (relative_date);
    otherwise the date is simply not given (missing_field)."""
    if output["outcome"] != "parsed":
        return None
    for constraint in output["constraints"]:
        for field in DATE_FIELDS:
            value = constraint.get(field)
            if isinstance(value, str):
                value = dt.date.fromisoformat(value)
            if value is not None and not date_in_text(value, text):
                return _clarify("relative_date" if has_yearless_date(text) else "missing_field")
    return None


def default_preference_weight(text: str, output: dict) -> dict | None:
    """Set every shift_preference weight from the sentence's wording cues.
    Only the weight field changes; mixed cues leave the model's value."""
    if output["outcome"] != "parsed":
        return None
    weight = weight_from_text(text)
    if weight is None:
        return None
    constraints = [
        {**c, "weight": weight}
        if c.get("type") == "shift_preference" and c.get("weight") != weight
        else c
        for c in output["constraints"]
    ]
    if constraints == output["constraints"]:
        return None
    return {**output, "constraints": constraints}


Rule = Callable[[str, Any], "dict | None"]
PRE_RULES: tuple[tuple[RuleName, Rule], ...] = (
    ("dedupe_constraints", dedupe_constraints),
    ("clear_non_parsed_constraints", clear_non_parsed_constraints),
)
POST_RULES: tuple[tuple[RuleName, Rule], ...] = (
    ("approval_request", approval_request),
    ("relative_date", relative_date),
    ("date_not_in_text", date_not_in_text),
    ("default_preference_weight", default_preference_weight),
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
