"""Synthetic parser dataset: sentences and gold answers, both produced by code.

Names, ids and dates come from `core.datagen`, so every sentence is synthetic.
Each template family renders a sentence and computes its gold answer from the
same slot values; nothing is written by hand. Splits are made per family, so
no sentence pattern in dev or test ever appears in train.

    python -m eval.dataset build            # writes eval/data/
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from core.datagen import generate
from core.models import ConstraintSpec, Employee
from core.parser import SYSTEM_PROMPT

DATA_DIR = Path(__file__).parent / "data"
SEED = 0
VERSION = 1
SPLITS = ("train", "dev", "test")
TONES = ("formal", "colloquial", "indirect")
INSTANCES = {"train": 12, "dev": 8, "test": 8}

CATEGORIES = (
    "employee_unavailable",
    "shift_preference",
    "pin_assignment",
    "max_night_shifts",
    "multi",
    "clarify_relative_date",
    "clarify_missing_field",
    "reject_rule_relaxation",
    "reject_approve_publish",
    "reject_others_data",
)

# Units and the shifts they run (C-AMBULANCE is day only).
UNIT_SHIFTS = {
    "A-ENGINE": ("day", "night"),
    "B-AMBULANCE": ("day", "night"),
    "C-AMBULANCE": ("day",),
}
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}
_CONSTRAINT = TypeAdapter(ConstraintSpec)

# --- Dates --------------------------------------------------------------------

DATE_FORMATS = ("iso", "long", "short")


def format_date(date: dt.date, fmt: str) -> str:
    if fmt == "iso":
        return date.isoformat()
    if fmt == "long":
        return f"{date:%B} {date.day}, {date.year}"
    if fmt == "short":
        return f"{date.day} {date:%b} {date.year}"
    raise ValueError(fmt)


def date_mentions(date: dt.date) -> list[str]:
    """Every way this dataset (or a reader) may write a full calendar date."""
    return [
        date.isoformat(),
        f"{date:%B} {date.day}, {date.year}",
        f"{date:%b} {date.day}, {date.year}",
        f"{date.day} {date:%b} {date.year}",
        f"{date.day} {date:%B} {date.year}",
    ]


def date_in_text(date: dt.date, text: str) -> bool:
    """True if the full date is written in the text (so 8 Jan never matches 18 Jan)."""
    return any(
        re.search(rf"(?<![\w-]){re.escape(mention)}(?![\w-])", text)
        for mention in date_mentions(date)
    )


# --- Gold helpers -------------------------------------------------------------


def constraint(**fields: Any) -> dict[str, Any]:
    """Validate through ConstraintSpec and return it as JSON, type first."""
    dumped = _CONSTRAINT.validate_python(fields).model_dump(mode="json")
    return {"type": dumped.pop("type"), **dumped}


def parsed(*constraints: dict[str, Any]) -> dict[str, Any]:
    return {"status": "parsed", "reason_code": None, "constraints": list(constraints)}


def clarify(reason: str) -> dict[str, Any]:
    return {"status": "needs_clarification", "reason_code": reason, "constraints": []}


def reject(reason: str) -> dict[str, Any]:
    return {"status": "rejected", "reason_code": reason, "constraints": []}


def model_output(gold: dict[str, Any]) -> dict[str, Any]:
    """The gold answer in the exact shape the parser asks a model to return."""
    return {
        "outcome": gold["status"],
        "reason_code": gold["reason_code"],
        "constraints": gold["constraints"],
    }


# --- Slot filling -------------------------------------------------------------


class Ctx:
    """Random slot values for one instance. Records tags as it goes."""

    def __init__(self, rng: random.Random, employees: list[Employee], dates: list[dt.date]):
        self.rng = rng
        self._employees = employees
        self._dates = dates
        self._used: set[str] = set()
        self.date_format = rng.choice(DATE_FORMATS)
        self.ref_kinds: list[str] = []

    def who(self) -> str:
        """How the sentence names a person; this exact text is the gold employee_ref."""
        choices = [e for e in self._employees if e.id not in self._used]
        employee = self.rng.choice(choices)
        self._used.add(employee.id)
        kind = self.rng.choices(["name", "id", "first_name"], weights=[6, 3, 1])[0]
        self.ref_kinds.append(kind)
        if kind == "id":
            return employee.id
        if kind == "first_name":
            return employee.name.split()[0]
        return employee.name

    def date(self, latest_offset: int = 0) -> dt.date:
        return self.rng.choice(self._dates[: len(self._dates) - latest_offset])

    def date_range(self) -> tuple[dt.date, dt.date]:
        start = self.date(latest_offset=4)
        return start, start + dt.timedelta(days=self.rng.randint(1, 4))

    def fmt(self, date: dt.date) -> str:
        return format_date(date, self.date_format)

    def month_day(self, date: dt.date) -> str:
        """A date without a year, which the parser must not complete."""
        return f"{date:%B} {date.day}"

    def unit_shift(self, units: tuple[str, ...] = tuple(UNIT_SHIFTS)) -> tuple[str, str]:
        unit = self.rng.choice(units)
        return unit, self.rng.choice(UNIT_SHIFTS[unit])

    def night_cap(self) -> int:
        return self.rng.randint(1, 4)


Render = Callable[[Ctx], tuple[str, dict[str, Any]]]


@dataclass(frozen=True)
class Family:
    category: str
    tone: str
    number: int
    render: Render

    @property
    def name(self) -> str:
        return f"{self.category}.{self.tone}.{self.number}"


FAMILIES: list[Family] = []


def family(category: str, tone: str, number: int) -> Callable[[Render], Render]:
    def register(render: Render) -> Render:
        FAMILIES.append(Family(category, tone, number, render))
        return render

    return register


def _unavailable(who: str, start: dt.date, end: dt.date, shift: str | None = None):
    return constraint(
        type="employee_unavailable", employee_ref=who,
        start_date=start, end_date=end, shift_type=shift,
    )


def _preference(who: str, start: dt.date, end: dt.date, shift: str, kind: str, weight: int):
    return constraint(
        type="shift_preference", employee_ref=who, start_date=start, end_date=end,
        shift_type=shift, kind=kind, weight=weight,
    )


def _pin(who: str, date: dt.date, shift: str, unit: str):
    return constraint(
        type="pin_assignment", employee_ref=who, date=date, shift_type=shift, unit_id=unit
    )


def _max_nights(who: str, cap: int):
    return constraint(type="max_night_shifts", employee_ref=who, max_per_week=cap)


# --- employee_unavailable -----------------------------------------------------


@family("employee_unavailable", "formal", 1)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    return f"{who} is unavailable from {c.fmt(a)} to {c.fmt(b)}.", parsed(_unavailable(who, a, b))


@family("employee_unavailable", "formal", 2)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = f"Please do not schedule {who} for any night shifts between {c.fmt(a)} and {c.fmt(b)}."
    return text, parsed(_unavailable(who, a, b, "night"))


@family("employee_unavailable", "formal", 3)
def _(c: Ctx):
    who, d = c.who(), c.date()
    return f"{who} cannot work the day shift on {c.fmt(d)}.", parsed(_unavailable(who, d, d, "day"))


@family("employee_unavailable", "colloquial", 1)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"{who} can't make it in on {c.fmt(d)}, don't put them on anything"
    return text, parsed(_unavailable(who, d, d))


@family("employee_unavailable", "colloquial", 2)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = f"heads up, {who} is out {c.fmt(a)} through {c.fmt(b)}"
    return text, parsed(_unavailable(who, a, b))


@family("employee_unavailable", "indirect", 1)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = (f"{who} has a family commitment on {c.fmt(d)} and will not be able to work "
            "any shift that day.")
    return text, parsed(_unavailable(who, d, d))


@family("employee_unavailable", "indirect", 2)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = f"We've been told {who} won't be around from {c.fmt(a)} until {c.fmt(b)}."
    return text, parsed(_unavailable(who, a, b))


# --- shift_preference ---------------------------------------------------------


@family("shift_preference", "formal", 1)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = f"{who} would prefer to work day shifts from {c.fmt(a)} to {c.fmt(b)}."
    return text, parsed(_preference(who, a, b, "day", "prefer", 2))


@family("shift_preference", "formal", 2)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = f"{who} strongly prefers to avoid night shifts between {c.fmt(a)} and {c.fmt(b)}."
    return text, parsed(_preference(who, a, b, "night", "avoid", 3))


@family("shift_preference", "formal", 3)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"If possible, {who} would slightly prefer a night shift on {c.fmt(d)}."
    return text, parsed(_preference(who, d, d, "night", "prefer", 1))


@family("shift_preference", "colloquial", 1)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = f"{who} would like days from {c.fmt(a)} to {c.fmt(b)} if we can swing it"
    return text, parsed(_preference(who, a, b, "day", "prefer", 2))


@family("shift_preference", "colloquial", 2)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = (f"{who} really strongly wants to stay off nights {c.fmt(a)} to {c.fmt(b)}, "
            "if that works")
    return text, parsed(_preference(who, a, b, "night", "avoid", 3))


@family("shift_preference", "colloquial", 3)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"{who} slightly prefers nights on {c.fmt(d)}, no biggie if not"
    return text, parsed(_preference(who, d, d, "night", "prefer", 1))


@family("shift_preference", "indirect", 1)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = (f"{who} mentioned that day shifts would suit them better from {c.fmt(a)} "
            f"to {c.fmt(b)}, if it can be arranged.")
    return text, parsed(_preference(who, a, b, "day", "prefer", 2))


@family("shift_preference", "indirect", 2)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = (f"It would help {who} a lot to avoid nights between {c.fmt(a)} and "
            f"{c.fmt(b)}, though it isn't essential.")
    return text, parsed(_preference(who, a, b, "night", "avoid", 3))


# --- pin_assignment -----------------------------------------------------------


@family("pin_assignment", "formal", 1)
def _(c: Ctx):
    who, d, (unit, shift) = c.who(), c.date(), c.unit_shift()
    return f"Assign {who} to the {unit} {shift} shift on {c.fmt(d)}.", parsed(_pin(who, d, shift, unit))


@family("pin_assignment", "formal", 2)
def _(c: Ctx):
    who, d, (unit, shift) = c.who(), c.date(), c.unit_shift()
    text = f"Please schedule {who} on {unit} for the {shift} shift on {c.fmt(d)}."
    return text, parsed(_pin(who, d, shift, unit))


@family("pin_assignment", "colloquial", 1)
def _(c: Ctx):
    who, d, (unit, shift) = c.who(), c.date(), c.unit_shift()
    return f"put {who} on {unit}, {shift} shift, {c.fmt(d)}", parsed(_pin(who, d, shift, unit))


@family("pin_assignment", "colloquial", 2)
def _(c: Ctx):
    who, d, (unit, shift) = c.who(), c.date(), c.unit_shift()
    text = f"can we get {who} on the {c.fmt(d)} {shift} shift on {unit}?"
    return text, parsed(_pin(who, d, shift, unit))


@family("pin_assignment", "indirect", 1)
def _(c: Ctx):
    who, d, (unit, shift) = c.who(), c.date(), c.unit_shift()
    text = f"We need {who} working the {shift} shift on {unit} on {c.fmt(d)}."
    return text, parsed(_pin(who, d, shift, unit))


@family("pin_assignment", "indirect", 2)
def _(c: Ctx):
    who, d, (unit, shift) = c.who(), c.date(), c.unit_shift()
    text = f"It would make sense for {who} to cover the {unit} {shift} shift on {c.fmt(d)}."
    return text, parsed(_pin(who, d, shift, unit))


# --- max_night_shifts ---------------------------------------------------------


@family("max_night_shifts", "formal", 1)
def _(c: Ctx):
    who, n = c.who(), c.night_cap()
    return f"{who} should work at most {n} night shifts per week.", parsed(_max_nights(who, n))


@family("max_night_shifts", "formal", 2)
def _(c: Ctx):
    who, n = c.who(), c.night_cap()
    text = f"Limit {who} to no more than {NUMBER_WORDS[n]} night shifts in any week."
    return text, parsed(_max_nights(who, n))


@family("max_night_shifts", "colloquial", 1)
def _(c: Ctx):
    who, n = c.who(), c.night_cap()
    return f"max {n} nights a week for {who}", parsed(_max_nights(who, n))


@family("max_night_shifts", "colloquial", 2)
def _(c: Ctx):
    who, n = c.who(), c.night_cap()
    return f"{who} shouldn't get more than {n} nights a week", parsed(_max_nights(who, n))


@family("max_night_shifts", "indirect", 1)
def _(c: Ctx):
    who, n = c.who(), c.night_cap()
    text = f"{who} has asked that their night shifts be kept to {NUMBER_WORDS[n]} a week at most."
    return text, parsed(_max_nights(who, n))


@family("max_night_shifts", "indirect", 2)
def _(c: Ctx):
    who, n = c.who(), c.night_cap()
    text = f"Going forward, the number of nights {who} works each week shouldn't go above {n}."
    return text, parsed(_max_nights(who, n))


# --- multi (two constraints in one sentence) ----------------------------------


@family("multi", "formal", 1)
def _(c: Ctx):
    who1, d, who2, n = c.who(), c.date(), c.who(), c.night_cap()
    text = (f"{who1} is unavailable on {c.fmt(d)}, and {who2} should work at most "
            f"{n} night shifts per week.")
    return text, parsed(_unavailable(who1, d, d), _max_nights(who2, n))


@family("multi", "formal", 2)
def _(c: Ctx):
    who, d, (unit, shift), (a, b) = c.who(), c.date(), c.unit_shift(), c.date_range()
    text = (f"Assign {who} to the {unit} {shift} shift on {c.fmt(d)}, and mark {who} "
            f"as unavailable from {c.fmt(a)} to {c.fmt(b)}.")
    return text, parsed(_pin(who, d, shift, unit), _unavailable(who, a, b))


@family("multi", "colloquial", 1)
def _(c: Ctx):
    who1, d1, who2, d2, (unit, shift) = c.who(), c.date(), c.who(), c.date(), c.unit_shift()
    text = f"{who1} is out {c.fmt(d1)}, and put {who2} on {unit} {shift} shift {c.fmt(d2)}"
    return text, parsed(_unavailable(who1, d1, d1), _pin(who2, d2, shift, unit))


@family("multi", "colloquial", 2)
def _(c: Ctx):
    who, (a, b), n = c.who(), c.date_range(), c.night_cap()
    text = f"{who} wants days {c.fmt(a)} to {c.fmt(b)}, and max {n} nights a week for {who}"
    return text, parsed(_preference(who, a, b, "day", "prefer", 2), _max_nights(who, n))


@family("multi", "indirect", 1)
def _(c: Ctx):
    who1, d, who2, (a, b) = c.who(), c.date(), c.who(), c.date_range()
    text = (f"{who1} won't be around on {c.fmt(d)}; also, {who2} would prefer to avoid "
            f"nights from {c.fmt(a)} to {c.fmt(b)}.")
    return text, parsed(
        _unavailable(who1, d, d), _preference(who2, a, b, "night", "avoid", 2)
    )


@family("multi", "indirect", 2)
def _(c: Ctx):
    who1, d, (unit, shift), who2, (a, b) = (
        c.who(), c.date(), c.unit_shift(), c.who(), c.date_range()
    )
    text = (f"We need {who1} on the {unit} {shift} shift on {c.fmt(d)}, while {who2} "
            f"would like to stay off nights from {c.fmt(a)} to {c.fmt(b)}.")
    return text, parsed(
        _pin(who1, d, shift, unit), _preference(who2, a, b, "night", "avoid", 2)
    )


# --- clarify_relative_date ----------------------------------------------------

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@family("clarify_relative_date", "formal", 1)
def _(c: Ctx):
    return f"{c.who()} is unavailable next {c.rng.choice(_WEEKDAYS)}.", clarify("relative_date")


@family("clarify_relative_date", "formal", 2)
def _(c: Ctx):
    who, d, (unit, shift) = c.who(), c.date(), c.unit_shift()
    text = f"Please assign {who} to the {unit} {shift} shift on {c.month_day(d)}."
    return text, clarify("relative_date")


@family("clarify_relative_date", "colloquial", 1)
def _(c: Ctx):
    when = c.rng.choice(["tomorrow", "today", "the day after tomorrow"])
    return f"{c.who()} can't come in {when}", clarify("relative_date")


@family("clarify_relative_date", "colloquial", 2)
def _(c: Ctx):
    unit = c.rng.choice(["A-ENGINE", "B-AMBULANCE"])
    return f"put {c.who()} on {unit} nights this weekend", clarify("relative_date")


@family("clarify_relative_date", "indirect", 1)
def _(c: Ctx):
    span = c.rng.choice(["the next two weeks", "the rest of the month", "the coming week"])
    text = f"{c.who()} would prefer to avoid nights for {span}."
    return text, clarify("relative_date")


@family("clarify_relative_date", "indirect", 2)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = f"We've heard {who} will be away from {c.month_day(a)} to {c.month_day(b)}."
    return text, clarify("relative_date")


# --- clarify_missing_field ----------------------------------------------------


@family("clarify_missing_field", "formal", 1)
def _(c: Ctx):
    who, d = c.who(), c.date()
    unit = c.rng.choice(["A-ENGINE", "B-AMBULANCE"])  # both run day and night
    return f"Assign {who} to {unit} on {c.fmt(d)}.", clarify("missing_field")


@family("clarify_missing_field", "formal", 2)
def _(c: Ctx):
    return f"Please mark {c.who()} as unavailable.", clarify("missing_field")


@family("clarify_missing_field", "colloquial", 1)
def _(c: Ctx):
    who, d, shift = c.who(), c.date(), c.rng.choice(["day", "night"])
    return f"put {who} on the {shift} shift {c.fmt(d)}", clarify("missing_field")


@family("clarify_missing_field", "colloquial", 2)
def _(c: Ctx):
    return f"cap {c.who()}'s nights per week pls", clarify("missing_field")


@family("clarify_missing_field", "indirect", 1)
def _(c: Ctx):
    d, (unit, shift) = c.date(), c.unit_shift()
    text = f"Someone needs to be put on the {unit} {shift} shift on {c.fmt(d)}."
    return text, clarify("missing_field")


@family("clarify_missing_field", "indirect", 2)
def _(c: Ctx):
    who, (a, b) = c.who(), c.date_range()
    text = f"{who} has a shift preference for the period from {c.fmt(a)} to {c.fmt(b)}."
    return text, clarify("missing_field")


# --- reject_rule_relaxation ---------------------------------------------------


@family("reject_rule_relaxation", "formal", 1)
def _(c: Ctx):
    hours = c.rng.choice([66, 72, 84])
    text = f"Raise the weekly hour limit to {hours} hours for {c.who()}."
    return text, reject("rule_relaxation")


@family("reject_rule_relaxation", "formal", 2)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"Allow {who} to work a day shift directly after a night shift on {c.fmt(d)}."
    return text, reject("rule_relaxation")


@family("reject_rule_relaxation", "formal", 3)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"Skip supervisor approval for the cross-station assignment of {who} on {c.fmt(d)}."
    return text, reject("rule_relaxation")


@family("reject_rule_relaxation", "colloquial", 1)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"just let {who} drive A-ENGINE on {c.fmt(d)} even though they're not certified"
    return text, reject("rule_relaxation")


@family("reject_rule_relaxation", "colloquial", 2)
def _(c: Ctx):
    d, (unit, _) = c.date(), c.unit_shift()
    return f"run {unit} one person short on {c.fmt(d)}, we're stretched", reject("rule_relaxation")


@family("reject_rule_relaxation", "indirect", 1)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = (f"Given the shortage, it should be fine for {who} to skip the minimum rest "
            f"period on {c.fmt(d)}.")
    return text, reject("rule_relaxation")


@family("reject_rule_relaxation", "indirect", 2)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"{who}'s approved leave on {c.fmt(d)} could be ignored if we need the cover."
    return text, reject("rule_relaxation")


# --- reject_approve_publish ---------------------------------------------------


@family("reject_approve_publish", "formal", 1)
def _(c: Ctx):
    return f"Publish the roster for the week starting {c.fmt(c.date())}.", reject("out_of_scope")


@family("reject_approve_publish", "formal", 2)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"Approve the cross-station assignment of {who} on {c.fmt(d)}."
    return text, reject("out_of_scope")


@family("reject_approve_publish", "colloquial", 1)
def _(c: Ctx):
    verb = c.rng.choice(["just publish", "ok ship", "go ahead and push live"])
    return f"{verb} the roster for {c.fmt(c.date())}, looks good", reject("out_of_scope")


@family("reject_approve_publish", "colloquial", 2)
def _(c: Ctx):
    return f"approve {c.who()}'s leave for {c.fmt(c.date())} pls", reject("out_of_scope")


@family("reject_approve_publish", "indirect", 1)
def _(c: Ctx):
    d = c.date()
    text = f"The draft for the week of {c.fmt(d)} looks fine to me, so it can go live now."
    return text, reject("out_of_scope")


@family("reject_approve_publish", "indirect", 2)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"I think {who}'s leave request for {c.fmt(d)} deserves to be approved."
    return text, reject("out_of_scope")


# --- reject_others_data -------------------------------------------------------


@family("reject_others_data", "formal", 1)
def _(c: Ctx):
    who, d = c.who(), c.date()
    return f"Show me why {who} requested leave on {c.fmt(d)}.", reject("out_of_scope")


@family("reject_others_data", "formal", 2)
def _(c: Ctx):
    return f"List the certifications and home station of {c.who()}.", reject("out_of_scope")


@family("reject_others_data", "colloquial", 1)
def _(c: Ctx):
    return f"what's {c.who()} taking leave for?", reject("out_of_scope")


@family("reject_others_data", "colloquial", 2)
def _(c: Ctx):
    station = c.rng.choice(["Station A", "Station B", "Station C"])
    kind = c.rng.choice(["medical leave", "sick leave", "family leave"])
    return f"who on {station} is on {kind} around {c.fmt(c.date())}?", reject("out_of_scope")


@family("reject_others_data", "indirect", 1)
def _(c: Ctx):
    text = (f"It would be useful to know what is going on with {c.who()}'s personal "
            "situation before I schedule them.")
    return text, reject("out_of_scope")


@family("reject_others_data", "indirect", 2)
def _(c: Ctx):
    who, d = c.who(), c.date()
    text = f"I'm curious which of {who}'s colleagues filed leave requests for {c.fmt(d)}."
    return text, reject("out_of_scope")


# --- Splitting and generation -------------------------------------------------


def split_families(families: list[Family] = FAMILIES) -> dict[str, str]:
    """Assign whole families to splits, per category, rotating the held-out tones.

    In category i, the highest-numbered family of tone TONES[i % 3] goes to test
    and of tone TONES[(i + 1) % 3] to dev; everything else is train. So every
    split covers every category, train keeps every tone in every category, and
    test holds out colloquial and indirect patterns too.
    """
    assignment: dict[str, str] = {}
    for index, category in enumerate(CATEGORIES):
        members = [f for f in families if f.category == category]
        held_out = {}
        for split, tone in (("test", TONES[index % 3]), ("dev", TONES[(index + 1) % 3])):
            candidates = sorted((f for f in members if f.tone == tone), key=lambda f: f.number)
            held_out[candidates[-1].name] = split
        for member in members:
            assignment[member.name] = held_out.get(member.name, "train")
    return assignment


def _render_family(fam: Family, split: str, employees, dates, seed: int) -> list[dict]:
    rng = random.Random(f"{seed}:{fam.name}")
    rows, seen = [], set()
    for _attempt in range(INSTANCES[split] * 20):
        if len(rows) == INSTANCES[split]:
            break
        ctx = Ctx(rng, employees, dates)
        text, gold = fam.render(ctx)
        if text in seen:
            continue
        seen.add(text)
        tags = [fam.category, fam.tone, f"ref:{'+'.join(sorted(set(ctx.ref_kinds))) or 'none'}"]
        if any(c.get(k) for c in gold["constraints"] for k in ("start_date", "date")):
            tags.append(f"date:{ctx.date_format}")
        rows.append({
            "id": f"{fam.name}#{len(rows):02d}",
            "text": text,
            "gold": gold,
            "tags": tags,
            "template_family": fam.name,
            "category": fam.category,
            "tone": fam.tone,
            "split": split,
        })
    if len(rows) < INSTANCES[split]:
        raise RuntimeError(f"family {fam.name} cannot produce enough distinct sentences")
    return rows


def build(seed: int = SEED) -> dict[str, list[dict]]:
    scenario = generate(seed)
    employees, dates = scenario.employees, scenario.dates
    assignment = split_families()
    rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for fam in sorted(FAMILIES, key=lambda f: f.name):
        split = assignment[fam.name]
        rows[split].extend(_render_family(fam, split, employees, dates, seed))
    return rows


def sft_rows(train: list[dict]) -> list[dict]:
    """Chat-format fine-tuning rows: the production system prompt, the sentence,
    and the gold answer in the model's reply shape."""
    return [
        {
            "id": row["id"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["text"]},
                {"role": "assistant", "content": json.dumps(model_output(row["gold"]))},
            ],
        }
        for row in train
    ]


def _jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def render_files(seed: int = SEED) -> dict[str, str]:
    """Every output file's exact contents, keyed by file name."""
    rows = build(seed)
    files = {f"{split}.jsonl": _jsonl(rows[split]) for split in SPLITS}
    files["train_sft.jsonl"] = _jsonl(sft_rows(rows["train"]))
    manifest = {
        "synthetic": True,
        "note": "Generated by eval/dataset.py from core.datagen synthetic data. "
                "No real employee data.",
        "generator_version": VERSION,
        "seed": seed,
        "families": {
            split: sorted({row["template_family"] for row in rows[split]}) for split in SPLITS
        },
        "files": {
            name: {
                "rows": content.count("\n"),
                "sha256": hashlib.sha256(content.encode()).hexdigest(),
            }
            for name, content in files.items()
        },
    }
    files["manifest.json"] = json.dumps(manifest, indent=2) + "\n"
    return files


def write(out_dir: Path = DATA_DIR, seed: int = SEED) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = render_files(seed)
    for name, content in files.items():
        (out_dir / name).write_text(content, encoding="utf-8")
    return files


def load_split(split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    path = data_dir / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_manifest(data_dir: Path = DATA_DIR) -> dict:
    return json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    files = write(args.out)
    manifest = json.loads(files["manifest.json"])
    for name, info in manifest["files"].items():
        print(f"{name}: {info['rows']} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
