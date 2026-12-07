"""Turn supervisor-confirmed ConstraintSpecs into solver input, and check them.

Resolution is deterministic: `employee_ref` is matched against the staff list by
id, full name or a unique first name. Nothing is guessed; an unknown or
ambiguous reference is an error the supervisor has to fix.

`check_requests` validates a roster against the confirmed requests in plain
Python. Like `core.checker` it shares no logic with the solver, so it can catch
solver bugs.

Hardness: employee_unavailable, pin_assignment and max_night_shifts are hard;
shift_preference is soft (an objective term only, never a violation).
`employee_unavailable` blocks shifts that start on a date in the range (only the
given shift type, if one is given).
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import Literal

from core.models import (
    ConstraintSpec,
    Employee,
    EmployeeUnavailable,
    MaxNightShifts,
    PinAssignment,
    PreferenceKind,
    Roster,
    Scenario,
    ShiftPreference,
    ShiftType,
    _Model,
)


class Unavailable(_Model):
    employee_id: str
    start_date: dt.date
    end_date: dt.date
    shift_type: ShiftType | None = None

    def blocks(self, date: dt.date, shift_type: ShiftType) -> bool:
        return self.start_date <= date <= self.end_date and self.shift_type in (None, shift_type)


class Pin(_Model):
    employee_id: str
    date: dt.date
    shift_type: ShiftType
    unit_id: str


class NightCap(_Model):
    employee_id: str
    max_per_week: int


class Wish(_Model):
    employee_id: str
    start_date: dt.date
    end_date: dt.date
    shift_type: ShiftType
    kind: PreferenceKind
    weight: int


class Resolved(_Model):
    """Confirmed requests with employee ids, ready for the solver."""

    unavailable: list[Unavailable] = []
    pins: list[Pin] = []
    night_caps: list[NightCap] = []
    wishes: list[Wish] = []


ResolveCode = Literal[
    "unknown_employee", "ambiguous_employee", "date_out_of_range",
    "unit_not_operating", "not_qualified",
]


class ResolveError(_Model):
    index: int
    code: ResolveCode
    message: str


RequestViolationCode = Literal["REQUEST_UNAVAILABLE", "REQUEST_PIN_MISSING", "REQUEST_MAX_NIGHTS"]


class RequestViolation(_Model):
    code: RequestViolationCode
    detail: str
    employee_id: str
    date: dt.date | None = None
    shift_type: ShiftType | None = None
    unit_id: str | None = None


def find_employee(scenario: Scenario, ref: str) -> list[Employee]:
    """Employees a reference can mean: exact id, else full name, else first name."""
    key = " ".join(ref.split()).casefold()
    for match in (
        lambda e: e.id.casefold() == key,
        lambda e: e.name.casefold() == key,
        lambda e: e.name.split()[0].casefold() == key,
    ):
        found = [e for e in scenario.employees if match(e)]
        if found:
            return found
    return []


def resolve(
    scenario: Scenario, constraints: list[ConstraintSpec]
) -> Resolved | list[ResolveError]:
    errors: list[ResolveError] = []
    out: dict[str, list] = {"unavailable": [], "pins": [], "night_caps": [], "wishes": []}
    first, last = scenario.dates[0], scenario.dates[-1]
    units = {unit.id: unit for unit in scenario.units}

    def error(index: int, code: ResolveCode, message: str) -> None:
        errors.append(ResolveError(index=index, code=code, message=message))

    for index, c in enumerate(constraints):
        matches = find_employee(scenario, c.employee_ref)
        if not matches:
            error(index, "unknown_employee", f"No employee named '{c.employee_ref}'")
            continue
        if len(matches) > 1:
            names = ", ".join(e.name for e in matches)
            error(index, "ambiguous_employee", f"'{c.employee_ref}' could be {names}; use the full name or employee ID")
            continue
        employee = matches[0]
        dates = (
            [c.date] if isinstance(c, PinAssignment)
            else [c.start_date, c.end_date] if not isinstance(c, MaxNightShifts) else []
        )
        if any(not first <= d <= last for d in dates):
            error(index, "date_out_of_range", f"Date is outside the roster period ({first} to {last})")
            continue

        if isinstance(c, EmployeeUnavailable):
            out["unavailable"].append(Unavailable(
                employee_id=employee.id, start_date=c.start_date, end_date=c.end_date,
                shift_type=c.shift_type,
            ))
        elif isinstance(c, PinAssignment):
            unit = units[c.unit_id]
            if c.shift_type not in unit.shift_types:
                error(index, "unit_not_operating", f"{c.unit_id} does not run a {c.shift_type} shift")
                continue
            if not any(seat.accepts(employee) for seat in unit.seats):
                error(index, "not_qualified", f"{employee.name} lacks the certification for any seat on {c.unit_id}")
                continue
            out["pins"].append(Pin(
                employee_id=employee.id, date=c.date, shift_type=c.shift_type, unit_id=c.unit_id,
            ))
        elif isinstance(c, MaxNightShifts):
            out["night_caps"].append(NightCap(employee_id=employee.id, max_per_week=c.max_per_week))
        elif isinstance(c, ShiftPreference):
            out["wishes"].append(Wish(
                employee_id=employee.id, start_date=c.start_date, end_date=c.end_date,
                shift_type=c.shift_type, kind=c.kind, weight=c.weight,
            ))
    return errors if errors else Resolved(**out)


def check_requests(
    scenario: Scenario, roster: Roster, requests: Resolved
) -> list[RequestViolation]:
    """Hard requests the roster breaks. Preferences are soft and never listed."""
    violations: list[RequestViolation] = []
    by_employee = defaultdict(list)
    for a in roster.assignments:
        by_employee[a.employee_id].append(a)

    for u in requests.unavailable:
        for a in by_employee[u.employee_id]:
            if u.blocks(a.date, a.shift_type):
                violations.append(RequestViolation(
                    code="REQUEST_UNAVAILABLE", employee_id=u.employee_id, date=a.date,
                    shift_type=a.shift_type, unit_id=a.unit_id,
                    detail="Scheduled during a confirmed unavailability",
                ))
    for p in requests.pins:
        if not any(
            a.date == p.date and a.shift_type == p.shift_type and a.unit_id == p.unit_id
            for a in by_employee[p.employee_id]
        ):
            violations.append(RequestViolation(
                code="REQUEST_PIN_MISSING", employee_id=p.employee_id, date=p.date,
                shift_type=p.shift_type, unit_id=p.unit_id, detail="Confirmed assignment is missing from the draft",
            ))
    for cap in requests.night_caps:
        nights: dict[int, set] = defaultdict(set)
        for a in by_employee[cap.employee_id]:
            if a.shift_type == ShiftType.NIGHT:
                nights[scenario.week_index(a.date)].add(a.date)
        for week, dates in sorted(nights.items()):
            if len(dates) > cap.max_per_week:
                violations.append(RequestViolation(
                    code="REQUEST_MAX_NIGHTS", employee_id=cap.employee_id,
                    detail=f"Week {week + 1}: {len(dates)} night shifts, above the cap of {cap.max_per_week}",
                ))
    return violations
