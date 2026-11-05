"""Deterministic validation of a roster against every hard constraint.

Pure Python on purpose: it shares no scheduling logic with the solver, so it can
catch solver bugs. Explanations later draw their facts from this output, so
nothing here may include private fields such as leave reasons.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from enum import StrEnum
from typing import Literal

from core.models import (
    Assignment,
    Roster,
    Scenario,
    SeatRequirement,
    Shift,
    ShiftType,
    Unit,
    _Model,
)

_SATURDAY = 5


class ViolationCode(StrEnum):
    UNDERSTAFFED = "UNDERSTAFFED"
    OVERSTAFFED = "OVERSTAFFED"
    CERT_MISMATCH = "CERT_MISMATCH"
    LEAVE_CONFLICT = "LEAVE_CONFLICT"
    WEEKLY_HOURS_EXCEEDED = "WEEKLY_HOURS_EXCEEDED"
    INSUFFICIENT_REST = "INSUFFICIENT_REST"
    DOUBLE_BOOKED = "DOUBLE_BOOKED"
    UNKNOWN_REFERENCE = "UNKNOWN_REFERENCE"
    UNIT_NOT_OPERATING = "UNIT_NOT_OPERATING"
    CROSS_STATION_MISMATCH = "CROSS_STATION_MISMATCH"


class Violation(_Model):
    code: ViolationCode
    detail: str
    employee_id: str | None = None
    date: dt.date | None = None
    shift_type: ShiftType | None = None
    unit_id: str | None = None
    seat: str | None = None
    actual: float | None = None
    limit: float | None = None


class ReviewFlag(_Model):
    """Something a human must approve. It is not a rule violation."""

    kind: Literal["cross_station"] = "cross_station"
    employee_id: str
    date: dt.date
    shift_type: ShiftType
    unit_id: str
    home_station: str
    unit_station: str


class Metrics(_Model):
    seats_required: int
    seats_filled: int
    coverage: float
    qualification_violations: int
    scheduling_conflicts: int
    cross_station_count: int
    total_shifts: dict[str, int]
    night_shifts: dict[str, int]
    weekend_shifts: dict[str, int]
    total_spread: int
    night_spread: int
    weekend_spread: int
    total_spread_by_station: dict[str, int]
    night_spread_by_station: dict[str, int]
    weekend_spread_by_station: dict[str, int]


class CheckResult(_Model):
    ok: bool
    violations: list[Violation]
    review_flags: list[ReviewFlag]
    metrics: Metrics


def _seat_lookup(scenario: Scenario) -> dict[tuple[str, str], SeatRequirement]:
    return {
        (unit.id, seat.name): seat for unit in scenario.units for seat in unit.seats
    }


def _reference_violation(
    scenario: Scenario,
    assignment: Assignment,
    seats: dict[tuple[str, str], SeatRequirement],
) -> Violation | None:
    employee_ids = {employee.id for employee in scenario.employees}
    unit_ids = {unit.id for unit in scenario.units}
    if assignment.employee_id not in employee_ids:
        problem = f"unknown employee {assignment.employee_id}"
    elif assignment.unit_id not in unit_ids:
        problem = f"unknown unit {assignment.unit_id}"
    elif (assignment.unit_id, assignment.seat) not in seats:
        problem = f"unknown seat {assignment.seat} on {assignment.unit_id}"
    elif assignment.date not in scenario.dates:
        problem = f"date {assignment.date} is outside the roster period"
    else:
        return None
    return Violation(
        code=ViolationCode.UNKNOWN_REFERENCE,
        detail=problem,
        employee_id=assignment.employee_id,
        date=assignment.date,
        shift_type=assignment.shift_type,
        unit_id=assignment.unit_id,
        seat=assignment.seat,
    )


def _check_seats(
    scenario: Scenario, assignments: list[Assignment]
) -> tuple[list[Violation], int, int]:
    """Compare seat occupancy with demand. Returns (violations, required, filled)."""
    employees = {employee.id: employee for employee in scenario.employees}
    occupants: dict[tuple[dt.date, ShiftType, str, str], set[str]] = defaultdict(set)
    for a in assignments:
        occupants[(a.date, a.shift_type, a.unit_id, a.seat)].add(a.employee_id)

    violations: list[Violation] = []
    required = filled = 0
    for date in scenario.dates:
        for shift_type in ShiftType:
            for unit in scenario.units:
                if shift_type not in unit.shift_types:
                    continue
                for seat in unit.seats:
                    people = occupants[(date, shift_type, unit.id, seat.name)]
                    qualified = sum(seat.accepts(employees[p]) for p in people)
                    required += seat.count
                    filled += min(qualified, seat.count)
                    if len(people) == seat.count:
                        continue
                    code = (
                        ViolationCode.UNDERSTAFFED
                        if len(people) < seat.count
                        else ViolationCode.OVERSTAFFED
                    )
                    violations.append(
                        Violation(
                            code=code,
                            detail=(
                                f"{unit.id} {seat.name} has {len(people)} of "
                                f"{seat.count} seats assigned"
                            ),
                            date=date,
                            shift_type=shift_type,
                            unit_id=unit.id,
                            seat=seat.name,
                            actual=len(people),
                            limit=seat.count,
                        )
                    )
    return violations, required, filled


def _check_assignment(
    scenario: Scenario,
    a: Assignment,
    units: dict[str, Unit],
    seats: dict[tuple[str, str], SeatRequirement],
) -> tuple[list[Violation], ReviewFlag | None]:
    """Rules that can be judged from one assignment on its own."""
    employee = next(e for e in scenario.employees if e.id == a.employee_id)
    unit = units[a.unit_id]
    seat = seats[(a.unit_id, a.seat)]
    violations: list[Violation] = []

    def add(code: ViolationCode, detail: str) -> None:
        violations.append(
            Violation(
                code=code,
                detail=detail,
                employee_id=a.employee_id,
                date=a.date,
                shift_type=a.shift_type,
                unit_id=a.unit_id,
                seat=a.seat,
            )
        )

    if a.shift_type not in unit.shift_types:
        add(ViolationCode.UNIT_NOT_OPERATING, f"{unit.id} has no {a.shift_type} shift")
    if not seat.accepts(employee):
        add(
            ViolationCode.CERT_MISMATCH,
            f"{a.employee_id} holds none of "
            f"{[cert.value for cert in seat.accepted_certs]} for seat {a.seat}",
        )
    for leave in scenario.approved_leaves:
        if leave.employee_id == a.employee_id and leave.overlaps_shift(a.shift):
            add(
                ViolationCode.LEAVE_CONFLICT,
                f"{a.employee_id} is assigned during approved leave {leave.id}",
            )
            break

    is_cross_station = employee.home_station != unit.station
    if a.cross_station != is_cross_station:
        add(
            ViolationCode.CROSS_STATION_MISMATCH,
            f"cross_station is {a.cross_station} but {a.employee_id} is based at "
            f"{employee.home_station} and {unit.id} is at {unit.station}",
        )
    flag = None
    if is_cross_station:
        flag = ReviewFlag(
            employee_id=a.employee_id,
            date=a.date,
            shift_type=a.shift_type,
            unit_id=a.unit_id,
            home_station=employee.home_station,
            unit_station=unit.station,
        )
    return violations, flag


def _check_employee_time(
    scenario: Scenario, employee_id: str, assignments: list[Assignment]
) -> list[Violation]:
    """Double booking, minimum rest and weekly hours for one employee."""
    violations: list[Violation] = []
    by_shift: dict[Shift, list[Assignment]] = defaultdict(list)
    for a in assignments:
        by_shift[a.shift].append(a)

    for shift, booked in by_shift.items():
        if len(booked) > 1:
            violations.append(
                Violation(
                    code=ViolationCode.DOUBLE_BOOKED,
                    detail=(
                        f"{employee_id} has {len(booked)} assignments in one shift: "
                        f"{[f'{a.unit_id}/{a.seat}' for a in booked]}"
                    ),
                    employee_id=employee_id,
                    date=shift.date,
                    shift_type=shift.shift_type,
                    actual=len(booked),
                    limit=1,
                )
            )

    shifts = sorted(by_shift, key=lambda shift: shift.start)
    min_rest = scenario.rules.min_rest_hours
    for earlier, later in zip(shifts, shifts[1:]):
        rest = earlier.rest_hours_until(later)
        if rest < min_rest:
            violations.append(
                Violation(
                    code=ViolationCode.INSUFFICIENT_REST,
                    detail=(
                        f"{employee_id} rests {rest:g} h between {earlier.date} "
                        f"{earlier.shift_type} and {later.date} {later.shift_type}"
                    ),
                    employee_id=employee_id,
                    date=later.date,
                    shift_type=later.shift_type,
                    actual=rest,
                    limit=min_rest,
                )
            )

    weekly_hours: dict[int, int] = defaultdict(int)
    for shift in shifts:
        weekly_hours[scenario.week_index(shift.date)] += shift.hours
    cap = scenario.rules.max_weekly_hours
    for week, hours in sorted(weekly_hours.items()):
        if hours > cap:
            week_start = scenario.start_date + dt.timedelta(days=7 * week)
            violations.append(
                Violation(
                    code=ViolationCode.WEEKLY_HOURS_EXCEEDED,
                    detail=(
                        f"{employee_id} works {hours} h in the week starting "
                        f"{week_start}; the limit is {cap} h"
                    ),
                    employee_id=employee_id,
                    date=week_start,
                    actual=hours,
                    limit=cap,
                )
            )
    return violations


def _spread(counts: dict[str, int]) -> int:
    return max(counts.values()) - min(counts.values()) if counts else 0


def _spread_by_station(scenario: Scenario, counts: dict[str, int]) -> dict[str, int]:
    return {
        station.id: _spread(
            {e.id: counts[e.id] for e in scenario.employees
             if e.home_station == station.id}
        )
        for station in scenario.stations
    }


def check(scenario: Scenario, roster: Roster) -> CheckResult:
    """Validate a roster. `ok` depends only on violations, never on review flags."""
    seats = _seat_lookup(scenario)
    units = {unit.id: unit for unit in scenario.units}

    violations: list[Violation] = []
    review_flags: list[ReviewFlag] = []
    known: list[Assignment] = []
    for a in roster.assignments:
        reference_problem = _reference_violation(scenario, a, seats)
        if reference_problem:
            violations.append(reference_problem)
        else:
            known.append(a)

    operating = [a for a in known if a.shift_type in units[a.unit_id].shift_types]
    seat_violations, required, filled = _check_seats(scenario, operating)
    violations.extend(seat_violations)

    for a in known:
        found, flag = _check_assignment(scenario, a, units, seats)
        violations.extend(found)
        if flag:
            review_flags.append(flag)

    by_employee: dict[str, list[Assignment]] = defaultdict(list)
    for a in known:
        by_employee[a.employee_id].append(a)
    for employee in scenario.employees:
        violations.extend(
            _check_employee_time(scenario, employee.id, by_employee[employee.id])
        )

    total = {employee.id: 0 for employee in scenario.employees}
    nights = dict(total)
    weekends = dict(total)
    for employee_id, assignments in by_employee.items():
        for shift in {a.shift for a in assignments}:
            total[employee_id] += 1
            nights[employee_id] += shift.shift_type == ShiftType.NIGHT
            weekends[employee_id] += shift.date.weekday() >= _SATURDAY

    conflicts = {
        ViolationCode.DOUBLE_BOOKED,
        ViolationCode.INSUFFICIENT_REST,
        ViolationCode.LEAVE_CONFLICT,
    }
    return CheckResult(
        ok=not violations,
        violations=violations,
        review_flags=review_flags,
        metrics=Metrics(
            seats_required=required,
            seats_filled=filled,
            coverage=filled / required if required else 1.0,
            qualification_violations=sum(
                v.code == ViolationCode.CERT_MISMATCH for v in violations
            ),
            scheduling_conflicts=sum(v.code in conflicts for v in violations),
            cross_station_count=len(review_flags),
            total_shifts=total,
            night_shifts=nights,
            weekend_shifts=weekends,
            total_spread=_spread(total),
            night_spread=_spread(nights),
            weekend_spread=_spread(weekends),
            total_spread_by_station=_spread_by_station(scenario, total),
            night_spread_by_station=_spread_by_station(scenario, nights),
            weekend_spread_by_station=_spread_by_station(scenario, weekends),
        ),
    )
