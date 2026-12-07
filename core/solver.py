"""CP-SAT model that builds draft rosters from a Scenario.

Hard constraints are never relaxed: when no roster exists, `solve` returns no
roster at all, plus diagnostic gaps describing which seats cannot be filled.
"""

from __future__ import annotations

import datetime as dt
from itertools import combinations
from typing import Literal

from ortools.sat.python import cp_model

from core.constraints import Resolved
from core.models import (
    Assignment,
    Cert,
    Employee,
    PreferenceKind,
    Roster,
    Scenario,
    SeatRequirement,
    Shift,
    ShiftType,
    Unit,
    _Model,
)

# Objective weights. Avoiding cross-station work (which needs human approval)
# outranks fairness, which outranks individual preferences.
WEIGHT_CROSS_STATION = 100
WEIGHT_NIGHT_SPREAD = 10
WEIGHT_WEEKEND_SPREAD = 10
WEIGHT_TOTAL_SPREAD = 5
WEIGHT_PREFERENCE = 1

_SATURDAY = 5

SolveStatus = Literal["optimal", "feasible", "infeasible", "unknown"]


class Gap(_Model):
    """A seat that cannot be filled under the hard constraints."""

    date: dt.date
    shift_type: ShiftType
    unit_id: str
    seat: str
    accepted_certs: list[Cert]
    missing: int


class SolveStats(_Model):
    wall_time_s: float
    num_variables: int
    num_constraints: int


class SolveResult(_Model):
    status: SolveStatus
    roster: Roster | None = None
    gaps: list[Gap] = []
    objective: float | None = None
    stats: SolveStats


_SeatKey = tuple[dt.date, ShiftType, str, str]  # date, shift type, unit id, seat name
_VarKey = tuple[str, dt.date, ShiftType, str, str]  # employee id + seat key


class _Variables:
    """The decision variables, grouped the ways the constraints need them."""

    def __init__(self) -> None:
        self.x: dict[_VarKey, cp_model.IntVar] = {}
        self.by_seat: dict[_SeatKey, list[cp_model.IntVar]] = {}
        self.by_employee_shift: dict[tuple[str, Shift], list[cp_model.IntVar]] = {}


def _operating_seats(
    scenario: Scenario,
) -> list[tuple[dt.date, ShiftType, Unit, SeatRequirement]]:
    return [
        (date, shift_type, unit, seat)
        for date in scenario.dates
        for shift_type in ShiftType
        for unit in scenario.units
        if shift_type in unit.shift_types
        for seat in unit.seats
    ]


def _available(scenario: Scenario, employee: Employee, shift: Shift) -> bool:
    return not any(
        leave.employee_id == employee.id and leave.overlaps_shift(shift)
        for leave in scenario.approved_leaves
    )


def _create_variables(model: cp_model.CpModel, scenario: Scenario) -> _Variables:
    """Only qualified, available combinations get a variable at all."""
    variables = _Variables()
    for date, shift_type, unit, seat in _operating_seats(scenario):
        shift = Shift(date=date, shift_type=shift_type)
        seat_key = (date, shift_type, unit.id, seat.name)
        variables.by_seat[seat_key] = []
        for employee in scenario.employees:
            if not seat.accepts(employee) or not _available(scenario, employee, shift):
                continue
            var = model.new_bool_var(
                f"x_{employee.id}_{date}_{shift_type}_{unit.id}_{seat.name}"
            )
            variables.x[(employee.id, *seat_key)] = var
            variables.by_seat[seat_key].append(var)
            variables.by_employee_shift.setdefault((employee.id, shift), []).append(var)
    return variables


def _add_time_constraints(
    model: cp_model.CpModel, scenario: Scenario, variables: _Variables
) -> None:
    shifts = [
        Shift(date=date, shift_type=shift_type)
        for date in scenario.dates
        for shift_type in ShiftType
    ]
    restricted_pairs = [
        (a, b)
        for a, b in combinations(sorted(shifts, key=lambda s: s.start), 2)
        if a.rest_hours_until(b) < scenario.rules.min_rest_hours
    ]
    for employee in scenario.employees:
        worked = {
            shift: variables.by_employee_shift.get((employee.id, shift), [])
            for shift in shifts
        }
        for shift_vars in worked.values():
            if len(shift_vars) > 1:
                model.add_at_most_one(shift_vars)
        for earlier, later in restricted_pairs:
            pair_vars = [*worked[earlier], *worked[later]]
            if pair_vars:
                model.add_at_most_one(pair_vars)

        hours_by_week: dict[int, list] = {}
        for shift, shift_vars in worked.items():
            week = scenario.week_index(shift.date)
            hours_by_week.setdefault(week, []).extend(
                shift.hours * var for var in shift_vars
            )
        for terms in hours_by_week.values():
            if terms:
                model.add(sum(terms) <= scenario.rules.max_weekly_hours)


def _spread_var(
    model: cp_model.CpModel, name: str, counts: list, max_count: int
) -> cp_model.IntVar:
    """A variable equal to max(counts) - min(counts)."""
    upper = max_count
    high = model.new_int_var(0, upper, f"{name}_max")
    low = model.new_int_var(0, upper, f"{name}_min")
    model.add_max_equality(high, counts)
    model.add_min_equality(low, counts)
    spread = model.new_int_var(0, upper, f"{name}_spread")
    model.add(spread == high - low)
    return spread


def _add_objective(
    model: cp_model.CpModel, scenario: Scenario, variables: _Variables, extra_terms=()
) -> None:
    homes = {employee.id: employee.home_station for employee in scenario.employees}
    stations = {unit.id: unit.station for unit in scenario.units}
    cross_station = [
        var
        for (employee_id, _, _, unit_id, _), var in variables.x.items()
        if homes[employee_id] != stations[unit_id]
    ]

    # Fairness compares people within a home station. Across stations the gap is
    # structural (Station C has no night unit), and closing it would mean extra
    # cross-station work that needs human approval. A global max-min would also
    # stop rewarding balance elsewhere once one group sits at zero.
    groups: dict[tuple[str, str], dict[str, list]] = {}
    for (employee_id, shift), shift_vars in variables.by_employee_shift.items():
        kinds = ["total"]
        if shift.shift_type == ShiftType.NIGHT:
            kinds.append("night")
        if shift.date.weekday() >= _SATURDAY:
            kinds.append("weekend")
        for kind in kinds:
            group = groups.setdefault((kind, homes[employee_id]), {})
            group.setdefault(employee_id, []).extend(shift_vars)

    weights = {
        "total": WEIGHT_TOTAL_SPREAD,
        "night": WEIGHT_NIGHT_SPREAD,
        "weekend": WEIGHT_WEEKEND_SPREAD,
    }
    objective = WEIGHT_CROSS_STATION * sum(cross_station)
    for (kind, station), group in groups.items():
        counts = [sum(group_vars) for group_vars in group.values()]
        max_count = max(len(group_vars) for group_vars in group.values())
        objective += weights[kind] * _spread_var(
            model, f"{kind}_{station}", counts, max_count
        )

    for preference in scenario.preferences:
        shift = Shift(date=preference.date, shift_type=preference.shift_type)
        shift_vars = variables.by_employee_shift.get((preference.employee_id, shift), [])
        sign = 1 if preference.kind == PreferenceKind.AVOID else -1
        objective += sign * WEIGHT_PREFERENCE * preference.weight * sum(shift_vars)

    for term in extra_terms:
        objective += term
    model.minimize(objective)


def _add_requests(
    model: cp_model.CpModel, scenario: Scenario, variables: _Variables, requests: Resolved
) -> list:
    """Supervisor-confirmed requests. Unavailability, pins and night caps are
    hard; preferences come back as objective terms."""
    for (employee_id, date, shift_type, _unit, _seat), var in variables.x.items():
        if any(
            u.employee_id == employee_id and u.blocks(date, shift_type)
            for u in requests.unavailable
        ):
            model.add(var == 0)
    for pin in requests.pins:
        pin_vars = [
            var
            for (employee_id, date, shift_type, unit_id, _), var in variables.x.items()
            if (employee_id, date, shift_type, unit_id)
            == (pin.employee_id, pin.date, pin.shift_type, pin.unit_id)
        ]
        # No variable means the pin cannot be met (for example approved leave):
        # sum([]) == 1 makes the model infeasible instead of silently dropping it.
        model.add(sum(pin_vars) == 1)
    for cap in requests.night_caps:
        weeks: dict[int, list] = {}
        for (employee_id, shift), shift_vars in variables.by_employee_shift.items():
            if employee_id == cap.employee_id and shift.shift_type == ShiftType.NIGHT:
                weeks.setdefault(scenario.week_index(shift.date), []).extend(shift_vars)
        for week_vars in weeks.values():
            model.add(sum(week_vars) <= cap.max_per_week)
    terms = []
    for wish in requests.wishes:
        sign = 1 if wish.kind == PreferenceKind.AVOID else -1
        for (employee_id, shift), shift_vars in variables.by_employee_shift.items():
            if (
                employee_id == wish.employee_id
                and shift.shift_type == wish.shift_type
                and wish.start_date <= shift.date <= wish.end_date
            ):
                terms.append(sign * WEIGHT_PREFERENCE * wish.weight * sum(shift_vars))
    return terms


def _configured_solver(time_limit_s: float, seed: int) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    # A deterministic budget and one worker make the same input give the same
    # roster; a wall-clock limit would not.
    solver.parameters.max_deterministic_time = time_limit_s
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    return solver


def _extract_roster(
    scenario: Scenario, variables: _Variables, solver: cp_model.CpSolver
) -> Roster:
    homes = {employee.id: employee.home_station for employee in scenario.employees}
    stations = {unit.id: unit.station for unit in scenario.units}
    assignments = [
        Assignment(
            employee_id=employee_id,
            date=date,
            shift_type=shift_type,
            unit_id=unit_id,
            seat=seat,
            cross_station=homes[employee_id] != stations[unit_id],
        )
        for (employee_id, date, shift_type, unit_id, seat), var in variables.x.items()
        if solver.value(var)
    ]
    order = {shift_type: index for index, shift_type in enumerate(ShiftType)}
    assignments.sort(
        key=lambda a: (a.date, order[a.shift_type], a.unit_id, a.seat, a.employee_id)
    )
    return Roster(assignments=assignments)


def _diagnose_gaps(scenario: Scenario, time_limit_s: float, seed: int) -> list[Gap]:
    """Find the fewest unfillable seats. The result only describes the problem;
    it is never turned into a roster.
    """
    model = cp_model.CpModel()
    variables = _create_variables(model, scenario)
    _add_time_constraints(model, scenario, variables)

    slacks = []
    for date, shift_type, unit, seat in _operating_seats(scenario):
        key = (date, shift_type, unit.id, seat.name)
        slack = model.new_int_var(0, seat.count, f"gap_{date}_{shift_type}_{unit.id}_{seat.name}")
        model.add(sum(variables.by_seat[key]) + slack == seat.count)
        slacks.append(((date, shift_type, unit, seat), slack))
    model.minimize(sum(slack for _, slack in slacks))

    solver = _configured_solver(time_limit_s, seed)
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return []
    return [
        Gap(
            date=date,
            shift_type=shift_type,
            unit_id=unit.id,
            seat=seat.name,
            accepted_certs=seat.accepted_certs,
            missing=solver.value(slack),
        )
        for (date, shift_type, unit, seat), slack in slacks
        if solver.value(slack) > 0
    ]


def solve(
    scenario: Scenario,
    time_limit_s: float = 30,
    seed: int = 0,
    requests: Resolved | None = None,
) -> SolveResult:
    """Build a draft roster, or report why none exists.

    `time_limit_s` is CP-SAT's deterministic time, which approximates seconds
    but does not vary with machine load. `requests` are supervisor-confirmed
    constraints (see core.constraints); hard ones are never relaxed.
    """
    model = cp_model.CpModel()
    variables = _create_variables(model, scenario)
    for date, shift_type, unit, seat in _operating_seats(scenario):
        seat_vars = variables.by_seat[(date, shift_type, unit.id, seat.name)]
        model.add(sum(seat_vars) == seat.count)
    _add_time_constraints(model, scenario, variables)
    extra_terms = _add_requests(model, scenario, variables, requests) if requests else []
    _add_objective(model, scenario, variables, extra_terms)

    solver = _configured_solver(time_limit_s, seed)
    status = solver.solve(model)
    stats = SolveStats(
        wall_time_s=solver.wall_time,
        num_variables=len(model.proto.variables),
        num_constraints=len(model.proto.constraints),
    )

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return SolveResult(
            status="optimal" if status == cp_model.OPTIMAL else "feasible",
            roster=_extract_roster(scenario, variables, solver),
            objective=solver.objective_value,
            stats=stats,
        )
    if status == cp_model.INFEASIBLE:
        # Gap diagnosis ignores requests, so with requests it would mislead.
        gaps = [] if requests else _diagnose_gaps(scenario, time_limit_s, seed)
        return SolveResult(status="infeasible", gaps=gaps, stats=stats)
    return SolveResult(status="unknown", stats=stats)
