import datetime as dt

import pytest
from pydantic import TypeAdapter

from core.checker import check
from core.constraints import (
    NightCap,
    Pin,
    Resolved,
    Unavailable,
    check_requests,
    find_employee,
    resolve,
)
from core.datagen import generate
from core.models import Assignment, ConstraintSpec, Roster
from core.solver import solve

SPECS = TypeAdapter(list[ConstraintSpec])
SCENARIO = generate(0)
D = dt.date


def specs(*items):
    return SPECS.validate_python(list(items))


def pin(ref="Kai Hale", date="2027-01-08", shift="night", unit="B-AMBULANCE"):
    return {"type": "pin_assignment", "employee_ref": ref, "date": date,
            "shift_type": shift, "unit_id": unit}


# --- Resolution -------------------------------------------------------------------


@pytest.mark.parametrize("ref", ["Kai Hale", "kai  hale", "E04", "e04", "Kai"])
def test_refs_resolve_by_id_name_or_unique_first_name(ref):
    assert [e.id for e in find_employee(SCENARIO, ref)] == ["E04"]


def test_ambiguous_first_name_is_an_error_not_a_guess():
    # Give a second employee the first name "Kai"; "Kai" alone is then ambiguous.
    other = SCENARIO.employees[0].model_copy(update={"name": "Kai Thorne"})
    scenario = SCENARIO.model_copy(update={"employees": [other, *SCENARIO.employees[1:]]})
    errors = resolve(scenario, specs(pin(ref="Kai")))
    assert errors[0].code == "ambiguous_employee" and "Kai Hale" in errors[0].message
    assert isinstance(resolve(scenario, specs(pin(ref="Kai Hale"))), Resolved)


@pytest.mark.parametrize(
    "spec,code",
    [
        (pin(ref="Nobody Here"), "unknown_employee"),
        (pin(date="2027-03-01"), "date_out_of_range"),
        (pin(unit="C-AMBULANCE", shift="night"), "unit_not_operating"),
        (pin(unit="A-ENGINE", shift="day"), "not_qualified"),  # Kai Hale is an EMT
        ({"type": "employee_unavailable", "employee_ref": "E04", "start_date": "2026-12-30",
          "end_date": "2027-01-05", "shift_type": None}, "date_out_of_range"),
    ],
)
def test_resolution_errors(spec, code):
    errors = resolve(SCENARIO, specs(spec))
    assert [e.code for e in errors] == [code] and errors[0].message


def test_all_four_types_resolve():
    resolved = resolve(SCENARIO, specs(
        pin(),
        {"type": "employee_unavailable", "employee_ref": "Casey Pike", "start_date": "2027-01-08",
         "end_date": "2027-01-10", "shift_type": None},
        {"type": "max_night_shifts", "employee_ref": "E03", "max_per_week": 1},
        {"type": "shift_preference", "employee_ref": "Xen Thorne", "start_date": "2027-01-11",
         "end_date": "2027-01-14", "shift_type": "night", "kind": "avoid", "weight": 3},
    ))
    assert isinstance(resolved, Resolved)
    assert ([p.employee_id for p in resolved.pins], [u.employee_id for u in resolved.unavailable],
            [c.employee_id for c in resolved.night_caps], [w.employee_id for w in resolved.wishes]) \
        == (["E04"], ["E02"], ["E03"], ["E01"])


# --- check_requests (independent of the solver) ------------------------------------


def a(emp, date, shift, unit="B-AMBULANCE", seat="paramedic"):
    return Assignment(employee_id=emp, date=D(*date), shift_type=shift, unit_id=unit, seat=seat)


def test_check_requests_catches_each_hard_violation():
    roster = Roster(assignments=[
        a("E02", (2027, 1, 9), "day", "A-ENGINE", "captain"),
        a("E03", (2027, 1, 4), "night"), a("E03", (2027, 1, 6), "night"),
    ])
    requests = Resolved(
        unavailable=[Unavailable(employee_id="E02", start_date=D(2027, 1, 8), end_date=D(2027, 1, 10))],
        pins=[Pin(employee_id="E04", date=D(2027, 1, 8), shift_type="night", unit_id="B-AMBULANCE")],
        night_caps=[NightCap(employee_id="E03", max_per_week=1)],
    )
    codes = [v.code for v in check_requests(SCENARIO, roster, requests)]
    assert codes == ["REQUEST_UNAVAILABLE", "REQUEST_PIN_MISSING", "REQUEST_MAX_NIGHTS"]


def test_unavailable_with_shift_type_blocks_only_that_shift():
    u = Unavailable(employee_id="E02", start_date=D(2027, 1, 8), end_date=D(2027, 1, 8),
                    shift_type="night")
    assert u.blocks(D(2027, 1, 8), "night") and not u.blocks(D(2027, 1, 8), "day")
    assert not u.blocks(D(2027, 1, 9), "night")


def test_night_cap_counts_per_roster_week():
    roster = Roster(assignments=[a("E03", (2027, 1, 10), "night"), a("E03", (2027, 1, 11), "night")])
    caps = Resolved(night_caps=[NightCap(employee_id="E03", max_per_week=1)])
    assert check_requests(SCENARIO, roster, caps) == []  # Jan 10 is week 1, Jan 11 week 2


# --- Solver honours confirmed requests -----------------------------------------------


@pytest.fixture(scope="module")
def solved_with_requests():
    resolved = resolve(SCENARIO, specs(
        pin(),
        {"type": "employee_unavailable", "employee_ref": "Casey Pike", "start_date": "2027-01-08",
         "end_date": "2027-01-10", "shift_type": None},
        {"type": "max_night_shifts", "employee_ref": "Val Keane", "max_per_week": 1},
        {"type": "shift_preference", "employee_ref": "Xen Thorne", "start_date": "2027-01-11",
         "end_date": "2027-01-14", "shift_type": "night", "kind": "avoid", "weight": 3},
    ))
    return resolved, solve(SCENARIO, time_limit_s=10, requests=resolved)


def test_solver_output_passes_checker_and_request_check(solved_with_requests):
    resolved, result = solved_with_requests
    assert result.status in ("optimal", "feasible")
    assert check(SCENARIO, result.roster).ok
    assert check_requests(SCENARIO, result.roster, resolved) == []


def test_solver_places_the_pin_and_respects_unavailability(solved_with_requests):
    _, result = solved_with_requests
    rows = result.roster.assignments
    assert any(x.employee_id == "E04" and x.date == D(2027, 1, 8) and x.shift_type == "night"
               and x.unit_id == "B-AMBULANCE" for x in rows)
    assert not any(x.employee_id == "E02" and D(2027, 1, 8) <= x.date <= D(2027, 1, 10)
                   for x in rows)


def test_impossible_pin_is_infeasible_not_dropped():
    leave = SCENARIO.approved_leaves[0]
    employee = next(e for e in SCENARIO.employees if e.id == leave.employee_id)
    unit = next(u for u in SCENARIO.units
                if any(s.accepts(employee) for s in u.seats) and "day" in u.shift_types)
    requests = Resolved(pins=[Pin(employee_id=employee.id, date=leave.start_date,
                                  shift_type="day", unit_id=unit.id)])
    result = solve(SCENARIO, time_limit_s=5, requests=requests)
    assert result.status == "infeasible" and result.roster is None and result.gaps == []
