import datetime as dt

import pytest

from core.datagen import NUM_DAYS, WEEKLY_SHIFT_CAP, generate
from core.models import Cert, LeaveStatus, Scenario, Shift, ShiftType

PROFILES = ["baseline", "hard", "infeasible"]
SEEDS = range(5)


def _case(scenario: Scenario, kind: str):
    return next(case for case in scenario.hard_cases if case.kind == kind)


def _on_leave(scenario: Scenario, employee_id: str, date: dt.date) -> bool:
    return any(
        leave.employee_id == employee_id
        and leave.start_date <= date <= leave.end_date
        for leave in scenario.approved_leaves
    )


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("seed", SEEDS)
def test_same_seed_gives_identical_json(seed, profile):
    assert (
        generate(seed, profile).model_dump_json()
        == generate(seed, profile).model_dump_json()
    )


def test_different_seeds_differ():
    assert generate(0).model_dump_json() != generate(1).model_dump_json()


@pytest.mark.parametrize("profile", PROFILES)
def test_json_round_trip(profile):
    scenario = generate(0, profile)
    restored = Scenario.model_validate_json(scenario.model_dump_json())
    assert restored == scenario


@pytest.mark.parametrize("seed", SEEDS)
def test_scenario_shape(seed):
    scenario = generate(seed)
    assert len(scenario.employees) == 25
    assert [station.id for station in scenario.stations] == ["A", "B", "C"]
    assert scenario.num_days == NUM_DAYS
    assert scenario.start_date.weekday() == 0
    homes = [employee.home_station for employee in scenario.employees]
    assert (homes.count("A"), homes.count("B"), homes.count("C")) == (15, 6, 4)


@pytest.mark.parametrize("seed", SEEDS)
def test_cert_quotas(seed):
    employees = generate(seed).employees
    def holding(cert):
        return [e for e in employees if cert in e.certs]

    assert len(holding(Cert.PARAMEDIC)) == 5
    assert len(holding(Cert.EMT)) == 7  # 5 EMTs plus 2 firefighters with EMT
    assert len(holding(Cert.CAPTAIN)) == 5  # 4 captains plus the dual driver
    assert len(holding(Cert.DRIVER_OPERATOR)) == 4
    assert len(holding(Cert.FIREFIGHTER)) == 15
    dual = [e for e in holding(Cert.CAPTAIN) if Cert.DRIVER_OPERATOR in e.certs]
    assert len(dual) == 1


def test_only_station_c_ambulance_skips_nights():
    units = {unit.id: unit for unit in generate(0).units}
    assert ShiftType.NIGHT not in units["C-AMBULANCE"].shift_types
    assert ShiftType.NIGHT in units["A-ENGINE"].shift_types
    assert ShiftType.NIGHT in units["B-AMBULANCE"].shift_types


@pytest.mark.parametrize("profile", PROFILES)
def test_pending_leave_is_generated(profile):
    statuses = {leave.status for leave in generate(0, profile).leaves}
    assert statuses == {LeaveStatus.APPROVED, LeaveStatus.PENDING}


def test_leave_ids_are_unique():
    leaves = generate(0, "hard").leaves
    assert len({leave.id for leave in leaves}) == len(leaves)


def test_baseline_has_no_hard_cases():
    assert generate(0).hard_cases == []


@pytest.mark.parametrize("seed", SEEDS)
def test_conflicting_leave_case_is_in_the_data(seed):
    scenario = generate(seed, "hard")
    case = _case(scenario, "conflicting_leave")
    assert len(case.employee_ids) == 2
    employees = {e.id: e for e in scenario.employees}
    for employee_id in case.employee_ids:
        assert Cert.PARAMEDIC in employees[employee_id].certs
        assert _on_leave(scenario, employee_id, case.start_date)
        assert _on_leave(scenario, employee_id, case.end_date)


@pytest.mark.parametrize("seed", SEEDS)
def test_thin_week_case_is_in_the_data(seed):
    scenario = generate(seed, "hard")
    case = _case(scenario, "thin_coverage_week")
    assert len(set(case.employee_ids)) == 5
    days = (case.end_date - case.start_date).days + 1
    for employee_id in case.employee_ids:
        assert any(
            _on_leave(scenario, employee_id, case.start_date + dt.timedelta(days=d))
            for d in range(days)
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_rare_cert_case_really_needs_the_dual_driver(seed):
    scenario = generate(seed, "hard")
    case = _case(scenario, "rare_certification")
    employees = {e.id: e for e in scenario.employees}
    *away, dual = case.employee_ids
    assert {Cert.CAPTAIN, Cert.DRIVER_OPERATOR} <= set(employees[dual].certs)
    days = [
        case.start_date + dt.timedelta(days=d)
        for d in range((case.end_date - case.start_date).days + 1)
    ]
    for employee_id in away:
        assert all(_on_leave(scenario, employee_id, date) for date in days)

    # Captain seats that week exceed what the non-dual captains can legally work.
    others = [
        e for e in scenario.employees
        if Cert.CAPTAIN in e.certs and e.id not in case.employee_ids
    ]
    assert len(others) * WEEKLY_SHIFT_CAP < len(days) * len(ShiftType)


@pytest.mark.parametrize("seed", SEEDS)
def test_infeasible_case_removes_every_paramedic(seed):
    scenario = generate(seed, "infeasible")
    case = _case(scenario, "impossible_coverage")
    paramedics = [e.id for e in scenario.employees if Cert.PARAMEDIC in e.certs]
    assert sorted(case.employee_ids) == sorted(paramedics)
    assert all(_on_leave(scenario, e, case.start_date) for e in paramedics)


def test_leave_covers_night_shift_running_into_first_leave_date():
    scenario = generate(0, "infeasible")
    leave = next(
        leave for leave in scenario.approved_leaves
        if leave.employee_id == _case(scenario, "impossible_coverage").employee_ids[0]
        and leave.start_date == _case(scenario, "impossible_coverage").start_date
    )
    previous_night = Shift(
        date=leave.start_date - dt.timedelta(days=1), shift_type=ShiftType.NIGHT
    )
    previous_day = Shift(
        date=leave.start_date - dt.timedelta(days=1), shift_type=ShiftType.DAY
    )
    assert leave.overlaps_shift(previous_night)
    assert not leave.overlaps_shift(previous_day)
