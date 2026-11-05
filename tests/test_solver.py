import datetime as dt
from functools import lru_cache

import pytest

import core.solver as solver_module
from core.checker import check
from core.datagen import generate
from core.models import (
    Cert,
    Employee,
    Leave,
    LeaveStatus,
    Rules,
    Scenario,
    SeatRequirement,
    ShiftType,
    Station,
    Unit,
)
from core.solver import solve

SEEDS = range(5)
TIME_LIMIT_S = 5
# Measured on seeds 0-4: every within-station night spread is at most 1. Without
# the per-station objective it reached 7, so 2 leaves a margin but catches that.
MAX_NIGHT_SPREAD_WITHIN_STATION = 2

D1 = dt.date(2027, 1, 4)  # Monday


@lru_cache(maxsize=None)
def _solved(seed: int, profile: str):
    scenario = generate(seed, profile)
    return scenario, solve(scenario, time_limit_s=TIME_LIMIT_S)


def _single_seat(num_days, employees, shift_type=ShiftType.DAY, **overrides) -> Scenario:
    """One unit at Station B with one captain seat."""
    fields = dict(
        seed=0,
        profile="baseline",
        start_date=D1,
        num_days=num_days,
        stations=[Station(id="A", name="A"), Station(id="B", name="B")],
        units=[
            Unit(
                id="U",
                name="U",
                station="B",
                shift_types=[shift_type],
                seats=[
                    SeatRequirement(name="captain", accepted_certs=[Cert.CAPTAIN], count=1)
                ],
            )
        ],
        employees=employees,
    )
    fields.update(overrides)
    return Scenario(**fields)


def _captain(employee_id, home="B"):
    return Employee(
        id=employee_id, name=employee_id, home_station=home, certs=[Cert.CAPTAIN]
    )


@pytest.mark.parametrize("profile", ["baseline", "hard"])
@pytest.mark.parametrize("seed", SEEDS)
def test_solver_output_always_passes_the_checker(seed, profile):
    scenario, result = _solved(seed, profile)
    assert result.status in ("optimal", "feasible")
    assert result.roster is not None
    assert result.roster.status == "draft"
    checked = check(scenario, result.roster)
    assert checked.violations == []
    assert checked.ok
    assert checked.metrics.coverage == 1


@pytest.mark.parametrize("seed", SEEDS)
def test_infeasible_scenario_gives_no_roster_and_exact_gaps(seed):
    scenario, result = _solved(seed, "infeasible")
    assert result.status == "infeasible"
    assert result.roster is None

    date = scenario.hard_cases[0].start_date
    before = date - dt.timedelta(days=1)
    # The night before also runs into the leave date, so it has no paramedic.
    assert {(g.date, g.shift_type, g.unit_id, g.seat) for g in result.gaps} == {
        (before, ShiftType.NIGHT, "B-AMBULANCE", "paramedic"),
        (date, ShiftType.DAY, "B-AMBULANCE", "paramedic"),
        (date, ShiftType.DAY, "C-AMBULANCE", "paramedic"),
        (date, ShiftType.NIGHT, "B-AMBULANCE", "paramedic"),
    }
    assert all(gap.accepted_certs == [Cert.PARAMEDIC] for gap in result.gaps)
    assert all(gap.missing == 1 for gap in result.gaps)


@pytest.mark.parametrize("profile", ["baseline", "hard"])
@pytest.mark.parametrize("seed", SEEDS)
def test_nights_are_balanced_within_each_home_station(seed, profile):
    scenario, result = _solved(seed, profile)
    spreads = check(scenario, result.roster).metrics.night_spread_by_station
    assert max(spreads.values()) <= MAX_NIGHT_SPREAD_WITHIN_STATION


def test_night_fairness_term_changes_the_roster(monkeypatch):
    scenario, result = _solved(0, "baseline")
    with_term = check(scenario, result.roster).metrics.night_spread_by_station["A"]
    monkeypatch.setattr(solver_module, "WEIGHT_NIGHT_SPREAD", 0)
    without = solve(scenario, time_limit_s=TIME_LIMIT_S)
    without_term = check(scenario, without.roster).metrics.night_spread_by_station["A"]
    assert with_term < without_term


@pytest.mark.parametrize("seed", SEEDS)
def test_dual_driver_covers_captain_seats_in_the_rare_cert_week(seed):
    scenario, result = _solved(seed, "hard")
    case = next(c for c in scenario.hard_cases if c.kind == "rare_certification")
    dual = case.employee_ids[-1]
    assert any(
        a.employee_id == dual
        and a.seat == "captain"
        and case.start_date <= a.date <= case.end_date
        for a in result.roster.assignments
    )


def test_same_input_gives_the_same_roster():
    scenario = generate(0, "hard")
    first = solve(scenario, time_limit_s=2)
    second = solve(scenario, time_limit_s=2)
    assert first.roster.model_dump_json() == second.roster.model_dump_json()


@pytest.mark.parametrize("seed", SEEDS)
def test_baseline_needs_no_cross_station_work(seed):
    scenario, result = _solved(seed, "baseline")
    assert check(scenario, result.roster).metrics.cross_station_count == 0


def test_home_station_employee_is_preferred():
    scenario = _single_seat(2, [_captain("home", "B"), _captain("away", "A")])
    result = solve(scenario, time_limit_s=TIME_LIMIT_S)
    assert {a.employee_id for a in result.roster.assignments} == {"home"}
    assert not any(a.cross_station for a in result.roster.assignments)


def test_forced_cross_station_is_marked_and_flagged():
    scenario = _single_seat(1, [_captain("away", "A")])
    result = solve(scenario, time_limit_s=TIME_LIMIT_S)
    assert [a.cross_station for a in result.roster.assignments] == [True]
    checked = check(scenario, result.roster)
    assert checked.ok
    assert [flag.employee_id for flag in checked.review_flags] == ["away"]


def _leave(status):
    return Leave(
        id="L1",
        employee_id="only",
        start_date=D1,
        end_date=D1,
        status=status,
        reason="private",
    )


def test_pending_leave_does_not_block_scheduling():
    scenario = _single_seat(
        1, [_captain("only")], leaves=[_leave(LeaveStatus.PENDING)]
    )
    assert solve(scenario, time_limit_s=TIME_LIMIT_S).roster is not None


def test_approved_leave_blocks_scheduling():
    scenario = _single_seat(
        1, [_captain("only")], leaves=[_leave(LeaveStatus.APPROVED)]
    )
    result = solve(scenario, time_limit_s=TIME_LIMIT_S)
    assert result.status == "infeasible"
    assert result.roster is None
    assert [gap.date for gap in result.gaps] == [D1]


def test_weekly_cap_comes_from_the_rules():
    one_person = [_captain("only")]
    assert solve(_single_seat(5, one_person)).status == "optimal"
    assert solve(_single_seat(6, one_person)).status == "infeasible"
    relaxed = _single_seat(6, one_person, rules=Rules(max_weekly_hours=72))
    assert solve(relaxed).status == "optimal"


def test_min_rest_comes_from_the_rules():
    # Back-to-back day shifts have exactly 12 hours between them.
    one_person = [_captain("only")]
    assert solve(_single_seat(2, one_person)).status == "optimal"
    stricter = _single_seat(2, one_person, rules=Rules(min_rest_hours=13))
    assert solve(stricter).status == "infeasible"


def test_exhausted_budget_returns_no_roster():
    result = solve(generate(0, "hard"), time_limit_s=0.0001)
    assert result.status == "unknown"
    assert result.roster is None
