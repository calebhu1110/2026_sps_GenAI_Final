"""Hand-made rosters; deliberately independent of datagen and the solver."""

import datetime as dt
import subprocess
import sys

import pytest

from core.checker import ViolationCode, check
from core.models import (
    Assignment,
    Cert,
    Employee,
    Leave,
    LeaveStatus,
    Roster,
    Rules,
    Scenario,
    SeatRequirement,
    ShiftType,
    Station,
    Unit,
)

D1 = dt.date(2027, 1, 4)  # Monday
D2 = D1 + dt.timedelta(days=1)
DAY = ShiftType.DAY
NIGHT = ShiftType.NIGHT


def _employee(employee_id, home, *certs):
    return Employee(id=employee_id, name=employee_id, home_station=home, certs=list(certs))


def _scenario(**overrides) -> Scenario:
    fields = dict(
        seed=0,
        profile="baseline",
        start_date=D1,
        num_days=2,
        stations=[Station(id="A", name="A"), Station(id="B", name="B")],
        units=[
            Unit(
                id="ENG",
                name="Engine",
                station="A",
                shift_types=[DAY, NIGHT],
                seats=[
                    SeatRequirement(name="captain", accepted_certs=[Cert.CAPTAIN], count=1),
                    SeatRequirement(
                        name="firefighter", accepted_certs=[Cert.FIREFIGHTER], count=1
                    ),
                ],
            ),
            Unit(
                id="AMB",
                name="Ambulance",
                station="B",
                shift_types=[DAY],
                seats=[
                    SeatRequirement(name="medic", accepted_certs=[Cert.PARAMEDIC], count=1)
                ],
            ),
        ],
        employees=[
            _employee("c1", "A", Cert.CAPTAIN),
            _employee("c2", "A", Cert.CAPTAIN),
            _employee("c3", "A", Cert.CAPTAIN, Cert.PARAMEDIC),
            _employee("f1", "A", Cert.FIREFIGHTER),
            _employee("f2", "A", Cert.FIREFIGHTER),
            _employee("f3", "A", Cert.FIREFIGHTER),
            _employee("m1", "B", Cert.PARAMEDIC),
            _employee("m2", "A", Cert.PARAMEDIC),
        ],
    )
    fields.update(overrides)
    return Scenario(**fields)


def _a(employee_id, date, shift_type, unit_id, seat, cross_station=False):
    return Assignment(
        employee_id=employee_id,
        date=date,
        shift_type=shift_type,
        unit_id=unit_id,
        seat=seat,
        cross_station=cross_station,
    )


def _good() -> list[Assignment]:
    return [
        _a("c1", D1, DAY, "ENG", "captain"),
        _a("f1", D1, DAY, "ENG", "firefighter"),
        _a("c2", D1, NIGHT, "ENG", "captain"),
        _a("f2", D1, NIGHT, "ENG", "firefighter"),
        _a("c1", D2, DAY, "ENG", "captain"),
        _a("f1", D2, DAY, "ENG", "firefighter"),
        _a("c2", D2, NIGHT, "ENG", "captain"),
        _a("f2", D2, NIGHT, "ENG", "firefighter"),
        _a("m1", D1, DAY, "AMB", "medic"),
        _a("m1", D2, DAY, "AMB", "medic"),
    ]


def _replace(assignments, old, new):
    assert old in assignments
    return [new if a == old else a for a in assignments]


def _codes(result):
    return [violation.code for violation in result.violations]


def _leave(employee_id, start, end, status=LeaveStatus.APPROVED):
    return Leave(
        id="L1",
        employee_id=employee_id,
        start_date=start,
        end_date=end,
        status=status,
        reason="private",
    )


def test_good_roster_passes():
    result = check(_scenario(), Roster(assignments=_good()))
    assert result.ok
    assert result.violations == []
    assert result.review_flags == []


def test_understaffed():
    assignments = [a for a in _good() if a != _a("f1", D1, DAY, "ENG", "firefighter")]
    result = check(_scenario(), Roster(assignments=assignments))
    assert not result.ok
    assert _codes(result) == [ViolationCode.UNDERSTAFFED]
    violation = result.violations[0]
    assert (violation.unit_id, violation.seat, violation.date) == ("ENG", "firefighter", D1)
    assert (violation.actual, violation.limit) == (0, 1)


def test_empty_roster_reports_every_seat_understaffed():
    result = check(_scenario(), Roster())
    assert set(_codes(result)) == {ViolationCode.UNDERSTAFFED}
    assert len(result.violations) == len(_good())
    assert result.metrics.coverage == 0


def test_overstaffed():
    assignments = [*_good(), _a("f3", D1, DAY, "ENG", "firefighter")]
    result = check(_scenario(), Roster(assignments=assignments))
    assert _codes(result) == [ViolationCode.OVERSTAFFED]
    assert (result.violations[0].actual, result.violations[0].limit) == (2, 1)


def test_cert_mismatch():
    assignments = _replace(
        _good(),
        _a("f1", D1, DAY, "ENG", "firefighter"),
        _a("m2", D1, DAY, "ENG", "firefighter"),
    )
    result = check(_scenario(), Roster(assignments=assignments))
    assert _codes(result) == [ViolationCode.CERT_MISMATCH]
    assert result.violations[0].employee_id == "m2"
    assert result.metrics.qualification_violations == 1


def test_approved_leave_conflict():
    scenario = _scenario(leaves=[_leave("f1", D2, D2)])
    result = check(scenario, Roster(assignments=_good()))
    assert _codes(result) == [ViolationCode.LEAVE_CONFLICT]
    assert (result.violations[0].employee_id, result.violations[0].date) == ("f1", D2)


def test_pending_leave_is_not_a_violation():
    scenario = _scenario(leaves=[_leave("f1", D2, D2, LeaveStatus.PENDING)])
    assert check(scenario, Roster(assignments=_good())).ok


def test_violation_detail_does_not_leak_leave_reason():
    scenario = _scenario(leaves=[_leave("f1", D2, D2)])
    result = check(scenario, Roster(assignments=_good()))
    assert "private" not in result.model_dump_json()


def test_night_shift_running_into_leave_date_conflicts():
    scenario = _scenario(leaves=[_leave("f2", D2, D2)])
    assignments = _replace(
        _good(),
        _a("f2", D2, NIGHT, "ENG", "firefighter"),
        _a("f3", D2, NIGHT, "ENG", "firefighter"),
    )
    result = check(scenario, Roster(assignments=assignments))
    assert _codes(result) == [ViolationCode.LEAVE_CONFLICT]
    assert (result.violations[0].date, result.violations[0].shift_type) == (D1, NIGHT)


def _single_seat_scenario(num_days, shift_type, **overrides) -> Scenario:
    return _scenario(
        num_days=num_days,
        units=[
            Unit(
                id="ENG",
                name="Engine",
                station="A",
                shift_types=[shift_type],
                seats=[
                    SeatRequirement(name="captain", accepted_certs=[Cert.CAPTAIN], count=1)
                ],
            )
        ],
        **overrides,
    )


def _week_of_days(days_for_c1):
    return [
        _a("c1" if offset < days_for_c1 else "c2",
           D1 + dt.timedelta(days=offset), DAY, "ENG", "captain")
        for offset in range(7)
    ]


def test_exactly_sixty_weekly_hours_passes():
    result = check(_single_seat_scenario(7, DAY), Roster(assignments=_week_of_days(5)))
    assert result.ok


def test_seventy_two_weekly_hours_is_a_violation():
    result = check(_single_seat_scenario(7, DAY), Roster(assignments=_week_of_days(6)))
    assert _codes(result) == [ViolationCode.WEEKLY_HOURS_EXCEEDED]
    violation = result.violations[0]
    assert violation.employee_id == "c1"
    assert (violation.actual, violation.limit) == (72, 60)


def test_weekly_cap_comes_from_the_rules():
    scenario = _single_seat_scenario(7, DAY, rules=Rules(max_weekly_hours=48))
    result = check(scenario, Roster(assignments=_week_of_days(5)))
    assert _codes(result) == [ViolationCode.WEEKLY_HOURS_EXCEEDED]


def _two_weeks_of_nights(c1_offsets):
    return [
        _a("c1" if offset in c1_offsets else "c2",
           D1 + dt.timedelta(days=offset), NIGHT, "ENG", "captain")
        for offset in range(14)
    ]


def test_sunday_night_hours_count_in_the_week_it_starts():
    # c1 works Wed-Sun nights then Mon-Fri nights. Sunday's night runs into
    # week 2 but counts fully in week 1, so each week is exactly 60 hours.
    # c2 works the remaining nights; none of them is a violation.
    c1 = set(range(2, 7)) | set(range(7, 12))
    scenario = _single_seat_scenario(14, NIGHT)
    assert check(scenario, Roster(assignments=_two_weeks_of_nights(c1))).ok


def test_weeks_are_fixed_blocks_from_the_start_date():
    # Six nights in a row across the week boundary: 3 + 3, no week over 60.
    c1 = set(range(4, 10))
    scenario = _single_seat_scenario(14, NIGHT)
    result = check(scenario, Roster(assignments=_two_weeks_of_nights(c1)))
    assert ViolationCode.WEEKLY_HOURS_EXCEEDED not in _codes(result)


def test_exactly_twelve_hours_rest_passes():
    assert check(_scenario(rules=Rules(min_rest_hours=12)), Roster(assignments=_good())).ok


def test_rest_is_measured_from_actual_shift_times():
    result = check(_scenario(rules=Rules(min_rest_hours=13)), Roster(assignments=_good()))
    assert set(_codes(result)) == {ViolationCode.INSUFFICIENT_REST}


def test_night_then_next_day_shift_is_insufficient_rest():
    assignments = _replace(
        _replace(
            _good(),
            _a("c1", D2, DAY, "ENG", "captain"),
            _a("c2", D2, DAY, "ENG", "captain"),
        ),
        _a("c2", D2, NIGHT, "ENG", "captain"),
        _a("c1", D2, NIGHT, "ENG", "captain"),
    )
    result = check(_scenario(), Roster(assignments=assignments))
    assert _codes(result) == [ViolationCode.INSUFFICIENT_REST]
    violation = result.violations[0]
    assert violation.employee_id == "c2"
    assert (violation.actual, violation.limit) == (0, 12)


def test_day_then_same_day_night_is_insufficient_rest():
    assignments = _replace(
        _good(),
        _a("c2", D1, NIGHT, "ENG", "captain"),
        _a("c1", D1, NIGHT, "ENG", "captain"),
    )
    result = check(_scenario(), Roster(assignments=assignments))
    # c1: D1 day -> D1 night (0 h) and D1 night -> D2 day (0 h).
    assert _codes(result) == [
        ViolationCode.INSUFFICIENT_REST,
        ViolationCode.INSUFFICIENT_REST,
    ]


def test_double_booked_across_units():
    assignments = _replace(
        _replace(
            _good(),
            _a("c1", D1, DAY, "ENG", "captain"),
            _a("c3", D1, DAY, "ENG", "captain"),
        ),
        _a("m1", D1, DAY, "AMB", "medic"),
        _a("c3", D1, DAY, "AMB", "medic", cross_station=True),
    )
    result = check(_scenario(), Roster(assignments=assignments))
    assert _codes(result) == [ViolationCode.DOUBLE_BOOKED]
    assert result.violations[0].employee_id == "c3"
    assert result.metrics.scheduling_conflicts == 1


@pytest.mark.parametrize(
    "bad",
    [
        _a("ghost", D1, DAY, "ENG", "firefighter"),
        _a("f3", D1, DAY, "NOPE", "firefighter"),
        _a("f3", D1, DAY, "ENG", "no_such_seat"),
        _a("f3", D2 + dt.timedelta(days=1), DAY, "ENG", "firefighter"),
        _a("f3", D1 - dt.timedelta(days=1), DAY, "ENG", "firefighter"),
    ],
    ids=["employee", "unit", "seat", "date_after", "date_before"],
)
def test_unknown_reference(bad):
    result = check(_scenario(), Roster(assignments=[*_good(), bad]))
    assert _codes(result) == [ViolationCode.UNKNOWN_REFERENCE]


def test_unit_not_operating():
    extra = _a("m2", D1, NIGHT, "AMB", "medic", cross_station=True)
    result = check(_scenario(), Roster(assignments=[*_good(), extra]))
    assert _codes(result) == [ViolationCode.UNIT_NOT_OPERATING]
    assert result.violations[0].unit_id == "AMB"


def test_correctly_marked_cross_station_only_raises_a_review_flag():
    assignments = _replace(
        _good(),
        _a("m1", D1, DAY, "AMB", "medic"),
        _a("m2", D1, DAY, "AMB", "medic", cross_station=True),
    )
    result = check(_scenario(), Roster(assignments=assignments))
    assert result.ok
    assert len(result.review_flags) == 1
    flag = result.review_flags[0]
    assert (flag.employee_id, flag.home_station, flag.unit_station) == ("m2", "A", "B")
    assert result.metrics.cross_station_count == 1


def test_unmarked_cross_station_is_a_violation_and_still_flagged():
    assignments = _replace(
        _good(),
        _a("m1", D1, DAY, "AMB", "medic"),
        _a("m2", D1, DAY, "AMB", "medic", cross_station=False),
    )
    result = check(_scenario(), Roster(assignments=assignments))
    assert _codes(result) == [ViolationCode.CROSS_STATION_MISMATCH]
    assert len(result.review_flags) == 1


def test_falsely_marked_cross_station_is_a_violation():
    assignments = _replace(
        _good(),
        _a("m1", D1, DAY, "AMB", "medic"),
        _a("m1", D1, DAY, "AMB", "medic", cross_station=True),
    )
    result = check(_scenario(), Roster(assignments=assignments))
    assert _codes(result) == [ViolationCode.CROSS_STATION_MISMATCH]
    assert result.review_flags == []


def test_metrics_on_good_roster():
    metrics = check(_scenario(), Roster(assignments=_good())).metrics
    assert metrics.seats_required == 10
    assert metrics.seats_filled == 10
    assert metrics.coverage == 1
    assert metrics.qualification_violations == 0
    assert metrics.scheduling_conflicts == 0
    assert metrics.night_shifts["c2"] == 2
    assert metrics.night_shifts["c1"] == 0
    assert metrics.night_spread == 2
    assert metrics.weekend_spread == 0  # Monday and Tuesday only


def test_spread_by_station_compares_within_home_station():
    metrics = check(_scenario(), Roster(assignments=_good())).metrics
    # Station A: c2 and f2 work 2 nights, the others 0. Station B: only m1.
    assert metrics.night_spread_by_station == {"A": 2, "B": 0}
    # Station A: c3, f3 and m2 have no shifts at all.
    assert metrics.total_spread_by_station == {"A": 2, "B": 0}


def test_weekend_shifts_counted_by_start_date():
    # D1 + 5 is Saturday, + 6 is Sunday.
    metrics = check(
        _single_seat_scenario(7, DAY), Roster(assignments=_week_of_days(5))
    ).metrics
    assert metrics.weekend_shifts == {
        **{e: 0 for e in ("c1", "c3", "f1", "f2", "f3", "m1", "m2")},
        "c2": 2,
    }


def test_unqualified_person_does_not_count_toward_coverage():
    assignments = _replace(
        _good(),
        _a("f1", D1, DAY, "ENG", "firefighter"),
        _a("m2", D1, DAY, "ENG", "firefighter"),
    )
    metrics = check(_scenario(), Roster(assignments=assignments)).metrics
    assert metrics.seats_filled == 9
    assert metrics.coverage == pytest.approx(0.9)


def test_checker_does_not_depend_on_the_solver():
    code = (
        "import sys, core.checker; "
        "sys.exit(any(m.split('.')[0] == 'ortools' or m == 'core.solver' "
        "for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
