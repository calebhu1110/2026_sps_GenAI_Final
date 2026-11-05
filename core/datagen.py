"""Seeded generator for synthetic fire-station scenarios."""

from __future__ import annotations

import datetime as dt
import random

from core.models import (
    Cert,
    Employee,
    HardCase,
    Leave,
    LeaveStatus,
    Preference,
    PreferenceKind,
    Profile,
    Scenario,
    SeatRequirement,
    Shift,
    ShiftType,
    Station,
    Unit,
)

DEFAULT_START_DATE = dt.date(2027, 1, 4)  # a Monday
NUM_DAYS = 28
WEEKLY_SHIFT_CAP = 5

# (primary cert, home station, headcount)
STAFFING = [
    (Cert.CAPTAIN, "A", 4),
    (Cert.DRIVER_OPERATOR, "A", 4),
    (Cert.FIREFIGHTER, "A", 7),
    (Cert.PARAMEDIC, "B", 3),
    (Cert.EMT, "B", 3),
    (Cert.PARAMEDIC, "C", 2),
    (Cert.EMT, "C", 2),
]

FIRST_NAMES = [
    "Avery", "Blake", "Casey", "Dakota", "Emery", "Finley", "Gray", "Harper",
    "Indigo", "Jordan", "Kai", "Logan", "Morgan", "Noor", "Oakley", "Parker",
    "Quinn", "Riley", "Sage", "Taylor", "Umi", "Val", "Wren", "Xen", "Yael",
]
LAST_NAMES = [
    "Alder", "Birch", "Cedar", "Dunn", "Ellis", "Frost", "Glenn", "Hale",
    "Ives", "Jarvis", "Keane", "Lowe", "Marsh", "North", "Orr", "Pike",
    "Quill", "Reed", "Stone", "Thorne", "Underhill", "Vale", "Ward", "York",
    "Zane",
]
LEAVE_REASONS = [
    "Annual leave",
    "Family event",
    "Medical appointment",
    "Training course",
    "Personal matter",
]

BASELINE_APPROVED_LEAVES = 6
BASELINE_PENDING_LEAVES = 3
BASELINE_PREFERENCES = 20
_LEAVE_ATTEMPTS = 200


def _stations() -> list[Station]:
    return [
        Station(id="A", name="Station A"),
        Station(id="B", name="Station B"),
        Station(id="C", name="Station C"),
    ]


def _ambulance_seats() -> list[SeatRequirement]:
    return [
        SeatRequirement(name="paramedic", accepted_certs=[Cert.PARAMEDIC], count=1),
        SeatRequirement(
            name="second_attendant",
            accepted_certs=[Cert.EMT, Cert.PARAMEDIC],
            count=1,
        ),
    ]


def _units() -> list[Unit]:
    both_shifts = [ShiftType.DAY, ShiftType.NIGHT]
    return [
        Unit(
            id="A-ENGINE",
            name="Station A Engine",
            station="A",
            shift_types=both_shifts,
            seats=[
                SeatRequirement(name="captain", accepted_certs=[Cert.CAPTAIN], count=1),
                SeatRequirement(
                    name="driver_operator",
                    accepted_certs=[Cert.DRIVER_OPERATOR],
                    count=1,
                ),
                SeatRequirement(
                    name="firefighter", accepted_certs=[Cert.FIREFIGHTER], count=2
                ),
            ],
        ),
        Unit(
            id="B-AMBULANCE",
            name="Station B Ambulance",
            station="B",
            shift_types=both_shifts,
            seats=_ambulance_seats(),
        ),
        Unit(
            id="C-AMBULANCE",
            name="Station C Ambulance",
            station="C",
            shift_types=[ShiftType.DAY],
            seats=_ambulance_seats(),
        ),
    ]


def _employees(rng: random.Random) -> list[Employee]:
    slots = [
        (cert, station)
        for cert, station, count in STAFFING
        for _ in range(count)
    ]
    rng.shuffle(slots)
    first_names = rng.sample(FIRST_NAMES, len(slots))
    last_names = rng.sample(LAST_NAMES, len(slots))

    certs_by_index: list[set[Cert]] = []
    for primary, _ in slots:
        certs = {primary}
        # Everyone who rides in a command or driver seat is also a firefighter.
        if primary in (Cert.CAPTAIN, Cert.DRIVER_OPERATOR):
            certs.add(Cert.FIREFIGHTER)
        certs_by_index.append(certs)

    # Exactly one driver can also act as captain; the "hard" profile relies on it.
    drivers = [i for i, (cert, _) in enumerate(slots) if cert == Cert.DRIVER_OPERATOR]
    certs_by_index[rng.choice(drivers)].add(Cert.CAPTAIN)
    firefighters = [i for i, (cert, _) in enumerate(slots) if cert == Cert.FIREFIGHTER]
    for index in rng.sample(firefighters, 2):
        certs_by_index[index].add(Cert.EMT)

    return [
        Employee(
            id=f"E{index + 1:02d}",
            name=f"{first_names[index]} {last_names[index]}",
            home_station=station,
            certs=sorted(certs_by_index[index], key=list(Cert).index),
        )
        for index, (_, station) in enumerate(slots)
    ]


class _LeaveBook:
    """Hands out leave ids and collects the leaves added to the scenario."""

    def __init__(self) -> None:
        self.leaves: list[Leave] = []

    def build(
        self,
        employee_id: str,
        start: dt.date,
        end: dt.date,
        status: LeaveStatus,
        reason: str,
    ) -> Leave:
        return Leave(
            id=f"L{len(self.leaves) + 1:03d}",
            employee_id=employee_id,
            start_date=start,
            end_date=end,
            status=status,
            reason=reason,
        )

    def add(self, leave: Leave) -> None:
        self.leaves.append(leave)

    def add_approved(
        self, employee_id: str, start: dt.date, end: dt.date, reason: str
    ) -> None:
        self.add(self.build(employee_id, start, end, LeaveStatus.APPROVED, reason))


def _coverage_possible(scenario: Scenario, leaves: list[Leave]) -> bool:
    """Necessary (not sufficient) conditions for the leave plan to be solvable.

    For each set of accepted certs, compares the seats restricted to that set
    with the qualified staff, per shift and per week.
    """
    seats = [
        (unit, seat) for unit in scenario.units for seat in unit.seats
    ]
    cert_groups = {frozenset(seat.accepted_certs) for _, seat in seats}
    approved = [leave for leave in leaves if leave.status == LeaveStatus.APPROVED]
    leaves_by_employee: dict[str, list[Leave]] = {}
    for leave in approved:
        leaves_by_employee.setdefault(leave.employee_id, []).append(leave)

    def available(employee: Employee, shift: Shift) -> bool:
        return not any(
            leave.overlaps_shift(shift)
            for leave in leaves_by_employee.get(employee.id, [])
        )

    for group in cert_groups:
        qualified = [e for e in scenario.employees if group.intersection(e.certs)]
        weekly_demand: dict[int, int] = {}
        weekly_days: dict[tuple[int, str], int] = {}
        for date in scenario.dates:
            week = scenario.week_index(date)
            for shift_type in ShiftType:
                shift = Shift(date=date, shift_type=shift_type)
                demand = sum(
                    seat.count
                    for unit, seat in seats
                    if shift_type in unit.shift_types
                    and group.issuperset(seat.accepted_certs)
                )
                free = sum(1 for e in qualified if available(e, shift))
                if demand > free:
                    return False
                weekly_demand[week] = weekly_demand.get(week, 0) + demand
            for employee in qualified:
                can_work = any(
                    available(employee, Shift(date=date, shift_type=shift_type))
                    for shift_type in ShiftType
                )
                if can_work:
                    key = (week, employee.id)
                    weekly_days[key] = weekly_days.get(key, 0) + 1
        for week, demand in weekly_demand.items():
            capacity = sum(
                min(WEEKLY_SHIFT_CAP, days)
                for (w, _), days in weekly_days.items()
                if w == week
            )
            if demand > capacity:
                return False
    return True


def _holders(scenario: Scenario, primary: Cert) -> list[Employee]:
    """Employees hired into the `primary` role, ignoring their secondary certs."""
    return [e for e in scenario.employees if _primary_cert(e) == primary]


def _primary_cert(employee: Employee) -> Cert:
    certs = set(employee.certs)
    if Cert.PARAMEDIC in certs:
        return Cert.PARAMEDIC
    if employee.home_station != "A":
        return Cert.EMT
    if Cert.DRIVER_OPERATOR in certs:
        return Cert.DRIVER_OPERATOR
    if Cert.CAPTAIN in certs:
        return Cert.CAPTAIN
    return Cert.FIREFIGHTER


def _week_start(scenario: Scenario, week: int) -> dt.date:
    return scenario.start_date + dt.timedelta(days=7 * week)


def _add_hard_cases(
    scenario: Scenario, book: _LeaveBook, rng: random.Random
) -> list[HardCase]:
    cases: list[HardCase] = []

    # Conflicting leave: two paramedics out on the same two days in week 0.
    paramedics = rng.sample(_holders(scenario, Cert.PARAMEDIC), 2)
    start = _week_start(scenario, 0) + dt.timedelta(days=rng.randrange(1, 5))
    end = start + dt.timedelta(days=1)
    for employee in paramedics:
        book.add_approved(employee.id, start, end, "Family event")
    cases.append(
        HardCase(
            kind="conflicting_leave",
            description="Two paramedics have approved leave on the same dates.",
            employee_ids=[e.id for e in paramedics],
            start_date=start,
            end_date=end,
            required_cert=Cert.PARAMEDIC,
        )
    )

    # Thin week: approved leave clustered across several roles in week 2.
    week_start = _week_start(scenario, 2)
    thin = [
        *rng.sample(_holders(scenario, Cert.FIREFIGHTER), 2),
        *rng.sample(_holders(scenario, Cert.EMT), 2),
        rng.choice(
            [e for e in _holders(scenario, Cert.DRIVER_OPERATOR)
             if Cert.CAPTAIN not in e.certs]
        ),
    ]
    for employee in thin:
        offset = rng.randrange(0, 4)
        book.add_approved(
            employee.id,
            week_start + dt.timedelta(days=offset),
            week_start + dt.timedelta(days=offset + 2),
            "Annual leave",
        )
    cases.append(
        HardCase(
            kind="thin_coverage_week",
            description="Five employees across roles are on leave in the same week.",
            employee_ids=[e.id for e in thin],
            start_date=week_start,
            end_date=week_start + dt.timedelta(days=6),
        )
    )

    # Rare certification: two captains out for week 3, so the only dual
    # Driver/Operator + Captain must fill captain seats.
    week_start = _week_start(scenario, 3)
    week_end = week_start + dt.timedelta(days=6)
    pure_captains = [
        e for e in scenario.employees
        if Cert.CAPTAIN in e.certs and Cert.DRIVER_OPERATOR not in e.certs
    ]
    away = rng.sample(pure_captains, 2)
    for employee in away:
        book.add_approved(employee.id, week_start, week_end, "Training course")
    dual = next(
        e for e in scenario.employees
        if Cert.CAPTAIN in e.certs and Cert.DRIVER_OPERATOR in e.certs
    )
    cases.append(
        HardCase(
            kind="rare_certification",
            description=(
                "Two captains are away for a week; remaining captains cannot cover "
                "every captain seat without the only dual-certified driver."
            ),
            employee_ids=[*(e.id for e in away), dual.id],
            start_date=week_start,
            end_date=week_end,
            required_cert=Cert.CAPTAIN,
        )
    )
    return cases


def _add_random_leaves(
    scenario: Scenario, book: _LeaveBook, rng: random.Random
) -> None:
    latest_start = scenario.num_days - 3
    for _ in range(BASELINE_APPROVED_LEAVES):
        for _ in range(_LEAVE_ATTEMPTS):
            start = scenario.start_date + dt.timedelta(days=rng.randrange(latest_start))
            end = start + dt.timedelta(days=rng.randrange(3))
            leave = book.build(
                rng.choice(scenario.employees).id,
                start,
                end,
                LeaveStatus.APPROVED,
                rng.choice(LEAVE_REASONS),
            )
            if _coverage_possible(scenario, [*book.leaves, leave]):
                book.add(leave)
                break
    for _ in range(BASELINE_PENDING_LEAVES):
        start = scenario.start_date + dt.timedelta(days=rng.randrange(latest_start))
        book.add(
            book.build(
                rng.choice(scenario.employees).id,
                start,
                start + dt.timedelta(days=rng.randrange(3)),
                LeaveStatus.PENDING,
                rng.choice(LEAVE_REASONS),
            )
        )


def _add_impossible_coverage(
    scenario: Scenario, book: _LeaveBook
) -> HardCase:
    """Every paramedic is out on one date, so its paramedic seats cannot be filled."""
    date = scenario.start_date + dt.timedelta(days=10)
    paramedics = [e for e in scenario.employees if Cert.PARAMEDIC in e.certs]
    for employee in paramedics:
        book.add_approved(employee.id, date, date, "Training course")
    return HardCase(
        kind="impossible_coverage",
        description="All paramedics have approved leave on the same date.",
        employee_ids=[e.id for e in paramedics],
        start_date=date,
        end_date=date,
        required_cert=Cert.PARAMEDIC,
    )


def _preferences(scenario: Scenario, rng: random.Random) -> list[Preference]:
    return [
        Preference(
            employee_id=rng.choice(scenario.employees).id,
            date=rng.choice(scenario.dates),
            shift_type=rng.choice(list(ShiftType)),
            kind=rng.choice(list(PreferenceKind)),
            weight=rng.randint(1, 3),
        )
        for _ in range(BASELINE_PREFERENCES)
    ]


def generate(
    seed: int,
    profile: Profile = "baseline",
    start_date: dt.date = DEFAULT_START_DATE,
) -> Scenario:
    """Build a scenario. The same arguments always give identical JSON."""
    rng = random.Random(seed)
    scenario = Scenario(
        seed=seed,
        profile=profile,
        start_date=start_date,
        num_days=NUM_DAYS,
        stations=_stations(),
        units=_units(),
        employees=_employees(rng),
    )
    book = _LeaveBook()
    hard_cases: list[HardCase] = []
    if profile == "hard":
        hard_cases = _add_hard_cases(scenario, book, rng)
    _add_random_leaves(scenario, book, rng)
    if profile == "infeasible":
        hard_cases = [_add_impossible_coverage(scenario, book)]
    return scenario.model_copy(
        update={
            "leaves": book.leaves,
            "preferences": _preferences(scenario, rng),
            "hard_cases": hard_cases,
        }
    )
