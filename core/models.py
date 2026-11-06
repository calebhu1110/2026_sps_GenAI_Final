"""Pydantic models shared by the data generator, checker and solver."""

from __future__ import annotations

import datetime as dt
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


class Cert(StrEnum):
    CAPTAIN = "captain"
    DRIVER_OPERATOR = "driver_operator"
    FIREFIGHTER = "firefighter"
    EMT = "emt"
    PARAMEDIC = "paramedic"


class ShiftType(StrEnum):
    DAY = "day"
    NIGHT = "night"


class LeaveStatus(StrEnum):
    APPROVED = "approved"
    PENDING = "pending"


class PreferenceKind(StrEnum):
    PREFER = "prefer"
    AVOID = "avoid"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


_SHIFT_START_HOUR = {ShiftType.DAY: 7, ShiftType.NIGHT: 19}
_SHIFT_HOURS = 12


class Shift(_Model):
    """One 12-hour shift, identified by the date it starts on."""

    date: dt.date
    shift_type: ShiftType

    @property
    def start(self) -> dt.datetime:
        hour = _SHIFT_START_HOUR[self.shift_type]
        return dt.datetime.combine(self.date, dt.time(hour))

    @property
    def end(self) -> dt.datetime:
        return self.start + dt.timedelta(hours=_SHIFT_HOURS)

    @property
    def hours(self) -> int:
        return _SHIFT_HOURS

    def rest_hours_until(self, later: Shift) -> float:
        """Hours between this shift's end and a later shift's start."""
        return (later.start - self.end).total_seconds() / 3600

    def overlaps(self, other: Shift) -> bool:
        return self.start < other.end and other.start < self.end


class Station(_Model):
    id: str
    name: str


class Employee(_Model):
    id: str
    name: str
    home_station: str
    certs: list[Cert] = Field(min_length=1)


class SeatRequirement(_Model):
    """A named seat on a unit, fillable by anyone holding an accepted cert."""

    name: str
    accepted_certs: list[Cert] = Field(min_length=1)
    count: int = Field(ge=1)

    def accepts(self, employee: Employee) -> bool:
        return any(cert in self.accepted_certs for cert in employee.certs)


class Unit(_Model):
    id: str
    name: str
    station: str
    shift_types: list[ShiftType] = Field(min_length=1)
    seats: list[SeatRequirement] = Field(min_length=1)

    @model_validator(mode="after")
    def _seat_names_unique(self) -> Unit:
        names = [seat.name for seat in self.seats]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate seat names on unit {self.id}")
        return self


class Leave(_Model):
    """Leave covering whole calendar dates, both ends inclusive."""

    id: str
    employee_id: str
    start_date: dt.date
    end_date: dt.date
    status: LeaveStatus
    reason: str

    @model_validator(mode="after")
    def _dates_ordered(self) -> Leave:
        if self.end_date < self.start_date:
            raise ValueError(f"leave {self.id} ends before it starts")
        return self

    def overlaps_shift(self, shift: Shift) -> bool:
        """True if any part of the shift falls on a leave date.

        A night shift starting the evening before leave runs into the first
        leave date, so it counts as a conflict.
        """
        leave_start = dt.datetime.combine(self.start_date, dt.time.min)
        leave_end = dt.datetime.combine(
            self.end_date + dt.timedelta(days=1), dt.time.min
        )
        return shift.start < leave_end and leave_start < shift.end


class Preference(_Model):
    employee_id: str
    date: dt.date
    shift_type: ShiftType
    kind: PreferenceKind
    weight: int = Field(ge=1)


class Rules(_Model):
    max_weekly_hours: int = Field(default=60, gt=0)
    min_rest_hours: int = Field(default=12, ge=0)


class HardCase(_Model):
    """Records a difficulty the generator deliberately put into the data."""

    kind: Literal[
        "conflicting_leave",
        "thin_coverage_week",
        "rare_certification",
        "impossible_coverage",
    ]
    description: str
    employee_ids: list[str]
    start_date: dt.date
    end_date: dt.date
    required_cert: Cert | None = None


Profile = Literal["baseline", "hard", "infeasible"]


class Scenario(_Model):
    """Everything the solver and checker need, as one JSON document."""

    seed: int
    profile: Profile
    start_date: dt.date
    num_days: int = Field(gt=0)
    rules: Rules = Rules()
    stations: list[Station]
    units: list[Unit]
    employees: list[Employee]
    leaves: list[Leave] = []
    preferences: list[Preference] = []
    hard_cases: list[HardCase] = []

    @model_validator(mode="after")
    def _references_exist(self) -> Scenario:
        station_ids = {station.id for station in self.stations}
        employee_ids = {employee.id for employee in self.employees}
        if len(employee_ids) != len(self.employees):
            raise ValueError("duplicate employee ids")
        if len({unit.id for unit in self.units}) != len(self.units):
            raise ValueError("duplicate unit ids")
        for employee in self.employees:
            if employee.home_station not in station_ids:
                raise ValueError(f"unknown station on employee {employee.id}")
        for unit in self.units:
            if unit.station not in station_ids:
                raise ValueError(f"unknown station on unit {unit.id}")
        for record in [*self.leaves, *self.preferences]:
            if record.employee_id not in employee_ids:
                raise ValueError(f"unknown employee {record.employee_id}")
        return self

    @property
    def dates(self) -> list[dt.date]:
        return [
            self.start_date + dt.timedelta(days=offset)
            for offset in range(self.num_days)
        ]

    @property
    def approved_leaves(self) -> list[Leave]:
        return [leave for leave in self.leaves if leave.status == LeaveStatus.APPROVED]

    def week_index(self, date: dt.date) -> int:
        """Weeks are fixed 7-day blocks counted from the roster start date."""
        return (date - self.start_date).days // 7


class Assignment(_Model):
    employee_id: str
    date: dt.date
    shift_type: ShiftType
    unit_id: str
    seat: str
    cross_station: bool = False

    @property
    def shift(self) -> Shift:
        return Shift(date=self.date, shift_type=self.shift_type)


class Roster(_Model):
    """A draft roster. The core can never produce an approved or published one."""

    status: Literal["draft"] = "draft"
    assignments: list[Assignment] = []


# The whitelist of constraints a natural-language request can become. Every type
# tightens the schedule or states a preference; none can relax a hard rule.

KNOWN_UNIT_IDS = ("A-ENGINE", "B-AMBULANCE", "C-AMBULANCE")

# How the request refers to someone, not an employee id. Resolving it against
# the staff list is deterministic work done outside the LLM.
EmployeeRef = Annotated[
    str, StringConstraints(pattern=r"^\w[\w .'-]*$", max_length=60)
]


class _DateRangeConstraint(_Model):
    employee_ref: EmployeeRef
    start_date: dt.date
    end_date: dt.date

    @model_validator(mode="after")
    def _dates_ordered(self) -> _DateRangeConstraint:
        if self.end_date < self.start_date:
            raise ValueError("end_date is before start_date")
        return self


class EmployeeUnavailable(_DateRangeConstraint):
    type: Literal["employee_unavailable"]
    shift_type: ShiftType | None


class ShiftPreference(_DateRangeConstraint):
    type: Literal["shift_preference"]
    shift_type: ShiftType
    kind: PreferenceKind
    weight: int = Field(ge=1, le=3)


class PinAssignment(_Model):
    type: Literal["pin_assignment"]
    employee_ref: EmployeeRef
    date: dt.date
    shift_type: ShiftType
    unit_id: Literal["A-ENGINE", "B-AMBULANCE", "C-AMBULANCE"]


class MaxNightShifts(_Model):
    type: Literal["max_night_shifts"]
    employee_ref: EmployeeRef
    max_per_week: int = Field(ge=0, le=5)


ConstraintSpec = Annotated[
    EmployeeUnavailable | ShiftPreference | PinAssignment | MaxNightShifts,
    Field(discriminator="type"),
]
