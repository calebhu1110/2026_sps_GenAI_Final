"""Employee page: the synthetic staff list, the demo scenario's requests, and
each employee's request status as the workflow moves.

Statuses are derived from the session (state machine) after every accepted
action; nothing here can change the workflow itself.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from app.workflow import State
from core.constraints import find_employee
from core.models import Scenario

DEMO_SCENARIO_PATH = Path(__file__).resolve().parent / "demo_scenario.json"

CERT_LABEL = {
    "captain": "Captain", "driver_operator": "Driver/Operator", "firefighter": "Firefighter",
    "emt": "EMT", "paramedic": "Paramedic",
}
STATUS_LABEL = {
    "preset_ready": "Preset request",
    "live_slot": "Awaiting live input",
    "none": "No request",
    "pending_confirm": "Awaiting confirmation",
    "not_selected": "Not selected",
    "confirmed": "Confirmed",
    "drafted": "In draft roster",
    "draft_failed": "Draft failed checker",
    "approved": "Approved",
    "published": "Published",
    "cancelled": "Cancelled",
    "rejected": "Rejected",
    "needs_clarification": "Needs clarification",
}
SOURCE_LABEL = {"preset": "Pre-computed", "live": "Parsed live"}


def load_demo_scenario(path: Path = DEMO_SCENARIO_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_demo_scenario(demo: dict[str, Any], scenario: Scenario) -> None:
    """Every demo person must exist in the staff list and every preset date must
    fall inside the roster period. Raises ValueError otherwise."""
    ids = {e.id for e in scenario.employees}
    first, last = scenario.dates[0], scenario.dates[-1]
    for item in [*demo["presets"], *demo["live"]]:
        if item["employee_id"] not in ids:
            raise ValueError(f"demo employee {item['employee_id']} is not in the staff list")
    for preset in demo["presets"]:
        for c in preset["expected"]["constraints"]:
            matches = find_employee(scenario, c["employee_ref"])
            if [e.id for e in matches] != [preset["employee_id"]]:
                raise ValueError(f"preset {preset['id']} names someone else")
            for key in ("date", "start_date", "end_date"):
                if key in c and not first <= dt.date.fromisoformat(c[key]) <= last:
                    raise ValueError(f"preset {preset['id']} date {c[key]} is outside the period")


def classify_origin(
    demo: dict[str, Any], scenario: Scenario, text: str,
    employee_id: str | None, preset_id: str | None,
) -> dict[str, Any]:
    """Where a parse request came from. It counts as a preset only if it names a
    preset and the text is that preset's sentence unchanged; anything typed or
    edited is a live request."""
    presets = {p["id"]: p for p in demo["presets"]}
    preset = presets.get(preset_id or "")
    if preset and text.strip() == preset["sentence"]:
        return {"source": "preset", "preset_id": preset["id"], "employee_id": preset["employee_id"]}
    known = {e.id for e in scenario.employees}
    return {"source": "live", "preset_id": None,
            "employee_id": employee_id if employee_id in known else None}


def employee_ids_for(scenario: Scenario, constraints: list[dict]) -> list[str]:
    ids: list[str] = []
    for c in constraints:
        found = find_employee(scenario, c.get("employee_ref", ""))
        if len(found) == 1 and found[0].id not in ids:
            ids.append(found[0].id)
    return ids


def round_status(session: dict[str, Any], scenario: Scenario) -> dict[str, str]:
    """Status of each employee involved in the current round."""
    state = State(session["state"])
    parse = session.get("parse") or {}
    origin = session.get("origin") or {}
    if not parse:
        return {}
    if parse.get("status") in ("rejected", "needs_clarification"):
        who = origin.get("employee_id")
        return {who: parse["status"]} if who else {}

    involved = employee_ids_for(scenario, session["constraints"])
    confirmed = set(employee_ids_for(scenario, session["confirmed"]))
    draft_ok = bool(session.get("draft") and session["draft"].get("ok"))
    result: dict[str, str] = {}
    for emp in involved:
        if state == State.PARSED:
            status = "pending_confirm"
        elif state == State.CANCELLED:
            status = "cancelled"
        elif emp not in confirmed:
            status = "not_selected"
        elif state == State.CONFIRMED:
            status = "confirmed"
        elif state == State.SCHEDULE_DRAFTED:
            status = "drafted" if draft_ok else "draft_failed"
        elif state == State.APPROVED:
            status = "approved"
        elif state == State.PUBLISHED:
            status = "published"
        else:
            status = "pending_confirm"
        result[emp] = status
    return result


class RequestTracker:
    """Per-employee request history across rounds, as a local JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"loaded": False, "entries": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, data: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def reset(self, loaded: bool) -> None:
        self.save({"loaded": loaded, "entries": []})

    def sync(self, session: dict[str, Any], scenario: Scenario) -> None:
        """Replace this round's entries with the statuses the session implies."""
        data = self.load()
        origin = session.get("origin") or {}
        entries = [e for e in data["entries"] if e["round"] != session["round"]]
        for emp, status in round_status(session, scenario).items():
            entries.append({
                "round": session["round"],
                "employee_id": emp,
                "source": origin.get("source", "live"),
                "preset_id": origin.get("preset_id"),
                "sentence": session.get("text"),
                "status": status,
            })
        data["entries"] = entries
        self.save(data)


def summarize_constraint(c: dict[str, Any]) -> str:
    shift = {"day": "day shift", "night": "night shift", None: "all shifts"}
    if c["type"] == "employee_unavailable":
        span = c["start_date"] if c["start_date"] == c["end_date"] else f"{c['start_date']} to {c['end_date']}"
        return f"Unavailable {span} ({shift[c.get('shift_type')]})"
    if c["type"] == "shift_preference":
        verb = "Avoid" if c["kind"] == "avoid" else "Prefer"
        return f"{verb} {shift[c['shift_type']]}s {c['start_date']} to {c['end_date']}"
    if c["type"] == "pin_assignment":
        return f"Assigned to {c['unit_id']} {shift[c['shift_type']]} on {c['date']}"
    if c["type"] == "max_night_shifts":
        return f"At most {c['max_per_week']} night shifts per week"
    return c["type"]


def employee_rows(
    scenario: Scenario, demo: dict[str, Any], tracking: dict[str, Any], session: dict[str, Any]
) -> list[dict[str, Any]]:
    loaded = tracking.get("loaded", False)
    presets = {p["employee_id"]: p for p in demo["presets"]} if loaded else {}
    live = {l["employee_id"]: l for l in demo["live"]} if loaded else {}
    latest: dict[str, dict] = {}
    for entry in tracking.get("entries", []):
        if entry["employee_id"] not in latest or entry["round"] >= latest[entry["employee_id"]]["round"]:
            latest[entry["employee_id"]] = entry

    rows = []
    for e in scenario.employees:
        preset, slot, entry = presets.get(e.id), live.get(e.id), latest.get(e.id)
        if preset:
            kind = "preset"
        elif slot:
            kind = "live_slot"
        else:
            kind = "none"
        status = entry["status"] if entry else (
            "preset_ready" if preset else "live_slot" if slot else "none"
        )
        summary = preset["summary"] if preset else None
        if entry and entry.get("source") == "live" and session.get("round") == entry["round"]:
            mine = [c for c in session.get("constraints", [])
                    if [x.id for x in find_employee(scenario, c["employee_ref"])] == [e.id]]
            if mine:
                summary = "; ".join(summarize_constraint(c) for c in mine)
        rows.append({
            "id": e.id,
            "name": e.name,
            "home_station": e.home_station,
            "certs": [c.value for c in e.certs],
            "cert_labels": [CERT_LABEL[c.value] for c in e.certs],
            "kind": kind,
            "preset_id": preset["id"] if preset else None,
            "sentence": preset["sentence"] if preset else (slot["sentence"] if slot else None),
            "summary": summary,
            "status": status,
            "status_label": STATUS_LABEL[status],
            "source": entry["source"] if entry else ("preset" if preset else None),
            "source_label": SOURCE_LABEL.get(entry["source"] if entry else ("preset" if preset else ""), None),
            "round": entry["round"] if entry else None,
        })
    return rows
