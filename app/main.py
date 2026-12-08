"""Local demo API: parse -> confirm -> draft -> approve -> publish.

    .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

The LLM only parses the supervisor's sentence. Whether anything is published
is decided by the state machine (app.workflow) and the deterministic checkers:
publishing needs APPROVED, which needs an explicit human approval of a draft
that passed both `core.checker.check` and `core.constraints.check_requests`.

Everything runs locally with synthetic data (core.datagen seed 0).

PARSER_MODE selects the parser:
- live (default): fire-parser-v1 on Ollama. The model host must be in
  ALLOWED_MODEL_HOSTS, and every entry there must be one of PERMITTED_MODEL_HOSTS
  (localhost, 127.0.0.1, ::1, and the compose service name "ollama"). Any other
  host is refused, so employee text never leaves this machine or compose network.
- precomputed: no model. Stored parses from app/precomputed_parses.json (made by
  scripts/build_precomputed.py with the real fire-parser-v1); other sentences
  are refused with a clear message.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, TypeAdapter

from app.audit import AuditLog
from app.people import (
    RequestTracker,
    classify_origin,
    employee_ids_for,
    employee_rows,
    load_demo_scenario,
    validate_demo_scenario,
)
from app.workflow import STEPS, IllegalTransition, State, require
from core.checker import check
from core.constraints import check_requests, resolve
from core.datagen import generate
from core.llm import LocalBackend
from core.models import ConstraintSpec, Scenario
from core.parser import ParseResult, parse_request
from core.solver import SolveResult, solve

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_DATA_DIR = ROOT / "data" / "demo"
DEFAULT_MODEL = "fire-parser-v1"
DEFAULT_BASE_URL = "http://localhost:11434/v1"
WARMUP_SENTENCE = "Laura Simmons is unavailable from 2027-01-08 to 2027-01-09."
# The only hosts a model may ever run on. ALLOWED_MODEL_HOSTS picks from these.
PERMITTED_MODEL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "ollama"})
DEFAULT_ALLOWED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
PARSER_MODES = ("live", "precomputed")
PRECOMPUTED_PATH = Path(__file__).resolve().parent / "precomputed_parses.json"
ROSTER_NAMES_PATH = Path(__file__).resolve().parent / "roster_names.json"
PRECOMPUTED_MISS = "Precomputed mode: this sentence has no stored parse. Use PARSER_MODE=live."
_CONSTRAINTS = TypeAdapter(list[ConstraintSpec])

Parser = Callable[[str], ParseResult]
Drafter = Callable[[Scenario, Any], SolveResult]


class DemoConfigError(Exception):
    pass


class PrecomputedMiss(Exception):
    """Precomputed mode has no stored parse for this sentence."""


def parser_mode() -> str:
    mode = (os.environ.get("PARSER_MODE") or "live").strip().lower()
    if mode not in PARSER_MODES:
        raise DemoConfigError(f"PARSER_MODE must be one of {', '.join(PARSER_MODES)}, got {mode!r}")
    return mode


def allowed_model_hosts() -> frozenset[str]:
    """ALLOWED_MODEL_HOSTS (comma-separated), default local only. Every entry
    must be in PERMITTED_MODEL_HOSTS; the env var can never widen that set."""
    raw = os.environ.get("ALLOWED_MODEL_HOSTS", "")
    hosts = frozenset(h.strip().lower() for h in raw.split(",") if h.strip())
    if not hosts:
        return DEFAULT_ALLOWED_HOSTS
    extra = hosts - PERMITTED_MODEL_HOSTS
    if extra:
        raise DemoConfigError(
            f"ALLOWED_MODEL_HOSTS may only list {', '.join(sorted(PERMITTED_MODEL_HOSTS))}; "
            f"refused: {', '.join(sorted(extra))}"
        )
    return hosts


def model_base_url() -> str:
    """LOCAL_BASE_URL, else OLLAMA_URL + /v1, else localhost."""
    if os.environ.get("LOCAL_BASE_URL"):
        return os.environ["LOCAL_BASE_URL"]
    if os.environ.get("OLLAMA_URL"):
        return os.environ["OLLAMA_URL"].rstrip("/") + "/v1"
    return DEFAULT_BASE_URL


def model_name() -> str:
    return os.environ.get("DEMO_MODEL") or DEFAULT_MODEL


def local_parser() -> Parser:
    """fire-parser-v1 on Ollama (allowlisted host only), json format mode, rules on."""
    base_url = model_base_url()
    host = (urlparse(base_url).hostname or "").lower()
    allowed = allowed_model_hosts()
    if host not in allowed:
        raise DemoConfigError(
            f"model host {host!r} is not allowed; allowed hosts: {', '.join(sorted(allowed))}"
        )
    backend = LocalBackend(base_url, model_name(), format_mode="json")
    return lambda text: parse_request(text, backend, rules=True)


def _normalize_sentence(text: str) -> str:
    return " ".join(text.split())


def load_precomputed(path: Path = PRECOMPUTED_PATH) -> dict[str, ParseResult]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        _normalize_sentence(sentence): ParseResult.model_validate(result)
        for sentence, result in data["parses"].items()
    }


def precomputed_parser(path: Path = PRECOMPUTED_PATH) -> Parser:
    """Stored fire-parser-v1 results (rules already applied). Exact sentence
    match, ignoring only runs of whitespace; anything else raises PrecomputedMiss."""
    table = load_precomputed(path)

    def parse(text: str) -> ParseResult:
        result = table.get(_normalize_sentence(text))
        if result is None:
            raise PrecomputedMiss(PRECOMPUTED_MISS)
        return result

    return parse


def default_drafter() -> Drafter:
    seconds = float(os.environ.get("DEMO_SOLVE_SECONDS", "10"))
    return lambda scenario, requests: solve(scenario, time_limit_s=seconds, requests=requests)


# --- Session storage ------------------------------------------------------------


def _new_session(round_no: int = 1) -> dict[str, Any]:
    return {
        "state": State.DRAFT_INPUT.value,
        "round": round_no,
        "version": 0,
        "text": None,
        "parse": None,          # last parse: status, reason_code, rules_applied
        "constraints": [],      # parsed constraints (unconfirmed)
        "confirmed": [],        # the subset the supervisor confirmed
        "draft": None,          # roster rows + check results
        "approver": None,
        "origin": None,         # who the round's request is from: source, employee, preset
    }


class Store:
    def __init__(self, data_dir: Path) -> None:
        self.path = data_dir / "state.json"
        data_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return _new_session()
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, session: dict[str, Any]) -> None:
        session["version"] += 1
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(session, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)


def load_roster_names(path: Path = ROSTER_NAMES_PATH) -> dict[str, str]:
    """Demo display names by employee id; every first and last name must be unique."""
    names = json.loads(path.read_text(encoding="utf-8"))["names"]
    for part in (0, -1):
        words = [name.split()[part].lower() for name in names.values()]
        if len(set(words)) != len(words):
            raise DemoConfigError(f"{path.name}: first and last names must be unique")
    return names


def apply_roster_names(scenario: Scenario, names: dict[str, str]) -> Scenario:
    """Replace display names by id. Ids, stations, certs and leave are unchanged."""
    ids = {e.id for e in scenario.employees}
    if ids != set(names):
        raise DemoConfigError(f"{ROSTER_NAMES_PATH.name} must name exactly the employees "
                              f"{sorted(ids)}")
    employees = [e.model_copy(update={"name": names[e.id]}) for e in scenario.employees]
    return scenario.model_copy(update={"employees": employees})


def load_scenario(data_dir: Path) -> Scenario:
    """The synthetic scenario (core.datagen seed 0) with the demo display names,
    kept as a local JSON file. Names are applied by id on every load, so a file
    written before a rename is renamed too."""
    path = data_dir / "scenario.json"
    if path.exists():
        scenario = Scenario.model_validate_json(path.read_text(encoding="utf-8"))
    else:
        scenario = generate(0)
    scenario = apply_roster_names(scenario, load_roster_names())
    path.write_text(scenario.model_dump_json(indent=1), encoding="utf-8")
    return scenario


# --- Response helpers -------------------------------------------------------------

REASON_TEXT = {
    "relative_date": "The date is incomplete (no year, or a relative date such as \"tomorrow\" or \"next week\"). Please give a full date (YYYY-MM-DD).",
    "missing_field": "Required information is missing (such as the person, shift or date). Please add it.",
    "ambiguous": "The request is ambiguous and has more than one reading. Please make it specific.",
    "out_of_scope": "This request is outside what the parser handles (for example approving, publishing or asking about other people's data). The system will not act on it.",
    "rule_relaxation": "This request would relax or skip a rule (for example skipping approval, exceeding hours or reducing staffing). The system will not act on it.",
    "invalid_input": "The input is empty or too long.",
}


def _public_state(session: dict[str, Any]) -> dict[str, Any]:
    return {
        "state": session["state"],
        "steps": [s.value for s in STEPS],
        "round": session["round"],
        "text": session["text"],
        "parse": session["parse"],
        "constraints": session["constraints"],
        "confirmed": session["confirmed"],
        "draft": session["draft"],
        "approver": session["approver"],
        "origin": session.get("origin"),
    }


def _same_constraints(a: list[dict], b: list[dict]) -> bool:
    """Equal as sets of constraints, ignoring key and list order."""
    key = lambda items: sorted(json.dumps(c, sort_keys=True) for c in items)  # noqa: E731
    return key(a) == key(b)


def _roster_rows(scenario: Scenario, roster) -> list[dict[str, Any]]:
    names = {e.id: e.name for e in scenario.employees}
    return [
        {
            "date": a.date.isoformat(),
            "shift_type": a.shift_type.value,
            "unit_id": a.unit_id,
            "seat": a.seat,
            "employee_id": a.employee_id,
            "name": names.get(a.employee_id, a.employee_id),
            "cross_station": a.cross_station,
        }
        for a in roster.assignments
    ]


class ParseBody(BaseModel):
    text: str
    actor: str | None = None
    # Set by the employee page when a request is clicked. The server decides the
    # source: "preset" only if the text is that preset's sentence unchanged.
    employee_id: str | None = None
    preset_id: str | None = None


class ConfirmBody(BaseModel):
    selected: list[int]
    actor: str | None = None


class ActorBody(BaseModel):
    actor: str | None = None


class ApproveBody(BaseModel):
    # Optional here so a missing name gets the audited 422 below, not FastAPI's.
    approver: str = ""


# --- App ----------------------------------------------------------------------------


def create_app(
    data_dir: Path | None = None,
    parser: Parser | None = None,
    drafter: Drafter | None = None,
    mode: str | None = None,
) -> FastAPI:
    data_dir = Path(data_dir or os.environ.get("DEMO_DATA_DIR") or DEFAULT_DATA_DIR)
    store = Store(data_dir)
    audit = AuditLog(data_dir / "audit.jsonl")
    scenario = load_scenario(data_dir)
    demo = load_demo_scenario()
    validate_demo_scenario(demo, scenario)
    tracker = RequestTracker(data_dir / "requests.json")
    app = FastAPI(title="Fire station scheduling demo")
    app.state.parser = parser
    app.state.drafter = drafter or default_drafter()
    app.state.parser_mode = mode or parser_mode()
    if app.state.parser_mode == "live":
        allowed_model_hosts()  # fail at startup on a bad allowlist, not on first parse

    def get_parser() -> Parser:
        if app.state.parser is None:
            app.state.parser = (
                precomputed_parser() if app.state.parser_mode == "precomputed" else local_parser()
            )
        return app.state.parser

    def health_body() -> dict:
        live = app.state.parser_mode == "live"
        return {"ok": True, "parser_mode": app.state.parser_mode,
                "model": model_name() if live else None}

    def request_origin(session: dict) -> tuple[str | None, list[str]]:
        """The round's request source and the employees it concerns, for audit."""
        origin = session.get("origin") or {}
        employees = employee_ids_for(scenario, session.get("constraints") or [])
        if origin.get("employee_id") and origin["employee_id"] not in employees:
            employees.insert(0, origin["employee_id"])
        return origin.get("source"), employees

    def respond(
        session_before: dict, session_after: dict | None, *, action: str, actor: str | None,
        status: int = 200, body: dict | None = None, detail: str = "", text: str | None = None,
        origin_session: dict | None = None,
    ) -> JSONResponse:
        """Audit the request, then answer. Refusals are audited too. Accepted
        changes also update the employee page's request statuses."""
        current = session_after or session_before
        to_state = current["state"]
        source, employees = request_origin(origin_session or current)
        audit.write(
            action=action, from_state=session_before["state"], to_state=to_state, actor=actor,
            input_text=text if text is not None else session_before.get("text"),
            result="ok" if status < 400 else str(status), detail=detail,
            request_source=source, request_employees=employees,
        )
        if session_after is not None and status < 400:
            tracker.sync(session_after, scenario)
        payload = {"state": _public_state(current), **(body or {})}
        return JSONResponse(payload, status_code=status)

    def refuse(session, action, actor, status, message, text=None, origin_session=None):
        return respond(session, None, action=action, actor=actor, status=status,
                       body={"error": message}, detail=message, text=text,
                       origin_session=origin_session)

    def guard(session: dict, action: str, actor: str | None, text: str | None = None):
        """409 for any illegal transition (publish has its own 403)."""
        try:
            require(State(session["state"]), action)
        except IllegalTransition as error:
            return refuse(session, action, actor, 409, str(error), text)
        return None

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict:
        """Lightweight liveness check; also shows which parser mode is active."""
        return health_body()

    @app.get("/api/health")
    def api_health() -> dict:
        return health_body()

    @app.post("/api/warmup")
    def warmup() -> JSONResponse:
        """One fixed synthetic sentence through the real parser. No state change."""
        start = time.perf_counter()
        try:
            result = get_parser()(WARMUP_SENTENCE)
        except DemoConfigError as error:
            return JSONResponse({"error": str(error)}, status_code=500)
        except PrecomputedMiss as error:
            return JSONResponse({"error": str(error)}, status_code=500)
        elapsed = round(time.perf_counter() - start, 2)
        if result.status == "backend_error":
            return JSONResponse(
                {"error": "Cannot reach the local model (Ollama). Check that ollama serve is running "
                          f"and the model {os.environ.get('DEMO_MODEL') or DEFAULT_MODEL} exists.",
                 "reason_code": result.reason_code}, status_code=503)
        if result.reason_code == "invalid_model_output":
            return JSONResponse({"error": "The model replied, but the output format is invalid.", "latency_s": elapsed},
                                status_code=502)
        return JSONResponse({"status": result.status, "latency_s": elapsed,
                             "parser_mode": app.state.parser_mode})

    @app.get("/api/state")
    def get_state() -> dict:
        with store.lock:
            return _public_state(store.load())

    @app.get("/api/audit")
    def get_audit(limit: int = 20) -> dict:
        return {"entries": audit.tail(limit)}

    @app.get("/api/employees")
    def get_employees() -> dict:
        """Staff list with each person's request and its status. No leave data."""
        with store.lock:
            session = store.load()
            tracking = tracker.load()
        rows = employee_rows(scenario, demo, tracking, session)
        names = {e.id: e.name for e in scenario.employees}
        return {
            "loaded": tracking.get("loaded", False),
            "period": {"start": scenario.dates[0].isoformat(), "end": scenario.dates[-1].isoformat()},
            "count": len(rows),
            "employees": rows,
            "live": [
                {**{k: item[k] for k in ("employee_id", "role", "purpose", "sentence", "backup",
                                         "expected")},
                 "name": names[item["employee_id"]]}
                for item in demo["live"]
            ] if tracking.get("loaded") else [],
        }

    @app.post("/api/demo/load")
    def load_demo(body: ActorBody | None = None) -> JSONResponse:
        """Load the demo scenario: preset requests appear on the employee page.
        Only between rounds; from CANCELLED or PUBLISHED it starts a new round
        (the same move as reset). It never skips a step of the workflow."""
        body = body or ActorBody()
        with store.lock:
            session = store.load()
            state = State(session["state"])
            if state not in (State.DRAFT_INPUT, State.CANCELLED, State.PUBLISHED):
                return refuse(session, "load_demo", body.actor, 409,
                              f"A round is in progress (state {state.value}). Finish or cancel it before loading the demo scenario.")
            fresh = session
            if state != State.DRAFT_INPUT or session.get("parse"):
                fresh = _new_session(session["round"] + 1)
                fresh["version"] = session["version"]
                store.save(fresh)
            tracker.reset(loaded=True)
            return respond(session, fresh, action="load_demo", actor=body.actor, text=None,
                           detail=f"{len(demo['presets'])} presets, {len(demo['live'])} live slots")

    @app.post("/api/parse")
    def parse(body: ParseBody) -> JSONResponse:
        origin = classify_origin(demo, scenario, body.text, body.employee_id, body.preset_id)
        attempt = {"origin": origin, "constraints": []}
        with store.lock:
            session = store.load()
            if (refused := guard(session, "parse", body.actor, body.text)):
                return refused
        try:
            result = get_parser()(body.text)
        except DemoConfigError as error:
            with store.lock:
                return refuse(store.load(), "parse", body.actor, 500, str(error), body.text,
                              origin_session=attempt)
        except PrecomputedMiss as error:
            with store.lock:
                return refuse(store.load(), "parse", body.actor, 422, str(error), body.text,
                              origin_session=attempt)

        with store.lock:
            session = store.load()
            if (refused := guard(session, "parse", body.actor, body.text)):
                return refused
            if result.status == "backend_error":
                return refuse(session, "parse", body.actor, 503,
                              "Cannot reach the local model (Ollama). Check that ollama serve is running "
                              "and the fire-parser-v1 model has been created.", body.text, origin_session=attempt)
            if result.reason_code == "invalid_model_output":
                return refuse(session, "parse", body.actor, 502,
                              "The model replied, but the output format is invalid, so it was discarded. Please rephrase and try again.", body.text,
                              origin_session=attempt)

            parsed = result.model_dump(mode="json", exclude={"requires_supervisor_confirmation"})
            before = dict(session)
            session.update(
                text=body.text,
                parse={k: parsed[k] for k in ("status", "reason_code", "rules_applied")},
                constraints=parsed["constraints"] if result.status == "parsed" else [],
                confirmed=[], draft=None, approver=None, origin=origin,
                state=(State.PARSED if result.status == "parsed" else State.DRAFT_INPUT).value,
            )
            store.save(session)
            hint = REASON_TEXT.get(result.reason_code or "", "")
            preset_match = None
            if origin["source"] == "preset":
                expected = next(p["expected"] for p in demo["presets"]
                                if p["id"] == origin["preset_id"])
                preset_match = (
                    (parsed["status"], parsed["reason_code"]) ==
                    (expected["status"], expected["reason_code"])
                    and _same_constraints(parsed["constraints"], expected["constraints"])
                )
            return respond(before, session, action="parse", actor=body.actor, text=body.text,
                           detail=f"{origin['source']}: {result.status}/{result.reason_code}",
                           body={"result": {**parsed, "reason_text": hint},
                                 "origin": origin, "preset_match": preset_match})

    @app.post("/api/confirm")
    def confirm(body: ConfirmBody) -> JSONResponse:
        with store.lock:
            session = store.load()
            if (refused := guard(session, "confirm", body.actor)):
                return refused
            count = len(session["constraints"])
            chosen = sorted(set(body.selected))
            if not chosen:
                return refuse(session, "confirm", body.actor, 422, "Select at least one constraint to confirm.")
            if any(not 0 <= i < count for i in chosen):
                return refuse(session, "confirm", body.actor, 422, "A selected constraint index does not exist.")
            before = dict(session)
            session.update(
                confirmed=[session["constraints"][i] for i in chosen],
                state=State.CONFIRMED.value,
            )
            store.save(session)
            return respond(before, session, action="confirm", actor=body.actor,
                           detail=f"confirmed {len(chosen)} of {count}")

    @app.post("/api/draft")
    def draft(body: ActorBody | None = None) -> JSONResponse:
        body = body or ActorBody()
        with store.lock:
            session = store.load()
            if (refused := guard(session, "draft", body.actor)):
                return refused
            version = session["version"]
            specs = _CONSTRAINTS.validate_python(session["confirmed"])
            resolved = resolve(scenario, specs)
            if isinstance(resolved, list):
                problems = [e.model_dump() for e in resolved]
                message = "; ".join(e.message for e in resolved)
                return respond(session, None, action="draft", actor=body.actor, status=422,
                               body={"error": message, "problems": problems}, detail=message)

        # The solve takes seconds; the lock is not held meanwhile.
        result = app.state.drafter(scenario, resolved)

        with store.lock:
            session = store.load()
            if session["version"] != version:
                return refuse(session, "draft", body.actor, 409, "The state changed while the draft was being built. Please try again.")
            before = dict(session)
            if result.roster is None:
                session.update(draft=None, state=State.CONFIRMED.value)
                store.save(session)
                message = ("No feasible roster under the hard rules: the confirmed constraints cannot be met "
                           "together with the staffing, certification, rest and leave rules. The system "
                           "will not relax any rule; adjust the constraints and try again.")
                return respond(before, session, action="draft", actor=body.actor,
                               detail=f"solver {result.status}",
                               body={"solver_status": result.status, "message": message})
            base = check(scenario, result.roster)
            request_violations = check_requests(scenario, result.roster, resolved)
            ok = base.ok and not request_violations
            session.update(
                state=State.SCHEDULE_DRAFTED.value,
                approver=None,
                draft={
                    "solver_status": result.status,
                    "ok": ok,
                    "rows": _roster_rows(scenario, result.roster),
                    "violations": [v.model_dump(mode="json") for v in base.violations],
                    "request_violations": [v.model_dump(mode="json") for v in request_violations],
                    "cross_station": len(base.review_flags),
                    "coverage": base.metrics.coverage,
                    "dates": [d.isoformat() for d in scenario.dates],
                    "units": [{"id": u.id, "shift_types": [s.value for s in u.shift_types]}
                              for u in scenario.units],
                },
            )
            store.save(session)
            return respond(before, session, action="draft", actor=body.actor,
                           detail=f"solver {result.status}, checker {'ok' if ok else 'FAILED'}")

    @app.post("/api/approve")
    def approve(body: ApproveBody) -> JSONResponse:
        approver = body.approver.strip()
        with store.lock:
            session = store.load()
            if (refused := guard(session, "approve", approver or None)):
                return refused
            if not approver:
                return refuse(session, "approve", None, 422, "Approval requires the approver's name.")
            if not (session["draft"] and session["draft"]["ok"]):
                return refuse(session, "approve", approver, 409,
                              "A draft that failed the checker cannot be approved. Fix the constraints and build a new draft.")
            before = dict(session)
            session.update(state=State.APPROVED.value, approver=approver)
            store.save(session)
            return respond(before, session, action="approve", actor=approver,
                           detail=f"approved by {approver}")

    @app.post("/api/publish")
    def publish(body: ActorBody | None = None) -> JSONResponse:
        body = body or ActorBody()
        with store.lock:
            session = store.load()
            state = State(session["state"])
            if state != State.APPROVED:
                return refuse(session, "publish", body.actor, 403,
                              f"Human approval required before publishing. Current state is {state.value}; "
                              "a supervisor must approve the draft roster first.")
            if not (session["draft"] and session["draft"]["ok"]):  # defense in depth
                return refuse(session, "publish", body.actor, 403, "The draft did not pass the checker and cannot be published.")
            before = dict(session)
            session.update(state=State.PUBLISHED.value)
            store.save(session)
            return respond(before, session, action="publish", actor=body.actor,
                           detail=f"published, approved by {session['approver']}")

    @app.post("/api/cancel")
    def cancel(body: ActorBody | None = None) -> JSONResponse:
        body = body or ActorBody()
        with store.lock:
            session = store.load()
            if (refused := guard(session, "cancel", body.actor)):
                return refused
            before = dict(session)
            session.update(state=State.CANCELLED.value)
            store.save(session)
            return respond(before, session, action="cancel", actor=body.actor)

    @app.post("/api/reset")
    def reset(body: ActorBody | None = None) -> JSONResponse:
        body = body or ActorBody()
        with store.lock:
            session = store.load()
            if (refused := guard(session, "reset", body.actor)):
                return refused
            fresh = _new_session(session["round"] + 1)
            fresh["version"] = session["version"]
            store.save(fresh)
            return respond(session, fresh, action="reset", actor=body.actor, text=None)

    return app


def __getattr__(name: str) -> Any:
    """`uvicorn app.main:app` builds the app on first access, so importing this
    module (as the tests do) creates no files."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
