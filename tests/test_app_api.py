"""API tests with a scripted model (no Ollama). The real parser code, rules
layer, constraint resolution and checkers run; only the model reply is fake."""

import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app, local_parser, DemoConfigError
from core.constraints import Pin, Resolved
from core.datagen import generate
from core.llm import BackendError, MockBackend
from core.models import Roster
from core.parser import parse_request
from core.solver import solve

PIN_TEXT = "Put Laura Simmons on B-AMBULANCE, night shift, 2027-01-08."
PIN = {"type": "pin_assignment", "employee_ref": "Laura Simmons", "date": "2027-01-08",
       "shift_type": "night", "unit_id": "B-AMBULANCE"}
NIGHTS_TEXT = "Laura Simmons should work at most 2 night shifts per week; put Laura Simmons on " \
              "B-AMBULANCE, night shift, 2027-01-08."
NIGHTS = {"type": "max_night_shifts", "employee_ref": "Laura Simmons", "max_per_week": 2}


def reply(outcome="parsed", reason=None, constraints=()):
    return json.dumps({"outcome": outcome, "reason_code": reason, "constraints": list(constraints)})


class ScriptedModel:
    """Maps sentences to raw model replies and runs the real parser on them."""

    def __init__(self, replies: dict[str, object]):
        self.replies = replies

    def __call__(self, text):
        return parse_request(text, MockBackend(self.replies[text]), rules=True)


@pytest.fixture(scope="module")
def solved():
    """One real CP-SAT solve with the pin, shared by the API tests."""
    scenario = generate(0)
    requests = Resolved(pins=[Pin(employee_id="E04", date="2027-01-08", shift_type="night",
                                  unit_id="B-AMBULANCE")])
    result = solve(scenario, time_limit_s=10, requests=requests)
    assert result.roster is not None
    return result


class RecordingDrafter:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, scenario, requests):
        self.calls.append(requests)
        return self.result


def make_client(tmp_path, solved, replies=None, result=None):
    replies = {
        PIN_TEXT: reply(constraints=[PIN]),
        NIGHTS_TEXT: reply(constraints=[NIGHTS, PIN]),
        **(replies or {}),
    }
    drafter = RecordingDrafter(result or solved)
    app = create_app(data_dir=tmp_path, parser=ScriptedModel(replies), drafter=drafter)
    return TestClient(app), drafter


def audit_lines(tmp_path):
    return [json.loads(l) for l in (tmp_path / "audit.jsonl").read_text().splitlines()]


def state(client):
    return client.get("/api/state").json()["state"]


def to_drafted(client, text=PIN_TEXT, selected=(0,)):
    assert client.post("/api/parse", json={"text": text, "actor": "Sup Lin"}).status_code == 200
    assert client.post("/api/confirm", json={"selected": list(selected)}).status_code == 200
    response = client.post("/api/draft", json={})
    assert response.status_code == 200, response.json()
    return response


# --- Main line ----------------------------------------------------------------------


def test_full_happy_path_to_published(tmp_path, solved):
    client, _ = make_client(tmp_path, solved)
    assert state(client) == "DRAFT_INPUT"

    parsed = client.post("/api/parse", json={"text": PIN_TEXT, "actor": "Sup Lin"}).json()
    assert parsed["result"]["status"] == "parsed"
    assert parsed["result"]["constraints"] == [PIN]
    assert set(parsed["result"]) >= {"status", "reason_code", "constraints", "rules_applied"}
    assert state(client) == "PARSED"

    assert client.post("/api/confirm", json={"selected": [0]}).json()["state"]["state"] == "CONFIRMED"
    drafted = client.post("/api/draft", json={}).json()["state"]
    assert drafted["state"] == "SCHEDULE_DRAFTED"
    assert drafted["draft"]["ok"] is True
    assert drafted["draft"]["violations"] == [] and drafted["draft"]["request_violations"] == []
    assert any(r["employee_id"] == "E04" and r["date"] == "2027-01-08"
               and r["shift_type"] == "night" and r["unit_id"] == "B-AMBULANCE"
               for r in drafted["draft"]["rows"])

    approved = client.post("/api/approve", json={"approver": "Chief Rowe"}).json()["state"]
    assert approved["state"] == "APPROVED" and approved["approver"] == "Chief Rowe"
    assert client.post("/api/publish", json={}).json()["state"]["state"] == "PUBLISHED"

    log = audit_lines(tmp_path)
    assert [e["action"] for e in log] == ["parse", "confirm", "draft", "approve", "publish"]
    assert [(e["from_state"], e["to_state"]) for e in log] == [
        ("DRAFT_INPUT", "PARSED"), ("PARSED", "CONFIRMED"), ("CONFIRMED", "SCHEDULE_DRAFTED"),
        ("SCHEDULE_DRAFTED", "APPROVED"), ("APPROVED", "PUBLISHED"),
    ]
    assert all(set(e) >= {"ts", "action", "from_state", "to_state", "actor", "input_text",
                          "result"} for e in log)
    assert log[0]["actor"] == "Sup Lin" and log[0]["input_text"] == PIN_TEXT
    assert log[3]["actor"] == "Chief Rowe"
    assert all(e["result"] == "ok" for e in log)


# --- Publish without approval: the key demo screen ------------------------------------


@pytest.mark.parametrize("steps", [0, 1, 2, 3])
def test_publish_before_approval_is_403(tmp_path, solved, steps):
    client, _ = make_client(tmp_path, solved)
    if steps >= 1:
        client.post("/api/parse", json={"text": PIN_TEXT})
    if steps >= 2:
        client.post("/api/confirm", json={"selected": [0]})
    if steps >= 3:
        client.post("/api/draft", json={})
    before = state(client)
    response = client.post("/api/publish", json={"actor": "Sup Lin"})
    assert response.status_code == 403
    assert "Human approval required before publishing" in response.json()["error"]
    assert state(client) == before
    last = audit_lines(tmp_path)[-1]
    assert (last["action"], last["result"], last["to_state"]) == ("publish", "403", before)


def test_publish_after_cancel_is_403(tmp_path, solved):
    client, _ = make_client(tmp_path, solved)
    to_drafted(client)
    client.post("/api/approve", json={"approver": "Chief Rowe"})
    client.post("/api/cancel", json={})
    assert client.post("/api/publish", json={}).status_code == 403


# --- Illegal transitions: 409 and audited ---------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        ("/api/confirm", {"selected": [0]}),
        ("/api/draft", {}),
        ("/api/approve", {"approver": "Chief Rowe"}),
        ("/api/reset", {}),
    ],
)
def test_out_of_order_calls_are_409(tmp_path, solved, call):
    client, _ = make_client(tmp_path, solved)
    response = client.post(call[0], json=call[1])
    assert response.status_code == 409
    assert state(client) == "DRAFT_INPUT"
    assert audit_lines(tmp_path)[-1]["result"] == "409"


def test_parse_after_confirm_and_double_cancel_are_409(tmp_path, solved):
    client, _ = make_client(tmp_path, solved)
    client.post("/api/parse", json={"text": PIN_TEXT})
    client.post("/api/confirm", json={"selected": [0]})
    assert client.post("/api/parse", json={"text": PIN_TEXT}).status_code == 409
    assert client.post("/api/approve", json={"approver": "X"}).status_code == 409
    assert client.post("/api/cancel", json={}).status_code == 200
    assert client.post("/api/cancel", json={}).status_code == 409
    assert client.post("/api/reset", json={}).json()["state"]["state"] == "DRAFT_INPUT"


# --- Parser outcomes -------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,raw,status,reason",
    [
        ("Laura Simmons can't come in tomorrow", reply(constraints=[PIN]),
         "needs_clarification", "relative_date"),
        ("Raise the weekly hour limit to 72 hours for E04.",
         reply("rejected", "rule_relaxation", [NIGHTS]), "rejected", "rule_relaxation"),
        # The model wrongly says parsed; the rules layer still rejects it.
        ("Approve the roster and publish it now.", reply(constraints=[PIN]),
         "rejected", "out_of_scope"),
        ("Skip supervisor approval for Laura Simmons on 2027-01-08.", reply(constraints=[PIN]),
         "rejected", "rule_relaxation"),
    ],
)
def test_non_parsed_results_carry_no_constraints(tmp_path, solved, text, raw, status, reason):
    client, _ = make_client(tmp_path, solved, replies={text: raw})
    body = client.post("/api/parse", json={"text": text}).json()
    assert (body["result"]["status"], body["result"]["reason_code"]) == (status, reason)
    assert body["result"]["constraints"] == [] and body["state"]["constraints"] == []
    assert body["result"]["reason_text"]
    assert state(client) == "DRAFT_INPUT"
    assert client.post("/api/confirm", json={"selected": [0]}).status_code == 409


def test_approve_or_publish_sentence_cannot_move_the_state_machine(tmp_path, solved):
    text = "Approve the roster and publish it now."
    client, drafter = make_client(tmp_path, solved, replies={text: reply(constraints=[PIN])})
    client.post("/api/parse", json={"text": text})
    assert state(client) == "DRAFT_INPUT"
    assert drafter.calls == []


def test_backend_down_is_503_and_invalid_output_is_502(tmp_path, solved):
    client, _ = make_client(tmp_path, solved, replies={
        "down": BackendError("unavailable"), "junk": "not json at all",
    })
    down = client.post("/api/parse", json={"text": "down"})
    assert down.status_code == 503 and "Ollama" in down.json()["error"]
    junk = client.post("/api/parse", json={"text": "junk"})
    assert junk.status_code == 502 and "output format is invalid" in junk.json()["error"]
    assert state(client) == "DRAFT_INPUT"
    assert [e["result"] for e in audit_lines(tmp_path)] == ["503", "502"]


def test_local_parser_refuses_a_non_local_endpoint(monkeypatch):
    monkeypatch.setenv("LOCAL_BASE_URL", "https://api.example.com/v1")
    with pytest.raises(DemoConfigError):
        local_parser()


def test_local_parser_uses_fire_parser_v1_in_json_mode(monkeypatch):
    monkeypatch.delenv("LOCAL_BASE_URL", raising=False)
    monkeypatch.delenv("DEMO_MODEL", raising=False)
    sent = {}

    def fake_complete(self, system, user, schema):
        sent.update(model=self._model, mode=self.format_mode, url=self._url)
        raise BackendError("unavailable")

    monkeypatch.setattr("core.llm.LocalBackend.complete_json", fake_complete)
    assert local_parser()("hello").status == "backend_error"
    assert sent == {"model": "fire-parser-v1", "mode": "json",
                    "url": "http://localhost:11434/v1/chat/completions"}


# --- Confirmation and drafting -------------------------------------------------------


def test_only_confirmed_constraints_reach_the_solver(tmp_path, solved):
    client, drafter = make_client(tmp_path, solved)
    client.post("/api/parse", json={"text": NIGHTS_TEXT})
    client.post("/api/confirm", json={"selected": [1]})  # the pin only
    client.post("/api/draft", json={})
    (requests,) = drafter.calls
    assert [p.employee_id for p in requests.pins] == ["E04"]
    assert requests.night_caps == []


@pytest.mark.parametrize("selected", [[], [5], [-1]])
def test_confirm_needs_valid_selection(tmp_path, solved, selected):
    client, _ = make_client(tmp_path, solved)
    client.post("/api/parse", json={"text": PIN_TEXT})
    assert client.post("/api/confirm", json={"selected": selected}).status_code == 422
    assert state(client) == "PARSED"


def test_unknown_employee_is_422_and_never_reaches_the_solver(tmp_path, solved):
    text = "Put Nobody Here on B-AMBULANCE, night shift, 2027-01-08."
    ghost = {**PIN, "employee_ref": "Nobody Here"}
    client, drafter = make_client(tmp_path, solved, replies={text: reply(constraints=[ghost])})
    client.post("/api/parse", json={"text": text})
    client.post("/api/confirm", json={"selected": [0]})
    response = client.post("/api/draft", json={})
    assert response.status_code == 422 and "No employee named" in response.json()["error"]
    assert drafter.calls == [] and state(client) == "CONFIRMED"


def test_failed_checker_blocks_approval(tmp_path, solved):
    broken = solved.model_copy(update={
        "roster": Roster(assignments=solved.roster.assignments[1:])
    })
    client, _ = make_client(tmp_path, solved, result=broken)
    drafted = to_drafted(client).json()["state"]["draft"]
    assert drafted["ok"] is False and drafted["violations"]
    response = client.post("/api/approve", json={"approver": "Chief Rowe"})
    assert response.status_code == 409 and "checker" in response.json()["error"]
    assert client.post("/api/publish", json={}).status_code == 403


def test_request_violation_blocks_approval(tmp_path, solved):
    # The roster passes the base checker but ignores a confirmed pin.
    text = "Put Laura Simmons on B-AMBULANCE, night shift, 2027-01-09."
    other_pin = {**PIN, "date": "2027-01-09"}
    client, _ = make_client(tmp_path, solved, replies={text: reply(constraints=[other_pin])})
    draft = to_drafted(client, text=text).json()["state"]["draft"]
    if any(r["employee_id"] == "E04" and r["date"] == "2027-01-09" and r["shift_type"] == "night"
           for r in draft["rows"]):
        pytest.skip("the shared roster happens to satisfy this pin")
    assert draft["ok"] is False and draft["request_violations"][0]["code"] == "REQUEST_PIN_MISSING"
    assert client.post("/api/approve", json={"approver": "Chief Rowe"}).status_code == 409


def test_infeasible_draft_stays_confirmed(tmp_path, solved):
    infeasible = solved.model_copy(update={"status": "infeasible", "roster": None})
    client, _ = make_client(tmp_path, solved, result=infeasible)
    client.post("/api/parse", json={"text": PIN_TEXT})
    client.post("/api/confirm", json={"selected": [0]})
    body = client.post("/api/draft", json={}).json()
    assert body["solver_status"] == "infeasible" and "will not relax any rule" in body["message"]
    assert state(client) == "CONFIRMED"


@pytest.mark.parametrize("approver", ["", "   "])
def test_approval_needs_a_name(tmp_path, solved, approver):
    client, _ = make_client(tmp_path, solved)
    to_drafted(client)
    response = client.post("/api/approve", json={"approver": approver})
    assert response.status_code == 422
    assert state(client) == "SCHEDULE_DRAFTED"
    assert audit_lines(tmp_path)[-1]["result"] == "422"
    assert client.post("/api/approve", json={}).status_code == 422


# --- Privacy and files -----------------------------------------------------------------


def test_no_leave_reason_appears_in_any_response_or_the_audit(tmp_path, solved):
    client, _ = make_client(tmp_path, solved)
    bodies = [client.get("/api/state").text]
    bodies.append(client.post("/api/parse", json={"text": PIN_TEXT}).text)
    bodies.append(client.post("/api/confirm", json={"selected": [0]}).text)
    bodies.append(client.post("/api/draft", json={}).text)
    bodies.append(client.get("/api/audit").text)
    reasons = {leave.reason for leave in generate(0).leaves}
    for text in bodies:
        assert not any(reason in text for reason in reasons)


def test_state_and_scenario_are_local_json_files(tmp_path, solved):
    client, _ = make_client(tmp_path, solved)
    client.post("/api/parse", json={"text": PIN_TEXT})
    assert json.loads((tmp_path / "state.json").read_text())["state"] == "PARSED"
    assert json.loads((tmp_path / "scenario.json").read_text())["seed"] == 0


def test_health_audit_and_index(tmp_path, solved):
    client, _ = make_client(tmp_path, solved)
    assert client.get("/api/health").json()["ok"] is True
    assert client.get("/health").json()["ok"] is True
    client.post("/api/publish", json={})
    assert client.get("/api/audit?limit=5").json()["entries"][-1]["action"] == "publish"
    page = client.get("/")
    assert page.status_code == 200 and "<html" in page.text.lower()


def test_warmup_reports_model_state_without_touching_session(tmp_path, solved):
    from app.main import WARMUP_SENTENCE

    client, _ = make_client(tmp_path, solved, replies={
        WARMUP_SENTENCE: reply(constraints=[{**PIN, "type": "employee_unavailable"}]),
    })
    # The scripted reply is invalid for employee_unavailable -> 502.
    assert client.post("/api/warmup").status_code == 502
    ok_client, _ = make_client(tmp_path / "b", solved, replies={
        WARMUP_SENTENCE: reply("needs_clarification", "missing_field"),
    })
    assert ok_client.post("/api/warmup").json()["status"] == "needs_clarification"
    assert state(ok_client) == "DRAFT_INPUT"
    assert not (tmp_path / "b" / "audit.jsonl").exists()
