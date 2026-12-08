import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app, load_roster_names
from app.people import load_demo_scenario
from core.datagen import generate
from core.llm import MockBackend
from core.parser import parse_request

DEMO = load_demo_scenario()
PRESET = DEMO["presets"][3]  # P4, pin
LIVE_BLOCK = DEMO["live"][1]


def reply(outcome="parsed", reason=None, constraints=()):
    return json.dumps({"outcome": outcome, "reason_code": reason, "constraints": list(constraints)})


class Scripted:
    def __init__(self, replies):
        self.replies = replies

    def __call__(self, text):
        return parse_request(text, MockBackend(self.replies[text]), rules=True)


@pytest.fixture
def client(tmp_path):
    replies = {p["sentence"]: reply(constraints=p["expected"]["constraints"]) for p in DEMO["presets"]}
    replies[LIVE_BLOCK["sentence"]] = reply(constraints=[PRESET["expected"]["constraints"][0]])
    s = generate(0)

    class FakeResult:  # draft details are covered elsewhere; any roster works here
        status, roster = "infeasible", None

    app = create_app(data_dir=tmp_path, parser=Scripted(replies), drafter=lambda sc, r: FakeResult())
    return TestClient(app), tmp_path


def rows(client):
    return {e["id"]: e for e in client.get("/api/employees").json()["employees"]}


def test_staff_list_is_the_synthetic_25_with_fields(client):
    c, _ = client
    body = c.get("/api/employees").json()
    assert body["count"] == 25 and body["loaded"] is False
    assert body["period"] == {"start": "2027-01-04", "end": "2027-01-31"}
    assert all(set(e) >= {"id", "name", "home_station", "certs", "status"} for e in body["employees"])
    assert all(e["status"] == "none" for e in body["employees"])
    assert {e.id for e in generate(0).employees} == {e["id"] for e in body["employees"]}
    assert {e["id"]: e["name"] for e in body["employees"]} == load_roster_names()


def test_load_demo_shows_presets_and_live_slots(client):
    c, _ = client
    assert c.post("/api/demo/load", json={}).status_code == 200
    r = rows(c)
    presets = [e for e in r.values() if e["status"] == "preset_ready"]
    slots = [e for e in r.values() if e["status"] == "live_slot"]
    assert 5 <= len(presets) <= 8 and len(slots) == 2
    assert all(e["source_label"] == "Preset" and e["sentence"] for e in presets)
    types = {c["type"] for p in DEMO["presets"] for c in p["expected"]["constraints"]}
    assert types == {"employee_unavailable", "max_night_shifts", "pin_assignment", "shift_preference"}
    assert len(c.get("/api/employees").json()["live"]) == 2


def test_preset_click_parse_is_audited_as_preset_and_status_moves(client):
    c, path = client
    c.post("/api/demo/load", json={})
    body = c.post("/api/parse", json={"text": PRESET["sentence"], "employee_id": PRESET["employee_id"],
                                       "preset_id": PRESET["id"]}).json()
    assert body["origin"]["source"] == "preset" and body["preset_match"] is True
    assert rows(c)[PRESET["employee_id"]]["status_label"] == "Awaiting confirmation"
    c.post("/api/confirm", json={"selected": [0]})
    assert rows(c)[PRESET["employee_id"]]["status_label"] == "Confirmed"
    log = [json.loads(l) for l in (path / "audit.jsonl").read_text().splitlines()]
    assert log[-1]["request_source"] == "preset" and PRESET["employee_id"] in log[-1]["request_employees"]


def test_edited_preset_text_counts_as_live(client):
    c, _ = client
    c.post("/api/demo/load", json={})
    text = PRESET["sentence"]
    edited = text.replace(".", " ")
    c.app.state.parser.replies[edited] = c.app.state.parser.replies[text]
    body = c.post("/api/parse", json={"text": edited, "employee_id": PRESET["employee_id"],
                                       "preset_id": PRESET["id"]}).json()
    assert body["origin"]["source"] == "live" and body["preset_match"] is None


def test_blocked_live_request_is_rejected_and_marked(client):
    c, path = client
    c.post("/api/demo/load", json={})
    body = c.post("/api/parse", json={"text": LIVE_BLOCK["sentence"],
                                       "employee_id": LIVE_BLOCK["employee_id"]}).json()
    assert body["result"]["status"] == "rejected" and body["result"]["constraints"] == []
    assert rows(c)[LIVE_BLOCK["employee_id"]]["status_label"] == "Rejected"
    last = json.loads((path / "audit.jsonl").read_text().splitlines()[-1])
    assert last["request_source"] == "live" and last["request_employees"] == [LIVE_BLOCK["employee_id"]]


def test_load_demo_mid_round_is_409(client):
    c, _ = client
    c.post("/api/parse", json={"text": PRESET["sentence"]})
    assert c.post("/api/demo/load", json={}).status_code == 409
