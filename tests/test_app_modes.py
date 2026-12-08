"""PARSER_MODE (live | precomputed), the model host allowlist and /health."""

import json

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.main import (
    PRECOMPUTED_MISS,
    PRECOMPUTED_PATH,
    DemoConfigError,
    allowed_model_hosts,
    create_app,
    load_precomputed,
    local_parser,
    parser_mode,
)
from app.people import load_demo_scenario
from core.llm import BackendError

DEMO = load_demo_scenario()
ENV = ("PARSER_MODE", "ALLOWED_MODEL_HOSTS", "LOCAL_BASE_URL", "OLLAMA_URL", "DEMO_MODEL")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


class FinishedDraft:
    status, roster = "infeasible", None


def client(tmp_path, mode):
    return TestClient(create_app(data_dir=tmp_path, mode=mode,
                                 drafter=lambda s, r: FinishedDraft()))


# --- /health ----------------------------------------------------------------------


@pytest.mark.parametrize("mode,model", [("live", "fire-parser-v1"), ("precomputed", None)])
def test_health_reports_mode(tmp_path, mode, model):
    c = client(tmp_path, mode)
    assert c.get("/health").json() == {"ok": True, "parser_mode": mode, "model": model}
    assert c.get("/api/health").json()["parser_mode"] == mode


def test_parser_mode_comes_from_env(clean_env):
    assert parser_mode() == "live"
    clean_env.setenv("PARSER_MODE", "Precomputed")
    assert parser_mode() == "precomputed"
    clean_env.setenv("PARSER_MODE", "magic")
    with pytest.raises(DemoConfigError):
        parser_mode()


def test_module_level_app_is_lazy_and_uses_env(tmp_path, clean_env):
    clean_env.setenv("PARSER_MODE", "precomputed")
    clean_env.setenv("DEMO_DATA_DIR", str(tmp_path))
    main.__dict__.pop("app", None)
    try:
        assert TestClient(main.app).get("/health").json()["parser_mode"] == "precomputed"
    finally:
        main.__dict__.pop("app", None)


# --- Precomputed mode -------------------------------------------------------------


def test_precomputed_file_covers_every_demo_sentence():
    table = load_precomputed()
    needed = [p["sentence"] for p in DEMO["presets"]]
    needed += [s for item in DEMO["live"] for s in (item["sentence"], item["backup"])]
    needed.append(main.WARMUP_SENTENCE)
    assert [s for s in needed if s not in table] == []
    meta = json.loads(PRECOMPUTED_PATH.read_text())["meta"]
    assert meta["model"] == "fire-parser-v1" and meta["format_mode"] == "json"


def test_precomputed_presets_match_their_expected_parse():
    table = load_precomputed()
    for preset in DEMO["presets"]:
        got = table[preset["sentence"]].model_dump(mode="json")
        assert got["status"] == preset["expected"]["status"]
        key = lambda cs: sorted(json.dumps(c, sort_keys=True) for c in cs)  # noqa: E731
        assert key(got["constraints"]) == key(preset["expected"]["constraints"])


def test_precomputed_parse_runs_the_workflow_without_a_model(tmp_path):
    c = client(tmp_path, "precomputed")
    preset = DEMO["presets"][3]
    body = c.post("/api/parse", json={"text": "  " + preset["sentence"].replace(" ", "  ") + " "}).json()
    assert body["result"]["status"] == "parsed" and body["state"]["state"] == "PARSED"
    blocked = DEMO["live"][1]["sentence"]
    c2 = client(tmp_path / "b", "precomputed")
    assert c2.post("/api/parse", json={"text": blocked}).json()["result"]["status"] == "rejected"


def test_unknown_sentence_in_precomputed_mode_is_422_with_clear_message(tmp_path):
    c = client(tmp_path, "precomputed")
    response = c.post("/api/parse", json={"text": "Put Bob on nights forever."})
    assert response.status_code == 422
    assert response.json()["error"] == PRECOMPUTED_MISS
    assert "Use PARSER_MODE=live" in PRECOMPUTED_MISS
    assert c.get("/api/state").json()["state"] == "DRAFT_INPUT"
    last = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert (last["action"], last["result"]) == ("parse", "422")


def test_precomputed_invalid_output_is_502_like_live(tmp_path):
    invalid = [s for s, r in load_precomputed().items() if r.reason_code == "invalid_model_output"]
    if not invalid:
        pytest.skip("no invalid output stored")
    c = client(tmp_path, "precomputed")
    assert c.post("/api/parse", json={"text": invalid[0]}).status_code == 502


def test_precomputed_warmup_needs_no_model(tmp_path):
    body = client(tmp_path, "precomputed").post("/api/warmup").json()
    assert body["parser_mode"] == "precomputed" and body["status"] == "parsed"


# --- Model host allowlist ---------------------------------------------------------


def test_default_allowlist_is_loopback_only():
    assert allowed_model_hosts() == {"localhost", "127.0.0.1", "::1"}


def test_compose_allowlist_accepts_the_ollama_service(clean_env, monkeypatch):
    clean_env.setenv("ALLOWED_MODEL_HOSTS", "localhost,127.0.0.1,::1,ollama")
    clean_env.setenv("OLLAMA_URL", "http://ollama:11434")
    sent = {}

    def fake(self, system, user, schema):
        sent["url"] = self._url
        raise BackendError("unavailable")

    monkeypatch.setattr("core.llm.LocalBackend.complete_json", fake)
    assert local_parser()("hello").status == "backend_error"
    assert sent["url"] == "http://ollama:11434/v1/chat/completions"


@pytest.mark.parametrize("url", [
    "http://ollama:11434",                 # not allowed unless listed
    "https://api.example.com",
    "http://10.0.0.5:11434",
    "http://ollama.evil.com:11434",
])
def test_unlisted_hosts_are_refused(clean_env, url):
    clean_env.setenv("OLLAMA_URL", url)
    with pytest.raises(DemoConfigError, match="not allowed"):
        local_parser()


@pytest.mark.parametrize("hosts", ["ollama,api.openai.com", "example.com", "localhost,10.0.0.5"])
def test_allowlist_cannot_be_widened_beyond_permitted_hosts(clean_env, hosts):
    clean_env.setenv("ALLOWED_MODEL_HOSTS", hosts)
    with pytest.raises(DemoConfigError, match="may only list"):
        allowed_model_hosts()


def test_bad_allowlist_fails_at_startup_in_live_mode(tmp_path, clean_env):
    clean_env.setenv("ALLOWED_MODEL_HOSTS", "api.openai.com")
    with pytest.raises(DemoConfigError):
        create_app(data_dir=tmp_path, mode="live")


def test_local_base_url_still_wins_and_is_checked(clean_env):
    clean_env.setenv("LOCAL_BASE_URL", "http://127.0.0.1:11434/v1")
    clean_env.setenv("OLLAMA_URL", "https://api.example.com")
    assert local_parser() is not None
    clean_env.setenv("LOCAL_BASE_URL", "https://api.example.com/v1")
    with pytest.raises(DemoConfigError):
        local_parser()
