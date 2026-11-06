import subprocess
import sys
from types import SimpleNamespace

import groq
import httpx
import pytest
from google import genai
from google.genai import errors as genai_errors

import core.llm
from core.llm import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    BackendConfigError,
    BackendError,
    GeminiBackend,
    GroqBackend,
    MockBackend,
    get_backend,
)

SCHEMA = {"type": "object", "properties": {}}
FAKE_KEY = "fake-key-not-real"


class _FakeGeminiClient:
    instances: list = []
    error: Exception | None = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.requests = []
        self.models = self
        type(self).instances.append(self)

    def generate_content(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return SimpleNamespace(
            text='{"ok": true}', usage_metadata=SimpleNamespace(total_token_count=123)
        )


class _FakeGroqClient:
    instances: list = []
    error: Exception | None = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.requests = []
        self.chat = SimpleNamespace(completions=self)
        type(self).instances.append(self)

    def create(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(total_tokens=45),
        )


@pytest.fixture
def fake_gemini(monkeypatch):
    monkeypatch.setattr(_FakeGeminiClient, "instances", [])
    monkeypatch.setattr(_FakeGeminiClient, "error", None)
    monkeypatch.setattr(genai, "Client", _FakeGeminiClient)
    return _FakeGeminiClient


@pytest.fixture
def fake_groq(monkeypatch):
    monkeypatch.setattr(_FakeGroqClient, "instances", [])
    monkeypatch.setattr(_FakeGroqClient, "error", None)
    monkeypatch.setattr(groq, "Groq", _FakeGroqClient)
    return _FakeGroqClient


@pytest.fixture
def clean_env(monkeypatch):
    """Isolate from the developer's real environment and .env file."""
    monkeypatch.setattr(core.llm, "load_dotenv", lambda: None)
    for name in ("LLM_BACKEND", "GEMINI_API_KEY", "GROQ_API_KEY", "GEMINI_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_gemini_sends_model_system_user_and_schema(fake_gemini):
    backend = GeminiBackend(FAKE_KEY, model="some-model")
    assert backend.complete_json("sys", "usr", SCHEMA) == '{"ok": true}'
    client = fake_gemini.instances[0]
    assert client.kwargs["api_key"] == FAKE_KEY
    assert client.kwargs["http_options"].retry_options is None
    request = client.requests[0]
    assert request["model"] == "some-model"
    assert request["contents"] == "usr"
    config = request["config"]
    assert config.system_instruction == "sys"
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == SCHEMA
    assert config.temperature == 0
    assert backend.last_total_tokens == 123


def test_gemini_empty_reply_becomes_empty_text(fake_gemini, monkeypatch):
    backend = GeminiBackend(FAKE_KEY)
    empty = SimpleNamespace(text=None, usage_metadata=None)
    monkeypatch.setattr(_FakeGeminiClient, "generate_content", lambda self, **_: empty)
    assert backend.complete_json("s", "u", SCHEMA) == ""


@pytest.mark.parametrize(
    "error,kind",
    [
        (genai_errors.ClientError(429, {"error": {"message": "quota"}}), "rate_limited"),
        (genai_errors.ClientError(400, {"error": {"message": "bad"}}), "unavailable"),
        (genai_errors.ServerError(503, {"error": {"message": "down"}}), "unavailable"),
        (RuntimeError("connection lost"), "unavailable"),
    ],
)
def test_gemini_errors_are_mapped(fake_gemini, monkeypatch, error, kind):
    monkeypatch.setattr(_FakeGeminiClient, "error", error)
    with pytest.raises(BackendError) as raised:
        GeminiBackend(FAKE_KEY).complete_json("s", "u", SCHEMA)
    assert raised.value.kind == kind
    assert raised.value.__cause__ is None


def test_groq_sends_model_messages_and_strict_schema(fake_groq):
    backend = GroqBackend(FAKE_KEY, model="some-model")
    assert backend.complete_json("sys", "usr", SCHEMA) == '{"ok": true}'
    client = fake_groq.instances[0]
    assert client.kwargs["api_key"] == FAKE_KEY
    assert client.kwargs["max_retries"] == 0
    request = client.requests[0]
    assert request["model"] == "some-model"
    assert request["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    json_schema = request["response_format"]["json_schema"]
    assert request["response_format"]["type"] == "json_schema"
    assert json_schema["strict"] is True
    assert json_schema["schema"] == SCHEMA
    assert backend.last_total_tokens == 45


def _groq_status_error(error_type, status):
    request = httpx.Request("POST", "https://example.invalid")
    return error_type(
        "provider detail", response=httpx.Response(status, request=request), body=None
    )


@pytest.mark.parametrize(
    "make_error,kind",
    [
        (lambda: _groq_status_error(groq.RateLimitError, 429), "rate_limited"),
        (lambda: _groq_status_error(groq.BadRequestError, 400), "unavailable"),
        (lambda: RuntimeError("connection lost"), "unavailable"),
    ],
)
def test_groq_errors_are_mapped(fake_groq, monkeypatch, make_error, kind):
    monkeypatch.setattr(_FakeGroqClient, "error", make_error())
    with pytest.raises(BackendError) as raised:
        GroqBackend(FAKE_KEY).complete_json("s", "u", SCHEMA)
    assert raised.value.kind == kind
    assert raised.value.__cause__ is None


def test_default_backend_is_gemini(clean_env, fake_gemini):
    clean_env.setenv("GEMINI_API_KEY", FAKE_KEY)
    backend = get_backend()
    assert isinstance(backend, GeminiBackend)
    backend.complete_json("s", "u", SCHEMA)
    assert fake_gemini.instances[0].requests[0]["model"] == DEFAULT_GEMINI_MODEL


def test_env_switches_to_groq(clean_env, fake_groq):
    clean_env.setenv("LLM_BACKEND", "groq")
    clean_env.setenv("GROQ_API_KEY", FAKE_KEY)
    backend = get_backend()
    assert isinstance(backend, GroqBackend)
    backend.complete_json("s", "u", SCHEMA)
    assert fake_groq.instances[0].requests[0]["model"] == DEFAULT_GROQ_MODEL


def test_argument_overrides_env(clean_env, fake_groq):
    clean_env.setenv("LLM_BACKEND", "gemini")
    clean_env.setenv("GROQ_API_KEY", FAKE_KEY)
    assert isinstance(get_backend("groq"), GroqBackend)


def test_model_can_be_overridden(clean_env, fake_gemini):
    clean_env.setenv("GEMINI_API_KEY", FAKE_KEY)
    clean_env.setenv("GEMINI_MODEL", "other-model")
    get_backend().complete_json("s", "u", SCHEMA)
    assert fake_gemini.instances[0].requests[0]["model"] == "other-model"


@pytest.mark.parametrize(
    "name,variable", [("gemini", "GEMINI_API_KEY"), ("groq", "GROQ_API_KEY")]
)
def test_missing_key_is_a_config_error_not_a_mock(clean_env, name, variable):
    with pytest.raises(BackendConfigError, match=variable):
        get_backend(name)


def test_blank_key_counts_as_missing(clean_env):
    clean_env.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(BackendConfigError):
        get_backend()


@pytest.mark.parametrize("name", ["mock", "openai", "nope"])
def test_unknown_backend_is_rejected(clean_env, name):
    with pytest.raises(BackendConfigError):
        get_backend(name)


def test_mock_plays_back_records_and_raises():
    mock = MockBackend("first", BackendError("rate_limited"))
    assert mock.complete_json("s", "u", SCHEMA) == "first"
    with pytest.raises(BackendError):
        mock.complete_json("s", "u", SCHEMA)
    with pytest.raises(BackendError):  # script exhausted
        mock.complete_json("s", "u", SCHEMA)
    assert [call.user for call in mock.calls] == ["u", "u", "u"]


def test_parser_and_mock_do_not_load_provider_sdks():
    code = (
        "import sys, core.parser, core.llm; "
        "core.llm.MockBackend('x').complete_json('s', 'u', {}); "
        "sys.exit(any(m == 'groq' or m.startswith('google.genai') for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
