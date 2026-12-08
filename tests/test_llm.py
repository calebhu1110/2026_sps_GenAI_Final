import json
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
    LocalBackend,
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
    for name in (
        "LLM_BACKEND",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "GEMINI_MODEL",
        "GROQ_MODEL",
        "LOCAL_BASE_URL",
        "LOCAL_MODEL",
        "LOCAL_MAX_TOKENS",
    ):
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


def test_gemini_runs_only_when_selected(clean_env, fake_gemini):
    clean_env.setenv("LLM_BACKEND", "gemini")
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
    clean_env.setenv("LLM_BACKEND", "gemini")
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
        get_backend("gemini")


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


# --- Local backend (OpenAI-compatible endpoint) -------------------------------

LOCAL_URL = "http://localhost:11434/v1"
_REAL_HTTPX_CLIENT = httpx.Client  # kept before any test patches httpx.Client
LOCAL_REPLY = {
    "choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}],
    "usage": {"total_tokens": 67},
}


class _FakeEndpoint:
    """An httpx transport that records requests instead of opening sockets."""

    def __init__(self, status=200, body=LOCAL_REPLY, error=None):
        self.requests: list[httpx.Request] = []
        self.status, self.body, self.error = status, body, error

    def handler(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        if isinstance(self.body, str):
            return httpx.Response(self.status, text=self.body)
        return httpx.Response(self.status, json=self.body)

    def client(self):
        return _REAL_HTTPX_CLIENT(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def local_env(clean_env, monkeypatch):
    """Configure the local backend and route its HTTP client to a fake endpoint."""
    clean_env.setenv("LOCAL_BASE_URL", LOCAL_URL)
    clean_env.setenv("LOCAL_MODEL", "qwen3:4b")
    endpoint = _FakeEndpoint()
    monkeypatch.setattr(core.llm.httpx, "Client", lambda **_: endpoint.client())
    return endpoint


def test_local_sends_openai_compatible_request():
    endpoint = _FakeEndpoint()
    backend = LocalBackend(LOCAL_URL + "/", "qwen3:4b", client=endpoint.client())
    assert backend.complete_json("sys", "usr", SCHEMA) == '{"ok": true}'
    request = endpoint.requests[0]
    assert request.method == "POST"
    assert str(request.url) == "http://localhost:11434/v1/chat/completions"
    assert "authorization" not in request.headers
    body = json.loads(request.content)
    assert body["model"] == "qwen3:4b"
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert body["temperature"] == 0
    assert body["max_tokens"] == 512
    assert body["stream"] is False
    assert backend.last_total_tokens == 67


def test_local_missing_usage_and_content():
    endpoint = _FakeEndpoint(body={"choices": [{"message": {"content": None}}]})
    backend = LocalBackend(LOCAL_URL, "m", client=endpoint.client())
    assert backend.complete_json("s", "u", SCHEMA) == ""
    assert backend.last_total_tokens is None


@pytest.mark.parametrize(
    "endpoint,kind",
    [
        (_FakeEndpoint(status=429, body={"error": "busy"}), "rate_limited"),
        (_FakeEndpoint(status=404, body={"error": "model not found"}), "unavailable"),
        (_FakeEndpoint(status=500, body={"error": "boom"}), "unavailable"),
        (_FakeEndpoint(body="not json"), "unavailable"),
        (_FakeEndpoint(body={"choices": []}), "unavailable"),
        (_FakeEndpoint(error=httpx.ConnectError("refused")), "unavailable"),
        (_FakeEndpoint(error=httpx.ReadTimeout("slow")), "unavailable"),
    ],
)
def test_local_errors_are_mapped(endpoint, kind):
    backend = LocalBackend(LOCAL_URL, "m", client=endpoint.client())
    with pytest.raises(BackendError) as raised:
        backend.complete_json("s", "u", SCHEMA)
    assert raised.value.kind == kind
    assert raised.value.__cause__ is None


def test_default_backend_is_local(local_env):
    backend = get_backend()
    assert isinstance(backend, LocalBackend)
    backend.complete_json("s", "u", SCHEMA)
    assert json.loads(local_env.requests[0].content)["model"] == "qwen3:4b"


def test_blank_backend_setting_means_local(local_env, monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "  ")
    assert isinstance(get_backend(), LocalBackend)


def test_default_does_not_use_third_party_keys(clean_env):
    """Having a Gemini key must not turn the default into Gemini."""
    clean_env.setenv("GEMINI_API_KEY", FAKE_KEY)
    clean_env.setenv("GROQ_API_KEY", FAKE_KEY)
    with pytest.raises(BackendConfigError, match="LOCAL_BASE_URL"):
        get_backend()


@pytest.mark.parametrize("missing", ["LOCAL_BASE_URL", "LOCAL_MODEL"])
def test_local_missing_setting_is_a_config_error(local_env, monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises(BackendConfigError, match=missing):
        get_backend("local")


@pytest.mark.parametrize("url", ["localhost:11434/v1", "ftp://host/v1", "http://"])
def test_local_rejects_malformed_url(local_env, monkeypatch, url):
    monkeypatch.setenv("LOCAL_BASE_URL", url)
    with pytest.raises(BackendConfigError, match="LOCAL_BASE_URL"):
        get_backend()


def test_local_mode_never_calls_third_party_backends(local_env, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("a third-party backend was created in local mode")

    monkeypatch.setattr(GeminiBackend, "__init__", forbidden)
    monkeypatch.setattr(GroqBackend, "__init__", forbidden)
    monkeypatch.setattr(genai, "Client", forbidden)
    monkeypatch.setattr(groq, "Groq", forbidden)
    get_backend().complete_json("s", "u", SCHEMA)
    assert len(local_env.requests) == 1


def test_local_mode_does_not_import_third_party_sdks():
    """In a fresh interpreter, the default local path parses a request end to end
    against a fake endpoint and never loads the Gemini or Groq SDK."""
    code = """
import os, sys, json, httpx
import core.llm, core.parser
core.llm.load_dotenv = lambda: None
for name in ("LLM_BACKEND", "GEMINI_API_KEY", "GROQ_API_KEY"):
    os.environ.pop(name, None)
os.environ["LOCAL_BASE_URL"] = "http://localhost:11434/v1"
os.environ["LOCAL_MODEL"] = "qwen3:4b"
reply = {"outcome": "needs_clarification", "constraints": [], "reason_code": "ambiguous"}
def handler(request):
    assert request.url.host == "localhost", request.url
    content = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]})
    return httpx.Response(200, text=content)
real_client = httpx.Client
core.llm.httpx.Client = lambda **_: real_client(transport=httpx.MockTransport(handler))
backend = core.llm.get_backend()
assert type(backend).__name__ == "LocalBackend"
result = core.parser.parse_request("Alex Kim cannot work on 2027-01-08.", backend)
assert result.status == "needs_clarification", result
loaded = [m for m in sys.modules if m == "groq" or m.startswith("groq.")
          or m.startswith("google.genai") or m == "openai" or m.startswith("openai.")]
sys.exit(f"third-party SDKs loaded: {loaded}" if loaded else 0)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_local_max_tokens_comes_from_env(local_env, monkeypatch):
    get_backend().complete_json("s", "u", SCHEMA)
    assert json.loads(local_env.requests[0].content)["max_tokens"] == 512
    monkeypatch.setenv("LOCAL_MAX_TOKENS", "256")
    get_backend().complete_json("s", "u", SCHEMA)
    assert json.loads(local_env.requests[1].content)["max_tokens"] == 256


@pytest.mark.parametrize("value", ["0", "-1", "abc", "1.5"])
def test_local_max_tokens_must_be_positive_integer(local_env, monkeypatch, value):
    monkeypatch.setenv("LOCAL_MAX_TOKENS", value)
    with pytest.raises(BackendConfigError, match="LOCAL_MAX_TOKENS"):
        get_backend()


# Format modes (local backend only)

_EXPECTED_DEFAULT_BODY = {
    "model": "m",
    "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
    "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "parse_output", "strict": True, "schema": SCHEMA},
    },
    "temperature": 0,
    "max_tokens": 512,
    "stream": False,
}


def _body(**kwargs):
    endpoint = _FakeEndpoint()
    LocalBackend(LOCAL_URL, "m", client=endpoint.client(), **kwargs).complete_json(
        "sys", "usr", SCHEMA
    )
    return json.loads(endpoint.requests[0].content)


def test_default_format_mode_sends_the_same_body_as_before():
    body = _body()
    assert body == _EXPECTED_DEFAULT_BODY
    assert list(body) == list(_EXPECTED_DEFAULT_BODY)
    assert _body(format_mode="schema") == body


def test_json_format_mode_sends_no_schema():
    body = _body(format_mode="json")
    assert body["response_format"] == {"type": "json_object"}
    assert "json_schema" not in json.dumps(body) and "properties" not in json.dumps(body)
    assert {k: v for k, v in body.items() if k != "response_format"} == {
        k: v for k, v in _EXPECTED_DEFAULT_BODY.items() if k != "response_format"
    }


def test_none_format_mode_sends_no_format_constraint():
    body = _body(format_mode="none")
    assert "response_format" not in body and "format" not in body
    assert body["messages"] == _EXPECTED_DEFAULT_BODY["messages"]


def test_unknown_format_mode_is_rejected():
    with pytest.raises(BackendConfigError):
        LocalBackend(LOCAL_URL, "m", format_mode="grammar")


@pytest.mark.parametrize("value,mode", [(None, "schema"), ("json", "json"), ("NONE", "none")])
# LOCAL_MODEL is qwen3:4b here, whose default is schema.
def test_format_mode_from_env(local_env, monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv("LOCAL_FORMAT_MODE", raising=False)
    else:
        monkeypatch.setenv("LOCAL_FORMAT_MODE", value)
    assert get_backend("local").format_mode == mode


def test_invalid_format_mode_env_is_an_error(local_env, monkeypatch):
    monkeypatch.setenv("LOCAL_FORMAT_MODE", "xml")
    with pytest.raises(BackendConfigError):
        get_backend("local")


def test_fire_parser_defaults_to_json_and_others_to_schema():
    assert LocalBackend(LOCAL_URL, "fire-parser-v1").format_mode == "json"
    assert LocalBackend(LOCAL_URL, "fire-parser-v1:latest").format_mode == "json"
    assert LocalBackend(LOCAL_URL, "llama3.2:3b").format_mode == "schema"
    assert LocalBackend(LOCAL_URL, "fire-parser-v1", format_mode="schema").format_mode == "schema"


def test_fire_parser_default_request_has_no_schema():
    endpoint = _FakeEndpoint()
    LocalBackend(LOCAL_URL, "fire-parser-v1", client=endpoint.client()).complete_json(
        "sys", "usr", SCHEMA
    )
    body = json.loads(endpoint.requests[0].content)
    assert body["response_format"] == {"type": "json_object"}


def test_fire_parser_from_env_defaults_to_json(local_env, monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL", "fire-parser-v1")
    assert get_backend("local").format_mode == "json"
