"""LLM backends behind one small interface, so the provider can be swapped.

A backend turns (system, user, schema) into raw text. It does not interpret the
text: callers must validate it, because no provider output is trusted.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

_TIMEOUT_SECONDS = 30
# Local models on modest hardware can take much longer than hosted APIs.
_LOCAL_TIMEOUT_SECONDS = 120
_HTTP_TOO_MANY_REQUESTS = 429
DEFAULT_BACKEND = "local"
# Caps a local reply. A valid reply is a few hundred tokens at most; without a
# cap a small model can run on until the request times out.
DEFAULT_LOCAL_MAX_TOKENS = 512
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"

# How the local backend constrains the reply format:
#   schema - strict json_schema (default). Some Ollama paths (imported GGUFs
#            served by llama-server) decode keys in alphabetical order instead
#            of schema order.
#   json   - response_format json_object (Ollama's format "json"), no schema.
#   none   - no format constraint at all.
# The parser validates every reply the same way in all modes.
FormatMode = Literal["schema", "json", "none"]
FORMAT_MODES: tuple[FormatMode, ...] = ("schema", "json", "none")
DEFAULT_FORMAT_MODE: FormatMode = "schema"
# Per-model defaults, used only when no mode is given explicitly (argument or
# LOCAL_FORMAT_MODE). fire-parser-v1 is served by Ollama's llama-server path,
# which decodes schema keys alphabetically, unlike its training labels; its
# fine-tuning already teaches the reply shape, so it gets plain JSON mode.
MODEL_FORMAT_MODES: dict[str, FormatMode] = {"fire-parser-v1": "json"}


def default_format_mode(model: str) -> FormatMode:
    """The format mode for a model when none is set: its entry in
    MODEL_FORMAT_MODES (":latest" ignored), otherwise schema."""
    name = model.removesuffix(":latest")
    return MODEL_FORMAT_MODES.get(name, DEFAULT_FORMAT_MODE)


class BackendConfigError(Exception):
    """The backend cannot be created, for example because a key is missing."""


class BackendError(Exception):
    """A call failed. The message never includes provider text or credentials."""

    def __init__(self, kind: Literal["rate_limited", "unavailable"]) -> None:
        super().__init__(kind)
        self.kind = kind


class LLMBackend(Protocol):
    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        """Return the model's raw text for a JSON-schema constrained request."""
        ...


class GeminiBackend:
    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> None:
        # Imported here so that mock runs never load a provider SDK.
        from google import genai
        from google.genai import types

        self._types = types
        self._model = model
        # No retry_options means the SDK does not retry, which protects the quota.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=_TIMEOUT_SECONDS * 1000),
        )
        self.last_total_tokens: int | None = None

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        from google.genai import errors

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=user,
                config=self._types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_json_schema=schema,
                    temperature=0,
                ),
            )
        except errors.APIError as error:
            kind = "rate_limited" if error.code == _HTTP_TOO_MANY_REQUESTS else "unavailable"
            raise BackendError(kind) from None
        except Exception:
            raise BackendError("unavailable") from None
        usage = response.usage_metadata
        self.last_total_tokens = usage.total_token_count if usage else None
        return response.text or ""


class GroqBackend:
    def __init__(self, api_key: str, model: str = DEFAULT_GROQ_MODEL) -> None:
        import groq

        self._groq = groq
        self._model = model
        self._client = groq.Groq(
            api_key=api_key, timeout=_TIMEOUT_SECONDS, max_retries=0
        )
        self.last_total_tokens: int | None = None

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "parse_output",
                        "strict": True,
                        "schema": schema,
                    },
                },
                temperature=0,
            )
        except self._groq.RateLimitError:
            raise BackendError("rate_limited") from None
        except Exception:
            raise BackendError("unavailable") from None
        usage = response.usage
        self.last_total_tokens = usage.total_tokens if usage else None
        return response.choices[0].message.content or ""


class LocalBackend:
    """A self-hosted model behind an OpenAI-compatible endpoint, such as Ollama.

    This is the only backend allowed to see real employee data. It sends no API
    key and uses plain HTTP, so it never loads a third-party provider SDK.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        client: httpx.Client | None = None,
        max_tokens: int = DEFAULT_LOCAL_MAX_TOKENS,
        format_mode: FormatMode | None = None,
    ) -> None:
        if format_mode is None:
            format_mode = default_format_mode(model)
        if format_mode not in FORMAT_MODES:
            raise BackendConfigError(
                f"unknown format mode {format_mode!r}; use one of {', '.join(FORMAT_MODES)}"
            )
        self.format_mode = format_mode
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self.max_tokens = max_tokens
        self._client = client or httpx.Client(timeout=_LOCAL_TIMEOUT_SECONDS)
        self.last_total_tokens: int | None = None

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        request: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.format_mode == "schema":
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "parse_output", "strict": True, "schema": schema},
            }
        elif self.format_mode == "json":
            request["response_format"] = {"type": "json_object"}
        request.update({"temperature": 0, "max_tokens": self.max_tokens, "stream": False})
        try:
            response = self._client.post(self._url, json=request)
        except Exception:
            raise BackendError("unavailable") from None
        if response.status_code == _HTTP_TOO_MANY_REQUESTS:
            raise BackendError("rate_limited")
        if response.is_error:
            raise BackendError("unavailable")
        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except Exception:
            raise BackendError("unavailable") from None
        usage = body.get("usage") or {}
        self.last_total_tokens = usage.get("total_tokens")
        return content or ""


@dataclass
class _Call:
    system: str
    user: str
    schema: dict[str, Any]


class MockBackend:
    """Plays back scripted replies and records every request. Makes no network calls."""

    def __init__(self, *replies: str | Exception) -> None:
        self._replies = list(replies)
        self.calls: list[_Call] = []

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        self.calls.append(_Call(system, user, schema))
        if not self._replies:
            raise BackendError("unavailable")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _required_key(name: str) -> str:
    key = os.environ.get(name, "").strip()
    if not key:
        raise BackendConfigError(f"{name} is not set; add it to .env")
    return key


def local_max_tokens() -> int:
    """The output token cap for the local backend, from LOCAL_MAX_TOKENS."""
    raw = os.environ.get("LOCAL_MAX_TOKENS", "").strip()
    if not raw:
        return DEFAULT_LOCAL_MAX_TOKENS
    if not raw.isdigit() or int(raw) <= 0:
        raise BackendConfigError("LOCAL_MAX_TOKENS must be a positive whole number")
    return int(raw)


def local_format_mode() -> FormatMode | None:
    """LOCAL_FORMAT_MODE if set; None means "use the model's default"."""
    raw = os.environ.get("LOCAL_FORMAT_MODE", "").strip().lower()
    if not raw:
        return None
    if raw not in FORMAT_MODES:
        raise BackendConfigError(f"LOCAL_FORMAT_MODE must be one of {', '.join(FORMAT_MODES)}")
    return raw  # type: ignore[return-value]


def _local_backend() -> LocalBackend:
    base_url = _required_key("LOCAL_BASE_URL")
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise BackendConfigError(
            "LOCAL_BASE_URL must be an http(s) URL such as http://localhost:11434/v1"
        )
    return LocalBackend(
        base_url,
        _required_key("LOCAL_MODEL"),
        max_tokens=local_max_tokens(),
        format_mode=local_format_mode(),
    )


def get_backend(name: str | None = None) -> LLMBackend:
    """Create the configured real backend.

    The default is the self-hosted local model. Gemini and Groq are third-party
    APIs for development baselines with synthetic data only, so they run only
    when LLM_BACKEND (or `name`) asks for them explicitly.

    Missing settings are an error rather than a fallback to the mock or to
    another provider, so scripted replies can never be mistaken for real model
    output and data never silently goes to a third party.
    """
    load_dotenv()
    choice = name or os.environ.get("LLM_BACKEND", "").strip() or DEFAULT_BACKEND
    if choice == "local":
        return _local_backend()
    if choice == "gemini":
        return GeminiBackend(
            _required_key("GEMINI_API_KEY"),
            os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
        )
    if choice == "groq":
        return GroqBackend(
            _required_key("GROQ_API_KEY"),
            os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
        )
    raise BackendConfigError(
        f"unknown LLM backend {choice!r}; use local, gemini or groq"
    )
