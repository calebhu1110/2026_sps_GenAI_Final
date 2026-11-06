"""LLM backends behind one small interface, so the provider can be swapped.

A backend turns (system, user, schema) into raw text. It does not interpret the
text: callers must validate it, because no provider output is trusted.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from dotenv import load_dotenv

_TIMEOUT_SECONDS = 30
_HTTP_TOO_MANY_REQUESTS = 429
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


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


def get_backend(name: str | None = None) -> LLMBackend:
    """Create the configured real backend.

    A missing key is an error rather than a fallback to the mock, so scripted
    replies can never be mistaken for real model output.
    """
    load_dotenv()
    choice = name or os.environ.get("LLM_BACKEND", "").strip() or "gemini"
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
    raise BackendConfigError(f"unknown LLM backend {choice!r}; use gemini or groq")
