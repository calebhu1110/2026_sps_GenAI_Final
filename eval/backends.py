"""Backends for evaluation runs, with the guards the project rules require.

- Local is the default. Gemini and Groq are third-party APIs and need an explicit
  `allow_third_party=True`, plus a dataset manifest that says the data is
  synthetic and matches its recorded hashes.
- Calls can be rate limited.
- Few-shot examples are taken from the train split only.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from core.llm import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    BackendConfigError,
    GeminiBackend,
    GroqBackend,
    LLMBackend,
    LocalBackend,
)
from eval.dataset import CATEGORIES, DATA_DIR, load_manifest, load_split, model_output

THIRD_PARTY = ("gemini", "groq")
BACKENDS = ("local", *THIRD_PARTY)
DEFAULT_THIRD_PARTY_INTERVAL_S = 5.0


class ThirdPartyNotAllowed(Exception):
    """A third-party backend was requested without the explicit opt-in."""


class DatasetNotSynthetic(Exception):
    """The dataset could not be verified as the generated synthetic set."""


def verify_synthetic(data_dir: Path = DATA_DIR) -> None:
    """Check that the dataset is the generated synthetic set, unmodified."""
    try:
        manifest = load_manifest(data_dir)
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetNotSynthetic(f"cannot read dataset manifest: {error}") from None
    if manifest.get("synthetic") is not True:
        raise DatasetNotSynthetic("dataset manifest does not mark the data as synthetic")
    for name, info in manifest.get("files", {}).items():
        content = (data_dir / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != info["sha256"]:
            raise DatasetNotSynthetic(f"{name} does not match its manifest hash")


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise BackendConfigError(f"{name} is not set; add it to .env")
    return value


def build_backend(
    name: str,
    model: str | None = None,
    *,
    allow_third_party: bool = False,
    data_dir: Path = DATA_DIR,
) -> tuple[LLMBackend, str]:
    """Create a backend and return it with the resolved model name.

    The third-party check runs before any SDK is imported or any client is made.
    """
    if name not in BACKENDS:
        raise BackendConfigError(f"unknown backend {name!r}; use one of {', '.join(BACKENDS)}")
    if name in THIRD_PARTY:
        if not allow_third_party:
            raise ThirdPartyNotAllowed(
                f"{name} is a third-party API. Pass --allow-third-party to confirm that "
                "only the synthetic eval dataset will be sent."
            )
        verify_synthetic(data_dir)
    load_dotenv()
    if name == "local":
        resolved = model or _env("LOCAL_MODEL")
        return LocalBackend(_env("LOCAL_BASE_URL"), resolved), resolved
    if name == "gemini":
        resolved = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        return GeminiBackend(_env("GEMINI_API_KEY"), resolved), resolved
    resolved = model or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    return GroqBackend(_env("GROQ_API_KEY"), resolved), resolved


class _Wrapper:
    """Forwards token counts so wrapped backends still report usage."""

    def __init__(self, inner: LLMBackend) -> None:
        self.inner = inner

    @property
    def last_total_tokens(self) -> int | None:
        return getattr(self.inner, "last_total_tokens", None)

    @last_total_tokens.setter
    def last_total_tokens(self, value: int | None) -> None:
        if hasattr(self.inner, "last_total_tokens"):
            self.inner.last_total_tokens = value


class RateLimitedBackend(_Wrapper):
    """Waits so that calls start at least `min_interval` seconds apart. No retries."""

    def __init__(
        self,
        inner: LLMBackend,
        min_interval: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(inner)
        self._interval = min_interval
        self._clock, self._sleep = clock, sleep
        self._last: float | None = None

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        if self._last is not None:
            wait = self._last + self._interval - self._clock()
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()
        return self.inner.complete_json(system, user, schema)


def fewshot_block(examples: list[dict[str, Any]]) -> str:
    lines = ["", "Examples:"]
    for example in examples:
        lines.append(f"Request: {example['text']}")
        lines.append(f"JSON: {json.dumps(model_output(example['gold']))}")
    return "\n".join(lines) + "\n"


class FewShotBackend(_Wrapper):
    """Appends worked examples to the system prompt, then calls the real backend.

    The parser is unchanged; this only exists for evaluation. With no examples the
    system prompt passes through untouched.
    """

    def __init__(self, inner: LLMBackend, examples: list[dict[str, Any]]) -> None:
        super().__init__(inner)
        self._suffix = fewshot_block(examples) if examples else ""

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        return self.inner.complete_json(system + self._suffix, user, schema)


def select_fewshot(k: int, data_dir: Path = DATA_DIR, seed: int = 0) -> list[dict[str, Any]]:
    """Pick k examples from the train split, cycling through categories.

    Only the train split is ever read here, so dev and test sentences cannot leak
    into prompts.
    """
    if k <= 0:
        return []
    rng = random.Random(seed)
    by_category: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for row in load_split("train", data_dir):
        by_category[row["category"]].append(row)
    for rows in by_category.values():
        rng.shuffle(rows)
    picked: list[dict] = []
    while len(picked) < k and any(by_category.values()):
        for category in CATEGORIES:
            if by_category[category] and len(picked) < k:
                picked.append(by_category[category].pop())
    return picked
