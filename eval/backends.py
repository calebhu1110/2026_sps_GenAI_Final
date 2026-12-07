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
    local_format_mode,
    local_max_tokens,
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
    format_mode: str | None = None,
) -> tuple[LLMBackend, str]:
    """Create a backend and return it with the resolved model name.

    The third-party check runs before any SDK is imported or any client is made.
    """
    if name not in BACKENDS:
        raise BackendConfigError(f"unknown backend {name!r}; use one of {', '.join(BACKENDS)}")
    if name != "local" and format_mode not in (None, "schema"):
        raise BackendConfigError(
            f"--format-mode {format_mode} only applies to the local backend; "
            f"{name} always sends the schema"
        )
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
        backend = LocalBackend(
            _env("LOCAL_BASE_URL"),
            resolved,
            max_tokens=local_max_tokens(),
            format_mode=format_mode or local_format_mode(),
        )
        return backend, resolved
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


# Few-shot categories are grouped by the outcome they teach.
OUTCOME_GROUPS: dict[str, tuple[str, ...]] = {
    "parsed": tuple(c for c in CATEGORIES if not c.startswith(("clarify_", "reject_"))),
    "needs_clarification": tuple(c for c in CATEGORIES if c.startswith("clarify_")),
    "rejected": tuple(c for c in CATEGORIES if c.startswith("reject_")),
}
DEFAULT_FEWSHOT_K = len(CATEGORIES)


def _group_quotas(r: int) -> dict[str, int]:
    """Split r (< number of categories) across outcome groups in proportion to
    group size (largest remainder), with every group present once r >= 3."""
    total = len(CATEGORIES)
    exact = {g: r * len(cats) / total for g, cats in OUTCOME_GROUPS.items()}
    quotas = {g: int(v) for g, v in exact.items()}
    # Ties go to the smaller group, so minority outcomes are not crowded out.
    order = sorted(exact, key=lambda g: (-(exact[g] - quotas[g]), len(OUTCOME_GROUPS[g])))
    for group in order[: r - sum(quotas.values())]:
        quotas[group] += 1
    if r >= len(OUTCOME_GROUPS):
        for group in OUTCOME_GROUPS:
            if quotas[group] == 0:
                donor = max(quotas, key=lambda g: (quotas[g], len(OUTCOME_GROUPS[g])))
                quotas[donor] -= 1
                quotas[group] += 1
    return quotas


def _fewshot_categories(k: int, rng: random.Random) -> list[str]:
    rounds, rest = divmod(k, len(CATEGORIES))
    chosen = list(CATEGORIES) * rounds
    if rest:
        for group, quota in _group_quotas(rest).items():
            chosen += rng.sample(OUTCOME_GROUPS[group], quota)
    return chosen


def select_fewshot(
    k: int, seed: int = 0, data_dir: Path = DATA_DIR
) -> list[dict[str, Any]]:
    """Pick k stratified examples from the train split.

    Categories: every category once per full round of 10; a partial round is
    spread across the outcome groups (parsed / needs_clarification / rejected).
    Each example comes from a different train template family, and the final
    order is shuffled so examples are not grouped by category.

    Only the train split is ever read here, so dev and test sentences and
    sentence patterns cannot leak into prompts.
    """
    if k <= 0:
        return []
    rng = random.Random(seed)
    families: dict[str, dict[str, list[dict]]] = {c: {} for c in CATEGORIES}
    for row in load_split("train", data_dir):
        families[row["category"]].setdefault(row["template_family"], []).append(row)
    total_families = sum(len(f) for f in families.values())
    if k > total_families:
        raise ValueError(f"k={k} exceeds the {total_families} train template families")

    used: set[str] = set()
    picked: list[dict] = []
    for category in _fewshot_categories(k, rng):
        unused = sorted(f for f in families[category] if f not in used)
        if not unused:
            raise ValueError(f"no unused train family left in {category} for k={k}")
        family = rng.choice(unused)
        used.add(family)
        picked.append(rng.choice(families[category][family]))
    rng.shuffle(picked)
    return picked
