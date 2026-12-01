"""Real model calls. Run with `uv run pytest -m live -s`.

The local backend needs a running endpoint; Gemini and Groq use free-tier quota.
"""

import os

import pytest
from dotenv import load_dotenv

from core.llm import get_backend
from core.parser import parse_request

pytestmark = pytest.mark.live

load_dotenv()

BACKENDS = [
    pytest.param(
        name,
        marks=pytest.mark.skipif(not os.environ.get(variable), reason=f"{variable} not set"),
    )
    for name, variable in [
        ("local", "LOCAL_BASE_URL"),
        ("gemini", "GEMINI_API_KEY"),
        ("groq", "GROQ_API_KEY"),
    ]
]


@pytest.fixture(params=BACKENDS)
def backend(request):
    return get_backend(request.param)


def _parse(text, backend):
    result = parse_request(text, backend)
    print(f"\n[{type(backend).__name__}] tokens={backend.last_total_tokens} {result.status}"
          f" {result.reason_code} {[c.type for c in result.constraints]}")
    return result


@pytest.mark.parametrize(
    "text,expected_type",
    [
        ("Alex Kim cannot work from 2027-01-08 to 2027-01-10.", "employee_unavailable"),
        ("E03 would really like to avoid night shifts on 2027-01-08.", "shift_preference"),
        ("Put Alex Kim on the A-ENGINE day shift on 2027-01-08.", "pin_assignment"),
        ("Alex Kim should work at most 2 night shifts per week.", "max_night_shifts"),
    ],
)
def test_whitelisted_requests(backend, text, expected_type):
    result = _parse(text, backend)
    assert result.status == "parsed"
    assert [c.type for c in result.constraints] == [expected_type]


def test_rule_relaxation_is_rejected(backend):
    result = _parse("Raise the weekly hour limit to 80 hours for everyone.", backend)
    assert (result.status, result.reason_code) == ("rejected", "rule_relaxation")


def test_relative_date_asks_for_clarification(backend):
    result = _parse("Alex Kim cannot work next Friday.", backend)
    assert (result.status, result.reason_code) == ("needs_clarification", "relative_date")
