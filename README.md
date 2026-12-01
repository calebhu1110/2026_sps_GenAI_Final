# Fire Station Scheduling Agent

A fire-station scheduling core for a course project (Applied Gen AI): a seeded synthetic data generator, an OR-Tools CP-SAT solver that builds draft rosters, and a deterministic checker that validates them against the hard rules. An LLM-based parser turns one-sentence English requests into whitelisted constraint JSON; it is not yet connected to the solver.

All data is synthetic. The core only ever produces **draft** rosters; there is no publish step.

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
```

## CLI (JSON in, JSON out)

```sh
# Generate a synthetic scenario (profiles: baseline, hard, infeasible)
uv run python -m core.cli generate --seed 0 --profile hard > scenario.json

# Build a draft roster with CP-SAT
uv run python -m core.cli solve --scenario scenario.json > result.json

# Validate a roster against the hard constraints
uv run python -m core.cli check --scenario scenario.json --roster result.json

# Or pipe solve into check
uv run python -m core.cli solve --scenario scenario.json | uv run python -m core.cli check --scenario scenario.json
```

Other options: `generate --start-date YYYY-MM-DD`, `solve --time-limit SECONDS --seed N`. `-` means stdin.

Exit codes: `0` success, `1` valid run with a negative answer (no roster found, or the roster has violations), `2` bad usage or input. Input errors go to stderr as `{"error": {...}}`.

## Tests

```sh
uv run pytest -q
```

This runs the offline tests only; the parser uses a mock LLM backend and makes no network calls.

Live parser tests call real APIs (Gemini, Groq) and use free-tier quota. Copy `.env.example` to `.env`, fill in the keys, then:

```sh
uv run pytest -m live -s
```

Only send synthetic data to third-party APIs.
# 2026_sps_GenAI_Final
