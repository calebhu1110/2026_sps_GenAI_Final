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

This runs the offline tests only. They use a mock LLM backend or a fake HTTP endpoint and make no network calls.

## LLM backends

The parser talks to an LLM through `core.llm.get_backend()`, chosen by `LLM_BACKEND` in `.env` (copy `.env.example` to `.env`):

| `LLM_BACKEND` | What it is | Settings |
|---|---|---|
| `local` (default) | Self-hosted model behind an OpenAI-compatible endpoint, such as Ollama. The only backend allowed to see real employee data. | `LOCAL_BASE_URL` (e.g. `http://localhost:11434/v1`), `LOCAL_MODEL`. No API key. |
| `gemini` | Third-party API. Development baseline, synthetic data only. | `GEMINI_API_KEY`, optional `GEMINI_MODEL` |
| `groq` | Third-party API. Development baseline, synthetic data only. | `GROQ_API_KEY`, optional `GROQ_MODEL` |

Gemini and Groq run only when `LLM_BACKEND` names them; having their keys in `.env` does not switch the default. A missing or malformed setting raises `BackendConfigError` instead of falling back to another backend or the mock.

Example with Ollama:

```sh
ollama pull <model>
# in .env: LOCAL_BASE_URL=http://localhost:11434/v1 and LOCAL_MODEL=<model>
```

Live parser tests call real models: the local endpoint if `LOCAL_BASE_URL` is set, and Gemini or Groq if their keys are set (these use free-tier quota). Each backend is skipped when its setting is missing.

```sh
uv run pytest -m live -s
```

Only send synthetic data to third-party APIs.
