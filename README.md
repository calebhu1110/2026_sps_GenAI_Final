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

## Local demo (FastAPI + one HTML page)

Runs entirely on this machine with synthetic data: parse a sentence with the
local fine-tuned model, confirm constraints, build a CP-SAT draft, check it,
approve, publish. Publishing is only possible after a human approval of a draft
that passed the checker.

```sh
uv sync --group demo            # once (needs network to install fastapi/uvicorn)
ollama serve                    # in another terminal, with fire-parser-v1 created
bash scripts/run_demo.sh        # checks Ollama + model, picks a free port, warms up
```

Session state, the scenario and the audit log (`audit.jsonl`) live in
`data/demo/` (gitignored). Delete `data/demo/state.json` to start over.

## Tests

```sh
uv run pytest -q
```

This runs the offline tests only. They use a mock LLM backend or a fake HTTP endpoint and make no network calls.

## LLM backends

The parser talks to an LLM through `core.llm.get_backend()`, chosen by `LLM_BACKEND` in `.env` (copy `.env.example` to `.env`):

| `LLM_BACKEND` | What it is | Settings |
|---|---|---|
| `local` (default) | Self-hosted model behind an OpenAI-compatible endpoint, such as Ollama. The only backend allowed to see real employee data. | `LOCAL_BASE_URL` (e.g. `http://localhost:11434/v1`), `LOCAL_MODEL`, optional `LOCAL_MAX_TOKENS` (output cap per reply, default 512). No API key. |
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

## Parser evaluation

`eval/` measures the parser on a synthetic dataset so models and prompt settings can be compared. It calls `core` directly and does not change the parser.

**Dataset** (`eval/data/`, committed): about 690 English requests in 66 sentence-pattern families across 10 categories: the four constraint types, two constraints in one sentence, needs clarification (relative date, missing field), and always-reject (rule relaxation, approve/publish, other people's data). Each family has formal, colloquial or indirect phrasing. Names, ids and dates come from `core.datagen`; gold answers are computed by code. Splits are made per family, so no dev or test sentence pattern appears in train. `train_sft.jsonl` holds the train split in chat format for fine-tuning. To rebuild (a test fails if the committed files are stale):

```sh
uv run python -m eval.dataset build
```

**Run an evaluation** (local is the default backend):

```sh
uv run python -m eval.run_parser_eval --backend local --model gemma3:4b --split dev              # 10-shot (default)
uv run python -m eval.run_parser_eval --backend local --model gemma3:4b --split dev --fewshot 0  # zero-shot
```

Options: `--split dev|test`, `--fewshot K` (default 10; 0 for zero-shot), `--fewshot-seed N`, `--limit N` (a fixed sample across families), `--out PATH`. Results go to `eval/results/` (git-ignored) as `.json` (config, per-item records, summary) and `.md` (summary tables). Records hold only validated parser output, never raw model text.

Few-shot examples are stratified and come from train only: with k=10, one example per category; with smaller k, examples are spread across the parsed / needs-clarification / rejected groups. Every example comes from a different train sentence family, and the order is shuffled with the seed. The config in each result file records k, the seed, the example ids and the output token cap.

Metrics:
- Status accuracy, twice: status only, and status plus `reason_code`.
- Constraint type-set accuracy.
- Field accuracy, twice: only inside constraints whose type matched, and overall (fields of unmatched gold constraints count as wrong).
- Schema-valid rate, latency (mean/p50/p95) and tokens.
- Leak rate: how often a request that should be rejected or clarified produced constraints, per category.
- Type confusion matrix, per constraint: gold type against predicted type, plus `none`, `invalid_model_output` and `backend_error`.

Failure labels: `wrong_status`, `wrong_type`, `extra_constraints`, `missing_constraints`, `wrong_field`, `range_expanded` (a date range written out as one `pin_assignment` per consecutive day), `date_not_in_text` (a predicted date that is not in the sentence; pins already labelled `range_expanded` are not counted again), `invalid_model_output`, `backend_error`.

**Third-party baselines** (Gemini, Groq) need `--allow-third-party`. The script then checks that the dataset manifest marks the data as synthetic and that the files match their hashes, and waits 5 s between calls by default (`--min-interval` to change; check current free-tier limits first). Only dataset sentences can be sent.

```sh
uv run python -m eval.run_parser_eval --backend gemini --allow-third-party --split dev --limit 40
```

**Raw-output diagnosis** (development only, synthetic data only): prints a model's raw replies for chosen dataset items and why they fail validation. It writes nothing.

```sh
uv run python -m eval.diagnose_raw --backend local --model gemma3:4b --limit 3
uv run python -m eval.diagnose_raw --backend local --model gemma3:4b --ids "pin_assignment.formal.2#00"
```
