# Fire Station Scheduling Agent

## Quick start for graders

**Prerequisites:** Docker with the `docker compose` plugin (Docker Desktop on macOS/Windows,
Docker Engine on Linux). Works on amd64 and arm64. No Python, Node or GPU needed.

**Option A: precomputed mode (no model, fastest).** The parser serves stored outputs of the
fine-tuned model for the demo sentences; the solver, checker, state
machine and audit log all run for real.

```sh
PARSER_MODE=precomputed docker compose up -d --build api
```

**Option B: live mode (runs the fine-tuned model in Ollama).** Nothing to configure:

```sh
docker compose --profile live up -d --build
```

The first live run downloads the GGUF once (2.0 GB) from
<https://huggingface.co/Calebhu/fire-parser-v1>, checks its sha256 and creates `fire-parser-v1`
inside the Ollama volume; later runs skip both steps. The URL and sha256 are defaults in
`docker-compose.yml` (also listed in `.env.example`); set `MODEL_GGUF_URL` only to use another
copy. If the download fails, the `model-download` step stops with a clear error and the API does
not start.

| | Precomputed | Live |
|---|---|---|
| Download on first run | about 0.3 GB (API image) | about 4–5 GB (API image, Ollama image, GGUF) |
| First start | about 1–3 min | about 5–15 min, depending on bandwidth (the 2.0 GB GGUF took 223 s in our test) |
| First parse | instant | about 15–20 s (model load), then about 3–10 s per sentence on CPU |

* Web UI: <http://localhost:8000> (the header shows which parser mode is active)
* Swagger / OpenAPI: <http://localhost:8000/docs>
* Stop: `docker compose --profile live down` (add `-v` to also delete the volumes, including the model)

### Try the API with curl

```sh
# 1. Health and active parser mode
curl -s localhost:8000/health

# 2. Load the demo scenario (preset requests on the staff page)
curl -s -X POST localhost:8000/api/demo/load -H 'content-type: application/json' -d '{}'

# 3. Parse a sentence, confirm the first constraint, build a draft (the draft response
#    includes the checker result: draft.ok, draft.violations, draft.request_violations)
curl -s -X POST localhost:8000/api/parse -H 'content-type: application/json' \
  -d '{"text": "Assign Diana Howard to the B-AMBULANCE night shift on 2027-01-15."}'
curl -s -X POST localhost:8000/api/confirm -H 'content-type: application/json' -d '{"selected": [0]}'
curl -s -X POST localhost:8000/api/draft -H 'content-type: application/json' -d '{}'

# 4. Publishing before approval is refused with HTTP 403
curl -s -w '\nHTTP %{http_code}\n' -X POST localhost:8000/api/publish \
  -H 'content-type: application/json' -d '{}'

# 5. Approve with a named approver, then publish; read the state and the audit log
curl -s -X POST localhost:8000/api/approve -H 'content-type: application/json' \
  -d '{"approver": "Chief Rowe"}'
curl -s -X POST localhost:8000/api/publish -H 'content-type: application/json' -d '{}'
curl -s localhost:8000/api/state
curl -s 'localhost:8000/api/audit?limit=20'
```

Other endpoints: `GET /api/employees`, `POST /api/cancel`, `POST /api/reset`,
`POST /api/warmup`. There is no separate "check" endpoint: `POST /api/draft` runs the
independent checker on every draft, and `POST /api/approve` refuses drafts that failed it.
In precomputed mode, a sentence without a stored parse returns HTTP 422:
"Precomputed mode: this sentence has no stored parse. Use PARSER_MODE=live."

### Architecture (8 lines)

1. `app/` is a FastAPI app with one HTML page; `core/` is the scheduling core (no UI dependency).
2. The parser (fine-tuned Llama 3.2 3B, `fire-parser-v1`) turns one English sentence into whitelisted constraint JSON.
3. Deterministic rules and Pydantic validation sit between the model and the result; nothing the model says is trusted.
4. A supervisor confirms the parsed constraints; only confirmed ones reach the OR-Tools CP-SAT solver.
5. An independent pure-Python checker validates every draft against all hard rules and the confirmed requests.
6. A state machine (DRAFT_INPUT → PARSED → CONFIRMED → SCHEDULE_DRAFTED → APPROVED → PUBLISHED) gates every step; publishing needs a human approval of a draft that passed the checker.
7. Every state-changing request, accepted or refused, is appended to a JSONL audit log; session and log live in the `demo-data` volume.
8. The model runs only in the local Ollama container; the backend refuses any model host outside an allowlist (`localhost`, `127.0.0.1`, `::1`, `ollama`).

### Known limits

* Ollama in Docker runs on CPU only. On Apple Silicon, Docker containers cannot use the
  Metal GPU, so live parsing is slower than native Ollama (about 3–10 s per sentence, about
  15–20 s for the first call).
* Building a draft roster takes about 10–15 s (CP-SAT, `DEMO_SOLVE_SECONDS`, default 10).
  It can take much longer on a busy machine; lower it with
  `DEMO_SOLVE_SECONDS=5 docker compose ...`.
* Precomputed mode only parses stored sentences (demo presets, the live-demo sentences
  and their backups, and the page examples); anything else needs live mode.
* Single-user demo with one shared session and no authentication. All data is synthetic.
* The demo shows everyday display names (`app/roster_names.json`, by employee id). The
  generator, the training data and the eval sets use the original generated names.

### Model card

* **Model:** `fire-parser-v1`, fine-tuned from Meta
  [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) with QLoRA,
  shipped as a Q4_K_M GGUF for Ollama: <https://huggingface.co/Calebhu/fire-parser-v1>.
* **Task:** one English scheduling request → whitelisted constraint JSON (or a reject /
  clarify status). It never builds rosters; the solver, checker and humans do.
* **Training data:** 528 synthetic English sentences generated by this repo
  (`eval/data/train_sft.jsonl`). No real employee data.
* **Dev results (80 sentences, rules on):** exact 77.5%, leak 0/40. Weakest field: preference
  weight, 38.5%. Full card: [docs/hf_model_card.md](docs/hf_model_card.md).
* **License:** [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/).
  **Built with Llama.**

---

A fire-station scheduling core for a course project (Applied Gen AI): a seeded synthetic data generator, an OR-Tools CP-SAT solver that builds draft rosters, and a deterministic checker that validates them against the hard rules. An LLM-based parser turns one-sentence English requests into whitelisted constraint JSON; the local demo connects it to the solver through supervisor confirmation.

All data is synthetic. The core only ever produces **draft** rosters; publishing exists only in the demo's state machine, after human approval.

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
