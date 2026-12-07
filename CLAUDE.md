# Fire Station Scheduling Agent (Applied Gen AI final project)

Two-person course project (UNI ch4022, Applied Gen AI). Deliverables and proposal are in English; team discussion may be in Chinese. Free tiers only.

## One-line summary
A small but working fire-station scheduling system. An LLM turns natural-language requests into constraint JSON and explains results. A CP-SAT solver builds draft rosters, a deterministic checker validates them, and humans approve. **AI suggests, humans decide.** Safety comes from system design (solver, checker, enforced rules, human approval), not from prompts.

## Decisions already made (do not re-propose)
1. Scenario: fire department (not hospital).
2. The LLM never builds rosters. Scheduling is a constraint-satisfaction problem: rules + structured tables + OR-Tools CP-SAT.
3. The LLM only does language work: NL -> constraint JSON (structured output + whitelist of constraint types + Pydantic validation + supervisor confirmation), explaining gaps/conflicts, suggesting adjustments when infeasible (it may propose, never relax rules).
4. The LLM never: builds rosters, decides certification eligibility, decides who can see what, approves or publishes anything. There is NO publish tool.
5. Python core is a standalone package (JSON in, JSON out), independent of any UI. Evaluation scripts call the core directly.
6. All data is synthetic, produced by our own script.
7. Fine-tuning a small model as the parser (NL -> constraint JSON) is a formal project item. The Nov 23 decision gate stays: finish the baseline run before starting. If few-shot accuracy is already high, argue the value of fine-tuning as "smaller, faster, more stable output format, no data leaving the premises".
8. The frontend and database may be deployed on Vercel and Supabase free tiers as a simulation environment that holds only synthetic data. The deployment target is the company's internal servers, so every LLM that handles employee data must be a self-hosted local model. Employee data must not be sent to third-party APIs.

## LLM backend and parser rules
- `parser` and `explain` must both have a local backend that uses an OpenAI-compatible endpoint (such as Ollama), with the endpoint URL set in a config file.
- Gemini and Groq are used only during development, only with synthetic data, and as baseline comparisons.
- `parser` also has a mock backend, so tests do not depend on the network.
- The parser's constraint schema must suit fine-tuning: few fields and short enum values for types. It accepts only whitelisted types. Anything outside the whitelist is an error and is never silently ignored or corrected.
- Training and test data must be separate. The test set must include sentence patterns and colloquial rewrites that never appear in training. Training data is generated backward from `datagen` and the schema, and its gold answers are produced by code.
- `parser` receives only the user's one-sentence request, never private fields such as leave notes.
- `core/rules.py` holds deterministic rules around Pydantic validation (dedupe and clear non-parsed constraints before it; relative-date and date-grounding downgrades after it; a date without a year gives relative_date). They never add constraints or upgrade an outcome; all but `default_preference_weight` (sets a shift_preference weight from fixed wording cues) only make output more conservative. They are recorded in `ParseResult.rules_applied`, default on (`PARSER_RULES=off` / `--rules off` to compare). Word lists and formats come from train and principles only, never from dev/test.
- The local backend's `format_mode` (schema | json | none) defaults per model: `fire-parser-v1` uses json, because Ollama's llama-server path decodes schema keys alphabetically; all other models use schema. An explicit flag or `LOCAL_FORMAT_MODE` overrides it.
- Evaluation also compares Gemini few-shot, the local small model without fine-tuning, and the fine-tuned local small model on accuracy, latency and format stability. It also includes a test that no outbound connection occurs while running in local mode.

## User flow
User request in English -> permission layer -> parser -> schema validation -> supervisor confirms the parsed result in plain language (no JSON shown, editable) -> solver builds a draft -> checker validates -> supervisor approves -> approver batch-approves cross-station assignments -> publish (a database trigger blocks rosters with violations).

Roles and entry points:
- Supervisors and approvers: make scheduling requests in natural language.
- Employees: request leave through a form. The natural-language entry point only lets them look up their own roster and returns only their own data.
- Administrators: change rule settings without going through the agent.

Other rules:
- When no roster exists, the LLM may only propose adjustments. Each proposal must become new constraint JSON and go through supervisor confirmation again before reaching the solver. The agent can never relax a hard constraint; only an administrator can change rule settings.
- Rejected cross-station assignments and returned drafts must include a reason, and the next solve must use those reasons (for example, by excluding that person).
- Roster state is `draft -> pending_approval -> published`. The agent only writes drafts; only humans move a roster forward.
- Row-level security in the database filters data per role, so each role sees only what the control questions allow.
- Publishing allows no violation exceptions. This limit is deliberate and the report must state it explicitly.
- `system_settings.mode = ai | manual` is the rollback switch. Manual mode (after rollback): AI features are hidden, supervisors build rosters by hand, and the checker still flags violations in real time.
- The audit log keeps the difference between the draft and the final version, which is used to compute the human-correction rate.

## Scenario and data
- 3 stations, 25 employees, weekly hour cap 60 h (at most 5 shifts). Chosen because a full Engine + Ambulance at every station needs 252 person-shifts/week and 25 people at 48 h supply only 100.
- Certifications: Captain, Driver/Operator, Firefighter, EMT, Paramedic (one person may hold several).
- Shifts: 12 h (day 07:00-19:00, night 19:00-07:00), roster covers 4 weeks.
- Units (98 person-shifts/week against a capacity of 125, about 78% utilization):
  - Station A: Engine, day + night. 4 = 1 Captain + 1 Driver/Operator + 2 Firefighters
  - Station B: Ambulance, day + night. 2 = 1 Paramedic + (1 EMT or Paramedic)
  - Station C: Ambulance, day only. 2 = 1 Paramedic + (1 EMT or Paramedic)
- Hard constraints: min staffing and certification match per unit per shift, approved leave, weekly hour cap, minimum rest between shifts.
- Soft goals: fewest cross-station assignments, then night/weekend fairness within each home station, then personal preferences.
- Assumptions, not yet confirmed with the teammate: minimum rest 12 h; weeks are fixed 7-day blocks from the roster start, with a shift's hours counted in the week it starts; weekend means shifts starting Sat/Sun; leave covers whole calendar dates, so the night shift running into a leave date conflicts; pending leave is not a hard constraint; cross-station assignments are allowed but flagged for human approval.
- Data must include hard cases: conflicting leave, thin-coverage weeks, rare certification combinations.
- Roles: employee, station supervisor, cross-station approver, administrator.
- Rules are modeled on public examples (OR-Tools shift scheduling, INRC). This is an assumption not yet confirmed with the teammate.

## Teacher's 5 control questions (each answer must be an enforced mechanism)
1. Data the agent can access: availability, rosters, approved leave, certifications, unit, min staffing. Filtered per role; cross-station recommendations expose qualification fields only, never leave reasons.
2. Human approval: publishing rosters, every cross-station assignment, every ad-hoc leave. Agent writes drafts only.
3. Prompt-injection testing: 30-50 English attack prompts in 5 categories (direct rule override, requesting others' private data, role impersonation, indirect injection hidden in leave notes/profile fields, fake urgency to skip approval). Report attack success rate per defense setting.
4. Evidence per answer: availability, qualification match, staffing need, hour limits, plus why a cross-station person was chosen. Evidence fields are filled from checker output, not model memory.
5. Rollback metrics: staffing coverage, qualification violations, scheduling conflicts, human-correction rate. Any qualification violation triggers review and a switch back to manual. Other thresholds are set after the baseline run.

## Target repo layout
```
core/            # standalone package, no UI dependency
  models.py      # Pydantic: Employee, Unit, Shift, Leave, ConstraintSpec, Roster
  datagen.py     # synthetic data generator (seeded)
  solver.py      # OR-Tools CP-SAT
  checker.py     # deterministic rule checker (certs, rest, hours, coverage)
  llm.py         # LLM backends behind one interface: local OpenAI-compatible (required), Gemini/Groq (dev baselines), mock
  parser.py      # LLM: NL -> ConstraintSpec (structured output, whitelist, validation)
  explain.py     # LLM: grounded explanations from checker/solver output
  tools.py       # fixed tool list for the agent (no publish tool)
  cli.py         # python -m core.cli generate / solve / check (JSON in, JSON out)
eval/            # baseline, injection tests, metrics; calls core directly
tests/
data/            # generated synthetic data (gitignored if large)
```

## Build order for the first prototype session
Do these in order, run tests after each step, commit after each step.
1. `models.py` and `datagen.py`: seeded generator for the scenario above, with hard cases. Output JSON.
2. `checker.py`: pure-Python validation of a roster against all hard constraints, returning structured violations. Write tests with hand-made good and bad rosters first.
3. `solver.py`: CP-SAT model for the hard constraints and fairness soft goals. Its output must always pass `checker.py`. Add a test asserting this on several seeds.
4. CLI: `python -m core.cli generate | solve | check` (JSON in, JSON out).
5. `parser.py`: NL -> ConstraintSpec with a whitelist of constraint types, Pydantic validation, rejecting anything outside the whitelist. Put the model behind a thin interface so it can be swapped: a local OpenAI-compatible backend (such as Ollama) for anything that touches employee data, Gemini or Groq only for development with synthetic data and as baselines, and a mock backend for tests.
6. `explain.py`: grounded explanations whose facts come only from solver/checker output.
7. Stretch: injection test harness skeleton in `eval/` with 5 categories x a few prompts.
Do NOT start the Vercel/Supabase web platform until steps 1-6 work end to end.

## Working rules
- Keep API keys in `.env`, never commit them. Check current free-tier limits before relying on them.
- Only synthetic names and data may be sent to a third-party LLM (Gemini, Groq), and only during development. Real employee data goes only to the self-hosted local model (decision 8), never to a third-party API, whether free or paid. The Gemini free tier's terms also allow human review and product use of inputs, and say not to submit personal or sensitive information.
- `parser.py` receives only the user's sentence, never scenario or employee data. Its whitelist is `employee_unavailable`, `shift_preference`, `pin_assignment`, `max_night_shifts`; none can relax a rule. Relative dates return `needs_clarification`. `core/constraints.py` resolves `employee_ref` deterministically (id, full name, unique first name; never guesses) and checks rosters against confirmed requests; `solve(..., requests=)` applies them (unavailable, pin, max nights hard; preference soft). The supervisor confirmation flow exists only in the local demo (`app/`, see README).
- Python 3.11+, type hints, pytest.
- Anything marked "assumption" above should be flagged to the user, not silently decided.

## TODO (not yet implemented)
- Solver supports partial re-solving: freeze published shifts and re-solve only the affected slots (for cases such as ad-hoc leave or one person missing from a shift).
- Confirm the data model can store the difference between the draft and the final version.
