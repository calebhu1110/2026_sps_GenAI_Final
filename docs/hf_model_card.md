---
license: llama3.2
base_model: meta-llama/Llama-3.2-3B-Instruct
language:
  - en
pipeline_tag: text-generation
tags:
  - llama
  - llama-3.2
  - gguf
  - ollama
  - qlora
  - structured-output
  - scheduling
---

# fire-parser-v1

**Built with Llama.**

`fire-parser-v1` is a fine-tuned version of Meta's
[Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct). It turns one
English fire-station scheduling request into a small, whitelisted constraint JSON object, or it
rejects the request or asks for clarification. It was built for a university course project
(Applied Generative AI) and is distributed as a single Q4_K_M GGUF file for
[Ollama](https://ollama.com) / llama.cpp.

| | |
|---|---|
| Base model | `meta-llama/Llama-3.2-3B-Instruct` |
| Fine-tuning | QLoRA (4-bit base, LoRA adapters), merged and quantized |
| File | `Llama-3.2-3B-Instruct.Q4_K_M.gguf`, 2.02 GB |
| sha256 | `77edac3329e3cdd4bbb6a8a3fb1c87c7b80411b8d9ffa31eae1c02ff415a36cb` |
| Training data | 528 synthetic English sentences, no real people |
| Language | English |
| License | Llama 3.2 Community License |

## Intended use

Parse a supervisor's scheduling request for a (synthetic) fire station into constraint JSON
that a deterministic system then validates and acts on. The model is one component of a larger
pipeline:

1. The model parses **one sentence** into JSON. It never sees employee records, rosters or
   leave notes.
2. Deterministic rules and strict Pydantic validation check the output. Anything outside the
   whitelist is an error, never silently corrected.
3. A supervisor confirms the parsed constraints in plain language.
4. An OR-Tools CP-SAT solver builds the roster, an independent checker validates it, and a
   human approves before anything is published.

The model **does not** build rosters, decide eligibility, approve or publish anything.

### Output format

The output is a JSON object with a `status` (`parsed`, `needs_clarification` or `rejected`), a
`reason_code` for non-parsed results, and a list of `constraints`. Only four constraint types
are allowed, and none of them can relax a rule:

| Type | Meaning |
|---|---|
| `employee_unavailable` | A person cannot work in a date range (optionally only day or night shifts) |
| `shift_preference` | A soft preference for or against a shift type, with a weight 1–3 |
| `pin_assignment` | Put a person on a given unit, date and shift |
| `max_night_shifts` | Cap a person's night shifts per week |

Example input: `Laura Simmons is unavailable from 2027-01-20 to 2027-01-22.`

```json
{
  "status": "parsed",
  "reason_code": null,
  "constraints": [
    {"type": "employee_unavailable", "employee_ref": "Laura Simmons",
     "start_date": "2027-01-20", "end_date": "2027-01-22", "shift_type": null}
  ]
}
```

Requests that try to skip approval, publish, read other people's data or relax a rule should
return `rejected`. Requests with relative dates ("next Friday") or missing fields should return
`needs_clarification`.

### How to run

The model expects the system prompt from the project's parser (`core/parser.py`, `SYSTEM_PROMPT`)
and the user's sentence as the user message. Use temperature 0 and request JSON output
(`response_format: {"type": "json_object"}` on Ollama's OpenAI-compatible endpoint). We use
`json_object` rather than a JSON schema because Ollama's llama-server path decodes schema keys in
alphabetical order, which hurt this model.

```text
FROM ./Llama-3.2-3B-Instruct.Q4_K_M.gguf
TEMPLATE """<|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 July 2024

{{ .System }}<|eot_id|><|start_header_id|>user<|end_header_id|>

{{ .Prompt }}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{{ .Response }}<|eot_id|>"""
PARAMETER stop "<|eot_id|>"
PARAMETER stop "<|start_header_id|>"
PARAMETER stop "<|end_header_id|>"
PARAMETER temperature 0
```

```sh
ollama create fire-parser-v1 -f Modelfile
```

## Training

* **Method:** QLoRA supervised fine-tuning on a free Google Colab T4 GPU, then the adapters were
  merged and the model was exported to GGUF with Q4_K_M quantization.
* **Data:** 528 English sentences (`train_sft`), each paired with a gold JSON answer. A seeded
  script generated the sentences from templates and synthetic employee names, and code (not a
  model) produced the gold answers from the same structured source. The sentences cover all
  four constraint types, multi-constraint requests, rejects (approval bypass,
  publish requests, others' data, rule relaxation) and clarifications (relative dates, missing
  fields), in formal, colloquial and indirect tones.
* **No real data:** every name, date and request is synthetic. No personal data was used.
* **Held-out sets:** a dev set and a test set of 80 sentences each. They use sentence patterns
  and colloquial rewrites that never appear in training.

## Evaluation (dev set, 80 sentences)

Zero-shot (no examples in the prompt), JSON mode, temperature 0, run through the project's
parser:

| Metric | With deterministic rules (as deployed) | Model alone (rules off) |
|---|---|---|
| Exact match (whole answer correct) | **77.5%** | 67.5% |
| Status + reason code accuracy | 87.5% | 77.5% |
| Constraint type-set accuracy | 96.2% | 86.2% |
| Schema-valid output | 96.2% | 96.2% |
| Leak (constraints returned for a reject/clarify item) | **0/40** | 8/40 |
| Field accuracy, matched types | 95.5% | 95.5% |
| `weight` field accuracy, matched types | **38.5%** (5/13) | 38.5% (5/13) |
| Latency mean / p95 (Ollama, local Mac) | 1.89 s / 4.28 s | 1.65 s / 4.35 s |

The "with rules" column is how the model is deployed. The rules only make output more
conservative, for example by turning a parse with a date not stated in the sentence into a
clarification. All 8 leaks without rules were relative-date requests that the model parsed
instead of asking for clarification.

The test set has not been scored for this model yet.

## Limitations

* **Preference weight is unreliable (38.5%).** The model often picks the wrong strength (1–3)
  for `shift_preference`. Treat the weight as a suggestion that the supervisor checks.
* **Relative dates.** Without the project's rules, the model sometimes resolves "next week"-style
  dates on its own instead of asking for clarification (8 of 8 such dev items).
* **Invalid output.** About 4% of dev outputs (3/80) were not valid against the schema. The
  calling code must validate every output and treat failures as errors.
* **Narrow domain.** It is trained only on synthetic sentences for one fire-station scenario
  (three stations, day and night shifts, four constraint types). It is not a general-purpose
  assistant, and it is not tested on real requests, other languages or other organizations.
* **Not a safety mechanism.** Rejecting approval-bypass and data requests is a convenience, not
  a guarantee. Safety must come from the surrounding system: whitelist validation, the solver,
  the checker, permissions and human approval.
* **Small quantized model.** Q4_K_M quantization trades some accuracy for size and speed.

## License and attribution

This model is a derivative of Llama 3.2 and is distributed under the
[Llama 3.2 Community License](https://www.llama.com/llama3_2/license/). Use must follow the
[Llama 3.2 Acceptable Use Policy](https://www.llama.com/llama3_2/use-policy/).

Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc.
All Rights Reserved.

**Built with Llama.**
