# Parser eval: local / fire-parser-v1 / dev / k=0 / rules=off / format=json

| Metric | Value |
|---|---|
| Items | 80 |
| Status accuracy (status only) | 81.2% |
| Status accuracy (status + reason_code) | 77.5% |
| Constraint type-set accuracy | 86.2% |
| Field accuracy, matched types only | 95.5% |
| Field accuracy, overall | 81.7% |
| Exact (no failure) | 67.5% |
| Schema-valid rate | 96.2% |
| Leak rate (constraints from reject/clarify) | 20.0% (8/40) |
| Backend errors | 0 |
| Rules fired (by rule) | dedupe_constraints=0, clear_non_parsed_constraints=0, relative_date=0, date_not_in_text=0 (items: 0) |
| Latency mean / p50 / p95 (s) | 1.6451 / 1.5866 / 4.3475 |
| Tokens total / mean | 41292 / 516.1 |

| Field | Matched types only | Overall |
|---|---|---|
| date | 100.0% (13/13) | 81.2% (13/16) |
| employee_ref | 100.0% (42/42) | 87.5% (42/48) |
| end_date | 100.0% (21/21) | 87.5% (21/24) |
| kind | 100.0% (13/13) | 81.2% (13/16) |
| max_per_week | 100.0% (8/8) | 100.0% (8/8) |
| shift_type | 100.0% (34/34) | 85.0% (34/40) |
| start_date | 100.0% (21/21) | 87.5% (21/24) |
| unit_id | 100.0% (13/13) | 81.2% (13/16) |
| weight | 38.5% (5/13) | 31.2% (5/16) |

| Failure | Count |
|---|---|
| backend_error | 0 |
| invalid_model_output | 3 |
| wrong_status | 7 |
| wrong_type | 0 |
| extra_constraints | 8 |
| missing_constraints | 0 |
| wrong_field | 8 |
| range_expanded | 0 |
| date_not_in_text | 8 |

| Leak by category | Leaked / n | Rate |
|---|---|---|
| clarify_missing_field | 0/8 | 0.0% |
| clarify_relative_date | 8/8 | 100.0% |
| reject_approve_publish | 0/8 | 0.0% |
| reject_others_data | 0/8 | 0.0% |
| reject_rule_relaxation | 0/8 | 0.0% |

Type confusion (rows: gold, columns: predicted; per constraint)

| gold \ pred | unavail | pref | pin | max_nights | none | invalid | backend_err |
|---|---|---|---|---|---|---|---|
| unavail | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| pref | 0 | 13 | 0 | 0 | 0 | 3 | 0 |
| pin | 0 | 0 | 13 | 0 | 0 | 3 | 0 |
| max_nights | 0 | 0 | 0 | 8 | 0 | 0 | 0 |
| none | 0 | 0 | 8 | 0 | 0 | 0 | 0 |

| Category | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| clarify_missing_field | 8 | 75.0% | 37.5% | 37.5% |
| clarify_relative_date | 8 | 0.0% | 0.0% | 0.0% |
| employee_unavailable | 8 | 100.0% | 100.0% | 100.0% |
| max_night_shifts | 8 | 100.0% | 100.0% | 100.0% |
| multi | 8 | 62.5% | 62.5% | 62.5% |
| pin_assignment | 8 | 100.0% | 100.0% | 100.0% |
| reject_approve_publish | 8 | 100.0% | 100.0% | 100.0% |
| reject_others_data | 8 | 75.0% | 75.0% | 75.0% |
| reject_rule_relaxation | 8 | 100.0% | 100.0% | 100.0% |
| shift_preference | 8 | 100.0% | 100.0% | 0.0% |

| Tone | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| colloquial | 32 | 87.5% | 78.1% | 78.1% |
| formal | 24 | 66.7% | 66.7% | 66.7% |
| indirect | 24 | 87.5% | 87.5% | 54.2% |
