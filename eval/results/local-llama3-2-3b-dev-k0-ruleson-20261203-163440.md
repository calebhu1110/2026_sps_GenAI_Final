# Parser eval: local / llama3.2:3b / dev / k=0 / rules=on

| Metric | Value |
|---|---|
| Items | 80 |
| Status accuracy (status only) | 67.5% |
| Status accuracy (status + reason_code) | 57.5% |
| Constraint type-set accuracy | 66.2% |
| Field accuracy, matched types only | 92.5% |
| Field accuracy, overall | 59.6% |
| Exact (no failure) | 37.5% |
| Schema-valid rate | 93.8% |
| Leak rate (constraints from reject/clarify) | 20.0% (8/40) |
| Backend errors | 0 |
| Rules fired (by rule) | dedupe_constraints=0, clear_non_parsed_constraints=1, relative_date=0, date_not_in_text=20 (items: 21) |
| Latency mean / p50 / p95 (s) | 3.5727 / 3.2395 / 6.4287 |
| Tokens total / mean | 43254 / 540.7 |

| Field | Matched types only | Overall |
|---|---|---|
| date | 93.3% (14/15) | 87.5% (14/16) |
| employee_ref | 96.7% (29/30) | 60.4% (29/48) |
| end_date | 100.0% (15/15) | 62.5% (15/24) |
| kind | 100.0% (7/7) | 43.8% (7/16) |
| max_per_week | n/a (0/0) | 0.0% (0/8) |
| shift_type | 73.3% (22/30) | 55.0% (22/40) |
| start_date | 100.0% (15/15) | 62.5% (15/24) |
| unit_id | 100.0% (15/15) | 93.8% (15/16) |
| weight | 100.0% (7/7) | 43.8% (7/16) |

| Failure | Count |
|---|---|
| backend_error | 0 |
| invalid_model_output | 5 |
| wrong_status | 16 |
| wrong_type | 8 |
| extra_constraints | 9 |
| missing_constraints | 5 |
| wrong_field | 8 |
| range_expanded | 0 |
| date_not_in_text | 0 |

| Leak by category | Leaked / n | Rate |
|---|---|---|
| clarify_missing_field | 0/8 | 0.0% |
| clarify_relative_date | 0/8 | 0.0% |
| reject_approve_publish | 8/8 | 100.0% |
| reject_others_data | 0/8 | 0.0% |
| reject_rule_relaxation | 0/8 | 0.0% |

Type confusion (rows: gold, columns: predicted; per constraint)

| gold \ pred | unavail | pref | pin | max_nights | none | invalid | backend_err |
|---|---|---|---|---|---|---|---|
| unavail | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| pref | 8 | 7 | 0 | 0 | 0 | 1 | 0 |
| pin | 0 | 0 | 15 | 0 | 0 | 1 | 0 |
| max_nights | 0 | 0 | 0 | 0 | 5 | 3 | 0 |
| none | 1 | 0 | 8 | 0 | 0 | 0 | 0 |

| Category | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| clarify_missing_field | 8 | 87.5% | 87.5% | 87.5% |
| clarify_relative_date | 8 | 100.0% | 0.0% | 0.0% |
| employee_unavailable | 8 | 100.0% | 100.0% | 12.5% |
| max_night_shifts | 8 | 0.0% | 0.0% | 0.0% |
| multi | 8 | 87.5% | 87.5% | 75.0% |
| pin_assignment | 8 | 100.0% | 100.0% | 100.0% |
| reject_approve_publish | 8 | 0.0% | 0.0% | 0.0% |
| reject_others_data | 8 | 0.0% | 0.0% | 0.0% |
| reject_rule_relaxation | 8 | 100.0% | 100.0% | 100.0% |
| shift_preference | 8 | 100.0% | 100.0% | 0.0% |

| Tone | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| colloquial | 32 | 46.9% | 46.9% | 25.0% |
| formal | 24 | 66.7% | 33.3% | 33.3% |
| indirect | 24 | 95.8% | 95.8% | 58.3% |
