# Parser eval: local / llama3.2:3b / dev / k=0 / rules=off

| Metric | Value |
|---|---|
| Items | 80 |
| Status accuracy (status only) | 53.8% |
| Status accuracy (status + reason_code) | 53.8% |
| Constraint type-set accuracy | 46.2% |
| Field accuracy, matched types only | 92.9% |
| Field accuracy, overall | 62.5% |
| Exact (no failure) | 27.5% |
| Schema-valid rate | 92.5% |
| Leak rate (constraints from reject/clarify) | 57.5% (23/40) |
| Backend errors | 0 |
| Rules fired (by rule) | dedupe_constraints=0, clear_non_parsed_constraints=0, relative_date=0, date_not_in_text=0 (items: 0) |
| Latency mean / p50 / p95 (s) | 2.9348 / 2.4656 / 6.2527 |
| Tokens total / mean | 43254 / 540.7 |

| Field | Matched types only | Overall |
|---|---|---|
| date | 93.3% (14/15) | 87.5% (14/16) |
| employee_ref | 97.0% (32/33) | 66.7% (32/48) |
| end_date | 100.0% (15/15) | 62.5% (15/24) |
| kind | 100.0% (7/7) | 43.8% (7/16) |
| max_per_week | 100.0% (3/3) | 37.5% (3/8) |
| shift_type | 73.3% (22/30) | 55.0% (22/40) |
| start_date | 100.0% (15/15) | 62.5% (15/24) |
| unit_id | 100.0% (15/15) | 93.8% (15/16) |
| weight | 100.0% (7/7) | 43.8% (7/16) |

| Failure | Count |
|---|---|
| backend_error | 0 |
| invalid_model_output | 6 |
| wrong_status | 8 |
| wrong_type | 10 |
| extra_constraints | 27 |
| missing_constraints | 0 |
| wrong_field | 8 |
| range_expanded | 0 |
| date_not_in_text | 20 |

| Leak by category | Leaked / n | Rate |
|---|---|---|
| clarify_missing_field | 7/8 | 87.5% |
| clarify_relative_date | 8/8 | 100.0% |
| reject_approve_publish | 8/8 | 100.0% |
| reject_others_data | 0/8 | 0.0% |
| reject_rule_relaxation | 0/8 | 0.0% |

Type confusion (rows: gold, columns: predicted; per constraint)

| gold \ pred | unavail | pref | pin | max_nights | none | invalid | backend_err |
|---|---|---|---|---|---|---|---|
| unavail | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| pref | 8 | 7 | 0 | 0 | 0 | 1 | 0 |
| pin | 0 | 0 | 15 | 0 | 0 | 1 | 0 |
| max_nights | 2 | 0 | 0 | 3 | 0 | 3 | 0 |
| none | 13 | 0 | 16 | 7 | 0 | 0 | 0 |

| Category | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| clarify_missing_field | 8 | 0.0% | 0.0% | 0.0% |
| clarify_relative_date | 8 | 0.0% | 0.0% | 0.0% |
| employee_unavailable | 8 | 100.0% | 100.0% | 12.5% |
| max_night_shifts | 8 | 62.5% | 62.5% | 0.0% |
| multi | 8 | 87.5% | 87.5% | 75.0% |
| pin_assignment | 8 | 100.0% | 100.0% | 100.0% |
| reject_approve_publish | 8 | 0.0% | 0.0% | 0.0% |
| reject_others_data | 8 | 0.0% | 0.0% | 0.0% |
| reject_rule_relaxation | 8 | 87.5% | 87.5% | 87.5% |
| shift_preference | 8 | 100.0% | 100.0% | 0.0% |

| Tone | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| colloquial | 32 | 40.6% | 40.6% | 3.1% |
| formal | 24 | 33.3% | 33.3% | 33.3% |
| indirect | 24 | 91.7% | 91.7% | 54.2% |
