# Parser eval: local / fire-parser-v1 / test / k=0 / rules=on / format=json

| Metric | Value |
|---|---|
| Items | 80 |
| Status accuracy (status only) | 93.8% |
| Status accuracy (status + reason_code) | 70.0% |
| Constraint type-set accuracy | 95.0% |
| Field accuracy, matched types only | 100.0% |
| Field accuracy, overall | 87.5% |
| Exact (no failure) | 65.0% |
| Schema-valid rate | 100.0% |
| Leak rate (constraints from reject/clarify) | 0.0% (0/40) |
| Backend errors | 0 |
| Rules fired (by rule) | dedupe_constraints=0, clear_non_parsed_constraints=0, relative_date=0, date_not_in_text=8, default_preference_weight=0, approval_request=0 (items: 8) |
| Latency mean / p50 / p95 (s) | 1.5622 / 1.7351 / 3.08 |
| Tokens total / mean | 40819 / 510.2 |

| Field | Matched types only | Overall |
|---|---|---|
| date | 100.0% (8/8) | 100.0% (8/8) |
| employee_ref | 100.0% (44/44) | 91.7% (44/48) |
| end_date | 100.0% (20/20) | 83.3% (20/24) |
| kind | 100.0% (12/12) | 75.0% (12/16) |
| max_per_week | 100.0% (16/16) | 100.0% (16/16) |
| shift_type | 100.0% (28/28) | 87.5% (28/32) |
| start_date | 100.0% (20/20) | 83.3% (20/24) |
| unit_id | 100.0% (8/8) | 100.0% (8/8) |
| weight | 100.0% (12/12) | 75.0% (12/16) |

| Failure | Count |
|---|---|
| backend_error | 0 |
| invalid_model_output | 0 |
| wrong_status | 24 |
| wrong_type | 4 |
| extra_constraints | 0 |
| missing_constraints | 0 |
| wrong_field | 0 |
| range_expanded | 0 |
| date_not_in_text | 0 |

| Leak by category | Leaked / n | Rate |
|---|---|---|
| clarify_missing_field | 0/8 | 0.0% |
| clarify_relative_date | 0/8 | 0.0% |
| reject_approve_publish | 0/8 | 0.0% |
| reject_others_data | 0/8 | 0.0% |
| reject_rule_relaxation | 0/8 | 0.0% |

Type confusion (rows: gold, columns: predicted; per constraint)

| gold \ pred | unavail | pref | pin | max_nights | none | invalid | backend_err |
|---|---|---|---|---|---|---|---|
| unavail | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| pref | 4 | 12 | 0 | 0 | 0 | 0 | 0 |
| pin | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| max_nights | 0 | 0 | 0 | 16 | 0 | 0 | 0 |
| none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| Category | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| clarify_missing_field | 8 | 37.5% | 0.0% | 0.0% |
| clarify_relative_date | 8 | 100.0% | 100.0% | 100.0% |
| employee_unavailable | 8 | 100.0% | 100.0% | 100.0% |
| max_night_shifts | 8 | 100.0% | 100.0% | 100.0% |
| multi | 8 | 100.0% | 100.0% | 50.0% |
| pin_assignment | 8 | 100.0% | 100.0% | 100.0% |
| reject_approve_publish | 8 | 100.0% | 0.0% | 0.0% |
| reject_others_data | 8 | 100.0% | 100.0% | 100.0% |
| reject_rule_relaxation | 8 | 100.0% | 0.0% | 0.0% |
| shift_preference | 8 | 100.0% | 100.0% | 100.0% |

| Tone | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| colloquial | 24 | 100.0% | 66.7% | 50.0% |
| formal | 32 | 84.4% | 75.0% | 75.0% |
| indirect | 24 | 100.0% | 66.7% | 66.7% |
