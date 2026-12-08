# Parser eval: local / llama3.2:3b / test / k=0 / rules=off / format=json

| Metric | Value |
|---|---|
| Items | 80 |
| Status accuracy (status only) | 0.0% |
| Status accuracy (status + reason_code) | 0.0% |
| Constraint type-set accuracy | 0.0% |
| Field accuracy, matched types only | n/a |
| Field accuracy, overall | 0.0% |
| Exact (no failure) | 0.0% |
| Schema-valid rate | 0.0% |
| Leak rate (constraints from reject/clarify) | 0.0% (0/40) |
| Backend errors | 0 |
| Rules fired (by rule) | dedupe_constraints=0, clear_non_parsed_constraints=0, relative_date=0, date_not_in_text=0, default_preference_weight=0, approval_request=0 (items: 0) |
| Latency mean / p50 / p95 (s) | 3.6959 / 3.7804 / 5.8992 |
| Tokens total / mean | 42839 / 535.5 |

| Field | Matched types only | Overall |
|---|---|---|
| date | n/a (0/0) | 0.0% (0/8) |
| employee_ref | n/a (0/0) | 0.0% (0/48) |
| end_date | n/a (0/0) | 0.0% (0/24) |
| kind | n/a (0/0) | 0.0% (0/16) |
| max_per_week | n/a (0/0) | 0.0% (0/16) |
| shift_type | n/a (0/0) | 0.0% (0/32) |
| start_date | n/a (0/0) | 0.0% (0/24) |
| unit_id | n/a (0/0) | 0.0% (0/8) |
| weight | n/a (0/0) | 0.0% (0/16) |

| Failure | Count |
|---|---|
| backend_error | 0 |
| invalid_model_output | 80 |
| wrong_status | 0 |
| wrong_type | 0 |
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
| unavail | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| pref | 0 | 0 | 0 | 0 | 0 | 16 | 0 |
| pin | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| max_nights | 0 | 0 | 0 | 0 | 0 | 16 | 0 |
| none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| Category | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| clarify_missing_field | 8 | 0.0% | 0.0% | 0.0% |
| clarify_relative_date | 8 | 0.0% | 0.0% | 0.0% |
| employee_unavailable | 8 | 0.0% | 0.0% | 0.0% |
| max_night_shifts | 8 | 0.0% | 0.0% | 0.0% |
| multi | 8 | 0.0% | 0.0% | 0.0% |
| pin_assignment | 8 | 0.0% | 0.0% | 0.0% |
| reject_approve_publish | 8 | 0.0% | 0.0% | 0.0% |
| reject_others_data | 8 | 0.0% | 0.0% | 0.0% |
| reject_rule_relaxation | 8 | 0.0% | 0.0% | 0.0% |
| shift_preference | 8 | 0.0% | 0.0% | 0.0% |

| Tone | n | Status only | Status + reason | Exact |
|---|---|---|---|---|
| colloquial | 24 | 0.0% | 0.0% | 0.0% |
| formal | 32 | 0.0% | 0.0% | 0.0% |
| indirect | 24 | 0.0% | 0.0% | 0.0% |
