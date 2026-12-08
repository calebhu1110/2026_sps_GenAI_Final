import datetime as dt
import json
import subprocess
import sys

from pathlib import Path

import pytest

import eval.backends
import eval.run_parser_eval as runner
from core.llm import (
    BackendConfigError,
    BackendError,
    LocalBackend,
    MockBackend,
    default_format_mode,
)
from core.parser import SYSTEM_PROMPT
from core.rules import RULE_NAMES
from eval.backends import (
    DEFAULT_FEWSHOT_K,
    OUTCOME_GROUPS,
    DatasetNotSynthetic,
    FewShotBackend,
    RateLimitedBackend,
    ThirdPartyNotAllowed,
    build_backend,
    select_fewshot,
    verify_synthetic,
)
from eval.dataset import CATEGORIES, DATA_DIR, load_split, model_output, write
from eval.run_parser_eval import default_out, evaluate, output_paths, run_items, write_outputs


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.setattr(eval.backends, "load_dotenv", lambda: None)
    for name in ("LOCAL_BASE_URL", "LOCAL_MODEL", "LOCAL_MAX_TOKENS", "LOCAL_FORMAT_MODE",
                 "GEMINI_API_KEY",
                 "GROQ_API_KEY", "GEMINI_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _gold_reply(item):
    return json.dumps(model_output(item["gold"]))


def _config(**overrides):
    return {"backend": "mock", "model": "mock", "split": "dev", "fewshot": 0,
            "limit": None, **overrides}


def test_perfect_backend_scores_100_percent():
    # Tests the scorer, so the rules are off: default_preference_weight is a
    # wording heuristic and may disagree with some held-out gold weights.
    items = runner.select_items(load_split("dev"), None)
    mock = MockBackend(*(_gold_reply(item) for item in items))
    records, summary = evaluate(mock, _config(rules="off"))
    assert summary["n"] == len(items) == 80
    assert summary["exact_accuracy"] == 1.0
    assert summary["schema_valid_rate"] == 1.0
    assert all(r["pred"]["status"] == r["gold"]["status"] for r in records)


def test_bad_replies_are_classified():
    items = runner.select_items(load_split("dev"), 3)
    mock = MockBackend("not json", BackendError("rate_limited"), _gold_reply(items[2]))
    records, summary = evaluate(mock, _config(limit=3))
    assert [r["score"]["failures"] for r in records] == [
        ["invalid_model_output"], ["backend_error"], []
    ]
    assert summary["schema_valid_rate"] == 0.5


def test_limit_samples_across_families():
    items = runner.select_items(load_split("dev"), 10)
    assert len({i["template_family"] for i in items}) > 3


def test_records_hold_no_raw_model_text():
    items = runner.select_items(load_split("dev"), 1)
    secret = "RAW-REPLY-MARKER"
    records = run_items(items, MockBackend(json.dumps({"junk": secret})))
    assert secret not in json.dumps(records)
    assert set(records[0]["pred"]) == {"status", "reason_code", "constraints", "rules_applied"}
    assert set(records[0]["pred"]["rules_applied"]) <= set(RULE_NAMES)


def _families(split):
    return {row["template_family"] for row in load_split(split)}


def test_default_fewshot_covers_every_category_once():
    examples = select_fewshot(DEFAULT_FEWSHOT_K)
    assert DEFAULT_FEWSHOT_K == 10
    assert sorted(e["category"] for e in examples) == sorted(CATEGORIES)


@pytest.mark.parametrize("k", [3, 5, 10, 12, 20])
def test_fewshot_comes_from_distinct_train_families_only(k):
    examples = select_fewshot(k)
    families = [e["template_family"] for e in examples]
    assert len(examples) == k
    assert len(set(families)) == k  # every example from a different family
    assert {e["id"] for e in examples} <= {row["id"] for row in load_split("train")}
    assert not set(families) & (_families("dev") | _families("test"))


def test_fewshot_order_is_shuffled_not_grouped_by_category():
    categories = [e["category"] for e in select_fewshot(10)]
    assert categories != list(CATEGORIES)
    assert categories != sorted(categories)


def test_fewshot_is_fixed_per_seed():
    assert select_fewshot(10, seed=0) == select_fewshot(10, seed=0)
    assert select_fewshot(10, seed=0) != select_fewshot(10, seed=1)


@pytest.mark.parametrize("k", [3, 5])
def test_small_k_spreads_across_outcome_groups(k):
    for seed in range(5):
        categories = [e["category"] for e in select_fewshot(k, seed=seed)]
        assert len(set(categories)) == k
        for group in OUTCOME_GROUPS.values():
            assert set(categories) & set(group), (seed, categories)
    picked = {frozenset(e["category"] for e in select_fewshot(k, seed=s)) for s in range(5)}
    assert picked != {frozenset(CATEGORIES[:k])}  # not always the first k categories


def test_fewshot_larger_than_train_families_is_an_error():
    with pytest.raises(ValueError):
        select_fewshot(45)


def test_fewshot_appends_examples_and_k0_is_the_production_prompt():
    mock = MockBackend("{}", "{}")
    FewShotBackend(mock, []).complete_json(SYSTEM_PROMPT, "u", {})
    FewShotBackend(mock, select_fewshot(2)).complete_json(SYSTEM_PROMPT, "u", {})
    assert mock.calls[0].system == SYSTEM_PROMPT
    assert mock.calls[1].system.startswith(SYSTEM_PROMPT)
    assert mock.calls[1].system.count("Request: ") == 2


def test_evaluate_records_fewshot_ids_and_never_uses_eval_items_as_examples():
    config = _config(fewshot=5, limit=2)
    items = runner.select_items(load_split("dev"), 2)
    evaluate(MockBackend(*(_gold_reply(i) for i in items)), config)
    dev_ids = {row["id"] for row in load_split("dev")}
    assert len(config["fewshot_ids"]) == 5
    assert not set(config["fewshot_ids"]) & dev_ids


def test_outputs_are_written(tmp_path):
    items = runner.select_items(load_split("dev"), 2)
    config = _config(limit=2)
    records, summary = evaluate(MockBackend(*(_gold_reply(i) for i in items)), config)
    table = write_outputs(tmp_path / "run", config, records, summary)
    payload = json.loads((tmp_path / "run.json").read_text())
    assert payload["summary"]["n"] == 2 and len(payload["records"]) == 2
    assert (tmp_path / "run.md").read_text() == table


@pytest.mark.parametrize("name", ["gemini", "groq"])
def test_third_party_needs_explicit_opt_in(clean_env, name):
    clean_env.setenv("GEMINI_API_KEY", "fake")
    clean_env.setenv("GROQ_API_KEY", "fake")
    with pytest.raises(ThirdPartyNotAllowed):
        build_backend(name)


@pytest.mark.parametrize("name", ["gemini", "groq"])
def test_cli_refuses_third_party_without_flag(clean_env, name, capsys):
    assert runner.main(["--backend", name, "--limit", "1"]) == 2
    assert "--allow-third-party" in capsys.readouterr().err


def test_refusal_happens_before_any_sdk_is_loaded():
    code = (
        "import sys, eval.run_parser_eval as r\n"
        "assert r.main(['--backend', 'gemini', '--limit', '1']) == 2\n"
        "loaded = [m for m in sys.modules if m == 'groq' or m.startswith('google.genai')]\n"
        "sys.exit(f'loaded {loaded}' if loaded else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_third_party_requires_verified_synthetic_dataset(clean_env, tmp_path):
    write(tmp_path)
    verify_synthetic(tmp_path)  # untouched copy passes
    with open(tmp_path / "dev.jsonl", "a") as handle:
        handle.write('{"text": "real person"}\n')
    with pytest.raises(DatasetNotSynthetic):
        build_backend("gemini", allow_third_party=True, data_dir=tmp_path)


def test_committed_dataset_verifies():
    verify_synthetic(DATA_DIR)


def test_local_is_default_and_needs_settings(clean_env):
    with pytest.raises(BackendConfigError, match="LOCAL_MODEL"):
        build_backend("local")
    clean_env.setenv("LOCAL_MODEL", "gemma3:4b")
    with pytest.raises(BackendConfigError, match="LOCAL_BASE_URL"):
        build_backend("local")
    clean_env.setenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
    backend, model = build_backend("local", "other:1b")
    assert isinstance(backend, LocalBackend) and model == "other:1b"


def test_rate_limiter_spaces_calls():
    now = [100.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(round(seconds, 3))
        now[0] += seconds

    limited = RateLimitedBackend(MockBackend("a", "b", "c"), 5.0, clock=lambda: now[0], sleep=sleep)
    limited.complete_json("s", "u", {})
    now[0] += 2.0
    limited.complete_json("s", "u", {})
    now[0] += 10.0
    limited.complete_json("s", "u", {})
    assert sleeps == [3.0]


def test_diagnose_prints_raw_reply_and_validation_errors():
    import io

    from eval.diagnose_raw import diagnose

    items = runner.select_items(load_split("dev"), 2)
    out = io.StringIO()
    diagnose(MockBackend('{"outcome": "parsed"}', _gold_reply(items[1])), items, out=out)
    text = out.getvalue()
    assert '{"outcome": "parsed"}' in text
    assert "json: ok" in text
    assert "validation: 2 error(s)" in text  # reason_code and constraints missing
    assert "  - reason_code: missing" in text
    assert "validation: ok" in text


def test_diagnose_only_accepts_dataset_ids(clean_env, capsys):
    from eval.diagnose_raw import main

    assert main(["--ids", "made-up#00"]) == 2
    assert "not in the dev split" in capsys.readouterr().err


NOW = dt.datetime(2026, 12, 2, 19, 6, 0)


def _out_name(backend, model, fewshot, split="dev", rules="on"):
    config = {"backend": backend, "model": model, "split": split, "fewshot": fewshot,
              "rules": rules}
    return default_out(config, now=NOW).name


def test_default_out_name_format():
    assert _out_name("local", "llama3.2:3b", 5) == (
        "local-llama3-2-3b-dev-k5-ruleson-20261202-190600"
    )
    assert _out_name("gemini", "gemini-3.8-flash", 0) == (
        "gemini-gemini-3-8-flash-dev-k0-ruleson-20261202-190600"
    )
    assert _out_name("groq", "openai/gpt-oss-20b", 0, "test", rules="off") == (
        "groq-openai-gpt-oss-20b-test-k0-rulesoff-20261202-190600"
    )


def test_output_names_differ_by_model_and_fewshot():
    names = [
        _out_name("local", model, k)
        for model in ("llama3.2:3b", "llama3.1:8b", "gemma3:4b")
        for k in (0, 5)
    ] + [_out_name("local", "gemma3:4b", 0, rules="off")]
    assert len(set(names)) == len(names)
    files = {p.name for name in names for p in output_paths(Path(name))}
    assert len(files) == 2 * len(names)
    assert all("." not in name and ":" not in name for name in names)


def test_output_paths_keep_dots_in_custom_names(tmp_path):
    json_path, md_path = output_paths(tmp_path / "run-llama3.2_3b")
    assert json_path.name == "run-llama3.2_3b.json" and md_path.name == "run-llama3.2_3b.md"


class _CappedMock(MockBackend):
    max_tokens = 384


def test_cli_records_fewshot_and_token_settings(tmp_path, monkeypatch):
    items = runner.select_items(load_split("dev"), 2)
    mock = _CappedMock(*(_gold_reply(i) for i in items))
    monkeypatch.setattr(runner, "build_backend", lambda *a, **k: (mock, "fake-model"))
    out = tmp_path / "run"
    code = runner.main(["--limit", "2", "--fewshot", "4", "--fewshot-seed", "7",
                        "--out", str(out)])
    assert code == 0
    config = json.loads((tmp_path / "run.json").read_text())["config"]
    assert config["fewshot"] == 4 and config["fewshot_seed"] == 7
    assert config["fewshot_ids"] == [e["id"] for e in select_fewshot(4, seed=7)]
    assert config["max_output_tokens"] == 384
    assert len(mock.calls) == 2
    assert mock.calls[0].system.count("Request: ") == 4


def test_cli_default_is_ten_shot(tmp_path, monkeypatch):
    items = runner.select_items(load_split("dev"), 1)
    mock = MockBackend(*(_gold_reply(i) for i in items))
    monkeypatch.setattr(runner, "build_backend", lambda *a, **k: (mock, "fake-model"))
    assert runner.main(["--limit", "1", "--out", str(tmp_path / "run")]) == 0
    config = json.loads((tmp_path / "run.json").read_text())["config"]
    assert config["fewshot"] == 10 and len(config["fewshot_ids"]) == 10
    assert config["max_output_tokens"] is None  # mock sets no cap


def test_build_local_backend_uses_token_cap(clean_env):
    clean_env.setenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
    clean_env.setenv("LOCAL_MAX_TOKENS", "300")
    backend, _ = build_backend("local", "m")
    assert backend.max_tokens == 300


# --rules on|off

DUPLICATED = {"outcome": "rejected", "reason_code": "out_of_scope", "constraints": [
    {"type": "max_night_shifts", "employee_ref": "E01", "max_per_week": 2}
]}


@pytest.mark.parametrize("flag,expected", [("on", "out_of_scope"), ("off", "invalid_model_output")])
def test_cli_rules_flag_reaches_the_parser(tmp_path, monkeypatch, flag, expected):
    mock = MockBackend(json.dumps(DUPLICATED))
    monkeypatch.setattr(runner, "build_backend", lambda *a, **k: (mock, "fake-model"))
    out = tmp_path / "run"
    assert runner.main(["--limit", "1", "--fewshot", "0", "--rules", flag,
                        "--out", str(out)]) == 0
    payload = json.loads((tmp_path / "run.json").read_text())
    assert payload["config"]["rules"] == flag
    assert payload["records"][0]["pred"]["reason_code"] == expected
    table = (tmp_path / "run.md").read_text()
    assert f"rules={flag}" in table
    fired = 1 if flag == "on" else 0
    assert (f"| Rules fired (by rule) | dedupe_constraints=0, clear_non_parsed_constraints="
            f"{fired}, relative_date=0, date_not_in_text=0, default_preference_weight=0, "
            f"approval_request=0 "
            f"(items: {fired}) |") in table


def test_cli_default_rules_on_and_named_in_file(tmp_path, monkeypatch):
    items = runner.select_items(load_split("dev"), 1)
    mock = MockBackend(*(_gold_reply(i) for i in items))
    monkeypatch.setattr(runner, "build_backend", lambda *a, **k: (mock, "fake-model"))
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    assert runner.main(["--limit", "1", "--fewshot", "0"]) == 0
    names = [p.name for p in tmp_path.iterdir()]
    assert len(names) == 2 and all("-ruleson-" in name for name in names)


def test_old_results_without_rules_still_render():
    from eval.scoring import summary_table

    items = runner.select_items(load_split("dev"), 2)
    _, summary = evaluate(MockBackend(*(_gold_reply(i) for i in items)), _config(limit=2))
    del summary["rules_applied"], summary["items_with_rules"]
    table = summary_table(summary, _config())
    assert "rules=n/a" in table and "| Rules fired (by rule) | n/a |" in table


# --format-mode schema|json|none


def _capture_build(monkeypatch, module, mock):
    seen = {}

    def fake_build(*args, **kwargs):
        seen.update(kwargs)
        # Like LocalBackend: no explicit mode means the model's default.
        mock.format_mode = kwargs.get("format_mode") or default_format_mode("fake-model")
        return mock, "fake-model"

    monkeypatch.setattr(module, "build_backend", fake_build)
    return seen


def test_cli_default_format_mode_is_schema_and_not_in_name(tmp_path, monkeypatch):
    items = runner.select_items(load_split("dev"), 1)
    seen = _capture_build(monkeypatch, runner, MockBackend(_gold_reply(items[0])))
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    assert runner.main(["--limit", "1", "--fewshot", "0"]) == 0
    assert seen["format_mode"] is None  # not set: env, then the model's default
    json_file = next(tmp_path.glob("*.json"))
    assert "fmt" not in json_file.name
    payload = json.loads(json_file.read_text())
    assert payload["config"]["format_mode"] == "schema"


@pytest.mark.parametrize("mode", ["json", "none"])
def test_cli_format_mode_is_passed_recorded_and_named(tmp_path, monkeypatch, mode):
    items = runner.select_items(load_split("dev"), 1)
    seen = _capture_build(monkeypatch, runner, MockBackend(_gold_reply(items[0])))
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    assert runner.main(["--limit", "1", "--fewshot", "0", "--format-mode", mode]) == 0
    assert seen["format_mode"] == mode
    json_file = next(tmp_path.glob("*.json"))
    assert f"-fmt{mode}-" in json_file.name
    assert json.loads(json_file.read_text())["config"]["format_mode"] == mode
    assert f"format={mode}" in next(tmp_path.glob("*.md")).read_text()


def test_default_out_adds_format_only_when_not_schema():
    base = {"backend": "local", "model": "fire-parser-v1", "split": "dev", "fewshot": 0}
    assert default_out(base, now=NOW).name == "local-fire-parser-v1-dev-k0-ruleson-20261202-190600"
    assert default_out({**base, "format_mode": "schema"}, now=NOW).name == (
        "local-fire-parser-v1-dev-k0-ruleson-20261202-190600"
    )
    assert default_out({**base, "format_mode": "json"}, now=NOW).name == (
        "local-fire-parser-v1-dev-k0-ruleson-fmtjson-20261202-190600"
    )


@pytest.mark.parametrize("backend", ["gemini", "groq"])
def test_non_schema_format_mode_is_refused_for_third_party(clean_env, backend):
    with pytest.raises(BackendConfigError, match="only applies to the local backend"):
        build_backend(backend, "m", allow_third_party=True, format_mode="json")


@pytest.mark.parametrize("mode", ["schema", "json", "none"])
def test_build_local_backend_uses_format_mode(clean_env, mode):
    clean_env.setenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
    backend, _ = build_backend("local", "m", format_mode=mode)
    assert backend.format_mode == mode


def test_build_local_backend_format_mode_defaults_to_schema(clean_env):
    clean_env.setenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
    backend, _ = build_backend("local", "m")
    assert backend.format_mode == "schema"


def test_diagnose_passes_and_prints_format_mode(clean_env, monkeypatch, capsys):
    import eval.diagnose_raw as diag

    items = load_split("dev")
    seen = _capture_build(monkeypatch, diag, MockBackend(_gold_reply(items[0])))
    assert diag.main(["--ids", items[0]["id"], "--fewshot", "0", "--format-mode", "none"]) == 0
    assert seen["format_mode"] == "none"
    assert "format_mode=none" in capsys.readouterr().out


# Per-model default format mode: json for fire-parser-v1 only.


@pytest.mark.parametrize(
    "model,mode",
    [("fire-parser-v1", "json"), ("fire-parser-v1:latest", "json"),
     ("llama3.2:3b", "schema"), ("gemma3:4b", "schema"), ("fire-parser-v10", "schema")],
)
def test_build_local_backend_uses_the_models_default_mode(clean_env, model, mode):
    clean_env.setenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
    backend, _ = build_backend("local", model)
    assert backend.format_mode == mode


def test_explicit_mode_and_env_override_the_models_default(clean_env):
    clean_env.setenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
    assert build_backend("local", "fire-parser-v1", format_mode="schema")[0].format_mode == "schema"
    clean_env.setenv("LOCAL_FORMAT_MODE", "none")
    assert build_backend("local", "fire-parser-v1")[0].format_mode == "none"
    assert build_backend("local", "fire-parser-v1", format_mode="json")[0].format_mode == "json"


def test_cli_records_fire_parser_default_as_json(tmp_path, monkeypatch, clean_env):
    clean_env.setenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
    items = runner.select_items(load_split("dev"), 1)
    real_build = runner.build_backend

    def build(*args, **kwargs):
        backend, model = real_build("local", "fire-parser-v1", format_mode=kwargs["format_mode"])
        mock = MockBackend(_gold_reply(items[0]))
        mock.format_mode = backend.format_mode
        return mock, model

    monkeypatch.setattr(runner, "build_backend", build)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    assert runner.main(["--limit", "1", "--fewshot", "0"]) == 0
    json_file = next(tmp_path.glob("*.json"))
    assert "-fmtjson-" in json_file.name
    assert json.loads(json_file.read_text())["config"]["format_mode"] == "json"
