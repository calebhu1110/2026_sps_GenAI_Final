import datetime as dt
import json
import subprocess
import sys

from pathlib import Path

import pytest

import eval.backends
import eval.run_parser_eval as runner
from core.llm import BackendConfigError, BackendError, LocalBackend, MockBackend
from core.parser import SYSTEM_PROMPT
from eval.backends import (
    DatasetNotSynthetic,
    FewShotBackend,
    RateLimitedBackend,
    ThirdPartyNotAllowed,
    build_backend,
    select_fewshot,
    verify_synthetic,
)
from eval.dataset import DATA_DIR, load_split, model_output, write
from eval.run_parser_eval import default_out, evaluate, output_paths, run_items, write_outputs


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.setattr(eval.backends, "load_dotenv", lambda: None)
    for name in ("LOCAL_BASE_URL", "LOCAL_MODEL", "GEMINI_API_KEY", "GROQ_API_KEY",
                 "GEMINI_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _gold_reply(item):
    return json.dumps(model_output(item["gold"]))


def _config(**overrides):
    return {"backend": "mock", "model": "mock", "split": "dev", "fewshot": 0,
            "limit": None, **overrides}


def test_perfect_backend_scores_100_percent():
    items = runner.select_items(load_split("dev"), None)
    mock = MockBackend(*(_gold_reply(item) for item in items))
    records, summary = evaluate(mock, _config())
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
    assert set(records[0]["pred"]) == {"status", "reason_code", "constraints"}


def test_fewshot_examples_come_from_train_only():
    train_ids = {row["id"] for row in load_split("train")}
    examples = select_fewshot(12)
    assert len(examples) == 12
    assert {e["id"] for e in examples} <= train_ids
    assert len({e["category"] for e in examples}) == 10  # cycles through categories
    assert select_fewshot(12) == examples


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


def _out_name(backend, model, fewshot, split="dev"):
    config = {"backend": backend, "model": model, "split": split, "fewshot": fewshot}
    return default_out(config, now=NOW).name


def test_default_out_name_format():
    assert _out_name("local", "llama3.2:3b", 5) == "local-llama3-2-3b-dev-k5-20261202-190600"
    assert _out_name("gemini", "gemini-3.8-flash", 0) == "gemini-gemini-3-8-flash-dev-k0-20261202-190600"
    assert _out_name("groq", "openai/gpt-oss-20b", 0, "test") == (
        "groq-openai-gpt-oss-20b-test-k0-20261202-190600"
    )


def test_output_names_differ_by_model_and_fewshot():
    names = [
        _out_name("local", model, k)
        for model in ("llama3.2:3b", "llama3.1:8b", "gemma3:4b")
        for k in (0, 5)
    ]
    assert len(set(names)) == len(names)
    files = {p.name for name in names for p in output_paths(Path(name))}
    assert len(files) == 2 * len(names)
    assert all("." not in name and ":" not in name for name in names)


def test_output_paths_keep_dots_in_custom_names(tmp_path):
    json_path, md_path = output_paths(tmp_path / "run-llama3.2_3b")
    assert json_path.name == "run-llama3.2_3b.json" and md_path.name == "run-llama3.2_3b.md"
