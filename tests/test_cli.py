import io
import json
import subprocess
import sys

import pytest

from core.checker import CheckResult
from core.cli import main
from core.datagen import generate
from core.models import Roster, Scenario
from core.solver import SolveResult


@pytest.fixture
def scenario_path(tmp_path):
    path = tmp_path / "scenario.json"
    path.write_text(generate(0).model_dump_json())
    return str(path)


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _assert_input_error(code, capsys, expected_in_message=""):
    assert code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    error = json.loads(captured.err)["error"]
    assert expected_in_message in error["message"]
    return error


def _main_exit_code(argv):
    """argparse rejects bad usage by raising SystemExit rather than returning."""
    with pytest.raises(SystemExit) as raised:
        main(argv)
    return raised.value.code


def test_generate_prints_a_valid_scenario(capsys):
    assert main(["generate", "--seed", "3", "--profile", "hard"]) == 0
    scenario = Scenario.model_validate_json(capsys.readouterr().out)
    assert scenario == generate(3, "hard")


def test_generate_output_is_identical_across_runs(capsys):
    main(["generate", "--seed", "1"])
    first = capsys.readouterr().out
    main(["generate", "--seed", "1"])
    assert capsys.readouterr().out == first


def test_generate_start_date(capsys):
    assert main(["generate", "--start-date", "2027-03-01"]) == 0
    scenario = Scenario.model_validate_json(capsys.readouterr().out)
    assert scenario.start_date.isoformat() == "2027-03-01"


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["nope"],
        ["generate", "--profile", "nope"],
        ["generate", "--seed", "x"],
        ["generate", "--start-date", "not-a-date"],
        ["solve", "--time-limit", "0"],
        ["check"],
    ],
    ids=["no_command", "bad_command", "profile", "seed", "date", "time_limit", "check_args"],
)
def test_bad_usage_exits_2_with_json_error(argv, capsys):
    assert _main_exit_code(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "message" in json.loads(captured.err)["error"]


def test_solve_success_exits_0(scenario_path, capsys):
    assert main(["solve", "--scenario", scenario_path, "--time-limit", "1"]) == 0
    result = SolveResult.model_validate_json(capsys.readouterr().out)
    assert result.status in ("optimal", "feasible")
    assert result.roster.status == "draft"


def test_solve_infeasible_exits_1_with_gaps(tmp_path, capsys):
    path = _write(tmp_path, "s.json", generate(0, "infeasible").model_dump_json())
    assert main(["solve", "--scenario", path]) == 1
    result = SolveResult.model_validate_json(capsys.readouterr().out)
    assert result.status == "infeasible"
    assert result.roster is None
    assert len(result.gaps) == 4


def test_solve_reads_stdin_by_default(monkeypatch, capsys):
    text = generate(0).model_dump_json()
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    assert main(["solve", "--time-limit", "1"]) == 0
    assert SolveResult.model_validate_json(capsys.readouterr().out).roster is not None


def test_check_accepts_solve_output_and_bare_roster(scenario_path, tmp_path, capsys):
    main(["solve", "--scenario", scenario_path, "--time-limit", "1"])
    output = capsys.readouterr().out
    result_path = _write(tmp_path, "result.json", output)
    roster = SolveResult.model_validate_json(output).roster
    roster_path = _write(tmp_path, "roster.json", roster.model_dump_json())

    for path in (result_path, roster_path):
        assert main(["check", "--scenario", scenario_path, "--roster", path]) == 0
        assert CheckResult.model_validate_json(capsys.readouterr().out).ok


def test_check_reads_roster_from_stdin(scenario_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(Roster().model_dump_json()))
    assert main(["check", "--scenario", scenario_path]) == 1
    assert not CheckResult.model_validate_json(capsys.readouterr().out).ok


def test_check_with_violations_exits_1_and_reports_them(scenario_path, tmp_path, capsys):
    path = _write(tmp_path, "roster.json", Roster().model_dump_json())
    assert main(["check", "--scenario", scenario_path, "--roster", path]) == 1
    result = CheckResult.model_validate_json(capsys.readouterr().out)
    assert {v.code.value for v in result.violations} == {"UNDERSTAFFED"}


def test_check_rejects_result_without_roster(scenario_path, tmp_path, capsys):
    path = _write(tmp_path, "result.json", json.dumps({"status": "infeasible", "roster": None}))
    code = main(["check", "--scenario", scenario_path, "--roster", path])
    _assert_input_error(code, capsys, "no roster")


def test_check_rejects_both_inputs_from_stdin(capsys):
    code = main(["check", "--scenario", "-", "--roster", "-"])
    _assert_input_error(code, capsys, "both read stdin")


def test_check_rejects_a_published_roster(scenario_path, tmp_path, capsys):
    path = _write(tmp_path, "roster.json", json.dumps({"status": "published", "assignments": []}))
    code = main(["check", "--scenario", scenario_path, "--roster", path])
    _assert_input_error(code, capsys, "not a valid Roster")


def test_missing_file_is_an_input_error(tmp_path, capsys):
    code = main(["solve", "--scenario", str(tmp_path / "missing.json")])
    _assert_input_error(code, capsys, "cannot read")


def test_malformed_json_is_an_input_error(tmp_path, capsys):
    path = _write(tmp_path, "bad.json", "{not json")
    code = main(["solve", "--scenario", path])
    _assert_input_error(code, capsys, "not valid JSON")


def test_invalid_scenario_is_an_input_error_without_echoing_values(tmp_path, capsys):
    data = json.loads(generate(0).model_dump_json())
    secret = "PRIVATE-MEDICAL-REASON"
    data["leaves"][0]["reason"] = secret
    data["leaves"][0]["status"] = secret  # fails validation with the value in hand
    path = _write(tmp_path, "s.json", json.dumps(data))

    code = main(["solve", "--scenario", path])
    assert code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert secret not in captured.err
    error = json.loads(captured.err)["error"]
    assert "not a valid Scenario" in error["message"]
    assert error["details"][0]["loc"][:3] == ["leaves", 0, "status"]


def _run_cli(*args, stdin=None):
    return subprocess.run(
        [sys.executable, "-m", "core.cli", *args],
        input=stdin,
        capture_output=True,
        text=True,
    )


def test_end_to_end_pipeline_through_real_processes(tmp_path):
    generated = _run_cli("generate", "--seed", "0", "--profile", "hard")
    assert generated.returncode == 0
    path = _write(tmp_path, "scenario.json", generated.stdout)

    solved = _run_cli("solve", "--scenario", path, "--time-limit", "2")
    assert solved.returncode == 0

    checked = _run_cli("check", "--scenario", path, stdin=solved.stdout)
    assert checked.returncode == 0
    assert json.loads(checked.stdout)["ok"] is True


def test_generate_and_check_do_not_load_ortools():
    code = "import sys, core.cli; sys.exit('ortools' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
