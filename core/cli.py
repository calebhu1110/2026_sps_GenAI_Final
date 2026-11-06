"""Command line interface: JSON in, JSON out.

    python -m core.cli generate --seed 0 --profile hard > scenario.json
    python -m core.cli solve --scenario scenario.json > result.json
    python -m core.cli check --scenario scenario.json --roster result.json

Results go to stdout. Input errors go to stderr as {"error": {...}}, with
nothing on stdout. `-` means stdin, and pipelines work:

    python -m core.cli solve --scenario s.json | python -m core.cli check --scenario s.json

Exit codes:
    0  success: scenario generated, roster found, or roster passed the checker
    1  valid run with a negative answer: no roster, or roster has violations
    2  bad usage or bad input
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, NoReturn, get_args

from pydantic import BaseModel, ValidationError

from core.checker import check
from core.datagen import DEFAULT_START_DATE, generate
from core.models import Profile, Roster, Scenario

EXIT_OK = 0
EXIT_NEGATIVE = 1
EXIT_BAD_INPUT = 2

_STDIN = "-"


class _InputError(Exception):
    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        _print_error(_InputError(message))
        raise SystemExit(EXIT_BAD_INPUT)


def _print_error(error: _InputError) -> None:
    body = {"message": error.message}
    if error.details is not None:
        body["details"] = error.details
    print(json.dumps({"error": body}, indent=2), file=sys.stderr)


def _print_model(model: BaseModel) -> None:
    print(model.model_dump_json(indent=2))


def _read_json(path: str) -> Any:
    source = "stdin" if path == _STDIN else path
    try:
        text = sys.stdin.read() if path == _STDIN else Path(path).read_text("utf-8")
        return json.loads(text)
    except OSError as error:
        raise _InputError(f"cannot read {source}: {error.strerror}") from error
    except UnicodeDecodeError as error:
        raise _InputError(f"{source} is not UTF-8 text") from error
    except json.JSONDecodeError as error:
        raise _InputError(f"{source} is not valid JSON: {error}") from error


def _validate(model_type: type[BaseModel], data: Any, source: str) -> Any:
    try:
        return model_type.model_validate(data)
    except ValidationError as error:
        # Leave the input values out: they can contain private fields.
        details = json.loads(error.json(include_input=False, include_url=False))
        raise _InputError(
            f"{source} is not a valid {model_type.__name__}", details
        ) from error


def _load_scenario(path: str) -> Scenario:
    return _validate(Scenario, _read_json(path), f"scenario {path}")


def _load_roster(path: str) -> Roster:
    """Accepts a bare roster, or the result that `solve` prints."""
    data = _read_json(path)
    if isinstance(data, dict) and "roster" in data:
        data = data["roster"]
        if data is None:
            raise _InputError(f"{path} contains no roster: the solver did not find one")
    return _validate(Roster, data, f"roster {path}")


def _generate(args: argparse.Namespace) -> int:
    _print_model(generate(args.seed, args.profile, args.start_date))
    return EXIT_OK


def _solve(args: argparse.Namespace) -> int:
    scenario = _load_scenario(args.scenario)
    # Imported here so that `generate` and `check` never load OR-Tools.
    from core.solver import solve

    result = solve(scenario, time_limit_s=args.time_limit, seed=args.seed)
    _print_model(result)
    return EXIT_OK if result.roster is not None else EXIT_NEGATIVE


def _check(args: argparse.Namespace) -> int:
    if args.scenario == _STDIN and args.roster == _STDIN:
        raise _InputError("--scenario and --roster cannot both read stdin")
    result = check(_load_scenario(args.scenario), _load_roster(args.roster))
    _print_model(result)
    return EXIT_OK if result.ok else EXIT_NEGATIVE


def _positive_float(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise ValueError(f"{text} is not positive")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(
        prog="python -m core.cli", description="Fire-station scheduling core."
    )
    commands = parser.add_subparsers(
        dest="command", required=True, parser_class=_JsonArgumentParser
    )

    generate_cmd = commands.add_parser("generate", help="print a synthetic scenario")
    generate_cmd.add_argument("--seed", type=int, default=0)
    generate_cmd.add_argument(
        "--profile", choices=get_args(Profile), default="baseline"
    )
    generate_cmd.add_argument(
        "--start-date",
        type=dt.date.fromisoformat,
        default=DEFAULT_START_DATE,
        help="YYYY-MM-DD (default: %(default)s)",
    )
    generate_cmd.set_defaults(run=_generate)

    solve_cmd = commands.add_parser("solve", help="build a draft roster")
    solve_cmd.add_argument(
        "--scenario", default=_STDIN, help="scenario JSON path, or - for stdin (default)"
    )
    solve_cmd.add_argument(
        "--time-limit",
        type=_positive_float,
        default=30,
        help="CP-SAT deterministic time, roughly seconds (default: %(default)s)",
    )
    solve_cmd.add_argument("--seed", type=int, default=0)
    solve_cmd.set_defaults(run=_solve)

    check_cmd = commands.add_parser("check", help="validate a roster")
    check_cmd.add_argument("--scenario", required=True, help="scenario JSON path, or -")
    check_cmd.add_argument(
        "--roster",
        default=_STDIN,
        help="roster or solve-result JSON path, or - for stdin (default)",
    )
    check_cmd.set_defaults(run=_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except _InputError as error:
        _print_error(error)
        return EXIT_BAD_INPUT


if __name__ == "__main__":
    raise SystemExit(main())
