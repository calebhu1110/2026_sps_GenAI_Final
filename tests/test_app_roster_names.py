"""Demo display names: cosmetic, by id, unique, and never part of core or eval data."""

import json

import pytest

from app.main import (
    ROSTER_NAMES_PATH,
    DemoConfigError,
    apply_roster_names,
    load_roster_names,
    load_scenario,
)
from core.datagen import generate

NAMES = load_roster_names()


def test_every_employee_has_a_unique_first_and_last_name():
    assert sorted(NAMES) == [f"E{i:02d}" for i in range(1, 26)]
    for part in (0, -1):
        words = [n.split()[part] for n in NAMES.values()]
        assert len(set(words)) == 25


def test_names_do_not_appear_in_train_dev_or_test_sentences():
    words = {w for n in NAMES.values() for w in n.lower().split()}
    for split in ("train", "train_sft", "dev", "test"):
        path = ROSTER_NAMES_PATH.parent.parent / "eval" / "data" / f"{split}.jsonl"
        text = path.read_text().lower()
        assert [w for w in words if f" {w}" in text or f"{w} " in text or f'"{w}' in text] == []


def test_apply_changes_only_names():
    base = generate(0)
    renamed = apply_roster_names(base, NAMES)
    assert [e.name for e in renamed.employees] == [NAMES[e.id] for e in base.employees]
    strip = lambda s: [e.model_dump(exclude={"name"}) for e in s.employees]  # noqa: E731
    assert strip(renamed) == strip(base)
    assert renamed.model_dump(exclude={"employees"}) == base.model_dump(exclude={"employees"})


def test_old_scenario_file_is_renamed_on_load(tmp_path):
    (tmp_path / "scenario.json").write_text(generate(0).model_dump_json())
    scenario = load_scenario(tmp_path)
    assert {e.id: e.name for e in scenario.employees} == NAMES
    stored = json.loads((tmp_path / "scenario.json").read_text())
    assert {e["id"]: e["name"] for e in stored["employees"]} == NAMES


def test_core_generator_keeps_its_names():
    assert generate(0).employees[3].name == "Kai Hale"  # eval data depends on this


@pytest.mark.parametrize("bad", [
    {"E01": "Ann Lee"},                                          # missing ids
    {**NAMES, "E02": NAMES["E01"].split()[0] + " Mitchell"},     # duplicate first name
])
def test_bad_name_maps_are_refused(tmp_path, bad):
    path = tmp_path / "names.json"
    path.write_text(json.dumps({"names": bad}))
    with pytest.raises(DemoConfigError):
        apply_roster_names(generate(0), load_roster_names(path))
