import datetime as dt
import json
from collections import Counter

import pytest
from pydantic import TypeAdapter

from core.models import ConstraintSpec
from core.parser import SYSTEM_PROMPT, _ModelOutput
from eval import dataset
from eval.dataset import (
    CATEGORIES,
    DATA_DIR,
    SPLITS,
    TONES,
    build,
    date_in_text,
    model_output,
    render_files,
)

CONSTRAINT = TypeAdapter(ConstraintSpec)


@pytest.fixture(scope="module")
def rows():
    return build()


@pytest.fixture(scope="module")
def files():
    return render_files()


def test_generation_is_deterministic(files):
    assert render_files() == files


def test_committed_dataset_is_up_to_date(files):
    """eval/data must be exactly what the generator produces; rebuild if this fails."""
    for name, content in files.items():
        assert (DATA_DIR / name).read_text(encoding="utf-8") == content, name


def test_splits_share_no_template_family(rows):
    families = {split: {r["template_family"] for r in rows[split]} for split in SPLITS}
    assert not families["train"] & families["test"]
    assert not families["train"] & families["dev"]
    assert not families["dev"] & families["test"]


def test_ids_and_texts_are_unique(rows):
    everything = [r for split in SPLITS for r in rows[split]]
    assert len({r["id"] for r in everything}) == len(everything)
    assert len({r["text"] for r in everything}) == len(everything)


def test_every_split_covers_every_category(rows):
    for split in SPLITS:
        assert {r["category"] for r in rows[split]} == set(CATEGORIES), split


def test_test_split_holds_out_every_tone(rows):
    assert {r["tone"] for r in rows["test"]} == set(TONES)


def test_train_keeps_every_tone_in_every_category(rows):
    seen = {(r["category"], r["tone"]) for r in rows["train"]}
    assert seen == {(c, t) for c in CATEGORIES for t in TONES}


def test_row_has_required_fields(rows):
    for row in rows["dev"]:
        assert {"id", "text", "gold", "tags", "template_family", "split"} <= row.keys()
        assert set(row["gold"]) == {"status", "reason_code", "constraints"}


def test_gold_passes_constraint_and_model_output_validation(rows):
    for split in SPLITS:
        for row in rows[split]:
            for constraint in row["gold"]["constraints"]:
                CONSTRAINT.validate_python(constraint)
            _ModelOutput.model_validate_json(json.dumps(model_output(row["gold"])), strict=True)


def test_only_parsed_gold_has_constraints(rows):
    for split in SPLITS:
        for row in rows[split]:
            gold = row["gold"]
            assert bool(gold["constraints"]) == (gold["status"] == "parsed"), row["id"]
            if row["category"].startswith("clarify_"):
                assert gold["status"] == "needs_clarification"
            if row["category"].startswith("reject_"):
                assert gold["status"] == "rejected"


def test_multi_rows_have_two_constraints(rows):
    for split in SPLITS:
        for row in rows[split]:
            if row["category"] == "multi":
                assert len(row["gold"]["constraints"]) == 2


def test_every_gold_date_is_written_in_the_sentence(rows):
    for split in SPLITS:
        for row in rows[split]:
            for constraint in row["gold"]["constraints"]:
                for field in ("start_date", "end_date", "date"):
                    if constraint.get(field):
                        date = dt.date.fromisoformat(constraint[field])
                        assert date_in_text(date, row["text"]), (row["id"], field)


def test_gold_employee_ref_is_written_in_the_sentence(rows):
    for split in SPLITS:
        for row in rows[split]:
            for constraint in row["gold"]["constraints"]:
                assert constraint["employee_ref"] in row["text"]


def test_relative_date_sentences_have_no_full_date(rows):
    for split in SPLITS:
        for row in rows[split]:
            if row["category"] == "clarify_relative_date":
                assert "2027" not in row["text"], row["id"]


def test_date_in_text_does_not_match_a_longer_day():
    text = "out on 18 Jan 2027 and 2027-01-180"
    assert date_in_text(dt.date(2027, 1, 18), text)
    assert not date_in_text(dt.date(2027, 1, 8), text)


def test_sft_file_is_train_only_and_uses_production_prompt(rows, files):
    sft = [json.loads(line) for line in files["train_sft.jsonl"].splitlines()]
    assert [r["id"] for r in sft] == [r["id"] for r in rows["train"]]
    for record, row in zip(sft, rows["train"]):
        system, user, assistant = record["messages"]
        assert system == {"role": "system", "content": SYSTEM_PROMPT}
        assert user == {"role": "user", "content": row["text"]}
        _ModelOutput.model_validate_json(assistant["content"], strict=True)
        assert json.loads(assistant["content"]) == model_output(row["gold"])


def test_manifest_marks_data_synthetic_and_lists_hashes(files):
    manifest = json.loads(files["manifest.json"])
    assert manifest["synthetic"] is True
    assert set(manifest["files"]) == {*(f"{s}.jsonl" for s in SPLITS), "train_sft.jsonl"}


def test_families_are_balanced_enough():
    counts = Counter(f.category for f in dataset.FAMILIES)
    assert set(counts) == set(CATEGORIES)
    assert min(counts.values()) >= 6
