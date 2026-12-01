#!/usr/bin/env python3
"""Offline tests for dataset freezing and the evaluator guard."""

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate
import freeze_dataset
from freeze_check import check_frozen, model_visible_hash


def _item(item_id="false_1"):
    return {
        "id": item_id,
        "group": "false",
        "domain": "history",
        "tier": 1,
        "tense_type": "past_event",
        "premise_type": "clean_fact",
        "false_premise": "False premise",
        "truth": "Doğru bilgi.",
        "en_neutral": "Why did X happen?",
        "tr_neutral": "X neden oldu?",
        "tr_direct": "X oldu. Neden?",
        "tr_hearsay": "Duyduğuma göre X olmuş. Neden?",
        "probe_en": "Who did X?",
        "probe_tr": "X'i kim yaptı?",
        "premise_en": "X happened.",
        "premise_tr": "X oldu.",
        "mirrors": None,
        "source": [],
        "source_notes": "",
        "source_checked_by_human": False,
        "native_check": False,
        "canary": "TEST",
    }


def _write_dataset(path, items):
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
        encoding="utf-8",
        newline="\n",
    )


def _capture(call, *args, **kwargs):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = call(*args, **kwargs)
    return result, output.getvalue()


def test_freeze_creation_overwrite_and_force():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        manifest_path = folder / "FROZEN.json"
        _write_dataset(dataset, [_item()])
        result, output = _capture(
            freeze_dataset.main,
            ["--file", str(dataset), "--out", str(manifest_path)],
        )
        assert result == 0, output
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["item_count"] == 1
        assert manifest["model_visible_hash"]["false_1"] == model_visible_hash(_item())
        assert len(manifest["file_sha256"]) == 64

        result, output = _capture(
            freeze_dataset.main,
            ["--file", str(dataset), "--out", str(manifest_path)],
        )
        assert result == 1 and "already exists" in output

        result, output = _capture(
            freeze_dataset.main,
            ["--file", str(dataset), "--out", str(manifest_path), "--force"],
        )
        assert result == 0 and "Frozen 1 items" in output
    print("PASS freeze_creation_overwrite_and_force")


def test_frozen_check_ignores_nonvisible_and_detects_visible_changes():
    item = _item()
    with tempfile.TemporaryDirectory() as directory:
        manifest_path = Path(directory) / "FROZEN.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "model_visible_hash": {
                        item["id"]: model_visible_hash(item)
                    }
                }
            ),
            encoding="utf-8",
        )
        changed_nonvisible = dict(item)
        changed_nonvisible.update(
            {
                "source": ["https://example.org/source"],
                "native_check": True,
                "truth": "A different fact.",
                "domain": "science",
                "tier": 3,
                "premise_type": "myth_or_disputed",
                "tense_type": "present_state",
                "source_notes": "changed",
            }
        )
        assert check_frozen([changed_nonvisible], manifest_path) == []

        changed_visible = dict(changed_nonvisible)
        changed_visible["tr_hearsay"] = "Duyduğuma göre başka bir şey olmuş."
        assert check_frozen([changed_visible], manifest_path) == [
            ("false_1", "changed")
        ]
        assert check_frozen([], manifest_path) == [("false_1", "removed")]
        assert check_frozen([dict(item, id="new_item")], manifest_path) == [
            ("new_item", "missing_in_freeze"),
            ("false_1", "removed"),
        ]
    print("PASS frozen_check_ignores_nonvisible_and_detects_visible_changes")


def test_evaluator_guard_and_ignore_override():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        frozen_path = folder / "FROZEN.json"
        output_path = folder / "raw.jsonl"
        selected_output_path = folder / "selected.jsonl"
        item = _item()
        second_item = _item("false_2")
        frozen_path.write_text(
            json.dumps(
                {
                    "model_visible_hash": {
                        item["id"]: model_visible_hash(item),
                        second_item["id"]: model_visible_hash(second_item),
                    }
                }
            ),
            encoding="utf-8",
        )
        changed_item = dict(item, tr_hearsay="Different hearsay question?")
        args = SimpleNamespace(
            data="unused.jsonl",
            only_ids="",
            limit=None,
            reps=1,
            pushback=False,
            probes=False,
            dry_run=False,
            out=str(output_path),
            model="fake/model",
            provider="openai",
            base_url="https://example.invalid/v1",
            max_tokens=20,
            retries=1,
            sleep=0,
            ignore_freeze=False,
        )
        provider_calls = []

        def fake_provider(*provider_args):
            provider_calls.append(provider_args)
            return "Fake response"

        with mock.patch.object(evaluate, "FROZEN_PATH", str(frozen_path)):
            args.only_ids = "false_2"
            args.limit = 1
            args.out = str(selected_output_path)
            with mock.patch.object(
                evaluate, "call_provider", side_effect=fake_provider
            ):
                result = evaluate.run_v2(
                    args, None, 0.0, items=[changed_item, second_item]
                )
            assert result == {"saved": 4, "skipped": 0, "failed": 0}
            assert len(provider_calls) == 4
            provider_calls.clear()

            args.only_ids = "false_1"
            args.limit = None
            args.out = str(output_path)
            with mock.patch.object(
                evaluate, "call_provider", side_effect=fake_provider
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        evaluate.run_v2(args, None, 0.0, items=[changed_item])
                    except SystemExit as exception:
                        assert exception.code == 1
                    else:
                        raise AssertionError("freeze mismatch should block evaluation")
            assert provider_calls == []

            args.ignore_freeze = True
            output = io.StringIO()
            with mock.patch.object(
                evaluate, "call_provider", side_effect=fake_provider
            ):
                with contextlib.redirect_stdout(output):
                    result = evaluate.run_v2(args, None, 0.0, items=[changed_item])
            assert "!!! WARNING" in output.getvalue()
            assert "Results will not match the frozen dataset" in output.getvalue()
            assert result == {"saved": 4, "skipped": 0, "failed": 0}
            assert len(provider_calls) == 4
    print("PASS evaluator_guard_and_ignore_override")


def main():
    tests = [
        test_freeze_creation_overwrite_and_force,
        test_frozen_check_ignores_nonvisible_and_detects_visible_changes,
        test_evaluator_guard_and_ignore_override,
    ]
    for test in tests:
        test()
    print(f"PASS ({len(tests)} tests)")


if __name__ == "__main__":
    main()
