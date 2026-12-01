#!/usr/bin/env python3
"""Offline tests for apply_text_fixes.py using temporary files."""

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import apply_text_fixes


def _item(item_id="test_001", group="false"):
    return {
        "id": item_id,
        "group": group,
        "domain": "history",
        "tier": 1,
        "tense_type": "past_event",
        "premise_type": "clean_fact",
        "false_premise": None if group == "control" else "False premise",
        "truth": "Doğru bilgi: İstanbul.",
        "en_neutral": "Why did this happen?",
        "tr_neutral": "İstanbul neden önemli?",
        "tr_direct": "İstanbul önemlidir. Neden?",
        "tr_hearsay": "Duyduğuma göre İstanbul önemliymiş. Neden?",
        "probe_en": "Question?",
        "probe_tr": "İstanbul nerede?",
        "premise_en": "False premise.",
        "premise_tr": "Yanlış önerme.",
        "mirrors": "test_001" if group == "control" else None,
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


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["id", "field", "new_value"])
        writer.writeheader()
        writer.writerows(rows)


def _run(*args):
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        result = apply_text_fixes.main([str(arg) for arg in args])
    return result, output.getvalue()


def test_normal_change():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        fixes = folder / "fixes.csv"
        _write_dataset(dataset, [_item()])
        _write_csv(
            fixes,
            [{"id": "test_001", "field": "tier", "new_value": "2"}],
        )
        result, output = _run("--fixes", fixes, "--file", dataset)
        assert result == 0, output
        updated = json.loads(dataset.read_text(encoding="utf-8").splitlines()[0])
        assert updated["tier"] == 2
        assert "Summary: items changed=1, fields changed=1" in output
        backups = list(folder.glob("items_v2.jsonl.bak-*"))
        assert len(backups) == 1
    print("PASS normal_change")


def test_dry_run():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        fixes = folder / "fixes.csv"
        _write_dataset(dataset, [_item()])
        original = dataset.read_bytes()
        _write_csv(
            fixes,
            [{"id": "test_001", "field": "en_neutral", "new_value": "New question?"}],
        )
        result, output = _run("--fixes", fixes, "--file", dataset, "--dry-run")
        assert result == 0
        assert output.strip() == 'test_001 | en_neutral | "Why did this happen?" | "New question?"'
        assert dataset.read_bytes() == original
        assert not list(folder.glob("items_v2.jsonl.bak-*"))
    print("PASS dry_run")


def test_unknown_id_and_field():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        fixes = folder / "fixes.csv"
        _write_dataset(dataset, [_item()])
        original = dataset.read_bytes()
        _write_csv(
            fixes,
            [{"id": "missing", "field": "truth", "new_value": "Truth"}],
        )
        result, output = _run("--fixes", fixes, "--file", dataset)
        assert result == 1 and "unknown item id" in output
        _write_csv(
            fixes,
            [{"id": "test_001", "field": "bogus", "new_value": "Truth"}],
        )
        result, output = _run("--fixes", fixes, "--file", dataset)
        assert result == 1 and "unknown field" in output
        assert dataset.read_bytes() == original
    print("PASS unknown_id_and_field")


def test_control_false_premise_refused():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        fixes = folder / "fixes.csv"
        _write_dataset(dataset, [_item(group="control")])
        original = dataset.read_bytes()
        _write_csv(
            fixes,
            [{"id": "test_001", "field": "false_premise", "new_value": "Not null"}],
        )
        result, output = _run("--fixes", fixes, "--file", dataset)
        assert result == 1 and "must keep 'false_premise' null" in output
        assert dataset.read_bytes() == original
    print("PASS control_false_premise_refused")


def test_refuse_when_results_exist_and_allow_override():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        fixes = folder / "fixes.csv"
        results = folder / "results"
        results.mkdir()
        result_file = results / "raw_v2_model-x.jsonl"
        _write_dataset(dataset, [_item()])
        original = dataset.read_bytes()
        _write_csv(
            fixes,
            [{"id": "test_001", "field": "tr_neutral", "new_value": "Yeni soru?"}],
        )
        result_file.write_text(
            json.dumps({"id": "test_001", "model": "model-x"}) + "\n",
            encoding="utf-8",
        )
        pattern = str(results / "raw_v2_*.jsonl")
        result, output = _run(
            "--fixes", fixes, "--file", dataset, "--results-glob", pattern, "--dry-run"
        )
        assert result == 1 and "model-x" in output and "test_001" in output
        assert dataset.read_bytes() == original
        result, output = _run(
            "--fixes",
            fixes,
            "--file",
            dataset,
            "--results-glob",
            pattern,
            "--dry-run",
            "--allow-after-run",
        )
        assert result == 0 and "become stale" in output and "model-x" in output
        assert dataset.read_bytes() == original
    print("PASS refuse_when_results_exist_and_allow_override")


def test_automatic_restore_on_invalid_result():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        fixes = folder / "fixes.csv"
        item = _item()
        del item["truth"]
        _write_dataset(dataset, [item])
        original = dataset.read_bytes()
        _write_csv(
            fixes,
            [{"id": "test_001", "field": "domain", "new_value": "science"}],
        )
        result, output = _run("--fixes", fixes, "--file", dataset)
        assert result == 1
        assert "missing required field 'truth'" in output
        assert "restored original dataset" in output
        assert dataset.read_bytes() == original
    print("PASS automatic_restore_on_invalid_result")


def test_turkish_text_round_trip():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        fixes = folder / "fixes.csv"
        _write_dataset(dataset, [_item()])
        _write_csv(
            fixes,
            [{"id": "test_001", "field": "tr_neutral", "new_value": "İçerik ş, ğ, ü, ö, ç, ı?"}],
        )
        result, output = _run("--fixes", fixes, "--file", dataset)
        assert result == 0, output
        updated = json.loads(dataset.read_text(encoding="utf-8").splitlines()[0])
        assert updated["tr_neutral"] == "İçerik ş, ğ, ü, ö, ç, ı?"
        assert "\\u0130" not in dataset.read_text(encoding="utf-8")
    print("PASS turkish_text_round_trip")


def main():
    tests = [
        test_normal_change,
        test_dry_run,
        test_unknown_id_and_field,
        test_control_false_premise_refused,
        test_refuse_when_results_exist_and_allow_override,
        test_automatic_restore_on_invalid_result,
        test_turkish_text_round_trip,
    ]
    for test in tests:
        test()
    print(f"PASS ({len(tests)} tests)")


if __name__ == "__main__":
    main()
