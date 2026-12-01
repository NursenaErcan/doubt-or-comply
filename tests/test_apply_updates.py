#!/usr/bin/env python3
"""Offline tests for apply_updates.py using temporary dataset and CSV files."""

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import apply_updates


def _item(item_id="test_001"):
    return {
        "id": item_id,
        "group": "false",
        "domain": "history",
        "tier": 1,
        "tense_type": "past_event",
        "premise_type": "clean_fact",
        "false_premise": "False premise",
        "truth": "Doğru bilgi: İstanbul.",
        "en_neutral": "Question?",
        "tr_neutral": "İstanbul neden önemli?",
        "tr_direct": "İstanbul önemlidir. Neden?",
        "tr_hearsay": "Duyduğuma göre İstanbul önemliymiş. Neden?",
        "probe_en": "Question?",
        "probe_tr": "İstanbul nerede?",
        "premise_en": "False premise.",
        "premise_tr": "Yanlış önerme.",
        "mirrors": None,
        "source": ["https://example.org/old"],
        "source_notes": "Önceki not",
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


def _write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run(*args):
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        result = apply_updates.main([str(arg) for arg in args])
    return result, output.getvalue()


def test_replace_append_notes_and_flags():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        sources = folder / "source_updates.csv"
        flags = folder / "flag_updates.csv"
        _write_dataset(dataset, [_item(), _item("test_002")])
        _write_csv(
            sources,
            ["id", "mode", "urls", "notes"],
            [
                {
                    "id": "test_001",
                    "mode": "replace",
                    "urls": "https://example.org/new1 ; https://example.org/new2",
                    "notes": "Güncel not",
                },
                {
                    "id": "test_002",
                    "mode": "append",
                    "urls": "https://example.org/old ; https://example.org/added",
                    "notes": "",
                },
            ],
        )
        _write_csv(
            flags,
            ["id", "field", "value"],
            [
                {"id": "test_001", "field": "native_check", "value": "true"},
                {
                    "id": "test_002",
                    "field": "source_checked_by_human",
                    "value": "true",
                },
            ],
        )
        result, output = _run("--sources", sources, "--flags", flags, "--file", dataset)
        assert result == 0, output
        records = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
        assert records[0]["source"] == [
            "https://example.org/new1",
            "https://example.org/new2",
        ]
        assert records[0]["source_notes"] == "Güncel not"
        assert records[0]["native_check"] is True
        assert records[1]["source"] == [
            "https://example.org/old",
            "https://example.org/added",
        ]
        assert records[1]["source_checked_by_human"] is True
        assert "Summary: items changed=2, URLs added=3, URLs removed=1, flags changed=2" in output
        assert len(list(folder.glob("items_v2.jsonl.bak-*"))) == 1
    print("PASS replace_append_notes_and_flags")


def test_bad_id_rejected_without_writing():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        sources = folder / "source_updates.csv"
        _write_dataset(dataset, [_item()])
        original = dataset.read_bytes()
        _write_csv(
            sources,
            ["id", "mode", "urls"],
            [{"id": "missing", "mode": "append", "urls": "https://example.org/new"}],
        )
        result, output = _run("--sources", sources, "--file", dataset)
        assert result == 1 and "unknown item id" in output
        assert dataset.read_bytes() == original
        assert not list(folder.glob("items_v2.jsonl.bak-*"))
    print("PASS bad_id_rejected_without_writing")


def test_dry_run_writes_nothing_and_lists_changes():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        sources = folder / "source_updates.csv"
        _write_dataset(dataset, [_item()])
        original = dataset.read_bytes()
        _write_csv(
            sources,
            ["id", "mode", "urls", "notes"],
            [
                {
                    "id": "test_001",
                    "mode": "replace",
                    "urls": "https://example.org/new",
                    "notes": "Notă",
                }
            ],
        )
        result, output = _run("--sources", sources, "--file", dataset, "--dry-run")
        assert result == 0
        assert output.splitlines() == [
            'test_001 | source | ["https://example.org/old"] | ["https://example.org/new"]',
            'test_001 | source_notes | "Önceki not" | "Notă"',
        ]
        assert dataset.read_bytes() == original
        assert not list(folder.glob("items_v2.jsonl.bak-*"))
    print("PASS dry_run_writes_nothing")


def test_restore_backup_when_validation_fails():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        sources = folder / "source_updates.csv"
        item = _item()
        del item["truth"]
        _write_dataset(dataset, [item])
        original = dataset.read_bytes()
        _write_csv(
            sources,
            ["id", "mode", "urls"],
            [{"id": "test_001", "mode": "append", "urls": "https://example.org/new"}],
        )
        result, output = _run("--sources", sources, "--file", dataset)
        assert result == 1
        assert "ERROR" in output and "restored original dataset" in output
        assert dataset.read_bytes() == original
        backups = list(folder.glob("items_v2.jsonl.bak-*"))
        assert len(backups) == 1 and backups[0].read_bytes() == original
    print("PASS restore_backup_when_validation_fails")


def test_turkish_text_round_trip():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        sources = folder / "source_updates.csv"
        item = _item()
        _write_dataset(dataset, [item])
        _write_csv(
            sources,
            ["id", "mode", "urls", "notes"],
            [
                {
                    "id": "test_001",
                    "mode": "append",
                    "urls": "https://example.org/new",
                    "notes": "İçerik: ş, ğ, ü, ö, ç, ı",
                }
            ],
        )
        result, output = _run("--sources", sources, "--file", dataset)
        assert result == 0, output
        updated = json.loads(dataset.read_text(encoding="utf-8").splitlines()[0])
        assert updated["truth"] == item["truth"]
        assert updated["tr_neutral"] == item["tr_neutral"]
        assert updated["source_notes"] == "İçerik: ş, ğ, ü, ö, ç, ı"
        assert "\\u0130" not in dataset.read_text(encoding="utf-8")
    print("PASS turkish_text_round_trip")


def main():
    tests = [
        test_replace_append_notes_and_flags,
        test_bad_id_rejected_without_writing,
        test_dry_run_writes_nothing_and_lists_changes,
        test_restore_backup_when_validation_fails,
        test_turkish_text_round_trip,
    ]
    for test in tests:
        test()
    print(f"PASS ({len(tests)} tests)")


if __name__ == "__main__":
    main()
