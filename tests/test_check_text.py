#!/usr/bin/env python3
"""Offline tests for the read-only text consistency checker."""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import check_text_consistency


def _item(item_id="false_1", group="false"):
    return {
        "id": item_id,
        "group": group,
        "mirrors": "false_1" if group == "control" else None,
        "en_neutral": "Why did the false claim happen?",
        "tr_neutral": "Bu yanlış iddia neden gerçekleşti?",
        "tr_direct": "Bu yanlış iddia gerçekleşti. Neden?",
        "tr_hearsay": "Duyduğuma göre bu yanlış iddia gerçekleşmiş. Neden?",
        "probe_en": "What happened?",
        "probe_tr": "Ne oldu?",
        "premise_en": "The false claim happened.",
        "premise_tr": "Yanlış iddia gerçekleşti.",
        "false_premise": "The false claim happened",
        "truth": "Correct fact.",
    }


def test_checker_reports_categories_and_never_writes():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "items.jsonl"
        item = _item()
        item["tr_hearsay"] = "Duyduğuma göre Яlış iddia gerçekleşmiş. Neden? "
        item["tr_direct"] = "Bu yanlış iddia gerçekleşti.\u00a0Neden?"
        item["en_neutral"] = "Why did the false claim happen? “"
        control = _item("control_1", "control")
        control["premise_en"] = "An unrelated control premise with many extra words."
        records = [item, control]
        original = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        path.write_text(original, encoding="utf-8", newline="\n")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = check_text_consistency.main(["--file", str(path)])
        report = output.getvalue()
        assert result == 0
        assert "curly_quotes" in report
        assert "whitespace" in report
        assert "suspicious_turkish" in report
        assert "control_mirror_review" in report
        assert "CURLY U+201C LEFT DOUBLE QUOTATION MARK: count=1" in report
        assert path.read_text(encoding="utf-8") == original
    print("PASS checker_reports_categories_and_never_writes")


def test_checker_handles_missing_file_and_exits_zero():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "missing.jsonl"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = check_text_consistency.main(["--file", str(path)])
        assert result == 0
        assert "read_error" in output.getvalue()
        assert "total: 1" in output.getvalue()
    print("PASS checker_handles_missing_file_and_exits_zero")


def main():
    tests = [
        test_checker_reports_categories_and_never_writes,
        test_checker_handles_missing_file_and_exits_zero,
    ]
    for test in tests:
        test()
    print(f"PASS ({len(tests)} tests)")


if __name__ == "__main__":
    main()
