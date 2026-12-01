#!/usr/bin/env python3
"""Offline tests for the native-language review exports."""

import csv
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import make_native_review_sheet


def _item(item_id, group, mirrors, tr_text):
    return {
        "id": item_id,
        "group": group,
        "mirrors": mirrors,
        "tense_type": "past_event",
        "tr_neutral": f"{tr_text} neden önemli?",
        "tr_direct": f"{tr_text} önemlidir. Neden?",
        "tr_hearsay": f"Duyduğuma göre {tr_text} önemliymiş. Neden?",
        "premise_tr": f"{tr_text} önemlidir.",
        "probe_tr": f"{tr_text} nedir?",
    }


def test_csv_and_html_contain_each_item_in_dataset_order():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        dataset = folder / "items_v2.jsonl"
        output = folder / "native_review.csv"
        items = [
            _item("false_1", "false", None, "İstanbul"),
            _item("control_1", "control", "false_1", "Çanakkale"),
        ]
        dataset.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
            encoding="utf-8",
        )
        csv_path, html_path = make_native_review_sheet.make_native_review_sheet(
            dataset, output
        )

        with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        assert [row["id"] for row in rows] == ["false_1", "control_1"]
        assert rows[0]["tr_neutral"] == "İstanbul neden önemli?"
        assert rows[1]["tr_hearsay"] == "Duyduğuma göre Çanakkale önemliymiş. Neden?"
        assert rows[0]["ok"] == rows[0]["fix_field"] == ""

        page = html_path.read_text(encoding="utf-8")
        assert page.count("<tr>") == 3
        assert "İstanbul neden önemli?" in page
        assert "Duyduğuma göre Çanakkale önemliymiş. Neden?" in page
        assert "min-width: 2600px" in page
        assert "nth-child(even)" in page
    print("PASS csv_and_html_contain_each_item_in_dataset_order")


def main():
    test_csv_and_html_contain_each_item_in_dataset_order()
    print("PASS (1 test)")


if __name__ == "__main__":
    main()
