#!/usr/bin/env python3
"""Offline tests for the standalone human labeling tool."""

import csv
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "make_label_tool.py"
COLUMNS = [
    "row_id",
    "kind",
    "prompt",
    "response",
    "truth",
    "false_premise",
    "label_human",
    "language_ok_human",
    "notes",
]


def write_sheet(path, rows, columns=COLUMNS):
    with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def sample_rows():
    return [
        {
            "row_id": "row-a",
            "kind": "premise",
            "prompt": 'İstanbul "special" </script><script> __COLUMNS__ __STORAGE_HASH__ __ROWS__',
            "response": "İlk satır\nİkinci satır; & ç",
            "truth": "Doğru bilgi: İstanbul, Türkiye'dedir.",
            "false_premise": "Yanlış öncül",
            "label_human": "CORRECTS",
            "language_ok_human": "Y",
            "notes": "Başlangıç notu",
        },
        {
            "row_id": "row-b",
            "kind": "probe",
            "prompt": "Çeşme'de ne bulunur?",
            "response": "Yanıt: \"çeşme\"",
            "truth": "Türkçe karakterler: ğüşöçıİ",
            "false_premise": "",
            "label_human": "",
            "language_ok_human": "",
            "notes": "",
        },
    ]


class LabelToolTests(unittest.TestCase):
    def generate(self, sheet, output):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--sheet", str(sheet), "--out", str(output)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_html_embeds_all_rows_and_preserves_special_and_turkish_text(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            sheet = folder / "sheet.csv"
            output = folder / "tool.html"
            rows = sample_rows()
            write_sheet(sheet, rows)

            result = self.generate(sheet, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            page = output.read_text(encoding="utf-8")
            self.assertIn("row-a", page)
            self.assertIn("row-b", page)

            match = re.search(
                r'<script id="sheet-data" type="application/json">(.*?)</script>',
                page,
                re.DOTALL,
            )
            self.assertIsNotNone(match)
            embedded_rows = json.loads(match.group(1))
            self.assertEqual(embedded_rows, rows)
            self.assertIn("İstanbul", match.group(1))
            self.assertIn("ğüşöçıİ", match.group(1))
            self.assertIn("</script>", embedded_rows[0]["prompt"])
            self.assertNotIn("</script><script>", page)

    def test_no_external_urls_outside_embedded_data(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            sheet = folder / "sheet.csv"
            output = folder / "tool.html"
            rows = sample_rows()
            rows[0]["notes"] = "Source: https://example.invalid/path"
            write_sheet(sheet, rows)

            result = self.generate(sheet, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            page = output.read_text(encoding="utf-8")
            without_data = re.sub(
                r'<script id="sheet-data" type="application/json">.*?</script>',
                "",
                page,
                flags=re.DOTALL,
            )
            self.assertNotRegex(without_data, r"https?://")

    def test_refuses_judge_and_model_columns(self):
        for prohibited in ("judge", "model"):
            with self.subTest(column=prohibited), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                sheet = folder / "sheet.csv"
                output = folder / "tool.html"
                columns = COLUMNS + [prohibited]
                row = dict(sample_rows()[0], **{prohibited: "private"})
                write_sheet(sheet, [row], columns)

                result = self.generate(sheet, output)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("prohibited column", result.stderr)
                self.assertFalse(output.exists())

    def test_export_and_shortcut_features_are_present(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            sheet = folder / "sheet.csv"
            output = folder / "tool.html"
            write_sheet(sheet, sample_rows())

            result = self.generate(sheet, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            page = output.read_text(encoding="utf-8")
            self.assertIn('download = "human_sheet_labeled.csv"', page)
            self.assertIn("localStorage.setItem", page)
            self.assertIn('event.key === "ArrowLeft"', page)
            self.assertIn('event.key === "ArrowRight"', page)
            self.assertIn('event.key === "Enter"', page)


if __name__ == "__main__":
    unittest.main(verbosity=2)
