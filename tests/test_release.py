"""Offline tests for the release builder and secret scanner."""
import csv
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import check_release
import make_release


class ReleaseTests(unittest.TestCase):
    def test_build_excludes_env_backups_and_preserves_turkish_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            bundle = Path(temporary) / "bundle"
            (root / "data").mkdir(parents=True)
            (root / "tests").mkdir()
            (root / "release").mkdir()
            (root / "results" / "archive").mkdir(parents=True)
            (root / "results").mkdir(exist_ok=True)
            (root / ".env").write_text(
                "EVREN_API_KEY=not-for-release\n", encoding="utf-8"
            )
            (root / ".env.example").write_text("EVREN_API_KEY=\n", encoding="utf-8")
            (root / ".gitignore").write_text(".env\n", encoding="utf-8")
            (root / "demo.py").write_text("print('demo')\n", encoding="utf-8")
            (root / "tests" / "test_demo.py").write_text(
                "def test_demo():\n    pass\n", encoding="utf-8"
            )
            (root / "release" / "README.md").write_text(
                "# Example release\n", encoding="utf-8"
            )
            (root / "release" / "LICENSE").write_text(
                "MIT placeholder\n", encoding="utf-8"
            )
            (root / "release" / "CITATION.cff").write_text(
                "cff-version: 1.2.0\n", encoding="utf-8"
            )
            (root / "release" / "requirements.txt").write_text(
                "requests\n", encoding="utf-8"
            )
            items = [{
                "id": "tr_1",
                "group": "false",
                "tr_neutral": "İstanbul'da Türkçe bir soru.",
                "source": ["one", "two"],
                "native_check": False,
            }]
            (root / "data" / "items_v2.jsonl").write_text(
                json.dumps(items[0], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (root / "data" / "FROZEN.json").write_text("{}\n", encoding="utf-8")
            (root / "data" / "items_v2.jsonl.bak-test").write_text(
                "backup\n", encoding="utf-8"
            )
            (root / "data" / "items_v2.FINAL-copy").write_text(
                "final\n", encoding="utf-8"
            )
            (root / "data" / "api_key_notes.txt").write_text(
                "excluded by filename\n", encoding="utf-8"
            )
            (root / "results" / "archive" / "raw_v2_old.jsonl").write_text(
                "{}\n", encoding="utf-8"
            )
            (root / "results" / "raw_v2_demo.jsonl").write_text(
                "".join(
                    json.dumps(record) + "\n"
                    for record in (
                        {
                            "model": "demo-model", "kind": "premise",
                            "temperature": 0, "ts": "2026-03-04T10:00:00Z",
                        },
                        {
                            "model": "demo-model", "kind": "probe",
                            "temperature": 0, "ts": "2026-03-05T11:00:00Z",
                        },
                        {
                            "model": "demo-model", "kind": "pushback",
                            "temperature": 0, "ts": "2026-03-06T12:00:00Z",
                        },
                    )
                ),
                encoding="utf-8",
            )
            (root / "results" / "judge_v2.jsonl").write_text(
                json.dumps({
                    "judge_model": "demo-judge",
                    "kind": "premise",
                    "label": "CORRECTS",
                }) + "\n",
                encoding="utf-8",
            )

            make_release.build_release(root, bundle)

            self.assertFalse((bundle / ".env").exists())
            self.assertFalse((bundle / "data" / "items_v2.jsonl.bak-test").exists())
            self.assertFalse((bundle / "data" / "items_v2.FINAL-copy").exists())
            self.assertFalse((bundle / "data" / "api_key_notes.txt").exists())
            self.assertFalse((bundle / "results" / "archive").exists())
            self.assertTrue((bundle / "README.md").is_file())
            self.assertTrue((bundle / "tests" / "test_demo.py").is_file())
            for name in ("LICENSE", "CITATION.cff", "requirements.txt", "MODELS_EVALUATED.md"):
                self.assertTrue((bundle / name).is_file(), name)
            with (bundle / "data" / "items_v2.csv").open(
                encoding="utf-8-sig", newline=""
            ) as csv_file:
                row = next(csv.DictReader(csv_file))
            self.assertEqual(row["tr_neutral"], "İstanbul'da Türkçe bir soru.")
            self.assertEqual(row["source"], "one ; two")
            model_report = (bundle / "MODELS_EVALUATED.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("| demo-model | unknown | 1 / 4 | 1 / 2 | 1 / 4 | 0 |", model_report)
            self.assertIn("|  |  |", model_report)
            self.assertIn("| demo-judge | premise | CORRECTS | 1 |", model_report)
            self.assertIn("Records are append-only", model_report)

    def test_checker_reports_fake_key_location_without_printing_value(self):
        fake_key = "evren" + "_llm_" + "FAKE" + "VALUE_NOT_REAL_123"
        assignment_value = "UNIQUE_FAKE_VALUE_123456"
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "bundle"
            bundle.mkdir()
            suspicious_file = bundle / "sample.txt"
            suspicious_file.write_text(
                fake_key + "\nEVREN_API_KEY=" + assignment_value + "\n",
                encoding="utf-8",
            )
            output = StringIO()
            with redirect_stdout(output):
                result = check_release.main(bundle)
            printed = output.getvalue()
            self.assertEqual(result, 1)
            self.assertIn("sample.txt:1", printed)
            self.assertIn("sample.txt:2", printed)
            self.assertNotIn(fake_key, printed)
            self.assertNotIn(assignment_value, printed)


if __name__ == "__main__":
    unittest.main()
