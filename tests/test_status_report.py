"""Offline tests for status_report.py using a temporary fake project."""
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import status_report


class StatusReportTests(unittest.TestCase):
    def test_detects_stale_prompt_text_by_model_and_item(self):
        items = [
            {"id": "item-1", "en_neutral": "Current premise", "probe_en": "Current probe"}
        ]
        records = [
            {
                "model": "model-a",
                "id": "item-1",
                "kind": "premise",
                "condition": "en_neutral",
                "prompt": "Old premise",
            },
            {
                "model": "model-a",
                "id": "item-1",
                "kind": "probe",
                "condition": "probe_en",
                "prompt": "Current probe",
            },
        ]
        self.assertEqual(
            status_report.stale_records(records, items),
            {"model-a": ["item-1"]},
        )

    def test_expected_totals_and_completion_math(self):
        expected = status_report.expected_totals(3, 2)
        self.assertEqual(expected, {"premise": 12, "probe": 6, "pushback": 8})
        self.assertEqual(status_report.completeness_percent(3, 4), 75.0)
        self.assertIsNone(status_report.completeness_percent(0, 0))

    def test_report_never_prints_env_values(self):
        secret = "FAKE_SECRET_DO_NOT_PRINT_42"
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "data").mkdir()
            (project / "results").mkdir()
            (project / "data" / "items_v2.jsonl").write_text("", encoding="utf-8")
            (project / ".env").write_text(
                f"GEMINI_API_KEY={secret}\nGROQ_API_KEY=\n",
                encoding="utf-8",
            )
            report = status_report.generate_report(project, run_tests=False)
        self.assertNotIn(secret, report)
        self.assertIn("`GEMINI_API_KEY`: non-empty", report)
        self.assertIn("`GROQ_API_KEY`: empty or absent", report)


if __name__ == "__main__":
    unittest.main()
