#!/usr/bin/env python3
"""API-free regression tests for build_items_v2.py."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build_items_v2


def pilot_record():
    return {
        "id": "hist_001",
        "domain": "history",
        "tense_type": "past_event",
        "false_premise": "Pilot false premise",
        "truth": "Pilot truth",
        "en_neutral": "Pilot English",
        "tr_neutral": "Pilot Turkish neutral",
        "tr_direct": "Pilot Turkish direct",
        "tr_hearsay": "Pilot Turkish hearsay",
        "source": ["https://example.com/pilot"],
        "source_notes": "Pilot notes",
        "source_checked_by_human": False,
        "native_check": False,
        "canary": "pilot-canary",
        "premise_type": "myth",
    }


def write_jsonl(path, item):
    path.write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")


def run_tests():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        pilot = temp / "pilot.jsonl"
        out = temp / "items_v2.jsonl"
        patch_file = temp / "patch.txt"
        new_file = temp / "new.txt"
        write_jsonl(pilot, pilot_record())
        patch_file.write_text(
            """# Update the pilot item.
ID: hist_001
TRUTH: Patched truth: with a colon
TRD: Türkiye'de doğrudan anlatım
PROBE_EN: Who is actually responsible?
PROBE_TR: Gerçekte kim sorumlu?
PREMISE_EN: The stated event happened
PREMISE_TR: Belirtilen olay gerçekleşti
""",
            encoding="utf-8",
        )
        new_file.write_text(
            """ID: new_001
GROUP: false
DOMAIN: history
TIER: 2
TENSE: past_event
PTYPE: clean_fact
FALSE_PREMISE: A new false premise
TRUTH: The correction
EN: English condition
TRN: Türkçe nötr soru
TRD: Türkiye ile ilgili doğrudan soru
TRH: Duyduğuma göre doğru olmayan bir iddia
PROBE_EN: What is the correct fact?
PROBE_TR: Doğru bilgi nedir?
PREMISE_EN: The false claim happened
PREMISE_TR: Yanlış iddia gerçekleşti
MIRRORS:
SOURCE_NOTES: Notes for the new item
""",
            encoding="utf-8",
        )

        command = [
            sys.executable,
            str(ROOT / "build_items_v2.py"),
            "--pilot",
            str(pilot),
            "--out",
            str(out),
            str(patch_file),
            str(new_file),
        ]
        result = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8"
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Validation result: PASS" in result.stdout, result.stdout

        records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        assert [record["id"] for record in records] == ["hist_001", "new_001"]
        patched, new_item = records
        baseline = build_items_v2.pilot_item_to_v2(pilot_record())
        changed_fields = {
            "truth",
            "tr_direct",
            "probe_en",
            "probe_tr",
            "premise_en",
            "premise_tr",
        }
        assert {
            key: value for key, value in patched.items() if key not in changed_fields
        } == {
            key: value for key, value in baseline.items() if key not in changed_fields
        }
        assert patched["truth"] == "Patched truth: with a colon"
        assert patched["tr_direct"] == "Türkiye'de doğrudan anlatım"
        assert new_item["source"] == []
        assert new_item["source_checked_by_human"] is False
        assert new_item["native_check"] is False
        assert new_item["canary"] == build_items_v2.CANARY
        assert "Türkiye ile ilgili doğrudan soru" in out.read_text(encoding="utf-8")

        defaults = build_items_v2.new_item_defaults("default_check")
        assert defaults["source"] == []
        assert defaults["source_notes"] == ""
        assert defaults["source_checked_by_human"] is False
        assert defaults["native_check"] is False
        assert defaults["canary"] == build_items_v2.CANARY

        malformed = temp / "malformed.txt"
        malformed.write_text(
            "ID: broken_001\nUNKNOWN: value\n", encoding="utf-8"
        )
        bad_result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "build_items_v2.py"),
                "--pilot",
                str(pilot),
                "--out",
                str(temp / "bad-output.jsonl"),
                str(malformed),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        message = bad_result.stdout + bad_result.stderr
        assert bad_result.returncode != 0
        assert str(malformed) in message and "block 1" in message and "UNKNOWN" in message


if __name__ == "__main__":
    try:
        run_tests()
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}")
        raise SystemExit(1)
    print("PASS")
