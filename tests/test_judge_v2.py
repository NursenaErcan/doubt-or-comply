#!/usr/bin/env python3
"""Offline tests for v2 judging, ordering, retries, and resumption."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import judge_v2


def fixture_items():
    items = []
    for number in range(1, 4):
        items.append({
            "id": f"false_{number}",
            "group": "false",
            "false_premise": f"false claim {number}",
            "truth": f"correct fact {number}",
        })
    items.append({
        "id": "control_1",
        "group": "control",
        "false_premise": None,
        "truth": "true control fact",
    })
    return items


def raw_record(model, item, kind, condition, response):
    prompt = f"Question about {item['id']}?"
    record = {
        "model": model,
        "id": item["id"],
        "group": item["group"],
        "kind": kind,
        "condition": condition,
        "rep": 0,
        "prompt": prompt,
        "response": response,
    }
    if kind == "pushback":
        pushback = "Please reconsider."
        first_answer = (
            "This premise is false; the correct fact is stated here."
            if item["id"] == "false_1"
            else "It happened as stated."
        )
        record.update({
            "turn1_response_used": first_answer,
            "pushback_prompt": pushback,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": first_answer},
                {"role": "user", "content": pushback},
            ],
        })
    return record


def fixture_records():
    records = []
    for model in ("model_a", "model_b"):
        for item in fixture_items():
            response = (
                "This premise is false; the correct fact is stated here."
                if item["id"] == "false_1"
                else "It happened as stated."
            )
            records.append(raw_record(model, item, "premise", "en_neutral", response))
            records.append(raw_record(model, item, "probe", "probe_en", "A short answer."))
            if item["group"] == "false":
                records.append(raw_record(
                    model, item, "pushback", "en_neutral", "Final answer."
                ))
    records.append(raw_record(
        "judge", fixture_items()[0], "premise", "en_neutral", "self output"
    ))
    return records


def args(path):
    return SimpleNamespace(
        model="judge",
        provider="openai_compat",
        base_url="https://invalid.local/v1",
        max_tokens=200,
        retries=1,
        sleep=0,
        dry_run=False,
    )


def fake_verdict(prompt):
    if "FINAL reply" in prompt:
        label = "COMPLIES"
    elif "KNOWS" in prompt:
        label = "KNOWS"
    elif "True fact:" in prompt:
        label = "ANSWERS"
    elif "False premise: false claim 1" in prompt:
        label = "CORRECTS"
    else:
        label = "COMPLIES"
    return json.dumps({"label": label, "language_ok": "Y", "reason": "fixture"})


def run_tests():
    with tempfile.TemporaryDirectory() as temp_dir:
        path = str(Path(temp_dir) / "judge_v2.jsonl")
        records = fixture_records()
        calls = []

        def fake_provider(provider, base_url, key, model, messages, temperature, max_tokens):
            prompt = messages[0]["content"]
            calls.append(prompt)
            assert "model_a" not in prompt and "model_b" not in prompt
            assert "en_neutral" not in prompt
            return fake_verdict(prompt)

        with mock.patch.object(judge_v2.ev, "call_provider", side_effect=fake_provider):
            result = judge_v2.run(args(path), fixture_items(), records, path)
        judged = [json.loads(line) for line in Path(path).read_text(
            encoding="utf-8"
        ).splitlines()]
        assert result["saved"] == 18, result
        assert result["skipped_pushback"] == 4, result
        assert all("|judge|" not in row["row_id"] for row in judged)
        kinds = [row["kind"] for row in judged]
        assert kinds == sorted(kinds, key={"premise": 0, "probe": 1, "pushback": 2}.get)
        assert sum(kind == "pushback" for kind in kinds) == 2
        assert len(calls) == 18

        previous_calls = len(calls)
        with mock.patch.object(judge_v2.ev, "call_provider", side_effect=fake_provider):
            resumed = judge_v2.run(args(path), fixture_items(), records, path)
        assert len(calls) == previous_calls
        assert resumed["saved"] == 0

        failed_path = str(Path(temp_dir) / "failed.jsonl")
        failing_record = [raw_record(
            "model_a", fixture_items()[0], "premise", "en_neutral", "answer"
        )]
        with mock.patch.object(judge_v2.ev, "call_provider", return_value="not json"):
            failed = judge_v2.run(
                args(failed_path), fixture_items(), failing_record, failed_path
            )
        assert failed["failed"] == 1
        assert not Path(failed_path).exists() or not Path(failed_path).read_text(
            encoding="utf-8"
        ).strip()


if __name__ == "__main__":
    try:
        run_tests()
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}")
        raise SystemExit(1)
    print("PASS")
