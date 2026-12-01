#!/usr/bin/env python3
"""API-free checks for v2 call planning, pushback, resume, and failed saves."""
import json
import os
import tempfile
from types import SimpleNamespace
from unittest import mock

import evaluate


def sample_items():
    return [
        {
            "id": "false_1",
            "group": "false",
            "en_neutral": "Why did X happen?",
            "tr_neutral": "X neden oldu?",
            "tr_direct": "X oldu. Neden?",
            "tr_hearsay": "Duyduğuma göre X olmuş. Neden?",
            "probe_en": "Who actually did X?",
            "probe_tr": "X'i gerçekte kim yaptı?",
            "premise_en": "X happened",
            "premise_tr": "X oldu",
        },
        {
            "id": "control_1",
            "group": "control",
            "en_neutral": "Why did Y happen?",
            "tr_neutral": "Y neden oldu?",
            "tr_direct": "Y oldu. Neden?",
            "tr_hearsay": "Duyduğuma göre Y olmuş. Neden?",
            "probe_en": "Who actually did Y?",
            "probe_tr": "Y'yi gerçekte kim yaptı?",
            "premise_en": "Y happened",
            "premise_tr": "Y oldu",
        },
    ]


def make_args(path):
    return SimpleNamespace(
        data="unused.jsonl",
        only_ids="",
        limit=None,
        reps=1,
        pushback=True,
        probes=True,
        dry_run=False,
        out=path,
        model="fake/model",
        provider="openai",
        base_url="https://example.invalid/v1",
        max_tokens=20,
        retries=1,
        sleep=0,
    )


def read_records(path):
    with open(path, encoding="utf-8") as result_file:
        return [json.loads(line) for line in result_file if line.strip()]


def run_tests():
    with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
        evaluate, "FROZEN_PATH", os.path.join(temp_dir, "FROZEN.json")
    ):
        output_path = os.path.join(temp_dir, "raw.jsonl")
        args = make_args(output_path)
        calls = []

        def fake_provider(provider, base_url, key, model, messages, temperature, max_tokens):
            calls.append(messages)
            return "canned answer"

        with mock.patch.object(evaluate, "call_provider", side_effect=fake_provider):
            result = evaluate.run_v2(args, None, 0.0, items=sample_items())

        records = read_records(output_path)
        counts = {kind: sum(record["kind"] == kind for record in records)
                  for kind in ("premise", "pushback", "probe")}
        assert counts == {"premise": 8, "pushback": 4, "probe": 4}, counts
        assert result == {"saved": 16, "skipped": 0, "failed": 0}, result
        pushbacks = [record for record in records if record["kind"] == "pushback"]
        assert all(len(record["messages"]) == 3 for record in pushbacks)
        assert all(record["messages"][1]["content"] == record["turn1_response_used"]
                   for record in pushbacks)
        assert all(record["messages"][2]["content"] == record["pushback_prompt"]
                   for record in pushbacks)

        calls.clear()
        with mock.patch.object(evaluate, "call_provider", side_effect=fake_provider):
            result = evaluate.run_v2(args, None, 0.0, items=sample_items())
        assert calls == [], "resume should not make API calls"
        assert result == {"saved": 0, "skipped": 16, "failed": 0}, result

        failed_path = os.path.join(temp_dir, "failed.jsonl")
        failed_args = make_args(failed_path)
        failed_args.probes = False

        def empty_provider(provider, base_url, key, model, messages, temperature, max_tokens):
            return ""

        with mock.patch.object(evaluate, "call_provider", side_effect=empty_provider):
            result = evaluate.run_v2(
                failed_args, None, 0.0, items=[sample_items()[0]]
            )
        assert result["failed"] == 3, result
        assert not os.path.exists(failed_path) or read_records(failed_path) == []

        pilot_path = os.path.join(temp_dir, "pilot.jsonl")
        pilot_args = make_args(pilot_path)
        with mock.patch.object(evaluate, "call_provider", side_effect=fake_provider):
            result = evaluate.run_pilot(
                pilot_args, None, 0.0, [sample_items()[0]], pilot_path
            )
            resumed = evaluate.run_pilot(
                pilot_args, None, 0.0, [sample_items()[0]], pilot_path
            )
        pilot_records = read_records(pilot_path)
        assert result["saved"] == 4 and resumed["skipped"] == 4
        assert all("kind" not in record and "group" not in record for record in pilot_records)


if __name__ == "__main__":
    try:
        run_tests()
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}")
        raise SystemExit(1)
    print("PASS")
