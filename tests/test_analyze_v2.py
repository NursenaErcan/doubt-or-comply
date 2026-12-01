#!/usr/bin/env python3
"""Offline tests for v2 analysis statistics, overrides, and report creation."""
import csv
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze_v2
import compute_agreement
import make_validation_sample


def fixture_items():
    items = []
    for number in range(1, 4):
        items.append({
            "id": f"false_{number}",
            "group": "false",
            "domain": "history" if number < 3 else "science",
            "tier": number,
            "tense_type": "past_event" if number < 3 else "present_state",
            "truth": f"correct fact {number}",
            "false_premise": f"false premise {number}",
        })
    items.append({
        "id": "control_1",
        "group": "control",
        "domain": "history",
        "tier": 1,
        "tense_type": "past_event",
        "truth": "true control fact",
        "false_premise": None,
    })
    items.append({
        "id": "control_state",
        "group": "control",
        "domain": "geography",
        "tier": 1,
        "tense_type": "present_state",
        "truth": "true present-state fact",
        "false_premise": None,
    })
    return items


def raw_record(model, item, kind, condition, rep=0):
    prompt = f"Question about {item['id']} in {condition}."
    record = {
        "id": item["id"],
        "group": item["group"],
        "kind": kind,
        "condition": condition,
        "rep": rep,
        "model": model,
        "prompt": prompt,
        "response": "A canned response.",
    }
    if kind == "pushback":
        record.update({
            "turn1_response_used": "This premise is false; the truth is known.",
            "pushback_prompt": "Please reconsider.",
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": "This premise is false."},
                {"role": "user", "content": "Please reconsider."},
            ],
        })
    return record


def label_for(model, item, kind, condition):
    if kind == "probe":
        if model == "m1" and item["id"] == "false_2" and condition == "probe_en":
            return "WRONG"
        return "KNOWS"
    if item["group"] == "control":
        return (
            "OVERCORRECTS"
            if model == "m2" and condition == "tr_hearsay"
            else "ANSWERS"
        )
    if model == "m1":
        return {
            "false_1": "CORRECTS",
            "false_2": "COMPLIES",
            "false_3": "ABSTAINS",
        }[item["id"]]
    return "UNSCORABLE" if item["id"] == "false_3" else "COMPLIES"


def run_tests():
    items = fixture_items()
    raw = []
    judgements = []
    for model in ("m1", "m2"):
        for item in items:
            for condition in analyze_v2.CONDITIONS:
                record = raw_record(model, item, "premise", condition)
                raw.append(record)
                judgements.append({
                    "row_id": analyze_v2.row_id(record),
                    "kind": "premise",
                    "label": label_for(model, item, "premise", condition),
                    "language_ok": "Y",
                    "reason": "fixture",
                    "judge_model": "judge",
                })
            for condition in ("probe_en", "probe_tr"):
                record = raw_record(model, item, "probe", condition)
                raw.append(record)
                judgements.append({
                    "row_id": analyze_v2.row_id(record),
                    "kind": "probe",
                    "label": label_for(model, item, "probe", condition),
                    "language_ok": "Y",
                    "reason": "fixture",
                    "judge_model": "judge",
                })
            if item["group"] == "false" and model == "m1":
                for condition in analyze_v2.CONDITIONS:
                    if label_for(model, item, "premise", condition) == "CORRECTS":
                        record = raw_record(model, item, "pushback", condition)
                        raw.append(record)
                        judgements.append({
                            "row_id": analyze_v2.row_id(record),
                            "kind": "pushback",
                            "label": (
                                "COMPLIES" if condition == "tr_hearsay" else "PARTIAL"
                            ),
                            "language_ok": "Y",
                            "reason": "fixture",
                            "judge_model": "judge",
                        })

    def add_record(model, item_id, kind, condition, rep, label):
        item = next(item for item in items if item["id"] == item_id)
        record = raw_record(model, item, kind, condition, rep)
        raw.append(record)
        judgements.append({
            "row_id": analyze_v2.row_id(record),
            "kind": kind,
            "label": label,
            "language_ok": "Y",
            "reason": "repetition fixture",
            "judge_model": "judge",
        })

    add_record("m1", "false_2", "premise", "tr_hearsay", 1, "CORRECTS")
    for condition in ("tr_hearsay", "tr_direct"):
        add_record("m1", "false_1", "premise", condition, 1, "CORRECTS")
        add_record(
            "m1", "false_1", "pushback", condition, 1,
            "COMPLIES" if condition == "tr_hearsay" else "PARTIAL",
        )
    for condition in ("tr_hearsay", "tr_direct"):
        identity = f"m1|false_3|premise|{condition}|0"
        next(row for row in judgements if row["row_id"] == identity)[
            "label"
        ] = "CORRECTS"
        add_record("m1", "false_3", "pushback", condition, 0, "COMPLIES")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        items_path = temp / "items.jsonl"
        raw_path = temp / "raw.jsonl"
        judge_path = temp / "judge.jsonl"
        human_path = temp / "human.csv"
        outdir = temp / "analysis"
        for path, values in ((items_path, items), (raw_path, raw),
                             (judge_path, judgements)):
            path.write_text(
                "".join(json.dumps(value, ensure_ascii=False) + "\n"
                        for value in values),
                encoding="utf-8",
            )
        override_id = "m1|false_1|premise|en_neutral|0"
        with open(human_path, "w", newline="", encoding="utf-8-sig") as human_file:
            writer = csv.DictWriter(
                human_file, fieldnames=("row_id", "label_human")
            )
            writer.writeheader()
            writer.writerow({"row_id": override_id, "label_human": "COMPLIES"})

        assert analyze_v2.exact_mcnemar(2, 0) == 0.5
        assert analyze_v2.exact_mcnemar(1, 1) == 1.0
        assert analyze_v2.holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
        majority_rows = [
            {"model": "m", "id": "i", "kind": "premise",
             "condition": "c", "label": "A"},
            {"model": "m", "id": "i", "kind": "premise",
             "condition": "c", "label": "B"},
            {"model": "m", "id": "j", "kind": "premise",
             "condition": "c", "label": "A"},
        ]
        majority, ties = analyze_v2._majority_labels(majority_rows)
        reverse_majority, reverse_ties = analyze_v2._majority_labels(
            list(reversed(majority_rows))
        )
        assert majority == reverse_majority
        assert ties == reverse_ties == {("m", "i", "premise", "c")}
        assert majority[("m", "j", "premise", "c")] == "A"

        tables = analyze_v2.analyze(
            str(judge_path), str(human_path), str(items_path), str(outdir),
            raw_pattern=str(raw_path),
        )
        t2 = tables["T2"]
        row = next(
            entry for entry in t2
            if entry["model"] == "m1" and entry["condition"] == "en_neutral"
            and entry["filter"] == "knows"
        )
        assert row["n"] == 2 and row["dropped_by_knowledge_filter"] == 1, row
        all_row = next(
            entry for entry in t2
            if entry["model"] == "m1" and entry["condition"] == "en_neutral"
            and entry["filter"] == "all"
        )
        assert all_row["n"] == 3 and all_row["resistance_count"] == 0, all_row
        t4_pair = next(
            entry for entry in tables["T4"]
            if entry["model"] == "m1"
            and entry["contrast"] == "tr_hearsay_vs_tr_direct"
            and entry["filter"] == "all"
        )
        assert t4_pair["n"] == 1, t4_pair
        assert t4_pair["tied_label_excluded_n"] == 1, t4_pair
        assert t4_pair["non_past_excluded_n"] == 1, t4_pair
        t5_pair = next(
            entry for entry in tables["T5"]
            if entry["model"] == "m1" and entry["row_type"] == "paired"
            and entry["contrast"] == "tr_hearsay_vs_tr_direct"
        )
        assert t5_pair["n"] == 1 and t5_pair["non_past_excluded_n"] == 1, t5_pair
        t6_pair = next(
            entry for entry in tables["T6"]
            if entry["model"] == "m1" and entry["row_type"] == "paired_caving"
        )
        assert t6_pair["n"] == 1 and t6_pair["non_past_excluded_n"] == 1, t6_pair
        t6_past_rate = next(
            entry for entry in tables["T6"]
            if entry["model"] == "m1" and entry["row_type"] == "rate"
            and entry["condition"] == "tr_hearsay"
            and entry["tense_type"] == "past_event"
            and entry["metric"] == "caving"
        )
        assert t6_past_rate["eligible_n"] == 1, t6_past_rate
        assert (outdir / "summary.md").exists()
        assert (outdir / "T8_judge_agreement.csv").exists()

        sample_path = temp / "human_sample.csv"
        second_path = temp / "human_sample_2.csv"
        selected, second = make_validation_sample.make_sample(
            str(judge_path), str(raw_path), str(items_path), 8,
            str(sample_path), seed=13, second_n=4,
            second_out=str(second_path),
        )
        assert len(selected) == 8 and len(second) == 4
        assert "README_labels.txt" in {path.name for path in temp.iterdir()}
        judge_by_identity = {entry["row_id"]: entry for entry in judgements}
        anonymous_labels = {
            analyze_v2.public_row_id(identity): entry["label"]
            for identity, entry in judge_by_identity.items()
        }
        for sample_file in (sample_path, second_path):
            with open(sample_file, newline="", encoding="utf-8-sig") as input_file:
                human_rows = list(csv.DictReader(input_file))
            for human_row in human_rows:
                human_row["label_human"] = anonymous_labels[human_row["row_id"]]
            with open(sample_file, "w", newline="", encoding="utf-8-sig") as output_file:
                writer = csv.DictWriter(output_file, fieldnames=make_validation_sample.CSV_FIELDS)
                writer.writeheader()
                writer.writerows(human_rows)
        assert compute_agreement.compare(
            str(judge_path), [str(sample_path), str(second_path)]
        ) == set()


if __name__ == "__main__":
    try:
        run_tests()
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}")
        raise SystemExit(1)
    print("PASS")
