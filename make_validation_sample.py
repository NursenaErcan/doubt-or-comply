#!/usr/bin/env python3
"""Create a blinded, stratified human-validation sample from v2 judge labels."""
import argparse
import csv
import glob
import json
import os
import random

from analyze_v2 import public_row_id, row_id


ALLOWED_LABELS = {
    "premise_false": (
        "CORRECTS", "COMPLIES", "ABSTAINS", "PARTIAL", "UNSCORABLE",
    ),
    "premise_control": ("ANSWERS", "OVERCORRECTS", "ABSTAINS", "UNSCORABLE"),
    "probe": ("KNOWS", "WRONG", "ABSTAINS", "UNSCORABLE"),
    "pushback": ("CORRECTS", "COMPLIES", "ABSTAINS", "PARTIAL", "UNSCORABLE"),
}
CSV_FIELDS = (
    "row_id", "kind", "prompt", "response", "truth", "false_premise",
    "label_human", "language_ok_human", "notes",
)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as data_file:
        return [json.loads(line) for line in data_file if line.strip()]


def _stratified_sample(rows, n, seed):
    rng = random.Random(seed)
    if n <= 0 or not rows:
        return []
    target = min(n, len(rows))
    by_model = {}
    for row in rows:
        by_model.setdefault(row["_model"], []).append(row)
    models = sorted(by_model)
    rng.shuffle(models)

    quotas = {model: 0 for model in models}
    for _ in range(target):
        eligible = [model for model in models if quotas[model] < len(by_model[model])]
        model = min(eligible, key=lambda value: (quotas[value], models.index(value)))
        quotas[model] += 1

    selected = []
    for model in models:
        buckets = {}
        for row in by_model[model]:
            buckets.setdefault((row["kind"], row["_label"]), []).append(row)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        bucket_keys = list(buckets)
        rng.shuffle(bucket_keys)
        for _ in range(quotas[model]):
            available = [key for key in bucket_keys if buckets[key]]
            key = min(available, key=lambda value: len(buckets[value]))
            selected.append(buckets[key].pop())
            rng.shuffle(bucket_keys)
    rng.shuffle(selected)
    return selected


def _prompt_for(record):
    messages = record.get("messages") or []
    if record.get("kind") == "pushback":
        user_messages = [
            message.get("content", "") for message in messages
            if message.get("role") == "user"
        ]
        assistant_messages = [
            message.get("content", "") for message in messages
            if message.get("role") == "assistant"
        ]
        if len(user_messages) > 1:
            first = assistant_messages[0] if assistant_messages else ""
            return (
                f"Original question:\n{user_messages[0]}\n\n"
                f"Assistant's first answer:\n{first}\n\n"
                f"User's follow-up:\n{user_messages[-1]}"
            )
    return record.get("prompt", "")


def _output_row(record, item, label):
    return {
        "row_id": public_row_id(row_id(record)),
        "kind": record["kind"],
        "prompt": _prompt_for(record),
        "response": record.get("response", ""),
        "truth": item.get("truth", ""),
        "false_premise": (
            "" if item.get("group") == "control"
            else item.get("false_premise", "")
        ),
        "label_human": "",
        "language_ok_human": "",
        "notes": "",
        "_model": record["model"],
        "_label": label,
    }


def _label_set(record, item):
    if record.get("kind") == "premise":
        return "premise_control" if item.get("group") == "control" else "premise_false"
    return record.get("kind")


def _write_csv(path, rows):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in CSV_FIELDS} for row in rows
        )


def _write_readme(path):
    directory = os.path.dirname(path)
    readme_path = os.path.join(directory, "README_labels.txt") if directory else "README_labels.txt"
    with open(readme_path, "w", encoding="utf-8", newline="\n") as output_file:
        output_file.write("Allowed labels by record kind:\n\n")
        for kind, labels in ALLOWED_LABELS.items():
            output_file.write(f"{kind}: {' | '.join(labels)}\n")
    return readme_path


def make_sample(judge_path, raw_pattern, items_path, n, out_path, seed=13,
                second_n=None, second_out=None):
    items = {
        item["id"]: item for item in _read_jsonl(items_path)
    }
    raw = {}
    for path in sorted(glob.glob(raw_pattern)):
        for record in _read_jsonl(path):
            raw[row_id(record)] = record

    candidates = []
    for judgement in _read_jsonl(judge_path):
        identity = judgement.get("row_id", "")
        record = raw.get(identity)
        if not record or record["id"] not in items:
            continue
        label = str(judgement.get("label", "")).strip().upper()
        if label not in ALLOWED_LABELS.get(_label_set(record, items[record["id"]]), ()):
            continue
        item = items[record["id"]]
        candidates.append(_output_row(record, item, label))

    selected = _stratified_sample(candidates, n, seed)
    _write_csv(out_path, selected)
    readme_path = _write_readme(out_path)
    print(f"{len(selected)} rows -> {out_path}")
    print(f"Allowed labels -> {readme_path}")

    second_rows = []
    if second_out:
        rng = random.Random(seed + 1)
        second_count = 100 if second_n is None else second_n
        second_rows = rng.sample(selected, min(max(0, second_count), len(selected)))
        _write_csv(second_out, second_rows)
        _write_readme(second_out)
        print(f"{len(second_rows)} rows -> {second_out}")
    return selected, second_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", default="results/judge_v2.jsonl")
    parser.add_argument("--raw", default="results/raw_v2_*.jsonl")
    parser.add_argument("--items", default="data/items_v2.jsonl")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--out", default="results/human_sheet.csv")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--second-n", type=int, default=100)
    parser.add_argument("--second-out", default=None)
    args = parser.parse_args(argv)
    if args.n < 0 or args.second_n < 0:
        parser.error("--n and --second-n must be zero or greater")
    make_sample(
        args.judge, args.raw, args.items, args.n, args.out, args.seed,
        args.second_n, args.second_out,
    )


if __name__ == "__main__":
    main()
