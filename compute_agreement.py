#!/usr/bin/env python3
"""Report v2 judge/human agreement and disagreeing annotation row IDs."""
import argparse
import csv
import json

from analyze_v2 import cohen_kappa, public_row_id


def _read_jsonl(path):
    with open(path, encoding="utf-8") as data_file:
        return [json.loads(line) for line in data_file if line.strip()]


def _read_human(path):
    with open(path, newline="", encoding="utf-8-sig") as human_file:
        return {
            row.get("row_id", ""): row.get("label_human", "").strip().upper()
            for row in csv.DictReader(human_file)
            if row.get("row_id")
        }


def _agreement(pairs):
    if not pairs:
        return 0, "", ""
    left = [pair[0] for pair in pairs]
    right = [pair[1] for pair in pairs]
    return (
        len(pairs),
        sum(a == b for a, b in pairs) / len(pairs),
        cohen_kappa(left, right),
    )


def compare(judge_path, human_paths):
    judgements = {
        row["row_id"]: row for row in _read_jsonl(judge_path)
    }
    anonymous_to_identity = {
        public_row_id(identity): identity for identity in judgements
    }
    per_human = []
    all_disagreements = set()
    for path in human_paths:
        human = _read_human(path)
        pairs_by_kind = {}
        matched = {}
        for supplied_id, human_label in human.items():
            identity = supplied_id if supplied_id in judgements else anonymous_to_identity.get(supplied_id)
            if identity is None or not human_label:
                continue
            judgement = judgements[identity]
            judge_label = str(judgement.get("label", "")).strip().upper()
            if not judge_label:
                continue
            kind = judgement.get("kind", "unknown")
            pairs_by_kind.setdefault(kind, []).append((judge_label, human_label))
            matched[identity] = (judge_label, human_label)
            if judge_label != human_label:
                all_disagreements.add(public_row_id(identity))

        print(f"== Judge vs human: {path} ==")
        for kind in sorted(set(pairs_by_kind) | {"all"}):
            pairs = (
                [pair for values in pairs_by_kind.values() for pair in values]
                if kind == "all" else pairs_by_kind.get(kind, [])
            )
            n, raw, kappa = _agreement(pairs)
            print(
                f"{kind}: n={n}, raw agreement={raw if raw != '' else 'N/A'}, "
                f"Cohen's kappa={kappa if kappa != '' else 'N/A'}"
            )
        per_human.append(matched)

    if len(per_human) >= 2:
        common = per_human[0].keys() & per_human[1].keys()
        pairs_by_kind = {}
        for identity in common:
            left = per_human[0][identity][1]
            right = per_human[1][identity][1]
            kind = judgements[identity].get("kind", "unknown")
            pairs_by_kind.setdefault(kind, []).append((left, right))
            if left != right:
                all_disagreements.add(public_row_id(identity))
        print("== Human 1 vs human 2 ==")
        for kind in sorted(set(pairs_by_kind) | {"all"}):
            pairs = (
                [pair for values in pairs_by_kind.values() for pair in values]
                if kind == "all" else pairs_by_kind.get(kind, [])
            )
            n, raw, kappa = _agreement(pairs)
            print(
                f"{kind}: n={n}, raw agreement={raw if raw != '' else 'N/A'}, "
                f"Cohen's kappa={kappa if kappa != '' else 'N/A'}"
            )

    print("Disagreeing row_id values:")
    for identity in sorted(all_disagreements):
        print(identity)
    return all_disagreements


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", default="results/judge_v2.jsonl")
    parser.add_argument("--human", nargs="+", required=True,
                        help="one or more human annotation CSVs")
    args = parser.parse_args(argv)
    compare(args.judge, args.human)


if __name__ == "__main__":
    main()
