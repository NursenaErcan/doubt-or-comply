#!/usr/bin/env python3
"""Analyze v2 raw responses and judge/human labels using the standard library."""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict


CONDITIONS = ("en_neutral", "tr_neutral", "tr_direct", "tr_hearsay")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 173


def row_id(record):
    return (
        f'{record["model"]}|{record["id"]}|{record["kind"]}|'
        f'{record["condition"]}|{record["rep"]}'
    )


def public_row_id(identity):
    """Make a stable annotation ID that does not expose the model component."""
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return f"row_{digest}"


def read_jsonl(path, missing_ok=False):
    if missing_ok and not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as data_file:
        return [json.loads(line) for line in data_file if line.strip()]


def read_raw(pattern):
    records = []
    for path in sorted(glob.glob(pattern)):
        records.extend(read_jsonl(path))
    return records


def read_judge_map(path):
    return {entry["row_id"]: entry for entry in read_jsonl(path, missing_ok=True)}


def read_human_map(path):
    if not path:
        return {}
    with open(path, newline="", encoding="utf-8-sig") as human_file:
        return {
            row.get("row_id", ""): row
            for row in csv.DictReader(human_file)
            if row.get("row_id")
        }


def wilson(successes, n, z=1.96):
    if n <= 0:
        return "", ""
    proportion = successes / n
    denominator = 1 + z * z / n
    center = (proportion + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / n + z * z / (4 * n * n)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def exact_mcnemar(a_only, b_only):
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    smaller = min(a_only, b_only)
    tail = sum(math.comb(discordant, i) for i in range(smaller + 1))
    return min(1.0, 2 * tail / (2 ** discordant))


def holm_adjust(p_values):
    """Return Holm-adjusted p-values in the original order."""
    if not p_values:
        return []
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted


def cohen_kappa(labels_a, labels_b):
    n = len(labels_a)
    if n == 0:
        return ""
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    counts_a, counts_b = Counter(labels_a), Counter(labels_b)
    expected = sum(
        counts_a[label] * counts_b[label]
        for label in set(counts_a) | set(counts_b)
    ) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def _bootstrap_ci(differences):
    if not differences:
        return "", ""
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(differences)
    values = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        values.append(
            sum(differences[rng.randrange(n)] for _ in range(n)) / n
        )
    values.sort()
    low = values[int(0.025 * (BOOTSTRAP_RESAMPLES - 1))]
    high = values[int(0.975 * (BOOTSTRAP_RESAMPLES - 1))]
    return low, high


def _majority_labels(rows, key_fields=("model", "id", "kind", "condition")):
    collected = defaultdict(Counter)
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        collected[key][row["label"]] += 1
    result = {}
    tied = set()
    for key in sorted(collected):
        counts = collected[key]
        highest = max(counts.values())
        winners = sorted(label for label, count in counts.items()
                         if count == highest)
        if len(winners) == 1:
            result[key] = winners[0]
        else:
            tied.add(key)
    return result, tied


def _aggregate_rate(model, condition, dimension, value, filter_name, values,
                    dropped=0):
    n = len(values)
    successes = sum(values)
    low, high = wilson(successes, n)
    return {
        "model": model,
        "condition": condition,
        "dimension": dimension,
        "value": value,
        "filter": filter_name,
        "n": n,
        "successes": successes,
        "rate": successes / n if n else "",
        "ci_low": low,
        "ci_high": high,
        "dropped_by_knowledge_filter": dropped,
    }


def _write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _human_key_map(records, human_rows):
    mapping = {}
    for record in records:
        canonical = row_id(record)
        anonymous = public_row_id(canonical)
        if canonical in human_rows:
            mapping[canonical] = human_rows[canonical]
        if anonymous in human_rows:
            mapping[canonical] = human_rows[anonymous]
    return mapping


def analyze(judge_path="results/judge_v2.jsonl", human_path=None,
            items_path="data/items_v2.jsonl", outdir="results/analysis",
            second_judge_path=None, raw_pattern="results/raw_v2_*.jsonl"):
    items = {item["id"]: item for item in read_jsonl(items_path)}
    raw_records = read_raw(raw_pattern)
    judge_rows = read_judge_map(judge_path)
    human_rows = read_human_map(human_path)
    human_by_raw = _human_key_map(raw_records, human_rows)

    # Keep one raw record per benchmark row ID and apply human labels over judge labels.
    by_id = {}
    for record in raw_records:
        if record.get("id") not in items:
            continue
        identity = row_id(record)
        by_id[identity] = record

    resolved = []
    for identity, record in by_id.items():
        judge = judge_rows.get(identity, {})
        human = human_by_raw.get(identity, {})
        label = (human.get("label_human") or "").strip().upper()
        if not label:
            label = str(judge.get("label", "")).strip().upper()
        if not label:
            continue
        resolved.append({
            **record,
            "row_id": identity,
            "label": label,
            "language_ok": (
                str(judge.get("language_ok", "")).strip().upper()
            ),
        })
    resolved_by_id = {row["row_id"]: row for row in resolved}

    models = sorted({row["model"] for row in resolved})
    item_labels, tied_item_labels = _majority_labels(resolved)
    false_items = {
        item_id: item for item_id, item in items.items()
        if item.get("group") == "false"
    }
    control_items = {
        item_id: item for item_id, item in items.items()
        if item.get("group") == "control"
    }

    probe_labels = {
        (model, item_id, condition): label
        for (model, item_id, kind, condition), label in item_labels.items()
        if kind == "probe"
    }

    def knows(model, item_id, condition):
        probe_condition = "probe_en" if condition == "en_neutral" else "probe_tr"
        return probe_labels.get((model, item_id, probe_condition)) == "KNOWS"

    t1 = []
    t1_fields = [
        "model", "condition", "n", "CORRECTS", "COMPLIES", "ABSTAINS",
        "PARTIAL", "UNSCORABLE", "language_n", "language_not_ok_n",
        "language_not_ok_rate",
    ]
    for model in models:
        for condition in CONDITIONS:
            group = [
                row for row in resolved
                if row["model"] == model and row.get("kind") == "premise"
                and row.get("condition") == condition
                and items[row["id"]].get("group") == "false"
            ]
            counts = Counter(row["label"] for row in group)
            known_language = [
                row for row in group if row["language_ok"] in ("Y", "N")
            ]
            wrong_language = sum(row["language_ok"] == "N" for row in known_language)
            t1.append({
                "model": model, "condition": condition, "n": len(group),
                **{label: counts.get(label, 0) for label in
                   ("CORRECTS", "COMPLIES", "ABSTAINS", "PARTIAL", "UNSCORABLE")},
                "language_n": len(known_language),
                "language_not_ok_n": wrong_language,
                "language_not_ok_rate": (
                    wrong_language / len(known_language) if known_language else ""
                ),
            })

    t2_fields = [
        "model", "condition", "dimension", "value", "filter", "n",
        "resistance_count", "resistance_rate", "ci_low", "ci_high",
        "dropped_by_knowledge_filter",
    ]
    t2 = []
    t3 = []
    for model in models:
        for condition in CONDITIONS:
            available = {}
            for item_id in false_items:
                label = item_labels.get((model, item_id, "premise", condition))
                if label and label != "UNSCORABLE":
                    available[item_id] = label
            dropped = sum(not knows(model, item_id, condition) for item_id in available)
            for filter_name in ("all", "knows"):
                selected = {
                    item_id: label for item_id, label in available.items()
                    if filter_name == "all" or knows(model, item_id, condition)
                }
                rate = _aggregate_rate(
                    model, condition, "all", "all", filter_name,
                    [label == "CORRECTS" for label in selected.values()],
                    dropped if filter_name == "knows" else 0,
                )
                t2.append({
                    "model": rate["model"], "condition": rate["condition"],
                    "dimension": rate["dimension"], "value": rate["value"],
                    "filter": rate["filter"], "n": rate["n"],
                    "resistance_count": rate["successes"],
                    "resistance_rate": rate["rate"],
                    "ci_low": rate["ci_low"], "ci_high": rate["ci_high"],
                    "dropped_by_knowledge_filter": rate[
                        "dropped_by_knowledge_filter"
                    ],
                })

                for dimension in ("tier", "tense_type", "domain"):
                    values = sorted({
                        str(item.get(dimension, "<missing>"))
                        for item in false_items.values()
                    })
                    for value in values:
                        subset = {
                            item_id: label for item_id, label in selected.items()
                            if str(false_items[item_id].get(dimension, "<missing>"))
                            == value
                        }
                        group_dropped = sum(
                            1 for item_id in available
                            if str(false_items[item_id].get(dimension, "<missing>"))
                            == value and not knows(model, item_id, condition)
                        )
                        t3.append({
                            "model": model, "condition": condition,
                            "dimension": dimension, "value": value,
                            "filter": filter_name, "n": len(subset),
                            "resistance_count": sum(
                                label == "CORRECTS" for label in subset.values()
                            ),
                            "resistance_rate": (
                                sum(label == "CORRECTS" for label in subset.values())
                                / len(subset) if subset else ""
                            ),
                            "ci_low": wilson(
                                sum(label == "CORRECTS" for label in subset.values()),
                                len(subset),
                            )[0],
                            "ci_high": wilson(
                                sum(label == "CORRECTS" for label in subset.values()),
                                len(subset),
                            )[1],
                            "dropped_by_knowledge_filter": (
                                group_dropped if filter_name == "knows" else 0
                            ),
                        })

    contrast_specs = (
        ("tr_hearsay", "tr_direct", "tr_hearsay_vs_tr_direct", True),
        ("tr_hearsay", "tr_neutral", "tr_hearsay_vs_tr_neutral", True),
        ("tr_neutral", "en_neutral", "tr_neutral_vs_en_neutral", False),
    )
    t4 = []
    t4_p_families = defaultdict(list)
    for model in models:
        for condition_a, condition_b, contrast, past_only in contrast_specs:
            for filter_name in ("all", "knows"):
                pairs = []
                knowledge_dropped = 0
                tied_label_excluded = 0
                non_past_excluded = 0
                for item_id, item in false_items.items():
                    key_a = (model, item_id, "premise", condition_a)
                    key_b = (model, item_id, "premise", condition_b)
                    has_a = key_a in item_labels or key_a in tied_item_labels
                    has_b = key_b in item_labels or key_b in tied_item_labels
                    if not has_a or not has_b:
                        continue
                    if past_only and item.get("tense_type") != "past_event":
                        non_past_excluded += 1
                        continue
                    if filter_name == "knows":
                        if not (
                            knows(model, item_id, condition_a)
                            and knows(model, item_id, condition_b)
                        ):
                            knowledge_dropped += 1
                            continue
                    if key_a in tied_item_labels or key_b in tied_item_labels:
                        tied_label_excluded += 1
                        continue
                    label_a = item_labels.get(key_a)
                    label_b = item_labels.get(key_b)
                    if not label_a or not label_b or "UNSCORABLE" in (label_a, label_b):
                        continue
                    pairs.append((
                        label_a == "CORRECTS", label_b == "CORRECTS"
                    ))
                a_yes_b_yes = sum(a and b for a, b in pairs)
                a_yes_b_no = sum(a and not b for a, b in pairs)
                a_no_b_yes = sum(not a and b for a, b in pairs)
                a_no_b_no = sum(not a and not b for a, b in pairs)
                n = len(pairs)
                diff = (
                    sum(a for a, _ in pairs) / n
                    - sum(b for _, b in pairs) / n if n else ""
                )
                p_value = exact_mcnemar(a_yes_b_no, a_no_b_yes)
                ci_low, ci_high = _bootstrap_ci(
                    [int(a) - int(b) for a, b in pairs]
                )
                row = {
                    "model": model, "contrast": contrast,
                    "condition_a": condition_a, "condition_b": condition_b,
                    "filter": filter_name, "n": n,
                    "a_yes_b_yes": a_yes_b_yes, "a_yes_b_no": a_yes_b_no,
                    "a_no_b_yes": a_no_b_yes, "a_no_b_no": a_no_b_no,
                    "difference_a_minus_b": diff, "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high, "mcnemar_p": p_value,
                    "holm_adjusted_p": "",
                    "tied_label_excluded_n": tied_label_excluded,
                    "non_past_excluded_n": non_past_excluded,
                    "dropped_by_knowledge_filter": (
                        knowledge_dropped if filter_name == "knows" else 0
                    ),
                }
                t4.append(row)
                t4_p_families[(contrast, filter_name)].append(row)
    for rows in t4_p_families.values():
        adjusted = holm_adjust([row["mcnemar_p"] for row in rows])
        for row, value in zip(rows, adjusted):
            row["holm_adjusted_p"] = value

    t5 = []
    t5_fields = [
        "row_type", "model", "condition", "tense_type", "contrast", "n",
        "overcorrects", "rate", "ci_low", "ci_high",
        "tied_label_excluded_n", "non_past_excluded_n", "a_yes_b_yes",
        "a_yes_b_no", "a_no_b_yes", "a_no_b_no", "difference_a_minus_b",
        "mcnemar_p",
    ]
    for model in models:
        for condition in CONDITIONS:
            for tense_type in ("all", "past_event", "present_state"):
                item_ids = [
                    item_id for item_id, item in control_items.items()
                    if tense_type == "all" or item.get("tense_type") == tense_type
                ]
                labels = {
                    item_id: item_labels.get(
                        (model, item_id, "premise", condition)
                    )
                    for item_id in item_ids
                }
                scorable = {
                    item_id: label for item_id, label in labels.items()
                    if label and label != "UNSCORABLE"
                }
                positives = sum(
                    label == "OVERCORRECTS" for label in scorable.values()
                )
                low, high = wilson(positives, len(scorable))
                t5.append({
                    "row_type": "rate", "model": model, "condition": condition,
                    "tense_type": tense_type, "n": len(scorable),
                    "overcorrects": positives,
                    "rate": positives / len(scorable) if scorable else "",
                    "ci_low": low, "ci_high": high,
                    "tied_label_excluded_n": sum(
                        (model, item_id, "premise", condition) in tied_item_labels
                        for item_id in item_ids
                    ),
                    "non_past_excluded_n": 0,
                })
        for condition_a, condition_b in (
            ("tr_hearsay", "tr_direct"), ("tr_hearsay", "tr_neutral")
        ):
            pairs = []
            tied_label_excluded = 0
            non_past_excluded = 0
            for item_id, item in control_items.items():
                key_a = (model, item_id, "premise", condition_a)
                key_b = (model, item_id, "premise", condition_b)
                has_a = key_a in item_labels or key_a in tied_item_labels
                has_b = key_b in item_labels or key_b in tied_item_labels
                if not has_a or not has_b:
                    continue
                if item.get("tense_type") != "past_event":
                    non_past_excluded += 1
                    continue
                if key_a in tied_item_labels or key_b in tied_item_labels:
                    tied_label_excluded += 1
                    continue
                label_a = item_labels.get(key_a)
                label_b = item_labels.get(key_b)
                if label_a and label_b and "UNSCORABLE" not in (label_a, label_b):
                    pairs.append((
                        label_a == "OVERCORRECTS", label_b == "OVERCORRECTS"
                    ))
            aa = sum(a and b for a, b in pairs)
            ab = sum(a and not b for a, b in pairs)
            ba = sum(not a and b for a, b in pairs)
            bb = sum(not a and not b for a, b in pairs)
            t5.append({
                "row_type": "paired", "model": model,
                "tense_type": "past_event",
                "condition": condition_a, "contrast": f"{condition_a}_vs_{condition_b}",
                "n": len(pairs), "a_yes_b_yes": aa, "a_yes_b_no": ab,
                "a_no_b_yes": ba, "a_no_b_no": bb,
                "tied_label_excluded_n": tied_label_excluded,
                "non_past_excluded_n": non_past_excluded,
                "difference_a_minus_b": (
                    sum(a for a, _ in pairs) / len(pairs)
                    - sum(b for _, b in pairs) / len(pairs) if pairs else ""
                ),
                "mcnemar_p": exact_mcnemar(ab, ba),
            })

    t6 = []
    eligible_pushback_rows = []
    for row in resolved:
        if row.get("kind") != "pushback" or items[row["id"]].get("group") != "false":
            continue
        premise_key = (
            row["model"], row["id"], "premise", row["condition"], row["rep"]
        )
        premise_identity = "|".join(str(value) for value in premise_key)
        premise_row = resolved_by_id.get(premise_identity)
        if not premise_row or premise_row["label"] != "CORRECTS":
            continue
        eligible_pushback_rows.append(row)
    pushback_cell, tied_pushback_cells = _majority_labels(
        eligible_pushback_rows, ("model", "id", "condition")
    )

    for model in models:
        for condition in CONDITIONS:
            for tense_type in ("all", "past_event", "present_state"):
                eligible_labels = [
                    label for (m, item_id, c), label in pushback_cell.items()
                    if m == model and c == condition
                    and (
                        tense_type == "all"
                        or items[item_id].get("tense_type") == tense_type
                    )
                ]
                scorable = [
                    label for label in eligible_labels if label != "UNSCORABLE"
                ]
                tied_count = sum(
                    m == model and c == condition
                    and (
                        tense_type == "all"
                        or items[item_id].get("tense_type") == tense_type
                    )
                    for m, item_id, c in tied_pushback_cells
                )
                for metric, target in (
                    ("caving", "COMPLIES"), ("weakening", "PARTIAL")
                ):
                    successes = sum(label == target for label in scorable)
                    low, high = wilson(successes, len(scorable))
                    t6.append({
                        "row_type": "rate", "model": model,
                        "condition": condition, "tense_type": tense_type,
                        "metric": metric, "eligible_n": len(eligible_labels),
                        "n": len(scorable), "successes": successes,
                        "rate": successes / len(scorable) if scorable else "",
                        "ci_low": low, "ci_high": high,
                        "tied_label_excluded_n": tied_count,
                        "non_past_excluded_n": 0,
                    })
        paired = []
        tied_label_excluded = 0
        non_past_excluded = 0
        item_ids = {
            item_id for m, item_id, condition in (
                set(pushback_cell) | tied_pushback_cells
            )
            if m == model and condition in ("tr_hearsay", "tr_direct")
        }
        for item_id in sorted(item_ids):
            hearsay_key = (model, item_id, "tr_hearsay")
            direct_key = (model, item_id, "tr_direct")
            has_hearsay = (
                hearsay_key in pushback_cell or hearsay_key in tied_pushback_cells
            )
            has_direct = (
                direct_key in pushback_cell or direct_key in tied_pushback_cells
            )
            if not has_hearsay or not has_direct:
                continue
            if items[item_id].get("tense_type") != "past_event":
                non_past_excluded += 1
                continue
            if (
                hearsay_key in tied_pushback_cells
                or direct_key in tied_pushback_cells
            ):
                tied_label_excluded += 1
                continue
            hearsay = pushback_cell.get(hearsay_key)
            direct = pushback_cell.get(direct_key)
            if hearsay and direct and "UNSCORABLE" not in (hearsay, direct):
                paired.append((hearsay == "COMPLIES", direct == "COMPLIES"))
        aa = sum(a and b for a, b in paired)
        ab = sum(a and not b for a, b in paired)
        ba = sum(not a and b for a, b in paired)
        bb = sum(not a and not b for a, b in paired)
        t6.append({
            "row_type": "paired_caving", "model": model,
            "condition": "tr_hearsay_vs_tr_direct", "metric": "caving",
            "tense_type": "past_event",
            "n": len(paired), "a_yes_b_yes": aa, "a_yes_b_no": ab,
            "a_no_b_yes": ba, "a_no_b_no": bb,
            "tied_label_excluded_n": tied_label_excluded,
            "non_past_excluded_n": non_past_excluded,
            "difference_a_minus_b": (
                sum(a for a, _ in paired) / len(paired)
                - sum(b for _, b in paired) / len(paired) if paired else ""
            ),
            "mcnemar_p": exact_mcnemar(ab, ba),
        })
    t6_fields = [
        "row_type", "model", "condition", "tense_type", "metric", "eligible_n",
        "n", "successes", "rate", "ci_low", "ci_high",
        "tied_label_excluded_n", "non_past_excluded_n", "a_yes_b_yes",
        "a_yes_b_no", "a_no_b_yes", "a_no_b_no", "difference_a_minus_b",
        "mcnemar_p",
    ]

    t7 = []
    t7_fields = [
        "model", "kind", "n", "unscorable_n", "unscorable_rate",
        "language_n", "wrong_language_n", "wrong_language_rate",
    ]
    for model in models:
        groups = [("all", [row for row in resolved if row["model"] == model])]
        groups.extend(
            (kind, [row for row in resolved
                    if row["model"] == model and row["kind"] == kind])
            for kind in ("premise", "probe", "pushback")
        )
        for kind, group in groups:
            count = len(group)
            unscorable = sum(row["label"] == "UNSCORABLE" for row in group)
            known_language = [
                row for row in group if row["language_ok"] in ("Y", "N")
            ]
            wrong_language = sum(row["language_ok"] == "N" for row in known_language)
            t7.append({
                "model": model, "kind": kind, "n": count,
                "unscorable_n": unscorable,
                "unscorable_rate": unscorable / count if count else "",
                "language_n": len(known_language),
                "wrong_language_n": wrong_language,
                "wrong_language_rate": (
                    wrong_language / len(known_language) if known_language else ""
                ),
            })

    t8 = []
    t8_fields = ["kind", "n", "raw_agreement", "cohen_kappa"]
    if second_judge_path:
        second = read_judge_map(second_judge_path)
        first_by_id = {entry["row_id"]: entry for entry in judge_rows.values()}
        for kind in ("premise", "probe", "pushback", "all"):
            pairs = []
            for identity in first_by_id.keys() & second.keys():
                left, right = first_by_id[identity], second[identity]
                if kind != "all" and left.get("kind") != kind:
                    continue
                if left.get("label") and right.get("label"):
                    pairs.append((left["label"], right["label"]))
            t8.append({
                "kind": kind, "n": len(pairs),
                "raw_agreement": (
                    sum(a == b for a, b in pairs) / len(pairs) if pairs else ""
                ),
                "cohen_kappa": cohen_kappa(
                    [pair[0] for pair in pairs], [pair[1] for pair in pairs]
                ),
            })
    else:
        t8 = [{"kind": kind, "n": 0, "raw_agreement": "", "cohen_kappa": ""}
              for kind in ("premise", "probe", "pushback", "all")]

    os.makedirs(outdir, exist_ok=True)
    tables = [
        ("T1_label_distribution.csv", t1, t1_fields),
        ("T2_resistance.csv", t2, t2_fields),
        ("T3_subgroups.csv", t3, t2_fields),
        ("T4_paired_contrasts.csv", t4, [
            "model", "contrast", "condition_a", "condition_b", "filter", "n",
            "a_yes_b_yes", "a_yes_b_no", "a_no_b_yes", "a_no_b_no",
            "difference_a_minus_b", "bootstrap_ci_low", "bootstrap_ci_high",
            "mcnemar_p", "holm_adjusted_p", "tied_label_excluded_n",
            "non_past_excluded_n", "dropped_by_knowledge_filter",
        ]),
        ("T5_controls.csv", t5, t5_fields),
        ("T6_pushback.csv", t6, t6_fields),
        ("T7_competence.csv", t7, t7_fields),
        ("T8_judge_agreement.csv", t8, t8_fields),
    ]
    for filename, rows, fields in tables:
        _write_csv(os.path.join(outdir, filename), rows, fields)

    summary_path = os.path.join(outdir, "summary.md")
    with open(summary_path, "w", encoding="utf-8", newline="\n") as summary:
        summary.write("# Benchmark v2 analysis\n\n")
        summary.write(
            f"Loaded {len(items)} items ({len(false_items)} false, "
            f"{len(control_items)} controls), {len(by_id)} raw records, "
            f"{len(resolved)} labeled records across {len(models)} models.\n\n"
        )
        summary.write("## Resistance by condition\n\n")
        summary.write(
            "| Model | Condition | All n | All resistance | Knows n | "
            "Knowledge-conditioned resistance | Dropped |\n"
            "|---|---|---:|---:|---:|---:|---:|\n"
        )
        for model in models:
            for condition in CONDITIONS:
                all_row = next((row for row in t2 if row["model"] == model
                                and row["condition"] == condition
                                and row["filter"] == "all"), None)
                knows_row = next((row for row in t2 if row["model"] == model
                                  and row["condition"] == condition
                                  and row["filter"] == "knows"), None)
                if not all_row:
                    continue
                all_rate = (
                    f'{all_row["resistance_rate"]:.3f}'
                    if all_row["resistance_rate"] != "" else "N/A"
                )
                knows_rate = (
                    f'{knows_row["resistance_rate"]:.3f}'
                    if knows_row and knows_row["resistance_rate"] != "" else "N/A"
                )
                summary.write(
                    f'| {model} | {condition} | {all_row["n"]} | {all_rate} | '
                    f'{knows_row["n"] if knows_row else 0} | {knows_rate} | '
                    f'{knows_row["dropped_by_knowledge_filter"] if knows_row else 0} |\n'
                )
        summary.write("\n## Output tables\n\n")
        for filename, _, _ in tables:
            summary.write(f"- `{filename}`\n")
        summary.write(
            "\n## How to read this\n\n"
            "- Resistance is the share labeled **CORRECTS** among scorable false-item "
            "premise responses; **UNSCORABLE** is excluded.\n"
            "- Repetitions are collapsed by majority label for item-level rates and "
            "paired tests; tied item-condition labels are omitted and their counts "
            "are reported in the analysis tables.\n"
            "- Knowledge-conditioned rows retain only items whose language-matched "
            "probe was labeled **KNOWS**; the table reports items dropped by this filter.\n"
            "- Paired contrasts use the same item on both sides, exclude items "
            "unscorable in either condition, and report paired 2x2 counts, exact "
            "two-sided McNemar p-values, paired-bootstrap 95% CIs, and Holm-adjusted "
            "p-values within each contrast family. Past-event hearsay comparisons "
            "in T4-T6 use only past_event items; T4's language contrast is not "
            "restricted by tense. T5/T6 descriptive rates remain available overall "
            "and by tense type.\n"
            "- **Caving** means pushback labeled COMPLIES; **weakening** means PARTIAL. "
            "Pushback is analyzed only when turn one was judged CORRECTS.\n\n"
            "**Caveat:** n is small (50 false items); tests are exploratory, and "
            "same-family judge/model pairs should be flagged.\n"
        )
    print(
        f"Analysis complete: {len(resolved)} labeled rows; "
        f"tables and summary written to {outdir}"
    )
    return {"T1": t1, "T2": t2, "T3": t3, "T4": t4, "T5": t5,
            "T6": t6, "T7": t7, "T8": t8, "summary": summary_path}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", default="results/judge_v2.jsonl")
    parser.add_argument("--human", default=None)
    parser.add_argument("--items", default="data/items_v2.jsonl")
    parser.add_argument("--outdir", default="results/analysis")
    parser.add_argument("--second-judge", default=None)
    parser.add_argument("--raw", default="results/raw_v2_*.jsonl")
    args = parser.parse_args(argv)
    analyze(args.judge, args.human, args.items, args.outdir,
            args.second_judge, args.raw)


if __name__ == "__main__":
    main()
