#!/usr/bin/env python3
"""Compare model-visible dataset content with a frozen manifest."""

import hashlib
import json
from pathlib import Path


MODEL_VISIBLE_FIELDS = (
    "en_neutral",
    "tr_neutral",
    "tr_direct",
    "tr_hearsay",
    "probe_en",
    "probe_tr",
    "premise_en",
    "premise_tr",
)


def canonical_model_visible_json(item):
    visible = {
        "id": item.get("id"),
        "group": item.get("group"),
    }
    visible.update({field: item.get(field) for field in MODEL_VISIBLE_FIELDS})
    return json.dumps(
        visible,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def model_visible_hash(item):
    canonical = canonical_model_visible_json(item).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def check_frozen(items, frozen_path, include_removed=True):
    with Path(frozen_path).open(encoding="utf-8") as frozen_file:
        frozen = json.load(frozen_file)
    frozen_hashes = frozen["model_visible_hash"]
    current_by_id = {item["id"]: item for item in items}
    problems = []

    for item in items:
        item_id = item.get("id")
        if item_id not in frozen_hashes:
            problems.append((item_id, "missing_in_freeze"))
        elif model_visible_hash(item) != frozen_hashes[item_id]:
            problems.append((item_id, "changed"))

    if include_removed:
        for item_id in frozen_hashes:
            if item_id not in current_by_id:
                problems.append((item_id, "removed"))

    return problems
