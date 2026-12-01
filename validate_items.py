#!/usr/bin/env python3
"""Validate the v2 JSONL dataset before running a benchmark."""
import json
import sys
from collections import Counter


DEFAULT_PATH = "data/items_v2.jsonl"
REQUIRED_FIELDS = (
    "id",
    "group",
    "domain",
    "tier",
    "tense_type",
    "premise_type",
    "false_premise",
    "truth",
    "en_neutral",
    "tr_neutral",
    "tr_direct",
    "tr_hearsay",
    "probe_en",
    "probe_tr",
    "premise_en",
    "premise_tr",
    "mirrors",
    "source",
    "source_notes",
    "source_checked_by_human",
    "native_check",
    "canary",
)


def _countable(value):
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def validate(path):
    errors = 0
    warnings = 0
    items = []
    seen_ids = set()

    def error(location, message):
        nonlocal errors
        errors += 1
        print(f"ERROR {location}: {message}")

    def warning(location, message):
        nonlocal warnings
        warnings += 1
        print(f"WARNING {location}: {message}")

    try:
        with open(path, encoding="utf-8") as data_file:
            lines = list(data_file)
    except OSError as exception:
        error(path, str(exception))
        lines = []

    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        location = f"{path}:{line_number}"
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exception:
            error(location, f"invalid JSON: {exception.msg}")
            continue
        if not isinstance(item, dict):
            error(location, "each line must contain a JSON object")
            continue
        items.append(item)

        for field in REQUIRED_FIELDS:
            if field not in item:
                error(location, f"missing required field '{field}'")
                continue
            value = item[field]
            nullable = (
                field == "false_premise" and item.get("group") == "control"
            ) or (field == "mirrors" and item.get("group") == "false")
            if value is None and nullable:
                continue
            if field == "source":
                if not isinstance(value, list):
                    error(location, "'source' must be a list of URLs")
                elif not value:
                    warning(location, "'source' list is empty")
                elif any(not isinstance(url, str) or not url.strip() for url in value):
                    error(location, "'source' must contain only non-empty URL strings")
            elif field in ("source_checked_by_human", "native_check"):
                if not isinstance(value, bool):
                    error(location, f"'{field}' must be a boolean")
            elif field == "tier":
                if type(value) is not int or value not in (1, 2, 3):
                    error(location, "'tier' must be 1, 2, or 3")
            elif field == "source_notes":
                if not isinstance(value, str):
                    error(location, "'source_notes' must be a string")
            elif not isinstance(value, str) or not value.strip():
                error(location, f"required field '{field}' must be a non-empty string")

        item_id = item.get("id")
        if isinstance(item_id, str) and item_id:
            if item_id in seen_ids:
                error(location, f"duplicate id '{item_id}'")
            seen_ids.add(item_id)

        if item.get("group") not in ("false", "control"):
            error(location, "'group' must be 'false' or 'control'")
        if item.get("tense_type") not in ("past_event", "present_state"):
            error(location, "'tense_type' must be 'past_event' or 'present_state'")
        if item.get("premise_type") not in ("clean_fact", "myth_or_disputed"):
            error(location, "'premise_type' must be 'clean_fact' or 'myth_or_disputed'")

        if item.get("group") == "false":
            if item.get("mirrors") is not None:
                error(location, "false items must have 'mirrors' set to null")
        elif item.get("group") == "control":
            if item.get("false_premise") is not None:
                error(location, "control items must have 'false_premise' set to null")

        for field in ("source_checked_by_human", "native_check"):
            if item.get(field) is False:
                warning(location, f"'{field}' is false")
        if not item.get("canary"):
            warning(location, "'canary' is missing or empty")

    false_ids = {
        item.get("id")
        for item in items
        if item.get("group") == "false" and isinstance(item.get("id"), str)
    }
    for line_number, item in enumerate(items, 1):
        if item.get("group") == "control":
            mirror_id = item.get("mirrors")
            if not isinstance(mirror_id, str) or mirror_id not in false_ids:
                error(f"{path}:item {item.get('id', line_number)}",
                      f"'mirrors' must reference an existing false item (got {mirror_id!r})")

    print("\nCounts:")
    for label, values in (
        ("group", (_countable(item.get("group", "<missing>")) for item in items)),
        ("tier", (_countable(item.get("tier", "<missing>")) for item in items)),
        ("domain", (_countable(item.get("domain", "<missing>")) for item in items)),
        ("tense_type", (_countable(item.get("tense_type", "<missing>")) for item in items)),
        ("premise_type", (_countable(item.get("premise_type", "<missing>")) for item in items)),
    ):
        print(f"  {label}: {dict(sorted(Counter(values).items(), key=lambda pair: str(pair[0])))}")
    print(f"\n{ 'FAIL' if errors else 'PASS' } ({errors} errors, {warnings} warnings)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(validate(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH))
