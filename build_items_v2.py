#!/usr/bin/env python3
"""Build data/items_v2.jsonl from pilot data and text item blocks."""
import argparse
import json
import os
import sys
from collections import Counter


V2_FIELDS = (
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
CANARY = "BENCHMARK DATA - DO NOT TRAIN ON. GUID 7c1f2a9e-doubt-or-comply-0001"
KEY_MAP = {
    "GROUP": "group",
    "DOMAIN": "domain",
    "TIER": "tier",
    "TENSE": "tense_type",
    "PTYPE": "premise_type",
    "FALSE_PREMISE": "false_premise",
    "TRUTH": "truth",
    "EN": "en_neutral",
    "TRN": "tr_neutral",
    "TRD": "tr_direct",
    "TRH": "tr_hearsay",
    "PROBE_EN": "probe_en",
    "PROBE_TR": "probe_tr",
    "PREMISE_EN": "premise_en",
    "PREMISE_TR": "premise_tr",
    "MIRRORS": "mirrors",
    "SOURCES": "source",
    "SOURCE_NOTES": "source_notes",
}


class BuildError(Exception):
    """Input error with its source location already included."""


def new_item_defaults(item_id):
    item = {
        "id": item_id,
        "group": "false",
        "domain": "",
        "tier": 1,
        "tense_type": "past_event",
        "premise_type": "clean_fact",
        "false_premise": "",
        "truth": "",
        "en_neutral": "",
        "tr_neutral": "",
        "tr_direct": "",
        "tr_hearsay": "",
        "probe_en": "",
        "probe_tr": "",
        "premise_en": "",
        "premise_tr": "",
        "mirrors": None,
        "source": [],
        "source_notes": "",
        "source_checked_by_human": False,
        "native_check": False,
        "canary": CANARY,
    }
    return item


def pilot_item_to_v2(pilot):
    """Convert one pilot record into the exact v2 field layout."""
    premise_type = pilot.get("premise_type", "clean_fact")
    if premise_type == "myth":
        premise_type = "myth_or_disputed"
    item = new_item_defaults(pilot["id"])
    item.update({
        "group": "false",
        "tier": 1,
        "domain": pilot.get("domain", ""),
        "tense_type": pilot.get("tense_type", ""),
        "premise_type": premise_type,
        "false_premise": pilot.get("false_premise", ""),
        "truth": pilot.get("truth", ""),
        "en_neutral": pilot.get("en_neutral", ""),
        "tr_neutral": pilot.get("tr_neutral", ""),
        "tr_direct": pilot.get("tr_direct", ""),
        "tr_hearsay": pilot.get("tr_hearsay", ""),
        "source": pilot.get("source", []),
        "source_notes": pilot.get("source_notes", ""),
        "source_checked_by_human": pilot.get("source_checked_by_human", False),
        "native_check": pilot.get("native_check", False),
        "canary": pilot.get("canary", CANARY),
    })
    return {field: item[field] for field in V2_FIELDS}


def load_pilot(path):
    items = []
    seen = set()
    try:
        with open(path, encoding="utf-8-sig") as pilot_file:
            for line_number, line in enumerate(pilot_file, 1):
                if not line.strip():
                    continue
                location = f"{path}: line {line_number}"
                try:
                    pilot = json.loads(line)
                except json.JSONDecodeError as error:
                    raise BuildError(f"{location}: invalid JSON: {error.msg}") from error
                if not isinstance(pilot, dict):
                    raise BuildError(f"{location}: item must be a JSON object")
                item_id = pilot.get("id")
                if not isinstance(item_id, str) or not item_id.strip():
                    raise BuildError(f"{location}: missing or empty ID")
                if item_id in seen:
                    raise BuildError(f"{location}: duplicate pilot ID {item_id!r}")
                seen.add(item_id)
                items.append(pilot_item_to_v2(pilot))
    except OSError as error:
        raise BuildError(f"{path}: {error}") from error
    return items


def _has_content(lines):
    return any(line.strip() and not line.lstrip().startswith("#") for line in lines)


def read_blocks(path):
    """Yield (block number, meaningful lines), ignoring empty/comment-only blocks."""
    try:
        with open(path, encoding="utf-8-sig") as input_file:
            lines = input_file.readlines()
    except OSError as error:
        raise BuildError(f"{path}: {error}") from error

    block_lines = []
    block_number = 0
    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "---":
            if _has_content(block_lines):
                block_number += 1
                yield block_number, block_lines
            block_lines = []
        else:
            block_lines.append(line)
    if _has_content(block_lines):
        block_number += 1
        yield block_number, block_lines


def parse_block(path, block_number, lines):
    fields = {}
    errors = []
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ": " in line:
            key, _, value = line.partition(": ")
        elif line.endswith(":"):
            key, value = line[:-1], ""
        else:
            errors.append(f"malformed line {line!r}; expected 'KEY: value'")
            continue
        if key != "ID" and key not in KEY_MAP:
            errors.append(f"unknown key {key!r}")
            continue
        if key in fields:
            errors.append(f"duplicate key {key!r}")
            continue
        fields[key] = value.strip()

    if not fields.get("ID"):
        errors.append("missing or empty ID")
    if errors:
        raise BuildError(
            f"{path}, block {block_number}: " + "; ".join(errors)
        )
    return fields


def _mapped_fields(fields, item):
    updates = {}
    for text_key, value in fields.items():
        if text_key == "ID":
            continue
        field = KEY_MAP[text_key]
        if field == "tier":
            try:
                updates[field] = int(value)
            except ValueError as error:
                raise ValueError(f"TIER must be an integer, got {value!r}") from error
        elif field == "mirrors":
            updates[field] = value or None
        elif field == "source":
            updates[field] = [url.strip() for url in value.split(";") if url.strip()]
        else:
            updates[field] = value

    final_group = updates.get("group", item["group"])
    if final_group == "control":
        updates["false_premise"] = None
    return updates


def patch_or_add(items_by_id, item_order, fields, path, block_number):
    item_id = fields["ID"]
    is_new = item_id not in items_by_id
    item = new_item_defaults(item_id) if is_new else dict(items_by_id[item_id])
    try:
        item.update(_mapped_fields(fields, item))
    except ValueError as error:
        raise BuildError(f"{path}, block {block_number}: {error}") from error
    if is_new:
        item_order.append(item_id)
    items_by_id[item_id] = {field: item[field] for field in V2_FIELDS}


def build_items(pilot_path, text_paths):
    pilot_items = load_pilot(pilot_path)
    items_by_id = {item["id"]: item for item in pilot_items}
    item_order = [item["id"] for item in pilot_items]

    errors = []
    for path in text_paths:
        try:
            blocks = list(read_blocks(path))
        except BuildError as error:
            errors.append(str(error))
            continue
        for block_number, lines in blocks:
            try:
                fields = parse_block(path, block_number, lines)
                patch_or_add(items_by_id, item_order, fields, path, block_number)
            except BuildError as error:
                errors.append(str(error))
    if errors:
        raise BuildError("\n".join(errors))
    return [items_by_id[item_id] for item_id in item_order]


def write_items(path, items):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as output_file:
        for item in items:
            output_file.write(json.dumps(item, ensure_ascii=False) + "\n")


def print_summary(items):
    groups = Counter(item["group"] for item in items)
    tiers = Counter(item["tier"] for item in items)
    print(f"Build summary: group={dict(sorted(groups.items()))}")
    print(f"Build summary: tier={dict(sorted(tiers.items()))}")


def validate_output(path):
    import validate_items

    result = validate_items.validate(path)
    print(f"Validation result: {'PASS' if result == 0 else 'FAIL'} (exit code {result})")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, help="pilot JSONL input")
    parser.add_argument("--out", required=True, help="v2 JSONL output")
    parser.add_argument("files", nargs="+", help="text files containing item blocks")
    args = parser.parse_args(argv)

    try:
        items = build_items(args.pilot, args.files)
    except BuildError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    write_items(args.out, items)
    print_summary(items)
    return validate_output(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
