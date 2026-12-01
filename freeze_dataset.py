#!/usr/bin/env python3
"""Validate and create a manifest of the benchmark's model-visible content."""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import validate_items
from freeze_check import model_visible_hash


def freeze_dataset(dataset_path, output_path, force=False):
    if validate_items.validate(str(dataset_path)):
        print("Freeze refused: dataset validation reported errors.")
        return 1
    if output_path.exists() and not force:
        print(f"Freeze refused: {output_path} already exists; use --force to replace it.")
        return 1

    try:
        file_bytes = dataset_path.read_bytes()
        text = file_bytes.decode("utf-8")
        items = [
            json.loads(line)
            for line in text.splitlines()
            if line.strip()
        ]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exception:
        print(f"Freeze failed: cannot read dataset {dataset_path}: {exception}", file=sys.stderr)
        return 1

    manifest = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "item_count": len(items),
        "file_sha256": hashlib.sha256(file_bytes).hexdigest(),
        "model_visible_hash": {
            item["id"]: model_visible_hash(item)
            for item in items
        },
    }
    try:
        with output_path.open("w", encoding="utf-8", newline="\n") as manifest_file:
            json.dump(manifest, manifest_file, ensure_ascii=False, indent=2)
            manifest_file.write("\n")
    except OSError as exception:
        print(f"Freeze failed: cannot write {output_path}: {exception}", file=sys.stderr)
        return 1

    print(
        f"Frozen {len(items)} items: file_sha256={manifest['file_sha256']}; "
        f"manifest={output_path}"
    )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("data/items_v2.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/FROZEN.json"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    return freeze_dataset(args.file, args.out, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
