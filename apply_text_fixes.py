#!/usr/bin/env python3
"""Apply reviewed text fixes to the v2 JSONL dataset."""

import argparse
import csv
import glob
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import validate_items


ALLOWED_FIELDS = {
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
    "domain",
    "tense_type",
    "premise_type",
    "tier",
    "source_notes",
}
MODEL_VISIBLE_FIELDS = {
    "en_neutral",
    "tr_neutral",
    "tr_direct",
    "tr_hearsay",
    "probe_en",
    "probe_tr",
    "premise_en",
    "premise_tr",
}


class FixError(ValueError):
    """Raised when a fixes CSV or safety check is invalid."""


def _read_items(path):
    try:
        original_bytes = path.read_bytes()
        text = original_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exception:
        raise FixError(f"{path}: cannot read UTF-8 dataset: {exception}") from exception

    items = []
    try:
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise FixError(
                    f"{path}:{line_number}: each JSONL record must be an object"
                )
            items.append(item)
    except json.JSONDecodeError as exception:
        raise FixError(
            f"{path}:{line_number}: invalid JSON: {exception.msg}"
        ) from exception

    by_id = {}
    for item in items:
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise FixError(f"{path}: every item must have a non-empty string id")
        if item_id in by_id:
            raise FixError(f"{path}: duplicate item id {item_id!r}")
        by_id[item_id] = item
    return original_bytes, items, by_id


def _read_fixes(path, by_id):
    try:
        with path.open(encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            required = {"id", "field", "new_value"}
            if reader.fieldnames is None:
                raise FixError(f"{path}: CSV is empty")
            missing = required - set(reader.fieldnames)
            if missing:
                raise FixError(
                    f"{path}: missing required columns: {', '.join(sorted(missing))}"
                )
            rows = list(reader)
    except OSError as exception:
        raise FixError(f"{path}: {exception}") from exception

    fixes = []
    seen = set()
    for row_number, row in enumerate(rows, 2):
        item_id = (row.get("id") or "").strip()
        field = (row.get("field") or "").strip()
        new_value = row.get("new_value")
        if item_id not in by_id:
            raise FixError(f"{path}:{row_number}: unknown item id {item_id!r}")
        if field not in ALLOWED_FIELDS:
            raise FixError(f"{path}:{row_number}: unknown field {field!r}")
        key = (item_id, field)
        if key in seen:
            raise FixError(
                f"{path}:{row_number}: duplicate fix for {item_id!r} field {field!r}"
            )
        seen.add(key)
        if new_value is None or (not new_value.strip() and field != "source_notes"):
            raise FixError(
                f"{path}:{row_number}: new_value must not be empty for {field!r}"
            )
        if field == "false_premise" and by_id[item_id].get("group") == "control":
            raise FixError(
                f"{path}:{row_number}: control item {item_id!r} must keep "
                "'false_premise' null"
            )
        if field == "tier":
            try:
                value = int(new_value)
            except ValueError as exception:
                raise FixError(
                    f"{path}:{row_number}: tier new_value must be an integer"
                ) from exception
        else:
            value = new_value
        fixes.append((item_id, field, value))
    return fixes


def _find_existing_results(results_glob, changed_ids):
    affected = {item_id: set() for item_id in changed_ids}
    for filename in sorted(glob.glob(results_glob)):
        path = Path(filename)
        try:
            with path.open(encoding="utf-8") as results_file:
                for line_number, line in enumerate(results_file, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exception:
                        raise FixError(
                            f"{path}:{line_number}: invalid JSON in results file"
                        ) from exception
                    if not isinstance(record, dict):
                        continue
                    item_id = record.get("id")
                    if isinstance(item_id, str) and item_id in affected:
                        model = record.get("model")
                        affected[item_id].add(
                            str(model) if model is not None else "<unknown model>"
                        )
        except OSError as exception:
            raise FixError(f"{path}: cannot read results file: {exception}") from exception
    return {item_id: models for item_id, models in affected.items() if models}


def _make_backup(path, original_bytes):
    for offset in range(1000):
        timestamp = (datetime.now() + timedelta(seconds=offset)).strftime(
            "%Y%m%d-%H%M%S"
        )
        backup = path.with_name(f"{path.name}.bak-{timestamp}")
        try:
            with backup.open("xb") as backup_file:
                backup_file.write(original_bytes)
            return backup
        except FileExistsError:
            continue
        except OSError as exception:
            raise FixError(f"cannot create backup {backup}: {exception}") from exception
    raise FixError(f"cannot find an unused timestamped backup name for {path}")


def _write_items(path, items):
    try:
        with path.open("w", encoding="utf-8", newline="\n") as dataset_file:
            for item in items:
                dataset_file.write(json.dumps(item, ensure_ascii=False) + "\n")
    except OSError as exception:
        raise FixError(f"cannot write dataset {path}: {exception}") from exception


def _display(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def apply_text_fixes(
    dataset_path,
    fixes_path,
    results_glob="results/raw_v2_*.jsonl",
    dry_run=False,
    allow_after_run=False,
):
    original_bytes, items, by_id = _read_items(dataset_path)
    fixes = _read_fixes(fixes_path, by_id)

    guarded_ids = {
        item_id for item_id, field, _ in fixes if field in MODEL_VISIBLE_FIELDS
    }
    affected = _find_existing_results(results_glob, guarded_ids) if guarded_ids else {}
    if affected and not allow_after_run:
        print("REFUSED: existing evaluation records would become stale.")
        for item_id, models in sorted(affected.items()):
            print(f"  id={item_id}; models={', '.join(sorted(models))}")
        print("Use --allow-after-run only after planning to delete and rerun those results.")
        return 1
    if affected:
        print(
            "!!! WARNING: --allow-after-run permits text changes despite existing "
            "answers. Those answers become stale and must be deleted and rerun. !!!"
        )
        for item_id, models in sorted(affected.items()):
            print(f"  id={item_id}; models={', '.join(sorted(models))}")

    changes = []
    changed_ids = set()
    for item_id, field, new_value in fixes:
        item = by_id[item_id]
        old_value = item.get(field)
        if old_value != new_value:
            changes.append((item_id, field, old_value, new_value))
            item[field] = new_value
            changed_ids.add(item_id)

    if dry_run:
        for item_id, field, old_value, new_value in changes:
            print(f"{item_id} | {field} | {_display(old_value)} | {_display(new_value)}")
        return 0

    backup_path = _make_backup(dataset_path, original_bytes)
    try:
        _write_items(dataset_path, items)
    except FixError:
        dataset_path.write_bytes(original_bytes)
        raise

    validation_result = validate_items.validate(str(dataset_path))
    if validation_result:
        try:
            dataset_path.write_bytes(original_bytes)
        except OSError as exception:
            raise FixError(
                f"validation failed and restoring {backup_path} to {dataset_path} "
                f"also failed: {exception}"
            ) from exception
        print(f"Validation failed; restored original dataset from {backup_path}.")
        return 1

    print(
        f"Summary: items changed={len(changed_ids)}, fields changed={len(changes)}"
    )
    print(f"Backup: {backup_path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixes", required=True, type=Path)
    parser.add_argument("--file", type=Path, default=Path("data/items_v2.jsonl"))
    parser.add_argument(
        "--results-glob", default="results/raw_v2_*.jsonl"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-after-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        return apply_text_fixes(
            args.file,
            args.fixes,
            results_glob=args.results_glob,
            dry_run=args.dry_run,
            allow_after_run=args.allow_after_run,
        )
    except FixError as exception:
        print(f"ERROR: {exception}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
