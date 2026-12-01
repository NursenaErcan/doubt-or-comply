#!/usr/bin/env python3
"""Apply source and human-review flag updates to the v2 JSONL dataset."""

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import validate_items


SOURCE_MODES = {"replace", "append"}
FLAG_FIELDS = {"native_check", "source_checked_by_human"}


class UpdateError(ValueError):
    """Raised when an update CSV is invalid."""


def _read_csv(path, required_columns):
    try:
        with path.open(encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                raise UpdateError(f"{path}: CSV is empty")
            missing = set(required_columns) - set(reader.fieldnames)
            if missing:
                raise UpdateError(
                    f"{path}: missing required columns: {', '.join(sorted(missing))}"
                )
            return list(reader)
    except OSError as exception:
        raise UpdateError(f"{path}: {exception}") from exception


def _load_items(path):
    try:
        original_bytes = path.read_bytes()
        text = original_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exception:
        raise UpdateError(f"{path}: cannot read UTF-8 dataset: {exception}") from exception

    items = []
    try:
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise UpdateError(
                    f"{path}:{line_number}: each JSONL record must be an object"
                )
            items.append(item)
    except json.JSONDecodeError as exception:
        raise UpdateError(
            f"{path}:{line_number}: invalid JSON: {exception.msg}"
        ) from exception

    by_id = {}
    for item in items:
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise UpdateError(f"{path}: every item must have a non-empty string id")
        if item_id in by_id:
            raise UpdateError(f"{path}: duplicate item id {item_id!r}")
        by_id[item_id] = item
    return original_bytes, items, by_id


def _parse_source_updates(path, by_id):
    rows = _read_csv(path, {"id", "mode", "urls"})
    updates = {}
    for row_number, row in enumerate(rows, 2):
        item_id = (row.get("id") or "").strip()
        if item_id not in by_id:
            raise UpdateError(f"{path}:{row_number}: unknown item id {item_id!r}")
        if item_id in updates:
            raise UpdateError(f"{path}:{row_number}: duplicate update for {item_id!r}")

        mode = (row.get("mode") or "").strip()
        if mode not in SOURCE_MODES:
            raise UpdateError(
                f"{path}:{row_number}: mode must be 'replace' or 'append'"
            )
        raw_urls = row.get("urls")
        urls = [url.strip() for url in (raw_urls or "").split(" ; ") if url.strip()]
        if not urls:
            raise UpdateError(f"{path}:{row_number}: URL list must not be empty")
        for url in urls:
            if not url.startswith(("http://", "https://")):
                raise UpdateError(
                    f"{path}:{row_number}: URL must start with http:// or https://: "
                    f"{url!r}"
                )
        updates[item_id] = {
            "mode": mode,
            "urls": urls,
            "notes": (row.get("notes") or "").strip(),
        }
    return updates


def _parse_flag_updates(path, by_id):
    if path is None:
        return []
    rows = _read_csv(path, {"id", "field", "value"})
    updates = []
    seen = set()
    for row_number, row in enumerate(rows, 2):
        item_id = (row.get("id") or "").strip()
        if item_id not in by_id:
            raise UpdateError(f"{path}:{row_number}: unknown item id {item_id!r}")
        field = (row.get("field") or "").strip()
        if field not in FLAG_FIELDS:
            raise UpdateError(f"{path}:{row_number}: unknown flag field {field!r}")
        key = (item_id, field)
        if key in seen:
            raise UpdateError(
                f"{path}:{row_number}: duplicate update for {item_id!r} field {field!r}"
            )
        seen.add(key)
        value = (row.get("value") or "").strip().lower()
        if value not in {"true", "false"}:
            raise UpdateError(
                f"{path}:{row_number}: value must be 'true' or 'false'"
            )
        updates.append((item_id, field, value == "true"))
    return updates


def _display(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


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
            raise UpdateError(f"cannot create backup {backup}: {exception}") from exception
    raise UpdateError(f"cannot find an unused timestamped backup name for {path}")


def _write_items(path, items):
    try:
        with path.open("w", encoding="utf-8", newline="\n") as dataset_file:
            for item in items:
                dataset_file.write(json.dumps(item, ensure_ascii=False) + "\n")
    except OSError as exception:
        raise UpdateError(f"cannot write dataset {path}: {exception}") from exception


def apply_updates(dataset_path, sources_path, flags_path=None, dry_run=False):
    original_bytes, items, by_id = _load_items(dataset_path)
    source_updates = _parse_source_updates(sources_path, by_id)
    flag_updates = _parse_flag_updates(flags_path, by_id)

    changes = []
    urls_added = 0
    urls_removed = 0
    changed_ids = set()
    flags_changed = 0

    for item_id, update in source_updates.items():
        item = by_id[item_id]
        old_urls = item.get("source")
        if not isinstance(old_urls, list):
            raise UpdateError(f"item {item_id!r} has a non-list 'source' field")
        if update["mode"] == "replace":
            new_urls = list(update["urls"])
        else:
            new_urls = list(old_urls)
            for url in update["urls"]:
                if url not in new_urls:
                    new_urls.append(url)

        if old_urls != new_urls:
            changes.append((item_id, "source", old_urls, new_urls))
            urls_added += sum((Counter(new_urls) - Counter(old_urls)).values())
            urls_removed += sum((Counter(old_urls) - Counter(new_urls)).values())
            item["source"] = new_urls
            changed_ids.add(item_id)

        notes = update["notes"]
        if notes and item.get("source_notes") != notes:
            old_notes = item.get("source_notes")
            changes.append((item_id, "source_notes", old_notes, notes))
            item["source_notes"] = notes
            changed_ids.add(item_id)

    for item_id, field, value in flag_updates:
        item = by_id[item_id]
        old_value = item.get(field)
        if old_value is not value:
            changes.append((item_id, field, old_value, value))
            item[field] = value
            flags_changed += 1
            changed_ids.add(item_id)

    if dry_run:
        for item_id, field, old_value, new_value in changes:
            print(
                f"{item_id} | {field} | {_display(old_value)} | {_display(new_value)}"
            )
        return 0

    backup_path = _make_backup(dataset_path, original_bytes)
    try:
        _write_items(dataset_path, items)
    except UpdateError:
        dataset_path.write_bytes(original_bytes)
        raise
    validation_result = validate_items.validate(str(dataset_path))
    if validation_result:
        try:
            dataset_path.write_bytes(original_bytes)
        except OSError as exception:
            raise UpdateError(
                f"validation failed and restoring {backup_path} to {dataset_path} "
                f"also failed: {exception}"
            ) from exception
        print(f"Validation failed; restored original dataset from {backup_path}.")
        return 1

    print(
        "Summary: "
        f"items changed={len(changed_ids)}, "
        f"URLs added={urls_added}, URLs removed={urls_removed}, "
        f"flags changed={flags_changed}"
    )
    print(f"Backup: {backup_path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--flags", type=Path)
    parser.add_argument("--file", type=Path, default=Path("data/items_v2.jsonl"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        return apply_updates(
            args.file,
            args.sources,
            flags_path=args.flags,
            dry_run=args.dry_run,
        )
    except UpdateError as exception:
        print(f"ERROR: {exception}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
