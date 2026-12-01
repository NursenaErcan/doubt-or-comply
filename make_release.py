#!/usr/bin/env python3
"""Copy the explicitly approved project files into a new release bundle."""
import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path


def _excluded(source):
    if source.is_symlink():
        return True
    name = source.name.lower()
    if name == ".env" or "key" in name or "secret" in name:
        return True
    if ".bak" in name:
        return True
    if name.startswith("items_v2.final-"):
        return True
    if "__pycache__" in {part.lower() for part in source.parts}:
        return True
    parts = [part.lower() for part in source.parts]
    if any(parts[index:index + 2] == ["results", "archive"]
           for index in range(len(parts) - 1)):
        return True
    return False


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ; ".join(
            json.dumps(part, ensure_ascii=False) if isinstance(part, (dict, list))
            else str(part)
            for part in value
        )
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def _export_csv(dataset_path, csv_path):
    items = []
    with dataset_path.open(encoding="utf-8") as source_file:
        for line_number, line in enumerate(source_file, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {dataset_path} line {line_number}: {error.msg}"
                ) from error
            if not isinstance(item, dict):
                raise ValueError(
                    f"Expected an object in {dataset_path} line {line_number}"
                )
            items.append(item)

    fields = []
    for item in items:
        for field in item:
            if field not in fields:
                fields.append(field)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for item in items:
            writer.writerow({field: _csv_value(item.get(field)) for field in fields})


def _read_jsonl(path):
    records = []
    with path.open(encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} line {line_number}: {error.msg}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object in {path} line {line_number}")
            records.append(record)
    return records


def _record_date(record):
    timestamp = record.get("ts", record.get("timestamp"))
    if not timestamp:
        return None
    try:
        return datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(str(timestamp)[:10])
        except ValueError:
            return None


def _cell(value):
    return str(value).replace("|", r"\|").replace("\n", " ")


def _models_evaluated(root, items):
    expected = {
        "premise": 4 * len(items),
        "probe": 2 * len(items),
        "pushback": 4 * sum(item.get("group") == "false" for item in items),
    }
    results_dir = root / "results"
    models = defaultdict(list)
    raw_files = sorted(results_dir.glob("raw_v2_*.jsonl")) if results_dir.is_dir() else []
    for path in raw_files:
        fallback_model = path.stem.removeprefix("raw_v2_")
        records = _read_jsonl(path)
        if not records:
            models[fallback_model]
        for record in records:
            model = str(record.get("model") or fallback_model)
            models[model].append(record)

    lines = [
        "# Models evaluated",
        "",
        "| Model | Provider | Premise (actual / expected) | Probe (actual / expected) | Pushback (actual / expected) | Temperature (as recorded) | First date | Last date | max_tokens (fill in by hand) | provider/base URL (fill in by hand) |",
        "|---|---|---:|---:|---:|---|---|---|---|---|",
    ]
    for model in sorted(models):
        records = models[model]
        counts = Counter(record.get("kind", "<missing>") for record in records)
        temperatures = {
            json.dumps(record["temperature"], ensure_ascii=False, sort_keys=True)
            for record in records
            if "temperature" in record
        }
        temperature_text = ", ".join(sorted(temperatures)) if temperatures else "not recorded"
        dates = sorted(
            item_date for item_date in (_record_date(record) for record in records)
            if item_date is not None
        )
        first_date = dates[0].isoformat() if dates else "not recorded"
        last_date = dates[-1].isoformat() if dates else "not recorded"
        lines.append(
            "| "
            + " | ".join(
                [
                    _cell(model),
                    "unknown",
                    f"{counts.get('premise', 0)} / {expected['premise']}",
                    f"{counts.get('probe', 0)} / {expected['probe']}",
                    f"{counts.get('pushback', 0)} / {expected['pushback']}",
                    _cell(temperature_text),
                    first_date,
                    last_date,
                    "",
                    "",
                ]
            )
            + " |"
        )
    if not models:
        lines.append("| No model records found | unknown | — | — | — | — | — | — |  |  |")

    lines.extend(
        [
            "",
            "Records are append-only, failed calls are never saved, and incomplete "
            "runs are reported as incomplete rather than hidden.",
            "",
            "## Judge models",
            "",
        ]
    )
    judge_rows = defaultdict(Counter)
    judge_files = (
        sorted(results_dir.glob("judge_v2*.jsonl")) if results_dir.is_dir() else []
    )
    for path in judge_files:
        for record in _read_jsonl(path):
            judge_model = str(record.get("judge_model") or "<unknown>")
            kind = str(record.get("kind") or "<missing>")
            label = str(record.get("label") or "<missing>")
            judge_rows[judge_model][(kind, label)] += 1
    if judge_rows:
        lines.extend(
            [
                "| Judge model | Kind | Label | Rows |",
                "|---|---|---|---:|",
            ]
        )
        for judge_model in sorted(judge_rows):
            for (kind, label), count in sorted(judge_rows[judge_model].items()):
                lines.append(
                    f"| {_cell(judge_model)} | {_cell(kind)} | {_cell(label)} | {count} |"
                )
    else:
        lines.append("No judge records found.")
    lines.append("")
    return "\n".join(lines)


def build_release(project_root=None, bundle_path=None, refresh=False):
    root = Path(project_root or Path(__file__).resolve().parent).resolve()
    bundle = Path(bundle_path or root / "release_bundle").resolve()
    if bundle.exists() and not refresh:
        raise FileExistsError(
            f"Refusing to overwrite existing release output directory: {bundle}"
        )
    if bundle.exists() and not bundle.is_dir():
        raise NotADirectoryError(f"Release output path is not a directory: {bundle}")
    dataset = root / "data" / "items_v2.jsonl"
    if not dataset.is_file():
        raise FileNotFoundError(f"Required dataset not found: {dataset}")

    files = {}

    def add(source, destination):
        source = Path(source)
        if source.is_file() and not _excluded(source):
            destination = Path(destination)
            existing = files.get(destination)
            if existing is not None and existing != source:
                raise ValueError(f"Release path collision: {destination}")
            files[destination] = source

    for source in sorted(root.glob("*.py")):
        add(source, Path(source.name))
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        for source in sorted(tests_dir.rglob("*.py")):
            add(source, source.relative_to(root))

    for relative in (
        Path("data/items_v2.jsonl"),
        Path("data/FROZEN.json"),
        Path(".env.example"),
        Path(".gitignore"),
    ):
        add(root / relative, relative)

    release_dir = root / "release"
    if release_dir.is_dir():
        release_files = list(release_dir.glob("*.md"))
        release_files.extend(
            release_dir / name
            for name in ("LICENSE", "CITATION.cff", "requirements.txt")
        )
        for source in sorted(release_files):
            add(source, Path(source.name))

    results_dir = root / "results"
    if results_dir.is_dir():
        for pattern in ("raw_v2_*.jsonl", "judge_v2*.jsonl"):
            for source in sorted(results_dir.glob(pattern)):
                add(source, source.relative_to(root))
        analysis_dir = results_dir / "analysis"
        if analysis_dir.is_dir():
            for source in sorted(analysis_dir.rglob("*")):
                if source.is_file():
                    add(source, source.relative_to(root))

    csv_destination = Path("data/items_v2.csv")
    models_destination = Path("MODELS_EVALUATED.md")
    if bundle.is_dir():
        expected = set(files) | {csv_destination, models_destination}
        unexpected = [
            path.relative_to(bundle).as_posix()
            for path in bundle.rglob("*")
            if path.is_file() and path.relative_to(bundle) not in expected
        ]
        if unexpected:
            raise ValueError(
                "Refusing to refresh bundle containing unrecognized files: "
                + ", ".join(sorted(unexpected))
            )

    for destination, source in sorted(files.items(), key=lambda entry: entry[0].as_posix()):
        target = bundle / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    if (results_dir / "analysis").is_dir():
        (bundle / "results" / "analysis").mkdir(parents=True, exist_ok=True)

    _export_csv(dataset, bundle / csv_destination)
    (bundle / models_destination).write_text(
        _models_evaluated(root, _read_jsonl(dataset)),
        encoding="utf-8",
        newline="\n",
    )
    copied = [
        (path.relative_to(bundle).as_posix(), path.stat().st_size)
        for path in sorted(bundle.rglob("*"))
        if path.is_file()
    ]
    return copied


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_directory", nargs="?")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="refresh a previously generated bundle without deleting files",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parent
    bundle = Path(args.bundle_directory) if args.bundle_directory else root / "release_bundle"
    try:
        copied = build_release(root, bundle, refresh=args.refresh)
    except (OSError, ValueError) as error:
        print(f"Release build failed: {error}", file=sys.stderr)
        return 1
    print(f"Release bundle: {Path(bundle).resolve()}")
    for relative, size in copied:
        print(f"{relative} — {size} bytes")
    print(f"Total files: {len(copied)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
