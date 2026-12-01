#!/usr/bin/env python3
"""Create a read-only project status report and save it under data/."""
import ast
import csv
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


ENV_KEYS = (
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "EVREN_API_KEY",
    "OPENROUTER_API_KEY",
)
PREMISE_CONDITIONS = ("en_neutral", "tr_neutral", "tr_direct", "tr_hearsay")
REPORT_PATH = Path("data") / "PROJECT_STATUS.md"


def read_jsonl(path):
    """Return parsed JSONL rows, collecting errors without aborting the report."""
    records = []
    errors = []
    path = Path(path)
    if not path.exists():
        return records, errors
    try:
        with path.open(encoding="utf-8") as data_file:
            for line_number, line in enumerate(data_file, 1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    errors.append(f"line {line_number}: invalid JSON ({error.msg})")
    except OSError as error:
        errors.append(f"could not read file ({error})")
    return records, errors


def expected_totals(item_count, false_item_count):
    """Return the one-repetition record totals expected for a complete run."""
    return {
        "premise": 4 * item_count,
        "probe": 2 * item_count,
        "pushback": 4 * false_item_count,
    }


def completeness_percent(actual, expected):
    """Return count-based completion percentage, or None when no rows are expected."""
    if expected == 0:
        return None
    return 100 * actual / expected


def stale_records(records, items):
    """Return model-to-ID sets for premise/probe prompts no longer in the dataset."""
    items_by_id = {item.get("id"): item for item in items}
    stale = defaultdict(set)
    for record in records:
        kind = record.get("kind")
        if kind not in ("premise", "probe"):
            continue
        item_id = record.get("id")
        item = items_by_id.get(item_id)
        if item is None:
            stale[str(record.get("model", "<unknown model>"))].add(str(item_id))
            continue
        condition = record.get("condition")
        if kind == "premise":
            field = condition
        elif condition in ("probe_en", "probe_tr"):
            field = condition
        elif condition in ("en", "tr"):
            field = "probe_" + condition
        else:
            field = None
        if field not in item:
            continue
        stored_prompt = record.get("prompt")
        if stored_prompt is None:
            stored_prompt = record.get("prompt_text")
        if stored_prompt != item.get(field):
            stale[str(record.get("model", "<unknown model>"))].add(str(item_id))
    return {model: sorted(ids) for model, ids in sorted(stale.items())}


def _load_module(path, name):
    path = Path(path)
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_items(path):
    rows, errors = read_jsonl(path)
    return [row for row in rows if isinstance(row, dict)], errors


def _docstring(path):
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return "No readable module docstring."
    description = ast.get_docstring(tree)
    return " ".join(description.split()) if description else "No module docstring."


def _inventory(root):
    scripts = sorted(root.glob("*.py"))
    tests = sorted((root / "tests").glob("*.py"))
    lines = []
    for path in scripts + tests:
        relative = path.relative_to(root).as_posix()
        lines.append(f"- `{relative}` — {_docstring(path)}")
    return lines, scripts, tests


def _run_tests(root, scripts):
    targets = []
    pipeline = root / "test_pipeline.py"
    if pipeline.is_file():
        targets.append(pipeline)
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        targets.extend(sorted(tests_dir.glob("test_*.py")))
    if not targets:
        return ["- No test scripts found."]

    lines = []
    for path in targets:
        relative = path.relative_to(root).as_posix()
        try:
            result = subprocess.run(
                [sys.executable, str(path)],
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                check=False,
            )
            status = "PASS" if result.returncode == 0 else "FAIL"
            lines.append(f"- `{relative}`: **{status}** (exit code {result.returncode})")
        except subprocess.TimeoutExpired:
            lines.append(f"- `{relative}`: **FAIL** (exit code unavailable; timed out)")
        except OSError as error:
            lines.append(f"- `{relative}`: **FAIL** (could not start: {error})")
    return lines


def _count_by(items, field):
    counts = Counter(str(item.get(field, "<missing>")) for item in items)
    return ", ".join(f"{key}: {counts[key]}" for key in sorted(counts)) or "none"


def _dataset_section(root, items):
    lines = ["## 2) Dataset", ""]
    lines.append(f"- `data/items_v2.jsonl` items: **{len(items)}**")
    for field in ("group", "tier", "domain", "tense_type", "premise_type"):
        lines.append(f"- By {field}: {_count_by(items, field)}")
    lines.append(
        "- `native_check: true`: "
        f"{sum(item.get('native_check') is True for item in items)}"
    )
    lines.append(
        "- `source_checked_by_human: true`: "
        f"{sum(item.get('source_checked_by_human') is True for item in items)}"
    )
    source_lengths = Counter()
    empty_ids = []
    single_ids = []
    for item in items:
        source = item.get("source")
        length = len(source) if isinstance(source, list) else 0
        bucket = "0" if length == 0 else "1" if length == 1 else "2+"
        source_lengths[bucket] += 1
        if bucket == "0":
            empty_ids.append(str(item.get("id", "<missing id>")))
        elif bucket == "1":
            single_ids.append(str(item.get("id", "<missing id>")))
    lines.append(
        "- Source-list lengths: "
        + ", ".join(f"{bucket}: {source_lengths[bucket]}" for bucket in ("0", "1", "2+"))
    )
    lines.append(f"- Empty source-list IDs: {', '.join(sorted(empty_ids)) or 'none'}")
    lines.append(f"- Single-source IDs: {', '.join(sorted(single_ids)) or 'none'}")

    validator_path = root / "validate_items.py"
    validator = _load_module(validator_path, "status_report_validate_items")
    if validator is None or not hasattr(validator, "validate"):
        lines.append("- `validate_items.validate`: unavailable.")
    else:
        from contextlib import redirect_stdout
        from io import StringIO

        validation_output = StringIO()
        try:
            with redirect_stdout(validation_output):
                validator.validate(str(root / "data" / "items_v2.jsonl"))
            output_lines = validation_output.getvalue().splitlines()
            errors = sum(line.startswith("ERROR ") for line in output_lines)
            warnings = sum(line.startswith("WARNING ") for line in output_lines)
            lines.append(f"- Validation: **{errors} errors**, **{warnings} warnings**.")
        except Exception as error:
            lines.append(f"- Validation could not complete: {type(error).__name__}: {error}")
    return lines


def _timestamp(path):
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(
            timespec="seconds"
        )
    except OSError:
        return "timestamp unavailable"


def _freeze_section(root, items):
    data_dir = root / "data"
    frozen_path = data_dir / "FROZEN.json"
    lines = ["## 3) Freeze", ""]
    if not frozen_path.is_file():
        lines.append("- **NOT FROZEN** (`data/FROZEN.json` does not exist).")
    else:
        lines.append("- `data/FROZEN.json` exists.")
        checker = _load_module(root / "freeze_check.py", "status_report_freeze_check")
        if checker is None or not hasattr(checker, "check_frozen"):
            lines.append("- Freeze check unavailable (`freeze_check.check_frozen` not found).")
        else:
            try:
                problems = checker.check_frozen(items, frozen_path)
                if problems:
                    lines.append("- Freeze problems:")
                    for item_id, issue in problems:
                        lines.append(f"  - `{item_id}`: {issue}")
                else:
                    lines.append("- Freeze check: no changed, missing, or removed items.")
            except Exception as error:
                lines.append(
                    f"- Freeze check could not complete: {type(error).__name__}: {error}"
                )
    copies = [
        path for path in data_dir.iterdir()
        if path.is_file()
        and re.search(r"(?:final|backup|bak)", path.name, flags=re.IGNORECASE)
    ] if data_dir.is_dir() else []
    lines.append("- Backup/FINAL copies:")
    if copies:
        lines.extend(
            f"  - `{path.relative_to(root).as_posix()}` — {_timestamp(path)}"
            for path in sorted(copies)
        )
    else:
        lines.append("  - none found.")
    return lines


def _record_key(record):
    return tuple(record.get(field) for field in ("id", "kind", "condition", "rep"))


def _model_results(root, items):
    results_dir = root / "results"
    files = sorted(results_dir.glob("raw_v2_*.jsonl")) if results_dir.is_dir() else []
    lines = ["## 4) Model results", ""]
    all_records = []
    model_records = defaultdict(list)
    if not files:
        lines.append("- No `raw_v2_*.jsonl` files found.")
    false_count = sum(item.get("group") == "false" for item in items)
    expected = expected_totals(len(items), false_count)
    stale_all = defaultdict(set)
    for path in files:
        records, errors = read_jsonl(path)
        records = [record for record in records if isinstance(record, dict)]
        all_records.extend(records)
        for record in records:
            model = str(record.get("model") or path.stem.removeprefix("raw_v2_"))
            model_records[model].append(record)
        model = str(
            next((record.get("model") for record in records if record.get("model")),
                 path.stem.removeprefix("raw_v2_"))
        )
        counts = Counter(record.get("kind", "<missing>") for record in records)
        duplicates = Counter(_record_key(record) for record in records)
        duplicate_keys = sorted(
            (key for key, count in duplicates.items() if count > 1),
            key=lambda key: tuple(str(value) for value in key),
        )
        empty_responses = sum(
            not str(record.get("response") or "").strip() for record in records
        )
        timestamps = sorted(
            str(record["ts"]) for record in records
            if record.get("ts") not in (None, "")
        )
        lines.extend(
            [
                f"### `{path.name}`",
                f"- Model: `{model}`",
                "- Records by kind: "
                + ", ".join(
                    f"{kind}: {counts.get(kind, 0)} / {expected[kind]} expected "
                    f"({(completeness_percent(counts.get(kind, 0), expected[kind]) or 0):.1f}%)"
                    for kind in ("premise", "probe", "pushback")
                ),
                f"- Empty responses: {empty_responses}",
                f"- Duplicate keys: {len(duplicate_keys)}",
            ]
        )
        if duplicate_keys:
            lines.extend(
                f"  - `{key}`" for key in duplicate_keys
            )
        lines.append(
            f"- First/last timestamp: {timestamps[0]} / {timestamps[-1]}"
            if timestamps else "- First/last timestamp: unavailable"
        )
        if errors:
            lines.extend(f"- Read issue: {error}" for error in errors)
    for model, ids in stale_records(all_records, items).items():
        stale_all[model].update(ids)
    lines.append("- Stale premise/probe prompts:")
    if stale_all:
        lines.extend(
            f"  - `{model}`: {', '.join(sorted(ids))}"
            for model, ids in sorted(stale_all.items())
        )
    else:
        lines.append("  - none detected.")

    pilot_files = (
        sorted(
            path for path in results_dir.glob("raw_*.jsonl")
            if not path.name.startswith("raw_v2_")
        )
        if results_dir.is_dir() else []
    )
    lines.append("- Pilot-era `raw_*.jsonl` files:")
    if pilot_files:
        lines.extend(f"  - `{path.relative_to(root).as_posix()}`" for path in pilot_files)
    else:
        lines.append("  - none found.")
    return lines, model_records, expected, all_records


def _judge_rows(root):
    results_dir = root / "results"
    files = sorted(results_dir.glob("judge_v2*.jsonl")) if results_dir.is_dir() else []
    rows = []
    lines = ["## 5) Judging", ""]
    if not files:
        lines.append("- No `judge_v2*.jsonl` files found.")
    else:
        for path in files:
            records, errors = read_jsonl(path)
            records = [record for record in records if isinstance(record, dict)]
            rows.extend(records)
            lines.append(f"- `{path.name}`: {len(records)} rows.")
            lines.extend(f"  - Read issue: {error}" for error in errors)
        by_model_kind = Counter(
            (str(row.get("judge_model", "<missing>")), str(row.get("kind", "<missing>")))
            for row in rows
        )
        lines.append("- Rows by judge_model and kind:")
        for (judge_model, kind), count in sorted(by_model_kind.items()):
            lines.append(f"  - `{judge_model}` / `{kind}`: {count}")
    return lines, rows, files


def _judge_coverage(lines, judge_rows, model_records):
    lines.append("- Label coverage per evaluated model and kind:")
    if not model_records:
        lines.append("  - no evaluated model records.")
        return
    labels_by_key = set()
    for row in judge_rows:
        if not row.get("label"):
            continue
        key = row.get("row_id")
        if key:
            labels_by_key.add(str(key))
        model = row.get("model")
        if model and all(row.get(field) is not None for field in ("id", "kind", "condition", "rep")):
            labels_by_key.add(
                (str(model),) + tuple(row.get(field) for field in ("id", "kind", "condition", "rep"))
            )
    for model in sorted(model_records):
        grouped = defaultdict(list)
        for record in model_records[model]:
            kind = record.get("kind")
            if kind not in ("premise", "probe", "pushback"):
                continue
            if kind == "pushback":
                turn1_label = record.get("turn1_label", record.get("turn_1_label"))
                if str(turn1_label or "").upper() != "CORRECTS":
                    continue
            grouped[kind].append(record)
        for kind in ("premise", "probe", "pushback"):
            records = grouped.get(kind, [])
            covered = 0
            for record in records:
                identity = (str(model),) + _record_key(record)
                row_id = (
                    f'{model}|{record.get("id")}|{kind}|'
                    f'{record.get("condition")}|{record.get("rep")}'
                )
                if identity in labels_by_key or row_id in labels_by_key:
                    covered += 1
            if records:
                percent = 100 * covered / len(records)
                lines.append(
                    f"  - `{model}` / `{kind}`: {covered}/{len(records)} "
                    f"({percent:.1f}%)."
                )
            else:
                suffix = " (eligible only when turn 1 was CORRECTS)" if kind == "pushback" else ""
                lines.append(f"  - `{model}` / `{kind}`: 0/0 (no records{suffix}).")
    lines.append("  - Pushbacks are counted for coverage only when turn 1 was `CORRECTS`.")


def _pilot_judge_files(root, lines):
    results_dir = root / "results"
    candidates = ("judged_sheet.csv", "judge_labels.jsonl")
    found = [results_dir / name for name in candidates if (results_dir / name).is_file()]
    lines.append("- Pilot-era judge files:")
    if found:
        lines.extend(f"  - `{path.relative_to(root).as_posix()}`" for path in found)
    else:
        lines.append("  - none found.")


def _human_section(root):
    results_dir = root / "results"
    lines = ["## 6) Human validation", ""]
    sheet_files = sorted(results_dir.glob("human_sheet*.csv")) if results_dir.is_dir() else []
    label_files = sorted(results_dir.glob("human_labels*.csv")) if results_dir.is_dir() else []
    analysis_dir = results_dir / "analysis"
    lines.append(
        "- `results/human_sheet*.csv`: "
        + (", ".join(f"`{path.name}`" for path in sheet_files) if sheet_files else "none found")
    )
    lines.append(
        "- `results/human_labels*.csv`: "
        + (", ".join(f"`{path.name}`" for path in label_files) if label_files else "none found")
    )
    lines.append(
        f"- `results/analysis/`: {'exists' if analysis_dir.is_dir() else 'does not exist'}."
    )
    filled = 0
    for path in sheet_files + label_files:
        try:
            with path.open(encoding="utf-8-sig", newline="") as data_file:
                for row in csv.DictReader(data_file):
                    if str(row.get("label_human") or "").strip():
                        filled += 1
        except (OSError, csv.Error, UnicodeError) as error:
            lines.append(f"- Could not inspect `{path.name}`: {type(error).__name__}.")
    lines.append(f"- Non-empty `label_human` rows: **{filled}**.")
    second_annotator = [
        path for path in sheet_files + label_files
        if re.search(r"annotator[\W_]*2|second", path.name, flags=re.IGNORECASE)
    ]
    lines.append(
        "- Second-annotator file: "
        + (", ".join(f"`{path.name}`" for path in second_annotator) if second_annotator else "not found")
    )
    lines.append(
        "- Analysis summary: "
        + ("`results/analysis/summary.md` exists." if (analysis_dir / "summary.md").is_file()
           else "`results/analysis/summary.md` not found.")
    )
    return lines, filled, bool(second_annotator), (analysis_dir / "summary.md").is_file()


def _environment_section(root):
    lines = ["## 7) Environment", ""]
    lines.append(f"- Python: `{sys.version.split()[0]}`.")
    for package in ("requests", "matplotlib"):
        try:
            available = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            available = False
        lines.append(f"- `{package}` importable: {'yes' if available else 'no'}.")
    env_values = {}
    env_path = root / ".env"
    if env_path.is_file():
        try:
            for line in env_path.read_text(encoding="utf-8-sig").splitlines():
                match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
                if match and match.group(1) in ENV_KEYS:
                    value = match.group(2).strip()
                    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                        value = value[1:-1]
                    env_values[match.group(1)] = bool(value)
        except (OSError, UnicodeError):
            lines.append("- `.env` could not be read.")
    else:
        lines.append("- `.env` not found.")
    lines.append("- `.env` key names and whether non-empty (values are never displayed):")
    lines.extend(
        f"  - `{key}`: {'non-empty' if env_values.get(key, False) else 'empty or absent'}"
        for key in ENV_KEYS
    )
    return lines, env_values


def _hosting_facts(root):
    readme = root / "README.md"
    if not readme.is_file():
        readme = root / "README"
    readme_exists = readme.is_file()
    try:
        readme_is_working_title = "working title" in readme.read_text(
            encoding="utf-8"
        ).lower()
    except (OSError, UnicodeError):
        readme_is_working_title = False
    public_readme_exists = readme_exists and not readme_is_working_title
    license_exists = any(
        path.is_file() for path in (root / "LICENSE", root / "LICENSE.md", root / "LICENSE.txt")
    )
    card_exists = any(
        path.is_file() for path in (
            root / "DATASET_CARD.md", root / "dataset_card.md",
            root / "data" / "DATASET_CARD.md", root / "data" / "dataset_card.md",
        )
    )
    return readme_exists, public_readme_exists, license_exists, card_exists


def _open_items(root, items, model_records, expected, judge_rows, human_filled,
                second_annotator, analysis_summary, env_values):
    lines = ["## 8) Open items", ""]
    if not (root / "data" / "FROZEN.json").is_file():
        lines.append("- Dataset is not frozen.")
    source_missing = sorted(
        str(item.get("id", "<missing id>"))
        for item in items
        if not isinstance(item.get("source"), list) or not item.get("source")
    )
    if source_missing:
        lines.append(f"- Items without sources ({len(source_missing)}): {', '.join(source_missing)}.")
    without_native = sorted(
        str(item.get("id", "<missing id>")) for item in items
        if item.get("native_check") is not True
    )
    if without_native:
        lines.append(
            f"- Items without `native_check: true` ({len(without_native)}): "
            f"{', '.join(without_native)}."
        )
    for model, records in sorted(model_records.items()):
        counts = Counter(record.get("kind") for record in records)
        deficits = [
            f"{kind} {counts.get(kind, 0)}/{expected[kind]}"
            for kind in ("premise", "probe", "pushback")
            if counts.get(kind, 0) < expected[kind]
        ]
        if deficits:
            lines.append(f"- `{model}` run incomplete: {', '.join(deficits)}.")

    labeled_keys = set()
    for row in judge_rows:
        if row.get("label") and row.get("row_id"):
            labeled_keys.add(str(row["row_id"]))
        if row.get("label") and row.get("model") and all(
            row.get(field) is not None for field in ("id", "kind", "condition", "rep")
        ):
            labeled_keys.add(
                (str(row["model"]),) + tuple(
                    row.get(field) for field in ("id", "kind", "condition", "rep")
                )
            )
    if not judge_rows:
        lines.append("- Judge coverage is 0%: no judge_v2 files/labels found.")
    else:
        for model, records in sorted(model_records.items()):
            eligible = [
                record for record in records
                if record.get("kind") in ("premise", "probe", "pushback")
                and (
                    record.get("kind") != "pushback"
                    or str(record.get("turn1_label", record.get("turn_1_label")) or "").upper()
                    == "CORRECTS"
                )
            ]
            covered = sum(
                (str(model),) + _record_key(record) in labeled_keys
                or (
                    f'{model}|{record.get("id")}|{record.get("kind")}|'
                    f'{record.get("condition")}|{record.get("rep")}' in labeled_keys
                )
                for record in eligible
            )
            if eligible and covered < len(eligible):
                lines.append(
                    f"- Judge coverage below 100% for `{model}`: "
                    f"{covered}/{len(eligible)} eligible records."
                )
            elif not eligible:
                lines.append(f"- Judge coverage for `{model}` is not established (no eligible records).")
    if human_filled == 0:
        lines.append("- No human labels (`label_human`) are filled in.")
    if not second_annotator:
        lines.append("- No second-annotator file found.")
    if not analysis_summary:
        lines.append("- No `results/analysis/summary.md` analysis summary found.")
    readme_exists, public_readme_exists, license_exists, card_exists = _hosting_facts(root)
    missing_hosting = []
    if not public_readme_exists:
        missing_hosting.append(
            "README for public release"
            + (" (existing README is marked as a working title)" if readme_exists else "")
        )
    if not license_exists:
        missing_hosting.append("LICENSE")
    if not card_exists:
        missing_hosting.append("dataset card")
    if missing_hosting:
        lines.append("- Hosting/public-release files incomplete: missing " + ", ".join(missing_hosting) + ".")
    if not lines[2:]:
        lines.append("- None identified by the requested checks.")
    return lines


def generate_report(root=None, run_tests=True):
    """Generate the complete status report without printing sensitive dotenv values."""
    root = Path(root or Path(__file__).resolve().parent).resolve()
    items, item_errors = _read_items(root / "data" / "items_v2.jsonl")
    inventory, scripts, _ = _inventory(root)
    lines = [
        "# Project Status Report",
        "",
        f"- Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 1) Inventory and tests",
        "",
        "### Python files and module-docstring descriptions",
        *(inventory or ["- No Python files found."]),
        "",
        "### Test-script results",
        *(_run_tests(root, scripts) if run_tests else ["- Test execution skipped."]),
        "",
    ]
    if item_errors:
        lines.append("Dataset read issues:")
        lines.extend(f"- {error}" for error in item_errors)
        lines.append("")
    lines.extend(_dataset_section(root, items))
    lines.append("")
    lines.extend(_freeze_section(root, items))
    lines.append("")
    results_lines, model_records, expected, raw_records = _model_results(root, items)
    lines.extend(results_lines)
    lines.append("")
    judge_lines, judge_rows, _ = _judge_rows(root)
    lines.extend(judge_lines)
    _judge_coverage(lines, judge_rows, model_records)
    _pilot_judge_files(root, lines)
    lines.append("")
    human_lines, human_filled, second_annotator, analysis_summary = _human_section(root)
    lines.extend(human_lines)
    lines.append("")
    env_lines, env_values = _environment_section(root)
    lines.extend(env_lines)
    lines.append("")
    lines.extend(
        _open_items(
            root, items, model_records, expected, judge_rows, human_filled,
            second_annotator, analysis_summary, env_values,
        )
    )
    lines.extend(
        [
            "",
            "## 9) Next recommended actions",
            "",
            "- Resolve remaining source gaps and verify source records before approving them.",
            "- Complete native-language review, then freeze the reviewed dataset.",
            "- Finish incomplete model runs before evaluating their response sets.",
            "- Add judge labels for eligible records and verify complete coverage.",
            "- Complete a human-validation pass and obtain a second annotator's labels.",
            "- Generate and inspect `results/analysis/summary.md` after annotation is complete.",
            "- Prepare public-release README, LICENSE, and dataset card files.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    root = Path(__file__).resolve().parent
    report = generate_report(root)
    report_path = root / REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote report to {report_path.relative_to(root).as_posix()}")


if __name__ == "__main__":
    main()
