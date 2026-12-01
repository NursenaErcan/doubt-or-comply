#!/usr/bin/env python3
"""Create a CSV and browser-readable HTML sheet for native-language review."""

import argparse
import csv
import html
import json
from pathlib import Path


COLUMNS = (
    "id",
    "group",
    "mirrors",
    "tense_type",
    "tr_neutral",
    "tr_direct",
    "tr_hearsay",
    "premise_tr",
    "probe_tr",
    "ok",
    "fix_field",
    "fix_text",
    "comment",
)
REVIEW_COLUMNS = ("ok", "fix_field", "fix_text", "comment")


def make_native_review_sheet(dataset_path, output_path):
    try:
        with dataset_path.open(encoding="utf-8") as dataset_file:
            items = [
                json.loads(line)
                for line in dataset_file
                if line.strip()
            ]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exception:
        raise ValueError(f"cannot read dataset {dataset_path}: {exception}") from exception

    rows = []
    for item in items:
        row = {column: item.get(column) for column in COLUMNS if column not in REVIEW_COLUMNS}
        row.update({column: "" for column in REVIEW_COLUMNS})
        rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    html_path = output_path.with_name("native_review.html")
    headers = "".join(
        f"<th scope=\"col\">{html.escape(column)}</th>" for column in COLUMNS
    )
    body_rows = []
    for row in rows:
        cells = "".join(
            f"<td>{html.escape('' if row[column] is None else str(row[column]))}</td>"
            for column in COLUMNS
        )
        body_rows.append(f"<tr>{cells}</tr>")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Native Turkish Review</title>
<style>
body {{ font: 20px/1.5 system-ui, sans-serif; margin: 1.5rem; color: #17212b; }}
h1 {{ font-size: 1.8rem; }}
.table-wrap {{ overflow-x: auto; }}
table {{ border-collapse: collapse; min-width: 2600px; width: 100%; }}
th, td {{ border: 1px solid #bbc6d0; padding: 0.75rem; text-align: left;
  vertical-align: top; min-width: 170px; }}
th {{ background: #e8eef4; position: sticky; top: 0; }}
tbody tr:nth-child(even) {{ background: #f3f7fa; }}
tbody tr:nth-child(odd) {{ background: #fff; }}
</style>
</head>
<body>
<h1>Native Turkish Review</h1>
<div class="table-wrap">
<table>
<thead><tr>{headers}</tr></thead>
<tbody>{''.join(body_rows)}</tbody>
</table>
</div>
</body>
</html>
"""
    with html_path.open("w", encoding="utf-8", newline="\n") as html_file:
        html_file.write(page)

    print(f"CSV: {output_path}")
    print(f"HTML: {html_path}")
    return output_path, html_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("data/items_v2.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/native_review.csv"))
    args = parser.parse_args(argv)
    try:
        make_native_review_sheet(args.file, args.out)
    except ValueError as exception:
        parser.error(str(exception))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
