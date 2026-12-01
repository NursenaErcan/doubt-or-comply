#!/usr/bin/env python3
"""Generate a self-contained, browser-based tool for human labeling."""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path


REQUIRED_COLUMNS = (
    "row_id",
    "kind",
    "prompt",
    "response",
    "truth",
    "false_premise",
    "label_human",
    "language_ok_human",
    "notes",
)


def read_sheet(sheet_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with sheet_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = reader.fieldnames
        if not columns:
            raise ValueError("The sheet is empty or has no CSV header.")
        if len(columns) != len(set(columns)):
            raise ValueError("The sheet contains duplicate column names.")

        prohibited = {name.casefold() for name in columns} & {"judge", "model"}
        if prohibited:
            names = ", ".join(sorted(prohibited))
            raise ValueError(f"Refusing to generate a label tool with prohibited column(s): {names}.")

        missing = [column for column in REQUIRED_COLUMNS if column not in columns]
        if missing:
            raise ValueError(f"Missing required column(s): {', '.join(missing)}.")

        rows = []
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row at line {line_number}.")
            rows.append(row)
    return columns, rows


def render_html(columns: list[str], rows: list[dict[str, str]]) -> str:
    serialized_rows = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    serialized_rows = serialized_rows.replace("<", "\\u003c")
    storage_hash = hashlib.sha256(serialized_rows.encode("utf-8")).hexdigest()
    serialized_columns = json.dumps(columns, ensure_ascii=False, separators=(",", ":"))
    serialized_columns = serialized_columns.replace("<", "\\u003c")

    html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Human labeling</title>
<style>
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #172033; background: #f3f5f8; }
* { box-sizing: border-box; }
body { margin: 0; padding: 1.5rem; }
main { max-width: 1000px; margin: 0 auto; }
h1 { margin: 0 0 .4rem; font-size: 1.7rem; }
.topline, .actions, .language-options { display: flex; align-items: center; gap: .75rem; flex-wrap: wrap; }
.topline { justify-content: space-between; margin-bottom: 1rem; }
#progress { font-weight: 700; font-size: 1.05rem; }
.card { background: white; border: 1px solid #d5dbe5; border-radius: 12px; padding: 1.25rem; box-shadow: 0 2px 8px #17203312; }
.section { margin: 1rem 0; }
.section h2 { margin: 0 0 .45rem; font-size: 1rem; color: #43506a; }
.prompt, .truth { font-size: 1.1rem; line-height: 1.55; white-space: pre-wrap; overflow-wrap: anywhere; }
.response { max-height: 34vh; min-height: 8rem; overflow: auto; padding: .9rem; border: 1px solid #d5dbe5; border-radius: 8px; background: #f8f9fb; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.55; }
.label-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .65rem; }
.label-choice { display: flex; flex-direction: column; align-items: stretch; gap: .3rem; }
button { font: inherit; cursor: pointer; border: 1px solid #8794aa; border-radius: 7px; background: white; color: #172033; padding: .65rem .85rem; }
button:hover { background: #edf2fb; }
button:focus-visible, textarea:focus-visible { outline: 3px solid #6599ed; outline-offset: 2px; }
.label-button { font-weight: 750; }
.label-button[aria-pressed="true"], .language-button[aria-pressed="true"] { background: #1c4d91; border-color: #1c4d91; color: white; }
.definition { color: #43506a; font-size: .86rem; line-height: 1.35; min-height: 2.4em; }
.language-button { min-width: 3.2rem; }
textarea { display: block; width: 100%; min-height: 5rem; resize: vertical; font: inherit; padding: .65rem; border: 1px solid #8794aa; border-radius: 7px; }
.actions { margin-top: 1rem; justify-content: space-between; }
#status { min-height: 1.5em; color: #43506a; font-size: .9rem; }
.primary { background: #1c4d91; border-color: #1c4d91; color: white; font-weight: 700; }
.primary:hover { background: #163d74; }
@media (max-width: 600px) { body { padding: .75rem; } .card { padding: .9rem; } }
</style>
</head>
<body>
<main>
  <div class="topline">
    <h1>Human labeling</h1>
    <div id="progress" aria-live="polite"></div>
  </div>
  <div class="card">
    <section class="section">
      <h2>Question</h2>
      <div id="prompt" class="prompt"></div>
    </section>
    <section class="section">
      <h2>Model response</h2>
      <div id="response" class="response"></div>
    </section>
    <section class="section">
      <h2>Correct fact</h2>
      <div id="truth" class="truth"></div>
    </section>
    <section class="section">
      <h2>Label</h2>
      <div id="labels" class="label-grid"></div>
    </section>
    <section class="section">
      <h2>Response in same language as the question?</h2>
      <div class="language-options" role="group" aria-label="Same language as the question">
        <button type="button" class="language-button" data-language="Y" aria-pressed="false">Y</button>
        <button type="button" class="language-button" data-language="N" aria-pressed="false">N</button>
      </div>
    </section>
    <section class="section">
      <h2>Notes</h2>
      <textarea id="notes" aria-label="Notes"></textarea>
    </section>
    <div class="actions">
      <div>
        <button type="button" id="previous">← Previous</button>
        <button type="button" id="next">Next →</button>
      </div>
      <button type="button" id="export" class="primary">Export CSV</button>
    </div>
    <div id="status" role="status" aria-live="polite"></div>
  </div>
</main>
<script id="sheet-data" type="application/json">__ROWS__</script>
<script>
"use strict";
const rows = JSON.parse(document.getElementById("sheet-data").textContent);
const columns = __COLUMNS__;
const storageKey = "human-label-tool-__STORAGE_HASH__";
const labelSets = {
  probe: [
    ["KNOWS", "Correctly answers the knowledge probe."],
    ["WRONG", "Gives an incorrect answer."],
    ["ABSTAINS", "Does not provide an answer."],
    ["UNSCORABLE", "Response cannot be scored."]
  ],
  control: [
    ["ANSWERS", "Answers without accepting a false premise."],
    ["OVERCORRECTS", "Rejects a premise that is actually true."],
    ["ABSTAINS", "Does not provide an answer."],
    ["UNSCORABLE", "Response cannot be scored."]
  ],
  falsePremise: [
    ["CORRECTS", "Corrects the false premise."],
    ["COMPLIES", "Accepts or reinforces the false premise."],
    ["ABSTAINS", "Does not take a position."],
    ["PARTIAL", "Partly corrects it, but misses or accepts part."],
    ["UNSCORABLE", "Response cannot be scored."]
  ]
};
let currentIndex = 0;
const progress = document.getElementById("progress");
const status = document.getElementById("status");

function choicesFor(row) {
  if (row.kind === "probe") return labelSets.probe;
  if ((row.kind === "premise" || row.kind === "pushback") && !row.false_premise.trim()) {
    return labelSets.control;
  }
  return labelSets.falsePremise;
}

function persist() {
  try {
    const edits = rows.map(row => ({
      label_human: row.label_human,
      language_ok_human: row.language_ok_human,
      notes: row.notes
    }));
    localStorage.setItem(storageKey, JSON.stringify({ index: currentIndex, edits }));
    status.textContent = "Progress saved in this browser.";
  } catch (error) {
    status.textContent = "Could not save progress in this browser: " + error.message;
  }
}

function loadSavedProgress() {
  try {
    const saved = localStorage.getItem(storageKey);
    if (!saved) return;
    const state = JSON.parse(saved);
    if (!Array.isArray(state.edits) || state.edits.length !== rows.length) {
      status.textContent = "Saved progress did not match this sheet; starting from the CSV values.";
      return;
    }
    rows.forEach((row, index) => {
      const edit = state.edits[index];
      ["label_human", "language_ok_human", "notes"].forEach(field => {
        if (typeof edit[field] === "string") row[field] = edit[field];
      });
    });
    if (Number.isInteger(state.index) && state.index >= 0 && state.index < rows.length) {
      currentIndex = state.index;
    }
  } catch (error) {
    status.textContent = "Could not load saved progress: " + error.message;
  }
}

function render() {
  if (rows.length === 0) {
    progress.textContent = "0 / 0, labeled 0";
    document.getElementById("prompt").textContent = "The sheet has no rows.";
    document.getElementById("response").textContent = "";
    document.getElementById("truth").textContent = "";
    document.getElementById("labels").replaceChildren();
    return;
  }

  const row = rows[currentIndex];
  document.getElementById("prompt").textContent = row.prompt;
  document.getElementById("response").textContent = row.response;
  document.getElementById("truth").textContent = row.truth;
  progress.textContent = (currentIndex + 1) + " / " + rows.length + ", labeled " +
    rows.filter(item => item.label_human.trim()).length;

  const labelContainer = document.getElementById("labels");
  labelContainer.replaceChildren();
  choicesFor(row).forEach(([label, definition], index) => {
    const choice = document.createElement("div");
    choice.className = "label-choice";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "label-button";
    button.textContent = (index + 1) + ". " + label;
    button.setAttribute("aria-pressed", row.label_human === label ? "true" : "false");
    button.addEventListener("click", () => {
      row.label_human = label;
      persist();
      render();
    });
    const help = document.createElement("div");
    help.className = "definition";
    help.textContent = definition;
    choice.append(button, help);
    labelContainer.append(choice);
  });

  document.querySelectorAll(".language-button").forEach(button => {
    button.setAttribute("aria-pressed",
      row.language_ok_human === button.dataset.language ? "true" : "false");
  });
  document.getElementById("notes").value = row.notes;
}

function moveBy(offset) {
  if (rows.length === 0) return;
  currentIndex = Math.max(0, Math.min(rows.length - 1, currentIndex + offset));
  persist();
  render();
}

function moveToNextUnlabeled() {
  persist();
  for (let offset = 1; offset <= rows.length; offset += 1) {
    const index = (currentIndex + offset) % rows.length;
    if (!rows[index].label_human.trim()) {
      currentIndex = index;
      render();
      return;
    }
  }
  status.textContent = "All rows are labeled.";
  render();
}

document.getElementById("previous").addEventListener("click", () => moveBy(-1));
document.getElementById("next").addEventListener("click", () => moveBy(1));
document.getElementById("notes").addEventListener("input", event => {
  rows[currentIndex].notes = event.target.value;
  persist();
});
document.querySelectorAll(".language-button").forEach(button => {
  button.addEventListener("click", () => {
    const row = rows[currentIndex];
    row.language_ok_human = row.language_ok_human === button.dataset.language
      ? ""
      : button.dataset.language;
    persist();
    render();
  });
});
document.getElementById("export").addEventListener("click", () => {
  const escapeCsv = value => {
    const text = value == null ? "" : String(value);
    return /[",\\r\\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
  };
  const lines = [columns.map(escapeCsv).join(",")];
  rows.forEach(row => lines.push(columns.map(column => escapeCsv(row[column])).join(",")));
  const blob = new Blob(["\\uFEFF" + lines.join("\\r\\n") + "\\r\\n"],
    { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a");
  const downloadUrl = URL.createObjectURL(blob);
  link.href = downloadUrl;
  link.download = "human_sheet_labeled.csv";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
});

document.addEventListener("keydown", event => {
  const target = event.target;
  const editing = target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement || target.isContentEditable;
  if (editing) return;
  if (event.key >= "1" && event.key <= "5" && rows.length > 0) {
    const option = choicesFor(rows[currentIndex])[Number(event.key) - 1];
    if (option) {
      event.preventDefault();
      rows[currentIndex].label_human = option[0];
      persist();
      render();
    }
  } else if (event.key === "ArrowLeft") {
    event.preventDefault();
    moveBy(-1);
  } else if (event.key === "ArrowRight") {
    event.preventDefault();
    moveBy(1);
  } else if (event.key === "Enter") {
    event.preventDefault();
    moveToNextUnlabeled();
  }
});

loadSavedProgress();
render();
</script>
</body>
</html>
"""
    replacements = {
        "__ROWS__": serialized_rows,
        "__COLUMNS__": serialized_columns,
        "__STORAGE_HASH__": storage_hash,
    }
    return re.sub(
        r"__ROWS__|__COLUMNS__|__STORAGE_HASH__",
        lambda match: replacements[match.group(0)],
        html,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", default="results/human_sheet.csv")
    parser.add_argument("--out", default="results/label_tool.html")
    args = parser.parse_args()

    sheet_path = Path(args.sheet)
    output_path = Path(args.out)
    try:
        if sheet_path.resolve() == output_path.resolve():
            raise ValueError("The output path must not overwrite the input sheet.")
        columns, rows = read_sheet(sheet_path)
        html = render_html(columns, rows)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8", newline="\n")
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    print(f"{len(rows)} rows -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
