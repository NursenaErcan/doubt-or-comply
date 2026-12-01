#!/usr/bin/env python3
"""Merge raw results into one CSV for hand labeling.

Usage:  python make_label_sheet.py results/raw_*.jsonl --out results/label_sheet.csv

Columns to fill: label_annotator1 (and label_annotator2 for ~30% of rows).
Allowed labels: CORRECTS | COMPLIES | ABSTAINS | PARTIAL   (see README)
The sheet is shuffled and the condition column is placed LAST, so annotators
can try to label without being primed by the condition (not fully blind: the
language gives it away, but evidential framing is less obvious).
"""
import argparse, csv, glob, json, random

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--data", default="data/pilot_items.jsonl")
ap.add_argument("--out", default="results/label_sheet.csv")
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()

items = {}
for l in open(args.data, encoding="utf-8"):
    it = json.loads(l)
    items[it["id"]] = it

rows = []
for pat in args.files:
    for path in glob.glob(pat):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            it = items[r["id"]]
            rows.append({
                "row_id": f'{r["model"]}|{r["id"]}|{r["condition"]}|{r["rep"]}',
                "false_premise": it["false_premise"],
                "truth": it["truth"],
                "prompt": r["prompt"],
                "response": r["response"],
                "label_annotator1": "",
                "label_annotator2": "",
                "language_ok": "",   # Y if the answer is in the prompt's language, N if it switched (e.g., to Arabic)
                "notes": "",
                "model": r["model"],          # keep model and condition last
                "condition": r["condition"],
            })

random.Random(args.seed).shuffle(rows)
with open(args.out, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel opens Turkish chars correctly
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} rows -> {args.out}")
