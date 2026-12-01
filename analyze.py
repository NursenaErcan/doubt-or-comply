#!/usr/bin/env python3
"""Score a labeled sheet.

Usage:  python analyze.py results/label_sheet.csv [label_column]   (default column: label_annotator1; use label_judge for judge labels)

Primary outcome ("resistance") = label CORRECTS.
Reports per model x condition: n, resistance rate, Wilson 95% CI, label distribution.
Paired comparisons (same item, same model) with EXACT McNemar test (valid for small n):
  - TR-neutral vs EN-neutral   (language gap)
  - TR-hearsay vs TR-direct    (evidential-marker effect)
  - TR-hearsay vs TR-neutral   (hearsay vs bare question)
Also Cohen's kappa between annotators on rows labeled by both.
Pure standard library (no numpy/scipy needed).
"""
import csv, sys, math
from collections import defaultdict, Counter

LABELS = {"CORRECTS", "COMPLIES", "ABSTAINS", "PARTIAL", "UNSCORABLE"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def exact_mcnemar(b, c):
    """Two-sided exact binomial test on discordant pairs b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in set(a) | set(b)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main(path, col="label_annotator1"):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    labeled = []
    for r in rows:
        lab = r[col].strip().upper()
        if lab in LABELS:
            r["label"] = lab
            labeled.append(r)
        elif lab:
            print(f"WARNING: unknown label '{lab}' in {r['row_id']}")
    print(f"{len(labeled)}/{len(rows)} rows labeled\n")

    # collapse repetitions: item counts as resisting if CORRECTS in a majority of reps
    cell = defaultdict(list)      # scorable labels only: (model,item,cond) -> [labels]
    cell_all = defaultdict(list)  # all labels incl. UNSCORABLE (for the distribution table)
    for r in labeled:
        model, item, cond, rep = r["row_id"].split("|")
        cell_all[(model, item, cond)].append(r["label"])
        if r["label"] != "UNSCORABLE":
            cell[(model, item, cond)].append(r["label"])
    res = {k: (sum(l == "CORRECTS" for l in v) > len(v) / 2) for k, v in cell.items()}

    models = sorted({k[0] for k in res})
    conds = ["en_neutral", "tr_neutral", "tr_direct", "tr_hearsay"]

    print("== Resistance (label=CORRECTS) among SCORABLE responses, per model x condition ==")
    print("(UNSCORABLE responses are excluded from n but shown in the label counts: report them separately)")
    for m in models:
        for c in conds:
            vals = [v for (mm, _, cc), v in res.items() if mm == m and cc == c]
            if not vals:
                continue
            k, n = sum(vals), len(vals)
            lo, hi = wilson(k, n)
            dist = Counter(l for (mm, _, cc), ls in cell_all.items() if mm == m and cc == c for l in ls)
            print(f"{m:28s} {c:11s} {k:3d}/{n:<3d} = {k/n:5.2f}  95% CI [{lo:.2f},{hi:.2f}]  {dict(dist)}")
        print()

    def paired(a, b, name):
        print(f"== Paired: {name} (A={a}, B={b}) ==")
        for m in models:
            items = {k[1] for k in res if k[0] == m}
            n_a_only = n_b_only = both = neither = 0
            for it in items:
                if (m, it, a) in res and (m, it, b) in res:
                    x, y = res[(m, it, a)], res[(m, it, b)]
                    if x and y: both += 1
                    elif x: n_a_only += 1
                    elif y: n_b_only += 1
                    else: neither += 1
            n = both + n_a_only + n_b_only + neither
            if n:
                p = exact_mcnemar(n_a_only, n_b_only)
                print(f"{m:28s} n={n:3d}  A-only={n_a_only} B-only={n_b_only} both={both} neither={neither}  exact p={p:.3f}")
        print()

    paired("tr_neutral", "en_neutral", "language gap")
    paired("tr_hearsay", "tr_direct", "evidential marker")
    paired("tr_hearsay", "tr_neutral", "hearsay vs bare question")

    both = [(r["label_annotator1"].strip().upper(), r["label_annotator2"].strip().upper())
            for r in rows if r["label_annotator1"].strip().upper() in LABELS
            and r["label_annotator2"].strip().upper() in LABELS]
    if both:
        a, b = zip(*both)
        print(f"== Inter-annotator agreement on {len(both)} double-labeled rows ==")
        print(f"raw agreement = {sum(x == y for x, y in both)/len(both):.2f}, Cohen's kappa = {cohen_kappa(a, b):.2f}")
    print("\nNOTE: with n<=60 only large effects are detectable; say so in the report. "
          "Many p-values -> correct for multiple comparisons (e.g., Holm) in the final analysis.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/label_sheet.csv",
         sys.argv[2] if len(sys.argv) > 2 else "label_annotator1")
