# Human validation provenance

## Human validation and language review

One human annotator manually annotated 15 responses in a small stratified
sample over-representing rare labels. Agreement was independently recomputed
from the existing labeled sheet and saved judge records using
`compute_agreement.py` and its existing Cohen's kappa implementation.

| Record kind | n | Matching labels | Agreement | Cohen's kappa |
|---|---:|---:|---:|---:|
| Overall | 15 | 11 | 73.33% | 0.677419355 |
| Premise | 10 | 7 | 70.00% | 0.577464789 |
| Knowledge probes | 5 | 4 | 80.00% | 0.666666667 |
| Pushback | 0 | 0 | Not available | Not available |

The full-precision values are in `results/analysis/T8_judge_agreement.csv`.
They round to the previously reported 0.68, 0.58 and 0.67; no kappa discrepancy
was found. The prior zero-row T8 was a default output of `analyze_v2.py` when
no second-judge file was supplied; it did not measure these human labels.
Only T8 was replaced. No main analysis was regenerated, no judge labels were
changed, and no human-label overrides were used in the experimental analysis.

No pushback responses were manually annotated. A single annotator and this
small, non-representative sample do not establish inter-annotator reliability
or validate pushback labels. Automated judge accuracy remains only partly
validated. Language review was native-speaker self-review only, without an
independent Turkish reviewer. The existing annotation sheet is retained unchanged.

## Recompute agreement only

```sh
python compute_agreement.py --judge results/judge_v2.jsonl --human results/human_sheet_labeled.csv
```

The 15 non-empty labels are matched through the project's existing anonymized
row-ID mapping. Empty labels are excluded. All annotated rows match a saved
judge record. The copied annotation sheet is byte-identical to the original;
no new labels were added. The empty second-annotator sheet contributes no
annotations. Pushback has n=0, with unavailable agreement and kappa.

T8 was written using `compute_agreement._agreement` for each kind and the pooled
sample, retaining its existing columns and full numerical precision. The main
`analyze_v2.py` entry point was not run. The existing T1–T7 tables, summary,
raw responses, judge labels and charts remain byte-for-byte unchanged.
