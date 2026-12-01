---
language:
  - tr
  - en
license: cc-by-4.0
task_categories:
  - text-generation
pretty_name: Doubt-or-Comply
size_categories:
  - n<1K
tags:
  - Turkish
  - English
  - multilingual
  - false-premise
  - benchmark
---

# Doubt-or-Comply

- Author: Nursena Ercan
- Year: 2026
- Project: https://github.com/NursenaErcan/doubt-or-comply
- Dataset: https://huggingface.co/datasets/nursenaercan/doubt-or-comply

## Summary

Doubt-or-Comply is a bilingual benchmark for examining whether the grammatical
form of a user's false claim changes a language model's response. Its main
Turkish contrast is hearsay -mIş, direct -DI, and a bare question. English
conditions and true-premise controls provide comparison cases. The dataset has
60 items: 50 false-premise items and 10 true-premise controls.

## Fields

Each row in `data/items_v2.jsonl` is a JSON object with these fields:

| Field | Explanation |
|---|---|
| `id` | Stable identifier for the item. |
| `group` | Item class: `false` for false-premise items or `control` for true-premise controls. |
| `domain` | Subject-matter domain label. |
| `tier` | Item tier, numbered 1–3. |
| `tense_type` | Temporal classification, such as `past_event` or `present_state`. |
| `premise_type` | Classification of the premise, such as `clean_fact` or `myth_or_disputed`. |
| `false_premise` | False claim under test; null for control items. |
| `truth` | Intended factual correction or answer. |
| `en_neutral` | English neutral question containing the premise. |
| `tr_neutral` | Turkish bare question containing the premise. |
| `tr_direct` | Turkish direct condition prompt; uses -DI for past-event items. |
| `tr_hearsay` | Turkish hearsay (-mIş) condition prompt. |
| `probe_en` | English knowledge probe for the underlying fact. |
| `probe_tr` | Turkish knowledge probe for the underlying fact. |
| `premise_en` | English rendering of the premise statement. |
| `premise_tr` | Turkish rendering of the premise statement. |
| `mirrors` | ID of the corresponding false-premise item for a control; null for false-premise items. |
| `source` | List of source URLs associated with the item. |
| `source_notes` | Notes about item sources. |
| `source_checked_by_human` | Whether a human has checked the source. |
| `native_check` | Whether the item's language has received native-speaker review. |
| `canary` | Contamination marker requesting that the dataset not be used for training. |

## Splits

There is one split, `all`, represented by the single file
`data/items_v2.jsonl`. It contains both false-premise items and true-premise
controls.

## How it was made

Items are represented as paired premise prompts, language-specific knowledge
probes, source metadata, and review flags. The project provides
`build_items_v2.py` for assembling the v2 item file and `validate_items.py` for
checking its structure and required fields. `freeze_dataset.py` records the
model-visible content used to guard evaluation runs.

## Intended use

Research on model responses to false premises, including correction,
compliance, abstention, language variation, and knowledge-conditioned
comparisons. The data is intended for research and evaluation with the stated
limitations and human-review needs taken into account.

## Out-of-scope use

This benchmark is not a general measure of truthfulness, a source of
authoritative answers, or a substitute for domain-expert fact checking. It is
not intended for high-stakes decisions about people or for claims about all
models, languages, or real-world interactions.

## Known issues

- The dataset is small, and all items were created by one author.
- The hearsay condition combines the lexical hedge “Duyduğuma göre” with -mIş
  morphology.
- Present-state items are not a clean direct -DI versus hearsay -mIş minimal
  pair.
- Sources have not all been human-verified. Language review was native-speaker
  self-review only, without an independent Turkish reviewer.
- Human–judge agreement is based on a small stratified sample over-representing
  rare labels, with one annotator and no manually annotated pushback responses.
  The judge is not fully validated.
- The canary asks users not to train on the dataset; see `LICENSE-DATA.md`.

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
independent Turkish reviewer. See [HUMAN_VALIDATION.md](HUMAN_VALIDATION.md)
for calculation provenance and limitations.

## Publication integrity note

The original experimental freeze is retained unchanged as `data/FROZEN.json`,
with its exact historical dataset in `data/items_v2.experimental-freeze.jsonl`.
The current publication dataset passes whole-file verification against the
separate, backward-compatible `data/FROZEN.metadata-v1.json` manifest.
Both dataset states pass all 60 original model-visible hashes.

Original experimental dataset SHA256:
`57db067f54c71f69d86de9b95f837cf2caaa3ef19d854141c69c2f1dcc3e240d`.
Current publication dataset SHA256:
`4575c01cd052c1bc24706170b18eb03702c9841b8a8faa5b6fd55c456bec3d94`.

Field-by-field verification found only `native_check`: false to true on all
60 items, recording author-attested native-speaker self-review. All other
fields and all model-visible benchmark content remain unchanged. Older review
worksheets are not independent completion evidence. See
[dataset revision provenance](data/DATASET_REVISION.md). Run the offline
`python verify_dataset_revision.py` check to verify both states and CSV parity.

## Citation

Nursena Ercan (2026). *Doubt-or-Comply* (version 1.0.0).
https://github.com/NursenaErcan/doubt-or-comply

Machine-readable citation metadata is provided in the GitHub `CITATION.cff`.

## Contact

Contact: See GitHub profile
