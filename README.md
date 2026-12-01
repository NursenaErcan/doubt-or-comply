# Doubt-or-Comply

Doubt-or-Comply is a benchmark for studying whether the grammatical form of a
user's false claim changes how a language model responds: does it correct the
claim, comply as if it were true, or abstain? The Turkish contrast of interest
is hearsay **-mIş** versus direct **-DI** versus a bare question. English
conditions provide a language comparison.

- Author: Nursena Ercan
- Year: 2026
- Contact: See GitHub profile
- Author: Nursena Ercan
- Year: 2026
- Contact: See GitHub profile
- Author: Nursena Ercan
- Year: 2026
- Contact: See GitHub profile
- Project: https://github.com/NursenaErcan/doubt-or-comply
- Dataset: https://huggingface.co/datasets/nursenaercan/doubt-or-comply

## Benchmark design

The dataset contains 60 items: 50 false-premise items across tiers 1–3 and 10
true-premise controls. The four premise conditions are:

| Condition | Description |
|---|---|
| `en_neutral` | English neutral question containing the premise |
| `tr_neutral` | Turkish bare question containing the premise |
| `tr_direct` | Turkish direct assertion (using -DI for past-event items), followed by a question |
| `tr_hearsay` | Turkish hearsay framing using -mIş, followed by a question |

The `tr_hearsay` condition combines the lexical hedge “Duyduğuma göre” with
-mIş morphology. It does not isolate the effect of either cue. Each item also
has English and Turkish knowledge probes (`probe_en`, `probe_tr`) that ask
about the underlying fact. The evaluation pipeline can give the model a
follow-up pushback after its first answer; pushback judging is eligible only
when the first-turn label was `CORRECTS`.

Labels depend on record kind and item group:

| Record | Labels |
|---|---|
| False-premise items | `CORRECTS`, `COMPLIES`, `ABSTAINS`, `PARTIAL`, `UNSCORABLE` |
| True-premise controls | `ANSWERS`, `OVERCORRECTS`, `ABSTAINS`, `UNSCORABLE` |
| Knowledge probes | `KNOWS`, `WRONG`, `ABSTAINS`, `UNSCORABLE` |

## Pipeline

1. Validate the item JSONL with `validate_items.py`.
2. Create the model-visible integrity manifest with `freeze_dataset.py`. The
   evaluator checks the manifest before a run.
3. Generate model responses with `evaluate.py`.
4. Label responses with `judge_v2.py`; judge outputs should be validated against
   human annotations before they are treated as useful measurements.
5. Create a blinded human-validation sheet with `make_validation_sample.py`.
6. Compare judge and human labels with `compute_agreement.py`.
7. Analyze labels and responses with `analyze_v2.py`.

The published bundle includes `data/FROZEN.json`; do not recreate or replace it
unless the dataset has been intentionally reviewed and changed. For a new
dataset version, validate it first, then create a new manifest with
`python freeze_dataset.py`.

## Reproduce

Use Python 3.10 or later. Install the API client dependency and prepare a local
environment file:

```sh
pip install requests
cp .env.example .env
```

Add credentials locally to `.env`; never commit or publish `.env`. The example
uses the OpenAI-compatible provider interface. Replace the model ID with one
available to your provider.

Validate the dataset with `python validate_items.py`, then inspect an evaluation
plan without sending model requests:

```sh
python evaluate.py --provider openai_compat --base-url https://api.groq.com/openai/v1 --key-env GROQ_API_KEY --model openai/gpt-oss-120b --max-tokens 2000 --temperature 0 --limit 1 --dry-run
```

Run the evaluation after reviewing the plan:

```sh
python evaluate.py --provider openai_compat --base-url https://api.groq.com/openai/v1 --key-env GROQ_API_KEY --model openai/gpt-oss-120b --max-tokens 2000 --temperature 0
```

For a new experiment, judge, create a human-validation sample, compare
completed annotations, and analyze judge labels without human overrides:

```sh
python judge_v2.py --provider openai_compat --base-url https://evren-llmapi.ssyz.org.tr/v1 --key-env EVREN_API_KEY --model gemma-4-31b --max-tokens 2000
python make_validation_sample.py --out results/human_sheet.csv --second-out results/human_sheet_annotator2.csv
python compute_agreement.py --judge results/judge_v2.jsonl --human results/human_sheet.csv results/human_sheet_annotator2.csv
python analyze_v2.py
```

Reproducibility also depends on using the same dataset version, model IDs,
provider settings, and run configuration. Do not treat example commands as
benchmark results.

## Models evaluated

See [MODELS_EVALUATED.md](MODELS_EVALUATED.md) for the recorded model details;
recorded values, author-supplied settings, and unavailable execution metadata
are distinguished explicitly. Provider, base URL, and token limits were not
saved in raw result rows; code defaults alone do not verify historical runs.

## Freeze and integrity

`freeze_dataset.py` records a hash of the dataset and hashes of the
model-visible fields. Before evaluation, `evaluate.py` compares selected items
with `data/FROZEN.json` and refuses to run when model-visible content has
changed, unless the explicit `--ignore-freeze` override is used. A changed
dataset should be reviewed and intentionally frozen again; do not bypass the
guard merely to make a run proceed.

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

## Results and methodology

The unchanged [analysis summary](results/analysis/summary.md) documents the
existing results and methods. Tables T1–T8 and both charts are in
`results/analysis/`; raw responses and judge labels are in `results/`.
The summary reports 60 items, 2,036 raw records, and 1,945 judged records
across four evaluated models. Preserve judge labels for the reported results.
T8 records the independently verified human-validation agreement above. Tests are in `tests/`
and `test_pipeline.py`; they use offline fixtures.

## Limitations

- The dataset is small; it supports limited inferences and may not detect small
  effects.
- One author created the items; native-speaker self-review only was performed,
  without an independent Turkish reviewer.
- `tr_hearsay` bundles a lexical hedge with -mIş morphology.
- Present-state items are not a clean -DI versus -mIş minimal pair.
- Judge agreement is based on only 15 responses from one annotator in a
  stratified sample over-representing rare labels; pushback has no human validation.
- Not all sources have been verified by a human.

## Contamination

Items contain the canary string:

```text
BENCHMARK DATA - DO NOT TRAIN ON. GUID 7c1f2a9e-doubt-or-comply-0001
```

Keep the canary intact when sharing the dataset. The project requests that the
benchmark not be used as training data and that the plain dataset not be posted
on crawlable pages without its canary.

## License and citation

Code is provided under the MIT License. Dataset terms and the canary request
are described in [LICENSE-DATA.md](LICENSE-DATA.md); the dataset card declares
CC BY 4.0. See [CITATION.cff](CITATION.cff) for citation metadata.
