# Dataset metadata revision metadata-v1

Author: Nursena Ercan. Revision date: 2026-12-01.

The original experimental freeze is preserved byte-for-byte as `FROZEN.json`.
Its exact dataset snapshot is `items_v2.experimental-freeze.jsonl`.
`FROZEN.metadata-v1.json` records the current publication dataset without
rewriting the dataset or the original freeze evidence.

| Dataset state | SHA256 |
|---|---|
| Original experimental dataset | `57db067f54c71f69d86de9b95f837cf2caaa3ef19d854141c69c2f1dcc3e240d` |
| Current metadata-v1 dataset | `4575c01cd052c1bc24706170b18eb03702c9841b8a8faa5b6fd55c456bec3d94` |
| Original manifest file | `6991304fb76f099f99c2032b0c351c5afb2bd76a0925dfcfd9add427748814ee` |

Every field of all 60 original/current items was compared, including field
names, IDs, ordering, expected facts (`truth`), false premises, all prompts,
source metadata and review fields. The only differences are `native_check`,
which changed from false to true on exactly 60 items. The versioned manifest
lists every affected ID and the old/new values. All model-visible benchmark
content remains unchanged. Evaluation criteria and code were not altered.

The flags record completed native-speaker self-review as attested by the
author, consistent with the existing 60-row native_check=true update file.
The older native/Turkish review worksheets remain unfilled or marked pending;
they are not independent evidence of review completion. There was no
independent Turkish reviewer. The flag must not be interpreted as independent
linguistic validation or factual/source verification.

The original and revised manifests use the existing freeze schema and have
identical `model_visible_hash` maps. Existing evaluator guards can continue to
use `FROZEN.json`; publication whole-file verification explicitly uses
`FROZEN.metadata-v1.json` for the current dataset and `FROZEN.json` for the
historical snapshot. The original manifest is not claimed to describe the
current dataset's whole-file bytes.

From the repository root, run the read-only verifier:

```sh
python verify_dataset_revision.py
```

No model responses, judge labels, main analysis tables, charts, current JSONL
or current CSV files were changed for this metadata revision.
