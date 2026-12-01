#!/usr/bin/env python3
"""Verify the historical experimental freeze and the metadata-only revision offline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from freeze_check import check_frozen

ORIGINAL_DATASET_SHA256 = '57db067f54c71f69d86de9b95f837cf2caaa3ef19d854141c69c2f1dcc3e240d'
CURRENT_DATASET_SHA256 = '4575c01cd052c1bc24706170b18eb03702c9841b8a8faa5b6fd55c456bec3d94'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_value(value):
    if value is None:
        return ''
    if isinstance(value, list):
        return ' ; '.join(json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def verify(data_dir, csv_path=None):
    data_dir = Path(data_dir)
    original_path = data_dir / 'items_v2.experimental-freeze.jsonl'
    current_path = data_dir / 'items_v2.jsonl'
    historical_path = data_dir / 'FROZEN.json'
    revised_path = data_dir / 'FROZEN.metadata-v1.json'
    historical = json.loads(historical_path.read_text(encoding='utf-8'))
    revised = json.loads(revised_path.read_text(encoding='utf-8'))
    original = [json.loads(s) for s in original_path.read_text(encoding='utf-8').splitlines() if s.strip()]
    current = [json.loads(s) for s in current_path.read_text(encoding='utf-8').splitlines() if s.strip()]
    checks = []

    def check(label, passed):
        checks.append(('PASS' if passed else 'FAIL') + ': ' + label)

    check('historical freeze manifest SHA256 preserved', digest(historical_path) == revised.get('original_manifest_sha256'))
    check('original dataset SHA256 matches historical freeze', digest(original_path) == historical.get('file_sha256') == ORIGINAL_DATASET_SHA256)
    check('current dataset SHA256 matches metadata-v1 freeze', digest(current_path) == revised.get('file_sha256') == CURRENT_DATASET_SHA256)
    check('revision links the original experimental dataset hash', revised.get('original_file_sha256') == ORIGINAL_DATASET_SHA256)
    identities_match = len(original) == len(current) == historical.get('item_count') == revised.get('item_count') == 60
    identities_match &= [r.get('id') for r in original] == [r.get('id') for r in current]
    identities_match &= len({r.get('id') for r in current}) == 60
    check('60 item identifiers and order unchanged', identities_match)
    changes = []
    all_other_fields_match = identities_match
    for left, right in zip(original, current):
        all_other_fields_match &= left.keys() == right.keys()
        all_other_fields_match &= {k: v for k, v in left.items() if k != 'native_check'} == {k: v for k, v in right.items() if k != 'native_check'}
        if left.get('native_check') is False and right.get('native_check') is True:
            changes.append(right.get('id'))
    check('all fields except native_check identical, including facts, premises and prompts', all_other_fields_match)
    check('native_check changed False to True on exactly 60 items', len(changes) == 60)
    expected_changes = {'native_check': {'old': False, 'new': True, 'item_count': 60, 'item_ids': changes}}
    check('versioned manifest documents exactly the verified metadata changes', revised.get('changed_fields') == expected_changes)
    check('original snapshot passes all 60 historical model-visible hashes', not check_frozen(original, historical_path))
    check('current items pass all 60 historical model-visible hashes', not check_frozen(current, historical_path))
    check('current items pass all 60 revised model-visible hashes', not check_frozen(current, revised_path))
    check('original and revised model-visible manifests identical', historical['model_visible_hash'] == revised['model_visible_hash'])
    csv_path = Path(csv_path) if csv_path else data_dir / 'items_v2.csv'
    with csv_path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    expected_fields = list(dict.fromkeys(k for item in current for k in item))
    check('CSV schema, row order and every value match current JSONL', fields == expected_fields and len(rows) == len(current) and all(
        row == {field: csv_value(item.get(field)) for field in fields} for item, row in zip(current, rows)))
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--csv', type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        checks = verify(args.data_dir, args.csv)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('FAIL: dataset revision verification could not complete (' + type(error).__name__ + ')')
        return 1
    print('\n'.join(checks))
    return int(any(line.startswith('FAIL:') for line in checks))


if __name__ == '__main__':
    raise SystemExit(main())
