"""Offline integrity tests for the metadata-only publication revision."""
import contextlib
import csv
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import verify_dataset_revision


class DatasetRevisionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.data = Path(self.temporary.name)
        for name in ('items_v2.jsonl', 'FROZEN.json', 'FROZEN.metadata-v1.json', 'items_v2.experimental-freeze.jsonl'):
            shutil.copyfile(ROOT/'data'/name, self.data/name)
        csv_source = ROOT/'data/items_v2.csv'
        if not csv_source.exists():
            csv_source = ROOT/'release_bundle/data/items_v2.csv'
        shutil.copyfile(csv_source, self.data/'items_v2.csv')

    def test_original_and_revised_dataset_pass(self):
        self.assertTrue(all(line.startswith('PASS:') for line in verify_dataset_revision.verify(self.data)))

    def test_changed_truth_is_rejected_even_with_updated_manifest_hash(self):
        path = self.data/'items_v2.jsonl'
        rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
        rows[0]['truth'] = 'Unexpected altered fact'
        path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
        manifest = self.data/'FROZEN.metadata-v1.json'
        content = json.loads(manifest.read_text())
        content['file_sha256'] = verify_dataset_revision.digest(path)
        manifest.write_text(json.dumps(content),encoding='utf-8')
        checks = verify_dataset_revision.verify(self.data)
        self.assertIn('FAIL: all fields except native_check identical, including facts, premises and prompts', checks)
        self.assertIn('FAIL: current dataset SHA256 matches metadata-v1 freeze', checks)

    def test_historical_manifest_changes_are_rejected(self):
        path = self.data/'FROZEN.json'
        content = json.loads(path.read_text())
        content['created'] = 'changed'
        path.write_text(json.dumps(content),encoding='utf-8')
        self.assertIn('FAIL: historical freeze manifest SHA256 preserved', verify_dataset_revision.verify(self.data))

    def test_csv_value_changes_are_rejected(self):
        path = self.data/'items_v2.csv'
        with path.open(encoding='utf-8-sig',newline='') as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = list(reader)
        rows[0]['truth'] = 'Unexpected altered CSV fact'
        with path.open('w',encoding='utf-8-sig',newline='') as handle:
            writer = csv.DictWriter(handle,fieldnames=fields)
            writer.writeheader();writer.writerows(rows)
        self.assertIn('FAIL: CSV schema, row order and every value match current JSONL',verify_dataset_revision.verify(self.data))

    def test_malformed_manifest_fails_closed(self):
        (self.data/'FROZEN.metadata-v1.json').write_text('{}',encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(verify_dataset_revision.main(['--data-dir',str(self.data)]),1)


if __name__ == '__main__':
    unittest.main()
