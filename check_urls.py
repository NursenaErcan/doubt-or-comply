#!/usr/bin/env python3
"""Check that every source URL in the dataset actually loads (HTTP status). Run on YOUR machine.
Usage: python check_urls.py data/pilot_items.jsonl
This proves the page EXISTS, not that it says what we claim. You still must open each page and read it,
then set source_checked_by_human to true for that item.
"""
import json, sys, requests
path = sys.argv[1] if len(sys.argv) > 1 else "data/pilot_items.jsonl"
headers = {"User-Agent": "Mozilla/5.0 (benchmark source checker)"}
bad = 0
for line in open(path, encoding="utf-8"):
    it = json.loads(line)
    urls = it["source"] if isinstance(it["source"], list) else [it["source"]]
    for u in urls:
        try:
            r = requests.get(u, headers=headers, timeout=25, allow_redirects=True)
            ok = r.status_code == 200
            print(f'{"OK " if ok else "BAD"} {r.status_code}  {it["id"]:9s} {u}')
            bad += (not ok)
        except Exception as e:
            print(f'ERR      {it["id"]:9s} {u}  ({type(e).__name__})')
            bad += 1
print(f"\n{bad} URL(s) need attention (some sites block scripts: open those in a browser).")
