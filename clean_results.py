#!/usr/bin/env python3
"""Remove failed/empty records from raw result files so a rerun retries them.
Usage: python clean_results.py results/raw_gemini-3.5-flash.jsonl
"""
import json, sys
for path in sys.argv[1:]:
    keep, dropped = [], 0
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["response"].startswith("[ERROR") or not r["response"].strip():
            dropped += 1
        else:
            keep.append(line)
    open(path, "w", encoding="utf-8").writelines(keep)
    print(f"{path}: kept {len(keep)}, removed {dropped} failed records")
