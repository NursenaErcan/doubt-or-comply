#!/usr/bin/env python3
"""Scan a release bundle for likely credentials and local absolute paths."""
import re
import sys
from pathlib import Path


SUSPICIOUS_PREFIXES = (
    "evren" + "_llm_",
    "AI" + "za",
    "gsk" + "_",
    "sk" + "-",
)
BEARER_RE = re.compile(r"Bearer\s+(\S{20,})", re.IGNORECASE)
PERSONAL_PATH_RE = re.compile(r"(?i)\b[A-Z]:(?:\\|/)Users(?:\\|/)")
ASSIGNMENT_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*?)\s*$")
SENSITIVE_NAME_PARTS = ("KEY", "TOKEN", "SECRET")


def _line_is_suspicious(line):
    lowered = line.lower()
    if any(prefix.lower() in lowered for prefix in SUSPICIOUS_PREFIXES):
        return True
    if BEARER_RE.search(line) or PERSONAL_PATH_RE.search(line):
        return True
    assignment = ASSIGNMENT_RE.match(line)
    if assignment:
        name, value = assignment.groups()
        if name == name.upper() and value.strip() and any(
            part in name for part in SENSITIVE_NAME_PARTS
        ):
            return True
    return False


def scan_bundle(bundle_path):
    bundle = Path(bundle_path)
    if not bundle.is_dir():
        return [(bundle.as_posix(), 0)]
    findings = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(bundle).as_posix()
        try:
            text = path.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            findings.append((relative, 0))
            continue
        for line_number, line in enumerate(text.splitlines(), 1):
            if _line_is_suspicious(line):
                findings.append((relative, line_number))
    return findings


def main(bundle_path=None):
    bundle = Path(
        bundle_path or Path(__file__).resolve().parent / "release_bundle"
    )
    findings = scan_bundle(bundle)
    if findings:
        print("FAIL: possible secret or personal path found.")
        for relative, line_number in findings:
            print(f"{relative}:{line_number}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    argument = sys.argv[1] if len(sys.argv) > 1 else None
    if len(sys.argv) > 2:
        print("Usage: python check_release.py [bundle_directory]", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(argument))
