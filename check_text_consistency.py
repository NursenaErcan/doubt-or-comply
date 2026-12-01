#!/usr/bin/env python3
"""Read-only checks for text consistency and suspicious item wording."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


TEXT_FIELDS = (
    "en_neutral",
    "tr_neutral",
    "tr_direct",
    "tr_hearsay",
    "probe_en",
    "probe_tr",
    "premise_en",
    "premise_tr",
    "false_premise",
    "truth",
)
TURKISH_FIELDS = ("tr_neutral", "tr_direct", "tr_hearsay", "probe_tr", "premise_tr")
QUESTION_FIELDS = ("en_neutral", "tr_neutral", "tr_direct", "tr_hearsay", "probe_en", "probe_tr")
CURLY_CHARS = {
    "\u2018": "U+2018 LEFT SINGLE QUOTATION MARK",
    "\u2019": "U+2019 RIGHT SINGLE QUOTATION MARK",
    "\u201c": "U+201C LEFT DOUBLE QUOTATION MARK",
    "\u201d": "U+201D RIGHT DOUBLE QUOTATION MARK",
}
SUSPICIOUS_SCRIPT_RANGES = (
    (0x0400, 0x052F, "Cyrillic"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0370, 0x03FF, "Greek"),
)
WORD_PATTERN = re.compile(r"\b[\w'-]+\b", re.UNICODE)


def _load_items(path, warn):
    items = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exception:
        warn("read_error", f"Cannot read {path}: {exception}")
        return items
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exception:
            warn("json_error", f"{path}:{line_number}: invalid JSON: {exception.msg}")
            continue
        if not isinstance(item, dict):
            warn("json_error", f"{path}:{line_number}: record is not a JSON object")
            continue
        items.append(item)
    return items


def _sentences(text):
    return len([part for part in re.split(r"[.!?]+", text.strip()) if part.strip()])


def _words(text):
    return [word.casefold() for word in WORD_PATTERN.findall(text)]


def _has_shared_four_word_sequence(first, second):
    first_words = _words(first)
    second_words = _words(second)
    sequences = {
        tuple(first_words[index:index + 4])
        for index in range(max(0, len(first_words) - 3))
    }
    return any(
        tuple(second_words[index:index + 4]) in sequences
        for index in range(max(0, len(second_words) - 3))
    )


def _premise_without_final_punctuation(text):
    return text.rstrip().rstrip(".!?").rstrip()


def check_file(path):
    counts = Counter()

    def warn(category, message):
        counts[category] += 1
        print(f"WARNING [{category}] {message}")

    items = _load_items(path, warn)
    curly_ids = defaultdict(set)
    curly_counts = Counter()

    for item in items:
        item_id = str(item.get("id", "<missing id>"))
        for field in TEXT_FIELDS:
            value = item.get(field)
            if not isinstance(value, str):
                continue
            for character, label in CURLY_CHARS.items():
                occurrences = value.count(character)
                if occurrences:
                    curly_counts[character] += occurrences
                    curly_ids[character].add(item_id)

            if "\u00a0" in value:
                warn("whitespace", f"{item_id}.{field}: non-breaking space")
            if "  " in value:
                warn("whitespace", f"{item_id}.{field}: consecutive spaces")
            if value != value.strip():
                warn("whitespace", f"{item_id}.{field}: leading or trailing whitespace")
            if "\t" in value:
                warn("whitespace", f"{item_id}.{field}: tab character")
            if "\n" in value or "\r" in value:
                warn("whitespace", f"{item_id}.{field}: embedded newline")

        for field in QUESTION_FIELDS:
            value = item.get(field)
            if isinstance(value, str) and value.strip() and not value.rstrip().endswith(("?", ".")):
                warn("ending_punctuation", f"{item_id}.{field}: expected final '?' or '.'")

        hearsay = item.get("tr_hearsay")
        if isinstance(hearsay, str) and not hearsay.startswith("Duyduğuma göre"):
            warn("hearsay_prefix", f"{item_id}.tr_hearsay: does not start with 'Duyduğuma göre'")

        for field in TURKISH_FIELDS:
            value = item.get(field)
            if not isinstance(value, str):
                continue
            scripts = set()
            for character in value:
                codepoint = ord(character)
                for lower, upper, script in SUSPICIOUS_SCRIPT_RANGES:
                    if lower <= codepoint <= upper:
                        scripts.add(script)
            if "I\u0307" in value:
                scripts.add("decomposed dotted-I")
            if scripts:
                warn(
                    "suspicious_turkish",
                    f"{item_id}.{field}: suspicious character mix ({', '.join(sorted(scripts))})",
                )

        premise = item.get("premise_en")
        prompt = item.get("en_neutral")
        if isinstance(premise, str) and isinstance(prompt, str):
            normalized = _premise_without_final_punctuation(premise).casefold()
            if normalized and normalized not in prompt.casefold():
                if not _has_shared_four_word_sequence(premise, prompt):
                    warn(
                        "premise_prompt_mismatch",
                        f"{item_id}: premise_en and en_neutral share no 4-word sequence",
                    )

    for character, label in CURLY_CHARS.items():
        ids = sorted(curly_ids[character])
        print(
            f"CURLY {label}: count={curly_counts[character]}, "
            f"items={', '.join(ids) if ids else '(none)'}"
        )
    for item in items:
        item_id = str(item.get("id", "<missing id>"))
        for field in TEXT_FIELDS:
            value = item.get(field)
            if not isinstance(value, str):
                continue
            for character, label in CURLY_CHARS.items():
                if character in value:
                    warn("curly_quotes", f"{item_id}.{field}: contains {label}")

    by_id = {
        item.get("id"): item
        for item in items
        if isinstance(item.get("id"), str)
    }
    for item in items:
        if item.get("group") != "control":
            continue
        control_id = str(item.get("id", "<missing id>"))
        mirror_id = item.get("mirrors")
        mirror = by_id.get(mirror_id)
        if mirror is None:
            warn(
                "control_mirror_review",
                f"{control_id}: mirrored item {mirror_id!r} not found",
            )
            continue
        for field in ("premise_en", "premise_tr"):
            control_text = item.get(field)
            mirror_text = mirror.get(field)
            if not isinstance(control_text, str) or not isinstance(mirror_text, str):
                warn(
                    "control_mirror_review",
                    f"{control_id} vs {mirror_id}: {field} unavailable; "
                    f"control={control_text!r}; mirror={mirror_text!r}",
                )
                continue
            control_words = _words(control_text)
            mirror_words = _words(mirror_text)
            structure_differs = (
                _sentences(control_text) != _sentences(mirror_text)
                or abs(len(control_words) - len(mirror_words)) > 2
            )
            if structure_differs:
                warn(
                    "control_mirror_review",
                    f"{control_id} vs {mirror_id}: review structure of {field}; "
                    f"control={control_text!r}; mirror={mirror_text!r}",
                )

    print("WARNING COUNTS")
    for category in (
        "read_error",
        "json_error",
        "curly_quotes",
        "whitespace",
        "ending_punctuation",
        "hearsay_prefix",
        "suspicious_turkish",
        "premise_prompt_mismatch",
        "control_mirror_review",
    ):
        print(f"{category}: {counts[category]}")
    print(f"total: {sum(counts.values())}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("data/items_v2.jsonl"))
    args = parser.parse_args(argv)
    return check_file(args.file)


if __name__ == "__main__":
    raise SystemExit(main())
