"""Check README command flags and local links without making network calls."""
import re
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "release" / "README.md"
BUNDLE = ROOT / "release_bundle"
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
PLACEHOLDER_RE = re.compile(r"<[^>]*>")


def _python_commands():
    commands = []
    in_fence = False
    for line_number, line in enumerate(README.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
        elif in_fence and line.startswith("python "):
            commands.append((line_number, line))
    return commands


def _local_link_target(target):
    target = target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]
    parsed = urlsplit(target)
    if parsed.scheme or target.startswith("//"):
        return None
    path = unquote(parsed.path).split("#", 1)[0]
    return path or None


class ReadmeCommandTests(unittest.TestCase):
    def test_documented_python_commands_use_supported_flags(self):
        unknown = []
        commands = _python_commands()
        self.assertTrue(commands, "No Python commands found in fenced blocks.")
        for line_number, line in commands:
            tokens = shlex.split(line)
            self.assertGreaterEqual(
                len(tokens), 2, f"README line {line_number} has no script name."
            )
            script = ROOT / tokens[1]
            self.assertTrue(script.is_file(), f"README line {line_number}: missing {tokens[1]}")
            help_result = subprocess.run(
                [sys.executable, str(script), "--help"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
            help_text = help_result.stdout + help_result.stderr
            if help_result.returncode != 0:
                self.fail(
                    f"README line {line_number}: {tokens[1]} --help exited "
                    f"{help_result.returncode}:\n{help_text}"
                )
            for token in tokens[2:]:
                searchable = PLACEHOLDER_RE.sub("", token)
                if not searchable.startswith("-"):
                    continue
                flag = searchable.split("=", 1)[0]
                if flag not in help_text:
                    unknown.append(f"README line {line_number}: {flag}")
        if unknown:
            self.fail("Unknown README flags:\n" + "\n".join(unknown))

    def test_readme_local_links_exist_in_release_or_bundle(self):
        text = README.read_text(encoding="utf-8")
        missing = []
        for target in LINK_RE.findall(text):
            relative = _local_link_target(target)
            if relative is None:
                continue
            candidates = (ROOT / "release" / relative, BUNDLE / relative)
            if not any(path.exists() for path in candidates):
                missing.append(target)
        self.assertFalse(missing, "README links not found in release or bundle: " + ", ".join(missing))


if __name__ == "__main__":
    unittest.main()
