# SPDX-License-Identifier: Apache-2.0
"""Every GitHub Action a workflow uses is named by its exact commit: a tag can be moved to other code by whoever holds it."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def unpinned(text):
    used = re.findall(r"^\s*(?:-\s*)?uses:\s*['\"]?([^'\"\s#]+)", text, re.M)
    return [u for u in used if not u.startswith("./") and not re.search(r"@[0-9a-f]{40}$", u)]


def test_every_action_is_pinned_to_a_commit():
    files = sorted((ROOT / ".github" / "workflows").glob("*.y*ml")) + sorted((ROOT / ".github").glob("actions/**/*.y*ml"))
    assert files
    assert {f.name: unpinned(f.read_text()) for f in files if unpinned(f.read_text())} == {}


def test_planted():
    assert unpinned("      - uses: a/b@v2\n        uses: c/d@main # x\n      - uses: ./local\n"
                    "      - uses: e/f@" + "0" * 40 + " # v1\n") == ["a/b@v2", "c/d@main"]
