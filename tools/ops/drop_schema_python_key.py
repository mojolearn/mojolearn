#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ONE-SHOT (lane legacy-py, 2026-12-10): take the old Python package out of the schema JSON. Run it ONCE, then
delete it in the same merge:

    python3 tools/ops/drop_schema_python_key.py            dry run: per file what would change, and the self-check
    python3 tools/ops/drop_schema_python_key.py --write    writes the files (only those whose self-check passed)
    then the schema generators (gen_member_schema, gen_function_schema, gen_adapters ...) as after any schema edit

What it does, over every src/core/schema/**/*.json, as TEXT edits (the files keep their hand layout):

1. `"python": "python -m mojolearn <words> [--flag]"` (the command-line form of 23 verify / conformance functions,
   the one value a reader used: gen_function_schema.cli_problems) becomes `"command": "<same value>"`.
2. Every other `"python": "<text>"` pair is removed. Its values were provenance only: the old package's defining file
   (`bindings/mojolearn/<path>.py`, deleted in e8b04101e1), a public path, or "". No reader uses them since lane
   old-python-core r3 G (2026-12-08) dropped the ast comparison with that package.
3. In every "note" string, a citation of a deleted file is reworded to name the module, not the file:
   `bindings/mojolearn/<a>/<b>.py[:<lines>]` -> `old mojolearn.<a>.<b>` (`__init__.py` -> its package), and
   `bindings/<door>.mojo[:<lines>]` -> `old door <door>`; a citation qualified by a commit (`<sha>^ bindings/...`)
   still resolves at that commit and is kept as written. Other keys' text is left alone (refusal texts are compared
   by the conformance cases).

SELF-CHECK per file: json.loads(new text) must equal the same three edits applied to json.loads(old text) as data
(key removed / renamed in place, note strings reworded). A file that fails is reported and never written; the exit
status is then 1.

Parallel: one file per task over os.cpu_count() processes (about 200 files, independent).
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCHEMA = REPO / "src" / "core" / "schema"

STR = r'"(?:[^"\\]|\\.)*"'
CLI_VALUE = re.compile(r'^python -m mojolearn((?: [a-z][a-z0-9-]*)+)( --[a-z][a-z0-9-]*)?$')
# 1. the command-line form, renamed in place
CLI_PAIR = re.compile(r'"python"(\s*:\s*)"(python -m mojolearn[^"\\]*)"')
# 2. a pair on its own line (with its comma), then a pair followed by a comma, then a last pair (comma before it)
OWN_LINE = re.compile(r'^[ \t]*"python"\s*:\s*' + STR + r'\s*,[ \t]*\r?\n', re.M)
# a pair last on its line after another pair: `"a": 1, "python": "x",<newline>` keeps `"a": 1,<newline>`
LINE_END = re.compile(r',[ \t]*"python"[ \t]*:[ \t]*' + STR + r'[ \t]*,[ \t]*(?=\r?\n)')
WITH_COMMA_AFTER = re.compile(r'"python"\s*:\s*' + STR + r'\s*,[ \t]*')
WITH_COMMA_BEFORE = re.compile(r',\s*"python"\s*:\s*' + STR)
# 3. citations of deleted files inside note strings. A citation qualified by a commit (`e8b04101e1^ bindings/x.mojo:71`,
# 49 of them) is a valid, recoverable reference and is kept byte for byte (the optional `sha` group; leftmost match
# wins, so the sha is taken when present). The look-behind keeps a longer path that merely ends in `bindings/`
# (none today) from being rewritten.
_SHA = r'(?P<sha>(?<![0-9A-Za-z])[0-9a-f]{7,40}\^?:?[ ]?)?'
_LEFT = r'(?<![A-Za-z0-9_./-])'
OLD_PY = re.compile(_SHA + _LEFT + r'bindings/mojolearn/(?P<path>(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+)\.py'
                    r'(?::\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)?')
OLD_DOOR = re.compile(_SHA + _LEFT + r'bindings/(?P<door>[A-Za-z0-9_]+)\.mojo(?::\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)?')
NOTE_PAIR = re.compile(r'("note"\s*:\s*)(' + STR + r')')


def _module(match):
    if match.group("sha"):
        return match.group(0)
    parts = match.group("path").split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return "old " + ".".join(["mojolearn"] + parts)


def _door(match):
    return match.group(0) if match.group("sha") else "old door " + match.group("door")


def reword(text):
    """A note's citations of deleted files, reworded (works on decoded text and on JSON-escaped text alike: the
    patterns hold no character JSON escapes)."""
    return OLD_DOOR.sub(_door, OLD_PY.sub(_module, text))


def edit_text(text):
    text = CLI_PAIR.sub(lambda m: '"command"' + m.group(1) + '"' + m.group(2) + '"', text)
    text = OWN_LINE.sub("", text)
    text = LINE_END.sub(",", text)
    text = WITH_COMMA_AFTER.sub("", text)
    text = WITH_COMMA_BEFORE.sub("", text)
    return NOTE_PAIR.sub(lambda m: m.group(1) + reword(m.group(2)), text)


def edit_data(value):
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k == "python":
                if isinstance(v, str) and CLI_VALUE.match(v):
                    out["command"] = v
                continue
            out[k] = reword(v) if k == "note" and isinstance(v, str) else edit_data(v)
        return out
    if isinstance(value, list):
        return [edit_data(v) for v in value]
    return value


def one(path_text):
    path = Path(path_text)
    # newline="": the bytes' line endings are kept as they are (read_text / write_text would translate them)
    with open(path, encoding="utf-8", newline="") as fh:
        old = fh.read()
    new = edit_text(old)
    rel = str(path.relative_to(REPO))
    if new == old:
        return rel, "unchanged", None
    try:
        ok = json.loads(new) == edit_data(json.loads(old))
    except ValueError as exc:
        return rel, "FAILED: the edited text does not parse (%s)" % exc, None
    if not ok:
        return rel, "FAILED: the edited text is not the old data with the three edits", None
    removed = old.count('"python"') - new.count('"python"')
    return rel, "ok (%d pairs, %d lines -> %d)" % (removed, old.count("\n"), new.count("\n")), new


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    files = sorted(str(p) for p in SCHEMA.rglob("*.json"))
    bad = changed = 0
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        for rel, status, new in pool.map(one, files, chunksize=4):
            if status.startswith("FAILED"):
                bad += 1
                print("%s: %s" % (rel, status))
            elif new is not None:
                changed += 1
                if args.write:
                    with open(REPO / rel, "w", encoding="utf-8", newline="") as fh:
                        fh.write(new)
    print("%d files, %d changed%s, %d failed" % (len(files), changed, " and written" if args.write else "", bad))
    left = sum(Path(f).read_text(encoding="utf-8").count('"python"') for f in files) if args.write else None
    if left:
        print("%d \"python\" keys remain (a form the text edits do not reach): edit them by hand" % left)
    return 1 if bad or left else 0


if __name__ == "__main__":
    sys.exit(main())
