#!/usr/bin/env python3
"""THE STRICT ADAPTER FENCE (Andrew, 2026-12-05): Python lives only in the Python adapter.

Read-only, source text only (imports nothing of the package). rc 0 clean, rc 1 with one line per
offending code line, rc 2 on a usage or git error. Run from anywhere inside the worktree.

A finding is a TRACKED `.mojo` file (`git ls-files`, the index of the worktree this script lives in)
outside the adapter trees and the non-shipping trees

    bindings/  providers/python/          (the Python adapter)
    tests/  bench/  experiments/          (never built into the package)

whose CODE, with comments, docstrings and string literals blanked, either

  - imports Python: `from python ...`, `from std.python ...`, `import python`, `import std.python`,
    `from std import python`, or any `providers.python` module (`from providers.python.x import`,
    `import providers.python.x`, `from providers import python`); or
  - names `PythonObject`.

There is NO allow list and no baseline: one finding fails. What it does not do (tools/python_free_dirs.sh
keeps doing it): the boundary naming inside bindings/ and providers/python/, the RUN-module list, the
"no non-boundary file imports a boundary module" check, and untracked files.

The files are split over every core (one worker per core from os.cpu_count(), chunks of files); the
whole read is well under a second.

  python3 tools/ops/check_python_only_in_adapter.py [--root DIR]
"""
import argparse
import concurrent.futures
import os
import re
import subprocess
import sys

#: The trees where Python may appear: the adapter and the trees that are never built into the package.
EXEMPT_PREFIXES = ("bindings/", "providers/python/", "tests/", "bench/", "experiments/")

IMPORT_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+(?:(?:std\.)?python|providers\.python)(?:\.[\w.]+)?[ \t]+import\b"
    r"|from[ \t]+(?:std|providers)[ \t]+import\b[^\n]*\bpython\b"
    r"|import[ \t]+[^\n]*(?<![\w.])(?:(?:std\.)?python|providers\.python)(?:\.[\w.]+)?\b)", re.M)
PYOBJ_RE = re.compile(r"\bPythonObject\b")


def blank_non_code(text):
    """`text` with every comment, docstring and string literal replaced by spaces (newlines kept, so line
    numbers hold). Mojo: `#` to end of line; `\"\"\"...\"\"\"` / `'''...'''`; `"..."` / `'...'` with
    backslash escapes."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "#":
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith('"""', i) or text.startswith("'''", i):
            q = text[i:i + 3]
            j = text.find(q, i + 3)
            j = n if j < 0 else j + 3
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def scan_one(root, rel):
    """[(rel, line number, what, the original line)] of one file."""
    try:
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        # a tracked file absent from a sparse checkout: read its staged text
        text = subprocess.run(["git", "-C", root, "show", ":" + rel], capture_output=True, text=True,
                              errors="replace").stdout
    if "python" not in text and "PythonObject" not in text:
        return []
    raw = text.splitlines()
    code = blank_non_code(text).splitlines()
    hits = []
    for k, line in enumerate(code):
        what = None
        if IMPORT_RE.search(line):
            what = "imports Python"
        elif PYOBJ_RE.search(line):
            what = "names PythonObject"
        if what:
            hits.append((rel, k + 1, what, raw[k].strip()))
    return hits


def scan_chunk(root, rels):
    out = []
    for rel in rels:
        out.extend(scan_one(root, rel))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None, help="the worktree root (default: this script's checkout)")
    args = ap.parse_args()
    root = args.root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    try:
        root = subprocess.run(["git", "-C", root, "rev-parse", "--show-toplevel"], check=True,
                              capture_output=True, text=True).stdout.strip()
        files = subprocess.run(["git", "-C", root, "ls-files", "-z", "--", "*.mojo"], check=True,
                               capture_output=True, text=True).stdout.split("\0")
    except (OSError, subprocess.CalledProcessError) as e:
        print("check_python_only_in_adapter: git failed: %s" % e, file=sys.stderr)
        return 2
    files = sorted(f for f in files if f and not f.startswith(EXEMPT_PREFIXES))
    workers = max(1, os.cpu_count() or 1)
    size = max(1, (len(files) + workers - 1) // workers)
    chunks = [files[i:i + size] for i in range(0, len(files), size)]
    hits = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(scan_chunk, [root] * len(chunks), chunks):
            hits.extend(part)
    hits.sort()
    if hits:
        names = sorted({h[0] for h in hits})
        print("check_python_only_in_adapter: %d lines in %d files outside bindings/ and providers/python/ "
              "(tests/, bench/, experiments/ exempt) import Python or name PythonObject:" % (len(hits), len(names)))
        for rel, line, what, src in hits:
            print("  %s:%d: %s: %s" % (rel, line, what, src))
        return 1
    print("check_python_only_in_adapter: %d tracked Mojo files outside the adapter read; none imports Python or "
          "names PythonObject" % len(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
