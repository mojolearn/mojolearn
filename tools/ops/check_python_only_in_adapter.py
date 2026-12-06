#!/usr/bin/env python3
"""THE STRICT ADAPTER FENCE (Andrew, 2026-12-05): Python lives only in the Python adapter.

Read-only, source text only (imports nothing of the package). rc 0 clean, rc 1 with one line per
offending code line, rc 2 on a usage or git error. Run from anywhere inside the worktree.

A finding is a TRACKED `.mojo` file (`git ls-files`, the index of the worktree this script lives in)
outside the adapter trees and the non-shipping trees

    bindings/                             (the Python adapter's one tree; providers/python/ folded into
                                          it, lane SPLIT 2026-12-05: a file there now is NOT exempt)
    tests/  bench/  experiments/          (never built into the package)

whose CODE, with comments, docstrings and string literals blanked, either

  - imports Python: `from python ...`, `from std.python ...`, `import python`, `import std.python`,
    `from std import python`, or any `providers.python` module (`from providers.python.x import`,
    `import providers.python.x`, `from providers import python`); or
  - names `PythonObject`.

With --adapter-imports it ALSO fails on the import direction (a core file depending on an adapter file): any
import statement, in code, of a module of bindings/ or providers/python/: `from bindings.x import`,
`import bindings.x`, `from bindings import x`, and a bare `from x import` / `import x` that the build's include
roots (`-I . -I bindings`, the binding compile lines) resolve into bindings/ because the repository root has no `x`
module or package. In tools/ops/merge_checks.sh as `adapter` since lane SPLIT (2026-12-05): at the head that added
it (w7-MOVE-PREP) 335 statements failed; the Python adapter move (tools/ops/python_adapter_move_map.tsv) took the
Python-free targets out of bindings/ to the core side, and the two image-root imports of
checks/native_tests/neural_entry.mojo moved with their cases to tests/native/neural_entry_embedding.mojo.

THE C LIBRARY TREE capi/ (lane CAPI, 2026-12-05) is CORE-SIDE: it is not exempt, so a capi/ file that imports
Python, names PythonObject or (with --adapter-imports) imports bindings/ fails like any core file. With
--adapter-imports the direction core -> capi is also a finding: no scanned file outside capi/ (core, checks/)
imports a module of capi/ (`from capi.x import`, `import capi.x`, `from capi import x`); capi/ may import core.

THE MOJO ADAPTER TREE mojo_api/ (lane MOJOAPI, 2026-12-05) is CORE-SIDE as capi/ is: not exempt (Python,
PythonObject and, with --adapter-imports, a bindings/ import fail there), it may import core and the family
directories, and with --adapter-imports it may not import capi/ (the rule above: it is outside capi/) and no
scanned file outside mojo_api/ (core, checks/, capi/) imports a module of mojo_api/ (`from mojo_api.x import`,
`import mojo_api.x`, `from mojo_api import x`): the adapters sit on the core, never the core or one adapter on
another.

There is NO allow list and no baseline: one finding fails. What it does not do (tools/python_free_dirs.sh
keeps doing it): the boundary naming inside bindings/, the RUN-module list, the
"no non-boundary file imports a boundary module" check, and untracked files.

The files are split over every core (one worker per core from os.cpu_count(), chunks of files); the
whole read is well under a second.

  python3 tools/ops/check_python_only_in_adapter.py [--root DIR] [--adapter-imports]
"""
import argparse
import concurrent.futures
import os
import re
import subprocess
import sys

#: The trees where Python may appear: the adapter and the trees that are never built into the package.
EXEMPT_PREFIXES = ("bindings/", "tests/", "bench/", "experiments/")

IMPORT_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+(?:(?:std\.)?python|providers\.python)(?:\.[\w.]+)?[ \t]+import\b"
    r"|from[ \t]+(?:std|providers)[ \t]+import\b[^\n]*\bpython\b"
    r"|import[ \t]+[^\n]*(?<![\w.])(?:(?:std\.)?python|providers\.python)(?:\.[\w.]+)?\b)", re.M)
PYOBJ_RE = re.compile(r"\bPythonObject\b")
#: The adapter trees as module prefixes (the import-direction finding).
ADAPTER_DOTTED_RE = re.compile(r"^(?:bindings|providers\.python)(?:\.|$)")
#: The C library tree: core-side, imported by nothing outside it (the import-direction finding).
CAPI_PREFIX = "capi/"
CAPI_DOTTED_RE = re.compile(r"^capi(?:\.|$)")
#: The Mojo adapter tree: core-side, imported by nothing outside it (the import-direction finding).
MOJO_API_PREFIX = "mojo_api/"
MOJO_API_DOTTED_RE = re.compile(r"^mojo_api(?:\.|$)")
FROM_STMT_RE = re.compile(r"^[ \t]*from[ \t]+([A-Za-z_][\w.]*)[ \t]+import\b[ \t]*\(?([^\n#]*)")
IMPORT_STMT_RE = re.compile(r"^[ \t]*import[ \t]+([A-Za-z_][\w.]*(?:[ \t]+as[ \t]+\w+)?"
                            r"(?:[ \t]*,[ \t]*[A-Za-z_][\w.]*(?:[ \t]+as[ \t]+\w+)?)*)")


def adapter_module(module, names, bare_adapter):
    """The adapter module an import of `module` (with the imported `names` of a `from` form) reaches, or None.
    bare_adapter: the first components a bare import resolves into bindings/ (no root module or package)."""
    if ADAPTER_DOTTED_RE.match(module):
        return module
    if module == "providers" and "python" in names:
        return "providers.python"
    if module.split(".")[0] in bare_adapter:
        return "bindings." + module
    return None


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


def scan_one(root, rel, bare_adapter=None):
    """[(rel, line number, what, the original line)] of one file. bare_adapter (a set, or None for no
    import-direction check): see adapter_module."""
    try:
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        # a tracked file absent from a sparse checkout: read its staged text
        text = subprocess.run(["git", "-C", root, "show", ":" + rel], capture_output=True, text=True,
                              errors="replace").stdout
    if bare_adapter is None and "python" not in text and "PythonObject" not in text:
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
        elif bare_adapter is not None:
            m = FROM_STMT_RE.match(line)
            mods = []
            if m:
                names = [n.split()[0] for n in m.group(2).replace(")", " ").split(",") if n.strip()]
                mods = [adapter_module(m.group(1), names, bare_adapter)]
            else:
                m = IMPORT_STMT_RE.match(line)
                if m:
                    mods = [adapter_module(part.split()[0], [], bare_adapter) for part in m.group(1).split(",")]
            mods = [x for x in mods if x]
            if mods:
                what = "imports the adapter (%s)" % ", ".join(mods)
            if what is None and not rel.startswith(MOJO_API_PREFIX):
                m = FROM_STMT_RE.match(line)
                tree_mods = [m.group(1)] if m else []
                if not m:
                    m = IMPORT_STMT_RE.match(line)
                    if m:
                        tree_mods = [part.split()[0] for part in m.group(1).split(",")]
                tree_mods = [x for x in tree_mods if MOJO_API_DOTTED_RE.match(x)]
                if tree_mods:
                    what = ("imports the Mojo adapter tree (%s): mojo_api/ is imported by nothing outside it"
                            % ", ".join(tree_mods))
            if what is None and not rel.startswith(CAPI_PREFIX):
                m = FROM_STMT_RE.match(line)
                capi_mods = [m.group(1)] if m else []
                if not m:
                    m = IMPORT_STMT_RE.match(line)
                    if m:
                        capi_mods = [part.split()[0] for part in m.group(1).split(",")]
                capi_mods = [x for x in capi_mods if CAPI_DOTTED_RE.match(x)]
                if capi_mods:
                    what = "imports the C library tree (%s): capi/ is imported by nothing outside it" % ", ".join(capi_mods)
        if what:
            hits.append((rel, k + 1, what, raw[k].strip()))
    return hits


def scan_chunk(root, rels, bare_adapter=None):
    out = []
    for rel in rels:
        out.extend(scan_one(root, rel, bare_adapter))
    return out


def bare_adapter_names(files):
    """First components a bare `from x import` resolves into bindings/: a bindings/ module or package name with no
    module or package of that name at the repository root (the root comes first among the include roots)."""
    root_names, adapter_names = set(), set()
    for f in files:
        parts = f.split("/")
        if len(parts) == 1:
            if f.endswith(".mojo"):
                root_names.add(parts[0][:-len(".mojo")])
        else:
            root_names.add(parts[0])
        if parts[0] == "bindings" and len(parts) >= 2 and f.endswith(".mojo"):
            adapter_names.add(parts[1][:-len(".mojo")] if len(parts) == 2 else parts[1])
    return adapter_names - root_names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None, help="the worktree root (default: this script's checkout)")
    ap.add_argument("--adapter-imports", action="store_true",
                    help="also fail on a file outside the adapter importing a module of bindings/ (or providers.python)")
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
    every = [f for f in files if f]
    bare = bare_adapter_names(every) if args.adapter_imports else None
    files = sorted(f for f in every if not f.startswith(EXEMPT_PREFIXES))
    workers = max(1, os.cpu_count() or 1)
    size = max(1, (len(files) + workers - 1) // workers)
    chunks = [files[i:i + size] for i in range(0, len(files), size)]
    hits = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(scan_chunk, [root] * len(chunks), chunks, [bare] * len(chunks)):
            hits.extend(part)
    hits.sort()
    if hits:
        names = sorted({h[0] for h in hits})
        print("check_python_only_in_adapter: %d lines in %d files outside bindings/ "
              "(tests/, bench/, experiments/ exempt) import Python or name PythonObject%s:"
              % (len(hits), len(names), " or import the adapter" if bare is not None else ""))
        for rel, line, what, src in hits:
            print("  %s:%d: %s: %s" % (rel, line, what, src))
        return 1
    print("check_python_only_in_adapter: %d tracked Mojo files outside the adapter read; none imports Python or "
          "names PythonObject%s" % (len(files), "; none imports the adapter" if bare is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
