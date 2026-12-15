#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""NOTHING BUT MOJO SOURCES AND THE DATA THEY READ UNDER src/ (lane src-no-python, 2026-12-09).

Andrew, 2026-12-09: "the core is Mojo only". src/ is the Mojo import root and holds the core: Mojo sources, the C
interface's header, and the data the sources and their native checks read. A program in another language (a Python
oracle, a benchmark, a shell driver, a C++ reference) lives outside it: oracles and fixture generators in
tools/oracle/, table generators in tools/<area>/, benchmarks in bench/<family>/, drivers in tools/<area>/.

What is checked: every file git tracks under src/, and every untracked file there that is not ignored (a new file is
caught before it is committed). A file passes when its suffix is in ALLOWED below and, where the entry names
directories, it lies under one of them; a file without a suffix passes only by its exact name (NAMES). Everything
else is a finding, and a Python file (.py, .pyi, .pyx, .ipynb) is named as such.

    check_src_mojo_only.py [--root DIR]
        one `SRC_NOT_MOJO <path>: <why>` line per finding, then
        `check_src_mojo_only: <n> files under src/, <m> problems`; exit 1 on any finding

Runs in the light checks (.github/workflows/light-checks.yml) and tools/ops/merge_checks.sh `srconly`; its test is
tools/tests/test_check_src_mojo_only.py. Pure Python, no dependency. Serial by nature: one `git ls-files` and a
dictionary lookup per path (about 9,400 paths in milliseconds), no unit worth a core or a worker's start-up.
"""
import argparse
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
SRC = "src"

#: suffix -> (directories under src/ it is confined to, or () for anywhere; why it belongs in src/)
ALLOWED = {
    ".mojo": ((), "a Mojo source of the core or its native checks"),
    ".patch": ((), "a sabotage / fault arm, applied with git apply --directory=src (data, never run)"),
    ".categories": (("checks/oracle_fixtures/catboost_import",), "categorical inputs read by the CatBoost native oracle"),
    ".oracle": ((), "an oracle fixture a native check reads (written by tools/oracle/)"),
    ".corpus": (("tokenizer/checks/fixtures",), "a BPE trainer fixture corpus a native check reads (tools/oracle/tokenizer_bpe_trainer.py)"),
    ".json": ((), "data: the schema under core/schema/, fixtures, manifests"),
    ".tar": ((), "a packed fixture case (tools/fixture_packs.py)"),
    ".tsv": ((), "a data table: fixtures, references, NOT_IMPLEMENTED lists"),
    ".txt": ((), "a data file: references, corpora, capi/VERSION.txt"),
    ".bin": ((), "a binary fixture"),
    ".f32": ((), "a binary float32 fixture"),
    ".q15": ((), "a binary int15 test vector"),
    ".md": ((), "documentation beside the sources"),
    ".gitignore": ((), "ignore rules of a data directory"),
    ".h": (("capi",), "the C interface's header and its conformance tables: the interface itself is C"),
    ".in": (("capi",), "the C header's own text around its functions (capi/mojolearn_core.h.in: the comments, "
                       "#defines and structs tools/ops/gen_core_header.py joins with the C blocks written beside "
                       "each @export): the interface's text kept beside the interface, data, not a program"),
    ".cases": (("capi/tests",), "the ONE shared conformance case file every language's runner reads (lane "
                                "adapters-thin; written by tools/ops/gen_function_schema.py): data, not a program"),
    ".c": (("capi/tests",), "the C interface's own conformance smoke (tools/ops/capi_smoke.sh compiles it against "
                            "the header): a C program is how a C interface is exercised"),
}
#: files without a suffix, allowed by exact name
NAMES = {"INDEX": "the index of an oracle fixture directory (data)"}
PYTHON = {".py", ".pyi", ".pyx", ".ipynb"}


def suffix_of(name):
    """`.gitignore` for `.gitignore`, `.mojo` for `x.mojo`, '' for `INDEX`."""
    if name.startswith(".") and name.count(".") == 1:
        return name
    return PurePosixPath(name).suffix


def problems(paths):
    """[(path, why)] for the repository-relative paths under src/ that do not belong there."""
    out = []
    for rel in paths:
        p = PurePosixPath(rel)
        if not p.parts or p.parts[0] != SRC:
            continue
        inner = PurePosixPath(*p.parts[1:])
        suffix = suffix_of(p.name)
        if not suffix:
            if p.name not in NAMES:
                out.append((rel, "a file without a suffix that is not one of %s" % sorted(NAMES)))
            continue
        if suffix in PYTHON:
            out.append((rel, "a Python file: the core is Mojo only; an oracle or fixture generator goes to "
                             "tools/oracle/, a benchmark to bench/<family>/, a tool to tools/"))
            continue
        entry = ALLOWED.get(suffix)
        if entry is None:
            out.append((rel, "'%s' is not a Mojo source or data the core reads; a program goes outside src/" % suffix))
            continue
        dirs, _why = entry
        if dirs and not any(inner.parts[:len(PurePosixPath(d).parts)] == PurePosixPath(d).parts for d in dirs):
            out.append((rel, "'%s' belongs only under %s" % (suffix, ", ".join("src/" + d + "/" for d in dirs))))
    return out


def listed(root):
    """Tracked files under src/, and untracked ones git does not ignore."""
    res = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                          "--", SRC], capture_output=True, text=True, check=True)
    return sorted({p for p in res.stdout.split("\0") if p})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args(argv)
    paths = listed(Path(args.root).resolve())
    found = problems(paths)
    for rel, why in found:
        print("SRC_NOT_MOJO %s: %s" % (rel, why))
    print("check_src_mojo_only: %d files under src/, %d problems" % (len(paths), len(found)))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
