#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""NO SCIPY IN THE PRODUCT OR ITS GENERATORS: no file under src/ and no tool under tools/ops/ imports SciPy, unless it is a
study script listed here with the reason.

    python3 tools/ops/check_no_scipy.py [--root DIR]

WHY (AGENTS.md: "The references are ... never a run-time dependency", "The core is Mojo only"): SciPy is an oracle of the
tests. A generator that imports it makes building the library depend on it, and makes its numbers ours without their public
source being named: the constants (until 2026-12-31) and the Sobol' direction numbers came that way.

What is read: every .mojo, .py and .sh file under the two directories (`TREES`).
  .py     an `import scipy..` or `from scipy.. import` statement anywhere in the file, and a call of import_module or
          __import__ whose argument starts with "scipy"
  .mojo   the same three forms outside comments and docstrings
  .sh     the same three forms outside whole-line comments (a `python3 -c` or a here document)
SciPy named in a comment, a docstring, a refusal or a schema is not an import. tools/oracle/ and tools/tests/, where SciPy is
called to be compared with, are not read. A listed file that no longer imports it is stale and fails.

Parallel plan: one file a unit, over the host's cores (seconds)."""
import argparse
import ast
import concurrent.futures
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_entropy_readers import code_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TREES = ("src", "tools/ops")
SUFFIXES = {".mojo", ".py", ".sh"}

#: the study scripts: they ship nothing, write no file of the product, and compare an answer with SciPy's
STUDY = {
    "tools/ops/ab_copula_t.py": "the A/B of the Student t copula's margins: the error of each arm's logpdf against SciPy's",
}

IMPORT = re.compile(r"\bimport[ \t]+(?:[\w.]+[ \t]*,[ \t]*)*scipy\b|^[ \t]*from[ \t]+scipy\b[\w.]*[ \t]+import\b"
                    r"|\b(?:import_module|__import__)\s*\(\s*[\"']scipy\b", re.M)


def _is_scipy(name):
    return name.split(".")[0] == "scipy"


def python_lines(text, name):
    """The lines of a Python file that import SciPy."""
    lines = []
    for node in ast.walk(ast.parse(text, name)):
        if isinstance(node, ast.Import):
            hit = any(_is_scipy(a.name) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            hit = node.level == 0 and _is_scipy(node.module)
        elif isinstance(node, ast.Call) and node.args:
            called = getattr(node.func, "attr", getattr(node.func, "id", ""))
            hit = called in ("import_module", "__import__") and any(
                isinstance(part, ast.Constant) and isinstance(part.value, str) and _is_scipy(part.value)
                for part in ast.walk(node.args[0]))
        else:
            hit = False
        if hit:
            lines.append(node.lineno)
    return sorted(set(lines))


def read(path):
    """The lines of one file that import SciPy."""
    text = Path(path).read_text(encoding="utf-8")
    if "scipy" not in text:
        return []
    suffix = Path(path).suffix
    if suffix == ".py":
        return python_lines(text, str(path))
    code = code_of(text) if suffix == ".mojo" else re.sub(r"^[ \t]*#[^\n]*", "", text, flags=re.M)
    return sorted({code.count("\n", 0, m.start()) + 1 for m in IMPORT.finditer(code)})


def problems(files, study):
    """The unlisted importers of `files` ([(name, lines)]), then the stale listed ones."""
    importing = set()
    for name, lines in files:
        if lines:
            importing.add(name)
        if name not in study:
            for line in lines:
                yield "%s:%d imports scipy" % (name, line)
    for name in sorted(set(study) - importing):
        yield "stale study line: %s imports no scipy" % name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    root = ap.parse_args(argv).root
    paths = [p for tree in TREES for p in sorted((root / tree).rglob("*")) if p.suffix in SUFFIXES and p.is_file()]
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
        found = list(pool.map(read, paths, chunksize=32))
    bad = 0
    for line in problems([(p.relative_to(root).as_posix(), lines) for p, lines in zip(paths, found)], STUDY):
        bad += 1
        print("NOSCIPY FAIL %s" % line)
    print("check_no_scipy: %d files, %d problems" % (len(paths), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
