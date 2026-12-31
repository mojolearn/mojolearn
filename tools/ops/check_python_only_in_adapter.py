#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE ADAPTER FENCE: Python and the package index live only in the Python adapter, and src/ holds only Mojo and the
data it reads. ONE FENCE, THREE RULES (lane w520-c1, 2026-12-20: C7 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md;
tools/ops/check_src_mojo_only.py and tools/ops/check_pypi_in_adapter.py, two more scripts reading source text for the
same rule of AGENTS.md part 2 "The core is Mojo only", are folded in as rules and deleted):

    rule     what it reads                               what fails                                    was
    imports  every tracked .mojo file (RULE imports)      a Python import, PythonObject; with             this file
                                                          --adapter-imports an import of an adapter
    src      every file under src/, tracked or new       a Python file or any other program (RULE src)  check_src_mojo_only.py
    pypi     every tracked file outside python_capi/,    a line naming the package-index publication   check_pypi_in_adapter.py
             docs/, docs-site/                           not on the reasoned list (RULE pypi)

    python3 tools/ops/check_python_only_in_adapter.py [--rule imports|src|pypi|all] [--root DIR] [--adapter-imports]
                                                      [--list]

--rule defaults to imports (tools/ops/merge_checks.sh `adapter` with --adapter-imports); `src` (merge_checks `srconly`,
the light checks) and `pypi` (merge_checks `pypi`) as named; `all` runs the three one after another (--adapter-imports
reaches the imports rule, --list the pypi rule, --root every rule) and exits with the worst code. The build stays what
checks the rule itself (tools/ops/core_only_build.sh: the core compiles and runs with no adapter tree present); these
are the source fences beside it. Each rule's own note follows.

RULE imports. A STRICT ADAPTER FENCE (Andrew, 2026-12-05): Python lives only in the Python adapter.

Read-only, source text only (imports nothing of the package). rc 0 clean, rc 1 with one line per
offending code line, rc 2 on a usage or git error. Run from anywhere inside the worktree.

A finding is a TRACKED `.mojo` file (`git ls-files`, the index of the worktree this script lives in)
outside the non-shipping trees

    tests/  bench/  experiments/          (never built into the package)

(bindings/, the old Python package and its Mojo doors, was deleted by lane old-python-core on 2026-12-08: the
Python adapter is python_capi/, Python over the C interface, and holds no Mojo.)

whose CODE, with comments, docstrings and string literals blanked, either

  - imports Python: `from python ...`, `from std.python ...`, `import python`, `import std.python`,
    `from std import python`, or any `providers.python` module (`from providers.python.x import`,
    `import providers.python.x`, `from providers import python`); or
  - names `PythonObject`.

With --adapter-imports it ALSO fails on the import direction (a core file depending on an adapter file): any
import statement, in code, of a module of the deleted bindings/ or providers/python/: `from bindings.x import`,
`import bindings.x`, `from bindings import x`. (The bare `from x import` that the old binding compile lines'
`-I bindings` root resolved into bindings/ went with that root.) In tools/ops/merge_checks.sh as `adapter` since
lane SPLIT (2026-12-05): at the head that added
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
keeps doing it): the RUN-module list and untracked files.

The files are split over every core (one worker per core from os.cpu_count(), chunks of files); the
whole read is well under a second.

RULE src. NOTHING BUT MOJO SOURCES AND THE DATA THEY READ UNDER src/ (lane src-no-python, 2026-12-09).

Andrew, 2026-12-09: "the core is Mojo only". src/ is the Mojo import root and holds the core: Mojo sources, the C
interface's header, and the data the sources and their native checks read. A program in another language (a Python
oracle, a benchmark, a shell driver, a C++ reference) lives outside it: oracles and fixture generators in
tools/oracle/, table generators in tools/<area>/, benchmarks in bench/<family>/, drivers in tools/<area>/.

What is checked: every file git tracks under src/, and every untracked file there that is not ignored (a new file is
caught before it is committed). A file passes when its suffix is in SRC_ALLOWED below and, where the entry names
directories, it lies under one of them; a file without a suffix passes only by its exact name (SRC_NAMES). Everything
else is a finding, and a Python file (.py, .pyi, .pyx, .ipynb) is named as such.

    check_python_only_in_adapter.py --rule src [--root DIR]
        one `SRC_NOT_MOJO <path>: <why>` line per finding, then
        `check_python_only_in_adapter --rule src: <n> files under src/, <m> problems`; exit 1 on any finding

Runs in the light checks (.github/workflows/light-checks.yml) and tools/ops/merge_checks.sh `srconly`; its test is
tools/tests/test_check_python_only_in_adapter.py. Pure Python, no dependency. Serial by nature: one `git ls-files` and a
dictionary lookup per path (about 9,400 paths in milliseconds), no unit worth a core or a worker's start-up.

RULE pypi.
PYPI LIVES IN THE PYTHON ADAPTER (lane RELSPLIT, 2026-12-05; Andrew: PyPI is a property of the Python adapter,
not of the core).

Read-only, source text only. rc 0 clean, rc 1 with one line per finding, rc 2 on a usage or git error.

A finding is a line of a TRACKED text file (`git ls-files` of the worktree this script lives in) outside

    python_capi/         the Python adapter's tree (the old package's tree bindings/, with bindings/pypi/, was
                         deleted by lane old-python-core on 2026-12-08)
    docs/  docs-site/    the documentation

that names the PACKAGE-INDEX PUBLICATION (PUBLISH_RE): twine, TestPyPI, upload.pypi.org, Trusted Publishing, the
pypi-publish action, the PyPI upload limits (pypi_limits, over_pypi_limit), the adapter's publication modules
(release_pypi, release_testpypi_rehearsal, release_published_install, release_linux_publish), or "publish/upload
... to/on PyPI". Reading an index to install a published wheel (`pip install`, a PyPI JSON lookup) is not
publication and is not matched.

THE REASONED LIST (REASONED below) is explicit: every file outside the adapter that still names the publication is
listed by path or glob with the reason it is there, and a file not on it fails. `--list` prints every listed file
with its reason and line count (the RESULT of lane RELSPLIT is that listing at its head). (The old driver
tools/release.py and its cap, DRIVER_CAP, went with the old release graph: lane leftovers-tools, 2026-12-09;
its last shim, which only ran tools/release_capi.py, was deleted by lane w520-c1, 2026-12-20: the command is
`pixi run release`.)

The files are split over every core (os.cpu_count() workers, chunks of files).

  python3 tools/ops/check_python_only_in_adapter.py --rule pypi [--root DIR] [--list]

"""
import argparse
import concurrent.futures
import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

# ============================================================================================ RULE imports
#: The trees where Python may appear: the trees that are never built into the package.
EXEMPT_PREFIXES = ("tests/", "bench/", "experiments/")

IMPORT_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+(?:(?:std\.)?python|providers\.python)(?:\.[\w.]+)?[ \t]+import\b"
    r"|from[ \t]+(?:std|providers)[ \t]+import\b[^\n]*\bpython\b"
    r"|import[ \t]+[^\n]*(?<![\w.])(?:(?:std\.)?python|providers\.python)(?:\.[\w.]+)?\b)", re.M)
PYOBJ_RE = re.compile(r"\bPythonObject\b")
#: The adapter trees as module prefixes (the import-direction finding).
ADAPTER_DOTTED_RE = re.compile(r"^(?:bindings|providers\.python)(?:\.|$)")
#: The C library tree: core-side, imported by nothing outside it (the import-direction finding).
CAPI_PREFIX = "src/capi/"  # repository-relative (git ls-files): the sources are under src/ (2026-12-09)
CAPI_DOTTED_RE = re.compile(r"^capi(?:\.|$)")
#: The Mojo adapter tree: core-side, imported by nothing outside it (the import-direction finding).
MOJO_API_PREFIX = "src/mojo_api/"  # repository-relative, as CAPI_PREFIX
MOJO_API_DOTTED_RE = re.compile(r"^mojo_api(?:\.|$)")
FROM_STMT_RE = re.compile(r"^[ \t]*from[ \t]+([A-Za-z_][\w.]*)[ \t]+import\b[ \t]*\(?([^\n#]*)")
IMPORT_STMT_RE = re.compile(r"^[ \t]*import[ \t]+([A-Za-z_][\w.]*(?:[ \t]+as[ \t]+\w+)?"
                            r"(?:[ \t]*,[ \t]*[A-Za-z_][\w.]*(?:[ \t]+as[ \t]+\w+)?)*)")


def adapter_module(module, names):
    """The adapter module an import of `module` (with the imported `names` of a `from` form) reaches, or None."""
    if ADAPTER_DOTTED_RE.match(module):
        return module
    if module == "providers" and "python" in names:
        return "providers.python"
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


def scan_one(root, rel, adapter_imports=False):
    """[(rel, line number, what, the original line)] of one file; adapter_imports: also the import-direction
    check (see adapter_module)."""
    try:
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        # a tracked file absent from a sparse checkout: read its staged text
        text = subprocess.run(["git", "-C", root, "show", ":" + rel], capture_output=True, text=True,
                              errors="replace").stdout
    if not adapter_imports and "python" not in text and "PythonObject" not in text:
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
        elif adapter_imports:
            m = FROM_STMT_RE.match(line)
            mods = []
            if m:
                names = [n.split()[0] for n in m.group(2).replace(")", " ").split(",") if n.strip()]
                mods = [adapter_module(m.group(1), names)]
            else:
                m = IMPORT_STMT_RE.match(line)
                if m:
                    mods = [adapter_module(part.split()[0], []) for part in m.group(1).split(",")]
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
            # (lane mojo-over-c: the Mojo API is an adapter over the C interface and calls the C root's entries in process)
            if what is None and not rel.startswith(CAPI_PREFIX) and not rel.startswith(MOJO_API_PREFIX):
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


def scan_chunk(root, rels, adapter_imports=False):
    out = []
    for rel in rels:
        out.extend(scan_one(root, rel, adapter_imports))
    return out



def imports_main(argv=None):
    ap = argparse.ArgumentParser(description="the imports rule: no Mojo file imports Python or names PythonObject")
    ap.add_argument("--root", default=None, help="the worktree root (default: this script's checkout)")
    ap.add_argument("--adapter-imports", action="store_true",
                    help="also fail on a file importing a module of bindings/ or providers.python (the deleted old "
                         "package), capi/ (from outside it) or mojo_api/ (from outside it)")
    args = ap.parse_args(argv)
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
    adapter_imports = bool(args.adapter_imports)
    workers = max(1, os.cpu_count() or 1)
    size = max(1, (len(files) + workers - 1) // workers)
    chunks = [files[i:i + size] for i in range(0, len(files), size)]
    hits = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(scan_chunk, [root] * len(chunks), chunks, [adapter_imports] * len(chunks)):
            hits.extend(part)
    hits.sort()
    if hits:
        names = sorted({h[0] for h in hits})
        print("check_python_only_in_adapter: %d lines in %d tracked Mojo files "
              "(tests/, bench/, experiments/ exempt) import Python or name PythonObject%s:"
              % (len(hits), len(names), " or import the adapter" if adapter_imports else ""))
        for rel, line, what, src in hits:
            print("  %s:%d: %s: %s" % (rel, line, what, src))
        return 1
    print("check_python_only_in_adapter: %d tracked Mojo files read; none imports Python or "
          "names PythonObject%s" % (len(files), "; none imports the adapter" if adapter_imports else ""))
    return 0

# ================================================================================================ RULE src
ROOT = Path(__file__).resolve().parents[2]
SRC = "src"

#: suffix -> (directories under src/ it is confined to, or () for anywhere; why it belongs in src/)
SRC_ALLOWED = {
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
    ".cases": (("capi/tests",), "the ONE set of conformance cases, one file a unit and an index (lanes "
                                "adapters-thin, w1285; written by tools/ops/gen_function_schema.py): data, not a program"),
    ".c": (("capi/tests",), "the C interface's own conformance smoke (tools/ops/capi_smoke.sh compiles it against "
                            "the header): a C program is how a C interface is exercised"),
}
#: files without a suffix, allowed by exact name
SRC_NAMES = {"INDEX": "the index of an oracle fixture directory (data)"}
PYTHON_SUFFIXES = {".py", ".pyi", ".pyx", ".ipynb"}


def suffix_of(name):
    """`.gitignore` for `.gitignore`, `.mojo` for `x.mojo`, '' for `INDEX`."""
    if name.startswith(".") and name.count(".") == 1:
        return name
    return PurePosixPath(name).suffix


def src_problems(paths):
    """[(path, why)] for the repository-relative paths under src/ that do not belong there."""
    out = []
    for rel in paths:
        p = PurePosixPath(rel)
        if not p.parts or p.parts[0] != SRC:
            continue
        inner = PurePosixPath(*p.parts[1:])
        suffix = suffix_of(p.name)
        if not suffix:
            if p.name not in SRC_NAMES:
                out.append((rel, "a file without a suffix that is not one of %s" % sorted(SRC_NAMES)))
            continue
        if suffix in PYTHON_SUFFIXES:
            out.append((rel, "a Python file: the core is Mojo only; an oracle or fixture generator goes to "
                             "tools/oracle/, a benchmark to bench/<family>/, a tool to tools/"))
            continue
        entry = SRC_ALLOWED.get(suffix)
        if entry is None:
            out.append((rel, "'%s' is not a Mojo source or data the core reads; a program goes outside src/" % suffix))
            continue
        dirs, _why = entry
        if dirs and not any(inner.parts[:len(PurePosixPath(d).parts)] == PurePosixPath(d).parts for d in dirs):
            out.append((rel, "'%s' belongs only under %s" % (suffix, ", ".join("src/" + d + "/" for d in dirs))))
    return out


def src_listed(root):
    """Tracked files under src/, and untracked ones git does not ignore."""
    res = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                          "--", SRC], capture_output=True, text=True, check=True)
    return sorted({p for p in res.stdout.split("\0") if p})


def src_main(argv=None):
    ap = argparse.ArgumentParser(description="the src rule: nothing but Mojo sources and the data they read under src/")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args(argv)
    paths = src_listed(Path(args.root).resolve())
    found = src_problems(paths)
    for rel, why in found:
        print("SRC_NOT_MOJO %s: %s" % (rel, why))
    print("check_python_only_in_adapter --rule src: %d files under src/, %d problems" % (len(paths), len(found)))
    return 1 if found else 0

# =============================================================================================== RULE pypi
#: the adapter's tree and the documentation
PYPI_EXEMPT_PREFIXES = ("python_capi/", "docs/", "docs-site/")

PUBLISH_RE = re.compile(
    r"\btwine\b|testpypi|test\.pypi|upload\.pypi|trusted[ -]publish|pypi-publish|pypi_limits|over_pypi_limit"
    r"|\brelease_(?:pypi|testpypi_rehearsal|published_install|linux_publish)\b"
    r"|(?:upload|publish)\w*\s+(?:\S+\s+){0,4}?(?:to|on|into)\s+(?:the\s+)?(?:real\s+)?pypi\b"
    r"|\bpypi\s+(?:upload|publish)", re.I)

#: (glob, reason): every file outside the adapter that may still name the publication, and why
REASONED = (
    ("tools/test_*.py", "the release tool tests: tool-tests.yml discovers tests only under tools/ "
                        "(ls tools/test_*.py tools/tests/test_*.py); they drive tools/release_capi.py's Release "
                        "with fakes"),
    ("tools/tests/test_*.py", "the release tool tests (as tools/test_*.py)"),
    (".github/workflows/*.yml", "GitHub reads workflows only from .github/workflows/; release-provenance.yml is the "
                                "Trusted Publishing job itself"),
    ("pixi.toml", "the one environment manifest pixi reads (the pkg feature's twine; pixi's own pypi-dependencies key)"),
    ("pixi.lock", "generated from pixi.toml"),
    ("CHANGELOG.md", "release history prose"),
    ("AGENTS.md", "the rule file: part 4's release rules name the channels in prose (2026-12-19: 'TestPyPI is a "
                  "rehearsal, never a step of the path to PyPI'); rules, never code"),
    ("experiments/*", "removed code kept as patches; never built or run"),
    ("src/training/corpus/*", "third-party text corpus (a word, not the tool)"),
    ("tools/ops/check_python_only_in_adapter.py", "this check (its pypi rule names the publication words)"),
    # the C library's release and wheel (the Python adapter's publication since the old package was deleted)
    ("tools/release_capi.py", "the C library's release driver: --publish testpypi|pypi dispatches "
                              "release-provenance.yml"),
    ("tools/release_tool/*.py", "the release driver's package (tools/release_capi.py is its command): the publish "
                                "step and its preflight"),
    ("tools/ops/release_channels.py", "the one table of what each channel can refuse (file limits per index and "
                                      "project, the import jobs' runners), read by the rehearsal and the workflow"),
    ("tools/ops/release_seal.py", "the seal of a release's files and evidence, which every channel checks before "
                                  "it uploads"),
    ("tools/ops/release_tail_restore.sh", "the tail's restore step (names the publishing stages)"),
    ("tools/ops/capi_wheel.py", "packs and audits the C library wheels against PyPI's per-file limits"),
    ("packaging/pypi_limits.json", "the per-file limits PyPI granted, read by tools/ops/capi_wheel.py"),
    # (the old measurement build path's rows, tools/release_candidate.py, release_reuse.py,
    # release_requirements.json, release_remote_pack.py, release_verdicts.py and release_native_checks.py, went with
    # the old release graph: lane leftovers-tools, 2026-12-09; the measurement build is tools/release_capi.py
    # candidate, listed above)
    # gate inputs (the old --gpu-smoke wheel smoke and its --from-index user-install checks are deleted with the old
    # release gate, lane verify-in-core round 3: the published check is .github/workflows/published-check.yml)
    ("tools/pypi_wheel_install.py", "installs a published or candidate wheel for the boards and gates"),
    # the record step's shared table that names the steps and their evidence
    ("tools/ops/verdict_table.py", "THE RELEASE RECORD (the record step): the evidence of every step, the adapter's "
                                   "included, by step "
                                   "name"),
    ("tools/release_rehearsal.py", "the release rehearsal: it names the publication to refuse it (no upload, no "
                                   "publishing dispatch) and to read the Trusted Publishers' environments"),
    ("tools/docs_facts.py", "the README facts generator (a published-on-PyPI sentence)"),
)


def reason_for(rel):
    for pattern, why in REASONED:
        if fnmatch.fnmatchcase(rel, pattern):
            return pattern, why
    return None, None


def pypi_scan_chunk(root, rels):
    out = []
    for rel in rels:
        try:
            with open(os.path.join(root, rel), encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        hits = [(k + 1, line.strip()) for k, line in enumerate(lines) if PUBLISH_RE.search(line)]
        if hits:
            out.append((rel, hits))
    return out



def pypi_main(argv=None):
    ap = argparse.ArgumentParser(description="the pypi rule: the package-index publication is named only in the Python adapter")
    ap.add_argument("--root", default=None, help="the worktree root (default: this script's checkout)")
    ap.add_argument("--list", action="store_true", help="print every listed file with its reason and line count")
    args = ap.parse_args(argv)
    root = args.root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    try:
        root = subprocess.run(["git", "-C", root, "rev-parse", "--show-toplevel"], check=True,
                              capture_output=True, text=True).stdout.strip()
        files = subprocess.run(["git", "-C", root, "ls-files", "-z"], check=True,
                               capture_output=True, text=True).stdout.split("\0")
    except (OSError, subprocess.CalledProcessError) as e:
        print("check_python_only_in_adapter --rule pypi: git failed: %s" % e, file=sys.stderr)
        return 2
    files = sorted(f for f in files if f and not f.startswith(PYPI_EXEMPT_PREFIXES))
    workers = max(1, os.cpu_count() or 1)
    size = max(1, (len(files) + workers - 1) // workers)
    chunks = [files[i:i + size] for i in range(0, len(files), size)]
    found = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(pypi_scan_chunk, [root] * len(chunks), chunks):
            found.extend(part)
    found.sort()
    bad, listed = [], []
    for rel, hits in found:
        pattern, why = reason_for(rel)
        if pattern is None:
            bad += [(rel, n, text) for n, text in hits]
        else:
            listed.append((rel, len(hits), why))
    if args.list:
        for rel, n, why in listed:
            print("%s\t%d\t%s" % (rel, n, why))
    if bad:
        names = sorted({b[0] for b in bad})
        print("check_python_only_in_adapter --rule pypi: %d lines in %d files outside python_capi/ (docs/, docs-site/ exempt) name the "
              "package-index publication and are not on the reasoned list:" % (len(bad), len(names)))
        for rel, n, text in bad:
            print("  %s:%d: %s" % (rel, n, text[:200]))
        return 1
    print("check_python_only_in_adapter --rule pypi: %d tracked files outside the adapter read; %d name the publication, every one on "
          "the reasoned list (%d lines)" % (len(files), len(listed), sum(n for _, n, _ in listed)))
    return 0

# ================================================================================================= the fence
RULES = {"imports": imports_main, "src": src_main, "pypi": pypi_main}


def main(argv=None):
    """--rule NAME (default imports), the rest to that rule; `all`: every rule, each given the options it takes."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=False)
    ap.add_argument("--rule", default="imports", choices=tuple(RULES) + ("all",))
    a, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    if a.rule != "all":
        return RULES[a.rule](rest)
    root = []
    for k, word in enumerate(rest):
        if word == "--root" and k + 1 < len(rest):
            root = ["--root", rest[k + 1]]
        elif word.startswith("--root="):
            root = [word]
    imports = root + (["--adapter-imports"] if "--adapter-imports" in rest else [])
    pypi = root + (["--list"] if "--list" in rest else [])
    return max(imports_main(imports), src_main(root), pypi_main(pypi))


if __name__ == "__main__":
    sys.exit(main())
