#!/usr/bin/env python3
"""tools/ops/move_python_adapter_files.py -- the physical move of Python out of the core: every Mojo file that needs
Python goes to the Python adapter's one tree, `bindings/`; every Python-free file leaves it; every reference follows.

THE DESTINATION RULE (pyout-w6-MOVE-RESULT.md gives the reading it rests on):
  * The adapter's tree is `bindings/`. The build reads the binding image roots ONLY there: the per-binding entry and
    the merged roots are generated as `from <name> import build_<name>` and compiled with `-I . -I bindings`
    (tools/merged_bindings.py ENTRY / root_text, bindings/build_host_family.sh, bindings/merged_build.sh, every
    bindings/build_*.sh); merged_bindings.binding_names globs `bindings/_mojolearn*.mojo`; tools/bincache.py,
    tools/hooks/rebuild_fence.py and about sixty other tools build `bindings/<name>.mojo` paths in code. So the roots
    stay, and the one adapter tree is the one the roots are in. `providers/python/` folds into it.
  * A file NEEDS PYTHON when it names Python (the status tool's PY_RE: `from|import (std.)python`,
    `providers.python`, or `PythonObject`) or imports a file that needs Python (a fixpoint over the import graph the
    build resolves). The one admitted edge is the guard's: a native check under `checks/native_tests/` importing an
    image root (`bindings/_mojolearn*.mojo`) to publish its entry row (tools/python_free_dirs.sh).
  * Needs Python, in `bindings/` -> stays; in `providers/python/` -> `bindings/<same name>`. A file the sweep classes
    WORK is `split-first`: its work leaves before it is adapter (the tool holds those rows unless
    --allow-split-first).
  * Python-free, in `bindings/` or `providers/python/`, AND reached from the core side (a library file outside the
    adapter, checks/ included, imports it, directly or through another such file: core_reached) -> the core side:
    `core/` when bindings of more than one release family reach it (bindings/release_families.json, the shared
    family counting as one), else the directory of its own family where its Python-free neighbours (imports and
    importers) live; `core/` when it has none.
  * Python-free and reached by NO core-side file -> the adapter (orchestrator, lane SPLIT 2026-12-05): it is adapter
    plumbing (CPython layout tables, version-tag readers, the door's admission maps) that only adapter files use. In
    `bindings/` it stays; in `providers/python/` it folds into `bindings/` like the rest.
  * tests/, bench/ and experiments/ are not the library: their files stay where they are (their imports follow).
  The map, tools/ops/python_adapter_move_map.tsv, is written by tools/ops/gen_python_adapter_move_map.py from the tree
  and this rule; never by hand.

What is rewritten (the per-kind counts of --dry-run use these names):
  mojo-import        an import statement (the statements tools/bincache.py parse_imports reads: outside docstrings,
                     `from M import ...` and `import M`) whose module no longer resolves to the moved file from the
                     importer's new place; M becomes the dotted path of the file's new place (`providers.python.x`
                     -> `bindings.x`, `bindings.x_run` -> `core.x_run`). An import that still resolves (a bare
                     `from x import` the `-I bindings` root still finds) is left as written.
  mojo-comment       a moved path (`bindings/x.mojo`, `providers/python/x.mojo`) in the `#` tail of a Mojo line
  patch-header       `diff --git`, `---`, `+++`, `rename from/to` lines of every .patch/.diff (the sabotage arms)
  patch-body         the two Mojo rewrites applied inside the hunks of a .mojo patch (line counts never change)
  text-path          a moved path in any other text file: build scripts, bindings/*.json, tools/ (the allowance
                     tables of check_admitted_call.py, mojo_lastuse_allow.txt, python_free_doors.txt, the keys table
                     inputs), tests, python/, packaging/, .github/, verification/ (not records), docs/build/,
                     docs-site/, sabotage TSVs
  text-dotted        a moved module name (`bindings.x`, `providers.python.x`) in the same files
  patch-text         the same text rewrite on a patch's preamble lines (outside headers and hunks)
Never edited: the permanent records of move_core_files.py (docs/TOMBSTONES.md, docs/apple-fast/EXPERIMENTS.md,
experiments/removed/, experiments/tombstones/, verification/records/, docs/rules/RULES_HISTORY.md, CHANGELOG.md, lines
holding a TOMBSTONE or `Restore:` marker), run records under bench/results/ and checks/evidence/ (paths with the
sha256 a past compile read there), the core move's own record and map, dated
notes under docs/ outside docs/build/ and docs-site/ (--docs-all includes them), and Mojo docstrings and string
literals (a string literal can be a refusal text the public API raises; a docstring is told from a triple-quoted
runtime string only by a reader). Everything left is counted and listed, never silently skipped. References this
tool cannot see are listed for hand review: a directory named in code (`ROOT / "providers/python"`, a glob), and a
moved file's path built from parts or written as a regular expression (`ROOT / "bindings" / "x.mojo"`,
`bindings/x\\.mojo`).

  python3 tools/ops/move_python_adapter_files.py                 the dry run (default): every rename, every rewrite,
                                                                 the checks; writes nothing
  python3 tools/ops/move_python_adapter_files.py --apply         the same, then the edits and `git mv`
  python3 tools/ops/move_python_adapter_files.py --rewrite-done --skip-missing [--apply]
                                                                 AFTER A MERGE into the moved tree (lane SPLIT): the
                                                                 rows already moved are rewritten again, so an import
                                                                 or path a merge brought in its old form
                                                                 (`bindings.x_run`, `providers.python.y`) follows the
                                                                 file to its new place; nothing is renamed
  python3 tools/ops/move_python_adapter_files.py --packaging     THE PACKAGING RULE instead of the map (python/ and the
                                                                 wheel build into bindings/, same depth; see "the
                                                                 packaging rule" below): dry run, or --apply

Refusals (exit 2, nothing written), all decided on the planned tree before one byte is written:
  * the map does not cover every Mojo file that needs Python outside tests/bench/experiments, or every Mojo file of
    bindings/ and providers/python/;
  * a destination exists already, two rows share one, or a row's file exists at neither path (--skip-missing);
  * an import that resolved before the move does not resolve after it, or a moved path is left in a file this tool
    edits (outside the never-edited set);
  * exit 4: STALE rows: the tree no longer agrees with the row (a Python-free row now needs Python, an adapter row is
    now Python-free, a core-side destination is now reached by several families); regenerate the map;
  * exit 5 (--apply only): `split-first` rows that would move, without --allow-split-first.
After the edits (--apply only): `git apply --check` of every patch it touched (exit 3 when one broke).

Parallel: files are read, parsed and rewritten by one process per core (the worker count is the cores this process
may use; a worker holds a few MB). The `git mv` step is serial by nature (one index, one lock): one call per
destination directory.
"""
import argparse
import fnmatch
import importlib.util
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAP = "tools/ops/python_adapter_move_map.tsv"
ADAPTER = "bindings"
FOLD = ("providers/python",)
#: Not the library: Python-naming files there stay; their imports are rewritten.
STAY_TOPS = ("tests", "bench", "experiments")
#: The image roots and generated-entry homes the build reads in bindings/ (merged_bindings.py, build_host_family.sh).
PUBLISH = ("bindings/_mojolearn*.mojo", "bindings/entry/*.mojo")
#: The guard's one admitted edge (tools/python_free_dirs.sh import_hits): a native check publishing an image's row.
ADMITTED_EDGES = (("checks/native_tests/*", "bindings/_mojolearn*.mojo"),)
#: Directories that are never a destination for a Python-free file (not a family's kernel directory).
NOT_DESTINATION = ("bindings", "providers", "tests", "bench", "experiments", "checks", "packaging", "tools", "docs",
                   "docs-site", "python", "verification", "release", "build", "adapters")
SUBDIR_NOT_DESTINATION = ("checks", "tests", "examples", "bench", "experiments", "removed")

PROTECTED = ("docs/TOMBSTONES.md", "docs/apple-fast/EXPERIMENTS.md", "experiments/removed/",
             "experiments/tombstones/", "verification/records/", "docs/rules/RULES_HISTORY.md", "CHANGELOG.md",
             # run records: what a run kept, with the code it ran (AGENTS.md "Preserve ... provenance")
             "bench/results/", "checks/evidence/",
             "docs/build/CORE_MOVE_2026-11-28.md", "tools/ops/core_move_map.tsv", DEFAULT_MAP,
             "tools/ops/move_python_adapter_files.py", "tools/ops/gen_python_adapter_move_map.py",
             "tools/ops/check_move_dry_run.py", "tools/test_release_host_build_tokenizer_0857.json",
             # RECORDED verify data (lane audit-t2misc, 2026-12-06): the packaging move (d644b934fd) rewrote
             # python/ to bindings/ inside the reference table's n/a words and the training columns; the ledger pins
             # the table's bytes and every record carries those words, so verify answered NO REFERENCE (exit 5) until
             # 8d18ac95f1 restored them. A recorded word is never rewritten: a new wording is RECORD OWED.
             "python/mojolearn/verify_reference/", "bindings/mojolearn/verify_reference/",
             "python/mojolearn/reference_cards/", "bindings/mojolearn/reference_cards/",
             "verification/training_columns/")

#: Byte formats that are never text, even when every byte decodes as UTF-8 (lane audit-t2misc, 2026-12-06): the
#: packaging move rewrote a path inside checks/native_tests/fixtures/stratified_group.tar (an all-ASCII member), the
#: member grew by 2 bytes past its header's size and every later member's header sat off its 512-byte block.
ARCHIVE_SUFFIXES = (".tar", ".tgz", ".gz", ".zip", ".npz", ".npy", ".onnx", ".pkl", ".bin", ".safetensors", ".whl")


def is_archive(rel, raw):
    """REL is a byte format, not text: by its suffix, or by a POSIX tar header's magic at offset 257."""
    return rel.endswith(ARCHIVE_SUFFIXES) or raw[257:262] == b"ustar"
DOCS_LIVE = ("docs/build/", "docs-site/")
MARKERS = ("TOMBSTONE", "Restore:")

#: The status tool's test of "names Python" (tools/ops/python_out_of_core_status.py PY_RE); load_py_re() reads it
#: from that module when it loads and checks it equals this copy.
PY_RE_TEXT = r"^[ \t]*(from|import)[ \t]+((std\.)?python|providers\.python)([.\s]|$)|PythonObject"

#: bincache.EXTERNAL_TOP is read from tools/bincache.py; this is the fallback.
EXTERNAL_TOP = {"std", "max", "python", "builtin", "memory", "gpu", "sys", "os", "collections", "math", "testing",
                "time", "random", "algorithm", "utils", "bit", "complex", "pathlib", "subprocess", "tempfile",
                "hashlib", "benchmark", "logger", "runtime", "compile", "iter", "io", "format", "layout", "linalg",
                "nn", "extensibility"}

FROM_RE = re.compile(r"^\s*from\s+(\.*[A-Za-z_][\w.]*|\.+)\s+import\s+(.*)$")
IMPORT_RE = re.compile(
    r"^\s*import\s+([A-Za-z_][\w.]*(?:\s+as\s+\w+)?(?:\s*,\s*[A-Za-z_][\w.]*(?:\s+as\s+\w+)?)*)\s*$")
HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
INCLUDE_RE = re.compile(r"-I\s+(\S+)")

_STATE = {}


# ------------------------------------------------------------------ the tree


def cores():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def git(*args, check=True):
    return subprocess.run(["git", "-C", str(ROOT)] + list(args), check=check, capture_output=True, text=True)


def present_files():
    """Tracked and untracked (not ignored) files that exist: what the compiler and the tools would read."""
    tracked = [p for p in git("ls-files", "-z").stdout.split("\0") if p]
    untracked = [p for p in git("ls-files", "-z", "-o", "--exclude-standard").stdout.split("\0") if p]
    return set(p for p in tracked + untracked if (ROOT / p).is_file())


def head_commit():
    out = git("log", "-1", "--format=%h %s", check=False).stdout.strip()
    return out[:90] if out else "?"


def load_module(name, rel):
    """A sibling tool module by path (read-only use), or None when it cannot be loaded."""
    try:
        spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


def load_py_re():
    st = load_module("python_out_of_core_status", "tools/ops/python_out_of_core_status.py")
    if st is not None and hasattr(st, "PY_RE"):
        if st.PY_RE.pattern != PY_RE_TEXT:
            sys.exit("the status tool's PY_RE changed; update PY_RE_TEXT in %s" % __file__)
        return st.PY_RE
    return re.compile(PY_RE_TEXT, re.M)


def external_top():
    bc = load_module("bincache_for_move", "tools/bincache.py")
    return set(getattr(bc, "EXTERNAL_TOP", EXTERNAL_TOP)) if bc is not None else set(EXTERNAL_TOP)


def build_roots():
    """The include roots of the binding compile lines (`-I . -I bindings`), read from the two scripts that compile
    every binding (per-binding host builder and the merged builder). They must agree."""
    found = []
    for rel in ("bindings/build_host_family.sh", "bindings/merged_build.sh"):
        path = ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(errors="replace").replace("\\\n", " ")
        for line in text.splitlines():
            if "mojo build" in line or line.strip().startswith("-I"):
                incs = [i.strip("\"'") for i in INCLUDE_RE.findall(line) if "$" not in i]
                if incs:
                    found.append(tuple(incs))
    roots = sorted(set(found))
    if len(roots) != 1:
        return ["", "bindings/"]
    return ["" if r in (".", "./") else r.rstrip("/") + "/" for r in roots[0]]


def top_of(rel):
    return rel.split("/", 1)[0]


def in_fold(rel):
    return any(rel.startswith(d + "/") for d in FOLD)


def is_publish(rel):
    return any(fnmatch.fnmatchcase(rel, p) for p in PUBLISH)


def admitted_edge(importer, target):
    return any(fnmatch.fnmatchcase(importer, a) and fnmatch.fnmatchcase(target, b) for a, b in ADMITTED_EDGES)


def module_of(path):
    """`bindings/x.mojo` -> `bindings.x`; `a/b/__init__.mojo` -> `a.b`."""
    stem = path[:-len(".mojo")]
    if stem.endswith("/__init__"):
        stem = stem[:-len("/__init__")]
    return stem.replace("/", ".")


# ------------------------------------------------------------------ imports, as the build reads them


def import_statements(text):
    """[(first line index, last line index, form, module, [names])] for every import statement outside a
    docstring: tools/bincache.py parse_imports, statement for statement (the checker compares the two on every
    file), with the line span so a rewrite can touch the module token of exactly the statements the build reads.
    form is "from" or "import"; an `import a, b` statement gives one entry per module, on the same line."""
    out = []
    in_doc = False
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        first = i
        i += 1
        n_quotes = line.count('"""')
        if in_doc:
            if n_quotes % 2 == 1:
                in_doc = False
            continue
        if n_quotes % 2 == 1:
            in_doc = True
            continue
        code = line.split("#", 1)[0]
        m = FROM_RE.match(code)
        if m:
            names = m.group(2).strip()
            if names.startswith("(") and ")" not in names:
                while i < len(lines) and ")" not in names:
                    names += " " + lines[i].split("#", 1)[0]
                    i += 1
            names = names.strip("() \t")
            out.append((first, i - 1, "from", m.group(1), [n.split()[0] for n in names.split(",") if n.strip()]))
            continue
        m = IMPORT_RE.match(code)
        if m:
            for part in m.group(1).split(","):
                out.append((first, first, "import", part.split()[0], []))
    return out


class Resolver:
    """tools/bincache.py resolve() over a set of paths (a planned tree, not the disk): every file an import could
    mean, searching the build's include roots and then the importer's directory; a relative import searches the
    importer's package only. Returns (modules, inits, external): `modules` are the files the import names (the
    module itself, or each named submodule, or every file of a `*` package), `inits` the package `__init__.mojo`
    chain on the way, `external` whether the top name is a package outside the tree."""

    def __init__(self, files, roots, external):
        self.files = files
        self.dirs = {p.rsplit("/", 1)[0] for p in files if "/" in p}
        self.by_dir = {}
        for p in files:
            self.by_dir.setdefault(p.rsplit("/", 1)[0] if "/" in p else "", []).append(p)
        self.roots = roots
        self.external = external

    def resolve(self, module, names, importer, roots_only=False):
        """roots_only: search the include roots alone, not the importer's directory (tools/hooks/mojo_import_graph.py,
        the rebuild fence's graph, searches only those; a move never makes an import depend on the directory)."""
        idir = importer.rsplit("/", 1)[0] + "/" if "/" in importer else ""
        if module.startswith("."):
            dots = len(module) - len(module.lstrip("."))
            base = idir
            for _ in range(dots - 1):
                base = base.rstrip("/").rsplit("/", 1)[0] + "/" if "/" in base.rstrip("/") else ""
            parts = [p for p in module.lstrip(".").split(".") if p]
            search, ext = [base], False
        else:
            parts = module.split(".")
            search = list(self.roots) + ([] if roots_only else [idir])
            ext = parts[0] in self.external
        mods, inits = set(), set()
        for root in search:
            for k in range(1, len(parts) + 1):
                init = root + "/".join(parts[:k]) + "/__init__.mojo"
                if init in self.files:
                    (mods if k == len(parts) else inits).add(init)
            if parts and root + "/".join(parts) + ".mojo" in self.files:
                mods.add(root + "/".join(parts) + ".mojo")
            pkg = root + "/".join(parts) + ("/" if parts else "")
            for name in names:
                if name == "*":
                    d = pkg.rstrip("/")
                    if d in self.dirs:
                        mods.update(p for p in self.by_dir.get(d, ()) if p.endswith(".mojo"))
                    continue
                for cand in (pkg + name + ".mojo", pkg + name + "/__init__.mojo"):
                    if cand in self.files:
                        mods.add(cand)
        return mods, inits, ext


# ------------------------------------------------------------------ the classification the map and its checks share


def _read_parse(rels):
    py_re = _STATE["py_re"]
    out = []
    for rel in rels:
        try:
            text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out.append((rel, bool(py_re.search(text)), [(m, n) for _, _, _, m, n in import_statements(text)]))
    return out


def _init_read(py_re_text):
    _STATE["py_re"] = re.compile(py_re_text, re.M)


def scan_tree(present, workers):
    """{mojo file: (names Python, [(module, names)])}, read in parallel."""
    mojo = sorted(p for p in present if p.endswith(".mojo"))
    batch = max(1, min(64, len(mojo) // (workers * 8) or 1))
    batches = [mojo[i:i + batch] for i in range(0, len(mojo), batch)]
    py_re = load_py_re()
    out = {}
    if workers == 1:
        _init_read(py_re.pattern)
        for b in batches:
            for rel, py, imps in _read_parse(b):
                out[rel] = (py, imps)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_read, initargs=(py_re.pattern,)) as pool:
            for part in pool.map(_read_parse, batches):
                for rel, py, imps in part:
                    out[rel] = (py, imps)
    return out


def import_edges(scan, resolver):
    """{file: set of files it imports (modules and package inits)}, and the unresolved (file, module) pairs."""
    edges, unresolved = {}, []
    for rel, (_, imps) in scan.items():
        got = set()
        for module, names in imps:
            mods, inits, ext = resolver.resolve(module, names, rel)
            if not mods and not inits and not ext:
                unresolved.append((rel, module))
            got |= mods | inits
        got.discard(rel)
        edges[rel] = got
    return edges, unresolved


def needs_python(scan, edges):
    """The fixpoint: a library Mojo file names Python, or imports one that needs Python (the admitted edge aside).
    Files under tests/, bench/, experiments/ are not the library and are left out (they stay)."""
    lib = {f for f in scan if top_of(f) not in STAY_TOPS}
    need = {f for f in lib if scan[f][0]}
    importers = {}
    for f, targets in edges.items():
        if f not in lib:
            continue
        for t in targets:
            if not admitted_edge(f, t):
                importers.setdefault(t, set()).add(f)
    todo = list(need)
    while todo:
        t = todo.pop()
        for f in importers.get(t, ()):
            if f not in need:
                need.add(f)
                todo.append(f)
    return need


def core_reached(scan, edges, need):
    """The Python-free files of bindings/ and providers/python/ that the core side reaches: imported by a library file
    outside the adapter and the fold (core and kernel directories, checks/), directly or through another such
    Python-free adapter file. Only these leave the adapter (orchestrator, lane SPLIT 2026-12-05): a Python-free file
    no core or checks file reaches is adapter plumbing (CPython layout tables, the door's version-tag and admission
    maps) and stays in the adapter's tree. Edges into a file that needs Python are not followed (the admitted edge
    of a native check to an image root reaches no Python-free file through it)."""
    adapter_side = lambda f: f.startswith(ADAPTER + "/") or in_fold(f)
    reached = set()
    todo = []
    for f, targets in edges.items():
        if adapter_side(f) or top_of(f) in STAY_TOPS:
            continue
        for t in targets:
            if adapter_side(t) and t not in need and t not in reached:
                reached.add(t)
                todo.append(t)
    while todo:
        f = todo.pop()
        for t in edges.get(f, ()):
            if adapter_side(t) and t not in need and t not in reached:
                reached.add(t)
                todo.append(t)
    return reached


def release_families():
    path = ROOT / "bindings/release_families.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("families", {})


def family_reach(edges, families, files):
    """{file: set of release families whose bindings reach it}: move_core_files.family_reach over these edges, from
    each binding's module body (the generated entry imports only that)."""
    reach = {}
    for family, bindings in families.items():
        done = set()
        todo = ["bindings/%s.mojo" % b for b in bindings]
        while todo:
            f = todo.pop()
            if f in done or f not in files:
                continue
            done.add(f)
            todo.extend(edges.get(f, ()))
        for f in done:
            reach.setdefault(f, set()).add(family)
    return reach


def side_of(dest):
    """Where a destination lies: 'adapter' (bindings/), 'stay-top' (tests/bench/experiments) or 'core'."""
    if dest == ADAPTER or dest.startswith(ADAPTER + "/"):
        return "adapter"
    if top_of(dest) in STAY_TOPS:
        return "stay-top"
    return "core"


# ------------------------------------------------------------------ the map


def read_map(path):
    """[(path, action, destination, class, families, reason)] in file order; '#' lines are comments."""
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if cols[0] == "path":
            continue
        if len(cols) < 6:
            sys.exit("%s:%d: fewer than six columns" % (path, n))
        old, action, dest = cols[0], cols[1], cols[2]
        if action not in ("move", "stay", "split-first"):
            sys.exit("%s:%d: unknown action %r" % (path, n, action))
        if action == "move" and (not dest.endswith(".mojo") or dest == old):
            sys.exit("%s:%d: a move row needs a different <dir>/<name>.mojo destination" % (path, n))
        if action == "stay" and dest not in ("-", old):
            sys.exit("%s:%d: a stay row's destination is '-'" % (path, n))
        rows.append((old, action, dest if dest != "-" else old, cols[3], cols[4], cols[5]))
    return rows


# ------------------------------------------------------------------ the rewrites


def comment_start(line):
    """Index of the `#` that starts the comment tail, or -1. A `#` inside a quoted string does not count."""
    quote = None
    i = 0
    while i < len(line):
        c = line[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "#":
            return i
        i += 1
    return -1


class Rewriter:
    """The rewrites of one planned move. One instance per worker, built from the renames and the two trees."""

    def __init__(self, renames, files_before, files_after, roots, external):
        self.rename = dict(renames)
        self.before = Resolver(files_before, roots, external)
        self.after = Resolver(files_after, roots, external)
        self.mod = {module_of(o): module_of(n) for o, n in renames}
        olds = sorted(self.rename, key=len, reverse=True)
        alt = "|".join(re.escape(o[:-len(".mojo")]) for o in olds) or r"(?!x)x"
        dotted = "|".join(re.escape(module_of(o)) for o in olds) or r"(?!x)x"
        self.path_re = re.compile(r"(?<![A-Za-z0-9_.\-])(%s)\.mojo(?![A-Za-z0-9_])" % alt)
        self.dotted_re = re.compile(r"(?<![A-Za-z0-9_./\-])(%s)(?![A-Za-z0-9_])" % dotted)
        self.hint = ("bindings", "providers")
        # a moved file's path built from parts (`ROOT / "bindings" / "x.mojo"`, `os.path.join("bindings", "x.mojo")`)
        # or written as a regular expression (`bindings/x\.mojo`): no text rewrite sees it; listed for hand review
        stems = "|".join(sorted({re.escape(o.rsplit("/", 1)[1][:-len(".mojo")]) for o in olds}, key=len,
                                reverse=True)) or r"(?!x)x"
        self.built_re = re.compile(
            r"[\"'](?:bindings|providers/python)[\"']\s*[/,]\s*[\"'](?:%s)\.mojo[\"']"
            r"|(?:bindings|providers/python)/(?:%s)\\\.mojo" % (stems, stems))
        self.mojo_hunk_lines = set()  # line numbers of the Mojo hunk bodies of the last patch rewritten

    def _path_sub(self, m):
        return self.rename[m.group(1) + ".mojo"]

    def _dot_sub(self, m):
        return self.mod[m.group(1)]

    def import_fix(self, form, module, names, importer):
        """(new module or None, problem or None) for one statement of IMPORTER (its path before the move)."""
        mods, inits, ext = self.before.resolve(module, names, importer)
        if not mods and not inits:
            return None, None  # unresolved before the move (or external): not this tool's
        moved = {t for t in mods | inits if t in self.rename}
        new_importer = self.rename.get(importer, importer)
        if not moved and new_importer == importer:
            return None, None
        want = {self.rename.get(t, t) for t in mods}
        # found through the include roots before -> must be found through them after (never through the directory)
        via_roots = mods <= self.before.resolve(module, names, importer, roots_only=True)[0]
        amods, _, _ = self.after.resolve(module, names, new_importer, roots_only=via_roots)
        if want <= amods:
            return None, None
        parts = [p for p in module.lstrip(".").split(".") if p]
        selves = [t for t in mods if parts and module_of(t).split(".")[-len(parts):] == parts]
        named = [t for t in mods if t not in selves and module_of(t).rsplit(".", 1)[-1] in names]
        cands = []
        # The module itself (moved, or the importer moved away from it): the dotted path of its new place.
        if len(selves) == 1:
            cands.append(module_of(self.rename.get(selves[0], selves[0])))
        # `from pkg import a, b` where a, b are modules: the package they all sit in after the move.
        if named and not selves:
            dirs = {self.rename.get(t, t).rsplit("/", 1)[0] for t in named}
            if len(dirs) == 1:
                cands.append(dirs.pop().replace("/", "."))
        for cand in cands:
            # a rewritten import is a dotted path from the repository root: found through the roots alone
            got, _, _ = self.after.resolve(cand, names, new_importer, roots_only=True)
            if want <= got:
                return cand, None
        return None, "cannot rewrite `%s %s` in %s (names %s)" % (form, module, importer, ",".join(names[:4]))

    def rewrite_mojo(self, text, importer, counts, kinds=("mojo-import", "mojo-comment"), changes=None):
        """Imports the build reads, then moved paths in comment tails. Docstrings and string literals untouched."""
        lines = text.split("\n")
        problems = []
        for first, last, form, module, names in import_statements(text):
            new, why = self.import_fix(form, module, names, importer)
            if why:
                problems.append((first + 1, why))
            if not new:
                continue
            line = lines[first]
            if form == "from":
                pat = re.compile(r"^(\s*from\s+)" + re.escape(module) + r"(\s+import\b)")
                repl = lambda m: m.group(1) + new + m.group(2)
            else:
                pat = re.compile(r"(?<![\w.])" + re.escape(module) + r"(?![\w.])")
                repl = lambda m: new
            cut = comment_start(line)
            code, tail = (line, "") if cut < 0 else (line[:cut], line[cut:])
            fixed, k = pat.subn(repl, code, count=1)
            if k:
                lines[first] = fixed + tail
                counts[kinds[0]] = counts.get(kinds[0], 0) + 1
                if changes is not None:
                    changes.append((first + 1, kinds[0], line.strip(), lines[first].strip()))
            else:
                problems.append((first + 1, "import token not found for `%s`" % module))
        for i, line in enumerate(lines):
            if "#" not in line or not any(h in line for h in self.hint) or any(mk in line for mk in MARKERS):
                continue
            cut = comment_start(line)
            if cut < 0:
                continue
            tail, k = self.path_re.subn(self._path_sub, line[cut:])
            if k:
                lines[i] = line[:cut] + tail
                counts[kinds[1]] = counts.get(kinds[1], 0) + k
                if changes is not None:
                    changes.append((i + 1, kinds[1], line.strip(), lines[i].strip()))
        return "\n".join(lines), problems

    def text_line(self, line, counts, kinds=("text-path", "text-dotted")):
        if not any(h in line for h in self.hint) or any(mk in line for mk in MARKERS):
            return line
        new, k = self.path_re.subn(self._path_sub, line)
        if k:
            counts[kinds[0]] = counts.get(kinds[0], 0) + k
        new, k2 = self.dotted_re.subn(self._dot_sub, new)
        if k2:
            counts[kinds[1]] = counts.get(kinds[1], 0) + k2
        return new

    def rewrite_text(self, text, counts, changes=None):
        out = []
        for i, line in enumerate(text.split("\n")):
            new = self.text_line(line, counts)
            if new != line and changes is not None:
                changes.append((i + 1, "text", line.strip(), new.strip()))
            out.append(new)
        return "\n".join(out)

    def rewrite_patch(self, text, counts, changes=None):
        """Headers by path; a .mojo hunk's lines by the Mojo rewrite of the file it patches (its imports resolved
        from that file's place), other hunks by the text rewrite. Hunk line counts come from the `@@` header."""
        out = []
        old_left = new_left = 0
        target = None
        problems = []
        self.mojo_hunk_lines = set()
        for n, line in enumerate(text.split("\n"), 1):
            if old_left > 0 or new_left > 0:
                tag = line[:1]
                if tag == "\\":
                    out.append(line)
                    continue
                if tag == "-":
                    old_left -= 1
                elif tag == "+":
                    new_left -= 1
                else:
                    old_left -= 1
                    new_left -= 1
                body = line[1:]
                if target and target.endswith(".mojo"):
                    nb, probs = self.rewrite_mojo(body, target, counts, ("patch-body-import", "patch-body-comment"))
                    problems.extend((n, p) for _, p in probs)
                    # a docstring or string line of the patched Mojo file stays as the file keeps it
                    self.mojo_hunk_lines.add(n)
                else:
                    nb = self.text_line(body, counts, ("patch-body-path", "patch-body-dotted"))
                if nb != body and changes is not None:
                    changes.append((n, "patch-body", line.strip(), (tag + nb).strip()))
                out.append(tag + nb)
                continue
            m = HUNK_RE.match(line)
            if m:
                old_left = int(m.group(1)) if m.group(1) is not None else 1
                new_left = int(m.group(2)) if m.group(2) is not None else 1
                out.append(line)
                continue
            if line.startswith(("diff --git ", "--- ", "+++ ", "rename from ", "rename to ", "Index: ")):
                if line.startswith("+++ "):
                    # the patched file at its place BEFORE the move (imports in the hunk resolve from there)
                    p = line[4:].split("\t")[0].strip()
                    target = p[2:] if p.startswith("b/") else (None if p == "/dev/null" else p)
                new, k = self.path_re.subn(self._path_sub, line)
                if k:
                    counts["patch-header"] = counts.get("patch-header", 0) + k
                    if changes is not None:
                        changes.append((n, "patch-header", line.strip(), new.strip()))
                out.append(new)
                continue
            # the preamble (a commit message, a description) and `index` lines: plain text
            new = self.text_line(line, counts, ("patch-text-path", "patch-text-dotted"))
            if new != line and changes is not None:
                changes.append((n, "patch-text", line.strip(), new.strip()))
            out.append(new)
        return "\n".join(out), problems

    def left(self, line):
        """How many references to a moved file the line still holds."""
        if not any(h in line for h in self.hint):
            return 0
        return len(self.path_re.findall(line)) + len(self.dotted_re.findall(line))


def protected(rel):
    return any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in PROTECTED)


def category(rel):
    """Where a text reference lives, for the per-place counts."""
    if rel.endswith(".mojo"):
        return "mojo:" + top_of(rel)
    if rel.endswith((".patch", ".diff")):
        return "patch"
    if rel.startswith("bindings/") and rel.endswith(".json"):
        return "bindings-group-json"
    if rel.endswith(".sh") or rel.startswith("bindings/"):
        return "build-script"
    if rel.startswith(".github/"):
        return "github-workflow"
    if rel in ("tools/check_admitted_call.py", "tools/mojo_lastuse_allow.txt", "tools/python_free_doors.txt"):
        return "allowance-table:" + rel
    if rel.startswith("tools/"):
        return "tools"
    if rel.startswith("python/"):
        return "python-package"
    if rel.startswith(("docs/", "docs-site/")):
        return "docs"
    if rel.startswith("verification/"):
        return "verification"
    return "other:" + top_of(rel)


#: A directory of the moved files named in code (a path built from parts, a glob, a package name): listed for review.
DIR_REF_RE = re.compile(r"providers/python(?!/[\w.]+\.mojo)|providers\.python(?![\w.])|[\"']providers[\"']\s*/\s*"
                        r"[\"']python[\"']|providers/python/\*")


def _init_work(renames, files_before, files_after, roots, external, docs_all, write, record):
    _STATE["rw"] = Rewriter(renames, files_before, files_after, roots, external)
    _STATE["docs_all"] = docs_all
    _STATE["write"] = write
    _STATE["record"] = record


def _work(rels):
    """One batch: (rel, counts, changed, changes, left, problems, dir_refs, why_frozen, binary, new_text_or_None)."""
    rw = _STATE["rw"]
    res = []
    for rel in rels:
        path = ROOT / rel
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        is_mojo = rel.endswith(".mojo")
        if b"bindings" not in raw and b"providers" not in raw and not (is_mojo and rel in rw.rename):
            if not is_mojo:
                continue
        try:
            if is_archive(rel, raw):
                raise UnicodeDecodeError("utf-8", b"", 0, 1, "an archive is never rewritten as text")
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            if b"bindings/" in raw or b"providers/" in raw:
                res.append((rel, {}, False, [], [], [], [], None, True, (None, None)))
            continue
        counts, changes, problems, left, dir_refs = {}, [], [], [], []
        frozen = protected(rel) or (rel.startswith("docs/") and not rel.startswith(DOCS_LIVE)
                                    and not _STATE["docs_all"])
        why = None
        if frozen:
            new = text
            why = "permanent record" if protected(rel) else "dated note under docs/"
        elif is_mojo:
            new, problems = rw.rewrite_mojo(text, rel, counts, changes=changes)
        elif rel.endswith((".patch", ".diff")):
            new, problems = rw.rewrite_patch(text, counts, changes=changes)
        else:
            new = rw.rewrite_text(text, counts, changes=changes)
        hunk_mojo = rw.mojo_hunk_lines if rel.endswith((".patch", ".diff")) and not frozen else set()
        if not frozen and ("bindings" in new or "providers" in new):
            for n, line in enumerate(new.split("\n"), 1):
                k = rw.left(line)
                if k:
                    # soft: a Mojo docstring or string literal, in a source or in a Mojo hunk of a patch
                    left.append((n, line.strip()[:200], any(mk in line for mk in MARKERS),
                                 is_mojo or n in hunk_mojo))
                if not is_mojo and (("providers" in line and DIR_REF_RE.search(line))
                                    or (("bindings" in line or "providers" in line) and rw.built_re.search(line))):
                    dir_refs.append((n, line.strip()[:200]))
        changed = new != text
        if changed and _STATE["write"]:
            path.write_bytes(new.encode("utf-8"))
        imports_after = ([(m, n) for _, _, _, m, n in import_statements(new)] if is_mojo and changed else None)
        res.append((rel, counts, changed, changes if _STATE["record"] else [], left, problems, dir_refs, why,
                    False, (new if (changed and _STATE["record"] == "text") else None, imports_after)))
    return res


def run_rewrites(files, renames, files_before, files_after, roots, external, docs_all, write, workers, record):
    """Every file's rewrite, in parallel. record: False (counts only), True (changes), "text" (changes + text)."""
    batch = max(1, min(64, len(files) // (workers * 8) or 1))
    batches = [files[i:i + batch] for i in range(0, len(files), batch)]
    args = (renames, files_before, files_after, roots, external, docs_all, write, record)
    results = []
    if workers == 1:
        _init_work(*args)
        for b in batches:
            results.extend(_work(b))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_work, initargs=args) as pool:
            for part in pool.map(_work, batches):
                results.extend(part)
    return results


# ------------------------------------------------------------------ the plan


def plan(map_path, args_allow_split, skip_missing, workers, docs_all=False, record=True, rewrite_done=False):
    """Everything the dry run decides, in memory. Returns a dict (see the keys at the end).
    rewrite_done (--rewrite-done, after a merge into the moved tree): the rows already moved are rewritten again as
    if the move were still to come, so an import or path a merge brought in its OLD form (`from bindings.x_run`,
    `providers.python.y`, a file at the old path) is rewritten to the new place; nothing is renamed for them."""
    rows = read_map(map_path)
    present = present_files()
    roots = build_roots()
    external = external_top()
    scan = scan_tree(present, workers)
    mojo_before = {p for p in present if p.endswith(".mojo")}
    resolver = Resolver(mojo_before, roots, external)
    edges, unres_before = import_edges(scan, resolver)
    need = needs_python(scan, edges)
    reach = family_reach(edges, release_families(), mojo_before)
    reached = core_reached(scan, edges, need)

    problems, stale, held = [], [], []
    row_of = {}
    for r in rows:
        if r[0] in row_of:
            problems.append("two rows for %s" % r[0])
        row_of[r[0]] = r
    # coverage: every library file that needs Python, every Mojo file of the adapter tree and of the fold
    for f in sorted(mojo_before):
        wants = (f in need) or f.startswith(ADAPTER + "/") or in_fold(f) or (top_of(f) in STAY_TOPS and scan[f][0])
        if wants and f not in row_of:
            done = any(r[2] == f and r[0] not in present for r in rows)
            if not done:
                problems.append("the map has no row for %s (%s)" % (
                    f, "needs Python" if f in need else "names Python" if scan[f][0] else "in the adapter tree"))
    pending, done, missing = [], [], []
    for old, action, dest, cls, fams, reason in rows:
        moving = dest != old and action in ("move", "split-first")
        if not moving:
            if old not in present:
                missing.append("%s (stay row; the file is gone)" % old)
            continue
        if action == "split-first" and not args_allow_split:
            held.append("%s -> %s" % (old, dest))
            continue
        if old in present and dest in present:
            problems.append("destination exists already: %s -> %s" % (old, dest))
        elif old in present:
            pending.append((old, dest))
        elif dest in present:
            done.append((old, dest))
        else:
            missing.append("%s -> %s" % (old, dest))
    seen = {}
    for old, action, dest, *_ in rows:
        if dest != old:
            if dest in seen:
                problems.append("two rows share the destination %s: %s and %s" % (dest, seen[dest], old))
            seen[dest] = old
    if missing and not skip_missing:
        problems.extend("the file exists at neither path (--skip-missing): " + m for m in missing)
    # staleness: the row must agree with the tree as it is now
    for old, action, dest, cls, fams, reason in rows:
        if old not in present or not old.endswith(".mojo"):
            continue
        lib = top_of(old) not in STAY_TOPS
        side = side_of(dest)
        if lib and old in need and side != "adapter":
            stale.append("%s now needs Python; the row sends it to %s" % (old, dest))
        if lib and old not in need and side == "adapter" and not is_publish(old) and old in reached:
            stale.append("%s is now Python-free and reached from the core side; the row keeps it in the adapter "
                         "tree (%s)" % (old, dest))
        if lib and old not in need and side == "core" and dest != old and old not in reached:
            stale.append("%s is no longer reached from the core side; the row sends it to %s" % (old, dest))
        if side == "core" and dest != old and not dest.startswith("core/"):
            fam = sorted(reach.get(old, ()))
            if len(fam) > 1:
                stale.append("%s is now reached by %s; a family destination (%s) no longer holds" % (
                    old, ",".join(fam), dest))
    renames = sorted(pending)
    rename = dict(renames)
    after_present = (present - set(rename)) | set(rename.values())
    mojo_after = {p for p in after_present if p.endswith(".mojo")}
    files = sorted(present)
    rw_renames, rw_before = renames, mojo_before
    if rewrite_done and done:
        # the old paths stand in the "before" tree for the rows already moved, so the old forms resolve there
        rw_renames = sorted(renames + done)
        rw_before = (mojo_before - {d for _, d in done}) | {o for o, _ in done if o.endswith(".mojo")}
    results = run_rewrites(files, rw_renames, rw_before, mojo_after, roots, external, docs_all, False, workers,
                           record)
    return dict(rows=rows, present=present, roots=roots, external=external, scan=scan, edges=edges, need=need,
                reach=reach, unres_before=unres_before, problems=problems, stale=stale, held=held, pending=renames,
                done=done, missing=missing, mojo_before=mojo_before, mojo_after=mojo_after, results=results,
                rw_renames=rw_renames, rw_before=rw_before)


# ------------------------------------------------------------------ the packaging rule (--packaging)
#
# THE PACKAGING DESTINATION (lane w7-MOVE-PREP, 2026-12-05; proposal for the orchestrator): the Python package, its
# build metadata and the wheel build join the adapter's one tree, at the SAME DEPTH, so that no path a script
# computes from its own place (`Path(__file__).parents[k]`, `../`) changes meaning:
#     python/<entry>        -> bindings/<entry>     pyproject.toml, setup.py, pytest.ini, mojolearn_diagnostics.py,
#                                                   .gitignore, mojolearn/ (the package, its tests, the build output
#                                                   directories the Mojo builds write)
#     packaging/<entry>     -> bindings/<entry>     the wheel build and its checks: linux/, macos/, portable_math/,
#                                                   wheel_ci.py, pypi_limits.*, the alpha verifiers ...
#     packaging/native/, packaging/native_only/     STAY: the native Mojo distribution (mojolearn.mojoc) and the
#                                                   native-only smoke cases are the core's packaging, not Python's
# Not `bindings/python/`: under the binding compile lines' `-I bindings` a directory named `python` would sit where
# `from python import ...` is resolved. Not `bindings/<sub>/`: one level deeper breaks every parents[k] in the moved
# scripts (61 lines in python/, 50 in packaging/ at 02d2bc21bd). The GitHub workflows stay in .github/workflows
# (GitHub reads only there) and tools/release.py stays: both get their paths rewritten, and the publish steps of
# release.py are listed for a hand split. Rewritten: every `python/<entry>` and `packaging/<entry>` path token (any
# parent: `./`, `../`, `$ROOT/`, an absolute checkout) in every text file this tool edits, Mojo comment tails
# included. Listed, never rewritten: a link pinned to a ref (`/blob/<ref>/python/...`), a Mojo docstring or string,
# and a directory named in code (`ROOT / "python"`, `cd python`, `working-directory: python`, `PYTHONPATH=python`,
# `cwd=`, a glob).

PACKAGING_MOVES = (("python", ADAPTER, ()), ("packaging", ADAPTER, ("native", "native_only")))
# The hand split is done (lane RELSPLIT, 2026-12-05): the publication steps live in bindings/pypi/release_pypi.py with
# release_testpypi_rehearsal.py, release_published_install.py and release_linux_publish.sh; what this lists in
# tools/release.py now is its step registration, its --publish flag and its docstring.
PUBLISH_SPLIT = ("tools/release.py",)
PUBLISH_RE = re.compile(r"\btwine\b|\bupload\b|trusted.publish|pypi\.org|test\.pypi|\bpublish_", re.I)
PINNED_RE = re.compile(r"/(?:blob|tree|raw)/[^/\s]+/$")
PKG_DIRCODE_RE = re.compile("|".join((
    r"/\s*[\"'](?:python|packaging)[\"']",
    r"[\"'](?:python|packaging)[\"']\s*/",
    r"join\([^)\n]*[\"'](?:python|packaging)[\"']\s*[,)]",
    r"\bcd\s+[\"']?(?:\$\{?\w+\}?/|\.\./|\./)*packaging(?=$|[\s\"';&)|])",
    r"working-directory:\s*[\"']?(?:\./)?packaging(?=$|[\s\"'])",
    r"\bcwd\s*[=:]\s*[\"']?(?:\./)?(?:python|packaging)\b",
    r"(?:\s-C|--directory|--rootdir|--cwd)[ =][\"']?(?:\./)?(?:python|packaging)\b",
    r"PYTHONPATH\s*[=:][^\n]*(?<![\w\-./])packaging(?![\w\-.])",
    r"[\"'`](?:\./)?(?:python|packaging)/[\"'`]",
    r"(?<![\w\-.])(?:python|packaging)/\*")))


#: The repository's python/ directory as a whole (it moves entire, so every such use means bindings/ after the move),
#: in the three forms that cannot mean anything else: a PYTHONPATH value, `cd python`, `working-directory: python`.
PKG_PYTHONPATH_RE = re.compile(r"(PYTHONPATH(?:\s*=\s*|:\s+))(\"[^\"]*\"|'[^']*'|.*$)")
PKG_PYTHONPATH_YAML_RE = re.compile(r"^\s*-?\s*PYTHONPATH:\s")
PKG_DIR_TOKEN_RE = re.compile(r"(?<![\w\-.])python(?=$|[:\"'}\s;)])")
PKG_CD_RE = re.compile(r"(\bcd\s+[\"']?(?:\$\{?\w+\}?/|\.\./|\./)*)python(?=$|[\s\"';&)|])")
PKG_WD_RE = re.compile(r"(working-directory:\s*[\"']?(?:\./)?)python(?=$|[\s\"'])")


def _pkg_dir_tokens(line, counts):
    """`python` as the whole directory, rewritten to the adapter tree in the three unambiguous forms."""
    def value(m):
        val = m.group(2)
        if not PKG_PYTHONPATH_YAML_RE.match(line) and not val.startswith(("\"", "'")):
            head, sep, tail = val.partition(" ")  # a shell assignment's value ends at the first blank
            new, k = PKG_DIR_TOKEN_RE.subn(ADAPTER, head)
            val2 = new + sep + tail
        else:
            val2, k = PKG_DIR_TOKEN_RE.subn(ADAPTER, val)
        if k:
            counts["pythonpath"] = counts.get("pythonpath", 0) + k
        return m.group(1) + val2

    if "PYTHONPATH" in line:
        line = PKG_PYTHONPATH_RE.sub(value, line)
    for kind, rx in (("cd", PKG_CD_RE), ("working-directory", PKG_WD_RE)):
        line, k = rx.subn(lambda m: m.group(1) + ADAPTER, line)
        if k:
            counts[kind] = counts.get(kind, 0) + k
    return line


def packaging_renames(present):
    """[(old entry, new entry, [tracked files under it])] of the packaging rule, and the problems."""
    tracked = [p for p in git("ls-files", "-z").stdout.split("\0") if p]
    out, problems = [], []
    for src, dst, keep in PACKAGING_MOVES:
        tops = {}
        for p in tracked:
            if p.startswith(src + "/"):
                tops.setdefault(p.split("/", 2)[1], []).append(p)
        for top in sorted(tops):
            if top in keep:
                continue
            old, new = src + "/" + top, dst + "/" + top
            if (ROOT / new).exists() or any(q == new or q.startswith(new + "/") for q in present):
                problems.append("destination exists already: %s -> %s" % (old, new))
            out.append((old, new, sorted(tops[top])))
    return out, problems


def _pkg_init(entries, docs_all, write):
    alts = {}
    for old, new, _ in entries:
        src, top = old.split("/", 1)
        alts.setdefault(src, []).append(top)
    parts = ["%s/(?:%s)" % (re.escape(src), "|".join(re.escape(t) for t in sorted(tops, key=len, reverse=True)))
             for src, tops in sorted(alts.items())]
    _STATE["pkg_re"] = re.compile(r"(?<![\w\-.])(?:%s)(?![\w\-])" % "|".join(parts))
    _STATE["pkg_map"] = {old: new for old, new, _ in entries}
    _STATE["docs_all"] = docs_all
    _STATE["write"] = write


def _pkg_sub_line(line, counts, kind, pinned):
    """The line with every packaging path token rewritten (pinned links kept and recorded)."""
    pkg_re, pmap = _STATE["pkg_re"], _STATE["pkg_map"]

    def sub(m):
        if PINNED_RE.search(line[:m.start()]):
            pinned.append(line.strip()[:200])
            return m.group(0)
        src, rest = m.group(0).split("/", 1)
        counts[kind] = counts.get(kind, 0) + 1
        return pmap[src + "/" + rest.split("/", 1)[0]].split("/", 1)[0] + "/" + rest

    return pkg_re.sub(sub, line)


def _pkg_work(rels):
    """One batch: (rel, counts, changed, pinned, left_mojo, dircode, frozen, binary)."""
    res = []
    for rel in rels:
        path = ROOT / rel
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"python" not in raw and b"packaging" not in raw:
            continue
        try:
            if is_archive(rel, raw):
                raise UnicodeDecodeError("utf-8", b"", 0, 1, "an archive is never rewritten as text")
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            if b"python/" in raw or b"packaging/" in raw:
                res.append((rel, {}, False, [], [], [], False, True))
            continue
        frozen = protected(rel) or (rel.startswith("docs/") and not rel.startswith(DOCS_LIVE)
                                    and not _STATE["docs_all"])
        counts, pinned, left, dircode = {}, [], [], []
        is_mojo = rel.endswith(".mojo")
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if "python" not in line and "packaging" not in line:
                continue
            if frozen or any(mk in line for mk in MARKERS):
                if _STATE["pkg_re"].search(line):
                    counts["frozen"] = counts.get("frozen", 0) + 1
                continue
            if is_mojo:
                cut = comment_start(line)
                code, tail = (line, "") if cut < 0 else (line[:cut], line[cut:])
                if _STATE["pkg_re"].search(code):
                    left.append((i + 1, line.strip()[:200]))
                if tail:
                    lines[i] = code + _pkg_sub_line(tail, counts, "mojo-comment", pinned)
            else:
                lines[i] = _pkg_sub_line(_pkg_dir_tokens(line, counts), counts, "text-path", pinned)
                if PKG_DIRCODE_RE.search(lines[i]):
                    dircode.append((i + 1, lines[i].strip()[:200]))
        new = "\n".join(lines)
        changed = new != text
        if changed and _STATE["write"]:
            path.write_bytes(new.encode("utf-8"))
        res.append((rel, counts, changed, pinned, left, dircode, frozen, False))
    return res


def packaging_plan(workers, docs_all, write):
    present = present_files()
    entries, problems = packaging_renames(present)
    files = sorted(present)
    batch = max(1, min(64, len(files) // (workers * 8) or 1))
    batches = [files[i:i + batch] for i in range(0, len(files), batch)]
    results = []
    if workers == 1:
        _pkg_init(entries, docs_all, write)
        for b in batches:
            results.extend(_pkg_work(b))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_pkg_init,
                                 initargs=(entries, docs_all, write)) as pool:
            for part in pool.map(_pkg_work, batches):
                results.extend(part)
    return entries, problems, results


def packaging_main(args, workers):
    """--packaging: the dry run (default) or the apply of the packaging rule above."""
    entries, problems, results = packaging_plan(workers, args.docs_all, False)
    totals, by_place, changed, pinned, left, dircode, frozen, binary = {}, {}, [], [], [], [], set(), []
    for rel, counts, ch, pin, lft, dc, fz, is_bin in results:
        if is_bin:
            binary.append(rel)
            continue
        for kind, n in counts.items():
            if kind == "frozen":
                frozen.add(rel)
                continue
            totals[kind] = totals.get(kind, 0) + n
            place = "pixi" if rel in ("pixi.toml", "pixi.lock") else category(rel)
            by_place["%s [%s]" % (kind, place)] = by_place.get("%s [%s]" % (kind, place), 0) + n
        if ch:
            changed.append(rel)
        pinned += ["%s: %s" % (rel, p) for p in pin]
        left += ["%s:%d: %s" % (rel, n, s) for n, s in lft]
        dircode += ["%s:%d: %s" % (rel, n, s) for n, s in dc]
    tracked_moved = sum(len(f) for _, _, f in entries)
    depth = [(o, n) for o, n, _ in entries if o.count("/") != n.count("/")]
    publish = []
    for rel in PUBLISH_SPLIT:
        path = ROOT / rel
        if not path.is_file():
            continue
        fn = "-"
        for n, line in enumerate(path.read_text(errors="replace").split("\n"), 1):
            m = re.match(r"\s*def\s+(\w+)", line)
            if m:
                fn = m.group(1)
            if PUBLISH_RE.search(line):
                publish.append("%s:%d (%s): %s" % (rel, n, fn, line.strip()[:160]))
    print("head: %s" % head_commit())
    print("packaging rule: %d entries move (%d tracked files), %d depth-changing renames" % (
        len(entries), tracked_moved, len(depth)))
    for old, new, files in entries:
        print("  %-48s -> %-40s %d files" % (old, new, len(files)))
    print("kept in place: %s" % ", ".join("%s/%s" % (s, k) for s, _, keep in PACKAGING_MOVES for k in keep))
    print("workers: %d of %d cores; files naming python or packaging: %d; files to edit: %d" % (
        workers, cores(), len(results), len(changed)))
    print("references rewritten, by kind:")
    for kind in sorted(totals):
        print("  %-22s %d" % (kind, totals[kind]))
    print("references rewritten, by place:")
    for key in sorted(by_place):
        print("  %-64s %d" % (key, by_place[key]))
    show("problems", problems, args.limit)
    show("binary files naming python/ or packaging/ (not read)", binary, 10)
    show("left as written: permanent records, dated notes and TOMBSTONE lines (files)", sorted(frozen),
         min(args.limit, 15))
    show("left as written: links pinned to a ref", sorted(pinned), args.limit)
    show("left as written: Mojo docstrings and string literals naming a moved path", sorted(left), args.limit)
    show("for hand review: the directory named in code (a built path, cd, working-directory, PYTHONPATH, cwd, glob)",
         sorted(dircode), args.limit)
    show("for a hand split: the PyPI publish steps of the release tools (they stay in tools/)", publish, args.limit)
    if args.report:
        Path(args.report).write_text(json.dumps(dict(
            entries=[(o, n, len(f)) for o, n, f in entries], totals=totals, by_place=by_place, changed_files=changed,
            problems=problems, binary=binary, frozen=sorted(frozen), pinned=sorted(pinned), left_mojo=sorted(left),
            dir_refs=sorted(dircode), publish=publish, depth=depth), indent=1))
    if problems:
        print("DRY RUN: would refuse." if not args.apply else "REFUSED: nothing was written.")
        return 2
    if not args.apply:
        print("DRY RUN: nothing was written.")
        return 0
    packaging_plan(workers, args.docs_all, True)
    for old, new, _ in entries:
        (ROOT / new).parent.mkdir(parents=True, exist_ok=True)
        git("mv", "--", old, new)  # a directory moves whole on disk, its untracked build outputs with it
    print("moved %d entries, edited %d files; review `git status --short | head` and the hand-review list, commit."
          % (len(entries), len(changed)))
    return 0


def show(title, rows, limit):
    print("%s: %d" % (title, len(rows)))
    for row in rows[:limit]:
        print("  " + row)
    if len(rows) > limit:
        print("  ... %d more (--report FILE writes all of them)" % (len(rows) - limit))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--map", default=DEFAULT_MAP)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="the default: print the plan, write nothing")
    mode.add_argument("--apply", action="store_true", help="write the edits and `git mv` the files")
    ap.add_argument("--allow-split-first", action="store_true", help="move split-first rows too (their work is out)")
    ap.add_argument("--skip-missing", action="store_true", help="drop rows whose file exists at neither path")
    ap.add_argument("--docs-all", action="store_true", help="also rewrite dated notes under docs/")
    ap.add_argument("--jobs", type=int, default=0, help="workers; default every core this process may use")
    ap.add_argument("--quiet", action="store_true", help="counts only: no per-rename and per-rewrite lines")
    ap.add_argument("--report", help="write every list in full to this file (JSON)")
    ap.add_argument("--limit", type=int, default=40, help="lines printed per problem list")
    ap.add_argument("--rewrite-done", action="store_true",
                    help="after a merge into the moved tree: rewrite old-form imports and paths of rows already moved")
    ap.add_argument("--packaging", action="store_true",
                    help="the packaging rule instead of the map: python/ and the wheel build into bindings/")
    args = ap.parse_args()
    workers = args.jobs or cores()
    if args.packaging:
        return packaging_main(args, workers)

    p = plan(ROOT / args.map, args.allow_split_first, args.skip_missing, workers, args.docs_all,
             record=not args.quiet, rewrite_done=args.rewrite_done)
    rename = dict(p["pending"])
    totals, by_place, changed_files, binary = {}, {}, [], []
    left_mojo, left_other, frozen_rows, dir_refs, rewrite_problems = [], [], [], [], []
    for rel, counts, changed, changes, left, probs, drefs, why, is_bin, _ in p["results"]:
        if is_bin:
            binary.append(rel)
            continue
        for kind, n in counts.items():
            totals[kind] = totals.get(kind, 0) + n
            key = "%s [%s]" % (kind, category(rel))
            by_place[key] = by_place.get(key, 0) + n
        if changed:
            changed_files.append(rel)
        for n, why_p in probs:
            rewrite_problems.append("%s:%d: %s" % (rel, n, why_p))
        for n, line, marker, soft in left:
            row = "%s:%d: %s" % (rel, n, line)
            if why or marker:
                frozen_rows.append(row)
            elif soft:
                left_mojo.append(row)
            else:
                left_other.append(row)
        for n, line in drefs:
            dir_refs.append("%s:%d: %s" % (rel, n, line))
        if not args.quiet:
            for n, kind, before, after in changes:
                print("REWRITE %s %s:%d\n  - %s\n  + %s" % (kind, rel, n, before[:220], after[:220]))
    if not args.quiet:
        for old, new in p["pending"]:
            print("RENAME %s -> %s" % (old, new))

    # the planned tree's imports: every import that resolved before resolves after
    after = Resolver(p["mojo_after"], p["roots"], p["external"])
    unres_before = set(p["unres_before"])
    unresolved, preexisting = [], 0
    imports_after = {rel: extra[1] for rel, *_, extra in p["results"] if extra[1] is not None}
    for rel, (py, imps) in p["scan"].items():
        new_rel = rename.get(rel, rel)
        for module, names in imports_after.get(rel, imps):
            mods, inits, ext = after.resolve(module, names, new_rel)
            if mods or inits or ext:
                continue
            if (rel, module) in unres_before:
                preexisting += 1
                continue
            unresolved.append("%s: from %s import %s" % (new_rel, module, ", ".join(names[:4])))
    unresolved.sort()
    for rows_ in (left_mojo, left_other, frozen_rows, dir_refs, rewrite_problems):
        rows_.sort()
    patches = [rel for rel in changed_files if rel.endswith((".patch", ".diff"))]

    print("head: %s; include roots of the binding compile lines: %s" % (head_commit(), p["roots"]))
    print("map: %d rows; %d renames pending, %d already moved, %d missing; %d split-first rows held"
          % (len(p["rows"]), len(p["pending"]), len(p["done"]), len(p["missing"]), len(p["held"])))
    print("renames by destination directory:")
    dests = {}
    for old, new in p["pending"]:
        key = "%s -> %s" % (old.rsplit("/", 1)[0], new.rsplit("/", 1)[0])
        dests[key] = dests.get(key, 0) + 1
    for key in sorted(dests, key=lambda k: (-dests[k], k)):
        print("  %-52s %d" % (key, dests[key]))
    print("workers: %d of %d cores; files scanned: %d; files to edit: %d" % (workers, cores(), len(p["present"]),
                                                                            len(changed_files)))
    print("references rewritten, by kind:")
    for kind in sorted(totals):
        print("  %-22s %d" % (kind, totals[kind]))
    print("references rewritten, by place:")
    for key in sorted(by_place):
        print("  %-64s %d" % (key, by_place[key]))
    print("imports unresolved before the move and unchanged by it (not this tool's): %d" % preexisting)
    show("UNRESOLVED IMPORTS after the move", unresolved, args.limit)
    show("IMPORTS THE TOOL COULD NOT REWRITE", rewrite_problems, args.limit)
    show("REFERENCES NOT REWRITTEN (outside Mojo sources)", left_other, args.limit)
    show("STALE map rows", p["stale"], args.limit)
    show("problems with the map", p["problems"], args.limit)
    show("split-first rows held (--allow-split-first moves them)", p["held"], min(args.limit, 15))
    show("left as written: Mojo docstrings and string literals naming a moved file", left_mojo, min(args.limit, 15))
    show("left as written: permanent records, dated notes and TOMBSTONE lines (files)",
         sorted({r.split(":")[0] for r in frozen_rows}), min(args.limit, 15))
    show("for hand review: the moved directory named in code (a built path, a glob, a package name)", dir_refs,
         args.limit)
    show("binary files that contain a moved directory (not read)", binary, 10)
    show("patches to re-check with `git apply --check` after the move", patches, min(args.limit, 10))

    if args.report:
        Path(args.report).write_text(json.dumps(dict(
            pending=p["pending"], done=p["done"], missing=p["missing"], held=p["held"], totals=totals,
            by_place=by_place, changed_files=changed_files, unresolved_imports=unresolved,
            rewrite_problems=rewrite_problems, not_rewritten=left_other, stale=p["stale"], problems=p["problems"],
            left_mojo=left_mojo, left_frozen=frozen_rows, dir_refs=dir_refs, binary=binary, patches=patches),
            indent=1))

    hard = len(unresolved) + len(rewrite_problems) + len(left_other) + len(p["problems"])
    print("unresolved references: %d" % hard)
    if hard:
        print("DRY RUN: would refuse." if not args.apply else "REFUSED: nothing was written.")
        return 2
    if p["stale"]:
        print("DRY RUN: would refuse (stale rows; regenerate the map)." if not args.apply
              else "REFUSED: stale rows; regenerate the map.")
        return 4
    if not args.apply:
        print("DRY RUN: nothing was written.")
        return 0
    if p["held"]:
        print("REFUSED: split-first rows would be held while the rest moves (--allow-split-first, or split them).")
        return 5

    def applies(rel):
        return rel, git("apply", "--check", rel, check=False).returncode == 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        applied_before = dict(pool.map(applies, patches))
    run_rewrites(sorted(p["present"]), p["rw_renames"], p["rw_before"], p["mojo_after"], p["roots"], p["external"],
                 args.docs_all, True, workers, False)
    by_dest = {}
    for old, new in p["pending"]:
        by_dest.setdefault(new.rsplit("/", 1)[0], []).append((old, new))
    for dest in sorted(by_dest):
        (ROOT / dest).mkdir(parents=True, exist_ok=True)
        same = [old for old, new in by_dest[dest] if old.rsplit("/", 1)[1] == new.rsplit("/", 1)[1]]
        for i in range(0, len(same), 200):
            git("mv", "--", *same[i:i + 200], dest + "/")
        for old, new in by_dest[dest]:
            if old not in same:
                git("mv", "--", old, new)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        applied_after = dict(pool.map(applies, patches))
    broken = sorted(rel for rel in patches if applied_before.get(rel) and not applied_after.get(rel))
    never = sorted(rel for rel in patches if not applied_before.get(rel))
    show("patches that did not apply before the move either (not this tool's)", never, 10)
    show("PATCHES BROKEN BY THE MOVE", broken, args.limit)
    print("moved %d files, edited %d; run tools/ops/check_move_dry_run.py --after, review `git status --short | head`"
          " and commit." % (len(p["pending"]), len(changed_files)))
    return 3 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
