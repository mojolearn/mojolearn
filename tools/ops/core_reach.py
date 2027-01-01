#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HOW FAR THE SHARED CORE REACHES, AND WHAT EACH KEY HASHES (lane w53-core-reach, 2026-12-13; Andrew asked how large
the shared core is and why a narrow edit under src/core rebuilt all 26 library units and every check program).

    core_reach.py --out DIR [--checks] [--workers N] [--top K] [--target T --mode M]
    core_reach.py --budget check | write [--baseline PATH] [--margin PERCENT]

THE BUDGET (lane w55-layers, 2026-12-13: so that what a unit compiles cannot grow silently). `--budget write` writes
tools/ops/core_reach_budget.tsv: per library (the front and every unit) the lines its closure compiles, src/core and
the rest. `--budget check` measures the checkout again and exits 1 when a library's lines, or its src/core lines, are
over its row by more than the file's margin_percent (2), when a library has no row, or a row names a library that is
no longer built. A growth that is meant is recorded by `--budget write` and committed WITH the change that causes it,
so the diff of the baseline shows every growth to its reviewer; a library that fell under its row by more than the
margin is printed (the baseline can be lowered) and is no failure. TRACKED SOURCE ONLY: the modules a build writes and
git never holds (tools/generated_sources.py: the Unicode tables, the framework tables) are neither staged nor counted,
so the numbers are the same on a laptop that never ran a generator and on the box, and the check needs no generator
(stdlib only, nothing compiled; a second or two).

Reads the split build itself, never an approximation of it: the tree is tools/ops/capi_split.py `stage` (the C root's
and every unit's closure, the front overlay over the originals, the generated unit map and schema-hook forms, the unit
roots), the roots are the ones `stage` returns (the front and every unit whose root is written), and the import graph
is tools/ops/check_sources.py SourceGraph over that tree (tools/bincache.py parse_imports / resolve: the parser and
resolver tools/ops/stage.py stages by, so a function-scope import and every package initializer the compiler
reads are followed) plus each file's parent package initializers (stage.sources adds them).

Writes into DIR (nothing printed but the summary):
  units.tsv       1. per library (the front and each unit): the transitive closure it compiles, files and lines, split
                     into src/core and the rest
  core_files.tsv  2. per src/core file: lines, the units whose closure holds it, lines x units, in the front or not;
                     with --checks also the check programs and check verdicts whose key holds it (now, and after the
                     key fixes)
  chains.tsv      2. per (src/core file, unit): the shortest import chain from the unit's root to the file
  hubs.tsv        2. THE HUB EDGES: per single import (importer:line -> imported), the (file, unit) pairs and the
                     lines x units its removal takes out of the closures (edge dominators of each unit's import graph:
                     a file is lost when every path from the root to it passes through that import)
  keys.tsv        3. per unit: every input of its CURRENT key (capi_split.verify_keys, which tools/ops/check_tiers.py
                     lib also used to decide the rebuild) that is not in the unit's closure, and every closure file the
                     key's own walk (capi_split.closure) never reads; and the library build key's inputs (below)
  checks.tsv      4. (--checks) per native check: its program closure (the check tree, tools/ops/check_overlay.py), its
                     verdict key's source closure (the checkout, native_testsuite_cache.check_fields), what the verdict
                     adds (the library key), the files the verdict holds that the program never compiles
  summary.md      5. the measured answer and the top hub edges
  reach.json      everything above, for a later reader

THE LIBRARY BUILD KEY (`library_build_keys`; read by tools/ops/check_tiers.py lib). What decides a library's bytes and
nothing else: its closure in the stage (the union of this graph's walk and capi_split.closure's, never narrower than
either), for a unit also its SEAM with the front (the files both hold; `build --units` checks a kept unit by the raw
digest of them, capi_split.seam_digests, so a row kept on an equal key is first brought to this tree's:
unit_store.reseam), the target and mode, the
column's flags, the build environment (capi_split.KEY_ENV), the C compiler, the toolchain pin (capi_split.KEY_TOOLCHAIN)
and the build steps that rewrite or admit a library's bytes (capi_split.KEY_BUILD less LIBRARY_FREE_STEPS, read
without their comments: capi_split.key_file_bytes), MOJOLEARN_COMPILE_JOBS unset read as "1"
(capi_split.KEY_ENV_DEFAULTS). Not the front's closure in a unit's key, not the verify index, references or reached
units (the verify's reuse needs those; compiling a unit does not), not the selector or the wheel packer (built or run on every build, after the units).

BY THEIR CODE (lane w976a, 2026-12-28; the reader is lane w968's). The closure files, and the files of a unit's seam, are
keyed by the digest of their CODE (tools/ops/mojo_code.py: the text without comments, blank lines, trailing white space
and docstrings; every string literal byte for byte; a file read with any doubt by its raw bytes). ONE KEY FOR EVERY
STORE: the laptop's and the boxes' unit store and R2 (tools/ops/unit_store.py), a round's directory (unit_reuse.py), the
evidence keys (verdict_table.py) and the release's builds all read this one. The keys of the check programs and the
native checks (native_testsuite_cache.py BY THEIR CODE TOO) and of the verify rows (capi_split.verify_keys) hold a Mojo
file by the same digest (lane w984), so a comment runs nothing again either. Until then only unit_reuse.py keyed code,
and a comment edit compiled again wherever a store keyed raw bytes (`core/native_archive_write.mojo` between rounds 24
and 25: a docstring, 18 libraries).
  What can differ between a library taken on an equal key and one compiled now: the line number a crash prints. The
  standard library's bounds check compiles its caller's file and line into its abort message, so a library taken after
  a comment that added a line names the old line there; no answer, refusal or bit reads it (mojo_code.py's note). A flag
  that asks for more (`raw_flags`: a debug level or assertions) keys every file raw, and so does a file that asks for a
  place itself (mojo_code.LOCATION_WORDS).
  RIGHT FOR THE RELEASE TOO, decided by reading AGENTS.md: a release rebuilds a family when its sources, the shared core
  it compiles in, the compiler, the flags or the build scripts changed, and part 5 asks for the smallest compile and
  counts a unit rebuilt though "its own code did not change" as something to cut. The bytes that ship are bytes a build
  of this code passed its audits on, and the release's verification runs on those bytes.

A WORDS MODULE BY THE NAMES A LIBRARY READS (lane w1427, 2027-01-01; tools/ops/mojo_words.py, which holds the proof). A
closure file whose code is only `comptime` statements and imports (a topic of the member interface, a leaf of numbers)
is keyed, in each library, by the statements of the names that library's files import from it, so a word added to it,
or a word only another library reads, moves no key here (`tree_facts`; the verify row key the same way,
capi_split.verify_keys). Never with `raw_flags`. What a library taken on an equal key can differ in from one compiled
now: nothing its code reads.

PARALLEL PLAN: the parse is SourceGraph's (worker processes over the import frontier); the per-library walks and edge
dominators are independent units, one task per library across a process pool sized from the cores; the per-check walks
likewise across the same pool; file line counts and digests across threads. Staging is serial by nature (file copies,
seconds). Runs in seconds to a minute on the box; the orchestrator runs it (lanes run nothing).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "src"
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import capi_split  # noqa: E402  (the stage, the closure walk, the seams and the verify key's parts: one source)
import check_sources  # noqa: E402  (the import graph the check programs' keys walk, over any tree)
import bincache  # noqa: E402  (the import parser)
import mojo_code  # noqa: E402  (a Mojo file's code: its text without comments and docstrings)
import mojo_words  # noqa: E402  (a module of `comptime` words, by the names a library reads of it)

CORE = "core/"
#: build steps of capi_split.KEY_BUILD that never decide a UNIT's or the front's bytes: the selector library and the
#: wheel packer. capi_build.sh rebuilds the selector beside the libraries on every build (one small C compile) and
#: writes columns.json with capi_wheel.py every time; pack runs after the store. Both stay in the VERIFY key (a shipped
#: library is relocated by pack); a library compile needs neither.
LIBRARY_FREE_STEPS = ("adapters/select/mojolearn_select.c", "tools/ops/capi_wheel.py")
#: v2 (2026-12-15): the build steps read without their comments and MOJOLEARN_COMPILE_JOBS unset read as "1"; the
#: mark keeps every v2 key apart from every v1 key, so no record, store entry or evidence row of v1 is taken for one;
#: v3 (2026-12-28): the closure files and the seam by their code (module note BY THEIR CODE);
#: v4 (2027-01-01): a words module by the names a library reads of it (module note A WORDS MODULE ...)
BUILD_KEY_SCHEMA = "mojolearn.library-build-key.v4"
#: fewer closure files than this are scanned in this process (a pool of processes costs more than it saves)
CODE_POOL_FROM = 64
#: THE BUDGET's committed baseline and its default margin (module note)
BUDGET = "tools/ops/core_reach_budget.tsv"
BUDGET_MARGIN_PERCENT = 2.0


# ---------------------------------------------------------------- the import graph of a staged tree

def import_graph(tree: Path, roots: list[str], workers: int) -> dict[str, tuple[str, ...]]:
    """{file: the files it imports} (tree-relative, posix) of every file reachable from `roots` in `tree`: SourceGraph's
    parse (bincache.parse_imports / resolve, worker processes) plus each file's parent package initializers, as
    tools/ops/stage.py stages them."""
    tree = Path(tree).resolve()
    g = check_sources.SourceGraph(tree, workers=workers)
    adj: dict[str, tuple[str, ...]] = {}
    todo = [tree / r for r in roots]
    while todo:
        g.parse_all(todo)   # skips every file already parsed
        for path, (deps, _missing) in g.nodes.items():
            if not path.is_relative_to(tree):
                continue
            rel = path.relative_to(tree).as_posix()
            if rel in adj:
                continue
            out = {d.relative_to(tree).as_posix() for d in deps if d.is_relative_to(tree)}
            parent = Path(rel).parent
            while parent != Path("."):
                init = parent / "__init__.mojo"
                if (tree / init).is_file():
                    out.add(init.as_posix())
                parent = parent.parent
            out.discard(rel)
            adj[rel] = tuple(sorted(out))
        # an initializer added above that no import reached is parsed too (its own imports are compiled with it)
        nxt = [tree / d for d in sorted({d for deps in adj.values() for d in deps} - set(adj))]
        todo = [] if nxt == todo else nxt   # a file the parse cannot take stays a leaf (never a loop)
    for d in {d for deps in adj.values() for d in deps} - set(adj):
        adj[d] = ()
    return adj


def bfs(adj: dict, root: str) -> tuple[list[str], dict[str, str | None]]:
    """(the files `root` reaches, in breadth-first order; {file: the file that first imported it}): the shortest chain."""
    parent: dict[str, str | None] = {root: None}
    order = [root]
    at = 0
    while at < len(order):
        a = order[at]
        at += 1
        for b in adj.get(a, ()):
            if b not in parent:
                parent[b] = a
                order.append(b)
    return order, parent


def chain(parent: dict, f: str) -> list[str]:
    out = []
    while f is not None:
        out.append(f)
        f = parent.get(f)
    return out[::-1]


def edge_losses(adj: dict, root: str, weight: dict, is_core) -> dict[tuple[str, str], tuple[int, int, int]]:
    """{(importer, imported): (files, weight, core files) the root no longer reaches without that one import}: the
    edge dominators of the root's import graph (each edge split into a node; Cooper, Harvey and Kennedy's iterative
    dominator algorithm; a node's dominator subtree is what is lost with it). Only edges that lose something."""
    order, _ = bfs(adj, root)
    idx = {f: i for i, f in enumerate(order)}
    n = len(order)
    edges = [(idx[a], idx[b]) for a in order for b in adj.get(a, ()) if b in idx and b != a]
    total = n + len(edges)
    succ: list[list[int]] = [[] for _ in range(total)]
    pred: list[list[int]] = [[] for _ in range(total)]
    for k, (ai, bi) in enumerate(edges):
        e = n + k
        succ[ai].append(e)
        pred[e].append(ai)
        succ[e].append(bi)
        pred[bi].append(e)
    post, seen, stack = [], [False] * total, [(0, iter(succ[0]))]
    seen[0] = True
    while stack:
        v, it = stack[-1]
        for w in it:
            if not seen[w]:
                seen[w] = True
                stack.append((w, iter(succ[w])))
                break
        else:
            stack.pop()
            post.append(v)
    num = [0] * total
    for i, v in enumerate(post):
        num[v] = i
    rpo = post[::-1]
    idom = [-1] * total
    idom[0] = 0
    changed = True
    while changed:
        changed = False
        for v in rpo[1:]:
            new = -1
            for p in pred[v]:
                if idom[p] == -1:
                    continue
                if new == -1:
                    new = p
                    continue
                a, b = p, new
                while a != b:
                    while num[a] < num[b]:
                        a = idom[a]
                    while num[b] < num[a]:
                        b = idom[b]
                new = a
            if idom[v] != new:
                idom[v] = new
                changed = True
    files = [1 if v < n else 0 for v in range(total)]
    lines = [weight.get(order[v], 0) if v < n else 0 for v in range(total)]
    core = [1 if v < n and is_core(order[v]) else 0 for v in range(total)]
    for v in post:   # children before their dominator (a dominator precedes in reverse post-order)
        if v != 0 and idom[v] >= 0:
            d = idom[v]
            files[d] += files[v]
            lines[d] += lines[v]
            core[d] += core[v]
    return {(order[ai], order[bi]): (files[n + k], lines[n + k], core[n + k])
            for k, (ai, bi) in enumerate(edges) if files[n + k] > 0}


# ---------------------------------------------------------------- the per-library work, one process each

_ADJ: dict = {}
_LINES: dict = {}


def _init(adj, lines):
    global _ADJ, _LINES
    _ADJ, _LINES = adj, lines


def _library(item):
    """(name, files in order, parent map, edge losses) of one library root, in a worker of the pool."""
    name, root, dominators = item
    order, parent = bfs(_ADJ, root)
    losses = edge_losses(_ADJ, root, _LINES, lambda f: f.startswith(CORE)) if dominators else {}
    return name, order, parent, losses


def _closure_only(item):
    name, root = item
    order, _parent = bfs(_ADJ, root)
    return name, order


def pool_map(fn, items, adj, lines, workers):
    """fn over items across a process pool (the graph shipped once per worker), in order; serial for one item."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        _init(adj, lines)
        return [fn(i) for i in items]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(items)), initializer=_init,
                                                initargs=(adj, lines)) as pool:
        return list(pool.map(fn, items, chunksize=max(1, len(items) // (4 * workers))))


def line_counts(tree: Path, files, workers: int) -> dict[str, int]:
    def count(rel):
        try:
            with open(Path(tree) / rel, "rb") as fh:
                return rel, sum(1 for _ in fh)
        except OSError:
            return rel, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return dict(pool.map(count, sorted(files)))


def key_walk(tree: Path, roots: list[tuple[str, str]], workers: int) -> dict[str, set[str]]:
    """{library: the files capi_split.closure (the verify key's and the seams' walk) reads}: the roots walked together
    (capi_split.closures: each file parsed once, the frontier across `workers` processes)."""
    return {name: {p.relative_to(tree).as_posix() for p in order}
            for name, (order, _missing) in capi_split.closures(tree, roots, workers).items()}


# ---------------------------------------------------------------- THE LIBRARY BUILD KEY

def build_common(target: str, mode: str, flags=None) -> bytes:
    """The column part of every library's build key (module note THE LIBRARY BUILD KEY). The build steps are read
    without their comments (capi_split.key_file_bytes: THE BUILD STEPS ARE KEYED WITHOUT THEIR COMMENTS)."""
    h = hashlib.sha256()
    h.update(BUILD_KEY_SCHEMA.encode() + b"\0" + target.encode() + b"\0" + mode.encode())
    h.update(b"flags\0" + " ".join(flags if flags is not None else capi_split.target_flags(target, mode)).encode())
    # the form of the target's device code (PTX or the pinned ptxas's cubins: tools/ops/release_targets.py, read by
    # cubin_contract.pinned), keyed by its value as capi_split.verify_keys keys it: that file itself is in no key
    h.update(b"code\0" + capi_split.release_targets.device_code(target).encode())
    for env_name in capi_split.KEY_ENV:
        # MOJOLEARN_COMPILE_JOBS unset read as "1" (capi_split.KEY_ENV_DEFAULTS, the rule every key reads; it was
        # tools/ops/unit_store.py's, for the store key only, until 2026-12-15: each key's value moved once)
        h.update(b"env\0" + env_name.encode() + b"\0" + capi_split.key_env_value(env_name).encode())
    h.update(b"cc\0" + capi_split._cc_identity().encode())
    tools = capi_split.key_file_digests(capi_split.KEY_TOOLCHAIN + build_steps(), REPO)
    for rel in capi_split.KEY_TOOLCHAIN:
        h.update(b"pin\0" + rel.encode() + b"\0" + tools[rel])
    for rel in build_steps():
        h.update(b"build\0" + rel.encode() + b"\0" + tools[rel])
    return h.digest()


def build_steps() -> tuple[str, ...]:
    return tuple(r for r in capi_split.KEY_BUILD if r not in LIBRARY_FREE_STEPS)


def raw_flags(flags) -> str:
    """The flag that makes a library hold more of its files' places than the bounds checks' ("" when none does): every
    file is then keyed by its raw bytes (module note BY THEIR CODE)."""
    for flag in flags or ():
        text = str(flag)
        if text == "-g" or "debug" in text.lower() or "ASSERT" in text:
            return text
    return ""


def code_items(items, workers) -> list[tuple[str, str]]:
    """[(name, mojo_code.code_digest of the file at path)] for ITEMS, [(name, path)], in order. PARALLEL PLAN: the files
    are independent units; on more than one worker they are read and scanned by a pool of processes (the scan is Python,
    which threads do not run side by side), a chunk of files per task."""
    items = [(name, str(path)) for name, path in items]
    workers = max(1, min(int(workers or 1), len(items) or 1))
    if workers == 1 or len(items) < CODE_POOL_FROM:
        return list(map(mojo_code.digest_file, items))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(mojo_code.digest_file, items, chunksize=max(1, len(items) // (workers * 8))))


def file_digests(tree, rels, workers, raw: bool = False) -> dict[str, str]:
    """{closure file: the hex digest a key holds for it in TREE}: of its code, or of its raw bytes when RAW (`raw_flags`
    of the column's flags). THE ONE READING OF A STAGED FILE FOR A KEY: the library build key (`tree_facts`) and the
    verify row key (capi_split.verify_keys) both ask here."""
    if raw:
        return {rel: d.hex() for rel, d in capi_split.file_digests(tree, rels, workers).items()}
    return dict(code_items([(rel, Path(tree) / rel) for rel in rels], workers))


def keys_from_tree(tree: Path, roots: list[tuple[str, str]], common: bytes, workers: int,
                   adj: dict | None = None, skip=(), raw: bool = False) -> dict[str, dict]:
    """{library: {"key", "files", "paths"}} over a staged `tree` (module note THE LIBRARY BUILD KEY): "front" and every
    unit of `roots`; "paths" is {file the key holds: its digest there}. A unit's key also holds its seam with the front
    (when the front is a root). `skip`, `raw`: `tree_facts`."""
    return tree_facts(tree, roots, common, workers, adj, skip, raw)[0]


def tree_facts(tree: Path, roots: list[tuple[str, str]], common: bytes, workers: int,
               adj: dict | None = None, skip=(), raw: bool = False
               ) -> tuple[dict[str, dict], dict[str, set[str]], dict[str, str]]:
    """(keys_from_tree's keys, key_walk's closures, capi_split.seam_digests's seams) of one staged `tree` from ONE walk
    of each: the keys are made of the other two, so a caller that needs the closures (THE SEAM REACH,
    tools/ops/check_tiers.py) or the seams (the unit store's Keys, tools/ops/unit_store.py) walks nothing again.
    `raw`: every file by its raw bytes (`raw_flags` of the flags `common` was made of), else by its code (module note BY
    THEIR CODE). The seams RETURNED are over raw bytes always (capi_split.seam_digests: what a build records and checks
    in units.json); a key holds the same seam by code, so on an equal key a stored row's seam may be brought to this
    tree's (unit_store.record_problem, unit_reuse.judge).
    `skip`: the fast-only files an identical key leaves out (capi_split.identical_key_skip of this tree, the mode and
    the flags `common` was made of: every caller passes it, or its keys differ from the others'); the keys and the seams
    leave them out, the closures returned hold every file."""
    tree = Path(tree).resolve()
    adj = adj if adj is not None else import_graph(tree, [r for _, r in roots], workers)
    skip = frozenset(skip)
    # (lane w506, 2026-12-18) WHAT ONLY A FAST-ONLY FILE IMPORTS IS IN NO IDENTICAL KEY: both walks are made a second
    # way, not following the imports of a file of `skip` (capi_split.closure SKIP; here the same cut of the graph), and
    # the keys and the seams are made of those. An identical build takes no code from a fast-only file, so none from a
    # file only it reaches; before, such a file stayed in the key and a fast-only edit of it rebuilt `identical`. A
    # file an unskipped file also imports is still reached. The closures RETURNED hold every file, as before
    cut = {f: (() if f in skip else deps) for f, deps in adj.items()} if skip else adj
    ours = dict(pool_map(_closure_only, roots, cut, {}, workers))
    every_walk, cut_walk = capi_split.closures(tree, roots, workers, skip, both=True)
    theirs = {name: {p.relative_to(tree).as_posix() for p in order} for name, (order, _missing) in every_walk.items()}
    keyed = {name: {p.relative_to(tree).as_posix() for p in order} for name, (order, _missing) in cut_walk.items()}
    # the seams read the closures of this one walk (was: a second walk of every root, every file parsed again)
    seams = capi_split.seam_digests(tree, roots, workers, skip, walked=keyed)
    files = {name: (set(ours[name]) | keyed[name]) - skip for name, _ in roots}
    sha = file_digests(tree, sorted(set().union(*files.values())) if files else [], workers, raw)
    # (lane w1427) a words module, in each library, by the names that library's files import from it (module note A
    # WORDS MODULE BY THE NAMES A LIBRARY READS); every other file, and every file of a raw key, by `sha`
    named = {} if raw else mojo_words.project(tree, {name: sorted(files[name]) for name, _ in roots}, workers)
    out = {}
    for name, _root in roots:
        held = dict({rel: sha[rel] for rel in files[name]}, **named.get(name, {}))
        h = hashlib.sha256(common)
        h.update(b"library\0" + name.encode())
        for rel in sorted(files[name]):
            h.update(rel.encode() + b"\0" + held[rel].encode() + b"\0")
        if name != "front":
            h.update(b"seam\0")
            # the files the unit and the front both hold, each by its digest: the code compiled on both sides (a words
            # module by what THIS library reads of it: a word the front alone reads is no code of the unit's)
            for rel in (sorted(files[name] & files["front"]) if "front" in files else ()):
                h.update(rel.encode() + b"\0" + held[rel].encode() + b"\0")
        # ("paths": what tools/ops/unit_reuse.py records, so that a cause names only a file the key holds; w755a)
        out[name] = {"key": h.hexdigest(), "files": len(files[name]),
                     "paths": {rel: held[rel] for rel in sorted(files[name])}}
    return out, theirs, seams


def library_build_keys(m, target: str, mode: str, flags=None, workers: int | None = None) -> dict[str, str]:
    """{"front" and every unit whose root is written: its build key} (module note THE LIBRARY BUILD KEY): staged once
    in a temporary directory, as the build stages."""
    workers = workers or capi_split.fanout.cores_allowed()
    flags = list(flags) if flags is not None else capi_split.target_flags(target, mode)
    tree = Path(tempfile.mkdtemp(prefix="core_reach_keys_")).resolve()
    try:
        roots = capi_split.stage(m, tree)
        keys = keys_from_tree(tree, roots, build_common(target, mode, flags), workers,
                              skip=capi_split.identical_key_skip(tree, mode, flags), raw=bool(raw_flags(flags)))
        return {name: v["key"] for name, v in keys.items()}
    finally:
        shutil.rmtree(tree, ignore_errors=True)


# ---------------------------------------------------------------- reading: where an import sits

def import_line(tree: Path, importer: str, imported: str) -> int:
    """The line of `importer` whose import resolves to `imported` (its module, a module it names, or the package whose
    initializer it is); 0 when none is found (a parent initializer added by staging)."""
    dotted = imported[:-len(".mojo")].replace("/", ".")
    if dotted.endswith(".__init__"):
        dotted = dotted[:-len(".__init__")]
    try:
        lines = (Path(tree) / importer).read_text(errors="replace").splitlines()
    except OSError:
        return 0
    base = Path(importer).parent
    for i, line in enumerate(lines, 1):
        code = line.split("#", 1)[0]
        m = bincache.FROM_RE.match(code) or bincache.IMPORT_RE.match(code)
        if not m:
            continue
        mods = [m.group(1)] if bincache.FROM_RE.match(code) else [p.split()[0] for p in m.group(1).split(",")]
        for mod in mods:
            if mod.startswith("."):
                dots = len(mod) - len(mod.lstrip("."))
                b = base
                for _ in range(dots - 1):
                    b = b.parent
                mod = ".".join([*b.parts, *[p for p in mod.lstrip(".").split(".") if p]])
            if mod == dotted or mod.startswith(dotted + ".") or dotted.startswith(mod + "."):
                return i
    return 0


# ---------------------------------------------------------------- 3. what the current key hashes

def verify_key_inputs(m, tree: Path, roots: list[tuple[str, str]], closure_of: dict[str, set[str]],
                      walked: dict[str, set[str]]) -> dict[str, dict]:
    """Per unit: the inputs of capi_split.verify_keys (the key tools/ops/check_tiers.py lib rebuilt by) that are not
    in the unit's closure, and the closure files the key's own walk never reads."""
    front_skip = set()
    if capi_split._version_skip_holds(tree):
        front_skip.add(capi_split.KEY_VERSION_MODULE)
    # the seal's one word and the whole schema's (capi_split KEY_SEAL_MODULE, KEY_SCHEMA_MODULE), each under its proof
    front_skip.update(capi_split.word_skips(tree))
    front_keyed = walked.get("front", set()) - front_skip
    class_unit = capi_split._class_units(m)
    class_unit.update(capi_split._function_units(m, tree))
    names = [n for n, _ in roots if n != "front"]
    digests = {n: None for n in names}
    out = {}
    for name in names:
        reached = sorted(capi_split._reached_units(name, class_unit, digests))
        keyed = walked[name] | front_keyed | set().union(*[walked[o] for o in reached])
        out[name] = {
            "front_files_outside": sorted(front_keyed - closure_of[name]),
            "reached_units": reached,
            "reached_files_outside": sorted(set().union(*[walked[o] for o in reached]) - closure_of[name] - front_keyed),
            # lane w591: the verify's own part is data in no closure (tools/ops/verify_data.py)
            "other_inputs": ["core/verify_references/%s.json" % name,
                             "python_capi/mojolearn_capi/models/" + capi_split.VD.table_name(name),
                             "python_capi/mojolearn_capi/models/%s (the unit's slice and the fixtures)"
                             % capi_split.VD.INDEX_NAME]
                            + list(LIBRARY_FREE_STEPS) + ["pixi.lock (whole: test packages too)"],
            "own_walk_misses": sorted(closure_of[name] - walked[name]),
            "key_misses": sorted(closure_of[name] - keyed),
        }
    return out


# ---------------------------------------------------------------- 4. the check programs and verdicts

_SRC_R, _REPO_R = SRC.resolve(), REPO.resolve()


def _norm_checkout(path: Path) -> str:
    """A checkout file by its import-root name (src-relative), any other repository file as @repo/<path>."""
    p = Path(path)
    if p.is_relative_to(_SRC_R):
        return p.relative_to(_SRC_R).as_posix()
    return "@repo/" + p.relative_to(_REPO_R).as_posix() if p.is_relative_to(_REPO_R) else str(p)


def check_rows(m, workers: int, unit_files: dict[str, set[str]], verify_union: set[str], work: Path):
    """Per native check: program closure (check tree), verdict closure (checkout), the library part of the verdict.
    Returns (rows, {core file: (programs, verdicts now, verdicts after the key fixes)})."""
    import native_checks_report
    import native_testsuite_cache as ntc
    import check_overlay
    paths = {name: REPO / rel for name, (rel, _) in native_checks_report.testsuite_paths(REPO).items()}
    ctree = check_overlay.stage_tree(work / "checktree", m)
    targets = {t for t in ntc.overlay_targets(REPO)}
    names = sorted(paths)
    co = ntc.Sources(REPO, [paths[n] for n in names])
    ft = ntc.Sources(REPO, [check_overlay.tree_path(ctree, paths[n], SRC) for n in names], src=ctree)

    def adj_of(src: ntc.Sources, norm) -> dict:
        return {norm(p): tuple(sorted({norm(d) for d in deps} - {norm(p)}))
                for p, (deps, _miss) in src.graph.nodes.items()}

    def norm_tree(p: Path) -> str:   # the graph's paths are resolved, as the tree (under the resolved work directory)
        p = Path(p)
        return p.relative_to(ctree).as_posix() if p.is_relative_to(ctree) else _norm_checkout(p)
    co_adj, ft_adj = adj_of(co, _norm_checkout), adj_of(ft, norm_tree)
    co_closure = dict(pool_map(_closure_only, [(n, _norm_checkout(paths[n])) for n in names], co_adj, {}, workers))
    ft_closure = dict(pool_map(_closure_only, [(n, norm_tree(check_overlay.tree_path(ctree, paths[n], SRC)))
                                               for n in names], ft_adj, {}, workers))
    all_units = set().union(*[f for u, f in unit_files.items() if u != "front"]) if unit_files else set()
    front_and_units = all_units | unit_files.get("front", set())
    rows, per_core = [], {}
    for n in names:
        prog, verd = set(ft_closure[n]), set(co_closure[n])
        linked = ntc.is_linked(paths[n])
        lib = "library" if linked else ("units" if verd & targets else "-")
        # now: the checkout closure, and every verify key's walk through the library key; after this lane's key fixes
        # (native_testsuite_cache.check_fields with a check tree, verdict_table.units_build_key / library_build_key): a
        # unit-front check its check-tree closure and every unit's closure, a linked check its closure and every
        # library's, a plain check its closure as before
        now_moves = verd | (verify_union if lib != "-" else set())
        fixed_moves = (prog | all_units if lib == "units" else verd | front_and_units if lib == "library" else verd)
        rows.append({"check": n, "path": str(paths[n].relative_to(REPO)), "holds": lib,
                     "program_files": len(prog), "program_core": sum(f.startswith(CORE) for f in prog),
                     "verdict_files": len(verd), "verdict_core": sum(f.startswith(CORE) for f in verd),
                     "verdict_not_compiled": len(verd - prog),
                     "moves_now_core": sum(f.startswith(CORE) for f in now_moves),
                     "moves_fixed_core": sum(f.startswith(CORE) for f in fixed_moves)})
        for f in prog | now_moves | fixed_moves:
            if f.startswith(CORE):
                c = per_core.setdefault(f, [0, 0, 0])
                c[0] += f in prog
                c[1] += f in now_moves
                c[2] += f in fixed_moves
    return rows, per_core


# ---------------------------------------------------------------- the whole reading

def tsv(path: Path, header: list[str], rows) -> None:
    with open(path, "w") as fh:
        fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")


def reach(m, out: Path, workers: int, top: int, checks: bool, target: str, mode: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="core_reach_")).resolve()
    try:
        tree = work / "stage"
        tree.mkdir()
        roots = capi_split.stage(m, tree)
        unbuilt = [u["unit"] for u in m["units"] if not any(n == u["unit"] for n, _ in roots)]
        adj = import_graph(tree, [r for _, r in roots], workers)
        lines = line_counts(tree, adj.keys(), workers)
        libs = pool_map(_library, [(n, r, n != "front") for n, r in roots], adj, lines, workers)
        closure_of = {name: set(order) for name, order, _p, _l in libs}
        parent_of = {name: parent for name, _o, parent, _l in libs}
        units = [n for n, _ in roots if n != "front"]
        walked = key_walk(tree, roots, workers)
        keyin = verify_key_inputs(m, tree, roots, closure_of, walked)

        # 1. per library
        def split(files):
            core = [f for f in files if f.startswith(CORE)]
            return (len(files), sum(lines.get(f, 0) for f in files), len(core), sum(lines.get(f, 0) for f in core))
        unit_rows = []
        for name, _ in roots:
            a, b, c, d = split(closure_of[name])
            unit_rows.append([name, a, b, c, d, a - c, b - d])
        tsv(out / "units.tsv", ["library", "files", "lines", "core_files", "core_lines", "other_files", "other_lines"],
            unit_rows)

        # 2. per core file, and the chains
        holders: dict[str, list[str]] = {}
        for u in units:
            for f in closure_of[u]:
                if f.startswith(CORE):
                    holders.setdefault(f, []).append(u)
        core_all = sorted(set(holders) | {f for f in closure_of.get("front", ()) if f.startswith(CORE)})
        check_part = None
        if checks:
            unit_files = {n: closure_of[n] for n, _ in roots}
            verify_union = set().union(*[walked[n] for n in walked])
            crow, per_core = check_rows(m, workers, unit_files, verify_union, work)
            check_part = (crow, per_core)
            tsv(out / "checks.tsv", list(crow[0]) if crow else ["check"], [list(r.values()) for r in crow])
        core_rows = []
        for f in core_all:
            us = sorted(holders.get(f, []))
            row = [f, lines.get(f, 0), len(us), lines.get(f, 0) * len(us), "y" if f in closure_of.get("front", ()) else "n",
                   ",".join(us)]
            if check_part:
                c = check_part[1].get(f, [0, 0, 0])
                row[5:5] = c
            core_rows.append(row)
        core_rows.sort(key=lambda r: (-r[3], r[0]))
        tsv(out / "core_files.tsv", ["file", "lines", "units", "lines_x_units", "in_front"]
            + (["check_programs", "check_verdicts_now", "check_verdicts_fixed"] if check_part else []) + ["unit_list"],
            core_rows)
        with open(out / "chains.tsv", "w") as fh:
            fh.write("file\tunit\tdepth\tchain\n")
            for f in core_all:
                for u in sorted(holders.get(f, [])):
                    c = chain(parent_of[u], f)
                    fh.write("%s\t%s\t%d\t%s\n" % (f, u, len(c) - 1, " > ".join(c)))

        # the hub edges, summed over the units
        hubs: dict[tuple[str, str], list] = {}
        for name, _o, _p, losses in libs:
            if name == "front":
                continue
            for edge, (nf, nl, nc) in losses.items():
                h = hubs.setdefault(edge, [0, 0, 0, []])
                h[0] += nf
                h[1] += nl
                h[2] += nc
                h[3].append(name)
        ranked = sorted(hubs.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]))
        hub_rows = []
        for (a, b), (nf, nl, nc, us) in ranked[:max(top * 20, 200)]:
            hub_rows.append(["%s:%d" % (a, import_line(tree, a, b)), b, nf, nl, nc, len(us),
                             "y" if (a in closure_of.get("front", ()) and b in adj.get(a, ())) else "n",
                             ",".join(sorted(us))])
        tsv(out / "hubs.tsv", ["import", "imported", "file_unit_pairs_lost", "lines_x_units_lost", "core_pairs_lost",
                               "units", "front_has_it", "unit_list"], hub_rows)

        # 3. the keys
        build_files = {}
        key_rows = []
        for u in units:
            k = keyin[u]
            fo = k["front_files_outside"]
            ro = k["reached_files_outside"]
            build_files[u] = len(closure_of[u] | walked[u])
            key_rows.append([u, len(closure_of[u]), len(fo), sum(lines.get(f, 0) for f in fo),
                             sum(f.startswith(CORE) for f in fo), ",".join(k["reached_units"]) or "-", len(ro),
                             len(k["own_walk_misses"]), len(k["key_misses"]),
                             ";".join(k["other_inputs"]), ",".join(k["key_misses"][:6]) or "-"])
        tsv(out / "keys.tsv", ["unit", "closure_files", "front_files_outside", "front_lines_outside",
                               "front_core_files_outside", "reached_units", "reached_files_outside",
                               "own_walk_misses", "key_misses", "other_inputs_outside", "key_misses_first"], key_rows)

        doc = {"stage_roots": [n for n, _ in roots], "unbuilt_units": unbuilt,
               "units": {r[0]: dict(zip(["files", "lines", "core_files", "core_lines"], r[1:5])) for r in unit_rows},
               "core_files": {r[0]: {"lines": r[1], "units": r[2], "in_front": r[4] == "y"} for r in core_rows},
               "hubs": [{"import": r[0], "imported": r[1], "pairs": r[2], "lines_x_units": r[3], "units": r[5],
                         "front_has_it": r[6] == "y"} for r in hub_rows[:top * 5]],
               "keys": keyin}
        if check_part:
            doc["checks"] = check_part[0]
        (out / "reach.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        summary = summarize(roots, closure_of, lines, core_rows, hub_rows, key_rows, check_part, unbuilt, top)
        (out / "summary.md").write_text(summary)
        return {"summary": summary, "doc": doc}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def summarize(roots, closure_of, lines, core_rows, hub_rows, key_rows, check_part, unbuilt, top) -> str:
    units = [n for n, _ in roots if n != "front"]
    n_units = len(units)
    front = closure_of.get("front", set())
    core_front = {f for f in front if f.startswith(CORE)}
    every = [r for r in core_rows if r[2] == n_units]
    narrow = [r for r in core_rows if 1 <= r[2] <= 4]
    front_only = [r for r in core_rows if r[2] == 0]
    out = ["# core_reach: what a src/core edit rebuilds (tools/ops/core_reach.py)", "",
           "## 1. Closures (the split stage, the build's own walk)", "",
           "%d libraries staged (front + %d units)%s. Front: %d files, %d of them src/core." % (
               len(roots), n_units, ("; not built (no root): " + ", ".join(unbuilt)) if unbuilt else "", len(front),
               len(core_front)),
           "src/core files in ALL %d units' closures: %d (%d lines); in 1-4 units: %d (%d lines); in the front only: %d"
           " (%d lines)." % (n_units, len(every), sum(r[1] for r in every), len(narrow), sum(r[1] for r in narrow),
                             len(front_only), sum(r[1] for r in front_only)), "",
           "## 3. Why a narrow core edit rebuilt every unit (keys.tsv)", "",
           "tools/ops/check_tiers.py lib decided the rebuild with capi_split.verify_keys, THE VERIFY REUSE KEY: every "
           "unit's key holds the FRONT's whole closure (verify needs it: the front runs every lane). So any edit of a "
           "file the front reaches (%d src/core files) moved all %d unit keys and plan_units answered \"all\"." % (
               len(core_front), n_units),
           "Per unit, the median number of front files in its key but not in its closure: %s." % (
               sorted(r[2] for r in key_rows)[len(key_rows) // 2] if key_rows else "-"),
           "Key-walk misses (closure files capi_split.closure never reads: function-scope imports, package "
           "initializers): %s." % (", ".join("%s %d" % (r[0], r[8]) for r in key_rows if r[8]) or "none"),
           "FIX (tools/ops/check_tiers.py lib): rebuild by THE LIBRARY BUILD KEY (core_reach.library_build_keys): a "
           "library is rebuilt only when its own closure, its seam, the flags, the toolchain or a byte-changing build "
           "step moved; the front only when its closure moved.", "",
           "## 2. Top hub edges (hubs.tsv; cut one = those (file, unit) pairs leave the closures)", "",
           "| import | imported | (file, unit) pairs | lines x units | units |", "|---|---|---|---|---|"]
    for r in hub_rows[:top]:
        out.append("| %s | %s | %d | %d | %d |" % (r[0], r[1], r[2], r[3], r[5]))
    out += ["", "Top src/core files by lines x units (core_files.tsv):", ""]
    for r in core_rows[:top]:
        out.append("- %s: %d lines x %d units%s" % (r[0], r[1], r[2], "" if r[4] == "y" else " (not in the front)"))
    if check_part:
        rows = check_part[0]
        units_rows = [r for r in rows if r["holds"] != "-"]
        out += ["", "## 4. Check programs and verdicts (checks.tsv)", "",
                "%d checks; %d hold the library key (linked or through the front's resolver/seams)." % (
                    len(rows), len(units_rows)),
                "Median src/core files whose edit moves a check's verdict: now %s, after the key fixes %s; its program "
                "compiles %s." % tuple(
                    (sorted(r[k] for r in rows)[len(rows) // 2] if rows else "-")
                    for k in ("moves_now_core", "moves_fixed_core", "program_core"))]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- THE BUDGET: the lines each library compiles

def unbuilt_modules() -> tuple[str, ...]:
    """The modules a build writes into src/ and git never holds (tools/generated_sources.py: the registered generated
    tables and the build-written modules, less the ones the split stage itself writes), by import name. The budget
    neither stages nor counts them (module note THE BUDGET)."""
    import generated_sources as gs
    return tuple(sorted(set(gs.GENERATED_MODULES) | {mod for mod in gs.BUILD_WRITTEN if not mod.startswith("core.split_")}))


def compiled_lines(tree: Path, roots: list[tuple[str, str]], workers: int, skip=()) -> dict[str, tuple[int, int, int]]:
    """{library: (lines, src/core lines, other lines)} each root of the staged `tree` compiles (its transitive closure
    by `import_graph`, the build's own walk). `skip`: tree-relative files that are never counted."""
    tree = Path(tree).resolve()
    adj = import_graph(tree, [r for _, r in roots], workers)
    lines = line_counts(tree, set(adj) - set(skip), workers)
    closures = dict(pool_map(_closure_only, roots, adj, {}, workers))
    out = {}
    for name, _root in roots:
        total = sum(lines.get(f, 0) for f in closures[name])
        core = sum(lines.get(f, 0) for f in closures[name] if f.startswith(CORE))
        out[name] = (total, core, total - core)
    return out


def budget_measure(m, workers: int) -> dict[str, tuple[int, int, int]]:
    """`compiled_lines` of the split stage of this checkout, the unbuilt modules left out (staged once, in a
    temporary directory)."""
    unbuilt = unbuilt_modules()
    work = Path(tempfile.mkdtemp(prefix="core_reach_budget_")).resolve()
    try:
        roots = capi_split.stage(m, work, unbuilt=unbuilt)
        return compiled_lines(work, roots, workers, skip=[mod.replace(".", "/") + ".mojo" for mod in unbuilt])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def read_budget(path: Path) -> tuple[float, dict[str, tuple[int, int, int]]]:
    """(the margin in percent, {library: (lines, core lines, other lines)}) of a baseline file."""
    margin = BUDGET_MARGIN_PERCENT
    rows = {}
    for raw in Path(path).read_text().splitlines():
        cols = raw.split("\t")
        if raw.startswith("#"):
            if cols[0].strip() == "# margin_percent" and len(cols) > 1:
                margin = float(cols[1])
            continue
        if len(cols) < 4 or cols[0] == "library":
            continue
        rows[cols[0]] = (int(cols[1]), int(cols[2]), int(cols[3]))
    return margin, rows


def budget_text(measured: dict[str, tuple[int, int, int]], margin: float, note: str) -> str:
    """The baseline file's text: the libraries in the order measured (the front, then the units of the map)."""
    out = ["# THE LINES EACH LIBRARY OF THE SPLIT C LIBRARY COMPILES (tools/ops/core_reach.py --budget; lane w55-layers).",
           "# Tracked source only: the transitive closure of each library's root in the split stage, the modules a",
           "# build writes and git never holds left out. `--budget check` fails when a library's lines or its src/core",
           "# lines grew by more than margin_percent over its row; a growth that is meant is recorded with",
           "# `python3 tools/ops/core_reach.py --budget write`, committed WITH the change that causes it.",
           "# " + note,
           "# margin_percent\t%g" % margin,
           "library\tlines\tcore_lines\tother_lines"]
    out += ["%s\t%d\t%d\t%d" % (name, a, b, c) for name, (a, b, c) in measured.items()]
    return "\n".join(out) + "\n"


def budget_problems(measured: dict, baseline: dict, margin: float) -> tuple[list[str], list[str]]:
    """(problems, notes) of the measured lines against the baseline rows. A problem: a library the baseline does not
    name, a baseline row of a library no longer built, lines or src/core lines over the row by more than `margin`
    percent. A note: a library that fell under its row by more than the margin (the baseline can be lowered)."""
    problems, notes = [], []
    for name, (lines, core, _other) in measured.items():
        if name not in baseline:
            problems.append("BUDGET %s: %d lines (%d src/core), and no row in the baseline" % (name, lines, core))
            continue
        base_lines, base_core, _base_other = baseline[name]
        for what, now, was in (("lines", lines, base_lines), ("src/core lines", core, base_core)):
            if now * 100.0 > was * (100.0 + margin):
                problems.append("BUDGET %s: %d %s, the baseline says %d (+%d, +%.1f%%; margin %g%%)"
                                % (name, now, what, was, now - was, 100.0 * (now - was) / max(was, 1), margin))
        if lines * 100.0 < base_lines * (100.0 - margin):
            notes.append("%s: %d lines, the baseline says %d (%d fewer): the baseline can be lowered"
                         % (name, lines, base_lines, base_lines - lines))
    for name in baseline:
        if name not in measured:
            problems.append("BUDGET %s: a baseline row of a library that is no longer built" % name)
    return problems, notes


def budget(m, mode: str, path: Path, workers: int, margin: float | None) -> int:
    """`--budget write`: measure and write the baseline. `--budget check`: measure and compare; 1 on a problem."""
    measured = budget_measure(m, workers)
    if mode == "write":
        kept = read_budget(path)[0] if path.is_file() else BUDGET_MARGIN_PERCENT
        path.write_text(budget_text(measured, margin if margin is not None else kept,
                                    "Written by --budget write from the checkout it is committed with."))
        print("core_reach: budget written to %s (%d libraries, %d lines in all)"
              % (path, len(measured), sum(v[0] for v in measured.values())))
        return 0
    if not path.is_file():
        print("core_reach: no baseline at %s; write it with --budget write" % path)
        return 1
    kept, baseline = read_budget(path)
    problems, notes = budget_problems(measured, baseline, margin if margin is not None else kept)
    for line in problems:
        print(line)
    for line in notes:
        print("core_reach: " + line)
    if problems:
        print("core_reach: %d budget problems. A library compiles more than its row: find the import that brought the "
              "lines (core_reach.py --out DIR: chains.tsv, hubs.tsv) and cut it, or, when the growth is meant, run "
              "`python3 tools/ops/core_reach.py --budget write` and commit the baseline with the change." % len(problems))
        return 1
    print("core_reach: budget holds (%d libraries, %d lines in all, baseline %d)"
          % (len(measured), sum(v[0] for v in measured.values()), sum(v[0] for v in baseline.values())))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="", help="the directory the tables and summary.md are written to")
    ap.add_argument("--workers", type=int, default=0, help="0: the allocation's cores")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--checks", action="store_true", help="also the native checks' program and verdict keys (item 4)")
    ap.add_argument("--target", default="host")
    ap.add_argument("--mode", default="identical")
    ap.add_argument("--build-keys", default="", help="also write the library build keys (JSON) here")
    ap.add_argument("--budget", choices=("check", "write"), default="",
                    help="the lines each library compiles against the committed baseline (module note THE BUDGET)")
    ap.add_argument("--baseline", default=str(REPO / BUDGET), help="the baseline file (default %s)" % BUDGET)
    ap.add_argument("--margin", type=float, default=None,
                    help="the margin in percent (default: the baseline file's, else %g)" % BUDGET_MARGIN_PERCENT)
    a = ap.parse_args(argv)
    m = capi_split.load_map()
    workers = a.workers or capi_split.fanout.cores_allowed()
    if a.budget:
        return budget(m, a.budget, Path(a.baseline), workers, a.margin)
    if not a.out:
        ap.error("--out DIR is required (or --budget check | write)")
    got = reach(m, Path(a.out), workers, a.top, a.checks, a.target, a.mode)
    if a.build_keys:
        Path(a.build_keys).write_text(json.dumps(library_build_keys(m, a.target, a.mode, workers=workers),
                                                 indent=1, sort_keys=True) + "\n")
    print(got["summary"])
    print("core_reach: tables in %s (units.tsv core_files.tsv chains.tsv hubs.tsv keys.tsv%s summary.md reach.json)"
          % (a.out, " checks.tsv" if a.checks else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
