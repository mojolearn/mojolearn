#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A WORDS MODULE IS KEYED BY THE NAMES A LIBRARY READS OF IT (lane w1427, 2027-01-01; AGENTS.md "Where a body lives":
"Verification keys follow what a group actually reads"; part 5 "one change, the smallest compile").

WHY. A key held every file of a closure whole. A module of words (core/abi/abi_series.mojo: three `comptime` flags) is
imported by the front and by a dozen libraries for ONE of its words each, so a word added for one family moved the
build key of all twelve and, through the front's closure, the key of every verify test on every device
(tools/ops/untangle_demo.py HEALTH `abi_word`: 12 libraries, 9 of them unrelated, 94 verify groups). The tree's answer
so far was one file a word (core/member_family_<name>.mojo, core/member_notice_code_<name>.mojo, core/xp_dev_<topic>.mojo).
Here the key reads the name instead.

WHAT A WORDS MODULE IS (`words_table`; decided on the staged file each time, never from a list). Its code, as
tools/ops/mojo_code.py reads it (no comment, no docstring; any doubt of that reader is a doubt here), holds at its top
level nothing but
  * `comptime NAME = <expression>` and `comptime NAME: <type> = <expression>` statements, and
  * import statements,
no statement indented (a body), no name stated twice, no string that runs over a line end. A package initializer and a
file whose docstrings ship (mojo_code.DOCS_SHIPPED) are never one. Anything else is an ordinary module: its whole file,
as before.

WHAT A LIBRARY READS OF IT (`project`). Every file of the library's closure is read by THE one parser and resolver of
imports (tools/bincache.py parse_imports, resolve: what capi_split.closure and check_sources.SourceGraph walk by), so
this reading names the module exactly when the walk does:
  * `from <the module> import A, B as C`: the names A and B;
  * any other statement that resolves to the module (`import m`, `from pkg import m`, a star): the whole file.
The library's digest of the module is then over the statements of the names its files import, and of the names of the
module those statements read (an expression's other words, the import a name is stated through), in name order
(`words_digest`). A name the module does not state, a module no file of the library imports by name (a root; an entry
reached by an initializer alone): the whole file.

NO EDIT OF WHAT A LIBRARY READS CAN HIDE. A `comptime` statement gives its importer a value and nothing else: no
function, no type of its own, no code that runs when the module is loaded. So a library's compiled code can depend on
such a module only through the names its files import, and each of those only through its statement and the names that
statement reads. Each of these moves the digest: the statement of an imported name; a statement it reads, and so on;
the import statement a name comes through (and the module it comes from is in the closure by its own digest: every
name a words module imports from another words module counts as read); a second statement of a name, a `def`, a
`struct`, an indented line, a long string (the file is no words module then, and is keyed whole). What does NOT move
it: a statement no file of the library imports a name of, and no imported name reads. That is the cut.
A flag that keys every file raw (tools/ops/core_reach.py `raw_flags`) reads no module this way.

WHO ASKS. tools/ops/core_reach.py `tree_facts` (the library build key, BUILD_KEY_SCHEMA v4) and
tools/ops/capi_split.py `verify_keys` (the verify row key). The check programs' keys
(tools/ops/native_testsuite_cache.py) keep every file whole (wider, never wrong).

PARALLEL PLAN: the files are independent units. Both readings (which files are words modules; what each file imports
of them) run across a pool of processes sized by the caller's workers, a chunk of files a task (the scan is Python);
fewer than POOL_FROM files are read in this process. The per-library part is set arithmetic.

    python3 -m pytest -q tools/tests/test_mojo_words.py
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bincache  # noqa: E402  (tools/: the import parser and resolver every closure walk reads by)
import mojo_code  # noqa: E402  (a Mojo file's code)

#: first in every digest of this form, so a module read by its names never gives the digest of one read whole
WORDS_FORM = b"mojolearn.mojo-words.v1\0"
#: fewer files than this are read in this process (core_reach.CODE_POOL_FROM's reason)
POOL_FROM = 64
INIT = "__init__.mojo"
#: a file that states a function or a type at its top level is no words module: said without reading its code
_SURELY_NOT = re.compile(r"^(?:def|fn)[ \t]+\w+[ \t]*[\[(]|^(?:struct|trait|class)[ \t]+\w+[^\n]*:[ \t]*$|^@\w", re.M)
_COMPTIME = re.compile(r"comptime[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*(?::[^=\n]*)?=(?!=)")
_FROM = re.compile(r"from[ \t]+\S+[ \t]+import\b(.*)\Z", re.S)
_IMPORT = re.compile(r"import[ \t]+(.*)\Z", re.S)
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _local_names(masked: str):
    """The names an import statement (its text with the strings masked) gives its module, None when it is no import
    statement this reader takes: `from m import A, B as C` gives A and C; `import a.b, c as d` gives a and d."""
    found = _FROM.match(masked)
    plain = None if found else _IMPORT.match(masked)
    if not found and not plain:
        return None
    out = []
    for item in re.sub(r"[()\\\n]", " ", (found or plain).group(1)).split(","):
        words = item.split()
        if not words:
            continue   # (a comma before the closing bracket)
        if len(words) == 3 and words[1] == "as" and _NAME.fullmatch(words[2]):
            out.append(words[2])
        elif len(words) == 1 and found and _NAME.fullmatch(words[0]):
            out.append(words[0])
        elif len(words) == 1 and plain and re.fullmatch(r"[A-Za-z_][\w.]*", words[0]):
            out.append(words[0].split(".")[0])
        else:
            return None   # (a star, or a shape this reader does not know)
    return out or None


def words_table(text: str):
    """{"names": {name: the statement that states it}, "reads": {name: the other names of the module its statement
    reads}} of a words module's TEXT; None when the text is no words module (module note WHAT A WORDS MODULE IS)."""
    if _SURELY_NOT.search(text):
        return None
    code = mojo_code.code_text(text)
    if code is None:
        return None
    long_string = []

    def mask(found):
        if "\n" in found.group(0):
            long_string.append(True)
        return '""'
    # (the strings masked, as tools/bincache.py parse_imports masks them: a bracket, a quote or a name inside one is
    # none of the statement's)
    masked = bincache._QUIET_RE.sub(mask, code)
    if long_string:
        return None
    hidden, shown = masked.split("\n"), code.split("\n")
    if len(hidden) != len(shown):
        return None
    statements, depth, continued = [], 0, False
    for line, whole in zip(hidden, shown):
        if depth == 0 and not continued:
            if not line.strip():
                continue
            if line[0] in " \t":
                return None   # an indented statement: a body
            statements.append([line, whole])
        else:
            statements[-1][0] += "\n" + line
            statements[-1][1] += "\n" + whole
        depth += sum(line.count(c) for c in "([{") - sum(line.count(c) for c in ")]}")
        if depth < 0:
            return None
        continued = line.endswith("\\")
    if depth != 0 or continued:
        return None
    names, tokens = {}, {}
    for masked_one, one in statements:
        found = _COMPTIME.match(masked_one)
        if found:
            stated = [found.group(1)]
            tokens[found.group(1)] = frozenset(_NAME.findall(masked_one[found.end(1):]))
        else:
            stated = _local_names(masked_one)
            if stated is None:
                return None   # neither a `comptime` statement nor an import
        for name in stated:
            if name in names:
                return None   # a name stated twice: which one a reader gets is not decided here
            names[name] = one
    stated = frozenset(names)
    return {"names": names, "reads": {n: sorted((words & stated) - {n}) for n, words in tokens.items()}}


def words_digest(table: dict, used) -> str | None:
    """The hex digest a key holds for a words module (its TABLE) of which a library's files import the names USED: over
    the statements of those names and of the names they read, in name order. None when USED asks for a name the module
    does not state (the caller keys the whole file)."""
    todo, seen = sorted(used), set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        if name not in table["names"]:
            return None
        seen.add(name)
        todo += table["reads"].get(name, ())
    h = hashlib.sha256(WORDS_FORM)
    for name in sorted(seen):
        h.update(name.encode() + b"\0" + table["names"][name].encode("utf-8") + b"\0")
    return h.hexdigest()


def _file_words(item):
    """(REL, `words_table` of the file at TREE/REL) for (REL, TREE): one unit of a worker pool."""
    rel, tree = item
    if rel.endswith("/" + INIT) or rel == INIT or rel.startswith(mojo_code.DOCS_SHIPPED) or not rel.endswith(".mojo"):
        return rel, None
    try:
        text = (Path(tree) / rel).read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return rel, None
    return rel, words_table(text)


#: an import of every module of a package
_STAR = re.compile(r"\bimport[ \t]*\(?[ \t\\\n]*\*")


class _Uses:
    """What `_file_uses` reads of one tree: its words modules, their own file names without the ending (a file that
    imports one of them writes that word, or a star), and a cache of directory listings (tools/bincache.py `_names_in`:
    one tree, which does not change under one `project`)."""

    def __init__(self, words):
        self.words = frozenset(words)
        self.stems = frozenset(Path(rel).stem for rel in self.words)
        self.listings: dict = {}


#: a worker process's own (`_init_uses`); the process that calls `project` with a few files hands its own to `_file_uses`
#: and sets none, so two calls in one process never read each other's tree
_STATE = _Uses(())


def _init_uses(words):
    """`_file_uses`'s reading of the words modules WORDS, for this process (a worker of the pool)."""
    global _STATE
    _STATE = _Uses(words)


def _file_uses(item, state=None):
    """(REL, ({words module: the names the file at TREE/REL imports from it}, the words modules it reaches any other
    way)) for (REL, TREE): one unit of a worker pool (module note WHAT A LIBRARY READS OF IT). A file that cannot be
    read as the closure walk reads it reaches every words module whole (None in the place of the pair). STATE: the
    tree's `_Uses`, this process's when none is given."""
    state = _STATE if state is None else state
    rel, tree = item
    tree = Path(tree)
    here = tree / rel
    try:
        text = here.read_text(encoding="utf-8", errors="replace")   # (capi_split._file_step's reading)
    except OSError:
        return rel, None
    if not (state.stems.intersection(_NAME.findall(text)) or _STAR.search(text)):
        return rel, ({}, [])   # no import of a words module can be written without its name, but a star
    by_name, whole = {}, set()
    for module, names in bincache.parse_imports(text):
        parts = [p for p in module.lstrip(".").split(".") if p]
        # (a statement resolves to a words module only by that module's own name, as the last part of the module it
        # names or as a name it imports, or by a star)
        if not ((parts and parts[-1] in state.stems) or any(n == "*" or n in state.stems for n in names)):
            continue
        found = bincache.resolve(module, names, here, [tree], state.listings)
        if not found:
            continue   # (an import the walk finds no file for adds none to the closure either)
        # where tools/bincache.py `resolve` looks: the file the MODULE itself is (`leaves`), and the files its NAMES
        # are as modules of a package of that name (`as_modules`)
        if module.startswith("."):
            base = here.parent
            for _ in range(len(module) - len(module.lstrip(".")) - 1):
                base = base.parent
            search = [base]
        else:
            search = [tree, here.parent]
        leaves = {root.joinpath(*parts[:-1], parts[-1] + ".mojo") for root in search} if parts else set()
        as_modules = {root.joinpath(*parts, n + ".mojo") for root in search for n in names if n != "*"}
        for path in found:
            if not path.is_relative_to(tree):
                continue
            there = path.relative_to(tree).as_posix()
            if there not in state.words:
                continue
            if names and "*" not in names and path in leaves and path not in as_modules:
                by_name.setdefault(there, set()).update(names)
            else:
                whole.add(there)
    return rel, ({module: sorted(names) for module, names in by_name.items()}, sorted(whole))


def _mapped(fn, items, workers, init=None, initargs=(), here=None):
    """FN over ITEMS, in order: across a pool of processes, each started with INIT(*INITARGS) (module note PARALLEL
    PLAN); for a few items in this process, by HERE when it is given (FN with what INIT would have set, handed over)."""
    workers = max(1, min(int(workers or 1), len(items) or 1))
    if workers == 1 or len(items) < POOL_FROM:
        return list(map(here or fn, items))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=initargs) as pool:
        return list(pool.map(fn, items, chunksize=max(1, len(items) // (workers * 8))))


def project(tree, files_of: dict, workers) -> dict[str, dict[str, str]]:
    """{library: {words module of its closure: the hex digest its key holds for it}} over the staged TREE for FILES_OF
    {library: the tree-relative files its key holds} (module note). A module that is not in a library's answer is
    keyed whole by the caller: one that is no words module, one a file of the library reaches other than by name, one
    no file of the library imports a name of, one asked for a name it does not state."""
    tree = Path(tree)
    every = sorted({rel for rels in files_of.values() for rel in rels if rel.endswith(".mojo")})
    tables = {rel: table for rel, table in _mapped(_file_words, [(rel, str(tree)) for rel in every], workers)
              if table is not None}
    if not tables:
        return {name: {} for name in files_of}
    state = _Uses(tables)
    uses = dict(_mapped(_file_uses, [(rel, str(tree)) for rel in every], workers, _init_uses, (frozenset(tables),),
                        here=lambda item: _file_uses(item, state)))
    out = {}
    for name, rels in files_of.items():
        used = {rel: set() for rel in rels if rel in tables}
        whole = set()
        for rel in rels:
            if not used:
                break
            if rel not in uses:
                continue   # (no Mojo file: it imports nothing)
            if uses[rel] is None:
                whole.update(used)   # a file this reading could not take: every words module of the library, whole
                continue
            by_name, other = uses[rel]
            whole.update(other)
            for module, names in by_name.items():
                if module in used:
                    used[module].update(names)
        row = {}
        for module, names in used.items():
            if module in whole or not names:
                continue
            digest = words_digest(tables[module], names)
            if digest is not None:
                row[module] = digest
        out[name] = row
    return out


def main(argv=None) -> int:
    """`python3 tools/ops/mojo_words.py [--target host] [--mode identical]`: the words modules of this checkout's split
    stage and, per library, how many of them its keys read by name and which it holds whole (a file of it reaches the
    module another way, none imports a name of it, or a name is asked that it does not state). Stages once, compiles
    nothing; the orchestrator's (AGENTS.md "Lanes": no lane runs anything)."""
    import argparse
    import shutil
    import tempfile
    import capi_split  # tools/ops (here: it is the stage's and the closures' owner, and imports nothing of this module)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", default="host")
    ap.add_argument("--mode", default="identical")
    a = ap.parse_args(argv)
    flags = capi_split.target_flags(a.target, a.mode)
    workers = max(1, capi_split.fanout.cores_allowed())
    tree = Path(tempfile.mkdtemp(prefix="mojo_words_")).resolve()
    try:
        roots = capi_split.stage(capi_split.load_map(), tree)
        skip = capi_split.identical_key_skip(tree, a.mode, flags)
        files_of = {name: sorted(rel for rel in (p.relative_to(tree).as_posix() for p in order) if rel not in skip)
                    for name, (order, _missing) in capi_split.closures(tree, roots, workers, skip).items()}
        every = sorted({rel for rels in files_of.values() for rel in rels if rel.endswith(".mojo")})
        words = {rel for rel, table in _mapped(_file_words, [(rel, str(tree)) for rel in every], workers)
                 if table is not None}
        named = project(tree, files_of, workers)
        print("mojo_words: %d of the %d staged modules hold only words (target %s, mode %s)"
              % (len(words), len(every), a.target, a.mode))
        for name, rels in files_of.items():
            held = sorted(words.intersection(rels))
            whole = [rel for rel in held if rel not in named[name]]
            print("%-18s %3d words modules: %3d by name, %3d whole%s" % (
                name, len(held), len(held) - len(whole), len(whole),
                (": " + ", ".join(whole[:6]) + (" and %d more" % (len(whole) - 6) if len(whole) > 6 else "")) if whole else ""))
        return 0
    finally:
        shutil.rmtree(tree, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
