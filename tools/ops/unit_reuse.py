#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""LIBRARIES TAKEN FROM AN EARLIER BUILD'S DIRECTORY BY KEY (lane w755, 2026-12-23; AGENTS.md part 5 "Compilation and
verification are untangled", "Never bypass checks or reuse stale evidence"): `capi_split.py build --reuse-from DIR`.

Why: the laptop's integration round built all 30 libraries every time, one compiler at a time (2 h 13 min in round 25),
although the keys that say which libraries a change reaches exist since 2026-12-13 (tools/ops/core_reach.py) and the
boxes reuse libraries by them (tools/ops/unit_store.py). Each round's libraries stay in the round's own out directory,
so the next round takes from the last one every library whose key is equal, and compiles the rest.

THE KEY of a library is tools/ops/unit_store.py's (`fields_of`: target, mode, library, file, platform, flags, the box's
system fields, and the LIBRARY BUILD KEY of tools/ops/core_reach.py: every file of the library's staged closure with
its bytes, the generated tables among them, a unit's seam with the front, the flags, the build environment, the
toolchain pin and the build steps), and four fields more:
  compiler   the compiler itself: the sha256 of the installed `mojo`, its version line, the installed toolchain packages
             (what is in the environment, which can lag the lock file) and the precompiled standard library packages
             (tools/ops/check_sources.py toolchain_facts), not only the pin
  link       what the link and the steps after it read and no other field holds (`link_facts`; audit w755a): the
             linker's own version line (`ld --version`, which the system fields ask, names no version on macOS), the
             environment the linker and the C compiler driver read (LINK_ENV: MACOSX_DEPLOYMENT_TARGET decides a Mac
             library's minimum macOS, SDKROOT and the rest what it is linked against), the version of the LIEF that
             rewrites every identical library (tools/ops/host_math.py lief_python: it may be another Python than the
             lock's), and the audits no keyed build step holds (AUDIT_STEPS)
  map_row    the library's row of tools/ops/capi_units.json (NOT_BUILT left out, which no build step reads: its
             `note`, and `opt_in` and `session_tests`, which say which verify tests are the unit's)
  runtime    the checkout's runtime library directory, which the compiler writes into every library
and `tool`, this module's version word (TOOL): change it whenever what is recorded or compared here changes.

THE CODE KEY (lane w968, 2026-12-27). The library build key above reads every closure file's raw bytes, so a comment
or a docstring edited in a file many libraries hold compiled all of them (`core/native_archive_write.mojo` between
rounds 24 and 25: a docstring, 18 libraries). Here the same files are keyed by the digest of their CODE
(tools/ops/mojo_code.py: the text without comments, blank lines, trailing white space and docstrings; every string
literal byte for byte; a file read with any doubt by its raw bytes), in core_reach's order, under the schema word
CODE_KEY, with core_reach's column part (`build_common`) unchanged. A unit's seam with the front is in its key the same
way: the files both hold, by their code. The boxes' store (tools/ops/unit_store.py) and the release's keys are not
changed: they read raw bytes.
  What can differ between a library taken on an equal code key and one compiled now: the line number a crash prints. The
  standard library's bounds check compiles its caller's file and line into its abort message, so a library taken after
  a comment that added a line names the old line there; no answer, refusal or bit reads it (mojo_code.py's note). A flag
  that asks for more (`raw_flags`: a debug level or assertions) keys every file raw, the key above, and so does a file
  that asks for a place itself (mojo_code.LOCATION_WORDS).
  The seam units.json records (capi_split.seam_digests) stays the raw one. A library whose key is equal and whose row
  holds the seam its own build recorded is taken, and its row is written with this tree's seam (`judge`, `take`).
  unit_files.tsv holds the digests the key holds, so a CAUSE names only a file whose code moved.

WHERE EACH INPUT OF A COMPILE IS KEYED (audit w755a). Source files, the generated tables, the framework and Unicode
tables a build writes, the unit map's generated modules, the hook forms, the split forms: files of the staged tree, in
the closure when the library's root reaches them. The verify index and references: data files no compile reads. The
owned host math (portable_math.c, its table, host_math.py), the PTX, cubin, hip, air and ISA steps, capi_build.sh and
capi_split.py: capi_split.KEY_BUILD. The front's exports: read again from the header at the end of every build, reused
front included. libMojolearnMath and the selector: built again in every build, never taken. The staging directory's
path is in the front (a message's text) and not in the key: two fronts of one key can differ there, in no code.
ANOTHER CHECKOUT'S LIBRARY IS NEVER TAKEN: `runtime` is this checkout's path, so its keys differ.

WHAT IS WRITTEN, beside the libraries of a build given --reuse-from (also when DIR holds nothing yet):
  unit_keys.tsv    a line per library that passed every check of its build (its units.json row; the front's sha256):
                   library, key, file, size, sha256, where it came from ("built", or "reused from <dir> key <key>")
  unit_files.tsv   library, closure file, sha256: what `--explain` compares, and the closure of every library
  unit_inputs.json per library, the key's inputs that are not closure files, by name

WHEN A LIBRARY IS TAKEN. Its line in DIR/unit_keys.tsv has this tree's key, its file has the line's size and sha256,
DIR/units.json records the same sha256 for it (the record that it passed its build's checks), and on macOS its install
name is not a path of another build (a program linked against it would load the libraries of the directory it was built
in). It is COPIED (never linked) and hashed again after the copy. Anything else compiles it, and the reason is said:
no key file, a key file of another tool version, a missing or changed library, a compiler that cannot be read, a fault
build, an input that cannot be read. The build then checks the whole directory as it checks a build of chosen units
(capi_split.py judge_kept_rows: every taken library's bytes and its seam with the front; the exports).

THE CAUSES. For every library that compiles, the closure files whose digest differs from DIR's record, one per line
(`REBUILD <library>: <file> <changed|added|gone>`), the inputs that differ by name, and one line per differing file with
the libraries it reaches, most first (`CAUSE <file> -> N libraries: ...`). Printed by `--explain`, which compiles
nothing; a build writes them to <out>/logs/rebuild-causes.txt and prints the CAUSE lines of at most TOP_CAUSES files.

In no library's key (it changes no compiled byte). PARALLEL PLAN: the closure walks and digests are core_reach's (worker
processes, threads); candidate libraries are hashed and copied side by side on a thread pool from the cores.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bincache  # noqa: E402  (key_of, sha256_file: the store's own)
import capi_split  # noqa: E402  (the unit map's reading, the key's build steps and environment)
import core_reach  # noqa: E402  (the library build key and the closures: one walk)
import mojo_code  # noqa: E402  (a Mojo file's code: its text without comments and docstrings)
import unit_store  # noqa: E402  (the store key's fields, units.json's reader and writer, the copy)

#: the version word: first in the key table and in every key
#: (v2, audit w755a: the `link` field, the installed packages, the files recorded are the files the key holds;
#: v3, lane w968: THE CODE KEY, and a taken unit's row carries this tree's seam)
TOOL = "mojolearn.unit-reuse.v3"
#: the schema word of a library's key over the code of its closure (`code_keys`)
CODE_KEY = "mojolearn.library-code-key.v1"
#: fewer closure files than this are scanned in this process (a pool of processes costs more than it saves)
CODE_POOL_FROM = 64
#: the environment the system linker and the C compiler driver read that no other field holds, "-" when unset
LINK_ENV = ("MACOSX_DEPLOYMENT_TARGET", "SDKROOT", "DEVELOPER_DIR", "TOOLCHAINS", "LIBRARY_PATH", "COMPILER_PATH")
#: the audits a build runs on a library that are no file of capi_split.KEY_BUILD: a library is recorded as passed, so an
#: edited audit must see it again
AUDIT_STEPS = ("tools/ops/macos_floor.py",)
#: the words of a unit map row no build step reads (module note, map_row)
NOT_BUILT = ("note", "opt_in", "session_tests")
KEYS_TABLE, FILES_TABLE, INPUTS = "unit_keys.tsv", "unit_files.tsv", "unit_inputs.json"
KEY_COLUMNS = ("library", "key", "file", "size", "sha256", "source")
#: `judge`'s words for the ordinary case, a library whose inputs changed
KEY_DIFFERS = "its key differs"
CAUSES = "rebuild-causes.txt"
TOP_CAUSES = 12
#: the planning tables of an earlier build, taken when the out directory has none (they plan memory and the start order)
PLANNING = ("peaks.tsv", "compile_history.tsv")


def compiler_facts(repo) -> dict:
    """The installed compiler (module note THE KEY). Raises ValueError when the compiler that will run cannot be read:
    none is installed in the checkout's environment, or the `mojo` on the path is another file."""
    import check_sources
    repo = Path(repo)
    installed = repo / ".pixi" / "envs" / "default" / "bin" / "mojo"
    on_path = shutil.which("mojo")
    if on_path and installed.is_file() and Path(on_path).resolve() != installed.resolve():
        raise ValueError("the mojo on the path (%s) is not the checkout's (%s)" % (on_path, installed))
    facts = check_sources.toolchain_facts(repo)
    if not facts.get("available") or not facts.get("compiler_sha256") or not facts.get("version"):
        raise ValueError("no readable compiler at %s" % installed)
    return {k: facts[k] for k in ("compiler_sha256", "version", "installed", "precompiled_packages")}


def lief_version(target, mode) -> str:
    """The version of the LIEF the OWNED HOST MATH stage will rewrite this column's libraries with, "-" when the stage
    rewrites nothing or no Python has LIEF (the build then refuses in its own words). Raises ValueError when the
    Python it names cannot say."""
    host_math = capi_split.host_math
    python = host_math.lief_python() if host_math.staged(target, mode) and host_math.owned_enabled() else None
    if not python:
        return "-"
    run = subprocess.run([str(python), "-c", "import lief; print(lief.__version__)"], capture_output=True, text=True,
                         timeout=120)
    if run.returncode != 0 or not run.stdout.strip():
        raise ValueError("the LIEF of %s names no version" % python)
    return run.stdout.strip()


def link_facts(target, mode, repo, environ=None) -> dict:
    """What the link and the steps after it read and no other field holds (module note THE KEY, `link`)."""
    environ = os.environ if environ is None else environ
    digests = capi_split.key_file_digests(AUDIT_STEPS, repo)
    out = {"ld": bincache.first_line(["ld", "-v"]), "lief": lief_version(target, mode)}
    out.update({"env " + name: environ.get(name, "-") for name in LINK_ENV})
    out.update({"audit " + rel: (digests[rel].hex() if digests[rel] != b"-" else "-") for rel in AUDIT_STEPS})
    return out


def map_row(m: dict, name: str) -> dict:
    """Library `name`'s row of the unit map without NOT_BUILT ("front": the map's front entry)."""
    row = m["front"] if name == "front" else next(u for u in m["units"] if u["unit"] == name)
    return {k: v for k, v in row.items() if k not in NOT_BUILT}


class Facts:
    """This tree's side: per library its key, its closure files' digests and its other inputs by name; the seams.
    BUILD: {library: library build key}; CLOSURES: {library: {closure file: sha256}} (the files the key holds)."""

    def __init__(self, target, mode, flags, m, build, seams, closures, compiler, system, runtime, link, inputs=None,
                 code=False):
        self.target, self.mode, self.seams, self.closures = target, mode, dict(seams), closures
        #: True when BUILD holds code keys: an equal key then says the code on both sides of a seam is equal (`judge`)
        self.code = bool(code)
        self.file, self.key, self.inputs = {}, {}, {}
        for name, build_key in build.items():
            own = {"tool": TOOL, "compiler": compiler, "link": link, "map_row": map_row(m, name), "runtime": str(runtime)}
            fields = dict(unit_store.fields_of(target, mode, name, build_key, flags, system), **own)
            self.file[name] = fields["file"]
            self.key[name] = bincache.key_of(fields)
            self.inputs[name] = by_name(dict(
                inputs or {}, target=target, mode=mode, flags=list(flags), system=system,
                seam=self.seams.get(name, "-"), **own))


def by_name(inputs: dict) -> dict[str, str]:
    """INPUTS as {name: text}, a table's entries each under "<table>.<entry>", so a cause names the one that moved."""
    out = {}
    for k, v in inputs.items():
        out.update({"%s.%s" % (k, sub): bincache.canonical(x) for sub, x in v.items()} if isinstance(v, dict) and v
                   else {str(k): bincache.canonical(v)})
    return out


def step_inputs(target, repo) -> dict:
    """The library build key's inputs that are not closure files (core_reach.build_common's), by name, for the causes."""
    files = capi_split.KEY_TOOLCHAIN + core_reach.build_steps()
    digests = capi_split.key_file_digests(files, repo)
    out = {"file " + rel: (digests[rel].hex() if digests[rel] != b"-" else "-") for rel in files}
    out.update({"env " + name: capi_split.key_env_value(name) for name in capi_split.KEY_ENV})
    out["C compiler"] = capi_split._cc_identity()
    out["device code"] = capi_split.release_targets.device_code(target)
    return out


def tree_facts(m, tree, roots, target, mode, flags, workers) -> Facts:
    """`Facts` of the staged TREE a build is about to compile (never of the checkout: the bytes keyed are the bytes the
    compiler reads). Raises OSError / ValueError / SubprocessError when an input cannot be read."""
    repo = capi_split.REPO
    tree = Path(tree).resolve()
    compiler = compiler_facts(repo)
    skip = capi_split.identical_key_skip(tree, mode, flags)
    common = core_reach.build_common(target, mode, flags)
    keys, _closures, seams = core_reach.tree_facts(tree, roots, common, workers, skip=skip)
    # (audit w755a: the files the KEY holds; core_reach's closures also hold what only a fast-only file imports, which
    # is in no identical key, so a cause could name a file that caused nothing)
    held = {n: v["paths"] for n, v in keys.items()}
    raw = raw_flags(flags)
    if raw:
        build = {n: v["key"] for n, v in keys.items()}
    else:
        # (lane w968) THE CODE KEY: the same files, each by the digest of its code (module note THE CODE KEY)
        code = code_digests(tree, sorted(set().union(*held.values())) if held else [], workers)
        held = {n: {rel: code[rel] for rel in paths} for n, paths in held.items()}
        build = code_keys(common, held)
    return Facts(target, mode, flags, m, build, seams, held,
                 compiler, unit_store.system_fields(), repo / ".pixi" / "envs" / "default" / "lib",
                 link_facts(target, mode, repo), step_inputs(target, repo), code=not raw)


# ---------------------------------------------------------------- the code key

def raw_flags(flags) -> str:
    """The flag that makes a library hold more of its files' places than the bounds checks' ("" when none does): every
    file is then keyed by its raw bytes, as core_reach keys it (module note THE CODE KEY)."""
    for flag in flags or ():
        text = str(flag)
        if text == "-g" or "debug" in text.lower() or "ASSERT" in text:
            return text
    return ""


def code_digests(tree, rels, workers) -> dict[str, str]:
    """{closure file: mojo_code.code_digest of its bytes in TREE}. PARALLEL PLAN: the files are independent units; on
    more than one worker they are read and scanned by a pool of processes (the scan is Python, which threads do not
    run side by side), a chunk of files per task."""
    items = [(rel, str(Path(tree) / rel)) for rel in rels]
    workers = max(1, min(int(workers or 1), len(items) or 1))
    if workers == 1 or len(items) < CODE_POOL_FROM:
        return dict(map(mojo_code.digest_file, items))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(mojo_code.digest_file, items, chunksize=max(1, len(items) // (workers * 8))))


def code_keys(common: bytes, held: dict[str, dict[str, str]]) -> dict[str, str]:
    """{library: its build key over the CODE of its closure}: core_reach.tree_facts's key with each file's code digest
    in place of its raw one, under another schema word. A unit's seam with the front is the files both hold, each by
    its code digest: the code compiled on both sides of the seam."""
    front, out = held.get("front"), {}
    for name, files in held.items():
        h = hashlib.sha256(CODE_KEY.encode() + b"\0" + common)
        h.update(b"library\0" + name.encode())
        for rel in sorted(files):
            h.update(rel.encode() + b"\0" + files[rel].encode() + b"\0")
        if name != "front":
            h.update(b"seam\0")
            for rel in ([] if front is None else sorted(set(files) & set(front))):
                h.update(rel.encode() + b"\0" + files[rel].encode() + b"\0")
        out[name] = h.hexdigest()
    return out


# ---------------------------------------------------------------- the record of a directory

def read_keys(directory) -> tuple[dict[str, dict], str]:
    """({library: its line}, "") of DIR/unit_keys.tsv, or ({}, why none is read)."""
    path = Path(directory) / KEYS_TABLE
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return {}, "no %s in %s" % (KEYS_TABLE, directory)
    if not lines or lines[0] != "# " + TOOL:
        return {}, "%s was written by another tool version (%s)" % (path, (lines or ["empty"])[0][:80])
    if len(lines) < 2 or tuple(lines[1].split("\t")) != KEY_COLUMNS:
        return {}, "%s has other columns" % path
    rows = {}
    for line in lines[2:]:
        cols = line.split("\t")
        if len(cols) == len(KEY_COLUMNS) and cols[3].isdigit():
            rows[cols[0]] = dict(zip(KEY_COLUMNS, cols))
    return rows, ""


def read_files(directory) -> dict[str, dict[str, str]]:
    """{library: {closure file: sha256}} of DIR/unit_files.tsv ({} when it is absent or another tool version's)."""
    out: dict[str, dict[str, str]] = {}
    try:
        lines = (Path(directory) / FILES_TABLE).read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return out
    if not lines or lines[0] != "# " + TOOL:
        return out
    for line in lines[2:]:
        cols = line.split("\t")
        if len(cols) == 3:
            out.setdefault(cols[0], {})[cols[1]] = cols[2]
    return out


def read_inputs(directory) -> dict[str, dict[str, str]]:
    try:
        doc = json.loads((Path(directory) / INPUTS).read_text())
    except (OSError, ValueError):
        return {}
    return doc.get("libraries", {}) if isinstance(doc, dict) and doc.get("tool") == TOOL else {}


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(".%s.%d.part" % (path.name, os.getpid()))
    tmp.write_text(text)
    os.replace(tmp, path)


def write_record(directory, lines: dict[str, dict], files: dict[str, dict[str, str]], inputs: dict[str, dict]) -> None:
    """The three files of a directory (module note WHAT IS WRITTEN), each through a temporary name, the key table last:
    a directory without it is never taken from."""
    directory = Path(directory)
    (directory / KEYS_TABLE).unlink(missing_ok=True)
    names = sorted(lines)
    _write(directory / FILES_TABLE, "\n".join(
        ["# " + TOOL, "library\tfile\tsha256"]
        + ["%s\t%s\t%s" % (n, rel, sha) for n in names for rel, sha in sorted(files.get(n, {}).items())]) + "\n")
    _write(directory / INPUTS, json.dumps({"tool": TOOL, "libraries": {n: inputs.get(n, {}) for n in names}},
                                          indent=1, sort_keys=True) + "\n")
    _write(directory / KEYS_TABLE, "\n".join(
        ["# " + TOOL, "\t".join(KEY_COLUMNS)] + ["\t".join(str(lines[n][c]) for c in KEY_COLUMNS) for n in names]) + "\n")


def recorded(directory, front_file: str) -> dict[str, tuple[str, dict]]:
    """{library: (sha256, its record)} of the libraries of the front `front_file` that DIR/units.json records as passed:
    a unit's row; the front's entry (its sha256 is written only when it passed)."""
    rows, fronts = unit_store.read_units(Path(directory))
    out = {str(r.get("unit")): (str(r["sha256"]), r) for r in rows if r.get("front") == front_file and r.get("sha256")}
    front = fronts.get(front_file) or {}
    if front.get("sha256"):
        out["front"] = (str(front["sha256"]), front)
    return out


def install_name_problem(path) -> str:
    """Why the macOS library PATH may not be used from another directory, "" when it may: its install name is an absolute
    path (what the linker records as the name to load), not @rpath/<file>. "" off macOS."""
    if sys.platform != "darwin":
        return ""
    import capi_wheel  # its Mach-O reader
    try:
        name = capi_wheel.macho_id(Path(path).read_bytes())
    except (OSError, ValueError, IndexError) as exc:
        return "its install name cannot be read (%s)" % exc
    return "" if name in (None, "@rpath/" + Path(path).name) else "its install name is %s" % name


def judge(directory, name: str, facts: Facts, lines: dict, passed: dict, name_problem=install_name_problem,
          old_inputs=None) -> str:
    """Why library `name` is not taken from DIRECTORY, "" when it is (module note WHEN A LIBRARY IS TAKEN).
    OLD_INPUTS: DIRECTORY's `read_inputs` (the seam its build recorded for each library)."""
    line = lines.get(name)
    if line is None:
        return "%s has no line for it" % KEYS_TABLE
    if line["file"] != facts.file[name]:
        return "its line names another file"
    if line["key"] != facts.key[name]:
        return KEY_DIFFERS
    path = Path(directory) / line["file"]
    if not path.is_file():
        return "its library is gone"
    if path.stat().st_size != int(line["size"]):
        return "its library's size is not the recorded one"
    if bincache.sha256_file(path) != line["sha256"]:
        return "its library's sha256 is not the recorded one"
    if (passed.get(name) or ("",))[0] != line["sha256"]:
        return "%s does not record it as passed" % capi_split.UNITS_MANIFEST
    if name != "front" and passed[name][1].get("seam") != facts.seams.get(name):
        # (lane w968) the seam is over raw bytes (capi_split.seam_digests): a comment edit of a file both sides hold
        # moves it and no code. With code keys the equal key above already says the code of every such file is equal
        # (`code_keys` holds the seam's files by their code); what is left to check is that the row is the one of
        # the build that wrote the key line, by the seam that build recorded
        was = (old_inputs or {}).get(name, {}).get("seam")
        if not facts.code or was is None or was != bincache.canonical(passed[name][1].get("seam")):
            return "its seam with the front is not this tree's"
    return name_problem(path)


# ---------------------------------------------------------------- the causes

def differing(facts: Facts, name: str, old_files: dict, old_inputs: dict) -> tuple[list[tuple[str, str]], list[str]]:
    """([(closure file, changed | added | gone)], [the other inputs that differ, by name]) of library `name` against an
    earlier build's record of it."""
    now, was = facts.closures.get(name, {}), old_files.get(name, {})
    files = [(rel, "added" if rel not in was else "gone" if rel not in now else "changed")
             for rel in sorted(set(now) | set(was)) if now.get(rel) != was.get(rel)]
    a, b = facts.inputs.get(name, {}), old_inputs.get(name, {})
    # (the seam is a digest over closure files, which are listed above)
    return files, sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and k != "seam")


def cause_lines(facts: Facts, why: dict[str, str], old_files: dict, old_inputs: dict) -> tuple[list[str], list[str]]:
    """(the REBUILD lines, the CAUSE lines) of the libraries of `why` ({library: the reason it is not taken})."""
    out, reach = [], {}
    for name in sorted(why):
        out.append("REBUILD %s: %s" % (name, why[name]))
        if name not in old_files:
            continue
        files, others = differing(facts, name, old_files, old_inputs)
        for rel, how in files:
            out.append("REBUILD %s: %s %s" % (name, rel, how))
            reach.setdefault(rel, []).append(name)
        out += ["REBUILD %s: input %s changed" % (name, k) for k in others]
        for k in others:
            reach.setdefault("input " + k, []).append(name)
        if not files and not others and why[name] == KEY_DIFFERS:
            # (never expected: every input of the key is recorded by name; said, so that a compile always has a cause)
            out.append("REBUILD %s: no recorded input differs from the earlier build's" % name)
    ranked = sorted(reach.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    return out, ["CAUSE %s -> %d libraries: %s" % (rel, len(names), ",".join(names)) for rel, names in ranked]


# ---------------------------------------------------------------- one build

def say(text: str) -> None:
    print("capi_split: " + text, flush=True)


class Reuse:
    """The reuse of ONE `capi_split.py build` (tools/ops/capi_split.py calls the methods in this order):
    `take(roots)`: the hits placed in the out directory with their units.json records, the roots left to compile;
    `finished(name, ...)`: each library as it passes; `record()`: after units.json is written, this directory's own record; `summary()`: the one line of counts.
    FACTS is None when an input could not be read or the build is a fault build: everything compiles, and no record is
    written (a directory with no key table is never taken from)."""

    def __init__(self, m, tree, all_roots, target, mode, flags, out_dir, source, workers=None, facts=None,
                 name_problem=install_name_problem):
        self.m, self.source, self.out = m, Path(source).resolve(), Path(out_dir).resolve()
        self.front_file = unit_store.front_file(target, mode)
        self.workers = workers or unit_store.workers_default()
        self.name_problem = name_problem
        self.why, self.hits, self.asked, self.lines, self.passed = {}, {}, [], {}, {}
        self.lock = threading.Lock()
        self.facts = facts
        if facts is None:
            fault = unit_store.refusal(os.environ, flags)
            try:
                if fault:
                    raise ValueError(fault)
                self.facts = tree_facts(m, tree, all_roots, target, mode, flags, self.workers)
            except (OSError, ValueError, KeyError, RuntimeError, StopIteration, subprocess.SubprocessError) as exc:
                say("NO REUSE: %s: every library is compiled and no %s is written" % (exc, KEYS_TABLE))

    def _pool(self, n):
        return concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(n or 1, self.workers)))

    def decide(self, roots) -> list[str]:
        """The libraries of ROOTS taken from the source; `why` holds the reason of every other."""
        self.asked = [n for n, _root in roots]
        if self.facts is None:
            self.why = {n: "no key" for n in self.asked}
            return []
        lines, problem = read_keys(self.source)
        passed = recorded(self.source, self.front_file) if lines else {}
        old_inputs = read_inputs(self.source) if lines else {}

        def one(name):
            return name, problem or judge(self.source, name, self.facts, lines, passed, self.name_problem, old_inputs)
        with self._pool(len(self.asked)) as pool:
            verdicts = dict(pool.map(one, self.asked))
        self.why = {n: w for n, w in verdicts.items() if w}
        self.lines, self.passed = lines, passed
        return [n for n in self.asked if not verdicts[n]]

    def causes(self) -> tuple[list[str], list[str]]:
        if self.facts is None:
            return ["REBUILD %s: %s" % (n, w) for n, w in sorted(self.why.items())], []
        return cause_lines(self.facts, self.why, read_files(self.source), read_inputs(self.source))

    def explain(self, roots) -> None:
        """`--explain`: every REBUILD and CAUSE line; nothing is copied, compiled or written."""
        taken = self.decide(roots)
        for line in [x for part in self.causes() for x in part]:
            print(line)
        say("EXPLAIN %d of %d libraries would compile: %s; %d would be taken from %s: %s" % (
            len(self.why), len(self.asked), ",".join(sorted(self.why)) or "none", len(taken), self.source,
            ",".join(sorted(taken)) or "none"))

    def take(self, roots):
        """Copy every hit into the out directory and record it in units.json as the build that made it recorded it (the
        front with THIS tree's seams, as unit_store.place_rows gives them); returns the roots left to compile."""
        names = self.decide(roots)
        if self.facts is None:
            return roots
        self.out.mkdir(parents=True, exist_ok=True)
        for table in PLANNING:
            if (self.source / table).is_file() and not (self.out / table).is_file():
                shutil.copyfile(self.source / table, self.out / table)

        def place(name):
            line = self.lines[name]
            src, dst = self.source / line["file"], self.out / line["file"]
            if src != dst:
                try:
                    unit_store._copy(src, dst)
                    if bincache.sha256_file(dst) != line["sha256"]:
                        raise OSError("the copy's sha256 is not the recorded one")
                except OSError as exc:
                    dst.unlink(missing_ok=True)
                    return name, str(exc)
            return name, ""
        with self._pool(len(names)) as pool:
            for name, problem in pool.map(place, names):
                if problem:
                    self.why[name] = problem
                else:
                    self.hits[name] = self.lines[name]
        # units.json: this front's rows are the hits' (a library that compiles gets its row from the build); a build of
        # chosen units keeps the rows of the libraries nobody asked for, as before. A front that is to compile keeps
        # its SEAMS only, this tree's (no sha256: it has not passed): when its compile fails, the units beside it are
        # still judged by the seam they share with it and keep their rows, so the next build takes them
        rows, fronts = unit_store.read_units(self.out)
        rows = [r for r in rows if r.get("front") != self.front_file or r.get("unit") not in self.asked]
        # (lane w968) a taken unit's row carries THIS tree's seam: `judge` took it on equal code on both sides of the
        # seam, and the build's own check of every kept row (capi_split.judge_kept_rows) compares the raw seams
        rows += [dict(self.passed[n][1], seam=self.facts.seams.get(n, self.passed[n][1].get("seam")))
                 for n in sorted(self.hits) if n != "front"]
        if "front" in self.hits:
            fronts[self.front_file] = dict(self.passed["front"][1], seams=dict(self.facts.seams))
        elif "front" in self.asked:
            fronts[self.front_file] = {"seams": dict(self.facts.seams)}
        every, causes = self.causes()   # (read before this directory's record is written: it may be the source)
        unit_store.write_units(self.out, rows, fronts)
        self.record()
        (self.out / "logs").mkdir(exist_ok=True)
        (self.out / "logs" / CAUSES).write_text("\n".join(causes + every) + "\n")
        for name in sorted(self.hits):
            say("REUSED %s (key %s) from %s" % (name, self.hits[name]["key"][:12], self.source))
        for line in causes[:TOP_CAUSES]:
            say(line)
        say("REUSE PLAN: %d taken, %d to compile; every cause in %s" % (
            len(self.hits), len(self.why), self.out / "logs" / CAUSES))
        return [r for r in roots if r[0] not in self.hits]

    def finished(self, name: str, path, paths: dict, describe=None) -> None:
        """A library this build compiled and that passed every gate of its own, recorded AT ONCE (as the unit store puts
        one: tools/ops/unit_store.py A FINISHED UNIT IS STORED AT ONCE): a round that is stopped or crashes after an
        hour leaves what finished to the next one. Its units.json record is `unit_store.describe_library`'s, the one
        the build writes at its end over this; a library that fails its export checks gets none. The host library only:
        a GPU library's record holds what is judged over the whole build. Called from the build's workers; never fails
        the build."""
        if self.facts is None or self.facts.target != "host":
            return
        try:
            row, code, problems = (describe or unit_store.describe_library)(self.facts, name, Path(path), paths, self.m)
            if problems:
                return
            with self.lock:
                rows, fronts = unit_store.read_units(self.out)
                if name == "front":
                    fronts[self.front_file] = {"seams": dict(self.facts.seams), "sha256": bincache.sha256_file(path),
                                               "code_sha256": code}
                else:
                    rows = [r for r in rows if r.get("front") != self.front_file or r.get("unit") != name] + [row]
                unit_store.write_units(self.out, rows, fronts)
                self.record()
        except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError) as exc:
            say("%s is not recorded before the end of the build (%r)" % (name, exc))

    def record(self) -> None:
        """This directory's record: a line for each library units.json records as passed now: the ones taken, the ones
        this build compiled, and a library the build did not touch when its earlier line still names its bytes."""
        if self.facts is None:
            (self.out / KEYS_TABLE).unlink(missing_ok=True)
            return
        old, _why = read_keys(self.out)
        old_files, old_inputs = read_files(self.out), read_inputs(self.out)
        lines, files, inputs = {}, {}, {}
        for name, (sha, _row) in recorded(self.out, self.front_file).items():
            path = self.out / self.facts.file.get(name, "")
            if name in self.asked:
                source = ("reused from %s key %s" % (self.source, self.hits[name]["key"]) if name in self.hits
                          else "built")
                if name not in self.facts.key or not path.is_file():
                    continue
                lines[name] = dict(zip(KEY_COLUMNS, (name, self.facts.key[name], path.name, path.stat().st_size, sha,
                                                     source)))
                files[name], inputs[name] = self.facts.closures[name], self.facts.inputs[name]
            elif name in old and old[name]["sha256"] == sha:
                lines[name], files[name], inputs[name] = old[name], old_files.get(name, {}), old_inputs.get(name, {})
        write_record(self.out, lines, files, inputs)

    def summary(self) -> str:
        """The round's one line: what was compiled here, what was taken, of how many."""
        built = [n for n in self.asked if n not in self.hits]
        return "REUSE built=%d reused=%d of %d (built: %s; reused: %s; from %s)" % (
            len(built), len(self.hits), len(self.asked), ",".join(sorted(built)) or "none",
            ",".join(sorted(self.hits)) or "none", self.source)
