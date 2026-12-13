#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GENERIC INSTANTIATION, MEASURED FROM THE BUILT LIBRARIES (lane w57-board, 2026-12-13; the reviewer's priority 6:
"generic instantiation: measure first"). No source change and nothing compiled: this reads the unit libraries a
split build already left.

    instantiation_report.py report --libs DIR [--libs FILE ...] --out DIR [--column host] [--top K] [--workers N]
                                   [--key-regex RE]
    instantiation_report.py flags [--out DIR]

WHAT THE TOOLCHAIN OFFERS, AND WHAT THIS TOOL USES.
  * Compile time per function or per instantiation: the lane found NO such switch by reading. Every `mojo build`
    in this repository passes only --emit, -j, -D, -I, -o and the target options (tools/ops/capi_build.sh
    --print-flags), and none of the repository's notes names a timing or statistics option of the compiler. A lane
    runs nothing, so the compiler's own option list was not read: `flags` does that for the orchestrator (it runs
    `mojo build --help` and `mojo --help`, through pixi when mojo is not on PATH, and prints every option line that
    names time, timing, stat, trace, profile, report, size, verbose, dump or emit) and writes the full help beside
    the report. If it shows a timing or statistics option, that is the direct measurement and this report becomes its
    cross-check; until then compile time is attributed per LIBRARY only (tools/ops/compile_board.py).
  * Code size per function: the built library's own symbol table, read with `nm`. ELF symbols carry their size
    (`nm -S`); a Mach-O symbol has none, so its size is the distance to the next symbol's address in the address
    order (`nm -n`), the usual reading. Only code symbols are counted (types t, T, w, W).
  * The copies of a generic: by symbol NAME. One name per monomorphised copy; the copies of one generic share the
    name up to their parameters. THE KEY of a symbol is its name with the parameters taken away (`generic_key`).
    THE NAMES, AS THE BUILT LIBRARIES HOLD THEM (lane w58-sched, 2026-12-13: read with grep from the string table of
    ~/mojolearn-evidence/apple-684438c419/libs/libmojolearn_unit_nnscvi.dylib, a macOS library of Mojo 1.2.0; the
    local symbols are there, 401 names in that small unit). A Mojo symbol is not mangled; it is the declaration in
    text, spaces and commas included, hundreds to thousands of characters long:
        _std::collections::list::List::_realloc(::List[$0],::SIMD[DType.int, 1]){conforms_to($0, ::AnyType &
            ::Movable)},T=[typevalue<#kgen.instref<core::member_schema_types::SchemaNested>>, struct<(...)>]
        _std::simd::SIMD::write_to[::Writer & ::AnyType](::SIMD[$0, $1],$2),dtype=index,length=1,writer.T`2x=[...]
        _core::host_parallel::host_parallelize[##__mojo_closure__##[...] & ::AnyType,...]($0%,::SIMD[DType.int, 1],
            ::SIMD[DType.int, 1]),FuncType=[typevalue<#kgen.instref<core::sparse_admit::closure$_index32_of[::DType]
            (...)::task::__storage,...>>, struct<(...)>],func_is_mut`=true_closure_0
        _scvi::scvi_member::_array(::Pointer[True, MutUntrackedOrigin, ...],::SIMD[DType.int, 1])_REMOVED_ARG
        _core::sparse_admit::_bound_text(::String)            _mjunit_nnscvi_v1
    that is: [Mach-O underscore] PATH [DECLARED PARAMETERS in brackets] (SIGNATURE, the parameters as $0, $1)
    [{a requirement}] [a variant word: _REMOVED_ARG, _REMOVED_ARG_wrapper] [::a nested path: a closure's
    ::task::__storage] then ",Name=binding" for every parameter (THE PART THAT DIFFERS BETWEEN THE COPIES: the type
    or value each parameter was bound to, with its layout) and, last, a part word: _closure_0, _closure_1, _resume.
    A generic struct's parameters are NOT in the path (List::_realloc, not List[T]::_realloc): they are bindings too.
    So the key is the PATH (through nested paths), the variant word and the part word; the declared parameters, the
    signature, the requirement and every binding are taken away, as are a compiler clone suffix (.cold.1, .llvm.N)
    and the Mach-O underscore. Overloads of one path share a key (the two raw names of the group show it).
    The report prints, per group, two of the raw names it joined: READ THEM FIRST. WHAT TO LOOK FOR in summary.md:
    (1) the two names of a group differ only after the signature, in a ",T=[typevalue<...>]" binding: then the copies
    are instantiations; (2) they differ in the signature itself: overloads, not copies; (3) a key ends in
    _closure_N or _resume: a part of an instantiated function, counted apart from the function; (4) a key that is a
    long text with brackets in it: a name form this rule does not know; pass --key-regex (a regular expression whose
    first group, or whole match, is the key) and tell the lane.
    A library built without local symbols shows only its exports: the report says so per library (text symbols
    counted) and the answer is then one unit built with `--emit object` and read the same way (`--libs that.o`).
  * ONE COLUMN AT A TIME. A build directory can hold several columns of the same units (the Apple build: the host
    libraries and their _metal_identical twins in one libs/). Read together, every unit would meet its own twin in
    across.tsv as "the same key in two libraries". `--column` names the one that is read (default host: the files
    with no target in their name); the report says which other columns the directory holds.

WHAT IT CANNOT SEE. A copy the optimiser inlined everywhere has no symbol: it cost compile time and is not listed.
Size is code bytes after optimisation, a proxy for the back end's work, not for the front end's (parsing, type
checking and elaborating a generic that was then inlined). So the report ranks candidates; the decision needs the
compile time of one library before and after one change (compile_board.py is that measurement).

Writes into DIR:
  units.tsv           per library: file, code symbols, code bytes, keys, keys with more than one copy, the bytes of
                      those keys and their share of the code
  instantiations.tsv  per (library, key) with more than one copy: copies, bytes, the largest copy, share of the
                      library's code, two raw names
  across.tsv          per key: the libraries that hold it, its copies and bytes over all of them (the same code
                      compiled into several libraries: what a shared library unit or a narrower import would save)
  summary.md          the top K of each table

PARALLEL PLAN: one `nm` per library, the libraries side by side across a thread pool (each worker is a process
running nm and a parse of its output; a few hundred MiB at most for the largest library), workers = the cores this
process may use unless --workers says less (the laptop: pass --workers 4). The grouping is one pass per library in
its worker. The orchestrator runs this tool (lanes run nothing).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE_TYPES = "tTwW"
_NM_LINE = re.compile(r"^([0-9a-fA-F]{8,16})\s+(?:([0-9a-fA-F]{8,16})\s+)?([A-Za-z?-])\s(.*)$")
_CLONE = re.compile(r"(?:\.(?:cold|llvm|constprop|isra|part)(?:\.\d+)?|\.\d+)+$")
#: the part word a Mojo symbol can end with, after its last binding (module note THE NAMES)
_PART = re.compile(r"((?:_REMOVED_ARG(?:_wrapper)?|_closure_\d+|_resume)+)$")
#: a split library's file name: the unit (none: the front) and the column's suffix (none: host)
_LIBRARY = re.compile(r"^libmojolearn_(?:core|unit_([a-z][a-z0-9]*?))(?:_((?:metal|sm_[0-9]+[a-z]*|gfx[0-9a-f]+)_[a-z]+))?"
                      r"\.(?:so|dylib)$")
#: the raw names of summary.md are cut to this many characters (instantiations.tsv holds them whole)
NAME_SHOWN = 240
_HELP_WORDS = re.compile(r"time|timing|stat|trace|profil|report|size|verbose|dump|emit", re.I)


def cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


# ---------------------------------------------------------------- one library's symbols

def parse_nm(text):
    """[(address, size or -1, type, name)] of the defined symbols in `nm -n` output (ELF with -S: `addr size type
    name`; Mach-O: `addr type name`), in the output's order. Undefined symbols (no address) are left out."""
    out = []
    for line in text.splitlines():
        got = _NM_LINE.match(line)
        if not got:
            continue
        size = int(got.group(2), 16) if got.group(2) else -1
        out.append((int(got.group(1), 16), size, got.group(3), got.group(4)))
    return out


def code_symbols(symbols):
    """[(name, bytes)] of the code symbols. A symbol with a recorded size keeps it; one without takes the distance to
    the next higher address among ALL defined symbols (the last one: 0). Several names at one address are one piece of
    code: the first name carries the bytes and the others 0, so nothing is counted twice."""
    ordered = sorted(symbols, key=lambda s: s[0])
    addresses = sorted({s[0] for s in ordered})
    following = {a: b for a, b in zip(addresses, addresses[1:])}
    out, seen = [], set()
    for address, size, kind, name in ordered:
        if kind not in CODE_TYPES:
            continue
        if address in seen:
            out.append((name, 0))
            continue
        seen.add(address)
        if size < 0:
            size = following[address] - address if address in following else 0
        out.append((name, size))
    return out


def _past_group(text, at):
    """The index after the balanced (..), [..] or {..} group that opens at `at` (the end when it never closes)."""
    depth = 0
    for i in range(at, len(text)):
        if text[i] in "([{":
            depth += 1
        elif text[i] in ")]}":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def generic_key(name, macho=False, cut=None):
    """THE KEY of a symbol name (module note THE NAMES): its path, through nested paths, with its variant word and its
    part word; the declared parameters, the signature, the requirement and every binding taken away."""
    text = name[1:] if macho and name.startswith("_") else name
    if cut is not None:
        got = cut.search(text)
        if not got:
            return text
        return got.group(1) if got.groups() and got.group(1) is not None else got.group(0)
    body = _CLONE.sub("", text)
    got = _PART.search(body)
    part = got.group(1) if got else ""
    body = body[:len(body) - len(part)]
    key, at, end = [], 0, len(body)
    while at < end:
        stop = at
        while stop < end and body[stop] not in "([{,":
            stop += 1
        key.append(body[at:stop])                      # a path, or the variant word after a signature
        at = stop
        while at < end and body[at] in "([{":           # declared parameters, signature, requirement
            at = _past_group(body, at)
        if at >= end or body[at] == ",":                # the bindings begin (or the name ends): nothing more of the key
            break
    return ("".join(key) + part).strip() or text


def group(symbols, macho=False, cut=None):
    """{key: {"copies", "bytes", "largest", "names": up to two raw names (the largest copies)}} over [(name, bytes)]."""
    out = {}
    for name, size in symbols:
        row = out.setdefault(generic_key(name, macho, cut), {"copies": 0, "bytes": 0, "largest": 0, "names": []})
        row["copies"] += 1
        row["bytes"] += size
        row["largest"] = max(row["largest"], size)
        row["names"].append((size, name))
    for row in out.values():
        row["names"] = [n for _s, n in sorted(row["names"], key=lambda sn: (-sn[0], sn[1]))[:2]]
    return out


def unit_name(path):
    """The library's unit: "front" for libmojolearn_core*, the unit of libmojolearn_unit_<unit>*, else the file name."""
    name = Path(path).name
    got = _LIBRARY.match(name)
    if got:
        return got.group(1) or "front"
    return name


def column_of(path):
    """The column of a split library by its file name (tools/ops/capi_split.py library_suffix): "host" for
    libmojolearn_unit_nnrt.dylib, "metal_identical" for libmojolearn_unit_nnrt_metal_identical.dylib; "" for a file
    that is not a split library."""
    got = _LIBRARY.match(Path(path).name)
    return (got.group(2) or "host") if got else ""


def nm_command(nm, path, platform=None):
    platform = sys.platform if platform is None else platform
    return [nm, "-n", str(path)] if platform == "darwin" else [nm, "-n", "-S", "--defined-only", str(path)]


def read_library(nm, path, cut=None):
    """One library: {"unit", "file", "symbols" (code symbols), "bytes", "groups": group(...), "error": "" or why}."""
    # a .dylib is Mach-O wherever it is read (its names carry the leading underscore); an object file is the host's
    macho = str(path).endswith(".dylib") or (str(path).endswith(".o") and sys.platform == "darwin")
    row = {"unit": unit_name(path), "file": Path(path).name, "symbols": 0, "bytes": 0, "groups": {}, "error": ""}
    try:
        run = subprocess.run(nm_command(nm, path), capture_output=True, text=True, errors="replace")
    except OSError as problem:
        row["error"] = "nm did not run: %s" % problem
        return row
    if run.returncode != 0:
        row["error"] = "nm rc %d: %s" % (run.returncode, run.stderr.strip()[-200:])
        return row
    symbols = code_symbols(parse_nm(run.stdout))
    row["symbols"], row["bytes"] = len(symbols), sum(size for _n, size in symbols)
    row["groups"] = group(symbols, macho, cut)
    return row


def libraries_of(paths, column="host"):
    """The libraries to read: each file given, and of each directory given the front and the unit libraries of
    `column` (module note ONE COLUMN AT A TIME; never the selector or the math helper, never another column's twin of
    a unit), sorted."""
    out = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            out += sorted(p for p in path.iterdir() if p.is_file() and column_of(p) == column)
        elif path.is_file():
            out.append(path)
    return out


def columns_in(paths):
    """The columns the directories among `paths` hold, sorted (host first)."""
    found = {column_of(p) for raw in paths if Path(raw).is_dir() for p in Path(raw).iterdir() if p.is_file()} - {""}
    return sorted(found, key=lambda c: (c != "host", c))


def shown(name):
    """A raw symbol name for summary.md: cut to NAME_SHOWN characters (a Mojo symbol runs to thousands) with its whole
    length, and the two characters that break a Markdown table cell or a code span replaced."""
    text = name if len(name) <= NAME_SHOWN else "%s ... (%d characters)" % (name[:NAME_SHOWN], len(name))
    return text.replace("|", "/").replace("`", "'")


# ---------------------------------------------------------------- the tables

def tables(rows, top):
    """(units.tsv, instantiations.tsv, across.tsv, summary.md) texts of the libraries read (`read_library` rows)."""
    units = ["unit\tfile\tcode_symbols\tcode_bytes\tkeys\tkeys_with_copies\tbytes_in_those\tshare\tnote"]
    inst = ["unit\tkey\tcopies\tbytes\tlargest\tshare_of_unit\tname_1\tname_2"]
    over = {}
    per_unit_top = {}
    for row in sorted(rows, key=lambda r: r["unit"]):
        copied = {k: g for k, g in row["groups"].items() if g["copies"] > 1}
        inside = sum(g["bytes"] for g in copied.values())
        note = row["error"] or ("no code symbol: nm showed none" if not row["symbols"] else "")
        units.append("%s\t%s\t%d\t%d\t%d\t%d\t%d\t%.3f\t%s" % (
            row["unit"], row["file"], row["symbols"], row["bytes"], len(row["groups"]), len(copied), inside,
            inside / row["bytes"] if row["bytes"] else 0.0, note))
        ranked = sorted(copied.items(), key=lambda kv: (-kv[1]["bytes"], -kv[1]["copies"], kv[0]))
        per_unit_top[row["unit"]] = ranked[:top]
        for key, g in ranked:
            inst.append("%s\t%s\t%d\t%d\t%d\t%.4f\t%s\t%s" % (
                row["unit"], key, g["copies"], g["bytes"], g["largest"], g["bytes"] / row["bytes"] if row["bytes"] else 0.0,
                g["names"][0], g["names"][1] if len(g["names"]) > 1 else ""))
        for key, g in row["groups"].items():
            entry = over.setdefault(key, {"units": [], "copies": 0, "bytes": 0})
            entry["units"].append(row["unit"])
            entry["copies"] += g["copies"]
            entry["bytes"] += g["bytes"]
    shared = sorted(((k, v) for k, v in over.items() if len(v["units"]) > 1),
                    key=lambda kv: (-kv[1]["bytes"], -len(kv[1]["units"]), kv[0]))
    across = ["key\tunits\tcopies\tbytes\tin_units"]
    across += ["%s\t%d\t%d\t%d\t%s" % (k, len(v["units"]), v["copies"], v["bytes"], ",".join(sorted(v["units"])))
               for k, v in shared]
    total = sum(r["bytes"] for r in rows)
    md = ["# Generic instantiation, from the built libraries", "",
          "Written by `tools/ops/instantiation_report.py`. Sizes are code bytes after optimisation; a copy that was "
          "inlined everywhere has no symbol and is not here. Read two raw names of a group before trusting its key: "
          "copies of one generic differ only after the signature, in a `,T=[typevalue<...>]` binding. The names here "
          "are cut to %d characters, with / for a vertical bar and ' for a backtick; instantiations.tsv holds them "
          "whole." % NAME_SHOWN, "",
          "- libraries read: %d; code bytes in all: %d" % (len(rows), total)]
    failed = [r for r in rows if r["error"] or not r["symbols"]]
    for r in failed:
        md.append("- NOT READ: %s (%s): %s" % (r["unit"], r["file"], r["error"] or "no code symbol"))
    md += ["", "## The same key in several libraries (top %d by bytes)" % top, "",
           "| key | libraries | copies | bytes |", "|---|---|---|---|"]
    md += ["| `%s` | %d | %d | %d |" % (shown(k), len(v["units"]), v["copies"], v["bytes"]) for k, v in shared[:top]]
    for unit in sorted(per_unit_top):
        if not per_unit_top[unit]:
            continue
        md += ["", "## %s: keys with more than one copy (top %d by bytes)" % (unit, top), "",
               "| key | copies | bytes | largest | two raw names |", "|---|---|---|---|---|"]
        md += ["| `%s` | %d | %d | %d | %s |" % (shown(k), g["copies"], g["bytes"], g["largest"],
                                                " <br> ".join(shown(n) for n in g["names"]))
               for k, g in per_unit_top[unit]]
    return "\n".join(units) + "\n", "\n".join(inst) + "\n", "\n".join(across) + "\n", "\n".join(md) + "\n"


def cmd_report(a):
    nm = a.nm or shutil.which("nm") or shutil.which("llvm-nm")
    if not nm:
        print("instantiation_report: no nm or llvm-nm on PATH (pass --nm)")
        return 2
    libs = libraries_of(a.libs, a.column)
    held = columns_in(a.libs)
    if not libs:
        print("instantiation_report: no library of column %s in %s (libmojolearn_core*, libmojolearn_unit_* .so/.dylib, "
              "or files)%s" % (a.column, ", ".join(a.libs),
                               "; the columns there: %s (pass --column)" % " ".join(held) if held else ""))
        return 2
    if held:
        others = [c for c in held if c != a.column]
        print("instantiation_report: column %s%s" % (a.column, "; not read, the other columns there: %s (one column "
                                                     "at a time: --column)" % " ".join(others) if others else ""))
    cut = re.compile(a.key_regex) if a.key_regex else None
    workers = max(1, min(a.workers or cores(), len(libs)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda p: read_library(nm, p, cut), libs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in zip(("units.tsv", "instantiations.tsv", "across.tsv", "summary.md"), tables(rows, a.top)):
        (out / name).write_text(text)
    read = [r for r in rows if not r["error"] and r["symbols"]]
    copied = sum(1 for r in read for g in r["groups"].values() if g["copies"] > 1)
    print("instantiation_report: %d of %d libraries read across %d workers; %d code symbols, %d code bytes; %d keys "
          "with more than one copy; tables in %s (units.tsv instantiations.tsv across.tsv summary.md)"
          % (len(read), len(rows), workers, sum(r["symbols"] for r in read), sum(r["bytes"] for r in read), copied, out))
    for r in rows:
        if r["error"] or not r["symbols"]:
            print("instantiation_report: NOT READ %s: %s" % (r["file"], r["error"] or "no code symbol"))
    if read and not copied:
        sample = [n for r in read for g in list(r["groups"].values())[:3] for n in g["names"]][:5]
        print("instantiation_report: no key has two copies: the names may carry their parameters another way. Five raw "
              "names: %s. Pass --key-regex." % " | ".join(sample))
    return 0 if read else 1


def interesting_help(text):
    """The option lines of a help text that name time, statistics, tracing, profiling, reports, sizes or emit forms."""
    return [line.rstrip() for line in text.splitlines() if line.lstrip().startswith("-") and _HELP_WORDS.search(line)]


def cmd_flags(a):
    base = ["mojo"] if shutil.which("mojo") else ["pixi", "run", "--manifest-path", str(REPO / "pixi.toml"), "mojo"]
    found = 0
    for args in (["build", "--help"], ["--help"]):
        try:
            run = subprocess.run(base + args, capture_output=True, text=True, errors="replace", cwd=str(REPO))
        except OSError as problem:
            print("instantiation_report: %s did not run: %s" % (" ".join(base + args), problem))
            return 2
        text = run.stdout + run.stderr
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / ("mojo-%s.txt" % "-".join(w.strip("-") for w in args))).write_text(text)
        lines = interesting_help(text)
        found += len(lines)
        print("instantiation_report: `%s` (rc %d): %d option lines naming time, statistics, tracing, profiling, "
              "reports, sizes or emit forms" % (" ".join(base + args), run.returncode, len(lines)))
        for line in lines:
            print("  " + line)
    print("instantiation_report: %s" % ("read the lines above: a timing or statistics option is the direct measurement"
                                        if found else "the compiler lists no such option: the symbol table is what there is"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="the copies and sizes of generics in built libraries")
    r.add_argument("--libs", action="append", required=True, help="a build directory or a library / object file (repeatable)")
    r.add_argument("--out", required=True)
    r.add_argument("--column", default="host", help="the column of a directory's libraries that is read: host (the "
                   "default: no target in the file name) or the name's suffix, e.g. metal_identical, sm_89_identical")
    r.add_argument("--top", type=int, default=40)
    r.add_argument("--workers", type=int, default=0, help="0: the cores this process may use")
    r.add_argument("--key-regex", default="", help="a regular expression whose first group (or match) is a symbol's key")
    r.add_argument("--nm", default="", help="the nm to run (default: nm, else llvm-nm)")
    f = sub.add_parser("flags", help="what `mojo build --help` offers for timing, statistics and emit forms")
    f.add_argument("--out", default="", help="also write the full help texts here")
    a = ap.parse_args(argv)
    return cmd_report(a) if a.cmd == "report" else cmd_flags(a)


if __name__ == "__main__":
    sys.exit(main())
