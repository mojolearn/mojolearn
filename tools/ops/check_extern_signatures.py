#!/usr/bin/env python3
"""One declaration per C symbol: every `external_call["name", R](args)` of a symbol agrees in the closure.

Why. One library holds ONE declaration of a C symbol. Two `external_call`s of the same symbol with different
return or argument types pass every front-end stage and fail at lowering, the last stage of the build ("existing
function with conflicting signature"): on 2026-12-08 that was 61 minutes into the C library's build, for `lseek`
declared one way in autograd/batch_source.mojo and another way by the standard library's FileHandle.seek. This check
reads the sources (no compiler) and reports every symbol whose call sites disagree, and every call of a symbol the
standard library also declares whose shape is not the one recorded here.

It is a reader, not a type checker: a call's shape is its return type and, per argument, the constructor that wraps
it (`Int32(fd)` is Int32; a bare name or literal is `?` and matches anything). A disagreement it reports is real or
one bare argument away from real; agreement it reports is as good as the wrappers written at the call sites.

Usage: python3 tools/ops/check_extern_signatures.py [--root DIR] [--all]
  default: the Mojo files outside bindings/, checks/, tests/ and .pixi/ (the C library's side);
  --all: every Mojo file. Exit 1 when a symbol disagrees.
Parallel plan: one unit per file across the cores this process may use; seconds in all.
"""
import argparse
import collections
import concurrent.futures
import os
import re
import sys
from pathlib import Path

CALL = re.compile(r'external_call\[\s*"(\w+)"\s*,\s*([^\]]*?)\s*(?:,\s*num_fixed_args\s*=\s*\d+\s*)?\]\s*\(')
WRAP = re.compile(r"^([A-Za-z_][\w.]*(?:\[[^\]]*\])?)\(")
# The standard library's own declarations that our code also calls, measured by building a two-call program against
# each candidate shape (2026-12-08, Mojo of the pinned environment): symbol -> (return, argument wrappers).
STD = {
    "lseek": ("Int64", ("Int64", "Int64", "Int64")),  # written (Int, Int64, Int) -> Int64
}
SKIP_TOPS = {"bindings", "checks", "tests", ".pixi", "build", "experiments", "node_modules", ".git"}


def split_args(text, start):
    """The top-level arguments of the call whose '(' is at start - 1."""
    depth = 0
    cur = ""
    parts = []
    i = start
    in_str = ""
    while i < len(text):
        ch = text[i]
        if in_str:
            cur += ch
            if ch == in_str and text[i - 1] != "\\":
                in_str = ""
        elif ch in "\"'":
            in_str = ch
            cur += ch
        elif ch in "([{":
            depth += 1
            cur += ch
        elif ch in ")]}":
            if depth == 0:
                break
            depth -= 1
            cur += ch
        elif ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
        i += 1
    if cur.strip():
        parts.append(cur.strip())
    return parts


def shapes_of(path):
    found = []
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return found
    if "external_call[" not in text:
        return found
    for m in CALL.finditer(text):
        line = text.count("\n", 0, m.start()) + 1
        # a call chosen by platform (`comptime if CompilationTarget.is_macos(): ... else: ...`) is one declaration
        # per image: the lines just above say so, and the site is left out
        before = text[max(0, m.start() - 400):m.start()].split("\n")[-5:]
        if any("CompilationTarget.is_" in b for b in before):
            continue
        args = []
        for a in split_args(text, m.end()):
            a = re.sub(r"^\w+\s*=\s*(?!=)", "", a)
            w = WRAP.match(a)
            args.append(kind_of(w.group(1)) if w else "?")
        variadic = "num_fixed_args" in m.group(0)
        found.append((m.group(1), kind_of(m.group(2).split(",")[0].strip()), tuple(args), variadic,
                      "%s:%d" % (path, line)))
    return found


SAME = {"c_int": "Int32", "c_uint": "UInt32", "c_long": "Int64", "c_ulong": "UInt64", "c_size_t": "UInt64",
        "c_ssize_t": "Int64", "c_char": "Int8", "c_float": "Float32", "c_double": "Float64", "UInt": "UInt64",
        "Int": "Int64", "NoneType": "None"}
SCALARS = {"Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Float32", "Float64", "Bool",
           "None"}


def kind_of(name):
    """A wrapper's machine kind: a scalar by its width (the C aliases and Int / UInt are 64-bit names here: the
    targets are 64-bit), PTR for a pointer type or alias, `?` for anything this reader cannot tell (a method call,
    a variable)."""
    base = name.split("[")[0]
    base = SAME.get(base, base)
    if base in SCALARS:
        return base
    if "Pointer" in base or base.startswith("_") and base[1:2].isupper() or base.endswith(("Bytes", "Ptr", "P")):
        return "PTR"
    return "?"


def agree(a, b, variadic=False):
    if variadic:  # the declared part is the fixed arguments; the rest follow C's promotions per call
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
    return len(a) == len(b) and all(x == y or "?" in (x, y) for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root).parts
        if rel and rel[0] in ({".pixi", ".git", "build", "node_modules"} if args.all else SKIP_TOPS):
            dirnames[:] = []
            continue
        files.extend(os.path.join(dirpath, f) for f in filenames if f.endswith(".mojo"))
    try:
        workers = len(os.sched_getaffinity(0))
    except AttributeError:
        workers = os.cpu_count() or 1
    by_symbol = collections.defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for found in pool.map(shapes_of, files, chunksize=64):
            for name, ret, shape, variadic, where in found:
                by_symbol[name].append((ret, shape, variadic, where))
    problems = []
    for name in sorted(by_symbol):
        sites = by_symbol[name]
        groups = []  # (ret, shape, [where])
        for ret, shape, variadic, where in sites:
            for g in groups:
                if (g[0] == ret or "?" in (g[0], ret)) and agree(g[1], shape, variadic):
                    g[2].append(where)
                    break
            else:
                groups.append((ret, shape, [where]))
        if len(groups) > 1:
            problems.append("%s: %d shapes\n%s" % (name, len(groups), "\n".join(
                "    -> %s (%s): %d site(s), first %s" % (g[0], ", ".join(g[1]), len(g[2]), g[2][0]) for g in groups)))
        if name in STD:
            ret, shape = STD[name]
            for g in groups:
                if g[0] != ret or not agree(g[1], shape):
                    problems.append("%s: the standard library declares -> %s (%s); %s has -> %s (%s)"
                                    % (name, ret, ", ".join(shape), g[2][0], g[0], ", ".join(g[1])))
    calls = sum(len(v) for v in by_symbol.values())
    for p in problems:
        print("EXTERN " + p)
    print("check_extern_signatures: %d files, %d symbols, %d call sites, %d problems"
          % (len(files), len(by_symbol), calls, len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
