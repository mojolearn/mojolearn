#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""ENTRY TABLE PUBLICATION AUDIT: one process-wide native table published by two images of the same column.

    python3 tools/entry_publish_audit.py [--commit <sha>] [--root DIR] [--workers N] [--list]

A native entry table (core/entry_table.mojo `entry_table_publish[NAME]`) is one process-wide slot per NAME. The first
publication fills it; a later one is accepted only when it carries the SAME publisher word and the same entry
pointers (a repeated module initialization of the same binary). Any other publisher is refused with "native entry
table: conflicting publication: NAME", and a refusal inside an image's module body aborts the process (2026-12-05,
the first Python test run: `_mojolearn_mixture_host` and `_mojolearn_mixture_infer_host` both published the
GaussianMixture member table for (identical, CPU); every process that loaded both died; fix 27e59a3845).

THE RULE. An IMAGE is a binding root `bindings/_mojolearn_<name>.mojo`; a HOST image's name ends in `_host` (CPU
column, vendor word 0), any other is a DEVICE image (one vendor per installation). Two images of the same column can
be loaded in one process. A DIRECT PUBLISHER is a function whose body calls `entry_table_publish[`; the TABLE of a
call to it is the direct publisher plus the bracketed compile-time arguments of the call (`linear_table_publish
[LINEAR_TABLE_X_LINEAR]`). Every function of an image file is a root; calls are resolved by name through each file's
own defs and its `from m import` lines and followed only into functions that reach a direct publisher. The audit fails
on every table reached by two images of the same column unless both reach it from the SAME call site and both are
members of the same merged binary (bindings/merged_groups.json: then the publisher word and the entries are the same
bytes and the second publication returns). Fix: one owner publishes; every other image reads the table (or holds
its own entries through its route) and publishes nothing, as 27e59a3845 did. A proven false alarm (a runtime branch
that keeps two images apart, a table keyed by an argument the static walk cannot see) gets one line in
tools/entry_publish_allow.txt: `<table>  # <reason>`; allow lines that match nothing are printed as STALE.

`--list` prints every table with its publishing images (the evidence a review reads). Every tracked .mojo file (git
ls-files, or the blobs of --commit) is parsed, split across os.cpu_count() worker processes; the walk is a graph
search. tools/prebuild_check.py runs it in its `audits` part (lane PYFIX-E, 2026-12-05).
"""
import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOW = "tools/entry_publish_allow.txt"
GROUPS = "bindings/merged_groups.json"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mojo_lastuse_audit as lu  # noqa: E402  (statements, functions, read_files, _module_file, _chunks, _IMPORT)

_IMAGE = re.compile(r"^bindings/(_mojolearn_\w+)\.mojo$")
_CALL = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*(\[[^\[\]]*\])?\s*\(")
_DIRECT = re.compile(r"(?<![\w.])entry_table_publish\s*\[")
_SIG = re.compile(r"^\s*def\s+\w+\s*\[")
#: a named constant among a call's arguments: a table selector when no compile-time argument names the table
#: (`parallel_table_publish(PARALLEL_TABLE_BASE, ...)`); the tier word and the publisher's API objects are not
_CONST = re.compile(r"(?<![\w.])([A-Z][A-Z0-9_]{2,})(?![\w])")
_NOT_SELECTORS = {"GLOBAL_NUMERIC_MODE", "COMPILED_VENDOR", "NUMERIC_IDENTICAL", "NUMERIC_FAST"}
_LOCAL = re.compile(r"^\s*var\s+(\w+)\s*(?::[^=]*)?=(?!=)(.*)$")


def _consts(text):
    """The named constants of TEXT that may select a table (not the tier word, not a publisher's API object)."""
    return [t for t in _CONST.findall(text) if t not in _NOT_SELECTORS and not t.endswith("_API")]
_KEYWORDS = {"if", "elif", "while", "for", "return", "raise", "not", "and", "or", "in", "is", "def", "print", "with",
             "assert", "comptime", "var", "Int", "Float32", "Float64", "String", "List", "Bool", "UInt", "range",
             "len", "min", "max", "abs", "Error", "Span", "entry_table_publish"}


def parse_file(path, text):
    """{'imports': {name: module path}, 'defs': {name: {'line', 'direct', 'params', 'calls': [(callee, args,
    consts, line)]}}}: `params` are the def's compile-time parameter names (`def f[a: T, b: Int](...)`), `args` a
    call's bracketed compile-time arguments, `consts` the named constants among its run-time arguments."""
    imports = {}
    for m in lu._IMPORT.finditer(text):
        target = lu._module_file(path, m.group(1))
        for name in re.findall(r"\w+", re.sub(r"\bas\s+\w+", "", m.group(2))):
            imports[name] = target
    if "def " not in text:
        return {"imports": imports, "defs": {}}
    lines = text.splitlines()
    stmts = lu.statements(lines)
    funcs = lu.functions(lines)
    defs = {}
    for fname, a, b in funcs:
        inner = [(x, y) for (_, x, y) in funcs if a < x < b]
        body = [(i, s) for (i, _, s) in stmts if a < i < b and not any(x <= i < y for x, y in inner)]
        calls, direct, local = [], False, {}
        for i, s in body:
            if _DIRECT.search(s):
                direct = True
            a_m = _LOCAL.match(s)
            if a_m:  # `var key = IvfEntryKey(mode, 0, IVF_IMAGE_FULL)`: the key's constants travel with `key`
                local.setdefault(a_m.group(1), _consts(a_m.group(2)))
            for m in _CALL.finditer(s):
                name = m.group(1)
                if name not in _KEYWORDS and name != fname:
                    paren = s[m.end() - 1:lu._close(s, m.end() - 1)]
                    consts = _consts(paren)
                    for word in re.findall(r"(?<![\w.])([a-z_]\w*)(?![\w(\[.])", paren):
                        consts += local.get(word, [])
                    calls.append((name, re.sub(r"\s+", "", m.group(2) or ""), ",".join(consts), i + 1))
        params = set()
        if _SIG.match(lines[a]):
            head = " ".join(lines[a:min(b, a + 12)])
            k = head.index("[")
            inside = head[k + 1:lu._close(head, k) - 1]
            params = set(re.findall(r"(?:^|,)\s*(\w+)\s*:", inside))
        d = defs.setdefault(fname, {"line": a + 1, "direct": False, "params": set(), "calls": []})
        d["params"] |= params
        d["direct"] = d["direct"] or direct
        d["calls"] += calls
    return {"imports": imports, "defs": defs}


def _parse_many(items):
    return [(path, parse_file(path, text)) for path, text in items]


def resolve(path, name, parsed):
    """(path, name) of the def NAME called in PATH: its own def, else the module it imports NAME from."""
    here = parsed.get(path)
    if here is None:
        return None
    if name in here["defs"]:
        return (path, name)
    target = here["imports"].get(name)
    if target is None:
        return None
    for cand in (target, (Path(path).parent / target).as_posix()):
        mod = parsed.get(cand)
        if mod is not None and name in mod["defs"]:
            return (cand, name)
    return None


def merged_groups(text):
    """{image module name: (column, group stem)} of bindings/merged_groups.json's text (column 'host' or 'device';
    the device column reads the identical directory, whose groups the fast one repeats)."""
    out = {}
    try:
        dirs = json.loads(text)["dirs"]
    except (ValueError, KeyError, TypeError):
        return out
    for dname, column in (("host", "host"), ("identical", "device")):
        for stem, members in (dirs.get(dname) or {}).get("groups", {}).items():
            for member in members:
                out.setdefault(member, (column, stem))
    return out


def tables(files, workers=None):
    """{(column, table): {image: set of call sites 'path:line'}} over FILES [(path, text)]."""
    workers = max(1, workers or os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        parsed = dict(r for part in pool.map(_parse_many, lu._chunks(files, workers)) for r in part)
    edges = {}
    for path, mod in parsed.items():
        for fname, d in mod["defs"].items():
            out = []
            for callee, args, consts, line in d["calls"]:
                r = resolve(path, callee, parsed)
                if r is not None and r != (path, fname):
                    out.append((r, args, consts, line))
            edges[(path, fname)] = out
    reach = {k for k in edges if parsed[k[0]]["defs"][k[1]]["direct"]}
    while True:  # the functions that reach a direct publisher
        more = {k for k, out in edges.items() if k not in reach and any(c in reach for c, _, _, _ in out)}
        if not more:
            break
        reach |= more
    found = {}
    for path in sorted(parsed):
        m = _IMAGE.match(path)
        if not m:
            continue
        image = m.group(1)
        column = "host" if image.endswith("_host") else "device"
        # state: (function, table key so far, its kind, the image's own call site). The key is the deepest call on
        # the path whose compile-time arguments name none of its caller's compile-time parameters
        # (`member_table[MEMBER_FAMILY_MIXTURE, 1]`, not the generic `_member_slot[ic, publish]` below it): that call
        # decides the slot name. A call with no compile-time arguments but named constants among its run-time ones
        # (`parallel_table_publish(PARALLEL_TABLE_BASE, ...)`) keys the table only until a compile-time key is
        # found. The site is the image file's own call that starts the path (where its publisher word is chosen).
        stack = [((path, f), None, "", None) for f in parsed[path]["defs"] if (path, f) in reach]
        seen = set(stack)
        while stack:
            cur, key, kind, site = stack.pop()
            params = parsed[cur[0]]["defs"][cur[1]]["params"]
            for callee, args, consts, line in edges.get(cur, ()):
                if callee not in reach:
                    continue
                nkey, nkind = key, kind
                names = set(re.findall(r"[A-Za-z_]\w*", args))
                # a string argument is blanked by the statement reader (`forest_entry_publish["..."]`): it names an
                # owner slot, not the table, so the named constants decide (FOREST_TABLE_RF / FOREST_TABLE_ET)
                if names and not (names & params):
                    nkey, nkind = f"{callee[1]}{args}({consts}) ({callee[0]})", "b"
                elif consts and not kind:
                    nkey, nkind = f"{callee[1]}({consts}) ({callee[0]})", "p"
                nsite = site or f"{cur[0]}:{line}"
                if parsed[callee[0]]["defs"][callee[1]]["direct"]:
                    table = nkey or f"{callee[1]} ({callee[0]})"
                    found.setdefault((column, table), {}).setdefault(image, set()).add(nsite)
                state = (callee, nkey, nkind, nsite)
                if state not in seen:
                    seen.add(state)
                    stack.append(state)
    return found


def conflicts(found, groups):
    """[(column, table, {image: sites})] of the tables two images of one column publish from different call sites
    or from different merged binaries."""
    bad = []
    for (column, table), images in sorted(found.items()):
        names = sorted(images)
        clash = False
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                same_binary = groups.get(a) is not None and groups.get(a) == groups.get(b)
                if not (same_binary and images[a] == images[b]):
                    clash = True
        if clash:
            bad.append((column, table, images))
    return bad


def load_allow(text):
    allow, errors = {}, []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, reason = line.partition("#")
        if not key.strip() or not reason.strip():
            errors.append(f"{ALLOW}:{n}: want '<column> <table>  # <reason>'")
            continue
        allow[key.strip()] = reason.strip()
    return allow, errors


def _read(root, commit, rel):
    if commit is None:
        p = Path(root) / rel
        return p.read_text() if p.is_file() else ""
    r = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=str(root), capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def audit(root=ROOT, commit=None, workers=None, listing=False, out=print):
    files = lu.read_files(root, commit)
    groups = merged_groups(_read(root, commit, GROUPS))
    allow, errors = load_allow(_read(root, commit, ALLOW))
    found = tables(files, workers)
    if listing:
        for (column, table), images in sorted(found.items()):
            out(f"PUBLISH TABLE {column} {table}: " + "; ".join(
                f"{img} [{', '.join(sorted(images[img]))}]" for img in sorted(images)))
    bad = conflicts(found, groups)
    used, failing = set(), []
    for column, table, images in bad:
        key = f"{column} {table}"
        if key in allow:
            used.add(key)
        else:
            failing.append((column, table, images))
    for e in errors:
        out(f"PUBLISH FAIL {e}")
    for column, table, images in failing:
        out(f"PUBLISH FAIL {column} {table} is published by {len(images)} images: " + "; ".join(
            f"{img} ({groups.get(img, ('-', 'own binary'))[1]}) from {', '.join(sorted(images[img]))}"
            for img in sorted(images)) + "; one image owns the table, the others publish nothing")
    stale = sorted(set(allow) - used)
    for key in stale:
        out(f"PUBLISH STALE allow line matches nothing: {key}")
    nbad = len(failing) + len(errors)
    out(f"PUBLISH {'FAIL' if nbad else 'PASS'} {len(files)} .mojo files, {len(found)} table(s), {len(bad)} published "
        f"by two images, {len(failing)} unfixed, {len(bad) - len(failing)} allow-listed, {len(stale)} stale allow "
        f"line(s)")
    return 1 if nbad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--list", action="store_true", help="print every table and the images that publish it")
    a = ap.parse_args()
    return audit(Path(a.root), a.commit, a.workers, a.list)


if __name__ == "__main__":
    sys.exit(main())
