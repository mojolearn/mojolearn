#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""B1 builtin types in the family doors (lane typed-core-L4, 2026-12-04; docs/plans/TYPED_CORE.md "The shared blocks").

    python3 tools/ops/typed_core_builtins_b1.py FILE...          # rewrite
    python3 tools/ops/typed_core_builtins_b1.py --check FILE...  # exit 1 when a file would change
    python3 tools/ops/typed_core_builtins_b1.py --extended FILE...  # also tuple, dict, type, bytes, bytearray
                                                                    # (once BuiltinTypes holds t_<name> for them)

Per function, a `var <name> = native_loaded_module("builtins")` line is
- deleted when nothing after it in the function names `<name>` (a lookup whose result was never read);
- replaced by `var bt = builtin_types()` when every later use is `<name>.int|float|bool|str|list` (each becomes
  `bt[].t_<attr>`: the same type object, held for the process by bindings/py_scalars.mojo);
- left alone otherwise (another builtins attribute, or `bt` already named in the function).
An inline `native_loaded_module("builtins").<int|float|bool|str|list>` becomes `builtin_types()[].t_<attr>`.
The import of `builtin_types` is added and the `native_loaded_module` import is dropped when the file no longer uses it.
No value changes: the objects compared or called are the same objects. COST: a slot fetch and a flag test in place of
the admitted-module lookup (one String-keyed find and the stamp), or nothing where the lookup was unused.
One worker per file across the host's cores.
"""
import argparse
import os
import re
import sys
from multiprocessing import Pool

TYPES = ("int", "float", "bool", "str", "list")
#: The further builtin types the family doors compare against or call (lane typed-core-L4 asked lane 8 for them in
#: bindings/py_scalars.mojo BuiltinTypes; in lane 4's files they are 108 of the 191 remaining builtins lookups).
EXTENDED = ("tuple", "dict", "type", "bytes", "bytearray")
ASSIGN = re.compile(r'^(\s*)var (\w+) = native_loaded_module\("builtins"\)\s*$')
DEF = re.compile(r'^(\s*)(def|fn) ')
LOADER_IMPORT = "from bindings.native_loaded_module_door import native_loaded_module\n"
IMPORT_LINE = "from bindings.py_scalars import builtin_types\n"


def indent(line):
    return len(line) - len(line.lstrip(" "))


def body_end(lines, i, ind):
    """Index after the last line of the function holding line i (its def indented less than `ind`)."""
    d = i - 1
    while d >= 0 and not (DEF.match(lines[d]) and indent(lines[d]) < ind):
        d -= 1
    dind = indent(lines[d]) if d >= 0 else -1
    j = i + 1
    while j < len(lines):
        s = lines[j].strip()
        if s and indent(lines[j]) <= dind:
            break
        j += 1
    return d, j


def rewrite(text, types=TYPES):
    inline = re.compile(r'native_loaded_module\("builtins"\)\.(' + "|".join(types) + r')\b')
    lines = text.splitlines(keepends=True)
    out = list(lines)
    drop = set()
    for i, line in enumerate(lines):
        m = ASSIGN.match(line)
        if not m:
            continue
        ind, name = len(m.group(1)), m.group(2)
        d, end = body_end(lines, i, ind)
        word = re.compile(r'(?<![\w.])' + re.escape(name) + r'\b')
        attr = re.compile(r'(?<![\w.])' + re.escape(name) + r'\.(' + "|".join(types) + r')\b')
        uses, typed = 0, 0
        for j in range(i + 1, end):
            code = "" if lines[j].lstrip().startswith("#") else lines[j]
            uses += len(word.findall(code))
            typed += len(attr.findall(code))
        if uses == 0:
            drop.add(i)
            continue
        if uses != typed:
            continue
        fbody = "".join(out[max(d, 0):end])
        if re.search(r'(?<![\w.])bt\b', fbody):
            continue
        out[i] = " " * ind + "var bt = builtin_types()\n"
        for j in range(i + 1, end):
            out[j] = attr.sub(lambda mm: "bt[].t_" + mm.group(1), out[j])
    out = [l for k, l in enumerate(out) if k not in drop]
    new = inline.sub(lambda mm: "builtin_types()[].t_" + mm.group(1), "".join(out))
    if new == text:
        return text
    if re.search(r'\bbuiltin_types\(\)', new) and not re.search(r'^from bindings\.py_scalars import[^\n]*\bbuiltin_types\b', new, re.M):
        if not re.search(r'^from bindings\.py_scalars import', new, re.M):
            ls = new.splitlines(keepends=True)
            at = next((k for k, l in enumerate(ls) if l.startswith("from std.python import")), None)
            if at is None:
                at = next(k for k, l in enumerate(ls) if l.startswith("from ")) - 1
            if "(" in ls[at] and ")" not in ls[at]:
                while ")" not in ls[at]:
                    at += 1
            ls.insert(at + 1, IMPORT_LINE)
            new = "".join(ls)
        else:
            new = re.sub(r'^(from bindings\.py_scalars import \(?\s*)', r'\1builtin_types, ', new, count=1, flags=re.M)
    code_only = "\n".join(l for l in new.splitlines() if not l.lstrip().startswith("#"))
    if LOADER_IMPORT in new and len(re.findall(r'(?<![\w.])native_loaded_module\b', code_only)) == 1:
        new = new.replace(LOADER_IMPORT, "", 1)
    return new


def one(job):
    path, types = job
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    new = rewrite(text, types)
    return path, new != text, new


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--extended", action="store_true")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    with Pool(os.cpu_count() or 1) as pool:
        types = TYPES + EXTENDED if a.extended else TYPES
        results = pool.map(one, [(f, types) for f in a.files], chunksize=4)
    changed = [p for p, c, _ in results if c]
    if a.check:
        for p in changed:
            print("would change", p)
        return 1 if changed else 0
    for p, c, new in results:
        if c:
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(new)
    print(f"changed {len(changed)} of {len(results)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
