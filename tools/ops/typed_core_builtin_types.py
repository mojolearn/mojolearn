#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""B1 builtin types in the doors (lane typed-core-L3, 2026-12-04; docs/plans/TYPED_CORE.md section 3, B1).

A door that reads `native_loaded_module("builtins")` only for the exact types `int`, `float`, `bool`, `str` and
`list` reads the same objects from `builtin_types()` (bindings/py_scalars.mojo): one slot fetch, no module admission.

    var b = native_loaded_module("builtins")     ->  var b = builtin_types()
    b.int / b.float / b.bool / b.str / b.list    ->  b[].t_int / ...
    native_loaded_module("builtins").str         ->  builtin_types()[].t_str      (inline uses)

A `var` is rewritten only when, inside its enclosing `def`, every use of its name is one of those five attributes and
every declaration of the name is that line (a bare use, another attribute such as `b.tuple`, or a second binding of
the name leaves the whole function unchanged). The objects are the same interpreter objects, so no value changes.
The import of `builtin_types` is added; the `native_loaded_module` import is dropped when nothing else uses it.

    python3 tools/ops/typed_core_builtin_types.py FILE...           rewrite
    python3 tools/ops/typed_core_builtin_types.py --check FILE...   exit 1 if a file would change

Files are independent units: one worker per file across the host's cores.
"""
import argparse
import os
import re
import sys
from multiprocessing import Pool

ALLOWED = {"int", "float", "bool", "str", "list"}
DECL = re.compile(r'^(\s*)var (\w+) = native_loaded_module\("builtins"\)\s*$')
INLINE = re.compile(r'native_loaded_module\("builtins"\)\.(int|float|bool|str|list)\b(?!\.)')
IMPORT_NLM = "from bindings.native_loaded_module_door import native_loaded_module\n"


def _indent(line):
    return len(line) - len(line.lstrip(" "))


def _code(line):
    s = line.strip()
    return bool(s) and not s.startswith("#")


def _def_range(lines, at):
    """(start, end) line indexes of the innermost `def` holding line `at`."""
    ind = _indent(lines[at])
    start = at
    while start > 0:
        start -= 1
        s = lines[start]
        if _code(s) and _indent(s) < ind and s.lstrip().startswith("def "):
            break
        if _code(s) and _indent(s) < ind:
            ind = _indent(s)
    dind = _indent(lines[start])
    end = start + 1
    while end < len(lines) and (not _code(lines[end]) or _indent(lines[end]) > dind):
        end += 1
    return start, end


def rewrite(text):
    lines = text.splitlines(keepends=True)
    done = set()
    for i, line in enumerate(lines):
        m = DECL.match(line)
        if not m or i in done:
            continue
        name = m.group(2)
        start, end = _def_range(lines, i)
        uses = re.compile(r"(?<![\w.])" + name + r"\b(\.\w+)?")
        decls, ok = [], True
        for j in range(start + 1, end):
            if not _code(lines[j]):
                continue
            dm = DECL.match(lines[j])
            if dm and dm.group(2) == name:
                decls.append(j)
                continue
            body = re.sub(r'"(?:[^"\\]|\\.)*"', '""', lines[j])
            for u in uses.finditer(body):
                attr = u.group(1)
                if attr is None or attr[1:] not in ALLOWED:
                    ok = False
        if not ok:
            done.update(decls)
            continue
        for j in decls:
            lines[j] = lines[j].replace('native_loaded_module("builtins")', "builtin_types()")
            done.add(j)
        for j in range(start + 1, end):
            if j in decls or not _code(lines[j]):
                continue
            lines[j] = re.sub(r"(?<![\w.])" + name + r"\.(int|float|bool|str|list)\b", name + r"[].t_\1", lines[j])
    out = "".join(lines)
    out = INLINE.sub(r"builtin_types()[].t_\1", out)
    if out == text:
        return text
    if "import builtin_types" not in out and not re.search(r"from bindings\.py_scalars import \([^)]*builtin_types", out):
        m = re.search(r"^from bindings\.py_scalars import ([^\n(]+)$", out, re.M)
        if m:
            out = out[:m.end()] + ", builtin_types" + out[m.end():]
        else:
            anchor = out.find(IMPORT_NLM)
            if anchor < 0:
                anchor = re.search(r"^from std\.python import [^\n]+\n", out, re.M).end()
            out = out[:anchor] + "from bindings.py_scalars import builtin_types\n" + out[anchor:]
    rest = out.replace(IMPORT_NLM, "")
    if IMPORT_NLM in out and not re.search(r"(?<![\w.])native_loaded_module\b", rest):
        out = rest
    return out


def _one(path):
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    new = rewrite(text)
    return path, new != text, new


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    with Pool(min(len(a.files), os.cpu_count() or 1)) as pool:
        results = pool.map(_one, a.files)
    changed = 0
    for path, diff, new in results:
        if not diff:
            continue
        changed += 1
        if a.check:
            print("would change", path)
        else:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(new)
    print(f"{changed} of {len(results)} files {'would change' if a.check else 'changed'}", file=sys.stderr)
    return 1 if a.check and changed else 0


if __name__ == "__main__":
    sys.exit(main())
