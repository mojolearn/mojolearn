#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Read the builtin types through B1 (bindings/py_scalars.mojo `builtin_types()`) where a function only reads
`int`, `float`, `bool`, `str` or `list` from `native_loaded_module("builtins")` (lane typed-core-L6, 2026-12-04).

    python3 tools/ops/typed_core_builtins_codemod.py [--dry] FILE...

Per top-level function: `var b = native_loaded_module("builtins")` whose every use is `b.<one of the five>` becomes
`var b = builtin_types()` and `b.<t>` becomes `b[].t_<t>`; an inline `native_loaded_module("builtins").<t>` becomes
`builtin_types()[].t_<t>`. The object read is the same type object (BuiltinTypes holds `builtins.<t>` for the
process), so every compare and call sees what it saw; the module lookup per call becomes one slot fetch and one flag
test. A function reading any other builtin (tuple, dict, len, ...) is left as it is. Files are independent units:
one worker per file.
"""
import os
import re
import sys
from multiprocessing import Pool

# The fields of bindings/py_scalars.mojo BuiltinTypes (typed-core-L8b widened it, 2026-12-04).
OK = ("int", "float", "bool", "str", "list", "tuple", "dict", "type", "bytes", "bytearray", "range", "complex",
      "memoryview", "slice")
TOP = re.compile(r"^(def |fn |struct |comptime |@)")


def rewrite(path, dry):
    lines = open(path).read().split("\n")
    starts = [i for i, l in enumerate(lines) if TOP.match(l)] + [len(lines)]
    out = lines[: starts[0]]
    sites = 0
    for a, b in zip(starts, starts[1:]):
        body = "\n".join(lines[a:b])
        for m in list(re.finditer(r'var (\w+) = native_loaded_module\("builtins"\)', body)):
            v = m.group(1)
            used = set(re.findall(r"\b%s\.(\w+)" % v, body))
            bare = len(re.findall(r"\b%s\b(?!\.)" % v, body)) - 1
            if used <= set(OK) and bare == 0 and len(re.findall(r'var %s = ' % v, body)) == 1:
                body = body.replace(m.group(0), f"var {v} = builtin_types()")
                body = re.sub(r"\b%s\.(%s)\b" % (v, "|".join(OK)), lambda x: f"{v}[].t_{x.group(1)}", body)
                sites += 1
        body, n = re.subn(r'native_loaded_module\("builtins"\)\.(%s)\b' % "|".join(OK),
                          lambda x: f"builtin_types()[].t_{x.group(1)}", body)
        sites += n
        out.extend(body.split("\n"))
    if not sites:
        return path, 0
    text = "\n".join(out)
    if not re.search(r"^from bindings\.py_scalars import[^\n]*\bbuiltin_types\b", text, re.M):
        if re.search(r"^from bindings\.py_scalars import ", text, re.M):
            text = re.sub(r"^(from bindings\.py_scalars import )", r"\1builtin_types, ", text, count=1, flags=re.M)
        else:
            text = re.sub(r"^(from std\.python import[^\n]*\n)", r"\1from bindings.py_scalars import builtin_types\n",
                          text, count=1, flags=re.M)
    # the loader import goes when nothing calls it any more
    calls = [l for l in text.split("\n") if "native_loaded_module" in l and not l.lstrip().startswith(("#", "from "))]
    if not calls:
        text = re.sub(r"^from bindings\.native_loaded_module_door import native_loaded_module\n", "", text, flags=re.M)
        text = re.sub(r"^(from bindings\.native_loaded_module_door import )native_loaded_module, ", r"\1", text, flags=re.M)
        text = re.sub(r"^(from bindings\.native_loaded_module_door import [^\n]*), native_loaded_module\b", r"\1", text,
                      flags=re.M)
    if not dry:
        open(path, "w").write(text)
    return path, sites


def main(argv):
    dry = "--dry" in argv
    files = [a for a in argv if a != "--dry"]
    with Pool(max(1, min(len(files), os.cpu_count() or 1))) as pool:
        results = pool.starmap(rewrite, [(f, dry) for f in files])
    total = 0
    for path, n in results:
        if n:
            print(f"{path}: {n} site(s)")
        total += n
    print(f"sites {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
