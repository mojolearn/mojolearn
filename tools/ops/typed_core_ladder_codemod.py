#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Replace a door's hand-written error-class ladder by the one ladder (bindings/py_error_raise.mojo, B3; lane
typed-core-L6, 2026-12-04).

    python3 tools/ops/typed_core_ladder_codemod.py FILE...          rewrite
    python3 tools/ops/typed_core_ladder_codemod.py --dry FILE...    print what each ladder becomes

A ladder is the run of rungs that ends in `return raise_python_exception(error_without_class(E, "ValueError"),
ExceptionType.ValueError)`. Each rung is `if String(E).startswith("<Class>:")` (or `if message.startswith(...)`)
followed by its `return raise_python_exception(error_without_class(E, "<Class>"), ...)`, or the pending-exception rung
`if String(E) == PYTHON_ERROR_PENDING: return optimizer_python_error(E)`. Rungs whose class the shared ladder knows
become bits; any other rung (ZeroDivisionError, InterruptedError, ...) is kept, in its order, before the shared call.
The prefixes are disjoint and the pending text starts with none of them, so the order of the tests never decides a
class: the raised class and the words are those of the old ladder. A ladder with a rung of another shape is left
unchanged and named (exit 1). Files are independent units: one worker per file.
"""
import os
import re
import sys
from multiprocessing import Pool

SHARED = {"TypeError": "ERR_TYPE", "AttributeError": "ERR_ATTRIBUTE", "ImportError": "ERR_IMPORT",
          "RuntimeError": "ERR_RUNTIME", "NotImplementedError": "ERR_NOT_IMPLEMENTED", "IndexError": "ERR_INDEX",
          "KeyError": "ERR_KEY"}
TEST = re.compile(r'^(\s*)if (?:String\((\w+)\)|message)\.startswith\("(\w+):"\):\s*$')
PEND = re.compile(r'^(\s*)if String\((\w+)\) == PYTHON_ERROR_PENDING:\s*$')
LAST = re.compile(r'^(\s*)return raise_python_exception\(error_without_class\((\w+), "ValueError"\), ExceptionType\.ValueError\)\s*$')


def rewrite(path, dry):
    lines = open(path).read().split("\n")
    out, i, changed, notes = [], 0, 0, []
    while i < len(lines):
        m = LAST.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        indent, err = m.group(1), m.group(2)
        # Walk back over the rungs already copied to `out`.
        j = len(out)
        rungs = []
        while j >= 2:
            # a rung is its test line and its return, which may span two lines (ExceptionType on the next one)
            if out[j - 1].strip().startswith("return"):
                ret = j - 1
            elif j >= 3 and out[j - 2].strip().startswith("return") and out[j - 2].rstrip().endswith(","):
                ret = j - 2
            else:
                break
            head = out[ret - 1]
            t, p = TEST.match(head), PEND.match(head)
            if t and t.group(1) == indent and f'"{t.group(3)}"' in " ".join(out[ret:j]):
                rungs.insert(0, ("class", t.group(3), out[ret - 1:j]))
            elif p and p.group(1) == indent and "optimizer_python_error" in out[ret]:
                rungs.insert(0, ("pending", None, out[ret - 1:j]))
            else:
                break
            j = ret - 1
        if not rungs:
            out.append(lines[i])
            i += 1
            continue
        bits, kept = [], []
        for kind, cls, text in rungs:
            if kind == "pending":
                bits.append("ERR_PENDING")
            elif cls in SHARED:
                bits.append(SHARED[cls])
            else:
                kept.extend(text)
        del out[j:]
        out.extend(kept)
        out.append(f"{indent}return native_error_raise({err}, {' | '.join(bits) if bits else '0'})")
        notes.append(f"{path}:{i + 1}: classes {'|'.join(bits)}; kept {[c for k, c, _ in rungs if k == 'class' and c not in SHARED]}")
        changed += 1
        i += 1
    if changed and not dry:
        text = "\n".join(out)
        used = sorted({b for b in re.findall(r"\bERR_[A-Z_]+\b", text)})
        imp = "from bindings.py_error_raise import native_error_raise" + (", " + ", ".join(used) if used else "") + "\n"
        if "from bindings.py_error_raise import" not in text:
            # after the first `from std.python.bindings import` line (every ladder file has one)
            text = re.sub(r"(^from std\.python\.bindings import[^\n]*\n)", lambda m: m.group(1) + imp, text, count=1, flags=re.M)
        open(path, "w").write(text)
    return path, changed, notes


def main(argv):
    dry = "--dry" in argv
    files = [a for a in argv if a != "--dry"]
    with Pool(max(1, min(len(files), os.cpu_count() or 1))) as pool:
        results = pool.starmap(rewrite, [(f, dry) for f in files])
    bad = 0
    for path, changed, notes in results:
        for n in notes:
            print(n)
        if not changed:
            print(f"{path}: no ladder converted")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
