#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fold the per-entry trivia into bindings/py_entry_common.mojo (lane typed-core-L8, 2026-12-04; TYPED_CORE.md B5).

Reads every `bindings/_mojolearn*.mojo`, finds each top-level `def <name>() raises -> PythonObject:` whose body (after
docstrings, comments and the wording of a compile-time assert are dropped) is one of the trivia forms below, points its
registrations at the shared body and deletes the definition:

    return PythonObject(GLOBAL_NUMERIC_MODE | Int(GLOBAL_NUMERIC_MODE) | _DEVCTX_MODE)  -> entry_numeric_mode
    the same after `comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL`        -> entry_host_numeric_mode
    return PythonObject("cpu" | String("cpu"))                                       -> entry_host_vendor
    return PythonObject(String(COMPILED_VENDOR))                                     -> entry_vendor
    comptime assert TARGET_COLUMN == COLUMN_CPU; return column_name(TARGET_COLUMN)   -> entry_host_column
    return PythonObject(A or B ...) of module-level comptime flags                   -> entry_flag[A or B ...]

A definition referenced anywhere but its own registrations (any other file, or another line of its own file) is left
alone, and so is a body whose names do not come from the shared modules (checks.numerics, checks.vendor,
checks.kernel_matrix). Imported names left unused are removed. `--check` exits 1 when a file would change.
Every answer is the same value as before: the shared bodies are the same expressions.
"""
import argparse
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHARED = "bindings.py_entry_common"
SOURCES = {
    "GLOBAL_NUMERIC_MODE": "checks.numerics",
    "NUMERIC_IDENTICAL": "checks.numerics",
    "COMPILED_VENDOR": "checks.vendor",
    "TARGET_COLUMN": "checks.kernel_matrix",
    "COLUMN_CPU": "checks.kernel_matrix",
    "column_name": "checks.kernel_matrix",
}
DEF = re.compile(r"^def (\w+)\(\) raises -> PythonObject:\s*$")
FLAG_EXPR = re.compile(r"^[A-Z][A-Z0-9_]*(?: or [A-Z][A-Z0-9_]*)*$")


def strip_body(lines):
    text = "\n".join(lines)
    text = re.sub(r'"""[\s\S]*?"""', "", text)
    text = "\n".join(line.split("#", 1)[0] if '"' not in line else line for line in text.split("\n"))
    # the wording of a compile-time assert (one string, possibly parenthesized over lines) is not part of the answer
    text = re.sub(r"comptime assert ([^,\n]+),\s*\(\s*(?:\"[^\"\n]*\"\s*)+\)", r"comptime assert \1, MSG", text)
    text = re.sub(r"comptime assert ([^,\n]+),\s*(?:\"[^\"\n]*\"\s*)+", r"comptime assert \1, MSG\n", text)
    text = re.sub(r"return PythonObject\(\s*([\s\S]*?)\s*\)\s*$", lambda m: "return PythonObject(" + " ".join(m.group(1).split()) + ")", text.strip())
    return [line.strip() for line in text.split("\n") if line.strip()]


def imported_from(code, name):
    """The module `name` is imported from in this file (unaliased), or None."""
    for m in re.finditer(r"^from ([\w.]+) import (\([^)]*\)|[^\n]*)", code, re.M):
        names = [n.strip() for n in m.group(2).strip("()").replace("\n", " ").split(",")]
        if name in names:
            return m.group(1)
    return None


def alias_of_mode(code):
    m = re.search(r"^from checks\.numerics import [^\n]*\bGLOBAL_NUMERIC_MODE as (\w+)", code, re.M)
    return m.group(1) if m else None


def comptime_flags_ok(code, expr, flag_decls):
    for name in expr.split(" or "):
        if re.search(rf"^comptime {name}\b", code, re.M):
            continue
        if name in flag_decls and imported_from(code, name) is not None:
            continue
        return False
    return True


def classify(code, body, flag_decls):
    mode_alias = alias_of_mode(code)
    def from_shared(*names):
        return all(imported_from(code, n) == SOURCES[n] for n in names)
    mode_returns = {"return PythonObject(GLOBAL_NUMERIC_MODE)", "return PythonObject(Int(GLOBAL_NUMERIC_MODE))"}
    if len(body) == 1 and body[0] in mode_returns and from_shared("GLOBAL_NUMERIC_MODE"):
        return "entry_numeric_mode"
    if len(body) == 1 and mode_alias and body[0] in (f"return PythonObject({mode_alias})", f"return PythonObject(Int({mode_alias}))"):
        return "entry_numeric_mode"
    if (len(body) == 2 and body[0] == "comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, MSG"
            and body[1] in mode_returns and from_shared("GLOBAL_NUMERIC_MODE", "NUMERIC_IDENTICAL")):
        return "entry_host_numeric_mode"
    if body in (['return PythonObject("cpu")'], ['return PythonObject(String("cpu"))']):
        return "entry_host_vendor"
    if body == ["return PythonObject(String(COMPILED_VENDOR))"] and from_shared("COMPILED_VENDOR"):
        return "entry_vendor"
    if (body == ["comptime assert TARGET_COLUMN == COLUMN_CPU, MSG", "return PythonObject(column_name(TARGET_COLUMN))"]
            and from_shared("TARGET_COLUMN", "COLUMN_CPU", "column_name")):
        return "entry_host_column"
    if len(body) == 1:
        m = re.fullmatch(r"return PythonObject\((.*)\)", body[0])
        if m and FLAG_EXPR.match(m.group(1)) and comptime_flags_ok(code, m.group(1), flag_decls):
            return f"entry_flag[{m.group(1)}]"
    return None


def find_defs(lines):
    out = []
    i = 0
    while i < len(lines):
        m = DEF.match(lines[i])
        if not m:
            i += 1
            continue
        j = i + 1
        while j < len(lines) and (lines[j].startswith(" ") or lines[j].strip() == ""):
            j += 1
        while j > i + 1 and lines[j - 1].strip() == "":
            j -= 1
        start = i  # comments above a definition stay (inline TOMBSTONE markers are a permanent record)
        out.append((m.group(1), start, i, j))
        i = j
    return out


_REFS = {}
_ORIGINAL = {}  # repo path -> text before this run rewrote it (a twin rewritten earlier still counts as defining)


def load_refs(names):
    """One `git grep` for every candidate name: name -> files that mention it."""
    if not names:
        return
    args = ["git", "-C", ROOT, "grep", "-o", "-w", "-F"]
    for n in sorted(names):
        args += ["-e", n]
    out = subprocess.run(args + ["--", "*.mojo", "*.py", "*.sh", "*.json", "*.tsv", "*.md"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        f, _, n = line.rpartition(":")
        f = f.split(":", 1)[0]
        _REFS.setdefault(n, set()).add(f)


def repo_refs(name):
    return sorted(_REFS.get(name, ()))


def drop_unused_imports(text):
    code_lines = [l for l in text.split("\n") if not l.startswith("from ") and not l.lstrip().startswith("#")]
    body = "\n".join(code_lines)
    body = re.sub(r'"""[\s\S]*?"""', "", body)
    def used(n):
        return re.search(rf"\b{n}\b", body) is not None
    def fix(m):
        mod, names_text = m.group(1), m.group(2)
        if mod not in ("checks.numerics", "checks.vendor", "checks.kernel_matrix"):
            return m.group(0)
        paren = names_text.startswith("(")
        names = [n.strip() for n in names_text.strip("()").replace("\n", " ").split(",") if n.strip()]
        keep = [n for n in names if " as " in n or n not in SOURCES or used(n)]
        if keep == names:
            return m.group(0)
        if not keep:
            return "\x00"
        joined = ", ".join(keep)
        line = f"from {mod} import {joined}"
        if paren and len(line) > 120:
            return f"from {mod} import (\n    " + ",\n    ".join(keep) + ",\n)"
        return line
    text = re.sub(r"^from ([\w.]+) import (\([^)]*\)|[^\n]*)", fix, text, flags=re.M)
    return text.replace("\x00\n", "")


def add_shared_import(text, names):
    names = sorted(set(names), key=lambda n: ["entry_numeric_mode", "entry_host_numeric_mode", "entry_vendor",
                                               "entry_host_vendor", "entry_host_column", "entry_host_sabotage",
                                               "entry_flag"].index(n))
    m = re.search(rf"^from {re.escape(SHARED)} import ([^\n(]*)$", text, re.M)
    if m:
        have = [n.strip() for n in m.group(1).split(",")]
        merged = have + [n for n in names if n not in have]
        return text[:m.start()] + f"from {SHARED} import " + ", ".join(merged) + text[m.end():]
    line = f"from {SHARED} import " + ", ".join(names)
    m = re.search(r"^from std\.python\.bindings import [^\n(]*$", text, re.M) or re.search(r"^from std\.python import [^\n(]*$", text, re.M)
    if not m:
        m = re.search(r"^from [\w.]+ import [^\n(]*$", text, re.M)
    return text[:m.end()] + "\n" + line + text[m.end():]


def convert(path, flag_decls, report):
    text = open(path).read()
    lines = text.split("\n")
    defs = find_defs(lines)
    plan = []
    for name, start, i, j in defs:
        shared = classify(text, strip_body(lines[i + 1:j]), flag_decls)
        if shared is None:
            continue
        uses = [l for l in lines if re.search(rf"\b{name}\b", l)]
        regs = [l for l in uses if re.search(rf"def_function\[\s*{name}\s*\]", l)]
        if len(uses) != len(regs) + 1 or not regs:
            report.append(f"SKIP {os.path.basename(path)}:{name} (other uses in the file)")
            continue
        # a twin entry that defines its own function of the same name is not a user of this one
        others = [f for f in repo_refs(name) if os.path.join(ROOT, f) != path
                  and not re.search(rf"^def {name}\(", _ORIGINAL.get(f) or open(os.path.join(ROOT, f)).read(), re.M)]
        if others:
            report.append(f"SKIP {os.path.basename(path)}:{name} (used in {others[:2]})")
            continue
        plan.append((name, start, j, shared))
    if not plan:
        return None
    drop = set()
    for name, start, j, _ in plan:
        drop.update(range(start, j))
    new_lines = [l for k, l in enumerate(lines) if k not in drop]
    out = "\n".join(new_lines)
    for name, _, _, shared in plan:
        out = re.sub(rf"def_function\[\s*{name}\s*\]", f"def_function[{shared}]", out)
        report.append(f"{os.path.relpath(path, ROOT)}\t{name}\t{shared}")
    out = re.sub(r"\n{4,}", "\n\n\n", out)
    out = drop_unused_imports(out)
    out = add_shared_import(out, [s.split("[")[0] for _, _, _, s in plan])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--report")
    a = ap.parse_args()
    decls = subprocess.run(["git", "-C", ROOT, "grep", "-h", "-o", "-E", r"^comptime [A-Z][A-Z0-9_]*SABOTAGE[A-Z0-9_]*",
                            "--", "*.mojo"], capture_output=True, text=True).stdout
    flag_decls = {line.split()[1] for line in decls.splitlines()}
    report, changed = [], []
    entries = sorted(glob.glob(os.path.join(ROOT, "bindings/_mojolearn*.mojo")))
    for path in entries:
        _ORIGINAL[os.path.relpath(path, ROOT)] = open(path).read()
    load_refs({name for path in entries for name, _, _, _ in find_defs(open(path).read().split("\n"))})
    for path in entries:
        out = convert(path, flag_decls, report)
        if out is not None and out != open(path).read():
            changed.append(path)
            if not a.check:
                open(path, "w").write(out)
    if a.report:
        open(a.report, "w").write("\n".join(report) + "\n")
    print(f"files changed: {len(changed)}; registrations moved: {sum(1 for r in report if not r.startswith('SKIP'))}; "
          f"skipped: {sum(1 for r in report if r.startswith('SKIP'))}")
    return 1 if (a.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
