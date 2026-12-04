#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""HOST GUARD AUDIT: a device launch the host column compiles.

    python3 tools/host_launch_audit.py [--commit <sha>] [--root DIR] [--workers N]

The host column is built with `-D MOJOLEARN_COLUMN_CPU` and has no GPU target, so a GPU kernel instantiated in it
stops the build ("target 'unknown' is not supported", 2026-12-03/04: the mamba host rounds 2 and 3, the bayes and
survival native checks). Only a `comptime` branch keeps code out of a build: a runtime `if device:`, an `elif` of a
runtime chain, or an early `return` after `comptime if HOST_COLUMN:` leaves the code after it compiled (gemm/
neural_dispatch.mojo before 4afe12bc6c; bayes/checks/sampler_checks.mojo run_case before f90f57dd63).

THE RULE. A HOST GUARD is a comptime name defined as `is_defined["MOJOLEARN_COLUMN_CPU"]()` (HOST_COLUMN,
CPU_COLUMN_BUILD, PG_COLUMN_CPU, ...; aliases of one count) or that expression itself; a DEVICE-ONLY SWITCH is a
comptime name false on the host column (`... and not is_defined["MOJOLEARN_COLUMN_CPU"]()`, IDN_M1_PERSISTENT_SCAN).
A statement is OFF THE HOST COLUMN when an enclosing block is a comptime branch the host column does not provably
take: `comptime if not G`, `comptime if <device-only switch>`, an `elif`/`else` after `comptime if G`, or a
parametric branch (`comptime if E.IS_DEVICE`, decided per instantiation). The body of `comptime if G`, and the
`else` of a chain whose every earlier branch excludes the host column, are host code. A runtime `if`/`elif`/`else`
is never a guard, and code after an early `return` is still compiled.
A LAUNCH is a statement with `enqueue_function` (every variant), `compile_function`, or a kernel alias
(`comptime k = name_kernel[...]`). A DEVICE FUNCTION has a launch, or a call of a device function, outside its
off-host blocks; calls are resolved by name through the file's own defs and its `from m import` lines, to a
fixpoint (`run_device` of every family is one; methods and unresolved names are not followed).
A HOST ROOT is a function that names a host guard (it is written for both columns, so the host column compiles
it) or any function of a host binding (`bindings/_mojolearn_*_host.mojo`). The audit fails on every launch and
every device-function call of a host root outside its off-host blocks, printing the call chain to the launch.
Fix: put the launch (or the device call) in the `else` of `comptime if HOST_COLUMN`, or move the device body into
its own function called only there. A proven false alarm gets one line in tools/host_launch_allow.txt:
`<path>:<function>  # <reason>`; allow lines that match nothing are printed as STALE.

Every tracked .mojo file (git ls-files, or the blobs of --commit) is parsed, split across os.cpu_count() worker
processes; the device-function fixpoint is a graph walk. tools/prebuild_check.py runs it in its `audits` part.
"""
import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOW = "tools/host_launch_allow.txt"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mojo_lastuse_audit as lu  # noqa: E402  (statements, functions, read_files, _module_file)

_INLINE = "__HOST_GUARD__"
_LAUNCH = re.compile(r"\b(?:enqueue_function\w*|compile_function\w*)\b|^\s*comptime\s+\w+\s*=\s*\w*_kernel\b")
_CALL = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*(?:\[[^\[\]]*\])?\s*\(")
_HEADER = re.compile(r"^\s*(comptime\s+if|if|elif|else|for|while|with|try|except|finally)\b(.*?):\s*$")
_HOST_BINDING = re.compile(r"^bindings/_mojolearn_\w*_host\.mojo$")
_KEYWORDS = {"if", "elif", "while", "for", "return", "raise", "not", "and", "or", "in", "is", "def", "print", "with",
             "assert", "comptime", "var", "Int", "Float32", "Float64", "String", "List", "Bool", "UInt", "range",
             "len", "min", "max", "abs", "Error", "Span"}


_COMPTIME_DEF = re.compile(r"^comptime\s+(\w+)\s*(?::[^=]*)?=\s*(.+?)\s*$")


def _top(cond, word):
    """COND split at its top-level ` WORD ` (brackets balanced), each part stripped of enclosing parentheses."""
    cond = cond.strip()
    while cond.startswith("(") and cond.endswith(")") and lu._close(cond, 0) == len(cond):
        cond = cond[1:-1].strip()
    parts, depth, cur, k = [], 0, "", 0
    sep = " " + word + " "
    while k < len(cond):
        c = cond[k]
        depth += (c in "([") - (c in ")]")
        if depth == 0 and cond.startswith(sep, k):
            parts.append(cur)
            cur, k = "", k + len(sep)
            continue
        cur += c
        k += 1
    parts.append(cur)
    out = []
    for p in parts:
        p = p.strip()
        while p.startswith("(") and p.endswith(")") and lu._close(p, 0) == len(p):
            p = p[1:-1].strip()
        out.append(p)
    return out


def positive(cond, g):
    """Whether the branch `comptime if COND` is taken on the host column: COND is a host guard, `not` of a
    device-only switch, or an `or` with one of those (G: {'pos': host guards, 'excl': device-only switches})."""
    ors = _top(cond, "or")
    if len(ors) > 1:
        return any(positive(p, g) for p in ors)
    if len(_top(cond, "and")) > 1:
        return False
    c = ors[0]
    m = re.fullmatch(r"not\s+(\w+)", c)
    return c in g["pos"] or c == _INLINE or bool(m and m.group(1) in g["excl"])


def excludes(cond, g):
    """Whether the branch `comptime if COND` is never taken on the host column: `not G`, a device-only switch (a
    comptime name defined that way: `... and not is_defined["MOJOLEARN_COLUMN_CPU"]()`), or an `and` with one."""
    ands = _top(cond, "and")
    if len(ands) > 1:
        return any(excludes(p, g) for p in ands)
    ors = _top(cond, "or")
    if len(ors) > 1:
        return all(excludes(p, g) for p in ors)
    c = ands[0]
    m = re.fullmatch(r"not\s+(\w+)", c)
    return c in g["excl"] or bool(m and (m.group(1) in g["pos"] or m.group(1) == _INLINE))


def _comptime_defs(items):
    out = []
    for path, text in items:
        if "comptime" not in text:
            continue
        for (_, _, s) in lu.statements(_prep(text).splitlines()):
            m = _COMPTIME_DEF.match(s)
            if m:
                out.append((m.group(1), m.group(2)))
    return out


def guard_names(defs):
    """{'pos', 'excl'}: the comptime names true on the host column only (`is_defined["MOJOLEARN_COLUMN_CPU"]()` and
    its aliases) and the device-only switches (false on the host column), to a fixpoint over DEFS [(name, rhs)]."""
    g = {"pos": set(), "excl": set()}
    while True:
        grew = False
        for name, rhs in defs:
            for key, test in (("pos", positive), ("excl", excludes)):
                if name not in g[key] and test(rhs, g):
                    g[key].add(name)
                    grew = True
        if not grew:
            return {"pos": frozenset(g["pos"]), "excl": frozenset(g["excl"])}


def _prep(text):
    """TEXT with the inline guard expression replaced by one token (statements() blanks string literals)."""
    return re.sub(r'is_defined\[\s*"MOJOLEARN_COLUMN_CPU"\s*\]\(\)', _INLINE, text)


def parse_file(path, text, guards):
    """{'imports': {name: module path}, 'defs': {name: {...}}} of one file. Each def: line, root (names a host guard
    or sits in a host binding), launches [(line, statement)] and calls {callee: first line} not off the host column."""
    text = _prep(text)
    lines = text.splitlines()
    imports = {}
    for m in lu._IMPORT.finditer(text):
        target = lu._module_file(path, m.group(1))
        for name in re.findall(r"\w+", re.sub(r"\bas\s+\w+", "", m.group(2))):
            imports[name] = target
    if "def " not in text:
        return {"imports": imports, "defs": {}}
    stmts = lu.statements(lines)
    funcs = lu.functions(lines)
    host_file = bool(_HOST_BINDING.match(path))
    guard_rx = re.compile(r"(?<![\w.])(?:" + "|".join(map(re.escape, sorted(guards["pos"] | {_INLINE}))) + r")\b")
    defs = {}
    for fname, a, b in funcs:
        # the innermost def owns a statement: a nested def's body is its own function
        inner = [(x, y) for (_, x, y) in funcs if a < x < b]
        body = [(i, s) for (i, _, s) in stmts if a < i < b and not any(x <= i < y for x, y in inner)]
        stack, chains = [], {}  # stack: (indent, off_host); chains: indent -> (comptime, host_taken)
        launches, calls, root = [], {}, host_file
        for i, s in body:
            ind = len(lines[i]) - len(lines[i].lstrip())
            while stack and stack[-1][0] >= ind:
                stack.pop()
            if guard_rx.search(s):
                root = True
            off = any(o for _, o in stack)
            hm = _HEADER.match(s)
            if hm:
                kw, cond = hm.group(1), hm.group(2)
                # a comptime branch is off the host column unless the host column provably takes it: a host
                # guard branch, or the `else` of a chain whose every earlier branch excludes the host column. A
                # parametric switch (`comptime if E.IS_DEVICE`) is decided per instantiation, so it counts as off.
                this_off = False
                if kw.startswith("comptime"):
                    pos = positive(cond, guards)
                    this_off = not pos
                    chains[ind] = (True, pos, excludes(cond, guards))
                elif kw == "if":
                    chains[ind] = (False, False, False)
                elif kw not in ("elif", "else"):
                    chains.pop(ind, None)
                else:
                    ct, any_pos, all_excl = chains.get(ind, (False, False, False))
                    if ct and kw == "elif":
                        pos = positive(cond, guards)
                        this_off = any_pos or not pos
                        chains[ind] = (True, any_pos or pos, all_excl and excludes(cond, guards))
                    elif ct:
                        this_off = any_pos or not all_excl
                stack.append((ind, this_off))
                if kw in ("if", "elif", "while", "for", "with") or kw.startswith("comptime"):
                    s = cond  # the condition is code of this level
                else:
                    continue
            else:
                chains.pop(ind, None)
            if off:
                continue
            if _LAUNCH.search(s):
                launches.append((i + 1, s.strip()[:160]))
            for m in _CALL.finditer(s):
                name = m.group(1)
                if name not in _KEYWORDS and name != fname:
                    calls.setdefault(name, i + 1)
        defs.setdefault(fname, {"line": a + 1, "root": root, "launches": launches, "calls": calls})
    return {"imports": imports, "defs": defs}


def _parse_many(items):
    return [(path, parse_file(path, text, guards)) for path, text, guards in items]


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


def audit_files(files, workers=None):
    """[finding] over FILES [(path, text)]: {path, line, function, root, statement}."""
    workers = max(1, workers or os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        defs = [d for part in pool.map(_comptime_defs, lu._chunks(files, workers)) for d in part]
        guards = guard_names(defs)
        items = [(p, t, guards) for p, t in files]
        parsed = dict(r for part in pool.map(_parse_many, lu._chunks(items, workers)) for r in part)
    edges = {}
    for path, mod in parsed.items():
        for fname, d in mod["defs"].items():
            edges[(path, fname)] = {}
            for callee, line in d["calls"].items():
                r = resolve(path, callee, parsed)
                if r is not None and r != (path, fname):
                    edges[(path, fname)].setdefault(r, line)
    why = {}  # device function -> its first launch, or the device function it calls
    for k in edges:
        la = parsed[k[0]]["defs"][k[1]]["launches"]
        if la:
            why[k] = f"line {la[0][0]}: {la[0][1][:90]}"
    while True:  # a device function: launches, or calls a device function, outside an off-host block
        more = {k: c for k, out in edges.items() if k not in why for c in out if c in why}
        if not more:
            break
        for k, c in more.items():
            why[k] = f"calls {c[1]} ({c[0]})"
    found = []
    for k in sorted(edges):
        d = parsed[k[0]]["defs"][k[1]]
        if not d["root"] or k not in why:
            continue
        for line, s in d["launches"]:
            found.append(dict(path=k[0], line=line, function=k[1], statement=s))
        for c, line in sorted(edges[k].items(), key=lambda x: x[1]):
            if c in why:
                chain, cur, seen = [], c, set()
                while cur in why and cur not in seen and len(chain) < 40:
                    seen.add(cur)
                    chain.append(cur[1])
                    nxt = re.match(r"calls (\w+) \((.*)\)$", why[cur])
                    if not nxt:
                        chain.append(why[cur])
                        break
                    cur = (nxt.group(2), nxt.group(1))
                found.append(dict(path=k[0], line=line, function=k[1], statement="calls " + " -> ".join(chain)))
    return found


def load_allow(text):
    allow, errors = {}, []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, reason = line.partition("#")
        parts = key.strip().split(":")
        if len(parts) != 2 or not reason.strip():
            errors.append(f"{ALLOW}:{n}: want '<path>:<function>  # <reason>'")
            continue
        allow[tuple(parts)] = reason.strip()
    return allow, errors


def audit(root=ROOT, commit=None, workers=None, out=print):
    files = lu.read_files(root, commit)
    if commit is None:
        p = Path(root) / ALLOW
        allow_text = p.read_text() if p.is_file() else ""
    else:
        r = subprocess.run(["git", "show", f"{commit}:{ALLOW}"], cwd=str(root), capture_output=True, text=True)
        allow_text = r.stdout if r.returncode == 0 else ""
    allow, errors = load_allow(allow_text)
    found = audit_files(files, workers)
    used, failing = set(), []
    for f in found:
        key = (f["path"], f["function"])
        if key in allow:
            used.add(key)
        else:
            failing.append(f)
    for e in errors:
        out(f"HOSTGUARD FAIL {e}")
    for f in failing:
        out(f"HOSTGUARD FAIL {f['path']}:{f['line']}: {f['function']} (names a host guard, so the host column "
            f"compiles it): {f['statement']}; put it in the else of `comptime if HOST_COLUMN`")
    stale = sorted(set(allow) - used)
    for key in stale:
        out(f"HOSTGUARD STALE allow line matches nothing: {':'.join(key)}")
    bad = len(failing) + len(errors)
    out(f"HOSTGUARD {'FAIL' if bad else 'PASS'} {len(files)} .mojo files, {len(found)} unguarded launch(es), "
        f"{len(failing)} unfixed, {len(found) - len(failing)} allow-listed, {len(stale)} stale allow line(s)")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit", default=None, help="scan this commit's blobs instead of the work tree")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--workers", type=int, default=None, help="default os.cpu_count()")
    a = ap.parse_args(argv)
    return audit(Path(a.root), a.commit, a.workers)


if __name__ == "__main__":
    sys.exit(main())
