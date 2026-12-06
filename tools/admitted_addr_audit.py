#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""ADMITTED ADDRESS AUDIT: an admitted buffer whose `.addr` is its last named use, inside a call's arguments.

    python3 tools/admitted_addr_audit.py [--commit <sha>] [--root DIR] [--workers N]

`AdmittedBuf` (bindings/admitted_input_unpack.mojo) owns the Python array whose words sit at its `addr` (its `keep`
field). Mojo destroys a local at its LAST NAMED USE, so in `_copy_out(colid.addr, nodes, ...)` with no later use of
`colid` the array may be released before `_copy_out` reads the address (2026-12-05, the first Python test run:
RandomSurvivalForest fits wrote trees with children 0 and predict spun forever or read out of bounds;
bindings/survx_rsf_door.mojo `_rsf_fit`, fixed in 84d0a8e6cd by naming the five buffers after the copies). The
last-use audit (tools/mojo_lastuse_audit.py) follows `.unsafe_ptr()` and `*_address(` derivations; an address held
as a struct FIELD (`buf.addr`) is this audit's.

THE RULE. A local `x` made by a function that returns `AdmittedBuf` (or the constructor itself) is FLAGGED when a
statement passes `x.addr` inside a call's arguments and no later statement of the function names `x` (the same
statement after the field included). It is not flagged when its maker hands the array to a holder (a body that
passes `<buf>.keep` to a call, `py_call(job.keep, buf.keep)`, or that returns another such maker's buffer), or when
an earlier statement of the function handed `x.keep` to anything. The same holds for the address KEPT IN A LOCAL
(AUDIT-PYE, 2026-12-05: `var at = x.addr` and then `f(at)` after x's last named use reads the same freed array; the
first version passed it): a local assigned from an expression naming `x.addr` / `x.address` is flagged when a
statement after x's last named use names it. Fix: name the buffer after the call that reads it
(`_ = colid^` after the copy), or hand its `keep` to the operation's holder. A proven false alarm gets one line in
tools/admitted_addr_allow.txt: `<path>:<function>:<name>  # <reason>`; allow lines that match nothing are STALE.

Every tracked .mojo file (git ls-files, or the blobs of --commit) is read, split across os.cpu_count() worker
processes. tools/prebuild_check.py runs it in its `audits` part (lane PYFIX-E, 2026-12-05).
"""
import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOW = "tools/admitted_addr_allow.txt"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mojo_lastuse_audit as lu  # noqa: E402  (statements, functions, read_files, _chunks)

#: the owner struct the rule was written for; `owners` adds every struct of the tree that holds a Python object
#: beside an Int address field named `addr` or `address` (SeqIn, AdmittedX, CVec, _Vec, ...)
OWNERS = {"AdmittedBuf": ("addr", ("keep", "owner"))}
_STRUCT = re.compile(r"^struct (\w+)[^\n]*:\n((?:[ \t]+[^\n]*\n|\n)+?)(?=^\S|\Z)", re.M)
_SFIELD = re.compile(r"^\s{4}var (\w+):\s*([\w\[\], ]+)", re.M)
_MAKER = re.compile(r"def\s+(\w+)\s*(?:\[[^\]\n]*\])?\((?:[^()]|\([^()]*\))*\)\s*(?:raises\s*)?->\s*(\w+)")
_VAR = re.compile(r"^\s*var\s+(\w+)\s*(?::\s*(\w+))?\s*=\s*(\w+)\s*[\[(]")
_HELD = re.compile(r"^\s*var\s+(\w+)\s*(?::\s*[\w\[\], ]+)?\s*=(?!=)(.*)$")
_FIELD = re.compile(r"(?<![\w.])([a-z_]\w*)\.(addr|address)\b(?!\s*\()")


def _addr_rhs(rhs, x, field):
    """RHS is the address itself: the bare field, an offset of it, or a pointer / Int built around it."""
    return re.fullmatch(r"\s*(?:(?:Int|UInt|[A-Z]\w*P|MutPointer\[[^\]]*\]|UnsafePointer\[[^\]]*\])\(\s*"
                        r"(?:unsafe_from_address\s*=\s*)?)?" + re.escape(x) + r"\." + field
                        + r"\s*(?:[+-][^=<>!()]*)?\)?\s*", rhs) is not None


def owners(files):
    """{struct: (address field, (Python object fields))} of FILES: the structs that own the words at an address."""
    found = dict(OWNERS)
    for _, text in files:
        if "PythonObject" not in text:
            continue
        for m in _STRUCT.finditer(text):
            fields = _SFIELD.findall(m.group(2))
            py = tuple(n for n, ty in fields if ty.strip().startswith("PythonObject"))
            addr = [n for n, ty in fields if ty.strip() == "Int" and n in ("addr", "address")]
            if py and addr:
                found.setdefault(m.group(1), (addr[0], py))
    return found


def _bodies(text):
    """{function: [(line index, statement)]} of TEXT (a nested def's statements are its own)."""
    lines = text.splitlines()
    stmts = lu.statements(lines)
    funcs = lu.functions(lines)
    out = {}
    for fname, a, b in funcs:
        inner = [(x, y) for (_, x, y) in funcs if a < x < b]
        body = [(i, s) for (i, _, s) in stmts if a < i < b and not any(x <= i < y for x, y in inner)]
        out.setdefault(fname, []).extend(body)
    return out


def _makers(items):
    """[(name, type, keeps, calls)] of the functions of ITEMS [(path, text, owners)] that return an owner type:
    whether the body hands the buffer's Python object to a call (`py_call(job.keep, buf.keep)`), and the names it
    assigns from (for the fixpoint)."""
    found = []
    for path, text, own in items:
        rows = {m.group(1): m.group(2) for m in _MAKER.finditer(text) if m.group(2) in own}
        if not rows:
            continue
        bodies = _bodies(text)
        for name, ty in rows.items():
            body = bodies.get(name, [])
            held = "|".join(map(re.escape, own[ty][1]))
            keeps = any(re.search(r"\(\s*[^()]*\b\w+\.(?:" + held + r")\b", s) for _, s in body)
            calls = set()
            for _, s in body:
                m = _VAR.match(s)
                if m:
                    calls.add(m.group(3))
            found.append((name, ty, keeps, sorted(calls)))
    return found


_ENDS = ("return ", "return(", "raise ", "raise(")
_SIBLING = ("elif ", "else:", "else ", "except", "finally")


def _reach(body, n, lines):
    """The statements of BODY that can run after body[n] on the same path, in order (lane tfix2-misc, 2026-12-05).

    The audit read every later statement of the function as "after", so a buffer named in ANOTHER branch (the
    `return dst.keep` beside `if scalar: return PythonObject(Ptr(dst.addr)[0])`) hid a last use in this one: the
    mcrisk scalar answers, value_at_risk's floats and the copula fit read freed Arrays (test_mcrisk_bs 1.1e26).
    Here a statement that returns or raises ends the path; a dedent to an `elif` / `else` / `except` skips that
    sibling branch's body; any other dedent continues in the enclosing block (`finally` runs on every path)."""
    def indent(i):
        raw = lines[i] if i < len(lines) else ""
        return len(raw) - len(raw.lstrip())

    i0, s0 = body[n]
    if s0.lstrip().startswith(_ENDS):
        return []
    level = indent(i0)
    out = []
    skip = None
    for i, s in body[n + 1:]:
        k = indent(i)
        t = s.lstrip()
        if skip is not None:
            if k > skip:
                continue
            skip = None
        if k < level:
            if t.startswith(_SIBLING) and not t.startswith("finally"):
                skip = k
                continue
            level = k
        out.append((i, s))
        if k == level and t.startswith(_ENDS):
            break
    return out


def _scan(items):
    """[(path, line, function, name, statement)] for ITEMS [(path, text, makers, keeping, owners)]."""
    hits = []
    for path, text, makers, keeping, own in items:
        if ".addr" not in text:
            continue
        lines = text.splitlines()
        for fname, body in _bodies(text).items():
            owned = {}  # name -> (its maker, its owner type)
            for _, s in body:
                m = _VAR.match(s)
                if not m:
                    continue
                ty = m.group(2) if m.group(2) in own else (m.group(3) if m.group(3) in own else makers.get(m.group(3)))
                if ty is not None:
                    owned[m.group(1)] = (m.group(3), ty)
            for n, (i, s) in enumerate(body):
                for m in _FIELD.finditer(s):
                    x = m.group(1)
                    if x not in owned or owned[x][0] in keeping or own[owned[x][1]][0] != m.group(2):
                        continue
                    pre = s[:m.start()]
                    if pre.count("(") <= pre.count(")"):
                        continue  # not inside a call's arguments
                    word = re.compile(r"(?<![\w.])" + re.escape(x) + r"\b")
                    if word.search(s[m.end():]) or any(word.search(t) for _, t in _reach(body, n, lines)):
                        continue
                    held = "|".join(map(re.escape, own[owned[x][1]][1]))
                    if any(re.search(r"(?<![\w.])" + re.escape(x) + r"\.(?:" + held + r")\b", t) for _, t in body[:n]):
                        continue  # its Python object was read (aliased or handed to a holder) before
                    hits.append((path, i + 1, fname, x + "." + m.group(2), s.strip()[:160]))
            # the address kept in a local: `var at = x.addr` ... `f(at)` after x's last named use
            for n, (i, s) in enumerate(body):
                held_m = _HELD.match(s)
                if held_m is None:
                    continue
                for m in _FIELD.finditer(held_m.group(2)):
                    x = m.group(1)
                    if not _addr_rhs(held_m.group(2), x, m.group(2)):
                        continue  # the local holds a value read through the address (a call's result), not it
                    if x not in owned or owned[x][0] in keeping or own[owned[x][1]][0] != m.group(2):
                        continue
                    word = re.compile(r"(?<![\w.])" + re.escape(x) + r"\b")
                    held = "|".join(map(re.escape, own[owned[x][1]][1]))
                    if any(re.search(r"(?<![\w.])" + re.escape(x) + r"\.(?:" + held + r")\b", t) for _, t in body[:n]):
                        continue
                    alias = re.compile(r"(?<![\w.])" + re.escape(held_m.group(1)) + r"\b")
                    # a read of the alias on a path where x is named neither in that statement nor after it
                    # (path by path, `_reach`: a `return x.keep` in another branch keeps nothing alive here)
                    path_n = _reach(body, n, lines)
                    for j, t in path_n:
                        if not alias.search(t) or word.search(t):
                            continue
                        at = next(q for q, (jj, _) in enumerate(body) if jj == j)
                        if not any(word.search(u) for _, u in _reach(body, at, lines)):
                            hits.append((path, j + 1, fname, x + "." + m.group(2) + " via " + held_m.group(1),
                                         t.strip()[:160]))
                            break
    return hits


def audit_files(files, workers=None):
    workers = max(1, workers or os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        own = owners(files)
        rows = [r for part in pool.map(_makers, lu._chunks([(p, t, own) for p, t in files], workers)) for r in part]
        makers = {name: ty for name, ty, _, _ in rows}
        keeping = {name for name, _, keeps, _ in rows if keeps}
        while True:  # a maker that returns another keeping maker's buffer keeps it too
            more = {name for name, _, _, calls in rows if name not in keeping and any(c in keeping for c in calls)}
            if not more:
                break
            keeping |= more
        items = [(p, t, makers, keeping, own) for p, t in files]
        return sorted(h for part in pool.map(_scan, lu._chunks(items, workers)) for h in part)


def load_allow(text):
    allow, errors = {}, []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, reason = line.partition("#")
        parts = key.strip().split(":")
        if len(parts) != 3 or not reason.strip():
            errors.append(f"{ALLOW}:{n}: want '<path>:<function>:<name>  # <reason>'")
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
    hits = audit_files(files, workers)
    used, failing = set(), []
    for h in hits:
        key = (h[0], h[2], h[3].partition(".")[0])
        if key in allow:
            used.add(key)
        else:
            failing.append(h)
    for e in errors:
        out(f"ADDRLAST FAIL {e}")
    for path, line, fname, x, s in failing:
        name = x.partition(".")[0]
        out(f"ADDRLAST FAIL {path}:{line}: {fname}: `{x}` is the last use of {name} (it owns the array at that "
            f"address) inside a call: {s}; name {name} after the call that reads it")
    stale = sorted(set(allow) - used)
    for key in stale:
        out(f"ADDRLAST STALE allow line matches nothing: {':'.join(key)}")
    bad = len(failing) + len(errors)
    out(f"ADDRLAST {'FAIL' if bad else 'PASS'} {len(files)} .mojo files, {len(hits)} last-use address field(s), "
        f"{len(failing)} unfixed, {len(hits) - len(failing)} allow-listed, {len(stale)} stale allow line(s)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    return audit(Path(a.root), a.commit, a.workers)


if __name__ == "__main__":
    sys.exit(main())
