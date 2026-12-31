#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""CANCEL32 LINT: a float32 difference of two large quantities whose result is used as a small one.

    python3 tools/f32_cancel_lint.py [--commit <sha>] [--root DIR] [--workers N] [--all]

Float32 has 24 bits. The difference of two values near M keeps only M * 2^-24 of absolute precision, so a small
result of a large-scale transform loses its digits (native-triage 2026-12-03/04): astro geodetic -> ENU subtracted
two float32 ECEF words (spacing 0.5 m near 6.4e6 m) for a 100 m offset (fixed in e53f127be5: the angle and height
differences instead); mcrisk priced an in-the-money option as S e^-qt N(d1) - K e^-rt N(d2), terms near 100 for a
price near 10, which moved the implied volatility by 3e-4 (fixed in 0e02e0587f: the out-of-the-money twin plus the
forward intrinsic). The lint flags, in a function that works in Float32, a subtraction (`a - b`, or a subtraction
seam: a two-argument Float32 function whose one return is `a - b` or another seam, `pk_s`, `as_s`, `mc_s`) of
  * SAME TRANSFORM: two values produced by the same call (`f(p) - f(q)`; or two locals each assigned from, or written
    as out-arguments by, a call of the same function: `geodetic_to_ecef(.., x0, ..)`, `geodetic_to_ecef(.., gx, ..)`,
    then `x - x0`);
  * ONE CLOSED FORM: two products (`*` or a product seam) every factor of which is a field of one record
    (`c.sf * c.nd1 - c.kf * c.nd2`), the two terms of one formula evaluated separately;
  * RUNNING SUMS: two loop accumulators of products or squares (or products of them: `ss - s * s / n`), the
    one-pass variance form.
It does not judge the magnitudes: each finding is reviewed. A site whose operands are small, or whose result is
not used as a small quantity, gets one line in tools/f32_cancel_allow.txt: `<path>:<function>:<line text key>  #
<reason>` where the key is the subtraction's operands as printed (`x - x0`). A site that loses digits is fixed in
code (a difference form, a compensated or float64 accumulation, the reflected twin); bits change on every column.
Unlisted findings fail; allow lines that match nothing are printed as STALE.

Every tracked .mojo file (git ls-files, or the blobs of --commit) is scanned, split across os.cpu_count() worker
processes. tools/prebuild_check.py runs it in its `audits` part.
"""
import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOW = "tools/f32_cancel_allow.txt"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mojo_lastuse_audit as lu  # noqa: E402  (statements, functions, read_files, _close, _top_split, _chunks)

_SEAM_DEF = re.compile(r"^def\s+(\w+)\s*\(\s*(\w+)\s*:\s*Float32\s*,\s*(\w+)\s*:\s*Float32\s*\)\s*->\s*Float32\s*:"
                       r"\s*\n((?:[ \t]*(?:#.*|\"\"\".*\"\"\")?\n)*)[ \t]+return\s+(.+?)\s*$", re.M)
_IMPORT = re.compile(r"^[ \t]*from [\w.]+ import (\([^)]*\)|[^\n]*)", re.M)
_RENAMED = re.compile(r"\b(\w+) as (\w+)\b")
_NOT_TRANSFORM = {"Float32", "Float64", "Int", "Int32", "Int64", "UInt", "UInt32", "abs", "min", "max", "len",
                  "SIMD", "bitcast", "rebind", "Scalar", "String", "range"}
_ACC_UPDATE = re.compile(r"^\s*(\w+)\s*(?:\+=|-=|=\s*\1\s*[+-]|=\s*(\w+)\(\s*\1\s*,)")


def seam_names(files):
    """({subtraction seams}, {product seams}) defined in FILES, to a fixpoint through seams of seams and through the names
    a module imports one by (`from core.pinned_scalar import pk_s as mc_s`: the families' own names since they share the
    pinned scalar operations; unread, mcrisk's and astro's differences were none)."""
    defs = []
    renamed = {pair for _, text in files if " as " in text for names in _IMPORT.findall(text)
               for pair in _RENAMED.findall(re.sub(r"#[^\n]*", "", names))}
    for _, text in files:
        if "Float32" in text:
            for m in _SEAM_DEF.finditer(text):
                expr = m.group(5).replace(" ", "")
                for _ in range(4):  # `ftz(ftz(a) - ftz(b))` -> `a-b`
                    expr = re.sub(r"\b(?:ftz|Float32)\(([^()]*)\)", r"(\1)", expr)
                    expr = re.sub(r"\((\w+)\)", r"\1", expr)
                    w = re.match(r"(?:ftz|Float32)?\(", expr)
                    if w and lu._close(expr, w.end() - 1) == len(expr):
                        expr = expr[w.end():-1]
                defs.append((m.group(1), m.group(2), m.group(3), expr))
    sub, mul = set(), {"identical_mul", "pinned_mul_f32"}  # checks/numerics.mojo's pinned product (comptime body)
    outs = {}
    for _, text in files:
        if "mut " not in text:
            continue
        for m in re.finditer(r"^\s*def\s+(\w+)\s*(?:\[[^\]]*\])?\s*\(", text, re.M):
            k = m.end() - 1
            params = lu._top_split(text[k + 1:lu._close(text, k) - 1])
            pos = {i for i, p in enumerate(params) if re.match(r"\s*mut\s+\w+\s*:\s*Float32\b", p)}
            if pos:
                outs.setdefault(m.group(1), set()).update(pos)
    for _ in range(6):
        grew = False
        for name, a, b, e in defs:
            for seams, op in ((sub, "-"), (mul, "*")):
                if name in seams:
                    continue
                if e == f"{a}{op}{b}" or any(e == f"{s}({a},{b})" for s in seams):
                    seams.add(name)
                    grew = True
        for name, here in renamed:
            for seams in (sub, mul):
                if name in seams and here not in seams:
                    seams.add(here)
                    grew = True
        if not grew:
            break
    return frozenset(sub), frozenset(mul), {k: frozenset(v) for k, v in outs.items()}


def _subtractions(s, sub):
    """[(left text, right text)] of the subtractions in statement S: top-level binary `a - b` of each bracket
    level's operand list, and seam calls `seam(a, b)`."""
    out = []
    for m in re.finditer(r"(?<![\w.])(\w+)\s*\(", s):
        if m.group(1) in sub:
            k = m.end() - 1
            parts = lu._top_split(s[k + 1:lu._close(s, k) - 1])
            if len(parts) == 2:
                out.append((parts[0].strip(), parts[1].strip()))
    # binary minus: operands are the maximal term (no top-level + - , = or comparison) on each side
    depth, i = 0, 0
    code = s
    for i, c in enumerate(code):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "-" and i > 0 and code[i + 1:i + 2] not in ("=", ">") and code[i - 1] not in "=-<>*/(,[e":
            left = _term(code, i, -1)
            right = _term(code, i + 1, 1)
            if left and right:
                out.append((left, right))
    return out


def _term(s, k, step):
    """The operand term next to the binary operator at S[k] (step -1: to the left, +1: to the right)."""
    depth, j = 0, k - 1 if step < 0 else k
    stop = set("+-,=<>:") | ({"("} if step < 0 else {")"})
    while 0 <= j < len(s):
        c = s[j]
        if c in ")]" and step < 0 or c in "([" and step > 0:
            depth += 1
        elif c in "([" and step < 0 or c in ")]" and step > 0:
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and (c in stop or s[j:j + 4] in (" and", " or ") or s[j - 3:j + 1] in ("and ", " or ")):
            if c == "-" and step > 0 and j == k:
                pass
            else:
                break
        j += step
    t = s[j + 1:k] if step < 0 else s[k:j]
    t = t.strip()
    t = re.sub(r"^(?:return|var\s+\w+\s*(?::[^=]*)?=|\w+\s*=)\s*", "", t)
    return t


def _unwrap(t):
    """T without flush-to-zero / conversion wrappers around one name (`ftz(x)` -> `x`)."""
    t = t.strip()
    for _ in range(3):
        m = re.fullmatch(r"(?:ftz|Float32)\(\s*(.*)\s*\)", t)
        if not m or lu._close(t, t.index("(")) != len(t):
            break
        t = m.group(1).strip()
    return t


def _second_moment(rhs, mul):
    """Whether an accumulator update's added term is a product: a top-level `*` (`ss += x * y`; index arithmetic
    inside a call or subscript is not one), or a product seam or fma call as the term."""
    rhs = rhs.strip()
    m = re.match(r"\w+\s*\(", rhs)
    if m and lu._close(rhs, m.end() - 1) == len(rhs):  # `add(acc, term)`: the term is the last argument
        parts = lu._top_split(rhs[m.end():-1])
        rhs = parts[-1].strip() if parts else ""
    flat, depth = "", 0
    for c in rhs:
        depth += (c in "([") - (c in ")]")
        flat += c if depth == 0 else " "
    if re.search(r"(?<![*])\*(?![*=])", flat):
        return True
    return bool(re.match(r"(?:" + "|".join(sorted(mul | {"fma", "\\w*_fma", "\\w*mul_add"})) + r")\s*\(", rhs))


def _call_head(t):
    m = re.fullmatch(r"([A-Za-z_][\w.]*)\s*(?:\[[^\[\]]*\])?\s*\((.*)\)", t.strip(), re.S)
    return m.group(1).split(".")[-1] if m else None


def _factors(t, mul):
    """The factors of a product term T (`a * b * c`, or nested product seams), or None when T is not a product."""
    t = t.strip()
    while t.startswith("(") and lu._close(t, 0) == len(t):
        t = t[1:-1].strip()
    h = _call_head(t)
    if h in mul:
        k = t.index("(")
        parts = lu._top_split(t[k + 1:lu._close(t, k) - 1])
        out = []
        for p in parts:
            f = _factors(p, mul)
            out.extend(f if f else [p.strip()])
        return out
    parts, depth, cur = [], 0, ""
    for c in t:
        depth += (c in "([") - (c in ")]")
        if c == "*" and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += c
    parts.append(cur.strip())
    return parts if len(parts) > 1 else None


def scan_text(path, text, sub, mul, outs=None):
    """[finding] of one file: {path, line, function, key, rule}."""
    if "Float32" not in text:
        return []
    outs = outs or {}
    lines = text.splitlines()
    stmts = lu.statements(lines)
    out = []
    for fname, a, b in lu.functions(lines):
        body = [(i, s) for (i, _, s) in stmts if a <= i < b]
        btxt = "\n".join(s for _, s in body)
        if "Float32" not in btxt or "Float64" in btxt:
            continue  # a function that works in Float32 only (a Float64 one is not float32 cancellation)
        source = {}  # local -> the function that produced it
        acc, sums, ints = set(), set(), set()  # loop sums of products; every float loop sum; integer locals
        loop_ind = []
        for i, s in body[1:]:
            ind = len(lines[i]) - len(lines[i].lstrip())
            loop_ind = [x for x in loop_ind if x < ind]
            if re.match(r"^\s*(?:for|while)\b", s):
                loop_ind.append(ind)
                continue
            m = re.match(r"^\s*(?:var\s+)?(\w+)\s*(?::[^=]*)?=(?!=)\s*(.+)$", s)
            if m:
                if re.fullmatch(r"\w+", m.group(2).strip()) and m.group(2).strip() in source:
                    source[m.group(1)] = source[m.group(2).strip()]  # `x = gx`: the copy keeps its source
                elif m.group(1) in source and not re.search(r"\b" + m.group(1) + r"\b", m.group(2)):
                    source.pop(m.group(1))
            h = _call_head(s)
            if h in outs and not m:
                k = s.index("(")
                for pos, p in enumerate(lu._top_split(s[k + 1:lu._close(s, k) - 1])):
                    if pos in outs[h] and re.fullmatch(r"\s*\w+\s*", p):
                        source[p.strip()] = h  # a local the call writes through a `mut` Float32 parameter
            dm = re.match(r"^\s*var\s+(\w+)\s*(?::\s*(\w+))?\s*=\s*(\w+)", s)
            if dm and (re.match(r"U?Int", dm.group(2) or dm.group(3)) or re.match(
                    r"^\s*var\s+\w+\s*=\s*-?\d+\s*$", s)):
                ints.add(dm.group(1))  # an integer accumulator is exact: no cancellation
            am = _ACC_UPDATE.match(s)
            if am and loop_ind and am.group(1) not in ints:
                sums.add(am.group(1))
                if _second_moment(re.split(r"\+=|-=|=", s, 1)[1], mul):
                    acc.add(am.group(1))  # a running sum of products or squares (`ss += x * x`, `fma(x, x, s)`)
        for i, s in body[1:]:
            for left, right in _subtractions(s, sub):
                rule = None
                left, right = _unwrap(left), _unwrap(right)
                if re.fullmatch(r"\w+", left) and re.fullmatch(r"\w+", right) and left != right and \
                        source.get(left) and source.get(left) == source.get(right):
                    rule = f"same transform {source[left]}"
                else:
                    fl, fr = _factors(left, mul), _factors(right, mul)
                    if fl and fr:
                        bases = {re.match(r"(\w+)\.\w+$", f).group(1) if re.fullmatch(r"\w+\.\w+", f) else None
                                 for f in fl + fr}
                        if len(bases) == 1 and None not in bases:
                            rule = f"one closed form of {bases.pop()}"
                    if rule is None and sums:
                        def accs(t):
                            """The sums T is made of, when T is only sums (and a count n)."""
                            names = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\b", t))
                            return names & sums if names and names <= sums | {"n", "Float32"} else set()

                        def second(t, got):
                            """A second moment: a sum of products, or a product of sums (`s * s / n`)."""
                            return bool(got & acc) or bool(re.search(r"(?<![*])\*(?![*=])", t)) or bool(
                                _factors(t, mul))
                        al, ar = accs(left), accs(right)
                        # two different sums (`expected - c * expected` is one), both second moments
                        if al and ar and al != ar and second(left, al) and second(right, ar):
                            rule = "running sums"
                if rule:
                    out.append(dict(path=path, line=i + 1, function=fname, key=f"{left} - {right}"[:120],
                                    rule=rule))
    return out


def _scan_many(items):
    return [f for path, text, sub, mul, outs in items for f in scan_text(path, text, sub, mul, outs)]


def scan(files, workers=None):
    sub, mul, outs = seam_names(files)
    workers = max(1, workers or os.cpu_count() or 1)
    items = [(p, t, sub, mul, outs) for p, t in files if "Float32" in t]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        found = [f for part in pool.map(_scan_many, lu._chunks(items, workers)) for f in part]
    return sorted(found, key=lambda f: (f["path"], f["line"]))


def load_allow(text):
    allow, errors = {}, []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, reason = line.partition("  #")
        parts = key.strip().split(":", 2)
        if len(parts) != 3 or not reason.strip():
            errors.append(f"{ALLOW}:{n}: want '<path>:<function>:<operands>  # <reason>'")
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
    found = scan(files, workers)
    used, failing = set(), []
    for f in found:
        key = (f["path"], f["function"], f["key"])
        if key in allow:
            used.add(key)
        else:
            failing.append(f)
    for e in errors:
        out(f"CANCEL32 FAIL {e}")
    for f in failing:
        out(f"CANCEL32 FAIL {f['path']}:{f['line']}: {f['function']}: `{f['key']}` ({f['rule']}): a float32 "
            f"difference of two large quantities loses their scale's digits; fix the form or allow-list it with "
            f"the reason the operands are small")
    stale = sorted(set(allow) - used)
    for key in stale:
        out(f"CANCEL32 STALE allow line matches nothing: {':'.join(key)}")
    bad = len(failing) + len(errors)
    out(f"CANCEL32 {'FAIL' if bad else 'PASS'} {len(files)} .mojo files, {len(found)} finding(s), {len(failing)} "
        f"unreviewed, {len(found) - len(failing)} allow-listed, {len(stale)} stale allow line(s)")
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
