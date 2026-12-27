#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""LAST-USE AUDIT: a local whose memory a pointer still reads after Mojo has freed the local.

    python3 tools/mojo_lastuse_audit.py [--commit <sha>] [--root DIR] [--all-kinds]

Mojo destroys a local at its LAST NAMED USE. A pointer derived from it keeps it alive only when the pointer's origin
says so. Mojo 1.2.0 stdlib, `std/origin/__init__.mojo` (tag mojo/v1.2.0):
  * a tracked origin (`x.unsafe_ptr()`, `Pointer(to=x)`, `Span(x)`, `.bitcast`) is `origin_of(x)`: x lives as long
    as the pointer does;
  * `MutAnyOrigin`/`ImmutAnyOrigin` are `#lit.any.origin`, the same attribute as `UnsafeAnyOrigin`, whose docstring
    says "Every other value in scope is kept alive for as long as the reference is live ... effectively halting ASAP
    destruction" (also the manual, mojolang.org/docs/manual/values/lifetimes, "Wildcard origins"): x lives as long as
    the pointer does;
  * `MutUntrackedOrigin`/`ImmUntrackedOrigin` are the EMPTY origin ("nothing for the lifetime checker to track or
    extend"), and an address (`Int(x.unsafe_ptr())`, `unsafe_from_address=`, a helper returning `Int(arg.unsafe_ptr())`)
    has no origin at all: x dies at its last named use, whatever the pointer still does.
So the audit fails on an UNTRACKED derivation of a local X where
  * the derivation is X's last named use and sits inside a call's arguments (X is freed before the call reads it:
    xtrees/calibrated_apply.mojo, the five native check suites of 2026-11-16), or is returned; or
  * it is assigned to P and P (or a name assigned from P) is used after X's last named use.
Any-origin and tracked derivations are counted (`--all-kinds` lists them) and never fail.

LAST USE ON THE PATH, AND PYTHON DATA ADDRESSES (2026-11-23, lane lastuse-addr-arg). Two shapes passed the rule
above and read freed memory:
  * the last named use is per PATH, not per text: `if case == 0: ... f(Int(y.unsafe_ptr()), n); return` frees y
    at that argument even when a later branch names y again (checks/native_tests/gbdt_public_fits.mojo
    host_ordered, y and coded, fixed in 90c52f3a7a). So "used after" counts only the statements reachable from the
    derivation: a `return`/`raise` of its block or an enclosing one ends the path, and the `elif`/`else` siblings
    of a branch it sits in are skipped;
  * a Python data address helper (a call named `*_address(` / `*_addr(` whose one argument is a local or one of
    its fields, `classical_address(labels.codes)`) is an untracked derivation of that local, whatever pointer is
    built around it: the address has no origin, and an any-origin `I32P(unsafe_from_address=...)` around it did
    not keep `labels` alive (bindings/prep_classify_common_door.mojo partial_walk, fixed in a1bbc6c2ac).
    What keeps the owner alive, and so passes: the owner itself is an argument of the same call (the callee
    borrows it: `KmArray(value, Int(py=classical_address(value)))`); the address is only compared; the helper's
    first parameter is a slot index or other non-owner (`_slot_address(index: Int)`, by name across files); the
    helper is a method of another object (`program.const_address(r)`); and, for data addresses only, a local
    that aliases a borrowed parameter's item (`var v = fields["_w"]`, never rebound) or that a holder takes on
    every path (`py_call(keep.append, x)`, `door.keep(x)`, `py_setattr(a, "_store", x)`, `pin.owner = x`).
Fix either with `_ = owner` (or `_ = owner^`) after the call or the pointer's last use.

ANY-ORIGIN AROUND AN ADDRESS (2026-11-23, lane gbdt-leaf-body). The same holds for a `.unsafe_ptr()` address: an
any-origin pointer built from `Int(x.unsafe_ptr())` (`MutPointer[T, MutAnyOrigin](unsafe_from_address=
Int(x.unsafe_ptr()))`, or an any-origin alias such as `F32P(unsafe_from_address=...)`) is an UNTRACKED derivation of
x, not an any-origin one: the Int carries no origin for the wildcard to extend, as partial_walk showed. It fails like
any untracked derivation when x has no later named use on the path (the Python-holder exceptions above are for data
addresses only). A cast that keeps the pointer (`x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()`, `rebind`) is
still an any-origin derivation and passes.

HELPERS THAT CARRY AN ADDRESS (2026-11-25, lane lastuse-helpers). `cd_predict_host(ctx, _p(f_order), _p(coef), ...)`
(checks/native_tests/vdf_scope_linear2_fold.mojo, fixed in 701b026c5b) and `_ = trainer(ctx, _fp(mx), _fp(dn), ...)`
(training_grads_device_arrays_gpu.mojo, 71b636f52c) freed coef, mx and dn before the callee read them, and the rule
above passed both because `_p` returned `_P(unsafe_from_address=Int(values.unsafe_ptr()))`, a shape the old helper
pattern did not know. So the helper set is derived from the code: a function CARRIES its parameter P when a `return`
of its body is itself an untracked derivation of P by the rules above (an address, any pointer built around an
address, an untracked cast, or a call to another carrier with P in a carried position), or returns a tracked pointer
of P under an untracked return type. That covers
  * free functions, at every carried argument position or keyword (`member_cw_rows(..., rows)` -> `rows`);
  * methods returning an address of self (`arena.base()`), by name across files, unless a scanned method of the
    same name carries nothing;
  * struct constructors whose `__init__` stores a parameter's address in a field (`View(a)`);
  * wrappers of carriers in the same file and through imports (parenthesized and star imports included), to a
    fixpoint, in parallel per file.
A carrier whose pointer is read on the spot (`_I32P(unsafe_from_address=Int(a.unsafe_ptr()))[i]`, `_iword`) returns a
value, not an address, and is none; nor is a pointer read on the spot at a call site (`xseq_f32p(state)[k]`). A
carrier over a Python data address (`msel_addr` around `classical_address`) keeps the data-address exceptions above.
Not reads through the pointer, and so passing: an address only compared (`at == base`, `assert_equal(rows_of(r), 0)`),
discarded (`_ = rows_of(r)`), or derived from a sub-buffer view (`var wv = s.view(k)` where `view` returns
`self.param.create_sub_buffer[...]`: the memory belongs to the buffer viewed); a use that ends a loop body lives to
the loop's exit, after the call.

FREED BEFORE THE DRAIN (2026-11-18, lane fx-lifetime). `ctx.enqueue_copy(dst_buf=d, src_ptr=h.unsafe_ptr())` is a
tracked derivation, so the rule above passes it, but the copy is asynchronous: the driver reads h after the call
returns, and no origin says so. A freed pinned block goes straight back to the caching allocator, so the next
`enqueue_create_host_buffer` on the thread is handed it and its fill overwrites bytes the copy has not read yet
(hist2_check and partitions_reduce_check failed on the L40S this way). So the audit also fails (kind `queued`) on a
local X declared as a pinned host buffer (`= ...enqueue_create_host_buffer`) or a List (`= List[`, `= [`) where
  * X is used by an `enqueue_copy` statement (a List: as `src_ptr=X...`; either: through a pointer `var p =
    X.unsafe_ptr()` of the same function, `src_ptr=p` / `dst_ptr=p`), and
  * no DRAIN lies between the latest such copy and X's last named use (extended over an enclosing loop's back
    edge), and X is never moved (`X^` other than `_ = X^`).
A DRAIN is a statement with `synchronize(` or a call (`name(` or `name[..](`) to a function that drains: its body
has `synchronize(` or calls a function that drains (any scanned file, by name; `main` excluded). Fix: `_ = X^` AFTER the drain. A keep-alive placed
before the drain is the same bug and fails.

A CHECK ENQUEUES NO HOST-TO-DEVICE COPY ITSELF (2026-11-18, lane fx-check-kit). The 587 findings of the rule above
had one cause: every check wrote its own upload sequence. So a file under checks/native_tests/ other than the kit
(checks/native_tests/kit.mojo) fails (kind `own-copy`) on any `enqueue_copy` with `src_ptr=`, or with `src_buf=` naming
a pinned host buffer of the function: it calls the kit (`upload`, `upload_into`, `upload_host_into`, ...), which
holds the host memory and drains before it returns. A check whose subject is the queue itself uses the kit's
`..._undrained_keep` forms or gets an allow line with its reason.

FREED USE (2026-12-04, lane scanners). Two shapes of the native-triage round 1 (geostat, seqmc, survx, causal, chem
checks: RUN read freed words, "unknown ... request 0") passed the rules above:
  * `run_host(w.address(), w.count())` with `var w = q.write()` or `var b = read_one(...)`: `address` is a carrier
    on 41 structs but plain on 6, so the by-name method rule dropped it. A receiver whose struct is known (a typed
    parameter, `var x: T`, `var x = T(...)`, `var x = f(...)` or `var x = y.m(...)` through the return type, by
    struct across files) is decided by that struct's own method; an unknown receiver keeps the by-name rule;
  * `var q = Req(..., Int(x.unsafe_ptr()), ...)` then `_ = x^`, then `run_host(q.write()...)`: the constructor
    STORES the address (a `@fieldwise_init` struct, or an `__init__` that assigns that parameter to a `self.` field),
    so q holds it like an assigned pointer: q and the names built from it (`var w = q.write()`, `var r = q^`) must
    not be used after x's last named use. Reads or writes of q's fields (`gamma = request.gamma`) are not uses of
    the address; a constructor that reads the address on the spot (GPCAccuracyProgram copies both code arrays into
    its arena) holds nothing.

Fix: name the local again after the pointer's last use (`_ = x^`; free). A true false alarm (a stack array whose
slot outlives the name, a value the caller owns) gets one line in tools/mojo_lastuse_allow.txt:
`<path>:<function>:<local>  # <reason>`. Unlisted findings fail; allow lines that match nothing are printed as STALE.

Every tracked .mojo file (git ls-files, or the blobs of --commit) is scanned, split across os.cpu_count() worker
processes. tools/prebuild_check.py runs it in its `audits` part (seconds).
"""
import argparse
import concurrent.futures
import functools
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOW = "tools/mojo_lastuse_allow.txt"
_DEF = re.compile(r"^(\s*)def\s+(\w+)")
_VAR = re.compile(r"(?<![\w.])var\s+(\w+)\b")
_PARAM_VAR = re.compile(r"[(,]\s*(?:var|owned)\s+(\w+)\s*:")
_ASSIGN = re.compile(r"^\s*(?:var\s+)?(\w+)\s*(?::[^=]*)?=(?!=)")
#: wrappers that turn their argument into an address or pointer; not calls that consume the pointer
_CONVERT = {"Int", "UInt", "UnsafePointer", "Pointer", "MutPointer", "ImmPointer", "OpaquePointer", "rebind"}
#: calls through which a constructor stores an argument in a field (`self.w.append(addr)`): FREED USE holders
_STORE_CALLS = {"append", "insert", "extend", "Optional"}
#: calls that only compare the address they are handed (`assert_equal(_rows_of(rows), 0)`): nothing reads through it
_COMPARE = {"assert_equal", "assert_not_equal"}
_IDENT = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\b(?!=[^=])")
_HOT = re.compile(r"unsafe_ptr|unsafe_origin_cast|as_unsafe_any_origin|\bto=|_addr(?:ess)?\s*\(")
#: a Python data address helper call wrapping the owner (`classical_address(` before `labels.codes)`)
#: a free function, not a method (`program.const_address(r)` is an address into program, not into r)
_PYADDR = re.compile(r"(?<![\w.])(\w+_addr(?:ess)?)\(\s*$")
_PYADDR_ARG = re.compile(r"(?:\.\w+)*\s*\)")
_END = re.compile(r"^\s*(?:return|raise)\b")
_SIBLING = re.compile(r"^\s*(?:elif\b|else\s*:)")
_TRY = re.compile(r"^\s*try\s*:")
_FIELD_STORE = re.compile(r"^\s*\w+(?:\.\w+)+\s*=\s*(?:Optional\[[^\]]*\]\(\s*)?(\w+)\s*\)?\s*$")
_HOLDER = re.compile(r"\b(?:append|extend|insert|keep|py_setattr|py_setitem|set_store)\b")
#: the innermost call a value handed to a holder sits in (`py_call(keep.append, Python.tuple(d, x))`)
_HOLDS = {"append", "extend", "insert", "keep", "py_setattr", "py_setitem", "set_store", "py_call", "tuple", "list",
          "dict"}
_BARE_ARG = re.compile(r"(?:[(,]|[^=!<>]=)\s*([A-Za-z_]\w*)\s*(?=[,)])")
#: first parameter types of a `*_address`/`*_addr` helper that make it no data address of an owner (a slot index,
#: a borrowed C object pointer, the device context it allocates through)
_NOT_OWNER = {"Int", "UInt", "Int64", "UInt64", "Int32", "UInt32", "PyObjectPtr", "DeviceContext"}
_ADDR_DEF = re.compile(r"^\s*def\s+(\w+_addr(?:ess)?)\s*(?:\[[^\]\n]*\])?\(\s*(?:(?:mut|read|var|ref|owned)\s+)?\w+"
                       r"\s*:\s*([\w.]+)", re.M)
_READ = re.compile(r"\.(?:unsafe_ptr|unsafe_origin_cast\[[^\]]*\]|(?:unsafe_)?bitcast\[[^\]]*\])\(\)\s*(?:\[|\.(?:unsafe_load|load|unsafe_get)\b)")
_KEEP = re.compile(r"^\s*_\s*=\s*\w+\^?\s*$")
_LOOP = re.compile(r"^\s*(?:for|while)\b")
_PIN = re.compile(r"(?<![\w.])var\s+(\w+)\s*(?::[^=]*)?=\s*[\w.\[\]]*enqueue_create_host_buffer")
_LST = re.compile(r"(?<![\w.])var\s+(\w+)\s*(?::\s*List\[[^=]*)?=\s*(?:List\[|\[)")
_PTR_OF = re.compile(r"^\s*var\s+(\w+)\s*(?::[^=]*)?=\s*(\w+)\.unsafe_ptr\(\)\s*$")
#: the checks that take their transfers through the kit, and the kit
KIT_DIR = "checks/native_tests/"
KIT = "checks/native_tests/kit.mojo"
_OWN_PTR = re.compile(r"\bsrc_ptr\s*=\s*([^,)]*)")
_OWN_BUF = re.compile(r"\bsrc_buf\s*=\s*(\w+)\b")
_SYNC = re.compile(r"\bsynchronize\s*\(")
_CALLEE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:\[[^\[\]]*\])?\s*\(")
_STRING = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


def _strip(line):
    """LINE without string literals and its comment."""
    line = _STRING.sub('""', line)
    cut = line.find("#")
    return line if cut < 0 else line[:cut]


def statements(lines):
    """[(first line index, last line index, code)] of LINES: comments, strings and docstrings removed, a statement
    continued over lines while a bracket is open."""
    out, buf, start, depth, in_doc = [], [], None, 0, None
    for i, raw in enumerate(lines):
        if in_doc:
            if in_doc in raw:
                in_doc = None
            continue
        s = raw.strip()
        doc = next((q for q in ('"""', "'''") if s.startswith(q) and not buf), None)
        if doc:  # a docstring (or a bare string block): skipped, closed on its line or a later one
            if s.count(doc) == 1:
                in_doc = doc
            continue
        code = _strip(raw)
        if not code.strip() and not buf:
            continue
        if start is None:
            start = i
        buf.append(code)
        depth += sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
        if depth <= 0:
            out.append((start, i, " ".join(b.strip() for b in buf)))
            buf, start, depth = [], None, 0
    if buf:
        out.append((start, len(lines) - 1, " ".join(b.strip() for b in buf)))
    return out


def functions(lines):
    """[(name, def line index, end line index exclusive)] for every def, nested ones included (an outer body
    contains its nested defs: a closure's capture is a use)."""
    defs = []
    for i, line in enumerate(lines):
        m = _DEF.match(line)
        if not m:
            continue
        indent, end = len(m.group(1)), len(lines)
        j = i + 1
        # skip the rest of a multi-line signature, a parameter list (`def f[\n    n: Int\n](`) included: counting
        # only parentheses ended `scan_run[` at its `](` line, so its body (and its synchronize) was never seen
        def opened(t):
            t = _strip(t)
            return sum(t.count(c) for c in "([{") - sum(t.count(c) for c in ")]}")
        depth = opened(line)
        while depth > 0 and j < len(lines):
            depth += opened(lines[j])
            j += 1
        for k in range(j, len(lines)):
            t = lines[k]
            if t.strip() and not t.lstrip().startswith("#") and len(t) - len(t.lstrip()) <= indent:
                end = k
                break
        defs.append((m.group(2), i, end))
    return defs


def _top_split(s):
    """S split at its top-level commas (brackets balanced)."""
    parts, depth, cur = [], 0, []
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


def _signature(sig):
    """(name, [parameter names, in order], return type text) of a def statement SIG, or None."""
    m = re.match(r"\s*def\s+(\w+)\s*", sig)
    if not m:
        return None
    k = m.end()
    if k < len(sig) and sig[k] == "[":
        k = _close(sig, k)
    if k >= len(sig) or sig[k] != "(":
        return None
    close = _close(sig, k)
    params = []
    for p in _top_split(sig[k + 1:close - 1]):
        head = p.split(":")[0].split("=")[0].strip()
        words = head.split()
        if not words or words[-1] in ("*", "/") or words[-1].startswith("*"):
            continue
        params.append(words[-1])
    rest = sig[close:]
    rm = re.search(r"->\s*(.*?)\s*:?\s*$", rest)
    return m.group(1), params, (rm.group(1) if rm else "")


def _close(s, k):
    """Index just past the bracket that closes the one at S[k]."""
    open_, depth = s[k], 0
    close = {"[": "]", "(": ")", "{": "}"}[open_]
    while k < len(s):
        depth += (s[k] == open_) - (s[k] == close)
        k += 1
        if depth == 0:
            break
    return k


def _owners(lines):
    """{def line index: struct name} for the defs that are methods (directly inside a `struct`)."""
    out, stack = {}, []  # (indent, kind, name)
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)(struct|def|trait)\s+(\w+)", line)
        if not m:
            continue
        ind = len(m.group(1))
        while stack and stack[-1][0] >= ind:
            stack.pop()
        if m.group(2) == "def" and stack and stack[-1][1] == "struct":
            out[i] = stack[-1][2]
        stack.append((ind, m.group(2), m.group(3)))
    return out


def _carrier_pass(lines, stmts, found):
    """One pass of HELPERS THAT CARRY AN ADDRESS (module docstring) over a file: adds to FOUND
    {NAME: 'untracked', 'args:NAME': {position, parameter name}} for free functions and struct constructors,
    {'meth:NAME': 'untracked'} for methods returning an address of self, {'methno:NAME': 1} for every other method;
    returns whether FOUND grew."""
    grew, owners = False, _owners(lines)
    for fname, a, b in functions(lines):
        body = [s for (i, _, s) in stmts if a < i < b]
        sig_t = next((s for (i, _, s) in stmts if i == a), "")
        sig = _signature(sig_t)
        if not sig:
            continue
        name, params, ret = sig
        struct = owners.get(a)
        is_init = struct is not None and name == "__init__"
        method = struct is not None and not is_init and params[:1] == ["self"]
        if method:
            own = ["self"]
        else:
            own = [p for p in params if p != "self"]
        ret_untracked = "UntrackedOrigin" in ret or ("ualias:" + ret.split("[")[0].strip()) in found
        if own and not method and not is_init and any(re.match(
                r"^\s*return\s+(?:py_(?:item|get|getattr)\(\s*{p}\s*,|{p}\s*\[)".format(p=re.escape(own[0])), t)
                for t in body):
            found["getter:" + name] = 1  # returns an item of its first argument (`py_get(fields, k, default)`)
        carried, pyaddr = set(), False
        for pos, p in enumerate(own):
            for s in body:
                if is_init:
                    if not re.match(r"^\s*self\.\w+\s*(?::[^=]*)?=(?!=)", s):
                        continue
                    want = "assign"
                else:
                    if not re.match(r"^\s*return\b", s):
                        continue
                    want = "return"
                got = derivation(s, p, found)
                if not got or got[1] != want:
                    continue
                if got[0] == "untracked" or (got[0] == "tracked" and ret_untracked and not is_init):
                    carried.update((pos, p))
                    pyaddr = pyaddr or got[2] == "pyaddr"
                    break
        if method and any(re.match(r"^\s*return\s+self\.[\w.]+\.create_sub_buffer\b", t) for t in body):
            found["subview:" + name] = 1  # a view of memory self owns (`self.param.create_sub_buffer[...]`)
        if method:
            skey = "smeth:" + struct + "." + name  # the same verdict per struct (FREED USE, by receiver type)
            if carried and found.get(skey) != "untracked":
                found[skey], grew = "untracked", True
            elif not carried:
                found.setdefault(skey, "plain")
            key = "meth:" + name
            if carried:
                if found.get(key) != "untracked":
                    found[key], grew = "untracked", True
            else:
                found["methno:" + name] = 1
            continue
        target = struct if is_init else name
        if carried and target:
            args = found.get("args:" + target, frozenset())
            if found.get(target) != "untracked" or not carried <= args:
                found[target] = "untracked"
                found["args:" + target] = frozenset(args | carried)
                grew = True
            if pyaddr and "pyaddr:" + target not in found:
                found["pyaddr:" + target], grew = 1, True
    return grew


def helpers_of(text, seed=None):
    """{name: 'untracked'} (with 'args:NAME', the carried parameter positions and names) for the defs in TEXT that
    return an address or untracked pointer of a parameter, directly or through another such helper (SEED: the
    helpers imported into TEXT), and for the structs whose constructor stores one; {'meth:NAME': 'untracked'} for
    methods returning an address of self; {'alias:NAME': 'any'} for its pointer aliases with a wildcard origin
    (`comptime _AP = MutPointer[T, MutAnyOrigin]`), {'ualias:NAME': 'untracked'} for the untracked ones."""
    found = dict(seed or {})
    for m in _ADDR_DEF.finditer(text):
        if m.group(2).split(".")[-1] in _NOT_OWNER:
            found["noaddr:" + m.group(1)] = "noaddr"
    for m in re.finditer(r"^comptime\s+(\w+)\s*=\s*(?:Mut|Imm)?(?:Unsafe)?Pointer\[[^\n]*AnyOrigin", text, re.M):
        found["alias:" + m.group(1)] = "any"
    for m in re.finditer(r"^comptime\s+(\w+)\s*=\s*(?:Mut|Imm)?(?:Unsafe)?Pointer\[[^\n]*UntrackedOrigin", text,
                         re.M):
        found["ualias:" + m.group(1)] = "untracked"
    lines = text.splitlines()
    stmts = None
    if "unsafe_ptr" in text or any(v == "untracked" for v in found.values()):
        stmts = statements(lines)
        for _ in range(6):  # helpers of helpers in the same file
            if not _carrier_pass(lines, stmts, found):
                break
    if "struct " in text or re.search(r"->\s*[A-Z]", text):
        # FREED USE: each struct method's and free function's return type, to type a receiver (`var w = q.write()`,
        # `var b = read_one(...)`)
        stmts = stmts or statements(lines)
        owners, starts = _owners(lines), {i: s for (i, _, s) in stmts}
        for _, a, _ in functions(lines):
            sig = _signature(starts.get(a, ""))
            rt = re.match(r"\s*(?:ref\s*(?:\[[^\]]*\])?\s*)?([A-Za-z_]\w*)", sig[2]) if sig else None
            if rt and a in owners:
                found["sret:" + owners[a] + "." + sig[0]] = rt.group(1)
            elif rt and len(lines[a]) == len(lines[a].lstrip()) and rt.group(1)[:1].isupper():
                found["fret:" + sig[0]] = rt.group(1)
        for m in re.finditer(r"^\s*struct\s+(\w+)", text, re.M):
            found["struct:" + m.group(1)] = 1
            prev = text[:m.start()].rstrip().rsplit("\n", 1)[-1].strip()
            if prev.startswith("@fieldwise_init"):
                found["holds:" + m.group(1)] = "*"  # every argument is a field
        for fname, a, b in functions(lines):
            struct = owners.get(a)
            if struct is None or fname != "__init__":
                continue
            sig = _signature(starts.get(a, ""))
            if not sig:
                continue
            params = [p for p in sig[1] if p != "self"]
            body = [s for (i, _, s) in stmts if a < i < b]
            kept = set()
            for pos, p in enumerate(params):
                rx = re.compile(r"(?<![\w.])" + re.escape(p) + r"\b(?!\s*[\[.])")
                for s in body:
                    if not re.match(r"^\s*self\.", s):
                        continue
                    if any(not [c for c in _enclosing_calls(s, h.start()) if c not in _CONVERT | _STORE_CALLS]
                           for h in rx.finditer(s)):
                        kept.update((str(pos), p))
                        break
            if kept:
                old = found.get("holds:" + struct, "")
                if old != "*":
                    found["holds:" + struct] = ",".join(sorted(set(filter(None, old.split(","))) | kept))
    calls = {}  # for the queued rule: functions that drain directly (`drain:NAME`) and every def's callees
    for fname, a, b in functions(lines):
        if fname == "main":
            continue
        if any(_SYNC.search(t) for t in lines[a:b]):
            found["drain:" + fname] = "drain"
        else:
            calls.setdefault(fname, set()).update(_CALLEE.findall("\n".join(_strip(t) for t in lines[a + 1:b])))
    found["__calls__"] = calls
    return found


def close_drains(direct, call_maps):
    """DIRECT (names whose body synchronizes) closed over CALL_MAPS ({name: callees}): a function that calls a
    draining function drains. By name across files, like the helper pass."""
    drains, grew = set(direct), True
    while grew:
        grew = False
        for calls in call_maps:
            for fname, callees in calls.items():
                if fname not in drains and not callees.isdisjoint(drains):
                    drains.add(fname)
                    grew = True
    return frozenset(drains)


@functools.lru_cache(maxsize=8)
def _drain_call(drains):
    """A regex for a call to one of DRAINS (a frozenset of function names), parametric calls included."""
    if not drains:
        return None
    return re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, drains))) + r")\s*(?:\[[^\[\]]*\])?\s*\(")


def _chain_end(s, k):
    """End of the postfix chain (.name, [..], (..)) that starts at S[k]."""
    while k < len(s):
        if s[k] == "." and k + 1 < len(s) and (s[k + 1].isalpha() or s[k + 1] == "_"):
            k += 1
            while k < len(s) and (s[k].isalnum() or s[k] == "_"):
                k += 1
        elif s[k] in "[(":
            close, depth = {"[": "]", "(": ")"}[s[k]], 0
            open_ = s[k]
            while k < len(s):
                depth += (s[k] == open_) - (s[k] == close)
                k += 1
                if depth == 0:
                    break
        else:
            break
    return k


def _enclosing_calls(s, p, at=False):
    """Names before each open '(' that encloses position P (innermost first). A pointer constructor
    (`T(unsafe_from_address=...)`, T an alias) is named `UnsafePointer`. AT: (position of the '(', name) pairs."""
    names, depth = [], 0
    for k in range(p - 1, -1, -1):
        c = s[k]
        if c in ")]":
            depth += 1
        elif c in "([":
            if depth:
                depth -= 1
                continue
            if c == "(":
                m = re.search(r"([\w.]+)(?:\[[^\[\]]*\])?\s*$", s[:k])
                ctor = s[k + 1:].lstrip().startswith("unsafe_from_address=")
                name = "UnsafePointer" if ctor else (m.group(1).split(".")[-1] if m else "")
                names.append((k, name) if at else name)
    return names


def _held_by_the_call(s, name, start):
    """Whether NAME itself (bare, positional or keyword) is an argument of a call that encloses the derivation at
    START: the callee borrows NAME, so it lives until that call returns (`Python.tuple(store, addr(store))`,
    `KmArray(value, Int(py=classical_address(value)))`)."""
    opens = {k for k, c in _enclosing_calls(s, start, at=True) if c not in _CONVERT}
    if not opens:
        return False
    for m in re.finditer(r"(?<![\w.])" + re.escape(name) + r"\b(?=\s*[,)])", s):
        if not re.search(r"(?:[(,]|[^=!<>]=)\s*$", s[:m.start()]):
            continue
        inner = next(((k, c) for k, c in _enclosing_calls(s, m.start(), at=True) if c not in _CONVERT), None)
        if inner and inner[0] in opens:
            return True
    return False


def _ctor_holder(s, name, types):
    """FREED USE (2026-12-04): Q of `var Q = T(..., Int(name.unsafe_ptr()), ...)` when an untracked derivation of
    NAME is a direct argument of that constructor (only conversions between) and T stores that argument in a field
    (a `@fieldwise_init` struct, or an `__init__` that assigns the parameter to `self.<field>`): Q keeps the address,
    so NAME must outlive Q and every name built from Q (`var w = q.write()`). None otherwise: a constructor that
    reads the address on the spot (GPCAccuracyProgram copies both code arrays into its arena) holds nothing."""
    cm = _CTOR_VAR.match(s)
    if not cm or cm.group(1) in (name, "_"):
        return None
    held = types.get("holds", {}).get(cm.group(2))
    if not held:
        return None
    k = s.index("(", cm.end() - 1)
    off = k + 1
    for idx, part in enumerate(_top_split(s[k + 1:_close(s, k) - 1])):
        kw = re.match(r"\s*(\w+)\s*=(?!=)", part)
        for m in re.finditer(r"(?<![\w.])" + re.escape(name) + r"\b", part):
            inner = [c for c in _enclosing_calls(s, off + m.start()) if c not in _CONVERT]
            if inner == [cm.group(2)] and (held == "*" or (kw.group(1) if kw else str(idx)) in held):
                return cm.group(1)
        off += len(part) + 1
    return None


def _holder_use(s, n):
    """Whether statement S uses the FREED USE holder N as a whole (`run(q)`, `q.write()`, `var r = q^`), not only
    reads or writes its fields (`gamma = request.gamma`, `q.cressie = 1`)."""
    return any(not re.match(r"\s*\.\s*\w+\b(?!\s*[\[(])", s[m.end():])
               for m in re.finditer(r"(?<![\w.])" + re.escape(n) + r"\b", s))


def _arg_span(s, p):
    """The text of the argument (of the innermost enclosing call that is not a conversion) that holds position P:
    an any-origin pointer built around an address (`MutPointer[T, MutAnyOrigin](unsafe_from_address=Int(..))`)
    keeps the value alive like any other any-origin pointer."""
    lo, depth = 0, 0
    for k in range(p - 1, -1, -1):
        c = s[k]
        if c in ")]":
            depth += 1
        elif c in "([":
            if depth:
                depth -= 1
                continue
            m = re.search(r"([\w.]+)(?:\[[^\[\]]*\])?\s*$", s[:k]) if c == "(" else None
            ctor = s[k + 1:].lstrip().startswith("unsafe_from_address=")
            if c == "(" and not ctor and (m.group(1).split(".")[-1] if m else "") not in _CONVERT:
                lo = k + 1
                break
        elif c == "," and depth == 0:
            lo = k + 1
            break
    hi, depth = len(s), 0
    for k in range(p, len(s)):
        c = s[k]
        if c in "([":
            depth += 1
        elif c in ")]":
            if depth == 0:
                hi = k
                break
            depth -= 1
        elif c == "," and depth == 0:
            hi = k
            break
    return s[lo:hi]


def _helper_call(s, p, end, helpers):
    """Start of the helper call in S that carries an address of the name at S[P:END] (module docstring, HELPERS
    THAT CARRY AN ADDRESS), or None: the name is a whole argument of a free helper or struct constructor at a carried
    position (or keyword), or the receiver of a method helper (`x.addr()`)."""
    mm = re.match(r"\s*\.\s*(\w+)\s*(?:\[[^\[\]]*\])?\s*\(", s[end:])
    if mm:
        # FREED USE (2026-12-04): a receiver whose struct is known (`var w = q.write()`, `w: Words`) is decided by
        # that struct's method, not by the name across files (`address` is a carrier on 41 structs, plain on 6)
        owner = helpers.get("__ltypes__", {}).get(s[p:end])
        types = helpers.get("__types__")
        verdict_ = types["smeth"].get(owner + "." + mm.group(1)) if owner and types else None
        if verdict_ is not None:
            return p if verdict_ == "untracked" else None
    if mm and helpers.get("meth:" + mm.group(1)) == "untracked" and mm.group(1) not in helpers.get("__methno__", ()):
        return p
    inner = _enclosing_calls(s, p, at=True)
    if not inner:
        return None
    k = inner[0][0]
    cm = re.search(r"(?<![\w.])(\w+)(?:\[[^\[\]]*\])?\s*$", s[:k])
    if not cm or helpers.get(cm.group(1)) != "untracked":
        return None
    args = helpers.get("args:" + cm.group(1), frozenset({0}))
    parts = _top_split(s[k + 1:_close(s, k) - 1])
    off = k + 1
    for idx, part in enumerate(parts):
        if off <= p < off + len(part):
            kw = re.match(r"\s*(\w+)\s*=(?!=)\s*(.*?)\s*$", part)
            if kw:
                ok = kw.group(2) == s[p:end] and kw.group(1) in args
            else:
                ok = part.strip() == s[p:end] and idx in args
            return cm.start(1) if ok else None
        off += len(part) + 1
    return None


_READ_NEXT = re.compile(r"\s*(?:\[|\.(?:unsafe_load|load|unsafe_get)\b)")


def _read_on_spot(s, start):
    """Whether the pointer that starts at S[START] (a helper call, an owner's chain, `Pointer(to=`) is read on the
    spot: indexed or loaded right after the call or after a conversion around it
    (`_I32P(unsafe_from_address=Int(a.unsafe_ptr()))[i]`, `xseq_f32p(state)[k]`). A value is read, no pointer
    outlives the statement."""
    m = re.match(r"\w+(?:\[[^\[\]]*\])?", s[start:])
    i = start + (m.end() if m else 0)
    if i < len(s) and s[i] == "(" and _READ_NEXT.match(s, _close(s, i)):
        return True
    for k, cname in _enclosing_calls(s, start, at=True):
        if cname not in _CONVERT:
            break
        if _READ_NEXT.match(s, _close(s, k)):
            return True
    return False


def derivation(s, name, helpers):
    """(kind, sink, via) of the first pointer derivation of NAME in statement S, or None. kind: untracked, any,
    tracked; sink: call, held (NAME itself is an argument of the call), return, assign; via: pyaddr (a data
    address helper) or ptr. A pointer read on the spot (`x.unsafe_ptr()[i]`, `.unsafe_load(`) and a
    pointer into what X points at (`x[].field.unsafe_ptr()`: X is a pointer, not the owner) are not derivations."""
    for m in re.finditer(r"(?<![\w.])" + re.escape(name) + r"\b(?!=)", s):
        p, kind, via = m.start(), None, "ptr"
        before = s[:p]
        if s[m.end():].startswith("[]"):
            continue
        am = _PYADDR.search(before)
        via_helper = _helper_call(s, p, m.end(), helpers)
        if via_helper is not None:
            kind, start = "untracked", via_helper
            hn = re.match(r"\w+", s[start:])
            if hn and "pyaddr:" + hn.group(0) in helpers:
                via = "pyaddr"  # a helper over a Python data address: the data-address exceptions apply
        elif am and am.group(1) not in helpers.get("__noaddr__", ()) and _PYADDR_ARG.match(s, m.end()):
            # a data address of X (or of a field of X): no origin, whatever pointer is built around it
            kind, start, via = "untracked", am.start(1), "pyaddr"
        else:
            to = re.search(r"\b(?:Unsafe)?Pointer(?:\[[^\[\]]*\])?\(\s*to=$", before)
            start = to.start() if to else p
            end = _chain_end(s, s.index(")", m.end()) + 1) if to and ")" in s[m.end():] else _chain_end(s, m.end())
            chain = s[start:end]
            # `x.unsafe_origin_cast[...]` alone: X is already a pointer and owns nothing
            if not to and not re.search(r"\.unsafe_ptr\b", chain):
                continue
            if _READ.search(chain):
                continue
            arg = _arg_span(s, start)
            for alias, akind in helpers.items():
                if alias.startswith("alias:") and re.search(r"\b" + alias[6:] + r"\b", arg):
                    arg += " " + ("AnyOrigin" if akind == "any" else "")
            if "UntrackedOrigin" in chain:
                kind = "untracked"
            elif re.search(r"(?:\bU?Int\(|unsafe_from_address=)\s*$", s[:start]):
                # an ADDRESS of X (`Int(x.unsafe_ptr())`) has no origin, so an any-origin pointer built around it
                # (`MutPointer[T, MutAnyOrigin](unsafe_from_address=Int(x.unsafe_ptr()))`) keeps nothing alive
                # either: the same shape as the Python data address of partial_walk (module docstring, ANY-ORIGIN
                # AROUND AN ADDRESS)
                kind = "untracked"
                if re.search(r"AnyOrigin|as_unsafe_any_origin", arg):
                    via = "anyaddr"
            elif re.search(r"AnyOrigin|as_unsafe_any_origin", arg):
                kind = "any"
            else:
                kind = "tracked"
        if _read_on_spot(s, start):
            continue
        if re.search(r"[=!<>]=|\bis\b", _arg_span(s, start)):
            continue  # an address compared (`a == Int(py=classical_address(view))`): nothing reads through it
        calls = [c for c in _enclosing_calls(s, start) if c not in _CONVERT]
        if calls and calls[0] in _COMPARE:
            continue  # an address compared by an assertion: nothing reads through it
        if calls:
            sink = "held" if _held_by_the_call(s, name, start) else "call"
        elif re.match(r"^\s*return\b", s):
            sink = "return"
        else:
            sink = "assign"
        return kind, sink, via
    return None


def scan_text(path, text, helpers):
    """[finding dict] of one file."""
    lines = text.splitlines()
    stmts = statements(lines)
    out, seen = [], set()
    drains = helpers.get("__drains__")
    if drains is None:
        drains = close_drains((k[6:] for k in helpers if k.startswith("drain:")), [helpers.get("__calls__", {})])
    drain_call = _drain_call(drains) if "enqueue_copy" in text else None
    if "__methno__" not in helpers:
        helpers = dict(helpers, __methno__=frozenset(k[7:] for k in helpers if k.startswith("methno:")))
    if "__noaddr__" not in helpers:
        helpers = dict(helpers, __noaddr__=frozenset(k[7:] for k in helpers if k.startswith("noaddr:")))
    types = helpers.get("__types__") or merge_types([helpers])
    helpers = dict(helpers, __types__=types)
    # the statements worth a derivation check: one alternation per file (the helper names, the carrier methods)
    calls = {h for h, v in helpers.items() if v == "untracked" and ":" not in h and not h.startswith("__")}
    meth_names = {h[5:] for h, v in helpers.items() if v == "untracked" and h.startswith("meth:")} | {
        k.split(".", 1)[1] for k, v in types["smeth"].items() if v == "untracked"}
    alts = [r"(?<![\w.])(?:" + "|".join(sorted(map(re.escape, calls))) + r")\("] if calls else []
    alts += [r"\.(?:" + "|".join(sorted(map(re.escape, meth_names))) + r")\("] if meth_names else []
    calls_rx = re.compile("|".join(alts)) if alts else None
    for fname, a, b in functions(lines):
        body = [(i, j, s) for (i, j, s) in stmts if a < i < b or (i == a)]
        if not body:
            continue
        helpers["__ltypes__"] = local_types(body, types)
        indent = [len(lines[i]) - len(lines[i].lstrip()) for (i, _, _) in body]
        n_body = len(body)

        def block_end(k):
            """First statement after K's block (the statements indented deeper than K that follow it)."""
            for q in range(k + 1, n_body):
                if indent[q] <= indent[k]:
                    return q
            return n_body

        def scope_end(k):
            """End of the scope a `var` declared at K lives in: the first later statement indented less."""
            for q in range(k + 1, n_body):
                if indent[q] < indent[k]:
                    return q
            return n_body

        idents = [set(_IDENT.findall(s)) if k else set() for k, (_, _, s) in enumerate(body)]
        hot = [bool(_HOT.search(s)) or bool(calls_rx and calls_rx.search(s)) for (_, _, s) in body]
        loops = [k for k, (_, _, s) in enumerate(body) if _LOOP.match(s)]
        decls = {}  # name -> [(declaration statement, scope end)]
        for v in _PARAM_VAR.findall(body[0][2]):
            decls.setdefault(v, []).append((0, n_body))
        for k in range(1, n_body):
            for v in _VAR.findall(body[k][2]):
                decls.setdefault(v, []).append((k, scope_end(k)))
        decls.pop("self", None)
        # PythonObject locals that only alias what a borrowed parameter holds (`var v = fields["_w"]`,
        # `py_item(fields, k)`): the caller's object keeps the data, so a data address of v outlives v
        sig = body[0][2]
        borrowed = {n for n in re.findall(r"[(,]\s*(?:(?:mut|read|ref)\s+)?(\w+)\s*:", sig)} - set(
            _PARAM_VAR.findall(sig)) - {"self"}
        aliases = set()
        if borrowed:
            getters = helpers.get("__getters__")
            if getters is None:
                getters = frozenset(k[7:] for k in helpers if k.startswith("getter:"))
            get_rx = "|".join(["py_(?:item|get|getattr)"] + sorted(map(re.escape, getters)))
            looked = r"(?:(?:{p})\s*(?:\[|\.\w+\s*$)|(?<![\w.])(?:{g})\(\s*(?:{p})\s*,)".format(
                p="|".join(map(re.escape, sorted(borrowed))), g=get_rx)
            for v, scopes in decls.items():
                if len(scopes) == 1 and scopes[0][0] > 0 and re.search(
                        r"(?<![\w.])var\s+" + re.escape(v) + r"\s*(?::[^=]*)?=\s*" + looked, body[scopes[0][0]][2]) \
                        and not any(re.match(r"^\s*" + re.escape(v) + r"\s*=(?!=)", t) for (_, _, t) in body):
                    aliases.add(v)
        # ... and PythonObject locals the function hands to a holder (`py_call(keep.append, x)`, `door.keep(x)`,
        # `py_setattr(array, "_store", x)`, `py_call(set_store, result, x)`): the holder keeps the data
        holders = {}  # name -> statements that hand it to a holder
        for q in range(1, n_body):
            t = body[q][2]
            fm = _FIELD_STORE.match(t)
            if fm:  # `pin.owner = codes`: the field holds it
                holders.setdefault(fm.group(1), []).append(q)
            if _HOLDER.search(t):
                for m in _BARE_ARG.finditer(t):
                    inner = _enclosing_calls(t, m.start(1))
                    if inner and inner[0] in _HOLDS:
                        holders.setdefault(m.group(1), []).append(q)

        def held(x, k, upto):
            """Whether a holder statement for X runs on every path to K (in a block that encloses K, X not rebound
            in between), or runs unconditionally after K and before UPTO (the pointer's last use): X lives until
            the holder takes it, and the holder (a function-scope list, field or object) keeps it after."""
            for q in holders.get(x, ()):
                if q < k and all(indent[r] >= indent[q] for r in range(q + 1, k + 1)) and not any(
                        re.match(r"^\s*" + re.escape(x) + r"\s*=(?!=)", body[r][2]) for r in range(q + 1, k)):
                    return True
                if k < q <= upto and q in reachable(k) and indent[q] <= indent[k] and all(
                        indent[r] >= indent[q] for r in range(k, q + 1)):
                    return True
            return False

        def uses(n, lo, hi):
            return [k for k in range(max(lo, 1), hi) if n in idents[k]]

        def scope_of(n, k):
            """(declaration, scope end) of the NAME visible at statement K, or None."""
            best = None
            for d, e in decls.get(n, ()):
                if d <= k < e and (best is None or d >= best[0]):
                    best = (d, e)
            return best

        def effective_last(d, last):
            """LAST extended to the end of every loop that encloses it and began after the declaration D: the
            value lives across the back edge."""
            eff = last
            for h in loops:
                if d < h <= last < block_end(h):
                    eff = max(eff, block_end(h) - 1)
            return eff

        reach_memo = {}

        def reachable(k):
            """The statements a run can reach after K without leaving the function: a `return`/`raise` in K's
            block or an enclosing one ends the path, the `elif`/`else` siblings of a branch K is in are skipped
            (module docstring, LAST USE ON THE PATH). Loops are left to effective_last."""
            if k in reach_memo:
                return reach_memo[k]
            tries, low = [], indent[k]  # indents of the `try:` headers around K: a `raise` inside goes to except
            for q in range(k - 1, 0, -1):
                if indent[q] < low:
                    low = indent[q]
                    if _TRY.match(body[q][2]):
                        tries.append(low)
            got, cur, q = set(), indent[k], k + 1
            while q < n_body:
                ind = indent[q]
                if ind < cur:
                    cur = ind
                    if _SIBLING.match(body[q][2]):
                        while q < n_body and indent[q] == cur and _SIBLING.match(body[q][2]):
                            q = block_end(q)
                        continue
                got.add(q)
                t = body[q][2]
                if ind <= cur and _END.match(t) and not (t.lstrip().startswith("raise") and
                                                         any(ti < cur for ti in tries)):
                    break
                q += 1
            reach_memo[k] = got
            return got

        # sub-buffer views (`var wv = s.view(j)`, `buf.create_sub_buffer[...]`, never rebound): the memory belongs
        # to the buffer viewed, which outlives the view; the view's end frees nothing
        subviews = helpers.get("__subviews__")
        if subviews is None:
            subviews = frozenset(k[8:] for k in helpers if k.startswith("subview:"))
        view_rx = re.compile(r"=\s*[\w.\[\]]+\.(?:" + "|".join(["create_sub_buffer"] + sorted(
            map(re.escape, subviews))) + r")\s*[\[(]")
        for v, scopes in list(decls.items()):
            if len(scopes) == 1 and scopes[0][0] > 0 and view_rx.search(body[scopes[0][0]][2]) and not any(
                    re.match(r"^\s*" + re.escape(v) + r"\s*=(?!=)", t) for (_, _, t) in body):
                decls.pop(v)
        for x, scopes in sorted(decls.items()):
            for d, e in scopes:
                ux = uses(x, d, e)
                if not ux:
                    continue
                for k in ux:
                    if not hot[k]:
                        continue
                    s = body[k][2]
                    found = derivation(s, x, helpers)
                    if not found:
                        continue
                    kind, sink, via = found
                    on_path = reachable(k)
                    later = [q for q in ux if q > k and q in on_path]
                    last_x = later[-1] if later else k
                    moved = re.search(r"(?<![\w.])" + re.escape(x) + r"\^", body[last_x][2]) and not re.match(
                        r"^\s*_\s*=\s*" + re.escape(x) + r"\^\s*$", body[last_x][2])
                    eff_x = effective_last(d, last_x)
                    bad, why, upto = False, "", k
                    target = None
                    if sink == "assign":
                        am = _ASSIGN.match(s)
                        if am and am.group(1) not in (x, "_"):  # `_ = f(...)` discards the address
                            target = am.group(1)
                    elif sink == "call" and kind == "untracked":
                        target = _ctor_holder(s, x, types)
                    if target:
                        holder = sink == "call"
                        names, frontier, p_last = {target}, [target], k
                        while frontier:  # names assigned from the pointer after the derivation
                            n = frontier.pop()
                            sc = scope_of(n, k) or (d, e)
                            for q in uses(n, k + 1, sc[1]):
                                if q not in on_path or _KEEP.match(body[q][2]) or _only_compared(body[q][2], n):
                                    continue  # `_ = p` (a keep-alive) or `p == q`: no read through the pointer
                                if holder and not _holder_use(body[q][2], n):
                                    continue  # `gamma = request.gamma`: a field of the holder, not its address
                                p_last = max(p_last, q)
                                bm = _ASSIGN.match(body[q][2])
                                if bm and bm.group(1) not in names and bm.group(1) not in (n, "_") and \
                                        _carries(body[q][2], n):
                                    names.add(bm.group(1))
                                    frontier.append(bm.group(1))
                        upto = p_last
                        if p_last > eff_x:
                            bad, why = True, f"pointer {target} used at line {body[p_last][0] + 1}"
                    if not bad and sink in ("call", "return") and k == last_x and eff_x == last_x and not any(
                            d < h <= last_x < block_end(h) for h in loops):
                        # (a use inside a loop that began after the declaration: the value lives across the back
                        # edge and dies at the loop's exit, after the call, even when the call ends the body)
                        bad, why = True, ("freed before the call reads it" if sink == "call" else "returned")
                    if kind != "untracked" or moved or (via == "pyaddr" and (x in aliases or held(x, k, upto))):
                        bad = False
                    key = (x, body[k][0])
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(dict(path=path, line=body[k][0] + 1, function=fname, local=x, kind=kind, sink=sink,
                                    last_use=body[last_x][0] + 1, fails=bad, why=why))
        if "enqueue_copy" in text:
            out.extend(_queued(path, fname, body, idents, effective_last, drain_call, seen))
            if path.startswith(KIT_DIR) and path != KIT:
                out.extend(_own_copies(path, fname, body))
    return out


def _queued(path, fname, body, idents, effective_last, drain_call, seen):
    """The FREED BEFORE THE DRAIN findings of one function (module docstring)."""
    out, n_body = [], len(body)
    copies = [q for q in range(1, n_body) if "enqueue_copy" in body[q][2]]
    if not copies:
        return out
    drain = [bool(_SYNC.search(s)) or bool(drain_call and drain_call.search(s)) for (_, _, s) in body]
    ptrs = {}  # owner -> pointer names (`var p = x.unsafe_ptr()`)
    for q in range(1, n_body):
        pm = _PTR_OF.match(body[q][2])
        if pm:
            ptrs.setdefault(pm.group(2), set()).add(pm.group(1))
    for d in range(1, n_body):
        s = body[d][2]
        for rx, kind in ((_PIN, "pinned"), (_LST, "list")):
            m = rx.search(s)
            if not m:
                continue
            x = m.group(1)
            uses = [q for q in range(d + 1, n_body) if x in idents[q]]
            if not uses:
                continue
            if any(re.search(r"(?<![\w.])" + re.escape(x) + r"\^", body[q][2]) and not _KEEP.match(body[q][2])
                   for q in uses):
                continue  # moved into a holder, a field or the return value: the new owner keeps it
            aliases = sorted(ptrs.get(x, ()))
            alias_rx = ("|".join(map(re.escape, aliases))) if aliases else None
            queued = []
            for q in copies:
                if q <= d:
                    continue
                t = body[q][2]
                if alias_rx and re.search(r"\b(?:src|dst)_ptr\s*=\s*(?:" + alias_rx + r")\b", t):
                    queued.append(q)
                elif kind == "pinned" and x in idents[q]:
                    queued.append(q)
                elif kind == "list" and re.search(r"\bsrc_ptr\s*=\s*" + re.escape(x) + r"\b", t):
                    queued.append(q)
            if not queued:
                continue
            alias_uses = [q for p in aliases for q in range(d + 1, n_body) if p in idents[q]]
            last = effective_last(d, max(uses + alias_uses))
            first = queued[-1]
            if any(drain[q] for q in range(first, last + 1)):
                continue
            nxt = next((q for q in range(last + 1, n_body) if drain[q]), None)
            # its own key: the pointer pass above records (x, line) for the same enqueue_copy line as a tracked,
            # passing finding, and sharing that key dropped every queued finding
            key = (x, body[first][0], "queued")
            if key in seen:
                continue
            seen.add(key)
            where = f"the drain at line {body[nxt][0] + 1}" if nxt is not None else "a drain (none follows in it)"
            out.append(dict(path=path, line=body[first][0] + 1, function=fname, local=x, kind="queued",
                            sink="enqueue_copy", last_use=body[last][0] + 1, fails=True,
                            why=f"the enqueue_copy at line {body[first][0] + 1} still reads it; put `_ = {x}^` "
                                f"after {where}"))
    return out


def _own_copies(path, fname, body):
    """The OWN-COPY findings of one function of a check under checks/native_tests/ (module docstring)."""
    out = []
    pinned = {m.group(1) for (_, _, s) in body[1:] for m in [_PIN.search(s)] if m}
    for q in range(1, len(body)):
        s = body[q][2]
        if "enqueue_copy" not in s:
            continue
        m = _OWN_PTR.search(s)
        if m:
            source = (_IDENT.findall(m.group(1)) or ["host"])[-1]
        else:
            b = _OWN_BUF.search(s)
            if not b or b.group(1) not in pinned:
                continue
            source = b.group(1)
        out.append(dict(path=path, line=body[q][0] + 1, function=fname, local=source, kind="own-copy",
                        sink="enqueue_copy", last_use=body[q][0] + 1, fails=True,
                        why="a check enqueues no host-to-device copy itself: call " + KIT))
    return out


def _only_compared(s, n):
    """Whether every use of the name N in statement S is an operand of a comparison (`require(at == base, ...)`)."""
    hits = [m.start() for m in re.finditer(r"(?<![\w.])" + re.escape(n) + r"\b", s)]
    return bool(hits) and all(re.search(r"[=!<>]=|\bis\b", _arg_span(s, h)) for h in hits)


def _carries(s, n):
    """Whether assignment S copies the pointer N into its target (`q = n + 4`, `[n, m]`,
    `MutPointer(unsafe_from_address=n)`), not a value a call computed from it."""
    rhs = s[_ASSIGN.match(s).end():]
    off = len(s) - len(rhs)
    for m in re.finditer(r"(?<![\w.])" + re.escape(n) + r"\b", rhs):
        if _READ_NEXT.match(rhs, m.end()) or _read_on_spot(s, off + m.start()):
            continue  # a value read through the pointer, not the pointer
        if not [c for c in _enclosing_calls(s, off + m.start()) if c not in _CONVERT]:
            return True
    return False


def _scan_many(items):
    return [f for path, text, helpers in items for f in scan_text(path, text, helpers)]


def _helper_pass(items):
    return [(path, helpers_of(text)) for path, text in items]


#: the Mojo import root (2026-12-09): a file under src/ is named import-root-relative (`core/x.mojo`), as the allow lists
#: and the messages name it and as its imports resolve; a file outside it keeps its repository path
SRC_PREFIX = "src/"


def import_rel(path):
    """PATH (repository-relative) as these audits name it: import-root-relative under src/, else unchanged."""
    return path[len(SRC_PREFIX):] if path.startswith(SRC_PREFIX) else path


def read_files(root=ROOT, commit=None):
    """[(path, text)] of every tracked .mojo file in ROOT's work tree, or of COMMIT's blobs; each path as import_rel
    names it."""
    if commit is None:
        names = subprocess.run(["git", "ls-files", "-z", "--", "*.mojo"], cwd=str(root), capture_output=True,
                               check=True).stdout.decode().split("\0")
        return [(import_rel(n), (Path(root) / n).read_text(errors="replace")) for n in names
                if n and (Path(root) / n).is_file()]
    listing = subprocess.run(["git", "ls-tree", "-r", "-z", commit], cwd=str(root), capture_output=True,
                             check=True).stdout.decode().split("\0")
    rows = [r.split("\t", 1) for r in listing if r.endswith(".mojo") and " blob " in r]
    shas = [(meta.split()[2], path) for meta, path in rows]
    proc = subprocess.run(["git", "cat-file", "--batch"], cwd=str(root), check=True, capture_output=True,
                          input="".join(f"{sha}\n" for sha, _ in shas).encode())
    data, pos, out = proc.stdout, 0, []
    for _, path in shas:
        header_end = data.index(b"\n", pos)
        size = int(data[pos:header_end].split()[2])
        out.append((import_rel(path), data[header_end + 1:header_end + 1 + size].decode(errors="replace")))
        pos = header_end + 1 + size + 1
    return out


def _module_file(path, module):
    """The repo path of MODULE imported from PATH (`a.b` -> a/b.mojo; `.b` relative to PATH's directory)."""
    if module.startswith("."):
        base = Path(path).parent
        dots = len(module) - len(module.lstrip("."))
        for _ in range(dots - 1):
            base = base.parent
        rel = base / module.lstrip(".").replace(".", "/")
    else:
        rel = Path(module.replace(".", "/"))
    return rel.as_posix() + ".mojo"


def _chunks(items, n):
    return [items[i::n] for i in range(n) if items[i::n]]


_IMPORT = re.compile(r"^\s*from\s+(\S+)\s+import\s+(\([^)]*\)|[^\n]+)", re.M)


def _imported(path, text, per_file):
    """The helper entries (untracked helpers with their carried arguments, pointer aliases) that TEXT imports from
    the scanned modules in PER_FILE (`from m import a, b`, a parenthesized list over lines, or `*`)."""
    got = {}
    for m in _IMPORT.finditer(text):
        target = _module_file(path, m.group(1))
        source = per_file.get(target)
        if source is None and not m.group(1).startswith("."):  # a sibling module on the include path
            source = per_file.get((Path(path).parent / Path(target)).as_posix(), {})
        source = source or {}
        names = re.findall(r"\w+", m.group(2))
        if "*" in m.group(2):
            names = [k for k in source if ":" not in k] + [k.split(":", 1)[1] for k in source
                                                             if k.startswith(("alias:", "ualias:"))]
        for name in names:
            if source.get(name) == "untracked":
                got[name] = "untracked"
                got["args:" + name] = source.get("args:" + name, frozenset({0}))
                if "pyaddr:" + name in source:
                    got["pyaddr:" + name] = 1
            for pre in ("alias:", "ualias:"):
                if pre + name in source:
                    got[pre + name] = source[pre + name]
    return got


def _helper_pass_seeded(items):
    return [(path, helpers_of(text, seed)) for path, text, seed in items]


def merge_types(helper_dicts):
    """FREED USE receiver typing over every file's helpers: {'smeth': {S.m: untracked|plain}, 'sret': {S.m: T},
    'mret': {m: T} (when every struct's m returns the same T), 'structs': {S}}. A struct method name defined twice
    with different verdicts or return types (two structs of one name) is left out: the caller falls back to the
    by-name rule."""
    smeth, sret, bad_m, bad_r, structs, holds, fret = {}, {}, set(), set(), set(), {}, {}
    for h in helper_dicts:
        for k, v in h.items():
            if k.startswith("smeth:"):
                if smeth.setdefault(k[6:], v) != v:
                    bad_m.add(k[6:])
            elif k.startswith("sret:"):
                if sret.setdefault(k[5:], v) != v:
                    bad_r.add(k[5:])
            elif k.startswith("fret:"):
                fret.setdefault(k[5:], set()).add(v)
            elif k.startswith("struct:"):
                structs.add(k[7:])
            elif k.startswith("holds:"):
                cur = holds.get(k[6:], set())
                holds[k[6:]] = "*" if "*" in (v, cur) else cur | set(v.split(","))
    for k in bad_m:
        smeth.pop(k)
    for k in bad_r:
        sret.pop(k)
    by_name = {}
    for k, v in sret.items():
        by_name.setdefault(k.split(".", 1)[1], set()).add(v)
    mret = {m: next(iter(v)) for m, v in by_name.items() if len(v) == 1}
    fret = {f: next(iter(v)) for f, v in fret.items() if len(v) == 1}
    return {"smeth": smeth, "sret": sret, "mret": mret, "fret": fret, "structs": frozenset(structs), "holds": holds}


_TYPED_PARAM = re.compile(r"[(,]\s*(?:(?:mut|read|var|owned|ref|deinit)\s+)?(\w+)\s*:\s*([A-Za-z_]\w*)")
_TYPED_VAR = re.compile(r"^\s*var\s+(\w+)\s*:\s*([A-Za-z_]\w*)")
_CTOR_VAR = re.compile(r"^\s*(?:var\s+)?(\w+)\s*=\s*([A-Za-z_]\w*)\s*(?:\[[^\[\]]*\])?\s*\(")
_METH_VAR = re.compile(r"^\s*(?:var\s+)?(\w+)\s*=\s*(\w+)\s*\.\s*(\w+)\s*(?:\[[^\[\]]*\])?\s*\(")


def local_types(body, types):
    """{local: struct name} of a function BODY [(i, j, statement)], the def first: typed parameters, `var x: T`,
    `var x = T(...)`, `var x = f(...)` through f's return type, and `var x = y.m(...)` through the return type of m
    on y's struct (or m's one return type)."""
    structs, out = types["structs"], {}
    for n, t in _TYPED_PARAM.findall(body[0][2]):
        if t in structs:
            out[n] = t
    for (_, _, s) in body[1:]:
        m = _TYPED_VAR.match(s)
        if m and m.group(2) in structs:
            out[m.group(1)] = m.group(2)
            continue
        m = _METH_VAR.match(s)
        if m and _close(s, s.index("(", m.end(3))) >= len(s.rstrip()):
            owner = out.get(m.group(2))
            t = types["sret"].get(owner + "." + m.group(3)) if owner else types["mret"].get(m.group(3))
            if t in structs:
                out[m.group(1)] = t
            continue
        m = _CTOR_VAR.match(s)
        if m and _close(s, s.index("(", m.end(2))) >= len(s.rstrip()):
            t = m.group(2) if m.group(2) in structs else types.get("fret", {}).get(m.group(2))
            if t in structs:
                out[m.group(1)] = t
    return out


def scan(files, workers=None):
    """[finding] over FILES [(path, text)], split across WORKERS processes (default os.cpu_count())."""
    workers = max(1, workers or os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        per_file = dict(h for part in pool.map(_helper_pass, _chunks(files, workers)) for h in part)
        call_maps = [h.pop("__calls__", {}) for h in per_file.values()]
        # helpers that wrap an imported helper (and re-exports): seed each file with what it imports and rerun its
        # helper pass, in parallel, until no file's imports change
        seeds = {}
        for _ in range(6):
            redo = []
            for path, text in files:
                seed = _imported(path, text, per_file)
                if seed and seed != seeds.get(path):
                    seeds[path] = seed
                    redo.append((path, text, seed))
            if not redo:
                break
            for path, h in (h for part in pool.map(_helper_pass_seeded, _chunks(redo, workers)) for h in part):
                h.pop("__calls__", None)
                per_file[path] = h
        drains = close_drains((k[6:] for h in per_file.values() for k in h if k.startswith("drain:")), call_maps)
        # by name across files, like the drains: a `*_address` helper of a slot index is no owner's data address
        noaddr = frozenset(k[7:] for h in per_file.values() for k in h if k.startswith("noaddr:"))
        # methods by name across files: a method name counts only when no scanned method of that name is plain
        meths = {k: "untracked" for h in per_file.values() for k, v in h.items() if k.startswith("meth:")}
        methno = frozenset(k[7:] for h in per_file.values() for k in h if k.startswith("methno:"))
        getters = frozenset(k[7:] for h in per_file.values() for k in h if k.startswith("getter:"))
        subviews = frozenset(k[8:] for h in per_file.values() for k in h if k.startswith("subview:"))
        types = merge_types(per_file.values())
        items = []
        for path, text in files:
            local = dict(per_file.get(path, {}))
            for k, v in _imported(path, text, per_file).items():
                local.setdefault(k, v)
            local.update(meths)
            local["__drains__"] = drains
            local["__noaddr__"] = noaddr
            local["__methno__"] = methno
            local["__getters__"] = getters
            local["__subviews__"] = subviews
            local["__types__"] = types
            items.append((path, text, local))
        found = [f for part in pool.map(_scan_many, _chunks(items, workers)) for f in part]
    return sorted(found, key=lambda f: (f["path"], f["line"], f["local"]))


def load_allow(text):
    """{(path, function, local): reason} of an allow-list; a line without a reason is an error."""
    allow, errors = {}, []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, reason = line.partition("#")
        parts = key.strip().split(":")
        if len(parts) != 3 or not reason.strip():
            errors.append(f"{ALLOW}:{n}: want '<path>:<function>:<local>  # <reason>'")
            continue
        allow[tuple(parts)] = reason.strip()
    return allow, errors


def verdict(found, allow):
    """(failing findings, allow-listed findings, stale allow keys)."""
    failing, allowed, used = [], [], set()
    for f in found:
        if not f["fails"]:
            continue
        key = (f["path"], f["function"], f["local"])
        if key in allow:
            allowed.append(f)
            used.add(key)
        else:
            failing.append(f)
    return failing, allowed, sorted(set(allow) - used)


def audit(root=ROOT, commit=None, workers=None, all_kinds=False, out=print):
    """Run the audit; print lines; return the exit code."""
    files = read_files(root, commit)
    if commit is None:
        p = Path(root) / ALLOW
        allow_text = p.read_text() if p.is_file() else ""
    else:
        r = subprocess.run(["git", "show", f"{commit}:{ALLOW}"], cwd=str(root), capture_output=True, text=True)
        allow_text = r.stdout if r.returncode == 0 else ""
    allow, errors = load_allow(allow_text)
    found = scan(files, workers)
    failing, allowed, stale = verdict(found, allow)
    kinds = {}
    for f in found:
        kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
    for e in errors:
        out(f"LASTUSE FAIL {e}")
    for f in failing:
        if f["kind"] == "own-copy":
            out(f"LASTUSE FAIL {f['path']}:{f['line']}: {f['local']} in {f['function']} (own-copy): {f['why']}")
            continue
        out(f"LASTUSE FAIL {f['path']}:{f['line']}: {f['local']} in {f['function']} ({f['kind']} pointer, "
            f"{f['sink']}): last named use line {f['last_use']}, {f['why']}; keep it alive (`_ = {f['local']}^`)")
    for key in stale:
        out(f"LASTUSE STALE allow line matches nothing: {':'.join(key)}")
    if all_kinds:
        for f in found:
            if not f["fails"]:
                out(f"LASTUSE INFO {f['path']}:{f['line']}: {f['local']} ({f['kind']}, {f['sink']})")
    bad = len(failing) + len(errors)
    out(f"LASTUSE {'FAIL' if bad else 'PASS'} {len(files)} .mojo files, derivations {dict(sorted(kinds.items()))}, "
        f"{len(failing)} unfixed, {len(allowed)} allow-listed, {len(stale)} stale allow line(s)")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit", default=None, help="scan this commit's blobs instead of the work tree")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--workers", type=int, default=None, help="default os.cpu_count()")
    ap.add_argument("--all-kinds", action="store_true", help="also list the tracked and any-origin derivations")
    a = ap.parse_args(argv)
    return audit(Path(a.root), a.commit, a.workers, a.all_kinds)


if __name__ == "__main__":
    sys.exit(main())
