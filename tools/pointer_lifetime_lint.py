#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""POINTER LIFETIME LINT: an address of a local that is used after the local's last named use.

    python3 tools/pointer_lifetime_lint.py [--root DIR] [--changed-since SHA] [--rule RULE ...] [--workers N]

WHY (lane w686a, 2026-12-22). Mojo frees a local at its LAST NAMED USE, after the sub-expression that names it
(AGENTS.md part 6: "A device buffer, ring or list that a view, a pointer or a queued launch still reads must be named
again after that use"). An address taken as an `Int` (or a pointer cast to an untracked origin) does not keep the
list alive, and no compiler reports the read or the write through it that follows. The class cost two box rounds:
forest_member_run.mojo `_tree_arrays` (lane w643b moved the fold into `_fold_tree_moments`, so `syy` was last named
where `syy_p` was taken; the fold wrote the root's second moment, 506.0, into the freed block's free-list word and the
C estimator smoke segfaulted in the next allocation), and scvi_member.mojo's `Float64(_F32P(...out.unsafe_ptr())[])`
(the load read the allocator's bytes). Pure Python, standard library only, no Mojo toolchain.

WHAT IS AN ADDRESS (the forms that drop the owner's origin): `Int(OWNER.unsafe_ptr())`, `Int(OWNER.f[k].unsafe_ptr())`,
`Int(Pointer(to=OWNER))` (`UnsafePointer` too), `OWNER.unsafe_ptr().unsafe_origin_cast[...]` and the helpers of ADDRESS_HELPERS
(`f5_addr(OWNER)`, core/fn_f5_shared.mojo: `Int(field.data.unsafe_ptr())`), where OWNER is a `var` of the
function's body declared before the statement (a `ref R = OWNER...` makes R an alias of OWNER). A pointer that keeps
its origin (`OWNER.unsafe_ptr()` handed on as it is) is not followed; arguments are the caller's to keep. NOT a take
(lane w697, 2026-12-23, from the triage of the second full run): `Int(OWNER.unsafe_ptr()[k])` and
`Int(OWNER.unsafe_ptr().unsafe_load(k))` (a VALUE loaded through the owner's own pointer); a take through a pointer
local, `Int(slot[].words.unsafe_ptr())` or through `ref R = slot[]...` (the storage is the pointee's: a process-lifetime
slot, a store's cell; an Optional / ArcPointer / OwnedPointer / `Pointer(to=x)` declaration is still followed).

WHERE THE ADDRESS GOES. A statement `var H = <constructor>(...)`, `H = Int(...)`, `H[k] = ...`, `H.f = ...`,
`H = [...]` or `H.append(...)` stores it in a HOLDER H (a constructor is `Int(`, a list literal, or a capitalized type
such as `_F64P(`, `MutPointer[..](`, `XlFitRequest(`; an assignment whose right side reads through the fresh address,
`T(unsafe_from_address=Int(..))[i]`, or calls a lower-case function stores a value, not the address; so does an
append of a lower-case function's value, a `String(..)` made of the bytes copies them, and a method's answer on a
constructed value, `Driver(e).fit(Request(.., addr))`, or a scalar cast of a function's answer, `Float64(f(addr))`,
is a value: lane w697). Holders
propagate: a later `var Y = H + off`, `var Y = T(unsafe_from_address=H)`, `X[k] = H`, `X.append(H)` or a list or
constructor holding H makes Y / X a holder, and a nested `def` (a closure: `host_parallelize(task, n)`) that names a
holder makes the closure's name one. A holder named inside a loop that began after the address was taken is in use
until the loop's last line. A holder's keep-alive (`_ = len(H)`, `_ = H^`) reads nothing through it: not a use. A
holder's name past the block of its `var` (the next branch's own `var addresses`, a closure's local, the next loop's
`var call`) is another variable: not a use either (`scope_end`; a `comptime` branch's body is not taken as a block).

RULES (each finding is `<path>:<line> <rule> <function>.<owner>`, the line the address is taken at):
  ptr-outlives-owner  a holder is named on a later line than the owner's last named use (`_ = len(OWNER)`,
                      `_ = OWNER^` and any other naming count; a naming inside a loop that the owner was declared
                      before lasts to the loop's end; a closure that names the owner lasts to the closure's last
                      use; a move `OWNER^` into anything but `_` hands the storage on and ends the check).
  addr-in-call        the address is used inside its own statement only (a call argument, a read) and the owner is
                      not named on any later line. Naming the owner inside the same statement does not count
                      (`f(Int(b.unsafe_ptr()), len(b))` frees b after `len(b)`, before f runs), except as a whole
                      argument of a call (`f(Int(c.unsafe_ptr()), c)`: the borrow lasts through the call).
  ptr-realloc         the owner is appended to, extended, resized, reserved, inserted into or replaced (`OWNER = `)
                      after the address was taken and before the holder's last use: the storage moves.
  queued-buffer       (lanes w697, w697b, w697c) a local device buffer handed to queued work is not named at or after
                      the function's next `synchronize()`: the queued work may read it freed. Two forms go through a
                      helper (`_queued_findings`): a pointer helper, `_p(d_x)` (defined in the file, or one of
                      POINTER_HELPERS imported into it), and a function that queues launches over the buffers it is
                      handed and returns without waiting, `gemm_nt(ctx, out, x, d_t, ..)` (LAUNCH_HELPERS). The third
                      is the DIRECT form (`_direct_findings`): a device buffer, a host buffer or a list named in the
                      `enqueue_function` / `enqueue_copy*` statement itself (`d_x.unsafe_ptr()`, `src_buf=d_x`), when
                      such a statement is its LAST naming. Modular documents why it is a defect: "Some backends free
                      a buffer's memory as soon as Mojo destroys it, even if queued work still uses it"
                      (max.modular.com/gpu/memory-management, "Keep a buffer alive until the work finishes"). NOT
                      judged by the direct form: a last naming in another function's call (it may wait inside), a
                      release before the wait (`_ = d_x^`, then `synchronize()`) and a function with no later
                      `synchronize()` (its caller waits). The check programs are judged like every file (lane w697e).
  release-no-wait     (lane w697d) a function's OWN device buffer is named by queued work that nothing waits for
                      before the function returns: no `synchronize()` and no call that waits at or after the last
                      statement handing the buffer to a queueing statement, or to a call that itself returns with work
                      queued. The caller cannot hold what it never saw, so the buffer is freed under the launch.
                      Repair: the caller's `mut` scratch argument, or a move into the result; never an added wait.
                      A buffer is a local whose declaration creates one, or the answer of a call whose own body
                      creates it (`surv_new_w(ctx, n)`, a scratch struct's constructor: `_Program.makes`), not one the
                      callee leaves behind a pointer (x_cnn `ws(ctx, slot, n)`: a view of a process-lifetime slot) nor
                      an `Int` handle (lane w697f); moved into a local list or struct it is followed there (`_kept_by`,
                      lane w697e).
                      Silent: a buffer that leaves the function (returned, moved into an argument, a field of self or
                      a pointee, consumed by a call, swapped); an argument; a view. Whether a callee waits or leaves
                      work queued is read from its own body, through every call it makes, across files (`summarize`,
                      `_Program`): a bare name by its file's definition or its import, a method by every definition
                      of that name (one that waits is enough for silence), a standard container's or pointer's
                      method (`rows.append(..)`) never as queued work. Order of lines, not paths: a wait under an
                      `if` counts as a wait, a trace's or a stage timer's too (`record_device` waits only when the
                      trace is on; a sweep of the product for buffers whose later waits could be only those,
                      lane w697e, found none). NOT
                      followed, and why: an executor or a session (a struct that keeps its context: it drains by its
                      own methods or destructor); a value a METHOD made (`k.upload(..)`, `ex.alloc(..)`: a pooled
                      block, returned to its pool, not freed); two locals swapped (which one a pointer taken before
                      the swap reaches cannot be read from the lines).
A function's nested `def`s are read as part of it (their lines are its lines). The judgement is by the order of lines
and statements, not by a type or a control-flow graph: CONSERVATIVE where a reading cannot tell (moves end the check,
borrowed arguments keep the owner, loop namings last the loop); what it cannot prove harmless it reports, and the
orchestrator lists each harmless finding in the allow list with the reason it is.

THE ALLOW LIST (tools/pointer_lifetime_lint_allow.txt): `<path>:<rule>:<function>.<owner>  # <reason>`, the form of
tools/mojo_name_lint_allow.txt (its reader and judge are this lint's). Unlisted findings fail; a line that matches
nothing is STALE and fails (in a full run; --changed-since judges stale lines of the changed files only); a line
without a reason is malformed and fails. A real defect is fixed in the source (the keep-alive `_ = len(OWNER)` past
the last read, one per call, outside every loop), never listed.

PARALLEL PLAN. The files are split across os.cpu_count() worker processes, each reading and judging its own files (a
function's lines only) and summarizing them for `release-no-wait`; the main process joins the findings, resolves the
summaries' calls across files (dictionary lookups over each function's trailing calls, no text read again) and judges
the allow list. With --changed-since every tracked file is still summarized, only the changed ones are judged.
"""
import argparse
import concurrent.futures
import functools
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import mojo_name_lint as names  # noqa: E402  (strip, _line_depths, _join_continued, tracked, read_allow, judge)
from identity_math_lint import import_rel  # noqa: E402  (src/ files named import-root-relative, as every lint)

ALLOW = "tools/pointer_lifetime_lint_allow.txt"
RULES = ("ptr-outlives-owner", "addr-in-call", "ptr-realloc", "queued-buffer", "release-no-wait")

_DEF = re.compile(r"^([ \t]*)def[ \t]+([A-Za-z_]\w*)")
_LOOP = re.compile(r"^([ \t]*)(?:comptime[ \t]+)?(?:for|while)\b")
_VAR = re.compile(r"^[ \t]*var[ \t]+([A-Za-z_]\w*)\b")
_REF = re.compile(r"^[ \t]*ref[ \t]+([A-Za-z_]\w*)[ \t]*=[ \t]*([A-Za-z_]\w*)(\[\])?")
#: an assignment: target name, its subscript / field path, the right side
_ASSIGN = re.compile(r"^[ \t]*(?:var[ \t]+)?([A-Za-z_]\w*)((?:\[[^\]]*\]|\.\w+)*)[ \t]*(?::[^=]*)?=(?!=)(.*)$", re.S)
_APPEND = re.compile(r"^[ \t]*([A-Za-z_]\w*)\.(?:append|extend|insert)\(")
#: the right side of a store that keeps an address: Int(..), a list literal, a capitalized type or pointer
_CTOR = re.compile(r"\s*(?:Int\(|\[|_?[A-Z]\w*\s*[\[(])")
#: a read or a write through a fresh address inside the expression: T(unsafe_from_address=Int(x.unsafe_ptr()))[i]
_DEREF = re.compile(r"unsafe_from_address\s*=\s*Int\([^()]*(?:\([^()]*\))?[^()]*\)\s*\)\s*\[")
_EXPR = r"([A-Za-z_]\w*)((?:\[[^\]\[]*\]|\.[A-Za-z_]\w*)*)"
#: the repository's helpers that answer a value's words as an `Int` address (core/fn_f5_shared.mojo `f5_addr(field)`:
#: `Int(field.data.unsafe_ptr())`): the same take as the spelled-out form
#: (lane w1005: survival/w64.mojo's four forms of a host list answer a pointer without the list's origin, the same take)
ADDRESS_HELPERS = ("f5_addr", "words_of", "ids_of", "floats_of", "places_of")
_HELPER = r"(?:" + "|".join(ADDRESS_HELPERS) + r")"
#: the origin-dropping address forms (group 1 / 3 / 5 / 7 the owner's name)
_TAKE = re.compile(r"(?<![\w.])Int\(\s*" + _EXPR + r"\.unsafe_ptr\(\)"
                   r"|(?<![\w.])Int\(\s*(?:Unsafe)?Pointer\(\s*to\s*=\s*" + _EXPR + r"\s*\)"
                   r"|(?<![\w.])" + _EXPR + r"\.unsafe_ptr\(\)\s*\.unsafe_origin_cast\["
                   r"|(?<![\w.])" + _HELPER + r"\(\s*" + _EXPR + r"\s*\)")
#: callees whose argument is read before the call it sits in (a whole argument of these keeps nothing alive)
SCALAR_CALLS = frozenset(("len", "Int", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64",
                          "Float16", "Float32", "Float64", "Bool", "String", "max", "min", "abs"))
#: words an assignment's target can never be (`else: x = ...` on one line is not an assignment to `else`)
KEYWORDS = frozenset(("if", "elif", "else", "for", "while", "return", "try", "except", "finally", "with", "raise",
                      "comptime", "def", "struct", "var", "ref", "pass", "break", "continue"))
#: a right side that is the owner's pointer recast to an untracked origin (`var cp = col.unsafe_ptr().unsafe_origin_cast[..]()`)
_RECAST = re.compile(r"\s*(?:[A-Za-z_][\w.\[\]]*\.unsafe_ptr\(\)\s*\.unsafe_origin_cast\[|" + _HELPER + r"\()")
#: lane w697 (2026-12-23): what follows `Int(OWNER.unsafe_ptr()` when the Int is of a VALUE loaded through the owner's
#: own (origin-carrying) pointer, `Int(h.unsafe_ptr()[k])` / `Int(h.unsafe_ptr().unsafe_load(k))`: no address is kept
#: (the drained status word, a count read back from a host buffer: about seventy findings of the second full run)
_LOADED = re.compile(r"\s*(?:\.\s*(?:unsafe_)?bitcast\s*\[[^\]]*\]\s*\(\s*\)\s*)?(?:\[|\.\s*(?:unsafe_load|load)\s*[\[(])")
#: lane w697: a String made of an address's bytes (`String(from_utf8=span)`, `String(StringSlice(..))`) copies them; it
#: holds no address
_STRING_COPY = re.compile(r"\s*String\s*\(")
#: lane w697: an appended value that is a lower-case function's answer (`out.append(score_of(h, n))`) or a String copy
#: (an address helper's answer, `f5_addr(x)`, is an address: still kept)
_VALUE_OF = re.compile(r"\s*(?!" + _HELPER + r"\s*\()(?:[a-z_]\w*|String)\s*\(")
#: lane w697: a declaration whose `[]` is an owning wrapper's value (an Optional, an ArcPointer, an OwnedPointer) or a
#: pointer to another local of the function (`UnsafePointer(to=x)`): its `X[]` path is not a pointer to storage the
#: function does not own
_OWNING_DEREF = re.compile(r"\b(?:Optional|ArcPointer|OwnedPointer|Box)\b|(?<![\w.])(?:Unsafe)?Pointer\s*\(\s*to\s*=")


def _method_value(rhs):
    """Whether a right side is a method's answer on a constructed value, `Driver(entry).fit(Request(.., addr, ..))`:
    the status or count the call answers, not the address its argument carried (lane w697)."""
    m = re.match(r"\s*_?[A-Z]\w*\s*(?:\[[^\]]*\]\s*)?\(", rhs)
    if not m:
        return False
    close = names._match_close(rhs, m.end() - 1)
    # (a pointer's own recasts and copies hand the address on: `_F64P(..).bitcast[..]()` is still a holder)
    return re.match(r"\s*\.\s*(?!(?:(?:unsafe_)?(?:bitcast|offset|ptr)|unsafe_origin_cast|address_space_cast|copy)\b)"
                    r"[A-Za-z_]\w*\s*[\[(]", rhs[close + 1:]) is not None


#: lane w697: a scalar cast of a lower-case function's answer, `Float64(order_median(p, 0, m))`,
#: `Int64(zpk2sos_unit(.., _dw(Int(ws.unsafe_ptr()))))`: a value (an address helper's answer is still an address)
_SCALAR_OF_CALL = re.compile(r"\s*(?:Int|Int8|Int16|Int32|Int64|UInt8|UInt16|UInt32|UInt64|Float16|Float32|Float64|Bool)"
                             r"\s*\(\s*(?!" + _HELPER + r"\s*\()[a-z_]\w*\s*\(")


def _value_rhs(rhs):
    """A right side that is a value even though it starts like a constructor: a String copy, a method's answer on a
    constructed value, a scalar cast of a function's answer."""
    return bool(_STRING_COPY.match(rhs) or _SCALAR_OF_CALL.match(rhs)) or _method_value(rhs)


def _stores(rhs):
    """Whether a right side (or an appended value) keeps an address it names: a constructor, a list literal or a
    pointer recast, never a String (it copies the bytes), a method's answer or a lower-case function's value."""
    return not _value_rhs(rhs) and bool(_CTOR.match(rhs) or _RECAST.match(rhs))


@functools.lru_cache(maxsize=None)
def _keep_alive(name):
    """A statement that only names `name` again (`_ = len(H)`, `_ = len(H.f)`, `_ = H^`, `_ = H.f`): the keep-alive of
    an address LIST, no read through an address it holds (lane w697)."""
    n = re.escape(name)
    return re.compile(r"^\s*_\s*=\s*(?:len\(\s*" + n + r"(?:\.\w+)*\s*\)|" + n + r"(?:\.\w+)*\s*\^?)\s*$")


@functools.lru_cache(maxsize=None)
def _word(name):
    """`name` as a value: a whole word, not a field (`x.name`)."""
    return re.compile(r"(?<![\w.])" + re.escape(name) + r"(?!\w)")


@functools.lru_cache(maxsize=None)
def _moved(name):
    return re.compile(r"(?<![\w.])" + re.escape(name) + r"\s*\^")


@functools.lru_cache(maxsize=None)
def _discarded(name):
    return re.compile(r"^\s*_\s*=\s*" + re.escape(name) + r"\s*\^\s*$")


@functools.lru_cache(maxsize=None)
def _grows(name):
    return re.compile(r"(?<![\w.])" + re.escape(name) + r"\s*(?:\.\s*(?:append|extend|resize|reserve|insert)\s*\(|\+=)"
                      r"|^\s*" + re.escape(name) + r"\s*=(?!=)")


def _indent(line):
    return len(line.expandtabs()) - len(line.expandtabs().lstrip())


def _named(text, name):
    """Whether `text` names `name` as a value (a keyword argument's `name=` is not a naming)."""
    for m in _word(name).finditer(text):
        if re.match(r"[ \t]*=(?!=)", text[m.end():]) and text[:m.start()].rstrip().endswith(("(", ",")):
            continue
        return True
    return False


def _named_besides(text, name, field):
    """`_named`, except that a read of another field of `name` (`name.state`, not a method call) is not a naming: the
    holder keeps the address in `name.field` only (lane w697: `call.params = Int(words.unsafe_ptr())`, then
    `return call.state`). The whole value (`f(call)`, `call = ..`, `call.copy()`) and `name.field` itself still are."""
    for m in _word(name).finditer(text):
        after = text[m.end():]
        if re.match(r"[ \t]*=(?!=)", after) and text[:m.start()].rstrip().endswith(("(", ",")):
            continue
        f = re.match(r"\s*\.\s*([A-Za-z_]\w*)\s*(\()?", after)
        if f and f.group(1) != field and not f.group(2):
            continue
        return True
    return False


def _bare_argument(text, name):
    """Whether `name` is a whole argument of a call in `text` (borrowed for the call: alive through it)."""
    for m in re.finditer(r"([(,])\s*" + re.escape(name) + r"\s*(?=[,)])", text):
        if m.group(1) == "(":
            callee = re.search(r"([A-Za-z_]\w*)\s*$", text[:m.start()])
            if callee and (callee.group(1) in SCALAR_CALLS or callee.group(1) in ADDRESS_HELPERS):
                continue  # (an address helper's borrow ends when it answers: `fold(words_of(sums), n)` frees sums before fold)
        return True
    return False


def _carries(text, name):
    """Whether `text` hands `name` (an address) on, not only a value read through it or one of its fields."""
    for m in _word(name).finditer(text):
        after = text[m.end():]
        if re.match(r"\s*\[", after):
            continue  # a subscript: a value read through it
        if re.match(r"\s*\.(?!\s*(?:(?:unsafe_)?bitcast|unsafe_offset|unsafe_origin_cast)\b)", after):
            continue  # a field or a method's value
        if re.match(r"[^()\[\]]*\)\s*\[", after) and "unsafe_from_address" in text[max(0, m.start() - 40):m.start()]:
            continue  # T(unsafe_from_address=name)[i]: a read through it
        return True
    return False


def _holder_of_take(stmt):
    """The local a statement holding an address take stores it in, or None (used inside the statement only)."""
    m = _ASSIGN.match(stmt)
    if m:
        target, rhs = m.group(1), m.group(3)
        if target == "_" or target in KEYWORDS or _DEREF.search(rhs):
            return None
        return target if _stores(rhs) else None
    m = _APPEND.match(stmt)
    if m and not _DEREF.search(stmt) and not (_VALUE_OF.match(stmt[m.end():]) or _value_rhs(stmt[m.end():])):
        return m.group(1)
    return None


def _derived(stmt, held):
    """The local a statement copies one of the holders `held` into (an offset, a pointer made of it, a list or a
    struct holding it), or None."""
    m = _ASSIGN.match(stmt)
    if m:
        target, rhs = m.group(1), m.group(3)
        if target == "_" or target in held or target in KEYWORDS:
            return None
        carried = [h for h in held if _carries(rhs, h)]
        if not carried:
            return None
        if (_CTOR.match(rhs) and not _value_rhs(rhs)) or any(
                re.match(r"\s*" + re.escape(h) + r"\s*(?:[-+].*)?$", rhs, re.S) for h in carried):
            return target
        return None
    m = _APPEND.match(stmt)
    if m and m.group(1) not in held:
        arg = stmt[m.end():]
        # lane w697: `out.append(f(h))` appends a lower-case function's value and `out.append(String(..h..))` a copy:
        # neither keeps the address (an offset `h + 4 * k`, a constructor or a list still does)
        if not (_VALUE_OF.match(arg) or _value_rhs(arg)) and any(_carries(arg, h) for h in held):
            return m.group(1)
    return None


def _statements(lines, depths, lo, hi):
    """[(start, end)] of the statements of lines[lo..hi] (0-based, inclusive): a line at bracket depth 0 and the
    lines that continue it."""
    out, i = [], lo
    while i <= hi:
        if not lines[i].strip():
            i += 1
            continue
        j = i
        while j + 1 <= hi and depths[j + 1] > 0:
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def _block_end(lines, depths, start, end, hi):
    """The last non-blank line of the block a header statement (start..end) opens."""
    ind, last, k = _indent(lines[start]), end, end + 1
    while k <= hi:
        t = lines[k]
        if t.strip() and depths[k] == 0 and _indent(t) <= ind:
            break
        if t.strip():
            last = k
        k += 1
    return last


def _functions(lines, depths):
    """[(name, header line, last line)] of the outermost defs (a def inside another def's body is its closure)."""
    out, n, i = [], len(lines), 0
    while i < n:
        m = _DEF.match(lines[i]) if depths[i] == 0 else None
        if not m:
            i += 1
            continue
        last = _block_end(lines, depths, i, i, n - 1)
        out.append((m.group(2), i, last))
        i = last + 1
    return out


class _Function:
    """One function's statements, loops, closures, owners and aliases."""

    def __init__(self, lines, depths, lo, hi):
        self.stmts = _statements(lines, depths, lo, hi)
        self.lines = lines
        self.text = {s: "\n".join(lines[s:e + 1]) for s, e in self.stmts}
        self.loops, self.closures, self.owners, self.aliases = [], [], {}, {}
        self.deref_aliases = set()  # `ref R = OWNER[]...`: R is reached through the pointer OWNER
        for s, e in self.stmts:
            first = lines[s]
            if _LOOP.match(first):
                self.loops.append((s, _block_end(lines, depths, s, e, hi)))
            m = _DEF.match(first)
            if m and s > lo:
                self.closures.append((s, _block_end(lines, depths, s, e, hi), m.group(2)))
            m = _VAR.match(first)
            if m and s > lo and m.group(1) not in self.owners:
                self.owners[m.group(1)] = s
        for s, _e in self.stmts:
            m = _REF.match(lines[s])
            if m and m.group(2) in self.owners:
                self.aliases[m.group(1)] = m.group(2)
                if m.group(3):
                    self.deref_aliases.add(m.group(1))

    def through_pointer(self, base, owner, path):
        """Whether the take reaches its storage through the pointer `owner` (`Int(slot[].words.unsafe_ptr())`, a
        `ref R = slot[]...` alias): the storage is the pointee's (a process-lifetime slot, a store's cell, an export
        block), which the local pointer does not own and its last naming cannot free (lane w697). Not when the owner's
        declaration is an owning wrapper or a pointer to another local (`_OWNING_DEREF`)."""
        if not (path.startswith("[]") or base in self.deref_aliases):
            return False
        return not _OWNING_DEREF.search(self.text[self.owners[owner]])

    def spread(self, base, after, intro=None):
        """`base` and every name that carries it after statement start `after`: derived holders and the closures that
        name one, to a fixed point. `intro` (when given) gets each derived holder's first carrying statement."""
        held, grown, bounds = set(base), True, {}

        def live(s):
            # the holders statement s can name: with `intro`, not past the block of a holder's `var` (scope_end)
            if intro is None:
                return held
            for h in held:
                if h in intro and h not in bounds:
                    bounds[h] = self.scope_end(h, intro[h])
            return {h for h in held if bounds.get(h) is None or s < bounds[h]}

        while grown:
            grown = False
            for s, _e in self.stmts:
                if s <= after:
                    continue
                d = _derived(self.text[s], live(s))
                if d and d not in held:
                    held.add(d)
                    grown = True
                    if intro is not None:
                        intro.setdefault(d, s)
            for cs, ce, cname in self.closures:
                if cs > after and cname not in held and any(
                        _named(self.text[s], h) for s, _e in self.stmts if cs <= s <= ce for h in live(s)):
                    held.add(cname)
                    grown = True
        return held

    def scope_end(self, name, at):
        """The first statement past the block of the `var name` that statement `at` sees (the latest one at or before
        it), or None (no such `var`: an argument, a closure; or the block runs to the function's end). Mojo's `var` is
        block-scoped: a later `name` past that block is ANOTHER variable (the next branch's own `var addresses`, a
        closure's local, the next loop's `var call`), never a use of this one (lane w697)."""
        decl = None
        pattern = re.compile(r"^[ \t]*var[ \t]+" + re.escape(name) + r"\b")
        for s, _e in self.stmts:
            if s > at:
                break
            if pattern.match(self.lines[s]):
                decl = s
        if decl is None:
            return None
        ind = _indent(self.lines[decl])
        opener = None
        for s, _e in self.stmts:
            if s >= decl:
                break
            if _indent(self.lines[s]) < ind:
                opener = s
        if opener is not None and re.match(r"^[ \t]*comptime\b", self.lines[opener]):
            return None  # a compile-time branch's body: not followed as a block of its own
        for s, _e in self.stmts:
            if s > at and _indent(self.lines[s]) < ind:
                return s
        return None

    def last_use(self, held, take_start, take_end, intro=None, fields=None):
        """The position through which the holders are in use (a line; + 0.5 when a loop that began after the take holds
        the use), or None when nothing names them after the take. With `intro` (holder -> the statement that made it
        one), a holder is not followed past the block of its `var` (`scope_end`). With `fields` (holder -> the one field
        the address was stored in, `call.params = Int(..)`), a read of ANOTHER field of it (`return call.state`) is not
        a use (`_named_besides`)."""
        bounds = {h: self.scope_end(h, intro[h]) for h in held if intro and h in intro}
        fields = fields or {}
        best = None
        for s, e in self.stmts:
            if s <= take_end:
                continue
            live = [h for h in held if bounds.get(h) is None or s < bounds[h]]
            if not any((_named_besides(self.text[s], h, fields[h]) if h in fields else _named(self.text[s], h))
                       for h in live):
                continue
            if any(_keep_alive(h).match(self.text[s]) for h in live):
                continue  # lane w697: `_ = len(H)` names the address list, it reads nothing through it
            pos = float(e)
            for ls, le in self.loops:
                if ls > take_start and ls <= s <= le:
                    pos = max(pos, le + 0.5)
            best = pos if best is None else max(best, pos)
        return best

    def owner_life(self, owner, take_start, take_end):
        """(the position through which `owner` is alive, judged from statement start `take_start` on, the line of
        that last naming, transferred): + 0.25 for a whole call argument (alive through the call), a loop's end
        + 0.75 for a naming inside a loop the owner was declared before; transferred when it is moved anywhere but
        into `_`."""
        spellings = {owner} | {a for a, o in self.aliases.items() if o == owner}
        spellings = self.spread(spellings, take_start - 1) if any(
            any(_named(self.text[s], sp) for sp in spellings) for cs, ce, _n in self.closures
            for s, _e in self.stmts if cs <= s <= ce) else spellings
        declared = self.owners[owner]
        best, best_line = float(take_end), take_end
        for s, e in self.stmts:
            if s < take_start:
                continue
            t = self.text[s]
            if not any(_named(t, sp) for sp in spellings):
                continue
            for sp in spellings:
                if _moved(sp).search(t) and not _discarded(sp).match(t):
                    return None, s, True
            if s == take_start:
                pos = float(e) + 0.25 if any(_bare_argument(t, sp) for sp in spellings) else float(take_end)
            else:
                pos = float(e) + (0.25 if any(_bare_argument(t, sp) for sp in spellings) else 0.0)
            for ls, le in self.loops:
                if declared < ls <= s <= le:
                    pos = max(pos, le + 0.75)
            if pos >= best:
                best, best_line = pos, s
        return best, best_line, False

    def grows(self, owner, after, through):
        """The first statement in (after, through] that moves the owner's storage, or None."""
        for s, _e in self.stmts:
            if after < s <= through and _grows(owner).search(self.text[s]):
                return s
        return None


def analyze(path, text):
    """The findings of one file: [(path, line, rule, name, message)] (lines 1-based)."""
    code = names.strip(names._join_continued(text))
    lines = code.split("\n")
    depths = names._line_depths(code, len(lines))
    found = []
    helper_calls = _pointer_helper_calls(code)  # the queued-buffer rule's pointer helpers, read once per file
    for fname, lo, hi in _functions(lines, depths):
        fn = _Function(lines, depths, lo, hi)
        seen = set()
        for s, e in fn.stmts:
            stmt = fn.text[s]
            for m in _TAKE.finditer(stmt):
                group = next(g for g in (1, 3, 5, 7) if m.group(g))
                base, reach = m.group(group), m.group(group + 1) or ""  # the owner and its path (`[].words`)
                owner = fn.aliases.get(base, base)
                if owner == "self" or owner not in fn.owners or fn.owners[owner] >= s or (s, owner) in seen:
                    continue
                if group == 1 and _LOADED.match(stmt, m.end()):
                    continue  # lane w697: Int() of a value loaded through the owner's own pointer, not an address
                if fn.through_pointer(base, owner, reach):
                    continue  # lane w697: the owner is a pointer; the storage is its pointee's
                seen.add((s, owner))
                life, life_line, moved = fn.owner_life(owner, s, e)
                if moved:
                    continue
                key = f"{fname}.{owner}"
                holder = _holder_of_take(stmt)
                if holder is None:
                    if life <= e:
                        found.append((path, s + 1, "addr-in-call", key,
                                      f"the address of `{owner}` is used inside the statement at line {s + 1} and "
                                      f"`{owner}` is not named after it: Mojo frees it after its last sub-expression, "
                                      f"before the call reads it (AGENTS.md part 6); name it again after the "
                                      f"statement (`_ = len({owner})`)"))
                    continue
                intro = {holder: s}
                held = fn.spread({holder}, s, intro)
                assigned = _ASSIGN.match(stmt)
                field = re.fullmatch(r"\.(\w+)", assigned.group(2)) if assigned and assigned.group(1) == holder else None
                use = fn.last_use(held, s, e, intro, {holder: field.group(1)} if field else None)
                if use is None:
                    continue
                grown = fn.grows(owner, e, int(use))
                if grown is not None:
                    found.append((path, s + 1, "ptr-realloc", key,
                                  f"`{owner}` grows or is replaced at line {grown + 1} while `{holder}` (its address, "
                                  f"taken at line {s + 1}) is used through line {int(use) + 1}: the storage moves"))
                if life < use:
                    found.append((path, s + 1, "ptr-outlives-owner", key,
                                  f"`{holder}` (an address of `{owner}`, taken at line {s + 1}) is used through line "
                                  f"{int(use) + 1}, after `{owner}`'s last named use at line {life_line + 1}: Mojo "
                                  f"frees a local at its last named use (AGENTS.md part 6); name `{owner}` again past "
                                  f"line {int(use) + 1} (`_ = len({owner})`)"))
        found.extend(_queued_findings(path, fname, fn, helper_calls))
        found.extend(_direct_findings(path, fname, fn))
    return found


#: lane w697 (2026-12-23): a file's own helpers that hand a device buffer's pointer to a launch (`def _p(mut b:
#: DeviceBuffer[DType.float32]) -> FP`, x_neighbors/iter_device.mojo; `_fp`, `_ip`, `_bp` in other families; lane w697b:
#: any name, and the parametric form `def _dp[dt: DType](mut b: DeviceBuffer[dt])`). A helper that answers an `Int` hands
#: nothing to a launch (query_x_held.mojo `_buf_addr`, whose answer is only compared; an address stored and read later
#: is the first three rules' business)
_DEVICE_HELPER = re.compile(r"^def[ \t]+(\w+)(?:\[[^\]\n]*\])?\((?:mut |read |imm )?\w+: DeviceBuffer\[[^\]]*\]\)\s*->"
                            r"(?!\s*Int\b)", re.M)
#: lane w697b: the pointer helpers other files import (x_decomp/device.mojo `_p`, x_ann/pq_launch_words.mojo `_dp`,
#: tokenizer/gpu/bpe_gpu.mojo `_p8` / `_p32` / `_p64`): judged in a file that imports the name
POINTER_HELPERS = ("_p", "_dp", "_p8", "_p32", "_p64")
_IMPORTED = re.compile(r"^[ \t]*from[ \t]+\S+[ \t]+import[ \t]+(\([^)]*\)|[^\n]+)", re.M)
#: lane w697b (2026-12-22): the functions that QUEUE launches over the device buffers they are handed and return
#: without waiting, each read whole and every caller with it (~/mojolearn-evidence/w697/triage.tsv). The contract is
#: gemm_identical.mojo `identical_gemm_into`'s: "nothing here waits, and the caller must keep every buffer alive past
#: its own ctx.synchronize()". A helper that waits before it returns (pca_transform, _column_variance, _svd_on) is not
#: one. A new queue-only helper over a caller's DeviceBuffer gets its name here in the change that adds it.
LAUNCH_HELPERS = frozenset((
    # gemm/, decomposition/, glm/, x_decomp/
    "identical_gemm_into", "gemm_nt", "gemm_tn", "gemm_tn_splitk_into", "gemm_tn_via_transpose", "afn_gemm_bf16_into",
    "afn_gemm_bf16_bits_into", "qntm_tiled_into", "ts_pack_device",
    # cluster/
    "min_cluster_and_distance_compute", "min_cluster_and_distance_compute_unfused", "_assign_to_candidates",
    "_assign_to_candidates_fast", "_sum_device",
    # gbdt/
    "launch_segmented_radix_sort", "launch_stable_partition_routed", "launch_reorder_in_leaves",
    "compute_partition_stats", "launch_histograms_for_blocks", "launch_bootstrap", "launch_gather_planes_with_mask_f32",
    "launch_approximate", "launch_approximate_move_eval", "launch_multilogit_value_and_der",
    "launch_multilogit_value_and_der_search", "launch_multilogit_second_der", "launch_one_vs_all_value_and_der",
    "launch_one_vs_all_second_der",
    # mixedmodels/ (lane w1005a)
    "lmm_suff_device", "mmw_tree_device"))
_LAUNCH_CALL = re.compile(r"(?<![\w.])(?:" + "|".join(sorted(LAUNCH_HELPERS)) + r")(?=\s*[\[(])")
#: a declaration that makes its local the owner of a device buffer: a view (`create_sub_buffer`), a copied handle or a
#: workspace's block (x_cnn `ws(ctx, ..)`) frees nothing, and a launch helper's other arguments are counts and flags
#: (lane w697e: a METHOD named upload, `self.leaf_args.upload(ctx, args)` or a session's `s.upload(source)`, answers a
#: pointer or a handle, never a buffer; `_upper(text)`, `_update(..)` and the like are no uploads)
_DEVICE_DECL = re.compile(r"\benqueue_create_buffer\b|\bpool_take\b|(?<!\w)_up(?:load\w*|\d\w*|_\w+|i)?\("
                          r"|(?<![\w.])upload\w*\s*[\[(]|:\s*DeviceBuffer\[")
_ARGUMENT = re.compile(r"\s*(?:\w+\s*=\s*)?([A-Za-z_]\w*)\s*")


def _pointer_helper_calls(code):
    """The pattern of a call of one of the file's pointer helpers on a bare name (group 1), or None."""
    helpers = set(_DEVICE_HELPER.findall(code))
    for m in _IMPORTED.finditer(code):
        helpers.update(n for n in re.findall(r"\w+", m.group(1)) if n in POINTER_HELPERS)
    if not helpers:
        return None
    return re.compile(r"(?<![\w.])(?:" + "|".join(sorted(helpers)) + r")\(\s*([A-Za-z_]\w*)\s*\)")


def _launch_arguments(stmt):
    """The bare names a statement hands to a LAUNCH_HELPERS function (its definition hands nothing)."""
    if _DEF.match(stmt):
        return
    for m in _LAUNCH_CALL.finditer(stmt):
        at = m.end()
        while at < len(stmt) and stmt[at].isspace():
            at += 1
        if stmt[at] == "[":  # its parameters
            at = names._match_close(stmt, at) + 1
            while at < len(stmt) and stmt[at].isspace():
                at += 1
        if at >= len(stmt) or stmt[at] != "(":
            continue
        for arg in names._split_top(stmt[at + 1:names._match_close(stmt, at)]):
            a = _ARGUMENT.fullmatch(arg)
            if a:
                yield a.group(1)


def _queued_findings(path, fname, fn, helper_calls):
    """RULE `queued-buffer` (lanes w697, w697b): a local device buffer handed to a launch through a pointer helper
    (`_p(d_x)`) or to a function that only queues (LAUNCH_HELPERS) is read by the QUEUED work until the function's next
    `synchronize()`; the buffer must be named at or after that synchronize (`_ = d_x^`), or Mojo may free it while the
    launch is still in the queue (AGENTS.md part 6; x_neighbors op_lp_knn_product, fixed by lane w697). A launch with
    no synchronize after it in the function is not judged (the caller's synchronize; its buffers are the caller's)."""
    out, seen = [], set()
    for s, e in fn.stmts:
        handed = [m.group(1) for m in helper_calls.finditer(fn.text[s])] if helper_calls else []
        handed.extend(_launch_arguments(fn.text[s]))
        for name in handed:
            owner = fn.aliases.get(name, name)
            if owner not in fn.owners or fn.owners[owner] >= s or (s, owner) in seen:
                continue
            if not _DEVICE_DECL.search(fn.text[fn.owners[owner]]):
                continue
            seen.add((s, owner))
            sync = next((s2 for s2, _e2 in fn.stmts if s2 > e and "synchronize()" in fn.text[s2]), None)
            if sync is None:
                continue
            life, life_line, moved = fn.owner_life(owner, s, e)
            if moved or life >= sync:
                continue
            out.append((path, s + 1, "queued-buffer", f"{fname}.{owner}",
                        f"`{owner}` is handed to a launch at line {s + 1} and last named at line {life_line + 1}, "
                        f"before the synchronize at line {sync + 1}: the queued work may read a freed buffer; name "
                        f"it after the synchronize (`_ = {owner}^`)"))
    return out


#: lane w697c (2026-12-22): a statement that queues work on a context or a buffer
_QUEUES = re.compile(r"\.enqueue_(?:function|copy|copy_to|copy_from)\s*[\[(]")
#: what such a statement hands over directly: `x.unsafe_ptr()` / `ring[slot].unsafe_ptr()` (group 1), `src_buf=x` and a
#: view made in place `dst_buf=x.create_sub_buffer[..](..)` (group 2), `x.enqueue_copy_to(..)` (group 3)
_HANDED = re.compile(r"(?<![\w.])([A-Za-z_]\w*)(?:\[[^\]\[]*\])?\.unsafe_ptr\(\)"
                     r"|(?<!\w)(?:dst|src)(?:_buf)?\s*=\s*([A-Za-z_]\w*)(?:\[[^\]\[]*\])?(?=\s*(?:[,)]|\.create_sub_buffer\b))"
                     r"|(?<![\w.])([A-Za-z_]\w*)\.enqueue_copy_(?:to|from)\s*\(")
#: the host side of a queued copy is freed the same way: a pinned host buffer, a list (of words or of buffers)
_HOST_DECL = re.compile(r"\benqueue_create_host_buffer\b|\bList\[|=\s*\[")


def _direct_findings(path, fname, fn):
    """RULE `queued-buffer`, the direct form (lane w697c; the check programs too since lane w697e): a local buffer whose
    LAST naming is the statement that queues work over it, before the function's next `synchronize()`. `owner_life`
    gives a naming in a loop the loop's end and leaves a moved buffer (`held.append(x^)`) to its new owner."""
    queued = {s for s, _e in fn.stmts if _QUEUES.search(fn.text[s])}
    syncs = [s for s, _e in fn.stmts if "synchronize()" in fn.text[s]]
    if not queued or not syncs:
        return []
    out, seen = [], set()
    for s, e in fn.stmts:
        if s not in queued:
            continue
        for m in _HANDED.finditer(fn.text[s]):
            name = m.group(1) or m.group(2) or m.group(3)
            owner = fn.aliases.get(name, name)
            if owner not in fn.owners or fn.owners[owner] >= s or (s, owner) in seen:
                continue
            decl = fn.text[fn.owners[owner]]
            if not (_DEVICE_DECL.search(decl) or _HOST_DECL.search(decl)):
                continue
            seen.add((s, owner))
            sync = next((q for q in syncs if q > e), None)
            if sync is None:
                continue
            life, life_line, moved = fn.owner_life(owner, s, e)
            if moved or life >= sync or life_line not in queued:
                continue
            out.append((path, s + 1, "queued-buffer", f"{fname}.{owner}",
                        f"`{owner}` is named by the queued work at line {s + 1} and last named at line {life_line + 1}, "
                        f"before the synchronize at line {sync + 1}: the queued work may read a freed buffer; name "
                        f"it after the synchronize (`_ = {owner}^`)"))
    return out


# ---- RULE `release-no-wait` (lane w697d, 2026-12-22): one summary per file (in the workers), one join (in the main
# process). A function's EVENTS are its statements in line order: "W" waits, "Q" queues work, a tuple of calls, or None.

_WAITS = re.compile(r"\bsynchronize\(\s*\)")
#: a statement that queues work on a context or a buffer (the fills too: they are queued as the copies are)
_QUEUES_ANY = re.compile(r"\.enqueue_(?:function|copy|copy_to|copy_from|fill|memset)\s*[\[(]")
_CALL = re.compile(r"(?<!\w)([A-Za-z_]\w*)(?=\s*(?:\[(?:[^\[\]]|\[(?:[^\[\]]|\[[^\[\]]*\])*\])*\]\s*)?\()")
_STRUCT = re.compile(r"^([ \t]*)struct[ \t]+([A-Za-z_]\w*)")
_FROM = re.compile(r"^[ \t]*from[ \t]+([\w.]+)[ \t]+import[ \t]+(\([^)]*\)|[^\n]+)", re.M)
_LEN_OF = re.compile(r"(?<!\w)len\(\s*[A-Za-z_][\w.]*\s*\)")
#: a local that reaches a buffer's storage: `var p = d.unsafe_ptr()...`, `var v = d.create_sub_buffer[..](..)`, or a
#: pointer helper's answer; never a value loaded through the pointer
_REACHES = r"(?<![\w.])(?:%s)\s*\.\s*(?:unsafe_ptr\(\)(?!\s*(?:\[|\.\s*(?:unsafe_load|load)\b))|create_sub_buffer\b)"


#: lane w697e: the methods of the standard containers, strings, pointers and atomics. `rows.append(h[i])` after a wait is
#: a List's append, not the `append` of the repository's struct that launches (OobForestStore's takes the context first:
#: `store.append[T](ctx, ..)`, still read as that one): such a call never stands for queued work (the w697d run read
#: every read-back loop of that form as a launch: most of its 128 findings)
STD_METHODS = frozenset((
    "append", "extend", "insert", "pop", "popitem", "clear", "reserve", "resize", "shrink", "copy", "get", "setdefault",
    "find", "index", "count", "keys", "values", "items", "join", "split", "strip", "replace", "format", "write", "load",
    "store", "unsafe_load", "unsafe_store", "unsafe_ptr", "unsafe_offset", "unsafe_get", "unsafe_set", "offset", "value",
    "take", "add", "update", "remove", "swap", "reverse", "min", "max", "cast", "bitcast", "size", "byte_length",
    "unsafe_bitcast", "unsafe_free", "ptr"))
_HANDS_CONTEXT = re.compile(r"\s*(?:\[(?:[^\[\]]|\[(?:[^\[\]]|\[[^\[\]]*\])*\])*\]\s*)?\(\s*(?:\w+\.)*\w*ctx\b")


def _function_name(name):
    """A function's name, not a struct's (`_upload`, `gemm_nt`; not `_TsShard`, `EighTail`)."""
    return name.lstrip("_")[:1].islower()


def _calls(stmt):
    """The calls of a statement, leftmost (last to run) first: (kind, name, whether the statement names a context);
    kind "" a bare name, "self" a method of the function's own struct, "." another value's method, "std" another
    value's method of a standard name (STD_METHODS) that is not handed a context."""
    ctx, out = bool(re.search(r"(?<!\w)ctx\b", stmt)), []
    for m in _CALL.finditer(stmt):
        name, before = m.group(1), stmt[:m.start()].rstrip()
        if name in KEYWORDS or name in SCALAR_CALLS:
            continue
        kind = ""
        if before.endswith("."):
            owner = re.search(r"([A-Za-z_]\w*)\s*\.$", before)
            kind = "self" if owner and owner.group(1) in ("self", "Self") else "."
            if kind == "." and name in STD_METHODS and not _HANDS_CONTEXT.match(stmt, m.end()):
                kind = "std"
        out.append((kind, name, ctx))
    return tuple(out)


def _event(stmt):
    if _WAITS.search(stmt):
        return "W"
    if _QUEUES_ANY.search(stmt):
        return "Q"
    return _calls(stmt) or None


def _tail(events):
    """What decides a function's state at its return: its trailing calls, last first, down to its last direct wait or
    queue (that one's letter, or None)."""
    calls = []
    for ev in reversed(events):
        if ev in ("W", "Q"):
            return tuple(calls), ev
        if ev:
            calls.extend(ev)
    return tuple(calls), None


def _pipelined(fn, lines, order, events):
    """The events as a caller sees them at the function's return: the launches below a wait and a `break` of one loop are
    left out (lane w697e). The stage pipelines (core/staged_download.mojo `_download_f32_into`, core/transfer.mojo
    `transfer_download_i32_into`) wait, copy out, leave by `break` and only then queue the next chunk, which the next
    turn's wait covers: such a function waits before it returns."""
    waits = [s for s, ev in zip(order, events) if ev == "W"]
    if not waits:
        return events
    out = list(events)
    for i, s in enumerate(order):
        if out[i] and out[i] != "W":
            for ls, le in fn.loops:
                if ls < s <= le and any(ls < w < s for w in waits) and any(
                        re.match(r"\s*break\b", lines[k]) for k in range(ls, s)):
                    out[i] = None
                    break
    return out


def _maker(decl):
    """The bare call a `var x = name[..](..)` declaration is the answer of, `(kind, name, ctx)`, or None."""
    m = _ASSIGN.match(decl)
    if not m:
        return None
    rhs = m.group(3)
    head = _CALL.match(rhs, len(rhs) - len(rhs.lstrip()))
    if not head or head.group(1) in KEYWORDS or head.group(1) in SCALAR_CALLS or head.group(1) in ("List", "Optional"):
        return None
    at = head.end()
    while at < len(rhs) and (rhs[at].isspace() or rhs[at] == "["):  # its parameters
        at = names._match_close(rhs, at) + 1 if rhs[at] == "[" else at + 1
    after = rhs[names._match_close(rhs, at) + 1:].strip()
    if after and not re.match(r"if\b", after):
        return None  # a field, an element or a method's answer of what the call made
    return "", head.group(1), bool(re.search(r"(?<!\w)ctx\b", rhs))


#: a device buffer made in a body
_CREATES = re.compile(r"\benqueue_create_buffer\b|\bpool_take\b")
#: lane w697f: a statement that puts what it creates behind a pointer, `s[].ws[slot] = ctx.enqueue_create_buffer[..](n)`,
#: `s[].ws.append(..)`: the pointee (a process-lifetime slot) owns it, and the function answers a view (x_cnn `ws`)
_BEHIND_POINTER = re.compile(r"\s*[A-Za-z_]\w*\[\]")
#: lane w697f: a definition whose answer is an `Int`: a handle or an id, never a buffer the caller could release
_ANSWERS_INT = re.compile(r"->\s*Int\s*:\s*$")


def _makes(fn, lo, is_constructor):
    """What `_Program.makes` reads of a definition: (whether its body creates a device buffer it can hand out, the bare
    calls that may, whether it answers an `Int`). A constructor hands out what it creates, unless the struct keeps its
    context: an executor (sequence/exec_device.mojo `DeviceExec`, x_cluster/device_ops.mojo `DeviceOps`,
    x_neighbors/graph_dev.mojo) queues and drains by its own methods or destructor, which the caller's lines do not
    show. A function hands out only when
    its answer's type is a DeviceBuffer (all its calls count) or a struct it constructs (that call counts); not a
    buffer it leaves behind a pointer (`_BEHIND_POINTER`)."""
    body = [fn.text[s] for s, _e in fn.stmts if s > lo]
    if is_constructor:
        text = "\n".join(body)
        return bool(_CREATES.search(text)) and not re.search(r"\bself\.\w*ctx\s*=", text), (), False
    answer = re.search(r"->(.*)$", fn.text[lo], re.S)
    if not answer:
        return False, (), False
    types = set(re.findall(r"[A-Za-z_]\w*", answer.group(1)))
    called = {name for t in body for kind, name, _ctx in _calls(t) if kind == ""}
    if "DeviceBuffer" in types:
        creates = any(_CREATES.search(t) and not _BEHIND_POINTER.match(t) for t in body)
        return creates, tuple(sorted(c for c in called if c not in KEYWORDS and c not in SCALAR_CALLS)), False
    return (False, tuple(sorted(called & {t for t in types if t.lstrip("_")[:1].isupper()})),
            bool(_ANSWERS_INT.search(fn.text[lo])))


def _local_holder(fn, stmt, name):
    """The local a statement that hands the buffer `name` on (`_handed_on`) puts it in: `held.append(x^)`,
    `var s = Shard(x^, ..)`, `s.f = x^`; None when it goes anywhere else (an argument, a field of self, a pointee, the
    answer, a call that consumes it)."""
    n = re.escape(name)
    m = re.match(r"\s*([A-Za-z_]\w*)((?:\.\w+|\[[^\]]+\])*)\.(?:append|insert)\s*\(", stmt)
    if m:
        return m.group(1) if m.group(1) in fn.owners else None
    m = _ASSIGN.match(stmt)
    if not m or m.group(1) == "_" or m.group(1) not in fn.owners or m.group(2).startswith("[]"):
        return None
    kept = re.fullmatch(r"\s*" + n + r"\s*(?:\^|\.copy\(\s*\))?\s*", m.group(3)) or re.match(
        r"\s*(?:\[|_?[A-Z]\w*\s*[\[(])", m.group(3))
    return m.group(1) if kept and m.group(1) != name else None


def _handed_on(stmt, name):
    """Whether the statement gives the buffer `name` to another owner: a move, a return of the value or of a struct
    made of it, an append, a plain copy of the handle, a swap."""
    n = re.escape(name)
    if _moved(name).search(stmt) and not _discarded(name).match(stmt):
        return True
    if re.match(r"\s*return\b", stmt) and _named(stmt, name) and not any(
            kind == "" and _function_name(callee) for kind, callee, _ctx in _calls(stmt)):
        return True
    return bool(re.search(r"\.(?:append|insert)\((?:[^()]*,)?\s*" + n + r"\s*(?:\.copy\(\s*\))?\s*\)", stmt)
                or re.search(r"(?<![=<>!])=\s*" + n + r"\s*(?:\.copy\(\s*\))?\s*$", stmt)
                or re.search(r"(?<!\w)swap\([^()]*(?<!\w)" + n + r"\b", stmt))


def _reach(fn, owner, helper_calls):
    """`owner` and the locals that reach its storage (pointers and views of it), to a fixed point."""
    names_of, grown = {owner}, True
    while grown:
        grown = False
        pattern = re.compile(_REACHES % "|".join(re.escape(n) for n in names_of))
        for local, at in fn.owners.items():
            if local in names_of or at <= fn.owners[owner]:
                continue
            m = _ASSIGN.match(fn.text[at])
            if m and (pattern.search(m.group(3)) or (helper_calls and any(
                    h.group(1) in names_of for h in helper_calls.finditer(m.group(3))))):
                names_of.add(local)
                grown = True
    return names_of


def _kept_by(fn, order, owner):
    """`owner` and the locals of the function it is moved into (a list, a struct), to a fixed point; None when it, or a
    local that holds it, leaves the function (lane w697e)."""
    kept, todo = {owner}, [(owner, fn.owners[owner])]
    while todo:
        name, since = todo.pop()
        for s in order:
            if s <= since or not _handed_on(fn.text[s], name):
                continue
            holder = _local_holder(fn, fn.text[s], name)
            if holder is None:
                return None
            if holder not in kept:
                kept.add(holder)
                todo.append((holder, s))
    return kept


def summarize(path, text):
    """One file's part of `release-no-wait`: its imports, its functions' tails, and the local device buffers no owner
    outside the function takes, each with the call that made it, whether its declaration alone says it is a buffer, the
    statements that name it and its function's events."""
    code = names.strip(names._join_continued(text))
    lines = code.split("\n")
    depths = names._line_depths(code, len(lines))
    imports, defs, candidates = {}, {}, []
    for m in _FROM.finditer(code):
        for item in m.group(2).strip("() \t\n").split(","):
            words = item.split()
            if words:
                imports[words[-1]] = (m.group(1), words[0])
    helper_calls = _pointer_helper_calls(code)
    struct = None
    structs = [(i, _indent(t), _STRUCT.match(t).group(2)) for i, t in enumerate(lines) if _STRUCT.match(t)]
    for fname, lo, hi in _functions(lines, depths):
        fn = _Function(lines, depths, lo, hi)
        order = [s for s, _e in fn.stmts if s > lo]
        events = [None if _DEF.match(fn.text[s]) else _event(fn.text[s]) for s in order]
        key = fname
        if fname == "__init__":  # a constructor is called by its struct's name
            struct = next((n for i, ind, n in reversed(structs) if i < lo and ind < _indent(lines[lo])), None)
            key = struct or fname
        defs.setdefault(key, []).append(_tail(_pipelined(fn, lines, order, events))
                                        + (_makes(fn, lo, key != fname),))
        for owner, at in fn.owners.items():
            declared, maker = bool(_DEVICE_DECL.search(fn.text[at])), _maker(fn.text[at])
            if maker is None and not declared:
                continue
            kept = _kept_by(fn, order, owner)
            if kept is None:
                continue
            reach = set().union(*(_reach(fn, name, helper_calls) for name in kept))
            handed = []
            for i, s in enumerate(order):
                if s <= at or not events[i] or events[i] == "W":
                    continue
                stmt = _LEN_OF.sub("0", fn.text[s])
                if any(_named(stmt, n) for n in reach):
                    # a loop left from its middle (a `while True`, a `break` above this statement) that waits above
                    # it: every pass but the one that is left there is waited for by the next (`wait, test, break,
                    # launch`). A `while` with a condition is left at its top, after this statement ran (the
                    # quasi-Newton solvers' last direction, lane w697e): its last pass is waited for by nothing
                    tops = [order.index(ls) for ls, le in fn.loops if at < ls < s <= le and (
                        re.match(r"\s*while\s+True\b", lines[ls]) or any(re.match(r"\s*break\b", lines[k])
                                                                         for k in range(ls, s)))]
                    handed.append((i, s + 1, tops))
            if handed:
                candidates.append((fname, owner, maker, declared, handed, events))
    return path, imports, defs, candidates


class _Program:
    """The join: every summarized function's state at its return, "W" (nothing it queued is left running), "Q" (work it
    queued may still run) or "N" (it neither waits nor queues), through the calls it makes."""

    def __init__(self, summaries):
        self.files = {path: (imports, defs) for path, imports, defs, _c in summaries}
        self.anywhere = {}
        for path, (_imports, defs) in self.files.items():
            for name in defs:
                self.anywhere.setdefault(name, []).append((path, name))
        self.state = {(p, n): "N" for p, (_i, defs) in self.files.items() for n in defs}
        self.resolved, self.making = {}, {}
        for _round in range(40):  # to a fixed point; the bound only stops a cycle of mutual calls that flips
            changed = False
            for path, (_imports, defs) in self.files.items():
                for name, tails in defs.items():
                    new = _merged(self._returned(path, calls, last) for calls, last, _made in tails)
                    if new != self.state[(path, name)]:
                        self.state[(path, name)] = new
                        changed = True
            if not changed:
                break

    def _returned(self, path, calls, last):
        for call in calls:
            state = self.of(path, call)
            if state != "N":
                return state
        return last or "N"

    def _module(self, module):
        stem = module.replace(".", "/")
        return next((p for p in (f"src/{stem}.mojo", f"src/{stem}/__init__.mojo", f"{stem}.mojo") if p in self.files),
                    None)

    def _resolve(self, path, kind, name):
        """The definitions a call may reach, or None (a bare name no file defines: a function parameter's)."""
        here = self.files[path]
        if kind in ("", "self") and name in here[1]:
            return [(path, name)]
        if kind:
            return self.anywhere.get(name, [])
        for _hop in range(6):  # through the modules that import a name to hand it on
            if name not in self.files[path][0]:
                return None
            module, name = self.files[path][0][name]
            target = self._module(module)
            if target is None:
                return []  # the standard library's or MAX's
            path = target
            if name in self.files[path][1]:
                return [(path, name)]
        return None

    def _targets(self, path, kind, name):
        at = (path, kind, name)
        if at not in self.resolved:
            self.resolved[at] = self._resolve(path, kind, name)
        return self.resolved[at]

    def of(self, path, call):
        kind, name, ctx = call
        targets = self._targets(path, kind, name)
        if targets is None:  # unknown: silent when it is handed a context (it may wait)
            return "W" if ctx and _function_name(name) else "N"
        state = _merged(self.state[t] for t in targets)
        return "N" if kind == "std" and state == "Q" else state

    def makes(self, path, call):
        """Whether a bare call answers a value that owns a device buffer its callee created: a constructor that creates
        one, a function that answers a DeviceBuffer (or a struct such a constructor makes) it created, itself or through
        the calls it makes."""
        return any(self._hands_out(t) for t in self._targets(path, call[0], call[1]) or ())

    def _hands_out(self, target):
        if target not in self.making:
            self.making[target] = False  # a cycle of calls creates nothing
            path, name = target
            self.making[target] = any(creates or any(self.makes(path, ("", c)) for c in calls)
                                      for _calls_, _last, (creates, calls, _int) in self.files[path][1][name])
        return self.making[target]

    def answers_int(self, path, call):
        """Whether every definition a bare call may reach answers an `Int` (lane w697f): a session's handle
        (checks/native_tests/nn_pg.mojo `_upload(s, values)`), however much its name reads like a buffer's maker."""
        targets = self._targets(path, call[0], call[1])
        return bool(targets) and all(made[2] for p, n in targets for _calls_, _last, made in self.files[p][1][n])


def _merged(states):
    """One state for several definitions of a name: a waiting one wins (the lint reports what it can show)."""
    states = set(states)
    return "W" if "W" in states else "Q" if "Q" in states else "N"


def release_findings(summaries):
    """RULE `release-no-wait` over the summaries: a buffer still in queued work after the function's last wait."""
    program, out = _Program(summaries), []
    for path, _imports, _defs, candidates in summaries:
        for fname, owner, maker, declared, handed, events in candidates:
            if maker is not None and (program.answers_int(path, maker) if declared else not program.makes(path, maker)):
                continue
            waits = [i for i, ev in enumerate(events)
                     if ev == "W" or (isinstance(ev, tuple) and any(program.of(path, c) == "W" for c in ev))]
            for i, line, tops in reversed(handed):
                if waits and i <= waits[-1]:
                    break
                if any(top <= w for top in tops for w in waits):
                    continue
                if events[i] == "Q" or any(program.of(path, c) == "Q" for c in events[i]):
                    out.append((path, line, "release-no-wait", f"{fname}.{owner}",
                                f"`{owner}` is this function's own device buffer, the work queued over it at line "
                                f"{line} is not waited for before the function returns, and the buffer is released "
                                f"there: the queued work may read freed memory. Let the caller own it to the wait it "
                                f"already makes (a `mut` scratch argument, or move it into the result); never add a "
                                f"wait"))
                    break
    return out


def _analyze_job(job):
    root, path, judged = job
    text = (Path(root) / path).read_text(errors="replace")
    return analyze(path, text) if judged else [], summarize(path, text)


def analyze_all(root, paths, workers=None, context=()):
    """Every file judged, across `workers` processes (default: the host's cores). `context`: further files that are
    only summarized, so that the calls the judged files make into them are followed."""
    judged = set(paths)
    jobs = [(str(root), p, True) for p in paths] + [(str(root), p, False) for p in context if p not in judged]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers or os.cpu_count() or 1) as ex:
        parts = list(ex.map(_analyze_job, jobs, chunksize=8))
    found = [f for part, _summary in parts for f in part]
    return found + [f for f in release_findings([s for _part, s in parts]) if f[0] in judged]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--changed-since", default="", metavar="SHA",
                    help="judge only the files changed since SHA (and their allow lines)")
    ap.add_argument("--rule", action="append", default=[], help="report only these rules (repeatable)")
    ap.add_argument("--workers", type=int, default=0, help="worker processes (default: the host's cores)")
    a = ap.parse_args()
    everything = paths = names.tracked(a.root)
    report_paths = None
    if a.changed_since:
        changed = names.changed_since(a.root, a.changed_since)
        paths = [p for p in paths if p in changed]
        report_paths = {import_rel(p) for p in changed}
    found = analyze_all(a.root, paths, a.workers or None, everything)
    if a.rule:
        found = [f for f in found if f[2] in a.rule]
    allow_path = Path(a.root) / ALLOW
    allow, bad = names.read_allow(allow_path.read_text() if allow_path.exists() else "")
    if a.rule:
        allow = {k: v for k, v in allow.items() if k[1] in a.rule}
    unlisted, stale = names.judge(found, allow, report_paths)
    for raw in bad:
        print(f"PTRLIFE FAIL malformed allow line: {raw}")
    for path, line, rule, name, message in sorted(unlisted):
        print(f"PTRLIFE FAIL {import_rel(path)}:{line} {rule} {name}: {message}")
    for p, r, nm in stale:
        print(f"PTRLIFE FAIL stale allow line (matches nothing): {p}:{r}:{nm}")
    ok = not (unlisted or stale or bad)
    print(f"PTRLIFE {'PASS' if ok else 'FAIL'} {len(paths)} files, {len(found)} findings, "
          f"{len(found) - len(unlisted)} allowed, {len(unlisted)} unlisted, {len(stale)} stale, {len(bad)} malformed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
