#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""Rewrite the pointer forms the compiler calls deprecated (`p[i]`, `p + i`, `UnsafePointer`, `.bitcast`, ..) wherever a
build log names one.

THE WARNING, as a build log holds it (three lines: the place, the source line, marks under the expression with a caret at
the place):

    ./core/split_unit.mojo:365:8: warning: positional `__getitem__` is deprecated, use `unsafe_offset=` instead
        out[0] = SPLIT_UNIT_LAYOUT
        ~~~^~~

THE RULES. Each deprecated form of Mojo 1.2.0's standard library is one line that calls the new one with the same
arguments (docs/plans/DEPRECATED_FORMS_REWRITE.md quotes each), so the answer is the same for every index type:

    __getitem__        p[i]              p[unsafe_offset=i]
    __add__            p + i * n         p.unsafe_offset(i * n)           p + (i + n)  ->  p.unsafe_offset(i + n)
                       p + 1 + n         p.unsafe_offset(1).unsafe_offset(n)     (two sums, two warnings)
    __sub__            p - n             p.unsafe_offset(-Int(n))         (the minus on an Int: an unsigned n would wrap)
    __iadd__ __isub__  p += n            p = p.unsafe_offset(n)
    UnsafePointer      UnsafePointer     Pointer
    bitcast load store free              .unsafe_bitcast .unsafe_load .unsafe_store .unsafe_free
    unsafe_ptr         .unsafe_ptr()     .ptr()                           (a C string's or a literal's; a List's is not named)
    as_c_string_slice                    .as_c_string_span
    alloc              alloc[T](n)       unsafe_alloc[T](n)               with `from std.memory.alloc import unsafe_alloc`
    __del__            def __del__       def __deinit__

A pointer and a list, or a pointer and a number, are written alike in source, so the places come only from the compiler's own
warnings, never from a pattern over the text.

WHAT IT REFUSES, one line each, leaving that place as it is: a source line that is not the line the log shows (the log is
of another tree), a place that does not hold the form, an empty subscript, a slice, two indexes, an index that is already
another keyword, a sum whose two sides it cannot delimit or delimits otherwise than the compiler's marks do, a `+=` on
anything but a plain name, a deprecation it has no rule for, and a file a generator wrote (its generator is what has to
change). A place already rewritten is counted and skipped, so a second pass over the same logs changes nothing.

THE IMPORTS. `UnsafePointer` and `alloc` are named by `from std.memory import` lines, which draw no warning. When the pass
leaves a file no other use of the name, the line loses it (`Pointer` needs no import). One line is added to a file that has
no import of `unsafe_alloc`, before its first import; every other line keeps its number.

THE SABOTAGE PATCHES (src/**/*.patch) quote the source, so each patch that touches a rewritten file is rewritten with it:
a context or removed line becomes the rewritten source line it quotes. An added line is in no log; a form there is
rewritten when every use of the same base (`src` of `src[k]`) in the same function was, left when none was, and
listed as LEFT when that does not decide it (the old form still compiles). The restore patches under
experiments/removed/ are a permanent record and are never read or written.

LOGS OF AN EARLIER COMMIT (--moved), so that one compile serves the merged branch and this pass together: a line that is
no longer at its number is found by its text when the file holds that text once, or exactly as often as the logs of one
--log argument name it (so give each build's logs as one argument); otherwise it is refused, and the next build's log
names it again. A wrong place cannot pass silently: only a pointer
has the new forms, so the compile stops there.

    python3 tools/ops/getitem_rewrite.py --log DIR_OR_FILE [--log ...] [--moved] [--write] [--jobs N] [--report FILE]
        [PATH ...]

Without --write nothing is changed: the counts are printed. PATH (a file or a directory, relative to the repository or to
src/) limits the pass; none means every file the logs name. Give the logs of every column that was built (host, Metal,
NVIDIA, AMD): a kernel compiled for one column only is named by that column's log only.

Prints `GETITEM DIR <directory> <places>` per directory, `GETITEM FORM <form> <places>` per form, `GETITEM REFUSED ...` /
`GETITEM LEFT ...` per place and one `GETITEM TOTAL` line. Exit 0: every place was rewritten or already is; 1: something was
refused; 2: wrong use.

PARALLEL PLAN. One unit per log, then one per source file, then one per patch, each independent, on a process pool of the
cores this process may use (--jobs overrides). No unit holds more than its own log or file and the files its patch names.
"""
import argparse
import functools
import os
import re
import sys
from collections import Counter, namedtuple
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WORD = b"unsafe_offset="
IMPORT = b"from std.memory.alloc import unsafe_alloc"

#: the forms that are a name replaced by another; the first group follows a dot and its caret stands under the dot
_MEMBERS = {b"bitcast": b"unsafe_bitcast", b"load": b"unsafe_load", b"store": b"unsafe_store", b"free": b"unsafe_free",
            b"unsafe_ptr": b"ptr", b"as_c_string_slice": b"as_c_string_span"}
_NAMES = {b"UnsafePointer": b"Pointer", b"alloc": b"unsafe_alloc", b"__del__": b"__deinit__"}
_RENAMES = {**_MEMBERS, **_NAMES}
_SUMS = (b"__add__", b"__sub__", b"__iadd__", b"__isub__")
_SUBSCRIPT = b"__getitem__"

#: {the compiler's whole message: the form}. Another message about a deprecation has no rule here and is refused.
_MESSAGES = {
    b"positional `__getitem__` is deprecated, use `unsafe_offset=` instead": _SUBSCRIPT,
    b"`alloc` without a `Layout` is deprecated, use the `Layout`-based `alloc` instead; as a temporary migration step, use "
    b"`unsafe_alloc`": b"alloc",
    b"'__del__' is deprecated; use '__deinit__'": b"__del__",
    b"'UnsafePointer' is deprecated, use 'Pointer' instead": b"UnsafePointer",
    **{b"'%s' is deprecated, use 'unsafe_offset' instead" % f: f for f in _SUMS},
    **{b"'%s' is deprecated, use '%s' instead" % (old, new): old for old, new in _MEMBERS.items()},
}
_WARNING = re.compile(rb"^(\S+\.mojo):(\d+):(\d+): warning: (.*deprecated.*?)\s*$")
_MARKS = re.compile(rb"^ *[~^][~^ ]*$")

_ALREADY = re.compile(rb"unsafe_offset\s*=(?!=)")
_NOT_CODE = re.compile(rb'"""(?:\\.|[^\\])*?"""' rb"|'''(?:\\.|[^\\])*?'''" rb'|"(?:\\.|[^"\\\n])*"'
                       rb"|'(?:\\.|[^'\\\n])*'" rb"|#[^\n]*", re.S)
_GENERATED = re.compile(rb"^# GENERATED by (\S+)", re.M)
_HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_TOP = re.compile(rb"^(?:def|struct|trait|comptime|@)\b|^@")
_METHOD = re.compile(rb"^    def\b")
_FIRST_IMPORT = re.compile(rb"^(?:from|import)[ \t]", re.M)
_MEMORY_IMPORT = re.compile(rb"^(from std\.memory import )([^\n#(;]*[^\n#(;\s])[ \t]*(?:#[^\n]*)?$", re.M)
_ALLOC_IMPORT = re.compile(rb"^from std\.memory\.alloc import [^\n#]*\bunsafe_alloc\b", re.M)
_PLAIN = re.compile(rb"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
_NAME = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_`")
_KEYWORDS = frozenset((b"return", b"in", b"and", b"or", b"not", b"if", b"else", b"while", b"is", b"raise", b"ref", b"mut",
                       b"var", b"def", b"capturing", b"yield"))
_OPEN, _CLOSE = b"([{", b")]}"
#: A base whose brackets hold compile-time parameters: a type, a reinterpretation, a build setting.
_PARAMETERS = re.compile(rb"^(?:.*\.)?(?:[A-Z]\w*|bitcast|cast|is_defined|get_defined_\w+|unsafe_origin_cast|"
                         rb"unsafe_bitcast)$", re.S)
#: every place of a text that could be one of the forms
_FORMS = re.compile(rb"\[|[+-]|\.(?:%s)(?=[\[(])|(?<![\w.])UnsafePointer\b|(?<![\w.])alloc(?=\[)|(?<=def )__del__\b"
                    % b"|".join(sorted(_MEMBERS)))


class Refused(Exception):
    """A place this tool leaves as it is; the text says why."""


def cores():
    """The cores this process may use (its affinity, else the machine's)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


# ---------------------------------------------------------------------------------------------------- the source text

def code_mask(data):
    """One byte per byte of `data`: 1 where it is code, 0 inside a string or a comment."""
    mask = bytearray(b"\x01") * len(data)
    for m in _NOT_CODE.finditer(data):
        mask[m.start():m.end()] = bytes(m.end() - m.start())
    return mask


def line_depths(data, mask):
    """{offset of a line end: how many brackets are open there}, the end of the text included. At 0 a statement ends."""
    out, depth = {}, 0
    for m in re.finditer(rb"[()\[\]{}\n]", data):
        c = m.group()
        if c == b"\n":
            out[m.start()] = depth
        elif mask[m.start()]:
            depth += 1 if c in _OPEN else -1
    out[len(data)] = depth
    return out


def match_close(data, mask, at):
    """The offset of the bracket that closes the one at `at`; -1 when the text ends first."""
    depth = 0
    for i in range(at, len(data)):
        if mask[i]:
            if data[i] in _OPEN:
                depth += 1
            elif data[i] in _CLOSE:
                depth -= 1
                if not depth:
                    return i
    return -1


def subscript(data, mask, at):
    """(where the index starts, "") for the one-index subscript whose `[` is at `at`; (-1, "already") when it is written
    with the word; (-1, the reason) when it is no subscript this tool rewrites. Whether the value is a pointer is not
    asked here: the compiler's log says so."""
    if at >= len(data) or data[at:at + 1] != b"[" or not mask[at]:
        return -1, "no subscript there"
    before = data[at - 1] if at else 32
    if before not in _NAME and before not in b")]":
        return -1, "the bracket does not follow a value"
    start = at
    while start and data[start - 1] in _NAME:
        start -= 1
    if data[start:at] in _KEYWORDS:
        return -1, "the bracket follows a keyword"
    first = at + 1
    while first < len(data) and (data[first] in b" \t\r\n" or not mask[first] and data[first:first + 1] == b"#"):
        if data[first:first + 1] == b"#":
            end = data.find(b"\n", first)
            first = len(data) if end < 0 else end
        else:
            first += 1
    if data[first:first + 1] == b"]":
        return -1, "an empty subscript"
    if _ALREADY.match(data, first):
        return -1, "already"
    if data[first:first + 1] == b"*":
        return -1, "an unpacked index"
    depth, i = 0, first
    while i < len(data):
        if mask[i]:
            c = data[i:i + 1]
            if c in (b"(", b"[", b"{"):
                depth += 1
            elif c in (b")", b"]", b"}"):
                if depth == 0:
                    return (first, "") if c == b"]" else (-1, "the brackets do not match")
                depth -= 1
            elif depth == 0 and c == b",":
                return -1, "more than one index"
            elif depth == 0 and c == b":":
                return -1, "a slice"
            elif depth == 0 and c == b"=":
                if data[i + 1:i + 2] == b"=":
                    i += 1
                elif data[i - 1:i] not in (b"<", b">", b"!"):
                    return -1, "the index is another keyword"
        i += 1
    return -1, "the brackets do not match"


def base_text(data, mask, at):
    """The expression the bracket at `at` indexes: names, dots and closed brackets, back to the first other byte."""
    i = at
    while i:
        c = data[i - 1]
        if c in _NAME or c == 46:
            i -= 1
        elif c in b")]" and mask[i - 1]:
            depth, i = 1, i - 1
            while i and depth:
                i -= 1
                if mask[i]:
                    depth += 1 if data[i] in _CLOSE else -1 if data[i] in _OPEN else 0
        else:
            break
    return data[i:at]


def code_before(data, mask, at):
    """The end of the code before `at`, back over spaces, line ends and comments."""
    while at and (data[at - 1] in b" \t\r\n" or not mask[at - 1]):
        at -= 1
    return at


def stands_alone(data, mask, begin):
    """Whether an operand that begins at `begin` is the first of its sum: it follows an open bracket, a comma, an equals
    sign, a colon, a comparison or a keyword, not another operator."""
    end = code_before(data, mask, begin)
    if not end or data[end - 1] in b"([{,=:;<>":
        return True
    start = end
    while start and data[start - 1] in _NAME:
        start -= 1
    return data[start:end] in _KEYWORDS


def right_side(data, mask, depths, start, whole):
    """(first, end) of the operand after a `+` or `-` that ends before `start`: a product, up to the next operator that
    binds no tighter than the sum's. With `whole` (after `+=`), all of the statement."""
    i, first, end, need = start, -1, -1, True
    while i < len(data):
        c = data[i:i + 1]
        if not mask[i]:
            if c != b"#":
                raise Refused("text on the right side")
            i = data.find(b"\n", i)
            i = len(data) if i < 0 else i
        elif c == b"\n":
            if depths[i] <= 0:
                following = data[i:].lstrip()[:1]
                if following and following in b"+-*/%.<>&|^=" and not whole:
                    raise Refused("the right side goes on after its line")
                break
            i += 1
        elif c in b" \t\r":
            i += 1
        elif c in _OPEN:
            close = match_close(data, mask, i)
            if close < 0:
                raise Refused("the brackets do not match")
            first = i if first < 0 else first
            i = end = close + 1
            need = False
        elif data[i] in _NAME or c == b".":
            j = i + 1
            while c != b"." and j < len(data) and data[j] in _NAME:
                j += 1
            if data[i:j] in _KEYWORDS:
                if not whole:
                    break
                need = True
            else:
                first = i if first < 0 else first
                end = j
                need = c == b"."
            i = j
        elif need and c in b"+-~":
            first = i if first < 0 else first
            i += 1
        elif c in b"*/%@" or whole and c in b"+-<>&|":
            need = True
            i += 1
        elif c in b"\\^":
            raise Refused("a line joined by a backslash" if c == b"\\" else "a `^` on the right side")
        elif whole and c != b";":
            raise Refused("the right side is not one value")
        else:
            break
    if i >= len(data) and depths[len(data)] > 0:
        raise Refused("the text ends inside the expression")
    if need or first < 0:
        raise Refused("the right side is not a value")
    return first, end


Sum = namedtuple("Sum", "edits base begin left end")


def pointer_sum(data, mask, depths, at, form, ends):
    """The rewrite of the `+`, `-`, `+=` or `-=` at `at`. `ends` holds {where the right side of an earlier sum of the pass
    ends: where that sum begins}: `p + a + b` is two places, and the second's left side is the first."""
    minus, whole = form in (b"__sub__", b"__isub__"), form in (b"__iadd__", b"__isub__")
    if data[at:at + 1] != (b"-" if minus else b"+") or not mask[at] or (data[at + 1:at + 2] == b"=") != whole:
        raise Refused("no such operator there")
    left = code_before(data, mask, at)
    base = base_text(data, mask, left)
    begin = left - len(base)
    # An operand that ends where the right side of an earlier sum ends is that side's last part, whatever it is (the `1` of
    # `p + 1 + n`): sums of one rank group from the left, so the left side of this one is the whole earlier sum.
    follows = not whole and left in ends
    if follows:
        begin = ends[left]
    elif not base or base[:1] in b"0123456789." or base in _KEYWORDS:
        raise Refused("the left side is not a value on its own line")
    elif not whole and not stands_alone(data, mask, begin):
        raise Refused("the left side is part of a larger expression")
    after = at + 1 + whole
    first, end = right_side(data, mask, depths, after, whole)
    gap = data[after:first]
    if whole:
        if not _PLAIN.fullmatch(base) or data[data.rfind(b"\n", 0, begin) + 1:begin].strip() or gap.strip(b" \t") \
                or data[left:at].strip(b" \t"):
            raise Refused("the left side of the assignment is not a plain name")
        start, stop = left, first
        put = b" = " + base + b".unsafe_offset(" + (b"-Int(" if minus else b"")
        close = b"))" if minus else b")"
    else:
        start, stop = at, after
        while start and data[start - 1] in b" \t":
            start -= 1
        if not start or data[start - 1:start] == b"\n":  # the operator opens its line: the line keeps its indent
            start = at
        while stop < len(data) and data[stop] in b" \t":
            stop += 1
        # one pair of brackets around the whole right side serves as the call's
        held = stop == first and data[first:first + 1] == b"(" and match_close(data, mask, first) + 1 == end
        put = b".unsafe_offset" + (b"(-Int" if minus else b"") + (b"" if held else b"(")
        close = (b"" if held else b")") + (b")" if minus else b"")
    return Sum([(start, stop, put)] + ([(end, end, close)] if close else []), base, begin, left, end)


def renamed(data, mask, at, form):
    """The rewrite of a name: the one at `at`, or after the dot at `at`."""
    member = form in _MEMBERS
    start = at + member
    end = start + len(form)
    if member and data[at:at + 1] != b"." or data[start:end] != form or not mask[start] \
            or data[end:end + 1] and data[end] in _NAME:
        raise Refused("no such name there")
    if not member and start and (data[start - 1] in _NAME or data[start - 1:start] == b"."):
        raise Refused("no such name there")
    if member and data[end:end + 1] not in (b"[", b"(") or form == b"alloc" and data[end:end + 1] != b"[":
        raise Refused("the name is not called")
    if form == b"__del__" and data[start - 4:start] != b"def ":
        raise Refused("the name is not defined there")
    return [(start, end, _RENAMES[form])]


_LOOSE_NAMES = [(re.compile(rb"(?<=\.)%s(?=[\[(])" % old), new) for old, new in _MEMBERS.items()] + [
    (re.compile(rb"(?<![\w.])UnsafePointer\b"), b"Pointer"), (re.compile(rb"(?<![\w.])alloc(?=\[)"), b"unsafe_alloc"),
    (re.compile(rb"(?<=def )__del__\b"), b"__deinit__")]
#: `p = p + n` and `p += n` become the same line, so both have its loose text
_LOOSE_ASSIGN = re.compile(rb"(?<![\w.])([\w.]+) = \1(?:\.unsafe_offset\(|[ \t]*[+-][ \t]*)")
_LOOSE_WORDS = re.compile(rb"unsafe_offset=|\.unsafe_offset(?=\()|(?<![\w.])Int(?=\()")


def loose(line):
    """What of a source line this tool never changes: two forms of one line have one loose text. Two lines that differ in
    brackets or signs only have one too, so an equal loose text is a candidate and `align` decides."""
    line = _LOOSE_ASSIGN.sub(rb"\1", line)
    for old, new in _LOOSE_NAMES:
        line = old.sub(new, line)
    return _LOOSE_WORDS.sub(b"", line).translate(None, b" \t\r()+-=")


def rewritten(data, edits):
    """`data` with each (from, to, new text) of `edits` applied. Raises when two overlap, or when anything but the forms
    changes."""
    out, last = [], 0
    for start, stop, put in sorted(edits, key=lambda e: e[:2]):
        if start < last:
            raise AssertionError("two rewrites overlap")
        out += [data[last:start], put]
        last = stop
    new = b"".join(out) + data[last:]
    old_lines, new_lines = data.split(b"\n"), new.split(b"\n")
    if len(old_lines) != len(new_lines) or any(
            a != b and loose(a) != loose(b) and not a.startswith(b"from std.memory import ")
            for a, b in zip(old_lines, new_lines)):
        raise AssertionError("the rewrite changed more than the forms")
    return new


def insert(data, places):
    """`data` with WORD before each offset of `places`."""
    return rewritten(data, [(at, at, WORD) for at in places])


# ------------------------------------------------------------------------------------ a logged line and the line of now

_OPERATOR = re.compile(rb"[ \t]*([+-])(?!=)[ \t]*")
_ASSIGNMENT = re.compile(rb"[ \t]*[+-]=[ \t]*")
_ASSIGNED = re.compile(rb" = [\w.]+\.unsafe_offset\((?:-Int\()?")


def _steps(shown, now, i, j):
    """The (i, j) a pair of places goes on to: the same byte, or one of this tool's rewrites. The best guess is last."""
    if now.startswith(b")", j):
        yield i, j + 1
    if now.startswith(WORD, j) and shown[:i].rstrip()[-1:] in (b"", b"["):
        yield i, j + len(WORD)
    if i == len(shown):
        return
    m = _OPERATOR.match(shown, i)
    if m:
        for put in ((b".unsafe_offset", b".unsafe_offset(") if m.group(1) == b"+" else
                    (b".unsafe_offset(-Int", b".unsafe_offset(-Int(")):
            if now.startswith(put, j):
                yield m.end(), j + len(put)
    m = _ASSIGNMENT.match(shown, i)
    n = m and _ASSIGNED.match(now, j)
    if n:
        yield m.end(), n.end()
    if not i or shown[i - 1] not in _NAME:
        for old, new in _RENAMES.items():
            if shown.startswith(old, i) and now.startswith(new, j):
                yield i + len(old), j + len(new)
    if j < len(now) and shown[i] == now[j]:
        yield i + 1, j + 1


def align(shown, now):
    """How the line a log shows stands in the line `now`: ({offset in shown: offset in now}, {offsets in shown this tool has
    rewritten since}); None when `now` is not that line."""
    if shown == now:
        return range(len(now)), frozenset()
    if loose(shown) != loose(now):
        return None
    goal, came, todo = (len(shown), len(now)), {(0, 0): None}, [(0, 0)]
    while todo:
        here = todo.pop()
        if here == goal:
            break
        for step in _steps(shown, now, *here):
            if step not in came:
                came[step] = here
                todo.append(step)
    else:
        return None
    at, fresh, here = {}, set(), goal
    while came[here]:
        there = here
        here = came[here]
        for k in range(here[0], there[0]):
            at[k] = here[1]
        if there[0] - here[0] != 1 or there[1] - here[1] != 1 or shown[here[0]] != now[here[1]]:
            fresh.update(range(here[0], there[0]))
    return at, fresh


# ----------------------------------------------------------------------------------------------------------- the logs

def read_log(path):
    """{(the logged path, line, column, form, the source line shown): (from, to) of the marks under it} of one build log.
    Lines and columns count from one. The form of a deprecation without a rule is the compiler's message. The line shown is
    part of the key: one log may hold two units, each with another form of one staged path (FRONT)."""
    found, where, shown = {}, None, None
    with open(path, "rb") as f:
        for line in f:
            line = line.rstrip()
            if shown is not None:
                marks = (len(line) - len(line.lstrip()), len(line)) if _MARKS.match(line) else None
                found[(*where, shown)] = marks
                where = shown = None
                if marks:
                    continue
            elif where:
                shown = line
                continue
            m = _WARNING.match(line)
            if m:
                where = (m.group(1).decode("utf-8", "surrogateescape"), int(m.group(2)), int(m.group(3)),
                         _MESSAGES.get(m.group(4), m.group(4)))
    if where:
        found[(*where, shown or b"")] = None
    return found


def in_tree(root, logged):
    """The repository path of a logged path (relative to the staged import root, or absolute inside a staging
    directory), "" when the tree has no such file: the build wrote it."""
    if not logged.startswith("/"):
        rel = logged[2:] if logged.startswith("./") else logged
        tails = [rel]
    else:
        parts = logged.split("/")[1:]
        tails = ["/".join(parts[k:]) for k in range(len(parts) - 1)]
    for tail in tails:
        for base in ("src/", ""):
            if ".." not in tail.split("/") and (root / (base + tail)).is_file():
                return base + tail
    return ""


#: A split build stages some files of this directory over the file of the same path (tools/ops/capi_units.json
#: front.overlay), so a logged path can mean either.
FRONT = "src/capi/split/front/"

#: One warning: where, which form, the line and the marks the log shows, which --log argument.
Site = namedtuple("Site", "line column form shown marks group")


def by_form(root, rel, sites, moved):
    """{repository path: its sites} of one logged file: each site goes to every form that holds the line the log shows at
    its number (both: one text at one place of one module, and a log cannot say which was staged), else (--moved) to the
    split one when only that holds it at any line, else to the plain one."""
    front = FRONT + rel[len("src/"):]
    if not rel.startswith("src/") or not (root / front).is_file():
        return {rel: set(sites)}
    plain, split = ((root / p).read_bytes().split(b"\n") for p in (rel, front))
    in_plain, in_split = ({loose(x) for x in lines} if moved else () for lines in (plain, split))
    added = [next((n for n, x in enumerate(lines) if x.startswith(IMPORT)), len(lines)) for lines in (plain, split)]

    def holds(lines, import_at, site):  # one line further down when an earlier pass added IMPORT above it
        return any(align(site.shown, x.rstrip())
                   for x in lines[site.line - 1:site.line + (site.line - 1 >= import_at)])

    out = {rel: set(), front: set()}
    for s in sites:
        here = [path for path, lines, at in ((rel, plain, added[0]), (front, split, added[1])) if holds(lines, at, s)]
        if not here:
            here = [front if loose(s.shown) in in_split and loose(s.shown) not in in_plain else rel]
        for path in here:
            out[path].add(s)
    return {path: s for path, s in out.items() if s}


# --------------------------------------------------------------------------------------------------- one file, one patch

_ROOT, _PLACES, _MOVED = None, None, False

#: One file's rewrite: its bytes and code mask, the edits, the line before which IMPORT goes (None: nowhere), the offsets of
#: every place a log names (to rewrite or already rewritten), {form: places to rewrite}, how many already are, and
#: [(line, column, reason, text)] refused.
Plan = namedtuple("Plan", "data mask edits import_at sites forms done refused")


def _start(root, places, moved):
    """A worker's inputs: the repository, {file: [Site]}, and whether --moved was given."""
    global _ROOT, _PLACES, _MOVED
    _ROOT, _PLACES, _MOVED = Path(root), places, moved
    file_plan.cache_clear()
    function_uses.cache_clear()


def find_lines(sites, rows, refuse):
    """[(site, row, how the logged line stands in it)]; `refuse(site, reason)` for a site no row holds."""
    texts, named, out = {}, {}, []
    added = next((n for n, row in enumerate(rows) if row.startswith(IMPORT)), None)  # the line an earlier pass added
    if _MOVED:
        for n, row in enumerate(rows):
            texts.setdefault(loose(row), []).append(n)
        for s in sites:
            named.setdefault((s.shown, s.column, s.form, s.group), set()).add(s.line)

    def standing(site, numbers):
        hits = [(n, align(site.shown, rows[n].rstrip())) for n in numbers if n < len(rows)]
        return [(n, how) for n, how in hits if how and site.column <= len(site.shown)]

    for s in sites:
        hits = standing(s, [s.line - 1])
        if not hits and added is not None and s.line - 1 >= added:
            hits = standing(s, [s.line])
        why = "the line is not the one the log shows" if s.line <= len(rows) else "the file has no such line"
        if _MOVED and not hits:
            hold = standing(s, texts.get(loose(s.shown), ()))
            times = len(named[s.shown, s.column, s.form, s.group])
            why = "the line stands %d times and the logs name %d" % (len(hold), times) if hold else "the line is gone"
            if len(hold) == 1 or len(hold) == times:
                hits = hold
        if not hits:
            refuse(s, why)
        out += [(s, n, how) for n, how in hits]
    if not _MOVED:
        return out, lambda s: ()
    return out, lambda s: standing(s, texts.get(loose(s.shown), ()))


def import_edits(data, mask, written):
    """(edits of the `from std.memory import` lines, the line before which IMPORT goes or None) once the names at `written`
    ({form: offsets}) are rewritten. Raises Refused when IMPORT has no place."""
    lines = [m for m in _MEMORY_IMPORT.finditer(data) if mask[m.start()]]
    gone = set()
    for name in (b"UnsafePointer", b"alloc"):
        uses = {m.start() for m in re.finditer(rb"(?<![\w.])%s\b" % name, data) if mask[m.start()]}
        inside = {u for u in uses for m in lines if m.start(2) <= u < m.end(2)}
        if written.get(name) and not uses - written[name] - inside:
            gone.add(name)
    owed = bool(written.get(b"alloc")) and not any(mask[m.start()] for m in _ALLOC_IMPORT.finditer(data))
    edits = []
    for m in lines:
        old = [x.strip() for x in m.group(2).split(b",")]
        new = [x for x in old if x not in gone]
        if new == old:
            continue
        if new:
            edits.append((m.start(2), m.end(2), b", ".join(new)))
        elif b"alloc" in old and owed:
            edits.append((m.start(), m.end(2), IMPORT))
            owed = False
        elif b"UnsafePointer" in old:  # the line keeps its number and names what the file now uses
            edits.append((m.start(2), m.end(2), b"Pointer"))
    if not owed:
        return edits, None
    first = next((m.start() for m in _FIRST_IMPORT.finditer(data) if mask[m.start()]), None)
    if first is None:
        raise Refused("the file has no import to put unsafe_alloc's before")
    return edits, data.count(b"\n", 0, first)


@functools.lru_cache(maxsize=8)
def file_plan(rel):
    """The Plan of one source file. The file on disk is not changed."""
    data = (_ROOT / rel).read_bytes()
    mask, sites = code_mask(data), _PLACES.get(rel, ())
    made = _GENERATED.search(data[:4096])
    if made:
        why = "written by %s: change the generator" % made.group(1).decode("utf-8", "replace")
        return Plan(data, mask, [], None, frozenset(), Counter(), 0,
                    sorted({(s.line, s.column, why, s.shown) for s in sites}))
    rows, starts = data.split(b"\n"), [0]
    for row in rows:
        starts.append(starts[-1] + len(row) + 1)
    refused, todo, done, edits, written = [], {}, set(), [], {}

    def refuse(site, why):
        refused.append((site, why))

    known = []
    for s in sites:
        if s.form == _SUBSCRIPT or s.form in _SUMS or s.form in _RENAMES:
            known.append(s)
        else:
            refuse(s, "no rule for: " + s.form.decode("utf-8", "replace"))
    placed, elsewhere = find_lines(known, rows, refuse)
    for s, n, (at, fresh) in placed:
        place = starts[n] + at[s.column - 1]
        if s.column - 1 + (s.form in _MEMBERS) in fresh:
            done.add((place, s.form))
        else:
            todo.setdefault((place, s.form), []).append((s, n, s.shown == rows[n].rstrip()))
    depths, ends = line_depths(data, mask), {}
    for (place, form), named in sorted(todo.items()):  # in the order of the text: a sum's left side comes first
        s, n, same = max(named, key=lambda one: one[2] and one[0].marks is not None)  # one whose marks can be compared
        try:
            if form == _SUBSCRIPT:
                first, why = subscript(data, mask, place)
                if why == "already":
                    done.add((place, form))
                    continue
                if first < 0:
                    raise Refused(why)
                edits.append((first, first, WORD))
            elif form in _RENAMES:
                edits += renamed(data, mask, place, form)
            else:
                one = pointer_sum(data, mask, depths, place, form, ends)
                if same and s.marks:
                    low, high = one.begin - starts[n], one.end - starts[n]
                    # brackets around the whole left side may or may not be marked
                    if low >= 0 and (s.marks[0] < low or rows[n][low:s.marks[0]].strip(b"(")) or (
                            s.marks[1] != high if high <= len(rows[n]) else s.marks[1] <= s.column):
                        raise Refused("the compiler's marks delimit another expression")
                edits += one.edits
                ends[one.end] = one.begin
            written.setdefault(form, set()).add(place)
        except Refused as why:
            for s, _, _ in named:
                refuse(s, str(why))
    import_at = None
    try:
        more, import_at = import_edits(data, mask, written)
        edits += more
    except Refused as why:
        for place in written.pop(b"alloc"):
            edits.remove((place, place + len(b"alloc"), _RENAMES[b"alloc"]))
            for s, _, _ in todo[place, b"alloc"]:
                refuse(s, str(why))
        edits += import_edits(data, mask, written)[0]
    settled = done | {(place, form) for form, places in written.items() for place in places}
    # --moved: a line one log could not place and another did, wherever it stands, is not refused
    bad = set()
    for s, why in refused:
        spots = [(starts[n] + at[s.column - 1], s.form) for n, (at, _) in elsewhere(s)]
        if not spots or not all(x in settled for x in spots):
            bad.add((s.line, s.column, why, s.shown))
    return Plan(data, mask, edits, import_at, frozenset(place for place, _ in settled),
                Counter({form: len(places) for form, places in written.items()}), len(done), sorted(bad))


def plan_file(rel):
    """The counts of one source file: (file, {form: places to rewrite}, already rewritten, refused)."""
    plan = file_plan(rel)
    return rel, plan.forms, plan.done, plan.refused


def write_file(rel):
    """Writes one source file with its places rewritten."""
    plan = file_plan(rel)
    new = rewritten(plan.data, plan.edits)
    if plan.import_at is not None:
        lines = new.split(b"\n")
        lines.insert(plan.import_at, IMPORT)
        new = b"\n".join(lines)
    (_ROOT / rel).write_bytes(new)


def function_span(lines, first, last):
    """[from, to) of the lines of the function or method that holds lines `first` to `last`."""
    begin = min(first, len(lines) - 1)
    while begin and not _TOP.match(lines[begin]):
        begin -= 1
    inside = lines[begin].startswith((b"struct", b"trait"))
    if inside:
        k = min(first, len(lines) - 1)
        while k > begin and not _METHOD.match(lines[k]):
            k -= 1
        begin = k
    end = max(last, begin + 1)
    while end < len(lines) and not (_TOP.match(lines[end]) or inside and _METHOD.match(lines[end])):
        end += 1
    return begin, end


def uses_of(data, mask, start, stop):
    """(what, the base's text, offset, end of the left side) of every place in [start, stop) that could be a form: `[`, `+`,
    `-` or a name. The base is empty for a name that follows none, and may be a number before a `+` or `-`: the end of an
    earlier sum."""
    for m in _FORMS.finditer(data, start, stop):
        at, what = m.start(), m.group().lstrip(b".")
        if not mask[at]:
            continue
        left = code_before(data, mask, at) if what in (b"+", b"-") else at
        base = b"" if what in _NAMES else base_text(data, mask, left)
        if what in _NAMES or base and base not in _KEYWORDS and (what in (b"+", b"-") or not base[:1].isdigit()):
            yield what, base, at, left


@functools.lru_cache(maxsize=256)
def function_uses(rel, begin, end):
    """{(what, base): {True, False}} of the places in lines [begin, end) of a file: True where the new form is written or
    will be, False where it is not. A sum counts when its base is its first term."""
    plan = file_plan(rel)
    data, mask, lines = plan.data, plan.mask, plan.data.split(b"\n")
    at = sum(len(x) + 1 for x in lines[:begin])
    out = {}
    for what, base, place, left in uses_of(data, mask, at, at + sum(len(x) + 1 for x in lines[begin:end])):
        if what == b"[" and subscript(data, mask, place)[1] in ("an empty subscript",):
            continue  # `p[]` is written alike before and after
        if what in (b"+", b"-") and (base[:1].isdigit() or not stands_alone(data, mask, left - len(base))):
            continue
        out.setdefault((what, base), set()).add(
            place in plan.sites or what == b"[" and subscript(data, mask, place)[1] == "already")
    return out


def added_lines(text, uses):
    """(the added lines `text` with the forms rewritten that `uses` decides, [(base, why)] left undecided)."""
    mask, edits, left, ends = code_mask(text), [], [], {}
    depths = line_depths(text, mask)
    for what, base, at, before in uses_of(text, mask, 0, len(text)):
        known, pointer = uses.get((what, base)), uses.get((b"[", base))
        try:
            if what == b"[":
                first, _ = subscript(text, mask, at)
                if first < 0:
                    continue
                if known == {True}:
                    edits.append((first, first, WORD))
                elif known == {True, False}:
                    raise Refused("written both ways in the function")
                elif known is None and not _PARAMETERS.match(base):
                    raise Refused("not indexed elsewhere in the function")
            elif what in (b"+", b"-"):
                follows = before in ends
                if not follows and not stands_alone(text, mask, before - len(base)):
                    continue
                if what == b"-" and (follows or known != {True} and pointer == {True}):
                    raise Refused("a step back or the distance of two pointers")  # both are written with a minus
                if not follows and known != {True} and not (known is None and pointer == {True}):
                    if known == {True, False}:
                        raise Refused("written both ways in the function")
                    continue
                whole = text[at + 1:at + 2] == b"="
                one = pointer_sum(text, mask, depths, at, _SUMS[(what == b"-") + 2 * whole], ends)
                edits += one.edits
                ends[one.end] = one.begin
            elif what in (b"UnsafePointer", b"__del__") or known == {True}:
                edits += renamed(text, mask, at, what)
            elif what == b"unsafe_ptr" and known is None:
                continue  # a list's and a buffer's `unsafe_ptr` is not deprecated
            elif known is None and pointer == {True}:
                edits += renamed(text, mask, at, what)
            elif known == {True, False}:
                raise Refused("written both ways in the function")
            elif known is None and pointer is None:
                raise Refused("`%s` is not used so elsewhere in the function" % what.decode())
        except Refused as why:
            left.append((base or what, str(why)))
    return rewritten(text, edits), left


def patch_target(root, name):
    """The repository path of a patch's `a/<name>` (sabotage patches are relative to src/)."""
    for base in ("src/", ""):
        if (root / (base + name)).is_file():
            return base + name
    return ""


def plan_patch(rel):
    """(patch, its new bytes or None when it does not change, [(target, reason)] refused, [(target, base, why)] left)."""
    old = (_ROOT / rel).read_bytes()
    lines = old.split(b"\n")
    out, refused, left = list(lines), [], []
    target, i, drift = "", 0, 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(b"--- ") and lines[i + 1:i + 2] and lines[i + 1].startswith(b"+++ "):
            name = line[4:].split(b"\t")[0].decode("utf-8", "surrogateescape")
            target = patch_target(_ROOT, name[2:]) if name.startswith("a/") else ""
            if target not in _PLACES or not file_plan(target).edits:
                target = ""
            i, drift = i + 2, 0
            continue
        m = _HUNK.match(line)
        head = i
        i += 1
        if not m:
            continue
        olds = int(m.group(2)) if m.group(2) is not None else 1
        news = int(m.group(4)) if m.group(4) is not None else 1
        sizes = olds, news
        quoted, added = [], []
        while i < len(lines) and (olds or news):
            mark = lines[i][:1]
            if mark in (b" ", b"-", b""):
                quoted.append(i)
                olds -= 1
            if mark in (b" ", b"+", b""):
                news -= 1
            if mark == b"+":
                added.append(i)
            i += 1
        if not target:
            continue
        plan = file_plan(target)
        have = plan.data.split(b"\n")
        want = [lines[k][1:] for k in quoted]
        guess = int(m.group(1)) - (1 if want else 0) + drift
        at = nearest(have, want, guess)
        if at is None:
            refused.append((target, "a hunk at line %d quotes lines the file does not hold" % int(m.group(1))))
            continue
        drift += at - guess
        now = rewritten(plan.data, plan.edits).split(b"\n")
        for n, k in enumerate(quoted):
            if have[at + n] != now[at + n]:
                out[k] = lines[k][:1] + now[at + n]
        if added:
            uses = function_uses(target, *function_span(have, at, at + len(want)))
            for run in runs_of(added):
                text, open_ = added_lines(b"\n".join(lines[k][1:] for k in run), uses)
                left += [(target, base.decode("utf-8", "replace"), why) for base, why in open_]
                for k, new in zip(run, text.split(b"\n")):
                    out[k] = b"+" + new
        if plan.import_at is not None and at < plan.import_at < at + len(want):  # the hunk quotes both of its neighbours
            k = quoted[plan.import_at - at]
            out[k] = b" " + IMPORT + b"\n" + out[k]
            out[head] = b"@@ -%s,%d +%s,%d @@" % (m.group(1), sizes[0] + 1, m.group(3), sizes[1] + 1) + line[m.end():]
    new = b"\n".join(out)
    return rel, (new if new != old else None), refused, left


def nearest(have, want, guess):
    """Where `want` stands in `have`, the place nearest to `guess` (as `git apply` takes it), or None."""
    if not want:
        return max(0, min(guess, len(have)))
    spots = [k for k in range(len(have) - len(want) + 1) if have[k] == want[0] and have[k:k + len(want)] == want]
    return min(spots, key=lambda k: abs(k - guess)) if spots else None


def runs_of(numbers):
    """The runs of consecutive numbers."""
    runs = []
    for n in numbers:
        if runs and runs[-1][-1] == n - 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    return runs


# ----------------------------------------------------------------------------------------------------------- the pass

def wanted(rel, limits):
    """Whether a repository path is under one of the limits (none: every path)."""
    return not limits or any(rel == p or rel.startswith(p + "/") for p in limits)


def limit_paths(root, given):
    """The PATH arguments as repository paths; SystemExit(2) for one that is in neither the repository nor src/."""
    out = []
    for p in given:
        p = p.rstrip("/")
        hit = next((q for q in (p, "src/" + p) if (root / q).exists()), None)
        if hit is None:
            print("getitem_rewrite: no such file or directory: %s" % p, file=sys.stderr)
            raise SystemExit(2)
        out.append(hit)
    return out


def logs_of(given):
    """[(log file, which --log argument)] (a directory: every *.log under it)."""
    out = []
    for group, p in enumerate(map(Path, given)):
        if p.is_dir():
            out += [(q, group) for q in sorted(p.rglob("*.log"))]
        elif p.is_file():
            out.append((p, group))
        else:
            print("getitem_rewrite: no such log: %s" % p, file=sys.stderr)
            raise SystemExit(2)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", action="append", required=True, help="a build log, or a directory of *.log")
    ap.add_argument("--write", action="store_true", help="change the files (default: count only)")
    ap.add_argument("--moved", action="store_true", help="the logs are of an earlier commit: find lines that moved")
    ap.add_argument("--jobs", type=int, default=0, help="processes (default: the cores this process may use)")
    ap.add_argument("--report", help="also write every line to this file")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]), help="the repository")
    ap.add_argument("paths", nargs="*", metavar="PATH")
    a = ap.parse_args(argv)
    root, jobs = Path(a.root).resolve(), a.jobs or cores()
    limits, logs, said = limit_paths(root, a.paths), logs_of(a.log), []

    def say(text):
        said.append(text)
        print(text)

    places, absent = {}, Counter()
    with ProcessPoolExecutor(jobs) as pool:
        found = {}
        for (_, group), one in zip(logs, pool.map(read_log, [p for p, _ in logs])):
            for (logged, line, column, form, shown), marks in one.items():
                found.setdefault(logged, set()).add(Site(line, column, form, shown, marks, group))
    for logged, sites in found.items():
        rel = in_tree(root, logged)
        if not rel:
            absent[logged.rsplit("/", 1)[-1]] += len({s[:3] for s in sites})
            continue
        for path, its in by_form(root, rel, sites, a.moved).items():
            if wanted(path, limits):
                places.setdefault(path, set()).update(its)
    places = {rel: sorted(sites, key=lambda s: (s.line, s.column, s.form, s.shown, s.group, s.marks or ()))
              for rel, sites in sorted(places.items())}
    patches = sorted(str(p.relative_to(root)) for p in (root / "src").rglob("*.patch"))

    with ProcessPoolExecutor(jobs, initializer=_start, initargs=(str(root), places, a.moved)) as pool:
        files = list(pool.map(plan_file, places, chunksize=8))
        planned = list(pool.map(plan_patch, patches, chunksize=32))
        change = [rel for rel, forms, _, _ in files if forms]
        if a.write:
            list(pool.map(write_file, change, chunksize=8))
    changed = [(rel, new) for rel, new, _, _ in planned if new is not None]
    if a.write:
        for rel, new in changed:
            (root / rel).write_bytes(new)

    by_dir, by_name = Counter(), Counter()
    for rel, forms, _, _ in files:
        by_dir["/".join(rel.split("/")[:2])] += sum(forms.values())
        by_name.update(forms)
    for name, n in sorted(by_dir.items(), key=lambda x: (-x[1], x[0])):
        if n:
            say("GETITEM DIR %s %d" % (name, n))
    for form, n in sorted(by_name.items(), key=lambda x: (-x[1], x[0])):
        say("GETITEM FORM %s %d" % (form.decode(), n))
    refused = 0
    for rel, _, _, bad in files:
        for line, column, why, shown in bad:
            refused += 1
            say("GETITEM REFUSED %s:%d:%d %s | %s" % (rel, line, column, why, shown.decode("utf-8", "replace").strip()))
    bad_hunks = open_ = 0
    for rel, _, bad, left in planned:
        for target, why in bad:
            bad_hunks += 1
            say("GETITEM REFUSED %s (%s) %s" % (rel, target, why))
        for target, base, why in left:
            open_ += 1
            say("GETITEM LEFT %s (%s) added line: %s[...] %s" % (rel, target, base, why))
    for name, n in sorted(absent.items()):
        say("GETITEM ABSENT %s %d places in a file the build wrote or the tree no longer has" % (name, n))
    say("GETITEM TOTAL %s files=%d places=%d already=%d refused=%d patches=%d patch_hunks_refused=%d added_left=%d "
        "absent=%d logs=%d jobs=%d" % ("written" if a.write else "counted", len(change), sum(by_name.values()),
                                       sum(n for _, _, n, _ in files), refused, len(changed), bad_hunks, open_,
                                       sum(absent.values()), len(logs), jobs))
    if a.report:
        Path(a.report).write_text("\n".join(said) + "\n", encoding="utf-8")
    return 1 if refused or bad_hunks else 0


if __name__ == "__main__":
    raise SystemExit(main())
