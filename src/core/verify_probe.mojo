# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH INPUT WORD A TAMPERED VERIFY TEST MOVES, AND WHERE TO (lane w872, 2026-12-25). Verify is started and judged
through the exported C functions (`mojolearn_verify_run`; `mojolearn_function_call` of verification.tamper_test); this
file only says what a tampered run changes.

THE DEFECT IT REPAIRS. The tamper moved the first normal word of a test's first array by one unit in its last place and
nothing else. An operation that saturates, rounds, thresholds, takes a sign, bins, sorts or selects can answer the same
bits for that one word: MinMaxScaler(clip=True) on the shared fixture moves -0.25, the column's smallest value, to one
unit below it, the new smallest value, whose scaled value is the range's lower end both times
(identity.minmax-scaler-clip read MATCHED under its tamper). The verify was not blind; the chosen word was.

THE CHOICES. Choice 0 is the old one (one word, `units` units in its last place). A test whose digest did not move takes
the next choice (core/core_verify.mojo `_choose_again`), until its digest moves or no choice is left; a test that no
choice moves is reported as not caught, so an operation that drops its input still fails.
  1 .. 18   the words of one array: the array number (c - 1) // 6 among those the test hands over (the first, the
            second, the third; a fixture fit: X, then y), moved by the rule (c - 1) % 6 + 1 of `probe_moved`:
            1 a word strictly inside the array's range goes more than half way to the range's farther end and stays
              inside (a clip, a threshold, a bin edge or a rounding grid sees it: it does not start at an end)
            2 the last word and the first greatest one change places (the greatest one and the first least one where
              the last word is the greatest): an argmax, an order
            3 the first half takes the second half's words (a label, a cluster, a count, a rank)
            4 the whole array reversed (a selection by position, an argmin)
            5 every greatest word goes more than half way to the least (a maximum, a range)
            6 every least word goes more than half way to the greatest (a minimum)
  19 .. 34  a stated value of the test (a constructor's, a call's, a function's keyword): the value number
            (c - 19) // 2, up (c - 19 even) or down. Only for a test that hands over no array word at all (every
            choice before was refused for want of one): a fitted state's digest may hold its settings, so a moved
            setting proves nothing of a test whose arrays were moved unseen, and that test stays not caught
The six rules put only values between the array's own least and greatest into it, so a class code, a token id, a
probability or a mask stays a valid one; an input the operation then refuses is passed over for the next choice.
Every choice is a function of the test's own words, its number and `units` alone: the same on every column, so a
challenge's two parties move the same word.

THE BUMP WORD (VerifyLane.bump, VerifyAsk.bump): units (1 .. 255) + 256 * choice. One word, so every place that moved a
word by the bump receives the choice with it.

Cost: nothing on any product path. An untampered verify reads none of this; a tampered one a few integer operations a
test, and one more run of a test for each choice that did not reach its digest."""
from std.math import floor, isinf, isnan

#: the bump word: units + VERIFY_PROBE_STEP * choice
comptime VERIFY_PROBE_STEP = 256
#: the rules of one array (`probe_moved`), the arrays tried, and so the choices that move an array's words
comptime VERIFY_PROBE_RULES = 6
comptime VERIFY_PROBE_ARRAYS = 3
comptime VERIFY_PROBE_WORDS = VERIFY_PROBE_RULES * VERIFY_PROBE_ARRAYS
#: the choices that move a stated value: eight values, each up and down
comptime VERIFY_PROBE_VALUES = 16
#: the last choice
comptime VERIFY_PROBE_LAST = VERIFY_PROBE_WORDS + VERIFY_PROBE_VALUES
#: what every refusal of a test that gives no word to move says (core/verify_run.mojo)
comptime VERIFY_PROBE_NO_WORD = "word to tamper with"


def probe_choice(bump: Int) -> Int:
    """The choice a bump word names (0: the first word by its units)."""
    return bump // VERIFY_PROBE_STEP


def probe_units(bump: Int) -> Int:
    """The units a bump word names (1 .. 255)."""
    return bump % VERIFY_PROBE_STEP


def probe_rule(bump: Int) -> Int:
    """The rule of `probe_moved` a bump word names, 0 for choice 0 and for a choice that moves a stated value."""
    var c = probe_choice(bump)
    if c < 1 or c > VERIFY_PROBE_WORDS:
        return 0
    return (c - 1) % VERIFY_PROBE_RULES + 1


def probe_skip(bump: Int) -> Int:
    """How many of the test's arrays the choice passes over before the one it moves."""
    var c = probe_choice(bump)
    if c < 1 or c > VERIFY_PROBE_WORDS:
        return 0
    return (c - 1) // VERIFY_PROBE_RULES


def probe_value(bump: Int) -> Int:
    """The stated-value choice (0 .. VERIFY_PROBE_VALUES - 1) a bump word names, -1 for a choice that moves a word."""
    return probe_choice(bump) - VERIFY_PROBE_WORDS - 1 if probe_choice(bump) > VERIFY_PROBE_WORDS else -1


def _finite(v: Float64) -> Bool:
    return not (isnan(v) or isinf(v))


def _stepped(v: Float64, units: Int, whole: Bool) -> Float64:
    """`v` moved where the array holds one value only: a whole number by 1, a real one by an eighth of its size or more
    (of 1 for a zero)."""
    if whole:
        return v + 1.0
    var size = abs(v) if v != 0.0 else Float64(1.0)
    return v + size * (Float64(128 + units) / 1024.0)


def _toward(v: Float64, far: Float64, units: Int, whole: Bool) -> Float64:
    """`v` moved more than half and less than three quarters of the way to `far` (another value): between the two; a
    whole number stays one, and goes to `far` itself where none lies between."""
    var moved = v + (far - v) * (Float64(512 + units) / 1024.0)
    if whole:
        moved = floor(moved)
        if moved == v:
            moved = far
    return moved


def probe_moved(mut v: List[Float64], rule: Int, units: Int, whole: Bool):
    """The array `v` moved in place by `rule` (module note, 1 .. 6). `whole`: its elements are whole numbers (codes,
    ids, counts, masks). An array of one value only has each word the rule names stepped (`_stepped`) instead. A word
    that is not finite is never moved by rules 1 and 2. Once per tampered run, over a fixture's few dozen words."""
    var n = len(v)
    var lo = Float64(0.0)
    var hi = Float64(0.0)
    var first = -1
    var last = -1
    for i in range(n):  # small-loop(a light fixture's words: tens, once per tampered run)
        if not _finite(v[i]):
            continue
        if first < 0:
            first = i
            lo = v[i]
            hi = v[i]
        last = i
        lo = min(lo, v[i])
        hi = max(hi, v[i])
    if first < 0:
        if n > 0:
            v[0] = Float64(units)
        return
    var flat = lo == hi
    if rule == 1:
        var at = first
        for i in range(n):  # small-loop(the same words)
            if v[i] > lo and v[i] < hi:
                at = i
                break
        if flat:
            v[at] = _stepped(v[at], units, whole)
            return
        if v[at] == lo or v[at] == hi:
            v[at] = hi if v[at] == lo else lo  # (no word inside: a mask, two codes)
            return
        v[at] = _toward(v[at], hi if hi - v[at] >= v[at] - lo else lo, units, whole)
        return
    if rule == 2:
        if flat:
            v[last] = _stepped(v[last], units, whole)
            return
        var end = lo if v[last] == hi else hi
        for i in range(n):  # small-loop(the same words)
            if v[i] == end:
                v[i] = v[last]
                v[last] = end
                return
        return
    if rule >= 5:
        var end = hi if rule == 5 else lo
        for i in range(n):  # small-loop(the same words)
            if v[i] == end:
                v[i] = _stepped(end, units, whole) if flat else _toward(end, lo if rule == 5 else hi, units, whole)
        return
    if rule == 3:
        var half = n // 2
        for i in range(half):  # small-loop(the first half of the same words)
            v[i] = _stepped(v[i], units, whole) if flat else v[n - half + i]
        return
    if flat:
        for i in range(n):  # small-loop(the same words)
            v[i] = _stepped(v[i], units, whole)
        return
    for i in range(n // 2):  # small-loop(the same words)
        var kept = v[i]
        v[i] = v[n - 1 - i]
        v[n - 1 - i] = kept


def probe_number(v: Float64, bump: Int, whole: Bool) -> Float64:
    """A stated number moved by a stated-value choice: a whole one by 1, a real one by an eighth of its size or more (of
    1 for a zero), up for an even choice and down for an odd one."""
    var step = _stepped(v, probe_units(bump), whole) - v
    if whole:
        step = 1.0
    return v - step if probe_value(bump) % 2 == 1 else v + step


def probe_letter(c: Int, shift: Int) -> Int:
    """The ASCII letter or digit `c` moved to ANOTHER of its kind (a to z, A to Z, 0 to 9; `shift` >= 0), so a text
    still reads as the text it was; -1 for any other byte."""
    if c >= 48 and c <= 57:
        return 48 + (c - 48 + 1 + shift % 9) % 10
    if c >= 65 and c <= 90:
        return 65 + (c - 65 + 1 + shift % 25) % 26
    if c >= 97 and c <= 122:
        return 97 + (c - 97 + 1 + shift % 25) % 26
    return -1


def probe_letter_at(bytes: List[UInt8], bump: Int) -> Int:
    """Which byte of a text the choice moves: the first ASCII letter or digit from (choice's part) of the text on,
    around its end; -1 for a text without one."""
    var n = len(bytes)
    if n == 0:
        return -1
    var start = (n * (probe_choice(bump) % (VERIFY_PROBE_WORDS + 1))) // (VERIFY_PROBE_WORDS + 1)
    for k in range(n):  # small-loop(one light text's bytes)
        var i = (start + k) % n
        if probe_letter(Int(bytes[i]), 0) >= 0:
            return i
    return -1


def probe_text(mut bytes: List[UInt8], bump: Int) -> Bool:
    """The text `bytes` with one letter or digit moved (`probe_letter_at`, `probe_letter`); whether it holds one."""
    var i = probe_letter_at(bytes, bump)
    if i < 0:
        return False
    bytes[i] = UInt8(probe_letter(Int(bytes[i]), probe_units(bump) - 1))
    return True
