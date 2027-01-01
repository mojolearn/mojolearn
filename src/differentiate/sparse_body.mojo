# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A JACOBIAN WHOSE NONZEROS ARE KNOWN, BY FEWER SWEEPS THAN IT HAS COLUMNS (Curtis, Powell and Reid, 1974; Coleman and More, 1983): columns
that share no row form a group, and one forward sweep along the sum of a group's directions holds all of its columns, each row's number that of the
one column that reaches the row.

THE GROUPS (group_columns; lane w1432). Let b be the widest row's reach, from its first nonzero to its last. j mod b is a grouping of any pattern, for
two columns that share a row stand less than b apart; where some row has b nonzeros no grouping has fewer, and it is the answer. Any other pattern is
coloured greedily: the columns are taken in a FIXED MIXED ORDER, by a bijection of their numbers that scatters neighbours (`_mixed`), and a column's
group is the least in which no column before it, in that order, shares a row with it. Of that and j mod b the one of fewer groups is the answer, the
colouring where they have as many. The answer is this definition's alone.
WHY NOT THE COLUMNS' OWN ORDER: a column waits for every earlier one that meets it, and in their own order a band's columns are one chain as long as the
matrix is wide. In a mixed order the longest chain grows as the logarithm of the width for rows of a few nonzeros (Jones and Plassmann, A parallel
graph coloring heuristic, 1993).
A pattern's column is a line of bits. `gc_cell` settles a column once every earlier column that shares a row with it is settled, so its cells may run in
any order, or at once, and be run again until none is left: a column's group is written once, and a thread that reads a neighbour too early waits for the
next pass.

THE SWEEPS (sparse_jacobian). Unit g makes group g's, in 64-bit words, and writes every entry of its columns: 0 where the pattern has none, the sweep's
number where it has one. A group no column is in is no work. Of groups the caller gave, a column that shares a row with another of its group has none
(`gc_given`), and is NaN (`sj_lost`): no sweep of theirs tells the two apart.

One thread a cell; the caller's words only; no allocation, no state."""
from core.d64_words import D64_NAN, D64_ONE, D64_ZERO
from optimize.simplex_body import VF, VI, VW
from usermodel.eval import um_forward, um_header, um_ref, um_tangent
from usermodel.words import UH_OUT

# ---- the ints of a call
comptime SJ_M = 0       # the rows, the program's values
comptime SJ_N = 1       # the columns
comptime SJ_D = 2       # the program's inputs: the columns' variables, then args' numbers
comptime SJ_SLOTS = 3   # the words of one evaluation
comptime SJ_WORDS = 4   # the words of a column's bits
comptime SJ_MARKS = 5   # the words of the groups' bits a column sees
comptime SJ_LEN = 6

comptime _ROWS_A_WORD = 32

#: a plan's and a workspace's 64-bit words, the type of differentiate/words.mojo PW (written out: optimize links this body without that family's words)
comptime PW = MutPointer[UInt64, MutAnyOrigin]


def sj_line(count: Int) -> Int:
    """The words that `count` bits take."""
    return (count + _ROWS_A_WORD - 1) // _ROWS_A_WORD


@always_inline
def gc_packed(t: Int, spec: VI, pattern: VF, bits: VI):
    """Word w of column j, t = j SJ_WORDS + w: bit b stands for row 32 w + b."""
    var words = Int(spec[SJ_WORDS])
    var j = t // words
    var first = (t - j * words) * _ROWS_A_WORD
    var n = Int(spec[SJ_N])
    var made = Int32(0)
    for i in range(first, min(first + _ROWS_A_WORD, Int(spec[SJ_M]))):  # small-loop(a word's rows)
        if pattern[i * n + j] != Float32(0):
            made |= Int32(1) << Int32(i - first)
    bits[t] = made


@always_inline
def _meet(words: Int, bits: VI, j: Int, k: Int) -> Bool:
    """Whether columns j and k share a row."""
    for w in range(words):  # their bits
        if (bits[j * words + w] & bits[k * words + w]) != Int32(0):
            return True
    return False


@always_inline
def gc_row(i: Int, n: Int, pattern: VF, mut wide: Int, mut full: Int):
    """Row i's reach from its first nonzero to its last, and how many it has."""
    var first = -1
    var last = -1
    full = 0
    for j in range(n):  # the row's columns
        if pattern[i * n + j] != Float32(0):
            first = j if first < 0 else first
            last = j
            full += 1
    wide = last - first + 1 if first >= 0 else 0


@always_inline
def _mixed(j: Int) -> UInt32:
    """Column j's place in the fixed order: a bijection of 32-bit words (the last steps of Appleby's MurmurHash3, which is in the public domain)."""
    var h = UInt32(j)
    h = h ^ (h >> UInt32(16))
    h = h * UInt32(0x85EBCA6B)
    h = h ^ (h >> UInt32(13))
    h = h * UInt32(0xC2B2AE35)
    return h ^ (h >> UInt32(16))


@always_inline
def gc_cell(j: Int, spec: VI, bits: VI, groups: VI, marks: VI) -> Bool:
    """Column j (module note). Whether it is settled. `marks`: its own SJ_MARKS words."""
    if groups[j] >= Int32(0):
        return True
    for k in range(Int(spec[SJ_MARKS])):  # the groups' bits
        marks[k] = Int32(0)
    var words = Int(spec[SJ_WORDS])
    var place = _mixed(j)
    for k in range(Int(spec[SJ_N])):  # the columns before it
        if not (_mixed(k) < place) or not _meet(words, bits, j, k):
            continue
        var theirs = Int(groups[k])
        if theirs < 0:
            return False
        marks[theirs // _ROWS_A_WORD] = marks[theirs // _ROWS_A_WORD] | (Int32(1) << Int32(theirs % _ROWS_A_WORD))
    var least = 0
    while ((marks[least // _ROWS_A_WORD] >> Int32(least % _ROWS_A_WORD)) & Int32(1)) != Int32(0):  # small-loop(the groups so far)
        least += 1  # (at most n - 1 groups are marked, and there are bits for one more)
    groups[j] = Int32(least)
    return True


@always_inline
def gc_given(j: Int, spec: VI, bits: VI, given: VI, groups: VI):
    """Column j's group as the caller gave it; -1, none, for one outside 0 .. n - 1 or shared with a column that meets this one."""
    var n = Int(spec[SJ_N])
    var g = given[j]
    var fine = g >= Int32(0) and Int(g) < n
    if fine:
        for k in range(n):  # the columns
            if k != j and given[k] == g and _meet(Int(spec[SJ_WORDS]), bits, j, k):
                fine = False
                break
    groups[j] = g if fine else Int32(-1)


@always_inline
def sj_sweep(g: Int, spec: VI, plan: PW, x: VW, args: VW, pattern: VF, groups: VI, fun: VW, jac: VW, ws: PW):
    """Group g's columns; unit 0 writes the program's values too. `ws`: 2 SJ_SLOTS words, the values and their tangents."""
    var m = Int(spec[SJ_M])
    var n = Int(spec[SJ_N])
    var slots = Int(spec[SJ_SLOTS])
    var some = g == 0
    for k in range(slots):  # the tangents
        ws[unsafe_offset=slots + k] = D64_ZERO
    for j in range(n):  # the variables
        ws[unsafe_offset=j] = x[j]
        if Int(groups[j]) == g:
            ws[unsafe_offset=slots + j] = D64_ONE
            some = True
    if not some:
        return
    for k in range(Int(spec[SJ_D]) - n):  # args' numbers
        ws[unsafe_offset=n + k] = args[k]
    um_forward[DType.uint64](plan, ws)
    var at = um_header[DType.uint64](plan, UH_OUT)
    if g == 0:
        var values = um_ref[DType.uint64](plan, ws, at)
        for i in range(m):  # the program's values
            fun[i] = values[unsafe_offset=i]
    um_tangent[DType.uint64](plan, ws, ws.unsafe_offset(slots))
    for j in range(n):  # the group's columns
        if Int(groups[j]) != g:
            continue
        for i in range(m):  # the rows
            # (an answer below 0 is a constant)
            jac[i * n + j] = ws[unsafe_offset=slots + at + i] if at >= 0 and pattern[i * n + j] != Float32(0) else D64_ZERO


@always_inline
def sj_lost(t: Int, n: Int, groups: VI, jac: VW):
    """Entry t, of a column without a group."""
    if groups[t % n] < Int32(0):
        jac[t] = D64_NAN
