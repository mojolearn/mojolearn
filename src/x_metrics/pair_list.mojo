# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONTINGENCY STATISTICS OF MANY CLASSES (lane w1092): x_metrics/contingency.mojo's answers without its ka x kb
matrix, from the list of the pairs of classes that hold a row (at most n of them). The caller sorts the rows by the second
class, then stably by the first (two `group_sort` stages, metrics/metrics_exp_common_run.mojo `pair_list_stages`), so equal
pairs lie side by side. Units of the metric program: the host column and every device run the same statements.

- `pair_stats` (op 115, the caller's): q = [A, B, OFFA, OFFB, ORDA, ORDB, n, ka, kb, OUT, MI, LIST], one problem; ORDB the
  rows by B, ORDA the places of ORDB by A, OFFA and OFFB the classes' starts. OUT's words (PAIR_*): the pair confusion P
  (2 x 2 Int64), the entropies E, with MI != 0 the mutual information, and with LIST >= 0 how many pairs there are (Int32):
  LIST holds their first classes, second classes and counts (n Int32 words each, that many written), by first class, then by
  second.
  - `pl_place` (117): the classes of the row at each place; `pl_size` (118): each class's size (Int64).
  - `pl_count` (119): at a pair's first place how many rows hold it, 0 at its others: a binary search of its first class's
    rows, which are sorted by the second.
  - `pl_square` (120), `pl_confusion` (121): the exact Int64 sums and P (the sizes' own by `ct_isum`).
  - the entropies by `ct_ent`; `pl_mi` (122): `mi_term` of each pair, a record a place, folded as `mi_cell`'s are.
  - `pl_fill` (123): the list, each chunk at its own offset (`ck_cnt`, `ck_off`).
- `size_emi` (op 116, the caller's): q = [SZA, ORDA, OFFA, ka, SZB, ORDB, OFFB, kb, n, OUT, W], one problem: the expected
  mutual information at OUT. A cell's term depends on the two classes' sizes alone, and the distinct sizes of one side sum
  to n at most, so there are at most W = the largest w with w (w + 1) / 2 <= n of them: W x W terms, each times the number
  of its class pairs. SZ the sizes (Int32), ORD the classes by size, OFF the sizes' starts (a `group_sort` over n + 1 sizes).
  - `se_head` (124): at a size's first place how many classes have it, else 0; `se_fill` (125): the distinct sizes and
    those numbers, compacted; `se_cell` (126): one term, `emi_pair` times both numbers.

The folds take the records in another grouping than the matrix form's, so the last bits of MI and the expected MI may differ
from it; the form is a function of the class counts alone, the same on every column.
"""
from core.soft_f64 import SF64_ZERO, sf64_mul
from x_metrics.common import FP, IP, p, ldi, sti
from x_metrics.contingency import CT_IREC, FF_REC, emi_pair, i2f, ld_i64, mi_term, st_i64
from x_metrics.tail import st64

comptime OP_PAIR_STATS = 115
comptime OP_SIZE_EMI = 116
comptime OP_PL_PLACE = 117
comptime OP_PL_SIZE = 118
comptime OP_PL_COUNT = 119
comptime OP_PL_SQUARE = 120
comptime OP_PL_CONFUSION = 121
comptime OP_PL_MI = 122
comptime OP_PL_FILL = 123
comptime OP_SE_HEAD = 124
comptime OP_SE_FILL = 125
comptime OP_SE_CELL = 126

#: places per chunk of the sums and of the list
comptime PL_CH = 1024


def pl_place_unit(t: Int, f: FP, q: IP):
    """q = [A, B, ORDA, ORDB, AA, BB, NW, n]; t = place: AA[t], BB[t] the classes of the row there. Unit 0 also writes n at
    NW, the slot count `ck_cnt` reads."""
    var row = ldi(f, p(q, 3) + ldi(f, p(q, 2) + t))
    sti(f, p(q, 4) + t, ldi(f, p(q, 0) + row))
    sti(f, p(q, 5) + t, ldi(f, p(q, 1) + row))
    if t == 0:
        sti(f, p(q, 6), p(q, 7))


def pl_size_unit(t: Int, f: FP, q: IP):
    """q = [OFF, OUT]; t = class: OUT[t] = OFF[t + 1] - OFF[t] (Int64)."""
    var OFF = p(q, 0)
    st_i64(f, p(q, 1) + 2 * t, ldi(f, OFF + t + 1) - ldi(f, OFF + t))


def pl_count_unit(t: Int, f: FP, q: IP):
    """q = [AA, BB, OFFA, V]; t = place: V[t] = the rows of the pair that starts there, 0 where none starts."""
    var BB = p(q, 1)
    var a = ldi(f, p(q, 0) + t)
    var b = ldi(f, BB + t)
    var v = 0
    if t == ldi(f, p(q, 2) + a) or ldi(f, BB + t - 1) != b:
        var lo = t + 1
        var hi = ldi(f, p(q, 2) + a + 1)
        while lo < hi:  # the first place of class a past b
            var mid = (lo + hi) // 2
            if ldi(f, BB + mid) > b:
                hi = mid
            else:
                lo = mid + 1
        v = lo - t
    sti(f, p(q, 3) + t, v)


def pl_square_unit(t: Int, f: FP, q: IP):
    """q = [V, n, S, CH]; t = chunk: the sum of the squares of its counts (Int64) at S + 2 t."""
    var CH = p(q, 3)
    var s = 0
    for i in range(t * CH, min(p(q, 1), t * CH + CH)):
        var v = ldi(f, p(q, 0) + i)
        s += v * v
    st_i64(f, p(q, 2) + 2 * t, s)


def pl_confusion_unit(t: Int, f: FP, q: IP):
    """q = [S, NI, SV, NC, n, P]; unit 0: `ct_pairs`' P from the chunk sums of the sizes' squares (`ct_isum`'s records at S)
    and of the counts' (SV)."""
    if t != 0:
        return
    var r2 = 0
    var c2 = 0
    for c in range(p(q, 1)):
        r2 += ld_i64(f, p(q, 0) + CT_IREC * c)
        c2 += ld_i64(f, p(q, 0) + CT_IREC * c + 2)
    var sq = 0
    for c in range(p(q, 3)):
        sq += ld_i64(f, p(q, 2) + 2 * c)
    var n = p(q, 4)
    var P = p(q, 5)
    st_i64(f, P, n * n - c2 - r2 + sq)
    st_i64(f, P + 2, c2 - sq)
    st_i64(f, P + 4, r2 - sq)
    st_i64(f, P + 6, sq - n)


def pl_mi_unit(t: Int, f: FP, q: IP):
    """q = [V, AA, BB, R, K, n, T]; t = place: `mi_term` of the pair that starts there (0 where none does), a float-float
    record at T + FF_REC t."""
    var v = ldi(f, p(q, 0) + t)
    var term = SF64_ZERO
    if v > 0:
        term = mi_term(v, ld_i64(f, p(q, 3) + 2 * ldi(f, p(q, 1) + t)), ld_i64(f, p(q, 4) + 2 * ldi(f, p(q, 2) + t)),
                       p(q, 5))
    var T = p(q, 6) + FF_REC * t
    st64(f, T, term)
    st64(f, T + 2, SF64_ZERO)


def pl_fill_unit(t: Int, f: FP, q: IP):
    """q = [V, AA, BB, S, CH, n, LIST]; t = chunk: the pairs that start in it, from the list's place S[t] on."""
    var n = p(q, 5)
    var CH = p(q, 4)
    var j = ldi(f, p(q, 3) + t)
    var LIST = p(q, 6)
    for i in range(t * CH, min(n, t * CH + CH)):
        var v = ldi(f, p(q, 0) + i)
        if v != 0:
            sti(f, LIST + j, ldi(f, p(q, 1) + i))
            sti(f, LIST + n + j, ldi(f, p(q, 2) + i))
            sti(f, LIST + 2 * n + j, v)
            j += 1


def se_head_unit(t: Int, f: FP, q: IP):
    """q = [SZ, ORD, OFF, KEEP, k, NW]; t = place among the k classes by size: KEEP[t] = how many classes have the size that
    starts there, else 0. Unit 0 also writes k at NW."""
    var s = ldi(f, p(q, 0) + ldi(f, p(q, 1) + t))
    var at = ldi(f, p(q, 2) + s)
    sti(f, p(q, 3) + t, ldi(f, p(q, 2) + s + 1) - at if t == at else 0)
    if t == 0:
        sti(f, p(q, 5), p(q, 4))


def se_fill_unit(t: Int, f: FP, q: IP):
    """q = [SZ, ORD, KEEP, S, CH, k, DST, W]; t = chunk: its distinct sizes at DST, how many classes have each at DST + W."""
    var CH = p(q, 4)
    var j = ldi(f, p(q, 3) + t)
    for i in range(t * CH, min(p(q, 5), t * CH + CH)):
        var m = ldi(f, p(q, 2) + i)
        if m != 0 and j < p(q, 7):
            sti(f, p(q, 6) + j, ldi(f, p(q, 0) + ldi(f, p(q, 1) + i)))
            sti(f, p(q, 6) + p(q, 7) + j, m)
            j += 1


def se_cell_unit(t: Int, f: FP, q: IP):
    """q = [DA, CA, DB, CB, W, n, T]; t = i W + j: the expected MI's term of the sizes i and j times the number of class
    pairs that have them, a float-float record (0 past the distinct sizes, CA and CB of them)."""
    var W = p(q, 4)
    var i = t // W
    var j = t - i * W
    var hi = SF64_ZERO
    var lo = SF64_ZERO
    if i < ldi(f, p(q, 1)) and j < ldi(f, p(q, 3)):
        emi_pair(hi, lo, ldi(f, p(q, 0) + i), ldi(f, p(q, 2) + j), p(q, 5))
        var many = i2f(ldi(f, p(q, 0) + W + i) * ldi(f, p(q, 2) + W + j))
        hi = sf64_mul(hi, many)
        lo = sf64_mul(lo, many)
    var T = p(q, 6) + FF_REC * t
    st64(f, T, hi)
    st64(f, T + 2, lo)
