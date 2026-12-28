# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The model_selection splitters' one random draw: a permutation of 0..n-1.

DEVIATION 6108 (THE RNG MAPPING). scikit-learn draws its shuffles from
numpy's Mersenne Twister (`rng.permutation`, `rng.shuffle`, `rng.choice`),
whose stream no GPU reproduces. Here every permutation is the SORT of the
row indices by a counter-based key, `splitmix_pair(i, salt)` from
checks/fixture_rng.mojo, ties (none in practice: the key is a bijection of
i for a fixed salt) broken by the index. The permutation is a pure function
of (n, salt) on every column; the Python side derives `salt` from the
caller's `random_state` and the draw's position in the splitter's sequence.
A heapsort gives the same answer as any correct sort of a strict order.
"""
from x_metrics.common import FP, IP, p, ld, ldi, ldu, sti, stu
from checks.fixture_rng import splitmix_pair, splitmix64_finalizer, GOLDEN64
from checks.numerics import identical_log


@always_inline
def unsigned_word_pair(q: IP, low: Int, high: Int) -> UInt64:
    # Stage parameters are signed Int32 ABI words, but this pair encodes
    # unsigned bits. Mask each at the final width before combining them:
    # a negative low word must not set every bit of the high word. The
    # retained 50de draw diagnostic exposed that contamination in the
    # nested UInt64(UInt32(...)) conversion, on both native and old drivers.
    var lo = UInt64(p(q, low)) & UInt64(0xFFFFFFFF)
    var hi = UInt64(p(q, high)) & UInt64(0xFFFFFFFF)
    return (hi << 32) | lo


@always_inline
def _salt(q: IP) -> Int:
    return Int(unsigned_word_pair(q, 2, 3))


@always_inline
def _before(salt: Int, i: Int, j: Int) -> Bool:
    var ki = splitmix_pair(i, salt)
    var kj = splitmix_pair(j, salt)
    return ki < kj or (ki == kj and i < j)


def _sift(f: FP, O: Int, salt: Int, start: Int, n: Int):
    var root = start
    while True:
        var child = 2 * root + 1
        if child >= n:
            return
        if child + 1 < n and _before(salt, ldi(f, O + child), ldi(f, O + child + 1)):
            child += 1
        if _before(salt, ldi(f, O + root), ldi(f, O + child)):
            var tmp = ldi(f, O + root)
            sti(f, O + root, ldi(f, O + child))
            sti(f, O + child, tmp)
            root = child
        else:
            return


def permute_unit(t: Int, f: FP, q: IP):
    """q = [n, OUT, salt_lo, salt_hi]; t = 0. OUT[0..n) = the permutation."""
    if t != 0:
        return
    _heap_permute(f, p(q, 1), p(q, 0), _salt(q))


def _heap_permute(f: FP, O: Int, n: Int, salt: Int):
    """OUT[0..n) at O = the permutation of (n, salt) (`permute_unit`'s
    heapsort; shared with `permute_drawn_unit`)."""
    for i in range(n):
        sti(f, O + i, i)
    if n < 2:
        return
    var start = n // 2 - 1
    while start >= 0:
        _sift(f, O, salt, start, n)
        start -= 1
    var end = n - 1
    while end > 0:
        var tmp = ldi(f, O)
        sti(f, O, ldi(f, O + end))
        sti(f, O + end, tmp)
        _sift(f, O, salt, 0, end)
        end -= 1


@always_inline
def fold_of_position(i: Int, n: Int, K: Int) -> Int:
    """KFold's contiguous folds of a row order: the first n % K folds hold
    n // K + 1 positions, the rest n // K (lane metrics-apple2)."""
    var qn = n // K
    var r = n - qn * K
    var big = r * (qn + 1)
    if i < big:
        return i // (qn + 1)
    return r + (i - big) // qn


@always_inline
def st_row64(f: FP, at: Int, row: Int):
    """A row index as a little-endian Int64 in two words (low, high = 0):
    the Python side reads the words straight into an array('q')."""
    sti(f, at, row)
    sti(f, at + 1, 0)


def fold_rows_unit(t: Int, f: FP, q: IP):
    """q = [n, K, CODE, ORD, OUT, SZ]; t = 0 (lane metrics-apple2). Every
    fold's (test, train) rows of a K-fold split, as Int64 words.

    ORD >= 0: CODE[ORD[i]] = the contiguous fold of position i first
    (KFold over the row order ORD); ORD < 0: CODE holds each row's fold
    (StratifiedKFold's test_folds). A code outside [0, K) is a train row of
    every fold. Then for each fold f: SZ[f] = its test count c, and
    OUT[2nf ..) = its test rows ascending, then its train rows ascending,
    each row two words (`st_row64`). The planner replaces this one walk
    with fr_scatter / fr_cnt / fr_off / fr_fill (x_metrics/par.mojo): a
    stable partition's output is unique, so the words are these."""
    if t != 0:
        return
    var n = p(q, 0)
    var K = p(q, 1)
    var CODE = p(q, 2)
    var ORD = p(q, 3)
    var OUT = p(q, 4)
    var SZ = p(q, 5)
    if ORD >= 0:
        for i in range(n):
            sti(f, CODE + ldi(f, ORD + i), fold_of_position(i, n, K))
    for fo in range(K):
        var c = 0
        for i in range(n):
            if ldi(f, CODE + i) == fo:
                c += 1
        sti(f, SZ + fo, c)
        var base = OUT + 2 * n * fo
        var a = 0
        var b = c
        for i in range(n):
            if ldi(f, CODE + i) == fo:
                st_row64(f, base + 2 * a, i)
                a += 1
            else:
                st_row64(f, base + 2 * b, i)
                b += 1


def rows64_unit(t: Int, f: FP, q: IP):
    """q = [IN, OUT]; t = row: the Int32 word IN[t] as the Int64 words
    OUT[2t], OUT[2t + 1] (`st_row64`; lane metrics-apple2), so a
    permutation reaches Python as an array('q') without a Python int per
    row. One unit per row; nothing to plan."""
    st_row64(f, p(q, 1) + 2 * t, ldi(f, p(q, 0) + t))


def strat_codes_unit(t: Int, f: FP, q: IP):
    """q = [ENC, ORD, OFF, PB, CUM, K, CODE]; t = position in ORD (lane
    metrics-apple2). StratifiedKFold's row -> fold: ORD lists the rows by
    class (a stable group_sort of ENC, so class c's rows are
    ORD[OFF[c] ..) in row order) and row r = ORD[t] is class c's j-th row,
    j = t - OFF[c]. Its slot in the class's fold list is pos = PB[OFF[c] +
    j] (the class's permutation, laid out at PB + OFF[c]; PB < 0 = no
    shuffle, pos = j), and the list is fold f repeated CUM[c(K+1) + f + 1]
    - CUM[c(K+1) + f] times in f order, so CODE[r] = the f whose range
    holds pos: model_selection.StratifiedKFold's per_class lists, the same
    fold for every row. One unit per row; nothing to plan."""
    var r = ldi(f, p(q, 1) + t)
    var c = ldi(f, p(q, 0) + r)
    var off = ldi(f, p(q, 2) + c)
    var j = t - off
    var PB = p(q, 3)
    var pos = j if PB < 0 else ldi(f, PB + off + j)
    var K = p(q, 5)
    var base = p(q, 4) + c * (K + 1)
    var fo = 0
    while fo < K - 1 and ldi(f, base + fo + 1) <= pos:
        fo += 1
    sti(f, p(q, 6) + r, fo)


@always_inline
def _am_count(f: FP, CNT: Int, SUB: Int, j: Int) -> Int:
    """Class j's count: CNT[j], less SUB[j] when SUB >= 0."""
    var c = ldi(f, CNT + j)
    if SUB >= 0:
        c -= ldi(f, SUB + j)
    return c


def approx_mode_unit(t: Int, f: FP, q: IP):
    """q = [k, CNT, SUB, n_draws, OUT, PRIOR, USED, seed_lo, seed_hi,
    base_lo, base_hi]; t = class (lane py-runtime-b; it was Python's
    `model_selection._approximate_mode`). scikit-learn's `_approximate_mode`
    in exact integers over the k class counts c_j = CNT[j] (- SUB[j] when
    SUB >= 0): OUT[t] = floor(c_t * n_draws / total), plus one when class t
    is handed a remainder draw. The remainders are handed out by descending
    r_j = c_j * n_draws mod total; a group of equal remainders is taken
    whole while it fits, and the one group it cuts takes the classes whose
    positions (j ascending within the group) come first in the counter-RNG
    permutation of the group (`permute_unit`'s order: ascending
    splitmix_pair(position, salt), ties by position). The salt is the
    splitters' draw number base + PRIOR[0] (0 when PRIOR < 0) of the seed,
    `_mix64(seed * GOLDEN + draw + 1)` (CounterRng._salt); the class at
    position 0 of a cut group sets USED[0] = 1 (one draw consumed; USED is a
    zeroed slot). One unit per class, each reading the k counts: no class
    waits for another, so the words are the same on every column."""
    var k = p(q, 0)
    if t >= k:
        return
    var CNT = p(q, 1)
    var SUB = p(q, 2)
    var n_draws = p(q, 3)
    var total = 0
    var fl_sum = 0
    var ct = _am_count(f, CNT, SUB, t)
    for j in range(k):
        total += _am_count(f, CNT, SUB, j)
    if total <= 0:
        sti(f, p(q, 4) + t, 0)
        return
    for j in range(k):
        fl_sum += (_am_count(f, CNT, SUB, j) * n_draws) // total
    var need = n_draws - fl_sum
    var rem_t = (ct * n_draws) % total
    var greater = 0
    var equal = 0
    var pos = 0
    for j in range(k):
        var r = (_am_count(f, CNT, SUB, j) * n_draws) % total
        if r > rem_t:
            greater += 1
        elif r == rem_t:
            equal += 1
            if j < t:
                pos += 1
    var plus = 0
    if need > greater:
        if need >= greater + equal:
            plus = 1
        else:
            var take = need - greater
            var seed = unsigned_word_pair(q, 7, 8)
            var draw = unsigned_word_pair(q, 9, 10)
            var PRIOR = p(q, 5)
            if PRIOR >= 0:
                draw += UInt64(ldi(f, PRIOR))
            var salt = Int(splitmix64_finalizer(seed * GOLDEN64 + draw + 1))
            var key = splitmix_pair(pos, salt)
            var rank = 0
            for g in range(equal):
                var kg = splitmix_pair(g, salt)
                if kg < key or (kg == key and g < pos):
                    rank += 1
            if rank < take:
                plus = 1
            if pos == 0:
                sti(f, p(q, 6), 1)
    sti(f, p(q, 4) + t, (ct * n_draws) // total + plus)


def group_take_unit(t: Int, f: FP, q: IP):
    """q = [KEY, ORD, OFF, P, OUT]; t = position j in group order (lane
    ne2-b-search-workers, N056). ORD lists the rows group by group (a
    stable group_sort of KEY, group g at ORD[OFF[g] ..)), and P holds each
    group's permutation at its own offset (P[OFF[g] + i], the `permute`
    stages of the draws in group order). OUT[j] = ORD[OFF[g] + P[j]] for the
    group g of position j: each group's rows permuted by its own draw, the
    word `gather_i64(ORD + OFF[g], size_g, P + OFF[g])` gave. One unit per
    position, no unit reads another's output: the same words on every
    column."""
    var ORD = p(q, 1)
    var g = ldi(f, p(q, 0) + ldi(f, ORD + t))
    var start = ldi(f, p(q, 2) + g)
    sti(f, p(q, 4) + t, ldi(f, ORD + start + ldi(f, p(q, 3) + t)))


def take_rows64_unit(t: Int, f: FP, q: IP):
    """q = [TAB, IDX, OUT]; t = i (lane ne2-b-search-workers, N056):
    TAB[IDX[i]] as the Int64 words OUT[2i], OUT[2i + 1] (`st_row64`), the
    word `gather_i64(TAB, n, IDX)` gave, read back as an int64 row Array.
    One unit per row; nothing to plan."""
    st_row64(f, p(q, 2) + 2 * t, ldi(f, p(q, 0) + ldi(f, p(q, 1) + t)))


def gather_i32_unit(t: Int, f: FP, q: IP):
    """q = [TAB, IDX, OUT]; t = i (lane vdf-scope-split, 2026-11-24):
    OUT[i] = TAB[IDX[i]], int32 words. StratifiedKFold's first-seen class
    codes from the caller's sorted-order codes and the k-word rank table the
    helper table's `MH_FIRST_SEEN_RES` returned, so the n codes go up once,
    as the program's own input, and never come back as first-seen codes.
    The word the helper gather `gather_i32` gave. One unit per row; nothing
    to plan."""
    sti(f, p(q, 2) + t, ldi(f, p(q, 0) + ldi(f, p(q, 1) + t)))


def value_code_unit(t: Int, f: FP, q: IP):
    """q = [TAB, K, SRC, OUT, IDS]; t = i: OUT[i] is the code of the label SRC[i], a Float32 word, or with IDS an Int32 read
    as a number: TAB holds the K distinct labels ascending, then their K codes. A label that is not among them has the code
    -1. The comparison is of numbers (-0 is 0) and of the words as they are (no flush). OUT may be SRC. One unit a row;
    nothing to plan."""
    var tab = p(q, 0)
    var k = p(q, 1)
    var v = Float32(ldi(f, p(q, 2) + t)) if p(q, 4) != 0 else f.unsafe_load(p(q, 2) + t)
    var lo = 0
    var hi = k
    while lo < hi:  # (the first label not below v)
        var mid = (lo + hi) // 2
        if f.unsafe_load(tab + mid) < v:
            lo = mid + 1
        else:
            hi = mid
    var code = -1
    if lo < k:
        if f.unsafe_load(tab + lo) == v:
            code = ldi(f, tab + k + lo)
    sti(f, p(q, 3) + t, code)


def column_code_unit(t: Int, f: FP, q: IP):
    """q = [TAB, SRC, OUT]; t = i, a cell of a row-major matrix of codes, each column's own: TAB holds the number of
    columns, each column's first entry, then the entries of every column's codes; OUT[i] is the cell's entry, a word. OUT may
    be SRC. One unit a cell; nothing to plan."""
    var tab = p(q, 0)
    var columns = ldi(f, tab)
    var entry = ldi(f, tab + 1 + t % columns) + ldi(f, p(q, 1) + t)
    sti(f, p(q, 2) + t, ldi(f, tab + 1 + columns + entry))


def column_take_unit(t: Int, f: FP, q: IP):
    """q = [SRC, WIDTH, TAB, M, OUT, NEG]; t = i: a row-major block of rows of WIDTH words at SRC, of which TAB names M
    columns: OUT[i] is the word of row i / M in the column TAB[i % M], with NEG its Float32 negated (the sign bit turned: no
    flush, a zero too). OUT and SRC do not overlap. One unit a word; nothing to plan."""
    var m = p(q, 3)
    var row = t // m
    var word = ldu(f, p(q, 0) + row * p(q, 1) + ldi(f, p(q, 2) + t - row * m))
    stu(f, p(q, 4) + t, word ^ UInt32(0x80000000) if p(q, 5) != 0 else word)


def rank_code_unit(t: Int, f: FP, q: IP):
    """q = [FALL, COUNT, SRC, OUT]; t = i: OUT[i] is the place of the Float32 SRC[i] among the distinct numbers FALL lists
    falling (a `bin_curve` stage's thresholds, flushed as every unit loads them), counted from the smallest; the word at
    COUNT says how many they are. SRC[i] is one of them. One unit a row; nothing to plan."""
    var count = ldi(f, p(q, 1))
    var v = ld(f, p(q, 2) + t)
    var lo = 0
    var hi = count
    while lo < hi:  # (the first number not above v)
        var mid = (lo + hi) // 2
        if ld(f, p(q, 0) + mid) > v:
            lo = mid + 1
        else:
            hi = mid
    sti(f, p(q, 3) + t, count - 1 - lo)


@always_inline
def _order_key(word: UInt32) -> UInt32:
    """A Float32's bits as an integer that orders as the numbers do, both zeros one: glm/qn_infer.mojo `_argmax_key`'s."""
    if word & UInt32(0x7FFFFFFF) == UInt32(0):
        return UInt32(0x80000000)
    if word >> 31 == UInt32(0):
        return word | UInt32(0x80000000)
    return ~word


def largest_code_unit(t: Int, f: FP, q: IP):
    """q = [SRC, WIDTH, OUT]; t = i, a row of a row-major Float32 block: OUT[i] is the class a classifier's predict reads off
    the row's scores. WIDTH 1: 1 for a number above zero, else 0. Wider: the first of the largest; a NaN is never larger,
    and nothing is larger than a NaN met first. Decided on the bits, so a subnormal counts on an Apple GPU too. OUT and SRC
    do not overlap. One unit a row; nothing to plan."""
    var width = p(q, 1)
    var row = p(q, 0) + t * width
    var first = ldu(f, row)
    var nan = first & UInt32(0x7FFFFFFF) > UInt32(0x7F800000)
    if width == 1:
        sti(f, p(q, 2) + t, 1 if not nan and _order_key(first) > UInt32(0x80000000) else 0)
        return
    var best = 0
    var most = _order_key(first)
    for c in range(1, width):
        var word = ldu(f, row + c)
        var key = _order_key(word)
        if not nan and word & UInt32(0x7FFFFFFF) <= UInt32(0x7F800000) and key > most:
            best = c
            most = key
    sti(f, p(q, 2) + t, best)


def log_word_unit(t: Int, f: FP, q: IP):
    """q = [SRC, OUT]; t = i: OUT[i] is the natural logarithm of the Float32 SRC[i], flushed as every unit loads it (0:
    minus infinity). OUT may be SRC. One unit a word; nothing to plan."""
    f.unsafe_store(p(q, 1) + t, identical_log(ld(f, p(q, 0) + t)))


def as_float_unit(t: Int, f: FP, q: IP):
    """q = [SRC, OUT]; t = i: the Int32 SRC[i] as a Float32. OUT may be SRC. One unit a row; nothing to plan."""
    f.unsafe_store(p(q, 1) + t, Float32(ldi(f, p(q, 0) + t)))


def permute_drawn_unit(t: Int, f: FP, q: IP):
    """q = [n, OUT, seed_lo, seed_hi, base_lo, base_hi, USED, n_used]; t = 0
    (lane ne2-b-search-workers, N086). `permute_unit` for a draw whose
    number is only known on the device: draw = base + USED[0] + ..
    + USED[n_used - 1] (the draws `approx_mode` stages of the same program
    consumed), salt = `_mix64(seed * GOLDEN + draw + 1)` (CounterRng._salt,
    as approx_mode_unit derives its tie salt). The same permutation the
    host-salted `permute` stage gives for that draw."""
    if t != 0:
        return
    var seed = unsigned_word_pair(q, 2, 3)
    var draw = unsigned_word_pair(q, 4, 5)
    var USED = p(q, 6)
    for i in range(p(q, 7)):
        draw += UInt64(ldi(f, USED + i))
    _heap_permute(f, p(q, 1), p(q, 0), Int(splitmix64_finalizer(seed * GOLDEN64 + draw + 1)))


def strat_take_unit(t: Int, f: FP, q: IP):
    """q = [k, ORD, OFF, P, MODES, TRAIN, TEST]; t = position j in class
    order (lane ne2-b-search-workers, N086). StratifiedShuffleSplit's
    per-class selection of one split: ORD lists the rows class by class
    (class c at ORD[OFF[c] ..), ascending), P holds class c's permutation at
    P + OFF[c], MODES the train counts n_c then the test counts t_c (the
    approx_mode stages). Position i = j - OFF[c] of class c goes to
    TRAIN[sum n_c' (c' < c) + i] when i < n_c, to TEST[sum t_c' (c' < c) +
    i - n_c] when n_c <= i < n_c + t_c, and nowhere otherwise; the word is
    ORD[OFF[c] + P[j]]: what the two per-class `gather_i64` calls wrote.
    One unit per position, reading only inputs and earlier stages."""
    var k = p(q, 0)
    var OFF = p(q, 2)
    var MODES = p(q, 4)
    var c = 0
    while c + 1 < k and ldi(f, OFF + c + 1) <= t:
        c += 1
    var start = ldi(f, OFF + c)
    var i = t - start
    var n_c = ldi(f, MODES + c)
    var t_c = ldi(f, MODES + k + c)
    if i >= n_c + t_c:
        return
    var word = ldi(f, p(q, 1) + start + ldi(f, p(q, 3) + t))
    var before = 0
    if i < n_c:
        for j in range(c):
            before += ldi(f, MODES + j)
        sti(f, p(q, 5) + before + i, word)
    else:
        for j in range(c):
            before += ldi(f, MODES + k + j)
        sti(f, p(q, 6) + before + i - n_c, word)
