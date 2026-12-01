# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What every conformal method shares (lane nf-conformal, 2026-12-01): the pinned finite-sample rank, the order
statistic it selects, the fold assignment and the uniform draws, the fixed-order sum.

WHERE IT RUNS. The host cores, in float64, on every installation (`device="gpu"` is refused by the family's door):
the plan row for conformal prediction is a CPU method, its cost is the user's model, and what is left is a sort of
the calibration scores plus elementwise work. Every row-independent loop is split across the cores
(`host_parallelize`); every result word is a function of its own inputs only, so the task count moves no bit.

ARITHMETIC. Scores and bounds are IEEE subtractions, additions, absolute values and divisions (correctly rounded on
every machine); a product goes through `identical_mul64` (no fused multiply-add on any compiler). No
transcendental function is called anywhere in the family.

THE HAZARD ROWS (the decisions a floating value makes; each is pinned here and named in docs/families/conformal.md):

1. THE RANK. The finite-sample conformal quantile at confidence c over m scores is the k-th smallest score with
   k = ceil((m + 1) c), computed as the ceiling of ONE correctly rounded float64 product fl((m + 1) * c) (the
   pinned multiply: never fused, never in float32, never recomputed from 1 - alpha). IEEE multiplication is
   correctly rounded on every machine, so k is the same word everywhere; for a decimal level it is the textbook
   rank (10 * 0.9 rounds to 9.0 exactly, so k = 9, as numpy.ceil gives). A two-sided tail uses the level
   fl(1 + c) * 0.5 (`half_level`); the lower rank of CV+ is (m + 1) - k, floor((m + 1)(1 - c)) by the identity.
2. THE ORDER STATISTIC. The selected word is the k-th smallest VALUE; ties between equal scores cannot change it
   (equal words are the same word; -0.0 is folded to +0.0 by `canon0` before any sort, so the two zeros never tie
   with different words).
3. TOO FEW SCORES. k > m (the level asks for more than the calibration set holds): +infinity, or the largest score
   where the public call says so (`allow_infinite_bounds=False`, MAPIE's clip). k <= 0: -infinity.
4. FOLDS. Row i's fold is a pure function of (seed, i, n, n_splits): rows are ordered by the 52 high bits of the
   Philox position key `draw_permutation_key(resample_key(seed, KIND_FOLDS), 0, i)`, ties by the row index, and
   the ordered rows are cut into n_splits runs, the first n mod n_splits one row longer (scikit-learn's KFold
   sizes). The task count, the launch order and the request size do not enter.
5. UNIFORM DRAWS (randomized APS / RAPS): draw i of stream s is `draw_unit_float(resample_key(seed, s), 0, i)`,
   a float32 in [0, 1) widened exactly to float64.
"""
from std.math import inf
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_sort64 import host_sort_ids64
from core.resample_index_map import resample_key, draw_unit_float, draw_permutation_key
from checks.numerics import identical_mul64

comptime F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime WP = MutPointer[Int, MutUntrackedOrigin]

#: The Philox kind words of this family (core/resample_index_map.mojo uses 1 .. 7). Each is its own stream under
#: one seed: `resample_key(seed, kind)` hashes the eight bytes of each, so a kind never aliases another family's.
comptime CONFORMAL_KIND_FOLDS: UInt64 = 0x434F4E4600000001
comptime CONFORMAL_KIND_CALIBRATION: UInt64 = 0x434F4E4600000002
comptime CONFORMAL_KIND_TEST: UInt64 = 0x434F4E4600000003

#: The fixed chunk of `fixed_sum` (rows per chunk): a constant, never the core count.
comptime CONFORMAL_SUM_CHUNK = 2048

#: The largest calibration or training size the rank arithmetic accepts (the exact comparison needs n + 1 < 2^53;
#: the doors refuse at 2^31, far below).
comptime CONFORMAL_MAX_ROWS = 1 << 31


@always_inline
def mul(a: Float64, b: Float64) -> Float64:
    """The correctly rounded product, never fused into a neighbouring add."""
    return identical_mul64(a, b)


@always_inline
def canon0(x: Float64) -> Float64:
    """x with -0.0 folded to +0.0 (x + 0.0 under round-to-nearest); every other word unchanged."""
    return x + 0.0


@always_inline
def pos_inf() -> Float64:
    return inf[DType.float64]()


@always_inline
def neg_inf() -> Float64:
    return -inf[DType.float64]()


@always_inline
def tasks_for(n: Int, work: Int) -> Int:
    """The task count of a row-independent split of `n` units (each unit's answer is a function of its own inputs:
    the count moves no bit)."""
    var t = host_predict_task_count_work(n, work)
    return t if t > 1 else 1


# ---------------------------------------------------------------- hazard row 1: the rank


@always_inline
def ceil_word(p: Float64) -> Int:
    """ceil(p) of a finite word, from the truncation (no libm call): the next integer up unless p is one."""
    var t = Int(p)
    if Float64(t) < p:
        return t + 1
    return t


def rank_at_least(n1: Int, c: Float64) -> Int:
    """k = ceil(fl(n1 * c)): ONE correctly rounded float64 product (the pinned multiply, never fused, never formed
    from 1 - alpha), then its ceiling (hazard row 1). For n1 = m + 1 this is the conformal rank ceil((m + 1) c)."""
    return ceil_word(mul(Float64(n1), c))


def half_level(c: Float64) -> Float64:
    """The one-tail level of a central interval at confidence c: fl(1 + c) * 0.5 (the halving is exact)."""
    return mul(1.0 + c, 0.5)


def rank_half_upper(n1: Int, c: Float64) -> Int:
    """k = ceil(fl(n1 * half_level(c))): the rank of each tail of a two-sided correction at confidence c."""
    return ceil_word(mul(Float64(n1), half_level(c)))


# ---------------------------------------------------------------- hazard rows 2 and 3: the order statistic


def sorted_words(values: F64P, n: Int) -> List[Float64]:
    """`values` ascending (the parallel stable sort of core/host_sort64.mojo, then a parallel gather). The values
    hold no NaN (the doors refuse one) and no -0.0 (every score passes `canon0`)."""
    var ids = host_sort_ids64(values, n)
    var out = List[Float64](length=n, fill=0.0)
    if n < 1:
        return out^
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var ip = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def gather(unit: Int) {imm chunk, imm n, imm op, imm ip, imm values}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            op[j] = values[ip[j]]

    host_parallelize(gather, units)
    _ = len(ids)
    return out^


@always_inline
def order_stat(sorted: F64P, m: Int, k: Int, clip: Bool) -> Float64:
    """The k-th smallest of the m ascending words (1-based; hazard row 3 outside 1 .. m): k <= 0 is -infinity; k > m
    is +infinity, or the largest word when `clip` (and m > 0)."""
    if k <= 0:
        return neg_inf()
    if k > m:
        if clip and m > 0:
            return sorted[m - 1]
        return pos_inf()
    return sorted[k - 1]


@always_inline
def order_stat_low(sorted: F64P, m: Int, k: Int, clip: Bool) -> Float64:
    """The lower tail's k-th smallest (1-based): k <= 0 is -infinity, or the smallest word when `clip`."""
    if k <= 0:
        if clip and m > 0:
            return sorted[0]
        return neg_inf()
    if k > m:
        return pos_inf()
    return sorted[k - 1]


# ---------------------------------------------------------------- hazard rows 4 and 5: folds and draws


@always_inline
def fold_of_position(p: Int, n: Int, n_splits: Int) -> Int:
    """The fold of the p-th row in the shuffled order: n_splits runs, the first n mod n_splits one row longer."""
    var q = n // n_splits
    var r = n % n_splits
    var border = r * (q + 1)
    if p < border:
        return p // (q + 1)
    return r + (p - border) // q


def assign_folds(n: Int, n_splits: Int, seed: UInt64, folds: I32P):
    """Every row's fold (hazard row 4). n_splits == n is leave-one-out: row i is fold i (no draw)."""
    if n < 1:
        return
    var units = tasks_for(n, 4 * n)
    var chunk = host_predict_chunk(n, units)
    if n_splits == n:

        def own(unit: Int) {imm chunk, imm n, imm folds}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                folds[i] = Int32(i)

        host_parallelize(own, units)
        return
    var key = resample_key(seed, CONFORMAL_KIND_FOLDS)
    var keys = List[Float64](length=n, fill=0.0)
    var kp = F64P(unsafe_from_address=Int(keys.unsafe_ptr()))

    def draw(unit: Int) {imm chunk, imm n, imm kp, imm key}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows: one Philox position each
            # The 52 high bits are exact in a float64 (< 2^53); a tie is broken by the row index (the sort's rule).
            kp[i] = (draw_permutation_key(key, 0, i) >> UInt64(12)).cast[DType.float64]()

    host_parallelize(draw, units)
    var ids = host_sort_ids64(kp, n)
    var ip = WP(unsafe_from_address=Int(ids.unsafe_ptr()))

    def place(unit: Int) {imm chunk, imm n, imm ip, imm folds, imm n_splits}:
        for p in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's shuffled positions
            folds[ip[p]] = Int32(fold_of_position(p, n, n_splits))

    host_parallelize(place, units)
    _ = len(keys)
    _ = len(ids)


@always_inline
def unit_draw(key: UInt64, i: Int) -> Float64:
    """Draw i of the stream `key` (hazard row 5): a float32 uniform in [0, 1) widened exactly."""
    return Float64(draw_unit_float(key, 0, i))


# ---------------------------------------------------------------- the fixed-order sum


def fixed_sum(values: F64P, n: Int) -> Float64:
    """The sum of n words in ONE order on every machine: chunks of CONFORMAL_SUM_CHUNK rows, each folded ascending
    (one task per chunk), then the chunk totals folded ascending. Neither the core count nor the task count enters."""
    if n < 1:
        return 0.0
    var chunks = (n + CONFORMAL_SUM_CHUNK - 1) // CONFORMAL_SUM_CHUNK
    var totals = List[Float64](length=chunks, fill=0.0)
    var tp = F64P(unsafe_from_address=Int(totals.unsafe_ptr()))

    def part(c: Int) {imm values, imm n, imm tp}:
        var s = 0.0
        for i in range(c * CONFORMAL_SUM_CHUNK, min((c + 1) * CONFORMAL_SUM_CHUNK, n)):  # this chunk, ascending
            s += values[i]
        tp[c] = s

    host_parallelize(part, chunks)
    var total = 0.0
    for c in range(chunks):  # small-loop(chunk totals, ascending: n / 2048 words)
        total += totals[c]
    return total


# ---------------------------------------------------------------- admission scans (across the cores)


def first_bad_code(codes: F64P, n: Int, k_classes: Int) -> Int:
    """The first row whose word is not an integer in [0, K), or -1. Each task finds its own first; the smallest
    over the tasks is the answer, whatever the task count."""
    if n < 1:
        return -1
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var firsts = List[Int](length=units, fill=-1)
    var fp = WP(unsafe_from_address=Int(firsts.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm codes, imm k_classes, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var c = codes[i]
            if not (c >= 0.0 and c < Float64(k_classes)) or Float64(Int(c)) != c:
                fp[unit] = i
                return

    host_parallelize(scan, units)
    for u in range(units):  # small-loop(tasks, ascending: the first task with a bad row holds the first)
        if firsts[u] >= 0:
            return firsts[u]
    return -1


def first_not_positive(values: F64P, n: Int) -> Int:
    """The first row whose word is not > 0, or -1 (the same task rule as `first_bad_code`)."""
    if n < 1:
        return -1
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var firsts = List[Int](length=units, fill=-1)
    var fp = WP(unsafe_from_address=Int(firsts.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm values, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if not (values[i] > 0.0):
                fp[unit] = i
                return

    host_parallelize(scan, units)
    for u in range(units):  # small-loop(tasks, ascending)
        if firsts[u] >= 0:
            return firsts[u]
    return -1


def codes_from_labels(labels: F64P, n: Int, classes: F64P, k_classes: Int, dst: F64P) -> Int:
    """dst[i] = the index of labels[i] in `classes` (ascending, distinct: a fitted classifier's `classes_`), by
    binary search on the exact word; the first row whose label is not a class, or -1. Rows across the cores."""
    if n < 1:
        return -1
    var units = tasks_for(n, n * 8)
    var chunk = host_predict_chunk(n, units)
    var firsts = List[Int](length=units, fill=-1)
    var fp = WP(unsafe_from_address=Int(firsts.unsafe_ptr()))

    def find(unit: Int) {imm chunk, imm n, imm labels, imm classes, imm k_classes, imm dst, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var x = labels[i]
            var lo = 0
            var hi = k_classes
            while lo < hi:  # small-loop(log2 K: binary search)
                var mid = (lo + hi) // 2
                if classes[mid] < x:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < k_classes and classes[lo] == x:
                dst[i] = Float64(lo)
            elif fp[unit] < 0:
                fp[unit] = i

    host_parallelize(find, units)
    for u in range(units):  # small-loop(tasks, ascending)
        if firsts[u] >= 0:
            return firsts[u]
    return -1


def take_rows(src: F64P, cols: Int, rows: List[Int], dst: F64P):
    """dst row j = src row rows[j] (C order, `cols` words a row), across the cores."""
    var n = len(rows)
    if n < 1:
        return
    var rp = WP(unsafe_from_address=Int(rows.unsafe_ptr()))
    var units = tasks_for(n, n * cols)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm src, imm cols, imm rp, imm dst}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's taken rows
            var s = src + rp[j] * cols
            var d = dst + j * cols
            for c in range(cols):  # small-loop(columns of one row)
                d[c] = s[c]

    host_parallelize(body, units)
    _ = len(rows)
