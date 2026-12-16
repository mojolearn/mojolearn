# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the search's score tables and of the permutation test's p-value
(device wave, lane dw-msel-parallel, 2026-11-21): the per-candidate mean and
standard deviation over the folds, the candidates' ranks, the index of the
best candidate and the p-value, on native Float64 tables.

The scores are the door's (bindings/msel_search_door.mojo: each is one
member call's result); the door packs what is computed here into
`cv_results_`. The means and deviations are the host passes `row_means_f64`
and `row_stds_f64` (core/array_helpers_impl.mojo), unchanged.

Nothing here is split across cores: a table is candidates x folds Float64
words (a few kilobytes), its passes are linear and the fits that produced it
are what the search's workers run in parallel.

No Python object is read, built or called here.
"""
from std.builtin.sort import sort
from core.array_helpers_impl import row_means_f64, row_stds_f64


def _score_ptr(values: List[Float64]) -> MutPointer[Float64, MutUntrackedOrigin]:
    """The address of a score buffer the caller keeps alive past the pass."""
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))


def _score_table(rows: List[List[Float64]], m: Int, k: Int) -> List[Float64]:
    """The m x k table of `rows` in one C-order buffer."""
    var flat = List[Float64](length=m * k, fill=0.0)
    for i in range(m):  # driver-loop: over candidates
        for j in range(k):  # driver-loop: over folds
            flat[i * k + j] = rows[i][j]
    return flat^


def msel_row_means(rows: List[List[Float64]]) raises -> List[Float64]:
    """`fsum(row) / len(row)` of each row (`row_means_f64`)."""
    var m = len(rows)
    var k = len(rows[0]) if m else 0
    var res = List[Float64](length=m, fill=0.0)
    if m and k:
        var flat = _score_table(rows, m, k)
        if row_means_f64(_score_ptr(flat), _score_ptr(res), m, k):
            raise Error("-inf + inf in fsum")
        _ = flat  # keep the storage alive through the pass above
    return res^


def msel_row_stds(rows: List[List[Float64]], means: List[Float64]) raises -> List[Float64]:
    """Each row's population standard deviation about its mean
    (`row_stds_f64`)."""
    var m = len(rows)
    var res = List[Float64](length=m, fill=0.0)
    if m == 0:
        return res^
    var k = len(rows[0])
    if k == 0:
        return res^
    var flat = _score_table(rows, m, k)
    var mu = means.copy()
    row_stds_f64(_score_ptr(flat), _score_ptr(mu), _score_ptr(res), m, k)
    _ = flat  # keep the storage alive through the pass above
    _ = mu
    return res^


def msel_score_column(rows: List[List[Float64]], fold: Int) -> List[Float64]:
    """Fold `fold`'s score of every candidate (one `split<i>_test_score`
    column)."""
    var column = List[Float64](capacity=len(rows))
    for c in range(len(rows)):  # driver-loop: over candidates
        column.append(rows[c][fold])
    return column^


def msel_rank_scores(values: List[Float64]) -> List[Int]:
    """scikit-learn's 'min' ranking, descending (1 is best): a candidate's
    rank is one more than the number of candidates with a greater score, so
    equal scores share a rank. A NaN score (a failed candidate under
    `error_score=nan`) is greater than nothing: every NaN ranks after every
    number, tied with the other NaNs (scikit-learn's rule)."""
    var m = len(values)
    var numbers = List[Float64](capacity=m)
    for i in range(m):  # driver-loop: over candidates
        if values[i] == values[i]:
            numbers.append(values[i])
    sort(numbers)
    var count = len(numbers)
    var ranks = List[Int](length=m, fill=count + 1)
    for i in range(m):  # driver-loop: over candidates (one binary search each)
        var v = values[i]
        if v != v:
            continue
        # the first position past every number <= v: the numbers above it are greater
        var lo = 0
        var hi = count
        while lo < hi:  # driver-loop: binary search over the sorted scores
            var mid = (lo + hi) // 2
            if numbers[mid] <= v:
                lo = mid + 1
            else:
                hi = mid
        ranks[i] = count - lo + 1
    return ranks^


def msel_rank_best(ranks: List[Int]) raises -> Int:
    """The first candidate of rank 1 (`ranks.index(1)`)."""
    for i in range(len(ranks)):  # driver-loop: over candidates
        if ranks[i] == 1:
            return i
    raise Error("ValueError: 1 is not in list")


def msel_pvalue(scores: List[Float64], score: Float64, n_permutations: Int) -> Float64:
    """`(count(permutation score >= score) + 1) / (n_permutations + 1)`."""
    var hits = 0
    for i in range(len(scores)):  # driver-loop: over permutations
        if scores[i] >= score:
            hits += 1
    return (Float64(hits) + 1.0) / Float64(n_permutations + 1)


# ---------------------------------------------------------------- learning_curve's train sizes
# Lane FW-MS (wave 6): moved unchanged out of bindings/msel_search_door.mojo `_train_sizes` (its arithmetic on the
# requested values: the bounds, the fraction-to-count truncation and clip, the sort and the unique), over the
# values the door's UNPACK read (Float64 for fractions, Int for counts). The door raises the refusal words (the
# bounds formatted as Python does) and the duplicates' RuntimeWarning from what this returns.

#: The sizes were translated.
comptime MSEL_TRAIN_SIZES_OK = 0
#: Fractions outside (0, 1]: `low` / `high` are the fractions' bounds.
comptime MSEL_TRAIN_SIZES_FRACTIONS = 1
#: Counts outside (0, n_max]: `low_count` / `high_count` are the counts' bounds.
comptime MSEL_TRAIN_SIZES_ABSOLUTE = 2


struct MselTrainSizes(Movable):
    """`msel_train_sizes_run`'s answer: a status word, the bounds a refusal
    names, and the unique sorted sizes (empty unless OK)."""
    var status: Int
    var low: Float64
    var high: Float64
    var low_count: Int
    var high_count: Int
    var sizes: List[Int]

    def __init__(out self):
        self.status = MSEL_TRAIN_SIZES_OK
        self.low = 0.0
        self.high = 0.0
        self.low_count = 0
        self.high_count = 0
        self.sizes = List[Int]()


def msel_train_sizes_run(fractions: Bool, values: List[Float64], counts: List[Int], n_max: Int) -> MselTrainSizes:
    """scikit-learn 1.9's `_translate_train_sizes(train_sizes, n_max)` over
    the requested values (at least one): with `fractions` the Float64
    `values` (every one a fraction once any is a float), else the Int
    `counts`. The bounds are Python's `min` / `max` (the first value, then
    each later one that is smaller / larger), checked against (0, 1] or
    (0, n_max]; then int(fraction * n_max) (truncation) clipped to
    [1, n_max], or the counts as given; then the sizes sorted and their
    duplicates dropped (np.unique). A few values: one pass each."""
    var res = MselTrainSizes()
    var count = len(values) if fractions else len(counts)
    var chosen = List[Int](capacity=count)
    if fractions:
        var lo = values[0]
        var hi = values[0]
        for i in range(1, count):  # driver-loop: over the requested fractions (Python's min / max)
            if values[i] < lo:
                lo = values[i]
            if values[i] > hi:
                hi = values[i]
        res.low = lo
        res.high = hi
        if lo <= 0.0 or hi > 1.0:
            res.status = MSEL_TRAIN_SIZES_FRACTIONS
            return res^
        for i in range(count):  # driver-loop: over the requested fractions
            var a = Int(values[i] * Float64(n_max))  # astype(int): truncation
            chosen.append(min(max(a, 1), n_max))
    else:
        var lo = counts[0]
        var hi = counts[0]
        for i in range(1, count):  # driver-loop: over the requested sizes (min / max)
            if counts[i] < lo:
                lo = counts[i]
            if counts[i] > hi:
                hi = counts[i]
        res.low_count = lo
        res.high_count = hi
        if lo <= 0 or hi > n_max:
            res.status = MSEL_TRAIN_SIZES_ABSOLUTE
            return res^
        for i in range(count):  # driver-loop: over the requested sizes
            chosen.append(counts[i])
    for i in range(1, count):  # driver-loop: insertion sort of the few requested sizes (np.unique's order)
        var v = chosen[i]
        var j = i - 1
        while j >= 0 and chosen[j] > v:  # driver-loop: shift the larger sizes right
            chosen[j + 1] = chosen[j]
            j -= 1
        chosen[j + 1] = v
    for i in range(count):  # driver-loop: over the sorted sizes (np.unique)
        if i == 0 or chosen[i] != chosen[i - 1]:
            res.sizes.append(chosen[i])
    return res^
