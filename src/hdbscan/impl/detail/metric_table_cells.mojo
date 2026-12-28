# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCE TABLE'S BODIES: HDBSCAN under a metric that is no euclidean distance ('manhattan', 'chebyshev', 'cosine', a
minkowski power, ..., 'precomputed'; hdbscan/hdbscan_metric.mojo). Host safe: the device kernels
(hdbscan/impl/detail/metric_table.mojo) and the host column (hdbscan/host/metric_table_host.mojo) call the same functions,
so both columns hold the same words.

A TABLE ROW is the m distances of one row (a training row, or a point to predict) to the m training rows, column j row j.
The distance is the library's one body (neighbors/impl/distance/detail/distance_cells.mojo `pair_distance`), the lower row
first, so the pair {i, j} is one word from either end. A row's distance to itself is 0 (scikit-learn's pairwise_distances
sets the diagonal). For 'precomputed' the pair is the caller's cell above the diagonal, and the diagonal is the caller's.

WHAT IS READ FROM A ROW
  mt_kth          the core distance: the k-th smallest of the row's words (Campello, Moulavi, Sander 2013), found by
                  halving the interval of the finite float32 words 31 times and counting the row's words at or below the
                  middle. The words are not negative, so their order is their bits' order. No sort, no scratch, 31 passes
                  whatever the row holds.
  mt_nearest      the next nearest row after a given one, under (distance, row): k of them are the k nearest, as the
                  euclidean k-NN orders its answer.
  mt_medoid_cost  store_centers: the row's weighted distance sum over its cluster (scikit-learn's
                  `_weighted_cluster_center`).
  mt_exemplar_min membership vectors: the smallest distance to one cluster's exemplars.

UNDEFINED DISTANCES. The metrics a ball tree takes answer as scikit-learn's DistanceMetric does (two rows of zeros under
'braycurtis': 0), 'cosine' of a row of zeros is 1 (its cosine_distances); a NaN ('correlation' with a constant row, 'dice'
or 'sokalsneath' of two rows of zeros) is marked and the fit refuses it: a tree has no order for it.

MISSING DISTANCES. A cell of a precomputed matrix may be infinite: the two rows have no distance (scikit-learn's HDBSCAN: "allowed
to contain numpy.inf for missing distances"). The table holds it as MT_MISSING, float32's largest value, so every stage after
(the k-th smallest, the spanning tree's order, the dendrogram) keeps finite words and their total order: a missing pair is
farther than any other, an edge over one stays MT_MISSING whatever alpha (`mt_edge`), and its lambda, 1 / MT_MISSING, is
flushed to the 0 that 1 / inf is. `mt_shown` gives the infinity back in what the fit answers.

UNSAFE OPERATIONS: two, `mt_get` and `mt_put`: every stage of the table on both columns reads and writes through them."""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul
from hdbscan.checks.hdbscan_sabotage import mr_max3, mr_scale
from neighbors.impl.distance.detail.distance_cells import DPtr, PD_CORRELATION, PD_PRECOMPUTED, pair_distance

comptime MtI32 = MutPointer[Int32, MutAnyOrigin]

#: the marks a table's cells leave (one int32 word each; every thread that marks stores the constant 1)
comptime MT_MARK_NONFINITE = 0
comptime MT_MARK_NEGATIVE = 1
comptime MT_MARK_ASYMMETRIC = 2
comptime MT_MARKS = 3

#: float32's largest value, as bits
comptime _LARGEST = UInt32(0x7F7FFFFF)
#: scikit-learn's symmetry test of a precomputed matrix (_allclose_dense_sparse: atol 1e-9, rtol 1e-7 in float64). X is
#: float32 here: two cells the test passes round apart by at most 2^-24 of themselves each, so the relative part is 2^-22
comptime _SYM_ATOL = Float32(1e-9)
comptime _SYM_RTOL = Float32(2.384185791015625e-07)
#: float32's largest value: a row outside every cluster never wins a medoid; no exemplar, no nearer distance
comptime _MOST = Float32(3.4028234663852886e38)
#: a pair of a precomputed matrix with no distance, as the table holds it (module note MISSING DISTANCES)
comptime MT_MISSING = _MOST
#: past every key of `mt_nearest`
comptime MT_KEY_END = UInt64(18446744073709551615)


@always_inline
def mt_get[T: DType](words: MutPointer[Scalar[T], MutAnyOrigin], at: Int) -> Scalar[T]:
    """Word `at` of a table's buffer: the one place the stages read a pointer."""
    return words[unsafe_offset=at]


@always_inline
def mt_put[T: DType](words: MutPointer[Scalar[T], MutAnyOrigin], at: Int, v: Scalar[T]):
    """Word `at` written: the one place the stages write through a pointer."""
    words[unsafe_offset=at] = v


@always_inline
def mt_word(v: Float32) -> Float32:
    """A distance as the table holds it: flushed, and a zero is +0 (the order below is the bits')."""
    var w = ftz(v)
    return Float32(0.0) if w == Float32(0.0) else w


@always_inline
def mt_nonfinite(v: Float32) -> Bool:
    return (bitcast[DType.uint32](v) & UInt32(0x7F800000)) == UInt32(0x7F800000)


@always_inline
def mt_nan(v: Float32) -> Bool:
    return (bitcast[DType.uint32](v) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000)


@always_inline
def mt_given(v: Float32) -> Float32:
    """A cell of a precomputed matrix as the table holds it: `mt_word`, a missing distance as MT_MISSING. Applied twice it is
    itself."""
    if bitcast[DType.uint32](v) == UInt32(0x7F800000):
        return MT_MISSING
    return mt_word(v)


@always_inline
def mt_shown(v: Float32) -> Float32:
    """A distance of a precomputed fit as it is answered: a missing one is infinite."""
    return bitcast[DType.float32](UInt32(0x7F800000)) if v == MT_MISSING else v


@always_inline
def mt_edge(core_i: Float32, core_j: Float32, d: Float32, inv_alpha: Float32, sabotage: Int32) -> Float32:
    """The mutual reachability weight of a pair from its table word: the larger of the two core distances and d / alpha (the
    euclidean arms' transform), a missing pair missing whatever alpha. The one body of both columns' spanning trees."""
    if d == MT_MISSING:
        return MT_MISSING
    return mr_max3(core_i, core_j, mr_scale(inv_alpha, d), sabotage)


@always_inline
def mt_matrix_mark(own: Float32, above: Float32, below: Bool) -> Int:
    """The mark of a precomputed matrix's cell `own` (as `mt_given` holds it), -1 for none: a NaN, a negative distance, or, for
    a cell `below` the diagonal, one that is not the cell `above` it. A NaN or a negative cell above is marked by its own
    thread."""
    if mt_nan(own):
        return MT_MARK_NONFINITE
    if own < Float32(0.0):
        return MT_MARK_NEGATIVE
    if below and not mt_nan(above) and above >= Float32(0.0) and mt_asymmetric(own, above):
        return MT_MARK_ASYMMETRIC
    return -1


@always_inline
def mt_asymmetric(a: Float32, b: Float32) -> Bool:
    """Whether the cells (i, j) and (j, i) of a precomputed matrix differ by more than scikit-learn's test allows."""
    var gap = abs(ftz(a - b))
    var most = abs(a) if abs(a) > abs(b) else abs(b)
    return gap > ftz(_SYM_ATOL + ftz(identical_mul(_SYM_RTOL, most)))


@always_inline
def mt_self_cell[CELL: Int](x: DPtr, i: Int, j: Int, d: Int, p: Float32) -> Float32:
    """Cell (i, j) of the training rows' own table (module note). `x` is m x d; for 'precomputed' the matrix (d = m)."""
    var lo = i if i < j else j
    var hi = j if i < j else i
    comptime if CELL == PD_PRECOMPUTED:
        return mt_given(mt_get(x, lo * d + hi))
    else:
        if i == j:
            return Float32(0.0)
        return mt_word(pair_distance[CELL, False](x, lo * d, x, hi * d, d, x, x, p, Float32(1.0), Float32(0.0), True,
                                                  CELL == PD_CORRELATION))


@always_inline
def mt_cross_cell[CELL: Int](q: DPtr, i: Int, x: DPtr, j: Int, d: Int, p: Float32) -> Float32:
    """The distance of point i of `q` to row j of `x`."""
    return mt_word(pair_distance[CELL, False](q, i * d, x, j * d, d, x, x, p, Float32(1.0), Float32(0.0), True,
                                              CELL == PD_CORRELATION))


@always_inline
def mt_kth(row: DPtr, base: Int, m: Int, k: Int) -> Float32:
    """The k-th smallest (1-based) of the m finite, non-negative words at row[base]. 31 halvings close the interval
    [0, 0x7F7FFFFF], which holds fewer than 2^31 words; a closed interval stays where it is."""
    var lo = UInt32(0)
    var hi = _LARGEST
    for _ in range(31):  # driver-loop: over the halvings (a fixed count)
        var mid = lo + (hi - lo) // UInt32(2)
        var under = 0
        for j in range(m):  # native data loop (one row's words)
            if bitcast[DType.uint32](mt_get(row, base + j)) <= mid:
                under += 1
        if under >= k:
            hi = mid
        elif lo < hi:
            lo = mid + UInt32(1)
    return bitcast[DType.float32](hi)


@always_inline
def mt_nearest(row: DPtr, base: Int, m: Int, least: UInt64) -> UInt64:
    """The smallest key at or above `least` over the m words at row[base]; a key is the word's bits above the row number,
    so keys order by (distance, row) and no two are equal. MT_KEY_END when none is left."""
    var best = MT_KEY_END
    for j in range(m):  # native data loop (one row's words)
        var key = (UInt64(bitcast[DType.uint32](mt_get(row, base + j))) << UInt64(32)) | UInt64(j)
        if key >= least and key < best:
            best = key
    return best


@always_inline
def mt_key_distance(key: UInt64) -> Float32:
    return bitcast[DType.float32](UInt32(key >> UInt64(32)))


@always_inline
def mt_key_row(key: UInt64) -> Int32:
    return Int32(Int(key & UInt64(0xFFFFFFFF)))


@always_inline
def mt_medoid_cost(row: DPtr, base: Int, labels: MtI32, probs: DPtr, m: Int, i: Int) -> Float32:
    """Row i's sum over its cluster's rows j of the table's d(i, j) times p_j, j ascending: `medoid_cost`'s fold
    (hdbscan/impl/centers.mojo) with the distance read from the table; a noise row never wins."""
    var c = mt_get(labels, i)
    if c < Int32(0):
        return _MOST
    var s = Float32(0.0)
    for j in range(m):  # native data loop (the cluster's rows in order)
        if mt_get(labels, j) == c:
            s = ftz(s + ftz(identical_mul(mt_get(row, base + j), ftz(mt_get(probs, j)))))
    return s


@always_inline
def mt_exemplar_min(row: DPtr, base: Int, first: Int, last: Int) -> Float32:
    """The smallest of the words first .. last - 1 of the row at row[base]; float32's largest value when there are none."""
    var best = _MOST
    for j in range(first, last):  # native data loop (one cluster's exemplars)
        var v = mt_get(row, base + j)
        if v < best:
            best = v
    return best


def mt_refuse(marks: List[Int32], name: String) raises:
    """The refusals of a table's marks. A precomputed matrix's are scikit-learn's, in its order and words: a NaN
    (sklearn/cluster/_hdbscan/hdbscan.py `HDBSCAN.fit`), then two cells that differ (`_hdbscan_brute`); a negative distance is
    refused in ours. Once per fit."""
    if name == "precomputed" and marks[MT_MARK_NONFINITE] != Int32(0):
        raise Error("ValueError: np.nan values found in precomputed-dense")
    if marks[MT_MARK_ASYMMETRIC] != Int32(0):
        raise Error("ValueError: The precomputed distance matrix is expected to be symmetric, however its values appear to "
            + "be asymmetric. Please verify that the distance matrix was constructed correctly.")
    if marks[MT_MARK_NEGATIVE] != Int32(0):
        raise Error("ValueError: mojolearn HDBSCAN: the precomputed distance matrix holds negative values; a distance is "
            + "not negative")
    if marks[MT_MARK_NONFINITE] != Int32(0):
        raise Error("ValueError: mojolearn HDBSCAN: metric='" + name + "' has no finite float32 value for some pair of rows "
            + "(a distance that overflows, or one the metric does not define: 'correlation' with a constant row, 'dice' or "
            + "'sokalsneath' of two rows of zeros). Remove those rows, rescale the data or pass another metric")
