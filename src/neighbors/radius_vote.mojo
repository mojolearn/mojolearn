# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The radius-neighbour vote and average (lane radius-est-1, 2026-11-29):
`RadiusNeighborsClassifier.predict` / `predict_proba` and
`RadiusNeighborsRegressor.predict` over the CSR result of the EXISTING radius
search (neighbors/radius_run.mojo, or the fingerprint brute force of
neighbors/fp_run.mojo). Nothing here searches: the rows come from the one
search the caller already ran.

Reference: scikit-learn `sklearn/neighbors/_classification.py`
(RadiusNeighborsClassifier.predict_proba, :767-885; predict, :723-765) and
`_regression.py` (RadiusNeighborsRegressor.predict), `_base.py` `_get_weights`
(the object-array branch: a row holding a zero distance becomes its zero
mask, else 1/d).

WHY THE k-NN KERNELS ARE NOT REUSED AS THEY ARE. `class_probs_kernel`,
`weighted_class_probs_kernel`, `regress_avg_kernel`,
`weighted_regress_avg_kernel` and `distance_weights_kernel`
(neighbors/impl/selection/) index a query's slots as `row * k`: a fixed k.
A radius row has its own length (`row_starts[row] .. row_starts[row + 1]`),
an empty row is legal (scikit-learn's outliers), and `X=None` drops each
point from its own row. The statements are the same; only the slot range
differs, so the bodies below are those kernels' statements over a ragged
range: the same `ftz` seams, the same `identical_div`, the same serial fold
in slot order, the same strict `>` argmax from -1 (`class_vote_kernel`: the
lowest class wins a tie), the same row-level zero-distance replacement and
the same two weight refusals (DEVIATIONS 554/555 as flags). The k-NN
kernels are left byte for byte as they are.

One row per thread on the device (neighbors/radius_vote_device.mojo), one
row per loop step in a task of the host column (rows split across every core, `host_parallelize`): the
`@always_inline` row bodies below are called by both, so the host column is
the device's statements and the bits are the same on every column.

Layouts (all row-major, one CSR per call):
  row_starts int32 [nq + 1]; ids int64 [nnz]; dist float32 [nnz] (true distances)
  codes int32 [n_outputs * n_index]: each training row's class INDEX per output (fit-time)
  targets float32 [n_outputs * n_index] (regressor, the k-NN `_y_cols` block)
  proba float32: per output j a block nq x n_classes[j], blocks concatenated
  labels int32 [nq * n_outputs]; counts int32 [nq]: neighbours kept per row
`skip_self` 1: a neighbour whose id equals its query row is left out (X=None).
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_div
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from neighbors.neighbors_entry_table import NB_OP_RADIUS_CLASSIFY, NB_OP_RADIUS_REGRESS, NB_RADIUS_CLASSIFY_FIXED

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime RN_TPB = 32
"""One thread per query row, as the k-NN vote kernels' `KNN_TPB_X`."""


@always_inline
def _pos_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def _neg_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0xFF800000))


@always_inline
def _nan() -> Float32:
    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def _skipped(ids: _I64P, e: Int, row: Int, skip_self: Int) -> Bool:
    return skip_self != 0 and Int(ids.unsafe_load(e)) == row


# ------------------------------------------------------------------ row bodies


@always_inline
def rn_weights_row(row: Int, starts: _I32P, ids: _I64P, dist: _F32P, w: _F32P, skip_self: Int) -> Int32:
    """`_get_weights(dist, 'distance')` for one ragged row (the statements of
    `distance_weights_kernel` over `starts[row] .. starts[row + 1]`). A
    skipped self entry gets weight 0 and takes no part in the zero test.
    Returns 0, 1 (a negative distance) or 2 (a kept row whose weights all
    underflow, DEVIATION 555)."""
    var lo = Int(starts.unsafe_load(row))
    var hi = Int(starts.unsafe_load(row + 1))
    var pos_inf = _pos_inf()
    var neg_inf = _neg_inf()
    var any_inf = False
    for e in range(lo, hi):
        if _skipped(ids, e, row, skip_self):
            w.unsafe_store(e, Float32(0.0))
            continue
        var d = ftz(dist.unsafe_load(e))
        var v = ftz(identical_div(Float32(1.0), d))
        if v == pos_inf or v == neg_inf:
            any_inf = True
        w.unsafe_store(e, v)
    if any_inf:
        var flag = Int32(0)
        for e in range(lo, hi):
            if _skipped(ids, e, row, skip_self):
                continue
            var v = w.unsafe_load(e)
            if v == pos_inf:
                w.unsafe_store(e, Float32(1.0))
            elif v == neg_inf:
                flag = Int32(1)
                w.unsafe_store(e, Float32(0.0))
            else:
                w.unsafe_store(e, Float32(0.0))
        return flag
    var s = Float32(0.0)
    var kept = 0
    for e in range(lo, hi):
        if _skipped(ids, e, row, skip_self):
            continue
        s = ftz(s + ftz(w.unsafe_load(e)))
        kept += 1
    if kept > 0 and s <= Float32(0.0):
        return Int32(2)
    return Int32(0)


@always_inline
def rn_tally_row_i32(row: Int, starts: _I32P, ids: _I64P, codes: _I32P, codes_offset: Int, w: _F32P,
                     weighted: Int, skip_self: Int, dst: _F32P, out_offset: Int, n_classes: Int,
                     outlier_col: Int) -> Int:
    """`predict_proba` for one row and one output: `proba[row, class] +=
    weight` (1 for 'uniform', scikit-learn's bincount) over the kept
    neighbours in slot order, then the row divided by its own class-axis sum
    (`weighted_class_probs_kernel`'s two passes). An empty row gets 1.0 at
    `outlier_col` when the outlier label is one of the classes, else stays
    zero (scikit-learn's normalizer of 1). Returns the kept count."""
    var lo = Int(starts.unsafe_load(row))
    var hi = Int(starts.unsafe_load(row + 1))
    var base = out_offset + row * n_classes
    for c in range(n_classes):
        dst.unsafe_store(base + c, Float32(0.0))
    var kept = 0
    for e in range(lo, hi):
        if _skipped(ids, e, row, skip_self):
            continue
        var nbr = Int(ids.unsafe_load(e))
        var c = Int(codes.unsafe_load(codes_offset + nbr))
        var add = ftz(w.unsafe_load(e)) if weighted != 0 else Float32(1.0)
        dst.unsafe_store(base + c, ftz(dst.unsafe_load(base + c) + add))
        kept += 1
    if kept == 0:
        if outlier_col >= 0:
            dst.unsafe_store(base + outlier_col, Float32(1.0))
        return 0
    var s = Float32(0.0)
    for c in range(n_classes):
        s = ftz(s + ftz(dst.unsafe_load(base + c)))
    for c in range(n_classes):
        dst.unsafe_store(base + c, ftz(identical_div(ftz(dst.unsafe_load(base + c)), s)))
    return kept


@always_inline
def rn_vote_row(row: Int, proba: _F32P, out_offset: Int, n_classes: Int, uniq: _I32P, uniq_offset: Int,
                has_outlier: Int, outlier_value: Int32, labels: _I32P, n_outputs: Int, output: Int):
    """`predict` for one row and one output: `class_vote_kernel`'s argmax
    (strict `>` from -1, the lowest class wins a tie) as the class's label
    value; an all-zero row (an outlier whose label is not a class) takes
    the outlier label (scikit-learn: `y_pred[zero_prob_index] =
    outlier_label_`)."""
    var base = out_offset + row * n_classes
    var cur_max = Float32(-1.0)
    var cur = 0
    for c in range(n_classes):
        var v = proba.unsafe_load(base + c)
        if v > cur_max:
            cur_max = v
            cur = c
    var value = uniq.unsafe_load(uniq_offset + cur)
    if cur_max == Float32(0.0) and has_outlier != 0:
        value = outlier_value
    labels.unsafe_store(row * n_outputs + output, value)


@always_inline
def rn_regress_row(row: Int, starts: _I32P, ids: _I64P, targets: _F32P, targets_offset: Int, w: _F32P,
                   weighted: Int, skip_self: Int, dst: _F32P, n_outputs: Int, output: Int) -> Int:
    """`RadiusNeighborsRegressor.predict` for one row and one output: the
    mean of the kept neighbours' targets (`np.mean`, a serial fold in slot
    order then one division by the count) or `sum(y * w) / sum(w)`
    (`weighted_regress_avg_kernel`'s statements); an empty row is NaN.
    Returns the kept count."""
    var lo = Int(starts.unsafe_load(row))
    var hi = Int(starts.unsafe_load(row + 1))
    var num = Float32(0.0)
    var den = Float32(0.0)
    var kept = 0
    for e in range(lo, hi):
        if _skipped(ids, e, row, skip_self):
            continue
        var nbr = Int(ids.unsafe_load(e))
        var yv = ftz(targets.unsafe_load(targets_offset + nbr))
        if weighted != 0:
            var wv = ftz(w.unsafe_load(e))
            num = ftz(num + ftz(yv * wv))
            den = ftz(den + wv)
        else:
            num = ftz(num + yv)
        kept += 1
    var value: Float32
    if kept == 0:
        value = _nan()
    elif weighted != 0:
        value = ftz(identical_div(num, den))
    else:
        value = ftz(identical_div(num, Float32(kept)))
    dst.unsafe_store(row * n_outputs + output, value)
    return kept


# ------------------------------------------------------------------ requests


struct RnVoteRequest(Copyable, Movable):
    """One vote over one CSR: host addresses the caller keeps alive, and the
    plain words of the request (core/neighbors_entry_table.mojo
    NB_OP_RADIUS_CLASSIFY / NB_OP_RADIUS_REGRESS)."""
    var starts: Int
    var ids: Int
    var dist: Int
    var y: Int          # codes (int32) for the classifier, targets (float32) for the regressor
    var labels: Int     # int32 [nq * n_outputs] (classifier predict) or float32 out (regressor)
    var proba: Int      # float32 blocks (classifier)
    var counts: Int     # int32 [nq]
    var uniq: Int       # int32 class label values, every output's concatenated (classifier)
    var outlier_values: Int  # int32 [n_outputs] (classifier)
    var n_index: Int
    var n_queries: Int
    var nnz: Int
    var n_outputs: Int
    var want_proba: Bool
    var weighted: Bool
    var skip_self: Bool
    var has_outlier: Bool
    var n_classes: List[Int]
    var outlier_cols: List[Int]

    def __init__(out self, starts: Int, ids: Int, dist: Int, y: Int, labels: Int, proba: Int, counts: Int, uniq: Int,
                 outlier_values: Int, n_index: Int, n_queries: Int, nnz: Int, n_outputs: Int, want_proba: Bool,
                 weighted: Bool, skip_self: Bool, has_outlier: Bool, var n_classes: List[Int],
                 var outlier_cols: List[Int]):
        self.starts = starts
        self.ids = ids
        self.dist = dist
        self.y = y
        self.labels = labels
        self.proba = proba
        self.counts = counts
        self.uniq = uniq
        self.outlier_values = outlier_values
        self.n_index = n_index
        self.n_queries = n_queries
        self.nnz = nnz
        self.n_outputs = n_outputs
        self.want_proba = want_proba
        self.weighted = weighted
        self.skip_self = skip_self
        self.has_outlier = has_outlier
        self.n_classes = n_classes^
        self.outlier_cols = outlier_cols^


def rn_weight_refuse(flag: Int) raises:
    """The two weight refusals, in the k-NN wording."""
    if flag == 1:
        raise Error("knn weights='distance': a query row has a NEGATIVE distance, which no implemented metric can "
                    "produce; refusing rather than weighting it")
    if flag != 0:
        raise Error("knn weights='distance': every neighbour of a query row has 1/d that underflows float32, so "
                    "the row's normalizer is zero on an FTZ column and not on a denormal-honoring one; "
                    "rescale the data or use weights='uniform'")


# ------------------------------------------------------------------ host column


def radius_vote_host(req: RnVoteRequest, classify: Bool) raises:
    """The CPU column: the same row bodies, the query rows split across every
    core (contiguous chunks, `host_parallelize`)."""
    var nq = req.n_queries
    if nq <= 0:
        return
    var starts = _I32P(unsafe_from_address=req.starts)
    var ids = _I64P(unsafe_from_address=req.ids)
    var dist = _F32P(unsafe_from_address=req.dist)
    var counts = _I32P(unsafe_from_address=req.counts)
    var w_store = List[Float32](length=max(req.nnz, 1), fill=Float32(0.0))
    var w = _F32P(unsafe_from_address=Int(w_store.unsafe_ptr()))
    var tasks = host_predict_task_count_work(nq, max(req.nnz, nq) * max(req.n_outputs, 1))
    var chunk = host_predict_chunk(nq, tasks)
    var skip = 1 if req.skip_self else 0
    if req.weighted and req.nnz > 0:
        var flags = List[Int32](length=tasks, fill=Int32(0))
        var fp = _I32P(unsafe_from_address=Int(flags.unsafe_ptr()))

        def _weights(c: Int) {imm starts, imm ids, imm dist, imm w, imm fp, imm chunk, imm nq, imm skip}:
            var lo = c * chunk
            var hi = min(lo + chunk, nq)
            for row in range(lo, hi):
                var f = rn_weights_row(row, starts, ids, dist, w, skip)
                if f != 0:
                    fp.unsafe_store(c, f)

        host_parallelize(_weights, tasks)
        var flag = 0
        for c in range(tasks):  # driver-loop: over the host tasks (their refusal words)
            if Int(flags[c]) != 0:
                flag = Int(flags[c])
        _ = flags^
        rn_weight_refuse(flag)
    var weighted = 1 if req.weighted else 0
    var n_out = req.n_outputs
    var n_index = req.n_index
    if classify:
        var codes = _I32P(unsafe_from_address=req.y)
        var proba_store = List[Float32]()
        var proba = _F32P(unsafe_from_address=req.proba)
        if not req.want_proba:
            var total = 0
            for j in range(n_out):  # driver-loop: over the model's outputs (class counts)
                total += req.n_classes[j]
            proba_store = List[Float32](length=max(nq * total, 1), fill=Float32(0.0))
            proba = _F32P(unsafe_from_address=Int(proba_store.unsafe_ptr()))
        var uniq = _I32P(unsafe_from_address=req.uniq)
        var labels = _I32P(unsafe_from_address=req.labels)
        var outliers = _I32P(unsafe_from_address=req.outlier_values)
        var vote = not req.want_proba
        var has_outlier = 1 if req.has_outlier else 0
        var offset = 0
        var class_offset = 0
        for j in range(n_out):  # driver-loop: over the model's outputs, one row split each
            var n_classes = req.n_classes[j]
            var outlier_col = req.outlier_cols[j]
            var outlier_value = outliers.unsafe_load(j)
            var codes_offset = j * n_index
            var write_counts = j == 0

            def _tally(c: Int) {imm starts, imm ids, imm codes, imm codes_offset, imm w, imm weighted, imm skip,
                                imm proba, imm offset, imm n_classes, imm outlier_col, imm counts, imm write_counts,
                                imm vote, imm uniq, imm class_offset, imm has_outlier, imm outlier_value, imm labels,
                                imm n_out, imm j, imm chunk, imm nq}:
                var lo = c * chunk
                var hi = min(lo + chunk, nq)
                for row in range(lo, hi):
                    var kept = rn_tally_row_i32(row, starts, ids, codes, codes_offset, w, weighted, skip, proba,
                                                offset, n_classes, outlier_col)
                    if write_counts:
                        counts.unsafe_store(row, Int32(kept))
                    if vote:
                        rn_vote_row(row, proba, offset, n_classes, uniq, class_offset, has_outlier, outlier_value,
                                    labels, n_out, j)

            host_parallelize(_tally, tasks)
            offset += nq * n_classes
            class_offset += n_classes
        _ = proba_store^
    else:
        var targets = _F32P(unsafe_from_address=req.y)
        var out = _F32P(unsafe_from_address=req.labels)
        for j in range(n_out):  # driver-loop: over the model's outputs, one row split each
            var targets_offset = j * n_index
            var write_counts = j == 0

            def _average(c: Int) {imm starts, imm ids, imm targets, imm targets_offset, imm w, imm weighted, imm skip,
                                  imm out, imm n_out, imm j, imm counts, imm write_counts, imm chunk, imm nq}:
                var lo = c * chunk
                var hi = min(lo + chunk, nq)
                for row in range(lo, hi):
                    var kept = rn_regress_row(row, starts, ids, targets, targets_offset, w, weighted, skip, out,
                                              n_out, j)
                    if write_counts:
                        counts.unsafe_store(row, Int32(kept))

            host_parallelize(_average, tasks)
    _ = w_store^


# ------------------------------------------------------------------ X=None and the graph


def radius_compact_count_run(starts: Int, ids: Int, nq: Int, skip_self: Bool, new_starts: Int) raises -> Int:
    """The row starts of the CSR with each query's own id left out
    (`skip_self`, scikit-learn's `X=None`), or the same starts: one parallel
    pass over the rows for each row's self entry (0 or 1: ids are unique in
    a row), a prefix over the task totals (one word per core), then the new
    starts in parallel. Returns the new edge count."""
    var src = _I32P(unsafe_from_address=starts)
    var dst = _I32P(unsafe_from_address=new_starts)
    var idp = _I64P(unsafe_from_address=ids)
    if nq <= 0:
        dst.unsafe_store(0, Int32(0))
        return 0
    var total = Int(src.unsafe_load(nq))
    var tasks = host_predict_task_count_work(nq, total + nq)
    var chunk = host_predict_chunk(nq, tasks)
    var skip = 1 if skip_self else 0
    var sums = List[Int](length=tasks + 1, fill=0)
    var sp = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(sums.unsafe_ptr()))

    def _count(c: Int) {imm src, imm idp, imm sp, imm chunk, imm nq, imm skip}:
        var lo = c * chunk
        var hi = min(lo + chunk, nq)
        var s = 0
        if skip != 0:
            for row in range(lo, hi):
                for e in range(Int(src.unsafe_load(row)), Int(src.unsafe_load(row + 1))):
                    if Int(idp.unsafe_load(e)) == row:
                        s += 1
                        break
        sp.unsafe_store(c + 1, s)

    host_parallelize(_count, tasks)
    for c in range(tasks):  # driver-loop: prefix over the host tasks (one word per core)
        sums[c + 1] += sums[c]

    def _starts(c: Int) {imm src, imm dst, imm idp, imm sp, imm chunk, imm nq, imm skip}:
        var lo = c * chunk
        var hi = min(lo + chunk, nq)
        var before = sp.unsafe_load(c)
        for row in range(lo, hi):
            dst.unsafe_store(row, Int32(Int(src.unsafe_load(row)) - before))
            if skip != 0:
                for e in range(Int(src.unsafe_load(row)), Int(src.unsafe_load(row + 1))):
                    if Int(idp.unsafe_load(e)) == row:
                        before += 1
                        break

    host_parallelize(_starts, tasks)
    var removed = sums[tasks]
    dst.unsafe_store(nq, Int32(total - removed))
    _ = sums^
    return total - removed


def radius_compact_run(starts: Int, ids: Int, dist: Int, nq: Int, skip_self: Bool, new_starts: Int, out_ids: Int,
                       wide_ids: Bool, out_data: Int, connectivity: Bool) raises:
    """The kept entries of every row into the compact CSR at `new_starts`
    (`radius_compact_count_run`): ids as int64 (`wide_ids`) or int32 (the
    graph's indices), data as the distances or 1.0 (`connectivity`). Rows
    split across every core; each row is written by one task, in slot
    order."""
    if nq <= 0:
        return
    var src = _I32P(unsafe_from_address=starts)
    var dst = _I32P(unsafe_from_address=new_starts)
    var idp = _I64P(unsafe_from_address=ids)
    var dp = _F32P(unsafe_from_address=dist)
    var oi64 = _I64P(unsafe_from_address=out_ids)
    var oi32 = _I32P(unsafe_from_address=out_ids)
    var od = _F32P(unsafe_from_address=out_data)
    var total = Int(src.unsafe_load(nq))
    var tasks = host_predict_task_count_work(nq, total + nq)
    var chunk = host_predict_chunk(nq, tasks)
    var skip = 1 if skip_self else 0
    var wide = 1 if wide_ids else 0
    var ones = 1 if connectivity else 0

    def _copy(c: Int) {imm src, imm dst, imm idp, imm dp, imm oi64, imm oi32, imm od, imm chunk, imm nq, imm skip,
                       imm wide, imm ones}:
        var lo = c * chunk
        var hi = min(lo + chunk, nq)
        for row in range(lo, hi):
            var at = Int(dst.unsafe_load(row))
            for e in range(Int(src.unsafe_load(row)), Int(src.unsafe_load(row + 1))):
                var nbr = idp.unsafe_load(e)
                if skip != 0 and Int(nbr) == row:
                    continue
                if wide != 0:
                    oi64.unsafe_store(at, nbr)
                else:
                    oi32.unsafe_store(at, Int32(nbr))
                od.unsafe_store(at, Float32(1.0) if ones != 0 else dp.unsafe_load(e))
                at += 1

    host_parallelize(_copy, tasks)


# ------------------------------------------------------------------ the operations table's words


def rn_request_from_words(classify: Bool, a: MutPointer[Int, MutUntrackedOrigin],
                          p: MutPointer[Int, MutUntrackedOrigin], np: Int) raises -> RnVoteRequest:
    """The request of NB_OP_RADIUS_CLASSIFY / NB_OP_RADIUS_REGRESS from the
    table's words (layouts in core/neighbors_entry_table.mojo); the span
    counts were checked by `nb_ops_check_spans`."""
    var n_classes = List[Int]()
    var outlier_cols = List[Int]()
    if classify:
        var n_out = p[unsafe_offset=3]
        if n_out < 1 or np != NB_RADIUS_CLASSIFY_FIXED + 2 * n_out:
            raise Error("neighbors ops: radius classify words differ from its " + String(n_out) + " outputs")
        for j in range(n_out):  # small-loop(no: model outputs, two words each): parameter list, not data
            n_classes.append(p[unsafe_offset=NB_RADIUS_CLASSIFY_FIXED + j])
            outlier_cols.append(p[unsafe_offset=NB_RADIUS_CLASSIFY_FIXED + n_out + j])
        return RnVoteRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], n_out,
                             p[unsafe_offset=4] != 0, p[unsafe_offset=5] != 0, p[unsafe_offset=6] != 0, p[unsafe_offset=7] != 0, n_classes^, outlier_cols^)
    if p[unsafe_offset=3] < 1:
        raise Error("neighbors ops: radius regress needs at least one output")
    return RnVoteRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], 0, a[unsafe_offset=5], 0, 0, p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3],
                         False, p[unsafe_offset=4] != 0, p[unsafe_offset=5] != 0, False, n_classes^, outlier_cols^)


def nb_radius_classify_call(entry: NativeDescriptorCall, req: RnVoteRequest) raises:
    """NB_OP_RADIUS_CLASSIFY with the request's words (synchronous; the
    caller keeps every addressed buffer alive and releases the GIL)."""
    var addresses: List[Int] = [req.starts, req.ids, req.dist, req.y, req.labels, req.proba, req.counts, req.uniq,
                                req.outlier_values]
    var ints: List[Int] = [req.n_index, req.n_queries, req.nnz, req.n_outputs, Int(req.want_proba),
                           Int(req.weighted), Int(req.skip_self), Int(req.has_outlier)]
    for j in range(req.n_outputs):  # small-loop(no: model outputs): parameter list, not data
        ints.append(req.n_classes[j])
    for j in range(req.n_outputs):  # small-loop(no: model outputs): parameter list, not data
        ints.append(req.outlier_cols[j])
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_RADIUS_CLASSIFY, addresses, ints, floats)


def nb_radius_regress_call(entry: NativeDescriptorCall, req: RnVoteRequest) raises:
    """NB_OP_RADIUS_REGRESS with the request's words."""
    var addresses: List[Int] = [req.starts, req.ids, req.dist, req.y, req.labels, req.counts]
    var ints: List[Int] = [req.n_index, req.n_queries, req.nnz, req.n_outputs, Int(req.weighted),
                           Int(req.skip_self)]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_RADIUS_REGRESS, addresses, ints, floats)


def rn_most_frequent_code(codes: Int, n: Int, n_classes: Int) raises -> Int:
    """`outlier_label='most_frequent'` at fit: the class index with the most
    training rows (`np.bincount(y).argmax()`, the lowest index on a tie), one
    histogram per task across every core, merged in task order."""
    if n <= 0 or n_classes <= 0:
        raise Error("ValueError: outlier_label='most_frequent' needs fitted labels")
    var src = _I32P(unsafe_from_address=codes)
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var hist = List[Int](length=tasks * n_classes, fill=0)
    var hp = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(hist.unsafe_ptr()))

    def _count(c: Int) {imm src, imm hp, imm chunk, imm n, imm n_classes}:
        var lo = c * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):
            var at = c * n_classes + Int(src.unsafe_load(i))
            hp.unsafe_store(at, hp.unsafe_load(at) + 1)

    host_parallelize(_count, tasks)
    var best = 0
    var best_count = -1
    for k in range(n_classes):  # driver-loop: over the classes (a few), merging the task histograms
        var total = 0
        for c in range(tasks):  # driver-loop: over the host tasks (one word per core)
            total += hist[c * n_classes + k]
        if total > best_count:
            best_count = total
            best = k
    _ = hist^
    return best
