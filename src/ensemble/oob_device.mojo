# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random forest's out-of-bag pass on the device
(fam2-forests, 2026-10-04, `IDN_RF_OOB_DEVICE`).

Before (DEVIATION 311): `compute_oob_score` downloaded X and the in-bag
masks and walked every (tree, row) on the host with
`DecisionTree.predict_one`, accumulating in Float64.

Now one thread per row walks, in increasing tree order, every tree whose
mask says the row is OUT of bag, adds the leaf's outputs into a binary64
accumulator and divides by the row's count. Metal has no Float64, so the
accumulator is the soft binary64 of `core/soft_f64.mojo` (correctly
rounded add and divide on UInt64 words): the SAME IEEE results the host's
hardware Float64 chain produces, in the same order, so the
`oob_decision_function_` / `oob_prediction_` words do not move and every
vendor agrees by construction. X and the masks never leave the device.

cpu3-trees (2026-10-04): this is the only OOB route, in IDENTICAL and FAST
alike; the host walk, the host epilogue and their `_OFF` defines are gone.

THE SCORE EPILOGUE (fix-r1-rescue, audit B6, `IDN_RF_OOB_EPILOGUE_DEVICE`).
Before: the averaged predictions, the counts and y came back and the host
ran the argmax/accuracy (classifier) or the R^2 sums (regressor, a serial
Float64 fma chain). Now the device does both and returns two integers
(valid rows, correct rows) and the score's binary64 word:
  * classifier: argmax with a strict `>` from class 0 (first maximum, the
    host's rule), integer counts by order-free atomics, score =
    correct / n_valid correctly rounded. SAME BITS as before.
  * regressor: `xtrees/oob.mojo`'s exact binary64 sums (each term formed
    with correctly rounded soft ops, the sum rounded once): mean =
    fsum(y) / n_valid, den = fsum((y - mean)^2), num = fsum((y - pred)^2),
    score = 1 - num / den with sklearn's force_finite rules. NEW BITS for
    `oob_score_` (old: a sequential fma chain), the same on every vendor by
    construction (integer limb sums); a non-finite term or an overflowed
    sum gives NaN.
y and the counts no longer cross the bus.
"""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.sys.compile import is_defined
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz
from ensemble.missing_side import MISSING_SIDE_LEFT, missing_is, missing_side  # lane w1101b
from core.soft_f64 import (
    SF64_NAN,
    SF64_ONE,
    SF64_SIGN,
    SF64_ZERO,
    sf64_add,
    sf64_div,
    sf64_from_f32,
    sf64_from_int,
    sf64_gt,
    sf64_is_nan,
    sf64_mul,
    sf64_sub,
)
from xtrees.oob import E64_FLAGS, E64_LIMBS, E64_THREADS, e64_add, limb_reduce_kernel, round_kernel
from ensemble.flatnode import SparseTreeNode
from std.math import ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext

comptime OOB_TPB = 256
#: words slots of the epilogue: [0] fsum(y), [1] den, [2] num, [3] mean,
#: [4] the score
comptime OOB_WORDS = 5
#: stats: [0] valid rows, [1] correct rows (classifier)
comptime OOB_STATS = 2


def rf_oob_append_tree_kernel[
    dtype: DType
](
    tree: MutPointer[SparseTreeNode[dtype], MutAnyOrigin],
    tree_leaves: MutPointer[Scalar[dtype], MutAnyOrigin],
    offsets: MutPointer[Int32, MutAnyOrigin],
    colid: MutPointer[Int32, MutAnyOrigin],
    quesval: MutPointer[Float32, MutAnyOrigin],
    left: MutPointer[Int32, MutAnyOrigin],
    leaves: MutPointer[Float32, MutAnyOrigin],
    n_nodes: Int32,
    n_out: Int32,
    base: Int32,
    tree_idx: Int32,
):
    """One finished tree into the forest's flat OOB model (cpu4-forest),
    straight from the builder's device tree (`leaf_d_tree`,
    `leaf_d_leaves`), one thread per node: the column, the left child and
    the threshold and leaf row narrowed to float32, at node `base + j`;
    thread 0 records the tree's base. What the host flatten wrote, field
    for field (`ColumnId`, `LeftChildId`, `QueryValue().cast`,
    `vector_leaf[...].cast`), without the model crossing the bus."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j == 0:
        offsets[unsafe_offset = Int(tree_idx)] = base
    if j >= Int(n_nodes):
        return
    # A reference, not `var nd = tree[j]`: a whole SparseTreeNode copy out of
    # the device pointer crashes Apple's Metal compiler ("failed to compile
    # metallib"); the fields read are the same words.
    ref nd = tree[unsafe_offset=j]
    var g = Int(base) + j
    colid[unsafe_offset=g] = nd.ColumnId()
    left[unsafe_offset=g] = Int32(Int(nd.LeftChildId()))
    quesval[unsafe_offset=g] = nd.QueryValue().cast[DType.float32]()
    var no = Int(n_out)
    for k in range(no):
        leaves[unsafe_offset = g * no + k] = tree_leaves[
            unsafe_offset = j * no + k
        ].cast[DType.float32]()


def rf_oob_rows_kernel[MISSING: Bool](
    x: MutPointer[Float32, MutAnyOrigin],
    masks: MutPointer[UInt8, MutAnyOrigin],
    offsets: MutPointer[Int32, MutAnyOrigin],
    colid: MutPointer[Int32, MutAnyOrigin],
    quesval: MutPointer[Float32, MutAnyOrigin],
    left: MutPointer[Int32, MutAnyOrigin],
    leaves: MutPointer[Float32, MutAnyOrigin],
    acc: MutPointer[UInt64, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    n_rows: Int32,
    n_cols: Int32,
    n_trees: Int32,
    n_out: Int32,
    row_major: Int32,
):
    """`compute_oob_score`'s `:715-738` for one row per thread.

    `masks` is IN-BAG (`store_bootstrap_mask`): a tree scores the row only
    when its byte is 0. The walk is `predict_one`'s: `ftz(x) <= quesval`
    goes left, right is `left + 1`, a leaf has `left == -1`. `acc[r * n_out + k]` leaves as the binary64
    word of sum / count (the bare sum's zero when the count is zero, as
    the host leaves it); `counts[r]` is the number of trees that scored
    the row.

    MISSING (lane w1101b, compile time; every launch names it, False: the statements as they were): the forest is a
    MISSING model (ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD) and the rows may hold a NaN, which goes
    to its node's side (the low bits of the node's column word, read again: one more load a NaN visit)."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r >= Int(n_rows):
        return
    var no = Int(n_out)
    var nr = Int(n_rows)
    var nc = Int(n_cols)
    for k in range(no):
        acc.unsafe_store(r * no + k, UInt64(0))
    var cnt = 0
    for t in range(Int(n_trees)):
        var in_bag = masks.unsafe_load(t * nr + r) != UInt8(0)
        if in_bag:
            continue
        var base = Int(offsets.unsafe_load(t))
        var node = 0
        var child = Int(left.unsafe_load(base))
        while child != -1:
            var c = Int(colid.unsafe_load(base + node))
            comptime if MISSING:
                c = c >> 2  # the column of the node's word
            var v: Float32
            if row_major != Int32(0):
                v = x.unsafe_load(r * nc + c)
            else:
                v = x.unsafe_load(c * nr + r)
            comptime if MISSING:
                if missing_is(v):
                    node = child if missing_side(colid.unsafe_load(base + node)) == Int32(MISSING_SIDE_LEFT) else child + 1
                    child = Int(left.unsafe_load(base + node))
                    continue
            if ftz(v) <= quesval.unsafe_load(base + node):
                node = child
            else:
                node = child + 1
            child = Int(left.unsafe_load(base + node))
        for k in range(no):
            var cell = r * no + k
            acc.unsafe_store(
                cell,
                sf64_add(
                    acc.unsafe_load(cell),
                    sf64_from_f32(leaves.unsafe_load((base + node) * no + k)),
                ),
            )
        cnt += 1
    if cnt > 0:
        var d = sf64_from_int(cnt)
        for k in range(no):
            var cell = r * no + k
            acc.unsafe_store(cell, sf64_div(acc.unsafe_load(cell), d))
    counts.unsafe_store(r, Int32(cnt))


# (Sweep 2026-11-15: rf_oob_rows_outputs_kernel, the never-launched T15 OOB fold, removed;
# ensemble/importance_device.mojo (T15 importance, no importer) deleted with it.)


# ------------------------------------------------- score epilogue (B6) --


@always_inline
def _gthread() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def rf_oob_clf_stats_kernel[label_dt: DType](
    acc: MutPointer[UInt64, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    y: MutPointer[Scalar[label_dt], MutAnyOrigin],
    n_rows: Int32,
    n_out: Int32,
    stats: MutPointer[Int32, MutAnyOrigin],
):
    """stats[0] += valid rows, stats[1] += valid rows whose argmax (strict
    `>` from class 0: the first maximum, as the host loop and `cp.argmax`)
    equals the label. A NaN probability never wins and a NaN running
    maximum is never replaced (`>` with a NaN is false on the host).
    Per-thread integer counts, one atomic each: order-free, exact."""
    var r = _gthread()
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var no = Int(n_out)
    var valid = Int32(0)
    var correct = Int32(0)
    while r < Int(n_rows):
        if counts.unsafe_load(r) > Int32(0):
            valid += 1
            var best = 0
            var best_p = acc.unsafe_load(r * no)
            for k in range(1, no):
                var p = acc.unsafe_load(r * no + k)
                if (
                    not sf64_is_nan(p)
                    and not sf64_is_nan(best_p)
                    and sf64_gt(p, best_p)
                ):
                    best_p = p
                    best = k
            if Int(y.unsafe_load(r)) == best:
                correct += 1
        r += stride
    if valid != Int32(0):
        _ = Atomic.fetch_add(stats, valid)
    if correct != Int32(0):
        _ = Atomic.fetch_add(stats.unsafe_offset(1), correct)


def rf_oob_reg_ysum_kernel(
    counts: MutPointer[Int32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    n_rows: Int32,
    part: MutPointer[Int64, MutAnyOrigin],
    stats: MutPointer[Int32, MutAnyOrigin],
    flags: MutPointer[Int32, MutAnyOrigin],
):
    """Thread t's limb row of part: the exact sum of y over its valid rows
    (E64_THREADS threads, grid-stride); stats[0] += its valid rows."""
    var t = _gthread()
    var row = part.unsafe_offset(t * E64_LIMBS)
    for k in range(E64_LIMBS):
        row[unsafe_offset=k] = 0
    var valid = Int32(0)
    var i = t
    while i < Int(n_rows):
        if counts.unsafe_load(i) > Int32(0):
            e64_add(row, sf64_from_f32(y.unsafe_load(i)), flags)
            valid += 1
        i += E64_THREADS
    if valid != Int32(0):
        _ = Atomic.fetch_add(stats, valid)


def rf_oob_reg_mean_kernel(
    words: MutPointer[UInt64, MutAnyOrigin],
    stats: MutPointer[Int32, MutAnyOrigin],
):
    """words[3] = words[0] / n_valid. Its own kernel: the rounding stays in
    `round_kernel` (the gfx942 e64_round + sf64_div codegen fault,
    `xtrees/oob.mojo`)."""
    if _gthread() == 0:
        var nv = Int(stats.unsafe_load(0))
        if nv > 0:
            words.unsafe_store(3, sf64_div(words.unsafe_load(0), sf64_from_int(nv)))
        else:
            words.unsafe_store(3, SF64_ZERO)


def rf_oob_reg_sq_kernel(
    acc: MutPointer[UInt64, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    n_rows: Int32,
    n_out: Int32,
    words: MutPointer[UInt64, MutAnyOrigin],
    part_tot: MutPointer[Int64, MutAnyOrigin],
    part_res: MutPointer[Int64, MutAnyOrigin],
    flags: MutPointer[Int32, MutAnyOrigin],
):
    """Thread t's limb rows over its valid rows: the exact sums of
    (y - mean)^2 and (y - pred)^2, pred = acc[r * n_out] (output 0, as the
    host's r2), each term two correctly rounded binary64 operations."""
    var t = _gthread()
    var rt = part_tot.unsafe_offset(t * E64_LIMBS)
    var rr = part_res.unsafe_offset(t * E64_LIMBS)
    for k in range(E64_LIMBS):
        rt[unsafe_offset=k] = 0
        rr[unsafe_offset=k] = 0
    var mu = words.unsafe_load(3)
    var no = Int(n_out)
    var i = t
    while i < Int(n_rows):
        if counts.unsafe_load(i) > Int32(0):
            var v = sf64_from_f32(y.unsafe_load(i))
            var d = sf64_sub(v, mu)
            e64_add(rt, sf64_mul(d, d), flags)
            var e = sf64_sub(v, acc.unsafe_load(i * no))
            e64_add(rr, sf64_mul(e, e), flags)
        i += E64_THREADS


def rf_oob_score_kernel(
    words: MutPointer[UInt64, MutAnyOrigin],
    stats: MutPointer[Int32, MutAnyOrigin],
    flags: MutPointer[Int32, MutAnyOrigin],
    is_classifier: Int32,
):
    """words[4] = the score. Classifier: correct / n_valid. Regressor
    (sklearn r2_score, force_finite=True): num == 0 -> 1; den == 0 -> 0;
    else 1 - num / den; a non-finite term or an overflowed sum -> NaN."""
    if _gthread() != 0:
        return
    var nv = Int(stats.unsafe_load(0))
    if is_classifier != Int32(0):
        if nv > 0:
            words.unsafe_store(
                4,
                sf64_div(sf64_from_int(Int(stats.unsafe_load(1))), sf64_from_int(nv)),
            )
        else:
            words.unsafe_store(4, SF64_ZERO)
        return
    if flags.unsafe_load(0) != Int32(0) or flags.unsafe_load(1) != Int32(0):
        words.unsafe_store(4, SF64_NAN)
        return
    var den = words.unsafe_load(1)
    var num = words.unsafe_load(2)
    if (num & ~SF64_SIGN) == UInt64(0):
        words.unsafe_store(4, SF64_ONE)
    elif (den & ~SF64_SIGN) == UInt64(0):
        words.unsafe_store(4, SF64_ZERO)
    else:
        words.unsafe_store(4, sf64_sub(SF64_ONE, sf64_div(num, den)))


# ------------------------------------------- multi-output (lane trees-multi2) --
# scikit-learn's multi-output forests (`BaseForest._set_oob_score_and_attributes`): the classifier's oob_score_ is
# accuracy_score(y, argmax over each output's classes), on a multilabel-indicator y the SUBSET accuracy (the member
# refuses a multiclass-multioutput y first, in scikit-learn's words); the regressor's is r2_score(y, oob_prediction_)
# with multioutput='uniform_average', the mean over outputs of each output's R^2. Ours scores the valid rows (a row
# some tree left out) as the single-output epilogue does; the walk and the averaged predictions are that pass's.


def rf_oob_multi_clf_stats_kernel(
    acc: MutPointer[UInt64, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    codes: MutPointer[Int32, MutAnyOrigin],
    n_rows: Int32,
    n_outputs: Int32,
    stride: Int32,
    stats: MutPointer[Int32, MutAnyOrigin],
):
    """stats[0] += valid rows, stats[1] += valid rows whose every output's argmax (strict `>` from class 0 over that
    output's `stride` planes, `rf_oob_clf_stats_kernel`'s rule and NaN handling) equals its code (`codes` rows x
    n_outputs int32). Per-thread integer counts, one atomic each: order-free, exact."""
    var r = _gthread()
    var step = Int(grid_dim.x) * Int(block_dim.x)
    var no = Int(n_outputs)
    var k = Int(stride)
    var width = no * k
    var valid = Int32(0)
    var correct = Int32(0)
    while r < Int(n_rows):
        if counts.unsafe_load(r) > Int32(0):
            valid += 1
            var all_right = True
            for o in range(no):  # small-loop(the outputs of one row)
                var base = r * width + o * k
                var best = 0
                var best_p = acc.unsafe_load(base)
                for c in range(1, k):  # small-loop(one output's classes)
                    var p = acc.unsafe_load(base + c)
                    if not sf64_is_nan(p) and not sf64_is_nan(best_p) and sf64_gt(p, best_p):
                        best_p = p
                        best = c
                if Int(codes.unsafe_load(r * no + o)) != best:
                    all_right = False
            if all_right:
                correct += 1
        r += step
    if valid != Int32(0):
        _ = Atomic.fetch_add(stats, valid)
    if correct != Int32(0):
        _ = Atomic.fetch_add(stats.unsafe_offset(1), correct)


def rf_oob_multi_transpose_kernel(
    src: MutPointer[UInt64, MutAnyOrigin],
    dst: MutPointer[UInt64, MutAnyOrigin],
    n_rows: Int32,
    n_outputs: Int32,
    stride: Int32,
):
    """One thread a word: the averaged votes rows x (outputs x classes), output-major within a row (the leaf
    layout), into scikit-learn's oob_decision_function_ order rows x (classes x outputs) (its (n, max_classes,
    n_outputs) array in C order). A copy of words: no arithmetic."""
    var i = _gthread()
    var no = Int(n_outputs)
    var k = Int(stride)
    var width = no * k
    if i >= Int(n_rows) * width:
        return
    var r = i // width
    var rem = i - r * width
    var o = rem // k
    var c = rem - o * k
    dst.unsafe_store(r * width + c * no + o, src.unsafe_load(i))


def rf_oob_multi_reg_ysum_kernel(
    counts: MutPointer[Int32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    n_rows: Int32,
    y_stride: Int32,
    part: MutPointer[Int64, MutAnyOrigin],
    stats: MutPointer[Int32, MutAnyOrigin],
    flags: MutPointer[Int32, MutAnyOrigin],
):
    """`rf_oob_reg_ysum_kernel` over one output's targets, row r's at `y[r * y_stride]` (the multi-output regressor's
    row-major targets, the output's first word at `y`)."""
    var t = _gthread()
    var row = part.unsafe_offset(t * E64_LIMBS)
    for k in range(E64_LIMBS):
        row[unsafe_offset=k] = 0
    var valid = Int32(0)
    var i = t
    var s = Int(y_stride)
    while i < Int(n_rows):
        if counts.unsafe_load(i) > Int32(0):
            e64_add(row, sf64_from_f32(y.unsafe_load(i * s)), flags)
            valid += 1
        i += E64_THREADS
    if valid != Int32(0):
        _ = Atomic.fetch_add(stats, valid)


def rf_oob_multi_reg_sq_kernel(
    acc: MutPointer[UInt64, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    n_rows: Int32,
    y_stride: Int32,
    n_out: Int32,
    output: Int32,
    words: MutPointer[UInt64, MutAnyOrigin],
    part_tot: MutPointer[Int64, MutAnyOrigin],
    part_res: MutPointer[Int64, MutAnyOrigin],
    flags: MutPointer[Int32, MutAnyOrigin],
):
    """`rf_oob_reg_sq_kernel` over one output: its targets at `y[r * y_stride]`, its prediction acc[r * n_out +
    output]."""
    var t = _gthread()
    var rt = part_tot.unsafe_offset(t * E64_LIMBS)
    var rr = part_res.unsafe_offset(t * E64_LIMBS)
    for k in range(E64_LIMBS):
        rt[unsafe_offset=k] = 0
        rr[unsafe_offset=k] = 0
    var mu = words.unsafe_load(3)
    var no = Int(n_out)
    var s = Int(y_stride)
    var i = t
    while i < Int(n_rows):
        if counts.unsafe_load(i) > Int32(0):
            var v = sf64_from_f32(y.unsafe_load(i * s))
            var d = sf64_sub(v, mu)
            e64_add(rt, sf64_mul(d, d), flags)
            var e = sf64_sub(v, acc.unsafe_load(i * no + Int(output)))
            e64_add(rr, sf64_mul(e, e), flags)
        i += E64_THREADS


def rf_oob_multi_r2_mean_kernel(
    per_output: MutPointer[UInt64, MutAnyOrigin],
    per_stats: MutPointer[Int32, MutAnyOrigin],
    n_outputs: Int32,
    words: MutPointer[UInt64, MutAnyOrigin],
    stats: MutPointer[Int32, MutAnyOrigin],
):
    """scikit-learn's multioutput='uniform_average': the outputs' R^2 words (each output's OOB_WORDS block, slot 4,
    `rf_oob_score_kernel`'s force_finite rules) summed in output order 0 .. n_outputs - 1, then divided by n_outputs,
    each step one correctly rounded binary64 operation; NaN in any output gives NaN. The valid row count is output
    0's (every output scores the same rows). One thread."""
    if _gthread() != 0:
        return
    var no = Int(n_outputs)
    var total = SF64_ZERO
    for o in range(no):  # small-loop(the outputs: the fixed fold order)
        total = sf64_add(total, per_output.unsafe_load(o * OOB_WORDS + 4))
    words.unsafe_store(4, sf64_div(total, sf64_from_int(no)))
    stats.unsafe_store(0, per_stats.unsafe_load(0))


def rf_oob_multi_epilogue[CLASSIFIER: Bool](
    ctx: DeviceContext,
    mut d_acc: DeviceBuffer[DType.uint64],
    mut d_cnt: DeviceBuffer[DType.int32],
    mut d_words: DeviceBuffer[DType.uint64],
    mut d_stats: DeviceBuffer[DType.int32],
    mut d_eflags: DeviceBuffer[DType.int32],
    n_rows: Int,
    num_outputs: Int,
    label_codes: Int,
    label_stride: Int,
) raises:
    """THE MULTI-OUTPUT OOB SCORE (lane trees-multi2; the kernels above), all on the device, ending with `d_words[4]`
    the score and `d_stats[0]` the valid rows as the single-output epilogue leaves them. Two callers (lane w707a: moved
    unchanged out of ensemble/randomforest.mojo): `compute_oob_score` inside a fit and the pass after a fit
    (ensemble/forest_auxiliary_device.mojo `forest_et_oob_device`).

    Classifier (`num_outputs` = n_outputs x `label_stride` leaf planes; `label_codes` the int32 codes rows x
    n_outputs): the subset accuracy of each output's first-max class over the valid rows, then `d_acc` re-laid in
    scikit-learn's oob_decision_function_ order (rows x classes x outputs) for the download.

    Regressor (`num_outputs` = n_outputs; `label_codes` the objective's [scales | targets row-major] buffer): each
    output's R^2 over the valid rows by the single-output chain (exact binary64 limb sums: `xtrees/oob.mojo`) into its
    own words, then their mean in output order (`rf_oob_multi_r2_mean_kernel`). The launches per output are a driver
    loop over the outputs (model structure), each kernel parallel over the rows."""
    if label_codes == 0:
        raise Error("OOB score: a multi-output fit needs its per-output codes or targets")
    comptime if CLASSIFIER:
        var n_out = num_outputs // label_stride
        var codes = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=label_codes)
        ctx.enqueue_function[rf_oob_multi_clf_stats_kernel](
            d_acc.unsafe_ptr(), d_cnt.unsafe_ptr(), codes, Int32(n_rows), Int32(n_out), Int32(label_stride),
            d_stats.unsafe_ptr(), grid_dim=ceildiv(n_rows, OOB_TPB), block_dim=OOB_TPB,
        )
        ctx.enqueue_function[rf_oob_score_kernel](
            d_words.unsafe_ptr(), d_stats.unsafe_ptr(), d_eflags.unsafe_ptr(), Int32(1), grid_dim=1, block_dim=1,
        )
        var d_t = ctx.enqueue_create_buffer[DType.uint64](max(n_rows * num_outputs, 1))
        ctx.enqueue_function[rf_oob_multi_transpose_kernel](
            d_acc.unsafe_ptr(), d_t.unsafe_ptr(), Int32(n_rows), Int32(n_out), Int32(label_stride),
            grid_dim=ceildiv(max(n_rows * num_outputs, 1), OOB_TPB), block_dim=OOB_TPB,
        )
        ctx.enqueue_copy(dst_buf=d_acc, src_buf=d_t)
        ctx.synchronize()
        _ = d_t^  # past the copy above (synchronized)
    else:
        var n_out = num_outputs
        var per_words = ctx.enqueue_create_buffer[DType.uint64](OOB_WORDS * n_out)
        per_words.enqueue_fill(UInt64(0))
        var per_stats = ctx.enqueue_create_buffer[DType.int32](OOB_STATS * n_out)
        per_stats.enqueue_fill(Int32(0))
        var per_flags = ctx.enqueue_create_buffer[DType.int32](E64_FLAGS * n_out)
        per_flags.enqueue_fill(Int32(0))
        var d_p1 = ctx.enqueue_create_buffer[DType.int64](E64_THREADS * E64_LIMBS)
        var d_p2 = ctx.enqueue_create_buffer[DType.int64](E64_THREADS * E64_LIMBS)
        var d_t1 = ctx.enqueue_create_buffer[DType.int64](E64_LIMBS)
        var d_t2 = ctx.enqueue_create_buffer[DType.int64](E64_LIMBS)
        var egrid = E64_THREADS // OOB_TPB
        for o in range(n_out):  # driver-loop: over outputs (one output's R^2 chain each, parallel over the rows)
            var y = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=label_codes + 4 * (n_out + o))
            var w = per_words.unsafe_ptr().unsafe_offset(o * OOB_WORDS)
            var s = per_stats.unsafe_ptr().unsafe_offset(o * OOB_STATS)
            var f = per_flags.unsafe_ptr().unsafe_offset(o * E64_FLAGS)
            ctx.enqueue_function[rf_oob_multi_reg_ysum_kernel](
                d_cnt.unsafe_ptr(), y, Int32(n_rows), Int32(n_out), d_p1.unsafe_ptr(), s, f,
                grid_dim=egrid, block_dim=OOB_TPB,
            )
            ctx.enqueue_function[limb_reduce_kernel](d_p1.unsafe_ptr(), d_t1.unsafe_ptr(), grid_dim=1, block_dim=E64_LIMBS)
            ctx.enqueue_function[round_kernel](d_t1.unsafe_ptr(), w, Int64(0), f, grid_dim=1, block_dim=1)
            ctx.enqueue_function[rf_oob_reg_mean_kernel](w, s, grid_dim=1, block_dim=1)
            ctx.enqueue_function[rf_oob_multi_reg_sq_kernel](
                d_acc.unsafe_ptr(), d_cnt.unsafe_ptr(), y, Int32(n_rows), Int32(n_out), Int32(n_out), Int32(o), w,
                d_p1.unsafe_ptr(), d_p2.unsafe_ptr(), f, grid_dim=egrid, block_dim=OOB_TPB,
            )
            ctx.enqueue_function[limb_reduce_kernel](d_p1.unsafe_ptr(), d_t1.unsafe_ptr(), grid_dim=1, block_dim=E64_LIMBS)
            ctx.enqueue_function[limb_reduce_kernel](d_p2.unsafe_ptr(), d_t2.unsafe_ptr(), grid_dim=1, block_dim=E64_LIMBS)
            ctx.enqueue_function[round_kernel](d_t1.unsafe_ptr(), w, Int64(1), f, grid_dim=1, block_dim=1)
            ctx.enqueue_function[round_kernel](d_t2.unsafe_ptr(), w, Int64(2), f, grid_dim=1, block_dim=1)
            ctx.enqueue_function[rf_oob_score_kernel](w, s, f, Int32(0), grid_dim=1, block_dim=1)
        ctx.enqueue_function[rf_oob_multi_r2_mean_kernel](
            per_words.unsafe_ptr(), per_stats.unsafe_ptr(), Int32(n_out), d_words.unsafe_ptr(), d_stats.unsafe_ptr(),
            grid_dim=1, block_dim=1,
        )
        ctx.synchronize()
        # the queued launches above read these through raw pointers until the synchronize
        _ = per_words^
        _ = per_stats^
        _ = per_flags^
        _ = d_p1^
        _ = d_p2^
        _ = d_t1^
        _ = d_t2^
