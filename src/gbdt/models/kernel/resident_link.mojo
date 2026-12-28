# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The resident GBDT predict's staging and link on the device (lane
hr2-gbdt-host, 2026-10-02).

`gbdt/resident_model.mojo` used to stage the input on host threads (NaN
substitution and the column-major transpose into a pinned buffer) and to
read the raw cursor back and apply the link (sigmoid, softmax, the Logloss
pair, the class codes) on host threads. Both are per element and per row,
so both are one GPU thread per element / row here:

  * `resident_stage_kernel`: one thread per (row, bordered column) of the
    raw input as the caller handed it (row- or column-major), the column's
    NaN treatment applied, written column-major for the binarize launches.
    A NaN on an `AsIs` column is recorded with an integer `Atomic.min` of
    the column number into one word, so the refusal names the LOWEST such
    column, as the host scan did.
  * `resident_link_kernel`: one thread per row, the mode's transform over
    the plane-major cursor, written in the caller's row-major layout.

The double-precision links are `core/soft_f64.mojo` (integer arithmetic
on the binary64 encoding: the Apple GPU has no float64), so every vendor and
the host column (`bindings/_mojolearn_gbdt_host.mojo`) compute the same
words. A float32 output is flushed to its signed zero when subnormal and the
pair's `p` likewise, the FTZ+DAZ host pool's result, spelled explicitly.
"""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.memory import bitcast

from checks.numerics import ftz, identical_log, identical_sigmoid
from gbdt.models.exp_link_body import (
    binary_class_value, class_probability, class_score_peak, class_score_term, exp_link_value, log_pair_values,
    twice_margin,
)
from core.soft_f64 import (
    SF64_ONE,
    SF64_ZERO,
    sf64_add,
    sf64_div,
    sf64_exp,
    sf64_from_f32,
    sf64_ftz,
    sf64_gt,
    sf64_neg,
    sf64_sigmoid_f32,
    sf64_sub,
    sf64_to_f32,
)
from core.step_words import StepWords

comptime _Words = StepWords[DType.float32]  # a word by its place: the raw pointer is touched there alone

comptime LINK_RAW = 0
comptime LINK_SOFTMAX = 1
comptime LINK_SIGMOID = 2
comptime LINK_SIGMOID_PAIR = 3
comptime LINK_CLASSES_BINARY = 4

#: `treat[f]` for a column without borders: never read, never written
comptime STAGE_SKIP = -1
#: the NaN-refusal word's "no NaN" value
comptime STAGE_NO_BAD = Int32(0x7FFFFFFF)

comptime STAGE_BLOCK = 256
# TOMBSTONE: MOJOLEARN_AFT_P06 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-07-base; code recoverable at 2f1be66a56.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_P06.expdel2-07-base.patch
comptime LINK_BLOCK = 256


def resident_stage_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    treat: MutPointer[Int32, MutAnyOrigin],
    bad: MutPointer[Int32, MutAnyOrigin],
    n_rows: Int32,
    n_cols: Int32,
    row_major: Int32,
):
    """One thread per element, grid-stride. `treat[f]` is the column's NaN
    treatment code, or `STAGE_SKIP`; codes 0/1/2 are `NAN_TREATMENT_AS_IS`,
    `AS_FALSE` (-inf) and `AS_TRUE` (+inf), `nan_substitution`'s values."""
    var n = Int(n_rows)
    var nc = Int(n_cols)
    var total = n * nc
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while i < total:
        var f: Int
        var r: Int
        if row_major != 0:
            r = i // nc
            f = i - r * nc
        else:
            f = i // n
            r = i - f * n
        var t = Int(treat[unsafe_offset=f])
        if t != STAGE_SKIP:
            var v = src[unsafe_offset=i]
            if v != v:
                if t == 0:
                    _ = Atomic.min(bad, Int32(f))
                elif t == 1:
                    v = bitcast[DType.float32](UInt32(0xFF800000))
                else:
                    v = bitcast[DType.float32](UInt32(0x7F800000))
            dst[unsafe_offset=f * n + r] = v
        i += stride


@always_inline
def _f32_out(w: UInt64) -> Float32:
    return ftz(sf64_to_f32(w))


@always_inline
def ova_probability(raw: Float32) -> Float32:
    """One class's probability of a MultiClassOneVsAll row: the sigmoid in soft binary64, float32 with the flush."""
    return _f32_out(sf64_sigmoid_f32(raw))


def resident_link_kernel(
    cursor: MutPointer[Float32, MutAnyOrigin],
    out_f32: MutPointer[Float32, MutAnyOrigin],
    out_u64: MutPointer[UInt64, MutAnyOrigin],
    out_i64: MutPointer[Int64, MutAnyOrigin],
    n_rows: Int32,
    dim: Int32,
    mode: Int32,
    sabotage: Int32,
    pair_swap: Int32,
):
    """One thread per row, grid-stride. `cursor` is plane-major
    (`cursor[k * n_rows + r]`). `sabotage` adds 1.0 to row 0 of plane 0
    before the transform (`MOJOLEARN_GBDT_RESIDENT_SABOTAGE`); `pair_swap`
    writes the pair as `[p, 1 - p]` (`MOJOLEARN_FOREST_HOST_SABOTAGE`)."""
    var n = Int(n_rows)
    var d = Int(dim)
    var m = Int(mode)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while r < n:
        var raw0 = cursor[unsafe_offset=r]
        if sabotage != 0 and r == 0:
            raw0 = raw0 + Float32(1.0)
        if m == LINK_RAW:
            out_f32[unsafe_offset=r * d] = raw0
            for k in range(1, d):
                out_f32[unsafe_offset=r * d + k] = cursor[unsafe_offset=k * n + r]
        elif m == LINK_SIGMOID_PAIR:
            var p = sf64_ftz(sf64_sigmoid_f32(raw0))
            var q = sf64_sub(SF64_ONE, p)
            if pair_swap != 0:
                out_u64[unsafe_offset=2 * r] = p
                out_u64[unsafe_offset=2 * r + 1] = q
            else:
                out_u64[unsafe_offset=2 * r] = q
                out_u64[unsafe_offset=2 * r + 1] = p
        elif m == LINK_CLASSES_BINARY:
            out_i64[unsafe_offset=r] = Int64(1) if raw0 > Float32(0.0) else Int64(0)
        elif m == LINK_SOFTMAX:
            # `multiclass_probabilities`' row: the max seeded at ZERO for
            # the pinned class, one double division per class (the bodies
            # `pinned_softmax_scale` / `pinned_softmax_value` / `pinned_class`,
            # shared with the scikit-learn classes' links below, lane w520-s4a)
            var mx = SF64_ZERO
            var se = SF64_ZERO
            var e_pin = SF64_ZERO
            pinned_softmax_scale(cursor, n, d, r, raw0, mx, se, e_pin)
            var w = d + 1
            for k in range(d):
                out_f32[unsafe_offset=r * w + k] = pinned_softmax_value(raw0 if k == 0 else cursor[unsafe_offset=k * n + r], mx, se)
            out_f32[unsafe_offset=r * w + d] = _f32_out(sf64_div(e_pin, se))
        else:
            # LINK_SIGMOID: the one-vs-all element
            for k in range(d):
                out_f32[unsafe_offset=r * d + k] = ova_probability(raw0 if k == 0 else cursor[unsafe_offset=k * n + r])
        r += stride


#: The exponential link (lane w520-s4a): HistGradientBoostingRegressor(loss='poisson')'s prediction, exp of the raw
#: score (scikit-learn's HalfPoissonLoss log link). A kernel of its own, not a mode of `resident_link_kernel`, so no
#: kernel chooses among more float formulas by a run-time code (AGENTS.md part 6). The host twin is
#: gbdt/host/gbdt_host_entries_impl.mojo `_entry_exp`; both call gbdt/models/exp_link_body.mojo `exp_link_value`.
comptime LINK_EXP = 7



def exp_link_kernel(
    cursor: MutPointer[Float32, MutAnyOrigin],
    out_f32: MutPointer[Float32, MutAnyOrigin],
    n_rows: Int32,
    dim: Int32,
):
    """Row-major exp of a plane-major cursor: `out[r * dim + k] = exp(cursor[k * n_rows + r])`. One thread per row,
    grid-stride."""
    var n = Int(n_rows)
    var d = Int(dim)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while r < n:
        for k in range(d):
            out_f32[unsafe_offset=r * d + k] = exp_link_value(cursor[unsafe_offset=k * n + r])
        r += stride


# ---- THE SCIKIT-LEARN CLASSES' DEVICE LINKS (lane w520-s4a): on the device after the predict (no host pass over the
# downloaded rows), each a kernel of its own (no run-time choice among float formulas). Their host twins are
# gbdt/host/gbdt_host_entries_impl.mojo `_entry_sk_link`.
# (lane w1067) A scikit-learn classifier of three classes or more holds ONE SCORE COLUMN A CLASS, none held at 0
# (gbdt/methods/stage_tree_body.mojo, the module note), so its links are the softmax over the model's `dim` columns as
# they are: predict_proba (LINK_CLASS_SOFTMAX), predict_log_proba (LINK_LOG_SOFTMAX), predict's codes
# (LINK_CLASS_CODES), `dim` wide (the codes one word). Its decision_function is LINK_RAW: the model's scores, nothing
# appended and nothing subtracted. (Before: the softmax with the last class's fixed 0, `dim + 1` wide, and a raw link
# that appended that 0 and took the starting scores' centre off every word of every row; words 9 and 10 were
# LINK_RAW_PINNED and LINK_CODES_PINNED.) The learner's own MultiClass model (GradientBoosting, its last class at 0)
# keeps LINK_SOFTMAX and LINK_CLASSES_PINNED of `resident_link_kernel` above.
comptime LINK_LOG_SOFTMAX = 8
comptime LINK_CLASS_SOFTMAX = 9
comptime LINK_CLASS_CODES = 10
comptime LINK_LOG_PAIR = 11


@always_inline
def pinned_softmax_scale(
    cursor: MutPointer[Float32, MutAnyOrigin], n: Int, d: Int, r: Int, raw0: Float32,
    mut mx: UInt64, mut se: UInt64, mut e_pin: UInt64,
):
    """A MultiClass row's softmax scale: the max of its approxes seeded at zero (the pinned class), the sum of the
    exponentials with the pinned one's, in soft binary64 (`multiclass_probabilities`' row)."""
    mx = SF64_ZERO
    for k in range(d):
        var v = sf64_from_f32(raw0 if k == 0 else cursor[unsafe_offset=k * n + r])
        if sf64_gt(v, mx):
            mx = v
    se = SF64_ZERO
    for k in range(d):
        var v = sf64_from_f32(raw0 if k == 0 else cursor[unsafe_offset=k * n + r])
        se = sf64_add(se, sf64_exp(sf64_sub(v, mx)))
    e_pin = sf64_exp(sf64_neg(mx))
    se = sf64_add(se, e_pin)


@always_inline
def pinned_softmax_value(v: Float32, mx: UInt64, se: UInt64) -> Float32:
    """One class's probability of a MultiClass row, float32 with the flush."""
    return _f32_out(sf64_div(sf64_exp(sf64_sub(sf64_from_f32(v), mx)), se))


@always_inline
def pinned_class(
    cursor: MutPointer[Float32, MutAnyOrigin], n: Int, d: Int, r: Int, raw0: Float32, mx: UInt64, se: UInt64,
    e_pin: UInt64,
) -> Int:
    """The class of a MultiClass row: the first largest float32 probability, the pinned class last."""
    var best = 0
    var best_value = Float32(0.0)
    for k in range(d):
        var value = pinned_softmax_value(raw0 if k == 0 else cursor[unsafe_offset=k * n + r], mx, se)
        if k == 0 or value > best_value:
            best = k
            best_value = value
    var pinned = _f32_out(sf64_div(e_pin, se))
    if pinned > best_value:
        best = d
    return best


def class_softmax_link_kernel[logged: Bool](
    cursor: MutPointer[Float32, MutAnyOrigin], out_f32: MutPointer[Float32, MutAnyOrigin], n_rows: Int32, dim: Int32,
):
    """(lane w1067) predict_proba of a row of a model of one score column a class: the softmax over its `dim` scores
    (gbdt/models/exp_link_body.mojo `class_score_peak`, `class_score_term`, `class_probability`: the row's largest
    score first, the terms added in class order, one division a class), row-major, `dim` wide. With `logged`
    predict_log_proba: the fixed-order log (`identical_log`) of each float32 probability, so it is log(predict_proba)
    word for word. The form is chosen at compile time. One thread per row, grid-stride; the largest index written is
    n_rows * dim - 1."""
    var n = Int(n_rows)
    var d = Int(dim)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while r < n:
        var peak = sf64_from_f32(cursor[unsafe_offset=r])
        for k in range(1, d):
            peak = class_score_peak(peak, cursor[unsafe_offset=k * n + r])
        var total = SF64_ZERO
        for k in range(d):
            total = sf64_add(total, class_score_term(cursor[unsafe_offset=k * n + r], peak))
        for k in range(d):
            var p = class_probability(cursor[unsafe_offset=k * n + r], peak, total)
            comptime if logged:
                out_f32[unsafe_offset=r * d + k] = identical_log(p)
            else:
                out_f32[unsafe_offset=r * d + k] = p
        r += stride


def class_codes_link_kernel(
    cursor: MutPointer[Float32, MutAnyOrigin], out_i32: MutPointer[Int32, MutAnyOrigin], n_rows: Int32, dim: Int32,
):
    """(lane w1067) predict's int32 class code of a row of a model of one score column a class: the class of its
    largest raw score, the first of equals: numpy's argmax, which scikit-learn's predict takes of the raw scores
    (sklearn/ensemble/_gb.py GradientBoostingClassifier `predict`) and, the softmax being increasing in a score, the
    class of the largest probability too. One float32 compare a class and no exponential: the form that held the last
    class at 0 took the softmax of every row first. One thread per row, grid-stride; the largest index written is
    n_rows - 1. The host twin (`_entry_sk_link`) holds the same compare."""
    var n = Int(n_rows)
    var d = Int(dim)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while r < n:
        var best = 0
        var best_score = cursor[unsafe_offset=r]
        for k in range(1, d):
            var score = cursor[unsafe_offset=k * n + r]
            if score > best_score:
                best = k
                best_score = score
        out_i32[unsafe_offset=r] = Int32(best)
        r += stride


def log_pair_link_kernel(
    cursor: MutPointer[Float32, MutAnyOrigin], out_f32: MutPointer[Float32, MutAnyOrigin], n_rows: Int32,
):
    """A binary predict_log_proba row (`log_pair_values`). One thread per row, grid-stride."""
    var n = Int(n_rows)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while r < n:
        var lo = Float32(0)
        var hi = Float32(0)
        log_pair_values(cursor[unsafe_offset=r], lo, hi)
        out_f32[unsafe_offset=2 * r] = lo
        out_f32[unsafe_offset=2 * r + 1] = hi
        r += stride


#: (lane w1057) GradientBoosting's predict of a classification loss: the class code of a row as one float32, the element
#: type of its raw scores and of the y it was fitted on. LINK_CLASS_BINARY: 1 above a raw score of 0 (CatBoost's rule);
#: LINK_CLASS_PINNED: a MultiClass row's `pinned_class`; LINK_CLASS_OVA: the first largest float32 sigmoid of a
#: MultiClassOneVsAll row. The host twin: gbdt/host/gbdt_host_entries_impl.mojo `_entry_booster_link`.
comptime LINK_CLASS_BINARY = 15
comptime LINK_CLASS_PINNED = 16
comptime LINK_CLASS_OVA = 17
#: (lane w1057) prediction_type='LogProbability' of a MultiClassOneVsAll model: the fixed-order log of each float32
#: probability the sigmoid link writes
comptime LINK_LOG_SIGMOID = 18
#: (lanes w1057, w1067) prediction_type='LogProbability' of the learner's own MultiClass model, whose last class is held
#: at 0: the fixed-order log of each float32 probability LINK_SOFTMAX writes, `dim + 1` wide. (LINK_LOG_SOFTMAX reads
#: one score column a class.)
comptime LINK_LOG_PINNED = 19


def log_pinned_link_kernel(
    cursor: MutPointer[Float32, MutAnyOrigin], out_f32: MutPointer[Float32, MutAnyOrigin], n_rows: Int32, dim: Int32,
):
    """The log of a MultiClass row's probabilities, the pinned class last. One thread per row, grid-stride."""
    var n = Int(n_rows)
    var d = Int(dim)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while r < n:
        var mx = SF64_ZERO
        var se = SF64_ZERO
        var e_pin = SF64_ZERO
        var raw0 = cursor[unsafe_offset=r]
        pinned_softmax_scale(cursor, n, d, r, raw0, mx, se, e_pin)
        for k in range(d):
            out_f32[unsafe_offset=r * (d + 1) + k] = identical_log(pinned_softmax_value(raw0 if k == 0 else cursor[unsafe_offset=k * n + r], mx, se))
        out_f32[unsafe_offset=r * (d + 1) + d] = identical_log(_f32_out(sf64_div(e_pin, se)))
        r += stride


def class_value_link_kernel[link: Int](
    cursor: MutPointer[Float32, MutAnyOrigin], out_f32: MutPointer[Float32, MutAnyOrigin], n_rows: Int32, dim: Int32,
):
    """One of the three class links, chosen at compile time. One thread per row, grid-stride."""
    var n = Int(n_rows)
    var d = Int(dim)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    var scores = _Words(cursor)
    var answer = _Words(out_f32)
    while r < n:
        var raw0 = scores.load(r)
        comptime if link == LINK_CLASS_BINARY:
            answer.store(r, binary_class_value(raw0))
        elif link == LINK_CLASS_PINNED:
            var mx = SF64_ZERO
            var se = SF64_ZERO
            var e_pin = SF64_ZERO
            pinned_softmax_scale(cursor, n, d, r, raw0, mx, se, e_pin)
            answer.store(r, Float32(pinned_class(cursor, n, d, r, raw0, mx, se, e_pin)))
        else:
            var best = 0
            var best_value = ova_probability(raw0)
            for k in range(1, d):
                var value = ova_probability(scores.load(k * n + r))
                if value > best_value:
                    best = k
                    best_value = value
            answer.store(r, Float32(best))
        r += stride


def log_sigmoid_link_kernel(
    cursor: MutPointer[Float32, MutAnyOrigin], out_f32: MutPointer[Float32, MutAnyOrigin], n_rows: Int32, dim: Int32,
):
    """Row-major log of `ova_probability`, one column per class. One thread per row, grid-stride."""
    var n = Int(n_rows)
    var d = Int(dim)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    var scores = _Words(cursor)
    var answer = _Words(out_f32)
    while r < n:
        for k in range(d):
            answer.store(r * d + k, identical_log(ova_probability(scores.load(k * n + r))))
        r += stride


#: (audit w1049a) the exponential loss's two links over a binary model: twice the raw score (what its predict_proba and
#: staged_predict_proba take the sigmoid of), and its predict_log_proba, the log pair at twice the raw score
comptime LINK_RAW_TWICE = 13
comptime LINK_LOG_PAIR_TWICE = 14


def twice_link_kernel[pair: Bool](
    cursor: MutPointer[Float32, MutAnyOrigin], out_f32: MutPointer[Float32, MutAnyOrigin], n_rows: Int32,
):
    """An exponential-loss classifier's row (gbdt/models/exp_link_body.mojo `twice_margin`): one word, twice the raw
    score, or with `pair` the log pair of it (`log_pair_values`). One thread per row, grid-stride. The host twin:
    gbdt/host/gbdt_host_entries_impl.mojo `_entry_twice_link`."""
    var n = Int(n_rows)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while r < n:
        var margin = twice_margin(cursor[unsafe_offset=r])
        comptime if pair:
            var lo = Float32(0)
            var hi = Float32(0)
            log_pair_values(margin, lo, hi)
            out_f32[unsafe_offset=2 * r] = lo
            out_f32[unsafe_offset=2 * r + 1] = hi
        else:
            out_f32[unsafe_offset=r] = margin
        r += stride


#: (lane w520-s4a) apply's answer: float64 leaf nodes, one a (row, tree), from a per-tree capture of the one-column
#: model whose leaves hold their nodes. (lane w1067: every tree of a scikit-learn classifier is one class's own tree
#: with its own column in the answer, so the form that wrote dim + 1 columns a tree, the last a fixed 0 for the class
#: held at 0, is gone with that class.)
comptime LINK_APPLY = 12


def apply_link_kernel(
    cursor: MutPointer[Float32, MutAnyOrigin], out_w64: MutPointer[UInt64, MutAnyOrigin], n_rows: Int32,
):
    """One thread per (row, tree) virtual row: its node (exact in float32: nodes stay below 2**24) widened to a
    binary64 word by `sf64_from_f32` (the exact widening in integer arithmetic: no float64 value on the device, which
    Metal lacks; the host column writes the same words). Grid-stride; the largest index written is n_rows - 1."""
    var n = Int(n_rows)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while r < n:
        out_w64[unsafe_offset=r] = sf64_from_f32(cursor[unsafe_offset=r])
        r += stride
