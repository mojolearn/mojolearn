# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed host bodies behind `bindings/_mojolearn_gbdt_host.mojo`'s
Python doors (lane thin-trees-metrics, 2026-10-21): moved word for word out
of that shell, same operations in the same order, so a Python-free caller
reaches the same source. No Python here.

The model text reader (`_HostModelArrays`, `_parse_model` and its token
helpers), the RAW / SOFTMAX / SIGMOID predict walks, the sigmoid entries,
the binary prediction transforms, and the scans and reads `gbdt_fit`
makes of its tails (NaN in X, a constant eval target, the group sizes, the
PairLogit pairs, the categorical flags, the binary class row weights).
"""
from std.math import isfinite
from std.memory import bitcast

from core.hostptr import read_f32
from gbdt.data.class_weight_body import class_weight_slot, class_weighted
from checks.numerics import ftz, identical_log
from gbdt.models.binary_link_body import binary_code, binary_positive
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
    sf64_sigmoid_f64,
    sf64_sub,
    sf64_to_f32,
)
from core.step_words import StepWords  # a word by its place: the raw pointer is touched there alone
from gbdt.gbdt_host_predict import gbdt_host_predict
from gbdt.gbdt_host_ctr import gbdt_host_expand_ctr
from gbdt.host_archive_gbdt import HOST_TAKE_SET, HostArchiveGBDT, host_archive_gbdt_text, host_set_tail_close
from gbdt.models.oblivious_model import SET_SPLIT_WORDS
from core.host_parallel import host_nested_units, host_parallelize
from core.host_predict_threads import (
    host_predict_chunk,
    host_predict_task_count_work,
)
from gbdt.data.quantization import (
    NAN_TREATMENT_AS_FALSE,
    NAN_TREATMENT_AS_IS,
    NAN_TREATMENT_AS_TRUE,
)


# ===========================================================================
# THE ENTRIES' ROW SPLITS (lane gbdt-host-par)
# ===========================================================================


#: the pointers an entry's host task reads and writes through
comptime _EntryF32Ptr = MutPointer[Float32, MutUntrackedOrigin]
comptime _EntryF64Ptr = MutPointer[Float64, MutUntrackedOrigin]
comptime _EntryU32Ptr = MutPointer[UInt32, MutUntrackedOrigin]
comptime _EntryIntPtr = MutPointer[Int, MutUntrackedOrigin]


def _entry_units(items: Int, work: Int) -> Int:
    """The task count of an entry's split over `items` independent rows or
    elements of `work` scalar operations in all: the host GBDT rule
    (`gbdt/host/gbdt_oracle.mojo::_gbdt_units`, restated because this
    module does not import the oracle): one task per core, never more than
    the items, the grain floor, and ONE while a host region is open (the
    nested rule: a member's predict or fit inside a pool task)."""
    return host_nested_units(host_predict_task_count_work(items, work))


def _entry_copy_f32(src: List[Float32], count: Int, dst: _EntryF32Ptr):
    """`dst[i] = src[i]` for `count` elements (a move), in contiguous
    ranges across the tasks."""
    var units = _entry_units(count, count)
    var chunk = host_predict_chunk(count, units)
    var src_p = rebind[_EntryF32Ptr](src.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm count, imm src_p, imm dst}:
        for i in range(unit * chunk, min(count, (unit + 1) * chunk)):
            dst[unsafe_offset=i] = src_p[unsafe_offset=i]

    host_parallelize(rows, units)
    _ = len(src)


def _entry_softmax_range(
    lo: Int, hi: Int, eff: Int, margins: _EntryF32Ptr, op: _EntryF32Ptr
):
    """`resident_link_kernel`'s softmax for the rows `[lo, hi)`: a row's
    maximum, its sum of exponentials and its quotients in class order, in
    soft binary64 (integers): one device thread a row."""
    for r in range(lo, hi):
        # lane hr2-gbdt-host: `resident_link_kernel`'s softmax row,
        # in soft binary64 (core/soft_f64.mojo), so this column
        # and every GPU column compute the same words
        var mx = SF64_ZERO
        for k in range(eff):
            var v = sf64_from_f32(margins[unsafe_offset=r * eff + k])
            if sf64_gt(v, mx):
                mx = v
        var se = SF64_ZERO
        for k in range(eff):
            se = sf64_add(se, sf64_exp(sf64_sub(sf64_from_f32(margins[unsafe_offset=r * eff + k]), mx)))
        var e_pin = sf64_exp(sf64_neg(mx))
        se = sf64_add(se, e_pin)
        for k in range(eff):
            op[unsafe_offset=r * (eff + 1) + k] = ftz(sf64_to_f32(sf64_div(sf64_exp(sf64_sub(sf64_from_f32(margins[unsafe_offset=r * eff + k]), mx)), se)))
        op[unsafe_offset=r * (eff + 1) + eff] = ftz(sf64_to_f32(sf64_div(e_pin, se)))


def _entry_softmax(margins: List[Float32], n_rows: Int, eff: Int, op: _EntryF32Ptr):
    """The softmax link over every row, the rows in contiguous ranges
    across the tasks (`_entry_softmax_range`)."""
    var units = _entry_units(n_rows, 64 * n_rows * (eff + 1))
    var chunk = host_predict_chunk(n_rows, units)
    var margins_p = rebind[_EntryF32Ptr](margins.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm eff, imm margins_p, imm op}:
        _entry_softmax_range(
            unit * chunk, min(n_rows, (unit + 1) * chunk), eff, margins_p, op
        )

    host_parallelize(rows, units)
    _ = len(margins)


def _entry_sigmoid(margins: List[Float32], count: Int, op: _EntryF32Ptr):
    """The sigmoid link per element (soft binary64, one device thread an
    element), the elements in contiguous ranges across the tasks."""
    var units = _entry_units(count, 64 * count)
    var chunk = host_predict_chunk(count, units)
    var margins_p = rebind[_EntryF32Ptr](margins.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm count, imm margins_p, imm op}:
        for i in range(unit * chunk, min(count, (unit + 1) * chunk)):
            op[unsafe_offset=i] = ftz(sf64_to_f32(sf64_sigmoid_f32(margins_p[unsafe_offset=i])))

    host_parallelize(rows, units)
    _ = len(margins)


def _entry_row_weights_range(
    lo: Int,
    hi: Int,
    y: _EntryF32Ptr,
    has_sample: Bool,
    sample_weights: _EntryF32Ptr,
    has_class: Bool,
    class_weights: _EntryF32Ptr,
    row_weights: _EntryF32Ptr,
) -> Int:
    """`gbdt_host_binary_row_weights` for the rows `[lo, hi)`; returns the
    first row whose sample weight is negative, or -1."""
    var bad = -1
    for r in range(lo, hi):
        var weight = Float32(1.0)
        if has_sample:
            weight = sample_weights[unsafe_offset=r]
            if weight < Float32(0.0):
                if bad < 0:
                    bad = r
        if has_class:
            # the device fold kernel's one body (`class_weight_slot`, `class_weighted`:
            # `gbdt/data/class_weight_body.mojo`)
            var cls = class_weight_slot(y[unsafe_offset=r], False)
            weight = class_weighted(weight, class_weights[unsafe_offset=cls])
        row_weights[unsafe_offset=r] = weight
    return bad


def _sigmoid_pair_range(rp: _EntryF64Ptr, op: _EntryF64Ptr, lo: Int, hi: Int):
    for i in range(lo, hi):
        var r = rp.unsafe_load(i)
        # lane hr2-gbdt-host: `resident_link_kernel`'s pair, soft binary64
        var pb = sf64_ftz(sf64_sigmoid_f64(bitcast[DType.uint64](r)))
        var p = bitcast[DType.float64](pb)
        var q = bitcast[DType.float64](sf64_sub(SF64_ONE, pb))
        op.unsafe_store(2 * i, q)
        op.unsafe_store(2 * i + 1, p)


def _binary_prediction_range[probabilities: Bool, dtype: DType](
    rp: MutPointer[Float32, MutUntrackedOrigin],
    op: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    lo: Int,
    hi: Int,
):
    for i in range(lo, hi):
        var margin = rp.unsafe_load(i)
        comptime if probabilities:
            var positive = binary_positive(margin)
            op.unsafe_store(2 * i, Scalar[dtype](ftz(Float32(1) - positive)))
            op.unsafe_store(2 * i + 1, Scalar[dtype](positive))
        else:
            op.unsafe_store(i, Scalar[dtype](binary_code(margin)))


# ===========================================================================
# THE MODEL TEXT, READ (the records `gbdt_host_model_text` and the GPU
# binding's `model_text` write; `gbdt/models/model_text.mojo:706` is the
# reader this follows, for the oblivious float-only shape)
# ===========================================================================


@fieldwise_init
struct _HostModelArrays(Movable):
    var fold_counts: List[Int32]
    var one_hot: List[Int32]
    var nan_treatment: List[Int32]
    var border_offsets: List[Int32]
    var borders: List[Float32]
    var tree_offsets: List[Int32]
    var split_feature: List[Int32]
    var split_bin: List[Int32]
    var split_take_bin: List[Int32]
    var leaf_offsets: List[Int32]
    var leaves: List[Float32]
    var dim: Int
    var bias: Float64
    # output columns 1, 2, ...'s own starting points (`TAdditiveModel.
    # bias_rest`; empty: every column starts at `bias`)
    var bias_rest: List[Float64]
    # the NON-SYMMETRIC shape (`ntree` / `node`, `model_text.mojo:535-600`):
    # `split_*` then hold one record per pre-order node, these the node's
    # LEAF-COUNT subtrees, and `tree_offsets` the prefix scan of node counts
    var node_left: List[Int32]
    var node_right: List[Int32]
    var non_symmetric: Bool


def _fields(line: String) raises -> List[String]:
    """`_fields` (`model_text.mojo:686-695`)."""
    var out = List[String]()
    for piece in line.split(" "):
        var s = String(piece)
        if s.byte_length() > 0:
            out.append(s)
    return out^


def _hex_value(code: Int) raises -> Int:
    if code >= 48 and code <= 57:
        return code - 48
    if code >= 97 and code <= 102:
        return code - 87
    if code >= 65 and code <= 70:
        return code - 55
    raise Error("not a hex digit: byte value " + String(code))


def _token_bits(tok: String, digits: Int) raises -> UInt64:
    """The hex half of `<decimal>/<hex bits>`, the half both readers load."""
    var parts = tok.split("/")
    if len(parts) != 2:
        raise Error("malformed float token '" + tok + "'")
    var s = String(parts[1])
    if s.byte_length() != digits:
        raise Error(
            "expected " + String(digits) + " hex digits, got '" + s + "'"
        )
    var v = UInt64(0)
    for i in range(digits):
        v = (v << UInt64(4)) | UInt64(_hex_value(ord(String(s[byte=i]))))
    return v


def _need(t: List[String], count: Int, kind: String) raises:
    if len(t) < count:
        raise Error("a `" + kind + "` record is short")


def _parse_model(text: String) raises -> _HostModelArrays:
    var n_features = -1
    var n_trees = -1
    var n_losses = -1
    var header_seen = 0
    var features_seen = 0
    var trees_seen = 0
    var losses_seen = 0
    var arrays = _HostModelArrays(
        List[Int32](), List[Int32](), List[Int32](), List[Int32](),
        List[Float32](), List[Int32](), List[Int32](), List[Int32](),
        List[Int32](), List[Int32](), List[Float32](), -1, Float64(0.0),
        List[Float64](), List[Int32](), List[Int32](), False,
    )
    arrays.border_offsets.append(Int32(0))
    arrays.tree_offsets.append(Int32(0))
    arrays.leaf_offsets.append(Int32(0))
    var set_tail = List[UInt32]()  # (lane w1070) the set words of the category-set nodes, in record order
    var cur_splits = 0
    var cur_leaves = 0
    var cur_weights = 0
    var cur_dim = 1
    # per tree, what completes it: `depth` splits and `(1 << depth) * dim`
    # leaves (`tree`), or `nodes` nodes, `(nodes + 1) * dim` leaves and, with
    # `weights 1`, `nodes + 1` weights (`ntree`)
    var want_splits = 0
    var want_leaves = 0
    var want_weights = 0
    var shape_kind = 0  # 1 oblivious, 2 non-symmetric; one file, one shape
    # SERIAL BY NATURE (lane gbdt-host-par): the model text is read record
    # by record; each record appends to the arrays the next one indexes
    # (the token, digit and border loops inside are one record's parse)
    for raw in text.split("\n"):
        var line = String(raw)
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var t = _fields(line)
        if len(t) == 0:
            continue
        var kind = t[0]
        if kind == String("format"):
            _need(t, 3, "format")
            if header_seen != 0 or t[1] != String("mojolearn-model"):
                raise Error("not a mojolearn-model file")
            if Int(t[2]) != 2:
                raise Error("format version " + t[2] + ", this reader is version 2")
            header_seen = 1
        elif kind == String("features"):
            _need(t, 3, "features")
            if header_seen != 1:
                raise Error("`features` must follow `format`")
            n_features = Int(t[1])
            header_seen = 2
        elif kind == String("trees"):
            _need(t, 2, "trees")
            if header_seen != 2:
                raise Error("`trees` must follow `features`")
            n_trees = Int(t[1])
            header_seen = 3
        elif kind == String("losses"):
            _need(t, 2, "losses")
            if header_seen != 3:
                raise Error("`losses` must follow `trees`")
            n_losses = Int(t[1])
            header_seen = 4
        elif kind == String("bias"):
            _need(t, 2, "bias")
            arrays.bias = bitcast[DType.float64](_token_bits(t[1], 16))
            arrays.bias_rest = List[Float64]()
            for d in range(2, len(t)):  # small-loop(the output columns past the first)
                arrays.bias_rest.append(bitcast[DType.float64](_token_bits(t[d], 16)))
        elif kind == String("feature"):
            _need(t, 12, "feature")
            if header_seen != 4 or Int(t[1]) != features_seen:
                raise Error("a `feature` record out of order")
            var folds = Int(t[3])
            var flag = Int(t[5])
            if t[6] != String("type") or (t[7] != String("float") and t[7] != String("cat")):
                _refuse_predict("a feature of type " + t[7])
            var treat: Int32
            if t[9] == String("as_is"):
                treat = Int32(NAN_TREATMENT_AS_IS)
            elif t[9] == String("as_false"):
                treat = Int32(NAN_TREATMENT_AS_FALSE)
            elif t[9] == String("as_true"):
                treat = Int32(NAN_TREATMENT_AS_TRUE)
            else:
                raise Error("unknown nan treatment '" + t[9] + "'")
            var nb = Int(t[11])
            if len(t) != 12 + nb:
                raise Error("feature " + t[1] + " declares " + t[11] + " borders")
            for b in range(nb):
                arrays.borders.append(
                    bitcast[DType.float32](UInt32(_token_bits(t[12 + b], 8)))
                )
            arrays.fold_counts.append(Int32(folds))
            arrays.one_hot.append(Int32(1) if flag != 0 else Int32(0))
            arrays.nan_treatment.append(treat)
            arrays.border_offsets.append(Int32(len(arrays.borders)))
            features_seen += 1
        elif kind == String("tree") or kind == String("ntree"):
            _need(t, 8, kind)
            if features_seen != n_features or Int(t[1]) != trees_seen:
                raise Error("a `" + kind + "` record out of order")
            if trees_seen > 0 and (
                cur_splits != want_splits or cur_leaves != want_leaves
                or cur_weights != want_weights
            ):
                raise Error("tree " + String(trees_seen - 1) + " is incomplete")
            var this_kind = 1 if kind == String("tree") else 2
            if shape_kind != 0 and shape_kind != this_kind:
                raise Error("a model text mixing oblivious and non-symmetric trees")
            shape_kind = this_kind
            arrays.non_symmetric = this_kind == 2
            var size = Int(t[3])
            cur_dim = Int(t[5])
            var n_values: Int
            if this_kind == 1:
                # (audit w707a) a GradientBoostingClassifier's shared trees
                # carry their leaf weights; the walk does not read them
                if size < 0 or size > 31 or cur_dim < 1:
                    raise Error("tree depth or dim is not sane")
                n_values = (1 << size) * cur_dim
                want_weights = (1 << size) if Int(t[7]) != 0 else 0
            else:
                if t[2] != String("nodes") or t[4] != String("dim") or t[6] != String("weights"):
                    raise Error("an `ntree` record has 8 fields")
                if size < 0 or cur_dim < 1:
                    raise Error("non-symmetric node count or dim is not sane")
                n_values = (size + 1) * cur_dim
                want_weights = (size + 1) if Int(t[7]) != 0 else 0
            if arrays.dim == -1:
                arrays.dim = cur_dim
            elif arrays.dim != cur_dim:
                raise Error("tree " + t[1] + " has a different dim")
            want_splits = size
            want_leaves = n_values
            cur_splits = 0
            cur_leaves = 0
            cur_weights = 0
            trees_seen += 1
            arrays.tree_offsets.append(
                arrays.tree_offsets[len(arrays.tree_offsets) - 1] + Int32(size)
            )
            arrays.leaf_offsets.append(
                arrays.leaf_offsets[len(arrays.leaf_offsets) - 1] + Int32(n_values)
            )
        elif kind == String("split") or kind == String("node"):
            var base = 5 if kind == String("split") else 7
            _need(t, base, kind)
            if (shape_kind == 1) != (kind == String("split")) or Int(t[1]) != trees_seen - 1 or Int(t[2]) != cur_splits:
                raise Error("a `" + kind + "` record out of order")
            arrays.split_feature.append(Int32(Int(t[3])))
            arrays.split_bin.append(Int32(Int(t[4])))
            var take_bin = len(t) >= base + 2 and t[base] == String("split_type") and t[base + 1] == String("take_bin")
            if (kind == String("node") and len(t) == base + 2 + SET_SPLIT_WORDS and t[base] == String("split_type")
                    and t[base + 1] == String("take_set")):
                # (lane w1070) a category-set node (gbdt/host_archive_gbdt.mojo, "THE HOST ARRAYS OF A MODEL WITH
                # CATEGORY-SET NODES"): flag 2, its bin the place of its eight set words, which go after the last
                # record (`host_set_tail_close`, below)
                arrays.split_bin[len(arrays.split_bin) - 1] = Int32(len(set_tail))
                arrays.split_take_bin.append(Int32(HOST_TAKE_SET))
                for w in range(SET_SPLIT_WORDS):  # small-loop(the eight words of one set)
                    var word = Int(t[base + 2 + w])
                    if word < 0 or word > 4294967295:
                        raise Error("a `take_set` node's set word is outside 32 bits")
                    set_tail.append(UInt32(word))
            else:
                arrays.split_take_bin.append(Int32(1) if take_bin else Int32(0))
            if kind == String("node"):
                arrays.node_left.append(Int32(Int(t[5])))
                arrays.node_right.append(Int32(Int(t[6])))
            cur_splits += 1
        elif kind == String("leaf"):
            _need(t, 4, "leaf")
            if Int(t[1]) != trees_seen - 1 or Int(t[2]) != cur_leaves:
                raise Error("a `leaf` record out of order")
            arrays.leaves.append(bitcast[DType.float32](UInt32(_token_bits(t[3], 8))))
            cur_leaves += 1
        elif kind == String("weight"):
            # a tree's leaf weights (64-bit tokens on a non-symmetric tree,
            # 32-bit on a symmetric one): counted for completeness, not read
            # by the walk
            _need(t, 4, "weight")
            if Int(t[1]) != trees_seen - 1 or Int(t[2]) != cur_weights:
                raise Error("a `weight` record out of order")
            _ = _token_bits(t[3], 16 if shape_kind == 2 else 8)
            cur_weights += 1
        elif kind == String("loss"):
            losses_seen += 1
        elif (
            kind == String("ctr_columns")
            or kind == String("ctr_table") or kind == String("ctr_entry")
            or kind == String("tensor_ctr_registry")
        ):
            _refuse_predict("a model with `" + kind + "` records")
        else:
            raise Error("unknown record keyword '" + kind + "'")
    if header_seen != 4 or features_seen != n_features or trees_seen != n_trees:
        raise Error("the model text is incomplete")
    if losses_seen != n_losses:
        raise Error("the model text declares " + String(n_losses) + " losses")
    if trees_seen > 0 and (
        cur_splits != want_splits or cur_leaves != want_leaves
        or cur_weights != want_weights
    ):
        raise Error("tree " + String(trees_seen - 1) + " is incomplete")
    if arrays.dim == -1:
        arrays.dim = 1
    # (lane w1070) the category-set nodes' words after the last record; nothing for a model without one
    host_set_tail_close(arrays.split_bin, arrays.split_take_bin, set_tail, len(arrays.split_feature))
    return arrays^


def _refuse_predict(what: String) raises:
    raise Error(
        "GradientBoosting predict on the CPU is not implemented for " + what
        + "; the CPU predict reads models of numeric features only"
    )


# ===========================================================================
# THE FIT'S SCANS AND TAIL READS (`gbdt_fit_binding` and its arms)
# ===========================================================================


# fx-leftovers-product (2026-11-19): `gbdt_host_has_nan_f32` (the scan of an
# already copied list) is removed. Lane gbdt-cpu-rest-4-pwl (2026-11-23):
# `gbdt_host_read_f32_nan`, its successor (the copy with the any-NaN test
# riding its loads), is deleted too: its one caller, the pointwise
# searcher's arm, never read the verdict (NaN is binned by the shared grid),
# so the arm reads X with `read_f32` as every other arm does.


# Lane gbdt-rest-3 (2026-11-23): `gbdt_host_has_nan_ptr` is deleted; its one
# caller, the host runner's by-name refusal of a NaN in a one_hot_features
# column, is gone (the one-hot scan skips a NaN as the device's does, and
# the binarize refuses it in `train`'s words on both columns).


def gbdt_host_eval_const(ey: List[Float32], n_eval_rows: Int) -> Bool:
    """`UpdateUseBestModel` (`options_helper.cpp:100-113`): every eval target
    equals the first."""
    var eval_const = True
    # KEPT SERIAL, named (lane gbdt-host-par): an early-exit scan, once per
    # fit; it stops at the first target that differs
    for r in range(1, n_eval_rows):
        if ey[r] != ey[0]:
            eval_const = False
            break
    return eval_const


def gbdt_host_load_u32(cp: MutPointer[UInt32, MutUntrackedOrigin], n: Int) -> List[UInt32]:
    """The first `n` uint32 words at `cp`, in order."""
    var out = List[UInt32]()
    for f in range(n):
        out.append(cp.unsafe_load(f))
    return out^


def gbdt_host_load_sources(sp: MutPointer[UInt32, MutUntrackedOrigin], n_sources: Int) -> List[Int]:
    """The two-level FeatureFreq source ids, widened to `Int`."""
    var sources = List[Int]()
    for i in range(n_sources):
        sources.append(Int(sp.unsafe_load(i)))
    return sources^


def gbdt_host_group_sizes(
    gp: MutPointer[UInt32, MutUntrackedOrigin], n_groups: Int, tail_rows: Int
) raises -> List[Int]:
    """The group tail's sizes, each refused when zero, their sum refused
    unless it covers every row (`gbdt/train.mojo::train`'s words)."""
    var host_group_sizes = List[Int]()
    var covered = 0
    # SERIAL BY NATURE (admission, once per fit): the refusal names the
    # FIRST empty group and the cover is a running sum
    for g in range(n_groups):
        var size = gp.unsafe_load(g)
        if size == UInt32(0):
            raise Error("group_id: group " + String(g) + " has no rows")
        covered += Int(size)
        host_group_sizes.append(Int(size))
    if covered != tail_rows:
        raise Error(
            "group_id: the group sizes cover " + String(covered)
            + " rows of " + String(tail_rows)
        )
    return host_group_sizes^


def gbdt_host_read_pairs(
    pp: MutPointer[UInt32, MutUntrackedOrigin],
    pw: MutPointer[Float32, MutUntrackedOrigin],
    n_pairs: Int,
    mut host_pair_winners: List[UInt32],
    mut host_pair_losers: List[UInt32],
    mut host_pair_weights: List[Float32],
):
    """The PairLogit pairs tail: (winner, loser) word pairs and one weight each."""
    # one pair a unit (three moves), the pairs in contiguous ranges
    var win_at = len(host_pair_winners)
    var lose_at = len(host_pair_losers)
    var weight_at = len(host_pair_weights)
    host_pair_winners.resize(win_at + n_pairs, UInt32(0))
    host_pair_losers.resize(lose_at + n_pairs, UInt32(0))
    host_pair_weights.resize(weight_at + n_pairs, Float32(0.0))
    var units = _entry_units(n_pairs, 3 * n_pairs)
    var chunk = host_predict_chunk(n_pairs, units)
    var win_p = rebind[_EntryU32Ptr](host_pair_winners.unsafe_ptr())
    var lose_p = rebind[_EntryU32Ptr](host_pair_losers.unsafe_ptr())
    var weight_p = rebind[_EntryF32Ptr](host_pair_weights.unsafe_ptr())

    def pair_rows(unit: Int) {imm chunk, imm n_pairs, imm pp, imm pw, imm win_at, imm lose_at, imm weight_at, imm win_p, imm lose_p, imm weight_p}:
        for q in range(unit * chunk, min(n_pairs, (unit + 1) * chunk)):
            win_p[unsafe_offset=win_at + q] = pp.unsafe_load(2 * q)
            lose_p[unsafe_offset=lose_at + q] = pp.unsafe_load(2 * q + 1)
            weight_p[unsafe_offset=weight_at + q] = pw.unsafe_load(q)

    host_parallelize(pair_rows, units)
    _ = len(host_pair_winners)
    _ = len(host_pair_losers)
    _ = len(host_pair_weights)


def gbdt_host_binary_row_weights(
    y: List[Float32], n_rows: Int, class_weights: List[Float32],
    sample_weights: List[Float32],
) raises -> List[Float32]:
    """Build `train`'s binary weight column from sample and class weights."""
    # The existing weighted Logloss search and leaf owners accept either
    # source of row weights. Match target_prep.mojo's single product when
    # both are supplied; without class weights, copy the sample word.
    if len(sample_weights) != 0 and len(sample_weights) != n_rows:
        raise Error("sample_weight size mismatch")
    if len(class_weights) != 0 and len(class_weights) != 2:
        raise Error("class_weights takes 2 entries for loss 'Logloss'")
    var row_weights = List[Float32](length=n_rows, fill=Float32(0.0))
    # one statement per row, the rows in contiguous ranges; a negative
    # sample weight is reported by its task and the FIRST one in row order
    # (the ranges ascend) is the refusal, as the serial loop raised it
    var units = _entry_units(n_rows, 4 * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var bad = List[Int](length=max(units, 1), fill=-1)
    var has_sample = len(sample_weights) != 0
    var has_class = len(class_weights) != 0
    var y_p = rebind[_EntryF32Ptr](y.unsafe_ptr())
    var sw_p = rebind[_EntryF32Ptr](sample_weights.unsafe_ptr())
    var cw_p = rebind[_EntryF32Ptr](class_weights.unsafe_ptr())
    var rw_p = rebind[_EntryF32Ptr](row_weights.unsafe_ptr())
    var bad_p = rebind[_EntryIntPtr](bad.unsafe_ptr())

    def weight_rows(unit: Int) {imm chunk, imm n_rows, imm y_p, imm has_sample, imm sw_p, imm has_class, imm cw_p, imm rw_p, imm bad_p}:
        bad_p[unsafe_offset=unit] = _entry_row_weights_range(
            min(n_rows, unit * chunk), min(n_rows, (unit + 1) * chunk), y_p,
            has_sample, sw_p, has_class, cw_p, rw_p,
        )

    host_parallelize(weight_rows, units)
    for u in range(len(bad)):  # driver-loop: over the tasks, the first refusal in row order
        if bad[u] >= 0:
            raise Error("sample_weight at row " + String(bad[u]) + " is negative")
    _ = len(y)
    _ = len(sample_weights)
    _ = len(class_weights)
    _ = len(bad)
    return row_weights^


# ===========================================================================
# THE PREDICT WALKS (`gbdt_predict_binding`, `gbdt_predict_multi_binding`)
# ===========================================================================


def gbdt_host_predict_into(
    var m: _HostModelArrays,
    x_address: Int,
    n_rows: Int,
    n_features: Int,
    n_trees: Int,
    op: MutPointer[Float32, MutUntrackedOrigin],
) raises:
    """RAW approxes of a one-dimensional model, `n_rows` float32 to `op`."""
    var x = read_f32(x_address, n_rows * n_features)
    var out = List[Float32](length=n_rows, fill=Float32(0.0))
    var node_left = m.node_left.copy()
    var node_right = m.node_right.copy()
    if len(node_left) == 0:
        node_left.append(Int32(0))
        node_right.append(Int32(0))
    var non_symmetric = m.non_symmetric
    var split_feature = m.split_feature.copy()
    var split_bin = m.split_bin.copy()
    var split_take_bin = m.split_take_bin.copy()
    if len(split_feature) == 0:
        split_feature.append(Int32(0))
        split_bin.append(Int32(0))
        split_take_bin.append(Int32(0))
    var borders = m.borders.copy()
    if len(borders) == 0:
        borders.append(Float32(0.0))
    var leaves = m.leaves.copy()
    if len(leaves) == 0:
        leaves.append(Float32(0.0))
    gbdt_host_predict(
        x, n_rows, n_features,
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.border_offsets.unsafe_ptr()),
        rebind[MutPointer[Float32, MutUntrackedOrigin]](borders.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.fold_counts.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.one_hot.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.nan_treatment.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.tree_offsets.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](split_feature.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](split_bin.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](split_take_bin.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](node_left.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](node_right.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.leaf_offsets.unsafe_ptr()),
        rebind[MutPointer[Float32, MutUntrackedOrigin]](leaves.unsafe_ptr()),
        n_trees, 1, non_symmetric, len(m.split_feature), len(m.leaves), m.bias,
        m.bias_rest, out,
    )
    # KEEP-ALIVE. Every pointer above is an untracked `unsafe_ptr()`, which
    # is not a use of its list, and Mojo frees a value at its LAST USE: the
    # last use of `m` was the `m.bias` argument and of each local copy its
    # `unsafe_ptr()`, so all of them were freed before the walk ran and
    # `gbdt_host_predict` read the allocator's free-list word through
    # `tree_offsets_p[0]`, refusing every fixture on all seven runners of
    # gate run 34889886781 ("tree_offsets must start at 0 and end at
    # n_splits"). `_parse_model` makes that check true by construction
    # (one `split` per level, `cur_splits == cur_depth` enforced per tree),
    # so only a dangling read could fail it. A use after the call keeps
    # every list alive until the walk has returned.
    _ = split_feature^
    _ = split_bin^
    _ = split_take_bin^
    _ = node_left^
    _ = node_right^
    _ = borders^
    _ = leaves^
    _ = x^
    _ = m^
    _entry_copy_f32(out, n_rows, op)


def gbdt_host_text_has_ctr(text: String) -> Bool:
    """A model text with CTR records (`ctr_columns`, `ctr_table` or
    `tensor_ctr_registry`): its columns are expanded from the raw input
    before the walk (`gbdt_host_predict_ctr_into`)."""
    var names: List[String] = ["ctr_columns", "ctr_table", "tensor_ctr_registry"]
    for i in range(3):  # small-loop(names): the three fixed record names
        if ("\n" + names[i] + " ") in text or text.startswith(names[i] + " "):
            return True
    return False


def gbdt_host_model_dim(text: String) raises -> Int:
    """The model's approx dimension, a CTR model's included."""
    if gbdt_host_text_has_ctr(text):
        var a = host_archive_gbdt_text(text)
        return a.metadata["dim"]
    return _parse_model(text).dim


def gbdt_host_predict_ctr_into(
    a: HostArchiveGBDT,
    x_address: Int,
    n_rows: Int,
    mode: Int,
    op: MutPointer[Float32, MutUntrackedOrigin],
) raises -> Int:
    """Predict for a model with CTR columns on the host (lane gbdt-units-6,
    2026-11-23). `a` is the model's text read by `host_archive_gbdt_text`,
    once a predict call, by the caller, which asks the model's dimension of
    it first (lane w1170b: the whole text was read twice a call, there and
    here).
    Every step is the device's own body, no restatement:
    the product text reader (`load_model_text` through
    `host_archive_gbdt_text`, the flat host layout), the raw-to-model column
    expansion (`gbdt_host_expand_ctr`: `expand_raw_columns` /
    `expand_tensor_ctr_columns` / the combination columns, the functions
    `predict_floats` calls before it quantizes), then the quantize, walk and
    leaf sum of `gbdt_host_predict` (parallel over rows). `x_address` holds
    the RAW input, column-major, `n_rows * n_input_features` (the model's
    `n_input_features`). Mode 0 RAW (`dim` columns), 1 SOFTMAX (`dim + 1`),
    2 SIGMOID (`dim`), row-major to `op`; returns the model's dim."""
    if n_rows <= 0:
        raise Error("gbdt_predict: n_rows must be positive")
    var n_input = a.metadata["n_input_features"]
    var n_cols = a.metadata["n_features"]
    var n_trees = a.metadata["n_trees"]
    var dim = a.metadata["dim"]
    var n_splits = a.metadata["n_splits"]
    var n_leaf_values = a.metadata["n_leaf_values"]
    var x_raw = read_f32(x_address, n_rows * n_input)
    var ctr_ints = a.integers["ctr_ints"].copy()
    var ctr_floats = a.floats["ctr_floats"].copy()
    var tensor_ints = a.integers["tensor_ints"].copy()
    var tensor_floats = a.floats["tensor_floats"].copy()
    var counts = a.integers["ctr_counts"].copy()
    var border_offsets = a.integers["border_offsets"].copy()
    var borders = a.floats["borders"].copy()
    var one_hot = a.integers["one_hot"].copy()
    var fold_counts = a.integers["fold_counts"].copy()
    var nan_treatment = a.integers["nan_treatment"].copy()
    var tree_offsets = a.integers["tree_offsets"].copy()
    var leaf_offsets = a.integers["leaf_offsets"].copy()
    var split_feature = a.integers["split_feature"].copy()
    var split_bin = a.integers["split_bin"].copy()
    var split_take_bin = a.integers["split_take_bin"].copy()
    var node_left = a.integers["node_left"].copy()
    var node_right = a.integers["node_right"].copy()
    var leaves = a.floats["leaves"].copy()
    # `ctr_ints` carries the combination section after the simple tables'
    # fields; `gbdt_host_expand_ctr` reads its length (the archive's
    # `n_ctr_ints`), so the placeholder word of an empty list is dropped
    ctr_ints.resize(a.metadata["n_ctr_ints"], Int32(0))
    ctr_floats.resize(a.metadata["n_ctr_floats"], Float32(0))
    tensor_ints.resize(a.metadata["n_tensor_ints"], Int32(0))
    tensor_floats.resize(a.metadata["n_tensor_floats"], Float32(0))
    counts.resize(a.metadata["n_ctr_counts"], Int32(0))
    var x = gbdt_host_expand_ctr(
        x_raw, n_rows, n_cols, ctr_ints, ctr_floats,
        a.metadata["n_ctr_tables"], tensor_ints, tensor_floats,
        a.metadata["n_tensor_tables"], counts, border_offsets, borders,
        one_hot,
    )
    if len(x) != n_rows * n_cols:
        raise Error("gbdt_predict: the CTR expansion wrote " + String(len(x)) + " values")
    var out = List[Float32](length=n_rows * dim, fill=Float32(0.0))
    gbdt_host_predict(
        x, n_rows, n_cols,
        rebind[MutPointer[Int32, MutUntrackedOrigin]](border_offsets.unsafe_ptr()),
        rebind[MutPointer[Float32, MutUntrackedOrigin]](borders.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](fold_counts.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](one_hot.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](nan_treatment.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](tree_offsets.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](split_feature.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](split_bin.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](split_take_bin.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](node_left.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](node_right.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](leaf_offsets.unsafe_ptr()),
        rebind[MutPointer[Float32, MutUntrackedOrigin]](leaves.unsafe_ptr()),
        n_trees, dim, a.non_symmetric, n_splits, n_leaf_values, a.bias,
        a.bias_rest, out,
    )
    # KEEP-ALIVE past the walk: the pointers above are untracked
    _ = border_offsets^
    _ = borders^
    _ = fold_counts^
    _ = one_hot^
    _ = nan_treatment^
    _ = tree_offsets^
    _ = split_feature^
    _ = split_bin^
    _ = split_take_bin^
    _ = node_left^
    _ = node_right^
    _ = leaf_offsets^
    _ = leaves^
    _ = x^
    _ = x_raw^
    _ = ctr_ints^
    _ = ctr_floats^
    _ = tensor_ints^
    _ = tensor_floats^
    _ = counts^
    if mode == 0:
        _entry_copy_f32(out, n_rows * dim, op)
    elif mode == 1:
        _entry_softmax(out, n_rows, dim, op)
    elif mode == 2:
        _entry_sigmoid(out, n_rows * dim, op)
    else:
        raise Error("gbdt_predict_multi: unknown mode " + String(mode))
    return dim


def gbdt_host_predict_multi_into(
    var m: _HostModelArrays,
    x_address: Int,
    n_rows: Int,
    n_features: Int,
    n_trees: Int,
    dim: Int,
    mode: Int,
    op: MutPointer[Float32, MutUntrackedOrigin],
    capture: Int = 0,
    n_stages: Int = 0,
    start: Int = 0,
) raises:
    """`start` (lane w1072): the rows' own starting scores (gbdt/gbdt_host_predict.mojo `gbdt_host_predict`), 0 none.
    Mode 0 RAW (`dim` columns), 1 SOFTMAX (`dim + 1`), 2 SIGMOID (`dim`), 4 EXP (`dim`; lane w520-s4a),
    row-major to `op`; with `capture` (lane w520-s4a, gbdt/gbdt_host_predict.mojo `_walk_rows`) the link over the
    n_rows x n_stages captured rows, `op` rows x (n_stages x width)."""
    var x = read_f32(x_address, n_rows * n_features)
    var rows_out = n_rows * (n_stages if capture != 0 else 1)  # the captured rows: row x stage (lane w520-s4a)
    var out = List[Float32](length=rows_out * dim, fill=Float32(0.0))
    var node_left = m.node_left.copy()
    var node_right = m.node_right.copy()
    if len(node_left) == 0:
        node_left.append(Int32(0))
        node_right.append(Int32(0))
    var split_feature = m.split_feature.copy()
    var split_bin = m.split_bin.copy()
    var split_take_bin = m.split_take_bin.copy()
    if len(split_feature) == 0:
        split_feature.append(Int32(0))
        split_bin.append(Int32(0))
        split_take_bin.append(Int32(0))
    var borders = m.borders.copy()
    if len(borders) == 0:
        borders.append(Float32(0.0))
    var leaves = m.leaves.copy()
    if len(leaves) == 0:
        leaves.append(Float32(0.0))
    gbdt_host_predict(
        x, n_rows, n_features,
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.border_offsets.unsafe_ptr()),
        rebind[MutPointer[Float32, MutUntrackedOrigin]](borders.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.fold_counts.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.one_hot.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.nan_treatment.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.tree_offsets.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](split_feature.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](split_bin.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](split_take_bin.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](node_left.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](node_right.unsafe_ptr()),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](m.leaf_offsets.unsafe_ptr()),
        rebind[MutPointer[Float32, MutUntrackedOrigin]](leaves.unsafe_ptr()),
        n_trees, dim, m.non_symmetric, len(m.split_feature), len(m.leaves), m.bias,
        m.bias_rest, out, row_major=False, capture=capture, n_stages=n_stages, start=start,
    )
    # KEEP-ALIVE past the walk (see `gbdt_predict_binding`)
    _ = split_feature^
    _ = split_bin^
    _ = split_take_bin^
    _ = node_left^
    _ = node_right^
    _ = borders^
    _ = leaves^
    _ = x^
    _ = m^
    if mode == 0:
        _entry_copy_f32(out, rows_out * dim, op)
    elif mode == 1:
        _entry_softmax(out, rows_out, dim, op)
    elif mode == 4:
        _entry_exp(out, rows_out * dim, op)
    elif mode >= 5 and mode <= 9:
        _entry_sk_link(mode, out, rows_out, dim, op)  # the scikit-learn classes' device links' twins (lane w520-s4a)
    elif mode == 3 or (mode >= 12 and mode <= 15):
        _entry_booster_link(mode, out, rows_out, dim, op)  # GradientBoosting's class and log probability (lane w1057)
    elif mode == 10:
        _entry_twice_link[False](out, rows_out, op)  # (audit w1049a) the exponential loss's two links
    elif mode == 11:
        _entry_twice_link[True](out, rows_out, op)
    else:
        _entry_sigmoid(out, rows_out * dim, op)


def gbdt_host_booster_link_into(mode: Int, margins: List[Float32], rows: Int, dim: Int,
                                op: MutPointer[Float32, MutUntrackedOrigin]) raises:
    """The links of GradientBoosting's `prediction_type` over raw margins already walked (rows x dim, row-major): 4 the
    exponential, 8 a binary row's log pair, 3 and 12 to 15 `_entry_booster_link`. For a model with CTR columns, whose
    walk is `gbdt_host_predict_ctr_into`."""
    if mode == 4:
        _entry_exp(margins, rows * dim, op)
    elif mode == 8:
        _entry_sk_link(mode, margins, rows, dim, op)
    else:
        _entry_booster_link(mode, margins, rows, dim, op)


def _entry_booster_link(mode: Int, margins: List[Float32], rows: Int, dim: Int, op: _EntryF32Ptr) raises:
    """The host twins of `class_value_link_kernel` (12 binary, 13 a MultiClass row with its pinned class last, 14 a
    MultiClassOneVsAll row), `log_sigmoid_link_kernel` (15) and `log_pinned_link_kernel` (3: the log of a MultiClass
    row's probabilities, its pinned class last), gbdt/models/kernel/resident_link.mojo (lane w1057): the class is the
    first largest of the float32 probabilities the softmax and sigmoid links write. The rows in contiguous ranges
    across the tasks."""
    var binary = mode == 12
    var logs = mode == 15 or mode == 3
    var w = dim + 1 if mode == 13 or mode == 3 else dim
    var probs = List[Float32](length=1 if binary else max(rows * w, 1), fill=Float32(0))
    if mode == 13 or mode == 3:
        _entry_softmax(margins, rows, dim, rebind[_EntryF32Ptr](probs.unsafe_ptr()))
    elif not binary:
        _entry_sigmoid(margins, rows * dim, rebind[_EntryF32Ptr](probs.unsafe_ptr()))
    if binary:
        _entry_booster_rows[_BOOSTER_BINARY](margins, probs, rows, w, op)
    elif logs:
        _entry_booster_rows[_BOOSTER_LOGS](margins, probs, rows, w, op)
    else:
        _entry_booster_rows[_BOOSTER_CLASS](margins, probs, rows, w, op)


comptime _BOOSTER_BINARY = 0
comptime _BOOSTER_LOGS = 1
comptime _BOOSTER_CLASS = 2


def _entry_booster_rows[form: Int](
    margins: List[Float32], probs: List[Float32], rows: Int, w: Int, op: _EntryF32Ptr,
):
    """`_entry_booster_link`'s pass over the rows, its form chosen at compile time: nothing in the row loop reads the
    mode. `probs`: `w` probabilities a row (unread by the binary form)."""
    var pp = Pointer(to=probs)
    var mp = Pointer(to=margins)
    var answer = StepWords[DType.float32](op)
    var units = _entry_units(rows, 16 * rows * w)
    var chunk = host_predict_chunk(rows, units)

    def finish(unit: Int) {imm chunk, imm rows, imm w, imm mp, imm pp, imm answer}:
        for r in range(unit * chunk, min(rows, (unit + 1) * chunk)):
            comptime if form == _BOOSTER_BINARY:
                answer.store(r, binary_class_value(mp[][r]))
            elif form == _BOOSTER_LOGS:
                for k in range(w):
                    answer.store(r * w + k, identical_log(pp[][r * w + k]))
            else:
                var best = 0
                var best_value = pp[][r * w]
                for k in range(1, w):
                    if pp[][r * w + k] > best_value:
                        best = k
                        best_value = pp[][r * w + k]
                answer.store(r, Float32(best))

    host_parallelize(finish, units)
    _ = len(probs)
    _ = len(margins)


def _entry_twice_link[pair: Bool](margins: List[Float32], count: Int, op: _EntryF32Ptr):
    """(audit w1049a) `twice_link_kernel`'s host twin (gbdt/models/kernel/resident_link.mojo): twice each binary raw
    score, or with `pair` the log pair of it, the rows in contiguous ranges across the tasks."""
    var units = _entry_units(count, 16 * count)
    var chunk = host_predict_chunk(count, units)
    var mp = Pointer(to=margins)

    def rows(unit: Int) {imm chunk, imm count, imm mp, imm op}:
        for i in range(unit * chunk, min(count, (unit + 1) * chunk)):
            var margin = twice_margin(mp[][i])
            comptime if pair:
                var lo = Float32(0)
                var hi = Float32(0)
                log_pair_values(margin, lo, hi)
                op[unsafe_offset=2 * i] = lo
                op[unsafe_offset=2 * i + 1] = hi
            else:
                op[unsafe_offset=i] = margin

    host_parallelize(rows, units)


def _entry_exp(margins: List[Float32], count: Int, op: _EntryF32Ptr):
    """The exponential link per element (lane w520-s4a: gbdt/models/exp_link_body.mojo `exp_link_value`, the device
    `exp_link_kernel`'s body), the elements in contiguous ranges across the tasks."""
    var units = _entry_units(count, 64 * count)
    var chunk = host_predict_chunk(count, units)
    var margins_p = rebind[_EntryF32Ptr](margins.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm count, imm margins_p, imm op}:
        for i in range(unit * chunk, min(count, (unit + 1) * chunk)):
            op[unsafe_offset=i] = exp_link_value(margins_p[unsafe_offset=i])

    host_parallelize(rows, units)
    _ = len(margins)


# ===========================================================================
# THE LINKS (`gbdt_sigmoid_pair_binding`,
# `gbdt_binary_prediction_binding`)
# ===========================================================================


# TOMBSTONE: gbdt_sigmoid (dead native entry: no live caller) deleted 2026-10-26 by 7c1201602; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/gbdt_sigmoid.patch


def gbdt_host_sigmoid_pair_into(rp: MutPointer[Float64, MutUntrackedOrigin], op: MutPointer[Float64, MutUntrackedOrigin], count: Int):
    """`out[2 * i] = 1 - p`, `out[2 * i + 1] = p`. One element a unit, in contiguous ranges across the tasks."""
    var units = _entry_units(count, 64 * count)
    var chunk = host_predict_chunk(count, units)

    def pairs(unit: Int) {imm chunk, imm count, imm rp, imm op}:
        _sigmoid_pair_range(rp, op, unit * chunk, min(count, (unit + 1) * chunk))

    host_parallelize(pairs, units)


def gbdt_host_binary_margins_check(rp: MutPointer[Float32, MutUntrackedOrigin], n: Int) raises:
    # `binary_prediction_device`'s own refusal (`gbdt/binary_prediction.mojo`):
    # one refusal for any non-finite margin, so the elements are tested in
    # contiguous ranges across the tasks, one flag a task
    var units = _entry_units(n, n)
    var chunk = host_predict_chunk(n, units)
    var bad = List[Int](length=max(units, 1), fill=0)
    var bad_p = rebind[_EntryIntPtr](bad.unsafe_ptr())

    def scan(unit: Int) {imm chunk, imm n, imm rp, imm bad_p}:
        var found = 0
        for i in range(unit * chunk, min(n, (unit + 1) * chunk)):
            if not isfinite(rp.unsafe_load(i)):
                found = 1
        bad_p[unsafe_offset=unit] = found

    host_parallelize(scan, units)
    for u in range(len(bad)):  # driver-loop: over the tasks' flags
        if bad[u] != 0:
            raise Error("binary prediction: finite Float32 margins required")


def gbdt_host_binary_prediction_into[probabilities: Bool, dtype: DType](
    rp: MutPointer[Float32, MutUntrackedOrigin],
    op: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    n: Int,
):
    """`binary_prediction_kernel` per element: the probability pair or the
    class code. One element a unit, in contiguous ranges across the tasks."""
    var units = _entry_units(n, 16 * n)
    var chunk = host_predict_chunk(n, units)

    def elements(unit: Int) {imm chunk, imm n, imm rp, imm op}:
        _binary_prediction_range[probabilities, dtype](
            rp, op, unit * chunk, min(n, (unit + 1) * chunk)
        )

    host_parallelize(elements, units)


def _entry_class_softmax[logged: Bool](mp: _EntryF32Ptr, rows: Int, dim: Int, op: _EntryF32Ptr):
    """`_entry_sk_link`'s 5 (`logged`) and 6: `class_softmax_link_kernel[logged]` over the row-major scores at `mp`,
    the form chosen at compile time as the kernel's."""
    var soft_units = _entry_units(rows, 64 * rows * dim)
    var soft_chunk = host_predict_chunk(rows, soft_units)

    def soft(unit: Int) {imm soft_chunk, imm rows, imm dim, imm mp, imm op}:
        for r in range(unit * soft_chunk, min(rows, (unit + 1) * soft_chunk)):
            var peak = sf64_from_f32(mp[unsafe_offset=r * dim])
            for k in range(1, dim):
                peak = class_score_peak(peak, mp[unsafe_offset=r * dim + k])
            var total = SF64_ZERO
            for k in range(dim):
                total = sf64_add(total, class_score_term(mp[unsafe_offset=r * dim + k], peak))
            for k in range(dim):
                var p = class_probability(mp[unsafe_offset=r * dim + k], peak, total)
                comptime if logged:
                    op[unsafe_offset=r * dim + k] = identical_log(p)
                else:
                    op[unsafe_offset=r * dim + k] = p

    host_parallelize(soft, soft_units)


def _entry_sk_link(mode: Int, margins: List[Float32], rows: Int, dim: Int, op: _EntryF32Ptr) raises:
    """The host twins of the scikit-learn classes' device links (gbdt/models/kernel/resident_link.mojo, lane
    w520-s4a). (lane w1067) Those of a classifier of three classes or more read `margins` as one score column a class
    (row-major, `dim` a row), none held at 0: 5 the log (`identical_log`) of each class's probability and 6 the
    probability itself, the softmax over the row's `dim` scores (`class_softmax_link_kernel`'s statements through
    gbdt/models/exp_link_body.mojo's three bodies), `dim` wide; 7 the row's int32 code, the class of its largest raw
    score, the first of equals (`class_codes_link_kernel`'s compare), in the 4-byte words. 8 a binary row's log pair
    (gbdt/models/exp_link_body.mojo `log_pair_values`), 9 apply's leaf numbers in the 8-byte words, one a (row, tree)
    (`apply_link_kernel`). The rows in contiguous ranges across the tasks. (Before lane w1067: 5 and 7 over the
    softmax with the last class's fixed 0, `dim + 1` wide, a second pass over a list of the probabilities; 6 the raw
    scores with that 0 appended, each less the starting scores' centre.)"""
    var mp = rebind[_EntryF32Ptr](margins.unsafe_ptr())
    if mode == 5 or mode == 6:
        if mode == 5:
            _entry_class_softmax[True](mp, rows, dim, op)
        else:
            _entry_class_softmax[False](mp, rows, dim, op)
        _ = len(margins)
        return
    var units = _entry_units(rows, 4 * rows * (dim + 1))
    var chunk = host_predict_chunk(rows, units)
    var coded = mode == 7
    var applied = mode == 9

    def rows_task(unit: Int) {imm chunk, imm rows, imm dim, imm mp, imm op, imm coded, imm applied}:
        for r in range(unit * chunk, min(rows, (unit + 1) * chunk)):
            if applied:
                # apply (9): each (row, tree) virtual row's node widened, one float64 word (`apply_link_kernel`)
                # (lane w520-s4b) the same binary64 words as the kernel's `sf64_from_f32`, the one widening form
                op.unsafe_bitcast[UInt64]()[unsafe_offset=r] = sf64_from_f32(mp[unsafe_offset=r])
            elif coded:
                var best = 0
                var best_score = mp[unsafe_offset=r * dim]
                for k in range(1, dim):
                    var score = mp[unsafe_offset=r * dim + k]
                    if score > best_score:
                        best = k
                        best_score = score
                op.unsafe_bitcast[Int32]()[unsafe_offset=r] = Int32(best)
            else:
                var lo = Float32(0)
                var hi = Float32(0)
                log_pair_values(mp[unsafe_offset=r], lo, hi)
                op[unsafe_offset=2 * r] = lo
                op[unsafe_offset=2 * r + 1] = hi

    host_parallelize(rows_task, units)
    _ = len(margins)
