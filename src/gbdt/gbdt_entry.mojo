# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The dispatch and publication of a gbdt image's native entry (lane
calltable-gbdt-forest-dart, 2026-11-11; ABI in gbdt/fit_request.mojo, table
in core/gbdt_entry_table.mojo).

Both gbdt bindings define a `GbdtImage` (their fit, row-major capability and
model dimension, which differ between the GPU and the host binding) and an
`abi("C")` entry that calls `gbdt_entry_dispatch` with it, then publish that
entry at module init with `gbdt_entry_publish`. No Python object crosses.
Publication is a small metadata operation with no independent numerical
work to split.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from std.memory import bitcast
from core.host_column import HOST_COLUMN
from gbdt.gb_oob_host import gb_oob_curve_host  # (lane w520-s4a) XG_GB_OOB, the host column
from gbdt.start_link_host import gb_start_link_host  # (lane w1072) XG_START_LINK, the host column
from gbdt.start_link_device import gb_start_link_device  # (lane w1072) XG_START_LINK, a GPU image
from gbdt.weight_sum_device import gb_weight_sum_device  # (audit w1090da) XG_WEIGHT_SUM, a GPU image
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.entry_table import entry_op_plain, entry_op_gil_free
from core.native_descriptor_call import native_descriptor_report
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.shared_slot import SharedSlot
from xtrees.trees_entry_table import TreesEntryKey
from gbdt.gbdt_entry_table import gbdt_table_publish, gbdt_vendor_word
from gbdt.fit_request import (
    GbdtFitArgs, GbdtFitOutcome, GBDT_ENTRY_ABI, XG_OP_COUNT, XG_CAPS, XG_NUMERIC_MODE, XG_FIT, XG_FIT_ROWMAJOR,
    XG_OUTCOME_SIZES, XG_OUTCOME_COPY, XG_OUTCOME_FREE, XG_MODEL_DIM, XG_CAP_ROW_MAJOR, gbdt_outcome_box,
    gbdt_outcome_sizes, gbdt_outcome_copy, gbdt_outcome_free, gbdt_string_at,
    XG_PREDICT, XG_PREDICT_MULTI, XG_BINARY, XG_SIGMOID_PAIR, XG_RESIDENT_PREPARE, XG_RESIDENT_PREDICT,
    XG_CAP_RESIDENT, XG_ORDERED_FIT, XG_FEATURE_FREQ_FIT, XG_IMPORTANCES, XG_CAP_SLOT_X, XG_CAP_FIT_SLOT_X,
    XG_SLOT_NAN, XG_SLOT_CATEGORY_FIT, XG_GB_OOB, XG_START_LINK, XG_RESIDENT_OOB,
    XG_WEIGHT_SUM,
)


trait GbdtImage:
    @staticmethod
    def fit(row_major: Bool, args: GbdtFitArgs) raises -> GbdtFitOutcome:
        ...

    @staticmethod
    def row_major() -> Bool:
        ...

    @staticmethod
    def model_dim(text: String) raises -> Int:
        ...

    # The predict operations (lane dw-trees-boost, 2026-11-21). Addresses are
    # the caller's buffers as plain words. No method touches the GIL (lane
    # fx-gil, 2026-11-21): the image's entry releases it around the whole
    # operation for a caller that holds it (`gbdt_entry_releases`), and a
    # member's worker, which holds none, runs the same methods.
    @staticmethod
    def predict(text: String, x: Int, n_rows: Int, dst: Int) raises -> Int:
        ...

    # `start` (lane w1072), here and in `resident_predict`: 0, or the rows' own
    # starting scores (fit_request.mojo XG_PREDICT_MULTI).
    @staticmethod
    def predict_multi(text: String, x: Int, n_rows: Int, dst: Int, mode: Int, start: Int) raises -> Int:
        ...

    @staticmethod
    def binary(probabilities: Bool, raw: Int, dst: Int, n: Int) raises -> Int:
        ...

    @staticmethod
    def sigmoid_pair(raw: Int, dst: Int, n: Int) raises -> Int:
        ...

    @staticmethod
    def resident() -> Bool:
        ...

    @staticmethod
    def resident_prepare(text: String) raises -> Int:
        ...

    @staticmethod
    def resident_predict(handle: Int, x: Int, n_rows: Int, dst: Int, mode: Int, row_major: Bool,
                         start: Int) raises -> Int:
        ...

    # GradientBoosting's out-of-bag curve of a prepared model over its fit's
    # rows (XG_RESIDENT_OOB; its words there). An image with the resident
    # model only; every other image scores the staged words (XG_GB_OOB).
    @staticmethod
    def resident_oob(handle: Int, x: Int, y: Int, weights: Int, start: Int, n_rows: Int, n_stages: Int,
                     class_stages: Bool, seed: Int, loss: Int, subsample: Float32, alpha: UInt64, dst: Int) raises -> Int:
        ...

    # The OrderedRMSE and two-level FeatureFreq fits: the model text.
    @staticmethod
    def ordered_fit(x: Int, y: Int, weights: Int, permutation: Int, n_rows: Int, n_features: Int, n_weights: Int,
                    n_permutation: Int, n_estimators: Int, max_depth: Int, border_count: Int,
                    learning_rate: Float32, l2_leaf_reg: Float32) raises -> String:
        ...

    @staticmethod
    def feature_freq_fit(x: Int, y: Int, weights: Int, sources: Int, n_rows: Int, n_features: Int, n_weights: Int,
                         n_sources: Int, learning_rate: Float32, l2_leaf_reg: Float32,
                         random_seed: Int) raises -> String:
        ...

    # `feature_importances_` of a model fitted on the given rows (lane
    # mf-imp6): n_input float32 to `dst`; returns n_input. The host image
    # runs gbdt/gbdt_importance.mojo, a GPU image gbdt/gpu_importance.mojo.
    # `pairs` (0: not asked): the leaves' exact row weights with their scale
    # (XG_IMPORTANCES' note), room for `n_leaves` leaves.
    @staticmethod
    def importances(text: String, x: Int, n_rows: Int, n_input: Int, row_major: Bool, weights: Int,
                    n_weights: Int, dst: Int, pairs: Int, n_leaves: Int) raises -> Int:
        ...

    # The first NaN word of the first `count` words of the fold slot that the
    # negative `x_word` names, or -1 (XG_SLOT_NAN, lane vdf2-tail2: the gbdt
    # member's nan_mode='Forbidden' refusal over a fold that has no host
    # words). An image without XG_CAP_FIT_SLOT_X is never asked and refuses.
    @staticmethod
    def slot_nan(x_word: Int, count: Int) raises -> Int:
        ...

    # The category map of a cat_features fit over the ROW-MAJOR fold slot the
    # negative `x_word` names (XG_SLOT_CATEGORY_FIT, lane vdf2-gbdtcat2): the
    # `n_cat` ascending feature indices at `columns` (Int words), their dense
    # codes written over the slot, the stored map's words to `dst` (at most
    # `capacity`); returns the words written. Only an image with
    # XG_CAP_FIT_SLOT_X is asked; every other image refuses.
    @staticmethod
    def slot_category_fit(x_word: Int, n_rows: Int, n_cols: Int, columns: Int, n_cat: Int, dst: Int,
                          capacity: Int) raises -> Int:
        ...


def _addr(aa: Int, k: Int) -> Int:
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[unsafe_offset=k]


def _fit_args(aa: Int, na: Int, pp: Int, np: Int, ff: Int) raises -> GbdtFitArgs:
    """The request spans as `GbdtFitArgs`: six addresses, the flag bytes
    (one per parameter, or 0 for none), then (address, bytes) per string;
    the int/float views."""
    if na < 7 or (na - 7) % 2 != 0:
        raise Error("gbdt_fit: the request needs six addresses, the flags and (address, bytes) per string")
    var strs = List[String]()
    var k = 7
    while k < na:  # driver-loop: over the four to eight option strings
        strs.append(gbdt_string_at(_addr(aa, k), _addr(aa, k + 1)))
        k += 2
    var ints = List[Int](capacity=np)
    var floats = List[Float64](capacity=np)
    var bad = List[UInt8](length=np, fill=0)
    var ip = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
    var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
    var flags = _addr(aa, 6)
    for i in range(np):  # small-loop(the fit's parameter slots): request words, not row data
        ints.append(ip[unsafe_offset=i])
        floats.append(fp[unsafe_offset=i])
        if flags:
            bad[i] = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=flags)[unsafe_offset=i]
    return GbdtFitArgs(_addr(aa, 0), _addr(aa, 1), _addr(aa, 2), _addr(aa, 3), _addr(aa, 4), _addr(aa, 5),
                       ints^, floats^, bad^, strs^)


def _int(pp: Int, k: Int) -> Int:
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[unsafe_offset=k]


def _spans(what: StaticString, na: Int, need_a: Int, np: Int, need_p: Int) raises:
    if na != need_a or np != need_p:
        raise Error(String(what) + ": needs " + String(need_a) + " addresses and " + String(need_p)
                    + " parameters, got " + String(na) + " and " + String(np))


def _run_predict[I: GbdtImage](op: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Int:
    """The predict operations: the request words read, the image's method."""
    if op == XG_PREDICT:
        _spans("gbdt_predict", na, 3, np, 2)
        return I.predict(gbdt_string_at(_addr(aa, 0), _int(pp, 0)), _addr(aa, 1), _int(pp, 1), _addr(aa, 2))
    if op == XG_PREDICT_MULTI:
        _spans("gbdt_predict_multi", na, 4, np, 3)
        return I.predict_multi(gbdt_string_at(_addr(aa, 0), _int(pp, 0)), _addr(aa, 1), _int(pp, 1), _addr(aa, 2),
                               _int(pp, 2), _addr(aa, 3))
    if op == XG_BINARY:
        _spans("binary prediction", na, 2, np, 2)
        return I.binary(_int(pp, 1) != 0, _addr(aa, 0), _addr(aa, 1), _int(pp, 0))
    if op == XG_SIGMOID_PAIR:
        _spans("gbdt_sigmoid_pair", na, 2, np, 1)
        return I.sigmoid_pair(_addr(aa, 0), _addr(aa, 1), _int(pp, 0))
    if op == XG_RESIDENT_PREPARE:
        _spans("gbdt_resident_prepare", na, 1, np, 1)
        return I.resident_prepare(gbdt_string_at(_addr(aa, 0), _int(pp, 0)))
    _spans("gbdt_resident_predict", na, 3, np, 4)
    return I.resident_predict(_int(pp, 0), _addr(aa, 0), _int(pp, 1), _addr(aa, 1), _int(pp, 2), _int(pp, 3) != 0,
                              _addr(aa, 2))


def _float(ff: Int, k: Int) -> Float64:
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)[unsafe_offset=k]


def _text_outcome(var text: String) -> Int:
    """A text-only fit's outcome handle (read and freed as XG_FIT's)."""
    return gbdt_outcome_box(GbdtFitOutcome(text^, 0, False, List[Float64](), List[Float64]()))


def _run_text_fit[I: GbdtImage](op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int) raises -> Int:
    """The OrderedRMSE and FeatureFreq fits: the request words read, the
    image's method, the model text boxed as an outcome."""
    if op == XG_ORDERED_FIT:
        _spans("ordered RMSE fit", na, 4, np, 9)
        return _text_outcome(I.ordered_fit(_addr(aa, 0), _addr(aa, 1), _addr(aa, 2), _addr(aa, 3), _int(pp, 0),
            _int(pp, 1), _int(pp, 2), _int(pp, 3), _int(pp, 4), _int(pp, 5), _int(pp, 6),
            Float32(_float(ff, 7)), Float32(_float(ff, 8))))
    _spans("two-level FeatureFreq fit", na, 4, np, 7)
    return _text_outcome(I.feature_freq_fit(_addr(aa, 0), _addr(aa, 1), _addr(aa, 2), _addr(aa, 3), _int(pp, 0),
        _int(pp, 1), _int(pp, 2), _int(pp, 3), Float32(_float(ff, 4)), Float32(_float(ff, 5)), _int(pp, 6)))


def _run[I: GbdtImage](op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int) raises -> Int:
    if op == XG_CAPS:
        # XG_CAP_SLOT_X (lane vdf-scope-trees2b): the resident predict
        # (gbdt/resident_model.mojo `_predict_device`) reads THE FOLD X WORD;
        # every image with the resident model has it.
        # XG_CAP_FIT_SLOT_X (lane vdf-scope-trees4): the row-major fit and the
        # importances read it too (the device quantizer, an image with both).
        return (XG_CAP_ROW_MAJOR if I.row_major() else 0) | (
            (XG_CAP_RESIDENT | XG_CAP_SLOT_X) if I.resident() else 0) | (
            XG_CAP_FIT_SLOT_X if (I.row_major() and I.resident()) else 0)
    if op >= XG_PREDICT and op <= XG_RESIDENT_PREDICT:
        return _run_predict[I](op, aa, na, pp, np)
    if op == XG_ORDERED_FIT or op == XG_FEATURE_FREQ_FIT:
        return _run_text_fit[I](op, aa, na, pp, np, ff)
    if op == XG_IMPORTANCES:
        _spans("gbdt feature importances", na, 5, np, 6)
        return I.importances(gbdt_string_at(_addr(aa, 0), _int(pp, 0)), _addr(aa, 1), _int(pp, 1), _int(pp, 2),
                             _int(pp, 3) != 0, _addr(aa, 2), _int(pp, 4), _addr(aa, 3), _addr(aa, 4), _int(pp, 5))
    if op == XG_SLOT_NAN:
        _spans("gbdt fold slot NaN scan", na, 1, np, 1)
        if _addr(aa, 0) >= 0:
            raise Error("gbdt fold slot NaN scan: the X word names no fold slot")
        return I.slot_nan(_addr(aa, 0), _int(pp, 0))
    if op == XG_SLOT_CATEGORY_FIT:
        _spans("gbdt fold slot category map", na, 3, np, 4)
        if _addr(aa, 0) >= 0:
            raise Error("gbdt fold slot category map: the X word names no fold slot")
        return I.slot_category_fit(_addr(aa, 0), _int(pp, 0), _int(pp, 1), _addr(aa, 1), _int(pp, 2),
                                   _addr(aa, 2), _int(pp, 3))
    if op == XG_GB_OOB:
        # (lane w520-s4a) GradientBoosting's out-of-bag curve on the host column; a GPU image's is XG_RESIDENT_OOB, the
        # same words (gbdt/gb_oob_body.mojo)
        comptime if HOST_COLUMN:
            _spans("gbdt out-of-bag curve", na, 4, np, 8)
            gb_oob_curve_host(_addr(aa, 0), _addr(aa, 1), _addr(aa, 2), _int(pp, 0), _int(pp, 1), _int(pp, 2),
                              UInt64(_int(pp, 3)), _int(pp, 4), bitcast[DType.float32](UInt32(_int(pp, 5))),
                              UInt64(_int(pp, 6)), _addr(aa, 3), _int(pp, 7))
            return _int(pp, 1) + 1
        else:
            raise Error("gbdt out-of-bag curve: a GPU image scores its resident model's stages (XG_RESIDENT_OOB)")
    if op == XG_RESIDENT_OOB:
        _spans("gbdt resident out-of-bag curve", na, 5, np, 8)
        return I.resident_oob(_int(pp, 0), _addr(aa, 0), _addr(aa, 1), _addr(aa, 2), _addr(aa, 4), _int(pp, 1),
                              _int(pp, 2), _int(pp, 3) != 0, _int(pp, 4), _int(pp, 5),
                              bitcast[DType.float32](UInt32(_int(pp, 6))), UInt64(_int(pp, 7)), _addr(aa, 3))
    if op == XG_START_LINK:
        # (lane w1072) the scores a boosting starts from an estimator's probabilities (gbdt/start_link_body.mojo): the
        # host column's rows in a host image, the device's in a GPU image
        _spans("gbdt starting scores", na, 2, np, 3)
        comptime if HOST_COLUMN:
            return gb_start_link_host(_addr(aa, 0), _addr(aa, 1), _int(pp, 0), _int(pp, 1), _int(pp, 2))
        else:
            return gb_start_link_device(_addr(aa, 0), _addr(aa, 1), _int(pp, 0), _int(pp, 1), _int(pp, 2))
    if op == XG_WEIGHT_SUM:
        _spans("gbdt weight sum", na, 2, np, 1)
        comptime if HOST_COLUMN:
            raise Error("gbdt weight sum: the host image reads host weights")
        else:
            return gb_weight_sum_device(_addr(aa, 0), _addr(aa, 1), _int(pp, 0))
    if op == XG_NUMERIC_MODE:
        return Int(GLOBAL_NUMERIC_MODE)
    if op == XG_FIT or op == XG_FIT_ROWMAJOR:
        var args = _fit_args(aa, na, pp, np, ff)
        return gbdt_outcome_box(I.fit(op == XG_FIT_ROWMAJOR, args))
    if op == XG_OUTCOME_SIZES:
        if na != 2:
            raise Error("gbdt outcome sizes: needs [outcome, out10]")
        gbdt_outcome_sizes(_addr(aa, 0), _addr(aa, 1))
        return 0
    if op == XG_OUTCOME_COPY:
        if na != 5:
            raise Error("gbdt outcome copy: needs [outcome, text, learn, test, notices]")
        gbdt_outcome_copy(_addr(aa, 0), _addr(aa, 1), _addr(aa, 2), _addr(aa, 3), _addr(aa, 4))
        return 0
    if op == XG_OUTCOME_FREE:
        if na != 1:
            raise Error("gbdt outcome free: needs [outcome]")
        gbdt_outcome_free(_addr(aa, 0))
        return 0
    if op == XG_MODEL_DIM:
        if na != 1 or np != 1:
            raise Error("gbdt_model_dim: needs [text] and [text bytes]")
        return I.model_dim(gbdt_string_at(_addr(aa, 0), MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[unsafe_offset=0]))
    raise Error("gbdt entry: unknown operation " + String(op))


def gbdt_entry_releases(operation: Int) -> Bool:
    """True for the operations an image's entry releases the GIL around when
    its caller holds it (the fits, the predicts and transforms, the resident
    prepare and predict): the ones that launch kernels or walk rows. The
    capability, tier, model-dimension and outcome reads are a few words and
    keep the GIL. False for an operation carrying `ENTRY_OP_GIL_FREE`: that
    caller holds no GIL to release."""
    if entry_op_gil_free(operation):
        return False
    return ((operation >= XG_PREDICT and operation <= XG_RESIDENT_PREDICT) or operation == XG_ORDERED_FIT
            or operation == XG_FEATURE_FREQ_FIT or operation == XG_FIT or operation == XG_FIT_ROWMAJOR
            or operation == XG_IMPORTANCES or operation == XG_SLOT_CATEGORY_FIT or operation == XG_GB_OOB
            or operation == XG_START_LINK or operation == XG_RESIDENT_OOB or operation == XG_WEIGHT_SUM)


def gbdt_entry_dispatch[I: GbdtImage](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    """The body of a gbdt image's `abi("C")` entry: span admission, the
    operation, the count to result, a refusal to sink."""
    try:
        # A member's worker sends ENTRY_OP_GIL_FREE with the operation
        # (core/entry_table.mojo); the image's entry has read it, this body
        # never touches the GIL either way.
        var op = entry_op_plain(operation)
        if op < 0 or op >= XG_OP_COUNT:
            raise Error("gbdt entry: unknown operation " + String(op))
        if na < 0 or np < 0 or np != nf or not result:
            raise Error("gbdt entry: invalid request spans")
        if (na > 0 and not aa) or (np > 0 and (not pp or not ff)):
            raise Error("gbdt entry: null request span")
        # THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): as forest_entry_dispatch; 0 in a host
        # binary
        var hold = DeviceWorkHold(device_work_entry())
        var value = _run[I](op, aa, na, pp, np, ff)
        hold.give()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct GbdtEntryOwner(Defaultable, Movable):
    """An image-lifetime publisher word."""

    var word: Int

    def __init__(out self):
        self.word = 1


def gbdt_entry_publish[owner_name: StaticString](vendor: StaticString, entry: NativeDescriptorCall) raises:
    """Publish an image's gbdt entry under (its tier, the vendor word of the
    string it exports as `gbdt_vendor`). A build with no vendor word
    ("none") publishes nothing; its callers refuse with the table's
    "provider is not published"."""
    var word = gbdt_vendor_word(vendor)
    if word < 0:
        return
    comptime OWNER = SharedSlot[GbdtEntryOwner, owner_name]
    var owner = OWNER.get_or_create_ptr()
    var key = TreesEntryKey(Int(GLOBAL_NUMERIC_MODE), word)
    var entries = List[NativeDescriptorCall]()
    entries.append(entry)
    gbdt_table_publish(key, Int(owner), [String(GBDT_ENTRY_ABI)], [XG_OP_COUNT], entries)
