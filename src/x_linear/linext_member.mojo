# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The LINEAR_EXT family as MEMBERS (core/member_abi.mojo; lane w550-a4, 2026-12-20): scikit-learn 1.9.1's
OrthogonalMatchingPursuit (kind 0), OrthogonalMatchingPursuitCV (1), MultiTaskElasticNet (2), MultiTaskLasso (3),
MultiTaskElasticNetCV (4), MultiTaskLassoCV (5), RANSACRegressor (6) and TheilSenRegressor (7), on the column the
route names.

One entry, `linext_member_v1[DEVICE]`, routed by the C library (x_linear/member_route_rows_linext.mojo): DEVICE False
runs the host column (x_linear/linext_host.mojo), True the device column (x_linear/linext_device.mojo) on the family's
process context; the fits are written once over the column (x_linear/linext_run.mojo). No Python.

MEMBER_OP_NEW parameters: the kind's words (x_linear/linext_words.mojo), the CV forms' list tails after them (an
l1_ratio list, then an alpha list, each as the schema packs a list: its count at its word and the float64 values
appended, or a negative count and one address word of lent float64 values).

Views: X dense host float32 n x d; y dense host float32 n x T (T = 1 for a vector; the multi-task kinds, OMP and RANSAC
take several targets, OMP CV and Theil-Sen one); sample weights (MultiTaskElasticNet / MultiTaskLasso and their CV
forms, RANSACRegressor) dense host float32 n x 1. MEMBER_SPLITS_GIVEN (the CV forms given a splitter or explicit
folds): `column_index` holds the core's int64 split rows (train address, train count, test address, test count). On a GPU
route a fit's X and y may be hand-off slots (MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT: `_handed_fits`).

FIT option word 0 (MEMBER_FIT_OPTIONS; MultiTaskElasticNet / MultiTaskLasso only, lane w659): warm_start. A fitted
state's coef_ starts the multi-task sweep (`mt_fit_on`'s start); an unfitted one starts from zero; a fitted state of
another (targets, features) shape is refused before anything changes.

The operations: FIT, PREDICT (X @ coef_.T + intercept_, n x T float32), OUTPUTS, EXPORT, IMPORT, CAPABILITIES, FREE.
score is the core's R^2 of predict (the schema's "r2_weighted"), as scikit-learn's RegressorMixin.score.

Fitted-state blocks (EXPORT / IMPORT), by index: 0 `MEMBER_BLOCK_COEF` float32 T x d; 1 `MEMBER_BLOCK_INTERCEPT`
float32 1 x T; 2 `MEMBER_BLOCK_SCALARS` float64 (the kind's, x_linear/linext_words.mojo); 3 `LX_BLOCK_ALPHAS` float32
L x G (CV forms); 4 `LX_BLOCK_MSE_PATH` float32 (L G) x F (multi-task CV forms); 5 `LX_BLOCK_INLIERS` float32 1 x n
(RANSAC); 6 `LX_BLOCK_N_ITER` float32 1 x T (OMP). An import needs the first three; the others are training records.

The fitted state is OWNED here, in a process-wide store of fixed chunks (core/member_store.mojo). Serial by nature
here: the store's bookkeeping; the fits and predictions are the column's."""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS
from std.memory import ArcPointer, unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_COEF, MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_GIL_FREE,
    MEMBER_GIL_DOOR, MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from core.abi.abi_calls import MEMBER_SPLITS_GIVEN
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_W_FIT
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import MemberLeft, member_call_at, member_left_keep
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_route
# lane w1090d: a fit's X and y in slots (`_handed_fits`)
from core.io.io_core import member_handoff_finite, member_word_view
# lane w1179: `RansacRows`, `_consensus`
from core.io.io_core import MemberHandoff, member_handoff_new, member_handoff_read, member_x_word
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_columns import member_handoff_rows
from core.device_route import DeviceRoute
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.member_admit_words import member_value_error_finite
from core.host_finite_scan import host_all_finite_f32
from core.member_history import history_asked  # lane w659: the FIT option word read (warm_start)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from checks.numerics import identical_mul64
from glm.linear_refusals import linear_index_bounds, linear_rows_bound
from x_linear.linext_words import (
    LX_KIND_OMP, LX_KIND_OMP_CV, LX_KIND_MTEN, LX_KIND_MTLASSO, LX_KIND_MTEN_CV, LX_KIND_MTLASSO_CV, LX_KIND_RANSAC,
    LX_KIND_THEILSEN, LX_KINDS, LX_MTCV_WORDS, LX_BLOCK_ALPHAS, LX_BLOCK_MSE_PATH, LX_BLOCK_INLIERS, LX_BLOCK_N_ITER,
    LX_FAMILY_BLOCKS, lx_estimator_name, lx_param_words,
)
from x_linear.linext_column import LxColumn
from x_linear.linext_host import LxHost
from x_linear.linext_device import LxDevice
from x_linear.linext_run import (
    LxFitted, lx_roles_kfold, lx_roles_splits, omp_fit_on, omp_cv_on, mt_fit_on, mt_cv_on, ransac_on, theilsen_on,
)
# a CV form's splitter inside a composition (`_folds_of`)
from core.seam_front_words import PrepSplitsHeld
from model_selection.msel_member_splits import msel_word_splits
# lane w849: RANSACRegressor(estimator=...)
from std.math import inf
from std.memory import bitcast
from core.member_fold_x import member_fold_take_f32
from core.nested_regressor import (
    NESTED_FACT_INTERCEPT, NESTED_FACT_LINEAR, NESTED_FACT_POSITIVE, NESTED_FACT_SEARCHES, NESTED_FACT_SLOTS,
    NESTED_FACT_SLOT_WEIGHTS, nested_regressor_close,
    nested_regressor_facts,
    nested_regressor_fit, nested_regressor_free, nested_regressor_open, nested_regressor_predict,
)
from x_linear.linext_run import (
    ransac_dynamic_trials, ransac_failed, ransac_judge, ransac_rows, ransac_threshold,
)
from x_linear.linext_words import LX_EXACT_ROWS, LX_RANSAC_TRIAL_CAP

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
#: the export blocks by index: COEF, INTERCEPT, SCALARS, then the family's
comptime _BLOCKS = 3 + LX_FAMILY_BLOCKS


struct LxMemberSlot(Copyable, Movable, Defaultable):
    var words: List[Float64]
    var ratios: List[Float64]
    var alphas: List[Float64]
    var fitted: Bool
    var features: Int
    var targets: Int
    var coef: List[Float32]
    var intercept: List[Float32]
    var scalars: List[Float64]
    var first: List[Float32]
    var second: List[Float32]
    # RANSACRegressor(estimator=...) (lane w849; THE NESTED REGRESSOR below): the clone of the given regressor (0: none),
    # what it is (core/nested_regressor.mojo NESTED_FACT_*), and its state fitted on the consensus rows, which `second`
    # holds for it (0: none, or a least-squares fit, which is `coef` and `intercept`)
    var nested: Int
    var facts: Int
    var model: Int
    # (lane w1179) the consensus rows of a fit given slots, on the device: X's, y's and the weights' (a part that came as host
    # words is an empty one here and lies in `second`; none at all for a fit on host rows). `saved`: all of them as host
    # words, made at a save's first read of the block (`_consensus`)
    var rows_there: List[ArcPointer[MemberLeft]]
    var saved: List[Float32]

    def __init__(out self):
        self.nested = 0
        self.facts = 0
        self.model = 0
        self.rows_there = List[ArcPointer[MemberLeft]]()
        self.saved = List[Float32]()
        self.words = List[Float64]()
        self.ratios = List[Float64]()
        self.alphas = List[Float64]()
        self.fitted = False
        self.features = 0
        self.targets = 0
        self.coef = List[Float32]()
        self.intercept = List[Float32]()
        self.scalars = List[Float64]()
        self.first = List[Float32]()
        self.second = List[Float32]()

    def kind(self) -> Int:
        return Int(self.words[0])

    def clear(mut self):
        nested_regressor_free(self.nested, self.model)  # one compare for a state without one; before the rows it reads
        self.model = 0
        self.fitted = False
        self.features = 0
        self.targets = 0
        self.coef = List[Float32]()
        self.intercept = List[Float32]()
        self.scalars = List[Float64]()
        self.first = List[Float32]()
        self.second = List[Float32]()
        self.rows_there = List[ArcPointer[MemberLeft]]()
        self.saved = List[Float32]()


# V2 (lane w849): the slot's `nested`, `facts` and `model`. V3 (lane w1179): its `rows_there` and `saved`
comptime _STORE = MemberStore[LxMemberSlot, "MojolearnLinExtMemberStoreV3", 3, "LINEAR_EXT", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[LxMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


from core.member_refusals import member_dense_f32 as _dense, member_not_fitted as _not_fitted


def _weighted(kind: Int) -> Bool:
    """The kinds whose fit takes sample_weight (scikit-learn 1.9.1)."""
    return (kind == LX_KIND_MTEN or kind == LX_KIND_MTLASSO or kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV
            or kind == LX_KIND_RANSAC)


def _one_target(kind: Int) -> Bool:
    """The kinds whose y is one target (scikit-learn's check_X_y without multi_output)."""
    return kind == LX_KIND_OMP_CV or kind == LX_KIND_THEILSEN


# ---------------------------------------------------------------- NEW: the words and the CV forms' tails


def _tail(source: _F64P, count_word: Float64, mut cursor: Int, total: Int, mut values: List[Float64]) raises:
    """One packed list: count >= 0 values at the cursor (then the cursor moves past them), or -count lent float64
    values at the address word at the cursor (one word)."""
    if count_word >= 0.0:
        var count = Int(count_word)
        if cursor + count > total:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LinearExt member's list words end early")
        for k in range(count):  # small-loop(one parameter list, once per construction)
            values.append(source[unsafe_offset=cursor + k])
        cursor += count
        return
    var count = Int(-count_word)
    if cursor + 1 > total:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LinearExt member's lent list word is missing")
    var lent = _F64P(unsafe_from_address=Int(source[unsafe_offset=cursor]))
    for k in range(count):  # small-loop(one parameter list, once per construction)
        values.append(lent[unsafe_offset=k])
    cursor += 1


def _new(call: _Call) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LinearExt member takes its kind's parameter words")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[unsafe_offset=0])
    if Float64(kind) != source[unsafe_offset=0] or kind < 0 or kind >= LX_KINDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: LinearExt member kind " + String(source[unsafe_offset=0]) + " is not published")
    var fixed = lx_param_words(kind)
    var total = call[].param_count
    if total < fixed:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + lx_estimator_name(kind) + " member takes " + String(fixed)
            + " parameter words")
    var state = LxMemberSlot()
    state.words = List[Float64](length=fixed, fill=0.0)
    for k in range(fixed):  # small-loop(the kind's parameter words)
        state.words[k] = source[unsafe_offset=k]
    if kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV:
        var cursor = LX_MTCV_WORDS
        if source[unsafe_offset=7] == -1.0:
            _tail(source, source[unsafe_offset=6], cursor, total, state.ratios)
        else:
            state.ratios.append(source[unsafe_offset=7])
        if source[unsafe_offset=9] != 0.0:
            _tail(source, source[unsafe_offset=8], cursor, total, state.alphas)
            # scikit-learn: np.sort(alphas)[::-1] (descending; the user's few alphas, once per construction)
            for a in range(1, len(state.alphas)):  # small-loop(the caller's alphas)
                var v = state.alphas[a]
                var b = a - 1
                while b >= 0 and state.alphas[b] < v:
                    state.alphas[b + 1] = state.alphas[b]
                    b -= 1
                state.alphas[b + 1] = v
        var name = lx_estimator_name(kind)
        if len(state.ratios) < 1:
            raise Error("ValueError: " + name + ": l1_ratio must hold at least one value")
        for r in range(len(state.ratios)):  # small-loop(the l1_ratio grid)
            var v = state.ratios[r]
            if not (v >= 0.0 and v <= 1.0):
                raise Error("ValueError: The 'l1_ratio' parameter of " + name
                    + " must be a float in the range [0.0, 1.0] or an array-like. Got " + String(v) + " instead.")
            if v == 0.0 and source[unsafe_offset=9] == 0.0:
                # scikit-learn's _alpha_grid: alpha_max divides by l1_ratio
                raise Error("ValueError: Automatic alpha grid generation is not supported for l1_ratio=0. Please "
                    + "supply a grid by providing your estimator with the appropriate `alphas=` argument.")
        if source[unsafe_offset=9] == 0.0 and source[unsafe_offset=8] < 1.0:
            raise Error("ValueError: The 'alphas' parameter of " + name
                + " must be an int in the range [1, inf) or an array-like. Got " + String(Int(source[unsafe_offset=8]))
                + " instead.")
        if source[unsafe_offset=9] != 0.0 and len(state.alphas) < 1:
            raise Error("ValueError: " + name + ": alphas must hold at least one value")
    if kind == LX_KIND_RANSAC:
        var given = Int(bitcast[DType.int64](state.words[13]))
        if given != 0:
            state.nested = nested_regressor_open(given, Int(state.words[11]))
            try:
                state.facts = nested_regressor_facts(state.nested)
            except error:
                nested_regressor_close(state.nested)
                raise error^
    call[].state = _STORE.mint(state^)


# ---------------------------------------------------------------- RANSACRegressor(estimator=...)
# THE NESTED REGRESSOR (lane w849). None and a LinearRegression without positive=True are the least-squares fit of every
# trial at once (x_linear/linext_run.mojo `ransac_on`, the LinearRegression's fit_intercept handed to it). Any other
# regressor is fitted trial by trial, as scikit-learn's loop does: a clone of it (core/nested_regressor.mojo) on the
# trial's rows, its predictions of every row judged by the least-squares trials' own bodies on this column
# (`ransac_judge`), the same skip, best-model and stop rules; the trials stop where the loop stops, so each is one fit.
# The rows of a trial are the draw of the least-squares form. The model is the clone fitted on the consensus rows: the
# state keeps those rows (`second`), which the fitted clone may borrow, and an import fits the clone on them again.
# The clone's random_state is this estimator's, as scikit-learn sets it (lane w850), one seed for every trial.


def _least_squares(slot: _Slot) -> Bool:
    return slot[].nested == 0 or ((slot[].facts & NESTED_FACT_LINEAR) != 0
                                  and (slot[].facts & NESTED_FACT_POSITIVE) == 0)


def _ransac_subset(slot: _Slot, n: Int, d: Int) raises -> Int:
    """The rows of one trial (min_samples), and the refusal of a max_trials that runs none."""
    ref w = slot[].words
    var m: Int
    if w[1] == 0.0:
        if slot[].nested != 0 and (slot[].facts & NESTED_FACT_LINEAR) == 0:
            raise Error("ValueError: `min_samples` needs to be explicitly set when estimator is not a "
                + "LinearRegression.")
        m = d + 1  # scikit-learn: X.shape[1] + 1 for a LinearRegression
    elif w[1] == 1.0:
        var v = identical_mul64(w[2], Float64(n))  # the pinned product: it decides the subset size
        m = Int(v)
        if Float64(m) < v:
            m += 1  # np.ceil(min_samples * X.shape[0])
    else:
        m = Int(w[2])
    if m > n:
        raise Error("ValueError: `min_samples` may not be larger than number of samples: n_samples = "
            + String(n) + ".")
    if w[5] < 1.0:  # max_trials: an int or inf (scikit-learn's Options(Real, {np.inf}))
        raise Error("ValueError: RANSAC could not find a valid consensus set. All `max_trials` iterations were "
            + "skipped because each randomly chosen sub-sample failed the passing criteria. See estimator "
            + "attributes for diagnostics (n_skips*).")
    return m


def _judged[DEVICE: Bool](predictions: Int, y: Int, sw: Int, n: Int, tn: Int, squared: Bool, thr: Float32,
                          mask: Bool) raises -> List[Float32]:
    comptime if DEVICE:
        var col = LxDevice(predictions, y, sw, n, tn, tn)
        return ransac_judge(col, n, tn, squared, thr, mask)
    else:
        var col = LxHost(predictions, y, sw, n, tn)
        return ransac_judge(col, n, tn, squared, thr, mask)


def _rows_part(lent: List[MemberHandoff], j: Int, source: Int, rows: List[Int64], width: Int, mut there: List[MemberLeft],
               mut cursor: Int) raises -> Int:
    """Where part `j` (X, the targets, the weights) of the rows lies: a slot of `there`, gathered from `lent[j]`, or the
    host words at `cursor`, which moves past them, taken from the address `source` (0: none)."""
    if source < 0:
        return member_left_keep(there, member_handoff_rows(lent[j], rows))
    if len(lent) > 0:
        there.append(MemberLeft(MemberHandoff()))  # (the part is a host one, or none)
    if source == 0:
        return 0
    var at = cursor
    member_fold_take_f32(source, Int(rows.unsafe_ptr()), len(rows), width, at)
    cursor += 4 * len(rows) * width
    return at


struct RansacRows(Movable):
    """Some rows of a fit's X, targets and weights, as the clone is fitted on them: `x`, `y` and `sw` where each part lies, a
    host address or a slot's word (the weights' 0: none). A part in a slot is gathered on the device into a slot of `there`,
    and no row of it visits the host (lane w1179); a host part is in `words`, X's rows first, then the targets, then the
    weights. `lent`: the fit's own three slots, adopted once a fit; empty for a fit on host words, whose one allocation here is
    `words`."""
    var x: Int
    var y: Int
    var sw: Int
    var there: List[MemberLeft]
    var words: List[Float32]

    def __init__(out self, lent: List[MemberHandoff], x: Int, y: Int, sw: Int, rows: List[Int64], d: Int, tn: Int) raises:
        var wide = (d if x > 0 else 0) + (tn if y > 0 else 0) + (1 if sw > 0 else 0)
        var words = List[Float32](unsafe_uninit_length=len(rows) * wide)  # every word written below
        var cursor = Int(words.unsafe_ptr())
        var there = List[MemberLeft]()
        var x_at = _rows_part(lent, 0, x, rows, d, there, cursor)
        var y_at = _rows_part(lent, 1, y, rows, tn, there, cursor)
        var sw_at = _rows_part(lent, 2, sw, rows, 1, there, cursor)
        self.x = x_at
        self.y = y_at
        self.sw = sw_at
        self.there = there^
        self.words = words^  # a move keeps the words where the three addresses say


def _nested_fit(slot: _Slot, rows: RansacRows, k: Int, d: Int, tn: Int) raises -> Int:
    """The clone fitted on the rows, whose host words it may borrow; of a slot it keeps nothing."""
    return nested_regressor_fit(slot[].nested, rows.x, rows.y, rows.sw, k, d, tn)


def _consensus(slot: _Slot) raises -> MemberMatrix:
    """The consensus rows as one block of host words, X's rows, then the targets, then the weights, for a save: `second`, or
    the slots' words read home once. The clone may borrow `second`, which stays."""
    if len(slot[].rows_there) == 0:
        return _view(slot[].second, 1, len(slot[].second))
    if len(slot[].saved) == 0:
        var k = Int(slot[].scalars[7])
        var weighted = 1 if slot[].scalars[8] != 0.0 else 0
        var words = List[Float32](length=k * (slot[].features + slot[].targets + weighted), fill=Float32(0))
        var widths: List[Int] = [slot[].features, slot[].targets, weighted]
        var into = Int(words.unsafe_ptr())
        var held = Int(slot[].second.unsafe_ptr())
        for j in range(3):  # small-loop(X, the targets and the weights)
            var count = k * widths[j]
            if slot[].rows_there[j][].slot.given():
                member_handoff_read(slot[].rows_there[j][].slot, into)
            elif count > 0:
                unsafe_memcpy(dest=_F32P(unsafe_from_address=into), src=_F32P(unsafe_from_address=held), count=count)
                held += 4 * count
            into += 4 * count
        slot[].saved = words^
    return _view(slot[].saved, 1, len(slot[].saved))


def _ransac_nested[DEVICE: Bool](slot: _Slot, route: DeviceRoute, x: Int, y: Int, sw: Int, n: Int, d: Int, tn: Int) raises:
    """The fit with another regressor (the note above). X, y and the weights are host addresses, or, for a regressor that
    reads them there (`_handed_fits`), the words of slots: each trial's rows are then gathered, fitted, predicted and judged
    on the device, and only their numbers go up."""
    if n > LX_EXACT_ROWS:
        raise Error("ValueError: RANSACRegressor counts inliers exactly up to " + String(LX_EXACT_ROWS)
            + " rows; got " + String(n))
    var m = _ransac_subset(slot, n, d)
    var w = slot[].words.copy()
    var squared = w[10] == 1.0
    var thr = Float32(w[4])
    if w[3] == 0.0:
        comptime if DEVICE:
            var col = LxDevice(x, y, 0, n, d, tn)
            col.begin(1, 1)
            thr = ransac_threshold(col, n, tn)
        else:
            var col = LxHost(x, y, 0, n, tn)
            col.begin(1, 1)
            thr = ransac_threshold(col, n, tn)
    var predictions = List[Float32](length=0 if x < 0 else n * tn, fill=Float32(0))
    var room = MemberHandoff()
    var lent = List[MemberHandoff]()  # (the caller's slots: a view of each, which frees none)
    if x < 0:
        room = member_handoff_new(route, n, tn)
        lent.append(member_handoff_adopt(route, member_word_view(x, n, d)))
        lent.append(member_handoff_adopt(route, member_word_view(y, n, tn)))
        lent.append(member_handoff_adopt(route, member_word_view(sw, n, 1)))  # (read where sw is a slot's word alone)
    var predicted = MemberLeft(room^)
    var at = member_x_word(predicted.slot.view()) if x < 0 else Int(predictions.unsafe_ptr())
    var mask = List[Float32]()
    var inliers = 1.0
    var score = -inf[DType.float64]()
    var skips = 0
    var trials = 0
    var bound = w[5]
    while Float64(trials) < bound:  # driver-loop: over the trials, each deciding whether the next one runs
        if trials >= LX_RANSAC_TRIAL_CAP:
            raise Error("ValueError: RANSACRegressor ran " + String(LX_RANSAC_TRIAL_CAP) + " trials without a stop "
                + "rule ending them; give max_trials or max_skips a finite value")
        trials += 1
        if Float64(skips) > w[6]:
            break
        var rows = ransac_rows(UInt64(Int(w[11])), trials - 1, n, m)
        var taken = RansacRows(lent, x, y, sw, rows, d, tn)
        var state = _nested_fit(slot, taken, m, d, tn)
        try:
            _ = nested_regressor_predict(slot[].nested, state, x, n, d, tn, at)
        finally:
            nested_regressor_free(slot[].nested, state)
        _ = len(taken.words) + len(taken.there)  # borrowed by the trial's state until its free
        var judged = _judged[DEVICE](at, y, sw, n, tn, squared, thr, False)
        var found = Float64(judged[0])
        var reached = Float64(judged[1])
        if found < inliers:
            skips += 1
            continue
        if found == inliers and reached < score:
            continue
        inliers = found
        score = reached
        mask = _judged[DEVICE](at, y, sw, n, tn, squared, thr, True)
        bound = min(bound, ransac_dynamic_trials(inliers, n, m, w[9]))
        if inliers >= w[7] or score >= w[8]:
            break
    _ = len(predictions)  # written and read through its address
    _ = predicted.slot.given()
    if len(mask) == 0:
        ransac_failed(skips, w[6])
    var kept = List[Int64]()
    for i in range(n):  # small-loop(the consensus rows' numbers, once per fit)
        if mask[i] != 0:
            kept.append(Int64(i))
    var consensus = RansacRows(lent, x, y, sw, kept, d, tn)
    var model = _nested_fit(slot, consensus, len(kept), d, tn)
    slot[].clear()
    slot[].model = model
    slot[].features = d
    slot[].targets = tn
    slot[].scalars = [Float64(trials), Float64(skips), 0.0, 0.0, Float64(tn), 0.0, Float64(d), Float64(len(kept)),
                      1.0 if sw != 0 else 0.0]
    slot[].first = mask^
    swap(slot[].second, consensus.words)  # a swap keeps the words where the model reads them
    while len(consensus.there) > 0:  # small-loop(X's, the targets' and the weights' rows)
        slot[].rows_there.insert(0, ArcPointer(consensus.there.pop()))
    slot[].fitted = True


def _nested_import(slot: _Slot) raises:
    """The end of an import: the clone fitted again on the consensus rows the state kept."""
    ref s = slot[].scalars
    if len(s) != 9 or s[4] < 1.0 or s[6] < 1.0 or s[7] < 1.0 or Float64(len(slot[].second)) != s[7] * (
            s[6] + s[4] + s[8]):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted RANSACRegressor state with an estimator needs its scalars and its "
            + "consensus rows")
    slot[].targets = Int(s[4])
    slot[].features = Int(s[6])
    var k = Int(s[7])
    var d = slot[].features
    var tn = slot[].targets
    var at = Int(slot[].second.unsafe_ptr())
    slot[].model = nested_regressor_fit(slot[].nested, at, at + 4 * k * d, at + 4 * k * (d + tn) if s[8] != 0.0 else 0,
                                        k, d, tn)


# ---------------------------------------------------------------- FIT


def _folds_of(call: _Call, word: Float64, n: Int, estimator: String, mut folds: Int) raises -> List[Float32]:
    """The CV forms' split roles: MEMBER_SPLITS_GIVEN's index lists (a splitter or explicit folds), the splits of a
    composition's splitter, which the cv word names, else KFold's contiguous folds of the cv word (None: 5), refused as
    scikit-learn's KFold refuses them."""
    var given = MemberMatrix()
    var held = PrepSplitsHeld()
    if (call[].flags & MEMBER_SPLITS_GIVEN) != 0:
        given = call[].column_index
        if given.dtype != MEMBER_I64 or given.cols != 4 or given.rows == 0:
            raise Error("mojolearn: internal error (please report it): MEMBER_SPLITS_GIVEN needs int64 split rows of four words")
    elif word < 0.0:
        given = msel_word_splits(word, call[], n, held)
    if given.rows > 0:
        var at = _I64P(unsafe_from_address=given.data)
        var train = List[List[Int]]()
        var test = List[List[Int]]()
        for s in range(given.rows):  # driver-loop: over the cv splits (their index lists, once)
            var tr = List[Int]()
            var te = List[Int]()
            var ta = _I64P(unsafe_from_address=Int(at[unsafe_offset=4 * s]))
            for k in range(Int(at[unsafe_offset=4 * s + 1])):  # the split's training indices (plan words)
                tr.append(Int(ta[unsafe_offset=k]))
            var sa = _I64P(unsafe_from_address=Int(at[unsafe_offset=4 * s + 2]))
            for k in range(Int(at[unsafe_offset=4 * s + 3])):  # the split's test indices (plan words)
                te.append(Int(sa[unsafe_offset=k]))
            train.append(tr^)
            test.append(te^)
        _ = len(held.rows)  # a composition's splits, read through `given` above
        folds = given.rows
        return lx_roles_splits(n, train, test, estimator)
    folds = Int(word)
    if folds < 2:
        raise Error("ValueError: k-fold cross-validation requires at least one train/test split by setting "
            + "n_splits=2 or more, got n_splits=" + String(folds) + ".")
    if folds > n:
        raise Error("ValueError: Cannot have number of splits n_splits=" + String(folds) + " greater than the number "
            + "of samples: n_samples=" + String(n) + ".")
    return lx_roles_kfold(n, folds)


#: warm_start of MultiTaskElasticNet / MultiTaskLasso (lane w659): the FIT option word 0 (core/schema/multitask.json
#: "pack": {"fit_option": 0}), read by core/member_history.mojo `history_asked` (the one FIT option word reader); no
#: other kind of this family sends fit option words
comptime _FIT_OPTION_WARM = 0


def _run[C: LxColumn](mut col: C, slot: _Slot, call: _Call, n: Int, d: Int, tn: Int) raises -> LxFitted:
    var kind = slot[].kind()
    var w = slot[].words.copy()
    var estimator = lx_estimator_name(kind)
    if kind == LX_KIND_OMP:
        var tol_given = w[2] != 0.0
        var nnz = Int(w[1])
        if tol_given:
            if w[3] < 0.0:
                raise Error("ValueError: Epsilon cannot be negative")
            nnz = -1
        elif nnz < 0:
            nnz = max(Int(identical_mul64(0.1, Float64(d))), 1)  # scikit-learn: max(int(0.1 * n_features), 1)
        if not tol_given and nnz > d:
            raise Error("ValueError: The number of atoms cannot be more than the number of features")
        var fit = omp_fit_on(col, n, d, tn, w[4] != 0.0, nnz, w[3] if tol_given else -1.0, 0)
        fit.scalars = [Float64(nnz), Float64(tn), 0.0]
        return fit^
    if kind == LX_KIND_OMP_CV:
        if d < 2:
            raise Error("ValueError: Found array with " + String(d) + " feature(s) (shape=(" + String(n) + ", "
                + String(d) + ")) while a minimum of 2 is required by OrthogonalMatchingPursuitCV.")
        var steps = Int(w[2])
        if steps < 0:
            steps = min(max(Int(identical_mul64(0.1, Float64(d))), 5), d)  # scikit-learn's max_iter None
        if steps == 0:
            # scikit-learn: orthogonal_mp(n_nonzero_coefs=max_iter) of each fold refuses no atom
            raise Error("ValueError: The number of atoms must be positive")
        if steps > d:
            raise Error("ValueError: The number of atoms cannot be more than the number of features")
        var folds = 0
        var roles = _folds_of(call, w[3], n, estimator, folds)
        return omp_cv_on(col, n, d, w[1] != 0.0, folds, roles, steps)
    if kind == LX_KIND_MTEN or kind == LX_KIND_MTLASSO:
        # warm_start (lane w659; scikit-learn 1.9.1 MultiTaskElasticNet.fit keeps self.coef_ as the start when it has
        # one): the FIT option word 0, read once per fit. A fitted state's coef_ starts the sweep (the state is
        # cleared only after the fit, so its own words are read); an unfitted state starts from zero; a fitted state
        # of another shape is refused before anything changes (scikit-learn's sweep reads the old W at the new shape,
        # unchecked).
        var start = List[Float32]()
        if history_asked(call, _FIT_OPTION_WARM) and slot[].fitted:
            if slot[].features != d or slot[].targets != tn:
                raise Error("ValueError: " + estimator + " warm_start=True: the fitted coef_ has shape ("
                    + String(slot[].targets) + ", " + String(slot[].features) + ") but X and y give ("
                    + String(tn) + ", " + String(d) + "); fit with warm_start=False to start from zero")
            start = slot[].coef.copy()
        # lane w689: words 6 / 7, selection='random' and its seed, read once per fit
        return mt_fit_on(col, n, d, tn, w[3] != 0.0, w[1], w[2], Int(w[4]), w[5], start, w[6] != 0.0, Int(w[7]))
    if kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV:
        var folds = 0
        var roles = _folds_of(call, w[5], n, estimator, folds)
        var explicit = w[9] != 0.0
        var a_n = len(slot[].alphas) if explicit else Int(w[8])
        # lane w689: words 10 / 11, selection='random' and its seed, read once per fit
        return mt_cv_on(col, n, d, tn, w[1] != 0.0, slot[].ratios, slot[].alphas, a_n, explicit, w[3], folds, roles,
                        Int(w[2]), w[4], w[10] != 0.0, Int(w[11]))
    if kind == LX_KIND_RANSAC:
        var m = _ransac_subset(slot, n, d)
        var intercept = w[12] != 0.0 if slot[].nested == 0 else (slot[].facts & NESTED_FACT_INTERCEPT) != 0
        var fit = ransac_on(col, n, d, tn, intercept, m, w[3] != 0.0, w[4], w[10] == 1.0, w[5], w[6], w[7],
                            w[8], w[9], UInt64(Int(w[11])))
        fit.scalars.append(Float64(tn))
        fit.scalars.append(0.0)
        return fit^
    # Theil-Sen (scikit-learn's _check_subparams)
    var intercept = w[1] != 0.0
    var n_dim = d + 1 if intercept else d
    var m = n_dim
    if w[3] != 0.0:
        m = Int(w[4])
        if m > n:
            raise Error("ValueError: Invalid parameter since n_subsamples > n_samples (" + String(m) + " > "
                + String(n) + ").")
        if n >= d:
            if n_dim > m:
                var plus = String("+1") if intercept else String("")
                raise Error("ValueError: Invalid parameter since n_features" + plus + " > n_subsamples ("
                    + String(n_dim) + " > " + String(m) + ").")
        elif m != n:
            raise Error("ValueError: Invalid parameter since n_subsamples != n_samples (" + String(m) + " != "
                + String(n) + ") while n_samples < n_features.")
    else:
        m = min(n_dim, n)
    var max_sub = Int(w[2])
    if max_sub < 1:
        max_sub = 1
    return theilsen_on(col, n, d, intercept, m, max_sub, Int(w[5]), w[6], UInt64(Int(w[7])))


def _finite_targets(y: MemberMatrix, words: Int, estimator: String) raises:
    """A host y of `words` float32 words refused when it holds a NaN or an infinity (a slot's was tested at the door)."""
    if y.data > 0 and not host_all_finite_f32(_F32P(unsafe_from_address=y.data), words):
        raise Error(member_value_error_finite(estimator, "y"))


def _fit[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = lx_estimator_name(kind)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].row_index.rows > 0:
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member takes no row index (the caller gathers the rows)")
    var x = call[].x
    _dense(x, "X", estimator)
    var y = call[].y
    if not y.given() or y.rows != x.rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(x.rows)
            + ", " + String(y.rows) + "]")
    _dense(y, "y", estimator)
    var n = x.rows
    var d = x.cols
    var tn = max(1, y.cols)
    if _one_target(kind) and tn > 1:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(n) + ", " + String(tn)
            + ") instead.")
    if n < 1 or d < 1:
        raise Error("ValueError: Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", "
            + String(d) + ")) while a minimum of 1 is required by " + estimator + ".")
    linear_index_bounds(estimator, n, d + 1, tn)
    var sw = 0
    if call[].weights.rows > 0:
        if not _weighted(kind):
            raise Error("TypeError: " + estimator + ".fit() got an unexpected keyword argument 'sample_weight'")
        _dense(call[].weights, "sample_weight", estimator)
        if call[].weights.rows != n:
            raise Error("ValueError: sample_weight.shape == (" + String(call[].weights.rows) + ",), expected ("
                + String(n) + ",)!")
        sw = call[].weights.data
    # (lane w1090d) X and y finite, as scikit-learn's check_X_y tests them: a NaN was fitted. Once a fit, each where it
    # lies: a slot's X on the device, a slot's y before this call (core/member_handed_y.mojo `handed_targets`, these words).
    # (audit w1090da) RANSACRegressor alone leaves X to its estimator (sklearn/linear_model/_ransac.py `fit`: X's check has
    # ensure_all_finite=False, y's has not), so its y is refused first, in its own name, and X in the estimator's: the
    # nested regressor tests what it is given itself, and the least squares are its default, LinearRegression
    var ransac = kind == LX_KIND_RANSAC
    if ransac:
        _finite_targets(y, n * tn, estimator)
        if not _least_squares(slot):
            _ransac_nested[DEVICE](slot, call[].route, x.data, y.data, sw, n, d, tn)
            return
    var finite: Bool
    comptime if DEVICE:
        finite = member_handoff_finite(call[].route, member_word_view(x.data, n, d)) if x.data < 0 else (
            host_all_finite_f32(_F32P(unsafe_from_address=x.data), n * d))
    else:
        finite = host_all_finite_f32(_F32P(unsafe_from_address=x.data), n * d)
    if not finite:
        raise Error(member_value_error_finite(String("LinearRegression") if ransac else estimator, "X"))
    if not ransac:
        _finite_targets(y, n * tn, estimator)
    var fit: LxFitted
    comptime if DEVICE:
        var col = LxDevice(x.data, y.data, sw, n, d, tn)
        fit = _run(col, slot, call, n, d, tn)
    else:
        var col = LxHost(x.data, y.data, sw, n, tn)
        fit = _run(col, slot, call, n, d, tn)
    slot[].clear()
    slot[].features = d
    slot[].targets = tn
    swap(slot[].coef, fit.coef)
    swap(slot[].intercept, fit.intercept)
    swap(slot[].scalars, fit.scalars)
    swap(slot[].first, fit.first)
    swap(slot[].second, fit.second)
    slot[].fitted = True


# ---------------------------------------------------------------- PREDICT


def _predict[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    var estimator = lx_estimator_name(slot[].kind())
    if not slot[].fitted:
        _not_fitted(estimator)
    var x = call[].x
    _dense(x, "X", estimator)
    var d = slot[].features
    var tn = slot[].targets
    if x.cols != d:
        raise Error("ValueError: X has " + String(x.cols) + " features, but " + estimator + " is expecting "
            + String(d) + " features as input.")
    var dst = call[].dst
    if (not dst.given() or dst.home != 0 or dst.stride != dst.cols or dst.offset != 0 or dst.rows != x.rows
            or dst.cols != tn or dst.dtype != MEMBER_F32):
        raise Error("ValueError: the " + estimator + " predict buffer is a dense host float32 view of "
            + String(x.rows) + " x " + String(tn))
    var n = x.rows
    linear_rows_bound(estimator, n)
    if n == 0:
        return
    if slot[].model != 0:
        call[].crossed += nested_regressor_predict(slot[].nested, slot[].model, x.data, n, d, tn, dst.data)
        return
    var words: List[Float32] = slot[].coef.copy()
    for t in range(tn):  # small-loop(the targets' intercepts, once per call)
        words.append(slot[].intercept[t])
    comptime if DEVICE:
        var col = LxDevice(x.data, 0, 0, n, d, tn)
        col.begin(len(words), 1)
        col.put(0, words)
        col.predict(d, tn, 0, tn * d, dst.data)
    else:
        var col = LxHost(x.data, 0, 0, n, tn)
        col.begin(len(words), 1)
        col.put(0, words)
        col.predict(d, tn, 0, tn * d, dst.data)


# ---------------------------------------------------------------- EXPORT / IMPORT / OUTPUTS


def _view(words: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    if len(words) == 0 or rows * cols == 0:
        return MemberMatrix(0, 0, 0)
    return MemberMatrix(Int(words.unsafe_ptr()), rows, cols)


def _export(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = lx_estimator_name(kind)
    if not slot[].fitted:
        _not_fitted(estimator)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block index " + String(block))
        if block == 0:
            block = MEMBER_BLOCK_COEF
        elif block == 1:
            block = MEMBER_BLOCK_INTERCEPT
        elif block == 2:
            block = MEMBER_BLOCK_SCALARS
        else:
            block = LX_BLOCK_ALPHAS + (block - 3)
    var d = slot[].features
    var tn = slot[].targets
    if (slot[].model != 0 and (block == MEMBER_BLOCK_COEF or block == MEMBER_BLOCK_INTERCEPT)
            and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0):
        raise Error("AttributeError: this RANSACRegressor holds its own `estimator`, fitted on the inliers: it has "
            + "coef_ and intercept_ for a LinearRegression only")
    if block == MEMBER_BLOCK_COEF:
        call[].dst = _view(slot[].coef, tn, d)
    elif block == MEMBER_BLOCK_INTERCEPT:
        call[].dst = _view(slot[].intercept, 1, tn)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == LX_BLOCK_ALPHAS:
        var cv = kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV
        var lr = Int(slot[].scalars[4]) if cv and len(slot[].scalars) > 6 else 1
        call[].dst = _view(slot[].first, lr, len(slot[].first) // max(lr, 1)) if cv else MemberMatrix(0, 0, 0)
    elif block == LX_BLOCK_MSE_PATH:
        var cv = kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV
        var folds = Int(slot[].scalars[6]) if cv and len(slot[].scalars) > 6 else 1
        # (a RANSACRegressor's nested regressor: the consensus rows, `_nested_import`)
        if slot[].model != 0:
            call[].dst = _consensus(slot)
        else:
            call[].dst = _view(slot[].second, len(slot[].second) // max(folds, 1), folds) if cv else MemberMatrix(0, 0, 0)
    elif block == LX_BLOCK_INLIERS:
        call[].dst = _view(slot[].first, 1, len(slot[].first)) if kind == LX_KIND_RANSAC else MemberMatrix(0, 0, 0)
    elif block == LX_BLOCK_N_ITER:
        call[].dst = _view(slot[].first, 1, len(slot[].first)) if kind == LX_KIND_OMP else MemberMatrix(0, 0, 0)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


def _copy_f32(addr: Int, count: Int) -> List[Float32]:
    var words = List[Float32](length=count, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=addr), count=count)
    return words^


def _import(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = lx_estimator_name(kind)
    var block = call[].block
    if slot[].fitted:
        slot[].clear()
    var x = call[].x
    var size = x.rows * x.cols
    if block == MEMBER_BLOCK_SCALARS:
        if not x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is host float64 words")
        slot[].scalars = List[Float64](length=size, fill=0.0)
        var given = _F64P(unsafe_from_address=x.data)
        for i in range(size):  # small-loop(the kind's few scalars)
            slot[].scalars[i] = given[unsafe_offset=i]
    elif block == MEMBER_BLOCK_COEF:
        if size > 0 and not x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        slot[].coef = _copy_f32(x.data, size)
        slot[].targets = x.rows
        slot[].features = x.cols
    elif block == MEMBER_BLOCK_INTERCEPT or (block >= LX_BLOCK_ALPHAS and block <= LX_BLOCK_N_ITER):
        if size > 0 and not x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        var words = _copy_f32(x.data, size)
        if block == MEMBER_BLOCK_INTERCEPT:
            slot[].intercept = words^
        elif block == LX_BLOCK_MSE_PATH:
            slot[].second = words^
        elif size > 0:
            # three blocks of three kinds share `first` (`_export`): the walk of a model file answers the other kinds'
            # empty, and OMP's, which comes after RANSAC's, had emptied a loaded RANSACRegressor's inlier_mask_ (lane w876)
            slot[].first = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if kind == LX_KIND_RANSAC and not _least_squares(slot):
        _nested_import(slot)
        slot[].fitted = True
        return
    if (slot[].features < 1 or slot[].targets < 1 or len(slot[].coef) != slot[].features * slot[].targets
            or len(slot[].intercept) != slot[].targets or len(slot[].scalars) == 0):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its coef (targets x features), intercept "
            + "(targets) and scalars blocks")
    slot[].fitted = True


def _outputs(call: _Call) raises:
    var asked = call[].flags
    var targets = max(1, call[].y.cols)
    var kind = LX_KIND_OMP
    if call[].state != 0:
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        kind = slot[].kind()
        if slot[].fitted:
            targets = slot[].targets
    if asked != MEMBER_OP_PREDICT:
        member_unsupported(lx_estimator_name(kind), asked)
    call[].out_cols = targets
    call[].out_dtype = MEMBER_F32


def _capabilities() -> Int:
    # MEMBER_GIL_FREE: no member operation touches CPython; the store has its lock, the runs reach only per-call words
    # and the family's process context (used under the device-work lock the caller takes)
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_COEF
            | MEMBER_CAN_MULTI_OUTPUT | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_GIL_FREE)


def _handed_fits(slot: _Slot) -> Bool:
    """Whether this state's fit reads X and y in hand-off slots (lane w1090d): every kind's launches read them where
    `LxDevice.begin` uploads them, and a fitted state keeps neither. Of a RANSACRegressor over a regressor of its own
    (lane w1179), whether that regressor reads its rows and its targets there (`_ransac_nested`)."""
    return slot[].kind() != LX_KIND_RANSAC or _least_squares(slot) or (slot[].facts & NESTED_FACT_SLOTS) != 0


def _handed_weights(slot: _Slot) -> Bool:
    """Whether a fit in slots (`_handed_fits`) reads its sample weights in one too (lane w1132c: uploaded beside X and y)."""
    return _weighted(slot[].kind()) and (slot[].kind() != LX_KIND_RANSAC or _least_squares(slot)
                                         or (slot[].facts & NESTED_FACT_SLOT_WEIGHTS) != 0)


def _linext_member[DEVICE: Bool](operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS
        var bits = _capabilities()
        if call[].state != 0 and (_STORE.state(call[].state)[].facts & NESTED_FACT_SEARCHES) != 0:
            # (RANSACRegressor over a search: each trial admits it again, on the caller's thread)
            bits = (bits & ~MEMBER_GIL_FREE) | MEMBER_GIL_DOOR
        comptime if DEVICE:
            if member_handoff_route(call[].route):  # a prediction's X from a hand-off slot (lane w833; linext_device `begin`)
                # and its answer in one (lane w1041; linext_device `predict`)
                bits |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
                if call[].state != 0 and _handed_fits(_STORE.state(call[].state)):  # (lane w1090d)
                    bits |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT
                    if _handed_weights(_STORE.state(call[].state)):
                        bits |= MEMBER_DEVICE_W_FIT
        return bits
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        var gone = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        if gone.nested != 0:
            nested_regressor_free(gone.nested, gone.model)
            nested_regressor_close(gone.nested)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit[DEVICE](slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict[DEVICE](slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(lx_estimator_name(slot[].kind()), operation)
    return 0


def linext_member_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the LINEAR_EXT family (schema `MEMBER_ABI`) on the column DEVICE names."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var fits = (operation == MEMBER_OP_FIT and given[].x.home == MEMBER_HOME_HANDOFF and given[].state != 0
                    and _handed_fits(_STORE.state(given[].state)))
        var handed = MemberHanded(given, operation, "LINEAR_EXT", False, fits)
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            left.open_slot(given)  # (RANSACRegressor over an estimator of its own: that model's member writes it)
            word = _linext_member[DEVICE](operation, address)
        finally:
            left.close(given)
            handed.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
