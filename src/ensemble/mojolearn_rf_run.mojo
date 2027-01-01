# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of `bindings/_mojolearn_rf.mojo` (wave 8 run split): the RandomForest
fits, data sessions, AdaBoost rounds, exports and the sequential predict as
typed Mojo. Imports no Python. The binding keeps UNPACK (the Python
arguments into `ForestFitArgs` and typed words), PACK (descriptors and
diagnostic lists) and the GIL: it releases the GIL around each device body
here (`*_forest`, `*_stage`, `*_round`, `*_fit` bodies) exactly where it
released it before the split, and holds it for the registry steps (the
session and export registries are serialized by the GIL)."""
from std.memory import unsafe_memcpy
from core.hostptr import copy_f32, list_f32, list_i32
from ensemble.device_layout import device_has_nan_f32, upload_forest_x, forest_x_from_device_rows
from core.device_store import DeviceStore
from core.fold_x_word import fold_x_slot
from core.fold_x_device import fold_x_fill, fold_x_fill_i32  # (lane w1090d) a fit's y in a hand-off slot
from core.fold_x_device import fold_x_fill_at  # lane w1177: an AdaBoost's starting weights in one
from ensemble.dart_member import launch_dart_member_x, launch_dart_member_y
from ensemble.ada_rounds import (
    AdaState,
    ada_member_weights,
    ada_predict_codes,
    ada_predict_values,
    ada_rescale,
    ada_upload_nodes,
)
from xtrees.ops_device import weighted_sample_on
from xtrees.ops_device_boost import r2_step_on, samme_step_on
from xtrees.dart_device import _DART_CTX

from ensemble.device_finite import FOREST_DEVICE_FINITE, ForestFiniteScan

from ensemble.forest_fit_request import (
    ForestFitArgs, XF_CAP_DEVICE_SCAN, XF_CAP_DART, xf_importance_put,
)
from ensemble.forest_inference_model import (
    resident_prepare, resident_predict_into, resident_release, RF_CTX_SLOT,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.accelerator_target import TARGET_HAS_APPLE_GPU

from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE as _DEVCTX_MODE, NUMERIC_IDENTICAL as _DEVCTX_IDENTICAL

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo,
#: lane/devctx-lifetime): a context per call exhausts Metal command queues.
#: Lane vdf-scope-trees2a (2026-11-24): the fits run on the image's resident
#: inference context (ensemble/forest_inference_model.mojo `RF_CTX_SLOT`), so the
#: device store below, the fits and the resident predictions are ONE context
#: and a predict reads the store's rows in place (XF_RESIDENT_*_ROWS). Was
#: its own "MojolearnRfContext" slot. Same kernels: no bit moves.
comptime _DEVCTX_SLOT = RF_CTX_SLOT


from ensemble.decisiontree.batched_levelalgo.bins import (
    BinScales,
    ClassificationBin,
    WeightedClassificationBin,
    RegressionBin,
    WeightedRegressionBin,
)
from checks.fixed_point import choose_scale
from core.abs_sum_blocked import device_any_index_out_of_range
from ensemble.label_scale import TreeRows, rf_label_scale
from xtrees.common.weight_scan_device import device_label_bounds, device_scan_weights, device_weight_drawn_bounds
from xtrees.common.weight_compact_device import (
    device_gather_rows,
    device_gather_rows_colmajor,
    device_nonzero_weight_rows,
)
from ensemble.decisiontree.batched_levelalgo.objectives import (
    ClassificationObjectiveFunction,
    RegressionObjectiveFunction,
)
from ensemble.instruments import StageTimes
from ensemble.decisiontree.decisiontree import (
    ENTROPY,
    GAMMA,
    GINI,
    INVERSE_GAUSSIAN,
    MSE,
    POISSON,
    DecisionTreeParams,
    TreeMetaDataNode,
    criterion_name,
)
from ensemble.flatnode import SparseTreeNode
from ensemble.randomforest import (
    CLASSIFICATION,
    REGRESSION,
    RF_params,
    RandomForest,
    RandomForestMetaData,
    ForestPrep,
    fit_forest,
    fit_forest_prepared,
    launch_gather_rows_colmajor,
    n_sampled_rows_for,
)
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

comptime DT = DType.float32

#: THE IMAGE'S DEVICE STORE (lane vdf-scope-trees, 2026-11-24;
#: core/device_store.mojo): resident float32 words on this binding's ONE
#: context (`_DEVCTX_SLOT`, shared with the resident predictions), put / freed / taken by the store transport entry
#: (bindings/_mojolearn_rf.mojo `rf_gpu_store_transport_v1`, the x_prep
#: transport numbering) for a resident scope's cache, and read by XF_FIT_ROWS.
# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime _RF_STORE_NAME = "MojolearnRfStoreIdenticalV3" if _DEVCTX_MODE == _DEVCTX_IDENTICAL else "MojolearnRfStoreFastV3"
comptime RF_STORE = SharedSlot[DeviceStore, _RF_STORE_NAME, 3]


def rf_store_ctx() raises -> DeviceContext:
    """The context the store's buffers belong to (the fits' context)."""
    return process_ctx[_DEVCTX_SLOT]()


def rf_store_rows_x(ctx: DeviceContext, store_id: Int, idx_addr: Int, n_rows: Int, n_cols: Int) raises -> DeviceBuffer[DT]:
    """XF_FIT_ROWS's X: rows `idx` (`n_rows` host int64 words at `idx_addr`)
    of the store slot `store_id` (row-major, `n_cols` words a row) taken on
    the device, as the column-major plane a row-major upload of those rows
    makes. The taken slot is freed before return (also on a raise)."""
    if n_rows < 1 or n_cols < 1:
        raise Error("rf_fit_rows: invalid shape")
    var store = RF_STORE.get_or_create_ptr()
    var taken = store[].take_rows(ctx, store_id, n_cols, idx_addr, n_rows)
    var dx: DeviceBuffer[DT]
    try:
        var raw = store[]._held(taken, n_rows * n_cols)
        dx = forest_x_from_device_rows(ctx, raw, n_rows, n_cols)
        _ = raw^  # the transpose above read it
    except problem:
        store[].free(ctx, taken)
        raise problem^
    store[].free(ctx, taken)
    return dx^
def rf_store_rows_y[LT: DType](ctx: DeviceContext, y_word: Int, idx_addr: Int, n_rows: Int,
                               dst: DeviceBuffer[LT]) raises:
    """XF_FIT_ROWS's labels (lane vdf2-tail2): a NEGATIVE `params.y` word
    (THE FOLD X WORD numbering, core/fold_x_word.mojo) names the store slot
    of the WHOLE base's labels (one 4-byte word a row: int32 codes or float32
    targets, put once per scope under the member's `y_pin`); rows `idx`
    (`n_rows` host int64 words at `idx_addr`) are taken on the device and
    copied into `dst` as their bytes (the same words the host gather
    uploaded). The taken slot is freed before return (also on a raise)."""
    if y_word >= 0:
        raise Error("rf_fit_rows: the label word names no store slot")
    if n_rows < 1:
        raise Error("rf_fit_rows: invalid shape")
    var store = RF_STORE.get_or_create_ptr()
    var taken = store[].take_rows(ctx, fold_x_slot(y_word), 1, idx_addr, n_rows)
    try:
        var raw = store[]._held(taken, n_rows)
        var view = DeviceBuffer[LT](
            ctx, MutPointer[Scalar[LT], MutAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr())), n_rows,
            owning=False,
        )
        ctx.enqueue_copy(dst_buf=dst.create_sub_buffer[LT](0, n_rows), src_buf=view)
        ctx.synchronize()
        _ = view^
        _ = raw^  # the copy above read the taken rows
    except problem:
        store[].free(ctx, taken)
        raise problem^
    store[].free(ctx, taken)


comptime CLT = DType.int32
comptime RLT = DType.float32
comptime ClsObj = ClassificationObjectiveFunction[DT, CLT, ClassificationBin]
comptime WeightedClsObj = ClassificationObjectiveFunction[
    DT, CLT, WeightedClassificationBin
]
comptime RegObj = RegressionObjectiveFunction[DT, RLT, RegressionBin]
comptime WeightedRegObj = RegressionObjectiveFunction[DT, RLT, WeightedRegressionBin]
from ensemble.forest_export_run import ForestExportRegistry
from ensemble.forest_export_binding_impl import (
    validate_forest_export_destinations, forest_export_counts_address, forest_export_gains_address,
    forest_export_moments_address,
)
from ensemble.forest_export_binding_impl import forest_export_missing_address  # lane w1101
from ensemble.missing_side import forest_model_missing  # lane w1101b
from ensemble.device_missing import ForestMissingScan, forest_refuse_infinity  # lane w1101: a NaN from an infinity
from ensemble.mojolearn_rf_impl import rf_export_trees_into


# The slots of `params` and their order: ensemble/rf_fit_options.mojo `N_RF_FIT_PARAMS` (imported below).

# DEVIATION 407 (2026-08-23, RF lane). THE CRITERION SELECTOR CROSSES THE
# PYTHON BOUNDARY.
# THEIRS: `randomforest_common.pyx:104-151` maps the strings
# 'gini'/'entropy'/'mse'/'poisson'/'gamma'/'inverse_gaussian' (and the
# digits '0'..'7') onto `CRITERION`, refuses MAE by NotImplementedError, and
# passes the enumerator down as `split_criterion`; nothing in their python
# layer checks that the enumerator suits the LABEL TYPE. The C++ `default:`
# arm of `GainPerSplit` (`objectives.cuh:132-136`, `:331-338`) returns
# `-max()` for every candidate, so a regression enumerator handed to the
# classifier (or vice versa) fits a forest of STUMPS without a word.
# OURS: the wrapper maps sklearn-shaped names onto the same enumerators
# (`bindings/mojolearn/randomforest.py::_CLS_CRITERIA` / `_REG_CRITERIA`)
# and each fit binding REFUSES BY NAME an enumerator its objective has no
# arm for -- a silent stump is the "reached but inert" failure class
# `ensemble/checks/criteria_check.mojo` arm A/B exists to catch, and
# the Python surface must not reopen it. Until this deviation the binding
# hardcoded GINI / MSE and the wrapper refused every other name; that text
# is gone.


from core.hostptr import f32_ptr as _f32_ptr, f64_ptr as _f64_ptr, i32_ptr as _i32_ptr


def _cls_criteria() -> List[Int]:
    """The enumerators `ClassificationObjectiveFunction.GainPerSplit` has
    an arm for (`objectives.cuh:132-136`)."""
    return [GINI, ENTROPY]


def _reg_criteria() -> List[Int]:
    """The enumerators `RegressionObjectiveFunction.GainPerSplit` has an
    arm for (`objectives.cuh:331-338`); MAE is enumerated but armless,
    theirs and ours."""
    return [MSE, POISSON, GAMMA, INVERSE_GAUSSIAN]


def _check_criterion(
    who: String, criterion: Int, allowed: List[Int]
) raises:
    """DEVIATION 407: refuse an enumerator the objective has no arm for."""
    for i in range(len(allowed)):  # small-loop(allowed: at most four criterion enumerators): parameter validation, not data
        if allowed[i] == criterion:
            return
    var names = String("")
    for i in range(len(allowed)):  # small-loop(allowed: at most four criterion enumerators): error message names, not data
        if i > 0:
            names += "/"
        names += criterion_name(allowed[i])
    raise Error(
        who
        + ": split criterion "
        + criterion_name(criterion)
        + " ("
        + String(criterion)
        + ") does not apply to this kind of forest; pass one of "
        + names
    )


# TOMBSTONE: MOJOLEARN_RF_FAST_BATCH16K (DROPPED-noise) deleted 2026-10-03 by 288809ef8; code recoverable at 288809ef8^.
# Restore: git apply experiments/removed/MOJOLEARN_RF_FAST_BATCH16K.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_RF_FAST_BATCH32K (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 1f8a4570c6.
# Restore: git apply experiments/removed/MOJOLEARN_RF_FAST_BATCH32K.patch; record in docs/TOMBSTONES.md.

def _rf_batch_size(params: ForestFitArgs) raises -> Int:
    """Slot 15."""
    return params.i(15)


from ensemble.rf_fit_options import (  # slots 16 and 17, the CPU column's too
    N_RF_FIT_PARAMS, rf_max_leaf_nodes as _rf_max_leaf_nodes, rf_min_weight_fraction as _rf_min_weight_fraction,
    rf_params_len_ok as _rf_params_len_ok,
)


def rf_tree_rows(
    rf_params: RF_params, n_rows: Int, weighted: Bool = False, weight_total: Float64 = 0.0,
    weight_max: Float64 = 0.0,
) -> TreeRows:
    """How this fit's trees take their rows (ensemble/label_scale.mojo).
    `weighted`: row weights that are not all 1 reach the fit; they steer a
    bootstrap's draw, or enter the bins without one. `weight_max`: the
    largest weight (with a bootstrap, the fit's own scan of them)."""
    var draws = 0
    if rf_params.bootstrap:
        draws = n_sampled_rows_for(True, rf_params.max_samples, n_rows)
    return TreeRows(
        draws, weighted and rf_params.bootstrap, weight_total,
        weighted and not rf_params.bootstrap, weight_max,
    )


def rf_device_label_scale(
    ctx: DeviceContext, mut dy: DeviceBuffer[DType.float32], mut dsw: DeviceBuffer[DType.float32], n_rows: Int,
    how: TreeRows,
) raises -> Float64:
    """`rf_label_scale` (ensemble/label_scale.mojo) for the `n_rows` targets
    `dy` (weights `dsw`, read when the bootstrap draws by them) on the
    device: one blocked sum and its one drain in every case; a bootstrap
    adds the largest |y|'s launch ahead of it, one drawn by weight also the
    |w y| launch. The host column's is `rf_host_label_scale`."""
    if how.by_weight:
        return rf_label_scale(device_weight_drawn_bounds(ctx, dy, dsw, n_rows), n_rows, how)
    return rf_label_scale(device_label_bounds(ctx, dy, n_rows, how.draws > 0), n_rows, how)


def _rf_fold_min_weight_count(
    mut rf_params: RF_params, frac: Float64, n_rows: Int
):
    """scikit-learn's `min_weight_leaf = frac * total weight` on a COUNT
    objective (no row weights reach the bins: unweighted, all-unit, or
    weighted bootstrap, where the weights drive the draw and every drawn
    row counts once). A tree's total weight is then its row count -- the
    bootstrap draw `n_sampled_rows_for` sizes, else n_rows -- and an
    integer child count c satisfies c >= frac * total exactly when
    c >= ceil(frac * total), so the bound is `min_samples_leaf` raised to
    that ceiling. frac == 0 leaves the params, and every bit, unchanged."""
    if not (frac > 0.0):
        return
    var n_tree = n_sampled_rows_for(
        rf_params.bootstrap,
        rf_params.max_samples if rf_params.bootstrap else Float32(1.0),
        n_rows,
    )
    var bound = frac * Float64(n_tree)
    var need = Int(bound)
    if Float64(need) < bound:
        need += 1
    if need > Int(rf_params.tree_params.min_samples_leaf):
        rf_params.tree_params.min_samples_leaf = Int32(need)


def _rf_min_weight_leaf(frac: Float64, weight_total: Float64) -> Float32:
    """scikit-learn's `min_weight_leaf` on a WEIGHTED objective (no
    bootstrap, non-unit row weights): `frac * total weight`, read by the
    weighted bins' `GainPerSplit` (`ObjectiveLike.SetMinWeightLeaf`)."""
    if not (frac > 0.0):
        return Float32(0)
    return Float32(frac * weight_total)


def _rf_drop_zero_weight_rows[LT: DType](
    ctx: DeviceContext,
    mut dx: DeviceBuffer[DT],
    mut dy: DeviceBuffer[LT],
    mut dsw: DeviceBuffer[DT],
    n_rows: Int,
    n_cols: Int,
) raises -> Int:
    """lane sk-weq-trees: scikit-learn's tree splitter keeps only the rows
    whose sample_weight is not zero (`_splitter.pyx`, `Splitter.init`), so a
    zero-weight row must shape nothing -- not the quantile edges (computed
    from every row of `dx`), not a node's row count. Called on a weighted
    fit without bootstrap whose weights are not all 1.0: the kept rows are
    found and gathered ON THE DEVICE (`core/weight_compact_device`) into new
    column-major X, labels and weights, which replace the caller's (lane
    vdf2-tail2: the kept weights no longer come home; every reader takes
    the device weights). Returns the
    kept row count; n_rows (and every buffer untouched) when no weight is
    zero, so such a fit keeps every bit."""
    var rows = ctx.enqueue_create_buffer[DType.int32](n_rows)
    var kept = device_nonzero_weight_rows(ctx, dsw, n_rows, rows)
    if kept >= n_rows or kept <= 0:
        _ = rows^
        return n_rows
    var cx = device_gather_rows_colmajor(ctx, dx, n_rows, n_cols, rows, kept)
    var cy = device_gather_rows[LT](ctx, dy, rows, kept)
    var cw = device_gather_rows[DT](ctx, dsw, rows, kept)
    ctx.synchronize()
    _ = rows^
    dx = cx^
    dy = cy^
    dsw = cw^
    return kept


def _rf_weights_into(ctx: DeviceContext, dsw: DeviceBuffer[DT], weights_addr: Int, idx_addr: Int,
                     n_rows: Int) raises:
    """The fit's `n_rows` float32 weights into `dsw` (lane vdf2-tail2): one
    upload from the caller's host words, or, for a NEGATIVE word on
    XF_FIT_ROWS (`idx_addr` the row ids), the fold's rows of the base's
    weights in the image's store taken on the device (`rf_store_rows_y`).
    A negative word of a plain fit (`idx_addr` 0; audit w1090da) names a
    hand-off slot of its own row weights, copied device to device.
    The same words either way."""
    if weights_addr < 0 and idx_addr != 0:
        rf_store_rows_y[DT](ctx, weights_addr, idx_addr, n_rows, dsw)
        return
    _ = _f32_ptr(weights_addr)  # (refuses a null address)
    fold_x_fill(ctx, dsw, weights_addr, n_rows)


def _rf_params_from(params: ForestFitArgs, criterion: Int) raises -> RF_params:
    """Slots 3-15 into `RF_params`, read under the GIL."""
    return RF_params(
        n_trees=Int32(params.i(3)),
        bootstrap=params.i(11) != 0,
        max_samples=Float32(params.f(12)),
        seed=UInt64(params.i(13)),
        n_streams=Int32(params.i(14)),
        tree_params=DecisionTreeParams(
            max_depth=Int32(params.i(4)),
            max_leaves=Int32(params.i(5)),
            max_features=Float32(params.f(6)),
            max_n_bins=Int32(params.i(7)),
            min_samples_leaf=Int32(params.i(8)),
            min_samples_split=Int32(params.i(9)),
            split_criterion=criterion,
            min_impurity_decrease=Float32(params.f(10)),
            max_batch_size=Int32(_rf_batch_size(params)),
            max_leaf_nodes=Int32(_rf_max_leaf_nodes(params)),
        ),
    )


comptime RFExportTrees = List[TreeMetaDataNode[DT]]


# V2 (lane fx-gil, 2026-11-25): the registry gained its lock word.
# V6 / 5 (lane w1101): the kept trees gained `missing_left` (TreeMetaDataNode), the entry `missing`.
comptime RF_EXPORTS = SharedSlot[ForestExportRegistry[RFExportTrees], ("MojolearnRFFitExportIdenticalV6" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnRFFitExportFastV6"), 5]


def _retain_rf_handle(var trees: RFExportTrees, notices: Int) raises -> Int:
    if not len(trees):
        raise Error("cannot export an empty fitted RF")
    var nodes = 0
    var outputs = Int(trees[0].num_outputs)
    var n_fitted = len(trees)
    for t in range(n_fitted):  # small-loop(n_fitted: fitted trees, one node count each): export shape bookkeeping, no row or node data
        var tree_nodes = len(trees[t].sparsetree)
        nodes += tree_nodes
        if Int(trees[t].num_outputs) != outputs or len(trees[t].vector_leaf) != tree_nodes * outputs:
            raise Error("fitted RF leaf storage differs from export dimensions")
    var count = len(trees)
    # The third word is the fit's notice mask (`ensemble/rf_notices.mojo`):
    # the public fit raises those notices as Python warnings.
    var meta: List[Int64] = [Int64(count), Int64(outputs), Int64(notices)]
    var missing = len(trees[0].missing_left) > 0  # the fit's X held a NaN
    return RF_EXPORTS.get_or_create_ptr()[].insert_native(trees^, count, nodes, outputs, meta^, missing)


def _rf_export_into_native(id: Int, dst: List[Int], trees: Int, nodes: Int, outputs: Int) raises:
    """XF_EXPORT_INTO: the kept fit into the caller's five arrays (and, given a sixth, each node's count)."""
    var registry = RF_EXPORTS.get_or_create_ptr()
    registry[].validate(id, trees, nodes, outputs)
    validate_forest_export_destinations(dst[0], dst[1], dst[2], dst[3], dst[4])
    var kp = forest_export_counts_address(dst)
    var gp = forest_export_gains_address(dst)  # (lane w520-s4a) the split gains, given a seventh array
    var mp = forest_export_moments_address(dst)  # (lane w520-s4a) tree_'s node moments, given an eighth
    var xp = forest_export_missing_address(dst)  # (lane w1101) the missing sides of a fit whose X held NaN, a ninth
    var op = _i32_ptr(dst[0])
    var cp = _i32_ptr(dst[1])
    var tp = _f32_ptr(dst[2])
    var lp = _i32_ptr(dst[3])
    # THE LOCK (ensemble/forest_export_run.mojo): the entry is taken out, read with
    # no lock held and put back on every path.
    var entry = registry[].take(id)
    var failed = False
    var words = String("")
    try:
        rf_export_trees_into(entry.model, op, cp, tp, lp, dst[4], entry.outputs, kp, gp, mp, xp)
    except problem:
        failed = True
        words = String(problem)
    registry[].put_back(id, entry^)
    if failed:
        raise Error(words)


# ---------------------------------------------------------------------------
# THE DATA SESSION (trees-apple3). A boosted ensemble (DART, AdaBoost) fits
# one small forest per member on the SAME X: each member's fit scanned X for
# NaN, copied it into a pinned stage and uploaded it again (M4 Pro, 1M x 16:
# about 10 ms of a 30 ms member fit). A session does that once. Its member
# fits are `fit_forest_prepared` on the staged X: the same kernels on the
# same bytes, so a member's forest is the forest `rf_*_fit` returns.
# `share_tables` also keeps the first member's quantile table and binned
# dataset for the later members. Their quantile SAMPLE is then the first
# member's (the sample is drawn with the fit's seed), so the later members'
# bins differ from their own fits': a FAST-only option with a quality check.
# One thread uses a session at a time.
struct RfDataSession(Movable):
    var id: Int
    var dx: DeviceBuffer[DT]
    var n_rows: Int
    var n_cols: Int
    var host_x: Int
    var share_tables: Bool
    var prep: List[ForestPrep]
    # AdaBoost's resident state (`rf_ada_open`), at most one; dropped with
    # the session (lane n5-prophet-adaboost-loops)
    var ada: List[AdaState]

    def __init__(
        out self,
        id: Int,
        var dx: DeviceBuffer[DT],
        n_rows: Int,
        n_cols: Int,
        host_x: Int,
        share_tables: Bool,
    ):
        self.id = id
        self.dx = dx^
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.host_x = host_x
        self.share_tables = share_tables
        self.prep = List[ForestPrep]()
        self.ada = List[AdaState]()


struct RfSessionRegistry(Defaultable, Movable):
    """The open data sessions. THE LOCK (lane mf-ada2, 2026-11-23): the
    registry was serialized by the GIL, so a data session operation refused a
    caller that held none. `lock` (one word in heap storage, so its address
    is stable) now guards `sessions` and `next_id` for ONE list step (mint
    and keep, lease, prep swap, AdaBoost state, retire); an operation takes
    the session's buffer HANDLES (reference counted, the device memory is
    shared) and its scalars under the lock and fits, uploads and launches
    with no lock and no GIL (hazard B). Every step is one of the `rf_session_*`
    functions below, which reach the fields through the slot pointer after
    the lock is taken; nothing reads `sessions` elsewhere. One thread uses
    a session at a time (one ensemble fit); different sessions run in
    parallel."""
    var lock: List[Int64]
    var sessions: List[RfDataSession]
    var next_id: Int

    def __init__(out self):
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.sessions = List[RfDataSession]()
        self.next_id = 1


# Layout version 2 (lane mf-ada2: the lock word).
comptime RF_SESSIONS = SharedSlot[RfSessionRegistry, ("MojolearnRFDataSessionIdenticalV2" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnRFDataSessionFastV2"), 2]


def _rf_sessions_word() raises -> MutPointer[Int64, MutUntrackedOrigin]:
    var reg = RF_SESSIONS.get_or_create_ptr()
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(reg[].lock.unsafe_ptr()))


def _rf_session_index(id: Int) raises -> Int:
    """The index of session `id`; the caller holds the lock."""
    var reg = RF_SESSIONS.get_or_create_ptr()
    for i in range(len(reg[].sessions)):  # small-loop(sessions: open data sessions of this process): handle lookup, not data
        if reg[].sessions[i].id == id:
            return i
    raise Error("unknown or closed forest data session handle")


struct RfSessionLease(Movable):
    """A session's buffer handle and scalars, taken under the lock (the
    device memory is shared with the session; the registry is not indexed
    while the lease is used). `prep` holds the session's swapped-out
    prepared tables when the lease asked for them; `rf_session_restore_prep`
    gives them back."""
    var dx: DeviceBuffer[DT]
    var n_rows: Int
    var n_cols: Int
    var host_x: Int
    var share_tables: Bool
    var prep: List[ForestPrep]

    def __init__(out self, var dx: DeviceBuffer[DT], n_rows: Int, n_cols: Int, host_x: Int, share_tables: Bool,
                 var prep: List[ForestPrep]):
        self.dx = dx^
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.host_x = host_x
        self.share_tables = share_tables
        self.prep = prep^


def rf_session_keep(var session: RfDataSession) raises -> Int:
    """A staged session kept under a new handle; the handle."""
    var reg = RF_SESSIONS.get_or_create_ptr()
    var word = _rf_sessions_word()
    shared_slot_lock(word)
    var id = reg[].next_id
    reg[].next_id += 1
    session.id = id
    reg[].sessions.append(session^)
    shared_slot_unlock(word)
    return id


def rf_session_lease(id: Int, take_prep: Bool) raises -> RfSessionLease:
    """Session `id`'s handle and scalars (and, with `take_prep`, its prepared
    tables, swapped out), under the lock."""
    var reg = RF_SESSIONS.get_or_create_ptr()
    var word = _rf_sessions_word()
    shared_slot_lock(word)
    try:
        var si = _rf_session_index(id)
        var prep = List[ForestPrep]()
        if take_prep:
            swap(prep, reg[].sessions[si].prep)
        ref s = reg[].sessions[si]
        return RfSessionLease(s.dx.copy(), s.n_rows, s.n_cols, s.host_x, s.share_tables, prep^)
    finally:
        shared_slot_unlock(word)


def rf_session_retire(id: Int) raises -> RfDataSession:
    """Session `id` leaves the registry (the close drains and drops it)."""
    var reg = RF_SESSIONS.get_or_create_ptr()
    var word = _rf_sessions_word()
    shared_slot_lock(word)
    try:
        var si = _rf_session_index(id)
        return reg[].sessions.pop(si)
    finally:
        shared_slot_unlock(word)


def rf_session_set_ada(id: Int, n: Int, mut made: List[AdaState]) raises:
    """Session `id`'s AdaBoost state replaced by the one in `made` (staged
    with no lock); `n` must be the session's row count."""
    var reg = RF_SESSIONS.get_or_create_ptr()
    var word = _rf_sessions_word()
    shared_slot_lock(word)
    try:
        var si = _rf_session_index(id)
        if reg[].sessions[si].n_rows != n:
            raise Error("rf_ada_open: n must be the session's row count")
        reg[].sessions[si].ada = List[AdaState]()
        reg[].sessions[si].ada.append(made.pop())
    finally:
        shared_slot_unlock(word)


def rf_session_rows(id: Int) raises -> Int:
    """Session `id`'s row count, under the lock."""
    var reg = RF_SESSIONS.get_or_create_ptr()
    var word = _rf_sessions_word()
    shared_slot_lock(word)
    try:
        return reg[].sessions[_rf_session_index(id)].n_rows
    finally:
        shared_slot_unlock(word)


def _session_shape_check(
    name: String, session_rows: Int, session_cols: Int,
    n_rows: Int, n_cols: Int,
) raises:
    if session_rows != n_rows or session_cols != n_cols:
        raise Error(
            name
            + ": params name "
            + String(n_rows)
            + " x "
            + String(n_cols)
            + ", the session holds "
            + String(session_rows)
            + " x "
            + String(session_cols)
        )


def _rf_session_restore_prep(session_id: Int, mut prep: List[ForestPrep]) raises:
    """Hand a member fit's swapped-out prep back to its session, if the
    session is still open (a closed session simply drops it), under the
    registry's lock."""
    var reg = RF_SESSIONS.get_or_create_ptr()
    var word = _rf_sessions_word()
    shared_slot_lock(word)
    for i in range(len(reg[].sessions)):  # small-loop(sessions: open data sessions of this process): handle lookup, not data
        if reg[].sessions[i].id == session_id:
            swap(prep, reg[].sessions[i].prep)
            break
    shared_slot_unlock(word)


def _u64_ptr(addr: Int) raises -> MutPointer[UInt64, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("mojolearn: null float64 buffer address")
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr)


def _ada_state_of(session_id: Int, k_needed: Bool, name: String) raises -> AdaState:
    """A copy of the session's AdaBoost state (buffer handles: the device
    memory is shared), taken under the registry's lock (hazard B)."""
    var reg = RF_SESSIONS.get_or_create_ptr()
    var word = _rf_sessions_word()
    shared_slot_lock(word)
    try:
        var si = _rf_session_index(session_id)
        if len(reg[].sessions[si].ada) != 1:
            raise Error(name + ": the session holds no AdaBoost state (rf_ada_open first)")
        ref st = reg[].sessions[si].ada[0]
        if (st.k >= 2) != k_needed:
            raise Error(name + ": the session's AdaBoost state is the other estimator's")
        return AdaState(st.n, st.k, st.w.copy(), st.codes.copy(), st.values.copy(), st.cw.copy(), st.has_cw)
    finally:
        shared_slot_unlock(word)


def _rf_predict_native(model: List[Int], x_addr: Int, out_addr: Int, n_rows: Int, n_cols: Int, n_trees: Int,
                       num_outputs: Int, regression: Bool) raises -> Int:
    """The sequential vote (XF_PREDICT; lane calltable-forest): classifier
    probabilities through the IMPLEMENTED `predict_proba` (`predict` stopped
    one line early, per its docstring), or with `regression` the regressor's
    values through the IMPLEMENTED `RandomForest.predict` (output 0 of a
    one-output vote). Model arrays are int32/float32 as `_forest_out_trees`
    laid them out; `x` is ROW-major; `out` receives n_rows * num_outputs
    float32. The wrapper's argmax over the probabilities IS cuML's
    `predict`. Returns rows written."""
    var name = String("rf_predict_reg") if regression else String("rf_predict_proba")
    if regression:
        if n_trees < 1 or num_outputs != 1:
            raise Error("rf_predict_reg: n_trees must be >= 1 and num_outputs must be 1")
    elif n_trees < 1 or num_outputs < 2:
        raise Error("rf_predict_proba: n_trees must be >= 1 and num_outputs >= 2")
    var offsets_p = _i32_ptr(model[0])
    var colid_p = _i32_ptr(model[1])
    var quesval_p = _f32_ptr(model[2])
    var left_p = _i32_ptr(model[3])
    var leaves_p = _f32_ptr(model[4])
    _ = _f32_ptr(x_addr)
    _ = _f32_ptr(out_addr)
    # cpu-gpu-cleanup t-forest: the `sequential` engine runs on the device.
    # The host walk (`ensemble/forest_host_predict.mojo`'s `rf_host_predict`,
    # DEVIATION 2900) is the CPU-only install's (`_mojolearn_rf_host`); here
    # the same arithmetic -- zero, add every tree's leaf in increasing tree
    # order, divide by `n_trees` -- is `forest_ordered_kernel`, one thread
    # per (row, output), through a one-call ordered snapshot.
    if n_rows == 0:
        return 0
    return _rf_predict_ordered(
        name, offsets_p, colid_p, quesval_p, left_p, leaves_p,
        x_addr, out_addr, n_rows, n_cols, n_trees, num_outputs,
        forest_model_missing(model),
    )


def _rf_predict_ordered(
    name: String,
    offsets_p: MutPointer[Int32, MutUntrackedOrigin],
    colid_p: MutPointer[Int32, MutUntrackedOrigin],
    quesval_p: MutPointer[Float32, MutUntrackedOrigin],
    left_p: MutPointer[Int32, MutUntrackedOrigin],
    leaves_p: MutPointer[Float32, MutUntrackedOrigin],
    x_address: Int,
    out_address: Int,
    n_rows: Int,
    n_cols: Int,
    n_trees: Int,
    num_outputs: Int,
    missing: Bool = False,
) raises -> Int:
    """The `sequential` engine on the device: the flat model goes into an
    ordered resident snapshot (`forest_ordered_kernel`: increasing-tree
    association, the host walk's fold), the borrowed rows are predicted into
    the borrowed output, and the snapshot is released. The GIL stays held,
    as `forest_inference_binding` requires for the registry. `missing` (lane w1101b): the model is a MISSING model
    (ensemble/missing_side.mojo `forest_model_missing`): the one-call snapshot is a MISSING snapshot."""
    var n_nodes = Int(offsets_p[unsafe_offset=n_trees])
    if Int(offsets_p[unsafe_offset=0]) != 0 or n_nodes < n_trees:
        raise Error(name + ": tree_offsets must start at 0 and hold at least one node per tree")
    if n_nodes > 2147483647 // num_outputs:
        raise Error(name + ": node/output count exceeds Int32")
    # one memcpy per array (no per-node host loop); the snapshot uploads once
    var offsets = list_i32(offsets_p, n_trees + 1)
    var columns = list_i32(colid_p, n_nodes)
    var thresholds = list_f32(quesval_p, n_nodes)
    var left = list_i32(left_p, n_nodes)
    var leaves = list_f32(leaves_p, n_nodes * num_outputs)
    var handle = resident_prepare[True](
        offsets, columns, thresholds, left, leaves, n_cols, num_outputs, True, missing
    )
    try:
        resident_predict_into[True](
            handle,
            _f32_ptr(x_address).unsafe_origin_cast[MutAnyOrigin](),
            _f32_ptr(out_address).unsafe_origin_cast[MutAnyOrigin](),
            n_rows, n_cols, num_outputs, True,
        )
    except e:
        resident_release[True](handle)
        raise e
    resident_release[True](handle)
    return n_rows


def _rf_weighted_session_fit(
    session_dx: DeviceBuffer[DT],
    yp: MutPointer[Int32, MutUntrackedOrigin],
    var weights: List[Float32],
    n_rows: Int,
    n_cols: Int,
    n_classes: Int,
    var rf_params: RF_params,
    mw_frac: Float64,
    mut prep: List[ForestPrep],
    share_tables: Bool,
    host_x: Int,
    mut weight_total: Float64,
) raises -> RandomForestMetaData[DT, CLT]:
    """The GIL-released body of `rf_classifier_fit_weighted_session_binding`
    over the session X handle the binding took under the GIL."""
    var forest: RandomForestMetaData[DT, CLT]
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dxv = session_dx.create_sub_buffer[DT](
        0, n_rows * n_cols
    )
    var hy = ctx.enqueue_create_host_buffer[CLT](n_rows)
    ctx.synchronize()
    unsafe_memcpy(dest=hy.unsafe_ptr(), src=yp, count=n_rows)
    var dy = ctx.enqueue_create_buffer[CLT](n_rows)
    ctx.enqueue_copy(dst_buf=dy, src_ptr=hy.unsafe_ptr())
    var dsw = ctx.enqueue_create_buffer[DT](max(1, len(weights)))
    ctx.synchronize()
    ctx.enqueue_copy(dst_buf=dsw, src_ptr=weights.unsafe_ptr())
    var wscan = device_scan_weights(ctx, dsw, n_rows)
    if wscan.bad:
        raise Error("class weights must be finite and nonnegative")
    if wscan.total <= 0:
        raise Error("class weights must have positive total")
    # sk-weq-trees: zero-weight rows leave the fit (no bootstrap), as in
    # `_rf_classifier_fit`. The member then fits its OWN compacted X
    # with its own quantile table (`fit_forest`), never the session's
    # shared one (built from every row); a member without a zero weight
    # keeps the session path and every bit.
    var n_fit = n_rows
    if not rf_params.bootstrap and not wscan.all_unit:
        n_fit = _rf_drop_zero_weight_rows[CLT](
            ctx, dxv, dy, dsw, n_rows, n_cols
        )
        if n_fit < n_rows:
            wscan = device_scan_weights(ctx, dsw, n_fit)
    weight_total = wscan.total
    # lane vdf2-tail2: the device weights say whether weights act (no host list)
    var use_w = not wscan.all_unit
    if n_fit < n_rows:
        if use_w:
            var cscale = choose_scale(weight_total, n_fit)
            if cscale < Float64(1.1754943508222875e-38) or cscale > Float64(3.4028234663852886e38):
                raise Error("class weights exceed Float32 fixed-point scale range")
            forest = fit_forest[WeightedClsObj](
                ctx, dxv, dy, dsw, n_fit, n_cols, n_classes, rf_params,
                BinScales(Float32(1), Float32(cscale)),
                weights_on_device=use_w, host_x_addr=0,
                min_weight_leaf=_rf_min_weight_leaf(mw_frac, weight_total),
                notices_to_stderr=False,
            )
        else:
            _rf_fold_min_weight_count(rf_params, mw_frac, n_fit)
            forest = fit_forest[ClsObj](
                ctx, dxv, dy, dsw, n_fit, n_cols, n_classes, rf_params,
                weights_on_device=use_w, host_x_addr=0,
                notices_to_stderr=False,
            )
    elif use_w and not rf_params.bootstrap:
        var scale = choose_scale(weight_total, n_rows)
        if scale < Float64(1.1754943508222875e-38) or scale > Float64(3.4028234663852886e38):
            raise Error("class weights exceed Float32 fixed-point scale range")
        var scales = BinScales(Float32(1), Float32(scale))
        forest = fit_forest_prepared[WeightedClsObj](
            ctx, dxv, dy, dsw, n_rows, n_cols, n_classes, rf_params,
            prep, share_tables, scales, weights_on_device=use_w,
            host_x_addr=host_x,
            min_weight_leaf=_rf_min_weight_leaf(mw_frac, weight_total),
            notices_to_stderr=False,
        )
    else:
        _rf_fold_min_weight_count(rf_params, mw_frac, n_rows)
        forest = fit_forest_prepared[ClsObj](
            ctx, dxv, dy, dsw, n_rows, n_cols, n_classes, rf_params,
            prep, share_tables, weights_on_device=use_w,
            host_x_addr=host_x,
            notices_to_stderr=False,
        )
    ctx.synchronize()
    _ = dxv^
    _ = dy^
    _ = dsw^
    _ = hy^
    _ = ctx^
    _ = weights^
    return forest^


def _rf_ada_classifier_round(
    session_dx: DeviceBuffer[DT],
    state: AdaState,
    n_rows: Int,
    n_cols: Int,
    n_classes: Int,
    var rf_params: RF_params,
    mw_frac: Float64,
    mut prep: List[ForestPrep],
    share_tables: Bool,
    host_x: Int,
    lr: Float64,
    last: Bool,
    stats: MutPointer[Float64, MutUntrackedOrigin],
) raises -> RandomForestMetaData[DT, CLT]:
    """The GIL-released body of `rf_classifier_fit_ada_round_binding`: the
    branches of `_rf_weighted_session_fit` with the weights built on the
    device, then the member's codes and the SAMME step."""
    var forest: RandomForestMetaData[DT, CLT]
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dxv = session_dx.create_sub_buffer[DT](0, n_rows * n_cols)
    var dfull = session_dx.create_sub_buffer[DT](0, n_rows * n_cols)
    # the fit owns its labels (a zero-weight compaction replaces them)
    var dy = ctx.enqueue_create_buffer[CLT](n_rows)
    ctx.enqueue_copy(dst_buf=dy, src_buf=state.codes)
    var dsw = ctx.enqueue_create_buffer[DT](n_rows)
    ada_member_weights(ctx, state, dsw)
    var wscan = device_scan_weights(ctx, dsw, n_rows)
    if wscan.bad:
        raise Error("class weights must be finite and nonnegative")
    if wscan.total <= 0:
        raise Error("class weights must have positive total")
    # sk-weq-trees, as in `_rf_weighted_session_fit`: zero-weight rows
    # leave a fit without bootstrap (lane vdf2-tail2: the kept weights stay
    # on the device; no host weights in a round).
    var n_fit = n_rows
    if not rf_params.bootstrap and not wscan.all_unit:
        n_fit = _rf_drop_zero_weight_rows[CLT](
            ctx, dxv, dy, dsw, n_rows, n_cols
        )
        if n_fit < n_rows:
            wscan = device_scan_weights(ctx, dsw, n_fit)
    var weight_total = wscan.total
    # lane vdf2-tail2: the device weights say whether weights act (no host list)
    var use_w = not wscan.all_unit
    if n_fit < n_rows:
        if use_w:
            var cscale = choose_scale(weight_total, n_fit)
            if cscale < Float64(1.1754943508222875e-38) or cscale > Float64(3.4028234663852886e38):
                raise Error("class weights exceed Float32 fixed-point scale range")
            forest = fit_forest[WeightedClsObj](
                ctx, dxv, dy, dsw, n_fit, n_cols, n_classes, rf_params,
                BinScales(Float32(1), Float32(cscale)),
                weights_on_device=use_w, host_x_addr=0,
                min_weight_leaf=_rf_min_weight_leaf(mw_frac, weight_total),
                notices_to_stderr=False,
            )
        else:
            _rf_fold_min_weight_count(rf_params, mw_frac, n_fit)
            forest = fit_forest[ClsObj](
                ctx, dxv, dy, dsw, n_fit, n_cols, n_classes, rf_params,
                weights_on_device=use_w, host_x_addr=0,
                notices_to_stderr=False,
            )
    elif not wscan.all_unit and not rf_params.bootstrap:
        var scale = choose_scale(weight_total, n_rows)
        if scale < Float64(1.1754943508222875e-38) or scale > Float64(3.4028234663852886e38):
            raise Error("class weights exceed Float32 fixed-point scale range")
        forest = fit_forest_prepared[WeightedClsObj](
            ctx, dxv, dy, dsw, n_rows, n_cols, n_classes, rf_params,
            prep, share_tables, BinScales(Float32(1), Float32(scale)),
            host_x_addr=host_x,
            min_weight_leaf=_rf_min_weight_leaf(mw_frac, weight_total),
            notices_to_stderr=False, weights_on_device=True,
        )
    else:
        _rf_fold_min_weight_count(rf_params, mw_frac, n_rows)
        forest = fit_forest_prepared[ClsObj](
            ctx, dxv, dy, dsw, n_rows, n_cols, n_classes, rf_params,
            prep, share_tables, host_x_addr=host_x,
            notices_to_stderr=False, weights_on_device=not wscan.all_unit,
        )
    # the member's codes of every training row, then the SAMME step on
    # the resident weights
    var nodes = ada_upload_nodes(ctx, forest.trees)
    var dpred = ctx.enqueue_create_buffer[DType.int32](n_rows)
    ada_predict_codes(ctx, nodes, dfull, n_rows, dpred)
    var moved = samme_step_on(ctx, state.w, dpred, state.codes, n_rows, n_classes, lr, last, stats)
    var total = stats[unsafe_offset=3]
    if moved and total > 0:
        ada_rescale(ctx, state, total)
    ctx.synchronize()
    _ = nodes^
    _ = dpred^
    _ = dxv^
    _ = dfull^
    _ = dy^
    _ = dsw^
    _ = ctx^
    return forest^


def _rf_classifier_fit_forest[ROWMAJOR: Bool = False, ROWS: Bool = False](params: ForestFitArgs, mut bt: StageTimes) raises -> RandomForestMetaData[DT, CLT]:
    """The typed body of `_rf_classifier_fit` (wave 8 run split): the checks,
    the uploads and the fit, run by the binding with the GIL released;
    the auxiliary outputs are written here. The binding keeps the fit
    (`_rf_keep_forest`, under the GIL)."""
    var weights_addr = params.weights
    var tree_start = params.tree_start
    var oob_addr = params.oob
    var oob_score_addr = params.score
    var importance_addr = params.importance
    if (oob_addr == 0) != (oob_score_addr == 0):
        raise Error("RF OOB output and score must be requested together")
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_classifier_fit: params must hold "
            + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got "
            + String(len(params))
        )
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var n_classes = params.i(2)
    if n_classes < 2:
        raise Error("rf_classifier_fit: n_classes must be >= 2")
    var xp = _f32_ptr(params.x)
    var yp = _i32_ptr(params.y)
    var crit = params.criterion
    _check_criterion("rf_classifier_fit", crit, _cls_criteria())
    var rf_params = _rf_params_from(params, crit)
    var mw_frac = _rf_min_weight_fraction(params)

    # cpu3-bindings: the weights are one memcpy here; their refusals, the
    # all-ones test and the total run on the device after the upload
    # (`core/weight_scan_device`), not as a host walk over every row.
    # lane vdf2-tail2: the weights are read ON THE DEVICE only (the
    # sampler, the scan, the drop and the objective read `dsw`); no host
    # list. On XF_FIT_ROWS a negative word is the store slot of the base's
    # weights (MemberCall.weights_pin), taken on the device.
    var weight_total = Float64(0)
    var weighted = weights_addr != 0
    var use_w = weighted
    var forest: RandomForestMetaData[DT, CLT]
    # DEVIATION 2510 -- the binding's own stage table (MOJOLEARN_STAGE_TIMES=1
    # only): what this entry point spends OUTSIDE `fit_forest`'s fit_total,
    # host-stamped, so the Python-side residual can be split. No arithmetic.
    var t_s = bt.start()
    var ctx = process_ctx[_DEVCTX_SLOT]()
    bt.stop_host("bind_ctx_create", t_s)
    t_s = bt.start()
    # lane vdf2-tail2: a negative label word on XF_FIT_ROWS is the store
    # slot of the base's codes (taken on the device below: no host labels);
    # (lane w1090d) on a plain fit it is the fit's own codes in a hand-off slot
    var y_dev = params.y < 0
    var hy = ctx.enqueue_create_host_buffer[CLT](1 if y_dev else n_rows)
    ctx.synchronize()
    bt.stop_host("bind_pinned_alloc", t_s)
    t_s = bt.start()
    # DEVIATION 2481: bulk typed copies preserve every input bit while
    # avoiding scalar stores into pinned memory.
    if not y_dev:
        unsafe_memcpy(dest=hy.unsafe_ptr(), src=yp, count=n_rows)
    bt.stop_host("bind_host_copy", t_s)
    t_s = bt.start()
    # cpu-gpu-cleanup t-forest: X goes to the device as the caller's
    # bytes and is transposed there when the caller lent its ROW-major
    # C-order block (ROWMAJOR); the NaN refusal is a device scan
    # (`ensemble/device_layout.mojo`). No host pass over X: the threaded
    # pinned-stage transpose and host NaN scan (DEVIATION 2637) are gone.
    # The builder's host view of X (`host_x_addr`, DEVIATION 2484) is the
    # caller's column-major block when it lent one, else none.
    # XF_FIT_ROWS (ROWS; lane vdf-scope-trees): the rows are taken out of
    # the image's device store on the device and transposed by the same
    # kernel the row-major upload runs: the plane `fit_forest` reads holds
    # the bytes of this upload on the host-gathered rows. No host X.
    var dx: DeviceBuffer[DT]
    comptime if ROWS:
        dx = rf_store_rows_x(ctx, params.session, params.x, n_rows, n_cols)
    else:
        dx = upload_forest_x(ctx, xp, n_rows, n_cols, ROWMAJOR)
    # FAST on Apple (lane apple-fast-rfet-scan): the NaN-and-inf device
    # scan below (ensemble/device_finite.mojo) stands in for this NaN scan.
    # (lane w1101) MISSING VALUES: the scan that refused a NaN here now says whether X holds one (`missing`), and the
    # fit below takes the missing-aware builder for such an X (`fit_forest`'s selection point); an infinity is refused
    # (ensemble/device_missing.mojo), on this arm by one more scan of an X already found to hold a NaN.
    var missing = False
    comptime if not FOREST_DEVICE_FINITE:
        missing = device_has_nan_f32(ctx, dx, n_rows * n_cols)
        if missing:
            forest_refuse_infinity(ctx, dx, n_rows * n_cols)
    var host_x = 0 if (ROWMAJOR or ROWS) else Int(xp)
    # sk-weq-trees: the rows the fit sees (fewer when zero weights drop)
    var n_fit = n_rows
    var dy = ctx.enqueue_create_buffer[CLT](n_rows)
    if y_dev:
        comptime if ROWS:
            rf_store_rows_y[CLT](ctx, params.y, params.x, n_rows, dy)
        else:
            fold_x_fill_i32(ctx, dy, params.y, n_rows)
    else:
        ctx.enqueue_copy(dst_buf=dy, src_ptr=hy.unsafe_ptr())
    # The host weights drive sampling; non-bootstrap objectives read the
    # device weights at original row IDs. Keep both alive through fitting.
    var dsw = ctx.enqueue_create_buffer[DT](max(1, n_rows if weighted else 0))
    comptime if FOREST_DEVICE_FINITE:
        # (lane w1101) the same scan with two flags: an infinity refused, a NaN a missing value
        var fscan = ForestMissingScan(ctx)
        fscan.enqueue(ctx, dx, n_rows * n_cols)
        ctx.synchronize()
        fscan.refuse_infinity()
        missing = fscan.any_nan()
    else:
        ctx.synchronize()
    bt.stop_host("bind_h2d", t_s)
    if weighted:
        _rf_weights_into(ctx, dsw, weights_addr, params.x if ROWS else 0, n_rows)
        var wscan = device_scan_weights(ctx, dsw, n_rows)
        if wscan.bad:
            raise Error("class weights must be finite and nonnegative")
        if wscan.total <= 0:
            raise Error("class weights must have positive total")
        # sk-weq-trees: zero-weight rows leave the fit (no bootstrap);
        # the kept weights are rescanned (all 1.0 after the drop: the
        # count objective, the fit on the repeated rows)
        if not rf_params.bootstrap and not wscan.all_unit:
            n_fit = _rf_drop_zero_weight_rows[CLT](
                ctx, dx, dy, dsw, n_rows, n_cols
            )
            if n_fit < n_rows:
                host_x = 0
                wscan = device_scan_weights(ctx, dsw, n_fit)
                if missing:
                    # (lane w1101) the rows the fit sees decide which builder grows it, as on the host column
                    missing = device_has_nan_f32(ctx, dx, n_fit * n_cols)
        weight_total = wscan.total
        if wscan.all_unit:
            use_w = False
    # cuML randomforest.cuh dispatches weighted objectives only when
    # bootstrap is disabled: sampling already applies bootstrap weights.
    # class_weight='balanced_subsample' weighs each tree's own draws (`fit_forest`'s `tree_balanced`): the weighted
    # objective with a bootstrap, a tree's total weight being its number of draws
    var tree_balanced = params.tree_balanced and rf_params.bootstrap
    if tree_balanced or (use_w and not rf_params.bootstrap):
        var weighed_rows = n_fit
        if tree_balanced:
            weighed_rows = n_sampled_rows_for(True, rf_params.max_samples, n_fit)
            weight_total = Float64(weighed_rows)
        var scale = choose_scale(weight_total, weighed_rows)
        if scale < Float64(1.1754943508222875e-38) or scale > Float64(3.4028234663852886e38):
            raise Error("class weights exceed Float32 fixed-point scale range")
        var scales = BinScales(Float32(1), Float32(scale))
        # (lane w652; audit w652a) MONO_SERVED: the member's fit, the one route handed monotonic_cst
        forest = fit_forest[WeightedClsObj, MONO_SERVED=True, MISSING_SERVED=True](
            ctx, dx, dy, dsw, n_fit, n_cols, n_classes, rf_params,
            scales, weights_on_device=use_w, host_x_addr=host_x, tree_start=tree_start, oob_score=oob_addr != 0, feature_importances=importance_addr != 0,
            tree_importances=params.tree_importance,
            min_weight_leaf=_rf_min_weight_leaf(mw_frac, weight_total),
            notices_to_stderr=False,
            monotonic=params.monotonic,
            missing=missing,
            tree_balanced=tree_balanced,
        )
    else:
        _rf_fold_min_weight_count(rf_params, mw_frac, n_fit)
        forest = fit_forest[ClsObj, MONO_SERVED=True, MISSING_SERVED=True](
            ctx, dx, dy, dsw, n_fit, n_cols, n_classes, rf_params,
            weights_on_device=use_w, host_x_addr=host_x, tree_start=tree_start, oob_score=oob_addr != 0, feature_importances=importance_addr != 0,
            tree_importances=params.tree_importance,
            notices_to_stderr=False,
            monotonic=params.monotonic,
            missing=missing,
        )
    t_s = bt.start()
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = dsw^
    _ = hy^
    bt.stop_host("bind_release_buffers", t_s)
    t_s = bt.start()
    # DEVIATION 1946: THE CONTEXT DIES LAST. Mojo destroys a value at its
    # LAST USE, so without this line `ctx`'s last use is the
    # `synchronize()` above and the five buffers -- two of them PINNED
    # HOST allocations -- are freed against a context that is already
    # gone. `ensemble/checks/rf_ctx_order_probe.mojo` is that ordering
    # in 60 lines with no Python. It is the same class as DEVIATION 1944
    # (a device buffer freed against a context that is not the live one),
    # and it is why the pure-Mojo probe passed where this binding hung:
    # `rf_ctx_probe.mojo::one_fit` takes `ctx` as a BORROWED argument, so
    # the caller's frame keeps it alive past every release.
    _ = ctx^
    bt.stop_host("bind_release_ctx", t_s)
    # (lane w1101) a fit whose X held NaN forms no out-of-bag words here (`fit_forest_prepared`): the caller's
    # buffers stay as it filled them and the forest member runs the pass after the fit, over the stored missing sides
    if oob_addr != 0 and not missing:
        if oob_score_addr == 0 or not forest.has_oob:
            raise Error("RF OOB export requires output and score buffers")
        # T15 native public output boundary: borrowed result buffers, no Python
        # rows/labels/reductions. The forest owns state through this bulk copy.
        # NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.
        var oob_out = MutPointer[Float64,MutUntrackedOrigin](unsafe_from_address=oob_addr)
        unsafe_memcpy(dest=oob_out,src=forest.oob_decision_function_.unsafe_ptr(),count=len(forest.oob_decision_function_))
        MutPointer[Float64,MutUntrackedOrigin](unsafe_from_address=oob_score_addr)[unsafe_offset=0] = forest.oob_score_
    if importance_addr != 0:
        xf_importance_put(params, n_cols, forest.feature_importances_, forest.tree_importances_)
    return forest^


def _rf_regressor_fit_forest[ROWMAJOR: Bool = False, ROWS: Bool = False](params: ForestFitArgs, mut bt: StageTimes) raises -> RandomForestMetaData[DT, RLT]:
    """The typed body of `_rf_regressor_fit` (wave 8 run split): the checks,
    the uploads and the fit, run by the binding with the GIL released;
    the auxiliary outputs are written here. The binding keeps the fit
    (`_rf_keep_forest`, under the GIL)."""
    var tree_start = params.tree_start
    var oob_addr = params.oob
    var oob_score_addr = params.score
    var importance_addr = params.importance
    var weights_addr = params.weights
    var weight_max = params.weight_max
    if (oob_addr == 0) != (oob_score_addr == 0):
        raise Error("RF OOB output and score must be requested together")
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_regressor_fit: params must hold "
            + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got "
            + String(len(params))
        )
    if params.i(2) != 0:
        raise Error("rf_regressor_fit: n_classes (slot 2) must be 0")
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var xp = _f32_ptr(params.x)
    var yp = _f32_ptr(params.y)
    var crit = params.criterion
    _check_criterion("rf_regressor_fit", crit, _reg_criteria())
    var rf_params = _rf_params_from(params, crit)
    if params.rows.given():  # (lane w1397) the trees' own rows
        params.rows.refuse(True, rf_params.bootstrap, oob_addr != 0)
    var mw_frac = _rf_min_weight_fraction(params)
    # sk-edges: the row weights of `rf_regressor_fit_weighted` (0: none), one
    # memcpy as in the classifier; their checks run on the device below.
    # lane vdf2-tail2: the weights are read ON THE DEVICE only (the
    # sampler, the scan, the drop and the objective read `dsw`); no host
    # list. On XF_FIT_ROWS a negative word is the store slot of the base's
    # weights (MemberCall.weights_pin), taken on the device.
    var weight_total = Float64(0)
    var weighted = weights_addr != 0
    var use_w = weighted

    var forest: RandomForestMetaData[DT, RLT]
    # DEVIATION 2510 -- as in the classifier: the binding's own host stamps.
    var t_s = bt.start()
    var ctx = process_ctx[_DEVCTX_SLOT]()
    bt.stop_host("bind_ctx_create", t_s)
    t_s = bt.start()
    # lane vdf2-tail2: a negative label word on XF_FIT_ROWS is the store
    # slot of the base's targets (taken on the device below: no host labels);
    # (lane w1090d) on a plain fit it is the fit's own targets in a hand-off slot
    var y_dev = params.y < 0
    var hy = ctx.enqueue_create_host_buffer[RLT](1 if y_dev else n_rows)
    ctx.synchronize()
    bt.stop_host("bind_pinned_alloc", t_s)
    t_s = bt.start()
    # DEVIATION 2481: bulk typed copies preserve every input bit while
    # avoiding scalar stores into pinned memory.
    if not y_dev:
        copy_f32(yp, hy.unsafe_ptr(), n_rows)
    bt.stop_host("bind_host_copy", t_s)
    t_s = bt.start()
    # cpu-gpu-cleanup t-forest, as in the classifier: device upload,
    # device transpose, device NaN scan.
    # XF_FIT_ROWS (ROWS; lane vdf-scope-trees): the rows are taken out of
    # the image's device store on the device and transposed by the same
    # kernel the row-major upload runs: the plane `fit_forest` reads holds
    # the bytes of this upload on the host-gathered rows. No host X.
    var dx: DeviceBuffer[DT]
    comptime if ROWS:
        dx = rf_store_rows_x(ctx, params.session, params.x, n_rows, n_cols)
    else:
        dx = upload_forest_x(ctx, xp, n_rows, n_cols, ROWMAJOR)
    # FAST on Apple (lane apple-fast-rfet-scan): the NaN-and-inf device
    # scan below (ensemble/device_finite.mojo) stands in for this NaN scan.
    # (lane w1101) MISSING VALUES, as in the classifier: `missing` from the scan that refused a NaN; an infinity refused
    var missing = False
    comptime if not FOREST_DEVICE_FINITE:
        missing = device_has_nan_f32(ctx, dx, n_rows * n_cols)
        if missing:
            forest_refuse_infinity(ctx, dx, n_rows * n_cols)
    var host_x = 0 if (ROWMAJOR or ROWS) else Int(xp)
    # sk-weq-trees: the rows the fit sees (fewer when zero weights drop)
    var n_fit = n_rows
    var dy = ctx.enqueue_create_buffer[RLT](n_rows)
    if y_dev:
        comptime if ROWS:
            rf_store_rows_y[RLT](ctx, params.y, params.x, n_rows, dy)
        else:
            fold_x_fill(ctx, dy, params.y, n_rows)
    else:
        ctx.enqueue_copy(dst_buf=dy, src_ptr=hy.unsafe_ptr())
    var dsw = ctx.enqueue_create_buffer[DT](max(1, n_rows if weighted else 0))
    comptime if FOREST_DEVICE_FINITE:
        # (lane w1101) the same scan with two flags: an infinity refused, a NaN a missing value
        var fscan = ForestMissingScan(ctx)
        fscan.enqueue(ctx, dx, n_rows * n_cols)
        ctx.synchronize()
        fscan.refuse_infinity()
        missing = fscan.any_nan()
    else:
        ctx.synchronize()
    bt.stop_host("bind_h2d", t_s)
    if weighted:
        # the classifier's weight checks and all-unit test, on the device
        _rf_weights_into(ctx, dsw, weights_addr, params.x if ROWS else 0, n_rows)
        # a bootstrap draws by weight: its label scale reads the largest
        # weight (ensemble/label_scale.mojo), in the scan's one drain
        # (lane w1107) and so does a fit whose weights came in a hand-off slot (no store rows): its caller read none
        var lent = not ROWS and weights_addr < 0
        var wscan = device_scan_weights(ctx, dsw, n_rows, want_largest=rf_params.bootstrap or lent)
        if wscan.bad:
            raise Error("sample weights must be finite and nonnegative")
        if wscan.total <= 0:
            raise Error("sample weights must have positive total")
        if lent:
            weight_max = wscan.largest
        # sk-weq-trees: zero-weight rows leave the fit, as in the
        # classifier (`_rf_drop_zero_weight_rows`)
        # (lane w1397) not where each tree names its own rows: their numbers are those of the whole X
        if not rf_params.bootstrap and not wscan.all_unit and not params.rows.given():
            n_fit = _rf_drop_zero_weight_rows[RLT](
                ctx, dx, dy, dsw, n_rows, n_cols
            )
            if n_fit < n_rows:
                host_x = 0
                wscan = device_scan_weights(ctx, dsw, n_fit)
                if missing:
                    # (lane w1101) the rows the fit sees decide which builder grows it, as on the host column
                    missing = device_has_nan_f32(ctx, dx, n_fit * n_cols)
        weight_total = wscan.total
        if rf_params.bootstrap:
            weight_max = wscan.largest
        if wscan.all_unit:
            use_w = False
    # THE LABEL SCALE IS NOT OPTIONAL. `RegressionBin` accumulates
    # `label_sum` in fixed point through `BinScales.label_scale`
    # (DEVIATION 101b), and the host chooses the scale once per fit
    # from the sum of label magnitudes (`fixed_point.choose_scale`).
    # The unit scale TRUNCATES every |label| < 1 to zero, which fits a
    # forest of zero-leaved stumps -- the build gate caught exactly
    # that. The weight plane stays 1.0: unweighted `Weight()` is a
    # count, which is exact.
    # cpu2-l6-bindings: the label magnitude on the device, in the fixed
    # blocked order the host column restates (`core/abs_sum_blocked`)
    # A bootstrap repeats rows (and, with row weights, draws the heavy ones
    # most): its scale bounds the drawn total (ensemble/label_scale.mojo).
    var lscale = rf_device_label_scale(
        ctx, dy, dsw, n_fit, rf_tree_rows(rf_params, n_fit, use_w, weight_total, weight_max)
    )
    # `n_unique_labels` is 1 for regression, exactly what
    # `rf_regressor_fit`'s cuML counterpart passes.
    if use_w and not rf_params.bootstrap:
        # sk-edges: the weighted objective (cuML dispatches it only
        # without bootstrap, as for the classifier). `label_sum` holds
        # label * weight, so its scale bounds sum |y| * max w, which is
        # >= sum |y * w| for non-negative weights; the weight plane takes
        # the classifier's scale from the weight total.
        var wscale = choose_scale(weight_total, n_fit)
        if wscale < Float64(1.1754943508222875e-38) or wscale > Float64(3.4028234663852886e38):
            raise Error("sample weights exceed Float32 fixed-point scale range")
        # (lane w652; audit w652a) MONO_SERVED: the member's fit, the one route handed monotonic_cst
        forest = fit_forest[WeightedRegObj, MONO_SERVED=True, MISSING_SERVED=True, GIVEN_SERVED=True](
            ctx, dx, dy, dsw, n_fit, n_cols, 1, rf_params,
            BinScales(Float32(lscale), Float32(wscale)), weights_on_device=use_w,
            host_x_addr=host_x, tree_start=tree_start, oob_score=oob_addr != 0, feature_importances=importance_addr != 0,
            tree_importances=params.tree_importance,
            min_weight_leaf=_rf_min_weight_leaf(mw_frac, weight_total),
            notices_to_stderr=False,
            monotonic=params.monotonic,
            missing=missing,
            given_rows=params.rows.at, given_each=params.rows.each, given_stride=params.rows.stride,
        )
    else:
        _rf_fold_min_weight_count(rf_params, mw_frac, n_fit)
        forest = fit_forest[RegObj, MONO_SERVED=True, MISSING_SERVED=True, GIVEN_SERVED=True](
            ctx, dx, dy, dsw, n_fit, n_cols, 1, rf_params,
            BinScales(Float32(lscale), Float32(1.0)),
            weights_on_device=use_w,
            host_x_addr=host_x, tree_start=tree_start, oob_score=oob_addr != 0, feature_importances=importance_addr != 0,
            tree_importances=params.tree_importance,
            notices_to_stderr=False,
            monotonic=params.monotonic,
            missing=missing,
            given_rows=params.rows.at, given_each=params.rows.each, given_stride=params.rows.stride,
        )
    t_s = bt.start()
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = dsw^
    _ = hy^
    bt.stop_host("bind_release_buffers", t_s)
    t_s = bt.start()
    # DEVIATION 1946, as in `rf_classifier_fit_binding`: the context
    # outlives every buffer created on it.
    _ = ctx^
    bt.stop_host("bind_release_ctx", t_s)
    # (lane w1101) as in the classifier: a fit whose X held NaN forms no out-of-bag words here
    if oob_addr != 0 and not missing:
        if oob_score_addr == 0 or not forest.has_oob:
            raise Error("RF OOB export requires output and score buffers")
        # T15 native public output boundary: borrowed result buffers, no Python
        # rows/labels/reductions. The forest owns state through this bulk copy.
        # NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.
        var oob_out = MutPointer[Float64,MutUntrackedOrigin](unsafe_from_address=oob_addr)
        unsafe_memcpy(dest=oob_out,src=forest.oob_prediction_.unsafe_ptr(),count=len(forest.oob_prediction_))
        MutPointer[Float64,MutUntrackedOrigin](unsafe_from_address=oob_score_addr)[unsafe_offset=0] = forest.oob_score_
    if importance_addr != 0:
        xf_importance_put(params, n_cols, forest.feature_importances_, forest.tree_importances_)
    return forest^


def _rf_keep_forest[LT: DType](mut forest: RandomForestMetaData[DT, LT], mut bt: StageTimes, t_bind: Int) raises -> Int:
    """The tail both fits shared (wave 8 run split): move the fitted trees
    into the export registry and close the binding's stage table. The
    binding calls it holding the GIL, which serializes the registry."""
    var t_x = bt.start()
    var export_trees = forest.trees^
    forest.trees = RFExportTrees()
    var handle = _retain_rf_handle(export_trees^, forest.notices)
    bt.stop_host("bind_export_retain", t_x)
    bt.stop_host("binding_total", t_bind)
    bt.report()
    return handle


def _rf_dart_member_forest(
    mut dart_x: DeviceBuffer[DT],
    mut dart_target: DeviceBuffer[RLT],
    rows_a: Int,
    cols_a: Int,
    n_rows: Int,
    n_cols: Int,
    n: Int,
    d: Int,
    c: Int,
    mut rf_params: RF_params,
) raises -> RandomForestMetaData[DT, RLT]:
    """The GIL-released body of `_rf_regressor_fit_dart` (wave 8 run split):
    the member's X and target on the DART context and its fit, over the
    session buffer handles the binding took under the GIL."""
    var forest: RandomForestMetaData[DT, RLT]
    var ctx = process_ctx[_DART_CTX]()
    var drows = ctx.enqueue_create_buffer[DType.int32](
        n_rows if rows_a != 0 else 1
    )
    var dcols = ctx.enqueue_create_buffer[DType.int32](
        n_cols if cols_a != 0 else 1
    )
    if rows_a != 0:
        ctx.enqueue_copy(dst_buf=drows, src_ptr=_i32_ptr(rows_a))
    if cols_a != 0:
        ctx.enqueue_copy(dst_buf=dcols, src_ptr=_i32_ptr(cols_a))
    var dx = ctx.enqueue_create_buffer[DT](n_rows * n_cols)
    launch_dart_member_x(
        ctx, dart_x, drows, dcols, dx, d, n_rows, n_cols,
        rows_a != 0, cols_a != 0,
    )
    var dy: DeviceBuffer[RLT]
    if rows_a != 0:
        dy = ctx.enqueue_create_buffer[RLT](n_rows)
        var tsub = dart_target.create_sub_buffer[RLT](
            c * n, n
        )
        launch_dart_member_y(ctx, tsub, drows, dy, n_rows)
        ctx.synchronize()
        _ = tsub^
    else:
        # a device copy of the class plane: the fit owns its labels
        dy = ctx.enqueue_create_buffer[RLT](n_rows)
        var tall = dart_target.create_sub_buffer[RLT](
            c * n, n
        )
        ctx.enqueue_copy(dst_buf=dy, src_buf=tall)
        ctx.synchronize()
        _ = tall^
    var dsw = ctx.enqueue_create_buffer[DT](1)
    # the label scale, as `_rf_regressor_fit` chooses it, on the device
    var scales = BinScales(
        Float32(rf_device_label_scale(ctx, dy, dsw, n_rows, rf_tree_rows(rf_params, n_rows))), Float32(1.0)
    )
    var prep = List[ForestPrep]()
    forest = fit_forest_prepared[RegObj](
        ctx, dx, dy, dsw, n_rows, n_cols, 1, rf_params, prep, False,
        scales,
        notices_to_stderr=False,
    )
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = dsw^
    _ = drows^
    _ = dcols^
    _ = prep^
    _ = ctx^
    return forest^


def _rf_session_rows_forest(
    mut session_dx: DeviceBuffer[DT],
    rp: MutPointer[Int32, MutUntrackedOrigin],
    yp: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_cols: Int,
    src_rows: Int,
    mut rf_params: RF_params,
) raises -> RandomForestMetaData[DT, RLT]:
    """The GIL-released body of `rf_regressor_fit_session_rows_binding`
    (wave 8 run split): the device gather of the rows and the member fit,
    over the session X handle the binding took under the GIL."""
    var forest: RandomForestMetaData[DT, RLT]
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var hrows = ctx.enqueue_create_host_buffer[CLT](n_rows)
    var hy = ctx.enqueue_create_host_buffer[RLT](n_rows)
    ctx.synchronize()
    unsafe_memcpy(dest=hrows.unsafe_ptr(), src=rp, count=n_rows)
    copy_f32(yp, hy.unsafe_ptr(), n_rows)
    var drows = ctx.enqueue_create_buffer[CLT](n_rows)
    ctx.enqueue_copy(dst_buf=drows, src_ptr=hrows.unsafe_ptr())
    # cpu2-l6-bindings: the row-id range refusal on the device, before
    # the gather reads through the ids (one Int32 read back)
    if device_any_index_out_of_range(ctx, drows, n_rows, src_rows):
        raise Error("rf_regressor_fit_session_rows: a row id is outside the session's X")
    var dy = ctx.enqueue_create_buffer[RLT](n_rows)
    ctx.enqueue_copy(dst_buf=dy, src_ptr=hy.unsafe_ptr())
    var dsw = ctx.enqueue_create_buffer[DT](1)
    var dxg = ctx.enqueue_create_buffer[DT](n_rows * n_cols)
    launch_gather_rows_colmajor(
        ctx,
        session_dx,
        drows,
        dxg,
        src_rows,
        n_rows,
        n_cols,
    )
    # cpu2-l6-bindings: the label magnitude on the device, in the fixed
    # blocked order the host column restates (`core/abs_sum_blocked`)
    var scales = BinScales(
        Float32(rf_device_label_scale(ctx, dy, dsw, n_rows, rf_tree_rows(rf_params, n_rows))), Float32(1.0)
    )
    forest = fit_forest[RegObj](
        ctx, dxg, dy, dsw, n_rows, n_cols, 1, rf_params, scales,
        notices_to_stderr=False,
    )
    ctx.synchronize()
    _ = dxg^
    _ = drows^
    _ = dy^
    _ = dsw^
    _ = hrows^
    _ = hy^
    _ = ctx^
    return forest^


def _rf_data_session_stage(
    xp: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_cols: Int,
    row_major: Bool,
    share_tables: Bool,
    mut made: List[RfDataSession],
) raises -> Bool:
    """The GIL-released body of `rf_data_session_open_binding` (wave 8 run
    split): the upload and the finite scan; the staged session goes into
    `made` unless a cell is not finite (returns True then)."""
    var bad = False
    var ctx = process_ctx[_DEVCTX_SLOT]()
    # cpu-gpu-cleanup t-forest: the caller's bytes go to the device as
    # they are, the transpose and the finite scan run there. The session
    # keeps no host copy of X (`host_x` 0: the borrow ends with this
    # call), so a member's OOB pass reads the device plane.
    var dx = upload_forest_x(ctx, xp, n_rows, n_cols, row_major)
    # Lane a8c-device-x-linear-prep-rfe: the scan tests NaN AND infinity
    # (ensemble/device_finite.mojo, bits of the exponent), so the boost
    # meta-estimators' host scan of X before the open
    # (bindings/trees_public_boost_door.mojo, TREES_NONFINITE) is deleted:
    # this one device pass over the upload the session makes anyway is
    # the only test. One synchronize, as the NaN scan had.
    var scan = ForestFiniteScan(ctx)
    scan.enqueue(ctx, dx, n_rows * n_cols)
    ctx.synchronize()
    bad = scan.hflag.unsafe_ptr().unsafe_load(0) != 0
    _ = scan^
    if bad:
        _ = dx^
    else:
        made.append(
            RfDataSession(0, dx^, n_rows, n_cols, 0, share_tables)
        )
    _ = ctx^
    return bad


def _rf_ada_open_stage(
    wp: MutPointer[UInt64, MutUntrackedOrigin],
    ya: Int,
    ca: Int,
    n: Int,
    k: Int,
    mut made: List[AdaState],
) raises:
    """The GIL-released body of `rf_ada_open_binding` (wave 8 run split):
    the AdaBoost state's device buffers, into `made`. Each of the three is host
    words, or (lane w1177) the word of a slot, copied on the device: `wp` one
    of float64 words."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dw = ctx.enqueue_create_buffer[DType.uint64](n)
    if Int(wp) < 0:
        fold_x_fill_at(ctx, dw.create_sub_buffer[DType.float32](0, 2 * n), Int(wp), 0, 2 * n)
    else:
        ctx.enqueue_copy(dst_buf=dw, src_ptr=wp)
    var dc = ctx.enqueue_create_buffer[DType.int32](n if k > 0 else 1)
    var dv = ctx.enqueue_create_buffer[DType.float32](n if k == 0 else 1)
    if k > 0:
        fold_x_fill_i32(ctx, dc, ya, n)
    else:
        fold_x_fill(ctx, dv, ya, n)
    var dcw = ctx.enqueue_create_buffer[DType.float32](n if ca != 0 else 1)
    if ca != 0:
        fold_x_fill(ctx, dcw, ca, n)
    # the borrows end with this call
    ctx.synchronize()
    made.append(AdaState(n, k, dw^, dc^, dv^, dcw^, ca != 0))
    _ = ctx^


def _rf_ada_regressor_round(
    mut session_dx: DeviceBuffer[DT],
    mut state: AdaState,
    n_rows: Int,
    n_cols: Int,
    mut rf_params: RF_params,
    seed: Int,
    round: Int,
    loss: Int,
    lr: Float64,
    last: Bool,
    stats: MutPointer[Float64, MutUntrackedOrigin],
) raises -> RandomForestMetaData[DT, RLT]:
    """The GIL-released body of `rf_regressor_fit_ada_round_binding` (wave 8
    run split): the weighted draw, the gather, the member fit, its
    predictions of the training X and the R2 step, over the session X
    handle and AdaBoost state the binding took under the GIL."""
    var forest: RandomForestMetaData[DT, RLT]
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var drows = ctx.enqueue_create_buffer[CLT](n_rows)
    var dcdf = ctx.enqueue_create_buffer[DType.uint64](n_rows)
    weighted_sample_on(ctx, state.w, n_rows, drows, n_rows, seed, round, dcdf)
    var dxg = ctx.enqueue_create_buffer[DT](n_rows * n_cols)
    launch_gather_rows_colmajor(ctx, session_dx, drows, dxg, n_rows, n_rows, n_cols)
    var dy = ctx.enqueue_create_buffer[RLT](n_rows)
    var dvals = state.values.copy()
    launch_dart_member_y(ctx, dvals, drows, dy, n_rows)
    var dsw = ctx.enqueue_create_buffer[DT](1)
    # the label scale, as `_rf_regressor_fit` chooses it, on the device
    var scales = BinScales(
        Float32(rf_device_label_scale(ctx, dy, dsw, n_rows, rf_tree_rows(rf_params, n_rows))), Float32(1.0)
    )
    _ = dcdf^  # the queued draw reads it: named past the label scale's drain
    forest = fit_forest[RegObj](
        ctx, dxg, dy, dsw, n_rows, n_cols, 1, rf_params, scales,
        notices_to_stderr=False,
    )
    var nodes = ada_upload_nodes(ctx, forest.trees)
    var dpred = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var dfull = session_dx.create_sub_buffer[DT](0, n_rows * n_cols)
    ada_predict_values(ctx, nodes, dfull, n_rows, dpred)
    var moved = r2_step_on(ctx, state.w, dpred, state.values, n_rows, loss, lr, last, stats)
    var total = stats[unsafe_offset=3]
    if moved and total > 0:
        ada_rescale(ctx, state, total)
    ctx.synchronize()
    _ = nodes^
    _ = dpred^
    _ = dfull^
    _ = dxg^
    _ = drows^
    _ = dy^
    _ = dvals^
    _ = dsw^
    _ = ctx^
    return forest^


def _rf_data_session_close(id: Int) raises:
    """`rf_data_session_close` (wave 8 run split): drop the session after
    the context drains. The session leaves the registry under its lock; the
    drain runs with no lock and no GIL."""
    var session = rf_session_retire(id)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    ctx.synchronize()
    _ = session^
    _ = ctx^
