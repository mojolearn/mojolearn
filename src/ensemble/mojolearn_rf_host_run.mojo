# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of `bindings/_mojolearn_rf_host.mojo` (wave 8 run split): the host
RandomForest fit, its data sessions, exports and the sequential predict as
typed Mojo. Imports no Python. The binding keeps UNPACK, PACK and the GIL:
it releases the GIL around `_rf_fit_forest`, `_rf_predict_walk` and the
`_rf_fit_colmajor` member fits, and holds it for the registry steps (the
session and export registries are serialized by the GIL)."""
from ensemble.host.importance import rf_host_importance
from ensemble.host.oob import rf_host_oob, rf_host_oob_multi

from ensemble.mojolearn_forest_host_impl import forest_host_vote_into
from ensemble.missing_side import forest_model_missing  # lane w1101b
from ensemble.mojolearn_rf_host_impl import (
    RfHostSession,
    RfHostSessionRegistry,
    RfHostSessionLease,
    _apply_min_weight_fraction,
    rf_host_col_major,
    rf_host_dart_member_xy,
    rf_host_export_into,
    rf_host_session_rows_x,
    rf_host_weights_from,
)
from core.hostptr import f32_ptr, i32_ptr, read_f32, read_i32
from ensemble.forest_multi_output import (
    multi_output_row_ids_host, multi_output_codes_ok, multi_output_columns_host,
    MULTI_OUTPUT_PLANES_MAX,
)
from xtrees.common.weight_compact_host import (
    host_all_unit,
    host_gather_colmajor,
    host_gather_f32,
    host_gather_i32,
    host_nonzero_weight_rows,
)
from xtrees.common.label_bounds_host import host_label_bounds
from ensemble.label_scale import TreeRows, rf_host_label_scale
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from ensemble.forest_host_predict import rf_host_predict, rf_host_trees
from ensemble.forest_fit_request import ForestFitArgs, XF_CAP_STRICT, XF_CAP_DART, fit_loop_put
from xtrees.dart_host import DART_HOST, DART_HOST_SESSIONS
from ensemble.nan_refusal import RF_NONFINITE_REFUSAL
from core.host_finite_scan import host_all_finite_f32
from ensemble.host.rf_oracle import (
    RF_ENTROPY,
    RF_GAMMA,
    RF_GINI,
    RF_INVERSE_GAUSSIAN,
    RF_MSE,
    RF_POISSON,
    RfHostForest,
    RfHostParams,
    n_sampled_rows_host,
    rf_host_fit,
)
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from ensemble.forest_export_run import ForestExportRegistry
from ensemble.forest_export_binding_impl import (
    validate_forest_export_destinations, forest_export_counts_address, forest_export_gains_address,
    forest_export_moments_address, forest_export_missing_address,
)
from ensemble.forest_fit_request import XF_CAP_SESSION
from ensemble.forest_entry import ForestImage, forest_entry_dispatch
# (lane w1048) criterion='absolute_error': a regressor fit asking it is the absolute-error grower's (`RfHostForestImage.fit`)
from ensemble.forest_absolute_export import forest_absolute_asked
from ensemble.forest_absolute_rf_host import forest_absolute_rf_host
from core.native_descriptor_abi import NativeDescriptorError
from ensemble.forest_host_strict_run import (
    forest_host_strict_predict, forest_strict_prepare_host_native, forest_strict_release_host_native,
)
from ensemble.forest_host_groves_run import (
    forest_prepare_host_native, forest_predict_resident_host_native, forest_release_host_native,
)


# V2 (lane fx-gil, 2026-11-25): the registry gained its lock word.
# V3 (lane pv-race, 2026-11-22): the shared table moved behind a pointer (ensemble/forest_export_run.mojo).
# V6 (lane w1101): the entry gained `missing`, RfHostForest `missing_left` (the nodes' missing sides of a fit whose X held a NaN).
comptime RF_HOST_EXPORTS = SharedSlot[ForestExportRegistry[RfHostForest], "MojolearnRFFitExportHostV6", 5]


def _check_criterion(who: String, criterion: Int, classification: Bool) raises:
    """`bindings/_mojolearn_rf.mojo::_check_criterion` (DEVIATION 407), the
    same accepted sets."""
    if classification:
        if criterion == RF_GINI or criterion == RF_ENTROPY:
            return
        raise Error(
            who + ": split criterion " + String(criterion)
            + " is not a classification criterion; pass GINI or ENTROPY"
        )
    if (
        criterion == RF_MSE
        or criterion == RF_POISSON
        or criterion == RF_GAMMA
        or criterion == RF_INVERSE_GAUSSIAN
    ):
        return
    raise Error(
        who + ": split criterion " + String(criterion)
        + " is not a regression criterion; pass MSE, POISSON, GAMMA or INVERSE_GAUSSIAN"
    )


def _params_from(params: ForestFitArgs, criterion: Int) raises -> RfHostParams:
    """`bindings/_mojolearn_rf.mojo::_rf_params_from`, slots 3-15, the same
    narrowings (`Int32(Int(...))`, `Float32(Float64(...))`)."""
    return RfHostParams(
        n_trees=Int(Int32(params.i(3))),
        max_depth=Int(Int32(params.i(4))),
        max_leaves=Int(Int32(params.i(5))),
        max_features=Float32(params.f(6)),
        max_n_bins=Int(Int32(params.i(7))),
        min_samples_leaf=Int(Int32(params.i(8))),
        min_samples_split=Int(Int32(params.i(9))),
        min_impurity_decrease=Float32(params.f(10)),
        bootstrap=params.i(11) != 0,
        max_samples=Float32(params.f(12)),
        seed=UInt64(params.i(13)),
        n_streams=Int(Int32(params.i(14))),
        max_batch_size=Int(Int32(params.i(15))),
        criterion=criterion,
        max_leaf_nodes=_max_leaf_nodes(params),
    )


def _read_x_col_major(
    x_addr: Int, n_rows: Int, n_cols: Int, row_major: Bool
) raises -> List[Float32]:
    """The design as the trainer reads it, COLUMN-major. A ROW-major X (the
    `_rowmajor` entries, DEVIATION 2637) is transposed here: the same
    column-major bytes the GPU binding's pinned stage holds."""
    var flat = read_f32(x_addr, n_rows * n_cols)
    return rf_host_col_major(flat^, n_rows, n_cols, row_major)


def _retain_rf_handle(var forest: RfHostForest) raises -> Int:
    """`bindings/_mojolearn_rf.mojo::_retain_rf_export`: the fitted forest kept
    under a handle until `forest_export_release`."""
    var trees = forest.n_trees
    var nodes = forest.n_nodes()
    var outputs = forest.num_outputs
    if trees < 1:
        raise Error("cannot export an empty fitted RF")
    if len(forest.leaves) != nodes * outputs:
        raise Error("fitted RF leaf storage differs from export dimensions")
    var meta: List[Int64] = [Int64(trees), Int64(outputs), Int64(forest.notices)]
    var missing = len(forest.missing_left) > 0  # the fit's X held a NaN
    return RF_HOST_EXPORTS.get_or_create_ptr()[].insert_native(
        forest^, trees, nodes, outputs, meta^, missing
    )


from ensemble.rf_fit_options import (  # slots 16 and 17, the device's request too
    N_RF_FIT_PARAMS, rf_max_leaf_nodes as _max_leaf_nodes, rf_min_weight_fraction as _min_weight_fraction,
    rf_params_len_ok as _params_len_ok,
)


def _read_weights(weights_addr: Int, n_rows: Int, noun: String = "class") raises -> List[Float32]:
    """The weighted fit's Float32 row weights (0: none), with the GPU
    binding's checks in its words (`bindings/_mojolearn_rf.mojo:363-380`;
    `noun` "sample" for the regressor's, as its device scan says);
    all-unit weights fit unweighted (an empty list)."""
    if weights_addr == 0:
        return List[Float32]()
    return rf_host_weights_from(f32_ptr(weights_addr), n_rows, noun)


def _host_drop_zero_weight_rows(
    mut x: List[Float32],
    mut weights: List[Float32],
    mut y_kept: List[Int32],
    y_address: Int,
    n_rows: Int,
    n_cols: Int,
    bootstrap: Bool,
) raises -> Int:
    """`bindings/_mojolearn_rf.mojo::_rf_drop_zero_weight_rows` on the host
    column (lane sk-weq-trees): a weighted classifier fit without bootstrap
    keeps only its nonzero-weight rows (scikit-learn's splitter), in the
    device's ascending order. `x` (column-major) and `weights` become the
    kept rows', `y_kept` the kept labels; all-1.0 kept weights become the
    empty list (the count objective), as the device rescan does. Returns
    the kept row count (n_rows, nothing touched, when no weight is zero)."""
    if len(weights) == 0 or bootstrap:
        return n_rows
    var rows = host_nonzero_weight_rows(weights)
    if len(rows) >= n_rows or len(rows) == 0:
        return n_rows
    x = host_gather_colmajor(x, n_rows, n_cols, rows)
    y_kept = host_gather_i32(read_i32(y_address, n_rows), rows)
    weights = host_gather_f32(weights, rows)
    if host_all_unit(weights):
        weights = List[Float32]()
    return len(rows)


def _host_drop_zero_weight_rows_reg(
    mut x: List[Float32],
    mut weights: List[Float32],
    mut y_kept: List[Float32],
    y_address: Int,
    n_rows: Int,
    n_cols: Int,
    bootstrap: Bool,
) raises -> Int:
    """`_host_drop_zero_weight_rows` for the weighted regressor (lane
    sk-last): the device's `_rf_drop_zero_weight_rows[RLT]` on the host
    column, the float32 targets gathered with the kept rows."""
    if len(weights) == 0 or bootstrap:
        return n_rows
    var rows = host_nonzero_weight_rows(weights)
    if len(rows) >= n_rows or len(rows) == 0:
        return n_rows
    x = host_gather_colmajor(x, n_rows, n_cols, rows)
    y_kept = host_gather_f32(read_f32(y_address, n_rows), rows)
    weights = host_gather_f32(weights, rows)
    if host_all_unit(weights):
        weights = List[Float32]()
    return len(rows)


def _host_tree_rows(p: RfHostParams, n_rows: Int, weights: List[Float32], weight_max: Float64) -> TreeRows:
    """`rf_tree_rows` (ensemble/mojolearn_rf_run.mojo) on the host: `weights` empty when every row weighs 1; when the
    bootstrap draws by them, their sum in the device scan's blocked order and their largest word (the device scan's
    `want_largest`) in place of the caller's `weight_max`."""
    var weighted = len(weights) > 0
    var total = Float64(0)
    var largest = weight_max
    if weighted and p.bootstrap:
        var scan = host_label_bounds(Int(weights.unsafe_ptr()), n_rows, True)
        total = scan.total
        largest = scan.largest
    return TreeRows(
        n_sampled_rows_host(True, p.max_samples, n_rows) if p.bootstrap else 0,
        weighted and p.bootstrap, total, weighted and not p.bootstrap, largest,
    )


def _rf_fit_colmajor[CLASSIFIER: Bool](
    var x: List[Float32],
    y_address: Int,
    n_rows: Int,
    n_cols: Int,
    n_classes: Int,
    p: RfHostParams,
    weights: List[Float32],
    tree_start: Int,
    min_weight_leaf: Float32 = Float32(0),
    weight_max: Float64 = 0,
    monotonic: Int = 0,
    tree_balanced: Bool = False,
    given_rows: Int = 0,
    given_each: Int = 0,
    given_stride: Int = 0,
) raises -> RfHostForest:
    """The host fit on a COLUMN-major X already read: the one body `_rf_fit`
    and the data session entries below share, so a session member's forest
    is the forest the plain entry returns on the same X.

    `given_rows` (lane w1397, XF_W_ROWS): a regressor's trees' own rows.

    `monotonic` (lane w652, XF_W_MONOTONIC): the address of the fit's n_cols constraint words, 0 for none; nonzero
    selects the constrained host fit `rf_host_fit[..., MONO=True]` once per fit (the device's `fit_forest_prepared`
    selection); 0 is the call every fit made before. `tree_balanced` (a classifier with a bootstrap):
    class_weight='balanced_subsample', `rf_host_fit`'s."""
    var forest: RfHostForest
    var mono = List[Int32]()
    if monotonic != 0:
        mono = List[Int32](length=n_cols, fill=Int32(0))
        for c in range(n_cols):  # small-loop(the features' constraint words, once per fit)
            mono[c] = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=monotonic)[unsafe_offset=c]
    comptime if CLASSIFIER:
        var y = read_i32(y_address, n_rows)
        if monotonic != 0:
            forest = rf_host_fit[False, False, True](
                x^, y, List[Float32](), n_rows, n_cols, n_classes, True, p,
                Float32(1.0), tree_start, weights,
                min_weight_leaf=min_weight_leaf, notices_to_stderr=False, mono=mono, tree_balanced=tree_balanced,
            )
            return forest^
        forest = rf_host_fit(
            x^, y, List[Float32](), n_rows, n_cols, n_classes, True, p,
            Float32(1.0), tree_start, weights,
            min_weight_leaf=min_weight_leaf, notices_to_stderr=False, tree_balanced=tree_balanced,
        )
    else:
        var y = read_f32(y_address, n_rows)
        # the label plane's fixed-point scale, the device fit's rule and
        # words (`rf_device_label_scale`; ensemble/label_scale.mojo)
        var scale = Float32(rf_host_label_scale(
            Int(y.unsafe_ptr()), Int(weights.unsafe_ptr()), n_rows, _host_tree_rows(p, n_rows, weights, weight_max)
        ))
        _ = len(y)  # read through its address above
        _ = len(weights)
        if monotonic != 0:
            if given_rows != 0:
                raise Error("mojolearn: internal error (please report it): the trees' own rows are a whole fit's without "
                    + "a bootstrap, missing values or constraints")
            forest = rf_host_fit[False, False, True](
                x^, List[Int32](), y, n_rows, n_cols, 1, False, p, scale,
                tree_start, weights,
                min_weight_leaf=min_weight_leaf, notices_to_stderr=False, mono=mono,
            )
            return forest^
        forest = rf_host_fit[GIVEN_SERVED=True](
            x^, List[Int32](), y, n_rows, n_cols, 1, False, p, scale,
            tree_start, weights,
            min_weight_leaf=min_weight_leaf, notices_to_stderr=False,
            given_rows=given_rows, given_each=given_each, given_stride=given_stride,
        )
    return forest^


# ---------------------------------------------------------------------------
# THE DATA SESSION, on the host (lane/fix-dart-host, 2026-10-02). The GPU
# binding's `rf_data_session_open` (bindings/_mojolearn_rf.mojo, trees-apple3)
# stages X once for the member fits of one boosted ensemble; DART opens it by
# default since e3372c826 (bindings/mojolearn/_expansion_trees.py `_DARTBase`).
# Its member fits are the plain fit on the staged bytes, so a member's forest
# is the forest `rf_*_fit_export` returns. Here the session holds the
# COLUMN-major X `_read_x_col_major` reads, and every member fit is
# `_rf_fit_colmajor` on a copy of it: the body the plain entries run, so the
# host column computes the bits it computes without a session. The same
# names, params and refusals as the GPU binding. One thread uses a session at
# a time; different sessions run in parallel on threads that hold no GIL
# (lane mf-ada2: the registry's lock word, the `rf_host_session_*` steps).
# Layout version 2 (the lock word, the leased X).
comptime RF_HOST_SESSIONS = SharedSlot[RfHostSessionRegistry, "MojolearnRFDataSessionHostV2", 2]


def _host_sessions_word() raises -> MutPointer[Int64, MutUntrackedOrigin]:
    var reg = RF_HOST_SESSIONS.get_or_create_ptr()
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(reg[].lock.unsafe_ptr()))


def _host_session_index(id: Int) raises -> Int:
    """The index of session `id`; the caller holds the lock."""
    var reg = RF_HOST_SESSIONS.get_or_create_ptr()
    for i in range(len(reg[].sessions)):  # small-loop(sessions: open data sessions of this process): handle lookup, not data
        if reg[].sessions[i].id == id:
            return i
    raise Error("unknown or closed forest data session handle")


def rf_host_session_keep(var x: List[Float32], n_rows: Int, n_cols: Int) raises -> Int:
    """A session over the column-major X `x`, kept under a new handle."""
    var reg = RF_HOST_SESSIONS.get_or_create_ptr()
    var word = _host_sessions_word()
    shared_slot_lock(word)
    var id = reg[].next_id
    reg[].next_id += 1
    reg[].sessions.append(RfHostSession(id, x^, n_rows, n_cols))
    shared_slot_unlock(word)
    return id


def rf_host_session_lease(id: Int) raises -> RfHostSessionLease:
    """Session `id`'s X (shared) and shape, under the lock."""
    var reg = RF_HOST_SESSIONS.get_or_create_ptr()
    var word = _host_sessions_word()
    shared_slot_lock(word)
    try:
        ref s = reg[].sessions[_host_session_index(id)]
        return RfHostSessionLease(s.x, s.n_rows, s.n_cols)
    finally:
        shared_slot_unlock(word)


def rf_host_session_retire(id: Int) raises:
    """Session `id` leaves the registry; its X is freed when the last lease
    lets go."""
    var reg = RF_HOST_SESSIONS.get_or_create_ptr()
    var word = _host_sessions_word()
    shared_slot_lock(word)
    try:
        _ = reg[].sessions.pop(_host_session_index(id))
    finally:
        shared_slot_unlock(word)


def _session_params[CLASSIFIER: Bool](
    entry: String, params: ForestFitArgs
) raises -> RfHostParams:
    """The GPU session entries' slot checks, in their words."""
    if not _params_len_ok(params):
        raise Error(
            entry + ": params must hold " + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got "
            + String(len(params))
        )
    comptime if CLASSIFIER:
        if params.i(2) < 2:
            raise Error(entry + ": n_classes must be >= 2")
    else:
        if params.i(2) != 0:
            raise Error(entry + ": n_classes (slot 2) must be 0")
    var crit = params.criterion
    _check_criterion(entry, crit, CLASSIFIER)
    var p = _params_from(params, crit)
    comptime if not CLASSIFIER:
        # the regressor sessions fit unweighted: slot 16 is a count bound
        # (the weighted classifier session applies it with its weights)
        _ = _apply_min_weight_fraction(
            p, _min_weight_fraction(params), List[Float32](), params.i(0)
        )
    return p


def _session_x(entry: String, session_id: Int, n_rows: Int, n_cols: Int) raises -> List[Float32]:
    """A copy of the session's column-major X (the fit consumes its X), after
    `bindings/_mojolearn_rf.mojo::_session_shape_check`."""
    var lease = rf_host_session_lease(session_id)
    var sr = lease.n_rows
    var sc = lease.n_cols
    if sr != n_rows or sc != n_cols:
        raise Error(
            entry + ": params name " + String(n_rows) + " x " + String(n_cols)
            + ", the session holds " + String(sr) + " x " + String(sc)
        )
    # the copy reads the leased X with no lock
    return lease.x[].copy()


def _rf_export_into_native(id: Int, dst: List[Int], trees: Int, nodes: Int, outputs: Int) raises:
    """XF_EXPORT_INTO: the retained forest into the caller's five arrays."""
    var registry = RF_HOST_EXPORTS.get_or_create_ptr()
    registry[].validate(id, trees, nodes, outputs)
    validate_forest_export_destinations(dst[0], dst[1], dst[2], dst[3], dst[4])
    var kp = forest_export_counts_address(dst)
    var gp = forest_export_gains_address(dst)  # (lane w520-s4a) the split gains, given a seventh array
    var mp = forest_export_moments_address(dst)  # (lane w520-s4a) tree_'s node moments, given an eighth
    var xp = forest_export_missing_address(dst)  # (lane w1101) the nodes' missing sides, given a ninth
    var op = i32_ptr(dst[0])
    var cp = i32_ptr(dst[1])
    var tp = f32_ptr(dst[2])
    var lp = i32_ptr(dst[3])
    # THE LOCK (ensemble/forest_export_run.mojo): the entry is taken out, read with
    # no lock held and put back on every path.
    var entry = registry[].take(id)
    var failed = False
    var words = String("")
    try:
        rf_host_export_into(entry.model, op, cp, tp, lp, dst[4], kp, gp, mp, xp)
    except problem:
        failed = True
        words = String(problem)
    registry[].put_back(id, entry^)
    if failed:
        raise Error(words)


def _rf_multi_fit_forest[ROWMAJOR: Bool](params: ForestFitArgs) raises -> RfHostForest:
    """THE MULTI-OUTPUT CLASSIFIER FIT on the host column (lane trees-multioutput; XF_W_OUTPUTS >= 2): the GPU
    image's `rf_multi_classifier_fit_forest` (ensemble/mojolearn_rf_multi_run.mojo) restated: the per-output codes
    (rows x n_outputs int32, row-major) read in place at `params.y` (checked in [0, stride)), the label word a row
    the row's original index (ensemble/forest_multi_output.mojo `multi_output_row_ids_host`, the device kernel's
    rule; audit trees-multioutput: no packed code), the weights read and the zero-weight rows dropped as the
    single-output classifier's (the kept rows keep their original indices), then `rf_host_fit[MULTI=True]` over
    `n_outputs * stride` planes. The out-of-bag outputs are refused (the member refuses them first)."""
    var n_outputs = params.outputs
    if (params.oob == 0) != (params.score == 0):
        raise Error("RF OOB output and score must be requested together")
    if params.y < 0:
        raise Error("rf_classifier_fit: a multi-output fit takes its labels from the host")
    if not _params_len_ok(params):
        raise Error(
            "rf_classifier_fit: params must hold " + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got " + String(len(params))
        )
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var stride = params.i(2)
    if n_rows < 1 or n_cols < 1:
        raise Error("rf_classifier_fit: n_rows and n_cols must be >= 1")
    if stride < 2:
        raise Error("rf_classifier_fit: a multi-output fit's class stride must be >= 2")
    if n_outputs * stride > MULTI_OUTPUT_PLANES_MAX:
        raise Error("rf_classifier_fit: the multi-output fit exceeds the leaf planes")
    if params.y == 0:
        raise Error("rf_classifier_fit: a multi-output fit needs its per-output codes")
    if not multi_output_codes_ok(params.y, n_rows, n_outputs, stride):
        raise Error("rf host: class codes must lie in [0, n_classes) for every output")
    var crit = params.criterion
    _check_criterion("rf_classifier_fit", crit, True)
    var p = _params_from(params, crit)
    if params.oob != 0 and (not p.bootstrap or params.tree_start != 0):
        raise Error("RF OOB requires bootstrap, score storage, and an unsharded forest")
    var weights = _read_weights(params.weights, n_rows, String("class"))
    var x = _read_x_col_major(params.x, n_rows, n_cols, ROWMAJOR)
    var ids = List[Int32](length=n_rows, fill=Int32(0))
    multi_output_row_ids_host(Int(ids.unsafe_ptr()), n_rows)
    var y_kept = List[Int32]()
    var n_fit = _host_drop_zero_weight_rows(x, weights, y_kept, Int(ids.unsafe_ptr()), n_rows, n_cols,
                                            p.bootstrap)
    var labels: List[Int32]
    if n_fit == n_rows:
        labels = ids^
    else:
        labels = y_kept^  # the kept rows' original indices (the gather read `ids` above)
    # class_weight='balanced_subsample', as in the single-output fit below
    var tree_balanced = params.tree_balanced and p.bootstrap
    var mwl: Float32
    if tree_balanced:
        mwl = Float32(_min_weight_fraction(params) * Float64(n_sampled_rows_host(True, p.max_samples, n_fit)))
    else:
        mwl = _apply_min_weight_fraction(p, _min_weight_fraction(params), weights, n_fit)
    # the codes stay at `params.y` (the caller's buffer, alive for this call): every tree reads them by index
    var forest = rf_host_fit[True](
        x^, labels, List[Float32](), n_fit, n_cols, n_outputs * stride, True, p,
        Float32(1.0), params.tree_start, weights,
        min_weight_leaf=mwl, notices_to_stderr=False, mo_outputs=n_outputs, mo_stride=stride, mo_codes=params.y,
        mo_rows=n_rows, tree_balanced=tree_balanced,
    )
    # (lane w1101) none for a fit whose X held a NaN, as in the single-output fit below: the member's pass forms them
    if params.oob != 0 and len(forest.missing_left) == 0:
        # lane trees-multi2: the multi-output out-of-bag outputs (ensemble/host/oob.mojo `rf_host_oob_multi`, the
        # device's `rf_oob_multi_epilogue` restated); X column-major at `params.x` (an OOB fit takes that entry)
        rf_host_oob_multi[True](forest, p, f32_ptr(params.x), params.y, weights, n_rows, n_cols, params.oob,
                                params.score, n_outputs, stride)
    if params.importance != 0:
        rf_host_importance(forest, n_cols, params.importance,
                           params.importance + 4 * n_cols if params.tree_importance else 0)
    return forest^


def _rf_multi_reg_fit_forest[ROWMAJOR: Bool](params: ForestFitArgs) raises -> RfHostForest:
    """THE MULTI-OUTPUT REGRESSOR FIT on the host column (lane trees-multi2; XF_W_OUTPUTS >= 2 on a regressor fit):
    the GPU image's `rf_multi_regressor_fit_forest` (ensemble/mojolearn_rf_multi_run.mojo) restated: the targets
    (rows x n_outputs float32, row-major) read in place at `params.y`, each output's sum of magnitudes the blocked sum
    of its column (a column-major copy made across the host's cores, `host_abs_sum_blocked`: the device's chunks,
    levels and words), its scale `rf_host_label_scale` (the device's rule), the label word a row the row's
    original index, the weights read and the zero-weight rows dropped as the single-output weighted regressor's, then
    `rf_host_fit[MREG=True]` over `n_outputs` planes; the OOB outputs (`rf_host_oob_multi`)."""
    var n_outputs = params.outputs
    if (params.oob == 0) != (params.score == 0):
        raise Error("RF OOB output and score must be requested together")
    if params.y <= 0:
        raise Error("rf_regressor_fit: a multi-output fit takes its targets from the host")
    if not _params_len_ok(params):
        raise Error(
            "rf_regressor_fit: params must hold " + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got " + String(len(params))
        )
    if params.i(2) != 0:
        raise Error("rf_regressor_fit: n_classes (slot 2) must be 0")
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    if n_rows < 1 or n_cols < 1:
        raise Error("rf_regressor_fit: n_rows and n_cols must be >= 1")
    if n_outputs > MULTI_OUTPUT_PLANES_MAX:
        raise Error("rf_regressor_fit: the multi-output fit exceeds the leaf planes")
    var crit = params.criterion
    _check_criterion("rf_regressor_fit", crit, False)
    var p = _params_from(params, crit)
    if params.oob != 0 and (not p.bootstrap or params.tree_start != 0):
        raise Error("RF OOB requires bootstrap, score storage, and an unsharded forest")
    if params.rows.given():  # (lane w1397) the trees' own rows
        params.rows.refuse(True, p.bootstrap, params.oob != 0)
    var weights = _read_weights(params.weights, n_rows, String("sample"))
    var x = _read_x_col_major(params.x, n_rows, n_cols, ROWMAJOR)
    # each output's sum of magnitudes over its column (the device's `device_abs_sum_blocked` per column)
    var columns = List[Float32](length=n_rows * n_outputs, fill=Float32(0))
    multi_output_columns_host(params.y, Int(columns.unsafe_ptr()), n_rows, n_outputs)
    # its scale, the single-output regressor's rule per output over the `n_rows` original rows (before the zero-weight
    # drop, which a fit with a bootstrap does not make)
    var how = _host_tree_rows(p, n_rows, weights, params.weight_max)
    var scales = List[Float32](capacity=n_outputs)
    for o in range(n_outputs):  # small-loop(the outputs: one blocked sum each, parallel inside over the chunks' order)
        scales.append(Float32(rf_host_label_scale(
            Int(columns.unsafe_ptr()) + 4 * o * n_rows, Int(weights.unsafe_ptr()), n_rows, how
        )))
    _ = len(columns)  # read through its address above
    _ = len(weights)
    var ids = List[Int32](length=n_rows, fill=Int32(0))
    multi_output_row_ids_host(Int(ids.unsafe_ptr()), n_rows)
    var y_kept = List[Int32]()
    # (lane w1397) every row stays where each tree names its own: their numbers are those of the whole X
    var n_fit = _host_drop_zero_weight_rows(x, weights, y_kept, Int(ids.unsafe_ptr()), n_rows, n_cols,
                                            p.bootstrap or params.rows.given())
    var labels: List[Int32]
    if n_fit == n_rows:
        labels = ids^
    else:
        labels = y_kept^  # the kept rows' original indices
    var mwl = _apply_min_weight_fraction(p, _min_weight_fraction(params), weights, n_fit)
    var forest = rf_host_fit[False, True, GIVEN_SERVED=True](
        x^, labels, List[Float32](), n_fit, n_cols, n_outputs, False, p,
        Float32(1.0), params.tree_start, weights,
        min_weight_leaf=mwl, notices_to_stderr=False, mo_outputs=n_outputs, mo_codes=params.y, mo_rows=n_rows,
        mo_scales=scales,
        given_rows=params.rows.at, given_each=params.rows.each, given_stride=params.rows.stride,
    )
    if params.oob != 0 and len(forest.missing_left) == 0:  # (lane w1101) as in the multi-output classifier
        rf_host_oob_multi[False](forest, p, f32_ptr(params.x), params.y, weights, n_rows, n_cols, params.oob,
                                 params.score, n_outputs, 1)
    if params.importance != 0:
        rf_host_importance(forest, n_cols, params.importance,
                           params.importance + 4 * n_cols if params.tree_importance else 0)
    return forest^


def _rf_fit_forest[CLASSIFIER: Bool, ROWMAJOR: Bool](params: ForestFitArgs) raises -> RfHostForest:
    """The typed body of `_rf_fit` (wave 8 run split), run by the
    binding with the GIL released: the slot checks, the fit, the OOB and
    importance outputs. The binding keeps the fit (`_retain_rf_handle`,
    under the GIL).

    THE OUTPUTS WORD (lane trees-multioutput, XF_W_OUTPUTS): a classifier fit
    of 2 or more label outputs is `_rf_multi_fit_forest`; read once per fit
    (one compare for every other classifier fit)."""
    comptime entry = "rf_classifier_fit" if CLASSIFIER else "rf_regressor_fit"
    comptime if CLASSIFIER:
        if params.outputs > 1:
            return _rf_multi_fit_forest[ROWMAJOR](params)
    else:
        # lane trees-multi2: a regressor fit of 2 or more target columns (one compare for every other regressor fit)
        if params.outputs > 1:
            return _rf_multi_reg_fit_forest[ROWMAJOR](params)
    var weights_addr = params.weights
    var tree_start = params.tree_start
    var oob_addr = params.oob
    var oob_score_addr = params.score
    var importance_addr = params.importance
    var weight_max = params.weight_max
    if (oob_addr == 0) != (oob_score_addr == 0):
        raise Error("RF OOB output and score must be requested together")
    if not _params_len_ok(params):
        raise Error(
            entry + ": params must hold " + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got "
            + String(len(params))
        )
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var n_classes = params.i(2)
    comptime if CLASSIFIER:
        if n_classes < 2:
            raise Error("rf_classifier_fit: n_classes must be >= 2")
    else:
        if n_classes != 0:
            raise Error("rf_regressor_fit: n_classes (slot 2) must be 0")
    if n_rows < 1 or n_cols < 1:
        raise Error(entry + ": n_rows and n_cols must be >= 1")
    var crit = params.criterion
    _check_criterion(entry, crit, CLASSIFIER)
    var p = _params_from(params, crit)
    if oob_addr != 0 and (oob_score_addr == 0 or not p.bootstrap or tree_start != 0):
        raise Error("RF OOB requires bootstrap, score storage, and an unsharded forest")
    if params.rows.given():  # (lane w1397) the trees' own rows
        params.rows.refuse(not CLASSIFIER, p.bootstrap, oob_addr != 0)
    # `bindings/_mojolearn_rf.mojo:363-380`: the weights' checks in their
    # words; all-unit weights fit unweighted.
    var weights = _read_weights(weights_addr, n_rows, String("class") if CLASSIFIER else String("sample"))
    var x_address = params.x
    var y_address = params.y
    # sk-weq-trees: a weighted classifier fit without bootstrap drops its
    # zero-weight rows (`_host_drop_zero_weight_rows`); n_fit is the kept count
    var x = _read_x_col_major(x_address, n_rows, n_cols, ROWMAJOR)
    var y_kept = List[Int32]()
    var y_kept_f = List[Float32]()
    var n_fit = n_rows
    comptime if CLASSIFIER:
        n_fit = _host_drop_zero_weight_rows(
            x, weights, y_kept, y_address, n_rows, n_cols, p.bootstrap
        )
    else:
        n_fit = _host_drop_zero_weight_rows_reg(
            # (lane w1397) every row stays where each tree names its own: their numbers are those of the whole X
            x, weights, y_kept_f, y_address, n_rows, n_cols, p.bootstrap or params.rows.given()
        )
    var y_fit = y_address
    if n_fit != n_rows:
        comptime if CLASSIFIER:
            y_fit = Int(y_kept.unsafe_ptr())
        else:
            y_fit = Int(y_kept_f.unsafe_ptr())
    # class_weight='balanced_subsample' (a classifier's with a bootstrap): a tree's total weight is its number of draws
    var tree_balanced = CLASSIFIER and params.tree_balanced and p.bootstrap
    var mwl: Float32
    if tree_balanced:
        mwl = Float32(_min_weight_fraction(params) * Float64(n_sampled_rows_host(True, p.max_samples, n_fit)))
    else:
        mwl = _apply_min_weight_fraction(p, _min_weight_fraction(params), weights, n_fit)
    var forest: RfHostForest
    forest = _rf_fit_colmajor[CLASSIFIER](
        x^, y_fit, n_fit, n_cols, n_classes, p, weights, tree_start,
        min_weight_leaf=mwl, weight_max=weight_max, monotonic=params.monotonic, tree_balanced=tree_balanced,
        given_rows=params.rows.at, given_each=params.rows.each, given_stride=params.rows.stride,
    )
    # (lane w1101) a fit whose X held a NaN forms no out-of-bag outputs here (the walk below tests `x <= threshold`
    # alone): the forest member forms them after the fit over the stored missing sides, as on the device column
    if oob_addr != 0 and len(forest.missing_left) == 0:
        rf_host_oob[CLASSIFIER](forest,p,f32_ptr(x_address),y_address,weights,n_rows,n_cols,oob_addr,oob_score_addr)
    _ = y_kept^
    _ = y_kept_f^
    if importance_addr != 0:
        rf_host_importance(forest,n_cols,importance_addr,
                           importance_addr + 4 * n_cols if params.tree_importance else 0)
    return forest^


def _rf_predict_walk(model: List[Int], x_address: Int, out_addr: Int, n_rows: Int, n_cols: Int, n_trees: Int,
                       num_outputs: Int, classifier: Bool) raises -> Int:
    """The typed body of `_rf_predict_native` (wave 8 run split),
    run by the binding with the GIL released. `rf_predict_proba` / `rf_predict_reg`'s contract (XF_PREDICT): ROW-major
    `x`, returns rows written. The walk is `core/forest_host_predict.mojo`'s,
    which rebuilds the trees from the five arrays and refuses a malformed
    node instead of reading past it; `n_nodes` is read off the offsets."""
    var entry = String("rf_predict_proba") if classifier else String("rf_predict_reg")
    if classifier:
        if n_trees < 1 or num_outputs < 2:
            raise Error("rf_predict_proba: n_trees must be >= 1 and num_outputs >= 2")
    else:
        if n_trees < 1 or num_outputs != 1:
            raise Error("rf_predict_reg: n_trees must be >= 1 and num_outputs must be 1")
    if n_rows < 0 or n_cols < 1:
        raise Error(entry + ": n_rows must be >= 0 and n_cols >= 1")
    var offsets_p = i32_ptr(model[0])
    var colid_p = i32_ptr(model[1])
    var quesval_p = f32_ptr(model[2])
    var left_p = i32_ptr(model[3])
    var leaves_p = f32_ptr(model[4])
    var op = f32_ptr(out_addr)
    var n_nodes = Int(offsets_p[unsafe_offset=n_trees])
    if Int(offsets_p[unsafe_offset=0]) != 0 or n_nodes < n_trees:
        raise Error(entry + ": tree_offsets must start at 0 and hold at least one node per tree")
    if n_rows == 0:
        return 0
    var rows = read_f32(x_address, n_rows * n_cols)
    forest_host_vote_into(
        True, rows, offsets_p, colid_p, quesval_p, left_p,
        leaves_p, op, n_rows, n_cols, n_trees, num_outputs, n_nodes,
        forest_model_missing(model),  # (lane w1101b) a MISSING model: the walk's missing form, chosen here once
    )
    return n_rows


# ------------------------------------------------- the image (lane bm-trees)
# The host RF image's forest entry operations: a DART member, a plain fit, a
# strict predict and the data sessions (lane mf-ada2, 2026-11-23), whose
# registry has its own lock word (`RF_HOST_SESSIONS`).
# TOMBSTONE: RfHostSessionOps / RfHostNoSessions / the binding's RfHostPySessions (the image's session
# operations as a parameter: the GIL-holding binding bodies, or a refusal for a caller with no Python) deleted
# 2026-11-23 by lane mf-ada2: the bodies need no GIL. Not an experiment arm.


def _rf_session_open_native(x_address: Int, n_rows: Int, n_cols: Int, row_major: Bool,
                            share_tables: Bool) raises -> Int:
    """XF_SESSION_OPEN (`bindings/_mojolearn_rf.mojo` `_rf_session_open_native`):
    `x` is float32, ROW-major when `row_major` and COLUMN-major otherwise,
    borrowed through this call only. Returns the session handle."""
    if n_rows <= 0 or n_cols <= 0:
        raise Error("rf_data_session_open: invalid shape")
    # A host binding is IDENTICAL only, and an IDENTICAL member draws its
    # own quantile sample (the GPU binding's IDENTICAL refusal).
    if share_tables:
        raise Error(
            "rf_data_session_open: shared quantile tables are a FAST"
            " option; an IDENTICAL member draws its own sample"
        )
    # Lane a8c-device-x-linear-prep-rfe: NaN AND infinity (the GPU binding's
    # device scan of its upload), so the boost meta-estimators' own host
    # scan before the open is deleted; the host column tests the words it
    # reads, once, in parallel SIMD tasks (core/host_finite_scan.mojo).
    if not host_all_finite_f32(f32_ptr(x_address), n_rows * n_cols):
        raise Error("rf_data_session_open: " + RF_NONFINITE_REFUSAL)
    var x = _read_x_col_major(x_address, n_rows, n_cols, row_major)
    return rf_host_session_keep(x^, n_rows, n_cols)


def _rf_session_close_native(handle: Int) raises:
    """XF_SESSION_CLOSE."""
    rf_host_session_retire(handle)


def _rf_fit_session_rows_native(params: ForestFitArgs) raises -> Int:
    """XF_FIT_SESSION, regressor: the regressor fit on the rows `params.x`
    (int32 row ids of the session's X, `params[0]` of them, repeats
    allowed), `params.y` their labels in that order: the column-major gather
    of those rows (the bytes the GPU binding's `launch_gather_rows_colmajor`
    writes), then the plain fit. Returns the export handle."""
    comptime entry = "rf_regressor_fit_session_rows"
    var p = _session_params[False](entry, params)
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    if n_rows <= 0:
        raise Error(entry + ": no rows")
    var rp = i32_ptr(params.x)
    # the X leased under the registry's lock, gathered with no lock
    var lease = rf_host_session_lease(params.session)
    var src_rows = lease.n_rows
    if lease.n_cols != n_cols:
        raise Error(entry + ": the session holds another column count")
    var x = rf_host_session_rows_x(
        entry, lease.x, src_rows, rp, n_rows, n_cols
    )
    _ = lease^
    var y_address = params.y
    var forest = _rf_fit_colmajor[False](
        x^, y_address, n_rows, n_cols, 0, p, List[Float32](), 0
    )
    return _retain_rf_handle(forest^)


def _rf_fit_weighted_session_native(params: ForestFitArgs) raises -> Int:
    """XF_FIT_SESSION, classifier: the weighted classifier fit on the
    session's X. Returns the export handle."""
    comptime entry = "rf_classifier_fit_weighted_session"
    var p = _session_params[True](entry, params)
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var n_classes = params.i(2)
    var w_address = params.weights
    if w_address == 0:
        raise Error("weighted RF requires a nonzero Float32 weight pointer")
    var weights = _read_weights(w_address, n_rows)
    var x = _session_x(entry, params.session, n_rows, n_cols)
    var y_address = params.y
    # sk-weq-trees: the zero-weight rows leave this member's fit
    var y_kept = List[Int32]()
    var n_fit = _host_drop_zero_weight_rows(
        x, weights, y_kept, y_address, n_rows, n_cols, p.bootstrap
    )
    var y_fit = y_address if n_fit == n_rows else Int(y_kept.unsafe_ptr())
    var mwl = _apply_min_weight_fraction(p, _min_weight_fraction(params), weights, n_fit)
    var forest = _rf_fit_colmajor[True](
        x^, y_fit, n_fit, n_cols, n_classes, p, weights, 0,
        min_weight_leaf=mwl,
    )
    _ = y_kept^
    return _retain_rf_handle(forest^)



def rf_host_fit_handle[CLASSIFIER: Bool, ROWMAJOR: Bool](params: ForestFitArgs) raises -> Int:
    """XF_FIT: `_rf_fit_forest`, kept in RF_HOST_EXPORTS; the export handle.
    The fit loop words the caller asked for (XF_W_LOOP) are written first."""
    var forest = _rf_fit_forest[CLASSIFIER, ROWMAJOR](params)
    fit_loop_put(params.loop, forest.fit_loop)
    return _retain_rf_handle(forest^)


def rf_host_fit_dart(params: ForestFitArgs) raises -> Int:
    """XF_FIT_DART, the host twin of `bindings/_mojolearn_rf.mojo::rf_regressor_fit_dart_binding`
    (box-run-2-dart-host, 2026-10-05): the DART member fit on the HOST DART
    session (xtrees/dart_host.mojo `DART_HOST_SESSIONS`): X is the session's
    row-major n x d array, the target its k x n `target` plane. The gathers
    are `ensemble/dart_member.mojo`'s, element for element: X column-major
    `x[j * m + i] = X[rows[i] * d + cols[j]]` (identity rows / columns when
    the address is 0) and `y[i] = target[c * n + rows[i]]` (the whole class
    plane when rows is 0). Then `_rf_fit_colmajor[False]`, the body the plain
    host regressor fit runs, so the member forest's words are the device
    member's. Same params, checks and export descriptor as the device
    entry. No GIL (see above)."""
    comptime entry = "rf_regressor_fit_dart"
    comptime if DART_HOST:
        var p = _session_params[False](entry, params)
        var n_rows = params.i(0)
        var n_cols = params.i(1)
        var hid = params.session
        var c = params.cls
        var rows_a = params.x
        var cols_a = params.y
        # held for this member fit (the registry's lock word covers the
        # lookup only; lane fx-gil)
        var dsess = DART_HOST_SESSIONS.lease(hid)
        var n = dsess[].n
        var d = dsess[].d
        var k = dsess[].k
        if c < 0 or c >= k:
            raise Error(entry + ": class out of range")
        if n_rows <= 0 or n_cols <= 0:
            raise Error(entry + ": invalid shape")
        if (rows_a == 0 and n_rows != n) or (cols_a == 0 and n_cols != d):
            raise Error(
                entry + ": params name a shape the DART session does not hold"
            )
        if cols_a != 0 and n_cols > d:
            raise Error(entry + ": more columns than X holds")
        # the row and column ids, checked against the session (the device
        # entry trusts its callers; a host read out of range is not a word
        # the device writes, so refuse it instead)
        var x = List[Float32]()
        var y = List[Float32]()
        rf_host_dart_member_xy(
            entry, rows_a, cols_a, n_rows, n_cols, n, d, c,
            dsess[].x_addr, dsess[].target, x, y,
        )
        var y_address = Int(y.unsafe_ptr())
        var forest = _rf_fit_colmajor[False](
            x^, y_address, n_rows, n_cols, 0, p, List[Float32](), 0
        )
        # y is read through its address inside the fit: keep it alive past it
        _ = y^
        return _retain_rf_handle(forest^)
    else:
        raise Error(
            entry + ": built without the host DART round"
            " (MOJOLEARN_IDN_DART_DEVICE_OFF)"
        )


struct RfHostForestImage(ForestImage):
    """This image's forest entry operations (core/forest_entry.mojo; lane
    calltable-forest). The host column scans X itself (no device scan), keeps
    its trees in the strict snapshot and has no ordered resident word or
    resident labels."""

    @staticmethod
    def caps() -> Int:
        comptime if DART_HOST:
            return XF_CAP_STRICT | XF_CAP_DART | XF_CAP_SESSION
        else:
            return XF_CAP_STRICT | XF_CAP_SESSION

    @staticmethod
    def dt_default_bins() -> Int:
        # this image exports no `rf_dt_default_bins`: the door's default
        return 128

    @staticmethod
    def fit(classifier: Bool, row_major: Bool, args: ForestFitArgs) raises -> Int:
        if classifier:
            if row_major:
                return rf_host_fit_handle[True, True](args)
            return rf_host_fit_handle[True, False](args)
        # (lane w1048) criterion='absolute_error' (ensemble/forest_absolute_rf_host.mojo): one compare a regressor fit
        if forest_absolute_asked(args):
            return forest_absolute_rf_host(args, row_major)
        if row_major:
            return rf_host_fit_handle[False, True](args)
        return rf_host_fit_handle[False, False](args)

    @staticmethod
    def fit_dart(args: ForestFitArgs) raises -> Int:
        return rf_host_fit_dart(args)

    @staticmethod
    def export_sizes(handle: Int, out_addr: Int) raises:
        RF_HOST_EXPORTS.get_or_create_ptr()[].sizes_into(handle, out_addr)

    @staticmethod
    def export_into(handle: Int, dst: List[Int], trees: Int, nodes: Int, outputs: Int) raises:
        _rf_export_into_native(handle, dst, trees, nodes, outputs)

    @staticmethod
    def export_release(handle: Int) raises:
        RF_HOST_EXPORTS.get_or_create_ptr()[].release(handle)

    @staticmethod
    def predict(model: List[Int], x: Int, out_addr: Int, rows: Int, cols: Int, trees: Int, outputs: Int,
                regression: Bool) raises -> Int:
        return _rf_predict_walk(model, x, out_addr, rows, cols, trees, outputs, not regression)

    @staticmethod
    def resident_prepare(model: List[Int], features: Int, trees: Int, outputs: Int, ordered: Int) raises -> Int:
        return forest_prepare_host_native[True](model, features, trees, outputs, ordered)

    @staticmethod
    def resident_predict(handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int, outputs: Int) raises -> Int:
        return forest_predict_resident_host_native[True](handle, x, out_addr, rows, cols, outputs)

    @staticmethod
    def resident_labels(handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int, outputs: Int,
                        groups: Int) raises -> Int:
        raise Error("RuntimeError: this forest binding has no resident label prediction")

    @staticmethod
    def resident_release(handle: Int) raises:
        forest_release_host_native[True](handle)

    @staticmethod
    def strict_prepare(model: List[Int], features: Int, trees: Int, outputs: Int) raises -> Int:
        return forest_strict_prepare_host_native[True](model, features, trees, outputs)

    @staticmethod
    def strict_predict(handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int, outputs: Int) raises -> Int:
        return forest_host_strict_predict[True](handle, x, out_addr, rows, cols, outputs)

    @staticmethod
    def strict_release(handle: Int) raises:
        forest_strict_release_host_native[True](handle)

    @staticmethod
    def session_open(x: Int, rows: Int, cols: Int, row_major: Bool, share_tables: Bool) raises -> Int:
        return _rf_session_open_native(x, rows, cols, row_major, share_tables)

    @staticmethod
    def session_close(handle: Int) raises:
        _rf_session_close_native(handle)

    @staticmethod
    def fit_session(classifier: Bool, args: ForestFitArgs) raises -> Int:
        if classifier:
            return _rf_fit_weighted_session_native(args)
        return _rf_fit_session_rows_native(args)

    @staticmethod
    def ada_open(handle: Int, w: Int, y: Int, cw: Int, n: Int, k: Int) raises:
        raise Error("RuntimeError: the forest host binding has no AdaBoost device rounds")

    @staticmethod
    def fit_ada_round(classifier: Bool, args: ForestFitArgs) raises -> Int:
        raise Error("RuntimeError: the forest host binding has no AdaBoost device rounds")

    @staticmethod
    def stage_input(x: Int, rows: Int, cols: Int) raises -> Int:
        """XF_STAGE_INPUT: a host image has no device input to stage."""
        return 0

    @staticmethod
    def unstage_input() raises:
        pass


    @staticmethod
    def fit_rows(classifier: Bool, args: ForestFitArgs) raises -> Int:
        # XF_FIT_ROWS (lane vdf-scope-trees): the RandomForest host image keeps no device store
        # (no XF_CAP_DEV_ROWS), so no caller sends it.
        raise Error("RuntimeError: mojolearn: this forest image fits no device-store rows (XF_FIT_ROWS)")

    @staticmethod
    def resident_rows(mode: Int, handle: Int, store_id: Int, idx: Int, out_addr: Int, rows: Int,
                      cols: Int, outputs: Int, groups: Int) raises -> Int:
        # XF_RESIDENT_ROWS (lane vdf-scope-trees2a): the RandomForest host image keeps no device store
        # (no XF_CAP_DEV_ROWS), so no caller sends it.
        raise Error("RuntimeError: mojolearn: this forest image predicts no device-store rows (XF_RESIDENT_ROWS)")

    @staticmethod
    def fit_members(address: Int) raises -> Int:
        return 1  # (XF_FIT_MEMBERS, lane w1443: a host column fits its members one a core)

def rf_host_forest_entry_native(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The CPU column's RandomForest entry (ensemble/member_route_rows_forest.mojo names it)."""
    return forest_entry_dispatch[RfHostForestImage](
        operation, aa, na, pp, np, ff, nf, result, context, sink
    )
