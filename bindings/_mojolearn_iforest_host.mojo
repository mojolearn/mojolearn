# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_iforest` family: IsolationForest on the
host column (release family trees).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. Moved out of
`bindings/_mojolearn_svm_host.mojo` (lane binding-split-1, 2026-11-28), where
the iforest lane landed on 2026-09-14 beside SVC: the entry bodies below are
that file's, character for character, so the CPU column runs the same
oracle fit and score (`isolation_forest/checks/if_oracle.mojo` through
`isolation_forest/iforest_host_impl.mojo`) and publishes the same typed iforest
entry (core/iforest_entry.mojo) and member entry under CPU vendor 0.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES (`iforest_resident_release`,
`iforest_vendor` answering "cpu", `iforest_numeric_mode`), so the iforest doors
run unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_iforest": "_mojolearn_iforest_host"`). The read-back probes
`iforest_host_*` are the host loader's (`_backend.load_host_module`).

The sabotage arm (`-D MOJOLEARN_HOST_SABOTAGE=1`, `iforest_host_sabotage`) is
`isolation_forest/impl/rng/xorwow.mojo::XORWOW_HOST_SABOTAGE`, the arm the svm
host binding answered beside its SMO arm until this split.
"""

from core.experiment_guards_trees import TREES_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call as _balanced_call, py_type as _iforest_host_type
from std.python.bindings import PythonModuleBuilder
from core.shared_slot import SharedSlot
from isolation_forest.isolation_forest_member import isolation_forest_member_publish
from core.native_descriptor_abi import NativeDescriptorError
from core.forest_fit_request import fit_loop_put
from core.iforest_entry import (
    IFEntryOwner, IFExportRequest, IFForestRunRequest, IFForestSpans, IFImage, IFRunRequest, IF_CAP_RESIDENT,
    if_entry_dispatch, if_entry_publish,
)

from core.hostptr import f64_ptr
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from isolation_forest.estimator import (
    IFResidentKey,
    IF_WANT_PREDICT,
)
from isolation_forest.impl.isolation_forest import IDN_IF_RESIDENT
from isolation_forest.impl.rng.xorwow import XORWOW_HOST_SABOTAGE
from isolation_forest.iforest_host_impl import (
    IForestHostEntry,
    IForestHostRun,
    if_host_resident_new_token,
    if_host_resident_put,
    if_host_resident_release,
    if_host_resident_take,
    iforest_run_host,
    iforest_run_host_resident,
)
from isolation_forest.iforest_host_binding_run import iforest_host_outputs_run, iforest_host_resident_outputs_run
from isolation_forest.forest_io import IFForestWords, if_imported_key
from isolation_forest.forest_io_host import (
    if_host_entry_query,
    if_host_forest_export,
    if_host_forest_sizes,
    if_host_imported_if_empty,
    if_host_resident_fit_if_empty,
)


# The svm host binding's `_index`, copied with its body unchanged (each host
# binding keeps its own copy; its error text is the one IsolationForest's
# release raised before the split).
def _index(value: PythonObject) raises -> Int:
    # An exact int (every address and count the owners pass) is read
    # directly (lane p3-svm-gp-kernel, row 469): no class-name build, module
    # lookup or operator.index call. Anything else keeps the full path.
    if _iforest_host_type(value) is native_loaded_module("builtins").int:
        return Int(py=value)
    var type_name = String(py=value.__class__.__name__)
    if type_name == "bool" or type_name == "bool_":
        raise Error("svm host: integers expected, not booleans")
    var operator_module = native_loaded_module("operator")
    # operator.index through the balanced call: PythonObject.__call__ keeps one
    # reference on each argument (bindings/py_balanced.mojo), which leaked every
    # buffer address passed to a host entry.
    return Int(py=_balanced_call(operator_module.index, value))


def iforest_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def iforest_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def iforest_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_iforest_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "iforest host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_iforest_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def iforest_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary advances the isolation forest's XORWOW one extra
    step per split fraction on purpose (-D MOJOLEARN_HOST_SABOTAGE=1, the
    gate's negative control)."""
    return PythonObject(XORWOW_HOST_SABOTAGE)


# The GPU binding's names, same contract.


def iforest_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


def iforest_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def _iforest_run(r: IFRunRequest) raises -> Int:
    """`IsolationForest.fit` plus ONE of `score_samples`,
    `decision_function` or `predict`, in one call, on the host, over the
    typed request of core/iforest_entry.mojo (the GPU image's contract, the
    former Python binding `iforest_run`'s words), DEVIATION 874's
    fit-on-every-call kept on the refit form so the identity surface is the
    GPU's. Runs with the GIL released (the caller's); the host resident
    store's take and put hold the store's own lock.

    THE FIT AND SCORE ARE `isolation_forest/checks/if_oracle.mojo`'s
    (`oracle_fit`, `oracle_path_lengths`, `oracle_scores`), the second
    transcription of cuML's builder and scorer that `if_check` holds the
    kernels to, over the same XORWOW stream (`build_xorwow_tables`,
    DEVIATION 683, rebuilt on the host per call). The parameter resolution
    is `IsolationForestEstimator.fit`'s (`isolation_forest/estimator.mojo`,
    max_features, contamination, max_samples, the seed range) in its order
    and words, the guards `iforest_run_host`'s and `IsolationForest.
    error_checking`'s, the finite scan `check_finite_by_name_host`'s. The
    epilogues are the estimator's: `score_samples = -paper`,
    `decision_function = score_samples - Float32(offset_)`, `predict =
    -(paper > Float32(-offset_) ? 1 : -1)`, `offset_` the contamination
    quantile through `percentile_linear_host` over the training scores or -0.5.

    `IDN_IF_RESIDENT` (lane perf-trees-misc, 2026-11-05): the resident form
    on the host (`resident`, `token` 0 fits a fresh forest and keeps it; a
    live token with an equal key scores with NO fit; FOUR info slots, the
    token last). Lane fix-iforest-double-fit (2026-11-13): `fit` always sends
    the resident form, so a refit-per-call binary keeps that forest until
    `iforest_forest_export` reads it out.
    """
    var want = r.want
    if r.n_train <= 0 or r.n_features <= 0 or r.n_query <= 0:
        raise Error("iforest_run: n_train, n_features and n_query must all be positive")
    var ip = f64_ptr(r.info)
    var out_f32_address = 0
    var out_i32_address = 0
    if want == IF_WANT_PREDICT:
        out_i32_address = r.out_i32
    else:
        out_f32_address = r.out_f32
    var run = IForestHostRun(List[Float32](), List[Int32](), Float64(-0.5), 0)
    if r.resident:
        var key = IFResidentKey(
            r.train, r.n_train, r.n_features, r.n_estimators, r.max_samples_mode,
            r.max_samples_int, r.max_samples_frac, r.max_depth, r.max_features_mode,
            r.max_features_int, r.max_features_frac, r.bootstrap, r.random_state,
            r.contamination_auto, r.contamination,
        )
        var held = if_host_resident_take(r.token, key)
        var new_token = 0
        if len(held) == 0:
            new_token = if_host_resident_new_token()
        try:
            run = iforest_run_host_resident(held, key, new_token, r.query, r.n_query, want)
        except e:
            # Keep a caller-owned forest after a refused query; a new
            # token has not reached the caller, so it is not cached.
            if new_token == 0:
                if_host_resident_put(held)
            raise e
        var held_token = held[0].token
        if_host_resident_put(held)
        iforest_host_resident_outputs_run(
            run, want, out_i32_address, out_f32_address, r.n_query, r.n_features, held_token, ip
        )
        # The fit loop words the door asked for (IF_A_LOOP; lane alm-forest).
        fit_loop_put(r.loop, run.fit_loop)
        return r.n_query
    run = iforest_run_host(
        r.train, r.query, r.n_train, r.n_features, r.n_query, r.n_estimators,
        r.max_samples_mode, r.max_samples_int, r.max_samples_frac, r.max_depth,
        r.max_features_mode, r.max_features_int, r.max_features_frac, r.bootstrap,
        r.random_state, r.contamination_auto, r.contamination, want,
    )
    iforest_host_outputs_run(run, want, out_i32_address, out_f32_address, r.n_query, r.n_features, ip)
    fit_loop_put(r.loop, run.fit_loop)
    return r.n_query


struct _SvmHostIForestImage(IFImage):
    @staticmethod
    def caps() -> Int:
        # The host binary has no float64 score route and no device scan.
        comptime if IDN_IF_RESIDENT:
            return IF_CAP_RESIDENT
        return 0

    @staticmethod
    def run(request: IFRunRequest) raises -> Int:
        return _iforest_run(request)

    @staticmethod
    def release(token: Int) raises:
        if_host_resident_release(token)

    @staticmethod
    def export(request: IFExportRequest) raises -> Int:
        return _iforest_export(request)

    @staticmethod
    def forest_run(request: IFForestRunRequest) raises -> Int:
        return _iforest_forest_run(request)


def svm_host_iforest_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                              result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """This image's iforest entry (core/iforest_entry.mojo), CPU vendor 0."""
    return if_entry_dispatch[_SvmHostIForestImage](operation, aa, na, pp, np, ff, nf, result, context, sink)


# TOMBSTONE: iforest_run (the Python-argument binding; the IsolationForest doors now call the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees; code recoverable at b7d83c52a9.


def iforest_resident_release_binding(token: PythonObject) raises -> PythonObject:
    """Drop the resident host forest `token` names (the estimator was
    refitted or collected). A token nobody holds is a no-op. Returns 0.
    Every route releases: a refit-per-call binary keeps a forest between
    `fit`'s `iforest_run` and its export (lane fix-iforest-double-fit)."""
    if_host_resident_release(_index(token))
    return PythonObject(0)


def _forest_words(f: IFForestSpans) -> IFForestWords:
    """The forest spans of core/iforest_entry.mojo as forest_io's words."""
    return IFForestWords(f.offsets, f.feature, f.threshold, f.left, f.right, f.trees, f.total)


def _iforest_export(request: IFExportRequest) raises -> Int:
    """IF_OP_EXPORT on the host (was the Python binding
    `iforest_forest_export`, the same body; the GPU image's contract,
    `bindings/_mojolearn_svm.mojo::_iforest_export`): the forest the token
    names when its key matches, else a fresh fit from `train` (kept under a
    new token on a resident binary). Destinations 0 ask for the sizes only.
    `info` takes SIX float64: offset_, max_samples_, n_features_in_, token,
    trees, nodes. Runs with the GIL released (the caller's)."""
    var r = request.fit.copy()
    var key = IFResidentKey(
        r.train, r.n_train, r.n_features, r.n_estimators, r.max_samples_mode,
        r.max_samples_int, r.max_samples_frac, r.max_depth, r.max_features_mode,
        r.max_features_int, r.max_features_frac, r.bootstrap, r.random_state,
        r.contamination_auto, r.contamination,
    )
    var write = request.forest.offsets != 0
    var dst = _forest_words(request.forest)
    var ip = f64_ptr(r.info)
    # The sizes call keeps its forest in the store on every route, so the
    # copy call (same token) never fits again; a refit-per-call binary drops
    # it after the copy.
    var held = if_host_resident_take(r.token, key)
    var new_token = 0
    if len(held) == 0:
        new_token = if_host_resident_new_token()
    var n_trees = 0
    var n_nodes = 0
    try:
        if_host_resident_fit_if_empty(held, key, new_token)
        var sizes = if_host_forest_sizes(held[0].fitted)
        n_trees = sizes[0]
        n_nodes = sizes[1]
        if write:
            if n_trees != dst.n_trees or n_nodes != dst.total:
                raise Error("iforest_forest_export: the destinations hold " + String(dst.n_trees) + " trees and "
                            + String(dst.total) + " nodes, the forest has " + String(n_trees) + " and "
                            + String(n_nodes))
            if_host_forest_export(held[0].fitted, dst)
    except e:
        if new_token == 0:
            if_host_resident_put(held)
        raise e
    var held_token = held[0].token
    ip[0] = held[0].fitted.offset_
    ip[1] = Float64(held[0].fitted.max_samples_)
    ip[2] = Float64(key.n_features)
    ip[3] = Float64(held_token)
    ip[4] = Float64(n_trees)
    ip[5] = Float64(n_nodes)
    if IDN_IF_RESIDENT or not write:
        if_host_resident_put(held)
    return n_trees


def _iforest_forest_run(r: IFForestRunRequest) raises -> Int:
    """IF_OP_FOREST_RUN on the host (was the Python binding
    `iforest_forest_run`, the same body): ONE of `score_samples`,
    `decision_function` or `predict` over a SAVED compact forest: no
    training matrix and no fit. `want` 0, 1, 2. `token` 0 or the token an
    earlier call returned (that imported forest scores with no import).
    `info` takes FOUR float64 (offset_, max_samples_, n_features_in_,
    token). Runs with the GIL released (the caller's)."""
    var forest = _forest_words(r.forest)
    var n_features = r.n_features
    var n_query = r.n_query
    var want = r.want
    if want < 0 or want > IF_WANT_PREDICT:
        raise Error("iforest_forest_run: want=" + String(want) + " is not one of 0, 1, 2")
    var out_f32_address = 0
    var out_i32_address = 0
    if want == IF_WANT_PREDICT:
        out_i32_address = r.out_i32
    else:
        out_f32_address = r.out_f32
    var ip = f64_ptr(r.info)
    var key = if_imported_key(forest, n_features, r.max_samples, r.offset)
    var held = if_host_resident_take(r.token, key) if IDN_IF_RESIDENT else List[IForestHostEntry]()
    var new_token = 0
    if len(held) == 0:
        new_token = if_host_resident_new_token() if IDN_IF_RESIDENT else 0
    var run = IForestHostRun(List[Float32](), List[Int32](), Float64(-0.5), 0)
    try:
        if_host_imported_if_empty(held, key, new_token, forest, n_features, r.max_samples, r.offset)
        run = if_host_entry_query(held, r.query, n_query, n_features, want)
    except e:
        if new_token == 0 and IDN_IF_RESIDENT:
            if_host_resident_put(held)
        raise e
    var held_token = held[0].token
    comptime if IDN_IF_RESIDENT:
        if_host_resident_put(held)
    iforest_host_resident_outputs_run(
        run, want, out_i32_address, out_f32_address, n_query, n_features, held_token, ip
    )
    return n_query


# TOMBSTONE: iforest_forest_export, iforest_forest_run (the Python-argument bindings; save, pickle and a loaded model's CPU scores now call IF_OP_EXPORT / IF_OP_FOREST_RUN of the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees round 4; code recoverable at 0b76d181f1.


#: The member entry's publisher word (core/member_abi.mojo `member_publish`:
#: "any stable nonzero address of the image"). The svm host binding passed its
#: SVC table's slot; this image holds no SVC table, so it names its own word.
comptime _IFOREST_HOST_MEMBER_PUBLISHER = SharedSlot[IFEntryOwner, "MojolearnIForestHostMemberPublisherV1"]


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_iforest_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_iforest_host() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_iforest_host")
        module.def_function[iforest_host_numeric_mode_binding]("iforest_host_numeric_mode")
        module.def_function[iforest_host_vendor_binding]("iforest_host_vendor")
        module.def_function[iforest_host_column_binding]("iforest_host_column")
        module.def_function[iforest_host_sabotage_binding]("iforest_host_sabotage")
        module.def_function[iforest_vendor_binding]("iforest_vendor")
        module.def_function[iforest_numeric_mode_binding]("iforest_numeric_mode")
        module.def_function[iforest_resident_release_binding]("iforest_resident_release")
        # The IsolationForest entry (core/iforest_entry.mojo), CPU vendor 0.
        if_entry_publish["MojolearnSvmHostIForestEntryOwnerV1"](Int(GLOBAL_NUMERIC_MODE), 0, svm_host_iforest_entry_v1)
        # Its member entry (isolation_forest/isolation_forest_member.mojo), over that entry.
        isolation_forest_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(_IFOREST_HOST_MEMBER_PUBLISHER.get_or_create_ptr()))
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_iforest_host: ", error))

