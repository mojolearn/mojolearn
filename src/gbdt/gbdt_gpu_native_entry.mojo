# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GBDT GPU IMAGE'S ENTRY, PYTHON-FREE (lane fam2-c, 2026-12-06): `_GbdtGpuImage` (the GbdtImage of
gbdt/gbdt_entry.mojo), `_GbdtMemberGpuImage` (the Gbdt member's resident release) and the native operation bodies
they call, moved here VERBATIM from the binding (bindings/_mojolearn_gbdt.mojo at e28c3d5c67) so that the C
library's GPU column (core/member_route_rows_fam2c.mojo, built by tools/ops/capi_build.sh with no bindings/ and no
Python) runs the SAME gbdt entry and member as the Python GPU image. The forest's move is the precedent
(ensemble/mojolearn_rf_gpu_run.mojo, lane CAPI-DEVICES); the host image's twin is gbdt/gbdt_host_native_entry.mojo.

ONE BODY, TWO ENTRIES:
  * `gbdt_gpu_entry_native` (here): the dispatch, bare, for a caller holding no GIL and no Python (the C library, a
    Mojo check);
  * `gbdt_gpu_entry_v1` (bindings/_mojolearn_gbdt.mojo, published by the image): the same dispatch with the GIL
    released around the long operations (`gbdt_entry_releases`), unchanged: the moved bodies never touched the GIL
    (the binding's entry and its Python wrappers already released around them, lane fx-gil), so NOTHING of the
    GIL handling moved and no body changed. The binding's Python entries (`gbdt_fit`, `gbdt_resident_prepare`,
    `gbdt_resident_release`, `gbdt_resident_info`, the binary-prediction kernel check) still release around these
    same bodies, as before.

TWO BINARIES IN ONE PROCESS (the C library beside the `_mojolearn_gbdt` image): the state these bodies touch is the
resident-model registry (gbdt/resident_model.mojo GBDT_MODEL_REGISTRY) under its lock word (gbdt/mojolearn_gbdt_run.mojo
`_GBDT_REGISTRY_LOCK`, a SharedSlot by name), the image's device context (`process_ctx[_DEVCTX_SLOT]`, a named slot)
and the Gbdt member store (gbdt/gbdt_member.mojo, a SharedSlot by name with its own lock): one value per name per
process, whichever binary creates it, so both reach the same value under the same lock. The C library never
PUBLISHES this entry or its member (the gbdt entry table and the Gbdt member table refuse a second publisher): its
route will name `gbdt_gpu_entry_native` and `gbdt_member_v2[_GbdtMemberGpuImage]` directly in the MemberPlan.
NOT YET IN THE C LIBRARY (lane afam2-c): while every Gbdt estimator is `c_pending` the GPU C library does not import
this module (core/member_route_rows_fam2c.mojo, THE GBDT GPU GUARD: the kernel-dropping defect of
bindings/_mojolearn_gbdt.mojo:8-28); today only the `_mojolearn_gbdt` image compiles it.

SERIAL BY NATURE at this level: one gbdt operation per call; the fits and predicts are parallel inside (the device
kernels).
"""
from std.sys.compile import is_defined
from gbdt.gbdt_entry import gbdt_entry_dispatch, GbdtImage
from core.native_descriptor_abi import NativeDescriptorError
from gbdt.fit_request import GbdtFitArgs, GbdtFitOutcome
from gbdt.gbdt_member import GbdtMemberImage
from gbdt.fold_x_scan import fold_x_first_nan
from gbdt.data.category_map_device import fold_x_category_fit_into
from gbdt.gpu_data.sym_feat_switches import GBDT_QUANT_DEVICE
from gbdt.binary_prediction import binary_prediction_device, sigmoid_f64_device
from gbdt.gpu_importance import gbdt_feature_importances_device
from core.neural_context import process_ctx
from gbdt.estimator import (
    gbdt_fit_row_major_available,
    gbdt_model_dim,
    gbdt_predict,
    gbdt_predict_multi,
)
from gbdt.resident_model import (
    ResidentGbdtModel,
    gbdt_resident_info,
    gbdt_resident_release,
)
from gbdt.mojolearn_gbdt_run import (
    _DEVCTX_SLOT,
    _f32_ptr,
    _f64_ptr,
    _gbdt_device_plan,
    _gbdt_lock,
    _gbdt_lock_word,
    _gbdt_locked_insert_run,
    _gbdt_locked_oob,
    _gbdt_locked_predict,
    _gbdt_unlock,
    _i64_ptr,
    _u32_ptr,
    gbdt_fit_native_run,
    gbdt_fit_ordered_rmse_run,
    gbdt_fit_two_level_feature_freq_run,
)


def gbdt_binary_native(probabilities: Bool, raw_address: Int, address: Int, n: Int) raises -> Int:
    """The adapters' binary transforms (XG_BINARY): n Float32 margins to the
    Float32 pair `[1 - p, p]` (2 n values) or the Int32 class code (n).
    Both perform the arithmetic/selection on GPU. GIL-free (see
    `gbdt_gpu_entry_v1`): the caller released it or holds none."""
    if n <= 0 or n > 2147483647:
        raise Error("binary prediction: positive n<=Int32.max required")
    if raw_address == 0:
        raise Error("mojolearn: null buffer address")
    if address == 0:
        raise Error("binary prediction: null output")
    # cpu2-l6-bindings: upload from the caller's pointer, device
    # finiteness scan, output copied straight into the caller's buffer
    if probabilities:
        binary_prediction_device[True, DType.float32](raw_address, address, n)
    else:
        binary_prediction_device[False, DType.int32](raw_address, address, n)
    return 2 * n if probabilities else n


#: The identity gate's negative control for `gbdt_sigmoid_pair`: the same
#: define the forest and GBDT host walks take (`ensemble/forest_host_predict.mojo`),
#: passed to this build through MOJOLEARN_EXTRA_DEFINES. A build with it
#: writes the two probability columns swapped.
comptime GBDT_PAIR_SABOTAGE = is_defined["MOJOLEARN_FOREST_HOST_SABOTAGE"]()


def gbdt_sigmoid_pair_native(raw_address: Int, out_address: Int, count: Int) raises -> Int:
    """DEVIATION 2902 (lane/infer-speed-trees, 2026-09-17): both columns of
    a Logloss or CrossEntropy `predict_proba` in one pass, `dst[2 * i] =
    1 - p` and `dst[2 * i + 1] = p` with `p = 1 / (1 + exp(-raw[i]))`
    in double through `identical_exp64`, `n` rows, both buffers float64 and the caller's. `1.0 - p` is
    the one IEEE double subtraction the Python layer computed per row
    (DEVIATION 2333, retired where the binary carries this entry point);
    a lone subtraction has no fusion partner and no association, so the
    column's bits are the Python column's on every host. XG_SIGMOID_PAIR."""
    if count < 0:
        raise Error("gbdt_sigmoid_pair: n must be non-negative")
    if count > 0 and (raw_address == 0 or out_address == 0):
        raise Error("mojolearn: null buffer address")
    # cpu2-l6-bindings: `resident_link_kernel`'s pair, soft binary64,
    # on the device (`sigmoid_f64_kernel`); same words as the host loop
    sigmoid_f64_device(
        raw_address, out_address, count, True, GBDT_PAIR_SABOTAGE
    )
    return count


def _gbdt_locked_insert(var entry: ResidentGbdtModel) raises -> Int:
    """`gbdt_resident_prepare`'s registry step, under the lock word. The
    caller holds no GIL here (the entry released it, or a member's worker
    never had it), so the lock is never waited on with the GIL held."""
    var word = _gbdt_lock_word()
    _gbdt_lock(word)
    return _gbdt_locked_insert_run(word, entry^)


def gbdt_fit_native(row_major: Bool, params: GbdtFitArgs) raises -> GbdtFitOutcome:
    """Fit a gradient-boosted ensemble: `gbdt_fit_native_run`
    (gbdt/mojolearn_gbdt_run.mojo, which documents the slots). GIL-free:
    the image's entry (`gbdt_gpu_entry_v1`) or the Python entry
    releases it around the whole typed call; a member's worker holds none."""
    return gbdt_fit_native_run(row_major, params)


def gbdt_fit_rowmajor_native(args: GbdtFitArgs) raises -> GbdtFitOutcome:
    """The row-major fit's own refusal, then `gbdt_fit_native`."""
    if args.i(3) != 0:
        raise Error(
            "gbdt_fit_rowmajor takes raw float columns only; pass categorical"
            " or one-hot features through gbdt_fit"
        )
    return gbdt_fit_native(True, args)


def gbdt_predict_native(text: String, x_address: Int, n_rows: Int, out_address: Int) raises -> Int:
    """Apply a model returned by `gbdt_fit` (XG_PREDICT). Returns rows written.

    The feature count is not passed: it comes from the MODEL, which is the
    only place that cannot disagree with the quantization grid the model
    was fitted on.

    PREDICTIONS ARE RAW APPROXES for every loss, exactly as their `predict`
    without a `prediction_type` is. A Logloss caller applies the sigmoid.
    """
    var xp = _f32_ptr(x_address)
    var op = _f32_ptr(out_address)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var wrote = gbdt_predict(ctx, text, xp, n_rows, op)
    ctx.synchronize()
    return wrote


def gbdt_predict_multi_native(text: String, x_address: Int, n_rows: Int, out_address: Int, mode: Int,
                              start: Int) raises -> Int:
    """Apply a multi-dimensional model (XG_PREDICT_MULTI). Returns the width
    written. `start`: the rows' own starting scores (`seed_cursor`'s), 0 none.

    `mode` is 0 RAW, 1 SOFTMAX, 2 SIGMOID -- their `RawFormulaVal`,
    `Probability` and `MultiProbability`
    (`libs/model/eval_processing.h:186-226`).

    RAW and SIGMOID write `n_rows * dim`; SOFTMAX writes
    `n_rows * (dim + 1)`, because MultiClass's pinned class is a real
    class whose approx is zero. The caller must size the output for the
    widest case it may ask for; the return says which it got.
    """
    var xp = _f32_ptr(x_address)
    var op = _f32_ptr(out_address)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var width = gbdt_predict_multi(ctx, text, xp, n_rows, op, mode, start)
    ctx.synchronize()
    return width


def gbdt_resident_prepare_native(text: String) raises -> Int:
    """XG_RESIDENT_PREPARE: parse, pack and upload outside the registry
    lock; only the insert is locked. GIL-free (see `gbdt_gpu_entry_v1`)."""
    var entry = ResidentGbdtModel(text)
    return _gbdt_locked_insert(entry^)


def _gbdt_registry_release(handle: Int) raises:
    """The registry's release under its lock word. GIL-free."""
    var word = _gbdt_lock_word()
    _gbdt_lock(word)
    try:
        gbdt_resident_release(handle)
    except error:
        _gbdt_unlock(word)
        raise error^
    _gbdt_unlock(word)


def _gbdt_registry_info(handle: Int) raises -> List[Int]:
    """The registry's info words under its lock word. GIL-free."""
    var word = _gbdt_lock_word()
    _gbdt_lock(word)
    var info: List[Int]
    try:
        info = gbdt_resident_info(handle)
    except error:
        _gbdt_unlock(word)
        raise error^
    _gbdt_unlock(word)
    return info^


def gbdt_resident_predict_native(h: Int, x_address: Int, n_rows: Int, addr: Int, mode: Int,
                                 row_major: Bool, start: Int) raises -> Int:
    """Apply a prepared model (XG_RESIDENT_PREDICT). Returns the width
    written per row. `start`: the rows' own starting scores, 0 none.

    `mode` is 0 RAW, 1 SOFTMAX, 2 SIGMOID as `gbdt_predict_multi` takes
    them, plus 3 SIGMOID_PAIR: the Logloss and CrossEntropy `predict_proba`
    columns `[1 - p, p]` written as FLOAT64 (`gbdt_sigmoid_pair`'s two
    statements over the exact widening of the raw float32 value). Modes
    4..6 write int64 class codes (4: the FAST Logloss/CrossEntropy codes);
    every other mode writes float32, `n_rows * width` values row-major,
    exactly as `gbdt_predict` and `gbdt_predict_multi` write them.
    `row_major` says `x` is the C-order `[row * n_features + f]` block
    rather than the column-major one; the staging pass transposes it. The
    feature count comes from the prepared model. The caller holds `x` and
    the output for the length of the call."""
    var xp = _f32_ptr(x_address)
    var op32 = _f32_ptr(addr)
    var op64 = _f64_ptr(addr)
    var op64i = _i64_ptr(addr)
    return _gbdt_locked_predict(h, xp, n_rows, op32, op64, op64i, mode, row_major, start)


def gbdt_fit_two_level_feature_freq_native(
    x_address: Int, y_address: Int, weights_address: Int, sources_address: Int, n_rows: Int, n_features: Int,
    n_weights: Int, n_sources: Int, learning_rate: Float32, l2_leaf_reg: Float32, seed: Int,
) raises -> String:
    """Explicit mixed numeric/categorical two-level FeatureFreq fit
    (XG_FEATURE_FREQ_FIT): UInt32 source indices identify the dense
    categorical columns and every other column is numeric. Returns the
    model text. Buffers are borrowed from the caller for the call."""
    var xp = _f32_ptr(x_address)
    var yp = _f32_ptr(y_address)
    var wp = _f32_ptr(weights_address)
    var sp = _u32_ptr(sources_address)
    var random_seed = UInt64(seed)
    var device_plan = _gbdt_device_plan()
    return gbdt_fit_two_level_feature_freq_run(
        xp, n_rows, n_features, yp, wp, n_weights, sp, n_sources,
        learning_rate, l2_leaf_reg, random_seed, device_plan,
    )


def gbdt_fit_ordered_rmse_native(
    x_address: Int, y_address: Int, weights_address: Int, permutation_address: Int, n_rows: Int, n_features: Int,
    n_weights: Int, n_permutation: Int, n_estimators: Int, max_depth: Int, border_count: Int,
    learning_rate: Float32, l2_leaf_reg: Float32,
) raises -> String:
    """Numeric, single-permutation ordered RMSE (XG_ORDERED_FIT); returns
    normal model text. The permutation buffer holds UInt32 original row
    ids. Buffers remain borrowed from live arrays held by the caller for
    the duration of this call."""
    if n_rows < 4 or n_features < 1 or n_permutation != n_rows:
        raise Error("ordered RMSE requires >=4 rows, features and a full permutation")
    if n_weights != 0 and n_weights != n_rows:
        raise Error("ordered RMSE sample weight shape mismatch")
    _ = _f32_ptr(x_address)
    var yp = _f32_ptr(y_address)
    var wp = _f32_ptr(weights_address)
    var pp = _u32_ptr(permutation_address)
    var device_plan = _gbdt_device_plan()
    return gbdt_fit_ordered_rmse_run(
        x_address, yp, wp, pp, n_rows, n_features, n_weights,
        n_estimators, max_depth, border_count, learning_rate,
        l2_leaf_reg, device_plan,
    )


# ---- The image's native gbdt entry (lane calltable-gbdt-forest-dart,
# 2026-11-11; ABI gbdt/fit_request.mojo, table core/gbdt_entry_table.mojo):
# the GBDT doors fit, probe and read the model dimension through it instead
# of the binding's Python entries, which remain for the unconverted Python
# callers (bindings/mojolearn/ensemble*.py) and only UNPACK and PACK.

struct _GbdtMemberGpuImage(GbdtMemberImage):
    """The Gbdt member's resident-model release in this image (the registry
    step of `gbdt_resident_release_binding`, under the same lock word, with
    no interpreter: a member call runs without the GIL)."""

    @staticmethod
    def release(handle: Int) raises:
        _gbdt_registry_release(handle)


struct _GbdtGpuImage(GbdtImage):
    @staticmethod
    def fit(row_major: Bool, args: GbdtFitArgs) raises -> GbdtFitOutcome:
        if row_major:
            comptime if GBDT_QUANT_DEVICE:
                return gbdt_fit_rowmajor_native(args)
            raise Error("AttributeError: mojolearn: this gbdt binding has no gbdt_fit_rowmajor")
        return gbdt_fit_native(False, args)

    @staticmethod
    def row_major() -> Bool:
        comptime if GBDT_QUANT_DEVICE:
            return gbdt_fit_row_major_available()
        return False

    @staticmethod
    def model_dim(text: String) raises -> Int:
        return gbdt_model_dim(text)

    @staticmethod
    def predict(text: String, x: Int, n_rows: Int, dst: Int) raises -> Int:
        return gbdt_predict_native(text, x, n_rows, dst)

    @staticmethod
    def predict_multi(text: String, x: Int, n_rows: Int, dst: Int, mode: Int, start: Int) raises -> Int:
        return gbdt_predict_multi_native(text, x, n_rows, dst, mode, start)

    @staticmethod
    def binary(probabilities: Bool, raw: Int, dst: Int, n: Int) raises -> Int:
        return gbdt_binary_native(probabilities, raw, dst, n)

    @staticmethod
    def sigmoid_pair(raw: Int, dst: Int, n: Int) raises -> Int:
        return gbdt_sigmoid_pair_native(raw, dst, n)

    @staticmethod
    def resident() -> Bool:
        return True

    @staticmethod
    def resident_prepare(text: String) raises -> Int:
        return gbdt_resident_prepare_native(text)

    @staticmethod
    def resident_predict(handle: Int, x: Int, n_rows: Int, dst: Int, mode: Int, row_major: Bool,
                         start: Int) raises -> Int:
        return gbdt_resident_predict_native(handle, x, n_rows, dst, mode, row_major, start)

    @staticmethod
    def resident_oob(handle: Int, x: Int, y: Int, weights: Int, start: Int, n_rows: Int, n_stages: Int,
                     class_stages: Bool, seed: Int, loss: Int, subsample: Float32, alpha: UInt64, dst: Int) raises -> Int:
        return _gbdt_locked_oob(handle, _f32_ptr(x), n_rows, y, weights, start, n_stages, class_stages, UInt64(seed),
                                loss, subsample, alpha, dst)

    @staticmethod
    def ordered_fit(x: Int, y: Int, weights: Int, permutation: Int, n_rows: Int, n_features: Int, n_weights: Int,
                    n_permutation: Int, n_estimators: Int, max_depth: Int, border_count: Int,
                    learning_rate: Float32, l2_leaf_reg: Float32) raises -> String:
        return gbdt_fit_ordered_rmse_native(x, y, weights, permutation, n_rows, n_features, n_weights,
            n_permutation, n_estimators, max_depth, border_count, learning_rate, l2_leaf_reg)

    @staticmethod
    def feature_freq_fit(x: Int, y: Int, weights: Int, sources: Int, n_rows: Int, n_features: Int, n_weights: Int,
                         n_sources: Int, learning_rate: Float32, l2_leaf_reg: Float32,
                         random_seed: Int) raises -> String:
        return gbdt_fit_two_level_feature_freq_native(x, y, weights, sources, n_rows, n_features, n_weights,
            n_sources, learning_rate, l2_leaf_reg, random_seed)

    @staticmethod
    def importances(text: String, x: Int, n_rows: Int, n_input: Int, row_major: Bool, weights: Int,
                    n_weights: Int, dst: Int) raises -> Int:
        # XG_IMPORTANCES (lane mf-imp6): the device column on this image's
        # process context; it synchronizes before it returns.
        var ctx = process_ctx[_DEVCTX_SLOT]()
        return gbdt_feature_importances_device(ctx, text, x, n_rows, n_input, row_major, weights, n_weights, dst)

    @staticmethod
    def slot_nan(x_word: Int, count: Int) raises -> Int:
        # XG_SLOT_NAN (lane vdf2-tail2): the member's nan_mode='Forbidden'
        # refusal over the fold slot, a device reduction on this image's
        # context; one word comes home.
        return fold_x_first_nan(process_ctx[_DEVCTX_SLOT](), x_word, count)

    @staticmethod
    def slot_category_fit(x_word: Int, n_rows: Int, n_cols: Int, columns: Int, n_cat: Int, dst: Int,
                          capacity: Int) raises -> Int:
        # XG_SLOT_CATEGORY_FIT (lane vdf2-gbdtcat2): the member's
        # `_category_fit` over the fold slot on this image's context; the
        # codes are written into the slot, only the distinct keys come home.
        return fold_x_category_fit_into(process_ctx[_DEVCTX_SLOT](), x_word, n_rows, n_cols, columns, n_cat, dst,
                                        capacity)


def gbdt_gpu_entry_native(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The GPU image's gbdt entry (`GBDT_ENTRY_ABI`, gbdt/fit_request.mojo) for a caller that holds no GIL and no
    Python (the C library's GPU column, core/member_route_rows_fam2c.mojo; a Mojo check): the dispatch of
    `gbdt_gpu_entry_v1` with no release around it (that caller has nothing to release; the operations of the image
    never touch the GIL)."""
    return gbdt_entry_dispatch[_GbdtGpuImage](operation, aa, na, pp, np, ff, nf, result, context, sink)
