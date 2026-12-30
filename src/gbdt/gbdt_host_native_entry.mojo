# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CPU COLUMN'S GBDT ENTRY: `gbdt_host_entry_native` over `GbdtHostNativeImage`, and the Gbdt member's image
`GbdtMemberHostNativeImage`, named by the family's route rows (gbdt/member_route_rows_p3gbdt.mojo).

TWO BINARIES IN ONE PROCESS (lane afam1-c audit, 2026-12-06): the process-wide state these bodies touch, each a `SharedSlot`
resolved BY NAME through the runtime's one global table (core/shared_slot.mojo: one value per name per process,
whichever binary creates it), so both binaries reach the SAME value and its ONE lock word:
  - the Gbdt member store, gbdt/gbdt_member.mojo `_STORE_NAME` "MojolearnGbdtMemberStoreV17": mint / free / lookup
    under the store's own lock (`synchronization`), the one-time resident build under the slot's
    `build_lock`. Both member entries (`gbdt_member_v2[...]` of either binary) take the same locks. SAFE.
  - core/host_predict_threads.mojo `_HOST_THREAD_POLICY` "MojolearnHostThreadPolicyV2" (the host task split): read
    once, the same value for both. SAFE.
  - nothing else: the host image holds no resident model (`resident()` False: no resident registry, no handle),
    the fits and predicts are pure functions of their arguments.
"""
from core.hostptr import f32_ptr, f64_ptr, u32_ptr
from core.native_descriptor_abi import NativeDescriptorError
from gbdt.fit_request import GbdtFitArgs, GbdtFitOutcome
from gbdt.mojolearn_gbdt_host_run import (
    gbdt_fit_native_run,
    gbdt_fit_ordered_rmse_run,
    gbdt_fit_two_level_feature_freq_run,
    gbdt_predict_multi_run,
)
from gbdt.gbdt_entry import gbdt_entry_dispatch, GbdtImage
from gbdt.gbdt_importance import gbdt_feature_importances_host
from gbdt.gbdt_member import GbdtMemberImage
from gbdt.host.gbdt_host_entries_impl import (
    _parse_model,
    gbdt_host_binary_margins_check,
    gbdt_host_binary_prediction_into,
    gbdt_host_model_dim,
    gbdt_host_predict_ctr_into,
    gbdt_host_predict_into,
    gbdt_host_text_has_ctr,
    gbdt_host_sigmoid_pair_into,
)


struct GbdtMemberHostNativeImage(GbdtMemberImage):
    """The host image holds no resident model (XG_CAP_RESIDENT clear), so a Gbdt member state here never holds a
    handle to release (bindings/_mojolearn_gbdt_host.mojo `_GbdtMemberHostImage`, the same body)."""

    @staticmethod
    def release(handle: Int) raises:
        raise Error("RuntimeError: mojolearn: the host gbdt image holds no resident model")


def gbdt_host_native_predict(text: String, x_address: Int, n_rows: Int, out_address: Int) raises -> Int:
    """XG_PREDICT: RAW approxes for a one-dimensional model, the feature count from the model, returns rows
    written (bindings/_mojolearn_gbdt_host.mojo `gbdt_predict_native`, the same body)."""
    var op = f32_ptr(out_address)
    _ = f32_ptr(x_address)
    if n_rows <= 0:
        raise Error("gbdt_predict: n_rows must be positive")
    if gbdt_host_text_has_ctr(text):
        # a CTR model: the raw columns expanded through the device's own bodies, then the same walk
        if gbdt_host_model_dim(text) != 1:
            raise Error(
                "predict_floats is one-dimensional; this model has"
                " approx_dim " + String(gbdt_host_model_dim(text))
                + ". Use predict_multi_floats, which returns"
                " [row * approx_dim + dim]."
            )
        _ = gbdt_host_predict_ctr_into(text, x_address, n_rows, 0, op)
        return n_rows
    var m = _parse_model(text)
    if m.dim != 1:
        raise Error(
            "predict_floats is one-dimensional; this model has"
            " approx_dim " + String(m.dim)
            + ". Use predict_multi_floats, which returns"
            " [row * approx_dim + dim]."
        )
    var n_features = len(m.fold_counts)
    var n_trees = len(m.tree_offsets) - 1
    gbdt_host_predict_into(m^, x_address, n_rows, n_features, n_trees, op)
    return n_rows


def gbdt_host_native_predict_multi(text: String, x_address: Int, n_rows: Int, out_address: Int,
                                   mode: Int, start: Int) raises -> Int:
    """XG_PREDICT_MULTI (`start`: the rows' own starting scores, 0 none): mode 0 RAW (`dim` columns), 1 SOFTMAX (`dim + 1`), 2 SIGMOID (`dim`), row-major; returns
    the width written (bindings/_mojolearn_gbdt_host.mojo `gbdt_predict_multi_native`, the same body)."""
    var op = f32_ptr(out_address)
    _ = f32_ptr(x_address)
    return gbdt_predict_multi_run(text, x_address, n_rows, mode, op, start)


def gbdt_host_native_feature_freq_fit(
    x_address: Int, y_address: Int, weights_address: Int, sources_address: Int, n_rows: Int, n_features: Int,
    n_weights: Int, n_sources: Int, learning_rate: Float32, l2_leaf_reg: Float32,
) raises -> String:
    """XG_FEATURE_FREQ_FIT: the model text back (bindings/_mojolearn_gbdt_host.mojo
    `gbdt_fit_two_level_feature_freq_native`, the same body; the seed reaches no bit, as there)."""
    _ = f32_ptr(x_address)
    _ = f32_ptr(y_address)
    _ = f32_ptr(weights_address)
    var sp = u32_ptr(sources_address)
    return gbdt_fit_two_level_feature_freq_run(
        x_address, y_address, sp, n_rows, n_features, n_weights,
        n_sources, learning_rate, l2_leaf_reg, weights_address,
    )


def gbdt_host_native_ordered_fit(
    x_address: Int, y_address: Int, weights_address: Int, permutation_address: Int, n_rows: Int, n_features: Int,
    n_weights: Int, n_permutation: Int, n_estimators: Int, max_depth: Int, border_count: Int,
    learning_rate: Float32, l2_leaf_reg: Float32,
) raises -> String:
    """XG_ORDERED_FIT: the model text back (bindings/_mojolearn_gbdt_host.mojo `gbdt_fit_ordered_rmse_native`,
    the same body)."""
    return gbdt_fit_ordered_rmse_run(
        x_address, y_address, weights_address, permutation_address,
        n_rows, n_features, n_weights, n_permutation, n_estimators,
        max_depth, border_count, learning_rate, l2_leaf_reg,
    )


def gbdt_host_native_sigmoid_pair(raw_address: Int, out_address: Int, count: Int) raises -> Int:
    """XG_SIGMOID_PAIR: `dst[2 * i] = 1 - p`, `dst[2 * i + 1] = p`, both buffers float64
    (bindings/_mojolearn_gbdt_host.mojo `gbdt_sigmoid_pair_native`, the same body)."""
    var rp = f64_ptr(raw_address)
    var op = f64_ptr(out_address)
    if count < 0:
        raise Error("gbdt_sigmoid_pair: n must be non-negative")
    gbdt_host_sigmoid_pair_into(rp, op, count)
    return count


def _gbdt_host_native_binary[probabilities: Bool, dtype: DType](raw_address: Int, address: Int, n: Int) raises -> Int:
    """The GradientBoostingClassifier adapter's two transforms, with the same checks in the same words
    (bindings/_mojolearn_gbdt_host.mojo `_gbdt_binary_native`, the same body)."""
    if n <= 0 or n > 2147483647:
        raise Error("binary prediction: positive n<=Int32.max required")
    var rp = f32_ptr(raw_address)
    if address == 0:
        raise Error("binary prediction: null output")
    var op = MutPointer[Scalar[dtype], MutUntrackedOrigin](unsafe_from_address=address)
    gbdt_host_binary_margins_check(rp, n)
    var count = 2 * n if probabilities else n
    gbdt_host_binary_prediction_into[probabilities, dtype](rp, op, n)
    return count


def gbdt_host_native_binary(probabilities: Bool, raw_address: Int, address: Int, n: Int) raises -> Int:
    """XG_BINARY: `[1 - p, p]` per margin, Float32, or the Int32 class code."""
    if probabilities:
        return _gbdt_host_native_binary[True, DType.float32](raw_address, address, n)
    return _gbdt_host_native_binary[False, DType.int32](raw_address, address, n)


struct GbdtHostNativeImage(GbdtImage):
    """The host image's gbdt operations (bindings/_mojolearn_gbdt_host.mojo `_GbdtHostImage`, the same bodies):
    no row-major fit, no resident model."""

    @staticmethod
    def fit(row_major: Bool, args: GbdtFitArgs) raises -> GbdtFitOutcome:
        if row_major:
            raise Error("AttributeError: mojolearn: this gbdt binding has no gbdt_fit_rowmajor")
        return gbdt_fit_native_run(args)

    @staticmethod
    def row_major() -> Bool:
        return False

    @staticmethod
    def model_dim(text: String) raises -> Int:
        return gbdt_host_model_dim(text)

    @staticmethod
    def predict(text: String, x: Int, n_rows: Int, dst: Int) raises -> Int:
        return gbdt_host_native_predict(text, x, n_rows, dst)

    @staticmethod
    def predict_multi(text: String, x: Int, n_rows: Int, dst: Int, mode: Int, start: Int) raises -> Int:
        return gbdt_host_native_predict_multi(text, x, n_rows, dst, mode, start)

    @staticmethod
    def binary(probabilities: Bool, raw: Int, dst: Int, n: Int) raises -> Int:
        return gbdt_host_native_binary(probabilities, raw, dst, n)

    @staticmethod
    def sigmoid_pair(raw: Int, dst: Int, n: Int) raises -> Int:
        return gbdt_host_native_sigmoid_pair(raw, dst, n)

    # The host image holds no device-resident model: the per-call parse runs.
    @staticmethod
    def resident() -> Bool:
        return False

    @staticmethod
    def resident_prepare(text: String) raises -> Int:
        raise Error("AttributeError: mojolearn: this gbdt binding has no gbdt_resident_prepare")

    @staticmethod
    def resident_predict(handle: Int, x: Int, n_rows: Int, dst: Int, mode: Int, row_major: Bool,
                         start: Int) raises -> Int:
        raise Error("AttributeError: mojolearn: this gbdt binding has no gbdt_resident_predict")

    @staticmethod
    def resident_oob(handle: Int, x: Int, y: Int, weights: Int, start: Int, n_rows: Int, n_stages: Int,
                     class_stages: Bool, seed: Int, loss: Int, subsample: Float32, alpha: UInt64, dst: Int) raises -> Int:
        raise Error("AttributeError: mojolearn: this gbdt binding has no gbdt_resident_oob")

    @staticmethod
    def ordered_fit(x: Int, y: Int, weights: Int, permutation: Int, n_rows: Int, n_features: Int, n_weights: Int,
                    n_permutation: Int, n_estimators: Int, max_depth: Int, border_count: Int,
                    learning_rate: Float32, l2_leaf_reg: Float32) raises -> String:
        return gbdt_host_native_ordered_fit(x, y, weights, permutation, n_rows, n_features, n_weights,
            n_permutation, n_estimators, max_depth, border_count, learning_rate, l2_leaf_reg)

    @staticmethod
    def feature_freq_fit(x: Int, y: Int, weights: Int, sources: Int, n_rows: Int, n_features: Int, n_weights: Int,
                         n_sources: Int, learning_rate: Float32, l2_leaf_reg: Float32,
                         random_seed: Int) raises -> String:
        return gbdt_host_native_feature_freq_fit(x, y, weights, sources, n_rows, n_features, n_weights,
            n_sources, learning_rate, l2_leaf_reg)

    @staticmethod
    def importances(text: String, x: Int, n_rows: Int, n_input: Int, row_major: Bool, weights: Int,
                    n_weights: Int, dst: Int, pairs: Int, n_leaves: Int) raises -> Int:
        # XG_IMPORTANCES: the host column, the same bodies and fold order as the device column
        var values = gbdt_feature_importances_host(text, x, n_rows, n_input, row_major, weights, n_weights,
                                                   pairs_addr=pairs, n_leaves=n_leaves)
        var into = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        for c in range(len(values)):  # small-loop(one word per input column: the result copy)
            into[unsafe_offset=c] = values[c]
        return len(values)

    @staticmethod
    def slot_nan(x_word: Int, count: Int) raises -> Int:
        # XG_SLOT_NAN: the host image answers no XG_CAP_FIT_SLOT_X, so no member hands it a fold X word.
        raise Error("RuntimeError: the host gbdt image reads no fold X word")

    @staticmethod
    def slot_category_fit(x_word: Int, n_rows: Int, n_cols: Int, columns: Int, n_cat: Int, dst: Int,
                          capacity: Int) raises -> Int:
        raise Error("RuntimeError: the host gbdt image reads no fold X word")


def gbdt_host_entry_native(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The host image's gbdt entry (`GBDT_ENTRY_ABI`, gbdt/fit_request.mojo) for a caller that holds no GIL and no
    Python: the dispatch of `gbdt_host_entry_v1` with no release around it (that caller has nothing to release;
    the operations of the image never touch the GIL)."""
    return gbdt_entry_dispatch[GbdtHostNativeImage](operation, aa, na, pp, np, ff, nf, result, context, sink)
