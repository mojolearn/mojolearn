# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The explicit host IsolationForest scoring's RUN decisions (lane typed-core-L4 wave 2, 2026-12-04;
docs/plans/TYPED_CORE.md): the output code of the operation, the scoring route (fitted samples or a saved forest), the
stored-knob resolution (max_samples / max_features modes, every value refusal), the width, shape and index refusals,
the saved forest's length check, the output layout, the resident-token replacement, the kernel-error words and the
fitted offset_ / max_samples_ the run reports. Typed words in, typed words out; the door
(bindings/host_iforest_native_door.mojo) reads the fields and wraps the outputs. Every function is the expression the
door wrote inline before (no value changes).
"""

#: The scoring outputs (`want` of the native entry): score_samples, decision_function, predict (int32 labels).
comptime HOST_IFOREST_WANT_SCORES = 0
comptime HOST_IFOREST_WANT_DECISION = 1
comptime HOST_IFOREST_WANT_LABELS = 2

#: The scoring routes: the fitted training samples, or a saved forest held without them.
comptime HOST_IFOREST_ROUTE_TRAIN = 0
comptime HOST_IFOREST_ROUTE_FOREST = 1

#: The constructor options the explicit host scoring refuses when set (value-dependent refusals).
comptime HOST_IFOREST_WARM_START = 0
comptime HOST_IFOREST_N_JOBS = 1
comptime HOST_IFOREST_VERBOSE = 2
comptime HOST_IFOREST_OUTPUT_TYPE = 3

#: The 32-bit index bound of the native kernels.
comptime _INDEX_BOUND = 2147483647


def host_iforest_want(operation: String) -> Int:
    """Was: bindings/host_inference_native_unpack.mojo's `2 if predict else (1 if decision_function else 0)`."""
    return HOST_IFOREST_WANT_LABELS if operation == "host_infer_predict" else (
        HOST_IFOREST_WANT_DECISION if operation == "host_infer_decision_function" else HOST_IFOREST_WANT_SCORES)


@fieldwise_init
struct HostIForestKnob(ImplicitlyCopyable, Movable):
    """A resolved max_samples / max_features knob: its mode word, its integer and its fraction."""
    var mode: Int
    var count: Int
    var fraction: Float64


def host_iforest_check_trees(trees: Int) raises:
    if trees < 1:
        raise Error("IsolationForest n_estimators must be at least one")


def host_iforest_samples_auto(is_auto: Bool) raises -> HostIForestKnob:
    """A string max_samples: 'auto' (any case) resolves to mode 0, 256, 1.0."""
    if not is_auto:
        raise Error("IsolationForest max_samples must be auto, a positive integer or a fraction")
    return HostIForestKnob(0, 256, 1.0)


def host_iforest_samples_count(count: Int) raises -> HostIForestKnob:
    if count < 1:
        raise Error("IsolationForest max_samples must be positive")
    return HostIForestKnob(1, count, 1.0)


def host_iforest_samples_fraction(fraction: Float64) raises -> HostIForestKnob:
    if not (fraction > 0.0 and fraction <= 1.0):
        raise Error("IsolationForest fractional max_samples must be in (0, 1]")
    return HostIForestKnob(2, 256, fraction)


def host_iforest_check_depth(present: Bool, depth: Int) raises:
    """`present` is `max_depth is not None` (the stored depth is -1 for None and is written before this refusal)."""
    if present and depth < 1:
        raise Error("IsolationForest max_depth must be None or positive")


def host_iforest_features_count(count: Int) raises -> HostIForestKnob:
    if count < 1:
        raise Error("IsolationForest integer max_features must be positive")
    return HostIForestKnob(1, count, 1.0)


def host_iforest_features_fraction(fraction: Float64) raises -> HostIForestKnob:
    if not (fraction > 0.0 and fraction <= 1.0):
        raise Error("IsolationForest fractional max_features must be in (0, 1]")
    return HostIForestKnob(0, 0, fraction)


def host_iforest_contamination_auto(is_auto: Bool) raises:
    if not is_auto:
        raise Error("IsolationForest contamination must be auto or in (0, .5]")


def host_iforest_contamination(fraction: Float64) raises -> Float64:
    if not (fraction > 0.0 and fraction <= 0.5):
        raise Error("IsolationForest contamination must be auto or in (0, .5]")
    return fraction


def host_iforest_check_seed(seed: Int) raises:
    if seed < 0 or seed > 4294967295:
        raise Error("IsolationForest random_state must fit uint32")


def host_iforest_refuse_option(which: Int, chosen: Bool) raises:
    """warm_start, n_jobs, verbose, output_type: each refused when set, in the door's read order."""
    if not chosen:
        return
    if which == HOST_IFOREST_WARM_START:
        raise Error("NotImplementedError: IsolationForest warm_start is not supported")
    if which == HOST_IFOREST_N_JOBS:
        raise Error("NotImplementedError: IsolationForest n_jobs is not supported")
    if which == HOST_IFOREST_VERBOSE:
        raise Error("NotImplementedError: IsolationForest verbose is not supported")
    raise Error("NotImplementedError: IsolationForest output_type is not supported")


def host_iforest_route(has_train: Bool, has_forest: Bool) raises -> Int:
    """A saved forest is scored only when the fitted samples are absent; neither is the not-fitted refusal."""
    if not has_train and has_forest:
        return HOST_IFOREST_ROUTE_FOREST
    if not has_train:
        raise Error("IsolationForest requires fit before scoring")
    return HOST_IFOREST_ROUTE_TRAIN


def host_iforest_check_width(query_features: Int, features: Int) raises:
    if query_features != features:
        raise Error("IsolationForest query width differs from fitted dimensions")


def host_iforest_check_train_shape(ndim: Int, columns: Int, features: Int) raises:
    """`columns` is read only for a 2-D sample block (the door's `or` never read shape[1] of another rank)."""
    if ndim != 2 or columns != features:
        raise Error("IsolationForest fitted sample shape differs from fitted dimensions")


def host_iforest_check_dims(features: Int, count: Int) raises:
    if features < 1 or count < 1 or count > _INDEX_BOUND // features:
        raise Error("IsolationForest fitted dimensions exceed native indexing")


def host_iforest_forest_trees(offsets: Int, total: Int, thresholds: Int, left: Int, right: Int) raises -> Int:
    """The tree count of a saved forest whose offsets hold trees + 1 words and whose four node arrays agree."""
    if offsets < 2 or thresholds != total or left != total or right != total:
        raise Error("IsolationForest saved forest arrays do not have matching lengths")
    return offsets - 1


def host_iforest_check_forest_fitted(has_max_samples: Bool, has_offset: Bool) raises:
    if not has_max_samples or not has_offset:
        raise Error("IsolationForest saved forest lacks its fitted offset_ or max_samples_")


@always_inline
def host_iforest_labels(want: Int) -> Bool:
    """predict writes int32 labels (`out_i32`); the scores are float32 (`out_f32`)."""
    return want == HOST_IFOREST_WANT_LABELS


@always_inline
def host_iforest_info_words(resident: Bool) -> Int:
    """The run's report: offset, max_samples, one more word, and the resident token when the binary keeps one."""
    return 4 if resident else 3


@always_inline
def host_iforest_widen(want: Int, public: Bool) -> Bool:
    """Public float32 scores are widened (host_tree_wide); labels never are."""
    return want != HOST_IFOREST_WANT_LABELS and public


@always_inline
def host_iforest_token_replaced(token: Int, held: Int, same: Bool) -> Bool:
    """A fresh forest replaced the held one (fitted-samples route)."""
    return token != held or not same


@always_inline
def host_iforest_forest_token_replaced(token: Int, held: Int, same: Bool) -> Bool:
    """The saved-forest route: a zero token keeps nothing."""
    return token != 0 and (token != held or not same)


@always_inline
def host_iforest_offset(reported: Float64) -> Float64:
    """offset_ is the run's float32 offset widened (the native threshold is float32)."""
    return Float64(Float32(reported))


@always_inline
def host_iforest_max_samples(reported: Float64) -> Int:
    return Int(reported)


def host_iforest_kernel_error(text: String, name: String) -> String:
    """A native refusal naming a non-finite input is the public NaN/infinity refusal; any other is
    HostIForestKernelError."""
    if ("NaN" in text or "Infinit" in text or "infinit" in text
            or "nonfinite" in text or "non-finite" in text
            or "not finite" in text or "requires finite" in text or "must be finite" in text):
        return "Input X contains NaN or infinity (" + name + ": " + text + ")"
    return "HostIForestKernelError: " + text
