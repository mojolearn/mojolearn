# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of RandomSurvivalForest's settings (lane typed-core-L2, 2026-12-04; docs/plans/TYPED_CORE.md): the decisions
the door (bindings/survx_rsf_door.mojo) made while it read `max_features`, on typed values only.

    rsf_features_word        a `max_features` word -> RSF_FEATURES_SQRT / RSF_FEATURES_LOG2, refused in words
    rsf_features_fraction    None (RSF_FEATURES_ALL), 'sqrt' or 'log2' -> the builder's fraction: 'sqrt' the
                             correctly rounded root, 'log2' the pinned `portable_log2_64` (the forms of
                             bindings/forest_config_run.mojo `forest_features_fraction`)
    rsf_features_count       an int count -> its fraction, refused outside [1, d]
    rsf_features_real        a float fraction, refused outside (0, 1]

Wave 2 (2026-12-04): every other decision of the door, the same expression at the same point:

    rsf_check_settings       the settings' ranges, in the door's order
    rsf_check_labels         the event field 0/1, the time field finite, at least one event
    rsf_samples_count / rsf_samples_real   max_samples as a count of the n samples or a fraction
    rsf_fit_plan             the slots, the node bound and the room; rsf_fit_refuse the room's refusal
    rsf_fit_ints / rsf_fit_floats   the fit request's words (the native check builds them with the same functions)
    rsf_fit_nodes / rsf_curve_words  the fitted node count and the curves' word count PACK copies
    rsf_check_which / rsf_check_return_array / rsf_check_features / rsf_unique_times / rsf_outputs   the predict
    rsf_check_rows / rsf_check_column / rsf_check_fitted   the operands' and the fitted arrays' shapes

Every expression is the one the door had, so no value changes. No Python object.
"""
from std.math import sqrt
from std.memory import bitcast
from checks.numerics import portable_log2_64
from survx.rsf_words import FI_NODES, rsf_node_bound, RSF_OUT_RISK, RSF_OUT_CHF, RSF_OUT_SURV

comptime RSF_WHO = "mojolearn.survx.RandomSurvivalForest"

comptime RSF_MAX_WORD = 2147483647
#: The forest builder's defaults the estimator does not expose (bindings/mojolearn/randomforest.py: cuML's
#: n_streams=4, max_batch_size=4096).
comptime RSF_STREAMS = 4
comptime RSF_BATCH = 4096
#: The prediction a RSF_DOOR_PREDICT call returns (its `which` word).
comptime RSF_PREDICT_RISK = 0
comptime RSF_PREDICT_CHF = 1
comptime RSF_PREDICT_SURVIVAL = 2

comptime RSF_FEATURES_ALL = 0
comptime RSF_FEATURES_SQRT = 1
comptime RSF_FEATURES_LOG2 = 2


def rsf_features_word(s: String) raises -> Int:
    if s == "sqrt":
        return RSF_FEATURES_SQRT
    if s == "log2":
        return RSF_FEATURES_LOG2
    raise Error("ValueError: " + RSF_WHO + ": max_features must be 'sqrt', 'log2', None, an int or a float in "
                + "(0, 1], got '" + s + "'")


def rsf_features_fraction(form: Int, d: Int) -> Float64:
    if form == RSF_FEATURES_SQRT:
        return sqrt(Float64(d)) / Float64(d)
    if form == RSF_FEATURES_LOG2:
        return portable_log2_64(Float64(max(2, d))) / Float64(d)
    return 1.0


def rsf_features_count(k: Int, d: Int) raises -> Float64:
    if k < 1 or k > d:
        raise Error("ValueError: " + RSF_WHO + ": max_features=" + String(k) + " is outside [1, " + String(d) + "]")
    return Float64(k) / Float64(d)


def rsf_features_real(x: Float64) raises -> Float64:
    if not (x > Float64(0) and x <= Float64(1)):
        raise Error("ValueError: " + RSF_WHO + ": max_features must be in (0, 1] as a float, got " + String(x))
    return x



# ---------------------------------------------------------------- wave 2


def rsf_check_settings(n_trees: Int, max_depth: Int, min_split: Int, min_leaf: Int, seed: Int, n_bins: Int,
                       leaves_given: Bool, max_leaves: Int, min_impurity: Float64) raises:
    if n_trees < 1 or n_trees > 100000:
        raise Error("ValueError: " + RSF_WHO + ": n_estimators must be in [1, 100000], got " + String(n_trees))
    if max_depth < 0 or max_depth > RSF_MAX_WORD:
        raise Error("ValueError: " + RSF_WHO + ": max_depth must be None or a nonnegative int")
    if min_split < 2:
        raise Error("ValueError: " + RSF_WHO + ": min_samples_split must be at least 2, got " + String(min_split))
    if min_leaf < 1:
        raise Error("ValueError: " + RSF_WHO + ": min_samples_leaf must be at least 1, got " + String(min_leaf))
    if seed < 0 or seed > RSF_MAX_WORD:
        raise Error("ValueError: " + RSF_WHO + ": random_state must be None or an int in [0, 2^31 - 1]")
    if n_bins < 2 or n_bins > 1024:
        raise Error("ValueError: " + RSF_WHO + ": n_bins must be in [2, 1024], got " + String(n_bins))
    if leaves_given and max_leaves < 2:
        raise Error("ValueError: " + RSF_WHO + ": max_leaf_nodes must be None or at least 2")
    if not (min_impurity >= Float64(0)):
        raise Error("ValueError: " + RSF_WHO + ": min_impurity_decrease must be nonnegative")


@always_inline
def _rsf_inf32() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


def rsf_check_labels(ev: Int, tm: Int, n: Int) raises:
    """The event words 0 or 1, the time words finite, at least one event (float32 words at `ev`, `tm`)."""
    var any_event = False
    var ep = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ev)
    var tp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=tm)
    for i in range(n):  # driver-loop: over the samples (admission of the event and time words)
        var e = ep[unsafe_offset=i]
        if not (e == Float32(0) or e == Float32(1)):
            raise Error("ValueError: " + RSF_WHO + ": the event field must hold 0/1 or False/True (sample "
                        + String(i) + ")")
        var t = tp[unsafe_offset=i]
        if not (t == t) or t == _rsf_inf32() or t == -_rsf_inf32():
            raise Error("ValueError: " + RSF_WHO + ": the time field must be finite (sample " + String(i) + ")")
        if e == Float32(1):
            any_event = True
    if not any_event:
        raise Error("ValueError: " + RSF_WHO + ": all samples are censored")


def rsf_samples_count(k: Int, n: Int) raises -> Float64:
    if k < 1 or k > n:
        raise Error("ValueError: " + RSF_WHO + ": max_samples=" + String(k) + " is outside [1, " + String(n) + "]")
    return Float64(k) / Float64(n)


def rsf_samples_real(x: Float64) raises -> Float64:
    if not (x > Float64(0) and x <= Float64(1)):
        raise Error("ValueError: " + RSF_WHO + ": max_samples must be in (0, 1] as a float")
    return x


@fieldwise_init
struct RsfFitPlan(ImplicitlyCopyable, Movable):
    """The fit request's sizes: the grid's time slots (T + 1), one tree's node bound and the forest's node room."""
    var n: Int
    var d: Int
    var slots: Int
    var n_trees: Int
    var max_depth: Int
    var max_leaves: Int
    var n_bins: Int
    var min_leaf: Int
    var min_split: Int
    var bootstrap: Bool
    var seed: Int
    var bound: Int
    var cap: Int


def rsf_fit_plan(n: Int, d: Int, unique_times: Int, n_trees: Int, max_depth: Int, max_leaves: Int, n_bins: Int,
                 min_leaf: Int, min_split: Int, bootstrap: Bool, seed: Int, max_samples: Float64) -> RsfFitPlan:
    var slots = unique_times + 1
    var bound = rsf_node_bound(n, max_depth, max_leaves, min_leaf, bootstrap, max_samples)
    return RsfFitPlan(n, d, slots, n_trees, max_depth, max_leaves, n_bins, min_leaf, min_split, bootstrap, seed,
                      bound, n_trees * bound)


def rsf_fit_refuse(plan: RsfFitPlan) raises:
    var words = plan.cap * 2 * plan.slots
    if words > RSF_MAX_WORD:
        raise Error("ValueError: " + RSF_WHO + ": the forest's leaf curves could hold " + String(words)
                    + " words, above " + String(RSF_MAX_WORD) + "; raise min_samples_leaf, lower max_depth or "
                    + "n_estimators")


def rsf_fit_ints(plan: RsfFitPlan, tree_start: Int = 0, low: Bool = False) -> List[Int]:
    """`tree_start`: how many trees the forest already holds (warm_start), 0 for a forest of its own. `low`: FW_LOW."""
    var ints: List[Int] = [plan.n, plan.d, plan.slots, plan.n_trees, plan.max_depth, plan.max_leaves, plan.n_bins,
                           plan.min_leaf, plan.min_split, 1 if plan.bootstrap else 0, plan.seed, RSF_STREAMS,
                           RSF_BATCH, plan.bound, tree_start, 1 if low else 0]
    return ints^


def rsf_leaf_rows(min_leaf: Int, fraction: Float64, n: Int, bootstrap: Bool, max_samples: Float64) raises -> Int:
    """min_weight_fraction_leaf (lane w1289b): the fewest rows a leaf may hold, the larger of min_samples_leaf and that
    share of the rows a tree is grown on, each weighing 1 a draw (scikit-survival: min_weight_leaf = the fraction times
    the sum of the draws' counts, and a child of less weight is no child). The rows drawn are the builder's own count
    (ensemble/host/rf_oracle.mojo `n_sampled_rows_host`: float32, halves up). Once a fit."""
    if not (fraction >= 0.0 and fraction <= 0.5):
        raise Error("ValueError: The 'min_weight_fraction_leaf' parameter of RandomSurvivalForest must be a float in the "
                    + "range [0.0, 0.5]. Got " + String(fraction) + " instead.")
    var rows = n
    if bootstrap:
        var x = Float32(max_samples) * Float32(n)
        rows = Int(x)
        if x - Float32(rows) >= Float32(0.5):
            rows += 1
    var share = fraction * Float64(rows)
    var least = Int(share)
    if Float64(least) < share:
        least += 1
    return max(min_leaf, least)


def rsf_warm_trees(n_trees: Int, held: Int) raises -> Int:
    """warm_start on a fitted forest of `held` trees: how many to add; scikit-learn's refusal of fewer."""
    if n_trees < held:
        raise Error("ValueError: n_estimators=" + String(n_trees) + " must be larger or equal to len(estimators_)="
                    + String(held) + " when warm_start==True")
    return n_trees - held


def rsf_warm_refuse(what: String) raises:
    raise Error("ValueError: " + RSF_WHO + ": warm_start=True adds trees to the fitted forest, whose " + what
                + "; fit with warm_start=False to grow a new one")


def rsf_fit_floats(max_features: Float64, max_samples: Float64, min_impurity: Float64) -> List[Float64]:
    var floats: List[Float64] = [max_features, max_samples, min_impurity]
    return floats^


@always_inline
def rsf_unique_times(ginfo: Float32) -> Int:
    """The grid's unique event times T (the grid's info word)."""
    return Int(ginfo)


@always_inline
def rsf_fit_nodes(finfo: Int) -> Int:
    """The fitted forest's node count (the fit's info words at `finfo`)."""
    return Int(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=finfo)[unsafe_offset=FI_NODES])


@always_inline
def rsf_curve_words(nodes: Int, slots: Int) -> Int:
    return nodes * 2 * slots


def rsf_check_which(which: Int) raises:
    if which < RSF_PREDICT_RISK or which > RSF_PREDICT_SURVIVAL:
        raise Error("RuntimeError: " + RSF_WHO + ": unknown prediction " + String(which))


def rsf_check_return_array(return_array: Bool) raises:
    if not return_array:
        raise Error("NotImplementedError: " + RSF_WHO + ": return_array=False (step-function objects) is not "
                    + "available; the values at unique_times_ are returned as an array")


def rsf_check_features(d: Int, d_fit: Int) raises:
    if d != d_fit:
        raise Error("ValueError: " + RSF_WHO + ": X has " + String(d) + " features, but the forest was fitted with "
                    + String(d_fit))


def rsf_outputs(which: Int) -> Int:
    """The one output a predict returns (survx/rsf_words.mojo PW_OUTPUTS): the device column downloads only it."""
    var outputs = RSF_OUT_RISK
    if which == RSF_PREDICT_CHF:
        outputs = RSF_OUT_CHF
    elif which == RSF_PREDICT_SURVIVAL:
        outputs = RSF_OUT_SURV
    return outputs


def rsf_check_rows(ndim: Int, what: String) raises:
    if ndim != 2:
        raise Error("ValueError: " + RSF_WHO + ": " + what + " must be two-dimensional (n_samples, n_features), got "
                    + String(ndim) + " dimensions")


def rsf_check_column(ndim: Int, length: Int, n: Int, what: String) raises:
    """`length`: the column's length when it is one-dimensional (UNPACK reads it only then)."""
    if ndim != 1 or length != n:
        raise Error("ValueError: " + RSF_WHO + ": " + what + " must hold one value per sample (" + String(n) + ")")


def rsf_check_fitted(nodes: Int, quesval: Int, left: Int, curves: Int, slots: Int) raises:
    if quesval != nodes or left != nodes or curves != rsf_curve_words(nodes, slots):
        raise Error("ValueError: " + RSF_WHO + ": the fitted arrays do not agree")
