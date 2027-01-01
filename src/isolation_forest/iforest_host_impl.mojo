# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed host entries of `bindings/_mojolearn_iforest_host.mojo`: the isolation
forest run over the oracle (`isolation_forest/checks/if_oracle.mojo`), with no
Python import. Moved whole from `svm/host/svm_host_impl.mojo` (lane
binding-split-1, 2026-11-28) when IsolationForest left the svm binding for a
binding of its own release family (trees): the bodies below are that file's,
character for character; only the file they live in changed."""
from std.time import perf_counter_ns

from core.hostptr import read_f32
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz
from isolation_forest.checks.if_oracle import (
    OracleForest,
    oracle_fit,
    oracle_missing_words,
    oracle_path_lengths,
    oracle_path_lengths_missing,
    oracle_scores,
)
from isolation_forest.estimator import (
    IF_RESIDENT_CAP,
    IFResidentKey,
    IF_WANT_DECISION_FUNCTION,
    IF_WANT_PREDICT,
    IF_WANT_SCORE_SAMPLES,
    percentile_linear_host,
)
from isolation_forest.impl.isolation_forest import (
    IF_params,
    if_missing_by_name_host,
)
from isolation_forest.impl.rng.xorwow import XORWOW_TABLES
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock


def _iforest_host_scores(
    forest: OracleForest, x: List[Float32], n_rows: Int, n_cols: Int
) raises -> List[Float32]:
    """`_score_samples_device`'s guards in its words, then the oracle's
    path lengths and PAPER scores (1 = anomaly, 0.5 = normal; the Python
    layer's negation is the caller's)."""
    if n_rows <= 0:
        raise Error("Invalid n_rows " + String(n_rows))
    if n_cols != forest.n_features:
        raise Error(
            "X_query has "
            + String(n_cols)
            + " features, the model was fitted with "
            + String(forest.n_features)
        )
    # (lane w1101b) a NaN is a missing value and an infinity is refused (isolation_forest/impl/missing_word.mojo):
    # the one parallel pass the finite test was; rows with a NaN take the walk that reads the forest's coded words,
    # its own when its fit saw a NaN, else made for this call from its leaves
    if if_missing_by_name_host("X_query", x, n_rows, n_cols):
        if forest.missing:
            return oracle_scores(
                forest, oracle_path_lengths_missing(forest, x, n_rows, n_cols, forest.marked, forest.marked_off)
            )
        var sides = oracle_missing_words(forest)
        return oracle_scores(
            forest, oracle_path_lengths_missing(forest, x, n_rows, n_cols, sides.words, sides.offsets)
        )
    var pl = oracle_path_lengths(forest, x, n_rows, n_cols)
    return oracle_scores(forest, pl)


struct IForestHostRun(Movable):
    """What `iforest_run_host` hands back: the float32 outputs (score_samples
    or decision_function), the int32 labels (predict), `offset_`, the
    resolved `max_samples_` and the tree build loop of the forest the call
    fitted (lane alm-forest; empty when it scored a resident forest)."""
    var values: List[Float32]
    var labels: List[Int32]
    var offset_: Float64
    var max_samples_: Int
    var fit_loop: FitLoop

    def __init__(out self, var values: List[Float32], var labels: List[Int32], offset_: Float64,
                 max_samples_: Int):
        self.values = values^
        self.labels = labels^
        self.offset_ = offset_
        self.max_samples_ = max_samples_
        self.fit_loop = FitLoop.empty()


struct IForestHostFitted(Movable):
    """The host forest `_iforest_host_fit` builds: the oracle forest, its
    `offset_`, the resolved `max_samples_` and its tree build loop (lane
    alm-forest; empty for an imported forest)."""
    var forest: OracleForest
    var offset_: Float64
    var max_samples_: Int
    var fit_loop: FitLoop

    def __init__(out self, var forest: OracleForest, offset_: Float64, max_samples_: Int):
        self.forest = forest^
        self.offset_ = offset_
        self.max_samples_ = max_samples_
        self.fit_loop = FitLoop.empty()


def _iforest_host_quantile(forest: OracleForest, train: List[Float32], n_train: Int, n_features: Int,
                           q: Float64) raises -> Float64:
    """The contamination quantile (moved unchanged out of `_iforest_host_fit`, lane w707a): the `q`th percentile of the
    training rows' score_samples; `train` flushed. The device's `contamination_offset`."""
    var paper_train = _iforest_host_scores(forest, train, n_train, n_features)
    var training_scores = List[Float32](capacity=n_train)
    for i in range(n_train):
        training_scores.append(-paper_train[i])
    return percentile_linear_host(training_scores, q)


def iforest_host_forest_quantile(fitted: IForestHostFitted, train_address: Int, n_train: Int, n_features: Int,
                                 q: Float64) raises -> Float64:
    """`_iforest_host_quantile` of a forest already held (a warm start's joined one: IF_WANT_QUANTILE) over the
    training rows at `train_address`, flushed as the fit flushes them (lane w707a)."""
    var train = read_f32(train_address, n_train * n_features)
    for i in range(n_train * n_features):
        train[i] = ftz(train[i])
    return _iforest_host_quantile(fitted.forest, train, n_train, n_features, q)


def _iforest_host_fit(
    train_address: Int, n_train: Int, n_features: Int, n_estimators: Int,
    max_samples_mode: Int, max_samples_int: Int, max_samples_frac: Float64,
    max_depth: Int, max_features_mode: Int, max_features_int: Int,
    max_features_frac: Float64, bootstrap: Bool, random_state: Int,
    contamination_auto: Bool, contamination: Float64, tree_start: Int = 0, drawn: Int = 0,
) raises -> IForestHostFitted:
    """`IsolationForest.fit` on the host: the flushed training matrix, the
    parameter resolution, the finite scan, the oracle fit and the
    contamination quantile (the first half of `iforest_run_host`)."""
    var offset_ = Float64(-0.5)
    var train = read_f32(train_address, n_train * n_features)
    # THE DEVICE STAGES EVERY INPUT CELL THROUGH `ftz` AT UPLOAD
    # (`_upload_f32`, `_upload_rowmajor_as_colmajor` in
    # `isolation_forest/impl/isolation_forest.mojo`; DEVIATION 1942 row),
    # for the training matrix and for every query, so a denormal input
    # is a signed zero to every kernel. The oracle reads its lists raw,
    # so the flush is applied here, once, at the same boundary. MEASURED
    # 2026-09-14: without it the CPU column's iforest/denormal train and
    # infer cells diverged from all three GPU columns on `scores` (the
    # GPU columns' denormal and denormal_ftz hashes are equal), the other
    # eight fixtures identical.
    for i in range(n_train * n_features):
        train[i] = ftz(train[i])
    # `IsolationForestEstimator.fit` (`:616-712`), in its order.
    var actual_max_features: Int
    if max_features_mode == 1:
        if max_features_int < 1 or max_features_int > n_features:
            raise Error(
                "max_features must be an int in [1, n_features] or a float in (0.0, 1.0]."
            )
        actual_max_features = max_features_int
    else:
        if max_features_frac <= 0.0 or max_features_frac > 1.0:
            raise Error(
                "max_features must be an int in [1, n_features] or a float in (0.0, 1.0]."
            )
        actual_max_features = Int(max_features_frac * Float64(n_features))
        if actual_max_features < 1:
            actual_max_features = 1
    var use_quantile = False
    if not contamination_auto:
        if contamination <= 0.0 or contamination > 0.5:
            raise Error(
                "contamination must be 'auto' or a float in the range (0.0, 0.5]."
            )
        use_quantile = True
    var actual_max_samples: Int
    if max_samples_mode == 0:
        actual_max_samples = 256 if n_train > 256 else n_train
    elif max_samples_mode == 1:
        if max_samples_int <= 0:
            raise Error("max_samples must be a positive integer.")
        actual_max_samples = max_samples_int if max_samples_int < n_train else n_train
    else:
        if max_samples_frac <= 0.0 or max_samples_frac > 1.0:
            raise Error("float max_samples must be in (0.0, 1.0].")
        actual_max_samples = Int(max_samples_frac * Float64(n_train))
        if actual_max_samples < 1:
            raise Error(
                "max_samples resolves to 0 samples; increase max_samples or the number of rows."
            )
    if random_state < 0 or random_state >= 4294967296:
        raise Error(
            "Expected `0 <= random_state <= 2**32 - 1`, got " + String(random_state)
        )
    var if_params = IF_params.default()
    if_params.n_estimators = n_estimators
    if_params.max_samples = actual_max_samples
    if_params.max_depth = max_depth if max_depth > 0 else -1
    if_params.max_features = actual_max_features
    if_params.bootstrap = bootstrap
    if_params.seed = UInt64(random_state)
    if_params.drawn = drawn
    # `IsolationForest.error_checking` (`:538-549`), then DEVIATION 680's
    # finite scan (the borrowed path's threaded scan raises the same
    # words), then the fit.
    if if_params.n_estimators <= 0:
        raise Error(
            "n_estimators must be > 0, got " + String(if_params.n_estimators)
        )
    # (lane w1101b) an infinity is refused; a NaN is a missing value, and the fit then builds its trees with the
    # oracle's MISSING form
    var x_missing = if_missing_by_name_host("X", train, n_train, n_features)
    var tables = XORWOW_TABLES.get_or_create_ptr()  # the process's one copy
    # The fit loop clock (lane alm-forest, 2026-11-24): read once after the
    # flushed training matrix, the parameter resolution, the finite scan and
    # the XORWOW tables, immediately before the first tree, and once after
    # the last tree (the host column has no device to wait on). Nothing is
    # read inside the loop. Measurement only: no bit changes.
    var loop_start = fit_loop_start()
    var forest: OracleForest
    if x_missing:
        forest = oracle_fit[True](train, n_train, n_features, if_params, tables[], tree_start)
    else:
        forest = oracle_fit(train, n_train, n_features, if_params, tables[], tree_start)
    var loop = fit_loop_stop(loop_start, if_params.n_estimators)
    if use_quantile:
        offset_ = _iforest_host_quantile(forest, train, n_train, n_features, 100.0 * contamination)
    var fitted = IForestHostFitted(forest^, offset_, actual_max_samples)
    fitted.fit_loop = loop^
    return fitted^


def _iforest_host_query(
    fitted: IForestHostFitted, query_address: Int, n_query: Int, n_features: Int, want: Int,
) raises -> IForestHostRun:
    """ONE of `score_samples`, `decision_function` or `predict` over a
    fitted host forest (the second half of `iforest_run_host`): the flushed
    query, the oracle scores and the estimator's epilogue."""
    var values = List[Float32]()
    var labels = List[Int32]()
    var query = read_f32(query_address, n_query * n_features)
    for i in range(n_query * n_features):
        query[i] = ftz(query[i])
    var paper = _iforest_host_scores(fitted.forest, query, n_query, n_features)
    var offset_ = fitted.offset_
    if want == IF_WANT_PREDICT:
        var threshold = Float32(-offset_)
        for i in range(n_query):
            var raw = Int32(1) if paper[i] > threshold else Int32(-1)
            labels.append(-raw)
    elif want == IF_WANT_DECISION_FUNCTION:
        var off = Float32(offset_)
        for i in range(n_query):
            values.append((-paper[i]) - off)
    else:
        for i in range(n_query):
            values.append(-paper[i])
    return IForestHostRun(values^, labels^, offset_, fitted.max_samples_)


def _iforest_host_want(want: Int) raises:
    """`iforest_run_host`'s remaining guard."""
    if want < IF_WANT_SCORE_SAMPLES or want > IF_WANT_PREDICT:
        raise Error(
            "iforest_run_host: want=" + String(want) + " is not one of 0"
            " (score_samples), 1 (decision_function), 2 (predict)"
        )


def iforest_run_host(
    train_address: Int, query_address: Int, n_train: Int, n_features: Int,
    n_query: Int, n_estimators: Int, max_samples_mode: Int, max_samples_int: Int,
    max_samples_frac: Float64, max_depth: Int, max_features_mode: Int,
    max_features_int: Int, max_features_frac: Float64, bootstrap: Bool,
    random_state: Int, contamination_auto: Bool, contamination: Float64, want: Int, tree_start: Int = 0,
    drawn: Int = 0,
) raises -> IForestHostRun:
    """`IsolationForest.fit` plus ONE of `score_samples`, `decision_function`
    or `predict` on the host (the binding `iforest_run`'s contract)."""
    _iforest_host_want(want)
    var fitted = _iforest_host_fit(
        train_address, n_train, n_features, n_estimators, max_samples_mode,
        max_samples_int, max_samples_frac, max_depth, max_features_mode,
        max_features_int, max_features_frac, bootstrap, random_state,
        contamination_auto, contamination, tree_start, drawn,
    )
    var run = _iforest_host_query(fitted, query_address, n_query, n_features, want)
    run.fit_loop = fitted.fit_loop.copy()
    return run^


# ===========================================================================
# THE HOST RESIDENT ENTRY (lane perf-trees-misc, 2026-11-05; the host twin of
# `isolation_forest/estimator.mojo` "THE RESIDENT ENTRY", same define
# `IDN_IF_RESIDENT`, same token protocol, same key).
#
# Before it the host binding had no `iforest_resident` entry, so the public
# owner (`bindings/trees_public_iforest.mojo::_run`) took DEVIATION 874's
# sixteen-slot form and the CPU column rebuilt the whole oracle forest (and
# the contamination quantile over every training row) on EVERY
# score_samples / decision_function / predict call. The resident forest is
# the one `fit` built, and the oracle forest is a pure function of the seed
# and the X bits, so the scores are the refit's bit for bit.
# ===========================================================================


struct IForestHostEntry(Movable):
    """One resident host forest under its token and key."""

    var token: Int
    var key: IFResidentKey
    var fitted: IForestHostFitted

    def __init__(out self, token: Int, key: IFResidentKey, var fitted: IForestHostFitted):
        self.token = token
        self.key = key.copy()
        self.fitted = fitted^


struct _IForestHostStore(Defaultable, Movable):
    var synchronization: List[Int64]
    """[0] the store's lock word (lane ma-pub-trees unit 3): the native
    iforest entry runs with the GIL released.

    LOCK DISCIPLINE (round 4; isolation_forest/estimator.mojo
    `_IFResidentStore` states the same rule): held only for mint
    (`if_host_resident_new_token`), the one lookup that removes the entry
    (`if_host_resident_take`), the insert after the run
    (`if_host_resident_put`) and free (`if_host_resident_release`); the
    host fit, import and scoring run on the taken entry unlocked; one take
    per public operation (save / pickle: two IF_OP_EXPORT calls, sizes then
    copy, one take each)."""
    var entries: List[IForestHostEntry]
    var next: Int
    var nonce: Int

    def __init__(out self):
        self.synchronization = List[Int64](length=1, fill=0)
        self.entries = List[IForestHostEntry]()
        self.next = 0
        self.nonce = 0


# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime _IF_HOST_RESIDENT_SLOT = "MojolearnIForestHostResidentIdenticalV6" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnIForestHostResidentOtherV6"

# Version 2: the lock word joined the layout. Version 3 (lane w707a): the key gained `tree_start`. Version 4 (lane
# w1101b): the oracle forest and its trees gained the missing-value words (`OracleForest.missing`, `marked`,
# `marked_off`; `OracleTree.marked`). Version 5 (lane w1373): the key and the forest's parameters gained `drawn`.
# Version 6 (lane w1441): the forest's parameters gained `drawn_first` (0 here: a CPU library grows every tree in one fit).
comptime IF_HOST_RESIDENT_STORE = SharedSlot[_IForestHostStore, _IF_HOST_RESIDENT_SLOT, 6]


@always_inline
def _if_host_store_lock(p: Pointer[_IForestHostStore, MutUntrackedOrigin]) -> MutPointer[Int64, MutUntrackedOrigin]:
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](p[].synchronization.unsafe_ptr())


def if_host_resident_new_token() raises -> Int:
    """`if_resident_new_token`'s rule on the host store: never 0, below 2^51
    (exact in the float64 `info` slot), a per-process nonce. Holds the
    store's lock."""
    var p = IF_HOST_RESIDENT_STORE.get_or_create_ptr()
    var lock = _if_host_store_lock(p)
    shared_slot_lock(lock)
    if p[].nonce == 0:
        p[].nonce = ((Int(perf_counter_ns()) & 0x3FFFFFF) + 1) << 24
    p[].next = (p[].next % 0xFFFFFF) + 1
    var token = p[].nonce + p[].next
    shared_slot_unlock(lock)
    return token


def if_host_resident_take(token: Int, key: IFResidentKey) raises -> List[IForestHostEntry]:
    """The entry `token` names, REMOVED from the store, as a list of one;
    empty when there is none or its key differs (a stale entry under that
    token is dropped after the lock). Holds the store's lock."""
    var held = List[IForestHostEntry]()
    if token == 0:
        return held^
    var stale = List[IForestHostEntry]()
    var p = IF_HOST_RESIDENT_STORE.get_or_create_ptr()
    var lock = _if_host_store_lock(p)
    shared_slot_lock(lock)
    var found = -1
    for i in range(len(p[].entries)):  # small-loop(p[].entries: resident forests held): a token lookup over live entries
        if p[].entries[i].token == token:
            found = i
            break
    if found >= 0:
        var entry = p[].entries.pop(found)
        if entry.key.same(key):
            held.append(entry^)
        else:
            stale.append(entry^)
    shared_slot_unlock(lock)
    _ = stale^
    return held^


def if_host_resident_put(mut held: List[IForestHostEntry]) raises:
    """Return a taken (or freshly fitted) entry to the store, dropping the
    oldest past `IF_RESIDENT_CAP` after the lock. Holds the store's lock."""
    if len(held) == 0:
        return
    var evicted = List[IForestHostEntry]()
    var p = IF_HOST_RESIDENT_STORE.get_or_create_ptr()
    var lock = _if_host_store_lock(p)
    shared_slot_lock(lock)
    while len(p[].entries) >= IF_RESIDENT_CAP:  # small-loop(p[].entries): evict past the cap
        evicted.append(p[].entries.pop(0))
    p[].entries.append(held.pop())
    shared_slot_unlock(lock)
    _ = evicted^


def if_host_resident_release(token: Int) raises:
    """Drop the resident forest `token` names, if any. Holds the store's lock."""
    if token == 0:
        return
    var dropped = List[IForestHostEntry]()
    var p = IF_HOST_RESIDENT_STORE.get_or_create_ptr()
    var lock = _if_host_store_lock(p)
    shared_slot_lock(lock)
    var found = -1
    for i in range(len(p[].entries)):  # small-loop(p[].entries: resident forests held): a token lookup over live entries
        if p[].entries[i].token == token:
            found = i
            break
    if found >= 0:
        dropped.append(p[].entries.pop(found))
    shared_slot_unlock(lock)
    _ = dropped^


def iforest_run_host_resident(
    mut held: List[IForestHostEntry], key: IFResidentKey, new_token: Int,
    query_address: Int, n_query: Int, want: Int,
) raises -> IForestHostRun:
    """`iforest_run_host` with the forest resident. `held` is what
    `if_host_resident_take` returned: one entry scores without fitting;
    empty fits from `key.train_addr` (the refusals and the quantile are
    `_iforest_host_fit`'s) and leaves the new entry, under `new_token`, in
    `held` for `if_host_resident_put`."""
    _iforest_host_want(want)
    if len(held) == 0:
        var fitted = _iforest_host_fit(
            key.train_addr, key.n_train, key.n_features, key.n_estimators,
            key.max_samples_mode, key.max_samples_int, key.max_samples_frac,
            key.max_depth, key.max_features_mode, key.max_features_int,
            key.max_features_frac, key.bootstrap, key.random_state,
            key.contamination_auto, key.contamination, key.tree_start, key.drawn,
        )
        held.append(IForestHostEntry(new_token, key, fitted^))
        # The fit loop of the forest this call built (lane alm-forest); a
        # resident hit fitted nothing and reports none.
        var run = _iforest_host_query(held[0].fitted, query_address, n_query, key.n_features, want)
        run.fit_loop = held[0].fitted.fit_loop.copy()
        return run^
    return _iforest_host_query(held[0].fitted, query_address, n_query, key.n_features, want)

