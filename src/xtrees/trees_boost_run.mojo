# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the boosting door (bindings/trees_public_boost_door.mojo): AdaBoost,
Bagging and DART checks and choices that read only typed values. The door's
UNPACK reads the estimator's Python fields into plain values (in the order
the checks read them, so the first refusal is unchanged); these functions
decide. No Python import: `tools/python_free_dirs.sh` covers this directory.

Lane doorsplit-trees (2026-11-11): moved from the door. Each function is a
per-call scalar decision; there is no independent work to split across
cores.
"""
from std.math import ceil
from core.entry_table import EntryRef
from core.host_parallel import host_parallelize
from xtrees.glue_calls import xt_apply, xt_leaf_numbering, xt_onehot_leaves, xt_onehot_leaves_csr, xt_uniform
from xtrees.glue_calls import xt_forest_auxiliary  # lane w1101b
from xtrees.trees_forest_run import ForestFit, forest_fit_core
from ensemble.forest_config_run import ForestConfig, forest_request, forest_target_need, FOREST_TARGET_ANY
from ensemble.forest_fit_request import forest_set_trees, XF_P_TREES  # lane w665: a warm fit's new trees


def boost_ada_session_choice(mode: String, switches: Int) -> String:
    """The AdaBoost members' forest data session: 'share' (later members
    reuse the first member's quantile tables) in a FAST + Apple build with
    MOJOLEARN_TE_ADA_SESSION_SHARE (fast-switch bit 4), else 'exact'."""
    if mode == "fast" and (switches & 4) != 0:
        return "share"
    return "exact"


def boost_bagging_validate(oob_score: Bool, bootstrap: Bool) raises:
    """`_BaggingBase._validate_params`' flag refusals."""
    if oob_score and not bootstrap:
        raise Error("Out of bag estimation only available if bootstrap=True")
    # TOMBSTONE: the n_jobs refusal ("the sub-fits run one after another on the device") deleted 2026-11-21 by
    # lane ma-callers round 2: published members fit in parallel waves and n_jobs bounds their workers.
    # Restore: git revert of that commit (a refusal, not an experiment arm).
    # lane w643 (2026-12-23, class C of docs/plans/refused_params_2026-12-23.tsv): the verbose refusal ("nothing
    # logs per estimator") is deleted: verbose prints nothing and does not change the result, so it is accepted
    # as every other ensemble's verbose is (scikit-learn code that passes verbose=1 runs unchanged).


def boost_check_n_estimators(n_estimators: Int) raises:
    if n_estimators < 1:
        raise Error("n_estimators must be >= 1")


def boost_check_learning_rate(learning_rate: Float64) raises:
    if not learning_rate > 0:
        raise Error("learning_rate must be > 0")


def boost_count_fraction_ok(f: Float64) -> Bool:
    """`_BaggingBase._count`'s fraction domain (0, 1]."""
    return f > 0.0 and f <= 1.0


def boost_count_check(name: String, k: Int, total: Int) raises -> Int:
    """`_BaggingBase._count`'s resolved-count refusal."""
    if not (1 <= k and k <= total):
        raise Error(name + " resolves to " + String(k) + ", outside [1, " + String(total) + "]")
    return k


def boost_count_resolve(name: String, integral: Bool, count: Int, fraction: Float64, total: Int) raises -> Int:
    """`_BaggingBase._count` after its reading (bindings/trees_meta_validate_unpack.mojo
    `meta_count_reading`, not "every"): an integral count as it is, a fraction
    of `total` truncated toward zero, then the resolved count's refusal
    (`boost_count_check`). Lane w6-FW-TB (2026-12-04): the derivation moved from
    the public door's `_count`, which truncated through Python's `int()` of the
    same float64 product: for a fraction in (0, 1] (proved by the reading) and a
    count `total` the product is finite and nonnegative, where `int()` and
    `Int()` both truncate toward zero, so the count is the same.
    core/ensemble_member.mojo `_bag_count` is the same body."""
    var k = count
    if not integral:
        k = Int(fraction * Float64(total))
    return boost_count_check(name, k, total)


def boost_bag_fraction(n_rows: Int, n: Int) -> Float64:
    """THE BATCHED ROUTE's forest max_samples when bootstrap: the drawn rows
    as a fraction of X's rows (`_bagging_fit_batched`'s `n_rows / n`; lane
    w6-FW-TB moved it from the door; core/ensemble_member.mojo
    `_fit_bag_batched` writes the same quotient)."""
    return Float64(n_rows) / Float64(n)


def boost_uniform_weight(n: Int) -> Float64:
    """`_trees_normalized_weights_native` of sample_weight=None: every row's
    starting weight 1 / n (lane w6-FW-TB moved it from the door's
    `_normalized_weights`; core/ensemble_member.mojo `_fit_ada` fills the same)."""
    return 1.0 / Float64(n)


def boost_weight_flags_check(bad: Bool, any_nonzero: Bool) raises:
    """`_trees_normalized_weights_native`'s refusals from the exact-sum
    flag words (any of the first four set: a non-finite or negative weight;
    the fifth: some weight is nonzero)."""
    if bad:
        raise Error("sample_weight must be finite and nonnegative")
    if not any_nonzero:
        raise Error("Sample weights must contain at least one non-zero number.")


def boost_weight_flags_words(flags: Int) raises:
    """`boost_weight_flags_check` of the exact-sum kernel's int32 flag words at
    `flags` (`x_trees_exact_sum`'s eight words; the caller keeps them alive):
    words 0-3 (any set: a non-finite or negative weight) and word 4 (some
    weight is nonzero), read in the order the door read them. Audit lane ATB
    (2026-12-05): moved from the public door's `_normalized_weights`, which read
    each word through the Array's Python address attribute (five reads)."""
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=flags)
    boost_weight_flags_check(words[0] != 0 or words[1] != 0 or words[2] != 0 or words[3] != 0, words[4] != 0)


def boost_dart_node_cap(node_cap: Int, rows: Int) raises -> Int:
    """The nodes one DART tree can hold, the stride of the round's leaf-value store: the settings' 2 * num_leaves - 1
    (below 1 for num_leaves=-1, no limit), never more than 2 * rows - 1, since every leaf holds a training row. The
    store is trees x this stride, so a large num_leaves on few rows costs what its trees can use; there is no bound on
    the product (LightGBM has none). A node id is a uint16, so a tree of more than 32,768 leaves is refused. Once per
    fit."""
    var most = 2 * max(rows, 1) - 1
    var cap = most if node_cap < 1 else min(node_cap, most)
    if cap > 65535:
        raise Error("NotImplementedError: mojolearn DART: a tree holds at most 32768 leaves; pass num_leaves=32768 or"
                    + " fewer")
    return cap


def _sub_seed(seed: Int, k: Int) -> Int:
    """`_trees_sub_seed`: the k-th member's random_state, (seed * 1000003 + 7919 (k + 1)) mod (2^31 - 1) exactly as
    Python's big integers compute it. Lane seeds: reduced first, so no product passes 2^63 (seed * 1000003 wrapped
    Int64 for a seed above ~9.2e12 and gave other member seeds; the same words for every smaller seed)."""
    comptime P = 2147483647
    var s = seed % P  # Python's floor mod: in [0, P)
    return (s * 1000003 % P + (7919 * (k + 1)) % P) % P


def _dart_thr(v: Float64) -> Int:
    """`_DARTBase._dart_thr`: skip_drop for the binding's 53-bit draw."""
    if not v > 0.0:
        return 0
    if v >= 1.0:
        return 1 << 53
    return Int(ceil(v * 9007199254740992.0))


# ---------------------------------------------------- RandomTreesEmbedding
# RUN of the embedding's operations: typed glue calls over addresses the
# door's UNPACK admitted and its PACK publishes. Each is one synchronous
# launch (or two) of the x_trees image; the parallelism is inside the image.
# Lane bm-rest-rte (2026-11-23): the fit (`rte_fit_run`) is typed too: the
# targets, their float32 words and the forest's XF_FIT, with no Python
# ExtraTreesRegressor request built over Python objects. A Mojo check calls
# `rte_fit_run`, exports the handle through the image (XF_EXPORT_*), then
# `rte_numbering_run` and `rte_transform_run`, as the door does.

comptime _RTE_CAST_CHUNK = 65536


def rte_targets_run(glue: EntryRef, targets: Int, n: Int, seed: Int) raises:
    """The embedding's uniform targets (float64, n words at `targets`):
    stream 0 of the estimator's seed."""
    _ = xt_uniform(glue, targets, n, seed, 0)


def _rte_targets_f32(src: Int, dst: Int, n: Int):
    """The float64 targets at `src` as float32 at `dst` (round to nearest
    even: the cast the door's `admit_f32` of the float64 vector made), split
    across the host pool in chunks of `_RTE_CAST_CHUNK` words (a
    memory-bandwidth grain, not a shape rule; one chunk runs on the caller)."""
    var units = (n + _RTE_CAST_CHUNK - 1) // _RTE_CAST_CHUNK

    def task(unit: Int) {imm src, imm dst, imm n}:
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src)
        var t = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        var stop = min(n, (unit + 1) * _RTE_CAST_CHUNK)
        for i in range(unit * _RTE_CAST_CHUNK, stop):  # native data loop (one host-pool chunk of targets, not a driver loop)
            t[unsafe_offset=i] = Float32(s[unsafe_offset=i])

    host_parallelize(task, units, 2 * n)


def rte_fit_run(glue: EntryRef, forest: EntryRef, config: ForestConfig, x: Int, n: Int, d: Int, row_major: Bool,
                device_scan: Bool, seed: Int, kept_trees: Int = 0, x_missing: Bool = False,
                weights: Int = 0) raises -> Int:
    """`RandomTreesEmbedding.fit`'s forest fit on typed values: the uniform
    targets (`rte_targets_run`, stream 0 of `seed`), their float32 words,
    the ExtraTreesRegressor request (`forest_request` over the forest's
    configuration `config`, X at `x`, n x d float32, read row-major when
    `row_major`) and the fit in the image `forest` names (`forest_fit_core`,
    XF_FIT). Returns the export handle; the caller exports and releases it
    (the door's PACK: `forest_export_handle`). The forest is the embedding's
    squared-error regressor, so its targets need no deviance check; a
    configuration with another criterion is refused. (Lane w665, THE WARM START: `kept_trees` > 0 fits only trees
    kept_trees .. n_estimators - 1, the request's tree count and tree start, as the forest member's warm fit does:
    the targets are the same words, stream 0 of `seed`, so each new tree is the one a cold fit builds at its index;
    0, every caller before it, fits the whole forest as before.) (Lane w1101b: `x_missing`, the caller's scan of X
    found a NaN and no infinity, is the request's XF_SHAPE_X_MISSING: the image's missing-value form.) (Lane w1107:
    `weights`, the n float32 row weights' address or their hand-off slot's word, 0 for none, are the forest's, as a
    weighted ExtraTreesRegressor fit hands them; X may be a slot's word too, read row-major.)"""
    if forest_target_need(config) != FOREST_TARGET_ANY:
        raise Error("an embedding's forest fits squared_error")
    var u = List[Float64](length=max(n, 1), fill=0.0)
    rte_targets_run(glue, Int(u.unsafe_ptr()), n, seed)
    var y = List[Float32](length=max(n, 1), fill=Float32(0))
    _rte_targets_f32(Int(u.unsafe_ptr()), Int(y.unsafe_ptr()), n)
    _ = len(u)  # the cast above read these words through their address
    var request = forest_request(config, forest, n, d, 0, x, Int(y.unsafe_ptr()),
                                 ForestFit(False, rowmajor_ok=True, weights=weights),
                                 False)
    if kept_trees > 0:
        forest_set_trees(request, config.ints[XF_P_TREES] - kept_trees)
        request.tree_start = kept_trees
    request.x_missing = x_missing
    var handle = forest_fit_core(forest, False, row_major, request, device_scan)
    _ = len(y)  # the fit above read the targets through their address
    _ = len(request)
    return handle


def rte_numbering_run(glue: EntryRef, left_child: Int, node_col: Int, nodes: Int) raises -> Int:
    """The leaf numbering of the fitted forest: the output column of every
    leaf node (int32, `nodes` words at `node_col`) from the forest's
    left-child array. Returns the embedding's width."""
    return xt_leaf_numbering(glue, left_child, node_col, nodes)


def rte_leaves_run(glue: EntryRef, model: List[Int], x: Int, leaves: Int, n: Int, d: Int, trees: Int,
                   missing_outputs: Int = 0, untested: Bool = False) raises:
    """Every row's leaf node per tree (int32, n x trees at `leaves`; tree-relative node numbers): XT_APPLY over the
    forest's offsets, column ids, thresholds and left children (`model[0..3]`), as it was. `untested`: X was read by
    nobody, so XT_APPLY reads it once and refuses one that is not finite (xtrees/ops.mojo APPLY_NOT_FINITE; the missing
    form tests every row itself). `missing_outputs` (lane
    w1101b; 0, every call before it: none): X holds a NaN and `model` is the forest's MISSING MODEL (ensemble/
    missing_side.mojo, THE PREDICTION'S COLUMN WORD; `model[4]` its leaves, `missing_outputs` words a node): the same
    leaf numbers by the auxiliary walk's MISSING form (XT_FOREST_AUXILIARY asked for its leaf ids alone, the
    ExtraTrees input convention), where a NaN goes to its node's side. One compare a call."""
    if missing_outputs > 0:
        _ = xt_forest_auxiliary(glue, model[0], model[1], model[2], model[3], model[4], x, leaves, 0, 0, n, d, trees,
                                missing_outputs, False, True)
        return
    _ = xt_apply(glue, model[0], model[1], model[2], model[3], x, leaves, n, d, 0, trees, untested)


def rte_transform_run(glue: EntryRef, model: List[Int], x: Int, leaves: Int, tree_base: Int, node_col: Int,
                      dst: Int, n: Int, d: Int, trees: Int, width: Int, missing_outputs: Int = 0,
                      untested: Bool = False) raises:
    """`apply`, then the one-hot: every row's leaf node per tree (int32,
    n x trees at `leaves`) from the forest's offsets, column ids, thresholds
    and left children (`model[0..3]`), then the dense one-hot (float64,
    n x width at `dst`). `missing_outputs` (lane w1101b), `untested`: `rte_leaves_run`'s."""
    rte_leaves_run(glue, model, x, leaves, n, d, trees, missing_outputs, untested)
    _ = xt_onehot_leaves(glue, leaves, tree_base, node_col, dst, n, trees, width)


def rte_transform_csr_run(glue: EntryRef, model: List[Int], x: Int, leaves: Int, tree_base: Int, node_col: Int,
                          indices: Int, indptr: Int, data: Int, n: Int, d: Int, trees: Int, width: Int,
                          missing_outputs: Int = 0, untested: Bool = False) raises:
    """`rte_transform_run` with the one-hot as CSR (lane w520-s4a, sparse_output=True): `apply`, then the CSR
    arrays (indices int32 n x trees, indptr int32 n + 1, data float32 n x trees), both on the glue's device.
    `missing_outputs` (lane w1101b), `untested`: `rte_leaves_run`'s."""
    rte_leaves_run(glue, model, x, leaves, n, d, trees, missing_outputs, untested)
    _ = xt_onehot_leaves_csr(glue, leaves, tree_base, node_col, indices, indptr, data, n, trees, width)
