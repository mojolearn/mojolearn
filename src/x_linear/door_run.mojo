# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN pieces of the linear expansion door (bindings/x_linear_native_door.mojo):
the typed calls of the x_linear operations entry, the fit request words,
and the byte copies that assemble and slice its float32 words. Typed Mojo
values and addresses only, no Python import (tools/python_free_dirs.sh).
The door's UNPACK admits buffers and allocates the outputs; it releases the
GIL around each operations call exactly where it did before the split; its
PACK publishes the fitted attributes (lane doorsplit-linear, 2026-11-11).
Same operands in the same order, so the bits are unchanged."""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from x_linear.bayes_words import bayes_out_words, ard_out_words
from x_linear.sgd_loop_words import sgd_result_words
from x_linear.ridge import ridge_per_target_at  # lane w708: alpha_per_target's words
from x_linear.ridge_words import RIDGE_LOO_NONE, RIDGE_LOO_KEEP, RIDGE_LOO_PREDICT
from x_linear.ridge_scoring import XlRidgeScorer, ridge_best_mean  # RidgeCV's `scoring` (lane w708a)
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from x_linear.linear_entry_table_ext import (
    XL_OP_FIT, XL_OP_FIT_FOLD, XL_OP_DECISION, XL_OP_DECISION_CODES, XL_OP_DECISION_ROWS, XL_OP_SPEARMAN,
    XL_OP_HUBER_OUT, XL_OP_CLASS_PREP, XL_OP_BEST_ALPHA, XL_OP_FLAGS, XL_HAS_FIT_FOLD, XL_HAS_SLOT_X, XL_OP_BAYES_STD,
)
from x_linear.linear_entry_table_ext import XL_OP_RESIDUE, XL_OP_HITS, XL_OP_CODED_XTY  # lane w550-a3a
# lane w611a: the requests' sizes are the admission's own counts (fixed arrays: a literal of another length does not
# compile)
from x_linear.linear_entry_table_ext import (
    XL_SPEARMAN_ADDRESSES, XL_SPEARMAN_INTS, XL_RESIDUE_ADDRESSES, XL_RESIDUE_INTS, XL_HITS_ADDRESSES, XL_HITS_INTS,
    XL_CODED_XTY_ADDRESSES, XL_CODED_XTY_INTS, XL_HITS_ADDRESSES_WEIGHTED,
    XL_OP_DEVIANCE, XL_DEVIANCE_ADDRESSES, XL_DEVIANCE_INTS, XL_DEVIANCE_FLOATS,
)
from core.nan_canon import nan_f64  # lane w708b: the weighted accuracy of rows without weight
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from solver.solver_entry_table import solver_cd_fit_call, solver_cd_predict_call
from solver.impl.cd_gram_rule import CD_PRECOMPUTE_AUTO
from core.admitted_refusals import admitted_finite_refuse
from core.admitted_f32_plan import admitted_weights_run
from core.host_finite_scan import host_all_finite_f32
from metrics.metrics_entry_table import MR_R2, MR_R2_WEIGHTED, MR_R2_SLOTS, MR_R2_WEIGHTED_SLOTS
from x_linear.ridge_scoring import XlScoredSide  # lane w708c: a split's predictions scored where they are
from core.member_device_io import member_handoff_finite
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_unresolved
from core.prep_entry_table import xp_transport_call
from core.fold_x_device import fold_x_slot, fold_x_word
from core.transport_abi import XP_DEV_TAKE_ROWS, XP_DEV_FREE
from core.base_helpers_calls import (
    base_assign_fold_i64, base_check_indices_i64, base_count_fold_hits_i64, base_mark_split_roles_f32,
    base_row_means_f64, base_reduce_stat, base_reduce_stat_int, base_gather_rows_bytes,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

# The x_linear fit routes (the `algo` word of an XL_OP_FIT request).
comptime ALGO_SGD = 1
comptime ALGO_GLM = 2
comptime ALGO_HUBER = 3
comptime ALGO_BAYES = 4
comptime ALGO_ARD = 5
comptime ALGO_LARS = 6
comptime ALGO_QUANTILE = 7
comptime ALGO_RIDGE = 8
comptime ALGO_ENETCV = 9
comptime ALGO_LOGCV = 10
comptime ALGO_ISOTONIC = 11
comptime ALGO_ISOTONIC_PREDICT = 12
comptime ALGO_RIDGE_KFOLD = 13
comptime ALGO_QUANTILE_LP = 14  # lane w747a: QuantileRegressor by its linear program (x_linear/quantile_lp.mojo)
# The decision entries' link words.
comptime LINK_IDENTITY = 0
comptime LINK_EXP = 1
comptime LINK_SIGMOID = 2
# L-BFGS history length of the Huber route's work estimate.
comptime XL_LBFGS_M = 10


def xl_slot_x_held(entry: NativeDescriptorCall) -> Bool:
    """Whether the binding behind `entry` reads THE FOLD X WORD in its fit
    and decision operations (XL_OP_FLAGS, XL_HAS_SLOT_X; core/fold_x_device.mojo).
    Asked with a member's capabilities only."""
    try:
        var flags = native_descriptor_call(entry, XL_OP_FLAGS, List[Int](), List[Int](), List[Float64]())
        return (flags & XL_HAS_SLOT_X) != 0
    except:
        return False


def xl_fit_fold_held(entry: NativeDescriptorCall) raises -> Bool:
    """Whether the binding behind `entry` fits a model-selection fold from
    rows resident on the device (XL_OP_FLAGS, XL_HAS_FIT_FOLD)."""
    var flags = native_descriptor_call(entry, XL_OP_FLAGS, List[Int](), List[Int](), List[Float64]())
    return (flags & XL_HAS_FIT_FOLD) != 0


def xl_run_fit_ints(header: List[Int], ip: List[Int]) -> List[Int]:
    """A fit request's Int words: its fixed header, then the route's
    integer hyperparameters (core/linear_entry_table_ext.mojo)."""
    var words = header.copy()
    for i in range(len(ip)):  # driver-loop: over the route's integer hyperparameters (model structure)
        words.append(ip[i])
    return words^


def xl_run_fit(entry: NativeDescriptorCall, algo: Int, x_addr: Int, x_size: Int, n: Int, d: Int, y_addr: Int,
               y_size: Int, ip: List[Int], fp: List[Float64], n_out: Int, n_fw: Int, n_iw: Int,
               out_addr: Int, kept: Int = 0) raises -> Int:
    """One XL_OP_FIT call into the `n_out` float32 words at `out_addr`.
    `y_addr` addresses `y_size` 32-bit target words (the caller substitutes
    one zero word when there are none). `kept` (lane w708c; 0: none): the fold
    X word of the slot that keeps Ridge's leave-one-out predictions on a GPU
    column (XL_FIT_A_KEPT)."""
    var header: List[Int] = [algo, n, d, x_size, y_size, n_out, max(n_fw, 1), max(n_iw, 1), len(ip), len(fp)]
    var addresses: List[Int] = [x_addr, y_addr, out_addr]
    if kept != 0:
        addresses.append(kept)
    return native_descriptor_call(entry, XL_OP_FIT, addresses, xl_run_fit_ints(header, ip), fp)


def xl_run_fit_fold(entry: NativeDescriptorCall, algo: Int, base_id: Int, base_rows: Int, index_id: Int, n: Int,
                    d: Int, y_addr: Int, y_size: Int, ip: List[Int], fp: List[Float64], n_out: Int, n_fw: Int,
                    n_iw: Int, out_addr: Int) raises -> Tuple[Int, Int]:
    """One XL_OP_FIT_FOLD call: the fit of a model-selection fold whose
    rows the entry gathers on the device out of the resident base. Returns
    the fold's (finite, range) status words (0 = clear) for
    core/admitted_refusals.mojo door_rows_refuse."""
    var words = List[Int](length=2, fill=0)
    var header: List[Int] = [algo, base_id, base_rows, index_id, n, d, n * d, y_size, n_out, max(n_fw, 1),
                             max(n_iw, 1), len(ip), len(fp)]
    _ = native_descriptor_call(entry, XL_OP_FIT_FOLD, [y_addr, out_addr, Int(words.unsafe_ptr())],
                               xl_run_fit_ints(header, ip), fp)
    var status = (words[0], words[1])
    _ = words^
    return status


def xl_run_status_refuse(word_addr: Int, est: String) raises:
    """Refuse a non-finite X a decision entry found in its status word
    (0: no deferred word)."""
    if word_addr != 0:
        admitted_finite_refuse(Int(_I32P(unsafe_from_address=word_addr)[unsafe_offset=0]), est)


def xl_run_word(addr: Int, index: Int) -> Float32:
    """The float32 word `index` of a result vector."""
    return _F32P(unsafe_from_address=addr)[unsafe_offset=index]


def xl_run_copy(dst: Int, src: Int, offset: Int, count: Int):
    """`count` float32 words of `src` from word `offset` into `dst`."""
    if count > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=src) + offset, count=count)


def xl_run_join(dst: Int, first: Int, first_count: Int, second: Int, second_count: Int):
    """`_concat_f32(a, b)`: a's then b's 32-bit words into `dst`."""
    var o = _F32P(unsafe_from_address=dst)
    if first_count > 0:
        unsafe_memcpy(dest=o, src=_F32P(unsafe_from_address=first), count=first_count)
    if second_count > 0:
        unsafe_memcpy(dest=o + first_count, src=_F32P(unsafe_from_address=second), count=second_count)


def xl_run_parts(dst: Int, addrs: List[Int], counts: List[Int]):
    """`_concat_f32_parts(parts)`: the parts' 32-bit words in order."""
    var o = _F32P(unsafe_from_address=dst)
    var at = 0
    for i in range(len(counts)):  # driver-loop: over the target vector's parts
        if counts[i] > 0:
            unsafe_memcpy(dest=o + at, src=_F32P(unsafe_from_address=addrs[i]), count=counts[i])
        at += counts[i]


def xl_parts_total(counts: List[Int]) -> Int:
    var total = 0
    for i in range(len(counts)):  # driver-loop: over the target vector's parts
        total += counts[i]
    return total


def xl_block_dims(coef_words: Int, intercept_words: Int) -> Tuple[Int, Int]:
    """(k, d) of `_coef_block`: k intercepts, d coefficients per class."""
    var k = intercept_words
    return (k, coef_words // max(k, 1))


def xl_run_block(dst: Int, coef: Int, intercept: Int, k: Int, d: Int):
    """`_coef_block(coef, intercept)`: [coef row | intercept] per class,
    k rows of d + 1 float32 words (byte copies)."""
    var o = _F32P(unsafe_from_address=dst)
    var cp = _F32P(unsafe_from_address=coef)
    var bp = _F32P(unsafe_from_address=intercept)
    for j in range(k):  # driver-loop: over the fitted classes' coefficient rows (model structure)
        unsafe_memcpy(dest=o.unsafe_offset(j * (d + 1)), src=cp.unsafe_offset(j * d), count=d)
        unsafe_memcpy(dest=o.unsafe_offset(j * (d + 1)).unsafe_offset(d), src=bp.unsafe_offset(j), count=1)


def xl_seed_halves(lo: Int, hi: Int) -> Tuple[Int, Int]:
    """`_seed`: the low and high unsigned 32-bit halves of random_state's
    low 64 bits (UNPACK splits the Python integer) as signed Int32 words."""
    var half = 2147483648
    return (lo - 2 * half if lo >= half else lo, hi - 2 * half if hi >= half else hi)


def xl_lbfgs_work(p: Int) -> Int:
    """The Huber route's L-BFGS float work words for p parameters."""
    return 4 * p + 2 * XL_LBFGS_M * p + 2 * XL_LBFGS_M


@fieldwise_init
struct XlFitSizes(ImplicitlyCopyable, Movable):
    """The result, float work and int work words of one XL_OP_FIT request."""
    var out: Int
    var fw: Int
    var iw: Int


def xl_fit_sizes(algo: Int, n: Int, d: Int, fit_intercept: Bool) -> XlFitSizes:
    """The buffer words of the regressors' and isotonic fits (the layouts in each fit's docstring:
    x_linear/glm_host.mojo, huber_host.mojo, bayes.mojo, bayes_host.mojo, lars.mojo, quantile_host.mojo,
    isotonic_host.mojo). The door's UNPACK and the oracle check (checks/native_tests/oracle_linear.mojo) both ask
    here, so the check sizes the fit as the door does (lane oracle-G6, 2026-12-04: moved verbatim out of
    bindings/x_linear_regressors_unpack.mojo and x_linear_isotonic_unpack.mojo; plain integer arithmetic on the
    stack, once per fit call as before). Any other algo: zero words."""
    var m = d + 1
    if algo == ALGO_GLM:
        return XlFitSizes(d + 3, 3 * n + m * m + 3 * m, 1)
    if algo == ALGO_HUBER:
        var p = d + 2 if fit_intercept else d + 1
        return XlFitSizes(d + 4 + p, xl_lbfgs_work(p) + n, 1)
    if algo == ALGO_BAYES:
        return XlFitSizes(bayes_out_words(d), 3 * d * d + 5 * d + n, 1)
    if algo == ALGO_ARD:
        return XlFitSizes(ard_out_words(d), 3 * d * d + 4 * d + n, 2 * d)
    if algo == ALGO_LARS:
        return XlFitSizes(2 * d + 4, 2 * d * d + 8 * d, 2 * d)
    if algo == ALGO_QUANTILE:
        return XlFitSizes(d + 3, m * m + 3 * m + 4 * n + 3 * d, 1)
    if algo == ALGO_QUANTILE_LP:
        # (x_linear/quantile_lp.mojo QLP_OUT_EXTRA; the linear program holds its own float64 words)
        return XlFitSizes(d + 4, 1, 1)
    if algo == ALGO_ISOTONIC:
        return XlFitSizes(3 + 2 * n, 6 * n, 3 * n)
    return XlFitSizes(0, 0, 0)


def xl_sgd_sizes(problems: Int, n: Int, d: Int) -> XlFitSizes:
    """The SGD family's fit words (x_linear/sgd_host.mojo `sgd_fit`: coef | intercept | the tail; per problem n
    targets and d q words, then the epochs run; per problem n order words). Moved verbatim out of
    bindings/x_linear_sgd_unpack.mojo (lane oracle-G6)."""
    return XlFitSizes(sgd_result_words(problems, d), problems * (n + d + 1), problems * n)


def xl_ridge_class_sizes(t: Int, n: Int, d: Int) -> XlFitSizes:
    """RidgeClassifier's ALGO_RIDGE words over T targets (x_linear/ridge_host.mojo `ridge_fit`, one alpha): coef
    T d | intercept T | alpha | score | one error | status. Moved verbatim out of
    bindings/x_linear_sgd_unpack.mojo (lane oracle-G6)."""
    return XlFitSizes(t * d + t + 2 + 1 + 1, 3 * d * d + 3 * d + t + d * t + 2 * n, 1)


def xl_logcv_sizes(n: Int, d: Int, kp: Int, folds: Int, n_cs: Int) -> XlFitSizes:
    """LogisticRegressionCV's ALGO_LOGCV words (x_linear/logcv_host.mojo `logcv_fit`): coef K' d | intercept K' | C_ |
    n_iter | scores F nC; theta P | C | objective scratch n (K' + 1) | L-BFGS work (P = K' (d + 1)); five int words.
    Moved verbatim out of bindings/x_linear_cv_unpack.mojo (lane oracle-G6)."""
    var p = kp * (d + 1)
    return XlFitSizes(kp * d + kp + 2 + folds * n_cs, p + 1 + n * (kp + 1) + xl_lbfgs_work(p), 5)


def xl_enetcv_sizes(d: Int, grid: Int, folds: Int, l1s: Int) -> XlFitSizes:
    """LassoCV's / ElasticNetCV's ALGO_ENETCV words (x_linear/cd.mojo `enetcv_fit`): coef d | intercept | alpha_ |
    l1_ratio_ | n_iter | alphas L A | mse L A F | the refit's duality gap (lane w520-s1a: dual_gap_ times the rows),
    and its float work. Moved verbatim out of bindings/x_linear_cv_unpack.mojo (lane oracle-G6)."""
    return XlFitSizes(d + 5 + l1s * grid + l1s * grid * folds, d * d + 4 * d + 3 + grid * (d + 2), 1)


def xl_sgd_class_floats(mut fp: List[Float64], class_weight: Int, n_classes: Int):
    """Append the SGD fit's class-weight parameters: (w1, w0) for two
    classes; the k positive weights then k ones for more."""
    var cwp = _F32P(unsafe_from_address=class_weight)
    if n_classes == 2:
        fp.append(Float64(cwp[unsafe_offset=1]))
        fp.append(Float64(cwp[unsafe_offset=0]))
    else:
        for c in range(n_classes):  # driver-loop: over the classes' positive weights (model structure)
            fp.append(Float64(cwp[unsafe_offset=c]))
        for c in range(n_classes):  # driver-loop: over the classes' negative weights (model structure)
            fp.append(1.0)


# ------------------------------------------------------------ cv splits


@fieldwise_init
struct XlSplitWords(Movable):
    """The int64 row indices of each cv split as addresses and counts (an
    address is 0 when its side is empty). UNPACK reads them off the
    split Arrays; the Arrays stay alive in the caller."""
    var train: List[Int]
    var train_sizes: List[Int]
    var test: List[Int]
    var test_sizes: List[Int]


def xl_cv_fold_ids_run(key: EntryRef, splits: XlSplitWords, n: Int, fold_ids: Int) raises -> Bool:
    """`_cv_fold_ids(splits, n)` on the base helper table: write each row's
    int32 fold into the n words at `fold_ids` (filled with -1 by the caller) and
    return True when the test sides partition the rows and every train side
    is the complement of its test side; False otherwise."""
    var covered = 0
    for k in range(len(splits.test)):  # driver-loop: over the cv splits
        var size = splits.test_sizes[k]
        if base_assign_fold_i64(key, splits.test[k] if size > 0 else 0, size, n, k, fold_ids) != 0:
            return False
        covered += size
    if covered != n:
        return False
    for k in range(len(splits.train)):  # driver-loop: over the cv splits
        var tr_size = splits.train_sizes[k]
        if tr_size != n - splits.test_sizes[k]:
            return False
        if tr_size > 0:
            if base_check_indices_i64(key, splits.train[k], tr_size, n) != 0:
                return False
            if base_count_fold_hits_i64(key, splits.train[k], tr_size, fold_ids, n, k) != 0:
                return False
    return True


def xl_cv_roles_limit(n: Int, name: String) raises:
    """Per-split roles are float32 row marks: n + 1 must stay exact."""
    if n + 1 > 16777216:
        raise Error("NotImplementedError: mojolearn " + name + ": cv splits that are not a partition are limited "
                    + "to 16,777,215 rows")


def xl_cv_roles_run(key: EntryRef, splits: XlSplitWords, n: Int, roles: Int, name: String) raises:
    """`_cv_roles_f32`: mark each split's train (1) and test (2) rows in its
    n float32 words of `roles` (x_linear/cv_roles.mojo), refusing an index
    outside the rows, a repeated row, or an empty side."""
    for k in range(len(splits.test)):  # driver-loop: over the cv splits
        for side in range(2):  # driver-loop: over the two sides of one split
            var size = splits.train_sizes[k] if side == 0 else splits.test_sizes[k]
            var rows = splits.train[k] if side == 0 else splits.test[k]
            var status = base_mark_split_roles_f32(key, rows if size > 0 else 0, size, n, k, side + 1, roles)
            if status == 1:
                raise Error("mojolearn " + name + ": a cv split holds an index outside [0, n_samples)")
            if status == 2:
                raise Error("mojolearn " + name + ": a cv split repeats a row, or puts a row on both sides")
        if splits.train_sizes[k] == 0 or splits.test_sizes[k] == 0:
            raise Error("mojolearn " + name + ": every cv split needs training and test rows")


# ------------------------------------------------- Lasso / ElasticNet (cd)
# RUN of the coordinate-descent pair's operations (UNPACK:
# bindings/x_linear_cd_unpack.mojo, PACK: bindings/x_linear_cd_pack.mojo).
# A request is addresses and plain words; the boundary keeps every
# addressed buffer alive and releases the GIL around the run.


struct XlCdFitRequest(Movable):
    """`cd_fit` of one design: `entry` is the solver operations entry of
    the estimator's route; `x` addresses n_rows x n_cols float32 words
    (C order when `row_major`, else F order), `y` n_rows targets, `coef`
    the n_cols result words, `info` one result word (the intercept),
    `sample_weight` n_rows weights or 0."""
    var entry: NativeDescriptorCall
    var x: Int
    var y: Int
    var coef: Int
    var info: Int
    var sample_weight: Int
    var n_rows: Int
    var n_cols: Int
    var fit_intercept: Bool
    var epochs: Int
    var shuffle: Bool
    var row_major: Bool
    var alpha: Float64
    var l1_ratio: Float64
    var tol: Float64
    var positive: Bool  # lane w643: scikit-learn's positive=True (coefficients >= 0)
    var precompute: Int  # lane w643b / w643a: the route word (solver/impl/cd_gram_rule.mojo CD_PRECOMPUTE_*)
    # lane w659: scikit-learn's warm_start=True: the n_cols words at `coef` are the fit's starting coefficients
    # (the member's previous solution); False starts from zero and the words are never read
    var warm: Bool
    # lane w689: scikit-learn's random_state of selection='random' (`shuffle`): the coordinate draws' seed
    var seed: Int
    # lane w732: scikit-learn's precompute given as the Gram matrix (precompute 3): its n_cols x n_cols words, 0 none;
    # `info` then holds three words
    var gram: Int

    def __init__(out self, entry: NativeDescriptorCall, x: Int, y: Int, coef: Int, info: Int, sample_weight: Int,
                 n_rows: Int, n_cols: Int, fit_intercept: Bool, epochs: Int, shuffle: Bool, row_major: Bool,
                 alpha: Float64, l1_ratio: Float64, tol: Float64, positive: Bool = False,
                 precompute: Int = CD_PRECOMPUTE_AUTO, warm: Bool = False, seed: Int = 0, gram: Int = 0):
        self.gram = gram
        self.positive = positive
        self.precompute = precompute
        self.warm = warm
        self.seed = seed
        self.entry = entry
        self.x = x
        self.y = y
        self.coef = coef
        self.info = info
        self.sample_weight = sample_weight
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.fit_intercept = fit_intercept
        self.epochs = epochs
        self.shuffle = shuffle
        self.row_major = row_major
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.tol = tol


def xl_cd_fit_run(request: XlCdFitRequest) raises -> Int:
    """ElasticNet.fit / Lasso.fit: one `cd_fit` call; n_iter. The
    coefficients are in `request.coef`, the intercept in `request.info`."""
    return solver_cd_fit_call(request.entry, request.x, request.y, request.coef, request.info,
                              request.sample_weight, request.n_rows, request.n_cols, request.fit_intercept,
                              request.epochs, request.shuffle, request.row_major, request.alpha, request.l1_ratio,
                              request.tol, request.positive, request.precompute, request.warm, request.seed,
                              request.gram)


struct XlCdPredictRequest(Movable):
    """`cd_predict`: `x` addresses n_rows x n_cols F-order float32 words,
    `coef` n_cols words, `dst` the n_rows result words."""
    var entry: NativeDescriptorCall
    var x: Int
    var coef: Int
    var dst: Int
    var n_rows: Int
    var n_cols: Int
    var intercept: Float64

    def __init__(out self, entry: NativeDescriptorCall, x: Int, coef: Int, dst: Int, n_rows: Int, n_cols: Int,
                 intercept: Float64):
        self.entry = entry
        self.x = x
        self.coef = coef
        self.dst = dst
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.intercept = intercept


def xl_cd_predict_run(request: XlCdPredictRequest) raises:
    """ElasticNet.predict / Lasso.predict: one `cd_predict` call into
    `request.dst`."""
    solver_cd_predict_call(request.entry, request.x, request.coef, request.dst, request.n_rows, request.n_cols,
                           request.intercept)


# ------------------------------------------------------------ decisions
# RUN of the inference operations (predict, decision_function,
# predict_proba, the one-class scores; UNPACK:
# bindings/x_linear_infer_unpack.mojo, PACK: bindings/x_linear_infer_pack.mojo).

# core/py2mojo_rows.mojo row modes of XL_OP_DECISION_ROWS.
comptime ROWS_SGD_PROBA = 2
comptime ROWS_LRCV_PROBA = 3


struct XlDecisionRequest(Movable):
    """One decision call of the x_linear operations entry. `operation` is
    XL_OP_DECISION (link(X @ W^T + b), float32 scores), XL_OP_DECISION_CODES
    (each row's int32 class code; `strict`, `below`, `above`) or
    XL_OP_DECISION_ROWS (the decision and the row link `rows_mode` in one
    call). `x` addresses rows x cols float32 words, `block` k rows of
    [coef | intercept], `dst` the result words; `status` is the deferred
    finite status word of X (0: X was tested at admission)."""
    var entry: NativeDescriptorCall
    var operation: Int
    var x: Int
    var block: Int
    var dst: Int
    var rows: Int
    var cols: Int
    var k: Int
    var link: Int
    var strict: Bool
    var below: Int
    var above: Int
    var rows_mode: Int
    var status: Int

    def __init__(out self, entry: NativeDescriptorCall, operation: Int, x: Int, block: Int, dst: Int, rows: Int,
                 cols: Int, k: Int, link: Int, strict: Bool, below: Int, above: Int, rows_mode: Int, status: Int):
        self.entry = entry
        self.operation = operation
        self.x = x
        self.block = block
        self.dst = dst
        self.rows = rows
        self.cols = cols
        self.k = k
        self.link = link
        self.strict = strict
        self.below = below
        self.above = above
        self.rows_mode = rows_mode
        self.status = status


def xl_decision_run(request: XlDecisionRequest) raises:
    """One decision call into `request.dst` (the same operands, in the same
    order, each operation always took)."""
    var addresses: List[Int] = [request.x, request.block, request.dst]
    var ints: List[Int] = [request.rows, request.cols, request.k]
    if request.operation == XL_OP_DECISION_CODES:
        ints.append(LINK_IDENTITY)
        ints.append(1 if request.strict else 0)
        ints.append(request.below)
        ints.append(request.above)
    elif request.operation == XL_OP_DECISION_ROWS:
        ints.append(request.link)
        ints.append(request.rows_mode)
    else:
        ints.append(request.link)
    ints.append(request.status)
    _ = native_descriptor_call(request.entry, request.operation, addresses, ints, List[Float64]())


@fieldwise_init
struct XlBayesStdRequest(Movable):
    """BayesianRidge / ARDRegression predict(return_std=True)'s standard
    deviations (XL_OP_BAYES_STD; lane mf-iterimp2): X as `rows` x `cols`
    float32 words at `x`; `factor` True (BayesianRidge): V (cols x cols) at
    `s`, ev (cols) at `ev`, alpha_ and lambda_; False (ARDRegression):
    sigma_ (dk x dk) at `s` over the dk kept columns' int32 indices at
    `kept` (0: every column); X_offset_ (cols float32) at `offset`; the
    `rows` float32 results at `dst`."""
    var entry: NativeDescriptorCall
    var x: Int
    var s: Int
    var ev: Int
    var offset: Int
    var kept: Int
    var dst: Int
    var rows: Int
    var cols: Int
    var dk: Int
    var factor: Bool
    var alpha: Float64
    var lam: Float64


def xl_bayes_std_run(request: XlBayesStdRequest) raises:
    """One XL_OP_BAYES_STD call into `request.dst`."""
    var addresses: List[Int] = [request.x, request.s, request.ev, request.offset, request.kept, request.dst]
    var ints: List[Int] = [request.rows, request.cols, request.dk, 1 if request.factor else 0]
    var floats: List[Float64] = [request.alpha, request.lam]
    _ = native_descriptor_call(request.entry, XL_OP_BAYES_STD, addresses, ints, floats)


# lane w550-a3a: the row sums of the cross-validated forms (x_linear/path_sums.mojo; XL_OP_RESIDUE, XL_OP_HITS,
# XL_OP_CODED_XTY on the route's column: device kernels on a GPU column, the same bodies on the host's cores)


def xl_residue_run(entry: NativeDescriptorCall, x: Int, wb: Int, y: Int, n: Int, d: Int, k: Int, dst: Int) raises:
    """The 2k residue sums of k path steps (wb: k x (d + 1) [coef | intercept] rows) over n rows into `dst` (2k
    float32 words: sum r_t^2, then sum r_t r_(t+1)). X and y: host words, or fold X words on a GPU column."""
    var addresses: Array[Int, XL_RESIDUE_ADDRESSES] = [x, wb, y, dst]
    var ints: Array[Int, XL_RESIDUE_INTS] = [n, d, k]
    var floats: Array[Float64, 0] = []
    _ = native_descriptor_call_fixed(entry, XL_OP_RESIDUE, addresses, ints, floats)


def xl_hits_run(entry: NativeDescriptorCall, x: Int, wb: Int, truth: Int, n: Int, d: Int, k: Int, strict: Bool,
                below: Int, above: Int, status: Int) raises -> Int:
    """The rows whose class code of the decision block equals the int32 `truth` code (host words, or a fold X word
    on a GPU column). An integer count. `status`: X's deferred finite word (0: X was tested)."""
    var addresses: Array[Int, XL_HITS_ADDRESSES] = [x, wb, truth]
    var ints: Array[Int, XL_HITS_INTS] = [n, d, k, 1 if strict else 0, below, above, status]
    var floats: Array[Float64, 0] = []
    return native_descriptor_call_fixed(entry, XL_OP_HITS, addresses, ints, floats)


def xl_hits_weighted_run(entry: NativeDescriptorCall, x: Int, wb: Int, truth: Int, n: Int, d: Int, k: Int,
                         strict: Bool, below: Int, above: Int, status: Int) raises -> Float64:
    """The weighted accuracy of the decision block (lane w708b): `xl_hits_run`'s rows, each counted by its weight, over
    the total weight: accuracy_score's own two binary64 sums (x_metrics/wsum.mojo) and its division. `truth`: 2n
    words, the int32 codes then the float32 row weights (host words, or one fold X word on a GPU column). The two sums
    are all that comes back. NaN when the weights sum to 0."""
    var sums = List[Float64](length=2, fill=0.0)
    var addresses: Array[Int, XL_HITS_ADDRESSES_WEIGHTED] = [x, wb, truth, Int(sums.unsafe_ptr())]
    var ints: Array[Int, XL_HITS_INTS] = [n, d, k, 1 if strict else 0, below, above, status]
    var floats: Array[Float64, 0] = []
    _ = native_descriptor_call_fixed(entry, XL_OP_HITS, addresses, ints, floats)
    if len(sums) != 2 or sums[1] == 0.0:  # (named after the call: it wrote them through their address)
        return nan_f64()
    return sums[0] / sums[1]


struct XlDeviance(ImplicitlyCopyable, Movable):
    """What XL_OP_DEVIANCE answers of a generalized linear regressor's rows: `ranged` False when a target lies outside
    the family's range, else `d2`, the fraction of deviance explained."""
    var ranged: Bool
    var d2: Float64

    def __init__(out self, ranged: Bool, d2: Float64):
        self.ranged = ranged
        self.d2 = d2


def xl_deviance_run(entry: NativeDescriptorCall, x: Int, block: Int, y: Int, weights: Int, n: Int, d: Int, log_link: Bool,
                    status: Int, power: Float64) raises -> XlDeviance:
    """D^2 = 1 - D(y, mu) / D(y, mean(y)) of n >= 1 rows under a Tweedie power (x_linear/deviance.mojo) on the route's
    column. `block` [coef | intercept]; `y` and `weights` (0: none) finite float32 rows; `status` X's deferred finite
    word (0: X was tested). A null model that explains y exactly leaves the quotient to IEEE, as scikit-learn does:
    minus infinity, or NaN for a model as exact."""
    var sums = List[Float64](length=4, fill=0.0)
    var addresses: Array[Int, XL_DEVIANCE_ADDRESSES] = [x, block, y, weights, Int(sums.unsafe_ptr())]
    var ints: Array[Int, XL_DEVIANCE_INTS] = [n, d, 1 if log_link else 0, status]
    var floats: Array[Float64, XL_DEVIANCE_FLOATS] = [power]
    _ = native_descriptor_call_fixed(entry, XL_OP_DEVIANCE, addresses, ints, floats)
    if len(sums) != 4 or sums[0] != sums[0]:  # (named after the call: it wrote them through their address)
        return XlDeviance(False, nan_f64())
    var d2 = 1.0 - sums[2] / sums[3]
    return XlDeviance(True, d2 if d2 == d2 else nan_f64())


def xl_coded_xty_run(entry: NativeDescriptorCall, x: Int, codes: Int, n: Int, d: Int, cols: Int, shift: Int,
                     dst: Int) raises:
    """cols x d float32 words into `dst`: sum_i x_ij s_ic, s_ic = 1 where codes_i == c + shift, else -1."""
    var addresses: Array[Int, XL_CODED_XTY_ADDRESSES] = [x, codes, dst]
    var ints: Array[Int, XL_CODED_XTY_INTS] = [n, d, cols, shift]
    var floats: Array[Float64, 0] = []
    _ = native_descriptor_call_fixed(entry, XL_OP_CODED_XTY, addresses, ints, floats)


def xl_ard_kept_run(lambdas: Int, d: Int, threshold: Float64, dst: Int) -> Int:
    """ARDRegression's kept columns (lambda_ < threshold_lambda in float32,
    the fit's own rule, x_linear/bayes.mojo `ard_update`) as int32 indices
    ascending at `dst` (d words of room). Returns their count."""
    var lam = _F32P(unsafe_from_address=lambdas)
    var out = _I32P(unsafe_from_address=dst)
    var thr = Float32(threshold)
    var dk = 0
    for j in range(d):  # driver-loop: over the fitted features (model structure, one compare each)
        if lam[unsafe_offset=j] < thr:
            out[unsafe_offset=dk] = Int32(j)
            dk += 1
    return dk


# ------------------------------------------------------------------ fits
# RUN of the fit operations: one typed request per XL_OP_FIT /
# XL_OP_FIT_FOLD call (UNPACK: bindings/x_linear_common_unpack.mojo
# `xl_fit_build` and each group's bindings/x_linear_<group>_unpack.mojo).


struct XlFitRequest(Movable):
    """One fit call of the x_linear operations entry: the route `algo`, X
    as `x_size` float32 words at `x` (n rows of d), the `y_size` 32-bit
    target words at `y`, the route's integer and float hyperparameters and
    the `n_out` float32 result words at `dst` (`n_fw` / `n_iw`: the float
    and int work words). `fold`: X is a model-selection fold resident on
    the device (`base_id`, `base_rows`, `index_id`; no host words)."""
    var entry: NativeDescriptorCall
    var algo: Int
    var x: Int
    var x_size: Int
    var n: Int
    var d: Int
    var y: Int
    var y_size: Int
    var ip: List[Int]
    var fp: List[Float64]
    var n_out: Int
    var n_fw: Int
    var n_iw: Int
    var dst: Int
    var fold: Bool
    var base_id: Int
    var base_rows: Int
    var index_id: Int
    #: XL_OP_FIT's fourth address (lane w708c; 0: none): the slot that keeps Ridge's leave-one-out predictions
    var kept: Int

    def __init__(out self, entry: NativeDescriptorCall, algo: Int, x: Int, x_size: Int, n: Int, d: Int, y: Int,
                 y_size: Int, var ip: List[Int], var fp: List[Float64], n_out: Int, n_fw: Int, n_iw: Int, dst: Int,
                 fold: Bool, base_id: Int, base_rows: Int, index_id: Int):
        self.entry = entry
        self.algo = algo
        self.x = x
        self.x_size = x_size
        self.n = n
        self.d = d
        self.y = y
        self.y_size = y_size
        self.ip = ip^
        self.fp = fp^
        self.n_out = n_out
        self.n_fw = n_fw
        self.n_iw = n_iw
        self.dst = dst
        self.fold = fold
        self.base_id = base_id
        self.base_rows = base_rows
        self.index_id = index_id
        self.kept = 0


def xl_fit_run(request: XlFitRequest) raises -> Tuple[Int, Int]:
    """One fit call into `request.dst`. Returns a device fold's (finite,
    range) status words, (0, 0) for a fit from host words."""
    if request.fold:
        return xl_run_fit_fold(request.entry, request.algo, request.base_id, request.base_rows, request.index_id,
                               request.n, request.d, request.y, request.y_size, request.ip, request.fp,
                               request.n_out, request.n_fw, request.n_iw, request.dst)
    _ = xl_run_fit(request.entry, request.algo, request.x, request.x_size, request.n, request.d, request.y,
                   request.y_size, request.ip, request.fp, request.n_out, request.n_fw, request.n_iw, request.dst,
                   request.kept)
    return (0, 0)


def xl_isotonic_fit_run(request: XlFitRequest, auto: Bool, targets: Int) raises -> Bool:
    """IsotonicRegression.fit: the direction, then the one fit call. With
    increasing='auto' the direction is the sign of Spearman's rho of the
    column at `request.x` and the `request.n` targets at `targets`, exact,
    on the binding (XL_OP_SPEARMAN); it is the fit's first Int word.
    Returns True for increasing."""
    if not auto:
        _ = xl_fit_run(request)
        return request.ip[0] != 0
    var columns: Array[Int, XL_SPEARMAN_ADDRESSES] = [request.x, targets]
    var count: Array[Int, XL_SPEARMAN_INTS] = [request.n]
    var no_floats: Array[Float64, 0] = []
    var sign = native_descriptor_call_fixed(request.entry, XL_OP_SPEARMAN, columns, count, no_floats)
    var ip = request.ip.copy()
    ip[0] = 1 if sign >= 0 else 0
    _ = xl_run_fit(request.entry, request.algo, request.x, request.x_size, request.n, request.d, request.y,
                   request.y_size, ip, request.fp, request.n_out, request.n_fw, request.n_iw, request.dst)
    return sign >= 0


def xl_huber_fit_run(request: XlFitRequest, targets: Int, flags: Int, link: Int, epsilon: Float64) raises:
    """HuberRegressor.fit: the fit, then the outlier flag of each training
    row (one byte at `flags`; |y - prediction| > scale * epsilon) from the
    X the fit read, in one device session (XL_OP_HUBER_OUT). The fit's
    first d + 1 result words are [coef | intercept], the one-row
    coefficient block the flags call reads as it is; `scale` is the word
    after them (`float(scale_) * epsilon`, one binary64 product)."""
    _ = xl_fit_run(request)
    var d = request.d
    var thr = Float64(xl_run_word(request.dst, d + 1)) * epsilon
    var addresses: List[Int] = [request.x, request.dst, targets, flags]
    var ints: List[Int] = [request.n, d, link]
    var floats: List[Float64] = [thr]
    _ = native_descriptor_call(request.entry, XL_OP_HUBER_OUT, addresses, ints, floats)


# ---------------------------------------------------------- class weights
# RUN of the class-weight step of the classifier fits (SGDClassifier,
# Perceptron, PassiveAggressiveClassifier, RidgeClassifier,
# LogisticRegressionCV; UNPACK: bindings/x_linear_common_unpack.mojo
# `xl_class_weights_unpack`). It ran inside UNPACK, as its own GIL release,
# until 2026-11-21 (lane dw-xlinear): its results are words of the fit
# request (SGD: float parameters; RidgeClassifier and LogisticRegressionCV:
# row weights among the target words), so the fit RUN makes the call first
# and finishes its own request.


struct XlClassPrepRequest(Movable):
    """One XL_OP_CLASS_PREP call: the n int32 class codes at `codes`, the n
    checked sample weights at `sample_weight` (0: none), the k class
    weights at `class_weight` (read when not `balanced`, written when
    `balanced`), the n row weights written at `rows` (0: not wanted).
    `weighted`: 'balanced' counts the sample weights. `active` False: the
    fit has no class-weight step and RUN makes no call."""
    var active: Bool
    var codes: Int
    var sample_weight: Int
    var class_weight: Int
    var rows: Int
    var n: Int
    var k: Int
    var balanced: Bool
    var weighted: Bool

    def __init__(out self, active: Bool, codes: Int, sample_weight: Int, class_weight: Int, rows: Int, n: Int,
                 k: Int, balanced: Bool, weighted: Bool):
        self.active = active
        self.codes = codes
        self.sample_weight = sample_weight
        self.class_weight = class_weight
        self.rows = rows
        self.n = n
        self.k = k
        self.balanced = balanced
        self.weighted = weighted


def xl_class_prep_none() -> XlClassPrepRequest:
    """The request of a fit without a class-weight step."""
    return XlClassPrepRequest(False, 0, 0, 0, 0, 0, 0, False, False)


def xl_class_prep_run(entry: NativeDescriptorCall, prep: XlClassPrepRequest) raises -> Int:
    """`_class_prep` on the binding (`x_linear_class_prep`): the class
    weights and the row weights land in the request's words; returns the
    largest unweighted class count."""
    var addresses: List[Int] = [prep.codes, prep.sample_weight, prep.class_weight, prep.rows]
    var ints: List[Int] = [prep.n, prep.k, 1 if prep.balanced else 0,
                           1 if (prep.balanced and prep.weighted and prep.sample_weight != 0) else 0]
    return native_descriptor_call(entry, XL_OP_CLASS_PREP, addresses, ints, List[Float64]())


def xl_row_weights_check(address: Int, n: Int) raises:
    """The weight admission's refusals (bindings/admitted_input_unpack.mojo
    `admit_weights`: finiteness, sign, all zero) on n row weights the
    class-weight step wrote."""
    if not host_all_finite_f32(_F32P(unsafe_from_address=address), n):
        raise Error("Input sample_weight contains NaN or infinity.")
    admitted_weights_run(address, address, n, False)


def xl_class_fit_run(request: XlFitRequest, prep: XlClassPrepRequest) raises -> Tuple[Int, Int]:
    """A classifier fit: the class-weight step when the fit has one, then
    the fit call. ALGO_SGD takes the k class weights as its last float
    parameters (`xl_sgd_class_floats`); ALGO_RIDGE reads the n row weights
    the step wrote behind the class codes (`prep.rows` addresses the second
    n target words), checked as the weight admission checks them. Returns
    a device fold's (finite, range) status words, (0, 0) otherwise."""
    if not prep.active:
        return xl_fit_run(request)
    _ = xl_class_prep_run(request.entry, prep)
    if request.algo == ALGO_SGD:
        var fp = request.fp.copy()
        xl_sgd_class_floats(fp, prep.class_weight, prep.k)
        _ = xl_run_fit(request.entry, request.algo, request.x, request.x_size, request.n, request.d, request.y,
                       request.y_size, request.ip, fp, request.n_out, request.n_fw, request.n_iw, request.dst)
        return (0, 0)
    xl_row_weights_check(prep.rows, prep.n)
    return xl_fit_run(request)


def xl_logcv_fit_run(request: XlFitRequest, prep: XlClassPrepRequest, stratified: Bool, folds: Int) raises:
    """LogisticRegressionCV.fit: the class-weight step (the row weights land
    among the fit's target words when the fit is weighted), the stratified
    fold count against the largest class (`_check_stratified_folds`), then
    the one fit call."""
    var largest = xl_class_prep_run(request.entry, prep)
    if stratified and (folds < 2 or folds > largest):
        raise Error("mojolearn: cv must be None or an int in [2, the largest class size]")
    _ = xl_fit_run(request)


# ------------------------------------------------------------------ RidgeCV
# RUN of RidgeCV.fit (UNPACK: bindings/x_linear_cv_unpack.mojo, PACK:
# bindings/x_linear_cv_pack.mojo). One request serves its three paths:
# cv=None (one fit over the alpha grid), the k-fold path (the fold scores on
# the binding, the best alpha, the refit) and the split path (per split and
# alpha a fit, the prediction of the test rows and their R^2; then the mean
# per alpha, the first best, the refit).
#
# The split path's alpha loop is serial by nature: each fit, prediction and
# R^2 is one launch on the estimator's one device (each parallel inside),
# and the test R^2 of an alpha reads that alpha's fit. The splits run one
# after another for the same reason (they share the one device and the
# boundary's scratch words). Since lane mf-split4b a split's rows are
# gathered here by the base helper table's typed `gather_rows_bytes`
# (core/base_entry_table.mojo BH_GATHER_ROWS_BYTES: the device gather on the
# GPU binding, the host walk on the host one, the same entry the door called
# through CPython), so every split runs in ONE RUN (`xl_ridge_cv_splits_run`).


struct XlRidgeCvRequest(Movable):
    """RidgeCV.fit: X as n rows of d float32 words at `x`; the n targets at
    `y`, followed by the n checked sample weights when `weighted`; the alpha
    grid; `dst`: the result words of the final fit. `folds` and `scores`
    (A float32 words): the k-fold path. `scores` ((A, k) float64 words, row
    per alpha), `means` (A float64 words), `k` (the cv splits), `r2` (the
    R^2 entry of the metrics image of the estimator's device,
    core/metrics_entry_table.mojo) and `helpers` (the base helper table):
    the split path."""
    var entry: NativeDescriptorCall
    var x: Int
    var n: Int
    var d: Int
    var y: Int
    var weighted: Bool
    var fit_intercept: Bool
    var alphas: List[Float64]
    var dst: Int
    var folds: Int
    var scores: Int
    var means: Int
    var k: Int
    var r2: NativeDescriptorCall
    var helpers: EntryRef
    #: THE FOLD X WORD's store (lane vdf-scope-linear3): when `x` is a fold
    #: word (negative, core/fold_x_device.mojo) the caller sets the x_prep
    #: family store holding its slot, and the split path takes each split's
    #: rows from that slot on the device (`_xl_split_take`). Unresolved
    #: otherwise (host X: the base helper gathers).
    var fold_store: EntryRef
    #: The plain fit's leave-one-out word (x_linear/ridge_words.mojo; cv=None only): RIDGE_LOO_SCORE scores one alpha
    #: too, RIDGE_LOO_KEEP (store_cv_results) also keeps every sample's error of every alpha after the result words
    #: (x_linear/ridge.mojo `ridge_cv_at`; `dst` then holds n x T x A words more). RIDGE_LOO_NONE otherwise.
    var loo: Int
    #: A y OF SEVERAL TARGETS (lane w708): the targets T of the rows x T words at `y` (the weights follow them); 1 for
    #: a y of one column. The k-fold path takes one target; the split path reads T from here.
    var targets: Int
    #: alpha_per_target with T > 1 (cv=None only): each target its own alpha (x_linear/ridge.mojo
    #: RIDGE_IP_PER_TARGET; `dst` then holds 2 T words more, `xl_ridge_per_target_at`).
    var per_target: Bool
    #: The split path with T > 1: the targets one after another (T x n words, `xl_ridge_target_columns`), from which
    #: each split's test targets are gathered for the per-target R^2; 0 for one target (y itself).
    var columns: Int
    #: The split path's `scoring` (lane w708a, x_linear/ridge_scoring.mojo): one resolved scorer in place of the R^2;
    #: empty (no allocation) for the default.
    var scorer: List[XlRidgeScorer]
    #: The plain fit with RIDGE_LOO_PREDICT (lane w708c; 0: none): the fold X word of the slot that keeps the
    #: predictions on a GPU column (`dst` then holds the fit's other words only)
    var kept: Int
    #: The split path's route (lane w708c): on a GPU column that ships the resident store each split's predictions stay
    #: in a slot and its scores are read there (`XlScoredSide`); a host route otherwise
    var route: DeviceRoute

    def __init__(out self, entry: NativeDescriptorCall, x: Int, n: Int, d: Int, y: Int, weighted: Bool,
                 fit_intercept: Bool, var alphas: List[Float64], dst: Int, folds: Int, scores: Int, means: Int,
                 k: Int, r2: NativeDescriptorCall, helpers: EntryRef):
        self.entry = entry
        self.x = x
        self.n = n
        self.d = d
        self.y = y
        self.weighted = weighted
        self.fit_intercept = fit_intercept
        self.alphas = alphas^
        self.dst = dst
        self.folds = folds
        self.scores = scores
        self.means = means
        self.k = k
        self.r2 = r2
        self.helpers = helpers
        self.fold_store = entry_ref_unresolved()
        self.loo = RIDGE_LOO_NONE
        self.targets = 1
        self.per_target = False
        self.columns = 0
        self.scorer = List[XlRidgeScorer]()
        self.kept = 0
        self.route = DeviceRoute(0)


def xl_ridge_out(d: Int, grid: Int, targets: Int = 1) -> Int:
    """The result words of one ridge fit of `targets` targets over `grid` alphas: coef (targets x d), the
    intercepts, the chosen alpha, its score, the grid's scores, status."""
    return targets * d + targets + 2 + grid + 1


def xl_ridge_per_target_at(n: Int, d: Int, grid: Int, targets: Int, store: Bool) -> Int:
    """The first of the 2 T words of a per-target fit (x_linear/ridge.mojo `ridge_per_target_at`: [1 + alpha index,
    0 for none | the least mean squared leave-one-out error])."""
    return ridge_per_target_at(n, d, targets, grid, store)


def xl_ridge_cv_sizes(n: Int, d: Int, grid: Int, targets: Int = 1) -> XlFitSizes:
    """A ridge of `targets` targets over `grid` alphas (RidgeCV cv=None): `xl_ridge_out` result words and the float
    work of x_linear/ridge_host.mojo `ridge_fit` (lane oracle-G6: named here for the oracle check, the same integers;
    T targets as `_cls_ridge`'s leave-one-out: 3 d^2 + 3 d + T + 2 d T + 2 n T, one target the words of before)."""
    if targets == 1:
        return XlFitSizes(xl_ridge_out(d, grid), 3 * d * d + 3 * d + 1 + d + 2 * n, 1)
    return XlFitSizes(xl_ridge_out(d, grid, targets), 3 * d * d + 3 * d + targets + 2 * d * targets + 2 * n * targets,
                      1)


def xl_ridge_singular(dst: Int, d: Int, grid: Int, targets: Int = 1) -> Bool:
    """Status 2: X'X + alpha I does not factor even in float-float (the
    alpha is the float32 word T d + T of the result)."""
    return xl_run_word(dst, targets * d + targets + 2 + grid) == 2.0


def _xl_ridge_run(entry: NativeDescriptorCall, x: Int, n: Int, d: Int, y: Int, weighted: Bool,
                  fit_intercept: Bool, alphas: List[Float64], dst: Int, loo: Int = RIDGE_LOO_NONE, targets: Int = 1,
                  per_target: Bool = False, kept_at: Int = 0) raises:
    """`_ridge_run(est, a, n, d, Y, T, alphas, sample_weight)`: `targets`
    targets (n x T words at `y`, the weights after them), the alphas' Gram
    solves, into the `xl_ridge_out(d, len(alphas), T)` words at `dst`.
    `loo`: the leave-one-out word (x_linear/ridge_words.mojo); RIDGE_LOO_KEEP
    writes n x T x A words more, every sample's leave-one-out error, and
    RIDGE_LOO_PREDICT its prediction there
    (x_linear/ridge.mojo `ridge_cv_at`); `per_target`, alpha_per_target:
    then 2 T words, `xl_ridge_per_target_at`. `kept_at` (lane w708c; 0:
    none): RIDGE_LOO_PREDICT's predictions stay in that slot, not in `dst`."""
    var grid = len(alphas)
    var ip: List[Int] = [targets, 1 if fit_intercept else 0, grid, 1 if weighted else 0, 0, loo]
    if per_target:
        ip.append(1)  # RIDGE_IP_PER_TARGET
    var sz = xl_ridge_cv_sizes(n, d, grid, targets)
    var kept = (loo == RIDGE_LOO_KEEP or loo == RIDGE_LOO_PREDICT) and kept_at == 0
    var n_res = sz.out + (n * targets * grid if kept else 0) + (2 * targets if per_target else 0)
    _ = xl_run_fit(entry, ALGO_RIDGE, x, n * d, n, d, y, (targets + 1) * n if weighted else targets * n, ip, alphas,
                   n_res, sz.fw, sz.iw, dst, kept_at)


def xl_ridge_cv_plain_run(request: XlRidgeCvRequest) raises:
    """cv=None: one fit over the alpha grid into `request.dst` (with `request.loo` RIDGE_LOO_KEEP, every sample's
    error; with `request.per_target`, each target's own choice)."""
    _xl_ridge_run(request.entry, request.x, request.n, request.d, request.y, request.weighted,
                  request.fit_intercept, request.alphas, request.dst, request.loo, request.targets,
                  request.per_target, request.kept)


def xl_ridge_target_columns(y: Int, n: Int, targets: Int, dst: Int):
    """The n x T float32 targets at `y` one after another (T x n words at `dst`; largest index T n - 1): the split
    path's per-target test targets are gathered from them. A layout change of the caller's host y at admission, the
    rows split across the workers; once per fit of a y of several targets with a cv."""
    var source = _F32P(unsafe_from_address=y)
    var target = _F32P(unsafe_from_address=dst)
    var tasks = host_predict_task_count_work(n, n * targets)
    var chunk = host_predict_chunk(n, tasks)

    def rows(worker: Int) {imm source, imm target, imm chunk, imm n, imm targets}:
        for i in range(worker * chunk, min(n, (worker + 1) * chunk)):
            for t in range(targets):
                target[unsafe_offset=t * n + i] = source[unsafe_offset=i * targets + t]

    host_parallelize(rows, tasks)


def xl_ridge_cv_kfold_run(request: XlRidgeCvRequest) raises -> Int:
    """`_fit_kfold`: the k-fold scores of every alpha on the binding
    (ALGO_RIDGE_KFOLD) into `request.scores`, the first best finite score
    (XL_OP_BEST_ALPHA), then the fit of all rows at that alpha into
    `request.dst`. Returns the best alpha's index."""
    var grid = len(request.alphas)
    var n = request.n
    var d = request.d
    var ip: List[Int] = [request.folds, 1 if request.fit_intercept else 0, grid]
    _ = xl_run_fit(request.entry, ALGO_RIDGE_KFOLD, request.x, n * d, n, d, request.y, n, ip, request.alphas, grid,
                   2 * d * d + 3 * d + 1 + grid * (d + 2) + grid * (n // request.folds + 1), 1, request.scores)
    var addresses: List[Int] = [request.scores]
    var counts: List[Int] = [grid]
    var best = native_descriptor_call(request.entry, XL_OP_BEST_ALPHA, addresses, counts, List[Float64]())
    if best < 0:
        raise Error("mojolearn RidgeCV: X'X + alpha I is singular in float32 for every alpha "
                    + "(rescale X, or use larger alphas)")
    var one: List[Float64] = [request.alphas[best]]
    _xl_ridge_run(request.entry, request.x, n, d, request.y, False, request.fit_intercept, one, request.dst)
    return best


def _xl_r2_true_refuse(y_true: Int, n: Int) raises:
    if not host_all_finite_f32(_F32P(unsafe_from_address=y_true), n):
        raise Error("mojolearn metrics: y_true contains NaN or infinity; remove or "
                    + "replace the non-finite values first")


def _xl_r2_pred_refuse() raises:
    raise Error("mojolearn metrics: y_pred contains NaN or infinity; remove or "
                + "replace the non-finite values first")


def _xl_r2_weights_refuse(helpers: EntryRef, weights: Int, n: Int) raises:
    if not (base_reduce_stat(helpers, weights, 0, n, 1).f > 0):
        raise Error("mojolearn r2_score: sample_weight must have positive total weight")


def xl_r2_side_run(r2: NativeDescriptorCall, helpers: EntryRef, side: XlScoredSide, first: Bool) raises -> Float64:
    """`xl_r2_run` over one scored side (lane w708c): host words on the CPU column; on a GPU column the predictions stay
    in the side's slot, which the R^2 entry reads (MR_R2_SLOTS / MR_R2_WEIGHTED_SLOTS: the same kernel on the same
    words) after a finite test there. One finite word and the R^2 come home."""
    if not side.device:
        return xl_r2_run(r2, helpers, side.truth, side.response(), side.weights, side.rows, first)
    var n = side.rows
    if first:
        _xl_r2_true_refuse(side.truth, n)
        if side.weights != 0:
            _xl_r2_weights_refuse(helpers, side.weights, n)
    if not member_handoff_finite(side.route, side.blocks[0].view()):
        _xl_r2_pred_refuse()
    var value = List[Float64](length=1, fill=0.0)
    var out = Int(value.unsafe_ptr())
    # (an input that names a slot has its address word unread: the true side's host words stand there)
    if side.weights != 0:
        var weighted: List[Int] = [side.truth, side.truth, side.weights, out]
        var words: List[Int] = [n, side.blocks[1].slot, side.blocks[0].slot, side.blocks[2].slot]
        _ = native_descriptor_call(r2, MR_R2_WEIGHTED_SLOTS, weighted, words, List[Float64]())
    else:
        var plain: List[Int] = [side.truth, side.truth, out]
        var words: List[Int] = [n, side.blocks[1].slot, side.blocks[0].slot]
        _ = native_descriptor_call(r2, MR_R2_SLOTS, plain, words, List[Float64]())
    var result = value[0]
    _ = value^
    return result


def xl_r2_run(r2: NativeDescriptorCall, helpers: EntryRef, y_true: Int, y_pred: Int, weights: Int, n: Int,
              first: Bool) raises -> Float64:
    """`metrics.r2_score(y_true, y_pred, sample_weight=weights)` of n
    float32 words each (`weights` 0: unweighted) as one typed call of the
    metrics image's R^2 entry (core/metrics_entry_table.mojo MR_R2 /
    MR_R2_WEIGHTED: the bodies its Python `r2_score` /
    `r2_score_weighted` entries run), with the refusals the metrics door
    made: NaN or infinity in either vector, weights without a positive
    total. `first` False: `y_true` and `weights` were checked by an earlier
    call over the same words. The weights are rows of weights the fit
    already admitted, so they are finite and not negative."""
    if first:
        _xl_r2_true_refuse(y_true, n)
    if not host_all_finite_f32(_F32P(unsafe_from_address=y_pred), n):
        _xl_r2_pred_refuse()
    var value = List[Float64](length=1, fill=0.0)
    var words: List[Int] = [n]
    if weights != 0:
        if first:
            _xl_r2_weights_refuse(helpers, weights, n)
        var weighted: List[Int] = [y_true, y_pred, weights, Int(value.unsafe_ptr())]
        _ = native_descriptor_call(r2, MR_R2_WEIGHTED, weighted, words, List[Float64]())
    else:
        var plain: List[Int] = [y_true, y_pred, Int(value.unsafe_ptr())]
        _ = native_descriptor_call(r2, MR_R2, plain, words, List[Float64]())
    var result = value[0]
    _ = value^
    return result


struct XlRidgeFoldRequest(Movable):
    """One cv split of RidgeCV's split path, its rows already gathered:
    `x_train` (n_train rows of d words), `y_train` (the n_train targets,
    followed by the n_train weights when the fit is weighted), `x_test` of
    n_test rows; `sides` (lane w708c; opened and closed by the split's
    owner): the scored sides, one a target for the R^2 (its test targets, the
    test weights, its predictions), one for every target together with a
    `scoring`; scratch words the boundary owns: `fit` (`xl_ridge_out(d, 1)`
    words) and the int32 finite `status` word of the prediction; `column`:
    this split's column of the score table."""
    var x_train: Int
    var n_train: Int
    var y_train: Int
    var x_test: Int
    var n_test: Int
    var sides: List[XlScoredSide]
    var fit: Int
    var status: Int
    var column: Int

    def __init__(out self, x_train: Int, n_train: Int, y_train: Int, x_test: Int, n_test: Int, fit: Int, status: Int,
                 column: Int):
        self.x_train = x_train
        self.n_train = n_train
        self.y_train = y_train
        self.x_test = x_test
        self.n_test = n_test
        self.sides = List[XlScoredSide]()
        self.fit = fit
        self.status = status
        self.column = column


def xl_ridge_cv_fold_run(request: XlRidgeCvRequest, fold: XlRidgeFoldRequest, est: String) raises -> Int:
    """One split: per alpha the ridge fit of the training rows, the
    prediction of the test rows from the fit's own [coef | intercept] words
    (XL_OP_DECISION, identity link) and its R^2 against the test targets,
    written to (alpha, `fold.column`) of the score table. Returns -1, or
    the index of the first alpha whose system does not factor even in
    float-float (its result words are in `fold.fit`; the boundary refuses
    in the fit's words)."""
    var d = request.d
    var words = xl_ridge_out(d, 1)
    var fit = _F32P(unsafe_from_address=fold.fit)
    var table = _F64P(unsafe_from_address=request.scores)
    if request.weighted:
        # the weight admission's all-zero refusal, once for the split's rows
        var w_train = fold.y_train + 4 * fold.n_train
        admitted_weights_run(w_train, w_train, fold.n_train, False)
    for i in range(len(request.alphas)):  # driver-loop: over the alpha grid (serial by nature: see the banner)
        for j in range(words):  # small-loop(the d + 5 result words of one fit)
            fit[unsafe_offset=j] = Float32(0)
        var one: List[Float64] = [request.alphas[i]]
        _xl_ridge_run(request.entry, fold.x_train, fold.n_train, d, fold.y_train, request.weighted,
                      request.fit_intercept, one, fold.fit)
        if xl_ridge_singular(fold.fit, d, 1):
            return i
        _I32P(unsafe_from_address=fold.status)[unsafe_offset=0] = Int32(0)
        var addresses: List[Int] = [fold.x_test, fold.fit, fold.sides[0].response()]
        var ints: List[Int] = [fold.n_test, d, 1, LINK_IDENTITY, fold.status]
        _ = native_descriptor_call(request.entry, XL_OP_DECISION, addresses, ints, List[Float64]())
        xl_run_status_refuse(fold.status, est)
        table[unsafe_offset=i * request.k + fold.column] = xl_r2_side_run(request.r2, request.helpers, fold.sides[0], i == 0)
    return -1


def _xl_ridge_cv_fold_targets_run(request: XlRidgeCvRequest, fold: XlRidgeFoldRequest, est: String) raises -> Int:
    """`xl_ridge_cv_fold_run` for a y of T > 1 targets (lane w708; scikit-learn's GridSearchCV over Ridge): per alpha
    ONE fit of every target (one factor), then per target its prediction of the test rows (its [coef | intercept]
    row) and its R^2, and the table's word their mean over the targets, in order (r2_score's uniform average).
    `fold.y_train` holds n_train x T words (then the weights), `fold.sides` one side a target, `fold.fit`
    `xl_ridge_out(d, 1, T)` words. Returns as that function."""
    var d = request.d
    var t_n = request.targets
    var words = xl_ridge_out(d, 1, t_n)
    var fit = _F32P(unsafe_from_address=fold.fit)
    var table = _F64P(unsafe_from_address=request.scores)
    if request.weighted:
        # the weight admission's all-zero refusal, once for the split's rows
        var w_train = fold.y_train + 4 * fold.n_train * t_n
        admitted_weights_run(w_train, w_train, fold.n_train, False)
    var block = List[Float32](length=t_n * (d + 1), fill=0.0)
    var block_at = Int(block.unsafe_ptr())
    for i in range(len(request.alphas)):  # driver-loop: over the alpha grid (serial by nature: see the banner)
        for j in range(words):  # small-loop(the T d + T + 4 result words of one fit)
            fit[unsafe_offset=j] = Float32(0)
        var one: List[Float64] = [request.alphas[i]]
        _xl_ridge_run(request.entry, fold.x_train, fold.n_train, d, fold.y_train, request.weighted,
                      request.fit_intercept, one, fold.fit, RIDGE_LOO_NONE, t_n)
        if xl_ridge_singular(fold.fit, d, 1, t_n):
            return i
        xl_run_block(block_at, fold.fit, fold.fit + 4 * t_n * d, t_n, d)
        var total = Float64(0.0)
        for t in range(t_n):  # driver-loop: over the targets (each one prediction and one R^2 on the device)
            _I32P(unsafe_from_address=fold.status)[unsafe_offset=0] = Int32(0)
            var addresses: List[Int] = [fold.x_test, block_at + 4 * t * (d + 1), fold.sides[t].response()]
            var ints: List[Int] = [fold.n_test, d, 1, LINK_IDENTITY, fold.status]
            _ = native_descriptor_call(request.entry, XL_OP_DECISION, addresses, ints, List[Float64]())
            xl_run_status_refuse(fold.status, est)
            total += xl_r2_side_run(request.r2, request.helpers, fold.sides[t], i == 0)
        table[unsafe_offset=i * request.k + fold.column] = total / Float64(t_n)
    _ = len(block)  # read through its address above
    return -1


def _xl_ridge_cv_fold_scored_run(request: XlRidgeCvRequest, fold: XlRidgeFoldRequest, est: String,
                                 mut notices: List[Float64]) raises -> Int:
    """`xl_ridge_cv_fold_run` with a `scoring` (lane w708a; GridSearchCV over Ridge with that scorer), T >= 1 targets:
    per alpha ONE fit, ONE prediction of the test rows (n_test x T) and one run of the scorer's metric over them, the
    test rows' weights with it when the fit is weighted. `fold.y_train` holds n_train x T words (then the weights),
    `fold.sides` one side of n_test x T targets and predictions, `fold.fit` `xl_ridge_out(d, 1, T)` words. Returns as
    that function."""
    var d = request.d
    var t_n = request.targets
    var words = xl_ridge_out(d, 1, t_n)
    var fit = _F32P(unsafe_from_address=fold.fit)
    var table = _F64P(unsafe_from_address=request.scores)
    if request.weighted:
        # the weight admission's all-zero refusal, once for the split's rows
        var w_train = fold.y_train + 4 * fold.n_train * t_n
        admitted_weights_run(w_train, w_train, fold.n_train, False)
    var block = List[Float32](length=t_n * (d + 1), fill=0.0)
    var block_at = Int(block.unsafe_ptr())
    for i in range(len(request.alphas)):  # driver-loop: over the alpha grid (serial by nature: see the banner)
        for j in range(words):  # small-loop(the T d + T + 4 result words of one fit)
            fit[unsafe_offset=j] = Float32(0)
        var one: List[Float64] = [request.alphas[i]]
        _xl_ridge_run(request.entry, fold.x_train, fold.n_train, d, fold.y_train, request.weighted,
                      request.fit_intercept, one, fold.fit, RIDGE_LOO_NONE, t_n)
        if xl_ridge_singular(fold.fit, d, 1, t_n):
            return i
        xl_run_block(block_at, fold.fit, fold.fit + 4 * t_n * d, t_n, d)
        _I32P(unsafe_from_address=fold.status)[unsafe_offset=0] = Int32(0)
        var addresses: List[Int] = [fold.x_test, block_at, fold.sides[0].response()]
        var ints: List[Int] = [fold.n_test, d, t_n, LINK_IDENTITY, fold.status]
        _ = native_descriptor_call(request.entry, XL_OP_DECISION, addresses, ints, List[Float64]())
        xl_run_status_refuse(fold.status, est)
        table[unsafe_offset=i * request.k + fold.column] = request.scorer[0].split_score(fold.sides[0], fold.column, i, notices)
    _ = len(block)  # read through its address above
    return -1


#: `XlRidgeSplitsOut.stop_kind`: every split ran; a split with no train or
#: no test rows (refused before it runs); a split whose fit did not factor.
comptime XL_RIDGE_SPLITS_DONE = 0
comptime XL_RIDGE_SPLITS_EMPTY = 1
comptime XL_RIDGE_SPLITS_SINGULAR = 2
comptime XL_RIDGE_SPLITS_ERROR = 3


struct XlRidgeSplitsOut(Movable):
    """What the split path's RUN tells PACK: per split reached, whether it had
    fewer than two test rows (its R^2 undefined: not run, scikit-learn's
    warning is PACK's), and where it stopped (`stop`, -1: none) and why
    (XL_RIDGE_SPLITS_*; XL_RIDGE_SPLITS_ERROR: a gather or the fold's RUN
    raised `error`, which PACK raises after the earlier splits' warnings, as
    the door's split loop did). The splits after `stop` did not run, as the
    door's split loop raised there."""
    var undefined: List[Bool]
    var stop: Int
    var stop_kind: Int
    var error: String
    #: the notices of a `scoring`'s metric, in split order (lane w708a); empty for the default R^2
    var notices: List[Float64]

    def __init__(out self):
        self.notices = List[Float64]()
        self.undefined = List[Bool]()
        self.stop = -1
        self.stop_kind = XL_RIDGE_SPLITS_DONE
        self.error = String()


def xl_ridge_cv_splits_run(request: XlRidgeCvRequest, splits: XlSplitWords, fit: Int, status: Int,
                           est: String) raises -> XlRidgeSplitsOut:
    """RidgeCV's split path over every cv split, in split order (the door's
    loop of `xl_ridge_cv_fold_unpack` + `xl_ridge_cv_fold_run`, lane
    mf-split4b): a split's empty side stops it; a split with fewer than two
    test rows is marked and skipped; otherwise its rows are gathered (X and
    the targets of the training rows, the training weights behind the
    targets when weighted; X, the targets and the weights of the test rows:
    the typed `gather_rows_bytes` of the base helper table, the bytes the
    door's gathers wrote) and its alpha grid runs (`xl_ridge_cv_fold_run`);
    a fit that does not factor stops it. `fit` and `status`: the boundary's
    scratch words every split shares. No Python."""
    var out = XlRidgeSplitsOut()
    for s in range(request.k):  # driver-loop: over the cv splits (serial by nature: see the banner)
        var n_tr = splits.train_sizes[s]
        var n_te = splits.test_sizes[s]
        if n_tr == 0 or n_te == 0:
            out.stop = s
            out.stop_kind = XL_RIDGE_SPLITS_EMPTY
            return out^
        if n_te < 2 and len(request.scorer) == 0:  # (a `scoring`'s metric says itself what one row gives)
            out.undefined.append(True)
            continue
        out.undefined.append(False)
        try:
            if _xl_ridge_split_run(request, splits, s, fit, status, est, out.notices):
                out.stop = s
                out.stop_kind = XL_RIDGE_SPLITS_SINGULAR
                return out^
        except problem:
            out.stop = s
            out.stop_kind = XL_RIDGE_SPLITS_ERROR
            out.error = String(problem)
            return out^
    return out^


def _xl_ridge_split_run(request: XlRidgeCvRequest, splits: XlSplitWords, s: Int, fit: Int, status: Int,
                        est: String, mut notices: List[Float64]) raises -> Bool:
    """One scored split of `xl_ridge_cv_splits_run`: its typed gathers and
    its alpha grid. True when a fit did not factor. With a `scoring` (lane
    w708a) the test targets are gathered as rows, n_test x T, and so are the
    predictions: the metric reads both row-major. The predictions are the
    scored sides' (lane w708c): on a GPU column they never come home."""
    var n = request.n
    var d = request.d
    var weighted = request.weighted
    var scored = len(request.scorer) > 0
    var n_tr = splits.train_sizes[s]
    var n_te = splits.test_sizes[s]
    var tr = splits.train[s]
    var te = splits.test[s]
    var on_device = request.x < 0
    var x_train = List[Float32](length=n_tr * d if (n_tr * d > 0 and not on_device) else 1, fill=0.0)
    # T targets (lane w708): the training rows T words wide, the test targets one column after another (the target
    # columns `request.columns`), one gather a target; one target: y itself
    var t_n = request.targets
    var y_train = List[Float32](length=(t_n + 1) * n_tr if weighted else t_n * n_tr, fill=0.0)
    var x_test = List[Float32](length=n_te * d if (n_te * d > 0 and not on_device) else 1, fill=0.0)
    var y_test = List[Float32](length=t_n * n_te, fill=0.0)
    var w_test = List[Float32](length=n_te if weighted else 1, fill=0.0)
    var x_train_at = Int(x_train.unsafe_ptr())
    var x_test_at = Int(x_test.unsafe_ptr())
    var train_slot = -1
    var test_slot = -1
    if on_device:
        # THE FOLD X WORD (lane vdf-scope-linear3): the split's rows of the
        # fold slot taken ON THE DEVICE (the x_prep store's take, the same
        # bytes in the same order as the gather); the fit and the decision
        # entries read the new slots through `fold_x_fill`.
        train_slot = _xl_split_take(request, tr, n_tr)
        try:
            test_slot = _xl_split_take(request, te, n_te)
        except problem:
            _xl_split_free(request, train_slot)
            raise problem^
        x_train_at = fold_x_word(train_slot)
        x_test_at = fold_x_word(test_slot)
    else:
        base_gather_rows_bytes(request.helpers, request.x, x_train_at, tr, n, n_tr, 4 * d)
        base_gather_rows_bytes(request.helpers, request.x, x_test_at, te, n, n_te, 4 * d)
    base_gather_rows_bytes(request.helpers, request.y, Int(y_train.unsafe_ptr()), tr, n, n_tr, 4 * t_n)
    if scored:
        base_gather_rows_bytes(request.helpers, request.y, Int(y_test.unsafe_ptr()), te, n, n_te, 4 * t_n)
    else:
        var y_columns = request.y if t_n == 1 else request.columns
        for t in range(t_n):  # driver-loop: over the targets (one gather each)
            base_gather_rows_bytes(request.helpers, y_columns + 4 * t * n, Int(y_test.unsafe_ptr()) + 4 * t * n_te, te,
                                   n, n_te, 4)
    var w_test_at = 0
    if weighted:
        var weights = request.y + 4 * t_n * n
        base_gather_rows_bytes(request.helpers, weights, Int(y_train.unsafe_ptr()) + 4 * t_n * n_tr, tr, n, n_tr, 4)
        base_gather_rows_bytes(request.helpers, weights, Int(w_test.unsafe_ptr()), te, n, n_te, 4)
        w_test_at = Int(w_test.unsafe_ptr())
    var fold = XlRidgeFoldRequest(x_train_at, n_tr, Int(y_train.unsafe_ptr()), x_test_at, n_te, fit, status, s)
    var width = t_n if scored else 1  # the targets one score reads together
    for t in range(1 if scored else t_n):  # driver-loop: over the sides scored apart (one, or one a target)
        fold.sides.append(XlScoredSide(request.route, Int(y_test.unsafe_ptr()) + 4 * t * n_te, width, True, w_test_at,
                                       n_te, width))
    var singular = -1
    var failure = String("")
    try:
        for t in range(len(fold.sides)):  # driver-loop: over the split's sides (their words, once a split)
            fold.sides[t].open()
        if scored:
            singular = _xl_ridge_cv_fold_scored_run(request, fold, est, notices)
        else:
            singular = (xl_ridge_cv_fold_run(request, fold, est) if t_n == 1
                        else _xl_ridge_cv_fold_targets_run(request, fold, est))
    except problem:
        failure = String(problem)
    # the entries synchronized their streams before they returned
    for t in range(len(fold.sides)):  # driver-loop: over the split's sides (their slots freed on every path)
        var freed = fold.sides[t].close()
        if freed.byte_length() > 0 and failure.byte_length() == 0:
            failure = "RuntimeError: RidgeCV: a split's predictions were not freed: " + freed
    try:
        _xl_split_free(request, train_slot)
        _xl_split_free(request, test_slot)
    except free_problem:
        if failure.byte_length() == 0:
            failure = "RuntimeError: RidgeCV: a split's device rows were not freed: " + String(free_problem)
    if failure.byte_length() > 0:
        raise Error(failure)
    # the gathered rows are read through the fold's RUN above
    _ = len(x_train)
    _ = len(y_train)
    _ = len(x_test)
    _ = len(y_test)
    _ = len(w_test)
    return singular >= 0


def _xl_split_take(request: XlRidgeCvRequest, rows: Int, count: Int) raises -> Int:
    """Rows `rows` (int64, `count` of them) of the fold slot `request.x`
    names, d words a row, taken on the device into a fresh slot of
    `request.fold_store` (its id; `take_rows` waited for the store's context)."""
    var source: List[Int] = [rows]
    var counts: List[Int] = [fold_x_slot(request.x), request.d, count]
    return xp_transport_call(request.fold_store, XP_DEV_TAKE_ROWS, source, counts)


def _xl_split_free(request: XlRidgeCvRequest, slot: Int) raises:
    """Free a slot `_xl_split_take` returned (no-op for -1)."""
    if slot >= 0:
        var ids: List[Int] = [slot]
        _ = xp_transport_call(request.fold_store, XP_DEV_FREE, List[Int](), ids)


def xl_ridge_cv_choose_run(request: XlRidgeCvRequest, undefined: Bool) raises -> Int:
    """The split path's choice and refit: each alpha's mean score over the
    splits (`row_means_f64`: fsum / k) into `request.means`, the first best
    (`reduce_stat` argmax), then the fit of all rows at that alpha into
    `request.dst`. `undefined` (a split with fewer than two test rows):
    every mean is NaN and the first alpha wins. Returns its index."""
    var grid = len(request.alphas)
    var best = 0
    if len(request.scorer) > 0:
        # a `scoring` (lane w708a): a split's score may be NaN on its own, which GridSearchCV ranks last
        if grid > 0 and request.k > 0:
            if base_row_means_f64(request.helpers, request.scores, grid, request.k, request.means) != 0:
                raise Error("-inf + inf in fsum")
        var means = List[Float64](length=grid, fill=0.0)
        if grid > 0:
            unsafe_memcpy(dest=means.unsafe_ptr(), src=_F64P(unsafe_from_address=request.means), count=grid)
        best = ridge_best_mean(means)
    elif not undefined:
        if grid > 0 and request.k > 0:
            if base_row_means_f64(request.helpers, request.scores, grid, request.k, request.means) != 0:
                raise Error("-inf + inf in fsum")
        best = base_reduce_stat_int(request.helpers, request.means, 1, grid, 3)
    var one: List[Float64] = [request.alphas[best]]
    _xl_ridge_run(request.entry, request.x, request.n, request.d, request.y, request.weighted,
                  request.fit_intercept, one, request.dst, RIDGE_LOO_NONE, request.targets)
    return best
