# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The LINEAR_EXT family as MEMBERS (core/member_abi.mojo; lane w550-a4, 2026-12-20): scikit-learn 1.9.1's
OrthogonalMatchingPursuit (kind 0), OrthogonalMatchingPursuitCV (1), MultiTaskElasticNet (2), MultiTaskLasso (3),
MultiTaskElasticNetCV (4), MultiTaskLassoCV (5), RANSACRegressor (6) and TheilSenRegressor (7), on the column the
route names.

One entry, `linext_member_v1[DEVICE]`, routed by the C library (x_linear/member_route_rows_linext.mojo): DEVICE False
runs the host column (x_linear/linext_host.mojo), True the device column (x_linear/linext_device.mojo) on the family's
process context; the fits are written once over the column (x_linear/linext_run.mojo). No Python.

MEMBER_OP_NEW parameters: the kind's words (x_linear/linext_words.mojo), the CV forms' list tails after them (an
l1_ratio list, then an alpha list, each as the schema packs a list: its count at its word and the float64 values
appended, or a negative count and one address word of lent float64 values).

Views: X dense host float32 n x d; y dense host float32 n x T (T = 1 for a vector; the multi-task kinds, OMP and RANSAC
take several targets, OMP CV and Theil-Sen one); sample weights (MultiTaskElasticNet / MultiTaskLasso and their CV
forms, RANSACRegressor) dense host float32 n x 1. MEMBER_SPLITS_GIVEN (the CV forms given a splitter or explicit
folds): `column_index` holds the core's int64 split rows (train address, train count, test address, test count).

FIT option word 0 (MEMBER_FIT_OPTIONS; MultiTaskElasticNet / MultiTaskLasso only, lane w659): warm_start. A fitted
state's coef_ starts the multi-task sweep (`mt_fit_on`'s start); an unfitted one starts from zero; a fitted state of
another (targets, features) shape is refused before anything changes.

The operations: FIT, PREDICT (X @ coef_.T + intercept_, n x T float32), OUTPUTS, EXPORT, IMPORT, CAPABILITIES, FREE.
score is the core's R^2 of predict (the schema's "r2_weighted"), as scikit-learn's RegressorMixin.score.

Fitted-state blocks (EXPORT / IMPORT), by index: 0 `MEMBER_BLOCK_COEF` float32 T x d; 1 `MEMBER_BLOCK_INTERCEPT`
float32 1 x T; 2 `MEMBER_BLOCK_SCALARS` float64 (the kind's, x_linear/linext_words.mojo); 3 `LX_BLOCK_ALPHAS` float32
L x G (CV forms); 4 `LX_BLOCK_MSE_PATH` float32 (L G) x F (multi-task CV forms); 5 `LX_BLOCK_INLIERS` float32 1 x n
(RANSAC); 6 `LX_BLOCK_N_ITER` float32 1 x T (OMP). An import needs the first three; the others are training records.

The fitted state is OWNED here, in a process-wide store of fixed chunks (core/member_store.mojo). Serial by nature
here: the store's bookkeeping; the fits and predictions are the column's."""
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_COEF, MEMBER_CAN_MULTI_OUTPUT,
    MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_GIL_FREE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_SPLITS_GIVEN, MEMBER_DEVICE_X_PREDICT,
    member_call_from_spans, member_unsupported,
)
from core.member_device_io import MemberHanded, member_handoff_route
from core.member_history import history_asked  # lane w659: the FIT option word read (warm_start)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from checks.numerics import identical_mul64
from x_linear.linext_words import (
    LX_KIND_OMP, LX_KIND_OMP_CV, LX_KIND_MTEN, LX_KIND_MTLASSO, LX_KIND_MTEN_CV, LX_KIND_MTLASSO_CV, LX_KIND_RANSAC,
    LX_KIND_THEILSEN, LX_KINDS, LX_MTCV_WORDS, LX_BLOCK_ALPHAS, LX_BLOCK_MSE_PATH, LX_BLOCK_INLIERS, LX_BLOCK_N_ITER,
    LX_FAMILY_BLOCKS, lx_estimator_name, lx_param_words,
)
from x_linear.linext_column import LxColumn
from x_linear.linext_host import LxHost
from x_linear.linext_device import LxDevice
from x_linear.linext_run import (
    LxFitted, lx_roles_kfold, lx_roles_splits, omp_fit_on, omp_cv_on, mt_fit_on, mt_cv_on, ransac_on, theilsen_on,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
#: the export blocks by index: COEF, INTERCEPT, SCALARS, then the family's
comptime _BLOCKS = 3 + LX_FAMILY_BLOCKS


struct LxMemberSlot(Copyable, Movable, Defaultable):
    var words: List[Float64]
    var ratios: List[Float64]
    var alphas: List[Float64]
    var fitted: Bool
    var features: Int
    var targets: Int
    var coef: List[Float32]
    var intercept: List[Float32]
    var scalars: List[Float64]
    var first: List[Float32]
    var second: List[Float32]

    def __init__(out self):
        self.words = List[Float64]()
        self.ratios = List[Float64]()
        self.alphas = List[Float64]()
        self.fitted = False
        self.features = 0
        self.targets = 0
        self.coef = List[Float32]()
        self.intercept = List[Float32]()
        self.scalars = List[Float64]()
        self.first = List[Float32]()
        self.second = List[Float32]()

    def kind(self) -> Int:
        return Int(self.words[0])

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.targets = 0
        self.coef = List[Float32]()
        self.intercept = List[Float32]()
        self.scalars = List[Float64]()
        self.first = List[Float32]()
        self.second = List[Float32]()


comptime _STORE = MemberStore[LxMemberSlot, "MojolearnLinExtMemberStoreV1", 1, "LINEAR_EXT", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[LxMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _not_fitted(estimator: String) raises:
    raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate "
        + "arguments before using this estimator.")


def _weighted(kind: Int) -> Bool:
    """The kinds whose fit takes sample_weight (scikit-learn 1.9.1)."""
    return (kind == LX_KIND_MTEN or kind == LX_KIND_MTLASSO or kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV
            or kind == LX_KIND_RANSAC)


def _one_target(kind: Int) -> Bool:
    """The kinds whose y is one target (scikit-learn's check_X_y without multi_output)."""
    return kind == LX_KIND_OMP_CV or kind == LX_KIND_THEILSEN


# ---------------------------------------------------------------- NEW: the words and the CV forms' tails


def _tail(source: _F64P, count_word: Float64, mut cursor: Int, total: Int, mut values: List[Float64]) raises:
    """One packed list: count >= 0 values at the cursor (then the cursor moves past them), or -count lent float64
    values at the address word at the cursor (one word)."""
    if count_word >= 0.0:
        var count = Int(count_word)
        if cursor + count > total:
            raise Error("member ABI: a LinearExt member's list words end early")
        for k in range(count):  # small-loop(one parameter list, once per construction)
            values.append(source[cursor + k])
        cursor += count
        return
    var count = Int(-count_word)
    if cursor + 1 > total:
        raise Error("member ABI: a LinearExt member's lent list word is missing")
    var lent = _F64P(unsafe_from_address=Int(source[cursor]))
    for k in range(count):  # small-loop(one parameter list, once per construction)
        values.append(lent[k])
    cursor += 1


def _new(call: _Call) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("member ABI: a LinearExt member takes its kind's parameter words")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[0])
    if Float64(kind) != source[0] or kind < 0 or kind >= LX_KINDS:
        raise Error("member ABI: LinearExt member kind " + String(source[0]) + " is not published")
    var fixed = lx_param_words(kind)
    var total = call[].param_count
    if total < fixed:
        raise Error("member ABI: a " + lx_estimator_name(kind) + " member takes " + String(fixed)
            + " parameter words")
    var state = LxMemberSlot()
    state.words = List[Float64](length=fixed, fill=0.0)
    for k in range(fixed):  # small-loop(the kind's parameter words)
        state.words[k] = source[k]
    if kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV:
        var cursor = LX_MTCV_WORDS
        if source[7] == -1.0:
            _tail(source, source[6], cursor, total, state.ratios)
        else:
            state.ratios.append(source[7])
        if source[9] != 0.0:
            _tail(source, source[8], cursor, total, state.alphas)
            # scikit-learn: np.sort(alphas)[::-1] (descending; the user's few alphas, once per construction)
            for a in range(1, len(state.alphas)):  # small-loop(the caller's alphas)
                var v = state.alphas[a]
                var b = a - 1
                while b >= 0 and state.alphas[b] < v:
                    state.alphas[b + 1] = state.alphas[b]
                    b -= 1
                state.alphas[b + 1] = v
        var name = lx_estimator_name(kind)
        if len(state.ratios) < 1:
            raise Error("ValueError: " + name + ": l1_ratio must hold at least one value")
        for r in range(len(state.ratios)):  # small-loop(the l1_ratio grid)
            var v = state.ratios[r]
            if not (v >= 0.0 and v <= 1.0):
                raise Error("ValueError: The 'l1_ratio' parameter of " + name
                    + " must be a float in the range [0.0, 1.0] or an array-like. Got " + String(v) + " instead.")
            if v == 0.0 and source[9] == 0.0:
                # scikit-learn's _alpha_grid: alpha_max divides by l1_ratio
                raise Error("ValueError: Automatic alpha grid generation is not supported for l1_ratio=0. Please "
                    + "supply a grid by providing your estimator with the appropriate `alphas=` argument.")
        if source[9] == 0.0 and source[8] < 1.0:
            raise Error("ValueError: The 'alphas' parameter of " + name
                + " must be an int in the range [1, inf) or an array-like. Got " + String(Int(source[8]))
                + " instead.")
        if source[9] != 0.0 and len(state.alphas) < 1:
            raise Error("ValueError: " + name + ": alphas must hold at least one value")
    call[].state = _STORE.mint(state^)


# ---------------------------------------------------------------- FIT


def _dense(m: MemberMatrix, what: String, estimator: String) raises:
    if not m.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host float32 view")


def _folds_of(call: _Call, word: Float64, n: Int, estimator: String, mut folds: Int) raises -> List[Float32]:
    """The CV forms' split roles: MEMBER_SPLITS_GIVEN's index lists (a splitter or explicit folds), else KFold's
    contiguous folds of the cv word (None: 5), refused as scikit-learn's KFold refuses them."""
    if (call[].flags & MEMBER_SPLITS_GIVEN) != 0:
        var given = call[].column_index
        if given.dtype != MEMBER_I64 or given.cols != 4 or given.rows == 0:
            raise Error("member ABI: MEMBER_SPLITS_GIVEN needs int64 split rows of four words")
        var at = _I64P(unsafe_from_address=given.data)
        var train = List[List[Int]]()
        var test = List[List[Int]]()
        for s in range(given.rows):  # driver-loop: over the cv splits (their index lists, once)
            var tr = List[Int]()
            var te = List[Int]()
            var ta = _I64P(unsafe_from_address=Int(at[4 * s]))
            for k in range(Int(at[4 * s + 1])):  # the split's training indices (plan words)
                tr.append(Int(ta[k]))
            var sa = _I64P(unsafe_from_address=Int(at[4 * s + 2]))
            for k in range(Int(at[4 * s + 3])):  # the split's test indices (plan words)
                te.append(Int(sa[k]))
            train.append(tr^)
            test.append(te^)
        folds = given.rows
        return lx_roles_splits(n, train, test)
    if word < 0.0:
        raise Error("TypeError: mojolearn " + estimator + ": a cv splitter reaches the fit as its splits; this call "
            + "gave none (construct the estimator with the splitter through the library)")
    folds = Int(word)
    if folds < 2:
        raise Error("ValueError: k-fold cross-validation requires at least one train/test split by setting "
            + "n_splits=2 or more, got n_splits=" + String(folds) + ".")
    if folds > n:
        raise Error("ValueError: Cannot have number of splits n_splits=" + String(folds) + " greater than the number "
            + "of samples: n_samples=" + String(n) + ".")
    return lx_roles_kfold(n, folds)


#: warm_start of MultiTaskElasticNet / MultiTaskLasso (lane w659): the FIT option word 0 (core/schema/multitask.json
#: "pack": {"fit_option": 0}), read by core/member_history.mojo `history_asked` (the one FIT option word reader); no
#: other kind of this family sends fit option words
comptime _FIT_OPTION_WARM = 0


def _run[C: LxColumn](mut col: C, slot: _Slot, call: _Call, n: Int, d: Int, tn: Int) raises -> LxFitted:
    var kind = slot[].kind()
    var w = slot[].words.copy()
    var estimator = lx_estimator_name(kind)
    if kind == LX_KIND_OMP:
        var tol_given = w[2] != 0.0
        var nnz = Int(w[1])
        if tol_given:
            if w[3] < 0.0:
                raise Error("ValueError: Epsilon cannot be negative")
            nnz = -1
        elif nnz < 0:
            nnz = max(Int(identical_mul64(0.1, Float64(d))), 1)  # scikit-learn: max(int(0.1 * n_features), 1)
        if not tol_given and nnz > d:
            raise Error("ValueError: The number of atoms cannot be more than the number of features")
        var fit = omp_fit_on(col, n, d, tn, w[4] != 0.0, nnz, w[3] if tol_given else -1.0, 0)
        fit.scalars = [Float64(nnz), Float64(tn), 0.0]
        return fit^
    if kind == LX_KIND_OMP_CV:
        if d < 2:
            raise Error("ValueError: Found array with " + String(d) + " feature(s) (shape=(" + String(n) + ", "
                + String(d) + ")) while a minimum of 2 is required by OrthogonalMatchingPursuitCV.")
        var steps = Int(w[2])
        if steps < 0:
            steps = min(max(Int(identical_mul64(0.1, Float64(d))), 5), d)  # scikit-learn's max_iter None
        if steps == 0:
            # scikit-learn: orthogonal_mp(n_nonzero_coefs=max_iter) of each fold refuses no atom
            raise Error("ValueError: The number of atoms must be positive")
        if steps > d:
            raise Error("ValueError: The number of atoms cannot be more than the number of features")
        var folds = 0
        var roles = _folds_of(call, w[3], n, estimator, folds)
        return omp_cv_on(col, n, d, w[1] != 0.0, folds, roles, steps)
    if kind == LX_KIND_MTEN or kind == LX_KIND_MTLASSO:
        # warm_start (lane w659; scikit-learn 1.9.1 MultiTaskElasticNet.fit keeps self.coef_ as the start when it has
        # one): the FIT option word 0, read once per fit. A fitted state's coef_ starts the sweep (the state is
        # cleared only after the fit, so its own words are read); an unfitted state starts from zero; a fitted state
        # of another shape is refused before anything changes (scikit-learn's sweep reads the old W at the new shape,
        # unchecked).
        var start = List[Float32]()
        if history_asked(call, _FIT_OPTION_WARM) and slot[].fitted:
            if slot[].features != d or slot[].targets != tn:
                raise Error("ValueError: " + estimator + " warm_start=True: the fitted coef_ has shape ("
                    + String(slot[].targets) + ", " + String(slot[].features) + ") but X and y give ("
                    + String(tn) + ", " + String(d) + "); fit with warm_start=False to start from zero")
            start = slot[].coef.copy()
        # lane w689: words 6 / 7, selection='random' and its seed, read once per fit
        return mt_fit_on(col, n, d, tn, w[3] != 0.0, w[1], w[2], Int(w[4]), w[5], start, w[6] != 0.0, Int(w[7]))
    if kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV:
        var folds = 0
        var roles = _folds_of(call, w[5], n, estimator, folds)
        var explicit = w[9] != 0.0
        var a_n = len(slot[].alphas) if explicit else Int(w[8])
        # lane w689: words 10 / 11, selection='random' and its seed, read once per fit
        return mt_cv_on(col, n, d, tn, w[1] != 0.0, slot[].ratios, slot[].alphas, a_n, explicit, w[3], folds, roles,
                        Int(w[2]), w[4], w[10] != 0.0, Int(w[11]))
    if kind == LX_KIND_RANSAC:
        var m: Int
        if w[1] == 0.0:
            m = d + 1  # scikit-learn: X.shape[1] + 1 for the default (linear) estimator
        elif w[1] == 1.0:
            var v = identical_mul64(w[2], Float64(n))  # the pinned product: it decides the subset size
            m = Int(v)
            if Float64(m) < v:
                m += 1  # np.ceil(min_samples * X.shape[0])
        else:
            m = Int(w[2])
        if m > n:
            raise Error("ValueError: `min_samples` may not be larger than number of samples: n_samples = "
                + String(n) + ".")
        var max_trials = w[5]  # an int or inf (scikit-learn's Options(Real, {np.inf}))
        if max_trials < 1.0:
            raise Error("ValueError: RANSAC could not find a valid consensus set. All `max_trials` iterations were "
                + "skipped because each randomly chosen sub-sample failed the passing criteria. See estimator "
                + "attributes for diagnostics (n_skips*).")
        var fit = ransac_on(col, n, d, tn, w[12] != 0.0, m, w[3] != 0.0, w[4], w[10] == 1.0, max_trials, w[6], w[7],
                            w[8], w[9], UInt64(Int(w[11])))
        fit.scalars.append(Float64(tn))
        fit.scalars.append(0.0)
        return fit^
    # Theil-Sen (scikit-learn's _check_subparams)
    var intercept = w[1] != 0.0
    var n_dim = d + 1 if intercept else d
    var m = n_dim
    if w[3] != 0.0:
        m = Int(w[4])
        if m > n:
            raise Error("ValueError: Invalid parameter since n_subsamples > n_samples (" + String(m) + " > "
                + String(n) + ").")
        if n >= d:
            if n_dim > m:
                var plus = String("+1") if intercept else String("")
                raise Error("ValueError: Invalid parameter since n_features" + plus + " > n_subsamples ("
                    + String(n_dim) + " > " + String(m) + ").")
        elif m != n:
            raise Error("ValueError: Invalid parameter since n_subsamples != n_samples (" + String(m) + " != "
                + String(n) + ") while n_samples < n_features.")
    else:
        m = min(n_dim, n)
    var max_sub = Int(w[2])
    if max_sub < 1:
        max_sub = 1
    return theilsen_on(col, n, d, intercept, m, max_sub, Int(w[5]), w[6], UInt64(Int(w[7])))


def _fit[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = lx_estimator_name(kind)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].row_index.rows > 0:
        raise Error("member ABI: a " + estimator + " member takes no row index (the caller gathers the rows)")
    var x = call[].x
    _dense(x, "X", estimator)
    var y = call[].y
    if not y.given() or y.rows != x.rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(x.rows)
            + ", " + String(y.rows) + "]")
    _dense(y, "y", estimator)
    var n = x.rows
    var d = x.cols
    var tn = max(1, y.cols)
    if _one_target(kind) and tn > 1:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(n) + ", " + String(tn)
            + ") instead.")
    if n < 1 or d < 1:
        raise Error("ValueError: Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", "
            + String(d) + ")) while a minimum of 1 is required by " + estimator + ".")
    var sw = 0
    if call[].weights.rows > 0:
        if not _weighted(kind):
            raise Error("TypeError: " + estimator + ".fit() got an unexpected keyword argument 'sample_weight'")
        _dense(call[].weights, "sample_weight", estimator)
        if call[].weights.rows != n:
            raise Error("ValueError: sample_weight.shape == (" + String(call[].weights.rows) + ",), expected ("
                + String(n) + ",)!")
        sw = call[].weights.data
    var fit: LxFitted
    comptime if DEVICE:
        var col = LxDevice(x.data, y.data, sw, n, d, tn)
        fit = _run(col, slot, call, n, d, tn)
    else:
        var col = LxHost(x.data, y.data, sw, n, tn)
        fit = _run(col, slot, call, n, d, tn)
    slot[].clear()
    slot[].features = d
    slot[].targets = tn
    swap(slot[].coef, fit.coef)
    swap(slot[].intercept, fit.intercept)
    swap(slot[].scalars, fit.scalars)
    swap(slot[].first, fit.first)
    swap(slot[].second, fit.second)
    slot[].fitted = True


# ---------------------------------------------------------------- PREDICT


def _predict[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    var estimator = lx_estimator_name(slot[].kind())
    if not slot[].fitted:
        _not_fitted(estimator)
    var x = call[].x
    _dense(x, "X", estimator)
    var d = slot[].features
    var tn = slot[].targets
    if x.cols != d:
        raise Error("ValueError: X has " + String(x.cols) + " features, but " + estimator + " is expecting "
            + String(d) + " features as input.")
    var dst = call[].dst
    if (not dst.given() or dst.home != 0 or dst.stride != dst.cols or dst.offset != 0 or dst.rows != x.rows
            or dst.cols != tn or dst.dtype != MEMBER_F32):
        raise Error("ValueError: the " + estimator + " predict buffer is a dense host float32 view of "
            + String(x.rows) + " x " + String(tn))
    var n = x.rows
    if n == 0:
        return
    var words: List[Float32] = slot[].coef.copy()
    for t in range(tn):  # small-loop(the targets' intercepts, once per call)
        words.append(slot[].intercept[t])
    comptime if DEVICE:
        var col = LxDevice(x.data, 0, 0, n, d, tn)
        col.begin(len(words), 1)
        col.put(0, words)
        col.predict(d, tn, 0, tn * d, dst.data)
    else:
        var col = LxHost(x.data, 0, 0, n, tn)
        col.begin(len(words), 1)
        col.put(0, words)
        col.predict(d, tn, 0, tn * d, dst.data)


# ---------------------------------------------------------------- EXPORT / IMPORT / OUTPUTS


def _view(words: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    if len(words) == 0 or rows * cols == 0:
        return MemberMatrix(0, 0, 0)
    return MemberMatrix(Int(words.unsafe_ptr()), rows, cols)


def _export(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = lx_estimator_name(kind)
    if not slot[].fitted:
        raise Error("NotFittedError: this " + estimator + " member is not fitted yet")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("member ABI: a " + estimator + " member has no fitted block index " + String(block))
        if block == 0:
            block = MEMBER_BLOCK_COEF
        elif block == 1:
            block = MEMBER_BLOCK_INTERCEPT
        elif block == 2:
            block = MEMBER_BLOCK_SCALARS
        else:
            block = LX_BLOCK_ALPHAS + (block - 3)
    var d = slot[].features
    var tn = slot[].targets
    if block == MEMBER_BLOCK_COEF:
        call[].dst = _view(slot[].coef, tn, d)
    elif block == MEMBER_BLOCK_INTERCEPT:
        call[].dst = _view(slot[].intercept, 1, tn)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == LX_BLOCK_ALPHAS:
        var cv = kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV
        var lr = Int(slot[].scalars[4]) if cv and len(slot[].scalars) > 6 else 1
        call[].dst = _view(slot[].first, lr, len(slot[].first) // max(lr, 1)) if cv else MemberMatrix(0, 0, 0)
    elif block == LX_BLOCK_MSE_PATH:
        var cv = kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV
        var folds = Int(slot[].scalars[6]) if cv and len(slot[].scalars) > 6 else 1
        call[].dst = _view(slot[].second, len(slot[].second) // max(folds, 1), folds) if cv else MemberMatrix(0, 0, 0)
    elif block == LX_BLOCK_INLIERS:
        call[].dst = _view(slot[].first, 1, len(slot[].first)) if kind == LX_KIND_RANSAC else MemberMatrix(0, 0, 0)
    elif block == LX_BLOCK_N_ITER:
        call[].dst = _view(slot[].first, 1, len(slot[].first)) if kind == LX_KIND_OMP else MemberMatrix(0, 0, 0)
    else:
        raise Error("member ABI: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


def _copy_f32(addr: Int, count: Int) -> List[Float32]:
    var words = List[Float32](length=count, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=addr), count=count)
    return words^


def _import(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = lx_estimator_name(kind)
    var block = call[].block
    if slot[].fitted:
        slot[].clear()
    var x = call[].x
    var size = x.rows * x.cols
    if block == MEMBER_BLOCK_SCALARS:
        if not x.dense_host(MEMBER_F64):
            raise Error("member ABI: the " + estimator + " scalars block is host float64 words")
        slot[].scalars = List[Float64](length=size, fill=0.0)
        var given = _F64P(unsafe_from_address=x.data)
        for i in range(size):  # small-loop(the kind's few scalars)
            slot[].scalars[i] = given[i]
    elif block == MEMBER_BLOCK_COEF:
        if size > 0 and not x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        slot[].coef = _copy_f32(x.data, size)
        slot[].targets = x.rows
        slot[].features = x.cols
    elif block == MEMBER_BLOCK_INTERCEPT or (block >= LX_BLOCK_ALPHAS and block <= LX_BLOCK_N_ITER):
        if size > 0 and not x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        var words = _copy_f32(x.data, size)
        if block == MEMBER_BLOCK_INTERCEPT:
            slot[].intercept = words^
        elif block == LX_BLOCK_MSE_PATH:
            slot[].second = words^
        else:
            slot[].first = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("member ABI: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if (slot[].features < 1 or slot[].targets < 1 or len(slot[].coef) != slot[].features * slot[].targets
            or len(slot[].intercept) != slot[].targets or len(slot[].scalars) == 0):
        raise Error("member ABI: a fitted " + estimator + " state needs its coef (targets x features), intercept "
            + "(targets) and scalars blocks")
    slot[].fitted = True


def _outputs(call: _Call) raises:
    var asked = call[].flags
    var targets = max(1, call[].y.cols)
    var kind = LX_KIND_OMP
    if call[].state != 0:
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        kind = slot[].kind()
        if slot[].fitted:
            targets = slot[].targets
    if asked != MEMBER_OP_PREDICT:
        member_unsupported(lx_estimator_name(kind), asked)
    call[].out_cols = targets
    call[].out_dtype = MEMBER_F32


def _capabilities() -> Int:
    # MEMBER_GIL_FREE: no member operation touches CPython; the store has its lock, the runs reach only per-call words
    # and the family's process context (used under the device-work lock the caller takes)
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_COEF
            | MEMBER_CAN_MULTI_OUTPUT | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_GIL_FREE)


def _linext_member[DEVICE: Bool](operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        comptime if DEVICE:
            if member_handoff_route(call[].route):  # a prediction's X from a hand-off slot (lane w833; linext_device `begin`)
                return _capabilities() | MEMBER_DEVICE_X_PREDICT
        return _capabilities()
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit[DEVICE](slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict[DEVICE](slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(lx_estimator_name(slot[].kind()), operation)
    return 0


def linext_member_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the LINEAR_EXT family (schema `MEMBER_ABI`) on the column DEVICE names."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var handed = MemberHanded(_Call(unsafe_from_address=address), operation, "LINEAR_EXT")
        var word = 0
        try:
            word = _linext_member[DEVICE](operation, address)
        finally:
            handed.close(_Call(unsafe_from_address=address))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
