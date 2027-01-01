# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Covariance family as MEMBERS (core/member_abi.mojo; lane new-finance, 2026-12-06): scikit-learn's covariance
estimators EmpiricalCovariance (kind 0), ShrunkCovariance (1), LedoitWolf (2) and OAS (3), and since lane w734
GraphicalLasso (4) and GraphicalLassoCV (5) (`sklearn.covariance`; covariance/words.mojo COV_KIND_*). They differ in
FIT; score, mahalanobis, error_norm and get_precision are the one set below, as scikit-learn's classes inherit them
from EmpiricalCovariance.

One entry, `covariance_member_v2`, routed by the C library (core/member_route_rows_new_finance.mojo) on the x_prep
transport of its column, as the Discriminant members are (core/member_route_rows_fam2b.mojo:174-176, :194-196):
every operation is one x_prep program of covariance/run.mojo (the graphical lasso's fits: of covariance/glasso_run.mojo;
GraphicalLassoCV's several) run by `cls_borrowed_run` over the transport the
`DeviceRoute` names. No Python, no kernel of its own.

MEMBER_OP_NEW parameters (Float64 words, COV_PARAM_WORDS):
  [0] kind (COV_KIND_*)
  [1] store_precision 0 / 1
  [2] assume_centered 0 / 1
  [3] shrinkage (ShrunkCovariance; in [0, 1]: the schema's range; not read by the other kinds)
  [4] block_size (LedoitWolf; an int >= 1, the schema's range; accepted for scikit-learn's signature and not read:
      covariance/run.mojo module note)
The graphical lasso's (lane w734): [0] kind, [1] 1 (precision_ is always published), [2] assume_centered, [3] mode (0
'cd', 1 'lars'), [4] tol, [5] enet_tol, [6] max_iter, [7] eps, then
  GraphicalLasso (COV_GLASSO_WORDS)       [8] alpha, [9] covariance (0 None, 1 'precomputed')
  GraphicalLassoCV (COV_GLASSO_CV_WORDS)  [8] n_refinements, [9] cv (None: 5; an int: its folds; negative: a splitter,
                   whose splits the caller hands as MEMBER_SPLITS_GIVEN rows), [10] the grid's size, or the count of the
                   given alphas, [11] 1 when the alphas are given; then their tail (the values, or with a negative count
                   the address of lent float64 values)

Views: X dense row-major host float32, or a hand-off slot (finite: told from the answer on either column, `_x_refuse`); y
not read (scikit-learn's `fit(X, y=None)`); no sample weights. `call.row_index`, `call.scope` / `call.pin`: as the
Discriminant members (THE PIN RULE: the run writes `call.pin_kept`).

The operations:
  FIT              the estimator's fit: location_, covariance_, shrinkage_, and the precision (`pinvh`, always kept:
                   mahalanobis, score and get_precision read it; exported as precision_ only with store_precision)
  SCORE            score(X_test): the Gaussian log-likelihood of the test rows (scikit-learn `EmpiricalCovariance.score`)
                   into `call.value`;
                   with MEMBER_FAMILY_QUERY and call.block COV_QUERY_ERROR_NORM: error_norm(comp_cov, norm, scaling,
                   squared), X the d x d comp_cov, the options in `call.params` under MEMBER_FIT_OPTIONS (option 0
                   norm: 0 'frobenius', 1 'spectral'; 1 scaling 0 / 1; 2 squared 0 / 1; without the flag the
                   defaults 'frobenius', True, True)
  SCORE_SAMPLES    mahalanobis(X): the rows' squared Mahalanobis distances, n x 1 float32
  PREDICT          with MEMBER_FAMILY_QUERY and call.block COV_QUERY_PRECISION: get_precision(), no X, d x d float32
  OUTPUTS, EXPORT, IMPORT, CAPABILITIES, FREE

Fitted-state blocks (EXPORT / IMPORT), by index:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, shrinkage_]; the graphical lasso's go on [n_iter_, alpha_, the arrays
                           of cv_results_ (0: none), the alphas it holds]
  1 `COV_BLOCK_LOCATION`    float32 1 x d        location_
  2 `COV_BLOCK_COVARIANCE`  float32 d x d        covariance_
  3 `COV_BLOCK_PRECISION`   float32 d x d        precision_ (an empty view when store_precision is False: None)
  4 `COV_BLOCK_EIGENVALUES` float32 1 x d        the covariance's eigenvalues (the score's log-determinant); the graphical
                                                 lasso's: the precision's own
  5 `COV_BLOCK_PINV`        float32 d x d        the precision the queries read (always; the words of block 3)
  6 `COV_BLOCK_COSTS`       float32 sweeps x 2   costs_ (the graphical lasso only)
  7 `COV_BLOCK_SEARCH`      float64 (F + 3) x A  cv_results_: the alphas, each split's scores, their mean, their standard
                                                 deviation (the graphical lasso only; empty without a cross-validation)
By name only: `COV_BLOCK_SEARCH_ROW` + i, row i of block 7 as a vector (cv_results_' item i); MEMBER_BLOCK_NOTICES, the
last fit's warnings.

The fitted state is OWNED here, in a process-wide store of fixed chunks (the Discriminant member's store). Serial by
nature here: the store's bookkeeping; the programs are the family's and run on the route's device.
"""
from std.memory import unsafe_memcpy
from naive_bayes.nb_route_rows import (  # lane untangle3: the kernel leaf (O7), not the NaiveBayes member
    NB_ROUTE_RANGES, NB_ROUTE_DEV_STORE, _Rows, _rows, _x_source, _copy_out, _run_plan, _route_gathers, nb_wide_index,
)
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_SCORE, MEMBER_CAN_SCORE_SAMPLES, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_GIL_FREE, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_finite, member_word_view
from core.member_handed_dst import MemberHandedDst  # lane w1144: mahalanobis' answer in a slot
from core.host_finite_scan import host_all_finite_f32  # an answer's finite test, and a refused X's
from core.pinned_scalar import pk_finite
from std.math import inf
from core.member_admit_words import member_value_error_finite
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from covariance.words import (
    COV_KIND_EMPIRICAL, COV_KIND_SHRUNK, COV_KIND_LEDOIT_WOLF, COV_NORM_FROBENIUS,
    COV_NORM_SPECTRAL, cov_kind_name,
)
from covariance.run import cov_fit_run, cov_mahalanobis_run, cov_score_run, cov_error_norm_run
# lane w734: the graphical lasso's two kinds, their splits, their warning
from core.abi.abi_core import MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES
from core.abi.abi_calls import MEMBER_SPLITS_GIVEN
from core.member_dtypes import MEMBER_I64
from core.seam_front_words import PrepSplitsHeld
from core.step_words import StepWords
from core.seam_split import seam_split_word_splits  # GraphicalLassoCV's splitter inside a composition
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_glasso import MEMBER_NOTICE_GLASSO_CUT
from covariance.words import COV_KIND_GLASSO, COV_KIND_GLASSO_CV, COV_MEMBER_KINDS
from covariance.glasso_run import (
    CovGlassoFitted, CovGlassoSearch, GlassoOptions, cov_glasso_fit_run, cov_glasso_cv_run, cov_glasso_kfold,
    cov_glasso_given, GlassoSplits,
)

comptime COV_PARAM_WORDS = 5
comptime COV_SCALARS = 2
comptime COV_GLASSO_WORDS = 10
comptime COV_GLASSO_CV_WORDS = 12
comptime COV_GLASSO_SCALARS = 6

comptime COV_BLOCK_LOCATION = MEMBER_BLOCK_FAMILY
comptime COV_BLOCK_COVARIANCE = MEMBER_BLOCK_FAMILY + 1
comptime COV_BLOCK_PRECISION = MEMBER_BLOCK_FAMILY + 2
comptime COV_BLOCK_EIGENVALUES = MEMBER_BLOCK_FAMILY + 3
comptime COV_BLOCK_PINV = MEMBER_BLOCK_FAMILY + 4
#: The family blocks (the scalars block is index 0 before them).
comptime COV_BLOCKS = 5
comptime COV_BLOCK_COSTS = MEMBER_BLOCK_FAMILY + 5
comptime COV_BLOCK_SEARCH = MEMBER_BLOCK_FAMILY + 6
#: The graphical lasso's family blocks.
comptime COV_GLASSO_BLOCKS = 7
#: cv_results_' item i, by name: row i of COV_BLOCK_SEARCH.
comptime COV_BLOCK_SEARCH_ROW = MEMBER_BLOCK_FAMILY + 16

#: Family queries (call.block with MEMBER_FAMILY_QUERY): SCORE's error_norm, PREDICT's get_precision.
comptime COV_QUERY_ERROR_NORM = 1
comptime COV_QUERY_PRECISION = 2

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct CovarianceMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var fitted: Bool
    var features: Int
    var shrinkage: Float64
    #: MEMBER_BLOCK_SCALARS (set with the fit or the import; COV_GLASSO_SCALARS words for the graphical lasso)
    var scalars: List[Float64]
    # lane w734, the graphical lasso only (empty for the other kinds): the given alphas, the last fit's notice words,
    # costs_, and the table of cv_results_
    var alphas: List[Float64]
    var notices: List[Float64]
    var costs: List[Float32]
    var search: List[Float64]
    var location: List[Float32]
    var covariance: List[Float32]
    var precision: List[Float32]
    var eigenvalues: List[Float32]

    def __init__(out self):
        self.words = List[Float64]()
        self.fitted = False
        self.features = 0
        self.shrinkage = 0.0
        self.scalars = List[Float64](length=COV_SCALARS, fill=0.0)
        self.alphas = List[Float64]()
        self.notices = List[Float64]()
        self.costs = List[Float32]()
        self.search = List[Float64]()
        self.location = List[Float32]()
        self.covariance = List[Float32]()
        self.precision = List[Float32]()
        self.eigenvalues = List[Float32]()

    def kind(self) -> Int:
        return Int(self.words[0])

    def store_precision(self) -> Bool:
        return self.words[1] != 0.0

    def assume_centered(self) -> Bool:
        return self.words[2] != 0.0

    def glasso(self) -> Bool:
        return self.kind() >= COV_KIND_GLASSO

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.shrinkage = 0.0
        self.notices = List[Float64]()
        self.costs = List[Float32]()
        self.search = List[Float64]()
        self.location = List[Float32]()
        self.covariance = List[Float32]()
        self.precision = List[Float32]()
        self.eigenvalues = List[Float32]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# CovarianceMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's cleared lists are freed after the unlock). V3: the store became
# MemberStoreTable[CovarianceMemberSlot] (generation / live moved from the slot to the store's cell); name and version
# moved together. V4 (lane w734): the slot gained `alphas`, `notices`, `costs` and `search`.
comptime _STORE = MemberStore[CovarianceMemberSlot, "MojolearnCovarianceMemberStoreV4", 4, "Covariance", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[CovarianceMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is clear)."""
    var state = CovarianceMemberSlot()
    state.words = words^
    return _STORE.mint(state^)


def covariance_kind_published(kind: Int) -> Bool:
    """The kinds this entry serves."""
    return kind >= COV_KIND_EMPIRICAL and kind < COV_MEMBER_KINDS


def _family_capabilities(flags: Int) -> Int:
    # No MEMBER_CAN_TEST_ROWS: the programs do not refuse a non-finite word of X; the caller's admission tests it.
    # No sample weights. MEMBER_GIL_FREE: the Discriminant members' rule (core/discriminant_member.mojo
    # `_family_capabilities`; lane lock-device, 2026-12-09: was the DOOR bit, the x_prep transports "not traced";
    # now read: tables published once, core DeviceStores, the arena cache's lock, the context under the device-work
    # lock).
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_SCORE | MEMBER_CAN_SCORE_SAMPLES | MEMBER_CAN_PREDICT
                | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_NOTICES | MEMBER_GIL_FREE)
    if (flags & NB_ROUTE_DEV_STORE) != 0 and (flags & NB_ROUTE_RANGES) != 0:
        # (lane w833) DEVICE_X_PREDICT: score's program reads a hand-off slot as the naive Bayes scoring programs do
        # (x_prep/prep_classify_run.mojo; `MemberHanded` in the ABI entry), and so does each fit's, which keeps its matrices
        # alone (audit w1073a)
        mask |= MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_FIT
        mask |= MEMBER_DEVICE_DST_PREDICT  # (lane w1144) mahalanobis' distances (SCORE_SAMPLES) left in a slot
    if _route_gathers(flags):
        mask |= MEMBER_CAN_ROW_INDEX
    return mask


from core.member_refusals import member_not_fitted as _not_fitted


def _glasso_splits(call: _Call, splits: MemberMatrix, word: Float64, n: Int, d: Int) raises -> GlassoSplits:
    """GraphicalLassoCV's splits (covariance/glasso_run.mojo): `splits`, the rows a splitter or explicit folds came as
    (MEMBER_SPLITS_GIVEN), else KFold's contiguous folds of the cv word (None: 5), refused as scikit-learn's KFold
    refuses them. Once per fit."""
    if (call[].flags & MEMBER_SPLITS_GIVEN) != 0:
        if splits.dtype != MEMBER_I64 or splits.cols != 4 or splits.rows == 0:
            raise Error("mojolearn: internal error (please report it): MEMBER_SPLITS_GIVEN needs int64 split rows of four words")
        return cov_glasso_given(n, d, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=splits.data),
                                splits.rows)
    if word < 0.0:
        # a composition's splitter, which the cv word names (ensemble/meta_admit.mojo `meta_nested_cv`)
        var held = PrepSplitsHeld()
        var rows = seam_split_word_splits(word, call[], n, held)
        var taken = cov_glasso_given(n, d, StepWords[DType.int64](held.rows.unsafe_ptr()).at, rows.rows)
        _ = len(held.rows)  # read through the pointer above
        return taken^
    var folds = Int(word)
    if folds < 2:
        raise Error("ValueError: k-fold cross-validation requires at least one train/test split by setting n_splits=2 "
                    + "or more, got n_splits=" + String(folds) + ".")
    if folds > n:
        raise Error("ValueError: Cannot have number of splits n_splits=" + String(folds) + " greater than the number of "
                    + "samples: n_samples=" + String(n) + ".")
    return cov_glasso_kfold(n, folds)


def _glasso_alphas_checked(slot: _Slot) raises:
    """GraphicalLassoCV's given alphas, refused at the fit, where scikit-learn checks them one by one."""
    if slot[].words[11] != 0.0:
        if len(slot[].alphas) < 1:
            raise Error("ValueError: GraphicalLassoCV: alphas must hold at least one value")
        for a in range(len(slot[].alphas)):  # small-loop(the caller's alphas)
            if not (slot[].alphas[a] > 0.0):
                raise Error("ValueError: alpha == " + String(slot[].alphas[a]) + ", must be > 0.")


def _fit_glasso(slot: _Slot, call: _Call, kind: Int, estimator: String) raises:
    """GraphicalLasso's and GraphicalLassoCV's fit (covariance/glasso_run.mojo), its results moved into the slot. The
    splits of the cross-validation come in `call.column_index`: set aside while X is read, then put back."""
    var given = call[].column_index
    var cv = kind == COV_KIND_GLASSO_CV
    if cv:
        _glasso_alphas_checked(slot)
    var splits_given = cv and (call[].flags & MEMBER_SPLITS_GIVEN) != 0
    if splits_given:
        call[].column_index = MemberMatrix()
    var search = CovGlassoSearch()
    var fitted = CovGlassoFitted()
    var d = 0
    var p = slot[].words.unsafe_ptr()
    try:
        var rows = _rows(call, estimator)
        d = rows.d
        var least = 1 if cv else 2  # scikit-learn's ensure_min_samples; two features for both
        if rows.n < least:
            raise Error("ValueError: Found array with " + String(rows.n) + " sample(s) (shape=(" + String(rows.n) + ", "
                        + String(d) + ")) while a minimum of " + String(least) + " is required by " + estimator + ".")
        if d < 2:
            raise Error("ValueError: Found array with " + String(d) + " feature(s) (shape=(" + String(rows.n) + ", "
                        + String(d) + ")) while a minimum of 2 is required by " + estimator + ".")
        var options = GlassoOptions(p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=7], Int(p[unsafe_offset=6]), p[unsafe_offset=3] != 0.0)
        # THE PIN RULE (core/member_abi.mojo `MemberCall.pin`): the run writes `call.pin_kept`.
        if cv:
            var splits = _glasso_splits(call, given, p[unsafe_offset=9], rows.n, d)
            fitted = cov_glasso_cv_run(_run_plan(call), _x_source(call, rows), rows.n, d, slot[].assume_centered(),
                                       splits, slot[].alphas, Int(p[unsafe_offset=10]), Int(p[unsafe_offset=8]), options, call[].scope,
                                       call[].pin_kept, search)
        else:
            var precomputed = p[unsafe_offset=9] != 0.0
            if precomputed and rows.n != d:
                raise Error("ValueError: GraphicalLasso(covariance='precomputed') takes the square covariance matrix, "
                            + "got shape (" + String(rows.n) + ", " + String(d) + ")")
            fitted = cov_glasso_fit_run(_run_plan(call), _x_source(call, rows), rows.n, d, precomputed,
                                        slot[].assume_centered(), p[unsafe_offset=8], options, call[].scope, call[].pin_kept)
            search.alpha = p[unsafe_offset=8]
        if not (fitted.gap > -inf[DType.float64]() and fitted.gap < inf[DType.float64]()):
            _x_refuse(call, estimator)
    except error:
        _x_refuse(call, estimator)  # (a solver that failed on such an X: X's refusal, not the solver's)
        raise error^
    finally:
        if splits_given:
            call[].column_index = given
    slot[].clear()
    swap(slot[].location, fitted.location)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].covariance, fitted.covariance)
    swap(slot[].precision, fitted.precision)
    swap(slot[].eigenvalues, fitted.eigenvalues)
    swap(slot[].costs, fitted.costs)
    swap(slot[].search, search.table)
    if not fitted.passed:
        member_notice_add(slot[].notices, MEMBER_NOTICE_GLASSO_CUT, p[unsafe_offset=6], fitted.gap)
    slot[].features = d
    slot[].scalars = [Float64(d), 0.0, Float64(fitted.n_iter), search.alpha, Float64(search.rows), Float64(search.cols)]
    slot[].fitted = True


def _moments_finite(covariance: List[Float32], d: Int) -> Bool:
    """Whether the d variances of a fit are finite. A NaN or an infinity anywhere in X makes its own column's variance one of
    the two: the variance folds the square of every row's distance from the centre (the column's mean, or zero with
    assume_centered), and the shrinkage multiplies and adds. d words, once per fit."""
    for a in range(d):  # small-loop(the columns: one word each)
        if not pk_finite(covariance[a * d + a]):
            return False
    return True


def _x_refuse(call: _Call, estimator: String) raises:
    """A NaN or an infinity in the X of a fit, score or mahalanobis is refused, as scikit-learn's `validate_data` refuses it
    in each of the three. NO CALL READS X FOR IT: such a word makes the answer the run computes non-finite (a fit's
    variances, `_moments_finite`; the graphical lasso's dual gap, which sums every covariance times its precision; score's
    log-likelihood; one of mahalanobis' distances), so this is asked only of an X whose answer is, or whose run was refused,
    and tells a word of X that is not finite from finite words that overflowed (whose answer stands). One body for both
    columns: host rows scanned across the host's cores, a hand-off slot's reduced where they lie. A fold's rows (a row
    index) are the caller's that cut it, who tested its X."""
    var x = call[].x
    if call[].row_index.rows > 0 or not x.dense_host(MEMBER_F32) or x.rows < 1 or x.cols < 1:
        return
    var finite: Bool
    if x.data < 0:
        finite = member_handoff_finite(call[].route, member_word_view(x.data, x.rows, x.cols))
    else:
        finite = host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x.data), x.rows * x.cols)
    if not finite:
        raise Error(member_value_error_finite(estimator, "X"))


def _fit(slot: _Slot, call: _Call) raises:
    """The estimator's fit over the caller's views: one program (covariance/run.mojo `cov_fit_run`), its results
    copied into the slot."""
    var kind = slot[].kind()
    var estimator = cov_kind_name(kind)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: " + estimator + ".fit() got an unexpected keyword argument 'sample_weight'")
    if kind >= COV_KIND_GLASSO:
        _fit_glasso(slot, call, kind, estimator)
        return
    var rows = _rows(call, estimator)
    if rows.n < 1:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(rows.d) + ")) while a minimum "
                    + "of 1 is required by " + estimator + ".")
    if rows.d < 1:
        raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(rows.n) + ", 0)) while a minimum "
                    + "of 1 is required by " + estimator + ".")
    var p = slot[].words.unsafe_ptr()
    # THE PIN RULE (core/member_abi.mojo `MemberCall.pin`): the run writes `call.pin_kept`.
    var fitted = cov_fit_run(_run_plan(call), _x_source(call, rows), rows.n, rows.d, kind, slot[].assume_centered(),
                             p[unsafe_offset=3], True, call[].scope, call[].pin_kept)
    if not _moments_finite(fitted.covariance, rows.d):
        _x_refuse(call, estimator)
    slot[].clear()
    swap(slot[].location, fitted.location)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].covariance, fitted.covariance)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].precision, fitted.precision)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].eigenvalues, fitted.eigenvalues)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    slot[].shrinkage = fitted.shrinkage
    slot[].features = rows.d
    slot[].scalars[0] = Float64(rows.d)
    slot[].scalars[1] = fitted.shrinkage
    slot[].fitted = True


def _fitted_rows(slot: _Slot, call: _Call, estimator: String) raises -> _Rows:
    if not slot[].fitted:
        _not_fitted(estimator)
    var rows = _rows(call, estimator)
    if rows.d != slot[].features:
        raise Error("ValueError: X has " + String(rows.d) + " features, but " + estimator + " is expecting "
                    + String(slot[].features) + " features as input.")
    if rows.n < 1:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(rows.d) + ")) while a minimum "
                    + "of 1 is required by " + estimator + ".")
    return rows


from core.member_call_words import member_option as _option  # the method's keyword options, spec C22


def _score(slot: _Slot, call: _Call) raises:
    var estimator = cov_kind_name(slot[].kind())
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else 0
    if query == COV_QUERY_ERROR_NORM:
        if not slot[].fitted:
            _not_fitted(estimator)
        var d = slot[].features
        if (not call[].x.dense_host(MEMBER_F32) or call[].x.rows != d or call[].x.cols != d
                or call[].row_index.rows > 0):
            raise Error("ValueError: operands could not be broadcast together with shapes (" + String(call[].x.rows)
                        + "," + String(call[].x.cols) + ") (" + String(d) + "," + String(d) + ")")
        var norm = Int(_option(call, 0, Float64(COV_NORM_FROBENIUS)))
        if norm != COV_NORM_FROBENIUS and norm != COV_NORM_SPECTRAL:
            raise Error("NotImplementedError: Only spectral and frobenius norms are implemented")
        call[].value = cov_error_norm_run(_run_plan(call), call[].x.data, Int(slot[].covariance.unsafe_ptr()), d, norm,
                                          _option(call, 1, 1.0) != 0.0, _option(call, 2, 1.0) != 0.0)
        return
    if query != 0:
        raise Error("ValueError: a " + estimator + " member has no score query " + String(query))
    var rows = _fitted_rows(slot, call, estimator)
    call[].value = cov_score_run(_run_plan(call), _x_source(call, rows), rows.n, rows.d,
                                 Int(slot[].location.unsafe_ptr()), Int(slot[].precision.unsafe_ptr()),
                                 Int(slot[].eigenvalues.unsafe_ptr()), call[].scope, call[].pin_kept, slot[].glasso())
    if not (call[].value > -inf[DType.float64]() and call[].value < inf[DType.float64]()):
        _x_refuse(call, estimator)  # (or a singular covariance, whose log-likelihood is -inf)


def _dense_dst(call: _Call, rows: Int, cols: Int, what: String) raises:
    if (not call[].dst.given() or call[].dst.home != 0 or call[].dst.stride != call[].dst.cols
            or call[].dst.offset != 0 or call[].dst.rows != rows or call[].dst.cols != cols
            or call[].dst.dtype != MEMBER_F32):
        raise Error("ValueError: the " + what + " buffer is a dense host float32 view of " + String(rows) + " x "
                    + String(cols))


def _mahalanobis(slot: _Slot, call: _Call) raises:
    var estimator = cov_kind_name(slot[].kind())
    var rows = _fitted_rows(slot, call, estimator)
    _dense_dst(call, rows.n, 1, "mahalanobis")
    cov_mahalanobis_run(_run_plan(call), _x_source(call, rows), rows.n, rows.d, Int(slot[].location.unsafe_ptr()),
                        Int(slot[].precision.unsafe_ptr()), call[].dst.data, call[].scope, call[].pin_kept)
    if call[].dst.data < 0:  # (lane w1144) distances left in a hand-off slot are tested where they lie
        if not member_handoff_finite(call[].route, member_word_view(call[].dst.data, rows.n, 1)):
            _x_refuse(call, estimator)
    elif not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].dst.data), rows.n):
        _x_refuse(call, estimator)


def _get_precision(slot: _Slot, call: _Call) raises:
    """get_precision(): scikit-learn returns precision_ when stored, else pinvh(covariance_); the state keeps the
    pinvh in both cases (the same words)."""
    var estimator = cov_kind_name(slot[].kind())
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else 0
    if query != COV_QUERY_PRECISION:
        member_unsupported(estimator, MEMBER_OP_PREDICT)
    if not slot[].fitted:
        _not_fitted(estimator)
    var d = slot[].features
    _dense_dst(call, d, d, "precision")
    unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=slot[].precision.unsafe_ptr(), count=d * d)


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block (empty when the state has none). The slot owns the words; they stay valid until
    this state's next fit, import or free."""
    var estimator = cov_kind_name(slot[].kind())
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    var blocks = COV_GLASSO_BLOCKS if slot[].glasso() else COV_BLOCKS
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > blocks:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    var d = slot[].features
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == COV_BLOCK_LOCATION:
        call[].dst = MemberMatrix(Int(slot[].location.unsafe_ptr()), 1, d)
    elif block == COV_BLOCK_COVARIANCE:
        call[].dst = MemberMatrix(Int(slot[].covariance.unsafe_ptr()), d, d)
    elif block == COV_BLOCK_PRECISION:
        if slot[].store_precision():
            call[].dst = MemberMatrix(Int(slot[].precision.unsafe_ptr()), d, d)
        else:
            call[].dst = MemberMatrix(0, 0, 0)
    elif block == COV_BLOCK_EIGENVALUES:
        call[].dst = MemberMatrix(Int(slot[].eigenvalues.unsafe_ptr()), 1, d)
    elif block == COV_BLOCK_PINV:
        call[].dst = MemberMatrix(Int(slot[].precision.unsafe_ptr()), d, d)
    elif slot[].glasso() and block == COV_BLOCK_COSTS:
        var sweeps = len(slot[].costs) // 2
        call[].dst = MemberMatrix(Int(slot[].costs.unsafe_ptr()), sweeps, 2) if sweeps > 0 else MemberMatrix(0, 0, 0)
    elif slot[].glasso() and (block == COV_BLOCK_SEARCH or block >= COV_BLOCK_SEARCH_ROW):
        var rows = Int(slot[].scalars[4])
        var cols = Int(slot[].scalars[5])
        if block == COV_BLOCK_SEARCH:
            call[].dst = (MemberMatrix(Int(slot[].search.unsafe_ptr()), rows, cols, MEMBER_F64) if rows > 0
                          else MemberMatrix(0, 0, 0))
        else:
            var row = block - COV_BLOCK_SEARCH_ROW
            if row >= rows:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
            call[].dst = MemberMatrix(Int(slot[].search.unsafe_ptr()) + 8 * row * cols, 1, cols, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = blocks + 1


def _float64_words(address: Int, count: Int) -> List[Float64]:
    """`count` float64 words at `address`, copied."""
    var words = List[Float64](length=count, fill=0.0)
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=address), count=count)
    return words^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = cov_kind_name(slot[].kind())
    var block = call[].block
    if slot[].fitted:
        slot[].clear()
    var size = call[].x.rows * call[].x.cols
    if block == MEMBER_BLOCK_SCALARS:
        var count = COV_GLASSO_SCALARS if slot[].glasso() else COV_SCALARS
        if not call[].x.dense_host(MEMBER_F64) or size != count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is " + String(count) + " host float64 words "
                        + "(n_features_in_, shrinkage_, ...)")
        slot[].scalars = _float64_words(call[].x.data, size)
        slot[].features = Int(slot[].scalars[0])
        slot[].shrinkage = slot[].scalars[1]
    elif slot[].glasso() and block == COV_BLOCK_COSTS:
        if size > 0 and not call[].x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        slot[].costs = _copy_out(_F32P(unsafe_from_address=call[].x.data), size) if size > 0 else List[Float32]()
    elif slot[].glasso() and block == COV_BLOCK_SEARCH:
        if size > 0 and not call[].x.dense_host(MEMBER_F64):
            raise Error("TypeError: a " + estimator + " member reads cv_results_ as a dense host float64 view")
        slot[].search = _float64_words(call[].x.data, size)
    elif block >= COV_BLOCK_LOCATION and block <= COV_BLOCK_PINV:
        if size < 1 or not call[].x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        var words = _copy_out(_F32P(unsafe_from_address=call[].x.data), size)
        if block == COV_BLOCK_LOCATION:
            slot[].location = words^
        elif block == COV_BLOCK_COVARIANCE:
            slot[].covariance = words^
        elif block == COV_BLOCK_EIGENVALUES:
            slot[].eigenvalues = words^
        else:
            slot[].precision = words^  # COV_BLOCK_PRECISION and COV_BLOCK_PINV are the same words
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var d = slot[].features
    if (d < 1 or len(slot[].location) != d or len(slot[].covariance) != d * d or len(slot[].precision) != d * d
            or len(slot[].eigenvalues) != d):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars, location, covariance, "
                    + "eigenvalue and precision blocks, of the fitted sizes")
    if slot[].glasso() and len(slot[].search) != Int(slot[].scalars[4]) * Int(slot[].scalars[5]):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state's cv_results_ block has not the size its scalars name")
    slot[].fitted = True


def _outputs(call: _Call) raises:
    """`call.out_cols` and `call.out_dtype` of mahalanobis (SCORE_SAMPLES: one float32 per row) and get_precision
    (PREDICT: d float32 per row, d rows), with a state or without one (the features in `call.x.cols`)."""
    var asked = call[].flags
    var kind = COV_KIND_EMPIRICAL
    var d = call[].x.cols
    if call[].state != 0:
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        kind = slot[].kind()
        if slot[].fitted:
            d = slot[].features
    elif call[].param_count >= 1 and call[].params:
        kind = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
    if asked == MEMBER_OP_SCORE_SAMPLES:
        call[].out_cols = 1
    elif asked == MEMBER_OP_PREDICT:
        if d < 1:
            if call[].state != 0:
                # the state has no fit yet (a fitted one has a feature): the words of its other methods before fit
                raise Error("NotFittedError: This " + cov_kind_name(kind) + " instance is not fitted yet. Call 'fit' "
                    + "with appropriate arguments before using this estimator.")
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the width of get_precision is the fitted feature count")
        call[].out_cols = d
    else:
        member_unsupported(cov_kind_name(kind), asked)
    call[].out_dtype = MEMBER_F32


def _new_glasso(call: _Call, source: _F64P, kind: Int) raises:
    """A new GraphicalLasso / GraphicalLassoCV state: its words, and the given alphas read from the words' tail (their
    values, or with a negative count the address of lent float64 values)."""
    var estimator = cov_kind_name(kind)
    var fixed = COV_GLASSO_CV_WORDS if kind == COV_KIND_GLASSO_CV else COV_GLASSO_WORDS
    var total = call[].param_count
    if total < fixed:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member takes " + String(fixed) + " parameter words")
    var state = CovarianceMemberSlot()
    state.words = List[Float64](length=fixed, fill=0.0)
    for index in range(fixed):  # small-loop(the kind's parameter words)
        state.words[index] = source[unsafe_offset=index]
    if kind == COV_KIND_GLASSO_CV and source[unsafe_offset=11] != 0.0:
        var count = Int(source[unsafe_offset=10])
        var at = Int(call[].params) + 8 * COV_GLASSO_CV_WORDS
        if count < 0:
            if total < fixed + 1:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GraphicalLassoCV member's lent alphas word is missing")
            count = -count
            at = Int(source[unsafe_offset=COV_GLASSO_CV_WORDS])
        elif total < fixed + count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GraphicalLassoCV member's alphas end early")
        state.alphas = _float64_words(at, count)
    call[].state = _STORE.mint(state^)


def _new(call: _Call) raises:
    """MEMBER_OP_NEW: the parameter words checked (kind, flags) and kept in a new state."""
    if call[].param_count < COV_PARAM_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Covariance member takes " + String(COV_PARAM_WORDS) + " parameter words")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[unsafe_offset=0])
    if Float64(kind) != source[unsafe_offset=0] or not covariance_kind_published(kind):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: Covariance member kind " + String(source[unsafe_offset=0]) + " is not published")
    if kind >= COV_KIND_GLASSO:
        _new_glasso(call, source, kind)
        return
    if call[].param_count != COV_PARAM_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Covariance member takes " + String(COV_PARAM_WORDS) + " parameter words")
    var estimator = cov_kind_name(kind)
    if kind == COV_KIND_SHRUNK and not (source[unsafe_offset=3] >= 0.0 and source[unsafe_offset=3] <= 1.0):
        raise Error("ValueError: The 'shrinkage' parameter of ShrunkCovariance must be a float in the range [0.0, "
                    + "1.0]. Got " + String(source[unsafe_offset=3]) + " instead.")
    if kind == COV_KIND_LEDOIT_WOLF and not (source[unsafe_offset=4] >= 1.0):
        raise Error("ValueError: The 'block_size' parameter of LedoitWolf must be an int in the range [1, inf). Got "
                    + String(source[unsafe_offset=4]) + " instead.")
    _ = estimator
    var words = List[Float64](length=COV_PARAM_WORDS, fill=0.0)
    for index in range(COV_PARAM_WORDS):  # small-loop(the five parameter words)
        words[index] = source[unsafe_offset=index]
    call[].state = _mint(words^)


def _covariance_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _family_capabilities(call[].route.flags)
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
    # A host int32 row index: widened once (core/naive_bayes_member.mojo `nb_wide_index`), the caller's view
    # restored after.
    var given = call[].row_index
    var wide = List[Int64]()
    var widened = nb_wide_index(call, wide)
    try:
        if operation == MEMBER_OP_FIT:
            _fit(slot, call)
        elif operation == MEMBER_OP_SCORE:
            _score(slot, call)
        elif operation == MEMBER_OP_SCORE_SAMPLES:
            _mahalanobis(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _get_precision(slot, call)
        elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
                call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
            # the last fit's warnings (core/member_notices.mojo; lane w734), rows 0: none
            call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                      MEMBER_NOTICE_WORDS, MEMBER_F64)
        elif operation == MEMBER_OP_EXPORT:
            _export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _import(slot, call)
        else:
            member_unsupported(cov_kind_name(slot[].kind()), operation)
    finally:
        if widened:
            call[].row_index = given
    _ = wide^
    return 0


def covariance_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Covariance family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        var handed = MemberHanded(call, operation, "Covariance", False, True)
        var left = MemberHandedDst(call, operation)  # (lane w1144; one compare for a host dst)
        var word = 0
        try:
            left.refuse("covariance", False, (call[].flags & MEMBER_FAMILY_QUERY) != 0)
            left.open_slot(call)
            word = _covariance_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
