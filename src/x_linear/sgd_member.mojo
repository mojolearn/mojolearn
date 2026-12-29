# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Sgd family as MEMBERS (core/member_abi.mojo, schema v2): the online
linear fits SGDRegressor, PassiveAggressiveRegressor, SGDClassifier,
Perceptron, PassiveAggressiveClassifier and SGDOneClassSVM.

One entry, `sgd_member_v2`, published by each x_linear image
(`sgd_member_publish`, beside its operations table and the XLinear member).
It runs the family's existing typed RUN (x_linear/door_run.mojo
`xl_fit_run`, `xl_class_fit_run`, `xl_decision_run`) over the
entries of the `DeviceRoute` the estimators' own doors resolve: `entry` the
x_linear operations entry (fit, the class-weight step and the decision). The
score is the library's one R^2 or accuracy body (core/seam_metrics.mojo).

Kinds (the second word of each class's `_mojolearn_member`): 0
SGDRegressor, 1 PassiveAggressiveRegressor, 2 SGDClassifier, 3 Perceptron,
4 PassiveAggressiveClassifier, 5 SGDOneClassSVM.

MEMBER_OP_NEW parameters, 20 Float64 words for every kind (the integer and
float words of bindings/x_linear_sgd_unpack.mojo `_xl_sgd_build`, after the
kind's fixed choices: PassiveAggressive* take 'pa1' / 'pa2', no penalty,
alpha 1 and eta0 = C; Perceptron the perceptron loss and 'constant';
SGDOneClassSVM the hinge loss, 'l2', alpha = nu):
  [0] kind, [1] loss code (x_linear's SGD loss table: hinge 0, log_loss 1,
  modified_huber 2, squared_hinge 3, perceptron 4, squared_error 10, huber
  11, epsilon_insensitive 12, squared_epsilon_insensitive 13), [2] penalty
  code (None 0, l2 1, l1 2, elasticnet 3), [3] learning-rate code (constant
  0, optimal 1, invscaling 2, adaptive 3, pa1 5, pa2 6), [4] fit_intercept
  (0 / 1), [5] max_iter, [6] n_iter_no_change, [7] shuffle (0 / 1), [8] [9]
  the seed's low and high signed Int32 halves (random_state None: 0, 0),
  [10] batch (batch_size 'auto': minus the auto cap; None: -1; else its
  value), [11] batch_sum (0 / 1, `_sgd_auto_sum`), [12] alpha, [13]
  l1_ratio, [14] eta0, [15] power_t, [16] epsilon, [17] tol (None:
  -3.0e38), [18] class_weight (0 None, 1 'balanced', 2 a dict: its table
  over the caller's codes is the tail from word 20, lane mf-adm3,
  core/member_class_weight.mojo), [19] probability (1:
  SGDClassifier with loss='log_loss', which alone publishes
  PREDICT_PROBA). FIT option word 0 (MEMBER_FIT_OPTIONS; lane w520-s1): warm_start (0 / 1), THE WARM START of
  x_linear/sgd.mojo with partial_fit and coef_init / intercept_init / offset_init; word 1 store_history. AVERAGED SGD AND
EARLY STOPPING (lane w698): word 2 early_stopping (0 / 1), word 3 validation_fraction (read with word 2 only), word 4
average (0 off, 1 True, k the sample count averaging starts at).
The estimators' own checks (the loss,
penalty and learning-rate words, eta0 > 0, alpha > 0 for 'optimal', C > 0,
nu in (0, 1], batch_size) run at the caller's admission.

Views: X dense row-major host float32 (borrowed; never copied). REGRESSORS
(kinds 0, 1): y host float32 rows x 1; PREDICT float32 rows x 1 (X @ coef +
intercept); SCORE R^2 of that prediction (every SCORE reads sample weights). CLASSIFIERS (kinds
2..4): y the caller's int32 class codes 0..classes-1 (rows x 1),
`call.classes` the class count (>= 2) at FIT and at IMPORT-done; PREDICT
int32 codes rows x 1 (a binary score picks code 1 when > 0); DECISION
float32 rows x T (T = 1 for two classes, else classes); PREDICT_PROBA
(kind 2, log_loss) float32 rows x classes, `predict_proba`'s rows; SCORE
the mean accuracy (an exact count split over the host's workers).
SGDOneClassSVM (kind 5): y is not read; PREDICT int32 rows x 1 (+1 where
X @ coef - offset >= 0, else -1); DECISION float32 rows x 1 (X @ coef -
offset); SCORE_SAMPLES float32 rows x 1 (X @ coef); no SCORE. Sample
weights (host float32 rows x 1) are read by kinds 0, 2, 3 and 5; a weight
given to kinds 1 and 4 is refused in words (their fit takes none). A
device-home view, a column index and a nonzero `fit_output` are refused in
words. FOLDS (lane vdf-scope-linear2): on a GPU image whose x_linear entry
has XL_HAS_SLOT_X, a row index selects the fold's rows of the whole X on
the device and the fit and decision entries read THE FOLD X WORD
(`_fold_op`, core/member_fold_x.mojo); y and the weights are taken bitwise
through the index on the host. A fit whose floating point under- or overflowed is
refused in the estimator's words.

Fitted-state blocks (EXPORT / IMPORT), in index order: 0
`MEMBER_BLOCK_COEF` float32 T x features (T = 1 but for a classifier of
more than two classes); 1 `MEMBER_BLOCK_INTERCEPT` float32 1 x T
(SGDOneClassSVM: its offset_); 2 `MEMBER_BLOCK_SCALARS` float64 [n_iter_,
t_, the kernel's t, the epochs seen] (an import takes the first two alone too: a caller's own words); then, only for an averaged fit (lane w698), `SGD_MEMBER_BLOCK_AVERAGE`
float32 2 x T (features + 1): the last iterate's [coef | intercept] words and
the running averages', which the next partial_fit continues; then, only when
the fit kept one (store_history=True, the FIT option word 1; lane w530-t11),
the walk's last block `MEMBER_BLOCK_HISTORY` float64 epochs x 1 [the value the
stopping test compared] or x 2 [that value, class index] for a classifier. An import
needs the first three (and `call.classes` for a classifier).
Family block `SGD_MEMBER_BLOCK_FIT_LOOP` (export only, after a FIT):
float64 [epochs run, loop milliseconds], the public `fit_loop_`.

Flags the public doors pass (lane typed-core-L1 wave 4g,
providers/python/member_xlinear_boundary_door.mojo `xl_sgd_public_fit`):
FIT: `MEMBER_CODES_ADMITTED` (the door encoded y and refused one class; the
two checks are not repeated), `MEMBER_CW_GIVEN` (+ `_BALANCED`: the door's
own class-weight table in `call.y_given`, in place of word 18 and its
tail). PREDICT / DECISION / PREDICT_PROBA / SCORE_SAMPLES:
`MEMBER_X_UNTESTED` (the door deferred X's finite test to the decision
entry: one status word only then, the same refusal after). PREDICT_PROBA
also: family flag `SGD_MEMBER_PROBA_ASKED` (the door read the current
loss='log_loss' on this call; word 19, the fit's loss, is not consulted).

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
linear member's form); the lock covers only mint, free and the handle lookup.
Serial by nature here: the store's bookkeeping.
"""
from std.memory import unsafe_memcpy
from core.seam_metrics import seam_score_accuracy, seam_score_r2_weighted  # the library's one accuracy and one R^2
from core.seam_metrics import seam_score_accuracy_weighted  # lane w1047: score(sample_weight=)
from core.member_refusals import member_score_weights
from core.member_abi import MEMBER_CAN_WEIGHTED_SCORE
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from x_linear.linear_entry_table_ext import XL_OP_DECISION, XL_OP_DECISION_CODES, XL_OP_DECISION_ROWS
from core.member_abi import (
    MEMBER_GIL_FREE,
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_DTYPE_UNSAID,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_DECISION,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE_SAMPLES, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_SCORE_SAMPLES,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_COEF, MEMBER_CAN_DECISION, MEMBER_CAN_CLASSIFIER,
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_publish, member_call_from_spans, member_unsupported,
    MEMBER_BLOCK_FAMILY, MEMBER_X_UNTESTED, MEMBER_CW_GIVEN, MEMBER_CW_GIVEN_BALANCED, MEMBER_CODES_ADMITTED,
    MEMBER_OP_PARTIAL_FIT, MEMBER_CAN_PARTIAL_FIT, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_HISTORY,
)
from core.member_families import MEMBER_FAMILY_SGD
from core.device_route import DEVICE_GPU
from core.member_fold_x import MemberFoldX, member_fold_x_open, member_fold_x_close, member_fold_take_into, member_fold_store_ready
from core.member_abi import MEMBER_CODES_OF_DECISION, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from x_linear.fit_array import fit_array
from core.member_device_io import member_is_handoff, member_handoff_enter
# lane w1090c: a fit's y and weights in slots, and the target block laid out on the device
from core.member_device_io import (
    MemberBlockParts, MemberHandoff, member_handoff_block, member_w_home, member_x_word, member_y_home,
)
from core.member_predict_dst import MemberLeft
from core.fold_x_word import fold_x_slot
from core.member_abi import MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT
from core.member_class_weight import MEMBER_CW_HEAD, member_cw_table_f32
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from x_linear.door_run import (
    ALGO_SGD, LINK_IDENTITY, LINK_SIGMOID, ROWS_SGD_PROBA, XlClassPrepRequest, xl_class_fit_run, xl_run_block,
    XlFitRequest, XlDecisionRequest, xl_fit_run, xl_decision_run, xl_slot_x_held, xl_run_status_refuse,
)
from core.softplus32 import softplus32 as _softplus
from x_decomp.ops import FP, flog, fexp, fa, fs  # lane w696: `_log_proba_rows`' pinned float32 words
from x_linear.sgd_loop_words import sgd_result_words, sgd_n_iter_word, sgd_fit_loop, sgd_history_word, sgd_avg_word
from core.fit_history import FitHistory
from core.member_history import fit_option, history_asked, history_export, history_import, history_walk_count
from x_linear.sgd import sgd_batch, sgd_mb_on
from core.holdout_split import holdout_count, holdout_mask, holdout_order
# lane w1090e: early_stopping's split of codes and weights that lie in slots (`_holdout_there`, `_validation_order`)
from core.holdout_split import holdout_codes_words, holdout_draw, holdout_quota, holdout_sizes_check
from core.member_device_io import (
    HANDED_W_POSITIVE, member_handoff_adopt, member_handoff_class_counts, member_handoff_class_rows, member_handoff_free,
    member_handoff_input, member_handoff_part, member_handoff_rows, member_handoff_weight_marks, member_word_view,
)
from std.memory import bitcast

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime SGD_MEMBER_PARAMS = 20
# warm_start (lane w520-s1): the FIT option word 0 (core/schema/sgd.json "pack": {"fit_option": 0}), read at the fit
comptime SGD_FIT_OPTION_WARM = 0
# store_history (lane w530-t11): the FIT option word 1 (core/schema/sgd.json "pack": {"fit_option": 1}), read once
# per fit (core/member_history.mojo `history_asked`); a partial_fit keeps none
comptime SGD_FIT_OPTION_HISTORY = 1
# early_stopping, validation_fraction and average (lane w698): the FIT option words 2 to 4, read once per fit
comptime SGD_FIT_OPTION_EARLY = 2
comptime SGD_FIT_OPTION_VAL_FRACTION = 3
comptime SGD_FIT_OPTION_AVERAGE = 4
#: PREDICT_PROBA's query code of predict_log_proba (core/schema/sgd.json "query": 1: MEMBER_FAMILY_QUERY with
#: call.block 1, as LogisticRegression's LOGISTIC_QUERY_LOG)
comptime SGD_QUERY_LOG = 1
comptime SGD_MEMBER_REGRESSOR = 0
comptime SGD_MEMBER_PA_REGRESSOR = 1
comptime SGD_MEMBER_CLASSIFIER = 2
comptime SGD_MEMBER_PERCEPTRON = 3
comptime SGD_MEMBER_PA_CLASSIFIER = 4
comptime SGD_MEMBER_ONE_CLASS = 5
# Family block (lane typed-core-L1 wave 4g): float64 [epochs run, the epoch
# loop's milliseconds] of the last FIT (the public door's `fit_loop_`); not
# imported (a loaded model has none).
comptime SGD_MEMBER_BLOCK_FIT_LOOP = MEMBER_BLOCK_FAMILY
# Family block (lane w698): an averaged fit's float32 2 x (T features + T) words [the last iterate | the running averages],
# in the save walk (scikit-learn pickles _standard_coef / _average_coef): the next partial_fit continues both.
comptime SGD_MEMBER_BLOCK_AVERAGE = MEMBER_BLOCK_FAMILY + 1
# Family flag of PREDICT_PROBA (lane typed-core-L1 wave 4h; the value
# 70368744177664 is the coordinator's, 64-bit flag word): the caller read the
# estimator's CURRENT loss as 'log_loss' on this call (as the old public door
# did per call), so the probabilities are served whatever loss the state was
# fitted with (word 19 is not consulted). 0 (the default, every other
# caller): word 19 decides.
comptime SGD_MEMBER_PROBA_ASKED = 70368744177664
# Family flag of PREDICT / DECISION / PREDICT_PROBA / SCORE_SAMPLES / SCORE
# (lane R2-LIN; 2^47, this file's next free family-local bit): the caller
# PUBLISHED the state's COEF / INTERCEPT blocks as the estimator's coef_ /
# intercept_ (offset_) views, so the decision reads THOSE words on this call
# (`_block_now`), as the old public door built its block from coef_ /
# intercept_ on every call: an in-place write to the views reaches it. 0 (the
# default, META callers, whose states publish nothing): the block kept at fit.
comptime SGD_MEMBER_VIEWS_READ = 140737488355328
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


struct SgdMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    var fitted: Bool
    var features: Int
    # T: the decision rows (1, or the classes of a multiclass classifier).
    var outputs: Int
    var classes: Int
    # The fit's [coef (T x features) | intercept (T)] words, which the
    # export views; SGDOneClassSVM's intercept word is its offset_.
    var record: List[Float32]
    # The decision block: T rows of [coef | intercept] (SGDOneClassSVM:
    # [coef | -offset]), kept at fit for callers that publish no views;
    # `plain` [coef | 0] is SGDOneClassSVM's raw score. A caller with
    # SGD_MEMBER_VIEWS_READ reads `record` instead (`_block_now`). An import
    # stages its coefficient words in `block` until DONE.
    var block: List[Float32]
    var plain: List[Float32]
    # [n_iter_, t_, the kernel's t, the epochs seen]: the last two are steps_t / epochs_seen, saved so a loaded state's
    # partial_fit continues as the original's (lane w698c)
    var scalars: List[Float64]
    # The intercept words an import stages until DONE.
    var staged: List[Float32]
    # [epochs run, loop milliseconds] of the last FIT (SGD_MEMBER_BLOCK_FIT_LOOP).
    var loop: List[Float64]
    # THE WARM START of the next partial_fit (lane w520-s1): the kernel's t after the last fit or partial_fit and
    # the epochs run since the last fit (the shuffle's epoch base)
    var steps_t: Int
    var epochs_seen: Int
    var history: FitHistory  # store_history (lane w530-t11): each epoch's mean objective, MEMBER_BLOCK_HISTORY
    # average (lane w698): [the last iterate's coef | intercept words | the running averages'] (2 T (features + 1) words);
    # empty without it. `record` holds the served words (the averages once the average started)
    var averaging: List[Float32]

    def __init__(out self):
        self.params = List[Float64]()
        self.fitted = False
        self.features = 0
        self.outputs = 1
        self.classes = 0
        self.record = List[Float32]()
        self.block = List[Float32]()
        self.plain = List[Float32]()
        self.scalars = List[Float64]()
        self.staged = List[Float32]()
        self.loop = List[Float64]()
        self.steps_t = 1
        self.epochs_seen = 0
        self.history = FitHistory()
        self.averaging = List[Float32]()

    def forget(mut self):
        self.fitted = False
        self.features = 0
        self.outputs = 1
        self.classes = 0
        self.record = List[Float32]()
        self.block = List[Float32]()
        self.plain = List[Float32]()
        self.scalars = List[Float64]()
        self.staged = List[Float32]()
        self.loop = List[Float64]()
        self.steps_t = 1
        self.epochs_seen = 0
        self.history.clear()
        self.averaging = List[Float32]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# SgdMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's state is freed after the unlock). V6: the store became MemberStoreTable[SgdMemberSlot] (generation / live
# moved from the slot to the store's cell); name and version moved together.
# V3 (audit XC, wave 6): SgdMemberSlot gained `loop` this wave (THE RULE, core/shared_slot.mojo).
# V7 (lane w520-s1): SgdMemberSlot gained `steps_t` and `epochs_seen` (THE WARM START); name and version moved together.
# V8 (lane w530-t11): SgdMemberSlot gained `history` (store_history).
# V9 (lane w698): SgdMemberSlot gained `averaging` (average).
comptime _STORE = MemberStore[SgdMemberSlot, "MojolearnSgdMemberStoreV9", 9, "SGD", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[SgdMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var params: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is forgotten)."""
    var state = SgdMemberSlot()
    state.params = params^
    return _STORE.mint(state^)


def _kind(slot: _SlotP) -> Int:
    return Int(slot[].params[0])


def _name(slot: _SlotP) -> String:
    var kind = _kind(slot)
    if kind == SGD_MEMBER_REGRESSOR:
        return String("SGDRegressor")
    if kind == SGD_MEMBER_PA_REGRESSOR:
        return String("PassiveAggressiveRegressor")
    if kind == SGD_MEMBER_CLASSIFIER:
        return String("SGDClassifier")
    if kind == SGD_MEMBER_PERCEPTRON:
        return String("Perceptron")
    if kind == SGD_MEMBER_PA_CLASSIFIER:
        return String("PassiveAggressiveClassifier")
    return String("SGDOneClassSVM")


def _classifier(kind: Int) -> Bool:
    return kind >= SGD_MEMBER_CLASSIFIER and kind <= SGD_MEMBER_PA_CLASSIFIER


def _weighted(kind: Int) -> Bool:
    """Whether `kind`'s fit takes sample weights (PassiveAggressive* do not)."""
    return kind != SGD_MEMBER_PA_REGRESSOR and kind != SGD_MEMBER_PA_CLASSIFIER


def _capabilities(kind: Int, probability: Bool) -> Int:
    """The bits `kind` honors; kind -1: the family's union."""
    # MEMBER_GIL_FREE, every kind (THE GIL RULE, core/member_abi.mojo; the
    # trace is in fx-gil-RESULT.md, round 4): the store has its own lock;
    # every operation is calls of the x_linear operations entry (fit, class
    # prep, decisions, and for the expansion kinds the Spearman, Huber and
    # best-alpha words) on per-call buffers, never a device fold
    # (XL_OP_FIT_FOLD is not sent: no model-selection store is read), and the
    # metrics R^2 entry with no weights (no base helper is called). The entry
    # touches no CPython or GIL; the state it reaches (the x_linear context,
    # the pinned download stages) has its own lock. On a GPU route the
    # callers run one worker.
    # MEMBER_CAN_PARTIAL_FIT (lane w520-s1): every kind, scikit-learn's partial_fit (one epoch, THE WARM START)
    var bits = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_COEF
        | MEMBER_GIL_FREE | MEMBER_CAN_PARTIAL_FIT)
    if kind != SGD_MEMBER_ONE_CLASS:
        # SGDOneClassSVM has no score method.
        bits |= MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE
    if kind < 0 or _weighted(kind):
        bits |= MEMBER_CAN_SAMPLE_WEIGHT
    if kind < 0 or _classifier(kind):
        bits |= MEMBER_CAN_DECISION | MEMBER_CAN_CLASSIFIER
    if kind < 0 or (kind == SGD_MEMBER_CLASSIFIER and probability):
        bits |= MEMBER_CAN_PREDICT_PROBA
    if kind < 0 or kind == SGD_MEMBER_ONE_CLASS:
        bits |= MEMBER_CAN_DECISION | MEMBER_CAN_SCORE_SAMPLES
    return bits


from core.member_refusals import member_dense_f32 as _dense, member_whole_views as _whole


def _codes_view(view: MemberMatrix, rows: Int, what: String, estimator: String) raises:
    if not view.dense_host(MEMBER_I32) or view.cols != 1 or view.rows != rows:
        raise Error("TypeError: a " + estimator + " member reads " + what
            + " as int32 class codes, one per row of X (a dense host view)")


def _codes_f32(src: Int, dst: Int, n: Int):
    """The float32 words of n int32 class codes (`labels_cast`), rows split
    across the host's workers."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var source = _I32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)

    def task(worker: Int) {imm chunk, imm source, imm target, imm n}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        for r in range(begin, end):
            target[unsafe_offset=r] = source[unsafe_offset=r].cast[DType.float32]()

    host_parallelize(task, tasks)


# REMOVED (lane w659a): `_warm_start_option`, a second copy of core/member_history.mojo `history_asked` (the same FIT
# option word read, statement for statement); the fit reads warm_start through `history_asked` now. Recoverable at
# f4cc465e6b.


def _init_rows(call: _CallP, i: Int) -> Int:
    """The first extent of the fit's array i (1 for a rank-0 or rank-1 array)."""
    if Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=i]) < 2:
        return 1
    return Int(_I64P(unsafe_from_address=_IntP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i])[unsafe_offset=0])


def _start_words(slot: _SlotP, call: _CallP, partial: Bool, problems: Int, d: Int, k: Int, averaged: Bool,
                 mut start: List[Float32]) raises -> Bool:
    """THE WARM START's words (x_linear/sgd.mojo; lane w520-s1), scikit-learn's `_allocate_parameter_mem` and
    `_fit` / `_partial_fit` rules: [coef (P x d) | intercept (P)] into `start`, True when the fit starts from them.
    partial_fit: the fitted state's own words (a first call starts cold; `averaged`, average set on this call: the last
    iterate's words where the state keeps them, scikit-learn's _standard_coef, else the served ones); fit: coef_init / intercept_init
    (SGDOneClassSVM's offset_init) where given, else with warm_start=True (FIT option word 0) the previous fit's words, else
    cold. Once per fit: P x (d + 1) words copied."""
    var estimator = _name(slot)
    var kind = _kind(slot)
    var words = problems * d + problems
    if partial:
        if not slot[].fitted:
            return False
        if slot[].features != d:
            raise Error("ValueError: Number of features " + String(d) + " does not match previous data "
                + String(slot[].features) + ".")
        if _classifier(kind) and slot[].classes != k:
            raise Error("ValueError: mojolearn " + estimator + ": partial_fit's classes (" + String(k)
                + ") differ from the classes of the first call (" + String(slot[].classes) + ")")
        if averaged and len(slot[].averaging) == 2 * words:
            start = List[Float32](length=words, fill=Float32(0))
            unsafe_memcpy(dest=start.unsafe_ptr(), src=slot[].averaging.unsafe_ptr(), count=words)
        else:
            start = slot[].record.copy()
        return True
    # the FIT method's arrays 0 coef_init, 1 intercept_init / offset_init (core/schema/sgd.json)
    var coef_held = List[Float32]()
    var icpt_held = List[Float32]()
    var coef = fit_array(call, 0, estimator, "coef_init", coef_held)
    var icpt = fit_array(call, 1, estimator, "intercept_init", icpt_held)
    var given_coef = coef[0] != 0
    var given_icpt = icpt[0] != 0
    var warm = False
    if history_asked(call, SGD_FIT_OPTION_WARM) and slot[].fitted and (not given_coef or not given_icpt):
        # warm_start: the previous fit's coef_ / intercept_ where no init is given (scikit-learn passes them as
        # coef_init / intercept_init, so a shape that no longer fits is refused in the same words)
        if slot[].features != d or slot[].outputs != problems:
            if not given_coef:
                raise Error("ValueError: Provided ``coef_`` does not match dataset. " if problems > 1
                    else "ValueError: Provided coef_init does not match dataset.")
        else:
            start = slot[].record.copy()
            warm = True
    if not given_coef and not given_icpt:
        return warm
    if not warm:
        start = List[Float32](length=words, fill=Float32(0))
    if given_coef:
        var fits = coef[1] == problems * d and (problems == 1 or (coef[2] == 2 and _init_rows(call, 0) == problems))
        if not fits:
            raise Error("ValueError: Provided ``coef_`` does not match dataset. " if problems > 1
                else "ValueError: Provided coef_init does not match dataset.")
        unsafe_memcpy(dest=start.unsafe_ptr(), src=_F32P(unsafe_from_address=coef[0]), count=problems * d)
    if given_icpt:
        if icpt[1] != problems or icpt[2] > 1:
            raise Error("ValueError: Provided intercept_init does not match dataset.")
        unsafe_memcpy(dest=start.unsafe_ptr().unsafe_offset(problems * d), src=_F32P(unsafe_from_address=icpt[0]), count=problems)
    _ = len(coef_held)
    _ = len(icpt_held)
    # (without an intercept word given, a cold start's intercept word is 0: SGDOneClassSVM's offset_ 0, its cold
    # intercept 1)
    return True


def _average_start(slot: _SlotP, partial: Bool, problems: Int, d: Int, mut start: List[Float32]):
    """A warm start's average words behind its [coef | intercept] words (x_linear/sgd_host.mojo, lane w698): the state's
    running averages for a partial_fit that continues them, else zeros (scikit-learn's `_average_coef` starts at 0;
    SGDOneClassSVM's word is an offset_, 1 - the averaged intercept 0). Once per fit, before the state is forgotten."""
    var words = problems * d + problems
    if partial and len(slot[].averaging) == 2 * words:
        start.resize(2 * words, Float32(0))
        unsafe_memcpy(dest=start.unsafe_ptr().unsafe_offset(words), src=slot[].averaging.unsafe_ptr().unsafe_offset(words), count=words)
        return
    start.resize(2 * words, Float32(0))
    if _kind(slot) == SGD_MEMBER_ONE_CLASS:
        start[words + d] = Float32(1)


def _holdout_there(call: _CallP, n: Int, n_val: Int, k: Int, seed: UInt64) raises -> List[UInt8]:
    """core/holdout_split.mojo `holdout_mask` of a classifier whose int32 codes lie in a slot (lane w1090e; `call.y` its
    word): the same refusals in the same order, the same draw, the same rows held out, with no code on the host. The
    classes' rows are counted where they lie (k integers home: their quotas); the draw reads no label (`holdout_draw`);
    the codes are gathered in the drawn order on the device, and for each class the rows of that class in that order are
    taken there (core/member_device_io.mojo `member_handoff_class_rows`), of which the first `quota` are the class's
    held-out rows: their numbers come home, n_val in all, which is the split itself. A gather, an upload of the drawn row
    numbers and, a class, one launch and one read of a few words; once per fit that stops early."""
    holdout_sizes_check(n, n_val)
    var route = call[].route
    var codes = member_word_view(call[].y.data, n, 1)
    codes.dtype = MEMBER_I32
    var counted = List[Int64]()
    if not member_handoff_class_counts(route, codes, k, counted):
        raise Error(holdout_codes_words(k))
    var counts = List[Int](capacity=k)
    for c in range(k):  # small-loop(classes)
        counts.append(Int(counted[c]))
    var quota = holdout_quota(counts, n, n_val)
    var order = holdout_draw(n, seed)
    var numbers = List[Int64](capacity=n)
    var ids = List[Int32](capacity=n)
    for t in range(n):  # native input marshaling: the drawn order's row numbers, once per fit
        numbers.append(Int64(order[t]))
        ids.append(Int32(order[t]))
    var held = List[UInt8](length=n, fill=0)
    var drawn = member_handoff_rows(member_handoff_adopt(route, codes), numbers)  # the codes in the drawn order
    var rows = MemberHandoff()
    var own = MemberHandoff()
    try:
        rows = member_handoff_input(route, Int(ids.unsafe_ptr()), n, 1)  # the drawn rows' numbers, four bytes each
        for c in range(k):  # small-loop(classes: one launch and one short read each)
            if quota[c] < 1:
                continue
            own = member_handoff_class_rows(rows, drawn, c)
            var first = member_handoff_part(own, 0, quota[c])
            for q in range(quota[c]):  # native data loop (the class's held-out rows: a mark each)
                held[Int(bitcast[DType.int32](first[q]))] = 1
            member_handoff_free(own)
    finally:
        try:
            member_handoff_free(own)
            member_handoff_free(rows)
            member_handoff_free(drawn)
        except:
            pass  # (the fit's own answer or refusal stands; the store keeps the slot)
    _ = len(ids)  # read through its address by the upload above
    return held^


def _validation_order(call: _CallP, n: Int, classifier: Bool, k: Int, weighted: Bool, p: List[Float64],
                      mut order: List[Int32]) raises -> Int:
    """early_stopping's split (scikit-learn's `_make_validation_split`; core/holdout_split.mojo): the ORDER WORDS
    [training rows | held-out rows] of x_linear/sgd.mojo into `order` (n words), stratified by class for the
    classifiers; returns the held-out count. Refused as theirs: a held-out part of zero weights. Once per fit."""
    var n_val = holdout_count(fit_option(call, SGD_FIT_OPTION_VAL_FRACTION), n)
    var seed = (UInt64(UInt32(Int32(Int(p[9])))) << 32) | UInt64(UInt32(Int32(Int(p[8]))))
    # (lane w1090e) y in a slot (a negative word: `member_handoff_enter`): a regressor's split reads no target; a
    # classifier's is made where its codes lie (`_holdout_there`: the same draw, the same rows). One compare for a host y
    var held = List[UInt8]()
    if classifier and call[].y.data < 0:
        held = _holdout_there(call, n, n_val, k, seed)
    else:
        held = holdout_mask(n, n_val, call[].y.data if classifier else 0, k, seed)
    order = List[Int32](length=n, fill=Int32(0))
    holdout_order(held, n_val, Int(order.unsafe_ptr()))
    if weighted:
        var some = False
        if call[].weights.data < 0:
            # (lane w1090e) the weights in a slot: the held-out rows' gathered there (their numbers go up) and tested by
            # the weights' one launch: is one above zero (three flag words home; the door found them finite)
            var numbers = List[Int64](capacity=n_val)
            for r in range(n - n_val, n):  # native input marshaling: the held-out rows' numbers, once per fit
                numbers.append(Int64(order[r]))
            var part = member_handoff_rows(member_handoff_adopt(call[].route, member_word_view(call[].weights.data, n, 1)),
                                           numbers)
            try:
                some = (member_handoff_weight_marks(call[].route, part.view()) & HANDED_W_POSITIVE) != 0
            finally:
                member_handoff_free(part)
        else:
            var weights = _F32P(unsafe_from_address=call[].weights.data)
            for r in range(n - n_val, n):  # native data loop (one weight test per held-out row, once per fit)
                if weights[unsafe_offset=Int(order[r])] > Float32(0):
                    some = True
                    break
        if not some:
            raise Error("ValueError: The sample weights for validation set are all zero, consider using a different "
                + "random state.")
    return n_val


def _steps_per_epoch(p: List[Float64], k: Int, n: Int) -> Int:
    """The t steps one epoch takes on the fit's path (x_linear/sgd.mojo): n on the per-sample path and on the
    summed minibatch (t counts rows), else one per minibatch."""
    var batch = sgd_batch(Int(p[10]), k, n)
    if not sgd_mb_on(batch, k, Int(p[3])) or p[11] != 0.0:
        return n
    return (n + batch - 1) // max(batch, 1)


def _fit(slot: _SlotP, call: _CallP, partial: Bool = False) raises:
    """One `_sgd_fit`: the request words of `_xl_sgd_build` over the target
    words [targets (class codes as float32; SGDOneClassSVM zeros) | sample
    weights | the warm start's words], the class-weight step first when
    class_weight='balanced'. Result words: [coef (P x d) | intercept (P) |
    n_iter | overflow flag], P = classes for a multiclass classifier, else 1.
    `partial` (MEMBER_OP_PARTIAL_FIT, scikit-learn's partial_fit): one epoch
    from the fitted state's words, t and epoch base (`_start_words`)."""
    var estimator = _name(slot)
    var kind = _kind(slot)
    _whole(call, estimator)
    # fit_predict (SGDOneClassSVM, OutlierMixin's fit then predict): the fit writes the training rows' codes to dst
    var fit_predict = call[].fit_output == MEMBER_OP_PREDICT and kind == SGD_MEMBER_ONE_CLASS and not partial
    if call[].fit_output != 0 and not fit_predict:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, "X", estimator)
    var n = call[].x.rows
    var d = call[].x.cols
    var k = 0
    if _classifier(kind):
        k = call[].classes
        # MEMBER_CODES_ADMITTED (lane typed-core-L1 wave 4g): the public door
        # encoded the codes and refused one class; these two repeats are skipped.
        if (call[].flags & MEMBER_CODES_ADMITTED) == 0:
            _codes_view(call[].y, n, "y", estimator)
            if k < 2:
                raise Error("mojolearn " + estimator + ": y has one class")
    elif kind == SGD_MEMBER_ONE_CLASS:
        k = 1
    else:
        _dense(call[].y, "y", estimator)
        if call[].y.cols != 1:
            raise Error("ValueError: a " + estimator + " member fits one target column")
        if call[].y.rows != n:
            raise Error("ValueError: X and y have different numbers of rows")
    var has_sw = 0
    if call[].weights.rows > 0:
        if not _weighted(kind):
            raise Error("TypeError: " + estimator + ".fit() takes no sample_weight")
        _dense(call[].weights, "sample_weight", estimator)
        if call[].weights.rows != n or call[].weights.cols != 1:
            raise Error("ValueError: sample_weight and X have different numbers of rows")
        has_sw = 1
    var p = slot[].params.copy()
    var problems = k if k > 2 else 1
    if partial and _classifier(kind) and ((call[].flags & MEMBER_CW_GIVEN_BALANCED) != 0
            or ((call[].flags & MEMBER_CW_GIVEN) == 0 and p[18] == 1.0)):
        # scikit-learn's partial_fit refusal (a batch's class counts are not the data's), before the state is touched
        raise Error("ValueError: class_weight 'balanced' is not supported for partial_fit. In order to use "
            + "'balanced' weights, use compute_class_weight('balanced', classes=classes, y=y). In place of y you "
            + "can use a large enough sample of the full training set target to properly estimate the class "
            + "frequency distributions. Pass the resulting weights as the class_weight parameter.")
    # AVERAGED SGD AND EARLY STOPPING (x_linear/sgd.mojo, lane w698): the option words, read once per fit. The average's
    # start is a sample count (an Int32 word of the request)
    var avg_a = Int(min(max(fit_option(call, SGD_FIT_OPTION_AVERAGE), 0.0), 2147483647.0))
    var early = history_asked(call, SGD_FIT_OPTION_EARLY)
    if early and partial:
        raise Error("ValueError: early_stopping should be False with partial_fit")
    var order = List[Int32]()
    var n_val = 0
    # (lane w1090c) y and the weights in slots (negative words: `member_handoff_enter`). (lane w1090e) early_stopping's
    # split is made where they lie too (`_validation_order`: the draw reads no label; a classifier's classes are counted
    # and its held-out rows found on the device, the held-out rows' weights tested there), so neither comes home: the
    # split's row numbers do, which the block below holds as its order words
    if early:
        n_val = _validation_order(call, n, _classifier(kind), k, has_sw == 1, p, order)
    # THE WARM START (x_linear/sgd.mojo, lane w520-s1): its words, first t and epoch base, read before the state
    # forgets its fit; a full fit restarts t at 1 (scikit-learn's `_fit`: "Clear iteration count")
    var start = List[Float32]()
    var warm = _start_words(slot, call, partial, problems, d, k, avg_a > 0, start)
    if warm and avg_a > 0:
        _average_start(slot, partial, problems, d, start)
    var t0 = slot[].steps_t if (partial and warm) else 1
    var epoch_base = slot[].epochs_seen if (partial and warm) else 0
    var prior_t = slot[].scalars[1] if (partial and warm and len(slot[].scalars) >= 2) else 1.0
    var start_words = len(start) if warm else 0
    slot[].forget()
    # [targets | weights | start words | early stopping's order words]: one join copy, as `_xl_with_weights`
    # (a regressor with none of the last three reads y in place).
    var parts = List[Float32]()
    var y = call[].y.data
    var y_words = n * (1 + has_sw)
    # THE BLOCK ON THE DEVICE (lane w1090c): with y or the weights in a slot the same block is laid out there
    # (`member_handoff_block`: the class codes as float32 by a launch, `_codes_f32`'s cast a row; the targets and the
    # weights device to device; the start words from host memory), and the entry reads its word (x_linear/device.mojo
    # `fold_x_fill_at`, `_sgd_block_host`). A regressor with nothing behind its targets reads them in place, as before
    var there = ((call[].y.data < 0 or (has_sw == 1 and call[].weights.data < 0))
                 and (_classifier(kind) or has_sw == 1 or warm or early))
    var block = MemberLeft(MemberHandoff())
    var codes_held = List[Float32]()
    if there:
        var laid = MemberBlockParts()
        if _classifier(kind):
            if call[].y.data < 0:
                laid.ints(fold_x_slot(call[].y.data), n)
            else:
                codes_held = List[Float32](unsafe_uninit_length=max(n, 1))
                _codes_f32(call[].y.data, Int(codes_held.unsafe_ptr()), n)
                laid.host(Int(codes_held.unsafe_ptr()), n)
        elif kind == SGD_MEMBER_ONE_CLASS:
            laid.zeros(n)
        else:
            laid.words_at(call[].y.data, n)
        if has_sw == 1:
            laid.words_at(call[].weights.data, n)
        if warm:
            laid.host(Int(start.unsafe_ptr()), start_words)
        if early:
            # (lane w1090e) early stopping's order words behind them, four bytes a row from host memory, as the host join
            # lays them (`_sgd_block_host` reads the words behind the targets and the weights)
            laid.host(Int(order.unsafe_ptr()), n)
        block = MemberLeft(member_handoff_block(call[].route, laid))
        y = member_x_word(block.slot.view())
        y_words = laid.total
        # read through their addresses by the block's uploads, which waited (audit regen56: `start` was last named where its
        # address was taken, so a warm start's words were freed before the block copied them)
        _ = len(codes_held)
        _ = len(start)
    elif _classifier(kind) or kind == SGD_MEMBER_ONE_CLASS or has_sw == 1 or warm or early:
        # SGDOneClassSVM's targets are zeros; every other kind writes each
        # word below, so its join is unfilled (the door's `_xl_join` over
        # `admitted_storage_native`, fx-rows 2026-11-18: no zero pass).
        y_words += start_words + len(order)
        if kind == SGD_MEMBER_ONE_CLASS:
            parts = List[Float32](length=max(y_words, 1), fill=0.0)
        else:
            parts = List[Float32](unsafe_uninit_length=max(y_words, 1))
        y = Int(parts.unsafe_ptr())
        if _classifier(kind):
            _codes_f32(call[].y.data, y, n)
        elif kind != SGD_MEMBER_ONE_CLASS:
            unsafe_memcpy(dest=parts.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].y.data), count=n)
        if has_sw == 1:
            unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(n), src=_F32P(unsafe_from_address=call[].weights.data), count=n)
        if warm:
            unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(n * (1 + has_sw)), src=start.unsafe_ptr(), count=start_words)
        if early:
            unsafe_memcpy(dest=_I32P(unsafe_from_address=Int(parts.unsafe_ptr().unsafe_offset(n * (1 + has_sw)).unsafe_offset(start_words))),
                          src=order.unsafe_ptr(), count=n)
    # word 18: 1 'balanced', 2 a dict (its table in the tail; lane mf-adm3).
    # MEMBER_CW_GIVEN (lane typed-core-L1 wave 4g): the public door's own
    # class-weight table (`xl_class_weights_unpack`) in call.y_given, read where
    # it lies, in place of word 18 and its tail.
    var given_cw = _classifier(kind) and (call[].flags & MEMBER_CW_GIVEN) != 0
    var weighted_classes = _classifier(kind) and (p[18] != 0.0 or given_cw)
    var balanced = weighted_classes and (((call[].flags & MEMBER_CW_GIVEN_BALANCED) != 0) if given_cw else p[18] == 1.0)
    if given_cw and (not call[].y_given.dense_host(MEMBER_F32) or call[].y_given.rows * call[].y_given.cols != k):
        raise Error("TypeError: a " + estimator + " member reads the given class weights as " + String(k)
            + " host float32 words")
    # partial_fit: one epoch (scikit-learn's max_iter=1; the stopping words cannot cut one epoch short)
    var max_iter = 1 if partial else Int(p[5])
    # store_history (lane w530-t11): one read of the option per fit; the result words then carry the history block
    # (x_linear/sgd_loop_words.mojo), the request's int word 17 says so
    var keep = (not partial) and history_asked(call, SGD_FIT_OPTION_HISTORY)
    var ip: List[Int] = [k, Int(p[1]), Int(p[2]), Int(p[3]), Int(p[4]), max_iter, Int(p[6]), Int(p[7]), Int(p[8]),
        Int(p[9]), has_sw, 1 if weighted_classes else 0, Int(p[10]), Int(p[11]), 1 if warm else 0, t0, epoch_base,
        1 if keep else 0, avg_a, Int(prior_t), n_val]
    var fp: List[Float64] = [p[12], p[13], p[14], p[15], p[16], p[17]]
    # the SGD result tail (x_linear/sgd_loop_words.mojo): n_iter, status, the
    # loop-time words; a member reads n_iter and status only
    var n_out = sgd_result_words(problems, d, max_iter if keep else 0, avg_a > 0)
    var result = List[Float32](length=n_out, fill=0.0)
    var request = XlFitRequest(call[].route.entry.call, ALGO_SGD, call[].x.data, n * d, n, d, y, y_words,
        ip^, fp^, n_out, problems * (n + d + 1), problems * n, Int(result.unsafe_ptr()), False, 0, 0, 0)
    if weighted_classes:
        # 'balanced': the class-weight step writes the k weights the fit
        # takes as its last float parameters (`xl_class_fit_run`); a dict:
        # the step reads its k float32 words (the door's
        # `xl_class_weights_unpack` words, read at UNPACK).
        var class_weight = List[Float32]()
        var table = call[].y_given.data
        if not given_cw:
            class_weight = List[Float32](length=k, fill=1.0)
            if not balanced:
                class_weight = member_cw_table_f32(p, SGD_MEMBER_PARAMS, k, "class_weight contains labels absent from y")
            table = Int(class_weight.unsafe_ptr())
        var prep = XlClassPrepRequest(True, call[].y.data, 0, table, 0, n, k, balanced, False)
        _ = xl_class_fit_run(request, prep)
        _ = class_weight^
    else:
        _ = xl_fit_run(request)
    _ = parts^
    _ = block^  # the block's slot, read by the fit through its word
    _ = len(order)  # (its words were uploaded into the block, which waited, or copied into `parts`)
    if result[sgd_n_iter_word(problems, d) + 1] != 0.0:
        raise Error("Floating-point under-/overflow occurred. Scaling input data with "
            + "StandardScaler or MinMaxScaler might help.")
    var n_iter = Int(result[sgd_n_iter_word(problems, d)])
    # the public door's `fit_loop_` words (x_linear/sgd_loop_words.mojo), kept
    # for its PACK: two words per fit, no copy of the result
    var loop = sgd_fit_loop(FP(unsafe_from_address=Int(result.unsafe_ptr())), problems, d)
    var record = List[Float32](length=problems * d + problems, fill=0.0)
    unsafe_memcpy(dest=record.unsafe_ptr(), src=result.unsafe_ptr(), count=problems * d + problems)
    if avg_a > 0:
        _averages_from(slot, result, record, problems, d, sgd_avg_word(problems, d, max_iter if keep else 0))
    _keep(slot, record^, problems, d, k if _classifier(kind) else 0)
    # t_ as scikit-learn counts it: 1 + n_iter_ * n_samples after a fit, += n_iter_ * n_samples per partial_fit;
    # the kernel's own t and the epochs seen carry the next partial_fit's start (THE WARM START)
    slot[].steps_t = t0 + n_iter * _steps_per_epoch(p, k, n)
    slot[].epochs_seen = epoch_base + n_iter
    slot[].scalars = [Float64(n_iter), prior_t + Float64(n_iter * n), Float64(slot[].steps_t),
        Float64(slot[].epochs_seen)]
    slot[].loop = [Float64(loop.iterations), loop.milliseconds()]
    if keep:
        _history_from(slot, result, problems, d, max_iter, k if _classifier(kind) else 0)
    slot[].fitted = True
    if fit_predict:
        # SGDOneClassSVM.fit_predict: the training rows' +1 / -1 codes (`_predict`'s body on the fitted state)
        _codes_view(call[].dst, n, "the prediction buffer", estimator)
        _codes_into(slot, call, call[].dst.data)


def _averages_from(slot: _SlotP, result: List[Float32], mut record: List[Float32], problems: Int, d: Int, at: Int):
    """average (lane w698): keep the last iterate (`record` as it comes) and the result's average block (at `at`,
    x_linear/sgd_loop_words.mojo `sgd_avg_word`) for the next partial_fit, then serve the averages: problem c's words of
    `record` become its averaged ones once its sample count reached the average's start (its started word;
    scikit-learn's `average <= t_ - 1`). Once per fit: word copies of a coef block."""
    var words = problems * d + problems
    var both = List[Float32](length=2 * words, fill=Float32(0))
    unsafe_memcpy(dest=both.unsafe_ptr(), src=record.unsafe_ptr(), count=words)
    unsafe_memcpy(dest=both.unsafe_ptr().unsafe_offset(words), src=result.unsafe_ptr().unsafe_offset(at), count=words)
    slot[].averaging = both^
    for c in range(problems):  # driver-loop: over the fit's problems (one-vs-rest), one coef row each
        if result[at + words + c] != Float32(0):
            unsafe_memcpy(dest=record.unsafe_ptr().unsafe_offset(c * d), src=result.unsafe_ptr().unsafe_offset(at).unsafe_offset(c * d), count=d)
            record[problems * d + c] = result[at + problems * d + c]


def _history_from(slot: _SlotP, result: List[Float32], problems: Int, d: Int, epochs: Int, classes: Int):
    """store_history (lane w530-t11): the result's history block (x_linear/sgd_loop_words.mojo: per problem
    [count | values]) as the state's FitHistory, one row per recorded epoch: [mean objective, or with early_stopping the
    held-out score] (a regressor,
    SGDOneClassSVM) or [mean objective, class index] (a classifier: each one-vs-rest problem's rows in turn, the
    classes_ index it separates; one problem, for classes_[1], with two classes). Once per fit that asked."""
    var base = sgd_history_word(problems, d)
    slot[].history.begin(1, problems * epochs)
    for c in range(problems):  # driver-loop: over the fit's problems (one-vs-rest), each block read once
        var at = base + c * (1 + epochs)
        var count = min(Int(result[at]), epochs)
        for e in range(count):  # small-loop(the recorded epochs of one problem, once per fit)
            slot[].history.add(Float64(result[at + 1 + e]))
        if classes > 0:
            slot[].history.end_group()
    if classes > 0:
        slot[].history.finish_groups(1 if classes == 2 else 0)


def _keep(slot: _SlotP, var record: List[Float32], outputs: Int, d: Int, classes: Int):
    """Hold the fit's [coef (T x d) | intercept (T)] words (the words the
    public coef_ / intercept_ (offset_) views publish) and build the
    decision block (T rows of [coef | intercept]) from them once, for the
    callers that publish no views; SGDOneClassSVM's block holds -offset and
    its raw-score block 0."""
    slot[].block = List[Float32](length=outputs * (d + 1), fill=0.0)
    xl_run_block(Int(slot[].block.unsafe_ptr()), Int(record.unsafe_ptr()), Int(record.unsafe_ptr()) + 4 * outputs * d,
        outputs, d)
    if _kind(slot) == SGD_MEMBER_ONE_CLASS:
        # `Array.from_list([-offset], '<f4')` of the own doors
        slot[].block[d] = -record[d]
        slot[].plain = slot[].block.copy()
        slot[].plain[d] = 0.0
    slot[].record = record^
    slot[].outputs = outputs
    slot[].features = d
    slot[].classes = classes


def _block_now(slot: _SlotP, call: _CallP, mut scratch: List[Float32], raw: Bool = False) -> Int:
    """The address of THIS call's decision block (T rows of [coef |
    intercept]). Without SGD_MEMBER_VIEWS_READ: the block kept at fit (`raw`:
    `plain`), no work. With it (the public doors): read from the held
    record, the words the public coef_ and
    intercept_ / offset_ views publish, so an in-place write to those views
    reaches the next decision as it reached the old door, which built the
    block from coef_ / intercept_ on every call (f2ed0dbf1e
    bindings/x_linear_common_unpack.mojo `_xl_block`). One decision row (a
    regressor, a binary classifier): the record IS the block ([coef d |
    intercept 1]), no copy. T > 1 rows: the block built into `scratch`, the
    old door's per-call T x (d + 1) copy. SGDOneClassSVM: [coef | -offset]
    (`raw`: [coef | 0], score_samples), the old door's per-call
    `Array.from_list([-offset], '<f4')` block. Lane R2-LIN: the block kept at
    fit, read by the public doors since 8b693c1bca, hid such writes."""
    if (call[].flags & SGD_MEMBER_VIEWS_READ) == 0:
        return Int(slot[].plain.unsafe_ptr()) if raw else Int(slot[].block.unsafe_ptr())
    var outputs = slot[].outputs
    var d = slot[].features
    var words = Int(slot[].record.unsafe_ptr())
    var one_class = _kind(slot) == SGD_MEMBER_ONE_CLASS
    if outputs == 1 and not one_class:
        return words
    scratch = List[Float32](unsafe_uninit_length=outputs * (d + 1))
    xl_run_block(Int(scratch.unsafe_ptr()), words, words + 4 * outputs * d, outputs, d)
    if one_class:
        scratch[d] = Float32(0.0) if raw else -slot[].record[d]
    return Int(scratch.unsafe_ptr())


def _query(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
            + " is expecting " + String(slot[].features) + " features as input.")


def _scores_into(slot: _SlotP, call: _CallP, dst: Int, raw: Bool = False) raises:
    """float32 X @ coef + intercept of each row and decision row (`raw`:
    SGDOneClassSVM's X @ coef, `_block_now`)."""
    if call[].x.rows == 0:
        return
    var scratch = List[Float32]()
    var block = _block_now(slot, call, scratch, raw)
    # MEMBER_X_UNTESTED (lane typed-core-L1 wave 4g): the public door deferred
    # X's finite test to this decision entry (`_xl_status`): one status word
    # only then, the same refusal after (`xl_run_status_refuse`).
    var status = List[Int32]()
    var status_at = 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        status = List[Int32](length=1, fill=0)
        status_at = Int(status.unsafe_ptr())
    xl_decision_run(XlDecisionRequest(call[].route.entry.call, XL_OP_DECISION, call[].x.data, block, dst,
        call[].x.rows, call[].x.cols, slot[].outputs, LINK_IDENTITY, True, 0, 0, 0, status_at))
    _ = len(scratch)
    xl_run_status_refuse(status_at, _name(slot))
    _ = len(status)


def _codes_into(slot: _SlotP, call: _CallP, dst: Int) raises:
    """Each row's int32 code: a classifier's class (strict: code 1 only
    when a binary score is > 0), SGDOneClassSVM's +1 / -1 (>= 0)."""
    if call[].x.rows == 0:
        return
    var one_class = _kind(slot) == SGD_MEMBER_ONE_CLASS
    var status = List[Int32]()
    var status_at = 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        status = List[Int32](length=1, fill=0)
        status_at = Int(status.unsafe_ptr())
    var scratch = List[Float32]()
    xl_decision_run(XlDecisionRequest(call[].route.entry.call, XL_OP_DECISION_CODES, call[].x.data,
        _block_now(slot, call, scratch), dst, call[].x.rows, call[].x.cols, slot[].outputs, LINK_IDENTITY,
        not one_class, -1 if one_class else 0, 1, 0, status_at))
    _ = len(scratch)
    xl_run_status_refuse(status_at, _name(slot))
    _ = len(status)


def _one_column(slot: _SlotP, call: _CallP, what: String) raises:
    _dense(call[].dst, what, _name(slot))
    if call[].dst.rows != call[].x.rows or call[].dst.cols != 1:
        raise Error("ValueError: " + what + " holds one value per row of X")


def _predict(slot: _SlotP, call: _CallP) raises:
    _query(slot, call)
    var kind = _kind(slot)
    if _classifier(kind) or kind == SGD_MEMBER_ONE_CLASS:
        _codes_view(call[].dst, call[].x.rows, "the prediction buffer", _name(slot))
        _codes_into(slot, call, call[].dst.data)
        return
    _one_column(slot, call, "the prediction buffer")
    _scores_into(slot, call, call[].dst.data)


def _decision(slot: _SlotP, call: _CallP) raises:
    var kind = _kind(slot)
    if not _classifier(kind) and kind != SGD_MEMBER_ONE_CLASS:
        member_unsupported(_name(slot), MEMBER_OP_DECISION)
    _query(slot, call)
    _dense(call[].dst, "the decision buffer", _name(slot))
    if call[].dst.rows != call[].x.rows or call[].dst.cols != slot[].outputs:
        raise Error("ValueError: the decision buffer holds " + String(slot[].outputs) + " scores per row of X")
    _scores_into(slot, call, call[].dst.data)


def _score_samples(slot: _SlotP, call: _CallP) raises:
    if _kind(slot) != SGD_MEMBER_ONE_CLASS:
        member_unsupported(_name(slot), MEMBER_OP_SCORE_SAMPLES)
    _query(slot, call)
    _one_column(slot, call, "the score buffer")
    _scores_into(slot, call, call[].dst.data, True)


def _proba(slot: _SlotP, call: _CallP) raises:
    """SGDClassifier.predict_proba (loss='log_loss'): the decision and its
    row link in one call (XL_OP_DECISION_ROWS, LINK_SIGMOID, ROWS_SGD_PROBA),
    rows x classes."""
    if _kind(slot) != SGD_MEMBER_CLASSIFIER:
        member_unsupported(_name(slot), MEMBER_OP_PREDICT_PROBA)
    if (call[].flags & SGD_MEMBER_PROBA_ASKED) == 0 and slot[].params[19] == 0.0:
        raise Error("AttributeError: probability estimates are not available for this SGDClassifier's loss "
            + "(only loss='log_loss')")
    _query(slot, call)
    var width = 2 if slot[].outputs == 1 else slot[].outputs
    _dense(call[].dst, "the probability buffer", _name(slot))
    if call[].dst.rows != call[].x.rows or call[].dst.cols != width:
        raise Error("ValueError: the probability buffer holds " + String(width) + " values per row of X")
    if call[].x.rows == 0:
        return
    # (a query code is never written beside `call[].flags` in one expression: tools/ops/check_hand_numbers.py)
    var log_query = call[].block == SGD_QUERY_LOG
    if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and log_query:
        # predict_log_proba (lane w520-s1; core/schema/sgd.json "query": 1): `_log_proba_rows`, never log of the
        # float32 probabilities (lane w696)
        _log_proba_rows(slot, call, width)
        return
    var status = List[Int32]()
    var status_at = 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        status = List[Int32](length=1, fill=0)
        status_at = Int(status.unsafe_ptr())
    var scratch = List[Float32]()
    xl_decision_run(XlDecisionRequest(call[].route.entry.call, XL_OP_DECISION_ROWS, call[].x.data,
        _block_now(slot, call, scratch), call[].dst.data, call[].x.rows, call[].x.cols, slot[].outputs, LINK_SIGMOID,
        False, 0, 0, ROWS_SGD_PROBA, status_at))
    _ = len(scratch)
    xl_run_status_refuse(status_at, _name(slot))
    _ = len(status)


def _log_proba_rows(slot: _SlotP, call: _CallP, width: Int) raises:
    """SGDClassifier.predict_log_proba (loss='log_loss'): scikit-learn's np.log(predict_proba) of its float64
    expit(decision) (and, with more classes, the one-vs-rest rows normalized to sum one), written from the float32
    decision rows in its stable form: two classes [-softplus(d), -softplus(-d)] (log(1 - p), log p); more classes
    log sigmoid(d_k) - log sum_j sigmoid(d_j) by the row's log-sum-exp. Lane w696 (audit of lane w694's smoke
    relaxation, 7d6a9be9bb): the log of the float32 probability was -inf wherever float32 expit underflows (a decision
    below about -88), where scikit-learn's float64 answer is a finite number near the decision; the C smoke now refuses
    -inf again. One decision call (`_scores_into`) and one parallel pass over the rows; bits change (predict_log_proba
    only; predict_proba is the fused route's as before)."""
    var k = slot[].outputs
    var n = call[].x.rows
    var scores = List[Float32](length=n * k, fill=Float32(0))
    _scores_into(slot, call, Int(scores.unsafe_ptr()))
    var src = Int(scores.unsafe_ptr())
    var dst = call[].dst.data
    var tasks = host_predict_task_count_work(n, n * width)
    var chunk = host_predict_chunk(n, tasks)

    def task(worker: Int) {imm chunk, imm src, imm dst, imm n, imm k}:
        var d = _F32P(unsafe_from_address=src)
        var o = _F32P(unsafe_from_address=dst)
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        for r in range(begin, end):  # the rows are independent: the same words in any split
            if k == 1:
                o[unsafe_offset=2 * r] = -_softplus(d[unsafe_offset=r])
                o[unsafe_offset=2 * r + 1] = -_softplus(-d[unsafe_offset=r])
                continue
            var top = Float32(0)
            for c in range(k):  # small-loop(one row's classes)
                var lp = -_softplus(-d[unsafe_offset=r * k + c])
                o[unsafe_offset=r * k + c] = lp
                if c == 0 or lp > top:
                    top = lp
            var total = Float32(0)
            for c in range(k):  # small-loop(one row's classes, in class order)
                total = fa(total, fexp(fs(o[unsafe_offset=r * k + c], top)))
            var lse = fa(top, flog(total))
            for c in range(k):  # small-loop(one row's classes)
                o[unsafe_offset=r * k + c] = fs(o[unsafe_offset=r * k + c], lse)

    host_parallelize(task, tasks)
    _ = len(scores)  # read through its address by the tasks above (AGENTS.md part 6)


def _score(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    var kind = _kind(slot)
    if kind == SGD_MEMBER_ONE_CLASS:
        member_unsupported(estimator, MEMBER_OP_SCORE)
    _query(slot, call)
    var weights = member_score_weights(call, estimator)
    var rows = call[].x.rows
    if not _classifier(kind):
        _dense(call[].y, "y", estimator)
        if call[].y.cols != 1 or call[].y.rows != rows:
            raise Error("ValueError: y must be 1-D with one entry per row of X")
        var prediction = List[Float32](length=max(rows, 1), fill=0.0)
        _scores_into(slot, call, Int(prediction.unsafe_ptr()))
        # the library's one R^2 body, float64 (metricsfn/member_score.mojo)
        call[].value = seam_score_r2_weighted(call[].y.data, Int(prediction.unsafe_ptr()), rows, 1, weights)
        _ = len(prediction)  # read through its address above
        return
    _codes_view(call[].y, rows, "y", estimator)
    if rows == 0:
        raise Error("ValueError: Found array with 0 sample(s) while a minimum of 1 is required.")
    var predicted = List[Int32](length=rows, fill=0)
    _codes_into(slot, call, Int(predicted.unsafe_ptr()))
    if weights != 0:
        call[].value = seam_score_accuracy_weighted(call[].y.data, Int(predicted.unsafe_ptr()), rows, slot[].classes, weights)
    else:
        call[].value = seam_score_accuracy(call[].y.data, Int(predicted.unsafe_ptr()), rows)
    _ = len(predicted)  # read through its address above


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block, owned by the slot until its next fit,
    import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    var averaged = 1 if len(slot[].averaging) > 0 else 0  # an averaged fit's own block (lane w698), before the history
    var count = 3 + averaged + history_walk_count(slot[].history)  # a kept history is the walk's last (lane w530-t11)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member state has " + String(count) + " fitted blocks")
        block = MEMBER_BLOCK_COEF if block == 0 else (MEMBER_BLOCK_INTERCEPT if block == 1 else (
            MEMBER_BLOCK_SCALARS if block == 2 else (SGD_MEMBER_BLOCK_AVERAGE if block == 3 and averaged == 1
            else MEMBER_BLOCK_HISTORY)))
    if block == MEMBER_BLOCK_HISTORY:
        history_export(slot[].history, call)  # store_history's rows; rows 0 without it (history_ None)
        call[].out_cols = count
        call[].classes = slot[].classes
        return
    var words = Int(slot[].record.unsafe_ptr())
    if block == MEMBER_BLOCK_COEF:
        call[].dst = MemberMatrix(words, slot[].outputs, slot[].features)
    elif block == MEMBER_BLOCK_INTERCEPT:
        call[].dst = MemberMatrix(words + 4 * slot[].outputs * slot[].features, 1, slot[].outputs)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == SGD_MEMBER_BLOCK_AVERAGE and averaged == 1:
        call[].dst = MemberMatrix(Int(slot[].averaging.unsafe_ptr()), 2, len(slot[].averaging) // 2)
    elif block == SGD_MEMBER_BLOCK_FIT_LOOP:
        if len(slot[].loop) != 2:
            # a loaded state ran no fit loop: scikit-learn's words for an attribute it does not have
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'fit_loop_'")
        call[].dst = MemberMatrix(Int(slot[].loop.unsafe_ptr()), 1, 2, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member state holds no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count
    call[].classes = slot[].classes


def _import(slot: _SlotP, call: _CallP) raises:
    """COEF (T x features), INTERCEPT (1 x T) and SCALARS [n_iter_, t_],
    then DONE (with `call.classes` for a classifier). The walk's first block
    (coef_) forgets a history and an average; a saved one comes after (SGD_MEMBER_BLOCK_AVERAGE, MEMBER_BLOCK_HISTORY)."""
    var estimator = _name(slot)
    var kind = _kind(slot)
    if call[].block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)
    elif call[].block == SGD_MEMBER_BLOCK_AVERAGE:
        _dense(call[].x, "a fitted block", estimator)
        slot[].fitted = False
        slot[].averaging = List[Float32](length=call[].x.rows * call[].x.cols, fill=Float32(0))
        unsafe_memcpy(dest=slot[].averaging.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data),
                      count=call[].x.rows * call[].x.cols)
    elif call[].block == MEMBER_BLOCK_COEF or call[].block == MEMBER_BLOCK_INTERCEPT:
        _dense(call[].x, "a fitted block", estimator)
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        if call[].block == MEMBER_BLOCK_COEF:
            # a 1-D coef_ (regressors, SGDOneClassSVM) is one row
            slot[].outputs = call[].x.rows if _classifier(kind) else 1
            slot[].features = count // slot[].outputs if slot[].outputs > 0 else 0
            slot[].block = words^
            slot[].history.clear()  # the walk's first block: a model saved without a history keeps none
            slot[].averaging = List[Float32]()  # nor an average
        else:
            slot[].staged = words^
    elif call[].block == MEMBER_BLOCK_SCALARS:
        var given = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or (given != 2 and given != 4):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is 4 (or its first 2) host float64 words "
                + "[n_iter_, t_, the kernel's t, the epochs seen]")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=given, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=given)
        if given == 2:
            # a caller's own two words: the kernel's t is t_ on the per-sample and summed paths, and one fit's epochs
            slot[].scalars.append(max(slot[].scalars[1], 1.0))
            slot[].scalars.append(max(slot[].scalars[0], 0.0))
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member imports no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var outputs = slot[].outputs
    var d = slot[].features
    if outputs < 1 or len(slot[].block) != outputs * d or len(slot[].staged) != outputs or len(slot[].scalars) != 4:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its coefficient (T x features), "
            + "intercept (1 x T) and scalars blocks")
    if len(slot[].averaging) != 0 and len(slot[].averaging) != 2 * (outputs * d + outputs):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state's average block is 2 x " + String(outputs * d + outputs)
            + " words, got " + String(len(slot[].averaging)))
    var classes = 0
    if _classifier(kind):
        classes = call[].classes
        if classes < 2 or (1 if classes == 2 else classes) != outputs:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " state of " + String(outputs) + " decision rows needs its "
                + "class count at import")
    var record = List[Float32](length=outputs * d + outputs, fill=0.0)
    unsafe_memcpy(dest=record.unsafe_ptr(), src=slot[].block.unsafe_ptr(), count=outputs * d)
    unsafe_memcpy(dest=record.unsafe_ptr().unsafe_offset(outputs * d), src=slot[].staged.unsafe_ptr(), count=outputs)
    slot[].staged = List[Float32]()
    slot[].loop = List[Float64]()
    _keep(slot, record^, outputs, d, classes)
    # a loaded state's partial_fit continues from the kernel's t and the epochs the original saw (THE WARM START): the
    # minibatch schedule counts batches, not t_'s rows, and the order's key counts every partial_fit
    slot[].steps_t = max(Int(slot[].scalars[2]), 1)
    slot[].epochs_seen = max(Int(slot[].scalars[3]), 0)
    slot[].fitted = True


def _sgd_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # A live state answers for its kind and settings; without one the
        # NEW words do when given (kind-exact, item 17), else the union.
        var bits: Int
        var takes_weights = True  # (the kind's fit takes sample_weight: `_weighted`)
        if call[].state == 0:
            if not call[].params or call[].param_count < SGD_MEMBER_PARAMS:
                return _capabilities(-1, True)
            var words = _F64P(unsafe_from_address=call[].params)
            bits = _capabilities(Int(words[unsafe_offset=0]), words[unsafe_offset=19] != 0.0)
            takes_weights = _weighted(Int(words[unsafe_offset=0]))
        else:
            var asked = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            bits = _capabilities(_kind(asked), asked[].params[19] != 0.0)
            takes_weights = _weighted(_kind(asked))
            if _classifier(_kind(asked)):  # (predict is `decision_code_row` of decision_function's words: `_codes_into`)
                bits |= MEMBER_CODES_OF_DECISION
        # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-linear2):
        # the x_linear fit (ALGO_SGD) and decision operations of an image
        # with XL_HAS_SLOT_X read THE FOLD X WORD; `_fold_op`.
        if _route_slot_x(call):
            bits |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            # THE DEVICE HAND-OFF (lane w29-device-io): the same operations read a hand-off X (core/member_device_io
            # .mojo `member_handoff_enter`, below)
            # and the decision operations leave their scores or probabilities in a hand-off dst (lane w1041)
            bits |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
            # (lane w1090c) a fit reads its y in a slot too, and a kind whose fit takes weights its sample weights: the
            # target block is laid out on the device (`_fit`)
            bits |= MEMBER_DEVICE_Y_FIT | (MEMBER_DEVICE_W_FIT if takes_weights else 0)
        return bits
    if operation == MEMBER_OP_NEW:
        if not call[].params or call[].param_count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SGD member takes its kind as parameter word 0")
        var words = _F64P(unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        if Float64(kind) != words[unsafe_offset=0] or kind < 0 or kind > SGD_MEMBER_ONE_CLASS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown SGD member kind")
        # twenty words; a classifier with a dict class_weight (word 18 = 2):
        # and its class-weight tail (lane mf-adm3)
        var count = call[].param_count
        if count != SGD_MEMBER_PARAMS and (not _classifier(kind) or words[unsafe_offset=18] != 2.0
                or count < SGD_MEMBER_PARAMS + MEMBER_CW_HEAD):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SGD member takes " + String(SGD_MEMBER_PARAMS) + " parameters")
        var params = List[Float64](length=count, fill=0.0)
        unsafe_memcpy(dest=params.unsafe_ptr(), src=words, count=count)
        call[].state = _mint(params^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # With a state the state answers; without one the NEW words (the
        # kind) and the caller's class count do (MEMBER-ABI-V2 item 10).
        var asked_kind = -1
        var classes = 0
        if call[].state != 0:
            var held = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            asked_kind = _kind(held)
            classes = held[].classes
        elif call[].params and call[].param_count >= 1:
            asked_kind = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
            classes = call[].classes
        var op = call[].flags
        if asked_kind >= 0:
            # An operation the kind lacks is refused, never sized (proba
            # needs loss='log_loss': word 19).
            var probability = True
            if call[].state != 0:
                probability = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))[].params[19] != 0.0
            elif call[].param_count >= SGD_MEMBER_PARAMS:
                probability = _F64P(unsafe_from_address=call[].params)[unsafe_offset=19] != 0.0
            var can = _capabilities(asked_kind, probability)
            var served = ((op == MEMBER_OP_PREDICT and (can & MEMBER_CAN_PREDICT) != 0)
                or (op == MEMBER_OP_DECISION and (can & MEMBER_CAN_DECISION) != 0)
                or (op == MEMBER_OP_PREDICT_PROBA and (can & MEMBER_CAN_PREDICT_PROBA) != 0)
                or (op == MEMBER_OP_SCORE_SAMPLES and (can & MEMBER_CAN_SCORE_SAMPLES) != 0))
            if not served:
                member_unsupported("an SGD member of kind " + String(asked_kind), op)
        call[].out_cols = 1
        call[].classes = 0
        # Regressor predict, every decision, score_samples and proba:
        # float32; a classifier's or SGDOneClassSVM's predict: int32 codes.
        call[].out_dtype = MEMBER_F32
        if op == MEMBER_OP_PREDICT and asked_kind >= 0 and (_classifier(asked_kind)
                or asked_kind == SGD_MEMBER_ONE_CLASS):
            call[].out_dtype = MEMBER_I32
        elif op == MEMBER_OP_PREDICT and asked_kind < 0:
            call[].out_dtype = MEMBER_DTYPE_UNSAID  # the kind decides (codes or values)
        if asked_kind >= 0 and _classifier(asked_kind):
            call[].classes = classes
            if op == MEMBER_OP_DECISION:
                call[].out_cols = max(1, 1 if classes == 2 else classes)
            elif op == MEMBER_OP_PREDICT_PROBA:
                call[].out_cols = max(1, classes)
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if member_is_handoff(call[].x) and operation != MEMBER_OP_EXPORT and operation != MEMBER_OP_IMPORT:
        # THE DEVICE HAND-OFF (lane w29-device-io): the slot's fold word, read by the entries `_fold_op` feeds
        var saved = member_handoff_enter(call, "SGD")
        try:
            _op(slot, call, operation)
        finally:
            saved.restore(call)
        return 0
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and operation != MEMBER_OP_EXPORT and operation != MEMBER_OP_IMPORT):
        _fold_op(slot, call, operation)
        return 0
    _op(slot, call, operation)
    return 0


def _route_slot_x(call: _CallP) -> Bool:
    """THE FOLD X WORD on this route: a GPU image whose x_linear entry
    reads it (XL_HAS_SLOT_X) and ships the x_prep family store. Asked with
    the capabilities only."""
    if call[].route.device != DEVICE_GPU:
        return False
    if not xl_slot_x_held(call[].route.entry.call):
        return False
    return member_fold_store_ready(call)


def _fold_op(slot: _SlotP, call: _CallP, operation: Int) raises:
    """An operation over the rows `call.row_index` of the WHOLE host X
    (core/member_fold_x.mojo): X resident in the caller's scope, the fold's
    rows taken on the device and read by the x_linear fit and decision
    entries (THE FOLD X WORD); y (values or int32 class codes) and the
    weights are the base's columns taken bitwise through the index on the
    host. Views restored before this returns or raises."""
    var estimator = _name(slot)
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var index = call[].row_index
    var fold = MemberFoldX()
    var host_y = List[UInt64]()
    var host_w = List[UInt64]()
    var failure = String("")
    try:
        member_fold_x_open(call, fold, estimator)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if y.rows > 0 and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PARTIAL_FIT
                or operation == MEMBER_OP_SCORE):
            if not y.dense_host(y.dtype) or y.rows != x.rows:
                raise Error("ValueError: X and y have different numbers of rows")
            call[].y = member_fold_take_into(y, fold, host_y)
        if weights.rows > 0:
            _dense(weights, "sample_weight", estimator)
            if weights.rows != x.rows or weights.cols != 1:
                raise Error("ValueError: sample_weight and X have different numbers of rows")
            call[].weights = member_fold_take_into(weights, fold, host_w)
        call[].row_index = MemberMatrix()
        _op(slot, call, operation)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].weights = weights
    call[].row_index = index
    try:
        member_fold_x_close(fold)
    except close_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a " + estimator + " member's fold slot was not freed: " + String(close_error)
    _ = host_y^
    _ = host_w^
    if failure.byte_length() > 0:
        raise Error(failure)


def _op(slot: _SlotP, call: _CallP, operation: Int) raises:
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PARTIAL_FIT:
        _fit(slot, call, True)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_DECISION:
        _decision(slot, call)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _proba(slot, call)
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        _score_samples(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)


def sgd_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the SGD family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            if left.given:
                var held = _STORE.state(given[].state)
                left.refuse(_name(held), operation == MEMBER_OP_PREDICT
                            and (_classifier(_kind(held)) or _kind(held) == SGD_MEMBER_ONE_CLASS),
                            (given[].flags & MEMBER_FAMILY_QUERY) != 0)
                left.open_slot(given)
            word = _sgd_member(operation, address)
        finally:
            left.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def sgd_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's SGD member entry. One line in the image's
    module initialization, after its operations table is published."""
    member_publish[MEMBER_FAMILY_SGD](mode, vendor, publisher, sgd_member_v2)
