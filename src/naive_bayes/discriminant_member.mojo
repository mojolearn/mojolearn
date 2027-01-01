# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Discriminant family as MEMBERS (core/member_abi.mojo):
LinearDiscriminantAnalysis (kind 0) and QuadraticDiscriminantAnalysis
(kind 1).

One entry, `discriminant_member_v2`, named by the member route rows of both
columns beside the program transport of x_prep/transport_device.mojo or
x_prep/transport_host.mojo. A member runs
the estimator's own x_prep programs: the typed builders the door builds
through (bindings/prep_classify_prog_run.mojo `cls_lda_svd_program`,
`cls_lda_cov_program`, `cls_qda_fit_program`, `cls_lda_transform_program`,
`cls_lda_pair_program`, `cls_score_program`) and the typed run the
NaiveBayes members run (`cls_borrowed_run`) over the transport entry of the
`DeviceRoute` it is handed. Same programs, same stages, same order as the
door: no bit moves. No kernel is touched.

Route slots read: those of core/naive_bayes_member.mojo (`entry` the x_prep
transport entry; `flags` NB_ROUTE_OUT, _SCRATCH, _RANGES, _DEV_STORE,
_TAKE_ROWS, _PROBA64).

MEMBER_OP_NEW parameters (Float64 words, 13 + E + P):
  [0] kind: 0 LinearDiscriminantAnalysis, 1 QuadraticDiscriminantAnalysis
  [1] solver: 0 'svd', 1 'lsqr' (kind 0 only), 2 'eigen'
  [2] shrinkage given 0 / 1 (never with 'svd': refused at admission)
  [3] the shrinkage (-1.0: 'auto')
  [4] tol
  [5] store_covariance 0 / 1
  [6] kind 0: n_components (-1.0: None); kind 1: reg_param
  [7] E: how many NEW words the `covariance_estimator` has (0: None; never with
      'svd' or a shrinkage: refused at admission); [8] its family, [9] its kind
      (naive_bayes/discriminant_schema.mojo)
  [10] R3 work region 0 / 1 (`xprep_r3("work")`)
  [11] reserved, not read (was the retired C04 bit, always 0)
  [12] P: the count of the `priors` parameter (0: priors=None)
  [13 .. 13 + E) the covariance_estimator's own words
  [13 + E .. 13 + E + P) the priors (non-negative: checked at admission; P
      must equal the class count at fit)
A fit with a covariance_estimator fits it on the rows of each class (LDA with
'eigen': on every row too) through core/nested_covariance.mojo and hands its
covariances to the fit program as one record; its notices are this fit's
(MEMBER_BLOCK_NOTICES).

Views: X dense row-major host float32 (finite: the caller's admission tests
it; the programs do not); `y` the class CODES 0..classes-1, one host
column, int32 (read in place) or int64; `call.classes` the class count at
FIT. No sample weights (the estimators take none). PREDICT writes codes,
one column, int32 or int64 as `dst` says. PREDICT_PROBA writes rows x
classes, float64 on a route with NB_ROUTE_PROBA64, else float32. DECISION
writes float32: one column with two classes, else rows x classes.
TRANSFORM (kind 0, solver 'svd' or 'eigen') writes float32 rows x
min(max components, rank); with `call.block` = DA_TRANSFORM_CALLER - solver
(negative), the caller's solver and its width `call.dst.cols` (at most the
features). `call.row_index`, `call.scope` / `call.pin`: as
the NaiveBayes members (THE PIN RULE: the run writes `call.pin_kept`). No
score, no column index, no device-home view. One fit output: LDA's TRANSFORM
(fit_transform: the fit, then TRANSFORM over the same rows into dst).

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), by index; a block
the fitted state does not have exports as an empty view (rows 0) and is not
imported:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, classes, rank, max components]
  1 `DA_BLOCK_MEANS` float32 classes x features (means_)
  2 `DA_BLOCK_PRIORS` 1 x classes (priors_)
  3 `DA_BLOCK_XBAR` 1 x features (LDA xbar_)
  4 `DA_BLOCK_COEF` classes x features (LDA `_coef`)
  5 `DA_BLOCK_INTER` 1 x classes (LDA `_inter`)
  6 `DA_BLOCK_SCAL` features x features (LDA `_scal_full`; not 'lsqr')
  7 `DA_BLOCK_EVR` 1 x max components (LDA explained_variance_ratio_; not 'lsqr')
  8 `DA_BLOCK_COV` LDA features x features (covariance_; 'svd' only when
     stored); QDA classes x features^2 (covariance_, when stored)
  9 `DA_BLOCK_PAIR_COEF` 1 x features (LDA coef_ with two classes)
  10 `DA_BLOCK_PAIR_INTER` 1 x 1 (LDA intercept_ with two classes)
  11 `DA_BLOCK_ROT` classes x features^2 (QDA `_rot`)
  12 `DA_BLOCK_LOGC` 1 x classes (QDA `_logc`)
  13 `DA_BLOCK_ROTATIONS` classes x features^2 (QDA rotations_)
  14 `DA_BLOCK_SCALINGS` classes x features (QDA scalings_)

By NAME only (lane mf-shaprfe, 2026-11-23; the kind's mask has MEMBER_CAN_COEF): LDA's
`MEMBER_BLOCK_COEF` / `MEMBER_BLOCK_INTERCEPT` are its public coef_ / intercept_, the
words of blocks 9 / 10 with two classes, else of blocks 4 / 5 (RFE reads coef_ this way,
bindings/prep_select_run.mojo `rfe_member_importances`). QDA exports neither.

QDA's rank refusal names the class by its CODE (the member has no labels).

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
linear member's store). Serial by nature here: the store's bookkeeping and
the label passes of core/naive_bayes_member.mojo `_fit_views`; the programs
are the family's and run on the route's device.
"""
from std.memory import unsafe_memcpy
from x_prep.prep_classify_prog_run import (
    ClsProgram, ClsBorrowed, ClsDaMode, CLS_NONE, CLS_W_PREDICT, CLS_W_PROBA, CLS_W_LOG, CLS_KIND_LDA, CLS_KIND_QDA,
    CLS_LDA_SVD, CLS_LDA_LSQR, CLS_LDA_EIGEN,
    cls_lda_svd_program, cls_lda_cov_program, cls_lda_transform_program, cls_lda_pair_program, cls_qda_fit_program,
    cls_score_program,
)
# the program run: the prep stack's (seam 502, once per program run; lane untangle2-map)
from x_prep.cls_run_seam import cls_borrowed_run
# lane untangle3 (O7): the route words and row plumbing from their kernel leaf; the fit views stay the NaiveBayes member's
from naive_bayes.nb_route_rows import (
    NB_ROUTE_RANGES, NB_ROUTE_DEV_STORE, NB_ROUTE_PROBA64,
    _Rows, _rows, _x_source, _plain, _copy_out, _run_plan, _route_gathers,
    nb_wide_index,
)
from naive_bayes.naive_bayes_member import _fit_views, _fit_shape
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_ROW_INDEX,
    MEMBER_CAN_SCOPE, MEMBER_GIL_FREE, MEMBER_CAN_COEF, MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_FAMILY_QUERY,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_COLS_ZERO_WIDTH
from core.abi.abi_residency import (
    MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT,
)
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT  # lane w1090
from core.abi.abi_residency import MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM
from core.fold_x_word import fold_x_slot, fold_x_word
from core.member_handed_dst import MemberHandedDst, member_second_there
from core.member_predict_dst import MemberLeft, member_call_at, member_handoff_narrowed
from core.io.io_enter import MemberHanded
from core.io.io_core import (
    MemberHandoff, member_handoff_input, member_handoff_new, member_handoffs_free, member_word_view,
)
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_columns import member_handoff_class_rows, member_handoff_rows_at
from core.host_parallel import host_parallelize, host_widen_index_i64
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.hostptr import read_i32
from core.sparse_typed import group_stable  # the rows of each class, for a covariance_estimator
from core.nested_covariance import NestedCovarianceFit, nested_covariances
from core.arena_cache_run import (
    ARENA_PREFIX_X_PREP, arena_scope_new, arena_scope_close, arena_scope_finalize, arena_scope_store_put,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.abi.abi_core import MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES, MEMBER_SCOPE_NONE
from core.member_notices import MEMBER_NOTICE_WORDS
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from x_prep.blocked import IDN_STATS_BLOCKED, IDN_CLASS_ONEPASS
from x_prep.fam2 import IDN_WDRAW, IDN_PERM_DRAW, IDN_WPICK, IDN_PARTIAL_CODES, IDN_LABEL_INV
from x_prep.gram_blocked import IDN_GRAM_BLOCKED, IDN_GRAM_ROWS

comptime DA_KIND_LDA = 0
comptime DA_KIND_QDA = 1
#: The parameter words before the covariance_estimator's and the priors; word 7 counts the first, word 12 the second.
comptime DA_PARAM_HEAD = 13
comptime DA_W_ESTIMATOR = 7
comptime DA_W_ESTIMATOR_FAMILY = 8
comptime DA_W_ESTIMATOR_KIND = 9
#: `_fit_estimated`'s own resident scope: its floor and its lent pin word, a search's (ensemble/ensemble_member.mojo
#: _SEARCH_SCOPE_MIN_WORDS, _SEARCH_LENT_PIN)
comptime _SCOPE_MIN_WORDS = 1 << 16
comptime _SCOPE_LENT_PIN = 1
comptime DA_SCALARS = 4

comptime DA_BLOCK_MEANS = MEMBER_BLOCK_FAMILY
comptime DA_BLOCK_PRIORS = MEMBER_BLOCK_FAMILY + 1
comptime DA_BLOCK_XBAR = MEMBER_BLOCK_FAMILY + 2
comptime DA_BLOCK_COEF = MEMBER_BLOCK_FAMILY + 3
comptime DA_BLOCK_INTER = MEMBER_BLOCK_FAMILY + 4
comptime DA_BLOCK_SCAL = MEMBER_BLOCK_FAMILY + 5
comptime DA_BLOCK_EVR = MEMBER_BLOCK_FAMILY + 6
comptime DA_BLOCK_COV = MEMBER_BLOCK_FAMILY + 7
comptime DA_BLOCK_PAIR_COEF = MEMBER_BLOCK_FAMILY + 8
comptime DA_BLOCK_PAIR_INTER = MEMBER_BLOCK_FAMILY + 9
comptime DA_BLOCK_ROT = MEMBER_BLOCK_FAMILY + 10
comptime DA_BLOCK_LOGC = MEMBER_BLOCK_FAMILY + 11
comptime DA_BLOCK_ROTATIONS = MEMBER_BLOCK_FAMILY + 12
comptime DA_BLOCK_SCALINGS = MEMBER_BLOCK_FAMILY + 13
#: The family blocks (the scalars block is index 0 before them).
comptime DA_BLOCKS = 14
#: QDA's per-class LIST items, by NAME only (lane parity-main G04, 2026-12-08): origin/main's door published
#: rotations_, scalings_ and covariance_ as Python LISTS of one array per class (bindings/prep_classify_native_door.mojo
#: :1241-1254: d x d, d, d x d), as scikit-learn does. Item k of each is the export block
#: DA_LIST_BASE + DA_LIST_STEP * k + part (part 0 rotations_, 1 scalings_, 2 covariance_): a view of row k of the
#: stored classes x ... block (DA_BLOCK_ROTATIONS / _SCALINGS / _COV), no copy; the schema's "list" attributes
#: (count_at SCALARS word 1, the classes) read them. Never in a MEMBER_BLOCK_BY_INDEX walk (the SAVE walk keeps the
#: whole blocks). Far above every family block and every by-name block of the family.
comptime DA_LIST_BASE = MEMBER_BLOCK_FAMILY + 8192
comptime DA_LIST_STEP = 3

#: Family queries of a PREDICT with MEMBER_FAMILY_QUERY in call.flags
#: (call.block): the door's predict_log_proba (the scoring program's
#: CLS_W_LOG words) and predict_joint_log_proba (its joint log likelihood),
#: rows x classes float32 (lane typed-core-L2, wave 4j; the public door is
#: the caller; default off: no other caller sets the flag).
comptime DA_QUERY_LOG_PROBA = 1
comptime DA_QUERY_JOINT = 2
#: TRANSFORM's family word (call.block): any block >= 0 (every caller before
#: this, a stale EXPORT block included) the state's fitted solver and width;
#: DA_TRANSFORM_CALLER - solver (CLS_LDA_*: -1 'svd', -2 'lsqr', -3 'eigen';
#: no block is negative) the solver the caller read from the estimator's
#: `solver` parameter and the width it read from its `_max_components` /
#: `_rank` (call.dst.cols), per call, as the public door's transform read them
#: (lane typed-core-L2, wave 5; the public door is the caller; default off).
comptime DA_TRANSFORM_CALLER = -1
#: MEMBER_OP_IMPORT, family-local `call.flags` bit read with MEMBER_IMPORT_DONE (wave 6 lane ANC; set only by the
#: LinearDiscriminantAnalysis public queries' hold miss, bindings/member_discriminant_boundary_door.mojo
#: `discriminant_query_state`): A QUERY STATE. Each of LDA's three block groups (`_coef` / `_inter` the scoring,
#: the pair rows the two-class decision, xbar_ / `_scal_full` the transform) is held whole or not at all; a group
#: no query of this call reads may be absent, and then exports empty (the adapter's hold never serves that group's
#: query from this state). Off (fit, every META import): the scoring blocks (and the pair rows with two classes)
#: must be whole, as before. QDA never sets it.
comptime DA_IMPORT_QUERY = 1125899906842624

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct DiscriminantMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var fitted: Bool
    var features: Int
    var classes: Int
    #: The element type `y` had at fit (the type predict answers by default).
    var label_dtype: Int
    var scalars: List[Float64]
    #: The DA_BLOCKS family blocks (an absent block is empty) and their shapes.
    var blocks: List[List[Float32]]
    var block_rows: List[Int]
    var block_cols: List[Int]
    #: the last fit's notice words (its covariance_estimator's: GraphicalLasso cut at max_iter)
    var notices: List[Float64]

    def __init__(out self):
        self.notices = List[Float64]()
        self.words = List[Float64]()
        self.fitted = False
        self.features = 0
        self.classes = 0
        self.label_dtype = MEMBER_I64
        self.scalars = List[Float64]()
        self.blocks = List[List[Float32]]()
        self.block_rows = List[Int]()
        self.block_cols = List[Int]()

    def kind(self) -> Int:
        return Int(self.words[0])

    def solver(self) -> Int:
        return Int(self.words[1])

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.classes = 0
        self.scalars = List[Float64]()
        self.notices = List[Float64]()
        var blocks = List[List[Float32]](capacity=DA_BLOCKS)
        for _ in range(DA_BLOCKS):  # driver-loop: over the family's fourteen fitted blocks
            blocks.append(List[Float32]())
        self.blocks = blocks^
        self.block_rows = List[Int](length=DA_BLOCKS, fill=0)
        self.block_cols = List[Int](length=DA_BLOCKS, fill=0)

    def put(mut self, block: Int, var words: List[Float32], rows: Int, cols: Int):
        var index = block - MEMBER_BLOCK_FAMILY
        self.blocks[index] = words^
        self.block_rows[index] = rows
        self.block_cols[index] = cols

    def size(self, block: Int) -> Int:
        return len(self.blocks[block - MEMBER_BLOCK_FAMILY])

    def address(self, block: Int) -> Int:
        return Int(self.blocks[block - MEMBER_BLOCK_FAMILY].unsafe_ptr())


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# DiscriminantMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's lists are freed after the unlock). V3: the store became MemberStoreTable[DiscriminantMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together. V4 (lane w993): the slot
# gained `notices`.
comptime _STORE = MemberStore[DiscriminantMemberSlot, "MojolearnDiscriminantMemberStoreV4", 4, "Discriminant", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[DiscriminantMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words and the cleared blocks (built here, outside the store's lock: clear()
    lays out the DA_BLOCKS empty blocks, as the old _mint did under it)."""
    var state = DiscriminantMemberSlot()
    state.words = words^
    state.clear()
    return _STORE.mint(state^)


def _kind_name(kind: Int) -> String:
    if kind == DA_KIND_QDA:
        return String("QuadraticDiscriminantAnalysis")
    return String("LinearDiscriminantAnalysis")


def discriminant_kind_published(kind: Int) -> Bool:
    """The kinds this entry serves (a class is marked when its kind is here)."""
    return kind == DA_KIND_LDA or kind == DA_KIND_QDA


def _family_capabilities(flags: Int) -> Int:
    # No MEMBER_CAN_TEST_ROWS: the programs do not refuse a non-finite word
    # of X; the caller's admission tests it. No sample weights.
    # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane mf-shaprfe,
    # 2026-11-23): one member operation at a time on the public thread; the
    # caller releases the GIL around it, as the family's own door does around
    # the same RUN (bindings/prep_classify_prog_door.mojo `ClsProg.run`:
    # `cls_prog_run` and the resident put, inside `with GILReleased`). A
    # member operation runs `cls_borrowed_run` (core/prep_classify_prog_run.mojo):
    # the route words, `cls_input_choice`, the scope's leased caches
    # (core/arena_cache_run.mojo `ARENA_SCOPES.acquire`, its own lock) and
    # that same `cls_prog_run`; the label passes and block copies read the
    # call's own views. No CPython: neither this file nor
    # core/prep_classify_prog_run.mojo imports std.python. The store has
    # its own lock (`shared_slot_lock`). (Lane lock-device, 2026-12-09: was
    # the DOOR bit, "the x_prep transports behind the route are not traced":
    # now read: their tables are published once, the x_prep stores are core
    # DeviceStores, the arena cache has its lock, the context is used under
    # the device-work lock. So MEMBER_GIL_FREE: no process lock at its calls.)
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION
                | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_CLASSIFIER
                | MEMBER_GIL_FREE)
    if (flags & NB_ROUTE_DEV_STORE) != 0 and (flags & NB_ROUTE_RANGES) != 0:
        mask |= MEMBER_DEVICE_Y_FIT  # (lane w1090: a fit's class codes, beside X)
        # (lanes w833, w1041: naive_bayes/naive_bayes_member.mojo says how)
        # (audit w1073a: a fit's program reads the slot likewise, and keeps nothing of X)
        mask |= MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
        mask |= MEMBER_DEVICE_DST_CODES  # (lane w1132b)
    if _route_gathers(flags):
        mask |= MEMBER_CAN_ROW_INDEX
    return mask


# THE IMAGE'S MODE WORDS (DA_MODE_STATS_BLOCKED, DA_MODE_CLASS_ONEPASS, DA_MODE_GRAM and their note):
# naive_bayes/da_mode_words.mojo (lane untangle3, moved unchanged), imported back
from naive_bayes.da_mode_words import DA_MODE_STATS_BLOCKED, DA_MODE_CLASS_ONEPASS, DA_MODE_GRAM


@always_inline
def _mode() -> ClsDaMode:
    return ClsDaMode(DA_MODE_STATS_BLOCKED, DA_MODE_CLASS_ONEPASS, DA_MODE_GRAM)


def _priors(slot: _Slot, K: Int, estimator: String) raises -> List[Float64]:
    var p = slot[].words.unsafe_ptr()
    var prior_count = Int(p[unsafe_offset=12])
    if prior_count != 0 and prior_count != K:
        raise Error("ValueError: " + estimator + ": number of priors must match number of classes")
    var first = DA_PARAM_HEAD + Int(p[unsafe_offset=DA_W_ESTIMATOR])
    var priors = List[Float64](capacity=prior_count)
    for i in range(prior_count):  # driver-loop: over the user prior list (class-count sized)
        priors.append(p[unsafe_offset=first + i])
    return priors^


def _estimated(slot: _Slot) -> Bool:
    """The state was made with a covariance_estimator."""
    return slot[].words[DA_W_ESTIMATOR] != 0.0


def _fit_kind(slot: _Slot, call: _Call) raises:
    """The state's own fit."""
    if slot[].kind() == DA_KIND_LDA:
        _fit_lda(slot, call)
    else:
        _fit_qda(slot, call)


def _fit_estimated(slot: _Slot, call: _Call) raises:
    """The fit of a state with a covariance_estimator. On a GPU column it holds X in a resident scope of its own when the
    caller lent none, as a search does (ensemble/ensemble_member.mojo `_fit_search`): X crosses to the device once, and the
    estimator's fits (one a class, and 'eigen' of LDA one more) and the discriminant's own program gather their rows from
    that copy. Under the scope's floor a program puts X itself, as outside a scope. The scope closes with the fit, returned
    or raised. One registry insert and one close, only for such a fit."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _fit_kind(slot, call)
        return
    if not _route_gathers(call[].route.flags) or (call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0):
        _fit_kind(slot, call)
        return
    var caller_scope = call[].scope
    var caller_pin = call[].pin
    var scope = arena_scope_new(_SCOPE_MIN_WORDS)
    call[].scope = scope
    call[].pin = _SCOPE_LENT_PIN
    call[].pin_kept = 0
    var failure = String("")
    try:
        _fit_kind(slot, call)
    finally:
        call[].scope = caller_scope
        call[].pin = caller_pin
        call[].pin_kept = 0  # (the lent word was this scope's, never the caller's reference)
        try:
            var closed = arena_scope_close(scope)
            failure = closed.failure
        except error:
            failure = String(error)
        _ = arena_scope_finalize(scope)  # what a failed free left, then the scope's state
    if failure.byte_length() > 0:
        raise Error(failure)


def _class_slots(slot: _Slot, call: _Call, rows: _Rows, codes: Int, K: Int, every: Bool, mut held: List[MemberHandoff],
                 mut views: List[MemberMatrix]) raises:
    """The rows of each class in a slot of their own, in class order, and with `every` all of the fit's rows after them, as
    `views`; `held` owns the slots that are this fit's. X is read where it lies: the caller's slot, or the copy the fit's
    resident scope keeps (`_fit_estimated`), which the discriminant's own program reads too, so it crosses the bus once. A
    fold's rows are taken out of it first, by their numbers. The n codes go up once; a count a class comes home. K takes
    a fit (x_prep/class_rows_device.mojo: three launches each over the rows)."""
    var route = call[].route
    var whole = MemberHandoff()
    if call[].x.data < 0:
        whole = member_handoff_adopt(route, member_word_view(call[].x.data, rows.base_rows, rows.d))
    elif call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0:
        var put = arena_scope_store_put(call[].scope, route.entry, ARENA_PREFIX_X_PREP, call[].x.data,
                                        rows.base_rows * rows.d, call[].pin)
        if put.pinned:
            call[].pin_kept = call[].pin  # THE PIN RULE (core/member_abi.mojo `MemberCall.pin`)
        whole = member_handoff_adopt(route, member_word_view(fold_x_word(put.store_id), rows.base_rows, rows.d))
    else:
        held.append(member_handoff_input(route, call[].x.data, rows.base_rows, rows.d))
        whole = member_handoff_adopt(route, held[0].view())
    if rows.index != 0:
        held.append(member_handoff_rows_at(whole, rows.index, rows.n))
        whole = member_handoff_adopt(route, held[len(held) - 1].view())
    var labels = MemberHandoff()
    if codes < 0:  # (lane w1090: the fit's codes lie in a slot already, not this fit's to free)
        labels = member_handoff_adopt(route, member_word_view(codes, rows.n, 1))
    else:
        held.append(member_handoff_input(route, codes, rows.n, 1))
        labels = member_handoff_adopt(route, held[len(held) - 1].view())
    for k in range(K):  # driver-loop: over the classes (one take each)
        held.append(member_handoff_class_rows(whole, labels, k))
        var part = held[len(held) - 1].view()
        if slot[].kind() == DA_KIND_QDA and part.rows < 2:  # (before the estimator meets one row)
            raise Error("ValueError: y has only 1 sample in a class, covariance is ill defined")
        if part.rows < 1:
            raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(rows.d) + ")) while a minimum of 1 "
                        + "is required by the covariance_estimator.")
        views.append(part)
    if every:
        views.append(whole.view())


def _class_numbers(slot: _Slot, codes: Int, n: Int, K: Int, every: Bool, mut picked: List[Int32],
                   mut starts: List[Int32]) raises:
    """The CPU column's groups: the numbers of the rows of each class (`picked`, class k's from `starts[k]`), in their order,
    and with `every` all n after them. (Its route takes no row index, so a fold's rows are rows of their own here.)"""
    var order = List[Int32]()
    group_stable(K, 1, read_i32(codes, n), List[Int32](length=n, fill=Int32(0)), starts, order)
    if slot[].kind() == DA_KIND_QDA:
        for k in range(K):  # driver-loop: over the class counts, before the estimator meets one row (class count)
            if starts[k + 1] - starts[k] < 2:
                raise Error("ValueError: y has only 1 sample in a class, covariance is ill defined")
    var total = n
    if every:
        total = 2 * n
        starts.append(Int32(total))
    picked = List[Int32](length=total, fill=Int32(0))
    var tasks = host_predict_task_count_work(total, 2 * total)
    var chunk = host_predict_chunk(total, tasks)

    def name_rows(t: Int) {imm order, imm n, imm total, imm chunk, mut picked}:
        for i in range(t * chunk, min(total, t * chunk + chunk)):  # native data loop (one host task's rows)
            picked[i] = order[i] if i < n else Int32(i - n)

    host_parallelize(name_rows, tasks)


def _estimator_covariances(slot: _Slot, call: _Call, rows: _Rows, codes: Int, K: Int, every: Bool,
                           mut notices: List[Float64]) raises -> List[Float32]:
    """The covariance_ of the covariance_estimator fitted on the rows of each class (K matrices of d x d words) and, with
    `every`, on every row after them, each class's rows in their order. On a GPU column they are taken out of X on the
    device, a slot a class (`_class_slots`), and the estimator's member is fitted on the slot; on the CPU column they are
    named by number, grouped across the host's cores, and the member takes X and those numbers. `codes` the n int32 class
    codes. Only for a fit that was given an estimator. A covariance_ comes down because it is the estimator's fitted
    attribute, at its own fit; the K of them go up once, in the one transfer of the discriminant's program."""
    var words = List[Float64](capacity=Int(slot[].words[DA_W_ESTIMATOR]))
    for w in range(Int(slot[].words[DA_W_ESTIMATOR])):  # small-loop(the estimator's construction words, once per fit)
        words.append(slot[].words[DA_PARAM_HEAD + w])
    var ask = NestedCovarianceFit(Int(slot[].words[DA_W_ESTIMATOR_FAMILY]), Int(slot[].words[DA_W_ESTIMATOR_KIND]), words^,
                                  call[].x)
    var held = List[MemberHandoff]()
    try:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _class_numbers(slot, codes, rows.n, K, every, ask.rows, ask.starts)
        else:
            _class_slots(slot, call, rows, codes, K, every, held, ask.slots)
        nested_covariances(ask)
    finally:
        _ = member_handoffs_free(held)  # (after the fits that read them; a refusal stands over a failed free)
    swap(notices, ask.notices)
    var covariances = List[Float32]()
    swap(covariances, ask.covariances)
    return covariances^


def _fit_rows(call: _Call, estimator: String) raises -> _Rows:
    var rows = _rows(call, estimator)
    _fit_shape(call, rows, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample weights")
    return rows


def _fit_lda(slot: _Slot, call: _Call) raises:
    """LinearDiscriminantAnalysis.fit: the door's fit program (`_lda_fit`,
    `_lda_cov_solver`) over the caller's views, its refusals in its words,
    the fitted blocks copied out of the arena into the slot."""
    var estimator = String("LinearDiscriminantAnalysis")
    var rows = _fit_rows(call, estimator)
    var n = rows.n
    var d = rows.d
    var K = call[].classes
    if K < 2 or n <= K:
        raise Error("ValueError: mojolearn: LinearDiscriminantAnalysis needs at least two classes and more samples than classes")
    var p = slot[].words.unsafe_ptr()
    var solver = slot[].solver()
    var maxc = min(K - 1, d)
    var asked = Int(p[unsafe_offset=6])
    if asked > maxc:
        raise Error("ValueError: n_components cannot be larger than min(n_features, n_classes - 1)")
    var components = maxc if asked < 0 else asked
    var views = _fit_views(call, rows, estimator)
    var priors = _priors(slot, K, estimator)
    var program = ClsProgram(p[unsafe_offset=10] != 0.0)
    var eigen = solver == CLS_LDA_EIGEN
    # record order: X, the class codes, then (eigen) the one-class code vector
    var sources = List[ClsBorrowed](capacity=3)
    sources.append(_x_source(call, rows))
    sources.append(_plain(views.codes_address, n))
    var zeros = List[Float32]()
    # a covariance_estimator's matrices, in place of the program's own (never with 'svd' or a shrinkage)
    var given = solver != CLS_LDA_SVD and _estimated(slot)
    var notices = List[Float64]()
    var covariances = List[Float32]()
    var o = cls_lda_svd_program(program, _mode(), n, d, K, p[unsafe_offset=4], priors, p[unsafe_offset=5] != 0.0) if solver == CLS_LDA_SVD else (
        cls_lda_cov_program(program, _mode(), n, d, K, eigen, p[unsafe_offset=2] != 0.0 and not given,
                            p[unsafe_offset=3], priors, given))
    if given:
        covariances = _estimator_covariances(slot, call, rows, views.codes_address, K, eigen, notices)
        sources.append(_plain(Int(covariances.unsafe_ptr()), len(covariances)))
    elif solver != CLS_LDA_SVD and eigen:
        zeros = List[Float32](length=n, fill=Float32(0))
        sources.append(_plain(Int(zeros.unsafe_ptr()), n))
    # THE PIN RULE (core/member_abi.mojo `MemberCall.pin`): the run writes
    # `call.pin_kept` at the moment the scope's cache takes the caller's
    # reference, so the caller reads it even when a later stage raises.
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    _ = views.keep()
    _ = len(zeros)
    _ = len(covariances)
    var rank = 0
    if solver == CLS_LDA_SVD:
        rank = Int(done.arena.f32(o.meta + 2)[unsafe_offset=0])
    elif eigen:
        var values = done.arena.f32(o.e)
        for j in range(d):  # driver-loop: over the within-class covariance eigenvalues (feature count)
            if values[unsafe_offset=j] <= 0:
                raise Error("ValueError: LinearDiscriminantAnalysis: the within-class covariance is not positive definite (the reference's eigh(Sb, Sw) fails); set shrinkage")
        rank = d
    slot[].clear()
    slot[].notices = notices^
    slot[].put(DA_BLOCK_MEANS, _copy_out(done.arena.f32(o.mean), K * d), K, d)
    slot[].put(DA_BLOCK_PRIORS, _copy_out(done.arena.f32(o.priors), K), 1, K)
    slot[].put(DA_BLOCK_XBAR, _copy_out(done.arena.f32(o.xbar), d), 1, d)
    slot[].put(DA_BLOCK_COEF, _copy_out(done.arena.f32(o.coef), K * d), K, d)
    slot[].put(DA_BLOCK_INTER, _copy_out(done.arena.f32(o.inter), K), 1, K)
    if o.scal != CLS_NONE:
        slot[].put(DA_BLOCK_SCAL, _copy_out(done.arena.f32(o.scal), d * d), d, d)
        if components > 0:
            slot[].put(DA_BLOCK_EVR, _copy_out(done.arena.f32(o.evr), components), 1, components)
    if o.sw != CLS_NONE:
        slot[].put(DA_BLOCK_COV, _copy_out(done.arena.f32(o.sw), d * d), d, d)
    if K == 2:
        slot[].put(DA_BLOCK_PAIR_COEF, _copy_out(done.arena.f32(o.cd), d), 1, d)
        slot[].put(DA_BLOCK_PAIR_INTER, _copy_out(done.arena.f32(o.ci), 1), 1, 1)
    _ = done^  # the copies read its arena: named after them (freed at the last named use)
    slot[].scalars = [Float64(d), Float64(K), Float64(rank), Float64(components)]
    slot[].features = d
    slot[].classes = K
    slot[].label_dtype = views.label_dtype
    slot[].fitted = True


def _fit_qda(slot: _Slot, call: _Call) raises:
    """QuadraticDiscriminantAnalysis.fit: the door's fit program
    (`_qda_fit`) over the caller's views, its count and rank refusals, the
    fitted blocks copied out of the arena into the slot."""
    var estimator = String("QuadraticDiscriminantAnalysis")
    var rows = _fit_rows(call, estimator)
    var n = rows.n
    var d = rows.d
    var K = call[].classes
    if K < 2:
        raise Error("ValueError: mojolearn: QuadraticDiscriminantAnalysis needs at least two classes")
    var p = slot[].words.unsafe_ptr()
    var eigen = slot[].solver() == CLS_LDA_EIGEN
    var views = _fit_views(call, rows, estimator)
    var priors = _priors(slot, K, estimator)
    var program = ClsProgram(p[unsafe_offset=10] != 0.0)
    # a covariance_estimator's matrices, in place of the program's own (never with 'svd' or a shrinkage)
    var given = eigen and _estimated(slot)
    var o = cls_qda_fit_program(program, _mode(), n, d, K, eigen, p[unsafe_offset=6], p[unsafe_offset=2] != 0.0 and not given,
                                p[unsafe_offset=3], priors, p[unsafe_offset=5] != 0.0, given)
    var sources = List[ClsBorrowed](capacity=3)
    sources.append(_x_source(call, rows))
    sources.append(_plain(views.codes_address, n))
    var notices = List[Float64]()
    var covariances = List[Float32]()
    if given:
        covariances = _estimator_covariances(slot, call, rows, views.codes_address, K, False, notices)
        sources.append(_plain(Int(covariances.unsafe_ptr()), len(covariances)))
    # THE PIN RULE: see `_fit_lda`.
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    _ = views.keep()
    _ = len(covariances)
    var counts = done.arena.f32(o.cnt)
    for k in range(K):  # driver-loop: over the class counts (class count)
        if counts[unsafe_offset=k] < 2:
            raise Error("ValueError: y has only 1 sample in a class, covariance is ill defined")
    # scikit-learn's `scaling_class` (unfloored since lane audit-num: naive_bayes/da.mojo `qda_scal_class`)
    var scalings = done.arena.f32(o.s2)
    for k in range(K):  # driver-loop: rank check per class before raising (class count)
        var above = 0
        for j in range(d):  # driver-loop: over one class's scalings (feature count)
            if Float64(scalings[unsafe_offset=k * d + j]) > p[unsafe_offset=4]:
                above += 1
        if above < d:
            if not eigen and Int(counts[unsafe_offset=k]) <= d:
                # scikit-learn 1.9's svd-solver text for a class with no more samples than features (lane audit-num)
                raise Error("ValueError: the covariance matrix of class code " + String(k) + " is not full rank. When "
                            + "using `solver='svd'` the number of samples in each class should be more than the "
                            + "number of features, but that class has " + String(Int(counts[unsafe_offset=k])) + " samples and "
                            + String(d) + " features. Try using `solver='eigen'` and setting the parameter "
                            + "`shrinkage` for regularization.")
            raise Error("ValueError: the covariance matrix of class code " + String(k) + " is not full rank. Increase the value of `"
                        + (String("shrinkage") if eigen else String("reg_param")) + "` to reduce the collinearity.")
    slot[].clear()
    slot[].notices = notices^
    slot[].put(DA_BLOCK_MEANS, _copy_out(done.arena.f32(o.mean), K * d), K, d)
    slot[].put(DA_BLOCK_PRIORS, _copy_out(done.arena.f32(o.priors), K), 1, K)
    slot[].put(DA_BLOCK_ROT, _copy_out(done.arena.f32(o.rot), K * d * d), K, d * d)
    slot[].put(DA_BLOCK_LOGC, _copy_out(done.arena.f32(o.logc), K), 1, K)
    slot[].put(DA_BLOCK_ROTATIONS, _copy_out(done.arena.f32(o.evec), K * d * d), K, d * d)
    slot[].put(DA_BLOCK_SCALINGS, _copy_out(scalings, K * d), K, d)
    if o.keep != CLS_NONE:
        slot[].put(DA_BLOCK_COV, _copy_out(done.arena.f32(o.keep), K * d * d), K, d * d)
    # `scalings` points into the arena: `done` is named after its last read
    # (without a kept covariance its last named use was the rotations' copy).
    _ = done^
    slot[].scalars = [Float64(d), Float64(K), Float64(d), 0.0]
    slot[].features = d
    slot[].classes = K
    slot[].label_dtype = views.label_dtype
    slot[].fitted = True


def _fitted_rows(slot: _Slot, call: _Call, estimator: String) raises -> _Rows:
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var rows = _rows(call, estimator)
    if rows.d != slot[].features:
        raise Error("ValueError: X has " + String(rows.d) + " features, but " + estimator + " was fitted with "
                    + String(slot[].features))
    if rows.n < 1:
        raise Error("ValueError: a " + estimator + " member reads at least one row")
    if not call[].dst.given() or call[].dst.home != 0 or call[].dst.stride != call[].dst.cols or call[].dst.offset != 0:
        raise Error("TypeError: a " + estimator + " member writes a dense host view")
    return rows


def _float_dst(call: _Call, n: Int, cols: Int, what: String) raises:
    if call[].dst.rows != n or call[].dst.cols != cols or call[].dst.dtype != MEMBER_F32:
        raise Error("ValueError: the " + what + " buffer holds " + String(cols) + " float32 values per row of X")


def _pair_decision(slot: _Slot, call: _Call, rows: _Rows) raises:
    """LDA's two-class decision function: the door's one-column program
    over the coefficient difference."""
    var n = rows.n
    var d = rows.d
    var p = slot[].words.unsafe_ptr()
    var program = ClsProgram(p[unsafe_offset=10] != 0.0)
    var dst = cls_lda_pair_program(program, n, d)
    var sources = List[ClsBorrowed](capacity=3)
    sources.append(_x_source(call, rows))
    sources.append(_plain(slot[].address(DA_BLOCK_PAIR_COEF), d))
    sources.append(_plain(slot[].address(DA_BLOCK_PAIR_INTER), 1))
    if call[].dst.data < 0:
        program.keep(dst, n, fold_x_slot(call[].dst.data))  # a hand-off dst (lane w1041)
    # THE PIN RULE: see `_fit_lda`.
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    if call[].dst.data < 0:
        _ = done^
        return
    unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=done.arena.f32(dst), count=n)
    _ = done^  # the copy reads its arena: named after it (freed at the last named use)


def _score(slot: _Slot, call: _Call, operation: Int) raises:
    """predict / predict_proba / decision_function: the door's scoring
    program (`_base_scores`, `_decision_function`) with the slot's blocks
    as its fitted records."""
    var kind = slot[].kind()
    var estimator = _kind_name(kind)
    var rows = _fitted_rows(slot, call, estimator)
    var n = rows.n
    var d = rows.d
    var K = slot[].classes
    var proba = operation == MEMBER_OP_PREDICT_PROBA
    var decision = operation == MEMBER_OP_DECISION
    var pair = decision and K == 2
    var p64 = proba and (call[].route.flags & NB_ROUTE_PROBA64) != 0
    var query = call[].block if (operation == MEMBER_OP_PREDICT
                                 and (call[].flags & MEMBER_FAMILY_QUERY) != 0) else 0
    if query != 0 and query != DA_QUERY_LOG_PROBA and query != DA_QUERY_JOINT:
        raise Error("ValueError: a " + estimator + " member has no family query " + String(query))
    if query != 0:
        _float_dst(call, n, K, "log probability")
    elif decision:
        _float_dst(call, n, 1 if pair else K, "decision")
    elif proba:
        # (a hand-off slot, a negative address, holds float32 words: lane w1041; or float64 ones: lane w1184)
        if (call[].dst.rows != n or call[].dst.cols != K
                or call[].dst.dtype != (MEMBER_F64 if p64 and (call[].dst.data >= 0 or call[].dst.dtype == MEMBER_F64)
                                        else MEMBER_F32)):
            raise Error("ValueError: the probability buffer holds " + String(K) + (" float64" if p64 else " float32")
                        + " values per row of X")
    elif (call[].dst.rows != n or call[].dst.cols != 1
            or (call[].dst.dtype != MEMBER_I32 and call[].dst.dtype != MEMBER_I64)):
        raise Error("ValueError: the prediction buffer holds one int32 or int64 class code per row of X")
    if pair and kind == DA_KIND_LDA:
        _pair_decision(slot, call, rows)
        return
    var p = slot[].words.unsafe_ptr()
    # The class's fitted records in the order `cls_jll_stages` creates them.
    var a = _plain(slot[].address(DA_BLOCK_COEF), K * d)
    var b = _plain(slot[].address(DA_BLOCK_INTER), K)
    var c = _plain(0, 0)
    var program_kind = CLS_KIND_LDA
    if kind == DA_KIND_QDA:
        a = _plain(slot[].address(DA_BLOCK_MEANS), K * d)
        b = _plain(slot[].address(DA_BLOCK_ROT), K * d * d)
        c = _plain(slot[].address(DA_BLOCK_LOGC), K)
        program_kind = CLS_KIND_QDA
    var want = 0
    if proba:
        want = CLS_W_PROBA
    elif query == DA_QUERY_LOG_PROBA:
        want = CLS_W_LOG
    elif not decision and query == 0:
        want = CLS_W_PREDICT
    var program = ClsProgram(p[unsafe_offset=10] != 0.0)
    var o = cls_score_program(program, program_kind, CLS_NONE, n, d, K, a.words, b.words, c.words, want, p64, pair,
                              False, 0.0, 0)
    var sources = List[ClsBorrowed](capacity=4)
    sources.append(_x_source(call, rows))
    sources.append(a)
    sources.append(b)
    if c.words > 0:
        sources.append(c)
    # A HAND-OFF DST (lane w1041): the answer's words stay on the device (naive_bayes/naive_bayes_member.mojo
    # `_score_dense` says how)
    var in_slot = call[].dst.data < 0
    var wide = MemberLeft(MemberHandoff())
    if in_slot:
        var to = fold_x_slot(call[].dst.data)
        # (probabilities, decisions and an int32 slot's codes: queries were refused in the ABI entry)
        if proba and p64 and call[].dst.dtype == MEMBER_F64:
            program.keep(o.pp, 2 * n * K, to)  # (lane w1184: as they are, in a slot of float64 words)
        elif proba and p64:
            wide = MemberLeft(member_handoff_new(call[].route, n, 2 * K))
            program.keep(o.pp, 2 * n * K, wide.slot.slot)
        elif proba:
            program.keep(o.pp, n * K, to)
        elif pair:
            program.keep(o.am, n, to)  # QDA's two-class differences
        elif not decision:
            program.keep(o.am, n, to)  # predict's int32 codes (lane w1132b)
        else:
            program.keep(o.jll, n * K, to)
    # THE PIN RULE: see `_fit_lda`.
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    if in_slot:
        if wide.slot.given():
            member_handoff_narrowed(call[].route, wide.slot, call[].dst.data, n * K)
        _ = done^
        return
    if query != 0:
        # predict_log_proba (`lp`) or predict_joint_log_proba (`jll`), n x K
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
                      src=done.arena.f32(o.lp if query == DA_QUERY_LOG_PROBA else o.jll), count=n * K)
        _ = done^  # the copy reads its arena: named after it (freed at the last named use)
        return
    if decision:
        # QDA's two-class answer is the n differences at `am`; else the scores
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=done.arena.f32(o.am if pair else o.jll),
                      count=n if pair else n * K)
        _ = done^  # the copy reads its arena: named after it (freed at the last named use)
        return
    if proba:
        # float64 probabilities are two arena words each
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=done.arena.f32(o.pp),
                      count=(2 if p64 else 1) * n * K)
        _ = done^  # the copy reads its arena: named after it (freed at the last named use)
        return
    # `found` points into the run's arena: `done` is named again after each
    # read (Mojo frees a local at its last named use; the arena is freed with
    # it). Proving suite 2026-11-22: a member's codes were read from the freed
    # arena and Voting / MultiOutput over a device="cpu" member refused
    # "code out of range".
    var found = _I32P(unsafe_from_address=done.arena.address + 4 * o.am)
    if call[].dst.dtype == MEMBER_I32:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=call[].dst.data), src=found, count=n)
        _ = done^
        return
    # int64 output: the codes widened in chunks across the host's cores
    # (core/naive_bayes_member.mojo does the same), not one row at a time.
    host_widen_index_i64(Int(found), call[].dst.data, n)
    _ = done^


def _transform_width(slot: _Slot) -> Int:
    return min(Int(slot[].scalars[3]), Int(slot[].scalars[2]))


def _transform(slot: _Slot, call: _Call) raises:
    """LinearDiscriminantAnalysis.transform: the door's program
    (`_lda_transform`) with xbar_ and the scalings as its records."""
    var estimator = String("LinearDiscriminantAnalysis")
    if slot[].kind() != DA_KIND_LDA:
        member_unsupported(_kind_name(slot[].kind()), MEMBER_OP_TRANSFORM)
    var rows = _fitted_rows(slot, call, estimator)
    # The solver and width: the state's (a block >= 0), or the caller's (DA_TRANSFORM_CALLER - solver).
    var caller = call[].block < 0
    if caller and call[].block < DA_TRANSFORM_CALLER - CLS_LDA_EIGEN:
        raise Error("ValueError: a LinearDiscriminantAnalysis member has no transform word " + String(call[].block))
    var solver = DA_TRANSFORM_CALLER - call[].block if caller else slot[].solver()
    if solver == CLS_LDA_LSQR:
        raise Error("NotImplementedError: mojolearn: transform not implemented for 'lsqr' solver (use 'svd' or 'eigen').")
    var n = rows.n
    var d = rows.d
    var mc = call[].dst.cols if caller else _transform_width(slot)
    if mc == 0 and not caller:
        # parity-api (2026-12-09): rank 0: scikit-learn's (n, 0) (X checked by `_fitted_rows` above); nothing is
        # written (the door keeps a zero-width field: core/member_abi.mojo MEMBER_COLS_ZERO_WIDTH)
        return
    if (mc < 1 or (caller and mc > d) or slot[].size(DA_BLOCK_SCAL) != d * d
            or slot[].size(DA_BLOCK_XBAR) != d):
        raise Error("ValueError: this LinearDiscriminantAnalysis member holds no component to project on")
    _float_dst(call, n, mc, "transform")
    var p = slot[].words.unsafe_ptr()
    var eigen = solver == CLS_LDA_EIGEN
    var program = ClsProgram(p[unsafe_offset=10] != 0.0)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C04_LDA (opt-in arm, EXP:1532 DROPPED-serial) deleted 2026-11-15 by
    # lane/expdel2-02-base; its leftover read of word 11 (always 0: the export's bit 4 is retired) and the
    # `centered` arm of `cls_lda_transform_program` (staging op 178, whose kernel went with the arm) removed
    # 2026-12-06 by lane fam2-b (1c5a987ff2). Code recoverable at 93b7a49f96 (the arm) and at 1c5a987ff2^ (the leftover).
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CLASSICAL_C04_LDA.expdel2-02-base.patch
    var dst = cls_lda_transform_program(program, n, d, mc, eigen)
    var sources = List[ClsBorrowed](capacity=3)
    sources.append(_x_source(call, rows))
    sources.append(_plain(slot[].address(DA_BLOCK_XBAR), d))
    sources.append(_plain(slot[].address(DA_BLOCK_SCAL), d * d))
    if call[].dst.data < 0:
        program.keep(dst, n * mc, fold_x_slot(call[].dst.data))  # (lane w1132c) a hand-off dst, as `_pair_decision`'s
    # THE PIN RULE: see `_fit_lda`.
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    if call[].dst.data < 0:
        _ = done^
        return
    unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=done.arena.f32(dst), count=n * mc)
    _ = done^  # the copy reads its arena: named after it (freed at the last named use)


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block (empty when the state has none). The slot
    owns the words; they stay valid until this state's next fit, import or
    free."""
    var estimator = _kind_name(slot[].kind())
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > DA_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_COEF or block == MEMBER_BLOCK_INTERCEPT:
        # LDA's PUBLIC coef_ / intercept_, the words its fit door publishes
        # (bindings/prep_classify_native_door.mojo `_lda_publish_coef`): the
        # pair rows (1 x features, 1 x 1) with two classes, else `_coef`
        # (classes x features) and `_inter` (1 x classes). By name only (never
        # in a MEMBER_BLOCK_BY_INDEX walk: the same words are blocks 4/5 and
        # 9/10 there). QDA has neither.
        if slot[].kind() != DA_KIND_LDA:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
        var pair = slot[].classes == 2
        var family_block = DA_BLOCK_COEF if block == MEMBER_BLOCK_COEF else DA_BLOCK_INTER
        if pair:
            family_block = DA_BLOCK_PAIR_COEF if block == MEMBER_BLOCK_COEF else DA_BLOCK_PAIR_INTER
        var index = family_block - MEMBER_BLOCK_FAMILY
        call[].dst = MemberMatrix(slot[].address(family_block), slot[].block_rows[index], slot[].block_cols[index])
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block >= MEMBER_BLOCK_FAMILY and block < MEMBER_BLOCK_FAMILY + DA_BLOCKS:
        var index = block - MEMBER_BLOCK_FAMILY
        if len(slot[].blocks[index]) == 0 and (block == DA_BLOCK_COV or block == DA_BLOCK_SCAL) and (
                slot[].kind() == DA_KIND_LDA and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0):
            # covariance_ of an 'svd' fit without store_covariance, and scalings_ of an 'lsqr' fit, do not exist
            # (scikit-learn's AttributeError); each was answered as an empty block, read as a (0, d) matrix. By name
            # only: the state walk keeps the empty block. One compare for every other export
            raise Error("AttributeError: 'LinearDiscriminantAnalysis' object has no attribute '"
                        + (String("covariance_") if block == DA_BLOCK_COV else String("scalings_")) + "'")
        if len(slot[].blocks[index]) == 0:
            call[].dst = MemberMatrix(0, 0, 0)
        else:
            call[].dst = MemberMatrix(slot[].address(block), slot[].block_rows[index], slot[].block_cols[index])
    elif block >= DA_LIST_BASE and slot[].kind() == DA_KIND_QDA:
        # QDA's per-class list item (DA_LIST_BASE note): row `item` of the stored block as its own matrix, once per
        # item read (no copy). An absent block (covariance_ without store_covariance) answers empty, as the whole
        # block did.
        var item = (block - DA_LIST_BASE) // DA_LIST_STEP
        var part = (block - DA_LIST_BASE) % DA_LIST_STEP
        var whole = DA_BLOCK_ROTATIONS if part == 0 else (DA_BLOCK_SCALINGS if part == 1 else DA_BLOCK_COV)
        var index = whole - MEMBER_BLOCK_FAMILY
        var rows = slot[].block_rows[index]
        var cols = slot[].block_cols[index]
        if len(slot[].blocks[index]) == 0 or cols == 0:
            call[].dst = MemberMatrix(0, 0, 0)
        elif item >= rows:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no class " + String(item) + " (it has "
                        + String(rows) + ")")
        else:
            var d = slot[].block_cols[DA_BLOCK_SCALINGS - MEMBER_BLOCK_FAMILY]
            var address = slot[].address(whole) + item * cols * 4  # float32 words: 4 bytes each
            call[].dst = MemberMatrix(address, 1 if part == 1 else d, cols if part == 1 else d)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = DA_BLOCKS + 1


def _holds(slot: _Slot, block: Int, words: Int) -> Bool:
    return slot[].size(block) == words


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var kind = slot[].kind()
    var estimator = _kind_name(kind)
    var block = call[].block
    if slot[].fitted:
        slot[].clear()
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != DA_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is four host float64 words "
                        + "(n_features_in_, classes, rank, max components)")
        var given = _F64P(unsafe_from_address=call[].x.data)
        var scalars = List[Float64](capacity=DA_SCALARS)
        for i in range(DA_SCALARS):  # driver-loop: over the four scalar words
            scalars.append(given[unsafe_offset=i])
        slot[].scalars = scalars^
    elif block >= MEMBER_BLOCK_FAMILY and block < MEMBER_BLOCK_FAMILY + DA_BLOCKS:
        var size = call[].x.rows * call[].x.cols
        if size == 0:
            # A block the state does not hold: `_export` answers it empty (0 x 0), so the SAVE walk carries it so
            # (an LDA's QDA blocks, a solver's absent transform records); before (lane SFIX-RESTORE) its restore
            # refused it. The completion checks what the kind needs.
            slot[].put(block, List[Float32](), 0, 0)
        elif not call[].x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        else:
            slot[].put(block, _copy_out(_F32P(unsafe_from_address=call[].x.data), size), call[].x.rows,
                call[].x.cols)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != DA_SCALARS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var d = Int(slot[].scalars[0])
    var K = Int(slot[].scalars[1])
    var whole = d >= 1 and K >= 2
    if kind == DA_KIND_LDA and (call[].flags & DA_IMPORT_QUERY) != 0:
        # A QUERY STATE (DA_IMPORT_QUERY): each group whole or absent; the pair rows only with two classes.
        var scored = slot[].size(DA_BLOCK_COEF) > 0 or slot[].size(DA_BLOCK_INTER) > 0
        var paired = slot[].size(DA_BLOCK_PAIR_COEF) > 0 or slot[].size(DA_BLOCK_PAIR_INTER) > 0
        var projected = slot[].size(DA_BLOCK_XBAR) > 0 or slot[].size(DA_BLOCK_SCAL) > 0
        if scored:
            whole = whole and _holds(slot, DA_BLOCK_COEF, K * d) and _holds(slot, DA_BLOCK_INTER, K)
        if paired:
            whole = (whole and K == 2 and _holds(slot, DA_BLOCK_PAIR_COEF, d)
                     and _holds(slot, DA_BLOCK_PAIR_INTER, 1))
        if projected:
            whole = whole and _holds(slot, DA_BLOCK_XBAR, d) and _holds(slot, DA_BLOCK_SCAL, d * d)
        whole = whole and (scored or paired or projected)
    elif kind == DA_KIND_LDA:
        whole = whole and _holds(slot, DA_BLOCK_COEF, K * d) and _holds(slot, DA_BLOCK_INTER, K)
        if K == 2:
            whole = whole and _holds(slot, DA_BLOCK_PAIR_COEF, d) and _holds(slot, DA_BLOCK_PAIR_INTER, 1)
        # the transform's records, when the state has them
        whole = whole and (slot[].size(DA_BLOCK_SCAL) == 0 or _holds(slot, DA_BLOCK_SCAL, d * d))
        whole = whole and (slot[].size(DA_BLOCK_XBAR) == 0 or _holds(slot, DA_BLOCK_XBAR, d))
    else:
        whole = (whole and _holds(slot, DA_BLOCK_MEANS, K * d) and _holds(slot, DA_BLOCK_ROT, K * d * d)
                 and _holds(slot, DA_BLOCK_LOGC, K))
    if not whole:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scoring blocks, of the fitted sizes")
    slot[].features = d
    slot[].classes = K
    # lane w723a: a fit's class codes are int32 through the C interface, so a loaded state's predict of a fit on codes
    # answers int32 as the fitted state's does (it answered int64)
    slot[].label_dtype = MEMBER_I32
    slot[].fitted = True


def _outputs(call: _Call) raises:
    """`call.out_cols`, `call.out_dtype` and `call.classes` of predict,
    predict_proba, decision_function and transform, with a state or without
    one (the NEW words in `call.params`, `call.classes`, `call.x.cols`)."""
    var asked = call[].flags
    var classes = call[].classes
    var label_dtype = MEMBER_I64
    var kind = DA_KIND_LDA
    var solver = CLS_LDA_SVD
    var components = -1
    var fitted = False
    var width = 0
    if call[].state != 0:
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        kind = slot[].kind()
        solver = slot[].solver()
        components = Int(slot[].words[6]) if kind == DA_KIND_LDA else -1
        if slot[].fitted:
            fitted = True
            classes = slot[].classes
            label_dtype = slot[].label_dtype
            width = _transform_width(slot)
    elif call[].param_count >= DA_PARAM_HEAD and call[].params:
        var source = _F64P(unsafe_from_address=call[].params)
        kind = Int(source[unsafe_offset=0])
        solver = Int(source[unsafe_offset=1])
        components = Int(source[unsafe_offset=6]) if kind == DA_KIND_LDA else -1
    var estimator = _kind_name(kind)
    if asked == MEMBER_OP_PREDICT:
        call[].out_cols = 1
        call[].out_dtype = label_dtype
    elif asked == MEMBER_OP_PREDICT_PROBA:
        call[].out_cols = classes
        call[].out_dtype = MEMBER_F64 if (call[].route.flags & NB_ROUTE_PROBA64) != 0 else MEMBER_F32
        if call[].out_dtype == MEMBER_F64:
            member_second_there(call)  # (lane w1184: left unrounded in a slot of float64 words)
    elif asked == MEMBER_OP_DECISION:
        call[].out_cols = 1 if classes == 2 else classes
        call[].out_dtype = MEMBER_F32
    elif asked == MEMBER_OP_TRANSFORM and kind == DA_KIND_LDA and solver != CLS_LDA_LSQR:
        if fitted:
            # parity-api (2026-12-09): a fit whose projection has rank 0 (no discriminant direction: scikit-learn's
            # transform returns (n, 0)) answers ZERO columns, never 0 ("not sized")
            call[].out_cols = width if width > 0 else MEMBER_COLS_ZERO_WIDTH
        elif solver == CLS_LDA_EIGEN and classes >= 2 and call[].x.cols >= 1:
            # 'eigen' keeps every direction: the width is the parameters'
            call[].out_cols = min(classes - 1, call[].x.cols) if components < 0 else components
        else:
            # "known after its fit": a fit output's sizing then presents the width after the fit (one fit, then the
            # transform of the fitted state: core/member_present_entry.mojo `_WIDTH_AFTER_FIT`)
            raise Error("mojolearn: the width of a LinearDiscriminantAnalysis transform is known after its fit "
                        + "(solver 'svd': the rank), or needs the class and feature counts ('eigen')")
        call[].out_dtype = MEMBER_F32
    else:
        member_unsupported(estimator, asked)
    call[].classes = classes


def _new(call: _Call) raises:
    """MEMBER_OP_NEW: the parameter words checked (kind, solver, counts)
    and kept in a new state."""
    if call[].param_count < DA_PARAM_HEAD or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Discriminant member takes 13 parameter words, its covariance_estimator's and its priors")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[unsafe_offset=0])
    if Float64(kind) != source[unsafe_offset=0] or not discriminant_kind_published(kind):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: Discriminant member kind " + String(source[unsafe_offset=0]) + " is not published")
    var estimator = _kind_name(kind)
    var prior_count = Int(source[unsafe_offset=12])
    var estimator_words = Int(source[unsafe_offset=DA_W_ESTIMATOR])
    if (Float64(prior_count) != source[unsafe_offset=12] or prior_count < 0 or estimator_words < 0
            or call[].param_count != DA_PARAM_HEAD + estimator_words + prior_count):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member takes 13 parameter words, its covariance_estimator's and its "
                    + "priors")
    var solver = Int(source[unsafe_offset=1])
    var known = solver == CLS_LDA_SVD or solver == CLS_LDA_EIGEN or (solver == CLS_LDA_LSQR and kind == DA_KIND_LDA)
    if Float64(solver) != source[unsafe_offset=1] or not known:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + estimator + " solver word " + String(source[unsafe_offset=1]) + " is not a solver")
    if solver == CLS_LDA_SVD and source[unsafe_offset=2] != 0.0:
        raise Error("NotImplementedError: mojolearn: shrinkage not supported with 'svd' solver.")
    if solver == CLS_LDA_SVD and estimator_words != 0:
        raise Error("ValueError: mojolearn: covariance estimator is not supported with svd solver. Try another solver")
    var words = List[Float64](length=call[].param_count, fill=0.0)
    for index in range(call[].param_count):  # driver-loop: the parameter words
        words[index] = source[unsafe_offset=index]
    call[].state = _mint(words^)


def _discriminant_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # Kind-exact with a state: only LDA with solver 'svd' or 'eigen'
        # transforms; LDA (every solver) exports MEMBER_BLOCK_COEF (its
        # public coef_, lane mf-shaprfe). QDA has no coef_ (scikit-learn's
        # neither). Without a state, the family's union.
        var mask = _family_capabilities(call[].route.flags)
        if call[].state == 0:
            return mask | MEMBER_CAN_TRANSFORM | MEMBER_CAN_COEF
        var asked = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        if _estimated(asked):
            mask |= MEMBER_CAN_NOTICES
        if asked[].kind() == DA_KIND_LDA:
            mask |= MEMBER_CAN_COEF
            if asked[].solver() != CLS_LDA_LSQR:
                mask |= MEMBER_CAN_TRANSFORM
                if (mask & MEMBER_DEVICE_X_PREDICT) != 0:
                    # (lane w1132c) the projection reads X and leaves its rows as the scores do (`_transform`)
                    mask |= MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
        return mask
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
    # A host int32 row index: widened once (core/naive_bayes_member.mojo
    # `nb_wide_index`), the caller's view restored after.
    var given = call[].row_index
    var wide = List[Int64]()
    var widened = nb_wide_index(call, wide)
    try:
        if operation == MEMBER_OP_FIT:
            # LDA.fit_transform (the schema's FIT with fit_output TRANSFORM; lane w16-rest: the fit's shape check
            # refused it "a LinearDiscriminantAnalysis member has no transform", parity_b_prep test_lda_fit_transform):
            # the fit, then THE transform body over the same training rows into dst, as scikit-learn's
            # fit(X, y).transform(X). Any other fit output, and QDA's, is still refused by the shape check. A plain fit
            # pays one compare
            var fit_output = call[].fit_output
            var then_transform = fit_output == MEMBER_OP_TRANSFORM and slot[].kind() == DA_KIND_LDA
            if then_transform:
                call[].fit_output = 0
            try:
                if _estimated(slot):
                    _fit_estimated(slot, call)
                else:
                    _fit_kind(slot, call)
            finally:
                call[].fit_output = fit_output
            if then_transform:
                var block = call[].block
                call[].block = 0  # the state's solver and width (`_transform`: a block >= 0)
                try:
                    _transform(slot, call)
                finally:
                    call[].block = block
        elif (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA
                or operation == MEMBER_OP_DECISION):
            _score(slot, call, operation)
        elif operation == MEMBER_OP_TRANSFORM:
            _transform(slot, call)
        elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
                call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
            call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                      MEMBER_NOTICE_WORDS, MEMBER_F64)
        elif operation == MEMBER_OP_EXPORT:
            _export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _import(slot, call)
        else:
            member_unsupported(_kind_name(slot[].kind()), operation)
    finally:
        if widened:
            call[].row_index = given
    _ = wide^
    return 0


def discriminant_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Discriminant family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, "DiscriminantAnalysis", False, True, True)
        var left = MemberHandedDst(call, operation, "DiscriminantAnalysis", True)  # (a transform's too: lane w1132c)
        var word = 0
        try:
            if not left.open_codes(call):  # (lane w1132b: predict's codes in an int32 slot)
                left.refuse("discriminant analysis", operation == MEMBER_OP_PREDICT,
                            (call[].flags & MEMBER_FAMILY_QUERY) != 0)
                left.open_slot(call, operation == MEMBER_OP_PREDICT_PROBA and (call[].route.flags & NB_ROUTE_PROBA64) != 0)
            word = _discriminant_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
