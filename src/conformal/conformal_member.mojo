# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONFORMAL ESTIMATORS AS A MEMBER (family CONFORMAL 55; lane misc-a2, 2026-12-07; misc-a-RESULT.md W-META-1):
SplitConformalRegressor (kind 0), SplitConformalClassifier (1), CrossConformalRegressor (2) and
ConformalizedQuantileRegressor (3), MAPIE's classes over a nested Mojolearn estimator, through the member ABI, so the C
library and every adapter over it serve what bindings/mojolearn/_conformal_estimators.py serves, with NO Python.

ONE BODY. Every conformal computation is the doors' request (conformal/request.mojo words: CR_SPLIT, CR_SORTED_IV,
CR_CLASS, CR_CLASS_SETS, CR_FOLDS, CR_CROSS_IV, CR_AGGREGATE, CR_CQR, CR_CQR_IV) run on the route's conformal entry
(core/member_route_rows_conformal.mojo: conformal/host_entry.mojo on the CPU column, conformal/native_entry.mojo on a GPU
column: the same request words as bindings/conformal_estimator_door.mojo's `conf_run`, so the same bits on the same
column); the fold bookkeeping is conformal/cross.mojo's (`fold_words`, `group_by_fold`, `fold_rows`, `complement_rows`,
`scatter_words`, `copy_words`), the label codes conformal/common.mojo `codes_from_labels`, the checks
conformal/door_run.mojo's. What the door decided on Python objects is decided here on typed values in the door's order
and words (bindings/conformal_estimator_door.mojo; its line numbers name each step below).

THE NESTED ESTIMATOR. The construction (core/member_host_params.mojo `member_host_named_state`, W-META-1) gave this
state its OWN copy of the caller's estimator (fitted when the caller's was fitted: WIRING W-META-2 of misc-a2-RESULT.md)
and packed that copy's C handle bits into NEW word CONF_W_EST; the member owns it (freed at FREE). The door's
`est_clone` / `est_call` (the model-selection owner's compiled entry) are the core's own construction and call bodies
here: an unfitted copy is made by name from a state's record (`member_host_named_state` + the state table's mint), a fit
runs the C fit's core steps (core/held_state_fit.mojo: core/member_state_ops.mojo `member_state_fit`'s, which this
module cannot import: the state ops publish this member, so the import would be a module cycle), a prediction `member_host_call_result` (the casts, the
label decoding and the output in the estimator's own dtype). None as the estimator: MAPIE's defaults, made by name
(LinearRegression(), LogisticRegression(), QuantileRegressor(alpha=0.0)) at the fit that needs one, as the door clones
its prototype there.

THE METHODS are ADMIT methods (C59; core/schema/conformal.json): the call's FINALS (`call.values`, the method's params
in schema order) and its array block (`call.arrays`: X and y AS GIVEN, any numeric dtype, row-major) are read here; the
answers are RESULT fields appended to `call.result_sink` (y_pred in the estimator's own dtype and rank; the intervals
float64 (n, 2, n_levels) and the sets uint8 (n, n_classes, n_levels): rank-3 fields with their extents). Queries:
  1 fit (SplitConformal*, ConformalizedQuantileRegressor)   2 conformalize / fit_conformalize
  3 predict_interval / predict_set                          4 predict
The fitted attributes are export blocks by name (CONF_BLOCK_*): conformity_scores_, folds_, and the held estimators
(estimator_, estimators_; residual_estimator_, the one of `ests_` that SplitConformalRegressor's normalized score
keeps) as [family, C handle] int64 pairs (WIRING W-META-ATTR: the core answers a fitted copy the
caller owns). The index walk exports none: a conformal state is not saved by the archive (its nested estimators are
other states); set_params of a fitted one is refused by the carry, as the door's set_params rebuilt it unfitted.

A SESSION'S TENSORS (lanes w1143, w1184): X and y lent where they lie are read there: the held models' rows in a slot, the
targets and the predictions as the request's lent inputs (conformal/model_answer.mojo), and predict, predict_interval and
predict_set leave their answers on the device. What comes home is the fitted state: the scores, which are the attribute
conformity_scores_, with their ascending copies, the quantiles and the folds.

LIFETIME: every nested state this member made or was given is owned by it and freed at FREE (or when a refit replaces
it); nothing points into a caller's buffer after a call. SECOND BINARY: the C library only (it reads the C state table,
a named process slot shared by name and layout: two copies of this code act on one table). No module state.

COST (AGENTS.md "Care"): per call the door's steps: one nested predict (two for CQR, k + 1 fits for CCR's folds), the
casts of y and the predictions to float64 (split across the host cores: core/admitted_cast_elements.mojo), the finite
scans (split), one request on the column (its bodies split across the cores or run on the device). The fold row
gathers split across the host cores (`_take_rows`). Nothing per row in a serial loop here: the loops below run over
the folds, the levels, the three quantile models or a call's few values.
"""
from std.memory.alloc import unsafe_alloc
from core.seed_none import seed_of_none, SEED_NONE_MODEL, SEED_NONE_SPLITTER
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_call_from_spans, member_unsupported, MEMBER_OP_CAPABILITIES,
    MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_EXPORT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_EXPORT, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_FAMILY, MEMBER_OP_IMPORT,
    MEMBER_CAN_IMPORT,
)
from core.member_dtypes import (
    member_dtype_bytes, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_I8, MEMBER_U32,
    MEMBER_DTYPE_MASK,
)
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_QUERY
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.abi.abi_given import MEMBER_ROWS_TOGETHER
from core.io.io_core import member_device_x, member_handoff_route
# lane w1143: a session's tensors as the arrays of fit, conformalize and fit_conformalize
from core.device_array_rule import DEVICE_ARRAY_OWN, DEVICE_LEND_KEEPS
from core.device_lent import LentAnswers, lent_home, lent_home_counted, words_home
from core.device_route import DeviceRoute
from core.device_write import on_device
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT
from core.abi.abi_core import MEMBER_OP_FIT
from core.io.io_core import MemberHandoff, member_handoff_home, member_words_view
from core.io.io_lent import MemberLent
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_columns import member_handoff_rows
from core.member_host_make import member_host_mask
from core.member_predict_dst import MemberLeft
from core.member_held_block import MEMBER_BLOCK_HELD, MEMBER_HELD_CARRY
from core.member_labels import MemberLabels
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_DICT, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import schema_float_repr
from core.member_host_make import MemberNamed
from core.host_door_api import member_host_call_result
from core.member_host_cast import MEMBER_LAYOUT_COLUMN_MAJOR
from core.member_host_params import member_host_named_state
from core.member_state_table import member_state_find
from core.member_state_drop import member_state_free_made, member_state_mint_or_free  # lane w904: the one hand-off
from core.held_state_fit import held_state_fit, state_fit_reads_y  # lane w1072: the fit of a held state, one body with a boosting's start
from core.meta_words import META_EXPORT_RELEASE  # audit iterimp-save: THE NESTED ADOPTION of a carried fit
from core.result_store import ResultArray
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_finite_scan import host_all_finite_f64
from core.admitted_cast_elements import admitted_cast_elements
from core.hotpath_impl import HP_F32, HP_F64, HP_I32, HP_I64, HP_U8, HP_I8, HP_U32
from core.member_hp_dtype import member_hp_dtype as _hp  # lane dedup-core: the one body
from core.d64_words import dw
from conformal.common import F64P, I32P, codes_from_labels, tasks_for
from conformal.cross import (
    FoldRows, group_by_fold, complement_rows, fold_rows, fold_words, scatter_words, copy_words, METHOD_BASE,
)
from conformal.cqr import cqr_quantile_levels
from conformal.door_run import conf_levels_changed, conf_classes_ascending, conf_level_outside, conf_same as _same
from conformal.classify import CLASS_LAC, CLASS_RAPS, LAST_FALSE, LAST_TRUE, LAST_RANDOMIZED
from conformal.request import (
    ConfReq, CR_SPLIT, CR_SORTED_IV, CR_CLASS, CR_CLASS_SETS, CR_FOLDS, CR_CROSS_IV, CR_AGGREGATE, CR_CQR, CR_CQR_IV,
    CR_CHECK, CR_CODES, CR_LOG, CR_PLACE, CHECK_CODES, CHECK_FINITE, LENT_IN0, LENT_OUT0,
)
from conformal.model_answer import ConfNumbers, ModelAnswer
from conformal.conformal_schema import (
    CONF_W_KIND, CONF_W_EST, CONF_W_EST2, CONF_W_EST3, CONF_W_SCORE, CONF_W_PREFIT, CONF_W_SEED_GIVEN, CONF_W_SEED,
    CONF_W_KREG_GIVEN, CONF_W_KREG, CONF_W_LAMBDA, CONF_W_METHOD, CONF_W_CV, CONF_W_LEVELS, CONF_W_FORM, CONF_HEAD,
    CONF_FORM_SCALAR,
)

comptime CONF_KIND_SCR = 0
comptime CONF_KIND_SCC = 1
comptime CONF_KIND_CCR = 2
comptime CONF_KIND_CQR = 3

#: the methods' queries (core/schema/conformal.json)
comptime CONF_Q_FIT = 1
comptime CONF_Q_CONFORMALIZE = 2
comptime CONF_Q_INTERVAL = 3
comptime CONF_Q_PREDICT = 4

#: the attributes' export blocks, by name
comptime CONF_BLOCK_SCORES = MEMBER_BLOCK_FAMILY        # conformity_scores_ float64 rows x cols
comptime CONF_BLOCK_FOLDS = MEMBER_BLOCK_FAMILY + 1     # folds_ int32 1 x n
comptime CONF_BLOCK_ESTIMATOR = MEMBER_BLOCK_FAMILY + 2  # estimator_ int64 [family, C handle]
comptime CONF_BLOCK_ESTIMATORS = MEMBER_BLOCK_FAMILY + 3  # estimators_ int64 m x [family, C handle]
#: the model file walk's own blocks (leftovers2; THE WALK below), float64 1 x n each
comptime CONF_BLOCK_WORDS = MEMBER_BLOCK_FAMILY + 4
comptime CONF_BLOCK_SORTED = MEMBER_BLOCK_FAMILY + 5
comptime CONF_BLOCK_SORTED_LOW = MEMBER_BLOCK_FAMILY + 6
comptime CONF_BLOCK_SORTED_HIGH = MEMBER_BLOCK_FAMILY + 7
comptime CONF_BLOCK_Q = MEMBER_BLOCK_FAMILY + 8
comptime CONF_BLOCK_Q_RAND = MEMBER_BLOCK_FAMILY + 9
comptime CONF_BLOCK_KS = MEMBER_BLOCK_FAMILY + 10
comptime CONF_BLOCK_KEPT_LEVELS = MEMBER_BLOCK_FAMILY + 11
comptime CONF_BLOCK_RESIDUAL = MEMBER_BLOCK_FAMILY + 12  # residual_estimator_ int64 [family, C handle]
#: CONF_BLOCK_WORDS: [estimator_ mode, estimators_ mode, held estimators_ count, conformity_scores_ rows, cols,
#: conformalized, the class draw's seed (its uint64 bits)]; a mode: 0 none, -1 a state this one owns (in the held
#: block: estimator_ first, then estimators_), k + 1 the construction's copy k (estimator_), 1 the construction's
#: copies (estimators_)
comptime _WALK_WORDS = 7
comptime _WALK_COUNT = 11

comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F64Words = MutPointer[Float64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _VP = MutPointer[SchemaValue, MutUntrackedOrigin]
comptime _RESULTS = MutPointer[List[ResultArray], MutUntrackedOrigin]


struct ConfState(Movable):
    """One conformal member state (module note)."""
    var kind: Int
    var given: List[Int]      # the nested estimator copies the construction gave (owned): 0, 1 or 3 handles
    var score: Int
    var prefit: Bool
    var seed_given: Bool
    var seed: Int
    var kreg_given: Bool
    var kreg: Int
    var lam: Float64
    var method: Int
    var cv: Int
    var levels: List[Float64]
    var levels_form: Int
    # fitted
    var est_: Int             # estimator_ (0 none); owned when `own_est`
    var own_est: Bool
    var ests_: List[Int]      # estimators_ (owned when `own_ests`)
    var own_ests: Bool
    var scores: List[Float64]
    var scores_rows: Int
    var scores_cols: Int
    var sorted: List[Float64]
    var sorted_low: List[Float64]
    var sorted_high: List[Float64]
    var q: List[Float64]
    var q_rand: List[Float64]
    var ks: List[Float64]
    var class_seed: UInt64
    var kept_levels: List[Float64]
    var conformalized: Bool
    var folds: List[Int32]
    var pair: List[Int64]     # an estimator export's [family, handle] words (alive until the next export)
    var walk: List[Float64]   # the model file walk's CONF_BLOCK_WORDS (exported, or imported before the held states)

    def __init__(out self, kind: Int):
        self.kind = kind
        self.given = List[Int]()
        self.score = 0
        self.prefit = False
        self.seed_given = False
        self.seed = 0
        self.kreg_given = False
        self.kreg = -1
        self.lam = 0.01
        self.method = 0
        self.cv = 5
        self.levels = List[Float64]()
        self.levels_form = CONF_FORM_SCALAR
        self.est_ = 0
        self.own_est = False
        self.ests_ = List[Int]()
        self.own_ests = False
        self.scores = List[Float64]()
        self.scores_rows = 0
        self.scores_cols = 0
        self.sorted = List[Float64]()
        self.sorted_low = List[Float64]()
        self.sorted_high = List[Float64]()
        self.q = List[Float64]()
        self.q_rand = List[Float64]()
        self.ks = List[Float64]()
        self.class_seed = UInt64(0)
        self.kept_levels = List[Float64]()
        self.conformalized = False
        self.folds = List[Int32]()
        self.pair = List[Int64]()
        self.walk = List[Float64]()


comptime _StatePtr = MutPointer[ConfState, MutUntrackedOrigin]


def _name(kind: Int) -> String:
    if kind == CONF_KIND_SCR:
        return String("SplitConformalRegressor")
    if kind == CONF_KIND_SCC:
        return String("SplitConformalClassifier")
    if kind == CONF_KIND_CCR:
        return String("CrossConformalRegressor")
    return String("ConformalizedQuantileRegressor")


# ---------------------------------------------------------------- the nested states (the door's native estimator ABI)


def _bits_handle(word: Float64) -> Int:
    """A handle packed as its int64 bits (SCHEMA_PACK_WORD_BITS)."""
    return Int(bitcast[DType.int64](word))


def _mint(var made: MemberNamed) raises -> Int:
    """A state the member made into the C state table (a full table frees it first)."""
    var record = MemberSchemaRecord()
    swap(record, made.record)
    return member_state_mint_or_free(made.plan, made.state, record^)


def _clone(handle: Int) raises -> Int:
    """`est_clone` (:73): an UNFITTED state made by name from the state's own record (its class and named values; a
    META by its admission), minted. Once per clone."""
    var entry = member_state_find(handle)
    if not entry[].record.named():
        raise Error("ValueError: mojolearn core: the nested estimator was made by mojolearn_member_new; make it by name")
    return _mint(member_host_named_state(entry[].record.index, entry[].record.keys, entry[].record.values))


def _clone_with(handle: Int, key: String, value: SchemaValue) raises -> Int:
    """`est_clone` then `est_set_params({key: value})` (:749-753): one construction from the record's values with `key`
    replaced (or added)."""
    var entry = member_state_find(handle)
    if not entry[].record.named():
        raise Error("ValueError: mojolearn core: the nested estimator was made by mojolearn_member_new; make it by name")
    var keys = entry[].record.keys.copy()
    var values = entry[].record.values.copy()
    var found = False
    for k in range(len(keys)):  # small-loop(the nested estimator's named values)
        if keys[k] == key:
            values[k] = value.copy()
            found = True
    if not found:
        keys.append(key.copy())
        values.append(value.copy())
    return _mint(member_host_named_state(entry[].record.index, keys, values))


def _default(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """MAPIE's default estimator (the door's connected prototypes, :26-33), made by name."""
    var index = schema_find(name)
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named '" + name + "' in this library's schema")
    return _mint(member_host_named_state(index, keys, values))


def _default_of(kind: Int) raises -> Int:
    if kind == CONF_KIND_SCC:
        return _default(String("LogisticRegression"), List[String](), List[SchemaValue]())
    if kind == CONF_KIND_CQR:
        var keys: List[String] = [String("alpha")]
        var values = List[SchemaValue]()
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.0, String("")))
        return _default(String("QuantileRegressor"), keys, values)
    return _default(String("LinearRegression"), List[String](), List[SchemaValue]())


def _fit(handle: Int, x: MemberMatrix, y: MemberMatrix) raises:
    """`_fit_kw` with no fit_params."""
    _fit_kw(handle, x, y, _Kw())


def _fit_kw(handle: Int, x: MemberMatrix, y: MemberMatrix, kw: _Kw) raises:
    """`est_call(est, "fit", (X, y), **fit_params)` (:122): the one fit of a state another state holds
    (core/held_state_fit.mojo). `kw` the fit_params (leftovers3: sample_weight as the fit's weights, every other entry a
    fit keyword: `_keywords`)."""
    held_state_fit(member_state_find(handle), x, y, kw.weights, kw.keys, kw.values)


def _call(handle: Int, operation: Int, x: MemberMatrix, there: Bool = False) raises -> ModelAnswer:
    """`_call_kw` with no predict_params."""
    return _call_kw(handle, operation, x, _Kw(), there)


def _call_kw(handle: Int, operation: Int, x: MemberMatrix, kw: _Kw, there: Bool = False) raises -> ModelAnswer:
    """`est_call(est, "predict" | "predict_proba", (X,), **predict_params)` (:151, :321): the nested state's call with
    its outputs sized and kept by the core (its casts, label decoding and own output dtype), the predict_params its
    keywords (leftovers3). Its first output. `there` (lane w1184): X lies in a slot and the answer stays on the device where
    the model can leave it there; one that it makes on the host all the same is counted."""
    var entry = member_state_find(handle)
    if kw.weights.given():
        # (lane w1373) predict_params' sample_weight, which no model's prediction takes: it was dropped without a word
        var asked = String("predict_proba") if operation == MEMBER_OP_PREDICT_PROBA else String("predict")
        raise Error("TypeError: " + entry[].record.name + "." + asked
            + "() got an unexpected keyword argument 'sample_weight'")
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = x
    var kept = List[ResultArray]()
    member_host_call_result(entry[].plan, entry[].record, operation, call, kw.keys, kw.values, kept, answers_there=there)
    if len(kept) == 0:
        raise Error("RuntimeError: mojolearn core: the nested estimator's call answered no output")
    # moved out, not copied (audit-misc: was a copy of the whole output per call, per fold model)
    var said = ModelAnswer(kept.pop(0))
    if there and not said.there():
        lent_home_counted()
    return said^


# ---------------------------------------------------------------- the call's inputs (C59: the finals and the arrays)


struct _In(Movable):
    """One array of the call's array block, as given."""
    var data: Int
    var rows: Int
    var cols: Int
    var rank: Int
    var dtype: Int
    #: wave 10: a Fortran-order matrix (MOJOLEARN_LAYOUT_COLUMN_MAJOR, R / Julia / MATLAB): kept by pointer; the nested
    #: estimator's call resolves the layout bit (core/member_host_door.mojo member_host_cast), the rows this member
    #: reads itself are gathered in that order (`_take_rows`)
    var column_major: Bool
    #: (lane w1143) `data` is a device address: a session lent the method its float32 rows, or int32 labels, where they lie
    #: (core/member_array_block.mojo `member_array_lent_method`); `_model_rows` and `_brought` read such an array
    var lent: Bool
    #: (lane w1184) and the session keeps the call's answers on the device
    var keeps: Bool

    def __init__(out self):
        self.lent = False
        self.keeps = False
        self.data = 0
        self.rows = 0
        self.cols = 0
        self.rank = 0
        self.dtype = MEMBER_F32
        self.column_major = False

    def matrix(self) -> MemberMatrix:
        return MemberMatrix(self.data, self.rows, self.cols if self.cols > 0 else 1,
                            self.dtype | (MEMBER_LAYOUT_COLUMN_MAJOR if self.column_major else 0))


def _array(call: _CallPtr, i: Int, who: String, name: String) raises -> _In:
    """Array `i` of the block (the method's declared order): rank 1 or 2, a numeric dtype, C or Fortran order (wave 10,
    box job cpc1-0089: a Fortran-order X_train / X_conformalize from Julia and MATLAB was refused 'must be row-major (C
    order)'; it is kept by pointer with `column_major`)."""
    var a = _In()
    if i >= call[].array_count or call[].arrays == 0 or _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=i] == 0:
        raise Error("TypeError: " + who + "() missing required argument: '" + name + "'")
    a.data = _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=i]
    a.rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=i]) if call[].array_ranks != 0 else 1
    var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=i]) if call[].array_dtypes != 0 else MEMBER_F32
    a.dtype = word & MEMBER_DTYPE_MASK
    if a.rank < 1 or a.rank > 2 or call[].array_shapes == 0:
        raise Error("ValueError: " + who + ": " + name + " must be one- or two-dimensional")
    var extents = _I64P(unsafe_from_address=_IntP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i])
    a.rows = Int(extents[unsafe_offset=0])
    a.cols = Int(extents[unsafe_offset=1]) if a.rank == 2 else 0
    # one row or one column is the same layout either way (the bit dropped)
    a.column_major = (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and a.rank == 2 and a.rows > 1 and a.cols > 1
    if on_device(word):
        if (word & DEVICE_ARRAY_OWN) == 0:
            raise Error("TypeError: " + who + ": " + name + " is a device array (a CUDA / ROCm DLPack tensor); this method "
                + "reads host arrays only: copy it to the host first")
        a.lent = True
        var lend = _I64P(unsafe_from_address=a.data)  # (the session's own record: its address first, its marks in word 5)
        a.keeps = (Int(lend[unsafe_offset=5]) & DEVICE_LEND_KEEPS) != 0
        a.data = Int(lend[unsafe_offset=0])
    return a^


struct _Lent(Movable):
    """What the lent arrays of one call became (lane w1143): slots of the held models' store, or host words, alive until the
    method returns or raises."""
    var slots: List[MemberLent]
    var home: List[List[Float32]]

    def __init__(out self):
        self.slots = List[MemberLent]()
        self.home = List[List[Float32]]()


def _brought(mut a: _In, mut held: _Lent) raises:
    """A lent array brought home, once and counted (core/device_lent.mojo `lent_home`): `a` is host words from here on. Nothing
    for a host array."""
    if not a.lent:
        return
    held.home.append(lent_home(a.data, a.rows * max(a.cols, 1)))  # (int32 labels as their bits: `a.dtype` stays)
    a.data = Int(held.home[len(held.home) - 1].unsafe_ptr())
    a.lent = False


def _model_reads(handle: Int, operation: Int) raises -> Bool:
    """Whether the held model `handle` reads the X of `operation` in a slot, as its state stands."""
    var entry = member_state_find(handle)
    return member_handoff_route(entry[].plan.route) and member_device_x(member_host_mask(entry[].plan, entry[].state), operation)


def _takes_lent(s: _StatePtr) -> Bool:
    """Whether a session lends this class's methods its tensors: where the estimator this state was given is fitted on rows
    in a slot, or (prefit) predicts them there; the default ones are linear models, which are. Asked with the state's
    capabilities."""
    try:
        if len(s[].given) == 0 or s[].given[0] == 0:
            return True
        return _model_reads(s[].given[0], MEMBER_OP_PREDICT if s[].prefit else MEMBER_OP_FIT)
    except:
        return False


def _fit_reads_y(handle: Int) raises -> Bool:
    """Whether the model `handle` is fitted on a y in a slot beside its X, by the rule a session's own fit of it goes by
    (core/held_state_fit.mojo `state_fit_reads_y`)."""
    var entry = member_state_find(handle)
    return state_fit_reads_y(entry, member_host_mask(entry[].plan, entry[].state))


def _model_rows(mut a: _In, there: Bool, handle: Int, mut held: _Lent) raises -> MemberMatrix:
    """The array as the held model `handle` is given it: a host array as it is; a lent one in a slot, copied device to device,
    where the model reads it there (`there`), else brought home."""
    if a.lent and there:
        held.slots.append(MemberLent(member_state_find(handle)[].plan.route, a.data, a.rows, max(a.cols, 1), a.dtype))
        var view = held.slots[len(held.slots) - 1].slot.view()
        view.dtype = a.dtype
        return view
    _brought(a, held)
    return a.matrix()


def _fit_rows(mut x: _In, mut y: _In, handle: Int, mut held: _Lent, mut y_view: MemberMatrix) raises -> MemberMatrix:
    """X and y (`y_view`) as a fit of the model `handle` is given them (`_model_rows`)."""
    var there = x.lent and _model_reads(handle, MEMBER_OP_FIT)
    var x_view = _model_rows(x, there, handle, held)
    y_view = _model_rows(y, there and y.lent and _fit_reads_y(handle), handle, held)
    return x_view


def _rows(call: _CallPtr, who: String) raises -> MemberMatrix:
    """`predict`'s X: the declared array, or the call's own X (lane w833: how the inspection functions and the scorers
    hand a prediction's rows; it was refused as a missing argument, which MAPIE serves). A hand-off slot goes to the
    held model's call as it is: that call opens it."""
    if call[].array_count == 0 and (call[].x.home == MEMBER_HOME_HANDOFF or call[].x.given()):
        return call[].x
    return _array(call, 0, who, "X").matrix()


def _rows_of(call: _CallPtr, who: String, models: List[Int], operation: Int, mut held: _Lent, mut there: Bool) raises -> MemberMatrix:
    """`_rows` of a call the held `models` answer (lane w1184): an X a session lent is a slot where every one of them reads
    `operation`'s there, else it comes home. `there`: it is a slot and the session keeps the call's answers on the device."""
    there = False
    if call[].array_count == 0:
        return _rows(call, who)
    var a = _array(call, 0, who, "X")
    var reads = a.lent and len(models) > 0
    for i in range(len(models)):  # driver-loop: over the held models (one capability question each)
        reads = reads and _model_reads(models[i], operation)
    there = reads and a.keeps
    return _model_rows(a, reads, models[0] if reads else 0, held)


def _reads_handoff(s: _StatePtr) -> Bool:
    """Every FITTED model this wrapper predicts with (estimator_, estimators_) reads a hand-off X, by its own capability
    answer; False before a fit. Asked once with the state's capabilities."""
    try:
        if s[].est_ != 0 and not member_device_x(member_state_find(s[].est_)[].record.mask, MEMBER_OP_PREDICT):
            return False
        for i in range(len(s[].ests_)):  # driver-loop: over the fold models (one word each)
            if not member_device_x(member_state_find(s[].ests_[i])[].record.mask, MEMBER_OP_PREDICT):
                return False
    except:
        return False
    return s[].est_ != 0 or len(s[].ests_) > 0


def _rows_together(s: _StatePtr) -> Int:
    """MEMBER_ROWS_TOGETHER where a fitted model this wrapper predicts with has it (lane w839); 0 before a fit."""
    var seen = 0
    try:
        if s[].est_ != 0:
            seen = member_state_find(s[].est_)[].record.mask
        for i in range(len(s[].ests_)):  # driver-loop: over the fold models (one word each)
            seen |= member_state_find(s[].ests_[i])[].record.mask
    except:
        pass
    return seen & MEMBER_ROWS_TOGETHER


def _value(call: _CallPtr, k: Int) -> SchemaValue:
    """The method's final value k (`call.values`, C59); None when absent."""
    if call[].values == 0 or k >= call[].value_count:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    return _VP(unsafe_from_address=call[].values)[unsafe_offset=k].copy()


def _repr(v: SchemaValue) -> String:
    """Python's repr of a scalar value (the door's `repr(value)` in a refusal)."""
    if v.kind == SCHEMA_VALUE_TEXT:
        return "'" + v.text + "'"
    if v.kind == SCHEMA_VALUE_NONE:
        return String("None")
    if v.kind == SCHEMA_VALUE_BOOL:
        return String("True") if v.number != 0.0 else String("False")
    if v.kind == SCHEMA_VALUE_INT:
        return String(Int(v.integer))
    if v.kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(v.number)
    return String("<value>")


def _flag(v: SchemaValue, who: String, name: String) raises -> Bool:
    """`conf_flag`: exactly True or False."""
    if v.kind != SCHEMA_VALUE_BOOL:
        raise Error("TypeError: " + who + ": " + name + " must be True or False")
    return v.number != 0.0


struct _Kw(Movable):
    """fit_params / predict_params as the nested estimator's call reads them (leftovers3): `weights` the
    sample_weight array (none: not given), `keys` / `values` every other entry (an array as an ARRAY value, a number or a
    text as given). `weights_at` (lane w1373): the place of the sample_weight array in the call's block, -1 none."""
    var keys: List[String]
    var values: List[SchemaValue]
    var weights: MemberMatrix
    var weights_at: Int

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.weights = MemberMatrix()
        self.weights_at = -1


def _key_at(call: _CallPtr, i: Int) -> String:
    """The caller's name of array `i` of the block (`call.array_keys`; "" none)."""
    if call[].array_keys == 0:
        return String("")
    var at = _IntP(unsafe_from_address=call[].array_keys)[unsafe_offset=i]
    if at == 0:
        return String("")
    var p = _U8P(unsafe_from_address=at)
    var bytes = List[UInt8]()
    var n = 0
    while p[unsafe_offset=n] != UInt8(0):  # small-loop(one array name's bytes)
        bytes.append(p[unsafe_offset=n])
        n += 1
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


#: the declared arrays of every method that takes fit_params / predict_params (X_train, y_train; X_conformalize,
#: y_conformalize; X, y): the block's entries after them are the dicts' arrays
comptime _DECLARED = 2


def _named_by(v: SchemaValue, key: String) -> Bool:
    """Whether the DICT `v` names `key` (None names nothing)."""
    if v.kind != SCHEMA_VALUE_DICT:
        return False
    for j in range(len(v.keys)):  # small-loop(the dict's entries: a few)
        if v.keys[j] == key:
            return True
    return False


def _first_entry(call: _CallPtr, i: Int, key: String) -> Bool:
    """Whether entry `i` is the first of the block's entries (after the declared arrays) named `key`."""
    for p in range(_DECLARED, i):  # small-loop(the call's arrays)
        if _key_at(call, p) == key:
            return False
    return True


def _take_entry(call: _CallPtr, i: Int, key: String, who: String, mut kw: _Kw) raises:
    """Array entry `i` of the block as the keyword `key`: sample_weight the nested fit's weights (borrowed), any other
    an ARRAY keyword value (one float64 copy, once per call)."""
    var a = _array(call, i, who, key)
    if key == "sample_weight":
        kw.weights = a.matrix()
        kw.weights_at = i
        return
    var count = a.rows * (a.cols if a.cols > 0 else 1)
    var words: List[Float64]
    if a.column_major:
        # a Fortran-order matrix keyword: its rows gathered once into C order, then the one float64 copy
        var every = List[Int](capacity=a.rows)
        for r in range(a.rows):  # small-loop(the keyword array's rows, once per such call)
            every.append(r)
        var c_order = _take_rows(a, every)
        words = _f64(Int(c_order.unsafe_ptr()), count, a.dtype, who, key)
        _ = len(c_order)  # read through its address above (AGENTS.md part 6)
    else:
        words = _f64(a.data, count, a.dtype, who, key)
    kw.keys.append(key.copy())
    kw.values.append(SchemaValue(SCHEMA_VALUE_ARRAY, words^, a.cols, List[String]()))


def _keywords(call: _CallPtr, v: SchemaValue, who: String, name: String, unnamed: Bool) raises -> _Kw:
    """`keywords_of` (:104): fit_params / predict_params are None or a dict whose entries the nested estimator's fit /
    call takes as keywords. THE C FORM (leftovers3; misc-a2 left it refused): the dict is a DICT naming its entries,
    each array entry given in the method's array block under its name (after the declared arrays; the method is
    "named"), a number entry as the DICT's number. sample_weight becomes the nested fit's weights (the C fit's weight
    view, borrowed), any other array an ARRAY keyword value (one float64 copy, once per call), a number a FLOAT
    keyword. Once per call.
    Audit fix-cpp-args (2026-12-10): `unnamed` (a method with ONE dict param): a block entry after the declared arrays
    that the DICT does not name is the dict's array entry too (the C++, Rust, Go and Mojo forms take the dict's arrays
    as their own list argument, so a caller gives `{{"sample_weight", w}}` and no DICT naming it: the core read only
    what the DICT named and dropped that array without a word). Python's block holds only what its DICT names, so its
    calls are unchanged. A key given twice is one array, the first given (Python's `_dict_of_block`)."""
    var kw = _Kw()
    if v.kind != SCHEMA_VALUE_NONE and v.kind != SCHEMA_VALUE_DICT:
        raise Error("TypeError: " + who + ": " + name + " must be None or a dict")
    if unnamed:
        for i in range(_DECLARED, call[].array_count):  # small-loop(the call's arrays)
            var key = _key_at(call, i)
            if key != "" and not _named_by(v, key) and _first_entry(call, i, key):
                _take_entry(call, i, key, who, kw)
    if v.kind == SCHEMA_VALUE_NONE:
        return kw^
    for j in range(len(v.keys)):  # small-loop(the dict's entries: a few)
        ref key = v.keys[j]
        var found = -1
        for i in range(call[].array_count):  # small-loop(the call's arrays)
            if _key_at(call, i) == key:
                found = i
        if found < 0:
            kw.keys.append(key.copy())
            if j < len(v.texts) and v.texts[j].byte_length() > 0:
                # (lane w1373) an entry that is a text (a boosting's prediction_type): it reached the model as a NaN
                kw.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, v.texts[j].copy()))
                continue
            kw.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, v.numbers[j] if j < len(v.numbers) else 0.0, String("")))
            continue
        _take_entry(call, found, key, who, kw)
    return kw^


def _choice(v: SchemaValue, who: String, name: String, options: List[String]) raises -> Int:
    """`conf_choice` (bindings/conformal_unpack.mojo:163)."""
    if v.kind == SCHEMA_VALUE_TEXT:
        for i in range(len(options)):  # small-loop(option words)
            if v.text == options[i]:
                return i
    var listed = String("")
    for i in range(len(options)):  # small-loop(option words)
        listed += ("'" if i == 0 else ", '") + options[i] + "'"
    raise Error("ValueError: " + who + ": " + name + " must be one of " + listed + ", got " + _repr(v))


# ---------------------------------------------------------------- float64 views (the door's conf_vec / conf_mat)
# (conformal/model_answer.mojo `ConfNumbers`: a float64 copy of an array or of a nested output, or its words on the device)


# _hp: deleted by lane dedup-core (2026-12-10); the one body is core/member_hp_dtype.mojo, imported as `_hp`.


def _f64(data: Int, count: Int, dtype: Int, who: String, name: String) raises -> List[Float64]:
    """`count` elements of `dtype` at `data` as float64 words (one cast, split across the host cores), finite."""
    # every word is written by the cast (audit-misc: no zero fill first); an empty array keeps one zero word. The
    # dtype refusal is `_f64_into`'s, for an empty array too
    var words = List[Float64](unsafe_uninit_length=count) if count > 0 else List[Float64](length=1, fill=0.0)
    _f64_into(data, count, dtype, who, name, Int(words.unsafe_ptr()))
    return words^


def _f64_into(data: Int, count: Int, dtype: Int, who: String, name: String, dst: Int) raises:
    """`_f64` into the caller's `count` float64 words at `dst` (one cast, split across the host cores), finite."""
    var code = _hp(dtype)
    if code < 0:
        raise Error("TypeError: " + who + ": " + name + " must hold numbers")
    if count > 0:
        _ = admitted_cast_elements(data, code, dst, HP_F64, count)
        if not host_all_finite_f64(_F64Words(unsafe_from_address=dst), count):
            raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")


def _first_refused(call: _CallPtr, address: Int, count: Int, check: Int, k_classes: Int) raises -> Int:
    """The first of the `count` float64 words at device `address` that CR_CHECK's test `check` refuses, or -1: the host
    scans' question asked where the words lie; two words come home."""
    var home: Array[Int64, 2] = [Int64(-1), Int64(0)]
    var req = ConfReq(CR_CHECK)
    req.in0 = address
    req.n = count
    req.k = k_classes
    req.kind = check
    req.lent = LENT_IN0
    req.out0 = Int(home.unsafe_ptr())
    _run(call, req)
    return Int(home[0])


def _numbers(call: _CallPtr, lies: Bool, data: Int, count: Int, dtype: Int, who: String, name: String) raises -> ConfNumbers:
    """`count` numbers of `dtype` at `data` as finite float64 words: `_f64`'s host copy, or (`lies`, lane w1184: `data` is a
    device address whose owner outlives the answer) read there, their finiteness tested there."""
    var out = ConfNumbers()
    if not lies:
        out.words = _f64(data, count, dtype, who, name)
        return out^
    if not out.lie_at(call[].route, data, count, dtype):
        # (an int64 answer, a classifier's labels read as a regressor's values: float64 holds no 64-bit integer on the device)
        var home = lent_home[DType.int64](data, count)
        out.words = _f64(Int(home.unsafe_ptr()), count, dtype, who, name)
        _ = len(home)  # read through its address above
        return out^
    if _first_refused(call, out.at, count, CHECK_FINITE, 0) >= 0:
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return out^


def _vec(call: _CallPtr, a: _In, who: String, name: String) raises -> ConfNumbers:
    """`conf_vec` of a given array: one-dimensional (a (n, 1) array is two-dimensional, as NumPy's is). A y a session lent is
    read where it lies: its owner is the session."""
    if a.rank != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    var out = _numbers(call, a.lent, a.data, a.rows, a.dtype, who, name)
    out.n = a.rows
    return out^


def _vec_of(call: _CallPtr, i: Int, who: String, name: String) raises -> ConfNumbers:
    """`_vec` of array `i` of the call."""
    return _vec(call, _array(call, i, who, name), who, name)


def _out_vec(call: _CallPtr, told: ModelAnswer, who: String, name: String) raises -> ConfNumbers:
    """`conf_vec` of a nested output (`predict_vec`, :148), whose holder names it after the last read of the answer."""
    ref r = told.said[0]
    if r.rank != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    var out = _numbers(call, r.on_device(), r.device_word(0) if r.on_device() else Int(r.data.unsafe_ptr()), r.rows,
                       r.dtype & MEMBER_DTYPE_MASK, who, name)
    out.n = r.rows
    return out^


def _out_mat(call: _CallPtr, told: ModelAnswer, who: String, name: String) raises -> ConfNumbers:
    """`conf_mat` of a nested output (:321), as `_out_vec`."""
    ref r = told.said[0]
    if r.rank != 2 or r.rows < 1 or r.cols < 1:
        raise Error("ValueError: " + who + ": " + name + " must be two-dimensional")
    var out = _numbers(call, r.on_device(), r.device_word(0) if r.on_device() else Int(r.data.unsafe_ptr()),
                       r.rows * r.cols, r.dtype & MEMBER_DTYPE_MASK, who, name)
    out.n = r.rows
    out.cols = r.cols
    return out^


# ---------------------------------------------------------------- the column's run, the levels, the seed


def _run(call: _CallPtr, req: ConfReq) raises:
    """The request on the route's conformal entry (`conf_run`): the host bodies on the CPU column, the device's on a
    GPU column. Every buffer the request names is alive through the call."""
    var words = req.words()
    var aa: List[Int] = [Int(words.unsafe_ptr())]
    var pp: List[Int] = [len(words)]
    _ = entry_ref_call(call[].route.entry, 0, aa, pp, List[Float64]())
    _ = len(words)


def _levels(s: _StatePtr, who: String) raises -> List[Float64]:
    """`conf_levels` (bindings/conformal_unpack.mojo:106): at least one level, each strictly in (0, 1)."""
    var n = len(s[].levels)
    if n < 1:
        raise Error("ValueError: " + who + ": confidence_level must hold at least one level")
    var bad = conf_level_outside(_F64Words(unsafe_from_address=Int(s[].levels.unsafe_ptr())), n)
    if bad >= 0:
        raise Error("ValueError: " + who + ": confidence_level must be strictly between 0 and 1, got "
            + schema_float_repr(s[].levels[bad]))
    return s[].levels.copy()


def _level_one(s: _StatePtr, who: String) raises -> Float64:
    """`conf_level_one` (:120): one float, not a one-element list."""
    var levels = _levels(s, who)
    if len(levels) != 1 or s[].levels_form != CONF_FORM_SCALAR:
        raise Error("ValueError: " + who + ": confidence_level must be one float")
    return levels[0]


def _same_levels(s: _StatePtr, levels: List[Float64], who: String, step: String) raises:
    """`same_levels` (:155)."""
    if not s[].conformalized:
        raise Error("ValueError: " + who + ": call " + step + " first")
    var changed = conf_levels_changed(_F64Words(unsafe_from_address=Int(s[].kept_levels.unsafe_ptr())),
                                      len(s[].kept_levels), _F64Words(unsafe_from_address=Int(levels.unsafe_ptr())),
                                      len(levels))
    if changed:
        raise Error("ValueError: " + who + ": confidence_level changed after " + step + "; call " + step + " again")


def _seed(s: _StatePtr, who: String, group: Int) raises -> UInt64:
    """`conf_seed` (bindings/conformal_unpack.mojo:178): a non-negative int, or None: what the caller's `group` of
    core/seed_none.mojo says (a new seed for the cross-conformal folds, the fixed one for the classifier's draws), masked
    to its low 63 bits."""
    if s[].seed_given:
        if s[].seed < 0:
            raise Error("ValueError: " + who + ": random_state must be None or a non-negative int")
        return UInt64(s[].seed)
    # lane seeds: None is core/seed_none.mojo `seed_of_none` (the one meaning of a None seed); the 63-bit mask is the
    # door's packing and stays here
    return seed_of_none(group, who) & UInt64(0x7FFFFFFFFFFFFFFF)


# ---------------------------------------------------------------- the RESULT fields


def _put(call: _CallPtr, var field: ResultArray):
    if call[].result_sink != 0:
        _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)


def _f64_field(var name: String, values: List[Float64], a: Int, b: Int, c: Int) -> ResultArray:
    """A float64 field of rank 3 (a, b, c) (row-major: rows a, cols b * c)."""
    var count = a * b * c
    var bytes = List[UInt8](length=max(count, 1) * 8, fill=UInt8(0))
    if count > 0:
        unsafe_memcpy(dest=bytes.unsafe_ptr(), src=_U8P(unsafe_from_address=Int(values.unsafe_ptr())), count=count * 8)
    var field = ResultArray(name^, MEMBER_F64, 3, a, b * c, bytes^)
    field.shape = [a, b, c]
    return field^


def _vec_field(var name: String, values: List[Float64], n: Int) -> ResultArray:
    var bytes = List[UInt8](length=max(n, 1) * 8, fill=UInt8(0))
    if n > 0:
        unsafe_memcpy(dest=bytes.unsafe_ptr(), src=_U8P(unsafe_from_address=Int(values.unsafe_ptr())), count=n * 8)
    return ResultArray(name^, MEMBER_F64, 1, n, 0, bytes^)


def _answers_at(mut req: ConfReq, there: Bool, count: Int, mut home: List[Float64], mut answers: LentAnswers) raises -> Int:
    """`count` float64 words for the request's out0: device words of this call (`there`, lane w1184), whose number among
    `answers` is the answer, or `home`, and -1. `_put_floats` makes the field of either."""
    if not there or count < 1:
        home = List[Float64](length=max(count, 1), fill=0.0)
        req.out0 = Int(home.unsafe_ptr())
        return -1
    req.out0 = answers.alloc(8 * count)
    req.lent |= LENT_OUT0
    return len(answers.made) - 1


def _put_floats(call: _CallPtr, var name: String, at: Int, home: List[Float64], mut answers: LentAnswers, shape: List[Int]):
    """`_answers_at`'s words, written by the run, as the RESULT field `name` of `shape`: one axis, or three."""
    if at >= 0:
        _put(call, answers.field(at, name^, MEMBER_F64, shape))
    elif len(shape) == 3:
        _put(call, _f64_field(name^, home, shape[0], shape[1], shape[2]))
    else:
        _put(call, _vec_field(name^, home, shape[0]))


# ---------------------------------------------------------------- the fold rows (the door's taken_rows, :465)


def _take_rows(a: _In, rows: List[Int]) -> List[UInt8]:
    """The rows `rows` of a given array in its own dtype (dst row j = src row rows[j]), across the host cores; written
    in C order whatever the given order (a Fortran-order matrix's row j read element by element, `column_major`)."""
    var item = member_dtype_bytes(a.dtype)
    var cols = a.cols if a.cols > 0 else 1
    var width = item * cols
    var n = len(rows)
    var out = List[UInt8](length=max(n * width, 1), fill=UInt8(0))
    if n < 1:
        return out^
    var src = a.data
    var dst = Int(out.unsafe_ptr())
    var rp = _IntP(unsafe_from_address=Int(rows.unsafe_ptr()))
    var units = tasks_for(n, n * width)
    var chunk = host_predict_chunk(n, units)
    var column = a.rows * item  # a Fortran-order column's bytes

    def body(unit: Int) {imm chunk, imm n, imm src, imm dst, imm width, imm rp}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's taken rows
            unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + j * width),
                          src=_U8P(unsafe_from_address=src + rp[unsafe_offset=j] * width), count=width)

    def body_f(unit: Int) {imm chunk, imm n, imm src, imm dst, imm width, imm rp, imm cols, imm item, imm column}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's taken rows
            for c in range(cols):  # small-loop(one row's elements, Fortran order)
                unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + j * width + c * item),
                              src=_U8P(unsafe_from_address=src + c * column + rp[unsafe_offset=j] * item), count=item)

    # (w12-audit: the order decided once, outside the row loop; the C-order body is the old one, unchanged)
    if a.column_major:
        host_parallelize(body_f, units)
    else:
        host_parallelize(body, units)
    _ = len(rows)
    _ = len(out)
    return out^


def _rows_view(bytes: List[UInt8], a: _In, n: Int) -> MemberMatrix:
    return MemberMatrix(Int(bytes.unsafe_ptr()), n, a.cols if a.cols > 0 else 1, a.dtype)


def _fold_x(a: _In, whole: MemberMatrix, there: Bool, route: DeviceRoute, rows: List[Int], mut bytes: List[UInt8],
            mut slot: MemberLeft) raises -> MemberMatrix:
    """The rows `rows` of a cross conformal fit's X, or of its y: gathered in a slot from the slot `whole` names (`there`),
    else on the host (`_take_rows`); `slot` or `bytes` owns them."""
    if not there:
        bytes = _take_rows(a, rows)
        return _rows_view(bytes, a, len(rows))
    var numbers = List[Int64](capacity=len(rows))
    for i in range(len(rows)):  # native data loop (the row numbers, in the gather's width)
        numbers.append(Int64(rows[i]))
    slot.slot = member_handoff_rows(member_handoff_adopt(route, whole), numbers)
    var view = slot.slot.view()
    view.dtype = a.dtype  # (int32 labels as they are: the gather moves four-byte words)
    return view


def _place(call: _CallPtr, given: ConfNumbers, places: Int, first: Int, at: Int, total: Int) raises:
    """One fold model's predictions put among the `total` float64 words at device address `at` (lane w1184): word i at the
    i-th of the int64 row numbers at host address `places`, or (0) at `first` + i."""
    var req = ConfReq(CR_PLACE)
    req.in0 = given.address()
    req.in1 = places
    req.lent = given.lent(0)
    req.n = given.n
    req.m = total
    req.kreg = first
    req.out0 = at
    _run(call, req)
    _ = len(given.words)


# ---------------------------------------------------------------- the estimator a method uses


def _replace_est(s: _StatePtr, handle: Int, own: Bool):
    if s[].own_est and s[].est_ != 0 and s[].est_ != handle:
        member_state_free_made(s[].est_)
    s[].est_ = handle
    s[].own_est = own


def _replace_ests(s: _StatePtr, var handles: List[Int], own: Bool):
    if s[].own_ests:
        for i in range(len(s[].ests_)):  # small-loop(the held models: three, or the folds)
            member_state_free_made(s[].ests_[i])
    s[].ests_ = handles^
    s[].own_ests = own


def _wrapper_estimator(s: _StatePtr, mut made: List[Int]) raises -> Int:
    """`wrapper_estimator` (:93): the construction's estimator, or (None) MAPIE's default for this kind, made now and
    appended to `made` (the caller frees it)."""
    if len(s[].given) > 0 and s[].given[0] != 0:
        return s[].given[0]
    var proto = _default_of(s[].kind)
    made.append(proto)
    return proto


def _fitted(s: _StatePtr, who: String) raises -> Int:
    """`fitted_estimator` (:126)."""
    if s[].est_ == 0:
        raise Error("ValueError: " + who + ": the estimator is not fitted; call fit first (prefit=False), or pass a"
            + " fitted estimator with prefit=True")
    return s[].est_


def _fit_clone(s: _StatePtr, call: _CallPtr, who: String) raises:
    """`fit_clone` (:114): a copy of the estimator fitted on (X_train, y_train), kept as estimator_."""
    var kw = _keywords(call, _value(call, 0), who, "fit_params", True)
    if s[].prefit:
        raise Error("ValueError: " + who + ": the estimator is prefit (prefit=True); call conformalize directly, or"
            + " construct the wrapper with prefit=False to fit here")
    var x = _array(call, 0, who, "X_train")
    var y = _array(call, 1, who, "y_train")
    var made = List[Int]()
    var clone = 0
    var held = _Lent()
    try:
        var est = _wrapper_estimator(s, made)
        clone = _clone(est)
        var y_view = MemberMatrix()
        var x_view = _fit_rows(x, y, clone, held, y_view)
        _fit_kw(clone, x_view, y_view, kw)
        _ = len(held.slots) + len(held.home)  # (read through the views above)
    except error:
        member_state_free_made(clone)
        for i in range(len(made)):  # small-loop(a default made for this call)
            member_state_free_made(made[i])
        raise error^
    for i in range(len(made)):  # small-loop(a default made for this call)
        member_state_free_made(made[i])
    _replace_est(s, clone, True)


def _conformalize_estimator(s: _StatePtr, who: String) raises -> Int:
    """`conformalize_estimator` (:136): with prefit=True the given (fitted) estimator becomes estimator_."""
    if s[].prefit:
        if len(s[].given) == 0 or s[].given[0] == 0:
            raise Error("ValueError: " + who + ": prefit=True needs a fitted estimator")
        _replace_est(s, s[].given[0], False)  # the construction's copy stays owned by `given`
        return s[].given[0]
    return _fitted(s, who)


# ---------------------------------------------------------------- SplitConformalRegressor


def _score_kind(s: _StatePtr, who: String) raises:
    """`scr_score_kind` (:181), of the cross methods: they have no score that holds rows of its own back (MAPIE refuses it there too)."""
    if s[].score != 0:
        raise Error("ValueError: " + who + ": conformity_score='residual_normalized' needs a scale per row, which a model of"
            + " the residuals gives on rows held back for it: SplitConformalRegressor fits one; the cross methods take"
            + " 'absolute'")


#: the parts the conformalization rows are cut in for the normalized score: one fits the model of the residuals, the others are scored
#: (MAPIE's split_size, the share the residual estimator is fitted on: a quarter, as train_test_split holds back by default)
comptime _SCALE_PARTS = 4


def _scales_told(call: _CallPtr, who: String, model: Int, x: MemberMatrix, there: Bool, mut steps: LentAnswers,
                 mut home: List[Float64]) raises -> Int:
    """The scale of each row of x, e to the power of what the model of the log residuals says: in `home` (the answer 0), or
    (`there`) in device words of `steps`, at the answer."""
    var told = _call(model, MEMBER_OP_PREDICT, x, there)
    var logs = _out_vec(call, told, who, "the residual model's predictions")
    var req = ConfReq(CR_LOG)
    var at = _answers_at(req, there, logs.n, home, steps)
    req.in0 = logs.address()
    req.lent |= logs.lent(0)
    req.n = logs.n
    req.flag = 1
    _run(call, req)
    _ = len(logs.words)
    _ = told.there()  # (its device words: read by the run above)
    return req.out0 if at >= 0 else 0


def _scr_normalized(s: _StatePtr, call: _CallPtr, who: String, mut xa: _In, x: MemberMatrix, lies: Bool, mut held: _Lent,
                    residuals: List[Float64], mut scores: List[Float64], mut sorted: List[Float64]) raises:
    """The normalized scores (conformity_score='residual_normalized') of the m rows `xa` (as the held model read them: `x`, in a
    slot where `lies`), whose absolute residuals are given: a LinearRegression of the logs of the residuals on a quarter
    of the rows, drawn by random_state, and the residuals of the other three over the scales it gives them. The
    model is kept as the one of `estimators_`. Once per conformalize: a fit, a prediction and four requests on the column."""
    var m = len(residuals)
    if m < 2:
        raise Error("ValueError: " + who + ": conformity_score='residual_normalized' needs at least two conformalization rows:"
            + " one fits the model of the residuals, the others are scored")
    var parts = min(_SCALE_PARTS, m)
    var folds = List[Int32](length=m, fill=0)
    var draw = ConfReq(CR_FOLDS)
    draw.n = m
    draw.k = parts
    draw.seed = UInt64(s[].seed) if s[].seed_given else seed_of_none(SEED_NONE_MODEL, who)
    draw.out0 = Int(folds.unsafe_ptr())
    _run(call, draw)
    var part_words = List[Float64](length=m, fill=0.0)
    var pp = _F64Words(unsafe_from_address=Int(part_words.unsafe_ptr()))
    fold_words(I32P(unsafe_from_address=Int(folds.unsafe_ptr())), m, pp)
    var table = group_by_fold(pp, m, parts)
    var fitting = fold_rows(table, 0)
    var scored = complement_rows(pp, m, 0, len(fitting))
    _ = len(folds)  # read through their addresses above
    _ = len(part_words)
    var logs = List[Float64](length=m, fill=0.0)
    var req = ConfReq(CR_LOG)
    req.in0 = Int(residuals.unsafe_ptr())
    req.n = m
    req.out0 = Int(logs.unsafe_ptr())
    _run(call, req)
    _ = len(residuals)
    var ya = _In()  # (the logs, as an array of the call)
    ya.data = Int(logs.unsafe_ptr())
    ya.rows = m
    ya.rank = 1
    ya.dtype = MEMBER_F64
    var scales = List[Float64]()
    var model = _default_of(CONF_KIND_SCR)
    try:
        var there = lies and _model_reads(model, MEMBER_OP_FIT)
        if not there:
            _brought(xa, held)
        var route = member_state_find(model)[].plan.route
        var xt = List[UInt8]()
        var xt_there = MemberLeft(MemberHandoff())
        var x_fit = _fold_x(xa, x, there, route, fitting, xt, xt_there)
        var yt = _take_rows(ya, fitting)
        _fit(model, x_fit, _rows_view(yt, ya, len(fitting)))
        _ = len(xt)
        _ = len(yt)
        _ = len(logs)
        _ = xt_there.slot.given()
        var xs = List[UInt8]()
        var xs_there = MemberLeft(MemberHandoff())
        var x_score = _fold_x(xa, x, there, route, scored, xs, xs_there)
        var xs_home = List[Float32]()
        if there and not _model_reads(model, MEMBER_OP_PREDICT):
            xs_home = member_handoff_home(route, x_score)
            x_score = member_words_view(xs_home, len(scored), max(xa.cols, 1))
        var steps = LentAnswers(False)
        _ = _scales_told(call, who, model, x_score, False, steps, scales)
        _ = len(xs)
        _ = len(xs_home)
        _ = xs_there.slot.given()
    except error:
        member_state_free_made(model)
        raise error^
    var own: List[Int] = [model]
    _replace_ests(s, own^, True)
    _same(len(scales), len(scored), who, "the residual model's predictions", "the scored rows")
    var ra = _In()
    ra.data = Int(residuals.unsafe_ptr())
    ra.rows = m
    ra.rank = 1
    ra.dtype = MEMBER_F64
    var kept = _take_rows(ra, scored)
    _ = len(residuals)
    var n = len(scored)
    var nothing = List[Float64](length=n, fill=0.0)
    scores = List[Float64](length=n, fill=0.0)
    sorted = List[Float64](length=n, fill=0.0)
    var score = ConfReq(CR_SPLIT)  # (|r - 0| / scale)
    score.in0 = Int(kept.unsafe_ptr())
    score.in1 = Int(nothing.unsafe_ptr())
    score.in2 = Int(scales.unsafe_ptr())
    score.m = n
    score.flag = 1
    score.out1 = Int(scores.unsafe_ptr())
    score.out2 = Int(sorted.unsafe_ptr())
    _run(call, score)
    _ = len(kept)
    _ = len(nothing)
    _ = len(scales)


def _scr_conformalize(s: _StatePtr, call: _CallPtr) raises:
    """`scr_conformalize` (:190)."""
    var who = String("SplitConformalRegressor.conformalize")
    if s[].score != 0 and s[].seed_given and s[].seed < 0:
        raise Error("ValueError: " + who + ": random_state must be None or a non-negative int")
    var levels = _levels(s, who)
    var est = _conformalize_estimator(s, who)
    var held = _Lent()
    # (lane w1184: a lent y, and predictions the model left there, are read on the device; the scores made of them are the
    # fitted state, the attribute conformity_scores_ and its ascending copy, host words)
    var y = _vec_of(call, 1, who, "y_conformalize")
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    var kw = _keywords(call, _value(call, 0), who, "predict_params", True)
    var xa = _array(call, 0, who, "X_conformalize")
    var there = xa.lent and _model_reads(est, MEMBER_OP_PREDICT)
    var x = _model_rows(xa, there, est, held)
    var told = _call_kw(est, MEMBER_OP_PREDICT, x, kw, there)
    var yhat = _out_vec(call, told, who, "the estimator's predictions")
    _same(yhat.n, y.n, who, "the estimator's predictions", "y_conformalize")
    var m = y.n
    var scores = List[Float64](length=m, fill=0.0)
    var sorted = List[Float64](length=m, fill=0.0)
    var req = ConfReq(CR_SPLIT)
    req.in0 = y.address()
    req.in1 = yhat.address()
    req.lent = y.lent(0) | yhat.lent(1)
    req.m = m
    req.out1 = Int(scores.unsafe_ptr())
    req.out2 = Int(sorted.unsafe_ptr())
    _run(call, req)
    if s[].score != 0:
        var residuals = List[Float64]()
        swap(residuals, scores)
        _scr_normalized(s, call, who, xa, x, there, held, residuals, scores, sorted)
        m = len(scores)
    else:
        _replace_ests(s, List[Int](), False)  # (a model of the residuals that an earlier conformalize made)
    _ = len(y.words)
    _ = len(yhat.words)
    s[].scores = scores^
    s[].scores_rows = m
    s[].scores_cols = 0
    s[].sorted = sorted^
    s[].kept_levels = levels^
    s[].conformalized = True
    _ = len(held.slots) + len(held.home)  # (read through the view above)
    _ = told.there()  # (its device words: read by the run above)


def _scr_interval(s: _StatePtr, call: _CallPtr) raises:
    """`scr_predict_interval` (:222): (y_pred, y_pred_intervals (n, 2, L))."""
    var who = String("SplitConformalRegressor.predict_interval")
    # the absolute score's interval is symmetric and already the narrowest: minimize_interval_width is a flag only
    _ = _flag(_value(call, 0), who, "minimize_interval_width")
    var clip = not _flag(_value(call, 1), who, "allow_infinite_bounds")
    var levels = _levels(s, who)
    _same_levels(s, levels, who, "conformalize")
    var est = _fitted(s, who)
    if (s[].score != 0) != (len(s[].ests_) > 0):  # (set_params of a fitted one keeps what the other score made)
        raise Error("ValueError: " + who + ": conformity_score changed after conformalize; call conformalize again")
    var models: List[Int] = [est]
    if s[].score != 0:
        models.append(s[].ests_[0])  # (the model of the residuals: conformalize made it)
    var held = _Lent()
    var there = False
    var x = _rows_of(call, who, models, MEMBER_OP_PREDICT, held, there)
    var pred = _call(est, MEMBER_OP_PREDICT, x, there)
    var yhat = _out_vec(call, pred, who, "the estimator's predictions")
    var n = yhat.n
    var nl = len(levels)
    var out = List[Float64]()
    var answers = LentAnswers(there)
    var steps = LentAnswers(there)
    var scales = List[Float64]()
    var req = ConfReq(CR_SORTED_IV)
    if s[].score != 0:
        var at_scales = _scales_told(call, who, models[1], x, there, steps, scales)
        req.in4 = at_scales if at_scales != 0 else Int(scales.unsafe_ptr())
        req.lent = LENT_IN0 << 4 if at_scales != 0 else 0
        req.flag = 1
    _ = len(held.slots) + len(held.home)  # (read through the view above)
    var at = _answers_at(req, there, n * 2 * nl, out, answers)
    req.lent |= yhat.lent(3)
    req.in0 = Int(s[].sorted.unsafe_ptr())
    req.in3 = yhat.address()
    req.levels = Int(levels.unsafe_ptr())
    req.m = len(s[].sorted)
    req.n = n
    req.nl = nl
    req.clip = 1 if clip else 0
    _run(call, req)
    _ = len(yhat.words)
    _ = len(scales)
    _ = len(steps.made)
    _ = len(levels)
    _put(call, pred.field(String("y_pred")))
    _put_floats(call, String("y_pred_intervals"), at, out, answers, [n, 2, nl])


def _predicted(call: _CallPtr, who: String, est: Int) raises:
    """`predict`'s answer: the held model `est`'s own prediction, on the device where it leaves it there."""
    var held = _Lent()
    var there = False
    var x = _rows_of(call, who, [est], MEMBER_OP_PREDICT, held, there)
    var pred = _call(est, MEMBER_OP_PREDICT, x, there)
    _ = len(held.slots) + len(held.home)  # (read through the view above)
    _put(call, pred.field(String("y_pred")))


def _plain_predict(s: _StatePtr, call: _CallPtr, who: String) raises:
    """`scr_predict` / `scc_predict` (:257, :430): the fitted estimator's prediction."""
    _predicted(call, who, _fitted(s, who))


# ---------------------------------------------------------------- SplitConformalClassifier


def _classes(est: Int, who: String) raises -> List[Float64]:
    """The estimator's classes_ as float64 words (numeric, ascending, distinct: `class_codes_of` :268)."""
    var entry = member_state_find(est)
    if len(entry[].record.labels) == 0:
        raise Error("ValueError: " + who + ": the estimator is not fitted; call fit first (prefit=False), or pass a"
            + " fitted estimator with prefit=True")
    ref labels = entry[].record.labels[0]
    if labels.dtype != MEMBER_I64 and labels.dtype != MEMBER_F64:
        raise Error("TypeError: " + who + ": the estimator's classes_ must be numeric")
    var out = List[Float64](capacity=len(labels.words))
    for c in range(len(labels.words)):  # small-loop(the classes)
        if labels.dtype == MEMBER_I64:
            out.append(Float64(Int(bitcast[DType.int64](labels.words[c]))))
        else:
            out.append(bitcast[DType.float64](labels.words[c]))
    if not conf_classes_ascending(_F64Words(unsafe_from_address=Int(out.unsafe_ptr())), len(out)):
        raise Error("ValueError: " + who + ": the estimator's classes_ must be ascending and distinct")
    return out^


def _label_codes(call: _CallPtr, y: ConfNumbers, classes: List[Float64], mut codes: ConfNumbers, mut steps: LentAnswers) raises -> Int:
    """`codes`: the index of each label of `y` among the ascending `classes`, on the host or (a y that lies there, lane w1184)
    on the device, in words `steps` holds. The first row whose label is no class, or -1."""
    codes.n = y.n
    var bad: Int
    if y.at == 0:
        codes.words = List[Float64](length=y.n, fill=0.0)
        bad = codes_from_labels(_F64Words(unsafe_from_address=y.address()), y.n,
                                _F64Words(unsafe_from_address=Int(classes.unsafe_ptr())), len(classes),
                                _F64Words(unsafe_from_address=Int(codes.words.unsafe_ptr())))
        _ = len(y.words)
    else:
        codes.at = steps.room(2 * y.n)
        var req = ConfReq(CR_CODES)
        req.in0 = y.at
        req.in1 = Int(classes.unsafe_ptr())
        req.lent = LENT_IN0
        req.n = y.n
        req.k = len(classes)
        req.out0 = codes.at
        _run(call, req)
        bad = _first_refused(call, codes.at, y.n, CHECK_CODES, len(classes))
    # rt4 (2026-12-08): `classes` named after the search that reads it through its address (AGENTS.md part 6: Mojo frees
    # a local at its last named use, which was the address taken in the arguments; the search read freed words and
    # refused row 0's class 0.0). The old door kept it alive the same way (`_ = classes^`)
    _ = len(classes)
    return bad


def _class_args(s: _StatePtr, who: String, k_classes: Int) raises:
    """`class_args` (bindings/conformal_array_door.mojo:135) of the constructor's words: k_reg and lambda_reg."""
    if s[].kreg_given and s[].kreg < 0:
        raise Error("ValueError: " + who + ": k_reg must be None or a non-negative int")
    if s[].lam < 0.0:
        raise Error("ValueError: " + who + ": lambda_reg must be non-negative")
    if not (s[].lam - s[].lam == 0.0):
        raise Error("ValueError: " + who + ": lambda_reg must be finite")


def _scc_conformalize(s: _StatePtr, call: _CallPtr) raises:
    """`scc_conformalize` (:309): the quantiles of every level for the deterministic and (APS / RAPS) the randomized
    last-label rule."""
    var who = String("SplitConformalClassifier.conformalize")
    var levels = _levels(s, who)
    var est = _conformalize_estimator(s, who)
    var held = _Lent()
    var y = _vec_of(call, 1, who, "y_conformalize")  # (as SplitConformalRegressor's: lane w1184)
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    var kw = _keywords(call, _value(call, 0), who, "predict_params", True)
    var xa = _array(call, 0, who, "X_conformalize")
    var there = xa.lent and _model_reads(est, MEMBER_OP_PREDICT_PROBA)
    var x = _model_rows(xa, there, est, held)
    var told = _call_kw(est, MEMBER_OP_PREDICT_PROBA, x, kw, there)
    var proba = _out_mat(call, told, who, "the estimator's probabilities")
    _ = len(held.slots) + len(held.home)  # (read through the view above)
    _same(proba.n, y.n, who, "the estimator's probabilities", "y_conformalize")
    var classes = _classes(est, who)
    var codes = ConfNumbers()
    var steps = LentAnswers(y.at != 0)  # (the codes' own words on the device, held to the last run that reads them)
    var bad = _label_codes(call, y, classes, codes, steps)
    if bad >= 0:
        if y.at != 0:
            y.words = words_home[DType.float64](y.at + 8 * bad, 1)
        var label = y.words[0 if y.at != 0 else bad]
        raise Error("ValueError: " + who + ": y_conformalize row " + String(bad) + " holds "
            + schema_float_repr(label) + ", which is not one of the estimator's classes_")
    var k_classes = proba.cols
    _class_args(s, who, k_classes)
    var kind = s[].score
    # (lane w1460: None was a new seed a conformalize)
    var seed = _seed(s, who, SEED_NONE_MODEL) if kind != CLASS_LAC else UInt64(0)
    var m = y.n
    var nl = len(levels)
    var passes = nl if (kind == CLASS_RAPS and not s[].kreg_given) else 1
    var scores = List[Float64](length=passes * m, fill=0.0)
    var q_fixed = List[Float64](length=nl, fill=0.0)
    var q_drawn = List[Float64](length=nl, fill=0.0)
    var ks = List[Float64](length=nl, fill=0.0)
    var req = ConfReq(CR_CLASS)
    req.in0 = proba.address()
    req.in1 = codes.address()
    req.lent = proba.lent(0) | codes.lent(1)
    req.levels = Int(levels.unsafe_ptr())
    req.m = m
    req.nl = nl
    req.k = k_classes
    req.kind = kind
    req.last = LAST_TRUE
    req.kreg = s[].kreg if s[].kreg_given else -1
    req.w0 = dw(s[].lam)
    req.seed = seed
    req.out1 = Int(q_fixed.unsafe_ptr())
    req.out2 = Int(ks.unsafe_ptr())
    req.out3 = Int(scores.unsafe_ptr())
    _run(call, req)
    if kind != CLASS_LAC:
        # the randomized last-label rule's quantiles: the same request with the drawn scores (q only)
        req.last = LAST_RANDOMIZED
        req.out1 = Int(q_drawn.unsafe_ptr())
        req.out2 = 0
        req.out3 = 0
        _run(call, req)
    _ = len(proba.words)
    _ = told.there()  # (its device words: read by the runs above)
    _ = len(codes.words)
    _ = len(steps.rooms)
    _ = len(levels)
    s[].scores = scores^
    s[].scores_rows = passes if passes > 1 else m
    s[].scores_cols = m if passes > 1 else 0
    if kind != CLASS_LAC:
        s[].q_rand = q_drawn^
    else:
        s[].q_rand = q_fixed.copy()
    s[].q = q_fixed^
    s[].ks = ks^
    s[].class_seed = seed
    s[].kept_levels = levels^
    s[].conformalized = True


def _last_label(v: SchemaValue, who: String) raises -> Int:
    """`last_label_code` of conformity_score_params' include_last_label: True, False or "randomized" (a DICT's value:
    its number, or its text)."""
    var options: List[String] = [String("randomized")]
    if v.kind == SCHEMA_VALUE_BOOL:
        return LAST_TRUE if v.number != 0.0 else LAST_FALSE
    _ = _choice(v, who, "include_last_label", options)
    return LAST_RANDOMIZED


def _scc_sets(s: _StatePtr, call: _CallPtr) raises:
    """`scc_predict_set` (:375): (y_pred, y_pred_set (n, K, L) of 0 / 1)."""
    var who = String("SplitConformalClassifier.predict_set")
    var levels = _levels(s, who)
    _same_levels(s, levels, who, "conformalize")
    var last = LAST_TRUE
    var params = _value(call, 0)
    if params.kind != SCHEMA_VALUE_NONE:
        if params.kind != SCHEMA_VALUE_DICT:
            raise Error("TypeError: " + who + ": conformity_score_params must be None or a dict")
        for i in range(len(params.keys)):  # small-loop(the caller's few option names)
            if params.keys[i] != "include_last_label":
                raise Error("ValueError: " + who + ": conformity_score_params takes only 'include_last_label', got '"
                    + params.keys[i] + "'")
            # the entry's value: its text (a DICT's text value, ABI 13), else its number: a bool travels as 0 / 1
            var item = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
            if i < len(params.texts) and params.texts[i].byte_length() > 0:
                item = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, params.texts[i].copy())
            elif i < len(params.numbers) and (params.numbers[i] == 0.0 or params.numbers[i] == 1.0):
                item = SchemaValue(SCHEMA_VALUE_BOOL, params.numbers[i], String(""))
            elif i < len(params.numbers):
                item = SchemaValue(SCHEMA_VALUE_FLOAT, params.numbers[i], String(""))
            last = _last_label(item, who)
    var kind = s[].score
    _class_args(s, who, 1)
    var est = _fitted(s, who)
    var held = _Lent()
    var there = False
    var x = _rows_of(call, who, [est], MEMBER_OP_PREDICT_PROBA, held, there)
    var told = _call(est, MEMBER_OP_PREDICT_PROBA, x, there)
    var proba = _out_mat(call, told, who, "the estimator's probabilities")
    var pred = _call(est, MEMBER_OP_PREDICT, x, there)
    _ = len(held.slots) + len(held.home)  # (read through the view above)
    var n = proba.n
    var k_classes = proba.cols
    var nl = len(levels)
    var count = n * k_classes * nl
    var out = List[UInt8]()
    var answers = LentAnswers(there)
    var req = ConfReq(CR_CLASS_SETS)
    if there and count > 0:
        req.out0 = answers.alloc(count)
        req.lent = LENT_OUT0
    else:
        out = List[UInt8](length=max(count, 1), fill=0)
        req.out0 = Int(out.unsafe_ptr())
    req.lent |= proba.lent(3)
    req.in0 = Int(s[].q_rand.unsafe_ptr()) if last == LAST_RANDOMIZED else Int(s[].q.unsafe_ptr())
    req.in1 = Int(s[].ks.unsafe_ptr())
    req.in3 = proba.address()
    req.n = n
    req.k = k_classes
    req.nl = nl
    req.kind = kind
    req.last = last
    req.w0 = dw(s[].lam)
    req.seed = s[].class_seed
    _run(call, req)
    _ = len(proba.words)
    _ = told.there()  # (its device words: read by the run above)
    _put(call, pred.field(String("y_pred")))
    if len(answers.made) > 0:
        _put(call, answers.field(0, String("y_pred_set"), MEMBER_U8, [n, k_classes, nl]))
        return
    var field = ResultArray(String("y_pred_set"), MEMBER_U8, 3, n, k_classes * nl, out^)
    field.shape = [n, k_classes, nl]
    _put(call, field^)


# ---------------------------------------------------------------- CrossConformalRegressor


def _splits(s: _StatePtr, n: Int, who: String) raises -> Int:
    """`ccr_n_splits` (:449): cv an int >= 2 (shuffled folds) or -1 (leave-one-out)."""
    if s[].cv == -1:
        return n
    if s[].cv < 2 or s[].cv > n:
        raise Error("ValueError: " + who + ": cv must be -1 or between 2 and the number of rows (" + String(n)
            + "), got " + String(s[].cv))
    return s[].cv


def _ccr_fit_conformalize(s: _StatePtr, call: _CallPtr) raises:
    """`ccr_fit_conformalize` (:479): one copy per fold fitted on the other folds' rows, its predictions of its own
    fold, one copy fitted on every row (estimator_), the out-of-fold residuals."""
    var who = String("CrossConformalRegressor.fit_conformalize")
    if _value(call, 0).kind != SCHEMA_VALUE_NONE:
        # cv is an integer here, whose folds are KFold's or LeaveOneOut's: scikit-learn warns that it ignores groups there,
        # and MAPIE's folds are the ones without. A caller who names groups wants folds that keep them whole: refused
        raise Error("ValueError: " + who + ": groups does not change the folds of an integer cv (scikit-learn: \"The "
            + "groups parameter is ignored by KFold\"); for group folds, fit the fold models yourself and use"
            + " mojolearn.conformal.cross_conformal_interval")
    _score_kind(s, who)
    var levels = _levels(s, who)
    # (every fold's fit and predict take the same keywords, but sample_weight, one weight a row, which MAPIE cuts to the
    # fold's training rows, below: lane w1373; it was handed whole, and refused by every fold's fit)
    var fit_kw = _keywords(call, _value(call, 1), who, "fit_params", False)
    var predict_kw = _keywords(call, _value(call, 2), who, "predict_params", False)
    # audit fix-cpp-args (2026-12-10): two dicts share the one entry list of the C++, Rust, Go and Mojo forms, so an
    # entry neither DICT names cannot be placed; it was dropped without a word. Refused in the method's words (a
    # Python call never has one: its block holds only what its DICTs name). Once per call.
    for i in range(_DECLARED, call[].array_count):  # small-loop(the call's arrays)
        var key = _key_at(call, i)
        if key != "" and not _named_by(_value(call, 1), key) and not _named_by(_value(call, 2), key):
            raise Error("TypeError: " + who + ": the array '" + key + "' is named by neither fit_params nor"
                + " predict_params: give it as an entry of the dict it belongs to")
    var xa = _array(call, 0, who, "X")
    if xa.rank != 2:
        raise Error("ValueError: " + who + ": X must be two-dimensional")
    var held = _Lent()
    var ya = _array(call, 1, who, "y")
    var y = _vec(call, ya, who, "y")  # (a lent y where it lies: the residuals are formed of it there)
    _same(y.n, xa.rows, who, "y", "X")
    var n = xa.rows
    var weighed = fit_kw.weights_at >= 0
    var wa = _In()
    if weighed:
        wa = _array(call, fit_kw.weights_at, who, "sample_weight")
        _brought(wa, held)
        _same(wa.rows * max(wa.cols, 1), n, who, "fit_params' sample_weight", "X")
        fit_kw.weights = wa.matrix()
    var k = _splits(s, n, who)
    var seed = _seed(s, who, SEED_NONE_SPLITTER) if k != n else UInt64(0)
    var folds = List[Int32](length=n, fill=0)
    var fold_f64 = List[Float64](length=n, fill=0.0)
    var fold_req = ConfReq(CR_FOLDS)
    fold_req.n = n
    fold_req.k = k
    fold_req.seed = seed
    fold_req.out0 = Int(folds.unsafe_ptr())
    _run(call, fold_req)
    var wp = _F64Words(unsafe_from_address=Int(fold_f64.unsafe_ptr()))
    fold_words(I32P(unsafe_from_address=Int(folds.unsafe_ptr())), n, wp)
    var table = group_by_fold(wp, n, k)
    var made = List[Int]()
    var fitted = List[Int]()
    var single = 0
    var oof = ConfNumbers()
    var steps = LentAnswers(y.at != 0)  # (the out-of-fold predictions' own words on the device, held to the last run)
    if y.at != 0:
        oof.at = steps.room(2 * n)
    else:
        oof.words = List[Float64](length=n, fill=0.0)
    try:
        var est = _wrapper_estimator(s, made)
        # (lane w1143) a lent X in one slot, whose folds' rows are gathered there where the model reads them there; (lane
        # w1184) its y the same way
        var there = xa.lent and _model_reads(est, MEMBER_OP_FIT)
        var x_whole = _model_rows(xa, there, est, held)
        var y_there = there and ya.lent and _fit_reads_y(est)
        var y_whole = _model_rows(ya, y_there, est, held)
        var route = member_state_find(est)[].plan.route
        var comes_home = False  # the models read a fold's test rows from the host
        for f in range(k):  # driver-loop: over the folds (each fold model's fit runs across the cores inside it)
            var test = fold_rows(table, f)
            var train = complement_rows(wp, n, f, len(test))
            var clone = _clone(est)
            fitted.append(clone)
            var xt = List[UInt8]()
            var xt_there = MemberLeft(MemberHandoff())
            var x_train = _fold_x(xa, x_whole, there, route, train, xt, xt_there)
            var yt = List[UInt8]()
            var yt_there = MemberLeft(MemberHandoff())
            var y_train = _fold_x(ya, y_whole, y_there, route, train, yt, yt_there)
            var wt = List[UInt8]()
            if weighed:
                wt = _take_rows(wa, train)
                fit_kw.weights = _rows_view(wt, wa, len(train))
            _fit_kw(clone, x_train, y_train, fit_kw)
            _ = len(wt)
            _ = len(xt)
            _ = xt_there.slot.given()
            _ = len(yt)
            _ = yt_there.slot.given()
            var xs = List[UInt8]()
            var xs_there = MemberLeft(MemberHandoff())
            var x_test = _fold_x(xa, x_whole, there, route, test, xs, xs_there)
            var xs_home = List[Float32]()
            if there and f == 0:
                comes_home = not _model_reads(clone, MEMBER_OP_PREDICT)  # (every fold's model is a clone of the one: asked once)
            if comes_home:
                xs_home = member_handoff_home(route, x_test)  # (a model whose predictions read host rows: counted)
                x_test = member_words_view(xs_home, len(test), max(xa.cols, 1))
            # (an answer is kept there where the residuals are formed there: a y that came home forms them of host words)
            var told = _call_kw(clone, MEMBER_OP_PREDICT, x_test, predict_kw, there and not comes_home and oof.at != 0)
            var pred = _out_vec(call, told, who, "the estimator's predictions")
            _ = len(xs)
            _ = len(xs_home)
            _ = xs_there.slot.given()
            _same(pred.n, len(test), who, "the estimator's predictions", "the fold's rows")
            if oof.at != 0:
                _place(call, pred, Int(test.unsafe_ptr()), 0, oof.at, n)
                _ = len(test)  # read through its address above
            else:
                scatter_words(_F64Words(unsafe_from_address=pred.address()), test,
                              _F64Words(unsafe_from_address=Int(oof.words.unsafe_ptr())))
            _ = len(pred.words)
            _ = told.there()  # (its device words: read above)
        single = _clone(est)
        if weighed:
            fit_kw.weights = wa.matrix()  # (the whole column again)
        _fit_kw(single, x_whole, y_whole, fit_kw)
        _ = len(held.slots) + len(held.home)  # (read through the views above)
    except error:
        for i in range(len(fitted)):  # small-loop(the fold models made so far)
            member_state_free_made(fitted[i])
        member_state_free_made(single)
        for i in range(len(made)):  # small-loop(a default made for this call)
            member_state_free_made(made[i])
        raise error^
    for i in range(len(made)):  # small-loop(a default made for this call)
        member_state_free_made(made[i])
    var resid = List[Float64](length=n, fill=0.0)
    var sorted = List[Float64](length=n, fill=0.0)
    var req = ConfReq(CR_SPLIT)
    req.in0 = y.address()
    req.in1 = oof.address()
    req.lent = y.lent(0) | oof.lent(1)
    req.m = n
    req.out1 = Int(resid.unsafe_ptr())
    req.out2 = Int(sorted.unsafe_ptr())
    _run(call, req)
    _ = len(oof.words)
    _ = len(steps.rooms)
    _ = len(y.words)
    _ = len(fold_f64)
    _replace_ests(s, fitted^, True)
    _replace_est(s, single, True)
    s[].folds = folds^
    s[].scores = resid^
    s[].scores_rows = n
    s[].scores_cols = 0
    s[].sorted = sorted^
    s[].kept_levels = levels^
    s[].conformalized = True


def _aggregate(v: SchemaValue, who: String) raises -> Int:
    """`aggregate_code` (:441): "mean" 0, "median" 1, None -1."""
    if v.kind == SCHEMA_VALUE_NONE:
        return -1
    var names: List[String] = [String("mean"), String("median")]
    return _choice(v, who, "aggregate_predictions", names)


def _fold_models(s: _StatePtr) -> List[Int]:
    """The models a cross conformal call asks what it reads: the fold models are clones of one, so the first speaks for all;
    and the one fitted on every row."""
    var models = List[Int]()
    if len(s[].ests_) > 0:
        models.append(s[].ests_[0])
    if s[].est_ != 0:
        models.append(s[].est_)
    return models^


def _fold_predictions(s: _StatePtr, call: _CallPtr, x: MemberMatrix, there: Bool, who: String,
                      mut answers: LentAnswers) raises -> ConfNumbers:
    """`fold_predictions` (:595): the fold models' predictions, fold-major: a row a fold of `cols` test rows. `there` (lane
    w1184): in device words `answers` holds."""
    if len(s[].ests_) == 0:
        raise Error("ValueError: " + who + ": call fit_conformalize first")
    var mu = ConfNumbers()
    var k = len(s[].ests_)
    mu.n = k
    var n_test = 0
    for f in range(k):  # driver-loop: over the fold models (each predict runs across the cores inside it)
        var told = _call(s[].ests_[f], MEMBER_OP_PREDICT, x, there)
        if there:
            var part = _out_vec(call, told, who, "the estimator's predictions")
            if f == 0:
                n_test = part.n
                mu.cols = n_test
                mu.at = answers.room(2 * k * n_test)
            _same(part.n, n_test, who, "a fold model's predictions", "the first fold model's")
            _place(call, part, 0, f * n_test, mu.at, k * n_test)
            _ = told.there()  # (its device words: read above)
            continue
        ref r = told.said[0]
        if r.rank != 1:
            raise Error("ValueError: " + who + ": the estimator's predictions must be one-dimensional")
        if f == 0:
            n_test = r.rows
            mu.cols = n_test
            mu.words = List[Float64](length=max(k * r.rows, 1), fill=0.0)
        _same(r.rows, n_test, who, "a fold model's predictions", "the first fold model's")
        # `conf_vec` cast straight into the fold's row of `mu` (audit-misc: was a float64 copy per fold, then a
        # second copy into `mu`; with leave-one-out that is k x n words twice per predict)
        _f64_into(Int(r.data.unsafe_ptr()), r.rows, r.dtype, who, "the estimator's predictions",
                  Int(mu.words.unsafe_ptr()) + 8 * f * n_test)
        _ = len(r.data)
    return mu^


def _ccr_point(s: _StatePtr, call: _CallPtr, x: MemberMatrix, there: Bool, how: Int, mu: ConfNumbers, who: String,
               mut answers: LentAnswers) raises:
    """`ccr_point` (:621): the fold models' mean or median (float64), or (None) the single estimator's prediction."""
    if how < 0:
        var pred = _call(_fitted(s, who), MEMBER_OP_PREDICT, x, there)
        _put(call, pred.field(String("y_pred")))
        return
    var out = List[Float64]()
    var req = ConfReq(CR_AGGREGATE)
    var at = _answers_at(req, there, mu.cols, out, answers)
    req.in3 = mu.address()
    req.lent |= mu.lent(3)
    req.m = mu.cols
    req.k = mu.n
    req.kind = how
    _run(call, req)
    _ = len(mu.words)
    _put_floats(call, String("y_pred"), at, out, answers, [mu.cols])


def _ccr_interval(s: _StatePtr, call: _CallPtr) raises:
    """`ccr_predict_interval` (:638)."""
    var who = String("CrossConformalRegressor.predict_interval")
    var how = _aggregate(_value(call, 0), who)
    _ = _flag(_value(call, 1), who, "minimize_interval_width")
    var clip = not _flag(_value(call, 2), who, "allow_infinite_bounds")
    var levels = _levels(s, who)
    _same_levels(s, levels, who, "fit_conformalize")
    var held = _Lent()
    var there = False
    var x = _rows_of(call, who, _fold_models(s), MEMBER_OP_PREDICT, held, there)
    var answers = LentAnswers(there)
    var mu = _fold_predictions(s, call, x, there, who, answers)
    var n_test = mu.cols
    _ccr_point(s, call, x, there, how, mu, who, answers)
    var yhat = ConfNumbers()
    var base = List[ModelAnswer]()  # (the device words `yhat` may read, to the run below)
    if s[].method == METHOD_BASE:
        base.append(_call(_fitted(s, who), MEMBER_OP_PREDICT, x, there))
        yhat = _out_vec(call, base[0], who, "the estimator's predictions")
    _ = len(held.slots) + len(held.home)  # (read through the view above)
    var folds = List[Float64](length=max(len(s[].folds), 1), fill=0.0)
    fold_words(I32P(unsafe_from_address=Int(s[].folds.unsafe_ptr())), len(s[].folds),
               _F64Words(unsafe_from_address=Int(folds.unsafe_ptr())))
    var nl = len(levels)
    var out = List[Float64]()
    var req = ConfReq(CR_CROSS_IV)
    var at = _answers_at(req, there, n_test * 2 * nl, out, answers)
    req.in0 = Int(s[].scores.unsafe_ptr())
    req.in5 = Int(s[].sorted.unsafe_ptr())
    req.in2 = Int(folds.unsafe_ptr())
    req.in3 = mu.address()
    req.in4 = yhat.address() if yhat.n > 0 else 0
    req.lent |= mu.lent(3) | yhat.lent(4)
    req.levels = Int(levels.unsafe_ptr())
    req.n = len(s[].scores)
    req.k = len(s[].ests_)
    req.m = n_test
    req.nl = nl
    req.kind = s[].method
    req.clip = 1 if clip else 0
    _run(call, req)
    _ = len(folds)
    _ = len(mu.words)
    _ = len(yhat.words)
    _ = len(base)
    _ = len(levels)
    _put_floats(call, String("y_pred_intervals"), at, out, answers, [n_test, 2, nl])


def _ccr_predict(s: _StatePtr, call: _CallPtr) raises:
    """`ccr_predict` (:687)."""
    var who = String("CrossConformalRegressor.predict")
    var how = _aggregate(_value(call, 0), who)
    if how < 0:
        _predicted(call, who, _fitted(s, who))
        return
    var held = _Lent()
    var there = False
    var x = _rows_of(call, who, _fold_models(s), MEMBER_OP_PREDICT, held, there)
    var answers = LentAnswers(there)
    var mu = _fold_predictions(s, call, x, there, who, answers)
    _ccr_point(s, call, x, there, how, mu, who, answers)
    _ = len(held.slots) + len(held.home)  # (read through the view above)


# ---------------------------------------------------------------- ConformalizedQuantileRegressor


def _listed(s: _StatePtr) -> Bool:
    """The estimator was given as a list of three [lower, upper, median] (`three_estimators`, :713)."""
    return len(s[].given) == 3


def _cqr_fit(s: _StatePtr, call: _CallPtr) raises:
    """`cqr_fit` (:723): three copies at the levels (1 - c) / 2, (1 + c) / 2 and 0.5 (MAPIE's order), or the three
    listed estimators' copies, each fitted on the training rows."""
    var who = String("ConformalizedQuantileRegressor.fit")
    if s[].prefit:
        raise Error("ValueError: " + who + ": the estimators are prefit (prefit=True); call conformalize directly, or"
            + " construct the wrapper with prefit=False to fit here")
    var c = _level_one(s, who)
    var kw = _keywords(call, _value(call, 0), who, "fit_params", True)
    var xa = _array(call, 0, who, "X_train")
    var ya = _array(call, 1, who, "y_train")
    var held = _Lent()
    var fitted = List[Int]()
    var made = List[Int]()
    try:
        if _listed(s):
            for j in range(3):  # driver-loop: over the three quantile models (each fit runs across the cores inside it)
                var clone = _clone(s[].given[j])
                fitted.append(clone)
                if (xa.lent or ya.lent) and not (_model_reads(clone, MEMBER_OP_FIT) and _fit_reads_y(clone)):
                    _brought(xa, held)  # (a model of the three that reads host rows: they come home once, for all)
                    _brought(ya, held)
            var y = MemberMatrix()
            var x = _fit_rows(xa, ya, fitted[0], held, y)
            for j in range(3):  # driver-loop: over the three quantile models (each fit runs across the cores inside it)
                _fit_kw(fitted[j], x, y, kw)
        else:
            var est = _wrapper_estimator(s, made)
            var entry = member_state_find(est)
            if entry[].record.name != "QuantileRegressor":
                raise Error("TypeError: " + who + ": with prefit=False the estimator must be a quantile regressor whose"
                    + " level the wrapper can set (mojolearn.QuantileRegressor), got " + entry[].record.name
                    + "; or pass a list of three estimators [lower, upper, median]")
            var levels = cqr_quantile_levels(c)
            var y = MemberMatrix()
            var x = _fit_rows(xa, ya, est, held, y)  # (the three models are the estimator at other levels)
            for j in range(3):  # driver-loop: over the three quantile models (each fit runs across the cores inside it)
                var level = levels[0] if j == 0 else (levels[1] if j == 1 else 0.5)
                var clone = _clone_with(est, String("quantile"), SchemaValue(SCHEMA_VALUE_FLOAT, level, String("")))
                fitted.append(clone)
                _fit_kw(clone, x, y, kw)
        _ = len(held.slots) + len(held.home)  # (read through the views above)
    except error:
        for i in range(len(fitted)):  # small-loop(the models made so far)
            member_state_free_made(fitted[i])
        for i in range(len(made)):  # small-loop(a default made for this call)
            member_state_free_made(made[i])
        raise error^
    for i in range(len(made)):  # small-loop(a default made for this call)
        member_state_free_made(made[i])
    _replace_ests(s, fitted^, True)


def _cqr_models(s: _StatePtr, who: String) raises:
    """`cqr_models` (:760)."""
    if len(s[].ests_) != 3:
        raise Error("ValueError: " + who + ": the quantile models are not fitted; call fit first (prefit=False), or"
            + " pass three fitted estimators [lower, upper, median] with prefit=True")


def _cqr_conformalize(s: _StatePtr, call: _CallPtr) raises:
    """`cqr_conformalize` (:768): the two tails' scores and the three ascending copies."""
    var who = String("ConformalizedQuantileRegressor.conformalize")
    var levels = _levels(s, who)
    _ = _level_one(s, who)
    if s[].prefit:
        if not _listed(s):
            raise Error("ValueError: " + who + ": prefit=True needs a list of three fitted estimators [lower, upper,"
                + " median]")
        _replace_ests(s, s[].given.copy(), False)  # the construction's copies stay owned by `given`
    _cqr_models(s, who)
    var kw = _keywords(call, _value(call, 0), who, "predict_params", True)
    var held = _Lent()
    var y = _vec_of(call, 1, who, "y_conformalize")  # (as SplitConformalRegressor's: lane w1184)
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    var xa = _array(call, 0, who, "X_conformalize")
    var there = (xa.lent and _model_reads(s[].ests_[0], MEMBER_OP_PREDICT)
                 and _model_reads(s[].ests_[1], MEMBER_OP_PREDICT))
    var x = _model_rows(xa, there, s[].ests_[0], held)
    var told_lo = _call_kw(s[].ests_[0], MEMBER_OP_PREDICT, x, kw, there)
    var lo = _out_vec(call, told_lo, who, "the estimator's predictions")
    var told_hi = _call_kw(s[].ests_[1], MEMBER_OP_PREDICT, x, kw, there)
    var hi = _out_vec(call, told_hi, who, "the estimator's predictions")
    _ = len(held.slots) + len(held.home)  # (read through the view above)
    _same(lo.n, y.n, who, "the lower model's predictions", "y_conformalize")
    _same(hi.n, y.n, who, "the upper model's predictions", "y_conformalize")
    var m = y.n
    var scores = List[Float64](length=2 * m, fill=0.0)
    var s_low = List[Float64](length=m, fill=0.0)
    var s_high = List[Float64](length=m, fill=0.0)
    var s_sym = List[Float64](length=m, fill=0.0)
    var req = ConfReq(CR_CQR)
    req.in0 = y.address()
    req.in1 = lo.address()
    req.in2 = hi.address()
    req.lent = y.lent(0) | lo.lent(1) | hi.lent(2)
    req.m = m
    req.out1 = Int(scores.unsafe_ptr())
    req.out2 = Int(s_low.unsafe_ptr())
    req.out3 = Int(s_high.unsafe_ptr())
    req.out4 = Int(s_sym.unsafe_ptr())
    _run(call, req)
    _ = len(y.words)
    _ = len(lo.words)
    _ = len(hi.words)
    _ = told_lo.there() or told_hi.there()  # (their device words: read by the run above)
    s[].scores = scores^
    s[].scores_rows = m
    s[].scores_cols = 2
    s[].sorted_low = s_low^
    s[].sorted_high = s_high^
    s[].sorted = s_sym^
    s[].kept_levels = levels^
    s[].conformalized = True


def _cqr_interval(s: _StatePtr, call: _CallPtr) raises:
    """`cqr_predict_interval` (:817): the median model's predictions and the band (n, 2, 1)."""
    var who = String("ConformalizedQuantileRegressor.predict_interval")
    _ = _flag(_value(call, 0), who, "minimize_interval_width")
    var clip = not _flag(_value(call, 1), who, "allow_infinite_bounds")
    var symmetric = _flag(_value(call, 2), who, "symmetric_correction")
    var levels = _levels(s, who)
    _same_levels(s, levels, who, "conformalize")
    var c = levels[0]
    _cqr_models(s, who)
    var held = _Lent()
    var there = False
    var x = _rows_of(call, who, s[].ests_, MEMBER_OP_PREDICT, held, there)
    var told_lo = _call(s[].ests_[0], MEMBER_OP_PREDICT, x, there)
    var lo = _out_vec(call, told_lo, who, "the estimator's predictions")
    var told_hi = _call(s[].ests_[1], MEMBER_OP_PREDICT, x, there)
    var hi = _out_vec(call, told_hi, who, "the estimator's predictions")
    _same(hi.n, lo.n, who, "the upper model's predictions", "the lower model's")
    var pred = _call(s[].ests_[2], MEMBER_OP_PREDICT, x, there)
    _ = len(held.slots) + len(held.home)  # (read through the view above)
    var n = lo.n
    var out = List[Float64]()
    var answers = LentAnswers(there)
    var req = ConfReq(CR_CQR_IV)
    var at = _answers_at(req, there, 2 * n, out, answers)
    req.lent |= lo.lent(3) | hi.lent(4)
    req.in0 = Int(s[].sorted_low.unsafe_ptr())
    req.in1 = Int(s[].sorted_high.unsafe_ptr())
    req.in2 = Int(s[].sorted.unsafe_ptr())
    req.in3 = lo.address()
    req.in4 = hi.address()
    req.m = len(s[].sorted)
    req.n = n
    req.w0 = dw(c)
    req.flag = 1 if symmetric else 0
    req.clip = 1 if clip else 0
    _run(call, req)
    _ = len(lo.words)
    _ = len(hi.words)
    _ = told_lo.there() or told_hi.there()  # (their device words: read by the run above)
    _put(call, pred.field(String("y_pred")))
    _put_floats(call, String("y_pred_intervals"), at, out, answers, [n, 2, 1])


def _cqr_predict(s: _StatePtr, call: _CallPtr) raises:
    """`cqr_predict` (:862): the median model's prediction."""
    var who = String("ConformalizedQuantileRegressor.predict")
    _cqr_models(s, who)
    _predicted(call, who, s[].ests_[2])


# ---------------------------------------------------------------- construction, free, export, the entry


def _new(call: _CallPtr) raises -> Int:
    if call[].param_count < CONF_HEAD or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CONFORMAL member takes at least " + String(CONF_HEAD) + " words")
    var w = _F64Words(unsafe_from_address=call[].params)
    var kind = Int(w[unsafe_offset=CONF_W_KIND])
    if kind < CONF_KIND_SCR or kind > CONF_KIND_CQR:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown CONFORMAL member kind " + String(kind))
    var s = ConfState(kind)
    var first = _bits_handle(w[unsafe_offset=CONF_W_EST])
    if first != 0:
        s.given.append(first)
    var second = _bits_handle(w[unsafe_offset=CONF_W_EST2])
    var third = _bits_handle(w[unsafe_offset=CONF_W_EST3])
    if second != 0 and third != 0:
        s.given.append(second)
        s.given.append(third)
    s.score = Int(w[unsafe_offset=CONF_W_SCORE])
    s.prefit = w[unsafe_offset=CONF_W_PREFIT] != 0.0
    s.seed_given = w[unsafe_offset=CONF_W_SEED_GIVEN] != 0.0
    s.seed = Int(w[unsafe_offset=CONF_W_SEED])
    s.kreg_given = w[unsafe_offset=CONF_W_KREG_GIVEN] != 0.0
    s.kreg = Int(w[unsafe_offset=CONF_W_KREG])
    s.lam = w[unsafe_offset=CONF_W_LAMBDA]
    s.method = Int(w[unsafe_offset=CONF_W_METHOD])
    s.cv = Int(w[unsafe_offset=CONF_W_CV])
    var count = Int(w[unsafe_offset=CONF_W_LEVELS])
    s.levels_form = Int(w[unsafe_offset=CONF_W_FORM])
    if count < 0 or CONF_HEAD + count > call[].param_count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CONFORMAL member's level words do not match their count")
    for i in range(count):  # small-loop(the confidence levels of one construction)
        s.levels.append(w[unsafe_offset=CONF_HEAD + i])
    var made = unsafe_alloc[ConfState](1)
    made.unsafe_write(s^)
    return Int(made)


def _free(state: Int):
    if state == 0:
        return
    var s = _StatePtr(unsafe_from_address=state)
    _replace_est(s, 0, False)
    _replace_ests(s, List[Int](), False)
    for i in range(len(s[].given)):  # small-loop(the construction's copies: one to three)
        member_state_free_made(s[].given[i])
    s.unsafe_deinit_pointee()
    s.unsafe_free()


def _walk_name(i: Int) -> Int:
    """THE WALK (leftovers2, 2026-12-07: the model file, core/member_meta_archive.mojo): the block names EXPORT by
    index answers, in the order IMPORT takes them back. The settings and the construction's copies of the estimator
    (`given`) come back by the construction by name (the file's NAMED node, its estimator values saved as fitted
    NAMEDs when they hold a fit); the walk carries what fit / conformalize made: the owned estimator_ / estimators_
    (MEMBER_BLOCK_HELD: whole C states, each a NAMED of its own in the file), the modes and words, the fitted lists."""
    if i == 0:
        return CONF_BLOCK_WORDS
    if i == 1:
        return MEMBER_BLOCK_HELD
    if i == 2:
        return CONF_BLOCK_SCORES
    if i == 3:
        return CONF_BLOCK_SORTED
    if i == 4:
        return CONF_BLOCK_SORTED_LOW
    if i == 5:
        return CONF_BLOCK_SORTED_HIGH
    if i == 6:
        return CONF_BLOCK_Q
    if i == 7:
        return CONF_BLOCK_Q_RAND
    if i == 8:
        return CONF_BLOCK_KS
    if i == 9:
        return CONF_BLOCK_KEPT_LEVELS
    return CONF_BLOCK_FOLDS


def _f64_view(values: List[Float64]) -> MemberMatrix:
    return MemberMatrix(Int(values.unsafe_ptr()), 1, len(values), MEMBER_F64)


def _export_walk(s: _StatePtr, call: _CallPtr) raises:
    """EXPORT by index (THE WALK): block `call.block` of _WALK_COUNT; `out_cols` the count, `block` its name, `dst` a
    view of the state's own words (the WORDS and the held handles built here, alive until the next export). Once per
    block per save; nothing per row."""
    var i = call[].block
    call[].out_cols = _WALK_COUNT
    if i < 0 or i >= _WALK_COUNT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CONFORMAL member's walk has " + String(_WALK_COUNT) + " blocks, asked block "
            + String(i))
    var name = _walk_name(i)
    call[].block = name
    # audit r8-core: THE CARRY FORM (MEMBER_HELD_CARRY, a set_params carry only, core/member_held_block.mojo): a held
    # state borrowed from the construction's copies (a prefit estimator_ / estimators_) is answered as owned, so the new
    # state takes the very fitted state (the old one lets go of it after the carry, `_export`); the save walk (no flag)
    # names it by its construction index as before. A borrowed estimator_ that is also one of borrowed estimators_
    # (made by no path today) would be handed over twice: refused, nothing changed on this state
    var carry = (call[].flags & MEMBER_HELD_CARRY) != 0
    var est_owned = s[].own_est or (carry and s[].est_ != 0)
    var ests_owned = s[].own_ests or (carry and len(s[].ests_) > 0)
    if carry and not s[].own_est and not s[].own_ests and s[].est_ != 0:
        for k in range(len(s[].ests_)):  # small-loop(the held models: three)
            if s[].ests_[k] == s[].est_:
                raise Error("RuntimeError: mojolearn core: " + _name(s[].kind) + " holds its estimator_ among its "
                    + "estimators_; the carry cannot hand it over once")
    if name == CONF_BLOCK_WORDS:
        var est_mode = 0
        if s[].est_ != 0:
            est_mode = -1 if est_owned else 0
            if not est_owned:
                for k in range(len(s[].given)):  # small-loop(the construction's copies: one to three)
                    if s[].given[k] == s[].est_:
                        est_mode = k + 1
        var ests_mode = 0
        if len(s[].ests_) > 0:
            ests_mode = -1 if ests_owned else 1
        s[].walk = [Float64(est_mode), Float64(ests_mode), Float64(len(s[].ests_) if ests_owned else 0),
                    Float64(s[].scores_rows), Float64(s[].scores_cols), 1.0 if s[].conformalized else 0.0,
                    bitcast[DType.float64](s[].class_seed)]
        call[].dst = _f64_view(s[].walk)
        return
    if name == MEMBER_BLOCK_HELD:
        s[].pair = List[Int64]()
        if est_owned and s[].est_ != 0:
            s[].pair.append(Int64(s[].est_))
        if ests_owned:
            for k in range(len(s[].ests_)):  # small-loop(the held models: three, or the folds)
                s[].pair.append(Int64(s[].ests_[k]))
        call[].dst = MemberMatrix(Int(s[].pair.unsafe_ptr()), 1, len(s[].pair), MEMBER_I64)
        return
    if name == CONF_BLOCK_SCORES:
        call[].dst = _f64_view(s[].scores)
    elif name == CONF_BLOCK_SORTED:
        call[].dst = _f64_view(s[].sorted)
    elif name == CONF_BLOCK_SORTED_LOW:
        call[].dst = _f64_view(s[].sorted_low)
    elif name == CONF_BLOCK_SORTED_HIGH:
        call[].dst = _f64_view(s[].sorted_high)
    elif name == CONF_BLOCK_Q:
        call[].dst = _f64_view(s[].q)
    elif name == CONF_BLOCK_Q_RAND:
        call[].dst = _f64_view(s[].q_rand)
    elif name == CONF_BLOCK_KS:
        call[].dst = _f64_view(s[].ks)
    elif name == CONF_BLOCK_KEPT_LEVELS:
        call[].dst = _f64_view(s[].kept_levels)
    else:
        call[].dst = MemberMatrix(Int(s[].folds.unsafe_ptr()), 1, len(s[].folds), MEMBER_I32)


def _import_f64(call: _CallPtr, name: String) raises -> List[Float64]:
    """An imported float64 block's words, copied once."""
    var x = call[].x
    var n = (x.rows if x.rows > 0 else 0) * (x.cols if x.cols > 0 else 0)
    if n > 0 and (x.dtype & MEMBER_DTYPE_MASK) != MEMBER_F64:
        raise Error("ValueError: mojolearn: the model bytes hold the conformal " + name + " as dtype "
            + String(x.dtype) + "; float64 expected")
    var words = List[Float64](length=n, fill=0.0)
    if n > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64Words(unsafe_from_address=x.data), count=n)
    return words^


def _import(s: _StatePtr, call: _CallPtr) raises:
    """IMPORT of THE WALK's blocks by name (`_walk_name`), WORDS before the held states. The held states are taken
    (owned) only when they are exactly what the words name; on a refusal nothing is taken and the caller frees them.
    Once per block per load."""
    var name = call[].block
    if name == CONF_BLOCK_WORDS:
        var words = _import_f64(call, "words")
        if len(words) != _WALK_WORDS:
            raise Error("ValueError: mojolearn: the model bytes hold " + String(len(words)) + " conformal words; "
                + String(_WALK_WORDS) + " expected")
        s[].walk = words^
        s[].scores_rows = Int(s[].walk[3])
        s[].scores_cols = Int(s[].walk[4])
        s[].conformalized = s[].walk[5] != 0.0
        s[].class_seed = bitcast[DType.uint64](s[].walk[6])
        return
    if name == MEMBER_BLOCK_HELD:
        if len(s[].walk) != _WALK_WORDS:
            raise Error("ValueError: mojolearn: the model bytes are malformed: the conformal held estimators come "
                + "before their words")
        var est_mode = Int(s[].walk[0])
        var ests_mode = Int(s[].walk[1])
        var n_ests = Int(s[].walk[2])
        var x = call[].x
        var m = (x.rows if x.rows > 0 else 0) * (x.cols if x.cols > 0 else 0)
        var want = (1 if est_mode == -1 else 0) + (n_ests if ests_mode == -1 else 0)
        if m != want or (m > 0 and (x.dtype & MEMBER_DTYPE_MASK) != MEMBER_I64) or n_ests < 0:
            raise Error("ValueError: mojolearn: the model bytes hold " + String(m) + " conformal estimators; the "
                + "words name " + String(want))
        if est_mode > len(s[].given) or (ests_mode == 1 and len(s[].given) == 0) or est_mode < -1:
            raise Error("ValueError: mojolearn: the model bytes name an estimator copy this "
                + _name(s[].kind) + " was not made with")
        var held = _I64P(unsafe_from_address=x.data)
        for k in range(m):  # small-loop(the held models: at most one plus the folds)
            _ = member_state_find(Int(held[unsafe_offset=k]))  # every handle a live state before any is taken
        var at = 0
        if est_mode == -1:
            _replace_est(s, Int(held[unsafe_offset=0]), True)
            at = 1
        elif est_mode > 0:
            _replace_est(s, s[].given[est_mode - 1], False)  # the construction's copy stays owned by `given`
        else:
            _replace_est(s, 0, False)
        if ests_mode == -1:
            var hs = List[Int](capacity=n_ests)
            for k in range(n_ests):  # small-loop(the held models: three, or the folds)
                hs.append(Int(held[unsafe_offset=at + k]))
            _replace_ests(s, hs^, True)
        elif ests_mode == 1:
            _replace_ests(s, s[].given.copy(), False)  # the construction's copies stay owned by `given`
        else:
            _replace_ests(s, List[Int](), False)
        return
    if name == CONF_BLOCK_SCORES:
        s[].scores = _import_f64(call, "conformity_scores_")
    elif name == CONF_BLOCK_SORTED:
        s[].sorted = _import_f64(call, "sorted scores")
    elif name == CONF_BLOCK_SORTED_LOW:
        s[].sorted_low = _import_f64(call, "sorted low scores")
    elif name == CONF_BLOCK_SORTED_HIGH:
        s[].sorted_high = _import_f64(call, "sorted high scores")
    elif name == CONF_BLOCK_Q:
        s[].q = _import_f64(call, "quantiles")
    elif name == CONF_BLOCK_Q_RAND:
        s[].q_rand = _import_f64(call, "randomized quantiles")
    elif name == CONF_BLOCK_KS:
        s[].ks = _import_f64(call, "RAPS k values")
    elif name == CONF_BLOCK_KEPT_LEVELS:
        s[].kept_levels = _import_f64(call, "confidence levels")
    elif name == CONF_BLOCK_FOLDS:
        var x = call[].x
        var n = (x.rows if x.rows > 0 else 0) * (x.cols if x.cols > 0 else 0)
        if n > 0 and (x.dtype & MEMBER_DTYPE_MASK) != MEMBER_I32:
            raise Error("ValueError: mojolearn: the model bytes hold the conformal folds_ as dtype " + String(x.dtype)
                + "; int32 expected")
        var folds = List[Int32](length=n, fill=Int32(0))
        if n > 0:
            unsafe_memcpy(dest=folds.unsafe_ptr(), src=I32P(unsafe_from_address=x.data), count=n)
        s[].folds = folds^
    else:
        raise Error("ValueError: mojolearn: the model bytes hold block " + String(name) + ", which a "
            + _name(s[].kind) + " does not take")


def _export(s: _StatePtr, call: _CallPtr) raises:
    """A fitted attribute by name (module note); the index walk is THE WALK (`_export_walk`)."""
    if (call[].flags == META_EXPORT_RELEASE | MEMBER_HELD_CARRY) and call[].block == MEMBER_BLOCK_HELD:
        # audit r8-core: the old state after a CARRY (`_export_walk`'s carry form): the construction copies the carry
        # handed over as owned (a prefit estimator_ / estimators_) are the new state's now: their `given` slots are
        # emptied (its FREE skips 0) beside the owned ones let go. Once per carry
        for k in range(len(s[].given)):  # small-loop(the construction's copies: one to three)
            var handed = (not s[].own_est and s[].est_ != 0 and s[].given[k] == s[].est_)
            if not s[].own_ests:
                for j in range(len(s[].ests_)):  # small-loop(the held models: three)
                    if s[].given[k] == s[].ests_[j]:
                        handed = True
            if handed:
                s[].given[k] = 0
        s[].own_est = False
        s[].own_ests = False
        return
    if call[].flags == META_EXPORT_RELEASE and call[].block == MEMBER_BLOCK_HELD:
        # audit iterimp-save (2026-12-10; THE NESTED ADOPTION, core/meta_words.mojo, as a META member answers it): the
        # held estimator_ / estimators_ change owner, nothing freed or copied. A set_params of a fitted state carries
        # the walk's MEMBER_BLOCK_HELD into a new state that takes them OWNED (`_import`, est mode -1); the old state
        # lets go of them before its FREE (and a refused carry's new state lets go of what it took, which are the old
        # state's): core/member_host_params.mojo `_set_plain`, `_carry_release`. Before, both owned them, so the old
        # state's FREE freed the states the new one predicts with. Once per carry
        s[].own_est = False
        s[].own_ests = False
        return
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        _export_walk(s, call)
        return
    var name = _name(s[].kind)
    var block = call[].block
    if block == CONF_BLOCK_Q or block == CONF_BLOCK_Q_RAND or block == CONF_BLOCK_KS:
        # rt4r2-walk (2026-12-08): by name too (were the save walk's only): the conformalized quantiles, the
        # randomized-score quantiles and the per-level k_reg values predict reads (:1044-1045), made by the
        # conformalize arithmetic; core/schema/conformal.json quantiles_ / randomized_quantiles_ / k_reg_, hashed by
        # digest_
        if block == CONF_BLOCK_Q:
            call[].dst = _f64_view(s[].q)
        elif block == CONF_BLOCK_Q_RAND:
            call[].dst = _f64_view(s[].q_rand)
        else:
            call[].dst = _f64_view(s[].ks)
        return
    if block == CONF_BLOCK_SCORES:
        if len(s[].scores) == 0:
            raise Error("AttributeError: '" + name + "' object has no attribute 'conformity_scores_'")
        var cols = s[].scores_cols if s[].scores_cols > 0 else 1
        var rows = s[].scores_rows if s[].scores_cols > 0 else len(s[].scores)
        call[].dst = MemberMatrix(Int(s[].scores.unsafe_ptr()), rows, cols, MEMBER_F64)
        return
    if block == CONF_BLOCK_FOLDS:
        if s[].kind != CONF_KIND_CCR or len(s[].folds) == 0:
            raise Error("AttributeError: '" + name + "' object has no attribute 'folds_'")
        call[].dst = MemberMatrix(Int(s[].folds.unsafe_ptr()), 1, len(s[].folds), MEMBER_I32)
        return
    if block == CONF_BLOCK_ESTIMATOR:
        if s[].est_ == 0:
            raise Error("AttributeError: '" + name + "' object has no attribute 'estimator_'")
        s[].pair = [Int64(member_state_find(s[].est_)[].family), Int64(s[].est_)]
        call[].dst = MemberMatrix(Int(s[].pair.unsafe_ptr()), 1, 2, MEMBER_I64)
        return
    if block == CONF_BLOCK_RESIDUAL:
        if s[].kind != CONF_KIND_SCR or len(s[].ests_) == 0:
            raise Error("AttributeError: '" + name + "' object has no attribute 'residual_estimator_'")
        s[].pair = [Int64(member_state_find(s[].ests_[0])[].family), Int64(s[].ests_[0])]
        call[].dst = MemberMatrix(Int(s[].pair.unsafe_ptr()), 1, 2, MEMBER_I64)
        return
    if block == CONF_BLOCK_ESTIMATORS:
        if len(s[].ests_) == 0:
            raise Error("AttributeError: '" + name + "' object has no attribute 'estimators_'")
        s[].pair = List[Int64](capacity=2 * len(s[].ests_))
        for i in range(len(s[].ests_)):  # small-loop(the held models)
            s[].pair.append(Int64(member_state_find(s[].ests_[i])[].family))
            s[].pair.append(Int64(s[].ests_[i]))
        call[].dst = MemberMatrix(Int(s[].pair.unsafe_ptr()), len(s[].ests_), 2, MEMBER_I64)
        return
    raise Error("ValueError: mojolearn core: " + name + " has no block " + String(block))


def _method(s: _StatePtr, call: _CallPtr) raises:
    var q = call[].block
    var kind = s[].kind
    if kind == CONF_KIND_SCR:
        if q == CONF_Q_FIT:
            _fit_clone(s, call, String("SplitConformalRegressor.fit"))
        elif q == CONF_Q_CONFORMALIZE:
            _scr_conformalize(s, call)
        elif q == CONF_Q_INTERVAL:
            _scr_interval(s, call)
        elif q == CONF_Q_PREDICT:
            _plain_predict(s, call, String("SplitConformalRegressor.predict"))
        else:
            member_unsupported(_name(kind), MEMBER_OP_PREDICT)
    elif kind == CONF_KIND_SCC:
        if q == CONF_Q_FIT:
            _fit_clone(s, call, String("SplitConformalClassifier.fit"))
        elif q == CONF_Q_CONFORMALIZE:
            _scc_conformalize(s, call)
        elif q == CONF_Q_INTERVAL:
            _scc_sets(s, call)
        elif q == CONF_Q_PREDICT:
            _plain_predict(s, call, String("SplitConformalClassifier.predict"))
        else:
            member_unsupported(_name(kind), MEMBER_OP_PREDICT)
    elif kind == CONF_KIND_CCR:
        if q == CONF_Q_CONFORMALIZE:
            _ccr_fit_conformalize(s, call)
        elif q == CONF_Q_INTERVAL:
            _ccr_interval(s, call)
        elif q == CONF_Q_PREDICT:
            _ccr_predict(s, call)
        else:
            member_unsupported(_name(kind), MEMBER_OP_PREDICT)
    else:
        if q == CONF_Q_FIT:
            _cqr_fit(s, call)
        elif q == CONF_Q_CONFORMALIZE:
            _cqr_conformalize(s, call)
        elif q == CONF_Q_INTERVAL:
            _cqr_interval(s, call)
        elif q == CONF_Q_PREDICT:
            _cqr_predict(s, call)
        else:
            member_unsupported(_name(kind), MEMBER_OP_PREDICT)


def _conformal_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        var can = MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        if call[].state != 0:
            var held = _StatePtr(unsafe_from_address=call[].state)
            can |= _rows_together(held)
            if member_handoff_route(call[].route) and _reads_handoff(held):
                can |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY  # (lane w833: `_rows`)
            if member_handoff_route(call[].route) and _takes_lent(held):
                can |= MEMBER_DEVICE_X_FIT  # (lane w1143: the arrays of its two fitting methods, `_model_rows`)
        return can
    if operation == MEMBER_OP_NEW:
        call[].state = _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call[].state)
        call[].state = 0
        return 0
    if call[].state == 0:
        raise Error("RuntimeError: mojolearn core: a CONFORMAL member call names no state")
    var s = _StatePtr(unsafe_from_address=call[].state)
    if operation == MEMBER_OP_EXPORT:
        _export(s, call)
        return 0
    if operation == MEMBER_OP_IMPORT:
        _import(s, call)  # THE WALK's blocks (the model file's load, leftovers2)
        return 0
    if operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        _method(s, call)
        return 0
    member_unsupported(_name(s[].kind), operation)
    return 0


def conformal_member_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the CONFORMAL family (schema `MEMBER_ABI`), LATE-BOUND (core/member_late_entry.mojo: it calls
    the core's host door, which imports the resolver: core/member_route_rows_conformal.mojo reads it from the leaf)."""
    try:
        var word = _conformal_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
