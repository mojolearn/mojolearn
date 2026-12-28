# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL FAMILY AS A MEMBER (family CAUSAL; lane causal, E3a META-CAUSAL, 2026-12-07; docs/plans/
C_LIBRARY_PASS3_SPEC.md 3.7 row CAUSAL, 5.1, 7.2 row E3a): LogisticRegressionPropensityModel (kind 0), IPWEstimator
(1), DRLearner (2), NearestNeighborMatch (3), SLearner (4), TLearner (5), XLearner (6) through the member ABI
(core/member_abi.mojo), so the C library and every adapter over it serve what bindings/mojolearn/causal.py serves.

ONE BODY. Every computation is the doors' RUN, called, never copied: the propensity fit causal/propensity.mojo
`propensity_fit` over the linear family's LogisticRegression member, the scores `propensity_predict` / `clip_into`,
the trimming causal/host_entry.mojo `causal_trim_apply` (the door's `apply_trim`), the weighting causal/ipw.mojo
`ipw`, the cross-fitting causal/folds.mojo + causal/dr.mojo, the matching causal/matching.mojo `nn_match`, the
meta-learners causal/meta.mojo; on a GPU column the doors' device requests (causal/request.mojo words, the same
fields in the same order) on the route's entry `causal_native_v1` (causal/device*.mojo). What the doors decided on
Python objects is made here on typed values in the doors' order and words: the data checks (bindings/causal_unpack.mojo
`vec64`, `vec64_n`, `treatment64`, the row and width checks), and the constructor fields' refusals, which the C
admission (ensemble/meta_admit_causal.mojo) read when the estimator was made and handed over in `CausalNested.refusals`
(raised here at the point of the fit where the door reads each field). The Python doors switch to this member in
the Python pass (C_LIBRARY_PASS3_SPEC.md 7.4); until then both call the same bodies: the same bits on the same column.

THE COLUMN is the library's, known at compile time (core/member_route_rule.mojo MEMBER_ROUTE_COLUMN_HOST): the CPU
library runs the host bodies (the doors' `image is None` branch), a GPU library sends the doors' device requests
(their `causal_run`). The nuisance members' routes are this library's too (the admission resolved them).

THE CALL (core/schema/causal.json): X float32 (cast by the core; a NearestNeighborMatch score and every y are read AS
GIVEN, float64 exactly: MEMBER_X_AS_GIVEN / MEMBER_Y_AS_GIVEN, as the doors' `vec64` reads them); the treatment,
the given propensity scores and DRLearner's W and groups are method keywords packed into the call's option words
(MEMBER_FIT_OPTIONS: a count word, a given flag and a columns word each, the float64 elements appended in the
parameter order: `_Options`); the scalar keywords (alpha, T0, T1) option words; an inference a
form word (causal/causal_schema.mojo `causal_given_hook`). Every method that returns arrays keeps them in a RESULT
(MEMBER_BLOCK_FAMILY + CAUSAL_RESULT_BLOCK + j, read right after the call by the C library); its queries
(call.block with MEMBER_FAMILY_QUERY): CAUSAL_Q_*.

FITTED BLOCKS (EXPORT / IMPORT, the attributes of core/schema/causal.json): MEMBER_BLOCK_SCALARS (float64 words,
CAUSAL_S_*) and MEMBER_BLOCK_FAMILY + i (CAUSAL_B_*: float32, float64, int64 or uint8 arrays, a vector 1 x n, a
matrix rows x cols). A block that a Python object does not have yet (NearestNeighborMatch's att_ before a call with
an outcome) is empty and its named read is refused in Python's AttributeError words. A fit that raises keeps the
state's previous fit (the doors raise before their PACK).

A FINAL STAGE OF ITS OWN (DRLearner's model_final and featurizer, causal/final_model.mojo; lane w1061): clones the settings
hold, fitted states the slot holds (`CausalSlot.final`), and the X, pseudo-outcomes and weights they were fitted on. EXPORT
carries those rows and IMPORT fits the stage again on them: the same estimators on the same words.

THE TREATMENTS (`categories`): coded once at fit (`_coded`: 0 the first, the control), so every RUN sees 0 and 1; T0 and T1
name categories, and the opposite contrast is the fitted model's words negated (`_turned`): exact. The S-, T- and X-learner
take more than two (causal/meta.mojo THE ARMS; `_arms_fit`, `_Contrast`); DRLearner is refused them at its admission.

LIFETIME: the state owns every fitted word (copied from the request's buffers) and its admitted settings (taken from
causal/causal_plans.mojo at NEW; its clones closed at FREE); nothing points into a caller's buffer after a call. THE GIL: MEMBER_GIL_FREE (the
doors released the GIL around the same RUN). The store is one process slot by name with its own lock (SECOND BINARY:
two C libraries in one process share it by name; a state is used through the library that made it).
Cost (AGENTS.md "Care"): per call the doors' checks (each scan split across the host cores by its causal/common.mojo
body), the RUN, one copy of each output into the state. Nothing per row here. Serial by nature: admission order and
the store's bookkeeping; every n-sized step is the RUN's.
"""
from std.memory import unsafe_memcpy, bitcast
from core.seed_u64 import seed_of_word
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_U8, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW,
    MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_GIL_FREE,
    MEMBER_X_AS_GIVEN, MEMBER_Y_AS_GIVEN, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans, member_unsupported,
    member_dtype_bytes, member_outputs_in_result, MEMBER_OP_OUTPUTS, MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_QUERY,
)
from core.member_device_io import MemberHanded, member_handoff_route
from core.member_convert import member_convert
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.entry_table import EntryRef, entry_ref_call
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.host_finite_scan import host_all_finite_f64, host_all_finite_f32
from causal.common import (
    F64P, F32P, U8P, I64P, f32_at, f64_at, ptr32, ptr64, inference, Inference, copy64, any_not_binary, count_treated, hstack_f32,
    mean_of, to_i64, fixed_sum, scale64, gather_f64, gather_rows_f32, to_f32, arm_codes, nan_word,
    rows_where,
)
from causal.bootstrap import BOOT_PIVOT, StepFloat64s, boot_intervals, boot_level, boot_rows, gather_rows_f64
from causal.causal_schema import CAUSAL_FORM_BOOTSTRAP, CAUSAL_FORM_OTHER
from core.host_parallel import host_parallelize
from causal.request import Words, DOP_PREDICT, DOP_IPW, DOP_DR, DOP_MATCH, DOP_X_IMPUTE, DOP_EFFECT, DOP_BOOT
from causal.native_abi import CAUSAL_OP_DEVICE_RUN
from causal.bodies import IS_M, IS_M1, IS_MU1, IS_MU0, IS_TAU, IS_SE, IS_COUNT, DRS_COUNT
from causal.causal_words import LogitSpec, LinearSpec, TRIM_NONE, EST_ATT
from causal.propensity import PropensityFit, propensity_fit, propensity_predict, clip_into
from causal.ipw import ipw, IpwResult
from causal.host_entry import causal_trim_apply
from causal.final_model import FinalFit, final_effects, final_features
from causal.folds import crossfit_folds, crossfit_group_folds, iteration_seed, rows_matching
from causal.nuisance import linear_fit
from core.nested_regressor import NESTED_FACT_PARALLEL, nested_regressor_close, nested_regressor_facts
from core.step_words import StepWords  # a word by its place: the raw pointer is touched there alone
from causal.dr import DrResult, dr_nuisance_fits, dr_post, dr_finish, effect_rows
from causal.matching import MatchResult, nn_match
from causal.meta import (
    META_S, META_T, META_X, META_X_LESS, XL_G, XL_TAU0, arms_words, contrast_kind, contrast_words, meta_fit_arms,
    meta_fit_stage1, meta_impute, meta_fit_stage2, meta_effect, meta_effect_less, meta_rows, meta_width,
)
from causal.causal_plans import (
    CausalNested, CausalPlans, causal_kind_name, causal_reg_of, CAUSAL_REG_MODEL0, CAUSAL_REG_CATE0, CAUSAL_REG_FINAL,
    CAUSAL_R_SPEC, CAUSAL_R_ADMIT, CAUSAL_R_CLIP, CAUSAL_R_ESTIMAND,
    CAUSAL_R_WEIGHTING, CAUSAL_R_ALPHA, CAUSAL_R_TRIM, CAUSAL_R_CV, CAUSAL_R_FINAL, CAUSAL_R_FEATURIZER, CAUSAL_R_MC,
    CAUSAL_R_CATEGORIES, CAUSAL_R_MINP, CAUSAL_R_SEED, CAUSAL_R_MISSING, CAUSAL_R_CALIPER, CAUSAL_R_RATIO,
    CAUSAL_R_JOBS, CAUSAL_KIND_PROPENSITY, CAUSAL_KIND_IPW, CAUSAL_KIND_DR, CAUSAL_KIND_MATCH, CAUSAL_KIND_S,
    CAUSAL_KIND_T, CAUSAL_KIND_X, CAUSAL_W_KIND, CAUSAL_W_STORE, CAUSAL_WORDS_PROPENSITY, CAUSAL_WORDS_IPW,
    CAUSAL_WORDS_DR, CAUSAL_WORDS_MATCH, CAUSAL_WORDS_META, CAUSAL_W_P_INTERCEPT, CAUSAL_W_P_CLIP,
    CAUSAL_W_IPW_ESTIMAND, CAUSAL_W_IPW_WEIGHTING, CAUSAL_W_IPW_ALPHA, CAUSAL_W_IPW_CLIP, CAUSAL_W_IPW_TRIM,
    CAUSAL_W_DR_ITERATIONS, CAUSAL_W_DR_MEDIAN, CAUSAL_W_DR_CATEGORIES, CAUSAL_W_META_CATEGORIES,
    CAUSAL_W_DR_CV, CAUSAL_W_DR_MINP, CAUSAL_W_DR_SEED, CAUSAL_W_M_HAS_CALIPER, CAUSAL_W_M_CALIPER,
    CAUSAL_W_M_REPLACE, CAUSAL_W_M_RATIO, CAUSAL_W_M_SHUFFLE, CAUSAL_W_M_SEED,
)

#: THE QUERIES (call.block with MEMBER_FAMILY_QUERY; none: the kind's plain PREDICT, Q 0):
#:   LogisticRegressionPropensityModel  predict (none)
#:   IPWEstimator                       conf_int 1
#:   DRLearner                          effect (none), ate 1, ate_interval 2, att_interval 3, effect_interval 4
#:   NearestNeighborMatch               match 1, estimate_att 2, att_interval 3
#:   S / T / XLearner                   effect (none), ate 1, predict 2, effect_interval 3, ate_interval 4
comptime CAUSAL_Q_PLAIN = 0
comptime CAUSAL_Q_1 = 1
comptime CAUSAL_Q_2 = 2
comptime CAUSAL_Q_3 = 3
comptime CAUSAL_Q_4 = 4

#: The RESULT arrays of the last call: MEMBER_BLOCK_FAMILY + CAUSAL_RESULT_BLOCK + j (float64; the matched pairs int64)
comptime CAUSAL_RESULT_BLOCK = 32
comptime CAUSAL_RESULTS = 3

#: The fitted scalars (MEMBER_BLOCK_SCALARS, float64 words) and arrays (MEMBER_BLOCK_FAMILY + i) of each kind.
#: LogisticRegressionPropensityModel
comptime CAUSAL_S_P_INTERCEPT = 0
comptime CAUSAL_S_P_ITER = 1
comptime CAUSAL_S_P_FEATURES = 2
comptime CAUSAL_SCALARS_P = 3
comptime CAUSAL_B_P_COEF = 0          # float32 [d]
comptime CAUSAL_BLOCKS_P = 1
#: IPWEstimator
comptime CAUSAL_S_IPW_EFFECT = 0
comptime CAUSAL_S_IPW_STDERR = 1
comptime CAUSAL_S_IPW_PVALUE = 2
comptime CAUSAL_S_IPW_MU1 = 3
comptime CAUSAL_S_IPW_MU0 = 4
comptime CAUSAL_S_IPW_KEPT = 5
comptime CAUSAL_S_IPW_ITER = 6
comptime CAUSAL_SCALARS_IPW = 7
comptime CAUSAL_B_IPW_PROPENSITY = 0  # float64 [n]
comptime CAUSAL_B_IPW_WEIGHTS = 1     # float64 [n]
comptime CAUSAL_B_IPW_KEPT = 2        # uint8 [n]
comptime CAUSAL_B_IPW_CONF_INT = 3    # float64 [2]
comptime CAUSAL_B_IPW_TRIM = 4        # float64 [2]
comptime CAUSAL_BLOCKS_IPW = 5
#: DRLearner
comptime CAUSAL_S_DR_ATE = 0
comptime CAUSAL_S_DR_ATE_SE = 1
comptime CAUSAL_S_DR_ATE_P = 2
comptime CAUSAL_S_DR_ATT = 3
comptime CAUSAL_S_DR_ATT_SE = 4
comptime CAUSAL_S_DR_ATT_P = 5
comptime CAUSAL_S_DR_INTERCEPT = 6
comptime CAUSAL_S_DR_FEATURES = 7
comptime CAUSAL_S_DR_COLUMNS = 8      # the columns the final model reads (X's, or the featurizer's)
comptime CAUSAL_S_DR_BOOT = 9         # causal/bootstrap.mojo's type + 1; 0: fitted without inference='bootstrap'
comptime CAUSAL_SCALARS_DR = 10
comptime CAUSAL_B_DR_PROPENSITY = 0   # float64 [n]
comptime CAUSAL_B_DR_MU0 = 1
comptime CAUSAL_B_DR_MU1 = 2
comptime CAUSAL_B_DR_PSEUDO = 3
comptime CAUSAL_B_DR_FOLDS = 4        # int64 [n]
comptime CAUSAL_B_DR_COEF = 5         # float32 [columns] (empty: fitted without X, or with a model_final: Python's None)
#: What a learner with a model_final or a featurizer keeps to fit them again (causal/final_model.mojo), empty for any other:
comptime CAUSAL_B_DR_ROWS = 6         # float32 [n, d]: X
comptime CAUSAL_B_DR_WEIGHTS = 7      # float32 [n]: the sample weights (or empty)
comptime CAUSAL_B_DR_TREATED = 8      # float64 [n]: the treatment's codes, with inference='bootstrap' alone
comptime CAUSAL_B_DR_OUTCOMES = 9     # float32 [replicates, n]: each one's pseudo-outcomes, likewise
comptime CAUSAL_B_DR_BOOT = 10        # float64 [replicates, 3 + columns]: each one's ATE, ATT, intercept, coefficients (or empty)
comptime CAUSAL_BLOCKS_DR = 11
#: NearestNeighborMatch
comptime CAUSAL_S_M_MATCHED = 0
comptime CAUSAL_S_M_CALIPER = 1
comptime CAUSAL_SCALARS_M = 2
comptime CAUSAL_B_M_TREATED = 0       # int64 [pairs]
comptime CAUSAL_B_M_CONTROL = 1       # int64 [pairs]
comptime CAUSAL_B_M_ATT = 2           # float64 [3]: att_, att_stderr_, att_pvalue_ (empty before a call with y)
comptime CAUSAL_BLOCKS_M = 3
#: S / T / XLearner
comptime CAUSAL_S_META_FEATURES = 0
comptime CAUSAL_S_META_BOOT = 1       # as CAUSAL_S_DR_BOOT
comptime CAUSAL_SCALARS_META = 2
comptime CAUSAL_B_META_COEF = 0       # float32 [rows, width]
comptime CAUSAL_B_META_BOOT = 1       # float64 [replicates, rows x width]: each one's models_coef_ (or empty)
comptime CAUSAL_BLOCKS_META = 2

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
# MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store and the nested plans
# (causal/causal_plans.mojo) have their locks; the nested states a fit runs are its OWN leaf plans of fixed kinds
# (LogisticRegression, LinearRegression, Ridge: each MEMBER_GIL_FREE; ensemble/meta_admit_causal.mojo `_leaf_plan`), never
# a caller's state; the entries are API tables published once. So its C calls take no process lock.
comptime _BASE = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
                  | MEMBER_Y_AS_GIVEN)
#: the family's union (a call with no state); each kind's own mask: `_capabilities`
comptime _CAPABILITIES = _BASE | MEMBER_X_AS_GIVEN | MEMBER_CAN_SAMPLE_WEIGHT


def _is_learner(kind: Int) -> Bool:
    """SLearner, TLearner and XLearner, whose effect is a fold of linear scores of X (`_meta_call`)."""
    return kind == CAUSAL_KIND_S or kind == CAUSAL_KIND_T or kind == CAUSAL_KIND_X


def _capabilities(kind: Int) -> Int:
    """The kind-exact mask: NearestNeighborMatch reads its score (X) as given; DRLearner takes sample_weight."""
    if kind == CAUSAL_KIND_MATCH:
        return _BASE | MEMBER_X_AS_GIVEN
    if kind == CAUSAL_KIND_DR:
        return _BASE | MEMBER_CAN_SAMPLE_WEIGHT
    return _BASE


# ---------------------------------------------------------------- the fitted words of one state


struct CausalBlock(Copyable, Movable, Defaultable):
    """One array: its bytes, MEMBER dtype, rows and columns (a vector: 1 x n; empty: rows 0)."""
    var data: List[UInt8]
    var dtype: Int
    var rows: Int
    var cols: Int

    def __init__(out self):
        self.data = List[UInt8]()
        self.dtype = MEMBER_F64
        self.rows = 0
        self.cols = 0

    def __init__(out self, address: Int, dtype: Int, rows: Int, cols: Int):
        """A copy of rows x cols elements of `dtype` at `address` (nothing when empty)."""
        var bytes = rows * cols * member_dtype_bytes(dtype)
        self.data = List[UInt8](unsafe_uninit_length=bytes)  # every byte copied below (audit-misc: no zero fill)
        if bytes > 0:
            unsafe_memcpy(dest=self.data.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](
                unsafe_from_address=address), count=bytes)
        self.dtype = dtype
        self.rows = rows if bytes > 0 else 0
        self.cols = cols if bytes > 0 else 0

    def address(self) -> Int:
        """Its bytes' address (a call writes its answer here: `_f64_out`)."""
        return Int(self.data.unsafe_ptr())

    def view(self) -> MemberMatrix:
        if self.rows == 0:
            return MemberMatrix(Int(self.data.unsafe_ptr()), 0, 0, self.dtype)
        return MemberMatrix(Int(self.data.unsafe_ptr()), self.rows, self.cols, self.dtype)


def _f64_block(values: List[Float64]) -> CausalBlock:
    return CausalBlock(Int(values.unsafe_ptr()), MEMBER_F64, 1, len(values))


def _f64_out(n: Int) -> CausalBlock:
    """A 1 x n float64 block, zeroed, for a call to write its per-row answer into directly (audit-misc: the answers
    were written into a list, then copied into the block once more per call); empty for n 0, as `_f64_block`'s."""
    var out = CausalBlock()
    out.dtype = MEMBER_F64
    if n > 0:
        out.data = List[UInt8](length=n * 8, fill=UInt8(0))
        out.rows = 1
        out.cols = n
    return out^


struct CausalSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var kind: Int
    var params: List[Float64]
    var nested: CausalNested
    var scalars: List[Float64]
    var blocks: List[CausalBlock]
    var result: List[CausalBlock]
    var final: FinalFit  # DRLearner's model_final and featurizer as fitted (causal/final_model.mojo)

    def __init__(out self):
        self.final = FinalFit()
        self.fitted = False
        self.kind = 0
        self.params = List[Float64]()
        self.nested = CausalNested()
        self.scalars = List[Float64]()
        self.blocks = List[CausalBlock]()
        self.result = List[CausalBlock]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as CausalStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's cleared
# lists and nested plan are freed after the unlock). V5: the store became MemberStoreTable[CausalSlot] (generation /
# live moved from the slot to the store's cell); V4: the MemberPlan change (lane nested-meta, 2026-12-09); V3: audit
# doors-meta G; name and version move together (THE RULE). V7 (2026-12-22: MemberPlan gained log_proba_op / _query /
# _dtype, lane w695b). V9 (lane w1061): `final`, and the two clones of `nested`.
comptime _STORE = MemberStore[CausalSlot, "MojolearnCausalMemberStoreV9", 9, "causal", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[CausalSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(kind: Int, words: F64P, count: Int, var nested: CausalNested) raises -> Int:
    """A new state holding the NEW words and the nested plan (built here, outside the store's lock)."""
    var state = CausalSlot()
    state.kind = kind
    state.params = List[Float64](length=count, fill=0.0)
    for k in range(count):  # small-loop(the state's few NEW words, once per construction)
        state.params[k] = words[unsafe_offset=k]
    swap(state.nested, nested)  # taken by swap (AGENTS.md part 6), never moved out of an aggregate with ^
    return _STORE.mint(state^)


# ---------------------------------------------------------------- the inputs (the doors' UNPACK checks)


def _not_fitted(who: String) -> Error:
    return Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate arguments "
        + "before using this estimator.")


def _no_attribute(who: String, name: String) -> Error:
    return Error("AttributeError: '" + who + "' object has no attribute '" + name + "'")


def _x32(x: MemberMatrix, mut held: List[Float32]) raises -> Int:
    """X as dense row-major float32 (the core cast it; a strided view is copied once into `held`): its address."""
    if x.dense_host(MEMBER_F32):
        return x.data
    if x.dtype != MEMBER_F32:
        raise Error("TypeError: mojolearn core: a causal member reads X as float32")
    held = List[Float32](length=x.rows * x.cols, fill=0.0)
    var first = x.data + x.offset * x.stride * 4
    for r in range(x.rows):  # small-loop(a strided view's rows, copied once per call: memcpy each)
        unsafe_memcpy(dest=held.unsafe_ptr().unsafe_offset(r * x.cols), src=F32P(unsafe_from_address=first + r * x.stride * 4),
                      count=x.cols)
    return Int(held.unsafe_ptr())


def _f64(v: MemberMatrix, mut held: List[Float64]) raises -> Int:
    """A view given as the caller gave it (float32, float64, int32 or int64) as dense float64: no copy of a dense
    float64 view, else one conversion into `held` (core/member_convert.mojo, row tasks). Its address."""
    if v.dense_host(MEMBER_F64):
        return v.data
    var dtype = v.dtype & 255
    var item = member_dtype_bytes(dtype)
    if item == 0 or dtype == MEMBER_U8:
        raise Error("TypeError: mojolearn core: an input of dtype " + String(dtype) + " is not read by the causal "
            + "member (float32, float64, int32 and int64 are)")
    held = List[Float64](length=v.rows * v.cols, fill=0.0)
    member_convert(v.data + v.offset * v.stride * item, dtype, v.stride, Int(held.unsafe_ptr()), MEMBER_F64, v.rows,
                   v.cols, False)
    return Int(held.unsafe_ptr())


struct _Vec(Copyable, Movable):
    """An admitted float64 vector: its address and length (0: not given)."""
    var address: Int
    var n: Int

    def __init__(out self, address: Int, n: Int):
        self.address = address
        self.n = n

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


def _finite(address: Int, n: Int, who: String, name: String) raises:
    if not host_all_finite_f64(F64P(unsafe_from_address=address), n):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")


def _vec_view(v: MemberMatrix, mut held: List[Float64], who: String, name: String) raises -> _Vec:
    """`vec64` of a view (y, a score): one-dimensional (a vector or an n x 1 column), at least one value, finite."""
    if v.cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if v.rows < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one value")
    var address = _f64(v, held)
    _finite(address, v.rows, who, name)
    return _Vec(address, v.rows)


def _vec_n(v: _Vec, n: Int, who: String, name: String) raises:
    """`vec64_n`'s length rule."""
    if v.n != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(v.n) + " values for " + String(n) + " rows")


def _treatment(t: _Vec, n: Int, who: String, name: String) raises:
    """`treatment64`: n values (n < 0: any length), each 0 or 1, both arms present."""
    if n >= 0 and t.n != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(t.n) + " values for " + String(n) + " rows")
    if any_not_binary(t.ptr(), t.n):
        raise Error("ValueError: " + who + ": " + name + " must be binary (0 for control, 1 for treated)")
    var treated = count_treated(t.ptr(), t.n)
    if treated == 0 or treated == t.n:
        raise Error("ValueError: " + who + ": " + name + " must hold both treated (1) and control (0) rows")


struct _Array(Copyable, Movable):
    """One array keyword of the call (`_Options.array`): given, its float64 elements' address, count and columns."""
    var given: Bool
    var address: Int
    var count: Int
    var cols: Int

    def __init__(out self, given: Bool, address: Int, count: Int, cols: Int):
        self.given = given
        self.address = address
        self.count = count
        self.cols = cols


struct _Options(Movable):
    """The call's option words (MEMBER_FIT_OPTIONS): fixed words, then the array keywords' elements, in the parameter
    order (core/schema/causal.json: each array keyword packs {"count_tail": c} with its given flag and columns word)."""
    var words: Int
    var count: Int
    var next: Int

    def __init__(out self, call: _CallPtr):
        if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0:
            self.words = call[].params
            self.count = call[].param_count
        else:
            self.words = 0
            self.count = 0
        self.next = self.count

    def word(self, at: Int) -> Float64:
        if self.words == 0 or at < 0 or at >= self.count:
            return 0.0
        return F64P(unsafe_from_address=self.words)[unsafe_offset=at]

    def word_or(self, at: Int, default: Float64) -> Float64:
        """Option word `at`, or `default` when the call packed no option words."""
        if self.words == 0 or at < 0 or at >= self.count:
            return default
        return F64P(unsafe_from_address=self.words)[unsafe_offset=at]

    def begin(mut self, count_words: List[Int]) raises:
        """The arrays start after the fixed words: the last (sum of the arrays' counts) words."""
        var total = 0
        for c in range(len(count_words)):  # small-loop(the array keywords of one method: one to three)
            total += Int(self.word(count_words[c]))
        if total > self.count:
            raise Error("RuntimeError: mojolearn core: a causal call's option words hold " + String(self.count)
                + " words for arrays of " + String(total))
        self.next = self.count - total

    def array(mut self, count_at: Int, flag_at: Int, cols_at: Int) -> _Array:
        """The next array keyword (in the parameter order, after `begin`)."""
        var n = Int(self.word(count_at))
        if not (self.word(flag_at) != 0.0):
            return _Array(False, 0, 0, 0)
        var address = self.words + 8 * self.next
        self.next += n
        return _Array(True, address, n, Int(self.word(cols_at)))


def _keyword_vec(a: _Array, who: String, name: String) raises -> _Vec:
    """`vec64` of an array keyword: one-dimensional, at least one value, finite."""
    if a.cols > 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if a.count < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one value")
    _finite(a.address, a.count, who, name)
    return _Vec(a.address, a.count)


def _x_rows(x: MemberMatrix, n: Int, who: String, name: String, what: String) raises:
    if x.rows != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(x.rows) + " rows for " + String(n) + " " + what)


def _query(call: _CallPtr) -> Int:
    return call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else CAUSAL_Q_PLAIN


def _run(call: _CallPtr, w: Words) raises:
    """THE DEVICE REQUEST (a GPU library): the doors' `causal_run` on the route's entry (causal/native_entry.mojo
    `causal_native_v1`, operation CAUSAL_OP_DEVICE_RUN). Every buffer the words name is this frame's or the caller's."""
    var addresses: List[Int] = [w.address()]
    var ints: List[Int] = [w.count()]
    _ = entry_ref_call(call[].route.entry, CAUSAL_OP_DEVICE_RUN, addresses, ints, List[Float64]())
    _ = w.count()  # the words were read in place by the entry above


def _interval(est: Float64, se: Float64, alpha: Float64) raises -> Inference:
    """The doors' `causal_interval`: `alpha_level(alpha, "interval")`, then the normal interval."""
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: interval: alpha must be in (0, 1)")
    return inference(est, se, alpha)


def _result_scalars(slot: _SlotPtr, values: List[Float64]):
    """The call's RESULT: one float64 block of one value per output."""
    slot[].result = List[CausalBlock]()
    for j in range(len(values)):  # small-loop(a method's few scalar outputs)
        var one: List[Float64] = [values[j]]
        slot[].result.append(_f64_block(one))


def _categories_at(kind: Int) -> Int:
    return CAUSAL_W_DR_CATEGORIES if kind == CAUSAL_KIND_DR else CAUSAL_W_META_CATEGORIES


def _category(slot: _SlotPtr, value: Float64, who: String, name: String) raises -> Int:
    """The place of a treatment's value among `categories`."""
    ref words = slot[].params
    var at = _categories_at(slot[].kind)
    for c in range(Int(words[at])):  # small-loop(the treatments)
        if words[at + 1 + c] == value:
            return c
    raise Error("ValueError: " + who + ": " + name + " must be one of categories, got " + String(value))


def _t01(slot: _SlotPtr, opts: _Options, who: String) raises -> Int:
    """effect / ate's T0 and T1 (option words 0 and 1; defaults 0 and 1), two values of the treatment: what the effect of the
    second category over the first is multiplied by, 1, 0 (T0 is T1) or -1. With categories='auto' the treatment is 0 or 1,
    T0 must be 0 and T1 must be 1."""
    var t0 = opts.word_or(0, 0.0)
    var t1 = opts.word_or(1, 1.0)
    if slot[].params[_categories_at(slot[].kind)] == 0.0:
        if t0 != 0.0 or t1 != 1.0:
            raise Error("ValueError: " + who + ": the treatment is binary; T0 must be 0 and T1 must be 1")
        return 1
    return _category(slot, t1, who, "T1") - _category(slot, t0, who, "T0")


def _arms(slot: _SlotPtr) -> Int:
    """How many values the treatment has."""
    return max(Int(slot[].params[_categories_at(slot[].kind)]), 2)


struct _Contrast(Copyable, ImplicitlyCopyable, Movable):
    """T0 and T1 of a learner of several treatments: their places among `categories`; `several` False: the treatment has two
    values and `_t01`'s answer says it all."""
    var several: Bool
    var control: Int
    var treated: Int

    def __init__(out self, slot: _SlotPtr, opts: _Options, who: String, asked: Bool) raises:
        """`asked` False: the second category over the first."""
        self.several = _arms(slot) > 2
        self.control = 0
        self.treated = 1
        if self.several and asked:
            self.control = _category(slot, opts.word_or(0, 0.0), who, "T0")
            self.treated = _category(slot, opts.word_or(1, 1.0), who, "T1")

    def turn(self) -> Int:
        """0 for a treatment against itself, else 1: its model's words are made in the contrast's direction."""
        return 0 if self.control == self.treated else 1

def _coded(slot: _SlotPtr, t: _Vec, n: Int, who: String, mut held: List[Float64]) raises -> _Vec:
    """The treatment as 0 (the first category, the control) and 1: T itself with categories='auto', where it must be that;
    else its rows' places among `categories`, in `held`. Both arms present (of more than two, a meta-learner's fit counts
    them)."""
    var at = _categories_at(slot[].kind)
    var count = Int(slot[].params[at])
    if count == 0:
        _treatment(t, n, who, "T")
        return t.copy()
    if t.n != n:
        raise Error("ValueError: " + who + ": T has " + String(t.n) + " values for " + String(n) + " rows")
    var categories = List[Float64]()
    for c in range(count):  # small-loop(the treatments)
        categories.append(slot[].params[at + 1 + c])
    held = List[Float64](length=n, fill=0.0)
    var stray = arm_codes(t.ptr(), n, categories, ptr64(held))
    if stray >= 0:
        raise Error("ValueError: Found unknown categories [" + String(StepFloat64s(t.ptr()).load(stray))
                    + "] in column 0 during fit")
    if count == 2:
        var treated = count_treated(ptr64(held), n)
        if treated == 0 or treated == n:
            raise Error("ValueError: " + who + ": T must hold rows of both categories")
    return _Vec(Int(ptr64(held)), n)


def _turned(coefs: F32P, models: Int, words: Int, kind: Int):
    """`models` fitted learners of `words` float32 words each made to answer the opposite effect, to the bit: every word negated,
    but an X-learner's (META_X) of its two effect models alone. Model-sized, once a call that asks for it."""
    var w = StepWords[DType.float32](coefs)
    for m in range(models):  # small-loop(the learner, and its bootstrap replicates)
        var first = 0
        var last = words
        if kind == META_X:
            first = words // 5 * XL_TAU0
            last = words // 5 * XL_G
        for j in range(first, last):  # small-loop(a model's words)
            w.store(m * words + j, -w.load(m * words + j))


# ---------------------------------------------------------------- LogisticRegressionPropensityModel


def _scores(call: _CallPtr, x: Int, coef: Int, m: Int, d: Int, intercept: Bool, lo: Float64, hi: Float64,
            dst: Int) raises:
    """The clipped scores of m rows (the door's `propensity_predict` / DOP_PREDICT)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        propensity_predict(F32P(unsafe_from_address=x), F32P(unsafe_from_address=coef), m, d, intercept, lo, hi,
                           F64P(unsafe_from_address=dst))
    else:
        var w = Words(DOP_PREDICT)
        w.put(x)
        w.put(coef)
        w.put(m)
        w.put(d)
        w.put(1 if intercept else 0)
        w.put_word(lo)
        w.put_word(hi)
        w.put(dst)
        _run(call, w)


def _propensity_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """fit / fit_predict (bindings/causal_ipw_door.mojo `causal_propensity_fit`)."""
    var who = String("LogisticRegressionPropensityModel")
    var held_x = List[Float32]()
    var held_y = List[Float64]()
    var x = call[].x
    var n = x.rows
    var d = x.cols
    var xp = _x32(x, held_x)
    if not call[].y.given():
        raise Error("TypeError: LogisticRegressionPropensityModel.fit() missing 1 required positional argument: 'y'")
    var t = _vec_view(call[].y, held_y, who, "y")
    _treatment(t, n, who, "y")
    slot[].nested.refused(CAUSAL_R_SPEC)
    slot[].nested.refused(CAUSAL_R_ADMIT)
    slot[].nested.refused(CAUSAL_R_CLIP)
    var lo = slot[].params[CAUSAL_W_P_CLIP]
    var hi = slot[].params[CAUSAL_W_P_CLIP + 1]
    var fit = propensity_fit(F32P(unsafe_from_address=xp), t.ptr(), n, d, slot[].nested.logit)
    var want = call[].fit_output != 0
    var p = _f64_out(n if want else 0)  # the scores written in the RESULT block itself (audit-misc: no copy)
    if want:
        _scores(call, xp, Int(fit.coef.unsafe_ptr()), n, d, slot[].nested.logit.intercept, lo, hi, p.address())
    _ = len(held_x)  # read through xp above
    _ = len(held_y)
    _propensity_keep_fit(slot, fit.coef, fit.iterations, d)
    slot[].result = List[CausalBlock]()
    if want:
        slot[].result.append(p^)


def _propensity_keep_fit(slot: _SlotPtr, coef: List[Float32], iterations: Int, d: Int):
    """The fit into the state: coef_ (d float32), intercept_ (word d widened), n_iter_, n_features_in_ (the door's
    PACK, causal_ipw_door.mojo:232-238)."""
    slot[].scalars = [Float64(coef[d]), Float64(iterations), Float64(d)]
    slot[].blocks = List[CausalBlock]()
    slot[].blocks.append(CausalBlock(Int(coef.unsafe_ptr()), MEMBER_F32, 1, d))
    slot[].fitted = True


def _propensity_predict(slot: _SlotPtr, call: _CallPtr) raises:
    """predict (bindings/causal_ipw_door.mojo `causal_propensity_predict`)."""
    var who = String("LogisticRegressionPropensityModel")
    if not slot[].fitted:
        raise _not_fitted(who)
    var d = Int(slot[].scalars[CAUSAL_S_P_FEATURES])
    var x = call[].x
    if x.cols != d:
        raise Error("ValueError: " + who + ": X has " + String(x.cols) + " features, the model " + String(d))
    slot[].nested.refused(CAUSAL_R_CLIP)
    var intercept = slot[].params[CAUSAL_W_P_INTERCEPT] != 0.0
    var coef = List[Float32](length=d + 1, fill=0.0)
    unsafe_memcpy(dest=coef.unsafe_ptr(), src=F32P(unsafe_from_address=Int(slot[].blocks[CAUSAL_B_P_COEF].data.unsafe_ptr())),
                  count=d)
    coef[d] = Float32(slot[].scalars[CAUSAL_S_P_INTERCEPT])
    var held_x = List[Float32]()
    var xp = _x32(x, held_x)
    var n = x.rows
    var p = _f64_out(n)  # the scores written in the RESULT block itself (audit-misc: no copy per predict)
    _scores(call, xp, Int(coef.unsafe_ptr()), n, d, intercept, slot[].params[CAUSAL_W_P_CLIP],
            slot[].params[CAUSAL_W_P_CLIP + 1], p.address())
    _ = len(coef)
    _ = len(held_x)
    slot[].result = List[CausalBlock]()
    slot[].result.append(p^)


def causal_propensity_spec(state: Int) raises -> Tuple[LogitSpec, Float64, Float64]:
    """compute_propensity_score(p_model=<state>) (causal/fn_entry.mojo; audit-p3-f6a-RESULT.md E3A CONTRACT 2): the
    model's admitted fit arguments and member and its clip_bounds, refused in the door's words at the door's point
    (`logit_spec`, `logit_member`, then the scores' `clip_pair`). `state` is the member's state word."""
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(state))
    if slot[].kind != CAUSAL_KIND_PROPENSITY:
        raise Error("TypeError: compute_propensity_score: p_model must be None or a mojolearn "
            + "LogisticRegressionPropensityModel (got " + causal_kind_name(slot[].kind) + ")")
    slot[].nested.refused(CAUSAL_R_SPEC)
    slot[].nested.refused(CAUSAL_R_ADMIT)
    slot[].nested.refused(CAUSAL_R_CLIP)
    return (slot[].nested.logit.copy(), slot[].params[CAUSAL_W_P_CLIP], slot[].params[CAUSAL_W_P_CLIP + 1])


def causal_propensity_keep(state: Int, coef: List[Float32], iterations: Int, d: Int) raises:
    """The fit of compute_propensity_score written into the model's state (Python's in-place attributes,
    bindings/causal_ipw_door.mojo:235-238). `state` is the member's state word."""
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(state))
    _propensity_keep_fit(slot, coef, iterations, d)


# ---------------------------------------------------------------- IPWEstimator


def _ipw_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """fit / estimate_ate (bindings/causal_ipw_door.mojo `causal_ipw_fit`)."""
    var who = String("IPWEstimator")
    ref nested = slot[].nested
    var opts = _Options(call)
    var tails: List[Int] = [0, 3]
    opts.begin(tails)
    var ta = opts.array(0, 1, 2)
    var pa = opts.array(3, 4, 5)
    if not call[].y.given():
        raise Error("TypeError: IPWEstimator.fit() missing 1 required positional argument: 'y'")
    var held_y = List[Float64]()
    var y = _vec_view(call[].y, held_y, who, "y")
    var n = y.n
    if not ta.given:
        raise Error("TypeError: IPWEstimator.fit() missing 1 required positional argument: 'treatment'")
    var t = _keyword_vec(ta, who, "treatment")
    _treatment(t, n, who, "treatment")
    nested.refused(CAUSAL_R_ESTIMAND)
    nested.refused(CAUSAL_R_WEIGHTING)
    nested.refused(CAUSAL_R_ALPHA)
    nested.refused(CAUSAL_R_CLIP)
    nested.refused(CAUSAL_R_TRIM)
    nested.refused(CAUSAL_R_SPEC)
    ref w_ = slot[].params
    var estimand = Int(w_[CAUSAL_W_IPW_ESTIMAND])
    var weighting = Int(w_[CAUSAL_W_IPW_WEIGHTING])
    var alpha = w_[CAUSAL_W_IPW_ALPHA]
    var lo = w_[CAUSAL_W_IPW_CLIP]
    var hi = w_[CAUSAL_W_IPW_CLIP + 1]
    var rule = Int(w_[CAUSAL_W_IPW_TRIM])
    var lower = w_[CAUSAL_W_IPW_TRIM + 1]
    var upper = w_[CAUSAL_W_IPW_TRIM + 2]
    var given_p = pa.given
    var held_x = List[Float32]()
    var xp = 0
    var d = 0
    var pin = _Vec(0, 0)
    if given_p:
        pin = _keyword_vec(pa, who, "p")
        _vec_n(pin, n, who, "p")
    else:
        if not call[].x.given():
            raise Error("ValueError: IPWEstimator: X is required when p is not given")
        _x_rows(call[].x, n, who, "X", "outcomes")
        d = call[].x.cols
        xp = _x32(call[].x, held_x)
        nested.refused(CAUSAL_R_ADMIT)
    # RUN
    var e = List[Float64](length=n, fill=0.0)
    var mask = List[UInt8](length=n, fill=1)
    var iterations = 0
    var bounds: Tuple[Int, Float64, Float64] = (n, 0.0, 1.0)
    var fit = PropensityFit(List[Float32](), 0)
    if not given_p:
        fit = propensity_fit(F32P(unsafe_from_address=xp), t.ptr(), n, d, nested.logit)
        iterations = fit.iterations
    var res = IpwResult(inference(0.0, 0.0, 0.05), List[Float64](), 0.0, 0.0, 0, 0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if given_p:
            copy64(pin.ptr(), n, ptr64(e))
        else:
            propensity_predict(F32P(unsafe_from_address=xp), ptr32(fit.coef), n, d, nested.logit.intercept, lo, hi,
                               ptr64(e))
        clip_into(ptr64(e), n, lo, hi)
        if rule != TRIM_NONE:
            bounds = causal_trim_apply(rule, lower, upper, ptr64(e), n, U8P(unsafe_from_address=Int(mask.unsafe_ptr())))
        res = ipw(y.ptr(), t.ptr(), ptr64(e), U8P(unsafe_from_address=Int(mask.unsafe_ptr())), rule != TRIM_NONE, n,
                  estimand, weighting, alpha)
    else:
        var st = List[Float64](length=IS_COUNT, fill=0.0)
        var trim_sc = List[Int64](length=3, fill=Int64(0))
        var weights = List[Float64](length=n, fill=0.0)
        var w = Words(DOP_IPW)
        w.put(y.address)
        w.put(t.address)
        w.put(n)
        w.put(1 if given_p else 0)
        w.put(pin.address if given_p else 0)
        w.put(xp if not given_p else 0)
        w.put(Int(fit.coef.unsafe_ptr()) if not given_p else 0)
        w.put(d)
        w.put(1 if nested.logit.intercept else 0)
        w.put_word(lo)
        w.put_word(hi)
        w.put(rule)
        w.put_word(lower)
        w.put_word(upper)
        w.put(1 if estimand == EST_ATT else 0)
        w.put(weighting)
        w.put(Int(e.unsafe_ptr()))
        w.put(Int(weights.unsafe_ptr()))
        w.put(Int(mask.unsafe_ptr()))
        w.put(Int(st.unsafe_ptr()))
        w.put(Int(trim_sc.unsafe_ptr()))
        _run(call, w)
        if rule != TRIM_NONE:
            bounds = (Int(trim_sc[0]), bitcast[DType.float64](trim_sc[1]), bitcast[DType.float64](trim_sc[2]))
        res = IpwResult(inference(st[IS_TAU], st[IS_SE], alpha), weights^, st[IS_MU1], st[IS_MU0], Int(st[IS_M]),
                        Int(st[IS_M1]))
        _ = len(st)
        _ = len(trim_sc)
    _ = len(fit.coef)
    _ = len(held_x)
    _ = len(held_y)
    if res.kept_treated == 0 or res.kept_treated == res.kept:
        raise Error("ValueError: " + who + ": the trimming rule kept no " + ("treated" if res.kept_treated == 0
                    else "control") + " row")
    # PACK into the state (a refused fit kept the previous one)
    slot[].scalars = [res.effect.estimate, res.effect.stderr, res.effect.pvalue, res.mu1, res.mu0, Float64(res.kept),
                      Float64(iterations)]
    slot[].blocks = List[CausalBlock]()
    slot[].blocks.append(_f64_block(e))
    slot[].blocks.append(_f64_block(res.weights))
    slot[].blocks.append(CausalBlock(Int(mask.unsafe_ptr()), MEMBER_U8, 1, n))
    _ = len(mask)  # lane rt-seq: alive past CausalBlock's copy (the DRLearner fold fix's rule)
    var ci: List[Float64] = [res.effect.lower, res.effect.upper]
    slot[].blocks.append(_f64_block(ci))
    var tb: List[Float64] = [bounds[1], bounds[2]]
    slot[].blocks.append(_f64_block(tb))
    slot[].fitted = True
    if call[].fit_output != 0:
        # estimate_ate: (effect, lower, upper), as causalml's
        var out: List[Float64] = [res.effect.estimate, res.effect.lower, res.effect.upper]
        _result_scalars(slot, out)
    else:
        slot[].result = List[CausalBlock]()


def _ipw_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """conf_int(alpha) (the door's `causal_interval` over effect_ and stderr_)."""
    if query != CAUSAL_Q_1:
        raise Error("RuntimeError: unknown IPWEstimator read " + String(query))
    if not slot[].fitted:
        # scikit-learn's NotFittedError (a subclass of AttributeError), as every other method before fit; it was
        # the reference's "'IPWEstimator' object has no attribute 'effect_'"
        raise _not_fitted("IPWEstimator")
    var opts = _Options(call)
    var r = _interval(slot[].scalars[CAUSAL_S_IPW_EFFECT], slot[].scalars[CAUSAL_S_IPW_STDERR], opts.word_or(0, 0.05))
    var out: List[Float64] = [r.lower, r.upper]
    _result_scalars(slot, out)


# ---------------------------------------------------------------- DRLearner


def _dr_fit(slot: _SlotPtr, call: _CallPtr, final: Bool = True) raises:
    """fit (bindings/causal_dr_door.mojo `causal_dr_fit`). `final` False: the estimates alone, no final model."""
    var who = String("DRLearner")
    ref nested = slot[].nested
    var opts = _Options(call)
    var tails: List[Int] = [0, 3, 6]
    opts.begin(tails)
    var ta = opts.array(0, 1, 2)
    var wa = opts.array(3, 4, 5)
    var ga = opts.array(6, 7, 8)
    if opts.word(9) == Float64(CAUSAL_FORM_OTHER):
        raise Error("NotImplementedError: DRLearner: inference must be None, 'auto', 'statsmodels' (the normal-theory "
                    + "inference of the ATE and the ATT, always computed) or 'bootstrap'")
    if not call[].y.given():
        raise Error("TypeError: DRLearner.fit() missing 1 required positional argument: 'Y'")
    var held_y = List[Float64]()
    var y = _vec_view(call[].y, held_y, who, "Y")
    var n = y.n
    if not ta.given:
        raise Error("TypeError: DRLearner.fit() missing 1 required positional argument: 'T'")
    nested.refused(CAUSAL_R_CATEGORIES)
    var held_t = List[Float64]()
    var t = _coded(slot, _keyword_vec(ta, who, "T"), n, who, held_t)
    var has_x = call[].x.given()
    var has_w = wa.given
    if not has_x and not has_w:
        raise Error("ValueError: DRLearner: X or W is required (the nuisance models need covariates)")
    var held_x = List[Float32]()
    var xp = 0
    var dx = 0
    if has_x:
        dx = call[].x.cols
        _x_rows(call[].x, n, who, "X", "outcomes")
        xp = _x32(call[].x, held_x)
    var w32 = List[Float32]()
    var dw = 0
    if has_w:
        # W as the door's `mat32`: two-dimensional float32 rows, finite
        dw = wa.cols if wa.cols > 0 else 1
        if wa.count < 1 or wa.count % dw != 0:
            raise Error("ValueError: DRLearner: W must have at least one row and one column")
        var rows = wa.count // dw
        if rows != n:
            raise Error("ValueError: DRLearner: W has " + String(rows) + " rows for " + String(n) + " outcomes")
        _finite(wa.address, wa.count, who, "W")
        w32 = List[Float32](length=wa.count, fill=0.0)
        member_convert(wa.address, MEMBER_F64, dw, Int(w32.unsafe_ptr()), MEMBER_F32, rows, dw, False)
        if not host_all_finite_f32(ptr32(w32), wa.count):
            raise Error("ValueError: DRLearner: W must be finite in float32 (a value overflows float32)")
    nested.refused(CAUSAL_R_CV)
    var k = Int(slot[].params[CAUSAL_W_DR_CV])
    var n1 = count_treated(t.ptr(), n)
    var n0 = n - n1
    var small = n1 if n1 < n0 else n0
    if small - (small + k - 1) // k < 2:
        raise Error("ValueError: DRLearner: each arm needs at least two rows outside every fold (the smaller arm "
                    + "has " + String(small) + " rows for cv=" + String(k) + ")")
    nested.refused(CAUSAL_R_FINAL)
    nested.refused(CAUSAL_R_FEATURIZER)
    var staged = final and (nested.final != 0 or nested.featurizer != 0)  # (causal/final_model.mojo)
    if staged and not has_x:
        raise Error("ValueError: DRLearner: " + ("model_final" if nested.final != 0 else "featurizer") + " needs X, which the "
                    + "effect is a function of")
    nested.refused(CAUSAL_R_MC)
    nested.refused(CAUSAL_R_MINP)
    nested.refused(CAUSAL_R_SEED)
    nested.refused(CAUSAL_R_SPEC)
    nested.refused(CAUSAL_R_ADMIT)
    var mp = slot[].params[CAUSAL_W_DR_MINP]
    var seed = UInt64(seed_of_word(slot[].params[CAUSAL_W_DR_SEED]))  # exact bits (core/seed_u64.mojo)
    var dn = dx + dw
    # the nuisance covariates: [X, W], X or W (an address chosen once, never a pointer ternary: AGENTS.md part 6)
    var both = List[Float32](length=n * dn if (has_x and has_w) else 0, fill=0.0)
    var xn_addr = Int(w32.unsafe_ptr())
    if has_x and has_w:
        hstack_f32(F32P(unsafe_from_address=xp), dx, ptr32(w32), dw, n, ptr32(both))
        xn_addr = Int(both.unsafe_ptr())
    elif has_x:
        xn_addr = xp
    var xn = F32P(unsafe_from_address=xn_addr)
    # SAMPLE WEIGHTS (causal/dr.mojo): the rows' float32 weights for the member fits, and scaled to sum to n for the
    # estimates, both once a fit; an unweighted fit has neither
    var weights_at = 0  # float32, as given
    var given = List[Float64]()
    var scaled = List[Float64]()
    if call[].weights.given():
        if call[].weights.rows * max(call[].weights.cols, 1) != n:
            raise Error("ValueError: DRLearner: sample_weight has " + String(call[].weights.rows) + " rows for "
                        + String(n) + " outcomes")
        weights_at = call[].weights.data
        given = List[Float64](length=n, fill=0.0)
        member_convert(weights_at, MEMBER_F32, 1, Int(given.unsafe_ptr()), MEMBER_F64, n, 1, False)
        _finite(Int(given.unsafe_ptr()), n, who, "sample_weight")
        var total = fixed_sum(ptr64(given), n)
        if not (total > 0.0):
            raise Error("ValueError: DRLearner: the sample weights must have a positive sum")
        scaled = List[Float64](length=n, fill=0.0)
        scale64(ptr64(given), Float64(n) / total, n, ptr64(scaled))
    var given_at = Int(given.unsafe_ptr()) if weights_at != 0 else 0
    var scaled_at = Int(scaled.unsafe_ptr()) if weights_at != 0 else 0
    # RUN: the folds and the 3 k member fits of each iteration on this column, the estimate, the final model's member fit
    var res = DrResult(n)
    var folds: List[Int]
    var iterations = Int(slot[].params[CAUSAL_W_DR_ITERATIONS])
    var median = slot[].params[CAUSAL_W_DR_MEDIAN] != 0.0
    if ga.given:
        # GROUPS (econml's _OrthoLearner): scikit-learn's StratifiedGroupKFold, no group on both sides of a split
        var g = _keyword_vec(ga, who, "groups")
        if g.n != n:
            raise Error("ValueError: DRLearner: groups has " + String(g.n) + " rows for " + String(n) + " outcomes")
        folds = crossfit_group_folds(t.ptr(), g.ptr(), n, k, seed)
        for r in range(1, iterations):  # driver-loop: over the further iterations' folds (each split over the host's cores)
            folds.extend(crossfit_group_folds(t.ptr(), g.ptr(), n, k, iteration_seed(seed, r)))
        for f in range(k * iterations):  # driver-loop: over the folds (each count split over the host's cores)
            for arm in range(2):  # small-loop(the two arms)
                if len(rows_matching(folds, t.ptr(), n, f % k, False, arm, f // k * n)) < 2:
                    raise Error("ValueError: DRLearner: each arm needs at least two rows outside every fold (a split of "
                                + "these groups leaves fewer; give a smaller cv)")
    else:
        folds = crossfit_folds(t.ptr(), n, k, seed)
        for r in range(1, iterations):  # driver-loop: over the further iterations' folds (each split over the host's cores)
            folds.extend(crossfit_folds(t.ptr(), n, k, iteration_seed(seed, r)))
    var coefs = dr_nuisance_fits(xn, dn, y.ptr(), t.ptr(), n, folds, k, nested.logit, nested.regs[CAUSAL_REG_MODEL0],
                                 given_at, iterations)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        dr_post(xn, dn, y.ptr(), t.ptr(), n, folds, k, coefs, nested.logit.intercept, mp, res, scaled_at, iterations, median)
    else:
        var fw = to_i64(folds)
        var st = List[Float64](length=DRS_COUNT, fill=0.0)
        var rq = Words(DOP_DR)
        rq.put(xn_addr)
        rq.put(dn)
        rq.put(y.address)
        rq.put(t.address)
        rq.put(n)
        rq.put(Int(fw.unsafe_ptr()))
        rq.put(k)
        rq.put(Int(coefs.unsafe_ptr()))
        rq.put(1 if nested.logit.intercept else 0)
        rq.put_word(mp)
        rq.put_word(1.0 - mp)
        rq.put(Int(res.e.unsafe_ptr()))
        rq.put(Int(res.mu0.unsafe_ptr()))
        rq.put(Int(res.mu1.unsafe_ptr()))
        rq.put(Int(res.phi.unsafe_ptr()))
        rq.put(Int(st.unsafe_ptr()))
        rq.put(scaled_at)
        rq.put(iterations)
        rq.put(1 if median else 0)
        _run(call, rq)
        res.stats = st^
        _ = len(fw)
    # THE FINAL STAGE: the least squares of the pseudo-outcome on X, or (`staged`) the learner's own final model and featurizer
    # on a copy of X the state keeps
    var rows = CausalBlock()
    var kept_weights = CausalBlock()
    var made = FinalFit()
    var columns = dx if final else 0
    dr_finish(res, n, 0.05, f32_at(xp), 0 if staged else columns, nested.regs[CAUSAL_REG_FINAL], weights_at)
    if staged:
        rows = CausalBlock(xp, MEMBER_F32, n, dx)
        kept_weights = CausalBlock(weights_at, MEMBER_F32, 1, n if weights_at != 0 else 0)
        try:
            _final_stage(nested, rows.address(), n, dx, ptr64(res.phi), kept_weights.address() if weights_at != 0 else 0, made,
                         res.final)
        except error:
            made.free(nested.final, nested.featurizer)
            raise error^
        columns = made.columns
    _ = len(held_t)
    _ = len(given)
    _ = len(scaled)
    _ = len(coefs)
    _ = len(both)
    _ = len(w32)
    _ = len(held_x)
    _ = len(held_y)
    # PACK into the state
    var intercept = res.ate.estimate
    if dx > 0:
        intercept = Float64(res.final[columns]) if len(res.final) > 0 else nan_word()
    slot[].scalars = [res.ate.estimate, res.ate.stderr, res.ate.pvalue, res.att.estimate, res.att.stderr,
                      res.att.pvalue, intercept, Float64(dx), Float64(columns)]
    slot[].final.free(nested.final, nested.featurizer)  # the previous fit's, before the rows it may borrow
    swap(slot[].final, made)
    slot[].blocks = List[CausalBlock]()
    slot[].blocks.append(_f64_block(res.e))
    slot[].blocks.append(_f64_block(res.mu0))
    slot[].blocks.append(_f64_block(res.mu1))
    slot[].blocks.append(_f64_block(res.phi))
    var fold_words = to_i64(folds)
    slot[].blocks.append(CausalBlock(Int(fold_words.unsafe_ptr()), MEMBER_I64, 1, n))
    slot[].blocks.append(CausalBlock(Int(res.final.unsafe_ptr()), MEMBER_F32, 1, max(len(res.final) - 1, 0)))
    slot[].blocks.append(rows^)
    slot[].blocks.append(kept_weights^)
    # lane rt-seq: the lists copied by address above named again AFTER their copies (AGENTS.md part 6: a local is freed
    # at its last named use, here the `unsafe_ptr()` argument, before CausalBlock's copy read it: smoke cfcc7709c5
    # causal "DRLearner: fold 1.8114e+13")
    _ = len(fold_words)
    _ = len(res.final)
    slot[].fitted = True
    slot[].result = List[CausalBlock]()


def _effect_rows_call(call: _CallPtr, ef_kind: Int, xp: Int, d: Int, n: Int, coef: Int, want_mean: Bool,
                      eff: Int, dr: Bool, meta_kind: Int) raises -> Float64:
    """The effect of each row (and their mean) into the n float64 words at `eff` (the RESULT block's own bytes:
    audit-misc, was a list then copied into the block per call): the host bodies (DRLearner `effect_rows`, the
    learners' `meta_effect`) or DOP_EFFECT (EF_LINEAR 3 for DRLearner; the meta kinds' own codes)."""
    var mean = Float64(0.0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if dr:
            effect_rows(F32P(unsafe_from_address=xp), F32P(unsafe_from_address=coef), n, d,
                        F64P(unsafe_from_address=eff))
        elif meta_kind == META_X_LESS:
            meta_effect_less(f32_at(coef), f32_at(xp), d, n, f64_at(eff))
        else:
            meta_effect(meta_kind, F32P(unsafe_from_address=coef), F32P(unsafe_from_address=xp), d, n,
                        F64P(unsafe_from_address=eff))
        if want_mean:
            mean = mean_of(F64P(unsafe_from_address=eff), n)
    else:
        var mw = List[Float64](length=1, fill=0.0)
        var rq = Words(DOP_EFFECT)
        rq.put(ef_kind)
        rq.put(xp)
        rq.put(d)
        rq.put(n)
        rq.put(coef)
        rq.put(1 if want_mean else 0)
        rq.put(eff)
        rq.put(Int(mw.unsafe_ptr()))
        _run(call, rq)
        mean = mw[0]
    return mean


@always_inline
def _times(turn: Int, value: Float64) -> Float64:
    """`value` for the contrast `_t01` answered: itself, 0 or its opposite."""
    if turn == 0:
        return 0.0
    return value if turn > 0 else -value


def _model_effects(call: _CallPtr, given: Bool, turn: Int, ef: Int, xp: Int, d: Int, n: Int, at: Int, want_mean: Bool, eff: Int,
                   dr: Bool, mk: Int) raises -> Float64:
    """The effects of the n rows by one fitted model of an interval: `given`, the predictions at `at`; else the model whose words
    lie there."""
    if given:
        return _given_effects(call, at, n, turn, want_mean, eff)
    return _effect_rows_call(call, ef, xp, d, n, at, want_mean, eff, dr, mk)


def _given_effects(call: _CallPtr, at: Int, n: Int, turn: Int, want_mean: Bool, eff: Int) raises -> Float64:
    """`_effect_rows_call` of a nested final model's own n float32 predictions at `at`, or their opposites: widened (and
    averaged) on the call's column, DOP_EFFECT's EF_GIVEN 4 and EF_GIVEN_LESS 5."""
    var mean = Float64(0.0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        member_convert(at, MEMBER_F32, 1, eff, MEMBER_F64, n, 1, False)
        if turn < 0:
            scale64(f64_at(eff), -1.0, n, f64_at(eff))
        if want_mean:
            mean = mean_of(f64_at(eff), n)
    else:
        mean = _effect_rows_call(call, 4 if turn > 0 else 5, 0, 0, n, at, want_mean, eff, True, 0)
    return mean


def _dr_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """effect, ate (bindings/causal_dr_door.mojo `causal_dr_effect`), ate_interval and att_interval (the door's
    `causal_interval` over ate_ / att_ and their errors)."""
    var who = String("DRLearner")
    var opts = _Options(call)
    if query == CAUSAL_Q_4:
        _effect_interval(slot, call, opts.word_or(2, 0.05), False, _t01(slot, opts, who), _Contrast(slot, opts, who, False))
        return
    if query == CAUSAL_Q_2 or query == CAUSAL_Q_3:
        var est = CAUSAL_S_DR_ATE if query == CAUSAL_Q_2 else CAUSAL_S_DR_ATT
        if not slot[].fitted:
            raise _not_fitted(who)  # NotFittedError, a subclass of AttributeError (was "no attribute 'ate_'")
        # ate_interval: T0, T1 at option words 0 and 1, alpha at 2; att_interval: alpha at 0
        var alpha = opts.word_or(2 if query == CAUSAL_Q_2 else 0, 0.05)
        var booted = slot[].scalars[CAUSAL_S_DR_BOOT] != 0.0
        var of_x = booted and query == CAUSAL_Q_2 and call[].x.given()
        var turn = 1
        if query == CAUSAL_Q_2 and (of_x or slot[].params[CAUSAL_W_DR_CATEGORIES] != 0.0):
            turn = _t01(slot, opts, who)
        if of_x:
            _effect_interval(slot, call, alpha, True, turn, _Contrast(slot, opts, who, False))
            return
        if booted:
            _boot_column(slot, 0 if query == CAUSAL_Q_2 else 1, slot[].scalars[est], alpha, turn)
            return
        var r = _interval(_times(turn, slot[].scalars[est]), slot[].scalars[est + 1], alpha)
        var out: List[Float64] = [r.lower, r.upper]
        if turn == 0:  # (a treatment against itself)
            out = [0.0, 0.0]
        _result_scalars(slot, out)
        return
    if query != CAUSAL_Q_PLAIN and query != CAUSAL_Q_1:
        raise Error("RuntimeError: unknown DRLearner read " + String(query))
    var turn = _t01(slot, opts, who)
    var want_mean = query == CAUSAL_Q_1
    if not slot[].fitted:
        raise _not_fitted(who)  # NotFittedError, a subclass of AttributeError (was "no attribute 'coef_'")
    var intercept = slot[].scalars[CAUSAL_S_DR_INTERCEPT]
    var d = Int(slot[].scalars[CAUSAL_S_DR_FEATURES])
    if d == 0:
        if call[].x.given():
            raise Error("ValueError: DRLearner: the learner was fitted without X; call effect() without X")
        var one: List[Float64] = [_times(turn, intercept)]
        _result_scalars(slot, one)
        return
    if not call[].x.given():
        if want_mean:
            var ate: List[Float64] = [_times(turn, slot[].scalars[CAUSAL_S_DR_ATE])]
            _result_scalars(slot, ate)
            return
        raise Error("ValueError: DRLearner: X is required (the learner was fitted with X)")
    if call[].x.cols != d:
        raise Error("ValueError: DRLearner: X has " + String(call[].x.cols) + " features, the learner " + String(d))
    var held_x = List[Float32]()
    var xp = _x32(call[].x, held_x)
    var n = call[].x.rows
    var eff = _f64_out(n)  # the effects written in the RESULT block itself (audit-misc: no copy per call)
    var mean = Float64(0.0)
    if turn != 0:  # (a treatment against itself has the effect 0, as the block is made)
        var featured = List[Float32]()
        var columns = d
        if slot[].final.featurizer != 0:
            featured = final_features(slot[].nested.featurizer, slot[].final.featurizer, xp, n, d, columns)
            xp = Int(ptr32(featured))
        if slot[].final.model != 0:
            var answer = final_effects(slot[].nested.final, slot[].final.model, xp, n, columns)
            mean = _given_effects(call, Int(ptr32(answer)), n, turn, want_mean, eff.address())
            _ = len(answer)
        else:
            var coef = List[Float32](length=columns + 1, fill=0.0)
            unsafe_memcpy(dest=coef.unsafe_ptr(), src=f32_at(slot[].blocks[CAUSAL_B_DR_COEF].address()), count=columns)
            coef[columns] = Float32(intercept)
            if turn < 0:
                _turned(ptr32(coef), 1, columns + 1, META_S)
            mean = _effect_rows_call(call, 3, xp, columns, n, Int(coef.unsafe_ptr()), want_mean, eff.address(), True, 0)
            _ = len(coef)
        _ = len(featured)
    _ = len(held_x)
    if want_mean:
        var m: List[Float64] = [mean]
        _result_scalars(slot, m)
        return
    slot[].result = List[CausalBlock]()
    slot[].result.append(eff^)


# ---------------------------------------------------------------- NearestNeighborMatch


def _match_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """match (1), estimate_att (2) (bindings/causal_match_door.mojo `causal_match`) and att_interval (3)."""
    var who = String("NearestNeighborMatch")
    var opts = _Options(call)
    if query == CAUSAL_Q_3:
        if not slot[].fitted or slot[].blocks[CAUSAL_B_M_ATT].rows == 0:
            raise _no_attribute(who, "att_")
        var a = F64P(unsafe_from_address=Int(slot[].blocks[CAUSAL_B_M_ATT].data.unsafe_ptr()))
        var r = _interval(a[unsafe_offset=0], a[unsafe_offset=1], opts.word_or(0, 0.05))
        var out: List[Float64] = [r.lower, r.upper]
        _result_scalars(slot, out)
        return
    if query != CAUSAL_Q_1 and query != CAUSAL_Q_2:
        raise Error("RuntimeError: unknown NearestNeighborMatch read " + String(query))
    var want_effect = query == CAUSAL_Q_2
    ref nested = slot[].nested
    var tails: List[Int] = [0]
    opts.begin(tails)
    var ta = opts.array(0, 1, 2)
    if not call[].x.given():
        raise Error("TypeError: NearestNeighborMatch.match() missing 1 required positional argument: 'score'")
    var held_s = List[Float64]()
    var score = _vec_view(call[].x, held_s, who, "score")
    var n = score.n
    if not ta.given:
        raise Error("TypeError: NearestNeighborMatch.match() missing 1 required positional argument: 'treatment'")
    var t = _keyword_vec(ta, who, "treatment")
    _treatment(t, n, who, "treatment")
    var has_y = call[].y.given()
    var held_y = List[Float64]()
    var y = _Vec(0, 0)
    if has_y:
        y = _vec_view(call[].y, held_y, who, "y")
        _vec_n(y, n, who, "y")
    nested.refused(CAUSAL_R_CALIPER)
    nested.refused(CAUSAL_R_RATIO)
    nested.refused(CAUSAL_R_SEED)
    nested.refused(CAUSAL_R_JOBS)
    ref w_ = slot[].params
    var has_caliper = w_[CAUSAL_W_M_HAS_CALIPER] != 0.0
    var caliper = w_[CAUSAL_W_M_CALIPER]
    var replace = w_[CAUSAL_W_M_REPLACE] != 0.0
    var ratio = Int(w_[CAUSAL_W_M_RATIO])
    var shuffle = w_[CAUSAL_W_M_SHUFFLE] != 0.0
    var seed = UInt64(seed_of_word(w_[CAUSAL_W_M_SEED]))  # exact bits (core/seed_u64.mojo)
    # RUN
    var res = MatchResult()
    var tw = List[Int64]()
    var cw = List[Int64]()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        res = nn_match(score.ptr(), t.ptr(), n, caliper, has_caliper, replace, ratio, shuffle, seed, y.ptr(), has_y,
                       0.05)
        tw = to_i64(res.treated)
        cw = to_i64(res.control)
    else:
        var n1 = count_treated(t.ptr(), n)
        tw = List[Int64](length=max(n1 * ratio, 1), fill=Int64(0))
        cw = List[Int64](length=max(n1 * ratio, 1), fill=Int64(0))
        var sc = List[Int64](length=6, fill=Int64(0))  # pairs, matched, caliper word, ATT word, error word, pad
        var w = Words(DOP_MATCH)
        w.put(score.address)
        w.put(t.address)
        w.put(n)
        w.put(n1)
        w.put(1 if has_caliper else 0)
        w.put_word(caliper)
        w.put(1 if replace else 0)
        w.put(ratio)
        w.put(1 if shuffle else 0)
        w.put(Int(seed))
        w.put(y.address if has_y else 0)
        w.put(Int(tw.unsafe_ptr()))
        w.put(Int(cw.unsafe_ptr()))
        w.put(Int(sc.unsafe_ptr()))
        _run(call, w)
        var pairs = Int(sc[0])
        tw.resize(pairs, Int64(0))
        cw.resize(pairs, Int64(0))
        res.n_matched = Int(sc[1])
        res.caliper = bitcast[DType.float64](sc[2])
        if has_y:
            # the normal interval and p-value of (ATT, error), as the door formats the finished device words
            res.att = inference(bitcast[DType.float64](sc[3]), bitcast[DType.float64](sc[4]), 0.05)
        _ = len(sc)
    _ = len(held_s)
    _ = len(held_y)
    # PACK: the pairs and, with an outcome, the effect on the treated (a call without y keeps the previous att_)
    var m = len(tw)
    var att_block = CausalBlock()
    if has_y:
        var a: List[Float64] = [res.att.estimate, res.att.stderr, res.att.pvalue]
        att_block = _f64_block(a)
    elif slot[].fitted and len(slot[].blocks) > CAUSAL_B_M_ATT:
        # the previous att_ moved out of the blocks replaced below (care-trees-stats: it was copied, and copied even
        # when this call's outcome replaced it)
        swap(att_block, slot[].blocks[CAUSAL_B_M_ATT])
    slot[].scalars = [Float64(res.n_matched), res.caliper]
    slot[].blocks = List[CausalBlock]()
    slot[].blocks.append(CausalBlock(Int(tw.unsafe_ptr()), MEMBER_I64, 1, m))
    slot[].blocks.append(CausalBlock(Int(cw.unsafe_ptr()), MEMBER_I64, 1, m))
    _ = len(tw)  # lane rt-seq: alive past the copies on the estimate_att path too (it returns before the result's)
    _ = len(cw)
    slot[].blocks.append(att_block^)
    slot[].fitted = True
    slot[].result = List[CausalBlock]()
    if want_effect:
        if not has_y:
            raise Error("ValueError: NearestNeighborMatch: estimate_att needs the outcome y")
        var out: List[Float64] = [res.att.estimate, res.att.stderr]
        _result_scalars(slot, out)
        return
    slot[].result.append(CausalBlock(Int(tw.unsafe_ptr()), MEMBER_I64, 1, m))
    slot[].result.append(CausalBlock(Int(cw.unsafe_ptr()), MEMBER_I64, 1, m))
    _ = len(tw)  # lane rt-seq: alive past the result's copies
    _ = len(cw)


# ---------------------------------------------------------------- the meta-learners


def _meta_kind(kind: Int) -> Int:
    if kind == CAUSAL_KIND_S:
        return META_S
    if kind == CAUSAL_KIND_T:
        return META_T
    return META_X


def _pair_fit(call: _CallPtr, nested: CausalNested, mk: Int, xp: F32P, d: Int, y: F64P, t: F64P, n: Int, arm: Int, cfp: F32P,
              control_fitted: Bool) raises:
    """THE RUN of a learner on two arms (`t` 0 and 1), treatment `arm`'s estimators, into its meta_rows x meta_width words:
    the member fits on this column; the X-learner's imputed effects on the same column."""
    meta_fit_stage1(mk, xp, d, y, t, n, nested.regs[CAUSAL_REG_MODEL0], nested.regs[causal_reg_of(arm, False)], nested.logit,
                    cfp, control_fitted)
    if mk == META_X:
        var imputed = List[Float64](length=n, fill=0.0)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            meta_impute(xp, d, y, t, n, cfp, ptr64(imputed))
        else:
            var w = Words(DOP_X_IMPUTE)
            w.put(Int(xp))
            w.put(d)
            w.put(n)
            w.put(Int(cfp))
            w.put(Int(cfp.unsafe_offset(d + 1)))
            w.put(Int(y))
            w.put(Int(t))
            w.put(Int(ptr64(imputed)))
            _run(call, w)
        meta_fit_stage2(xp, d, t, n, ptr64(imputed), nested.regs[CAUSAL_REG_CATE0], nested.regs[causal_reg_of(arm, True)], cfp)
        _ = len(imputed)


def _arms_fit(call: _CallPtr, nested: CausalNested, mk: Int, xp: F32P, d: Int, y: F64P, codes: F64P, n: Int, arms: Int,
              cfp: F32P, who: String) raises:
    """THE RUN on more than two arms (causal/meta.mojo THE ARMS) into the learner's `arms_words`."""
    var rows = List[List[Int]]()
    for a in range(arms):  # small-loop(the arms)
        rows.append(rows_where(codes, n, Float64(a)))
        if len(rows[a]) < 2:
            raise Error("ValueError: " + who + ": each arm needs at least two rows")
    if mk != META_X:
        var specs = List[LinearSpec]()
        for a in range(arms):  # small-loop(the arms' models)
            specs.append(nested.regs[causal_reg_of(a if mk == META_T else 0, False)].copy())
        meta_fit_arms(mk, xp, d, y, codes, n, arms, specs, cfp)
        return
    var table = 5 * (d + 1)
    var words = StepWords[DType.float32](cfp)
    for j in range(1, arms):  # driver-loop: over the treatments' learners (each one's fits split over the host's cores)
        var both = rows[0].copy()
        both.extend(rows[j].copy())
        var m = len(both)
        var x = List[Float32](length=m * d, fill=0.0)
        gather_rows_f32(xp, d, both, ptr32(x))
        var outcome = List[Float64](length=m, fill=0.0)
        gather_f64(y, both, ptr64(outcome))
        var t = List[Float64](length=len(rows[0]), fill=0.0)  # the control's rows, then the treatment's
        t.extend(List[Float64](length=len(rows[j]), fill=1.0))
        if j > 1:  # the control's outcome model is every treatment's
            for w in range(d + 1):  # small-loop(a model's words)
                words.store((j - 1) * table + w, words.load(w))
        _pair_fit(call, nested, mk, ptr32(x), d, ptr64(outcome), ptr64(t), m, j, cfp.unsafe_offset((j - 1) * table), j > 1)
        _ = len(x)
        _ = len(outcome)
        _ = len(t)


def _meta_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """fit (bindings/causal_uplift_door.mojo `causal_meta_fit`)."""
    var who = causal_kind_name(slot[].kind)
    var mk = _meta_kind(slot[].kind)
    ref nested = slot[].nested
    nested.refused(CAUSAL_R_CATEGORIES)
    nested.refused(CAUSAL_R_MISSING)
    var opts = _Options(call)
    var tails: List[Int] = [0]
    opts.begin(tails)
    var ta = opts.array(0, 1, 2)
    if opts.word(3) != 0.0 and opts.word(3) != Float64(CAUSAL_FORM_BOOTSTRAP):
        raise Error("NotImplementedError: " + who + ": inference must be None or 'bootstrap'")
    if not call[].y.given():
        raise Error("TypeError: " + who + ".fit() missing 1 required positional argument: 'Y'")
    var held_y = List[Float64]()
    var y = _vec_view(call[].y, held_y, who, "Y")
    var n = y.n
    if not ta.given:
        raise Error("TypeError: " + who + ".fit() missing 1 required positional argument: 'T'")
    var held_t = List[Float64]()
    var t = _coded(slot, _keyword_vec(ta, who, "T"), n, who, held_t)
    if not call[].x.given():
        raise Error("ValueError: " + who + ": X is required")
    _x_rows(call[].x, n, who, "X", "outcomes")
    var d = call[].x.cols
    var arms = _arms(slot)
    if arms == 2:
        var n1 = count_treated(t.ptr(), n)
        if n1 < 2 or n - n1 < 2:
            raise Error("ValueError: " + who + ": each arm needs at least two rows")
    nested.refused(CAUSAL_R_SPEC)
    nested.refused(CAUSAL_R_ADMIT)
    var held_x = List[Float32]()
    var xp = F32P(unsafe_from_address=_x32(call[].x, held_x))
    # RUN
    var words = arms_words(mk, d, arms)
    var width = words if mk == META_S else d + 1
    var coefs = List[Float32](length=words, fill=0.0)
    if arms == 2:
        _pair_fit(call, nested, mk, xp, d, y.ptr(), t.ptr(), n, 1, ptr32(coefs), False)
    else:
        _arms_fit(call, nested, mk, xp, d, y.ptr(), t.ptr(), n, arms, ptr32(coefs), who)
    _ = len(held_t)
    _ = len(held_x)
    _ = len(held_y)
    # PACK
    slot[].scalars = [Float64(d)]
    slot[].blocks = List[CausalBlock]()
    slot[].blocks.append(CausalBlock(Int(coefs.unsafe_ptr()), MEMBER_F32, words // width, width))
    # lane rt-seq: alive past CausalBlock's copy (freed at the argument, its last use: smoke cfcc7709c5 causal "SLearner
    # effect 4.34669e-41", "TLearner effect nan" read the coefficients from a freed block)
    _ = len(coefs)
    slot[].fitted = True
    slot[].result = List[CausalBlock]()


def _meta_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """effect (plain), ate (1), predict (2) (bindings/causal_uplift_door.mojo `causal_meta_effect`)."""
    var who = causal_kind_name(slot[].kind)
    var mk = _meta_kind(slot[].kind)
    if query < CAUSAL_Q_PLAIN or query > CAUSAL_Q_4:
        raise Error("RuntimeError: unknown " + who + " read " + String(query))
    if not slot[].fitted:
        raise _not_fitted(who)
    var opts = _Options(call)
    # predict is the effect of the second category over the first (T0 = 0, T1 = 1)
    var asked = query != CAUSAL_Q_2
    var contrast = _Contrast(slot, opts, who, asked)
    var turn = contrast.turn()
    if asked and not contrast.several:
        turn = _t01(slot, opts, who)
    if query == CAUSAL_Q_3 or query == CAUSAL_Q_4:
        _effect_interval(slot, call, opts.word_or(2, 0.05), query == CAUSAL_Q_4, turn, contrast)
        return
    var want_mean = query == CAUSAL_Q_1
    var d = Int(slot[].scalars[CAUSAL_S_META_FEATURES])
    if not call[].x.given():
        raise Error("ValueError: " + who + ": X is required")
    if call[].x.cols != d:
        raise Error("ValueError: " + who + ": X has " + String(call[].x.cols) + " features, the learner " + String(d))
    var held_x = List[Float32]()
    var xp = _x32(call[].x, held_x)
    var n = call[].x.rows
    var eff = _f64_out(n)  # the effects written in the RESULT block itself (audit-misc: no copy per call)
    var cp = Int(slot[].blocks[CAUSAL_B_META_COEF].data.unsafe_ptr())
    var opposite = CausalBlock()
    if turn < 0:
        opposite = slot[].blocks[CAUSAL_B_META_COEF].copy()
        cp = opposite.address()
        _turned(f32_at(cp), 1, opposite.rows * opposite.cols, mk)
    var ek = mk
    var pair = List[Float32]()
    if contrast.several and turn != 0:
        ek = contrast_kind(mk, contrast.control, contrast.treated)
        pair = List[Float32](length=meta_rows(ek) * meta_width(ek, d), fill=0.0)
        contrast_words(f32_at(cp), mk, d, _arms(slot), contrast.control, contrast.treated, ptr32(pair))
        cp = Int(ptr32(pair))
    var mean = Float64(0.0)
    if turn != 0:  # (a treatment against itself has the effect 0, as the block is made)
        mean = _effect_rows_call(call, ek, xp, d, n, cp, want_mean, eff.address(), False, ek)
    _ = len(opposite.data)
    _ = len(pair)
    _ = len(held_x)
    if want_mean:
        var m: List[Float64] = [mean]
        _result_scalars(slot, m)
        return
    slot[].result = List[CausalBlock]()
    slot[].result.append(eff^)


# ---------------------------------------------------------------- inference='bootstrap' (causal/bootstrap.mojo)


def _boot_fit(slot: _SlotPtr, call: _CallPtr, at: Int) raises:
    """The replicates of a fit just made: option word `at` is inference's form, at + 1 n_bootstrap_samples, at + 2 the
    type. Each replicate is this file's own `_dr_fit` / `_meta_fit` on THE RESAMPLE's rows, in a state of its own whose
    fitted words are read and dropped. A fit without them keeps an empty array (one compare)."""
    var opts = _Options(call)
    var dr = slot[].kind == CAUSAL_KIND_DR
    if opts.word(at) != Float64(CAUSAL_FORM_BOOTSTRAP):
        slot[].scalars.append(0.0)
        for _ in range(3 if dr else 1):  # small-loop(DRLearner's three arrays of the replicates)
            slot[].blocks.append(CausalBlock())
        return
    slot[].fitted = False  # until its replicates are fitted too
    var who = causal_kind_name(slot[].kind)
    # (a DRLearner's own final model and featurizer: the replicates' are fitted when an interval of effect(X) is asked,
    # `_final_intervals`, from the pseudo-outcomes kept here)
    var staged = dr and (slot[].final.model != 0 or slot[].final.featurizer != 0)
    var count = Int(opts.word(at + 1))
    if count < 1:
        raise Error("ValueError: " + who + ": n_bootstrap_samples must be at least 1, got " + String(count))
    var tails: List[Int] = [0]
    if dr:
        tails = [0, 3, 6]
    opts.begin(tails)
    var ta = opts.array(0, 1, 2)
    var wa = _Array(False, 0, 0, 0)
    var ga = _Array(False, 0, 0, 0)
    if dr:
        wa = opts.array(3, 4, 5)
        ga = opts.array(6, 7, 8)
    var held_y = List[Float64]()
    var y = _vec_view(call[].y, held_y, who, "Y")
    var n = y.n
    var d = call[].x.cols if call[].x.given() else 0
    var held_x = List[Float32]()
    var xp = _x32(call[].x, held_x) if d > 0 else 0
    var seed = UInt64(seed_of_word(slot[].params[CAUSAL_W_DR_SEED])) if dr else UInt64(0)
    var held_t = List[Float64]()
    var t = _coded(slot, _keyword_vec(ta, who, "T"), n, who, held_t)
    var model = 0 if staged else d  # the coefficients a DRLearner's replicate keeps
    var width = 3 + model if dr else slot[].blocks[CAUSAL_B_META_COEF].rows * slot[].blocks[CAUSAL_B_META_COEF].cols
    var outcomes = CausalBlock()
    if staged:
        outcomes.dtype = MEMBER_F32
        outcomes.data = List[UInt8](length=4 * count * n, fill=UInt8(0))
        outcomes.rows = count
        outcomes.cols = n
    var outcomes_at = outcomes.address()
    var reps = CausalBlock()
    reps.data = List[UInt8](length=8 * count * width, fill=UInt8(0))
    reps.rows = count
    reps.cols = width
    var kept = StepFloat64s(f64_at(reps.address()))
    var kept_at = reps.address()
    var failures = List[String](length=count, fill=String(""))
    var fail = failures.unsafe_ptr()
    var words = opts.words
    var total = opts.count
    var weights_at = call[].weights.data if call[].weights.given() else 0
    var arms = _arms(slot)

    def replicate(r: Int) {imm slot, imm call, imm at, imm dr, imm t, imm wa, imm ga, imm y, imm n, imm d, imm xp, imm seed,
                           imm width, imm kept, imm kept_at, imm fail, imm words, imm total, imm weights_at, imm staged, imm model,
                           imm outcomes_at, imm arms}:
        try:
            var rows = boot_rows(t.ptr(), n, seed, r, arms)
            var x = List[Float32](length=n * d, fill=0.0)
            if d > 0:
                gather_rows_f32(f32_at(xp), d, rows, ptr32(x))
            var outcome = List[Float64](length=n, fill=0.0)
            gather_f64(y.ptr(), rows, ptr64(outcome))
            var weights = List[Float32](length=n if weights_at != 0 else 0, fill=0.0)
            if weights_at != 0:
                gather_rows_f32(f32_at(weights_at), 1, rows, ptr32(weights))
            # the call's option words with no inference, W's and the groups' rows drawn (T's words are the fit's own)
            var given = List[Float64](length=total, fill=0.0)
            copy64(f64_at(words), total, ptr64(given))
            given[at] = 0.0
            var own = Int(ptr64(given))
            if wa.given:
                gather_rows_f64(f64_at(wa.address), wa.count // n, rows, f64_at(own + wa.address - words))
            if ga.given:
                gather_f64(f64_at(ga.address), rows, f64_at(own + ga.address - words))
            var made = CausalSlot()
            made.kind = slot[].kind
            made.params = slot[].params.copy()
            made.nested = slot[].nested.copy()
            var again = MemberCall(call[].route)
            if d > 0:
                again.x = MemberMatrix(Int(ptr32(x)), n, d)
            again.y = MemberMatrix(Int(ptr64(outcome)), n, 1, MEMBER_F64)
            if weights_at != 0:
                again.weights = MemberMatrix(Int(ptr32(weights)), n, 1)
            again.params = own
            again.param_count = total
            again.flags = MEMBER_FIT_OPTIONS
            var sp = _SlotPtr(unsafe_from_address=Int(MutPointer(to=made)))
            var cp = _CallPtr(unsafe_from_address=Int(MutPointer(to=again)))
            var into = kept_at + 8 * r * width
            if dr:
                _dr_fit(sp, cp, not staged)
                kept.store(r * width, made.scalars[CAUSAL_S_DR_ATE])
                kept.store(r * width + 1, made.scalars[CAUSAL_S_DR_ATT])
                kept.store(r * width + 2, made.scalars[CAUSAL_S_DR_INTERCEPT])
                if model > 0:
                    member_convert(made.blocks[CAUSAL_B_DR_COEF].address(), MEMBER_F32, model, into + 24, MEMBER_F64, 1, model,
                                   False)
                if staged:
                    to_f32(f64_at(made.blocks[CAUSAL_B_DR_PSEUDO].address()), n, f32_at(outcomes_at + 4 * r * n))
            else:
                _meta_fit(sp, cp)
                member_convert(made.blocks[CAUSAL_B_META_COEF].address(), MEMBER_F32, width, into, MEMBER_F64, 1, width, False)
            _ = again.param_count  # each read through its address by the fit above
            _ = len(x)
            _ = len(outcome)
            _ = len(weights)
            _ = len(given)
        except problem:
            fail[unsafe_offset=r] = String(problem)

    var together = slot[].nested.logit.parallel
    for m in range(len(slot[].nested.regs)):  # small-loop(the outcome-model slots)
        together = together and slot[].nested.regs[m].parallel
    if together:
        host_parallelize(replicate, count, count * n * (64 + 32 * (d + 1)))
    else:
        for r in range(count):  # driver-loop: over the replicates (whole fits on the device, or members kept to one thread)
            replicate(r)
    for r in range(count):  # small-loop(one failure word a replicate)
        if failures[r].byte_length() > 0:
            raise Error(failures[r])
    _ = len(held_y)
    _ = len(held_x)
    slot[].scalars.append(opts.word(at + 2) + 1.0)
    if dr:
        slot[].blocks.append(CausalBlock(t.address, MEMBER_F64, 1, n if staged else 0))
        slot[].blocks.append(outcomes^)
    _ = len(held_t)
    slot[].blocks.append(reps^)
    slot[].fitted = True


def _boot_interval(slot: _SlotPtr, reps: F64P, count: Int, kind: Int, estimate: Float64, alpha: Float64) raises:
    """One estimate's interval from its `count` replicates (sorted in place) as the call's two scalar outputs."""
    var level = boot_level(count, alpha)
    var words: List[Float64] = [estimate, 0.0, 0.0]
    var at = Int(ptr64(words))
    boot_intervals(reps, 1, count, f64_at(at), kind, level, f64_at(at + 8), f64_at(at + 16))
    var ends: List[Float64] = [words[1], words[2]]
    _result_scalars(slot, ends)


def _boot_column(slot: _SlotPtr, column: Int, estimate: Float64, alpha: Float64, turn: Int) raises:
    """DRLearner's interval of a kept estimate: `column` 0 the ATE, 1 the ATT, 2 the one effect of a fit without X; `turn` as
    `_t01` answers it."""
    ref held = slot[].blocks[CAUSAL_B_DR_BOOT]
    var src = StepFloat64s(f64_at(held.address()))
    var reps = List[Float64](length=held.rows, fill=0.0)
    for r in range(held.rows):  # small-loop(the replicates: one word each)
        reps[r] = _times(turn, src.load(r * held.cols + column))
    _boot_interval(slot, ptr64(reps), len(reps), Int(slot[].scalars[CAUSAL_S_DR_BOOT]) - 1, _times(turn, estimate), alpha)
    _ = len(reps)


def _final_stage(nested: CausalNested, x: Int, n: Int, d: Int, outcome: F64P, weights: Int, mut made: FinalFit,
                 mut coef: List[Float32]) raises:
    """DRLearner's final stage with a model_final or a featurizer of its own (causal/final_model.mojo) on the n x d float32 rows
    at `x`, which outlive `made`: the featurizer, then the final model, or with none given the least squares, whose words go to
    `coef` (the coefficients, then the intercept). The caller frees `made`, on a refusal too."""
    var features = x
    made.columns = d
    if nested.featurizer != 0:
        features = made.featurize(nested.featurizer, x, n, d)
    if nested.final != 0:
        made.fit(nested.final, features, n, made.columns, outcome, weights)
        return
    var targets = List[Float32](length=n, fill=0.0)
    to_f32(outcome, n, ptr32(targets))
    coef = List[Float32](length=made.columns + 1, fill=0.0)
    linear_fit(f32_at(features), ptr32(targets), n, made.columns, nested.regs[CAUSAL_REG_FINAL], ptr32(coef), weights)
    _ = len(targets)


def _final_predict(call: _CallPtr, nested: CausalNested, made: FinalFit, coef: F32P, xp: Int, n: Int, d: Int, dst: Int) raises:
    """The effects of the n rows at `xp` by a final stage as fitted, n float32 words at `dst`."""
    var x = xp
    var columns = d
    var featured = List[Float32]()
    if made.featurizer != 0:
        featured = final_features(nested.featurizer, made.featurizer, xp, n, d, columns)
        x = Int(ptr32(featured))
    if made.model != 0:
        var answer = final_effects(nested.final, made.model, x, n, columns)
        member_convert(Int(ptr32(answer)), MEMBER_F32, 1, dst, MEMBER_F32, n, 1, False)
        _ = len(answer)
    else:
        var eff = List[Float64](length=n, fill=0.0)
        _ = _effect_rows_call(call, 3, x, columns, n, Int(coef), False, Int(ptr64(eff)), True, 0)
        to_f32(ptr64(eff), n, f32_at(dst))  # (float32 decisions, widened: exact)
        _ = len(eff)
    _ = len(featured)


def _final_intervals(slot: _SlotPtr, call: _CallPtr, xp: Int, n: Int, d: Int, count: Int, mut effects: List[Float32]) raises:
    """The effects of the n rows at `xp` by the fit and by each of its `count` replicates, n float32 words each: a replicate's
    final stage is fitted here, on THE RESAMPLE's rows of the X the state kept and its own pseudo-outcomes, and dropped. The
    fits are independent: over the host's cores where the estimators allow it, else one after another."""
    ref nested = slot[].nested
    ref rows = slot[].blocks[CAUSAL_B_DR_ROWS]
    ref treated = slot[].blocks[CAUSAL_B_DR_TREATED]
    var fitted = rows.rows
    var x_at = rows.address()
    var t_at = treated.address()
    var y_at = slot[].blocks[CAUSAL_B_DR_OUTCOMES].address()
    var w_at = slot[].blocks[CAUSAL_B_DR_WEIGHTS].address() if slot[].blocks[CAUSAL_B_DR_WEIGHTS].rows > 0 else 0
    var seed = UInt64(seed_of_word(slot[].params[CAUSAL_W_DR_SEED]))
    effects = List[Float32](length=(count + 1) * n, fill=0.0)
    var into = Int(ptr32(effects))
    var own = List[Float32](length=Int(slot[].scalars[CAUSAL_S_DR_COLUMNS]) + 1, fill=0.0)
    if slot[].final.model == 0:
        member_convert(slot[].blocks[CAUSAL_B_DR_COEF].address(), MEMBER_F32, len(own) - 1, Int(ptr32(own)), MEMBER_F32, 1,
                       len(own) - 1, False)
        own[len(own) - 1] = Float32(slot[].scalars[CAUSAL_S_DR_INTERCEPT])
    _final_predict(call, nested, slot[].final, ptr32(own), xp, n, d, into)
    _ = len(own)
    var failures = List[String](length=count, fill=String(""))
    var fail = failures.unsafe_ptr()

    def replicate(r: Int) {imm slot, imm call, imm fitted, imm x_at, imm t_at, imm y_at, imm w_at, imm seed, imm into, imm fail,
                           imm xp, imm n, imm d}:
        ref models = slot[].nested
        var made = FinalFit()
        try:
            var drawn = boot_rows(f64_at(t_at), fitted, seed, r)
            var x = List[Float32](length=fitted * d, fill=0.0)
            gather_rows_f32(f32_at(x_at), d, drawn, ptr32(x))
            var weights = List[Float32](length=fitted if w_at != 0 else 0, fill=0.0)
            if w_at != 0:
                gather_rows_f32(f32_at(w_at), 1, drawn, ptr32(weights))
            var outcome = List[Float64](length=fitted, fill=0.0)
            member_convert(y_at + 4 * r * fitted, MEMBER_F32, 1, Int(ptr64(outcome)), MEMBER_F64, fitted, 1, False)
            var coef = List[Float32]()
            try:
                _final_stage(models, Int(ptr32(x)), fitted, d, ptr64(outcome), Int(ptr32(weights)) if w_at != 0 else 0, made, coef)
                _final_predict(call, models, made, ptr32(coef), xp, n, d, into + 4 * (r + 1) * n)
            finally:
                made.free(models.final, models.featurizer)  # before the rows it may borrow
            _ = len(x)
            _ = len(weights)
            _ = len(outcome)
            _ = len(coef)
        except problem:
            fail[unsafe_offset=r] = String(problem)

    var together = MEMBER_ROUTE_COLUMN_HOST and nested.regs[CAUSAL_REG_FINAL].parallel
    if nested.final != 0:
        together = together and (nested_regressor_facts(nested.final) & NESTED_FACT_PARALLEL) != 0
    if nested.featurizer != 0:
        together = together and (nested_regressor_facts(nested.featurizer) & NESTED_FACT_PARALLEL) != 0
    if together:
        host_parallelize(replicate, count, count * (fitted + n) * (64 + 32 * (d + 1)))
    else:
        for r in range(count):  # driver-loop: over the replicates (a fit on the device, or one kept to one thread)
            replicate(r)
    for r in range(count):  # small-loop(one failure word a replicate)
        if failures[r].byte_length() > 0:
            raise Error(failures[r])


def _effect_interval(slot: _SlotPtr, call: _CallPtr, alpha: Float64, mean: Bool, turn: Int, contrast: _Contrast) raises:
    """effect_interval(X), or (`mean`) ate_interval(X): the effects of the fit and of every replicate, then each row's
    interval, on the call's column. `turn`: the contrast, as `_t01` answers it; `contrast`: a meta-learner's, of several
    treatments."""
    var who = causal_kind_name(slot[].kind)
    var dr = slot[].kind == CAUSAL_KIND_DR
    if not slot[].fitted:
        raise _not_fitted(who)
    var kind = Int(slot[].scalars[CAUSAL_S_DR_BOOT if dr else CAUSAL_S_META_BOOT]) - 1
    if kind < BOOT_PIVOT:
        raise Error("AttributeError: " + who + ": " + ("ate_interval" if mean else "effect_interval")
                    + " needs fit(..., inference='bootstrap')")
    var d = Int(slot[].scalars[CAUSAL_S_DR_FEATURES if dr else CAUSAL_S_META_FEATURES])
    if d == 0:  # a DRLearner fitted without X has one effect
        if call[].x.given():
            raise Error("ValueError: DRLearner: the learner was fitted without X; call effect_interval() without X")
        _boot_column(slot, 2, slot[].scalars[CAUSAL_S_DR_INTERCEPT], alpha, turn)
        return
    if not call[].x.given():
        raise Error("ValueError: " + who + ": X is required")
    if call[].x.cols != d:
        raise Error("ValueError: " + who + ": X has " + String(call[].x.cols) + " features, the learner " + String(d))
    ref held = slot[].blocks[CAUSAL_B_DR_BOOT if dr else CAUSAL_B_META_BOOT]
    ref fitted = slot[].blocks[CAUSAL_B_DR_COEF if dr else CAUSAL_B_META_COEF]
    var count = held.rows
    var held_x = List[Float32]()
    var xp = _x32(call[].x, held_x)
    var n = call[].x.rows
    if turn == 0:  # (a treatment against itself)
        _ = boot_level(count, alpha)  # (it refuses a level outside (0, 1))
        slot[].result = List[CausalBlock]()
        slot[].result.append(_f64_out(1 if mean else n))
        slot[].result.append(_f64_out(1 if mean else n))
        return
    var mk = 0 if dr else _meta_kind(slot[].kind)
    var staged = dr and (slot[].final.model != 0 or slot[].final.featurizer != 0)
    var words = n if staged else (d + 1 if dr else held.cols)
    var coefs = List[Float32]()
    if staged:
        # the n effects of the fit's own final stage, then of each replicate's
        _final_intervals(slot, call, xp, n, d, count, coefs)
    else:
        # the fit's coefficient words, then each replicate's, float32 as fitted (DRLearner's: the coefficients, the intercept)
        coefs = List[Float32](length=(count + 1) * words, fill=0.0)
        var model = d if dr else words
        var first = Int(ptr32(coefs))
        member_convert(fitted.address(), MEMBER_F32, model, first, MEMBER_F32, 1, model, False)
        if dr:
            coefs[d] = Float32(slot[].scalars[CAUSAL_S_DR_INTERCEPT])
        var src = StepFloat64s(f64_at(held.address()))
        for r in range(count):  # small-loop(the replicates: a model's few words each)
            to_f32(f64_at(held.address() + 8 * (r * held.cols + (3 if dr else 0))), model, f32_at(first + 4 * (r + 1) * words))
            if dr:
                coefs[(r + 1) * words + d] = Float32(src.load(r * held.cols + 2))
        if turn < 0:
            _turned(ptr32(coefs), count + 1, words, mk)
        if contrast.several:
            var ek = contrast_kind(mk, contrast.control, contrast.treated)
            var pair = meta_rows(ek) * meta_width(ek, d)
            var made = List[Float32](length=(count + 1) * pair, fill=0.0)
            for r in range(count + 1):  # small-loop(the learner and its replicates: a model's few words each)
                contrast_words(ptr32(coefs).unsafe_offset(r * words), mk, d, _arms(slot), contrast.control, contrast.treated,
                               ptr32(made).unsafe_offset(r * pair))
            swap(coefs, made)
            words = pair
            mk = ek
    var at = Int(ptr32(coefs))
    var ef = (4 if turn > 0 else 5) if staged else (3 if dr else mk)
    if mean:
        var eff = List[Float64](length=n, fill=0.0)
        var into = Int(ptr64(eff))
        var estimate = _model_effects(call, staged, turn, ef, xp, d, n, at, True, into, dr, mk)
        var reps = List[Float64](length=count, fill=0.0)
        for r in range(count):  # driver-loop: over the replicates' fitted models
            reps[r] = _model_effects(call, staged, turn, ef, xp, d, n, at + 4 * (r + 1) * words, True, into, dr, mk)
        _boot_interval(slot, ptr64(reps), count, kind, estimate, alpha)
        _ = len(eff)
        _ = len(reps)
    else:
        var level = boot_level(count, alpha)
        var lower = _f64_out(n)
        var upper = _f64_out(n)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            # blocks of rows, so the replicates' effects never hold more than 256 MiB
            var most = max(min(n, (1 << 25) // count), 1)
            var reps = List[Float64](length=count * most, fill=0.0)
            var eff = List[Float64](length=most, fill=0.0)
            for first in range(0, n, most):  # driver-loop: over the blocks of rows
                var m = min(most, n - first)
                var x = xp + 4 * first * d
                var own = at + (4 * first if staged else 0)
                _ = _model_effects(call, staged, turn, ef, x, d, m, own, False, Int(ptr64(eff)), dr, mk)
                for r in range(count):  # driver-loop: over the replicates' fitted models
                    _ = _model_effects(call, staged, turn, ef, x, d, m, own + 4 * (r + 1) * words, False,
                                       Int(ptr64(reps)) + 8 * r * m, dr, mk)
                boot_intervals(ptr64(reps), m, count, ptr64(eff), kind, level, f64_at(lower.address() + 8 * first),
                               f64_at(upper.address() + 8 * first))
            _ = len(reps)
            _ = len(eff)
        else:
            var given: List[Float64] = [level.low_part, level.high_part, level.z]
            var w = Words(DOP_BOOT)
            w.put(ef)
            w.put(0 if staged else xp)
            w.put(0 if staged else d)
            w.put(n)
            w.put(at)
            w.put(words)
            w.put(count)
            w.put(kind)
            w.put(level.low)
            w.put(level.high)
            w.put(Int(ptr64(given)))
            w.put(lower.address())
            w.put(upper.address())
            _run(call, w)
            _ = len(given)
        slot[].result = List[CausalBlock]()
        slot[].result.append(lower^)
        slot[].result.append(upper^)
    _ = len(coefs)
    _ = len(held_x)


# ---------------------------------------------------------------- EXPORT / IMPORT


def _block_count(kind: Int) -> Int:
    if kind == CAUSAL_KIND_PROPENSITY:
        return CAUSAL_BLOCKS_P
    if kind == CAUSAL_KIND_IPW:
        return CAUSAL_BLOCKS_IPW
    if kind == CAUSAL_KIND_DR:
        return CAUSAL_BLOCKS_DR
    if kind == CAUSAL_KIND_MATCH:
        return CAUSAL_BLOCKS_M
    return CAUSAL_BLOCKS_META


def _scalar_count(kind: Int) -> Int:
    if kind == CAUSAL_KIND_PROPENSITY:
        return CAUSAL_SCALARS_P
    if kind == CAUSAL_KIND_IPW:
        return CAUSAL_SCALARS_IPW
    if kind == CAUSAL_KIND_DR:
        return CAUSAL_SCALARS_DR
    if kind == CAUSAL_KIND_MATCH:
        return CAUSAL_SCALARS_M
    return CAUSAL_SCALARS_META


def _export(slot: _SlotPtr, mut call: MemberCall) raises:
    """A view of one block the state owns (valid until its next fit, call, import or free): SCALARS, FAMILY + i,
    FAMILY + CAUSAL_RESULT_BLOCK + j (the last call's RESULT); by index: 0 the scalars, 1.. the fitted arrays."""
    var who = causal_kind_name(slot[].kind)
    var block = call.block
    var by_index = (call.flags & MEMBER_BLOCK_BY_INDEX) != 0
    var is_result = (not by_index and block >= MEMBER_BLOCK_FAMILY + CAUSAL_RESULT_BLOCK
                     and block < MEMBER_BLOCK_FAMILY + CAUSAL_RESULT_BLOCK + CAUSAL_RESULTS)
    if not slot[].fitted and not is_result:
        raise _not_fitted(who)
    var count = 1 + len(slot[].blocks)
    if by_index:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member has " + String(count) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call.dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif is_result:
        var j = block - MEMBER_BLOCK_FAMILY - CAUSAL_RESULT_BLOCK
        if j >= len(slot[].result):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member's last call kept no result " + String(j))
        call.dst = slot[].result[j].view()
    elif block >= MEMBER_BLOCK_FAMILY and block < MEMBER_BLOCK_FAMILY + len(slot[].blocks):
        var i = block - MEMBER_BLOCK_FAMILY
        if (not by_index and slot[].kind == CAUSAL_KIND_MATCH and i == CAUSAL_B_M_ATT
                and slot[].blocks[i].rows == 0):
            raise _no_attribute(who, "att_")  # Python sets att_ only on a call with an outcome
        call.dst = slot[].blocks[i].view()
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member has no fitted block " + String(block))
    call.block = block
    call.out_cols = count


def _import(slot: _SlotPtr, mut call: MemberCall) raises:
    """Copy one block in (a fitted state rebuilt from its blocks: a load, set_params' carry); MEMBER_IMPORT_DONE
    completes the state: its scalars and every array of its kind present."""
    var who = causal_kind_name(slot[].kind)
    var x = call.x
    var blocks = _block_count(slot[].kind)
    slot[].final.free(slot[].nested.final, slot[].nested.featurizer)  # a fit's own, before the rows it may borrow
    if call.block == MEMBER_BLOCK_SCALARS:
        if x.rows > 0 and not x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member's scalars are dense host float64")
        var n = x.rows * x.cols if x.rows > 0 else 0
        slot[].scalars = List[Float64](length=n, fill=0.0)
        if n > 0:
            unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=F64P(unsafe_from_address=x.data), count=n)
        slot[].fitted = False
    elif call.block >= MEMBER_BLOCK_FAMILY and call.block < MEMBER_BLOCK_FAMILY + blocks:
        var i = call.block - MEMBER_BLOCK_FAMILY
        while len(slot[].blocks) <= i:  # small-loop(the kind's few fitted arrays)
            slot[].blocks.append(CausalBlock())
        if x.rows > 0 and x.data != 0:
            if x.stride != x.cols or x.offset != 0:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member's blocks are dense host arrays")
            slot[].blocks[i] = CausalBlock(x.data, x.dtype & 255, x.rows, x.cols)
        else:
            slot[].blocks[i] = CausalBlock()
        slot[].fitted = False
    elif call.block != 0 or (call.flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member has no fitted block " + String(call.block))
    if (call.flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _scalar_count(slot[].kind) or len(slot[].blocks) < blocks:
        raise Error("ValueError: this " + who + "'s saved state holds " + String(len(slot[].scalars)) + " numbers and "
            + String(len(slot[].blocks)) + " arrays where this version reads " + String(_scalar_count(slot[].kind)) + " and "
            + String(blocks) + ": it was saved by another version; fit the learner again")
    if slot[].kind == CAUSAL_KIND_DR and slot[].blocks[CAUSAL_B_DR_ROWS].rows > 0:
        _final_again(slot)
    slot[].fitted = True


def _final_again(slot: _SlotPtr) raises:
    """The end of an import of a DRLearner with a final stage of its own: the stage fitted again on the X, the pseudo-outcomes
    and the weights the state kept (the same estimators on the same words: the same fit)."""
    ref rows = slot[].blocks[CAUSAL_B_DR_ROWS]
    ref weights = slot[].blocks[CAUSAL_B_DR_WEIGHTS]
    ref outcome = slot[].blocks[CAUSAL_B_DR_PSEUDO]
    if (rows.dtype != MEMBER_F32 or outcome.dtype != MEMBER_F64 or outcome.rows * outcome.cols != rows.rows
            or Float64(rows.cols) != slot[].scalars[CAUSAL_S_DR_FEATURES]
            or (weights.rows > 0 and (weights.dtype != MEMBER_F32 or weights.rows * weights.cols != rows.rows))):
        raise Error("ValueError: this DRLearner's saved state holds arrays of lengths that do not agree")
    var made = FinalFit()
    var coef = List[Float32]()
    try:
        _final_stage(slot[].nested, rows.address(), rows.rows, rows.cols, f64_at(outcome.address()),
                     weights.address() if weights.rows > 0 else 0, made, coef)
    except error:
        made.free(slot[].nested.final, slot[].nested.featurizer)
        raise error^
    slot[].scalars[CAUSAL_S_DR_COLUMNS] = Float64(made.columns)
    if len(coef) > 0:
        slot[].scalars[CAUSAL_S_DR_INTERCEPT] = Float64(coef[len(coef) - 1])
    slot[].blocks[CAUSAL_B_DR_COEF] = CausalBlock(Int(ptr32(coef)), MEMBER_F32, 1, max(len(coef) - 1, 0))
    _ = len(coef)
    swap(slot[].final, made)


# ---------------------------------------------------------------- the entry


def _words_of(kind: Int) -> Int:
    if kind == CAUSAL_KIND_PROPENSITY:
        return CAUSAL_WORDS_PROPENSITY
    if kind == CAUSAL_KIND_IPW:
        return CAUSAL_WORDS_IPW
    if kind == CAUSAL_KIND_DR:
        return CAUSAL_WORDS_DR
    if kind == CAUSAL_KIND_MATCH:
        return CAUSAL_WORDS_MATCH
    return CAUSAL_WORDS_META


def _new(call: _CallPtr) raises:
    if not call[].params or call[].param_count < 2:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a causal member takes its NEW words (kind, then its admitted settings)")
    var words = F64P(unsafe_from_address=call[].params)
    var kind = Int(words[unsafe_offset=CAUSAL_W_KIND])
    if kind < CAUSAL_KIND_PROPENSITY or kind > CAUSAL_KIND_X:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown causal member kind " + String(kind))
    var handle = Int(words[unsafe_offset=CAUSAL_W_STORE])
    if handle <= 0:
        # made without the C admission (raw words, or a clone through the plain construction): its nested models were
        # never admitted, so the state cannot fit as Python's does
        raise Error("NotImplementedError: mojolearn core: " + causal_kind_name(kind) + " is made by name through the "
            + "C library's construction of a causal estimator (mojolearn_estimator_new_named / _with_handles), which "
            + "admits its nuisance models; it has no state made from raw words")
    var nested = CausalPlans.take(handle)  # the entry leaves the store now, whatever follows
    var final_clone = nested.final
    var featurizer_clone = nested.featurizer
    try:
        if call[].param_count < _words_of(kind):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + causal_kind_name(kind) + " member takes " + String(_words_of(kind)) + " words")
        call[].state = _mint(kind, words, call[].param_count, nested^)
    except error:  # no state holds the clones: closed here
        if final_clone != 0:
            nested_regressor_close(final_clone)
        if featurizer_clone != 0:
            nested_regressor_close(featurizer_clone)
        raise error^


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    var kind = slot[].kind
    if kind == CAUSAL_KIND_PROPENSITY:
        _propensity_fit(slot, call)
    elif kind == CAUSAL_KIND_IPW:
        _ipw_fit(slot, call)
    elif kind == CAUSAL_KIND_DR:
        _dr_fit(slot, call)
        _boot_fit(slot, call, 9)
    elif kind == CAUSAL_KIND_MATCH:
        raise Error("AttributeError: 'NearestNeighborMatch' object has no attribute 'fit'")
    else:
        _meta_fit(slot, call)
        _boot_fit(slot, call, 3)


def _predict(slot: _SlotPtr, call: _CallPtr) raises:
    var kind = slot[].kind
    var query = _query(call)
    if kind == CAUSAL_KIND_PROPENSITY:
        if query != CAUSAL_Q_PLAIN:
            raise Error("RuntimeError: unknown LogisticRegressionPropensityModel read " + String(query))
        _propensity_predict(slot, call)
    elif kind == CAUSAL_KIND_IPW:
        _ipw_call(slot, call, query)
    elif kind == CAUSAL_KIND_DR:
        _dr_call(slot, call, query)
    elif kind == CAUSAL_KIND_MATCH:
        _match_call(slot, call, query)
    else:
        _meta_call(slot, call, query)


def _causal_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return _CAPABILITIES
        var kind = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))[].kind
        if (kind == CAUSAL_KIND_PROPENSITY or _is_learner(kind)) and member_handoff_route(call[].route):
            # predict reads X from a hand-off slot (lane w833; causal/device.mojo `up32`, device_dr.mojo `_up32`), the
            # learners' as their query 2
            return _capabilities(kind) | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY
        return _capabilities(kind)
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        var gone = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        gone.final.free(gone.nested.final, gone.nested.featurizer)
        if gone.nested.final != 0:
            nested_regressor_close(gone.nested.final)
        if gone.nested.featurizer != 0:
            nested_regressor_close(gone.nested.featurizer)
        call[].state = 0
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call[])
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call[])
    elif operation == MEMBER_OP_OUTPUTS:
        # every method keeps its outputs in a RESULT (module note); nothing is sized before a call, said in those words so
        # the presented form is the RESULT's (lane w17-core; was member_unsupported's "has no operation 8")
        member_outputs_in_result(causal_kind_name(slot[].kind))
    else:
        member_unsupported(causal_kind_name(slot[].kind), operation)
    return 0


def causal_member_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of family CAUSAL (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var handed = MemberHanded(_CallPtr(unsafe_from_address=address), operation, "CAUSAL")
        var word = 0
        try:
            word = _causal_member(operation, address)
        finally:
            handed.close(_CallPtr(unsafe_from_address=address))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
