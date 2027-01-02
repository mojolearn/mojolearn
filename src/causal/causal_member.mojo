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

WITHOUT X a learner has one effect a contrast. An S-learner and a DRLearner's model_final read THE CONSTANT COLUMN in X's place
(`_constant_column`, zeros: econml's SLearner), n rows of it at the fit and one in a call (`_rows_of`); n_features_in_ is 0. A
DRLearner with no model_final answers its kept estimate. A T- and an X-learner refuse, as econml's, which take X's rows by arm.

THE TREATMENTS (`categories`): any number, coded once at fit (`_coded`: 0 the first, the control), so every RUN sees 0 .. K - 1;
the fitted state keeps their values (CAUSAL_B_*_CATEGORIES), which T0 and T1 name (`_Contrast`). A meta-learner's effect of one
over another is causal/meta.mojo THE ARMS'. A DRLearner has an estimate and a final model a treatment, each over the control
(causal/dr.mojo THE CONTRASTS), kept one after another: an effect over the control is one model's, the opposite is its words
negated (`_negated`: exact), and of two treatments it is the difference of two models' answers.

LIFETIME: the state owns every fitted word (copied from the request's buffers) and its admitted settings (taken from
causal/causal_plans.mojo at NEW; its clones closed at FREE); nothing points into a caller's buffer after a call. A fit or a call on slots (lane w1178;
causal/fit_there.mojo) keeps its n-sized answers in slots of the state's own (`CausalBlock.there`). THE GIL: MEMBER_GIL_FREE (the
doors released the GIL around the same RUN). The store is one process slot by name with its own lock (SECOND BINARY:
two C libraries in one process share it by name; a state is used through the library that made it).
Cost (AGENTS.md "Care"): per call the doors' checks (each scan split across the host cores by its causal/common.mojo
body), the RUN, one copy of each output into the state. Nothing per row here. Serial by nature: admission order and
the store's bookkeeping; every n-sized step is the RUN's.
"""
from core.abi.abi_reads import MEMBER_READS_RESULT_THERE, MEMBER_READS_Y_WIDE, MEMBER_READS_Y_ALONE
from std.memory import unsafe_memcpy, bitcast
from core.d64_words import dsqrt64
from core.member_plan_cw import member_plan_cw_dict, member_plan_cw_table
from core.seed_u64 import seed_of_word
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_GIL_FREE, MEMBER_GIL_DOOR, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_FIT_OPTIONS, member_call_from_spans, member_unsupported,
    MEMBER_OP_OUTPUTS,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_U8, member_dtype_bytes
from core.abi.abi_given import MEMBER_X_AS_GIVEN, MEMBER_Y_AS_GIVEN
from core.abi.abi_refusals import member_outputs_in_result
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_QUERY
from core.device_route import DeviceRoute
from core.io.io_enter import MemberHanded, member_w_home, member_y_home
from core.io.io_core import (
    MemberHandoff, member_handoff_home, member_handoff_new, member_handoff_finite, member_handoff_route,
    member_word_view,
)
from core.io.io_block import member_handoff_copy
from core.io.io_inspection import member_handoff_part
from core.io.io_tests import member_handoff_infinite
from core.member_admit_words import member_value_error_finite
from core.member_kept import MemberKept, member_kept, member_kept_word
from core.member_predict_dst import MemberLeft, member_handoff_floats, member_handoff_zeros
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.member_dtypes import MEMBER_I32
from causal.fit_there import (
    DrThere, dr_final_there, dr_fit_there, meta_fit_there, slot_arm_codes, slot_beside, slot_f32_input, slot_finite, slot_named,
    slot_narrow, slot_rows, slot_weights, slot_wide_input, slot_wide_of, slot_word,
)
from causal.nuisance import logit_fit_at
from core.member_convert import member_convert
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.host_finite_scan import host_all_finite_f64, host_all_finite_f32, host_any_inf_f32
from causal.common import (
    F64P, F32P, U8P, I64P, f32_at, f64_at, ptr32, ptr64, inference, Inference, copy64, any_not_binary, count_treated, count_where, hstack_f32,
    mean_of, to_i64, fixed_sum, scale64, gather_f64, gather_rows_f32, to_f32, arm_codes, arm_values,
    nan_word, rows_where,
)
from causal.bootstrap import BOOT_PIVOT, StepFloat64s, boot_arms, boot_intervals, boot_level, boot_rows, gather_rows_f64
from causal.causal_schema import CAUSAL_FORM_BOOTSTRAP, CAUSAL_FORM_OTHER
from core.host_parallel import host_parallelize
from causal.request import Words, DOP_PREDICT, DOP_IPW, DOP_DR, DOP_MATCH, DOP_X_IMPUTE, DOP_EFFECT, DOP_EFFECT_MEANS, DOP_BOOT
from causal.request import DOP_GIVEN_BOOT, DOP_GIVEN_EFFECT, GIVEN_TWO, IPW_GIVEN_ANSWERS, causal_run
from causal.given_models import (
    GivenFit, dr_given_fits, dr_given_post, dr_given_there, given_effects, given_fits_there, given_query, given_read_slots,
    given_treated, given_weighted, ipw_given, meta_given_fit, models_together,
)
from core.nested_block import NestedBlock
from causal.bodies import IS_M, IS_M1, IS_MU1, IS_MU0, IS_TAU, IS_SE, IS_COUNT
from causal.causal_words import LogitSpec, LinearSpec, REG_OLS, TRIM_NONE, EST_ATT
from causal.propensity import PropensityFit, propensity_fit, propensity_predict, clip_into
from causal.ipw import ipw, IpwResult
from causal.host_entry import causal_trim_apply
from causal.final_model import (
    FinalFit, final_effects, final_features, final_features_there, final_fits_there, predictions_less,
)
from causal.folds import crossfit_folds, crossfit_group_folds, iteration_seed, rows_matching
from core.nested_start import CAUSAL_HELD_FEATURIZER, CAUSAL_HELD_MODELS  # lane w1106g: models_ and its kin
from core.nested_regressor import (
    NESTED_FACT_PARALLEL, NESTED_FACT_SEARCHES, nested_regressor_facts, nested_regressor_predict,
)
from core.step_words import StepWords  # a word by its place: the raw pointer is touched there alone
from causal.dr import DrResult, dr_covariance, dr_final_fits, dr_nuisance_fits, dr_post, dr_finish, effect_rows
from causal.matching import MatchResult, nn_match
from causal.meta import (
    META_S, META_T, META_X, META_X_LESS, arms_words, contrast_kind, contrast_words, meta_fit_arms,
    meta_fit_stage1, meta_impute, meta_fit_stage2, meta_effect, meta_effect_less, meta_rows, meta_width,
)
from causal.causal_plans import (
    CausalNested, CausalPlans, causal_kind_name, CAUSAL_REG_MODEL0, CAUSAL_REG_CATE0, CAUSAL_REG_FINAL,
    CAUSAL_R_SPEC, CAUSAL_R_ADMIT, CAUSAL_R_CLIP, CAUSAL_R_ESTIMAND,
    CAUSAL_R_WEIGHTING, CAUSAL_R_ALPHA, CAUSAL_R_TRIM, CAUSAL_R_CV, CAUSAL_R_FINAL, CAUSAL_R_FEATURIZER, CAUSAL_R_MC,
    CAUSAL_R_CATEGORIES, CAUSAL_R_MINP, CAUSAL_R_SEED, CAUSAL_R_CALIPER, CAUSAL_R_RATIO,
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

#: att_interval's T when it is None (core/schema/causal.json `none`): the first treatment after the control
comptime CAUSAL_T_NONE: Float64 = -1.7976931348623157e308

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
#: DRLearner, of t = K - 1 treatments over the control
comptime CAUSAL_S_DR_FEATURES = 0
comptime CAUSAL_S_DR_COLUMNS = 1      # the columns the final model reads (X's, or the featurizer's)
comptime CAUSAL_S_DR_BOOT = 2         # causal/bootstrap.mojo's type + 1; 0: fitted without inference='bootstrap'
comptime CAUSAL_SCALARS_DR = 3
comptime CAUSAL_B_DR_PROPENSITY = 0   # float64 [t, n]
comptime CAUSAL_B_DR_MU0 = 1          # float64 [n]
comptime CAUSAL_B_DR_MU1 = 2          # float64 [t, n]
comptime CAUSAL_B_DR_PSEUDO = 3       # float64 [t, n]
comptime CAUSAL_B_DR_FOLDS = 4        # int64 [n]
comptime CAUSAL_B_DR_COEF = 5         # float32 [t, columns] (empty: fitted without X, or with a model_final: Python's None)
#: What a learner with a model_final or a featurizer keeps to fit them again (causal/final_model.mojo), empty for any other:
comptime CAUSAL_B_DR_ROWS = 6         # float32 [n, d]: X, or without it THE CONSTANT COLUMN (n x 1 zeros)
comptime CAUSAL_B_DR_WEIGHTS = 7      # float32 [n]: the sample weights (or empty)
#: The estimates, float64 [t] each
comptime CAUSAL_B_DR_ATE = 8
comptime CAUSAL_B_DR_ATE_SE = 9
comptime CAUSAL_B_DR_ATE_P = 10
comptime CAUSAL_B_DR_ATT = 11
comptime CAUSAL_B_DR_ATT_SE = 12
comptime CAUSAL_B_DR_ATT_P = 13
comptime CAUSAL_B_DR_INTERCEPT = 14
comptime CAUSAL_B_DR_COVARIANCE = 15  # float64 [t, t]: the ATEs' covariances
comptime CAUSAL_B_DR_CATEGORIES = 16  # float64 [K]: the treatment's values, the control's first
comptime CAUSAL_B_DR_TREATED = 17     # float64 [n]: the treatment's codes, with inference='bootstrap' alone
comptime CAUSAL_B_DR_OUTCOMES = 18    # float32 [replicates, t n]: each one's pseudo-outcomes, likewise
comptime CAUSAL_B_DR_BOOT = 19        # float64 [replicates, t (3 + columns)]: each one's ATEs, ATTs, intercepts, coefficients (or empty)
comptime CAUSAL_BLOCKS_DR = 20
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
comptime CAUSAL_B_META_CATEGORIES = 1 # float64 [K]: the treatment's values, the control's first
comptime CAUSAL_B_META_BOOT = 2       # float64 [replicates, rows x width]: each one's models_coef_ (or empty)
#: What a learner over models of any class keeps to fit them again (causal/given_models.mojo), empty for any other, whose
#: models_coef_ is empty in its turn and whose replicates (block 2: their count, one 0 each) are fitted when an interval asks:
comptime CAUSAL_B_META_ROWS = 3       # float32 [n, d]: X, or an S-learner's THE CONSTANT COLUMN
comptime CAUSAL_B_META_OUTCOMES = 4   # float64 [n]
comptime CAUSAL_B_META_CODES = 5      # float64 [n]: the arms, 0 the control
comptime CAUSAL_BLOCKS_META = 6

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
# MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store and the nested plans
# (causal/causal_plans.mojo) have their locks; the nested states a fit runs are its OWN leaf plans of fixed kinds
# (LogisticRegression, LinearRegression, Ridge: each MEMBER_GIL_FREE; ensemble/meta_admit_causal.mojo `_leaf_plan`), never
# a caller's state; the entries are API tables published once. So its C calls take no process lock. A DRLearner whose
# model_final or featurizer is a search is not (`_capabilities`).
comptime _BASE = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
                  | MEMBER_Y_AS_GIVEN)
#: the family's union (a call with no state); each kind's own mask: `_capabilities`
comptime _CAPABILITIES = _BASE | MEMBER_X_AS_GIVEN | MEMBER_CAN_SAMPLE_WEIGHT


def _is_learner(kind: Int) -> Bool:
    """SLearner, TLearner and XLearner, whose effect is a fold of linear scores of X (`_meta_call`)."""
    return kind == CAUSAL_KIND_S or kind == CAUSAL_KIND_T or kind == CAUSAL_KIND_X


def _capabilities(kind: Int, searches: Bool) -> Int:
    """The kind-exact mask: NearestNeighborMatch reads its score (X) as given; DRLearner takes sample_weight. `searches`
    (`CausalSlot.searches`): its fit makes states of nested estimators."""
    if kind == CAUSAL_KIND_MATCH:
        return _BASE | MEMBER_X_AS_GIVEN
    if kind == CAUSAL_KIND_DR:
        if searches:  # (each fit of a search admits it again, on the caller's thread, under the process lock)
            return (_BASE & ~MEMBER_GIL_FREE) | MEMBER_GIL_DOOR | MEMBER_CAN_SAMPLE_WEIGHT
        return _BASE | MEMBER_CAN_SAMPLE_WEIGHT
    if searches:
        return (_BASE & ~MEMBER_GIL_FREE) | MEMBER_GIL_DOOR
    return _BASE


# ---------------------------------------------------------------- the fitted words of one state


struct CausalBlock(Copyable, Movable, Defaultable):
    """One array: its bytes, MEMBER dtype, rows and columns (a vector: 1 x n; empty: rows 0). One that a fit or a call on slots
    left on the device (causal/fit_there.mojo) lies in `there`, a slot of the state's own, and has no bytes until they are
    read (`bring`)."""
    var data: List[UInt8]
    var dtype: Int
    var rows: Int
    var cols: Int
    var there: MemberKept

    def __init__(out self, var slot: MemberHandoff, dtype: Int):
        """The array that lies in `slot`, this value's from here: elements of `dtype`, a uint8 one an int32 word each."""
        self.data = List[UInt8]()
        self.dtype = dtype
        self.rows = slot.rows
        self.cols = slot.cols
        self.there = member_kept(slot^)

    def __init__(out self, kept: MemberKept, dtype: Int, rows: Int, cols: Int):
        """The rows x cols elements of `dtype` that lie in the state's slot `kept`, held here too."""
        self.data = List[UInt8]()
        self.dtype = dtype
        self.rows = rows
        self.cols = cols
        self.there = kept.copy()

    def bring(mut self) raises:
        """Its bytes on the host, read out once (an attribute, a saved block); one compare for an array that is there."""
        if len(self.there) == 0 or len(self.data) > 0:
            return
        var count = self.rows * self.cols
        var words = member_handoff_part(self.there[0][].slot, 0, count * (2 if self.dtype == MEMBER_F64 else 1))
        self.data = List[UInt8](unsafe_uninit_length=count * member_dtype_bytes(self.dtype))  # (every byte written below)
        if self.dtype == MEMBER_U8:
            member_convert(Int(words.unsafe_ptr()), MEMBER_I32, 1, Int(self.data.unsafe_ptr()), MEMBER_U8, count, 1, False)
        else:
            unsafe_memcpy(dest=self.data.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](
                unsafe_from_address=Int(words.unsafe_ptr())), count=len(self.data))
        _ = len(words)  # read through its address above

    def __init__(out self):
        self.there = MemberKept()
        self.data = List[UInt8]()
        self.dtype = MEMBER_F64
        self.rows = 0
        self.cols = 0

    def __init__(out self, address: Int, dtype: Int, rows: Int, cols: Int):
        """A copy of rows x cols elements of `dtype` at `address` (nothing when empty)."""
        self.there = MemberKept()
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

    def at(self) -> Int:
        """Where a request of the call's column writes it: its bytes, or its slot's word."""
        return member_kept_word(self.there) if len(self.there) > 0 else self.address()

    def view(self) -> MemberMatrix:
        if self.rows == 0:
            return MemberMatrix(Int(self.data.unsafe_ptr()), 0, 0, self.dtype)
        return MemberMatrix(Int(self.data.unsafe_ptr()), self.rows, self.cols, self.dtype)


def _f64_block(values: List[Float64]) -> CausalBlock:
    return CausalBlock(Int(values.unsafe_ptr()), MEMBER_F64, 1, len(values))


def _f64_rows(values: List[Float64], rows: Int) -> CausalBlock:
    """The values as `rows` rows of one length."""
    return CausalBlock(Int(values.unsafe_ptr()), MEMBER_F64, rows, len(values) // rows)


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


def _f64_beside(call: _CallPtr, x: Int, n: Int) raises -> CausalBlock:
    """`_f64_out` of a call whose rows are at the word `x`: in a slot (nothing set) where they are."""
    if x < 0 and n > 0:
        return CausalBlock(member_handoff_new(call[].route, 1, n, MEMBER_F64), MEMBER_F64)
    return _f64_out(n)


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
    var given: GivenFit  # a meta-learner's fitted models of any class (causal/given_models.mojo)
    # the learner's models are of any class, or model_final or featurizer is a search or a meta-estimator over one (`_mint`):
    # its fits make states of the state table, on the caller's thread, under the process lock
    var searches: Bool
    # a DRLearner whose own final model and featurizer, where given, read X in a slot (causal/final_model.mojo
    # `final_fits_there`): asked once, when the state is made, for each predict's capabilities read it
    var final_there: Bool
    # the [clone, state] words of the models it holds, written when they are read (`_held_models`; lane w1106g)
    var held: List[Int64]

    def __init__(out self):
        self.held = List[Int64]()
        self.searches = False
        self.final_there = False
        self.given = GivenFit()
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
# _dtype, lane w695b). V9 (lane w1061): `final`, and the two clones of `nested`. V10 (audit w1073a): `searches`.
# V11 (follow-up w1073b): `given`, and `nested`'s. V12 (lane w1106g): `held`. V13 (lane w1178): CausalBlock's `there`.
# V14 (lane w1197): `final_there`, and `given`'s two slots.
comptime _STORE = MemberStore[CausalSlot, "MojolearnCausalMemberStoreV15", 15, "causal", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[CausalSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(kind: Int, words: F64P, count: Int, var nested: CausalNested) raises -> Int:
    """A new state holding the NEW words and the nested plan (built here, outside the store's lock)."""
    var state = CausalSlot()
    state.kind = kind
    state.searches = nested.nests()
    if nested.final != 0:
        state.searches = state.searches or (nested_regressor_facts(nested.final) & NESTED_FACT_SEARCHES) != 0
    if nested.featurizer != 0:
        state.searches = state.searches or (nested_regressor_facts(nested.featurizer) & NESTED_FACT_SEARCHES) != 0
    state.final_there = kind == CAUSAL_KIND_DR and final_fits_there(nested.final, nested.featurizer, False)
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


def _on_slots(call: _CallPtr) -> Bool:
    """Whether an array of a fit lies in a hand-off slot (its word: core/member_device_io.mojo `member_handoff_enter`)."""
    return call[].x.data < 0 or call[].y.data < 0 or call[].weights.data < 0


def _outcome_there(call: _CallPtr, who: String, name: String) raises -> MemberLeft:
    """`_vec_view` of a fit's y for a fit on slots (causal/fit_there.mojo): float64 words in a slot, tested there; numbers of the
    host tested here and put beside the others."""
    var v = call[].y
    if v.data >= 0:
        var held = List[Float64]()
        var given = _vec_view(v, held, who, name)
        var up = slot_wide_input(call[].route, given.ptr(), given.n)
        _ = len(held)  # read through its address above
        return up^
    if v.cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if v.rows < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one value")
    var wide = slot_wide_of(call[].route, v)
    if not slot_finite(call[].route, wide):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return wide^


def _rows_there(call: _CallPtr, mut up: List[MemberLeft]) raises -> MemberHandoff:
    """A fit's X in a slot: the caller's, or its host rows put in one that `up` holds."""
    var x = call[].x
    if x.data < 0:
        return slot_named(call[].route, x.data, x.rows, x.cols)
    var held = List[Float32]()
    var at = _x32(x, held)
    up.append(slot_f32_input(call[].route, f32_at(at), x.rows, x.cols))
    _ = len(held)
    return slot_named(call[].route, slot_word(up[len(up) - 1]), x.rows, x.cols)


def _rows_or_constant(call: _CallPtr, n: Int, mut up: List[MemberLeft]) raises -> MemberHandoff:
    """`_rows_there`, or of a fit without X THE CONSTANT COLUMN, zeros made there."""
    if call[].x.given():
        return _rows_there(call, up)
    up.append(MemberLeft(member_handoff_new(call[].route, n, 1)))
    var x = slot_named(call[].route, slot_word(up[len(up) - 1]), n, 1)
    member_handoff_zeros(call[].route, slot_word(x), n, 1)
    return x^


def _home(call: _CallPtr, mut held: List[List[Float32]]) raises:
    """A fit's arrays in slots brought to the host, once each and counted, for the models that take host rows
    (causal/fit_there.mojo MODELS OF ANY CLASS); the call's own views are put back when it ends (`MemberHanded`)."""
    var x = call[].x
    if x.data < 0:
        held.append(member_handoff_home(call[].route, member_word_view(x.data, x.rows, x.cols)))
        call[].x = MemberMatrix(Int(held[len(held) - 1].unsafe_ptr()), x.rows, x.cols, x.dtype)
    var y = List[Float32]()
    member_y_home(call, y)
    held.append(y^)  # (its words do not move)
    var w = List[Float32]()
    member_w_home(call, w)
    held.append(w^)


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


def _x_tested(call: _CallPtr, nested: CausalNested, who: String, x: Int, n: Int, d: Int) raises:
    """THE ONE TEST OF X of a causal estimator's fit, and of a call of a fitted one: the n x d float32 rows at the
    word `x`, on the host or in a slot, are finite. With allow_missing (`nested.missing`) a NaN is a missing value: models of
    any class are handed it, and the linear ones, which take none, refuse it in their own words; an infinity is refused."""
    var view = member_word_view(x, n, d)
    if member_handoff_finite(call[].route, view) if x < 0 else host_all_finite_f32(f32_at(x), n * d):
        return
    if nested.missing and not (member_handoff_infinite(call[].route, view) if x < 0 else host_any_inf_f32(f32_at(x), n * d)):
        if nested.nests():
            return
        var model = String("LinearRegression") if nested.regs[CAUSAL_REG_MODEL0].kind == REG_OLS else String("Ridge")
        raise Error(member_value_error_finite(model, "X"))
    raise Error("ValueError: " + who + ": X must be finite (NaN or infinity found)")


def _constant_column(n: Int, mut held: List[Float32]) -> Int:
    """THE CONSTANT COLUMN: the n x 1 zeros that stand for X where a model of X is fitted without one, in `held`: its address."""
    held = List[Float32](length=n, fill=0.0)
    return Int(ptr32(held))


def _rows_of(call: _CallPtr, who: String, method: String, features: Int, mut held: List[Float32], mut n: Int, mut d: Int) raises -> Int:
    """The n x d float32 rows a fitted learner's `method` reads: X, of the fit's `features`; for a learner fitted without X
    (`features` 0) one row of THE CONSTANT COLUMN. Their address, in `held` where they were made."""
    var x = call[].x
    if features == 0:
        if x.given():
            raise Error("ValueError: " + who + ": the learner was fitted without X; call " + method + "() without X")
        n = 1
        d = 1
        return _constant_column(1, held)
    if not x.given():
        raise Error("ValueError: " + who + ": X is required (the learner was fitted with X)")
    if x.cols != features:
        raise Error("ValueError: " + who + ": X has " + String(x.cols) + " features, the learner " + String(features))
    n = x.rows
    d = features
    return _x32(x, held)


from core.member_call_words import member_query as _query  # CAUSAL_Q_PLAIN is 0, a call with no query


def _run(call: _CallPtr, w: Words) raises:
    causal_run(call[].route, w)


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


def _fitted_categories(slot: _SlotPtr) -> Int:
    """The block of a fitted learner's categories."""
    return CAUSAL_B_DR_CATEGORIES if slot[].kind == CAUSAL_KIND_DR else CAUSAL_B_META_CATEGORIES


def _category(slot: _SlotPtr, value: Float64, who: String, name: String) raises -> Int:
    """The place of a treatment's value among the fit's categories."""
    ref fitted = slot[].blocks[_fitted_categories(slot)]
    var values = StepFloat64s(f64_at(fitted.address()))
    for c in range(fitted.cols):  # small-loop(the treatments)
        if values.load(c) == value:
            return c
    raise Error("ValueError: " + who + ": " + name + " must be one of the treatment's categories, got " + String(value))


def _arms(slot: _SlotPtr) -> Int:
    """How many values the treatment of a fitted learner has."""
    return slot[].blocks[_fitted_categories(slot)].cols


struct _Contrast(Copyable, ImplicitlyCopyable, Movable):
    """The two treatments of an effect, T1 over T0 (option words 0 and 1; defaults 0 and 1), by their places among the fitted
    learner's categories, the control's 0."""
    var control: Int
    var treated: Int

    def __init__(out self, control: Int, treated: Int):
        self.control = control
        self.treated = treated

    def __init__(out self, slot: _SlotPtr, opts: _Options, who: String, asked: Bool) raises:
        """`asked` False: the second category over the first."""
        self = Self(0, 1)
        if asked:
            self.control = _category(slot, opts.word_or(0, 0.0), who, "T0")
            self.treated = _category(slot, opts.word_or(1, 1.0), who, "T1")

    def none(self) -> Bool:
        """A treatment against itself: the effect is 0."""
        return self.control == self.treated

    def first(self) -> Bool:
        """The second category over the first: what a two-arm learner's words answer as they lie."""
        return self.control == 0 and self.treated == 1

    def two(self) -> Bool:
        """Neither is the control: two of a DRLearner's models."""
        return self.control > 0 and self.treated > 0

    def turn(self) -> Int:
        """What a DRLearner's model of the one treatment is multiplied by: -1 when it is what the effect is measured from."""
        return -1 if self.treated == 0 else 1

    def model(self) -> Int:
        """The one treatment's place among a DRLearner's models (of `two`, the one the effect is of)."""
        return (self.control if self.treated == 0 else self.treated) - 1


def _between(slot: _SlotPtr, contrast: _Contrast, block: Int) -> Float64:
    """The contrast of a DRLearner's estimates in fitted block `block`, one a treatment (the control's is 0)."""
    var each = StepFloat64s(f64_at(slot[].blocks[block].address()))
    if contrast.none():
        return 0.0
    if contrast.two():
        return each.load(contrast.treated - 1) - each.load(contrast.control - 1)
    return _signed(contrast.turn(), each.load(contrast.model()))


@always_inline
def _signed(turn: Int, value: Float64) -> Float64:
    return value if turn > 0 else -value


def _coded(slot: _SlotPtr, t: _Vec, n: Int, who: String, mut held: List[Float64], mut categories: List[Float64]) raises -> _Vec:
    """The treatment as its rows' places among the categories, 0 the control, in `held` (T itself where it holds 0 and 1 alone
    and none were given), and the `categories`: the constructor's, or with 'auto' the sorted values of T. At least two of
    them, and of two both present; of more the fit counts each one's rows."""
    var at = _categories_at(slot[].kind)
    var count = Int(slot[].params[at])
    if t.n != n:
        raise Error("ValueError: " + who + ": T has " + String(t.n) + " values for " + String(n) + " rows")
    categories = [0.0, 1.0]
    if count == 0 and not any_not_binary(t.ptr(), n):
        _both(t, n, who)
        return t.copy()
    if count == 0:
        categories = arm_values(t.ptr(), n)
        if len(categories) < 2:
            raise Error("ValueError: " + who + ": T must hold at least two treatments, got one")
        if 2 * len(categories) > n:
            raise Error("ValueError: " + who + ": each arm needs at least two rows (T holds " + String(len(categories))
                        + " treatments in " + String(n) + " rows)")
    else:
        categories.clear()
        for c in range(count):  # small-loop(the treatments)
            categories.append(slot[].params[at + 1 + c])
    held = List[Float64](length=n, fill=0.0)
    var stray = arm_codes(t.ptr(), n, categories, ptr64(held))
    if stray >= 0:
        raise Error("ValueError: Found unknown categories [" + String(StepFloat64s(t.ptr()).load(stray))
                    + "] in column 0 during fit")
    var coded = _Vec(Int(ptr64(held)), n)
    if len(categories) == 2:
        _both(coded, n, who)
    return coded^


def _both(t: _Vec, n: Int, who: String) raises:
    var treated = count_treated(t.ptr(), n)
    if treated == 0 or treated == n:
        raise Error("ValueError: " + who + ": T must hold rows of both treatments")


def _negated(coefs: F32P, words: Int):
    """A linear model's words made to answer the opposite, to the bit. Model-sized, once a call that asks for it."""
    var w = StepWords[DType.float32](coefs)
    for j in range(words):  # small-loop(the models' words)
        w.store(j, -w.load(j))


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
    if _on_slots(call):
        _propensity_fit_there(slot, call, who)
        return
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
    _x_tested(call, slot[].nested, who, xp, n, d)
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


def _propensity_fit_there(slot: _SlotPtr, call: _CallPtr, who: String) raises:
    """`_propensity_fit` on slots: the treatment tested and coded there, the classifier fitted on it, the scores left there."""
    if not call[].y.given():
        raise Error("TypeError: LogisticRegressionPropensityModel.fit() missing 1 required positional argument: 'y'")
    var route = call[].route
    var n = call[].x.rows
    var d = call[].x.cols
    var given = _outcome_there(call, who, "y")
    if given.slot.rows != n:
        raise Error("ValueError: " + who + ": y has " + String(given.slot.rows) + " values for " + String(n) + " rows")
    var stray = 0
    var treated = 0
    var codes = slot_arm_codes(route, given, 2, stray, treated)
    if stray > 0:
        raise Error("ValueError: " + who + ": y must be binary (0 for control, 1 for treated)")
    if treated == 0 or treated == n:
        raise Error("ValueError: " + who + ": y must hold both treated (1) and control (0) rows")
    slot[].nested.refused(CAUSAL_R_SPEC)
    slot[].nested.refused(CAUSAL_R_ADMIT)
    slot[].nested.refused(CAUSAL_R_CLIP)
    var up = List[MemberLeft]()
    var x = _rows_there(call, up)
    _x_tested(call, slot[].nested, who, slot_word(x), n, d)
    var coef = List[Float32](length=d + 1, fill=0.0)
    var iterations = logit_fit_at(x.view(), codes.slot.view(), slot[].nested.logit, ptr32(coef), MemberMatrix(0, 0, 1))
    _ = codes.slot.given()  # read by the fit above
    var want = call[].fit_output != 0
    var p = CausalBlock()
    if want:
        p = _f64_beside(call, slot_word(x), n)
        _scores(call, slot_word(x), Int(ptr32(coef)), n, d, slot[].nested.logit.intercept, slot[].params[CAUSAL_W_P_CLIP],
                slot[].params[CAUSAL_W_P_CLIP + 1], p.at())
    _ = len(up)
    _propensity_keep_fit(slot, coef, iterations, d)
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
    _x_tested(call, slot[].nested, who, xp, n, d)
    var p = _f64_beside(call, xp, n)  # the scores written in the RESULT block itself (audit-misc: no copy per predict)
    _scores(call, xp, Int(coef.unsafe_ptr()), n, d, intercept, slot[].params[CAUSAL_W_P_CLIP],
            slot[].params[CAUSAL_W_P_CLIP + 1], p.at())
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
    # (causal/fit_there.mojo) an outcome or X in a slot: the fit's arrays are slots, and so are its n-sized answers
    var there = _on_slots(call)
    var y_there = MemberLeft(MemberHandoff())
    var y = _Vec(0, 0)
    if there:
        y_there = _outcome_there(call, who, "y")
        y = _Vec(slot_word(y_there), y_there.slot.rows)
    else:
        y = _vec_view(call[].y, held_y, who, "y")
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
        nested.refused(CAUSAL_R_ADMIT)
        if not there:  # (the scores given, X is not read and not tested)
            xp = _x32(call[].x, held_x)
            _x_tested(call, nested, who, xp, n, d)
    if there:
        _ipw_fit_there(slot, call, y_there, t, pin, n, d)
        return
    # RUN
    var e = List[Float64](length=n, fill=0.0)
    var mask = List[UInt8](length=n, fill=1)
    var iterations = 0
    var bounds: Tuple[Int, Float64, Float64] = (n, 0.0, 1.0)
    var fit = PropensityFit(List[Float32](), 0)
    var asked = not given_p and nested.nests()  # a classifier of any class (causal/given_models.mojo)
    var answers = NestedBlock()
    if asked:
        answers = ipw_given(call[].route, nested, xp, d, t.ptr(), n, call[].crossed)
    elif not given_p:
        fit = propensity_fit(F32P(unsafe_from_address=xp), t.ptr(), n, d, nested.logit)
        iterations = fit.iterations
    var res = IpwResult(inference(0.0, 0.0, 0.05), List[Float64](), 0.0, 0.0, 0, 0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if given_p:
            copy64(pin.ptr(), n, ptr64(e))
        elif asked:
            given_treated(answers, lo, hi, ptr64(e))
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
        w.put(IPW_GIVEN_ANSWERS if asked else (1 if given_p else 0))
        w.put(answers.word if asked else (pin.address if given_p else 0))
        w.put(xp if not (given_p or asked) else 0)
        w.put(Int(fit.coef.unsafe_ptr()) if not (given_p or asked) else 0)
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
    _ = answers.word  # read through it above
    _ = len(held_x)
    _ = len(held_y)
    var kept = CausalBlock(Int(mask.unsafe_ptr()), MEMBER_U8, 1, n)
    _ipw_keep(slot, call, res, iterations, bounds, _f64_block(e), _f64_block(res.weights), kept^)
    _ = len(mask)  # lane rt-seq: alive past CausalBlock's copy (the DRLearner fold fix's rule)


def _ipw_fit_there(slot: _SlotPtr, call: _CallPtr, y: MemberLeft, t: _Vec, pin: _Vec, n: Int, d: Int) raises:
    """`_ipw_fit`'s RUN on slots: the propensity model of the linear family on X there (or the scores given, `pin`), then the
    family's one request, whose scores, weights and mask stay in slots of the state's own."""
    ref nested = slot[].nested
    ref w_ = slot[].params
    var route = call[].route
    var lo = w_[CAUSAL_W_IPW_CLIP]
    var hi = w_[CAUSAL_W_IPW_CLIP + 1]
    var rule = Int(w_[CAUSAL_W_IPW_TRIM])
    var arms_at = slot_wide_input(route, t.ptr(), n)
    var up = List[MemberLeft]()
    var coef = List[Float32](length=d + 1, fill=0.0)
    var iterations = 0
    var x_at = 0
    var asked = pin.n == 0 and nested.nests()  # a classifier of any class, which reads a slot (`_takes_host_rows`)
    var answers = NestedBlock()
    if pin.n == 0:
        var x = _rows_there(call, up)
        x_at = slot_word(x)
        _x_tested(call, nested, String("IPWEstimator"), x_at, n, d)
        if asked:
            answers = ipw_given(route, nested, x_at, d, t.ptr(), n, call[].crossed)
        else:
            var stray = 0
            var treated = 0
            var codes = slot_arm_codes(route, arms_at, 2, stray, treated)
            iterations = logit_fit_at(x.view(), codes.slot.view(), nested.logit, ptr32(coef), MemberMatrix(0, 0, 1))
            _ = codes.slot.given()  # read by the fit above
    var e = _f64_beside(call, -1, n)
    var weights = _f64_beside(call, -1, n)
    var mask = CausalBlock()
    if rule != TRIM_NONE:
        mask = CausalBlock(member_handoff_new(route, 1, n, MEMBER_I32), MEMBER_U8)
    var st = List[Float64](length=IS_COUNT, fill=0.0)
    var trim_sc = List[Int64](length=3, fill=Int64(0))
    var w = Words(DOP_IPW)
    w.put(slot_word(y))
    w.put(slot_word(arms_at))
    w.put(n)
    w.put(IPW_GIVEN_ANSWERS if asked else (1 if pin.n > 0 else 0))
    w.put(answers.word if asked else pin.address)
    w.put(0 if asked else x_at)
    w.put(Int(ptr32(coef)) if pin.n == 0 and not asked else 0)
    w.put(d)
    w.put(1 if nested.logit.intercept else 0)
    w.put_word(lo)
    w.put_word(hi)
    w.put(rule)
    w.put_word(w_[CAUSAL_W_IPW_TRIM + 1])
    w.put_word(w_[CAUSAL_W_IPW_TRIM + 2])
    w.put(1 if Int(w_[CAUSAL_W_IPW_ESTIMAND]) == EST_ATT else 0)
    w.put(Int(w_[CAUSAL_W_IPW_WEIGHTING]))
    w.put(e.at())
    w.put(weights.at())
    w.put(mask.at() if rule != TRIM_NONE else 0)
    w.put(Int(ptr64(st)))
    w.put(Int(trim_sc.unsafe_ptr()))
    _run(call, w)
    _ = len(coef)  # read through their addresses by the request above
    _ = len(up)
    _ = answers.word
    _ = arms_at.slot.given()
    var bounds: Tuple[Int, Float64, Float64] = (n, 0.0, 1.0)
    if rule != TRIM_NONE:
        bounds = (Int(trim_sc[0]), bitcast[DType.float64](trim_sc[1]), bitcast[DType.float64](trim_sc[2]))
    else:  # every row kept
        mask.dtype = MEMBER_U8
        mask.data = List[UInt8](length=n, fill=UInt8(1))
        mask.rows = 1
        mask.cols = n
    var res = IpwResult(inference(st[IS_TAU], st[IS_SE], w_[CAUSAL_W_IPW_ALPHA]), List[Float64](), st[IS_MU1], st[IS_MU0],
                        Int(st[IS_M]), Int(st[IS_M1]))
    _ = len(st)
    _ipw_keep(slot, call, res, iterations, bounds, e^, weights^, mask^)


def _ipw_keep(slot: _SlotPtr, call: _CallPtr, res: IpwResult, iterations: Int, bounds: Tuple[Int, Float64, Float64],
              var e: CausalBlock, var weights: CausalBlock, var mask: CausalBlock) raises:
    """An IPWEstimator's fit into the state, and estimate_ate's answer. A refused fit keeps the previous one."""
    if res.kept_treated == 0 or res.kept_treated == res.kept:
        raise Error("ValueError: IPWEstimator: the trimming rule kept no " + ("treated" if res.kept_treated == 0
                    else "control") + " row")
    slot[].scalars = [res.effect.estimate, res.effect.stderr, res.effect.pvalue, res.mu1, res.mu0, Float64(res.kept),
                      Float64(iterations)]
    slot[].blocks = List[CausalBlock]()
    slot[].blocks.append(e^)
    slot[].blocks.append(weights^)
    slot[].blocks.append(mask^)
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


def _dr_fit(slot: _SlotPtr, call: _CallPtr, final: Bool = True, replicate: Bool = False) raises:
    """fit (bindings/causal_dr_door.mojo `causal_dr_fit`). `final` False: the estimates alone, no final model. `replicate`: of rows
    drawn from a fit's own, which that fit tested."""
    var who = String("DRLearner")
    ref nested = slot[].nested
    var opts = _Options(call)
    var tails: List[Int] = [0, 3, 6]
    opts.begin(tails)
    var ta = opts.array(0, 1, 2)
    var wa = opts.array(3, 4, 5)
    var ga = opts.array(6, 7, 8)
    if opts.word(9) == Float64(CAUSAL_FORM_OTHER):
        # (econml's words, _cate_estimator.py `_get_inference`: 'debiasedlasso' and 'blb' are the options of the learners whose
        # final model is a sparse linear one or a forest, SparseLinearDRLearner and ForestDRLearner)
        raise Error("ValueError: DRLearner: Inference option not recognized; valid values are ['bootstrap', 'statsmodels', "
                    + "'auto'] or None")
    if not call[].y.given():
        raise Error("TypeError: DRLearner.fit() missing 1 required positional argument: 'Y'")
    var held_y = List[Float64]()
    var there = _on_slots(call)  # (causal/fit_there.mojo)
    var y_there = MemberLeft(MemberHandoff())
    var y = _Vec(0, 0)
    if there:
        y_there = _outcome_there(call, who, "Y")
        y = _Vec(slot_word(y_there), y_there.slot.rows)
    else:
        y = _vec_view(call[].y, held_y, who, "Y")
    var n = y.n
    if not ta.given:
        raise Error("TypeError: DRLearner.fit() missing 1 required positional argument: 'T'")
    nested.refused(CAUSAL_R_CATEGORIES)
    var held_t = List[Float64]()
    var categories = List[Float64]()
    var t = _coded(slot, _keyword_vec(ta, who, "T"), n, who, held_t, categories)
    var arms = len(categories)
    var treatments = arms - 1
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
        if not there:
            xp = _x32(call[].x, held_x)
            if not replicate:
                _x_tested(call, nested, who, xp, n, dx)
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
    var small = _smallest_arm(t, n, arms)
    if small - (small + k - 1) // k < 2:
        raise Error("ValueError: DRLearner: each arm needs at least two rows outside every fold (the smaller arm "
                    + "has " + String(small) + " rows for cv=" + String(k) + ")")
    nested.refused(CAUSAL_R_FINAL)
    nested.refused(CAUSAL_R_FEATURIZER)
    # (causal/final_model.mojo WITHOUT X: the featurizer is passed over, a model_final reads THE CONSTANT COLUMN)
    var staged = final and (nested.final != 0 or (nested.featurizer != 0 and has_x))
    nested.refused(CAUSAL_R_MC)
    nested.refused(CAUSAL_R_MINP)
    nested.refused(CAUSAL_R_SEED)
    nested.refused(CAUSAL_R_SPEC)
    nested.refused(CAUSAL_R_ADMIT)
    var mp = slot[].params[CAUSAL_W_DR_MINP]
    var seed = UInt64(seed_of_word(slot[].params[CAUSAL_W_DR_SEED]))  # exact bits (core/seed_u64.mojo)
    var dn = dx + dw
    # the nuisance covariates: [X, W], X or W (an address chosen once, never a pointer ternary: AGENTS.md part 6)
    var both = List[Float32](length=n * dn if (has_x and has_w and not there) else 0, fill=0.0)
    var xn_addr = Int(w32.unsafe_ptr())
    if there:
        pass  # (`_dr_run_there` puts them side by side in a slot)
    elif has_x and has_w:
        hstack_f32(F32P(unsafe_from_address=xp), dx, ptr32(w32), dw, n, ptr32(both))
        xn_addr = Int(both.unsafe_ptr())
    elif has_x:
        xn_addr = xp
    # SAMPLE WEIGHTS (causal/dr.mojo): the rows' float32 weights for the member fits, and scaled to sum to n for the
    # estimates, both once a fit; an unweighted fit has neither
    var weights_at = 0  # float32, as given
    var given = List[Float64]()
    var scaled = List[Float64]()
    if call[].weights.given():
        if call[].weights.rows * max(call[].weights.cols, 1) != n:
            raise Error("ValueError: DRLearner: sample_weight has " + String(call[].weights.rows) + " rows for "
                        + String(n) + " outcomes")
        given_weighted(nested, who)
        weights_at = call[].weights.data
    if weights_at != 0 and not there:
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
    # RUN: the folds and the member fits of each iteration on this column, the estimate, the final models' member fits
    var logit = nested.logit.copy()  # the propensity model of this fit's treatments, a class_weight dict's table over them
    logit.plan.classes = arms
    if member_plan_cw_dict(logit.plan):
        member_plan_cw_table(logit.plan, arms)
    var res = DrResult(0 if there else n, arms)  # (on slots its n-sized answers lie in `made_there`)
    var folds: List[Int]
    var iterations = Int(slot[].params[CAUSAL_W_DR_ITERATIONS])
    var median = slot[].params[CAUSAL_W_DR_MEDIAN] != 0.0
    if ga.given:
        # GROUPS (econml's _OrthoLearner): scikit-learn's StratifiedGroupKFold, no group on both sides of a split
        var g = _keyword_vec(ga, who, "groups")
        if g.n != n:
            raise Error("ValueError: DRLearner: groups has " + String(g.n) + " rows for " + String(n) + " outcomes")
        folds = crossfit_group_folds(t.ptr(), g.ptr(), n, k, seed, arms)
        for r in range(1, iterations):  # driver-loop: over the further iterations' folds (each split over the host's cores)
            folds.extend(crossfit_group_folds(t.ptr(), g.ptr(), n, k, iteration_seed(seed, r), arms))
        for f in range(k * iterations):  # driver-loop: over the folds (each count split over the host's cores)
            for arm in range(arms):  # small-loop(the arms)
                if len(rows_matching(folds, t.ptr(), n, f % k, False, arm, f // k * n)) < 2:
                    raise Error("ValueError: DRLearner: each arm needs at least two rows outside every fold (a split of "
                                + "these groups leaves fewer; give a smaller cv)")
    else:
        folds = crossfit_folds(t.ptr(), n, k, seed, arms)
        for r in range(1, iterations):  # driver-loop: over the further iterations' folds (each split over the host's cores)
            folds.extend(crossfit_folds(t.ptr(), n, k, iteration_seed(seed, r), arms))
    var answered = List[CausalBlock]()  # the fit's n-sized answers: a slot fit's, or below the host words of `res`
    if there:
        _dr_run_there(slot, call, logit, y_there, t, n, dx if final and not staged else 0, w32, dw, folds, k, mp, iterations,
                      median, arms, res, answered, replicate)
    elif nested.nests():  # (causal/given_models.mojo: models of any class)
        var answers = dr_given_fits(call[].route, nested, xn_addr, dn, y.ptr(), t.ptr(), n, folds, k, given_at, iterations, arms,
                                    call[].crossed)
        dr_given_post(call[].route, y.ptr(), t.ptr(), n, k, answers, mp, res, scaled_at, iterations, median)
    else:
        _dr_linear(call, nested, logit, xn_addr, dn, y, t, n, folds, k, given_at, scaled_at, mp, iterations, median, arms, res)
    # THE FINAL STAGE: the least squares of the pseudo-outcome on X, or (`staged`) the learner's own final model and featurizer
    # on a copy of X the state keeps
    var rows = CausalBlock()
    var kept_weights = CausalBlock()
    var made = FinalFit()
    var columns = dx if final else 0
    dr_finish(res, n, 0.05, f32_at(xp), 0 if staged or there else columns, nested.regs[CAUSAL_REG_FINAL], weights_at)
    if staged and there:
        _staged_there(call, nested, has_x, n, answered[CAUSAL_B_DR_PSEUDO], treatments, rows, kept_weights, made, res.final)
        columns = made.columns
    elif staged:
        var constant = List[Float32]()
        if has_x:
            rows = CausalBlock(xp, MEMBER_F32, n, dx)
        else:
            rows = CausalBlock(_constant_column(n, constant), MEMBER_F32, n, 1)
        _ = len(constant)
        kept_weights = CausalBlock(weights_at, MEMBER_F32, 1, n if weights_at != 0 else 0)
        try:
            _final_stage(nested, has_x, rows.address(), n, rows.cols, ptr64(res.phi), treatments,
                         kept_weights.address() if weights_at != 0 else 0, made, res.final)
        except error:
            made.free(nested.final, nested.featurizer)
            raise error^
        columns = made.columns
    _ = len(held_t)
    _ = len(given)
    _ = len(scaled)
    _ = len(both)
    _ = len(w32)
    _ = len(held_x)
    _ = len(held_y)
    # PACK into the state
    var intercepts = List[Float64]()
    for j in range(treatments):  # small-loop(the treatments)
        intercepts.append(res.ate[j].estimate)
    if dx > 0 or staged:
        intercepts = _final_intercepts(res.final, treatments, columns)
    slot[].scalars = [Float64(dx), Float64(columns)]
    slot[].final.free(nested.final, nested.featurizer)  # the previous fit's, before the rows it may borrow
    swap(slot[].final, made)
    slot[].blocks = List[CausalBlock]()
    if there:
        swap(slot[].blocks, answered)
    else:
        slot[].blocks.append(_f64_rows(res.e, treatments))
        slot[].blocks.append(_f64_block(res.mu0))
        slot[].blocks.append(_f64_rows(res.mu1, treatments))
        slot[].blocks.append(_f64_rows(res.phi, treatments))
    var fold_words = to_i64(folds)
    slot[].blocks.append(CausalBlock(Int(fold_words.unsafe_ptr()), MEMBER_I64, 1, n))
    slot[].blocks.append(_final_coefficients(res.final, treatments, columns))
    slot[].blocks.append(rows^)
    slot[].blocks.append(kept_weights^)
    for which in range(6):  # small-loop(the six estimates of each treatment)
        slot[].blocks.append(_f64_block(_estimates(res, which)))
    slot[].blocks.append(_f64_block(intercepts))
    slot[].blocks.append(_f64_rows(dr_covariance(res, n), treatments))
    slot[].blocks.append(_f64_block(categories))
    # lane rt-seq: the lists copied by address above named again AFTER their copies (AGENTS.md part 6: a local is freed
    # at its last named use, here the `unsafe_ptr()` argument, before CausalBlock's copy read it: smoke cfcc7709c5
    # causal "DRLearner: fold 1.8114e+13")
    _ = len(fold_words)
    slot[].fitted = True
    slot[].result = List[CausalBlock]()


def _dr_run_there(slot: _SlotPtr, call: _CallPtr, logit: LogitSpec, y: MemberLeft, t: _Vec, n: Int, df: Int, w32: List[Float32],
                  dw: Int, folds: List[Int], k: Int, mp: Float64, iterations: Int, median: Bool, arms: Int, mut res: DrResult,
                  mut answered: List[CausalBlock], replicate: Bool) raises:
    """THE RUN of a DRLearner on slots (causal/fit_there.mojo, causal/given_models.mojo): the covariates and the weights there, the
    cross-fitting, the estimate and, with `df` columns of X, the least squares of each treatment. `answered`: the state's first
    four blocks, the propensities, the predictions and the pseudo-outcomes, in slots."""
    ref nested = slot[].nested
    var route = call[].route
    var up = List[MemberLeft]()
    var x = MemberHandoff()
    if call[].x.given():
        x = _rows_there(call, up)
        if not replicate:
            _x_tested(call, nested, String("DRLearner"), slot_word(x), n, x.cols)
    var covariates = slot_named(route, slot_word(x), n, x.cols)
    if dw > 0:
        up.append(slot_f32_input(route, ptr32(w32), n, dw))
        if x.given():
            up.append(slot_beside(route, x, up[len(up) - 1]))
        covariates = slot_named(route, slot_word(up[len(up) - 1]), n, x.cols + dw)
    var weights = MemberHandoff()
    var scaled = MemberLeft(MemberHandoff())
    var given = call[].weights
    if given.given():
        if given.data >= 0:
            up.append(slot_f32_input(route, f32_at(given.data), n, 1))
            weights = slot_named(route, slot_word(up[len(up) - 1]), n, 1)
        else:
            weights = slot_named(route, given.data, n, 1)
        if not member_handoff_finite(route, weights.view()):
            raise Error("ValueError: DRLearner: sample_weight must be finite (NaN or infinity found)")
        var total = Float64(0.0)
        scaled = slot_weights(route, weights, total)
        if not (total > 0.0):
            raise Error("ValueError: DRLearner: the sample weights must have a positive sum")
    var made: DrThere
    if nested.nests():  # (causal/given_models.mojo: models of any class, which all read slots: `_takes_host_rows`)
        var answers = dr_given_fits(route, nested, slot_word(covariates), covariates.cols, f64_at(slot_word(y)), t.ptr(), n, folds,
                                    k, slot_word(weights) if weights.given() else 0, iterations, arms, call[].crossed, slot_word(y))
        made = dr_given_there(route, y, t.ptr(), n, k, answers, mp, res, scaled, iterations, median)
    else:
        made = dr_fit_there(route, nested, logit, covariates, y, t.ptr(), folds, k, weights, scaled, mp, iterations, median, arms, res)
    if df > 0:
        res.final = dr_final_there(route, x, slot_narrow(route, made.phi), arms - 1, nested.regs[CAUSAL_REG_FINAL], weights)
    _ = len(up)  # read through their words above
    answered.append(_taken(made.e))
    answered.append(_taken(made.mu0))
    answered.append(_taken(made.mu1))
    answered.append(_taken(made.phi))


def _staged_there(call: _CallPtr, nested: CausalNested, has_x: Bool, n: Int, phi: CausalBlock, treatments: Int,
                  mut rows: CausalBlock, mut weights: CausalBlock, mut made: FinalFit, mut coef: List[Float32]) raises:
    """THE FINAL STAGE of a DRLearner's own final model or featurizer on slots (`_final_stage`'s steps in its order): `rows` and
    `weights` the copies of X (or THE CONSTANT COLUMN) and of the sample weights that the state keeps, there; `phi` the
    pseudo-outcomes, treatments x n float64 in a slot."""
    var route = call[].route
    var up = List[MemberLeft]()
    var x = _rows_or_constant(call, n, up)
    rows = CausalBlock(member_handoff_copy(route, x.view()), MEMBER_F32)
    var weighing = MemberHandoff()
    if call[].weights.data < 0:
        weighing = slot_named(route, call[].weights.data, n, 1)
    elif call[].weights.given():
        up.append(slot_f32_input(route, f32_at(call[].weights.data), n, 1))
        weighing = slot_named(route, slot_word(up[len(up) - 1]), n, 1)
    if weighing.given():
        var kept = member_handoff_copy(route, weighing.view())
        kept.rows = 1
        kept.cols = n
        weights = CausalBlock(kept^, MEMBER_F32)
    var targets = MemberLeft(member_handoff_floats(route, slot_named(route, phi.at(), treatments * n, 1)))
    try:
        _stage_there(route, nested, has_x, x, targets, treatments, weighing, made, coef)
    except error:
        made.free(nested.final, nested.featurizer)
        raise error^
    _ = len(up)  # read by the fits above


def _stage_there(route: DeviceRoute, nested: CausalNested, has_x: Bool, x: MemberHandoff, targets: MemberLeft, treatments: Int,
                 weighing: MemberHandoff, mut made: FinalFit, mut coef: List[Float32]) raises:
    """`_final_stage` on slots: the rows `x`, the `targets` (the pseudo-outcomes as float32, a treatment's after another's) and
    the weights (no slot: none). The caller frees `made`, on a refusal too."""
    var n = x.rows
    var features = slot_named(route, slot_word(x), n, x.cols)
    var featured = MemberLeft(MemberHandoff())
    made.columns = x.cols
    if nested.featurizer != 0 and has_x:
        featured = made.featurize_there(route, nested.featurizer, slot_word(x), n, x.cols)
        features = slot_named(route, slot_word(featured), n, made.columns)
    if nested.final != 0:
        made.fit_there(route, nested.final, slot_word(features), n, made.columns, targets, treatments,
                       slot_word(weighing) if weighing.given() else 0)
    else:
        coef = dr_final_there(route, features, targets, treatments, nested.regs[CAUSAL_REG_FINAL], weighing)
    _ = featured.slot.given()  # read by the fits above


def _taken(mut held: MemberLeft) -> CausalBlock:
    """The float64 words of a slot as a block of the state's, which owns it from here."""
    var slot = MemberHandoff()
    swap(slot, held.slot)
    return CausalBlock(slot^, MEMBER_F64)


def _dr_linear(call: _CallPtr, nested: CausalNested, logit: LogitSpec, xn_addr: Int, dn: Int, y: _Vec, t: _Vec, n: Int,
               folds: List[Int], k: Int, given_at: Int, scaled_at: Int, mp: Float64, iterations: Int, median: Bool, arms: Int,
               mut res: DrResult) raises:
    """The cross-fitting over the linear family's own members, and the estimate from their words, on the call's column."""
    var xn = f32_at(xn_addr)
    var coefs = dr_nuisance_fits(xn, dn, y.ptr(), t.ptr(), n, folds, k, logit, nested.regs[CAUSAL_REG_MODEL0],
                                 given_at, iterations, arms)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        dr_post(xn, dn, y.ptr(), t.ptr(), n, folds, k, coefs, nested.logit.intercept, mp, res, scaled_at, iterations, median)
    else:
        var fw = to_i64(folds)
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
        rq.put(Int(ptr64(res.stats)))
        rq.put(scaled_at)
        rq.put(iterations)
        rq.put(1 if median else 0)
        rq.put(arms)
        rq.put(Int(ptr64(res.cross)))
        _run(call, rq)
        _ = len(fw)
    _ = len(coefs)


def _smallest_arm(t: _Vec, n: Int, arms: Int) -> Int:
    """The rows of the arm with the fewest."""
    if arms == 2:
        var treated = count_treated(t.ptr(), n)
        return min(treated, n - treated)
    var least = n
    for a in range(arms):  # driver-loop: over the arms (each count split over the host's cores)
        least = min(least, count_where(t.ptr(), n, Float64(a)))
    return least


def _estimates(res: DrResult, which: Int) -> List[Float64]:
    """One estimate of each treatment, in the order of the state's blocks from CAUSAL_B_DR_ATE on."""
    var each = List[Float64]()
    for j in range(res.treatments):  # small-loop(the treatments)
        var own = res.ate[j].copy()
        if which >= 3:
            own = res.att[j].copy()
        if which % 3 == 0:
            each.append(own.estimate)
        elif which % 3 == 1:
            each.append(own.stderr)
        else:
            each.append(own.pvalue)
    return each^


def _final_intercepts(final: List[Float32], treatments: Int, columns: Int) -> List[Float64]:
    """The intercept of each treatment's least-squares final model, whose columns + 1 words follow each other; NaN with a
    model_final."""
    var each = List[Float64]()
    for j in range(treatments):  # small-loop(the treatments)
        each.append(Float64(final[j * (columns + 1) + columns]) if len(final) > 0 else nan_word())
    return each^


def _final_coefficients(final: List[Float32], treatments: Int, columns: Int) -> CausalBlock:
    """Their coefficients, one row a treatment; empty with a model_final or without X."""
    var each = List[Float32]()
    if len(final) > 0:
        for j in range(treatments):  # small-loop(the treatments)
            for c in range(columns):  # small-loop(a model's words)
                each.append(final[j * (columns + 1) + c])
    var made = CausalBlock(Int(ptr32(each)), MEMBER_F32, treatments if len(each) > 0 else 0, columns)
    _ = len(each)
    return made^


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


#: DOP_EFFECT's kinds of a DRLearner (causal/device_dr.mojo EF_*): one linear model; the predictions of a nested final model, their
#: opposites, and those of two treatments, the one the effect is measured from first
comptime _EF_LINEAR = 3
comptime _EF_GIVEN = 4
comptime _EF_GIVEN_LESS = 5
comptime _EF_GIVEN_TWO = 7


def _given_kind(contrast: _Contrast) -> Int:
    if contrast.two():
        return _EF_GIVEN_TWO
    return _EF_GIVEN if contrast.turn() > 0 else _EF_GIVEN_LESS


def _model_effects(call: _CallPtr, ef: Int, xp: Int, d: Int, n: Int, at: Int, apart: Int, want_mean: Bool, eff: Int,
                   mk: Int) raises -> Float64:
    """The effects of the n rows by one fitted model of an interval: of a DRLearner's nested final models the predictions at `at`
    (two treatments' lie `apart` words apart), else the model whose words lie there."""
    if ef == _EF_GIVEN or ef == _EF_GIVEN_LESS or ef == _EF_GIVEN_TWO:
        return _given_effects(call, ef, at, apart, n, want_mean, eff)
    return _effect_rows_call(call, ef, xp, d, n, at, want_mean, eff, ef == _EF_LINEAR, mk)


def _given_effects(call: _CallPtr, ef: Int, at: Int, apart: Int, n: Int, want_mean: Bool, eff: Int) raises -> Float64:
    """`_effect_rows_call` of nested final models' own float32 predictions at `at`, by their DOP_EFFECT kind `ef`: widened,
    turned or subtracted (and averaged) on the call's column. `apart`: n, but in the host's blocks of rows."""
    var mean = Float64(0.0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if ef == _EF_GIVEN_TWO:
            predictions_less(f32_at(at + 4 * apart), f32_at(at), n, f64_at(eff))
        else:
            member_convert(at, MEMBER_F32, 1, eff, MEMBER_F64, n, 1, False)
        if ef == _EF_GIVEN_LESS:
            scale64(f64_at(eff), -1.0, n, f64_at(eff))
        if want_mean:
            mean = mean_of(f64_at(eff), n)
    else:
        mean = _effect_rows_call(call, ef, 0, 0, n, at, want_mean, eff, True, 0)
    return mean


def _linear_kind(contrast: _Contrast) -> Int:
    """The DOP_EFFECT kind of `_dr_words`: one linear model, or as a T-learner's two."""
    return META_T if contrast.two() else _EF_LINEAR


def _dr_words(coefs: F32P, intercepts: F64P, columns: Int, contrast: _Contrast) -> List[Float32]:
    """The least-squares final models that answer a contrast, `columns` coefficients and the intercept each, from every
    treatment's: the one treatment's, negated when it is what the effect is measured from; or of two treatments that one's, then
    the other's (causal/meta.mojo T: the second's decision less the first's). Model-sized."""
    var c = StepWords[DType.float32](coefs)
    var b = StepFloat64s(intercepts)
    var made = List[Float32]()
    for side in range(2 if contrast.two() else 1):  # small-loop(one or two models)
        var j = contrast.control - 1 if contrast.two() and side == 0 else contrast.model()
        for k in range(columns):  # small-loop(a model's words)
            made.append(c.load(j * columns + k))
        made.append(Float32(b.load(j)))
    if contrast.turn() < 0:
        _negated(ptr32(made), columns + 1)
    return made^


def _final_answers(nested: CausalNested, made: FinalFit, contrast: _Contrast, x: Int, n: Int, columns: Int, dst: Int) raises:
    """The predictions of the n rows at `x` by the nested final models that answer a contrast, as `_dr_words` orders them: n
    float32 words each at `dst`."""
    if contrast.two():
        final_effects(nested.final, made.models[contrast.control - 1], x, n, columns, dst)
        final_effects(nested.final, made.models[contrast.model()], x, n, columns, dst + 4 * n)
    else:
        final_effects(nested.final, made.models[contrast.model()], x, n, columns, dst)


def _final_effects_there(slot: _SlotPtr, call: _CallPtr, contrast: _Contrast, xp: Int, n: Int, d: Int, want_mean: Bool,
                         eff: Int) raises -> Float64:
    """The effects of the n rows in the slot `xp` names by a final stage of the learner's own, n float64 at the word `eff`, and
    their mean where it is asked: the featurizer's answer and the final models' predictions are slots of this call."""
    ref nested = slot[].nested
    ref final = slot[].final
    var route = call[].route
    var x = xp
    var columns = d
    var featured = MemberLeft(MemberHandoff())
    if final.featurizer != 0:
        featured = final_features_there(route, nested.featurizer, final.featurizer, xp, n, d, columns)
        x = slot_word(featured)
    var mean = Float64(0.0)
    if len(final.models) == 0:  # the least squares of each treatment
        var coef = _dr_words(f32_at(slot[].blocks[CAUSAL_B_DR_COEF].address()),
                             f64_at(slot[].blocks[CAUSAL_B_DR_INTERCEPT].address()), columns, contrast)
        mean = _effect_rows_call(call, _linear_kind(contrast), x, columns, n, Int(ptr32(coef)), want_mean, eff,
                                 not contrast.two(), META_T)
        _ = len(coef)
        _ = featured.slot.given()  # read by the request above
        return mean
    var one = MemberLeft(member_handoff_new(route, n, 1))
    call[].crossed += nested_regressor_predict(nested.final, final.models[contrast.model()], x, n, columns, 1, slot_word(one))
    if contrast.two():  # the treated one's less the other's (causal/device_given.mojo `op_given_effect`)
        var other = MemberLeft(member_handoff_new(route, n, 1))
        call[].crossed += nested_regressor_predict(nested.final, final.models[contrast.control - 1], x, n, columns, 1, slot_word(other))
        var told = List[Float64](length=1, fill=0.0)
        var w = Words(DOP_GIVEN_EFFECT)
        w.put(GIVEN_TWO)
        w.put(n)
        w.put(1 if want_mean else 0)
        w.put(eff)
        w.put(Int(ptr64(told)))
        w.put(2)
        w.put(slot_word(one))
        w.put(n)
        w.put(slot_word(other))
        w.put(n)
        _run(call, w)
        mean = told[0]
        _ = other.slot.given()  # read by the request above
    else:
        mean = _given_effects(call, _given_kind(contrast), slot_word(one), n, n, want_mean, eff)
    _ = one.slot.given()
    _ = featured.slot.given()
    return mean


def _estimate_interval(slot: _SlotPtr, contrast: _Contrast, block: Int, alpha: Float64) raises:
    """The interval of a kept estimate's contrast, the ATE's (block CAUSAL_B_DR_ATE) or the ATT's: from the replicates after a
    bootstrap fit, else the normal one, two treatments' error from the ATEs' covariances."""
    var estimate = _between(slot, contrast, block)
    if slot[].scalars[CAUSAL_S_DR_BOOT] != 0.0:
        _boot_column(slot, 0 if block == CAUSAL_B_DR_ATE else 1, estimate, alpha, contrast)
        return
    var error = 0.0
    if contrast.two():
        ref held = slot[].blocks[CAUSAL_B_DR_COVARIANCE]
        var c = StepFloat64s(f64_at(held.address()))
        var a = contrast.control - 1
        var b = contrast.treated - 1
        var shared = c.load(a * held.cols + b)
        error = dsqrt64(max(c.load(a * held.cols + a) + c.load(b * held.cols + b) - (shared + shared), 0.0))
    elif not contrast.none():
        error = StepFloat64s(f64_at(slot[].blocks[block + 1].address())).load(contrast.model())
    var r = _interval(estimate, error, alpha)
    var ends: List[Float64] = [r.lower, r.upper]
    if contrast.none():  # (a treatment against itself)
        ends = [0.0, 0.0]
    _result_scalars(slot, ends)


def _dr_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """effect, ate (bindings/causal_dr_door.mojo `causal_dr_effect`), ate_interval and att_interval (the door's
    `causal_interval` over ate_ / att_ and their errors)."""
    var who = String("DRLearner")
    var opts = _Options(call)
    if query < CAUSAL_Q_PLAIN or query > CAUSAL_Q_4:
        raise Error("RuntimeError: unknown DRLearner read " + String(query))
    if not slot[].fitted:
        raise _not_fitted(who)  # NotFittedError, a subclass of AttributeError (was "no attribute 'ate_'" / "'coef_'")
    if query == CAUSAL_Q_3:
        # att_interval: alpha at option word 0, at 1 the treatment, CAUSAL_T_NONE the first after the control
        var asked = opts.word_or(1, CAUSAL_T_NONE)
        var treated = 1
        if asked != CAUSAL_T_NONE:
            treated = _category(slot, asked, who, "T")
            if treated == 0:
                raise Error("ValueError: DRLearner: T must be a treatment, not the control " + String(asked))
        _estimate_interval(slot, _Contrast(0, treated), CAUSAL_B_DR_ATT, opts.word_or(0, 0.05))
        return
    var contrast = _Contrast(slot, opts, who, True)
    if query == CAUSAL_Q_4:
        _effect_interval(slot, call, opts.word_or(2, 0.05), False, contrast)
        return
    if query == CAUSAL_Q_2:
        if slot[].scalars[CAUSAL_S_DR_BOOT] != 0.0 and call[].x.given():
            _effect_interval(slot, call, opts.word_or(2, 0.05), True, contrast)
        else:
            _estimate_interval(slot, contrast, CAUSAL_B_DR_ATE, opts.word_or(2, 0.05))
        return
    var want_mean = query == CAUSAL_Q_1
    var features = Int(slot[].scalars[CAUSAL_S_DR_FEATURES])
    if not call[].x.given():
        # the kept estimates: the mean effect of a learner fitted with X, the one effect of one fitted without
        if want_mean and features > 0:
            var ate: List[Float64] = [_between(slot, contrast, CAUSAL_B_DR_ATE)]
            _result_scalars(slot, ate)
            return
        if features == 0 and not slot[].final.own():
            var one: List[Float64] = [_between(slot, contrast, CAUSAL_B_DR_INTERCEPT)]
            _result_scalars(slot, one)
            return
    var held_x = List[Float32]()
    var n = 0
    var d = 0
    var xp = _rows_of(call, who, "effect", features, held_x, n, d)
    if call[].x.given():
        _x_tested(call, slot[].nested, who, xp, n, d)
    # the effects written in the RESULT block itself (audit-misc: no copy per call); in a slot where X lies in one, which a
    # learner whose final stage of its own answers no slot is never handed (`_causal_member`)
    var eff = _f64_beside(call, 0 if contrast.none() else xp, n)
    var mean = Float64(0.0)
    if xp < 0 and slot[].final.own() and not contrast.none():
        mean = _final_effects_there(slot, call, contrast, xp, n, d, want_mean, eff.at())
    elif not contrast.none():  # (a treatment against itself has the effect 0, as the block is made)
        var featured = List[Float32]()
        var columns = d
        if slot[].final.featurizer != 0:
            featured = final_features(slot[].nested.featurizer, slot[].final.featurizer, xp, n, d, columns)
            xp = Int(ptr32(featured))
        if len(slot[].final.models) > 0:
            var answer = List[Float32](length=(2 if contrast.two() else 1) * n, fill=0.0)
            _final_answers(slot[].nested, slot[].final, contrast, xp, n, columns, Int(ptr32(answer)))
            mean = _given_effects(call, _given_kind(contrast), Int(ptr32(answer)), n, n, want_mean, eff.address())
            _ = len(answer)
        else:
            var coef = _dr_words(f32_at(slot[].blocks[CAUSAL_B_DR_COEF].address()),
                                 f64_at(slot[].blocks[CAUSAL_B_DR_INTERCEPT].address()), columns, contrast)
            mean = _effect_rows_call(call, _linear_kind(contrast), xp, columns, n, Int(ptr32(coef)), want_mean, eff.at(),
                                     not contrast.two(), META_T)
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
    meta_fit_stage1(mk, xp, d, y, t, n, nested.regs[CAUSAL_REG_MODEL0], nested.regs[nested.reg(arm, False)], nested.logit,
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
        meta_fit_stage2(xp, d, t, n, ptr64(imputed), nested.regs[CAUSAL_REG_CATE0], nested.regs[nested.reg(arm, True)], cfp)
        _ = len(imputed)


def _arms_fit(call: _CallPtr, nested: CausalNested, mk: Int, xp: F32P, d: Int, y: F64P, codes: F64P, n: Int, arms: Int,
              cfp: F32P) raises:
    """THE RUN of an S-learner, or on more than two arms (causal/meta.mojo THE ARMS), into the learner's `arms_words`."""
    if mk == META_S:
        var one = List[LinearSpec]()
        one.append(nested.regs[CAUSAL_REG_MODEL0].copy())
        meta_fit_arms(mk, xp, d, y, codes, n, arms, one, cfp)
        return
    if mk == META_T:
        var specs = List[LinearSpec]()
        for a in range(arms):  # small-loop(the arms' models)
            specs.append(nested.regs[nested.reg(a, False)].copy())
        meta_fit_arms(mk, xp, d, y, codes, n, arms, specs, cfp)
        return
    # the first treatment's learner, then the others', which take the control's outcome model from it: independent fits, over
    # the host's cores when the members allow it
    _x_arm_fit(call, nested, xp, d, y, codes, n, 1, cfp)
    var failures = List[String](length=arms, fill=String(""))
    var fail = failures.unsafe_ptr()

    def later(u: Int) {imm call, imm nested, imm xp, imm d, imm y, imm codes, imm n, imm cfp, imm fail}:
        try:
            _x_arm_fit(call, nested, xp, d, y, codes, n, u + 2, cfp)
        except problem:
            fail[unsafe_offset=u] = String(problem)

    if _together(nested):
        host_parallelize(later, arms - 2, (arms - 2) * n * (64 + 32 * (d + 1)))
    else:
        for u in range(arms - 2):  # driver-loop: over the later treatments' learners (whole fits on the device, or members kept to one thread)
            later(u)
    for u in range(arms):  # small-loop(one failure word a treatment)
        if failures[u].byte_length() > 0:
            raise Error(failures[u])


def _x_arm_fit(call: _CallPtr, nested: CausalNested, xp: F32P, d: Int, y: F64P, codes: F64P, n: Int, j: Int, cfp: F32P) raises:
    """Treatment j's two-arm X-learner, on the control's rows and its own, into its table of the learner's words at `cfp`."""
    var table = 5 * (d + 1)
    var both = rows_where(codes, n, 0.0)
    var controls = len(both)
    both.extend(rows_where(codes, n, Float64(j)))
    var m = len(both)
    var x = List[Float32](length=m * d, fill=0.0)
    gather_rows_f32(xp, d, both, ptr32(x))
    var outcome = List[Float64](length=m, fill=0.0)
    gather_f64(y, both, ptr64(outcome))
    var t = List[Float64](length=controls, fill=0.0)  # the control's rows, then the treatment's
    t.extend(List[Float64](length=m - controls, fill=1.0))
    if j > 1:  # the control's outcome model is every treatment's
        var words = StepWords[DType.float32](cfp)
        for w in range(d + 1):  # small-loop(a model's words)
            words.store((j - 1) * table + w, words.load(w))
    _pair_fit(call, nested, META_X, ptr32(x), d, ptr64(outcome), ptr64(t), m, j, cfp.unsafe_offset((j - 1) * table), j > 1)
    _ = len(x)
    _ = len(outcome)
    _ = len(t)


def _together(nested: CausalNested) -> Bool:
    """Whether whole fits of the learner may run at once on the host's workers: each member it was admitted with may
    (`parallel` is of the CPU route alone). Models of any class are no such member: causal/given_models.mojo
    `models_together` answers for them."""
    var together = nested.logit.parallel or nested.logit.plan.family < 0
    for m in range(len(nested.regs)):  # small-loop(the outcome-model slots; one never admitted is never fitted)
        together = together and (nested.regs[m].parallel or nested.regs[m].plan.family < 0)
    return together


def _meta_fit(slot: _SlotPtr, call: _CallPtr, replicate: Bool = False) raises:
    """fit (bindings/causal_uplift_door.mojo `causal_meta_fit`). `replicate`: of rows drawn from a fit's own, which that fit
    tested."""
    var who = causal_kind_name(slot[].kind)
    var mk = _meta_kind(slot[].kind)
    ref nested = slot[].nested
    nested.refused(CAUSAL_R_CATEGORIES)
    var opts = _Options(call)
    var tails: List[Int] = [0]
    opts.begin(tails)
    var ta = opts.array(0, 1, 2)
    if opts.word(3) != 0.0 and opts.word(3) != Float64(CAUSAL_FORM_BOOTSTRAP):
        # (econml's words, _cate_estimator.py `_get_inference`: a meta-learner's options are bootstrap's alone)
        raise Error("ValueError: " + who + ": Inference option not recognized; valid values are ['bootstrap'] or None")
    if not call[].y.given():
        raise Error("TypeError: " + who + ".fit() missing 1 required positional argument: 'Y'")
    var held_y = List[Float64]()
    var there = _on_slots(call)  # (causal/fit_there.mojo)
    var y_there = MemberLeft(MemberHandoff())
    var y = _Vec(0, 0)
    if there:
        y_there = _outcome_there(call, who, "Y")
        y = _Vec(slot_word(y_there), y_there.slot.rows)
    else:
        y = _vec_view(call[].y, held_y, who, "Y")
    var n = y.n
    if not ta.given:
        raise Error("TypeError: " + who + ".fit() missing 1 required positional argument: 'T'")
    var held_t = List[Float64]()
    var categories = List[Float64]()
    var t = _coded(slot, _keyword_vec(ta, who, "T"), n, who, held_t, categories)
    # WITHOUT X an S-learner reads THE CONSTANT COLUMN in its place; a T- and an X-learner take each arm's rows of X
    var has_x = call[].x.given()
    if not has_x and mk != META_S:
        raise Error("ValueError: " + who + ": X is required")
    var d = 1
    if has_x:
        _x_rows(call[].x, n, who, "X", "outcomes")
        d = call[].x.cols
    var arms = len(categories)
    if _smallest_arm(t, n, arms) < 2:
        raise Error("ValueError: " + who + ": each arm needs at least two rows")
    nested.refused(CAUSAL_R_SPEC)
    if nested.listed > 0 and nested.listed != arms:
        raise Error("ValueError: " + who + (": models and cate_models" if mk == META_X else ": models")
                    + " must be one estimator or one for each treatment, the control's first: got " + String(nested.listed)
                    + " for " + String(arms))
    nested.refused(CAUSAL_R_ADMIT)
    var held_x = List[Float32]()
    var x_at = 0
    if not there:
        x_at = _x32(call[].x, held_x) if has_x else _constant_column(n, held_x)
        if has_x and not replicate:
            _x_tested(call, nested, who, x_at, n, d)
    if nested.nests():
        var up = List[MemberLeft]()
        if there:
            var x = _rows_or_constant(call, n, up)
            x_at = slot_word(x)
            if has_x:
                _x_tested(call, nested, who, x_at, n, d)
        _meta_given(slot, call, mk, x_at, d, has_x, y, t, n, categories)
        _ = len(up)  # read by the fits above
        _ = y_there.slot.given()
        _ = len(held_t)
        _ = len(held_x)
        _ = len(held_y)
        return
    var xp = f32_at(x_at)
    # RUN
    var words = arms_words(mk, d, arms)
    var width = words if mk == META_S else d + 1
    var coefs = List[Float32](length=words, fill=0.0)
    if there:
        var up = List[MemberLeft]()
        var x = _rows_or_constant(call, n, up)
        if has_x and not replicate:
            _x_tested(call, nested, who, slot_word(x), n, d)
        meta_fit_there(call[].route, mk, nested, x, y_there, t.ptr(), arms, ptr32(coefs))
        _ = len(up)  # read by the fits above
    elif arms == 2 and mk != META_S:
        _pair_fit(call, nested, mk, xp, d, y.ptr(), t.ptr(), n, 1, ptr32(coefs), False)
    else:
        _arms_fit(call, nested, mk, xp, d, y.ptr(), t.ptr(), n, arms, ptr32(coefs))
    _ = len(held_t)
    _ = len(held_x)
    _ = len(held_y)
    # PACK
    slot[].scalars = [Float64(d if has_x else 0)]
    slot[].blocks = List[CausalBlock]()
    slot[].blocks.append(CausalBlock(Int(coefs.unsafe_ptr()), MEMBER_F32, words // width, width))
    # lane rt-seq: alive past CausalBlock's copy (freed at the argument, its last use: smoke cfcc7709c5 causal "SLearner
    # effect 4.34669e-41", "TLearner effect nan" read the coefficients from a freed block)
    _ = len(coefs)
    slot[].blocks.append(_f64_block(categories))
    slot[].fitted = True
    slot[].result = List[CausalBlock]()


def _meta_given(slot: _SlotPtr, call: _CallPtr, mk: Int, x: Int, d: Int, has_x: Bool, y: _Vec, t: _Vec, n: Int,
                categories: List[Float64]) raises:
    """The fit of a learner over models of any class (causal/given_models.mojo) into the state, whose rows `_given_kept` puts
    behind the replicates' block. A refused one keeps the previous fit. On slots `x` and `y.address` are their words, and what
    the state keeps of them are copies there."""
    var made = GivenFit()
    try:
        meta_given_fit(call[].route, mk, slot[].nested, x, d, y.ptr(), t.ptr(), n, len(categories), made, call[].crossed,
                       min(y.address, 0))
        if x < 0:
            made.rows_there = member_kept(member_handoff_copy(call[].route, member_word_view(x, n, d)))
            var own = slot_wide_of(call[].route, MemberMatrix(y.address, n, 1, MEMBER_F64))  # (by its word)
            var outcomes = MemberHandoff()
            swap(outcomes, own.slot)
            made.outcomes_there = member_kept(outcomes^)
    except error:
        made.drop()
        raise error^
    if x >= 0:
        made.rows = List[Float32](length=n * d, fill=0.0)
        unsafe_memcpy(dest=made.rows.unsafe_ptr(), src=f32_at(x), count=n * d)
        made.outcomes = List[Float64](length=n, fill=0.0)
        copy64(y.ptr(), n, ptr64(made.outcomes))
    made.codes = List[Float64](length=n, fill=0.0)
    copy64(t.ptr(), n, ptr64(made.codes))
    slot[].given.drop()  # the previous fit's
    swap(slot[].given, made)
    slot[].scalars = [Float64(d if has_x else 0)]
    slot[].blocks = List[CausalBlock]()
    slot[].blocks.append(CausalBlock(0, MEMBER_F32, 0, 0))  # (models_coef_: such models have none)
    slot[].blocks.append(_f64_block(categories))
    slot[].fitted = True
    slot[].result = List[CausalBlock]()


def _given_kept(slot: _SlotPtr):
    """A meta-learner's last three blocks: what models of any class were fitted on, or empty ones. Once a fit."""
    var n = len(slot[].given.codes)
    var d = len(slot[].given.rows) // n if n > 0 else 0
    if len(slot[].given.rows_there) > 0:
        slot[].blocks.append(CausalBlock(slot[].given.rows_there, MEMBER_F32, n, slot[].given.rows_there[0][].slot.cols))
        slot[].blocks.append(CausalBlock(slot[].given.outcomes_there, MEMBER_F64, 1, n))
    else:
        slot[].blocks.append(CausalBlock(Int(ptr32(slot[].given.rows)), MEMBER_F32, n, d))
        slot[].blocks.append(_f64_block(slot[].given.outcomes))
    slot[].blocks.append(_f64_block(slot[].given.codes))
    slot[].given.rows_there = MemberKept()  # (the blocks hold them)
    slot[].given.outcomes_there = MemberKept()
    slot[].given.rows = List[Float32]()
    slot[].given.outcomes = List[Float64]()
    slot[].given.codes = List[Float64]()


def _given_again(slot: _SlotPtr, mut call: MemberCall) raises:
    """The end of an import of a learner over models of any class: they are fitted again on the X, the outcomes and the arms the
    state kept (the same estimators on the same words: the same fit)."""
    ref rows = slot[].blocks[CAUSAL_B_META_ROWS]
    ref outcomes = slot[].blocks[CAUSAL_B_META_OUTCOMES]
    ref codes = slot[].blocks[CAUSAL_B_META_CODES]
    var n = rows.rows
    if (rows.dtype != MEMBER_F32 or outcomes.dtype != MEMBER_F64 or codes.dtype != MEMBER_F64 or outcomes.cols != n
            or codes.cols != n or Float64(rows.cols) != max(slot[].scalars[CAUSAL_S_META_FEATURES], 1.0)
            or not slot[].nested.nests()):
        raise Error("ValueError: this " + causal_kind_name(slot[].kind) + "'s saved state holds arrays that do not agree with "
                    + "each other or with its models")
    var made = GivenFit()
    try:
        meta_given_fit(call.route, _meta_kind(slot[].kind), slot[].nested, rows.address(), rows.cols, f64_at(outcomes.address()),
                       f64_at(codes.address()), n, _arms(slot), made, call.crossed)
    except error:
        made.drop()
        raise error^
    swap(slot[].given, made)


def _given_intervals(slot: _SlotPtr, call: _CallPtr, contrast: _Contrast, xp: Int, n: Int, d: Int, count: Int, kind: Int,
                     alpha: Float64, mean: Bool) raises:
    """effect_interval and ate_interval of a learner over models of any class: each replicate's models are fitted here, on THE
    RESAMPLE's rows of what the state kept, asked and let go: at once over the host's cores, or one after another
    (causal/given_models.mojo WHICH FITS RUN AT ONCE)."""
    var mk = _meta_kind(slot[].kind)
    var fitted = slot[].blocks[CAUSAL_B_META_ROWS].rows
    var columns = slot[].blocks[CAUSAL_B_META_ROWS].cols
    # what a fit on slots kept lies in slots of the state's own: each replicate's rows are drawn there
    var there = len(slot[].blocks[CAUSAL_B_META_ROWS].there) > 0
    var rows_x = MemberHandoff()
    var rows_y = MemberHandoff()
    if there:
        rows_x = slot_named(call[].route, slot[].blocks[CAUSAL_B_META_ROWS].at(), fitted, columns)
        rows_y = slot_named(call[].route, slot[].blocks[CAUSAL_B_META_OUTCOMES].at(), fitted, 1)
    var rows = f32_at(slot[].blocks[CAUSAL_B_META_ROWS].address())
    var arms = _arms(slot)
    var codes = f64_at(slot[].blocks[CAUSAL_B_META_CODES].address())
    var outcomes = f64_at(slot[].blocks[CAUSAL_B_META_OUTCOMES].address())
    var kept = 1 if mean else 1 + count  # one row of effects, written again by each, or everyone's: the fit's own first
    var effects = List[Float64](length=kept * n, fill=0.0)
    var at = Int(ptr64(effects))
    var query = given_query(call[].route, slot[].nested, xp, n, d)  # the rows asked, put on the device once for every replicate
    var asked = query.word
    var estimate = given_effects(call[].route, mk, slot[].nested, slot[].given, asked, n, d, arms, contrast.control,
                                 contrast.treated, mean, at, call[].crossed)
    var reps = List[Float64](length=count, fill=0.0)
    var held = boot_arms(codes, fitted, arms)
    var errors = List[String](length=count, fill=String(""))
    var steps = List[Int](length=count, fill=0)
    var together = models_together(slot[].nested, count)

    def replicate(r: Int) {imm slot, imm call, imm contrast, imm mk, imm rows, imm fitted, imm columns, imm arms, imm codes,
                           imm held, imm outcomes, imm asked, imm n, imm d, imm mean, imm at, imm together, imm there, imm rows_x,
                           imm rows_y, mut reps, mut errors, mut steps}:
        var drawn = boot_rows(codes, fitted, UInt64(0), r, held)
        var x = List[Float32](length=0 if there else fitted * columns, fill=0.0)
        if not there:
            gather_rows_f32(rows, columns, drawn, ptr32(x))
        var y = List[Float64](length=0 if there else fitted, fill=0.0)
        if not there:
            gather_f64(outcomes, drawn, ptr64(y))
        var t = List[Float64](length=fitted, fill=0.0)
        gather_f64(codes, drawn, ptr64(t))
        var own = List[Float64](length=n if mean and together else 0, fill=0.0)  # (a mean's effects, one row a core)
        var into = at + (0 if mean else 8 * (r + 1) * n)
        if len(own) > 0:
            into = Int(ptr64(own))
        var crossed = 0
        var made = GivenFit()
        var own_rows = List[MemberLeft]()  # X's and the outcomes', where they lie in slots
        try:
            var x_at = Int(ptr32(x))
            var y_word = 0
            if there:
                own_rows.append(slot_rows(rows_x, drawn))
                own_rows.append(slot_rows(rows_y, drawn))
                x_at = slot_word(own_rows[0])
                y_word = slot_word(own_rows[1])
            meta_given_fit(call[].route, mk, slot[].nested, x_at, columns, ptr64(y), ptr64(t), fitted, arms, made, crossed, y_word)
            reps[r] = given_effects(call[].route, mk, slot[].nested, made, asked, n, d, arms, contrast.control, contrast.treated, mean,
                                    into, crossed)
        except problem:
            errors[r] = String(problem)
        made.drop()
        steps[r] = crossed
        _ = len(own_rows)
        _ = len(x)
        _ = len(y)
        _ = len(t)
        _ = len(own)

    if together:
        host_parallelize(replicate, count)
    else:
        for r in range(count):  # driver-loop: over the replicates (a learner's whole fit each)
            replicate(r)
            if errors[r].byte_length() > 0:
                break
    _ = query.word  # read through `asked` by every replicate
    for r in range(count):  # small-loop(one failure word a replicate: the first in their order)
        if errors[r].byte_length() > 0:
            raise Error(errors[r])
        call[].crossed += steps[r]
    if mean:
        _boot_interval(slot, ptr64(reps), count, kind, estimate, alpha)
        _ = len(reps)
        _ = len(effects)
        return
    var level = boot_level(count, alpha)
    var lower = _f64_beside(call, xp, n)
    var upper = _f64_beside(call, xp, n)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        boot_intervals(ptr64(effects).unsafe_offset(n), n, count, ptr64(effects), kind, level, f64_at(lower.address()),
                       f64_at(upper.address()))
    else:
        var given: List[Float64] = [level.low_part, level.high_part, level.z]
        var w = Words(DOP_GIVEN_BOOT)
        w.put(n)
        w.put(count)
        w.put(at)
        w.put(kind)
        w.put(level.low)
        w.put(level.high)
        w.put(Int(ptr64(given)))
        w.put(lower.at())
        w.put(upper.at())
        _run(call, w)
        _ = len(given)
    _ = len(effects)
    slot[].result = List[CausalBlock]()
    slot[].result.append(lower^)
    slot[].result.append(upper^)


def _composed(slot: _SlotPtr, contrast: _Contrast, mk: Int) -> Bool:
    """Whether a meta-learner's contrast reads `contrast_words`: any but a two-arm T- or X-learner's treatment over its control,
    whose words answer it as they lie (and a treatment against itself, which reads none)."""
    return not contrast.none() and (mk == META_S or _arms(slot) > 2 or not contrast.first())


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
    if query == CAUSAL_Q_3 or query == CAUSAL_Q_4:
        _effect_interval(slot, call, opts.word_or(2, 0.05), query == CAUSAL_Q_4, contrast)
        return
    var want_mean = query == CAUSAL_Q_1
    var held_x = List[Float32]()
    var n = 0
    var d = 0
    var xp = _rows_of(call, who, "effect", Int(slot[].scalars[CAUSAL_S_META_FEATURES]), held_x, n, d)
    var given = slot[].given.own()  # (causal/given_models.mojo: its fitted models are asked)
    if call[].x.given():
        _x_tested(call, slot[].nested, who, xp, n, d)
    # the effects written in the RESULT block itself (audit-misc: no copy per call); in a slot where X lies in one
    var eff = _f64_beside(call, 0 if contrast.none() else xp, n)
    var cp = Int(slot[].blocks[CAUSAL_B_META_COEF].data.unsafe_ptr())
    var ek = mk
    var pair = List[Float32]()
    if not given and _composed(slot, contrast, mk):
        ek = contrast_kind(mk, contrast.control, contrast.treated)
        pair = List[Float32](length=meta_rows(ek) * meta_width(ek, d), fill=0.0)
        contrast_words(f32_at(cp), mk, d, _arms(slot), contrast.control, contrast.treated, ptr32(pair))
        cp = Int(ptr32(pair))
    var mean = Float64(0.0)
    if given and not contrast.none():
        mean = given_effects(call[].route, mk, slot[].nested, slot[].given, xp, n, d, _arms(slot), contrast.control,
                             contrast.treated, want_mean, eff.at(), call[].crossed)
    elif not contrast.none():  # (a treatment against itself has the effect 0, as the block is made)
        mean = _effect_rows_call(call, ek, xp, d, n, cp, want_mean, eff.at(), False, ek)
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
    var staged = dr and slot[].final.own()
    var count = Int(opts.word(at + 1))
    if count < 1:
        raise Error("ValueError: " + who + ": n_bootstrap_samples must be at least 1, got " + String(count))
    if slot[].given.own():  # (`_given_intervals` fits its replicates when an interval is asked)
        slot[].scalars.append(opts.word(at + 2) + 1.0)
        slot[].blocks.append(_f64_rows(List[Float64](length=count, fill=0.0), count))
        slot[].fitted = True
        return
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
    var d = call[].x.cols if call[].x.given() else 0
    var held_x = List[Float32]()
    # a fit on slots draws each replicate's rows there (`replicate`), by numbers drawn from the treatment
    var there = _on_slots(call)
    var up = List[MemberLeft]()
    var rows_x = MemberHandoff()
    var rows_y = MemberHandoff()
    var rows_w = MemberHandoff()
    var y = _Vec(0, 0)
    var xp = 0
    if there:
        up.append(_outcome_there(call, who, "Y"))
        rows_y = slot_named(call[].route, slot_word(up[0]), up[0].slot.rows, 1)
        y = _Vec(slot_word(rows_y), rows_y.rows)
        if d > 0:
            rows_x = _rows_there(call, up)
        if call[].weights.data < 0:
            rows_w = slot_named(call[].route, call[].weights.data, y.n, 1)
        elif call[].weights.given():
            up.append(slot_f32_input(call[].route, f32_at(call[].weights.data), y.n, 1))
            rows_w = slot_named(call[].route, slot_word(up[len(up) - 1]), y.n, 1)
    else:
        y = _vec_view(call[].y, held_y, who, "Y")
        xp = _x32(call[].x, held_x) if d > 0 else 0
    var n = y.n
    var seed = UInt64(seed_of_word(slot[].params[CAUSAL_W_DR_SEED])) if dr else UInt64(0)
    var held_t = List[Float64]()
    var categories = List[Float64]()
    var t = _coded(slot, _keyword_vec(ta, who, "T"), n, who, held_t, categories)
    var arms = len(categories)
    var treatments = arms - 1
    # the constructor's words with the categories this fit found, so no replicate looks for them again
    var params = List[Float64]()
    var named = _categories_at(slot[].kind)
    for w in range(named):  # small-loop(the state's few NEW words)
        params.append(slot[].params[w])
    params.append(Float64(arms))
    params.extend(categories.copy())
    var model = 0 if staged else d  # the coefficients a DRLearner's replicate keeps of each treatment's model
    var width = (treatments * (3 + model) if dr
                 else slot[].blocks[CAUSAL_B_META_COEF].rows * slot[].blocks[CAUSAL_B_META_COEF].cols)
    var outcomes = CausalBlock()
    if staged:
        outcomes.dtype = MEMBER_F32
        outcomes.data = List[UInt8](length=4 * count * treatments * n, fill=UInt8(0))
        outcomes.rows = count
        outcomes.cols = treatments * n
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
    var held = boot_arms(t.ptr(), n, arms)

    def replicate(r: Int) {imm slot, imm call, imm at, imm dr, imm t, imm wa, imm ga, imm y, imm n, imm d, imm xp, imm seed,
                           imm width, imm kept, imm kept_at, imm fail, imm words, imm total, imm weights_at, imm staged, imm model,
                           imm outcomes_at, imm held, imm treatments, imm params, imm there, imm rows_x, imm rows_y, imm rows_w}:
        try:
            var rows = boot_rows(t.ptr(), n, seed, r, held)
            var own_rows = List[MemberLeft]()  # X's, the outcomes' and the weights', where they lie in slots
            var x = List[Float32](length=0 if there else n * d, fill=0.0)
            if d > 0 and not there:
                gather_rows_f32(f32_at(xp), d, rows, ptr32(x))
            var outcome = List[Float64](length=0 if there else n, fill=0.0)
            if not there:
                gather_f64(y.ptr(), rows, ptr64(outcome))
            var weights = List[Float32](length=n if weights_at != 0 and not there else 0, fill=0.0)
            if weights_at != 0 and not there:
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
            made.params = params.copy()
            made.nested = slot[].nested.copy()
            var again = MemberCall(call[].route)
            if there:
                own_rows.append(slot_rows(rows_y, rows))
                again.y = MemberMatrix(slot_word(own_rows[0]), n, 1, MEMBER_F64)
                if d > 0:
                    own_rows.append(slot_rows(rows_x, rows))
                    again.x = MemberMatrix(slot_word(own_rows[1]), n, d)
                if weights_at != 0:
                    own_rows.append(slot_rows(rows_w, rows))
                    again.weights = MemberMatrix(slot_word(own_rows[len(own_rows) - 1]), n, 1)
            else:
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
                _dr_fit(sp, cp, not staged, True)
                var ates = StepFloat64s(f64_at(made.blocks[CAUSAL_B_DR_ATE].address()))
                var atts = StepFloat64s(f64_at(made.blocks[CAUSAL_B_DR_ATT].address()))
                var intercepts = StepFloat64s(f64_at(made.blocks[CAUSAL_B_DR_INTERCEPT].address()))
                for j in range(treatments):  # small-loop(the treatments)
                    kept.store(r * width + j, ates.load(j))
                    kept.store(r * width + treatments + j, atts.load(j))
                    kept.store(r * width + 2 * treatments + j, intercepts.load(j))
                if model > 0:
                    member_convert(made.blocks[CAUSAL_B_DR_COEF].address(), MEMBER_F32, model, into + 24 * treatments, MEMBER_F64,
                                   treatments, model, False)
                if staged and there:
                    # (every replicate's are kept on the host, count x treatments x n words of the saved state: rounded there,
                    # then home once a replicate, counted)
                    var told = MemberLeft(member_handoff_floats(call[].route, slot_named(
                        call[].route, made.blocks[CAUSAL_B_DR_PSEUDO].at(), treatments * n, 1)))
                    var home = member_handoff_home(call[].route, told.slot.view())
                    _ = told.slot.given()  # read by the download above
                    unsafe_memcpy(dest=f32_at(outcomes_at + 4 * r * treatments * n), src=ptr32(home), count=treatments * n)
                    _ = len(home)
                elif staged:
                    to_f32(f64_at(made.blocks[CAUSAL_B_DR_PSEUDO].address()), treatments * n,
                           f32_at(outcomes_at + 4 * r * treatments * n))
            else:
                _meta_fit(sp, cp, True)
                member_convert(made.blocks[CAUSAL_B_META_COEF].address(), MEMBER_F32, width, into, MEMBER_F64, 1, width, False)
            _ = again.param_count  # each read through its address by the fit above
            _ = len(own_rows)
            _ = len(x)
            _ = len(outcome)
            _ = len(weights)
            _ = len(given)
        except problem:
            fail[unsafe_offset=r] = String(problem)

    if _together(slot[].nested) and (not slot[].nested.nests() or models_together(slot[].nested, count)):
        host_parallelize(replicate, count, count * n * (64 + 32 * (d + 1)))
    else:
        for r in range(count):  # driver-loop: over the replicates (whole fits on the device, or members kept to one thread)
            replicate(r)
    for r in range(count):  # small-loop(one failure word a replicate)
        if failures[r].byte_length() > 0:
            raise Error(failures[r])
    _ = len(held_y)
    _ = len(held_x)
    _ = len(up)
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


def _boot_column(slot: _SlotPtr, estimate_of: Int, estimate: Float64, alpha: Float64, contrast: _Contrast) raises:
    """DRLearner's interval of a kept estimate's contrast, `estimate`: `estimate_of` 0 the ATE, 1 the ATT, 2 the one effect of a
    fit without X, each replicate's `treatments` words of it one after another."""
    ref held = slot[].blocks[CAUSAL_B_DR_BOOT]
    var src = StepFloat64s(f64_at(held.address()))
    var first = estimate_of * (_arms(slot) - 1)
    var reps = List[Float64](length=held.rows, fill=0.0)
    for r in range(held.rows if not contrast.none() else 0):  # small-loop(the replicates: a word or two each)
        var at = r * held.cols + first
        if contrast.two():
            reps[r] = src.load(at + contrast.treated - 1) - src.load(at + contrast.control - 1)
        else:
            reps[r] = _signed(contrast.turn(), src.load(at + contrast.model()))
    _boot_interval(slot, ptr64(reps), len(reps), Int(slot[].scalars[CAUSAL_S_DR_BOOT]) - 1, estimate, alpha)
    _ = len(reps)


def _final_stage(nested: CausalNested, has_x: Bool, x: Int, n: Int, d: Int, outcome: F64P, treatments: Int, weights: Int,
                 mut made: FinalFit, mut coef: List[Float32]) raises:
    """DRLearner's final stage with a model_final or a featurizer of its own (causal/final_model.mojo) on the n x d float32 rows
    at `x`, which outlive `made`: the featurizer (where they are X: `has_x`), then each treatment's final model, or with none
    given its least squares, whose words go to `coef` (the coefficients, then the intercept). `outcome`: n pseudo-outcomes a
    treatment. The caller frees `made`, on a refusal too."""
    var features = x
    made.columns = d
    if nested.featurizer != 0 and has_x:
        features = made.featurize(nested.featurizer, x, n, d)
    if nested.final != 0:
        made.fit(nested.final, features, n, made.columns, outcome, treatments, weights)
        return
    coef = dr_final_fits(f32_at(features), n, made.columns, outcome, treatments, nested.regs[CAUSAL_REG_FINAL], weights)


def _final_predict(call: _CallPtr, nested: CausalNested, made: FinalFit, contrast: _Contrast, coef: List[Float32], xp: Int, n: Int,
                   d: Int, dst: Int) raises:
    """What a final stage as fitted answers a contrast with at the n rows at `xp`, by the models `_dr_words` names in its order:
    n float32 words each at `dst`. `coef`: with no model_final, every treatment's coefficients and intercept."""
    var x = xp
    var columns = d
    var featured = List[Float32]()
    var featured_there = MemberLeft(MemberHandoff())
    if made.featurizer != 0 and xp < 0:  # (the rows of a slot: the featurizer's answer is one)
        featured_there = final_features_there(call[].route, nested.featurizer, made.featurizer, xp, n, d, columns)
        x = slot_word(featured_there)
    elif made.featurizer != 0:
        featured = final_features(nested.featurizer, made.featurizer, xp, n, d, columns)
        x = Int(ptr32(featured))
    if len(made.models) > 0:
        _final_answers(nested, made, contrast, x, n, columns, dst)
    else:
        var eff = List[Float64](length=n, fill=0.0)
        for side in range(2 if contrast.two() else 1):  # driver-loop: over the one or two treatments' models
            var j = contrast.control - 1 if contrast.two() and side == 0 else contrast.model()
            _ = _effect_rows_call(call, _EF_LINEAR, x, columns, n, Int(ptr32(coef)) + 4 * j * (columns + 1), False,
                                  Int(ptr64(eff)), True, 0)
            to_f32(ptr64(eff), n, f32_at(dst + 4 * side * n))  # (float32 decisions, widened: exact)
        _ = len(eff)
    _ = len(featured)
    _ = featured_there.slot.given()


def _final_intervals(slot: _SlotPtr, call: _CallPtr, contrast: _Contrast, xp: Int, n: Int, d: Int, count: Int,
                     mut effects: List[Float32]) raises:
    """What the fit and each of its `count` replicates answer a contrast with at the n rows at `xp` (`_final_predict`), n float32
    words each, 2 n of two treatments: a replicate's
    final stage is fitted here, on THE RESAMPLE's rows of the X the state kept and its own pseudo-outcomes, and dropped. The
    fits are independent: over the host's cores where the estimators allow it, else one after another."""
    ref nested = slot[].nested
    ref rows = slot[].blocks[CAUSAL_B_DR_ROWS]
    ref treated = slot[].blocks[CAUSAL_B_DR_TREATED]
    var fitted = rows.rows
    var has_x = slot[].scalars[CAUSAL_S_DR_FEATURES] != 0.0
    var x_at = rows.address()
    var t_at = treated.address()
    var y_at = slot[].blocks[CAUSAL_B_DR_OUTCOMES].address()
    var w_at = slot[].blocks[CAUSAL_B_DR_WEIGHTS].address() if slot[].blocks[CAUSAL_B_DR_WEIGHTS].rows > 0 else 0
    # what a fit on slots kept lies in slots of the state's own: each replicate's rows are drawn there
    var there = len(rows.there) > 0
    var rows_x = MemberHandoff()
    var rows_w = MemberHandoff()
    if there:
        rows_x = slot_named(call[].route, rows.at(), fitted, rows.cols)
        if slot[].blocks[CAUSAL_B_DR_WEIGHTS].rows > 0:
            rows_w = slot_named(call[].route, slot[].blocks[CAUSAL_B_DR_WEIGHTS].at(), fitted, 1)
    var seed = UInt64(seed_of_word(slot[].params[CAUSAL_W_DR_SEED]))
    var arms = _arms(slot)
    var treatments = arms - 1
    var words = (2 if contrast.two() else 1) * n
    effects = List[Float32](length=(count + 1) * words, fill=0.0)
    var into = Int(ptr32(effects))
    var own = List[Float32]()  # every treatment's least-squares words, where no model_final was given
    if len(slot[].final.models) == 0:
        for j in range(treatments):  # small-loop(the treatments)
            own.extend(_dr_words(f32_at(slot[].blocks[CAUSAL_B_DR_COEF].address()),
                                 f64_at(slot[].blocks[CAUSAL_B_DR_INTERCEPT].address()),
                                 Int(slot[].scalars[CAUSAL_S_DR_COLUMNS]), _Contrast(0, j + 1)))
    _final_predict(call, nested, slot[].final, contrast, own, xp, n, d, into)
    var failures = List[String](length=count, fill=String(""))
    var fail = failures.unsafe_ptr()
    var held = boot_arms(f64_at(t_at), fitted, arms)

    def replicate(r: Int) {imm slot, imm call, imm contrast, imm fitted, imm x_at, imm t_at, imm y_at, imm w_at, imm seed, imm into,
                           imm fail, imm xp, imm n, imm d, imm held, imm treatments, imm words, imm has_x, imm there, imm rows_x,
                           imm rows_w}:
        ref models = slot[].nested
        var made = FinalFit()
        try:
            var drawn = boot_rows(f64_at(t_at), fitted, seed, r, held)
            if there:
                var own_x = slot_rows(rows_x, drawn)
                var own_w = MemberLeft(MemberHandoff())
                if rows_w.given():
                    own_w = slot_rows(rows_w, drawn)
                # (the replicates' pseudo-outcomes are words of the saved state, on the host: up once a replicate)
                var targets = slot_f32_input(call[].route, f32_at(y_at + 4 * r * treatments * fitted), treatments * fitted, 1)
                var words_of = List[Float32]()
                try:
                    _stage_there(call[].route, models, has_x, own_x.slot, targets, treatments, own_w.slot, made, words_of)
                    _final_predict(call, models, made, contrast, words_of, xp, n, d, into + 4 * (r + 1) * words)
                finally:
                    made.free(models.final, models.featurizer)
                _ = own_x.slot.given()  # each read through its word by the fits above
                _ = own_w.slot.given()
                _ = targets.slot.given()
                return
            var x = List[Float32](length=fitted * d, fill=0.0)
            gather_rows_f32(f32_at(x_at), d, drawn, ptr32(x))
            var weights = List[Float32](length=fitted if w_at != 0 else 0, fill=0.0)
            if w_at != 0:
                gather_rows_f32(f32_at(w_at), 1, drawn, ptr32(weights))
            var outcome = List[Float64](length=treatments * fitted, fill=0.0)
            member_convert(y_at + 4 * r * treatments * fitted, MEMBER_F32, 1, Int(ptr64(outcome)), MEMBER_F64,
                           treatments * fitted, 1, False)
            var coef = List[Float32]()
            try:
                _final_stage(models, has_x, Int(ptr32(x)), fitted, d, ptr64(outcome), treatments,
                             Int(ptr32(weights)) if w_at != 0 else 0, made, coef)
                _final_predict(call, models, made, contrast, coef, xp, n, d, into + 4 * (r + 1) * words)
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
        host_parallelize(replicate, count, count * treatments * (fitted + n) * (64 + 32 * (d + 1)))
    else:
        for r in range(count):  # driver-loop: over the replicates (a fit on the device, or one kept to one thread)
            replicate(r)
    for r in range(count):  # small-loop(one failure word a replicate)
        if failures[r].byte_length() > 0:
            raise Error(failures[r])


def _effect_interval(slot: _SlotPtr, call: _CallPtr, alpha: Float64, mean: Bool, contrast: _Contrast) raises:
    """effect_interval(X), or (`mean`) ate_interval(X), of a contrast: the effects of the fit and of every replicate, then each
    row's interval, on the call's column."""
    var who = causal_kind_name(slot[].kind)
    var dr = slot[].kind == CAUSAL_KIND_DR
    if not slot[].fitted:
        raise _not_fitted(who)
    var kind = Int(slot[].scalars[CAUSAL_S_DR_BOOT if dr else CAUSAL_S_META_BOOT]) - 1
    if kind < BOOT_PIVOT:
        raise Error("AttributeError: " + who + ": " + ("ate_interval" if mean else "effect_interval")
                    + " needs fit(..., inference='bootstrap')")
    var features = Int(slot[].scalars[CAUSAL_S_DR_FEATURES if dr else CAUSAL_S_META_FEATURES])
    if features == 0 and dr and not slot[].final.own() and not call[].x.given():  # its one effect is a kept estimate
        _boot_column(slot, 2, _between(slot, contrast, CAUSAL_B_DR_INTERCEPT), alpha, contrast)
        return
    var held_x = List[Float32]()
    var n = 0
    var d = 0
    var xp = _rows_of(call, who, "ate_interval" if mean else "effect_interval", features, held_x, n, d)
    ref held = slot[].blocks[CAUSAL_B_DR_BOOT if dr else CAUSAL_B_META_BOOT]
    ref fitted = slot[].blocks[CAUSAL_B_DR_COEF if dr else CAUSAL_B_META_COEF]
    var count = held.rows
    if contrast.none():  # (a treatment against itself)
        _ = boot_level(count, alpha)  # (it refuses a level outside (0, 1))
        slot[].result = List[CausalBlock]()
        slot[].result.append(_f64_out(1 if mean else n))
        slot[].result.append(_f64_out(1 if mean else n))
        return
    if call[].x.given():
        _x_tested(call, slot[].nested, who, xp, n, d)
    if slot[].given.own():
        _given_intervals(slot, call, contrast, xp, n, d, count, kind, alpha, mean)
        _ = len(held_x)
        return
    var mk = META_T if dr else _meta_kind(slot[].kind)
    var staged = dr and slot[].final.own()
    var coefs = List[Float32]()
    if staged:
        # what the fit's own final stage answers at the n rows, then each replicate's
        _final_intervals(slot, call, contrast, xp, n, d, count, coefs)
    elif dr:
        # the words of the fit's final models that answer the contrast, then each replicate's, float32 as fitted
        var treatments = _arms(slot) - 1
        coefs = _dr_words(f32_at(fitted.address()), f64_at(slot[].blocks[CAUSAL_B_DR_INTERCEPT].address()), d, contrast)
        var each = List[Float32](length=treatments * d, fill=0.0)
        for r in range(count):  # small-loop(the replicates: a model's few words each)
            var row = held.address() + 8 * r * held.cols
            to_f32(f64_at(row + 24 * treatments), treatments * d, ptr32(each))
            coefs.extend(_dr_words(ptr32(each), f64_at(row + 16 * treatments), d, contrast))
        _ = len(each)
    else:
        # the fit's coefficient words, then each replicate's, float32 as fitted
        var table = held.cols
        coefs = List[Float32](length=(count + 1) * table, fill=0.0)
        var first = Int(ptr32(coefs))
        member_convert(fitted.address(), MEMBER_F32, table, first, MEMBER_F32, 1, table, False)
        to_f32(f64_at(held.address()), count * table, f32_at(first + 4 * table))
        if _composed(slot, contrast, mk):
            var ek = contrast_kind(mk, contrast.control, contrast.treated)
            var pair = meta_rows(ek) * meta_width(ek, d)
            var made = List[Float32](length=(count + 1) * pair, fill=0.0)
            for r in range(count + 1):  # small-loop(the learner and its replicates: a model's few words each)
                contrast_words(ptr32(coefs).unsafe_offset(r * table), mk, d, _arms(slot), contrast.control, contrast.treated,
                               ptr32(made).unsafe_offset(r * pair))
            swap(coefs, made)
            mk = ek
    var words = len(coefs) // (count + 1)  # one model's, or its predictions
    var at = Int(ptr32(coefs))
    var ef = mk
    if dr:
        ef = _given_kind(contrast) if staged else _linear_kind(contrast)
    if mean:
        var means = List[Float64](length=count + 1, fill=0.0)  # the fit's, then each replicate's
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var eff = List[Float64](length=n, fill=0.0)
            for r in range(count + 1):  # driver-loop: over the fitted models
                means[r] = _model_effects(call, ef, xp, d, n, at + 4 * r * words, n, True, Int(ptr64(eff)), mk)
            _ = len(eff)
        else:
            var w = Words(DOP_EFFECT_MEANS)
            w.put(ef)
            w.put(0 if staged else xp)
            w.put(0 if staged else d)
            w.put(n)
            w.put(at)
            w.put(words)
            w.put(count + 1)
            w.put(Int(ptr64(means)))
            _run(call, w)
        _boot_interval(slot, ptr64(means).unsafe_offset(1), count, kind, means[0], alpha)
        _ = len(means)
    else:
        var level = boot_level(count, alpha)
        var lower = _f64_beside(call, xp, n)
        var upper = _f64_beside(call, xp, n)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            # blocks of rows, so the replicates' effects never hold more than 256 MiB
            var most = max(min(n, (1 << 25) // count), 1)
            var reps = List[Float64](length=count * most, fill=0.0)
            var eff = List[Float64](length=most, fill=0.0)
            for first in range(0, n, most):  # driver-loop: over the blocks of rows
                var m = min(most, n - first)
                var x = xp + 4 * first * d
                var own = at + (4 * first if staged else 0)
                _ = _model_effects(call, ef, x, d, m, own, n, False, Int(ptr64(eff)), mk)
                for r in range(count):  # driver-loop: over the replicates' fitted models
                    _ = _model_effects(call, ef, x, d, m, own + 4 * (r + 1) * words, n, False,
                                       Int(ptr64(reps)) + 8 * r * m, mk)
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
            w.put(lower.at())
            w.put(upper.at())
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
        ref answer = slot[].result[j]
        if call.dst.home == MEMBER_HOME_HANDOFF and len(answer.there) > 0:  # a caller that keeps answers there: the slot
            call.dst = answer.there[0][].slot.view()
        else:
            answer.bring()
            call.dst = answer.view()
    elif block >= MEMBER_BLOCK_FAMILY and block < MEMBER_BLOCK_FAMILY + len(slot[].blocks):
        var i = block - MEMBER_BLOCK_FAMILY
        if (not by_index and slot[].kind == CAUSAL_KIND_MATCH and i == CAUSAL_B_M_ATT
                and slot[].blocks[i].rows == 0):
            raise _no_attribute(who, "att_")  # Python sets att_ only on a call with an outcome
        slot[].blocks[i].bring()  # (an attribute, a saved block: numbers)
        call.dst = slot[].blocks[i].view()
    elif not by_index and (block == MEMBER_BLOCK_FAMILY + CAUSAL_HELD_MODELS or block == MEMBER_BLOCK_FAMILY + CAUSAL_HELD_FEATURIZER):
        _held_models(slot, block == MEMBER_BLOCK_FAMILY + CAUSAL_HELD_FEATURIZER, who)
        call.dst = MemberMatrix(Int(slot[].held.unsafe_ptr()), len(slot[].held) // 2, 2, MEMBER_I64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member has no fitted block " + String(block))
    call.block = block
    call.out_cols = count


def _held_models(slot: _SlotPtr, featurizer: Bool, who: String) raises:
    """The [clone, state] words of the fitted models the learner holds into `held` (core/nested_start.mojo `causal_held_pairs`): a
    meta-learner's of any class, a DRLearner's model_final, one a treatment, or its featurizer. A learner over linear models holds
    none: its attribute is coef_ or models_coef_, and models_ is one it has not. Once per read of the attribute."""
    var words = List[Int64]()
    if slot[].kind == CAUSAL_KIND_DR:
        if featurizer:
            if slot[].final.featurizer != 0:
                words.append(Int64(slot[].nested.featurizer))
                words.append(Int64(slot[].final.featurizer))
        else:
            for j in range(len(slot[].final.models)):  # small-loop(the treatments)
                words.append(Int64(slot[].nested.final))
                words.append(Int64(slot[].final.models[j]))
    elif not featurizer:
        for m in range(len(slot[].given.models)):  # small-loop(the learner's models)
            words.append(Int64(0))
            words.append(Int64(slot[].given.models[m]))
    if len(words) == 0:
        var name = String("featurizer_") if featurizer else String("models_")
        raise _no_attribute(who, String("models_final_") if slot[].kind == CAUSAL_KIND_DR and not featurizer else name)
    slot[].held = words^


def _import(slot: _SlotPtr, mut call: MemberCall) raises:
    """Copy one block in (a fitted state rebuilt from its blocks: a load, set_params' carry); MEMBER_IMPORT_DONE
    completes the state: its scalars and every array of its kind present."""
    var who = causal_kind_name(slot[].kind)
    var x = call.x
    var blocks = _block_count(slot[].kind)
    slot[].final.free(slot[].nested.final, slot[].nested.featurizer)  # a fit's own, before the rows it may borrow
    slot[].given.drop()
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
    for i in range(len(slot[].blocks)):  # small-loop(the kind's few arrays: one a fit on slots left there and no block replaced)
        slot[].blocks[i].bring()
    if slot[].kind == CAUSAL_KIND_DR and slot[].blocks[CAUSAL_B_DR_ROWS].rows > 0:
        _final_again(slot)
    if _is_learner(slot[].kind) and slot[].blocks[CAUSAL_B_META_ROWS].rows > 0:
        _given_again(slot, call)
    slot[].fitted = True


def _final_again(slot: _SlotPtr) raises:
    """The end of an import of a DRLearner with a final stage of its own: the stage fitted again on the X, the pseudo-outcomes
    and the weights the state kept (the same estimators on the same words: the same fit)."""
    ref rows = slot[].blocks[CAUSAL_B_DR_ROWS]
    ref weights = slot[].blocks[CAUSAL_B_DR_WEIGHTS]
    ref outcome = slot[].blocks[CAUSAL_B_DR_PSEUDO]
    var treatments = _arms(slot) - 1
    var features = slot[].scalars[CAUSAL_S_DR_FEATURES]
    if (rows.dtype != MEMBER_F32 or outcome.dtype != MEMBER_F64 or treatments < 1
            or outcome.rows * outcome.cols != treatments * rows.rows or Float64(rows.cols) != max(features, 1.0)
            or (weights.rows > 0 and (weights.dtype != MEMBER_F32 or weights.rows * weights.cols != rows.rows))):
        raise Error("ValueError: this DRLearner's saved state holds arrays of lengths that do not agree")
    var made = FinalFit()
    var coef = List[Float32]()
    try:
        _final_stage(slot[].nested, features != 0.0, rows.address(), rows.rows, rows.cols, f64_at(outcome.address()), treatments,
                     weights.address() if weights.rows > 0 else 0, made, coef)
    except error:
        made.free(slot[].nested.final, slot[].nested.featurizer)
        raise error^
    slot[].scalars[CAUSAL_S_DR_COLUMNS] = Float64(made.columns)
    slot[].blocks[CAUSAL_B_DR_INTERCEPT] = _f64_block(_final_intercepts(coef, treatments, made.columns))
    slot[].blocks[CAUSAL_B_DR_COEF] = _final_coefficients(coef, treatments, made.columns)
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
    var held = nested.copy()  # (it names the same estimators)
    try:
        if call[].param_count < _words_of(kind):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + causal_kind_name(kind) + " member takes " + String(_words_of(kind)) + " words")
        call[].state = _mint(kind, words, call[].param_count, nested^)
    except error:  # no state holds its estimators: let go here
        held.let_go()
        raise error^


def _takes_host_rows(slot: _SlotPtr, weighted: Bool) raises -> Bool:
    """Whether a learner's fit runs nested estimators that take host rows (causal/fit_there.mojo MODELS OF ANY CLASS): one model
    that does not read its rows, its targets or, `weighted`, its weights in a slot, or a DRLearner's final model or featurizer
    that does not. An IPWEstimator's one classifier is fitted on X and the arms alone, so one that reads a slot reads X there."""
    ref nested = slot[].nested
    if slot[].kind == CAUSAL_KIND_IPW:
        return nested.nests() and not given_read_slots(nested)
    if nested.nests() and not given_fits_there(nested, weighted):
        return True
    return (nested.final != 0 or nested.featurizer != 0) and not final_fits_there(nested.final, nested.featurizer, weighted)


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    var kind = slot[].kind
    var home = List[List[Float32]]()
    if _on_slots(call) and _takes_host_rows(slot, call[].weights.given()):
        _home(call, home)
    _fit_kind(slot, call, kind)
    _ = len(home)  # read through their addresses by the fit


def _fit_kind(slot: _SlotPtr, call: _CallPtr, kind: Int) raises:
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
        _given_kept(slot)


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
        call[].reads = MEMBER_READS_RESULT_THERE | MEMBER_READS_Y_WIDE | MEMBER_READS_Y_ALONE
        if call[].state == 0:
            return _CAPABILITIES
        var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        var kind = held[].kind
        var mask = _capabilities(kind, held[].searches)
        if kind != CAUSAL_KIND_MATCH and member_handoff_route(call[].route):
            # a fit reads X, the outcome and DRLearner's weights there (lane w1178; causal/fit_there.mojo)
            mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT
            if kind == CAUSAL_KIND_DR:
                mask |= MEMBER_DEVICE_W_FIT
            # predict reads X from a hand-off slot (lane w833; causal/device.mojo `up32`, device_dr.mojo `_up32`), the
            # learners' as their query 2; a DRLearner whose own final stage takes host rows does not
            if kind == CAUSAL_KIND_PROPENSITY or _is_learner(kind) or (kind == CAUSAL_KIND_DR and held[].final_there):
                mask |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY
        return mask
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        var gone = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        gone.final.free(gone.nested.final, gone.nested.featurizer)
        gone.given.drop()
        gone.nested.let_go()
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
        var handed = MemberHanded(_CallPtr(unsafe_from_address=address), operation, "CAUSAL", False, True)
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
