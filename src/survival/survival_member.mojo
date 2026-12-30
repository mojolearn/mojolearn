# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SURVIVAL FAMILY AS A MEMBER (family 44 SURVIVAL; lane N-SURV, pass 3 wave 1, 2026-12-06; docs/plans/
C_LIBRARY_PASS3_SPEC.md 5.1, 7.1 row N-SURV): `KaplanMeierFitter` (kind 0) and `CoxPHFitter` (kind 1) through the
member ABI (core/member_abi.mojo), so the C library (and every adapter over it) serves what the Python package does.

ONE BODY. The fits and reads are the Python doors' RUN, unchanged: one typed request of survival/run.mojo
(`KmFitRequest`, `KmAtRequest`, `CoxFitRequest`, `CoxPredictRequest`) run on the host column (`run_host`) or the
survival GPU image's typed table (survival/native_entry.mojo `survival_native_v1`, the route's `entry` on a GPU
column: core/member_route_rows_surv.mojo); the per-coefficient statistics are survival/cox_door_run.mojo's. What the
doors decided on Python objects (bindings/survival_native_door.mojo `survival_km_fit` / `survival_km_at`,
bindings/survival_cox_door.mojo `cox_fit_admit` / `cox_fit_pack` / `survival_cox_predict`) is made here on typed
words, in the doors' order and words (`_km_fit`, `_km_at`, `_cox_admit`, `surv_cox_fit`, `_cox_predict`); the Python
doors switch to these bodies in the Python pass (C_LIBRARY_PASS3_SPEC.md 7.4). Same requests on the same words: the
same bits as the Python path on the same column. The survx member (survx/survx_member.mojo) runs its Fine-Gray and
cause-specific Cox fits through `surv_cox_admit_data` / `surv_cox_fit` / `surv_penalties` here (one Cox body).

THE INPUTS (core/schema/survival.json): float64, as the doors admit them (`admit_family_f64`). Every kind reads X
and y AS GIVEN (its capabilities carry survival/surv_member_words.mojo SURV_AS_GIVEN: the door neither casts nor
admits them) and reads them here as dense row-major float64 (`surv_cast_f64`: no copy of a float64 row-major view;
any other numeric view widened once), so the values, and the event times' ties, are the caller's (audit-p3-n-surv:
the lane's float64 cast in the door, its SHARED NEED R1-2, became this opt-in to the one AS GIVEN mechanism). y is the
durations (n x 1; one value, or the column of a vector: Python's `_vec` refuses an (1, n) row); every other array is
a method keyword packed into the call's option words (the array form, survival/surv_member_words.mojo SURV_FORM_*),
float64 exactly, or a TEXT value's bytes (labels: strata, cluster; texts: label, ci_labels).

NEW WORDS: KaplanMeierFitter [0] kind 0, [1] alpha, [2] ci_transform (survival/km.mojo KM_CI_*), [3] label given,
[4] its byte count; then label's bytes. CoxPHFitter [0] kind 1, [1] alpha, [2] ties (survival/cox.mojo COX_EFRON 0 /
COX_BRESLOW 1), [3] l1_ratio, [4] penalizer (a number), [5] penalizer's form, [6] its array count, [7] strata given,
[8] its count (minus the byte count of TEXT labels), [9] the baseline (survival/cox_baseline.mojo COX_BASELINE_*),
[10] n_baseline_knots (0: None), [11] knots' count, [12] breakpoints' count, [13] breakpoints given, [14] knots given;
then the knots, the breakpoints, strata's labels and penalizer's array (the parameter order).

THE OPTION WORDS of each method (core/schema/survival.json, the index is the pack word):
  KaplanMeierFitter.fit: [0] event_observed count, [1] timeline form, [2] count, [3] entry form, [4] count, [5]
    weights form, [6] count, [7] alpha form, [8] alpha, [9] label given, [10] its byte count, [11] ci_labels given,
    [12] its byte count, [13] event_observed form (the HIGHEST word: the first array param writes it before any array
    is appended); arrays: event_observed, timeline, entry, label, ci_labels, weights. Reads
    (survival_function_at_times, cumulative_density_at_times, predict): [0] interpolate.
  CoxPHFitter.fit: [0] event_observed count, [1] strata given, [2] count, [3] weights form, [4] count, [5] cluster
    given, [6] count, [7] initial_point form, [8] count, [9] timeline form, [10] count, [11] entry form, [12] count,
    [13..17] fit_options (survival/surv_member_words.mojo), [18] robust, [19] event_observed form; arrays in that order.
  CoxPHFitter predictions: [0] strata count, [1] strata form (predict_partial_hazard, _log_, _median, _expectation);
    predict_percentile [0] strata count, [1] strata form, [2] p; the curves [0] times count, [1] times value, [2]
    strata form, [3] strata count, [4] times form. compute_residuals (task T17): [0] event_observed count, [1] kind
    (survival/cox.mojo COX_RESID_*), [2] strata form, [3] strata count, [4] weights form, [5] weights count, [6] entry
    form, [7] entry count, [8] event_observed form; arrays event_observed, strata, weights, entry.

METHODS (every non-fit method keeps its output in a RESULT: float64 as the doors return it, any shape; op PREDICT,
the query in `call.block` with MEMBER_FAMILY_QUERY): KaplanMeierFitter predict (no query), survival_function_at_times
1, cumulative_density_at_times 2, percentile 3, at_risk_counts 4; CoxPHFitter predict_partial_hazard (no query),
predict_log_partial_hazard 1, predict_cumulative_hazard 2, predict_survival_function 3, predict_median 4,
predict_percentile 5, predict_expectation 6, log_likelihood_ratio_test 7 (no X: three outputs), compute_residuals 8
(X and the durations; two outputs: the residual table in lifelines' row order and each row's caller index).

FITTED BLOCKS (EXPORT / IMPORT): MEMBER_BLOCK_SCALARS (float64 words, SURV_*_S_* below), MEMBER_BLOCK_FAMILY + i the
float64 arrays (SURV_KM_B_* / SURV_COX_B_*; a vector 1 x n, a matrix rows x cols) or a TEXT block (MEMBER_U8: UTF-8
values each followed by a NUL, 1 x bytes: label_, ci_labels_, the TEXT strata classes), MEMBER_BLOCK_FAMILY +
SURV_RESULT_BLOCK + j the last call's RESULT arrays (read right after the call by core/member_host_door.mojo).
A refit that fails keeps the state's previous fit (the Python door raises before its PACK, so the old attributes
stay); the door's record does the same (core/member_host_door.mojo `kept` is filled only when the member's FIT
returns).

LIFETIME: the state owns every fitted word (copied from the request's buffers); nothing points into a caller's
buffer after FIT. THE GIL: MEMBER_GIL_FREE (the doors released the GIL around the same RUN). The store is one process
slot by name, its own lock. SERIAL BY NATURE here: admission order, the store's bookkeeping, p-sized statistics; every
n-sized step is the request's RUN, split over the host's cores or the device.
"""
from std.memory import ArcPointer, unsafe_memcpy, bitcast
from checks.numerics import identical_mul64
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_U8, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_GIL_FREE, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS,
    member_call_from_spans, member_unsupported,
)
from core.member_abi import MEMBER_DEVICE_X_PREDICT  # lane w833
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_QUERY, MEMBER_DEVICE_Y_FIT  # lane w1132c
from core.member_device_io import MemberHanded, member_handoff_finite, member_handoff_route, member_word_view
from core.member_abi import MEMBER_HOME_HANDOFF
from core.member_device_io import member_handoff_below, member_handoff_new, member_handoff_read, member_x_word  # lane w1132c
from core.member_device_io import (
    MemberHandoff, member_handoff_adopt, member_handoff_part, member_handoff_sorted,  # `_probabilities_there`
)
from core.member_predict_dst import MemberLeft, member_handoff_narrowed
from core.device_route import DeviceRoute
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.entry_table import EntryRef, entry_ref_call
from core.device_route import DEVICE_CPU
from core.member_schema_text import schema_float_repr
from survival.common import (
    F64P, I32P, any_after, any_at_or_after, any_not_positive, any_not_binary, normal_quantile,
)
from survival.run import (
    Words, run_host, KmFitRequest, KmAtRequest, CoxFitRequest, CoxPredictRequest, CoxResidRequest, KM_OUT_ROWS,
    KM_OUT_POINTS,
    KM_OUT_MEDIAN, KM_OUT_MEDIAN_LOWER, KM_OUT_EXHAUSTED, KM_OUT_WORDS, COX_OUT_LOGLIK, COX_OUT_LL_NULL,
    COX_OUT_CINDEX, COX_OUT_EVENTS, COX_OUT_ITERATIONS, COX_OUT_CONVERGED, COX_OUT_TIMES, COX_OUT_WORDS,
    COX_OUT_FAILED, RUN_COX_FIT_MANY,
)
from survival.km import KM_TABLE_COLUMNS, KM_AT_SURVIVAL, KM_AT_CDF, KM_AT_PERCENTILE, KM_AT_RISK_COUNTS, km_sorted
from survival.door_run import surv_check_probabilities
from survival.saved_state import saved_state_check
from survival.cox import (
    COX_PARTIAL_HAZARD, COX_LOG_PARTIAL_HAZARD, COX_CUMULATIVE_HAZARD, COX_SURVIVAL_FUNCTION, COX_MEDIAN,
    COX_PERCENTILE, COX_EXPECTATION, COX_RESID_MARTINGALE, COX_RESID_DELTA_BETA, COX_RESID_TABLE_COLUMNS,
    COX_RESID_DEVIANCE,
)
from survival.cox_door_run import (
    CoxSummary, cox_fit_summary, cox_naive_variance_units, cox_aic_partial, cox_lr_test, cox_remap_strata,
)
from survival.native_abi import SURVIVAL_OP_DEVICE_RUN
from survival.cox_baseline import (
    CoxBaselineRequest, CoxCurveRequest, cox_baseline_run_host, cb_parameters, COX_BASELINE_BRESLOW,
    COX_BASELINE_SPLINE, COX_BASELINE_PIECEWISE,
)
from survival.surv_member_words import (
    SurvOptions, SurvTail, SurvLabels, surv_vec_check, surv_encode_tail, surv_text_tail, surv_label_text,
    surv_fit_options_refuse, surv_copy, surv_take, surv_cast_f64, SURV_FORM_SCALAR, SURV_AS_GIVEN,
)

comptime SURV_KIND_KM = 0
comptime SURV_KIND_COX = 1
comptime SURV_KM_WORDS = 5
comptime SURV_COX_WORDS = 15
#: CoxPHFitter's NEW words of the baseline (survival/cox_baseline.mojo COX_BASELINE_*)
comptime _COX_W_METHOD = 9
comptime _COX_W_KNOT_COUNT = 10  # n_baseline_knots, 0 for None
comptime _COX_W_KNOTS = 11  # knots' count
comptime _COX_W_BREAKS = 12  # breakpoints' count
comptime _COX_W_BREAKS_FORM = 13
comptime _COX_W_KNOTS_FORM = 14
#: the step_size a fit without fit_options has (lifelines' default): the parametric baselines search their own step
comptime _COX_STEP_SIZE = 0.95

#: KaplanMeierFitter's fitted arrays (MEMBER_BLOCK_FAMILY + i) and scalars
comptime SURV_KM_B_TIMELINE = 0
comptime SURV_KM_B_SURVIVAL = 1
comptime SURV_KM_B_CDF = 2
comptime SURV_KM_B_VARIANCE = 3
comptime SURV_KM_B_BAND = 4
comptime SURV_KM_B_CDF_BAND = 5
comptime SURV_KM_B_TABLE = 6
comptime SURV_KM_B_MEDIAN_BAND = 7
comptime SURV_KM_B_LABEL = 8        # TEXT: label_ (fit's label, else the constructor's, else 'KM_estimate')
comptime SURV_KM_B_CI_LABELS = 9    # TEXT: ci_labels_ (fit's ci_labels as given; no value: None)
comptime SURV_KM_BLOCKS = 10
comptime SURV_KM_S_MEDIAN = 0
comptime SURV_KM_S_ALPHA = 1
comptime SURV_KM_S_N = 2
comptime SURV_KM_SCALARS = 3

#: CoxPHFitter's fitted arrays and scalars (FineGrayFitter's are the same, survx/survx_member.mojo)
comptime SURV_COX_B_PARAMS = 0
comptime SURV_COX_B_HAZARD_RATIOS = 1
comptime SURV_COX_B_SE = 2
comptime SURV_COX_B_VARIANCE = 3
comptime SURV_COX_B_CI = 4
comptime SURV_COX_B_SUMMARY = 5
comptime SURV_COX_B_BASE_TIMES = 6
comptime SURV_COX_B_BASE_HAZARD = 7
comptime SURV_COX_B_BASE_CUMULATIVE = 8
comptime SURV_COX_B_BASE_SURVIVAL = 9
comptime SURV_COX_B_TIMELINE = 10
comptime SURV_COX_B_STRATA = 11
comptime SURV_COX_B_MEAN = 12
comptime SURV_COX_B_STD = 13
comptime SURV_COX_B_SCORE = 14
comptime SURV_COX_BLOCKS = 15
#: CoxPHFitter's knots or breakpoints on the time axis (empty with Breslow's baseline), in the place FineGrayFitter's
#: causes_ have in its own states
comptime SURV_COX_B_KNOTS = 15
#: the TEXT strata classes of a fit on TEXT strata labels (a block after the shared Cox blocks, so FineGrayFitter's
#: causes_ keeps FAMILY + 15; FAMILY + 16 is read by CoxPHFitter only): strata_ answers it in place of the float64
#: block SURV_COX_B_STRATA (empty for such a fit)
comptime SURV_COX_B_STRATA_TEXT = 16
#: the TEXT dtype word a named read of the TEXT strata answers (core/member_schema_types.mojo SCHEMA_DTYPE_TEXT, the C
#: header's MOJOLEARN_DTYPE_TEXT 5), as mixedmodels marks its text groups_
comptime _DTYPE_TEXT = 5
comptime SURV_COX_OWN_BLOCKS = 17
comptime SURV_COX_S_LOGLIK = 0
comptime SURV_COX_S_LL_NULL = 1
comptime SURV_COX_S_AIC = 2
comptime SURV_COX_S_CINDEX = 3
comptime SURV_COX_S_ITERATIONS = 4
comptime SURV_COX_S_CONVERGED = 5
comptime SURV_COX_S_N = 6
comptime SURV_COX_S_P = 7
comptime SURV_COX_S_EVENTS = 8
comptime SURV_COX_S_ALPHA = 9
comptime SURV_COX_S_ROBUST = 10
comptime SURV_COX_S_K = 11
comptime SURV_COX_S_STRATIFIED = 12
comptime SURV_COX_SCALARS = 13
#: the summary's columns (lifelines' order: coef, exp(coef), se(coef), coef lower, coef upper, exp(coef) lower,
#: exp(coef) upper, cmp to, z, p, -log2(p))
comptime SURV_SUMMARY_COLUMNS = 11

#: the RESULT arrays of the last call: MEMBER_BLOCK_FAMILY + SURV_RESULT_BLOCK + j
comptime SURV_RESULT_BLOCK = 32
comptime SURV_RESULTS = 3

#: the queries (call.block with MEMBER_FAMILY_QUERY; none: the plain PREDICT)
comptime SURV_Q_KM_SURVIVAL = 1
comptime SURV_Q_KM_CDF = 2
comptime SURV_Q_KM_PERCENTILE = 3
comptime SURV_Q_KM_AT_RISK = 4
comptime SURV_Q_COX_LOG = 1
comptime SURV_Q_COX_CUMULATIVE = 2
comptime SURV_Q_COX_SURVIVAL = 3
comptime SURV_Q_COX_MEDIAN = 4
comptime SURV_Q_COX_PERCENTILE = 5
comptime SURV_Q_COX_EXPECTATION = 6
comptime SURV_Q_COX_LR_TEST = 7
#: task T17: CoxPHFitter.compute_residuals (X, durations; option words below)
comptime SURV_Q_COX_RESIDUALS = 8

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
# MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store has its lock; the entries
# (survival/native_entry.mojo) are API tables published once; no other state is reached. So its C calls take no
# process lock.
comptime _CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
                          | SURV_AS_GIVEN)


# ---------------------------------------------------------------- the fitted words of one state


comptime _TEXT_COLS = -1  # SurvFitBlocks.cols of a TEXT block


struct SurvFitBlocks(Copyable, Movable, Defaultable):
    """A fit's words: float64 arrays (`cols[i]` 0: a vector, else a matrix of that many columns), TEXT blocks
    (`cols[i]` _TEXT_COLS: `texts[i]` UTF-8 values each followed by a NUL) and scalars."""
    var blocks: List[List[Float64]]
    var texts: List[List[UInt8]]
    var cols: List[Int]
    var scalars: List[Float64]
    #: (lane w1132c) a read's answer that stays on the device: block 0's float64 words in a slot, freed with the last copy of
    #: these blocks; none for every other answer (`SurvOut`)
    var left: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.left = List[ArcPointer[MemberLeft]]()
        self.blocks = List[List[Float64]]()
        self.texts = List[List[UInt8]]()
        self.cols = List[Int]()
        self.scalars = List[Float64]()

    def __init__(out self, count: Int, scalars: Int):
        self.left = List[ArcPointer[MemberLeft]]()
        self.blocks = List[List[Float64]]()
        self.texts = List[List[UInt8]]()
        self.cols = List[Int]()
        for _ in range(count):  # small-loop(the family's fitted arrays: a dozen)
            self.blocks.append(List[Float64]())
            self.texts.append(List[UInt8]())
            self.cols.append(0)
        self.scalars = List[Float64](length=scalars, fill=0.0)

    def _grow(mut self, at: Int):
        while len(self.blocks) <= at:  # small-loop(the family's fitted arrays)
            self.blocks.append(List[Float64]())
            self.texts.append(List[UInt8]())
            self.cols.append(0)

    def put(mut self, at: Int, var words: List[Float64], cols: Int):
        self._grow(at)
        self.blocks[at] = words^
        self.texts[at] = List[UInt8]()
        self.cols[at] = cols

    def put_text(mut self, at: Int, var text: List[UInt8]):
        """TEXT block `at`: `text` the values each followed by a NUL (empty: no value, Python's None)."""
        self._grow(at)
        self.blocks[at] = List[Float64]()
        self.texts[at] = text^
        self.cols[at] = _TEXT_COLS

    def is_text(self, at: Int) -> Bool:
        return at < len(self.cols) and self.cols[at] == _TEXT_COLS

    def ptr(self, at: Int) -> F64P:
        return F64P(unsafe_from_address=Int(self.blocks[at].unsafe_ptr()))

    def count(self, at: Int) -> Int:
        return len(self.blocks[at])

    def view(self, at: Int) -> MemberMatrix:
        """Block `at` as a host view the state owns (a vector 1 x n; a TEXT block 1 x its bytes, MEMBER_U8)."""
        var c = self.cols[at]
        if c == _TEXT_COLS:
            var bytes = len(self.texts[at])
            # an empty block is 0 x 0 (an empty list's address may be 0: a 1 x 0 view of it would be refused as a
            # NULL source with rows when a save or a set_params walk imports it back)
            return MemberMatrix(Int(self.texts[at].unsafe_ptr()), 1 if bytes > 0 else 0, bytes, MEMBER_U8)
        var n = len(self.blocks[at])
        if n == 0:
            return MemberMatrix(Int(self.blocks[at].unsafe_ptr()), 0, 0, MEMBER_F64)
        if c <= 0:
            return MemberMatrix(Int(self.blocks[at].unsafe_ptr()), 1, n, MEMBER_F64)
        return MemberMatrix(Int(self.blocks[at].unsafe_ptr()), n // c, c, MEMBER_F64)


struct SurvOut(Movable):
    """The room of one read's answer, n float64 words (lane w1132c): host words, or, for rows that lie in a slot, a slot of
    float64 words the request writes in their place (survival/device_words.mojo `surv_down_w`). One compare for host rows."""
    var words: List[Float64]
    var left: List[ArcPointer[MemberLeft]]

    def __init__(out self, route: DeviceRoute, x: Int, n: Int) raises:
        self.left = List[ArcPointer[MemberLeft]]()
        var there = x < 0 and n > 0
        if there:
            self.left.append(ArcPointer(MemberLeft(member_handoff_new(route, n, 1, MEMBER_F64))))
        self.words = List[Float64](length=1 if there else max(n, 1), fill=0.0)

    def address(self) -> Int:
        return member_x_word(self.left[0][].slot.view()) if len(self.left) > 0 else Int(self.words.unsafe_ptr())

    def result(mut self, n: Int, cols: Int) -> SurvFitBlocks:
        """The answer as a RESULT's block 0, `cols` columns (0: a vector): the room itself, no copy."""
        var result = SurvFitBlocks()
        if len(self.left) > 0 and n > 0:
            ref h = self.left[0][].slot
            h.rows = n // cols if cols > 0 else 1
            h.cols = cols if cols > 0 else n
            result.put(0, List[Float64](), cols)
            result.left = self.left.copy()
            return result^
        var words = List[Float64]()
        swap(words, self.words)
        result.put(0, surv_take(words^, n), cols)
        return result^


def surv_answer_view(mut result: SurvFitBlocks, mut call: MemberCall) raises -> Bool:
    """The last read's answer asked of a state that left it on the device (lane w1132c): a caller that keeps answers there
    (its `call.dst` a hand-off view, core/member_host_door.mojo `_result_exports`) is given the slot's view: True. Any
    other reader's host words are brought home once, counted, and the slot freed. One length test for every other export."""
    if len(result.left) == 0 or (call.flags & MEMBER_BLOCK_BY_INDEX) != 0 or (
            call.block != MEMBER_BLOCK_FAMILY + SURV_RESULT_BLOCK):
        return False
    if call.dst.home == MEMBER_HOME_HANDOFF:
        call.dst = result.left[0][].slot.view()
        return True
    ref h = result.left[0][].slot
    var home = List[Float64](length=h.rows * h.cols, fill=0.0)
    member_handoff_read(h, Int(home.unsafe_ptr()))
    result.blocks[0] = home^
    result.left = List[ArcPointer[MemberLeft]]()
    return False


struct SurvSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var kind: Int
    var params: List[Float64]
    var fit: SurvFitBlocks
    var result: SurvFitBlocks

    def __init__(out self):
        self.fitted = False
        self.kind = 0
        self.params = List[Float64]()
        self.fit = SurvFitBlocks()
        self.result = SurvFitBlocks()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as SurvStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's blocks are
# freed after the unlock). V3: the store became MemberStoreTable[SurvSlot] (generation / live moved from the slot to
# the store's cell); name and version moved together. V4 (lane w1132c): SurvFitBlocks holds a read's answer left in a slot.
comptime _STORE = MemberStore[SurvSlot, "MojolearnSurvivalMemberStoreV4", 4, "survival", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[SurvSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(words: F64P, count: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock)."""
    var state = SurvSlot()
    state.kind = Int(words[unsafe_offset=0])
    state.params = surv_copy(words, count)
    return _STORE.mint(state^)


# ---------------------------------------------------------------- shared with the survx member


def surv_run_words(on_cpu: Bool, entry: EntryRef, words: Words) raises:
    """RUN of one survival/run.mojo request: `run_host` on the host column, or the survival GPU image's typed table
    (operation SURVIVAL_OP_DEVICE_RUN: [words address], [word count]) on a GPU column, as bindings/survival_unpack.mojo
    `surv_run` runs it. Its refusal propagates in its own words."""
    if on_cpu:
        if not cox_baseline_run_host(words.address(), words.count()):  # the spline and piecewise baselines' requests
            run_host(words.address(), words.count())
        return
    var addresses: List[Int] = [words.address()]
    var ints: List[Int] = [words.count()]
    _ = entry_ref_call(entry, SURVIVAL_OP_DEVICE_RUN, addresses, ints, List[Float64]())
    _ = words.count()  # read in place by the entry above


def surv_options(call: _CallPtr) -> SurvOptions:
    """The call's option words (none without MEMBER_FIT_OPTIONS)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0:
        return SurvOptions(call[].params, call[].param_count)
    return SurvOptions(0, 0)


def surv_new_words(slot: _SlotPtr) -> SurvOptions:
    """The state's NEW words, read as option words (their arrays at the end)."""
    return SurvOptions(Int(slot[].params.unsafe_ptr()), len(slot[].params))


def surv_matrix(x: MemberMatrix, who: String) raises -> Tuple[Int, Int]:
    """X (dense row-major float64, cast by the core): its finite test in the door's words (bindings/
    survival_cox_door.mojo `_mat`); (rows, cols), (0, 0) when not given."""
    if not x.given():
        return (0, 0)
    if x.data < 0:
        return (x.rows, x.cols)  # (lane w1132c: a slot's word: a fit's means test it, a prediction's `_cox_predict`)
    if x.dtype != MEMBER_F64 or x.stride != x.cols or x.offset != 0:
        raise Error("TypeError: mojolearn core: a " + who + " member reads X as dense row-major float64")
    if x.rows * x.cols > 0:
        surv_vec_check(F64P(unsafe_from_address=x.data), x.rows * x.cols, who, "X")
    return (x.rows, x.cols)


def surv_durations(y: MemberMatrix, who: String) raises -> Int:
    """The durations (y float64, read as given: one value per subject, n x 1, the form every adapter gives a vector):
    one-dimensional and finite (bindings/survival_unpack.mojo `_vec`'s rule and words: a 1-D input or an (n, 1)
    column; an (1, n) row of several values is refused, as Python refuses it); their count."""
    if not y.given():
        return 0
    if y.cols != 1:
        raise Error("ValueError: " + who + ": durations must be one-dimensional")
    if y.data < 0:
        return y.rows  # (lane w1132c: a slot's word, tested by the door, core/member_handed_y.mojo `handed_targets`)
    if y.dtype != MEMBER_F64 or y.offset != 0:
        raise Error("TypeError: mojolearn core: a " + who + " member reads the durations as float64")
    var n = y.rows
    surv_vec_check(F64P(unsafe_from_address=y.data), n, who, "durations")
    return n


def surv_events(t: SurvTail, n: Int, who: String) raises:
    """event_observed given (bindings/survival_unpack.mojo `_events`): finite, one per duration."""
    surv_vec_check(t.ptr(), t.count, who, "event_observed")
    if t.count != n:
        raise Error("ValueError: " + who + ": event_observed has " + String(t.count) + " values for " + String(n)
            + " durations")


def surv_weights(t: SurvTail, n: Int, who: String) raises:
    """weights given (bindings/survival_unpack.mojo `_weights`): finite, one per duration, positive."""
    surv_vec_check(t.ptr(), t.count, who, "weights")
    if t.count != n:
        raise Error("ValueError: " + who + ": weights has " + String(t.count) + " values for " + String(n)
            + " durations")
    if any_not_positive(t.ptr(), n):
        raise Error("ValueError: " + who + ": weights must be positive")


def surv_alpha_check(alpha: Float64, who: String) raises:
    """lifelines 0.30.3 fitters/__init__.py:48 (bindings/survival_unpack.mojo `_alpha`)."""
    if not (alpha > 0.0 and alpha <= 1.0):
        raise Error("ValueError: " + who + ": alpha parameter must be between 0 and 1.")


def surv_label_repr(x: Float64) -> String:
    """A numeric label as Python prints it: a whole number as an int (the C caller's labels are float64 words; an
    int label is whole), else Python's float repr."""
    if x == x and abs(x) < 9.0e15 and Float64(Int(x)) == x:
        return String(Int(x))
    return schema_float_repr(x)


def surv_penalties(form: Int, scalar: Float64, tail: SurvTail, p: Int, who: String) raises -> List[Float64]:
    """`penalizer` (bindings/survival_cox_door.mojo `_penalties`): one non-negative number for every coefficient, or
    one per coefficient (an array: finite, p values, each non-negative)."""
    var out = List[Float64](length=p, fill=0.0)
    if form == SURV_FORM_SCALAR:
        if not (scalar >= 0.0):
            raise Error("ValueError: " + who + ": penalizer must be non-negative")
        for k in range(p):  # small-loop(p: coefficients)
            out[k] = scalar
        return out^
    surv_vec_check(tail.ptr(), tail.count, who, "penalizer")
    if tail.count != p:
        raise Error("ValueError: " + who + ": penalizer has " + String(tail.count) + " values for " + String(p)
            + " covariates")
    var vp = tail.ptr()
    for k in range(p):  # small-loop(p: coefficients)
        if not (vp[unsafe_offset=k] >= 0.0):
            raise Error("ValueError: " + who + ": penalizer must be non-negative")
        out[k] = vp[unsafe_offset=k]
    return out^


struct SurvCoxInputs(Movable):
    """An admitted Cox fit (the request's inputs and every list they point into)."""
    var who: String
    var n: Int
    var p: Int
    var x: Int
    var t: Int
    var e: Int
    var w: Int
    var ones: List[Float64]
    var has_strata: Bool
    var k: Int
    var codes: List[Int32]
    var strata_classes: List[Float64]
    var strata_text: List[UInt8]  # TEXT strata labels: the classes, each followed by a NUL (empty: numeric labels)
    var has_cluster: Bool
    var cluster: List[Int32]
    var n_clusters: Int
    var cluster_at: Int  # (lane w1132c) the word of a slot of the codes, 0 where `cluster` holds them
    var robust: Bool
    var has_entry: Bool
    var entry: Int
    var beta0: List[Float64]
    var pen: List[Float64]
    var timeline: List[Float64]
    var ties: Int
    var l1: Float64
    var alpha: Float64
    var step_size: Float64
    var precision: Float64
    var r_precision: Float64
    var max_steps: Int
    var baseline_k: Int  # a parametric baseline's parameters a stratum (survival/cox_baseline.mojo), else 0
    var start: Int  # a parametric fit's initial_point for every parameter (slopes, then baselines), else 0

    def __init__(out self, who: String):
        self.baseline_k = 0
        self.start = 0
        self.who = who.copy()
        self.n = 0
        self.p = 0
        self.x = 0
        self.t = 0
        self.e = 0
        self.w = 0
        self.ones = List[Float64]()
        self.has_strata = False
        self.k = 1
        self.codes = List[Int32](length=1, fill=Int32(0))
        self.strata_classes = List[Float64]()
        self.strata_text = List[UInt8]()
        self.has_cluster = False
        self.cluster = List[Int32](length=1, fill=Int32(0))
        self.n_clusters = 0
        self.cluster_at = 0
        self.robust = False
        self.has_entry = False
        self.entry = 0
        self.beta0 = List[Float64]()
        self.pen = List[Float64]()
        self.timeline = List[Float64]()
        self.ties = 0
        self.l1 = 0.0
        self.alpha = 0.05
        self.step_size = 0.95
        self.precision = 1.0e-7
        self.r_precision = 1.0e-9
        self.max_steps = 500


def surv_cox_admit_data(mut inp: SurvCoxInputs, x: MemberMatrix, y: MemberMatrix, events: SurvTail,
                        weights: SurvTail, strata: SurvTail, cluster: SurvTail, initial: SurvTail,
                        timeline: SurvTail, entry: SurvTail, options: SurvOptions, options_at: Int,
                        route: DeviceRoute) raises:
    """THE COX ADMISSION from X on (bindings/survival_cox_door.mojo `cox_fit_admit` :233-328, its order and words,
    `inp.who` naming the estimator): X, the durations (`y`, n x 1 float64: their shape and finite test AFTER X's, as
    the door reads them; audit-p3-n-surv: they were read before X, so a non-finite X beside a bad durations array was
    refused for the durations), the events (0 / 1), the weights, the strata and cluster labels (numbers or TEXT,
    encoded across the host's cores), initial_point, the timeline (sorted), the entry times, fit_options (the hook's
    words at `options_at`). The constructor's checks (alpha, ties, the baseline, the knots, l1_ratio) ran at the fit
    stage before (core/schema/survival.json); the penalizer is the caller's (`surv_penalties`), after these."""
    var who = inp.who.copy()
    var shape = surv_matrix(x, who)
    var n = shape[0]
    var p = shape[1]
    if p < 1:
        raise Error("ValueError: " + who + ": X must hold at least one covariate (column)")
    if n < 2:
        raise Error("ValueError: " + who + ": X must hold at least two subjects")
    var n_t = surv_durations(y, who)
    var t = F64P(unsafe_from_address=y.data)
    if n_t != n:
        raise Error("ValueError: " + who + ": durations has " + String(n_t) + " values for " + String(n) + " rows")
    inp.n = n
    inp.p = p
    inp.x = x.data
    inp.t = Int(t)
    inp.ones = List[Float64](length=n if (not events.given() or not weights.given()) else 0, fill=1.0)
    if events.given():
        surv_events(events, n, who)
        if any_not_binary(events.ptr(), n):
            raise Error("ValueError: " + who + ": event_observed must hold 0 and 1 (or False and True)")
        inp.e = events.address
    else:
        inp.e = Int(inp.ones.unsafe_ptr())
    if weights.given():
        surv_weights(weights, n, who)
        inp.w = weights.address
    else:
        inp.w = Int(inp.ones.unsafe_ptr())
    if strata.given():
        var labels = surv_encode_tail(strata, who)
        if labels.n != n:
            raise Error("ValueError: " + who + ": strata has " + String(labels.n) + " labels for " + String(n)
                + " rows")
        inp.has_strata = True
        inp.k = labels.count()
        # swapped out of the aggregate, never a nested move (AGENTS.md part 6)
        swap(inp.codes, labels.codes)
        swap(inp.strata_classes, labels.classes)
        swap(inp.strata_text, labels.text)
    if cluster.given():
        var labels = surv_encode_tail(cluster, who)
        if labels.n != n:
            raise Error("ValueError: " + who + ": cluster has " + String(labels.n) + " labels for " + String(n)
                + " rows")
        inp.has_cluster = True
        inp.n_clusters = labels.count()
        swap(inp.cluster, labels.codes)
    inp.beta0 = List[Float64](length=p, fill=0.0)
    if initial.given():
        surv_vec_check(initial.ptr(), initial.count, who, "initial_point")
        if inp.baseline_k > 0 and initial.count == cb_parameters(p, inp.k, inp.baseline_k):
            inp.start = initial.address
        elif initial.count != p:
            raise Error("ValueError: " + who + ": initial_point has " + String(initial.count) + " values for "
                + String(p) + " covariates")
        else:
            for j in range(p):  # small-loop(p: coefficients)
                inp.beta0[j] = initial.ptr()[unsafe_offset=j]
    if timeline.given():
        surv_vec_check(timeline.ptr(), timeline.count, who, "timeline")
        if timeline.count < 1:
            raise Error("ValueError: " + who + ": timeline must hold at least one time")
        inp.timeline = km_sorted(timeline.ptr(), timeline.count)
    if entry.given():
        surv_vec_check(entry.ptr(), entry.count, who, "entry")
        if entry.count != n:
            raise Error("ValueError: " + who + ": entry has " + String(entry.count) + " values for " + String(n)
                + " rows")
        # (lane w1132c: durations in a slot are compared there; the entry times go up)
        if (member_handoff_below(route, member_word_view(y.data, n, 1), entry.address, False) if y.data < 0
                else any_at_or_after(entry.ptr(), t, n)):
            raise Error("ValueError: " + who + ": every entry time must be before its duration (a subject is at "
                + "risk on (entry, duration])")
        inp.has_entry = True
        inp.entry = entry.address
    surv_cox_fit_options(inp, options, options_at)


def surv_cox_fit_options(mut inp: SurvCoxInputs, options: SurvOptions, options_at: Int) raises:
    """fit_options, the hook's words at `options_at` (below 0: none)."""
    if options_at >= 0:
        var code = Int(options.word(options_at))
        surv_fit_options_refuse(code, inp.who, False)
        if code != 0:
            inp.step_size = options.word(options_at + 1)
            inp.precision = options.word(options_at + 2)
            inp.r_precision = options.word(options_at + 3)
            inp.max_steps = Int(options.word(options_at + 4))


struct SurvCoxRun(Movable):
    """One admitted Cox fit's request and the float64 buffers its outputs land in (lane design-choices, decision 2:
    split out of `surv_cox_fit` so several fits of one table run as ONE RUN_COX_FIT_MANY request). The request holds
    the lists' heap addresses, which a move of this struct keeps."""
    var out_mean: List[Float64]
    var out_std: List[Float64]
    var out_beta: List[Float64]
    var out_grad: List[Float64]
    var out_hess: List[Float64]
    var out_variance: List[Float64]
    var out_times: List[Float64]
    var out_hazard: List[Float64]
    var out_cumulative: List[Float64]
    var out_survival: List[Float64]
    var out_scalars: List[Float64]
    var req: CoxFitRequest

    def __init__(out self, inp: SurvCoxInputs, events: Int, shared_entry: Int):
        """`events` 0: the admitted events, else the address of n float64 0 / 1 words (one cause). `shared_entry`: the
        word a fit without entry times points its (unread) entry at, 0 its own scalars. A parametric baseline's fit
        (`inp.baseline_k`) has its own parameters after the p slopes and its tables at the caller's timeline."""
        var n = inp.n
        var p = inp.p
        var k = inp.k
        var parameters = cb_parameters(p, k, inp.baseline_k) if inp.baseline_k > 0 else p
        var times = max(n, len(inp.timeline)) if inp.baseline_k > 0 else n
        self.out_mean = List[Float64](length=p, fill=0.0)
        self.out_std = List[Float64](length=p, fill=0.0)
        self.out_beta = List[Float64](length=parameters, fill=0.0)
        self.out_grad = List[Float64](length=parameters, fill=0.0)
        self.out_hess = List[Float64](length=parameters * parameters, fill=0.0)
        self.out_variance = List[Float64](length=parameters * parameters, fill=0.0)
        self.out_times = List[Float64](unsafe_uninit_length=times)
        self.out_hazard = List[Float64](unsafe_uninit_length=times * k)
        self.out_cumulative = List[Float64](unsafe_uninit_length=times * k)
        self.out_survival = List[Float64](unsafe_uninit_length=times * k)
        self.out_scalars = List[Float64](length=COX_OUT_WORDS, fill=0.0)
        self.req = CoxFitRequest()
        self.req.n = n
        self.req.p = p
        self.req.k = k
        self.req.has_strata = inp.has_strata
        self.req.ties = inp.ties
        self.req.x = inp.x
        self.req.t = inp.t
        self.req.e = events if events != 0 else inp.e
        self.req.w = inp.w
        self.req.codes = Int(inp.codes.unsafe_ptr())
        self.req.has_cluster = inp.has_cluster
        self.req.cluster = inp.cluster_at if inp.cluster_at != 0 else Int(inp.cluster.unsafe_ptr())
        self.req.n_clusters = inp.n_clusters
        self.req.robust = inp.robust
        self.req.has_entry = inp.has_entry
        if inp.has_entry:
            self.req.entry = inp.entry
        elif shared_entry != 0:
            self.req.entry = shared_entry
        else:
            self.req.entry = Int(self.out_scalars.unsafe_ptr())
        self.req.beta0 = Int(inp.beta0.unsafe_ptr())
        self.req.pen = Int(inp.pen.unsafe_ptr())
        self.req.l1_ratio = inp.l1
        self.req.step_size = inp.step_size
        self.req.precision = inp.precision
        self.req.r_precision = inp.r_precision
        self.req.max_steps = inp.max_steps
        self.req.out_mean = Int(self.out_mean.unsafe_ptr())
        self.req.out_std = Int(self.out_std.unsafe_ptr())
        self.req.out_beta = Int(self.out_beta.unsafe_ptr())
        self.req.out_grad = Int(self.out_grad.unsafe_ptr())
        self.req.out_hess = Int(self.out_hess.unsafe_ptr())
        self.req.out_variance = Int(self.out_variance.unsafe_ptr())
        self.req.out_times = Int(self.out_times.unsafe_ptr())
        self.req.out_hazard = Int(self.out_hazard.unsafe_ptr())
        self.req.out_cumulative = Int(self.out_cumulative.unsafe_ptr())
        self.req.out_survival = Int(self.out_survival.unsafe_ptr())
        self.req.out_scalars = Int(self.out_scalars.unsafe_ptr())

    def failed(self) -> Bool:
        """This fit of a RUN_COX_FIT_MANY request raised (survival/run.mojo COX_OUT_FAILED)."""
        return self.out_scalars[COX_OUT_FAILED] != 0.0


def surv_cox_fit(inp: SurvCoxInputs, on_cpu: Bool, entry: EntryRef, events: Int) raises -> SurvFitBlocks:
    """RUN of an admitted Cox fit (survival/run.mojo `CoxFitRequest`, host or device: bindings/survival_cox_door.mojo
    `cox_fit_run`) and its PACK as typed blocks (`cox_fit_pack`'s values: the summary of survival/cox_door_run.mojo,
    the naive variance of a robust fit, AIC_partial_, the baseline per stratum). `events` 0: the admitted events;
    else the address of n float64 0 / 1 words (one cause)."""
    var run = SurvCoxRun(inp, events, 0)
    var words = run.req.write()
    try:
        surv_run_words(on_cpu, entry, words)
    except error:
        # the kernels' refusals name CoxPHFitter (survival/run.mojo `check_moments`: a constant covariate); a fit of
        # another class over the Cox body (FineGrayFitter's rows) is refused in its own name. Refusal path only
        var text = String(error)
        var cox = String("ValueError: CoxPHFitter: ")
        if inp.who != "CoxPHFitter" and text.startswith(cox):
            raise Error("ValueError: " + inp.who + ": " + String(text[byte=cox.byte_length():]))
        raise error^
    _ = words^
    return surv_cox_pack(inp, run)


def surv_cox_fit_causes(inp: SurvCoxInputs, on_cpu: Bool, entry: EntryRef, events: List[Int],
                        mut runs: List[SurvCoxRun]) raises:
    """Lane design-choices (decision 2; care-survival design choice 1): the Cox fits of one admitted table that differ
    only in their events (`events`: one address of n 0 / 1 words per cause) as ONE RUN_COX_FIT_MANY request, so the
    device column uploads x, the durations, the weights, the codes and the entry times once (survival/survival_device
    .mojo `cox_fit_device_many`); was one whole upload per cause. `runs` receives one run per cause, in order; on a
    refusal the refused fit's run reports `failed()` (the caller names its cause) and the fits after it did not run."""
    var shared = 0
    runs.reserve(len(events))
    # the request's words written straight from each run's request (care-trees-stats: was a copy of every request
    # into a second list, then `CoxFitRequest.write_many` over the copies)
    var words = Words(RUN_COX_FIT_MANY)
    words.put(len(events))
    for c in range(len(events)):  # small-loop(the causes: a handful)
        runs.append(SurvCoxRun(inp, events[c], shared))
        if c == 0:
            shared = Int(runs[0].out_scalars.unsafe_ptr())
        runs[c].req.put_fields(words)
    surv_run_words(on_cpu, entry, words)
    _ = words^


def surv_cox_pack(inp: SurvCoxInputs, mut run: SurvCoxRun) raises -> SurvFitBlocks:
    """PACK of one finished Cox fit (bindings/survival_cox_door.mojo `cox_fit_pack`, its values in typed blocks): the
    run's buffers are swapped into the blocks, never copied (AGENTS.md part 6: an owned field leaves by swap)."""
    var n = inp.n
    var k = inp.k
    var parametric = inp.baseline_k > 0
    var p = cb_parameters(inp.p, k, inp.baseline_k) if parametric else inp.p  # the slopes, then a baseline's
    var out_mean = List[Float64]()
    var out_std = List[Float64]()
    var out_grad = List[Float64]()
    swap(out_mean, run.out_mean)
    swap(out_std, run.out_std)
    swap(out_grad, run.out_grad)
    ref out_beta = run.out_beta
    ref out_hess = run.out_hess
    ref out_variance = run.out_variance
    ref out_times = run.out_times
    ref out_hazard = run.out_hazard
    ref out_cumulative = run.out_cumulative
    ref out_survival = run.out_survival
    ref out_scalars = run.out_scalars
    # a parametric fit's parameters and variances are already in the covariates' units (survival/cox_baseline.mojo)
    var units = List[Float64](length=p, fill=1.0) if parametric else out_std.copy()
    var s = cox_fit_summary(out_beta, units, out_variance, p, inp.alpha)
    var fit = SurvFitBlocks(SURV_COX_BLOCKS, SURV_COX_SCALARS)
    var summary = List[Float64](length=p * SURV_SUMMARY_COLUMNS, fill=0.0)
    for j in range(p):  # small-loop(p: the summary's rows)
        var row = j * SURV_SUMMARY_COLUMNS
        summary[row] = s.params[j]
        summary[row + 1] = s.hr[j]
        summary[row + 2] = s.se[j]
        summary[row + 3] = s.lo[j]
        summary[row + 4] = s.hi[j]
        summary[row + 5] = s.elo[j]
        summary[row + 6] = s.ehi[j]
        summary[row + 7] = s.zero[j]
        summary[row + 8] = s.z[j]
        summary[row + 9] = s.pv[j]
        summary[row + 10] = s.nlp[j]
    var robust = inp.robust or inp.has_cluster
    if parametric:
        fit.put(SURV_COX_B_VARIANCE, out_hess.copy(), p)
    elif robust:
        fit.put(SURV_COX_B_VARIANCE, cox_naive_variance_units(out_hess, out_std, p), p)
    else:
        fit.put(SURV_COX_B_VARIANCE, out_variance.copy(), p)
    fit.put(SURV_COX_B_PARAMS, s.params.copy(), 0)
    fit.put(SURV_COX_B_HAZARD_RATIOS, s.hr.copy(), 0)
    fit.put(SURV_COX_B_SE, s.se.copy(), 0)
    fit.put(SURV_COX_B_CI, s.ci.copy(), 2)
    fit.put(SURV_COX_B_SUMMARY, summary^, SURV_SUMMARY_COLUMNS)
    var u_count = Int(out_scalars[COX_OUT_TIMES])
    var stratified = inp.has_strata
    var bcols = k if stratified else 0
    fit.put(SURV_COX_B_BASE_TIMES, surv_copy(F64P(unsafe_from_address=Int(out_times.unsafe_ptr())), u_count), 0)
    fit.put(SURV_COX_B_BASE_HAZARD, surv_copy(F64P(unsafe_from_address=Int(out_hazard.unsafe_ptr())), u_count * k),
            bcols)
    fit.put(SURV_COX_B_BASE_CUMULATIVE,
            surv_copy(F64P(unsafe_from_address=Int(out_cumulative.unsafe_ptr())), u_count * k), bcols)
    fit.put(SURV_COX_B_BASE_SURVIVAL,
            surv_copy(F64P(unsafe_from_address=Int(out_survival.unsafe_ptr())), u_count * k), bcols)
    if len(inp.timeline) > 0:
        fit.put(SURV_COX_B_TIMELINE, inp.timeline.copy(), 0)
    else:
        fit.put(SURV_COX_B_TIMELINE, surv_copy(F64P(unsafe_from_address=Int(out_times.unsafe_ptr())), u_count), 0)
    fit.put(SURV_COX_B_STRATA, inp.strata_classes.copy(), 0)
    fit.put(SURV_COX_B_MEAN, out_mean^, 0)
    fit.put(SURV_COX_B_STD, out_std^, 0)
    fit.put(SURV_COX_B_SCORE, out_grad^, 0)
    var ll = out_scalars[COX_OUT_LOGLIK]
    fit.scalars[SURV_COX_S_LOGLIK] = ll
    fit.scalars[SURV_COX_S_LL_NULL] = out_scalars[COX_OUT_LL_NULL]
    fit.scalars[SURV_COX_S_AIC] = cox_aic_partial(ll, p)
    fit.scalars[SURV_COX_S_CINDEX] = out_scalars[COX_OUT_CINDEX]
    fit.scalars[SURV_COX_S_ITERATIONS] = Float64(Int(out_scalars[COX_OUT_ITERATIONS]))
    fit.scalars[SURV_COX_S_CONVERGED] = 1.0 if out_scalars[COX_OUT_CONVERGED] != 0.0 else 0.0
    fit.scalars[SURV_COX_S_N] = Float64(n)
    fit.scalars[SURV_COX_S_P] = Float64(inp.p)
    fit.scalars[SURV_COX_S_EVENTS] = Float64(Int(out_scalars[COX_OUT_EVENTS] + 0.5))
    fit.scalars[SURV_COX_S_ALPHA] = inp.alpha
    fit.scalars[SURV_COX_S_ROBUST] = 1.0 if robust else 0.0
    fit.scalars[SURV_COX_S_K] = Float64(k)
    fit.scalars[SURV_COX_S_STRATIFIED] = 1.0 if stratified else 0.0
    _ = len(out_hess)
    _ = len(out_variance)
    _ = len(out_times)
    _ = len(out_hazard)
    _ = len(out_cumulative)
    _ = len(out_survival)
    return fit^


def _fitted_text_offsets(text: List[UInt8]) -> List[Int]:
    """The first byte of every NUL-ended value of a TEXT block (once per read given TEXT strata)."""
    var starts = List[Int]()
    var at = 0
    while at < len(text):  # small-loop(the bytes of the fitted strata classes: a handful of labels)
        starts.append(at)
        while at < len(text) and text[at] != 0:  # small-loop(one class's bytes)
            at += 1
        at += 1
    return starts^


def surv_cox_strata_codes(fit: SurvFitBlocks, given: SurvTail, m: Int, who: String) raises -> List[Int32]:
    """The fitted stratum of every row to predict (bindings/survival_cox_door.mojo `_strata_codes`): 0 without strata;
    the given labels (numbers or TEXT, as fitted) mapped to `strata_` (every given label must be a fitted one, its
    repr in the refusal as Python's: a TEXT label quoted)."""
    var out = List[Int32](length=max(m, 1), fill=Int32(0))
    var stratified = fit.scalars[SURV_COX_S_STRATIFIED] != 0.0
    if not stratified:
        if given.given():
            raise Error("ValueError: " + who + ": the model was fitted without strata; leave strata None")
        return out^
    if not given.given():
        raise Error("ValueError: " + who + ": the model was fitted with strata; pass the stratum of every row")
    var labels = surv_encode_tail(given, who)
    if labels.n != m:
        raise Error("ValueError: " + who + ": strata has " + String(labels.n) + " labels for " + String(m)
            + " rows")
    var kk = labels.count()
    var mapped = List[Int32](length=max(kk, 1), fill=Int32(0))
    var fitted_text = fit.is_text(SURV_COX_B_STRATA_TEXT) and len(fit.texts[SURV_COX_B_STRATA_TEXT]) > 0
    var fitted = fit.ptr(SURV_COX_B_STRATA)
    var fitted_k = fit.count(SURV_COX_B_STRATA)
    var starts = List[Int]()
    if fitted_text:
        starts = _fitted_text_offsets(fit.texts[SURV_COX_B_STRATA_TEXT])
        fitted_k = len(starts)
    for c in range(kk):  # small-loop(the given stratum labels: one lookup each among the fitted ones)
        var found = -1
        for f in range(fitted_k):  # small-loop(the fitted strata)
            var same = False
            if fitted_text and labels.is_text():
                same = labels.same_text(c, fit.texts[SURV_COX_B_STRATA_TEXT], starts[f])
            elif not fitted_text and not labels.is_text():
                same = fitted[unsafe_offset=f] == labels.classes[c]
            if same:
                found = f
                break
        if found < 0:
            var shown = ("'" + labels.text_class(c) + "'") if labels.is_text() else surv_label_repr(labels.classes[c])
            raise Error("ValueError: " + who + ": stratum " + shown + " was not seen in fit")
        mapped[c] = Int32(found)
    if m > 0:
        cox_remap_strata(Int(labels.codes.unsafe_ptr()), Int(mapped.unsafe_ptr()), Int(out.unsafe_ptr()), m)
    _ = len(mapped)
    _ = len(labels.codes)
    return out^


# ---------------------------------------------------------------- Kaplan-Meier


def _km_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """KaplanMeierFitter.fit (bindings/survival_native_door.mojo `survival_km_fit`): its UNPACK order and words on
    typed values, its one KmFitRequest, its PACK as blocks."""
    var who = String("KaplanMeierFitter")
    if call[].x.given():
        raise Error("TypeError: mojolearn core: KaplanMeierFitter.fit takes the durations (y), not X")
    var opts = surv_options(call)
    var tails: List[Int] = [0, 2, 4, 10, 12, 6]
    opts.begin(tails)
    var ev = opts.tail(13, 0, -1)
    var tl = opts.tail(1, 2, -1)
    var en = opts.tail(3, 4, -1)
    var label = opts.tail(9, 10, -1)
    var ci_labels = opts.tail(11, 12, -1)
    var wt = opts.tail(5, 6, -1)
    var n = surv_durations(call[].y, who)
    if n < 1:
        raise Error("ValueError: KaplanMeierFitter: durations must hold at least one subject")
    var dur = F64P(unsafe_from_address=call[].y.data)
    if ev.given():
        surv_events(ev, n, who)
    if wt.given():
        surv_weights(wt, n, who)
    var ones = List[Float64](length=n if (not ev.given() or not wt.given()) else 0, fill=1.0)
    if en.given():
        surv_vec_check(en.ptr(), en.count, who, "entry")
        if en.count != n:
            raise Error("ValueError: KaplanMeierFitter: entry has " + String(en.count) + " values for " + String(n)
                + " durations")
        if (member_handoff_below(call[].route, member_word_view(call[].y.data, n, 1), en.address, True)  # (w1132c: a slot)
                if call[].y.data < 0 else any_after(en.ptr(), dur, n)):
            raise Error("ValueError: KaplanMeierFitter: an entry time is after its duration")
    var n_timeline = 0
    if tl.given():
        surv_vec_check(tl.ptr(), tl.count, who, "timeline")
        if tl.count < 1:
            raise Error("ValueError: KaplanMeierFitter: timeline must hold at least one time")
        n_timeline = tl.count
    var alpha = opts.word(8) if opts.flag(7) else slot[].params[1]
    surv_alpha_check(alpha, who)
    var ci = Int(slot[].params[2])
    var has_entry = en.given()
    var rows_cap = n + (n if has_entry else 1)
    var pts_cap = n_timeline if n_timeline > 0 else rows_cap
    var out = List[Float64](length=rows_cap * KM_TABLE_COLUMNS + 8 * pts_cap + KM_OUT_WORDS, fill=0.0)
    var base = Int(out.unsafe_ptr())
    var req = KmFitRequest()
    req.n = n
    req.has_entry = has_entry
    req.n_timeline = n_timeline
    req.ci = ci
    # lane w102-census-rest (2026-12-14, census cpc1-0022 LINE survival_member _km_fit, fused 1/0): exact by construction
    # (alpha in (0, 1] from surv_alpha_check: 0.5 alpha is exact, or for a subnormal alpha below ulp(1)/2, so
    # 1 - 0.5 alpha is the same word fused or not); pinned so the census needs no allow entry. Bits unchanged.
    req.z = normal_quantile(1.0 - identical_mul64(0.5, alpha))
    req.dur = call[].y.data
    req.ev = ev.address if ev.given() else Int(ones.unsafe_ptr())
    req.wt = wt.address if wt.given() else Int(ones.unsafe_ptr())
    req.entry = en.address
    req.timeline = tl.address
    req.out_table = base
    req.out_t = base + 8 * rows_cap * KM_TABLE_COLUMNS
    req.out_s = req.out_t + 8 * pts_cap
    req.out_v = req.out_s + 8 * pts_cap
    req.out_band = req.out_v + 8 * pts_cap
    req.out_cdf = req.out_band + 16 * pts_cap
    req.out_cdf_band = req.out_cdf + 8 * pts_cap
    req.out_scalars = req.out_cdf_band + 16 * pts_cap
    var words = req.write()
    surv_run_words(call[].on_cpu(), call[].route.entry, words)
    _ = words^
    _ = len(ones)
    var sc = F64P(unsafe_from_address=req.out_scalars)
    var s_count = Int(sc[unsafe_offset=KM_OUT_ROWS])
    var m = Int(sc[unsafe_offset=KM_OUT_POINTS])
    var gone = Int(sc[unsafe_offset=KM_OUT_EXHAUSTED])
    if gone >= 0:
        # lifelines kaplan_meier_fitter.py:368-379 (its StatError; the door's words, a ValueError)
        raise Error("ValueError: KaplanMeierFitter: There are too few early truncation times and too many events."
            + " S(t)==0 for all t>" + String(F64P(unsafe_from_address=req.out_table)[unsafe_offset=gone * KM_TABLE_COLUMNS])
            + ". Recommend BreslowFlemingHarringtonFitter.")
    var fit = SurvFitBlocks(SURV_KM_BLOCKS, SURV_KM_SCALARS)
    fit.put(SURV_KM_B_TIMELINE, surv_copy(F64P(unsafe_from_address=req.out_t), m), 0)
    fit.put(SURV_KM_B_SURVIVAL, surv_copy(F64P(unsafe_from_address=req.out_s), m), 0)
    fit.put(SURV_KM_B_CDF, surv_copy(F64P(unsafe_from_address=req.out_cdf), m), 0)
    fit.put(SURV_KM_B_VARIANCE, surv_copy(F64P(unsafe_from_address=req.out_v), m), 0)
    fit.put(SURV_KM_B_BAND, surv_copy(F64P(unsafe_from_address=req.out_band), 2 * m), 2)
    fit.put(SURV_KM_B_CDF_BAND, surv_copy(F64P(unsafe_from_address=req.out_cdf_band), 2 * m), 2)
    fit.put(SURV_KM_B_TABLE, surv_copy(F64P(unsafe_from_address=req.out_table), s_count * KM_TABLE_COLUMNS),
            KM_TABLE_COLUMNS)
    fit.put(SURV_KM_B_MEDIAN_BAND, surv_copy(F64P(unsafe_from_address=req.out_scalars + 8 * KM_OUT_MEDIAN_LOWER), 2),
            0)
    fit.scalars[SURV_KM_S_MEDIAN] = sc[unsafe_offset=KM_OUT_MEDIAN]
    fit.scalars[SURV_KM_S_ALPHA] = alpha
    fit.scalars[SURV_KM_S_N] = Float64(n)
    _ = len(out)
    # label_: fit's label, else the constructor's, else 'KM_estimate'; ci_labels_: fit's as given (no value: None)
    # (bindings/survival_native_door.mojo:127-131, :196-197)
    var ctor = surv_new_words(slot)
    var ctor_tails: List[Int] = [4]
    ctor.begin(ctor_tails)
    var ctor_label = ctor.tail(3, 4, -1)
    fit.put_text(SURV_KM_B_LABEL, surv_label_text(label, ctor_label, "KM_estimate"))
    fit.put_text(SURV_KM_B_CI_LABELS, surv_text_tail(ci_labels)[0].copy())
    slot[].fit = fit^
    slot[].result = SurvFitBlocks()
    slot[].fitted = True


def surv_read_points(call: MutPointer[MemberCall, MutUntrackedOrigin], who: String, name: String) raises -> Tuple[Int, Int]:
    """The points a fitted curve is read at (KaplanMeierFitter, AalenJohansenFitter): X, one column of finite values;
    their count and address, (0, 0) when not given. The address is host float64 words, or THE FOLD X WORD (negative) of
    a slot whose float32 rows the device widens (lane w833; core/fold_x_wide.mojo), tested there."""
    if not call[].x.given():
        return (0, 0)
    if call[].x.cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if call[].x.data < 0:
        if not member_handoff_finite(call[].route, member_word_view(call[].x.data, call[].x.rows, 1)):
            raise Error("ValueError: " + who + ": X must be finite (NaN or infinity found)")
    else:
        _ = surv_matrix(call[].x, who)
    return (call[].x.rows, call[].x.data)


def _probabilities_there(route: DeviceRoute, view: MemberMatrix) raises:
    """`surv_check_probabilities` of a percentile read's finite probabilities in a slot: they are sorted on the device and
    the smallest and the largest, two words, come home. Float64 words, an earlier call's own, are rounded once for it."""
    var narrow = MemberLeft(MemberHandoff())
    var src = member_handoff_adopt(route, view)
    if view.dtype == MEMBER_F64:
        narrow = MemberLeft(member_handoff_new(route, view.rows, 1))
        member_handoff_narrowed(route, src, member_x_word(narrow.slot.view()), view.rows)
        src.slot = narrow.slot.slot
    var distinct = 0
    var numbers = 0
    var ordered = MemberLeft(member_handoff_sorted(src, 0, distinct, numbers))
    src.slot = -1  # (another owner's)
    var ends = member_handoff_part(ordered.slot, 0, 1, view.rows - 1)
    _ = narrow.slot.given()  # read by the sort above
    var two: List[Float64] = [Float64(ends[0]), Float64(ends[1])]
    surv_check_probabilities(F64P(unsafe_from_address=Int(two.unsafe_ptr())), 2)
    _ = len(two)  # read through its address above


def _km_at(slot: _SlotPtr, call: _CallPtr, kind: Int) raises:
    """A fitted KaplanMeierFitter read at times (or probabilities): bindings/survival_native_door.mojo
    `survival_km_at`'s order and words, its one KmAtRequest. X holds the times (p for percentile), one column."""
    var who = String("KaplanMeierFitter")
    if not slot[].fitted:
        raise Error("ValueError: This KaplanMeierFitter instance is not fitted yet. Call 'fit' first.")
    var opts = surv_options(call)
    var interpolate = (kind == KM_AT_SURVIVAL or kind == KM_AT_CDF) and opts.flag(0)
    var name = String("p") if kind == KM_AT_PERCENTILE else String("times")
    var points = surv_read_points(call, who, name)
    var n_x = points[0]
    var xs = points[1]
    if kind == KM_AT_PERCENTILE and n_x > 0 and xs < 0:
        _probabilities_there(call[].route, member_word_view(xs, n_x, 1))
    elif kind == KM_AT_PERCENTILE and n_x > 0:
        surv_check_probabilities(F64P(unsafe_from_address=xs), n_x)
    var width = 3 if kind == KM_AT_RISK_COUNTS else 1
    var made = SurvOut(call[].route, xs, n_x * width)
    ref fit = slot[].fit
    var req = KmAtRequest()
    req.kind = kind
    req.count = fit.count(SURV_KM_B_TIMELINE)
    req.interpolate = interpolate
    req.n_x = n_x
    req.table_count = fit.count(SURV_KM_B_TABLE) // KM_TABLE_COLUMNS
    req.times = Int(fit.ptr(SURV_KM_B_TIMELINE))
    req.curve = Int(fit.ptr(SURV_KM_B_SURVIVAL))
    req.xs = xs if xs != 0 else made.address()
    req.table = Int(fit.ptr(SURV_KM_B_TABLE))
    req.dst = made.address()
    if n_x > 0:
        var words = req.write()
        surv_run_words(call[].on_cpu(), call[].route.entry, words)
        _ = words^
    slot[].result = made.result(n_x * width, 3 if width == 3 else 0)


# ---------------------------------------------------------------- Cox


def _cox_baseline_parameters(method: Int, knot_count: Int, knots: SurvTail, breaks: SurvTail) raises -> Int:
    """The baseline functions of a stratum (survival/cox_baseline.mojo `cb_slot`'s K), 0 with Breslow's baseline, and
    the refusals of baseline_estimation_method, n_baseline_knots, knots and breakpoints: a value that the chosen
    baseline does not read is refused, never dropped. n_baseline_knots places one knot more than its value, as
    lifelines (`_set_knots`). Once per fit."""
    var who = String("ValueError: CoxPHFitter: ")
    if method != COX_BASELINE_SPLINE and (knot_count != 0 or knots.given()):
        raise Error(who + "n_baseline_knots and knots belong to baseline_estimation_method='spline'")
    if method != COX_BASELINE_PIECEWISE and breaks.given():
        raise Error(who + "breakpoints belong to baseline_estimation_method='piecewise'")
    if method == COX_BASELINE_BRESLOW:
        return 0
    var given = knots if method == COX_BASELINE_SPLINE else breaks
    var name = String("knots") if method == COX_BASELINE_SPLINE else String("breakpoints")
    if given.given():
        surv_vec_check(given.ptr(), given.count, "CoxPHFitter", name)
        for j in range(given.count):  # small-loop(the knots)
            var before = given.ptr()[unsafe_offset=j - 1] if j > 0 else 0.0
            if not (given.ptr()[unsafe_offset=j] > before):
                raise Error(who + name + " must be positive times in ascending order")
    if method == COX_BASELINE_PIECEWISE:
        if given.count < 1:
            raise Error(who + "baseline_estimation_method='piecewise' needs breakpoints")
        return given.count + 1
    if not given.given():
        if knot_count < 2:
            raise Error(who + "baseline_estimation_method='spline' needs n_baseline_knots of at least 2, or knots")
        return knot_count + 1
    if knot_count != 0:
        raise Error(who + "knots and n_baseline_knots are mutually exclusive.")
    if given.count < 2:
        raise Error(who + "knots must hold at least 2 times")
    return given.count


def _cox_baseline_fit(inp: SurvCoxInputs, method: Int, knots: SurvTail, on_cpu: Bool,
                      route: DeviceRoute) raises -> SurvFitBlocks:
    """RUN of an admitted fit with a spline or piecewise baseline (survival/cox_baseline.mojo `CoxBaselineRequest`) and
    its PACK (`surv_cox_pack`, the slopes and the baseline's parameters as one list)."""
    var who = String("ValueError: CoxPHFitter: ")
    if (member_handoff_below(route, member_word_view(inp.t, inp.n, 1), 0, False) if inp.t < 0  # (lane w1132c: a slot)
            else any_not_positive(F64P(unsafe_from_address=inp.t), inp.n)):
        raise Error(who + "a spline or piecewise baseline needs positive durations")
    if inp.step_size != _COX_STEP_SIZE:
        raise Error(who + "fit_options step_size belongs to Breslow's baseline; the spline and piecewise fits search "
            + "their own step")
    var run = SurvCoxRun(inp, 0, 0)
    var count = inp.baseline_k if method == COX_BASELINE_SPLINE else inp.baseline_k - 1
    var places = List[Float64](length=count, fill=0.0)
    if knots.given():
        for j in range(count):  # small-loop(the knots)
            places[j] = knots.ptr()[unsafe_offset=j]
    var req = CoxBaselineRequest(run.req.copy(), method, inp.baseline_k)
    req.knots = Int(places.unsafe_ptr())
    req.knots_given = knots.given()
    req.timeline = Int(inp.timeline.unsafe_ptr()) if len(inp.timeline) > 0 else 0
    req.timeline_count = len(inp.timeline)
    req.start = inp.start
    var words = req.write()
    surv_run_words(on_cpu, route.entry, words)
    _ = words^
    var fit = surv_cox_pack(inp, run)
    fit.put(SURV_COX_B_KNOTS, places^, 0)
    return fit^


def _cox_curve(fit: SurvFitBlocks, x: MemberMatrix, codes: List[Int32], times: Int, nt: Int, want_survival: Bool,
               on_cpu: Bool, entry: EntryRef, dst: Int) raises:
    """A parametric fit's cumulative hazards or survival, nt x m, at any times, into `dst` (max(nt m, 1) words): the model's
    own function, never a read between the baseline's table rows."""
    var p = Int(fit.scalars[SURV_COX_S_P])
    var m = x.rows
    var req = CoxCurveRequest()
    req.m = m
    req.p = p
    req.x = x.data
    req.params = Int(fit.ptr(SURV_COX_B_PARAMS))
    req.strata = Int(fit.scalars[SURV_COX_S_K]) if fit.scalars[SURV_COX_S_STRATIFIED] != 0.0 else 1
    req.k = (fit.count(SURV_COX_B_PARAMS) - p - 1) // req.strata + 1  # `cb_parameters` read back
    req.model = COX_BASELINE_SPLINE if fit.count(SURV_COX_B_KNOTS) == req.k else COX_BASELINE_PIECEWISE
    req.knots = Int(fit.ptr(SURV_COX_B_KNOTS))
    req.codes = Int(codes.unsafe_ptr())
    req.times = times
    req.nt = nt
    req.want_survival = want_survival
    req.dst = dst
    if m > 0 and nt > 0:
        var words = req.write()
        surv_run_words(on_cpu, entry, words)
        _ = words^


def _cox_baseline_at_means(fit: SurvFitBlocks, on_cpu: Bool, entry: EntryRef) raises -> List[Float64]:
    """A parametric fit's cumulative hazard at the covariates' means, times x strata, at the baseline table's times
    (one row a stratum through `_cox_curve`). Once per read of a median, percentile or expectation."""
    var p = Int(fit.scalars[SURV_COX_S_P])
    var strata = Int(fit.scalars[SURV_COX_S_K]) if fit.scalars[SURV_COX_S_STRATIFIED] != 0.0 else 1
    var rows = List[Float64](length=strata * p, fill=0.0)
    var codes = List[Int32](length=strata, fill=Int32(0))
    var mean = fit.ptr(SURV_COX_B_MEAN)
    for s in range(strata):  # small-loop(strata x p)
        codes[s] = Int32(s)
        for j in range(p):
            rows[s * p + j] = mean[unsafe_offset=j]
    var x = MemberMatrix(Int(rows.unsafe_ptr()), strata, p, MEMBER_F64)
    var nt = fit.count(SURV_COX_B_BASE_TIMES)
    var made = List[Float64](length=max(strata * nt, 1), fill=0.0)
    _cox_curve(fit, x, codes, Int(fit.ptr(SURV_COX_B_BASE_TIMES)), nt, False, on_cpu, entry, Int(made.unsafe_ptr()))
    _ = len(rows)
    _ = len(codes)
    return made^


def _cox_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """CoxPHFitter.fit: bindings/survival_cox_door.mojo `survival_cox_fit` (UNPACK `cox_fit_admit`, RUN
    `cox_fit_run`, PACK `cox_fit_pack`) on typed words."""
    var who = String("CoxPHFitter")
    var ctor = surv_new_words(slot)
    var ctor_tails: List[Int] = [_COX_W_KNOTS, _COX_W_BREAKS, 8, 6]
    ctor.begin(ctor_tails)
    var knots = ctor.tail(_COX_W_KNOTS_FORM, _COX_W_KNOTS, -1)
    var breaks = ctor.tail(_COX_W_BREAKS_FORM, _COX_W_BREAKS, -1)
    var method = Int(ctor.word(_COX_W_METHOD))
    var ctor_strata = ctor.tail(7, 8, -1)
    var pen_tail = ctor.tail(5, 6, 4)
    var opts = surv_options(call)
    var tails: List[Int] = [0, 2, 4, 6, 8, 10, 12]
    opts.begin(tails)
    var ev = opts.tail(19, 0, -1)
    var st = opts.tail(1, 2, -1)
    var wt = opts.tail(3, 4, -1)
    var cl = opts.tail(5, 6, -1)
    var ip = opts.tail(7, 8, -1)
    var tl = opts.tail(9, 10, -1)
    var en = opts.tail(11, 12, -1)
    # strata: one mechanism, two spellings (bindings/survival_cox_door.mojo:225-229)
    if ctor_strata.given() and st.given():
        raise Error("ValueError: CoxPHFitter: strata was given to the constructor and to fit; give it once")
    var strata = st if st.given() else ctor_strata
    var inp = SurvCoxInputs(who)
    inp.alpha = slot[].params[1]
    inp.ties = Int(slot[].params[2])
    inp.l1 = slot[].params[3]
    inp.robust = opts.flag(18)
    inp.baseline_k = _cox_baseline_parameters(method, Int(ctor.word(_COX_W_KNOT_COUNT)), knots, breaks)
    surv_cox_admit_data(inp, call[].x, call[].y, ev, wt, strata, cl, ip, tl, en, opts, 13, call[].route)
    # a parametric baseline's parameters are penalized too, but for its constant (survival/cox_baseline.mojo)
    var penalized = inp.p if inp.baseline_k == 0 else cb_parameters(inp.p, inp.k, inp.baseline_k) - 1
    inp.pen = surv_penalties(Int(ctor.word(5)), ctor.word(4), pen_tail, penalized, who)
    var fit: SurvFitBlocks
    if method == COX_BASELINE_BRESLOW:
        fit = surv_cox_fit(inp, call[].on_cpu(), call[].route.entry, 0)
        fit.put(SURV_COX_B_KNOTS, List[Float64](), 0)
    else:
        fit = _cox_baseline_fit(inp, method, knots if method == COX_BASELINE_SPLINE else breaks, call[].on_cpu(),
                                call[].route)
    # CoxPHFitter's own block: the TEXT strata classes (empty for numeric strata or none)
    fit.put_text(SURV_COX_B_STRATA_TEXT, inp.strata_text.copy())
    slot[].fit = fit^
    slot[].result = SurvFitBlocks()
    slot[].fitted = True
    _ = inp^


def surv_cox_predict_into(fit: SurvFitBlocks, x: MemberMatrix, kind: Int, q: Float64, times: SurvTail,
                          strata: SurvTail, who: String, on_cpu: Bool, route: DeviceRoute) raises -> SurvFitBlocks:
    """A fitted Cox model read (bindings/survival_cox_door.mojo `survival_cox_predict` :565-630): X's columns, the
    strata codes, the times (the caller's for a curve, else timeline_), one CoxPredictRequest; the result (a curve
    n_times x n_rows, else n_rows values)."""
    var p = Int(fit.scalars[SURV_COX_S_P])
    var shape = surv_matrix(x, who)
    var m = shape[0]
    if shape[1] != p:
        raise Error("ValueError: " + who + ": X has " + String(shape[1]) + " columns; the model was fitted with "
            + String(p))
    var strata_codes = surv_cox_strata_codes(fit, strata, m, who)
    if kind == COX_PERCENTILE and not (q >= 0.0 and q <= 1.0):
        # p's range after X and the strata, where the door checks it (bindings/survival_cox_door.mojo:584-587;
        # audit-p3-n-surv: it was checked before X)
        raise Error("ValueError: " + who + ": p must be in [0, 1]")
    var curve = kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION
    var times_address = Int(fit.ptr(SURV_COX_B_TIMELINE))
    var nt = fit.count(SURV_COX_B_TIMELINE)
    if curve and times.given():
        surv_vec_check(times.ptr(), times.count, who, "times")
        times_address = times.address
        nt = times.count
    if curve and fit.count(SURV_COX_B_PARAMS) > p:
        var values = SurvOut(route, x.data, m * nt)
        _cox_curve(fit, x, strata_codes, times_address, nt, kind == COX_SURVIVAL_FUNCTION, on_cpu, route.entry,
                   values.address())
        _ = len(strata_codes)
        return values.result(m * nt, m)
    var width = nt if curve else 1
    var made = SurvOut(route, x.data, m * width)
    var req = CoxPredictRequest()
    req.m = m
    req.p = p
    req.kind = kind
    req.q = q
    req.x = x.data
    req.params = Int(fit.ptr(SURV_COX_B_PARAMS))
    req.mean = Int(fit.ptr(SURV_COX_B_MEAN))
    req.times = times_address
    req.nt = nt
    req.base_t = Int(fit.ptr(SURV_COX_B_BASE_TIMES))
    req.nb = fit.count(SURV_COX_B_BASE_TIMES)
    req.strata = Int(strata_codes.unsafe_ptr())
    req.k = Int(fit.scalars[SURV_COX_S_K]) if fit.scalars[SURV_COX_S_STRATIFIED] != 0.0 else 1
    req.cumulative = Int(fit.ptr(SURV_COX_B_BASE_CUMULATIVE))
    var at_means = List[Float64]()
    if fit.count(SURV_COX_B_PARAMS) > p and (kind == COX_MEDIAN or kind == COX_PERCENTILE or kind == COX_EXPECTATION):
        # the request's rows are relative to the covariates' means; a parametric fit's table is at their medians
        at_means = _cox_baseline_at_means(fit, on_cpu, route.entry)
        req.cumulative = Int(at_means.unsafe_ptr())
    req.out = made.address()
    req.width = width
    if m > 0:
        var words = req.write()
        surv_run_words(on_cpu, route.entry, words)
        _ = words^
    _ = len(at_means)
    _ = len(strata_codes)
    return made.result(m * width, m if curve else 0)


def _cox_residuals(slot: _SlotPtr, call: _CallPtr) raises:
    """CoxPHFitter.compute_residuals (task T17; lifelines' `compute_residuals(training_dataframe, kind)`, the
    DataFrame's columns given as X, the durations and the keywords event_observed, strata, weights, entry): the data
    admitted as the fit admits it (X's columns, the durations, events 0 / 1, positive weights, the fitted strata
    labels, entry times before their durations), then one survival request (RUN_COX_RESID: survival/run.mojo
    `cox_resid_host` on the host column, survival/cox_resid_device.mojo on a GPU column) over the fitted model's
    words. The RESULT: the residual table in lifelines' row order (martingale / deviance: duration, event, residual;
    score, delta_beta: one column per covariate; the Schoenfeld kinds: the event rows only) and each row's caller
    index (lifelines' DataFrame index). Ties as fitted (Efron or Breslow); weights as lifelines (the score and
    delta_beta residuals weighted, the Schoenfeld risk sets weighted, martingale and deviance unweighted)."""
    var who = String("CoxPHFitter")
    ref fit = slot[].fit
    var opts = surv_options(call)
    var tails: List[Int] = [0, 3, 5, 7]
    opts.begin(tails)
    var ev = opts.tail(8, 0, -1)
    var st = opts.tail(2, 3, -1)
    var wt = opts.tail(4, 5, -1)
    var en = opts.tail(6, 7, -1)
    var kind = Int(opts.word(1))
    if kind < COX_RESID_MARTINGALE or kind > COX_RESID_DELTA_BETA:
        raise Error("ValueError: CoxPHFitter: kind must be in ['schoenfeld', 'score', 'delta_beta', 'deviance', "
            + "'martingale', 'scaled_schoenfeld']")
    var p = Int(fit.scalars[SURV_COX_S_P])
    if fit.count(SURV_COX_B_PARAMS) > p:
        # lifelines too: its spline and piecewise models have no compute_residuals
        raise Error("ValueError: CoxPHFitter: compute_residuals reads the partial likelihood's risk sets, which a fit "
            + "with a spline or piecewise baseline has not; fit with baseline_estimation_method='breslow'")
    var shape = surv_matrix(call[].x, who)
    var n = shape[0]
    if shape[1] != p:
        raise Error("ValueError: " + who + ": X has " + String(shape[1]) + " columns; the model was fitted with "
            + String(p))
    if n < 1:
        raise Error("ValueError: " + who + ": X must hold at least one subject")
    var n_t = surv_durations(call[].y, who)
    if n_t != n:
        raise Error("ValueError: " + who + ": durations has " + String(n_t) + " values for " + String(n) + " rows")
    var t_there = call[].y.data < 0  # (durations in a slot: the host's tests of them, made there)
    if t_there and not member_handoff_finite(call[].route, member_word_view(call[].y.data, n, 1)):
        raise Error("ValueError: " + who + ": durations must be finite (NaN or infinity found)")
    var ones = List[Float64](length=n if (not ev.given() or not wt.given()) else 0, fill=1.0)
    var e_at = Int(ones.unsafe_ptr())
    if ev.given():
        surv_events(ev, n, who)
        if any_not_binary(ev.ptr(), n):
            raise Error("ValueError: " + who + ": event_observed must hold 0 and 1 (or False and True)")
        e_at = ev.address
    var w_at = Int(ones.unsafe_ptr())
    if wt.given():
        surv_weights(wt, n, who)
        w_at = wt.address
    var codes = surv_cox_strata_codes(fit, st, n, who)
    var has_entry = False
    var entry_at = Int(ones.unsafe_ptr()) if len(ones) > 0 else w_at  # read only with entry times
    if en.given():
        surv_vec_check(en.ptr(), en.count, who, "entry")
        if en.count != n:
            raise Error("ValueError: " + who + ": entry has " + String(en.count) + " values for " + String(n)
                + " rows")
        if (member_handoff_below(call[].route, member_word_view(call[].y.data, n, 1), en.address, False) if t_there
                else any_at_or_after(en.ptr(), F64P(unsafe_from_address=call[].y.data), n)):
            raise Error("ValueError: " + who + ": every entry time must be before its duration (a subject is at "
                + "risk on (entry, duration])")
        has_entry = True
        entry_at = en.address
    var stratified = fit.scalars[SURV_COX_S_STRATIFIED] != 0.0
    var cols = COX_RESID_TABLE_COLUMNS if kind <= COX_RESID_DEVIANCE else p
    # rows in a slot: the table in one of n x cols float64 words, of which the kinds that keep the event rows alone fill, and
    # answer, their first; each row's caller index is a label of the table and comes to the host with their count
    var made = SurvOut(call[].route, call[].x.data, n * cols)
    var out_index = List[Float64](length=max(n, 1), fill=0.0)
    var out_rows = List[Float64](length=1, fill=0.0)
    var req = CoxResidRequest()
    req.n = n
    req.p = p
    req.k = Int(fit.scalars[SURV_COX_S_K]) if stratified else 1
    req.has_strata = stratified
    req.ties = Int(slot[].params[2])
    req.kind = kind
    req.x = call[].x.data
    req.t = call[].y.data
    req.e = e_at
    req.w = w_at
    req.codes = Int(codes.unsafe_ptr())
    req.has_entry = has_entry
    req.entry = entry_at
    req.mean = Int(fit.ptr(SURV_COX_B_MEAN))
    req.std = Int(fit.ptr(SURV_COX_B_STD))
    req.params = Int(fit.ptr(SURV_COX_B_PARAMS))
    req.variance = Int(fit.ptr(SURV_COX_B_VARIANCE))
    req.scale_events = Int(fit.scalars[SURV_COX_S_EVENTS])
    req.base_t = Int(fit.ptr(SURV_COX_B_BASE_TIMES))
    req.nb = fit.count(SURV_COX_B_BASE_TIMES)
    req.cumulative = Int(fit.ptr(SURV_COX_B_BASE_CUMULATIVE))
    req.out = made.address()
    req.out_index = Int(out_index.unsafe_ptr())
    req.out_rows = Int(out_rows.unsafe_ptr())
    var words = req.write()
    surv_run_words(call[].on_cpu(), call[].route.entry, words)
    _ = words^
    var rows = Int(out_rows[0])
    var result = made.result(rows * cols, cols)  # the room itself, no copy
    result.put(1, surv_take(out_index^, rows), 0)
    slot[].result = result^
    _ = len(ones)
    _ = len(codes)


def _cox_predict(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """The CoxPHFitter reads (module note's queries)."""
    var who = String("CoxPHFitter")
    if not slot[].fitted:
        raise Error("ValueError: This CoxPHFitter instance is not fitted yet. Call 'fit' first.")
    if query == SURV_Q_COX_LR_TEST:
        # the likelihood-ratio read (bindings/survival_cox_door.mojo:553-564): statistic, p-value, degrees of freedom
        var dof = Int(slot[].fit.scalars[SURV_COX_S_P])
        var lr = cox_lr_test(slot[].fit.scalars[SURV_COX_S_LOGLIK], slot[].fit.scalars[SURV_COX_S_LL_NULL], dof)
        var result = SurvFitBlocks()
        var a: List[Float64] = [lr[0]]
        var b: List[Float64] = [lr[1]]
        var c: List[Float64] = [Float64(dof)]
        result.put(0, a^, 0)
        result.put(1, b^, 0)
        result.put(2, c^, 0)
        slot[].result = result^
        return
    if call[].x.data < 0 and not member_handoff_finite(call[].route, member_word_view(call[].x.data, call[].x.rows,
                                                                                      call[].x.cols)):
        # (lane w1132c) rows in a slot: the host's test of them (`surv_matrix`), made there
        raise Error("ValueError: " + who + ": X must be finite (NaN or infinity found)")
    if query == SURV_Q_COX_RESIDUALS:
        _cox_residuals(slot, call)
        return
    var kind = COX_PARTIAL_HAZARD
    if query == SURV_Q_COX_LOG:
        kind = COX_LOG_PARTIAL_HAZARD
    elif query == SURV_Q_COX_CUMULATIVE:
        kind = COX_CUMULATIVE_HAZARD
    elif query == SURV_Q_COX_SURVIVAL:
        kind = COX_SURVIVAL_FUNCTION
    elif query == SURV_Q_COX_MEDIAN:
        kind = COX_MEDIAN
    elif query == SURV_Q_COX_PERCENTILE:
        kind = COX_PERCENTILE
    elif query == SURV_Q_COX_EXPECTATION:
        kind = COX_EXPECTATION
    elif query >= 0:
        raise Error("RuntimeError: unknown CoxPHFitter read " + String(query))
    var opts = surv_options(call)
    var q = 0.5
    var strata = SurvTail(0, 0, 0)
    var times = SurvTail(0, 0, 0)
    if kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION:
        var tails: List[Int] = [0, 3]
        opts.begin(tails)
        times = opts.tail(4, 0, 1)
        strata = opts.tail(2, 3, -1)
    else:
        var tails: List[Int] = [0]
        opts.begin(tails)
        strata = opts.tail(1, 0, -1)
        if kind == COX_PERCENTILE:
            q = opts.word(2) if opts.count > 2 else 0.5  # no keyword given: p's default (its range: below)
    slot[].result = surv_cox_predict_into(slot[].fit, call[].x, kind, q, times, strata, who, call[].on_cpu(),
                                          call[].route)


# ---------------------------------------------------------------- export / import


def surv_export(fit: SurvFitBlocks, result: SurvFitBlocks, fitted: Bool, mut call: MemberCall, who: String) raises:
    """A view of one block the state owns (valid until its next fit, call, import or free): SCALARS, FAMILY + i,
    FAMILY + SURV_RESULT_BLOCK + j (the last call's RESULT arrays); by index: 0 the scalars, 1.. the arrays."""
    if not fitted:
        raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call.block
    var count = 1 + len(fit.blocks)
    var by_index = (call.flags & MEMBER_BLOCK_BY_INDEX) != 0
    if by_index:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member has " + String(count) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call.dst = MemberMatrix(Int(fit.scalars.unsafe_ptr()), 1, len(fit.scalars), MEMBER_F64)
    elif (not by_index and block >= MEMBER_BLOCK_FAMILY + SURV_RESULT_BLOCK
          and block < MEMBER_BLOCK_FAMILY + SURV_RESULT_BLOCK + SURV_RESULTS):
        # a named read of the last call's RESULT (a by-index walk reads the FITTED blocks only: a fit with more than
        # SURV_RESULT_BLOCK blocks, CauseSpecificCoxFitter's per-cause models, is walked whole; audit-p3-n-surv)
        var j = block - MEMBER_BLOCK_FAMILY - SURV_RESULT_BLOCK
        if j >= len(result.blocks):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member's last call kept no result " + String(j))
        call.dst = result.view(j)
    elif block >= MEMBER_BLOCK_FAMILY and block < MEMBER_BLOCK_FAMILY + len(fit.blocks):
        call.dst = fit.view(block - MEMBER_BLOCK_FAMILY)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member has no fitted block " + String(block))
    call.block = block
    call.out_cols = count


def surv_import(mut fit: SurvFitBlocks, mut fitted: Bool, mut call: MemberCall, blocks: Int, scalars: Int,
                who: String) raises:
    """Copy one block in (float64; a 1 x n view is a vector); MEMBER_IMPORT_DONE completes the state: every array
    and the scalars of its kind present, no more and no fewer (`saved_state_check`). The first block of a state replaces a
    fitted one whole, so that no array of the old one stands in for one the new state lacks."""
    var x = call.x
    if fitted:
        fit = SurvFitBlocks()
        fitted = False
    if call.block >= MEMBER_BLOCK_FAMILY and call.block < MEMBER_BLOCK_FAMILY + blocks and x.dtype == MEMBER_U8:
        # a TEXT block (label_, ci_labels_, the TEXT strata classes): its UTF-8 values as exported (none: empty)
        var bytes = x.rows * x.cols if (x.data != 0 and x.rows > 0 and x.cols > 0) else 0
        var text = List[UInt8](length=bytes, fill=UInt8(0))
        if bytes > 0:
            unsafe_memcpy(dest=text.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=x.data),
                          count=bytes)
        fit.put_text(call.block - MEMBER_BLOCK_FAMILY, text^)
    elif call.block == MEMBER_BLOCK_SCALARS or (call.block >= MEMBER_BLOCK_FAMILY
                                                and call.block < MEMBER_BLOCK_FAMILY + blocks):
        if x.rows > 0 and not x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " block is dense host float64 (a TEXT block: host bytes)")
        var words = surv_copy(F64P(unsafe_from_address=x.data), x.rows * x.cols if x.rows > 0 else 0)
        if call.block == MEMBER_BLOCK_SCALARS:
            fit.scalars = words^
        else:
            fit.put(call.block - MEMBER_BLOCK_FAMILY, words^, x.cols if x.rows > 1 else 0)
    elif call.block != 0 or (call.flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member has no fitted block " + String(call.block)
            + " (a saved state that holds one was written by another version of Mojolearn)")
    if (call.flags & MEMBER_IMPORT_DONE) == 0:
        return
    saved_state_check(who, len(fit.scalars), scalars, len(fit.blocks), blocks)
    fitted = True


def _who(kind: Int) -> String:
    return String("KaplanMeierFitter") if kind == SURV_KIND_KM else String("CoxPHFitter")


def _survival_run(slot: _SlotPtr, call: _CallPtr, operation: Int, kind: Int) raises:
    """FIT or PREDICT of one state, X and y already read as float64 (`_survival_member`). A FIT that raises keeps
    the previous fit (module note: each fit writes the slot only at its end)."""
    if operation == MEMBER_OP_FIT:
        if call[].fit_output != 0:
            member_unsupported(_who(kind), call[].fit_output)
        if call[].weights.rows > 0:
            raise Error("TypeError: mojolearn core: " + _who(kind) + ".fit takes its weights as the keyword weights")
        if kind == SURV_KIND_KM:
            _km_fit(slot, call)
        else:
            _cox_fit(slot, call)
        return
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if kind == SURV_KIND_KM:
        var at = KM_AT_SURVIVAL
        if query == SURV_Q_KM_CDF:
            at = KM_AT_CDF
        elif query == SURV_Q_KM_PERCENTILE:
            at = KM_AT_PERCENTILE
        elif query == SURV_Q_KM_AT_RISK:
            at = KM_AT_RISK_COUNTS
        elif query != -1 and query != SURV_Q_KM_SURVIVAL:
            raise Error("RuntimeError: unknown Kaplan-Meier read " + String(query))
        _km_at(slot, call, at)
    else:
        _cox_predict(slot, call, query)


def _survival_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0 or not member_handoff_route(call[].route):
            return _CAPABILITIES
        if _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))[].kind == SURV_KIND_KM:
            # KaplanMeierFitter's reads take their times, or probabilities, from a hand-off slot (lane w833: `_km_at`, the
            # one body of all five); its fit, which has no X, its durations (lane w1132c: the y bit is asked beside the
            # fit's own)
            return _CAPABILITIES | (MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY | MEMBER_DEVICE_X_FIT
                                    | MEMBER_DEVICE_Y_FIT)
        # (lane w1132c) CoxPHFitter's covariates and durations, and every read's rows: each upload of the family widens a
        # slot's float32 words where they lie (survival/device_words.mojo `surv_up_w`), and the fit's sorts are there
        return _CAPABILITIES | (MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY)
    if operation == MEMBER_OP_NEW:
        if not call[].params or call[].param_count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a survival member takes its NEW words (kind first)")
        var words = F64P(unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        if kind == SURV_KIND_KM:
            if call[].param_count < SURV_KM_WORDS:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KaplanMeierFitter member takes at least " + String(SURV_KM_WORDS)
                    + " words")
        elif kind == SURV_KIND_COX:
            if call[].param_count < SURV_COX_WORDS:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CoxPHFitter member takes at least " + String(SURV_COX_WORDS) + " words")
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown survival member kind " + String(kind))
        call[].state = _mint(words, call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # every read keeps its output in a RESULT (module note): nothing is sized before the call
        member_unsupported("survival", operation)
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    if operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT:
        # X and y AS GIVEN (SURV_AS_GIVEN): read here as dense row-major float64, no copy of a float64 row-major view;
        # the caller's views are put back after the call (the door reads its own call words after the member)
        var given_x = call[].x
        var given_y = call[].y
        var x_held = List[Float64]()
        var y_held = List[Float64]()
        if given_x.data >= 0:  # (a hand-off slot's word stays: `_km_at`)
            call[].x = surv_cast_f64(given_x, x_held)
        if given_y.data >= 0:
            call[].y = surv_cast_f64(given_y, y_held)
        try:
            _survival_run(slot, call, operation, kind)
        finally:
            call[].x = given_x
            call[].y = given_y
        _ = len(x_held)  # read through the views above until the call returned
        _ = len(y_held)
    elif operation == MEMBER_OP_EXPORT:
        if surv_answer_view(slot[].result, call[]):
            return 0  # (lane w1132c: the last read's answer, where it lies)
        var text_strata = (kind == SURV_KIND_COX and call[].block == MEMBER_BLOCK_FAMILY + SURV_COX_B_STRATA
                and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0
                and slot[].fit.is_text(SURV_COX_B_STRATA_TEXT)  # a block id, not a flag: off the `.flags` line
                and len(slot[].fit.texts[SURV_COX_B_STRATA_TEXT]) > 0)
        if text_strata:
            # strata_ of a fit on TEXT strata labels: the TEXT classes (Python's strata_ of str), not the empty
            # float64 block (a by-index walk still carries both blocks)
            call[].block = MEMBER_BLOCK_FAMILY + SURV_COX_B_STRATA_TEXT
        surv_export(slot[].fit, slot[].result, slot[].fitted, call[], _who(kind))
        if text_strata:
            # marked TEXT (MOJOLEARN_DTYPE_TEXT 5, core/member_schema_types.mojo SCHEMA_DTYPE_TEXT): the schema's strata_
            # is float64 for a numeric fit, so a U8 view was refused 'stored with dtype 4' by the attribute read
            call[].dst.dtype = _DTYPE_TEXT
    elif operation == MEMBER_OP_IMPORT:
        var blocks = SURV_KM_BLOCKS if kind == SURV_KIND_KM else SURV_COX_OWN_BLOCKS
        var scalars = SURV_KM_SCALARS if kind == SURV_KIND_KM else SURV_COX_SCALARS
        surv_import(slot[].fit, slot[].fitted, call[], blocks, scalars, _who(kind))
    else:
        member_unsupported(_who(kind), operation)
    return 0


def survival_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of family 44 SURVIVAL (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var handed = MemberHanded(_CallPtr(unsafe_from_address=address), operation, "survival", fits=True)
        var word = 0
        try:
            word = _survival_member(operation, address)
        finally:
            handed.close(_CallPtr(unsafe_from_address=address))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
