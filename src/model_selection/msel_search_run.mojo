# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED SEARCH RUN (lane mf-search4, 2026-11-23): GridSearchCV and
RandomizedSearchCV fitted over NATIVE MEMBERS with Mojo values only, the
body of the search META kind (core/ensemble_member.mojo,
`META_SEARCH_CLASSIFIER` / `META_SEARCH_REGRESSOR`) and callable from a Mojo
test. No Python: no Python object parameter, field, local or import.

What the UNPACK hands over (`MselSearchPlan`): one `MemberPlan` per
CANDIDATE (the base estimator's clone with the candidate's parameters set,
admitted as a member by the boundary: its parameter words ARE the
candidate's typed row), each candidate kind's capability mask, the fit's X
(host float32, rows x cols), y (int32 class codes 0 .. classes-1 for a
classifier, float32 targets for a regressor; one column), the int cv's fold
count, the scoring word and the metric program route.

The RUN, in the door's order (bindings/msel_search_door.mojo
`msel_search_fit`, as the deleted units of bindings/msel_cv_door.mojo ran it):
  1. THE FOLDS of the int cv, `check_cv(cv, y, classifier)`: StratifiedKFold
     over the codes for a classifier, KFold for a regressor, unshuffled, by
     xtrees/glue_calls.mojo `xt_device_folds` (the folds CalibratedClassifierCV
     and Stacking already take). Each fold's test rows (and train rows when
     train scores are asked) are gathered ONCE and shared by every candidate.
  2. THE UNITS: every (candidate, fold), candidate-major (unit u = c * folds +
     f, the door's order), fitted on the fold's train rows as ONE native
     member set per WAVE (core/member_set_run.mojo: the GIL-free kinds on host
     workers; a wave holds as many units as there are host cores, or the
     search's n_jobs, so at most one gathered train block per worker lives).
  3. THE SCORES of each unit on its test rows (and train rows): scoring None,
     the member's own score (`MEMBER_OP_SCORE`: the estimator's `score`, what
     the door's member route reads); a named scorer or SEVERAL (multi-metric,
     `scorers`; lane mf-metric4), each scorer's member response (predict,
     predict_proba or decision_function: asked ONCE per unit and side for
     every scorer that reads it, as scikit-learn's multimetric scorer caches
     it) and THE SCORER'S METRIC PROGRAM (core/msel_scorer_run.mojo
     `msel_scorer_value`: the builder the metric's own door calls, through
     bindings/arena_prog_run.mojo `metric_inputs_run`). The member calls run
     on host workers when every kind of the wave is GIL-free, else one after
     the other on this thread; the metric programs run one after the other
     (each is one program of the x_metrics runner, on its one context).
  4. A FAILING UNIT: with error_score='raise' (`tolerate` False) the first
     failing unit's words, in unit order, after the wave's states are
     released; with a number, the failing fit's (or side's) scores are that
     value, as the door's `_fit_and_score` writes them.
  5. THE TABLES (bindings/msel_search_stats_run.mojo, the door's own passes):
     per scorer and candidate the mean and standard deviation over the folds,
     the 'min' ranks; the best candidate (the first of rank 1) and its mean
     by the refit scorer (`refit_scorer`, refit=<name>; the one scorer
     otherwise).
  6. THE REFIT (`refit`; refit=False fits nothing): the best candidate's
     plan fitted on every row (a set of one); its state is the result's
     `best_state`, owned by the caller. Every fold state was released
     (scikit-learn keeps none).
THE RESIDENT ROUTE (lane mf-search5; `msel_search_rows`): when the caller
hands a resident scope and X's pin (`scope`, `pin`: the search's own fit door
opens the scope the old DeviceRows units opened, and the boundary reads it
with the search's own `device`), a candidate whose member reads row numbers
(`MEMBER_CAN_ROW_INDEX`) takes EVERY side, the fit's and each score's, as the
whole X plus the side's int32 rows: no host gather, and its device gathers
the rows out of one resident base (the old route's device take). The pin is
offered on those calls only for the candidates of ONE image (the first
candidate that keeps X resident, `MEMBER_CAN_SCOPE`, and every candidate of
the same family, kind and route): their calls share one scope cache, which
publishes X at most once, so the caller's ONE reference covers the whole
fit. The moment a cache takes it, the RUN writes the token at `kept_at`
(THE PIN RULE, core/member_abi.mojo). Without a scope every side is the
gathered block, as before.

A CLUSTERER BASE (lane mf-cluster5): a non-classifier search whose scorers
are all clustering scorers (core/msel_scorer_run.mojo `msel_scorer_cluster`)
folds by KFold as any non-classifier, asks its members' predict as cluster
ids (int32), and scores them against the targets' float32 words of integer
labels (the label-pair scorers through the metrics image's cluster entry,
`cluster`, resolved by the UNPACK).

The fit notices of every unit (in unit order) and of the refit are handed
over for the caller's PACK; each unit's words hold, after its fit notices,
the warnings its scores' public metrics raise (lane mf-score5: test side,
then train side, in the scorers' order; core/member_notices.mojo
MEMBER_NOTICE_METRIC_*).

THE CV TOOLS (lane mf-msel5): cross_validate, cross_val_score,
learning_curve and cross_val_predict are this RUN over ONE candidate (the
door's carrier search, cv = the door's own folds as given folds;
learning_curve's are its size-major (train[:size], test) units). The RUN
then also answers, per unit, its fit's and its test scores' wall-clock
seconds (`fit_seconds`, `score_seconds`: scikit-learn's `_fit_and_score`
clocks: the fit, then the test side's scoring only); with `keep` every
unit's fitted state, OWNED by the caller (`unit_states`; return_estimator;
a kind that borrows its fit buffers owns its rows first, MEMBER_EXPORT_OWN,
since its gathered train block goes with the wave); with `indices` each fold's train and test rows
(`fold_train`, `fold_test`); with `respond` (a response op, -1: none) no
scorer at all: each unit's test-side response (cross_val_predict's method)
written straight into the caller's result buffer at the unit's test rows
(`respond_dst`, lane mf-msel5b: `_place_response`, scikit-learn's placement
and its `_enforce_prediction_order` for a fold that lacks a class; no copy
between the member's answer and the result), or, for a caller that lent X on
the device (lane w1177, `respond_dtype` below 0), left there in the rows'
order (model_selection/msel_response_there.mojo). Given folds whose test rows are
the same rows (a learning curve's sizes of one fold) share ONE gathered test
block (`_same_rows`), as the door's units reused it; a side that is one run
of consecutive rows is a view of X (no gather; the old MSEL_CV_SLICE_BIT
route's views).

FOLDS THAT LACK A CLASS and FITS WITHOUT A TARGET (lane mf-msel5b): the
section notes at their code in `msel_search_run`.

SERIAL BY NATURE: the waves follow one another (each bounds the gathered
blocks); inside a wave every unit is independent and runs on the workers.
"""
from core.native_unit_os_threads_run import native_unit_cores
from core.arena_prog_run import MetricRoute, metric_inputs_run
from model_selection.msel_search_stats_run import msel_row_means, msel_row_stds, msel_rank_scores, msel_rank_best
from core.entry_table import EntryRef, entry_ref_unresolved
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from std.sys.compile import is_defined
from core.host_parallel import host_parallelize
# lane seams (2026-12-10): the scorers' table from core (moved there unchanged) and the value through its seam
# (core/seam_scorer.mojo: the direct call in the single library), not the metric runs (rule b)
from core.seam_scorer import seam_msel_scorer_value
# lane w978: the class's own R^2 of a regressor (scoring=None), the library's one float64 body, through the seam the
# meta-estimators' scores take (ensemble/ensemble_member.mojo: the same unit links it already)
from core.seam_metrics import seam_score_r2_weighted
from core.metric_codes import REG_R2
from core.msel_scorer_words import (
    MselScorer, MselScorerOptions, msel_scorer_row, msel_scorer_regression,
    msel_scorer_float_labels, msel_scorer_float_proba,
    msel_scorer_positive, msel_scorer_ap, msel_scorer_cluster, msel_scorer_cluster_entry,
    msel_scorer_code, msel_scorer_weighted, SCORER_WEIGHTS_OK,  # lane w1001: the scores of a weighted search
    SCORER_MEMBER, SCORER_ACCURACY, SCORER_POSITIVE_ABSENT, SCORER_POSITIVE_KIND, SCORER_POSITIVE_MIXED,
    SCORER_NUMBER_WORDS, SideLabels,
)
from core.io.io_core import member_word_view
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_slot, fold_x_word
from core.io.io_core import (  # lane w1069: the answers that stay on the device
    MemberHandoff, member_device_x, member_handoff_input, member_handoff_new, member_handoff_route, member_handoff_routes_match,
    member_handoffs_free,
)
# lane w1090e: y in a hand-off slot (`_fold_targets_there`)
from core.io.io_words import member_handoff_class_counts, member_handoff_mapped
from core.io.io_core import member_handoff_free, member_handoff_home
from core.io.io_columns import member_handoff_columns
from core.member_slot_folds import slot_codes_by_output  # lane w1177: several outputs' codes (`_fold_outputs_there`)
from core.abi.abi_residency import MEMBER_CODES_OF_DECISION, MEMBER_CODES_OF_PROBA, MEMBER_DEVICE_DST_PREDICT
from core.abi.abi_core import MEMBER_OP_CAPABILITIES
from core.abi.abi_reads import MEMBER_READS_MEMBERS  # (`_serves_members`)
# lane w1443: a wave's own scores in one request (`_scores_together`)
from core.abi.abi_reads import MEMBER_READS_PREDICT_MEMBERS, MEMBER_READS_SCORE_MEMBERS
from core.abi.abi_members import MEMBERS_ALONE, MEMBERS_FITTED, MemberFitMembers, member_ask_members
# audit w1090g: a candidate's two hand-off bits of a fit (`msel_candidate_mask`), and whose store the glue reads
# (`msel_glue_holds`)
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT
from core.device_route import DEVICE_CPU
from core.entry_table import entry_ref_word
from xtrees.glue_abi import XT_OP_COUNT
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.metric_route import MAP_LARGEST, MAP_LOG, MetricKeptInputs
from core.admitted_refusals import meta_nonfinite_member
# lane nested-meta: a nested estimator's call-stage option words
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, MemberRef, member_call, member_call_of, member_outputs_of, member_free, member_new,
    member_own, MEMBER_OP_SCORE, MEMBER_OP_PREDICT, member_output_dtype, MEMBER_CAN_TEST_ROWS, MEMBER_BORROWS_FIT,
    MEMBER_GIL_FREE, MEMBER_GIL_DOOR, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_SCOPE_NONE, MEMBER_OP_DECISION,
    MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT_PROBA, member_outputs, MEMBER_CAN_PREDICT, MEMBER_CAN_SAMPLE_WEIGHT,
    MEMBER_CAN_WEIGHTED_SCORE,
)
from core.abi.abi_nested import member_call_staged, member_call_options
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_pins import member_pin_settle, member_y_pin_settle
from core.abi.abi_given import MEMBER_READS_Y_GIVEN
from core.member_plan_cw import member_plan_cw_dict, member_plan_cw_narrow
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.meta_words import (  # lane w941 (`msel_keeps_classes`)
    META_FROZEN, META_PIPE_CLASSIFIER, META_PARAM_COUNT, META_PARAM_KIND_RENEW, META_PARAM_RENEW_FROZEN,
    META_PARAM_RENEW_FROZEN_Y, META_SEARCH_CLASSIFIER, META_MULTI_CLASSIFIER, meta_kept_tell, meta_kept_narrow,
    META_CALIBRATED, META_VOTE_CLASSIFIER, META_STACK_CLASSIFIER, META_BAG_CLASSIFIER, meta_held_tell,
    meta_output_places, meta_values_tell, meta_values_narrow, META_RFE_CLASSIFIER,
    META_PIPE_REGRESSOR, META_RFE_REGRESSOR,
    MetaStepWeights, meta_steps_tell, meta_searches, meta_pipe_keyword_words,  # lane w1001: the row weights of a fit
    meta_steps_put, meta_steps_words_fold, meta_steps_wide,
)
from core.member_fit_handed import FoldHanded, MemberFitViews  # audit w1069a: what a fold's fits are handed beside them
from core.member_notice_code_score_unweighted import MEMBER_NOTICE_SCORE_UNWEIGHTED
from core.member_label_one import member_plan_label_one_narrow
from core.member_notices import (
    member_notices_take, member_notice_add, MEMBER_NOTICE_FOLD_LACKING,
    MEMBER_NOTICE_SCORE_FAILED, MEMBER_NOTICE_SPLIT_LEAST,
)
from checks.numerics import identical_log64
# lane w1177: cross_val_predict's responses that stay on the device (`respond_dtype` below 0)
from core.member_predict_dst import MemberLeft
from core.member_codes_there import member_codes_by_output  # (and the codes of several outputs)
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES
from model_selection.msel_response_there import (
    response_columns_refuse, response_dtype, response_left, responses_ordered,
)
from std.time import perf_counter_ns
from core.member_set_run import (
    MemberSetRun, member_set_prepare, member_set_fit_free, member_set_turn, member_set_run_release,
    member_set_first_failure, member_set_refused_notices, MEMBER_SET_WORKER, MEMBER_SET_TURN_RELEASED, MEMBER_SET_TURN_HELD, MEMBER_SET_LACKING,
    member_slot_drawn,  # lane w1073: X in a hand-off slot
)
from core.abi.abi_sparse import MEMBER_CAN_X_CSR, MEMBER_X_DOCUMENTS
from core.abi.abi_core import MEMBER_OP_FIT
from core.abi.abi_given import MEMBER_X_TEXTS
from core.member_csr_x import (
    CsrSlots, FORM_CSR, FORM_DOCUMENTS, LaidSide, csr_in_slots, member_csr_mark, member_laid_view,
)
from neighbors.handed_slot import HandedSlot
from core.io.io_core import member_handoff_finite  # lane w1143: the folds of an X in a slot that holds a NaN
from xtrees.glue_calls import xt_device_folds, gather_view_f32, xt_gather_i32
from std.memory import unsafe_memcpy
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from model_selection.msel_split_run import MselCounterRng, msel_permute_stage, msel_split_signed32
from core.arena_cache_run import arena_scope_release
from model_selection.msel_split_plan_run import MselSplitRoute, MselSeed, MselProg, msel_prog_run
from model_selection.msel_split_spec_run import (
    MselSplitSpec, MselGroupCodes, MselSides, msel_spec_sides, msel_spec_sides_targets, msel_sides_i32,
    msel_group_codes_run, msel_spec_grouped,
)

#: `MselSearchPlan.scoring`: the member's own score (scoring=None), or a
#: scorer code of core/msel_scorer_run.mojo ('accuracy' is 1).
comptime SEARCH_SCORE_MEMBER = SCORER_MEMBER
comptime SEARCH_SCORE_ACCURACY = SCORER_ACCURACY

#: `msel_search_rows` per candidate (THE RESIDENT ROUTE, module note): every
#: side a gathered host block; every side the whole X plus its rows (no pin);
#: the same with X's pin offered (the one image that keeps X resident).
comptime SEARCH_ROWS_GATHERED = 0
comptime SEARCH_ROWS_INDEXED = 1
comptime SEARCH_ROWS_RESIDENT = 2

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _RunPtr = MutPointer[MemberSetRun, MutUntrackedOrigin]
comptime _StrPtr = MutPointer[String, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


#: Lane mf-rows8b (row :3484): a candidate its UNPACK refused (a nested
#: meta-estimator whose admission raised) with a numeric error_score: its
#: mask carries (label word index + 1) << SEARCH_REFUSED_SHIFT, the word its
#: refusal (`label_words`); its plan is another candidate's, never fitted.
#: Each of its units fails with those words before any fit (scored
#: error_score, as scikit-learn's failing fits are); a refit of it raises them.
comptime SEARCH_REFUSED_SHIFT = 48
#: Lane w1001: the bit above those words of a candidate that reads a precomputed matrix (its `input_tags.pairwise`,
#: ensemble/meta_admit.mojo `meta_pairwise`): X holds a row and a column a sample, and a fold's fit reads
#: X[train][:, train], its test side X[test][:, train] (scikit-learn's `_safe_split`).
comptime SEARCH_PAIRWISE = 4611686018427387904  # 2^62
#: Audit w1090g: the two bits between, of an ADMITTED candidate whose kind reads a fit's y, and its sample weights, in a
#: hand-off slot (core/member_abi.mojo MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT: 2^56 and 2^57, which stand among the
#: refusal words and are cleared with every capability bit from 2^48 up). The admission that asked the candidate's kind
#: writes them (`msel_candidate_mask`: model_selection/meta_admit_search.mojo `_search_admit`, and the construction's
#: one candidate, meta_admit_search_make.mojo), so the search answers its own MEMBER_DEVICE_Y_FIT from its candidates'
#: masks, at its construction as at a fit, with no state made to ask.
comptime SEARCH_Y_THERE = 2305843009213693952  # 2^61
comptime SEARCH_W_THERE = 1152921504606846976  # 2^60
#: The refusal words a mask holds: the twelve bits from SEARCH_REFUSED_SHIFT (the word's index + 1, so 4095 words: the
#: labels' and the scorers' extra ones). The admission refuses a fit with more in words. Before audit w1090g the field
#: ran up to SEARCH_PAIRWISE and nothing bounded it.
comptime SEARCH_REFUSED_WORDS = 4095
comptime _SEARCH_REFUSED_FIELD = SEARCH_REFUSED_WORDS << SEARCH_REFUSED_SHIFT
#: Lane w1095: the sign bit of a candidate whose member reads an X that is no dense block (core/member_csr_x.mojo FORM_*): a
#: CSR (core/member_abi.mojo MEMBER_CAN_X_CSR), or, with MEMBER_X_TEXTS beside it, documents (MEMBER_X_DOCUMENTS). (Their own
#: places are a refusal's word here.) With every candidate's, the search takes an X of that form (`MselSearchPlan.form`).
comptime SEARCH_LAID = Int.MIN


@always_inline
def _refused_word(mask: Int) -> Int:
    """A candidate's refusal word (SEARCH_REFUSED_SHIFT), -1 for one that was admitted."""
    return ((mask & _SEARCH_REFUSED_FIELD) >> SEARCH_REFUSED_SHIFT) - 1


@always_inline
def msel_pairwise_mask(mask: Int, paired: Bool) -> Int:
    """A kind's capability mask with SEARCH_PAIRWISE said of the candidate: in the kind's own word that bit is
    core/member_abi.mojo MEMBER_DEVICE_DST_CODES, which no search reads of a candidate. Once per candidate per admission."""
    return (mask | SEARCH_PAIRWISE) if paired else (mask & ~SEARCH_PAIRWISE)


def msel_candidate_mask(mask: Int, refused: Int) -> Int:
    """A search candidate's mask as the RUN and the search's state read it, from its kind-exact capability mask `mask`
    after `msel_pairwise_mask`: the bits below 2^48 and SEARCH_PAIRWISE as they are; SEARCH_LAID of a kind that reads a
    CSR or documents, of a refused candidate too (`search_forms` asks it of every one);
    SEARCH_Y_THERE and SEARCH_W_THERE for an admitted candidate (`refused` below 0) whose kind answers MEMBER_DEVICE_Y_FIT and MEMBER_DEVICE_W_FIT; the refusal word `refused` (at
    most SEARCH_REFUSED_WORDS - 1: the caller's check) for one that was refused. A few integer operations, once per
    candidate per admission."""
    var out = (mask & (((1 << SEARCH_REFUSED_SHIFT) - 1) | SEARCH_PAIRWISE)) | search_laid_bit(mask)
    if refused >= 0:
        return out | ((refused + 1) << SEARCH_REFUSED_SHIFT)
    if (mask & MEMBER_DEVICE_Y_FIT) != 0:
        out |= SEARCH_Y_THERE
    if (mask & MEMBER_DEVICE_W_FIT) != 0:
        out |= SEARCH_W_THERE
    return out


def msel_glue_holds(glue: EntryRef, route: DeviceRoute) -> Bool:
    """THE GLUE'S STORE IS THE CANDIDATES' (audit w1090g, an invariant lane w1090e left unsaid): the int cv's fold writer
    reads a y lent from a device slot through the hand-off store of the library that compiled the glue (xtrees/
    folds_device.mojo `device_folds`, core/fold_x_device.mojo FOLD_X_STORE: one named store a numeric mode), and the
    slot lies in the store of `route`, the candidates' and the search's own. They are one store exactly when the glue
    is that route's (its layout word: model_selection/msel_route_entries.mojo `meta_route_glue`), on a
    GPU. The search answers MEMBER_DEVICE_Y_FIT only where this holds (ensemble/ensemble_member.mojo `_search_y_lent`),
    and the RUN refuses in words a y in a slot handed to it otherwise. Two compares and one word."""
    return (route.device != DEVICE_CPU and route.vendor > 0
            and glue.word == entry_ref_word(route.mode, route.vendor, XT_OP_COUNT))


def search_laid_bit(mask: Int) -> Int:
    """SEARCH_LAID of a candidate whose member's capabilities are `mask`, else 0 (the admission: model_selection/
    meta_admit_search.mojo THE SLOTS)."""
    return SEARCH_LAID if (mask & (MEMBER_CAN_X_CSR | MEMBER_X_DOCUMENTS)) != 0 else 0


def _search_form(mask: Int) -> Int:
    """The form (FORM_*) of X that a candidate reads beside dense rows, 0: none. `mask`: its mask at a fit, or its member's
    capabilities as they are (a carrier's one estimator, which no admission masked). A refused candidate's word may read as
    either: it reads no X."""
    if (mask & SEARCH_LAID) != 0:
        return FORM_DOCUMENTS if (mask & MEMBER_X_TEXTS) != 0 else FORM_CSR
    if (mask & MEMBER_X_DOCUMENTS) != 0:
        return FORM_DOCUMENTS
    return FORM_CSR if (mask & MEMBER_CAN_X_CSR) != 0 else 0


def search_forms(masks: List[Int]) -> Int:
    """The one form every candidate reads (`_search_form`), 0: none. A few tests a candidate, once a capability question and
    once a fit given such an X."""
    var form = 0
    for c in range(len(masks)):  # small-loop(the candidates)
        var one = _search_form(masks[c])
        if one == 0 or (c > 0 and one != form):
            return 0
        form = one
    return form


struct MselOtherTier(Copyable, Movable, Defaultable):
    """LANE mf-r9d (door :3789): THE OTHER numeric_mode TIER of a search's
    scorers. A make_scorer whose `numeric_mode` names the tier that is not
    the process default runs its metric on that tier's x_metrics image, as
    the native scorer door does (bindings/msel_scorer_native_door.mojo
    `MselMetricPrepared.prepare`: `family_msel_metric_bindings[mode]`). The
    UNPACK resolves that image's program runner ONCE (`route`, `resolved`;
    its connection pinned with the plan entry), its cluster label-pair entry
    when a label-pair scorer of that tier is asked (`cluster`), and, per
    candidate, whether its estimator takes its fold rows on the host with the
    fast tier asked (`cpu_fast`: 1 = each of that candidate's other-tier
    sides raises the shared device='cpu' refusal, as the door's prepare does
    per score). A scorer of this tier says so in its options word group
    (core/msel_scorer_run.mojo `MselScorerOptions.tier`)."""
    var route: MetricRoute
    var resolved: Bool
    var cluster: EntryRef
    var cpu_fast: List[UInt8]
    # THE DEFAULT-OPTION KERNELS (lane w3f3-c, 2026-11-24; set by
    # core/ensemble_member.mojo `meta_plan_metric_kernels`, kept apart from
    # the other tier's words above): per candidate, the default tier's
    # metrics image's default regression kernels (metrics/metrics_entry_table.mojo
    # MR_R2 / MR_MSE / MR_MAE / MR_RMSE) of the metrics module the native
    # scorer door would call for that candidate's estimator
    # (`MselMetricPrepared.prepare`: the CPU image for a host route, else the
    # default tier's device image), resolved ONCE by the UNPACK; `kernel_ok`
    # 0: that image publishes none (the scorer then runs the x_metrics
    # program, as before). `own_score`: the one scorer is the class's own
    # `score` (scoring=None, `_own_score`): a classifier's exact accuracy
    # fraction, a regressor's float64 R^2 (lane w978: the library's one body,
    # `own_r2` in `msel_search_run`; was the public R^2 kernel, a float32 number).
    var kernels: List[EntryRef]
    var kernel_ok: List[UInt8]
    var own_score: Bool

    def __init__(out self):
        self.route = MetricRoute(entry_ref_unresolved().call, False, False)
        self.resolved = False
        self.cluster = entry_ref_unresolved()
        self.cpu_fast = List[UInt8]()
        self.kernels = List[EntryRef]()
        self.kernel_ok = List[UInt8]()
        self.own_score = False


# THE SEED OF ONE FIT: core/seed_fit_words.mojo `SeedFitWords` (was `MselSeeded` here; one mechanism with the
# meta-estimators' nested fits)
from core.seed_fit_words import SeedFitWords


struct MselSearchPlan(Movable):
    """Everything typed the search RUN reads (module note). Built by the
    caller's UNPACK; `plans[c]` is candidate c's member plan."""
    var plans: List[MemberPlan]
    var masks: List[Int]
    var x: Int
    var rows: Int
    var cols: Int
    # THE SEQUENCES (lane w3f5-c): X's `MemberMatrix.steps` as the search's
    # own call carries it (0: a plain matrix; T: each row is T steps of
    # `cols / T` features). Every unit's, side's and the refit's X view
    # carries it on (MemberSetRun.steps); the caller hands a nonzero value
    # only when every candidate has MEMBER_CAN_STEPS.
    var steps: Int
    # AN X THAT IS NO DENSE BLOCK (lane w1095, audit w1095a): its form (core/member_csr_x.mojo FORM_*, 0: dense rows), `x` the
    # address of its block, over candidates that all read one (`search_forms`). Each fold's train rows and each side are a
    # block of that form, gathered once (`LaidSide`) and lent to every candidate, and none is made dense. A sparse X over
    # candidates that read it on the device is put there once and its folds are gathered there.
    var form: Int
    # what the scored calls are told of X (core/member_abi.mojo `member_x_told`): a fitted search's own score (`prefit`)
    var x_told: Int
    # y: the host address of its words; or (lane w1090e, y IN A HAND-OFF SLOT in `msel_search_run`) THE FOLD X WORD of the
    # slot they lie in, below 0, beside an `x` below 0: one column, a classifier's int32 codes or float32 targets
    var y: Int
    var classes: Int        # 0: a regressor
    # A FROZEN CLASSIFIER'S CLASSES (lane w941a): where y holds a class that every candidate's frozen classifier never saw,
    # `classes` counts the classes of both and `kept[c]` is the classifier's class c among them. Its fit reads no y, and
    # each fold is scored as one that lacks the others. Empty: every other search.
    var kept: List[Int32]
    # THE LABEL -1 AS NO LABEL (lane w973): every candidate ends in a self-training or a label propagation, whose classes are
    # `kept` (y's without -1) and whose fit does read y: each unit and the refit are handed it in codes of those classes,
    # -1 for a row of the label -1 (`_own_codes`), while the folds and the scorers read -1 as the class y holds.
    var semi: Bool
    # Lane w974: the candidates that hand y on to an estimator that asks where the label -1 stands among its classes (another
    # search, a calibration, a MultiOutputClassifier over one): `told[c]` 1 for each, none when y holds no -1; `told_kept`
    # says where, one list an output of y (core/meta_words.mojo `meta_unlabelled_kept`), and every fold's fit and the refit
    # are told it for their own rows. `told_ends`: the codes leave -1 out (it is the code -1), as those of `semi` do.
    var told: List[UInt8]
    var told_kept: List[List[Int]]
    var told_ends: Bool
    # Audit w974a: `semi` serves a search too whose own rows lack a class that its scorers were given the label of (`kept`:
    # the classes they hold). `fit_y`: y in codes of the classes `kept`, -1 for none, as this fit was handed it (0: made
    # here, `_own_codes`); `mark`: the class of `y` that is the label -1 (-1: none, or not known). `held_tells`: a candidate
    # is, or hands y on to, a search, so a fit on rows that lack a class says which it holds (core/meta_words.mojo
    # `meta_held_tell`); `scored_below`: the candidates' own `score` is such a search's named scorer, which reads y among the
    # classes of this one, not among its fit's.
    var fit_y: Int
    var mark: Int
    var held_tells: Bool
    # Lane w983: for several outputs, per output which of its admission's classes the codes 0, 1, .. of `y` are, when this
    # fit was told it (its rows lack a class of an output); empty: every class. A halving search counts y's distinct labels
    # by them (model_selection/msel_halving_run.mojo), and what is told to a search below is counted from them.
    var places: List[List[Int32]]
    # Lane w983: a candidate is, or hands y on to, a Pipeline with a step that reads y as numbers (`valued`), so each of its
    # fits is told what its codes stand for (core/meta_words.mojo `meta_values_tell`): `values`, by class code of `fit_y`
    # (none: the codes themselves; of several outputs one output's after another).
    var valued: Bool
    var values: List[Float64]
    var scored_below: Bool
    # Lane w1001: a float32 weight a row of X, handed to every unit's fit and to the refit (0: none) and, `weighs`, each
    # side's to its scores (scikit-learn's `search.fit(X, y, sample_weight=w)`; the cross-validation tools' `params` weigh
    # fits alone); `step_weights`: the same for steps of the candidates that are Pipelines, or searches of one, which
    # weigh no score there (`step__sample_weight`). The weights' host address; or (lane w1090h, THE ROW WEIGHTS IN A
    # HAND-OFF SLOT in `msel_search_run`) THE FOLD X WORD of the slot they lie in, below 0, beside a `y` below 0
    var weights: Int
    var weighs: Bool
    var step_weights: MetaStepWeights
    # Audit w1069a: the keywords of the searched estimator's own fit that this fit was given: the arrays it declares
    # (core/meta_words.mojo STEP_TAKES_ARRAY words) and the held-out rows, group ids and pairs, for it or for a step
    # (`views`); each fold's fits are handed that fold's (core/member_fit_handed.mojo `FoldHanded`). The arrays BY VIEW
    # (the merge of lanes w1086a and w1087): where each one's words are, which this fit's maker keeps until it has
    # returned, or `arrays_own` for words the fit's own keywords held (none for a fit told of them: every fit's today)
    var arrays: List[Int]
    var arrays_own: List[List[Float64]]
    var views: MemberFitViews
    var n_splits: Int
    var scoring: Int
    var metric: MetricRoute
    var tolerate: Bool      # a numeric error_score
    var error_value: Float64
    var return_train: Bool
    var refit: Bool
    var cap: Int            # the search's n_jobs bound, 0: none
    var glue: EntryRef      # the x_trees glue entry of the fit's image (the folds, the gathers)
    # THE 2-D y (core/member_abi.mojo layout 4): a multi-output base's targets
    # are rows x `y_cols` words of `y_dtype`, with each output's class count
    # (a classifier); the folds are then KFold's (`check_cv` of a
    # multi-output target) and the scoring is the member's own.
    var y_dtype: Int
    var y_cols: Int
    var class_counts: List[Int]
    # MULTI-METRIC (lane mf-metric4): the scorer codes of a dict or list
    # `scoring` in the caller's name order (empty: the one `scoring`), and
    # the index among them whose table chooses the best (refit=<name>).
    var scorers: List[Int]
    var refit_scorer: Int
    # THE POSITIVE CLASS (lane mf-search4b item 3): per scorer (the one
    # `scoring`, or each of `scorers`), the class code of its pos_label
    # among the fit's labels, mapped at UNPACK (-1: the scorer reads none).
    var positives: List[Int]
    # THE SCORERS' OPTIONS (lane mf-tail5b; core/msel_scorer_run.mojo module
    # note): per scorer a make_scorer's kwargs (empty: every row's own), and
    # the `labels` codes they index (int32, kept by the plan through the RUN).
    var options: List[MselScorerOptions]
    var selections: List[Int32]
    # THE GIVEN FOLDS (lane mf-search4b item 6): one of our splitters' folds
    # or a user's index list, as int32 row views the caller keeps alive
    # (empty: the int cv's KFold / StratifiedKFold below).
    var fold_train_at: List[Int]
    var fold_train_n: List[Int]
    var fold_test_at: List[Int]
    var fold_test_n: List[Int]
    # THE RESIDENT ROUTE (lane mf-search5, module note): the caller's scope
    # handle word (MEMBER_SCOPE_NONE: none), X's pin token (0: none; ONE
    # reference the caller took) and the address of the Int the RUN writes
    # the token into when a cache takes that reference (0: nowhere).
    var scope: Int
    var pin: Int
    var kept_at: Int
    # THE PER-INPUT PINS (lane vdf-scope-pins; core/member_abi.mojo
    # `MemberCall.y_pin`): the token of the object that owns `y`'s words (0:
    # none), offered with X's pin on the RESIDENT route wherever a call reads
    # `y` itself (never a fold's re-coded codes), and the address of the Int
    # the RUN writes nonzero when a cache takes it (0: nowhere).
    var y_pin: Int
    var y_kept_at: Int
    # Lane mf-cluster5: the metrics image's cluster label-pair entry
    # (core/metrics_cluster_table.mojo; resolved by the UNPACK when a
    # label-pair scorer is asked, else unresolved) and the fit's labels'
    # reprs by class code (the binary scorers' refusal words).
    var cluster: EntryRef
    var label_words: List[String]
    # WHO REFUSES A NON-FINITE FOLD (lane gs-fix-3): empty when the caller
    # proved X finite. Else X holds a NaN or an infinity somewhere and these
    # are check_array's words for it: a candidate whose kind has no
    # `MEMBER_CAN_TEST_ROWS` fails the units whose train rows hold one (the
    # fit) and the sides whose rows hold one (the score), each as a member
    # that raised them; the other units run. The rows are scanned per fold
    # only then (`_rows_all_finite`).
    var x_refusal: String
    # THE CV TOOLS (lane mf-msel5, module note): keep every unit's fitted
    # state for the caller; answer each fold's rows; answer each unit's
    # test-side response `respond` (a MEMBER_OP_*; -1: score as above).
    var keep: Bool
    var indices: Bool
    var respond: Int
    # THE CV TOOLS' FINAL BUFFER (lane mf-msel5b): with `respond`, each
    # unit's test-side response is written straight into the caller's
    # result, `respond_dst` (rows x `respond_width` 8-byte words of
    # `respond_dtype`, MEMBER_I64 or MEMBER_F64), at the unit's test rows
    # (cross_val_predict's placement); `respond_log`: predict_log_proba (the
    # log of each probability, in the member's own precision).
    # `respond_dtype` below 0 (lane w1177): the responses stay on the device;
    # `respond_dst` is then the address of the caller's empty MemberHandoff,
    # which this RUN gives the slot that holds them, rows x columns in the
    # member's own type (int32 for class codes and cluster numbers).
    var respond_dst: Int
    var respond_width: Int
    var respond_dtype: Int
    var respond_log: Bool
    # THE GIVEN y (lane mf-tail5; core/member_abi.mojo `MemberCall.y_given`):
    # a regressor's targets as the caller was given them (`given_dtype`:
    # MEMBER_F64 / _I64 / _I32 words, rows x `y_cols`), 0: none. Handed to
    # each unit's and the refit's fit whose candidate kind reads it
    # (MEMBER_READS_Y_GIVEN), with the fold's rows, as `y` is.
    var given: Int
    var given_dtype: Int
    # LANE mf-r9d: the other numeric_mode tier's metric route (`MselOtherTier`;
    # unresolved: no scorer of that tier)
    var other: MselOtherTier
    # THE FITTED UNIT (lane parity-large-c, G17: a search's `score` with a
    # scoring, scikit-learn's `scorer_[refit](best_estimator_, X, y)`): 0, or
    # the caller's FITTED state of the one candidate. The RUN then fits
    # nothing: the one unit of the one given fold IS that state (its test side
    # every row of X), scored by the same scorer body as every unit
    # (`_score`, `seam_msel_scorer_value`); no refit, no class-cover pass (the state
    # knows every class of its fit), and the state stays the caller's (never
    # released here). Every other search: 0, the statements as before.
    var prefit: Int
    # THE SEED OF EVERY FIT (`SeedFitWords`; empty: no RandomStream given, one length test per wave unit): unit u of this
    # RUN (candidate c, fold f: u = c * `seeded_folds` + f) fits with `seeded[seeded_from + u]`, the refit of candidate
    # c with `seeded_refit[c]`. `seeded_from` moves by `seeded_block` per permuted target (`msel_search_run_targets`);
    # a halving search hands each iteration its own (model_selection/msel_halving_run.mojo).
    var seeded: List[SeedFitWords]
    var seeded_refit: List[SeedFitWords]
    var seeded_from: Int
    var seeded_folds: Int
    var seeded_block: Int

    def __init__(out self, var plans: List[MemberPlan], var masks: List[Int], x: Int, rows: Int, cols: Int, y: Int,
                 classes: Int, n_splits: Int, glue: EntryRef, metric: MetricRoute):
        self.plans = plans^
        self.masks = masks^
        self.x = x
        self.rows = rows
        self.cols = cols
        self.steps = 0
        self.form = 0
        self.x_told = 0
        self.y = y
        self.classes = classes
        self.kept = List[Int32]()
        self.semi = False
        self.told = List[UInt8]()
        self.told_kept = List[List[Int]]()
        self.told_ends = False
        self.fit_y = 0
        self.mark = -1
        self.held_tells = False
        self.places = List[List[Int32]]()
        self.valued = False
        self.values = List[Float64]()
        self.scored_below = False
        self.weights = 0
        self.weighs = False
        self.step_weights = MetaStepWeights()
        self.arrays = List[Int]()
        self.arrays_own = List[List[Float64]]()
        self.views = MemberFitViews()
        self.n_splits = n_splits
        self.scoring = SEARCH_SCORE_MEMBER
        self.metric = metric
        self.tolerate = False
        self.error_value = 0.0
        self.return_train = False
        self.refit = True
        self.cap = 0
        self.glue = glue
        self.y_dtype = MEMBER_I32 if classes > 0 else MEMBER_F32
        self.y_cols = 1
        self.class_counts = List[Int]()
        self.scorers = List[Int]()
        self.refit_scorer = 0
        self.positives = List[Int]()
        self.options = List[MselScorerOptions]()
        self.selections = List[Int32]()
        self.fold_train_at = List[Int]()
        self.fold_train_n = List[Int]()
        self.fold_test_at = List[Int]()
        self.fold_test_n = List[Int]()
        self.scope = MEMBER_SCOPE_NONE
        self.pin = 0
        self.kept_at = 0
        self.y_pin = 0
        self.y_kept_at = 0
        self.cluster = entry_ref_unresolved()
        self.label_words = List[String]()
        self.x_refusal = String("")
        self.keep = False
        self.indices = False
        self.respond = -1
        self.respond_dst = 0
        self.respond_width = 1
        self.respond_dtype = MEMBER_F64
        self.respond_log = False
        self.given = 0
        self.given_dtype = MEMBER_F64
        self.other = MselOtherTier()
        self.prefit = 0
        self.seeded = List[SeedFitWords]()
        self.seeded_refit = List[SeedFitWords]()
        self.seeded_from = 0
        self.seeded_folds = 0
        self.seeded_block = 0


struct MselSearchResult(Movable):
    """What the search RUN answers: per candidate its fold scores (test,
    and train when asked), the door's tables, the best candidate and the
    refit state (0: no refit), and the fit notices for the PACK."""
    var n_splits: Int
    var test: List[List[Float64]]
    var train: List[List[Float64]]
    var means: List[Float64]
    var stds: List[Float64]
    var ranks: List[Int]
    var train_means: List[Float64]
    var best: Int
    var best_score: Float64
    var best_state: Int
    var notices: List[List[Float64]]
    # Per scorer (in `scorers` order; one entry for one scorer): its fold
    # scores, test and train, and its tables. `test` .. `train_means` above
    # are the refit scorer's.
    var scorer_test: List[List[List[Float64]]]
    var scorer_train: List[List[List[Float64]]]
    var scorer_means: List[List[Float64]]
    var scorer_stds: List[List[Float64]]
    var scorer_ranks: List[List[Int]]
    var scorer_train_means: List[List[Float64]]
    # THE CV TOOLS (lane mf-msel5, module note), per unit (candidate-major,
    # u = c * folds + f): its fit's and its test scores' seconds; with
    # `keep` its fitted state (0: its fit failed), owned by the caller (with
    # `respond` the responses are in the caller's own buffer, lane
    # mf-msel5b). Per fold (with `indices`): its train and test rows.
    var fit_seconds: List[Float64]
    var score_seconds: List[Float64]
    var unit_states: List[Int]
    var fold_train: List[List[Int32]]
    var fold_test: List[List[Int32]]
    # LANE w3f3-b: under a numeric error_score, each failed fit's words (unit
    # order; scikit-learn's FitFailedWarning summary, raised at PACK) and each
    # failed score's words (MEMBER_NOTICE_SCORE_FAILED's index).
    var fit_failed: List[String]
    var score_failed: List[String]
    # lane w520-s5a: scikit-learn's refit_time_, the seconds of the refit's one fit wave (0 with refit=False); a
    # timing beside the result, never part of its bits
    var refit_seconds: Float64

    def __init__(out self):
        self.n_splits = 0
        self.test = List[List[Float64]]()
        self.train = List[List[Float64]]()
        self.means = List[Float64]()
        self.stds = List[Float64]()
        self.ranks = List[Int]()
        self.train_means = List[Float64]()
        self.best = -1
        self.best_score = 0.0
        self.best_state = 0
        self.notices = List[List[Float64]]()
        self.scorer_test = List[List[List[Float64]]]()
        self.scorer_train = List[List[List[Float64]]]()
        self.scorer_means = List[List[Float64]]()
        self.scorer_stds = List[List[Float64]]()
        self.scorer_ranks = List[List[Int]]()
        self.scorer_train_means = List[List[Float64]]()
        self.fit_seconds = List[Float64]()
        self.score_seconds = List[Float64]()
        self.unit_states = List[Int]()
        self.fold_train = List[List[Int32]]()
        self.fold_test = List[List[Int32]]()
        self.fit_failed = List[String]()
        self.score_failed = List[String]()
        self.refit_seconds = 0.0


def msel_fit_failures_summary(errors: List[String]) -> String:
    """LANE w3f3-b: scikit-learn's summary of a search's failed fits (sklearn
    1.9 model_selection/_validation.py `_warn_or_raise_about_fit_failures`):
    one section per distinct error, in first-seen order, with its count,
    after 80 dashes. scikit-learn prints each failure's traceback; a native
    fit has no Python frames, so a section prints the error's own line (the
    traceback's last line), as the admission's all-fits-failed words do."""
    var distinct = List[String]()
    var counts = List[Int]()
    for i in range(len(errors)):  # small-loop(the failed fits' words, once per fit)
        var at = -1
        for e in range(len(distinct)):  # small-loop(the distinct errors so far)
            if distinct[e] == errors[i]:
                at = e
        if at < 0:
            distinct.append(errors[i].copy())
            counts.append(1)
        else:
            counts[at] += 1
    var delimiter = String("")
    for _ in range(80):  # small-loop(the delimiter's 80 dashes)
        delimiter += "-"
    delimiter += "\n"
    var summary = String("")
    for e in range(len(distinct)):  # small-loop(the distinct errors)
        if e > 0:
            summary += "\n"
        summary += delimiter + String(counts[e]) + " fits failed with the following error:\n" + distinct[e]
    return summary^


def msel_all_fits_failed_words(fits: Int, errors: List[String]) -> String:
    """LANE w3f3-b: scikit-learn's ValueError when every fit failed under a
    numeric error_score (`_warn_or_raise_about_fit_failures`), with the
    Python class word first. The one copy: the RUN and the parallel cv route."""
    return ("ValueError: \nAll the " + String(fits) + " fits failed.\n"
            + "It is very likely that your model is misconfigured.\n"
            + "You can try to debug the error by setting error_score='raise'.\n\n"
            + "Below are more details about the failures:\n" + msel_fit_failures_summary(errors))


def msel_some_fits_failed_words(fits: Int, errors: List[String], shown: String) -> String:
    """LANE w3f3-b: scikit-learn's FitFailedWarning message when some fits
    failed (`_warn_or_raise_about_fit_failures`); `shown` is `str(error_score)`.
    The one copy: the search PACK and the parallel cv route."""
    return ("\n" + String(len(errors)) + " fits failed out of a total of " + String(fits) + ".\n"
            + "The score on these train-test partitions for these parameters will be set to " + shown + ".\n"
            + "If these failures are not expected, you can try to debug them by setting error_score='raise'.\n\n"
            + "Below are more details about the failures:\n" + msel_fit_failures_summary(errors))


def msel_score_failed_words(shown: String, details: String) -> String:
    """LANE w3f3-b: scikit-learn's UserWarning for a failed score
    (model_selection/_validation.py `_score`); `shown` the error_score as
    the warning prints it, `details` the failure's words (a native score has
    no Python frames). The one copy: the search PACK and the parallel route."""
    return ("Scoring failed. The score on this train-test partition for these parameters will be set to " + shown
            + ". Details: \n" + details)


def msel_keeps_classes(plan: MemberPlan) -> Bool:
    """Whether a fit on `plan` answers classes of its own whatever y holds (lane w941): a FrozenEstimator, or a classifier
    Pipeline whose last step is one (scikit-learn: the fit of each has no effect on the classifier; a step before it that
    reads y is fitted on the classes the fold's rows hold: ensemble/ensemble_member.mojo `_pipe_frozen_codes`). A fold that lacks a class of the search is then a fit like any other: its train codes are not coded again over
    the classes the fold holds, and its answers are codes of the search's classes. Three compares."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    if kind != META_PIPE_CLASSIFIER:
        return kind == META_FROZEN
    return (Int(plan.params[META_PARAM_KIND_RENEW]) & META_PARAM_RENEW_FROZEN) != 0


def _steps_read_y(plans: List[MemberPlan]) -> Bool:
    """Whether a candidate that keeps its classes (`msel_keeps_classes`) is a Pipeline one of whose steps before the frozen
    one reads y: it is then handed y, in the codes of the search's classes. A compare a candidate, once per search RUN over
    a frozen classifier of other classes than y's."""
    for c in range(len(plans)):  # small-loop(the candidates)
        ref plan = plans[c]
        if (plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) == META_PARAM_COUNT
                and Int(plan.params[0]) == META_PIPE_CLASSIFIER
                and (Int(plan.params[META_PARAM_KIND_RENEW]) & META_PARAM_RENEW_FROZEN_Y) != 0):
            return True
    return False


def _set_word(mask: Int) -> UInt8:
    """THE GIL RULE word of a unit in its set (core/ensemble_member.mojo's rule)."""
    if (mask & MEMBER_GIL_FREE) != 0:
        return MEMBER_SET_WORKER
    if (mask & MEMBER_GIL_DOOR) != 0:
        return MEMBER_SET_TURN_RELEASED
    return MEMBER_SET_TURN_HELD


#: what the units of one wave may hold at once where a family fits them together: 256 MiB
comptime _WAVE_BYTES = 1 << 28


def _serves_members(plan: MemberPlan) -> Bool:
    """Whether the candidates' kind answers the operation of several members on its route, a GPU's (core/abi/abi_members.mojo). One
    state is made, asked and freed: once a search, and only for one of more units than a wave would take. Never raises."""
    if plan.route.device == DEVICE_CPU:
        return False
    try:
        var ask = member_new(plan)
        var serves = False
        try:
            _ = member_call(plan.member, MEMBER_OP_CAPABILITIES, ask)
            serves = (ask.reads & MEMBER_READS_MEMBERS) != 0
        finally:
            member_free(plan, ask)
        return serves
    except:
        return False  # (its fits say what the kind refuses)


def _release_wave(mut run: MemberSetRun, prefit: Int):
    """`member_set_run_release` of a wave (its model and only body); a FITTED UNIT's state
    (`MselSearchPlan.prefit`, lane parity-large-c) is the caller's, so it is cleared from the run first. Every other
    search (prefit 0): exactly `member_set_run_release`. Never raises."""
    if prefit != 0:
        for u in range(len(run.states)):  # small-loop(the wave's units: one for a fitted unit)
            if run.states[u] == prefit:
                run.states[u] = 0
    member_set_run_release(run)


def _fit_wave(mut run: MemberSetRun) raises:
    """core/member_set_run.mojo `member_set_fit` without its raise on a
    failing member: every failure stays in `run.failed` / `run.errors` for
    the caller's error rule. A member whose rows lack a class raises
    `MEMBER_SET_LACKING` (stratified folds never lack one)."""
    var turns = member_set_prepare(run)
    if not member_set_fit_free(run):
        member_set_run_release(run)
        raise Error(MEMBER_SET_LACKING)
    if turns:
        for u in range(len(run.plans)):  # driver-loop: over the units that are not worker members
            if run.gil_free[u] != MEMBER_SET_WORKER:
                member_set_turn(run, u)


def _gather_words(src: Int, rows: Int, count: Int, width: Int, dst: Int):
    """`count` rows of `width` 4-byte words of `src` at the int32 row numbers
    `rows`, copied as bits (codes or float32 targets, one word per output)."""
    var s = _I32P(unsafe_from_address=src)
    var r = _I32P(unsafe_from_address=rows)
    var d = _I32P(unsafe_from_address=dst)
    for i in range(count):
        var at = Int(r[unsafe_offset=i]) * width
        for c in range(width):
            d[unsafe_offset=i * width + c] = s[unsafe_offset=at + c]


def _rows_all_finite(x: Int, rows: Int, count: Int, width: Int) -> Bool:
    """Whether the `count` rows of the row-major float32 X (`width` words a
    row) at the int32 row numbers `rows` hold no NaN and no infinity (a test
    on bits: an all-ones exponent). Read only for an X the caller found
    non-finite (`MselSearchPlan.x_refusal`), one task per fold side."""
    var words = _I32P(unsafe_from_address=x)
    var r = _I32P(unsafe_from_address=rows)
    for i in range(count):
        var at = Int(r[unsafe_offset=i]) * width
        for c in range(width):
            if (Int(words[unsafe_offset=at + c]) & 0x7F800000) == 0x7F800000:
                return False
    return True


@fieldwise_init
struct _Side(ImplicitlyCopyable, Movable):
    """Where one side's rows are (THE RESIDENT ROUTE, module note): `index`
    0, the gathered block `x` / `y` of `count` rows; else the whole X
    (`base_x`, `base_rows` rows) and target (`base_y`) with the side's
    `count` int32 row numbers at `index`, X's pin `pin` offered (0: none) in
    the caller's `scope`. `took`: the address of the byte written 1 when a
    cache took the pin's reference. `y_pin` / `y_took`: the same for the
    target's own token (THE PER-INPUT PINS; 0: none offered)."""
    var x: Int
    var y: Int
    var count: Int
    var index: Int
    var base_x: Int
    var base_y: Int
    var base_rows: Int
    var scope: Int
    var pin: Int
    var took: Int
    var y_pin: Int
    var y_took: Int


def _side_set(mut call: MemberCall, side: _Side, cols: Int, y_dtype: Int, y_cols: Int, with_y: Bool):
    """Point `call` at one side (`_Side`); the pin is offered only on a
    resident side."""
    call.scope = side.scope
    call.pin = 0
    call.y_pin = 0
    # A fit without a target (lane mf-msel5b: an unsupervised base, y=None):
    # the call carries no y.
    if side.index == 0:
        call.x = member_word_view(side.x, side.count, cols)  # (a slot's word: a fitted search scoring one, lane w833)
        if with_y and side.y != 0:
            call.y = MemberMatrix(side.y, side.count, y_cols, y_dtype)
        return
    call.x = MemberMatrix(side.base_x, side.base_rows, cols, MEMBER_F32)
    call.row_index = MemberMatrix(side.index, side.count, 1, MEMBER_I32)
    if with_y and side.base_y != 0:
        call.y = MemberMatrix(side.base_y, side.base_rows, y_cols, y_dtype)
        call.y_pin = side.y_pin  # THE PER-INPUT PINS: the whole target, its owner's token
    call.pin = side.pin


def _offered(member: MemberRef, op: Int, mut call: MemberCall, side: _Side) raises:
    """One member call over the side `call` points at; the member's answer
    about an offered pin is read whether the call returns or raises (THE PIN
    RULE)."""
    if call.pin == 0 and call.y_pin == 0:
        _ = member_call(member, op, call)
        return
    try:
        _ = member_call(member, op, call)
    finally:
        var offered_y = call.y_pin != 0
        if member_pin_settle(call) != 0:
            _U8P(unsafe_from_address=side.took)[unsafe_offset=0] = UInt8(1)
        if offered_y and member_y_pin_settle(call) != 0 and side.y_took != 0:
            _U8P(unsafe_from_address=side.y_took)[unsafe_offset=0] = UInt8(1)


def _member_score(run_at: Int, v: Int, side: _Side, cols: Int, y_dtype: Int, y_cols: Int,
                  classes: Int = 0, weights: Int = 0) raises -> Float64:
    """Unit `v` of the wave on one side (`_Side`): the member's own score
    (scoring None). `classes`: how many y is among when they are more than
    its fit's (`MselSearchPlan.scored_below`; else 0). `weights`: the side's
    row weights (`MselSearchPlan.weighs`; 0 none), one a gathered row."""
    var run = _RunPtr(unsafe_from_address=run_at)
    var call = _member_score_call(run_at, v, side, cols, y_dtype, y_cols, classes, weights)
    _offered(run[].plans[v].member, MEMBER_OP_SCORE, call, side)
    return call.value


@always_inline
def _member_score_call(run_at: Int, v: Int, side: _Side, cols: Int, y_dtype: Int, y_cols: Int, classes: Int,
                       weights: Int) raises -> MemberCall:
    """The call `_member_score` makes of unit `v` over one side."""
    var run = _RunPtr(unsafe_from_address=run_at)
    var call = member_call_staged(run[].plans[v], run[].states[v])  # its call-stage option words (lane nested-meta)
    _side_set(call, side, cols, y_dtype, y_cols, True)
    call.flags |= run[].x_told
    call.x.steps = run[].steps  # whole-width rows on every side (lane w3f5-c)
    if run[].form != 0:
        call.x = member_laid_view(run[].form, side.x, side.count, cols)
        member_csr_mark(call)
    if classes > 0:
        call.classes = classes
    if weights != 0:
        call.weights = MemberMatrix(weights, side.count, 1, MEMBER_F32)
    return call^


@fieldwise_init
struct _ScoreAsk(ImplicitlyCopyable, Movable):
    """One own score `_scores_together` may ask beside others: task `t`, unit `v`, its side and the side's weights (0: none)."""
    var t: Int
    var v: Int
    var side: _Side
    var weights: Int


def _scores_together(run_at: Int, asks: List[_ScoreAsk], cols: Int, y_dtype: Int, y_cols: Int, classes: Int,
                     sides: Int, mut values: List[Float64], mut done: List[UInt8], mut seconds: List[Float64]):
    """THE WAVE'S OWN SCORES IN ONE REQUEST (lane w1443; core/abi/abi_members.mojo THE SCORES): the calls `_member_score`
    would make of `asks`, handed to their family together where its kind says it scores several members at once
    (MEMBER_READS_SCORE_MEMBERS, asked once a wave of the first unit's state). A score answered is in `values` and marked
    in `done`, its bits its lone score's; every other, and all of them where the request is refused, is left to its task.
    Never raises. Cost: one capability question a wave whose units run
    on a GPU and number more than one; the calls themselves are the tasks'."""
    if len(asks) < 2:
        return
    var run = _RunPtr(unsafe_from_address=run_at)
    var lead = asks[0].v
    var started = perf_counter_ns()
    var calls = List[MemberCall](capacity=len(asks))
    var taken = List[_ScoreAsk](capacity=len(asks))
    try:
        var said = member_call_of(run[].plans[lead], run[].states[lead])
        _ = member_call(run[].plans[lead].member, MEMBER_OP_CAPABILITIES, said)
        if (said.reads & MEMBER_READS_SCORE_MEMBERS) == 0:
            return
        for i in range(len(asks)):  # driver-loop: over the wave's own scores (a call each, as its task makes it)
            if not _same_image(run[].plans[lead], run[].plans[asks[i].v]):
                continue
            calls.append(_member_score_call(run_at, asks[i].v, asks[i].side, cols, y_dtype, y_cols, classes, asks[i].weights))
            taken.append(asks[i])
    except:
        return  # (each task's own call says what is refused)
    if len(calls) < 2:
        return
    var status = _asked_together(run_at, lead, MEMBER_OP_SCORE, calls, taken)
    var answered = 0
    for i in range(len(calls)):  # driver-loop: over the calls (the scores that were answered)
        if status[i] == MEMBERS_FITTED:
            values[taken[i].t] = calls[i].value
            done[taken[i].t] = UInt8(1)
            answered += 1
    # (a test side's seconds: an equal share of the request's, as a wave's fits are told theirs)
    var share = Float64(perf_counter_ns() - started) / 1e9 / Float64(max(answered, 1))
    for i in range(len(calls)):  # driver-loop: over the calls (as above)
        if status[i] == MEMBERS_FITTED and taken[i].t % sides == 0:
            seconds[taken[i].t] = share


def _asked_together(run_at: Int, lead: Int, op: Int, mut calls: List[MemberCall], taken: List[_ScoreAsk]) -> List[Int32]:
    """`calls`, those of `taken`, handed to unit `lead`'s family as one request of `op` (MEMBER_OP_SCORE, MEMBER_OP_PREDICT):
    a status a call, every one MEMBERS_ALONE where the whole request is refused. A pin offered is settled as `_offered`
    settles it. Never raises."""
    var run = _RunPtr(unsafe_from_address=run_at)
    var count = len(calls)
    var addresses = List[Int](capacity=count)
    for i in range(count):  # driver-loop: over the calls (their addresses, after the list's last growth)
        addresses.append(Int(Pointer(to=calls[i])))
    var status = List[Int32](length=count, fill=MEMBERS_ALONE)
    var errors = List[String](length=count, fill=String(""))
    var request = MemberFitMembers(Int(addresses.unsafe_ptr()), count, Int(status.unsafe_ptr()), Int(errors.unsafe_ptr()))
    try:
        member_ask_members(run[].plans[lead].member, run[].plans[lead].route, calls[0].state, op, request)
    except:
        status = List[Int32](length=count, fill=MEMBERS_ALONE)  # (the whole request refused: each task's own call)
    for i in range(count):  # driver-loop: over the calls (their pins)
        var offered_y = calls[i].y_pin != 0
        if member_pin_settle(calls[i]) != 0:
            _U8P(unsafe_from_address=taken[i].side.took)[unsafe_offset=0] = UInt8(1)
        if offered_y and member_y_pin_settle(calls[i]) != 0 and taken[i].side.y_took != 0:
            _U8P(unsafe_from_address=taken[i].side.y_took)[unsafe_offset=0] = UInt8(1)
    _ = len(addresses)  # read through their addresses by the request above
    _ = len(errors)
    return status^


def _predicted_together(run_at: Int, asks: List[_ScoreAsk], op_at: Int, nops: Int, cols: Int, width: Int, preds: List[Int],
                        sides: Int, mut pred_cols: List[Int], mut done: List[UInt8], mut seconds: List[Float64]):
    """A WAVE'S PREDICTIONS IN ONE REQUEST (lane w1448; core/abi/abi_members.mojo THE PREDICTIONS): the calls `_respond` would
    make of `asks` for the response `op_at` of the scorers' `nops`, a regressor's float32 predict of `width` columns into the
    words `preds` names (host words, or the slot the scorers read), handed to their family together where its kind says it
    predicts for several members at once (MEMBER_READS_PREDICT_MEMBERS, asked once a wave of the first unit's state). One
    answered is marked in `done`, its bits its lone predict's; every other is left to its task. Never raises."""
    if len(asks) < 2:
        return
    var run = _RunPtr(unsafe_from_address=run_at)
    var lead = asks[0].v
    var started = perf_counter_ns()
    var calls = List[MemberCall](capacity=len(asks))
    var taken = List[_ScoreAsk](capacity=len(asks))
    try:
        var said = member_call_of(run[].plans[lead], run[].states[lead])
        _ = member_call(run[].plans[lead].member, MEMBER_OP_CAPABILITIES, said)
        if (said.reads & MEMBER_READS_PREDICT_MEMBERS) == 0:
            return
        for i in range(len(asks)):  # driver-loop: over the wave's predictions (a call each, as its task makes it)
            var v = asks[i].v
            if not _same_image(run[].plans[lead], run[].plans[v]):
                continue
            var call = member_call_of(run[].plans[v], run[].states[v])
            _response_asked(run_at, v, call, asks[i].side, cols)
            call.dst = member_word_view(preds[asks[i].t * nops + op_at], asks[i].side.count, width)
            calls.append(call^)
            taken.append(asks[i])
    except:
        return  # (each task's own call says what is refused)
    if len(calls) < 2:
        return
    var status = _asked_together(run_at, lead, MEMBER_OP_PREDICT, calls, taken)
    var answered = 0
    for i in range(len(calls)):  # driver-loop: over the calls (those that were answered)
        if status[i] == MEMBERS_FITTED:
            var at = taken[i].t * nops + op_at
            pred_cols[at] = width
            done[at] = UInt8(1)
            answered += 1
    var share = Float64(perf_counter_ns() - started) / 1e9 / Float64(max(answered, 1))
    for i in range(len(calls)):  # driver-loop: over the calls (as above)
        if status[i] == MEMBERS_FITTED and taken[i].t % sides == 0:
            seconds[taken[i].t] += share


@always_inline
def _response_asked(run_at: Int, v: Int, mut call: MemberCall, side: _Side, cols: Int):
    """`call`, one of unit `v`'s state, as a response over one side asks it: the unit's call-stage option words, the side's
    rows and what the member is told of them. Once per response of a unit and side."""
    var run = _RunPtr(unsafe_from_address=run_at)
    member_call_options(run[].plans[v], call)
    _side_set(call, side, cols, MEMBER_F32, 1, False)
    call.flags |= run[].x_told
    call.x.steps = run[].steps  # whole-width rows on every side (lane w3f5-c)
    if run[].form != 0:
        call.x = member_laid_view(run[].form, side.x, side.count, cols)
        member_csr_mark(call)


def _respond(run_at: Int, v: Int, op: Int, side: _Side, cols: Int, dst: Int, capacity: Int,
             dtype: Int, narrow: Bool, predict_cols: Int) raises -> Int:
    """`_respond` of a response that is not predict_log_proba."""
    return _respond(run_at, v, op, side, cols, dst, capacity, dtype, narrow, predict_cols, False)


def _respond(run_at: Int, v: Int, op: Int, side: _Side, cols: Int, dst: Int, capacity: Int,
             dtype: Int, narrow: Bool, predict_cols: Int, log: Bool) raises -> Int:
    """Unit `v`'s response `op` (predict, predict_proba or decision_function)
    on one side (`_Side`), written in the member's own `dtype` into
    the 8-byte words at `dst` (`capacity` words), then narrowed in place to
    the scorer's words: int32 codes (an int64 predict) or float32 (a float64
    output; the rounding the metric doors' admission applies) unless
    `narrow` is False (THE CV TOOLS' `respond`: the member's own words).
    Answers the output's columns per row (a predict: `predict_cols`, one
    per output of a multi-output member). `dst` a slot's word (negative):
    the answer is left there as float32 rows, and nothing comes home."""
    var run = _RunPtr(unsafe_from_address=run_at)
    var call = member_call_of(run[].plans[v], run[].states[v])
    var count = side.count
    var width = max(predict_cols, 1)
    if op != MEMBER_OP_PREDICT:
        width = max(member_outputs_of(run[].plans[v], call, op), 1)
    if count * width > capacity:
        raise Error("mojolearn: internal error (please report it): a member response wider than its classes")
    # its call-stage option words (lane nested-meta P3 a2), after the OUTPUTS question (which reads the plan's words)
    _response_asked(run_at, v, call, side, cols)
    if dst < 0:  # (a slot's word: the answer stays on the device as float32 rows, `slot_ops` in `msel_search_run`)
        call.dst = member_word_view(dst, count, width)
        _offered(run[].plans[v].member, op, call, side)
        return width
    call.dst = MemberMatrix(dst, count, width, dtype)
    _offered(run[].plans[v].member, op, call, side)
    var words = count * width
    if log:
        # LANE mf-r9d (door :3789): a scorer whose response is
        # predict_log_proba. scikit-learn 1.9 hands `np.log(predict_proba(X))`
        # to the metric as it hands predict_proba (utils/_response.py lines
        # 217-223: the same `_process_predict_proba`); the log is taken in the
        # member's own precision through the checks/numerics seam (`_log_word`,
        # as the cv tools' `respond_log`), BEFORE the narrowing below, which
        # then rounds it as the metric doors' admission rounds a float64. Float32 probabilities' logs are the metric
        # programs' own first stage, the same word on every column (MAP_LOG, `msel_search_run`).
        if op != MEMBER_OP_PREDICT_PROBA or (dtype != MEMBER_F32 and dtype != MEMBER_F64):
            raise Error("mojolearn: internal error (please report it): predict_log_proba is the log of a float predict_proba")
        if dtype == MEMBER_F64:
            var p64 = _F64P(unsafe_from_address=dst)
            for i in range(words):  # driver-loop: over the side's probabilities (their logs, float64)
                p64[unsafe_offset=i] = _log_word(p64[unsafe_offset=i], MEMBER_F64)
    if not narrow:
        return width
    if dtype == MEMBER_I64:
        var wide = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
        var narrow = _I32P(unsafe_from_address=dst)
        for i in range(words):  # ascending: word i is read (8 bytes at 8i) before any later write reaches it
            narrow[unsafe_offset=i] = Int32(wide[unsafe_offset=i])
    elif dtype == MEMBER_F64:
        _narrow_f64(dst, words)
    return width


struct _SideSlots(Movable):
    """Slots of the hand-off store a search holds for its scorers (THE ANSWERS THAT STAY ON THE DEVICE, `msel_search_run`):
    freed when this value ends, returned or raised, after the runs that read them."""
    var held: List[MemberHandoff]

    def __init__(out self):
        self.held = List[MemberHandoff]()

    def room(mut self, route: DeviceRoute, rows: Int, cols: Int) -> Int:
        """The word of a new slot of rows x cols float32 words; 0 where the device has no room for it (the answer then
        comes home, as one that no slot holds does, and its scorers upload it)."""
        try:
            self.held.append(member_handoff_new(route, rows, cols))
            return fold_x_word(self.held[len(self.held) - 1].slot)
        except:
            return 0

    def __deinit__(deinit self):
        _ = member_handoffs_free(self.held)


def _side_there(mut slots: _SideSlots, route: DeviceRoute, address: Int, rows: Int, cols: Int, mut slot: Int,
                mut inputs: MetricKeptInputs):
    """The side's rows x cols 4-byte host words at `address`, read by every program of `inputs`' route from `slot`: one
    upload, at the first score that asks (`slot` -1). Where the device has no room for them each program uploads them."""
    if address == 0 or rows * cols < 1:
        return
    if slot < 0:
        try:
            slots.held.append(member_handoff_input(route, address, rows, cols))
        except:
            return
        slot = slots.held[len(slots.held) - 1].slot
    inputs.add(address, slot, List[Int32]())


def _on_this_device(plan: MemberPlan) -> Bool:
    """The candidate runs on the GPU image whose store the metric programs read. Never raises."""
    return (plan.route.mode == MEMBER_ROUTE_MODE and plan.route.vendor == MEMBER_ROUTE_VENDOR
            and member_handoff_route(plan.route))


def _slot_answers(plan: MemberPlan, state: Int, codes: Bool, mut codes_of: Int, mut codes_cols: Int) -> Bool:
    """Whether the fitted member leaves a float32 answer in a hand-off slot (core/member_abi.mojo
    MEMBER_DEVICE_DST_PREDICT, asked of the state as it stands); with `codes`, also which answer its class codes are read off
    (MEMBER_CODES_OF_*), as an operation, and that one's columns (0: none, its codes are answered into host words). One
    question a unit, two for its codes; a member that cannot say is asked for host words."""
    try:
        var ask = member_call_of(plan, state)
        var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, ask)
        if (mask & MEMBER_DEVICE_DST_PREDICT) == 0:
            return False
        if codes and (mask & (MEMBER_CODES_OF_DECISION | MEMBER_CODES_OF_PROBA)) != 0:
            var op = MEMBER_OP_DECISION if (mask & MEMBER_CODES_OF_DECISION) != 0 else MEMBER_OP_PREDICT_PROBA
            var width = member_call_of(plan, state)
            codes_cols = max(member_outputs_of(plan, width, op), 1)
            # (one column of probabilities is a fit on rows of one class, whose code is 0: not a sign, as one decision is)
            if op == MEMBER_OP_DECISION or codes_cols > 1:
                codes_of = op
        return True
    except:
        return False


def _narrow_f64(dst: Int, words: Int):
    """`words` float64 words at `dst` narrowed to float32 in place (moved unchanged out of `_respond`, lane w978: the
    class's own R^2 leaves a float64 prediction as written and narrows it only for the program that scores a side of
    under two rows)."""
    var wide = _F64P(unsafe_from_address=dst)
    var narrow = _F32P(unsafe_from_address=dst)
    for i in range(words):  # ascending: word i is read (8 bytes at 8i) before any later write reaches it
        narrow[unsafe_offset=i] = Float32(wide[unsafe_offset=i])


def _laid_there(plan: MselSearchPlan) -> Bool:
    """Every candidate reads a CSR in slots, at its fit and at a prediction, of one route's store. A few compares a
    candidate, once a search given a sparse X."""
    for c in range(len(plan.plans)):  # small-loop(the candidates)
        if (not member_handoff_route(plan.plans[c].route)
                or not member_handoff_routes_match(plan.plans[0].route, plan.plans[c].route)
                or not member_device_x(plan.masks[c], MEMBER_OP_FIT)
                or not member_device_x(plan.masks[c], MEMBER_OP_PREDICT)):
            return False
    return len(plan.plans) > 0


def _same_image(a: MemberPlan, b: MemberPlan) -> Bool:
    """Two candidates run on one image of one family's kind (the same
    member entry and route words): their calls share one scope cache."""
    return (a.family == b.family and a.kind == b.kind and a.route.device == b.route.device
            and a.route.mode == b.route.mode and a.route.vendor == b.route.vendor)


def msel_search_rows(plan: MselSearchPlan) -> List[Int]:
    """THE RESIDENT ROUTE per candidate (module note), one
    `SEARCH_ROWS_*` word each, decided once per fit: GATHERED without a
    scope and pin or for a member that reads no row numbers; INDEXED for one
    that does (its kind's mask and its entry's answer both); RESIDENT for
    those of them on the image of the first candidate that keeps X resident
    (`MEMBER_CAN_SCOPE`): only they are offered X's pin."""
    var m = len(plan.plans)
    var out = List[Int](length=max(m, 1), fill=SEARCH_ROWS_GATHERED)
    if plan.scope == MEMBER_SCOPE_NONE or plan.pin == 0 or len(plan.masks) != m or plan.weighs or plan.form != 0:
        # (lane w1001: a weighted score reads its side's rows and weights as one block each; so is a side of a CSR)
        return out^
    var first = -1
    for c in range(m):  # driver-loop: over the candidates (one route word each, once per fit)
        if (plan.masks[c] & SEARCH_PAIRWISE) != 0:
            continue  # (lane w1001: a fold of a precomputed matrix has columns of its own: a block)
        var mask = plan.masks[c]
        if (mask & MEMBER_CAN_ROW_INDEX) == 0 or not plan.plans[c].member.can(MEMBER_CAN_ROW_INDEX):
            continue
        out[c] = SEARCH_ROWS_INDEXED
        if (mask & MEMBER_CAN_SCOPE) == 0:
            continue
        if first < 0:
            first = c
        if _same_image(plan.plans[c], plan.plans[first]):
            out[c] = SEARCH_ROWS_RESIDENT
    return out^


def _note_kept(plan: MselSearchPlan):
    """A candidate's cache took X's reference: the caller's `pin_kept`
    (THE PIN RULE)."""
    if plan.kept_at != 0:
        _IntP(unsafe_from_address=plan.kept_at)[unsafe_offset=0] = plan.pin


def msel_rows_copied(rows: Int, count: Int) -> List[Int32]:
    """The `count` int32 row numbers at `rows` as a list of their own: one block copy. Once per fold side per fit."""
    var own = List[Int32](length=count, fill=Int32(0))
    if count > 0:
        unsafe_memcpy(dest=own.unsafe_ptr(), src=_I32P(unsafe_from_address=rows), count=count)
    return own^


def _note_y_kept(plan: MselSearchPlan):
    """A candidate's cache took y's reference: the caller's `y_pin_kept`
    (THE PER-INPUT PINS)."""
    if plan.y_kept_at != 0:
        _IntP(unsafe_from_address=plan.y_kept_at)[unsafe_offset=0] = 1


def _same_rows(a: Int, b: Int, count: Int) -> Bool:
    """Two int32 row views of `count` rows hold the same rows in the same
    order (THE CV TOOLS: one gathered test block per distinct test side)."""
    if a == b:
        return True
    var p = _I32P(unsafe_from_address=a)
    var q = _I32P(unsafe_from_address=b)
    for i in range(count):  # native data loop (two row lists; stops at the first difference)
        if p[unsafe_offset=i] != q[unsafe_offset=i]:
            return False
    return True


def _drop_kept(plan: MselSearchPlan, mut res: MselSearchResult, mut warned: MselSearchResult):
    """THE CV TOOLS: release every kept unit state before a raise (the
    caller owns them only when the RUN returns); the warnings so far go to `warned` (`msel_search_run_told`), with the
    failed scores' words they name. Never raises."""
    swap(warned.notices, res.notices)
    swap(warned.score_failed, res.score_failed)
    var used = max(res.n_splits, 1)
    for u in range(len(res.unit_states)):  # driver-loop: over the kept units (one release each)
        if res.unit_states[u] != 0:
            var c = u // used
            var call = MemberCall(plan.plans[c].route, res.unit_states[u])
            member_free(plan.plans[c], call)
            res.unit_states[u] = 0


@always_inline
def _word_at(src: Int, i: Int, dtype: Int) -> Float64:
    """Word `i` of a member response written in its own element type (int
    codes and float32 values exact in float64)."""
    if dtype == MEMBER_I64:
        return Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
    if dtype == MEMBER_I32:
        return Float64(_I32P(unsafe_from_address=src)[unsafe_offset=i])
    if dtype == MEMBER_F64:
        return _F64P(unsafe_from_address=src)[unsafe_offset=i]
    return Float64(_F32P(unsafe_from_address=src)[unsafe_offset=i])


@always_inline
def _log_word(value: Float64, dtype: Int) -> Float64:
    """predict_log_proba's word (`np.log(predict_proba(X))`), in the
    member's own type, through the checks/numerics.mojo seam: the binary64
    log, rounded once for a float32 probability, as the program that logs a
    slot of them does (xtrees/glue_calls.mojo `xt_forest_log_proba`: lane
    w1177, the responses that stay on the device; was the float32 log)."""
    var logged = identical_log64(value)
    return Float64(Float32(logged)) if dtype == MEMBER_F32 else logged


@always_inline
def _lowest(dtype: Int) -> Float64:
    """`np.finfo(predictions.dtype).min` of the member's response type."""
    if dtype == MEMBER_F32:
        return Float64(Float32.MIN_FINITE)
    return Float64.MIN_FINITE


def _place_response(src: Int, src_dtype: Int, cols: Int, count: Int, rows: Int, dst: Int, width: Int,
                    dst_dtype: Int, op: Int, log_words: Bool, held: Int, m: Int, k: Int) raises:
    """THE CV TOOLS' FINAL BUFFER (lane mf-msel5b): one unit's test-side
    response (`count` rows x `cols` words of `src_dtype` at `src`) written
    straight into the caller's result `dst` (8-byte words of `dst_dtype`,
    `width` per row) at the side's int32 rows `rows`: scikit-learn's
    `cross_val_predict` placement `predictions[inv_test_indices]`, with no
    copy between. A fold whose train rows hold only `m` of the `k` classes
    (`held`: their ensemble codes, ascending; 0: every class) is placed as
    `_enforce_prediction_order` (model_selection/_validation.py, scikit-learn
    1.9): a predict's fold codes mapped to the classes; predict_proba (and
    its log) columns at the held classes, 0 (log: the dtype's lowest) for
    the others; decision_function refused for an irregular width or two
    held classes or fewer, else placed with the dtype's lowest elsewhere."""
    var r = _I32P(unsafe_from_address=rows)
    var whole = held == 0
    var place = cols
    var fill = 0.0
    response_columns_refuse(op, count, cols, width, 0 if whole else m, k)
    if not whole and (op == MEMBER_OP_DECISION or log_words):
        fill = _lowest(src_dtype)
    var h = _I32P(unsafe_from_address=held)
    var wide = dst_dtype == MEMBER_I64
    var di = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
    var df = _F64P(unsafe_from_address=dst)
    for i in range(count):  # native data loop (one host task's side: each written once, at its own row)
        var at = Int(r[unsafe_offset=i]) * width
        if not whole and op != MEMBER_OP_PREDICT:
            for c in range(width):
                df[unsafe_offset=at + c] = fill
        for c in range(place):
            var value = _word_at(src, i * cols + c, src_dtype)
            var to = c
            if not whole:
                if op == MEMBER_OP_PREDICT:
                    value = Float64(h[unsafe_offset=Int(value)])
                else:
                    to = Int(h[unsafe_offset=c])
            if log_words:
                value = _log_word(value, src_dtype)
            if wide:
                di[unsafe_offset=at + to] = Int64(value)
            else:
                df[unsafe_offset=at + to] = value


def _partition_check(te_at: List[Int], te_n: List[Int], n: Int) raises:
    """scikit-learn's refusal of cross_val_predict (lane w1177: rows that no fold held out were answered 0): the given folds'
    test rows (int32 rows, each inside 0 .. n-1 by the caller's check) are every row once: n of them, and each row marked. A
    task a fold marks its rows, then a task a range of rows looks for one with no mark. Once per call with given folds."""
    var total = 0
    for f in range(len(te_n)):  # small-loop(the folds)
        total += te_n[f]
    var marks = List[UInt8](length=max(n, 1), fill=UInt8(0))
    var folds = len(te_n)
    if total == n:
        var marks_at = Int(marks.unsafe_ptr())

        def _mark(f: Int) {imm te_at, imm te_n, imm marks_at}:
            var rows = _I32P(unsafe_from_address=te_at[f])
            for i in range(te_n[f]):  # native data loop (one fold's test rows: every writer stores 1)
                _U8P(unsafe_from_address=marks_at)[unsafe_offset=Int(rows[unsafe_offset=i])] = UInt8(1)

        host_parallelize(_mark, folds, n)
        var tasks = max(host_predict_task_count_work(n, n), 1)
        var chunk = host_predict_chunk(n, tasks)
        var lacks = List[UInt8](length=tasks, fill=UInt8(0))
        var lacks_at = Int(lacks.unsafe_ptr())

        def _look(t: Int) {imm marks_at, imm lacks_at, imm chunk, imm n}:
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (one task's rows)
                if _U8P(unsafe_from_address=marks_at)[unsafe_offset=i] == UInt8(0):
                    _U8P(unsafe_from_address=lacks_at)[unsafe_offset=t] = UInt8(1)
                    return

        host_parallelize(_look, tasks)
        _ = len(marks)  # read through their addresses by the tasks above
        for t in range(tasks):  # small-loop(the tasks' answers)
            if lacks[t] != UInt8(0):
                total = -1
    if total != n:
        raise Error("ValueError: cross_val_predict only works for partitions: every row must be in exactly one test set")


def _held_codes_col(codes: Int, rows: Int, count: Int, k: Int, width: Int, column: Int) -> List[Int32]:
    """The classes the `count` int32 rows `rows` hold in column `column` of
    the rows x `width` codes at `codes`, ascending (empty when they hold all
    `k`; lane mf-tail5: a multi-output classifier's folds, each output on its
    own)."""
    var seen = List[UInt8](length=max(k, 1), fill=UInt8(0))
    var y = _I32P(unsafe_from_address=codes)
    var r = _I32P(unsafe_from_address=rows)
    var found = 0
    for i in range(count):  # native input marshaling: one host task's fold (it stops when every class is seen)
        var c = Int(y[unsafe_offset=Int(r[unsafe_offset=i]) * width + column])
        if c >= 0 and c < k and seen[c] == UInt8(0):
            seen[c] = UInt8(1)
            found += 1
            if found == k:
                return List[Int32]()
    var held = List[Int32]()
    for c in range(k):  # small-loop(the classes)
        if seen[c] != UInt8(0):
            held.append(Int32(c))
    return held^


def _holds_no_class(codes: Int, rows: Int, count: Int, width: Int, column: Int) -> Bool:
    """Whether one of the rows of `_held_codes_col` has the code -1 there. It stops at the first."""
    var y = _I32P(unsafe_from_address=codes)
    var r = _I32P(unsafe_from_address=rows)
    for i in range(count):  # native input marshaling: one host task's fold
        if y[unsafe_offset=Int(r[unsafe_offset=i]) * width + column] < Int32(0):
            return True
    return False


# THE FOLDS' CLASSES are read off y's labels and the folds' row numbers, both in host memory as the fit was handed them (a
# search's labels are encoded there, and the folds' numbers are kept there for the units): two passes that say which classes
# each fit is asked for, before any unit exists. On a GPU's column they send nothing up and bring nothing back: a device step
# would upload labels the host holds to download a few words of them, and wait on the queue (0 launches, 0 copies).
# A y lent from a device slot has no host words: its folds' classes are counted where the codes lie (`_fold_targets_there`).


def msel_fold_classes(codes: Int, ks: List[Int], tr_at: List[Int], tr_n: List[Int], marks: Bool,
                      mut held: List[List[Int32]], mut unlabelled: List[Bool]) raises:
    """Per fold and output (output j of fold f at f * len(ks) + j) the classes that the fold's train rows hold among the
    ks[j] of the int32 codes at `codes` (rows x len(ks)), ascending, or no word when they hold them all, and, where `marks`
    asks it, whether a row has none (the code -1; else False). `tr_at` / `tr_n`: each fold's int32 row numbers. One host task
    a fold and output, which stops when it knows; once per search RUN, or per calibration whose units ask it."""
    var width = len(ks)
    var units = len(tr_at) * width
    held = List[List[Int32]](capacity=units)
    var most = 0
    for u in range(units):  # small-loop(one list per fold and output)
        held.append(List[Int32]())
        most = max(most, tr_n[u // width])
    var none = List[UInt8](length=max(units, 1), fill=UInt8(0))
    var held_at = Int(held.unsafe_ptr())
    var none_at = Int(none.unsafe_ptr())
    var ks_at = Int(ks.unsafe_ptr())
    var rows_at = Int(tr_at.unsafe_ptr())
    var counts_at = Int(tr_n.unsafe_ptr())

    def _mark(u: Int) {imm codes, imm width, imm marks, imm held_at, imm none_at, imm ks_at, imm rows_at, imm counts_at}:
        # One fold and output per task: its own list and mark only.
        var rows = _IntP(unsafe_from_address=rows_at)[unsafe_offset=u // width]
        var count = _IntP(unsafe_from_address=counts_at)[unsafe_offset=u // width]
        var j = u % width
        MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=held_at)[unsafe_offset=u] = _held_codes_col(
            codes, rows, count, _IntP(unsafe_from_address=ks_at)[unsafe_offset=j], width, j)
        if marks and _holds_no_class(codes, rows, count, width, j):
            _U8P(unsafe_from_address=none_at)[unsafe_offset=u] = UInt8(1)

    host_parallelize(_mark, units, (4 if marks else 2) * units * most)
    unlabelled = List[Bool](capacity=units)
    for u in range(units):  # small-loop(one mark per fold and output)
        unlabelled.append(none[u] != UInt8(0))
    _ = len(ks)  # read through their addresses by the tasks
    _ = len(tr_at)
    _ = len(tr_n)


def _fold_recoded(codes: Int, n: Int, ks: List[Int], tr_at: List[Int], tr_n: List[Int], held: List[List[Int32]],
                  mut block: List[Int32]) raises -> List[Int]:
    """Per fold the address in `block` of the search's codes (`n` rows x len(ks)) numbered by the classes the fold's train
    rows hold in each output (`msel_fold_classes`), a train row of no class -1 as before, any other row 0 (no fit reads it);
    0 for a fold that lacks none. One host task a lacking fold, once per search RUN that has one."""
    var width = len(ks)
    var used = len(held) // width
    var most = 1
    for j in range(width):  # small-loop(the outputs)
        most = max(most, ks[j])
    var at = List[Int](length=used, fill=0)
    var lacking = List[Int]()
    for f in range(used):  # small-loop(the folds)
        var lacks = False
        for j in range(width):  # small-loop(the outputs)
            lacks = lacks or len(held[f * width + j]) > 0
        if lacks:
            lacking.append(f)
    if len(lacking) == 0:
        return at^
    var tables = List[Int32](length=len(lacking) * width * (most + 1), fill=Int32(0))
    for i in range(len(lacking)):  # small-loop(the lacking folds)
        for j in range(width):  # small-loop(the outputs)
            var first = (i * width + j) * (most + 1)
            ref own = held[lacking[i] * width + j]
            tables[first] = Int32(-1)
            for c in range(ks[j] if len(own) == 0 else 0):  # small-loop(an output that lacks no class)
                tables[first + 1 + c] = Int32(c)
            for c in range(len(own)):  # small-loop(the classes the fold holds)
                tables[first + 1 + Int(own[c])] = Int32(c)
    var cells = n * width
    block = List[Int32](unsafe_uninit_length=max(len(lacking) * cells, 1))  # every word is written by its fold's task
    var block_at = Int(block.unsafe_ptr())
    var tables_at = Int(tables.unsafe_ptr())
    var lacking_at = Int(lacking.unsafe_ptr())
    var rows_at = Int(tr_at.unsafe_ptr())
    var counts_at = Int(tr_n.unsafe_ptr())

    def _recode(i: Int) {imm codes, imm width, imm most, imm cells, imm block_at, imm tables_at, imm lacking_at, imm rows_at,
                         imm counts_at}:
        # One lacking fold per task: its own part of the block only.
        var f = _IntP(unsafe_from_address=lacking_at)[unsafe_offset=i]
        var rows = _I32P(unsafe_from_address=_IntP(unsafe_from_address=rows_at)[unsafe_offset=f])
        var count = _IntP(unsafe_from_address=counts_at)[unsafe_offset=f]
        var src = _I32P(unsafe_from_address=codes)
        var into = _I32P(unsafe_from_address=block_at + 4 * i * cells)
        for e in range(cells):  # native input marshaling: the fold's part cleared
            into[unsafe_offset=e] = Int32(0)
        for j in range(width):  # small-loop(the outputs)
            var to = _I32P(unsafe_from_address=tables_at + 4 * (i * width + j) * (most + 1))
            for r in range(count):  # native input marshaling: the fold's train rows, output j's codes
                var e = Int(rows[unsafe_offset=r]) * width + j
                into[unsafe_offset=e] = to[unsafe_offset=Int(src[unsafe_offset=e]) + 1]

    host_parallelize(_recode, len(lacking), 4 * len(lacking) * cells)
    _ = len(tables)  # read through their addresses by the tasks
    _ = len(tr_at)
    _ = len(tr_n)
    for i in range(len(lacking)):  # small-loop(the lacking folds)
        at[lacking[i]] = block_at + 4 * i * cells
    return at^


def _fold_targets_there(plan: MselSearchPlan, n: Int, k: Int, fit_k: Int, tr_at: List[Int], tr_n: List[Int],
                        mut fold_y: List[HandedSlot], mut plain: List[Bool], mut held: List[List[Int32]],
                        mut unlabelled: List[Bool]) raises:
    """y IN A HAND-OFF SLOT (lane w1090e; `plan.y` below 0): each fold's train rows' targets gathered on the device into a
    slot of the fold's own (`fold_y[f]`: the one row gather, core/member_set_run.mojo `member_slot_drawn`; only the row
    numbers go up), which every candidate's fit on that fold reads. `k` above 0, a classifier's codes of `k` classes: the
    rows of each class in the fold are counted where they lie (k + 1 integers home, the rows of no class first), and a fold
    whose fits read other codes than y's gets them by one launch over a table of k + 1 words made here from those counts
    (core/member_device_io.mojo `member_handoff_mapped`; lane w1090i: it was a sort of the fold's labels): a fold that lacks
    a class, over the classes it holds, ascending, as `_fold_recoded` numbers them; and THE LABEL -1 AS NO LABEL
    (`MselSearchPlan.semi`), whose fits read the `fit_k` classes `plan.kept`, -1 for a row of any other. `held[f]`: the
    classes of the fits' that the fold holds, empty when it holds them all, and `unlabelled[f]` whether one of its rows is
    of none of them, as `msel_fold_classes` answers over the fits' own codes; `plain[f]`: the slot holds y's own codes, so a
    side of the same rows is scored on it. `k` 0: the gather alone, and `held` and `unlabelled` are left as they are. One
    gather a fold, for a classifier one counting launch, and at most one map; nothing per candidate, no row of y home."""
    var route = plan.plans[0].route
    var fits = List[Int32](length=max(k, 1), fill=Int32(-1))  # each of y's classes among the fits'
    for c in range(fit_k):  # small-loop(the fits' classes)
        fits[Int(plan.kept[c]) if plan.semi else c] = Int32(c)
    for f in range(len(tr_at)):  # driver-loop: over the folds (a gather on the device each, a count and at most one map)
        fold_y.append(HandedSlot())
        plain.append(True)
        fold_y[f].slot = member_slot_drawn(route, plan.y, n, max(plan.y_cols, 1), tr_at[f], tr_n[f], 0, 0, False)
        if k < 1:
            continue
        var own = List[Int32]()
        unlabelled.append(False)
        if not fold_y[f].given():  # (a fold of no train row: nothing to count; its fit refuses in its own words)
            held.append(own^)
            continue
        var codes = fold_y[f].slot.view()
        codes.dtype = MEMBER_I32
        var counts = List[Int64]()
        if not member_handoff_class_counts(route, codes, k, counts, True):
            raise Error("ValueError: y codes outside [0, n_classes)")
        unlabelled[f] = counts[0] > 0
        var rows_of = List[Int64](length=max(fit_k, 1), fill=Int64(0))
        for c in range(k):  # small-loop(the classes)
            if fits[c] >= 0:
                rows_of[Int(fits[c])] = counts[1 + c]
            elif counts[1 + c] > 0:
                unlabelled[f] = True
        var rank = List[Int32](length=max(fit_k, 1), fill=Int32(-1))
        for c in range(fit_k):  # small-loop(the fits' classes, ascending)
            if rows_of[c] > 0:
                rank[c] = Int32(len(own))
                own.append(Int32(c))
        if len(own) < fit_k or plan.semi:
            var table = List[Int32](length=k + 1, fill=Int32(-1))
            for c in range(k):  # small-loop(the classes)
                if fits[c] >= 0:
                    table[1 + c] = rank[Int(fits[c])]
            var coded = member_handoff_mapped(route, codes, table)
            if not coded.given():
                raise Error("mojolearn: internal error (please report it): a fold's class codes in a slot were not coded over the classes it holds")
            swap(fold_y[f].slot, coded)
            member_handoff_free(coded)  # (the fold's codes among all the classes: its fits read the coded ones)
            plain[f] = False
        if len(own) == fit_k:
            own = List[Int32]()
        held.append(own^)


def _fold_outputs_there(plan: MselSearchPlan, n: Int, tr_at: List[Int], tr_n: List[Int], mut fold_y: List[HandedSlot],
                        mut plain: List[Bool], mut held: List[List[Int32]], mut lacks: List[Int]) raises:
    """`_fold_targets_there` of a classifier's codes of SEVERAL OUTPUTS in a hand-off slot (lane w1177; rows x `plan.y_cols`
    int32 codes, each output's own): each fold's train rows gathered there, each output's column of them counted there, and
    a fold that lacks a class of some output given the codes its fits read, each output's over the classes it holds
    (core/member_slot_folds.mojo `slot_codes_by_output`). `held[f * outputs + j]`: the classes the fold holds of output j,
    ascending, empty when it holds them all; `lacks[f]`: 1 where one is not; `plain[f]`: the slot holds y's own codes. A
    gather a fold, two launches an output and fold, one more for a lacking fold; no row of y home."""
    var route = plan.plans[0].route
    var outputs = plan.y_cols
    var longest = 1
    for j in range(outputs):  # small-loop(the outputs)
        longest = max(longest, plan.class_counts[j])
    var into: List[Int32] = [Int32(0)]
    for f in range(len(tr_at)):  # driver-loop: over the folds (a gather on the device each, then its outputs)
        fold_y.append(HandedSlot())
        plain.append(True)
        lacks.append(0)
        fold_y[f].slot = member_slot_drawn(route, plan.y, n, outputs, tr_at[f], tr_n[f], 0, 0, False)
        var table = List[Int32](length=outputs * longest, fill=Int32(-1))
        for j in range(outputs):  # driver-loop: over the outputs (one column and one count each)
            var own = List[Int32]()
            var k = plan.class_counts[j]
            if tr_n[f] > 0:
                var column = HandedSlot()
                var word = column.make(route, tr_n[f], 1)
                into[0] = Int32(j)
                member_handoff_columns(route, fold_y[f].slot.view(), into, member_word_view(word, tr_n[f], 1), 0, 1.0)
                var counts = List[Int64]()
                if not member_handoff_class_counts(route, member_word_view(word, tr_n[f], 1), k, counts):
                    raise Error("ValueError: y codes outside [0, n_classes)")
                _ = column.given()  # read by the count above
                for c in range(k):  # small-loop(the output's classes, ascending)
                    if counts[c] > 0:
                        table[j * longest + c] = Int32(len(own))
                        own.append(Int32(c))
            if len(own) == k:
                own = List[Int32]()
            elif len(own) > 0:
                lacks[f] = 1
            held.append(own^)
        if lacks[f] != 0:
            var coded = slot_codes_by_output(fold_y[f].slot, table)
            swap(fold_y[f].slot, coded)
            member_handoff_free(coded)  # (the fold's codes among all the classes: its fits read the coded ones)
            plain[f] = False


def _asks_held(plan: MemberPlan) -> Bool:
    """Whether the fit of `plan` takes the words of `meta_held_tell`: a nested search, and the meta-estimators that hand
    them on. One compare for a leaf, once per unit of a search over one of those on rows that lack a class."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    return (kind == META_SEARCH_CLASSIFIER or kind == META_PIPE_CLASSIFIER or kind == META_CALIBRATED
            or kind == META_VOTE_CLASSIFIER or kind == META_STACK_CLASSIFIER or kind == META_BAG_CLASSIFIER
            or kind == META_RFE_CLASSIFIER or kind == META_MULTI_CLASSIFIER)


def _output_places(plan: MselSearchPlan, j: Int, held: List[Int32]) -> List[Int32]:
    """Which classes of its admission's the codes of output `j` are in a fold whose rows hold the classes `held` of this
    fit's (none: all of them), through `plan.places` where this fit was told its own. A few words a fold and output."""
    var out = List[Int32]()
    for c in range(len(held) if len(held) > 0 else plan.class_counts[j]):  # small-loop(the classes it holds)
        var own = held[c] if len(held) > 0 else Int32(c)
        out.append(plan.places[j][Int(own)] if len(plan.places) > 0 else own)
    return out^


def _outputs_held(plan: MselSearchPlan, held: List[List[Int32]], first: Int) -> List[Int32]:
    """The classes that a fold's rows hold of each output (`held[first + j]`; none: all of them), numbered one output's
    after another as `plan.values` are. A few words, once per unit on a fold that lacks a class of an output."""
    var kept = List[Int32]()
    var start = 0
    for j in range(len(plan.class_counts)):  # small-loop(the outputs)
        ref own = held[first + j]
        for c in range(len(own) if len(own) > 0 else plan.class_counts[j]):  # small-loop(the classes it holds)
            kept.append(Int32(start) + (own[c] if len(own) > 0 else Int32(c)))
        start += plan.class_counts[j]
    return kept^


def _own_codes(glue: EntryRef, codes: Int, n: Int, kept: List[Int32], classes: Int) raises -> List[Int32]:
    """The `n` int32 codes at `codes`, of `classes` classes, as codes of the classes `kept` (class c of them is class
    kept[c] of all; lane w965: a frozen classifier's own, lane w973: a self-training's): any other class -1. One gather on
    the glue's device, the host column's on the host. Once per search RUN over a self-training whose y holds the label -1,
    or scored by the search below it whose y holds a class a frozen classifier never saw."""
    var to = List[Int32](length=max(classes, 1), fill=Int32(-1))
    for c in range(len(kept)):  # small-loop(the classifier's classes)
        to[Int(kept[c])] = Int32(c)
    var out = List[Int32](length=max(n, 1), fill=Int32(0))
    if n > 0:
        _ = xt_gather_i32(glue, Int(to.unsafe_ptr()), codes, Int(out.unsafe_ptr()), len(to), n)
    _ = len(to)  # read through its address by the gather
    return out^


def _map_multi_codes(buffer: Int, dtype: Int, count: Int, outputs: Int, held_at: Int, f: Int):
    """A MULTI-OUTPUT CLASSIFIER'S LACKING FOLD (lane mf-tail5): its unit's
    predicted fold codes (`count` rows x `outputs`, int32, int64 or float64 at
    `buffer`) mapped in place, per output, to the classes' codes (output j
    of fold f's held classes, `held_at`'s list f * outputs + j; empty: that
    output holds every class, its codes unchanged), as each output's fold
    estimator predicts its own labels."""
    var lists = MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=held_at)
    for j in range(outputs):  # small-loop(the outputs)
        var h = Int(lists[unsafe_offset=f * outputs + j].unsafe_ptr())
        var m = len(lists[unsafe_offset=f * outputs + j])
        if m == 0:
            continue
        var held = _I32P(unsafe_from_address=h)
        for i in range(count):  # native data loop (one host task's side: output j's code)
            if dtype == MEMBER_I64:
                var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=buffer)
                w[unsafe_offset=i * outputs + j] = Int64(held[unsafe_offset=Int(w[unsafe_offset=i * outputs + j])])
            elif dtype == MEMBER_F64:  # (a ClassifierChain's predict: its codes are float64 numbers)
                var w = _F64P(unsafe_from_address=buffer)
                w[unsafe_offset=i * outputs + j] = Float64(held[unsafe_offset=Int(w[unsafe_offset=i * outputs + j])])
            else:
                var w = _I32P(unsafe_from_address=buffer)
                w[unsafe_offset=i * outputs + j] = held[unsafe_offset=Int(w[unsafe_offset=i * outputs + j])]


def _place_multi_proba(src: Int, src_dtype: Int, cols: Int, count: Int, rows: Int, dsts: Int, outputs: Int,
                       counts_at: Int, held_at: Int, f: Int, log_words: Bool) raises:
    """THE CV TOOLS' PER-OUTPUT BUFFERS (lane mf-tail5): a multi-output
    classifier unit's test-side predict_proba (`count` rows x `cols` words
    of `src_dtype` at `src`: each output's columns in turn, the fold
    estimator's own classes) written into output j's result (the float64
    rows x `counts[j]` block whose address is word j at `dsts`; `counts`
    the outputs' class counts, Int words at `counts_at`) at the
    side's int32 rows: scikit-learn's cross_val_predict of a list response,
    each output placed by `_enforce_prediction_order` over that output's
    classes (a lacking output's columns at its held classes, 0 elsewhere;
    `held_at`: fold f's per-output held lists, 0: none lack). `log_words`
    (lane mf-rows8b): predict_log_proba, each output's `np.log` of its
    block in the member's precision, the dtype's lowest at a lacking
    output's other classes (`_enforce_prediction_order`'s float_min)."""
    var r = _I32P(unsafe_from_address=rows)
    var counts = _IntP(unsafe_from_address=counts_at)
    var addresses = _IntP(unsafe_from_address=dsts)
    var lists = MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=held_at)
    var total = 0
    for j in range(outputs):  # small-loop(the outputs: the member's columns of each)
        var m = len(lists[unsafe_offset=f * outputs + j]) if held_at != 0 else 0
        total += m if m > 0 else counts[unsafe_offset=j]
    if total != cols:
        raise Error("mojolearn: internal error (please report it): a multi-output fold member answered " + String(cols) + " probability columns for "
                    + String(total) + " held")
    var offset = 0
    for j in range(outputs):  # small-loop(the outputs: one result block each)
        var k = counts[unsafe_offset=j]
        var m = len(lists[unsafe_offset=f * outputs + j]) if held_at != 0 else 0
        var width = m if m > 0 else k
        var held = _I32P(unsafe_from_address=Int(lists[unsafe_offset=f * outputs + j].unsafe_ptr()) if m > 0 else 0)
        var df = _F64P(unsafe_from_address=addresses[unsafe_offset=j])
        for i in range(count):  # native data loop (one host task's side: each written once, at its own row)
            var at = Int(r[unsafe_offset=i]) * k
            if m > 0:
                for c in range(k):
                    df[unsafe_offset=at + c] = _lowest(src_dtype) if log_words else 0.0
            for c in range(width):
                var to = Int(held[unsafe_offset=c]) if m > 0 else c
                var value = _word_at(src, i * cols + offset + c, src_dtype)
                df[unsafe_offset=at + to] = _log_word(value, src_dtype) if log_words else value
        offset += width


def _multi_lacking_score(run_at: Int, v: Int, side: _Side, cols: Int, outputs: Int, held_at: Int, f: Int,
                         weights: List[Float32]) raises -> Float64:
    """A MULTI-OUTPUT CLASSIFIER'S OWN SCORE on a fold that lacks a class in
    some output (lane mf-tail5): `MultiOutputClassifier.score`,
    `np.mean(np.all(y == y_pred, axis=1))`, of the unit's predict mapped
    back to the classes' codes per output (`_map_multi_codes`; `held_at` 0:
    the fold lacks none), against the side's codes (rows x `outputs`).
    `weights`: the side's float32 row weights (empty: none), for the weighted
    share of the rows that are right (`_outputs_form`)."""
    var count = side.count
    var buffer = List[Int32](length=max(count * outputs, 1), fill=Int32(0))
    _ = _respond(run_at, v, MEMBER_OP_PREDICT, side, cols, Int(buffer.unsafe_ptr()), count * outputs, MEMBER_I32,
                 False, outputs)
    if held_at != 0:
        _map_multi_codes(Int(buffer.unsafe_ptr()), MEMBER_I32, count, outputs, held_at, f)
    if len(weights) > 0:
        var right = Float64(0.0)
        var all = Float64(0.0)
        for i in range(count):  # native data loop (one host task's side: the weight of the rows that are right)
            var w = Float64(weights[i])
            all += w
            right += w if _row_right(buffer, side, i, outputs) else 0.0
        return right / all
    var hits = 0
    for i in range(count):  # native data loop (one host task's side: the rows that are right)
        if _row_right(buffer, side, i, outputs):
            hits += 1
    return Float64(hits) / Float64(count) if count > 0 else 0.0


@always_inline
def _row_right(called: List[Int32], side: _Side, i: Int, outputs: Int) -> Bool:
    """Whether every output of the side's row `i` is called as y has it."""
    var row = Int(_I32P(unsafe_from_address=side.index)[unsafe_offset=i]) if side.index != 0 else i
    var src = _I32P(unsafe_from_address=side.y if side.index == 0 else side.base_y)
    var equal = True
    for j in range(outputs):
        if called[i * outputs + j] != src[unsafe_offset=row * outputs + j]:
            equal = False
    return equal


@always_inline
def _run_start(rows: Int, count: Int) -> Int:
    """The first row when the int32 rows at `rows` are one ascending run of
    consecutive rows (the side is then a view of X), else -1 (lane
    mf-msel5b: the slice route's views, for every fold source)."""
    if count <= 0:
        return -1
    var r = _I32P(unsafe_from_address=rows)
    var first = Int(r[unsafe_offset=0])
    if Int(r[unsafe_offset=count - 1]) - first != count - 1:
        return -1
    for i in range(1, count):  # native data loop (one host task's side; stops at the first gap)
        if Int(r[unsafe_offset=i]) != first + i:
            return -1
    return first


def _plan_scorer(plan: MselSearchPlan, codes: List[Int], j: Int) raises -> MselScorer:
    """Scorer `j` of the plan: its table row with its options. A make_scorer whose response is another than its metric's
    (`MselScorerOptions.wrong`) is the metric's row over that response (metrics/msel_scorer_other.mojo)."""
    var opts = plan.options[j] if j < len(plan.options) else MselScorerOptions()
    var other = opts.wrong
    var response = opts.resp
    var log = opts.log
    if other:
        opts.wrong = False
        opts.resp = 0
        opts.log = False
    var row = msel_scorer_row(codes[j], opts, Int(plan.selections.unsafe_ptr()))
    if other:
        row.wrong = True
        row.op = response
        row.log = log
    return row


#: How a search given row weights scores scoring=None (`_weighed_form`): the candidates' own SCORE with the side's weights;
#: the accuracy or the R^2 of their predictions, weighted, as their class's `score` computes it; or unweighted.
comptime _WEIGHED_OWN = 0
comptime _WEIGHED_ACCURACY = 1
comptime _WEIGHED_R2 = 2
comptime _WEIGHED_NONE = 3
#: ... or the weighted share of the rows whose every output is right, a classifier's of several outputs (`_outputs_form`)
comptime _WEIGHED_OUTPUTS = 4
#: `_outputs_form`: not such a score; the score; scikit-learn's refusal of it
comptime _OUTPUTS_OWN = 0
comptime _OUTPUTS_WEIGHED = 1
comptime _OUTPUTS_REFUSED = 2


def _outputs_form(plan: MselSearchPlan) -> Int:
    """The own score of a classifier of several outputs with row weights is accuracy_score's (base.py
    `ClassifierMixin.score`): of outputs that hold two labels among them all, a multilabel y, the weighted share of the
    rows whose every output is right; of more, 'multiclass-multioutput is not supported'. The labels are the plan's words
    of them, output after output. A few words, once per such search."""
    var total = 0
    for j in range(len(plan.class_counts)):  # small-loop(the outputs)
        total += plan.class_counts[j]
    var distinct = List[String]()
    for c in range(min(total, len(plan.label_words))):  # small-loop(the outputs' classes)
        var seen = False
        for i in range(len(distinct)):  # small-loop(the labels so far: at most three)
            seen = seen or distinct[i] == plan.label_words[c]
        if not seen:
            distinct.append(plan.label_words[c].copy())
        if len(distinct) > 2:
            return _OUTPUTS_REFUSED
    return _OUTPUTS_WEIGHED


def _weighed_form(plan: MselSearchPlan, multi_cls: Bool) raises -> Int:
    """scikit-learn hands a search's `sample_weight` to the estimator's own `score` where that method takes it
    (metrics/_scorer.py `_PassthroughScorer._accept_sample_weight`): every classifier's and regressor's does; a search's,
    a feature elimination's, a MultiOutputClassifier's, a transformer's and a density's do not. Every candidate is of the
    first one's class. One question of a member, once per such search."""
    ref first = plan.plans[0]
    var mask = plan.masks[0]
    if first.family == MEMBER_FAMILY_ENSEMBLE:
        var kind = Int(first.params[0])
        if (meta_searches(first) or kind == META_RFE_CLASSIFIER or kind == META_RFE_REGRESSOR
                or kind == META_MULTI_CLASSIFIER):
            return _WEIGHED_NONE
        return _WEIGHED_OWN  # (a meta-estimator's SCORE reads its call's weights)
    if (mask & MEMBER_CAN_WEIGHTED_SCORE) != 0:
        return _WEIGHED_OWN
    if multi_cls:
        return _WEIGHED_OUTPUTS
    if plan.classes > 0:
        return _WEIGHED_ACCURACY
    if plan.y != 0 and (mask & MEMBER_CAN_PREDICT) != 0:
        var dtype = member_output_dtype(plan.plans[0], MEMBER_OP_PREDICT, plan.cols, max(plan.y_cols, 1), MEMBER_F32)
        if dtype == MEMBER_F32 or dtype == MEMBER_F64:
            return _WEIGHED_R2  # (a member that predicts real numbers is a regressor; ids are a clusterer's or a mixture's)
    return _WEIGHED_NONE


def _params_check(plan: MselSearchPlan) raises:
    """The row weights a search was given against its candidates, in scikit-learn's words, before any fit: `sample_weight`
    goes to a fit that takes it, to a search (which hands it on) and to no Pipeline; `step__sample_weight` to a Pipeline or a
    search. Two compares for a search given none."""
    if plan.weights == 0 and plan.step_weights.count() == 0:
        return
    for c in range(len(plan.plans)):  # small-loop(the candidates of a search given weights)
        if _refused_word(plan.masks[c]) >= 0:
            continue
        ref one = plan.plans[c]
        var pipe = one.family == MEMBER_FAMILY_ENSEMBLE and (Int(one.params[0]) == META_PIPE_CLASSIFIER
                                                             or Int(one.params[0]) == META_PIPE_REGRESSOR)
        if plan.weights != 0 and pipe:
            raise Error(meta_pipe_keyword_words(String("sample_weight")))
        if plan.weights != 0 and (plan.masks[c] & MEMBER_CAN_SAMPLE_WEIGHT) == 0 and not meta_searches(one):
            raise Error("TypeError: fit() got an unexpected keyword argument 'sample_weight'")
        if plan.step_weights.count() > 0 and not pipe and not meta_searches(one):
            raise Error("TypeError: fit() got an unexpected keyword argument of a Pipeline's step")


def _multi_output_scorers(codes: List[Int], plan: MselSearchPlan, multi_cls: Bool) raises -> Bool:
    """Lane mf-rows8b: the member's own score alone, or every scorer one
    that reads the member's predict (a regression, label or clustering row:
    a multi-output target's search). Replaces `_regression_scorers` (lane
    mf-score8 round b: regression rows only), removed. Lane mf-r9c: a
    MULTI-OUTPUT CLASSIFIER (`multi_cls`) also by its probability rows (each
    side scikit-learn's reading of the per-output list,
    core/msel_scorer_run.mojo `_multi_proba_value`)."""
    if len(codes) == 1 and codes[0] == SEARCH_SCORE_MEMBER:
        return True
    for j in range(len(codes)):  # small-loop(the scorers)
        if codes[j] == SEARCH_SCORE_MEMBER:
            return False
        var row = _plan_scorer(plan, codes, j)
        # LANE w3f5-b: a regression row over a transformer's transform(X)
        # block reads the outputs as a multi-output regressor's predict
        if (row.op != MEMBER_OP_PREDICT and not (multi_cls and row.op == MEMBER_OP_PREDICT_PROBA)
                and not (row.op == MEMBER_OP_TRANSFORM and msel_scorer_regression(row))):
            return False
    return True


def _int_split_checks(n_splits: Int, n: Int) raises:
    """An int cv's KFold refusals (scikit-learn's words), before any fold row is made."""
    if n_splits < 2:
        raise Error("ValueError: k-fold cross-validation requires at least one train/test split by setting "
                    + "n_splits=2 or more, got n_splits=" + String(n_splits) + ".")
    if n_splits > n:
        raise Error("ValueError: Cannot have number of splits n_splits=" + String(n_splits)
                    + " greater than the number of samples: n_samples=" + String(n) + ".")


def _int_folds(plan: MselSearchPlan, n_splits: Int, rows_at: Int, mut fold_counts: List[Int32]) raises -> Int:
    """THE INT CV's folds (KFold, StratifiedKFold over a classifier's codes) written by the x_trees glue into the
    caller's `n_splits` x n int32 rows at `rows_at` (fold f: its n - c train rows, then its c test rows; c =
    fold_counts[f]); answers the folds used (the last with a test row). ONE body for the RUN's step 1 and the halving
    searches' base folds (`msel_search_int_folds`; lane w28-compose). Once per fit."""
    return _int_folds_of(plan.glue, plan.y if plan.classes > 0 else 0, plan.classes, plan.rows, n_splits, rows_at,
                         fold_counts)


def msel_int_fold_rows(glue: EntryRef, codes: Int, k: Int, n: Int, n_splits: Int, rows_at: Int,
                       mut fold_counts: List[Int32]) raises -> Int:
    """THE INT CV's folds for a caller that is not a search RUN (lane w550-a2a: RFECV's folds, ensemble/
    ensemble_member.mojo `_fit_rfecv`): KFold's refusals (`_int_split_checks`), then the RUN's own body (`_int_folds`)
    over `n` rows (StratifiedKFold over the int32 `codes` of `k` classes when k > 0) into the caller's n_splits x n
    int32 rows at `rows_at` and its n_splits + 1 `fold_counts`; answers the folds used. Once per fit."""
    _int_split_checks(n_splits, n)
    return _int_folds_of(glue, codes, k, n, n_splits, rows_at, fold_counts)


def _int_folds_of(glue: EntryRef, codes: Int, k: Int, n: Int, n_splits: Int, rows_at: Int,
                  mut fold_counts: List[Int32]) raises -> Int:
    """`_int_folds`' body over its words (the glue's fold writer, `xt_device_folds`, then the folds used)."""
    var codes_at = codes if k > 0 else Int(fold_counts.unsafe_ptr())
    var status = xt_device_folds(glue, codes_at, rows_at, Int(fold_counts.unsafe_ptr()), n, n_splits, k)
    if status == 1:
        raise Error("ValueError: n_splits=" + String(n_splits)
                    + " cannot be greater than the number of members in each class.")
    if status != 0:
        raise Error("ValueError: y codes outside [0, n_classes)")
    var used = 0
    for f in range(n_splits):  # driver-loop: over the cv folds
        if Int(fold_counts[f]) > 0:
            used = f + 1
    return used


def msel_search_int_folds(plan: MselSearchPlan, mut train: List[List[Int32]], mut test: List[List[Int32]]) raises:
    """The int cv's folds of `plan` (`plan.n_splits` folds over its rows, stratified on its codes for a classifier) as
    owned int32 row lists, the same folds the RUN makes for that plan (`_int_folds`): the halving searches subsample
    each fold's sides per iteration (model_selection/msel_halving_run.mojo). Once per fit."""
    var n = plan.rows
    var n_splits = plan.n_splits
    _int_split_checks(n_splits, n)
    var fold_counts = List[Int32](length=n_splits + 1, fill=Int32(0))
    var fold_rows = List[Int32](length=max(n_splits * n, 1), fill=Int32(0))
    var used = _int_folds(plan, n_splits, Int(fold_rows.unsafe_ptr()), fold_counts)
    for f in range(used):  # driver-loop: over the cv folds (their rows, copied once per fit)
        var c = Int(fold_counts[f])
        var at = Int(fold_rows.unsafe_ptr()) + 4 * f * n
        var tr = msel_rows_copied(at, n - c)
        var te = msel_rows_copied(at + 4 * (n - c), c)
        train.append(tr^)
        test.append(te^)
    _ = len(fold_rows)  # read through its address by the copies


def msel_search_run(plan: MselSearchPlan) raises -> MselSearchResult:
    """`msel_search_run_told` for a caller that reads no warning of a refused search."""
    var warned = MselSearchResult()
    return msel_search_run_told(plan, warned)


def _refused_wave(mut run: MemberSetRun, last: Int, scored: List[List[Float64]], mut res: MselSearchResult):
    """THE WARNINGS OF A REFUSED SEARCH: the notices of the wave's units up to `last`, the one whose fit or score refused,
    after those of the units before the wave (`res.notices`): each unit's fit's, read before its state goes, then its
    scores' (`scored`, one list a unit; empty when no unit was scored). scikit-learn fits and scores one unit after
    another, so a later unit never ran there. The refusal path only. Never raises."""
    member_set_refused_notices(run, last)
    for v in range(min(last + 1, len(run.notices))):  # driver-loop: over the wave's units up to the refusal
        var words = run.notices[v].copy()
        if v < len(scored):
            words.extend(scored[v].copy())
        if len(words) > 0:
            res.notices.append(words^)


def msel_search_run_told(plan: MselSearchPlan, mut warned: MselSearchResult) raises -> MselSearchResult:
    """The whole search fit over native members (module note). Raises the
    door's words for empty candidates, the folds' refusals and (error_score
    'raise') the first failing unit's words. When it refuses, `warned` (a new result) holds the warnings of its units up
    to the refusal: `notices`, and the failed scores' words those name (`score_failed`)."""
    var n = plan.rows
    var d = plan.cols
    var m = len(plan.plans)
    var k = plan.classes
    var classifier = k > 0
    var y_dtype = plan.y_dtype
    var y_cols = max(plan.y_cols, 1)
    # A MULTI-OUTPUT CLASSIFIER (lane mf-tail5): its codes per output, each
    # output's class count in `class_counts` (`classes` is 0).
    var multi_cls = y_cols > 1 and y_dtype == MEMBER_I32 and len(plan.class_counts) == y_cols
    var responding = plan.respond >= 0
    # y IN A HAND-OFF SLOT (lane w1090e; `plan.y` THE FOLD X WORD, below 0; core/member_abi.mojo MEMBER_DEVICE_Y_FIT): the
    # search's y was lent from a device slot beside its X, and no row of it is read on the host. The int cv's folds are
    # written from the codes where they lie (`_int_folds`: the glue's fold writer copies the slot on the device); each
    # fold's train rows' targets are gathered there once, for every candidate (`_fold_targets_there`), a classifier's
    # classes counted there and the codes of a fold that lacks one written there (and, lane w1090i, those of a fit that
    # reads the label -1 as no label, or is of a frozen classifier that never saw a class of y: `kept`); each scored
    # side's targets are gathered there once and every scorer's program reads that slot (the route's kept inputs, as an
    # answer left on the device is read). The
    # caller hands one only to a search it can run so (ensemble/ensemble_member.mojo `_search_y_stays`): one column,
    # candidates that read y in a slot, scored on the device that holds it. `plan.fit_y`, where the fits read other codes
    # (`semi`), is a slot's word too, or 0 (made here, where the refit reads it). One compare for a host y.
    var y_there = plan.y < 0
    # (lane w1177: or several columns, a column an output, of targets or of each output's own codes)
    if y_there and (plan.x >= 0 or (plan.semi and len(plan.kept) == 0) or plan.given != 0 or plan.fit_y > 0
                    or (y_cols != 1 and (plan.semi or len(plan.kept) > 0 or len(plan.told) > 0))):
        raise Error("mojolearn: internal error (please report it): a search handed y in a hand-off slot reads its codes or targets as they are beside an X in a slot")
    # THE RESPONSES THAT STAY ON THE DEVICE (lane w1177; model_selection/msel_response_there.mojo): per fold the unit's answer
    # in a slot, all of them in the rows' order at the end, for a caller that lent X there
    var placing = responding and plan.respond_dtype < 0
    if placing and (m != 1 or plan.pin != 0):
        raise Error("mojolearn: internal error (please report it): the responses that stay on the device are one candidate's, whose sides are gathered rows")
    var parts_there = List[MemberLeft]()
    var counts_there: List[Int] = [k]  # each output's class count (`response_places`)
    var width_there = plan.respond_width
    var codes = plan.scorers.copy()
    if responding:
        # THE CV TOOLS' `respond` (module note): no scorer; one placeholder
        # table of zeros keeps the tables' shape.
        # A multi-output target (lane mf-msel5b): a regressor's predict, one
        # column per output.
        # A multi-output classifier's predict_proba (lane mf-tail5): one
        # result block per output (`respond_width` = minus the outputs,
        # `respond_dst` the address of their addresses; module note).
        # lane mf-rows8b: predict_log_proba too (its log per output block)
        # A ClassifierChain's predict_proba and decision_function are one array, a column an output: one result
        # buffer of that width, placed as any other response
        var joint = (multi_cls and plan.respond_width == y_cols
                     and (plan.respond == MEMBER_OP_PREDICT_PROBA or plan.respond == MEMBER_OP_DECISION))
        var listed = multi_cls and plan.respond == MEMBER_OP_PREDICT_PROBA and not joint
        if len(codes) != 0 or (y_cols > 1 and (classifier or (plan.respond != MEMBER_OP_PREDICT and not listed
                                                              and not joint))):
            raise Error("mojolearn: internal error (please report it): a search that answers its units' responses takes no scorer and one output")
        if listed and plan.respond_width != -y_cols:
            raise Error("mojolearn: internal error (please report it): a multi-output predict_proba needs one result block per output")
        if plan.respond_dst == 0 or (plan.respond_width < 1 and not listed):
            raise Error("mojolearn: internal error (please report it): a search that answers its units' responses needs the caller's result buffer")
        if placing and multi_cls and not joint:
            counts_there = plan.class_counts.copy()
        if placing and listed:  # (every output's columns, one output's after another)
            width_there = 0
            for j in range(y_cols):  # small-loop(the outputs)
                width_there += plan.class_counts[j]
        codes.append(SEARCH_SCORE_MEMBER)
    elif len(codes) == 0:
        codes.append(plan.scoring)
    if y_cols > 1 and (classifier or not _multi_output_scorers(codes, plan, multi_cls)):
        # lane mf-score8 round b: a multi-output REGRESSOR may also be scored
        # by regression rows (their programs take the outputs). Lane
        # mf-rows8b: and by the label and clustering rows (each side raises
        # scikit-learn's multi-output words, `MselScorer.outs`); a
        # multi-output classifier by the same rows (its codes read as their
        # labels' values, `MselScorer.counts_at`). Not a probability or
        # decision row (the admission keeps those).
        raise Error("mojolearn: internal error (please report it): a search over a multi-output member folds by KFold and scores by the member")
    if m == 0:
        raise Error("ValueError: No fits were performed. Was the CV iterator empty? Were there no candidates?")
    if len(plan.masks) != m:
        raise Error("mojolearn: internal error (please report it): a search needs one capability mask per candidate")
    if y_there and not msel_glue_holds(plan.glue, plan.plans[0].route):
        # (audit w1090g: THE GLUE'S STORE IS THE CANDIDATES', said where the fold writer is about to read the slot)
        raise Error("mojolearn: internal error (please report it): a search handed y in a hand-off slot writes its folds "
                    + "with the glue of the library whose store holds that slot")
    var given = len(plan.fold_test_at)
    if (len(plan.fold_train_at) != given or len(plan.fold_train_n) != given
            or len(plan.fold_test_n) != given):
        raise Error("mojolearn: each fold of cv needs its training rows and its test rows")
    if plan.prefit != 0 and (m != 1 or given != 1 or plan.refit or plan.keep or responding):
        # THE FITTED UNIT (`MselSearchPlan.prefit`): one candidate, one given fold, nothing refitted, kept or answered
        raise Error("mojolearn: internal error (please report it): a search scoring a fitted state takes one candidate, one given fold and no refit")
    var n_splits = plan.n_splits if given == 0 else given
    if given == 0:
        _int_split_checks(n_splits, n)
    # 1. The folds: per fold its train and test rows (int32 row views). The
    # int cv's (fold f: its n - c train rows, then its c test rows), or the
    # given ones (the caller's views, checked by its UNPACK / fit).
    var fold_counts = List[Int32](length=n_splits + 1, fill=Int32(0))
    var fold_rows = List[Int32](length=max(n_splits * n if given == 0 else 1, 1), fill=Int32(0))
    var rows_at = Int(fold_rows.unsafe_ptr())
    var tr_at = List[Int](capacity=n_splits)
    var tr_n = List[Int](capacity=n_splits)
    var te_at = List[Int](capacity=n_splits)
    var te_n = List[Int](capacity=n_splits)
    var used = 0
    if given == 0:
        used = _int_folds(plan, n_splits, rows_at, fold_counts)
        for f in range(used):  # driver-loop: over the cv folds (their sides' views)
            var c = Int(fold_counts[f])
            tr_at.append(rows_at + 4 * (f * n))
            tr_n.append(n - c)
            te_at.append(rows_at + 4 * (f * n + n - c))
            te_n.append(c)
    else:
        used = given
        for f in range(given):  # driver-loop: over the given folds (their sides' views)
            tr_at.append(plan.fold_train_at[f])
            tr_n.append(plan.fold_train_n[f])
            te_at.append(plan.fold_test_at[f])
            te_n.append(plan.fold_test_n[f])
        if responding:
            _partition_check(te_at, te_n, n)
    var res = MselSearchResult()
    res.n_splits = used
    var sides = 2 if plan.return_train and not responding else 1
    if plan.indices:
        for f in range(used):  # driver-loop: over the folds (their rows, copied once for the caller)
            res.fold_train.append(msel_rows_copied(tr_at[f], tr_n[f]))
            res.fold_test.append(msel_rows_copied(te_at[f], te_n[f]))
    # The scorers (resolved once) and the member responses they read: each
    # distinct response is asked once per unit and side.
    var member_score = len(codes) == 1 and codes[0] == SCORER_MEMBER and not responding
    var rows_of = List[MselScorer]()
    var ops = List[Int]()
    # LANE mf-r9d: per distinct response, whether it is predict_log_proba (a
    # scorer's own response, `MselScorer.log`); False for every other
    var logs = List[Bool]()
    var op_of = List[Int]()
    var clusterer = False
    # LANE w3f2-cv (gate 14f1 group B): candidates that do not predict (a
    # transformer, an encoder, a decomposition) are admitted only when every
    # scorer is a stand-in for a response their class lacks
    # (bindings/member_ensemble_boundary_door.mojo `all_missing`):
    # such a row asks no response (op -1) and raises its refusal word per side
    # (scikit-learn's `_check_response_method`, inside the score's try). Every
    # candidate is the base's class, so one mask decides.
    var no_predict = len(plan.masks) > 0 and (plan.masks[0] & MEMBER_CAN_PREDICT) == 0
    if responding:
        ops.append(plan.respond)
        logs.append(False)  # the cv tools' log is placed by `_place_response` (`respond_log`)
        op_of.append(0)
    elif not member_score:
        for j in range(len(codes)):  # driver-loop: over the scorers (once per fit)
            if codes[j] == SCORER_MEMBER:
                raise Error("mojolearn: internal error (please report it): the member's own score cannot be one of several scorers")
            var row = _plan_scorer(plan, codes, j)
            # A clusterer (lane mf-cluster5: no class codes) is scored by the
            # clustering scorers only, on its predicted cluster ids.
            if not classifier and msel_scorer_cluster(row):
                clusterer = True
            elif (msel_scorer_regression(row) == classifier and not (classifier and row.lv_n == k)
                  and not (not classifier and msel_scorer_float_labels(row))
                  and not (not classifier and y_cols == 1 and msel_scorer_float_proba(row))
                  and not (multi_cls and row.op == MEMBER_OP_PREDICT_PROBA)):
                # (lane mf-r9d: a probability or decision row on a non-classifier's
                # own columns, `msel_scorer_float_proba`)
                # (lane mf-r9c: a multi-output classifier's probability row,
                # `classes` 0, reads its outputs' label value words)
                # lane mf-score8: a regression scorer on a classifier reads its
                # labels' value words (core/msel_scorer_run.mojo module note)
                raise Error("mojolearn: scoring='" + String(row.name) + "' does not score this kind of estimator: give a "
                            + "classification scorer for a classifier and a regression scorer for a regressor")
            if row.tier == 1 and row.tier_word < 0:
                # LANE mf-r9d: a scorer of the other numeric_mode tier runs on
                # that tier's route (`MselOtherTier`), resolved by the UNPACK
                if not plan.other.resolved:
                    raise Error("mojolearn: internal error (please report it): a scorer of the other numeric_mode tier needs that tier's metric route")
                if msel_scorer_cluster_entry(row) and plan.other.cluster.word == 0:
                    raise Error("mojolearn: internal error (please report it): a label-pair cluster scorer of the other numeric_mode tier needs that "
                                + "tier's cluster entry")
            elif msel_scorer_cluster_entry(row) and row.tier == 0 and plan.cluster.word == 0:
                raise Error("mojolearn: internal error (please report it): a label-pair cluster scorer needs the metrics image's cluster entry")
            if no_predict and row.refuse_word >= 0 and row.op == MEMBER_OP_PREDICT:
                op_of.append(-1)  # a refusal-only row: no response (above)
                rows_of.append(row)
                continue
            var at = -1
            for o in range(len(ops)):  # small-loop(the distinct responses, at most four)
                # LANE mf-r9d: predict_log_proba is its own response (the log of
                # predict_proba in the member's precision, taken before the
                # scorer's float32 narrowing: `_respond`)
                if ops[o] == row.op and logs[o] == row.log:
                    at = o
            if at < 0:
                at = len(ops)
                ops.append(row.op)
                logs.append(row.log)
            op_of.append(at)
            rows_of.append(row)
    # lane mf-score8 round b: a clusterer scored by clustering scorers and
    # others together (its ids read as numbers or labels, `MselScorer.ids`).
    var nsc = len(codes)
    var nops = len(ops)
    var positives = List[Int](length=max(nsc, 1), fill=-1)
    for j in range(min(nsc, len(plan.positives))):  # small-loop(the scorers' positive class codes)
        positives[j] = plan.positives[j]
    for j in range(len(rows_of)):  # small-loop(the scorers: a binary one needs its positive code)
        # SCORER_POSITIVE_ABSENT / _KIND (lane mf-cluster5): pos_label=1 is not
        # one of the labels; each side raises the door's words (msel_scorer_run).
        var marked = (positives[j] == SCORER_POSITIVE_ABSENT or positives[j] == SCORER_POSITIVE_KIND
                      or positives[j] == SCORER_POSITIVE_MIXED)
        if y_cols > 1:
            continue  # lane mf-rows8b: a multi-output side refuses before any positive label is read
        if msel_scorer_positive(rows_of[j]) and not marked and (positives[j] < 0 or positives[j] >= k):
            raise Error("mojolearn: internal error (please report it): a binary scorer needs its positive class code")
        if msel_scorer_ap(rows_of[j]) and k == 2 and not marked and (positives[j] < 0 or positives[j] >= k):
            raise Error("mojolearn: internal error (please report it): 'average_precision' of a binary member needs its positive class code")
    # A FIT WITHOUT A TARGET (lane mf-msel5b): an unsupervised base fitted
    # with y=None, scored by its own score (scikit-learn's scorer=None:
    # `estimator.score(X_test)`) or answering its responses (cross_val_predict).
    var y_free = plan.y == 0
    # (lane w3f2-cv) or by refusal-only rows alone, which read no target: a
    # scorer over a class without its response, scikit-learn's words per side
    var refusals_only = len(op_of) > 0
    for j in range(len(op_of)):  # small-loop(the scorers)
        refusals_only = refusals_only and op_of[j] < 0
    if y_free and (classifier or not (member_score or responding or refusals_only)):
        raise Error("mojolearn: this search needs y: fit without y is for an estimator that is no classifier, scored by its "
                    + "own score method (scoring=None)")
    # THE FOLDS THAT LACK A CLASS (lane mf-msel5b): per fold, the classes its
    # train rows hold when they are not all k (one pass over its train codes
    # each, across the host cores: the class-cover pass the member set made,
    # which `skip_lacking` now leaves out), and its train codes re-coded onto
    # them (the fold's fit sees only its own classes, as the estimator's own
    # fit on those rows does). A lacking fold's responses are mapped back to
    # the classes (`_place_response`, or the codes of a predict a label
    # scorer reads); a scorer reading probabilities or decisions, or the
    # member's own score, of such a fold is scored by the fold estimator's own
    # columns (lane mf-kmeans5: metrics/msel_scorer_other.mojo
    # `_fold_view_value`; a classifier's own score
    # as `ClassifierMixin.score`, the accuracy of its predict).
    var fold_held = List[List[Int32]]()
    var fold_codes = List[Int]()  # per fold the address of its re-coded codes in `fold_block`, 0 where it lacks none
    var fold_block = List[Int32]()
    var unlabelled = List[Bool]()  # per fold (and output): some train row has the code -1, asked where a candidate asks it
    var marks = plan.told_ends and len(plan.told) > 0
    var fold_y = List[HandedSlot]()  # y IN A HAND-OFF SLOT: per fold its train rows' targets, in a slot of the fold's own
    var fold_plain = List[Bool]()  # (which hold y's own codes or targets, not the fits' of `_fold_targets_there`)
    var fit_there = HandedSlot()  # (and y in the fits' codes, for the refit of a `semi` search whose caller has none)
    var any_lacking = False
    # what each unit's fit and the refit are given: every class and y, or a frozen classifier's own (`MselSearchPlan.kept`,
    # lane w941a: its count, and codes that no fit reads)
    var fit_k = k
    var fit_y = plan.y
    var unread = List[Int32]()
    var keeps = False  # lane w941: every candidate is a frozen classifier, whose fit keeps its own classes
    # lane w965: the frozen classifier is below another search (the base is itself a search): that search reads y, coded as
    # it is here, for its own folds and scores. Asked once per search RUN, of a search over a frozen classifier only
    var below = len(plan.kept) > 0 and m > 0 and not msel_keeps_classes(plan.plans[0])
    var semi = plan.semi and len(plan.kept) > 0 and plan.prefit == 0  # (`MselSearchPlan.semi`)
    var own_codes = List[Int32]()  # `semi`: y in codes of the classes `kept`, -1 for any other, which the fits read
    var score_held = List[List[Int32]]()  # `semi`: each fold's held classes as the scorers number them
    if len(plan.kept) > 0:
        fit_k = len(plan.kept)
        if semi and plan.fit_y != 0:
            fit_y = plan.fit_y
        elif semi and y_there:
            if plan.refit:  # (the folds' own are made of their gathered rows, `_fold_targets_there`)
                var to = List[Int32](length=k + 1, fill=Int32(-1))
                for c in range(fit_k):  # small-loop(the fits' classes)
                    to[1 + Int(plan.kept[c])] = Int32(c)
                var whole_y = member_word_view(plan.y, n, 1)
                fit_there.slot = member_handoff_mapped(plan.plans[0].route, whole_y, to)
                if not fit_there.given():
                    raise Error("ValueError: y codes outside [0, n_classes)")
                fit_y = fit_there.word()
        elif semi:
            own_codes = _own_codes(plan.glue, plan.y, n, plan.kept, k)
            fit_y = Int(own_codes.unsafe_ptr())
        elif not below and not _steps_read_y(plan.plans):
            unread = List[Int32](length=max(n, 1), fill=Int32(0))
            fit_y = Int(unread.unsafe_ptr())
        any_lacking = True
        for _ in range(0 if semi else used):  # small-loop(one held list per fold)
            fold_held.append(plan.kept.copy())
    if semi or (len(plan.kept) == 0 and classifier and y_cols == 1 and not y_free and plan.prefit == 0):
        # (a FITTED UNIT knows every class of its own fit: no cover pass, `MselSearchPlan.prefit`)
        keeps = m > 0 and not semi
        for c in range(m if keeps else 0):  # small-loop(the candidates, once per search RUN: the first that is none ends it)
            keeps = msel_keeps_classes(plan.plans[c])
            if not keeps:
                break
        if keeps:  # (every list empty: no fold is re-coded, and the set makes no cover pass)
            for _ in range(used):  # small-loop(one held list per fold)
                fold_held.append(List[Int32]())
                fold_codes.append(0)
        elif y_there:
            # (y IN A HAND-OFF SLOT: counted and coded where the codes lie; `fold_codes` says only that the folds were read)
            _fold_targets_there(plan, n, k, fit_k, tr_at, tr_n, fold_y, fold_plain, fold_held, unlabelled)
            for _ in range(used):  # small-loop(one word per fold)
                fold_codes.append(0)
        else:
            msel_fold_classes(fit_y, [fit_k], tr_at, tr_n, marks, fold_held, unlabelled)
            fold_codes = _fold_recoded(fit_y, n, [fit_k], tr_at, tr_n, fold_held, fold_block)
        for f in range(used):  # small-loop(the folds' lacking marks)
            if len(fold_held[f]) > 0:
                any_lacking = True
        for f in range(used if semi and not responding else 0):  # small-loop(the folds: a few words each)
            var places = List[Int32](capacity=fit_k)
            for c in range(len(fold_held[f]) if len(fold_held[f]) > 0 else fit_k):  # small-loop(the classes it holds)
                places.append(plan.kept[Int(fold_held[f][c]) if len(fold_held[f]) > 0 else c])
            score_held.append(places^)
    if y_there and len(fold_y) == 0 and plan.prefit == 0 and not multi_cls:  # (lane w1177: THE FITTED UNIT's fold fits nothing)
        # (y IN A HAND-OFF SLOT: a regressor's targets, or codes whose classes no fold is asked for: the gathers alone)
        var unasked = List[List[Int32]]()
        var unread_marks = List[Bool]()
        _fold_targets_there(plan, n, 0, 0, tr_at, tr_n, fold_y, fold_plain, unasked, unread_marks)
    # THE ROW WEIGHTS IN A HAND-OFF SLOT (lane w1090h; `plan.weights` THE FOLD X WORD, below 0; core/member_abi.mojo
    # MEMBER_DEVICE_W_FIT): a search's sample_weight lent from a device slot beside its X and y, which the door admitted
    # whole, once, where it lies (core/member_handed_y.mojo `handed_weights`). Each fold's train rows' weights are
    # gathered there once, by the one row gather, for every candidate's fit on that fold (`fold_w`), and each scored
    # side's once for every scorer (`side_wt` below); no row of them is read on the host. The caller hands one only
    # beside a y in a slot, to a search of candidates that read weights there, scored by named scorers on the device
    # (ensemble/ensemble_member.mojo `_search_w_stays`). One compare for host weights.
    var w_there = plan.weights < 0
    if w_there and (not y_there or not plan.weighs):
        raise Error("mojolearn: internal error (please report it): a search handed its sample weights in a hand-off slot reads them beside a y in one, for its fits and its scores")
    var fold_w = List[HandedSlot]()
    for f in range(used if w_there else 0):  # driver-loop: over the folds (one gather on the device each)
        fold_w.append(HandedSlot())
        fold_w[f].slot = member_slot_drawn(plan.plans[0].route, plan.weights, n, 1, tr_at[f], tr_n[f], 0, 0, False)
    # A MULTI-OUTPUT CLASSIFIER'S FOLDS THAT LACK A CLASS (lane mf-tail5): per
    # fold and output the classes its train rows hold when they are not all
    # of that output's (`mheld[f * y_cols + j]`; empty: every class), and per
    # lacking fold its codes re-coded output by output (rows x outputs at
    # `mcodes[f]`; 0: the fold lacks none), each output's fold class count the
    # length of its held list: the
    # fold's MultiOutputClassifier fits each output's estimator on that
    # output's own classes, as scikit-learn's does.
    var mheld = List[List[Int32]]()
    var mcodes = List[Int]()
    var multi_lacking = False
    if multi_cls and y_there and plan.prefit == 0:
        # (lane w1177: counted and coded where the codes lie; `mcodes` says only which folds lack a class)
        _fold_outputs_there(plan, n, tr_at, tr_n, fold_y, fold_plain, mheld, mcodes)
        for f in range(used):  # small-loop(the folds' lacking marks)
            multi_lacking = multi_lacking or mcodes[f] != 0
    elif multi_cls and not y_free and plan.prefit == 0:
        msel_fold_classes(plan.y, plan.class_counts, tr_at, tr_n, marks, mheld, unlabelled)
        mcodes = _fold_recoded(plan.y, n, plan.class_counts, tr_at, tr_n, mheld, fold_block)
        for f in range(used):  # small-loop(the folds' lacking marks)
            if mcodes[f] != 0:
                multi_lacking = True
    # WHERE THE LABEL -1 STANDS AMONG EACH FOLD'S CLASSES (`MselSearchPlan.told`): a few words a fold and output
    var fold_kepts = List[List[List[Int]]]()
    var tells = len(plan.told) > 0 and plan.prefit == 0
    if tells and (len(plan.told) != m or len(plan.told_kept) != y_cols or len(unlabelled) != used * y_cols):
        raise Error("mojolearn: internal error (please report it): a search whose candidates ask where the label -1 stands is told it for every output")
    for f in range(used if tells else 0):  # small-loop(the folds)
        var kepts = List[List[Int]]()
        for j in range(y_cols):  # small-loop(the outputs)
            var u = f * y_cols + j
            if multi_cls:
                kepts.append(meta_kept_narrow(plan.told_kept[j], mheld[u], plan.told_ends, unlabelled[u]))
            else:
                kepts.append(meta_kept_narrow(plan.told_kept[j], fold_held[u], plan.told_ends, unlabelled[u]))
        fold_kepts.append(kepts^)
    # WHICH CLASSES EACH FOLD HOLDS, for a search below this one (`MselSearchPlan.held_tells`): their places among the
    # classes its scorers were given, none for a fold that holds every one. A few words a fold, once per such RUN
    var fold_places = List[List[Int32]]()
    var says = plan.held_tells and plan.prefit == 0 and (semi or len(plan.kept) == 0)
    for f in range(len(fold_held) if says else 0):  # small-loop(the folds)
        var places = fold_held[f].copy()
        if semi:
            places = List[Int32](capacity=fit_k)
            for c in range(len(fold_held[f]) if len(fold_held[f]) > 0 else fit_k):  # small-loop(the classes it holds)
                places.append(plan.kept[Int(fold_held[f][c]) if len(fold_held[f]) > 0 else c])
        fold_places.append(places^)
    var told_mark = plan.mark
    if says and (multi_lacking or (len(plan.places) == y_cols and len(mheld) > 0)):
        # lane w983: several outputs', each with its own count (core/meta_words.mojo `meta_held_tell`: `whole` 0, the mark
        # the outputs), told to every fold once one lacks a class
        told_mark = y_cols
        for f in range(used):  # small-loop(the folds)
            var lists = List[List[Int32]](capacity=y_cols)
            for j in range(y_cols):  # small-loop(the outputs)
                lists.append(_output_places(plan, j, mheld[f * y_cols + j]))
            fold_places.append(meta_output_places(lists))
    var mheld_list = Int(mheld.unsafe_ptr()) if multi_lacking else 0
    var mlack = List[UInt8](length=max(used, 1), fill=UInt8(0))
    for f in range(len(mcodes)):  # small-loop(the folds' lacking marks, one byte each)
        if mcodes[f] != 0:
            mlack[f] = UInt8(1)
    var mlack_at = Int(mlack.unsafe_ptr())
    var dst_counts = plan.class_counts.copy()
    var below_codes = List[Int32]()  # y in the codes of `own_codes` where the scores alone read them (never `semi`)
    var score_y = plan.y  # what the members' own scores and the named scorers read as y
    # (lane w971a: a self-training or a threshold classifier over it reads y so too, and scores as any classifier does)
    var score_k = 0  # of how many classes `score_y` is, said to a member that scores by its own scorer (0: its fit's)
    if plan.scored_below and member_score and (semi or (any_lacking and len(plan.kept) == 0)):
        # audit w974a: scikit-learn's outer scoring=None calls the `score` of the search below, whose scorer reads y's labels
        # whichever of them its fold held: it is asked over the classes of this search, which are its scorers'
        score_k = k
    elif (below and not semi and member_score and plan.plans[0].family == MEMBER_FAMILY_ENSEMBLE
            and Int(plan.plans[0].params[0]) == META_SEARCH_CLASSIFIER):
        # lane w965: a search below scores by its own scorer (scikit-learn: the outer scoring=None calls its `score`), as a
        # fitted one does: over y in its classifier's own codes, a label that classifier never saw -1
        if k != fit_k:
            below_codes = _own_codes(plan.glue, plan.y, n, plan.kept, k)
            score_y = Int(below_codes.unsafe_ptr())
    elif any_lacking and member_score:
        # A CLASSIFIER'S OWN SCORE on folds that lack a class (lane
        # mf-kmeans5): scikit-learn's `ClassifierMixin.score`,
        # `accuracy_score(y, fold_estimator.predict(X))`. A fold member knows
        # only its own classes, so every unit is scored as that: its predict
        # (fold codes mapped back to the classes, the label scorers' path
        # below) through the accuracy program, which the UNPACK resolves for
        # a classifier search scored by its members.
        member_score = False
        codes[0] = SCORER_ACCURACY
        var accuracy = msel_scorer_row(SCORER_ACCURACY)
        rows_of.append(accuracy)
        ops.append(accuracy.op)
        logs.append(False)
        op_of.append(0)
        nops = len(ops)
    var own_there_score = False  # (y IN A HAND-OFF SLOT: a regressor's own score, by the class's own R^2 row)
    var own_share = False
    if y_there and member_score:
        # y IN A HAND-OFF SLOT: a member's own SCORE reads y at a host address. A classifier's is the accuracy of its
        # predict (`ClassifierMixin.score`: one binary64 fraction, the row a fold that lacks a class is scored by above),
        # so its units are scored by that row, over the side's codes where they lie. A regressor's is the R^2 of its
        # predict (`RegressorMixin.score`), the library's one float64 body, which reads predictions left on the device
        # beside the targets in their slot (`own_r2` below, metrics/msel_scorer_run.mojo `_own_score_value`; audit
        # w1090g: it was refused here, and such a search brought y home). The caller hands no other search scored by its
        # members a y in a slot (ensemble/ensemble_member.mojo `_search_y_stays`).
        if plan.weighs:
            raise Error("mojolearn: internal error (please report it): a search scored by its members' own score with row weights read y in a hand-off slot")
        # (lane w1177: a classifier's of several outputs is the share of the rows whose every output is right, `own_share`)
        member_score = False
        own_share = multi_cls
        codes[0] = SCORER_ACCURACY if classifier or multi_cls else msel_scorer_code(String("r2"), False)
        var own_there = msel_scorer_row(codes[0])
        own_there_score = not classifier and not multi_cls
        rows_of.append(own_there)
        ops.append(own_there.op)
        logs.append(False)
        op_of.append(0)
        nops = len(ops)
    # THE ROW WEIGHTS IN THE SCORES (`MselSearchPlan.weighs`, lane w1001): a member that scores its own SCORE with weights
    # is handed its side's; one whose SCORE reads none is scored by its class's own accuracy or R^2 over its predictions
    var own_score = plan.other.own_score or own_there_score
    var weighed = False
    var by_outputs = _OUTPUTS_OWN
    if plan.weighs and member_score:
        var form = _weighed_form(plan, multi_cls)
        weighed = form == _WEIGHED_OWN
        if form == _WEIGHED_OUTPUTS:
            by_outputs = _outputs_form(plan)
        if form == _WEIGHED_ACCURACY or form == _WEIGHED_R2:
            member_score = False
            codes[0] = SCORER_ACCURACY if form == _WEIGHED_ACCURACY else msel_scorer_code(String("r2"), False)
            var own_row = msel_scorer_row(codes[0])
            own_score = True
            rows_of.append(own_row)
            ops.append(own_row.op)
            logs.append(False)
            op_of.append(0)
            nops = len(ops)
        elif form == _WEIGHED_NONE:
            var unweighted = List[Float64]()
            member_notice_add(unweighted, MEMBER_NOTICE_SCORE_UNWEIGHTED)
            res.notices.append(unweighted^)
    for j in range(len(rows_of) if plan.weighs else 0):  # small-loop(the scorers of a weighted search)
        if not msel_scorer_weighted(rows_of[j]):
            var unweighted = List[Float64]()
            member_notice_add(unweighted, MEMBER_NOTICE_SCORE_UNWEIGHTED)
            res.notices.append(unweighted^)
    var held_addr = List[Int](length=max(used, 1), fill=0)
    var held_count = List[Int](length=max(used, 1), fill=0)
    # (cross_val_predict places a frozen classifier's own answer: its classes are the ones the caller reads it by)
    # (a self-training's answer too, by the classes its own fold holds)
    for f in range(0 if responding and len(plan.kept) > 0 and not semi else len(fold_held)):  # small-loop(the folds' held class views)
        if len(score_held) > 0:
            held_addr[f] = Int(score_held[f].unsafe_ptr())
            held_count[f] = len(score_held[f])
        elif len(fold_held[f]) > 0:
            held_addr[f] = Int(fold_held[f].unsafe_ptr())
            held_count[f] = len(fold_held[f])
    var held_addr_at = Int(held_addr.unsafe_ptr())
    var held_count_at = Int(held_count.unsafe_ptr())
    # THE RESIDENT ROUTE (module note): per candidate where its sides' rows
    # are; the X blocks are gathered only for a candidate that reads none.
    var rows_route = msel_search_rows(plan)
    var any_gathered = False
    var any_pairwise = False
    for c in range(m):  # driver-loop: over the candidates (their route words)
        if (plan.masks[c] & SEARCH_PAIRWISE) != 0 and plan.prefit == 0:  # (a fitted one is scored on the X it is handed)
            any_pairwise = True
        elif rows_route[c] == SEARCH_ROWS_GATHERED:
            any_gathered = True
    if plan.form != 0 and search_forms(plan.masks) != plan.form:
        raise Error("mojolearn: internal error (please report it): a search was handed an X in a form that a candidate does not read")
    if any_pairwise and d != n:
        # `_safe_split`'s refusal of an X that is no matrix of the samples against themselves
        raise Error("ValueError: X should be a square kernel matrix")
    _params_check(plan)
    var rows_route_at = Int(rows_route.unsafe_ptr())
    # Each candidate's response element types, asked once.
    var out_dtypes = List[Int](length=max(m * nops, 1), fill=MEMBER_I32)
    # LANE mf-r9d (door :3960): a NON-classifier's probability or decision
    # response is its own columns (a mixture model's components; scikit-learn
    # hands the raw answer to the metric), asked once per candidate before
    # any fit (core/member_abi.mojo `member_outputs`); 0: the classes' width
    var out_widths = List[Int](length=max(m * nops, 1), fill=0)
    for c in range(m):  # driver-loop: over the candidates (one OUTPUTS question per response)
        for o in range(nops):  # small-loop(the distinct responses)
            # lane w3f5-c: the cv tools' response too (cross_val_predict of a
            # mixture's predict_proba): the UNPACK sized the caller's result
            # by the same `member_outputs` (providers/python/
            # member_ensemble_boundary_door.mojo, LANE mf-rows8b row :3876), so
            # each side's buffer is the member's own columns, never the
            # classes' width (dcd54c92bb kept the responding path at max(k, 1)
            # and `_respond` refused the mixture's n_components columns).
            if not classifier and ops[o] != MEMBER_OP_PREDICT:
                out_widths[c * nops + o] = max(member_outputs(plan.plans[c], ops[o], d, 1), 1)
            var probe = plan.plans[c].copy()
            probe.classes = k
            var labels_out = ops[o] == MEMBER_OP_PREDICT and (classifier or clusterer)
            var unsaid = MEMBER_I32 if labels_out else MEMBER_F32
            var dtype = member_output_dtype(probe, ops[o], d, 1, unsaid)
            if responding and ops[o] == MEMBER_OP_PREDICT and not classifier:
                # cross_val_predict of a non-classifier (lane mf-msel5b): float
                # values, or a clusterer's integer ids, as the member writes them
                if dtype != MEMBER_I32 and dtype != MEMBER_I64 and dtype != MEMBER_F32 and dtype != MEMBER_F64:
                    raise Error("mojolearn: internal error (please report it): a cv tool response of an element type the result cannot hold")
            elif labels_out:
                # lane mf-rows8b (row :3899): a non-classifier's float predict
                # under a clustering scorer is kept as floats: each distinct
                # number is a cluster (metrics/msel_scorer_run.mojo `_cluster_value`)
                var float_ids = not classifier and (dtype == MEMBER_F32 or dtype == MEMBER_F64)
                if dtype != MEMBER_I32 and dtype != MEMBER_I64 and not float_ids:
                    raise Error("mojolearn: this scorer compares class labels, and the estimator's predict does not answer class labels")
            elif ops[o] == MEMBER_OP_PREDICT and not classifier and (dtype == MEMBER_I32 or dtype == MEMBER_I64):
                pass  # lane mf-score8 round b: a non-classifier's integer ids (narrowed to int32)
            elif dtype != MEMBER_F32 and dtype != MEMBER_F64:
                raise Error("mojolearn: internal error (please report it): a search scorer needs float32 or float64 member outputs")
            out_dtypes[c * nops + o] = dtype
    var out_dtypes_at = Int(out_dtypes.unsafe_ptr())
    var ops_at = Int(ops.unsafe_ptr())
    # LANE mf-r9d: one byte per distinct response, 1 = predict_log_proba
    var log_bytes = List[UInt8](length=max(nops, 1), fill=UInt8(0))
    for o in range(min(nops, len(logs))):  # small-loop(the distinct responses)
        if logs[o]:
            log_bytes[o] = UInt8(1)
    var logs_at = Int(log_bytes.unsafe_ptr())
    # Per (fold, side): its row numbers, its count and its gathered X and y.
    var side_rows = List[Int](length=used * sides, fill=0)
    var side_count = List[Int](length=used * sides, fill=0)
    var side_x = List[List[Float32]](capacity=used * sides)
    var side_y = List[List[Int32]](capacity=used * sides)
    for f in range(used):  # driver-loop: over the cv folds (their sides' rows)
        side_rows[f * sides] = te_at[f]
        side_count[f * sides] = te_n[f]
        if sides == 2:
            side_rows[f * sides + 1] = tr_at[f]
            side_count[f * sides + 1] = tr_n[f]
    # WHO REFUSES A NON-FINITE FOLD (lane gs-fix-3; `MselSearchPlan.x_refusal`):
    # per fold, 1 when its test rows ([2 f]) or its train rows ([2 f + 1])
    # hold a NaN or an infinity. Scanned only for an X the caller found
    # non-finite, one task per fold side across the cores. Before, the
    # caller's whole-X verdict failed EVERY fit (bindings/
    # msel_member_units_door.mojo), the folds without such a row too.
    var x_unproven = plan.x_refusal.byte_length() > 0
    var side_bad = List[UInt8](length=max(used * 2, 1), fill=UInt8(0))
    var refusal_words: List[String] = [plan.x_refusal.copy()]
    var side_bad_at = Int(side_bad.unsafe_ptr()) if x_unproven else 0
    var refusal_at = Int(refusal_words.unsafe_ptr())
    var cand_masks_at = Int(plan.masks.unsafe_ptr())
    if x_unproven and plan.x >= 0:  # (an X in a hand-off slot: tested below, where its sides are gathered)
        var scan_tr_at = Int(tr_at.unsafe_ptr())
        var scan_tr_n = Int(tr_n.unsafe_ptr())
        var scan_te_at = Int(te_at.unsafe_ptr())
        var scan_te_n = Int(te_n.unsafe_ptr())
        var scan_x = plan.x

        def _scan(t: Int) {imm scan_tr_at, imm scan_tr_n, imm scan_te_at, imm scan_te_n, imm scan_x, imm d,
                           imm side_bad_at}:
            var f = t // 2
            var train = t % 2 == 1
            var rows = _IntP(unsafe_from_address=scan_tr_at if train else scan_te_at)[unsafe_offset=f]
            var count = _IntP(unsafe_from_address=scan_tr_n if train else scan_te_n)[unsafe_offset=f]
            if not _rows_all_finite(scan_x, rows, count, d):
                _U8P(unsafe_from_address=side_bad_at)[unsafe_offset=t] = UInt8(1)

        host_parallelize(_scan, used * 2, 2 * used * n * d)  # the two sides of a fold hold n rows of d words
        _ = len(tr_at)  # read through their addresses by the tasks above
        _ = len(tr_n)
        _ = len(te_at)
        _ = len(te_n)
    # THE CV TOOLS (module note): a given fold's test side holding the same
    # rows as an earlier one's reads that side's blocks (alias_of: -1, its own).
    var alias_of = List[Int](length=max(used * sides, 1), fill=-1)
    if given > 0:
        for f in range(1, used):  # driver-loop: over the given folds (their test sides, once per fit)
            for g in range(f):  # driver-loop: over the earlier folds (the first with the same test rows)
                if te_n[g] == te_n[f] and alias_of[g * sides] < 0 and _same_rows(te_at[g], te_at[f], te_n[f]):
                    alias_of[f * sides] = g * sides
                    break
    # A SIDE THAT IS ONE RUN OF ROWS (lane mf-msel5b; the MSEL_CV_SLICE_BIT
    # route's row-range views, moved into this RUN for every fold source): a
    # view of X and of the target at its first row, gathered nowhere.
    var side_start = List[Int](length=max(used * sides, 1), fill=-1)
    var side_start_at = Int(side_start.unsafe_ptr())
    var side_rows_at0 = Int(side_rows.unsafe_ptr())
    var side_count_at0 = Int(side_count.unsafe_ptr())

    def _starts(s: Int) {imm side_rows_at0, imm side_count_at0, imm side_start_at}:
        _IntP(unsafe_from_address=side_start_at)[unsafe_offset=s] = _run_start(_IntP(unsafe_from_address=side_rows_at0)[unsafe_offset=s],
                                                                 _IntP(unsafe_from_address=side_count_at0)[unsafe_offset=s])

    host_parallelize(_starts, used * sides, 2 * used * n)  # at most n row numbers a fold
    # THE SIDES' HOST TARGET BLOCKS (lane vdf-scope-run): read only by a
    # GATHERED candidate's member calls (`_side_set` with `index` 0) and by
    # the named scorers' truth (`seam_msel_scorer_value`). A row-indexed or resident
    # candidate reads the whole target by its side's rows (`base_y`), and
    # neither the member's own score nor a cv tool's response reads a block:
    # with every candidate on the device rows and no named scorer, no side's
    # target is gathered on the host. The host column and a CPU-only install
    # have no scope, so every candidate is GATHERED there (unchanged).
    # (y IN A HAND-OFF SLOT: no side's target has host words; `side_truth` below)
    var y_host = not y_free and not y_there and (any_gathered or any_pairwise or not (member_score or responding))
    # X IN A HAND-OFF SLOT (lane w1073; `plan.x` THE FOLD X WORD, below 0): a slot has no view at a row, so a side is the
    # slot whole, or its rows gathered on the device once, into a slot every candidate is scored on. The caller hands
    # one only over candidates that read a slot (ensemble/ensemble_member.mojo `_search_slot_bit`)
    var x_there = plan.x < 0
    var side_slots = List[HandedSlot]()
    var side_laid = List[LaidSide]()  # (`MselSearchPlan.form`: each side's block, none where another side's or X itself serves)
    var train_laid = List[LaidSide]()  # (and each fold's train rows, which every candidate's fit reads)
    for s in range(used * sides):  # driver-loop: over the fold sides (their blocks, allocated once)
        var own = alias_of[s] < 0 and side_start[s] < 0
        var held = side_count[s] * d if any_gathered and own and not x_there and plan.form == 0 else 1
        side_x.append(List[Float32](length=max(held, 1), fill=0.0))
        side_y.append(List[Int32](length=max(side_count[s] * y_cols if own and y_host else 1, 1),
                                  fill=Int32(0)))
    var columns = List[Int32](length=max(d, 1), fill=Int32(0))
    for j in range(d):  # small-loop(the column numbers 0 .. d-1 of a side's gather, once per fit)
        columns[j] = Int32(j)
    for s in range(used * sides if x_there else 0):  # driver-loop: over the fold sides (one gather on the device each)
        side_slots.append(HandedSlot())
        if alias_of[s] < 0 and side_count[s] > 0 and not (side_start[s] == 0 and side_count[s] == n):
            side_slots[s].slot = member_slot_drawn(plan.plans[0].route, plan.x, n, d, side_rows[s], side_count[s], 0, 0,
                                                   False)
    for t in range(used * 2 if x_unproven and x_there else 0):  # driver-loop: over the folds' sides (once per fit of an X that holds a NaN)
        # (lane w1143) X IN A HAND-OFF SLOT: each side's rows tested there, one word home a side: the rows gathered above for
        # the scores, and a fold's train rows gathered here where no score reads them
        var f = t // 2
        var train = t % 2 == 1
        if (tr_n[f] if train else te_n[f]) < 1:
            continue
        if not train and alias_of[f * sides] >= 0:
            side_bad[t] = side_bad[2 * (alias_of[f * sides] // sides)]  # (the same rows as an earlier fold's, tested then)
        elif train and sides < 2:
            var rows = HandedSlot()
            rows.slot = member_slot_drawn(plan.plans[0].route, plan.x, n, d, tr_at[f], tr_n[f], 0, 0, False)
            if not member_handoff_finite(plan.plans[0].route, rows.slot.view()):
                side_bad[t] = UInt8(1)
            _ = rows.given()  # read by the test above
        elif (not side_slots[f * sides + t % 2].given()  # (every row, of an X the caller found non-finite)
                or not member_handoff_finite(plan.plans[0].route, side_slots[f * sides + t % 2].slot.view())):
            side_bad[t] = UInt8(1)
    # y IN A HAND-OFF SLOT: each scored side's targets, gathered on the device once into a slot of the side's own, which
    # every candidate's every scorer reads. A side of every row reads y's own slot, and a train side reads the slot its
    # fold's fits read where that holds y's own codes (`fold_y`: the same rows in the same order), so neither is gathered
    # again. A cv tool's responses read no target.
    var truth_there = y_there and not responding
    var side_truth = List[HandedSlot]()
    var side_home = List[List[Float32]]()  # (a side's targets brought home for a score that reads host words: `own_r2`)
    for s in range(used * sides if truth_there else 0):  # driver-loop: over the fold sides (at most one gather each)
        side_truth.append(HandedSlot())
        side_home.append(List[Float32]())
        var f = s // sides
        var whole = side_start[s] == 0 and side_count[s] == n
        var fits = s % sides == 1 and f < len(fold_y) and fold_plain[f]
        if alias_of[s] < 0 and side_count[s] > 0 and not whole and not fits:
            side_truth[s].slot = member_slot_drawn(plan.plans[0].route, plan.y, n, y_cols, side_rows[s], side_count[s], 0, 0,
                                                   False)
    # A SPARSE X ON THE DEVICE (audit w1095a): put there once, for candidates that read it there at a fit and at a prediction
    var whole_there = List[CsrSlots]()
    var laid_x = plan.x  # the block a whole-X fit or score reads
    if plan.form == FORM_CSR and not csr_in_slots(plan.x) and _laid_there(plan):
        try:
            var put = CsrSlots(plan.plans[0].route)
            put.put(plan.x, n)
            whole_there.append(put^)
            laid_x = whole_there[0].address()
        except:
            pass  # (no room there: each fit uploads its own rows, as a search over host readers does)
    var from_there = laid_x if len(whole_there) > 0 else 0
    for s in range(used * sides if plan.form != 0 else 0):  # driver-loop: over the fold sides (one gather each, parallel inside)
        side_laid.append(LaidSide())
        if alias_of[s] < 0 and not (side_start[s] == 0 and side_count[s] == n):
            side_laid[s].take(plan.form, plan.plans[0].route, plan.x, from_there, n, side_rows[s], side_count[s])
    for f in range(used if plan.form != 0 and plan.prefit == 0 else 0):  # driver-loop: over the folds (the same, their train rows)
        train_laid.append(LaidSide())
        if sides == 2 and side_laid[f * sides + 1].block != 0:
            train_laid[f].block = side_laid[f * sides + 1].block  # (a search that scores its train rows has them)
        else:
            train_laid[f].take(plan.form, plan.plans[0].route, plan.x, from_there, n, tr_at[f], tr_n[f])
    if any_gathered and not x_there and plan.form == 0:
        for s in range(used * sides):  # driver-loop: over the fold sides (one glue gather of X each, parallel inside)
            if alias_of[s] >= 0 or side_start[s] >= 0:
                continue
            gather_view_f32(plan.glue, plan.x, n, d, side_rows[s], side_count[s], Span(columns), d, side_x[s])
    # A PRECOMPUTED MATRIX (SEARCH_PAIRWISE, lane w1001): each side's rows at the columns of its fold's train rows,
    # a block of its own whatever rows another side reads. Nothing for a search of no such candidate
    # (the sides' tasks read the blocks and `tr_n` as the lists they are)
    var pair_x = List[List[Float32]](capacity=used * sides if any_pairwise else 0)
    for s in range(used * sides if any_pairwise else 0):  # driver-loop: over the fold sides (one glue gather each)
        var f = s // sides
        pair_x.append(List[Float32](length=max(side_count[s] * tr_n[f], 1), fill=0.0))
        if side_count[s] > 0 and tr_n[f] > 0:
            gather_view_f32(plan.glue, plan.x, n, d, side_rows[s], side_count[s], tr_at[f], tr_n[f], pair_x[s])
    # each side's row weights for its scores, and each fold's train rows for the weights of a Pipeline's steps (lane w1001):
    # nothing for a search given neither
    var side_w = List[List[Float32]](capacity=used * sides if plan.weighs else 0)
    var first_column: List[Int32] = [Int32(0)]  # (the weights are one column)
    # THE ROW WEIGHTS IN A HAND-OFF SLOT: each side's weights in a slot, named by `w_word[s]` (0: host weights, read at
    # `side_w[s]`). A side of every row reads the weights' own slot, and a train side the slot its fold's fits read
    # (`fold_w`: the same rows in the same order), so neither is gathered again; a side of the same rows as an earlier one
    # reads that one's. `side_w[s]` is then empty, and a score that reads host words brings the side's home into
    # `side_w_home[s]` (`own_r2`)
    var side_wt = List[HandedSlot]()
    var side_w_home = List[List[Float32]]()
    var w_word = List[Int](length=max(used * sides, 1), fill=0)
    for s in range(used * sides if plan.weighs else 0):  # driver-loop: over the fold sides (one gather each)
        if w_there:
            side_w.append(List[Float32]())
            side_wt.append(HandedSlot())
            side_w_home.append(List[Float32]())
            var whole_w = side_start[s] == 0 and side_count[s] == n
            if alias_of[s] >= 0:
                w_word[s] = w_word[alias_of[s]]  # (an earlier side: its word is set)
            elif whole_w:
                w_word[s] = plan.weights
            elif s % sides == 1:
                w_word[s] = fold_w[s // sides].word()
            elif side_count[s] > 0:
                side_wt[s].slot = member_slot_drawn(plan.plans[0].route, plan.weights, n, 1, side_rows[s], side_count[s],
                                                    0, 0, False)
                w_word[s] = side_wt[s].word()
            continue
        side_w.append(List[Float32](length=max(side_count[s], 1), fill=0.0))
        if side_count[s] > 0:
            gather_view_f32(plan.glue, plan.weights, n, 1, side_rows[s], side_count[s], Span(first_column), 1, side_w[s])
    var stepped = plan.step_weights.count() > 0
    # ... and what every fit of the searched estimator is handed beside them (`MselSearchPlan.arrays`, `views`): each fold's
    # words and cuts made once, whatever the candidates, a host task a fold
    var handing = len(plan.arrays) > 0 or plan.views.given or plan.step_weights.views_apart()
    var fold_told = List[List[Float64]](capacity=used if stepped else 0)
    # (lane w1086a2) each fold's train rows' weights of the candidates' steps, float32, gathered once a fold and named by
    # that fold's words (core/meta_words.mojo THE WEIGHTS GO BY VIEW): kept here until every fold's fits have returned.
    # Before: the words held them, one float64 a row, copied into every candidate's plan and read back by each fit
    var fold_cut = List[List[List[Float32]]](capacity=used if stepped else 0)
    # (the same for the group ids of searches below and, the merge with lane w1087, for the fold's cut of each array of one
    # value a row that a candidate's step declares: `MetaStepWeights.words_cut`)
    var fold_ids = List[List[List[Float64]]](capacity=used if stepped else 0)
    var fold_handed = List[FoldHanded](capacity=used if handing else 0)
    for _ in range(used):  # small-loop(the folds: an empty record each for a fit given such keywords)
        if stepped:
            fold_told.append(List[Float64]())
            fold_cut.append(List[List[Float32]]())
            fold_ids.append(List[List[Float64]]())
        if handing:
            fold_handed.append(FoldHanded())
    var fold_told_at = Int(fold_told.unsafe_ptr())
    var fold_cut_at = Int(fold_cut.unsafe_ptr())
    var fold_ids_at = Int(fold_ids.unsafe_ptr())
    var fold_handed_at = Int(fold_handed.unsafe_ptr())

    # (audit w1087a: a fold's held-out codes are renumbered where its fits' y is, `fold_codes`. Over a frozen classifier
    # `fold_held` are that classifier's classes, for the scores, and the fits read y as it is: held-out codes of y's classes
    # were read as places among the frozen one's)
    def _tell(f: Int) {imm plan, imm tr_at, imm tr_n, imm fold_held, imm fold_codes, imm stepped, imm handing, imm n,
                       imm fold_told_at, imm fold_cut_at, imm fold_ids_at, imm fold_handed_at}:
        var rows = msel_rows_copied(tr_at[f], tr_n[f])
        var told = List[Float64]()
        if stepped:
            # (the merge of lanes w1086a2 and w1087: the fold's words name its cuts, lane w1086a2's, and the sets of held-out
            # rows among them are then cut to the fold below, lane w1087's `fill_below`, before any candidate copies them)
            var cut = plan.step_weights.weights_cut(rows)
            var ids = plan.step_weights.words_cut(rows, n)
            told = meta_steps_words_fold(plan.step_weights, rows, n, cut, ids)
            # (the columns' words do not move with the lists that hold them)
            MutPointer[List[List[Float32]], MutUntrackedOrigin](unsafe_from_address=fold_cut_at)[unsafe_offset=f] = cut^
            MutPointer[List[List[Float64]], MutUntrackedOrigin](unsafe_from_address=fold_ids_at)[unsafe_offset=f] = ids^
        if handing:
            var held = List[Int32]()
            if f < len(fold_codes):
                held = fold_held[f].copy()
            ref handed = MutPointer[FoldHanded, MutUntrackedOrigin](unsafe_from_address=fold_handed_at)[unsafe_offset=f]
            handed.fill(plan.views, plan.arrays, rows, n, held)
            var wide = meta_steps_wide(told)
            handed.fill_below(told, wide, rows, n, held)
        if stepped:
            MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=fold_told_at)[unsafe_offset=f] = told^

    if stepped or handing:
        host_parallelize(_tell, used, 8 * used * n)  # (a few words a row of each fold)
    var side_rows_at = Int(side_rows.unsafe_ptr())
    var side_count_at = Int(side_count.unsafe_ptr())
    var y_src = score_y
    # Per side: where its X block and its target block are (its own, an
    # earlier side's with the same rows, or a view at its first row).
    var x_at = List[Int](length=max(used * sides, 1), fill=0)
    var y_dst = List[Int](length=max(used * sides, 1), fill=0)
    for s in range(used * sides):  # driver-loop: over the fold sides (their block addresses)
        var a = alias_of[s] if alias_of[s] >= 0 else s
        if side_start[a] >= 0:
            x_at[s] = plan.x + 4 * side_start[a] * d
            y_dst[s] = 0 if y_free else score_y + 4 * side_start[a] * y_cols
        else:
            x_at[s] = Int(side_x[a].unsafe_ptr())
            y_dst[s] = 0 if y_free else Int(side_y[a].unsafe_ptr())
        if x_there:
            x_at[s] = side_slots[a].word() if side_slots[a].given() else plan.x
        elif plan.form != 0:
            x_at[s] = side_laid[a].block if side_laid[a].block != 0 else laid_x
        if y_there:
            # y IN A HAND-OFF SLOT: the word of the slot that holds the side's targets (`side_truth`)
            y_dst[s] = 0
            if truth_there and side_truth[a].given():
                y_dst[s] = side_truth[a].word()
            elif truth_there and a % sides == 1 and not (side_start[a] == 0 and side_count[a] == n):
                y_dst[s] = fold_y[a // sides].word()
            elif truth_there:
                y_dst[s] = plan.y
    var y_own = List[Int](length=max(used * sides, 1), fill=0)
    for s in range(used * sides):  # driver-loop: over the fold sides (1: the side gathers its own target block)
        y_own[s] = 1 if alias_of[s] < 0 and side_start[s] < 0 and y_host else 0
    var y_own_at = Int(y_own.unsafe_ptr())
    var y_dst_at = Int(y_dst.unsafe_ptr())

    def _gather_y(s: Int) {imm side_rows_at, imm side_count_at, imm y_src, imm y_dst_at, imm y_cols, imm y_own_at}:
        if _IntP(unsafe_from_address=y_own_at)[unsafe_offset=s] == 0:
            return
        var rows = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=side_rows_at)[unsafe_offset=s]
        var count = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=side_count_at)[unsafe_offset=s]
        var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=y_dst_at)[unsafe_offset=s]
        _gather_words(y_src, rows, count, y_cols, dst)

    host_parallelize(_gather_y, used * sides, 2 * used * n * y_cols)  # at most n rows of y_cols words a fold
    # what each side's y holds, its numbers as labels or a classifier's classes (of several outputs, their classes one output
    # after another): listed once a side, at the first score that asks (`MselScorer.truth_at`), whatever the candidates and
    # the scorers
    var side_truths = List[SideLabels]()
    if not member_score and not responding:
        for _ in range(used * sides):  # small-loop(the fold sides: one empty record each)
            side_truths.append(SideLabels())
    # whether a score of the side has tested its weights (`MselScorer.w_read`): the same words for every candidate
    var side_w_read = List[Bool](length=max(used * sides, 1), fill=False)
    # 2-4. The units, wave by wave.
    var units = m * used
    if len(plan.seeded) > 0 and (used != plan.seeded_folds or plan.seeded_from + units > len(plan.seeded)):
        # THE SEED OF EVERY FIT: the admission drew one per (candidate, fold) of the folds its cv answers; a RUN over
        # other folds would fit with seeds of other fits
        raise Error("mojolearn: internal error (please report it): a search given a RandomStream drew seeds for " + String(plan.seeded_folds)
                    + " folds and " + String(len(plan.seeded) - plan.seeded_from) + " fits, and runs " + String(used)
                    + " folds of " + String(m) + " candidates")
    var test = List[Float64](length=max(units * nsc, 1), fill=0.0)
    var train = List[Float64](length=max(units * nsc, 1), fill=0.0)
    res.fit_seconds = List[Float64](length=units, fill=0.0)
    res.score_seconds = List[Float64](length=units, fill=0.0)
    if plan.keep:
        res.unit_states = List[Int](length=units, fill=0)
    var dst = plan.respond_dst
    var dst_width = plan.respond_width
    var dst_dtype = plan.respond_dtype
    var log_words = plan.respond_log
    var wave = max(native_unit_cores(), 1)
    if plan.cap > 0:
        wave = min(wave, plan.cap)
    if units > wave and plan.prefit == 0 and _serves_members(plan.plans[0]):
        # MEMBERS FITTED TOGETHER (lane w1437; core/abi/abi_members.mojo): what the candidates of a fold share is made once a
        # request, and a wave is one request, so the wave is the whole search but for what its units hold at once: the
        # responses of their sides and their coefficients. Whole folds' rounds, so that every candidate's folds stand together.
        # n_jobs bounds host workers, and one worker fits a GPU's members. The units are independent: no bit depends on the wave
        var each = 8 * (n * sides * max(nops, 1) * max(k, y_cols, 1) + 2 * d * max(k, y_cols, 1))
        var held = min(units, _WAVE_BYTES // max(each, 1))
        wave = max(wave, held - held % used if held >= used else held)
    # THE CLASS'S OWN R^2 (lane w978; round r51, native parity_a search row 3: "RandomForestRegressor: scoring=None
    # split 0 candidate 0 is 0.8101170659065247, its own score 0.810117067243547"): scoring=None over regressors
    # whose member publishes no score is their class's `score`, which since lane w974 is the library's one float64
    # R^2 (metricsfn/member_score.mojo `member_score_r2_weighted`, reached by core/member_host_door.mojo
    # `_score_composed`); the search scored the same predictions by the public metric's float32 kernel
    # (core/msel_scorer_words.mojo `_kernel_row`), a float32 number widened. The one scorer row is then scored by
    # that same body below, on the member's own words: a float64 prediction is left as written (never narrowed
    # for this row), as `_score_composed` reads it. A few compares, once per RUN
    var own_r2 = (own_score and not classifier and not responding and len(rows_of) == 1
                  and msel_scorer_regression(rows_of[0]) and rows_of[0].metric == REG_R2
                  and rows_of[0].op == MEMBER_OP_PREDICT)
    # THE ANSWERS THAT STAY ON THE DEVICE (lane w1069): a response of float32 rows (probabilities, decision values, a
    # regressor's predictions) of a member that writes a hand-off dst (core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT) is
    # left in a slot of the hand-off store, and its scorers' programs read it there (metrics/msel_scorer_run.mojo, A
    # RESPONSE ON THE DEVICE): no row of it comes home for a fold or a candidate. By response here; by unit where the
    # state is asked (`_slot_answers`). Audit w1069a: a classifier's codes too, where its predict is the class its decision
    # values or probabilities say (MEMBER_CODES_OF_*): those are left there, and the programs' first stage reads the codes
    # off them (MAP_LARGEST); the logarithm of float32 probabilities (MAP_LOG), on every column; the class's own R^2.
    # HOME, each for what the interface can carry (core/member_abi.mojo THE DEVICE HAND-OFF: a slot is float32 rows of this
    # library's store, and integers are answered into host words only):
    #   a clusterer's ids, the codes of several outputs, and those of a member that decides them on float64 words;
    #   float64 probabilities whose logarithm is asked: it is taken before they are rounded;
    #   a scorer of the other numeric_mode: that library has a store of its own, and the C interface admits it for a check;
    #   a cv tool's response: it is the caller's host array.
    var scored_there = plan.metric.store and plan.cluster.word != 0 and not responding and not member_score
    if truth_there and not scored_there:
        raise Error("mojolearn: internal error (please report it): a search handed y in a hand-off slot scores on the device that holds it")
    var slot_ops = List[Bool](length=max(nops, 1), fill=False)
    var any_slot = False
    var any_codes = False
    var other_tier = False  # (a scorer of the other numeric_mode, whose library reads host words)
    for j in range(len(rows_of)):  # small-loop(the scorers)
        other_tier = other_tier or rows_of[j].tier == 1
    for o in range(nops if scored_there else 0):  # small-loop(the distinct responses)
        slot_ops[o] = (ops[o] == MEMBER_OP_PREDICT_PROBA or ops[o] == MEMBER_OP_DECISION
                       or (ops[o] == MEMBER_OP_PREDICT and not multi_cls))
        for j in range(len(rows_of)):  # small-loop(the scorers)
            if op_of[j] == o and rows_of[j].tier == 1:
                slot_ops[o] = False
        any_slot = any_slot or slot_ops[o]
        any_codes = any_codes or (slot_ops[o] and ops[o] == MEMBER_OP_PREDICT)
    # each side's targets and row weights as the scorers of a device candidate read them: put there at the first score that
    # asks, once a side, whatever the candidates and the scorers (-1: not yet)
    var sides_there = _SideSlots()
    var truth_slot = List[Int](length=max(used * sides, 1), fill=-1)
    var weight_slot = List[Int](length=max(used * sides, 1), fill=-1)
    # X AND y IN SLOTS, THE TRAIN ROWS SCORED (sweep w1168): `side_slots` holds each fold's train rows for those scores, so
    # every candidate's fit reads them there, beside the fold's own y and weights; each fit gathered the same rows again
    var trains_there = x_there and y_there and sides == 2 and plan.prefit == 0 and (w_there or plan.weights == 0)
    var u0 = 0
    while u0 < units:  # driver-loop: over the waves of units (each bounds the gathered train blocks)
        var u1 = min(units, u0 + wave)
        var width = u1 - u0
        var run = MemberSetRun(plan.x, n, d, y_dtype, MEMBER_I32)
        run.steps = plan.steps
        run.form = plan.form
        run.x_told = plan.x_told
        run.cap = plan.cap
        run.y_cols = y_cols
        run.scope = plan.scope
        # THE FOLDS THAT LACK A CLASS (above): the set's cover pass is ours.
        run.skip_lacking = len(fold_held) > 0
        var all_free = True
        for u in range(u0, u1):  # driver-loop: over the wave's units (admission into the set, once each)
            var c = u // used
            var f = u - c * used
            var p = plan.plans[c].copy()
            if len(plan.seeded) > 0:
                plan.seeded[plan.seeded_from + u].apply(p)  # THE SEED OF EVERY FIT (one length test otherwise)
            if plan.valued and p.family == MEMBER_FAMILY_ENSEMBLE:
                meta_values_tell(p, plan.values)  # (after the seeds: they stay behind these words)
            p.classes = fit_k
            p.class_counts = plan.class_counts.copy()
            var target = fit_y
            var unmatched = String("")  # the refusal of this fold's fit by its class_weight dict
            if f < len(fold_codes) and len(fold_held[f]) > 0:
                # the fold's own classes: its fit sees its re-coded codes, and a class_weight dict (or a
                # DummyClassifier's constant) read over them, refused in scikit-learn's words where the estimator's own
                # fit on those rows would be: a failed fit, by error_score (core/member_plan_cw.mojo). Two compares for a
                # candidate without one, on such a fold alone
                p.classes = len(fold_held[f])
                if member_plan_cw_dict(p):
                    try:
                        member_plan_cw_narrow(p, fold_held[f])
                    except error:
                        unmatched = String(error)
                member_plan_label_one_narrow(p, fold_held[f])  # lane w708c: a RidgeClassifierCV's `scoring`
                meta_values_narrow(p, fold_held[f])  # lane w983: a Pipeline's step that reads y as numbers
                target = fold_codes[f]
            if f < len(mcodes) and mcodes[f] != 0:
                # a multi-output fold lacking a class in some output (lane
                # mf-tail5): each output's own classes and re-coded codes
                if plan.valued and p.family == MEMBER_FAMILY_ENSEMBLE:
                    meta_values_narrow(p, _outputs_held(plan, mheld, f * y_cols))
                for j in range(y_cols):  # small-loop(the outputs)
                    if len(mheld[f * y_cols + j]) > 0:
                        p.class_counts[j] = len(mheld[f * y_cols + j])
                target = mcodes[f]
            if y_there and plan.prefit == 0:
                target = fold_y[f].word()  # y IN A HAND-OFF SLOT: the fold's train rows' targets, gathered once a fold
            if tells and plan.told[c] != UInt8(0):
                meta_kept_tell(p, fold_kepts[f])  # (after the seeds: they stay behind these words)
            if f < len(fold_places) and len(fold_places[f]) > 0 and _asks_held(p):
                meta_held_tell(p, k, told_mark, fold_places[f])
            if stepped:
                meta_steps_put(p, fold_told[f])  # (its train rows' weights, for its steps, and their other keywords)
            var mask = plan.masks[c]
            if (mask & MEMBER_GIL_FREE) == 0:
                all_free = False
            var paired = any_pairwise and (mask & SEARCH_PAIRWISE) != 0  # (X[train][:, train], lane w1001)
            # (THE ROW WEIGHTS IN A HAND-OFF SLOT: the fold's train rows' weights, gathered once a fold)
            run.add(p^, target, fold_w[f].word() if w_there else plan.weights, tr_at[f], tr_n[f],
                    tr_at[f] if paired else 0, tr_n[f] if paired else 0,
                    UInt8(1) if (mask & MEMBER_CAN_TEST_ROWS) != 0 else UInt8(0),
                    UInt8(1) if (mask & MEMBER_BORROWS_FIT) != 0 else UInt8(0), _set_word(mask))
            if unmatched.byte_length() > 0:
                run.failed[u - u0] = UInt8(1)
                run.errors[u - u0] = unmatched^
            if len(train_laid) > 0:
                run.drawn_block(train_laid[f].block)
            elif trains_there and not paired and side_slots[f * sides + 1].given():
                run.own_block(side_slots[f * sides + 1].word(), tr_n[f])  # (the fold's train rows, already gathered)
            if plan.given != 0 and not classifier and (mask & MEMBER_READS_Y_GIVEN) != 0:
                run.given_target(plan.given, plan.given_dtype)  # THE GIVEN y, drawn with the fold's train rows
            if handing:
                run.hand(Int(Pointer(to=fold_handed[f])))
                var unhanded = fold_handed[f].refusal()
                if unhanded.byte_length() > 0:  # (this fold's fits cannot be handed them: each fails unfitted)
                    run.failed[u - u0] = UInt8(1)
                    run.errors[u - u0] = unhanded^
            if rows_route[c] == SEARCH_ROWS_RESIDENT:
                # the fit reads the fold's train rows by index (the set's
                # `by_index`) out of the whole X, X's pin offered
                run.pin_tokens[u - u0] = plan.pin
                if target == plan.y:
                    # THE PER-INPUT PINS: the search's own target (a fold's
                    # re-coded codes are this RUN's buffer: never offered)
                    run.y_pin_tokens[u - u0] = plan.y_pin
        for v in range(width):  # driver-loop: over the wave's units (a refused candidate's fail unfitted)
            var refused = _refused_word(plan.masks[(u0 + v) // used])
            if refused >= 0:
                run.failed[v] = UInt8(1)
                run.errors[v] = (plan.label_words[refused].copy() if refused < len(plan.label_words)
                                 else String("mojolearn: internal error (please report it): a refused candidate's words are missing"))
        if x_unproven:
            for v in range(width):  # driver-loop: over the wave's units (a non-finite train fold fails unfitted)
                if (run.failed[v] == UInt8(0) and side_bad[((u0 + v) % used) * 2 + 1] != UInt8(0)
                        and (plan.masks[(u0 + v) // used] & MEMBER_CAN_TEST_ROWS) == 0):
                    run.failed[v] = UInt8(1)
                    run.errors[v] = plan.x_refusal.copy()
        if plan.prefit != 0:
            # THE FITTED UNIT (`MselSearchPlan.prefit`): the one unit is the caller's fitted state; nothing is fitted
            run.states[0] = plan.prefit
        else:
            _fit_wave(run)
        if x_unproven:
            for v in range(width):  # driver-loop: over the wave's units (a meta-estimator's own proof, in check_array's words)
                if run.failed[v] != UInt8(0) and meta_nonfinite_member(run.errors[v])[0] >= 0:
                    run.errors[v] = plan.x_refusal.copy()
        for v in range(width):  # driver-loop: over the wave's units (their fits' seconds)
            res.fit_seconds[u0 + v] = run.seconds[v]
        for v in range(width):  # driver-loop: over the wave's units (did a cache take X's reference)
            if rows_route[(u0 + v) // used] == SEARCH_ROWS_RESIDENT and run.pin_tokens[v] == 0:
                _note_kept(plan)
            if run.y_taken[v] != UInt8(0):
                _note_y_kept(plan)
        if not plan.tolerate:
            var first = member_set_first_failure(run)
            if first >= 0:
                var words = run.errors[first].copy()
                _refused_wave(run, first, List[List[Float64]](), res)
                _release_wave(run, plan.prefit)
                _drop_kept(plan, res, warned)
                raise Error(words)
        # The scores: one task per (unit, side), every member call of the wave.
        var tasks = width * sides
        var values = List[Float64](length=max(tasks * nsc, 1), fill=0.0)
        var failed = List[UInt8](length=max(tasks * nsc, 1), fill=UInt8(0))
        var errors = List[String](length=max(tasks * nsc, 1), fill=String(""))
        var preds = List[List[Int64]](capacity=max(tasks * nops, 1))
        var pred_at = List[Int](length=max(tasks * nops, 1), fill=0)
        var pred_cols = List[Int](length=max(tasks * nops, 1), fill=1)
        var pred_cap = List[Int](length=max(tasks * nops, 1), fill=0)
        # (`scored_there`) which units run on this library's device, and which of them leave their answers there
        var there = List[Bool](length=width, fill=False)
        var leaves = List[Bool](length=width, fill=False)
        # the answer a unit's class codes are read off, and its columns (0: its codes come home)
        var codes_of = List[Int](length=width, fill=0)
        var codes_cols = List[Int](length=width, fill=0)
        for v in range(width if scored_there else 0):  # driver-loop: over the wave's units (one question of a state each)
            if run.failed[v] == UInt8(0) and run.states[v] != 0:
                there[v] = _on_this_device(run.plans[v])
                if any_slot and there[v]:
                    leaves[v] = _slot_answers(run.plans[v], run.states[v], classifier and any_codes, codes_of[v], codes_cols[v])
        var stay = _SideSlots()  # the wave's answers there
        for t in range(tasks):  # driver-loop: over the wave's (unit, side) tasks (their response buffers)
            var f = (u0 + t // sides) % used
            var count = side_count[f * sides + t % sides]
            for o in range(nops):  # small-loop(the distinct responses)
                # a predict: one column per output (a multi-output regressor's
                # responses, lane mf-msel5b); else one per class
                var width_o = y_cols if ops[o] == MEMBER_OP_PREDICT else max(k, 1)
                var cand_o = (u0 + t // sides) // used
                if out_widths[cand_o * nops + o] > 0:
                    width_o = out_widths[cand_o * nops + o]  # lane mf-r9d: a non-classifier's own columns
                if multi_cls and ops[o] != MEMBER_OP_PREDICT:
                    # a multi-output classifier's proba: every output's columns (lane mf-tail5)
                    width_o = 0
                    for j in range(y_cols):  # small-loop(the outputs' class counts)
                        width_o += plan.class_counts[j]
                var said = out_dtypes[cand_o * nops + o]
                # (float64 words that are read as they are, not rounded first: the note above)
                var kept_there = said == MEMBER_F32 or (said == MEMBER_F64 and not logs[o] and not own_r2)
                if classifier and ops[o] == MEMBER_OP_PREDICT:
                    kept_there = codes_of[t // sides] != 0
                    if leaves[t // sides] and slot_ops[o] and kept_there:
                        width_o = codes_cols[t // sides]  # (the scores its codes are read off)
                pred_cap[t * nops + o] = count * width_o
                if leaves[t // sides] and slot_ops[o] and kept_there and count * width_o > 0:
                    pred_at[t * nops + o] = stay.room(run.plans[t // sides].route, count, width_o)
                var by = t // sides
                if (multi_cls and scored_there and not other_tier and there[by] and ops[o] == MEMBER_OP_PREDICT and count > 0 and run.failed[by] == UInt8(0)
                        and rows_route[cand_o] == SEARCH_ROWS_GATHERED and plan.form == 0):
                    # (lane w1177) the codes of several outputs, where the member's predict writes them there; `_score` asks
                    # nothing more of them. A member that leaves none answers host words below
                    try:
                        var asks = member_call_of(run.plans[by], run.states[by])
                        if (member_call(run.plans[by].member, MEMBER_OP_CAPABILITIES, asks) & MEMBER_DEVICE_DST_CODES) != 0:
                            var says = member_call_of(run.plans[by], run.states[by])
                            _response_asked(Int(Pointer(to=run)), by, says, _Side(x_at[f * sides + t % sides], 0, count, 0,
                                                                                 plan.x, 0, n, plan.scope, 0, 0, 0, 0), d)
                            stay.held.append(member_codes_by_output(run.plans[by], says, count, y_cols))
                            pred_at[t * nops + o] = fold_x_word(stay.held[len(stay.held) - 1].slot)
                            pred_cols[t * nops + o] = y_cols
                    except:
                        pass  # (asked again into host words, by `_score`, whose refusal is the score's)
                # (host words of eight bytes for an answer that comes home; none for one that stays)
                var home = 1 if pred_at[t * nops + o] < 0 or placing else max(count * width_o, 1)
                preds.append(List[Int64](length=home, fill=Int64(0)))
                if pred_at[t * nops + o] == 0:
                    pred_at[t * nops + o] = Int(preds[t * nops + o].unsafe_ptr())
        var run_at = Int(Pointer(to=run))
        var values_at = Int(values.unsafe_ptr())
        var failed_at = Int(failed.unsafe_ptr())
        var errors_at = Int(errors.unsafe_ptr())
        var pred_list = Int(pred_at.unsafe_ptr())
        var cols_list = Int(pred_cols.unsafe_ptr())
        var cap_list = Int(pred_cap.unsafe_ptr())
        var x_list = Int(x_at.unsafe_ptr())
        # THE RESIDENT ROUTE: one byte per task, 1 when a cache took X's pin.
        var took = List[UInt8](length=max(tasks, 1), fill=UInt8(0))
        var took_at = Int(took.unsafe_ptr())
        var y_took = List[UInt8](length=max(tasks, 1), fill=UInt8(0))  # THE PER-INPUT PINS: y's token
        var y_took_at = Int(y_took.unsafe_ptr())
        var y_pin = plan.y_pin if score_y == plan.y else 0  # (the target's own token: never offered with other codes)
        # THE CV TOOLS: each test task's seconds (its member calls).
        var task_secs = List[Float64](length=max(tasks, 1), fill=0.0)
        var secs_at = Int(task_secs.unsafe_ptr())
        var narrow = not responding
        var base_x = plan.x
        var base_y = score_y
        var scope = plan.scope
        var pin = plan.pin
        var dst_counts_at = Int(dst_counts.unsafe_ptr())
        # THE WAVE'S OWN SCORES TOGETHER (`_scores_together`): a byte a task, 1 where its score is already in `values`
        var done = List[UInt8](length=max(tasks, 1), fill=UInt8(0))
        var done_at = Int(done.unsafe_ptr())
        # A WAVE'S PREDICTIONS TOGETHER (`_predicted_together`): a byte a task and response, 1 where it is already in its buffer
        var predicted = List[UInt8](length=max(tasks * nops, 1), fill=UInt8(0))
        var predicted_at = Int(predicted.unsafe_ptr())
        var as_one = not member_score and not responding and not classifier and not multi_cls and not placing and nops > 0
        if ((as_one or (member_score and by_outputs == _OUTPUTS_OWN)) and tasks > 1
                and plan.plans[0].route.device != DEVICE_CPU):
            var asks = List[_ScoreAsk](capacity=tasks)
            for t in range(tasks):  # driver-loop: over the wave's tasks (those whose score is the plain call of `_score`)
                var v = t // sides
                var c = (u0 + v) // used
                var fold = (u0 + v) % used
                var s = fold * sides + t % sides
                if (run.failed[v] != UInt8(0) or run.states[v] == 0 or mlack[fold] != UInt8(0)
                        or (any_pairwise and (plan.masks[c] & SEARCH_PAIRWISE) != 0)
                        or (side_bad_at != 0 and side_bad[fold * 2 + t % sides] != UInt8(0))):
                    continue
                var resident = rows_route[c] == SEARCH_ROWS_RESIDENT
                asks.append(_ScoreAsk(t, v, _Side(
                    x_at[s], y_dst[s], side_count[s], 0 if rows_route[c] == SEARCH_ROWS_GATHERED else side_rows[s], base_x,
                    base_y, n, scope, pin if resident else 0, took_at + t, y_pin if resident else 0, y_took_at + t),
                    Int(side_w[s].unsafe_ptr()) if weighed else 0))
            if member_score:
                _scores_together(run_at, asks, d, y_dtype, y_cols, score_k, sides, values, done, task_secs)
            for o in range(nops if as_one else 0):  # small-loop(the distinct responses)
                var floats = ops[o] == MEMBER_OP_PREDICT
                for c in range(width // used + 2):  # small-loop(the wave's candidates)
                    var at = (u0 // used + c) * nops + o
                    floats = floats and (at >= len(out_dtypes) or (
                        out_dtypes[at] == MEMBER_F32 and (out_widths[at] == 0 or out_widths[at] == max(y_cols, 1))))
                if floats:
                    _predicted_together(run_at, asks, o, nops, d, max(y_cols, 1), pred_at, sides, pred_cols, predicted, task_secs)

        def _score(t: Int) {imm run_at, imm values_at, imm failed_at, imm errors_at, imm pred_list, imm cols_list,
                            imm cap_list, imm x_list, imm y_dst_at, imm side_count_at, imm sides, imm used, imm u0,
                            imm d, imm y_dtype, imm y_cols, imm member_score, imm nsc, imm nops, imm ops_at,
                            imm out_dtypes_at, imm rows_route_at, imm side_rows_at, imm took_at, imm base_x,
                            imm base_y, imm n, imm scope, imm pin, imm secs_at, imm narrow, imm dst, imm dst_width,
                            imm dst_dtype, imm log_words, imm held_addr_at, imm held_count_at, imm k,
                            imm multi_cls, imm mheld_list, imm mlack_at, imm dst_counts_at, imm logs_at,
                            imm y_took_at, imm y_pin, imm score_k, imm side_bad_at, imm refusal_at, imm cand_masks_at,
                            imm own_r2, imm any_pairwise, imm pair_x, imm tr_n, imm weighed, imm side_w,
                            imm by_outputs, imm codes_of, imm done_at, imm predicted_at}:
            if _U8P(unsafe_from_address=done_at)[unsafe_offset=t] != UInt8(0):
                return  # (`_scores_together` scored it: one byte a task)
            var v = t // sides
            var side = t % sides
            var started = perf_counter_ns()
            var s = ((u0 + v) % used) * sides + side
            var rp = _RunPtr(unsafe_from_address=run_at)
            if rp[].failed[v] != UInt8(0) or rp[].states[v] == 0:
                for j in range(nsc):  # small-loop(the scorers)
                    _U8P(unsafe_from_address=failed_at)[unsafe_offset=t * nsc + j] = UInt8(1)
                return
            var c = (u0 + v) // used
            var route = _IntP(unsafe_from_address=rows_route_at)[unsafe_offset=c]
            var index = 0 if route == SEARCH_ROWS_GATHERED else _IntP(unsafe_from_address=side_rows_at)[unsafe_offset=s]
            var place = _Side(_IntP(unsafe_from_address=x_list)[unsafe_offset=s], _IntP(unsafe_from_address=y_dst_at)[unsafe_offset=s],
                              _IntP(unsafe_from_address=side_count_at)[unsafe_offset=s], index, base_x, base_y, n, scope,
                              pin if route == SEARCH_ROWS_RESIDENT else 0, took_at + t,
                              y_pin if route == SEARCH_ROWS_RESIDENT else 0, y_took_at + t)
            var d_of = d  # the columns this unit's calls read: X's, or the train rows' of a precomputed matrix
            if any_pairwise and (_IntP(unsafe_from_address=cand_masks_at)[unsafe_offset=c] & SEARCH_PAIRWISE) != 0:
                place.x = Int(pair_x[s].unsafe_ptr())
                d_of = tr_n[s // sides]
            try:
                var mfold = (u0 + v) % used
                if (side_bad_at != 0 and _U8P(unsafe_from_address=side_bad_at)[unsafe_offset=mfold * 2 + side] != UInt8(0)
                        and (_IntP(unsafe_from_address=cand_masks_at)[unsafe_offset=c] & MEMBER_CAN_TEST_ROWS) == 0):
                    # WHO REFUSES A NON-FINITE FOLD: this side's rows hold a
                    # NaN or an infinity and the kind tests none: check_array's
                    # words, as the estimator's own predict / score raises them
                    raise Error(_StrPtr(unsafe_from_address=refusal_at)[unsafe_offset=0].copy())
                var mlacks = _U8P(unsafe_from_address=mlack_at)[unsafe_offset=mfold] != UInt8(0)
                if member_score and (mlacks or by_outputs != _OUTPUTS_OWN):
                    # a multi-output fold lacking a class (lane mf-tail5): the
                    # member's predict mapped back, scored as its own score;
                    # or a classifier's own score of several outputs with the side's weights (`_outputs_form`)
                    if by_outputs == _OUTPUTS_REFUSED:
                        raise Error("ValueError: multiclass-multioutput is not supported")
                    var told = mheld_list if mlacks else 0
                    if by_outputs == _OUTPUTS_WEIGHED:
                        _F64P(unsafe_from_address=values_at)[unsafe_offset=t] = _multi_lacking_score(
                            run_at, v, place, d_of, y_cols, told, mfold, side_w[s])
                    else:
                        _F64P(unsafe_from_address=values_at)[unsafe_offset=t] = _multi_lacking_score(
                            run_at, v, place, d_of, y_cols, told, mfold, List[Float32]())
                    if side == 0:
                        _F64P(unsafe_from_address=secs_at)[unsafe_offset=t] = Float64(perf_counter_ns() - started) / 1e9
                    return
                if member_score:
                    _F64P(unsafe_from_address=values_at)[unsafe_offset=t] = _member_score(
                        run_at, v, place, d_of, y_dtype, y_cols, score_k, Int(side_w[s].unsafe_ptr()) if weighed else 0)
                    if side == 0:
                        _F64P(unsafe_from_address=secs_at)[unsafe_offset=t] = Float64(perf_counter_ns() - started) / 1e9
                    return
                var fold = (u0 + v) % used
                var held = _IntP(unsafe_from_address=held_addr_at)[unsafe_offset=fold]
                for o in range(nops):  # small-loop(the distinct responses)
                    var at = t * nops + o
                    if _U8P(unsafe_from_address=predicted_at)[unsafe_offset=at] != UInt8(0):
                        continue  # (`_predicted_together` made it: one byte a response)
                    var op = _IntP(unsafe_from_address=ops_at)[unsafe_offset=o]
                    var buffer = _IntP(unsafe_from_address=pred_list)[unsafe_offset=at]
                    var dtype = _IntP(unsafe_from_address=out_dtypes_at)[unsafe_offset=c * nops + o]
                    if buffer < 0 and op == MEMBER_OP_PREDICT and multi_cls:
                        continue  # (made before the tasks: `member_codes_by_output`)
                    if buffer < 0 and op == MEMBER_OP_PREDICT and codes_of[v] != 0:
                        # its codes, read off this answer where it lies by the programs that score them
                        _ = _respond(run_at, v, codes_of[v], place, d_of, buffer,
                                     _IntP(unsafe_from_address=cap_list)[unsafe_offset=at], MEMBER_F32, narrow, y_cols, False)
                        continue
                    # (lane w978: the class's own R^2 reads a float64 prediction as the member wrote it)
                    var got = _respond(run_at, v, op, place, d_of, buffer, _IntP(unsafe_from_address=cap_list)[unsafe_offset=at],
                                       dtype, narrow and not (own_r2 and dtype == MEMBER_F64), y_cols,
                                       _U8P(unsafe_from_address=logs_at)[unsafe_offset=o] != UInt8(0))
                    _IntP(unsafe_from_address=cols_list)[unsafe_offset=at] = got
                    if dst != 0 and multi_cls and mlacks and op == MEMBER_OP_PREDICT:
                        # each output's fold codes as its classes' codes (lane mf-tail5)
                        _map_multi_codes(buffer, dtype, place.count, y_cols, mheld_list, fold)
                    if dst != 0 and multi_cls and op == MEMBER_OP_PREDICT_PROBA and dst_width < 0:
                        # THE PER-OUTPUT BUFFERS (lane mf-tail5): one block per output
                        _place_multi_proba(buffer, dtype, got, place.count, _IntP(unsafe_from_address=side_rows_at)[unsafe_offset=s],
                                           dst, y_cols, dst_counts_at, mheld_list if mlacks else 0, fold,
                                           log_words)
                    elif dst != 0:
                        # THE CV TOOLS' FINAL BUFFER: straight into the caller's
                        # result at the side's rows (no copy between).
                        _place_response(buffer, dtype, got, place.count, _IntP(unsafe_from_address=side_rows_at)[unsafe_offset=s],
                                        dst, dst_width, dst_dtype, op, log_words, held,
                                        _IntP(unsafe_from_address=held_count_at)[unsafe_offset=fold], k)
                    # (a scorer reads a lacking fold's predicted codes as the classes' codes in its metric's program:
                    # `MselScorer.held_at`, `mheld_at`)
                if side == 0:
                    _F64P(unsafe_from_address=secs_at)[unsafe_offset=t] += Float64(perf_counter_ns() - started) / 1e9
            except error:
                for j in range(nsc):  # small-loop(the scorers)
                    _U8P(unsafe_from_address=failed_at)[unsafe_offset=t * nsc + j] = UInt8(2)
                    _StrPtr(unsafe_from_address=errors_at)[unsafe_offset=t * nsc + j] = String(error)

        # A Metal build answers the members one at a time (core/member_set_run.mojo
        # `_metal_units_serial`: concurrent member calls from host workers crashed
        # in Metal, 0.9.0 Apple record 2026-11-27); the order does not change bits.
        comptime _METAL_SERIAL = TARGET_HAS_APPLE_GPU and not is_defined["MOJOLEARN_MSEL_UNITS_GPU_PARALLEL"]()
        if placing:
            for t in range(tasks):  # driver-loop: over the wave's units (each answers on the one device, after the one before)
                var fold = (u0 + t) % used
                parts_there.append(MemberLeft(MemberHandoff()))
                if run.failed[t] != UInt8(0) or run.states[t] == 0:
                    failed[t] = UInt8(1)
                    continue
                if side_count[fold] < 1:
                    continue
                var started = perf_counter_ns()
                try:
                    if x_unproven and side_bad[fold * 2] != UInt8(0) and (plan.masks[0] & MEMBER_CAN_TEST_ROWS) == 0:
                        raise Error(plan.x_refusal.copy())
                    # which classes the fold holds, of each output, where it lacks one
                    var holds = List[List[Int32]]()
                    for j in range(len(counts_there)):  # small-loop(the outputs)
                        if len(counts_there) > 1:
                            holds.append(mheld[fold * y_cols + j].copy() if mlack[fold] != UInt8(0) else List[Int32]())
                        elif held_count[fold] > 0:
                            holds.append(score_held[fold].copy() if len(score_held) > 0 else fold_held[fold].copy())
                        else:
                            holds.append(List[Int32]())
                    var asks = member_call_of(run.plans[t], run.states[t])
                    _response_asked(run_at, t, asks, _Side(x_at[fold], 0, side_count[fold], 0, base_x, 0, n, scope, 0, 0, 0, 0), d)
                    var answered = response_left(run.plans[t], asks, plan.respond, classifier or multi_cls, side_count[fold],
                                                 out_dtypes[0], width_there, counts_there, holds, log_words, plan.glue)
                    swap(parts_there[len(parts_there) - 1].slot, answered.slot)
                except error:
                    failed[t] = UInt8(2)
                    errors[t] = String(error)
                task_secs[t] = Float64(perf_counter_ns() - started) / 1e9
        elif all_free and not _METAL_SERIAL:
            host_parallelize(_score, tasks)
        else:
            for t in range(tasks):  # driver-loop: over the wave's tasks (THE GIL RULE: kinds that are not GIL-free; Metal)
                _score(t)
        _ = len(done)
        _ = len(predicted)
        _ = len(refusal_words)  # read through `refusal_at` by the tasks above
        _ = len(side_bad)
        for t in range(tasks):  # driver-loop: over the wave's tasks (did a cache take X's reference)
            if took[t] != UInt8(0):
                _note_kept(plan)
            if y_took[t] != UInt8(0):
                _note_y_kept(plan)
        # The metric programs (named scorers), one after the other; each
        # unit's metric warnings in its sides' order (test, then train) and
        # its scorers' order (lane mf-score5: raised at PACK after the unit's
        # fit notices, as the scorer raises them during the search).
        var metric_notes = List[List[Float64]](capacity=width)
        for _ in range(width):  # small-loop(the wave's units: one warning list each)
            metric_notes.append(List[Float64]())
        if responding:
            # The responses are in the caller's buffer already (the tasks
            # above). A unit of a fold that lacks a class warns as
            # `_enforce_prediction_order` warns, in unit order.
            # (lane mf-tail5) Only a response scikit-learn encodes warns:
            # predict_proba, its log and decision_function (`encode`), never
            # predict; a multi-output fold once per lacking output, in output
            # order (its list comprehension over `estimator.classes_`).
            for t in range(tasks):  # driver-loop: over the wave's tasks (one test side each)
                var fold = (u0 + t) % used
                if failed[t] != UInt8(0) or plan.respond == MEMBER_OP_PREDICT:
                    continue
                if held_count[fold] > 0:
                    member_notice_add(metric_notes[t], MEMBER_NOTICE_FOLD_LACKING, Float64(held_count[fold]),
                                      Float64(k))
                if multi_cls and mlack[fold] != UInt8(0) and plan.respond_width < 0:  # (a list's outputs, each by its classes)
                    for j in range(y_cols):  # small-loop(the outputs)
                        var m = len(mheld[fold * y_cols + j])
                        if m > 0:
                            member_notice_add(metric_notes[t], MEMBER_NOTICE_FOLD_LACKING, Float64(m),
                                              Float64(plan.class_counts[j]))
        elif not member_score:
            # SERIAL FOR NOW, WITH A REASON (lane vdf-scope-run): the metric
            # programs of one wave share the metrics image's one process
            # context and its cluster and kernel entries, whose concurrent use
            # from host workers has not been traced (the MEMBER_GIL_FREE kind
            # of trace); each program is one device launch over a side, so the
            # loop is launches, not row work. Splitting it over the tasks
            # (per-task notice lists merged in task order) is owed with that
            # trace: vdf-scope-run-RESULT.md.
            for t in range(tasks):  # driver-loop: over the wave's tasks (one native metric program per scorer)
                var s = ((u0 + t // sides) % used) * sides + t % sides
                var fold_of = (u0 + t // sides) % used
                var started = perf_counter_ns()
                # what the task's scorers read on the device: the side's targets and weights and the answers left there
                var inputs = MetricKeptInputs()
                if y_there:
                    # y IN A HAND-OFF SLOT: the side's targets are in a slot already, named by their word as an answer
                    # left on the device is (no upload, and no host word to read)
                    inputs.add(y_dst[s], fold_x_slot(y_dst[s]), List[Int32]())
                if w_there and w_word[s] != 0:
                    # THE ROW WEIGHTS IN A HAND-OFF SLOT: the side's weights, named by their word as its targets are
                    inputs.add(w_word[s], fold_x_slot(w_word[s]), List[Int32]())
                if there[t // sides]:
                    if not y_there:
                        _side_there(sides_there, run.plans[t // sides].route, y_dst[s], side_count[s], y_cols, truth_slot[s],
                                    inputs)
                    if plan.weighs and not w_there:
                        _side_there(sides_there, run.plans[t // sides].route, Int(side_w[s].unsafe_ptr()), side_count[s], 1,
                                    weight_slot[s], inputs)
                var logged = MetricKeptInputs()  # (for a scorer of the other numeric_mode, whose library reads no slot of these)
                for o in range(nops):  # small-loop(the distinct responses)
                    var word = pred_at[t * nops + o]
                    if word < 0 and classifier and ops[o] == MEMBER_OP_PREDICT:
                        inputs.map(word, MAP_LARGEST, [Int32(codes_cols[t // sides])])
                    elif logs[o] and out_dtypes[((u0 + t // sides) // used) * nops + o] == MEMBER_F32:
                        inputs.map(word, MAP_LOG, [Int32(0)])
                        logged.map(word, MAP_LOG, [Int32(0)])
                    elif word < 0:
                        inputs.add(word, fold_x_slot(word), List[Int32]())
                for j in range(nsc):  # small-loop(the scorers)
                    var at = t * nsc + j
                    if failed[at] != UInt8(0):
                        continue
                    var o = op_of[j]
                    if o < 0:
                        # a refusal-only row (lane w3f2-cv): its words, no metric
                        # and no response read (the error rule applies)
                        var word = rows_of[j].refuse_word
                        errors[at] = (plan.label_words[word].copy() if word < len(plan.label_words)
                                      else String("mojolearn: internal error (please report it): a search scorer's refusal word is missing"))
                        failed[at] = UInt8(2)
                        continue
                    var notes = List[Float64]()
                    # lane mf-score8 round b: a non-classifier's predict of
                    # integer ids is read as ids (`MselScorer.ids`); one
                    # flag word set on a copy of the row per score
                    var scored = rows_of[j]
                    var dt = out_dtypes[((u0 + t // sides) // used) * nops + o]
                    scored.ids = (not classifier and scored.op == MEMBER_OP_PREDICT
                                  and (dt == MEMBER_I32 or dt == MEMBER_I64))
                    # lane w3f2-cal: THE GIVEN y and the side's rows, read only
                    # for y_true's printed words in a refusal (three words)
                    scored.given = plan.given
                    scored.given_dtype = plan.given_dtype
                    # lane w3f3-c: the public metric's default-option kernel of
                    # this candidate's metrics image (MselOtherTier.kernels,
                    # resolved once by the UNPACK)
                    var cand_k = (u0 + t // sides) // used
                    if cand_k < len(plan.other.kernel_ok) and plan.other.kernel_ok[cand_k] != UInt8(0):
                        scored.kernel = plan.other.kernels[cand_k]
                        scored.kernel_ok = True
                    if plan.weighs and msel_scorer_weighted(scored):
                        # the side's row weights (over a make_scorer's own, as scikit-learn's `_Scorer._score` takes them)
                        # (in a hand-off slot: the word the route keeps them by; the programs read the slot)
                        scored.w_at = w_word[s] if w_there else Int(side_w[s].unsafe_ptr())
                        scored.w_n = side_count[s]
                        scored.w_word = SCORER_WEIGHTS_OK
                        scored.w_read = side_w_read[s]
                    scored.side_rows = side_rows[s]
                    if y_cols > 1:
                        # lane mf-rows8b (rows :3777 / :3779): the side's outputs and,
                        # for a multi-output classifier, its outputs' class counts
                        scored.outs = y_cols
                        scored.counts_at = Int(plan.class_counts.unsafe_ptr()) if multi_cls else 0
                        # lane mf-r9c: the fold estimator's held classes per
                        # output (a probability row reads its `classes_`)
                        scored.mheld_at = mheld_list
                        scored.fold = fold_of
                    # the classes of a fold that lacks some: its answers are among those
                    scored.held_at = held_addr[fold_of]
                    scored.held_n = held_count[fold_of]
                    if len(side_truths) > 0:
                        scored.truth_at = Int(Pointer(to=side_truths[s]))
                    if scored.tier == 1:
                        # LANE mf-r9d: the other numeric_mode tier; a candidate
                        # whose fold rows are on the host with the fast tier
                        # raises the shared device='cpu' refusal per side
                        var cand = (u0 + t // sides) // used
                        scored.cpu_fast = cand < len(plan.other.cpu_fast) and plan.other.cpu_fast[cand] != UInt8(0)
                    try:
                        var floats = dt == MEMBER_F32 or dt == MEMBER_F64
                        # (lane w1090h: with y IN A HAND-OFF SLOT, float32 predictions that came home are scored there as
                        # well, uploaded beside the targets' slot by the same entry, metrics/metrics_cluster_table.mojo
                        # `cluster_slots_run`: the side's targets then stay where they lie, where the host body below
                        # brought them home. A Pipeline's predictions come home so; float64 ones still take that body)
                        scored.own = (own_r2 and (pred_at[t * nops + o] < 0 or (y_there and dt == MEMBER_F32))
                                      and side_count[s] >= 2 and max(pred_cols[t * nops + o], 1) == y_cols) or own_share
                        # (audit w1069a: float32 predictions of a device candidate are in a slot and are scored there, by
                        # the program below; float64 ones are read as written, which a slot of float32 rows cannot hold)
                        if (own_r2 and not scored.own and floats and side_count[s] >= 2
                                and max(pred_cols[t * nops + o], 1) == y_cols):
                            # THE CLASS'S OWN R^2 (lane w978; the note at `own_r2`): the library's one float64 body
                            # over the side's float32 targets and the member's predictions in its own dtype, every
                            # target averaged uniformly, as the class's `score` forms it; a NaN or an infinity among
                            # them is refused in that body's words (the error rule applies, as to the class's own
                            # score). One call per side; its two passes over the rows are split over the host's cores
                            var truth_host = y_dst[s]
                            if y_there:
                                # y IN A HAND-OFF SLOT: this body reads host words (predictions that came home: float64
                                # ones, or a member that leaves none on the device), so the side's targets come home for
                                # it, once a side and counted (core/member_device_io.mojo `member_handoff_home`)
                                if len(side_home[s]) == 0:
                                    side_home[s] = member_handoff_home(run.plans[t // sides].route,
                                                                       member_word_view(y_dst[s], side_count[s], y_cols))
                                truth_host = Int(side_home[s].unsafe_ptr())
                            var weights_host = Int(side_w[s].unsafe_ptr()) if plan.weighs else 0
                            if w_there and w_word[s] != 0:
                                # (and the side's weights in a hand-off slot, for the same body: once a side, counted)
                                if len(side_w_home[s]) == 0:
                                    side_w_home[s] = member_handoff_home(run.plans[t // sides].route,
                                                                         member_word_view(w_word[s], side_count[s], 1))
                                weights_host = Int(side_w_home[s].unsafe_ptr())
                            values[at] = seam_score_r2_weighted(truth_host, pred_at[t * nops + o], side_count[s], y_cols,
                                                                weights_host, dt == MEMBER_F64)
                        else:
                            if own_r2 and dt == MEMBER_F64:
                                # (under two rows, R^2 is the program's NaN and its warning: the float32 words it
                                # reads, narrowed in place now, ascending, as `_respond` narrows them)
                                _narrow_f64(pred_at[t * nops + o], side_count[s] * max(pred_cols[t * nops + o], 1))
                            # the side as scikit-learn's scorer hands it to the metric, then the metric's program, which
                            # reads the member's words where they lie (metrics/msel_scorer_other.mojo)
                            values[at] = seam_msel_scorer_value(
                                plan.other.route.with_kept(logged) if scored.tier == 1 else plan.metric.with_kept(inputs),
                                plan.other.cluster if scored.tier == 1 else plan.cluster, plan.label_words, scored,
                                y_dst[s], pred_at[t * nops + o], side_count[s], k, pred_cols[t * nops + o],
                                positives[j], notes)
                            if plan.weighs and not scored.own and msel_scorer_weighted(scored):
                                side_w_read[s] = True  # (tested by the score above, which refused none)
                    except error:
                        errors[at] = String(error)
                        # lane mf-score6: a scorer that returns no number
                        # raises whatever the error_score (SCORER_NUMBER_WORDS)
                        failed[at] = UInt8(3) if errors[at].startswith(SCORER_NUMBER_WORDS) else UInt8(2)
                    for i in range(len(notes)):  # small-loop(one score's warnings: a triple or two)
                        metric_notes[t // sides].append(notes[i])
                _ = len(inputs.slots)  # read by the programs above through the route
                _ = len(logged.slots)
                if t % sides == 0:
                    task_secs[t] += Float64(perf_counter_ns() - started) / 1e9
        # The error rule, in unit order (then scorer order).
        for t in range(tasks):  # driver-loop: over the wave's tasks (their scores)
            var u = u0 + t // sides
            var side = t % sides
            for j in range(nsc):  # small-loop(the scorers)
                var value = values[t * nsc + j]
                if failed[t * nsc + j] != UInt8(0):
                    if not plan.tolerate or failed[t * nsc + j] == UInt8(3):
                        var words = errors[t * nsc + j].copy()
                        if plan.prefit == 0:  # (a FITTED UNIT's notices are its own fit's)
                            _refused_wave(run, t // sides, metric_notes, res)
                        _release_wave(run, plan.prefit)
                        _drop_kept(plan, res, warned)
                        raise Error(words)
                    value = plan.error_value
                    # LANE w3f3-b: scikit-learn's warnings for what failed
                    # (its FitFailedWarning once per fit, raised at PACK over
                    # the words; a "Scoring failed" UserWarning per failed
                    # score, a notice in the unit's order)
                    if failed[t * nsc + j] == UInt8(1):
                        if side == 0 and j == 0:
                            var v = t // sides
                            res.fit_failed.append(run.errors[v].copy() if run.failed[v] != UInt8(0)
                                                  else String("mojolearn: internal error (please report it): a unit that was not fitted"))
                    else:
                        member_notice_add(metric_notes[t // sides], MEMBER_NOTICE_SCORE_FAILED,
                                          Float64(len(res.score_failed)))
                        res.score_failed.append(errors[t * nsc + j].copy())
                if side == 0:
                    test[j * units + u] = value
                else:
                    train[j * units + u] = value
            if side == 0:
                res.score_seconds[u] = task_secs[t]
        # The units' fit notices, then their scores' metric warnings, in
        # unit order; the states go.
        for v in range(width):  # driver-loop: over the wave's units (their fit notices)
            var words = List[Float64]()
            if run.states[v] != 0 and plan.prefit == 0:  # (a FITTED UNIT's notices are its own fit's: left to it)
                try:
                    member_notices_take(run.plans[v], run.states[v], words)
                except:
                    pass
            elif run.failed[v] != UInt8(0):
                swap(words, run.notices[v])  # (error_score a number: what a failed fit had warned of before it refused)
            for i in range(len(metric_notes[v])):  # small-loop(the unit's metric warnings: a few triples)
                words.append(metric_notes[v][i])
            if len(words) > 0:
                res.notices.append(words^)
            if plan.keep and run.failed[v] == UInt8(0) and run.states[v] != 0:
                # THE CV TOOLS: the unit's state is the caller's now. A kind
                # that borrows its fit buffers first owns its rows (THE
                # LIFETIME RULE: the wave's gathered train block goes below).
                if (plan.masks[(u0 + v) // used] & MEMBER_BORROWS_FIT) != 0:
                    try:
                        member_own(run.plans[v], run.states[v])
                    except error:
                        member_set_run_release(run)
                        _drop_kept(plan, res, warned)
                        raise error^
                res.unit_states[u0 + v] = run.states[v]
                run.states[v] = 0
        _release_wave(run, plan.prefit)
        _ = stay^  # the slots and the response buffers were read through the tasks above
        _ = len(preds)
        _ = len(pred_cols)
        _ = len(pred_cap)
        _ = len(values)
        _ = len(failed)
        _ = len(errors)
        _ = len(pred_at)
        _ = len(took)
        _ = len(y_took)
        _ = len(task_secs)
        u0 = u1
    if placing:
        var whole = responses_ordered(plan.plans[0].route, parts_there, te_at, te_n, n, width_there,
                                      response_dtype(out_dtypes[0], plan.respond == MEMBER_OP_PREDICT and (classifier or multi_cls)))
        var into = MutPointer[MemberHandoff, MutUntrackedOrigin](unsafe_from_address=dst)
        swap(into[], whole)  # (the caller's from here on; `whole` is its empty one)
        parts_there.clear()
    _ = len(out_dtypes)
    _ = len(out_widths)
    _ = len(ops)
    _ = len(log_bytes)  # read through `logs_at` by every wave above
    _ = len(rows_route)
    _ = len(pair_x)  # (lane w1001) a precomputed matrix's blocks and the sides' row weights
    _ = len(side_w)
    _ = len(side_x)  # the blocks were read through every wave above
    _ = len(side_slots)  # (and the slots: each goes when this list does)
    _ = len(fold_y)  # (y IN A HAND-OFF SLOT: the folds' and the sides' targets, read by every wave above)
    _ = len(fold_w)  # (and the row weights in one)
    _ = len(side_wt)
    _ = len(side_w_home)
    _ = len(w_word)
    _ = len(side_truth)
    _ = len(side_home)
    _ = len(side_laid)
    _ = len(train_laid)
    _ = len(side_y)
    _ = len(y_dst)
    _ = len(x_at)
    _ = len(side_start)
    _ = len(fold_held)  # the folds' held classes and re-coded codes, read by every wave above
    _ = len(fold_block)
    _ = len(unread)
    _ = len(score_held)
    _ = len(own_codes)  # read through `fit_y` by every wave above
    _ = len(below_codes)  # read through `score_y` by every wave above
    _ = len(mheld)  # (lane mf-tail5) the multi-output folds' held classes, read by every wave
    _ = len(mlack)
    _ = len(dst_counts)
    _ = len(held_addr)
    _ = len(held_count)
    _ = len(side_truths)
    _ = len(fold_handed)  # read through their addresses by the fits of every wave above
    _ = sides_there^  # read by the metric programs of every wave above
    _ = len(side_rows)
    _ = len(side_count)
    _ = len(alias_of)
    _ = len(y_own)
    _ = len(fold_rows)
    _ = len(fold_counts)
    _ = len(columns)
    if plan.tolerate and units > 0 and len(res.fit_failed) == units:
        # LANE w3f3-b: every fit failed under a numeric error_score: scikit-
        # learn raises, before its tables and its refit (sklearn 1.9
        # model_selection/_validation.py `_warn_or_raise_about_fit_failures`)
        _drop_kept(plan, res, warned)
        raise Error(msel_all_fits_failed_words(units, res.fit_failed))
    # 5. The tables, per scorer; the best by the refit scorer.
    if plan.refit_scorer < 0 or plan.refit_scorer >= nsc:
        _drop_kept(plan, res, warned)
        raise Error("mojolearn: internal error (please report it): the refit scorer is not one of the search's scorers")
    for j in range(nsc):  # driver-loop: over the scorers (their tables)
        var rows_test = List[List[Float64]](capacity=m)
        var rows_train = List[List[Float64]](capacity=m)
        for c in range(m):  # driver-loop: over the candidates (their fold scores)
            var row = List[Float64](capacity=used)
            var row_train = List[Float64](capacity=used)
            for f in range(used):  # small-loop(one candidate's folds)
                row.append(test[j * units + c * used + f])
                row_train.append(train[j * units + c * used + f])
            rows_test.append(row^)
            rows_train.append(row_train^)
        var means = msel_row_means(rows_test)
        res.scorer_stds.append(msel_row_stds(rows_test, means))
        res.scorer_ranks.append(msel_rank_scores(means))
        if plan.return_train:
            res.scorer_train_means.append(msel_row_means(rows_train))
        else:
            res.scorer_train_means.append(List[Float64]())
        res.scorer_means.append(means^)
        res.scorer_test.append(rows_test^)
        res.scorer_train.append(rows_train^)
    var r = plan.refit_scorer
    res.test = res.scorer_test[r].copy()
    res.train = res.scorer_train[r].copy()
    res.means = res.scorer_means[r].copy()
    res.stds = res.scorer_stds[r].copy()
    res.ranks = res.scorer_ranks[r].copy()
    res.train_means = res.scorer_train_means[r].copy()
    _ = len(tr_at)  # keep-alive: the fold-mark closures read it through tr_at_at / mtr_at
    _ = len(fold_cut)  # keep-alive: every fold's fits read their steps' row weights there (named by `fold_told`'s words)
    _ = len(fold_ids)  # keep-alive: and the group ids of the searches below, and their steps' arrays cut to the fold
    res.best = msel_rank_best(res.ranks)
    res.best_score = res.means[res.best]
    # 6. The refit of the best on every row (a set of one).
    if plan.refit:
        var refused_best = _refused_word(plan.masks[res.best])
        if refused_best >= 0:
            # lane mf-rows8b: the best is a refused candidate (an error_score
            # above every other mean): scikit-learn's refit fit raises its words
            _drop_kept(plan, res, warned)
            raise Error(plan.label_words[refused_best].copy() if refused_best < len(plan.label_words)
                        else String("mojolearn: internal error (please report it): a refused candidate's words are missing"))
        if x_unproven and (plan.masks[res.best] & MEMBER_CAN_TEST_ROWS) == 0:
            # WHO REFUSES A NON-FINITE FOLD: the refit reads every row of an
            # X that holds a NaN or an infinity: its fit raises the words
            _drop_kept(plan, res, warned)
            raise Error(plan.x_refusal.copy())
        var best = plan.plans[res.best].copy()
        if res.best < len(plan.seeded_refit):
            plan.seeded_refit[res.best].apply(best)  # THE SEED OF EVERY FIT: the refit's, drawn after every fold's
        if plan.valued and best.family == MEMBER_FAMILY_ENSEMBLE:
            meta_values_tell(best, plan.values)
        if tells and plan.told[res.best] != UInt8(0):
            meta_kept_tell(best, plan.told_kept)  # (every row: where -1 stands among y's own classes)
        if semi and plan.held_tells and _asks_held(best):
            meta_held_tell(best, k, plan.mark, plan.kept)
        elif len(plan.places) == y_cols and says and _asks_held(best):
            meta_held_tell(best, 0, y_cols, meta_output_places(plan.places))  # (every row: as this fit was told)
        if stepped:
            meta_steps_tell(best, plan.step_weights)  # (every row's)
        best.classes = fit_k
        best.class_counts = plan.class_counts.copy()
        var mask = plan.masks[res.best]
        var run = MemberSetRun(laid_x, n, d, y_dtype, MEMBER_I32)
        run.steps = plan.steps
        run.form = plan.form
        run.cap = plan.cap
        run.y_cols = y_cols
        run.scope = plan.scope
        # lane w965: a frozen classifier's classes need not be y's: no cover pass (it refused every such refit)
        # (y IN A HAND-OFF SLOT: every row's codes, each class of which the door that coded them found: no host cover pass)
        run.skip_lacking = keeps or len(plan.kept) > 0 or y_there
        run.add(best^, fit_y, plan.weights, 0, 0, 0, 0,
                UInt8(1) if (mask & MEMBER_CAN_TEST_ROWS) != 0 else UInt8(0),
                UInt8(1) if (mask & MEMBER_BORROWS_FIT) != 0 else UInt8(0), _set_word(mask))
        if plan.given != 0 and not classifier and (mask & MEMBER_READS_Y_GIVEN) != 0:
            run.given_target(plan.given, plan.given_dtype)
        var whole = FoldHanded()  # (every row's: the keywords as they were given)
        if handing:
            whole.fill(plan.views, plan.arrays, List[Int32](), n, List[Int32]())
            run.hand(Int(Pointer(to=whole)))
        var resident_refit = rows_route[res.best] == SEARCH_ROWS_RESIDENT
        if resident_refit:
            run.pin_tokens[0] = plan.pin  # every row: the whole X, the resident base
            run.y_pin_tokens[0] = plan.y_pin if fit_y == plan.y else 0  # THE PER-INPUT PINS: the whole target
        # lane w520-s5a: refit_time_ is the refit's fit (scikit-learn times `best_estimator_.fit` alone); two clock
        # reads once per search fit, outside every loop
        var refit_started = perf_counter_ns()
        _fit_wave(run)
        res.refit_seconds = Float64(perf_counter_ns() - refit_started) / 1e9
        _ = whole^  # read by the fit above through its address
        if resident_refit and run.pin_tokens[0] == 0:
            _note_kept(plan)
        if run.y_taken[0] != UInt8(0):
            _note_y_kept(plan)
        var first = member_set_first_failure(run)
        if first >= 0:
            var words = run.errors[first].copy()
            _refused_wave(run, first, List[List[Float64]](), res)
            member_set_run_release(run)
            _drop_kept(plan, res, warned)
            if x_unproven and meta_nonfinite_member(words)[0] >= 0:
                raise Error(plan.x_refusal.copy())
            raise Error(words)
        res.best_state = run.states[0]
        var words = List[Float64]()
        try:
            member_notices_take(run.plans[0], run.states[0], words)
        except:
            pass
        if len(words) > 0:
            res.notices.append(words^)
        run.states[0] = 0  # the caller owns the refit state
        _ = len(unread)  # read through `fit_y` by the refit
        _ = len(own_codes)
        _ = len(below_codes)  # (kept as long as the fits' own)
        _ = fit_there.given()  # (and the slot of the fits' codes)
        member_set_run_release(run)
    _ = len(whole_there)  # (the refit too read the whole X through its address)
    return res^


# ---------------------------------------------------------------- THE TARGETS (lane typed-core-L8 waves 4h, 5)
#: permutation_test_score's permuted targets in ONE plan: the caller's descriptor (core/member_abi.mojo
#: `MemberCall.targets`), MSEL_TARGETS_WORDS Int words:
#: - COUNT: the target count P (the permutations); N: the rows n (the plan's).
#: - SEED: the permutations' counter seed (bindings/msel_common_door.mojo `MselRng.seed`, its 64 bits as an Int).
#:   Target t is drawn ON DEMAND, by the program the door ran for permutation t (`_target_rows`): one `permute`
#:   stage of draw t (no groups), or the m groups' `permute` stages of draws t * m .. t * m + m - 1 in group order,
#:   `group_take` and `gather_i32` (groups). Draw k of the seed is `MselCounterRng(seed, k)`: the order the door's
#:   one `MselRng` consumed them, permutation-major. Only one target's rows exist at a time (O(n) memory).
#: - ROUTE: the address of the caller's `MselSplitRoute` (core/msel_split_plan_run.mojo; the x_metrics program
#:   runner the door's own draws ran on, `msel_split_route`), kept alive by the caller through the call.
#: - MEANS: the address of the P float64 means the RUN writes (each target's mean test score, `msel_row_means`
#:   as the door's `_mean_test` took it).
#: - GROUPS: m, the group count (0: no groups), then GROUP_KEY / GROUP_ORDER / GROUP_OFFSETS / GROUP_INVERSE:
#:   int32 words of the door's `_group_order` (each row's sorted-order group code; the rows in group order; the
#:   m + 1 group offsets; each row's position in group order), n, n, m + 1 and n words.
#: - SPEC: the address of the caller's `MselSplitSpec` (core/msel_split_spec_run.mojo, read once by UNPACK
#:   from the splitter the door resolved), whose folds each target redraws over its own target
#:   (`msel_spec_sides`, the public split door's plans and fill), or 0: every target is searched over the plan's
#:   own folds (a splitter whose folds do not read y).
#: - SEEDS: the address of P Int words, target t's splitter seed bits (an unseeded splitter: the door drew one
#:   seed per permutation, as each permutation's split drew its own), or 0: the spec's own seed for every target.
comptime MSEL_TARGETS_COUNT = 0
comptime MSEL_TARGETS_N = 1
comptime MSEL_TARGETS_SEED = 2
comptime MSEL_TARGETS_ROUTE = 3
comptime MSEL_TARGETS_MEANS = 4
comptime MSEL_TARGETS_GROUPS = 5
comptime MSEL_TARGETS_GROUP_KEY = 6
comptime MSEL_TARGETS_GROUP_ORDER = 7
comptime MSEL_TARGETS_GROUP_OFFSETS = 8
comptime MSEL_TARGETS_GROUP_INVERSE = 9
comptime MSEL_TARGETS_SPEC = 10
comptime MSEL_TARGETS_SEEDS = 11
#: - Y_PIN (audit A8): a pin token (one reference the caller took, `member_pin_take`) the RUN offers as each
#:   target's y pin on the RESIDENT route, so a member keeps that target's y resident once for every fold of the
#:   target, as the old door's per-permutation carrier offered its own y's pin; 0: none (no scope). The RUN drops
#:   that copy from every cache of the scope when the target's search ends, returned or raised
#:   (`arena_scope_release`, `arena_cache_drop`'s rule: unlinked first and never linked again, since the buffer is
#:   rewritten for the next target and freed when the RUN returns, and the lent reference does not own it), so the
#:   reference is back with the caller after each target and the caller returns it once. A free that failed is
#:   raised after the target's search (audit AM; it was linked again and kept the reference, Y_KEPT).
comptime MSEL_TARGETS_Y_PIN = 12
comptime MSEL_TARGETS_WORDS = 13


def _target_rows(route: MselSplitRoute, seed: UInt64, t: Int, n: Int, groups: Int, key: Int, order: Int,
                 offsets: Int, inverse: Int, dst: Int) raises:
    """Target t's n int32 row numbers into `dst` (target t's row i is base row dst[i]): the program the door ran
    for permutation t, on the same runner (THE TARGETS, module note). Without groups: draw t's `permute` stage
    (the rows `MselRng.permutation_rows` gave, read as the stage's int32 words, not widened). With m groups: each
    group's draw at its offset, in group order (draws t * m ..), `group_take`, and the rows put back in row order by
    `gather_i32` over the inverse (the words `take_rows64` gave, read as int32)."""
    var prog = MselProg()
    var out: Int
    if groups == 0:
        var rng = MselCounterRng(seed, UInt64(t))
        out = msel_permute_stage(rng, prog.plan, n)
    else:
        var k = prog.put_i32(key, n)
        var ordr = prog.put_i32(order, n)
        var off = prog.put_i32(offsets, groups + 1)
        var inv = prog.put_i32(inverse, n)
        var rng = MselCounterRng(seed, UInt64(t) * UInt64(groups))
        var bounds = _I32P(unsafe_from_address=offsets)
        var draws = prog.alloc(max(n, 1))
        var at = 0
        for g in range(groups):  # driver-loop: over groups (one permute stage each, all in one program)
            var size = Int(bounds[unsafe_offset=g + 1]) - Int(bounds[unsafe_offset=g])
            var s = rng.salt()
            prog.stage("permute", 1, [size, draws + at, msel_split_signed32(s), msel_split_signed32(s >> 32)])
            at += size
        var src = prog.alloc(max(n, 1))
        out = prog.alloc(max(n, 1))
        prog.stage("group_take", n, [k, ordr, off, draws, src])
        prog.stage("gather_i32", n, [src, inv, out])
    _ = prog.want(out, n)
    var arena = msel_prog_run(route, prog)
    unsafe_memcpy(dest=_I32P(unsafe_from_address=dst), src=_I32P(unsafe_from_address=arena.base() + 4 * out),
                  count=n)
    _ = arena^  # the copy above read the arena's words through its address
    _ = prog^


def _gather_rows(src: Int, rows: Int, count: Int, width: Int, dst: Int):
    """`_gather_words` of `count` rows split over the host's workers (contiguous row spans; each task writes its
    own span)."""
    if count <= 0:
        return
    var tasks = host_predict_task_count_work(count, count * width)
    var chunk = host_predict_chunk(count, tasks)

    def _span(task: Int) {imm src, imm rows, imm count, imm width, imm dst, imm chunk}:
        var lo = task * chunk
        var hi = min(lo + chunk, count)
        if lo >= hi:
            return
        _gather_words(src, rows + 4 * lo, hi - lo, width, dst + 4 * lo * width)

    host_parallelize(_span, tasks)


def _target_y_release(scope: Int, y_at: Int, n: Int) -> String:
    """THE TARGETS' Y PIN (module note, Y_PIN): drop the target's resident y copies (`y_at`, n words, the key every
    member that caches y uses: core/forest_member_run.mojo `_scope_y_word` (y.rows words), core/member_fold_x.mojo
    `member_fold_column_open` (rows x cols x 4-byte words: n for the RUN's one-column 4-byte target)) from every
    cache of `scope`. No entry is left whatever happens (`arena_scope_release` unlinks before it frees); the answer
    is the first failed free's words (empty: none). The entries' pins are the caller's one lent reference, back with
    it: nothing to unpin here. Never raises: it runs on the target's every exit."""
    try:
        var released = arena_scope_release(scope, y_at, n)
        return released.failure
    except error:
        return String(error)


def _target_search(plan: MselSearchPlan, y_at: Int, n: Int, mut warned: MselSearchResult) raises -> MselSearchResult:
    """One target's whole search; its resident y copies dropped on every exit (`_target_y_release`), after every
    unit of the search has joined (`msel_search_run_told` returns or raises only then). The search's own error stays in
    charge; a failed free after a search that returned is raised in the store's words, as a scope close raises it
    (bindings/arena_cache_release_door.mojo). `warned`: a refused search's warnings."""
    if plan.y_pin == 0:
        return msel_search_run_told(plan, warned)
    var failure = String("")
    try:
        var res = msel_search_run_told(plan, warned)
        failure = _target_y_release(plan.scope, y_at, n)
        if failure.byte_length() == 0:
            return res^
    except error:
        _ = _target_y_release(plan.scope, y_at, n)  # only the search raises in this block
        raise error^
    raise Error(failure)


def msel_search_run_targets(mut plan: MselSearchPlan, targets: Int, mut fits: List[Int],
                            mut fit_failed: List[List[String]], mut score_failed: List[List[String]],
                            mut notices: List[List[List[Float64]]], mut failure: String) raises:
    """THE TARGETS (module note above): after the plan's own search, each permuted target searched by the same
    candidates in the same order, one after another: its rows drawn natively on demand (`_target_rows`), its
    target the base target's rows gathered (`_gather_rows`: the classifier's codes or the regressor's float32
    words, and the given y beside it), searched over the plan's folds or the folds the caller's splitter draws
    over that target (`msel_spec_sides`, the door's split of the permuted y). One whole search per target, as the
    door's per-permutation carrier ran it (lane mf-msel5c `_mean_test`), with no PACK, UNPACK or carrier between
    them. Per target the caller's lists get one entry each, in target order: its fits' count (`fits`: candidates
    x folds, the "out of a total of" count), its failed fits' and failed scores' words, and its notices (the
    splitter's least-populated-class notice first, as the door warned when it split, then the units' notices,
    whose MEMBER_NOTICE_SCORE_FAILED index that target's own `score_failed` list). The plan's target and fold
    fields are restored before it returns, on every path.
    THE DEFERRED TARGET ERROR (audit AM, second run): a target whose draw, split or search raises (every fit
    failed, an empty fold, ...) ends the loop; its words go to `failure` (empty: every target searched), its
    entry keeps the notices it had made (its splitter's, as the door warned when it split before the failing
    carrier ran, then those of the refused search's units) with no fits, and the caller's PACK raises every earlier warning, then these words, as the old
    door raised each permutation's warnings before the next one's error. Nothing is added on the succeeding path
    (the entry is the one list per target it always was, made before the target instead of after it)."""
    var w = _IntP(unsafe_from_address=targets)
    var count = w[unsafe_offset=MSEL_TARGETS_COUNT]
    var n = w[unsafe_offset=MSEL_TARGETS_N]
    var groups_m = w[unsafe_offset=MSEL_TARGETS_GROUPS]
    # Y IN A HAND-OFF SLOT (lane w1090i; `plan.y` below 0, its word): each permuted target is one row gather of that slot into
    # a slot of its own, by the drawn row numbers alone, and its search reads that one as the base target's read y's
    var y_there = plan.y < 0
    if (count < 0 or n != plan.rows or n < 1 or max(plan.y_cols, 1) != 1 or plan.y == 0 or (y_there and plan.given != 0)
            or w[unsafe_offset=MSEL_TARGETS_ROUTE] == 0 or (count > 0 and w[unsafe_offset=MSEL_TARGETS_MEANS] == 0) or groups_m < 0
            or (groups_m > 0 and (w[unsafe_offset=MSEL_TARGETS_GROUP_KEY] == 0 or w[unsafe_offset=MSEL_TARGETS_GROUP_ORDER] == 0
                                  or w[unsafe_offset=MSEL_TARGETS_GROUP_OFFSETS] == 0 or w[unsafe_offset=MSEL_TARGETS_GROUP_INVERSE] == 0))):
        raise Error("RuntimeError: search targets invariant: a malformed targets descriptor (a 1-D target of the"
                    + " plan's rows, the program route, the means and, with groups, the group order are required)")
    if count == 0:
        return
    var route = MutPointer[MselSplitRoute, MutUntrackedOrigin](unsafe_from_address=w[unsafe_offset=MSEL_TARGETS_ROUTE])[]
    var seed = UInt64(w[unsafe_offset=MSEL_TARGETS_SEED])
    var means = _F64P(unsafe_from_address=w[unsafe_offset=MSEL_TARGETS_MEANS])
    var spec_at = w[unsafe_offset=MSEL_TARGETS_SPEC]
    var seeds_at = w[unsafe_offset=MSEL_TARGETS_SEEDS]
    var spec = MselSplitSpec()
    var split_groups = MselGroupCodes()
    if spec_at != 0:
        spec = MutPointer[MselSplitSpec, MutUntrackedOrigin](unsafe_from_address=spec_at)[].copy()
        if groups_m > 0 and msel_spec_grouped(spec.kind):
            # the splitter's groups: the door's sorted-order group codes, encoded once for every target
            split_groups = msel_group_codes_run(w[unsafe_offset=MSEL_TARGETS_GROUP_KEY], False, n)
    var base_y = plan.y
    var base_given = plan.given
    var base_pin = plan.y_pin
    var base_kept = plan.y_kept_at
    var base_splits = plan.n_splits
    var base_tr_at = plan.fold_train_at.copy()
    var base_tr_n = plan.fold_train_n.copy()
    var base_te_at = plan.fold_test_at.copy()
    var base_te_n = plan.fold_test_n.copy()
    # 8-byte given words (MEMBER_F64 / MEMBER_I64) are two 4-byte words a row
    var given_width = 0 if base_given == 0 else (1 if plan.given_dtype == MEMBER_I32 else 2)
    # ONE buffer each for the whole call, rewritten per target (so never offered as a pin: THE PER-INPUT PINS):
    # the target's rows, its target and its given y, O(n) memory whatever the target count.
    var rows_t = List[Int32](length=n, fill=Int32(0))
    var y_t = List[Int32](length=1 if y_there else n, fill=Int32(0))
    var given_t = List[Int32](length=max(n * given_width, 1), fill=Int32(0))
    var rows_at = Int(rows_t.unsafe_ptr())
    var y_at = Int(y_t.unsafe_ptr())
    var given_at = Int(given_t.unsafe_ptr())
    plan.keep = False
    plan.indices = False
    plan.respond = -1
    plan.refit = False
    # THE TARGETS' Y PIN (Y_PIN): offered only inside a scope with X's pin, as the base target's own pin is
    # (core/ensemble_member.mojo `_fit_search`); every target's copy is dropped when its search ends.
    # (a target in a slot offers none: it is on the device already)
    plan.y_pin = (w[unsafe_offset=MSEL_TARGETS_Y_PIN]
                  if plan.scope != MEMBER_SCOPE_NONE and plan.pin != 0 and not y_there else 0)
    plan.y_kept_at = 0
    plan.y = y_at
    var base_fit_y = plan.fit_y
    plan.fit_y = 0  # (each target's own: `_own_codes`)
    if given_width > 0:
        plan.given = given_at
    var warned = MselSearchResult()  # (written by a target's search that refuses, which ends the loop)
    try:
        try:
            for t in range(count):  # driver-loop: over the targets (each one whole search over its folds)
                _target_rows(route, seed, t, n, groups_m, w[unsafe_offset=MSEL_TARGETS_GROUP_KEY], w[unsafe_offset=MSEL_TARGETS_GROUP_ORDER],
                             w[unsafe_offset=MSEL_TARGETS_GROUP_OFFSETS], w[unsafe_offset=MSEL_TARGETS_GROUP_INVERSE], rows_at)
                var target_there = HandedSlot()  # (this target's slot: freed when its search is done)
                if y_there:
                    target_there.slot = member_slot_drawn(plan.plans[0].route, base_y, n, 1, rows_at, n, 0, 0, False)
                    y_at = target_there.word()
                    plan.y = y_at
                else:
                    _gather_rows(base_y, rows_at, n, 1, y_at)
                if given_width > 0:
                    _gather_rows(base_given, rows_at, n, given_width, given_at)
                # this target's notices entry, made first (the same one list per target): a target that raises
                # keeps the splitter notices it made (THE DEFERRED TARGET ERROR)
                notices.append(List[List[Float64]]())
                ref own = notices[len(notices) - 1]  # nothing else appends to `notices` until the next target
                # the target's own folds (kept alive through its search: the plan reads them by their addresses)
                var tr32 = List[List[Int32]]()
                var te32 = List[List[Int32]]()
                if spec_at != 0:
                    if seeds_at != 0:
                        spec.seed = MselSeed(UInt64(_IntP(unsafe_from_address=seeds_at)[unsafe_offset=t]), False)
                    var sides: MselSides
                    if plan.classes > 0:
                        sides = msel_spec_sides(spec, n, y_at, plan.classes, split_groups)
                    else:
                        sides = msel_spec_sides_targets(spec, n, y_at, given_at if given_width > 0 else 0,
                                                        plan.given_dtype, split_groups)
                    for q in range(len(sides.least)):  # small-loop(one notice per splitter warning)
                        var words = List[Float64]()
                        member_notice_add(words, MEMBER_NOTICE_SPLIT_LEAST, Float64(sides.least[q]),
                                          Float64(spec.k))
                        own.append(words^)
                    msel_sides_i32(sides, tr32, te32)
                    _ = sides.splits()  # the narrowing read the int64 sides through their addresses
                    var k = len(te32)
                    if k == 0:
                        # bindings/msel_cv_door.mojo msel_checked_folds
                        raise Error("cv must produce at least one fold")
                    plan.fold_train_at = List[Int](capacity=k)
                    plan.fold_train_n = List[Int](capacity=k)
                    plan.fold_test_at = List[Int](capacity=k)
                    plan.fold_test_n = List[Int](capacity=k)
                    for f in range(k):  # small-loop(one target's folds: their views, the door's empty-side words)
                        if len(tr32[f]) == 0:
                            raise Error("train must be a nonempty 1-D integer index array")
                        if len(te32[f]) == 0:
                            raise Error("test must be a nonempty 1-D integer index array")
                        plan.fold_train_at.append(Int(tr32[f].unsafe_ptr()))
                        plan.fold_train_n.append(len(tr32[f]))
                        plan.fold_test_at.append(Int(te32[f].unsafe_ptr()))
                        plan.fold_test_n.append(len(te32[f]))
                    plan.n_splits = k
                if len(plan.seeded) > 0:
                    # THE SEED OF EVERY FIT: this permutation's fits, after the base target's and the earlier ones'
                    plan.seeded_from = (t + 1) * plan.seeded_block
                var res = _target_search(plan, y_at, n, warned)
                _ = target_there.given()  # keep-alive: the split and the search read this target through its slot's word
                _ = len(tr32)  # keep-alive: the search read this target's folds through their addresses
                _ = len(te32)
                means[unsafe_offset=t] = res.means[0]
                fits.append(len(res.means) * res.n_splits)
                # care-classical (2026-12-08): the target's result is dropped at the end of this iteration, so its
                # word lists are MOVED out by a swap with an empty value (were `.copy()` per target and per unit
                # notice: one heap copy per notice per permutation)
                var res_fit_failed = List[String]()
                swap(res_fit_failed, res.fit_failed)
                fit_failed.append(res_fit_failed^)
                var res_score_failed = List[String]()
                swap(res_score_failed, res.score_failed)
                score_failed.append(res_score_failed^)
                for i in range(len(res.notices)):  # driver-loop: over this target's units' notices, in unit order
                    var words = List[Float64]()
                    swap(words, res.notices[i])
                    own.append(words^)
        except error:
            # THE DEFERRED TARGET ERROR (docstring): the failing target's entry keeps its notices and gets no
            # fits; its words are the caller's PACK's to raise after every earlier warning.
            failure = String(error)
            if len(notices) > len(fits):
                for i in range(len(warned.notices)):  # driver-loop: over the refused search's units' notices, in unit order
                    notices[len(notices) - 1].append(warned.notices[i].copy())
                fits.append(0)
                fit_failed.append(List[String]())
                score_failed.append(warned.score_failed.copy())
    finally:
        plan.y = base_y
        plan.fit_y = base_fit_y
        plan.given = base_given
        plan.y_pin = base_pin
        plan.y_kept_at = base_kept
        plan.n_splits = base_splits
        plan.fold_train_at = base_tr_at^
        plan.fold_train_n = base_tr_n^
        plan.fold_test_at = base_te_at^
        plan.fold_test_n = base_te_n^
    _ = len(rows_t)  # keep-alive: every target's draw and gathers wrote it through its address
    _ = len(y_t)  # keep-alive: every target's search read it through plan.y
    _ = len(given_t)  # keep-alive: read through plan.given
