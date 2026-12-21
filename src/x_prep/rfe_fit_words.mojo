# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RFE FIT'S REQUEST AND RESULT TYPES (lane seams, 2026-12-10): `RfeFitPlan` and `RfeFitResult`, moved UNCHANGED out
of x_prep/prep_select_run.mojo (which imports them back), so the META member's RFE kind (ensemble/ensemble_member.mojo
`_fit_rfe`) builds the request and reads the result without importing the RFE RUN: it runs the fit through the prep
stack's seam (x_prep/seam_select_run.mojo). Pure types: fields and initializers only; imports only the floor and the
prep leaf x_prep/prep_classify_prog_run.mojo (`ClsRunPlan`)."""
from core.member_abi import MemberPlan
from core.member_set_run import MemberFitExtras
from x_prep.prep_classify_prog_run import ClsRunPlan

#: THE SELECTORS ON RFE'S BODY (lane w550-a2): the RFE kind (ensemble/ensemble_member.mojo kinds 14 / 15) serves four
#: scikit-learn classes, one body; its plan word META_RFE_MODE names which (absent: RFE).
#:   RFE_MODE_RFE         RFE: the elimination rounds, then the final fit (`rfe_fit_run`)
#:   RFE_MODE_FROM_MODEL  SelectFromModel: no elimination round; the estimator's one fit on every column is the final
#:                        estimator (estimator_), its importances (the round's export, `rfe_member_importances`) normed
#:                        and cut by x_prep/select_rule.mojo (`RfeFitPlan.threshold_*`, `norm_order`, `max_features`)
#:   RFE_MODE_CV          RFECV: per fold, the elimination rounds on the fold's training rows, each round's fitted state
#:                        scored on the fold's test rows by the search kind's scorer the moment it is fitted
#:                        (`RfeFitPlan.step_score_at`, scikit-learn's `step_score`) and freed as RFE frees it; then the
#:                        RFE run at the chosen count (ensemble/ensemble_member.mojo `_fit_rfecv`)
#:   RFE_MODE_SEQUENTIAL  SequentialFeatureSelector: greedy additions or removals, each candidate set scored by the search
#:                        kind's cross-validation (ensemble/ensemble_member.mojo `_fit_sequential`); no final estimator
comptime RFE_MODE_RFE = 0
comptime RFE_MODE_FROM_MODEL = 1
comptime RFE_MODE_CV = 2
comptime RFE_MODE_SEQUENTIAL = 3
#: SelectFromModel's threshold kinds (`RfeFitPlan.threshold_kind`; words, here so the admission names them without the
#: rule's module, x_prep/select_rule.mojo, which imports them back): a number, or scale times the mean / the median
comptime SELECT_THRESHOLD_NUMBER = 0
comptime SELECT_THRESHOLD_MEAN = 1
comptime SELECT_THRESHOLD_MEDIAN = 2
#: threshold None over an ElasticNetCV (lane w550-a2a; scikit-learn's `_calculate_threshold`, read on the FITTED
#: estimator in `_get_support_mask`): 1e-5 when the fitted l1_ratio_ isclose 1 (numpy's rtol 1e-5, atol 1e-8), else
#: the mean; decided after the fit from the estimator's SCALARS block word 2 (core/schema/xlinear.json l1_ratio_)
comptime SELECT_THRESHOLD_FITTED_L1 = 3
#: RFECV's step score (lane w550-a2a; scikit-learn's `RFE._fit(..., step_score)`): called by each elimination round
#: right after its fit, with (the caller's context word, the address of the MemberPlan the round fitted, the round's
#: fitted state, the address of its column ids as int32 words, their count); answers the round's score. A FILE-SCOPE
#: function of the caller (a thin function has one type: checks/native_tests/testsuite_base.mojo `ThreadBody`), handed
#: as the address of a value of this type. The round's state is freed by RFE's body after the call, as before, so
#: memory does not grow with the number of rounds.
comptime RfeStepScore = def(Int, Int, Int, Int, Int) thin raises -> Float64


struct RfeFitPlan(Movable):
    """RFE.fit's typed request. `member`: the rounds' member plan (the importance word set by the
    admission, `importance_word`); `run`: the selected x_prep image of the rounds' programs, `work_on` its
    `work` switch, read once at UNPACK; `x`: n x d float32 host rows; `y`: n target words (`y_dtype`:
    MEMBER_I32 class codes of `member.classes` classes, or MEMBER_F32 values); `nsel` / `step` the resolved
    counts (`rfe_select_count`, `rfe_step_count`); `block` / `squared` the importance source
    (`rfe_member_source`); `refusal` non-empty: the words the first round raises before it fits;
    `extras` the fit's extra inputs (sample weights, a held-out set); `hops` a dotted getter's forwarded-export
    words (`rfe_member_importances`; empty: the member's own block). `scope` / `pin`: the caller's
    resident scope word (negative: none) and X's pin token (0: none); `kept_at`: the address of the
    caller's Int the run writes the pin token into the moment a scope's cache takes it (0: none)."""
    var member: MemberPlan
    var run: ClsRunPlan
    var work_on: Bool
    var x: Int
    var n: Int
    var d: Int
    var y: Int
    var y_dtype: Int
    var nsel: Int
    var step: Int
    var block: Int
    var squared: Bool
    var importance_word: Bool
    var refusal: String
    var extras: MemberFitExtras
    var hops: List[Float64]
    var scope: Int
    var pin: Int
    var kept_at: Int
    # THE DEVICE ROWS ROUTE (lane mf-rfe6): `x_index` nonzero: X is a fold's rows, the n int64 row numbers at
    # `x_index` of the base at `x` (`x_base_words` float32 words, d per row), gathered on the device by each
    # round's program (`rfe_rows_gather`: the door's DeviceRows route, the same programs and gather); `pin`
    # then pins the base.
    var x_index: Int
    var x_base_words: Int
    # THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo THE RULE): round r fits `seeded[r]` (`member` with that
    # fit's seed words), the final fit `seeded[rounds]` (empty: an estimator given no stream, every fit `member`)
    var seeded: List[MemberPlan]
    # THE SELECTORS ON RFE'S BODY (lane w550-a2, RFE_MODE_* above): `mode`; SelectFromModel's threshold (its kind,
    # x_prep/select_rule.mojo SELECT_THRESHOLD_*, scale and number), norm order and max_features (-1: None); RFECV's
    # step score (`RfeStepScore` above): `step_score_at` the address of the caller's function value (0: none, RFE),
    # `step_context` its context word
    var mode: Int
    var threshold_kind: Int
    var threshold_scale: Float64
    var threshold_number: Float64
    var norm_order: Float64
    var max_features: Int
    var step_score_at: Int
    var step_context: Int

    def __init__(out self, var member: MemberPlan, run: ClsRunPlan, work_on: Bool, x: Int, n: Int, d: Int,
                 y: Int, y_dtype: Int):
        self.member = member^
        self.run = run
        self.work_on = work_on
        self.x = x
        self.n = n
        self.d = d
        self.y = y
        self.y_dtype = y_dtype
        self.nsel = 1
        self.step = 1
        self.block = 0
        self.squared = False
        self.importance_word = False
        self.refusal = String("")
        self.extras = MemberFitExtras()
        self.hops = List[Float64]()
        self.scope = -1
        self.pin = 0
        self.kept_at = 0
        self.x_index = 0
        self.x_base_words = 0
        self.seeded = List[MemberPlan]()
        self.mode = RFE_MODE_RFE
        self.threshold_kind = 0
        self.threshold_scale = 1.0
        self.threshold_number = 0.0
        self.norm_order = 1.0
        self.max_features = -1
        self.step_score_at = 0
        self.step_context = 0


struct RfeFitResult(Movable):
    """What RFE.fit publishes, typed: the float32 support (1.0 kept) and ranking words (d each), the kept
    column ids (`selected` of them, in column order), the final estimator's plan (`rfe_final_plan`) and its
    fitted state (OWNED by the caller, which packs or keeps it and frees it; it owns its fit rows), and the
    fit notices of every member fit in fit order (each round's, then the final's)."""
    var support: List[Float32]
    var ranking: List[Float32]
    var columns: List[Int32]
    var selected: Int
    var final_plan: MemberPlan
    var final_state: Int
    var notices: List[List[Float64]]
    # lane w550-a2: SelectFromModel's threshold_ (RFE_MODE_FROM_MODEL); with a step score (RFECV) each round's score
    # and its column ids, in round order (scikit-learn's step_scores_ / step_support_; the states are freed)
    var threshold: Float64
    var step_scores: List[Float64]
    var step_columns: List[List[Int32]]

    def __init__(out self):
        self.support = List[Float32]()
        self.ranking = List[Float32]()
        self.columns = List[Int32]()
        self.selected = 0
        self.final_plan = MemberPlan()
        self.final_state = 0
        self.notices = List[List[Float64]]()
        self.threshold = 0.0
        self.step_scores = List[Float64]()
        self.step_columns = List[List[Int32]]()
