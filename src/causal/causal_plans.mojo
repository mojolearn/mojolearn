# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL FAMILY'S HAND-OFF OF ADMITTED SETTINGS (lane causal, E3a META-CAUSAL, 2026-12-07; docs/plans/
C_LIBRARY_PASS3_SPEC.md 3.3, 3.5, 3.7 row CAUSAL): what the C admission of a causal estimator made by name
(ensemble/meta_admit_causal.mojo `meta_admit_causal`) decided from its named values, handed to the member's NEW
(causal/causal_member.mojo), which takes it into its state.

WHY A HAND-OFF. A causal estimator fits Mojolearn's own LogisticRegression / LinearRegression / Ridge as the linear
family's MEMBERS (causal/nuisance.mojo), each with a `MemberPlan` (its route's entries: function pointers), which
cannot travel in the float64 NEW words. The admission (C library only: it resolves routes and nested state handles)
builds them; the member (in the route rows' closure, which must not import the resolver: an import cycle) takes them
from here by the handle the admission writes into NEW word 1 (CAUSAL_W_STORE). The same form as the ENSEMBLE
family's plan store (core/ensemble_member.mojo `meta_plan_mint_with`), smaller: NEW TAKES the entry (it leaves the
store at once), so a state's settings live in its member slot and its FREE has nothing here to release.

WHAT IS HANDED OVER (`CausalNested`):
  logit     the propensity model's fit arguments and its admitted LogisticRegression member (IPWEstimator's
            propensity_model, DRLearner's model_propensity, XLearner's propensity_model, the propensity model's own
            parameters), as the door's `logit_spec` + `logit_member` made them (bindings/causal_unpack.mojo:203-232,
            bindings/causal_members_unpack.mojo:97-119)
  regs      the outcome models (CAUSAL_REG_*): DRLearner's model_regression and its final least-squares model, the
            meta-learners' models (control, treated) and the X-learner's cate_models, as `linear_spec` +
            `linear_member` made them (bindings/causal_unpack.mojo:235-250, causal_members_unpack.mojo:153-168)
  refusals  the door's refusal of each constructor field it reads at fit (CAUSAL_R_*; "" none), in the door's words:
            the member raises each at the point of the fit where the door reads that field, so a C fit refuses in the
            same order and words as the Python fit (an admission never refuses what Python accepts at construction)

LIFETIME. `CausalPlans.mint` (the admission, once per construction) and `CausalPlans.take` (the member's NEW,
once) or `CausalPlans.release` (an admission or a NEW that failed before taking). The store is one process slot by
name with its own lock (core/handoff_store.mojo, the shared code: lane seams, 2026-12-10, moved it there unchanged in
behaviour, so this module holds only the family's words and types and the admission in ensemble/ reads it without
linking a store of the causal family); entries are reused through a free list. SECOND BINARY: two C libraries in one
process (a CPU and a GPU column) share the slot by name, same source and layout; an entry is taken by the library
whose admission minted it (its handle is in that library's state's words), so each library reads only the plans it
made.

Cost (AGENTS.md "Care"): one locked append or pop per construction; nothing per call, fit or row. Serial by nature.
"""
from core.handoff_store import HandoffStore
from core.nested_regressor import nested_regressor_close
from core.nested_start import nested_start_drop
from causal.causal_words import LogitSpec, LinearSpec, REG_OLS

#: The classes of the CAUSAL family (core/schema/causal.json "kind").
comptime CAUSAL_KIND_PROPENSITY = 0   # LogisticRegressionPropensityModel
comptime CAUSAL_KIND_IPW = 1          # IPWEstimator
comptime CAUSAL_KIND_DR = 2           # DRLearner
comptime CAUSAL_KIND_MATCH = 3        # NearestNeighborMatch
comptime CAUSAL_KIND_S = 4            # SLearner
comptime CAUSAL_KIND_T = 5            # TLearner
comptime CAUSAL_KIND_X = 6            # XLearner

#: THE NEW WORDS (the schema's "words"; every word after 0 is written by the admission, ensemble/meta_admit_causal.mojo):
#: [0] the kind, [1] the admitted settings' handle (`CausalPlans.mint`), then per class:
comptime CAUSAL_W_KIND = 0
comptime CAUSAL_W_STORE = 1
#: LogisticRegressionPropensityModel: [2] fit_intercept (predict's), [3] [4] clip_bounds
comptime CAUSAL_W_P_INTERCEPT = 2
comptime CAUSAL_W_P_CLIP = 3
comptime CAUSAL_WORDS_PROPENSITY = 5
#: IPWEstimator: [2] estimand (EST_*), [3] weighting (W_*), [4] alpha, [5] [6] clip_bounds, [7] the trimming rule
#: (TRIM_*), [8] [9] its band
comptime CAUSAL_W_IPW_ESTIMAND = 2
comptime CAUSAL_W_IPW_WEIGHTING = 3
comptime CAUSAL_W_IPW_ALPHA = 4
comptime CAUSAL_W_IPW_CLIP = 5
comptime CAUSAL_W_IPW_TRIM = 7
comptime CAUSAL_WORDS_IPW = 10
#: DRLearner: [2] cv, [3] min_propensity, [4] the fold seed, [5] the cross-fitting's iterations (mc_iters, None 1), [6] 1 when
#: mc_agg is 'median', [7] the count of `categories` (0: 'auto'), then their values, the control's first
comptime CAUSAL_W_DR_CV = 2
comptime CAUSAL_W_DR_MINP = 3
comptime CAUSAL_W_DR_SEED = 4
comptime CAUSAL_W_DR_ITERATIONS = 5
comptime CAUSAL_W_DR_MEDIAN = 6
comptime CAUSAL_W_DR_CATEGORIES = 7
comptime CAUSAL_WORDS_DR = 8
#: NearestNeighborMatch: [2] a caliper given, [3] the caliper (standard deviations), [4] replace, [5] ratio, [6] shuffle,
#: [7] the order seed
comptime CAUSAL_W_M_HAS_CALIPER = 2
comptime CAUSAL_W_M_CALIPER = 3
comptime CAUSAL_W_M_REPLACE = 4
comptime CAUSAL_W_M_RATIO = 5
comptime CAUSAL_W_M_SHUFFLE = 6
comptime CAUSAL_W_M_SEED = 7
comptime CAUSAL_WORDS_MATCH = 8
#: SLearner, TLearner, XLearner: [2] the count of `categories` (0: 'auto'), then their values, the control's first
comptime CAUSAL_W_META_CATEGORIES = 2
comptime CAUSAL_WORDS_META = 3


def causal_kind_name(kind: Int) -> String:
    """The Python class of a kind (the doors' `who`)."""
    if kind == CAUSAL_KIND_PROPENSITY:
        return "LogisticRegressionPropensityModel"
    if kind == CAUSAL_KIND_IPW:
        return "IPWEstimator"
    if kind == CAUSAL_KIND_DR:
        return "DRLearner"
    if kind == CAUSAL_KIND_MATCH:
        return "NearestNeighborMatch"
    if kind == CAUSAL_KIND_S:
        return "SLearner"
    if kind == CAUSAL_KIND_T:
        return "TLearner"
    return "XLearner"


#: The outcome models of `CausalNested.regs`.
comptime CAUSAL_REG_MODEL0 = 0   # DRLearner model_regression; SLearner overall_model; T / X models (control)
comptime CAUSAL_REG_MODEL1 = 1   # T / X models (treated)
comptime CAUSAL_REG_CATE0 = 2    # XLearner cate_models (control)
comptime CAUSAL_REG_CATE1 = 3    # XLearner cate_models (treated)
comptime CAUSAL_REG_FINAL = 4    # DRLearner's final least-squares model (always LinearRegression())
comptime CAUSAL_REGS = 5

#: The constructor fields whose refusal the door raises at fit (`CausalNested.refusals`), one code each across kinds.
comptime CAUSAL_R_SPEC = 0        # the nuisance models' classes and fit arguments (logit_spec / linear_spec)
comptime CAUSAL_R_ADMIT = 1       # the nuisance models' own admission (the leaf family's parameter checks, its route)
comptime CAUSAL_R_CLIP = 2        # clip_bounds
comptime CAUSAL_R_ESTIMAND = 3
comptime CAUSAL_R_WEIGHTING = 4
comptime CAUSAL_R_ALPHA = 5
comptime CAUSAL_R_TRIM = 6
comptime CAUSAL_R_CV = 7
comptime CAUSAL_R_FINAL = 8       # DRLearner model_final
comptime CAUSAL_R_FEATURIZER = 9
comptime CAUSAL_R_MC = 10         # DRLearner mc_iters
comptime CAUSAL_R_CATEGORIES = 11
comptime CAUSAL_R_MINP = 12       # DRLearner min_propensity
comptime CAUSAL_R_SEED = 13       # random_state
comptime CAUSAL_R_CALIPER = 14
comptime CAUSAL_R_RATIO = 15
comptime CAUSAL_R_JOBS = 16       # NearestNeighborMatch n_jobs
comptime CAUSAL_R_INTERCEPT = 17  # LogisticRegressionPropensityModel.predict's fit_intercept (bool(): never refuses)
comptime CAUSAL_REFUSALS = 18


def causal_reg_of(arm: Int, cate: Bool) -> Int:
    """The `regs` slot of a T- or an X-learner's outcome model (or, `cate`, effect model) of one value of the treatment: the
    first two keep CAUSAL_REG_*'s, each later one takes two more after them (made for a list of models alone)."""
    if arm < 2:
        return (CAUSAL_REG_CATE0 if cate else CAUSAL_REG_MODEL0) + arm
    return CAUSAL_REGS + 2 * (arm - 2) + (1 if cate else 0)


#: the places of `CausalNested.given`
comptime CAUSAL_GIVEN_PROPENSITY = 0


def given_at(reg: Int) -> Int:
    return 1 + reg


struct CausalNested(Copyable, Movable, Defaultable):
    """One causal estimator's admitted settings (module note). The defaults are the door's for a None model:
    LogisticRegression() and LinearRegression(), not yet admitted (`plan.family` -1)."""
    var logit: LogitSpec
    var regs: List[LinearSpec]
    var refusals: List[String]
    # DRLearner's model_final and featurizer (causal/final_model.mojo): the handles of the clones the learner owns, 0 none.
    # The state's FREE closes them, or the admission's release when no state took these settings; a copy names the same ones
    var final: Int
    var featurizer: Int
    # how many estimators a T- or an X-learner's models (or cate_models) lists, one an arm; 0: one estimator for every arm
    var listed: Int
    # MODELS OF ANY CLASS (causal/given_models.mojo): where a nuisance or outcome model is not the linear family's own, the
    # learner's unfitted copy of every one it has (core/nested_start.mojo `nested_start_open`), the linear ones too: the
    # propensity's at CAUSAL_GIVEN_PROPENSITY, `regs[r]`'s at `given_at(r)`, 0 where the learner has none. Empty: every
    # model is a linear member, `logit` and `regs`. Held and let go as `final` is closed (`let_go`)
    var given: List[Int]
    # a meta-learner's allow_missing: a NaN in X is a missing value, which its models take or refuse (an infinity is refused)
    var missing: Bool

    def __init__(out self):
        self.given = List[Int]()
        self.missing = False
        self.listed = 0
        self.final = 0
        self.featurizer = 0
        self.logit = LogitSpec(1.0, 1.0e-4, 1000, True)
        self.regs = List[LinearSpec](capacity=CAUSAL_REGS)
        for _ in range(CAUSAL_REGS):  # small-loop(the five outcome-model slots, once per construction)
            self.regs.append(LinearSpec(REG_OLS, 0.0, True))
        self.refusals = List[String](length=CAUSAL_REFUSALS, fill=String(""))

    def reg(self, arm: Int, cate: Bool) -> Int:
        """The slot of an arm's outcome (or, `cate`, effect) model: its own, or past those listed the one estimator of every
        arm."""
        var at = causal_reg_of(arm, cate)
        return at if at < len(self.regs) else causal_reg_of(1, cate)

    def nests(self) -> Bool:
        """Whether the learner's models are fitted as nested estimators (`given`)."""
        return len(self.given) > 0

    def let_go(self):
        """The estimators these settings hold, let go: by the state's FREE, or where no state took them. Never raises."""
        if self.final != 0:
            nested_regressor_close(self.final)
        if self.featurizer != 0:
            nested_regressor_close(self.featurizer)
        for m in range(len(self.given)):  # small-loop(the learner's few models)
            nested_start_drop(self.given[m])

    def refused(self, field: Int) raises:
        """Raise the door's refusal of `field` when it has one (the door reads that field here)."""
        if field >= 0 and field < len(self.refusals) and self.refusals[field].byte_length() > 0:
            raise Error(self.refusals[field])


# THE STORE (lane seams, 2026-12-10): the shared hand-off store of core/handoff_store.mojo over `CausalNested`, the
# mint / take / release of the deleted `causal_plans_mint` / `causal_plans_take` / `causal_plans_release` with the same
# handles and the same words. Name V3 with version 3: the slot's value type is now the shared HandoffTable (the same
# fields), so the name and version move together (core/shared_slot.mojo THE RULE, tools/ops/check_hand_numbers.py). V4 (lane
# w1061): `final`, `featurizer` and `listed`.
comptime _FULL = "RuntimeError: mojolearn core: too many causal estimators being made at once"
comptime _GONE = (
    "RuntimeError: mojolearn core: a causal estimator's admitted settings were released or never made"
    " (make it by name through the C library: mojolearn_estimator_new_named)"
)
# V5 (follow-up w1073b): `given`. V6 (lane w1445): `missing`, and the refusal codes past it one lower.
comptime CausalPlans = HandoffStore[CausalNested, "MojolearnCausalNestedPlansV6", 6, _FULL, _GONE]
