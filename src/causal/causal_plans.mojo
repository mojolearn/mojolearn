# SPDX-License-Identifier: Apache-2.0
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

LIFETIME. `causal_plans_mint` (the admission, once per construction) and `causal_plans_take` (the member's NEW,
once) or `causal_plans_release` (an admission or a NEW that failed before taking). The store is one process slot by
name with its own lock (core/shared_slot.mojo); entries are reused through a free list. SECOND BINARY: two C
libraries in one process (a CPU and a GPU column) share the slot by name, same source and layout; an entry is taken
by the library whose admission minted it (its handle is in that library's state's words), so each library reads
only the plans it made.

Cost (AGENTS.md "Care"): one locked append or pop per construction; nothing per call, fit or row. Serial by nature.
"""
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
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
#: [0] the kind, [1] the admitted settings' handle (causal_plans_mint), then per class:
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
#: DRLearner: [2] cv, [3] min_propensity, [4] the fold seed
comptime CAUSAL_W_DR_CV = 2
comptime CAUSAL_W_DR_MINP = 3
comptime CAUSAL_W_DR_SEED = 4
comptime CAUSAL_WORDS_DR = 5
#: NearestNeighborMatch: [2] a caliper given, [3] the caliper (standard deviations), [4] replace, [5] ratio, [6] shuffle,
#: [7] the order seed
comptime CAUSAL_W_M_HAS_CALIPER = 2
comptime CAUSAL_W_M_CALIPER = 3
comptime CAUSAL_W_M_REPLACE = 4
comptime CAUSAL_W_M_RATIO = 5
comptime CAUSAL_W_M_SHUFFLE = 6
comptime CAUSAL_W_M_SEED = 7
comptime CAUSAL_WORDS_MATCH = 8
#: SLearner, TLearner, XLearner: the two words
comptime CAUSAL_WORDS_META = 2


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
comptime CAUSAL_R_MISSING = 14    # the meta-learners' allow_missing
comptime CAUSAL_R_CALIPER = 15
comptime CAUSAL_R_RATIO = 16
comptime CAUSAL_R_JOBS = 17       # NearestNeighborMatch n_jobs
comptime CAUSAL_R_INTERCEPT = 18  # LogisticRegressionPropensityModel.predict's fit_intercept (bool(): never refuses)
comptime CAUSAL_REFUSALS = 19


struct CausalNested(Copyable, Movable, Defaultable):
    """One causal estimator's admitted settings (module note). The defaults are the door's for a None model:
    LogisticRegression() and LinearRegression(), not yet admitted (`plan.family` -1)."""
    var logit: LogitSpec
    var regs: List[LinearSpec]
    var refusals: List[String]

    def __init__(out self):
        self.logit = LogitSpec(1.0, 1.0e-4, 1000, True)
        self.regs = List[LinearSpec](capacity=CAUSAL_REGS)
        for _ in range(CAUSAL_REGS):  # small-loop(the five outcome-model slots, once per construction)
            self.regs.append(LinearSpec(REG_OLS, 0.0, True))
        self.refusals = List[String](length=CAUSAL_REFUSALS, fill=String(""))

    def refused(self, field: Int) raises:
        """Raise the door's refusal of `field` when it has one (the door reads that field here)."""
        if field >= 0 and field < len(self.refusals) and self.refusals[field].byte_length() > 0:
            raise Error(self.refusals[field])


struct _PlanEntry(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var nested: CausalNested

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.nested = CausalNested()


struct CausalPlanStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var entries: List[_PlanEntry]
    var free: List[Int]

    def __init__(out self):
        # side-effect-free even when the process slot's initializers race (core/shared_slot.mojo FIRST CREATION)
        self.synchronization = List[Int64](length=2, fill=0)
        self.entries = List[_PlanEntry]()
        self.free = List[Int]()


# Name V2 with version 2 (lane lock-fix2, 2026-12-10): the name said V1 at version 2; they move together
# (core/shared_slot.mojo THE RULE, tools/ops/check_hand_numbers.py). Layout unchanged.
comptime _STORE = SharedSlot[CausalPlanStore, "MojolearnCausalNestedPlansV2", 2]
#: the entry field of a handle (generation * _SPAN + index + 1): a handle stays below 2^53, exact in a float64 word
comptime _SPAN = 1048576


def causal_plans_mint(var nested: CausalNested) raises -> Int:
    """Keep `nested` until a NEW takes it; its handle (never 0). Once per construction (locked)."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if len(store[].entries) >= _SPAN - 1:
                raise Error("RuntimeError: mojolearn core: too many causal estimators being made at once")
            store[].entries.append(_PlanEntry())
            index = len(store[].entries) - 1
        ref entry = store[].entries[index]
        entry.generation += 1
        if entry.generation >= 1 << 30:
            entry.generation = 1
        entry.live = True
        swap(entry.nested, nested)  # moved in by swap (AGENTS.md part 6: never a nested field moved out with ^)
        return entry.generation * _SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


comptime _GONE = (
    "RuntimeError: mojolearn core: a causal estimator's admitted settings were released or never made"
    " (make it by name through the C library: mojolearn_estimator_new_named)"
)


def causal_plans_take(handle: Int) raises -> CausalNested:
    """The settings minted under `handle`, moved out; the entry is free again. Once per NEW (locked)."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _SPAN - 1
        if handle <= 0 or index < 0 or index >= len(store[].entries):
            raise Error(_GONE)
        if not store[].entries[index].live or store[].entries[index].generation != handle // _SPAN:
            raise Error(_GONE)
        var taken = CausalNested()
        swap(taken, store[].entries[index].nested)
        store[].entries[index].live = False
        store[].free.append(index)
        return taken^
    finally:
        shared_slot_unlock(lock)


def causal_plans_release(handle: Int):
    """Drop the settings minted under `handle` when no NEW will take them (a construction that failed after the
    admission). Never raises; an unknown or taken handle is left alone."""
    try:
        _ = causal_plans_take(handle)
    except:
        pass
