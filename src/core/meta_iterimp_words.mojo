# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IterativeImputer STEPS' WORDS (audit verify-parts, 2026-12-09; lane untangle-front's OWED item 3): the type a
fitted IterativeImputer's steps are read into (`MetaIterImpSteps`), moved unchanged out of x_prep/meta_iterimp_owner.mojo,
which imports it back, so the shared digest (core/member_digest.mojo `_iterimp_steps`) reads the steps through a seam
(core/seam_verify.mojo `seam_meta_iterimp_steps`) without importing the family module. Words only: no model code."""
from core.abi.abi_core import MemberPlan
from core.member_dtypes import MEMBER_I32  # audit layer-ens: `IterImpHeldStep`'s default code type
# lane seams: II_OWNER_CAPABILITIES' bits
from core.abi.abi_core import (
    MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_NOTICES, MEMBER_CAN_IMPORT, MEMBER_IGNORES_Y,
)
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_HELD


struct IterImpHeldStep(Copyable, Movable):
    """One fitted step of a supplied estimator for transform: feature `j`,
    its neighbour list `nbl`, and the HELD member state of the step's fitted
    estimator (`plan`, `state`: bindings/member_held_door.mojo, read once
    per transform by the door's UNPACK; the estimator owns it). A
    classifier step (set by the door after construction): its ascending
    class values `classes` (empty for a regressor) and the element type of
    its predicted codes `code_dtype`.

    Moved unchanged from x_prep/iterimp_run.mojo (audit layer-ens, 2026-12-10): the Ensemble member
    (ensemble/ensemble_member.mojo) and the IterativeImputer seam (ensemble/seam_meta_iterimp.mojo, its answer) name
    the type here, not the IterativeImputer run. A type only: no code but its initializer."""
    var j: Int
    var nbl: List[Int]
    var plan: MemberPlan
    var state: Int
    var classes: List[Float32]
    var code_dtype: Int

    def __init__(out self, j: Int, var nbl: List[Int], var plan: MemberPlan, state: Int):
        self.j = j
        self.nbl = nbl^
        self.plan = plan^
        self.state = state
        self.classes = List[Float32]()
        self.code_dtype = MEMBER_I32


struct MetaIterImpSteps(Movable):
    """A FITTED C IterativeImputer's imputation steps as the C attribute `imputation_sequence_` reads them (lane
    p3-e0b; core/meta_admit_result.mojo): whether a supplied estimator fitted them (`member`; the built-in Bayesian
    ridge keeps run words, no states), its plan and schema index, and per step the feature, its neighbours, its
    state (still OWNED by this state: a reader clones it) and a classifier step's classes. Copied once per read."""
    var member: Bool
    var plan: MemberPlan
    var index: Int
    var states: List[Int]
    var features: List[Int]
    var neighbors: List[List[Int]]
    var classes: List[List[Float32]]

    def __init__(out self):
        self.member = False
        self.plan = MemberPlan()
        self.index = -1
        self.states = List[Int]()
        self.features = List[Int]()
        self.neighbors = List[List[Int]]()
        self.classes = List[List[Float32]]()


# ---------------------------------------------------------------- moved by lane seams (2026-12-10)
# Words moved UNCHANGED out of the IterativeImputer modules of the prep group so the meta admission
# (model_selection/meta_admit_select.mojo) and the META member (ensemble/ensemble_member.mojo) name them without
# importing those modules (the last rule-b edges into x_prep/meta_iterimp_owner.mojo and x_prep/meta_iterimp_run.mojo);
# each module imports them back from here.

#: (was x_prep/meta_iterimp_run.mojo) `MemberCall.param_count` of an IterativeImputer FIT or TRANSFORM whose `params`
#: is the address of its request box (`MetaIterImpFitBox` / `MetaIterImpApplyBox`): family-local to the META kinds
#: (1 was the one-program ridge's, removed by lane w1090, not reused; META_MULTI_HELD_FIT 2, META_STACK_FOLDS_FIT 3 in core/ensemble_member.mojo).
comptime META_ITERIMP_BOX = 4

# (was x_prep/meta_iterimp_owner.mojo) the owner's NEW words (core/meta_admit_select.mojo writes them)
comptime II_OWNER_KIND = 0          # META_ITERIMP
#: THE IMPUTER'S OWN ENTRY (lane w35-core, 2026-12-12): 0, or the plan store entry the imputer plan owns, holding ONE
#: nested plan, the supplied estimator's (its plans[0]), and everything that plan names: a nested meta-estimator's deep
#: copy (`owned`), a nested CV leaf's minted cv splitter spec (`specs`, triple (0, word, spec)), another library's clone
#: of a meta-estimator it made (`foreign`, pair (0, H)), a nested search's source state (`sources`). Released with the
#: plan (core/meta_words.mojo `meta_admit_handle`), deep-copied with it (`meta_plan_clone`: a holder's walk
#: `_plan_nested_meta` takes it like any nested META's entry), its pairs the imputer's own (u 0: `estimator`) for the
#: save. The owner reads the supplied estimator's CURRENT words from plans[0] (a copy's spec, nested copy and foreign
#: clone are its own), not from the admission's tail (ensemble/seam_meta_iterimp.mojo `seam_meta_iterimp_wrapped`).
comptime II_OWNER_STORE = 1
comptime II_OWNER_FAMILY = 2        # the supplied estimator's member family (-1: the built-in Bayesian ridge)
comptime II_OWNER_NESTED_KIND = 3   # its kind
comptime II_OWNER_INDEX = 4         # its schema estimator (its class name for the door's words)
comptime II_OWNER_MASK = 5          # its kind-exact capability mask (the door's `member_kind_capabilities`), II_OWNER_MASK_BITS
#: the capability bits word II_OWNER_MASK carries: those a float64 word holds exactly; word II_OWNER_MASK_HIGH the others
comptime II_OWNER_MASK_BITS = 9007199254740991  # 2^53 - 1
comptime II_OWNER_MASK_SHIFT = 53
comptime II_OWNER_MARK = 6          # missing_values is a number (1.0; `_missing_mark`)
comptime II_OWNER_MISSING = 7       # its value
comptime II_OWNER_POSTERIOR = 8     # sample_posterior (truth)
comptime II_OWNER_MAX_ITER = 9
comptime II_OWNER_TOL = 10
comptime II_OWNER_NNF = 11          # n_nearest_features (-1: None, x_prep/iterimp_run.mojo II_NONE)
comptime II_OWNER_STRATEGY = 12     # initial_strategy (IMP_* of core/prep_encode_imputer_run.mojo)
comptime II_OWNER_FILL = 13         # fill_value under 'constant' (0.0 otherwise or None)
comptime II_OWNER_ORDER = 14        # imputation_order (II_ASCENDING .. II_RANDOM)
comptime II_OWNER_SKIP = 15         # skip_complete
comptime II_OWNER_SEED_LO = 16      # random_state's 64-bit word, low and high 32 bits (`_seed64`)
comptime II_OWNER_SEED_HI = 17
comptime II_OWNER_INDICATOR = 18    # add_indicator
comptime II_OWNER_KEEP_EMPTY = 19   # keep_empty_features
comptime II_OWNER_QSELECT = 20      # the initial imputer's median by radix select (`_qselect`, fam2f's route word 4)
comptime II_OWNER_STATS = 21        # the image's blocked column statistics (`_fam & IDN_STATS_BLOCKED`, word 5)
comptime II_OWNER_WORK = 22         # the R3 work region (`xprep_r3("work")`, word 9)
comptime II_OWNER_REGION = 23       # the image's output region (`caps.has_out`: PREP_ROUTE_OUT of the route)
#: THE PER-STEP RENEW (lane w35-core, 2026-12-12): 1 when the supplied estimator is a search or a carrier of a search
#: (this library's or another's), else 0: every imputation step admits it again for that step's rows, targets and
#: classes (scikit-learn clones the estimator per step), x_prep/iterimp_run.mojo `_member_step`. A flag only (lane
#: w42-compile-fix: was the code address of the renew entry, taken inside the admission's own call cycle, which the
#: compiler refused: "function instantiation in parameter domain that recursively requires itself"); the prep stack
#: reaches the entry through the late-bound slot under II_RENEW_LATE_KEY.
comptime II_OWNER_RENEW = 24
#: The operations of the renew entry, model_selection/meta_admit_search.mojo `meta_iterimp_renew_v1` (x_prep/iterimp_run.mojo
#: `iterimp_renew_step` / `iterimp_renew_release` call them):
#: STEP: addresses [the caller's MemberPlan (assigned the step's admitted plan), the held estimator plan, the step's y
#: MemberMatrix]; ints [the imputer's own entry (II_OWNER_STORE), the step's class count (0: a regressor's targets),
#: rows, cols]. RELEASE: ints [the admitted plan's entry]. No answer word.
comptime II_RENEW_STEP = 0
comptime II_RENEW_RELEASE = 1
#: HANDED (lane w1034a): a classifier search, or a carrier of one, in a regressor's place (core/meta_words.mojo
#: META_NUMBERED), admitted for one of its fits: addresses as STEP's, y the numbers it is fitted on; ints [the state of
#: the caller's search (0 for a carrier), rows, cols, 1 when the fit hands it seeds of its own (else 0)].
comptime II_RENEW_HANDED = 2
#: (lane w42-compile-fix) The renew entry's key in core/member_late_entry.mojo (the form of
#: core/function_rows_verify_commands.mojo VERIFY_COMMANDS_LATE_KEY): published once by the code above every member,
#: core/member_state_ops.mojo (`seam_meta_iterimp_publish`, core/seam_meta_state.mojo) in the single library and the meta
#: unit's HELLO (capi/split/unit_meta.mojo) in a split build; read by the prep stack, which imports no admission, so no
#: member body reaches the search admission by a static call (the admission resolves every member's entry: a static
#: path back into it from a member closes a cycle through an address the compiler refuses).
comptime II_RENEW_LATE_KEY = -1002
#: (lane w1132c) the supplied estimator's capability bits from 2^53 up, shifted down: MEMBER_DEVICE_Y_FIT and
#: MEMBER_DEVICE_DST_CODES, by which its steps stay on the device (x_prep/meta_iterimp_owner.mojo `_steps_there`)
comptime II_OWNER_MASK_HIGH = 25
comptime II_OWNER_HEAD = 26         # then: m, the supplied estimator's m NEW words; the lower bounds; the upper bounds

#: The capabilities of every state of this entry (and the union): fit (fit_transform with fit_output TRANSFORM),
#: transform, the attributes' export, the supplied estimator's steps' fit notices; fix-csmoke audit: fit_transform's
#: own imputation (its last round, never a transform of the training rows) held by the one fit when asked with no dst
#: (MEMBER_FIT_OUTPUT_HELD, `_fit`).
#: lane iterimp-save: and the save walk's import (EXPORT by index, IMPORT; section "THE SAVE")
comptime II_OWNER_CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_NOTICES
                                  | MEMBER_FIT_OUTPUT_HELD | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y)  # (fit(X, y=None))
