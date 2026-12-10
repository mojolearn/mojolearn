# SPDX-License-Identifier: Apache-2.0
"""THE C OWNER OF ITERATIVEIMPUTER (lane p3-e1d META-SELECT, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
7.1 row E1d, 3.5 "IterativeImputer 16 | core/meta_iterimp_run.mojo | bindings/prep_iterimp_native_door.mojo").

WHY AN OWNER. THE ITERATIVEIMPUTER KIND of core/ensemble_member.mojo (META_ITERIMP, lane ENS2) runs FIT and
TRANSFORM over REQUEST BOXES (core/meta_iterimp_run.mojo `MetaIterImpFitBox` / `MetaIterImpApplyBox`) and leaves the
fitted state to its CALLER: the Python door keeps the initial imputer, the kept columns, the ridge's fitted vectors,
the step estimators and the generator word as Python attributes and builds the boxes from them on every call. The C
library's calls (core/member_host_door.mojo) hand a member X, y and a dst, never a box. This member entry is the C
caller the kind needs: it keeps what the Python PACK writes as attributes (in its own state, below) and builds the
boxes the Python UNPACK builds, word for word:

  door (bindings/prep_iterimp_native_door.mojo)          here
  `_refuse` :211-215 (sample_posterior, before X)        `_fit`: the supplied kind's PREDICT_STD bit
  `_member` :750-855 (kept, raised after the prologue)   `_fit`: `admitted` / `refusal`, the same words and timing
  `_initial` + `_initial_request` :573-622               `_fit`: ImputerFit from the NEW words
  `_fit_request` :639-655                                `_fit`: IterImpFit from the NEW words and X's shape
  `_fit_transform` :940-1050 (RUN, PACK)                 `_fit`: the kind's FIT on the state's own META_ITERIMP
                                                         state, then the fitted words kept here (no Python object)
  `_steps` :1142-1172, `_held_steps` :1265-1350          `_transform`: the ridge's vectors read in the kept run
                                                         words; the supplied estimator's step states this state owns
  `_apply_request` :1353-1371, `_transform` :1374-1509   `_transform`: IterImpApply, the kind's TRANSFORM
ONE BODY: the RUN is the kind's (core/meta_iterimp_run.mojo `meta_iterimp_fit` / `meta_iterimp_transform`, x_prep/
iterimp_run.mojo), the same functions, programs and order the Python route runs: the same bits on the same column.

THE NEW WORDS (core/meta_admit_select.mojo `meta_admit_select` writes them from the schema's finals, core/schema/
ensemble_select.json): II_OWNER_* below, then the supplied estimator's own NEW words (count first) and the two bounds
(count first; -1: one number for every column). Word 0 is META_ITERIMP and word 1 is 0 (no plan store entry:
core/meta_admit.mojo `meta_admit_handle` answers 0, so the C free releases nothing of the store for it).

THE STATE: a slot of this file's own store (`_STORE`, process-wide by name; compiled into the C library only, so one
copy). It holds the NEW words, its META_ITERIMP state of core/ensemble_member.mojo (`inner`, made at NEW, freed at
FREE), the supplied estimator's plan (rebuilt at NEW with this library's route), and after a fit: the initial
imputer's statistics and fill, the kept / empty / indicator columns, the bounds, the counts, the generator word, the
ridge's run words (`rounds`, its fitted vectors are views of them, as the door's arrays were) or the supplied
estimator's STEP STATES (owned: freed at the next fit and at FREE; the Python door hands each to a clone of the
estimator in imputation_sequence_), and the steps' fit notices (MEMBER_BLOCK_NOTICES).

C_PENDING (refused in words, never silently different; core/schema/ensemble_select.json): imputation_sequence_ and
initial_imputer_ (fitted estimators as attributes: no ABI 9 value form hands out a state handle as an attribute,
audit-p3-e1d SHARED NEED 8); a supplied estimator that is itself a meta-estimator (core/meta_admit_select.mojo: its
plan store clone has no owner here); a LabelPropagation / LabelSpreading step's unlabeled marker (their C
construction is c_pending, core/schema/xneighbors.json, so no such handle exists: `marker_word` stays -1); a
classifier made with a class_weight dict and a DecisionTree* with splitter='random' (refused at construction,
core/meta_admit_select.mojo `_iterimp_pending`, audit-p3-e1d).

Cost (AGENTS.md "Care"): per construction one route read, one capability call and one NEW of the inner state; per
fit the door's UNPACK words (a handful of lists over the columns), the kind's RUN, and ONCE the transform steps (the
ridge's IterImpStep list; a supplied estimator's IterImpHeldStep list lent to the kind's state, its classifier code
type asked once: audit-p3-e1d, they were rebuilt and re-adopted per transform); per transform one copy of the ridge's
step list (the request owns it), the initial imputer's request and the kind's RUN; the result copied once into the
caller's dst (the door's `_take2` copied it once into an Array). Nothing per row here.
Serial by nature: the programs and the steps are Gauss-Seidel sweeps (x_prep/iterimp_run.mojo module note); each
stage runs across the cores or the device inside the RUN.
"""
from std.memory import unsafe_memcpy
from std.sys.info import size_of
from core.entry_table import EntryRef
from core.meta_iterimp_words import MetaIterImpSteps  # audit verify-parts: moved there, imported back
from core.member_plan_own import member_plan_own_read  # lane nested-meta P3 a4: the estimator's own words
from core.member_abi import (
    MemberPlan, MemberRef, MemberCall, MemberMatrix, member_call, member_call_from_spans, member_call_of, member_free,
    member_new, member_unsupported, member_output_dtype,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS,
    MEMBER_OP_EXPORT, MEMBER_OP_PREDICT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT,
    MEMBER_CAN_NOTICES, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_PREDICT_STD, MEMBER_BORROWS_FIT, MEMBER_GIL_DOOR,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_NOTICES, MEMBER_F32, MEMBER_F64, MEMBER_I32,
    MEMBER_SCOPE_NONE, MEMBER_FIT_OUTPUT_HELD,
)
from core.sparse_result import dense_f32_result  # fix-csmoke audit: fit_transform's held output (a leaf module)
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_GP, MEMBER_FAMILY_XLINEAR
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.member_schema_cache import schema_estimator_ref
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
# lane untangle3 (O6): the META member's ITERIMP words from core, its entry and the steps' loan through its seam (the meta
# unit compiles the member), so the prep stack imports no META member code
from core.meta_words import META_ITERIMP, META_PARAM_COUNT
from ensemble.seam_meta_iterimp import seam_ensemble_member_entry, seam_meta_iterimp_adopt_at
from x_prep.meta_iterimp_run import MetaIterImpFitBox, MetaIterImpApplyBox, MetaIterImpOut, META_ITERIMP_BOX
from x_prep.prep_encode_imputer_run import ImputerFit, ImputerApply
from x_prep.iterimp_run import (
    IterImpFit, IterImpMember, IterImpStep, IterImpApply, iterimp_member_free,
)
from core.meta_iterimp_words import IterImpHeldStep  # audit layer-ens: moved from x_prep/iterimp_run.mojo

# ---------------------------------------------------------------- the NEW words (core/meta_admit_select.mojo)
comptime II_OWNER_KIND = 0          # META_ITERIMP
comptime II_OWNER_STORE = 1         # 0: no plan store entry
comptime II_OWNER_FAMILY = 2        # the supplied estimator's member family (-1: the built-in Bayesian ridge)
comptime II_OWNER_NESTED_KIND = 3   # its kind
comptime II_OWNER_INDEX = 4         # its schema estimator (its class name for the door's words)
comptime II_OWNER_MASK = 5          # its kind-exact capability mask (the door's `member_kind_capabilities`)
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
comptime II_OWNER_HEAD = 24         # then: m, the supplied estimator's m NEW words; the lower bounds; the upper bounds

#: The capabilities of every state of this entry (and the union): fit (fit_transform with fit_output TRANSFORM),
#: transform, the attributes' export, the supplied estimator's steps' fit notices; fix-csmoke audit: fit_transform's
#: own imputation (its last round, never a transform of the training rows) held by the one fit when asked with no dst
#: (MEMBER_FIT_OUTPUT_HELD, `_fit`).
comptime II_OWNER_CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_NOTICES
                                  | MEMBER_FIT_OUTPUT_HELD)
#: MEMBER_BLOCK_SCALARS: [n_features_in_, n_iter_, n_features_with_missing_, the output width].
comptime II_OWNER_SCALARS = 4
#: (lane lack-a2) initial_imputer_: its spec words, then its five fitted blocks (`_initial_export`), by name only
comptime II_BLOCK_INITIAL = MEMBER_BLOCK_FAMILY + 10
#: rt4r2-rest (2026-12-08): by name only, for the core's digest (core/member_digest.mojo; core/schema/
#: ensemble_select.json `_steps`, `_fit_words`): the built-in ridge's fitted steps transform reads (float32, `_steps_export`)
#: and the fitted index lists, bounds and supplied steps' features / neighbours / classes (float64)
comptime II_BLOCK_STEPS = MEMBER_BLOCK_FAMILY + 20
comptime II_BLOCK_FIT_WORDS = MEMBER_BLOCK_FAMILY + 21

#: The door's `_POSTERIOR_WORDS` (bindings/prep_iterimp_native_door.mojo:169).
comptime II_POSTERIOR_WORDS = (
    "mojolearn: If 'sample_posterior' is True, the estimator must support 'return_std' in its 'predict' method."
)

comptime _CHUNK = 64
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _has_methods_words(name: String) -> String:
    """scikit-learn's parameter check of `estimator` (bindings/prep_iterimp_native_door.mojo:172-180
    `_has_methods_words`): a kind that does not both fit and predict."""
    return ("ValueError: The 'estimator' parameter of IterativeImputer must be None or an object implementing "
            + "'fit' and 'predict'. Got a " + name + " instance instead.")


def _posterior_family(family: Int) -> Bool:
    """The door's `_posterior_family` (:743): the families whose PREDICT_STD writes the same query's mean too."""
    return family == MEMBER_FAMILY_GP or family == MEMBER_FAMILY_XLINEAR


# ---------------------------------------------------------------- the state
struct _OwnerSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var words: List[Float64]
    var inner: Int
    var inner_plan: MemberPlan
    var nested: MemberPlan
    var has_member: Bool
    var nested_mask: Int
    var nested_index: Int
    var lo: List[Float64]
    var lo_scalar: Bool
    var hi: List[Float64]
    var hi_scalar: Bool
    # the fit (the door's PACK, kept here)
    var fitted: Bool
    var d: Int
    var statistics: List[Float32]
    var fill: List[Float32]
    var shared: Bool
    var keep: List[Int]
    var empty: List[Int]
    var bounds: List[Float64]
    var indicator: List[Int]
    var n_missing: Int
    var n_iter: Int
    var rng: UInt64
    var post_step: Int
    var out_cols: Int
    # the built-in ridge: its run words and the fitted vectors' offsets in them (`_pack_ridge`)
    var rounds: MetaIterImpOut
    var seq_j: List[Int]
    var seq_coef: List[Int]
    var seq_inter: List[Int]
    var post_has_nbl: List[Bool]
    var post_nbl: List[List[Int]]
    var post_sig: List[Int]
    var post_al: List[Int]
    var post_means: List[Int]
    var post_side: List[Int]
    # the ridge's transform steps, built ONCE per fit over the kept rounds words (audit-p3-e1d: were rebuilt per
    # transform; a copy per transform is the request's own list)
    var ridge_steps: List[IterImpStep]
    # a supplied estimator: the step states this state OWNS, their features, neighbours and classes (`_member_pack`)
    var step_states: List[Int]
    var step_j: List[Int]
    var step_nbl: List[List[Int]]
    var step_classes: List[List[Float32]]
    var notices: List[Float64]
    var scalar_words: List[Float64]
    # (lane lack-a2) initial_imputer_: the SimpleImputer spec words and its float32 kept / indicator indices, built per
    # ask for `member_host_attribute_state` (export blocks II_BLOCK_INITIAL ..)
    var initial_words: List[Float64]
    var initial_keep: List[Float32]
    # rt4r2-rest (2026-12-08): the fitted words transform reads that no other block serves, built per ask of
    # II_BLOCK_STEPS / II_BLOCK_FIT_WORDS for the core's digest (`_steps_export`)
    var steps_words: List[Float32]
    var fit_words: List[Float64]
    # lane nested-meta (P3 a4): the supplied estimator's LENT ARRAY words (its aux), this owner's own copy read from
    # its words at NEW (core/member_plan_own.mojo); `nested.lent` names them, so every step's fit lends them by address
    # (x_prep/iterimp_run.mojo `member_fit_own`). Freed with the owner. Empty for an estimator without.
    var nested_aux: List[Float32]

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.nested_aux = List[Float32]()
        self.words = List[Float64]()
        self.inner = 0
        self.inner_plan = MemberPlan()
        self.nested = MemberPlan()
        self.has_member = False
        self.nested_mask = 0
        self.nested_index = -1
        self.lo = List[Float64]()
        self.lo_scalar = True
        self.hi = List[Float64]()
        self.hi_scalar = True
        self.fitted = False
        self.d = 0
        self.statistics = List[Float32]()
        self.fill = List[Float32]()
        self.shared = False
        self.keep = List[Int]()
        self.empty = List[Int]()
        self.bounds = List[Float64]()
        self.indicator = List[Int]()
        self.n_missing = 0
        self.n_iter = 0
        self.rng = 0
        self.post_step = 0
        self.out_cols = 0
        self.rounds = MetaIterImpOut()
        self.seq_j = List[Int]()
        self.seq_coef = List[Int]()
        self.seq_inter = List[Int]()
        self.post_has_nbl = List[Bool]()
        self.post_nbl = List[List[Int]]()
        self.post_sig = List[Int]()
        self.post_al = List[Int]()
        self.post_means = List[Int]()
        self.post_side = List[Int]()
        self.ridge_steps = List[IterImpStep]()
        self.step_states = List[Int]()
        self.step_j = List[Int]()
        self.step_nbl = List[List[Int]]()
        self.step_classes = List[List[Float32]]()
        self.notices = List[Float64]()
        self.scalar_words = List[Float64]()
        self.steps_words = List[Float32]()
        self.fit_words = List[Float64]()
        self.initial_words = List[Float64]()
        self.initial_keep = List[Float32]()


struct _OwnerStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[_OwnerSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[_OwnerSlot]]()
        self.free = List[Int]()
        self.count = 0


# One store per process by name: this file is compiled into the C library only (SECOND BINARY: none).
# V2 (lane lack-a2): the slot gained initial_words / initial_keep; a new name, so a V1 binary in the same process
# never reads a V2 slot
comptime _STORE = SharedSlot[_OwnerStore, "MojolearnIterImpOwnerStoreV4", 4]  # V4: _OwnerSlot.nested_aux and the MemberPlan change (lane nested-meta, 2026-12-09); V3: rt4r2-rest slot fields
comptime _SlotPtr = MutPointer[_OwnerSlot, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[_OwnerSlot]()


def _mint(var slot: _OwnerSlot) raises -> Int:
    """Keep `slot` in a free slot of the store (its generation bumped, live) and return its handle. Once per NEW."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live IterativeImputer states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[_OwnerSlot](length=_CHUNK, fill=_OwnerSlot()))
            index = store[].count
            store[].count += 1
        var at = _SlotPtr(unsafe_from_address=_slot_address(index))
        slot.generation = at[].generation + 1
        slot.live = True
        var generation = slot.generation
        at[] = slot^
        return generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int) raises -> Int:
    """The slot address of the live state `handle` names; a released or made-up handle is refused in words."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("RuntimeError: mojolearn: this IterativeImputer member state was released")
        var address = _slot_address(index)
        var slot = _SlotPtr(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("RuntimeError: mojolearn: this IterativeImputer member state was released")
        return address
    finally:
        shared_slot_unlock(lock)


def _release(handle: Int) raises:
    """The slot goes (its generation kept, so the handle stays refused)."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("RuntimeError: mojolearn: this IterativeImputer member state was released")
        var slot = _SlotPtr(unsafe_from_address=_slot_address(index))
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("RuntimeError: mojolearn: this IterativeImputer member state was released")
        var generation = slot[].generation
        slot[] = _OwnerSlot()
        slot[].generation = generation
        store[].free.append(index)
    finally:
        shared_slot_unlock(lock)


# ---------------------------------------------------------------- NEW / FREE
def _bounds_at(words: List[Float64], at: Int, mut values: List[Float64], mut scalar: Bool) raises -> Int:
    """One bound's words at `at` (count first; -1: one number for every column): read into `values`; the next
    word's index."""
    if at >= len(words):
        raise Error("member ABI: an IterativeImputer owner's bound words are missing")
    var count = Int(words[at])
    values = List[Float64]()
    if count < 0:
        if at + 1 >= len(words):
            raise Error("member ABI: an IterativeImputer owner's bound words are missing")
        values.append(words[at + 1])
        scalar = True
        return at + 2
    if at + 1 + count > len(words):
        raise Error("member ABI: an IterativeImputer owner's bound words are missing")
    for k in range(count):  # small-loop(the per-column bound words, once per construction)
        values.append(words[at + 1 + k])
    scalar = False
    return at + 1 + count


def _new(call: _CallPtr) raises:
    """NEW: the admission's words kept, the supplied estimator's plan rebuilt on this library's route (`member_route`
    of its family and kind, its NEW words, the family's capability union asked once), and this state's own
    META_ITERIMP state of core/ensemble_member.mojo on the call's x_prep route. Once per construction."""
    var count = call[].param_count
    if count < II_OWNER_HEAD + 1 or not call[].params:
        raise Error("member ABI: an IterativeImputer owner takes its admission's words (core/meta_admit_select.mojo)")
    var src = _F64P(unsafe_from_address=call[].params)
    var words = List[Float64](capacity=count)
    for i in range(count):  # small-loop(the NEW words, once per construction)
        words.append(src[i])
    if Int(words[II_OWNER_KIND]) != META_ITERIMP:
        raise Error("member ABI: an IterativeImputer owner's word 0 is META_ITERIMP")
    var m = Int(words[II_OWNER_HEAD])
    var nested_at = II_OWNER_HEAD + 1
    if m < 0 or nested_at + m > count:
        raise Error("member ABI: an IterativeImputer owner's estimator words are malformed")
    var lo = List[Float64]()
    var lo_scalar = True
    var hi = List[Float64]()
    var hi_scalar = True
    var next = _bounds_at(words, nested_at + m, lo, lo_scalar)
    var after = _bounds_at(words, next, hi, hi_scalar)  # lane nested-meta: the estimator's own words follow
    var slot = _OwnerSlot()
    slot.lo = lo^
    slot.lo_scalar = lo_scalar
    slot.hi = hi^
    slot.hi_scalar = hi_scalar
    slot.words = words^
    var family = Int(slot.words[II_OWNER_FAMILY])
    if family >= 0:
        if family == MEMBER_FAMILY_ENSEMBLE:
            raise Error("member ABI: an IterativeImputer owner's estimator is a leaf member")
        var nested = member_route(family, Int(slot.words[II_OWNER_NESTED_KIND]), MEMBER_ROUTE_DEVICE_DEFAULT,
                                  MEMBER_ROUTE_MODE_DEFAULT, -1)
        nested.kind = Int(slot.words[II_OWNER_NESTED_KIND])
        nested.params = List[Float64](capacity=m)
        for k in range(m):  # small-loop(the supplied estimator's NEW words, once per construction)
            nested.params.append(slot.words[nested_at + k])
        nested.classes = 0
        var probe = MemberCall(nested.route)
        nested.member.capabilities = member_call(nested.member, MEMBER_OP_CAPABILITIES, probe)
        # lane nested-meta (P3 a4): its fit option words and flags, call words and lent words, as the admission wrote
        # them after the bounds (core/member_plan_own.mojo; an owner made with none reads none)
        var aux = List[Float32]()
        _ = member_plan_own_read(slot.words, after, nested, aux)
        slot.nested_aux = aux^
        if nested.lent_slot != 0:
            nested.lent = Int(slot.nested_aux.unsafe_ptr())  # the slot's own words: they stay where they are
        slot.nested = nested^
        slot.has_member = True
        slot.nested_mask = Int(slot.words[II_OWNER_MASK])
        slot.nested_index = Int(slot.words[II_OWNER_INDEX])
    # the kind's own state (core/ensemble_member.mojo `_new_iterimp`: six words, no plan entry), on the x_prep route
    # this state was made on (the admission's plan route: core/meta_admit_select.mojo `_admit_iterimp`)
    var inner = MemberPlan()
    inner.family = MEMBER_FAMILY_ENSEMBLE
    inner.kind = META_ITERIMP
    inner.route = call[].route
    inner.member = MemberRef(EntryRef(seam_ensemble_member_entry(), 0), 0)  # lane untangle3: the entry through its seam
    inner.params = List[Float64](length=META_PARAM_COUNT, fill=0.0)
    inner.params[0] = Float64(META_ITERIMP)
    var made = member_new(inner)
    slot.inner = made.state
    slot.inner_plan = inner.copy()
    var handle = 0
    try:
        handle = _mint(slot^)
    except error:
        member_free(inner, made)  # the slot was not kept: its inner state goes here
        raise error^
    call[].state = handle


def _drop_fit(slot: _SlotPtr):
    """What a fit kept goes (the step states this state owns, the ridge's run words); never raises. Before a fit and
    at FREE."""
    for s in range(len(slot[].step_states)):  # driver-loop: over the fitted imputation steps (one state each)
        if slot[].step_states[s] == 0:
            continue
        try:
            var free = member_call_of(slot[].nested, slot[].step_states[s])
            member_free(slot[].nested, free)
        except:
            pass  # member_call_of builds words only
    slot[].step_states = List[Int]()
    slot[].ridge_steps = List[IterImpStep]()  # views of the rounds words freed below
    slot[].rounds.free()
    slot[].fitted = False


def _free(call: _CallPtr) raises:
    var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state))
    _drop_fit(slot)
    if slot[].inner != 0:
        var inner = MemberCall(slot[].inner_plan.route, slot[].inner)
        member_free(slot[].inner_plan, inner)
        slot[].inner = 0
    _release(call[].state)
    call[].state = 0


# ---------------------------------------------------------------- FIT
def _per_bound(values: List[Float64], scalar: Bool, d: Int) -> List[Float64]:
    """The door's `_per_bound` (:218): one number for every column, or the list as given."""
    if not scalar:
        return values.copy()
    return List[Float64](length=d, fill=values[0] if len(values) > 0 else 0.0)


def _write(call: _CallPtr, ran: MetaIterImpOut) raises:
    """The result of a run into the caller's dense host float32 dst (the door's one copy, `_take2`)."""
    var count = ran.rows * ran.cols
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != ran.rows or call[].dst.cols != ran.cols:
        raise Error("TypeError: an IterativeImputer member writes transform as dense host float32 rows of its "
                    + String(ran.cols) + " columns")
    if count > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=_F32P(unsafe_from_address=ran.address()),
                      count=count)
    call[].out_cols = ran.cols


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    """IterativeImputer.fit / fit_transform (module note: the door's `_fit_transform` with its UNPACK from the NEW
    words and its PACK into this state)."""
    _drop_fit(slot)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: an IterativeImputer member reads whole host views (no row or column index)")
    var n = call[].x.rows
    var d = call[].x.cols
    var has_member = slot[].has_member
    var posterior = slot[].words[II_OWNER_POSTERIOR] != 0.0
    var mask = slot[].nested_mask
    if posterior and has_member and (mask & MEMBER_CAN_PREDICT_STD) == 0:
        # `_refuse` :211-215: the class serves no predict_std (before the run)
        raise Error(II_POSTERIOR_WORDS)
    # `_member` :750-855, KEPT and raised after the prologue with two or more kept features (the META FIT's `stopped`)
    var admitted = False
    var refusal = String("")
    var member = IterImpMember(MemberPlan(), False, posterior)
    if has_member:
        var classifier = (mask & MEMBER_CAN_CLASSIFIER) != 0
        if posterior and (classifier or not _posterior_family(slot[].nested.family)
                          or (mask & MEMBER_CAN_PREDICT_STD) == 0):
            refusal = String(II_POSTERIOR_WORDS)
        elif (mask & (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT)) != (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT):
            var name = String("estimator")
            if slot[].nested_index >= 0:
                name = schema_estimator_ref(slot[].nested_index)[].name.copy()
            refusal = _has_methods_words(name)
        else:
            member = IterImpMember(slot[].nested.copy(), (mask & MEMBER_BORROWS_FIT) != 0, posterior)
            member.classifier = classifier
            admitted = True
    # UNPACK: `_initial_request` :597-622 and `_fit_request` :639-655, from the NEW words
    ref w = slot[].words
    var mark = w[II_OWNER_MARK] != 0.0
    var missing = w[II_OWNER_MISSING]
    var stats = w[II_OWNER_STATS] != 0.0
    var init = ImputerFit(n, d, 0, mark, missing, Int(w[II_OWNER_STRATEGY]), w[II_OWNER_QSELECT] != 0.0, stats,
                          w[II_OWNER_FILL], w[II_OWNER_KEEP_EMPTY] != 0.0)
    var rng = (UInt64(Int(w[II_OWNER_SEED_HI])) << 32) | UInt64(Int(w[II_OWNER_SEED_LO]))
    var request = IterImpFit(init^, n, d, mark, missing, stats, w[II_OWNER_WORK] != 0.0, w[II_OWNER_REGION] != 0.0,
                             Int(w[II_OWNER_ORDER]), w[II_OWNER_SKIP] != 0.0, posterior,
                             w[II_OWNER_INDICATOR] != 0.0, Int(w[II_OWNER_MAX_ITER]), Int(w[II_OWNER_NNF]),
                             w[II_OWNER_TOL], rng, _per_bound(slot[].lo, slot[].lo_scalar, d),
                             _per_bound(slot[].hi, slot[].hi_scalar, d))
    # RUN: the kind's FIT on this state's META_ITERIMP state (the door's GIL word: MEMBER_GIL_DOOR on its route)
    var box = MetaIterImpFitBox(request^, member^, has_member, admitted, MEMBER_GIL_DOOR)
    var run = MemberCall(slot[].inner_plan.route, slot[].inner)
    run.x = call[].x
    run.params = Int(UnsafePointer(to=box))
    run.param_count = META_ITERIMP_BOX
    run.scope = MEMBER_SCOPE_NONE
    try:
        _ = member_call(slot[].inner_plan.member, MEMBER_OP_FIT, run)
    except error:
        var made = box.member.copy()  # a copy: `box.fit` is borrowed mutably beside it (the door's `run_member`)
        iterimp_member_free(made, box.fit)  # the step states made so far (none after the RUN's own cleanup)
        box.out.free()
        box.rounds.free()
        raise error^
    # PACK, in the door's order (:1000-1042)
    var kept_rounds = False
    try:
        if box.stopped:
            raise Error(refusal)  # the admission's words, where the door raised them (:1003)
        slot[].d = d
        # care-classical (2026-12-08): the box is this fit's local and dropped at its end, so its fitted words are
        # MOVED into the state by a swap with the state's (cleared) fields, never copied (were 17 `.copy()` per fit:
        # the d-word vectors and every step's word lists twice in memory at once)
        swap(slot[].statistics, box.fitted.statistics)
        swap(slot[].fill, box.fitted.fill)
        slot[].shared = box.fitted.shared
        swap(slot[].keep, box.fitted.keep)
        swap(slot[].empty, box.fitted.empty)
        swap(slot[].bounds, box.fitted.bounds)
        swap(slot[].indicator, box.fitted.indicator)
        slot[].n_missing = box.fitted.n_missing
        slot[].notices = List[Float64]()
        if not has_member:
            # `_pack_ridge` :518-550: n_iter_, the steps' vectors (views of the rounds words), `_rng`, `_post_step`
            slot[].n_iter = box.fitted.n_iter
            slot[].rng = box.fitted.rng
            slot[].post_step = box.fitted.post_step
            swap(slot[].seq_j, box.fitted.seq_j)
            swap(slot[].seq_coef, box.fitted.seq_coef)
            swap(slot[].seq_inter, box.fitted.seq_inter)
            swap(slot[].post_has_nbl, box.fitted.post_has_nbl)
            swap(slot[].post_nbl, box.fitted.post_nbl)
            swap(slot[].post_sig, box.fitted.post_sig)
            swap(slot[].post_al, box.fitted.post_al)
            swap(slot[].post_means, box.fitted.post_means)
            swap(slot[].post_side, box.fitted.post_side)
        elif len(slot[].keep) < 2:
            # (reread 2026-12-08: the fitted keep was swapped into the state above; `box.fitted.keep` holds the
            # state's old list now, empty on a first fit, which sent every supplied-estimator fit down this edge case)
            # scikit-learn's edge case (:1017-1025): n_iter_ = 0, no step, the initial imputation
            slot[].n_iter = 0
            slot[].rng = box.fitted.rng
            slot[].post_step = 0
        else:
            # `_member_pack` :870-935: each step's state is THIS state's (the door hands it to a clone of the
            # estimator); its feature, neighbours and classes kept for transform (`_step_classes`)
            slot[].n_iter = box.fit.n_iter
            slot[].rng = box.fit.rng
            slot[].post_step = 0
            # moved by swap (care-classical): `box.fit.states` is left holding the state's cleared list (empty after
            # `_drop_fit`), so the finally's `iterimp_member_free` frees nothing, as before
            swap(slot[].step_states, box.fit.states)
            box.fit.states = List[Int]()  # this state's now
            swap(slot[].step_j, box.fit.seq_j)
            swap(slot[].step_nbl, box.fit.seq_nbl)
            swap(slot[].step_classes, box.fit.classes)
            swap(slot[].notices, box.fit.notices)  # the steps' fit notices, in step order (:1040)
        slot[].out_cols = box.out.cols
        if call[].fit_output == MEMBER_OP_TRANSFORM and not call[].dst.given() and call[].result_sink != 0:
            # fix-csmoke audit (MEMBER_FIT_OUTPUT_HELD): fit_transform asked with no dst (the width is this fit's
            # kept columns and indicators): the fit's own imputation appended to the caller's result list, the one
            # copy `_write` made into a dst; ONE fit
            dense_f32_result(call[].result_sink, box.out.rows, box.out.cols, box.out.address())
            call[].out_cols = box.out.cols
        elif call[].fit_output == MEMBER_OP_TRANSFORM:
            _write(call, box.out)  # fit_transform: the fit's own imputation (:1008, :1042)
        if not has_member:
            # the ridge's vectors are views of its rounds words: kept (the result's words when they are one run)
            if box.rounds_is_out:
                slot[].rounds = box.out.copy()
                box.out = MetaIterImpOut()
            else:
                slot[].rounds = box.rounds.copy()
                box.rounds = MetaIterImpOut()
            kept_rounds = True
            # the transform steps over the kept rounds words, once per fit (audit-p3-e1d: the door read its arrays
            # per call because they were Python attributes; here they cannot change until the next fit)
            slot[].ridge_steps = _ridge_steps(slot, posterior)
        else:
            # the supplied estimator's held steps, read ONCE per fit and lent to this state's META_ITERIMP state
            # until the next fit (audit-p3-e1d: were read and adopted per transform, one plan copy per step per
            # call, which the door had removed, lane SHR-B; and the classifier code type asked per transform).
            # The kind's state BORROWS them (`meta_iterimp_adopt`: never freed there); this state owns the states.
            # lane untangle3 (O6): the loan through its seam (the steps moved out of `lent`, as the temporary was)
            var lent = _held_steps(slot)
            seam_meta_iterimp_adopt_at(slot[].inner, Int(UnsafePointer(to=lent)), MEMBER_GIL_DOOR)
            _ = len(lent)  # the loan took the steps through this address
        slot[].scalar_words = [Float64(d), Float64(slot[].n_iter), Float64(slot[].n_missing), Float64(slot[].out_cols)]
        slot[].fitted = True
    finally:
        var held = box.member.copy()  # a copy: `box.fit` is borrowed mutably beside it (the door's `run_member`)
        iterimp_member_free(held, box.fit)  # nothing when the states became this state's
        box.out.free()  # nothing when kept as the rounds words
        box.rounds.free()
        if not kept_rounds:
            slot[].rounds = MetaIterImpOut()


# ---------------------------------------------------------------- TRANSFORM
def _ridge_steps(slot: _SlotPtr, posterior: Bool) -> List[IterImpStep]:
    """The door's `_steps` (:1142-1172) over the kept rounds words: each step's feature and the addresses of its coef
    and intercept (and with sample_posterior its neighbours and its sigma, alpha and means), the same views the
    door's arrays were (`_taken`: an offset in the arena, or the output store at OUT_MARK)."""
    var dk = len(slot[].keep)
    var steps = List[IterImpStep](capacity=len(slot[].seq_j))
    for s in range(len(slot[].seq_j)):  # driver-loop: over the fitted imputation steps (one record each)
        var coef = slot[].rounds.copy()
        coef.offset = slot[].seq_coef[s]
        var inter = slot[].rounds.copy()
        inter.offset = slot[].seq_inter[s]
        var has = False
        var nbl = List[Int]()
        var sig = 0
        var sig_words = 0
        var al = 0
        var al_words = 0
        var means = 0
        var means_words = 0
        if posterior and s < len(slot[].post_sig):
            has = slot[].post_has_nbl[s]
            if has:
                nbl = slot[].post_nbl[s].copy()
            var side = slot[].post_side[s]
            sig_words = side * side
            al_words = 2
            means_words = dk
            var at = slot[].rounds.copy()
            at.offset = slot[].post_sig[s]
            sig = at.address() if sig_words > 0 else 0
            at.offset = slot[].post_al[s]
            al = at.address()
            at.offset = slot[].post_means[s]
            means = at.address() if means_words > 0 else 0
        steps.append(IterImpStep(slot[].seq_j[s], coef.address(), inter.address(), has, nbl^, sig, sig_words, al,
                                 al_words, means, means_words))
    return steps^


# MetaIterImpSteps moved unchanged to core/meta_iterimp_words.mojo (audit verify-parts, 2026-12-09: the shared digest
# reads the steps through core/seam_verify.mojo); imported back at the top of this module.


def meta_iterimp_steps(state: Int) raises -> MetaIterImpSteps:
    """The fitted steps of C IterativeImputer state `state` (`MetaIterImpSteps`); an unfitted state is refused in
    scikit-learn's NotFittedError words. Once per attribute read; nothing is kept."""
    var slot = _SlotPtr(unsafe_from_address=_lookup(state))
    if not slot[].fitted:
        raise Error("NotFittedError: This IterativeImputer instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    var steps = MetaIterImpSteps()
    steps.member = slot[].has_member
    steps.plan = slot[].nested.copy()
    steps.index = slot[].nested_index
    steps.states = slot[].step_states.copy()
    steps.features = slot[].step_j.copy()
    steps.neighbors = slot[].step_nbl.copy()
    steps.classes = slot[].step_classes.copy()
    return steps^


def _held_steps(slot: _SlotPtr) raises -> List[IterImpHeldStep]:
    """The door's `_held_steps` (:1265-1350) over the step states this state owns: each step's feature, neighbours,
    plan (a classifier step's with its class count) and state, a classifier step's classes and the element type of
    its codes (asked once per transform: the kind's)."""
    var steps = List[IterImpHeldStep](capacity=len(slot[].step_states))
    var code_dtype = -1
    for s in range(len(slot[].step_states)):  # driver-loop: over the fitted imputation steps (one record each)
        var plan = slot[].nested.copy()
        var classes = len(slot[].step_classes[s]) if s < len(slot[].step_classes) else 0
        plan.classes = classes
        var step = IterImpHeldStep(slot[].step_j[s], slot[].step_nbl[s].copy(), plan^, slot[].step_states[s])
        if classes > 0:
            step.classes = slot[].step_classes[s].copy()
            if code_dtype < 0:
                code_dtype = member_output_dtype(step.plan, MEMBER_OP_PREDICT, max(len(step.nbl), 1), 1, MEMBER_I32)
            step.code_dtype = code_dtype
        steps.append(step^)
    return steps^


def _transform(slot: _SlotPtr, call: _CallPtr) raises:
    """IterativeImputer.transform (the door's `_transform` :1374-1509, its UNPACK from this state)."""
    if not slot[].fitted:
        raise Error("RuntimeError: mojolearn: this IterativeImputer instance is not fitted yet")
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: an IterativeImputer member reads whole host views (no row or column index)")
    var n = call[].x.rows
    var d = call[].x.cols
    if d != slot[].d:
        # `_check_width` (bindings/prep_encode_cats_unpack.mojo:68), the imputer's and its initial imputer's
        raise Error("ValueError: mojolearn: X has " + String(d) + " features, IterativeImputer was fitted with " + String(slot[].d))
    ref w = slot[].words
    var mark = w[II_OWNER_MARK] != 0.0
    var missing = w[II_OWNER_MISSING]
    var posterior = w[II_OWNER_POSTERIOR] != 0.0
    # the initial imputer's `_fill` (`_pack_initial` :668: its statistics when they are the same values)
    var fill_words = len(slot[].statistics) if slot[].shared else len(slot[].fill)
    var fill_address = Int(slot[].statistics.unsafe_ptr()) if slot[].shared else Int(slot[].fill.unsafe_ptr())
    # lane leftovers-a (care-io-prep left item): the initial imputer's kept columns are read from the lent
    # `slot[].keep` (IterImpApply keep_at), so its own list is empty (was a d-word copy per transform)
    var init = ImputerApply(n, d, 0, mark, missing, 1, fill_words, List[Int](), List[Int]())
    # The fitted lists are LENT to the request by address (IterImpApply BORROWED LISTS; care-io-prep W2: were five
    # list copies per transform). The slot's fields stay put through the call; `no_steps` is named again below.
    var no_steps = List[IterImpStep]()
    var steps_at = Int(UnsafePointer(to=no_steps)) if slot[].has_member else Int(UnsafePointer(to=slot[].ridge_steps))
    var request = IterImpApply(init^, fill_address, n, d, mark, missing, w[II_OWNER_WORK] != 0.0,
                               w[II_OWNER_REGION] != 0.0, Int(UnsafePointer(to=slot[].keep)),
                               Int(UnsafePointer(to=slot[].bounds)), Int(UnsafePointer(to=slot[].indicator)), posterior,
                               Int(slot[].rng & 0x7FFFFFFF), slot[].post_step, steps_at)
    request.empty_at = Int(UnsafePointer(to=slot[].empty))
    # a supplied estimator's steps: lent to the kind's state once per fit (`_fit`, `meta_iterimp_adopt`)
    var box = MetaIterImpApplyBox(request^, slot[].rng)
    var run = MemberCall(slot[].inner_plan.route, slot[].inner)
    run.x = call[].x
    run.params = Int(UnsafePointer(to=box))
    run.param_count = META_ITERIMP_BOX
    run.scope = MEMBER_SCOPE_NONE
    try:
        _ = member_call(slot[].inner_plan.member, MEMBER_OP_TRANSFORM, run)
        # PACK: a supplied estimator's draws advance `_rng` (:1454), the ridge's posterior its `_post_step` (:1506)
        if slot[].has_member:
            slot[].rng = box.rng
        else:
            slot[].post_step = box.post_step
        _write(call, box.out)
    finally:
        box.out.free()
    _ = len(slot[].statistics)  # the fill vector the RUN read by address
    _ = len(no_steps)  # the (empty) steps list the request borrowed when a supplied estimator's steps are held
    _ = len(slot[].fill)


# ---------------------------------------------------------------- OUTPUTS / EXPORT
def _outputs(call: _CallPtr) raises:
    """`call.out_cols` of transform (fit_transform's fit output): after a fit the width it chose (the kept columns
    and the indicators); before it X's width only where no column can drop and none is added (keep_empty_features
    without add_indicator), as the Prep member answers SimpleImputer's (core/prep_member.mojo `_outputs`)."""
    call[].out_dtype = MEMBER_F32
    call[].classes = 0
    if call[].flags != MEMBER_OP_TRANSFORM:
        member_unsupported("IterativeImputer", call[].flags)
        return
    var keep_empty = False
    var indicator = True
    if call[].state != 0:
        var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state))
        if slot[].fitted:
            call[].out_cols = slot[].out_cols
            return
        keep_empty = slot[].words[II_OWNER_KEEP_EMPTY] != 0.0
        indicator = slot[].words[II_OWNER_INDICATOR] != 0.0
    elif call[].params and call[].param_count > II_OWNER_HEAD:
        var src = _F64P(unsafe_from_address=call[].params)
        keep_empty = src[II_OWNER_KEEP_EMPTY] != 0.0
        indicator = src[II_OWNER_INDICATOR] != 0.0
    if keep_empty and not indicator:
        call[].out_cols = call[].x.cols
        return
    if call[].state != 0:
        # lane fix-convc: an UNFITTED state's transform asked with its outputs in a RESULT (sized first, here) is
        # refused as not fitted, as the same call given a dst is (`_transform` below); it said the sizing's ABI words
        # (archived test_parity_iterimp.py: transform before fit 'not fitted'). NotFittedError first, so a FIT
        # output's sizing still asks again before any state (core/member_host_door.mojo `_fit_outputs_before_state`).
        # Refusal path only
        raise Error("NotFittedError: this IterativeImputer instance is not fitted yet (its output width is known "
            + "after its fit)")
    raise Error("member ABI: an IterativeImputer member's output width is known after its fit")


def _initial_export(slot: _SlotPtr, call: _CallPtr) raises:
    """`initial_imputer_` (lane lack-a2; decision (d) with "state_fitted", core/member_host_door.mojo
    `member_host_attribute_state`): the fitted SimpleImputer the fit ran first, as a NEW fitted state of the PREP
    family. II_BLOCK_INITIAL: its spec words [kind 7, then its ten NEW words (core/prep_member.mojo SimpleImputer:
    kind, strategy, the missing mark and value, the median select, the blocked statistics, fill_value,
    keep_empty_features, add_indicator 0 (scikit-learn's initial imputer adds none), the R3 work region), read from
    this state's NEW words as `_fit`'s ImputerFit reads them]; then its fitted blocks in its IMPORT order: + 1 the
    scalars [n_features_in_, statistics_ is _fill], + 2 statistics_, + 3 `_fill`, + 4 the kept column indices, + 5
    the indicator columns (none). Built per ask (a handful of words; the indices once per read)."""
    var block = call[].block
    ref w = slot[].words
    if block == II_BLOCK_INITIAL:
        slot[].initial_words = [
            7.0, 7.0, w[II_OWNER_STRATEGY], w[II_OWNER_MARK], w[II_OWNER_MISSING], w[II_OWNER_QSELECT],
            w[II_OWNER_STATS], w[II_OWNER_FILL], w[II_OWNER_KEEP_EMPTY], 0.0, w[II_OWNER_WORK],
        ]
        call[].dst = MemberMatrix(Int(slot[].initial_words.unsafe_ptr()), 1, len(slot[].initial_words), MEMBER_F64)
    elif block == II_BLOCK_INITIAL + 1:
        slot[].initial_words = [Float64(slot[].d), 1.0 if slot[].shared else 0.0]
        call[].dst = MemberMatrix(Int(slot[].initial_words.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block == II_BLOCK_INITIAL + 2:
        call[].dst = MemberMatrix(Int(slot[].statistics.unsafe_ptr()), 1, len(slot[].statistics), MEMBER_F32)
    elif block == II_BLOCK_INITIAL + 3:
        if slot[].shared:
            call[].dst = MemberMatrix(Int(slot[].statistics.unsafe_ptr()), 1, len(slot[].statistics), MEMBER_F32)
        else:
            call[].dst = MemberMatrix(Int(slot[].fill.unsafe_ptr()), 1, len(slot[].fill), MEMBER_F32)
    elif block == II_BLOCK_INITIAL + 4:
        slot[].initial_keep = List[Float32](capacity=len(slot[].keep))
        for k in range(len(slot[].keep)):  # small-loop(the kept columns, once per initial_imputer_ read)
            slot[].initial_keep.append(Float32(slot[].keep[k]))
        call[].dst = MemberMatrix(Int(slot[].initial_keep.unsafe_ptr()), 1 if len(slot[].keep) > 0 else 0,
                                  len(slot[].keep), MEMBER_F32)
    elif block == II_BLOCK_INITIAL + 6:
        # (lane lack-a2) THIS imputer's indicator columns (add_indicator), float32 indices, for get_feature_names_out
        # (core/member_names.mojo `_keep_indicator_names`; + 4 above is the kept columns); none without add_indicator
        slot[].initial_keep = List[Float32](capacity=len(slot[].indicator))
        for k in range(len(slot[].indicator)):  # small-loop(the indicator columns, once per names call)
            slot[].initial_keep.append(Float32(slot[].indicator[k]))
        call[].dst = MemberMatrix(Int(slot[].initial_keep.unsafe_ptr()), 1 if len(slot[].indicator) > 0 else 0,
                                  len(slot[].indicator), MEMBER_F32)
    else:
        call[].dst = MemberMatrix(0, 0, 0, MEMBER_F32)  # the initial imputer adds no indicator
    call[].out_cols = 3


def _steps_export(slot: _SlotPtr, call: _CallPtr) raises:
    """rt4r2-rest (2026-12-08): the fitted words transform reads that no other block serves, for the core's digest
    (core/schema/ensemble_select.json `_steps`, `_fit_words`); before, IterativeImputer's digest_ hashed its counts and
    its initial imputer only, so two fits with different imputation steps shared a digest. Built per ask into the
    state's own words (valid until the next ask, fit or free), once per digest read; never on a fit or a transform.
    II_BLOCK_STEPS (float32): per built-in ridge step, as `_ridge_steps` reads them, [feature, coef (dk words),
    intercept], and with sample_posterior [has neighbours, their count, the neighbours, sigma (side^2 words), alpha
    (2), means (dk)]; a supplied estimator keeps no ridge words (its steps are states the digest hashes by name).
    II_BLOCK_FIT_WORDS (float64): [count, kept columns..., count, empty kept positions..., count, indicator
    columns..., count, bounds..., step count, then per supplied step: feature, neighbour count, neighbours, class
    count, classes]. Not the generator word nor the posterior step (`rng`, `post_step`): a transform moves them, and
    their fit-end values follow from the fit and the seed the settings hash."""
    if call[].block == II_BLOCK_STEPS:
        var dk = len(slot[].keep)
        var posterior = slot[].words[II_OWNER_POSTERIOR] != 0.0
        var out = List[Float32]()
        if not slot[].has_member:
            for s in range(len(slot[].seq_j)):  # driver-loop: over the fitted imputation steps (one record each)
                out.append(Float32(slot[].seq_j[s]))
                var at = slot[].rounds.copy()
                at.offset = slot[].seq_coef[s]
                var coef = _F32P(unsafe_from_address=at.address())
                for k in range(dk):  # small-loop(one step's coefficients, once per digest read)
                    out.append(coef[k])
                at.offset = slot[].seq_inter[s]
                out.append(_F32P(unsafe_from_address=at.address())[0])
                if posterior and s < len(slot[].post_sig):
                    var has = slot[].post_has_nbl[s]
                    out.append(Float32(1.0) if has else Float32(0.0))
                    var count = len(slot[].post_nbl[s]) if has else 0
                    out.append(Float32(count))
                    for k in range(count):  # small-loop(one step's neighbour features)
                        out.append(Float32(slot[].post_nbl[s][k]))
                    var side = slot[].post_side[s]
                    if side * side > 0:
                        at.offset = slot[].post_sig[s]
                        var sig = _F32P(unsafe_from_address=at.address())
                        for k in range(side * side):  # small-loop(one step's posterior sigma words)
                            out.append(sig[k])
                    at.offset = slot[].post_al[s]
                    var al = _F32P(unsafe_from_address=at.address())
                    out.append(al[0])
                    out.append(al[1])
                    if dk > 0:
                        at.offset = slot[].post_means[s]
                        var means = _F32P(unsafe_from_address=at.address())
                        for k in range(dk):  # small-loop(one step's posterior means)
                            out.append(means[k])
        slot[].steps_words = out^
        call[].dst = MemberMatrix(Int(slot[].steps_words.unsafe_ptr()), 1 if len(slot[].steps_words) > 0 else 0,
                                  len(slot[].steps_words), MEMBER_F32)
        return
    var words = List[Float64]()
    words.append(Float64(len(slot[].keep)))
    for k in range(len(slot[].keep)):  # small-loop(the kept columns, once per digest read)
        words.append(Float64(slot[].keep[k]))
    words.append(Float64(len(slot[].empty)))
    for k in range(len(slot[].empty)):  # small-loop(the empty kept positions)
        words.append(Float64(slot[].empty[k]))
    words.append(Float64(len(slot[].indicator)))
    for k in range(len(slot[].indicator)):  # small-loop(the indicator columns)
        words.append(Float64(slot[].indicator[k]))
    words.append(Float64(len(slot[].bounds)))
    for k in range(len(slot[].bounds)):  # small-loop(the fitted bounds)
        words.append(slot[].bounds[k])
    words.append(Float64(len(slot[].step_j)))
    for s in range(len(slot[].step_j)):  # driver-loop: over a supplied estimator's fitted steps (one record each)
        words.append(Float64(slot[].step_j[s]))
        var nbl = len(slot[].step_nbl[s]) if s < len(slot[].step_nbl) else 0
        words.append(Float64(nbl))
        for k in range(nbl):  # small-loop(one step's neighbour features)
            words.append(Float64(slot[].step_nbl[s][k]))
        var classes = len(slot[].step_classes[s]) if s < len(slot[].step_classes) else 0
        words.append(Float64(classes))
        for k in range(classes):  # small-loop(one classifier step's classes)
            words.append(Float64(slot[].step_classes[s][k]))
    slot[].fit_words = words^
    call[].dst = MemberMatrix(Int(slot[].fit_words.unsafe_ptr()), 1, len(slot[].fit_words), MEMBER_F64)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """The fitted attributes' blocks: MEMBER_BLOCK_SCALARS (II_OWNER_SCALARS float64 words), MEMBER_BLOCK_FAMILY (the
    initial imputer's statistics_, float32 1 x d), MEMBER_BLOCK_NOTICES (the steps' fit notices)."""
    if call[].block == MEMBER_BLOCK_NOTICES:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), 1 if len(slot[].notices) > 0 else 0,
                                  len(slot[].notices), MEMBER_F64)
        return
    if not slot[].fitted:
        raise Error("NotFittedError: this IterativeImputer member is not fitted yet")
    call[].out_cols = 3
    if call[].block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalar_words.unsafe_ptr()), 1, len(slot[].scalar_words), MEMBER_F64)
    elif call[].block == MEMBER_BLOCK_FAMILY:
        call[].dst = MemberMatrix(Int(slot[].statistics.unsafe_ptr()), 1, len(slot[].statistics), MEMBER_F32)
    elif call[].block >= II_BLOCK_INITIAL and call[].block <= II_BLOCK_INITIAL + 6:
        _initial_export(slot, call)
    elif call[].block == II_BLOCK_STEPS or call[].block == II_BLOCK_FIT_WORDS:
        _steps_export(slot, call)  # rt4r2-rest: by name only, for the core's digest
    else:
        raise Error("member ABI: an IterativeImputer member has no fitted-state block " + String(call[].block))


# ---------------------------------------------------------------- the entry
def _owner(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return II_OWNER_CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        _transform(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    else:
        member_unsupported("IterativeImputer", operation)
    return 0


def meta_iterimp_owner_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of a C IterativeImputer (module note). Never published: the C admission names it in the
    plan (core/meta_admit_select.mojo), so no table holds it."""
    try:
        var word = _owner(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
