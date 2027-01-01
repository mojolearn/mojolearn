# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
(count first; -1: one number for every column). Word 0 is META_ITERIMP. Word 1 is 0, or THE IMPUTER'S OWN ENTRY (lane
w35-core, core/meta_iterimp_words.mojo II_OWNER_STORE), which the IMPUTER PLAN owns (released with it by the C free,
deep-copied with it) and this state only reads, once at NEW (`seam_meta_iterimp_wrapped`): its one nested plan is the
supplied estimator's as it stands in THIS copy (a meta-estimator's own plan store copy, a CV leaf's own cv splitter
spec, and for a meta-estimator another library made, that library's member, route and clone). Every imputation step's
state is made from it (`member_new`, as Bagging's units over a nested Pipeline), refitted on that step's rows and freed
with the fit, exactly as a leaf estimator's steps; a search, or a carrier of a search, is admitted again for each step
first (x_prep/iterimp_run.mojo `_member_step`, word II_OWNER_RENEW), and each step's admitted entry is kept beside its
state (`step_entries`) and released with it.

THE STATE: a slot of this file's own store (`_STORE`, process-wide by name; compiled into the C library only, so one
copy). It holds the NEW words, its META_ITERIMP state of core/ensemble_member.mojo (`inner`, made at NEW, freed at
FREE), the supplied estimator's plan (rebuilt at NEW with this library's route), and after a fit: the initial
imputer's statistics and fill, the kept / empty / indicator columns, the bounds, the counts, the generator word, the
ridge's run words (`rounds`, its fitted vectors are views of them, as the door's arrays were) or the supplied
estimator's STEP STATES (owned: freed at the next fit and at FREE; the Python door hands each to a clone of the
estimator in imputation_sequence_), and the steps' fit notices (MEMBER_BLOCK_NOTICES).

THE SAVE (lane iterimp-save, 2026-12-10; section "THE SAVE" below): a fitted state answers EXPORT by index and IMPORT,
the walk core/member_meta_archive.mojo saves and loads (model file, state blob, every adapter's pickle and copy), with
the supplied estimator's step states as its nested states; a loaded state transforms with the same bits.

FITTED ESTIMATORS READ BACK (core/schema/ensemble_select.json): initial_imputer_ is a fitted SimpleImputer state the
caller owns (`_initial_export`), imputation_sequence_ a result that holds each step's (ensemble/meta_admit_result.mojo).
A LabelPropagation / LabelSpreading step reads -1 as unlabeled (C43, the schema row's `unlabeled`; x_prep/iterimp_run.mojo
`iterimp_unlabeled_codes`).

Cost (AGENTS.md "Care"): per construction one route read, one capability call and one NEW of the inner state; per
fit the door's UNPACK words (a handful of lists over the columns), the kind's RUN, and ONCE the transform steps (the
ridge's IterImpStep list; a supplied estimator's IterImpHeldStep list lent to the kind's state, its classifier code
type asked once: audit-p3-e1d, they were rebuilt and re-adopted per transform); per transform one copy of the ridge's
step list (the request owns it), the initial imputer's request and the kind's RUN; the result copied once into the
caller's dst (the door's `_take2` copied it once into an Array). Nothing per row here.
Serial by nature: the programs and the steps are Gauss-Seidel sweeps (x_prep/iterimp_run.mojo module note); each
stage runs across the cores or the device inside the RUN.
"""
from std.memory import unsafe_memcpy, bitcast
from core.entry_table import EntryRef
from core.meta_iterimp_words import MetaIterImpSteps  # audit verify-parts: moved there, imported back
from core.member_plan_own import member_plan_own_read  # lane nested-meta P3 a4: the estimator's own words
from core.abi.abi_core import (
    MemberPlan, MemberRef, MemberCall, MemberMatrix, member_call, member_call_from_spans, member_call_of, member_free,
    member_new, member_unsupported, member_output_dtype, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_PREDICT, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_NOTICES, MEMBER_CAN_CLASSIFIER,
    MEMBER_CAN_PREDICT_STD, MEMBER_BORROWS_FIT, MEMBER_GIL_DOOR, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_NOTICES, MEMBER_SCOPE_NONE,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_COLS_ZERO_WIDTH
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_HELD
# lane iterimp-save (2026-12-10): THE SAVE WALK (EXPORT by index, IMPORT; section "THE SAVE" below)
from core.abi.abi_core import MEMBER_OP_IMPORT, MEMBER_CAN_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE
from core.member_dtypes import MEMBER_I64
from core.abi.abi_given import MEMBER_ROWS_TOGETHER
from core.meta_words import META_BLOCK_NESTED, META_EXPORT_RELEASE, META_EXPORT_REFUSED
# audit w1027a: the fit's own imputation in a slot the fit makes (`_fit`, the CAPABILITIES answer)
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_SLOT
# lane w1132c: X and the answer in a caller's slots
from core.io.io_core import (
    MemberHandoff, member_handoff_put, member_handoff_free, member_handoff_route, member_handoff_routes_match,
)
from core.io.io_fit_output import member_slot_asked, member_slot_unmade
from core.io.io_enter import MemberHanded
from core.fold_x_word import fold_x_slot
from core.abi.abi_residency import (
    MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT,
    MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_Y_FIT, MEMBER_CODES_OF_DECISION, MEMBER_CODES_OF_PROBA, MEMBER_DEVICE_DST_CODES,
)
from core.member_handed_dst import MemberHandedDst
from x_prep.prep_x_record import PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH, PREP_ROUTE_RANGES, PREP_ROUTE_DEV_PUT
from x_prep.iterimp_native_runner import iterimp_words
from core.sparse_result import dense_f32_result  # fix-csmoke audit: fit_transform's held output (a leaf module)
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_GP, MEMBER_FAMILY_XLINEAR
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.member_schema_cache import schema_estimator_ref
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
# lane untangle3 (O6): the META member's ITERIMP words from core, its entry and the steps' loan through its seam (the meta
# unit compiles the member), so the prep stack imports no META member code
from core.meta_words import META_ITERIMP, META_PARAM_COUNT
from ensemble.seam_meta_iterimp import seam_ensemble_member_entry, seam_meta_iterimp_adopt_at
from ensemble.seam_meta_iterimp import seam_meta_iterimp_wrapped  # lane w35-core: THE IMPUTER'S OWN ENTRY
from x_prep.meta_iterimp_run import MetaIterImpFitBox, MetaIterImpApplyBox, MetaIterImpOut
from core.meta_iterimp_words import META_ITERIMP_BOX  # lane seams: moved there from x_prep/meta_iterimp_run.mojo
from x_prep.prep_encode_imputer_run import ImputerFit, ImputerApply
from x_prep.iterimp_run import (
    IterImpFit, IterImpMember, IterImpStep, IterImpApply, iterimp_member_free,
    iterimp_renew_release,  # lane w35-core: THE PER-STEP RENEW's entries
    iterimp_steps_free,  # lane w37-audit: the one release of the step states and their entries
)
from core.meta_iterimp_words import IterImpHeldStep  # audit layer-ens: moved from x_prep/iterimp_run.mojo

# ---------------------------------------------------------------- the NEW words (core/meta_admit_select.mojo)
# lane seams (2026-12-10): II_OWNER_KIND .. II_OWNER_HEAD and II_OWNER_CAPABILITIES (with lane iterimp-save's
# MEMBER_CAN_IMPORT) moved unchanged to core/meta_iterimp_words.mojo (the meta admission names them there, rule b),
# imported back
from core.meta_iterimp_words import (
    II_OWNER_KIND, II_OWNER_STORE, II_OWNER_FAMILY, II_OWNER_NESTED_KIND, II_OWNER_INDEX, II_OWNER_MASK, II_OWNER_MARK,
    II_OWNER_MISSING, II_OWNER_POSTERIOR, II_OWNER_MAX_ITER, II_OWNER_TOL, II_OWNER_NNF, II_OWNER_STRATEGY,
    II_OWNER_FILL, II_OWNER_ORDER, II_OWNER_SKIP, II_OWNER_SEED_LO, II_OWNER_SEED_HI, II_OWNER_INDICATOR,
    II_OWNER_KEEP_EMPTY, II_OWNER_QSELECT, II_OWNER_STATS, II_OWNER_WORK, II_OWNER_REGION, II_OWNER_HEAD,
    II_OWNER_CAPABILITIES, II_OWNER_RENEW, II_OWNER_MASK_HIGH, II_OWNER_MASK_SHIFT,
)
#: MEMBER_BLOCK_SCALARS: [n_features_in_, n_iter_, n_features_with_missing_, the output width].
comptime II_OWNER_SCALARS = 4
#: (lane lack-a2) initial_imputer_: its spec words, then its five fitted blocks (`_initial_export`), by name only
comptime II_BLOCK_INITIAL = MEMBER_BLOCK_FAMILY + 10
#: rt4r2-rest (2026-12-08): by name only, for the core's digest (core/member_digest.mojo; core/schema/
#: ensemble_select.json `_steps`, `_fit_words`): the built-in ridge's fitted steps transform reads (float32, `_steps_export`)
#: and the fitted index lists, bounds and supplied steps' features / neighbours / classes (float64)
comptime II_BLOCK_STEPS = MEMBER_BLOCK_FAMILY + 20
comptime II_BLOCK_FIT_WORDS = MEMBER_BLOCK_FAMILY + 21
#: lane iterimp-save (2026-12-10): THE SAVE WALK's blocks (section "THE SAVE"), in their EXPORT-by-index order; the
#: supplied estimator's step states go between STEP_WORDS and HEAD under META_BLOCK_NESTED (the META walk's name)
comptime II_SAVE_STATISTICS = MEMBER_BLOCK_FAMILY + 30  # float32 1 x d: the initial imputer's statistics_
comptime II_SAVE_FILL = MEMBER_BLOCK_FAMILY + 31        # float32 1 x d: its fill (empty: the statistics are the fill)
comptime II_SAVE_KEEP = MEMBER_BLOCK_FAMILY + 32        # int64: the kept columns
comptime II_SAVE_EMPTY = MEMBER_BLOCK_FAMILY + 33       # int64: the empty kept positions
comptime II_SAVE_BOUNDS = MEMBER_BLOCK_FAMILY + 34      # float64 1 x 2dk: the kept columns' min / max pairs
comptime II_SAVE_INDICATOR = MEMBER_BLOCK_FAMILY + 35   # int64: the indicator columns
comptime II_SAVE_STEP_INDEX = MEMBER_BLOCK_FAMILY + 36  # int64 steps x 4: [feature, has neighbours, count, side/classes]
comptime II_SAVE_STEP_NBL = MEMBER_BLOCK_FAMILY + 37    # int64: every step's neighbours, in step order
comptime II_SAVE_STEP_WORDS = MEMBER_BLOCK_FAMILY + 38  # float32: the ridge's step words, or the steps' classes
#: int64 1 x 11, the walk's last block: [d, shared, n_missing, n_iter, the generator word's bits, the posterior step,
#: the output width, has a supplied estimator, the ridge's posterior steps, the supplied estimator's family, its kind
#: (-1, -1: the built-in ridge)]
comptime II_SAVE_HEAD = MEMBER_BLOCK_FAMILY + 39
comptime II_SAVE_HEAD_WORDS = 11
comptime II_SAVE_INDEX_WORDS = 4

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
    # lane w35-core (THE PER-STEP RENEW): each step's admitted plan store entry (0: none), beside its state, released
    # with it (`_free_steps`) when `renew` (the flag of word II_OWNER_RENEW; 0: the estimator is not renewed) is set
    # (lane w42-compile-fix: a flag, was the renew entry's code address; the entry is the late-bound II_RENEW_LATE_KEY)
    var step_entries: List[Int]
    var renew: Int
    # lane w37-audit (THE CARRIED STEP ENTRIES): 1 when `step_entries` are released through the renew entry (the fit's
    # `renew`, or a carried fit's: a set_params carry hands the entries over with the step states, `_save_export` /
    # `_import`, and the new estimator may renew nothing), 0 with no entry
    var step_renew: Int
    # lane w37-audit (THE FOREIGN STEP): the other library's C state H of a search or a carrier of a search (the
    # imputer's own entry's pair (0, H), read at NEW), whose clone that library fits at every step; 0 otherwise
    var foreign: Int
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
    # lane iterimp-save (section "THE SAVE"): the walk's export words (built per ask, valid until the next ask, fit or
    # free) and the import's staged blocks (read by the completing import, then dropped)
    var save_ints: List[Int64]
    var save_f32: List[Float32]
    var load_head: List[Int]
    var load_index: List[Int]
    var load_nbl: List[Int]
    var load_words: List[Float32]

    def __init__(out self):
        self.nested_aux = List[Float32]()
        self.save_ints = List[Int64]()
        self.save_f32 = List[Float32]()
        self.load_head = List[Int]()
        self.load_index = List[Int]()
        self.load_nbl = List[Int]()
        self.load_words = List[Float32]()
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
        self.step_entries = List[Int]()
        self.renew = 0
        self.step_renew = 0
        self.foreign = 0
        self.step_j = List[Int]()
        self.step_nbl = List[List[Int]]()
        self.step_classes = List[List[Float32]]()
        self.notices = List[Float64]()
        self.scalar_words = List[Float64]()
        self.steps_words = List[Float32]()
        self.fit_words = List[Float64]()
        self.initial_words = List[Float64]()
        self.initial_keep = List[Float32]()


#: a released or made-up handle's refusal, in this family's own words (the store's `gone` parameter)
comptime _OWNER_GONE = "RuntimeError: mojolearn: this IterativeImputer member state was released"

# One store per process by name: this file is compiled into the C library only (SECOND BINARY: none).
# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as _OwnerStore /
# _slot_address / _mint / _lookup / _release (same lock, same handle words, the same refusal words through `gone`,
# chunk 64 kept); FREE's state is dropped after the store's unlock (was: under it). The too-many refusal now reads the
# store's one form "too many live IterativeImputer member states" (was "... IterativeImputer states"). V6 / 6: the slot
# moved (generation / live from the slot to the store's cell; the store became MemberStoreTable[_OwnerSlot]). V5: the
# save walk's words (lane iterimp-save, 2026-12-10); V4: _OwnerSlot.nested_aux and the MemberPlan change (lane
# nested-meta, 2026-12-09); V3: rt4r2-rest slot fields; V2 (lane lack-a2): initial_words / initial_keep.
# V8 (lane w35-core): _OwnerSlot.step_entries and renew (THE PER-STEP RENEW). V9 (lane w37-audit): step_renew, foreign.
# V10 (2026-12-22: MemberPlan gained log_proba_op / _query / _dtype, lane w695b).
comptime _STORE = MemberStore[_OwnerSlot, "MojolearnIterImpOwnerStoreV11", 11, "IterativeImputer", _CHUNK, _INDEX_SPAN, _OWNER_GONE]
comptime _SlotPtr = MutPointer[_OwnerSlot, MutUntrackedOrigin]


# ---------------------------------------------------------------- NEW / FREE
def _bounds_at(words: List[Float64], at: Int, mut values: List[Float64], mut scalar: Bool) raises -> Int:
    """One bound's words at `at` (count first; -1: one number for every column): read into `values`; the next
    word's index."""
    if at >= len(words):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IterativeImputer member's min_value or max_value words are missing")
    var count = Int(words[at])
    values = List[Float64]()
    if count < 0:
        if at + 1 >= len(words):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IterativeImputer member's min_value or max_value words are missing")
        values.append(words[at + 1])
        scalar = True
        return at + 2
    if at + 1 + count > len(words):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IterativeImputer member's min_value or max_value words are missing")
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
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IterativeImputer is made by name (mojolearn_estimator_new_named), which writes the "
            + "words of its estimator")
    var src = _F64P(unsafe_from_address=call[].params)
    var words = List[Float64](capacity=count)
    for i in range(count):  # small-loop(the NEW words, once per construction)
        words.append(src[unsafe_offset=i])
    if Int(words[II_OWNER_KIND]) != META_ITERIMP:
        raise Error("mojolearn: internal error (please report it): an IterativeImputer owner's word 0 is META_ITERIMP")
    var m = Int(words[II_OWNER_HEAD])
    var nested_at = II_OWNER_HEAD + 1
    if m < 0 or nested_at + m > count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IterativeImputer member's estimator words end early")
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
    var store = Int(slot.words[II_OWNER_STORE])
    if family >= 0:
        if family == MEMBER_FAMILY_ENSEMBLE and (
                m != META_PARAM_COUNT or Int(slot.words[nested_at]) == META_ITERIMP or store == 0):
            # THE NESTED META (lane w33-iterimp): a meta-estimator's six plan words, held by the imputer's own plan
            # store entry (word II_OWNER_STORE, core/meta_admit_select.mojo `_admit_iterimp`); its states are made from
            # that entry's plan on this library's META route (`member_route` of ENSEMBLE: `meta_route`), as Bagging's
            # units over a nested Pipeline. Anything else is not an admission's words
            raise Error("mojolearn: internal error (please report it): an IterativeImputer owner's meta-estimator words are held by the plan store entry "
                + "its plan owns (an internal error; please report it)")
        var nested = member_route(family, Int(slot.words[II_OWNER_NESTED_KIND]), MEMBER_ROUTE_DEVICE_DEFAULT,
                                  MEMBER_ROUTE_MODE_DEFAULT, -1)
        nested.kind = Int(slot.words[II_OWNER_NESTED_KIND])
        nested.params = List[Float64](capacity=m)
        for k in range(m):  # small-loop(the supplied estimator's NEW words, once per construction)
            nested.params.append(slot.words[nested_at + k])
        if store != 0:
            # THE IMPUTER'S OWN ENTRY (lane w35-core; module note): the estimator's words as THIS copy holds them (the
            # admission's tail named the first copy's spec, nested copy or foreign clone); for a meta-estimator another
            # library made, that library's member and route with them (core/meta_admit.mojo `_meta_nested_foreign`:
            # every step runs there, as a carrier's per-fit nested states do). One seam read per construction
            var foreign = 0
            var wrapped = seam_meta_iterimp_wrapped(store, foreign)
            if len(wrapped.params) != m or wrapped.family != family or wrapped.kind != nested.kind:
                raise Error("mojolearn: internal error (please report it): an IterativeImputer owner's plan store entry holds another estimator than "
                    + "its words name")
            nested.params = wrapped.params.copy()
            if foreign != 0:
                nested.member = wrapped.member
                nested.route = wrapped.route
                # lane w37-audit (THE FOREIGN STEP): a search or a carrier of one (the renew word set): each step is
                # H's clone fitted by its library (x_prep/iterimp_run.mojo `iterimp_foreign_step`)
                if Int(slot.words[II_OWNER_RENEW]) != 0:
                    slot.foreign = foreign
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
        slot.nested_mask = Int(slot.words[II_OWNER_MASK]) | (Int(slot.words[II_OWNER_MASK_HIGH]) << II_OWNER_MASK_SHIFT)
        slot.nested_index = Int(slot.words[II_OWNER_INDEX])
        slot.renew = Int(slot.words[II_OWNER_RENEW])  # lane w35-core: 0 unless a search is renewed per step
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
        handle = _STORE.mint(slot^)
    except error:
        member_free(inner, made)  # the slot was not kept: its inner state goes here
        raise error^
    call[].state = handle


def _free_steps(slot: _SlotPtr):
    """The step states this state owns are freed, then each step's admitted plan store entry (lane w35-core, THE
    PER-STEP RENEW: after its state, which was made from it); never raises. Moved unchanged out of `_drop_fit` (lane
    iterimp-save: the save walk's import of META_BLOCK_NESTED frees a previous partial import's states first). Lane
    w37-audit: the one release body (x_prep/iterimp_run.mojo `iterimp_steps_free`, which a FOREIGN step's C state goes
    through too), through the entries' own address, which a carried fit brought with them."""
    iterimp_steps_free(slot[].nested, slot[].step_states, slot[].step_renew, slot[].step_entries)
    slot[].step_renew = 0


def _drop_fit(slot: _SlotPtr):
    """What a fit kept goes (the step states this state owns, the ridge's run words); never raises. Before a fit and
    at FREE."""
    _free_steps(slot)
    slot[].ridge_steps = List[IterImpStep]()  # views of the rounds words freed below
    slot[].rounds.free()
    slot[].fitted = False


def _free(call: _CallPtr) raises:
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    _drop_fit(slot)
    if slot[].inner != 0:
        var inner = MemberCall(slot[].inner_plan.route, slot[].inner)
        member_free(slot[].inner_plan, inner)
        slot[].inner = 0
    _ = _STORE.release(call[].state)  # the state is dropped here, after the store's unlock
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


def _written(call: _CallPtr, ran: MetaIterImpOut) raises:
    """`_write` of a result the run left in the caller's slot (lane w1132c): its shape checked, nothing copied."""
    if call[].dst.rows != ran.rows or call[].dst.cols != ran.cols:
        raise Error("TypeError: an IterativeImputer member writes transform as float32 rows of its " + String(ran.cols)
                    + " columns")
    call[].out_cols = ran.cols


def _image_leaves(slot: _SlotPtr) -> Bool:
    """The x_prep image of this state runs a program over slots and leaves its answer in one: the routes where
    x_prep/prep_member.mojo's transforms do (the put, the ranges, an output or scratch entry)."""
    var has = slot[].inner_plan.route.flags
    return ((has & PREP_ROUTE_DEV_PUT) != 0 and (has & PREP_ROUTE_RANGES) != 0
            and (has & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0 and member_handoff_route(slot[].inner_plan.route))


def _steps_there(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """`IterImpMember.there` (lane w1132c): the supplied estimator is on the imputer's own image route, its fit reads X and
    y, and its predict reads X and leaves its answer, in slots: a regressor's float32 values, a classifier's class codes,
    said or read off its scores there. Not under sample_posterior (its draws are one
    stream, each step's beginning where the last ended after its rejections, core/normal_dist_helpers_run.mojo
    `truncnorm_draws`: serial by nature, over the host's float64), nor another library's estimator, whose steps that library
    fits and predicts on host rows (x_prep/iterimp_run.mojo `iterimp_foreign_step`).
    A META-ESTIMATOR (lane w1184), a search admitted again at each step among them: `nested_mask` is an unfitted one's, which
    cannot say where its predictions go before its fit chose its members, so its fit's two bits decide here and each fitted
    step's state is asked before it predicts (`_member_put`)."""
    var reads = MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_X_PREDICT
    var mask = slot[].nested_mask
    var leaves = (mask & MEMBER_DEVICE_DST_PREDICT) != 0
    if (mask & MEMBER_CAN_CLASSIFIER) != 0:
        leaves = (((mask & MEMBER_DEVICE_DST_CODES) != 0
                   or (leaves and (mask & (MEMBER_CODES_OF_DECISION | MEMBER_CODES_OF_PROBA)) != 0))
                  and slot[].nested_index >= 0)  # (its codes are coded there: `_member_classes_there`)
    if slot[].nested.family == MEMBER_FAMILY_ENSEMBLE:
        reads = MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT
        leaves = (mask & MEMBER_CAN_CLASSIFIER) == 0 or slot[].nested_index >= 0
    return (slot[].has_member and (mask & reads) == reads and leaves
            and slot[].words[II_OWNER_POSTERIOR] == 0.0 and slot[].foreign == 0
            and _image_leaves(slot) and member_handoff_routes_match(slot[].inner_plan.route, slot[].nested.route))


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    """IterativeImputer.fit / fit_transform (module note: the door's `_fit_transform` with its UNPACK from the NEW
    words and its PACK into this state)."""
    _drop_fit(slot)
    slot[].notices = List[Float64]()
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
            # C43 (wave34, parity_a members row 13): a LabelPropagation / LabelSpreading step reads -1 as unlabeled
            # (x_prep/iterimp_run.mojo `iterimp_unlabeled_codes`); one schema read per fit
            member.unlabeled = classifier and slot[].nested_index >= 0 and schema_estimator_ref(
                slot[].nested_index)[].unlabeled
            # lane w35-core (THE PER-STEP RENEW): a search, or a carrier of a search, admitted again at every step from
            # the imputer's own entry (its source state, or the carrier copy it holds); 0 for every other estimator
            member.renew = slot[].renew
            member.store = Int(slot[].words[II_OWNER_STORE])
            member.foreign = slot[].foreign  # lane w37-audit: THE FOREIGN STEP (0 for every other estimator)
            member.there = _steps_there(slot, call)
            admitted = True
    # UNPACK: `_initial_request` :597-622 and `_fit_request` :639-655, from the NEW words
    ref w = slot[].words
    var mark = w[II_OWNER_MARK] != 0.0
    var missing = w[II_OWNER_MISSING]
    var stats = w[II_OWNER_STATS] != 0.0
    var init = ImputerFit(n, d, 0, mark, missing, Int(w[II_OWNER_STRATEGY]), w[II_OWNER_QSELECT] != 0.0, stats,
                          w[II_OWNER_FILL], w[II_OWNER_KEEP_EMPTY] != 0.0)
    var rng = (UInt64(Int(w[II_OWNER_SEED_HI])) << 32) | UInt64(Int(w[II_OWNER_SEED_LO]))
    # THE FIT'S OWN OUTPUT IN A SLOT (audit w1027a; core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT): a carrier whose next
    # step reads this fit's imputation on the device asks it with a hand-off dst of no slot. The run then keeps the
    # result in a slot it makes (`MetaIterImpFitBox.kept`), so the result is arena words, never the image's output
    # region, which goes to the host (`region` False for such a fit: the same stages and the same words, placed in the
    # arena). Two compares a fit
    var slotted = call[].fit_output == MEMBER_OP_TRANSFORM and member_slot_asked(call[].dst)
    var request = IterImpFit(init^, n, d, mark, missing, stats, w[II_OWNER_WORK] != 0.0,
                             w[II_OWNER_REGION] != 0.0 and not slotted and call[].dst.data >= 0,
                             Int(w[II_OWNER_ORDER]), w[II_OWNER_SKIP] != 0.0, posterior,
                             w[II_OWNER_INDICATOR] != 0.0, Int(w[II_OWNER_MAX_ITER]), Int(w[II_OWNER_NNF]),
                             w[II_OWNER_TOL], rng, _per_bound(slot[].lo, slot[].lo_scalar, d),
                             _per_bound(slot[].hi, slot[].hi_scalar, d))
    # RUN: the kind's FIT on this state's META_ITERIMP state (the door's GIL word: MEMBER_GIL_DOOR on its route)
    var box = MetaIterImpFitBox(request^, member^, has_member, admitted, MEMBER_GIL_DOOR)
    box.want_slot = slotted
    # (lane w1132c) fit_transform into the caller's slot (its word: `MemberHandedDst` in the ABI entry), or a plain fit
    var given = call[].dst.data < 0 and call[].fit_output == MEMBER_OP_TRANSFORM and not slotted
    if given:
        box.into = fold_x_slot(call[].dst.data)
    box.unread = call[].fit_output != MEMBER_OP_TRANSFORM
    var in_slot = MemberHandoff()  # the slot this fit answers; freed below unless it becomes the caller's
    var handed_over = False
    var run = MemberCall(slot[].inner_plan.route, slot[].inner)
    run.x = call[].x
    run.params = Int(Pointer(to=box))
    run.param_count = META_ITERIMP_BOX
    run.scope = MEMBER_SCOPE_NONE
    try:
        _ = member_call(slot[].inner_plan.member, MEMBER_OP_FIT, run)
    except error:
        swap(slot[].notices, box.fit.notices)  # the warnings of the steps up to the refusal (`_export`)
        var made = box.member.copy()  # a copy: `box.fit` is borrowed mutably beside it (the door's `run_member`)
        iterimp_member_free(made, box.fit)  # the step states made so far (none after the RUN's own cleanup)
        box.out.free()
        box.rounds.free()
        try:
            member_handoff_free(box.kept)  # audit w1027a: a slot the run handed out before the FIT raised (none as a rule)
        except:
            pass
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
            swap(slot[].step_entries, box.fit.entries)  # lane w35-core: each step's admitted entry, with its state
            box.fit.entries = List[Int]()
            slot[].step_renew = slot[].renew if len(slot[].step_entries) > 0 else 0  # lane w37-audit: their release
            swap(slot[].step_j, box.fit.seq_j)
            swap(slot[].step_nbl, box.fit.seq_nbl)
            swap(slot[].step_classes, box.fit.classes)
            swap(slot[].notices, box.fit.notices)  # the steps' fit notices, in step order (:1040)
        slot[].out_cols = box.out.cols
        if slotted:
            # audit w1027a: the slot the run left the result in (the built-in ridge's rounds, or the indicator's
            # program: none of its words is uploaded again); else, for a result that is host words when the fit ends
            # (a supplied estimator's rounds are host member calls; fewer than two kept features and no indicator: the
            # initial fill; an image without the range runner), ONE upload, counted as a crossing
            # (core/member_device_io.mojo `member_handoff_put`, RUC_HANDOFF). Read here, before the ridge's rounds
            # take `box.out`'s words below
            swap(in_slot, box.kept)
            if not in_slot.given() and box.out.rows * box.out.cols > 0:
                in_slot = member_handoff_put(call[].route, box.out.address(), box.out.rows, box.out.cols)
        elif given:
            _written(call, box.out)  # (lane w1132c: the run left it there)
        elif call[].fit_output == MEMBER_OP_TRANSFORM and not call[].dst.given() and call[].result_sink != 0:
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
            seam_meta_iterimp_adopt_at(slot[].inner, Int(Pointer(to=lent)), MEMBER_GIL_DOOR)
            _ = len(lent)  # the loan took the steps through this address
        slot[].scalar_words = [Float64(d), Float64(slot[].n_iter), Float64(slot[].n_missing), Float64(slot[].out_cols)]
        slot[].fitted = True
        if slotted:
            # audit w1027a (MEMBER_FIT_OUTPUT_SLOT): the slot is the caller's from here (nothing above this line can
            # raise after it); an output of no word answers no slot and its width
            var answered = in_slot.view() if in_slot.given() else member_slot_unmade(n)
            answered.cols = slot[].out_cols
            answered.stride = slot[].out_cols
            call[].dst = answered
            call[].out_cols = slot[].out_cols
            handed_over = True
    finally:
        var held = box.member.copy()  # a copy: `box.fit` is borrowed mutably beside it (the door's `run_member`)
        iterimp_member_free(held, box.fit)  # nothing when the states became this state's
        box.out.free()  # nothing when kept as the rounds words
        box.rounds.free()
        if not kept_rounds:
            slot[].rounds = MetaIterImpOut()
        if not handed_over:
            # audit w1027a: a fit that raises after its run made a slot frees it itself (MEMBER_FIT_OUTPUT_SLOT); two
            # tests of empty values for every other fit
            try:
                member_handoff_free(box.kept)  # (the run's, when the PACK raised before it was read)
                member_handoff_free(in_slot)
            except:
                pass  # (the fit's own refusal stands; the store keeps the slot)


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
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(state))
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
    var steps_at = Int(Pointer(to=no_steps)) if slot[].has_member else Int(Pointer(to=slot[].ridge_steps))
    var request = IterImpApply(init^, fill_address, n, d, mark, missing, w[II_OWNER_WORK] != 0.0,
                               w[II_OWNER_REGION] != 0.0 and call[].dst.data >= 0, Int(Pointer(to=slot[].keep)),
                               Int(Pointer(to=slot[].bounds)), Int(Pointer(to=slot[].indicator)), posterior,
                               Int(slot[].rng & 0x7FFFFFFF), slot[].post_step, steps_at)
    request.empty_at = Int(Pointer(to=slot[].empty))
    # a supplied estimator's steps: lent to the kind's state once per fit (`_fit`, `meta_iterimp_adopt`)
    var box = MetaIterImpApplyBox(request^, slot[].rng)
    if call[].dst.data < 0:  # (lane w1132c) the caller's slot, its word
        box.into = fold_x_slot(call[].dst.data)
    box.there = _steps_there(slot, call)
    var run = MemberCall(slot[].inner_plan.route, slot[].inner)
    run.x = call[].x
    run.params = Int(Pointer(to=box))
    run.param_count = META_ITERIMP_BOX
    run.scope = MEMBER_SCOPE_NONE
    try:
        _ = member_call(slot[].inner_plan.member, MEMBER_OP_TRANSFORM, run)
        # PACK: a supplied estimator's draws advance `_rng` (:1454), the ridge's posterior its `_post_step` (:1506)
        if slot[].has_member:
            slot[].rng = box.rng
        else:
            slot[].post_step = box.post_step
        if box.into >= 0:
            _written(call, box.out)
        else:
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
    without add_indicator), as the Prep member answers SimpleImputer's (x_prep/prep_member.mojo `_outputs`)."""
    call[].out_dtype = MEMBER_F32
    call[].classes = 0
    if call[].flags != MEMBER_OP_TRANSFORM:
        member_unsupported("IterativeImputer", call[].flags)
        return
    var keep_empty = False
    var indicator = True
    if call[].state != 0:
        var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        if slot[].fitted:
            # (lane w696c: every column empty at fit and dropped is scikit-learn's (n, 0), a size: ZERO COLUMNS)
            call[].out_cols = slot[].out_cols if slot[].out_cols > 0 else MEMBER_COLS_ZERO_WIDTH
            return
        keep_empty = slot[].words[II_OWNER_KEEP_EMPTY] != 0.0
        indicator = slot[].words[II_OWNER_INDICATOR] != 0.0
    elif call[].params and call[].param_count > II_OWNER_HEAD:
        var src = _F64P(unsafe_from_address=call[].params)
        keep_empty = src[unsafe_offset=II_OWNER_KEEP_EMPTY] != 0.0
        indicator = src[unsafe_offset=II_OWNER_INDICATOR] != 0.0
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
    raise Error("mojolearn: IterativeImputer is not fitted yet: its output width is known after its fit")


def _initial_export(slot: _SlotPtr, call: _CallPtr) raises:
    """`initial_imputer_` (lane lack-a2; decision (d) with "state_fitted", core/member_host_door.mojo
    `member_host_attribute_state`): the fitted SimpleImputer the fit ran first, as a NEW fitted state of the PREP
    family. II_BLOCK_INITIAL: its spec words [kind 7, then its ten NEW words (x_prep/prep_member.mojo SimpleImputer:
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
                    out.append(coef[unsafe_offset=k])
                at.offset = slot[].seq_inter[s]
                out.append(_F32P(unsafe_from_address=at.address())[unsafe_offset=0])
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
                            out.append(sig[unsafe_offset=k])
                    at.offset = slot[].post_al[s]
                    var al = _F32P(unsafe_from_address=at.address())
                    out.append(al[unsafe_offset=0])
                    out.append(al[unsafe_offset=1])
                    if dk > 0:
                        at.offset = slot[].post_means[s]
                        var means = _F32P(unsafe_from_address=at.address())
                        for k in range(dk):  # small-loop(one step's posterior means)
                            out.append(means[unsafe_offset=k])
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
    initial imputer's statistics_, float32 1 x d), MEMBER_BLOCK_NOTICES (the steps' fit notices); with
    MEMBER_BLOCK_BY_INDEX, the save walk (lane iterimp-save, `_save_export`: tested first, since index 5 is not the
    notices)."""
    if call[].flags == META_EXPORT_RELEASE and call[].block == META_BLOCK_NESTED:
        _release_steps(slot, call[].classes)  # lane iterimp-save: THE NESTED ADOPTION of a carried fit
        return
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        _save_export(slot, call)
        return
    if call[].block == MEMBER_BLOCK_NOTICES and call[].flags == META_EXPORT_REFUSED:
        # what a refused fit's steps had warned of, answered once (core/meta_words.mojo): the words move to the scratch
        # list the view is of; nothing for a fitted state, whose last fit returned
        var told = List[Float64]()
        if not slot[].fitted:
            swap(told, slot[].notices)
        slot[].fit_words = told^
        call[].dst = MemberMatrix(Int(slot[].fit_words.unsafe_ptr()), 1 if len(slot[].fit_words) > 0 else 0,
                                  len(slot[].fit_words), MEMBER_F64)
        return
    if call[].block == MEMBER_BLOCK_NOTICES:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), 1 if len(slot[].notices) > 0 else 0,
                                  len(slot[].notices), MEMBER_F64)
        return
    if not slot[].fitted:
        raise Error("NotFittedError: This IterativeImputer instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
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
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IterativeImputer member has no fitted-state block " + String(call[].block))


# ---------------------------------------------------------------- THE SAVE (lane iterimp-save, 2026-12-10)
# THE SAVE WALK of a fitted state. core/member_meta_archive.mojo (the model file, the state blob, so every adapter's
# pickle, copy and deepcopy) walks a META state by EXPORT by index and IMPORT; this state kept its fit outside both, so
# every save was refused. EXPORT by index hands out, in this order (`_save_names`): II_SAVE_STATISTICS, _FILL, _KEEP,
# _EMPTY, _BOUNDS, _INDICATOR, _STEP_INDEX, _STEP_NBL, _STEP_WORDS, then (a supplied estimator only) META_BLOCK_NESTED,
# the step states, which the archive saves and loads through THEIR OWN walk as a META's nested states
# (`meta_iterimp_steps` gives their plans and states at the save, `meta_iterimp_nested_plan` the plan the loaded state
# makes them on), and II_SAVE_HEAD last. IMPORT stages the same blocks; the completing one (MEMBER_IMPORT_DONE) checks
# them and rebuilds what `_fit` leaves (`_import_done`):
#   the built-in ridge: the words transform reads (each step's coef and intercept, and with sample_posterior its sigma,
#      alpha and means) are saved PACKED (II_SAVE_STEP_WORDS: per step coef dk + intercept 1, then per posterior step
#      sigma side^2 + alpha 2 + means dk), never the fit's whole run arena (its n x d work words); the load puts them
#      into one new arena (`iterimp_words`, freed as the fit's) at the offsets of that layout and rebuilds `ridge_steps`
#      over it (`_ridge_steps`, as `_fit` does);
#   a supplied estimator: the step states (META_BLOCK_NESTED: this state owns them from that import on), their features,
#      neighbours and classes; the completing import lends them to the kind's state as `_fit` does.
# THE SAME BITS: transform reads the same float32 step words, statistics, fill, kept columns, empty positions, bounds
# and indicators, and the generator word and the posterior step AS THEY ARE NOW (a transform moves them: the loaded
# state's next transform draws what the saved state's next transform would). The supplied estimator's nested settings
# travel as the archive's NAMED value (its live handle's settings, or a foreign library's state blob: lane meta-cross's
# rule, core/member_meta_archive.mojo `_save_template`); its step states are always THIS library's (`_new` makes the
# nested plan on this library's route), so no step is foreign. The fit notices are not carried (the ABI's rule: never in
# a walk; they were raised at the fit).
# HOSTILE BYTES: every index is checked against d or the kept width and every count against the words given before a
# word is used; a refused completing import leaves the state unfitted (transform refuses it in words; FREE frees the
# step states it took).
# Cost (Care): once per save or load; float lists are handed out as views of the state's own words, the int64 and packed
# blocks built per ask (a handful of words per step); nothing on a fit, a transform or a row.
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def meta_iterimp_nested_plan(state: Int) raises -> MemberPlan:
    """The plan C IterativeImputer `state` makes its supplied estimator's step states on (its `nested`, built at NEW on
    this library's route), for the archive's load of a saved state's steps (core/member_meta_archive.mojo `_load_member`
    through core/seam_verify.mojo `seam_meta_iterimp_nested_plan`). Fitted or not (the load asks between its imports).
    Refused in words for a state with the built-in ridge (it has no step states). Once per loaded imputer with step states (the archive copies it per step)."""
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(state))
    if not slot[].has_member:
        raise Error("ValueError: mojolearn: the model bytes hold imputation step states for an IterativeImputer whose "
            + "estimator is the built-in Bayesian ridge (a damaged file)")
    return slot[].nested.copy()


def _save_names(slot: _SlotPtr) -> List[Int]:
    """The save walk's block names in EXPORT-by-index (and IMPORT) order (section note)."""
    var names: List[Int] = [
        II_SAVE_STATISTICS, II_SAVE_FILL, II_SAVE_KEEP, II_SAVE_EMPTY, II_SAVE_BOUNDS, II_SAVE_INDICATOR,
        II_SAVE_STEP_INDEX, II_SAVE_STEP_NBL, II_SAVE_STEP_WORDS,
    ]
    if slot[].has_member:
        names.append(META_BLOCK_NESTED)
    names.append(II_SAVE_HEAD)
    return names^


def _f32_view(address: Int, count: Int) -> MemberMatrix:
    """`count` float32 words at `address` as a 1 x count view (0 x 0 when none)."""
    if count <= 0:
        return MemberMatrix(address, 0, 0, MEMBER_F32)
    return MemberMatrix(address, 1, count, MEMBER_F32)


def _ints_of(values: List[Int]) -> List[Int64]:
    """`values` as int64 words (the walk's int64 blocks)."""
    var out = List[Int64](capacity=len(values))
    for k in range(len(values)):  # small-loop(one fitted index list, once per save)
        out.append(Int64(values[k]))
    return out^


def _ints_out(slot: _SlotPtr, call: _CallPtr, rows: Int, cols: Int):
    """The save words `slot.save_ints` handed out as an int64 rows x cols view (0 x 0 when empty)."""
    if len(slot[].save_ints) == 0:
        call[].dst = MemberMatrix(Int(slot[].save_ints.unsafe_ptr()), 0, 0, MEMBER_I64)
        return
    call[].dst = MemberMatrix(Int(slot[].save_ints.unsafe_ptr()), rows, cols, MEMBER_I64)


def _posterior_steps(slot: _SlotPtr) -> Int:
    """The built-in ridge's steps with posterior words (the first ones: `_ridge_steps` reads s < len(post_sig))."""
    if slot[].has_member:
        return 0
    return min(len(slot[].post_sig), len(slot[].seq_j))


def _save_index(slot: _SlotPtr):
    """II_SAVE_STEP_INDEX into the save words: per step [feature, has neighbours (0 / 1), their count, the ridge's
    posterior sigma side (0: a step without posterior words) or a supplied step's class count (0: a regressor)]."""
    var out = List[Int64]()
    if slot[].has_member:
        for s in range(len(slot[].step_j)):  # driver-loop: over a supplied estimator's fitted steps (one record each)
            out.append(Int64(slot[].step_j[s]))
            out.append(Int64(1))
            out.append(Int64(len(slot[].step_nbl[s]) if s < len(slot[].step_nbl) else 0))
            out.append(Int64(len(slot[].step_classes[s]) if s < len(slot[].step_classes) else 0))
    else:
        var posterior_steps = _posterior_steps(slot)
        for s in range(len(slot[].seq_j)):  # driver-loop: over the fitted imputation steps (one record each)
            var has = s < posterior_steps and slot[].post_has_nbl[s]
            out.append(Int64(slot[].seq_j[s]))
            out.append(Int64(1 if has else 0))
            out.append(Int64(len(slot[].post_nbl[s]) if has else 0))
            out.append(Int64(slot[].post_side[s] if s < posterior_steps else 0))
    slot[].save_ints = out^


def _save_nbl(slot: _SlotPtr):
    """II_SAVE_STEP_NBL into the save words: every step's neighbours in step order (the counts are the index's)."""
    var out = List[Int64]()
    if slot[].has_member:
        for s in range(min(len(slot[].step_j), len(slot[].step_nbl))):  # driver-loop: over the fitted steps
            for k in range(len(slot[].step_nbl[s])):  # small-loop(one step's neighbour features)
                out.append(Int64(slot[].step_nbl[s][k]))
    else:
        for s in range(_posterior_steps(slot)):  # driver-loop: over the fitted posterior steps
            if slot[].post_has_nbl[s]:
                for k in range(len(slot[].post_nbl[s])):  # small-loop(one step's neighbour features)
                    out.append(Int64(slot[].post_nbl[s][k]))
    slot[].save_ints = out^


def _save_words(slot: _SlotPtr):
    """II_SAVE_STEP_WORDS into the save words (section note): the built-in ridge's packed step words, read where
    `_ridge_steps` points transform, or a supplied estimator's classifier steps' classes in step order."""
    var out = List[Float32]()
    if slot[].has_member:
        for s in range(min(len(slot[].step_j), len(slot[].step_classes))):  # driver-loop: over the fitted steps
            for k in range(len(slot[].step_classes[s])):  # small-loop(one classifier step's classes)
                out.append(slot[].step_classes[s][k])
        slot[].save_f32 = out^
        return
    var dk = len(slot[].keep)
    var at = slot[].rounds.copy()
    for s in range(len(slot[].seq_j)):  # driver-loop: over the fitted imputation steps (one record each)
        at.offset = slot[].seq_coef[s]
        var coef = _F32P(unsafe_from_address=at.address())
        for k in range(dk):  # small-loop(one step's coefficients, once per save)
            out.append(coef[unsafe_offset=k])
        at.offset = slot[].seq_inter[s]
        out.append(_F32P(unsafe_from_address=at.address())[unsafe_offset=0])
    for s in range(_posterior_steps(slot)):  # driver-loop: over the fitted posterior steps (one record each)
        var side = slot[].post_side[s]
        at.offset = slot[].post_sig[s]
        var sig = _F32P(unsafe_from_address=at.address())
        for k in range(side * side):  # small-loop(one step's posterior sigma words)
            out.append(sig[unsafe_offset=k])
        at.offset = slot[].post_al[s]
        var al = _F32P(unsafe_from_address=at.address())
        out.append(al[unsafe_offset=0])
        out.append(al[unsafe_offset=1])
        at.offset = slot[].post_means[s]
        var means = _F32P(unsafe_from_address=at.address())
        for k in range(dk):  # small-loop(one step's posterior means)
            out.append(means[unsafe_offset=k])
    slot[].save_f32 = out^


def _save_export(slot: _SlotPtr, call: _CallPtr) raises:
    """EXPORT by index (section "THE SAVE"): block `call.block` of the walk, its name back in `call.block` and the
    walk's block count in `call.out_cols`; valid until the next ask, fit or free. An unfitted state is refused in
    scikit-learn's NotFittedError words (as every member's walk)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This IterativeImputer instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    var names = _save_names(slot)
    var i = call[].block
    if i < 0 or i >= len(names):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IterativeImputer state's save walk has " + String(len(names)) + " blocks; asked "
            + "block " + String(i))
    var name = names[i]
    call[].block = name
    call[].out_cols = len(names)
    if name == II_SAVE_STATISTICS:
        call[].dst = _f32_view(Int(slot[].statistics.unsafe_ptr()), len(slot[].statistics))
    elif name == II_SAVE_FILL:
        # empty when the statistics are the fill (`shared`: transform reads the statistics, `_transform`)
        if slot[].shared:
            call[].dst = _f32_view(0, 0)
        else:
            call[].dst = _f32_view(Int(slot[].fill.unsafe_ptr()), len(slot[].fill))
    elif name == II_SAVE_KEEP:
        slot[].save_ints = _ints_of(slot[].keep)
        _ints_out(slot, call, 1, len(slot[].save_ints))
    elif name == II_SAVE_EMPTY:
        slot[].save_ints = _ints_of(slot[].empty)
        _ints_out(slot, call, 1, len(slot[].save_ints))
    elif name == II_SAVE_BOUNDS:
        var count = len(slot[].bounds)
        call[].dst = MemberMatrix(Int(slot[].bounds.unsafe_ptr()), 1 if count > 0 else 0, count, MEMBER_F64)
    elif name == II_SAVE_INDICATOR:
        slot[].save_ints = _ints_of(slot[].indicator)
        _ints_out(slot, call, 1, len(slot[].save_ints))
    elif name == II_SAVE_STEP_INDEX:
        _save_index(slot)
        _ints_out(slot, call, len(slot[].save_ints) // II_SAVE_INDEX_WORDS, II_SAVE_INDEX_WORDS)
    elif name == II_SAVE_STEP_NBL:
        _save_nbl(slot)
        _ints_out(slot, call, 1, len(slot[].save_ints))
    elif name == II_SAVE_STEP_WORDS:
        _save_words(slot)
        call[].dst = _f32_view(Int(slot[].save_f32.unsafe_ptr()), len(slot[].save_f32))
    elif name == META_BLOCK_NESTED:
        # the step states' handles (the archive reads the states through `meta_iterimp_steps`, not these words). Lane
        # w37-audit (THE CARRIED STEP ENTRIES): with renewed steps, a second row: each step's admitted plan store entry,
        # and one more column (row 0: the entries' renew flag, 1; row 1: 0), so a set_params carry (the one reader of
        # these words, core/member_host_params.mojo) hands the entries over WITH the states (`_import`); the old state
        # lets go of both (`_release_steps`). Was: the old state's FREE released the entries under the carried states
        var n = len(slot[].step_states)
        if slot[].step_renew == 0 or len(slot[].step_entries) != n or n == 0:
            slot[].save_ints = _ints_of(slot[].step_states)
            _ints_out(slot, call, 1, len(slot[].save_ints))
        else:
            var words = slot[].step_states.copy()
            words.append(slot[].step_renew)
            for s in range(n):  # small-loop(the renewed steps' entries, once per carry or save)
                words.append(slot[].step_entries[s])
            words.append(0)
            slot[].save_ints = _ints_of(words)
            _ints_out(slot, call, 2, n + 1)
    else:
        slot[].save_ints = [
            Int64(slot[].d), Int64(1 if slot[].shared else 0), Int64(slot[].n_missing), Int64(slot[].n_iter),
            bitcast[DType.int64](slot[].rng), Int64(slot[].post_step), Int64(slot[].out_cols),
            Int64(1 if slot[].has_member else 0), Int64(_posterior_steps(slot)),
            Int64(slot[].nested.family if slot[].has_member else -1),
            Int64(slot[].nested.kind if slot[].has_member else -1),
        ]
        _ints_out(slot, call, 1, II_SAVE_HEAD_WORDS)


def _release_steps(slot: _SlotPtr, u: Int) raises:
    """THE NESTED ADOPTION (core/meta_words.mojo META_EXPORT_RELEASE, as a META member answers it): step state `u`
    (-1: every one) is let go WITHOUT freeing it (its handle word becomes 0: FREE skips it); the caller owns it now.
    core/member_host_params.mojo's set_params of a fitted state carries the save walk into a new state, which takes the
    step states: the old state releases them before its FREE (and a refused carry's new state releases what it took,
    which are the old state's). Once per carry. Lane w37-audit (THE CARRIED STEP ENTRIES; was the open doubt of lane
    w35-core: the entries stayed this state's and went at its FREE, under the carried states): each step's admitted plan
    store entry (THE PER-STEP RENEW) goes with its state, ONE owner each: the carry's import took both (`_save_export`'s
    second row), so this state lets go of both; the old plan store entry those were made from is adopted by the new
    state's entry (core/member_host_params.mojo, ensemble/meta_admit.mojo `meta_admit_carry`)."""
    if u == -1:
        for s in range(len(slot[].step_states)):  # driver-loop: over the fitted imputation steps (one state each)
            slot[].step_states[s] = 0
        slot[].step_entries = List[Int]()  # the new state's now (or, on a refused carry, back with the old one)
        slot[].step_renew = 0
        return
    if u < 0 or u >= len(slot[].step_states):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IterativeImputer state holds " + String(len(slot[].step_states)) + " step states, "
            + "not step " + String(u))
    slot[].step_states[u] = 0
    if u < len(slot[].step_entries):
        slot[].step_entries[u] = 0  # `iterimp_renew_release` skips a 0


def _load_refusal(what: String) -> Error:
    """The one refusal of a damaged save walk."""
    return Error("ValueError: mojolearn: the IterativeImputer model bytes are malformed: " + what)


def _block_count(call: _CallPtr, dtype: Int, what: String) raises -> Int:
    """The element count of the imported block `call.x` (0: an empty block), refused in words unless it is a dense
    host view of `dtype` (as core/member_meta_archive.mojo `_load_member` hands every block)."""
    var x = call[].x
    if x.rows < 0 or x.cols < 0:
        raise _load_refusal(what + " has a negative shape")
    if x.rows == 0 or x.cols == 0:
        return 0
    if not x.dense_host(dtype):
        raise _load_refusal(what + " is not a dense host block of member dtype " + String(dtype))
    return x.rows * x.cols


def _import_f32(call: _CallPtr, what: String) raises -> List[Float32]:
    var n = _block_count(call, MEMBER_F32, what)
    var out = List[Float32](length=n, fill=Float32(0.0))
    if n > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(out.unsafe_ptr())),
                      src=_F32P(unsafe_from_address=call[].x.data), count=n)
    return out^


def _import_f64(call: _CallPtr, what: String) raises -> List[Float64]:
    var n = _block_count(call, MEMBER_F64, what)
    var out = List[Float64](length=n, fill=0.0)
    if n > 0:
        unsafe_memcpy(dest=_F64P(unsafe_from_address=Int(out.unsafe_ptr())),
                      src=_F64P(unsafe_from_address=call[].x.data), count=n)
    return out^


def _import_ints(call: _CallPtr, what: String) raises -> List[Int]:
    var n = _block_count(call, MEMBER_I64, what)
    var out = List[Int](capacity=n)
    if n > 0:
        var src = _I64P(unsafe_from_address=call[].x.data)
        for k in range(n):  # small-loop(one fitted index list, once per load)
            out.append(Int(src[unsafe_offset=k]))
    return out^


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """IMPORT (section "THE SAVE"): one block of the save walk, staged; with MEMBER_IMPORT_DONE the walk is checked and
    the state rebuilt (`_import_done`). An import into a fitted state starts over (what its fit kept goes, as a fit
    drops it)."""
    if slot[].fitted:
        _drop_fit(slot)
    var name = call[].block
    if name == II_SAVE_STATISTICS:
        slot[].statistics = _import_f32(call, "statistics_")
    elif name == II_SAVE_FILL:
        slot[].fill = _import_f32(call, "the initial fill")
    elif name == II_SAVE_KEEP:
        slot[].keep = _import_ints(call, "the kept columns")
    elif name == II_SAVE_EMPTY:
        slot[].empty = _import_ints(call, "the empty kept positions")
    elif name == II_SAVE_BOUNDS:
        slot[].bounds = _import_f64(call, "the bounds")
    elif name == II_SAVE_INDICATOR:
        slot[].indicator = _import_ints(call, "the indicator columns")
    elif name == II_SAVE_STEP_INDEX:
        slot[].load_index = _import_ints(call, "the step index")
    elif name == II_SAVE_STEP_NBL:
        slot[].load_nbl = _import_ints(call, "the steps' neighbours")
    elif name == II_SAVE_STEP_WORDS:
        slot[].load_words = _import_f32(call, "the step words")
    elif name == META_BLOCK_NESTED:
        if not slot[].has_member:
            raise _load_refusal("step states for an IterativeImputer whose estimator is the built-in Bayesian ridge")
        var handles = _import_ints(call, "the step states")  # read before any is taken: a refusal takes none
        # lane w37-audit (THE CARRIED STEP ENTRIES, `_save_export`): two rows from a set_params carry of renewed steps,
        # the states then the renew flag (1), the entries then 0 (a model file's load hands one row: the states)
        var entries = List[Int]()
        var release = 0
        if call[].x.rows == 2:
            var n = call[].x.cols - 1
            if n < 1 or handles[2 * n + 1] != 0 or handles[n] == 0:
                raise _load_refusal("the step states' two rows do not hold the states, the entries and their release")
            release = handles[n]
            for s in range(n):  # small-loop(the carried steps' entries, once per carry)
                entries.append(handles[n + 1 + s])
            handles.resize(n, 0)
        elif call[].x.rows > 2:
            raise _load_refusal("the step states come in " + String(call[].x.rows) + " rows")
        _free_steps(slot)  # a previous partial import's
        slot[].step_states = handles^  # this state's from here (freed by FREE, the next fit or the next import)
        slot[].step_entries = entries^  # with their release (freed after the states, `_free_steps`)
        slot[].step_renew = release
    elif name == II_SAVE_HEAD:
        slot[].load_head = _import_ints(call, "the head")
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IterativeImputer member imports no block " + String(name))
    if (call[].flags & MEMBER_IMPORT_DONE) != 0:
        _import_done(slot)


def _index_count(index: List[Int], at: Int, left: Int, what: String) raises -> Int:
    """A count of the step index at `at`, refused unless 0 .. `left` (what the staged words still hold)."""
    var count = index[at]
    if count < 0 or count > left:
        raise _load_refusal(what + " counts " + String(count) + " where " + String(left) + " remain")
    return count


def _done_ridge(slot: _SlotPtr, steps: Int, posterior_steps: Int, dk: Int) raises:
    """The completing import of the built-in ridge (section note): the packed step words checked against the index
    and put into one new arena at the offsets of the packed layout; the steps' records set as `_fit` sets them."""
    if posterior_steps < 0 or posterior_steps > steps:
        raise _load_refusal("the head names " + String(posterior_steps) + " posterior steps of " + String(steps))
    var posterior = slot[].words[II_OWNER_POSTERIOR] != 0.0
    if posterior_steps > 0 and not posterior:
        raise _load_refusal("posterior words for an IterativeImputer made with sample_posterior=False")
    if posterior and posterior_steps != steps:
        # transform reads every step's sigma, alpha and means under sample_posterior (a carried fit of
        # sample_posterior=False into True has none)
        raise _load_refusal(String(posterior_steps) + " of " + String(steps) + " steps carry posterior words for an "
            + "IterativeImputer made with sample_posterior=True")
    ref index = slot[].load_index
    ref nbl = slot[].load_nbl
    var seq_j = List[Int](capacity=steps)
    var seq_coef = List[Int](capacity=steps)
    var seq_inter = List[Int](capacity=steps)
    var post_has = List[Bool](capacity=posterior_steps)
    var post_nbl = List[List[Int]](capacity=posterior_steps)
    var post_sig = List[Int](capacity=posterior_steps)
    var post_al = List[Int](capacity=posterior_steps)
    var post_means = List[Int](capacity=posterior_steps)
    var post_side = List[Int](capacity=posterior_steps)
    var at_nbl = 0
    var at = steps * (dk + 1)  # the posterior words follow every step's coef and intercept
    for s in range(steps):  # driver-loop: over the saved imputation steps (one record each)
        var row = II_SAVE_INDEX_WORDS * s
        var j = index[row]
        if j < 0 or j >= dk:
            raise _load_refusal("step " + String(s) + " imputes kept feature " + String(j) + " of " + String(dk))
        seq_j.append(j)
        seq_coef.append(s * (dk + 1))
        seq_inter.append(s * (dk + 1) + dk)
        var has = index[row + 1]
        if s >= posterior_steps:
            if has != 0 or index[row + 2] != 0 or index[row + 3] != 0:
                raise _load_refusal("step " + String(s) + " has posterior words past the posterior steps")
            continue
        var count = _index_count(index, row + 2, len(nbl) - at_nbl, "step " + String(s) + "'s neighbour list")
        var side = index[row + 3]
        # audit iterimp-save: the sigma side is the one the fit made (x_prep/iterimp_run.mojo: max(pp, 1), pp the
        # neighbour count with n_nearest_features, else dk - 1), since transform's OP_II_POST reads pp x pp sigma words
        # from the neighbour mask: a side smaller than that read past the step's saved words
        var fit_side = max(count, 1) if has == 1 else max(dk - 1, 1)
        if (has != 0 and has != 1) or (has == 0 and count != 0) or side != fit_side:
            raise _load_refusal("step " + String(s) + "'s posterior record [" + String(has) + ", " + String(count)
                + ", " + String(side) + "] for " + String(dk) + " kept features")
        var listed = List[Int](capacity=count)
        for k in range(count):  # small-loop(one step's neighbour features)
            var v = nbl[at_nbl + k]
            if v < 0 or v >= dk:
                raise _load_refusal("step " + String(s) + " names neighbour " + String(v) + " of " + String(dk))
            listed.append(v)
        at_nbl += count
        post_has.append(has == 1)
        post_nbl.append(listed^)
        post_sig.append(at)
        at += side * side
        post_al.append(at)
        at += 2
        post_means.append(at)
        at += dk
        post_side.append(side)
    if at_nbl != len(nbl) or at != len(slot[].load_words):
        raise _load_refusal("the steps need " + String(at) + " words and " + String(at_nbl) + " neighbours; the file "
            + "holds " + String(len(slot[].load_words)) + " and " + String(len(nbl)))
    # one new arena holding the packed words (freed with the state's rounds words, `_drop_fit`)
    var arena = iterimp_words(at)
    if at > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=arena),
                      src=_F32P(unsafe_from_address=Int(slot[].load_words.unsafe_ptr())), count=at)
    slot[].rounds.free()
    var rounds = MetaIterImpOut()
    rounds.arena = arena
    rounds.arena_words = at
    slot[].rounds = rounds^
    slot[].seq_j = seq_j^
    slot[].seq_coef = seq_coef^
    slot[].seq_inter = seq_inter^
    slot[].post_has_nbl = post_has^
    slot[].post_nbl = post_nbl^
    slot[].post_sig = post_sig^
    slot[].post_al = post_al^
    slot[].post_means = post_means^
    slot[].post_side = post_side^


def _done_member(slot: _SlotPtr, steps: Int, posterior_steps: Int, dk: Int) raises:
    """The completing import of a supplied estimator (section note): the step states taken (META_BLOCK_NESTED) checked
    against the index, and each step's feature, neighbours and classes set as `_fit` sets them."""
    if posterior_steps != 0:
        raise _load_refusal("ridge posterior words for an IterativeImputer with a supplied estimator")
    if len(slot[].step_states) != steps:
        raise _load_refusal("it holds " + String(len(slot[].step_states)) + " step states for " + String(steps)
            + " steps")
    var classifier = (slot[].nested_mask & MEMBER_CAN_CLASSIFIER) != 0
    # the steps run as `_fit` would admit them on THIS state's settings (a carried fit, core/member_host_params.mojo,
    # may have changed sample_posterior): the same refusals, in `_fit`'s words, before a step is read
    var mask = slot[].nested_mask
    if slot[].words[II_OWNER_POSTERIOR] != 0.0 and (classifier or not _posterior_family(slot[].nested.family)
                                                     or (mask & MEMBER_CAN_PREDICT_STD) == 0):
        raise Error(II_POSTERIOR_WORDS)
    if (mask & (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT)) != (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT):
        var name = String("estimator")
        if slot[].nested_index >= 0:
            name = schema_estimator_ref(slot[].nested_index)[].name.copy()
        raise Error(_has_methods_words(name))
    ref index = slot[].load_index
    ref nbl = slot[].load_nbl
    ref words = slot[].load_words
    var step_j = List[Int](capacity=steps)
    var step_nbl = List[List[Int]](capacity=steps)
    var step_classes = List[List[Float32]](capacity=steps)
    var at_nbl = 0
    var at_words = 0
    for s in range(steps):  # driver-loop: over the saved imputation steps (one record each)
        var row = II_SAVE_INDEX_WORDS * s
        var j = index[row]
        if j < 0 or j >= dk or index[row + 1] != 1 or slot[].step_states[s] <= 0:
            raise _load_refusal("step " + String(s) + " [" + String(j) + ", " + String(index[row + 1]) + "] of "
                + String(dk) + " kept features")
        var count = _index_count(index, row + 2, len(nbl) - at_nbl, "step " + String(s) + "'s neighbour list")
        var classes = _index_count(index, row + 3, len(words) - at_words, "step " + String(s) + "'s classes")
        if classifier != (classes > 0):
            raise _load_refusal("step " + String(s) + " holds " + String(classes) + " classes for a "
                + ("classifier" if classifier else "regressor"))
        var listed = List[Int](capacity=count)
        for k in range(count):  # small-loop(one step's neighbour features)
            var v = nbl[at_nbl + k]
            if v < 0 or v >= dk:
                raise _load_refusal("step " + String(s) + " names neighbour " + String(v) + " of " + String(dk))
            listed.append(v)
        at_nbl += count
        var values = List[Float32](capacity=classes)
        for k in range(classes):  # small-loop(one classifier step's classes)
            values.append(words[at_words + k])
        at_words += classes
        step_j.append(j)
        step_nbl.append(listed^)
        step_classes.append(values^)
    if at_nbl != len(nbl) or at_words != len(words):
        raise _load_refusal("the steps name " + String(at_nbl) + " neighbours and " + String(at_words) + " classes; the "
            + "file holds " + String(len(nbl)) + " and " + String(len(words)))
    slot[].step_j = step_j^
    slot[].step_nbl = step_nbl^
    slot[].step_classes = step_classes^


def _import_done(slot: _SlotPtr) raises:
    """The completing import (section note): the staged blocks checked (every index against d or the kept width,
    every count against the words given), the fit's fields set, the ridge's transform steps built or the supplied
    estimator's lent to the kind's state, as `_fit` leaves them; the staged words dropped. A refusal leaves the state
    unfitted."""
    var head = slot[].load_head.copy()
    if len(head) != II_SAVE_HEAD_WORDS:
        raise _load_refusal("the head holds " + String(len(head)) + " words, not " + String(II_SAVE_HEAD_WORDS)
            + " (it is the walk's last block)")
    var d = head[0]
    var shared = head[1] != 0
    var has_member = head[7] != 0
    if has_member != slot[].has_member:
        raise Error("ValueError: mojolearn: the IterativeImputer model bytes were fitted with "
            + ("a supplied estimator" if has_member else "the built-in Bayesian ridge") + "; this IterativeImputer "
            + "was made with " + ("a supplied estimator" if slot[].has_member else "the built-in Bayesian ridge"))
    var family = slot[].nested.family if has_member else -1
    var kind = slot[].nested.kind if has_member else -1
    if head[9] != family or head[10] != kind:
        # the step states are made on (and transform calls) the supplied estimator's member: the one they were fitted
        # by (a carried fit into another estimator class, or a damaged file, is refused before a step is used)
        raise Error("ValueError: mojolearn: the IterativeImputer's imputation steps were fitted by member family "
            + String(head[9]) + " kind " + String(head[10]) + "; this IterativeImputer's estimator is family "
            + String(family) + " kind " + String(kind))
    if (d < 1 or len(slot[].statistics) != d or (not shared and len(slot[].fill) != d) or head[2] < 0 or head[3] < 0
            or head[5] < 0 or head[6] < 0):
        raise _load_refusal("the head [d " + String(d) + ", n_missing " + String(head[2]) + ", n_iter "
            + String(head[3]) + "] does not match " + String(len(slot[].statistics)) + " statistics and "
            + String(len(slot[].fill)) + " fill words")
    var dk = len(slot[].keep)
    for k in range(dk):  # small-loop(the kept columns, once per load)
        if slot[].keep[k] < 0 or slot[].keep[k] >= d:
            raise _load_refusal("kept column " + String(slot[].keep[k]) + " of " + String(d))
    for k in range(len(slot[].empty)):  # small-loop(the empty kept positions, once per load)
        if slot[].empty[k] < 0 or slot[].empty[k] >= dk:
            raise _load_refusal("empty kept position " + String(slot[].empty[k]) + " of " + String(dk))
    for k in range(len(slot[].indicator)):  # small-loop(the indicator columns, once per load)
        if slot[].indicator[k] < 0 or slot[].indicator[k] >= d:
            raise _load_refusal("indicator column " + String(slot[].indicator[k]) + " of " + String(d))
    if len(slot[].bounds) != 2 * dk:
        raise _load_refusal(String(len(slot[].bounds)) + " bounds for " + String(dk) + " kept columns")
    if len(slot[].load_index) % II_SAVE_INDEX_WORDS != 0:
        raise _load_refusal("the step index holds " + String(len(slot[].load_index)) + " words")
    var steps = len(slot[].load_index) // II_SAVE_INDEX_WORDS
    if has_member:
        _done_member(slot, steps, head[8], dk)
    else:
        _done_ridge(slot, steps, head[8], dk)
    slot[].d = d
    slot[].shared = shared
    if shared:
        slot[].fill = List[Float32]()  # transform reads the statistics (`_transform`)
    slot[].n_missing = head[2]
    slot[].n_iter = head[3]
    slot[].rng = bitcast[DType.uint64](Int64(head[4]))
    slot[].post_step = head[5]
    slot[].out_cols = head[6]
    slot[].notices = List[Float64]()
    if has_member:
        # the held steps lent to this state's META_ITERIMP state, as `_fit` lends them (it borrows; this state owns)
        var lent = _held_steps(slot)
        seam_meta_iterimp_adopt_at(slot[].inner, Int(Pointer(to=lent)), MEMBER_GIL_DOOR)
        _ = len(lent)  # the loan took the steps through this address
    else:
        slot[].ridge_steps = _ridge_steps(slot, slot[].words[II_OWNER_POSTERIOR] != 0.0)
    slot[].scalar_words = [Float64(d), Float64(slot[].n_iter), Float64(slot[].n_missing), Float64(slot[].out_cols)]
    slot[].load_head = List[Int]()
    slot[].load_index = List[Int]()
    slot[].load_nbl = List[Int]()
    slot[].load_words = List[Float32]()
    slot[].fitted = True


# ---------------------------------------------------------------- the entry
def _owner(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return II_OWNER_CAPABILITIES
        # audit w994a: with sample_posterior a missing entry's draw is its place in the call and each transform moves the
        # stream on; a supplied estimator that reads its rows together is asked with the transform's rows
        var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        var drawn = held[].words[II_OWNER_POSTERIOR] != 0.0
        var mask = II_OWNER_CAPABILITIES | (MEMBER_ROWS_TOGETHER if drawn else held[].nested_mask & MEMBER_ROWS_TOGETHER)
        # audit w1027a (core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT; KIND-EXACT and ROUTE-EXACT): the built-in ridge's
        # fit leaves its own imputation in a slot it makes, on the routes whose range runner copies an answer into a
        # slot (the routes where x_prep/prep_member.mojo's transforms leave a hand-off dst in its slot).
        # (lane w1132c) And there every form reads X in a slot and leaves its imputation in the caller's: the ridge's, and a
        # supplied regressor's whose steps stay on the device (`_steps_there`). Any other supplied estimator's rounds are
        # host member calls: the result is host words when the fit ends, and a carrier keeps the host result of
        # MEMBER_FIT_OUTPUT_HELD. A few bit tests per capability question of a state
        if (not held[].has_member and _image_leaves(held)) or _steps_there(held, call):
            mask |= (MEMBER_FIT_OUTPUT_SLOT | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM)
        return mask
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        _transform(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)  # lane iterimp-save: the save walk's blocks (section "THE SAVE")
    else:
        member_unsupported("IterativeImputer", operation)
    return 0


def meta_iterimp_owner_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of a C IterativeImputer (module note). Never published: the C admission names it in the
    plan (core/meta_admit_select.mojo), so no table holds it."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        # (lane w1132c) a hand-off X and dst: their words stand in the call until the operation answered. A NaN is a missing
        # value, so no finite test is made of the slot
        var call = _CallPtr(unsafe_from_address=address)
        var handed = MemberHanded(call, operation, "IterativeImputer", True, True, True)
        var left = MemberHandedDst(call, operation, "IterativeImputer")
        var word = 0
        try:
            word = _owner(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
