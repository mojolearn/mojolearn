# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPLITTER SPEC'S WORDS: the types a cv splitter spec is made of (lane untangle-front, 2026-12-09). Moved unchanged
out of model_selection/ so the shared core may hold a spec: core/member_schema_state.mojo's record keeps a constructed
state's cv spec (`cv_spec`), the split front's seam (capi/split/front/core/seam_split.mojo) returns one, and shared
code never imports family or stack code. Each origin imports its names back, so every caller is unchanged:

  model_selection/msel_split_run.mojo        MSEL_SPLIT_GOLDEN, msel_split_mix64, msel_split_signed32, MselCounterRng
  model_selection/msel_split_plan_run.mojo   MSEL_SIZE_*, msel_seed_refusal, MselSeed, MselSplitRoute,
                                             msel_split_route_none, MselSizeWord, msel_size_none
  model_selection/msel_split_spec_run.mojo   MSEL_SPEC_*, msel_spec_stratified / _has_n_splits / _grouped,
                                             MselSplitSpec, MselSides

Same statements in the same form: no bit moves. Types and small pure helpers only; the plans, fills and the spec
store stay in model_selection/, and so does the counter RNG's draw as a program stage (lane w715: `msel_permute_stage`,
model_selection/msel_split_run.mojo; as a method here it made every unit that holds a state's record compile the
metric program plan)."""
from checks.fixture_rng import splitmix64_finalizer
from core.entry_table import EntryRef, entry_ref_unresolved
from core.native_descriptor_abi import NativeDescriptorCall


# ---- from model_selection/msel_split_run.mojo

comptime MSEL_SPLIT_GOLDEN: UInt64 = 0x9E3779B97F4A7C15


@always_inline
def msel_split_mix64(x: UInt64) -> UInt64:
    """splitmix64's finalizer, the one body (checks/fixture_rng.mojo), under the name the splitters'
    plans import."""
    return splitmix64_finalizer(x)


def msel_split_signed32(v: UInt64) -> Int:
    """A 32-bit word as the signed stage parameter."""
    var w = Int(v & 0xFFFFFFFF)
    return w - (1 << 32) if w >= (1 << 31) else w


@fieldwise_init
struct MselCounterRng(ImplicitlyCopyable, Movable):
    """`CounterRng`: draw k of seed s is a device permutation keyed by
    `_mix64(s * GOLDEN + k + 1)`."""

    var seed: UInt64
    var draws: UInt64

    def salt(mut self) -> UInt64:
        var s = msel_split_mix64(self.seed * MSEL_SPLIT_GOLDEN + self.draws + 1)
        self.draws += 1
        return s


# ---- from model_selection/msel_split_plan_run.mojo

#: What a `_validate_shuffle_split` size word is (`MselSizeWord.kind`).
comptime MSEL_SIZE_NONE = 0
comptime MSEL_SIZE_INT = 1
comptime MSEL_SIZE_REAL = 2
comptime MSEL_SIZE_BAD = 3  # a value the door refuses as no native numeric size


def msel_seed_refusal() -> String:
    """The words for a random_state that is not None or a non-negative int."""
    return ("mojolearn model_selection: random_state must be None or a non-negative int; "
            + "numpy RandomState / Generator objects are NOT IMPLEMENTED (their stream "
            + "is numpy's); pass an int seed")


@fieldwise_init
struct MselSeed(ImplicitlyCopyable, Movable):
    """A splitter's seed as UNPACK read it. `bad` is refused where the
    splitter first draws (after its size refusals, as before), not at
    UNPACK."""

    var value: UInt64
    var bad: Bool

    def rng(self) raises -> MselCounterRng:
        if self.bad:
            raise Error(msel_seed_refusal())
        return MselCounterRng(self.value, 0)


struct MselSplitRoute(ImplicitlyCopyable, Movable):
    """The compiled entries one split operation calls, resolved once by
    UNPACK: the model-selection helper table and the x_metrics program
    runner with its two range switches. An entry the splitter never calls
    is `entry_ref_unresolved()`.

    `store` (lane vdf-scope-split2, 2026-11-24): the program image has a
    resident input store on its range route (bindings/arena_prog_run.mojo
    `MetricRoute.store`, read once by UNPACK), so a program input may be a
    slot of that store (`MselProgSlot`). False for the host column, a
    CPU-only install and the four-word form.

    REMOVED (lane vdf-scope-split2, 2026-11-24): the base helper table entry
    `base`. Its last splitter calls were StratifiedKFold's past-bounds
    assignment and fold bincount (moved to the helper table's stored-code
    forms by lane vdf-scope-split) and StratifiedGroupKFold's
    `bincount2_i32` (now MH_GROUP_CLASS_COUNTS_RES); UNPACK no longer
    resolves its key."""

    var helpers: EntryRef
    var program: NativeDescriptorCall
    var ranges: Bool
    var output_ranges: Bool
    var store: Bool

    def __init__(out self, helpers: EntryRef, program: NativeDescriptorCall, ranges: Bool, output_ranges: Bool):
        self.helpers = helpers
        self.program = program
        self.ranges = ranges
        self.output_ranges = output_ranges
        self.store = False

    def __init__(out self, helpers: EntryRef, program: NativeDescriptorCall, ranges: Bool, output_ranges: Bool,
                 store: Bool):
        self.helpers = helpers
        self.program = program
        self.ranges = ranges
        self.output_ranges = output_ranges
        self.store = store and ranges


def msel_split_route_none() -> MselSplitRoute:
    var none = entry_ref_unresolved()
    return MselSplitRoute(none, none.call, False, False)


@fieldwise_init
struct MselSizeWord(Copyable, Movable):
    """One `_validate_shuffle_split` size as UNPACK read it (lane mf-split5):
    MSEL_SIZE_NONE, an integer (`whole`), a real (`real`, read at `bits` of
    precision: 64 for a Python float or a float64 scalar, 32 or 16 for a
    NumPy scalar of that width, whose product with the row count NumPy
    rounds at that width) or a refused value; `text` is the value's `str`
    for the refusal words."""

    var kind: Int
    var whole: Int
    var real: Float64
    var bits: Int
    var text: String


def msel_size_none() -> MselSizeWord:
    return MselSizeWord(MSEL_SIZE_NONE, 0, 0.0, 64, String("None"))


# ---- from model_selection/msel_split_spec_run.mojo

#: The splitter of a spec: the public door's SPLITTER_* codes
#: (bindings/msel_split_door.mojo), the same numbers.
comptime MSEL_SPEC_NONE = 0
comptime MSEL_SPEC_KFOLD = 1
comptime MSEL_SPEC_STRATIFIED_KFOLD = 2
comptime MSEL_SPEC_GROUP_KFOLD = 3
comptime MSEL_SPEC_STRATIFIED_GROUP_KFOLD = 4
comptime MSEL_SPEC_TIME_SERIES = 5
comptime MSEL_SPEC_LOO = 6
comptime MSEL_SPEC_LPO = 7
comptime MSEL_SPEC_LOGO = 8
comptime MSEL_SPEC_LPGO = 9
comptime MSEL_SPEC_PREDEFINED = 10
comptime MSEL_SPEC_SHUFFLE = 11
comptime MSEL_SPEC_GROUP_SHUFFLE = 12
comptime MSEL_SPEC_STRATIFIED_SHUFFLE = 13
comptime MSEL_SPEC_REPEATED_KFOLD = 14
comptime MSEL_SPEC_REPEATED_STRATIFIED_KFOLD = 15
#: A user's (train, test) index pairs (a list, or an `_IterableCV`'s stored
#: pairs; the door's `_IterableCV` code), read once at UNPACK.
comptime MSEL_SPEC_LISTED = 16


def msel_spec_stratified(kind: Int) -> Bool:
    """The splitters that read the class labels (on a regressor, its
    targets' values: `msel_spec_sides_targets`, lane mf-del5)."""
    return (kind == MSEL_SPEC_STRATIFIED_KFOLD or kind == MSEL_SPEC_STRATIFIED_GROUP_KFOLD
            or kind == MSEL_SPEC_STRATIFIED_SHUFFLE or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD)


def msel_spec_has_n_splits(kind: Int) -> Bool:
    """The splitters whose scikit-learn class stores an `n_splits` attribute
    (`_BaseKFold`: the KFold family and TimeSeriesSplit; `BaseShuffleSplit`:
    the shuffle family). LeaveOneOut, LeavePOut, the group-out splitters,
    PredefinedSplit, the repeated splitters and an iterable store none
    (scikit-learn's `hasattr(cv, "n_splits")` is False for them)."""
    return (kind == MSEL_SPEC_KFOLD or kind == MSEL_SPEC_STRATIFIED_KFOLD or kind == MSEL_SPEC_GROUP_KFOLD
            or kind == MSEL_SPEC_STRATIFIED_GROUP_KFOLD or kind == MSEL_SPEC_TIME_SERIES
            or kind == MSEL_SPEC_SHUFFLE or kind == MSEL_SPEC_GROUP_SHUFFLE or kind == MSEL_SPEC_STRATIFIED_SHUFFLE)


def msel_spec_grouped(kind: Int) -> Bool:
    """The splitters that read `groups`."""
    return (kind == MSEL_SPEC_GROUP_KFOLD or kind == MSEL_SPEC_STRATIFIED_GROUP_KFOLD or kind == MSEL_SPEC_LOGO
            or kind == MSEL_SPEC_LPGO or kind == MSEL_SPEC_GROUP_SHUFFLE)


struct MselSplitSpec(Copyable, Movable, Defaultable):
    """One of our splitters as UNPACK read it (`kind` MSEL_SPEC_*; NONE: no
    splitter). `k`: n_splits (the KFold family, TimeSeriesSplit, the
    shuffle family's split count, a repeated splitter's per-repeat folds),
    p (LeavePOut), n_groups (LeavePGroupsOut). `shuffle` / `seed`: the
    KFold family's; the shuffle family and a repeated splitter draw from
    `seed` (a repeated splitter's base seed). `repeats`: n_repeats. The
    shuffle family's sizes after the default substitution (`test`,
    `train`, `sum_over`, `sum_text`). TimeSeriesSplit's test_size (`ts`,
    `has_ts`), gap and max_train_size (0: none). PredefinedSplit's test_fold
    as sorted-order codes (`folds`, `fold_classes` of them) and the codes it
    splits on (`wants`: every fold value but -1). `route`: the entries the
    splitters call (pinned by the admission); `sabotage`: the door's
    dormant negative control word. LISTED: the user's pairs (`listed_train`,
    `listed_test`, int64 rows as given). `int_cv`: the spec stands for an
    integer cv (an unshuffled KFold of `k` folds; its caller applies its own
    integer rules first). `rows_helpers`: the caller's base helper table
    (an x_linear CV member's, for its fold-id and role passes)."""

    var kind: Int
    var k: Int
    var shuffle: Bool
    var seed: MselSeed
    var repeats: Int
    var test: MselSizeWord
    var train: MselSizeWord
    var sum_over: Bool
    var sum_text: String
    var ts: Int
    var has_ts: Bool
    var gap: Int
    var max_train: Int
    var folds: List[Int32]
    var fold_classes: Int
    var wants: List[Int]
    var route: MselSplitRoute
    var sabotage: Bool
    var listed_train: List[List[Int64]]
    var listed_test: List[List[Int64]]
    var int_cv: Bool
    var rows_helpers: EntryRef
    #: TimeSeriesSplit (lane mf-lin6, a strict reader): a max_train_size the
    #: door could not read, and its words; raised at fit after the plan's own
    #: refusals and only when the plan makes a split, as the door does.
    var max_train_unread: Bool
    var max_train_refusal: String
    #: A MULTI-OUTPUT CLASSIFIER's StratifiedShuffleSplit (lane mf-rows8d):
    #: the index of the first of its per-output label words in the search
    #: plan's label words (output-major, each output's labels by class code,
    #: each NumPy's `str` of it), the words the joined rows are made of
    #: (`msel_joined_row_codes`); -1: none (a regressor's are its values).
    var row_words: Int

    def __init__(out self):
        self.kind = MSEL_SPEC_NONE
        self.k = 0
        self.shuffle = False
        self.seed = MselSeed(0, False)
        self.repeats = 0
        self.test = msel_size_none()
        self.train = msel_size_none()
        self.sum_over = False
        self.sum_text = String("")
        self.ts = 0
        self.has_ts = False
        self.gap = 0
        self.max_train = 0
        self.folds = List[Int32]()
        self.fold_classes = 0
        self.wants = List[Int]()
        self.route = msel_split_route_none()
        self.sabotage = False
        self.listed_train = List[List[Int64]]()
        self.listed_test = List[List[Int64]]()
        self.int_cv = False
        self.rows_helpers = entry_ref_unresolved()
        self.max_train_unread = False
        self.max_train_refusal = String("")
        self.row_words = -1


struct MselSides(Movable):
    """Every split of one fit, in split order: the int64 train and test rows
    of each, and one entry per splitter warning (the least populated class's
    row count, for StratifiedKFold's "least populated class" notice)."""

    var train: List[List[Int64]]
    var test: List[List[Int64]]
    var least: List[Int]

    def __init__(out self):
        self.train = List[List[Int64]]()
        self.test = List[List[Int64]]()
        self.least = List[Int]()

    def splits(self) -> Int:
        return len(self.test)


# ---------------------------------------------------------------- the resampling methods' words (audit layer-ens)
# Moved unchanged from x_prep/stats_tests_run.mojo (audit layer-ens, 2026-12-10): the SPLIT member
# (model_selection/split_member.mojo `split_resample_of_state`) reads PermutationMethod / MonteCarloMethod into it and
# the stats tests' program (x_prep/stats_tests_run.mojo, x_prep/stats_entry.mojo) reads it; each names it here, so
# neither group imports the other's module for the type. A type only: no code.


@fieldwise_init
struct StResample(Copyable, Movable):
    """A resampling method's words, the door's UNPACK of `PermutationMethod` / `MonteCarloMethod`: `monte_carlo`;
    `n_resamples` (-1: every arrangement, `PermutationMethod(n_resamples=inf)`); `seed` (rng / random_state, an
    integer seed of the resample family's stream)."""
    var monte_carlo: Bool
    var n_resamples: Int
    var seed: Int


#: `BootstrapMethod`'s `method` (lane w816): resample/resample_intervals.mojo METHOD_PERCENTILE / METHOD_BASIC / METHOD_BCA
#: (held equal there, resample/pearson_ci.mojo)
comptime ST_BOOTSTRAP_PERCENTILE = 0
comptime ST_BOOTSTRAP_BASIC = 1
comptime ST_BOOTSTRAP_BCA = 2


@fieldwise_init
struct StBootstrap(Copyable, Movable):
    """`BootstrapMethod`'s words (lane w816), read by the same member for pearsonr's interval: `n_resamples`; `seed` as
    `StResample`'s; `batch`, the resamples held at once (0: None); `method`, an ST_BOOTSTRAP_* code."""
    var n_resamples: Int
    var seed: Int
    var batch: Int
    var method: Int
