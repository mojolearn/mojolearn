# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPLIT FAMILY (57) AS A MEMBER (lane N-SPLIT, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3, 5.1,
7.1 row N-SPLIT): the 15 splitters of bindings/mojolearn/model_selection.py, ParameterGrid and ParameterSampler, and
the SPEC values PermutationMethod and MonteCarloMethod (bindings/mojolearn/_stats.py), as states of the C library
made by name (core/schema/split.json), with no Python object and no table a Python image publishes.

ONE BODY. A splitter's folds are `msel_spec_sides` (core/msel_split_spec_run.mojo): the same plans and fill the Python
split door (bindings/msel_split_door.mojo `msel_split`) and every meta-estimator's cv run, over this state's
`MselSplitSpec`. The spec is built ONCE at NEW from the schema's words (`split_spec_of_words`, the C form of the
Python UNPACK bindings/msel_split_spec_unpack.mojo `msel_split_spec_read`), with this library's split route (lane
E0's core/member_route_rows_meta.mojo `meta_route_entries().split`: the model-selection helpers and the x_metrics
program runner of this column and mode). A parameter grid's candidates are core/msel_parameter_grid_run.mojo's
`ParameterGridShape` (the door's PreparedParameterGrid shape: keys sorted within a dict, dicts in list order, the
rightmost key fastest); ParameterSampler's permutation is core/msel_split_plan_run.mojo `msel_draw_rows` (the door's
`MselRng.permutation`: draw 0 of the seed's counter stream).

THE CONTRACT FOR OTHER LANES (E1c's searches, F8's check_cv / split_descriptor, the stats tests' `method=`):

  split_spec_of_handle(handle)            a cv given as a SPLIT state handle (spec 3.3 "type": "cv"), as the
                                          MselSplitSpec a meta-estimator's plan store takes (core/ensemble_member.mojo
                                          `meta_plan_split`): refused in words for another family, a ParameterGrid /
                                          Sampler / resampling method, another library's state; a random_state=None
                                          seed drawn ONCE here (the Python admission's `msel_seed` reads os.urandom
                                          once); RepeatedKFold's seed and n_splits refused here in the door's order
                                          (the Python admission's strict reader, msel_split_spec_unpack.mojo:136-157)
  split_spec_of_words(words, route)       the one body that turns a SPLIT state's NEW words into its spec (no draw)
  core/split_grid.mojo                    a parameter grid's shape: `split_grid_words` (the call words member_host_call
                                          writes for a grid state: SHARED NEED R1-3), `split_grid_layout` (the same for a
                                          search that expands its own record's grid, E1c), the expansion
  split_sampler_order(route, seed, total, n_iter)
                                          ParameterSampler's candidate indexes (the first n_iter of a permutation of
                                          the expanded grid), the one body of `__iter__` and of a RandomizedSearchCV.
                                          THE SEED IS THE CALLER'S, as Python gives it to `MselRng` in each caller
                                          (lane SFIX-SPLIT, from audit-p3-e0b Q5, which retracts AUDIT-N-SPLIT's
                                          doubt): ParameterSampler.__iter__ passes random_state's int64 bits UNFOLDED
                                          (bindings/msel_candidates_door.mojo `msel_sampler_list` :124-146,
                                          `MselRng(seed)`); a search passes its 52-bit FOLDED word
                                          (bindings/member_ensemble_boundary_door.mojo `_search_prepare` :3088 ->
                                          `_search_seed_word` :3031 `_seed_fold` -> `_search_candidates` :3057;
                                          core/meta_admit_search.mojo `_seed_word`). This body never folds.
  split_resample_of_state(entry, allow_mc, who)
                                          a PermutationMethod / MonteCarloMethod handle as the stats tests' StResample
                                          (x_prep/stats_tests_run.mojo), with bindings/stats_tests_native_door.mojo
                                          `_resampling`'s checks and words (the test's own name `who`)

THE MEMBER ENTRY `split_member_v2` (core/member_abi.mojo), kinds = the NEW word 0 (MSEL_SPEC_* 1-15 the splitters,
SPLIT_KIND_GRID 20, SPLIT_KIND_SAMPLER 21, SPLIT_KIND_PERMUTATION 22, SPLIT_KIND_MONTE_CARLO 23, SPLIT_KIND_SCORER 24,
SPLIT_KIND_BOOTSTRAP 25: BootstrapMethod, read by `split_bootstrap_of_handle`):
  NEW        the words (core/schema/split.json "source": the layout) are kept; a splitter's spec is built
  TRANSFORM  split (RESULT: export blocks FAMILY train, FAMILY+1 train_ends, FAMILY+2 test, FAMILY+3 test_ends, the
             layout of mojolearn_estimator_folds), a grid's __iter__ and (query 0) __getitem__ (FAMILY+4 dict,
             FAMILY+5 choices: candidates x grid entries, -1 for an entry of another dict)
  SCORE      get_n_splits (RESULT: export block FAMILY+6, one int64 `n_splits`, exact to 2**63 - 1; call.value
             holds its double too), a grid's __len__ (lane core-audit3: the same block, the rank-0 int64 field
             `len`; call.value holds its double too)
  EXPORT     those blocks and MEMBER_BLOCK_NOTICES (StratifiedKFold's least-populated-class warning, the sampler's
             small-space warning: read with mojolearn_estimator_notice after the call)
x is read for its row count only; y (float32, float64, int32, int64, or TEXT: NUL-ended UTF-8 labels coded by
core/member_labels.mojo `member_labels_encode_text`, the Python door's str-label encoder) holds a stratified
splitter's labels; a splitter's call words carry `groups` ([0] given, [1] count, then the values as float64; a
NEGATIVE count: TEXT groups, minus their byte count, then the UTF-8 bytes of the labels joined by chr(31), one per
word: core/schema/split.json, SHARED NEED R1-6 of lane AUDIT-N-SPLIT).

WHAT IS NOT SERVED (refused in words, never different): get_n_splits past 2**63 - 1 (Python's int is unbounded; the RESULT field is an int64), and a shuffle
splitter's get_n_splits of a non-integral n_splits (Python answers the float as stored). Python yields LeaveOneOut
/ LeavePOut / the group-out splits lazily; the C form holds them all (the same rows), refused in words when their
row count passes an int64.

SECOND BINARY: compiled into the C library only (it reads the C state table and lane E0's META rows); its state store
is a process slot by name, `MojolearnSplitMemberStoreV5`, of which a second copy in another C library is a second
store with its own handles (a handle of the other library is refused by the generation check of its own store and by
`split_spec_of_handle`'s library check). Nothing here publishes a member entry.

Cost (AGENTS.md "Care"): NEW builds the spec once (a PredefinedSplit's fold codes: one parallel label encode). A split
call is the door's: X's row count, one label encode of y / groups across the host's workers, the plans and fill, and
one copy of the splits into the four flat blocks (memcpy per split, splits across the host's workers); the RESULT
copy is the C library's. Nothing per row in a serial loop but the refusal paths and the joined-row text (one String
per row, built across the host's workers).
"""
from core.abi.abi_reads import MEMBER_READS_PAIR, MEMBER_READS_UNFITTED
from std.memory import bitcast, unsafe_memcpy
from std.math import floor, isinf, isnan
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER, SEED_NONE_SPLITTER
from core.abi.abi_core import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM,
    MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT,
    MEMBER_CAN_NOTICES, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_NOTICES, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY,
    MEMBER_HOME_HOST, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_given import MEMBER_X_AS_GIVEN, MEMBER_Y_AS_GIVEN
from core.member_families import MEMBER_FAMILY_SPLIT
# lane w1177: `split`'s X and y in hand-off slots (`_sides_there`)
from core.abi.abi_residency import MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_Y_FIT
from core.io.io_words import member_handoff_label_codes
from core.io.io_core import member_handoff_read_view, member_handoff_route, member_is_handoff, member_x_word
from core.member_predict_dst import MemberLeft
from model_selection.msel_split_spec_run import MselSides, msel_spec_sides_targets, msel_spec_slot_ok
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.label_encode import host_unique_inverse, LABEL_KIND_F64
from core.member_labels import MEMBER_LABELS_TEXT, member_labels_encode_text, member_labels_encode_text_rows
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS, MEMBER_NOTICE_SPLIT_LEAST
from core.member_schema_text import schema_float_repr, schema_repr_text, schema_parse_int
from core.float_text import numpy_float32_str
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)
from core.member_state_entry import MemberStatePtr, member_state_find, MEMBER_STATE_LIBRARY
from model_selection.msel_route_entries import meta_route_entries  # lane untangle2-meta: not the Ensemble rows
from core.arena_prog_run import MetricArenaOwner
from model_selection.msel_split_run import MselCounterRng
from model_selection.split_grid import (
    SplitGridLayout, split_grid_layout_of_words, split_grid_candidate, split_grid_expand,
)
from model_selection.msel_split_plan_run import (
    MselSeed, MselSplitRoute, MselSizeWord, msel_size_none, msel_repeated_check, msel_seed_refusal, msel_draw_rows,
    MSEL_SIZE_NONE, MSEL_SIZE_INT, MSEL_SIZE_REAL, MSEL_SIZE_BAD,
)
from model_selection.msel_split_spec_run import (
    MselSplitSpec, MselGroupCodes, MselTargetCodes, msel_spec_sides, msel_target_codes_run,
    msel_joined_row_codes, msel_spec_stratified, msel_spec_grouped,
    MSEL_SPEC_KFOLD, MSEL_SPEC_STRATIFIED_KFOLD, MSEL_SPEC_GROUP_KFOLD, MSEL_SPEC_STRATIFIED_GROUP_KFOLD,
    MSEL_SPEC_TIME_SERIES, MSEL_SPEC_LOO, MSEL_SPEC_LPO, MSEL_SPEC_LOGO, MSEL_SPEC_LPGO, MSEL_SPEC_PREDEFINED,
    MSEL_SPEC_SHUFFLE, MSEL_SPEC_GROUP_SHUFFLE, MSEL_SPEC_STRATIFIED_SHUFFLE, MSEL_SPEC_REPEATED_KFOLD,
    MSEL_SPEC_REPEATED_STRATIFIED_KFOLD, MSEL_GIVEN_F64, MSEL_GIVEN_I32, MSEL_GIVEN_I64,
)
from core.msel_split_words import StResample  # audit layer-ens: moved from x_prep/stats_tests_run.mojo (rule b)
from core.msel_split_words import StBootstrap, ST_BOOTSTRAP_BASIC, ST_BOOTSTRAP_BCA, ST_BOOTSTRAP_PERCENTILE  # lane w816
# lane parity-large-c (G18): the precomputed folds (`_IterableCV`, kind MSEL_SPEC_LISTED) and their one reader
from model_selection.msel_split_spec_run import MSEL_SPEC_LISTED, msel_listed_sides_of_words
from core.seam_words import seam_word  # lane split-seams-b: `split_member_answer`
from core.seam_ids_b import SEAM_SPLIT_SPEC
from core.seam_ids_w3 import SEAM_SPLIT_RESAMPLE  # lane seams: core/seam_split.mojo `seam_split_resample_of_handle`
from core.seam_ids_w3 import SEAM_SPLIT_BOOTSTRAP  # lane w816: core/seam_split.mojo `seam_split_bootstrap_of_handle`
from core.seam_ids_w3 import SEAM_SPLIT_WORD_SPLITS  # core/seam_split.mojo `seam_split_word_splits`
from core.seam_front_words import PrepSplitsHeld
from model_selection.msel_member_splits import msel_word_splits

# ---- the kinds beside the splitters' MSEL_SPEC_* codes (core/schema/split.json "kind" and NEW word 0)
comptime SPLIT_KIND_GRID = 20
comptime SPLIT_KIND_SAMPLER = 21
comptime SPLIT_KIND_PERMUTATION = 22
comptime SPLIT_KIND_MONTE_CARLO = 23
comptime SPLIT_KIND_SCORER = 24  # make_scorer (core/schema/scorer.json; core/msel_scorer_spec.mojo MSEL_SCORER_SPEC_KIND)
comptime SPLIT_KIND_BOOTSTRAP = 25  # lane w816: BootstrapMethod

# ---- the NEW words (core/schema/split.json "source")
comptime SPLIT_W_KIND = 0
comptime SPLIT_W_K = 1
comptime SPLIT_W_K_BAD = 2
comptime SPLIT_W_SHUFFLE = 3
comptime SPLIT_W_SEED_LO = 4
comptime SPLIT_W_SEED_HI = 5
comptime SPLIT_W_SEED_NONE = 6
comptime SPLIT_W_SEED_BAD = 7
comptime SPLIT_W_REPEATS = 8
comptime SPLIT_W_TEST_KIND = 9
comptime SPLIT_W_TEST = 10
comptime SPLIT_W_TRAIN_KIND = 11
comptime SPLIT_W_TRAIN = 12
comptime SPLIT_W_TS_GIVEN = 13
comptime SPLIT_W_TS = 14
comptime SPLIT_W_GAP = 15
comptime SPLIT_W_MAX_TRAIN = 16
comptime SPLIT_W_FOLDS = 17
comptime SPLIT_WORDS = 18

# ---- the export blocks
comptime SPLIT_BLOCK_TRAIN = MEMBER_BLOCK_FAMILY
comptime SPLIT_BLOCK_TRAIN_ENDS = MEMBER_BLOCK_FAMILY + 1
comptime SPLIT_BLOCK_TEST = MEMBER_BLOCK_FAMILY + 2
comptime SPLIT_BLOCK_TEST_ENDS = MEMBER_BLOCK_FAMILY + 3
comptime SPLIT_BLOCK_DICT = MEMBER_BLOCK_FAMILY + 4
comptime SPLIT_BLOCK_CHOICES = MEMBER_BLOCK_FAMILY + 5
#: get_n_splits' answer as ONE int64 (lane AUDIT-N-SPLIT: a RESULT field, exact past 2**53; was the call's double)
comptime SPLIT_BLOCK_N_SPLITS = MEMBER_BLOCK_FAMILY + 6
#: lane core10 (core-audit mechanism 11; was python_capi `_grid_candidates`' sort): a grid's entries in the order a
#: candidate's dict lists its keys (each dict in order, its keys SORTED, as scikit-learn's ParameterGrid sorts them):
#: entry indices into `choices`' columns, int64, one row of E. An adapter builds each candidate's dict in this order
comptime SPLIT_BLOCK_ORDER = MEMBER_BLOCK_FAMILY + 7
comptime SPLIT_BLOCK_COUNT = 9

#: The sampler's small-space warning (bindings/msel_candidates_door.mojo:132-135: a UserWarning), a notice triple
#: (code, the grid's size, n_iter). SHARED NEED (RESULT R1-4): the owner of core/member_notices.mojo /
#: core/member_notice_text.mojo adds this code and its text; this constant must equal the number it assigns. 22, not
#: 21: lane M-HDB claimed 21 for HDBSCAN's "no defined clusters" notice first (MERGE NOTE of
#: audit-p3-n-split-RESULT.md).
comptime SPLIT_NOTICE_SAMPLER_SPACE = 22

#: word 2 (SPLIT_W_K_BAD) of LeavePOut's p and LeavePGroupsOut's n_groups (core/schema/split.json): the kind Python
#: stores as given and meets only at split / get_n_splits (lane AUDIT-N-SPLIT: refused there, no longer at NEW)
comptime _BAD_FLOAT = 1
comptime _BAD_TEXT = 2
comptime _BAD_NONE = 3
comptime _INT64_MAX = 9223372036854775807

# X and y AS GIVEN (audit-p3-n-prophet X1 (d), lane W2-CORE): the core's cast sites pass the splitter's X (its row count
# only) and y (its own dtype: two labels equal in float32 stay two classes) untouched, as the family test did
comptime _CAPABILITIES = (MEMBER_CAN_TRANSFORM | MEMBER_CAN_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_NOTICES
                          | MEMBER_X_AS_GIVEN | MEMBER_Y_AS_GIVEN)
comptime _SPLIT_THERE = MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_Y_FIT
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]

#: The door's words for an X the splitter needs and was not given (bindings/msel_inputs_unpack.mojo:275, the
#: sample count of None) and get_n_splits' (LeaveOneOut, bindings/msel_split_door.mojo:1297-1298).
comptime _X_MISSING = "TypeError: model selection requires an ordinary sample container; Python protocols cannot execute"
comptime _X_NONE = "The 'X' parameter should not be None."


# ---------------------------------------------------------------- names


def split_kind_name(kind: Int) -> String:
    """The Python class of a SPLIT kind (refusal words)."""
    if kind == MSEL_SPEC_KFOLD:
        return "KFold"
    if kind == MSEL_SPEC_STRATIFIED_KFOLD:
        return "StratifiedKFold"
    if kind == MSEL_SPEC_GROUP_KFOLD:
        return "GroupKFold"
    if kind == MSEL_SPEC_STRATIFIED_GROUP_KFOLD:
        return "StratifiedGroupKFold"
    if kind == MSEL_SPEC_TIME_SERIES:
        return "TimeSeriesSplit"
    if kind == MSEL_SPEC_LOO:
        return "LeaveOneOut"
    if kind == MSEL_SPEC_LPO:
        return "LeavePOut"
    if kind == MSEL_SPEC_LOGO:
        return "LeaveOneGroupOut"
    if kind == MSEL_SPEC_LPGO:
        return "LeavePGroupsOut"
    if kind == MSEL_SPEC_PREDEFINED:
        return "PredefinedSplit"
    if kind == MSEL_SPEC_SHUFFLE:
        return "ShuffleSplit"
    if kind == MSEL_SPEC_GROUP_SHUFFLE:
        return "GroupShuffleSplit"
    if kind == MSEL_SPEC_STRATIFIED_SHUFFLE:
        return "StratifiedShuffleSplit"
    if kind == MSEL_SPEC_REPEATED_KFOLD:
        return "RepeatedKFold"
    if kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        return "RepeatedStratifiedKFold"
    if kind == MSEL_SPEC_LISTED:
        return "_IterableCV"
    if kind == SPLIT_KIND_GRID:
        return "ParameterGrid"
    if kind == SPLIT_KIND_SAMPLER:
        return "ParameterSampler"
    if kind == SPLIT_KIND_PERMUTATION:
        return "PermutationMethod"
    if kind == SPLIT_KIND_MONTE_CARLO:
        return "MonteCarloMethod"
    if kind == SPLIT_KIND_SCORER:
        return "make_scorer"
    if kind == SPLIT_KIND_BOOTSTRAP:
        return "BootstrapMethod"
    return "splitter kind " + String(kind)


@always_inline
def split_is_splitter(kind: Int) -> Bool:
    # (lane parity-large-c: `_IterableCV`, a list of index pairs as a splitter, is one too)
    return (kind >= MSEL_SPEC_KFOLD and kind <= MSEL_SPEC_REPEATED_STRATIFIED_KFOLD) or kind == MSEL_SPEC_LISTED


@always_inline
def _is_grid(kind: Int) -> Bool:
    return kind == SPLIT_KIND_GRID or kind == SPLIT_KIND_SAMPLER


def _known_kind(kind: Int) -> Bool:
    return split_is_splitter(kind) or (kind >= SPLIT_KIND_GRID and kind <= SPLIT_KIND_BOOTSTRAP)


# ---------------------------------------------------------------- seeds, sizes, codes


def _entropy_seed(group: Int) raises -> UInt64:
    """random_state=None's seed: core/seed_none.mojo `seed_of_none`, the one meaning of a None seed (lane seeds: the
    door's `os.urandom(8)`, little-endian; core/msel_fn_entry.mojo imports this name)."""
    return seed_of_none(group, String(""))


def _seed_used(kind: Int, words: List[Float64]) -> Bool:
    """Whether the splitter draws (the door's `msel_seed(random_state, used)`): the KFold family when shuffled, the
    shuffle family and the repeated splitters always, the others never."""
    if kind >= MSEL_SPEC_KFOLD and kind <= MSEL_SPEC_STRATIFIED_GROUP_KFOLD:
        return words[SPLIT_W_SHUFFLE] != 0.0
    return (kind == MSEL_SPEC_SHUFFLE or kind == MSEL_SPEC_GROUP_SHUFFLE or kind == MSEL_SPEC_STRATIFIED_SHUFFLE
            or kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD)


def split_seed_fresh(words: List[Float64]) -> Bool:
    """random_state is None and the splitter draws: each split (each sampler iteration) draws a fresh OS seed, as the
    door reads os.urandom(8) per call."""
    var kind = Int(words[SPLIT_W_KIND])
    if _is_grid(kind):
        return words[SPLIT_W_SEED_NONE] != 0.0
    return words[SPLIT_W_SEED_NONE] != 0.0 and _seed_used(kind, words)


def _seed_bits(words: List[Float64]) -> UInt64:
    """random_state's int64 bits from its split32 words (low, high)."""
    return UInt64(Int(words[SPLIT_W_SEED_LO])) | (UInt64(Int(words[SPLIT_W_SEED_HI])) << 32)


def _seed_of_words(words: List[Float64], used: Bool) -> MselSeed:
    """The door's `msel_seed` from the words: unused -> (0, ok); a value it refuses (word 7: a bool, a float, a str;
    a negative int, read from the int64 bits' sign) -> bad, refused at the first draw; None -> (0, ok), replaced by
    a fresh seed at the call (`split_seed_fresh`)."""
    if not used:
        return MselSeed(0, False)
    if words[SPLIT_W_SEED_BAD] != 0.0:
        return MselSeed(0, True)
    if words[SPLIT_W_SEED_NONE] != 0.0:
        return MselSeed(0, False)
    var bits = _seed_bits(words)
    if bitcast[DType.int64](bits) < 0:
        return MselSeed(0, True)
    return MselSeed(bits, False)


def _size_word(kind: Float64, value: Float64) -> MselSizeWord:
    """One `_validate_shuffle_split` size from its kind and value words (the door's `msel_size_word`): its `str`
    is Python's (an int's decimal, a float's repr)."""
    var k = Int(kind)
    if k == MSEL_SIZE_INT:
        return MselSizeWord(MSEL_SIZE_INT, Int(value), 0.0, 64, String(Int(value)))
    if k == MSEL_SIZE_REAL:
        return MselSizeWord(MSEL_SIZE_REAL, 0, value, 64, schema_float_repr(value))
    if k == MSEL_SIZE_NONE:
        return msel_size_none()
    return MselSizeWord(MSEL_SIZE_BAD, 0, 0.0, 64, String(""))


def _value_codes(address: Int, n: Int, what: String) raises -> MselGroupCodes:
    """n float64 labels (group ids, fold values) as sorted-order int32 codes, the label encoder's order (np.unique:
    -0.0 and +0.0 one value), across the host's workers (core/label_encode.mojo `host_unique_inverse`); `values` the
    distinct values as ints (the refusal words print them as Python prints int labels). A NaN is refused."""
    var out = MselGroupCodes()
    out.given = True
    out.n = n
    if n <= 0:
        return out^
    out.codes = List[Int32](length=n, fill=Int32(0))
    var classes = List[UInt64](length=n, fill=UInt64(0))
    var m = host_unique_inverse(_U64P(unsafe_from_address=address), n, LABEL_KIND_F64,
                                _U64P(unsafe_from_address=Int(classes.unsafe_ptr())),
                                _I32P(unsafe_from_address=Int(out.codes.unsafe_ptr())))
    if m < 0:
        raise Error("ValueError: Input " + what + " contains NaN.")
    out.values = List[Int](capacity=m)
    for c in range(m):  # small-loop(the distinct values, for the refusal words)
        out.values.append(Int(bitcast[DType.float64](classes[c])))
    _ = len(classes)  # written through its address above
    return out^


# ---------------------------------------------------------------- the spec


def split_spec_of_words(words: List[Float64], route: MselSplitRoute) raises -> MselSplitSpec:
    """THE ONE BODY from a SPLIT state's NEW words to its MselSplitSpec (the C form of the Python UNPACK
    bindings/msel_split_spec_unpack.mojo `msel_split_spec_read`): the same fields from the words the schema packed
    from the same values. A random_state=None seed is left (0, ok): the caller draws (`split_seed_fresh`). Refuses a
    kind that is no splitter. Once per construction (NEW) and once per meta admission (`split_spec_of_handle`)."""
    if len(words) < SPLIT_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SPLIT member takes " + String(SPLIT_WORDS) + " words, got " + String(len(words)))
    var kind = Int(words[SPLIT_W_KIND])
    if not split_is_splitter(kind):
        raise Error("TypeError: mojolearn core C API: a " + split_kind_name(kind) + " is not a splitter")
    var s = MselSplitSpec()
    s.kind = kind
    s.k = Int(words[SPLIT_W_K])
    if kind >= MSEL_SPEC_KFOLD and kind <= MSEL_SPEC_STRATIFIED_GROUP_KFOLD:
        s.shuffle = words[SPLIT_W_SHUFFLE] != 0.0
    elif kind == MSEL_SPEC_TIME_SERIES:
        s.has_ts = words[SPLIT_W_TS_GIVEN] != 0.0
        s.ts = Int(words[SPLIT_W_TS]) if s.has_ts else 0
        s.gap = Int(words[SPLIT_W_GAP])
        s.max_train = Int(words[SPLIT_W_MAX_TRAIN])
    elif kind == MSEL_SPEC_PREDEFINED:
        var count = Int(words[SPLIT_W_FOLDS])
        if count < 0 or SPLIT_WORDS + count > len(words):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PredefinedSplit's test_fold words are short")
        var coded = _value_codes(Int(words.unsafe_ptr()) + 8 * SPLIT_WORDS, count, "test_fold")
        _ = len(words)  # read through its address above
        s.folds = coded.codes.copy()
        s.fold_classes = len(coded.values)
        for c in range(len(coded.values)):  # small-loop(the fold values: every one but -1)
            if coded.values[c] != -1:
                s.wants.append(c)
    elif kind == MSEL_SPEC_SHUFFLE or kind == MSEL_SPEC_GROUP_SHUFFLE or kind == MSEL_SPEC_STRATIFIED_SHUFFLE:
        var test = _size_word(words[SPLIT_W_TEST_KIND], words[SPLIT_W_TEST])
        var train = _size_word(words[SPLIT_W_TRAIN_KIND], words[SPLIT_W_TRAIN])
        if test.kind == MSEL_SIZE_NONE and train.kind == MSEL_SIZE_NONE:
            # the class's `_default_test_size` (bindings/mojolearn/model_selection.py:923, :977; StratifiedShuffleSplit
            # inherits ShuffleSplit's)
            var default = 0.2 if kind == MSEL_SPEC_GROUP_SHUFFLE else 0.1
            test = MselSizeWord(MSEL_SIZE_REAL, 0, default, 64, schema_float_repr(default))
        if test.kind == MSEL_SIZE_REAL and train.kind == MSEL_SIZE_REAL:
            # `msel_size_sum`: Python's train + test, compared with 1 and printed as its str
            var total = train.real + test.real
            s.sum_over = total > 1.0
            s.sum_text = schema_float_repr(total)
        s.test = test^
        s.train = train^
    elif kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        s.repeats = Int(words[SPLIT_W_REPEATS])
    elif kind == MSEL_SPEC_LISTED:
        # lane parity-large-c (G18): `_IterableCV`'s pairs, its `folds` words packed from word SPLIT_W_FOLDS as
        # PredefinedSplit's test_fold (count, then the words), read by THE ONE READER (MODEL: the PREDEFINED branch)
        var count = Int(words[SPLIT_W_FOLDS])
        if count < 0 or SPLIT_WORDS + count > len(words):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an _IterableCV's folds words are short")
        var listed = msel_listed_sides_of_words(Int(words.unsafe_ptr()) + 8 * SPLIT_WORDS, count)
        _ = len(words)  # read through its address above
        swap(s.listed_train, listed.train)
        swap(s.listed_test, listed.test)
    s.seed = _seed_of_words(words, _seed_used(kind, words))
    s.route = route
    return s^


def _repeated_folds(words: List[Float64]) raises -> Int:
    """A repeated splitter's per-repeat fold count, checked as `msel_check_splits` (bindings/msel_split_door.mojo
    :281-288) checks the stored cvargs n_splits at split and get_n_splits."""
    if words[SPLIT_W_K_BAD] != 0.0:
        raise Error("The number of folds must be of Integral type.")
    var k = Int(words[SPLIT_W_K])
    if k <= 1:
        raise Error("k-fold cross-validation requires at least one train/test split by setting n_splits=2 or more, "
                    + "got n_splits=" + String(k) + ".")
    return k


def split_member_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The meta unit's answer to SEAM_SPLIT_SPEC (core/seam_split.mojo's split form, lane split-seams-b;
    core/seam_ids_b.mojo's layout): True when `seam` is it. Once per construction that reads a splitter cv."""
    if seam == SEAM_SPLIT_SPEC:
        MutPointer[MselSplitSpec, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))[] = (
            split_spec_of_handle(seam_word(pp, np, 1)))
        return True
    if seam == SEAM_SPLIT_RESAMPLE:
        # lane seams (core/seam_ids_w3.mojo): a stats call's `method=` state, once per such call
        var who = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[StResample, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))[] = (
            split_resample_of_handle(seam_word(pp, np, 1), seam_word(pp, np, 2) != 0, who[]))
        return True
    if seam == SEAM_SPLIT_BOOTSTRAP:
        # lane w816 (core/seam_ids_w3.mojo): a bootstrap interval's `method=` state, once per such call
        var who = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[StBootstrap, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))[] = (
            split_bootstrap_of_handle(seam_word(pp, np, 1), who[]))
        return True
    if seam == SEAM_SPLIT_WORD_SPLITS:
        # (core/seam_ids_w3.mojo) the splits of a nested fit's rows, once per such fit
        var held = MutPointer[PrepSplitsHeld, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var word = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[]
        MutPointer[MemberMatrix, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = msel_word_splits(
            word, MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))[],
            seam_word(pp, np, 1), held[])
        return True
    return False


def split_spec_of_handle(handle: Int) raises -> MselSplitSpec:
    """A `cv` given as a SPLIT state handle (module note, THE CONTRACT). Once per meta admission."""
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_SPLIT:
        raise Error("TypeError: mojolearn core C API: cv names a " + entry[].record.name
                    + " state; a cv state is one of the splitters (KFold, StratifiedKFold, ...)")
    # THE LIBRARY OF THE STATE (audit of lane split-wiring, 2026-12-09): the library word the state was minted with
    # (core/member_state_table.mojo MEMBER_STATE_LIBRARY: the column and mode, a compile-time word that is the same in
    # the single library's one image and in the front and every unit of a split library; two libraries loaded in one
    # process differ in it), as capi/mojolearn_core_capi.mojo `_entry_here` and core/member_param_tree.mojo compare.
    # It was this image's `split_member_v2` address: in a split library the metricsfn unit compiles its own copy, so
    # every cv handle read there was "made by another core library" (smoke 757f2efd87 permutation_test_score). Every
    # SPLIT state is minted on split_member_v2 (model_selection/member_route_rows_split.mojo), so in the single library
    # the two compares refuse the same handles. One integer compare, once per read of a cv handle.
    if entry[].library != MEMBER_STATE_LIBRARY:
        raise Error("ValueError: mojolearn core C API: the cv " + entry[].record.name + " was made by another core "
                    + "library; a meta-estimator takes a splitter made by its own library")
    ref words = entry[].record.words
    if len(words) < SPLIT_WORDS or not split_is_splitter(Int(words[SPLIT_W_KIND])):
        raise Error("TypeError: mojolearn core C API: cv names a " + entry[].record.name
                    + " state, which is not a splitter")
    var kind = Int(words[SPLIT_W_KIND])
    var spec = split_spec_of_words(words, meta_route_entries().split)
    if (kind == MSEL_SPEC_LPO or kind == MSEL_SPEC_LPGO) and Int(words[SPLIT_W_K_BAD]) >= _BAD_TEXT:
        # The Python admission reads p / n_groups with int() (bindings/msel_split_spec_unpack.mojo:107-110): a numeric
        # str is its int, any other str and None are refused in int()'s words (the door's split compares them first:
        # `_lpo_split_check`, `_lpgo_split_check`). Lane AUDIT-N-SPLIT: they were refused at NEW.
        var name = String("p") if kind == MSEL_SPEC_LPO else String("n_groups")
        var none = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        var given = _value_of(entry[].record.keys, entry[].record.values, name, none)
        if given.kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: int() argument must be a string, a bytes-like object or a real number, not "
                        + "'NoneType'")
        var parsed = schema_parse_int(given.text)
        if not parsed.ok:
            raise Error("ValueError: invalid literal for int() with base 10: " + schema_repr_text(given.text))
        if parsed.overflow:
            raise Error("OverflowError: mojolearn core C API: " + name + "=" + schema_repr_text(given.text)
                        + " is past an int64")
        spec.k = Int(parsed.integer)
    if split_seed_fresh(words):
        spec.seed = MselSeed(_entropy_seed(SEED_NONE_SPLITTER), False)  # once, as the Python admission's msel_seed reads os.urandom
    if kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        # the Python admission's strict order (msel_split_spec_unpack.mojo:136-157): the seed, then the repeats'
        # fold count (n_repeats > 0 was refused at construction)
        msel_repeated_check(spec.seed)
        spec.k = _repeated_folds(words)
    return spec^


# ---------------------------------------------------------------- parameter grids


# The grid's shape, its call words and its expansion: core/split_grid.mojo (kept apart: the host door imports it).


def split_sampler_order(route: MselSplitRoute, seed: UInt64, total: Int, n_iter: Int) raises -> List[Int]:
    """ParameterSampler's candidates: the first `n_iter` indexes (a negative n_iter as Python's slice perm[:n_iter])
    of draw 0 of the seed's counter stream over the `total` candidates (bindings/msel_candidates_door.mojo
    `msel_sampler_list`: `MselRng(seed).permutation(len(grid))`, one `permute` stage, here through `msel_draw_rows`).
    The caller has clamped n_iter to `total` (and raised its warning)."""
    var count = n_iter if n_iter >= 0 else max(total + n_iter, 0)
    count = min(count, total)
    var out = List[Int](capacity=max(count, 1))
    if total <= 0:
        return out^
    var rng = MselCounterRng(seed, 0)
    var arena = MetricArenaOwner(0)
    var offsets = msel_draw_rows(route, rng, [total], arena)
    var rows = _I64P(unsafe_from_address=arena.base() + 4 * offsets[0])
    for k in range(count):  # small-loop(the sampled candidates' indexes, read once)
        out.append(Int(rows[unsafe_offset=k]))
    _ = arena^  # read through its base above
    return out^


# ---------------------------------------------------------------- the resampling methods (SPEC values)


def _value_of(keys: List[String], values: List[SchemaValue], name: String, default: SchemaValue) -> SchemaValue:
    """The named value of `name` the state was made with, else its default."""
    for i in range(len(keys)):  # small-loop(a SPEC value's four parameters)
        if keys[i] == name:
            return values[i].copy()
    return default.copy()


def _type_name(v: SchemaValue) -> String:
    """type(value).__name__ of a C value as Python would hold it."""
    if v.kind == SCHEMA_VALUE_BOOL:
        return "bool"
    if v.kind == SCHEMA_VALUE_FLOAT:
        return "float"
    if v.kind == SCHEMA_VALUE_TEXT:
        return "str"
    if v.kind == SCHEMA_VALUE_INT:
        return "int"
    if v.kind == SCHEMA_VALUE_NONE:
        return "NoneType"
    if v.kind == SCHEMA_VALUE_NUMBERS:
        return "list"
    if v.kind == SCHEMA_VALUE_ARRAY:
        return "ndarray"
    if v.kind == SCHEMA_VALUE_DICT:
        return "dict"
    return "object"


def _rs_count(v: SchemaValue, mc: Bool, who: String) raises -> Int:
    """`_rs_count` (bindings/stats_tests_native_door.mojo:142-167), its words."""
    var bad = "ValueError: " + who + ": `n_resamples` must be a positive integer."
    var n = 0
    if v.kind == SCHEMA_VALUE_FLOAT:
        var x = v.number
        if isinf(x) and x > 0 and not mc:
            return -1
        if not (x >= 1.0 and x < 2147483648.0) or x != floor(x):
            raise Error(bad)
        n = Int(x)
    elif v.kind == SCHEMA_VALUE_INT:
        n = Int(v.integer)
    else:
        raise Error(bad)  # a bool, and every kind operator.index refuses
    if n < 1:
        raise Error(bad)
    if n >= (1 << 31):
        raise Error("ValueError: " + who + ": `n_resamples` is at most 2**31 - 1 here (every resample of every"
                    + " feature runs in one launch, addressed in 31 bits); got " + String(n))
    return n


def _rs_batch(v: SchemaValue, who: String) raises:
    """`_rs_batch` (:170-184): None or a positive integer."""
    if v.kind == SCHEMA_VALUE_NONE:
        return
    if v.kind != SCHEMA_VALUE_INT or v.integer < 1:
        raise Error("ValueError: " + who + ": `batch` must be a positive integer or None.")


def _rs_seed(v: SchemaValue, name: String, who: String) raises -> Int:
    """`_rs_seed` (:187-205): None (the sampler group's fixed seed, core/seed_none.mojo) or a non-negative integer."""
    if v.kind == SCHEMA_VALUE_NONE:
        return Int(seed_of_none(SEED_NONE_SAMPLER, who))  # (lane w731a: was a 0 written here, outside the seed table)
    if v.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: " + who + ": `" + name + "` must be None or an integer seed; a " + _type_name(v)
                    + " is refused: the resamples are drawn natively from the seed's stream (a NumPy Generator or"
                    + " RandomState would draw in Python)")
    if v.integer < 0:
        raise Error("ValueError: " + who + ": `" + name + "` must be a non-negative integer seed; got "
                    + String(Int(v.integer)))
    return Int(v.integer)


def split_resample_of_state(entry: MemberStatePtr, allow_mc: Bool, who: String) raises -> StResample:
    """A `method=` value given as a SPLIT state handle's entry: `_resampling` (bindings/stats_tests_native_door.mojo
    :208-251) over the state's named values, in its order and words. Once per test call."""
    var kind = -1
    if entry[].family == MEMBER_FAMILY_SPLIT and len(entry[].record.words) > 0:
        kind = Int(entry[].record.words[SPLIT_W_KIND])
    var mc = False
    if kind == SPLIT_KIND_PERMUTATION:
        mc = False
    elif kind == SPLIT_KIND_MONTE_CARLO:
        if not allow_mc:
            raise Error("ValueError: " + who + ": `method` must be one of {'auto', 'asymptotic', 'exact'} or an"
                        + " instance of `PermutationMethod`; a MonteCarloMethod is accepted by ttest_ind")
        mc = True
    else:
        var what = String("{'auto', 'asymptotic', 'exact'} or an instance of `mojolearn.PermutationMethod`")
        if allow_mc:
            what = String("None, an instance of `mojolearn.PermutationMethod` or an instance of"
                          + " `mojolearn.MonteCarloMethod`")
        raise Error("ValueError: " + who + ": `method` must be " + what + ", got " + entry[].record.name
                    + " (another library's resampling object is refused by name: its fields are Python properties;"
                    + " pass mojolearn's class with the same fields)")
    ref keys = entry[].record.keys
    ref values = entry[].record.values
    var none = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var count = _rs_count(_value_of(keys, values, "n_resamples", SchemaValue(SCHEMA_VALUE_INT, 9999.0, String(""))),
                          mc, who)
    _rs_batch(_value_of(keys, values, "batch", none), who)
    var seed = 0
    if mc:
        if _value_of(keys, values, "rvs", none).kind != SCHEMA_VALUE_NONE:
            raise Error("TypeError: " + who + ": MonteCarloMethod `rvs` is a Python callable and is refused: the"
                        + " native null draws standard normal samples (SciPy's own for ttest_ind, rng.normal); leave"
                        + " rvs=None and seed the draws with `rng` (an int)")
        seed = _rs_seed(_value_of(keys, values, "rng", none), "rng", who)
    else:
        seed = _rs_either_seed(keys, values, "PermutationMethod", who)
    return StResample(mc, count, seed)


def _rs_either_seed(keys: List[String], values: List[SchemaValue], name: String, who: String) raises -> Int:
    """The seed of a method that takes SciPy's `rng` or its older name `random_state`, never both."""
    var none = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var rng = _value_of(keys, values, "rng", none)
    var state = _value_of(keys, values, "random_state", none)
    if rng.kind != SCHEMA_VALUE_NONE and state.kind != SCHEMA_VALUE_NONE:
        raise Error("TypeError: " + who + ": the " + name + " has both `rng` and `random_state`; specify"
                    + " one of `rng` or `random_state`.")
    if rng.kind != SCHEMA_VALUE_NONE:
        return _rs_seed(rng, "rng", who)
    return _rs_seed(state, "random_state", who)


def split_resample_of_handle(handle: Int, allow_mc: Bool, who: String) raises -> StResample:
    """`split_resample_of_state` of a handle (a function's ESTIMATOR value)."""
    return split_resample_of_state(member_state_find(handle), allow_mc, who)


def split_bootstrap_of_handle(handle: Int, who: String) raises -> StBootstrap:
    """A `method=` value that is a BootstrapMethod (lane w816), read as `split_resample_of_state` reads the other two and
    checked as scipy.stats.bootstrap checks its fields (`method` in any case). Once per interval call."""
    var entry = member_state_find(handle)
    var kind = -1
    if entry[].family == MEMBER_FAMILY_SPLIT and len(entry[].record.words) > 0:
        kind = Int(entry[].record.words[SPLIT_W_KIND])
    if kind != SPLIT_KIND_BOOTSTRAP:
        raise Error("ValueError: " + who + ": `method` must be an instance of `BootstrapMethod` or None, got "
                    + entry[].record.name)
    ref keys = entry[].record.keys
    ref values = entry[].record.values
    var none = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var count = _rs_count(_value_of(keys, values, "n_resamples", SchemaValue(SCHEMA_VALUE_INT, 9999.0, String(""))),
                          True, who)
    var held = _value_of(keys, values, "batch", none)
    _rs_batch(held, who)
    var batch = 0 if held.kind == SCHEMA_VALUE_NONE else Int(held.integer)
    var named = _value_of(keys, values, "method", SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("BCa")))
    var word = named.text.lower() if named.kind == SCHEMA_VALUE_TEXT else String("")
    var method = ST_BOOTSTRAP_BCA
    if word == "percentile":
        method = ST_BOOTSTRAP_PERCENTILE
    elif word == "basic":
        method = ST_BOOTSTRAP_BASIC
    elif word != "bca":
        raise Error("ValueError: " + who + ": BootstrapMethod `method` must be in {'percentile', 'basic', 'bca'}")
    return StBootstrap(count, _rs_either_seed(keys, values, "BootstrapMethod", who), batch, method)


# ---------------------------------------------------------------- the state store


struct SplitMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var words: List[Float64]
    var spec: MselSplitSpec
    var fresh: Bool
    var train: List[Int64]
    var train_ends: List[Int64]
    var test: List[Int64]
    var test_ends: List[Int64]
    var dicts: List[Int64]
    var choices: List[Int64]
    var choice_cols: Int
    var order: List[Int64]  # lane core10: the entries in (dict, sorted key) order (block SPLIT_BLOCK_ORDER)
    var notices: List[Float64]
    var n_splits: List[Int64]  # get_n_splits' one int64 (block SPLIT_BLOCK_N_SPLITS)

    def __init__(out self):
        self.kind = 0
        self.words = List[Float64]()
        self.spec = MselSplitSpec()
        self.fresh = False
        self.train = List[Int64]()
        self.train_ends = List[Int64]()
        self.test = List[Int64]()
        self.test_ends = List[Int64]()
        self.dicts = List[Int64]()
        self.choices = List[Int64]()
        self.choice_cols = 0
        self.order = List[Int64]()
        self.notices = List[Float64]()
        self.n_splits = List[Int64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# SplitMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's state is freed after the unlock). V4: the store became MemberStoreTable[SplitMemberSlot] (generation / live
# moved from the slot to the store's cell); name and version moved together.
# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
# V3 (lane core10, 2026-12-09): SplitMemberSlot gained `order` (the grid's sorted-key entry order, SPLIT_BLOCK_ORDER)
# V5 (2026-12-28): the MselSplitSpec the slot holds lost `sabotage`; name and version move together
comptime _STORE = MemberStore[SplitMemberSlot, "MojolearnSplitMemberStoreV5", 5,"SPLIT", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[SplitMemberSlot, MutUntrackedOrigin]


def _mint(var words: List[Float64], var spec: MselSplitSpec) raises -> Int:
    """A new state holding the NEW words and the split's spec (built here, outside the store's lock)."""
    var state = SplitMemberSlot()
    state.kind = Int(words[SPLIT_W_KIND])
    state.fresh = split_seed_fresh(words)
    state.words = words^
    state.spec = spec^
    return _STORE.mint(state^)


# ---------------------------------------------------------------- the call's inputs


def _groups_given(call: _CallPtr) -> Bool:
    """The method keyword `groups` was given (option word 0, its none_flag_word)."""
    return call[].params != 0 and call[].param_count >= 2 and _F64P(unsafe_from_address=call[].params)[unsafe_offset=0] != 0.0


def _text_groups(at: Int, size: Int, mut classes_text: String) raises -> MselGroupCodes:
    """TEXT groups (module note): `size` UTF-8 bytes of the labels joined by chr(31), one per float64 word at `at`,
    as sorted-order codes by the Python door's str-label encoder (core/member_labels.mojo `member_labels_encode_text`:
    code-point order, as np.unique sorts str labels: one body with the TEXT y of a fit). `values` the class ranks (for
    the count); `classes_text` the classes as Python prints a list of str (the group-out refusals' words). Once per
    call; the byte copy is serial by nature (the NUL boundaries), the encode runs across the host's workers."""
    var out = MselGroupCodes()
    out.given = True
    var w = _F64P(unsafe_from_address=at)
    var packed = List[UInt8](capacity=size + 1)
    var n = 1 if size > 0 else 0
    for k in range(size):  # native input marshaling: the bytes of the groups' text, once per call
        var b = Int(w[unsafe_offset=k])
        if b == 31:
            packed.append(UInt8(0))  # the unit separator between two labels: a NUL ends the first
            n += 1
        else:
            packed.append(UInt8(b))
    packed.append(UInt8(0))
    out.n = n
    if n == 0:
        classes_text = String("[]")
        return out^
    var codes = List[Int32]()
    var labels = member_labels_encode_text(MemberMatrix(Int(packed.unsafe_ptr()), n, 1, MEMBER_LABELS_TEXT), "groups",
                                           codes)
    _ = len(packed)  # read through its address by the encoder above
    out.codes = codes^
    var m = labels.count()
    out.values = List[Int](capacity=m)
    classes_text = String("[")
    for c in range(m):  # small-loop(the distinct groups: their ranks and the refusal words)
        out.values.append(c)
        if c > 0:
            classes_text += ", "
        var item = labels.text_item(c)
        _ = item.pop()  # its NUL
        var one = String(StringSlice(unsafe_from_utf8=Span(item)))  # the form of core/native_json_value.mojo:460
        _ = len(item)  # read through the span above
        classes_text += schema_repr_text(one)
    classes_text += "]"
    return out^


def _groups(call: _CallPtr, mut classes_text: String) raises -> MselGroupCodes:
    """`groups` (option word 1 its count, then its values as float64; a negative count: TEXT groups, `_text_groups`)
    as sorted-order codes (the door's label codes of groups, bindings/msel_split_unpack.mojo `msel_label_codes` over
    np.unique). Not given: `given` False. `classes_text`: the classes as the refusal words print them, set for TEXT
    groups only ("": `MselGroupCodes.text`)."""
    classes_text = String("")
    if not _groups_given(call):
        return MselGroupCodes()
    var w = _F64P(unsafe_from_address=call[].params)
    var count = Int(w[unsafe_offset=1])
    if count < 0:
        if 2 - count > call[].param_count:
            raise Error("mojolearn: internal error (please report it): a SPLIT call's text groups words are short")
        return _text_groups(call[].params + 16, -count, classes_text)
    if 2 + count > call[].param_count:
        raise Error("mojolearn: internal error (please report it): a SPLIT call's groups words are short")
    return _value_codes(call[].params + 16, count, "groups")


def _classes_words(groups: MselGroupCodes, classes_text: String) -> String:
    """The groups' classes as a refusal prints them: the TEXT form `_text_groups` made, else the numeric ids."""
    if classes_text.byte_length() > 0:
        return classes_text.copy()
    return groups.text()


def _dense(view: MemberMatrix, what: String) raises:
    if view.home != MEMBER_HOME_HOST or view.stride != view.cols or view.offset != 0:
        raise Error("TypeError: a SPLIT member reads " + what + " as a dense host view")


def _y_at(y: MemberMatrix, i: Int) -> Float64:
    """Element i (row-major) of y as a float64."""
    if y.dtype == MEMBER_F64:
        return _F64P(unsafe_from_address=y.data)[unsafe_offset=i]
    if y.dtype == MEMBER_I32:
        return Float64(_I32P(unsafe_from_address=y.data)[unsafe_offset=i])
    if y.dtype == MEMBER_I64:
        return Float64(_I64P(unsafe_from_address=y.data)[unsafe_offset=i])
    return Float64(_F32P(unsafe_from_address=y.data)[unsafe_offset=i])


def _y_kind(y: MemberMatrix, name: String) raises:
    # (several columns of TEXT may be column-major: core/member_host_door.mojo `member_host_as_given` keeps that bit)
    if (y.dtype != MEMBER_F32 and y.dtype != MEMBER_F64 and y.dtype != MEMBER_I32 and y.dtype != MEMBER_I64
            and (y.dtype & 255) != MEMBER_LABELS_TEXT):
        raise Error("TypeError: mojolearn core C API: " + name + ".split reads y as float32, float64, int32, int64 or"
                    + " TEXT labels, got dtype " + String(y.dtype))
    _dense(y, "y")


def _multi_output_refusal(y: MemberMatrix) raises:
    """`_strat_multi_output_refusal` (bindings/msel_split_door.mojo:1161-1204): scikit-learn's type_of_target of a 2-D
    numeric y of several columns (TEXT labels: 'multiclass-multioutput', the door's rule for str items). Refusal path
    only."""
    if (y.dtype & 255) == MEMBER_LABELS_TEXT:
        raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got 'multiclass-multioutput' "
                    + "instead.")
    var integral = True
    var seen = List[Float64]()
    for i in range(y.rows * y.cols):  # small-loop(the target's values: refusal path only)
        var v = _y_at(y, i)
        if isnan(v) or isinf(v) or v != floor(v):
            integral = False
        var known = False
        for q in range(len(seen)):  # small-loop(the distinct values so far, at most three)
            known = known or seen[q] == v
        if not known and len(seen) < 3:
            seen.append(v)
    var named = String("multiclass-multioutput")
    if not integral:
        named = "continuous-multioutput"
    elif len(seen) < 3:
        named = "multilabel-indicator"
    raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got '" + named + "' instead.")


def _y_codes(y: MemberMatrix, n: Int) raises -> MselTargetCodes:
    """A 1-D y's n labels as sorted-order codes (np.unique's inverse: core/msel_split_spec_run.mojo
    `msel_target_codes_run`, the widen and the encoder across the host's workers), from y in its own dtype. TEXT
    labels: core/member_labels.mojo `member_labels_encode_text` (the Python door's str-label encoder: code-point
    order, np.unique's order of str labels; lane AUDIT-N-SPLIT, was refused)."""
    if y.dtype == MEMBER_LABELS_TEXT:
        var out = MselTargetCodes()
        var labels = member_labels_encode_text(y, "y", out.codes)
        out.m = labels.count()
        return out^
    if y.dtype == MEMBER_F32:
        return msel_target_codes_run(y.data, n, 0, 0)
    var given = MSEL_GIVEN_F64 if y.dtype == MEMBER_F64 else (MSEL_GIVEN_I32 if y.dtype == MEMBER_I32 else MSEL_GIVEN_I64)
    return msel_target_codes_run(0, n, y.data, given)


def split_joined_codes(y: MemberMatrix, name: String) raises -> MselTargetCodes:
    """StratifiedShuffleSplit's labels of a 2-D y (scikit-learn 1.9: each row's values' str joined by one space, then
    np.unique: `_strat_joined_rows` and `msel_joined_row_codes`): NumPy's str of an int is its decimal, of a float64
    Python's repr, of a float32 the same with the float32's own shortest digits (core/float_text.mojo
    `numpy_float32_str`). The rows' texts are built across the host's workers. TEXT labels (either layout)
    are their own str (core/member_labels.mojo `member_labels_encode_text_rows`). train_test_split(stratify=) of a 2-D
    array reads this body too (model_selection/msel_fn_entry.mojo)."""
    var n = y.rows
    var cols = y.cols
    if (y.dtype & 255) == MEMBER_LABELS_TEXT:
        var out = MselTargetCodes()
        out.m = member_labels_encode_text_rows(y, out.codes)
        return out^
    var rows_text = List[String](length=n, fill=String(""))
    var at = Int(rows_text.unsafe_ptr())
    var data = y.data
    var dtype = y.dtype
    var tasks = host_predict_task_count_work(n, n * cols)
    var chunk = host_predict_chunk(n, tasks)

    def join(t: Int) {imm at, imm data, imm dtype, imm cols, imm chunk, imm n}:
        var dst = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=at)
        var view = MemberMatrix(data, n, cols, dtype)
        var begin = t * chunk
        var end = min(begin + chunk, n)
        for i in range(begin, end):
            var text = String("")
            for j in range(cols):
                if j > 0:
                    text += " "
                var v = _y_at(view, i * cols + j)
                if dtype == MEMBER_I32 or dtype == MEMBER_I64:
                    text += String(Int(v))
                elif dtype == MEMBER_F32:
                    text += numpy_float32_str(v.cast[DType.float32]())
                else:
                    text += schema_float_repr(v)
            dst[unsafe_offset=i] = text^

    host_parallelize(join, max(tasks, 1))
    var coded = msel_joined_row_codes(rows_text)
    _ = len(rows_text)  # written through its address by the workers above
    return coded^


# ---------------------------------------------------------------- split


def _flatten(sides: List[List[Int64]], mut flat: List[Int64], mut ends: List[Int64]):
    """Every split's rows end to end into `flat` and each split's end into `ends` (the layout of
    mojolearn_estimator_folds): one memcpy per split, the splits across the host's workers."""
    var splits = len(sides)
    ends = List[Int64](length=splits, fill=Int64(0))
    var starts = List[Int](length=max(splits, 1), fill=0)
    var sources = List[Int](length=max(splits, 1), fill=0)
    var counts = List[Int](length=max(splits, 1), fill=0)
    var total = 0
    for s in range(splits):  # driver-loop: over the splits (their offsets)
        starts[s] = total
        counts[s] = len(sides[s])
        sources[s] = Int(sides[s].unsafe_ptr())
        total += counts[s]
        ends[s] = Int64(total)
    flat = List[Int64](length=total, fill=Int64(0))
    var dst_at = Int(flat.unsafe_ptr())
    var starts_at = Int(starts.unsafe_ptr())
    var sources_at = Int(sources.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())

    def gather(split: Int) {imm dst_at, imm starts_at, imm sources_at, imm counts_at}:
        var count = _IntP(unsafe_from_address=counts_at)[unsafe_offset=split]
        if count > 0:
            unsafe_memcpy(dest=_I64P(unsafe_from_address=dst_at + 8 * _IntP(unsafe_from_address=starts_at)[unsafe_offset=split]),
                          src=_I64P(unsafe_from_address=_IntP(unsafe_from_address=sources_at)[unsafe_offset=split]), count=count)

    host_parallelize(gather, splits)
    _ = len(starts)  # read through their addresses by the workers above
    _ = len(sources)
    _ = len(counts)


def _y_reads_there(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """Whether this split reads the labels of a y in a hand-off slot where they lie (lane w1177): one column of float32 or
    int32 words, by a splitter whose programs read the store that holds the slot. Several columns are stratified on by the
    texts of their rows (`split_joined_codes`), which are the host's to write. A few compares and two entry calls, once
    per split given such a y."""
    var dtype = call[].y.dtype & 255
    return (call[].y.cols == 1 and (dtype == MEMBER_F32 or dtype == MEMBER_I32)
            and msel_spec_slot_ok(slot[].spec, call[].route.mode, call[].route.vendor))


def _y_home(call: _CallPtr, mut held: List[Int64]) raises:
    """`call.y` in a hand-off slot as a host view of its words, brought home once, counted: labels that are read on the
    host. `held` keeps them."""
    var y = call[].y
    var dtype = y.dtype & 255
    held = List[Int64](length=max(y.rows * y.cols, 1), fill=Int64(0))  # (eight bytes hold an element of any type)
    member_handoff_read_view(call[].route, y, Int(held.unsafe_ptr()))
    call[].y = MemberMatrix(Int(held.unsafe_ptr()), y.rows, y.cols, dtype)


def _sides_there(slot: _SlotPtr, call: _CallPtr, n: Int, groups: MselGroupCodes) raises -> MselSides:
    """The splits by the labels of `call.y`, one column in a hand-off slot (`_y_reads_there`; lane w1177): coded where they
    lie by the library's one coding launch, float32 numbers as `msel_target_codes_run` codes host ones, then split as a
    fit's codes in a slot are (model_selection/msel_split_spec_run.mojo `msel_spec_sides`). The number of classes, their
    sizes and the row numbers of the folds come home; no label does."""
    if (call[].y.dtype & 255) == MEMBER_F32:
        return msel_spec_sides_targets(slot[].spec, n, member_x_word(call[].y), 0, 0, groups)
    var classes = List[UInt64]()
    var labels = call[].y
    labels.dtype = MEMBER_I32
    var codes = MemberLeft(member_handoff_label_codes(call[].route, labels, classes))
    var sides = msel_spec_sides(slot[].spec, n, member_x_word(codes.slot.view()), len(classes), groups)
    _ = codes.slot.given()  # read by the plans above
    return sides^


def _split(slot: _SlotPtr, call: _CallPtr) raises:
    """`<splitter>.split(X, y, groups)` (bindings/msel_split_door.mojo `msel_split` :1207-1286), in its order: X's
    row count where the splitter reads X, the stratified splitters' 2-D refusal, y, groups, then the splitter (the
    repeated splitters' seed and fold count first, as `msel_repeated_split`), its folds by `msel_spec_sides`. X and y in
    hand-off slots (lane w1177): X says its rows alone, and the labels are read where they lie (`_sides_there`)."""
    var kind = slot[].kind
    ref words = slot[].words
    var name = split_kind_name(kind)
    slot[].notices = List[Float64]()
    # (`_IterableCV` reads no X: its stored pairs, origin/main bindings/msel_split_door.mojo:1091, :1154)
    var x_used = not (kind == MSEL_SPEC_STRATIFIED_KFOLD or kind == MSEL_SPEC_STRATIFIED_SHUFFLE
                      or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD or kind == MSEL_SPEC_PREDEFINED
                      or kind == MSEL_SPEC_LISTED)
    var n = 0
    if x_used:
        if not call[].x.given():
            raise Error(_X_MISSING)
        n = call[].x.rows
    var y_used = msel_spec_stratified(kind)
    var y_words = List[Int64]()
    var y_there = y_used and member_is_handoff(call[].y) and _y_reads_there(slot, call)
    if y_used and member_is_handoff(call[].y) and not y_there:
        _y_home(call, y_words)
    var y = call[].y
    if (kind == MSEL_SPEC_STRATIFIED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD
            or kind == MSEL_SPEC_STRATIFIED_GROUP_KFOLD) and y.given() and y.cols > 1:
        _y_kind(y, name)
        _multi_output_refusal(y)
    if y_used:
        if not y.given():
            raise Error("The 'y' parameter should not be None.")
        if not y_there:
            _y_kind(y, name)
    var groups = MselGroupCodes()
    var classes_text = String("")
    if msel_spec_grouped(kind):
        if not _groups_given(call):
            raise Error("The 'groups' parameter should not be None.")
        groups = _groups(call, classes_text)
    if kind == MSEL_SPEC_LPO:
        _lpo_split_check(words, n)
    elif kind == MSEL_SPEC_LPGO:
        _lpgo_split_check(words, groups, classes_text, n)
    elif kind == MSEL_SPEC_LOGO and classes_text.byte_length() > 0 and groups.m() <= 1:
        # TEXT groups: msel_spec_sides' words with the classes as Python prints str labels
        raise Error("The groups parameter contains fewer than 2 unique groups (" + classes_text + "). "
                    + "LeaveOneGroupOut expects at least 2.")
    if slot[].fresh:
        slot[].spec.seed = MselSeed(_entropy_seed(SEED_NONE_SPLITTER), False)  # the door's os.urandom(8), per split call
    if kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        msel_repeated_check(slot[].spec.seed)
        slot[].spec.k = _repeated_folds(words)
    var coded = MselTargetCodes()
    var codes = 0
    var classes = 0
    if y_used:
        if y_there:
            pass  # (coded where they lie, below)
        elif kind == MSEL_SPEC_STRATIFIED_SHUFFLE and y.cols > 1:
            coded = split_joined_codes(y, name)
        else:
            if y.cols > 1:
                raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got a 2-D y of "
                            + String(y.cols) + " columns instead.")
            coded = _y_codes(y, y.rows)
        if not x_used:
            n = y.rows
        elif y.rows != n:
            raise Error("y has " + String(y.rows) + " labels for " + String(n) + " samples")
        if not y_there:
            codes = Int(coded.codes.unsafe_ptr())
            classes = coded.m
    if kind == MSEL_SPEC_PREDEFINED:
        n = len(slot[].spec.folds)
    var sides = MselSides()
    if y_there:
        sides = _sides_there(slot, call, n, groups)
    else:
        sides = msel_spec_sides(slot[].spec, n, codes, classes, groups)
    _ = len(coded.codes)  # the plans and fills read the codes through their address
    _ = len(y_words)
    _ = len(groups.codes)
    for q in range(len(sides.least)):  # small-loop(one notice per splitter warning)
        member_notice_add(slot[].notices, MEMBER_NOTICE_SPLIT_LEAST, Float64(sides.least[q]), Float64(slot[].spec.k))
    _flatten(sides.train, slot[].train, slot[].train_ends)
    _flatten(sides.test, slot[].test, slot[].test_ends)


from core.gcd import gcd_int as _gcd


def _comb_exact(n: Int, k_in: Int) -> Int:
    """n choose k in exact int64 (0 outside [0, n]: the door's `_comb`, Python's math.comb), -1 past 2**63 - 1. Step i
    is C(n - k + i, i) itself: its divisor is cancelled against c first (g = gcd(c, i), and i / g divides the factor),
    so no step overflows unless its binomial, and so the answer, does (lane AUDIT-N-SPLIT: c * f overflowed before
    the division near 2**62, and the double answer stopped at 2**53)."""
    if k_in < 0 or k_in > n:
        return 0
    var k = min(k_in, n - k_in)
    var c = 1
    for i in range(1, k + 1):  # small-loop(k factors of one binomial)
        var g = _gcd(c, i)
        var f = (n - k + i) // (i // g)
        var a = c // g
        if f != 0 and a > _INT64_MAX // f:
            return -1
        c = a * f
    return c


def _comb(n: Int, k: Int, name: String) raises -> Int:
    """`_comb_exact`, refused in words past 2**63 - 1 (Python's int is unbounded; the C answer is one int64)."""
    var c = _comb_exact(n, k)
    if c < 0:
        raise Error("OverflowError: mojolearn core C API: " + name + ".get_n_splits is past 2**63 - 1 splits, which "
                    + "the C answer (an int64 RESULT field) does not hold; Python's int answers it")
    return c


def _lpo_p(words: List[Float64], n: Int) raises -> Int:
    """LeavePOut.split's reading of a p Python stored as given (bindings/msel_split_door.mojo `msel_lpo_split`
    :767-772: `n <= p` with p as stored, then int(p)), after X's row count, in its words; the p read. One body for
    `split` and `split_window` (audit doors-meta H)."""
    var bad = Int(words[SPLIT_W_K_BAD])
    if bad == _BAD_TEXT:
        raise Error("TypeError: '<=' not supported between instances of 'int' and 'str'")
    if bad == _BAD_NONE:
        raise Error("TypeError: '<=' not supported between instances of 'int' and 'NoneType'")
    if bad == _BAD_FLOAT and Float64(n) <= words[SPLIT_W_K]:
        raise Error("p=" + schema_float_repr(words[SPLIT_W_K]) + " must be strictly less than the number of samples="
                    + String(n))
    if bad == _BAD_FLOAT:
        # w2-core-b (csmoke_c.cases2_p3split_leave_p_out_float_p; each language answered differently: C 10 splits,
        # Lean 11, MATLAB / Rust another form, Python / Julia this refusal through get_n_splits): scikit-learn's split
        # yields itertools.combinations(range(n_samples), self.p), which refuses a float p in these words after the
        # row-count check above; get_n_splits (`_comb_of_stored`) already did. Was the old door's int(p)
        raise Error("TypeError: 'float' object cannot be interpreted as an integer")
    return Int(words[SPLIT_W_K])


def _lpo_split_check(words: List[Float64], n: Int) raises:
    """`_lpo_p`, then the C form's own bound for `split`: every split held at once must have its rows addressable in
    int64 words. Past it `split_window` serves the same splits a window at a time (every adapter's `split` iterates
    those windows lazily, as Python yields them: audit doors-meta H)."""
    var p = _lpo_p(words, n)
    if p < 1 or p >= n:
        return  # the plan's own refusals and its one split (msel_plan_leave_p_out)
    var count = _comb_exact(n, p)
    if count < 0 or count > _INT64_MAX // max(n, 1):
        raise Error("OverflowError: mojolearn core C API: LeavePOut(p=" + String(p) + ").split of " + String(n)
                    + " rows makes more splits than one answer holds (their rows pass 2**63 - 1 int64 words); "
                    + "LeavePOut.split_window(X, start, count) answers them a window at a time")


#: LeavePOut's windowed split (audit doors-meta H; core/schema/split.json `split_window`): its TRANSFORM query word.
comptime SPLIT_QUERY_WINDOW = 1


def _lpo_unrank(n: Int, p: Int, rank: Int, comb: _IntP):
    """The `rank`-th p-subset of range(n) in lexicographic order (itertools.combinations' order) into `comb`
    (ascending). A binomial past 2**63 - 1 (`_comb_exact` -1) is above every int64 rank. O(n) binomials of p factors
    each; no allocation."""
    var r = rank
    var x = 0
    for i in range(p):  # small-loop(the subset's p positions)
        while True:  # small-loop(the candidates for position i: at most n)
            var c = _comb_exact(n - x - 1, p - i - 1)
            if c < 0 or r < c:
                comb[unsafe_offset=i] = x
                x += 1
                break
            r -= c
            x += 1


def _lpo_next(n: Int, p: Int, comb: _IntP):
    """The next p-subset in lexicographic order (the caller stops before the last one)."""
    var i = p - 1
    while i >= 0 and comb[unsafe_offset=i] == n - p + i:  # small-loop(the subset's positions from the right)
        i -= 1
    if i < 0:
        return
    comb[unsafe_offset=i] = comb[unsafe_offset=i] + 1
    for j in range(i + 1, p):  # small-loop(the positions after the one moved)
        comb[unsafe_offset=j] = comb[unsafe_offset=j - 1] + 1


def _lpo_window(slot: _SlotPtr, call: _CallPtr) raises:
    """`LeavePOut.split_window(X, start, count)` (audit doors-meta H; D9's lazy LeavePOut splits): the splits
    [start, start + count) of `split(X)` in its order (scikit-learn's LeavePOut._iter_test_indices: each test the
    next combination of range(n) of p rows, itertools' lexicographic order; its train every other row ascending), as
    the same four RESULT blocks; a window that passes the last split is cut there (none past it). Every adapter's
    `split` of this class iterates these windows (core/schema/split.json "iterated"), so no call holds more than one
    window's rows, as Python yields them one at a time. Each window split is unranked on its own (`_lpo_unrank`) at
    the start of its task's block and advanced from there (`_lpo_next`): the splits run across the host's workers."""
    if not call[].x.given():
        raise Error(_X_MISSING)
    var n = call[].x.rows
    if call[].params == 0 or call[].param_count < 2:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: LeavePOut.split_window reads start and count (two call words)")
    var given = _F64P(unsafe_from_address=call[].params)
    var start = Int(given[unsafe_offset=0])
    var count = Int(given[unsafe_offset=1])
    if start < 0:
        raise Error("ValueError: start must be a nonnegative integer, got " + String(start))
    if count < 1:
        raise Error("ValueError: count must be a positive integer, got " + String(count))
    slot[].notices = List[Float64]()
    var p = _lpo_p(slot[].words, n)
    if p < 1 or p >= n:
        # the plan's own refusals and its one split (msel_plan_leave_p_out): the whole form, then its window
        var sides = msel_spec_sides(slot[].spec, n, 0, 0, MselGroupCodes())
        var kept_train = List[List[Int64]]()
        var kept_test = List[List[Int64]]()
        for s in range(start, min(sides.splits(), start + count)):  # small-loop(at most one split)
            kept_train.append(sides.train[s].copy())
            kept_test.append(sides.test[s].copy())
        _flatten(kept_train, slot[].train, slot[].train_ends)
        _flatten(kept_test, slot[].test, slot[].test_ends)
        return
    var total = _comb_exact(n, p)
    if count > _INT64_MAX // max(n, 1):
        raise Error("OverflowError: mojolearn core C API: LeavePOut.split_window(count=" + String(count) + ") of "
                    + String(n) + " rows passes 2**63 - 1 int64 words; ask a smaller window")
    var stop = start + count if start <= _INT64_MAX - count else _INT64_MAX
    if total >= 0:
        stop = min(stop, total)
    var m = max(stop - start, 0)
    var q = n - p
    slot[].train = List[Int64](length=m * q, fill=Int64(0))
    slot[].test = List[Int64](length=m * p, fill=Int64(0))
    slot[].train_ends = List[Int64](length=m, fill=Int64(0))
    slot[].test_ends = List[Int64](length=m, fill=Int64(0))
    if m == 0:
        return
    var train_at = Int(slot[].train.unsafe_ptr())
    var test_at = Int(slot[].test.unsafe_ptr())
    var train_ends_at = Int(slot[].train_ends.unsafe_ptr())
    var test_ends_at = Int(slot[].test_ends.unsafe_ptr())
    var tasks = host_predict_task_count_work(m, m * n)
    var chunk = host_predict_chunk(m, tasks)

    def block(t: Int) {imm train_at, imm test_at, imm train_ends_at, imm test_ends_at, imm chunk, imm m, imm n,
                       imm p, imm q, imm start}:
        var lo = t * chunk
        var hi = min(lo + chunk, m)
        if lo >= hi:
            return
        var held = List[Int](length=max(p, 1), fill=0)
        var comb = _IntP(unsafe_from_address=Int(held.unsafe_ptr()))
        _lpo_unrank(n, p, start + lo, comb)
        var tr = _I64P(unsafe_from_address=train_at)
        var te = _I64P(unsafe_from_address=test_at)
        var tr_end = _I64P(unsafe_from_address=train_ends_at)
        var te_end = _I64P(unsafe_from_address=test_ends_at)
        for s in range(lo, hi):  # this task's splits, in order
            if s > lo:
                _lpo_next(n, p, comb)
            var j = 0
            var a = s * q
            for x in range(n):  # one split's rows: the combination's in test, every other in train
                if j < p and comb[unsafe_offset=j] == x:
                    te[unsafe_offset=s * p + j] = Int64(x)
                    j += 1
                else:
                    tr[unsafe_offset=a] = Int64(x)
                    a += 1
            tr_end[unsafe_offset=s] = Int64((s + 1) * q)
            te_end[unsafe_offset=s] = Int64((s + 1) * p)
        _ = len(held)  # read through `comb` above

    host_parallelize(block, tasks)


def _lpgo_split_check(words: List[Float64], groups: MselGroupCodes, classes_text: String, n: Int) raises:
    """LeavePGroupsOut.split's reading of an n_groups Python stored as given (bindings/msel_split_door.mojo
    `msel_lpgo_split` :888-899: `n_groups >= m` first, then operator.index), after the groups are coded, in its
    words; TEXT groups print their classes as str (msel_spec_sides prints numeric ids). Groups of another row count
    than X: msel_spec_sides' refusal comes first, as the door's label coding refuses them first."""
    if groups.n != n:
        return
    var bad = Int(words[SPLIT_W_K_BAD])
    var m = groups.m()
    if bad == _BAD_TEXT:
        raise Error("TypeError: '>=' not supported between instances of 'str' and 'int'")
    if bad == _BAD_NONE:
        raise Error("TypeError: '>=' not supported between instances of 'NoneType' and 'int'")
    var shown = String(Int(words[SPLIT_W_K]))
    if bad == _BAD_FLOAT:
        shown = schema_float_repr(words[SPLIT_W_K])
    if words[SPLIT_W_K] >= Float64(m) and (bad == _BAD_FLOAT or classes_text.byte_length() > 0):
        raise Error("The groups parameter contains fewer than (or equal to) n_groups (" + shown
                    + ") numbers of unique groups (" + _classes_words(groups, classes_text) + ").")
    if bad == _BAD_FLOAT:
        raise Error("TypeError: 'float' object cannot be interpreted as an integer")


def _comb_of_stored(words: List[Float64], n: Int, name: String) raises -> Int:
    """get_n_splits' `_comb(n, k)` of a p / n_groups Python stored as given (bindings/msel_split_door.mojo :1346-1350:
    `k < 0 or k > n` -> 0, else math.comb), in its words."""
    var bad = Int(words[SPLIT_W_K_BAD])
    if bad == _BAD_TEXT:
        raise Error("TypeError: '<' not supported between instances of 'str' and 'int'")
    if bad == _BAD_NONE:
        raise Error("TypeError: '<' not supported between instances of 'NoneType' and 'int'")
    var k = words[SPLIT_W_K]
    if k < 0.0 or k > Float64(n):
        return 0
    if bad == _BAD_FLOAT:
        raise Error("TypeError: 'float' object cannot be interpreted as an integer")
    return _comb(n, Int(k), name)


def _n_splits(slot: _SlotPtr, call: _CallPtr) raises -> Int:
    """`<splitter>.get_n_splits(X, y, groups)` (bindings/msel_split_door.mojo `msel_n_splits` :1289-1322), as one
    exact int64."""
    var kind = slot[].kind
    ref words = slot[].words
    var name = split_kind_name(kind)
    if kind == MSEL_SPEC_LOO:
        if not call[].x.given():
            raise Error(_X_NONE)
        return call[].x.rows
    if kind == MSEL_SPEC_LPO:
        if not call[].x.given():
            raise Error(_X_MISSING)
        return _comb_of_stored(words, call[].x.rows, name)
    if kind == MSEL_SPEC_LOGO or kind == MSEL_SPEC_LPGO:
        if not _groups_given(call):
            raise Error("The 'groups' parameter should not be None.")
        var classes_text = String("")
        var m = _groups(call, classes_text).m()
        if kind == MSEL_SPEC_LOGO:
            return m
        return _comb_of_stored(words, m, name)
    if kind == MSEL_SPEC_PREDEFINED:
        return len(slot[].spec.wants)
    if kind == MSEL_SPEC_LISTED:
        return len(slot[].spec.listed_test)  # `len(self._pairs)` (msel_split_door.mojo:1190)
    if kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        var per = _repeated_folds(words)
        var repeats = Int(words[SPLIT_W_REPEATS])
        if repeats > 0 and per > _INT64_MAX // repeats:
            raise Error("OverflowError: mojolearn core C API: " + name + ".get_n_splits is past 2**63 - 1 splits, "
                        + "which the C answer (an int64 RESULT field) does not hold; Python's int answers it")
        return per * repeats
    # the stored n_splits, as given (`sp.field("n_splits")`): an int for the KFold family and TimeSeriesSplit
    # (`msel_check_splits`), as given for the shuffle family (whose split reads int() of it)
    var stored = words[SPLIT_W_K]
    if stored != floor(stored) or isnan(stored) or isinf(stored):
        raise Error("TypeError: mojolearn core C API: " + name + ".get_n_splits answers an int64; n_splits="
                    + schema_float_repr(stored) + " is kept as given and Python's get_n_splits returns it unchanged "
                    + "(split reads int() of it): pass an int")
    return Int(stored)


# ---------------------------------------------------------------- ParameterGrid / ParameterSampler


def _sampler_n_iter(words: List[Float64]) raises -> Int:
    """`_search_index(n_iter, "n_iter")` (bindings/msel_candidates_door.mojo:65-71) from the words."""
    var bad = Int(words[SPLIT_W_K_BAD])
    if bad == 1:
        raise Error("TypeError: n_iter must be an integer")
    if bad != 0:
        raise Error("TypeError: n_iter requires native numeric scalar or single-element buffer storage")
    return Int(words[SPLIT_W_K])


def _grid_len(slot: _SlotPtr, call: _CallPtr) raises -> Float64:
    """__len__ of a ParameterGrid (its candidate count) or a ParameterSampler (`msel_sampler_len`)."""
    var layout = split_grid_layout_of_words(call[].params, call[].param_count)
    var total = layout.shape.count()
    if slot[].kind == SPLIT_KIND_GRID:
        return Float64(total)
    var count = min(_sampler_n_iter(slot[].words), total)  # `msel_sampler_len`: min(n_iter, len(grid))
    if count < 0:
        raise Error("ValueError: __len__() should return >= 0")
    return Float64(count)


def _grid_iter(slot: _SlotPtr, call: _CallPtr) raises:
    """__iter__ (the whole expansion, or the sampler's candidates) and __getitem__ (query 0: one candidate)."""
    slot[].notices = List[Float64]()
    var layout = split_grid_layout_of_words(call[].params, call[].param_count)
    slot[].choice_cols = layout.entries
    # lane core10 (mechanism 11): the entries in each dict's sorted key order (`entry_of`), once per call (E words)
    slot[].order = List[Int64](capacity=max(layout.entries, 1))
    for d in range(len(layout.entry_of)):  # small-loop(the grid's dicts)
        for j in range(len(layout.entry_of[d])):  # small-loop(one dict's sorted keys)
            slot[].order.append(Int64(layout.entry_of[d][j]))
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if slot[].kind == SPLIT_KIND_GRID and query == 0:
        if call[].params == 0 or call[].param_count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: ParameterGrid.__getitem__ needs its ind word")
        slot[].dicts = List[Int64]()
        slot[].choices = List[Int64]()
        split_grid_candidate(layout, Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0]), slot[].dicts, slot[].choices)
        return
    if query >= 0:
        member_unsupported(split_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)
    if slot[].kind == SPLIT_KIND_GRID:
        split_grid_expand(layout, slot[].dicts, slot[].choices)
        return
    # ParameterSampler (`msel_sampler_list` :124-146): n_iter, the seed's kind, the grid, the warning, the seed
    ref words = slot[].words
    var n_iter = _sampler_n_iter(words)
    if words[SPLIT_W_SEED_BAD] != 0.0:
        raise Error("TypeError: random_state must be None or a non-negative native integer")
    var total = layout.shape.count()
    if total < n_iter:
        member_notice_add(slot[].notices, SPLIT_NOTICE_SAMPLER_SPACE, Float64(total), Float64(n_iter))
        n_iter = total
    var seed = UInt64(0)
    if words[SPLIT_W_SEED_NONE] != 0.0:
        seed = _entropy_seed(SEED_NONE_SPLITTER)  # ParameterSampler: a sampler users iterate (Andrew, 2026-12-08)
    else:
        var bits = _seed_bits(words)
        if bitcast[DType.int64](bits) < 0:
            raise Error(msel_seed_refusal())
        seed = bits
    var order = split_sampler_order(meta_route_entries().split, seed, total, n_iter)
    slot[].dicts = List[Int64](capacity=max(len(order), 1))
    slot[].choices = List[Int64](capacity=max(len(order) * layout.entries, 1))
    for k in range(len(order)):  # driver-loop: over the sampled candidates (one mixed-radix locate each)
        split_grid_candidate(layout, order[k], slot[].dicts, slot[].choices)


# ---------------------------------------------------------------- the entry


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block of the last call; the slot owns the words until this state's next call or free."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= SPLIT_BLOCK_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SPLIT member has " + String(SPLIT_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_NOTICES if block == SPLIT_BLOCK_COUNT - 1 else MEMBER_BLOCK_FAMILY + block
    if block == SPLIT_BLOCK_TRAIN:
        call[].dst = MemberMatrix(Int(slot[].train.unsafe_ptr()), 1, len(slot[].train), MEMBER_I64)
    elif block == SPLIT_BLOCK_TRAIN_ENDS:
        call[].dst = MemberMatrix(Int(slot[].train_ends.unsafe_ptr()), 1, len(slot[].train_ends), MEMBER_I64)
    elif block == SPLIT_BLOCK_TEST:
        call[].dst = MemberMatrix(Int(slot[].test.unsafe_ptr()), 1, len(slot[].test), MEMBER_I64)
    elif block == SPLIT_BLOCK_TEST_ENDS:
        call[].dst = MemberMatrix(Int(slot[].test_ends.unsafe_ptr()), 1, len(slot[].test_ends), MEMBER_I64)
    elif block == SPLIT_BLOCK_DICT:
        call[].dst = MemberMatrix(Int(slot[].dicts.unsafe_ptr()), 1, len(slot[].dicts), MEMBER_I64)
    elif block == SPLIT_BLOCK_CHOICES:
        call[].dst = MemberMatrix(Int(slot[].choices.unsafe_ptr()), len(slot[].dicts), slot[].choice_cols, MEMBER_I64)
    elif block == SPLIT_BLOCK_N_SPLITS:
        call[].dst = MemberMatrix(Int(slot[].n_splits.unsafe_ptr()), 1, len(slot[].n_splits), MEMBER_I64)
    elif block == SPLIT_BLOCK_ORDER:
        call[].dst = MemberMatrix(Int(slot[].order.unsafe_ptr()), 1, len(slot[].order), MEMBER_I64)
    elif block == MEMBER_BLOCK_NOTICES:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SPLIT member has no block " + String(block))
    call[].block = block
    call[].out_cols = SPLIT_BLOCK_COUNT


def _split_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_PAIR | MEMBER_READS_UNFITTED
        # (lane w1177) `split`'s X and y in hand-off slots, on a GPU route whose store holds them: `_split`
        return _CAPABILITIES | (_SPLIT_THERE if member_handoff_route(call[].route) else 0)
    if operation == MEMBER_OP_NEW:
        if call[].param_count < SPLIT_WORDS or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SPLIT member takes at least " + String(SPLIT_WORDS) + " words")
        var given = _F64P(unsafe_from_address=call[].params)
        var words = List[Float64](length=call[].param_count, fill=0.0)
        for i in range(call[].param_count):  # small-loop(the NEW words: 18 and a PredefinedSplit's folds)
            words[i] = given[unsafe_offset=i]
        var kind = Int(words[SPLIT_W_KIND])
        if not _known_kind(kind):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown SPLIT member kind " + String(kind))
        var spec = MselSplitSpec()
        if split_is_splitter(kind):
            spec = split_spec_of_words(words, meta_route_entries().split)
        call[].state = _mint(words^, spec^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: a SPLIT member's outputs are data-sized: call the method "
                    + "with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and split_is_splitter(kind):
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
            if kind == MSEL_SPEC_LPO and call[].block == SPLIT_QUERY_WINDOW:
                _lpo_window(slot, call)  # LeavePOut.split_window (audit doors-meta H)
                return 0
            member_unsupported(split_kind_name(kind), operation)
        _split(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and _is_grid(kind):
        _grid_iter(slot, call)
    elif operation == MEMBER_OP_SCORE and split_is_splitter(kind):
        var count = _n_splits(slot, call)
        var one: List[Int64] = [Int64(count)]
        slot[].n_splits = one^  # the RESULT field `n_splits` (exact int64)
        call[].value = Float64(count)
    elif operation == MEMBER_OP_SCORE and _is_grid(kind):
        # lane core-audit3 (core12 last-g3 6): __len__ answers ONE int64 as get_n_splits does (the RESULT field `len`,
        # export block FAMILY+6, core/schema/split.json), so no language reads a count from a double or an array
        var length = _grid_len(slot, call)
        var one: List[Int64] = [Int64(Int(length))]
        slot[].n_splits = one^
        call[].value = length
    else:
        member_unsupported(split_kind_name(kind), operation)
    return 0


def split_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the SPLIT family (schema `MEMBER_ABI`)."""
    try:
        var word = _split_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock; a split reads its own words (an unseeded splitter's fresh seed comes from the splitter group
            # of core/seed_none.mojo, its own entropy reader); the x_prep helpers read the call's words. A meta reading
            # this state's spec (`split_spec_of_handle`) reads words its calls never write. So its C calls take no
            # process lock.
            # MEMBER_STATE_LOCKED (lane lock-fix2, 2026-12-10; core/process_lock.mojo "TWO-STATE CALLS"): a SPLIT state
            # is READ by other calls (`split_spec_of_handle`: a meta construction or set_params given cv=, the msel
            # functions), while its own set_params REWRITES `record.words` / `keys` / `values`. With GIL_FREE alone
            # the set_params took nothing, so a set_params on another thread could tear the words a construction was
            # reading ("safe by one-state-one-thread" was assumed, not enforced). Now its own calls take the state's
            # lock, and every call that names it as a value takes the process lock then this state's lock, so the two
            # are serialised by the core. No state keeps a SPLIT handle (the meta copies the spec at admission), and a
            # split call names no other state: the bit's condition holds. Two calls on two splitters still run at once.
            word |= MEMBER_GIL_FREE | MEMBER_STATE_LOCKED
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
