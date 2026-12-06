# SPDX-License-Identifier: Apache-2.0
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
  split_grid_words(dicts, keys, counts)   a parameter grid's shape as call words (a ParameterGrid / Sampler call; the
                                          SHARED NEED of member_host_call, RESULT "SHARED NEEDS" R1-3)
  split_grid_layout(dicts, keys, counts)  the same as a SplitGridLayout (shape + each sorted key's grid entry) for a
                                          search that expands its own record's grid (E1c), in the same order
  split_sampler_order(route, seed, total, n_iter)
                                          ParameterSampler's candidate indexes (the first n_iter of a permutation of
                                          the expanded grid), the one body of `__iter__` and of a RandomizedSearchCV
  split_resample_of_state(entry, allow_mc, who)
                                          a PermutationMethod / MonteCarloMethod handle as the stats tests' StResample
                                          (x_prep/stats_tests_run.mojo), with bindings/stats_tests_native_door.mojo
                                          `_resampling`'s checks and words (the test's own name `who`)

THE MEMBER ENTRY `split_member_v2` (core/member_abi.mojo), kinds = the NEW word 0 (MSEL_SPEC_* 1-15 the splitters,
SPLIT_KIND_GRID 20, SPLIT_KIND_SAMPLER 21, SPLIT_KIND_PERMUTATION 22, SPLIT_KIND_MONTE_CARLO 23):
  NEW        the words (core/schema/split.json "source": the layout) are kept; a splitter's spec is built
  TRANSFORM  split (RESULT: export blocks FAMILY train, FAMILY+1 train_ends, FAMILY+2 test, FAMILY+3 test_ends, the
             layout of mojolearn_estimator_folds), a grid's __iter__ and (query 0) __getitem__ (FAMILY+4 dict,
             FAMILY+5 choices: candidates x grid entries, -1 for an entry of another dict)
  SCORE      get_n_splits, a grid's __len__ (call.value)
  EXPORT     those blocks and MEMBER_BLOCK_NOTICES (StratifiedKFold's least-populated-class warning, the sampler's
             small-space warning: read with mojolearn_estimator_notice after the call)
x is read for its row count only; y (float32, float64, int32 or int64) holds a stratified splitter's labels; a
splitter's call words carry `groups` ([0] given, [1] count, then the values as float64: core/schema/split.json).

WHAT IS NOT SERVED (refused in words, never different): a TEXT y or text groups (the C call takes TEXT y only for
SCORE of a fit on text labels: c_pending, RESULT); a float32 2-D y of StratifiedShuffleSplit whose values are not
whole numbers below 2**24 (its joined-row text is NumPy's float32 str, which the core does not print: c_pending);
get_n_splits above 2**53 (a double's exact range). Python yields LeaveOneOut / LeavePOut / the group-out splits
lazily; the C form holds them all (the same rows).

SECOND BINARY: compiled into the C library only (it reads the C state table and lane E0's META rows); its state store
is a process slot by name, `MojolearnSplitMemberStoreV1`, of which a second copy in another C library is a second
store with its own handles (a handle of the other library is refused by the generation check of its own store and by
`split_spec_of_handle`'s library check). Nothing here publishes a member entry.

Cost (AGENTS.md "Care"): NEW builds the spec once (a PredefinedSplit's fold codes: one parallel label encode). A split
call is the door's: X's row count, one label encode of y / groups across the host's workers, the plans and fill, and
one copy of the splits into the four flat blocks (memcpy per split, splits across the host's workers); the RESULT
copy is the C library's. Nothing per row in a serial loop but the refusal paths and the joined-row text (one String
per row, built across the host's workers).
"""
from std.sys.info import size_of
from std.memory import bitcast, unsafe_memcpy
from std.math import floor, isinf, isnan
from std.ffi import external_call
from std.os import getenv
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS,
    MEMBER_OP_EXPORT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_NOTICES,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_NOTICES, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_HOME_HOST,
    member_call_from_spans, member_unsupported,
)
from core.member_families import MEMBER_FAMILY_SPLIT
from core.entry_table import EntryRef
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_resolve import native_resolve_word
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.label_encode import host_unique_inverse, LABEL_KIND_F64
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS, MEMBER_NOTICE_SPLIT_LEAST
from core.member_schema_text import schema_float_repr
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)
from core.member_state_table import MemberStatePtr, member_state_find
from core.member_route_rows_meta import meta_route_entries
from core.arena_prog_run import MetricArenaOwner
from core.msel_split_run import MselCounterRng
from core.msel_parameter_grid_run import ParameterGridShape, parameter_grid_advance
from core.msel_split_plan_run import (
    MselSeed, MselSplitRoute, MselSizeWord, msel_size_none, msel_repeated_check, msel_seed_refusal, msel_draw_rows,
    MSEL_SIZE_NONE, MSEL_SIZE_INT, MSEL_SIZE_REAL, MSEL_SIZE_BAD,
)
from core.msel_split_spec_run import (
    MselSplitSpec, MselGroupCodes, MselTargetCodes, msel_spec_sides, msel_target_codes_run,
    msel_joined_row_codes, msel_spec_stratified, msel_spec_grouped,
    MSEL_SPEC_KFOLD, MSEL_SPEC_STRATIFIED_KFOLD, MSEL_SPEC_GROUP_KFOLD, MSEL_SPEC_STRATIFIED_GROUP_KFOLD,
    MSEL_SPEC_TIME_SERIES, MSEL_SPEC_LOO, MSEL_SPEC_LPO, MSEL_SPEC_LOGO, MSEL_SPEC_LPGO, MSEL_SPEC_PREDEFINED,
    MSEL_SPEC_SHUFFLE, MSEL_SPEC_GROUP_SHUFFLE, MSEL_SPEC_STRATIFIED_SHUFFLE, MSEL_SPEC_REPEATED_KFOLD,
    MSEL_SPEC_REPEATED_STRATIFIED_KFOLD, MSEL_GIVEN_F64, MSEL_GIVEN_I32, MSEL_GIVEN_I64,
)
from x_prep.stats_tests_run import StResample

# ---- the kinds beside the splitters' MSEL_SPEC_* codes (core/schema/split.json "kind" and NEW word 0)
comptime SPLIT_KIND_GRID = 20
comptime SPLIT_KIND_SAMPLER = 21
comptime SPLIT_KIND_PERMUTATION = 22
comptime SPLIT_KIND_MONTE_CARLO = 23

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
comptime SPLIT_BLOCK_COUNT = 7

#: The sampler's small-space warning (bindings/msel_candidates_door.mojo:132-135: a UserWarning), a notice triple
#: (code, the grid's size, n_iter). SHARED NEED (RESULT R1-4): the owner of core/member_notices.mojo /
#: core/member_notice_text.mojo adds this code and its text; this constant must equal the number it assigns.
comptime SPLIT_NOTICE_SAMPLER_SPACE = 21

comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_NOTICES
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _EXACT = 9007199254740992  # 2**53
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
    if kind == SPLIT_KIND_GRID:
        return "ParameterGrid"
    if kind == SPLIT_KIND_SAMPLER:
        return "ParameterSampler"
    if kind == SPLIT_KIND_PERMUTATION:
        return "PermutationMethod"
    if kind == SPLIT_KIND_MONTE_CARLO:
        return "MonteCarloMethod"
    return "splitter kind " + String(kind)


@always_inline
def split_is_splitter(kind: Int) -> Bool:
    return kind >= MSEL_SPEC_KFOLD and kind <= MSEL_SPEC_REPEATED_STRATIFIED_KFOLD


@always_inline
def _is_grid(kind: Int) -> Bool:
    return kind == SPLIT_KIND_GRID or kind == SPLIT_KIND_SAMPLER


def _known_kind(kind: Int) -> Bool:
    return split_is_splitter(kind) or (kind >= SPLIT_KIND_GRID and kind <= SPLIT_KIND_MONTE_CARLO)


# ---------------------------------------------------------------- seeds, sizes, codes


def _entropy_seed() raises -> UInt64:
    """One 64-bit seed from eight bytes of OS entropy (`getentropy`, the source of the door's `os.urandom(8)`),
    little-endian as `int.from_bytes(..., 'little')` decodes it (bindings/msel_split_door.mojo:430-432). The same
    body as training/mlp_member.mojo `_entropy_seed` (private there; kept here so this family does not import the
    MLP member)."""
    var raw = List[UInt8](length=8, fill=0)
    var status = external_call["getentropy", Int32](raw.unsafe_ptr(), Int(8))
    if status != 0:
        raise Error("RuntimeError: OS entropy must return eight bytes")
    var seed = UInt64(0)
    for i in range(8):  # small-loop(one seed word from native entropy)
        seed |= UInt64(raw[i]) << UInt64(8 * i)
    return seed


def _sabotage() -> Bool:
    """The door's dormant negative control of the fold order (bindings/msel_split_door.mojo `msel_sabotage`): both
    MOJOLEARN_FOLD_ORDER_SABOTAGE and MOJOLEARN_HOST_ALLOW_SABOTAGE set to 1. Read once per construction."""
    return getenv("MOJOLEARN_FOLD_ORDER_SABOTAGE", "") == "1" and getenv("MOJOLEARN_HOST_ALLOW_SABOTAGE", "") == "1"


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
        raise Error("member ABI: a SPLIT member takes " + String(SPLIT_WORDS) + " words, got " + String(len(words)))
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
            raise Error("member ABI: a PredefinedSplit's test_fold words are short")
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
    s.seed = _seed_of_words(words, _seed_used(kind, words))
    s.route = route
    s.sabotage = _sabotage()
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


def split_spec_of_handle(handle: Int) raises -> MselSplitSpec:
    """A `cv` given as a SPLIT state handle (module note, THE CONTRACT). Once per meta admission."""
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_SPLIT:
        raise Error("TypeError: mojolearn core C API: cv names a " + entry[].record.name
                    + " state; a cv state is one of the splitters (KFold, StratifiedKFold, ...)")
    var mine = EntryRef(split_member_v2, 0)
    if native_resolve_word(entry[].plan.member.entry.call) != native_resolve_word(mine.call):
        raise Error("ValueError: mojolearn core C API: the cv " + entry[].record.name + " was made by another core "
                    + "library; a meta-estimator takes a splitter made by its own library")
    ref words = entry[].record.words
    if len(words) < SPLIT_WORDS or not split_is_splitter(Int(words[SPLIT_W_KIND])):
        raise Error("TypeError: mojolearn core C API: cv names a " + entry[].record.name
                    + " state, which is not a splitter")
    var kind = Int(words[SPLIT_W_KIND])
    var spec = split_spec_of_words(words, meta_route_entries().split)
    if split_seed_fresh(words):
        spec.seed = MselSeed(_entropy_seed(), False)  # once, as the Python admission's msel_seed reads os.urandom
    if kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        # the Python admission's strict order (msel_split_spec_unpack.mojo:136-157): the seed, then the repeats'
        # fold count (n_repeats > 0 was refused at construction)
        msel_repeated_check(spec.seed)
        spec.k = _repeated_folds(words)
    return spec^


# ---------------------------------------------------------------- parameter grids


struct SplitGridLayout(Movable):
    """A parameter grid's shape (`shape.widths[d]`: dict d's value counts, its keys in sorted order) and, per dict
    and sorted key, the grid entry it came from (`entry_of[d][j]`: the index of the mojolearn_estimator_grid call).
    `entries` the entry count. A grid of no entry is one empty dict (Python's ParameterGrid({}): one candidate)."""
    var shape: ParameterGridShape
    var entry_of: List[List[Int]]
    var entries: Int

    def __init__(out self):
        self.shape = ParameterGridShape()
        self.entry_of = List[List[Int]]()
        self.entries = 0


def _text_less(a: String, b: String) -> Bool:
    """Python's str order (code points; UTF-8 byte order is the same order)."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    var n = min(len(x), len(y))
    for i in range(n):  # small-loop(the bytes of two parameter names)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def _grid_ranks(dicts: List[Int], keys: List[String]) raises -> List[Int]:
    """Each grid entry's rank among its dict's keys in sorted order (ParameterGrid sorts every dict's keys). Two
    entries naming one key of one dict are refused (a dict has each key once). Once per call of a grid state."""
    var count = len(dicts)
    var ranks = List[Int](length=count, fill=0)
    for e in range(count):  # small-loop(the grid entries: a handful)
        for f in range(count):  # small-loop(the grid entries)
            if f == e or dicts[f] != dicts[e]:
                continue
            if keys[f] == keys[e]:
                raise Error("ValueError: mojolearn core C API: parameter grid dict " + String(dicts[e]) + " names "
                            + keys[e] + " twice")
            if _text_less(keys[f], keys[e]):
                ranks[e] += 1
    return ranks^


def split_grid_words(dicts: List[Int], keys: List[String], counts: List[Int]) raises -> List[Float64]:
    """A grid state's call words (SHARED NEED R1-3, core/member_host_door.mojo `member_host_call`): [0] a slot for
    __getitem__'s ind (the method keyword packs option 0 and is summed in), [1] the entry count E, then per entry its
    dict, its value count and its key's sorted rank in its dict. Once per call of a ParameterGrid / Sampler state."""
    var ranks = _grid_ranks(dicts, keys)
    var words = List[Float64](capacity=2 + 3 * len(dicts))
    words.append(0.0)
    words.append(Float64(len(dicts)))
    for e in range(len(dicts)):  # small-loop(the grid entries)
        words.append(Float64(dicts[e]))
        words.append(Float64(counts[e]))
        words.append(Float64(ranks[e]))
    return words^


def _layout_of(dicts: List[Int], counts: List[Int], ranks: List[Int]) raises -> SplitGridLayout:
    """The layout from per-entry dict, count and rank: dicts 0 .. max (a dict index no entry names is an empty
    dict), each dict's widths in sorted key order."""
    var out = SplitGridLayout()
    out.entries = len(dicts)
    var top = 0
    for e in range(len(dicts)):  # small-loop(the grid entries)
        if dicts[e] < 0:
            raise Error("ValueError: mojolearn core C API: grid " + String(dicts[e]) + " is not the index of a dict")
        top = max(top, dicts[e] + 1)
    top = max(top, 1)
    for d in range(top):  # small-loop(the grid's dicts)
        var size = 0
        for e in range(len(dicts)):  # small-loop(the grid entries)
            if dicts[e] == d:
                size += 1
        var widths = List[Int](length=size, fill=0)
        var which = List[Int](length=size, fill=-1)
        for e in range(len(dicts)):  # small-loop(the grid entries)
            if dicts[e] == d:
                if ranks[e] < 0 or ranks[e] >= size or which[ranks[e]] >= 0:
                    raise Error("member ABI: a parameter grid's key ranks are not a permutation")
                widths[ranks[e]] = counts[e]
                which[ranks[e]] = e
        out.shape.add(widths^)
        out.entry_of.append(which^)
    return out^


def split_grid_layout(dicts: List[Int], keys: List[String], counts: List[Int]) raises -> SplitGridLayout:
    """A record's grid (core/member_schema_state.mojo grid_dicts / grid_keys / grid_counts) as its layout: the
    expansion order of bindings/msel_parameter_grid_door.mojo (the contract for lane E1c's searches)."""
    return _layout_of(dicts, counts, _grid_ranks(dicts, keys))


def _layout_of_words(words: Int, count: Int) raises -> SplitGridLayout:
    """The layout from a grid call's words (`split_grid_words`); fewer than two words: no entry."""
    var w = _F64P(unsafe_from_address=words)
    var entries = Int(w[1]) if count >= 2 else 0
    if entries < 0 or 2 + 3 * entries > count:
        raise Error("member ABI: a parameter grid's call words are short")
    var dicts = List[Int](length=entries, fill=0)
    var counts = List[Int](length=entries, fill=0)
    var ranks = List[Int](length=entries, fill=0)
    for e in range(entries):  # small-loop(the grid entries)
        dicts[e] = Int(w[2 + 3 * e])
        counts[e] = Int(w[3 + 3 * e])
        ranks[e] = Int(w[4 + 3 * e])
    return _layout_of(dicts, counts, ranks)


def _candidate(layout: SplitGridLayout, index: Int, mut dicts: List[Int64], mut choices: List[Int64]) raises:
    """Candidate `index` of the expansion (negative counts from the end; IndexError's words past the end:
    `ParameterGridShape.locate`, the door's `PreparedParameterGrid.item`) appended: its dict and one row of E
    positions (-1 for an entry of another dict)."""
    var positions = List[Int]()
    var d = layout.shape.locate(index, positions)
    dicts.append(Int64(d))
    var first = len(choices)
    for _ in range(layout.entries):  # small-loop(one candidate's row)
        choices.append(Int64(-1))
    for j in range(len(positions)):  # small-loop(the candidate's sorted keys)
        choices[first + layout.entry_of[d][j]] = Int64(positions[j])


def _expand(layout: SplitGridLayout, mut dicts: List[Int64], mut choices: List[Int64]):
    """Every candidate in iteration order (`PreparedParameterGrid.expand`: the dicts in order, each by the odometer,
    the rightmost sorted key fastest: `parameter_grid_advance`)."""
    var total = layout.shape.count()
    var width = layout.entries
    dicts = List[Int64](capacity=max(total, 1))
    choices = List[Int64](length=total * width, fill=Int64(-1))
    var c = 0
    for d in range(layout.shape.grids()):  # driver-loop: over the grid's dicts, in order
        ref widths = layout.shape.widths[d]
        var rank = len(widths)
        var positions = List[Int](length=rank, fill=0)
        while True:  # driver-loop: over one dict's candidates (the door's odometer)
            dicts.append(Int64(d))
            for j in range(rank):  # small-loop(one candidate's sorted keys)
                choices[c * width + layout.entry_of[d][j]] = Int64(positions[j])
            c += 1
            if not parameter_grid_advance(widths, positions):
                break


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
        out.append(Int(rows[k]))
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
    """`_rs_seed` (:187-205): None (seed 0) or a non-negative integer."""
    if v.kind == SCHEMA_VALUE_NONE:
        return 0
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
        var rng = _value_of(keys, values, "rng", none)
        var state = _value_of(keys, values, "random_state", none)
        if rng.kind != SCHEMA_VALUE_NONE and state.kind != SCHEMA_VALUE_NONE:
            raise Error("TypeError: " + who + ": the PermutationMethod has both `rng` and `random_state`; specify"
                        + " one of `rng` or `random_state`.")
        if rng.kind != SCHEMA_VALUE_NONE:
            seed = _rs_seed(rng, "rng", who)
        else:
            seed = _rs_seed(state, "random_state", who)
    return StResample(mc, count, seed)


def split_resample_of_handle(handle: Int, allow_mc: Bool, who: String) raises -> StResample:
    """`split_resample_of_state` of a handle (a function's ESTIMATOR value)."""
    return split_resample_of_state(member_state_find(handle), allow_mc, who)


# ---------------------------------------------------------------- the state store


struct SplitMemberSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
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
    var notices: List[Float64]

    def __init__(out self):
        self.generation = 0
        self.live = False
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
        self.notices = List[Float64]()


struct SplitMemberStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[SplitMemberSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[SplitMemberSlot]]()
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[SplitMemberStore, "MojolearnSplitMemberStoreV1", 2]
comptime _SlotPtr = MutPointer[SplitMemberSlot, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    # Under the store's lock; a chunk's buffer never grows.
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[SplitMemberSlot]()


def _mint(var words: List[Float64], var spec: MselSplitSpec) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live SPLIT member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[SplitMemberSlot](length=_CHUNK, fill=SplitMemberSlot()))
            index = store[].count
            store[].count += 1
        var slot = _SlotPtr(unsafe_from_address=_slot_address(index))
        slot[].generation += 1
        slot[].live = True
        slot[].kind = Int(words[SPLIT_W_KIND])
        slot[].fresh = split_seed_fresh(words)
        slot[].words = words^
        slot[].spec = spec^
        return slot[].generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The slot address of a live handle; a released, foreign or made-up handle is refused (never a stale read)."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        var address = _slot_address(index)
        var slot = _SlotPtr(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        if release:
            var empty = SplitMemberSlot()
            empty.generation = slot[].generation
            slot[] = empty^
            store[].free.append(index)
        return address
    finally:
        shared_slot_unlock(lock)


# ---------------------------------------------------------------- the call's inputs


def _groups_given(call: _CallPtr) -> Bool:
    """The method keyword `groups` was given (option word 0, its none_flag_word)."""
    return call[].params != 0 and call[].param_count >= 2 and _F64P(unsafe_from_address=call[].params)[0] != 0.0


def _groups(call: _CallPtr) raises -> MselGroupCodes:
    """`groups` (option word 1 its count, then its values as float64) as sorted-order codes (the door's label codes of
    groups, bindings/msel_split_unpack.mojo `msel_label_codes` over np.unique). Not given: `given` False."""
    if not _groups_given(call):
        return MselGroupCodes()
    var w = _F64P(unsafe_from_address=call[].params)
    var count = Int(w[1])
    if count < 0 or 2 + count > call[].param_count:
        raise Error("member ABI: a SPLIT call's groups words are short")
    return _value_codes(call[].params + 16, count, "groups")


def _dense(view: MemberMatrix, what: String) raises:
    if view.home != MEMBER_HOME_HOST or view.stride != view.cols or view.offset != 0:
        raise Error("TypeError: a SPLIT member reads " + what + " as a dense host view")


def _y_at(y: MemberMatrix, i: Int) -> Float64:
    """Element i (row-major) of y as a float64."""
    if y.dtype == MEMBER_F64:
        return _F64P(unsafe_from_address=y.data)[i]
    if y.dtype == MEMBER_I32:
        return Float64(_I32P(unsafe_from_address=y.data)[i])
    if y.dtype == MEMBER_I64:
        return Float64(_I64P(unsafe_from_address=y.data)[i])
    return Float64(_F32P(unsafe_from_address=y.data)[i])


def _y_kind(y: MemberMatrix, name: String) raises:
    if y.dtype != MEMBER_F32 and y.dtype != MEMBER_F64 and y.dtype != MEMBER_I32 and y.dtype != MEMBER_I64:
        raise Error("NotImplementedError: mojolearn core C API: " + name + ".split reads y as float32, float64, int32 "
                    + "or int64 labels; text labels are c_pending (the C call takes a TEXT y only for SCORE of a fit"
                    + " on text labels)")
    _dense(y, "y")


def _multi_output_refusal(y: MemberMatrix) raises:
    """`_strat_multi_output_refusal` (bindings/msel_split_door.mojo:1161-1204): scikit-learn's type_of_target of a 2-D
    numeric y of several columns. Refusal path only."""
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
    `msel_target_codes_run`, the widen and the encoder across the host's workers), from y in its own dtype."""
    if y.dtype == MEMBER_F32:
        return msel_target_codes_run(y.data, n, 0, 0)
    var given = MSEL_GIVEN_F64 if y.dtype == MEMBER_F64 else (MSEL_GIVEN_I32 if y.dtype == MEMBER_I32 else MSEL_GIVEN_I64)
    return msel_target_codes_run(0, n, y.data, given)


def _joined_codes(y: MemberMatrix, name: String) raises -> MselTargetCodes:
    """StratifiedShuffleSplit's labels of a 2-D y (scikit-learn 1.9: each row's values' str joined by one space, then
    np.unique: `_strat_joined_rows` and `msel_joined_row_codes`): NumPy's str of an int is its decimal, of a float64
    Python's repr; a float32's is NumPy's float32 str, printed here only for whole values below 2**24 (where it is the
    float64 repr: c_pending otherwise). The rows' texts are built across the host's workers."""
    var n = y.rows
    var cols = y.cols
    if y.dtype == MEMBER_F32:
        for i in range(n * cols):  # small-loop(a float32 target's values: the c_pending test, once per split)
            var v = _y_at(y, i)
            if isnan(v) or v != floor(v) or v >= 16777216.0 or v <= -16777216.0:
                raise Error("NotImplementedError: mojolearn core C API: " + name + " stratifies a 2-D float32 y on "
                            + "NumPy's float32 str of each value, which the core prints for whole values below 2**24 "
                            + "only (c_pending); pass y as float64")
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
                else:
                    text += schema_float_repr(v)
            dst[i] = text^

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
        var count = _IntP(unsafe_from_address=counts_at)[split]
        if count > 0:
            unsafe_memcpy(dest=_I64P(unsafe_from_address=dst_at + 8 * _IntP(unsafe_from_address=starts_at)[split]),
                          src=_I64P(unsafe_from_address=_IntP(unsafe_from_address=sources_at)[split]), count=count)

    host_parallelize(gather, splits)
    _ = len(starts)  # read through their addresses by the workers above
    _ = len(sources)
    _ = len(counts)


def _split(slot: _SlotPtr, call: _CallPtr) raises:
    """`<splitter>.split(X, y, groups)` (bindings/msel_split_door.mojo `msel_split` :1207-1286), in its order: X's
    row count where the splitter reads X, the stratified splitters' 2-D refusal, y, groups, then the splitter (the
    repeated splitters' seed and fold count first, as `msel_repeated_split`), its folds by `msel_spec_sides`."""
    var kind = slot[].kind
    ref words = slot[].words
    var name = split_kind_name(kind)
    slot[].notices = List[Float64]()
    var x_used = not (kind == MSEL_SPEC_STRATIFIED_KFOLD or kind == MSEL_SPEC_STRATIFIED_SHUFFLE
                      or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD or kind == MSEL_SPEC_PREDEFINED)
    var n = 0
    if x_used:
        if not call[].x.given():
            raise Error(_X_MISSING)
        n = call[].x.rows
    var y = call[].y
    var y_used = msel_spec_stratified(kind)
    if (kind == MSEL_SPEC_STRATIFIED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD
            or kind == MSEL_SPEC_STRATIFIED_GROUP_KFOLD) and y.given() and y.cols > 1:
        _y_kind(y, name)
        _multi_output_refusal(y)
    if y_used:
        if not y.given():
            raise Error("The 'y' parameter should not be None.")
        _y_kind(y, name)
    var groups = MselGroupCodes()
    if msel_spec_grouped(kind):
        if not _groups_given(call):
            raise Error("The 'groups' parameter should not be None.")
        groups = _groups(call)
    if slot[].fresh:
        slot[].spec.seed = MselSeed(_entropy_seed(), False)  # the door's os.urandom(8), per split call
    if kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        msel_repeated_check(slot[].spec.seed)
        slot[].spec.k = _repeated_folds(words)
    var coded = MselTargetCodes()
    var codes = 0
    var classes = 0
    if y_used:
        if kind == MSEL_SPEC_STRATIFIED_SHUFFLE and y.cols > 1:
            coded = _joined_codes(y, name)
        else:
            if y.cols > 1:
                raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got a 2-D y of "
                            + String(y.cols) + " columns instead.")
            coded = _y_codes(y, y.rows)
        if not x_used:
            n = y.rows
        elif y.rows != n:
            raise Error("y has " + String(y.rows) + " labels for " + String(n) + " samples")
        codes = Int(coded.codes.unsafe_ptr())
        classes = coded.m
    if kind == MSEL_SPEC_PREDEFINED:
        n = len(slot[].spec.folds)
    var sides = msel_spec_sides(slot[].spec, n, codes, classes, groups)
    _ = len(coded.codes)  # the plans and fills read the codes through their address
    _ = len(groups.codes)
    for q in range(len(sides.least)):  # small-loop(one notice per splitter warning)
        member_notice_add(slot[].notices, MEMBER_NOTICE_SPLIT_LEAST, Float64(sides.least[q]), Float64(slot[].spec.k))
    _flatten(sides.train, slot[].train, slot[].train_ends)
    _flatten(sides.test, slot[].test, slot[].test_ends)


def _comb(n: Int, k_in: Int, name: String) raises -> Int:
    """n choose k in exact integers (0 outside [0, n]: the door's `_comb`), refused past 2**53 (the C value is a
    double)."""
    if k_in < 0 or k_in > n:
        return 0
    var k = min(k_in, n - k_in)
    var c = 1
    for i in range(1, k + 1):  # small-loop(k factors of one binomial)
        var f = n - k + i
        if c > (1 << 62) // f:
            raise Error("OverflowError: mojolearn core C API: " + name + ".get_n_splits is more than 2**53 splits, "
                        + "which the C value (a double) does not hold exactly")
        c = c * f // i
    if c > _EXACT:
        raise Error("OverflowError: mojolearn core C API: " + name + ".get_n_splits is more than 2**53 splits, which "
                    + "the C value (a double) does not hold exactly")
    return c


def _n_splits(slot: _SlotPtr, call: _CallPtr) raises -> Float64:
    """`<splitter>.get_n_splits(X, y, groups)` (bindings/msel_split_door.mojo `msel_n_splits` :1289-1322)."""
    var kind = slot[].kind
    ref words = slot[].words
    var name = split_kind_name(kind)
    if kind == MSEL_SPEC_LOO:
        if not call[].x.given():
            raise Error(_X_NONE)
        return Float64(call[].x.rows)
    if kind == MSEL_SPEC_LPO:
        if not call[].x.given():
            raise Error(_X_MISSING)
        return Float64(_comb(call[].x.rows, Int(words[SPLIT_W_K]), name))
    if kind == MSEL_SPEC_LOGO or kind == MSEL_SPEC_LPGO:
        if not _groups_given(call):
            raise Error("The 'groups' parameter should not be None.")
        var m = _groups(call).m()
        if kind == MSEL_SPEC_LOGO:
            return Float64(m)
        return Float64(_comb(m, Int(words[SPLIT_W_K]), name))
    if kind == MSEL_SPEC_PREDEFINED:
        return Float64(len(slot[].spec.wants))
    if kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        return Float64(_repeated_folds(words) * Int(words[SPLIT_W_REPEATS]))
    return words[SPLIT_W_K]  # the stored n_splits, as given (`sp.field("n_splits")`)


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
    var layout = _layout_of_words(call[].params, call[].param_count)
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
    var layout = _layout_of_words(call[].params, call[].param_count)
    slot[].choice_cols = layout.entries
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if slot[].kind == SPLIT_KIND_GRID and query == 0:
        slot[].dicts = List[Int64]()
        slot[].choices = List[Int64]()
        _candidate(layout, Int(_F64P(unsafe_from_address=call[].params)[0]), slot[].dicts, slot[].choices)
        return
    if query >= 0:
        member_unsupported(split_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)
    if slot[].kind == SPLIT_KIND_GRID:
        _expand(layout, slot[].dicts, slot[].choices)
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
        seed = _entropy_seed()
    else:
        var bits = _seed_bits(words)
        if bitcast[DType.int64](bits) < 0:
            raise Error(msel_seed_refusal())
        seed = bits
    var order = split_sampler_order(meta_route_entries().split, seed, total, n_iter)
    slot[].dicts = List[Int64](capacity=max(len(order), 1))
    slot[].choices = List[Int64](capacity=max(len(order) * layout.entries, 1))
    for k in range(len(order)):  # driver-loop: over the sampled candidates (one mixed-radix locate each)
        _candidate(layout, order[k], slot[].dicts, slot[].choices)


# ---------------------------------------------------------------- the entry


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block of the last call; the slot owns the words until this state's next call or free."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= SPLIT_BLOCK_COUNT:
            raise Error("member ABI: a SPLIT member has " + String(SPLIT_BLOCK_COUNT) + " blocks")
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
    elif block == MEMBER_BLOCK_NOTICES:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    else:
        raise Error("member ABI: a SPLIT member has no block " + String(block))
    call[].block = block
    call[].out_cols = SPLIT_BLOCK_COUNT


def _split_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        if call[].param_count < SPLIT_WORDS or not call[].params:
            raise Error("member ABI: a SPLIT member takes at least " + String(SPLIT_WORDS) + " words")
        var given = _F64P(unsafe_from_address=call[].params)
        var words = List[Float64](length=call[].param_count, fill=0.0)
        for i in range(call[].param_count):  # small-loop(the NEW words: 18 and a PredefinedSplit's folds)
            words[i] = given[i]
        var kind = Int(words[SPLIT_W_KIND])
        if not _known_kind(kind):
            raise Error("member ABI: unknown SPLIT member kind " + String(kind))
        var spec = MselSplitSpec()
        if split_is_splitter(kind):
            spec = split_spec_of_words(words, meta_route_entries().split)
        call[].state = _mint(words^, spec^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _lookup(call[].state, True)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: a SPLIT member's outputs are data-sized: call the method "
                    + "with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
    var kind = slot[].kind
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and split_is_splitter(kind):
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
            member_unsupported(split_kind_name(kind), operation)
        _split(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and _is_grid(kind):
        _grid_iter(slot, call)
    elif operation == MEMBER_OP_SCORE and split_is_splitter(kind):
        call[].value = _n_splits(slot, call)
    elif operation == MEMBER_OP_SCORE and _is_grid(kind):
        call[].value = _grid_len(slot, call)
    else:
        member_unsupported(split_kind_name(kind), operation)
    return 0


def split_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the SPLIT family (schema `MEMBER_ABI`)."""
    try:
        var word = _split_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
