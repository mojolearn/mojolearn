# SPDX-License-Identifier: Apache-2.0
"""THE MODEL-SELECTION TYPED FUNCTION ENTRY (lane P3-F8 FN-MSEL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences", row F8 of 7.1): the work the Python model_selection doors do between their UNPACK and the
split plans, moved into core, Python-free. The generic C function call (core/function_call.mojo) reaches it through
core/function_rows_f8.mojo; the Python doors keep their own sequence until the Python pass, which switches them to
this entry (ONE BODY: the plans, fills, encoders, digests and refusal words are the doors' and the SPLIT member's,
called here, never copied).

  MSEL_FN_DEFAULT_FOLDS (0)    default_folds: bindings/msel_split_door.mojo `msel_default_folds` :528-568 (the door's
                               refusals, `msel_discrete_codes` :442-463: a float y stratifies only when every value
                               is a whole number, the codes in sorted order, then `msel_plan_default_folds` and the
                               fill, fold-order sabotage control included).
  MSEL_FN_TRAIN_TEST_SPLIT (1) train_test_split over X and y: bindings/msel_split_door.mojo `msel_train_test_split`
                               :1459-1536 (the sizes by `msel_shuffle_sizes_run` with the default test size 0.25, the
                               shuffle=False refusal, ONE ShuffleSplit / StratifiedShuffleSplit draw through
                               `msel_spec_sides`: the same plan, seed stream and draw order as the door, so the same
                               rows for the same random_state; the rows gathered across the host's workers).
  MSEL_FN_CHECK_CV (2)         check_cv: bindings/msel_split_door.mojo `msel_check_cv` :1388-1426: a splitter handle
                               is answered as it is; an int (None: 5) makes a KFold, or a StratifiedKFold when the
                               caller is a classifier and y is discrete, as a SPLIT state BY NAME (its construct-stage
                               refusals are KFold's), random_state passed only when shuffle is true. The RESULT word
                               is the state handle (family 57; the caller frees it with mojolearn_member_free).
  MSEL_FN_GET_SCORER (3)       get_scorer: bindings/msel_common_door.mojo `msel_get_scorer` :892-903: None is 0; a
                               make_scorer spec handle is answered as it is; a name makes a make_scorer SPEC state of
                               the table's row (core/msel_scorer_spec.mojo). The RESULT word is the handle.
  MSEL_FN_SCORER_NAMES (4)     get_scorer_names: the table's names sorted, as TEXT (each followed by a NUL).
  MSEL_FN_SPLIT_DESCRIPTOR (5) split_descriptor: bindings/msel_cv_door.mojo `msel_split_descriptor` :1026-1080 (its
                               refusals, `_order_digest` :999-1023, `_folds_digest` :981-996 = core/msel_fold_digest.mojo,
                               the canonical JSON of bindings/msel_json_unpack.mojo `_text` and its sha256), the folds
                               of `msel_fold_source`: the default folds (op 0's body) for cv None / int, a splitter
                               handle's split (core/split_member.mojo `split_spec_of_handle` + `msel_spec_sides`).

THE REQUEST (all words borrowed until return; the generic call keeps the buffers). addresses (MSEL_FN_ADDRESSES),
ints (MSEL_FN_INTS: Int64 words), floats (MSEL_FN_FLOATS: binary64 words), per operation:
  0 default_folds      a: 0 y, 1 train, 2 train_ends, 3 test, 4 test_ends (Int64 outputs), 5 counts (4 Int64: the
                       train count, the splits, the test count, the splits)
                       q: 0 n, 1 y's MEMBER dtype, 2 n_splits, 3 classifier, 6 7 8 9 the four outputs' capacities
  1 train_test_split   a: 0 X, 1 y (0: none), 2 stratify (0: none), 3 X_train, 4 X_test, 5 y_train, 6 y_test (float64
                       outputs, row-major), 7 counts (4 Int64: the rows of the four outputs)
                       q: 0 n, 1 X's columns, 2 random_state's int64, 3 shuffle, 4 X's dtype, 5 y's dtype, 6 stratify's
                       dtype, 7 y's columns, 8 9 10 11 the four outputs' capacities
                       f: 0 test_size kind (MSEL_SIZE_*), 1 its value, 2 train_size kind, 3 its value, 4 1: random_state
                       is None, 5 1: random_state is not None or an int (refused at the first draw)
  2 check_cv           a: 0 y (0: none); q: 0 n, 1 y's dtype, 2 cv (0: None; an int; a state handle, >= 2**32),
                       3 classifier, 4 shuffle, 5 random_state's int64; f: 4 random_state None, 5 random_state bad
  3 get_scorer         a: 0 the scoring name's UTF-8 bytes (0: not a name); q: 0 the scoring handle (0: not a handle),
                       1 the name's byte count
  4 get_scorer_names   a: 0 names (TEXT bytes out), 1 counts (1 Int64: the byte count); q: 0 the names' capacity
  5 split_descriptor   a: 0 X, 1 y, 2 groups (0: none), 3 schema, 4 X_sha256, 5 y_sha256, 6 groups_sha256,
                       7 fold_assignment_sha256, 8 sha256 (TEXT out), 9 fold_sizes (Int64 out: n_train, n_test per
                       fold), 10 n_rows, 11 n_features (one Int64 each), 12 counts (7 Int64: the six texts' byte counts,
                       then fold_sizes' element count)
                       q: 0 n, 1 X's columns, 2 X's dtype, 3 y's dtype, 4 groups' dtype, 5 the estimator handle (0:
                       None), 6 cv (as check_cv's), 7 fold_sizes' capacity
THE RESULT WORD: check_cv / get_scorer the state handle; split_descriptor n_folds; 0 otherwise.

CARE: once per call: the door's label encode (parallel), one plan and its fill (the split route's), the gathers and
digests over the rows split across the host's workers; nothing per element in a serial loop but the folds' flatten
(one memcpy per split) and the digests (sha256 is serial by nature: one stream). State: none here (check_cv /
get_scorer mint their states in the C state table, as a construction by name does).
"""
from std.memory import bitcast, unsafe_memcpy
from std.math import floor, isfinite
from std.ffi import external_call
from std.os import getenv
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MemberCall, member_call, MEMBER_OP_FREE
from core.member_families import MEMBER_FAMILY_SPLIT
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_ESTIMATOR_CLASSIFIER,
)
from core.member_schema_text import schema_float_repr
from core.member_host_door import member_host_new_named
from core.member_state_table import member_state_find, member_state_mint
from core.member_route_rows_meta import meta_route_entries
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.label_encode import host_unique_inverse, LABEL_KIND_F64
from core.sha256 import Sha256, sha256_hex_text
from core.msel_fold_digest import msel_fold_digest_hex
from core.msel_split_plan_run import (
    MselSeed, MselSplitRoute, MselSplitPlan, MselCodes, MselSizeWord, msel_size_none, msel_split_fill,
    msel_plan_default_folds, msel_shuffle_sizes_run, MSEL_SIZE_NONE, MSEL_SIZE_INT, MSEL_SIZE_REAL, MSEL_SIZE_BAD,
)
from core.msel_split_spec_run import (
    MselSplitSpec, MselGroupCodes, MselTargetCodes, msel_spec_sides, msel_target_codes_run, msel_spec_stratified,
    msel_spec_grouped, MSEL_SPEC_SHUFFLE, MSEL_SPEC_STRATIFIED_SHUFFLE, MSEL_GIVEN_F64, MSEL_GIVEN_I32, MSEL_GIVEN_I64,
)
from core.split_member import split_spec_of_handle, split_is_splitter, SPLIT_W_KIND
from core.msel_scorer_spec import (
    msel_scorer_spec_of_handle, msel_named_scorer, msel_scorer_spec_values, msel_scorer_names,
)

comptime MSEL_FN_ABI = "mojolearn.msel.functions.v1"
comptime MSEL_FN_DEFAULT_FOLDS = 0
comptime MSEL_FN_TRAIN_TEST_SPLIT = 1
comptime MSEL_FN_CHECK_CV = 2
comptime MSEL_FN_GET_SCORER = 3
comptime MSEL_FN_SCORER_NAMES = 4
comptime MSEL_FN_SPLIT_DESCRIPTOR = 5
comptime MSEL_FN_OPERATION_COUNT = 6
comptime MSEL_FN_ADDRESSES = 13
comptime MSEL_FN_INTS = 12
comptime MSEL_FN_FLOATS = 6
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime MSEL_FN_OPERATIONS = "0 default_folds -;1 train_test_split -;2 check_cv -;3 get_scorer -;4 get_scorer_names -;5 split_descriptor -"
#: A cv word at or above this is a state handle ((generation << 32) | (slot + 1), core/member_state_table.mojo:11);
#: an int cv is below 2**31 (core/schema/functions/model_selection.json refuses a larger one in words).
comptime MSEL_FN_HANDLE_FLOOR = 4294967296
#: The descriptor's schema (bindings/mojolearn/model_selection.py:119 `_SPLIT_DESCRIPTOR_SCHEMA`).
comptime MSEL_FN_SPLIT_SCHEMA = "mojolearn.split_descriptor.v1"

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


# ---------------------------------------------------------------- small readers


@always_inline
def _item(dtype: Int) -> Int:
    return 4 if dtype == MEMBER_F32 or dtype == MEMBER_I32 else 8


@always_inline
def _at(address: Int, dtype: Int, i: Int) -> Float64:
    """Element i of a vector of MEMBER dtype `dtype` as a float64 (exact for float32, int32, |int64| <= 2**53)."""
    if dtype == MEMBER_F64:
        return _F64P(unsafe_from_address=address)[i]
    if dtype == MEMBER_I32:
        return Float64(_I32P(unsafe_from_address=address)[i])
    if dtype == MEMBER_I64:
        return Float64(_I64P(unsafe_from_address=address)[i])
    return Float64(_F32P(unsafe_from_address=address)[i])


def _typestr(dtype: Int) -> String:
    """NumPy's dtype string of a MEMBER dtype (`arr.dtype` of the door's materialized array: '<f4' ...)."""
    if dtype == MEMBER_F64:
        return "<f8"
    if dtype == MEMBER_I32:
        return "<i4"
    if dtype == MEMBER_I64:
        return "<i8"
    return "<f4"


def _entropy_seed() raises -> UInt64:
    """Eight bytes of OS entropy, little-endian (the door's `int.from_bytes(os.urandom(8), 'little')`,
    bindings/msel_split_door.mojo:430-432; the same body as core/split_member.mojo `_entropy_seed`)."""
    var raw = List[UInt8](length=8, fill=0)
    var status = external_call["getentropy", Int32](raw.unsafe_ptr(), Int(8))
    if status != 0:
        raise Error("RuntimeError: OS entropy must return eight bytes")
    var seed = UInt64(0)
    for i in range(8):  # small-loop(one seed word from native entropy)
        seed |= UInt64(raw[i]) << UInt64(8 * i)
    return seed


def _sabotage() -> Bool:
    """The door's dormant fold-order control (bindings/msel_split_door.mojo `msel_sabotage`): both variables set."""
    return getenv("MOJOLEARN_FOLD_ORDER_SABOTAGE", "") == "1" and getenv("MOJOLEARN_HOST_ALLOW_SABOTAGE", "") == "1"


def _all_whole(address: Int, dtype: Int, n: Int) -> Bool:
    """Every value of a float vector is finite and a whole number (the door's integral reduction,
    `msel_discrete_codes` :454-461), split across the host's workers. Integer dtypes: True."""
    if dtype != MEMBER_F32 and dtype != MEMBER_F64:
        return True
    if n <= 0:
        return True
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var flags = List[Int](length=max(tasks, 1), fill=1)
    var flags_at = Int(flags.unsafe_ptr())

    def scan(t: Int) {imm address, imm dtype, imm n, imm chunk, imm flags_at}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var ok = 1
        for i in range(lo, hi):
            var v = _at(address, dtype, i)
            if not isfinite(v) or v != floor(v):
                ok = 0
                break
        _IntP(unsafe_from_address=flags_at)[t] = ok

    host_parallelize(scan, max(tasks, 1))
    var whole = True
    for t in range(len(flags)):  # small-loop(one flag per worker task)
        whole = whole and flags[t] != 0
    return whole


def _codes(address: Int, dtype: Int, n: Int) raises -> MselTargetCodes:
    """n labels as sorted-order int32 codes (np.unique's inverse, the door's encoder order): core/msel_split_spec_run.mojo
    `msel_target_codes_run`, the widen and the encoder across the host's workers."""
    if dtype == MEMBER_F32:
        return msel_target_codes_run(address, n, 0, 0)
    var given = MSEL_GIVEN_F64 if dtype == MEMBER_F64 else (MSEL_GIVEN_I32 if dtype == MEMBER_I32 else MSEL_GIVEN_I64)
    return msel_target_codes_run(0, n, address, given)


def _group_codes(address: Int, dtype: Int, n: Int) raises -> MselGroupCodes:
    """n group ids as sorted-order int32 codes (the SPLIT member's reading of groups, core/split_member.mojo
    `_value_codes`: widened to float64, np.unique's order, -0.0 and +0.0 one value), across the host's workers."""
    var out = MselGroupCodes()
    out.given = True
    out.n = n
    if n <= 0:
        return out^
    var wide = List[Float64](length=n, fill=0.0)
    var wide_at = Int(wide.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def widen(t: Int) {imm address, imm dtype, imm n, imm chunk, imm wide_at}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):
            _F64P(unsafe_from_address=wide_at)[i] = _at(address, dtype, i)

    host_parallelize(widen, max(tasks, 1))
    out.codes = List[Int32](length=n, fill=Int32(0))
    var classes = List[UInt64](length=n, fill=UInt64(0))
    var m = host_unique_inverse(_U64P(unsafe_from_address=wide_at), n, LABEL_KIND_F64,
                                _U64P(unsafe_from_address=Int(classes.unsafe_ptr())),
                                _I32P(unsafe_from_address=Int(out.codes.unsafe_ptr())))
    _ = len(wide)  # read through its address above
    if m < 0:
        raise Error("ValueError: Input groups contains NaN.")
    out.values = List[Int](capacity=m)
    for c in range(m):  # small-loop(the distinct ids, for the refusal words)
        out.values.append(Int(bitcast[DType.float64](classes[c])))
    _ = len(classes)
    return out^


# ---------------------------------------------------------------- the folds


struct _Folds(Movable):
    """Every split's train and test rows, in split order."""
    var train: List[List[Int64]]
    var test: List[List[Int64]]

    def __init__(out self):
        self.train = List[List[Int64]]()
        self.test = List[List[Int64]]()


def _fill(route: MselSplitRoute, var plan: MselSplitPlan, mut folds: _Folds) raises:
    """One plan's splits into `folds` by the door's fill (core/msel_split_spec_run.mojo `_take`'s steps)."""
    var first = len(folds.test)
    for s in range(plan.splits()):  # driver-loop: over the plan's splits (one pair of sides each)
        folds.train.append(List[Int64](length=max(plan.train_sizes[s], 1), fill=Int64(0)))
        folds.test.append(List[Int64](length=max(plan.test_sizes[s], 1), fill=Int64(0)))
    for s in range(plan.splits()):  # driver-loop: over the plan's splits (their final addresses)
        plan.train_dst.append(Int(folds.train[first + s].unsafe_ptr()))
        plan.test_dst.append(Int(folds.test[first + s].unsafe_ptr()))
    msel_split_fill(route, plan)
    for s in range(plan.splits()):  # driver-loop: over the plan's splits (their exact lengths)
        folds.train[first + s].resize(plan.train_sizes[s], Int64(0))
        folds.test[first + s].resize(plan.test_sizes[s], Int64(0))


def _default_folds(route: MselSplitRoute, n: Int, k: Int, y: Int, dtype: Int, classifier: Bool) raises -> _Folds:
    """`msel_default_folds` RUN: stratified by y's sorted codes when the caller is a classifier and y is discrete,
    else contiguous blocks; the door's plan and fill (bindings/msel_split_door.mojo:542-568)."""
    var coded = False
    var held = MselTargetCodes()
    var codes = MselCodes(0, 0, 0)
    if classifier and _all_whole(y, dtype, n):
        held = _codes(y, dtype, n)
        codes = MselCodes(Int(held.codes.unsafe_ptr()), n, held.m)
        coded = True
    var folds = _Folds()
    _fill(route, msel_plan_default_folds(route, n, k, codes, coded, _sabotage()), folds)
    _ = len(held.codes)  # the plan and its fill read the codes through their address
    return folds^


def _flat(sides: List[List[Int64]], dst: Int, capacity: Int, ends: Int, ends_capacity: Int) raises -> Int:
    """Every split's rows end to end into `dst` and each split's end into `ends` (the layout of
    mojolearn_estimator_folds, as core/split_member.mojo `_flatten`): one memcpy per split, the splits across the host's
    workers. Returns the row count."""
    var splits = len(sides)
    if splits > ends_capacity:
        raise Error("RuntimeError: model-selection function entry: " + String(splits) + " splits, room for "
            + String(ends_capacity))
    var starts = List[Int](length=max(splits, 1), fill=0)
    var sources = List[Int](length=max(splits, 1), fill=0)
    var counts = List[Int](length=max(splits, 1), fill=0)
    var total = 0
    for s in range(splits):  # driver-loop: over the splits (their offsets)
        starts[s] = total
        counts[s] = len(sides[s])
        sources[s] = Int(sides[s].unsafe_ptr())
        total += counts[s]
        _I64P(unsafe_from_address=ends)[s] = Int64(total)
    if total > capacity:
        raise Error("RuntimeError: model-selection function entry: " + String(total) + " rows, room for "
            + String(capacity))
    var starts_at = Int(starts.unsafe_ptr())
    var sources_at = Int(sources.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())

    def gather(split: Int) {imm dst, imm starts_at, imm sources_at, imm counts_at}:
        var count = _IntP(unsafe_from_address=counts_at)[split]
        if count > 0:
            unsafe_memcpy(dest=_I64P(unsafe_from_address=dst + 8 * _IntP(unsafe_from_address=starts_at)[split]),
                          src=_I64P(unsafe_from_address=_IntP(unsafe_from_address=sources_at)[split]), count=count)

    host_parallelize(gather, splits)
    _ = len(starts)  # read through their addresses by the workers above
    _ = len(sources)
    _ = len(counts)
    return total


# ---------------------------------------------------------------- 0 default_folds


def _default_folds_op(a: _IntP, q: _IntP) raises:
    """`default_folds(y, n_splits, classifier=...)`: n_splits (an int of at least 2: the schema's words) is checked
    against the rows here, as the door does after reading y (:535-536)."""
    var n = q[0]
    var k = q[2]
    if k > n:
        raise Error("cv cannot exceed the number of samples")
    var folds = _default_folds(meta_route_entries().split, n, k, a[0], q[1], q[3] != 0)
    var counts = _I64P(unsafe_from_address=a[5])
    counts[0] = Int64(_flat(folds.train, a[1], q[6], a[2], q[7]))
    counts[1] = Int64(len(folds.train))
    counts[2] = Int64(_flat(folds.test, a[3], q[8], a[4], q[9]))
    counts[3] = Int64(len(folds.test))


# ---------------------------------------------------------------- 1 train_test_split


def _size(kind: Float64, value: Float64) -> MselSizeWord:
    """One size from its kind and value words (the door's `msel_size_word`; core/split_member.mojo `_size_word`)."""
    var k = Int(kind)
    if k == MSEL_SIZE_INT:
        return MselSizeWord(MSEL_SIZE_INT, Int(value), 0.0, 64, String(Int(value)))
    if k == MSEL_SIZE_REAL:
        return MselSizeWord(MSEL_SIZE_REAL, 0, value, 64, schema_float_repr(value))
    if k == MSEL_SIZE_NONE:
        return msel_size_none()
    return MselSizeWord(MSEL_SIZE_BAD, 0, 0.0, 64, String(""))


def _seed(q: _IntP, f: _F64P, slot: Int) raises -> MselSeed:
    """`msel_seed(random_state, True)` (bindings/msel_split_door.mojo:421-436): None draws eight bytes of OS entropy;
    a bool, a float, a str or a negative int is carried as bad and refused at the first draw."""
    if f[5] != 0.0:
        return MselSeed(0, True)
    if f[4] != 0.0:
        return MselSeed(_entropy_seed(), False)
    var bits = q[slot]
    if bits < 0:
        return MselSeed(0, True)
    return MselSeed(UInt64(bits), False)


def _gather(src: Int, dtype: Int, cols: Int, rows: List[Int64], dst: Int, capacity: Int) raises:
    """dst[r, :] = src[rows[r], :] as float64, row-major, the rows split across the host's workers."""
    var m = len(rows)
    var width = max(cols, 1)
    if m * width > capacity:
        raise Error("RuntimeError: model-selection function entry: " + String(m * width) + " values, room for "
            + String(capacity))
    if m == 0:
        return
    var rows_at = Int(rows.unsafe_ptr())
    var tasks = host_predict_task_count_work(m, m * width)
    var chunk = host_predict_chunk(m, tasks)

    def take(t: Int) {imm src, imm dtype, imm width, imm rows_at, imm dst, imm chunk, imm m}:
        var lo = t * chunk
        var hi = min(lo + chunk, m)
        for r in range(lo, hi):
            var row = Int(_I64P(unsafe_from_address=rows_at)[r])
            for j in range(width):
                _F64P(unsafe_from_address=dst)[r * width + j] = _at(src, dtype, row * width + j)

    host_parallelize(take, max(tasks, 1))
    _ = len(rows)  # read through its address by the workers above


def _range_rows(start: Int, stop: Int) -> List[Int64]:
    var rows = List[Int64](capacity=max(stop - start, 1))
    for i in range(start, stop):  # small-loop(the unshuffled rows: an index list, once per call)
        rows.append(Int64(i))
    return rows^


def _train_test_split_op(a: _IntP, q: _IntP, f: _F64P) raises:
    """`train_test_split(X, y, ...)` (module note): the door's order: the sizes (default test 0.25), the shuffle=False
    refusal of stratify, then one shuffle split (or the leading rows), then the gathers."""
    var n = q[0]
    var test = _size(f[0], f[1])
    var train = _size(f[2], f[3])
    if test.kind == MSEL_SIZE_NONE and train.kind == MSEL_SIZE_NONE:
        test = MselSizeWord(MSEL_SIZE_REAL, 0, 0.25, 64, String("0.25"))  # `msel_sizes_of(..., 0.25)` :1484
    var over = False
    var over_text = String("")
    if test.kind == MSEL_SIZE_REAL and train.kind == MSEL_SIZE_REAL:
        var total = train.real + test.real
        over = total > 1.0
        over_text = schema_float_repr(total)
    var sizes = msel_shuffle_sizes_run(n, test, train, over, over_text)
    var n_train = sizes[0]
    var n_test = sizes[1]
    var train_rows = List[Int64]()
    var test_rows = List[Int64]()
    if q[3] == 0:
        if a[2] != 0:
            raise Error("Stratified train/test split is not implemented for shuffle=False")
        train_rows = _range_rows(0, n_train)
        test_rows = _range_rows(n_train, n_train + n_test)
    else:
        var spec = MselSplitSpec()
        spec.kind = MSEL_SPEC_STRATIFIED_SHUFFLE if a[2] != 0 else MSEL_SPEC_SHUFFLE
        spec.k = 1
        spec.test = MselSizeWord(MSEL_SIZE_INT, n_test, 0.0, 64, String(n_test))
        spec.train = MselSizeWord(MSEL_SIZE_INT, n_train, 0.0, 64, String(n_train))
        spec.seed = _seed(q, f, 2)
        spec.route = meta_route_entries().split
        var held = MselTargetCodes()
        var codes = 0
        var classes = 0
        if a[2] != 0:
            held = _codes(a[2], q[6], n)
            codes = Int(held.codes.unsafe_ptr())
            classes = held.m
        var sides = msel_spec_sides(spec, n, codes, classes, MselGroupCodes())
        _ = len(held.codes)  # the plan and its fill read the codes through their address
        train_rows = sides.train[0].copy()
        test_rows = sides.test[0].copy()
    var counts = _I64P(unsafe_from_address=a[7])
    _gather(a[0], q[4], q[1], train_rows, a[3], q[8])
    _gather(a[0], q[4], q[1], test_rows, a[4], q[9])
    counts[0] = Int64(len(train_rows))
    counts[1] = Int64(len(test_rows))
    counts[2] = 0
    counts[3] = 0
    if a[1] != 0:
        _gather(a[1], q[5], q[7], train_rows, a[5], q[10])
        _gather(a[1], q[5], q[7], test_rows, a[6], q[11])
        counts[2] = Int64(len(train_rows))
        counts[3] = Int64(len(test_rows))


# ---------------------------------------------------------------- states made by name


def _mint_named(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """A state of schema estimator `name` from named values, minted into the C state table: the steps of the C
    library's construction by name (capi/mojolearn_core_capi.mojo `_new_named`: core/member_host_door.mojo
    `member_host_new_named`, then `member_state_mint`; a full table frees the NEW state). Once per call."""
    var index = schema_find(name)
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named '" + name + "' in this library's schema")
    var made = member_host_new_named(index, keys, values)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    try:
        return member_state_mint(made.plan.copy(), made.state, record^)
    except error:
        var free = MemberCall(made.plan.route, made.state)
        try:
            _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
        except:
            pass
        raise error^


def _splitter_handle(handle: Int) raises -> Int:
    """A cv given as a state handle: one of this library's splitters, answered as it is (`msel_check_cv` :1421-1423
    returns a splitter unchanged); anything else refused in the door's words (:1424-1425)."""
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_SPLIT or len(entry[].record.words) == 0 or not split_is_splitter(
            Int(entry[].record.words[SPLIT_W_KIND])):
        raise Error("TypeError: cv must be an integer, native splitter, or list/tuple of index pairs; Python protocols "
            + "cannot execute")
    return handle


def _check_cv_op(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`check_cv(cv, y, classifier=..., shuffle=..., random_state=...)` (module note)."""
    var cv = q[2]
    if cv >= MSEL_FN_HANDLE_FLOOR:
        return _splitter_handle(cv)
    var k = 5 if cv == 0 else cv
    var stratify = False
    if q[3] != 0 and a[0] != 0:
        # `msel_native_discrete`: integer labels, or float labels that are all whole numbers (strings have no C form)
        stratify = _all_whole(a[0], q[1], q[0])
    var keys = List[String]()
    var values = List[SchemaValue]()
    keys.append(String("n_splits"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(k), String("")))
    var shuffle = q[4] != 0
    keys.append(String("shuffle"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if shuffle else 0.0, String("")))
    if shuffle and f[4] == 0.0:
        # `rs = random_state if shuffle else None` (:1416): a value the seed reader refuses is carried as text, which
        # KFold's schema marks bad and refuses at the first draw in the same words
        keys.append(String("random_state"))
        if f[5] != 0.0:
            values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("")))
        else:
            values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(q[5]), String("")))
    return _mint_named(String("StratifiedKFold") if stratify else String("KFold"), keys, values)


# ---------------------------------------------------------------- 3, 4 the scorers


def _get_scorer_op(a: _IntP, q: _IntP) raises -> Int:
    """`get_scorer(scoring)` (module note)."""
    if q[0] != 0:
        _ = msel_scorer_spec_of_handle(q[0])  # a state that is no scorer: the door's words
        return q[0]
    if a[0] == 0:
        return 0  # None: the estimator's own score
    # the caller's name, lent by the generic call (its `texts` row: address and byte count), copied once
    var src = _U8P(unsafe_from_address=a[0])
    var bytes = List[UInt8](capacity=max(q[1], 1))
    for i in range(q[1]):  # small-loop(the bytes of one scorer name)
        bytes.append(src[i])
    var name = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    var spec = msel_named_scorer(name)
    var keys = List[String]()
    var values = List[SchemaValue]()
    msel_scorer_spec_values(spec, keys, values)
    return _mint_named(String("make_scorer"), keys, values)


def _put_text(dst: Int, capacity: Int, at: Int, text: String) raises -> Int:
    """`text`'s UTF-8 bytes and a NUL at byte `at` of a TEXT output (the ABI's TEXT form); the next byte index."""
    var bytes = text.as_bytes()
    var size = len(bytes)
    if at + size + 1 > capacity:
        raise Error("RuntimeError: model-selection function entry: a text output of " + String(at + size + 1)
            + " bytes, room for " + String(capacity))
    var out = _U8P(unsafe_from_address=dst)
    for i in range(size):  # small-loop(one name's bytes)
        out[at + i] = bytes[i]
    out[at + size] = 0
    return at + size + 1


def _scorer_names_run(a: _IntP, q: _IntP) raises:
    """`get_scorer_names()`: the sorted names, each followed by a NUL, and their byte count."""
    var names = msel_scorer_names()
    var at = 0
    for i in range(len(names)):  # small-loop(the scorer names, once per call)
        at = _put_text(a[0], q[0], at, names[i])
    _I64P(unsafe_from_address=a[1])[0] = Int64(at)


# ---------------------------------------------------------------- 5 split_descriptor


def _le8(mut hasher: Sha256, count: Int):
    """The 8-byte little-endian length prefix of a descriptor chunk (`len(chunk).to_bytes(8, "little")`)."""
    var prefix = List[UInt8](length=8, fill=0)
    for k in range(8):  # small-loop(eight length bytes)
        prefix[k] = UInt8((count >> (8 * k)) & 0xFF)
    hasher.update_list(prefix)


def _chunk(mut hasher: Sha256, text: String):
    _le8(hasher, text.byte_length())
    hasher.update_text(text)


def _order_digest(address: Int, dtype: Int, rows: Int, cols: Int, matrix: Bool) -> String:
    """`_order_digest` of an array (bindings/msel_cv_door.mojo:999-1023): the chunks "array", its dtype string and the
    canonical JSON of its shape, each after its 8-byte length, then its C-order bytes after theirs."""
    var hasher = Sha256()
    _chunk(hasher, String("array"))
    _chunk(hasher, _typestr(dtype))
    var shape = "[" + String(rows) + "]"
    if matrix:
        shape = "[" + String(rows) + "," + String(cols) + "]"
    _chunk(hasher, shape)
    var nbytes = rows * (cols if matrix else 1) * _item(dtype)
    _le8(hasher, nbytes)
    if nbytes > 0:
        hasher.update(address, nbytes)
    return hasher.hexdigest()


def _json_text(text: String) -> String:
    """A JSON string of ASCII text without escapes (the descriptor's keys and hex digests)."""
    return "\"" + text + "\""


def _descriptor_folds(a: _IntP, q: _IntP) raises -> _Folds:
    """`msel_fold_source(cv, estimator, X, y, groups)` (bindings/msel_cv_door.mojo): cv None / int: the default
    folds (a classifier's stratified); a splitter handle: its split over X's rows, y and groups."""
    var n = q[0]
    var cv = q[6]
    var route = meta_route_entries().split
    if cv < MSEL_FN_HANDLE_FLOOR:
        var k = 5 if cv == 0 else cv
        if k < 2:
            raise Error("cv must specify at least two folds")
        if k > n:
            raise Error("cv cannot exceed the number of samples")
        var classifier = False
        if q[5] != 0:
            classifier = member_state_find(q[5])[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER
        return _default_folds(route, n, k, a[1], q[3], classifier)
    var spec = split_spec_of_handle(cv)
    var held = MselTargetCodes()
    var codes = 0
    var classes = 0
    if msel_spec_stratified(spec.kind):
        held = _codes(a[1], q[3], n)
        codes = Int(held.codes.unsafe_ptr())
        classes = held.m
    var groups = MselGroupCodes()
    if a[2] != 0:
        groups = _group_codes(a[2], q[4], n)
    elif msel_spec_grouped(spec.kind):
        raise Error("The 'groups' parameter should not be None.")
    var sides = msel_spec_sides(spec, n, codes, classes, groups)
    _ = len(held.codes)  # the plans and fills read the codes through their address
    _ = len(groups.codes)
    var folds = _Folds()
    for s in range(sides.splits()):  # driver-loop: over the splits (moved, not copied)
        var train = List[Int64]()
        var test = List[Int64]()
        swap(train, sides.train[s])
        swap(test, sides.test[s])
        folds.train.append(train^)
        folds.test.append(test^)
    return folds^


def _split_descriptor_op(a: _IntP, q: _IntP) raises -> Int:
    """`split_descriptor(X, y, estimator=..., cv=..., groups=...)` (module note), in the door's order: the estimator
    rule, X's shape (the schema), y's rows (the schema's words), the folds, then the digests and the descriptor."""
    var n = q[0]
    var d = q[1]
    if q[6] < MSEL_FN_HANDLE_FLOOR and q[5] == 0:
        raise Error("split_descriptor: the default folds are stratified for a classifier and plain KFold otherwise, so "
            + "estimator is required when cv is None or an integer (pass the estimator cross_val_score was given)")
    var folds = _descriptor_folds(a, q)
    if len(folds.test) == 0:
        raise Error("cv must produce at least one fold")
    var counts = _I64P(unsafe_from_address=a[12])
    # the fold sizes (n_train, n_test per fold) and the folds' digest
    var sizes = _I64P(unsafe_from_address=a[9])
    if 2 * len(folds.test) > q[7]:
        raise Error("NotImplementedError: mojolearn core C API: split_descriptor describes at most n_rows folds through "
            + "the C library (fold_sizes is sized 2 * n_rows); this cv makes " + String(len(folds.test)))
    var train_at = List[Int]()
    var train_n = List[Int]()
    var test_at = List[Int]()
    var test_n = List[Int]()
    var sizes_json = String("[")
    for s in range(len(folds.test)):  # driver-loop: over the folds (their sizes and addresses)
        sizes[2 * s] = Int64(len(folds.train[s]))
        sizes[2 * s + 1] = Int64(len(folds.test[s]))
        train_at.append(Int(folds.train[s].unsafe_ptr()))
        train_n.append(len(folds.train[s]))
        test_at.append(Int(folds.test[s].unsafe_ptr()))
        test_n.append(len(folds.test[s]))
        sizes_json += ("," if s > 0 else "") + "[" + String(len(folds.train[s])) + "," + String(len(folds.test[s])) + "]"
    sizes_json += "]"
    var fold_hex = msel_fold_digest_hex(train_at, train_n, test_at, test_n)
    _ = len(folds.train)  # the digest read the index buffers through their addresses
    _ = len(folds.test)
    var x_hex = _order_digest(a[0], q[2], n, d, True)
    var y_hex = _order_digest(a[1], q[3], n, 0, False)
    var groups_hex = String("")
    var groups_json = String("null")
    if a[2] != 0:
        groups_hex = _order_digest(a[2], q[4], n, 0, False)
        groups_json = _json_text(groups_hex)
    # the descriptor's canonical JSON (sorted keys, no spaces: bindings/msel_json_unpack.mojo `_text`) and its sha256
    var canonical = ("{" + _json_text("X_sha256") + ":" + _json_text(x_hex)
        + "," + _json_text("fold_assignment_sha256") + ":" + _json_text(fold_hex)
        + "," + _json_text("fold_sizes") + ":" + sizes_json
        + "," + _json_text("groups_sha256") + ":" + groups_json
        + "," + _json_text("n_features") + ":" + String(d)
        + "," + _json_text("n_folds") + ":" + String(len(folds.test))
        + "," + _json_text("n_rows") + ":" + String(n)
        + "," + _json_text("schema") + ":" + _json_text(MSEL_FN_SPLIT_SCHEMA)
        + "," + _json_text("y_sha256") + ":" + _json_text(y_hex) + "}")
    var digest = sha256_hex_text(canonical)
    counts[0] = Int64(_put_text(a[3], 65, 0, MSEL_FN_SPLIT_SCHEMA))
    counts[1] = Int64(_put_text(a[4], 65, 0, x_hex))
    counts[2] = Int64(_put_text(a[5], 65, 0, y_hex))
    counts[3] = Int64(_put_text(a[6], 65, 0, groups_hex)) if a[2] != 0 else Int64(0)
    counts[4] = Int64(_put_text(a[7], 65, 0, fold_hex))
    counts[5] = Int64(_put_text(a[8], 65, 0, digest))
    counts[6] = Int64(2 * len(folds.test))
    _I64P(unsafe_from_address=a[10])[0] = Int64(n)
    _I64P(unsafe_from_address=a[11])[0] = Int64(d)
    return len(folds.test)


# ---------------------------------------------------------------- the entry


def msel_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != MSEL_FN_ADDRESSES or np != MSEL_FN_INTS or nf != MSEL_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: model-selection function entry: the request layout differs")
        if operation < 0 or operation >= MSEL_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown model-selection function " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var word = 0
        if operation == MSEL_FN_DEFAULT_FOLDS:
            _default_folds_op(a, q)
        elif operation == MSEL_FN_TRAIN_TEST_SPLIT:
            _train_test_split_op(a, q, f)
        elif operation == MSEL_FN_CHECK_CV:
            word = _check_cv_op(a, q, f)
        elif operation == MSEL_FN_GET_SCORER:
            word = _get_scorer_op(a, q)
        elif operation == MSEL_FN_SCORER_NAMES:
            _scorer_names_run(a, q)
        else:
            word = _split_descriptor_op(a, q)
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
