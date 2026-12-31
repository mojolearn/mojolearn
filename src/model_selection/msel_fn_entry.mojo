# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL-SELECTION TYPED FUNCTION ENTRY (lane P3-F8 FN-MSEL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences", row F8 of 7.1): the work the Python model_selection doors do between their UNPACK and the
split plans, moved into core, Python-free. The generic C function call (core/function_call.mojo) reaches it through
core/function_rows_f8.mojo; the Python doors keep their own sequence until the Python pass, which switches them to
this entry (ONE BODY: the plans, fills, encoders, digests and refusal words are the doors' and the SPLIT member's,
called here, never copied).

  MSEL_FN_DEFAULT_FOLDS (0)    default_folds: bindings/msel_split_door.mojo `msel_default_folds` :528-568 (the door's
                               refusals, `msel_discrete_codes` :442-463: a float y stratifies only when every value
                               is a whole number, the codes in sorted order, then `msel_plan_default_folds` and the
                               fill).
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
  MSEL_FN_SCORER_CALL (6)      scorer_call (lane verify-in-core U3): `scorer(estimator, X, y, sample_weight=None)` of
                               the old `_Scorer.__call__` (git 838ad63a2e bindings/msel_scorer_native_door.mojo
                               `msel_scorer_call`): core/msel_scorer_call.mojo `msel_scorer_call_run`.
  MSEL_FN_CHECK_SCORING (7)    metrics.check_scoring (lane w550-a6; scikit-learn's sklearn/metrics/_scorer.py:947): a
                               name or a make_scorer specification by get_scorer's body (op 3, the same words), None
                               the estimator's own score (0) when its class has `score`, else allow_none's None or
                               scikit-learn's TypeError; several names refused in words naming cross_validate.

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
                       a 8 (audit p3-f8): the ARRAY LIST of *arrays (MSEL_FN_LIST_SLOT: its table's words are at that
                       comptime); when given, X / y and their outputs are not read, every array keeps its dtype and q 7
                       is stratify's columns (several: each row's values one class)
  2 check_cv           a: 0 y (0: none), 1 random_state's UTF-8 bytes when it is a str; q: 0 n, 1 y's dtype, 2 cv (0:
                       None; an int; a state handle, >= 2**32), 3 classifier, 4 shuffle, 5 random_state's int64, 6 the
                       str's byte count, 7 y's columns (a 2-D y); f: 0 1: shuffle is no bool (refused for an int cv
                       only), 1 random_state's other kind (1 bool, 2 float, 3 str), 2 its value, 4 random_state None,
                       5 random_state bad
  3 get_scorer         a: 0 the scoring name's UTF-8 bytes (0: not a name); q: 0 the scoring handle (0: not a handle),
                       1 the name's byte count
  4 get_scorer_names   a: 0 names (TEXT bytes out), 1 counts (1 Int64: the byte count); q: 0 the names' capacity
  5 split_descriptor   a: 0 X, 1 y, 2 groups (0: none)
                       q: 0 n, 1 X's columns, 2 X's dtype, 3 y's dtype, 4 groups' dtype, 5 the estimator handle (0:
                       None), 6 cv (as check_cv's)
                       result: the RESULT minted here: schema, X_sha256, y_sha256, groups_sha256 (no value: none
                       given), fold_assignment_sha256, sha256 (TEXT), n_rows, n_features, n_folds, fold_sizes (Int64:
                       n_train, n_test per fold); on a GPU library a notice that the digests ran on the CPU (lane w911)
  6 scorer_call        a: 0 X (float32, cast by the call), 1 y (float32), 2 sample_weight (float32; 0: none), 3 score
                       (one float64 out), 4 the scoring name's UTF-8 bytes (0: not a name)
                       q: 0 n, 1 X's columns, 5 the scoring handle (0: not a handle), 6 the estimator handle, 7 y's
                       columns (0 or 1: a 1-D y), 8 the name's byte count, 9 y's rank, 10 X's dtype word (lane w911:
                       its device bit says X lies in device memory)
  7 check_scoring      a: 0 the scoring name's UTF-8 bytes (0: not a name; several names joined by chr(31)); q: 0 the
                       scoring handle (0: not a handle), 1 the name's byte count, 2 the estimator handle (0: None),
                       3 allow_none, 4 raise_exc
THE RESULT WORD: check_cv / get_scorer / check_scoring the state handle (0: None); split_descriptor the
RESULT it mints; train_test_split, in a GPU library, 1 with shuffle=False and 2 with a draw (the rows are taken on the
CPU), or the RESULT it mints of the pieces it leaves on the device (`_split_lent`); 0 otherwise.

CARE: once per call: the door's label encode (parallel), one plan and its fill (the split route's), the gathers and
digests over the rows split across the host's workers; nothing per element in a serial loop but the folds' flatten
(one memcpy per split) and the digests (sha256 is serial by nature: one stream). State: none here (check_cv /
get_scorer mint their states in the C state table, as a construction by name does).
"""
from std.memory import unsafe_memcpy
from std.math import floor, isfinite
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.device_lent import LentAnswers, LentSlots, lent_home  # lane w1001: train_test_split's pieces of a lent array
from x_prep.fn_prog_run import fn_select_plan
from x_prep.lent_labels import lent_label_codes
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from model_selection.msel_helpers_calls import msel_take_lent
from core.fn_entry_kit import field_bytes, field_f64, field_i64, field_text, field_vector, fields_mint
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import ResultArray, result_notices_append
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MemberMatrix,
)
from core.member_dtypes import member_dtype_npy
from core.member_labels import member_labels_encode_text
from core.member_families import MEMBER_FAMILY_SPLIT
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_ESTIMATOR_CLASSIFIER,
    SCHEMA_DTYPE_TEXT,
)
from core.member_schema_text import schema_float_repr
from core.member_host_door import member_host_new_named, member_host_named_refusal
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find  # lane w550-a6: check_scoring's `score` method test
from core.member_state_table import member_state_find
from core.member_state_drop import member_state_mint_or_free
from model_selection.msel_route_entries import meta_route_entries  # lane untangle2-meta: not the Ensemble rows
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.sha256 import Sha256, sha256_hex_text
from model_selection.msel_fold_digest import msel_fold_digest_hex
from model_selection.msel_split_plan_run import (
    MselSeed, MselSplitRoute, MselCodes, MselSizeWord, msel_plan_default_folds, msel_shuffle_sizes_run,
    MSEL_SIZE_NONE, MSEL_SIZE_INT, MSEL_SIZE_REAL,
)
from model_selection.msel_split_spec_run import (
    MselSplitSpec, MselGroupCodes, MselTargetCodes, MselSides, msel_spec_sides, msel_target_codes_run,
    msel_spec_slot_ok, msel_spec_stratified, msel_spec_grouped, MSEL_SPEC_STRATIFIED_KFOLD, MSEL_SPEC_SHUFFLE, MSEL_SPEC_STRATIFIED_SHUFFLE, MSEL_GIVEN_F64,
    MSEL_GIVEN_I32, MSEL_GIVEN_I64,
)
# ONE BODY (audit p3-f8): the SPLIT member's and the spec RUN's own helpers, not copies of them (the lane had copied
# `_entropy_seed`, `_size_word`, the group encoder and the plan fill `_take` into this file)
from model_selection.msel_split_spec_run import _take
# lane caps-behind-c: the default folds' codes kept by the caller-held resident scope (the deleted door's block)
from model_selection.msel_scope_codes import msel_scope_helper_codes_id
from core.seed_none import SEED_NONE_SPLITTER
from model_selection.split_member import (
    split_spec_of_handle, split_is_splitter, SPLIT_W_KIND, _entropy_seed, _size_word, _value_codes,
    split_joined_codes,
)
from model_selection.msel_scorer_spec import (
    msel_scorer_spec_of_handle, msel_named_scorer, msel_scorer_spec_values, msel_scorer_names,
)
from core.member_convert import member_convert  # scorer_call's y of numbers, as a search's sides (float32)
from core.member_labels_types import MEMBER_LABELS_TEXT
from model_selection.msel_scorer_call import msel_scorer_call_run, msel_scorer_notices  # lane verify-in-core U3: operation 6 (untangle-front: moved out of core/ unchanged)

comptime MSEL_FN_ABI = "mojolearn.msel.functions.v1"
comptime MSEL_FN_DEFAULT_FOLDS = 0
comptime MSEL_FN_TRAIN_TEST_SPLIT = 1
comptime MSEL_FN_CHECK_CV = 2
comptime MSEL_FN_GET_SCORER = 3
comptime MSEL_FN_SCORER_NAMES = 4
comptime MSEL_FN_SPLIT_DESCRIPTOR = 5
comptime MSEL_FN_SCORER_CALL = 6  # lane verify-in-core U3: a scorer called on a fitted estimator
comptime MSEL_FN_CHECK_SCORING = 7  # lane w550-a6: metrics.check_scoring (get_scorer's body, or the estimator's score)
comptime MSEL_FN_OPERATION_COUNT = 8
comptime MSEL_FN_ADDRESSES = 13
comptime MSEL_FN_INTS = 12
comptime MSEL_FN_FLOATS = 6
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime MSEL_FN_OPERATIONS = "0 default_folds -;1 train_test_split -;2 check_cv -;3 get_scorer -;4 get_scorer_names -;5 split_descriptor -;6 scorer_call -;7 check_scoring -"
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
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


# ---------------------------------------------------------------- small readers


@always_inline
def _item(dtype: Int) -> Int:
    return 4 if dtype == MEMBER_F32 or dtype == MEMBER_I32 else 8


@always_inline
def _at(address: Int, dtype: Int, i: Int) -> Float64:
    """Element i of a vector of MEMBER dtype `dtype` as a float64 (exact for float32, int32, |int64| <= 2**53)."""
    if dtype == MEMBER_F64:
        return _F64P(unsafe_from_address=address)[unsafe_offset=i]
    if dtype == MEMBER_I32:
        return Float64(_I32P(unsafe_from_address=address)[unsafe_offset=i])
    if dtype == MEMBER_I64:
        return Float64(_I64P(unsafe_from_address=address)[unsafe_offset=i])
    return Float64(_F32P(unsafe_from_address=address)[unsafe_offset=i])


def msel_fn_all_whole(address: Int, dtype: Int, n: Int) -> Bool:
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
        _IntP(unsafe_from_address=flags_at)[unsafe_offset=t] = ok

    host_parallelize(scan, max(tasks, 1))
    var whole = True
    for t in range(len(flags)):  # small-loop(one flag per worker task)
        whole = whole and flags[t] != 0
    return whole


def msel_fn_codes(address: Int, dtype: Int, n: Int) raises -> MselTargetCodes:
    """n labels as sorted-order int32 codes (np.unique's inverse, the door's encoder order): core/msel_split_spec_run.mojo
    `msel_target_codes_run`, the widen and the encoder across the host's workers."""
    if dtype == SCHEMA_DTYPE_TEXT:
        # lane AUDIT-W2-CORE: a "labels" array lends TEXT labels (NUL-ended values, dtype word 5: core/function_call.mojo
        # lends a labels spec's buffer dtype); the lane read their bytes as int64. The str-label encoder (code-point
        # order = np.unique's order for str), one int32 code per row
        var found = MselTargetCodes()
        var classes = member_labels_encode_text(MemberMatrix(address, n, 1, dtype), String("model_selection"),
                                                found.codes)
        found.m = classes.count()
        return found^
    if dtype == MEMBER_F32:
        return msel_target_codes_run(address, n, 0, 0)
    var given = MSEL_GIVEN_F64 if dtype == MEMBER_F64 else (MSEL_GIVEN_I32 if dtype == MEMBER_I32 else MSEL_GIVEN_I64)
    return msel_target_codes_run(0, n, address, given)


def msel_fn_group_codes(address: Int, dtype: Int, n: Int) raises -> MselGroupCodes:
    """n group ids as sorted-order int32 codes: widened to float64 across the host's workers, then THE SPLIT member's
    encoder (core/split_member.mojo `_value_codes`: np.unique's order, -0.0 and +0.0 one value, a NaN refused in its
    words). Audit p3-f8: the lane carried a copy of that encoder here."""
    if n <= 0:
        var none = MselGroupCodes()
        none.given = True
        none.n = n
        return none^
    var wide = List[Float64](unsafe_uninit_length=n)  # every word is written by `widen` (care-functions: no zero pass)
    var wide_at = Int(wide.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def widen(t: Int) {imm address, imm dtype, imm n, imm chunk, imm wide_at}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):
            _F64P(unsafe_from_address=wide_at)[unsafe_offset=i] = _at(address, dtype, i)

    host_parallelize(widen, max(tasks, 1))
    # lane AUDIT-W2-CORE: `out` is a reserved word (an argument convention), not a local name
    var found = _value_codes(wide_at, n, String("groups"))
    _ = len(wide)  # read through its address by the encoder above
    return found^


# ---------------------------------------------------------------- the folds


def msel_fn_default_folds(route: MselSplitRoute, n: Int, k: Int, y: Int, dtype: Int,
                          classifier: Bool) raises -> MselSides:
    """`msel_default_folds` RUN: stratified by y's sorted codes when the caller is a classifier and y is discrete,
    else contiguous blocks; the door's plan and THE spec RUN's fill (core/msel_split_spec_run.mojo `_take`;
    bindings/msel_split_door.mojo:542-568)."""
    var coded = False
    var held = MselTargetCodes()
    var codes = MselCodes(0, 0, 0)
    if classifier and msel_fn_all_whole(y, dtype, n):
        held = msel_fn_codes(y, dtype, n)
        codes = MselCodes(Int(held.codes.unsafe_ptr()), n, held.m)
        coded = True
    var folds = MselSides()
    # lane caps-behind-c: inside a caller-held resident scope the codes block is the scope's (-1 outside one)
    var kept = msel_scope_helper_codes_id(route, n, k, codes, coded)
    # (lane w1090h: the fill reads no code; the warning's operand is the plan's own, `MselSplitPlan.least`)
    _take(route, msel_plan_default_folds(route, n, k, codes, coded, kept), folds)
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
        _I64P(unsafe_from_address=ends)[unsafe_offset=s] = Int64(total)
    if total > capacity:
        raise Error("RuntimeError: model-selection function entry: " + String(total) + " rows, room for "
            + String(capacity))
    var starts_at = Int(starts.unsafe_ptr())
    var sources_at = Int(sources.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())

    def gather(split: Int) {imm dst, imm starts_at, imm sources_at, imm counts_at}:
        var count = _IntP(unsafe_from_address=counts_at)[unsafe_offset=split]
        if count > 0:
            unsafe_memcpy(dest=_I64P(unsafe_from_address=dst + 8 * _IntP(unsafe_from_address=starts_at)[unsafe_offset=split]),
                          src=_I64P(unsafe_from_address=_IntP(unsafe_from_address=sources_at)[unsafe_offset=split]), count=count)

    host_parallelize(gather, splits)
    _ = len(starts)  # read through their addresses by the workers above
    _ = len(sources)
    _ = len(counts)
    return total


# ---------------------------------------------------------------- 0 default_folds


def _default_folds_op(a: _IntP, q: _IntP) raises:
    """`default_folds(y, n_splits, classifier=...)`: n_splits (an int of at least 2: the schema's words) is checked
    against the rows here, as the door does after reading y (:535-536)."""
    var n = q[unsafe_offset=0]
    var k = q[unsafe_offset=2]
    if k > n:
        # lane AUDIT-W2-CORE: the class word (an unprefixed text reaches C callers as no Python class)
        raise Error("ValueError: cv cannot exceed the number of samples")
    var folds = MselSides()
    var y = a[unsafe_offset=0]
    var classifier = q[unsafe_offset=3] != 0
    var home = List[Float32]()
    if on_device(q[unsafe_offset=1]):
        # labels lent on the device: read where they lie, by a classifier alone; where that is not possible (labels that are
        # no classes, a refusal) they come home once and the statement below says it in its own words
        if classifier and _default_folds_there(y, q[unsafe_offset=1], n, k, folds):
            _folds_out(folds, a, q)
            return
        if classifier:
            home = lent_home(y, n)  # (4-byte words, float32 or int32)
            y = Int(home.unsafe_ptr())
    folds = msel_fn_default_folds(meta_route_entries().split, n, k, y, q[unsafe_offset=1] & ~DEVICE_ARRAY_BIT, classifier)
    _ = len(home)  # read through its address above
    _folds_out(folds, a, q)


def _default_folds_there(y: Int, dtype: Int, n: Int, k: Int, mut folds: MselSides) -> Bool:
    """The stratified default folds of the labels lent at device `y` (StratifiedKFold's allocation, unshuffled: `_base_folds` of
    model_selection/msel_cv_entry.mojo), coded and split where they lie; False, `folds` unmade, where that is not possible."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        try:
            var spec = MselSplitSpec()
            spec.kind = MSEL_SPEC_STRATIFIED_KFOLD
            spec.k = k
            spec.route = meta_route_entries().split
            var route = fn_select_plan().route
            if not msel_spec_slot_ok(spec, route.mode, route.vendor):
                return False
            var rooms = LentAnswers(True)
            var slots = LentSlots()
            var at = 0
            var labels = lent_label_codes(rooms, y, dtype, n, "default_folds", at)
            var made = msel_spec_sides(spec, n, slots.word(at, n, True), labels.count(), MselGroupCodes())
            slots.keep()
            _ = rooms^
            swap(folds, made)
            return True
        except:
            return False
    return False


def _folds_out(folds: MselSides, a: _IntP, q: _IntP) raises:
    """The folds as the four arrays and their counts."""
    var counts = _I64P(unsafe_from_address=a[unsafe_offset=5])
    counts[unsafe_offset=0] = Int64(_flat(folds.train, a[unsafe_offset=1], q[unsafe_offset=6], a[unsafe_offset=2], q[unsafe_offset=7]))
    counts[unsafe_offset=1] = Int64(len(folds.train))
    counts[unsafe_offset=2] = Int64(_flat(folds.test, a[unsafe_offset=3], q[unsafe_offset=8], a[unsafe_offset=4], q[unsafe_offset=9]))
    counts[unsafe_offset=3] = Int64(len(folds.test))


# ---------------------------------------------------------------- 1 train_test_split


def _seed(q: _IntP, f: _F64P, slot: Int) raises -> MselSeed:
    """`msel_seed(random_state, True)` (bindings/msel_split_door.mojo:421-436): None draws eight bytes of OS entropy;
    a bool, a float, a str or a negative int is carried as bad and refused at the first draw."""
    if f[unsafe_offset=5] != 0.0:
        return MselSeed(0, True)
    if f[unsafe_offset=4] != 0.0:
        return MselSeed(_entropy_seed(SEED_NONE_SPLITTER), False)  # train_test_split
    var bits = q[unsafe_offset=slot]
    if bits < 0:
        return MselSeed(0, True)
    return MselSeed(UInt64(bits), False)


def _gather(src: Int, dtype: Int, cols: Int, rows: List[Int64], dst: Int, capacity: Int, out_dtype: Int) raises:
    """dst[r, :] = src[rows[r], :], row-major, the rows split across the host's workers. `out_dtype` == `dtype`: each
    row's bytes copied as they are (one memcpy a row: exact for every dtype, as the door's `msel_resident_take` keeps
    the input's dtype); MEMBER_F64 for another dtype: widened (the X / y words form, whose outputs are float64)."""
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
    var raw = out_dtype == dtype
    var row_bytes = width * _item(dtype)

    def take(t: Int) {imm src, imm dtype, imm width, imm rows_at, imm dst, imm chunk, imm m, imm raw, imm row_bytes}:
        var lo = t * chunk
        var hi = min(lo + chunk, m)
        for r in range(lo, hi):
            var row = Int(_I64P(unsafe_from_address=rows_at)[unsafe_offset=r])
            if raw:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + r * row_bytes),
                              src=_U8P(unsafe_from_address=src + row * row_bytes), count=row_bytes)
            else:
                for j in range(width):
                    _F64P(unsafe_from_address=dst)[unsafe_offset=r * width + j] = _at(src, dtype, row * width + j)

    host_parallelize(take, max(tasks, 1))
    _ = len(rows)  # read through its address by the workers above


#: THE ARRAY LIST of train_test_split's `*arrays` (audit p3-f8; SHARED NEED R2-F8e' / F0-F8e' of
#: audit-p3-f8-RESULT.md): address slot 8 holds the address of a table of Int64 words, word 0 the array count m >= 1,
#: then MSEL_FN_LIST_WORDS words per array: its address, its columns (0: a vector), its MEMBER dtype, its train and test
#: outputs' addresses (in ITS dtype and rank, rows bounded by n) and their capacities in elements. Every array has the
#: n rows of int slot 0 (the call refused a mismatch in Python's words). The X / y words are not read then. Lane
#: W2-CORE (audit-p3-f6a N6', the ONE table layout of core/function_call.mojo): each item ends with its ROWS word
#: (unread here: every item has n), so an item is 8 words.
comptime MSEL_FN_LIST_SLOT = 8
comptime MSEL_FN_LIST_WORDS = 8


def _range_rows(start: Int, stop: Int) -> List[Int64]:
    var rows = List[Int64](capacity=max(stop - start, 1))
    for i in range(start, stop):  # small-loop(the unshuffled rows: an index list, once per call)
        rows.append(Int64(i))
    return rows^


def _split_lent(table: _I64P, m: Int, n: Int, train_rows: List[Int64], test_rows: List[Int64], q: _IntP) raises -> Int:
    """The pieces of `_train_test_split_op`'s array list when an array of it lies on the device (its dtype word's device
    bit; a GPU library only): a lent array's rows are gathered there, on the session's queue (MH_TAKE_LENT: a copy of its
    words, one launch a piece), and a host array's as ever. A piece whose output address is 0 is made here, in device
    memory, as the RESULT's field "train.<i>" / "test.<i>"; one the caller gave a buffer is brought down into it. Answers
    that RESULT, with the notice of the host arrays' copies when there were any, or the word of `_host_split_word` where
    every piece had a buffer."""
    var steps = meta_route_entries().split.helpers
    var answers = LentAnswers(True)
    var names: List[String] = [String("train."), String("test.")]
    var host = False
    for i in range(m):  # driver-loop: over the caller's arrays (two gathers each)
        var w = table.unsafe_offset(1).unsafe_offset(MSEL_FN_LIST_WORDS * i)
        var src = Int(w[unsafe_offset=0])
        var cols = Int(w[unsafe_offset=1])
        var dtype = Int(w[unsafe_offset=2])
        if not on_device(dtype):
            host = True
            _gather(src, dtype, cols, train_rows, Int(w[unsafe_offset=3]), Int(w[unsafe_offset=5]), dtype)
            _gather(src, dtype, cols, test_rows, Int(w[unsafe_offset=4]), Int(w[unsafe_offset=6]), dtype)
            continue
        dtype = dtype & ~DEVICE_ARRAY_BIT
        var words = max(cols, 1) * _item(dtype) // 4
        for side in range(2):  # small-loop(the training rows, the test rows)
            var count = len(train_rows) if side == 0 else len(test_rows)
            var dst = Int(w[unsafe_offset=3 + side])
            var stays = dst == 0
            if stays:
                var shape: List[Int] = [count]
                if cols > 0:
                    shape.append(cols)
                dst = answers.make(names[side] + String(i), dtype, shape, 4 * count * words, 0)
            if side == 0:
                msel_take_lent(steps, src, n, words, Span(train_rows), dst, stays)
            else:
                msel_take_lent(steps, src, n, words, Span(test_rows), dst, stays)
    if len(answers.made) == 0:
        return _host_split_word(q) if host else 0
    var fields = List[ResultArray]()
    answers.give_into(fields)
    if host:
        var texts: List[String] = [host_ran_text("model_selection.train_test_split", "the taking of the host arrays' rows",
                                                 "the arrays given on the host and their pieces are host arrays")]
        var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_USER]
        result_notices_append(fields, texts, kinds)
    return fields_mint(fields^)


def _train_test_split_op(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`train_test_split(X, y, ...)` (module note): the door's order: the sizes (default test 0.25), the shuffle=False
    refusal of stratify, then one shuffle split (or the leading rows), then the gathers. Answers the result word
    (`_host_split_word`: in a GPU library the schema's notice, core/host_ran.mojo, that the rows were taken on the CPU; a
    session's record then says cpu: lanes w911a, w928)."""
    var n = q[unsafe_offset=0]
    var test = _size_word(f[unsafe_offset=0], f[unsafe_offset=1])
    var train = _size_word(f[unsafe_offset=2], f[unsafe_offset=3])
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
    if q[unsafe_offset=3] == 0:
        if a[unsafe_offset=2] != 0:
            # lane AUDIT-W2-CORE: the class word
            raise Error("ValueError: Stratified train/test split is not implemented for shuffle=False")
        train_rows = _range_rows(0, n_train)
        test_rows = _range_rows(n_train, n_train + n_test)
    else:
        var spec = MselSplitSpec()
        spec.kind = MSEL_SPEC_STRATIFIED_SHUFFLE if a[unsafe_offset=2] != 0 else MSEL_SPEC_SHUFFLE
        spec.k = 1
        spec.test = MselSizeWord(MSEL_SIZE_INT, n_test, 0.0, 64, String(n_test))
        spec.train = MselSizeWord(MSEL_SIZE_INT, n_train, 0.0, 64, String(n_train))
        spec.seed = _seed(q, f, 2)
        spec.route = meta_route_entries().split
        var held = MselTargetCodes()
        var codes = 0
        var classes = 0
        if a[unsafe_offset=2] != 0:
            # a stratify of several columns: each row's values joined into one class, as StratifiedShuffleSplit's 2-D y
            # (scikit-learn's train_test_split hands it to that splitter)
            var columns = max(q[unsafe_offset=7], 1) if a[unsafe_offset=MSEL_FN_LIST_SLOT] != 0 else 1
            if columns > 1:
                held = split_joined_codes(MemberMatrix(a[unsafe_offset=2], n, columns, q[unsafe_offset=6]), String("train_test_split"))
            else:
                held = msel_fn_codes(a[unsafe_offset=2], q[unsafe_offset=6], n)
            codes = Int(held.codes.unsafe_ptr())
            classes = held.m
        var sides = msel_spec_sides(spec, n, codes, classes, MselGroupCodes())
        _ = len(held.codes)  # the plan and its fill read the codes through their address
        swap(train_rows, sides.train[0])  # moved, not copied
        swap(test_rows, sides.test[0])
    var counts = _I64P(unsafe_from_address=a[unsafe_offset=7])
    counts[unsafe_offset=0] = Int64(len(train_rows))
    counts[unsafe_offset=1] = Int64(len(test_rows))
    counts[unsafe_offset=2] = 0
    counts[unsafe_offset=3] = 0
    if a[unsafe_offset=MSEL_FN_LIST_SLOT] != 0:
        # the array list (*arrays): each array's two pieces in its own dtype and rank (`msel_resident_take` per input,
        # bindings/msel_split_door.mojo:1514-1535), the arrays in the caller's order
        var table = _I64P(unsafe_from_address=a[unsafe_offset=MSEL_FN_LIST_SLOT])
        var m = Int(table[unsafe_offset=0])
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            for i in range(m):  # small-loop(the caller's arrays: one bit test each)
                if on_device(Int(table[unsafe_offset=1 + MSEL_FN_LIST_WORDS * i + 2])):
                    return _split_lent(table, m, n, train_rows, test_rows, q)
        for i in range(m):  # driver-loop: over the caller's arrays (two parallel gathers each)
            var w = table.unsafe_offset(1).unsafe_offset(MSEL_FN_LIST_WORDS * i)
            var src = Int(w[unsafe_offset=0])
            var cols = Int(w[unsafe_offset=1])
            var dtype = Int(w[unsafe_offset=2])
            _gather(src, dtype, cols, train_rows, Int(w[unsafe_offset=3]), Int(w[unsafe_offset=5]), dtype)
            _gather(src, dtype, cols, test_rows, Int(w[unsafe_offset=4]), Int(w[unsafe_offset=6]), dtype)
        return _host_split_word(q)
    _gather(a[unsafe_offset=0], q[unsafe_offset=4], q[unsafe_offset=1], train_rows, a[unsafe_offset=3], q[unsafe_offset=8], MEMBER_F64)
    _gather(a[unsafe_offset=0], q[unsafe_offset=4], q[unsafe_offset=1], test_rows, a[unsafe_offset=4], q[unsafe_offset=9], MEMBER_F64)
    if a[unsafe_offset=1] != 0:
        _gather(a[unsafe_offset=1], q[unsafe_offset=5], q[unsafe_offset=7], train_rows, a[unsafe_offset=5], q[unsafe_offset=10], MEMBER_F64)
        _gather(a[unsafe_offset=1], q[unsafe_offset=5], q[unsafe_offset=7], test_rows, a[unsafe_offset=6], q[unsafe_offset=11], MEMBER_F64)
        counts[unsafe_offset=2] = Int64(len(train_rows))
        counts[unsafe_offset=3] = Int64(len(test_rows))
    return _host_split_word(q)


@always_inline
def _host_split_word(q: _IntP) -> Int:
    """`_train_test_split_op`'s result word (once per call; 0 in the CPU library, which compiles no test)."""
    comptime if HOST_RAN_REPORTS:
        return 1 if q[unsafe_offset=3] == 0 else 2  # (the pieces are the CPU's copies either way; a draw is the device's: lane w928)
    else:
        return 0


# ---------------------------------------------------------------- states made by name


def msel_fn_mint_named(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """A state of schema estimator `name` from named values, minted into the C state table: the steps of the C
    library's construction by name (capi/mojolearn_core_capi.mojo `_new_named`: core/member_host_door.mojo
    `member_host_new_named`, then core/member_state_drop.mojo `member_state_mint_or_free`). Once per call."""
    var index = schema_find(name)
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named '" + name + "' in this library's schema")
    # `_new_named`'s first step (ABI 8, C27 / C31): a c_pending estimator or an unrouted family is refused in its words
    # before anything is made (audit p3-f8: the lane skipped it)
    var first = member_host_named_refusal(schema_estimator_ref(index)[])
    if first.byte_length() > 0:
        raise Error(first)
    var made = member_host_new_named(index, keys, values)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    return member_state_mint_or_free(made.plan, made.state, record^)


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
    var cv = q[unsafe_offset=2]
    if cv >= MSEL_FN_HANDLE_FLOOR:
        # a splitter is answered as it is; shuffle and random_state are not read (the door reads them only for an int)
        return _splitter_handle(cv)
    var k = 5 if cv == 0 else cv
    if f[unsafe_offset=0] != 0.0:
        # `msel_new_kfold` :296-297, after the fold count (the schema's min, at construction): audit p3-f8, the lane's
        # schema refused a non-bool shuffle for every cv, a splitter's too, which the door returns unread
        raise Error("TypeError: shuffle must be True or False")
    var stratify = False
    if q[unsafe_offset=3] != 0 and a[unsafe_offset=0] != 0:
        # `msel_native_discrete` (:1395-1415): TEXT or integer labels, or float labels that are all whole numbers. A y of
        # several columns is never stratified: scikit-learn's check_cv stratifies a type_of_target of 'binary' or
        # 'multiclass' only (a 2-D y made a StratifiedKFold, whose split then refused that very y)
        stratify = q[unsafe_offset=7] <= 1 and msel_fn_all_whole(a[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=0])
    var keys = List[String]()
    var values = List[SchemaValue]()
    keys.append(String("n_splits"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(k), String("")))
    var shuffle = q[unsafe_offset=4] != 0
    keys.append(String("shuffle"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if shuffle else 0.0, String("")))
    if f[unsafe_offset=4] == 0.0:
        # the value AS GIVEN (audit p3-f8: the lane passed a bad one as the text "", so the splitter's get_params showed
        # ''): KFold's schema marks a bool, a float or a str bad and refuses it at the first draw in
        # `msel_seed_refusal`'s words. (lane w848) Passed on without shuffle too, as scikit-learn's check_cv does:
        # KFold refuses it there ("Setting a random_state has no effect since shuffle is False"); it was dropped
        keys.append(String("random_state"))
        var given = Int(f[unsafe_offset=1])
        if given == 1:
            values.append(SchemaValue(SCHEMA_VALUE_BOOL, f[unsafe_offset=2], String("")))
        elif given == 2:
            values.append(SchemaValue(SCHEMA_VALUE_FLOAT, f[unsafe_offset=2], String("")))
        elif given == 3:
            values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, _lent_text(a[unsafe_offset=1], q[unsafe_offset=6])))
        else:
            values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(q[unsafe_offset=5]), String("")))
    return msel_fn_mint_named(String("StratifiedKFold") if stratify else String("KFold"), keys, values)


def _lent_text(address: Int, length: Int) -> String:
    """A TEXT value the generic call lends by address and byte count (its `texts` rows), copied once."""
    if address == 0 or length <= 0:
        return String("")
    var src = _U8P(unsafe_from_address=address)
    var bytes = List[UInt8](capacity=length)
    for i in range(length):  # small-loop(the bytes of one text value, once per call)
        bytes.append(src[unsafe_offset=i])
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


# ---------------------------------------------------------------- 3, 4 the scorers


def _get_scorer_op(a: _IntP, q: _IntP) raises -> Int:
    """`get_scorer(scoring)` (module note)."""
    if q[unsafe_offset=0] != 0:
        _ = msel_scorer_spec_of_handle(q[unsafe_offset=0])  # a state that is no scorer: the door's words
        return q[unsafe_offset=0]
    if a[unsafe_offset=0] == 0:
        return 0  # None: the estimator's own score
    # the caller's name, lent by the generic call (its `texts` row: address and byte count), copied once
    var name = _lent_text(a[unsafe_offset=0], q[unsafe_offset=1])
    var spec = msel_named_scorer(name)
    var keys = List[String]()
    var values = List[SchemaValue]()
    msel_scorer_spec_values(spec, keys, values)
    return msel_fn_mint_named(String("make_scorer"), keys, values)


def _check_scoring_op(a: _IntP, q: _IntP) raises -> Int:
    """`check_scoring(estimator, scoring, *, allow_none, raise_exc)` (scikit-learn 1.9.1 sklearn/metrics/_scorer.py:947;
    module note): a name or a make_scorer specification is get_scorer's (`_get_scorer_op`, the one body); None is the
    estimator's own score (0, the library's None scorer, as get_scorer answers it) when the estimator's class has a
    `score` method, None again with allow_none, else scikit-learn's TypeError. Several names (a list, tuple or set:
    scikit-learn's multimetric scorer) are refused in words naming where they are taken. raise_exc applies only to that
    multimetric form (read by the schema as a bool). Once per call; computes nothing."""
    if q[unsafe_offset=0] == 0 and a[unsafe_offset=0] != 0:
        var name = _lent_text(a[unsafe_offset=0], q[unsafe_offset=1])
        # WHY REFUSED (audit w550-a6a, searched): the library has no multimetric scorer object to return. cross_validate
        # and the searches take several scorers as the names themselves, joined by chr(31) (a one-name list ends with
        # one: model_selection/meta_admit_search.mojo, the list form), and score each inside their own run; nothing
        # holds them as one callable value. So a list is refused here in words naming where it is taken.
        if name.find(chr(31)) >= 0:
            raise Error("TypeError: check_scoring(): several scorers (a list, tuple or set of names) make scikit-learn's "
                + "multimetric scorer, which this library does not make as an object; give the names to "
                + "cross_validate(scoring=...) or to a search's scoring=, which score each of them")
    if q[unsafe_offset=0] != 0 or a[unsafe_offset=0] != 0:
        return _get_scorer_op(a, q)
    # `%r` of the estimator: the library's one repr of an estimator value (core/member_schema_text.mojo
    # `schema_text_repr`: its class with no arguments shown, "<state N>" when no schema class names it), None for none
    var shown = String("None")
    if q[unsafe_offset=2] != 0:
        var entry = member_state_find(q[unsafe_offset=2])
        shown = "<state " + String(q[unsafe_offset=2]) + ">"  # audit w550-a6a: a state no schema class names was printed as None
        if entry[].record.index >= 0:
            ref e = schema_estimator_ref(entry[].record.index)[]
            if schema_method_find(e, String("score")) >= 0:
                return 0  # the estimator's own score (scikit-learn's _PassthroughScorer)
            shown = e.name + "()"
    if q[unsafe_offset=3] != 0:
        return 0  # allow_none: scikit-learn's None
    raise Error("TypeError: If no scoring is specified, the estimator passed should have a 'score' method. The "
        + "estimator " + shown + " does not.")


def _put_text(dst: Int, capacity: Int, at: Int, text: String) raises -> Int:
    """`text`'s UTF-8 bytes and a NUL at byte `at` of a TEXT output (the ABI's TEXT form); the next byte index."""
    var bytes = text.as_bytes()
    var size = len(bytes)
    if at + size + 1 > capacity:
        raise Error("RuntimeError: model-selection function entry: a text output of " + String(at + size + 1)
            + " bytes, room for " + String(capacity))
    # lane AUDIT-W2-CORE: `out` is a reserved word (an argument convention), not a local name
    var dst_bytes = _U8P(unsafe_from_address=dst)
    for i in range(size):  # small-loop(one name's bytes)
        dst_bytes[unsafe_offset=at + i] = bytes[i]
    dst_bytes[unsafe_offset=at + size] = 0
    return at + size + 1


def _scorer_names_run(a: _IntP, q: _IntP) raises:
    """`get_scorer_names()`: the sorted names, each followed by a NUL, and their byte count."""
    var names = msel_scorer_names()
    var at = 0
    for i in range(len(names)):  # small-loop(the scorer names, once per call)
        at = _put_text(a[unsafe_offset=0], q[unsafe_offset=0], at, names[i])
    _I64P(unsafe_from_address=a[unsafe_offset=1])[unsafe_offset=0] = Int64(at)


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
    _chunk(hasher, member_dtype_npy(dtype))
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


def msel_fn_fold_count(cv: Int, n: Int) raises -> Int:
    """The folds of a cv given as None (0: five) or an int, of n rows; asked once a call."""
    var k = 5 if cv == 0 else cv
    if k < 2:
        raise Error("ValueError: cv must specify at least two folds")
    if k > n:
        raise Error("ValueError: cv cannot exceed the number of samples")
    return k


def _descriptor_folds(a: _IntP, q: _IntP) raises -> MselSides:
    """`msel_fold_source(cv, estimator, X, y, groups)` (bindings/msel_cv_door.mojo): cv None / int: the default
    folds (a classifier's stratified); a splitter handle: its split over X's rows, y and groups."""
    var n = q[unsafe_offset=0]
    var cv = q[unsafe_offset=6]
    var route = meta_route_entries().split
    if cv < MSEL_FN_HANDLE_FLOOR:
        if a[unsafe_offset=2] != 0:
            # `msel_fold_source` :175-179 (audit p3-f8: the lane read groups and ignored them here)
            # lane AUDIT-W2-CORE: the class word on this and the refusals below
            raise Error("ValueError: mojolearn cross_val_score: groups is read only by a splitter passed as cv; the default "
                + "unshuffled folds would ignore it, so it is refused (pass cv=<splitter with .split(X, y, groups)>)")
        var k = msel_fn_fold_count(cv, n)
        var classifier = False
        if q[unsafe_offset=5] != 0:
            classifier = member_state_find(q[unsafe_offset=5])[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER
        return msel_fn_default_folds(route, n, k, a[unsafe_offset=1], q[unsafe_offset=3], classifier)
    var spec = split_spec_of_handle(cv)
    var held = MselTargetCodes()
    var codes = 0
    var classes = 0
    if msel_spec_stratified(spec.kind):
        held = msel_fn_codes(a[unsafe_offset=1], q[unsafe_offset=3], n)
        codes = Int(held.codes.unsafe_ptr())
        classes = held.m
    var groups = MselGroupCodes()
    if a[unsafe_offset=2] != 0:
        groups = msel_fn_group_codes(a[unsafe_offset=2], q[unsafe_offset=4], n)
    elif msel_spec_grouped(spec.kind):
        raise Error("ValueError: The 'groups' parameter should not be None.")
    var sides = msel_spec_sides(spec, n, codes, classes, groups)
    _ = len(held.codes)  # the plans and fills read the codes through their address
    _ = len(groups.codes)
    return sides^  # audit p3-f8: the folds ARE the sides (the lane moved them into a second struct, split by split)


def _split_descriptor_op(a: _IntP, q: _IntP) raises -> Int:
    """`split_descriptor(X, y, estimator=..., cv=..., groups=...)` (module note), in the door's order: the estimator
    rule, X's shape (the schema), y's rows (the schema's words), the folds, then the digests and the descriptor."""
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    if q[unsafe_offset=6] < MSEL_FN_HANDLE_FLOOR and q[unsafe_offset=5] == 0:
        # lane AUDIT-W2-CORE: the class word on this and the refusal below
        raise Error("ValueError: split_descriptor: the default folds are stratified for a classifier and plain KFold otherwise, so "
            + "estimator is required when cv is None or an integer (pass the estimator cross_val_score was given)")
    var folds = _descriptor_folds(a, q)
    if len(folds.test) == 0:
        raise Error("ValueError: cv must produce at least one fold")
    # the fold sizes (n_train, n_test per fold) and the folds' digest
    var size_data = field_bytes(2 * len(folds.test), MEMBER_I64)
    var sizes = _I64P(unsafe_from_address=Int(size_data.unsafe_ptr()))
    var train_at = List[Int]()
    var train_n = List[Int]()
    var test_at = List[Int]()
    var test_n = List[Int]()
    var sizes_json = String("[")
    for s in range(len(folds.test)):  # driver-loop: over the folds (their sizes and addresses)
        sizes[unsafe_offset=2 * s] = Int64(len(folds.train[s]))
        sizes[unsafe_offset=2 * s + 1] = Int64(len(folds.test[s]))
        train_at.append(Int(folds.train[s].unsafe_ptr()))
        train_n.append(len(folds.train[s]))
        test_at.append(Int(folds.test[s].unsafe_ptr()))
        test_n.append(len(folds.test[s]))
        sizes_json += ("," if s > 0 else "") + "[" + String(len(folds.train[s])) + "," + String(len(folds.test[s])) + "]"
    sizes_json += "]"
    var fold_hex = msel_fold_digest_hex(train_at, train_n, test_at, test_n)
    _ = len(folds.train)  # the digest read the index buffers through their addresses
    _ = len(folds.test)
    var x_hex = _order_digest(a[unsafe_offset=0], q[unsafe_offset=2], n, d, True)
    var y_hex = _order_digest(a[unsafe_offset=1], q[unsafe_offset=3], n, 0, False)
    var groups_hex = String("")
    var groups_json = String("null")
    if a[unsafe_offset=2] != 0:
        groups_hex = _order_digest(a[unsafe_offset=2], q[unsafe_offset=4], n, 0, False)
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
    var fields = List[ResultArray]()
    fields.append(field_text("schema", [String(MSEL_FN_SPLIT_SCHEMA)]))
    fields.append(field_i64("n_rows", n))
    fields.append(field_i64("n_features", d))
    fields.append(field_text("X_sha256", [x_hex]))
    fields.append(field_text("y_sha256", [y_hex]))
    fields.append(field_text("groups_sha256", [groups_hex] if a[unsafe_offset=2] != 0 else List[String]()))
    fields.append(field_text("fold_assignment_sha256", [fold_hex]))
    fields.append(field_i64("n_folds", len(folds.test)))
    fields.append(field_vector("fold_sizes", MEMBER_I64, 2 * len(folds.test), size_data^))
    fields.append(field_text("sha256", [digest]))
    comptime if HOST_RAN_REPORTS:
        # lane w911: the digests read every byte of X, y and groups on the CPU, which a GPU request is told
        var texts: List[String] = [host_ran_text("model_selection.split_descriptor",
                                                 "the SHA-256 digests of X, y, groups and the folds",
                                                 "each block of a digest continues the one before it")]
        var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_USER]
        result_notices_append(fields, texts, kinds)
    return fields_mint(fields^)


# ---------------------------------------------------------------- 6 scorer_call


def _scorer_call_op(a: _IntP, q: _IntP) raises -> Int:
    """`scorer_call(scoring, estimator, X, y, sample_weight=None)` (module note): a RESULT of the signed score and the
    metric's warnings. A y of numbers is read as float32, as a search's sides are; texts are coded by the scorer."""
    var name = _lent_text(a[unsafe_offset=4], q[unsafe_offset=8]) if q[unsafe_offset=5] == 0 else String("")
    var n = q[unsafe_offset=0]
    var y_dtype = q[unsafe_offset=11]
    var y_text = (y_dtype & 255) == MEMBER_LABELS_TEXT
    # (a TEXT array's second extent is its bytes)
    var y_cols = max(q[unsafe_offset=7], 1) if q[unsafe_offset=9] >= 2 and not y_text else 1
    var y = a[unsafe_offset=1]
    var numbers = List[Float32]()
    if not y_text and y_dtype != MEMBER_F32:
        numbers = List[Float32](length=max(n * y_cols, 1), fill=0.0)
        member_convert(y, y_dtype, y_cols, Int(numbers.unsafe_ptr()), MEMBER_F32, n, y_cols, False)
        y = Int(numbers.unsafe_ptr())
    var notices = List[Float64]()
    var value = msel_scorer_call_run(q[unsafe_offset=5], name, q[unsafe_offset=6], a[unsafe_offset=0], n, q[unsafe_offset=1],
                                     y, y_cols, a[unsafe_offset=2], on_device(q[unsafe_offset=10]), y_text, notices)
    _ = len(numbers)  # read by the scorer through its address
    var fields = List[ResultArray]()
    fields.append(field_f64("score", value))
    msel_scorer_notices(fields, notices, q[unsafe_offset=5])
    return fields_mint(fields^)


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
            word = _train_test_split_op(a, q, f)
        elif operation == MSEL_FN_CHECK_CV:
            word = _check_cv_op(a, q, f)
        elif operation == MSEL_FN_GET_SCORER:
            word = _get_scorer_op(a, q)
        elif operation == MSEL_FN_SCORER_NAMES:
            _scorer_names_run(a, q)
        elif operation == MSEL_FN_SCORER_CALL:
            word = _scorer_call_op(a, q)
        elif operation == MSEL_FN_CHECK_SCORING:
            word = _check_scoring_op(a, q)
        else:
            word = _split_descriptor_op(a, q)
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
