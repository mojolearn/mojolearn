# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESAMPLE FUNCTIONS' TYPED ENTRY (lane P3-F6a FN-CONFCAUSAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences"): the work the resample door does between its UNPACK and the resample table, moved into
core, Python-free, for the five functions of `mojolearn.resample`. The table itself ("mojolearn.resample.v1",
resample/host/resample_native.mojo on the CPU column, resample/resample_native.mojo on a GPU column) exists on both
columns; what was Python-only is the door's choice among its operations (paired or not, the permutation type), the
row bound of the outputs, the corners' float32 rounding, the arm checks by name and the result object's fields read
off the table's scalar words. The generic C function call (core/function_call.mojo) reaches this entry through the
route row of core/function_rows_f6a.mojo, which names the column's table as the companion at address 11; the
Python door keeps its own sequence until the Python pass, which switches it to this entry (one body).

  op  function                door (bindings/linalg_ops_resample_door.mojo)          table operations
  0   stats.bootstrap         _rs_bootstrap :284-332                                  0 (one sample, or two paired:
                                                                                      stacked here), 1 (unpaired)
  1   stats.permutation_test  _rs_permutation_test :383-431, _rs_permutation_samples  2 (independent), 3 (samples)
                              :340-380

LANE w602 (2026-12-22, task T2 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): operations 0 and 1 are SciPy's
scipy.stats.bootstrap and scipy.stats.permutation_test (core/schema/functions/stats_resampling.json, module stats):
`data` is a sequence of samples (the array list) of any rank, cut along `axis` (`_slices`), the statistic is chosen by its
code (STATISTICS), `rng` None is the fixed seed of core/seed_none.mojo (the samplers' group; SciPy's None draws a new seed),
bootstrap's `bootstrap_result` (address 1, its shape from int 16) is the previous bootstrap distribution the new resamples
follow, and permutation_test enumerates every distinct rearrangement (SciPy's exact test) when they number at most
n_resamples (`exact_partitions_count`, `exact_sign_count`: once per call, here, before any table call). Both mint their own
RESULT ("entry_result": core/fn_entry_kit.mojo FnResult): the slices' shape is in front of every answer.
  2   monte_carlo_integrate   _rs_monte_carlo :486-515 (_rs_corner :439-483)          5
  3   resample_indices        rs_indices :522-533                                     4
  4   resample                bindings/resample_rows_operation_pyapi_pack.mojo        8 (one array a call: the C form
                              resample_rows_operation                                 of *arrays, p3-f6a-RESULT.md)

WHAT THE GENERIC CALL ALREADY DID (core/schema/functions/resample.json): the arrays' ranks and their cast to float32
(the door's `_rs_typed(..., "<f4", ...)`); the names by table (STATISTICS, METHODS (case-insensitive), ALTERNATIVES,
INTEGRANDS) or their codes, the int / real kinds (`rs_int`, `rs_real`), permutation_type,
numeric_mode and device (the reader, in the door's words). What is left is here: the empty
inputs (the door's `_rs_refuse_shape` words), the arm's statistic by NAME where the door reads it by name (the
'samples' permutation, the unpaired bootstrap: lent as its text, an int code refused as the door refuses a non-str),
the corners' count and rounding, the operation, and the result's fields.

THE ARRAY LIST (audit p3-f6a, 2026-12-06; the ONE list form of audit-p3-f8-RESULT.md R2-F8e' / F0-F8e', amended there
by this audit's N6' so one table serves both lanes): bootstrap's `data` and resample's `*arrays` are LIST arrays: the
C caller gives the key once per array, in order; the call lends at address 0 a table of Int64 words: the item count,
then RS_FN_ITEM_WORDS words per item: its address, its columns (0: a vector), its MEMBER dtype, (resample's NAMED
list only, lane doors-data P6) its name's address and bytes, the address and the capacity (elements) of each per-item
output (resample: one, `resampled`), then its rows; bootstrap's and permutation_test's items, of any rank, the address of
their shape (the rank, then the extents) after the dtype and nothing else. Their
items are cast to float32 by the call (its "cast"); resample's are taken AS GIVEN (float32, float64, int32, int64) and
moved as bytes by table operation 8 (an int64 above 2**53 stays exact; the output keeps the item's dtype and rank, as
Python's `resample` does; lane caps2-core: a DATETIME_NS item is 8-byte words like int64, and a TEXT item [values,
bytes] is gathered here as values of their own widths, its output's capacity word written back with the bytes used).
One item of data is the paired arm (Python's one ndarray); two with paired=False the
unpaired two-sample arm (Python's data=(x, y), table operation 1).

THE REQUEST (all words borrowed until return; the generic call keeps the buffers):
  addresses (RS_FN_ADDRESSES):
    0 bootstrap's / permutation_test's / resample's array list table (above), 1 bootstrap's bootstrap_result (float32,
    0: None), 2 lower, 3 upper (float64 lists), 4 .. 10 outputs 0 .. 6 (per function, below), 11 the column's
    resample table (`NativeDescriptorCall`), 12 (unused since lane w602: the statistic is read by its code),
    13 `devices` (float64 words; their count in ints 29; 0 None: lane w520-d2, `_devices_enter`), 14 reserved
  ints (RS_FN_INTS):
    0 bootstrap_result's dtype word (lane w1280: `_There`); 2 the handle of the UserObjective given for bootstrap's or permutation_test's statistic (0: a named one; lane w1287,
    `_program_bootstrap`, `_program_permutation`: table operations 12 and 13); 1 random_state given (0: None; lane w602a, stats.*); 3 random_state
    (stats.*: SciPy 1.18's legacy rng); 4 statistic / integrand code; 5 n_resamples / n_samples
    (mc); 6 rng / random_state; 7 method; 8 alternative; 9 r_first / i_first; 10 paired; 11 permutation_type
    (0 independent, 1 samples, 2 pairings); 12 13 lower / upper counts; 14 n (resample_indices); 15 n_samples (None: RS_FN_NONE);
    16 replace, 17 whether the indices stay on the device and 18 whether they are sample_without_replacement's (operation 3), 17
    .. 23 the capacities of outputs 0 .. 6 of the others (bootstrap: 16 .. 24 bootstrap_result's rank and extents); 25 rng given (0: None); 26 axis;
    27 batch (stats.*; lane w602a); 28 batch given (0: None); 29 the count of `devices` (0: None)
  floats (RS_FN_FLOATS): 0 confidence_level, 1 q_or_prop
  outputs: monte_carlo_integrate integral, mean, volume, closed_form; resample:
  each item's rows in its own output (the list table) and the rows drawn (out 2, hidden: 0 for the empty outputs).
THE RESULT: the handle of the RESULT that bootstrap and permutation_test mint (confidence_interval (.., low and high),
bootstrap_distribution (float32, bootstrap_result's values then n_resamples), standard_error, point_estimate,
sorted_distribution, order_low, order_high; statistic, pvalue, null_distribution (float32), count_less, count_greater) and operation 3 (its indices, int32); 0
from the others. A refusal is the native error sink's text: the door's words, or the table's own (the same table).

CARE: once per call: the operation choice, ONE table call (resample: every array of the list in one operation 8, as the
door's `resample_rows_run`), the result fields copied from six scalar words (the door's PACK). The replicates and the
gathers run inside the table across the cores or on the device; nothing per row here (the only gather here is the
door's own fallback for an array too wide for the device kernels' int32 word index, across the host cores). State:
none.
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call
from core.fn_entry_kit import FnResult, fn_array, fn_shape_text  # the RESULTs of operations 0 and 1
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from core.memory_room import memory_room
from core.host_predict_threads import host_list_ptr, host_predict_task_count_work, host_predict_chunk
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.resident_scope import resident_scope_block  # lane doors-device (P1): inputs kept in the caller's scope
# lane caps2-core: a TEXT array of resample's list, gathered as values of their own widths
from core.text_values import text_value_starts, text_gather
# lane w520-d2 (NO_DUPLICATES P2): `devices=` of the three replicate functions
from core.device_plan import device_plan_enter, device_plan_exit, DEVICE_PLAN_WORKER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from core.device_route import VENDOR_METAL
from core.device_lent import LentAnswers, device_answer_end, lent_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.session_context import sequence_ctx
from core.host_ran import HOST_RAN_REPORTS
from parallel.parallel_plan_run import PLAN_VENDOR_REFUSAL, plan_one_gpu_admits
from parallel.parallel_classical_plan import pc_devices_admit
# lane w602 (T2): rng=None is the samplers' group (the fixed seed at each call); the exact test's
# counts and the statistic names / sample counts
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.host_finite_scan import host_all_finite_f32
from core.lent_wide import LentWide
from resample.draw_cells import DRAWN_LENT, DRAWN_STRATIFIED, DRAWN_WEIGHTED
from resample.lent_words import LR_COPY, LR_FILL, LR_LAY, LR_PAIR, LR_REPEAT, LR_TURN, LR_UP, RS_OP_LENT_ROWS
from resample.stratify_codes import stratify_codes
from resample.resample_statistics import (
    STAT_COUNT,
    STAT_DIFF_MEANS,
    STAT_PEARSON,
    STAT_QUANTILE,
    STAT_TRIMMED_MEAN,
    exact_pairing_count,
    exact_partitions_count,
    exact_sign_count,
    stat_name,
)

comptime RS_FN_ABI = "mojolearn.resample.functions.v1"
comptime RS_FN_BOOTSTRAP = 0
comptime RS_FN_PERMUTATION = 1
comptime RS_FN_MONTE_CARLO = 2
comptime RS_FN_INDICES = 3
comptime RS_FN_RESAMPLE = 4
comptime RS_FN_OPERATION_COUNT = 5
comptime RS_FN_ADDRESSES = 15
comptime RS_FN_INTS = 30
comptime RS_FN_FLOATS = 2
#: lane w520-d2 (NO_DUPLICATES P2): `devices` of bootstrap, permutation_test and monte_carlo_integrate (was the
#: functions parallel_classical.bootstrap / permutation_test / monte_carlo_integrate): its float64 words at address 13,
#: their count at int 29 (0: None, one device as before)
comptime _A_DEVICES = 13
comptime _I_DEVICES = 29
#: n_samples None (the schema's "none"; the reader refuses no int, so a caller's own -2**63 reads as None: a doubt)
comptime RS_FN_NONE = -9223372036854775808

#: The operation list a later tool reads (code, public name, the float words' parameters).
comptime RS_FN_OPERATIONS = "0 bootstrap confidence_level,q_or_prop;1 permutation_test -,q_or_prop;2 monte_carlo_integrate -;3 resample_indices -;4 resample -"

# the table's operations (resample/host/resample_native.mojo, resample/resample_native.mojo)
comptime _OP_BOOTSTRAP = 0
comptime _OP_BOOTSTRAP_UNPAIRED = 1
comptime _OP_PERMUTATION_TEST = 2
comptime _OP_PERMUTATION_SAMPLES = 3
comptime _OP_RESAMPLE_INDICES = 4
comptime _OP_MONTE_CARLO = 5
comptime _OP_RESAMPLE_ROWS = 8
comptime _OP_LENT_SLOT = 10
comptime _OP_DRAWN_ROWS = 11
comptime _OP_PROGRAM_BOOTSTRAP = 12  # a statistic of the caller's own (resample/program_statistic.mojo)
comptime _OP_PROGRAM_PERMUTATION = 13
#: `_resample`'s result word: a GPU library moved an array's rows on the CPU (core/host_ran.mojo; the notice's text is the
#: schema's: core/schema/functions/resample.json and utils.json, output "ran")
comptime RS_FN_ROWS_ON_HOST = 1

comptime _A_X = 0
comptime _A_PRIOR = 1  # lane w602: bootstrap's bootstrap_result (float32; 0: None)
comptime _A_LOWER = 2
comptime _A_UPPER = 3
comptime _A_OUT = 4
comptime _A_TABLE = 11
comptime _I_PRIOR_RANK = 16  # bootstrap_result's rank, then its extents (ints 17 .. 24; resample's own words for the others)
#: SciPy's DegenerateDataWarning of an interval whose end is NaN (scipy/stats/_resampling.py `bootstrap`)
comptime _DEGENERATE = "The BCa confidence interval cannot be calculated. This problem is known to occur when the distribution is degenerate or the statistic is np.min."
comptime _I_PRIOR_DTYPE = 0  # lane w1280: bootstrap_result's dtype word (core/device_write.mojo; a sample's is in its item)
comptime _I_PROGRAM = 2 # lane w1287: the UserObjective given for the statistic (0: a named one)
comptime _I_CODE = 4
comptime _I_R = 5
comptime _I_SEED = 6
comptime _I_METHOD = 7
comptime _I_ALT = 8
comptime _I_FIRST = 9
comptime _I_PAIRED = 10
comptime _I_PTYPE = 11
comptime _I_LOWER = 12
comptime _I_UPPER = 13
comptime _I_N = 14
comptime _I_COUNT = 15
comptime _I_REPLACE = 16
comptime _I_KEEP = 17  # lane w1327: operation 3: 1 for a caller that keeps the indices on the device (the schema's device_answers)
comptime _I_POPULATION = 18  # operation 3: 1 for sample_without_replacement, whose field is named "out"
comptime _I_SEED_GIVEN = 25  # lane w602: rng's absent-value flag (none_flag_word; 0: None)
comptime _I_AXIS = 26  # lane w602: axis (0 or -1)
comptime _I_LEGACY_SEED = 3  # lane w602a: random_state, SciPy 1.18's legacy name of rng (`_transition_to_rng`)
comptime _I_LEGACY_GIVEN = 1  # lane w602a: random_state's absent-value flag (0: None)
comptime _I_BATCH = 27  # lane w602a: SciPy's batch (the resamples materialised at once)
comptime _I_BATCH_GIVEN = 28  # lane w602a: batch's absent-value flag (0: None, all at once)
# resample's own, in words the other functions name otherwise: `stratify` (labels: its rows, columns and dtype word) and
# `sample_weight` (binary64: its count)
comptime _A_STRATIFY = 2
comptime _A_SAMPLE_WEIGHT = 3
comptime _I_STRATIFY = 12
comptime _I_STRATIFY_COLS = 4
comptime _I_STRATIFY_DTYPE = 5
comptime _I_WEIGHTS = 13
comptime _I_WEIGHTS_DTYPE = 7  # lane w1402: sample_weight's dtype word (on the device: read there, a float32 one widened there)

comptime WP = MutPointer[Int, MutUntrackedOrigin]
comptime FP = MutPointer[Float64, MutUntrackedOrigin]
comptime I64P = MutPointer[Int64, MutUntrackedOrigin]

#: THE ARRAY LIST's table (module note): word 0 the item count, then per item its address, columns (0: a vector),
#: MEMBER dtype, (output address, output capacity) per per-item output, rows. bootstrap's data has no per-item output and, of
#: any rank, its shape's address in place of the rows; resample's arrays have one.
comptime RS_FN_ITEM_WORDS_BOOTSTRAP = 4
#: lane doors-data P6: resample's list is NAMED (core/schema/functions/resample.json "named": true: a frame's columns
#: handed as "arrays.<column>", answered as "resampled.<column>"), so each item carries the two name words after its
#: dtype: [address, cols, dtype, name address, name bytes, output address, output capacity, rows]
comptime RS_FN_ITEM_WORDS_RESAMPLE = 8
comptime _RS_OUT = 5
comptime _RS_CAP = 6
#: the device gather kernels index 4-byte words with int32 (bindings/resample_rows_pyapi_door.mojo `_INT32_MAX`): an
#: array whose n or n_samples rows exceed it is gathered here instead, as the door gathers it
comptime _INT32_MAX = 2147483647
#: lane caps2-core: MOJOLEARN_DTYPE_TEXT (core/member_abi.mojo; a list item [values, bytes]: its cols word the bytes)
comptime _RS_TEXT = 5


def _table(a: WP, op: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    """One operation of the column's resample table (address 11, the route row's companion), as the door's `rs_run`.
    Its refusal propagates in its own words."""
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_TABLE])[unsafe_offset=0]
    return entry_ref_call(EntryRef(call, 0), op, addresses, ints, floats)


# (lane w602: `_empty`, the old door's scikit-learn empty refusal, deleted: an empty or one-observation sample is now
# refused in SciPy's words by `_sample`, a ValueError, as scipy.stats.bootstrap / permutation_test raise it.)


def _seed(q: WP, who: String) raises -> Int:
    """`rng`: the given non-negative int (the reader refused any other kind and a negative value), or None's seed from
    core/seed_none.mojo, the samplers' group (the fixed seed: the same resamples at every call, where SciPy's
    default_rng(None) draws new ones), masked to 63 bits so it travels as a non-negative Int. Once per call.

    `random_state` (lane w602a): SciPy 1.18 still takes its legacy keyword (`scipy._lib._util._transition_to_rng
    ('random_state')`, no end_version: no warning) and passes it on as `rng`; giving both is SciPy's TypeError. Here
    it is the same seed through the same stream (SciPy's legacy RandomState semantics have no counterpart: this
    library has one counter-based generator)."""
    var legacy = q[unsafe_offset=_I_LEGACY_GIVEN] != 0
    if legacy and q[unsafe_offset=_I_SEED_GIVEN] != 0:
        raise Error("TypeError: mojolearn " + who + "() got multiple values for argument now known as `rng`. "
                    + "Specify one of `rng` or `random_state`.")
    if legacy:
        return q[unsafe_offset=_I_LEGACY_SEED]
    if q[unsafe_offset=_I_SEED_GIVEN] != 0:
        return q[unsafe_offset=_I_SEED]
    return Int(seed_of_none(SEED_NONE_SAMPLER, who) & UInt64(0x7FFFFFFFFFFFFFFF))


def _batch(q: WP, who: String) raises -> Int:
    """SciPy's `batch` (lane w602a): None is 0 (all at once); a given value must be a positive int, in SciPy's
    words (`_bootstrap_iv`, `_permutation_test_iv`). The bodies honour it as the bound on the resamples held at once
    (resample/estimator.mojo `_bootstrap_theta`, the host columns' task count); the answer and its bits do not depend
    on it. Once per call."""
    if q[unsafe_offset=_I_BATCH_GIVEN] == 0:
        return 0
    var b = q[unsafe_offset=_I_BATCH]
    if b <= 0:
        raise Error("ValueError: mojolearn " + who + ": `batch` must be a positive integer or None.")
    return b


struct _Slices(Movable):
    """`data` CUT ALONG `axis` (scipy/stats/_resampling.py `_bootstrap_iv`, `_permutation_test_iv`): the samples broadcast
    against one another apart from that axis, and each place of the other axes is one 1-D problem, a slice, of as many
    observations a sample as that sample has along `axis`. A sample's slices lie one after another: where the caller's array
    is so, and always for one slice, in place; else in one copy, made once."""
    var count: Int  # the slices
    var shape: List[Int]  # the axes they are counted in, `axis` left out
    var sizes: List[Int]  # each sample's observations a slice
    var at: List[Int]  # each sample's first slice
    var held: List[List[Float32]]  # the copies some of them are

    def __init__(out self):
        self.count = 1
        self.shape = List[Int]()
        self.sizes = List[Int]()
        self.at = List[Int]()
        self.held = List[List[Float32]]()

    @always_inline
    def sample(self, j: Int, s: Int) -> Int:
        """The address of sample j's observations in slice s."""
        return self.at[j] + 4 * s * self.sizes[j]


def _slices(a: WP, q: WP, m: Int, who: String, mut there: _There) raises -> _Slices:
    """The m samples of the array list cut along `axis`, in SciPy's order and words: the axis, the broadcast, at least two
    observations. Once per call: a few words a sample, and one pass over a sample that has to be laid out anew. Of a call with a
    sample on the device every slice lies there (`_There`)."""
    var rank = 0
    for j in range(m):  # driver-loop: over the samples
        rank = max(rank, Int(_i64_at(Int(_item(a, j, RS_FN_ITEM_WORDS_BOOTSTRAP)[unsafe_offset=3]))[unsafe_offset=0]))
    var axis = q[unsafe_offset=_I_AXIS]
    if axis < 0:
        axis += rank
    if axis < 0 or axis >= rank:
        raise Error("ValueError: mojolearn " + who + ": `axis` is out of bounds for array of dimension " + String(rank))
    var cut = _Slices()
    var dims = List[List[Int]]()  # each sample's extents, 1s before them up to the most axes
    for j in range(m):  # driver-loop: over the samples
        var block = _i64_at(Int(_item(a, j, RS_FN_ITEM_WORDS_BOOTSTRAP)[unsafe_offset=3]))
        var own = Int(block[unsafe_offset=0])
        var one = List[Int](length=rank, fill=1)
        for k in range(own):  # small-loop(the sample's axes: at most 8)
            one[rank - own + k] = Int(block[unsafe_offset=1 + k])
        dims.append(one^)
    for k in range(rank):  # small-loop(the axes: at most 8)
        if k == axis:
            continue
        var extent = 1
        for j in range(m):  # small-loop(the samples)
            if dims[j][k] != 1:
                extent = dims[j][k]
        for j in range(m):  # small-loop(the samples)
            if dims[j][k] != 1 and dims[j][k] != extent:
                raise Error("ValueError: mojolearn " + who + ": Array shapes are incompatible for broadcasting.")
        cut.shape.append(extent)
        cut.count *= extent
    for j in range(m):  # driver-loop: over the samples
        var n = dims[j][axis]
        if n <= 1:
            raise Error("ValueError: mojolearn " + who + ": each sample in `data` must contain two or more observations "
                        + "along `axis`.")
        cut.sizes.append(n)
        # the words from one place of each axis to the next (0: one place stands for all)
        var steps = List[Int](length=rank, fill=0)
        var step = 1
        var whole = axis == rank - 1  # the slices lie one after another as they are
        for back in range(rank):  # small-loop(the axes, from the last)
            var k = rank - 1 - back
            steps[k] = step if dims[j][k] != 1 else 0
            step *= dims[j][k]
            if k != axis and dims[j][k] != cut.shape[k if k < axis else k - 1]:
                whole = False
        var address = Int(_item(a, j, RS_FN_ITEM_WORDS_BOOTSTRAP)[unsafe_offset=0])
        if there.on:
            address = there.array(address, step, on_device(Int(_item(a, j, RS_FN_ITEM_WORDS_BOOTSTRAP)[unsafe_offset=2])))
        if whole or cut.count <= 1:
            cut.at.append(address)
            continue
        var along = steps.pop(axis)
        if there.on:
            cut.at.append(there.laid(address, cut.shape, steps, along, n, cut.count))
            continue
        var laid = _laid_out(address, cut.shape, steps, along, n, cut.count)
        cut.at.append(Int(laid.unsafe_ptr()))
        cut.held.append(laid^)  # (its words do not move with it)
    return cut^


struct _There(Movable):
    """A CALL OF bootstrap OR permutation_test WITH A SAMPLE ON THE DEVICE (lane w1280; `on`): its samples are laid out there and read
    in place by the table (each slice a slot, table operation 10), its distributions are made and left there, and the numbers the
    table brings home are the scalars its other answers are made of. A host array of such a call goes up once. Off, the CPU library's
    every call and a call over host arrays: nothing here is entered. What lies there comes home first, counted, where the samples are
    spread over several `devices`, whose copies are made of host words (`_brought_home`)."""
    var on: Bool
    var made: LentAnswers
    var slots: _LentRows
    #: the arrays brought home
    var home: List[List[Float32]]

    def __init__(out self, a: WP, q: WP, m: Int) raises:
        self.on = False
        self.made = LentAnswers(False)
        self.slots = _LentRows(a)
        self.home = List[List[Float32]]()
        var lent = on_device(q[unsafe_offset=_I_PRIOR_DTYPE])
        for j in range(m):  # small-loop(the samples)
            lent = lent or on_device(Int(_item(a, j, RS_FN_ITEM_WORDS_BOOTSTRAP)[unsafe_offset=2]))
        if not lent:
            return
        if q[unsafe_offset=_I_DEVICES] > 1:
            self._brought_home(a, q, m)
            return
        self.on = True
        self.made.there = True

    def _brought_home(mut self, a: WP, q: WP, m: Int) raises:
        """Every array on the device copied into host words of this value, and the request's words made those of a host array."""
        for j in range(m):  # driver-loop: over the samples
            var item = _item(a, j, RS_FN_ITEM_WORDS_BOOTSTRAP)
            if not on_device(Int(item[unsafe_offset=2])):
                continue
            var block = _i64_at(Int(item[unsafe_offset=3]))
            var count = 1
            for k in range(Int(block[unsafe_offset=0])):  # small-loop(the sample's axes)
                count *= Int(block[unsafe_offset=1 + k])
            var words = lent_home(Int(item[unsafe_offset=0]), count)
            item[unsafe_offset=0] = Int64(Int(words.unsafe_ptr()))
            item[unsafe_offset=2] = Int64(Int(item[unsafe_offset=2]) & ~DEVICE_ARRAY_BIT)
            self.home.append(words^)  # (its words do not move with it)
        if on_device(q[unsafe_offset=_I_PRIOR_DTYPE]):
            var before = fn_array(a, q, _A_PRIOR, _I_PRIOR_RANK, -1)
            var words = lent_home(before.address, before.count())
            a[unsafe_offset=_A_PRIOR] = Int(words.unsafe_ptr())
            q[unsafe_offset=_I_PRIOR_DTYPE] = 0
            self.home.append(words^)

    def rows(self, kind: Int, source: Int, to: Int, count: Int, one: Int = 0, two: Int = 0) raises:
        """One operation of resample/lent_rows.mojo over `count` values."""
        var ints: List[Int] = [kind, count, one, two]
        self._asked(source, to, ints, List[Float64]())

    def _asked(self, source: Int, to: Int, ints: List[Int], floats: List[Float64]) raises:
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=self.slots.table)[unsafe_offset=0]
        var addresses: List[Int] = [source, to]
        _ = entry_ref_call(EntryRef(call, 0), RS_OP_LENT_ROWS, addresses, ints, floats)

    def fill(self, to: Int, count: Int, value: Float64) raises:
        var ints: List[Int] = [LR_FILL, count, 0, 0]
        var one: List[Float64] = [value]
        self._asked(0, to, ints, one)

    def array(mut self, address: Int, count: Int, device: Bool) raises -> Int:
        """The device address of an array of `count` values: its own, or that of a host array gone up."""
        if device or address == 0 or count == 0:
            return address
        var to = self.made.room(count)
        self.rows(LR_UP, address, to, count)
        return to

    def laid(mut self, address: Int, shape: List[Int], steps: List[Int], along: Int, n: Int, count: Int) raises -> Int:
        """`_laid_out` on the device."""
        var to = self.made.room(count * n)
        var ints: List[Int] = [LR_LAY, count * n, n, along, len(shape)]
        ints.extend(shape.copy())
        ints.extend(steps.copy())
        self._asked(address, to, ints, List[Float64]())
        return to

    def finished(self, address: Int, count: Int) raises:
        """An answer that `rows` or `fill` made, published (the table publishes its own)."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            device_answer_end(sequence_ctx(), address, count, MEMBER_F32)


def _laid_out(address: Int, shape: List[Int], steps: List[Int], along: Int, n: Int, count: Int) raises -> List[Float32]:
    """The `count` slices of the float32 words at `address`, n observations each, one after another: a slice's place in
    `shape` has `steps` words between neighbours of each axis, its observations `along`. One pass over the host's cores."""
    var laid = List[Float32](unsafe_uninit_length=count * n)
    var src = f32_ptr(address)
    var dst = f32_ptr(Int(laid.unsafe_ptr()))

    def lay(s: Int) {imm src, imm dst, imm along, imm steps, imm shape, imm n}:
        var from_at = 0
        var left = s
        for back in range(len(shape)):  # small-loop(the slices' axes, from the last)
            var k = len(shape) - 1 - back
            from_at += (left % shape[k]) * steps[k]
            left //= shape[k]
        for i in range(n):  # the slice's observations
            dst.unsafe_store(s * n + i, src[unsafe_offset=from_at + i * along])

    host_items(lay, count, 2 * count * n)
    return laid^


def _with_axis(shape: List[Int], extent: Int) -> List[Int]:
    """`shape` and one more axis after it."""
    var dims = shape.copy()
    dims.append(extent)
    return dims^


def _statistic(q: WP, f: FP, who: String) raises -> Int:
    """The statistic's code (STATISTICS): a name was folded to its code by the reader; an int code outside the table
    is refused here, before any table call, and so is a q_or_prop (0.5 where it is not given) no other statistic reads."""
    var code = q[unsafe_offset=_I_CODE]
    if code < 0 or code >= STAT_COUNT:
        raise Error("ValueError: mojolearn " + who + ": statistic code " + String(code) + " is not one of "
                    + "STATISTICS' codes (0 .. " + String(STAT_COUNT - 1) + ")")
    if f[unsafe_offset=1] != 0.5 and code != STAT_QUANTILE and code != STAT_TRIMMED_MEAN:
        raise Error("ValueError: mojolearn " + who + ": q_or_prop is a parameter of the statistics 'quantile' and "
                    + "'trimmed_mean', not of '" + stat_name(code) + "'")
    return code


def _out(a: WP, k: Int) -> Int:
    return a[unsafe_offset=_A_OUT + k]


def _f64_at(address: Int) -> FP:
    return FP(unsafe_from_address=address)


def _i64_at(address: Int) -> MutPointer[Int64, MutUntrackedOrigin]:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)


def _item(a: WP, i: Int, words: Int) -> I64P:
    """Item i's words in the array list table at address 0 (module note)."""
    return _i64_at(a[unsafe_offset=_A_X]).unsafe_offset(1).unsafe_offset(words * i)


def _items(a: WP) -> Int:
    """The array list's item count (0: no table, the list not given)."""
    if a[unsafe_offset=_A_X] == 0:
        return 0
    return Int(_i64_at(a[unsafe_offset=_A_X])[unsafe_offset=0])


# (lane w602: `_one_dimensional` deleted; `_sample` is the one reader of a sample of the array list.)


#: The table's store slot operation (resample/resample_native.mojo op 9, lane doors-device P1; the host table answers -1)
comptime _OP_STORE_SLOT = 9


def _resident_slot(a: WP, address: Int, words: Int, mut block: List[Int]) raises -> Int:
    """THE CALLER'S RESIDENT SCOPE (lane doors-device, P1; core/resident_scope.mojo): inside the calling thread's
    scope, the slot of the column's resample store holding the `words` 4-byte words at `address` (found, or put once:
    table operation 9), which operations 0 and 8 read in place, as the old door's scope put handed them; -1 outside a
    scope, below its floor, on the CPU column (compile time) and for an image with no store. `block` holds the scope
    words the operation's put reads; the caller keeps it alive through the call. Once per input per call."""
    var at = resident_scope_block(address, words, block)
    if at == 0:
        return -1
    var kept_at = at + 2 * 8  # the block's kept word (core/scope_store_slot.mojo SCOPE_BLOCK_WORDS)
    return _table(a, _OP_STORE_SLOT, [address, kept_at], [block[0], block[1], words], List[Float64]())


def _stack_pairs(xs: Int, ys: Int, n: Int, mut xy: List[Float32]):
    """`xy[2 i] = x[i]`, `xy[2 i + 1] = y[i]`: two paired samples as the (n, 2) row-major sample table operation 0
    resamples by row (SciPy's paired resample: one index per observation, taken from both samples). Once per call,
    the rows split across the host cores."""
    var units = host_predict_task_count_work(n, 8 * n)
    if units < 1:
        units = 1
    var chunk = host_predict_chunk(n, units)
    var xp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=xs)
    var yp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ys)
    var dp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(xy.unsafe_ptr()))

    def rows(unit: Int) {imm chunk, imm n, imm xp, imm yp, imm dp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's pairs: two words a pair
            dp.unsafe_store(2 * i, xp[unsafe_offset=i])
            dp.unsafe_store(2 * i + 1, yp[unsafe_offset=i])

    host_parallelize(rows, units)
    _ = len(xy)  # written through `dp` above


def _slice_lanes(slices: Int, count: Int, observations: Int, batch: Int) -> Int:
    """The tasks that take `slices` slices of `count` resamples of `observations` observations each. On the CPU column the slices
    are independent units: where there are more of them than the tasks one slice's own resamples would make, they are shared out
    over the host's workers and each is done whole on its task's thread (core/host_parallel.mojo NESTED REGIONS); else 1, one
    slice at a time with its resamples across the cores. A task holds one slice's words (its pool, its ranks, its sorted
    distribution), so no more tasks than the memory grants, and no more than `batch` resamples at once. 1 on a GPU column,
    where one slice's resamples are the device's units. A pure split: no answer, notice or refusal depends on it. Once a call."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        return 1
    if slices <= 1:
        return 1
    var work = 32 * max(count, 1) * observations  # (the host column's own estimate: resample/host/resample_host.mojo)
    var inside = host_predict_task_count_work(max(count, 1), work)
    var lanes = host_predict_task_count_work(slices, slices * work)
    if batch > 0:
        inside = min(inside, batch)
        lanes = min(lanes, batch)
    if slices <= inside:
        return 1
    var held = 64 * observations + 24 * count  # bytes a task
    while lanes > 1 and not memory_room(lanes * held):  # small-loop(halvings of the task count)
        lanes //= 2
    return lanes if lanes >= inside else 1


def _refused_slice(refused_at: Int, words_at: Int, t: Int, s: Int, var words: String):
    """Task t was refused at slice s, in `words`: it goes no further."""
    WP(unsafe_from_address=refused_at)[unsafe_offset=t] = s
    MutPointer[String, MutUntrackedOrigin](unsafe_from_address=words_at)[unsafe_offset=t] = words^


def _first_refusal(refused: List[Int], words: List[String]) raises:
    """Raises the refusal of the first refused slice, the one that slice after slice would have met."""
    var first = -1
    for t in range(len(refused)):  # small-loop(the tasks)
        if refused[t] >= 0 and (first < 0 or refused[t] < refused[first]):
            first = t
    if first >= 0:
        raise Error(words[first].copy())


def _prior_values(a: WP, q: WP, cut: _Slices, drawn: Int, mut address: Int) raises -> Int:
    """bootstrap_result's values a slice (0: none given) and their `address`, beside `drawn` new resamples, in SciPy's words. Once per call."""
    var before = fn_array(a, q, _A_PRIOR, _I_PRIOR_RANK, -1)
    var p = before.dims[len(before.dims) - 1] if len(before.dims) > 0 else 0
    if before.given() and before.dims != _with_axis(cut.shape, p):
        raise Error("ValueError: mojolearn bootstrap: bootstrap_result must be a previous result's bootstrap_distribution on data "
                    + "of the same shape: got shape " + fn_shape_text(before.dims) + ", and the slices of this data are "
                    + fn_shape_text(cut.shape))
    if drawn < 0:
        raise Error("ValueError: mojolearn bootstrap: `n_resamples` must be a non-negative integer.")
    if drawn == 0 and p == 0:
        raise Error("ValueError: mojolearn bootstrap: Either `bootstrap_result.bootstrap_distribution.size` or "
                    + "`n_resamples` must be positive.")
    address = before.address
    return p


def _bootstrap_fields() -> FnResult:
    """The RESULT of `_bootstrap`, `_bootstrap_there` and `_program_bootstrap`, its fields without their values."""
    var names: List[String] = ["confidence_interval", "bootstrap_distribution", "standard_error", "point_estimate",
                               "sorted_distribution", "order_low", "order_high"]
    var dtypes: List[Int] = [MEMBER_F64, MEMBER_F32, MEMBER_F64, MEMBER_F64, MEMBER_F32, MEMBER_I64, MEMBER_I64]
    return FnResult(names^, dtypes^)


def _permutation_fields() -> FnResult:
    """The RESULT of `_permutation`, `_permutation_there` and `_program_permutation`, its fields without their values."""
    var names: List[String] = ["statistic", "pvalue", "null_distribution", "count_less", "count_greater"]
    var dtypes: List[Int] = [MEMBER_F64, MEMBER_F64, MEMBER_F32, MEMBER_I64, MEMBER_I64]
    return FnResult(names^, dtypes^)


def _bootstrap(a: WP, q: WP, f: FP) raises -> Int:
    """scipy.stats.bootstrap (lane w602, T2; the door's `_rs_bootstrap` before it), into the RESULT it mints (its handle),
    with SciPy's DegenerateDataWarning where an end of an interval is NaN (lane w805).

    `data` is a sequence of samples of any rank, resampled along `axis` (`_slices`): SciPy draws one set of indices for every
    slice, so each slice's answer is that of the call of its 1-D samples with the same seed, one table call a slice, and the
    answers have the slices' shape in front. One sample: table operation 0 (`paired` changes nothing, as SciPy's). Two
    samples take a two-sample statistic: paired=True stacks them here into one (n, 2) row-major sample for operation 0
    (`_stack_pairs`); paired=False is the unpaired arm (operation 1: 'diff_means', and 'pearson' of two samples of one length,
    which SciPy's pearsonr asks of it; its BCa interval is pearsonr's own refusal, `redrawn_pairs_validate`).
    bootstrap_result's values (address 1, its shape from int 16) come first in the distributions.

    ORDER of the tables' operation 0: x, distribution, sorted, scalars, prior; n, d, statistic, n_resamples, seed,
    method, alternative, r_first, x's store slot (-1: none), the prior's count, batch (lane w602a; 0: None);
    confidence_level, q_or_prop. Operation 1: x, y, distribution, sorted, scalars, prior; n_x, n_y, n_resamples,
    seed, method, alternative, r_first, x's and y's store slots, the prior's count, batch, statistic; confidence_level."""
    var who = String("bootstrap")
    var m = _items(a)
    if m < 1:
        raise Error("ValueError: mojolearn bootstrap: `data` must contain at least one sample.")
    var there = _There(a, q, m)
    var cut = _slices(a, q, m, who, there)
    if q[unsafe_offset=_I_PROGRAM] != 0:
        var made = _program_bootstrap(a, q, f, cut, there)
        _ = len(there.home)  # the arrays brought home, read by the call
        return made
    var code = _statistic(q, f, who)
    var batch = _batch(q, who)
    var r = q[unsafe_offset=_I_R]
    var prior_at = 0
    var p = _prior_values(a, q, cut, r, prior_at)
    var total = p + r
    var two = code == STAT_PEARSON or code == STAT_DIFF_MEANS
    if m > 2:
        raise Error("ValueError: mojolearn bootstrap: data holds " + String(m) + " samples; the named statistics take "
                    + "one sample or two")
    if two and m != 2:
        raise Error("ValueError: mojolearn bootstrap: statistic '" + stat_name(code) + "' takes two samples (x, y), "
                    + "and data holds 1")
    if not two and m != 1:
        raise Error("ValueError: mojolearn bootstrap: statistic '" + stat_name(code) + "' takes one sample, and data "
                    + "holds 2; the two-sample statistics are 'diff_means' and 'pearson'")
    var paired = m == 2 and q[unsafe_offset=_I_PAIRED] != 0
    var nx = cut.sizes[0]
    if paired and nx != cut.sizes[1]:
        raise Error("ValueError: mojolearn bootstrap: When `paired is True`, all samples must have the same "
                    + "length along `axis`")
    var seed = _seed(q, who)
    if there.on:
        return _bootstrap_there(a, q, f, cut, there, code, batch, r, p, prior_at, paired, seed)
    var res = _bootstrap_fields()
    var interval = _f64_at(res.alloc(0, _with_axis(cut.shape, 2)))
    var distribution = res.alloc(1, _with_axis(cut.shape, total))
    var error = _f64_at(res.alloc(2, cut.shape))
    var estimate = _f64_at(res.alloc(3, cut.shape))
    var ordered = res.alloc(4, _with_axis(cut.shape, total))
    var low = _i64_at(res.alloc(5, cut.shape))
    var high = _i64_at(res.alloc(6, cut.shape))
    # the operation's words, the same for every slice
    var block = List[Int]()
    var ints: List[Int]
    if m == 1 or paired:
        # lane doors-device (P1): one 1-D sample's slot in the caller's resident scope (-1 outside one)
        var x_slot = _resident_slot(a, cut.at[0], nx, block) if m == 1 and cut.count == 1 else -1
        ints = [nx, m, code, r, seed, q[unsafe_offset=_I_METHOD], q[unsafe_offset=_I_ALT], q[unsafe_offset=_I_FIRST], x_slot, p, batch]
    else:
        ints = [nx, cut.sizes[1], r, seed, q[unsafe_offset=_I_METHOD], q[unsafe_offset=_I_ALT], q[unsafe_offset=_I_FIRST], -1, -1, p, batch, code]
    var slices = cut.count
    var lanes = _slice_lanes(slices, r, nx + (cut.sizes[1] if m == 2 else 0), batch)
    var refused = List[Int](length=lanes, fill=-1)  # the slice each task was refused at, and the words
    var words = List[String](length=lanes, fill=String(""))
    var holes = List[Int](length=lanes, fill=0)  # whether a task met an interval that is NaN
    var refused_at = Int(refused.unsafe_ptr())
    var words_at = Int(words.unsafe_ptr())
    var holes_at = Int(holes.unsafe_ptr())

    def _lane(t: Int) {imm a, imm f, imm cut, imm ints, imm interval, imm distribution, imm error, imm estimate, imm ordered, imm low,
                       imm high, imm total, imm p, imm prior_at, imm nx, imm m, imm paired, imm slices, imm lanes, imm refused_at,
                       imm words_at, imm holes_at}:
        var s = t
        try:
            var scalars = List[Float64](length=6, fill=0.0)
            var xy = List[Float32](length=2 * nx if paired else 0, fill=Float32(0.0))
            while s < slices:  # driver-loop: over this task's slices (one table call each)
                var x = cut.sample(0, s)
                var dist_at = distribution + 4 * s * total
                var sorted_at = ordered + 4 * s * total
                var prior = prior_at + 4 * s * p if p > 0 else 0
                if paired:
                    _stack_pairs(x, cut.sample(1, s), nx, xy)
                    x = Int(xy.unsafe_ptr())
                if m == 1 or paired:
                    _ = _table(a, _OP_BOOTSTRAP, [x, dist_at, sorted_at, Int(scalars.unsafe_ptr()), prior], ints,
                               [f[unsafe_offset=0], f[unsafe_offset=1]])
                else:
                    _ = _table(a, _OP_BOOTSTRAP_UNPAIRED, [x, cut.sample(1, s), dist_at, sorted_at, Int(scalars.unsafe_ptr()), prior],
                               ints, [f[unsafe_offset=0]])
                # PACK: the door's `_rs_bootstrap_result` fields off the six scalar words
                estimate[unsafe_offset=s] = scalars[0]
                error[unsafe_offset=s] = scalars[1]
                interval[unsafe_offset=2 * s] = scalars[2]
                interval[unsafe_offset=2 * s + 1] = scalars[3]
                low[unsafe_offset=s] = Int64(Int(scalars[4]))
                high[unsafe_offset=s] = Int64(Int(scalars[5]))
                if scalars[2] != scalars[2] or scalars[3] != scalars[3]:
                    WP(unsafe_from_address=holes_at)[unsafe_offset=t] = 1
                s += lanes
            _ = len(xy)  # read through its address above
        except problem:
            _refused_slice(refused_at, words_at, t, s, String(problem))

    if lanes <= 1:
        _lane(0)  # (on the caller: a slice's own resamples are split across the cores, or are the device's)
    else:
        host_parallelize(_lane, lanes)
    _first_refusal(refused, words)
    _ = len(block)  # read through its address above
    _ = len(cut.held)
    _ = len(there.home)
    var undefined = False
    for t in range(lanes):  # small-loop(the tasks)
        undefined = undefined or holes[t] != 0
    if undefined:
        res.notice(MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA, String(_DEGENERATE))
    return res.mint()


def _bootstrap_there(a: WP, q: WP, f: FP, cut: _Slices, mut there: _There, code: Int, batch: Int, r: Int, p: Int, prior: Int,
                     paired: Bool, seed: Int) raises -> Int:
    """`_bootstrap` of a call with a sample on the device (`_There`), once its request is admitted: the same table call a slice, one int
    more, over device addresses. The two distributions stay there; the interval, the error, the estimate and the two orders are host
    numbers, which the call makes of what the table brings home."""
    var m = len(cut.sizes)
    var nx = cut.sizes[0]
    var total = p + r
    var prior_at = there.array(prior, cut.count * p, on_device(q[unsafe_offset=_I_PRIOR_DTYPE])) if p > 0 else 0
    var res = _bootstrap_fields()
    var interval = _f64_at(res.alloc(0, _with_axis(cut.shape, 2)))
    var distribution = there.made.alloc(res, 1, _with_axis(cut.shape, total))
    var error = _f64_at(res.alloc(2, cut.shape))
    var estimate = _f64_at(res.alloc(3, cut.shape))
    var ordered = there.made.alloc(res, 4, _with_axis(cut.shape, total))
    var low = _i64_at(res.alloc(5, cut.shape))
    var high = _i64_at(res.alloc(6, cut.shape))
    var xy = there.made.room(2 * nx) if paired and cut.count > 0 else 0
    var pairs = there.slots.slot(xy, 2 * nx) if xy != 0 else -1
    var scalars = List[Float64](length=6, fill=0.0)
    var undefined = False
    for s in range(cut.count):  # driver-loop: over the slices (one table call each)
        var x = cut.sample(0, s)
        var dist_at = distribution + 4 * s * total
        var sorted_at = ordered + 4 * s * total
        var before = prior_at + 4 * s * p if p > 0 else 0
        if m == 1 or paired:
            var slot = pairs
            if paired:
                there.rows(LR_PAIR, x, xy, nx, 0)
                there.rows(LR_PAIR, cut.sample(1, s), xy, nx, 1)
                x = xy
            else:
                slot = there.slots.slot(x, nx)
            var ints: List[Int] = [nx, m, code, r, seed, q[unsafe_offset=_I_METHOD], q[unsafe_offset=_I_ALT], q[unsafe_offset=_I_FIRST],
                                   slot, p, batch, 1]
            _ = _table(a, _OP_BOOTSTRAP, [x, dist_at, sorted_at, Int(scalars.unsafe_ptr()), before], ints,
                       [f[unsafe_offset=0], f[unsafe_offset=1]])
        else:
            var y = cut.sample(1, s)
            var ints: List[Int] = [nx, cut.sizes[1], r, seed, q[unsafe_offset=_I_METHOD], q[unsafe_offset=_I_ALT], q[unsafe_offset=_I_FIRST],
                                   there.slots.slot(x, nx), there.slots.slot(y, cut.sizes[1]), p, batch, code, 1]
            _ = _table(a, _OP_BOOTSTRAP_UNPAIRED, [x, y, dist_at, sorted_at, Int(scalars.unsafe_ptr()), before], ints, [f[unsafe_offset=0]])
        estimate[unsafe_offset=s] = scalars[0]
        error[unsafe_offset=s] = scalars[1]
        interval[unsafe_offset=2 * s] = scalars[2]
        interval[unsafe_offset=2 * s + 1] = scalars[3]
        low[unsafe_offset=s] = Int64(Int(scalars[4]))
        high[unsafe_offset=s] = Int64(Int(scalars[5]))
        undefined = undefined or scalars[2] != scalars[2] or scalars[3] != scalars[3]
    there.slots.keep()
    if undefined:
        res.notice(MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA, String(_DEGENERATE))
    there.made.give(res)
    return res.mint()


# (lane w602: `_statistic_repr` and `_statistic_is` deleted: the statistic is read by its code, `_statistic`, and
# named in a refusal by `stat_name`; its text is no longer lent.)


def _side_by_side(cut: _Slices, s: Int, mut others: List[Float32]) raises:
    """Slice `s` of the samples after the first one after another, into `others`: the table's operations take the first sample
    and one array beside it. Each is copied once a slice."""
    others.clear()
    for j in range(1, len(cut.sizes)):  # driver-loop: over the samples after the first
        others.extend(Span(unsafe_ptr=f32_ptr(cut.sample(j, s)), length=cut.sizes[j]))


#: what the table is asked of a permutation test: operation 3 with its `split` 0 or 1, operation 2, or one value repeated
comptime _FORM_SAMPLES = 0
comptime _FORM_SPLIT = 1
comptime _FORM_POOL = 2
comptime _FORM_STILL = 3


def _permutation(a: WP, q: WP, f: FP) raises -> Int:
    """scipy.stats.permutation_test (lane w602, T2), into the RESULT it mints (its handle): `data` is a sequence of samples of
    any rank, rearranged along `axis` (`_slices`). SciPy rearranges every slice alike, so each slice's answer is that of the
    call of its 1-D samples with the same seed, one table call a slice: the statistic and the p-value have the slices' shape,
    and the null distribution the rearrangements in front of it, as SciPy's.

    MORE THAN TWO SAMPLES (lane w793) under every type, of a statistic of the first one ('mean', 'std', 'quantile',
    'trimmed_mean'), as SciPy's statistic of that sample among those it is handed: 'independent' the first sample
    against the others pooled, 'samples' a permutation of each place's observations over the samples, 'pairings' no
    order of a sample moves the statistic. A NaN or an infinity goes through the statistic
    (resample_statistics.mojo, DATA THAT ARE NOT FINITE).

    'independent' (table
    operation 2) takes two; 'samples' (operation 3) one (its signs flipped) or two paired ('diff_means' and 'pearson'
    take two; lane w782: every named statistic);
    'pairings' two paired ('pearson', operation 2, lane w777) or one or two of any other statistic, which no order of
    the observations moves: p = 1 without a resampling (lane w782). 'independent' of 'pearson' is operation 3's `split`
    form. When the distinct rearrangements number at most
    n_resamples (and r_first is 0) every one is enumerated, as SciPy's exact test: the operation's last int is their
    count (0: sampled) and replaces n_resamples.

    ORDER of the tables' operation 2: x, y, null, scalars; n_x, n_y, statistic, n_resamples, seed, alternative,
    r_first, x's and y's store slots, the exact count, batch (lane w602a); float q_or_prop. Operation 3: x, y, null, scalars; n, n_y
    (0: one sample), n_resamples, seed, alternative, r_first, x's and y's store slots, the exact count, batch,
    statistic, split (lane w782); float q_or_prop."""
    var who = String("permutation_test")
    var m = _items(a)
    if m < 1:
        raise Error("ValueError: mojolearn permutation_test: `data` must contain at least one sample.")
    var there = _There(a, q, m)
    var cut = _slices(a, q, m, who, there)
    if q[unsafe_offset=_I_PROGRAM] != 0:
        var made = _program_permutation(a, q, f, cut, there)
        _ = len(there.home)  # the arrays brought home, read by the call
        return made
    var code = _statistic(q, f, who)
    var batch = _batch(q, who)
    var r = q[unsafe_offset=_I_R]
    if r <= 0:
        raise Error("ValueError: mojolearn permutation_test: `n_resamples` must be a positive integer.")
    var first = q[unsafe_offset=_I_FIRST]
    var each = 1  # the enumerated rearrangements that leave the first of more than two samples as it is
    var exact = 0
    var nx = cut.sizes[0]
    var ny = 0  # the second operand's length: the second sample's, or the others' together
    for j in range(1, m):  # small-loop(the samples after the first)
        ny += cut.sizes[j]
    var form = _FORM_SAMPLES
    if m > 2 and (code == STAT_DIFF_MEANS or code == STAT_PEARSON):
        raise Error("ValueError: mojolearn permutation_test: statistic '" + stat_name(code) + "' is of two samples, and "
                    + "data holds " + String(m))
    if q[unsafe_offset=_I_PTYPE] == 1:
        var where = String("permutation_test(permutation_type='samples')")
        var one = m == 1
        if one and (code == STAT_DIFF_MEANS or code == STAT_PEARSON):
            raise Error("ValueError: mojolearn " + where + ": statistic '" + stat_name(code) + "' is of two samples, "
                        + "and data holds one")
        for j in range(1, m):  # small-loop(the samples after the first)
            if cut.sizes[j] != nx:
                raise Error("ValueError: mojolearn " + where + ": the " + ("two " if m == 2 else "")
                            + "samples must be PAIRED, the same length; "
                            + "got n_x=" + String(nx) + ", n_y=" + String(cut.sizes[j]))
        exact = exact_sign_count(nx, r, max(m, 2)) if first == 0 else 0
    else:
        var pairings = q[unsafe_offset=_I_PTYPE] == 2
        if m < 2 and not pairings:
            raise Error("ValueError: mojolearn permutation_test: `data` must be a tuple containing at least two "
                        + "samples")
        if m == 1 and (code == STAT_DIFF_MEANS or code == STAT_PEARSON):
            raise Error("ValueError: mojolearn permutation_test(permutation_type='pairings'): statistic '"
                        + stat_name(code) + "' is of two samples, and data holds one")
        for j in range(1, m):  # small-loop(the samples after the first)
            if pairings and nx != cut.sizes[j]:
                raise Error("ValueError: mojolearn permutation_test(permutation_type='pairings'): the " + ("two " if m == 2 else "")
                            + "samples must be PAIRED, the same length; got n_x=" + String(nx) + ", n_y=" + String(cut.sizes[j]))
        # a correlation of a reassignment pairs the two samples as they then stand (lane w782): pearsonr's own refusal
        var split = not pairings and code == STAT_PEARSON
        if split and nx != ny:
            raise Error("ValueError: mojolearn permutation_test: `x` and `y` must have the same length along `axis` for "
                        + "statistic 'pearson'; got n_x=" + String(nx) + ", n_y=" + String(ny))
        if first == 0 and pairings:
            exact = exact_pairing_count(nx, r, m)
        elif first == 0:
            var ways = exact_partitions_count(cut.sizes, r)
            exact = ways[0]
            each = max(ways[1], 1)
        # (a statistic of the first of more than two samples sees who is in it and not how the rest is shared: the rest is
        # one pool)
        form = _FORM_SPLIT if split else (_FORM_STILL if pairings and code != STAT_PEARSON else _FORM_POOL)
    var count = exact if exact > 0 else r
    # the exact test reads no seed (no entropy is drawn for it)
    var seed = _seed(q, who) if exact == 0 else 0
    if there.on:
        return _permutation_there(a, q, f, cut, there, code, batch, count, exact, each, form, ny, seed)
    var res = _permutation_fields()
    var statistic = _f64_at(res.alloc(0, cut.shape))
    var pvalue = _f64_at(res.alloc(1, cut.shape))
    var null_shape: List[Int] = [count]
    null_shape.extend(cut.shape.copy())
    var null_field = res.alloc(2, null_shape)
    var less = _i64_at(res.alloc(3, cut.shape))
    var greater = _i64_at(res.alloc(4, cut.shape))
    # each slice's null values one after another, before they are laid the rearrangements first (one slice: the answer itself)
    var turned = List[Float32](unsafe_uninit_length=count * cut.count if cut.count > 1 else 0)
    var nulls = Int(turned.unsafe_ptr()) if cut.count > 1 else null_field
    # the operation's words, the same for every slice
    var alt = q[unsafe_offset=_I_ALT]
    var ints: List[Int]
    if form == _FORM_POOL:
        ints = [nx, ny, code, count // each, seed, alt, first, -1, -1, exact // each, batch]
    elif form == _FORM_STILL:
        ints = [nx, ny if m == 2 else 0, 1, 0, alt, 0, -1, -1, 0, batch, code, 0]
    else:
        ints = [nx, ny, count, seed, alt, first, -1, -1, exact, batch, code, form]
    var pooled = m > 2 and form != _FORM_STILL
    var slices = cut.count
    var lanes = _slice_lanes(slices, count // each if form != _FORM_STILL else 1, nx + ny, batch)
    var refused = List[Int](length=lanes, fill=-1)  # the slice each task was refused at, and the words
    var words = List[String](length=lanes, fill=String(""))
    var refused_at = Int(refused.unsafe_ptr())
    var words_at = Int(words.unsafe_ptr())

    def _lane(t: Int) {imm a, imm f, imm cut, imm ints, imm statistic, imm pvalue, imm less, imm greater, imm nulls, imm count,
                       imm each, imm m, imm ny, imm form, imm pooled, imm slices, imm lanes, imm refused_at, imm words_at}:
        var s = t
        try:
            var others = List[Float32](capacity=ny if pooled else 0)
            var unread = List[Float32](length=1, fill=0.0)
            var scalars = List[Float64](length=4, fill=0.0)
            while s < slices:  # driver-loop: over this task's slices (one table call each)
                var x = cut.sample(0, s)
                var y = cut.sample(min(m, 2) - 1, s)  # (one sample: the second operand is unread)
                var null_line = nulls + 4 * s * count
                if pooled:
                    _side_by_side(cut, s, others)
                    y = Int(host_list_ptr(others))
                if form == _FORM_STILL:
                    # NO ORDER MOVES IT (lane w782): the statistic of every pairing is the observed one, so SciPy's null
                    # holds `count` copies of it, both counts are whole and the p-value is 1 under every alternative. The
                    # observed value is the 'samples' operation's (one arrangement asked, its null not kept); nothing is
                    # resampled.
                    _ = _table(a, _OP_PERMUTATION_SAMPLES, [x, y, Int(unread.unsafe_ptr()), Int(scalars.unsafe_ptr())], ints,
                               [f[unsafe_offset=1]])
                    var null_at = f32_ptr(null_line)
                    var seen = Float32(scalars[0])
                    for i in range(count):  # native data loop (the output's one value)
                        null_at[unsafe_offset=i] = seen
                    if seen == seen:
                        scalars[1] = 1.0
                        scalars[2] = Float64(count)
                        scalars[3] = Float64(count)
                    else:  # samples whose sums overflow: SciPy's NaN p-value, which no null value reaches
                        scalars[1] = scalars[0]
                        scalars[2] = 0.0
                        scalars[3] = 0.0
                else:
                    _ = _table(a, _OP_PERMUTATION_TEST if form == _FORM_POOL else _OP_PERMUTATION_SAMPLES,
                               [x, y, null_line, Int(scalars.unsafe_ptr())], ints, [f[unsafe_offset=1]])
                    if each > 1:
                        # SciPy's null holds a partition once for each way to share the rest among the other samples, one
                        # after another: the shares, and so the p-value, are the same. From the last value on, each read
                        # before it is written over
                        var null_at = f32_ptr(null_line)
                        for k in range(count - 1, -1, -1):  # native data loop (the output's repeated values)
                            null_at[unsafe_offset=k] = null_at[unsafe_offset=k // each]
                        scalars[2] *= Float64(each)
                        scalars[3] *= Float64(each)
                # PACK: the door's `_rs_permutation_result` fields
                statistic[unsafe_offset=s] = scalars[0]
                pvalue[unsafe_offset=s] = scalars[1]
                less[unsafe_offset=s] = Int64(Int(scalars[2]))
                greater[unsafe_offset=s] = Int64(Int(scalars[3]))
                s += lanes
            _ = len(unread)  # read through their addresses above
            _ = len(others)
        except problem:
            _refused_slice(refused_at, words_at, t, s, String(problem))

    if lanes <= 1:
        _lane(0)  # (on the caller: a slice's own rearrangements are split across the cores, or are the device's)
    else:
        host_parallelize(_lane, lanes)
    _first_refusal(refused, words)
    _ = len(cut.held)
    _ = len(there.home)
    if slices > 1:
        _nulls_first(nulls, null_field, count, slices)
    _ = len(turned)
    return res.mint()


def _permutation_there(a: WP, q: WP, f: FP, cut: _Slices, mut there: _There, code: Int, batch: Int, count: Int, exact: Int, each: Int,
                       form: Int, ny: Int, seed: Int) raises -> Int:
    """`_permutation` of a call with a sample on the device (`_There`), once its request is admitted: the same table call a slice, one
    int more, over device addresses. The null distribution stays there; the statistic, the p-value and the two counts are host numbers,
    which the call makes of what the table brings home."""
    var m = len(cut.sizes)
    var nx = cut.sizes[0]
    var slices = cut.count
    var alt = q[unsafe_offset=_I_ALT]
    var first = q[unsafe_offset=_I_FIRST]
    var res = _permutation_fields()
    var statistic = _f64_at(res.alloc(0, cut.shape))
    var pvalue = _f64_at(res.alloc(1, cut.shape))
    var null_shape: List[Int] = [count]
    null_shape.extend(cut.shape.copy())
    var null_field = there.made.alloc(res, 2, null_shape)
    var less = _i64_at(res.alloc(3, cut.shape))
    var greater = _i64_at(res.alloc(4, cut.shape))
    var nulls = null_field if slices == 1 else (there.made.room(count * slices) if slices > 0 else 0)
    var pooled = m > 2 and form != _FORM_STILL
    var others = there.made.room(ny) if pooled and slices > 0 else 0
    var beside = there.slots.slot(others, ny) if others != 0 else -1
    # the null of the distinct splits, before each is repeated, or the one value a constant statistic's call writes
    var own = count // each if each > 1 else 1
    var shares = there.made.room(own) if (each > 1 or form == _FORM_STILL) and slices > 0 else 0
    var scalars = List[Float64](length=4, fill=0.0)
    for s in range(slices):  # driver-loop: over the slices (one table call each)
        var x = cut.sample(0, s)
        var y = cut.sample(min(m, 2) - 1, s)  # (one sample: the second operand is unread)
        var null_line = nulls + 4 * s * count
        var y_slot = beside
        if pooled:
            var at = others
            for j in range(1, m):  # driver-loop: over the samples after the first
                there.rows(LR_COPY, cut.sample(j, s), at, cut.sizes[j])
                at += 4 * cut.sizes[j]
            y = others
        elif m >= 2:
            y_slot = there.slots.slot(y, cut.sizes[1])
        var x_slot = there.slots.slot(x, nx)
        if form == _FORM_STILL:
            # (`_permutation`: no order moves the statistic)
            var ints: List[Int] = [nx, ny if m == 2 else 0, 1, 0, alt, 0, x_slot, y_slot, 0, batch, code, 0, 1]
            _ = _table(a, _OP_PERMUTATION_SAMPLES, [x, y, shares, Int(scalars.unsafe_ptr())], ints, [f[unsafe_offset=1]])
            there.fill(null_line, count, scalars[0])
            var whole = scalars[0] == scalars[0]
            scalars[1] = 1.0 if whole else scalars[0]
            scalars[2] = Float64(count) if whole else 0.0
            scalars[3] = scalars[2]
        else:
            var ints: List[Int]
            if form == _FORM_POOL:
                ints = [nx, ny, code, count // each, seed, alt, first, x_slot, y_slot, exact // each, batch, 1]
            else:
                ints = [nx, ny, count, seed, alt, first, x_slot, y_slot, exact, batch, code, form, 1]
            _ = _table(a, _OP_PERMUTATION_TEST if form == _FORM_POOL else _OP_PERMUTATION_SAMPLES,
                       [x, y, shares if each > 1 else null_line, Int(scalars.unsafe_ptr())], ints, [f[unsafe_offset=1]])
            if each > 1:
                there.rows(LR_REPEAT, shares, null_line, count, each)
                scalars[2] *= Float64(each)
                scalars[3] *= Float64(each)
        statistic[unsafe_offset=s] = scalars[0]
        pvalue[unsafe_offset=s] = scalars[1]
        less[unsafe_offset=s] = Int64(Int(scalars[2]))
        greater[unsafe_offset=s] = Int64(Int(scalars[3]))
    there.slots.keep()
    if slices > 1:
        there.rows(LR_TURN, nulls, null_field, count * slices, slices, count)
    if slices > 0:
        there.finished(null_field, count * slices)
    there.made.give(res)
    return res.mint()


def _nulls_first(nulls: Int, field: Int, count: Int, slices: Int) raises:
    """The `count` float32 null values of each of the `slices` slices at `nulls`, laid the rearrangements first at `field`:
    one pass over the host's cores."""
    var src = f32_ptr(nulls)
    var dst = f32_ptr(field)

    def line(k: Int) {imm src, imm dst, imm count, imm slices}:
        for s in range(slices):  # rearrangement k's values
            dst.unsafe_store(k * slices + s, src[unsafe_offset=s * count + k])

    host_items(line, count, 2 * count * slices)


# ---------------------------------------------------------------- a statistic of the caller's own (lane w1287)


def _program_admitted(q: WP, f: FP, who: String) raises -> Int:
    """The handle of the UserObjective given for `statistic`; what names a statistic of the table's own, or spreads its replicates over
    several devices, is refused beside one."""
    if f[unsafe_offset=1] != 0.5:
        raise Error("ValueError: mojolearn " + who + ": q_or_prop is a parameter of the statistics 'quantile' and "
                    + "'trimmed_mean', not of a saved program")
    if q[unsafe_offset=_I_DEVICES] > 1:
        raise Error("ValueError: mojolearn " + who + ": devices spreads the resamples of a named statistic; a saved program "
                    + "runs on one device: pass devices=None")
    return q[unsafe_offset=_I_PROGRAM]


def _program_bootstrap(a: WP, q: WP, f: FP, cut: _Slices, mut there: _There) raises -> Int:
    """`_bootstrap` of a saved program's statistic, of any number of samples: table operation 12 a slice (resample/
    program_statistic.mojo), one after another, for the resamples of each already fill the cores or the device. With a sample on the
    device (`_There`) the operation reads the slices there and leaves the two distributions there."""
    var who = String("bootstrap")
    var program = _program_admitted(q, f, who)
    var batch = _batch(q, who)
    var drawn = q[unsafe_offset=_I_R]
    var prior_at = 0
    var p = _prior_values(a, q, cut, drawn, prior_at)
    var m = len(cut.sizes)
    var paired = m > 1 and q[unsafe_offset=_I_PAIRED] != 0
    var total = p + drawn
    for j in range(m):  # driver-loop: over the samples
        if paired and cut.sizes[j] != cut.sizes[0]:
            raise Error("ValueError: mojolearn bootstrap: When `paired is True`, all samples must have the same "
                        + "length along `axis`")
        # (samples on the device are scanned there, by the operation)
        if not there.on and not host_all_finite_f32(f32_ptr(cut.at[j]), cut.count * cut.sizes[j]):
            raise Error("ValueError: mojolearn bootstrap: sample " + String(j) + " contains NaN or infinity; every value of the "
                        + "samples must be finite.")
    if there.on and p > 0:
        prior_at = there.array(prior_at, cut.count * p, on_device(q[unsafe_offset=_I_PRIOR_DTYPE]))
    var res = _bootstrap_fields()
    # (`there.made.alloc` is `res.alloc` in a call over host arrays)
    var interval = _f64_at(res.alloc(0, _with_axis(cut.shape, 2)))
    var distribution = there.made.alloc(res, 1, _with_axis(cut.shape, total))
    var error = _f64_at(res.alloc(2, cut.shape))
    var estimate = _f64_at(res.alloc(3, cut.shape))
    var ordered = there.made.alloc(res, 4, _with_axis(cut.shape, total))
    var low = _i64_at(res.alloc(5, cut.shape))
    var high = _i64_at(res.alloc(6, cut.shape))
    var ints: List[Int] = [program, m, 1 if paired else 0, drawn, _seed(q, who), q[unsafe_offset=_I_METHOD], q[unsafe_offset=_I_ALT],
                           q[unsafe_offset=_I_FIRST], p, batch]
    ints.extend(cut.sizes.copy())
    if there.on:
        ints.append(1)
    var undefined = False
    var scalars = List[Float64](length=6, fill=0.0)
    for s in range(cut.count):  # driver-loop: over the slices (one table call each)
        var addresses = List[Int]()
        for j in range(m):  # small-loop(the samples)
            addresses.append(cut.sample(j, s))
        addresses.append(distribution + 4 * s * total)
        addresses.append(ordered + 4 * s * total)
        addresses.append(Int(scalars.unsafe_ptr()))
        addresses.append(prior_at + 4 * s * p if p > 0 else 0)
        _ = _table(a, _OP_PROGRAM_BOOTSTRAP, addresses, ints, [f[unsafe_offset=0]])
        estimate[unsafe_offset=s] = scalars[0]
        error[unsafe_offset=s] = scalars[1]
        interval[unsafe_offset=2 * s] = scalars[2]
        interval[unsafe_offset=2 * s + 1] = scalars[3]
        low[unsafe_offset=s] = Int64(Int(scalars[4]))
        high[unsafe_offset=s] = Int64(Int(scalars[5]))
        undefined = undefined or scalars[2] != scalars[2] or scalars[3] != scalars[3]
    _ = len(cut.held)  # the slices laid anew, read through their addresses above
    if undefined:
        res.notice(MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA, String(_DEGENERATE))
    there.made.give(res)
    return res.mint()


def _program_permutation(a: WP, q: WP, f: FP, cut: _Slices, mut there: _There) raises -> Int:
    """`_permutation` of a saved program's statistic, of any number of samples: table operation 13 a slice. Every sample is rearranged as
    SciPy rearranges it, the order of its observations included, for the program may read it. With a sample on the device (`_There`) the
    operation reads the slices there and leaves the null distribution there."""
    var who = String("permutation_test")
    var program = _program_admitted(q, f, who)
    var batch = _batch(q, who)
    var r = q[unsafe_offset=_I_R]
    if r <= 0:
        raise Error("ValueError: mojolearn permutation_test: `n_resamples` must be a positive integer.")
    var first = q[unsafe_offset=_I_FIRST]
    var kind = q[unsafe_offset=_I_PTYPE]
    var m = len(cut.sizes)
    var n = cut.sizes[0]
    if kind == 0 and m < 2:
        raise Error("ValueError: mojolearn permutation_test: `data` must be a tuple containing at least two samples")
    for j in range(1, m):  # small-loop(the samples after the first)
        if kind != 0 and cut.sizes[j] != n:
            raise Error("ValueError: mojolearn permutation_test(permutation_type='" + ("samples" if kind == 1 else "pairings")
                        + "'): the samples must be PAIRED, the same length; got n_x=" + String(n) + ", n_y=" + String(cut.sizes[j]))
    var exact = 0
    if first == 0:
        if kind == 1:
            exact = exact_sign_count(n, r, max(m, 2))
        elif kind == 2:
            exact = exact_pairing_count(n, r, m)
        else:
            exact = exact_partitions_count(cut.sizes, r)[0]
    var count = exact if exact > 0 else r
    var res = _permutation_fields()
    var statistic = _f64_at(res.alloc(0, cut.shape))
    var pvalue = _f64_at(res.alloc(1, cut.shape))
    var null_shape: List[Int] = [count]
    null_shape.extend(cut.shape.copy())
    var null_field = there.made.alloc(res, 2, null_shape)  # (`res.alloc` in a call over host arrays)
    var less = _i64_at(res.alloc(3, cut.shape))
    var greater = _i64_at(res.alloc(4, cut.shape))
    var turned = List[Float32](unsafe_uninit_length=count * cut.count if cut.count > 1 and not there.on else 0)
    var nulls = null_field
    if cut.count > 1:
        nulls = there.made.room(count * cut.count) if there.on else Int(turned.unsafe_ptr())
    # (the exact test reads no seed: no entropy is drawn for it)
    var ints: List[Int] = [program, m, kind, count, _seed(q, who) if exact == 0 else 0, q[unsafe_offset=_I_ALT], first,
                           1 if exact > 0 else 0, batch]
    ints.extend(cut.sizes.copy())
    if there.on:
        ints.append(1)
    var scalars = List[Float64](length=4, fill=0.0)
    for s in range(cut.count):  # driver-loop: over the slices (one table call each)
        var addresses = List[Int]()
        for j in range(m):  # small-loop(the samples)
            addresses.append(cut.sample(j, s))
        addresses.append(nulls + 4 * s * count)
        addresses.append(Int(scalars.unsafe_ptr()))
        _ = _table(a, _OP_PROGRAM_PERMUTATION, addresses, ints, List[Float64]())
        statistic[unsafe_offset=s] = scalars[0]
        pvalue[unsafe_offset=s] = scalars[1]
        less[unsafe_offset=s] = Int64(Int(scalars[2]))
        greater[unsafe_offset=s] = Int64(Int(scalars[3]))
    _ = len(cut.held)  # the slices laid anew, read through their addresses above
    if cut.count > 1 and there.on:
        there.rows(LR_TURN, nulls, null_field, count * cut.count, cut.count, count)
        there.finished(null_field, count * cut.count)
    elif cut.count > 1:
        _nulls_first(nulls, null_field, count, cut.count)
    _ = len(turned)
    there.made.give(res)
    return res.mint()


def _monte_carlo(a: WP, q: WP) raises:
    """The door's `_rs_monte_carlo`: two corners of 2 values each, rounded to float32 (`_rs_corner`), then table
    operation 5."""
    var n_lo = q[unsafe_offset=_I_LOWER]
    var n_hi = q[unsafe_offset=_I_UPPER]
    if n_lo != 2 or n_hi != 2:
        raise Error("mojolearn monte_carlo_integrate: lower and upper must each hold 2 values (MC_DIMS), got "
                    + String(n_lo) + " and " + String(n_hi))
    var lo = List[Float32](length=2, fill=0.0)
    var hi = List[Float32](length=2, fill=0.0)
    var lp = _f64_at(a[unsafe_offset=_A_LOWER])
    var hp = _f64_at(a[unsafe_offset=_A_UPPER])
    for i in range(2):  # small-loop(the box's two dimensions)
        lo[i] = lp[unsafe_offset=i].cast[DType.float32]()
        hi[i] = hp[unsafe_offset=i].cast[DType.float32]()
    var scalars = List[Float64](length=4, fill=0.0)
    var ints: List[Int] = [q[unsafe_offset=_I_CODE], q[unsafe_offset=_I_R], q[unsafe_offset=_I_SEED], q[unsafe_offset=_I_FIRST]]
    _ = _table(a, _OP_MONTE_CARLO, [Int(lo.unsafe_ptr()), Int(hi.unsafe_ptr()), Int(scalars.unsafe_ptr())], ints,
               List[Float64]())
    for k in range(4):  # small-loop(the four result fields: integral, mean, volume, closed_form)
        _f64_at(_out(a, k))[] = scalars[k]
    _ = len(lo)  # read through their addresses above
    _ = len(hi)
    _ = len(scalars)


def _indices(a: WP, q: WP) raises -> Int:
    """The door's `rs_indices`: n, n_samples (None: n), replace, the seed; table operation 4 into the RESULT's one field, which
    is device memory for a session on a device that keeps its answers (int _I_KEEP; lane w1327). resample_indices and
    utils.random.sample_without_replacement: the one field's name is the operation's (int _I_POPULATION)."""
    var n = q[unsafe_offset=_I_N]
    var count = n if q[unsafe_offset=_I_COUNT] == RS_FN_NONE else q[unsafe_offset=_I_COUNT]
    var ints: List[Int] = [n, count, 1 if q[unsafe_offset=_I_REPLACE] != 0 else 0, q[unsafe_offset=_I_SEED]]
    var res = FnResult([String("out") if q[unsafe_offset=_I_POPULATION] != 0 else String("indices")], [MEMBER_I32])
    var there = LentAnswers(q[unsafe_offset=_I_KEEP] != 0)
    if there.there:
        ints.append(1)  # the output's address is device memory, on the session's queue
    _ = _table(a, _OP_RESAMPLE_INDICES, [there.alloc(res, 0, [max(count, 0)])], ints, List[Float64]())
    there.give(res)
    return res.mint()


def _element_bytes(dtype: Int) raises -> Int:
    """Bytes of one element of a list item's MEMBER dtype (lane doors-data P6: every dtype the call takes as given; the
    rows are moved as bytes, so no value is converted and the output keeps the item's dtype)."""
    var d = dtype & 255
    if d == MEMBER_F32 or d == MEMBER_I32 or d == 9:  # U32
        return 4
    if d == MEMBER_F64 or d == MEMBER_I64 or d == 19 or d == 11 or d == 15:  # U64, C64, DATETIME_NS
        return 8
    if d == 20 or d == 23:  # lane w8-core: DATETIME / TIMEDELTA ticks of their own unit
        return 8
    if d == 4 or d == 10 or d == 16:  # U8, I8, BOOL
        return 1
    if d == 6 or d == 7 or d == 17 or d == 18:  # F16, BF16, I16, U16
        return 2
    if d == 12:  # C128
        return 16
    raise Error("RuntimeError: resample function entry: an array of MEMBER dtype " + String(dtype))


def _gather_rows(src: Int, row_bytes: Int, idx: List[Int32], count: Int, dst: Int):
    """The door's fallback gather (`ResampleRows.take`) of one array whose word index would pass int32 on the device:
    row idx[i] of `src` into row i of `dst`, bytes as given, the rows split across the host cores."""
    var units = host_predict_task_count_work(count, count * row_bytes)
    if units < 1:
        units = 1
    var chunk = host_predict_chunk(count, units)
    var ip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(idx.unsafe_ptr()))

    def rows(unit: Int) {imm chunk, imm count, imm ip, imm src, imm dst, imm row_bytes}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's drawn rows: one copy a row
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst + i * row_bytes),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src + Int(ip[unsafe_offset=i]) * row_bytes),
                          count=row_bytes)

    host_parallelize(rows, units)
    _ = len(idx)  # read through `ip` above


struct _LentRows(Movable):
    """The slots of the column's resample store over the arrays a caller lent on the device (table operation 10; lane
    w923), each ended when this value goes, which its holder names after operation 8 has returned."""
    var table: Int
    var ids: List[Int]

    def __init__(out self, a: WP):
        self.table = a[unsafe_offset=_A_TABLE]
        self.ids = List[Int]()

    def _ask(self, addresses: List[Int], words: Int, slot: Int) raises -> Int:
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=self.table)[unsafe_offset=0]
        return entry_ref_call(EntryRef(call, 0), _OP_LENT_SLOT, addresses, [words, slot], List[Float64]())

    def slot(mut self, address: Int, words: Int) raises -> Int:
        self.ids.append(self._ask([address], words, 0))
        return self.ids[len(self.ids) - 1]

    def keep(self):
        """Named after the run that reads the slots."""
        pass

    def __deinit__(deinit self):
        for k in range(len(self.ids)):  # small-loop(the call's lent arrays)
            try:
                _ = self._ask([0], 0, self.ids[k])
            except:
                pass  # (a slot already ended: nothing of the caller's is touched)


def _resample(a: WP, q: WP) raises -> Int:
    """`resample_rows_operation` (bindings/resample_rows_operation_pyapi_pack.mojo) over THE ARRAY LIST (module
    note): no array, nothing (Python returns None); every array has the n rows of item 0 (the call refused a mismatch in
    the door's words); the size refusal of the table's operation 4 when the count is negative or exceeds n without
    replacement; then ONE operation 8 that draws the rows once and moves every array's rows, bytes as given, into its
    output (`resample_rows_run`). The rows drawn go to out 2 (0 for the door's empty outputs). Answers the result word:
    RS_FN_ROWS_ON_HOST when a GPU library moved an array's rows on the CPU (the schema's notice), else 0."""
    var drawn = _i64_at(_out(a, 2))
    drawn[] = 0
    var m = _items(a)
    if m < 1:
        return 0
    var first = _item(a, 0, RS_FN_ITEM_WORDS_RESAMPLE)
    var n = Int(first[unsafe_offset=RS_FN_ITEM_WORDS_RESAMPLE - 1])
    var count = n if q[unsafe_offset=_I_COUNT] == RS_FN_NONE else q[unsafe_offset=_I_COUNT]
    var replace = 1 if q[unsafe_offset=_I_REPLACE] != 0 else 0
    if count < 0 or (replace == 0 and count > n):
        # the door preserves the table's own size refusal (bindings/resample_rows_operation_pyapi_pack.mojo:64-67)
        var idx = List[Int32](length=max(count, 1), fill=0)
        _ = _table(a, _OP_RESAMPLE_INDICES, [Int(idx.unsafe_ptr())], [n, count, replace, q[unsafe_offset=_I_SEED]], List[Float64]())
        _ = len(idx)
    if n <= 0 or count <= 0:
        return 0  # the empty outputs, as the door's (no rows to gather)
    # a draw by classes or by weights (scikit-learn's `stratify`, `sample_weight`): operation 11, whose second address and
    # third and fifth ints say how; its arrays' words follow as operation 8's
    var codes = List[Int32]()
    var rule = 0
    var mode = replace
    var classes = 0
    var wide = LentWide(Int(a), RS_FN_ADDRESSES, Int(q), RS_FN_INTS)
    if a[unsafe_offset=_A_SAMPLE_WEIGHT] != 0:
        if replace == 0:
            raise Error("NotImplementedError: Resampling with sample_weight is only implemented for replace=True.")
        if a[unsafe_offset=_A_STRATIFY] != 0:
            raise Error("NotImplementedError: Resampling with sample_weight is only implemented for stratify=None.")
        if q[unsafe_offset=_I_WEIGHTS] != n:
            raise Error("ValueError: sample_weight.shape == (" + String(q[unsafe_offset=_I_WEIGHTS]) + ",), expected ("
                        + String(n) + ",)!")
        mode = DRAWN_WEIGHTED
        if on_device(q[unsafe_offset=_I_WEIGHTS_DTYPE]):
            wide.array(_A_SAMPLE_WEIGHT, _I_WEIGHTS_DTYPE, n)
            mode |= DRAWN_LENT
        rule = WP(unsafe_from_address=wide.aa)[unsafe_offset=_A_SAMPLE_WEIGHT]
    elif a[unsafe_offset=_A_STRATIFY] != 0:
        if q[unsafe_offset=_I_STRATIFY] != n:
            raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(n) + ", "
                        + String(q[unsafe_offset=_I_STRATIFY]) + "]")
        classes = stratify_codes(a[unsafe_offset=_A_STRATIFY], n, q[unsafe_offset=_I_STRATIFY_COLS],
                                 q[unsafe_offset=_I_STRATIFY_DTYPE], codes)
        rule = Int(codes.unsafe_ptr())
        mode = DRAWN_STRATIFIED | replace
    var lent = _LentRows(a)
    # operation 8: a[0] the row numbers (wanted only for a fallback array), then (source, output) per array; ints n,
    # n_samples, replace, seed, then (row words, store slot -1) per array: 0 words leaves that array to the fallback
    var addresses: List[Int] = [0]
    var ints: List[Int] = [n, count, mode, q[unsafe_offset=_I_SEED]]
    if rule != 0:
        addresses.append(rule)
        ints.append(classes)
    var head = len(ints)  # the words before the arrays'
    var fallback = False
    var blocks = List[List[Int]]()  # lane doors-device (P1): each array's scope words, alive through the table call
    var starts = List[List[Int]]()  # lane caps2-core: each TEXT array's value starts (empty for every other array)
    for i in range(m):  # driver-loop: over the caller's arrays (a handful): their words, once per call
        var w = _item(a, i, RS_FN_ITEM_WORDS_RESAMPLE)
        if (Int(w[unsafe_offset=2]) & 255) == _RS_TEXT:
            # lane caps2-core (the old door's object / text column, e8b04101e1^ bindings/resample_pandas_pyapi_door.mojo):
            # a TEXT array [values, bytes] (cols its bytes) is gathered here as values of their own widths
            # (core/text_values.mojo, across the cores) after the table draws the rows: 0 words, the fallback's row
            # numbers. Its values are split once now, so a malformed array is refused before any draw
            starts.append(text_value_starts("resample's array " + String(i), Int(w[unsafe_offset=0]), Int(w[unsafe_offset=1]), n))
            addresses.append(Int(w[unsafe_offset=0]))
            addresses.append(Int(w[unsafe_offset=_RS_OUT]))
            ints.append(0)
            ints.append(-1)
            blocks.append(List[Int]())
            fallback = True
            continue
        starts.append(List[Int]())
        var cols = Int(w[unsafe_offset=1]) if Int(w[unsafe_offset=1]) > 0 else 1
        if Int(w[unsafe_offset=_RS_CAP]) < count * cols:
            raise Error("RuntimeError: resample function entry: output " + String(i) + " holds "
                        + String(Int(w[unsafe_offset=_RS_CAP])) + " elements, " + String(count * cols) + " are needed")
        # lane doors-data P6 (the deleted doors resample_rows_pyapi_door.mojo:85 and resample_pandas_pyapi_door.mojo:
        # any dtype): a row of 4-byte words goes to the table's gather; a row of another byte count (uint8, bool,
        # float16, int16 columns of an odd width) is gathered here as bytes (`_gather_rows`), as an over-wide array is
        var row_bytes = cols * _element_bytes(Int(w[unsafe_offset=2]))
        var words = row_bytes // 4 if row_bytes % 4 == 0 else 0
        if words == 0 or n > _INT32_MAX // words or count > _INT32_MAX // words:
            if on_device(Int(w[unsafe_offset=2])):
                raise Error("ValueError: mojolearn resample: array " + String(i) + " on a device holds more than "
                            + String(_INT32_MAX) + " 4-byte words; give a host array")
            words = 0  # the device kernels index words with int32: the door gathers this array itself
            fallback = True
        addresses.append(Int(w[unsafe_offset=0]))
        addresses.append(Int(w[unsafe_offset=_RS_OUT]))
        ints.append(words)
        # the array's slot in the caller's resident scope (read in place by operation 8), -1 outside one; a lent array's own
        var block = List[Int]()
        if on_device(Int(w[unsafe_offset=2])):
            ints.append(lent.slot(Int(w[unsafe_offset=0]), n * words))
        else:
            ints.append(_resident_slot(a, Int(w[unsafe_offset=0]), n * words, block) if words > 0 else -1)
        blocks.append(block^)
    var idx = List[Int32](length=count if fallback else 1, fill=0)
    if fallback:
        addresses[0] = Int(idx.unsafe_ptr())
    _ = _table(a, _OP_RESAMPLE_ROWS if rule == 0 else _OP_DRAWN_ROWS, addresses, ints, List[Float64]())
    _ = len(codes)  # read through `rule` above
    wide.keep()
    lent.keep()
    _ = len(blocks)
    if fallback:
        for i in range(m):  # driver-loop: over the caller's arrays whose words passed int32 (each gathered in parallel)
            if ints[head + 2 * i] == 0:
                var w = _item(a, i, RS_FN_ITEM_WORDS_RESAMPLE)
                if (Int(w[unsafe_offset=2]) & 255) == _RS_TEXT:
                    # the drawn rows' values in the drawn order; the bytes written go back into the output's capacity
                    # word, which the call reads for the field (core/function_call.mojo `item_used`)
                    var used = text_gather("resample's array " + String(i), Int(w[unsafe_offset=0]), starts[i], n,
                                           Int(idx.unsafe_ptr()), count, Int(w[unsafe_offset=_RS_OUT]), Int(w[unsafe_offset=_RS_CAP]))
                    w[unsafe_offset=_RS_CAP] = Int64(used)
                    continue
                var cols = Int(w[unsafe_offset=1]) if Int(w[unsafe_offset=1]) > 0 else 1
                _gather_rows(Int(w[unsafe_offset=0]), cols * _element_bytes(Int(w[unsafe_offset=2])), idx, count, Int(w[unsafe_offset=_RS_OUT]))
    _ = len(idx)  # written through its address by the table above
    _ = len(starts)
    drawn[] = Int64(count)
    comptime if HOST_RAN_REPORTS:
        return RS_FN_ROWS_ON_HOST if fallback else 0
    else:
        return 0


def _devices_enter(words: Int, count: Int) raises -> Bool:
    """`devices=` (lane w520-d2, NO_DUPLICATES P2; was parallel_classical.bootstrap, permutation_test and
    monte_carlo_integrate, the deleted parallel/parallel_classical_fn_entry.mojo `parallel_resample_fn_entry_v1`, which
    ran this entry under the plan): the device list bound to the calling thread (core/device_plan.mojo, the cooperative
    families) around the run, so the device kernels spread the replicates over the devices (resample/multi_gpu.mojo:
    the same counter-based stream and fold order, the one-device bits); True when bound. None (no words): one device,
    as before. The CPU library: `devices` does not apply (its host route already splits the replicates over the cores
    with the same bits), nothing is read. Once per call: k words, one bind."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = words
        _ = count
        return False
    else:
        if words == 0 or count <= 0:
            return False
        var given = List[Float64](capacity=count)
        var src = FP(unsafe_from_address=words)
        for k in range(count):  # small-loop(the selected device indices, once per call)
            given.append(src[unsafe_offset=k])
        var devices = pc_devices_admit(given)
        comptime if MEMBER_ROUTE_VENDOR == VENDOR_METAL:
            # (0,), or device 0 once per rank on the thread of the verify's multi-driver check
            if not plan_one_gpu_admits(devices):
                raise Error(PLAN_VENDOR_REFUSAL)
        if len(devices) == 1:
            # lane w520-d2a (ONE DEVICE, core/member_devices.mojo `_one_device`): one device binds no plan; the run is
            # the devices=None run, instruction for instruction. Device 0 only: another single device is refused
            if devices[0] != 0:
                raise Error("ValueError: devices=[" + String(devices[0]) + "] names one device other than 0; one "
                    + "device runs on device 0: pass devices=None (or [0]), or list several devices")
            return False
        device_plan_enter(devices, DEVICE_PLAN_WORKER)
        return True


def resample_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                         ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != RS_FN_ADDRESSES or np != RS_FN_INTS or nf != RS_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: resample function entry: the request layout differs")
        if operation < 0 or operation >= RS_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown resample function " + String(operation))
        var a = WP(unsafe_from_address=aa)
        var q = WP(unsafe_from_address=pp)
        var f = FP(unsafe_from_address=ff)
        if not a[unsafe_offset=_A_TABLE]:
            raise Error("RuntimeError: resample function entry: the request layout differs")
        var bound = _devices_enter(a[unsafe_offset=_A_DEVICES], q[unsafe_offset=_I_DEVICES])
        var word = 0
        try:
            if operation == RS_FN_BOOTSTRAP:
                word = _bootstrap(a, q, f)
            elif operation == RS_FN_PERMUTATION:
                word = _permutation(a, q, f)
            elif operation == RS_FN_MONTE_CARLO:
                _monte_carlo(a, q)
            elif operation == RS_FN_INDICES:
                word = _indices(a, q)
            else:
                word = _resample(a, q)
        finally:
            if bound:
                device_plan_exit()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
