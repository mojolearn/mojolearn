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
`data` is a sequence of 1-D samples (the array list), the statistic is chosen by its code (STATISTICS), `rng` None
is the fixed seed of core/seed_none.mojo (the samplers' group; SciPy's None draws a new seed), `axis` is 0 or -1,
bootstrap's `bootstrap_result` (address 1, its length at int 2) is the previous bootstrap distribution the new resamples
follow, and permutation_test enumerates every distinct rearrangement (SciPy's exact test) when they number at most
n_resamples (`exact_partitions_count`, `exact_sign_count`: once per call, here, before any table call). The counts of the
two variable-length outputs (the bootstrap distribution, the null distribution) go to the hidden output at address 14.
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
output (resample: one, `resampled`; bootstrap: none), then its rows. bootstrap's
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
    13 `devices` (float64 words; their count in ints 29; 0 None: lane w520-d2, `_devices_enter`), 14 output 7 (the
    hidden count of bootstrap's distributions / permutation_test's null distribution)
  ints (RS_FN_INTS):
    0 reserved; 1 random_state given (0: None; lane w602a, stats.*); 2 bootstrap_result's length; 3 random_state
    (stats.*: SciPy 1.18's legacy rng); 4 statistic / integrand code; 5 n_resamples / n_samples
    (mc); 6 rng / random_state; 7 method; 8 alternative; 9 r_first / i_first; 10 paired; 11 permutation_type
    (0 independent, 1 samples, 2 pairings); 12 13 lower / upper counts; 14 n (resample_indices); 15 n_samples (None: RS_FN_NONE);
    16 replace; 17 .. 23 the capacities of outputs 0 .. 6; 24 the constant 2; 25 rng given (0: None); 26 axis;
    27 batch (stats.*; lane w602a); 28 batch given (0: None); 29 the count of `devices` (0: None)
  floats (RS_FN_FLOATS): 0 confidence_level, 1 q_or_prop
  outputs: bootstrap point_estimate, bootstrap_distribution (float32, bootstrap_result's values then n_resamples),
  sorted_distribution, standard_error, confidence_interval (low, high), order_low, order_high, and their count (out 7);
  permutation_test statistic, null_distribution (float32), pvalue, count_less, count_greater, and the null's count
  (out 7); monte_carlo_integrate integral, mean, volume, closed_form; resample_indices the indices (int32); resample:
  each item's rows in its own output (the list table) and the rows drawn (out 2, hidden: 0 for the empty outputs).
THE RESULT: 0. A refusal is the native error sink's text: the door's words, or the table's own (the same table).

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
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from core.host_predict_threads import host_list_ptr, host_predict_task_count_work, host_predict_chunk
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.resident_scope import resident_scope_block  # lane doors-device (P1): inputs kept in the caller's scope
# lane caps2-core: a TEXT array of resample's list, gathered as values of their own widths
from core.text_values import text_value_starts, text_gather
# lane w520-d2 (NO_DUPLICATES P2): `devices=` of the three replicate functions
from core.device_plan import device_plan_enter, device_plan_exit, DEVICE_PLAN_WORKER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from core.device_route import VENDOR_METAL
from core.device_write import on_device
from core.host_ran import HOST_RAN_REPORTS
from parallel.parallel_plan_run import PLAN_VENDOR_REFUSAL, plan_one_gpu_admits
from parallel.parallel_classical_plan import pc_devices_admit
# lane w602 (T2): rng=None is the samplers' group (the fixed seed at each call); the exact test's
# counts and the statistic names / sample counts
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from resample.draw_cells import DRAWN_STRATIFIED, DRAWN_WEIGHTED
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
#: `_resample`'s result word: a GPU library moved an array's rows on the CPU (core/host_ran.mojo; the notice's text is the
#: schema's: core/schema/functions/resample.json and utils.json, output "ran")
comptime RS_FN_ROWS_ON_HOST = 1

comptime _A_X = 0
comptime _A_PRIOR = 1  # lane w602: bootstrap's bootstrap_result (float32; 0: None)
comptime _A_LOWER = 2
comptime _A_UPPER = 3
comptime _A_OUT = 4
comptime _A_TABLE = 11
comptime _A_COUNT_OUT = 14  # lane w602: output 7, the hidden count of the variable-length outputs
comptime _I_PRIOR = 2  # lane w602: bootstrap_result's length (0: None)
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
comptime _I_CAP = 17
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

comptime WP = MutPointer[Int, MutUntrackedOrigin]
comptime FP = MutPointer[Float64, MutUntrackedOrigin]
comptime I64P = MutPointer[Int64, MutUntrackedOrigin]

#: THE ARRAY LIST's table (module note): word 0 the item count, then per item its address, columns (0: a vector),
#: MEMBER dtype, (output address, output capacity) per per-item output, rows. bootstrap's data has no per-item output,
#: resample's arrays one.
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


def _axis(q: WP, who: String) raises:
    """`axis`: every sample is 1-D (the array list's items), so its one axis is 0, or -1 counted from the end."""
    var axis = q[unsafe_offset=_I_AXIS]
    if axis != 0 and axis != -1:
        raise Error("ValueError: mojolearn " + who + ": axis=" + String(axis) + " is refused: every sample in data is "
                    + "1-D, so its one axis is 0 (or -1); a sample of more dimensions is not batched here: give each "
                    + "1-D sample")


def _sample(item: I64P, who: String) raises -> Int:
    """One sample of the array list: 1-D (the call refused another rank by the schema's shape) and at least two
    observations, in SciPy's words (scipy/stats/_resampling.py `_bootstrap_iv`, `_permutation_test_iv`). Rows."""
    var rows = Int(item[unsafe_offset=RS_FN_ITEM_WORDS_BOOTSTRAP - 1])
    if Int(item[unsafe_offset=1]) != 0:
        raise Error("ValueError: mojolearn " + who + ": each sample in data must be 1-D, got shape (" + String(rows)
                    + ", " + String(Int(item[unsafe_offset=1])) + ")")
    if rows <= 1:
        raise Error("ValueError: mojolearn " + who + ": each sample in `data` must contain two or more observations "
                    + "along `axis`.")
    return rows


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


def _bootstrap(a: WP, q: WP, f: FP) raises -> Int:
    """The call's result word: 1 where an end of the interval is NaN (lane w805: SciPy's DegenerateDataWarning, the notice the
    schema's hidden output `warning` names), else 0.

    scipy.stats.bootstrap (lane w602, T2; the door's `_rs_bootstrap` before it): `data` is a sequence of 1-D
    samples. One sample: table operation 0 (`paired` changes nothing, as SciPy's). Two samples take a two-sample
    statistic: paired=True stacks them here into one (n, 2) row-major sample for operation 0 (`_stack_pairs`);
    paired=False is the unpaired arm (operation 1, 'diff_means'). bootstrap_result's values (address 1, their count at
    int 2) come first in the distributions; the distributions' count, p + n_resamples, is the hidden output 7.

    ORDER of the tables' operation 0: x, distribution, sorted, scalars, prior; n, d, statistic, n_resamples, seed,
    method, alternative, r_first, x's store slot (-1: none), the prior's count, batch (lane w602a; 0: None);
    confidence_level, q_or_prop. Operation 1: x, y, distribution, sorted, scalars, prior; n_x, n_y, n_resamples,
    seed, method, alternative, r_first, x's and y's store slots, the prior's count, batch; confidence_level."""
    var who = String("bootstrap")
    var m = _items(a)
    if m < 1:
        raise Error("ValueError: mojolearn bootstrap: `data` must contain at least one sample.")
    _axis(q, who)
    var code = _statistic(q, f, who)
    var batch = _batch(q, who)
    var r = q[unsafe_offset=_I_R]
    var p = q[unsafe_offset=_I_PRIOR] if a[unsafe_offset=_A_PRIOR] != 0 else 0
    if r < 0:
        raise Error("ValueError: mojolearn bootstrap: `n_resamples` must be a non-negative integer.")
    if r == 0 and p == 0:
        raise Error("ValueError: mojolearn bootstrap: Either `bootstrap_result.bootstrap_distribution.size` or "
                    + "`n_resamples` must be positive.")
    var total = p + r
    if q[unsafe_offset=_I_CAP + 1] < total or q[unsafe_offset=_I_CAP + 2] < total:
        raise Error("RuntimeError: resample function entry: the distribution buffers hold " + String(q[unsafe_offset=_I_CAP + 1])
                    + " and " + String(q[unsafe_offset=_I_CAP + 2]) + " values, " + String(total) + " are needed")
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
    var prior = a[unsafe_offset=_A_PRIOR] if p > 0 else 0
    var scalars = List[Float64](length=6, fill=0.0)
    if m == 1:
        var item = _item(a, 0, RS_FN_ITEM_WORDS_BOOTSTRAP)
        var n = _sample(item, who)
        var seed = _seed(q, who)
        # lane doors-device (P1): the sample's slot in the caller's resident scope (-1 outside one)
        var block = List[Int]()
        var x_slot = _resident_slot(a, Int(item[unsafe_offset=0]), n, block)
        var ints: List[Int] = [n, 1, code, r, seed, q[unsafe_offset=_I_METHOD], q[unsafe_offset=_I_ALT], q[unsafe_offset=_I_FIRST], x_slot, p, batch]
        _ = _table(a, _OP_BOOTSTRAP, [Int(item[unsafe_offset=0]), _out(a, 1), _out(a, 2), Int(scalars.unsafe_ptr()), prior], ints,
                   [f[unsafe_offset=0], f[unsafe_offset=1]])
        _ = len(block)
    else:
        var x = _item(a, 0, RS_FN_ITEM_WORDS_BOOTSTRAP)
        var y = _item(a, 1, RS_FN_ITEM_WORDS_BOOTSTRAP)
        var nx = _sample(x, who)
        var ny = _sample(y, who)
        if q[unsafe_offset=_I_PAIRED] != 0:
            if nx != ny:
                raise Error("ValueError: mojolearn bootstrap: When `paired is True`, all samples must have the same "
                            + "length along `axis`")
            var seed = _seed(q, who)
            var xy = List[Float32](length=2 * nx, fill=Float32(0.0))
            _stack_pairs(Int(x[unsafe_offset=0]), Int(y[unsafe_offset=0]), nx, xy)
            var ints: List[Int] = [nx, 2, code, r, seed, q[unsafe_offset=_I_METHOD], q[unsafe_offset=_I_ALT], q[unsafe_offset=_I_FIRST], -1, p, batch]
            _ = _table(a, _OP_BOOTSTRAP, [Int(xy.unsafe_ptr()), _out(a, 1), _out(a, 2), Int(scalars.unsafe_ptr()),
                       prior], ints, [f[unsafe_offset=0], f[unsafe_offset=1]])
            _ = len(xy)
        else:
            if code != STAT_DIFF_MEANS:
                raise Error("ValueError: mojolearn bootstrap(paired=False): statistic '" + stat_name(code) + "' is "
                            + "refused by name: the correlation is of paired observations; pass paired=True (the "
                            + "unpaired bootstrap's two-sample statistic is 'diff_means')")
            var seed = _seed(q, who)
            var ints: List[Int] = [nx, ny, r, seed, q[unsafe_offset=_I_METHOD], q[unsafe_offset=_I_ALT], q[unsafe_offset=_I_FIRST], -1, -1, p, batch]
            _ = _table(a, _OP_BOOTSTRAP_UNPAIRED, [Int(x[unsafe_offset=0]), Int(y[unsafe_offset=0]), _out(a, 1), _out(a, 2),
                       Int(scalars.unsafe_ptr()), prior], ints, [f[unsafe_offset=0]])
    # PACK: the door's `_rs_bootstrap_result` fields off the six scalar words, and the distributions' count
    _f64_at(_out(a, 0))[] = scalars[0]
    _f64_at(_out(a, 3))[] = scalars[1]
    var interval = _f64_at(_out(a, 4))
    interval[unsafe_offset=0] = scalars[2]
    interval[unsafe_offset=1] = scalars[3]
    _i64_at(_out(a, 5))[] = Int64(Int(scalars[4]))
    _i64_at(_out(a, 6))[] = Int64(Int(scalars[5]))
    if a[unsafe_offset=_A_COUNT_OUT] != 0:
        _i64_at(a[unsafe_offset=_A_COUNT_OUT])[] = Int64(total)
    return 1 if scalars[2] != scalars[2] or scalars[3] != scalars[3] else 0


# (lane w602: `_statistic_repr` and `_statistic_is` deleted: the statistic is read by its code, `_statistic`, and
# named in a refusal by `stat_name`; its text is no longer lent.)


def _side_by_side(a: WP, m: Int, total: Int) raises -> List[Float32]:
    """Samples 1 .. m - 1 of the array list one after another, `total` values: the table's operations take the first
    sample and one array beside it. Each is copied once, from the caller's array."""
    var others = List[Float32](capacity=total)
    for s in range(1, m):  # driver-loop: over the samples after the first
        var item = _item(a, s, RS_FN_ITEM_WORDS_BOOTSTRAP)
        others.extend(Span(unsafe_ptr=f32_ptr(Int(item[unsafe_offset=0])), length=Int(item[unsafe_offset=RS_FN_ITEM_WORDS_BOOTSTRAP - 1])))
    return others^


def _permutation(a: WP, q: WP, f: FP) raises:
    """scipy.stats.permutation_test (lane w602, T2): `data` is a sequence of 1-D samples.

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
    count (0: sampled) and replaces n_resamples; the null's count is the hidden output 7.

    ORDER of the tables' operation 2: x, y, null, scalars; n_x, n_y, statistic, n_resamples, seed, alternative,
    r_first, x's and y's store slots, the exact count, batch (lane w602a); float q_or_prop. Operation 3: x, y, null, scalars; n, n_y
    (0: one sample), n_resamples, seed, alternative, r_first, x's and y's store slots, the exact count, batch,
    statistic, split (lane w782); float q_or_prop."""
    var who = String("permutation_test")
    var m = _items(a)
    if m < 1:
        raise Error("ValueError: mojolearn permutation_test: `data` must contain at least one sample.")
    _axis(q, who)
    var code = _statistic(q, f, who)
    var batch = _batch(q, who)
    var r = q[unsafe_offset=_I_R]
    if r <= 0:
        raise Error("ValueError: mojolearn permutation_test: `n_resamples` must be a positive integer.")
    var first = q[unsafe_offset=_I_FIRST]
    var count = r
    var each = 1  # the enumerated rearrangements that leave the first of more than two samples as it is
    var scalars = List[Float64](length=4, fill=0.0)
    if m > 2 and (code == STAT_DIFF_MEANS or code == STAT_PEARSON):
        raise Error("ValueError: mojolearn permutation_test: statistic '" + stat_name(code) + "' is of two samples, and "
                    + "data holds " + String(m))
    if q[unsafe_offset=_I_PTYPE] == 1:
        var where = String("permutation_test(permutation_type='samples')")
        var one = m == 1
        if one and (code == STAT_DIFF_MEANS or code == STAT_PEARSON):
            raise Error("ValueError: mojolearn " + where + ": statistic '" + stat_name(code) + "' is of two samples, "
                        + "and data holds one")
        var x = _item(a, 0, RS_FN_ITEM_WORDS_BOOTSTRAP)
        var n = _sample(x, who)
        var ny = 0
        var y = Int(x[unsafe_offset=0])  # one sample: the second operand is unread
        var others = List[Float32]()
        for s in range(1, m):  # driver-loop: over the samples after the first
            var yi = _item(a, s, RS_FN_ITEM_WORDS_BOOTSTRAP)
            var rows = _sample(yi, who)
            if rows != n:
                raise Error("ValueError: mojolearn " + where + ": the " + ("two " if m == 2 else "")
                            + "samples must be PAIRED, the same length; "
                            + "got n_x=" + String(n) + ", n_y=" + String(rows))
            ny += rows
            y = Int(yi[unsafe_offset=0])
        if m > 2:
            others = _side_by_side(a, m, ny)
            y = Int(host_list_ptr(others))
        var exact = exact_sign_count(n, r, max(m, 2)) if first == 0 else 0
        if exact > 0:
            count = exact
        if q[unsafe_offset=_I_CAP + 1] < count:
            raise Error("RuntimeError: resample function entry: the null buffer holds " + String(q[unsafe_offset=_I_CAP + 1])
                        + " values, " + String(count) + " are needed")
        # the exact test reads no seed (no entropy is drawn for it)
        var seed = _seed(q, who) if exact == 0 else 0
        var ints: List[Int] = [n, ny, count, seed, q[unsafe_offset=_I_ALT], first, -1, -1, exact, batch, code, 0]
        _ = _table(a, _OP_PERMUTATION_SAMPLES, [Int(x[unsafe_offset=0]), y, _out(a, 1), Int(scalars.unsafe_ptr())], ints,
                   [f[unsafe_offset=1]])
        _ = len(others)  # read through its address above
    else:
        var pairings = q[unsafe_offset=_I_PTYPE] == 2
        if m < 2 and not pairings:
            raise Error("ValueError: mojolearn permutation_test: `data` must be a tuple containing at least two "
                        + "samples")
        if m == 1 and (code == STAT_DIFF_MEANS or code == STAT_PEARSON):
            raise Error("ValueError: mojolearn permutation_test(permutation_type='pairings'): statistic '"
                        + stat_name(code) + "' is of two samples, and data holds one")
        var x = _item(a, 0, RS_FN_ITEM_WORDS_BOOTSTRAP)
        var y = _item(a, m - 1, RS_FN_ITEM_WORDS_BOOTSTRAP)
        var nx = _sample(x, who)
        var ny = nx  # the second sample's length; the others' together, where there are more ('independent')
        var y_at = Int(y[unsafe_offset=0])
        var others = List[Float32]()
        var sizes: List[Int] = [nx]
        for s in range(1, m):  # driver-loop: over the samples after the first
            ny = _sample(_item(a, s, RS_FN_ITEM_WORDS_BOOTSTRAP), who)
            sizes.append(ny)
            if pairings and nx != ny:
                raise Error("ValueError: mojolearn permutation_test(permutation_type='pairings'): the "
                            + ("two " if m == 2 else "") + "samples must be PAIRED, the same length; got n_x=" + String(nx) + ", n_y=" + String(ny))
        # a correlation of a reassignment pairs the two samples as they then stand (lane w782): pearsonr's own refusal
        var split = not pairings and code == STAT_PEARSON
        if split and nx != ny:
            raise Error("ValueError: mojolearn permutation_test: `x` and `y` must have the same length along `axis` for "
                        + "statistic 'pearson'; got n_x=" + String(nx) + ", n_y=" + String(ny))
        var exact = 0
        if first == 0 and pairings:
            exact = exact_pairing_count(nx, r, m)
        elif first == 0:
            var ways = exact_partitions_count(sizes, r)
            exact = ways[0]
            each = max(ways[1], 1)
        if m > 2 and not pairings:
            # a statistic of the first sample sees who is in it and not how the rest is shared: the rest is one pool
            ny = 0
            for s in range(1, m):  # small-loop(the samples after the first)
                ny += sizes[s]
            others = _side_by_side(a, m, ny)
            y_at = Int(host_list_ptr(others))
        if exact > 0:
            count = exact
        if q[unsafe_offset=_I_CAP + 1] < count:
            raise Error("RuntimeError: resample function entry: the null buffer holds " + String(q[unsafe_offset=_I_CAP + 1])
                        + " values, " + String(count) + " are needed")
        var seed = _seed(q, who) if exact == 0 else 0
        if pairings and code != STAT_PEARSON:
            # NO ORDER MOVES IT (lane w782): the statistic of every pairing is the observed one, so SciPy's null holds
            # `count` copies of it, both counts are whole and the p-value is 1 under every alternative. The observed
            # value is the 'samples' operation's (one arrangement asked, its null not kept); nothing is resampled.
            var unread = List[Float32](length=1, fill=0.0)
            var once: List[Int] = [nx, ny if m == 2 else 0, 1, 0, q[unsafe_offset=_I_ALT], 0, -1, -1, 0, batch, code, 0]
            _ = _table(a, _OP_PERMUTATION_SAMPLES, [Int(x[unsafe_offset=0]), Int(y[unsafe_offset=0]), Int(unread.unsafe_ptr()),
                       Int(scalars.unsafe_ptr())], once, [f[unsafe_offset=1]])
            _ = len(unread)
            var null_at = f32_ptr(_out(a, 1))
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
        elif split:
            var pairs: List[Int] = [nx, ny, count, seed, q[unsafe_offset=_I_ALT], first, -1, -1, exact, batch, code, 1]
            _ = _table(a, _OP_PERMUTATION_SAMPLES, [Int(x[unsafe_offset=0]), Int(y[unsafe_offset=0]), _out(a, 1), Int(scalars.unsafe_ptr())],
                       pairs, [f[unsafe_offset=1]])
        else:
            var ints: List[Int] = [nx, ny, code, count // each, seed, q[unsafe_offset=_I_ALT], first, -1, -1, exact // each, batch]
            _ = _table(a, _OP_PERMUTATION_TEST, [Int(x[unsafe_offset=0]), y_at, _out(a, 1), Int(scalars.unsafe_ptr())], ints,
                       [f[unsafe_offset=1]])
            _ = len(others)  # read through its address above
            if each > 1:
                # SciPy's null holds a partition once for each way to share the rest among the other samples, one after
                # another: the shares, and so the p-value, are the same. From the last value on, each read before it is
                # written over
                var null_at = f32_ptr(_out(a, 1))
                for k in range(count - 1, -1, -1):  # native data loop (the output's repeated values)
                    null_at[unsafe_offset=k] = null_at[unsafe_offset=k // each]
                scalars[2] *= Float64(each)
                scalars[3] *= Float64(each)
    # PACK: the door's `_rs_permutation_result` fields, and the null's count
    _f64_at(_out(a, 0))[] = scalars[0]
    _f64_at(_out(a, 2))[] = scalars[1]
    _i64_at(_out(a, 3))[] = Int64(Int(scalars[2]))
    _i64_at(_out(a, 4))[] = Int64(Int(scalars[3]))
    if a[unsafe_offset=_A_COUNT_OUT] != 0:
        _i64_at(a[unsafe_offset=_A_COUNT_OUT])[] = Int64(count)
    _ = len(scalars)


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


def _indices(a: WP, q: WP) raises:
    """The door's `rs_indices`: n, n_samples (None: n), replace, the seed; table operation 4 into the output."""
    var n = q[unsafe_offset=_I_N]
    var count = n if q[unsafe_offset=_I_COUNT] == RS_FN_NONE else q[unsafe_offset=_I_COUNT]
    if q[unsafe_offset=_I_CAP] < max(count, 0):
        raise Error("RuntimeError: resample function entry: the indices buffer holds " + String(q[unsafe_offset=_I_CAP])
                    + " words, " + String(count) + " are needed")
    var ints: List[Int] = [n, count, 1 if q[unsafe_offset=_I_REPLACE] != 0 else 0, q[unsafe_offset=_I_SEED]]
    _ = _table(a, _OP_RESAMPLE_INDICES, [_out(a, 0)], ints, List[Float64]())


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
    if a[unsafe_offset=_A_SAMPLE_WEIGHT] != 0:
        if replace == 0:
            raise Error("NotImplementedError: Resampling with sample_weight is only implemented for replace=True.")
        if a[unsafe_offset=_A_STRATIFY] != 0:
            raise Error("NotImplementedError: Resampling with sample_weight is only implemented for stratify=None.")
        if q[unsafe_offset=_I_WEIGHTS] != n:
            raise Error("ValueError: sample_weight.shape == (" + String(q[unsafe_offset=_I_WEIGHTS]) + ",), expected ("
                        + String(n) + ",)!")
        rule = a[unsafe_offset=_A_SAMPLE_WEIGHT]
        mode = DRAWN_WEIGHTED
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
                _permutation(a, q, f)
            elif operation == RS_FN_MONTE_CARLO:
                _monte_carlo(a, q)
            elif operation == RS_FN_INDICES:
                _indices(a, q)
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
