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
  0   bootstrap               _rs_bootstrap :284-332                                  0 (paired)
  1   permutation_test        _rs_permutation_test :383-431, _rs_permutation_samples  2 (independent), 3 (samples)
                              :340-380
  2   monte_carlo_integrate   _rs_monte_carlo :486-515 (_rs_corner :439-483)          5
  3   resample_indices        rs_indices :522-533                                     4
  4   resample                bindings/resample_rows_operation_pyapi_pack.mojo        8 (one array a call: the C form
                              resample_rows_operation                                 of *arrays, p3-f6a-RESULT.md)

WHAT THE GENERIC CALL ALREADY DID (core/schema/functions/resample.json): the arrays' ranks and their cast to float32
(the door's `_rs_typed(..., "<f4", ...)`); the names by table (STATISTICS, METHODS (case-insensitive), ALTERNATIVES,
INTEGRANDS) or their codes, the int / real kinds (`rs_int`, `rs_real`), permutation_type and its 'pairings' refusal,
stratify / sample_weight, numeric_mode and device (the reader, in the door's words). What is left is here: the empty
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
    0 bootstrap's / resample's array list table (above), or x (float32: permutation_test), 1 y (float32, 0: None),
    2 lower, 3 upper (float64 lists), 4 .. 10 outputs 0 .. 6 (per function, below), 11 the column's resample table
    (`NativeDescriptorCall`), 12 the statistic's text (its UTF-8 bytes when given as a str; length in ints 28),
    13 `devices` (float64 words; their count in ints 29; 0 None: lane w520-d2, `_devices_enter`)
  ints (RS_FN_INTS):
    0 1 data / x rows, cols; 2 3 y rows, cols; 4 statistic / integrand code; 5 n_resamples / n_samples (mc);
    6 random_state; 7 method; 8 alternative; 9 r_first / i_first; 10 paired; 11 permutation_type (0 independent,
    1 samples); 12 13 lower / upper counts; 14 n (resample_indices); 15 n_samples (None: RS_FN_NONE); 16 replace;
    17 .. 23 the capacities of outputs 0 .. 6; 24 the constant 2; 25 26 27 reserved; 28 the statistic text's length;
    29 the count of `devices` (0: None)
  floats (RS_FN_FLOATS): 0 confidence_level, 1 q_or_prop
  outputs: bootstrap point_estimate, distribution (float32, n_resamples), sorted_distribution, standard_error,
  confidence_interval (low, high), order_low, order_high; permutation_test statistic, null_distribution (float32),
  pvalue, count_less, count_greater; monte_carlo_integrate integral, mean, volume, closed_form; resample_indices the
  indices (int32); resample: each item's rows in its own output (the list table) and the rows drawn (out 2, hidden:
  0 for the empty outputs).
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
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.resident_scope import resident_scope_block  # lane doors-device (P1): inputs kept in the caller's scope
# lane caps2-core: a TEXT array of resample's list, gathered as values of their own widths
from core.text_values import text_value_starts, text_gather
# lane w520-d2 (NO_DUPLICATES P2): `devices=` of the three replicate functions
from core.device_plan import device_plan_enter, device_plan_exit, DEVICE_PLAN_WORKER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from core.device_route import VENDOR_METAL
from parallel.parallel_plan_run import PLAN_VENDOR_REFUSAL, plan_one_gpu_admits
from parallel.parallel_classical_plan import pc_devices_admit

comptime RS_FN_ABI = "mojolearn.resample.functions.v1"
comptime RS_FN_BOOTSTRAP = 0
comptime RS_FN_PERMUTATION = 1
comptime RS_FN_MONTE_CARLO = 2
comptime RS_FN_INDICES = 3
comptime RS_FN_RESAMPLE = 4
comptime RS_FN_OPERATION_COUNT = 5
comptime RS_FN_ADDRESSES = 14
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
comptime RS_FN_OPERATIONS = "0 bootstrap confidence_level,q_or_prop;1 permutation_test -;2 monte_carlo_integrate -;3 resample_indices -;4 resample -"

# the table's operations (resample/host/resample_native.mojo, resample/resample_native.mojo)
comptime _OP_BOOTSTRAP = 0
comptime _OP_BOOTSTRAP_UNPAIRED = 1
comptime _OP_PERMUTATION_TEST = 2
comptime _OP_PERMUTATION_SAMPLES = 3
comptime _OP_RESAMPLE_INDICES = 4
comptime _OP_MONTE_CARLO = 5
comptime _OP_RESAMPLE_ROWS = 8

comptime _A_X = 0
comptime _A_Y = 1
comptime _A_LOWER = 2
comptime _A_UPPER = 3
comptime _A_OUT = 4
comptime _A_TABLE = 11
comptime _A_TEXT = 12
comptime _I_X = 0
comptime _I_Y = 2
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
comptime _I_TEXT = 28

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
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[_A_TABLE])[0]
    return entry_ref_call(EntryRef(call, 0), op, addresses, ints, floats)


def _empty(name: String, rows: Int, cols: Int, rank2: Bool) raises:
    """`_rs_refuse_shape`'s empty refusal (the shape as Python prints it)."""
    var shape = "(" + String(rows) + ",)"
    if rank2:
        shape = "(" + String(rows) + ", " + String(cols) + ")"
    var what = String("feature(s)") if rank2 and rows != 0 else String("sample(s)")
    raise Error("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what + " (shape="
                + shape + ") while a minimum of 1 is required.")


def _out(a: WP, k: Int) -> Int:
    return a[_A_OUT + k]


def _f64_at(address: Int) -> FP:
    return FP(unsafe_from_address=address)


def _i64_at(address: Int) -> MutPointer[Int64, MutUntrackedOrigin]:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)


def _item(a: WP, i: Int, words: Int) -> I64P:
    """Item i's words in the array list table at address 0 (module note)."""
    return _i64_at(a[_A_X]) + 1 + words * i


def _items(a: WP) -> Int:
    """The array list's item count (0: no table, the list not given)."""
    if a[_A_X] == 0:
        return 0
    return Int(_i64_at(a[_A_X])[0])


def _one_dimensional(item: I64P, name: String) raises -> Int:
    """`_rs_typed(..., ndim=1, name)`: the rank refusal, then the empty one, in `_rs_refuse_shape`'s words. Rows."""
    var rows = Int(item[RS_FN_ITEM_WORDS_BOOTSTRAP - 1])
    var cols = Int(item[1])
    if cols != 0:
        raise Error("mojolearn: " + name + " must be 1-D, got 2-D shape (" + String(rows) + ", " + String(cols) + ")")
    if rows == 0:
        _empty(name, rows, 0, False)
    return rows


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


def _bootstrap(a: WP, q: WP, f: FP) raises:
    """The door's `_rs_bootstrap`: one array is the paired arm (table operation 0, `paired` not read, as Python reads
    it only for a tuple or list); two with paired=False the unpaired arm (`_rs_bootstrap_unpaired`, operation 1)."""
    var m = _items(a)
    if m < 1:
        raise Error("RuntimeError: resample function entry: bootstrap's data list holds no array")
    var r = q[_I_R]
    var scalars = List[Float64](length=6, fill=0.0)
    if m == 1:
        var item = _item(a, 0, RS_FN_ITEM_WORDS_BOOTSTRAP)
        var n = Int(item[RS_FN_ITEM_WORDS_BOOTSTRAP - 1])
        var cols = Int(item[1])
        var d = cols if cols > 0 else 1
        if n * d == 0:
            _empty("data", n, cols, cols != 0)
        var ints: List[Int] = [n, d, q[_I_CODE], r, q[_I_SEED], q[_I_METHOD], q[_I_ALT], q[_I_FIRST]]
        # lane doors-device (P1): the data's slot in the caller's resident scope, the operation's ninth word (its
        # resident form); eight words outside a scope, as before
        var block = List[Int]()
        var x_slot = _resident_slot(a, Int(item[0]), n * d, block)
        if x_slot >= 0:
            ints.append(x_slot)
        _ = _table(a, _OP_BOOTSTRAP, [Int(item[0]), _out(a, 1), _out(a, 2), Int(scalars.unsafe_ptr())], ints,
                   [f[0], f[1]])
        _ = len(block)
    elif q[_I_PAIRED] == 0:
        var where = String("bootstrap(paired=False)")
        if m != 2:
            raise Error("mojolearn " + where + ": data must be two samples (x, y), got " + String(m))
        if not _statistic_is(a, q, "diff_means"):
            raise Error("mojolearn " + where + ": statistic " + _statistic_repr(a, q) + " is refused by name: the"
                        + " unpaired bootstrap's two-sample statistic is 'diff_means' (a one-sample statistic has no"
                        + " pairing; pearson needs pairs)")
        var x = _item(a, 0, RS_FN_ITEM_WORDS_BOOTSTRAP)
        var y = _item(a, 1, RS_FN_ITEM_WORDS_BOOTSTRAP)
        var nx = _one_dimensional(x, "x")
        var ny = _one_dimensional(y, "y")
        # ORDER of resample/resample_native.mojo operation 1: x, y, distribution, sorted, scalars; n_x, n_y,
        # n_resamples, seed, method, alternative, r_first; confidence_level
        var ints: List[Int] = [nx, ny, r, q[_I_SEED], q[_I_METHOD], q[_I_ALT], q[_I_FIRST]]
        _ = _table(a, _OP_BOOTSTRAP_UNPAIRED, [Int(x[0]), Int(y[0]), _out(a, 1), _out(a, 2),
                   Int(scalars.unsafe_ptr())], ints, [f[0]])
    else:
        # Python turns a tuple of arrays with paired=True into ONE array (its rows the arrays: numpy's stacking); the
        # C list keeps the arrays apart, so the caller stacks them (one buffer) and gives that one array
        raise Error("ValueError: mojolearn core C API: bootstrap(): data holds " + String(m) + " arrays with "
                    + "paired=True; Python reads them as one stacked array (numpy.asarray(data)): give that array as "
                    + "the one item of data, or paired=False with two samples (x, y)")
    # PACK: the door's `_rs_bootstrap_result` fields off the six scalar words
    _f64_at(_out(a, 0))[] = scalars[0]
    _f64_at(_out(a, 3))[] = scalars[1]
    var interval = _f64_at(_out(a, 4))
    interval[0] = scalars[2]
    interval[1] = scalars[3]
    _i64_at(_out(a, 5))[] = Int64(Int(scalars[4]))
    _i64_at(_out(a, 6))[] = Int64(Int(scalars[5]))
    _ = len(scalars)


def _statistic_repr(a: WP, q: WP) -> String:
    """The statistic as Python's repr prints it: its text quoted, or its int code."""
    var length = q[_I_TEXT]
    if length > 0:
        var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[_A_TEXT])
        var text = String("")
        for i in range(length):  # small-loop(the statistic name's bytes, refusal only)
            text += chr(Int(bytes[i]))
        return "'" + text + "'"
    return String(q[_I_CODE])


def _statistic_is(a: WP, q: WP, name: String) -> Bool:
    """The statistic was given as the str `name` (the door's `family_is_str(statistic) and String(statistic) ==`)."""
    var length = q[_I_TEXT]
    var want = name.as_bytes()
    if length != len(want):
        return False
    var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[_A_TEXT])
    for i in range(length):  # small-loop(the statistic name's bytes)
        if bytes[i] != want[i]:
            return False
    return True


def _permutation(a: WP, q: WP) raises:
    """permutation_test: 'independent' (table operation 2) or 'samples' (operation 3); 'pairings' and every other
    type were refused by the reader in the door's words."""
    var nx = q[_I_X]
    var r = q[_I_R]
    var scalars = List[Float64](length=4, fill=0.0)
    if q[_I_PTYPE] == 1:
        # the door's `_rs_permutation_samples`: x, the arm's statistic by name, y (or x again for one sample)
        var where = String("permutation_test(permutation_type='samples')")
        if nx == 0:
            _empty("x", nx, 0, False)
        var one = a[_A_Y] == 0
        var want = String("mean") if one else String("diff_means")
        if not _statistic_is(a, q, want):
            var arm = String("one sample") if one else String("two paired samples")
            raise Error("mojolearn " + where + ": statistic " + _statistic_repr(a, q) + " is refused by name; the"
                        + " implemented arm for " + arm + " is '" + want + "'")
        var ny = 0
        var y = a[_A_X]
        if not one:
            ny = q[_I_Y]
            if ny == 0:
                _empty("y", ny, 0, False)
            y = a[_A_Y]
        var ints: List[Int] = [nx, ny, r, q[_I_SEED], q[_I_ALT], q[_I_FIRST]]
        _ = _table(a, _OP_PERMUTATION_SAMPLES, [a[_A_X], y, _out(a, 1), Int(scalars.unsafe_ptr())], ints,
                   List[Float64]())
    else:
        if a[_A_Y] == 0:
            raise Error("mojolearn permutation_test: permutation_type='independent' needs two samples x and y")
        if nx == 0:
            _empty("x", nx, 0, False)
        var ny = q[_I_Y]
        if ny == 0:
            _empty("y", ny, 0, False)
        var ints: List[Int] = [nx, ny, q[_I_CODE], r, q[_I_SEED], q[_I_ALT], q[_I_FIRST]]
        _ = _table(a, _OP_PERMUTATION_TEST, [a[_A_X], a[_A_Y], _out(a, 1), Int(scalars.unsafe_ptr())], ints,
                   List[Float64]())
    # PACK: the door's `_rs_permutation_result` fields
    _f64_at(_out(a, 0))[] = scalars[0]
    _f64_at(_out(a, 2))[] = scalars[1]
    _i64_at(_out(a, 3))[] = Int64(Int(scalars[2]))
    _i64_at(_out(a, 4))[] = Int64(Int(scalars[3]))
    _ = len(scalars)


def _monte_carlo(a: WP, q: WP) raises:
    """The door's `_rs_monte_carlo`: two corners of 2 values each, rounded to float32 (`_rs_corner`), then table
    operation 5."""
    var n_lo = q[_I_LOWER]
    var n_hi = q[_I_UPPER]
    if n_lo != 2 or n_hi != 2:
        raise Error("mojolearn monte_carlo_integrate: lower and upper must each hold 2 values (MC_DIMS), got "
                    + String(n_lo) + " and " + String(n_hi))
    var lo = List[Float32](length=2, fill=0.0)
    var hi = List[Float32](length=2, fill=0.0)
    var lp = _f64_at(a[_A_LOWER])
    var hp = _f64_at(a[_A_UPPER])
    for i in range(2):  # small-loop(the box's two dimensions)
        lo[i] = lp[i].cast[DType.float32]()
        hi[i] = hp[i].cast[DType.float32]()
    var scalars = List[Float64](length=4, fill=0.0)
    var ints: List[Int] = [q[_I_CODE], q[_I_R], q[_I_SEED], q[_I_FIRST]]
    _ = _table(a, _OP_MONTE_CARLO, [Int(lo.unsafe_ptr()), Int(hi.unsafe_ptr()), Int(scalars.unsafe_ptr())], ints,
               List[Float64]())
    for k in range(4):  # small-loop(the four result fields: integral, mean, volume, closed_form)
        _f64_at(_out(a, k))[] = scalars[k]
    _ = len(lo)  # read through their addresses above
    _ = len(hi)
    _ = len(scalars)


def _indices(a: WP, q: WP) raises:
    """The door's `rs_indices`: n, n_samples (None: n), replace, the seed; table operation 4 into the output."""
    var n = q[_I_N]
    var count = n if q[_I_COUNT] == RS_FN_NONE else q[_I_COUNT]
    if q[_I_CAP] < max(count, 0):
        raise Error("RuntimeError: resample function entry: the indices buffer holds " + String(q[_I_CAP])
                    + " words, " + String(count) + " are needed")
    var ints: List[Int] = [n, count, 1 if q[_I_REPLACE] != 0 else 0, q[_I_SEED]]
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
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src + Int(ip[i]) * row_bytes),
                          count=row_bytes)

    host_parallelize(rows, units)
    _ = len(idx)  # read through `ip` above


def _resample(a: WP, q: WP) raises:
    """`resample_rows_operation` (bindings/resample_rows_operation_pyapi_pack.mojo) over THE ARRAY LIST (module
    note): no array, nothing (Python returns None); every array has the n rows of item 0 (the call refused a mismatch in
    the door's words); the size refusal of the table's operation 4 when the count is negative or exceeds n without
    replacement; then ONE operation 8 that draws the rows once and moves every array's rows, bytes as given, into its
    output (`resample_rows_run`). The rows drawn go to out 2 (0 for the door's empty outputs)."""
    var drawn = _i64_at(_out(a, 2))
    drawn[] = 0
    var m = _items(a)
    if m < 1:
        return
    var first = _item(a, 0, RS_FN_ITEM_WORDS_RESAMPLE)
    var n = Int(first[RS_FN_ITEM_WORDS_RESAMPLE - 1])
    var count = n if q[_I_COUNT] == RS_FN_NONE else q[_I_COUNT]
    var replace = 1 if q[_I_REPLACE] != 0 else 0
    if count < 0 or (replace == 0 and count > n):
        # the door preserves the table's own size refusal (bindings/resample_rows_operation_pyapi_pack.mojo:64-67)
        var idx = List[Int32](length=max(count, 1), fill=0)
        _ = _table(a, _OP_RESAMPLE_INDICES, [Int(idx.unsafe_ptr())], [n, count, replace, q[_I_SEED]], List[Float64]())
        _ = len(idx)
    if n <= 0 or count <= 0:
        return  # the empty outputs, as the door's (no rows to gather)
    # operation 8: a[0] the row numbers (wanted only for a fallback array), then (source, output) per array; ints n,
    # n_samples, replace, seed, then (row words, store slot -1) per array: 0 words leaves that array to the fallback
    var addresses: List[Int] = [0]
    var ints: List[Int] = [n, count, replace, q[_I_SEED]]
    var fallback = False
    var blocks = List[List[Int]]()  # lane doors-device (P1): each array's scope words, alive through the table call
    var starts = List[List[Int]]()  # lane caps2-core: each TEXT array's value starts (empty for every other array)
    for i in range(m):  # driver-loop: over the caller's arrays (a handful): their words, once per call
        var w = _item(a, i, RS_FN_ITEM_WORDS_RESAMPLE)
        if (Int(w[2]) & 255) == _RS_TEXT:
            # lane caps2-core (the old door's object / text column, e8b04101e1^ bindings/resample_pandas_pyapi_door.mojo):
            # a TEXT array [values, bytes] (cols its bytes) is gathered here as values of their own widths
            # (core/text_values.mojo, across the cores) after the table draws the rows: 0 words, the fallback's row
            # numbers. Its values are split once now, so a malformed array is refused before any draw
            starts.append(text_value_starts("resample's array " + String(i), Int(w[0]), Int(w[1]), n))
            addresses.append(Int(w[0]))
            addresses.append(Int(w[_RS_OUT]))
            ints.append(0)
            ints.append(-1)
            blocks.append(List[Int]())
            fallback = True
            continue
        starts.append(List[Int]())
        var cols = Int(w[1]) if Int(w[1]) > 0 else 1
        if Int(w[_RS_CAP]) < count * cols:
            raise Error("RuntimeError: resample function entry: output " + String(i) + " holds "
                        + String(Int(w[_RS_CAP])) + " elements, " + String(count * cols) + " are needed")
        # lane doors-data P6 (the deleted doors resample_rows_pyapi_door.mojo:85 and resample_pandas_pyapi_door.mojo:
        # any dtype): a row of 4-byte words goes to the table's gather; a row of another byte count (uint8, bool,
        # float16, int16 columns of an odd width) is gathered here as bytes (`_gather_rows`), as an over-wide array is
        var row_bytes = cols * _element_bytes(Int(w[2]))
        var words = row_bytes // 4 if row_bytes % 4 == 0 else 0
        if words == 0 or n > _INT32_MAX // words or count > _INT32_MAX // words:
            words = 0  # the device kernels index words with int32: the door gathers this array itself
            fallback = True
        addresses.append(Int(w[0]))
        addresses.append(Int(w[_RS_OUT]))
        ints.append(words)
        # the array's slot in the caller's resident scope (read in place by operation 8), -1 outside one
        var block = List[Int]()
        ints.append(_resident_slot(a, Int(w[0]), n * words, block) if words > 0 else -1)
        blocks.append(block^)
    var idx = List[Int32](length=count if fallback else 1, fill=0)
    if fallback:
        addresses[0] = Int(idx.unsafe_ptr())
    _ = _table(a, _OP_RESAMPLE_ROWS, addresses, ints, List[Float64]())
    _ = len(blocks)
    if fallback:
        for i in range(m):  # driver-loop: over the caller's arrays whose words passed int32 (each gathered in parallel)
            if ints[4 + 2 * i] == 0:
                var w = _item(a, i, RS_FN_ITEM_WORDS_RESAMPLE)
                if (Int(w[2]) & 255) == _RS_TEXT:
                    # the drawn rows' values in the drawn order; the bytes written go back into the output's capacity
                    # word, which the call reads for the field (core/function_call.mojo `item_used`)
                    var used = text_gather("resample's array " + String(i), Int(w[0]), starts[i], n,
                                           Int(idx.unsafe_ptr()), count, Int(w[_RS_OUT]), Int(w[_RS_CAP]))
                    w[_RS_CAP] = Int64(used)
                    continue
                var cols = Int(w[1]) if Int(w[1]) > 0 else 1
                _gather_rows(Int(w[0]), cols * _element_bytes(Int(w[2])), idx, count, Int(w[_RS_OUT]))
    _ = len(idx)  # written through its address by the table above
    _ = len(starts)
    drawn[] = Int64(count)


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
            given.append(src[k])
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
        if not a[_A_TABLE]:
            raise Error("RuntimeError: resample function entry: the request layout differs")
        var bound = _devices_enter(a[_A_DEVICES], q[_I_DEVICES])
        try:
            if operation == RS_FN_BOOTSTRAP:
                _bootstrap(a, q, f)
            elif operation == RS_FN_PERMUTATION:
                _permutation(a, q)
            elif operation == RS_FN_MONTE_CARLO:
                _monte_carlo(a, q)
            elif operation == RS_FN_INDICES:
                _indices(a, q)
            else:
                _resample(a, q)
        finally:
            if bound:
                device_plan_exit()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
