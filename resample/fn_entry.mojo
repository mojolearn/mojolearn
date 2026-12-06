# SPDX-License-Identifier: Apache-2.0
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
inputs (the door's `_rs_refuse_shape` words), the 'samples' arm's statistic by NAME (lent as its text: an int code is
refused there, as the door refuses a non-str), the corners' count and rounding, the operation, and the result's fields.
The unpaired bootstrap's data=(x, y) pair has no C form (an array argument holding two arrays): p3-f6a-RESULT.md OWED
3; a C bootstrap with paired=False on one array runs the paired arm, as Python does for one ndarray.

THE REQUEST (all words borrowed until return; the generic call keeps the buffers):
  addresses (RS_FN_ADDRESSES):
    0 data / x / arrays (float32; resample: float64), 1 y (float32, 0: None), 2 lower, 3 upper (float64 lists),
    4 .. 10 outputs 0 .. 6 (per function, below), 11 the column's resample table (`NativeDescriptorCall`),
    12 the statistic's text (its UTF-8 bytes when given as a str; length in ints 28)
  ints (RS_FN_INTS):
    0 1 data / x rows, cols; 2 3 y rows, cols; 4 statistic / integrand code; 5 n_resamples / n_samples (mc);
    6 random_state; 7 method; 8 alternative; 9 r_first / i_first; 10 paired; 11 permutation_type (0 independent,
    1 samples); 12 13 lower / upper counts; 14 n (resample_indices); 15 n_samples (None: RS_FN_NONE); 16 replace;
    17 .. 23 the capacities of outputs 0 .. 6; 24 the constant 2; 25 26 27 reserved; 28 the statistic text's length
  floats (RS_FN_FLOATS): 0 confidence_level, 1 q_or_prop
  outputs: bootstrap point_estimate, distribution (float32, n_resamples), sorted_distribution, standard_error,
  confidence_interval (low, high), order_low, order_high; permutation_test statistic, null_distribution (float32),
  pvalue, count_less, count_greater; monte_carlo_integrate integral, mean, volume, closed_form; resample_indices the
  indices (int32); resample the rows.
THE RESULT: 0. A refusal is the native error sink's text: the door's words, or the table's own (the same table).

CARE: once per call: the operation choice, one table call, the result fields copied from six scalar words (the
door's PACK). The replicates and the gathers run inside the table across the cores or on the device; nothing per
row here. State: none.
"""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call

comptime RS_FN_ABI = "mojolearn.resample.functions.v1"
comptime RS_FN_BOOTSTRAP = 0
comptime RS_FN_PERMUTATION = 1
comptime RS_FN_MONTE_CARLO = 2
comptime RS_FN_INDICES = 3
comptime RS_FN_RESAMPLE = 4
comptime RS_FN_OPERATION_COUNT = 5
comptime RS_FN_ADDRESSES = 13
comptime RS_FN_INTS = 29
comptime RS_FN_FLOATS = 2
#: n_samples None (the schema's "none"; the reader refuses no int, so a caller's own -2**63 reads as None: a doubt)
comptime RS_FN_NONE = -9223372036854775808

#: The operation list a later tool reads (code, public name, the float words' parameters).
comptime RS_FN_OPERATIONS = "0 bootstrap confidence_level,q_or_prop;1 permutation_test -;2 monte_carlo_integrate -;3 resample_indices -;4 resample -"

# the table's operations (resample/host/resample_native.mojo, resample/resample_native.mojo)
comptime _OP_BOOTSTRAP = 0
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


def _bootstrap(a: WP, q: WP, f: FP) raises:
    """The paired arm (table operation 0), the door's `_rs_bootstrap`."""
    var n = q[_I_X]
    var d = q[_I_X + 1]
    if n * d == 0:
        # a vector binds d to 1 ("[n] or [n,d]"): its shape prints as (n,)
        _empty("data", n, d, d != 1)
    var r = q[_I_R]
    var scalars = List[Float64](length=6, fill=0.0)
    var ints: List[Int] = [n, d, q[_I_CODE], r, q[_I_SEED], q[_I_METHOD], q[_I_ALT], q[_I_FIRST]]
    _ = _table(a, _OP_BOOTSTRAP, [a[_A_X], _out(a, 1), _out(a, 2), Int(scalars.unsafe_ptr())], ints,
               [f[0], f[1]])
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


def _resample(a: WP, q: WP) raises:
    """`resample_rows_operation` for one array (the C form of *arrays: one call per array with the same random_state
    gives the same rows, as Python's one call gives every array the same rows): the size refusal of the table's
    operation 4 when the count is negative or exceeds n without replacement, then operation 8 (the table draws the
    rows and gathers the array's float64 rows into the output)."""
    var n = q[_I_X]
    var cols = q[_I_X + 1]
    var count = n if q[_I_COUNT] == RS_FN_NONE else q[_I_COUNT]
    var replace = 1 if q[_I_REPLACE] != 0 else 0
    if count < 0 or (replace == 0 and count > n):
        # the door preserves the table's own size refusal (bindings/resample_rows_operation_pyapi_pack.mojo:64-67)
        var idx = List[Int32](length=max(count, 1), fill=0)
        _ = _table(a, _OP_RESAMPLE_INDICES, [Int(idx.unsafe_ptr())], [n, count, replace, q[_I_SEED]], List[Float64]())
        _ = len(idx)
    if n <= 0 or count <= 0:
        return  # the empty output, as the door's (no rows to gather)
    if q[_I_CAP + 1] < count * max(cols, 1):
        raise Error("RuntimeError: resample function entry: the rows buffer is shorter than n_samples rows")
    # one array: idx not wanted (0), its source and its output; its row words (a float64 element is two words) and
    # no store slot (-1)
    var ints: List[Int] = [n, count, replace, q[_I_SEED], 2 * max(cols, 1), -1]
    _ = _table(a, _OP_RESAMPLE_ROWS, [0, a[_A_X], _out(a, 1)], ints, List[Float64]())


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
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
