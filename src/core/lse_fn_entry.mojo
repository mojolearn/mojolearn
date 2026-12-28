# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF `special.logsumexp`, `special.softmax` AND `special.log_softmax` (lane w530-t5, 2026-12-20):
the table "mojolearn.special.lse.v1", one Python-free `NativeDescriptorCall` per column (`special_lse_fn_v1[DEVICE]`:
DEVICE False the host column, True this library's GPU; signal/function_rows_special_lse.mojo names the instance of the
column). core/schema/functions/special_lse.json describes the three public functions over the operations below.

WHY A PUBLIC FUNCTION (AGENTS.md "What we compute and is useful, we expose"; "No duplicates"). The library computes
log-sum-exp and softmax for its own algorithms (the Session's tensors, the mixtures, KDE, the classifiers' log
probabilities, attention, CTC); core/lse_line.mojo is that one body, and these functions call it, so SciPy's
`logsumexp(a, axis, b, keepdims, return_sign)`, `softmax(x, axis)` and `log_softmax(x, axis)` give the same words on
the CPU and on every GPU vendor, which SciPy and the GPU array libraries do not (their sums and exponentials differ by
vendor). The Session's `logsumexp` / `softmax` / `log_softmax` take a tensor inside a session (a different input form,
with a gradient); these take plain arrays. Both call the one body.

THE OPERATIONS: 0 logsumexp, 1 softmax, 2 log_softmax (core/lse_fn_run.mojo LSE_OP_*).
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (LSE_FN_ADDRESSES): 0 a / x (float64 or float32 words as given, C order: the call casts any other numeric
    array once, to float64), 1 b (the same; 0 when None), 2 axis's sequence (float64 elements; 0 unless axis is a sequence)
  ints (LSE_FN_INTS): 0 a's rank, 1 .. 8 its extents (the schema's rank_pack / extents_pack), 9 b's rank, 10 .. 17 its
    extents, 18 axis's form (0 None, 1 a sequence, 2 one int: the union forms' word), 19 axis's int, 20 the sequence's
    element count, 21 keepdims, 22 return_sign, 23 a's dtype (FN_F32 0, FN_F64 1: the schema's dtype_pack; a row that
    packs none is float32), 24 b's dtype; either word with core/device_write.mojo DEVICE_ARRAY_BIT (a GPU column
    only): that array lies on the device and the result is a device field (core/lent_operand.mojo)
  floats (LSE_FN_FLOATS): none read
THE RESULT: a RESULT this entry mints (core/fn_entry_kit.mojo FnResult): logsumexp "res" (and "sgn" with
return_sign), the reduced shape (keepdims: the reduced axes kept with length 1; a scalar result has rank 0);
softmax / log_softmax "s", x's shape. THE WIDTH (lane w871, 2026-12-25) is the arrays', as SciPy's: float32 when every
array given is float32, else float64 (core/lse_fn_run.mojo's one text over the word W; a float32 array beside a float64
one is widened once, exactly; a float16 array is cast to float64 and answered so, where SciPy answers it in float16, whose
eleven bits cannot hold the answer: the docstrings say it). Until then every call was
cast to float32 and answered in float32 (box round r41: logsumexp([1000, 1000, -1000]) was 1000.6931762695312).

SciPy's semantics, kept: `a` of rank 0 is taken as (1,) (SciPy's `atleast_nd`); `axis` None reduces every axis, an int
or a tuple of ints the axes named (negative from the end; an axis out of range or named twice is refused in numpy's
words); `b` broadcasts with `a` (numpy's rule; shapes that do not broadcast are refused in SciPy's words) and its zeros remove
their elements from the shifted sum (where the result is infinite, SciPy's plain-sum fallback makes a zero weight at
+inf or NaN a NaN result: core/lse_line.mojo `lse_settle_products`); an empty reduction is -inf (sign 0) for
logsumexp and refused in numpy's words for softmax / log_softmax (their amax), which take a scalar as it is.
The result's width is the arrays' (THE RESULT above), as SciPy's.

CARE: everything here runs once per call (the shapes, the axes, at most eight words each, the run's words, the fields,
the two dtype words and the one compare that names the column); the work is core/lse_fn_run.mojo's parallel stages. A
gather of a (b) runs only when the caller's call needs it (a broadcast `b`, or reduced axes that are not adjacent); a
call without `b` reads no weight; `sgn` is allocated only for return_sign; a float32 call runs the stages it ran
before, and only a call that gives one float32 and one float64 array pays the widening of the float32 one (across the
host's cores, once). No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import dfrom_f32
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import (
    FnArray, FnResult, fn_array, fn_numbers, FN_F32, FN_F64, FnF32Ptr, FnIntPtr,
)
from core.fn_words import fn_word_int
from core.host_parallel import host_parallelize
from core.device_lent import LentAnswers
from core.lent_operand import LENT_RECAST, lent_bit
from core.lse_fn_run import (
    LseRun, lse_run_host, lse_run_device, LSE_OP_LOGSUMEXP, LSE_OP_SOFTMAX,
    LSE_OP_LOG_SOFTMAX, LSE_W_LINES, LSE_W_LEN, LSE_W_INNER, LSE_W_N, LSE_W_RANK, LSE_W_RETURN_SIGN, LSE_W_DIMS,
    LSE_W_STR_A, LSE_W_STR_B, LSE_W_STR_OUT,
)
from core.result_array import ResultArray
from core.result_store import result_mint

comptime LSE_FN_ABI = "mojolearn.special.lse.v1"
comptime LSE_FN_OPERATION_COUNT = 3
comptime LSE_FN_OPERATIONS = "0 logsumexp -;1 softmax -;2 log_softmax -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime LSE_FN_ADDRESSES = 3
comptime LSE_FN_INTS = 25
comptime LSE_FN_FLOATS = 1

comptime _A_X = 0
comptime _A_B = 1
comptime _A_AXIS = 2
comptime _Q_X_RANK = 0
comptime _Q_B_RANK = 9
comptime _Q_AXIS_FORM = 18
comptime _Q_AXIS_INT = 19
comptime _Q_AXIS_COUNT = 20
comptime _Q_KEEPDIMS = 21
comptime _Q_RETURN_SIGN = 22
comptime _Q_X_DTYPE = 23
comptime _Q_B_DTYPE = 24

#: the function names, for the refusals' words
comptime _NAMES = "logsumexp softmax log_softmax"


def _name(op: Int) -> String:
    if op == LSE_OP_LOGSUMEXP:
        return "logsumexp"
    if op == LSE_OP_SOFTMAX:
        return "softmax"
    return "log_softmax"


def _c_strides(dims: List[Int]) -> List[Int]:
    """C-order strides of a shape."""
    var s = List[Int](length=len(dims), fill=1)
    var acc = 1
    for kk in range(len(dims)):  # small-loop(the array's axes: at most 8)
        var k = len(dims) - 1 - kk
        s[k] = acc
        acc *= dims[k]
    return s^


def _broadcast(a: List[Int], b: List[Int]) raises -> List[Int]:
    """numpy's broadcast of two shapes (right-aligned; an extent of 1 stretches), refused in SciPy's words
    (scipy/_lib/_array_api.py xp_promote, which logsumexp calls with broadcast=True: it catches numpy's error and
    raises its own message)."""
    var r = max(len(a), len(b))
    var out = List[Int](length=r, fill=1)
    for k in range(r):  # small-loop(the axes: at most 8)
        var ea = a[len(a) - r + k] if k >= r - len(a) else 1
        var eb = b[len(b) - r + k] if k >= r - len(b) else 1
        if ea == eb or eb == 1:
            out[k] = ea
        elif ea == 1:
            out[k] = eb
        else:
            raise Error("ValueError: Array shapes are incompatible for broadcasting.")
    return out^


def _source_strides(src: List[Int], full: List[Int]) -> List[Int]:
    """The stride in `src`'s own C layout of each axis of `full` (src right-aligned; a broadcast axis 0)."""
    var cs = _c_strides(src)
    var r = len(full)
    var out = List[Int](length=r, fill=0)
    for k in range(r):  # small-loop(the axes: at most 8)
        var j = k - (r - len(src))
        if j >= 0 and src[j] == full[k]:
            out[k] = cs[j]
    return out^


def _moves(src_strides: List[Int], full: List[Int]) -> Bool:
    """Do these source strides differ from `full`'s own C layout on an axis that has more than one element (a
    broadcast)? An axis of length 1 is read at coordinate 0 whatever its stride."""
    var cs = _c_strides(full)
    for k in range(len(full)):  # small-loop(the axes: at most 8)
        if full[k] > 1 and src_strides[k] != cs[k]:
            return True
    return False


def _axes(a: FnIntPtr, q: FnIntPtr, rank: Int) raises -> List[Bool]:
    """Which axes are reduced: None every axis, an int or a sequence the axes named (numpy's normalisation and
    refusals: an axis out of range, an axis named twice)."""
    var reduced = List[Bool](length=rank, fill=False)
    var form = fn_word_int(q, _Q_AXIS_FORM)
    var named = List[Int]()
    if form == 0:
        for k in range(rank):  # small-loop(the axes: at most 8)
            reduced[k] = True
        return reduced^
    if form == 2:
        named.append(fn_word_int(q, _Q_AXIS_INT))
    else:
        var values = fn_numbers(a[unsafe_offset=_A_AXIS], q[unsafe_offset=_Q_AXIS_COUNT])
        for i in range(len(values)):  # small-loop(the axes named: at most a handful)
            var v = values[i]
            if Float64(Int(v)) != v:
                raise Error("TypeError: 'float' object cannot be interpreted as an integer")
            named.append(Int(v))
    for i in range(len(named)):  # small-loop(the axes named)
        var ax = named[i]
        var k = ax + rank if ax < 0 else ax
        if k < 0 or k >= rank:
            raise Error("ValueError: axis " + String(ax) + " is out of bounds for array of dimension " + String(rank))
        if reduced[k]:
            raise Error("ValueError: duplicate value in 'axis'")
        reduced[k] = True
    return reduced^


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var name = _name(operation)
    var xa = fn_array(a, q, _A_X, _Q_X_RANK, _Q_X_DTYPE)
    var lent = lent_bit(xa.dtype, 0)  # the arrays that lie on the device (core/lent_operand.mojo)
    xa.dtype &= ~DEVICE_ARRAY_BIT
    _width_word(name, xa.dtype)
    # in float64 unless every array given is float32 (SciPy's result type of a and b)
    var wide = xa.dtype != FN_F32
    var b_narrow = False
    var xdims = xa.dims.copy()
    var shape_x = xa.dims.copy()  # the caller's shape (softmax returns it)
    if len(xdims) == 0:
        # SciPy's softmax / log_softmax take a scalar as it is (numpy's amax over its one element, so an axis it names is
        # out of bounds for dimension 0); logsumexp takes it as one element (its atleast_nd(a, 1))
        if operation != LSE_OP_LOGSUMEXP:
            _ = _axes(a, q, 0)
        xdims.append(1)
    var weighted = operation == LSE_OP_LOGSUMEXP and a[unsafe_offset=_A_B] != 0
    var bdims = List[Int]()
    var full = xdims.copy()
    if weighted:
        var ba = fn_array(a, q, _A_B, _Q_B_RANK, _Q_B_DTYPE)
        lent |= lent_bit(ba.dtype, 1)
        ba.dtype &= ~DEVICE_ARRAY_BIT
        _width_word(name, ba.dtype)
        b_narrow = ba.dtype == FN_F32
        if not b_narrow:
            wide = True
        bdims = ba.dims.copy()
        if len(bdims) == 0:
            bdims.append(1)
        full = _broadcast(xdims, bdims)
    var rank = len(full)
    if rank > 8:
        raise Error("ValueError: mojolearn.special." + name + ": at most 8 dimensions are supported, got "
            + String(rank))
    var reduced = _axes(a, q, rank)
    var kept_axes = List[Int]()
    var red_axes = List[Int]()
    for k in range(rank):  # small-loop(the axes: at most 8)
        if reduced[k]:
            red_axes.append(k)
        else:
            kept_axes.append(k)
    var adjacent = True
    for i in range(1, len(red_axes)):  # small-loop(the reduced axes)
        if red_axes[i] != red_axes[i - 1] + 1:
            adjacent = False
    var run = LseRun()
    var lines = 1
    var line_len = 1
    var inner = 1
    var plan = List[Int]()  # the planned order of the full array's axes
    if adjacent:
        for k in range(rank):  # small-loop(the axes: at most 8)
            plan.append(k)
        if len(red_axes) > 0:
            var lo = red_axes[0]
            var hi = red_axes[len(red_axes) - 1]
            for k in range(rank):  # small-loop(the axes: at most 8)
                if k < lo:
                    lines *= full[k]
                elif k <= hi:
                    line_len *= full[k]
                else:
                    inner *= full[k]
            lines *= inner
        else:
            for k in range(rank):  # small-loop(the axes: at most 8)
                lines *= full[k]
    else:
        for i in range(len(kept_axes)):  # small-loop(the axes)
            plan.append(kept_axes[i])
            lines *= full[kept_axes[i]]
        for i in range(len(red_axes)):  # small-loop(the axes)
            plan.append(red_axes[i])
            line_len *= full[red_axes[i]]
    var n = lines * line_len
    if operation != LSE_OP_LOGSUMEXP and line_len == 0 and lines > 0:
        # SciPy's softmax / log_softmax take numpy's amax over the axes first, which refuses an empty reduction with a
        # non-empty result (logsumexp defines its empty sum as -inf instead)
        raise Error("ValueError: zero-size array to reduction operation maximum which has no identity")
    var sa = _source_strides(xdims, full)
    var full_strides = _c_strides(full)
    run.words[LSE_W_LINES] = Int64(lines)
    run.words[LSE_W_LEN] = Int64(line_len)
    run.words[LSE_W_INNER] = Int64(inner)
    run.words[LSE_W_N] = Int64(n)
    run.words[LSE_W_RANK] = Int64(rank)
    run.words[LSE_W_RETURN_SIGN] = Int64(1 if q[unsafe_offset=_Q_RETURN_SIGN] != 0 else 0)
    for p in range(rank):  # small-loop(the axes: at most 8)
        run.words[LSE_W_DIMS + p] = Int64(full[plan[p]])
        run.words[LSE_W_STR_A + p] = Int64(sa[plan[p]])
        run.words[LSE_W_STR_OUT + p] = Int64(full_strides[plan[p]])
    var x_broadcast = _moves(sa, full)
    run.a = a[unsafe_offset=_A_X]
    run.a_count = xa.count()
    run.gather_a = (not adjacent) or x_broadcast
    if weighted:
        var sb = _source_strides(bdims, full)
        var b_broadcast = _moves(sb, full)
        var b_count = 1
        for k in range(len(bdims)):  # small-loop(the axes: at most 8)
            b_count *= bdims[k]
        for p in range(rank):  # small-loop(the axes: at most 8)
            run.words[LSE_W_STR_B + p] = Int64(sb[plan[p]])
        run.b = a[unsafe_offset=_A_B]
        run.b_count = b_count
        run.gather_b = (not adjacent) or b_broadcast
    # a float32 array beside a float64 one: its words widened once (exact), held to the end of the run; one that lies on the
    # device by the run, there
    var wide_a = List[UInt64]()
    var wide_b = List[UInt64]()
    if wide and xa.dtype == FN_F32:
        if lent & 1 != 0:
            lent |= 1 << LENT_RECAST
        else:
            wide_a = _widened(run.a, run.a_count)
            run.a = Int(wide_a.unsafe_ptr())
    if wide and weighted and b_narrow:
        if lent & 2 != 0:
            lent |= 2 << LENT_RECAST
        else:
            wide_b = _widened(run.b, run.b_count)
            run.b = Int(wide_b.unsafe_ptr())
    run.lent = lent
    var width = FN_F64 if wide else FN_F32
    # the result's fields (the schema's "entry": true outputs, in order)
    var out_shape = List[Int]()
    if operation == LSE_OP_LOGSUMEXP:
        var keepdims = q[unsafe_offset=_Q_KEEPDIMS] != 0
        for k in range(rank):  # small-loop(the axes: at most 8)
            if not reduced[k]:
                out_shape.append(full[k])
            elif keepdims:
                out_shape.append(1)
    comptime if DEVICE:
        var count = lines if operation == LSE_OP_LOGSUMEXP else n
        if lent != 0 and count > 0:
            var shape = out_shape.copy() if operation == LSE_OP_LOGSUMEXP else shape_x.copy()
            run.scatter = operation != LSE_OP_LOGSUMEXP and not adjacent
            var handle = _answer_there(operation, run, wide, weighted, count, shape, q[unsafe_offset=_Q_RETURN_SIGN] != 0)
            _ = len(wide_a)  # (a host array beside the lent one: read through run.a / run.b by the run)
            _ = len(wide_b)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
            return
    var fields: FnResult
    if operation == LSE_OP_LOGSUMEXP:
        var names: List[String] = [String("res"), String("sgn")]
        var dtypes: List[Int] = [width, width]
        fields = FnResult(names^, dtypes^)
        run.y = fields.alloc(0, out_shape)
        if q[unsafe_offset=_Q_RETURN_SIGN] != 0:
            run.sg = fields.alloc(1, out_shape)
    else:
        var names: List[String] = [String("s")]
        var dtypes: List[Int] = [width]
        fields = FnResult(names^, dtypes^)
        run.y = fields.alloc(0, shape_x)
        run.scatter = not adjacent
    _run_column[DEVICE](operation, run, wide, weighted)
    # the widened words are read through run.a / run.b by the stages above: named past them
    _ = len(wide_a)
    _ = len(wide_b)
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def _run_column[DEVICE: Bool](operation: Int, mut run: LseRun, wide: Bool, weighted: Bool) raises:
    """The planned run of `operation` on this entry's column (one compare per operation, once per call)."""
    if operation == LSE_OP_LOGSUMEXP:
        if weighted:
            _column[DEVICE, LSE_OP_LOGSUMEXP, True](run, wide)
        else:
            _column[DEVICE, LSE_OP_LOGSUMEXP, False](run, wide)
    elif operation == LSE_OP_SOFTMAX:
        _column[DEVICE, LSE_OP_SOFTMAX, False](run, wide)
    else:
        _column[DEVICE, LSE_OP_LOG_SOFTMAX, False](run, wide)


def _answer_there(operation: Int, mut run: LseRun, wide: Bool, weighted: Bool, count: Int, shape: List[Int],
                  signs: Bool) raises -> Int:
    """The RESULT of a call one of whose arrays lies on the device, made there (core/device_lent.mojo LentAnswers): `count`
    values of `shape`, and with `signs` as many signs. A GPU column's code."""
    var width = FN_F64 if wide else FN_F32
    var made = LentAnswers(True)
    run.y = made.alloc(count * (8 if wide else 4))
    if signs:
        run.sg = made.alloc(count * (8 if wide else 4))
    run.out_word = width | DEVICE_ARRAY_BIT
    _run_column[True](operation, run, wide, weighted)
    var fields = List[ResultArray]()
    fields.append(made.field(0, String("res") if operation == LSE_OP_LOGSUMEXP else String("s"), width, shape))
    if signs:
        fields.append(made.field(1, String("sgn"), width, shape))
    return result_mint(-1, fields^)


def _width_word(name: String, dtype: Int) raises:
    """The request's dtype word of an array is float32 or float64 (the schema casts every other numeric array)."""
    if dtype != FN_F32 and dtype != FN_F64:
        raise Error("RuntimeError: mojolearn.special." + name + ": the request gives an array of dtype code "
            + String(dtype))


def _widened(src: Int, count: Int) -> List[UInt64]:
    """The float32 words at `src` as float64 words (`dfrom_f32`: exact), across the host's cores: for a call that gives
    one float32 array beside a float64 one, whose result SciPy forms in float64. Only such a call reaches this."""
    var held = List[UInt64](length=max(count, 1), fill=UInt64(0))
    if count <= 0:
        return held^
    var given = FnF32Ptr(unsafe_from_address=src)
    var dst = held.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def task(t: Int) {imm given, imm dst}:
        dst.unsafe_store(t, dfrom_f32(given.unsafe_load(t)))

    host_parallelize(task, count, count * 4)
    _ = len(held)
    return held^


def _column[DEVICE: Bool, OP: Int, WEIGHTED: Bool](mut run: LseRun, wide: Bool) raises:
    """The run on this entry's column, named at compile time (a host instance never elaborates the device run), in the
    call's width: the one text over float32 words or over a float64's."""
    if wide:
        _column_of[DEVICE, DType.uint64, OP, WEIGHTED](run)
    else:
        _column_of[DEVICE, DType.float32, OP, WEIGHTED](run)


def _column_of[DEVICE: Bool, W: DType, OP: Int, WEIGHTED: Bool](mut run: LseRun) raises:
    comptime if DEVICE:
        lse_run_device[W, OP, WEIGHTED](run)
    else:
        lse_run_host[W, OP, WEIGHTED](run)


def special_lse_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.special.lse.v1" on the column DEVICE names (module note)."""
    try:
        if (na != LSE_FN_ADDRESSES or np != LSE_FN_INTS or nf != LSE_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.special entry: the request layout differs")
        if operation < 0 or operation >= LSE_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.special entry: unknown operation " + String(operation) + " (of "
                + _NAMES + ")")
        _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp), result)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
