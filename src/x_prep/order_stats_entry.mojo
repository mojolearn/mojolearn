# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE PLAIN-ARRAY QUANTILE FAMILY (lane w530-t20, 2026-12-22): the top-level functions `quantile`,
`percentile`, `median`, `nanquantile`, `nanpercentile` and `nanmedian` (numpy's names and signatures; the table
"mojolearn.array.order_stats.v1", one Python-free `NativeDescriptorCall`; x_prep/function_rows_order_stats.mojo routes
it). core/schema/functions/array_stats.json describes the six public functions over the operations below.

WHY A PUBLIC FUNCTION, AND WHY HERE (AGENTS.md "What we compute and is useful, we expose"; "No duplicates"). The
library computes quantiles and medians of sorted columns for its own estimators (QuantileTransformer, RobustScaler,
KBinsDiscretizer's quantile edges, the count-data recipes' percentiles and medians); x_prep/prims.mojo
`quantile_lerp` and `order_median` are those ONE bodies and these functions call them, on the prep lane's program
model, so numpy's interpolations give the same words on the CPU and on every GPU vendor (the interpolation between
order statistics is where libraries differ by vendor). numpy's names have no namespace among the SciPy-style modules,
so they sit at the top level beside `array_reduce` and `array_astype` (core/schema/functions/runtime.json), as the
task list states; nothing public computed them before (searched: the schema's function and member names `quantile`,
`percentile`, `median`, `nan*`; the Session has no quantile; `quantile` / `percentile` elsewhere are parameters).
GBDT's quantile borders, the conformal order statistic and the survival medians are different operations (a border
search, an exact rank, a survival curve crossing) and keep their own code.

THE OPERATIONS: 0 quantile, 1 percentile, 2 median, 3 nanquantile, 4 nanpercentile, 5 nanmedian.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (ORDER_FN_ADDRESSES): 0 a (float32 words, C order: the call casts any numeric array once), 1 q (float64
    words; 0 for the medians), 2 axis's sequence (float64 elements; 0 unless axis is a sequence)
  ints (ORDER_FN_INTS): 0 a's rank, 1 .. 8 its extents, 9 q's rank, 10 .. 17 its extents, 18 axis's form (0 None, 1 a
    sequence, 2 one int: the union forms' word), 19 axis's int, 20 the sequence's element count, 21 keepdims, 22 method
    (x_prep/order_quantile.mojo ORDER_*: numpy's order), 23 overwrite_input (read by nothing: the caller's array is
    never written, which numpy's `overwrite_input=True` permits), 24 a's dtype word (float32; core/device_write.mojo
    DEVICE_ARRAY_BIT: lent on the device, and an answer that is an array stays there, lane w891)
  floats (ORDER_FN_FLOATS): none read
THE RESULT: a RESULT this entry mints (core/fn_entry_kit.mojo FnResult), one float32 field "result" of numpy's shape:
q's shape followed by a's shape without the reduced axes (with them, of length one, when keepdims); a scalar q and
every axis reduced give a rank-0 field. The medians have no q.

numpy's semantics, kept: `axis` None reduces every axis, an int or a tuple of ints the axes named (an axis out of
range or named twice refused in numpy's words); q in [0, 1] (percentile: [0, 100], divided by 100 in float64 first, as
numpy's true_divide) and of rank 0 .. 2; a line holding a NaN answers NaN (`quantile`, `percentile`, `median`), the
nan* forms skip NaN and answer NaN for a line with none; an empty reduction is refused by `quantile` / `percentile`
(an IndexError, as numpy's, in our own words) and answers NaN for the medians, and the nan* quantiles of an empty array answer numpy's
`nanmean` of it (NaN, a's reduced shape, no q axes). `weights` (numpy's weighted 'inverted_cdf') and `out` are refused
by name (the schema's refuse texts). THE FP32 DIFFERENCE: the values are compared and interpolated in float32 (numpy
computes in the input's float dtype, float64 for float64 input) and subnormal values are flushed to zero; the
interpolation is numpy's own arithmetic for a float32 array and a scalar q (x_prep/order_quantile.mojo).

CARE: everything here runs once per call (the axes, the q words, one x_prep program of six to eight stages on this
library's x_prep transport, one copy of the answer into the field); the work is the program's units, split over the
host's cores or the device's threads. The gather stage exists only when the reduced axes are not already the trailing
ones. No state: a second binary compiling this file holds nothing.
"""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import FnResult, fn_array, fn_numbers, FN_F32, FnIntPtr, FnF64Ptr
from core.fn_words import fn_word_int
from core.env_switches import xprep_r3
from core.soft_f64 import SF64_ONE, SF64_ZERO, sf64_div, sf64_is_nan, sf64_lt, sf64_gt
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.prep_scprep_run import sp_rank_pairs_stages
from x_prep.sc_prep import SP_GROUP_START, SP_ZERO, SP_SCATTER, SP_ORDER_GATHER, SP_ORDER_QUANTILE
from x_prep.order_quantile import (
    ORDER_METHODS, ORDER_OMIT_NAN, ORDER_MEDIAN, ORDER_PICKED, ORDER_PICK_WORDS, order_pick,
)
from core.device_write import on_device
from x_prep.fn_prog_lent import FnProgLent
from x_prep.fn_prog_run import fn_select_plan

comptime ORDER_FN_ABI = "mojolearn.array.order_stats.v1"
comptime ORDER_FN_OPERATION_COUNT = 6
comptime ORDER_FN_OPERATIONS = "0 quantile -;1 percentile -;2 median -;3 nanquantile -;4 nanpercentile -;5 nanmedian -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime ORDER_FN_ADDRESSES = 3
comptime ORDER_FN_INTS = 25
comptime ORDER_FN_FLOATS = 1

comptime ORDER_OP_QUANTILE = 0
comptime ORDER_OP_PERCENTILE = 1
comptime ORDER_OP_MEDIAN = 2
comptime ORDER_OP_NANQUANTILE = 3
comptime ORDER_OP_NANPERCENTILE = 4
comptime ORDER_OP_NANMEDIAN = 5

comptime _A_X = 0
comptime _A_Q = 1
comptime _A_AXIS = 2
comptime _Q_X_RANK = 0
comptime _Q_Q_RANK = 9
comptime _Q_AXIS_FORM = 18
comptime _Q_AXIS_INT = 19
comptime _Q_AXIS_COUNT = 20
comptime _Q_KEEPDIMS = 21
comptime _Q_METHOD = 22
comptime _Q_X_DTYPE = 24

#: the function names, for the refusals' words
comptime _NAMES = "quantile percentile median nanquantile nanpercentile nanmedian"
#: 100.0 as a float64 word (numpy's true_divide(q, 100))
comptime _HUNDRED = UInt64(0x4059000000000000)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _name(op: Int) -> String:
    if op == ORDER_OP_QUANTILE:
        return "quantile"
    if op == ORDER_OP_PERCENTILE:
        return "percentile"
    if op == ORDER_OP_MEDIAN:
        return "median"
    if op == ORDER_OP_NANQUANTILE:
        return "nanquantile"
    if op == ORDER_OP_NANPERCENTILE:
        return "nanpercentile"
    return "nanmedian"


def _reduced_axes(a: FnIntPtr, q: FnIntPtr, rank: Int) raises -> List[Bool]:
    """Which axes are reduced: None every axis, an int or a sequence the axes named (numpy's normalize_axis_tuple and
    its refusals: an axis out of range, an axis named twice)."""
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
            raise Error("ValueError: repeated axis")
        reduced[k] = True
    return reduced^


def _int32_word(u: UInt64) -> Int:
    """A 32-bit pattern (0 .. 2^32 - 1) as the signed int32 value of the same bits (EncProgram.put_ints' words)."""
    var v = Int(u)
    if v >= 2147483648:
        return v - 4294967296
    return v


def _q_bits(a: FnIntPtr, q: FnIntPtr, op: Int, mut qdims: List[Int]) raises -> List[UInt64]:
    """The q values as float64 bit patterns after numpy's checks: rank 0 .. 2, and 0 <= q <= 1 (percentile: q / 100 in
    float64 first, numpy's true_divide, correctly rounded over soft_f64 words so every CPU architecture divides
    alike). Once per call over the q values."""
    var qa = fn_array(a, q, _A_Q, _Q_Q_RANK, -1)
    if not qa.given():
        raise Error("TypeError: " + _name(op) + "() missing 1 required positional argument: 'q'")
    if qa.rank() > 2:
        raise Error("ValueError: q must be a scalar or 1d")
    qdims = qa.dims.copy()
    var count = qa.count()
    var percent = op == ORDER_OP_PERCENTILE or op == ORDER_OP_NANPERCENTILE
    var src = FnF64Ptr(unsafe_from_address=qa.address)
    var bits = List[UInt64](capacity=max(count, 1))
    for k in range(count):  # driver-loop: over the q values (parameters, not data)
        var b = bitcast[DType.uint64](src[unsafe_offset=k])
        if percent:
            b = sf64_div(b, _HUNDRED)
        if sf64_is_nan(b) or sf64_lt(b, SF64_ZERO) or sf64_gt(b, SF64_ONE):
            if percent:
                raise Error("ValueError: Percentiles must be in the range [0, 100]")
            raise Error("ValueError: Quantiles must be in the range [0, 1]")
        bits.append(b)
    return bits^


def _q_words(bits: List[UInt64], omit: Bool, line: Int, method: Int) -> List[Int]:
    """The QW words of SP_ORDER_QUANTILE (x_prep/order_quantile.mojo), once per call over the q values. `quantile` /
    `percentile` (every answered line has the same length `line`): each q's pick, order_pick run here once per q
    (ORDER_PICK_WORDS words; the mode gets ORDER_PICKED). The nan* forms: each q's float64 bits as two words (high,
    low), picked per line by the unit (each line's count of values that are not NaN is its own)."""
    var words = List[Int](capacity=ORDER_PICK_WORDS * max(len(bits), 1))
    for k in range(len(bits)):  # driver-loop: over the q values (parameters, not data)
        var b = bits[k]
        if omit:
            words.append(_int32_word(b >> UInt64(32)))
            words.append(_int32_word(b & UInt64(0xFFFFFFFF)))
        else:
            var pk = order_pick(line, b, method)
            words.append(pk.lo)
            words.append(pk.hi)
            words.append(_int32_word(UInt64(bitcast[DType.uint32](pk.t))))
            words.append(_int32_word(UInt64(bitcast[DType.uint32](pk.omt))))
            words.append(pk.flags)
    return words^


def _run(op: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var name = _name(op)
    var is_median = op == ORDER_OP_MEDIAN or op == ORDER_OP_NANMEDIAN
    var omit = op == ORDER_OP_NANQUANTILE or op == ORDER_OP_NANPERCENTILE or op == ORDER_OP_NANMEDIAN
    var xa = fn_array(a, q, _A_X, _Q_X_RANK, -1)
    var dims = xa.dims.copy()
    var rank = len(dims)
    if rank > 8:
        raise Error("ValueError: mojolearn." + name + ": at most 8 dimensions are supported, got " + String(rank))
    var method = q[unsafe_offset=_Q_METHOD]
    if method < 0 or method >= ORDER_METHODS:
        raise Error("RuntimeError: mojolearn." + name + " entry: method word " + String(method))
    var qdims = List[Int]()
    var qbits = List[UInt64]()
    if not is_median:
        qbits = _q_bits(a, q, op, qdims)
    var nq = len(qbits) if not is_median else 1
    var reduced = _reduced_axes(a, q, rank)
    var keepdims = q[unsafe_offset=_Q_KEEPDIMS] != 0
    # the planned array: the kept axes (C order), then the reduced axes; B lines of L values
    var kept_axes = List[Int]()
    var red_axes = List[Int]()
    for k in range(rank):  # small-loop(the axes: at most 8)
        if reduced[k]:
            red_axes.append(k)
        else:
            kept_axes.append(k)
    var lines = 1
    var line = 1
    for i in range(len(kept_axes)):  # small-loop(the axes)
        lines *= dims[kept_axes[i]]
    for i in range(len(red_axes)):  # small-loop(the axes)
        line *= dims[red_axes[i]]
    var total = lines * line
    # numpy's result shape: q's shape, then a's kept extents (keepdims: every axis, the reduced ones of length 1)
    var red_shape = List[Int]()
    for k in range(rank):  # small-loop(the axes: at most 8)
        if not reduced[k]:
            red_shape.append(dims[k])
        elif keepdims:
            red_shape.append(1)
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F32]
    var fields = FnResult(names^, dtypes^)
    if total == 0 and omit and not is_median:
        # numpy's nanquantile / nanpercentile of an empty array answer its nanmean: NaN in a's reduced shape, no q axes
        _fill_nan(fields.alloc(0, red_shape), lines)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    if line == 0:
        if not is_median:
            # audit w530-t20a: our own words. numpy also refuses an empty reduction (its _quantile indexes the empty
            # axis), but whether its partition or its index raises first is decided in numpy's C code, which is not
            # readable here, so its exact message is not claimed
            raise Error("IndexError: mojolearn." + name + ": the reduced axes hold no values, so there is no "
                + name + " to take")
        # the median of an empty line is numpy's mean of an empty slice: NaN
        _fill_nan(fields.alloc(0, red_shape), lines)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    var out_shape = qdims.copy()
    for i in range(len(red_shape)):  # small-loop(the axes)
        out_shape.append(red_shape[i])
    if len(out_shape) > 8:
        raise Error("ValueError: mojolearn." + name + ": the result would have " + String(len(out_shape))
            + " dimensions; at most 8 are supported")
    var answers = nq * lines
    if answers == 0:
        _ = fields.alloc(0, out_shape)
    else:
        var gather = False
        for i in range(len(red_axes)):  # small-loop(the reduced axes)
            if red_axes[i] != rank - len(red_axes) + i:
                gather = True
        var mode = method
        if omit:
            mode |= ORDER_OMIT_NAN
        if is_median:
            mode |= ORDER_MEDIAN
        var prog = EncProgram(xprep_r3("work"))
        var owners: List[Int] = [a[unsafe_offset=_A_X]]
        var lent = FnProgLent()  # lane w891: a float32 array lent on the device (x_prep/fn_prog_lent.mojo)
        if on_device(q[unsafe_offset=_Q_X_DTYPE]):
            lent.source(0, a[unsafe_offset=_A_X], total)
        var xo = enc_input(prog, total, 0)
        var key = xo
        if gather:
            # the descriptor of SP_ORDER_GATHER: the rank, the planned extents, the caller's C-order strides of them
            var strides = List[Int](length=rank, fill=1)
            var acc = 1
            for kk in range(rank):  # small-loop(the axes: at most 8)
                var k = rank - 1 - kk
                strides[k] = acc
                acc *= dims[k]
            var desc: List[Int] = [rank]
            for i in range(len(kept_axes)):  # small-loop(the axes)
                desc.append(dims[kept_axes[i]])
            for i in range(len(red_axes)):  # small-loop(the axes)
                desc.append(dims[red_axes[i]])
            for i in range(len(kept_axes)):  # small-loop(the axes)
                desc.append(strides[kept_axes[i]])
            for i in range(len(red_axes)):  # small-loop(the axes)
                desc.append(strides[red_axes[i]])
            var dw = prog.put_ints(desc)
            key = prog.work(total)
            prep_program_stage(prog.program, SP_ORDER_GATHER, total, xo, dw, key)
        # THE RANK of x_prep/sc_prep.mojo: each line's sorted chunks and every value's rank, the lines' non-NaN counts,
        # the values scattered to their ranks (one group: a zero group word per value)
        var ranks = prog.work(total)
        var start = prog.work(2 * lines)
        var zero = prog.work(total)
        var seg = prog.work(total)
        var pairs = sp_rank_pairs_stages(prog, key, -1, line, lines, 0, ranks)
        prep_program_stage(prog.program, SP_GROUP_START, 2 * lines, key, -1, line, 1, start, pairs)
        prep_program_stage(prog.program, SP_ZERO, total, zero, 0)
        prep_program_stage(prog.program, SP_SCATTER, total, key, zero, ranks, line, 1, start, seg)
        # the q words: one pick per q, computed here once (quantile / percentile), or the q bits (the nan* forms)
        var qwords = List[Int]()
        if not is_median:
            qwords = _q_words(qbits, omit, line, method)
            if not omit:
                mode |= ORDER_PICKED
        var qw = prog.put_ints(qwords)
        var out = prog.alloc(answers)
        prep_program_stage(prog.program, SP_ORDER_QUANTILE, answers, seg, line, start, lines, qw, mode, out)
        var dst = lent.answer(fields, 0, out_shape, out)
        var ran = lent.run(fn_select_plan().route, prog, owners, fields)
        lent.land(ran, out, dst, answers)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def _fill_nan(dst: Int, count: Int):
    """`count` quiet NaN words at `dst` (an answer numpy defines as NaN; a handful of lines, once per call)."""
    var p = _F32P(unsafe_from_address=dst)
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    for i in range(count):  # driver-loop: over the answer's words (an empty reduction's NaN lines)
        p[unsafe_offset=i] = nan


def order_stats_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                      sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.array.order_stats.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != ORDER_FN_ADDRESSES or np != ORDER_FN_INTS or nf != ORDER_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn array order-statistics entry: the request layout differs")
        if operation < 0 or operation >= ORDER_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn array order-statistics entry: unknown operation " + String(operation)
                + " (of " + _NAMES + ")")
        _run(operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp), result)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
