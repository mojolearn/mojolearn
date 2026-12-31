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
    words; 0 for the medians), 2 axis's sequence (float64 elements; 0 unless axis is a sequence), 3 weights (float64
    words; 0: None), 4 the caller's `out` (float32 words the answer is written into; 0: None)
  ints (ORDER_FN_INTS): 0 a's rank, 1 .. 8 its extents, 9 q's rank, 10 .. 17 its extents, 18 axis's form (0 None, 1 a
    sequence, 2 one int: the union forms' word), 19 axis's int, 20 the sequence's element count, 21 keepdims, 22 method
    (x_prep/order_quantile.mojo ORDER_*: numpy's order), 23 overwrite_input (read by nothing: the caller's array is
    never written, which numpy's `overwrite_input=True` permits), 24 a's dtype word (float32; core/device_write.mojo
    DEVICE_ARRAY_BIT: lent on the device, and an answer that is an array stays there, lane w891), 25 weights' rank,
    26 .. 33 its extents, 34 its dtype word, 35 out's rank, 36 .. 43 its extents, 44 q's dtype word (float32
    where it is lent on the device)
  floats (ORDER_FN_FLOATS): none read
THE RESULT: a RESULT this entry mints (core/fn_entry_kit.mojo FnResult), one float32 field "result" of numpy's shape:
q's shape followed by a's shape without the reduced axes (with them, of length one, when keepdims); a scalar q and
every axis reduced give a rank-0 field. The medians have no q.

numpy's semantics, kept: `axis` None reduces every axis, an int or a tuple of ints the axes named (an axis out of
range or named twice refused in numpy's words); q in [0, 1] (percentile: [0, 100], divided by 100 in float64 first, as
numpy's true_divide) and of rank 0 .. 2; a line holding a NaN answers NaN (`quantile`, `percentile`, `median`), the
nan* forms skip NaN and answer NaN for a line with none; an empty reduction is refused by `quantile` / `percentile`
(an IndexError, as numpy's, in our own words) and answers NaN for the medians, and the nan* quantiles of an empty array answer numpy's
`nanmean` of it (NaN, a's reduced shape, no q axes). `weights` is numpy's: method 'inverted_cdf' alone, a's shape or
the reduced axes' own, in numpy's refusals (x_prep/order_quantile.mojo THE WEIGHTED QUANTILE). `out` takes the answer
in the caller's host array, and the RESULT is then empty (a float64 one is widened by the call). THE FP32 DIFFERENCE: the values are compared and interpolated in float32 (numpy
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
from core.fn_entry_kit import FnArray, FnResult, fn_array, fn_numbers, FN_F32, FnIntPtr, FnF64Ptr
from core.fn_words import fn_word_int
from core.env_switches import xprep_r3
from core.soft_f64 import SF64_ONE, SF64_ZERO, sf64_div, sf64_is_nan, sf64_lt, sf64_gt
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.prep_scprep_run import sp_rank_pairs_stages
from x_prep.sc_prep import SP_GROUP_START, SP_ZERO, SP_SCATTER, SP_ORDER_GATHER, SP_ORDER_QUANTILE
from x_prep.order_quantile import (
    ORDER_INVERTED_CDF, ORDER_METHODS, ORDER_OMIT_NAN, ORDER_MEDIAN, ORDER_PICKED, ORDER_PICK_WORDS, ORDER_WEIGHT,
    ORDER_WEIGHT_FOLD, ORDER_WEIGHT_PLACE, ORDER_WEIGHT_SUM, ORDER_WEIGHT_TAKE, order_pick, order_weight_chunk,
)
from core.device_write import on_device
from x_prep.fn_prog_lent import FnProgLent
from x_prep.order_q_lent import order_q_there
from x_prep.fn_prog_run import fn_select_plan

comptime ORDER_FN_ABI = "mojolearn.array.order_stats.v1"
comptime ORDER_FN_OPERATION_COUNT = 6
comptime ORDER_FN_OPERATIONS = "0 quantile -;1 percentile -;2 median -;3 nanquantile -;4 nanpercentile -;5 nanmedian -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime ORDER_FN_ADDRESSES = 5
comptime ORDER_FN_INTS = 45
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
comptime _A_WEIGHTS = 3
comptime _A_OUT = 4
comptime _Q_W_RANK = 25
comptime _Q_W_DTYPE = 34
comptime _Q_OUT_RANK = 35
comptime _Q_Q_DTYPE = 44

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


def _reduced_axes(a: FnIntPtr, q: FnIntPtr, rank: Int, mut order: List[Int]) raises -> List[Bool]:
    """Which axes are reduced: None every axis, an int or a sequence the axes named (numpy's normalize_axis_tuple and
    its refusals: an axis out of range, an axis named twice). `order`: the named ones, counted from the start, as they were
    named (empty for None): the axes of weights that are one line's."""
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
        order.append(k)
    return reduced^


def _method_name(method: Int) -> String:
    """numpy's word of a method code (x_prep/order_quantile.mojo ORDER_*), for a refusal."""
    var words: List[String] = [
        "inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf", "hazen", "weibull", "linear",
        "median_unbiased", "normal_unbiased", "lower", "higher", "midpoint", "nearest",
    ]
    return words[method].copy()


def _one_line_of_weights(wa: FnArray, dims: List[Int], form: Int, order: List[Int], method: Int) raises -> Bool:
    """numpy's rules for `weights` (`quantile`, `_weights_are_valid`): method 'inverted_cdf' alone; a's shape (False), or, with an
    axis given, the reduced axes' own extents in the order they were named (True: the same weights for every line)."""
    if method != ORDER_INVERTED_CDF:
        raise Error("ValueError: Only method 'inverted_cdf' supports weights. Got: " + _method_name(method) + ".")
    var same = wa.rank() == len(dims)
    for k in range(len(dims) if same else 0):  # small-loop(the axes: at most 8)
        same = same and wa.dims[k] == dims[k]
    if same:
        return False
    if form == 0:
        raise Error("TypeError: Axis must be specified when shapes of a and weights differ.")
    var fits = wa.rank() == len(order)
    for k in range(len(order) if fits else 0):  # small-loop(the axes named)
        fits = fits and wa.dims[k] == dims[order[k]]
    if not fits:
        raise Error("ValueError: Shape of weights must be consistent with shape of a along specified axis.")
    return True


def _weight_lines(mut prog: EncProgram, wo: Int, extents: List[Int], strides: List[Int]) -> Int:
    """The weights at `wo` (two words each) as planned lines: read at `strides`, the caller's C-order stride of each planned
    axis, or `wo` itself where they already lie so."""
    var rank = len(extents)
    var count = 1
    var laid = True
    for kk in range(rank):  # small-loop(the axes: at most 8)
        var k = rank - 1 - kk
        laid = laid and (extents[k] == 1 or strides[k] == count)
        count *= extents[k]
    if laid:
        return wo
    var desc: List[Int] = [rank + 1]
    for k in range(rank):  # small-loop(the axes)
        desc.append(extents[k])
    desc.append(2)
    for k in range(rank):  # small-loop(the axes)
        desc.append(2 * strides[k])
    desc.append(1)
    var dst = prog.work(2 * count)
    var plan = prog.put_ints(desc)
    prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * count, wo, plan, dst)
    return dst


def _strides_of(dims: List[Int]) -> List[Int]:
    """The C-order strides of an array of these extents."""
    var strides = List[Int](length=len(dims), fill=1)
    var acc = 1
    for kk in range(len(dims)):  # small-loop(the axes: at most 8)
        var k = len(dims) - 1 - kk
        strides[k] = acc
        acc *= dims[k]
    return strides^


def _home(mut fields: FnResult, shape: List[Int], to: FnArray, name: String) raises -> Int:
    """Where the host answer goes: the caller's `out`, of the answer's own shape, or the RESULT's field."""
    if not to.given():
        return fields.alloc(0, shape)
    var same = to.rank() == len(shape)
    for k in range(len(shape) if same else 0):  # small-loop(the axes: at most 8)
        same = same and to.dims[k] == shape[k]
    if not same:
        raise Error("ValueError: mojolearn." + name + ": out does not have the shape of the result")
    return to.address


def _mint(result: Int, mut fields: FnResult, to: FnArray) raises:
    """The RESULT; none where the answer went into the caller's `out`."""
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0 if to.given() else fields.mint()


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
    if on_device(q[unsafe_offset=_Q_Q_DTYPE]):
        return List[UInt64]()  # (lent on the device: its words are made there, x_prep/order_q_lent.mojo)
    var percent = _is_percent(op)
    var src = FnF64Ptr(unsafe_from_address=qa.address)
    var bits = List[UInt64](capacity=max(count, 1))
    for k in range(count):  # driver-loop: over the q values (parameters, not data)
        var b = bitcast[DType.uint64](src[unsafe_offset=k])
        if percent:
            b = sf64_div(b, _HUNDRED)
        if sf64_is_nan(b) or sf64_lt(b, SF64_ZERO) or sf64_gt(b, SF64_ONE):
            raise _q_refusal(op)
        bits.append(b)
    return bits^


def _is_percent(op: Int) -> Bool:
    return op == ORDER_OP_PERCENTILE or op == ORDER_OP_NANPERCENTILE


def _q_refusal(op: Int) -> Error:
    """numpy's words for a q out of its range."""
    if _is_percent(op):
        return Error("ValueError: Percentiles must be in the range [0, 100]")
    return Error("ValueError: Quantiles must be in the range [0, 1]")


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
    var nq = 1
    for k in range(len(qdims)):  # small-loop(q's axes: at most two)
        nq *= qdims[k]
    # q lent on the device: its words made there, in rooms of the call's record; its range refused before anything else
    var lent = FnProgLent()  # lane w891: a float32 array lent on the device (x_prep/fn_prog_lent.mojo)
    var q_there = 0
    if not is_median and nq > 0 and on_device(q[unsafe_offset=_Q_Q_DTYPE]):
        q_there = lent.answers.room(2 * nq)
        var refused = lent.answers.room(1, True)
        if not order_q_there(a[unsafe_offset=_A_Q], nq, _is_percent(op), q_there, refused):
            raise _q_refusal(op)
    var order = List[Int]()
    var reduced = _reduced_axes(a, q, rank, order)
    # numpy's weights (THE WEIGHTED QUANTILE, x_prep/order_quantile.mojo) and the caller's `out`
    var wa = fn_array(a, q, _A_WEIGHTS, _Q_W_RANK, _Q_W_DTYPE)
    var one_line = False
    if wa.given():
        one_line = _one_line_of_weights(wa, dims, fn_word_int(q, _Q_AXIS_FORM), order, method)
    var to = fn_array(a, q, _A_OUT, _Q_OUT_RANK, -1)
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
        _fill_nan(_home(fields, red_shape, to, name), lines)
        _mint(result, fields, to)
        return
    if line == 0:
        if not is_median:
            # audit w530-t20a: our own words. numpy also refuses an empty reduction (its _quantile indexes the empty
            # axis), but whether its partition or its index raises first is decided in numpy's C code, which is not
            # readable here, so its exact message is not claimed
            raise Error("IndexError: mojolearn." + name + ": the reduced axes hold no values, so there is no "
                + name + " to take")
        # the median of an empty line is numpy's mean of an empty slice: NaN
        _fill_nan(_home(fields, red_shape, to, name), lines)
        _mint(result, fields, to)
        return
    var out_shape = qdims.copy()
    for i in range(len(red_shape)):  # small-loop(the axes)
        out_shape.append(red_shape[i])
    if len(out_shape) > 8:
        raise Error("ValueError: mojolearn." + name + ": the result would have " + String(len(out_shape))
            + " dimensions; at most 8 are supported")
    var answers = nq * lines
    if answers == 0:
        _ = _home(fields, out_shape, to, name)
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
        if on_device(q[unsafe_offset=_Q_X_DTYPE]):
            lent.source(0, a[unsafe_offset=_A_X], total)
        # an `out` of another shape is refused before the run; without one the answer's home is `lent.answer`'s, below
        var home = _home(fields, out_shape, to, name) if to.given() else 0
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
        # the q words: one pick per q, computed here once (quantile / percentile), or the q bits (the nan* forms, and a q
        # lent on the device: each item picks its own, the same pick)
        if wa.given():
            owners.append(wa.address)
        var qw: Int
        if q_there != 0:
            owners.append(q_there)
            lent.source(len(owners) - 1, q_there, 2 * nq)
            qw = enc_input(prog, 2 * nq, len(owners) - 1)
        else:
            var qwords = List[Int]()
            if not is_median:
                qwords = _q_words(qbits, omit or wa.given(), line, method)
                if not omit:
                    mode |= ORDER_PICKED
            qw = prog.put_ints(qwords)
        var out = prog.alloc(answers)
        var flags = 0
        if wa.given():
            var held = wa.count()
            if on_device(wa.dtype):
                lent.source(1, wa.address, 2 * held)
            var extents = List[Int]()
            var strides = List[Int]()
            if one_line:
                var own = _strides_of(wa.dims)
                for i in range(len(red_axes)):  # small-loop(the reduced axes, in the planned array's order)
                    for k in range(len(order)):  # small-loop(where the caller named this one)
                        if order[k] == red_axes[i]:
                            extents.append(wa.dims[k])
                            strides.append(own[k])
            else:
                var own = _strides_of(dims)
                for i in range(len(kept_axes)):  # small-loop(the axes)
                    extents.append(dims[kept_axes[i]])
                    strides.append(own[kept_axes[i]])
                for i in range(len(red_axes)):  # small-loop(the axes)
                    extents.append(dims[red_axes[i]])
                    strides.append(own[red_axes[i]])
            var wo = enc_input(prog, 2 * held, 1)
            var weights = _weight_lines(prog, wo, extents, strides)
            # each value's weight at its rank (0 behind the last one), the chunks' sums, their running totals, the answers
            var kind = ORDER_WEIGHT | (ORDER_OMIT_NAN if omit else 0)
            var nothing = prog.put_ints([0, 0])  # the START of an empty line (THE WEIGHTED QUANTILE)
            var chunk = order_weight_chunk(line)
            var nch = (line + chunk - 1) // chunk
            flags = prog.alloc(2)
            var sorted_w = prog.work(2 * total)
            var rec = prog.work(2 * lines * (nch + 2))  # a line's chunks, its total, and whether a NaN of it has a weight
            prep_program_stage(prog.program, SP_ZERO, 2, flags, 0)
            prep_program_stage(prog.program, SP_ZERO, 2 * total, sorted_w, 0)
            prep_program_stage(prog.program, SP_ZERO, 2 * lines * (nch + 2), rec, 0)
            prep_program_stage(prog.program, SP_ORDER_QUANTILE, total, ranks, line, nothing, 1, weights,
                               kind | ORDER_WEIGHT_PLACE, sorted_w, 1 if one_line else 0, flags, rec, nch)
            prep_program_stage(prog.program, SP_ORDER_QUANTILE, lines * nch, sorted_w, line, nothing, 1, chunk,
                               kind | ORDER_WEIGHT_SUM, rec, nch)
            prep_program_stage(prog.program, SP_ORDER_QUANTILE, lines, 0, line, nothing, 1, 0, kind | ORDER_WEIGHT_FOLD,
                               rec, nch)
            prep_program_stage(prog.program, SP_ORDER_QUANTILE, answers, seg, line, nothing, 1, qw, kind | ORDER_WEIGHT_TAKE,
                               out, nch, flags, chunk, start, lines, rec, sorted_w)
        else:
            prep_program_stage(prog.program, SP_ORDER_QUANTILE, answers, seg, line, start, lines, qw, mode, out)
        var dst = home if to.given() else lent.answer(fields, 0, out_shape, out)
        var ran = lent.run(fn_select_plan().route, prog, owners, fields)
        if wa.given():
            var said = _F32P(unsafe_from_address=ran.address() + 4 * flags)
            if bitcast[DType.uint32](said[unsafe_offset=0]) != 0:
                raise Error("ValueError: Weights must be non-negative.")
            if bitcast[DType.uint32](said[unsafe_offset=1]) != 0:
                raise Error("ValueError: Weights included NaN, inf or were all zero.")
        lent.land(ran, out, dst, answers)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields, to)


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
