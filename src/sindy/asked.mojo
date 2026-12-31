# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT AN IDENTIFICATION ASKS OF OTHER FAMILIES, each a public function called by its name through the C interface as a caller calls it
(core/verify_c.mojo), so that no second copy of it stands here and an edit of it rebuilds nothing here:
  signal.savgol_coeffs   the weights of a smoothing window (`savgol_table`)
  fftpack.diff           the derivative of a periodic sequence through its frequencies (`periodic_slope`)
  interpolate.splrep, splev   the smoothing spline of a trajectory, its values and its slopes (`spline_slopes`)
(integrate.solve_ivp: sindy/simulate.mojo.) Once a call of the derivative; the answers are freed on every way out. State: none."""
from core.c_array_block import CArrayBlock
from core.d64_words import dv, dw
from core.device_array_rule import device_lend_record, device_lend_word
from core.fn_f5_shared import f5_lent
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT
from core.result_store import result_at, result_field
from core.verify_c import verify_c_function_call, verify_c_function_find, verify_c_result_free
from optimize.word_column import WordColumn


def _whole(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def _lend(mut block: CArrayBlock, key: String, address: Int, dtype: Int, dims: List[Int], there: Bool):
    """An array of the call, where it lies: on the host or (`there`) on the device."""
    if there:
        block.add_described(key, device_lend_record(address, dtype, dims), device_lend_word(dtype), dims)
    else:
        block.add(key, address, dtype, dims)


def _lend_answer(mut block: CArrayBlock, handle: Int, name: String) raises:
    """The float64 answer `name` of an earlier call, where that left it."""
    var kept = result_at(handle)
    ref made = kept[].arrays[result_field(kept, name)]
    var on = made.on_device()
    var dims: List[Int] = [made.count()]
    _lend(block, name, made.device_word(0) if on else Int(made.data.unsafe_ptr()), MEMBER_F64, dims, on)


def spline_slopes[C: WordColumn](mut c: C, src: Int, values: Int, slopes: Int, lines: Int, n: Int, starts: List[Int], coords: Int, degree: Int,
                                  smoothing: Float64, periodic: Bool) raises:
    """Of each of the `lines` rows of n numbers at `src`, and of each trajectory of it, the spline of `degree` that interpolate.splrep makes with
    s = `smoothing` over the times at `coords`: its values into `values` and its slopes into `slopes`. The times come to the host, where
    splrep chooses the knots of a smoothing spline."""
    var words = c.take(coords, n)  # (waits, so before the room is asked for)
    var times = List[Float64](capacity=n)
    for k in range(n):  # admission: the times
        times.append(dv(words[k]))
    var given = c.lend_room(lines * n)
    c.give(src, lines * n, given, False, not MEMBER_ROUTE_COLUMN_HOST)
    var fit = verify_c_function_find(String("interpolate.splrep"))
    var evaluate = verify_c_function_find(String("interpolate.splev"))
    var made = List[Int]()  # every answer, freed once what is loaded from them has been
    try:
        for line in range(lines):  # driver-loop: over the curves (splrep fits one a call: each has knots of its own)
            for k in range(len(starts) - 1):  # driver-loop: over the trajectories
                var first = starts[k]
                var dims: List[Int] = [starts[k + 1] - first]
                var x_at = Int(times.unsafe_ptr()) + 8 * first
                var block = CArrayBlock()
                block.add(String("x"), x_at, MEMBER_F64, dims)
                _lend(block, String("y"), given + 4 * (line * n + first), MEMBER_F32, dims, not MEMBER_ROUTE_COLUMN_HOST)
                var keys: List[String] = [String("k"), String("s"), String("per")]
                var settings = List[SchemaValue]()
                settings.append(_whole(degree))
                settings.append(SchemaValue(SCHEMA_VALUE_FLOAT, smoothing, String("")))
                settings.append(_whole(1 if periodic else 0))
                var spline = verify_c_function_call(fit, keys, settings, block.keys, block.datas, block.ranks, block.shapes, block.dtypes, 0, 0)
                made.append(spline)
                _ = len(block.extents)  # read through their addresses during the call
                _ = len(block.descs)
                for der in range(2):  # small-loop(the values, the slopes)
                    var at_block = CArrayBlock()
                    at_block.add(String("x"), x_at, MEMBER_F64, dims)
                    _lend_answer(at_block, spline, String("t"))
                    _lend_answer(at_block, spline, String("c"))
                    var names: List[String] = [String("k"), String("der")]
                    var orders = List[SchemaValue]()
                    orders.append(_whole(degree))
                    orders.append(_whole(der))
                    var answer = verify_c_function_call(evaluate, names, orders, at_block.keys, at_block.datas, at_block.ranks, at_block.shapes,
                                                        at_block.dtypes, 0, 0)
                    made.append(answer)
                    _ = len(at_block.extents)  # as above
                    _ = len(at_block.descs)
                    var kept = result_at(answer)
                    ref y = kept[].arrays[result_field(kept, String("y"))]
                    var on = y.on_device()
                    c.load((values if der == 0 else slopes) + line * n + first, y.device_word(0) if on else Int(y.data.unsafe_ptr()), dims[0], True, on)
        c.finish()
    except problem:
        for k in range(len(made)):  # small-loop(the answers)
            verify_c_result_free(made[k])
        raise problem^
    _ = len(times)  # read through its address by every call above
    for k in range(len(made)):  # small-loop(the answers)
        verify_c_result_free(made[k])


def savgol_table(window: Int, degree: Int) raises -> List[UInt64]:
    """Row e: the weights of the `window` samples in the value, at the e-th of them, of the polynomial of `degree` that fits them best. The
    window is the same read backwards, so the second half of the rows are the first ones so read."""
    var function = verify_c_function_find(String("signal.savgol_coeffs"))
    var table = List[UInt64](length=window * window, fill=UInt64(0))
    for e in range(window // 2 + 1):  # small-loop(the places of a window, at most 32)
        var keys: List[String] = [String("window_length"), String("polyorder"), String("pos"), String("use")]
        var values = List[SchemaValue]()
        values.append(_whole(window))
        values.append(_whole(degree))
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, Float64(e), String("")))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("dot")))
        var handle = verify_c_function_call(function, keys, values, List[String](), List[Int](), List[Int64](), List[Int](), List[Int64](), 0, 0)
        try:
            var kept = result_at(handle)
            var row = f5_lent[DType.float64](Int(kept[].arrays[result_field(kept, String("c"))].data.unsafe_ptr()), window)
            for k in range(window):  # small-loop(the window)
                table[e * window + k] = dw(row[k])
                table[(window - 1 - e) * window + window - 1 - k] = dw(row[k])
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)
    return table^


def periodic_slope[C: WordColumn](mut c: C, src: Int, dst: Int, lines: Int, n: Int, order: Int, period: Float64) raises:
    """The derivative of `order` of each of the `lines` rows of n numbers at `src`, one period each, into `dst`. A negative period gives the
    transposed product: the derivative's matrix is its transpose times (-1)^order, and so is that of the axis read backwards. fftpack.diff
    takes and answers float32, where the caller's samples are float32 too."""
    var count = lines * n
    var given = c.lend_room(count)
    c.give(src, count, given, False, not MEMBER_ROUTE_COLUMN_HOST)
    var keys: List[String] = [String("order"), String("period")]
    var values = List[SchemaValue]()
    values.append(_whole(order))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, period, String("")))
    var dims: List[Int] = [lines, n]
    var block = CArrayBlock()
    _lend(block, String("x"), given, MEMBER_F32, dims, not MEMBER_ROUTE_COLUMN_HOST)
    var handle = verify_c_function_call(verify_c_function_find(String("fftpack.diff")), keys, values, block.keys, block.datas, block.ranks,
                                        block.shapes, block.dtypes, 0, 0)
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(block.descs)
    try:
        var kept = result_at(handle)
        if len(kept[].arrays) != 1 or kept[].arrays[0].count() != count:
            raise Error("RuntimeError: mojolearn sindy entry: the periodic derivative has another shape than its samples")
        ref y = kept[].arrays[0]
        var on = y.on_device()
        c.load(dst, y.device_word(0) if on else Int(y.data.unsafe_ptr()), count, False, on)
        c.finish()  # (the answer is freed below, and with this wait the room)
    except problem:
        verify_c_result_free(handle)
        raise problem^
    verify_c_result_free(handle)
