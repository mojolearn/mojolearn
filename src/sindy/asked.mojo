# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT AN IDENTIFICATION ASKS OF OTHER FAMILIES, each a public function called by its name through the C interface as a caller calls it
(core/verify_c.mojo), so that no second copy of it stands here and an edit of it rebuilds nothing here:
  signal.savgol_coeffs   the weights of a smoothing window (`savgol_table`)
  fftpack.diff           the derivative of a periodic sequence through its frequencies (`periodic_slope`)
(integrate.solve_ivp: sindy/simulate.mojo.) Once a call of the derivative; the answers are freed on every way out. State: none."""
from core.c_array_block import CArrayBlock
from core.d64_words import dw
from core.device_array_rule import device_lend_record, device_lend_word
from core.fn_f5_shared import f5_lent
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT
from core.result_store import result_at, result_field
from core.verify_c import verify_c_function_call, verify_c_function_find, verify_c_result_free
from sindy.column import SindyColumn


def _whole(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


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


def periodic_slope[C: SindyColumn](mut c: C, src: Int, dst: Int, lines: Int, n: Int, order: Int, period: Float64) raises:
    """The derivative of `order` of each of the `lines` rows of n numbers at `src`, one period each, into `dst`. A negative period gives the
    transposed product: the derivative's matrix is its transpose times (-1)^order, and so is that of the axis read backwards. fftpack.diff
    takes and answers float32, where the caller's samples are float32 too."""
    var count = lines * n
    var given = c.room(count)
    c.give(src, count, given, not MEMBER_ROUTE_COLUMN_HOST)
    var keys: List[String] = [String("order"), String("period")]
    var values = List[SchemaValue]()
    values.append(_whole(order))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, period, String("")))
    var dims: List[Int] = [lines, n]
    var block = CArrayBlock()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        block.add(String("x"), given, MEMBER_F32, dims)
    else:
        block.add_described(String("x"), device_lend_record(given, MEMBER_F32, dims), device_lend_word(MEMBER_F32), dims)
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
