# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF scipy.constants' FUNCTIONS: the table "mojolearn.constants.functions.v1", one `NativeDescriptorCall` a column
(`constants_fn_v1[DEVICE]`). core/schema/functions/constants.json describes the public functions; the named constants and
physical_constants are data of every language's package (core/schema/constants/scipy_constants.json) and have no call.

THE OPERATIONS: 0 value, 1 unit, 2 precision, 3 find, 4 convert_temperature, 5 lambda2nu, 6 nu2lambda.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (CF_ADDRESSES): 0 a name's bytes or a part of one, 1 the values
  ints (CF_INTS): 0 the bytes' count; the values' rank at 1, extents 2 .. 9, dtype 10; 11, 12 the old and the new scale
    (constants/convert.mojo SCALE_*)
THE RESULT: one field, minted here. The values are read where a session has them and such a call's answer stays there. The table's
functions read text on the host, on every column.

CARE: once per call; the one loop over data is constants/convert.mojo's. No state."""
from core.d64_words import dw
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FN_F64, FnIntPtr, FnResult, field_f64, field_text, fields_mint, fn_array, fn_text
from core.fn_f5_shared import f5_text_field
from core.host_ran import HOST_RAN_REPORTS
from core.lent_wide import LentWide
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray, result_ran_on_cpu
from constants.convert import (
    CONVERT_LIGHT, CONVERT_TEMPERATURE, Conversion, convert_values, scale_from_kelvin, scale_to_kelvin,
)
from constants.lookup import codata_names, codata_row

comptime CF_ABI = "mojolearn.constants.functions.v1"
comptime CF_OPERATION_COUNT = 7
comptime CF_OPERATIONS = "0 value -;1 unit -;2 precision -;3 find -;4 convert_temperature -;5 lambda2nu -;6 nu2lambda -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime CF_ADDRESSES = 2
comptime CF_INTS = 13
comptime CF_FLOATS = 0

comptime CF_VALUE = 0
comptime CF_UNIT = 1
comptime CF_PRECISION = 2
comptime CF_FIND = 3
comptime CF_TEMPERATURE = 4

#: the speed of light in vacuum (m / s), exact by the definition of the metre
comptime _LIGHT = Float64(299792458.0)


def _of_table(operation: Int, text: String) raises -> Int:
    """value, unit, precision or find: the RESULT's handle."""
    var fields = List[ResultArray]()
    if operation == CF_FIND:
        fields.append(field_text("keys", codata_names(text)))
    else:
        var row = codata_row(text)
        if operation == CF_VALUE:
            fields.append(field_f64("value", row.value))
        elif operation == CF_UNIT:
            var units: List[String] = [row.unit]
            fields.append(f5_text_field("unit", units, 0))
        else:
            fields.append(field_f64("precision", row.uncertainty / row.value))
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(fields, "the table of constants is a text, read on the host")
    return fields_mint(fields^)


def _converted[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """convert_temperature, lambda2nu or nu2lambda."""
    var x = fn_array(a, q, 1, 1, 10)
    var n = x.count()
    var x_there = on_device_array(x)
    var fields = FnResult([String("result")], [FN_F64])
    var there = LentAnswers(x_there and n > 0)
    var y = there.alloc(fields, 0, x.dims)
    if operation == CF_TEMPERATURE:
        var by = Conversion(scale_to_kelvin(q[unsafe_offset=11]), scale_from_kelvin(q[unsafe_offset=12]))
        convert_values[DEVICE, CONVERT_TEMPERATURE](x.address, x_there, y, there.there, n, by)
    else:
        var light = SIMD[DType.uint64, 4](dw(_LIGHT), 0, 0, 0)
        convert_values[DEVICE, CONVERT_LIGHT](x.address, x_there, y, there.there, n, Conversion(light, light))
    there.give(fields)
    return fields.mint()


def constants_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.constants.functions.v1" on the column DEVICE names (module note)."""
    try:
        if na != CF_ADDRESSES or np != CF_INTS or nf != CF_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn.constants entry: the request layout differs")
        if operation < 0 or operation >= CF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.constants entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var made: Int
        if operation < CF_TEMPERATURE:
            made = _of_table(operation, fn_text(a[unsafe_offset=0], q[unsafe_offset=0]))
        else:
            var wide = LentWide(aa, na, pp, np)  # (float32 or int32 values on the device widened there)
            wide.ranked(1, 10, 1)
            made = _converted[DEVICE](operation, FnIntPtr(unsafe_from_address=wide.aa), FnIntPtr(unsafe_from_address=wide.pp))
            wide.keep()
        FnIntPtr(unsafe_from_address=result)[] = made
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
