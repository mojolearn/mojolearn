# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of the special functions (lane w530-t1, 2026-12-20; core/function_route.mojo THE ROUTE ROWS):

  mojolearn.special.functions.v1        core/special_fn_entry.mojo: the public functions of mojolearn.special (SciPy's
                                        scipy.special ufuncs), the host instance on the CPU column and the device
                                        instance on a GPU column (`comptime if MEMBER_ROUTE_COLUMN_HOST`: a host build
                                        never elaborates the device one), no companion
  mojolearn.special.bessel.v1           core/special_bessel_entry.mojo: kv, kve, k0 and k1 (lane w740), the same way

Held by the series unit of the split library (tools/ops/capi_units.json). No state (a plan holds the row it returns);
once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.special_bessel_entry import special_bessel_fn_v1, BESSEL_FN_ABI, BESSEL_FN_OPERATION_COUNT
from core.special_fn_entry import special_fn_entry_v1, SPECIAL_FN_ABI, SPECIAL_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SPECIAL_ROUTE_TABLES = "mojolearn.special.functions.v1, mojolearn.special.bessel.v1"


def fn_special_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == SPECIAL_FN_ABI or table == BESSEL_FN_ABI


def fn_special_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SPECIAL_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(special_fn_entry_v1[False],
                                          entry_ref_word(m, v, SPECIAL_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(special_fn_entry_v1[True],
                                          entry_ref_word(m, v, SPECIAL_FN_OPERATION_COUNT)))
    if table == BESSEL_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(special_bessel_fn_v1[False],
                                          entry_ref_word(m, v, BESSEL_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(special_bessel_fn_v1[True],
                                          entry_ref_word(m, v, BESSEL_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no special-function row for table '" + table + "'")
