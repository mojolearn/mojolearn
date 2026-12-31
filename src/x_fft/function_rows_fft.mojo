# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the FFT table (lane P3-F3b, 2026-12-06; core/function_route.mojo THE ROUTE ROWS), moved
unchanged out of decomposition/function_rows_f3b.mojo by lane untangle2-map (2026-12-09), so the signal unit that
holds the FFT code serves its table (untangle-classical-AUDIT F, O5):

  mojolearn.fft.functions.v1            x_fft/fn_entry.mojo: the eighteen mojolearn.fft functions, with the FFT program
                                        entry of THIS column as its companion at address 2 (x_fft/host/native_entry.mojo
                                        `fft_host_native_v1` on the CPU column, x_fft/native_entry.mojo `fft_native_v1`
                                        on a GPU column: the entries the Python door's `x_fft_run_elsewhere` reaches)
  mojolearn.fft.real.v1                 x_fft/real_fn_entry.mojo (lane w752): the cosine, sine and Hankel transforms and
                                        the fast lengths; the column is named at compile time, so no companion
  mojolearn.fftpack.v1                  x_fft/fftpack_entry.mojo: FFTPACK's own order of a real transform and its operators on
                                        periodic sequences; as the table before it

No state (a plan holds the row it returns); once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_fft.fn_entry import fft_fn_entry_v1, FFT_FN_ABI, FFT_FN_OPERATION_COUNT
from x_fft.fftpack_entry import PACK_FN_ABI, PACK_FN_OPERATION_COUNT, fftpack_fn_v1
from x_fft.host.native_entry import fft_host_native_v1
from x_fft.native_entry import fft_native_v1
from x_fft.real_fn_entry import RF_ABI, RF_OPERATION_COUNT, fft_real_fn_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_FFT_ROUTE_TABLES = "mojolearn.fft.functions.v1, mojolearn.fft.real.v1, mojolearn.fftpack.v1"


def fn_fft_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == FFT_FN_ABI or table == RF_ABI or table == PACK_FN_ABI


def fn_fft_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == FFT_FN_ABI:
        var route = FunctionRoute(EntryRef(fft_fn_entry_v1, entry_ref_word(m, v, FFT_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(2, fft_host_native_v1)
        else:
            route.companion(2, fft_native_v1)
        return route^
    if table == RF_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(fft_real_fn_v1[False], entry_ref_word(m, v, RF_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(fft_real_fn_v1[True], entry_ref_word(m, v, RF_OPERATION_COUNT)))
    if table == PACK_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(fftpack_fn_v1[False], entry_ref_word(m, v, PACK_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(fftpack_fn_v1[True], entry_ref_word(m, v, PACK_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no FFT row for table '" + table + "'")
