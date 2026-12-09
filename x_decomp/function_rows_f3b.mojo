# SPDX-License-Identifier: Apache-2.0
"""The function route rows of lane P3-F3b (2026-12-06; core/function_route.mojo THE ROUTE ROWS): two entry tables.

  mojolearn.fft.functions.v1            x_fft/fn_entry.mojo: the eighteen mojolearn.fft functions, with the FFT program
                                        entry of THIS column as its companion at address 2 (x_fft/host/native_entry.mojo
                                        `fft_host_native_v1` on the CPU column, x_fft/native_entry.mojo `fft_native_v1`
                                        on a GPU column: the entries the Python door's `x_fft_run_elsewhere` reaches)
  mojolearn.decomposition.functions.v1  x_decomp/fn_entry.mojo: the seven top-level decomposition functions, with the
                                        x_decomp table of THIS column as its companion at address 5 (the tables the
                                        Python door's `decomp_kit_unpack` resolves), that table's layout word OR-ed into
                                        int 0, and the kit's bits into int 1: the image's DK_HAS_* words
                                        (core/member_route_rows_fam2e.mojo `_xdecomp_present`, the one rule the XDecomp
                                        member rows use) << DECOMP_FN_KIT_SHIFT, and DECOMP_FN_KIT_RESIDENT on a GPU
                                        column (the image exports x_decomp_dev_ew: `decomp_kit_unpack`'s `resident`)

The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (WIRING LINES of
~/mojolearn-evidence/briefs-20261206/p3-f3b-RESULT.md). No state (a plan holds the row it returns); once per function
per process, at its plan."""
from core.function_call import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from decomposition.member_route_rows_fam2e import _xdecomp_present
from x_fft.fn_entry import fft_fn_entry_v1, FFT_FN_ABI, FFT_FN_OPERATION_COUNT
from x_fft.host.native_entry import fft_host_native_v1
from x_fft.native_entry import fft_native_v1
from x_decomp.fn_entry import (
    decomp_fn_entry_v1, DECOMP_FN_ABI, DECOMP_FN_OPERATION_COUNT, DECOMP_FN_KIT_RESIDENT, DECOMP_FN_KIT_SHIFT,
)
from x_decomp.descriptor_schema import XD_OPERATION_COUNT
# the column's x_decomp table: the linalg stack's coarse entry (x_decomp/seam_linalg.mojo, sub-lane split-stack-linalg:
# once per function plan; a split build asks the linalg unit)
from x_decomp.seam_linalg import seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F3B_ROUTE_TABLES = "mojolearn.fft.functions.v1, mojolearn.decomposition.functions.v1"


def fn_f3b_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == FFT_FN_ABI or table == DECOMP_FN_ABI


def fn_f3b_route(table: String) raises -> FunctionRoute:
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
    if table == DECOMP_FN_ABI:
        var route = FunctionRoute(EntryRef(decomp_fn_entry_v1, entry_ref_word(m, v, DECOMP_FN_OPERATION_COUNT)))
        # the kit's table word and bits (x_decomp/fn_entry.mojo THE KIT): ints 0 and 1 hold 0 before the route's OR
        route.or_word(0, entry_ref_word(m, v, XD_OPERATION_COUNT))
        var bits = _xdecomp_present() << DECOMP_FN_KIT_SHIFT
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            bits |= DECOMP_FN_KIT_RESIDENT
        route.or_word(1, bits)
        route.companion(5, seam_xd_table())
        return route^
    raise Error("RuntimeError: mojolearn core: no F3b row for table '" + table + "'")
