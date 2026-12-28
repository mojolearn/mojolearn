# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# RUN pieces shared by the classification metric doors: typed only, no
# Python import (tools/python_free_dirs.sh). Lane metric-programs-2
# (2026-11-12): split from mcls_common.mojo.

comptime MC_NONE = -1
comptime MC_INT32_MAX = 2147483647

#: `brier_run`'s label marks (two bits per class code, `marks >> 2c & 3`): a
#: class whose label is the integer 0, 1 or -1 (other labels: 0). The UNPACK
#: writes them once from the fit's labels; `_pos_label(None, ...)` reads them.
#: Moved unchanged from metrics/metrics_exp_rank_run.mojo (audit layer-ens,
#: 2026-12-10): model_selection/meta_admit_search.mojo names them here.
comptime BRIER_MARK_ZERO = 1
comptime BRIER_MARK_ONE = 2
comptime BRIER_MARK_MINUS_ONE = 3


def brier_mark_of(value: Int, i: Int) -> Int:
    """The mark of one integer label at class code `i`, at its two bits (the first 26 codes)."""
    if i >= 26:
        return 0
    var mark = 0
    if value == 0:
        mark = BRIER_MARK_ZERO
    elif value == 1:
        mark = BRIER_MARK_ONE
    elif value == -1:
        mark = BRIER_MARK_MINUS_ONE
    return mark << (2 * i)


def mc_view_kind(dtype: String) raises -> Int:
    """The integer item kind of an array typestr: 1 signed, 2 unsigned
    (bool bytes read as unsigned), 0 none (floats, str, object, uint64)."""
    if dtype.byte_length() < 3:
        return 0
    var tail = String(dtype[byte=1:dtype.byte_length()])
    if tail == "i1" or tail == "i2" or tail == "i4" or tail == "i8":
        return 1
    if tail == "u1" or tail == "u2" or tail == "u4" or tail == "b1":
        return 2
    return 0
