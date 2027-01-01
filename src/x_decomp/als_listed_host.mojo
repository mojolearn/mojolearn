# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Every row of a listed matrix by alternating least squares on the host column (XD_ALS_ROWS; x_decomp/als_cells.mojo has the row): one
task a row over the host's cores, each writing its own row and its own scratch. The device's is x_decomp/device.mojo `launch_als_listed`.

CARE: nothing is allocated here, the caller's scratch is used range by range. No state."""
from x_decomp.als_cells import I32Ptr, als_cg_row, als_row
from x_decomp.cells import F32Ptr
from x_decomp.host import xd_parallel


def als_listed_host[W: Int](
    c: F32Ptr, offsets: I32Ptr, places: I32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, s: F32Ptr, n: Int, most: Int, f: Int,
    reg: Float32, alpha: Float32, cg: Int,
) raises:
    """Rows 0 .. n - 1 of x: the exact solve (`cg` 0), or `cg` steps of conjugate gradients from the rows x holds. `s`: the
    scratch of `most` rows, `als_listed_words` each."""
    if n < 1:
        return
    var entries = Int(offsets.unsafe_load(n)) - Int(offsets.unsafe_load(0))
    var work = (entries + n) * f * (f + 2) + n * f * f * f // 3
    if cg > 0:
        work = 2 * (cg + 1) * f * (2 * entries + n * f)
    var first = 0
    while first < n:  # driver-loop: over the ranges of rows that share the scratch (one unless the rows are many)
        var count = min(max(most, 1), n - first)

        def row(t: Int) {imm c, imm offsets, imm places, imm y, imm yty, imm x, imm s, imm first, imm f, imm reg, imm alpha, imm cg}:
            if cg > 0:
                _ = als_cg_row[W](c, y, yty, x, s, offsets, places, first + t, t, 0, f, reg, alpha, cg)
            else:
                _ = als_row[W](c, y, yty, x, s, offsets, places, first + t, t, 0, f, reg, alpha)

        xd_parallel(row, count, work // n * count + 1)
        first += count
