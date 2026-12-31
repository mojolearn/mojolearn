# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""multigrid/seam_laplacian_cycle.mojo IN A SPLIT BUILD (lane w1204a, 2026-12-31; staged over it by tools/ops/capi_split.py,
overlay "multigrid/seam_laplacian_cycle.mojo", for the front and every unit): the same name, one call of the multigrid unit
(capi/split/unit_multigrid.mojo answers SEAM_LAPLACIAN_CYCLE with the direct call). Once a fit that names eigen_solver='amg'. The
arrays cross by address and are read during the call; the words are assigned to the list of this call. Imports no multigrid
module."""
from core.seam_ids_u3 import SEAM_LAPLACIAN_CYCLE
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_MULTIGRID


def seam_laplacian_cycle(n: Int, entries: Int, offsets: Int, columns: Int, values: Int, near: Int) raises -> List[UInt32]:
    var made = List[UInt32]()
    var at: List[Int] = [offsets, columns, values, near, Int(Pointer(to=made))]
    var ints: List[Int] = [n, entries]
    _ = split_unit_seam(SPLIT_UNIT_MULTIGRID, SEAM_LAPLACIAN_CYCLE, at, ints^)
    return made^  # (assigned through its address during the call)
