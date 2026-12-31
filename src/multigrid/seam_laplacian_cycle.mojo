# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MULTIGRID CYCLE OF A LAPLACIAN, HANDED OUT (lane w1204a, 2026-12-31): multigrid/laplacian_cycle.mojo on this library's
column, for eigen_solver='amg' (spectral/impl/sparse/solver/detail/lobpcg_device.mojo, spectral/host/spectral_oracle.mojo), whose
unit holds no multigrid setup. The answer is a linear operator, which that unit's solver applies itself.

In the single library this is the direct call, inlined. A split build stages capi/split/front/multigrid/seam_laplacian_cycle.mojo
over this file: the same name, one call of the multigrid unit (capi/split/unit_multigrid.mojo answers SEAM_LAPLACIAN_CYCLE).

COST (Care): once a fit that names 'amg'; no iteration comes here."""
# the id the split form and the multigrid unit use (imported here too so tools/ops/capi_split.py's staging walk stages it)
from core.seam_ids_u3 import SEAM_LAPLACIAN_CYCLE
from multigrid.laplacian_cycle import laplacian_cycle


@always_inline
def seam_laplacian_cycle(n: Int, entries: Int, offsets: Int, columns: Int, values: Int, near: Int) raises -> List[UInt32]:
    """The words of the cycle (multigrid/laplacian_cycle.mojo); the caller keeps every addressed word past the call."""
    return laplacian_cycle(n, entries, offsets, columns, values, near)
