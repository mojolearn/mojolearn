# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KRYLOV SOLVERS, HANDED OUT (lane w768a, 2026-12-23): one call of the entry "mojolearn.sparse.linalg.v1"
(spectral/sparse_linalg_fn_entry.mojo: its operations, request words and RESULT) on this library's column, for a family
whose estimator names one of its solvers: Ridge's solver='lsqr' and 'sparse_cg' (glm/ridge_named_run.mojo), which are
sparse.linalg.lsqr and sparse.linalg.cg and nothing else.

In the single library this is the direct call, inlined. A split build stages
capi/split/front/spectral/seam_sparse_linalg.mojo over this file: the same name, one call of the spectral unit
(capi/split/unit_spectral.mojo answers SEAM_SPARSE_LINALG), which compiles the solvers for its own functions already.

COST (Care): once per solve (one target of one fit that names the solver); every iteration stays inside the callee."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_call import native_descriptor_call
# the id the split form and the spectral unit use (imported here too so tools/ops/capi_split.py's staging walk stages it)
from core.seam_ids_u3 import SEAM_SPARSE_LINALG
from spectral.sparse_linalg_fn_entry import sparse_linalg_fn_v1


@always_inline
def seam_sparse_linalg(operation: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    """The RESULT handle of one operation; the caller keeps every addressed word past the call and releases the RESULT."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return native_descriptor_call(sparse_linalg_fn_v1[False], operation, addresses, ints, floats)
    else:
        return native_descriptor_call(sparse_linalg_fn_v1[True], operation, addresses, ints, floats)
