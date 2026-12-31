# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MATRIX FUNCTIONS, HANDED OUT (lane w811, 2026-12-24): one call of the entry "mojolearn.linalg.matrix.v1"
(decomposition/matrix_fn_entry.mojo: its operations, the linalg table's request words and the RESULT it mints) on this
library's column, for a family that needs a named function of a small dense matrix it holds:
sparse.linalg.funm_multiply_krylov's f of the projected matrix (spectral/funm_krylov.mojo), which is linalg.funm's
answer and nothing else. The request is decomposition/matrix_fn_request.mojo's.

In the single library this is the direct call, inlined. A split build stages
capi/split/front/decomposition/seam_matrix_fn.mojo over this file: the same name, one call of the linear algebra
function unit (capi/split/unit_linalgfn.mojo answers SEAM_MATRIX_FN), which compiles the matrix functions for its own rows.

COST (Care): once per restart cycle of one funm_multiply_krylov call (at most max_restarts times a call); the matrix
function's own work stays inside the callee."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_call import native_descriptor_call
# the id the split form and the linalgfn unit use (imported here too so tools/ops/capi_split.py's staging walk
# stages it)
from core.seam_ids_u3 import SEAM_MATRIX_FN
from decomposition.matrix_fn_entry import linalg_matrix_fn_v1, MX_FUNM, MX_PINVH
from decomposition.matrix_fn_request import (
    MATRIX_FN_ADDRESSES, MATRIX_FN_FLOATS, MATRIX_FN_FUNM, MATRIX_FN_IN0, MATRIX_FN_INTS, MATRIX_FN_LIN,
    MATRIX_FN_PINVH, MATRIX_FN_PKPD, MATRIX_FN_SHAPE_INT0, MATRIX_FN_XD,
)
from gemm.linalg_fn_entry import (
    LINALG_FN_ADDRESSES, LINALG_FN_FLOATS, LINALG_FN_IN0, LINALG_FN_INTS, LINALG_FN_LIN, LINALG_FN_PKPD,
    LINALG_FN_SHAPE_INT0, LINALG_FN_XD,
)


@always_inline
def seam_matrix_fn(operation: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    """The RESULT handle of one operation; the caller keeps every addressed word past the call and releases the RESULT."""
    comptime assert (MATRIX_FN_FUNM == MX_FUNM
                     and MATRIX_FN_PINVH == MX_PINVH), "the matrix function request's operation differs"
    comptime assert (MATRIX_FN_ADDRESSES == LINALG_FN_ADDRESSES and MATRIX_FN_INTS == LINALG_FN_INTS
                     and MATRIX_FN_FLOATS == LINALG_FN_FLOATS and MATRIX_FN_LIN == LINALG_FN_LIN
                     and MATRIX_FN_XD == LINALG_FN_XD and MATRIX_FN_PKPD == LINALG_FN_PKPD
                     and MATRIX_FN_IN0 == LINALG_FN_IN0
                     and MATRIX_FN_SHAPE_INT0 == LINALG_FN_SHAPE_INT0), "the matrix function request's words differ"
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return native_descriptor_call(linalg_matrix_fn_v1[False], operation, addresses, ints, floats)
    else:
        return native_descriptor_call(linalg_matrix_fn_v1[True], operation, addresses, ints, floats)
