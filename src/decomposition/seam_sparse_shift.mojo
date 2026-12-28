# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHIFT-INVERT OPERATOR'S ENTRY, HANDED OUT (lane w990): decomposition/sparse_shift_run.mojo `sparse_shift_v1` on this
library's column, for sparse.linalg.eigsh and eigs (spectral/sparse_shift_solve.mojo), whose unit holds the iteration and
no sparse factorization.

In the single library this is the direct reference, inlined. A split build stages
capi/split/front/decomposition/seam_sparse_shift.mojo over this file: the same name, one call of the decomposition unit
(capi/split/unit_decomposition.mojo answers SEAM_SPARSE_SHIFT with the entry's address).

COST (Care): once per eigsh or eigs call that iterates on a factorization; each product of the iteration is then one
indirect call straight into the decomposition unit."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
# the id the split form and the decomposition unit use (imported here too so tools/ops/capi_split.py's staging walk
# stages it)
from core.seam_ids_u3 import SEAM_SPARSE_SHIFT
from decomposition.sparse_shift_run import sparse_shift_v1


@always_inline
def seam_sparse_shift() raises -> NativeDescriptorCall:
    """The entry of the operator's three operations (decomposition/sparse_shift_words.mojo) on this column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = sparse_shift_v1[False]
        return call
    else:
        var call: NativeDescriptorCall = sparse_shift_v1[True]
        return call
