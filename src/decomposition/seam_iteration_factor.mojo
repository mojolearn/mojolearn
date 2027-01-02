# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRY OF A SPARSE MATRIX FACTORED AGAIN AND AGAIN, HANDED OUT (lane S11): decomposition/iteration_factor_run.mojo
`iteration_factor_v1` on this library's column, for the implicit steps of a sparse differential equation (stiff/iteration_matrix.mojo), whose unit
holds the steps and no sparse factorization.

In the single library this is the direct reference, inlined. A split build stages
capi/split/front/decomposition/seam_iteration_factor.mojo over this file: the same name, one call of the linalgfn unit, which answers
SEAM_ITERATION_FACTOR with the entry's address.

COST (Care): once per integration; each factorization and each solve is then one indirect call straight into that unit."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
# the id the split form and the linalgfn unit use (imported here too so tools/ops/capi_split.py's staging walk stages it)
from core.seam_ids_u3 import SEAM_ITERATION_FACTOR
from decomposition.iteration_factor_run import iteration_factor_v1


@always_inline
def seam_iteration_factor() raises -> NativeDescriptorCall:
    """The entry of the operations of decomposition/iteration_factor_words.mojo on this column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = iteration_factor_v1[False]
        return call
    else:
        var call: NativeDescriptorCall = iteration_factor_v1[True]
        return call
