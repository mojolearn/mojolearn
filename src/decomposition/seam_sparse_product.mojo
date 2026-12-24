# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PRODUCT OF TWO SPARSE MATRICES, HANDED OUT (lane w818, 2026-12-24): decomposition/sparse_product_run.mojo on this
library's column, for utils.extmath.safe_sparse_dot (x_prep/utils_fn_entry.mojo), whose unit holds no sparse product.

In the single library this is the direct call, inlined. A split build stages
capi/split/front/decomposition/seam_sparse_product.mojo over this file: the same name, one call of the decomposition unit
(capi/split/unit_decomposition.mojo answers SEAM_SPARSE_PRODUCT).

COST (Care): once per safe_sparse_dot call of two sparse operands; the product's own work stays inside the callee."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# the id the split form and the decomposition unit use (imported here too so tools/ops/capi_split.py's staging walk
# stages it)
from core.seam_ids_u3 import SEAM_SPARSE_PRODUCT
from decomposition.sparse_product_run import sparse_product_result


@always_inline
def seam_sparse_product(a: Int, a_dtype: Int, b: Int, b_dtype: Int, rows: Int, inner: Int, cols: Int) raises -> Int:
    """The RESULT handle of the product; the caller keeps both descriptors past the call."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return sparse_product_result[False](a, a_dtype, b, b_dtype, rows, inner, cols)
    else:
        return sparse_product_result[True](a, a_dtype, b, b_dtype, rows, inner, cols)
