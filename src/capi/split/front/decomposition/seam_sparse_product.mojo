# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""decomposition/seam_sparse_product.mojo IN A SPLIT BUILD (lane w818, 2026-12-24; staged over it by
tools/ops/capi_split.py, overlay "decomposition/seam_sparse_product.mojo", for the front and every unit): the same name,
one call of the linear algebra function unit (capi/split/unit_linalgfn.mojo answers SEAM_SPARSE_PRODUCT with the direct
call; the decomposition unit's until lane w981, 2026-12-28: the same call, of another unit).
Once per safe_sparse_dot call of two sparse operands. The RESULT is minted in the process's one store."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_LINALGFN
from core.seam_ids_u3 import SEAM_SPARSE_PRODUCT


def seam_sparse_product(a: Int, a_dtype: Int, b: Int, b_dtype: Int, rows: Int, inner: Int, cols: Int) raises -> Int:
    var answer = List[Int](length=1, fill=0)
    var at: List[Int] = [a, b, Int(answer.unsafe_ptr())]
    var words: List[Int] = [a_dtype, b_dtype, rows, inner, cols]
    _ = split_unit_seam(SPLIT_UNIT_LINALGFN, SEAM_SPARSE_PRODUCT, at, words^)
    return answer[0]
