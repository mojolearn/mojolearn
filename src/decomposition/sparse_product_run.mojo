# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PRODUCT OF TWO SPARSE MATRICES AS AN ANSWER (lane w818, 2026-12-24): utils.extmath.safe_sparse_dot(a, b) of two
sparse operands (x_prep/utils_fn_entry.mojo asks it through decomposition/seam_sparse_product.mojo). The operands are
admitted by sparse.linalg's one admission (decomposition/sparse_matrix64.mojo `sp_admit`) and multiplied by its one product
(decomposition/sparse_algebra_run.mojo `sp_product`), on this library's column. An entry that comes to zero is not
stored, as in scipy.sparse. Once per call; no state."""
from core.fn_entry_kit import FnResult
from decomposition.sparse_algebra_run import SpMat, sp_product
from decomposition.sparse_matrix64 import SpCsr, sp_admit, sp_fields
from decomposition.structured_fn_entry import SfArray


def sparse_product_result[DEVICE: Bool](a: Int, a_dtype: Int, b: Int, b_dtype: Int, rows: Int, inner: Int,
                                        cols: Int) raises -> Int:
    """The RESULT handle of `dot_product`, the CSR matrix (rows, cols) of float32 values: a (rows, inner) times
    b (inner, cols), each the address of a sparse descriptor with its dtype word."""
    var who = String("utils.extmath.safe_sparse_dot")
    var left_dims: List[Int] = [rows, inner]
    var right_dims: List[Int] = [inner, cols]
    var left = sp_admit(SfArray(a, a_dtype, left_dims^), who, False)
    var right = sp_admit(SfArray(b, b_dtype, right_dims^), who, False)
    var made = SpCsr(rows, cols, 0)
    if left.nnz() > 0 and right.nnz() > 0:
        var x = SpMat[DEVICE](left)
        var y = SpMat[DEVICE](right)
        var product = sp_product[DEVICE](x, y)
        made = product.on_host()
    var fields = FnResult(List[String](), List[Int]())
    sp_fields(fields, String("dot_product"), made, True)
    return fields.mint()
