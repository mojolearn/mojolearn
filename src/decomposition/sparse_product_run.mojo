# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PRODUCT OF TWO SPARSE MATRICES AS AN ANSWER (lane w818, 2026-12-24): utils.extmath.safe_sparse_dot(a, b) of two
sparse operands (x_prep/utils_fn_entry.mojo asks it through decomposition/seam_sparse_product.mojo). The operands are
admitted by sparse.linalg's one admission (decomposition/sparse_matrix64.mojo `sp_admit`) and multiplied by its one product
(decomposition/sparse_algebra_run.mojo `sp_product`), on this library's column. An entry that comes to zero is not
stored, as in scipy.sparse. Once per call; no state.

TWO MATRICES ON THE DEVICE (lane w1332; the multigrid setup's: multigrid/setup.mojo) come as four words each, where the offsets (int32), the
columns (int32) and the values (float32) of a CSR whose rows ascend lie, and how many entries it has; the dtype word then has DEVICE_ARRAY_BIT,
which no descriptor's has (a descriptor marks its values itself). The same product, whose three arrays, of the same dtypes, stay there."""
from core.device_lent import LentAnswers, device_view, device_words_copy
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_F32, FN_I32, FnIntPtr, FnResult
from core.neural_context import process_ctx
from decomposition.sparse_algebra_run import SpMat, sp_product
from decomposition.sparse_matrix64 import SpCsr, sp_admit, sp_fields, sp_words
from decomposition.sparse_sides import sides_in
from decomposition.structured_fn_entry import SfArray
from decomposition.structured_run import StWords
from decomposition.tridiag_fn_run import TD_CTX_SLOT


def sparse_product_result[DEVICE: Bool](a: Int, a_dtype: Int, b: Int, b_dtype: Int, rows: Int, inner: Int,
                                        cols: Int) raises -> Int:
    """The RESULT handle of `dot_product`, the CSR matrix (rows, cols) of float32 values: a (rows, inner) times
    b (inner, cols), each the address of a sparse descriptor with its dtype word."""
    comptime if DEVICE:
        if (a_dtype & DEVICE_ARRAY_BIT) != 0:
            return _product_there[DEVICE](a, b, rows, inner, cols)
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


def _lying[DEVICE: Bool](words: Int, rows: Int, cols: Int) raises -> SpMat[DEVICE]:
    """The matrix of four words (module note), its values widened: enqueued."""
    var at = FnIntPtr(unsafe_from_address=words)
    var entries = at[unsafe_offset=3]
    var ctx = process_ctx[TD_CTX_SLOT]()
    var val = StWords[DType.uint64, DEVICE](entries, 0, False)
    sides_in(at[unsafe_offset=2], False, val.at(), entries, 1)
    var ptr = StWords[DType.int32, DEVICE](device_view[DType.int32](ctx, at[unsafe_offset=0], rows + 1))
    var idx = StWords[DType.int32, DEVICE](device_view[DType.int32](ctx, at[unsafe_offset=1], entries))
    return SpMat[DEVICE](rows, cols, entries, ptr^, idx^, val^)


def _product_there[DEVICE: Bool](a: Int, b: Int, rows: Int, inner: Int, cols: Int) raises -> Int:
    """The product of two matrices on the device, each of an entry at least: the fields indptr (int32), indices (int32) and data (float32)."""
    var x = _lying[DEVICE](a, rows, inner)
    var y = _lying[DEVICE](b, inner, cols)
    var made = sp_product[DEVICE](x, y)  # (waits: the operands' words are read)
    var names: List[String] = [String("indptr"), String("indices"), String("data")]
    var dtypes: List[Int] = [FN_I32, FN_I32, FN_F32]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(True)
    var offsets = answers.alloc(fields, 0, [rows + 1])
    var columns = answers.alloc(fields, 1, [made.entries])
    var values = answers.alloc(fields, 2, [made.entries])
    var ctx = process_ctx[TD_CTX_SLOT]()
    device_words_copy(ctx, offsets, Int(made.ptr.at()), rows + 1, FN_I32)
    if made.entries > 0:
        device_words_copy(ctx, columns, Int(made.idx.at()), made.entries, FN_I32)
        sp_words(made.val, made.entries, values, True, True)
    answers.give(fields)
    return fields.mint()
