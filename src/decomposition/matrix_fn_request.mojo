# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST OF ONE NAMED MATRIX FUNCTION of the entry "mojolearn.linalg.matrix.v1" (decomposition/matrix_fn_entry.mojo,
operation funm: linalg.funm's words 'exp', 'log', 'sqrt', 'sin', 'cos', 'sinh', 'cosh', 'tanh'), for a family that needs
f of one small dense matrix it holds: sparse.linalg.funm_multiply_krylov's projected matrix (spectral/funm_krylov.mojo
through decomposition/seam_matrix_fn.mojo; lane w811). A leaf: words only, no imports, so the asking unit compiles none
of the matrix functions. The entry's own words are in gemm/linalg_fn_entry.mojo and decomposition/matrix_fn_entry.mojo;
decomposition/seam_matrix_fn.mojo asserts these equal to them at compile time. State: none."""

#: the operation, and the request's counts
comptime MATRIX_FN_FUNM = 10
#: linalg.pinvh, whose ints are 0 return_rank, 1 check_finite, 2 lower: a multigrid hierarchy's coarsest level
#: (multigrid/setup.mojo)
comptime MATRIX_FN_PINVH = 23
comptime MATRIX_FN_ADDRESSES = 24
comptime MATRIX_FN_INTS = 71
comptime MATRIX_FN_FLOATS = 8
#: address slots: the column's linalg, x_decomp and pkpd tables (the asking function's own route row lends them), then
#: the matrix
comptime MATRIX_FN_LIN = 0
comptime MATRIX_FN_XD = 1
comptime MATRIX_FN_PKPD = 2
comptime MATRIX_FN_IN0 = 3
#: int slots: the function's word, disp, and the matrix' rank and extents
comptime MATRIX_FN_WORD = 0
comptime MATRIX_FN_DISP = 1
comptime MATRIX_FN_SHAPE_INT0 = 16
#: the words (linalg.funm's `func`; schema core/schema/functions/linalg_matrix.json)
comptime MATRIX_FN_WORD_COUNT = 8


def matrix_fn_addresses(lin: Int, xd: Int, pkpd: Int, a: Int) -> List[Int]:
    """The three tables' addresses (as the caller's own request holds them) and A (n x n float32 words, the caller's)."""
    var addresses = List[Int](length=MATRIX_FN_ADDRESSES, fill=0)
    addresses[MATRIX_FN_LIN] = lin
    addresses[MATRIX_FN_XD] = xd
    addresses[MATRIX_FN_PKPD] = pkpd
    addresses[MATRIX_FN_IN0] = a
    return addresses^


def matrix_fn_ints(word: Int, n: Int) -> List[Int]:
    """The function `word` of one n x n float32 matrix; disp True: the result alone."""
    var ints = List[Int](length=MATRIX_FN_INTS, fill=0)
    ints[MATRIX_FN_WORD] = word
    ints[MATRIX_FN_DISP] = 1
    ints[MATRIX_FN_SHAPE_INT0] = 2
    ints[MATRIX_FN_SHAPE_INT0 + 1] = n
    ints[MATRIX_FN_SHAPE_INT0 + 2] = n
    return ints^


def matrix_fn_floats() -> List[Float64]:
    return List[Float64](length=MATRIX_FN_FLOATS, fill=0.0)
