# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST OF ONE LINEAR SOLVE of the entry "mojolearn.sparse.linalg.v1", for an estimator that asks it for `cg` or
`lsqr` (glm/ridge_named_run.mojo through spectral/seam_sparse_linalg.mojo; lane w768a). A leaf: words only, no imports,
so the asking unit compiles none of the solvers. The entry's own words are in spectral/sparse_linalg_fn_entry.mojo, which
asserts these equal to them at compile time. State: none."""

#: the two operations
comptime SPARSE_SOLVE_CG = 0
comptime SPARSE_SOLVE_LSQR = 4
#: the request's counts
comptime SPARSE_SOLVE_ADDRESSES = 5
comptime SPARSE_SOLVE_INTS = 43
comptime SPARSE_SOLVE_FLOATS = 8
#: address slots
comptime SPARSE_SOLVE_A = 0
comptime SPARSE_SOLVE_B = 1
#: int slots (A's dtype word 0 is dense float32 rows)
comptime SPARSE_SOLVE_ROWS = 1
comptime SPARSE_SOLVE_COLS = 2
comptime SPARSE_SOLVE_B_RANK = 3
comptime SPARSE_SOLVE_MAXITER = 21
#: float slots
comptime SPARSE_SOLVE_RTOL = 0
comptime SPARSE_SOLVE_ATOL = 1
comptime SPARSE_SOLVE_BTOL = 2
comptime SPARSE_SOLVE_CONLIM = 3
comptime SPARSE_SOLVE_DAMP = 4
#: lsqr's RESULT field of the iterations made (int64), after x and istop
comptime SPARSE_SOLVE_LSQR_ITN = 2


# ---- the largest singular values alone (lane w786): sparse.linalg.norm's ord=2 (decomposition/sparse_direct_fn_entry.mojo)
comptime SPARSE_SOLVE_SVDS = 8
comptime SPARSE_SOLVE_XD = 3
comptime SPARSE_SOLVE_DTYPE = 0
comptime SPARSE_SOLVE_K = 26


def sparse_svds_addresses(a: Int, table: Int) -> List[Int]:
    """A (a descriptor, or rows x cols float32 words) and the column's x_decomp table, by address."""
    var addresses = List[Int](length=SPARSE_SOLVE_ADDRESSES, fill=0)
    addresses[SPARSE_SOLVE_A] = a
    addresses[SPARSE_SOLVE_XD] = table
    return addresses^


def sparse_svds_ints(dtype: Int, rows: Int, cols: Int, k: Int) -> List[Int]:
    """The k largest singular values, no vectors, svds' defaults (every other word 0)."""
    var ints = List[Int](length=SPARSE_SOLVE_INTS, fill=0)
    ints[SPARSE_SOLVE_DTYPE] = dtype
    ints[SPARSE_SOLVE_ROWS] = rows
    ints[SPARSE_SOLVE_COLS] = cols
    ints[SPARSE_SOLVE_K] = k
    return ints^


def sparse_solve_addresses(a: Int, b: Int) -> List[Int]:
    """A (rows x cols float32 words) and b (rows float32 words), both the caller's; no start, no preconditioner."""
    var addresses = List[Int](length=SPARSE_SOLVE_ADDRESSES, fill=0)
    addresses[SPARSE_SOLVE_A] = a
    addresses[SPARSE_SOLVE_B] = b
    return addresses^


def sparse_solve_ints(rows: Int, cols: Int, maxiter: Int) -> List[Int]:
    """`maxiter` 0: SciPy's default of the operation."""
    var ints = List[Int](length=SPARSE_SOLVE_INTS, fill=0)
    ints[SPARSE_SOLVE_ROWS] = rows
    ints[SPARSE_SOLVE_COLS] = cols
    ints[SPARSE_SOLVE_B_RANK] = 1
    ints[SPARSE_SOLVE_B_RANK + 1] = rows
    ints[SPARSE_SOLVE_MAXITER] = maxiter
    return ints^


def sparse_solve_floats(rtol: Float64, atol: Float64, btol: Float64, damp: Float64) -> List[Float64]:
    """conlim is SciPy's default of lsqr, 1e8."""
    var floats = List[Float64](length=SPARSE_SOLVE_FLOATS, fill=0.0)
    floats[SPARSE_SOLVE_RTOL] = rtol
    floats[SPARSE_SOLVE_ATOL] = atol
    floats[SPARSE_SOLVE_BTOL] = btol
    floats[SPARSE_SOLVE_CONLIM] = 1e8
    floats[SPARSE_SOLVE_DAMP] = damp
    return floats^
