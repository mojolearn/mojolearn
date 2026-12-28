# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST WORDS OF THE SHIFT-INVERT OPERATOR (decomposition/sparse_shift_run.mojo), a leaf: words only, no imports, so the
unit that asks (sparse.linalg.eigsh and eigs: spectral/sparse_shift_solve.mojo) compiles none of the sparse factorization.

The operator is y = L R x of order n, in float64 between two float32 vectors:
  L  the inverse of F, by the sparse LU, or a matrix the caller gives (its Minv or OPinv)
  F  M (SHIFT_FACTOR_M) or A - sigma M (SHIFT_FACTOR_SHIFTED), M the identity when it is not given
  R  nothing (SHIFT_RIGHT_NONE), M, A, or A + sigma M
With a complex sigma L is the real or the imaginary part of (A - sigma M)^-1 (SHIFT_PART_*)."""

#: make the operator. addresses [A, M (0: the identity), the L given (0: the factorization), where the float64 estimate of
#: the operator's norm goes]; ints [n, A's dtype word, M's, L's, SHIFT_FACTOR_*, SHIFT_RIGHT_*, SHIFT_PART_*]; floats [the
#: real part of sigma, the imaginary part] -> the operator's handle
comptime SHIFT_OPEN = 0
#: dst = 2^k L R src. addresses [src, dst: n float32 words each, on the library's column]; ints [the handle, k]
comptime SHIFT_APPLY = 1
#: the operator's memory is let go. ints [the handle]
comptime SHIFT_CLOSE = 2
comptime SHIFT_OPERATION_COUNT = 3

comptime SHIFT_FACTOR_M = 0
comptime SHIFT_FACTOR_SHIFTED = 1

comptime SHIFT_RIGHT_NONE = 0
comptime SHIFT_RIGHT_M = 1
comptime SHIFT_RIGHT_A = 2
comptime SHIFT_RIGHT_SUM = 3  # A + sigma M

comptime SHIFT_PART_WHOLE = 0  # a real sigma
comptime SHIFT_PART_REAL = 1
comptime SHIFT_PART_IMAGINARY = 2
