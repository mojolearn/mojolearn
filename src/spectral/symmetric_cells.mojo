# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHEN AN AFFINITY IS SYMMETRIC, AND ITS SYMMETRIC FORM (audit w1025a, 2026-12-28), a leaf: scikit-learn 1.9.1's
`check_symmetric` (sklearn/utils/validation.py, called by `_spectral_embedding` on every affinity, so by
SpectralClustering, SpectralEmbedding and their functions). An affinity that is not symmetric is not refused: a warning
is raised and the average of the matrix and its transpose is solved.

  dense     numpy.allclose(A, A.T, atol=1e-10): |a - b| <= 1e-10 + 1e-5 |b| for a cell and the one across the diagonal,
            asked both ways, so the smaller of the two scales the bound
  sparse    |a - b| < 1e-10 for every stored entry of A - A.T, duplicates summed first
  the form  0.5 (A + A.T)

ONE BODY: the device's kernels (spectral/impl/sparse/linalg/detail/dense_graph.mojo) and the CPU library's passes
(spectral/symmetric_host.mojo) call these cells. scikit-learn asks in float64 where the caller's matrix is; the words here
are the float32 ones the solve reads. Every operand is flushed first, so a subnormal pair reads the same on every device;
the bound's product is pinned, so no compiler fuses it with the sum. A NaN or an infinity is not told apart here: the
affinity's own refusals come first. No state."""
from checks.numerics import ftz, identical_mul

comptime SYMMETRIC_ATOL = Float32(1e-10)
comptime SYMMETRIC_RTOL = Float32(1e-5)


@always_inline
def symmetric_dense_close(a: Float32, b: Float32) -> Bool:
    """Whether the two cells of a dense matrix across its diagonal are equal within the tolerance."""
    var x = ftz(a)
    var y = ftz(b)
    return abs(x - y) <= SYMMETRIC_ATOL + identical_mul(SYMMETRIC_RTOL, min(abs(x), abs(y)))


@always_inline
def symmetric_sparse_close(a: Float32, b: Float32) -> Bool:
    """Whether a sparse matrix's entry and the one across its diagonal (0 where none is stored) are equal within the
    tolerance."""
    return abs(ftz(a) - ftz(b)) < SYMMETRIC_ATOL


@always_inline
def symmetric_average(a: Float32, b: Float32) -> Float32:
    """The cell of 0.5 (A + A.T): one word whichever of the two is given first."""
    return ftz(identical_mul(Float32(0.5), ftz(ftz(a) + ftz(b))))
