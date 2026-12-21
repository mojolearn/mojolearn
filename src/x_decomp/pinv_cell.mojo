# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PSEUDO-INVERSE'S ONE CELL MATH (lane w530-t13, 2026-12-20; AGENTS.md "One body per operation"). The Moore-Penrose
pseudo-inverse through the SVD is, after the factorization, three things: the cutoff below which a singular value is
dropped, the weight 1 / s of each kept one, and the product V diag(w) U^T. The product is the kits' GEMM; the first
two are written here once and every pinv of the tree calls them: the public `linalg.pinv` (gemm/linalg_fn_entry.mojo
`_pinv`, on the linalg kit), PLS's `_pinv` on the host kit (x_decomp/pls.mojo `pinv`), on the resident device kit
(x_decomp/pls_dev.mojo `pinv_dev` through x_decomp/kit_device.mojo `pinv_inv_dev_kernel`) and on the typed decomposition
kit (x_decomp/pls_run.mojo `pls_pinv`).

  cutoff  val = atol + s_max * rtol     scipy.linalg.pinv's rule, in the result's float32 (NEP 50: SciPy's Python
                                        floats atol and rtol take the float32 array's dtype): one pinned product, then
                                        one sum, every operand and result flushed
  rtol    max(M, N) * eps(float32)      SciPy's default (exact in float32 for max(M, N) < 2^24)
  weight  1 / s if s > val, else 0      the x_decomp elementwise cells OP_SELECT then OP_RECIP (x_decomp/cells.mojo
                                        `ew_cell`), the same cells the kits' elementwise operations run

With atol 0 (every family caller) the cutoff is the single correctly rounded product s_max * (max(M, N) 2^-23), the
word PLS's binary64 product rounded once to float32 always gave (24-bit s_max times an integer below 2^24 is exact in
binary64; 2^-23 is an exact scale), so folding PLS onto it moves no bit outside the flush model's subnormal edge.
The rank SciPy returns with return_rank is the count of singular values above the cutoff.

THE FOLDED SITES, ONE ROW EACH (audit w530-t13a, read statement by statement; each runs once per pinv call, inside
PLS's fit loop over components or linalg.pinv's loop over a stack, never per element: the weight is per singular
value inside the kits' elementwise launch, as before):
  x_decomp/pls.mojo `pinv` (host kit)     was  cut = f32(s0 * (max(r, c) * eps64))   binary64 product, one rounding
                                          now  pinv_cutoff(f32(s0), 0, pinv_rtol_default(r, c))   one float32 product
                                          the weights: the kit's OP_SELECT / OP_RECIP cells, unchanged
  x_decomp/pls_run.mojo `pls_pinv`        was  cut = f32(s0 * (max(rows, cols) * PLS_F32_EPS))
  (typed decomposition kit)               now  pinv_cutoff(f32(s0), 0, pinv_rtol_default(rows, cols))
                                          the weights: DK_SELECT / DK_RECIP, the same cells, unchanged
  x_decomp/kit_device.mojo                was  cut = ftz(f32(ftz(f32(s0 * mx)) * eps)) in the kernel, then
  `pinv_inv_dev_kernel` (resident PLS)         ew_cell(OP_SELECT ...), ew_cell(OP_RECIP ...)
                                          now  pinv_cutoff(s0, 0, rtol) with rtol = pinv_rtol_default(mx, 1) passed as
                                               a launch parameter, then pinv_weight (the same two cells)
  gemm/linalg_fn_entry.mojo `_pinv`       new  pinv_cutoff(s_max, atol, rtol), the OP_SELECT / OP_RECIP kit cells
In the three PLS rows s0 has 24 bits and max(shape) < 2^24, so s0 * max(shape) is exact in binary64 and its one
rounding is the float32 product's; 2^-23 is an exact scale. The words agree except where the product is subnormal
(flushed now, as the device always did) or where s0 * max(shape) overflows float32 while s0 * rtol does not (the device
kernel was infinite there; now finite): bits change only at those edges, on every column together.

Nothing here launches or allocates: host loops and device kernels inline it.
"""
from checks.numerics import ftz, identical_mul
from x_decomp.cells import ew_cell, OP_SELECT, OP_RECIP

comptime PINV_F32_EPS = Float32(1.1920928955078125e-07)


@always_inline
def pinv_rtol_default(rows: Int, cols: Int) -> Float32:
    """SciPy's default rtol, max(M, N) times float32's machine epsilon."""
    return Float32(max(rows, cols)) * PINV_F32_EPS


@always_inline
def pinv_cutoff(s_max: Float32, atol: Float32, rtol: Float32) -> Float32:
    """SciPy's `val = atol + maxS * rtol`: singular values at or below it are dropped."""
    return ftz(ftz(atol) + ftz(identical_mul(ftz(s_max), ftz(rtol))))


@always_inline
def pinv_weight(s: Float32, cut: Float32) -> Float32:
    """The weight of one singular value: 1 / s above the cutoff, else 0 (the elementwise cells OP_SELECT, OP_RECIP)."""
    var kept = ew_cell(OP_SELECT, s, s, Float32(0), cut)
    return ew_cell(OP_RECIP, kept, Float32(0), Float32(0), Float32(0))
