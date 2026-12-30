# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The stationary kernels' one cell epilogue: `RBF` and `Matern` (nu 0.5, 1.5, 2.5) from a cell's scaled squared
distance `d2` (sklearn `kernels.py:1568-1570` and `:1720-1730`, in the reference order).

    RBF       K = exp(-0.5 * d2)
    Matern    d = sqrt(d2)
              nu=0.5 K = exp(-d)
              nu=1.5 s = d * sqrt(3);  K = (1 + s) * exp(-s)
              nu=2.5 s = d * sqrt(5);  K = (1 + s + s*s / 3) * exp(-s)

ONE BODY, ANY WIDTH. The chain is spelled once and both columns call it: the device kernels
(`gaussian_process/checks/kernels.mojo::gp_rbf_kernel` / `gp_matern_kernel`, one thread a cell, `w = 1`) and the
host column (`gaussian_process/host/gpr_oracle.mojo`, `GPR_W` cells as the lanes of one register). Width only
chooses the spelling of each primitive, never the order of the chain: at `w = 1` the seam calls (`identical_mul`,
`identical_exp`, `identical_div`, `ftz`), at `w > 1` their lane-wise twins the host column already used
(`expf_v` is `portable_expf` lane by lane, measured equal on all 2^32 words; the product and quotient are one
rounding each with nothing to contract into; `ftz_v` is `ftz` lane by lane; the root is `identical_sqrt` per lane).

Nothing here imports a GPU module, so the CPU-only host binding compiles it.
"""
from checks.numerics import ftz, identical_div, identical_exp, identical_mul, identical_sqrt
from core.host_simd_identical import expf_v, ftz_v
from kernel_methods.kernel_cells import exp_kernel_cell, exp_kernel_cell_v  # lane w530-t4: the one pairwise kernel body


@always_inline
def _gp_f[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    comptime if w == 1:
        return SIMD[DType.float32, w](ftz(x[0]))
    else:
        return ftz_v[w](x)


@always_inline
def _gp_mul[w: Int](a: SIMD[DType.float32, w], b: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    comptime if w == 1:
        return SIMD[DType.float32, w](identical_mul(a[0], b[0]))
    else:
        return a * b


@always_inline
def _gp_div[w: Int](a: SIMD[DType.float32, w], b: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    comptime if w == 1:
        return SIMD[DType.float32, w](identical_div(a[0], b[0]))
    else:
        return a / b


@always_inline
def _gp_exp[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    comptime if w == 1:
        return SIMD[DType.float32, w](identical_exp(x[0]))
    else:
        return expf_v[w](x)


@always_inline
def _gp_sqrt_f[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """`ftz(identical_sqrt(x))` lane by lane."""
    var out = x
    comptime for l in range(w):
        out[l] = ftz(identical_sqrt(x[l]))
    return out


@always_inline
def gp_rbf_cell[w: Int](d2: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """`RBF` from the scaled squared distance. `-0.5` is a power of two, so the product is exact; it is still the
    pinned product (DEVIATION 826) so no codegen may contract it.
    The RBF is scikit-learn's rbf_kernel at gamma 0.5 on the scaled rows: lane w530-t4 calls the one pairwise kernel
    body's epilogue (kernel_methods/kernel_cells.mojo `exp_kernel_cell`, and its host lane twin at w > 1), the same
    statements this cell spelled (no bit moves)."""
    comptime if w == 1:
        return SIMD[DType.float32, w](exp_kernel_cell(Float32(-0.5), d2[0]))
    else:
        return exp_kernel_cell_v[w](Float32(-0.5), d2)


@always_inline
def gp_matern_cell[w: Int](
    d2: SIMD[DType.float32, w], nu_sel: Int, sqrt3: Float32, sqrt5: Float32
) -> SIMD[DType.float32, w]:
    """`Matern` from the scaled squared distance. `nu_sel` is 0, 1 or 2 (`gp_matern_nu_selector`, resolved on the
    host); `sqrt3` / `sqrt5` are `gp_sqrt3()` / `gp_sqrt5()`. `s*s / 3` is a DIVIDE as in sklearn (one rounding,
    DEVIATION 1643's argument), never a multiply by a stored third."""
    comptime V = SIMD[DType.float32, w]
    var dist = _gp_sqrt_f[w](d2)
    if nu_sel == 0:
        return _gp_f[w](_gp_exp[w](-dist))
    if nu_sel == 1:
        var s = _gp_f[w](_gp_mul[w](dist, V(sqrt3)))
        var pre = _gp_f[w](V(1.0) + s)
        return _gp_f[w](_gp_mul[w](pre, _gp_f[w](_gp_exp[w](-s))))
    var s5 = _gp_f[w](_gp_mul[w](dist, V(sqrt5)))
    var ss = _gp_f[w](_gp_mul[w](s5, s5))
    var third = _gp_f[w](_gp_div[w](ss, V(3.0)))
    var pre5 = _gp_f[w](_gp_f[w](V(1.0) + s5) + third)
    return _gp_f[w](_gp_mul[w](pre5, _gp_f[w](_gp_exp[w](-s5))))


@always_inline
def gp_ls_gradient_value(
    form: Int, dd: Float32, d2: Float32, k: Float32, sqrt3: Float32, sqrt5: Float32
) -> Float32:
    """One cell of a length scale's gradient, d k / d log(l_f), from `D_f` (`dd`: the feature's squared scaled
    difference, or `d2` itself for an isotropic length scale), the scaled squared distance `d2` and the leaf's value
    `k`. `form`: 0 RBF, 1 Matern 0.5, 2 Matern 1.5, 3 Matern 2.5 (gaussian_process/checks/kernel_gradient.mojo's
    table). ONE definition: the device's gradient kernels, the host column (host/gpr_grad_oracle.mojo) and the second
    derivatives' walk (gp_hessian_cells.mojo) call it."""
    if form == 0:
        return ftz(identical_mul(dd, k))
    var dist = ftz(identical_sqrt(d2))
    if form == 1:
        if not (dist > Float32(0.0)):
            return Float32(0.0)
        return ftz(identical_mul(k, ftz(identical_div(dd, dist))))
    if form == 2:
        var s = ftz(identical_mul(dist, sqrt3))
        var e = ftz(identical_exp(-s))
        return ftz(identical_mul(ftz(identical_mul(Float32(3.0), dd)), e))
    var s5 = ftz(identical_mul(dist, sqrt5))
    var a = ftz(identical_div(ftz(identical_mul(Float32(5.0), dd)), Float32(3.0)))
    var b = ftz(identical_mul(a, ftz(Float32(1.0) + s5)))
    return ftz(identical_mul(b, ftz(identical_exp(-s5))))
