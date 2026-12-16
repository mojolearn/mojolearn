# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The OLS equilibration scale and pseudo-inverse cutoff, one body for the device route
(glm/impl/linalg/detail/lstsq.mojo, glm/impl/gram_solve.mojo) and the host column (glm/host/glm_oracle.mojo,
glm/host/gram_solve_host.mojo). Moved out of lstsq.mojo by lane one-body (2026-12-02), where the host column kept a
copy of each (`host_equilibration_scale`, `host_pinv_threshold`, removed). No GPU import: the CPU binding imports
this file."""
from std.memory import bitcast


#: `numpy.finfo(numpy.float32).eps`, 2^-23 exactly.
comptime OLS_PINV_EPS32 = Float64(1.1920928955078125e-07)


def ols_pinv_threshold(max_abs_eig: Float32, n: Int) -> Float32:
    """DEVIATION 2621. The eigenvalue cutoff of a Hermitian pseudo-inverse:
    an eigenvalue `lam` of the `n x n` matrix is kept when
    `|lam| > n * eps32 * max|lam|`.

    SETTLED, NOT INVENTED. `scipy.linalg.pinvh` defaults `rtol` to `N * eps`
    of the dtype and keeps `abs(s) > atol + rtol * max(abs(s))`;
    `torch.linalg.pinv(hermitian=True)` and `numpy.linalg.matrix_rank` cut
    at the same place. An eigenvalue of a float32 Gram matrix below it is
    rounding, not data, and dividing by it turns rounding into a coefficient.

    Host arithmetic: one exact integer-times-power-of-two product, one
    Float64 rounding, one narrowing. The threshold is a function of the
    eigenvalue bits alone on every machine.
    """
    return Float32(Float64(n) * OLS_PINV_EPS32 * Float64(max_abs_eig))


def ols_equilibration_scale(diag: Float32) -> Float32:
    """DEVIATION 2620. The power-of-two scale `s_i` for one diagonal entry
    `G_ii` of the Gram matrix, chosen so that `s_i^2 G_ii` lies in [0.5, 2).

    SETTLED, NOT INVENTED. LAPACK `xPOEQUB` equilibrates a symmetric positive
    definite matrix by `S = diag(1 / sqrt(A_ii))` restricted to powers of the
    radix, so that the scaling introduces no rounding, and `xPOSVX` solves
    the equilibrated system. By van der Sluis (1969) that diagonal scaling is
    within a factor `n` of the best condition number any diagonal scaling
    reaches, and the power-of-two restriction costs at most a further 4. On
    the columns of the design it is what cuML's `normalize=True` does
    (`preprocess.cuh`), up to the centering the Python layer already did.

    ONE ROUNDING CHOICE DIFFERS FROM `xPOEQUB`, ON PURPOSE. Theirs is
    `INT(-0.5 * log2(A_ii))`, truncation toward zero. Ours writes
    `G_ii = m * 2^e` with `m` in [1, 2) and uses `2^-ceil(e / 2)`, which is
    exactly shift-invariant: the same design in units scaled by `2^j` gets
    scales multiplied by exactly `2^-j` and a BIT-IDENTICAL equilibrated
    matrix (`check_ols_rank_guard_is_scale_invariant`). Truncation toward
    zero loses that across `e = 0`.

    Integer arithmetic on the bits and no floating-point operation, so every
    machine computes the same scale. A zero, negative or non-finite diagonal
    gets scale 1: there is nothing to equilibrate, and a non-finite input
    keeps propagating rather than being masked.
    """
    var bits = bitcast[DType.uint32](diag)
    var field = Int((bits >> 23) & UInt32(0xFF))
    var frac = bits & UInt32(0x7FFFFF)
    if (bits >> 31) != UInt32(0) or field == 255:
        return Float32(1.0)
    if field == 0 and frac == UInt32(0):
        return Float32(1.0)
    var e = field - 127
    if field == 0:
        # Subnormal: value = frac * 2^-149, so e = floor(log2(frac)) - 149.
        var width = 0
        var f = frac
        while f != UInt32(0):
            f = f >> 1
            width += 1
        e = (width - 1) - 149
    var k = (e + 1) // 2 if e >= 0 else -((-e) // 2)
    return bitcast[DType.float32](UInt32(127 - k) << 23)
