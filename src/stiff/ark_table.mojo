# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NUMBERS OF ARK3(2)4L[2]SA, the additive Runge-Kutta pair of C. A. Kennedy and M. H. Carpenter, Appl. Numer. Math. 44 (2003) 139,
doi:10.1016/S0168-9274(02)00138-1: a leaf without an import, read by the steps of a system with matrices (stiff/steps_ark.mojo) and by those of
a field's Fourier modes (flow/mode_table.mojo). Float32, each quotient of whole numbers rounded once at compile time. State: none."""

comptime ARK_STAGES = 4
comptime ARK_GAMMA = Float32(1767732205903.0 / 4055673282236.0)


@always_inline
def ark_time(i: Int) -> Float32:
    """The stages' times."""
    if i == 0:
        return Float32(0)
    if i == 1:
        return Float32(1767732205903.0 / 2027836641118.0)
    return Float32(3.0 / 5.0) if i == 2 else Float32(1)


@always_inline
def ark_explicit(i: Int, j: Int) -> Float32:
    """The explicit half's a_ij, j < i."""
    if i == 1:
        return Float32(1767732205903.0 / 2027836641118.0)
    if i == 2:
        return Float32(5535828885825.0 / 10492691773637.0) if j == 0 else Float32(788022342437.0 / 10882634858940.0)
    if j == 0:
        return Float32(6485989280629.0 / 16251701735622.0)
    return Float32(-4246266847089.0 / 9704473918619.0) if j == 1 else Float32(10755448449292.0 / 10357097424841.0)


@always_inline
def ark_implicit(i: Int, j: Int) -> Float32:
    """The implicit half's a_ij, j < i; its last row and gamma are both halves' weights b."""
    if i == 1:
        return ARK_GAMMA
    if i == 2:
        return Float32(2746238789719.0 / 10658868560708.0) if j == 0 else Float32(-640167445237.0 / 6845629431997.0)
    if j == 0:
        return Float32(1471266399579.0 / 7840856788654.0)
    return Float32(-4482444167858.0 / 7529755066697.0) if j == 1 else Float32(11266239266428.0 / 11593286722821.0)


@always_inline
def ark_weight(j: Int) -> Float32:
    return ARK_GAMMA if j == 3 else ark_implicit(3, j)


@always_inline
def ark_less(j: Int) -> Float32:
    """b_j less the embedded order's weight (the quotients subtracted in float64)."""
    if j == 0:
        return Float32(1471266399579.0 / 7840856788654.0 - 2756255671327.0 / 12835298489170.0)
    if j == 1:
        return Float32(-4482444167858.0 / 7529755066697.0 + 10771552573575.0 / 22201958757719.0)
    if j == 2:
        return Float32(11266239266428.0 / 11593286722821.0 - 9247589265047.0 / 10645013368117.0)
    return Float32(1767732205903.0 / 4055673282236.0 - 2193209047091.0 / 5459859503100.0)
