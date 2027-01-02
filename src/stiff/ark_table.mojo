# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NUMBERS OF ARK3(2)4L[2]SA, the additive Runge-Kutta pair of C. A. Kennedy and M. H. Carpenter, Appl. Numer. Math. 44 (2003) 139,
doi:10.1016/S0168-9274(02)00138-1: a leaf, read by the steps of a system with matrices (stiff/steps_ark.mojo) and by those of a field's Fourier
modes (flow/mode_table.mojo). Each quotient of whole numbers is made at compile time as the word W asked for (pkpd/width_steps.mojo `onum`), float32
where none is named. State: none."""
from pkpd.width_steps import onum

comptime ARK_STAGES = 4
comptime _GAMMA = 1767732205903.0 / 4055673282236.0
comptime ARK_GAMMA = Float32(_GAMMA)


@always_inline
def ark_gamma[W: DType]() -> Scalar[W]:
    return onum[W, _GAMMA]()


@always_inline
def ark_time[W: DType = DType.float32](i: Int) -> Scalar[W]:
    """The stages' times."""
    if i == 0:
        return onum[W, 0.0]()
    if i == 1:
        return onum[W, 1767732205903.0 / 2027836641118.0]()
    return onum[W, 3.0 / 5.0]() if i == 2 else onum[W, 1.0]()


@always_inline
def ark_explicit[W: DType = DType.float32](i: Int, j: Int) -> Scalar[W]:
    """The explicit half's a_ij, j < i."""
    if i == 1:
        return onum[W, 1767732205903.0 / 2027836641118.0]()
    if i == 2:
        return onum[W, 5535828885825.0 / 10492691773637.0]() if j == 0 else onum[W, 788022342437.0 / 10882634858940.0]()
    if j == 0:
        return onum[W, 6485989280629.0 / 16251701735622.0]()
    return onum[W, -4246266847089.0 / 9704473918619.0]() if j == 1 else onum[W, 10755448449292.0 / 10357097424841.0]()


@always_inline
def ark_implicit[W: DType = DType.float32](i: Int, j: Int) -> Scalar[W]:
    """The implicit half's a_ij, j < i; its last row and gamma are both halves' weights b."""
    if i == 1:
        return onum[W, _GAMMA]()
    if i == 2:
        return onum[W, 2746238789719.0 / 10658868560708.0]() if j == 0 else onum[W, -640167445237.0 / 6845629431997.0]()
    if j == 0:
        return onum[W, 1471266399579.0 / 7840856788654.0]()
    return onum[W, -4482444167858.0 / 7529755066697.0]() if j == 1 else onum[W, 11266239266428.0 / 11593286722821.0]()


@always_inline
def ark_weight[W: DType = DType.float32](j: Int) -> Scalar[W]:
    return onum[W, _GAMMA]() if j == 3 else ark_implicit[W](3, j)


@always_inline
def ark_less[W: DType = DType.float32](j: Int) -> Scalar[W]:
    """b_j less the embedded order's weight."""
    if j == 0:
        return onum[W, 1471266399579.0 / 7840856788654.0 - 2756255671327.0 / 12835298489170.0]()
    if j == 1:
        return onum[W, -4482444167858.0 / 7529755066697.0 + 10771552573575.0 / 22201958757719.0]()
    if j == 2:
        return onum[W, 11266239266428.0 / 11593286722821.0 - 9247589265047.0 / 10645013368117.0]()
    return onum[W, 1767732205903.0 / 4055673282236.0 - 2193209047091.0 / 5459859503100.0]()
