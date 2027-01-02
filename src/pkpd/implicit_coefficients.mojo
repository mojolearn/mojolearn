# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NUMBERS AND THE SCALAR RULES OF BDF AND RADAU (SciPy's bdf.py and radau.py; lanes pk-ode-1 and w741a; moved out of
pkpd/ode_bodies.mojo unchanged by lane S11, 2027-01-01): what a step returns, the limits of the step-size controller, BDF's
gamma, alpha and error constants and the matrix of a change of step, Radau's eigenvalues, nodes, transformation, error weights
and interpolant, and the rules that turn an error into a factor.

TWO STEPPERS READ THEM: one thread a state (pkpd/ode_bodies.mojo `bdf_step_of`, `radau_step_of`: the dense path) and one state
over many threads (stiff/steps_bdf.mojo, steps_radau.mojo: sparse and matrix-free). A LEAF: it imports the floor and the leaf
pkpd/width_steps.mojo alone, so the second stepper's library compiles none of the first. Inlined functions and compile-time words; no state.

THE WORD W (lane S10c) is the integration's: float32, the default, or a binary64 in 64 bits (pkpd/width_steps.mojo). Each number is written once,
as RX_* or in its function, and made the word nearest it at compile time; the `_RD_*` names are the float32 words of the RX_* numbers."""
from core.width_words import ueq, ugt, upos_inf
from pkpd.width_steps import WPtr, ofinite, ofma, oint, om, omin, onum, opow, oq, os

comptime PK_ODE_OK = 0
comptime PK_ODE_MAX_STEPS = 4
comptime PK_ODE_TOO_SMALL = 5
comptime PK_ODE_NONFINITE = 6
comptime PK_ODE_SINGULAR = 9

comptime _SAFETY = Float32(0.9)
comptime _MIN_FACTOR = Float32(0.2)
comptime _MAX_FACTOR = Float32(10.0)
comptime _NEWTON_MAXITER = 4
comptime _MAX_ORDER = 5
comptime _EPS32 = Float32(1.1920928955078125e-07)
# Piece time starts at 0, where 10 * spacing(0) is subnormal and flushes to zero: the floor keeps the smallest-step
# test meaningful there (ten times the smallest normal float32; SciPy's float64 floor at 0 is 10 * 5e-324).
comptime _MIN_STEP_FLOOR = Float32(1.1754943508222875e-37)


@always_inline
def ode_eps[W: DType]() -> Scalar[W]:
    """The spacing of the words at 1."""
    return onum[W, 2.220446049250313e-16]() if W == DType.uint64 else onum[W, 1.1920928955078125e-07]()


# ---------------------------------------------------------------- BDF constants (SciPy BDF.__init__)
@always_inline
def _bdf_gamma[W: DType = DType.float32](k: Int) -> Scalar[W]:
    if k == 0:
        return onum[W, 0.0]()
    if k == 1:
        return onum[W, 1.0]()
    if k == 2:
        return onum[W, 1.0 + 1.0 / 2.0]()
    if k == 3:
        return onum[W, 1.0 + 1.0 / 2.0 + 1.0 / 3.0]()
    if k == 4:
        return onum[W, 1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0]()
    return onum[W, 1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0 + 1.0 / 5.0]()


@always_inline
def _bdf_alpha[W: DType = DType.float32](k: Int) -> Scalar[W]:
    """(1 - kappa) gamma, kappa = [0, -0.1850, -1/9, -0.0823, -0.0415, 0]."""
    if k == 0:
        return onum[W, 0.0]()
    if k == 1:
        return onum[W, (1.0 + 0.1850) * 1.0]()
    if k == 2:
        return onum[W, (1.0 + 1.0 / 9.0) * (1.0 + 1.0 / 2.0)]()
    if k == 3:
        return onum[W, (1.0 + 0.0823) * (1.0 + 1.0 / 2.0 + 1.0 / 3.0)]()
    if k == 4:
        return onum[W, (1.0 + 0.0415) * (1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0)]()
    return onum[W, 1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0 + 1.0 / 5.0]()


@always_inline
def _bdf_error_const[W: DType = DType.float32](k: Int) -> Scalar[W]:
    """kappa gamma + 1 / (k + 1)."""
    if k == 0:
        return onum[W, 1.0]()
    if k == 1:
        return onum[W, -0.1850 * 1.0 + 1.0 / 2.0]()
    if k == 2:
        return onum[W, -(1.0 / 9.0) * (1.0 + 1.0 / 2.0) + 1.0 / 3.0]()
    if k == 3:
        return onum[W, -0.0823 * (1.0 + 1.0 / 2.0 + 1.0 / 3.0) + 1.0 / 4.0]()
    if k == 4:
        return onum[W, -0.0415 * (1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0) + 1.0 / 5.0]()
    return onum[W, 1.0 / 6.0]()


def _compute_r[W: DType, //](ws: WPtr[W], at: Int, order: Int, factor: Scalar[W]):
    """SciPy `compute_R(order, factor)`, (order + 1)^2 words row-major with stride 6 at ws[at]."""
    for j in range(order + 1):
        ws[unsafe_offset=at + j] = oint[W](1)
    for i in range(1, order + 1):
        for j in range(order + 1):
            var mij: Scalar[W]
            if j == 0:
                mij = oint[W](0)
            else:
                mij = oq(os(oint[W](i - 1), om(factor, oint[W](j))), oint[W](i))
            ws[unsafe_offset=at + i * 6 + j] = om(ws[unsafe_offset=at + (i - 1) * 6 + j], mij)


@always_inline
def _rounding_norm[W: DType, //](rtol: Scalar[W]) -> Scalar[W]:
    """The scaled norm of a Newton correction of 4 spacings of the state (lane w741a). A stiff component at rest has
    corrections of that size whose rate is near 1, however short the step: SciPy's test of the rate would refuse the
    iteration and halve h, over and over; float64 meets this only at tolerances near its own spacing. Such a
    correction ends the iteration instead. It is under half of the Newton tolerance's own floor, 10 EPS / rtol."""
    return oq(om(oint[W](4), ode_eps[W]()), rtol)


@always_inline
def _norm_factor[W: DType, //](norm: Scalar[W], k: Int) -> Scalar[W]:
    """norm ** (-1 / k) with numpy's limits: inf -> 0, 0 -> inf."""
    if not ofinite(norm):
        return oint[W](0)
    if ueq(norm, oint[W](0)):
        return upos_inf[W]()
    return opow(norm, oq(oint[W](-1), oint[W](k)))


# ---------------------------------------------------------------- Radau (SciPy radau.py)
comptime _RADAU_NEWTON_MAXITER = 6
comptime RX_REAL = 3.6378342527444957  # 3 + 3^(2/3) - 3^(1/3)
comptime RX_RE = 2.6810828736277521    # 3 + (3^(1/3) - 3^(2/3)) / 2
comptime RX_IM = 3.0504301992474105    # (3^(5/6) + 3^(7/6)) / 2
# SciPy's C, E and the interpolant's P, each with S = 6^(1/2) = 2.449489742783178 (compile-time words: no kernel holds
# a float64)
comptime RX_C0 = (4.0 - 2.449489742783178) / 10.0
comptime RX_C1 = (4.0 + 2.449489742783178) / 10.0
comptime RX_E0 = (-13.0 - 7.0 * 2.449489742783178) / 3.0
comptime RX_E1 = (-13.0 + 7.0 * 2.449489742783178) / 3.0
comptime RX_E2 = -1.0 / 3.0
comptime RX_P00 = (13.0 + 7.0 * 2.449489742783178) / 3.0
comptime RX_P10 = (13.0 - 7.0 * 2.449489742783178) / 3.0
comptime RX_P20 = 1.0 / 3.0
comptime RX_P01 = (-23.0 - 22.0 * 2.449489742783178) / 3.0
comptime RX_P11 = (-23.0 + 22.0 * 2.449489742783178) / 3.0
comptime RX_P21 = -8.0 / 3.0
comptime RX_P02 = 10.0 / 3.0 + 5.0 * 2.449489742783178
comptime RX_P12 = 10.0 / 3.0 - 5.0 * 2.449489742783178
comptime RX_P22 = 10.0 / 3.0

comptime _RD_REAL = Float32(RX_REAL)
comptime _RD_RE = Float32(RX_RE)
comptime _RD_IM = Float32(RX_IM)
comptime _RD_E0 = Float32(RX_E0)
comptime _RD_E1 = Float32(RX_E1)
comptime _RD_E2 = Float32(RX_E2)
comptime _RD_P00 = Float32(RX_P00)
comptime _RD_P10 = Float32(RX_P10)
comptime _RD_P20 = Float32(RX_P20)
comptime _RD_P01 = Float32(RX_P01)
comptime _RD_P11 = Float32(RX_P11)
comptime _RD_P21 = Float32(RX_P21)
comptime _RD_P02 = Float32(RX_P02)
comptime _RD_P12 = Float32(RX_P12)
comptime _RD_P22 = Float32(RX_P22)


@always_inline
def _dot3[W: DType, //](a: Scalar[W], x: Scalar[W], b: Scalar[W], y: Scalar[W], c: Scalar[W], z: Scalar[W]) -> Scalar[W]:
    return ofma(c, z, ofma(b, y, om(a, x)))


@always_inline
def _radau_c[W: DType = DType.float32](s: Int) -> Scalar[W]:
    """The stages' times."""
    if s == 0:
        return onum[W, RX_C0]()
    if s == 1:
        return onum[W, RX_C1]()
    return onum[W, 1.0]()


@always_inline
def _radau_ti0[W: DType, //](a: Scalar[W], b: Scalar[W], c: Scalar[W]) -> Scalar[W]:
    return _dot3(onum[W, 4.17871859155190428](), a, onum[W, 0.32768282076106237](), b, onum[W, 0.52337644549944951](), c)


@always_inline
def _radau_ti1[W: DType, //](a: Scalar[W], b: Scalar[W], c: Scalar[W]) -> Scalar[W]:
    return _dot3(onum[W, -4.17871859155190428](), a, onum[W, -0.32768282076106237](), b, onum[W, 0.47662355450055044](), c)


@always_inline
def _radau_ti2[W: DType, //](a: Scalar[W], b: Scalar[W], c: Scalar[W]) -> Scalar[W]:
    return _dot3(onum[W, 0.50287263494578682](), a, onum[W, -2.57192694985560522](), b, onum[W, 0.59603920482822492](), c)


@always_inline
def _radau_factor[W: DType, //](h_abs: Scalar[W], h_old: Scalar[W], error: Scalar[W], error_old: Scalar[W]) -> Scalar[W]:
    """SciPy `predict_factor`. An old error of exactly 0, which float32 meets, is taken as None: SciPy's formula
    would then ask for a step of length 0."""
    var zero = oint[W](0)
    var multiplier = oint[W](1)
    if ugt(h_old, zero) and ugt(error_old, zero) and not ueq(error, zero):
        multiplier = omin(oint[W](1), om(oq(h_abs, h_old), opow(oq(error_old, error), onum[W, 0.25]())))
    return om(multiplier, _norm_factor(error, 4))
