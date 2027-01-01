# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NUMBERS AND THE SCALAR RULES OF BDF AND RADAU (SciPy's bdf.py and radau.py; lanes pk-ode-1 and w741a; moved out of
pkpd/ode_bodies.mojo unchanged by lane S11, 2027-01-01): what a step returns, the limits of the step-size controller, BDF's
gamma, alpha and error constants and the matrix of a change of step, Radau's eigenvalues, nodes, transformation, error weights
and interpolant, and the rules that turn an error into a factor.

TWO STEPPERS READ THEM: one thread a state (pkpd/ode_bodies.mojo `bdf_step_of`, `radau_step_of`: the dense path) and one state
over many threads (stiff/steps_bdf.mojo, steps_radau.mojo: sparse and matrix-free). A LEAF: it imports the floor's core/pinned_scalar.mojo
alone, so the second stepper's library compiles none of the first. Inlined functions and compile-time words; no state."""
from core.pinned_scalar import pk_finite, pk_fma, pk_inf, pk_m, pk_min, pk_pow, pk_q, pk_s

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


# ---------------------------------------------------------------- BDF constants (SciPy BDF.__init__)
@always_inline
def _bdf_gamma(k: Int) -> Float32:
    if k == 0:
        return Float32(0.0)
    if k == 1:
        return Float32(1.0)
    if k == 2:
        return Float32(1.0 + 1.0 / 2.0)
    if k == 3:
        return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0)
    if k == 4:
        return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0)
    return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0 + 1.0 / 5.0)


@always_inline
def _bdf_alpha(k: Int) -> Float32:
    """(1 - kappa) gamma, kappa = [0, -0.1850, -1/9, -0.0823, -0.0415, 0]."""
    if k == 0:
        return Float32(0.0)
    if k == 1:
        return Float32((1.0 + 0.1850) * 1.0)
    if k == 2:
        return Float32((1.0 + 1.0 / 9.0) * (1.0 + 1.0 / 2.0))
    if k == 3:
        return Float32((1.0 + 0.0823) * (1.0 + 1.0 / 2.0 + 1.0 / 3.0))
    if k == 4:
        return Float32((1.0 + 0.0415) * (1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0))
    return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0 + 1.0 / 5.0)


@always_inline
def _bdf_error_const(k: Int) -> Float32:
    """kappa gamma + 1 / (k + 1)."""
    if k == 0:
        return Float32(1.0)
    if k == 1:
        return Float32(-0.1850 * 1.0 + 1.0 / 2.0)
    if k == 2:
        return Float32(-(1.0 / 9.0) * (1.0 + 1.0 / 2.0) + 1.0 / 3.0)
    if k == 3:
        return Float32(-0.0823 * (1.0 + 1.0 / 2.0 + 1.0 / 3.0) + 1.0 / 4.0)
    if k == 4:
        return Float32(-0.0415 * (1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0) + 1.0 / 5.0)
    return Float32(1.0 / 6.0)


def _compute_r(ws: MutPointer[Float32, MutAnyOrigin], at: Int, order: Int, factor: Float32):
    """SciPy `compute_R(order, factor)`, (order + 1)^2 words row-major with stride 6 at ws[at]."""
    for j in range(order + 1):
        ws[unsafe_offset=at + j] = Float32(1.0)
    for i in range(1, order + 1):
        for j in range(order + 1):
            var mij: Float32
            if j == 0:
                mij = Float32(0)
            else:
                mij = pk_q(pk_s(Float32(i - 1), pk_m(factor, Float32(j))), Float32(i))
            ws[unsafe_offset=at + i * 6 + j] = pk_m(ws[unsafe_offset=at + (i - 1) * 6 + j], mij)


@always_inline
def _rounding_norm(rtol: Float32) -> Float32:
    """The scaled norm of a Newton correction of 4 spacings of the state (lane w741a). A stiff component at rest has
    corrections of that size whose rate is near 1, however short the step: SciPy's test of the rate would refuse the
    iteration and halve h, over and over; float64 meets this only at tolerances near its own spacing. Such a
    correction ends the iteration instead. It is under half of the Newton tolerance's own floor, 10 EPS / rtol."""
    return pk_q(pk_m(Float32(4.0), _EPS32), rtol)


@always_inline
def _norm_factor(norm: Float32, k: Int) -> Float32:
    """norm ** (-1 / k) with numpy's limits: inf -> 0, 0 -> inf."""
    if not pk_finite(norm):
        return Float32(0)
    if norm == Float32(0):
        return pk_inf()
    return pk_pow(norm, pk_q(Float32(-1.0), Float32(k)))


# ---------------------------------------------------------------- Radau (SciPy radau.py)
comptime _RADAU_NEWTON_MAXITER = 6
comptime _RD_REAL = Float32(3.6378342527444957)  # 3 + 3^(2/3) - 3^(1/3)
comptime _RD_RE = Float32(2.6810828736277521)    # 3 + (3^(1/3) - 3^(2/3)) / 2
comptime _RD_IM = Float32(3.0504301992474105)    # (3^(5/6) + 3^(7/6)) / 2
# SciPy's C, E and the interpolant's P, each with S = 6^(1/2) = 2.449489742783178 (compile-time words: no kernel holds
# a float64)
comptime _RD_C0 = Float32((4.0 - 2.449489742783178) / 10.0)
comptime _RD_C1 = Float32((4.0 + 2.449489742783178) / 10.0)
comptime _RD_E0 = Float32((-13.0 - 7.0 * 2.449489742783178) / 3.0)
comptime _RD_E1 = Float32((-13.0 + 7.0 * 2.449489742783178) / 3.0)
comptime _RD_E2 = Float32(-1.0 / 3.0)
comptime _RD_P00 = Float32((13.0 + 7.0 * 2.449489742783178) / 3.0)
comptime _RD_P10 = Float32((13.0 - 7.0 * 2.449489742783178) / 3.0)
comptime _RD_P20 = Float32(1.0 / 3.0)
comptime _RD_P01 = Float32((-23.0 - 22.0 * 2.449489742783178) / 3.0)
comptime _RD_P11 = Float32((-23.0 + 22.0 * 2.449489742783178) / 3.0)
comptime _RD_P21 = Float32(-8.0 / 3.0)
comptime _RD_P02 = Float32(10.0 / 3.0 + 5.0 * 2.449489742783178)
comptime _RD_P12 = Float32(10.0 / 3.0 - 5.0 * 2.449489742783178)
comptime _RD_P22 = Float32(10.0 / 3.0)


@always_inline
def _dot3(a: Float32, x: Float32, b: Float32, y: Float32, c: Float32, z: Float32) -> Float32:
    return pk_fma(c, z, pk_fma(b, y, pk_m(a, x)))


@always_inline
def _radau_c(s: Int) -> Float32:
    """The stages' times."""
    if s == 0:
        return _RD_C0
    if s == 1:
        return _RD_C1
    return Float32(1.0)


@always_inline
def _radau_ti0(a: Float32, b: Float32, c: Float32) -> Float32:
    return _dot3(Float32(4.17871859155190428), a, Float32(0.32768282076106237), b, Float32(0.52337644549944951), c)


@always_inline
def _radau_ti1(a: Float32, b: Float32, c: Float32) -> Float32:
    return _dot3(Float32(-4.17871859155190428), a, Float32(-0.32768282076106237), b, Float32(0.47662355450055044), c)


@always_inline
def _radau_ti2(a: Float32, b: Float32, c: Float32) -> Float32:
    return _dot3(Float32(0.50287263494578682), a, Float32(-2.57192694985560522), b, Float32(0.59603920482822492), c)


@always_inline
def _radau_factor(h_abs: Float32, h_old: Float32, error: Float32, error_old: Float32) -> Float32:
    """SciPy `predict_factor`. An old error of exactly 0, which float32 meets, is taken as None: SciPy's formula
    would then ask for a step of length 0."""
    var multiplier = Float32(1.0)
    if h_old > Float32(0) and error_old > Float32(0) and error != Float32(0):
        multiplier = pk_min(Float32(1.0),
                            pk_m(pk_q(h_abs, h_old), pk_pow(pk_q(error_old, error), Float32(0.25))))
    return pk_m(multiplier, _norm_factor(error, 4))
