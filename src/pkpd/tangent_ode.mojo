# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The engine's ODE steppers over the TANGENT SYSTEM of the right-hand-side catalogue (lane w1116; this file by audit
w1116a): the field `PkTangent` (pkpd/tangent_bodies.mojo's right-hand side and Jacobian) and its begin and step, RK45
with the amounts' own step sizes (HEAD) or BDF over all 2 m components.

WHY A FILE OF ITS OWN. The steppers themselves are pkpd/ode_bodies.mojo's, which the initial-value solvers of other
families import (optimize's solve_ivp, ode, LSODA and VODE; astro's orbits). These three were written inside that
file, so an edit to the pharmacometrics sensitivities' catalogue was in those libraries' build keys. Here they are
imported by pkpd/engine.mojo alone: the catalogue's tangent reaches the libraries that run the dosing engine and no
other (docs/ARCHITECTURE.md: a change rebuilds only what it reaches). The statements are the ones they were.

Only a caller who asks for sensitivities instantiates a stepper over the field (pkpd/engine.mojo, under the tangent
methods' `comptime if`)."""
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_METHOD_RK45, PK_METHOD_RK45_TANGENT
from pkpd.ode_bodies import OdeField, PkOde, PK_ODE_MAX_STEPS, ode_begin, _rk_step, _bdf_step
from pkpd.tangent_bodies import pk_rhs_tangent, pk_jac_tangent


struct PkTangent(OdeField):
    """The tangent system of the catalogue along one direction of a subject's parameters (pkpd/tangent_bodies.mojo):
    n = 2 m, the amounts x and their directional derivative s; the parameter row is the subject's own row and then the
    direction's."""

    comptime TIMED = False
    comptime VECTOR_TOL = False
    comptime RETRY = False
    comptime CONTROLLED = False

    @staticmethod
    @always_inline
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        pk_rhs_tangent(prm, pb, spec, n, ws, x_at, ws, r_at, ws, f_at)

    @staticmethod
    @always_inline
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        pk_jac_tangent(prm, pb, spec, n, ws, x_at, ws, j_at)


def pk_ode_begin_tangent[M: Int](mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t: Float32,
                                 t_bound: Float32):
    """`pk_ode_begin` of a tangent unit (M PK_METHOD_RK45_TANGENT or PK_METHOD_BDF_TANGENT, `o` laid out for RK45 or
    BDF over the 2 m states). Under RK45 the first step is the amounts' own (HEAD)."""
    comptime if M == PK_METHOD_RK45_TANGENT:
        ode_begin[PkTangent, True](o, ws, prm, pb, spec, r_at, t, t_bound, 4)
    else:
        ode_begin[PkTangent, False](o, ws, prm, pb, spec, r_at, t, t_bound, 1)


def pk_ode_step_tangent[M: Int](mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                                t_bound: Float32) -> Int:
    """`pk_ode_step` of a tangent unit: RK45's step with the amounts' own error norm, or BDF's over all 2 m
    components. The method is the engine's compile-time word, so neither this nor `pk_ode_step` tests for the
    other."""
    if o.nsteps >= o.max_steps:
        return PK_ODE_MAX_STEPS
    o.nsteps += 1
    comptime if M == PK_METHOD_RK45_TANGENT:
        return _rk_step[PkTangent, PK_METHOD_RK45, True](o, ws, prm, pb, spec, r_at, t_bound)
    else:
        return _bdf_step[PkTangent](o, ws, piv, prm, pb, spec, r_at, t_bound)
