# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device kernels of a step whose coefficient varies over the grid (lane w1187): one thread a point over pde/pde_rates.mojo's
bodies, launched by the solvers of pde/device/pde_device.mojo where a coefficient field is given, and by the backward's forward
steps (pde/device/pde_adjoint.mojo). The `_first_` kernels are a run's first launch over the field: the same body after the look
at the field's values at the point (`mark`: one word, 0 before it), so no launch of its own reads the field for that and no later
step tests anything. W: the word of the call (pde/pde_body.mojo)."""
from core.launch_words import launch_tid as _gid
from pde.pde_body import PdeWords
from pde.pde_rates import (
    PdeGrid, pde_heat_varied_point, pde_varied_residual_point, pde_varied_product_point, pde_varied_jacobi_point,
    pde_upwind_varied_point, pde_wave_varied_start_point, pde_leapfrog_varied_point, pde_coefficient_look,
)


@always_inline
def pde_grid_of(n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32) -> PdeGrid:
    return PdeGrid(Int(n0), Int(n1), Int(n2), Int(first), Int(bc))


def pde_heat_varied_kernel[W: DType](src: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32, n1: Int32,
                                     n2: Int32, first: Int32, bc: Int32, g: Scalar[W], h0: Scalar[W], h1: Scalar[W],
                                     h2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_heat_varied_point(src, k, dst, i, pde_grid_of(n0, n1, n2, first, bc), g, h0, h1, h2)


def pde_varied_residual_kernel[W: DType](b: PdeWords[W], x: PdeWords[W], k: PdeWords[W], r: PdeWords[W], p: PdeWords[W],
                                         total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32, h0: Scalar[W],
                                         h1: Scalar[W], h2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_varied_residual_point(b, x, k, r, p, i, pde_grid_of(n0, n1, n2, first, bc), h0, h1, h2)


def pde_varied_product_kernel[W: DType](p: PdeWords[W], k: PdeWords[W], q: PdeWords[W], total: Int32, n0: Int32, n1: Int32,
                                        n2: Int32, first: Int32, bc: Int32, h0: Scalar[W], h1: Scalar[W], h2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_varied_product_point(p, k, q, i, pde_grid_of(n0, n1, n2, first, bc), h0, h1, h2)


def pde_varied_jacobi_kernel[W: DType](b: PdeWords[W], x: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32,
                                       n1: Int32, n2: Int32, first: Int32, bc: Int32, g: Scalar[W], h0: Scalar[W], h1: Scalar[W],
                                       h2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_varied_jacobi_point(b, x, k, dst, i, pde_grid_of(n0, n1, n2, first, bc), g, h0, h1, h2)


def pde_upwind_varied_kernel[W: DType](src: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32, n1: Int32,
                                       n2: Int32, first: Int32, bc: Int32, g: Scalar[W], plane: Int32, u0: Scalar[W],
                                       u1: Scalar[W], u2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_upwind_varied_point(src, k, dst, i, pde_grid_of(n0, n1, n2, first, bc), g, Int(plane), u0, u1, u2)


def pde_wave_varied_start_kernel[W: DType](src: PdeWords[W], vel: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], total: Int32,
                                           n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32, g: Scalar[W], dt: Scalar[W],
                                           hs0: Scalar[W], hs1: Scalar[W], hs2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_wave_varied_start_point(src, vel, k, dst, i, pde_grid_of(n0, n1, n2, first, bc), g, dt, hs0, hs1, hs2)


def pde_coefficient_look_kernel[W: DType](k: PdeWords[W], mark: PdeWords[W], total: Int32, planes: Int32, plane: Int32,
                                          signed: Int32):
    """The look alone: a backward's, which may run no forward step."""
    var i = _gid()
    if i >= Int(total):
        return
    pde_coefficient_look(k, mark, i, Int(planes), Int(plane), signed != 0)


def pde_heat_varied_first_kernel[W: DType](src: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], mark: PdeWords[W], total: Int32,
                                           n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32, g: Scalar[W], h0: Scalar[W],
                                           h1: Scalar[W], h2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_coefficient_look(k, mark, i, 1, 0, False)
    pde_heat_varied_point(src, k, dst, i, pde_grid_of(n0, n1, n2, first, bc), g, h0, h1, h2)


def pde_varied_residual_first_kernel[W: DType](b: PdeWords[W], x: PdeWords[W], k: PdeWords[W], r: PdeWords[W], p: PdeWords[W],
                                               mark: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32,
                                               bc: Int32, h0: Scalar[W], h1: Scalar[W], h2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_coefficient_look(k, mark, i, 1, 0, False)
    pde_varied_residual_point(b, x, k, r, p, i, pde_grid_of(n0, n1, n2, first, bc), h0, h1, h2)


def pde_varied_jacobi_first_kernel[W: DType](b: PdeWords[W], x: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], mark: PdeWords[W],
                                             total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32, g: Scalar[W],
                                             h0: Scalar[W], h1: Scalar[W], h2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_coefficient_look(k, mark, i, 1, 0, False)
    pde_varied_jacobi_point(b, x, k, dst, i, pde_grid_of(n0, n1, n2, first, bc), g, h0, h1, h2)


def pde_upwind_varied_first_kernel[W: DType](src: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], mark: PdeWords[W], total: Int32,
                                             n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32, g: Scalar[W], planes: Int32,
                                             plane: Int32, u0: Scalar[W], u1: Scalar[W], u2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_coefficient_look(k, mark, i, Int(planes), Int(plane), True)
    pde_upwind_varied_point(src, k, dst, i, pde_grid_of(n0, n1, n2, first, bc), g, Int(plane), u0, u1, u2)


def pde_wave_varied_first_kernel[W: DType](src: PdeWords[W], vel: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], mark: PdeWords[W],
                                           total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32, g: Scalar[W],
                                           dt: Scalar[W], hs0: Scalar[W], hs1: Scalar[W], hs2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_coefficient_look(k, mark, i, 1, 0, False)
    pde_wave_varied_start_point(src, vel, k, dst, i, pde_grid_of(n0, n1, n2, first, bc), g, dt, hs0, hs1, hs2)


def pde_leapfrog_varied_kernel[W: DType](prev: PdeWords[W], cur: PdeWords[W], k: PdeWords[W], dst: PdeWords[W], total: Int32,
                                         n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32, g: Scalar[W], s0: Scalar[W],
                                         s1: Scalar[W], s2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_leapfrog_varied_point(prev, cur, k, dst, i, pde_grid_of(n0, n1, n2, first, bc), g, s0, s1, s2)
