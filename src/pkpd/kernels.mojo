# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device kernels of the pharmacometrics numerics (lane pk-ode-1): one thread per unit of pkpd/units.mojo (a
matrix, a (matrix, time) pair, a subject), each over its own span of one workspace buffer. Only the GPU binding
imports this file."""
from max.gpu import block_dim, block_idx, thread_idx
from pkpd.bodies import FPtr, IPtr
from pkpd.engine import PkOptions
from pkpd.units import pk_expm_unit, pk_expm_affine_unit, pk_sim_unit


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def pk_expm_kernel(a: FPtr, dst: FPtr, status: IPtr, ws: FPtr, piv: IPtr, b: Int32, n: Int32, words: Int32):
    var t = _tid()
    if t < Int(b):
        pk_expm_unit(a, dst, status, ws, piv, Int(n), Int(words), t)


def pk_expm_affine_kernel(a: FPtr, x0: FPtr, u: FPtr, times: FPtr, dst: FPtr, status: IPtr, ws: FPtr, piv: IPtr,
                          units: Int32, n: Int32, m: Int32, words: Int32):
    var t = _tid()
    if t < Int(units):
        pk_expm_affine_unit(a, x0, u, times, dst, status, ws, piv, Int(n), Int(m), Int(words), t)


def pk_sim_kernel[METHOD: Int](rf: FPtr, ri: IPtr, off: IPtr, prm: FPtr, dmod: FPtr, x0: FPtr, spec: IPtr, dst: FPtr,
                               stat: IPtr, ws: FPtr, piv: IPtr, subjects: Int32, n_rec: Int32, route: Int32, n: Int32,
                               nparams: Int32, dense: Int32, max_steps: Int32, max_ss_iter: Int32, rtol: Float32,
                               atol: Float32, max_step: Float32, first_step: Float32, ss_rtol: Float32,
                               ss_atol: Float32, words: Int32):
    var t = _tid()
    if t < Int(subjects):
        var opt = PkOptions(Int(route), Int(n), dense != Int32(0), rtol, atol, max_step, first_step, Int(max_steps),
                            ss_rtol, ss_atol, Int(max_ss_iter))
        pk_sim_unit[METHOD](opt, rf, ri, off, prm, Int(nparams), dmod, x0, spec, dst, stat, ws, piv, Int(words),
                            Int(n_rec), t)
