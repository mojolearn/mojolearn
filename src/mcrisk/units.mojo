# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The units of the Monte Carlo pricing and risk family (lane nf-montecarlo, 2026-12-01): one option, one path, one
scenario, one sample. The device kernels (mcrisk/kernels.mojo, one thread per unit) and the host column
(mcrisk/host_run.mojo, contiguous unit ranges across the host cores) call these same functions, so a unit never
waits on another and the two columns write the same words. No GPU import: both bindings compile this file.

A "stride" argument is 0 (a scalar broadcast to every unit) or 1 (one word per unit): input i of unit u is
`p[u * stride]`.
"""
from mcrisk.arith import FPtr, IPtr
from mcrisk.bs import bs_value, bs_implied_vol


@always_inline
def bs_unit(s: FPtr, k: FPtr, t: FPtr, r: FPtr, sig: FPtr, q: FPtr, cp: FPtr, dst: FPtr, what: Int, ss: Int, sk: Int,
            st: Int, sr: Int, ssig: Int, sq: Int, scp: Int, u: Int):
    """Option u: its price or Greek."""
    dst[unsafe_offset=u] = bs_value(what, cp[unsafe_offset=u * scp], s[unsafe_offset=u * ss], k[unsafe_offset=u * sk], t[unsafe_offset=u * st], r[unsafe_offset=u * sr], sig[unsafe_offset=u * ssig], q[unsafe_offset=u * sq])


@always_inline
def iv_unit(price: FPtr, s: FPtr, k: FPtr, t: FPtr, r: FPtr, q: FPtr, cp: FPtr, dst: FPtr, status: IPtr, tol: Float32,
            maxiter: Int, sp: Int, ss: Int, sk: Int, st: Int, sr: Int, sq: Int, scp: Int, u: Int):
    """Option u: its implied volatility and status."""
    var res = bs_implied_vol(cp[unsafe_offset=u * scp], price[unsafe_offset=u * sp], s[unsafe_offset=u * ss], k[unsafe_offset=u * sk], t[unsafe_offset=u * st], r[unsafe_offset=u * sr], q[unsafe_offset=u * sq], tol,
                             maxiter)
    dst[unsafe_offset=u] = res[0]
    status[unsafe_offset=u] = res[1]
