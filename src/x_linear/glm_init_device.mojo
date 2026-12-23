# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GLM FIT'S PROLOGUE ON THE DEVICE: the targets' range facts, the objective's denominator and the
intercept's start, for PoissonRegressor, GammaRegressor and TweedieRegressor.

Lane w749a (2026-12-23): the three kernels moved here verbatim out of x_linear/device.mojo, because the fit now
has two drivers that launch them: the Newton-Cholesky grid (x_linear/device.mojo `_glm_fit_grid`) and the L-BFGS
grid (x_linear/glm_lbfgs_grid.mojo `glm_lbfgs_fit_grid`), and the second cannot import the first (device.mojo
imports it). One prologue, the same statements and the same words for both solvers; nothing a Newton fit runs
changed. A launch uses GLM_INIT_TPB threads a block (x_linear/device.mojo's XG_TPB is the same number).
"""
from max.gpu import block_idx, thread_idx
from std.memory import bitcast
from x_decomp.ops import FP, IP, ld, st, sti, fill
from x_linear.tops import fold_fa, chain_fmad, fold_parts, FOLD_BLOCK
from x_linear.glm import glm_start_of
from x_linear.witness import witness_end

comptime GLM_INIT_TPB = 256


@always_inline
def glm_init_blocks(count: Int) -> Int:
    """Blocks of a launch over `count` threads of work."""
    return (count + GLM_INIT_TPB - 1) // GLM_INIT_TPB


def glm_ydom_kernel(y: FP, n: Int32, flag: IP, wf: IP, woff: Int32, nonce: Int32):
    """The targets' range facts (x_linear/glm_ydom.mojo), one thread a row,
    by bits: flag[0] some y < 0, flag[1] some y > 0, flag[2] some y == 0.
    Every writer stores the same 1; idempotent."""
    var i = Int(block_idx.x) * GLM_INIT_TPB + Int(thread_idx.x)
    if i < Int(n):
        var b = bitcast[DType.uint32](ld(y, i))
        if (b & UInt32(0x7FFFFFFF)) == UInt32(0):
            sti(flag, 2, 1)
        elif (b >> 31) != UInt32(0):
            sti(flag, 0, 1)
        else:
            sti(flag, 1, 1)
    witness_end(wf, woff, nonce)


def glm_init_parts_kernel(y: FP, n: Int32, nb: Int32, sw: Int32, parts: FP, wf: IP, woff: Int32, nonce: Int32):
    """parts[b] = the block's weight sum (sw), parts[nb + b] = its y sum (sum w y with sw)."""
    var b = Int(block_idx.x) * GLM_INIT_TPB + Int(thread_idx.x)
    var nn = Int(n)
    var nbb = Int(nb)
    if b < nbb:
        var lo = b * FOLD_BLOCK
        var cnt = min(FOLD_BLOCK, nn - lo)
        if sw != 0:
            st(parts, b, fold_fa(y, nn + lo, 1, cnt))
            st(parts, nbb + b, chain_fmad(y, nn + lo, 1, y, lo, 1, cnt))
        else:
            st(parts, nbb + b, fold_fa(y, lo, 1, cnt))
    witness_end(wf, woff, nonce)


def glm_init_finish_kernel(parts: FP, nf: Float32, nb: Int32, d: Int32, fi: Int32, link: Int32, sw: Int32,
                           res: FP, sc: FP, wf: IP, woff: Int32, nonce: Int32):
    """The partials folded ascending: den (sc[0]) and the intercept start."""
    var nbb = Int(nb)
    var dd = Int(d)
    var den = fold_parts(parts, 0, nbb) if sw != 0 else nf
    st(sc, 0, den)
    fill(res, 0, dd + 3, Float32(0))
    if fi != 0:
        st(res, dd, glm_start_of(fold_parts(parts, nbb, nbb), nf, den, Int(link), sw != 0))
    witness_end(wf, woff, nonce)
