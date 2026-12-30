# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The units of the pharmacometrics numerics (lane pk-ode-1): one matrix, one (matrix, time) pair, one subject. The
device kernels (pkpd/kernels.mojo, one thread per unit) and the host column (pkpd/pkpd_host_run.mojo, contiguous unit
ranges across the host cores) call these same functions over their own spans of one workspace buffer, so a unit
never waits on another and the two columns write the same words. No GPU import: both bindings compile this file."""
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_MMAX, PK_ERR_RECORD, PK_STAT_WORDS
from pkpd.codes import (  # lane w1116: the tangent units
    PK_METHOD_EXPM, PK_METHOD_RK45_TANGENT, PK_METHOD_BDF_TANGENT, PK_METHOD_EXPM_TANGENT, PK_TANGENT_PIV,
)
from pkpd.expm_bodies import pk_expm, pk_expm_affine
from pkpd.engine import PkOptions, pk_subject_run

@always_inline
def pk_expm_unit(a: FPtr, dst: FPtr, status: IPtr, ws: FPtr, piv: IPtr, n: Int, words: Int, i: Int):
    """Matrix i of a batch: dst[i] = expm(a[i]). Its pivots are the n words at i n of `piv` (lane w641, T3: was a
    stride of PK_MMAX, which bounded linalg.expm at 17 x 17; the workspace was already the launch's `words` per
    matrix, so any n fits)."""
    var nn = n * n
    status[unsafe_offset=i] = Int32(pk_expm(ws, i * words, piv, i * n, n, a, i * nn, dst, i * nn))


@always_inline
def pk_expm_affine_unit(a: FPtr, x0: FPtr, u: FPtr, times: FPtr, dst: FPtr, status: IPtr, ws: FPtr, piv: IPtr,
                        n: Int, m: Int, words: Int, unit: Int):
    """Pair unit = (matrix b, time k), b = unit / m: dst[b, k] = exp(t_k A_b) x0_b + int_0^t_k exp(s A_b) ds u_b (A_b the
    caller's row-major words)."""
    var b = unit // m
    var k = unit % m
    var mat = unit * words + (words - (n + 1) * (n + 1))
    status[unsafe_offset=unit] = Int32(pk_expm_affine[True](ws, unit * words, piv, unit * PK_MMAX, n, a, b * n * n, u, b * n, times[unsafe_offset=k],
                                        x0, b * n, dst, unit * n, ws, mat))


@always_inline
def pk_sim_unit[METHOD: Int](opt: PkOptions, rf: FPtr, ri: IPtr, off: IPtr, prm: FPtr, nparams: Int, dmod: FPtr,
                             x0: FPtr, spec: IPtr, dst: FPtr, stat: IPtr, ws: FPtr, piv: IPtr, words: Int,
                             n_rec: Int, s: Int):
    """Subject s."""
    var n = opt.n
    var r0 = Int(off[unsafe_offset=s])
    var r1 = Int(off[unsafe_offset=s + 1])
    if r0 < 0 or r1 < r0 or r1 > n_rec:
        stat[unsafe_offset=s * PK_STAT_WORDS] = Int32(PK_ERR_RECORD)
        stat[unsafe_offset=s * PK_STAT_WORDS + 1] = Int32(r0)
        for w in range(2, PK_STAT_WORDS):
            stat[unsafe_offset=s * PK_STAT_WORDS + w] = Int32(0)
        return
    comptime if METHOD == PK_METHOD_EXPM_TANGENT:
        # lane w1116 (pkpd/codes.mojo THE TANGENT RUNS): the linear propagator on the unit's 2 m x 2 m matrix, its
        # pivots PK_TANGENT_PIV words a unit
        pk_subject_run[PK_METHOD_EXPM](opt, ws, s * words, piv, s * PK_TANGENT_PIV, prm, s * nparams, spec, dmod,
                                       s * 4 * n, x0, s * n, rf, ri, r0, r1, dst, stat, s * PK_STAT_WORDS)
    elif METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT:
        pk_subject_run[METHOD](opt, ws, s * words, piv, s * PK_TANGENT_PIV, prm, s * nparams, spec, dmod, s * 4 * n,
                               x0, s * n, rf, ri, r0, r1, dst, stat, s * PK_STAT_WORDS)
    else:
        pk_subject_run[METHOD](opt, ws, s * words, piv, s * PK_MMAX, prm, s * nparams, spec, dmod, s * 4 * n, x0,
                               s * n, rf, ri, r0, r1, dst, stat, s * PK_STAT_WORDS)


