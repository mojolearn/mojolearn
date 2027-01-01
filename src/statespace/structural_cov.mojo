# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COVARIANCE OF A STRUCTURAL MODEL'S PARAMETERS (UnobservedComponents.fit(cov_type=...); lane w1289d): one body a
series, on the device (statespace/device.mojo `ss_uc_cov_kernel`) and on the host (statespace/host_run.mojo). No launch, no
allocation: the words are the caller's (`uc_cov_words`).

THE KINDS (statsmodels' names; SS_UCC_*), in the parameters themselves, the regressors' coefficients included. With l_t
step t's term of the log-likelihood, v_t its innovation and F_t the innovation's variance, each a function of the parameters:
  opg            B^-1,  B = sum_t dl_t dl_t'                              the outer product of the gradients
  oim            A^-1,  A = sum_t (dF_t dF_t' / (2 F_t^2) + dv_t dv_t' / F_t)       Harvey's information matrix (1989)
  approx         H^-1,  H = - the second derivatives of sum_t l_t
  robust         A^-1 B A^-1        robust_approx  H^-1 B H^-1            Huber's and White's
The sums run over the steps the likelihood counts.

THE DERIVATIVES are central differences of the filter's own words, PINNED: a variance p moves by p / 64, a regressor's
coefficient by a quarter of the series' own scale over its column's (the innovations are linear in it, so no step is too
wide), the cycle's frequency and damping and the autoregression's coefficients by 1 / 256; l_t is differenced step by step
and the differences are summed as a fixed tree, so the float32 sums do not cancel.

A PARAMETER THE SERIES SAYS NOTHING ABOUT (no information on the diagonal, or a filter that fails beside it) has NaN in its
row and column and in its standard error; the others' are those of the rest. The matrices are inverted with their diagonals
scaled to 1. State: none. Serial within a series: 2 K passes of the filter, 2 K (K + 1) more of the second derivatives."""
from std.math import nan

from statespace.arith import SP, sadd, ssub, smul, sdiv, ssqrt, sload, tdot, tree_sum
from statespace.components import UV_B, UV_H, UV_M, UV_MI, _sees, uc_explained, uc_model, uc_row, uc_run, uvec, uw
from statespace.mat import gj_inverse
from statespace.request import UCS_CYC, UCS_HEAD, UCS_IRR, UCS_K, UCS_KV, UCS_KX, UCS_N, UCS_XS
from statespace.structural import _uc_scale

# the kinds (core/schema/statespace.json cov_type)
comptime SS_UCC_NONE = 0
comptime SS_UCC_OPG = 1
comptime SS_UCC_OIM = 2
comptime SS_UCC_APPROX = 3
comptime SS_UCC_ROBUST = 4
comptime SS_UCC_ROBUST_APPROX = 5


def uc_cov_words(nt: Int, k: Int) -> Int:
    """The work words of one series of nt steps and k parameters (`uc_cov_one`)."""
    return 3 * nt * k + 3 * nt + 6 * k * k + 3 * k


@always_inline
def _uc_innovations[W: Int](spec: SP, nt: Int, xr: SP, y: SP, par: SP, lt: SP, ws: SP, pm: SP, pc: SP, pi: SP, v: SP, f: SP):
    """Each counted step's innovation and its variance after `uc_run[W, True]` at `par`, from the kept steps; a step the
    likelihood leaves out holds a variance of 0."""
    var n = uw(spec, UCS_N)
    var kx = uw(spec, UCS_KX)
    var xs = uw(spec, UCS_XS)
    var kb = kx if xs < 0 else 0
    var h = uvec(ws, W, UV_H)
    var m = uvec(ws, W, UV_M)
    var mi = uvec(ws, W, UV_MI)
    var r = par[unsafe_offset=0] if uw(spec, UCS_IRR) != 0 else Float32(0.0)
    for i in range(n):
        h[unsafe_offset=i] = spec[unsafe_offset=UCS_HEAD + i]
    for t in range(nt):  # the steps (each from its own kept words)
        v[unsafe_offset=t] = Float32(0.0)
        f[unsafe_offset=t] = Float32(0.0)
        if lt[unsafe_offset=t] == Float32(0.0):
            continue  # not counted: a missing one, or one that finds a diffuse state
        uc_row(xs, kx, xr, t, h)
        var ps = pc.unsafe_offset(t * n * n)
        var pinf = pi.unsafe_offset(t * n * n)
        for i in range(n):
            m[unsafe_offset=i] = tdot[W](ps.unsafe_offset(i * n), 1, h, 1, n)
            mi[unsafe_offset=i] = tdot[W](pinf.unsafe_offset(i * n), 1, h, 1, n)
        if _sees(n, h, pinf, tdot[W](h, 1, mi, 1, n)):
            continue  # the exact diffuse likelihood's own steps
        f[unsafe_offset=t] = sadd(tdot[W](h, 1, m, 1, n), r)
        v[unsafe_offset=t] = ssub(ssub(sload(y, t), tdot[W](h, 1, pm.unsafe_offset(t * n), 1, n)),
                                  uc_explained(kb, xr, t, uvec(ws, W, UV_B)))


@always_inline
def _invert(a: SP, k: Int, w: SP, live: SP, dst: SP):
    """dst = the inverse of the symmetric k x k matrix a, whose diagonal is scaled to 1 first (w: 3 k^2 words). live[j] is
    cleared where a's diagonal has no positive word, and that row and column are left out (dst 0)."""
    var s = w.unsafe_offset(2 * k * k)
    for j in range(k):
        if not (a[unsafe_offset=j * k + j] > Float32(0.0)):
            live[unsafe_offset=j] = Float32(0.0)
    for i in range(k):
        for j in range(k):
            var on = live[unsafe_offset=i] != Float32(0.0) and live[unsafe_offset=j] != Float32(0.0)
            var unit = Float32(1.0) if i == j else Float32(0.0)
            s[unsafe_offset=i * k + j] = unit if i == j or not on else sdiv(
                a[unsafe_offset=i * k + j], smul(ssqrt(a[unsafe_offset=i * k + i]), ssqrt(a[unsafe_offset=j * k + j])))
    if gj_inverse[4](s, k, w, dst) != 0:
        for j in range(k):  # parameters the series does not tell apart
            live[unsafe_offset=j] = Float32(0.0)
    for i in range(k):
        for j in range(k):
            var on = live[unsafe_offset=i] != Float32(0.0) and live[unsafe_offset=j] != Float32(0.0)
            dst[unsafe_offset=i * k + j] = Float32(0.0) if not on else sdiv(
                dst[unsafe_offset=i * k + j], smul(ssqrt(a[unsafe_offset=i * k + i]), ssqrt(a[unsafe_offset=j * k + j])))


@always_inline
def uc_cov_one[W: Int](
    b: Int, nt: Int, spec: SP, x: SP, xreg: SP, params: SP, kind: Int, smean: SP, scov: SP, pm: SP, pc: SP, llt: SP,
    work: SP, dst: SP, ws: SP,
) -> Int32:
    """Series b's covariance of its fitted parameters (b's row of `params`, K of them) of the kind SS_UCC_* (module note):
    K x K words at dst + b (K + 1) K, then the K standard errors. Returns 0."""
    var n = uw(spec, UCS_N)
    var searched = uw(spec, UCS_K)
    var kv = uw(spec, UCS_KV)
    var kx = uw(spec, UCS_KX)
    var kb = kx if uw(spec, UCS_XS) < 0 else 0
    var k = searched + kb
    var y = x.unsafe_offset(b * nt)
    var xr = xreg.unsafe_offset(b * nt * kx)
    var lt = llt.unsafe_offset(b * nt)
    var pmb = pm.unsafe_offset(b * nt * n)
    var pcb = pc.unsafe_offset(b * nt * n * n)
    var sm = smean.unsafe_offset(b * nt * n)
    var sc = scov.unsafe_offset(b * nt * n * n)
    var par = params.unsafe_offset(b * k)
    var o = dst.unsafe_offset(b * (k + 1) * k)
    var g = work.unsafe_offset(b * uc_cov_words(nt, k))  # dl_t, a row a parameter
    var dv = g.unsafe_offset(nt * k)
    var df = dv.unsafe_offset(nt * k)
    var row = df.unsafe_offset(nt * k)
    var base = row.unsafe_offset(nt)  # F_t at the parameters
    var low = base.unsafe_offset(nt)  # the lower pass's F_t
    var info = low.unsafe_offset(nt)
    var outer = info.unsafe_offset(k * k)
    var held = outer.unsafe_offset(k * k)
    var spare = held.unsafe_offset(k * k)
    var step = spare.unsafe_offset(3 * k * k)
    var tr = step.unsafe_offset(k)
    var live = tr.unsafe_offset(k)

    var scale = ssqrt(_uc_scale(y, nt, lt))
    var scales = spec.unsafe_offset(UCS_HEAD + 3 * n + n * n + kx)
    for j in range(k):
        live[unsafe_offset=j] = Float32(1.0)
        if j < kv:
            step[unsafe_offset=j] = smul(par[unsafe_offset=j], Float32(0.015625))
        elif j < searched:
            step[unsafe_offset=j] = Float32(0.00390625)
        else:
            step[unsafe_offset=j] = smul(Float32(0.25), sdiv(scale, scales[unsafe_offset=j - searched]))
        if not (step[unsafe_offset=j] > Float32(0.0)):
            live[unsafe_offset=j] = Float32(0.0)
    var harvey = kind == SS_UCC_OIM or kind == SS_UCC_ROBUST
    var scores = kind == SS_UCC_OPG or kind == SS_UCC_ROBUST or kind == SS_UCC_ROBUST_APPROX
    if harvey:
        if uc_run[W, True](spec, nt, y, xr, par, True, lt, ws, pmb, pcb, sc, sm) != 0:
            for j in range(k):
                live[unsafe_offset=j] = Float32(0.0)
        _uc_innovations[W](spec, nt, xr, y, par, lt, ws, pmb, pcb, sc, row, base)
    # each parameter's central differences of l_t, v_t and F_t
    for e in range(2 * k if (harvey or scores) else 0):  # the passes of the filter (serial within a series)
        var j = e // 2
        var up = e % 2 == 0
        if live[unsafe_offset=j] == Float32(0.0):
            continue
        for i in range(k):
            tr[unsafe_offset=i] = par[unsafe_offset=i]
        tr[unsafe_offset=j] = sadd(par[unsafe_offset=j], step[unsafe_offset=j] if up else -step[unsafe_offset=j])
        if uc_run[W, True](spec, nt, y, xr, tr, True, lt, ws, pmb, pcb, sc, sm) != 0:
            live[unsafe_offset=j] = Float32(0.0)
            continue
        var over = sdiv(Float32(0.5), step[unsafe_offset=j])
        var gj = g.unsafe_offset(j * nt)
        for t in range(nt):
            gj[unsafe_offset=t] = lt[unsafe_offset=t] if up else smul(ssub(gj[unsafe_offset=t], lt[unsafe_offset=t]), over)
        if harvey:
            var vj = dv.unsafe_offset(j * nt)
            var fj = df.unsafe_offset(j * nt)
            if up:
                _uc_innovations[W](spec, nt, xr, y, tr, lt, ws, pmb, pcb, sc, vj, fj)
            else:
                _uc_innovations[W](spec, nt, xr, y, tr, lt, ws, pmb, pcb, sc, row, low)
                for t in range(nt):
                    vj[unsafe_offset=t] = smul(ssub(vj[unsafe_offset=t], row[unsafe_offset=t]), over)
                    fj[unsafe_offset=t] = smul(ssub(fj[unsafe_offset=t], low[unsafe_offset=t]), over)
    for i in range(k * k):
        info[unsafe_offset=i] = Float32(0.0)
        outer[unsafe_offset=i] = Float32(0.0)
    for i in range(k):
        for j in range(i + 1):
            if live[unsafe_offset=i] == Float32(0.0) or live[unsafe_offset=j] == Float32(0.0):
                continue
            if scores:
                for t in range(nt):
                    row[unsafe_offset=t] = smul(g[unsafe_offset=i * nt + t], g[unsafe_offset=j * nt + t])
                var whole = tree_sum(row, nt)
                outer[unsafe_offset=i * k + j] = whole
                outer[unsafe_offset=j * k + i] = whole
            if harvey:
                for t in range(nt):
                    var f = base[unsafe_offset=t]
                    row[unsafe_offset=t] = Float32(0.0)
                    if f > Float32(0.0):
                        var turned = smul(sdiv(df[unsafe_offset=i * nt + t], f), sdiv(df[unsafe_offset=j * nt + t], f))
                        var moved = sdiv(smul(dv[unsafe_offset=i * nt + t], dv[unsafe_offset=j * nt + t]), f)
                        row[unsafe_offset=t] = sadd(smul(Float32(0.5), turned), moved)
                var whole = tree_sum(row, nt)
                info[unsafe_offset=i * k + j] = whole
                info[unsafe_offset=j * k + i] = whole
    if kind == SS_UCC_APPROX or kind == SS_UCC_ROBUST_APPROX:
        for i in range(k):
            for j in range(i + 1):
                for t in range(nt):
                    row[unsafe_offset=t] = Float32(0.0)
                for corner in range(4):  # l(++) - l(+-) - l(-+) + l(--), step by step
                    if live[unsafe_offset=i] == Float32(0.0) or live[unsafe_offset=j] == Float32(0.0):
                        break
                    for l in range(k):
                        tr[unsafe_offset=l] = par[unsafe_offset=l]
                    tr[unsafe_offset=i] = sadd(tr[unsafe_offset=i], step[unsafe_offset=i] if corner < 2 else -step[unsafe_offset=i])
                    tr[unsafe_offset=j] = sadd(tr[unsafe_offset=j], step[unsafe_offset=j] if corner % 2 == 0 else -step[unsafe_offset=j])
                    if uc_run[W, True](spec, nt, y, xr, tr, True, lt, ws, pmb, pcb, sc, sm) != 0:
                        live[unsafe_offset=i] = Float32(0.0)
                        break
                    var minus = corner == 1 or corner == 2
                    for t in range(nt):
                        row[unsafe_offset=t] = ssub(row[unsafe_offset=t], lt[unsafe_offset=t]) if minus else sadd(
                            row[unsafe_offset=t], lt[unsafe_offset=t])
                var second = sdiv(tree_sum(row, nt), smul(Float32(4.0), smul(step[unsafe_offset=i], step[unsafe_offset=j]))) \
                    if live[unsafe_offset=i] != Float32(0.0) and live[unsafe_offset=j] != Float32(0.0) else Float32(0.0)
                info[unsafe_offset=i * k + j] = -second
                info[unsafe_offset=j * k + i] = -second
    if kind == SS_UCC_OPG:
        _invert(outer, k, spare, live, o)
    else:
        _invert(info, k, spare, live, o)
        if kind == SS_UCC_ROBUST or kind == SS_UCC_ROBUST_APPROX:
            for i in range(k):  # held = the inverse times the outer product, then times the inverse
                for j in range(k):
                    var s = Float32(0.0)
                    for l in range(k):
                        s = sadd(s, smul(o[unsafe_offset=i * k + l], outer[unsafe_offset=l * k + j]))
                    held[unsafe_offset=i * k + j] = s
            for i in range(k):
                for j in range(k):
                    var s = Float32(0.0)
                    for l in range(k):
                        s = sadd(s, smul(held[unsafe_offset=i * k + l], o[unsafe_offset=l * k + j]))
                    spare[unsafe_offset=i * k + j] = s
            for i in range(k * k):
                o[unsafe_offset=i] = spare[unsafe_offset=i]
    for i in range(k):
        for j in range(k):
            if live[unsafe_offset=i] == Float32(0.0) or live[unsafe_offset=j] == Float32(0.0):
                o[unsafe_offset=i * k + j] = nan[DType.float32]()
        var variance = o[unsafe_offset=i * k + i]
        o[unsafe_offset=k * k + i] = ssqrt(variance) if variance > Float32(0.0) else nan[DType.float32]()
    return Int32(0)
