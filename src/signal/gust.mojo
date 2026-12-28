# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.signal.filtfilt(method='gust'): the tables of Gustafsson's initial conditions (lane w671, task T6 of
docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md; SciPy 1.18.1's `_filtfilt_gust`, scipy/signal/_signaltools.py
:4542-4718, after F. Gustafsson, "Determining the initial states in forward-backward filtering", IEEE Trans. Signal
Processing 44(4), 1996).

THE METHOD (SciPy's, one filter both ways). With order = max(len(a), len(b)) - 1 and m = n (or irlen when given and
n > 2 irlen): O (m x order) propagates an initial state to the output (column 0 lfilter's zero-input response from
the state e_0, column k that column shifted down by k); S = lfilter(b, a, O reversed) (equations (5)-(6));
M = [S^R - O, O^R - S] (rows m; with m < n the block form of section IV, rows 2 m); W = [S^R, O^R]. Each line's
correction is ic = lstsq(M, delta) with delta = y_bf - y_fb (its first and last m words when m < n), and
y = y_fb + W ic (equation (7)).

HERE (lane w705b, 2026-12-22: the tables are made on the call's own column; they were host code for every device): the
units below hold every step over float64 WORDS (core/d64_words.mojo: the native double on the host, NVIDIA and AMD, soft
binary64 on Apple, the same IEEE word for every operation used), so the host tasks (signal/host/gust_host.mojo) and the
device threads (signal/device/gust_device.mojo) make the same tables: O, S, M, then P = pinv(M) as SciPy's
linalg.lstsq(M, delta) solves it, and W, each rounded once to float32 for signal/sig_body.mojo `gust_line` (four DF2T
passes of the lfilter body, the correction P delta accumulated in the sample order, y_fb + W ic).

THE RANK RULE (audit w671a; the lane had zeroed a column below 1e-12 of its norm, a basic solution, not SciPy's):
lstsq's answer is the MINIMUM-NORM least-squares solution with its default cutoff (scipy/linalg/_basic.py lstsq:
cond = eps of float64, gelsd: a singular value at most cond times the largest is zero). M is full column rank in the
common case, but not always: rows < 2 order (a signal shorter than 2 order samples, or irlen < order) leaves it rank
deficient, and for rows >= 2 order no argument shows every filter's M full rank (poles near the unit circle make it
ill conditioned), so the rule assumes neither; where M is rank deficient a basic solution and the minimum-norm one
give different corrections W ic. So P = pinv(M) with
that cutoff: M = Q R by Householder reflections (stable whatever the rank), R = U S V^T by one-sided Jacobi
rotations (accurate singular values of the small R: c = 2 order columns), P = V S^+ U^T Q^T with S^+ zero for
every singular value at most eps(float64) times the largest. Full rank: P is M's least-squares operator exactly as
lstsq's; rank deficient: the minimum-norm one, as lstsq's.

THE UNITS AND THEIR ORDER (each unit writes only its own words):
  gust_response_unit   O's first column (one unit: a recurrence over the samples, serial by nature)
  gust_column_unit     column k of S (a recurrence over the column's samples; the columns are independent)
  gust_fill_unit       row r of M's and W's blocks, and that row's words of P cleared
  per reflector j (serial: each reads the columns the earlier ones left): gust_square_unit per chunk of rows,
  gust_head_unit (one unit: the norm, R's diagonal word, beta, the reflector's first word), then its three products
  over the columns right of it: gust_dot_unit per chunk and column, gust_scale_unit per column (the partial sums added
  in chunk order), gust_update_unit per row
  gust_small_unit      R's Jacobi rotations, the cutoff, pinv(R) into P's first columns (one unit: c^2 words, each
                       rotation reads the words the last one wrote)
  the reflectors in reverse over P^T: the same three products
A chunk is GUST_CHUNK rows on every column, so the words do not depend on a core or thread count. No module state.
"""
from core.d64_words import (
    D64, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dge, dgt, dmul, dneg, dsqrt, dsub, dto_f32,
)
from core.sym_jacobi64 import dsym_rotation

comptime GustPtr = MutPointer[UInt64, MutAnyOrigin]

#: rows per partial sum of the products over rows
comptime GUST_CHUNK = 256
#: float64's machine epsilon, 2**-52 (numpy.finfo(float64).eps: lstsq's default cond)
comptime GUST_EPS = UInt64(0x3CB0000000000000)
#: the most Jacobi sweeps over R (each sweep rotates every column pair once; a c x c R converges in well under 20)
comptime GUST_SWEEPS = 64


def gust_m(n: Int, has_irlen: Bool, irlen: Int) -> Int:
    """SciPy's m: n, or irlen when it is given and n > 2 irlen."""
    if not has_irlen or n <= 2 * irlen:
        return n
    return irlen


@always_inline
def gust_rows(n: Int, m: Int) -> Int:
    """The tables' rows: n (m == n), else the first m samples and the last m."""
    return n if m == n else 2 * m


@always_inline
def gust_chunks(rows: Int) -> Int:
    return (rows + GUST_CHUNK - 1) // GUST_CHUNK


def gust_small_words(c: Int) -> Int:
    """gust_small_unit's workspace: R (c x c), V (c x c), the squared singular values."""
    return 2 * c * c + c


# ---------------------------------------------------------------- O, S, M, W


@always_inline
def gust_response_unit(coef: GustPtr, nc: Int, m: Int, obs: GustPtr, z: GustPtr):
    """O's first column: lfilter(b, a, zeros(m), zi=e_0), the DF2T recurrence. `coef` is b then a (nc words each,
    a[0] = 1), z the nc - 1 states."""
    var a = coef.unsafe_offset(nc)
    var o = nc - 1
    for k in range(o):  # driver-loop: the states
        z[unsafe_offset=k] = D64_ONE if k == 0 else D64_ZERO
    for s in range(m):  # the recurrence over the samples (sequential by nature)
        var yv = z[unsafe_offset=0]
        for k in range(o - 1):  # driver-loop: the states, ascending
            z[unsafe_offset=k] = dsub(z[unsafe_offset=k + 1], dmul(a[unsafe_offset=k + 1], yv))
        z[unsafe_offset=o - 1] = dneg(dmul(a[unsafe_offset=o], yv))
        obs[unsafe_offset=s] = yv


@always_inline
def gust_column_unit(k: Int, coef: GustPtr, nc: Int, m: Int, obs: GustPtr, s_out: GustPtr, states: GustPtr):
    """Column k of S = lfilter(b, a, O reversed): its input is O[m - 1 - s, k] = obs[m - 1 - s - k]. The column's
    nc - 1 states at states[k (nc - 1)]."""
    var a = coef.unsafe_offset(nc)
    var o = nc - 1
    var z = states.unsafe_offset(k * o)
    for j in range(o):  # driver-loop: the states
        z[unsafe_offset=j] = D64_ZERO
    for s in range(m):  # the recurrence over the column's samples (sequential by nature)
        var r = m - 1 - s - k
        var xv = obs[unsafe_offset=r] if r >= 0 else D64_ZERO
        var yv = dadd(dmul(coef[unsafe_offset=0], xv), z[unsafe_offset=0])
        for j in range(o - 1):  # driver-loop: the states, ascending
            z[unsafe_offset=j] = dsub(dadd(dmul(coef[unsafe_offset=j + 1], xv), z[unsafe_offset=j + 1]), dmul(a[unsafe_offset=j + 1], yv))
        z[unsafe_offset=o - 1] = dsub(dmul(coef[unsafe_offset=o], xv), dmul(a[unsafe_offset=o], yv))
        s_out[unsafe_offset=s * o + k] = yv


@always_inline
def gust_fill_unit(r: Int, obs: GustPtr, s_in: GustPtr, o: Int, m: Int, whole: Bool, mm: GustPtr, w: GustPtr,
                   p: GustPtr):
    """Row r < m of the blocks of M and W (rows x 2 order, row-major; the second block's row is r, or m + r in the
    form of 2 m rows), with O[r, k] = obs[r - k] (0 above the diagonal); and P's columns r and m + r cleared
    (2 order x rows, row-major)."""
    var c = 2 * o
    var lower = r if whole else m + r
    var rows = m if whole else 2 * m
    for k in range(o):  # driver-loop: the order's columns
        var obs_r = obs[unsafe_offset=r - k] if r >= k else D64_ZERO
        var obs_rev = obs[unsafe_offset=m - 1 - r - k] if m - 1 - r >= k else D64_ZERO
        var s_rev = s_in[unsafe_offset=(m - 1 - r) * o + k]
        var s_r = s_in[unsafe_offset=r * o + k]
        mm[unsafe_offset=r * c + k] = dsub(s_rev, obs_r)
        mm[unsafe_offset=lower * c + o + k] = dsub(obs_rev, s_r)
        w[unsafe_offset=r * c + k] = s_rev
        w[unsafe_offset=lower * c + o + k] = obs_rev
        if not whole:  # the blocks off the diagonal of the 2 m row form
            mm[unsafe_offset=r * c + o + k] = D64_ZERO
            mm[unsafe_offset=lower * c + k] = D64_ZERO
            w[unsafe_offset=r * c + o + k] = D64_ZERO
            w[unsafe_offset=lower * c + k] = D64_ZERO
    for k in range(c):  # driver-loop: P's rows
        p[unsafe_offset=k * rows + r] = D64_ZERO
        p[unsafe_offset=k * rows + lower] = D64_ZERO


# ---------------------------------------------------------------- the reflectors
# Reflector j is I - beta u u^T, u = column j of M over rows j .. rows - 1, kept in place


@always_inline
def gust_square_unit(t: Int, mm: GustPtr, rows: Int, c: Int, j: Int, part: GustPtr):
    """Chunk t's sum of squares of column j over rows j .. rows - 1."""
    var s = D64_ZERO
    for r in range(max(j, t * GUST_CHUNK), min(rows, (t + 1) * GUST_CHUNK)):  # the chunk's rows, ascending
        var v = mm[unsafe_offset=r * c + j]
        s = dadd(s, dmul(v, v))
    part[unsafe_offset=t] = s


@always_inline
def gust_head_unit(mm: GustPtr, rows: Int, c: Int, j: Int, part: GustPtr, diag: GustPtr, betas: GustPtr):
    """Reflector j maps column j's rows j .. to alpha e_j: alpha = -sign(x_j) nrm (sign(0) = +) is R's diagonal word,
    x_j - alpha the reflector's first word, beta = 2 / (u^T u) = 1 / (nrm (nrm + |x_j|)). A zero column: the identity
    (beta 0), R's word 0."""
    var s = D64_ZERO
    for t in range(gust_chunks(rows)):  # the chunks' partial sums, in chunk order
        s = dadd(s, part[unsafe_offset=t])
    var nrm = dsqrt(s)
    if deq(nrm, D64_ZERO):
        diag[unsafe_offset=j] = D64_ZERO
        betas[unsafe_offset=j] = D64_ZERO
        return
    var x0 = mm[unsafe_offset=j * c + j]
    var alpha = dneg(nrm) if dge(x0, D64_ZERO) else nrm
    mm[unsafe_offset=j * c + j] = dsub(x0, alpha)
    diag[unsafe_offset=j] = alpha
    betas[unsafe_offset=j] = ddiv(D64_ONE, dmul(nrm, dadd(nrm, dabs(x0))))


@always_inline
def gust_dot_unit(u: Int, v: GustPtr, vc: Int, j: Int, rows: Int, dst: GustPtr, rs: Int, cs: Int, lo: Int, width: Int,
                  part: GustPtr):
    """Unit u = chunk width + k: the chunk's part of the dot of reflector j with column lo + k of dst (element (r, k)
    at dst[r rs + k cs])."""
    var t = u // width
    var k = lo + u - t * width
    var s = D64_ZERO
    for r in range(max(j, t * GUST_CHUNK), min(rows, (t + 1) * GUST_CHUNK)):  # the chunk's rows, ascending
        s = dadd(s, dmul(v[unsafe_offset=r * vc + j], dst[unsafe_offset=r * rs + k * cs]))
    part[unsafe_offset=u] = s


@always_inline
def gust_scale_unit(k: Int, rows: Int, width: Int, beta: GustPtr, part: GustPtr, scale: GustPtr):
    """Column k's factor: beta times its dot, the partial sums added in chunk order."""
    var s = D64_ZERO
    for t in range(gust_chunks(rows)):  # the chunks' partial sums, in chunk order
        s = dadd(s, part[unsafe_offset=t * width + k])
    scale[unsafe_offset=k] = dmul(beta[unsafe_offset=0], s)


@always_inline
def gust_update_unit(r: Int, v: GustPtr, vc: Int, j: Int, dst: GustPtr, rs: Int, cs: Int, lo: Int, width: Int,
                     scale: GustPtr):
    """Row r >= j of dst's columns lo .. lo + width - 1, less the reflector's row word times each column's factor."""
    var ur = v[unsafe_offset=r * vc + j]
    for k in range(width):  # driver-loop: the columns
        var at = r * rs + (lo + k) * cs
        dst[unsafe_offset=at] = dsub(dst[unsafe_offset=at], dmul(scale[unsafe_offset=k], ur))


# ---------------------------------------------------------------- R's singular values, pinv(R)


@always_inline
def gust_small_unit(mm: GustPtr, rows: Int, c: Int, diag: GustPtr, ws: GustPtr, p: GustPtr):
    """R (kmax x c, kmax = min(rows, c): `diag` and M's words right of it) by one-sided Jacobi: column pairs of R (and
    of V = I) are rotated until every pair is orthogonal to eps c of its norms, in the fixed pair order; then
    pinv(R) = sum over the kept l of V[:, l] u[:, l]^T / s_l^2 (c x kmax) into P's first kmax columns."""
    var kmax = min(rows, c)
    var u = ws
    var vv = ws.unsafe_offset(c * c)
    var sq = ws.unsafe_offset(2 * c * c)
    for i in range(c):  # driver-loop: the words of R and V
        for k in range(c):  # driver-loop: the row's words
            u[unsafe_offset=i * c + k] = D64_ZERO if i >= kmax or k < i else (diag[unsafe_offset=i] if k == i else mm[unsafe_offset=i * c + k])
            vv[unsafe_offset=i * c + k] = D64_ONE if k == i else D64_ZERO
    var tol = dmul(dfrom_int(c), GUST_EPS)
    for _ in range(GUST_SWEEPS):  # driver-loop: the sweeps (until no pair rotates)
        var rotated = False
        for a in range(c - 1):  # driver-loop: the pairs' first column
            for b in range(a + 1, c):  # driver-loop: the pairs' second column
                var al = D64_ZERO
                var be = D64_ZERO
                var ga = D64_ZERO
                for i in range(kmax):  # driver-loop: R's rows, ascending
                    var ua = u[unsafe_offset=i * c + a]
                    var ub = u[unsafe_offset=i * c + b]
                    al = dadd(al, dmul(ua, ua))
                    be = dadd(be, dmul(ub, ub))
                    ga = dadd(ga, dmul(ua, ub))
                var aga = dabs(ga)
                if deq(aga, D64_ZERO) or not dgt(aga, dmul(tol, dsqrt(dmul(al, be)))):
                    continue
                rotated = True
                var turn = dsym_rotation(al, be, ga)
                var cs = turn[0]
                var sn = turn[1]
                for i in range(kmax):  # driver-loop: R's rows
                    var ua = u[unsafe_offset=i * c + a]
                    var ub = u[unsafe_offset=i * c + b]
                    u[unsafe_offset=i * c + a] = dsub(dmul(cs, ua), dmul(sn, ub))
                    u[unsafe_offset=i * c + b] = dadd(dmul(sn, ua), dmul(cs, ub))
                for i in range(c):  # driver-loop: V's rows
                    var va = vv[unsafe_offset=i * c + a]
                    var vb = vv[unsafe_offset=i * c + b]
                    vv[unsafe_offset=i * c + a] = dsub(dmul(cs, va), dmul(sn, vb))
                    vv[unsafe_offset=i * c + b] = dadd(dmul(sn, va), dmul(cs, vb))
        if not rotated:
            break
    var smax = D64_ZERO
    for l in range(c):  # driver-loop: R's columns: the squared singular values
        var s = D64_ZERO
        for i in range(kmax):  # driver-loop: R's rows, ascending
            s = dadd(s, dmul(u[unsafe_offset=i * c + l], u[unsafe_offset=i * c + l]))
        sq[unsafe_offset=l] = s
        var sl = dsqrt(s)
        if dgt(sl, smax):
            smax = sl
    var cut = dmul(GUST_EPS, smax)
    for l in range(c):  # driver-loop: R's columns
        if not dgt(dsqrt(sq[unsafe_offset=l]), cut):
            continue  # a singular value at most eps x the largest: zero (lstsq's default cond)
        var inv = ddiv(D64_ONE, sq[unsafe_offset=l])
        for j in range(c):  # driver-loop: P's rows
            var f = dmul(vv[unsafe_offset=j * c + l], inv)
            for i in range(kmax):  # driver-loop: R's rows
                p[unsafe_offset=j * rows + i] = dadd(p[unsafe_offset=j * rows + i], dmul(f, u[unsafe_offset=i * c + l]))


@always_inline
def gust_round_unit(i: Int, src: GustPtr, dst: MutPointer[Float32, MutAnyOrigin]):
    """Word i of a table rounded once to float32."""
    dst[unsafe_offset=i] = dto_f32(src[unsafe_offset=i])
