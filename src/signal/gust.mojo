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

HERE: the tables are made ONCE PER CALL on the host in float64 (the host column's units, as lfilter_zi's, then
rounded once to float32 for the bodies): O, S, M, then P = pinv(M) as SciPy's linalg.lstsq(M, delta) solves it,
and W. The per-line work is signal/sig_body.mojo `gust_line` (four DF2T passes of the lfilter body, the correction
P delta accumulated in the sample order, y_fb + W ic), the same words on every column.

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

PARALLEL: S's columns are independent units (one host task each); the products over rows (each reflector's dots
and updates, applied to every remaining column in one pass, and Q applied to form P) are split in fixed chunks of
GUST_CHUNK rows across the host's cores, each dot's partial sums added in chunk order, so the words do not depend on
the core count. SERIAL BY NATURE: O's first column (a recurrence over the samples), the c reflectors (each reads the
columns the earlier ones left) and the Jacobi sweeps over the c x c R (a few thousand words). No module state.
"""
from core.host_parallel import host_parallelize
from signal.sig_math import m64, sqrt64

#: rows per host task of the products over rows
comptime GUST_CHUNK = 4096
comptime _P64 = MutPointer[Float64, MutUntrackedOrigin]


struct GustTables(Movable):
    """The tables of one call: `p` (2 order x rows, row-major) the least-squares operator, `w` (rows x 2 order) the
    correction's rows; rows = n (m == n) or 2 m."""

    var order: Int
    var m: Int
    var rows: Int
    var p: List[Float64]
    var w: List[Float64]
    #: the same tables rounded once to float32 (what the program reads; at least one word each)
    var p32: List[Float32]
    var w32: List[Float32]

    def __init__(out self):
        self.order = 0
        self.m = 0
        self.rows = 0
        self.p = List[Float64]()
        self.w = List[Float64]()
        self.p32 = List[Float32]()
        self.w32 = List[Float32]()


@always_inline
def _tasks(total: Int) -> Int:
    return max((total + GUST_CHUNK - 1) // GUST_CHUNK, 1)


@always_inline
def _at(values: List[Float64]) -> _P64:
    return _P64(unsafe_from_address=Int(values.unsafe_ptr()))


def _round32(values: List[Float64]) -> List[Float32]:
    """`values` rounded once to float32 (at least one word), in parallel chunks of GUST_CHUNK words."""
    var count = len(values)
    var dst = List[Float32](length=max(count, 1), fill=Float32(0))
    var dp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(dst.unsafe_ptr()))
    var sp = _at(values)

    def task(t: Int) {imm dp, imm sp, imm count}:
        for i in range(t * GUST_CHUNK, min(count, (t + 1) * GUST_CHUNK)):  # the chunk's words
            dp[i] = Float32(sp[i])

    host_parallelize(task, _tasks(count))
    _ = len(values)
    return dst^


def gust_m(n: Int, has_irlen: Bool, irlen: Int) -> Int:
    """SciPy's m: n, or irlen when it is given and n > 2 irlen."""
    if not has_irlen or n <= 2 * irlen:
        return n
    return irlen


#: float64's machine epsilon, 2**-52 (numpy.finfo(float64).eps: lstsq's default cond)
comptime GUST_EPS = 2.220446049250313e-16
#: the most Jacobi sweeps over R (each sweep rotates every column pair once; a c x c R converges in well under 20)
comptime GUST_SWEEPS = 64


def _col_sq(q: _P64, rows: Int, c: Int, j: Int) -> Float64:
    """The sum of squares of column j of the rows x c matrix q over rows j .. rows - 1: chunk partial sums in
    parallel, added in chunk order (the words do not depend on the core count)."""
    var tasks = _tasks(rows)
    var part = List[Float64](length=tasks, fill=Float64(0))
    var pp = _at(part)

    def task(t: Int) {imm q, imm rows, imm c, imm j, imm pp}:
        var s = Float64(0)
        for r in range(max(j, t * GUST_CHUNK), min(rows, (t + 1) * GUST_CHUNK)):  # the chunk's rows, ascending
            var v = q[r * c + j]
            s = s + m64(v, v)
        pp[t] = s

    host_parallelize(task, tasks)
    var s = Float64(0)
    for t in range(tasks):  # driver-loop: the chunks' partial sums, in chunk order
        s = s + pp[t]
    _ = len(part)
    return s


def _reflect(v: _P64, vc: Int, j: Int, beta: Float64, rows: Int, dst: _P64, rs: Int, cs: Int, lo: Int, hi: Int):
    """dst's columns lo .. hi - 1 (element (r, k) at dst[r rs + k cs]) times the reflector I - beta u u^T of step j,
    u = column j of the rows x vc matrix v over rows j .. rows - 1: every column's dot as chunk partial sums in one
    parallel pass, added in chunk order, then every column's update in one parallel pass."""
    var width = hi - lo
    if width <= 0 or beta == Float64(0):
        return
    var tasks = _tasks(rows)
    var part = List[Float64](length=tasks * width, fill=Float64(0))
    var pp = _at(part)

    def dots(t: Int) {imm v, imm vc, imm j, imm rows, imm dst, imm rs, imm cs, imm lo, imm width, imm pp}:
        var r0 = max(j, t * GUST_CHUNK)
        var r1 = min(rows, (t + 1) * GUST_CHUNK)
        for k in range(width):  # driver-loop: the columns
            var s = Float64(0)
            for r in range(r0, r1):  # the chunk's rows, ascending
                s = s + m64(v[r * vc + j], dst[r * rs + (lo + k) * cs])
            pp[t * width + k] = s

    host_parallelize(dots, tasks)
    var coef = List[Float64](length=width, fill=Float64(0))
    for k in range(width):  # driver-loop: the columns
        var s = Float64(0)
        for t in range(tasks):  # driver-loop: the chunks' partial sums, in chunk order
            s = s + pp[t * width + k]
        coef[k] = m64(beta, s)
    var cp = _at(coef)

    def update(t: Int) {imm v, imm vc, imm j, imm rows, imm dst, imm rs, imm cs, imm lo, imm width, imm cp}:
        for r in range(max(j, t * GUST_CHUNK), min(rows, (t + 1) * GUST_CHUNK)):  # the chunk's rows
            var ur = v[r * vc + j]
            for k in range(width):  # driver-loop: the columns
                var at = r * rs + (lo + k) * cs
                dst[at] = dst[at] - m64(cp[k], ur)

    host_parallelize(update, tasks)
    _ = len(part)
    _ = len(coef)


def _pinv_into(mp: _P64, rows: Int, c: Int, pp: _P64):
    """P = pinv(M) (c x rows, row-major into pp, which holds c rows zeros) of the rows x c matrix M at mp
    (overwritten: R above its diagonal, the reflectors below), with lstsq's cutoff (the module note's RANK RULE)."""
    var kmax = min(rows, c)
    # M = Q R: Householder reflector j maps column j's rows j .. to alpha e_j; u = (x_j - alpha, x_{j+1}, ...) is kept
    # in place, with beta = 2 / (u^T u) = 1 / (nrm (nrm + |x_j|)) (alpha = -sign(x_j) nrm, sign(0) = +)
    var diag = List[Float64](length=max(kmax, 1), fill=Float64(0))
    var betas = List[Float64](length=max(kmax, 1), fill=Float64(0))
    for j in range(kmax):  # driver-loop: the reflectors (each reads the columns the earlier ones left)
        var nrm = sqrt64(_col_sq(mp, rows, c, j))
        if nrm == Float64(0):
            continue  # a zero column: the identity (beta 0), R's diagonal word 0
        var x0 = mp[j * c + j]
        var ax0 = x0 if x0 >= Float64(0) else -x0
        var alpha = -nrm if x0 >= Float64(0) else nrm
        mp[j * c + j] = x0 - alpha
        var beta = Float64(1) / m64(nrm, nrm + ax0)
        diag[j] = alpha
        betas[j] = beta
        _reflect(mp, c, j, beta, rows, mp, c, 1, j + 1, c)
    # R (kmax x c, upper trapezoid) into u; V = I (c x c); one-sided Jacobi: rotate column pairs of u (and V) until
    # every pair is orthogonal to GUST_EPS c of its norms (sweeps in the fixed pair order: the same words every run)
    var u = List[Float64](length=max(kmax * c, 1), fill=Float64(0))
    var vv = List[Float64](length=c * c, fill=Float64(0))
    for i in range(kmax):  # driver-loop: R's rows
        u[i * c + i] = diag[i]
        for k in range(i + 1, c):  # driver-loop: the row's words right of the diagonal
            u[i * c + k] = mp[i * c + k]
    for k in range(c):  # driver-loop: V's diagonal
        vv[k * c + k] = Float64(1)
    var tol = m64(Float64(c), GUST_EPS)
    for _ in range(GUST_SWEEPS):  # driver-loop: the sweeps (until no pair rotates)
        var rotated = False
        for p in range(c - 1):  # driver-loop: the pairs' first column
            for q in range(p + 1, c):  # driver-loop: the pairs' second column
                var al = Float64(0)
                var be = Float64(0)
                var ga = Float64(0)
                for i in range(kmax):  # driver-loop: R's rows, ascending
                    var up = u[i * c + p]
                    var uq = u[i * c + q]
                    al = al + m64(up, up)
                    be = be + m64(uq, uq)
                    ga = ga + m64(up, uq)
                var aga = ga if ga >= Float64(0) else -ga
                if aga == Float64(0) or not (aga > m64(tol, sqrt64(m64(al, be)))):
                    continue
                rotated = True
                var zeta = (be - al) / m64(Float64(2), ga)
                var azeta = zeta if zeta >= Float64(0) else -zeta
                var t = Float64(1) / (azeta + sqrt64(Float64(1) + m64(zeta, zeta)))
                if zeta < Float64(0):
                    t = -t
                var cs = Float64(1) / sqrt64(Float64(1) + m64(t, t))
                var sn = m64(cs, t)
                for i in range(kmax):  # driver-loop: R's rows
                    var up = u[i * c + p]
                    var uq = u[i * c + q]
                    u[i * c + p] = m64(cs, up) - m64(sn, uq)
                    u[i * c + q] = m64(sn, up) + m64(cs, uq)
                for i in range(c):  # driver-loop: V's rows
                    var vp = vv[i * c + p]
                    var vq = vv[i * c + q]
                    vv[i * c + p] = m64(cs, vp) - m64(sn, vq)
                    vv[i * c + q] = m64(sn, vp) + m64(cs, vq)
        if not rotated:
            break
    # the singular values (u's column norms), lstsq's cutoff, and pinv(R) = sum over kept l of V[:, l] u[:, l]^T / s_l^2
    # (c x kmax), written as the first kmax columns of P (P^T = Q [pinv(R)^T; 0] below)
    var sq = List[Float64](length=c, fill=Float64(0))
    var smax = Float64(0)
    for l in range(c):  # driver-loop: R's columns
        var s = Float64(0)
        for i in range(kmax):  # driver-loop: R's rows, ascending
            s = s + m64(u[i * c + l], u[i * c + l])
        sq[l] = s
        var sl = sqrt64(s)
        if sl > smax:
            smax = sl
    var cut = m64(GUST_EPS, smax)
    for l in range(c):  # driver-loop: R's columns
        if not (sqrt64(sq[l]) > cut):
            continue  # a singular value at most eps x the largest: zero (lstsq's default cond)
        var inv = Float64(1) / sq[l]
        for j in range(c):  # driver-loop: P's rows
            var f = m64(vv[j * c + l], inv)
            for i in range(kmax):  # driver-loop: R's rows
                pp[j * rows + i] = pp[j * rows + i] + m64(f, u[i * c + l])
    # P^T = Q X with X = P^T so far: the reflectors in reverse order (Q = H_0 H_1 ... H_{kmax-1}), each applied to the
    # c columns of P^T (element (r, j) of P^T at pp[j rows + r])
    for jj in range(kmax - 1, -1, -1):  # driver-loop: the reflectors, last first
        _reflect(mp, c, jj, betas[jj], rows, pp, 1, rows, 0, c)
    _ = len(diag)
    _ = len(betas)
    _ = len(u)
    _ = len(vv)
    _ = len(sq)


def gust_tables(b: List[Float64], a: List[Float64], n: Int, has_irlen: Bool, irlen: Int) raises -> GustTables:
    """The tables of the module note for the normalized, padded filter (b, a) (a[0] = 1, len(b) == len(a)) and
    lines of n samples (irlen, when given, already refused below 1 by the entry: signal/fn_entry.mojo
    `_filtfilt_gust`). Order 0 has no state: one-word zero tables, m = 0, so no sample is corrected (the passes alone
    give SciPy's (b0 / a0)**2 x; one word, because a program's table address is never 0: signal/sig_plan.mojo).
    The float32 tables the bodies read (`p32`, `w32`) are rounded once from the float64 ones in parallel chunks."""
    var t = GustTables()
    var o = len(a) - 1
    t.order = o
    if o < 1 or n < 1:
        t.p32 = List[Float32](length=1, fill=Float32(0))
        t.w32 = List[Float32](length=1, fill=Float32(0))
        return t^
    var m = gust_m(n, has_irlen, irlen)
    t.m = m
    var rows = m if m == n else 2 * m
    t.rows = rows
    var c = 2 * o
    # O's first column: lfilter(b, a, zeros(m), zi=e_0), the DF2T recurrence in float64 (sequential by nature)
    var obs0 = List[Float64](length=m, fill=Float64(0))
    var z = List[Float64](length=o, fill=Float64(0))
    z[0] = Float64(1)
    for s in range(m):  # the recurrence over the samples (sequential by nature)
        var yv = z[0]
        for k in range(o - 1):  # driver-loop: the states, ascending
            z[k] = z[k + 1] - m64(a[k + 1], yv)
        z[o - 1] = -m64(a[o], yv)
        obs0[s] = yv
    # S = lfilter(b, a, O reversed) column by column: column k's input is O[m - 1 - s, k] = obs0[m - 1 - s - k]
    var sm = List[Float64](length=m * o, fill=Float64(0))
    var sp = _at(sm)
    var op = _at(obs0)
    var bp = _at(b)
    var ap = _at(a)

    def column(k: Int) {imm sp, imm op, imm bp, imm ap, imm m, imm o}:
        var st = List[Float64](length=o, fill=Float64(0))
        for s in range(m):  # the recurrence over the column's samples (sequential by nature)
            var r = m - 1 - s - k
            var xv = op[r] if r >= 0 else Float64(0)
            var yv = m64(bp[0], xv) + st[0]
            for kk in range(o - 1):  # driver-loop: the states, ascending
                st[kk] = (m64(bp[kk + 1], xv) + st[kk + 1]) - m64(ap[kk + 1], yv)
            st[o - 1] = m64(bp[o], xv) - m64(ap[o], yv)
            sp[s * o + k] = yv

    host_parallelize(column, o)
    # M (rows x 2 order) and W (rows x 2 order), row-major; O[r, k] = obs0[r - k] (0 above the diagonal)
    var mm = List[Float64](length=rows * c, fill=Float64(0))
    t.w = List[Float64](length=rows * c, fill=Float64(0))
    var mp = _at(mm)
    var wp = _at(t.w)
    var whole = m == n

    def fill(tk: Int) {imm mp, imm wp, imm sp, imm op, imm m, imm o, imm c, imm whole}:
        for r in range(tk * GUST_CHUNK, min(m, (tk + 1) * GUST_CHUNK)):  # the chunk's rows of the blocks
            var lower = r if whole else m + r  # the row of the second block
            for k in range(o):  # driver-loop: the order's columns
                var obs_r = op[r - k] if r >= k else Float64(0)
                var obs_rev = op[m - 1 - r - k] if m - 1 - r >= k else Float64(0)
                var s_rev = sp[(m - 1 - r) * o + k]
                var s_r = sp[r * o + k]
                mp[r * c + k] = s_rev - obs_r
                mp[lower * c + o + k] = obs_rev - s_r
                wp[r * c + k] = s_rev
                wp[lower * c + o + k] = obs_rev

    host_parallelize(fill, _tasks(m))
    # P = pinv(M) (c x rows), lstsq's minimum-norm operator (the module note's RANK RULE)
    t.p = List[Float64](length=c * rows, fill=Float64(0))
    _pinv_into(mp, rows, c, _at(t.p))
    t.p32 = _round32(t.p)
    t.w32 = _round32(t.w)
    _ = len(obs0)
    _ = len(sm)
    _ = len(mm)
    _ = len(t.p)
    _ = len(b)
    _ = len(a)
    return t^
