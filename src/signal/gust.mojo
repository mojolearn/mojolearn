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
rounded once to float32 for the bodies): O, S, M, then P = pinv(M) by modified Gram-Schmidt with one
reorthogonalization pass (M = Q R; P = R^-1 Q^T), and W. The per-line work is signal/sig_body.mojo `gust_line`
(four DF2T passes of the lfilter body, the correction P delta accumulated in the sample order, y_fb + W ic), the
same words on every column. A column of M whose norm falls below 1e-12 of its norm before orthogonalization is
dependent on the earlier ones and gets a zero coefficient (lstsq's minimum-norm answer drops it too).

PARALLEL: S's columns are independent units (one host task each); the products over rows (the Gram-Schmidt dots,
updates and P) are split in fixed chunks of GUST_CHUNK rows across the host's cores, each dot's partial sums added
in chunk order, so the words do not depend on the core count. SERIAL BY NATURE: O's first column (a recurrence over
the samples) and the 2 order Gram-Schmidt steps (each reads the columns the earlier ones left). No module state.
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

    def __init__(out self):
        self.order = 0
        self.m = 0
        self.rows = 0
        self.p = List[Float64]()
        self.w = List[Float64]()


@always_inline
def _tasks(total: Int) -> Int:
    return max((total + GUST_CHUNK - 1) // GUST_CHUNK, 1)


@always_inline
def _at(values: List[Float64]) -> _P64:
    return _P64(unsafe_from_address=Int(values.unsafe_ptr()))


def gust_m(n: Int, has_irlen: Bool, irlen: Int) -> Int:
    """SciPy's m: n, or irlen when it is given and n > 2 irlen."""
    if not has_irlen or n <= 2 * irlen:
        return n
    return irlen


def _dot(q: _P64, rows: Int, c: Int, i: Int, j: Int) -> Float64:
    """Column i . column j of the rows x c matrix q: chunk partial sums in parallel, added in chunk order."""
    var tasks = _tasks(rows)
    var part = List[Float64](length=tasks, fill=Float64(0))
    var pp = _at(part)

    def task(t: Int) {imm q, imm rows, imm c, imm i, imm j, imm pp}:
        var s = Float64(0)
        for r in range(t * GUST_CHUNK, min(rows, (t + 1) * GUST_CHUNK)):  # the chunk's rows, ascending
            s = s + m64(q[r * c + i], q[r * c + j])
        pp[t] = s

    host_parallelize(task, tasks)
    var s = Float64(0)
    for t in range(tasks):  # driver-loop: the chunks' partial sums, in chunk order
        s = s + pp[t]
    _ = len(part)
    return s


def _axpy(q: _P64, rows: Int, c: Int, coef: Float64, i: Int, j: Int):
    """Column j -= coef column i (rows split across the host's cores)."""

    def task(t: Int) {imm q, imm rows, imm c, imm coef, imm i, imm j}:
        for r in range(t * GUST_CHUNK, min(rows, (t + 1) * GUST_CHUNK)):  # the chunk's rows
            q[r * c + j] = q[r * c + j] - m64(coef, q[r * c + i])

    host_parallelize(task, _tasks(rows))


def _scale(q: _P64, rows: Int, c: Int, f: Float64, j: Int):
    """Column j times f (rows split across the host's cores)."""

    def task(t: Int) {imm q, imm rows, imm c, imm f, imm j}:
        for r in range(t * GUST_CHUNK, min(rows, (t + 1) * GUST_CHUNK)):  # the chunk's rows
            q[r * c + j] = m64(q[r * c + j], f)

    host_parallelize(task, _tasks(rows))


def gust_tables(b: List[Float64], a: List[Float64], n: Int, has_irlen: Bool, irlen: Int) raises -> GustTables:
    """The tables of the module note for the normalized, padded filter (b, a) (a[0] = 1, len(b) == len(a)) and
    lines of n samples. Order 0 has no state: empty tables (the passes alone give SciPy's (b0 / a0)**2 x)."""
    var t = GustTables()
    var o = len(a) - 1
    t.order = o
    if o < 1 or n < 1:
        return t^
    if has_irlen and irlen < 1:
        raise Error("ValueError: irlen must be a positive integer, got " + String(irlen))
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
    # M = Q R by modified Gram-Schmidt with one reorthogonalization pass (sequential over the 2 order columns)
    var rr = List[Float64](length=c * c, fill=Float64(0))
    var dependent = List[Bool](length=c, fill=False)
    for j in range(c):  # driver-loop: the Gram-Schmidt steps (each reads the columns the earlier ones left)
        var before = sqrt64(_dot(mp, rows, c, j, j))
        for _ in range(2):  # driver-loop: the pass and its reorthogonalization
            for i in range(j):  # driver-loop: the earlier columns
                if dependent[i]:
                    continue
                var d = _dot(mp, rows, c, i, j)
                rr[i * c + j] = rr[i * c + j] + d
                _axpy(mp, rows, c, d, i, j)
        var nrm = sqrt64(_dot(mp, rows, c, j, j))
        if not (nrm > m64(Float64(1e-12), before)):
            dependent[j] = True
            _scale(mp, rows, c, Float64(0), j)
            continue
        rr[j * c + j] = nrm
        _scale(mp, rows, c, Float64(1) / nrm, j)
    # R^-1 (upper triangular, c x c: back substitution column by column; a dependent column's row and column 0)
    var ri = List[Float64](length=c * c, fill=Float64(0))
    for j in range(c - 1, -1, -1):  # driver-loop: R's columns, last first
        if dependent[j]:
            continue
        ri[j * c + j] = Float64(1) / rr[j * c + j]
        for i in range(j - 1, -1, -1):  # driver-loop: the rows above, upward
            if dependent[i]:
                continue
            var s = Float64(0)
            for l in range(i + 1, j + 1):  # driver-loop: the row's terms, ascending
                s = s + m64(rr[i * c + l], ri[l * c + j])
            ri[i * c + j] = -(s / rr[i * c + i])
    # P = R^-1 Q^T (2 order x rows): P[j, r] = sum over l >= j of R^-1[j, l] Q[r, l], ascending in l
    t.p = List[Float64](length=c * rows, fill=Float64(0))
    var pp = _at(t.p)
    var rip = _at(ri)

    def solve(tk: Int) {imm pp, imm rip, imm mp, imm rows, imm c}:
        for r in range(tk * GUST_CHUNK, min(rows, (tk + 1) * GUST_CHUNK)):  # the chunk's rows
            for j in range(c):  # driver-loop: P's rows
                var s = Float64(0)
                for l in range(j, c):  # driver-loop: R^-1's row j, ascending
                    s = s + m64(rip[j * c + l], mp[r * c + l])
                pp[j * rows + r] = s

    host_parallelize(solve, _tasks(rows))
    _ = len(obs0)
    _ = len(sm)
    _ = len(mm)
    _ = len(ri)
    _ = len(b)
    _ = len(a)
    return t^
