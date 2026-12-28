# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FLOAT64 SYMMETRIC TRIDIAGONAL EIGENSOLVER, one body over float64 WORDS (core/d64_words.mojo: the native double
on the host, NVIDIA and AMD, soft binary64 in an Apple kernel; the same IEEE word everywhere), for the host loop and
every GPU kernel (lane w530-t8, 2026-12-20; task T8 of the expose list).

WHO CALLS IT. scipy.signal.windows.dpss's tapers (signal/dpss.mojo, through signal/host/dpss_host.mojo and
signal/device/dpss_device.mojo; these statements were its own `dpss_sturm`, `dpss_eig_unit` and `dpss_vec_unit`,
moved here unchanged and read from arrays) and the public functions linalg.eigh_tridiagonal / eigvalsh_tridiagonal on
float64 input (decomposition/tridiag_fn_run.mojo). Float32 input of those functions takes the float32 body of the
decompositions' symmetric eigensolvers (x_decomp/eigh_tridiag_cells.mojo: the dense eigh's and the Lanczos T solve's
bisection and twisted vectors), which is the measured route of those fits; this file is the float64 precision of the
same operation (one body per precision, as the special functions keep one float32 and one float64 body). DPSS needs
float64: its concentration ratios decide `low_bias` and the adaptive weights (signal/dpss.mojo module note).

WHY TWO BODIES, AND WHERE THEY DIFFER (audit w530-t8a; AGENTS.md "No duplicates": the reason at both sites, the twin
is the comment above x_decomp/eigh_tridiag_cells.mojo's linalg.eigh_tridiagonal items). The eigenvalues are the same
method at two widths (Sturm-count bisection from the widened Gershgorin interval with dlaebz's pivot floor; the
selection, the power-of-two scale and the sign rule are the same words of rule). The eigenvectors differ: the float32
body's twisted factorization with its Jacobi fallback is the dense eigh's measured tridiagonal route (EXP:476 KEEP),
not replaced without a measurement; this body keeps the inverse iteration with dstein's clusters that DPSS ran before
the fold (SciPy's stebz + stein). The Apple GPU has no float64: there every word below is core/soft_f64.mojo's
correctly rounded integer arithmetic (core/d64_words.mojo), so the Apple column gives the host's words.

THE MATRIX. T is n x n with diagonal d[0 .. n-1] and off-diagonal e[0 .. n-2] (e[i] = T[i, i+1] = T[i+1, i]); every
array is float64 words. Nothing here allocates, launches or reads Python; each unit writes only its own words.

  EIGENVALUE (`t64_eig_unit`, one unit per index, independent): the j-th smallest eigenvalue by bisection on the Sturm
    count  q_0 = d_0 - x;  q_i = (d_i - x) - e_{i-1}^2 / q_{i-1}  (|q| < pivmin -> -pivmin, LAPACK dlaebz's rule;
    pivmin = safmin max(1, max e^2)), count = the number of negative q, from the Gershgorin interval widened by one
    ulp-scale step and pivmin, halved until the interval is at most 2 eps max(|lo|, |hi|) + pivmin wide or the
    midpoint equals an end (at most T64_BISECT_MAX halvings). Every decision compares float64 words: the same on every
    column. Bisection by the count is monotone in j (two indices follow one path until their counts part, then their
    intervals are disjoint), so the values come out ascending without a sort. n = 1: d_0 itself.
  EIGENVECTOR (`t64_inverse_iteration`): inverse iteration. T - lambda I is factored ONCE by the tridiagonal LU with
    partial pivoting (LAPACK dgttrf statement for statement; a pivot smaller than eps (|lambda| + max |e|) is replaced
    by that size with its sign, LAPACK dlagtf's perturbation), then T64_INVERSE_STEPS solves (dgtts2), each followed
    by the modified Gram-Schmidt against the cluster's earlier vectors (none outside a cluster) and the l2
    normalisation (the squares added ascending, one sqrt, one division per word). The first vector of a cluster starts
    from b_t = 1 + t / n (a ramp: an antisymmetric vector has a component in it, a constant start is orthogonal to
    one); a later member p starts from a fixed integer hash of (t, p) in [-1/2, 1/2), so the members of an exactly
    repeated eigenvalue start from independent directions (LAPACK dstein draws random starts; these are fixed).
  CLUSTERS (`t64_cluster_unit`, one unit per cluster): LAPACK dstein's rule. Consecutive selected eigenvalues closer
    than ortol = 1e-3 ||T||_1 form one cluster; its members are computed one after another by the cluster's first
    index (serial by nature: each member is orthogonalised against the earlier ones), each eigenvalue raised to at
    least the previous member's plus 10 eps |lambda| (dstein's pertol). Every other unit returns at once.
  SIGN (`t64_sign_col`): the entry of largest magnitude of each vector (the first one on a tie) is made positive,
    the rule of the float32 body's sign flip (x_decomp/pca_oracle.mojo `host_sign_flip`), so every column agrees.
  SCALE (`t64_exponent`, `t64_ldexp`): the public functions scale T by the power of two that brings max(|d|, |e|)
    into [1, 2) before solving and the eigenvalues back after (exact for normal words), so no step over- or underflows
    for any finite T; DPSS's T is already of moderate size and is solved as it is.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dsqrt, dlt, dle, dgt, dge, deq, dneg, dabs,
    dfrom_int, dmax,
)

comptime T64W = MutPointer[UInt64, MutAnyOrigin]

#: the halvings of one bisection at most (the interval of a float64 eigenvalue closes in about 60)
comptime T64_BISECT_MAX = 400
#: inverse-iteration solves per vector (module note)
comptime T64_INVERSE_STEPS = 3
#: the words of one vector's inverse-iteration workspace, per point: dd, du, dl, du2, pivot, vector
comptime T64_WS_PER_POINT = 6

comptime T64_EPS = UInt64(0x3CB0000000000000)  # 2^-52
comptime T64_SAFMIN = UInt64(0x0010000000000000)  # 2^-1022
comptime T64_ORTOL = UInt64(0x3F50624DD2F1A9FC)  # 1e-3 (LAPACK dstein's cluster width, times ||T||_1)
comptime T64_TEN = UInt64(0x4024000000000000)  # 10.0
comptime T64_HASH_SCALE = UInt64(0x3EB0000000000000)  # 2^-20


@always_inline
def t64_emax(e: T64W, n: Int) -> D64:
    """max |e_i| over the n - 1 off-diagonal words (0 for n = 1)."""
    var m = D64_ZERO
    for i in range(n - 1):  # the off-diagonal, ascending
        var a = dabs(e[unsafe_offset=i])
        if dgt(a, m):
            m = a
    return m


@always_inline
def t64_pivmin(emax: D64) -> D64:
    """LAPACK's pivmin: safmin max(1, max e^2)."""
    return dmul(T64_SAFMIN, dmax(D64_ONE, dmul(emax, emax)))


def t64_sturm(d: T64W, e: T64W, n: Int, x: D64, pivmin: D64) -> Int:
    """The number of eigenvalues below x (module note: the Sturm count; an eigenvalue equal to x counts, its pivot
    becomes -pivmin). Serial by nature: q_i reads q_{i-1}."""
    var count = 0
    var q = dsub(d[unsafe_offset=0], x)
    if dlt(dabs(q), pivmin):
        q = dneg(pivmin)
    if dlt(q, D64_ZERO):
        count += 1
    for i in range(1, n):  # the recurrence over the points (serial by nature)
        var ei = e[unsafe_offset=i - 1]
        q = dsub(dsub(d[unsafe_offset=i], x), ddiv(dmul(ei, ei), q))
        if dlt(dabs(q), pivmin):
            q = dneg(pivmin)
        if dlt(q, D64_ZERO):
            count += 1
    return count


def t64_eig_unit(d: T64W, e: T64W, n: Int, j: Int) -> D64:
    """The j-th smallest eigenvalue (j = 0 the smallest) by bisection (module note)."""
    if n == 1:
        return d[unsafe_offset=0]
    var pivmin = t64_pivmin(t64_emax(e, n))
    # Gershgorin: every eigenvalue lies in [min_t (d_t - |e_{t-1}| - |e_t|), max_t (d_t + |e_{t-1}| + |e_t|)]
    var lo = D64_ZERO
    var hi = D64_ZERO
    for t in range(n):  # the rows' discs, ascending
        var r = D64_ZERO
        if t > 0:
            r = dadd(r, dabs(e[unsafe_offset=t - 1]))
        if t + 1 < n:
            r = dadd(r, dabs(e[unsafe_offset=t]))
        var dt = d[unsafe_offset=t]
        var a = dsub(dt, r)
        var b = dadd(dt, r)
        if t == 0 or dlt(a, lo):
            lo = a
        if t == 0 or dgt(b, hi):
            hi = b
    # widen by one pivmin and one ulp-scale step so the ends are strict
    var pad = dadd(dmul(T64_EPS, dmax(dabs(lo), dabs(hi))), pivmin)
    lo = dsub(lo, pad)
    hi = dadd(hi, pad)
    for _ in range(T64_BISECT_MAX):  # the halvings (bounded; stops on the width test below)
        var width = dsub(hi, lo)
        var tol = dadd(dmul(dmul(D64_TWO, T64_EPS), dmax(dabs(lo), dabs(hi))), pivmin)
        if dle(width, tol):
            break
        var mid = dmul(dadd(lo, hi), D64_HALF)
        if deq(mid, lo) or deq(mid, hi):
            break
        if t64_sturm(d, e, n, mid, pivmin) > j:
            hi = mid
        else:
            lo = mid
    return dmul(dadd(lo, hi), D64_HALF)


@always_inline
def t64_hash_start(t: Int, p: Int) -> D64:
    """Member p's start word at point t (p >= 1): a fixed integer hash of (t, p) (a 64-bit multiply-xorshift mix,
    the same integer words on every column) to 20 bits, mapped to [-1/2, 1/2) exactly."""
    var h = UInt64(t) * UInt64(0x9E3779B97F4A7C15) + UInt64(p) * UInt64(0xBF58476D1CE4E5B9)
    h = h ^ (h >> 31)
    h = h * UInt64(0x94D049BB133111EB)
    h = h ^ (h >> 29)
    var k = Int(h >> 44)  # 20 bits
    return dsub(dmul(dfrom_int(k), T64_HASH_SCALE), D64_HALF)


def t64_inverse_iteration(d: T64W, e: T64W, n: Int, lam: D64, ws: T64W, dst: T64W, stride: Int, nprev: Int):
    """The unit eigenvector of T at the eigenvalue `lam` into dst[t stride] (t < n) by inverse iteration (module
    note), orthogonalised after each solve against the `nprev` earlier vectors of its cluster, which sit at dst - 1,
    dst - 2, ... (the neighbouring columns, the same stride). No sign rule. `ws` is this vector's T64_WS_PER_POINT x n
    words. nprev = 0 is the first (or only) vector of a cluster: the ramp start; nprev = p > 0 the hash start of
    member p."""
    if n == 1:
        dst[unsafe_offset=0] = D64_ONE
        return
    var dd = ws
    var du = ws.unsafe_offset(n)
    var dl = ws.unsafe_offset(2 * n)
    var du2 = ws.unsafe_offset(3 * n)
    var piv = ws.unsafe_offset(4 * n)
    var b = ws.unsafe_offset(5 * n)
    var emax = t64_emax(e, n)
    var tiny = dmul(T64_EPS, dadd(dabs(lam), emax))
    for t in range(n):  # the matrix T - lam I (dgttrf's d, du, dl)
        dd[unsafe_offset=t] = dsub(d[unsafe_offset=t], lam)
        du[unsafe_offset=t] = e[unsafe_offset=t] if t + 1 < n else D64_ZERO
        dl[unsafe_offset=t] = du[unsafe_offset=t]
        du2[unsafe_offset=t] = D64_ZERO
        piv[unsafe_offset=t] = D64_ZERO
    # dgttrf: the LU with partial pivoting (serial by nature: row i + 1 reads row i's elimination)
    for i in range(n - 1):  # the elimination over the rows
        if dge(dabs(dd[unsafe_offset=i]), dabs(dl[unsafe_offset=i])):
            if not deq(dd[unsafe_offset=i], D64_ZERO):
                var fact = ddiv(dl[unsafe_offset=i], dd[unsafe_offset=i])
                dl[unsafe_offset=i] = fact
                dd[unsafe_offset=i + 1] = dsub(dd[unsafe_offset=i + 1], dmul(fact, du[unsafe_offset=i]))
        else:
            var fact = ddiv(dd[unsafe_offset=i], dl[unsafe_offset=i])
            dd[unsafe_offset=i] = dl[unsafe_offset=i]
            dl[unsafe_offset=i] = fact
            var temp = du[unsafe_offset=i]
            du[unsafe_offset=i] = dd[unsafe_offset=i + 1]
            dd[unsafe_offset=i + 1] = dsub(temp, dmul(fact, dd[unsafe_offset=i + 1]))
            if i + 2 < n:
                du2[unsafe_offset=i] = du[unsafe_offset=i + 1]
                du[unsafe_offset=i + 1] = dneg(dmul(fact, du[unsafe_offset=i + 1]))
            piv[unsafe_offset=i] = D64_ONE
    for i in range(n):  # dlagtf's perturbation of a pivot smaller than `tiny`
        if dlt(dabs(dd[unsafe_offset=i]), tiny):
            dd[unsafe_offset=i] = dneg(tiny) if dlt(dd[unsafe_offset=i], D64_ZERO) else tiny
    if nprev == 0:
        var inv_n = ddiv(D64_ONE, dfrom_int(n))
        for t in range(n):  # the start b_t = 1 + t / n
            b[unsafe_offset=t] = dadd(D64_ONE, dmul(dfrom_int(t), inv_n))
    else:
        for t in range(n):  # member nprev's start (module note)
            b[unsafe_offset=t] = t64_hash_start(t, nprev)
    for _ in range(T64_INVERSE_STEPS):  # the inverse-iteration steps (fixed count)
        # dgtts2, forward: L
        for i in range(n - 1):  # the rows, ascending (serial by nature)
            if deq(piv[unsafe_offset=i], D64_ZERO):
                b[unsafe_offset=i + 1] = dsub(b[unsafe_offset=i + 1], dmul(dl[unsafe_offset=i], b[unsafe_offset=i]))
            else:
                var temp = b[unsafe_offset=i]
                b[unsafe_offset=i] = b[unsafe_offset=i + 1]
                b[unsafe_offset=i + 1] = dsub(temp, dmul(dl[unsafe_offset=i], b[unsafe_offset=i]))
        # back: U (diagonal dd, super du, second super du2)
        b[unsafe_offset=n - 1] = ddiv(b[unsafe_offset=n - 1], dd[unsafe_offset=n - 1])
        b[unsafe_offset=n - 2] = ddiv(dsub(b[unsafe_offset=n - 2], dmul(du[unsafe_offset=n - 2], b[unsafe_offset=n - 1])), dd[unsafe_offset=n - 2])
        var i = n - 3
        while i >= 0:  # the rows, descending (serial by nature)
            b[unsafe_offset=i] = ddiv(dsub(dsub(b[unsafe_offset=i], dmul(du[unsafe_offset=i], b[unsafe_offset=i + 1])), dmul(du2[unsafe_offset=i], b[unsafe_offset=i + 2])), dd[unsafe_offset=i])
            i -= 1
        for p in range(1, nprev + 1):  # modified Gram-Schmidt against the cluster's earlier vectors, nearest first
            var prev = dst.unsafe_offset(-p)  # (audit w530-t8a: the offset form every pointer here uses, signed)
            var dot = D64_ZERO
            for t in range(n):  # the dot, ascending
                dot = dadd(dot, dmul(prev[unsafe_offset=t * stride], b[unsafe_offset=t]))
            for t in range(n):  # b - dot prev
                b[unsafe_offset=t] = dsub(b[unsafe_offset=t], dmul(dot, prev[unsafe_offset=t * stride]))
        var ss = D64_ZERO
        for t in range(n):  # the squares, ascending
            ss = dadd(ss, dmul(b[unsafe_offset=t], b[unsafe_offset=t]))
        var nrm = dsqrt(ss)
        for t in range(n):  # the l2 normalisation
            b[unsafe_offset=t] = ddiv(b[unsafe_offset=t], nrm)
    for t in range(n):  # the vector's words
        dst[unsafe_offset=t * stride] = b[unsafe_offset=t]


def t64_onenorm(d: T64W, e: T64W, n: Int) -> D64:
    """||T||_1 = max_i |d_i| + |e_{i-1}| + |e_i| (the rows' sums, each ascending)."""
    var best = D64_ZERO
    for i in range(n):  # the rows
        var s = dabs(d[unsafe_offset=i])
        if i > 0:
            s = dadd(s, dabs(e[unsafe_offset=i - 1]))
        if i + 1 < n:
            s = dadd(s, dabs(e[unsafe_offset=i]))
        if dgt(s, best):
            best = s
    return best


@always_inline
def t64_is_head(lams: T64W, j: Int, ortol: D64) -> Bool:
    """Selected eigenvalue j opens a cluster: the first, or at least ortol above the previous one."""
    return j == 0 or not dlt(dsub(lams[unsafe_offset=j], lams[unsafe_offset=j - 1]), ortol)


def t64_cluster_unit(d: T64W, e: T64W, n: Int, lams: T64W, j: Int, count: Int, ortol: D64, ws: T64W, dst: T64W,
                     stride: Int):
    """Unit j of the vectors of the `count` selected eigenvalues `lams` (ascending): when j opens a cluster (module
    note), the vectors of every member of that cluster into the columns dst + m (stride `stride`), one after another;
    else nothing. `ws` is this unit's T64_WS_PER_POINT x n words."""
    if not t64_is_head(lams, j, ortol):
        return
    var xjm = D64_ZERO
    var m = j
    while m < count and (m == j or not t64_is_head(lams, m, ortol)):  # the cluster's members (serial by nature)
        var xj = lams[unsafe_offset=m]
        if m > j:
            var pertol = dmul(T64_TEN, dabs(dmul(T64_EPS, xj)))
            if dlt(dsub(xj, xjm), pertol):
                xj = dadd(xjm, pertol)
        t64_inverse_iteration(d, e, n, xj, ws, dst.unsafe_offset(m), stride, m - j)
        xjm = xj
        m += 1


def t64_sign_col(v: T64W, n: Int, stride: Int):
    """The sign rule (module note) on the vector at v[t stride]: negated when its first entry of largest magnitude
    is negative."""
    var biggest = D64_ZERO
    var first = -1
    for t in range(n):  # the entries, ascending (the first maximum is kept)
        var a = dabs(v[unsafe_offset=t * stride])
        if dgt(a, biggest):
            biggest = a
            first = t
    if first >= 0 and dlt(v[unsafe_offset=first * stride], D64_ZERO):
        for t in range(n):  # the negation
            v[unsafe_offset=t * stride] = dneg(v[unsafe_offset=t * stride])


def t64_tmax(d: T64W, e: T64W, n: Int) -> D64:
    """max(|d|, |e|) of T (+0 for a zero T)."""
    var m = D64_ZERO
    for i in range(n):  # the diagonal and off-diagonal, ascending
        var a = dabs(d[unsafe_offset=i])
        if dgt(a, m):
            m = a
        if i < n - 1:
            var b = dabs(e[unsafe_offset=i])
            if dgt(b, m):
                m = b
    return m


def t64_exponent(m: D64) -> Int:
    """k with m 2^k in [1, 2) for a positive finite word m (a subnormal one included); 0 for m == 0."""
    var ex = Int((m >> 52) & UInt64(0x7FF))
    if ex != 0:
        return 1023 - ex
    var mant = m & UInt64(0x000FFFFFFFFFFFFF)
    if mant == 0:
        return 0
    var bl = 0
    var x = mant
    while x != 0:  # the mantissa's bit length (at most 52 steps, once per problem)
        x = x >> 1
        bl += 1
    return 1075 - bl


@always_inline
def _pow2(k: Int) -> D64:
    """2^k for -1022 <= k <= 1023 (a normal word)."""
    return UInt64(k + 1023) << 52


def t64_ldexp(x: D64, k: Int) -> D64:
    """x 2^k as products by powers of two (each IEEE-exact while the result is normal; the same rounding on every
    column where it is not)."""
    var r = x
    var s = k
    while s > 960:  # at most two steps for a finite x
        r = dmul(r, _pow2(960))
        s -= 960
    while s < -960:
        r = dmul(r, _pow2(-960))
        s += 960
    if s == 0:
        return r
    return dmul(r, _pow2(s))
