# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Harmony's per-cell bodies (lane sc-stats-1, 2026-11-28), ONE spelling each: the device kernels
(x_cluster/harmony_kernels.mojo, one thread per cell) and the host column (x_cluster/host/host_ops.mojo, the same
body over `host_cells`) both call them, so CPU == GPU bit for bit by construction. A sum over the cells is a
part body over fixed chunks of cells and a fold body over the chunks (`hm_parts`; lane sc-leftovers-2).

Reference: Korsunsky et al. 2019 (Nature Methods 16, 1289); harmonypy 0.0.10 `harmony.py` (`Harmony.init_cluster`,
`cluster`, `update_R`, `compute_objective`, `moe_correct_ridge`).

Layouts (row-major float32 slots, int32 codes): Z, Zc n x d; R, dist, S n x K; codes n x C (each cell's level of
every covariate, as one global level index in [0, B)); pr, theta, lamb B; E, O K x B; A K x B1 x B1 and RHS, W
K x B1 x d with B1 = B + 1 (the intercept first). Every fold runs its index ascending; every product, quotient and
transcendental goes through the IDENTICAL seams (checks/numerics.mojo) and every word through `ftz`.

An update block is the positions [lo, hi) of the cell order s -> (a * s + c) mod n (`hm_cell`), an affine
permutation with a coprime to n drawn per round from the seed (x_cluster/harmony.mojo `_block_order`): the blocks
are known on both columns without a host pass over the cells.
"""
from checks.numerics import ftz, identical_div, identical_exp, identical_log, identical_mul, identical_pow, identical_sqrt
from x_cluster.bodies import FPtr, IPtr


@always_inline
def _m(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(ftz(a), ftz(b)))


@always_inline
def _q(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(ftz(a), ftz(b)))


@always_inline
def _a(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) + ftz(b))


@always_inline
def _s(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) - ftz(b))


@always_inline
def hm_cell(s: Int, a: Int, c0: Int, n: Int) -> Int:
    """The cell at position s of the round's order."""
    return (a * s + c0) % n


@always_inline
def hm_phi(codes: IPtr, i: Int, c: Int, u: Int) -> Bool:
    """Row u of Harmony's design for cell i: u = 0 the intercept (always 1), u = b + 1 level b's indicator."""
    if u == 0:
        return True
    for cc in range(c):
        if Int(codes[unsafe_offset=i * c + cc]) == u - 1:
            return True
    return False


@always_inline
def hm_phi_moe[REF: Bool](codes: IPtr, refc: IPtr, i: Int, c: Int, u: Int) -> Bool:
    """Row u of the ridge design (lane flowsom-1, Harmony's reference_values, R harmony's `phi_moe`): REF False is
    `hm_phi` (the existing callers' body, word for word); REF True zeroes the intercept of a reference cell
    (refc[i] != 0), and the codes are the design codes, a reference level mapped to -1 (`hm_reference_cell`), so a
    reference level's row is empty."""
    comptime if REF:
        if u == 0:
            return refc[unsafe_offset=i] == 0
    return hm_phi(codes, i, c, u)


@always_inline
def hm_reference_cell(codes: IPtr, reflev: IPtr, n: Int, c: Int, moe: IPtr, refc: IPtr, i: Int):
    """Cell i's ridge design (lane flowsom-1, reference_values): moe[i, cc] = its level of covariate cc, -1 for a
    reference level (R harmony drops those rows of phi_moe); refc[i] = 1 when any of its levels is a reference
    level (R: such a cell's intercept is zeroed, so it is not moved by the reference levels' terms)."""
    var any_ref = 0
    for cc in range(c):
        var b = Int(codes[unsafe_offset=i * c + cc])
        if reflev[unsafe_offset=b] != 0:
            moe[unsafe_offset=i * c + cc] = Int32(-1)
            any_ref = 1
        else:
            moe[unsafe_offset=i * c + cc] = Int32(b)
    refc[unsafe_offset=i] = Int32(any_ref)


@always_inline
def hm_codes_cell(raw: IPtr, off: IPtr, n: Int, c: Int, dst: IPtr, i: Int):
    """Cell i's c global level codes: dst[i, cc] = raw[cc, i] + off[cc] (the door hands each covariate's own codes,
    covariate by covariate)."""
    for cc in range(c):
        dst[unsafe_offset=i * c + cc] = Int32(Int(raw[unsafe_offset=cc * n + i]) + Int(off[unsafe_offset=cc]))


@always_inline
def hm_rownorm_row(src: FPtr, dst: FPtr, d: Int, i: Int):
    """dst row i = src row i / its L2 norm (the squares folded ascending); a zero row stays zero. In place is
    allowed (each word is read before it is written)."""
    var s = Float32(0)
    for f in range(d):
        var v = src[unsafe_offset=i * d + f]
        s = _a(s, _m(v, v))
    var nrm = ftz(identical_sqrt(s))
    if nrm > Float32(0):  # tested once per row, not per word (lane loop-audit-10)
        for f in range(d):
            dst[unsafe_offset=i * d + f] = _q(src[unsafe_offset=i * d + f], nrm)
    else:
        for f in range(d):
            dst[unsafe_offset=i * d + f] = Float32(0)


# ---------------------------------------------------------------- folds over the cells, split (lane sc-leftovers-2)
# Every sum over cells is two launches: a PART body, one thread per (chunk, output word) folding its chunk's cells
# ascending into a parts word, then a FOLD body, one thread per output word folding the chunks' words ascending
# (chunk 0 first). Chunk p holds the cells (positions) [p L, min(m, (p + 1) L)), L = ceil(m / P), P = `hm_parts(m,
# outs)`: a function of the sizes only, so the fold order is the same on every vendor and on the host column and
# never depends on thread scheduling. P = 1 (m <= HM_CHUNK_MIN, or outs >= HM_THREADS) is the one serial fold of
# before. P is the fewest chunks that give HM_THREADS part threads, never chunks under HM_CHUNK_MIN cells: the parts
# slot holds at most outs * P <= max(outs, HM_THREADS + outs) words (`hm_parts_words`), and the fold reads P words
# per output (cost reasoning: a GPU wants ~2^18 threads in flight; a chunk under 256 cells costs more in its parts
# word than its sum). BITS CHANGE against the serial fold when P > 1 (every column together).
comptime HM_CHUNK_MIN = 256
comptime HM_THREADS = 262144


@always_inline
def hm_parts(m: Int, outs: Int) -> Int:
    """The chunk count P of a fold of m cells into `outs` output words (see above)."""
    var by_cells = (m + HM_CHUNK_MIN - 1) // HM_CHUNK_MIN
    var o = outs if outs > 1 else 1
    var by_threads = (HM_THREADS + o - 1) // o
    var p = by_cells if by_cells < by_threads else by_threads
    return p if p > 1 else 1


@always_inline
def hm_chunk(m: Int, np: Int) -> Int:
    """The chunk length L = ceil(m / P)."""
    return (m + np - 1) // np


@always_inline
def hm_parts_words(n: Int, k: Int, d: Int, nb: Int) -> Int:
    """Words of the one parts slot the driver allocates: the largest outs * P (times 2 for E and O) over the folds
    below (an update block holds at most n cells, so its P is at most the whole fold's)."""
    var b1 = nb + 1
    var w = nb * hm_parts(n, nb)
    var w_eo = 2 * k * nb * hm_parts(n, k * nb)
    var w_a = k * b1 * b1 * hm_parts(n, k * b1 * b1)
    var w_r = k * b1 * d * hm_parts(n, k * b1 * d)
    if w_eo > w:
        w = w_eo
    if w_a > w:
        w = w_a
    if w_r > w:
        w = w_r
    return w if w > 1 else 1


@always_inline
def hm_fold(parts: FPtr, outs: Int, np: Int, u: Int) -> Float32:
    """Output word u's chunk words folded ascending, chunk 0 first (no added zero: P = 1 is the chunk's word)."""
    var s = parts[unsafe_offset=u]
    for p in range(1, np):
        s = _a(s, parts[unsafe_offset=p * outs + u])
    return s


@always_inline
def hm_count_part(codes: IPtr, n: Int, c: Int, nb: Int, np: Int, parts: FPtr, t: Int):
    """t = p * nb + b: parts[t] = the cells of chunk p at level b (over every covariate's column; the levels are
    disjoint). An exact integer below 2^24 (a chunk holds ceil(n / P) cells)."""
    var p = t // nb
    var b = t - p * nb
    var ln = hm_chunk(n, np)
    var lo = p * ln
    var hi = min(n, lo + ln)
    var cnt = 0
    for i in range(lo, hi):
        for cc in range(c):
            if Int(codes[unsafe_offset=i * c + cc]) == b:
                cnt += 1
    parts[unsafe_offset=t] = Float32(cnt)


@always_inline
def hm_count_fold(parts: FPtr, nb: Int, np: Int, dst: FPtr, b: Int):
    """dst[b] = the cells at level b: the chunks' exact counts summed as integers (the same word as one count)."""
    var cnt = 0
    for p in range(np):
        cnt += Int(parts[unsafe_offset=p * nb + b])
    dst[unsafe_offset=b] = Float32(cnt)


@always_inline
def hm_scale_row(dist: FPtr, k: Int, sigma: Float32, dst: FPtr, normalize: Bool, i: Int):
    """v_j = -dist_ij / sigma, minus the row's max (the first on a tie), exp; with `normalize` divided by the row
    sum (harmonypy init_cluster's R; without it update_R's `_scale_dist`)."""
    # v_j is divided once and parked in dst (each word is read before it is written, so dst may be dist); the
    # exp pass reads it back: the same words as dividing again (lane loop-audit-10: it divided twice per word)
    var mx = Float32(0)
    for j in range(k):
        var v = _q(Float32(0) - dist[unsafe_offset=i * k + j], sigma)
        dst[unsafe_offset=i * k + j] = v
        if j == 0 or v > mx:
            mx = v
    var tot = Float32(0)
    for j in range(k):
        var e = ftz(identical_exp(_s(dst[unsafe_offset=i * k + j], mx)))
        dst[unsafe_offset=i * k + j] = e
        tot = _a(tot, e)
    if normalize:
        for j in range(k):
            dst[unsafe_offset=i * k + j] = _q(dst[unsafe_offset=i * k + j], tot)


@always_inline
def hm_eo_part(
    r: FPtr, codes: IPtr, n: Int, k: Int, c: Int, nb: Int, a: Int, c0: Int, lo: Int, hi: Int, np: Int,
    parts: FPtr, t: Int,
):
    """t = p * (K B) + j * B + b, over the positions [lo, hi) of the order s -> (a s + c0) mod n (the whole fit: a
    = 1, c0 = 0, [0, n)): parts[2 t] = chunk p's sum of R[i, j], parts[2 t + 1] = its sum over the cells at level
    b; the chunk's positions ascending."""
    var outs = k * nb
    var p = t // outs
    var u = t - p * outs
    var j = u // nb
    var b = u - j * nb
    var ln = hm_chunk(hi - lo, np)
    var s0 = lo + p * ln
    var s1 = min(hi, s0 + ln)
    var rs = Float32(0)
    var ob = Float32(0)
    for s in range(s0, s1):
        var i = hm_cell(s, a, c0, n)
        var v = r[unsafe_offset=i * k + j]
        rs = _a(rs, v)
        for cc in range(c):
            if Int(codes[unsafe_offset=i * c + cc]) == b:
                ob = _a(ob, v)
    parts[unsafe_offset=2 * t] = rs
    parts[unsafe_offset=2 * t + 1] = ob


@always_inline
def _hm_eo_sums(parts: FPtr, outs: Int, np: Int, u: Int) -> Tuple[Float32, Float32]:
    """Output u's two chunk sums folded ascending, chunk 0 first."""
    var rs = parts[unsafe_offset=2 * u]
    var ob = parts[unsafe_offset=2 * u + 1]
    for p in range(1, np):
        rs = _a(rs, parts[unsafe_offset=2 * (p * outs + u)])
        ob = _a(ob, parts[unsafe_offset=2 * (p * outs + u) + 1])
    return (rs, ob)


@always_inline
def hm_eo_fold(parts: FPtr, pr: FPtr, k: Int, nb: Int, np: Int, e: FPtr, o: FPtr, u: Int):
    """u = j * B + b: E[j, b] = (sum_i R[i, j]) * pr[b], O[j, b] = sum over the cells at level b of R[i, j]."""
    var b = u - (u // nb) * nb
    var sums = _hm_eo_sums(parts, k * nb, np, u)
    e[unsafe_offset=u] = _m(sums[0], pr[unsafe_offset=b])
    o[unsafe_offset=u] = sums[1]


@always_inline
def hm_block_eo_fold(parts: FPtr, pr: FPtr, k: Int, nb: Int, np: Int, sign: Float32, e: FPtr, o: FPtr, u: Int):
    """update_R's E -= / += outer(sum of R over the block, pr) and O -= / += R_block Phi_block^T for u = j * B + b
    (`sign` -1 or +1), from the block's chunk sums (`hm_eo_part` over [lo, hi))."""
    var b = u - (u // nb) * nb
    var sums = _hm_eo_sums(parts, k * nb, np, u)
    e[unsafe_offset=u] = _a(e[unsafe_offset=u], _m(sign, _m(sums[0], pr[unsafe_offset=b])))
    o[unsafe_offset=u] = _a(o[unsafe_offset=u], _m(sign, sums[1]))


@always_inline
def hm_block_r_cell(
    sd: FPtr, e: FPtr, o: FPtr, codes: IPtr, theta: FPtr, n: Int, k: Int, c: Int, nb: Int, a: Int, c0: Int,
    lo: Int, r: FPtr, t: Int,
):
    """The block's cell at position lo + t: R[i, j] = S[i, j] * PRODUCT over its levels b of ((2 E[j, b] + 1) /
    (O[j, b] + E[j, b] + 1))^theta[b] (harmony.cpp:323-325 multiplies R by each factor's row; lane w16-rest: was a
    sum, the same for one covariate; bits change with two or more), then the row over its L1 norm (j ascending).
    The ratio is R harmony 1.x's (src/harmony.cpp:322; final-sc 2026-11-29: harmonypy 0.0.10's was here)."""
    var i = hm_cell(lo + t, a, c0, n)
    var tot = Float32(0)
    for j in range(k):
        var pen = Float32(1)
        for cc in range(c):
            var b = Int(codes[unsafe_offset=i * c + cc])
            var ev = e[unsafe_offset=j * nb + b]
            var ratio = _q(_a(_a(ev, ev), Float32(1)), _a(_a(o[unsafe_offset=j * nb + b], ev), Float32(1)))
            pen = _m(pen, ftz(identical_pow(ratio, theta[unsafe_offset=b])))
        var v = _m(sd[unsafe_offset=i * k + j], pen)
        r[unsafe_offset=i * k + j] = v
        tot = _a(tot, v)
    for j in range(k):
        r[unsafe_offset=i * k + j] = _q(r[unsafe_offset=i * k + j], tot)


@always_inline
def hm_objective_row(
    r: FPtr, dist: FPtr, e: FPtr, o: FPtr, codes: IPtr, theta: FPtr, k: Int, c: Int, nb: Int, sigma: Float32,
    dst: FPtr, i: Int,
):
    """Cell i's share of Harmony's objective: sum_j R dist + sigma sum_j R log R (0 log 0 = 0) + sigma sum_j R
    sum over its levels b of theta[b] log((O[j, b] + E[j, b] + 1) / (2 E[j, b] + 1)) (harmony
    src/harmony.cpp:158-170 `compute_objective`; final pass final-sc: harmonypy 0.0.10's log((O + 1) / (E + 1))
    was here). The driver folds the n shares (`sum_ff`) and scales by 2000 / n as the reference."""
    var km = Float32(0)
    var ent = Float32(0)
    var cross = Float32(0)
    for j in range(k):
        var v = r[unsafe_offset=i * k + j]
        km = _a(km, _m(v, dist[unsafe_offset=i * k + j]))
        if v > Float32(0):
            ent = _a(ent, _m(v, ftz(identical_log(v))))
        var w = Float32(0)
        for cc in range(c):
            var b = Int(codes[unsafe_offset=i * c + cc])
            var ev = e[unsafe_offset=j * nb + b]
            var lr = ftz(identical_log(_q(_a(_a(o[unsafe_offset=j * nb + b], ev), Float32(1)), _a(_a(ev, ev), Float32(1)))))
            w = _a(w, _m(theta[unsafe_offset=b], lr))
        cross = _a(cross, _m(v, w))
    dst[unsafe_offset=i] = _a(km, _m(sigma, _a(ent, cross)))


# The centroid fold R^T Zc of harmonypy 0.0.10 (`hm_centroid_part` / `_fold`, `ClusterOps.hm_centroids`) was
# removed by final pass final-sc (2026-11-29): Harmony's centroids are the ridge intercepts (`hm_solve_cell`).


@always_inline
def hm_ridge_a_part[REF: Bool = False](
    r: FPtr, codes: IPtr, refc: IPtr, n: Int, k: Int, c: Int, b1: Int, np: Int, parts: FPtr, t: Int
):
    """t = p * (K B1 B1) + (j * B1 + u) * B1 + v: parts[t] = sum over chunk p's cells (ascending) of R[i, j]
    phi_u(i) phi_v(i) (`hm_phi_moe[REF]`; REF False, the default, is the design without reference values and
    never reads refc)."""
    var outs = k * b1 * b1
    var p = t // outs
    var q = t - p * outs
    var j = q // (b1 * b1)
    var rem = q - j * b1 * b1
    var u = rem // b1
    var v = rem - u * b1
    var ln = hm_chunk(n, np)
    var lo = p * ln
    var hi = min(n, lo + ln)
    var s = Float32(0)
    for i in range(lo, hi):
        if hm_phi_moe[REF](codes, refc, i, c, u) and hm_phi_moe[REF](codes, refc, i, c, v):
            s = _a(s, r[unsafe_offset=i * k + j])
    parts[unsafe_offset=t] = s


@always_inline
def hm_ridge_a_fold(parts: FPtr, lamb: FPtr, k: Int, b1: Int, np: Int, am: FPtr, q: Int):
    """q = (j * B1 + u) * B1 + v: A_j[u, v] = sum_i R[i, j] phi_u(i) phi_v(i) (the chunks ascending), plus
    lamb[j * B + u - 1] on the diagonal past the intercept (harmony's `Phi_Rk Phi_moe^T + lambda_mat`, the
    intercept's 0 first). lamb is k x B (final pass final-sc): the fixed penalties repeated per cluster, or the
    estimated alpha E[j, b] (harmony src/utils.cpp:159-163 `find_lambda_cpp`)."""
    var j = q // (b1 * b1)
    var rem = q - j * b1 * b1
    var u = rem // b1
    var v = rem - u * b1
    var s = hm_fold(parts, k * b1 * b1, np, q)
    if u == v and u > 0:
        s = _a(s, lamb[unsafe_offset=j * (b1 - 1) + u - 1])
    am[unsafe_offset=q] = s


@always_inline
def hm_ridge_rhs_part[REF: Bool = False](
    r: FPtr, z: FPtr, codes: IPtr, refc: IPtr, n: Int, k: Int, d: Int, c: Int, b1: Int, np: Int, parts: FPtr, t: Int
):
    """t = p * (K B1 d) + (j * B1 + u) * d + f: parts[t] = sum over chunk p's cells (ascending) of R[i, j] phi_u(i)
    Z[i, f] (the uncorrected embedding; `hm_phi_moe[REF]` as `hm_ridge_a_part`)."""
    var outs = k * b1 * d
    var p = t // outs
    var q = t - p * outs
    var j = q // (b1 * d)
    var rem = q - j * b1 * d
    var u = rem // d
    var f = rem - u * d
    var ln = hm_chunk(n, np)
    var lo = p * ln
    var hi = min(n, lo + ln)
    var s = Float32(0)
    for i in range(lo, hi):
        if hm_phi_moe[REF](codes, refc, i, c, u):
            s = _a(s, _m(r[unsafe_offset=i * k + j], z[unsafe_offset=i * d + f]))
    parts[unsafe_offset=t] = s


@always_inline
def hm_ridge_rhs_fold(parts: FPtr, k: Int, d: Int, b1: Int, np: Int, rhs: FPtr, q: Int):
    """q = (j * B1 + u) * d + f: RHS_j[u, f] (the chunks ascending)."""
    rhs[unsafe_offset=q] = hm_fold(parts, k * b1 * d, np, q)


@always_inline
def hm_chol_block[o: MutOrigin, //](am: MutPointer[Float32, o], b1: Int, j: Int):
    """A_j <- its lower Cholesky factor in place (columns ascending, each sum ascending). A_j is positive definite
    (lamb > 0 past the intercept, the intercept's weight sum_i R[i, j] > 0); a pivot that rounds to zero or below
    is clamped to the smallest normal float so the solve stays finite."""
    var base = j * b1 * b1
    for col in range(b1):
        var s = am[unsafe_offset=base + col * b1 + col]
        for l in range(col):
            var x = am[unsafe_offset=base + col * b1 + l]
            s = _s(s, _m(x, x))
        if s <= Float32(0):
            s = Float32(1.1754944e-38)
        var piv = ftz(identical_sqrt(s))
        am[unsafe_offset=base + col * b1 + col] = piv
        for row in range(col + 1, b1):
            var t = am[unsafe_offset=base + row * b1 + col]
            for l in range(col):
                t = _s(t, _m(am[unsafe_offset=base + row * b1 + l], am[unsafe_offset=base + col * b1 + l]))
            am[unsafe_offset=base + row * b1 + col] = _q(t, piv)


@always_inline
def hm_solve_cell(am: FPtr, rhs: FPtr, b1: Int, d: Int, w: FPtr, y: FPtr, t: Int):
    """t = j * d + f: W_j[:, f] = A_j^-1 RHS_j[:, f] by the factor (forward, then back substitution), then
    Y[j, f] = W_j[0, f] (the cluster's centroid: harmony src/harmony.cpp:613 `Y.col(k) = W.row(0).t()`; the driver
    normalizes the rows) and W_j[0, f] = 0 (the intercept is kept out of the correction)."""
    var j = t // d
    var f = t - j * d
    var base = j * b1 * b1
    var wb = j * b1 * d
    for u in range(b1):
        var s = rhs[unsafe_offset=wb + u * d + f]
        for l in range(u):
            s = _s(s, _m(am[unsafe_offset=base + u * b1 + l], w[unsafe_offset=wb + l * d + f]))
        w[unsafe_offset=wb + u * d + f] = _q(s, am[unsafe_offset=base + u * b1 + u])
    var bu = b1 - 1
    while bu >= 0:
        var s = w[unsafe_offset=wb + bu * d + f]
        for l in range(bu + 1, b1):
            s = _s(s, _m(am[unsafe_offset=base + l * b1 + bu], w[unsafe_offset=wb + l * d + f]))
        w[unsafe_offset=wb + bu * d + f] = _q(s, am[unsafe_offset=base + bu * b1 + bu])
        bu -= 1
    y[unsafe_offset=j * d + f] = w[unsafe_offset=wb + f]
    w[unsafe_offset=wb + f] = Float32(0)


@always_inline
def hm_correct_cell(z: FPtr, r: FPtr, w: FPtr, codes: IPtr, k: Int, d: Int, c: Int, b1: Int, dst: FPtr, t: Int):
    """t = i * d + f: Z_corr[i, f] = Z[i, f] - sum over clusters j (ascending, one subtraction each, harmonypy's
    `Z_corr -= W^T Phi_Rk` per cluster) of R[i, j] * sum over the cell's levels b of W_j[b + 1, f]."""
    var i = t // d
    var f = t - i * d
    var v = z[unsafe_offset=t]
    for j in range(k):
        var s = Float32(0)
        for cc in range(c):
            var b = Int(codes[unsafe_offset=i * c + cc])
            s = _a(s, w[unsafe_offset=(j * b1 + b + 1) * d + f])
        v = _s(v, _m(r[unsafe_offset=i * k + j], s))
    dst[unsafe_offset=t] = v
