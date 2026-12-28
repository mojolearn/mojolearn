# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OBJECTIVE OF NEIGHBORHOOD COMPONENTS ANALYSIS AND ITS GRADIENT (lane w738, 2026-12-23): the cells both columns
run, and the host column's objective for x_linear/lbfgs.mojo `lbfgs`. The device's launches of the same cells are
cluster/nca_device.mojo.

Goldberger, Hinton, Roweis, Salakhutdinov, "Neighbourhood Components Analysis", NIPS 17 (2005); scikit-learn 1.9.1
sklearn/neighbors/_nca.py `_loss_grad_lbfgs`. With A the nc x d transformation, z_i = A x_i and
d_ij = |z_i - z_j|^2:

    p_ij = exp(-d_ij) / sum_{k != i} exp(-d_ik)          (0 for j = i)
    p_i  = sum_{j of i's class} p_ij
    maximise F = sum_i p_i                               (the L-BFGS minimises -F)

THE GRADIENT WITHOUT AN n x n MATRIX. scikit-learn forms W_ij = p_ij ([same class] - p_i), then
dF/dA = 2 Z' (W + W' - diag(column sums of W)) X. Each row of W sums to zero (sum_j p_ij [same] = p_i and
sum_j p_ij = 1), so row k of that middle matrix times Z is

    u_k = sum_j (W_kj + W_jk) (z_j - z_k),     and     dF/dA = 2 sum_k u_k x_k'.

W_kj and W_jk need only d_kj, the two rows' normalisers and p_k, p_j, so two passes of one unit a row (the pair of
kernels) give the gradient in n (2 nc + 3) words where the reference keeps several n x n matrices:

    pass 1, row i     m_i = min_j d_ij, r_i = 1 / sum_j exp(m_i - d_ij), p_i
    pass 2, row k     u_k, NCA_LANES components a unit

m_i is taken out of the exponent, so the nearest row's term is 1 and the sum never vanishes (scikit-learn's softmax
subtracts the row's largest value the same way).

THE ORDER (every column): a row's sums run over j ascending, one thread a row; the sums over the rows (F and each cell
of the gradient) are FOLD_BLOCK partials folded in block order (x_linear/tops.mojo). The squared distance is the one
distance body (neighbors/impl/distance/detail/distance_cells.mojo `sqeuclidean_rows`).

THE WORK WORDS (`w`, n (2 nc + 3) float32): z n x nc | m n | r n | p n | u n x nc.
No module state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows
from x_decomp.ops import FP, IP, fa, fd, fexp, fm, fmad, fs, ld, ldi, row_dot, st
from x_linear.team import Team
from x_linear.tops import FOLD_BLOCK, chain_fmad, fold_blocks, fold_fa, fold_parts

#: the components one unit of the second pass sums (their accumulators are its private words)
comptime NCA_LANES = 8
#: the L-BFGS (both columns) also stops after a small decrease: scikit-learn calls minimize(method='L-BFGS-B', tol=tol),
#: and SciPy sets both ftol and gtol from it (scipy/optimize/_minimize.py)
comptime NCA_DECREASE = True
comptime _F32_MAX = Float32(3.4028234663852886e38)


@always_inline
def nca_work(n: Int, nc: Int) -> Int:
    """The work words of one evaluation (module note)."""
    return n * (2 * nc + 3)


@always_inline
def nca_groups(nc: Int) -> Int:
    """The second pass's units per row."""
    return (nc + NCA_LANES - 1) // NCA_LANES


@always_inline
def nca_map_cell(x: FP, th: FP, toff: Int, d: Int, nc: Int, u: Int, w: FP):
    """z word u = i nc + c: A's row c times x's row i."""
    var i = u // nc
    st(w, u, row_dot(x, i, d, th, toff + (u - i * nc) * d))


@always_inline
def nca_row_cell(w: FP, labels: IP, n: Int, nc: Int, i: Int):
    """Pass 1 of row i: m_i, r_i and p_i."""
    var least = _F32_MAX
    for j in range(n):
        if j != i:
            var v = sqeuclidean_rows(w, i * nc, w, j * nc, nc)
            if v < least:
                least = v
    var mine = ldi(labels, i)
    var total = Float32(0)
    var same = Float32(0)
    for j in range(n):
        if j != i:
            var e = fexp(fs(least, sqeuclidean_rows(w, i * nc, w, j * nc, nc)))
            total = fa(total, e)
            if ldi(labels, j) == mine:
                same = fa(same, e)
    var at = n * nc
    st(w, at + i, least)
    st(w, at + n + i, fd(Float32(1), total))
    st(w, at + 2 * n + i, fd(same, total))


@always_inline
def nca_pull_cell(w: FP, labels: IP, n: Int, nc: Int, unit: Int):
    """Pass 2, unit k groups + g: u_k's components g NCA_LANES .. (module note)."""
    var groups = nca_groups(nc)
    var k = unit // groups
    var first = (unit - k * groups) * NCA_LANES
    var count = min(NCA_LANES, nc - first)
    var at = n * nc
    var mk = ld(w, at + k)
    var rk = ld(w, at + n + k)
    var pk = ld(w, at + 2 * n + k)
    var mine = ldi(labels, k)
    # row k's own components read once, and every lane a compile-time index: the two arrays are then the thread's
    # registers (audit w761: a run-time lane index keeps an array in its memory frame, read and written every row j)
    var acc = Array[Float32, NCA_LANES](fill=Float32(0))
    var own = Array[Float32, NCA_LANES](fill=Float32(0))
    comptime for a in range(NCA_LANES):
        if a < count:
            own[a] = ld(w, k * nc + first + a)
    for j in range(n):
        if j == k:
            continue
        var v = sqeuclidean_rows(w, k * nc, w, j * nc, nc)
        var hit = Float32(1) if ldi(labels, j) == mine else Float32(0)
        var from_k = fm(fm(fexp(fs(mk, v)), rk), fs(hit, pk))
        var from_j = fm(fm(fexp(fs(ld(w, at + j), v)), ld(w, at + n + j)), fs(hit, ld(w, at + 2 * n + j)))
        var pull = fa(from_k, from_j)
        var zj = j * nc + first
        comptime for a in range(NCA_LANES):
            if a < count:
                acc[a] = fmad(pull, fs(ld(w, zj + a), own[a]), acc[a])
    var dst = at + 3 * n + k * nc + first
    comptime for a in range(NCA_LANES):
        if a < count:
            st(w, dst + a, acc[a])


@always_inline
def nca_part_cell(x: FP, w: FP, n: Int, d: Int, nc: Int, o: Int, block: Int) -> Float32:
    """One block's partial of gradient cell o = a d + b (sum_k u_k[a] x_k[b]), or of F (o = nc d)."""
    var lo = block * FOLD_BLOCK
    var count = min(FOLD_BLOCK, n - lo)
    var at = n * nc
    if o == nc * d:
        return fold_fa(w, at + 2 * n + lo, 1, count)
    var a = o // d
    return chain_fmad(w, at + 3 * n + lo * nc + a, nc, x, lo * d + (o - a * d), d, count)


@always_inline
def nca_fold_cell(parts: FP, blocks: Int, cells: Int, o: Int, g: FP, goff: Int, f: FP, foff: Int):
    """Cell o's blocks folded: the gradient of -F, or -F."""
    var v = fold_parts(parts, o * blocks, blocks)
    if o < cells:
        st(g, goff + o, fm(Float32(-2), v))
    else:
        st(f, foff, -v)


def nca_objective_host(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, th: FP, toff: Int, g: FP, goff: Int,
                       sc: FP) -> Float32:
    """-F and its gradient on the host's cores (x_linear/lbfgs.mojo `Objective`): ip = [nc, the n class codes]; sc the
    work words, then (nc d + 1) x blocks partials, then f."""
    _ = y
    _ = fp
    _ = t
    var nc = ldi(ip, 0)
    var labels = ip.unsafe_offset(1)
    var groups = nca_groups(nc)
    var cells = nc * d
    var blocks = fold_blocks(n)
    var parts = sc.unsafe_offset(nca_work(n, nc))
    var tasks = max(host_predict_task_count_work(n, n * d * nc), 1)
    var chunk = host_predict_chunk(n, tasks)

    def _map(c: Int) {imm x, imm th, imm toff, imm d, imm nc, imm n, imm chunk, imm sc}:
        for u in range(c * chunk * nc, min((c + 1) * chunk, n) * nc):  # native data loop (this task's rows)
            nca_map_cell(x, th, toff, d, nc, u, sc)

    host_parallelize(_map, tasks)

    def _row(i: Int) {imm sc, imm labels, imm n, imm nc}:
        nca_row_cell(sc, labels, n, nc, i)

    host_parallelize(_row, n, 40 * n * n * nc)

    def _pull(u: Int) {imm sc, imm labels, imm n, imm nc}:
        nca_pull_cell(sc, labels, n, nc, u)

    host_parallelize(_pull, n * groups, 40 * n * n * nc)

    def _part(u: Int) {imm x, imm sc, imm parts, imm n, imm d, imm nc, imm blocks}:
        var o = u // blocks
        st(parts, u, nca_part_cell(x, sc, n, d, nc, o, u - o * blocks))

    host_parallelize(_part, (cells + 1) * blocks, (cells + 1) * n)
    var f = parts.unsafe_offset((cells + 1) * blocks)
    for o in range(cells + 1):  # native data loop (the parameters' folds: a handful of blocks each)
        nca_fold_cell(parts, blocks, cells, o, g, goff, f, 0)
    return ld(f, 0)


@always_inline
def nca_host_scratch(n: Int, d: Int, nc: Int) -> Int:
    """The words `nca_objective_host` takes at `sc`."""
    return nca_work(n, nc) + (nc * d + 1) * fold_blocks(n) + 1
