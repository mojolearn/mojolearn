# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IVF-PQ on the host: `x_ann/ivf_pq_device.mojo`'s launches as loops over
the SAME cell functions (`x_ann/ivf_pq_core.mojo`), in the same launch order.
The coarse quantizer is the same Lloyd cells over whole rows."""

from std.sys.compile import is_defined

from cluster.host.kmeans_oracle import host_kmeans_fit
from cluster.impl.kmeans_params import INIT_KMEANS_PLUS_PLUS, METRIC_L2_EXPANDED
from ivf.host.ivf_host import host_ivf_build
from ivf.impl.neighbors.ivf_flat.ivf_flat_index import ivf_explicit_train_rows, ivf_explicit_train_stride
from x_ann.refine_core import REFINE_INNER_PRODUCT, refine_cell
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add
from x_ann.host.ann_host_cells import ann_span, ann_task_count, ann_tasks, ftz_v, mul_add_v
from x_ann.ivf_rabitq_core import rq_encode_row, rq_pow2, rq_rotate, rq_scale
from x_ann.ivf_sq_core import sq_encode_cell, sq_range_cell
from x_ann.switches import IDN_PQ_DEVICE_CODEBOOKS, IDN_PQ_TRAINSET_STRIDED, IDN_PQ_TRAIN_ROWS_PER_CODE
from x_ann.ivf_pq_core import PQK_CODES_MAX, PQK_LEN_MAX, PQK_ROWS
from x_ann.ivf_pq_core import (
    F32P, I32P, IvfPqIndex, pq_assign_cell, pq_coarse_dist, pq_inf, pq_insert, pq_labels_from_lists,
    pq_len_of, pq_lut_entry, pq_residual_cell, pq_validate,
)

comptime X_ANN_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def fp(mut l: List[Float32]) -> F32P:
    return l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def ip(mut l: List[Int32]) -> I32P:
    return l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _coarse_host(
    x: List[Float32], n: Int, dim: Int, n_lists: Int, kmeans_n_iters: Int, seed: Int,
    mut centers: List[Float32], mut offsets: List[Int32], mut list_indices: List[Int32],
    mut labels: List[Int32], train_rows_per_list: Int = 0,
) raises:
    """`ivf/host/ivf_host.mojo::host_ivf_build`, the host twin of the device
    driver's IVF-Flat coarse build (`train_rows_per_list`: release-0845)."""
    var flat = host_ivf_build(
        x, n, dim, n_lists, kmeans_n_iters, METRIC_L2_EXPANDED, UInt64(seed), train_rows_per_list
    )
    centers = flat.centers.copy()
    offsets = flat.offsets.copy()
    list_indices = List[Int32](capacity=n)
    for s in range(n):
        list_indices.append(Int32(Int(flat.list_indices[s])))
    labels = pq_labels_from_lists(offsets, list_indices, n_lists, n)


def _codebooks_host(
    r: List[Float32], n: Int, rot_dim: Int, pq_dim: Int, pq_len: Int, n_codes: Int, pq_iters: Int, seed: Int,
) raises -> List[Float32]:
    """`host_kmeans_fit` per subspace, the twin of the device `kmeans_fit`."""
    var codebooks = List[Float32](capacity=pq_dim * n_codes * pq_len)
    for j in range(pq_dim):
        var sub = List[Float32](capacity=n * pq_len)
        for i in range(n):
            for t in range(pq_len):
                sub.append(r[i * rot_dim + j * pq_len + t])
        var cb = List[Float32](length=n_codes * pq_len, fill=Float32(0.0))
        var lab = List[UInt32](length=n, fill=UInt32(0))
        _ = host_kmeans_fit(
            sub, n, pq_len, n_codes, cb, lab, List[Float32](), 0, pq_iters, Float64(1e-4), UInt64(seed), 1,
            INIT_KMEANS_PLUS_PLUS, METRIC_L2_EXPANDED, Float64(2.0),
        )
        for e in range(n_codes * pq_len):
            codebooks.append(cb[e])
    return codebooks^


def _pqk_seed_row(seed: Int, j: Int, c: Int, n: Int, n_train: Int, n_codes: Int) -> Int:
    """`pqk_init_kernel`'s seed row for code c of subspace j (the device takes
    the seed as an Int32 argument and widens it, so the same here)."""
    var stride = n_train // n_codes
    if stride < 1:
        stride = 1
    var h = UInt64(Int(Int32(seed))) ^ (UInt64(j + 1) * UInt64(0x9E3779B97F4A7C15))
    h = (h ^ (h >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> 27)) * UInt64(0x94D049BB133111EB)
    h = h ^ (h >> 31)
    var s = c * stride + Int(h % UInt64(stride))
    if s >= n_train:
        s = n_train - 1
    return (s * n) // n_train


def _codebooks_host_batched(
    mut r: List[Float32], n: Int, n_train: Int, rot_dim: Int, pq_dim: Int, pq_len: Int, n_codes: Int,
    pq_iters: Int, seed: Int,
) raises -> List[Float32]:
    """lane fg-ivf A1 (`IDN_PQ_DEVICE_CODEBOOKS`): the host twin of
    `x_ann/pq_kmeans_device.mojo::pq_codebooks_device` under `PQK_PINNED`.
    Seeds: `pqk_init_kernel`'s rows, ftz'd. Then pq_iters times: the labels
    by `_assign_host` (`pqk_assign_kernel`'s chain: ftz(r), ftz(cb), the fused
    flushed square sum over u ascending, codes ascending with the strict `<`);
    per subspace and 256-row block (`PQK_ROWS`) the per-code partial sums
    over the block's rows in row order starting from 0 (`pqk_partial_kernel`,
    each add flushed), the partials of every block added in block order to a
    0 start (`pqk_update_kernel`, flushed), and the centroid
    `identical_div(sum, count)`; a code with no rows keeps its centroid. The
    sample row s is dataset row (s n) // n_train, as on the device."""
    var per = n_codes * pq_len
    var cb = List[Float32](length=pq_dim * per, fill=Float32(0.0))
    for j in range(pq_dim):
        for c in range(n_codes):
            var row = _pqk_seed_row(seed, j, c, n, n_train, n_codes)
            for u in range(pq_len):
                cb[(j * n_codes + c) * pq_len + u] = ftz(r[row * rot_dim + j * pq_len + u])
    # the sample rows, contiguous (every row when n_train == n: no copy)
    var rs = List[Float32]()
    if n_train < n:
        rs = List[Float32](length=n_train * rot_dim, fill=Float32(0.0))
        for s in range(n_train):
            var row = (s * n) // n_train
            for e in range(rot_dim):
                rs[s * rot_dim + e] = r[row * rot_dim + e]
    var rsp: F32P
    if n_train < n:
        rsp = fp(rs)
    else:
        rsp = fp(r)
    var labels = List[Int32](length=n_train * pq_dim, fill=Int32(0))
    var lp = ip(labels)
    var cbp = fp(cb)
    var nb = (n_train + PQK_ROWS - 1) // PQK_ROWS
    var sub_tasks = ann_task_count(pq_dim, n_train * pq_len)
    for _ in range(pq_iters):
        _assign_host(rsp, cbp, n_train, pq_dim, rot_dim, pq_len, n_codes, lp)

        def fold_subspaces(t: Int) {imm}:
            var span = ann_span(t, sub_tasks, pq_dim)
            var tot = List[Float32](length=per, fill=Float32(0.0))
            var part = List[Float32](length=per, fill=Float32(0.0))
            var cnt = List[Int](length=n_codes, fill=0)
            var pc = List[Int](length=n_codes, fill=0)
            for j in range(span[0], span[1]):
                for e in range(per):
                    tot[e] = Float32(0.0)
                for c in range(n_codes):
                    cnt[c] = 0
                for b in range(nb):
                    for e in range(per):
                        part[e] = Float32(0.0)
                    for c in range(n_codes):
                        pc[c] = 0
                    var s0 = b * PQK_ROWS
                    var s1 = min(s0 + PQK_ROWS, n_train)
                    for s in range(s0, s1):
                        var code = Int(lp.unsafe_load(s * pq_dim + j))
                        var off = s * rot_dim + j * pq_len
                        for u in range(pq_len):
                            part[code * pq_len + u] = ftz(part[code * pq_len + u] + ftz(rsp.unsafe_load(off + u)))
                        pc[code] += 1
                    for c in range(n_codes):
                        cnt[c] += pc[c]
                        for u in range(pq_len):
                            tot[c * pq_len + u] = ftz(tot[c * pq_len + u] + part[c * pq_len + u])
                for c in range(n_codes):
                    if cnt[c] > 0:
                        var fc = Float32(cnt[c])
                        for u in range(pq_len):
                            cbp.unsafe_store((j * n_codes + c) * pq_len + u, identical_div(tot[c * pq_len + u], fc))
            _ = tot^
            _ = part^
            _ = cnt^
            _ = pc^

        ann_tasks(fold_subspaces, sub_tasks)
    _ = labels^
    _ = rs^
    return cb^


#: Codes scored per vector step of the PQ encoding (x86-64-v3 is 8 lanes).
comptime PQ_ASSIGN_W = 8


def _assign_host(r: F32P, cb: F32P, n: Int, pq_dim: Int, rot_dim: Int, pq_len: Int, n_codes: Int, codes: I32P):
    """`pq_assign_cell` for every (row, subspace), on the caller's arrays.
    Each code's subspace distance is `pq_subdist`'s chain (t ascending,
    `ftz(ftz(a) - ftz(b))`, one fused step, flushed) computed in a vector
    lane beside seven other codes of the same subspace (the codebook read
    transposed, code innermost), then the cell's argmin over the codes
    ascending with the strict `<` (the lower code on a tie). A lane is one
    code's scalar chain, so every distance and every code is the cell's."""
    comptime W = PQ_ASSIGN_W
    if n_codes % W != 0:
        var tasks1 = ann_task_count(n, pq_dim * n_codes * pq_len)

        def scalar_rows(c: Int) {imm}:
            var span = ann_span(c, tasks1, n)
            for e in range(span[0] * pq_dim, span[1] * pq_dim):
                pq_assign_cell(e, r, cb, pq_dim, rot_dim, pq_len, n_codes, codes)

        ann_tasks(scalar_rows, tasks1)
        return
    # cbt[(j * pq_len + t) * n_codes + code] = ftz(cb[(j * n_codes + code) * pq_len + t])
    var cbt = List[Float32](length=pq_dim * pq_len * n_codes, fill=Float32(0.0))
    for j in range(pq_dim):
        for code in range(n_codes):
            for t in range(pq_len):
                cbt[(j * pq_len + t) * n_codes + code] = ftz(cb.unsafe_load((j * n_codes + code) * pq_len + t))
    var tp = fp(cbt)
    var tasks = ann_task_count(n, pq_dim * n_codes * pq_len)

    def rows(c: Int) {imm}:
        var span = ann_span(c, tasks, n)
        var dist = List[Float32](length=n_codes, fill=Float32(0.0))
        var dp = fp(dist)
        for i in range(span[0], span[1]):
            for j in range(pq_dim):
                var a_off = i * rot_dim + j * pq_len
                var blk = 0
                while blk < n_codes:
                    var acc = SIMD[DType.float32, W](0.0)
                    for t in range(pq_len):
                        var a = SIMD[DType.float32, W](ftz(r.unsafe_load(a_off + t)))
                        var b = tp.unsafe_load[width=W]((j * pq_len + t) * n_codes + blk)
                        var diff = ftz_v[W](a - b)
                        acc = ftz_v[W](mul_add_v[W](diff, diff, acc))
                    dp.unsafe_store(blk, acc)
                    blk += W
                var best = 0
                var bd = dp.unsafe_load(0)
                for code in range(1, n_codes):
                    var d = dp.unsafe_load(code)
                    if d < bd:
                        bd = d
                        best = code
                codes.unsafe_store(i * pq_dim + j, Int32(best))
        _ = dist^

    ann_tasks(rows, tasks)
    _ = cbt^


def ivf_pq_build_host(
    x_in: List[Float32], n: Int, dim: Int, n_lists: Int, kmeans_n_iters: Int, seed: Int,
    pq_dim: Int, pq_bits: Int, pq_iters: Int,
) raises -> IvfPqIndex:
    pq_validate(n, dim, n_lists, pq_dim, pq_bits, pq_iters)
    var pq_len = pq_len_of(dim, pq_dim)
    var rot_dim = pq_len * pq_dim
    var n_codes = 1 << pq_bits
    var x = x_in.copy()
    var centers = List[Float32]()
    var offsets = List[Int32]()
    var list_indices = List[Int32]()
    var labels = List[Int32]()
    _coarse_host(x, n, dim, n_lists, kmeans_n_iters, seed, centers, offsets, list_indices, labels)
    var r = List[Float32](length=n * rot_dim, fill=Float32(0.0))
    var xp = fp(x)
    var cp = fp(centers)
    var lp = ip(labels)
    var rp = fp(r)
    var row_tasks = ann_task_count(n, 4 * rot_dim)

    def residual_rows(c: Int) {imm}:
        var span = ann_span(c, row_tasks, n)
        for e in range(span[0] * rot_dim, span[1] * rot_dim):
            pq_residual_cell(e, xp, cp, lp, dim, rot_dim, rp)

    ann_tasks(residual_rows, row_tasks)
    var dev_cb = False
    comptime if IDN_PQ_DEVICE_CODEBOOKS:
        # lane fg-ivf A1: the twin of the device's batched loop, same gate and
        # limits (every row trains outside FAST, so n_train = n)
        dev_cb = pq_len <= PQK_LEN_MAX and n_codes <= PQK_CODES_MAX
    var cb: List[Float32]
    if dev_cb:
        # lane hdb-ivf D8(a), IDN_PQ_TRAINSET_STRIDED: the device's n_train
        var n_train = n
        comptime if IDN_PQ_TRAINSET_STRIDED:
            if n > IDN_PQ_TRAIN_ROWS_PER_CODE * n_codes:
                n_train = IDN_PQ_TRAIN_ROWS_PER_CODE * n_codes
        cb = _codebooks_host_batched(r, n, n_train, rot_dim, pq_dim, pq_len, n_codes, pq_iters, seed)
    else:
        cb = _codebooks_host(r, n, rot_dim, pq_dim, pq_len, n_codes, pq_iters, seed)
    var codes = List[Int32](length=n * pq_dim, fill=Int32(0))
    _assign_host(rp, fp(cb), n, pq_dim, rot_dim, pq_len, n_codes, ip(codes))
    comptime if X_ANN_HOST_SABOTAGE:
        codes[0] = Int32((Int(codes[0]) + 1) % n_codes)
    _ = x^
    _ = r^
    _ = labels^
    return IvfPqIndex(n_lists, dim, n, pq_dim, pq_len, n_codes, centers^, offsets^, list_indices^, cb^, codes^)


def _probe_walk(coarse: F32P, n_lists: Int, n_probes: Int, probes: I32P) -> Int:
    """`pq_next_probe`'s walk over the query's coarse distances, computed
    once (`pq_coarse_dist`, the same cells) instead of once per probe: the
    same comparisons on the same values, so the same lists in the same
    order. Returns how many lists it found."""
    var prev_d = Float32(0.0)
    var prev_l = -1
    var count = 0
    for _ in range(n_probes):
        var best_d = Float32(0.0)
        var best_l = -1
        for l in range(n_lists):
            var d = coarse.unsafe_load(l)
            var after = prev_l < 0 or d > prev_d or (d == prev_d and l > prev_l)
            if after and (best_l < 0 or d < best_d or (d == best_d and l < best_l)):
                best_l = l
                best_d = d
        if best_l < 0:
            break
        probes.unsafe_store(count, Int32(best_l))
        count += 1
        prev_l = best_l
        prev_d = best_d
    return count


#: Lists whose coarse distances run side by side.
comptime COARSE_W = 8


def _centers_t(centers: F32P, n_lists: Int, dim: Int) -> List[Float32]:
    """ftz(centers) column-major, `ct[c * nl_pad + l]`, lists padded to a
    multiple of COARSE_W (the padded lanes are computed and never read)."""
    var nl_pad = ((n_lists + COARSE_W - 1) // COARSE_W) * COARSE_W
    var ct = List[Float32](length=dim * nl_pad, fill=Float32(0.0))
    for l in range(n_lists):
        for c in range(dim):
            ct[c * nl_pad + l] = ftz(centers.unsafe_load(l * dim + c))
    return ct^


def _query_probes(
    queries: F32P, q_off: Int, ct: F32P, n_lists: Int, dim: Int, n_probes: Int, coarse: F32P,
    probes: I32P, pd: F32P,
) -> Int:
    """The query's probe lists, in `pq_next_probe`'s order. Each coarse
    distance is `pq_coarse_dist`'s chain (c ascending, `ftz(ftz(q) - ftz(ctr))`,
    one fused step, flushed), COARSE_W lists per vector step. With no NaN
    among them, the walk's successive "next after (prev_d, prev_l) in
    (distance, list id)" is the n_probes smallest under that order, ascending,
    which a bounded insertion under the same comparisons returns; a NaN
    (never produced by finite data) takes the walk itself (`_probe_walk`)."""
    comptime W = COARSE_W
    var nl_pad = ((n_lists + W - 1) // W) * W
    var lb = 0
    while lb < nl_pad:
        var acc = SIMD[DType.float32, W](0.0)
        for c in range(dim):
            var a = SIMD[DType.float32, W](ftz(queries.unsafe_load(q_off + c)))
            var diff = ftz_v[W](a - ct.unsafe_load[width=W](c * nl_pad + lb))
            acc = ftz_v[W](mul_add_v[W](diff, diff, acc))
        coarse.unsafe_store(lb, acc)
        lb += W
    for l in range(n_lists):
        var d = coarse.unsafe_load(l)
        if d != d:
            return _probe_walk(coarse, n_lists, n_probes, probes)
    var cnt = 0
    for l in range(n_lists):
        var d = coarse.unsafe_load(l)
        if cnt == n_probes:
            var ld = pd.unsafe_load(cnt - 1)
            if not (d < ld or (d == ld and l < Int(probes.unsafe_load(cnt - 1)))):
                continue
        else:
            cnt += 1
        var s2 = cnt - 1
        while s2 > 0:
            var sd = pd.unsafe_load(s2 - 1)
            var sl = Int(probes.unsafe_load(s2 - 1))
            if d < sd or (d == sd and l < sl):
                pd.unsafe_store(s2, sd)
                probes.unsafe_store(s2, Int32(sl))
                s2 -= 1
            else:
                break
        pd.unsafe_store(s2, d)
        probes.unsafe_store(s2, Int32(l))
    return cnt


@always_inline
def _clear_topk(qi: Int, k: Int, out_d: F32P, out_i: I32P):
    for s in range(k):
        out_d.unsafe_store(qi * k + s, pq_inf())
        out_i.unsafe_store(qi * k + s, Int32(-1))


#: Candidate rows whose PQ code sums run side by side.
comptime PQ_W = 8


def ivf_pq_search_host(
    centers: F32P, offsets: I32P, list_indices: I32P, cb: F32P, codes: I32P, mask: I32P, n_lists: Int,
    dim: Int, pq_dim: Int, pq_bits: Int, queries: F32P, m: Int, k: Int, n_probes: Int,
    out_d: F32P, out_i: I32P, out_n: I32P,
):
    """`pq_search_cell` per query, reading and writing the caller's arrays.
    The coarse distances are computed once per query (`_probe_walk`), and a
    lookup-table entry `pq_lut_entry(j, code)` once per probed list, the first
    time a row reads it (a stamp per entry): the same function of the same
    inputs the cell evaluates per row, summed over j ascending into the same
    `ftz(total + entry)` chain, so every total and every top-k slot is the
    cell's."""
    var pq_len = pq_len_of(dim, pq_dim)
    var n_codes = 1 << pq_bits
    var n_lut = pq_dim * n_codes
    var tasks = ann_task_count(m, n_lists * dim + n_probes * n_lists)

    var ct = _centers_t(centers, n_lists, dim)
    var ctp = fp(ct)
    var nl_pad = ((n_lists + COARSE_W - 1) // COARSE_W) * COARSE_W
    def task(c: Int) {imm}:
        var span = ann_span(c, tasks, m)
        var coarse = List[Float32](length=nl_pad, fill=Float32(0.0))
        var probes = List[Int32](length=n_probes, fill=Int32(0))
        var pdist = List[Float32](length=n_probes, fill=Float32(0.0))
        var pdp = fp(pdist)
        var lut = List[Float32](length=n_lut, fill=Float32(0.0))
        var rows_buf = List[Int32](length=PQ_W, fill=Int32(0))
        var rb = ip(rows_buf)
        var stamp = List[Int32](length=n_lut, fill=Int32(-1))
        var cp = fp(coarse)
        var pp = ip(probes)
        var lp = fp(lut)
        var sp = ip(stamp)
        var gen = 0
        for qi in range(span[0], span[1]):
            var base = qi * k
            var q_off = qi * dim
            _clear_topk(qi, k, out_d, out_i)
            var n_cand = 0
            var np = _query_probes(queries, q_off, ctp, n_lists, dim, n_probes, cp, pp, pdp)
            for p in range(np):
                var l = Int(pp.unsafe_load(p))
                var start = Int(offsets.unsafe_load(l))
                var stop = Int(offsets.unsafe_load(l + 1))
                if stop - start >= n_codes:
                    # a long list reads most entries: fill the table, then
                    # PQ_W rows' code sums side by side (lane r is row rb[r]'s
                    # `ftz(total + entry)` over j ascending)
                    for j in range(pq_dim):
                        for code in range(n_codes):
                            lp.unsafe_store(j * n_codes + code, pq_lut_entry(
                                queries, q_off, centers, l, dim, cb, j, code, pq_len, n_codes
                            ))
                    var slot = start
                    while slot < stop:
                        var nb = 0
                        while slot < stop and nb < PQ_W:
                            var row = Int(list_indices.unsafe_load(slot))
                            slot += 1
                            if mask.unsafe_load(row) == 0:
                                continue
                            rb.unsafe_store(nb, Int32(row))
                            nb += 1
                        if nb == 0:
                            break
                        var total = SIMD[DType.float32, PQ_W](0.0)
                        for j in range(pq_dim):
                            var ent = SIMD[DType.float32, PQ_W](0.0)
                            for r in range(nb):
                                var code = Int(codes.unsafe_load(Int(rb.unsafe_load(r)) * pq_dim + j))
                                ent[r] = lp.unsafe_load(j * n_codes + code)
                            total = ftz_v[PQ_W](total + ent)
                        for r in range(nb):
                            pq_insert(k, base, total[r], rb.unsafe_load(r), out_d, out_i)
                            n_cand += 1
                    continue
                gen += 1
                if gen > 0x7FFFFFF0:
                    for e in range(n_lut):
                        sp.unsafe_store(e, Int32(-1))
                    gen = 1
                var g = Int32(gen)
                for slot in range(start, stop):
                    var row = Int(list_indices.unsafe_load(slot))
                    if mask.unsafe_load(row) == 0:
                        continue
                    var total = Float32(0.0)
                    for j in range(pq_dim):
                        var code = Int(codes.unsafe_load(row * pq_dim + j))
                        var e = j * n_codes + code
                        if sp.unsafe_load(e) != g:
                            lp.unsafe_store(e, pq_lut_entry(queries, q_off, centers, l, dim, cb, j, code, pq_len, n_codes))
                            sp.unsafe_store(e, g)
                        total = ftz(total + lp.unsafe_load(e))
                    pq_insert(k, base, total, Int32(row), out_d, out_i)
                    n_cand += 1
            out_n.unsafe_store(qi, Int32(n_cand))
        _ = coarse^
        _ = probes^
        _ = pdist^
        _ = lut^
        _ = rows_buf^
        _ = stamp^

    ann_tasks(task, tasks)
    _ = ct^


def ivf_sq_build_host(
    x_in: List[Float32], n: Int, dim: Int, n_lists: Int, kmeans_n_iters: Int, seed: Int,
    mut centers: List[Float32], mut offsets: List[Int32], mut list_indices: List[Int32],
    mut vmin: List[Float32], mut delta: List[Float32], mut codes: List[Int32],
    train_rows_per_list: Int = 0,
) raises:
    """The host twin of `x_ann/ivf_pq_device.mojo::ivf_sq_build_device`, the
    same `train_rows_per_list` rule (release-0845)."""
    pq_validate(n, dim, n_lists, 1, 1, 1)
    var x = x_in.copy()
    var labels = List[Int32]()
    _coarse_host(x, n, dim, n_lists, kmeans_n_iters, seed, centers, offsets, list_indices, labels, train_rows_per_list)
    # the SQ range's rows: every row, or the caller-set training rows
    var range_rows = n
    var range_stride = 1
    if train_rows_per_list > 0:
        range_rows = ivf_explicit_train_rows(n, n_lists, train_rows_per_list)
        range_stride = ivf_explicit_train_stride(n, n_lists, train_rows_per_list)
    var r = List[Float32](length=n * dim, fill=Float32(0.0))
    vmin = List[Float32](length=dim, fill=Float32(0.0))
    delta = List[Float32](length=dim, fill=Float32(0.0))
    codes = List[Int32](length=n * dim, fill=Int32(0))
    var xp = fp(x)
    var cp = fp(centers)
    var lp = ip(labels)
    var rp = fp(r)
    var vp = fp(vmin)
    var dp = fp(delta)
    var op = ip(codes)
    var row_tasks = ann_task_count(n, 4 * dim)

    def residual_rows(c: Int) {imm}:
        var span = ann_span(c, row_tasks, n)
        for e in range(span[0] * dim, span[1] * dim):
            pq_residual_cell(e, xp, cp, lp, dim, dim, rp)

    ann_tasks(residual_rows, row_tasks)
    var col_tasks = ann_task_count(dim, 2 * n)

    def range_cols(c: Int) {imm}:
        var span = ann_span(c, col_tasks, dim)
        for col in range(span[0], span[1]):
            sq_range_cell(col, rp, range_rows, dim, vp, dp, range_stride)

    ann_tasks(range_cols, col_tasks)

    def encode_rows(c: Int) {imm}:
        var span = ann_span(c, row_tasks, n)
        for e in range(span[0] * dim, span[1] * dim):
            sq_encode_cell(e, rp, dim, vp, dp, op)

    ann_tasks(encode_rows, row_tasks)
    _ = x^
    _ = r^
    _ = labels^


#: SQ codes are bytes: the decode table holds one entry per (column, code).
comptime SQ_CODES = 256
#: Candidate rows whose SQ distance chains run side by side.
comptime SQ_W = 8


def ivf_sq_search_host(
    centers: F32P, offsets: I32P, list_indices: I32P, vmin: F32P, delta: F32P, codes: I32P, mask: I32P,
    n_lists: Int, dim: Int, queries: F32P, m: Int, k: Int, n_probes: Int,
    out_d: F32P, out_i: I32P, out_n: I32P,
):
    """`sq_search_cell` per query, reading and writing the caller's arrays.
    The coarse distances once per query (`_probe_walk`), the query residual
    `qr[c]` once per probed list, and the decoded value
    `ftz(identical_mul_add(code, delta[c], vmin[c]))` once per (column, code)
    per call: each the cell's own expression on the same inputs, then the
    cell's ascending fused square chain per row. A code outside [0, 255]
    (never written by the build) is decoded in place, as the cell does."""
    var dec = List[Float32](length=dim * SQ_CODES, fill=Float32(0.0))
    for c in range(dim):
        for code in range(SQ_CODES):
            dec[c * SQ_CODES + code] = ftz(identical_mul_add(
                Float32(code), delta.unsafe_load(c), vmin.unsafe_load(c)
            ))
    var decp = fp(dec)
    var tasks = ann_task_count(m, n_lists * dim + n_probes * n_lists)

    var ct = _centers_t(centers, n_lists, dim)
    var ctp = fp(ct)
    var nl_pad = ((n_lists + COARSE_W - 1) // COARSE_W) * COARSE_W
    def task(t: Int) {imm}:
        var span = ann_span(t, tasks, m)
        var coarse = List[Float32](length=nl_pad, fill=Float32(0.0))
        var probes = List[Int32](length=n_probes, fill=Int32(0))
        var pdist = List[Float32](length=n_probes, fill=Float32(0.0))
        var pdp = fp(pdist)
        var qres = List[Float32](length=dim, fill=Float32(0.0))
        var rows_buf = List[Int32](length=SQ_W, fill=Int32(0))
        var cp = fp(coarse)
        var pp = ip(probes)
        var qr = fp(qres)
        var rb = ip(rows_buf)
        for qi in range(span[0], span[1]):
            var base = qi * k
            var q_off = qi * dim
            _clear_topk(qi, k, out_d, out_i)
            var n_cand = 0
            var np = _query_probes(queries, q_off, ctp, n_lists, dim, n_probes, cp, pp, pdp)
            for p in range(np):
                var l = Int(pp.unsafe_load(p))
                for c in range(dim):
                    qr.unsafe_store(c, ftz(ftz(queries.unsafe_load(q_off + c)) - ftz(centers.unsafe_load(l * dim + c))))
                # rows in slot order, SQ_W at a time: lane r is row rb[r]'s
                # fused square chain over c ascending, the decoded value read
                # from the table (or decoded in place for a code outside it)
                var start = Int(offsets.unsafe_load(l))
                var stop = Int(offsets.unsafe_load(l + 1))
                var slot = start
                while slot < stop:
                    var nb = 0
                    while slot < stop and nb < SQ_W:
                        var row = Int(list_indices.unsafe_load(slot))
                        slot += 1
                        if mask.unsafe_load(row) == 0:
                            continue
                        rb.unsafe_store(nb, Int32(row))
                        nb += 1
                    if nb == 0:
                        break
                    var acc = SIMD[DType.float32, SQ_W](0.0)
                    for c in range(dim):
                        var dv = SIMD[DType.float32, SQ_W](0.0)
                        for r in range(nb):
                            var code = Int(codes.unsafe_load(Int(rb.unsafe_load(r)) * dim + c))
                            if code >= 0 and code < SQ_CODES:
                                dv[r] = decp.unsafe_load(c * SQ_CODES + code)
                            else:
                                dv[r] = ftz(identical_mul_add(Float32(code), delta.unsafe_load(c), vmin.unsafe_load(c)))
                        var diff = ftz_v[SQ_W](SIMD[DType.float32, SQ_W](qr.unsafe_load(c)) - dv)
                        acc = ftz_v[SQ_W](mul_add_v[SQ_W](diff, diff, acc))
                    for r in range(nb):
                        pq_insert(k, base, acc[r], rb.unsafe_load(r), out_d, out_i)
                        n_cand += 1
            out_n.unsafe_store(qi, Int32(n_cand))
        _ = coarse^
        _ = probes^
        _ = pdist^
        _ = qres^
        _ = rows_buf^

    ann_tasks(task, tasks)
    _ = ct^
    _ = dec^


def refine_inner_host(
    x: F32P, n: Int, d: Int, queries: F32P, m: Int, cand: I32P, k0: Int, k: Int, out_d: F32P, out_i: I32P,
):
    """`refine_host` by the inner product."""
    var tasks = ann_task_count(m, k0 * (d + k0))

    def task(t: Int) {imm}:
        var span = ann_span(t, tasks, m)
        for q in range(span[0], span[1]):
            refine_cell[True](q, x, n, d, queries, cand, k0, k, out_d, out_i)

    ann_tasks(task, tasks)


def refine_host(
    x: F32P, n: Int, d: Int, queries: F32P, m: Int, cand: I32P, k0: Int, k: Int, out_d: F32P, out_i: I32P,
    root: Int = 0,
):
    """`refine_cell` per query, on the caller's arrays (`root`: the metric
    word: 1 the euclidean metric's square roots, as the device; 2 the inner
    product)."""
    if root == REFINE_INNER_PRODUCT:
        refine_inner_host(x, n, d, queries, m, cand, k0, k, out_d, out_i)
        return
    var tasks = ann_task_count(m, k0 * (d + k0))

    def task(t: Int) {imm}:
        var span = ann_span(t, tasks, m)
        for q in range(span[0], span[1]):
            refine_cell(q, x, n, d, queries, cand, k0, k, out_d, out_i, root)

    ann_tasks(task, tasks)


def ivf_rabitq_build_host(
    x_in: List[Float32], n: Int, dim: Int, n_lists: Int, kmeans_n_iters: Int, seed: Int,
    mut centers: List[Float32], mut offsets: List[Int32], mut list_indices: List[Int32],
    mut codes: List[Int32], mut norms: List[Float32], mut ips: List[Float32],
) raises:
    pq_validate(n, dim, n_lists, 1, 1, 1)
    var D = rq_pow2(dim)
    var words = (D + 31) // 32
    var scale = rq_scale(D)
    var x = x_in.copy()
    var labels = List[Int32]()
    _coarse_host(x, n, dim, n_lists, kmeans_n_iters, seed, centers, offsets, list_indices, labels)
    codes = List[Int32](length=n * words, fill=Int32(0))
    norms = List[Float32](length=n, fill=Float32(0.0))
    ips = List[Float32](length=n, fill=Float32(0.0))
    var xp = fp(x)
    var cp = fp(centers)
    var lp = ip(labels)
    var op = ip(codes)
    var np = fp(norms)
    var ipp = fp(ips)
    var tasks = ann_task_count(n, D * 8)

    def task(t: Int) {imm}:
        # `rq_encode_row`: the cell with one D-float workspace per task.
        var span = ann_span(t, tasks, n)
        var ws = List[Float32](length=D, fill=Float32(0.0))
        var wp = fp(ws)
        for i in range(span[0], span[1]):
            rq_encode_row(i, xp, cp, lp, dim, D, seed, scale, wp, 0, words, op, np, ipp)
        _ = ws^

    ann_tasks(task, tasks)
    _ = x^
    _ = labels^


#: Candidate rows whose RaBitQ bit folds run side by side.
comptime RQ_W = 8


def ivf_rabitq_search_host(
    centers: F32P, offsets: I32P, list_indices: I32P, codes: I32P, norms: F32P, ips: F32P, mask: I32P,
    n_lists: Int, dim: Int, seed: Int, queries: F32P, m: Int, k: Int, n_probes: Int,
    out_d: F32P, out_i: I32P, out_n: I32P,
):
    """`rq_search_cell` per query, on the caller's arrays; the coarse
    distances once per query (`_probe_walk`), the rotation the cell's, and
    the scan's sign-flip fold for RQ_W unmasked rows at a time (lane r is
    row r's `dot = ftz(dot + (v if bit else -v))` over j ascending; the
    estimate and the insertion then per row in slot order, as the cell)."""
    var D = rq_pow2(dim)
    var words = (D + 31) // 32
    var scale = rq_scale(D)
    var tasks = ann_task_count(m, n_lists * dim + n_probes * n_lists)

    var ct = _centers_t(centers, n_lists, dim)
    var ctp = fp(ct)
    var nl_pad = ((n_lists + COARSE_W - 1) // COARSE_W) * COARSE_W
    def task(t: Int) {imm}:
        var span = ann_span(t, tasks, m)
        var coarse = List[Float32](length=nl_pad, fill=Float32(0.0))
        var probes = List[Int32](length=n_probes, fill=Int32(0))
        var pdist = List[Float32](length=n_probes, fill=Float32(0.0))
        var pdp = fp(pdist)
        var ws = List[Float32](length=D, fill=Float32(0.0))
        var rows_buf = List[Int32](length=RQ_W, fill=Int32(0))
        var cp = fp(coarse)
        var pp = ip(probes)
        var wp = fp(ws)
        var rb = ip(rows_buf)
        for qi in range(span[0], span[1]):
            var base = qi * k
            var q_off = qi * dim
            _clear_topk(qi, k, out_d, out_i)
            var n_cand = 0
            var np = _query_probes(queries, q_off, ctp, n_lists, dim, n_probes, cp, pp, pdp)
            for p in range(np):
                var l = Int(pp.unsafe_load(p))
                rq_rotate(queries, q_off, centers, l * dim, dim, D, seed, scale, wp, 0)
                var qn2 = Float32(0.0)
                for j in range(D):
                    var v = wp.unsafe_load(j)
                    qn2 = ftz(identical_mul_add(v, v, qn2))
                # rows in slot order, RQ_W at a time: lane r's sign-flip fold
                # over j ascending is the cell's `dot` for row rows[r]
                var start = Int(offsets.unsafe_load(l))
                var stop = Int(offsets.unsafe_load(l + 1))
                var slot = start
                while slot < stop:
                    var nb = 0
                    while slot < stop and nb < RQ_W:
                        var row = Int(list_indices.unsafe_load(slot))
                        slot += 1
                        if mask.unsafe_load(row) == 0:
                            continue
                        rb.unsafe_store(nb, Int32(row))
                        nb += 1
                    if nb == 0:
                        break
                    var ridx = SIMD[DType.int32, RQ_W](0)
                    for r in range(nb):
                        ridx[r] = rb.unsafe_load(r)
                    var dot = SIMD[DType.float32, RQ_W](0.0)
                    for w in range(words):
                        var wv = SIMD[DType.int32, RQ_W](0)
                        for r in range(nb):
                            wv[r] = codes.unsafe_load(Int(ridx[r]) * words + w)
                        var top = min(32, D - w * 32)
                        for jj in range(top):
                            var v = wp.unsafe_load(w * 32 + jj)
                            var bit = (wv >> SIMD[DType.int32, RQ_W](Int32(jj))) & SIMD[DType.int32, RQ_W](1)
                            var sv = bit.ne(SIMD[DType.int32, RQ_W](0)).select(
                                SIMD[DType.float32, RQ_W](v), SIMD[DType.float32, RQ_W](-v)
                            )
                            dot = ftz_v[RQ_W](dot + sv)
                    for r in range(nb):
                        var row = Int(ridx[r])
                        var est: Float32
                        var ipv = ips.unsafe_load(row)
                        var norm = norms.unsafe_load(row)
                        if ipv > Float32(0.0):
                            var xq = ftz(identical_div(ftz(identical_mul(dot[r], scale)), ipv))
                            var nn = ftz(identical_mul(norm, norm))
                            est = ftz(ftz(nn + qn2) - ftz(identical_mul(Float32(2.0), ftz(identical_mul(norm, xq)))))
                        else:
                            est = qn2
                        pq_insert(k, base, est, Int32(row), out_d, out_i)
                        n_cand += 1
            out_n.unsafe_store(qi, Int32(n_cand))
        _ = coarse^
        _ = probes^
        _ = pdist^
        _ = ws^
        _ = rows_buf^

    ann_tasks(task, tasks)
    _ = ct^
