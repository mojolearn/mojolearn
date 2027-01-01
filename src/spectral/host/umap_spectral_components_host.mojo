# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into the CPU host binding through umap/host/umap_oracle.mojo; product, not only a check.
"""HOST COLUMN of UMAP's spectral initialization with connected components
(lane sc-ann-1-spectral, 2026-11-27).

OPT-IN (lane umap-optin-1, 2026-11-28): reached only by a fit with
`UMAPParams.spectral_components == UMAP_SPECTRAL_COMPONENTS` (the public
`init="multi_component"`), through `umap_oracle.mojo::
host_umap_spectral_initialize_report`. The default fit takes
`host_umap_spectral_initialize`, the released whole-graph start, and runs
nothing of this file. The device column branches on the same word.

The device form is `umap/spectral_init.mojo::
spectral_initialize_device_coo_report`; both call the bodies in
`umap/spectral_components_math.mojo`, so the words are the same:

- the components: the same partition, every vertex labelled by its
  component's smallest index, components numbered in that order (the device
  and this column both reach it by min-label propagation over the same
  bodies, core/cc_label_bodies.mojo; the fixed point is unique, so the
  labels agree);
- each component's vertices in ascending index and its edges in input order,
  relabelled to local indices (the device's stable radix sort);
- the centroids, `data_range`s, uniform draws, the bounded eigen solve
  (`oracle_embedding_capped`, the device's `SC_MAX_RESTARTS`), the
  acceptance rule, the scaling and the post-pass.

SPLIT ACROSS THE HOST CORES: the components (`_host_components`: hook rounds
over edge chunks, jumps and the root numbering over node chunks; lane
sc-leftovers-1, 2026-11-28, replacing a serial union-find), the stable
grouping of vertices and edges by component (lane sc-hotpath-fix-1,
2026-11-28: core/sparse_coo_csr_impl.mojo's parallel stable counting sort
with the component as the key, its per-task count tables capped by memory
there; before, one serial sweep each), the centroids and their ranges, the
uniform draws and the per-component eigen solves (`host_parallelize`).

SERIAL, AND WHY: the tally of one outcome word per component after the tasks
(integer counts and the first error in component order: the order is the
contract and the work is one compare per component).

ONE COMPONENT is the whole graph's route as it was before the components
existed (`oracle_embedding` at cuVS's own bound, its errors raised, no
fallback). The stated fallback (a component whose bounded solve was not
accepted keeps its uniform draw) exists only for a graph of several
components; every solver error still raises (`_SC_RAISED`).
"""

from spectral.host.spectral_oracle import oracle_embedding, oracle_embedding_capped
from core.sparse_coo_csr_impl import sparse_coo_to_csr
from spectral.impl.sparse.coo import CooGraph
from spectral.impl.sparse.solver.lanczos_types import SPECTRAL_SOLVER_RAW, SPECTRAL_SOLVER_TSVD
from umap.host.spectral_post_pass_host import host_spectral_post_pass
from core.host_parallel import host_parallelize
from umap.spectral_components_math import (
    SC_MAX_RESTARTS,
    SC_STREAM_LAYOUT,
    SpectralInitReport,
    sc_accept,
    sc_component_solved,
    sc_data_range,
    sc_expansion,
    sc_fallback_message,
    sc_hash,
    sc_mag_bits,
    sc_meta_coord,
    sc_nonfinite,
    sc_random_cell,
    sc_seed_hi,
    sc_seed_lo,
    sc_spectral_cell,
)
from std.memory import bitcast
from neighbors.impl.distance.detail.distance_cells import l2_unexp_core  # the one distance body (audit w530-t3a)
from core.host_predict_threads import host_predict_task_count_work
from x_neighbors.cc_label_bodies import CcLabelPtr, cc_hook_edge, cc_jump_node


def _sc_host_tasks(count: Int) -> Int:
    """Tasks for a pass over `count` edges or vertices, sixteen scalar operations each at most (two scattered label
    words, their compare and store): the one grain rule."""
    return host_predict_task_count_work(count, 16 * count)


def _host_components(coo: CooGraph, mut comp: List[Int32]) -> Int:
    """The connected components on the CPU column, split across the host
    cores (lane sc-leftovers-1, 2026-11-28; before, a serial union-find): the
    device's min-label rounds over the same bodies (core/cc_label_bodies.mojo;
    umap/spectral_init.mojo `sc_label_hook_kernel` / `sc_label_jump_kernel`),
    a hook over edge chunks then a jump over node chunks per round until a
    round lowers nothing, then the roots numbered in index order by a blocked
    count and scan. The fixed point is unique (every vertex labelled by its
    component's smallest index, whatever the task order), so `comp` is the
    union-find's and the device's words: component ids in order of their
    smallest vertex. Returns the component count."""
    var n = coo.n
    var nnz = coo.nnz()
    var lab = List[Int32](length=max(n, 1), fill=Int32(0))
    var lp = CcLabelPtr(unsafe_from_address=Int(lab.unsafe_ptr()))
    var rp = CcLabelPtr(unsafe_from_address=Int(coo.rows.unsafe_ptr()))
    var cq = CcLabelPtr(unsafe_from_address=Int(coo.cols.unsafe_ptr()))
    var nt = _sc_host_tasks(n)
    var nchunk = (n + nt - 1) // nt
    def _init(t: Int) {imm lp, imm nchunk, imm n}:
        var hi = min(t * nchunk + nchunk, n)
        for v in range(t * nchunk, hi):
            lp.unsafe_store(v, Int32(v))
    host_parallelize(_init, nt, n)
    var et = _sc_host_tasks(nnz)
    var echunk = (nnz + et - 1) // et if nnz > 0 else 1
    var lowered = List[Int32](length=et, fill=Int32(0))
    var wp = CcLabelPtr(unsafe_from_address=Int(lowered.unsafe_ptr()))
    def _hook(t: Int) {imm lp, imm rp, imm cq, imm wp, imm echunk, imm nnz}:
        var hi = min(t * echunk + echunk, nnz)
        var moved = Int32(0)
        for e in range(t * echunk, hi):
            if cc_hook_edge(lp, Int(rp.unsafe_load(e)), Int(cq.unsafe_load(e))):
                moved = Int32(1)
        wp.unsafe_store(t, moved)
    def _jump(t: Int) {imm lp, imm nchunk, imm n}:
        var hi = min(t * nchunk + nchunk, n)
        for v in range(t * nchunk, hi):
            cc_jump_node(lp, v)
    for _ in range(n + 1):  # driver-loop: over label-propagation rounds (at most n, each changing round lowers a label)
        if nnz == 0:
            break
        host_parallelize(_hook, et, 8 * nnz)
        host_parallelize(_jump, nt, 8 * n)
        var changed = False
        for t in range(et):  # small-loop(the hook tasks' change words, at most the core count)
            if lowered[t] != Int32(0):
                changed = True
        if not changed:
            break
    # the roots (lab[v] == v) numbered in index order: per-task counts, their
    # prefix over the tasks, each task's ranks, then every vertex its root's id
    var counts = List[Int](length=nt + 1, fill=0)
    var kp = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    def _count(t: Int) {imm lp, imm kp, imm nchunk, imm n}:
        var hi = min(t * nchunk + nchunk, n)
        var c = 0
        for v in range(t * nchunk, hi):
            if Int(lp.unsafe_load(v)) == v:
                c += 1
        kp.unsafe_store(t + 1, c)
    host_parallelize(_count, nt, 2 * n)
    for t in range(nt):  # small-loop(the node tasks, at most the core count)
        kp.unsafe_store(t + 1, kp[unsafe_offset=t + 1] + kp[unsafe_offset=t])
    var n_comp = kp[unsafe_offset=nt]
    comp = List[Int32](length=max(n, 1), fill=Int32(0))
    var op = CcLabelPtr(unsafe_from_address=Int(comp.unsafe_ptr()))
    def _rank(t: Int) {imm lp, imm kp, imm op, imm nchunk, imm n}:
        var hi = min(t * nchunk + nchunk, n)
        var r = kp[unsafe_offset=t]
        for v in range(t * nchunk, hi):
            if Int(lp.unsafe_load(v)) == v:
                op.unsafe_store(v, Int32(r))
                r += 1
    host_parallelize(_rank, nt, 4 * n)
    def _label(t: Int) {imm lp, imm op, imm nchunk, imm n}:
        var hi = min(t * nchunk + nchunk, n)
        for v in range(t * nchunk, hi):
            var root = Int(lp.unsafe_load(v))
            if root != v:
                op.unsafe_store(v, op.unsafe_load(root))
    host_parallelize(_label, nt, 2 * n)
    _ = len(lab)  # the labels, change words and counts outlive every task above
    _ = len(lowered)
    _ = len(counts)
    _ = len(coo.rows)
    return n_comp

comptime _SC_I32Q = MutPointer[Int32, MutUntrackedOrigin]
comptime _SC_F32Q = MutPointer[Float32, MutUntrackedOrigin]

#: How one component of a multi-component graph ended (`_component` below).
comptime _SC_SMALL = 0  # too small for a solve: its uniform draw (`sc_component_solved`)
comptime _SC_OK = 1  # solved and placed
comptime _SC_NOT_ACCEPTED = 2  # the stated fallback: stopped at the restart bound above the residual
comptime _SC_NONFINITE = 3  # the solver returned a non-finite value: raised after the tasks
comptime _SC_ZERO = 4  # the solver returned a zero component: raised after the tasks
comptime _SC_RAISED = 5  # the solve raised: solved again after the tasks so its own error propagates


def _host_solve_raising(
    g: CooGraph, dim: Int, seed: UInt64, mut emb: List[Float32], mut restarts: Int,
) raises -> Bool:
    """`_sc_solve` (umap/spectral_init.mojo) on the host: one COMPONENT's
    bounded eigen solve into `emb` (`n x dim`). Every error raises (the
    solver's own, and "UMAP spectral solver returned the wrong shape");
    False only for the stated fallback (`sc_accept`)."""
    var res = oracle_embedding_capped[DType.float32](
        g, dim + 1, True, True, Float32(1e-5), seed, SC_MAX_RESTARTS
    )
    restarts = res.restarts
    var resid = Float32(0.0)
    if len(res.restart_res) > 0:
        resid = res.restart_res[len(res.restart_res) - 1]
    if res.n_out != dim or len(res.embedding) != g.n * dim:
        raise Error("UMAP spectral solver returned the wrong shape")
    var ok = sc_accept(res.converged, resid)
    if ok:
        emb = List[Float32](capacity=g.n * dim)
        for i in range(len(res.embedding)):  # small-loop(one component's embedding words, a copy)
            emb.append(res.embedding[i])
    return ok


def _host_solve(
    g: CooGraph, dim: Int, seed: UInt64, mut emb: List[Float32], mut restarts: Int,
) -> Int:
    """`_host_solve_raising` for a host task (a task cannot raise):
    `_SC_OK`, `_SC_NOT_ACCEPTED`, or `_SC_RAISED`, which the caller turns
    back into the solve's own error after the tasks (it never becomes a
    fallback)."""
    try:
        if _host_solve_raising(g, dim, seed, emb, restarts):
            return _SC_OK
        return _SC_NOT_ACCEPTED
    except:
        return _SC_RAISED


def _component_graph(sr_at: Int, sc_at: Int, sv_at: Int, e0: Int, nnz_c: Int, size: Int) -> CooGraph:
    """One component's local COO out of the grouped edges (a copy of its
    own edges: the host solver owns its graph)."""
    var sr = _SC_I32Q(unsafe_from_address=sr_at)
    var sc = _SC_I32Q(unsafe_from_address=sc_at)
    var sv = _SC_F32Q(unsafe_from_address=sv_at)
    var rows_c = List[Int32](capacity=nnz_c)
    var cols_c = List[Int32](capacity=nnz_c)
    var vals_c = List[Float32](capacity=nnz_c)
    for q in range(nnz_c):  # small-loop(one component's edges, a copy)
        rows_c.append(sr.unsafe_load(e0 + q))
        cols_c.append(sc.unsafe_load(e0 + q))
        vals_c.append(sv.unsafe_load(e0 + q))
    return CooGraph(size, rows_c^, cols_c^, vals_c^)


def host_spectral_initialize_report(
    coo: CooGraph, n_components: Int, seed: UInt64
) raises -> SpectralInitReport:
    """The device report's host column over the positive row-major COO
    (values already refused by the caller when non-finite or negative)."""
    var n = coo.n
    var dim = n_components
    var nnz = coo.nnz()
    if n_components < 1:
        raise Error("UMAP spectral initialization needs n_components >= 1")
    if n < 2 * n_components + 4:
        raise Error("UMAP spectral initialization has too few samples")
    var seed_lo = sc_seed_lo(seed)
    var seed_hi = sc_seed_hi(seed)
    # the components (split across the host cores: `_host_components`)
    var comp = List[Int32]()
    var n_comp = _host_components(coo, comp)
    if n_comp <= 1:
        # ONE component: the whole graph's route as it was before the
        # components (the host `transform_graph` at cuVS's own bound, the
        # wrong-shape error, the post-pass with its errors). No fallback.
        var res1 = oracle_embedding[DType.float32](coo, dim + 1, True, True, Float32(1e-5), seed)
        var emb1 = List[Float32](capacity=len(res1.embedding))
        for i in range(len(res1.embedding)):  # the route's own copy of the embedding words
            emb1.append(res1.embedding[i])
        if res1.n_out != dim or len(emb1) != n * dim:
            raise Error("UMAP spectral solver returned the wrong shape")
        host_spectral_post_pass(emb1, n, dim, seed)
        return SpectralInitReport(emb1^, 1, 1, 0, 0, res1.restarts, String(""))
    # Vertices and edges grouped by component (stable), local indices: the
    # parallel stable counting sort of core/sparse_coo_csr_impl.mojo with the
    # component as its row key (lane sc-hotpath-fix-1, 2026-11-28; before, one
    # serial sweep over the vertices and one over the edges). Its per-task
    # count tables are capped by memory there (fewer tasks when n_comp is
    # large), so the split never costs more than its `_COUNTER_BYTES`.
    var vstart = List[Int32](length=n_comp + 1, fill=Int32(0))
    var estart = List[Int32](length=n_comp + 1, fill=Int32(0))
    var vidx = List[Int32](length=n, fill=Int32(0))
    var perm = List[Int32](length=n, fill=Int32(0))
    var local = List[Int32](length=n, fill=Int32(0))
    var nt = _sc_host_tasks(n)
    var nchunk = (n + nt - 1) // nt
    var cq = _SC_I32Q(unsafe_from_address=Int(comp.unsafe_ptr()))
    var vi = _SC_I32Q(unsafe_from_address=Int(vidx.unsafe_ptr()))
    var pq = _SC_I32Q(unsafe_from_address=Int(perm.unsafe_ptr()))
    var lq = _SC_I32Q(unsafe_from_address=Int(local.unsafe_ptr()))
    var vsq = _SC_I32Q(unsafe_from_address=Int(vstart.unsafe_ptr()))
    var esq = _SC_I32Q(unsafe_from_address=Int(estart.unsafe_ptr()))
    def _iota(t: Int) {imm vi, imm nchunk, imm n}:
        var hi = min(t * nchunk + nchunk, n)
        for v in range(t * nchunk, hi):
            vi.unsafe_store(v, Int32(v))
    host_parallelize(_iota, nt, n)
    if sparse_coo_to_csr(
        n_comp, n, n, Int(comp.unsafe_ptr()), Int(vidx.unsafe_ptr()), 0,
        Int(vstart.unsafe_ptr()), Int(perm.unsafe_ptr()), 0,
    ) != 0:
        raise Error("UMAP spectral initialization: the vertex grouping was refused")
    def _local(t: Int) {imm pq, imm lq, imm vsq, imm cq, imm nchunk, imm n}:
        var hi = min(t * nchunk + nchunk, n)
        for p in range(t * nchunk, hi):
            var v = Int(pq.unsafe_load(p))
            lq.unsafe_store(v, Int32(p) - vsq.unsafe_load(Int(cq.unsafe_load(v))))
    host_parallelize(_local, nt, 8 * n)
    var ne = nnz if nnz > 0 else 1
    var ekey = List[Int32](length=ne, fill=Int32(0))
    var eidx = List[Int32](length=ne, fill=Int32(0))
    var eperm = List[Int32](length=ne, fill=Int32(0))
    var srows = List[Int32](length=ne, fill=Int32(0))
    var scols = List[Int32](length=ne, fill=Int32(0))
    var svals = List[Float32](length=ne, fill=Float32(0.0))
    var et = _sc_host_tasks(nnz)
    var echunk = (nnz + et - 1) // et if nnz > 0 else 1
    var rq = _SC_I32Q(unsafe_from_address=Int(coo.rows.unsafe_ptr()))
    var kq = _SC_I32Q(unsafe_from_address=Int(coo.cols.unsafe_ptr()))
    var wq = _SC_F32Q(unsafe_from_address=Int(coo.vals.unsafe_ptr()))
    var ekq = _SC_I32Q(unsafe_from_address=Int(ekey.unsafe_ptr()))
    var eiq = _SC_I32Q(unsafe_from_address=Int(eidx.unsafe_ptr()))
    var epq = _SC_I32Q(unsafe_from_address=Int(eperm.unsafe_ptr()))
    var sr = _SC_I32Q(unsafe_from_address=Int(srows.unsafe_ptr()))
    var sc = _SC_I32Q(unsafe_from_address=Int(scols.unsafe_ptr()))
    var sv = _SC_F32Q(unsafe_from_address=Int(svals.unsafe_ptr()))
    def _edge_keys(t: Int) {imm rq, imm cq, imm ekq, imm eiq, imm echunk, imm nnz}:
        var hi = min(t * echunk + echunk, nnz)
        for e in range(t * echunk, hi):
            ekq.unsafe_store(e, cq.unsafe_load(Int(rq.unsafe_load(e))))
            eiq.unsafe_store(e, Int32(e))
    def _edge_gather(t: Int) {imm rq, imm kq, imm wq, imm epq, imm lq, imm sr, imm sc, imm sv, imm echunk, imm nnz}:
        var hi = min(t * echunk + echunk, nnz)
        for q in range(t * echunk, hi):
            var e = Int(epq.unsafe_load(q))
            sr.unsafe_store(q, lq.unsafe_load(Int(rq.unsafe_load(e))))
            sc.unsafe_store(q, lq.unsafe_load(Int(kq.unsafe_load(e))))
            sv.unsafe_store(q, wq.unsafe_load(e))
    if nnz > 0:
        host_parallelize(_edge_keys, et, 16 * nnz)
        if sparse_coo_to_csr(
            n_comp, nnz, nnz, Int(ekey.unsafe_ptr()), Int(eidx.unsafe_ptr()), 0,
            Int(estart.unsafe_ptr()), Int(eperm.unsafe_ptr()), 0,
        ) != 0:
            raise Error("UMAP spectral initialization: the edge grouping was refused")
        host_parallelize(_edge_gather, et, 8 * nnz)
    # centroids, ranges, every cell's uniform draw
    var meta = List[Float32](length=n_comp * dim, fill=Float32(0.0))
    var drange = List[Float32](length=n_comp, fill=Float32(0.0))
    var mp = _SC_F32Q(unsafe_from_address=Int(meta.unsafe_ptr()))
    var dp = _SC_F32Q(unsafe_from_address=Int(drange.unsafe_ptr()))
    def _meta(c: Int) {imm mp, imm n_comp, imm dim, imm seed_lo, imm seed_hi}:
        for d in range(dim):  # small-loop(dim: output coordinates)
            mp.unsafe_store(c * dim + d, sc_meta_coord(c, d, n_comp, dim, seed_lo, seed_hi))
    host_parallelize(_meta, n_comp, 32 * n_comp * dim)
    def _range(c: Int) {imm mp, imm dp, imm n_comp, imm dim}:
        var best = Float32(-1.0)
        for j in range(n_comp):  # small-loop(n_comp: the other centroids, the device thread's order)
            var acc = Float32(0.0)
            for d in range(dim):  # small-loop(dim: output coordinates)
                acc = l2_unexp_core(acc, mp.unsafe_load(c * dim + d), mp.unsafe_load(j * dim + d))
            if acc > Float32(0.0) and (best < Float32(0.0) or acc < best):
                best = acc
        dp.unsafe_store(c, sc_data_range(best))
    host_parallelize(_range, n_comp, 4 * n_comp * n_comp * dim)
    var out = List[Float32](length=n * dim, fill=Float32(0.0))
    var op = _SC_F32Q(unsafe_from_address=Int(out.unsafe_ptr()))
    def _draw(v: Int) {imm op, imm cq, imm mp, imm dp, imm dim, imm seed_lo, imm seed_hi}:
        var c = Int(cq.unsafe_load(v))
        for d in range(dim):  # small-loop(dim: output coordinates)
            var h = sc_hash(seed_lo, seed_hi, SC_STREAM_LAYOUT, UInt32(v), UInt32(d))
            op.unsafe_store(v * dim + d, sc_random_cell(h, dp.unsafe_load(c), mp.unsafe_load(c * dim + d)))
    host_parallelize(_draw, n, 64 * n * dim)
    # every component, one task each: a small one keeps its draw, the rest
    # get their own bounded solve (the device's loop, in parallel here)
    var outcome = List[Int](length=n_comp, fill=_SC_SMALL)
    var taken = List[Int](length=n_comp, fill=0)
    var outcome_at = Int(outcome.unsafe_ptr())
    var taken_at = Int(taken.unsafe_ptr())
    var sr_at = Int(srows.unsafe_ptr())
    var sc_at = Int(scols.unsafe_ptr())
    var sv_at = Int(svals.unsafe_ptr())
    def _component(c: Int) {imm outcome_at, imm taken_at, imm vsq, imm esq, imm pq, imm sr_at, imm sc_at,
                             imm sv_at, imm op, imm mp, imm dp, imm dim, imm seed}:
        var first = Int(vsq.unsafe_load(c))
        var size = Int(vsq.unsafe_load(c + 1)) - first
        if not sc_component_solved(size, dim):
            return
        var how = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=outcome_at)
        var e0 = Int(esq.unsafe_load(c))
        var nnz_c = Int(esq.unsafe_load(c + 1)) - e0
        if nnz_c <= 0:
            how[unsafe_offset=c] = _SC_NOT_ACCEPTED
            return
        var g = _component_graph(sr_at, sc_at, sv_at, e0, nnz_c, size)
        var emb = List[Float32]()
        var restarts_c = 0
        var code = _host_solve(g, dim, seed, emb, restarts_c)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=taken_at)[unsafe_offset=c] = restarts_c
        if code != _SC_OK:
            how[unsafe_offset=c] = code
            return
        # the device peak kernel's cell bodies (`sc_nonfinite`, `sc_mag_bits`): a non-finite cell
        # anywhere, else the largest magnitude bits (an integer maximum: order-free)
        var peak = Int32(0)
        var nonfinite = False
        for i in range(size * dim):  # small-loop(one component's embedding words)
            if sc_nonfinite(emb[i]):
                nonfinite = True
            else:
                var m = sc_mag_bits(emb[i])
                if m > peak:
                    peak = m
        if nonfinite:
            how[unsafe_offset=c] = _SC_NONFINITE
            return
        if peak == Int32(0):
            how[unsafe_offset=c] = _SC_ZERO
            return
        var expansion = sc_expansion(dp.unsafe_load(c), bitcast[DType.float32](peak))
        for p in range(size):  # small-loop(one component's rows)
            var v = Int(pq.unsafe_load(first + p))
            for d in range(dim):  # small-loop(dim: output coordinates)
                op.unsafe_store(v * dim + d, sc_spectral_cell(emb[p * dim + d], expansion, mp.unsafe_load(c * dim + d)))
        how[unsafe_offset=c] = _SC_OK
    # a component's Lanczos solve: some hundreds of steps, each a product with its edges and a pass over its basis
    host_parallelize(_component, n_comp, 256 * (2 * nnz + 32 * n))
    _ = len(vstart)  # every list a task read through a pointer outlives the tasks
    _ = len(estart)
    _ = len(vidx)
    _ = len(perm)
    _ = len(local)
    _ = len(ekey)
    _ = len(eidx)
    _ = len(eperm)
    _ = len(srows)
    _ = len(scols)
    _ = len(svals)
    _ = len(meta)
    _ = len(drange)
    _ = len(comp)
    _ = len(coo.rows)
    var n_solved = 0
    var n_small = 0
    var n_fallback = 0
    var max_restarts = 0
    var first_raised = -1
    var any_nonfinite = False
    var any_zero = False
    for c in range(n_comp):  # small-loop(one outcome word per component: integer tallies, the device's host counters)
        var code = outcome[c]
        if code == _SC_OK:
            n_solved += 1
        elif code == _SC_SMALL:
            n_small += 1
        elif code == _SC_NOT_ACCEPTED:
            n_fallback += 1
        elif code == _SC_NONFINITE:
            any_nonfinite = True
        elif code == _SC_ZERO:
            any_zero = True
        elif first_raised < 0:
            first_raised = c
        if taken[c] > max_restarts:
            max_restarts = taken[c]
    # The errors, in the device's order: the first component whose solve
    # raised (the device stops there), then the two post-pass errors.
    if first_raised >= 0:
        var e0r = Int(estart[first_raised])
        var gr = _component_graph(
            sr_at, sc_at, sv_at, e0r, Int(estart[first_raised + 1]) - e0r,
            Int(vstart[first_raised + 1]) - Int(vstart[first_raised]),
        )
        var emb_r = List[Float32]()
        var restarts_r = 0
        _ = _host_solve_raising(gr, dim, seed, emb_r, restarts_r)  # raises the solve's own error again
        raise Error("UMAP spectral solver failed in a host task and not when solved again")
    if any_nonfinite:
        raise Error("UMAP spectral solver returned a non-finite value")
    if any_zero:
        raise Error("UMAP spectral solver returned a zero component")
    _ = len(srows)
    _ = len(scols)
    _ = len(svals)
    host_spectral_post_pass(out, n, dim, seed)
    var msg = String("")
    if n_fallback > 0:
        msg = sc_fallback_message(n_fallback, n_comp)
    return SpectralInitReport(out^, n_comp, n_solved, n_small, n_fallback, max_restarts, msg^)


def host_spectral_initialize_whole(
    coo: CooGraph, n_samples: Int, n_components: Int, seed: UInt64, truncated_svd: Bool = False
) raises -> List[Float32]:
    """THE DEFAULT START's solve on the host (UMAP_SPECTRAL_WHOLE; lane untangle3, 2026-12-09: the statements of
    umap/host/umap_oracle.mojo `host_umap_spectral_initialize` between the graph's COO and the post-pass, moved here
    unchanged with the module): one eigen solve of the whole graph (`oracle_embedding` at cuVS's default tolerance),
    its embedding copied out and its shape checked. The caller runs the post-pass (umap/host/spectral_post_pass_host.mojo).
    Reached from UMAP once per fit's start through spectral/seam_umap_spectral.mojo. `truncated_svd`: init='tswspectral',
    LOBPCG warmed by a truncated SVD (the device's `spectral_initialize_device_coo`)."""
    var res = oracle_embedding[DType.float32](
        coo, n_components + 1, True, True, Float32(1e-5), seed,
        solver=SPECTRAL_SOLVER_TSVD if truncated_svd else SPECTRAL_SOLVER_RAW,
    )
    var n_out = res.n_out
    var embedding = List[Float32]()
    for i in range(len(res.embedding)):
        embedding.append(res.embedding[i])
    if n_out != n_components or len(embedding) != n_samples * n_components:
        raise Error("UMAP spectral solver returned the wrong shape")
    return embedding^
