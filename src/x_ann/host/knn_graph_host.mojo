# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU column of the public all-rows k-NN graph (`mojolearn.knn_graph`,
lane sc-ann-1, 2026-11-28): the exact graph (`cagra_host.knn_rows_host`, the
cell's words) or the IVF graph of `x_ann/cagra_fast_knn.mojo::ivf_graph_enqueue`
with the same arithmetic, step for step, so the CPU column holds the GPU
columns' bits under IDENTICAL:

  * every distance is `tsne_core.ts_sqdist2` (the exact graph's chain);
  * the k-means sample and seeds are the stride rows shifted by the plan's
    offset; each of IVFG_ITERS Lloyd steps assigns every sample to its
    nearest centroid under (distance, index), then each centroid becomes the
    flushed sum of its samples in ascending sample order (the device's stable
    sort order) over one `identical_div`; an empty list keeps its centroid;
  * every row goes to its nearest centroid; a list's rows are ascending (the
    stable sort); a list's probe set is itself and its n_probes - 1 nearest
    other lists by centroid under (distance, index);
  * a row's neighbors are the k nearest other rows of its probe pool under
    (distance, index): the selection is a function of the candidate SET, so
    the device's offer order does not matter.
Parallel: every sample, row and list is its own unit (`ann_tasks`), and the
stable placement of rows into lists is the split counting sort of
core/sparse_coo_csr_impl.mojo (`_kg_buckets`)."""

from checks.numerics import ftz, identical_div, identical_sqrt
from x_ann.tsne_core import F32P, I32P, ts_sqdist2, ts_knn_offer
from x_ann.host.ann_host_cells import ann_span, ann_task_count, ann_tasks
from x_ann.host.cagra_host import knn_rows_host
from x_ann.host.ivf_pq_host import fp, ip
from core.sparse_coo_csr_impl import sparse_coo_to_csr
from x_ann.knn_graph_plan import KnnGraphPlan, KG_METHOD_EXACT, KG_METHOD_IVF, IVFG_SAMPLE, IVFG_ITERS


def _kg_nearest(q: F32P, nq: Int, c: F32P, nc: Int, d: Int, mut lab: List[Int32]):
    """lab[i] = the nearest row of c to row i of q under (distance, index)."""
    var lp = ip(lab)
    var tasks = ann_task_count(nq, nc * d)

    def task(t: Int) {imm}:
        var span = ann_span(t, tasks, nq)
        for i in range(span[0], span[1]):
            var best = 0
            var bd = ts_sqdist2(q, i, c, 0, d)
            for j in range(1, nc):
                var dv = ts_sqdist2(q, i, c, j, d)
                if dv < bd:
                    bd = dv
                    best = j
            lp.unsafe_store(i, Int32(best))

    ann_tasks(task, tasks)


def _kg_buckets_serial(lab: List[Int32], n: Int, nlist: Int, mut start: List[Int], mut members: List[Int]):
    """`_kg_buckets` as one serial counting placement: the form it had, kept
    for the inputs the split form does not take (no rows)."""
    for c in range(nlist + 1):  # driver-loop: over lists (clear the counts)
        start[c] = 0
    for i in range(n):  # the counting pass of a stable placement
        start[Int(lab[i]) + 1] += 1
    for c in range(nlist):  # the prefix scan of the counts
        start[c + 1] += start[c]
    var fill = List[Int](length=nlist, fill=0)
    for i in range(n):  # the stable scatter (rows ascending in each list)
        var c = Int(lab[i])
        members[start[c] + fill[c]] = i
        fill[c] += 1


struct KgBucketWords(Movable):
    """`_kg_buckets`' 32-bit words, made ONCE per graph and reused by every
    placement (lane zero-cost-existing-1, 2026-11-28: each of the IVFG_ITERS
    Lloyd steps and the final placement allocated the three lists and
    rewrote the same 0 .. n - 1 index pass). `idx` holds 0 .. cap - 1 (the
    column words of the counting sort, the same for every placement);
    `sparse_coo_to_csr` overwrites every offset and member word it reports,
    so the reused lists need no clearing."""
    var idx: List[Int32]
    var start32: List[Int32]
    var members32: List[Int32]

    def __init__(out self, cap: Int, nlist: Int):
        self.idx = List[Int32](length=max(cap, 1), fill=Int32(0))
        self.start32 = List[Int32](length=nlist + 1, fill=Int32(0))
        self.members32 = List[Int32](length=max(cap, 1), fill=Int32(0))
        var xp = ip(self.idx)
        var tasks = ann_task_count(cap, 1)

        def iota(t: Int) {imm}:
            var span = ann_span(t, tasks, cap)
            for i in range(span[0], span[1]):  # this task's rows
                xp.unsafe_store(i, Int32(i))

        ann_tasks(iota, tasks)
        _ = len(self.idx)


def _kg_buckets(lab: List[Int32], n: Int, nlist: Int, mut start: List[Int], mut members: List[Int],
                mut words: KgBucketWords):
    """The stable placement of 0..n-1 by label: list c's members are
    members[start[c] : start[c + 1]], ascending. SPLIT ACROSS THE HOST CORES
    (lane sc-hotpath-fix-1, 2026-11-28; before, one serial counting pass and
    one serial scatter over the rows): core/sparse_coo_csr_impl.mojo's stable
    counting sort with the label as its row key and the row index as its
    column (per-task counts, their prefix over the tasks, a scatter per task:
    the same members in the same order), then the offsets and members widened
    to the callers' words, each over its own tasks. `words`: the 32-bit
    words and the index column, made once by the caller (n <= its cap)."""
    if n < 1 or nlist < 1:
        _kg_buckets_serial(lab, n, nlist, start, members)
        return
    var sp32 = ip(words.start32)
    var mp32 = ip(words.members32)
    var sp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(start.unsafe_ptr()))
    var mp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(members.unsafe_ptr()))
    var tasks = ann_task_count(n, 1)
    if sparse_coo_to_csr(
        nlist, n, n, Int(lab.unsafe_ptr()), Int(words.idx.unsafe_ptr()), 0,
        Int(words.start32.unsafe_ptr()), Int(words.members32.unsafe_ptr()), 0,
    ) != 0:
        # a label outside [0, nlist): not reachable from `_kg_nearest`; the serial form's words
        _kg_buckets_serial(lab, n, nlist, start, members)
        return

    def widen(t: Int) {imm}:
        var span = ann_span(t, tasks, n)
        for i in range(span[0], span[1]):  # this task's member slots
            mp.unsafe_store(i, Int(mp32.unsafe_load(i)))

    ann_tasks(widen, tasks)
    var ltasks = ann_task_count(nlist + 1, 1)

    def offsets(t: Int) {imm}:
        var span = ann_span(t, ltasks, nlist + 1)
        for c in range(span[0], span[1]):  # this task's list offsets
            sp.unsafe_store(c, Int(sp32.unsafe_load(c)))

    ann_tasks(offsets, ltasks)
    _ = len(words.idx)  # the lists the tasks read through pointers outlive them
    _ = len(words.start32)
    _ = len(words.members32)
    _ = len(start)
    _ = len(members)


def _kg_lloyd(xs: F32P, ns: Int, d: Int, mut cent: List[Float32], nlist: Int, start: List[Int],
              members: List[Int]):
    """Each centroid with members: their flushed sum in member order over one
    `identical_div` (the device's `cg_lloyd_update_kernel`)."""
    var cp = fp(cent)
    var sp = start.unsafe_ptr()
    var mp = members.unsafe_ptr()
    var tasks = ann_task_count(nlist, (ns // nlist + 1) * d)

    def task(t: Int) {imm}:
        var span = ann_span(t, tasks, nlist)
        for c in range(span[0], span[1]):
            var lo = sp[unsafe_offset=c]
            var hi = sp[unsafe_offset=c + 1]
            if hi > lo:
                var cnt = Float32(hi - lo)
                for f in range(d):
                    var acc = Float32(0.0)
                    for m in range(lo, hi):
                        acc = ftz(acc + ftz(xs.unsafe_load(mp[unsafe_offset=m] * d + f)))
                    cp.unsafe_store(c * d + f, identical_div(acc, cnt))

    ann_tasks(task, tasks)
    _ = start.unsafe_ptr()
    _ = members.unsafe_ptr()


def _kg_stride(x: F32P, n: Int, d: Int, m: Int, off: Int, mut dst: List[Float32]):
    """dst row r = x row ((r n) / m + off) mod n (`cg_gather_stride_kernel`,
    `cg_gather_stride_off_kernel`: the same rows). One task per span of
    sample rows (lane sc-hotpath-fix-1: a serial loop over the rows before)."""
    var dp = fp(dst)
    var tasks = ann_task_count(m, d)

    def task(t: Int) {imm}:
        var span = ann_span(t, tasks, m)
        for r in range(span[0], span[1]):  # this task's sample rows (a copy)
            var row = ((r * n) // m + off) % n
            for c in range(d):
                dp.unsafe_store(r * d + c, x.unsafe_load(row * d + c))

    ann_tasks(task, tasks)
    _ = len(dst)


def ivf_graph_host(x: F32P, n: Int, d: Int, k: Int, nlist: Int, n_probes: Int, seed_off: Int,
                   nn_d: F32P, nn_i: I32P) raises -> Bool:
    """`ivf_graph_enqueue` on the CPU: the same graph words. False (nothing
    written) when a probe pool holds fewer than k + 1 rows."""
    if nlist < 1 or n_probes < 1 or n_probes > nlist or nlist > n or k < 1 or k >= n:
        raise Error("IVF graph: need 1 <= n_probes <= n_lists <= n_samples and 1 <= k < n_samples")
    var ns = nlist * IVFG_SAMPLE
    if ns > n:
        ns = n
    var off = seed_off % n
    var xs = List[Float32](length=ns * d, fill=Float32(0.0))
    var cent = List[Float32](length=nlist * d, fill=Float32(0.0))
    _kg_stride(x, n, d, ns, off, xs)
    _kg_stride(x, n, d, nlist, off, cent)
    var big = n if n > ns else ns
    var lab = List[Int32](length=big, fill=Int32(0))
    var start = List[Int](length=nlist + 1, fill=0)
    var members = List[Int](length=big, fill=0)
    # the placements' 32-bit words and index column, once for all of them
    var words = KgBucketWords(big, nlist)
    for _ in range(IVFG_ITERS):  # driver-loop: over Lloyd iterations
        _kg_nearest(fp(xs), ns, fp(cent), nlist, d, lab)
        _kg_buckets(lab, ns, nlist, start, members, words)
        _kg_lloyd(fp(xs), ns, d, cent, nlist, start, members)
    # every row to its list
    _kg_nearest(x, n, fp(cent), nlist, d, lab)
    _kg_buckets(lab, n, nlist, start, members, words)
    # probe sets: itself, then its n_probes - 1 nearest other lists
    var pm1 = n_probes - 1
    var probes = List[Int32](length=nlist * n_probes, fill=Int32(0))
    var cnd = List[Float32](length=nlist * pm1 + 1, fill=Float32(0.0))
    var cni = List[Int32](length=nlist * pm1 + 1, fill=Int32(0))
    var pp = ip(probes)
    var cdp = fp(cnd)
    var cip = ip(cni)
    var ctp = fp(cent)
    var lt = ann_task_count(nlist, nlist * d)

    def probe_task(t: Int) {imm}:
        var span = ann_span(t, lt, nlist)
        for c in range(span[0], span[1]):
            pp.unsafe_store(c * n_probes, Int32(c))
            var filled = 0
            if pm1 > 0:
                for o in range(nlist):
                    if o == c:
                        continue
                    filled = ts_knn_offer(ts_sqdist2(ctp, c, ctp, o, d), o, c * pm1, pm1, filled, cdp, cip)
                for t2 in range(pm1):
                    pp.unsafe_store(c * n_probes + 1 + t2, cip.unsafe_load(c * pm1 + t2))

    ann_tasks(probe_task, lt)
    for c in range(nlist):  # driver-loop: over lists (the pool-size refusal)
        var pool = 0
        for t in range(n_probes):
            var p = Int(probes[c * n_probes + t])
            pool += start[p + 1] - start[p]
        if pool < k + 1:
            return False
    # the graph: each row against its list's probe pool
    var sp = start.unsafe_ptr()
    var mp = members.unsafe_ptr()
    var lp = lab.unsafe_ptr()
    var rt = ann_task_count(n, n_probes * (n // nlist + 1) * d)

    def row_task(t: Int) {imm}:
        var span = ann_span(t, rt, n)
        for i in range(span[0], span[1]):
            var c = Int(lp[unsafe_offset=i])
            var base = i * k
            var filled = 0
            for t2 in range(n_probes):
                var p = Int(pp.unsafe_load(c * n_probes + t2))
                for m in range(sp[unsafe_offset=p], sp[unsafe_offset=p + 1]):
                    var j = mp[unsafe_offset=m]
                    if j == i:
                        continue
                    filled = ts_knn_offer(ts_sqdist2(x, i, x, j, d), j, base, k, filled, nn_d, nn_i)

    ann_tasks(row_task, rt)
    _ = start^
    _ = members^
    _ = lab^
    _ = probes^
    _ = cnd^
    _ = cni^
    _ = cent^
    _ = xs^
    return True


def knn_graph_host(x: F32P, n: Int, d: Int, k: Int, plan: KnnGraphPlan, nn_d: F32P, nn_i: I32P,
                   root: Bool) raises -> Int:
    """The planned graph into the caller's n x k arrays; the method run
    (KG_METHOD_IVF, or KG_METHOD_EXACT when asked, planned or refused by a
    short probe pool). `root`: the euclidean roots of the kept squared
    distances (`identical_sqrt`, as the device's root pass)."""
    var used = KG_METHOD_EXACT
    if plan.method == KG_METHOD_IVF:
        if ivf_graph_host(x, n, d, k, plan.n_lists, plan.n_probes, plan.seed_off, nn_d, nn_i):
            used = KG_METHOD_IVF
    if used == KG_METHOD_EXACT:
        knn_rows_host(x, n, d, k, nn_d, nn_i)
    if root:
        var total = n * k
        var tasks = ann_task_count(total, 8)

        def root_task(t: Int) {imm}:
            var span = ann_span(t, tasks, total)
            for e in range(span[0], span[1]):
                nn_d.unsafe_store(e, identical_sqrt(nn_d.unsafe_load(e)))

        ann_tasks(root_task, tasks)
    return used
