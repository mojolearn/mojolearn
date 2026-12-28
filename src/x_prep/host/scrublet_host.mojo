# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU column of the doublet detector (lane sc-scrublet-1, 2026-11-28): the stages of
x_prep/scrublet_device.mojo on the host, each a stage of independent items cut into contiguous ranges across the
host cores (`host_parallelize`, the calling thread's floating-point environment), joined before the next stage.
The items are the device's threads and run the same bodies (x_prep/scrublet.mojo), so the words are the device's
at every task count. No accelerator import, so the CPU-only host binding compiles it."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from x_prep.scrublet_table import DB_OP_EMBED, DB_OP_PROJECT, DB_OP_SCORE, DB_OP_FIT, db_ops_check_spans
from x_prep.scrublet import (
    DbF32P, DbI32P, DbU32P, DB_BINS, db_chunks, db_total_dense, db_total_csr, db_pair, db_sum_part, db_target,
    db_scale, db_value_dense, db_colmap_clear, db_colmap_set, db_row_csr, db_mean_part, db_dev_part, db_gene_mean,
    db_gene_std, db_zscore, db_project, db_score, db_minmax_part, db_minmax_fold, db_hist_part, db_hist_fold,
    db_threshold_minimum, db_above_part, db_count_fold, db_call, DbU8P, DB_THRESHOLD_OK,
)


@always_inline
def _f(address: Int) -> DbF32P:
    return DbF32P(unsafe_from_address=address)


@always_inline
def _i(address: Int) -> DbI32P:
    return DbI32P(unsafe_from_address=address)


@always_inline
def _span(c: Int, chunk: Int, items: Int) -> Tuple[Int, Int]:
    var lo = c * chunk
    return (lo, min(lo + chunk, items))


def scrublet_embed_host(x: Int, indptr: Int, indices: Int, genes: Int, z_out: Int, pairs_out: Int, n: Int,
                        genes_all: Int, nnz: Int, csr: Bool, g: Int, m: Int, seed: Int,
                        log_transform: Bool) raises:
    """DB_OP_EMBED on the host, the device's stages in its order."""
    var cells = n + m
    var xp = _f(x)
    var ip = _i(indptr)
    var jp = _i(indices)
    var gp = _i(genes)
    var z = _f(z_out)
    var pairs = _i(pairs_out)
    var tot_words = List[Float32](length=cells, fill=Float32(0))
    var tot = _f(Int(tot_words.unsafe_ptr()))
    var npn = db_chunks(n)
    var sum_words = List[Float32](length=npn, fill=Float32(0))
    var sums = _f(Int(sum_words.unsafe_ptr()))
    var map_words = List[Int32](length=genes_all if csr else 1, fill=Int32(-1))
    var colmap = _i(Int(map_words.unsafe_ptr()))
    var part_words = List[Float32](length=npn * g, fill=Float32(0))
    var parts = _f(Int(part_words.unsafe_ptr()))
    var mean_words = List[Float32](length=g, fill=Float32(0))
    var mean = _f(Int(mean_words.unsafe_ptr()))
    var std_words = List[Float32](length=g, fill=Float32(1))
    var std = _f(Int(std_words.unsafe_ptr()))
    var lt = log_transform
    var s64 = UInt64(seed)
    # the splits below: a value read costs about two operations, one with a logarithm about 40
    # 1. the observed totals
    var t1 = host_predict_task_count_work(n, 2 * (nnz if csr else n * genes_all))
    var c1 = host_predict_chunk(n, t1)

    def totals(c: Int) {imm xp, imm ip, imm tot, imm csr, imm genes_all, imm c1, imm n}:
        var s = _span(c, c1, n)
        for r in range(s[0], s[1]):
            if csr:
                tot.unsafe_store(r, db_total_csr(xp, ip, r))
            else:
                tot.unsafe_store(r, db_total_dense(xp, genes_all, r))

    host_parallelize(totals, t1)
    # 2. the doublets' parents and totals; the observed totals' chunk sums
    var t2 = host_predict_task_count_work(m, 64 * m)
    var c2 = host_predict_chunk(m, t2)

    def doublets(c: Int) {imm s64, imm n, imm pairs, imm tot, imm c2, imm m}:
        var s = _span(c, c2, m)
        for i in range(s[0], s[1]):
            db_pair(s64, n, i, pairs, tot)

    host_parallelize(doublets, t2)
    var tb = host_predict_task_count_work(npn, 2 * n)
    var cb = host_predict_chunk(npn, tb)

    def chunk_sums(c: Int) {imm tot, imm sums, imm n, imm cb, imm npn}:
        var s = _span(c, cb, npn)
        for b in range(s[0], s[1]):
            sums.unsafe_store(b, db_sum_part(tot, n, b))

    host_parallelize(chunk_sums, tb)
    # 3. every cell's factor, then the normalised selected genes
    var target = db_target(sums, npn, n)
    var t3 = host_predict_task_count_work(cells, 32 * cells)  # (a division and a product a cell)
    var c3 = host_predict_chunk(cells, t3)
    var value_work = 40 if lt else 8  # a value of the block: a product, and the logarithm and its division when asked

    def factors(c: Int) {imm tot, imm target, imm c3, imm cells}:
        var s = _span(c, c3, cells)
        for r in range(s[0], s[1]):
            tot.unsafe_store(r, db_scale(target, tot.unsafe_load(r)))

    host_parallelize(factors, t3)
    if csr:
        # the column map: G words of -1 (the list's fill, `db_colmap_clear`'s word), then the selected genes' slots
        var tg = host_predict_task_count_work(g, 4 * g)
        var cg = host_predict_chunk(g, tg)

        def slots(c: Int) {imm colmap, imm gp, imm cg, imm g}:
            var s = _span(c, cg, g)
            for j in range(s[0], s[1]):
                db_colmap_set(colmap, gp, j)

        host_parallelize(slots, tg)
        # a row: its g values made 0 and normalised, and its stored words (a doublet's: two rows') through the column map
        var tr = host_predict_task_count_work(cells, cells * (value_work + 2) * g + 8 * (nnz // max(n, 1) + 1) * (n + 2 * m))
        var cr = host_predict_chunk(cells, tr)

        def rows(c: Int) {imm z, imm xp, imm jp, imm ip, imm colmap, imm g, imm pairs, imm tot, imm n, imm lt,
                          imm cr, imm cells}:
            var s = _span(c, cr, cells)
            for r in range(s[0], s[1]):
                db_row_csr(z, xp, jp, ip, colmap, g, pairs, tot, n, lt, r)

        host_parallelize(rows, tr)
    else:
        var items = cells * g
        var t4 = host_predict_task_count_work(items, value_work * items)
        var c4 = host_predict_chunk(items, t4)

        def values(c: Int) {imm z, imm xp, imm genes_all, imm gp, imm g, imm pairs, imm tot, imm n, imm lt, imm c4,
                            imm items}:
            var s = _span(c, c4, items)
            for t in range(s[0], s[1]):
                z.unsafe_store(t, db_value_dense(xp, genes_all, gp, g, pairs, tot, n, lt, t))

        host_parallelize(values, t4)
    # 5. the observed cells' gene means and deviations, then the z-score of every cell
    var pitems = npn * g
    var t5 = host_predict_task_count_work(pitems, 4 * n * g)
    var c5 = host_predict_chunk(pitems, t5)

    def mean_parts(c: Int) {imm z, imm g, imm n, imm parts, imm c5, imm pitems}:
        var s = _span(c, c5, pitems)
        for t in range(s[0], s[1]):
            parts.unsafe_store(t, db_mean_part(z, g, n, t))

    host_parallelize(mean_parts, t5)
    var t6 = host_predict_task_count_work(g, 4 * pitems)
    var c6 = host_predict_chunk(g, t6)

    def mean_fold(c: Int) {imm parts, imm g, imm npn, imm n, imm mean, imm c6}:
        var s = _span(c, c6, g)
        for j in range(s[0], s[1]):
            mean.unsafe_store(j, db_gene_mean(parts, g, npn, n, j))

    host_parallelize(mean_fold, t6)

    def dev_parts(c: Int) {imm z, imm mean, imm g, imm n, imm parts, imm c5, imm pitems}:
        var s = _span(c, c5, pitems)
        for t in range(s[0], s[1]):
            parts.unsafe_store(t, db_dev_part(z, mean, g, n, t))

    host_parallelize(dev_parts, t5)

    def std_fold(c: Int) {imm parts, imm g, imm npn, imm n, imm std, imm c6}:
        var s = _span(c, c6, g)
        for j in range(s[0], s[1]):
            std.unsafe_store(j, db_gene_std(parts, g, npn, n, j))

    host_parallelize(std_fold, t6)
    var zitems = cells * g
    var t7 = host_predict_task_count_work(zitems, 8 * zitems)
    var c7 = host_predict_chunk(zitems, t7)

    def zscores(c: Int) {imm z, imm mean, imm std, imm g, imm c7, imm zitems}:
        var s = _span(c, c7, zitems)
        for t in range(s[0], s[1]):
            db_zscore(z, mean, std, g, t)

    host_parallelize(zscores, t7)
    # every list above outlives every task that reads it
    _ = tot_words^
    _ = sum_words^
    _ = map_words^
    _ = part_words^
    _ = mean_words^
    _ = std_words^


def scrublet_project_host(z_in: Int, mean_in: Int, comp_in: Int, y_out: Int, cells: Int, g: Int, c: Int) raises:
    """DB_OP_PROJECT on the host."""
    var z = _f(z_in)
    var mean = _f(mean_in)
    var comp = _f(comp_in)
    var y = _f(y_out)
    var items = cells * c
    var tasks = host_predict_task_count_work(items, 2 * items * g)
    var chunk = host_predict_chunk(items, tasks)

    def project(k: Int) {imm z, imm mean, imm comp, imm y, imm g, imm c, imm chunk, imm items}:
        var s = _span(k, chunk, items)
        for t in range(s[0], s[1]):
            y.unsafe_store(t, db_project(z, mean, comp, g, c, t))

    host_parallelize(project, tasks)


def scrublet_score_host(ids_in: Int, scores_out: Int, errors_out: Int, z_out: Int, threshold_io: Int,
                        above_out: Int, predicted_out: Int, n: Int, m: Int, k: Int, kq: Int, automatic: Bool, rho: Float32,
                        se_rho: Float32) raises -> Int:
    """DB_OP_SCORE on the host; the threshold's outcome word."""
    var cells = n + m
    var ids = DbU32P(unsafe_from_address=ids_in)
    var scores = _f(scores_out)
    var errors = _f(errors_out)
    var tasks = host_predict_task_count_work(cells, cells * (4 * kq + 64))
    var chunk = host_predict_chunk(cells, tasks)

    def score(c: Int) {imm ids, imm kq, imm k, imm n, imm m, imm rho, imm se_rho, imm scores, imm errors, imm chunk,
                       imm cells}:
        var s = _span(c, chunk, cells)
        for r in range(s[0], s[1]):
            db_score(ids, kq, k, n, m, rho, se_rho, r, scores, errors)

    host_parallelize(score, tasks)
    var threshold = _f(threshold_io)
    var status = DB_THRESHOLD_OK
    var npm = db_chunks(m)
    var npo = db_chunks(n)
    if automatic:
        var mm_words = List[Float32](length=2 * npm, fill=Float32(0))
        var mm = _f(Int(mm_words.unsafe_ptr()))
        var range_words = List[Float32](length=2, fill=Float32(0))
        var range_p = _f(Int(range_words.unsafe_ptr()))
        var hp_words = List[Int32](length=npm * DB_BINS, fill=Int32(0))
        var hparts = _i(Int(hp_words.unsafe_ptr()))
        var hist_words = List[Int32](length=DB_BINS, fill=Int32(0))
        var hist = _i(Int(hist_words.unsafe_ptr()))
        var h_words = List[Float32](length=DB_BINS, fill=Float32(0))
        var nh_words = List[Float32](length=DB_BINS, fill=Float32(0))
        var two_words = List[Int32](length=2, fill=Int32(0))
        var tm = host_predict_task_count_work(npm, 8 * m)
        var cm = host_predict_chunk(npm, tm)

        def minmax(c: Int) {imm scores, imm n, imm m, imm mm, imm cm, imm npm}:
            var s = _span(c, cm, npm)
            for b in range(s[0], s[1]):
                db_minmax_part(scores, n, m, b, mm)

        host_parallelize(minmax, tm)
        db_minmax_fold(mm, npm, range_p)

        def histogram(c: Int) {imm scores, imm n, imm m, imm range_p, imm hparts, imm cm, imm npm}:
            var s = _span(c, cm, npm)
            for b in range(s[0], s[1]):
                db_hist_part(scores, n, m, range_p, b, hparts)

        host_parallelize(histogram, tm)
        var tk = host_predict_task_count_work(DB_BINS, 2 * DB_BINS * npm)
        var ck = host_predict_chunk(DB_BINS, tk)

        def bins(c: Int) {imm hist, imm hparts, imm npm, imm ck}:
            var s = _span(c, ck, DB_BINS)
            for which in range(s[0], s[1]):
                hist.unsafe_store(which, db_hist_fold(hparts, npm, which))

        host_parallelize(bins, tk)
        status = db_threshold_minimum(hist, range_p, _f(Int(h_words.unsafe_ptr())), _f(Int(nh_words.unsafe_ptr())),
                                      _i(Int(two_words.unsafe_ptr())), threshold)
        _ = mm_words^
        _ = range_words^
        _ = hp_words^
        _ = hist_words^
        _ = h_words^
        _ = nh_words^
        _ = two_words^
    if status != DB_THRESHOLD_OK:
        return status
    var obs_words = List[Int32](length=npo, fill=Int32(0))
    var obs_parts = _i(Int(obs_words.unsafe_ptr()))
    var sim_words = List[Int32](length=npm, fill=Int32(0))
    var sim_parts = _i(Int(sim_words.unsafe_ptr()))
    var sim_scores = _f(scores_out + 4 * n)
    var to = host_predict_task_count_work(npo, 2 * n)
    var co = host_predict_chunk(npo, to)

    def above_obs(c: Int) {imm scores, imm n, imm threshold, imm obs_parts, imm co, imm npo}:
        var s = _span(c, co, npo)
        for b in range(s[0], s[1]):
            obs_parts.unsafe_store(b, db_above_part(scores, n, threshold, b))

    host_parallelize(above_obs, to)
    var ts = host_predict_task_count_work(npm, 2 * m)
    var cs = host_predict_chunk(npm, ts)

    def above_sim(c: Int) {imm sim_scores, imm m, imm threshold, imm sim_parts, imm cs, imm npm}:
        var s = _span(c, cs, npm)
        for b in range(s[0], s[1]):
            sim_parts.unsafe_store(b, db_above_part(sim_scores, m, threshold, b))

    host_parallelize(above_sim, ts)
    var above = _i(above_out)
    above.unsafe_store(0, db_count_fold(obs_parts, npo))
    above.unsafe_store(1, db_count_fold(sim_parts, npm))
    var zv = _f(z_out)
    var predicted = DbU8P(unsafe_from_address=predicted_out)
    var tz = host_predict_task_count_work(n, 16 * n)
    var cz = host_predict_chunk(n, tz)

    def calls(c: Int) {imm scores, imm errors, imm threshold, imm zv, imm predicted, imm cz, imm n}:
        var s = _span(c, cz, n)
        for r in range(s[0], s[1]):
            db_call(scores, errors, threshold, r, zv, predicted)

    host_parallelize(calls, tz)
    _ = obs_words^
    _ = sim_words^
    return status


# ---------------------------------------------------------------- the table entry


def scrublet_ops_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        db_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var value = 0
        if operation == DB_OP_EMBED:
            scrublet_embed_host(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3] != 0, p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6],
                                p[unsafe_offset=7] != 0)
        elif operation == DB_OP_PROJECT:
            scrublet_project_host(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
        elif operation == DB_OP_FIT:
            raise Error("scrublet ops: the CPU column runs the fit as its three host-word operations (DB_OP_FIT is "
                        "the device column's)")
        else:
            var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            value = scrublet_score_host(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4] != 0,
                                        Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct ScrubletOpsHostAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(scrublet_ops_host_v1)


comptime _OPS_SLOT = "MojolearnScrubletOpsHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnScrubletOpsHostFastV1"
# The publisher identity of this image's table (its entry list's address).
comptime SCRUBLET_OPS_HOST_API = SharedSlot[ScrubletOpsHostAPI, _OPS_SLOT]
