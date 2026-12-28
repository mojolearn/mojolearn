# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the doublet detector (lane sc-scrublet-1, 2026-11-28; one call since lane sc-scrublet-2):
one kernel per stage of x_prep/scrublet.mojo, one thread per work item of its body, and the table entry
`scrublet_ops_device_v1` (x_prep/scrublet_table.mojo DB_OP_FIT).

THE WHOLE FIT ON THE DEVICE. One call: X, its CSR index words, the selected genes, the given threshold and the
status word are uploaded once; every stage runs in stream order on the x_prep image's one context
(x_prep/store_slot.mojo `x_prep_ctx`): the embedding, the PCA (the PCA table's PCA_OP_FIT_DEVICE_X over the
observed rows of this call's z buffer), the projection, the k-NN (the neighbors table's NB_OP_SEARCH_DEVICE over
this call's projection, the neighbours left in this call's buffers), the scores, the histogram, the threshold, the
counts and the calls; the results are downloaded once. The threshold's outcome word stays on the device: the
counting and calling kernels read it and do nothing on DB_THRESHOLD_NO_MODES, so no word is read back between
stages. The transfers of one fit are therefore: the input uploads above, the result downloads (pairs, scores,
errors, z, predicted, above, threshold, status), and inside the PCA table's body its own eigen step's download of
the g x g solve and its upload of the fitted c x g components and g mean (decomposition/pca_ops_entry_device.mojo
`pca_fit_device_x_run`: model-sized, independent of the cell count). The CPU column is
x_prep/host/scrublet_host.mojo, the same bodies."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from neighbors.neighbors_entry_table import NeighborsEntryKey, nb_search_device_call
from x_decomp.decomp_entry_table_pca import pca_fit_device_x_call
from x_prep.store_slot import x_prep_ctx
from x_prep.scrublet_table import DB_OP_FIT, db_ops_check_spans, db_pca_entry, db_knn_entry
from x_prep.scrublet import (
    DbF32P, DbI32P, DbU32P, DB_BINS, db_chunks, db_total_dense, db_total_csr, db_pair, db_sum_part, db_target,
    db_scale, db_value_dense, db_colmap_clear, db_colmap_set, db_row_csr, db_mean_part, db_dev_part, db_gene_mean,
    db_gene_std, db_zscore, db_project, db_score, db_minmax_part, db_minmax_fold, db_hist_part, db_hist_fold,
    db_threshold_minimum, db_above_part, db_count_fold, db_call, DbU8P, DB_THRESHOLD_OK,
)

comptime DB_TPB = 256


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    var g = (total + DB_TPB - 1) // DB_TPB
    return g if g > 0 else 1


# ---------------------------------------------------------------- kernels (one thread per item of a body)


def db_total_dense_kernel(x: DbF32P, genes_all: Int32, n: Int32, tot: DbF32P):
    var r = _tid()
    if r < Int(n):
        tot.unsafe_store(r, db_total_dense(x, Int(genes_all), r))


def db_total_csr_kernel(data: DbF32P, indptr: DbI32P, n: Int32, tot: DbF32P):
    var r = _tid()
    if r < Int(n):
        tot.unsafe_store(r, db_total_csr(data, indptr, r))


def db_pair_kernel(seed: UInt64, n: Int32, m: Int32, pairs: DbI32P, tot: DbF32P):
    var i = _tid()
    if i < Int(m):
        db_pair(seed, Int(n), i, pairs, tot)


def db_sum_part_kernel(src: DbF32P, count: Int32, np: Int32, parts: DbF32P):
    var b = _tid()
    if b < Int(np):
        parts.unsafe_store(b, db_sum_part(src, Int(count), b))


def db_target_kernel(parts: DbF32P, np: Int32, n: Int32, target: DbF32P):
    """One thread folds the np chunk sums (a fold over chunks, not cells) into the target word."""
    if _tid() == 0:
        target.unsafe_store(0, db_target(parts, Int(np), Int(n)))


def db_scale_kernel(target: DbF32P, cells: Int32, tot: DbF32P):
    """tot[r] becomes cell r's normalisation factor."""
    var r = _tid()
    if r < Int(cells):
        tot.unsafe_store(r, db_scale(target.unsafe_load(0), tot.unsafe_load(r)))


def db_value_dense_kernel(x: DbF32P, genes_all: Int32, genes: DbI32P, g: Int32, pairs: DbI32P, scale: DbF32P,
                          n: Int32, log_transform: Int32, total: Int32, z: DbF32P):
    var t = _tid()
    if t < Int(total):
        z.unsafe_store(t, db_value_dense(x, Int(genes_all), genes, Int(g), pairs, scale, Int(n),
                                         log_transform != 0, t))


def db_colmap_clear_kernel(colmap: DbI32P, genes_all: Int32):
    var c = _tid()
    if c < Int(genes_all):
        db_colmap_clear(colmap, c)


def db_colmap_set_kernel(colmap: DbI32P, genes: DbI32P, g: Int32):
    var j = _tid()
    if j < Int(g):
        db_colmap_set(colmap, genes, j)


def db_row_csr_kernel(z: DbF32P, data: DbF32P, indices: DbI32P, indptr: DbI32P, colmap: DbI32P, g: Int32,
                      pairs: DbI32P, scale: DbF32P, n: Int32, log_transform: Int32, cells: Int32):
    var r = _tid()
    if r < Int(cells):
        db_row_csr(z, data, indices, indptr, colmap, Int(g), pairs, scale, Int(n), log_transform != 0, r)


def db_mean_part_kernel(z: DbF32P, g: Int32, n: Int32, total: Int32, parts: DbF32P):
    var t = _tid()
    if t < Int(total):
        parts.unsafe_store(t, db_mean_part(z, Int(g), Int(n), t))


def db_mean_fold_kernel(parts: DbF32P, g: Int32, np: Int32, n: Int32, mean: DbF32P):
    var j = _tid()
    if j < Int(g):
        mean.unsafe_store(j, db_gene_mean(parts, Int(g), Int(np), Int(n), j))


def db_dev_part_kernel(z: DbF32P, mean: DbF32P, g: Int32, n: Int32, total: Int32, parts: DbF32P):
    var t = _tid()
    if t < Int(total):
        parts.unsafe_store(t, db_dev_part(z, mean, Int(g), Int(n), t))


def db_std_fold_kernel(parts: DbF32P, g: Int32, np: Int32, n: Int32, std: DbF32P):
    var j = _tid()
    if j < Int(g):
        std.unsafe_store(j, db_gene_std(parts, Int(g), Int(np), Int(n), j))


def db_zscore_kernel(z: DbF32P, mean: DbF32P, std: DbF32P, g: Int32, total: Int32):
    var t = _tid()
    if t < Int(total):
        db_zscore(z, mean, std, Int(g), t)


def db_project_kernel(z: DbF32P, mean: DbF32P, comp: DbF32P, g: Int32, c: Int32, total: Int32, y: DbF32P):
    var t = _tid()
    if t < Int(total):
        y.unsafe_store(t, db_project(z, mean, comp, Int(g), Int(c), t))


def db_score_kernel(ids: DbU32P, kq: Int32, k: Int32, n: Int32, m: Int32, rho: Float32, se_rho: Float32,
                    scores: DbF32P, errors: DbF32P):
    var r = _tid()
    if r < Int(n) + Int(m):
        db_score(ids, Int(kq), Int(k), Int(n), Int(m), rho, se_rho, r, scores, errors)


def db_minmax_part_kernel(scores: DbF32P, n: Int32, m: Int32, np: Int32, parts: DbF32P):
    var b = _tid()
    if b < Int(np):
        db_minmax_part(scores, Int(n), Int(m), b, parts)


def db_range_kernel(parts: DbF32P, np: Int32, range_out: DbF32P):
    """One thread folds the np min / max chunk pairs (a fold over chunks, not cells)."""
    if _tid() == 0:
        db_minmax_fold(parts, Int(np), range_out)


def db_hist_part_kernel(scores: DbF32P, n: Int32, m: Int32, np: Int32, range_in: DbF32P, hparts: DbI32P):
    var b = _tid()
    if b < Int(np):
        db_hist_part(scores, Int(n), Int(m), range_in, b, hparts)


def db_hist_fold_kernel(hparts: DbI32P, np: Int32, hist: DbI32P):
    var k = _tid()
    if k < DB_BINS:
        hist.unsafe_store(k, db_hist_fold(hparts, Int(np), k))


def db_threshold_kernel(hist: DbI32P, range_in: DbF32P, h: DbF32P, nh: DbF32P, first_two: DbI32P,
                        threshold: DbF32P, status: DbI32P):
    """ONE launch of ONE thread over the folded DB_BINS-word histogram (`db_threshold_minimum`): a fixed-size
    serial unit inside a single launch, its cost independent of the number of cells (at most DB_MAX_ITER rounds of
    DB_BINS words). Every pass over cells (the scores, the min / max, the per-chunk histograms) ran in parallel
    before it. It writes the outcome word the later kernels read on the device."""
    if _tid() == 0:
        status.unsafe_store(0, Int32(db_threshold_minimum(hist, range_in, h, nh, first_two, threshold)))


@always_inline
def _db_ok(status: DbI32P) -> Bool:
    """The threshold's outcome word, read on the device: the counting and calling kernels run only on OK."""
    return status.unsafe_load(0) == Int32(DB_THRESHOLD_OK)


def db_above_part_kernel(scores: DbF32P, total: Int32, threshold: DbF32P, np: Int32, parts: DbI32P,
                         status: DbI32P):
    var b = _tid()
    if b < Int(np) and _db_ok(status):
        parts.unsafe_store(b, db_above_part(scores, Int(total), threshold, b))


def db_count_fold_kernel(parts: DbI32P, np_obs: Int32, sim_parts: DbI32P, np_sim: Int32, above: DbI32P,
                         status: DbI32P):
    """One thread folds the chunk counts (a fold over chunks, not cells)."""
    if _tid() == 0 and _db_ok(status):
        above.unsafe_store(0, db_count_fold(parts, Int(np_obs)))
        above.unsafe_store(1, db_count_fold(sim_parts, Int(np_sim)))


def db_call_kernel(scores: DbF32P, errors: DbF32P, threshold: DbF32P, n: Int32, z: DbF32P, predicted: DbU8P,
                   status: DbI32P):
    var r = _tid()
    if r < Int(n) and _db_ok(status):
        db_call(scores, errors, threshold, r, z, predicted)


# ---------------------------------------------------------------- the fit (DB_OP_FIT)


@always_inline
def _f(address: Int) -> DbF32P:
    return DbF32P(unsafe_from_address=address)


@always_inline
def _i(address: Int) -> DbI32P:
    return DbI32P(unsafe_from_address=address)


def scrublet_fit_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                        rho: Float32, se_rho: Float32) raises -> Int:
    """DB_OP_FIT: steps 1 to 9 (x_prep/scrublet.mojo) on the device, every buffer this call's, on the x_prep
    context (module docstring: the transfers). a, p: the layout of x_prep/scrublet_table.mojo; returns the
    threshold's outcome word."""
    var x = a[unsafe_offset=0]
    var indptr = a[unsafe_offset=1]
    var indices = a[unsafe_offset=2]
    var genes = a[unsafe_offset=3]
    var pairs_out = a[unsafe_offset=4]
    var scores_out = a[unsafe_offset=5]
    var errors_out = a[unsafe_offset=6]
    var z_out = a[unsafe_offset=7]
    var threshold_io = a[unsafe_offset=8]
    var above_out = a[unsafe_offset=9]
    var predicted_out = a[unsafe_offset=10]
    var n = p[unsafe_offset=0]
    var genes_all = p[unsafe_offset=1]
    var nnz = p[unsafe_offset=2]
    var csr = p[unsafe_offset=3] != 0
    var g = p[unsafe_offset=4]
    var m = p[unsafe_offset=5]
    var seed = p[unsafe_offset=6]
    var log_transform = p[unsafe_offset=7] != 0
    var c = p[unsafe_offset=8]
    var k = p[unsafe_offset=9]
    var kq = p[unsafe_offset=10]
    var automatic = p[unsafe_offset=11] != 0
    var key = NeighborsEntryKey(p[unsafe_offset=12], p[unsafe_offset=13])
    # the two tables, read once per fit (metadata; refused in the class's words when not published)
    var pca = db_pca_entry(key)
    var knn = db_knn_entry(key)
    var ctx = x_prep_ctx()
    var cells = n + m
    var xw = nnz if csr else n * genes_all
    var dx = ctx.enqueue_create_buffer[DType.float32](max(xw, 1))
    if xw > 0:
        ctx.enqueue_copy(dst_buf=dx, src_ptr=_f(x))
    var dgenes = ctx.enqueue_create_buffer[DType.int32](g)
    ctx.enqueue_copy(dst_buf=dgenes, src_ptr=_i(genes))
    var dptr = ctx.enqueue_create_buffer[DType.int32](n + 1 if csr else 1)
    var didx = ctx.enqueue_create_buffer[DType.int32](max(nnz, 1) if csr else 1)
    var dmap = ctx.enqueue_create_buffer[DType.int32](genes_all if csr else 1)
    if csr:
        ctx.enqueue_copy(dst_buf=dptr, src_ptr=_i(indptr))
        if nnz > 0:
            ctx.enqueue_copy(dst_buf=didx, src_ptr=_i(indices))
    var dtot = ctx.enqueue_create_buffer[DType.float32](cells)
    var dpairs = ctx.enqueue_create_buffer[DType.int32](2 * m)
    var npn = db_chunks(n)
    var dsum = ctx.enqueue_create_buffer[DType.float32](npn)
    var dtarget = ctx.enqueue_create_buffer[DType.float32](1)
    var dz = ctx.enqueue_create_buffer[DType.float32](cells * g)
    var dparts = ctx.enqueue_create_buffer[DType.float32](npn * g)
    var dmean = ctx.enqueue_create_buffer[DType.float32](g)
    var dstd = ctx.enqueue_create_buffer[DType.float32](g)
    var lw = Int32(1 if log_transform else 0)
    # 1. the observed totals
    if csr:
        ctx.enqueue_function[db_total_csr_kernel](dx.unsafe_ptr(), dptr.unsafe_ptr(), Int32(n), dtot.unsafe_ptr(),
                                                  grid_dim=_grid(n), block_dim=DB_TPB)
    else:
        ctx.enqueue_function[db_total_dense_kernel](dx.unsafe_ptr(), Int32(genes_all), Int32(n),
                                                    dtot.unsafe_ptr(), grid_dim=_grid(n), block_dim=DB_TPB)
    # 2. the doublets' parents and totals; the observed totals' chunk sums
    ctx.enqueue_function[db_pair_kernel](UInt64(seed), Int32(n), Int32(m), dpairs.unsafe_ptr(), dtot.unsafe_ptr(),
                                         grid_dim=_grid(m), block_dim=DB_TPB)
    ctx.enqueue_function[db_sum_part_kernel](dtot.unsafe_ptr(), Int32(n), Int32(npn), dsum.unsafe_ptr(),
                                             grid_dim=_grid(npn), block_dim=DB_TPB)
    # 3. every cell's factor (the totals' words are replaced in place), then the normalised selected genes
    ctx.enqueue_function[db_target_kernel](dsum.unsafe_ptr(), Int32(npn), Int32(n), dtarget.unsafe_ptr(), grid_dim=1,
                                           block_dim=1)
    ctx.enqueue_function[db_scale_kernel](dtarget.unsafe_ptr(), Int32(cells), dtot.unsafe_ptr(),
                                          grid_dim=_grid(cells), block_dim=DB_TPB)
    if csr:
        ctx.enqueue_function[db_colmap_clear_kernel](dmap.unsafe_ptr(), Int32(genes_all), grid_dim=_grid(genes_all),
                                                     block_dim=DB_TPB)
        ctx.enqueue_function[db_colmap_set_kernel](dmap.unsafe_ptr(), dgenes.unsafe_ptr(), Int32(g),
                                                   grid_dim=_grid(g), block_dim=DB_TPB)
        ctx.enqueue_function[db_row_csr_kernel](dz.unsafe_ptr(), dx.unsafe_ptr(), didx.unsafe_ptr(),
                                                dptr.unsafe_ptr(), dmap.unsafe_ptr(), Int32(g), dpairs.unsafe_ptr(),
                                                dtot.unsafe_ptr(), Int32(n), lw, Int32(cells),
                                                grid_dim=_grid(cells), block_dim=DB_TPB)
    else:
        ctx.enqueue_function[db_value_dense_kernel](dx.unsafe_ptr(), Int32(genes_all), dgenes.unsafe_ptr(),
                                                    Int32(g), dpairs.unsafe_ptr(), dtot.unsafe_ptr(), Int32(n), lw,
                                                    Int32(cells * g), dz.unsafe_ptr(), grid_dim=_grid(cells * g),
                                                    block_dim=DB_TPB)
    # 5. the observed cells' gene means and deviations, then the z-score of every cell
    ctx.enqueue_function[db_mean_part_kernel](dz.unsafe_ptr(), Int32(g), Int32(n), Int32(npn * g),
                                              dparts.unsafe_ptr(), grid_dim=_grid(npn * g), block_dim=DB_TPB)
    ctx.enqueue_function[db_mean_fold_kernel](dparts.unsafe_ptr(), Int32(g), Int32(npn), Int32(n),
                                              dmean.unsafe_ptr(), grid_dim=_grid(g), block_dim=DB_TPB)
    ctx.enqueue_function[db_dev_part_kernel](dz.unsafe_ptr(), dmean.unsafe_ptr(), Int32(g), Int32(n),
                                             Int32(npn * g), dparts.unsafe_ptr(), grid_dim=_grid(npn * g),
                                             block_dim=DB_TPB)
    ctx.enqueue_function[db_std_fold_kernel](dparts.unsafe_ptr(), Int32(g), Int32(npn), Int32(n), dstd.unsafe_ptr(),
                                             grid_dim=_grid(g), block_dim=DB_TPB)
    ctx.enqueue_function[db_zscore_kernel](dz.unsafe_ptr(), dmean.unsafe_ptr(), dstd.unsafe_ptr(), Int32(g),
                                           Int32(cells * g), grid_dim=_grid(cells * g), block_dim=DB_TPB)
    # 6. the PCA on the observed cells (the first n rows of z), every component kept, on this context: the PCA
    # table's device-view op reads z in place and writes the fitted components and mean into these buffers
    var dcomp = ctx.enqueue_create_buffer[DType.float32](c * g)
    var dpmean = ctx.enqueue_create_buffer[DType.float32](g)
    _ = pca_fit_device_x_call(pca, Int(dz.unsafe_ptr()), Int(dcomp.unsafe_ptr()), Int(dpmean.unsafe_ptr()), n, g, c)
    #    every cell projected with the fitted mean and components
    var dy = ctx.enqueue_create_buffer[DType.float32](cells * c)
    ctx.enqueue_function[db_project_kernel](dz.unsafe_ptr(), dpmean.unsafe_ptr(), dcomp.unsafe_ptr(), Int32(g),
                                            Int32(c), Int32(cells * c), dy.unsafe_ptr(), grid_dim=_grid(cells * c),
                                            block_dim=DB_TPB)
    # 7. the exact squared-euclidean k-NN of all N cells against all N (kq = k_adj + 1, the cell itself among
    # them), the neighbours left in this call's buffers
    var ddist = ctx.enqueue_create_buffer[DType.float32](cells * kq)
    var dids = ctx.enqueue_create_buffer[DType.uint32](cells * kq)
    _ = nb_search_device_call(knn, Int(dy.unsafe_ptr()), Int(dy.unsafe_ptr()), Int(ddist.unsafe_ptr()),
                              Int(dids.unsafe_ptr()), cells, cells, c, kq, False)
    # the parents' download is queued here; the score stages' one synchronize drains it with the results
    ctx.enqueue_copy(dst_ptr=_i(pairs_out), src_buf=dpairs)
    # 8, 9. the scores, the threshold (given: uploaded; automatic: on the device) and the calls
    var status = scrublet_score_stages(ctx, dids, scores_out, errors_out, z_out, threshold_io, above_out,
                                       predicted_out, n, m, k, kq, automatic, rho, se_rho)
    # every buffer above outlives every launch and copy (the score stages' synchronize drained the queue)
    _ = dx^
    _ = dgenes^
    _ = dptr^
    _ = didx^
    _ = dmap^
    _ = dtot^
    _ = dpairs^
    _ = dsum^
    _ = dtarget^
    _ = dz^
    _ = dparts^
    _ = dmean^
    _ = dstd^
    _ = dcomp^
    _ = dpmean^
    _ = dy^
    _ = ddist^
    _ = dids^
    return status


def scrublet_score_stages(ctx: DeviceContext, mut dids: DeviceBuffer[DType.uint32], scores_out: Int, errors_out: Int,
                          z_out: Int, threshold_io: Int, above_out: Int, predicted_out: Int, n: Int, m: Int, k: Int,
                          kq: Int, automatic: Bool, rho: Float32, se_rho: Float32) raises -> Int:
    """Steps 8 and 9 (x_prep/scrublet.mojo) over the neighbours `dids` (N x kq, on `ctx`): the given threshold and
    the status word are uploaded, the outcome word stays on the device (the counting and calling kernels read it),
    and every result with the outcome word is downloaded at the end, one synchronize. Returns the outcome word."""
    var cells = n + m
    var status_in: List[Int32] = [Int32(DB_THRESHOLD_OK)]
    var status_out = List[Int32](length=1, fill=Int32(DB_THRESHOLD_OK))
    var dscores = ctx.enqueue_create_buffer[DType.float32](cells)
    var derrors = ctx.enqueue_create_buffer[DType.float32](cells)
    var dzv = ctx.enqueue_create_buffer[DType.float32](n)
    var dpred = ctx.enqueue_create_buffer[DType.uint8](n)
    var dthr = ctx.enqueue_create_buffer[DType.float32](1)
    var dstatus = ctx.enqueue_create_buffer[DType.int32](1)
    var npm = db_chunks(m)
    var npo = db_chunks(n)
    var dmm = ctx.enqueue_create_buffer[DType.float32](2 * npm)
    var drange = ctx.enqueue_create_buffer[DType.float32](2)
    var dhparts = ctx.enqueue_create_buffer[DType.int32](npm * DB_BINS)
    var dhist = ctx.enqueue_create_buffer[DType.int32](DB_BINS)
    var dh = ctx.enqueue_create_buffer[DType.float32](DB_BINS)
    var dnh = ctx.enqueue_create_buffer[DType.float32](DB_BINS)
    var dtwo = ctx.enqueue_create_buffer[DType.int32](2)
    var dcount_obs = ctx.enqueue_create_buffer[DType.int32](npo)
    var dcount_sim = ctx.enqueue_create_buffer[DType.int32](npm)
    var dabove = ctx.enqueue_create_buffer[DType.int32](2)
    # the simulated cells' scores: words n .. n + m of the scores (a view, held named for the launches)
    var dsim = dscores.create_sub_buffer[DType.float32](n, m)
    # the inputs of these stages: the outcome word OK and the threshold word (the given value; overwritten on the
    # device by the automatic threshold)
    ctx.enqueue_copy(dst_buf=dstatus, src_ptr=_i(Int(status_in.unsafe_ptr())))
    ctx.enqueue_copy(dst_buf=dthr, src_ptr=_f(threshold_io))
    ctx.enqueue_function[db_score_kernel](dids.unsafe_ptr(), Int32(kq), Int32(k), Int32(n), Int32(m), rho, se_rho,
                                          dscores.unsafe_ptr(), derrors.unsafe_ptr(), grid_dim=_grid(cells),
                                          block_dim=DB_TPB)
    if automatic:
        ctx.enqueue_function[db_minmax_part_kernel](dscores.unsafe_ptr(), Int32(n), Int32(m), Int32(npm),
                                                    dmm.unsafe_ptr(), grid_dim=_grid(npm), block_dim=DB_TPB)
        ctx.enqueue_function[db_range_kernel](dmm.unsafe_ptr(), Int32(npm), drange.unsafe_ptr(), grid_dim=1,
                                              block_dim=1)
        ctx.enqueue_function[db_hist_part_kernel](dscores.unsafe_ptr(), Int32(n), Int32(m), Int32(npm),
                                                  drange.unsafe_ptr(), dhparts.unsafe_ptr(), grid_dim=_grid(npm),
                                                  block_dim=DB_TPB)
        ctx.enqueue_function[db_hist_fold_kernel](dhparts.unsafe_ptr(), Int32(npm), dhist.unsafe_ptr(),
                                                  grid_dim=_grid(DB_BINS), block_dim=DB_TPB)
        ctx.enqueue_function[db_threshold_kernel](dhist.unsafe_ptr(), drange.unsafe_ptr(), dh.unsafe_ptr(),
                                                  dnh.unsafe_ptr(), dtwo.unsafe_ptr(), dthr.unsafe_ptr(),
                                                  dstatus.unsafe_ptr(), grid_dim=1, block_dim=1)
    # the counts and the calls: each kernel reads the outcome word on the device and does nothing unless it is OK
    ctx.enqueue_function[db_above_part_kernel](dscores.unsafe_ptr(), Int32(n), dthr.unsafe_ptr(), Int32(npo),
                                               dcount_obs.unsafe_ptr(), dstatus.unsafe_ptr(), grid_dim=_grid(npo),
                                               block_dim=DB_TPB)
    ctx.enqueue_function[db_above_part_kernel](dsim.unsafe_ptr(), Int32(m), dthr.unsafe_ptr(), Int32(npm),
                                               dcount_sim.unsafe_ptr(), dstatus.unsafe_ptr(), grid_dim=_grid(npm),
                                               block_dim=DB_TPB)
    ctx.enqueue_function[db_count_fold_kernel](dcount_obs.unsafe_ptr(), Int32(npo), dcount_sim.unsafe_ptr(),
                                               Int32(npm), dabove.unsafe_ptr(), dstatus.unsafe_ptr(), grid_dim=1,
                                               block_dim=1)
    ctx.enqueue_function[db_call_kernel](dscores.unsafe_ptr(), derrors.unsafe_ptr(), dthr.unsafe_ptr(),
                                         Int32(n), dzv.unsafe_ptr(), dpred.unsafe_ptr(), dstatus.unsafe_ptr(),
                                         grid_dim=_grid(n), block_dim=DB_TPB)
    # the results, one synchronize (on DB_THRESHOLD_NO_MODES the words of z, predicted and above are unspecified:
    # the door refuses the fit and reads none of them)
    ctx.enqueue_copy(dst_ptr=_f(z_out), src_buf=dzv)
    ctx.enqueue_copy(dst_ptr=DbU8P(unsafe_from_address=predicted_out), src_buf=dpred)
    ctx.enqueue_copy(dst_ptr=_i(above_out), src_buf=dabove)
    ctx.enqueue_copy(dst_ptr=_f(threshold_io), src_buf=dthr)
    ctx.enqueue_copy(dst_ptr=_f(scores_out), src_buf=dscores)
    ctx.enqueue_copy(dst_ptr=_f(errors_out), src_buf=derrors)
    ctx.enqueue_copy(dst_ptr=_i(Int(status_out.unsafe_ptr())), src_buf=dstatus)
    ctx.synchronize()
    var status = Int(status_out[0])
    _ = status_in^
    _ = status_out^
    _ = dids.unsafe_ptr()  # the caller's neighbours outlive the score launch
    _ = dscores^
    _ = derrors^
    _ = dzv^
    _ = dpred^
    _ = dthr^
    _ = dstatus^
    _ = dsim^
    _ = dmm^
    _ = drange^
    _ = dhparts^
    _ = dhist^
    _ = dh^
    _ = dnh^
    _ = dtwo^
    _ = dcount_obs^
    _ = dcount_sim^
    _ = dabove^
    return status


# ---------------------------------------------------------------- the table entry


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def scrublet_ops_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _scrublet_ops_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _scrublet_ops_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                           context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        db_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        if operation != DB_OP_FIT:
            raise Error("scrublet ops: the device column runs the whole fit as DB_OP_FIT (operation "
                        + String(operation) + " is the CPU column's host-word form)")
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var value = scrublet_fit_device(a, p, Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct ScrubletOpsDeviceAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(scrublet_ops_device_v1)


comptime _OPS_SLOT = "MojolearnScrubletOpsDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnScrubletOpsDeviceFastV1"
# The publisher identity of this image's table (its entry list's address).
comptime SCRUBLET_OPS_DEVICE_API = SharedSlot[ScrubletOpsDeviceAPI, _OPS_SLOT]
