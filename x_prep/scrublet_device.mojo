# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the doublet detector (lane sc-scrublet-1, 2026-11-28): one kernel per stage of
x_prep/scrublet.mojo, one thread per work item of its body, and the table entry `scrublet_ops_device_v1`
(x_prep/scrublet_table.mojo layouts). Each operation uploads its inputs once, runs its stages in stream order on
the x_prep image's one context (x_prep/store_slot.mojo `x_prep_ctx`) and downloads its outputs once. No host step
between the stages: the host only plans sizes and reads the downloaded results. The CPU column is
x_prep/host/scrublet_host.mojo, the same bodies."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from x_prep.store_slot import x_prep_ctx
from x_prep.scrublet_table import DB_OP_EMBED, DB_OP_PROJECT, DB_OP_SCORE, db_ops_check_spans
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
    """One thread: `db_threshold_minimum` is serial by nature over DB_BINS words (its docstring)."""
    if _tid() == 0:
        status.unsafe_store(0, Int32(db_threshold_minimum(hist, range_in, h, nh, first_two, threshold)))


def db_above_part_kernel(scores: DbF32P, total: Int32, threshold: DbF32P, np: Int32, parts: DbI32P):
    var b = _tid()
    if b < Int(np):
        parts.unsafe_store(b, db_above_part(scores, Int(total), threshold, b))


def db_count_fold_kernel(parts: DbI32P, np_obs: Int32, sim_parts: DbI32P, np_sim: Int32, above: DbI32P):
    """One thread folds the chunk counts (a fold over chunks, not cells)."""
    if _tid() == 0:
        above.unsafe_store(0, db_count_fold(parts, Int(np_obs)))
        above.unsafe_store(1, db_count_fold(sim_parts, Int(np_sim)))


def db_call_kernel(scores: DbF32P, errors: DbF32P, threshold: DbF32P, n: Int32, z: DbF32P, predicted: DbU8P):
    var r = _tid()
    if r < Int(n):
        db_call(scores, errors, threshold, r, z, predicted)


# ---------------------------------------------------------------- the three operations


@always_inline
def _f(address: Int) -> DbF32P:
    return DbF32P(unsafe_from_address=address)


@always_inline
def _i(address: Int) -> DbI32P:
    return DbI32P(unsafe_from_address=address)


def scrublet_embed_device(x: Int, indptr: Int, indices: Int, genes: Int, z_out: Int, pairs_out: Int, n: Int,
                          genes_all: Int, nnz: Int, csr: Bool, g: Int, m: Int, seed: Int,
                          log_transform: Bool) raises:
    """DB_OP_EMBED: steps 1 to 5 (x_prep/scrublet.mojo) into the caller's z (N x g) and pairs (2m)."""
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
    ctx.enqueue_copy(dst_ptr=_f(z_out), src_buf=dz)
    ctx.enqueue_copy(dst_ptr=_i(pairs_out), src_buf=dpairs)
    ctx.synchronize()
    # every buffer above outlives every launch and copy (the synchronize drains the queue)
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


def scrublet_project_device(z: Int, mean: Int, comp: Int, y_out: Int, cells: Int, g: Int, c: Int) raises:
    """DB_OP_PROJECT: every cell's PCA coordinates into the caller's y (N x c)."""
    var ctx = x_prep_ctx()
    var dz = ctx.enqueue_create_buffer[DType.float32](cells * g)
    ctx.enqueue_copy(dst_buf=dz, src_ptr=_f(z))
    var dmean = ctx.enqueue_create_buffer[DType.float32](g)
    ctx.enqueue_copy(dst_buf=dmean, src_ptr=_f(mean))
    var dcomp = ctx.enqueue_create_buffer[DType.float32](c * g)
    ctx.enqueue_copy(dst_buf=dcomp, src_ptr=_f(comp))
    var dy = ctx.enqueue_create_buffer[DType.float32](cells * c)
    ctx.enqueue_function[db_project_kernel](dz.unsafe_ptr(), dmean.unsafe_ptr(), dcomp.unsafe_ptr(), Int32(g),
                                            Int32(c), Int32(cells * c), dy.unsafe_ptr(), grid_dim=_grid(cells * c),
                                            block_dim=DB_TPB)
    ctx.enqueue_copy(dst_ptr=_f(y_out), src_buf=dy)
    ctx.synchronize()
    _ = dz^
    _ = dmean^
    _ = dcomp^
    _ = dy^


def scrublet_score_device(ids: Int, scores_out: Int, errors_out: Int, z_out: Int, threshold_io: Int, above_out: Int,
                          predicted_out: Int, n: Int, m: Int, k: Int, kq: Int, automatic: Bool, rho: Float32,
                          se_rho: Float32) raises -> Int:
    """DB_OP_SCORE: steps 8 and 9 (x_prep/scrublet.mojo); the threshold's outcome word."""
    var ctx = x_prep_ctx()
    var cells = n + m
    var dids = ctx.enqueue_create_buffer[DType.uint32](cells * kq)
    ctx.enqueue_copy(dst_buf=dids, src_ptr=DbU32P(unsafe_from_address=ids))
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
    ctx.enqueue_function[db_score_kernel](dids.unsafe_ptr(), Int32(kq), Int32(k), Int32(n), Int32(m), rho, se_rho,
                                          dscores.unsafe_ptr(), derrors.unsafe_ptr(), grid_dim=_grid(cells),
                                          block_dim=DB_TPB)
    var status = DB_THRESHOLD_OK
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
        # the outcome word decides whether the counting stages run: one read of one word
        var word = List[Int32](length=1, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=_i(Int(word.unsafe_ptr())), src_buf=dstatus)
        ctx.synchronize()
        status = Int(word[0])
        _ = word^
    else:
        ctx.enqueue_copy(dst_buf=dthr, src_ptr=_f(threshold_io))
    if status == DB_THRESHOLD_OK:
        ctx.enqueue_function[db_above_part_kernel](dscores.unsafe_ptr(), Int32(n), dthr.unsafe_ptr(), Int32(npo),
                                                   dcount_obs.unsafe_ptr(), grid_dim=_grid(npo), block_dim=DB_TPB)
        ctx.enqueue_function[db_above_part_kernel](dsim.unsafe_ptr(), Int32(m), dthr.unsafe_ptr(), Int32(npm),
                                                   dcount_sim.unsafe_ptr(), grid_dim=_grid(npm), block_dim=DB_TPB)
        ctx.enqueue_function[db_count_fold_kernel](dcount_obs.unsafe_ptr(), Int32(npo), dcount_sim.unsafe_ptr(),
                                                   Int32(npm), dabove.unsafe_ptr(), grid_dim=1, block_dim=1)
        ctx.enqueue_function[db_call_kernel](dscores.unsafe_ptr(), derrors.unsafe_ptr(), dthr.unsafe_ptr(),
                                             Int32(n), dzv.unsafe_ptr(), dpred.unsafe_ptr(), grid_dim=_grid(n),
                                             block_dim=DB_TPB)
        ctx.enqueue_copy(dst_ptr=_f(z_out), src_buf=dzv)
        ctx.enqueue_copy(dst_ptr=DbU8P(unsafe_from_address=predicted_out), src_buf=dpred)
        ctx.enqueue_copy(dst_ptr=_i(above_out), src_buf=dabove)
        ctx.enqueue_copy(dst_ptr=_f(threshold_io), src_buf=dthr)
    ctx.enqueue_copy(dst_ptr=_f(scores_out), src_buf=dscores)
    ctx.enqueue_copy(dst_ptr=_f(errors_out), src_buf=derrors)
    ctx.synchronize()
    _ = dids^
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


def scrublet_ops_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                           context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        db_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var value = 0
        if operation == DB_OP_EMBED:
            scrublet_embed_device(a[0], a[1], a[2], a[3], a[4], a[5], p[0], p[1], p[2], p[3] != 0, p[4], p[5], p[6],
                                  p[7] != 0)
        elif operation == DB_OP_PROJECT:
            scrublet_project_device(a[0], a[1], a[2], a[3], p[0], p[1], p[2])
        else:
            var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            value = scrublet_score_device(a[0], a[1], a[2], a[3], a[4], a[5], a[6], p[0], p[1], p[2], p[3], p[4] != 0,
                                          Float32(f[0]), Float32(f[1]))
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
