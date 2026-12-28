# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""lane/apple-fast-s-linalg (2026-10-04): FAST + Apple speed candidates for
the kit's device routes. Python reads which are compiled through
`x_decomp_s_flags()`. All three are the FAST + Apple default since
verdicts batch 6 (2026-10-05), each with an _OFF rollback:

  bit 1  RSVD_FAST_DEVSCAN   (the FAST + Apple default; its `_OFF` rollback deleted 2026-12-03)
  bit 2  DECOMP_FAST_ORTH_WS (its _OFF rollback deleted 2026-11-15, docs/TOMBSTONES.md)
  bit 4  LU_FAST_RESIDENT    (its _OFF rollback deleted 2026-11-15, docs/TOMBSTONES.md)
  bit 8  IDN_LU_RESIDENT_PAIR (IDENTICAL default since 2026-10-11; its _OFF rollback deleted 2026-11-15, docs/TOMBSTONES.md)

IDENTICAL compiles only IDN_LU_RESIDENT_PAIR's entries.
"""
from core.classical_fast_nvamd import CF_IDN_LU_RESIDENT_PAIR
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import device_view
from core.device_scan import device_first_nonfinite
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.device import (
    LU_SCAL_LEN, TPB, XD_FAST_APPLE, _blocks, _down, _p, _up, _up_into, launch_lu, launch_lu_solve,
    xd_ctx,
)
from x_decomp.lu_rect import lur_split_launches
from x_decomp.qfix import LU_QFIX, QF_LAUNCH_CELLS, QF_RT, QF_TPB, lu_resid_ff_kernel
from x_decomp.resident import pool_buffer, _ptr

# TOMBSTONE: MOJOLEARN_RSVD_FAST_DEVSCAN (KEPT FAST + Apple default, superseded) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch. It moved randomized_svd's
# finiteness refusal from the serial host scan to the device copy (rab15: istella
# 490.1 -> 435.1 ms with ORTH_WS). randomized_svd is now one driver
# (x_decomp/randomized_svd_owner.mojo) whose input admission runs the parallel
# host scan of the one admission path, so the serial scan it beat is gone.
# RESTORED 2026-11-09 by lane r1-restore-measured-winners (AGENTS.md "A measured winner is never deleted on
# reasoning"): the one driver did NOT do the same work: its admission scans M on the host (in parallel), a
# full host pass over M that this measured default never paid. The block below is f7d10d2b09's, verbatim;
# the device test now runs inside the one call (x_decomp/randomized_svd_owner.mojo `finite_word`,
# RKit.device_tested -> resident.mojo dev_upload_finite_run, the ONE upload-finite body). A/B:
# -D MOJOLEARN_RSVD_FAST_DEVSCAN_OFF (the host scan of the one admission path).
#: What: `randomized_svd`'s direct input (RSVD_FAST_DIRECT_IN, the FAST +
#: Apple default) refuses NaN/inf with the base binding's `all_finite_f32`, a
#: single-thread host loop with an early-exit branch over every value
#: (bindings/_mojolearn.mojo `all_finite_f32_binding`): 220 million floats
#: (880 MB) at the board's istella 1M x 220, on the host, inside the fit.
#: This uploads M into its pooled device matrix first and scans THAT buffer
#: on the device (`core/device_scan.mojo device_first_nonfinite`, one read,
#: one int per block back), raising the same ValueError (Python) when a
#: value is not finite. Same words reach the device; no arithmetic changes.
#: Expect: randomized-svd istella 501 -> ~430-460 ms (the host scan is
#: ~1 cycle a float), taxi a few ms.
#: RSVD_FAST_DEVSCAN OUTCOME (M3 afc_ab_def, full board size, 1 run per arm,
#: 2026-10-05, rab15-rsvdbundle, with DECOMP_FAST_ORTH_WS): randomized-svd
#: istella 490.1 -> 435.1 ms, taxi 200.5 -> 189.8 ms, error equal to 1e-14.
#: KEEP: the FAST + Apple default; rollback -D MOJOLEARN_RSVD_FAST_DEVSCAN_OFF.
# TOMBSTONE: MOJOLEARN_RSVD_FAST_DEVSCAN_OFF (old path beside the FAST + Apple default, EXP:2377 KEPT) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at c18df7df06.
# Restore: git apply experiments/removed/MOJOLEARN_RSVD_FAST_DEVSCAN_OFF.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_RSVD_FAST_DEVSCAN_OFF (old path beside the EXP:2377 KEPT FAST + Apple default; the owed B arm
# was never run in the four weeks since 2026-11-09) deleted again 2026-12-03 by lane/purge-classical; code recoverable
# at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_RSVD_FAST_DEVSCAN_OFF.purge-classical.patch; record in docs/TOMBSTONES.md.
comptime RSVD_FAST_DEVSCAN = XD_FAST_APPLE

#: What: `Kit.orth` on a device matrix (`x_decomp_dev_orth`, resident.mojo
#: `dev_orth_py` -> device.mojo `orth_on_device_diag`) copies A into the
#: output, then allocates three FRESH device buffers per call (dq and dw of
#: m x l, the TSQR scratch) and frees them; randomized_svd calls it 9 times
#: per fit (n_iter 4: 2 per power iteration + 1) on 1M x 18 (72 MB each),
#: so ~1.3 GB of fresh Metal buffers whose pages are faulted in by the GPU
#: on first touch every fit (the cost PCA_FAST_POOL removed for PCA's input:
#: pca istella 471 -> 218 ms). This runs the same two passes (copy, the same
#: `qr_factor`, the rank guard, `trsm_kernel`) with dq / dw / scratch / R
#: taken from a named pool (`core/device_pool.mojo`, returned after the
#: final wait), pass 0 reads A in place (no A -> output copy), pass 1
#: writes the output: the same kernels on the same words, so the same bits.
#: Every device `Kit.orth` caller takes it (randomized_svd, randomized PCA /
#: TruncatedSVD, FastICA's whitening, ...).
#: DECOMP_FAST_ORTH_WS OUTCOME (M3 afc_ab_def, full board size, 1 run per
#: arm, 2026-10-05, rab15-rsvdbundle, with RSVD_FAST_DEVSCAN): randomized-svd
#: istella 490.1 -> 435.1 ms, taxi 200.5 -> 189.8 ms, error equal to 1e-14.
#: KEEP: the FAST + Apple default.
# TOMBSTONE: MOJOLEARN_DECOMP_FAST_ORTH_WS_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at de1175eb70.
# Restore: git apply experiments/removed/MOJOLEARN_DECOMP_FAST_ORTH_WS_OFF.patch; record in docs/TOMBSTONES.md.
comptime DECOMP_FAST_ORTH_WS = XD_FAST_APPLE


#: What: `lu_factor` + `lu_solve` (the lu-factor / lu-solve rows, 8192 x 8192,
#: LU_QFIX's refinement on) move the 268 MB matrix through the host again
#: and again (bindings/mojolearn/_expansion_decomp.py): `_M.from_input(a)`
#: (a host copy + the host finiteness loop), `Kit.lu`'s `A.copy()`, an upload
#: into a fresh device buffer, the factor's download, `lu.out()`'s copies;
#: then `lu_solve`'s `_M.from_input(lu)` (a copy + the host loop), an upload
#: of L, LU_QFIX's residual uploading A again and the correction solve
#: uploading L once more. Here `lu_factor` uploads A once from the caller's
#: buffer into a pooled device matrix, scans it there for NaN/inf, factors a
#: device copy (`launch_lu`, DevExec.lu's launches) and downloads LU and piv
#: once into the returned arrays, keeping A, LU and piv on the device in the
#: returned pair; `lu_solve` on that same pair (the same lu / piv objects)
#: uploads only B and runs the solve, LU_QFIX's float-float residual
#: (`lu_resid_ff_kernel`), the correction solve and the add on the device.
#: The same launches on the same words as the host-staged route.
#: Expect: lu-factor 654 -> ~450-550 ms, lu-solve 734 -> ~480-600 ms.
#: LU_FAST_RESIDENT OUTCOME (M3 afc_ab_def, full board size, 1 run per arm,
#: 2026-10-05, rab15-luresident): lu-factor 934.4 -> 608.5 ms, lu-solve
#: 934.9 -> 608.7 ms, residual identical 3.259e-8, digest same. KEEP: the
#: FAST + Apple default.
# TOMBSTONE: MOJOLEARN_LU_FAST_RESIDENT_OFF (old path beside the FAST + Apple default, EXP:2031 A/B owed, none recorded) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at 82c5c6ef43.
# Restore: git apply experiments/removed/MOJOLEARN_LU_FAST_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
comptime LU_FAST_RESIDENT = XD_FAST_APPLE and LU_QFIX

#: lane/lu-resident-pair (2026-10-11), idea B1 (ideas-dense-linalg-20261011.md):
#: LU_FAST_RESIDENT's glue on the IDENTICAL route (NVIDIA / AMD GPU binding).
#: Structural reason: the two-call `lu_factor` + `lu_solve` pays the host
#: crossings twice (F3): `_M.from_input` runs a single-thread host finiteness
#: loop and a host copy over A, `Kit.lu` uploads it, downloads LU, then
#: `lu_solve` copies, host-scans and uploads the 268 MB LU again. Here
#: `dev_lu_factor_py` uploads A once, scans it on the device
#: (`device_first_nonfinite`, a parallel scan, no host step), runs the same
#: `launch_lu`, downloads LU and piv once and keeps the device LU / piv on the
#: returned pair; `lu_solve` on that pair (`dev_lu_solve_py`, refine = 0: the
#: LU_QFIX refinement is FAST only) uploads only B and runs the same
#: `launch_lu_solve`. Same launches on the same words: no bit moves, host
#: column untouched. Expect lu-factor 1180 -> ~470 ms NV (the one-entry
#: `solve` measures the same kernels at 462 ms), AMD by the same ratio.
#: PROMOTED 2026-10-11 (lane/i17-decide-linalg-seq): the IDENTICAL default on
#: every vendor. A/B on main b2657cc89, one run per arm (NV L40S v0032/v0033,
#: AMD MI325X a1615/a1616), digests equal NV == AMD on both arms, quality
#: equal: lu-factor synthetic NV 822.7 -> 369.0 ms (0.45x), AMD 568.0 ->
#: 315.4 ms (0.56x), avg 0.50x; lu-solve NV 353.0 -> 378.7 (1.07x), AMD
#: 317.0 -> 317.3 (1.00x), avg 1.04x (noise).
# TOMBSTONE: MOJOLEARN_IDN_LU_RESIDENT_PAIR_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 63d9ceea61.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_RESIDENT_PAIR_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition (non-owner; owner expdel2-37-series); code recoverable at 7fa6378a2a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-18-decomposition.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_LU_RESIDENT_PAIR` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_LU_RESIDENT_PAIR = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_LU_RESIDENT_PAIR
#: Whether the binding registers `x_decomp_dev_lu_factor` / `_dev_lu_solve`.
comptime LU_RESIDENT_ENTRIES = LU_FAST_RESIDENT or IDN_LU_RESIDENT_PAIR


def s_flags_run() -> Int:
    """Bit 1 RSVD_FAST_DEVSCAN (restored 2026-11-09), bit 2
    DECOMP_FAST_ORTH_WS, bit 4 LU_FAST_RESIDENT, bit 8 IDN_LU_RESIDENT_PAIR
    (0 when none)."""
    var f = 0
    comptime if RSVD_FAST_DEVSCAN:
        f |= 1
    comptime if DECOMP_FAST_ORTH_WS:
        f |= 2
    comptime if LU_FAST_RESIDENT:
        f |= 4
    comptime if IDN_LU_RESIDENT_PAIR:
        f |= 8
    return f


def lur_add_kernel(x: F32Ptr, d: F32Ptr, count: Int32):
    """x[i] = x[i] + d[i] (the refinement's update), a thread per word."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        x.unsafe_store(i, x.unsafe_load(i) + d.unsafe_load(i))


def _lu_factor_resident(
    ctx: DeviceContext, mut source: DeviceBuffer[DType.float32], mut factor: DeviceBuffer[DType.float32],
    mut pivots: DeviceBuffer[DType.float32], plu: F32Ptr, ppv: F32Ptr, pinf: F32Ptr, n: Int,
) raises:
    """The resident factor of `dev_lu_factor_run` once A is in `source`: LU = A copied into `factor`, the factor
    with its pivots in `pivots` (int32 words), then LU, piv and info down; LU and piv only where `plu` / `ppv` are
    not null (lane vdf-linalg7: a device operand's solve reads only the device factor), info always (one word)."""
    var dl = F32Ptr(unsafe_from_address=Int(factor.unsafe_ptr()))
    var dp = I32Ptr(unsafe_from_address=Int(pivots.unsafe_ptr()))
    ctx.enqueue_copy(
        dst_buf=factor.create_sub_buffer[DType.float32](0, n * n),
        src_buf=source.create_sub_buffer[DType.float32](0, n * n),
    )
    var di = ctx.enqueue_create_buffer[DType.float32](1)
    var ds = ctx.enqueue_create_buffer[DType.float32](LU_SCAL_LEN)
    var dact = ctx.enqueue_create_buffer[DType.float32](n)
    launch_lu(ctx, dl, dp, _p(di), _p(ds), _p(dact), n)
    if Int(plu) != 0:
        _down(ctx, factor, plu, n * n)
    if Int(ppv) != 0:
        _down(ctx, pivots, ppv, n)
    _down(ctx, di, pinf, 1)
    ctx.synchronize()
    _ = di^
    _ = ds^
    _ = dact^


def dev_lu_factor_run(
    src: F32Ptr, plu: F32Ptr, ppv: F32Ptr, pinf: F32Ptr, ida: Int, idl: Int, idp: Int, n: Int
) raises -> Int:
    """`dev_lu_factor_py`'s typed body: host src into pool matrix ida, then
    the factor (see the door). ppv holds int32 words, moved as 4-byte floats."""
    if n <= 0 or n * n > 2147483647:
        raise Error("x_decomp: dev_lu_factor needs 0 < n and n * n inside Int32")
    var source = pool_buffer(ida, n * n)
    var factor = pool_buffer(idl, n * n)
    var pivots = pool_buffer(idp, n)
    var rc = 0
    var ctx = xd_ctx()
    _up_into(ctx, source, src, n * n)
    if device_first_nonfinite(ctx, source, n * n) >= 0:
        rc = -1
    else:
        _lu_factor_resident(ctx, source, factor, pivots, plu, ppv, pinf, n)
    ctx.synchronize()
    _ = source^
    _ = factor^
    _ = pivots^
    return rc


def dev_lu_factor_in_run(pinf: F32Ptr, ida: Int, idl: Int, idp: Int, n: Int) raises -> Int:
    """XD_DEV_LU_FACTOR_IN (lane vdf-linalg7): `dev_lu_factor_run` with A already in pool matrix ida (a device
    operand adopted into the pool and tested finite by the door, XD_DEV_FINITE), so nothing goes up and only info (one
    word) comes down: the same factor on the same words. Returns 0."""
    if n <= 0 or n * n > 2147483647:
        raise Error("x_decomp: dev_lu_factor needs 0 < n and n * n inside Int32")
    var source = pool_buffer(ida, n * n)
    var factor = pool_buffer(idl, n * n)
    var pivots = pool_buffer(idp, n)
    var ctx = xd_ctx()
    _lu_factor_resident(ctx, source, factor, pivots, F32Ptr(unsafe_from_address=Int(0)), F32Ptr(unsafe_from_address=Int(0)),
                        pinf, n)
    _ = source^
    _ = factor^
    _ = pivots^
    return 0


def dev_lu_answers_run(
    src: F32Ptr, l_out: F32Ptr, u_out: F32Ptr, p_out: F32Ptr, idl: Int, idp: Int, n: Int, permute: Bool, want: Int,
    there: Bool = False,
) raises -> Int:
    """XD_DEV_LU_ANSWERS (lane w778): linalg.lu of one square matrix. `dev_lu_factor_run`'s upload, finite test and factor
    (`launch_lu`), in place in pool matrix idl with the pivots in idp, then L, U and p laid out from those buffers
    (x_decomp/lu_rect.mojo `lur_split_launches`) and brought down once: the factor itself never crosses. -1 when A is not
    finite. `there` (lane w910): the four addresses are device memory, A copied there and the answers left there."""
    if n <= 0 or n * n > 2147483647:
        raise Error("x_decomp: dev_lu_answers needs 0 < n and n * n inside Int32")
    var factor = pool_buffer(idl, n * n)
    var pivots = pool_buffer(idp, n)
    var rc = 0
    var ctx = xd_ctx()
    if there:
        var source = device_view[DType.float32](ctx, Int(src), n * n)
        ctx.enqueue_copy(dst_buf=factor.create_sub_buffer[DType.float32](0, n * n), src_buf=source)
        _ = source^  # (a view: its owner keeps the words past this call)
    else:
        _up_into(ctx, factor, src, n * n)
    if device_first_nonfinite(ctx, factor, n * n) >= 0:
        rc = -1
        ctx.synchronize()
    else:
        var di = ctx.enqueue_create_buffer[DType.float32](1)
        var ds = ctx.enqueue_create_buffer[DType.float32](LU_SCAL_LEN)
        var dact = ctx.enqueue_create_buffer[DType.float32](n)
        var hold_f = List[DeviceBuffer[DType.float32]]()
        var hold_i = List[DeviceBuffer[DType.int32]]()
        var piv = _p(pivots).unsafe_bitcast[Int32]()
        launch_lu(ctx, _p(factor), piv, _p(di), _p(ds), _p(dact), n)
        lur_split_launches(ctx, _p(factor), piv, 1, n, n, permute, want, l_out, u_out, p_out, hold_f, hold_i, there)
        ctx.synchronize()
        # read by the queued launches and copies above: named past the drain
        _ = di^
        _ = ds^
        _ = dact^
        _ = hold_f^
        _ = hold_i^
    _ = factor^
    _ = pivots^
    return rc


def _lu_solve_resident(
    ctx: DeviceContext, mut db: DeviceBuffer[DType.float32], mut dx: DeviceBuffer[DType.float32], il: Int, ip: Int,
    ida: Int, n: Int, nrhs: Int, refine: Bool, px: F32Ptr, trans: Int = 0,
) raises:
    """`dev_lu_solve_run`'s solve once B is in `db` (read, never written): X (n x nrhs) into `dx` on the device
    factor il / ip, with LU_FAST_RESIDENT's one refinement step against A (ida) when `refine`; X then down into `px`
    unless it is null (a device result stays). Enqueued, then one wait, as before. `trans` 1: the transposed system, never
    refined (lane w910)."""
    var dl = _ptr(il, n * n)
    var dp = I32Ptr(unsafe_from_address=Int(_ptr(ip, n)))
    var da = _ptr(ida, n * n)
    var cells = n * nrhs
    var dbs = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_copy(dst_buf=dbs, src_buf=db.create_sub_buffer[DType.float32](0, cells))
    var didx = ctx.enqueue_create_buffer[DType.float32](n)
    # launch_lu_solve uses its b as scratch: the copy keeps b for the residual
    launch_lu_solve(ctx, dl, dp, _p(dbs), _p(didx), _p(dx), n, nrhs, trans)
    if refine:
        var dr = ctx.enqueue_create_buffer[DType.float32](cells)
        var cols = (nrhs + QF_RT - 1) // QF_RT
        var per = max(1, QF_LAUNCH_CELLS // max(1, cells))
        var row0 = 0
        while row0 < n:
            var rows = min(per, n - row0)
            ctx.enqueue_function[lu_resid_ff_kernel](
                da, _p(dx), _p(db), _p(dr), Int32(n), Int32(nrhs), Int32(row0),
                grid_dim=(rows, cols, 1), block_dim=(QF_TPB, 1, 1),
            )
            ctx.synchronize()
            row0 += rows
        var dd = ctx.enqueue_create_buffer[DType.float32](cells)
        launch_lu_solve(ctx, dl, dp, _p(dr), _p(didx), _p(dd), n, nrhs, 0)
        ctx.enqueue_function[lur_add_kernel](_p(dx), _p(dd), Int32(cells), grid_dim=_blocks(cells), block_dim=TPB)
        ctx.synchronize()
        _ = dr^
        _ = dd^
    if Int(px) != 0:
        _down(ctx, dx, px, n * nrhs)
    ctx.synchronize()
    _ = dbs^
    _ = didx^


def dev_lu_solve_run(
    pb: F32Ptr, px: F32Ptr, il: Int, ip: Int, ida: Int, n: Int, nrhs: Int, rf: Int
) raises -> Int:
    """`dev_lu_solve_py`'s typed body (see the door); rf != 0 refines."""
    if n <= 0 or nrhs <= 0 or n * n > 2147483647 or n * nrhs > 2147483647:
        raise Error("x_decomp: dev_lu_solve needs 0 < n, nrhs and n * n inside Int32")
    var cells = n * nrhs
    var ctx = xd_ctx()
    var db = _up(ctx, pb, cells)
    var dx = ctx.enqueue_create_buffer[DType.float32](cells)
    _lu_solve_resident(ctx, db, dx, il, ip, ida, n, nrhs, rf != 0, px)
    _ = db^
    _ = dx^
    return cells


def dev_lu_solve_in_run(il: Int, ip: Int, ida: Int, ib: Int, ix: Int, n: Int, nrhs: Int, rf: Int) raises -> Int:
    """XD_DEV_LU_SOLVE_IN (lane vdf-linalg7): `dev_lu_solve_run` with B read from pool matrix ib and X written into
    pool matrix ix (a device operand's solve: nothing crosses the host). The same launches on the same words. rf: bit 0
    refines, bit 1 solves the transposed system (lane w910: linalg.lu_solve of arrays on the device)."""
    if n <= 0 or nrhs <= 0 or n * n > 2147483647 or n * nrhs > 2147483647:
        raise Error("x_decomp: dev_lu_solve needs 0 < n, nrhs and n * n inside Int32")
    var cells = n * nrhs
    var ctx = xd_ctx()
    var db = pool_buffer(ib, cells)
    var dx = pool_buffer(ix, cells)
    _lu_solve_resident(ctx, db, dx, il, ip, ida, n, nrhs, rf & 1 != 0, F32Ptr(unsafe_from_address=Int(0)), rf >> 1)
    _ = db^
    _ = dx^
    return cells


# TOMBSTONE: MOJOLEARN_RSVD_FAST_DEVSCAN (its upload-and-scan entry dev_upload_scan_run) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch.
# Restored 2026-11-09 by lane r1-restore-measured-winners as behaviour, not as this entry: the define is back and its
# device test runs inside randomized_svd's one call through resident.mojo dev_upload_finite_run (the one upload-finite body).


# (`orth_ws_on_device` and `dev_orth_ws_run`, the bodies of DECOMP_FAST_ORTH_WS, are in the fast-only
# x_decomp/s_linalg_fast_fast.mojo: x_decomp/pca_randomized_dev.mojo imports `dev_orth_ws_run` inside its
# `comptime if DECOMP_FAST_ORTH_WS` branch.)
