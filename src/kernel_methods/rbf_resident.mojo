# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""lane apple-fast-w2-kfeat (2026-10-04): RBFSampler.fit_transform in ONE
binding call, DEFAULT in FAST + Apple.

Main's fit_transform is two binding calls. `fit` makes two fresh device
buffers, waits, draws W and b, waits, and downloads each through a fresh
pinned buffer, its own wait and a serial element-by-element copy into a
List; Python then holds the words. `transform` copies W back out of Python
(`read_f32`), makes a fresh device buffer for X (88 MB at the board's
istella shape), scans it (a wait), uploads W and b through two more fresh
pinned buffers with a wait each, makes a fresh device buffer for the
100 MB projection and a fresh GEMM workspace that the FAST Apple GEMM never
reads, waits, runs the GEMM, waits, runs the epilogue, waits, and copies the
result down (a wait). About ten waits and five fresh device allocations of
up to a few hundred MB per call.

Here: W and b are drawn on the device and STAY there for the GEMM (their
words still come down once, for `random_weights_` / `random_offset_`); X
goes up from the caller's buffer into an exact-size pooled buffer
(`core/device_pool`, so the board's repeated rounds allocate nothing);
its finiteness partials are taken on the device; the GEMM takes main's
dispatch (`afn_gemm_fp32_into` when compiled, else `_fast_vendor_gemm`,
the route `identical_gemm_into` takes on FAST, so no workspace is made);
main's epilogue kernel runs in place; W, b, the partials and the result are
enqueued down in the same queue, and there is ONE wait. The same kernels in
the same order on the same words: every output bit is main's. A NaN or
infinity in X raises main's transform message after that wait (the outputs
are then never handed out).
"""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_RBF_RESIDENT
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.device_pool import pool_give, pool_take
from core.device_scan import (
    NONFINITE_NONE,
    SCAN_BLOCKS,
    SCAN_TPB,
    _scan_blocks,
    device_classify_nonfinite,
    nonfinite_partial_kernel,
    min_partials_kernel,
)
from gemm.afn_apple_fast import AFN_GEMM_FP32_MMA, afn_gemm_fp32_into
from gemm.checks.gemm_identical import _fast_vendor_gemm, identical_gemm_into, identical_gemm_workspace_max_floats
from gemm.contract import OP_NN
from kernel_methods.checks.km_sabotage import KMSAB_NONE
from kernel_methods.checks.random_features import (
    KM_RF_TPB,
    km_feature_map_epilogue,
    km_feature_scale,
    km_random_offsets,
    km_random_weights,
    km_weight_sigma,
)
from kernel_methods.estimator import _family_ctx
from core.staged_download import download_f32_into, DOWNLOAD_CHUNK_FLOATS, _stage_take, _stage_give, _stage_enqueue
from std.memory import unsafe_memcpy
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.ctx_key import ctx_cache_key


# KM_FAST_RBF_RESIDENT, DEFAULT in FAST + Apple (lane/apple-fast-w2-kfeat):
# M3, one run per arm: rbf-sampler istella 93.4 -> 76.3 ms; w2-kfeat-rbf-q-r1
# PASS (byte-identical outputs). Main's two-call fit + transform stays the
# path of every other build.
# TOMBSTONE: MOJOLEARN_KM_FAST_RBF_RESIDENT_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at fd51cb8d40.
# Restore: git apply experiments/removed/MOJOLEARN_KM_FAST_RBF_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_FAMILY_CTX_PER_CALL (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 26b4b3147a.
# Restore: git apply experiments/removed/MOJOLEARN_FAMILY_CTX_PER_CALL.patch; record in docs/TOMBSTONES.md.
# lane fast-classical (2026-12-02): `or CF_RBF_RESIDENT` opens it (and STAGED / PIPE, which follow it) on the
# NVIDIA and AMD fast set by default (fast default by
# reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo). The GEMM there is `_fast_vendor_gemm` (AFN_GEMM_FP32_MMA is Apple only).
comptime KM_FAST_RBF_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_RBF_RESIDENT


# KM_FAST_RBF_STAGED, FAST+Apple DEFAULT (wherever KM_FAST_RBF_RESIDENT is).
# M3, source ea6b2035e, one run per arm:
# rbf-sampler istella 77.6 -> 57.1 ms; w2-w3kf-rbf-q PASS (byte-identical).
# Lane apple-fast-w3-kfeat, 2026-10-04: the
# projection (m x q; 100,000 x 256 = 102 MB at the board's istella shape)
# comes down through core/staged_download.mojo (`download_f32_into`: 8 MiB
# chunks DMA'd into two pooled pinned stages while one thread copies the
# other stage out into the caller's array) instead of ONE raw host-pointer
# copy, which on Apple runs at ~3 GB/s (about 21 ms per 64 MB measured on the
# M4, so ~33 ms of rbf-sampler istella's 76.3 ms). The same transport took
# x_prep's GB outputs from 563 to 345 ms (label-binarizer taxi, M3,
# X_PREP_FAST_STAGED_OUT), i.e. ~7.5 ms per 64 MB end to end. Below
# DOWNLOAD_STAGE_MIN (1M floats) the helper keeps the raw copy. A transport
# choice: the same bytes land in the same places. W, b and the scan partials
# are small and keep their raw copies, queued before the staged pipeline's
# first wait (which therefore also covers the GEMM and the epilogue).
# The output stays the caller's ordinary (mapped) memory: handing out the
# pinned stage itself would leave the caller reading write-combined memory.
# TOMBSTONE: MOJOLEARN_KM_FAST_RBF_STAGED_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at 1c52d8514e.
# Restore: git apply experiments/removed/MOJOLEARN_KM_FAST_RBF_STAGED_OFF.patch; record in docs/TOMBSTONES.md.
# The raw one-copy projection download in `_rbf_unpiped` went with it.
comptime KM_FAST_RBF_STAGED = KM_FAST_RBF_RESIDENT
comptime _RBF_STAGE_POOL = "MojolearnKmRbfDownloadStagesFastV1"


#: MOJOLEARN_KM_FAST_RBF_PIPE (lane apple-fast-s-small, 2026-10-05), FAST +
#: Apple default (needs KM_FAST_RBF_STAGED).
#: What: fit_transform as a pipeline over row blocks of ~8 MiB of output
#: (`_rbf_pipe_rows`): block k's X rows go up, its GEMM and epilogue run, its
#: projection goes into a pinned stage; while the GPU does block k + 1 the one
#: host thread copies block k's stage out into the caller's array. The scan
#: of X, W and b come down behind the last block (one queue, waits only at
#: the stage boundaries, as `download_f32_into`).
#: Why: main (STAGED) runs the whole 88 MB X upload, the scan, the GEMM and
#: the epilogue BEFORE the first stage copy, and only then starts the
#: download pipeline whose single-thread copy-out (write-combined pinned
#: reads, ~3 GB/s, and the output's first-touch faults) is the bulk of
#: rbf-sampler istella's 57.1 ms (sklearn 47.6); here the upload and the
#: GEMM hide under the copy-out of the previous block.
#: Bits: the GEMM runs per row block (m = block rows, same n and k, same
#: operands); FAST needs no same bits, quality is the A/B's check.
#: OUTCOME (M3 afc_ab_def, full board size, 1 run per arm, 2026-10-05,
#: rab12-rbfpipe): rbf-sampler istella 56.7 -> 43.0 ms, taxi 35.6 -> 31.1 ms,
#: kernel_rel_error identical. KEEP: the FAST + Apple default since then
#: (the old -D name is harmless).
# TOMBSTONE: MOJOLEARN_KM_FAST_RBF_PIPE_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at e6a4e9f1a7.
# Restore: git apply experiments/removed/MOJOLEARN_KM_FAST_RBF_PIPE_OFF.patch; record in docs/TOMBSTONES.md.
# `_rbf_unpiped` stays: it serves outputs too small for two pipeline blocks.
comptime KM_FAST_RBF_PIPE = KM_FAST_RBF_STAGED


def _rbf_pipe_rows(m: Int, q: Int) -> Int:
    """Rows a pipeline block: DOWNLOAD_CHUNK_FLOATS of output, a multiple of
    4 rows (16-byte aligned X and output block starts for any d, q), at
    least 4, at most m."""
    var r = (DOWNLOAD_CHUNK_FLOATS // max(q, 1)) // 4 * 4
    return min(max(r, 4), m)


def _rbf_pipe_block(
    ctx: DeviceContext,
    mut dx: DeviceBuffer[DType.float32],
    mut dw: DeviceBuffer[DType.float32],
    mut db: DeviceBuffer[DType.float32],
    mut dz: DeviceBuffer[DType.float32],
    mut stage: HostBuffer[DType.float32],
    xaddr: Int,
    k: Int,
    rows: Int,
    m: Int,
    d: Int,
    q: Int,
    scale: Float32,
) raises:
    """Block k: X rows up, GEMM, epilogue, projection into `stage`. ASYNCHRONOUS."""
    var lo = k * rows
    var r = min(rows, m - lo)
    var xs = dx.create_sub_buffer[DType.float32](lo * d, r * d)
    ctx.enqueue_copy(dst_buf=xs, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=xaddr) + lo * d)
    var zs = dz.create_sub_buffer[DType.float32](lo * q, r * q)
    _rbf_gemm(ctx, zs, xs, dw, r, q, d)
    km_feature_map_epilogue(ctx, zs, db, r, q, scale, KM_RF_TPB, KMSAB_NONE)
    _stage_enqueue(ctx, dz, m * q, k, rows * q, stage)
    _ = xs^
    _ = zs^


# THE STAGE IS TAKEN, NOT SHARED (lane lock-audit-b, 2026-12-10). It was one pair for the process, made on the first
# caller's context with no lock (`if not st[].part: st[].part = ...`) and written by every call's scan kernels: the
# kernel approximation member is MEMBER_GIL_FREE (lane lock-device), so two RBFSampler fits on two GPUs (two
# device-work locks) raced on the lazy creation, wrote each other's partials and launched on a buffer of another
# device's context. Now a call takes the kept pair out under the slot's lock word (one swap), owns it for the call
# and gives it back (core/staged_download.mojo `_stage_take` / `_stage_give`'s form): a pair is never in two calls
# and never used on another context (`key`, core/ctx_key.mojo). A second call at once makes its own pair (as the
# first call ever did); the give keeps one. Per call: two uncontended lock-word pairs, no allocation on a hit.
struct _RbfStage(Defaultable, Movable):
    """The scan partials (device) and their pinned mirror kept between calls, made on the context `key` names."""
    var part: Optional[DeviceBuffer[DType.int32]]
    var host: Optional[HostBuffer[DType.int32]]
    var key: Int
    var lock: List[Int64]

    def __init__(out self):
        # side-effect free (core/shared_slot.mojo FIRST CREATION)
        self.part = Optional[DeviceBuffer[DType.int32]]()
        self.host = Optional[HostBuffer[DType.int32]]()
        self.key = 0
        self.lock = List[Int64](length=1, fill=Int64(0))


# V2 (lane lock-audit-b): `key` and `lock` added (core/shared_slot.mojo THE RULE: name and version move together).
comptime _RBF_STAGE = SharedSlot[_RbfStage, "MojolearnKmRbfResidentStageFastV2", 2]


def _rbf_scan_take(ctx: DeviceContext, mut part: Optional[DeviceBuffer[DType.int32]],
                   mut host: Optional[HostBuffer[DType.int32]]) raises:
    """Into the caller's empty `part` / `host`: the kept pair when it was made on `ctx`, else a new pair (SCAN_BLOCKS
    partials plus one slot for their device-folded minimum; one int32 pinned word). The slot's lock word is held for
    the swap only."""
    var st = _RBF_STAGE.get_or_create_ptr()
    var key = ctx_cache_key(ctx)
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](st[].lock.unsafe_ptr())
    shared_slot_lock(word)
    if st[].key == key:
        swap(part, st[].part)
        swap(host, st[].host)
    shared_slot_unlock(word)
    if not part or not host:
        part = ctx.enqueue_create_buffer[DType.int32](SCAN_BLOCKS + 1)
        host = ctx.enqueue_create_host_buffer[DType.int32](1)


def _rbf_scan_give(ctx: DeviceContext, mut part: Optional[DeviceBuffer[DType.int32]],
                   mut host: Optional[HostBuffer[DType.int32]]) raises:
    """Keep the caller's pair (made on `ctx`, its work drained) for the next call when the slot holds none or holds
    another context's; what the swap leaves in `part` / `host` is freed by the caller after this returns, never under
    the lock word."""
    var st = _RBF_STAGE.get_or_create_ptr()
    var key = ctx_cache_key(ctx)
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](st[].lock.unsafe_ptr())
    shared_slot_lock(word)
    if not st[].part or st[].key != key:
        st[].key = key
        swap(part, st[].part)
        swap(host, st[].host)
    shared_slot_unlock(word)


def _rbf_gemm(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """`identical_gemm_into(..., OP_NN)`'s FAST dispatch without the caller
    workspace it never reads there: the Apple FAST simdgroup route when
    compiled, then the vendor route (which serves every OP_NN shape). The
    pinned-plan fallback (unreachable on FAST OP_NN) keeps main's form,
    with its own workspace and a wait."""
    comptime if AFN_GEMM_FP32_MMA:
        if afn_gemm_fp32_into(ctx, c, a, b, m, n, k, OP_NN):
            return
    if _fast_vendor_gemm(ctx, c, a, b, m, n, k, OP_NN):
        return
    var ws = ctx.enqueue_create_buffer[DType.float32](identical_gemm_workspace_max_floats(m, n, k))
    identical_gemm_into(ctx, c, a, b, ws, m, n, k, OP_NN)
    ctx.synchronize()
    _ = ws^


def _rbf_unpiped(
    ctx: DeviceContext,
    mut dx: DeviceBuffer[DType.float32],
    mut dw: DeviceBuffer[DType.float32],
    mut db: DeviceBuffer[DType.float32],
    mut dz: DeviceBuffer[DType.float32],
    mut part: Optional[DeviceBuffer[DType.int32]],
    mut host: Optional[HostBuffer[DType.int32]],
    xaddr: Int,
    w_addr: Int,
    b_addr: Int,
    z_addr: Int,
    m: Int,
    d: Int,
    q: Int,
    nx: Int,
    nz: Int,
    blocks: Int,
    scale: Float32,
) raises:
    """Main's (STAGED) sequence after the W and b draws: X up, the scan, the
    GEMM, the epilogue, the small downloads, the projection down; waits.
    `part` / `host`: the call's own scan pair (`_rbf_scan_take`)."""
    ctx.enqueue_copy(dst_buf=dx, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=xaddr))
    ctx.enqueue_function[nonfinite_partial_kernel](
        part.value().unsafe_ptr(), dx.unsafe_ptr(), Int32(nx),
        grid_dim=(blocks, 1, 1), block_dim=(SCAN_TPB, 1, 1),
    )
    # the partials fold on the device into slot SCAN_BLOCKS: one word home
    var part_at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(part.value().unsafe_ptr()))  # untracked: the kernel's two arguments are two places of ONE buffer (the partials and their fold slot), which a tracked origin refuses as aliasing
    ctx.enqueue_function[min_partials_kernel](
        part_at + SCAN_BLOCKS, part_at,
        Int32(blocks), grid_dim=(1, 1, 1), block_dim=(SCAN_TPB, 1, 1),
    )
    _rbf_gemm(ctx, dz, dx, dw, m, q, d)
    km_feature_map_epilogue(ctx, dz, db, m, q, scale, KM_RF_TPB, KMSAB_NONE)
    var psub = part.value().create_sub_buffer[DType.int32](SCAN_BLOCKS, 1)
    ctx.enqueue_copy(dst_ptr=host.value().unsafe_ptr(), src_buf=psub)
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=w_addr), src_buf=dw)
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=b_addr), src_buf=db)
    # waits inside (its first wait covers everything queued above)
    download_f32_into[_RBF_STAGE_POOL](ctx, dz, nz, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=z_addr))
    _ = psub^


def rbf_sampler_fit_transform_resident(
    d: Int,
    q: Int,
    gamma: Float32,
    seed: UInt64,
    xaddr: Int,
    m: Int,
    w_addr: Int,
    b_addr: Int,
    z_addr: Int,
) raises -> SIMD[DType.float32, 2]:
    """`RBFSampler(gamma, q, seed).fit(X).transform(X)` for X (m x d) at
    xaddr: W (d x q) to w_addr, b (q) to b_addr, the features (m x q) to
    z_addr; returns (sigma, scale). Main's refusals, texts and order: the
    fit's (n_features, n_components, gamma), then the transform's shape,
    then its NaN / infinity."""
    if d <= 0:
        raise Error("rbf_sampler_fit_host: n_features must be positive, got " + String(d))
    if q <= 0:
        raise Error(
            "rbf_sampler_fit_host: n_components must be positive, got "
            + String(q)
            + ". scikit-learn's constraint is Interval(Integral, 1, None,"
            " closed='left'). DEVIATION 1686"
        )
    if gamma != gamma or not (gamma > Float32(0.0)):
        raise Error(
            "rbf_sampler_fit_host: gamma must be POSITIVE; got a value that"
            " is not greater than zero (spelled `not (gamma > 0)` so a NaN"
            " is refused by the same test). At gamma = 0 every weight is"
            " zero and the feature map is a constant; at gamma < 0 the"
            " square root in sqrt(2 gamma) is NaN. DEVIATION 1686"
        )
    if m <= 0:
        raise Error("rbf_sampler transform X: need positive dimensions, got " + String(m) + " x " + String(d))
    if xaddr == 0 or w_addr == 0 or b_addr == 0 or z_addr == 0:
        raise Error("rbf_sampler_fit_transform: null buffer address")
    var nx = m * d
    var nz = m * q
    if nx > 2147483647 or nz > 2147483647:
        raise Error("rbf_sampler_fit_transform: more than 2^31 - 1 cells")
    var sigma = km_weight_sigma(gamma)
    var scale = km_feature_scale(q)
    var ctx = _family_ctx()
    # the call's own scan pair (taken from the kept one on this context, else made; given back below)
    var part = Optional[DeviceBuffer[DType.int32]]()
    var host = Optional[HostBuffer[DType.int32]]()
    _rbf_scan_take(ctx, part, host)
    var dw = pool_take["MojolearnKmRbfResWV3"](ctx, d * q)
    var db = pool_take["MojolearnKmRbfResBV3"](ctx, q)
    var dx = pool_take["MojolearnKmRbfResXV3"](ctx, nx)
    var dz = pool_take["MojolearnKmRbfResZV3"](ctx, nz)
    km_random_weights(ctx, dw, seed, d, q, sigma, KM_RF_TPB, KMSAB_NONE)
    km_random_offsets(ctx, db, seed, q, KM_RF_TPB)
    var blocks = _scan_blocks(nx)
    var piped = False
    comptime if KM_FAST_RBF_PIPE:
        var rows = _rbf_pipe_rows(m, q)
        var nb = (m + rows - 1) // rows
        if nb >= 2:
            piped = True
            var chunk = rows * q
            var zp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=z_addr)
            var stages = List[HostBuffer[DType.float32]]()
            stages.append(_stage_take[_RBF_STAGE_POOL](ctx, chunk))
            stages.append(_stage_take[_RBF_STAGE_POOL](ctx, chunk))
            _rbf_pipe_block(ctx, dx, dw, db, dz, stages[0], xaddr, 0, rows, m, d, q, scale)
            for k in range(nb):
                ctx.synchronize()
                if k + 1 < nb:
                    _rbf_pipe_block(ctx, dx, dw, db, dz, stages[(k + 1) % 2], xaddr, k + 1, rows, m, d, q, scale)
                    if k + 2 == nb:
                        # behind the last block: the scan of the whole X, the partials, W and b
                        ctx.enqueue_function[nonfinite_partial_kernel](
                            part.value().unsafe_ptr(), dx.unsafe_ptr(), Int32(nx),
                            grid_dim=(blocks, 1, 1), block_dim=(SCAN_TPB, 1, 1),
                        )
                        # the partials fold on the device into slot SCAN_BLOCKS: one word home
                        var part_at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(part.value().unsafe_ptr()))  # untracked: the kernel's two arguments are two places of ONE buffer (the partials and their fold slot), which a tracked origin refuses as aliasing
                        ctx.enqueue_function[min_partials_kernel](
                            part_at + SCAN_BLOCKS, part_at,
                            Int32(blocks), grid_dim=(1, 1, 1), block_dim=(SCAN_TPB, 1, 1),
                        )
                        var tsub = part.value().create_sub_buffer[DType.int32](SCAN_BLOCKS, 1)
                        ctx.enqueue_copy(dst_ptr=host.value().unsafe_ptr(), src_buf=tsub)
                        ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=w_addr), src_buf=dw)
                        ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=b_addr), src_buf=db)
                        _ = tsub^
                unsafe_memcpy(dest=zp + k * chunk, src=stages[k % 2].unsafe_ptr(), count=min(chunk, nz - k * chunk))
            _stage_give[_RBF_STAGE_POOL](ctx, stages.pop())
            _stage_give[_RBF_STAGE_POOL](ctx, stages.pop())
    if not piped:
        _rbf_unpiped(ctx, dx, dw, db, dz, part, host, xaddr, w_addr, b_addr, z_addr, m, d, q, nx, nz, blocks, scale)
    var best = host.value().unsafe_ptr()[0]
    # every launch on the pair was drained above (the last wait read `best`): the pair goes back for the next call
    _rbf_scan_give(ctx, part, host)
    var bad = -1 if best == NONFINITE_NONE else Int(best)
    var is_nan = False
    if bad >= 0:
        is_nan = device_classify_nonfinite(ctx, dx, bad)
    pool_give["MojolearnKmRbfResWV3"](dw^)
    pool_give["MojolearnKmRbfResBV3"](db^)
    pool_give["MojolearnKmRbfResXV3"](dx^)
    pool_give["MojolearnKmRbfResZV3"](dz^)
    if bad >= 0:
        if is_nan:
            raise Error("rbf_sampler transform X: NaN at flat index " + String(bad) + "; refused by name (DEVIATION 1686)")
        raise Error("rbf_sampler transform X: infinity at flat index " + String(bad) + "; refused by name (DEVIATION 1686)")
    return SIMD[DType.float32, 2](sigma, scale)


def rbf_sampler_fit_transform_into(
    d: Int, q: Int, gamma: Float64, seed_word: Int, m: Int,
    wa: Int, ba: Int, sa: Int, xa: Int, za: Int,
) raises:
    """`RBFSampler.fit_transform(X)` under KM_FAST_RBF_RESIDENT, typed. The
    Python door is `providers/python/kernel_methods_rbf_resident_pyapi.mojo`.

    wa weights_out (d*q f32), ba offset_out (q f32), sa scalars_out (2 f64:
    sigma, scale), xa x (m*d f32, read), za out (m*q f32)."""
    if sa == 0:
        raise Error("rbf_sampler_fit_transform: null scalars address")
    var r = rbf_sampler_fit_transform_resident(d, q, Float32(gamma), UInt64(seed_word), xa, m, wa, ba, za)
    var sp = MutPointer[Float64, MutAnyOrigin](unsafe_from_address=sa)
    sp.unsafe_store(0, Float64(r[0]))
    sp.unsafe_store(1, Float64(r[1]))


def rbf_staged() -> Int:
    """1 when KM_FAST_RBF_STAGED is compiled in (the quality pair's reach)."""
    comptime if KM_FAST_RBF_STAGED:
        return 1
    return 0
