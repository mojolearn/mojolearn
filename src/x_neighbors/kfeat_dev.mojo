# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""lane apple-fast-w2-kfeat (2026-10-04): the chi2 samplers' fit entries on
the GPU binding, FAST + Apple. SCHI2_MOJO_MT, ACHI2_DEVSCAN (with its size
gate) and SCHI2_LAZYW are the FAST + Apple path (their `_OFF` rollbacks are
deleted, docs/TOMBSTONES.md).

ACHI2_DEVSCAN, DEFAULT in FAST + Apple (bit 1 of `x_neighbors_kfeat_flags`):
AdditiveChi2Sampler.fit's negative check (main: `X.min() < 0`, one
sequential host pass over the 22M floats of the board's istella X, about
9 of its 12.3 ms) as ONE binding call: X copied from the caller's buffer
into a pooled device buffer (`pool_take`, exact size, so the board's rounds
allocate nothing), `core/device_scan.negative_partial_kernel` (one Int32 per
block, by bits), the at most 512 partials into a pooled pinned host buffer,
ONE synchronize, the integer minimum over the partials. The dropped
ACHI2_FAST_DEVCHECK (lane/apple-fast-gap-kapprox2, +1% istella, 0.9 -> 2.8
ms taxi) made a fresh device buffer for X and a fresh flag per call and
ran one thread per element against one flag word; this keeps nothing fresh.
HOLD (opt-in): M3, one run per arm, istella 11.6 -> 2.9 ms but taxi 0.9 ->
1.9 ms (w2-kfeat-achi2-*): the device round trip loses on small X.
lane apple-fast-w3-kfeat adds that size gate (`XN_ACHI2_DEVSCAN_MIN` =
2^22 entries, derived from those two points below): smaller X keeps main's
host minimum, so taxi keeps main's route. M3, source ea6b2035e, one run per
arm: additive-chi2 istella 11.2 -> 4.4 ms, taxi 0.9 -> 1.1 ms (taxi is below
the gate, main's host path: noise); w2-w3kf-xn-q PASS (byte-identical).
Semantics: refuses iff some entry is negative by bits (`x < 0`, and a NaN
with its sign bit set), wherever it sits; main's sequential minimum can
hide a negative behind an earlier NaN (min(list) keeps the NaN). Every
NaN-free input answers as main.

SCHI2_MOJO_MT, DEFAULT in FAST + Apple (bit 2). M3, one run per arm: skewed-chi2
istella 9.0 -> 2.2 ms, taxi 2.5 -> 1.5 ms; w2-kfeat-xn-q-r1 PASS
(byte-identical outputs and refusals). SkewedChi2Sampler.fit's draws
(main: `_LegacyRandomState`, numpy's legacy MT19937 stream, drawn by a
Python loop of d * n_components `random()` calls, then a nested list
comprehension for pi/2 * u and `Array.from_list`, about 6 of istella's
7.3 ms) as ONE binding call: the SAME stream (init_genrand(seed & 2^32-1),
genrand_res53) in Mojo into a pooled pinned buffer, pi/2 * u formed in IEEE
double and rounded once to float32 (main's words), uploaded once, main's
`skew_weights_kernel` on it, the weights down into the caller's array and
the offsets (0 + 2 pi * u, main's double expression, rounded once) written
directly, ONE synchronize. Bit-identical to main by construction. The
stream itself is sequential by its definition (sklearn's numbers); it is
the parameter draw, not a pass over X, and main draws it on the host too.

SCHI2_LAZYW, DEFAULT in FAST + Apple (bit 4; with SCHI2_MOJO_MT): fit without device work, the weights made inside
the first transform's single call (section at the end of this file).
"""
from core.classical_fast_nvamd import CF_KFEAT_FAST_APPLE
from std.memory import bitcast
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.device_pool import pool_give, pool_take
from core.device_scan import NONFINITE_NONE, SCAN_BLOCKS, SCAN_TPB, _scan_blocks, negative_partial_kernel
from x_neighbors.device_ops import BLOCK, _grid, skew_transform_kernel, skew_weights_kernel, unary_kernel, xn_ctx
from x_neighbors.items import FP, U_LOG
from x_neighbors.items import IP
from x_neighbors.kfeat_rng import kfeat_pcs_draw_item, kfeat_schi2_draw_item
from max.gpu import block_dim, block_idx, thread_idx
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.ctx_key import ctx_cache_key
# the route words and the flag word (moved unchanged to the leaf x_neighbors/kfeat_words.mojo, lane untangle2-map):
# imported back, so every importer of them from this module keeps them
from x_neighbors.kfeat_words import (
    _KFEAT_FAST_APPLE, XN_FAST_ACHI2_DEVSCAN, XN_FAST_SCHI2_MOJO_MT, XN_FAST_SCHI2_LAZYW, XN_KFEAT_ANY, kfeat_flags,
)


# THE STAGE IS TAKEN, NOT SHARED (lane lock-fix2, 2026-12-10; the form of kernel_methods/rbf_resident.mojo
# `_rbf_scan_take` / `_rbf_scan_give`, lane lock-audit-b f1a79845ca). It was one pair for the process, made with no
# lock (`if not st[].part: ...`) and written by every call's scan. "Ordered by the device-work lock" was false:
# x_neighbors is MEMBER_GIL_FREE, `xn_ctx` (device_ops.mojo:26-32) always answers root 0's context, while
# `xn_native_v1` (native_descriptor_device.mojo:1123-1131) takes the CALLING THREAD's plan-root lock
# (core/device_work_lock.mojo `_record`): two threads bound to two devices held two different locks and raced on the
# lazy creation and on the partials. Now a call takes the kept pair out under the slot's lock word (one swap), owns it
# for the call and gives it back; a pair is never in two calls and never used on another context (`key`,
# core/ctx_key.mojo). A second call at once makes its own pair; the give keeps one. Per call: two uncontended
# lock-word pairs, no allocation on a hit. The skewed sampler's `z` / `z_cap` are gone with their only user, the
# uncalled `kfeat_schi2_fit` (deleted; the device route is `kfeat_schi2_fit_idn`).
struct _KfeatStage(Defaultable, Movable):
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


# V2 (lane lock-fix2): `z` / `z_cap` removed, `key` and `lock` added (core/shared_slot.mojo THE RULE: name and version
# move together).
comptime KFEAT_STAGE = SharedSlot[_KfeatStage, "MojolearnXNeighborsKfeatStageFastV2", 2]


def _kfeat_scan_take(ctx: DeviceContext, mut part: Optional[DeviceBuffer[DType.int32]],
                     mut host: Optional[HostBuffer[DType.int32]]) raises:
    """Into the caller's empty `part` / `host`: the kept pair when it was made on `ctx`, else a new pair (SCAN_BLOCKS
    partials, SCAN_BLOCKS pinned words). The slot's lock word is held for the swap only."""
    var st = KFEAT_STAGE.get_or_create_ptr()
    var key = ctx_cache_key(ctx)
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](st[].lock.unsafe_ptr())
    shared_slot_lock(word)
    if st[].key == key:
        swap(part, st[].part)
        swap(host, st[].host)
    shared_slot_unlock(word)
    if not part or not host:
        part = ctx.enqueue_create_buffer[DType.int32](SCAN_BLOCKS)
        host = ctx.enqueue_create_host_buffer[DType.int32](SCAN_BLOCKS)


def _kfeat_scan_give(ctx: DeviceContext, mut part: Optional[DeviceBuffer[DType.int32]],
                     mut host: Optional[HostBuffer[DType.int32]]) raises:
    """Keep the caller's pair (made on `ctx`, its work drained) for the next call when the slot holds none or holds
    another context's; what the swap leaves in `part` / `host` is freed by the caller after this returns, never under
    the lock word."""
    var st = KFEAT_STAGE.get_or_create_ptr()
    var key = ctx_cache_key(ctx)
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](st[].lock.unsafe_ptr())
    shared_slot_lock(word)
    if not st[].part or st[].key != key:
        st[].key = key
        swap(part, st[].part)
        swap(host, st[].host)
    shared_slot_unlock(word)


# lane apple-fast-w3-kfeat: ACHI2_DEVSCAN's size gate. The device scan only
# from XN_ACHI2_DEVSCAN_MIN entries; below it the binding answers -2 and
# AdditiveChi2Sampler.fit keeps main's host `X.min()` (same refusals).
# From the two M3 points (one run per arm, w2-kfeat-achi2-*), with the
# board's n = 100,000 rows: taxi d = 11 (1.1M entries) host 0.9 / device
# 1.9 ms, istella d = 220 (22.0M) host 11.6 / device 2.9 ms. Host: about
# 0.34 ms + 0.51 ms per million entries (the sequential min); device: about
# 1.85 ms + 0.048 ms per million (the fixed upload-launch-wait round trip
# dominates, the 88 MB upload is ~1 ms). They cross at ~3.3M entries. The
# gate sits at 2^22 = 4,194,304 entries (16 MiB of float32), above the
# crossing, where the model gives device 2.05 vs host 2.49 ms: a margin
# larger than the 0.2 ms the same row moved between two main runs (taxi
# 0.7 board vs 0.9 A arm), so one noisy fixed cost cannot put a small X on
# the slower route. Taxi keeps main's route and time; istella keeps the
# device scan.
#
# lane apple-fast-no-narrow-2 (2026-10-04): the gate is REMOVED as
# benchmark-tuned (it was placed between taxi's 1.1M and istella's 22M
# entries so that each kept its faster route) and because below it the scan
# ran as a host minimum inside a FAST GPU fit (GPU path is GPU only). Every
# size now takes the device scan; replacement UNMEASURED (the old M3 point
# says taxi 0.9 -> 1.9 ms). `-D MOJOLEARN_LEGACY_NARROW_ACHI2_DEVSCAN`
# restores the 2^22-entry gate.
comptime XN_ACHI2_DEVSCAN_MIN = (1 << 22) if is_defined[
    "MOJOLEARN_LEGACY_NARROW_ACHI2_DEVSCAN"
]() else 1


def kfeat_first_negative(xaddr: Int, cnt: Int) raises -> Int:
    """The first flat index i < n with X[i] < 0 by bits (sign set, magnitude
    nonzero), or -1: one upload into a pooled buffer, one scan, one wait.
    -2 below XN_ACHI2_DEVSCAN_MIN entries: not scanned, the caller takes
    main's host minimum."""
    if cnt <= 0:
        return -1
    if cnt < XN_ACHI2_DEVSCAN_MIN:
        return -2
    if cnt > 2147483647:
        raise Error("x_neighbors_kfeat_first_negative: more than 2^31 - 1 entries")
    var src = FP(unsafe_from_address=xaddr)
    var best = NONFINITE_NONE
    var ctx = xn_ctx()
    # the call's own scan pair (taken from the kept one on this context, else made; given back below)
    var part = Optional[DeviceBuffer[DType.int32]]()
    var host = Optional[HostBuffer[DType.int32]]()
    _kfeat_scan_take(ctx, part, host)
    var blocks = _scan_blocks(cnt)
    var buf = pool_take["MojolearnXNeighborsKfeatScanV3"](ctx, cnt)
    ctx.enqueue_copy(dst_buf=buf, src_ptr=src)
    ctx.enqueue_function[negative_partial_kernel](
        part.value().unsafe_ptr(), buf.unsafe_ptr(), Int32(cnt),
        grid_dim=(blocks, 1, 1), block_dim=(SCAN_TPB, 1, 1),
    )
    var psub = part.value().create_sub_buffer[DType.int32](0, blocks)
    ctx.enqueue_copy(dst_ptr=host.value().unsafe_ptr(), src_buf=psub)
    ctx.synchronize()
    _ = psub^
    var hp = host.value().unsafe_ptr()
    for i in range(blocks):  # small-loop(blocks: at most SCAN_BLOCKS = 512 block partials, independent of the input): integer min of the scan's per-block answers, as core/device_scan _fold_partials
        var v = hp[unsafe_offset=i]
        if v < best:
            best = v
    # every launch on the pair was drained above: the pair goes back for the next call
    _kfeat_scan_give(ctx, part, host)
    pool_give["MojolearnXNeighborsKfeatScanV3"](buf^)
    return -1 if best == NONFINITE_NONE else Int(best)


struct _MT19937(Movable):
    """numpy's legacy RandomState(seed) stream as `_LegacyRandomState` sets
    it: init_genrand(seed), position 624 (the first draw twists), the
    standard tempering, `random()` = genrand_res53."""
    var mt: List[UInt32]
    var idx: Int

    def __init__(out self, seed: UInt32):
        self.idx = 624
        var mt = List[UInt32](capacity=624)
        mt.append(seed)
        var prev = UInt64(seed)
        for i in range(1, 624):
            var v = (UInt64(1812433253) * (prev ^ (prev >> 30)) + UInt64(i)) & UInt64(0xFFFFFFFF)
            mt.append(UInt32(v))
            prev = v
        self.mt = mt^

    def _twist(mut self):
        for k in range(624):
            var y = (self.mt[k] & UInt32(0x80000000)) | (self.mt[(k + 1) % 624] & UInt32(0x7FFFFFFF))
            var v = self.mt[(k + 397) % 624] ^ (y >> 1)
            if (y & UInt32(1)) != UInt32(0):
                v = v ^ UInt32(0x9908B0DF)
            self.mt[k] = v
        self.idx = 0

    def next_u32(mut self) -> UInt32:
        if self.idx >= 624:
            self._twist()
        var y = self.mt[self.idx]
        self.idx += 1
        y = y ^ (y >> 11)
        y = y ^ ((y << 7) & UInt32(0x9D2C5680))
        y = y ^ ((y << 15) & UInt32(0xEFC60000))
        y = y ^ (y >> 18)
        return y

    def random(mut self) -> Float64:
        """genrand_res53: (a * 2^26 + b) * 2^-53, a = u32 >> 5, b = u32 >> 6
        (every step exact in double)."""
        var a = Int(self.next_u32() >> 5)
        var b = Int(self.next_u32() >> 6)
        return (Float64(a) * 67108864.0 + Float64(b)) * (1.0 / 9007199254740992.0)


def _schi2_draw(seed: UInt32, count: Int, nc: Int, hz: FP, op: FP):
    """`_LegacyRandomState(seed)`: z[t] = pi/2 * random() for t < count
    (rs.random_sample(d * nc); flat order = draw order), rounded once to
    float32 (Array.from_list "<f4"), then the offsets 0 + 2 pi * random()
    (rs.uniform(0.0, 2 pi, nc)), rounded once. Main's words."""
    # math.pi / 2.0 and 2.0 * math.pi, bit for bit (both exact scalings of pi)
    var half_pi = bitcast[DType.float64](UInt64(0x3FF921FB54442D18))
    var two_pi = bitcast[DType.float64](UInt64(0x401921FB54442D18))
    var mt = _MT19937(seed)
    for t in range(count):
        hz[t] = Float32(half_pi * mt.random())
    for c in range(nc):
        op[c] = Float32(0.0 + two_pi * mt.random())


# (lane lock-fix2, 2026-12-10) `kfeat_schi2_fit` (the pre-LAZYW fit: host draw into the stage's `z`, one device
# round trip for the weights) was deleted here: no caller in src or tools; SkewedChi2Sampler's fits are
# `kfeat_schi2_draw` (LAZYW, below) and `kfeat_schi2_fit_idn`. Recoverable at 041386249a.


# ---------------------------------------------------------------- SCHI2_LAZYW
# lane apple-fast-w3-kfeat (2026-10-04), DEFAULT
# (bit 4; with SCHI2_MOJO_MT). After SCHI2_MOJO_MT the board's skewed-chi2
# taxi fit (d = 11, 256 components: 2,816 weights) is 1.5 ms against
# sklearn's 0.6; what is left is not the draw (microseconds) but the one
# GPU round trip that turns 11 KB of uniforms into the weights (upload,
# skew_weights_kernel, download, wait), and `transform` then pays two more
# (main's `_unary` log of X down to the host and back up, then
# `skew_transform`). Here:
#   fit       draws z = pi/2 * u (float32, main's words) and the offsets on
#             the host into the estimator's own arrays: NO device work;
#   transform ONE call, ONE wait: X up into a pooled buffer, main's
#             `unary_kernel` (log(x + skewedness)) into a pooled buffer that
#             stays on the device, the weights from z by main's
#             `skew_weights_kernel` on the first transform (downloaded
#             once into `random_weights_`; uploaded as words afterwards),
#             main's `skew_transform_kernel`, the result down;
#   random_weights_ read before any transform: one call (z up, kernel,
#             down, wait), the same words.
# Same kernels on the same words in the same order: every bit is main's.
# Fit + transform go from three waits to one.


def kfeat_schi2_draw(seed_word: Int, d: Int, nc: Int, z_out: Int, off_out: Int) raises:
    """p = [seed & 2^32-1, d, n_components]: z (d * nc float32 at z_out, the
    words main hands `skew_weights_kernel`) and `random_offset_` (nc at
    off_out). Host only: the draw is sklearn's sequential stream."""
    var seed = UInt32(seed_word & 0xFFFFFFFF)
    if d <= 0 or nc <= 0:
        raise Error("x_neighbors_kfeat_schi2_draw: n_features and n_components must be positive")
    var zp = FP(unsafe_from_address=z_out)
    var op = FP(unsafe_from_address=off_out)
    _schi2_draw(seed, d * nc, nc, zp, op)


def kfeat_schi2_weights(z_addr: Int, w_addr: Int, count: Int) raises:
    """`random_weights_` (n floats at w_addr) from z (n floats at z_addr):
    main's `skew_weights_kernel`, one wait."""
    if count <= 0:
        raise Error("x_neighbors_kfeat_schi2_weights: empty weights")
    var zp = FP(unsafe_from_address=z_addr)
    var wp = FP(unsafe_from_address=w_addr)
    var ctx = xn_ctx()
    var dz = pool_take["MojolearnXNeighborsKfeatSkewZV3"](ctx, count)
    var dw = pool_take["MojolearnXNeighborsKfeatSkewWV3"](ctx, count)
    ctx.enqueue_copy(dst_buf=dz, src_ptr=zp)
    ctx.enqueue_function[skew_weights_kernel](
        dz.unsafe_ptr(), dw.unsafe_ptr(), Int64(count),
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    ctx.enqueue_copy(dst_ptr=wp, src_buf=dw)
    ctx.synchronize()
    pool_give["MojolearnXNeighborsKfeatSkewZV3"](dz^)
    pool_give["MojolearnXNeighborsKfeatSkewWV3"](dw^)


def kfeat_schi2_transform(
    n: Int, d: Int, nc: Int, pending_word: Int,
    x_addr: Int, wz_addr: Int, w_out: Int, off_addr: Int, out_addr: Int, skewedness: Float64,
) raises:
    """SkewedChi2Sampler.transform under SCHI2_LAZYW. p = [n, d, nc, pending];
    a = [x (n*d), wz, w_out, off (nc), out (n*nc)]; f = [skewedness as
    float32]. pending = 1: wz is z, the weights are made here and written
    to w_out; 0: wz is `random_weights_` (w_out unused). The caller has
    made main's `X.min() <= -skewedness` refusal."""
    var pending = pending_word != 0
    if n <= 0 or d <= 0 or nc <= 0:
        raise Error("x_neighbors_kfeat_schi2_transform: need positive n, d, n_components")
    var nx = n * d
    var nw = d * nc
    var nz = n * nc
    if nx > 2147483647 or nz > 2147483647:
        raise Error("x_neighbors_kfeat_schi2_transform: more than 2^31 - 1 cells")
    var xp = FP(unsafe_from_address=x_addr)
    var wzp = FP(unsafe_from_address=wz_addr)
    var wop = FP(unsafe_from_address=w_out)
    var offp = FP(unsafe_from_address=off_addr)
    var outp = FP(unsafe_from_address=out_addr)
    var skew = Float32(skewedness)
    var ctx = xn_ctx()
    var dx = pool_take["MojolearnXNeighborsKfeatSkewTXV3"](ctx, nx)
    var dl = pool_take["MojolearnXNeighborsKfeatSkewTLV3"](ctx, nx)
    var dw = pool_take["MojolearnXNeighborsKfeatSkewWV3"](ctx, nw)
    var doff = pool_take["MojolearnXNeighborsKfeatSkewTOV3"](ctx, nc)
    var dres = pool_take["MojolearnXNeighborsKfeatSkewTRV3"](ctx, nz)
    ctx.enqueue_copy(dst_buf=dx, src_ptr=xp)
    # main's `_unary(X, _U_LOG, 1.0, skewedness)`: log(1 * x + skewedness)
    ctx.enqueue_function[unary_kernel](
        dx.unsafe_ptr(), dl.unsafe_ptr(), Int64(nx), Int64(U_LOG), Float32(1.0), skew,
        grid_dim=_grid(nx), block_dim=(BLOCK if nx > 1 else 1),
    )
    if pending:
        var dz = pool_take["MojolearnXNeighborsKfeatSkewZV3"](ctx, nw)
        ctx.enqueue_copy(dst_buf=dz, src_ptr=wzp)
        ctx.enqueue_function[skew_weights_kernel](
            dz.unsafe_ptr(), dw.unsafe_ptr(), Int64(nw),
            grid_dim=_grid(nw), block_dim=(BLOCK if nw > 1 else 1),
        )
        ctx.enqueue_copy(dst_ptr=wop, src_buf=dw)
        ctx.enqueue_copy(dst_buf=doff, src_ptr=offp)
        ctx.enqueue_function[skew_transform_kernel](
            dl.unsafe_ptr(), dw.unsafe_ptr(), doff.unsafe_ptr(), dres.unsafe_ptr(), Int64(n), Int64(d), Int64(nc),
            grid_dim=_grid(nz), block_dim=(BLOCK if nz > 1 else 1),
        )
        ctx.enqueue_copy(dst_ptr=outp, src_buf=dres)
        ctx.synchronize()
        pool_give["MojolearnXNeighborsKfeatSkewZV3"](dz^)
    else:
        ctx.enqueue_copy(dst_buf=dw, src_ptr=wzp)
        ctx.enqueue_copy(dst_buf=doff, src_ptr=offp)
        ctx.enqueue_function[skew_transform_kernel](
            dl.unsafe_ptr(), dw.unsafe_ptr(), doff.unsafe_ptr(), dres.unsafe_ptr(), Int64(n), Int64(d), Int64(nc),
            grid_dim=_grid(nz), block_dim=(BLOCK if nz > 1 else 1),
        )
        ctx.enqueue_copy(dst_ptr=outp, src_buf=dres)
        ctx.synchronize()
    pool_give["MojolearnXNeighborsKfeatSkewTXV3"](dx^)
    pool_give["MojolearnXNeighborsKfeatSkewTLV3"](dl^)
    pool_give["MojolearnXNeighborsKfeatSkewWV3"](dw^)
    pool_give["MojolearnXNeighborsKfeatSkewTOV3"](doff^)
    pool_give["MojolearnXNeighborsKfeatSkewTRV3"](dres^)


# ------------------------------------------------------- IDENTICAL sketch draws
# lane fix-k1-neighbors (2026-10-04), IDENTICAL, default ON, rollback
# `-D MOJOLEARN_IDN_XN_SKETCH_CTR_OFF` (or MOJOLEARN_IDN_ALL_OFF): the
# samplers' random tables from the counter-based generator in
# `x_neighbors/kfeat_rng.mojo`, one GPU thread per draw, instead of the
# MT19937 Python loop. The host column runs the same items
# (`kfeat_rng.op_kfeat_*_host`). Bits change for every integer seed (new
# tables), on all four columns together.


def kfeat_schi2_draw_idn_kernel(z: FP, off: FP, seed: UInt32, count_: Int64, nc_: Int64):
    var count = Int(count_)
    var total = count + Int(nc_)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < total:
        kfeat_schi2_draw_item(t, seed, count, z, off)


def kfeat_pcs_draw_idn_kernel(idx: IP, sgn: IP, seed: UInt32, nc_: Int64, total_: Int64):
    var total = Int(total_)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < total:
        kfeat_pcs_draw_item(t, seed, Int(nc_), idx, sgn)


def kfeat_schi2_fit_idn(seed_word: Int, d: Int, nc: Int, w_out: Int, off_out: Int) raises:
    """p = [seed & 2^32-1, d, n_components]: `random_weights_` (d x nc
    float32 at w_out) and `random_offset_` (nc at off_out). The draws, then
    main's `skew_weights_kernel` on z, both on the device; one wait."""
    var seed = UInt32(seed_word & 0xFFFFFFFF)
    if d <= 0 or nc <= 0:
        raise Error("x_neighbors_kfeat_schi2_fit_idn: n_features and n_components must be positive")
    if d * nc > 2147483647:
        raise Error("x_neighbors_kfeat_schi2_fit_idn: more than 2^31 - 1 draws")
    var count = d * nc
    var wp = FP(unsafe_from_address=w_out)
    var op = FP(unsafe_from_address=off_out)
    var ctx = xn_ctx()
    var dz = ctx.enqueue_create_buffer[DType.float32](count)
    var dw = ctx.enqueue_create_buffer[DType.float32](count)
    var doff = ctx.enqueue_create_buffer[DType.float32](nc)
    ctx.enqueue_function[kfeat_schi2_draw_idn_kernel](
        dz.unsafe_ptr(), doff.unsafe_ptr(), seed, Int64(count), Int64(nc),
        grid_dim=_grid(count + nc), block_dim=BLOCK,
    )
    ctx.enqueue_function[skew_weights_kernel](
        dz.unsafe_ptr(), dw.unsafe_ptr(), Int64(count),
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    ctx.enqueue_copy(dst_ptr=wp, src_buf=dw)
    ctx.enqueue_copy(dst_ptr=op, src_buf=doff)
    ctx.synchronize()
    _ = dz^
    _ = dw^
    _ = doff^


def kfeat_pcs_draw_idn(seed_word: Int, nc: Int, total: Int, idx_out: Int, sgn_out: Int) raises:
    """p = [seed & 2^32-1, n_components, degree * n_features]: `indexHash_`
    and `bitHash_` (int32, flat) at idx_out / sgn_out, drawn on the device;
    one wait."""
    var seed = UInt32(seed_word & 0xFFFFFFFF)
    if nc <= 0 or total <= 0:
        raise Error("x_neighbors_kfeat_pcs_draw_idn: sizes must be positive")
    if total > 2147483647:
        raise Error("x_neighbors_kfeat_pcs_draw_idn: more than 2^31 - 1 draws")
    var ip = IP(unsafe_from_address=idx_out)
    var sp = IP(unsafe_from_address=sgn_out)
    var ctx = xn_ctx()
    var didx = ctx.enqueue_create_buffer[DType.int32](total)
    var dsgn = ctx.enqueue_create_buffer[DType.int32](total)
    ctx.enqueue_function[kfeat_pcs_draw_idn_kernel](
        didx.unsafe_ptr(), dsgn.unsafe_ptr(), seed, Int64(nc), Int64(total),
        grid_dim=_grid(total), block_dim=BLOCK,
    )
    ctx.enqueue_copy(dst_ptr=ip, src_buf=didx)
    ctx.enqueue_copy(dst_ptr=sp, src_buf=dsgn)
    ctx.synchronize()
    _ = didx^
    _ = dsgn^
