# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The BPE device constants, state words and prefix-scan kernels the GPU tokenizer shares
(`tokenizer/gpu/*`), and `BpeMerges`, the merge list a device trainer hands back.

Ported from lane/apple-fast-bpe (3355d37b3, 2026-10-03). The FAST Apple device trainer and encoder
that lived here (opt-in `-D MOJOLEARN_BPE_*` arms, never measured) were deleted 2026-12-03 by
lane/purge-classical; the GPU tokenizer (`tokenizer/gpu/bpe_gpu.mojo`) is the device path.
"""
# TOMBSTONE: MOJOLEARN_BPE_ALL, MOJOLEARN_BPE_TRAIN_DEVICE, MOJOLEARN_BPE_ENCODE_DEVICE, MOJOLEARN_BPE_MERGE_BATCH,
# MOJOLEARN_BPE_GROUP_FILTER, MOJOLEARN_BPE_LIVEBUF (never measured Apple fast opt-in arms; first deleted 2026-11-15 by
# lane/expdel2-30-neural, restored 2026-11-15) deleted again 2026-12-03 by lane/purge-classical; code recoverable at
# c5085ac112. Gone with them: the group/top-K/select/apply training kernels, the pre-token encode, pack and count
# kernels, BpeMem and its pools, BpeDeviceTable, bpe_train_merges_device and bpe_encode_batch_device.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_BPE_ALL.purge-classical.patch; record in docs/TOMBSTONES.md.
# The first deletion's markers (2026-11-15, lane/expdel2-30-neural):
# TOMBSTONE: MOJOLEARN_BPE_ALL (unmeasured bundle, EXP:660 OPEN) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_BPE_ALL.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_BPE_ALL: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# TOMBSTONE: MOJOLEARN_BPE_TRAIN_DEVICE (unmeasured opt-in arm, EXP:666 OPEN) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_BPE_TRAIN_DEVICE.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_BPE_TRAIN_DEVICE: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# TOMBSTONE: MOJOLEARN_BPE_ENCODE_DEVICE (unmeasured opt-in arm, EXP:662 OPEN) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_BPE_ENCODE_DEVICE.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_BPE_ENCODE_DEVICE: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# TOMBSTONE: MOJOLEARN_BPE_MERGE_BATCH (unmeasured opt-in arm, EXP:665 OPEN) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_BPE_MERGE_BATCH.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_BPE_MERGE_BATCH: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# TOMBSTONE: MOJOLEARN_BPE_GROUP_FILTER (unmeasured opt-in arm, EXP:663 OPEN) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_BPE_GROUP_FILTER.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_BPE_GROUP_FILTER: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# TOMBSTONE: MOJOLEARN_BPE_LIVEBUF (unmeasured opt-in arm, EXP:664 OPEN) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_BPE_LIVEBUF.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_BPE_LIVEBUF: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

comptime I32P = MutPointer[Int32, MutAnyOrigin]

#: threads per block of the per-group, per-pre-token and per-document kernels
comptime BPE_TPB = 128
#: blocks (and threads per block) of the top-K partial pass; the block-sums scan is ONE
#: threadgroup of BPE_RT threads
comptime BPE_RB = 256
comptime BPE_RT = 256

# state words
comptime S_DONE = 0
comptime S_NM = 1
comptime S_TIES = 2
comptime S_NSEL = 3
comptime S_NOCC = 4
comptime S_FAIL = 5
comptime S_BASE = 6
comptime S_TOTAL = 7
comptime S_LEN = 8

comptime FNV_OFFSET64: UInt64 = 14695981039346656037
comptime FNV_PRIME64: UInt64 = 1099511628211


# ------------------------------------------------------------------ device helpers


@always_inline
def _gtid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def bpe_scan_block_kernel(cnt: I32P, pfx: I32P, bsum: I32P, npre: Int64):
    """Block b's exclusive prefix of the per-pre-token id counts into pfx, and its total into
    bsum[b]: a Hillis-Steele scan of BPE_TPB entries in threadgroup memory. Integer adds, so the
    result does not depend on the order the adds ran in."""
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var i = b * BPE_TPB + tid
    var sh = stack_allocation[BPE_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var own = Int32(0)
    if i < Int(npre):
        own = cnt[unsafe_offset=i]
    sh[unsafe_offset=tid] = own
    barrier()
    var off = 1
    while off < BPE_TPB:
        var add = Int32(0)
        if tid >= off:
            add = sh[unsafe_offset=tid - off]
        barrier()
        sh[unsafe_offset=tid] = sh[unsafe_offset=tid] + add
        barrier()
        off *= 2
    if i < Int(npre):
        pfx.unsafe_store(i, sh[unsafe_offset=tid] - own)
    if tid == BPE_TPB - 1:
        bsum.unsafe_store(b, sh[unsafe_offset=tid])


def bpe_scan_sums_kernel(bsum: I32P, st: I32P, nblk: Int64):
    """ONE threadgroup of BPE_RT threads over the nblk block totals (pre-tokens / BPE_TPB of them):
    each thread sums a contiguous chunk, the chunk sums are scanned in threadgroup memory, and each
    thread rewrites its chunk as the exclusive prefix. The grand total goes to st[S_TOTAL]."""
    var tid = Int(thread_idx.x)
    var nb = Int(nblk)
    var per = (nb + BPE_RT - 1) // BPE_RT
    var lo = min(tid * per, nb)
    var hi = min(lo + per, nb)
    var sh = stack_allocation[BPE_RT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var own = Int32(0)
    for j in range(lo, hi):
        own += bsum[unsafe_offset=j]
    sh[unsafe_offset=tid] = own
    barrier()
    var off = 1
    while off < BPE_RT:
        var add = Int32(0)
        if tid >= off:
            add = sh[unsafe_offset=tid - off]
        barrier()
        sh[unsafe_offset=tid] = sh[unsafe_offset=tid] + add
        barrier()
        off *= 2
    var run = sh[unsafe_offset=tid] - own
    for j in range(lo, hi):
        var v = bsum[unsafe_offset=j]
        bsum.unsafe_store(j, run)
        run += v
    if tid == BPE_RT - 1:
        st.unsafe_store(S_TOTAL, sh[unsafe_offset=tid])


def bpe_scan_add_kernel(pfx: I32P, bsum: I32P, st: I32P, npre: Int64):
    """pfx becomes the global exclusive prefix (npre + 1 entries, the last one the total)."""
    var i = _gtid()
    if i < Int(npre):
        pfx.unsafe_store(i, pfx[unsafe_offset=i] + bsum[unsafe_offset=i // BPE_TPB])
    elif i == Int(npre):
        pfx.unsafe_store(i, st[unsafe_offset=S_TOTAL])


struct BpeMerges(Movable):
    """What the device trainer hands back: the merges as (left, right) id pairs back to back
    (2 * n_merges int32), and the host trainer's tie count."""

    var pairs: List[Int32]
    var n_merges: Int
    var n_ties: Int

    def __init__(out self, n_words: Int):
        self.pairs = List[Int32](length=max(n_words, 1), fill=Int32(0))
        self.n_merges = 0
        self.n_ties = 0
