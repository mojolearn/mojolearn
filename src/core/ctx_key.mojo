# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Device-context key for process caches (lane/fam2-lm, 2026-10-04).

A process cache that holds device or pinned host buffers must not hand a
buffer created on one `DeviceContext` to a launch on another: the two-GPU
drivers (`DeviceContext(device_id=rank)`) run two contexts in one process.
`ctx_cache_key(ctx)` is the key such a cache indexes its entries by: the
context itself (its runtime handle's address; lane/review-fixes, it was
the device id).

`ctx_cache_slot(ids, ctx)` finds the key in a cache's `ids` list and returns
its index, or -1 when the context has no entry yet (the cache then appends
its buffers and the key, in that order, so a raise in an allocation leaves
no key without buffers).

CONCURRENT CONTEXTS (audit-driver, 2026-12-08). A multi-GPU fit or training step (autograd/model.mojo THE
DEVICE-COUNT RULE) runs one host thread a device, each on its own context, through the same caches. A context's
entry is only ever used by its own thread; what two threads share is the cache's lists. So:
  * every such cache reserves `CTX_CACHE_RESERVE` entries when it is made, so an append never moves the storage a
    reader on another context is scanning (memory reasoning: one entry a live device context; a process holds a few
    contexts a GPU at most, never this many);
  * a context's first use appends under the cache's lock word (`ctx_cache_lock`), after a second scan under it, so
    two contexts' first uses never append at once; every later use takes no lock (one scan, as before);
  * the planned fit places every rank's entries before its shards run (autograd/block_step_ops.mojo
    `block_kernels_place`), so its threads only read the lists.
A one-device run takes the same path: its first use takes the lock once a process, nothing after.
"""
from std.atomic import Atomic, Ordering
from std.memory import MutPointer
from max.gpu.host import DeviceContext

comptime CTX_CACHE_RESERVE = 64
"""Entries a context-keyed cache reserves when it is made (module note CONCURRENT CONTEXTS)."""

# TOMBSTONE: MOJOLEARN_IDN_CACHE_CTX_KEY_OFF (old path: key 0 for every context, the one-context first-pass caches; no A/B recorded) deleted 2026-11-15 by lane/expdel2-03-base; code recoverable at afc5c11e5b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CACHE_CTX_KEY_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (its term here, the same key-0 old path) deleted 2026-11-15 by lane/expdel2-03-base; code recoverable at afc5c11e5b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-03-base.patch.


def ctx_cache_key(ctx: DeviceContext) raises -> Int:
    """lane/review-fixes: the key is the CONTEXT, not its device id. Two
    contexts on one GPU have two streams, and a cached workspace used
    without a wait (the Mamba GEMM workspace) must never be shared between
    them. The key is the address of the context's runtime handle: copies of
    one context share it, a second `DeviceContext` on the same GPU does not,
    and a cached buffer keeps its context alive, so an address is never
    reused while a cache holds an entry under it."""
    # TOMBSTONE: MOJOLEARN_IDN_CACHE_CTX_KEY_DEVICE_ID (opt-in device-id key instead of the context handle; no A/B recorded) deleted 2026-11-15 by lane/expdel2-03-base; code recoverable at b789195239.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CACHE_CTX_KEY_DEVICE_ID.patch; record in docs/TOMBSTONES.md.
    # _handle is Optional[pointer] in Mojo 1.0 (box-run-2 compile fix).
    return Int(ctx._handle.value())


def ctx_cache_slot(ids: List[Int], ctx: DeviceContext) raises -> Int:
    return ctx_cache_find(ids, ctx_cache_key(ctx))


def ctx_cache_find(ids: List[Int], key: Int) -> Int:
    """The index of `key` in a cache's `ids`, or -1. Non-raising (the locked second scan of a first use)."""
    for i in range(len(ids)):  # small-loop(ids: cached device contexts): one entry per live device context
        if ids[i] == key:
            return i
    return -1


comptime CTX_CACHE_FULL_TEXT = (
    "RuntimeError: mojolearn: more than 64 device contexts use one process cache; its storage is reserved for 64 so"
    + " readers on other contexts take no lock"
)


@always_inline
def ctx_cache_full(count: Int) -> Bool:
    """True when a cache already holds CTX_CACHE_RESERVE entries (lane concurrency): one more append would move the
    reserved storage under a lock-free reader on another context. The first-use append refuses instead, after its
    unlock (`CTX_CACHE_FULL_TEXT`). One compare, first use only."""
    return count >= CTX_CACHE_RESERVE


def ctx_cache_lock(word: MutPointer[Int64, MutUntrackedOrigin]):
    """Take a cache's lock word (held for one context's first-use append; module note CONCURRENT CONTEXTS)."""
    while True:  # driver-loop: spin on a cache's lock word (held for one append)
        var expected = Int64(0)
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.RELAXED,
        ](word, expected, Int64(1)):
            return


def ctx_cache_unlock(word: MutPointer[Int64, MutUntrackedOrigin]):
    Atomic.store[ordering=Ordering.RELEASE](word, Int64(0))
