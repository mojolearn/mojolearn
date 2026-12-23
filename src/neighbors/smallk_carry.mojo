# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The small-k selector's carry insertion, one body for the device kernel and the host replay (lane one-body-2,
2026-12-02).

A list holds the `k` smallest composite keys seen so far, ascending, padded with the sentinel. A new key `pending`
is rejected unless it is below the list's last key (a rejected item does no list maintenance); otherwise it walks
the slots ascending, and at each slot whose key it is below the two swap, so the smaller stays and the larger
carries on. The keys are unique (the index half), so the list stays strictly ascending.

The list storage differs by column and nothing else does: the device kernel
(`neighbors/checks/select_smallk_identical_candidate.mojo::smallk_identical_kernel`) keeps it in one register
vector (`SmallkSimdKeys`, `k <= SMALLK_LIMIT`), the host (`core/knn_host_predict.mojo::host_select_k`) in memory for
any `k` (`SmallkPtrKeys`). Both wrappers are `@always_inline` field reads and writes, so each column compiles to
the loop it ran before.

Nothing here imports a GPU module.
"""


trait SmallkKeyList:
    def key(self, slot: Int) -> UInt64: ...

    def set_key(mut self, slot: Int, value: UInt64): ...


@fieldwise_init
struct SmallkSimdKeys[W: Int](SmallkKeyList):
    """The device's list: one register vector of `W` keys."""

    var keys: SIMD[DType.uint64, Self.W]

    @always_inline
    def key(self, slot: Int) -> UInt64:
        return self.keys[slot]

    @always_inline
    def set_key(mut self, slot: Int, value: UInt64):
        self.keys[slot] = value


@fieldwise_init
struct SmallkPtrKeys(SmallkKeyList):
    """The host's list: `k` keys in memory the caller owns and keeps alive."""

    var keys: MutPointer[UInt64, MutUntrackedOrigin]  # (a struct field may not hold an AnyOrigin pointer)

    @always_inline
    def key(self, slot: Int) -> UInt64:
        return self.keys.unsafe_load(slot)

    @always_inline
    def set_key(mut self, slot: Int, value: UInt64):
        self.keys.unsafe_store(slot, value)


@always_inline
def smallk_carry_insert[L: SmallkKeyList](mut keys: L, key: UInt64, k: Int):
    """Offer `key` to the ascending `k`-list `keys` (module docstring)."""
    var pending = key
    if pending < keys.key(k - 1):
        for slot in range(k):
            if pending < keys.key(slot):
                var previous = keys.key(slot)
                keys.set_key(slot, pending)
                pending = previous
