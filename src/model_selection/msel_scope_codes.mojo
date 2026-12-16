# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A splitter's label codes kept in the `resident()` scope BY THE CALLER'S
LABEL BUFFER (lane gd-rf-msel, 2026-11-25).

StratifiedKFold's program route puts the n int32 class codes of y into the
program image's x_prep store once per split call (bindings/msel_split_plan_run.mojo
`MselProgSlot`) and frees them after the plan. The codes are a fixed function
of y's words (the label UNPACK of bindings/msel_split_door.mojo), so inside a
scope they are kept in the scope's own cache for model selection's codes
(prefix `MSEL_CODES_PREFIX`, on the same x_prep store; never the "x_prep"
cache, whose entries hold the words found at their key) under the KEY of the
caller's y buffer (its address and its 4-byte word count), pinned by the
cache: the second split call on the same y in the scope finds the slot (a
hit) and uploads nothing. The scope's close frees the slot into the x_prep
store (bindings/arena_cache_run.mojo `_family_store_note`).

The same y always gives the same codes (the label form and the class count
are read from y's words), so a found entry holds what the put would upload.
A caller that rewrites y inside a scope breaks every identity-keyed resident
input in the same way; that is the scope's contract.

THE HELPER TABLE'S STORE (lane gd-rf-msel, 2026-11-25). The stratified
default folds put their codes into the model-selection helper table's own
store (`MselHeld`, MH_STORE_PUT) and run MH_FOLD_IDS_RES there. That store is
a family store under its own prefix (`MSEL_HELPER_CODES_PREFIX`) with its own
operation numbers (`msel_helper_store_ops`: MH_STORE_PUT 21, which counts
bytes; MH_STORE_FREE 15; no live operation), registered with the scope
through bindings/arena_cache_run.mojo's per-family op map, so the scope's
close frees its slots with MH_STORE_FREE.

No Python object; called with the interpreter lock released.

BEHIND THE C INTERFACE (lane caps-behind-c, 2026-12-10). The door that kept the codes (e8b04101e1^
bindings/msel_scope_rows_door.mojo `msel_scope_codes_slot`, `msel_scope_helper_codes_id`) was deleted with bindings/,
and the C route always passed no kept slot, so a split inside the caller-held resident scope of the C library
(core/resident_scope.mojo `resident_open`, the old `resident()` block restored) uploaded its codes on every call. The
two slot answers are here now, for every language: `msel_scope_codes_slot` (StratifiedKFold's program route) and
`msel_scope_helper_codes_id` (the stratified default folds). The key is the codes buffer the core encoded from y
(its address and n 4-byte words), stamped WHOLE by `resident_scope_block` (a core-made buffer's address is reused
by the next call: a changed stamp drops the old device copy first, the identity rule of core/resident_scope.mojo),
so the same labels in the scope find the slot and upload nothing; other labels at a reused address are put afresh.
COST: outside every caller-held scope one named-slot probe and one atomic load per split call (`resident_active`);
inside one, the whole stamp of the n codes (one parallel read) and one cache lookup. Same words, same bits.
"""
from core.arena_cache_run import (
    ArenaCachePut, ArenaStoreOps, arena_store_ops_transport, arena_scope_cache, arena_cache_put, arena_cache_free,
)
from core.arena_state import ARENA_CACHES, arena_handle
from core.entry_table import EntryRef
from core.member_abi import MEMBER_SCOPE_NONE
from core.resident_scope import resident_active, resident_scope_block
from model_selection.msel_entry_table import MH_STORE_PUT, MH_STORE_FREE
from core.msel_split_words import MselSplitRoute
from model_selection.msel_split_plan_run import (
    MselCodes, msel_prog_store, msel_stratified_on_slot, msel_default_folds_stored,
)

#: The scope cache of model selection's label codes on the program image's
#: x_prep store (StratifiedKFold's program route).
comptime MSEL_CODES_PREFIX = "msel_codes"
#: The scope cache of model selection's label codes in the helper table's own
#: store (the stratified default folds, `MselHeld`).
comptime MSEL_HELPER_CODES_PREFIX = "msel_helper_codes"


@always_inline
def msel_helper_store_ops() -> ArenaStoreOps:
    """The helper table store's operation numbers: put MH_STORE_PUT (a byte
    count), free MH_STORE_FREE, no live-slot operation."""
    return ArenaStoreOps(MH_STORE_PUT, MH_STORE_FREE, -1, True)


def msel_scope_codes_put(scope: Int, store: EntryRef, key_address: Int, key_words: Int, codes_address: Int,
                         n: Int, pin: Int) raises -> ArenaCachePut:
    """`msel_scope_codes_put` on the x_prep transport entry `store`, prefix
    `MSEL_CODES_PREFIX`."""
    return msel_scope_codes_put(scope, store, arena_store_ops_transport(), String(MSEL_CODES_PREFIX), key_address,
                                key_words, codes_address, n, pin)


def msel_scope_codes_put(scope: Int, store: EntryRef, ops: ArenaStoreOps, prefix: String, key_address: Int,
                         key_words: Int, codes_address: Int, n: Int, pin: Int) raises -> ArenaCachePut:
    """The slot of the `n` int32 codes at `codes_address` kept under the key
    (`key_address`, `key_words`) of the caller's label buffer in `scope`'s
    `prefix` cache on the family store `store` (operation numbers `ops`):
    found (a hit; nothing goes up), or put once and published with `pin`
    (`.pinned`: the cache kept the pin; else the caller drops it). A lost
    publication race frees this call's own slot."""
    var word = arena_scope_cache(scope, store, ops, prefix)
    var lookup = ARENA_CACHES.acquire(arena_handle(word))
    var found = lookup[].find(key_address, key_words, True)
    if found >= 0:
        return ArenaCachePut(found, False)
    var store_id = arena_cache_put(store, ops, codes_address, n)
    var kept = store_id
    try:
        # Acquire after the put: a cache released meanwhile refuses here.
        var lease = ARENA_CACHES.acquire(arena_handle(word))
        kept = lease[].publish(key_address, key_words, store_id, pin)
    except error:
        try:
            arena_cache_free(store, ops, store_id)
        except cleanup_error:
            raise Error("RuntimeError: label codes publication failed: " + String(error)
                        + "; cleanup of the unpublished slot " + String(store_id) + " also failed: "
                        + String(cleanup_error))
        raise error^
    if kept != store_id:
        arena_cache_free(store, ops, store_id)
        return ArenaCachePut(kept, False)
    return ArenaCachePut(store_id, True)


def msel_scope_codes_slot(route: MselSplitRoute, labels: MselCodes, form: Int, k: Int) raises -> Int:
    """StratifiedKFold's codes slot kept by the calling thread's caller-held resident scope (module note, BEHIND THE C
    INTERFACE), or -1: no scope (also the CPU column, `resident_scope_block`), a plan that reads no program slot
    (`msel_stratified_on_slot`), or codes below the scope's floor; the plan then puts and frees its own slot as before.
    `labels` the core's codes, alive through the plan. Once per split call."""
    if resident_active() == MEMBER_SCOPE_NONE:
        return -1
    if labels.n <= 0 or labels.address == 0 or not msel_stratified_on_slot(route, labels, form, k):
        return -1
    var block = List[Int]()
    if resident_scope_block(labels.address, labels.n, block) == 0:
        return -1
    var put = msel_scope_codes_put(block[0], msel_prog_store(route), labels.address, labels.n, labels.address,
                                   labels.n, block[1])
    _ = len(block)  # its scope and pin words are read above
    return put.store_id


def msel_scope_helper_codes_id(route: MselSplitRoute, n: Int, k: Int, codes: MselCodes, coded: Bool,
                               sabotage: Bool) raises -> Int:
    """The stratified default folds' codes block kept by the calling thread's caller-held resident scope in the
    model-selection helper table's own store (prefix MSEL_HELPER_CODES_PREFIX, its operation numbers
    `msel_helper_store_ops` registered with the scope's first cache), or -1 (no scope, a plan that puts no codes:
    `msel_default_folds_stored`, codes below the floor; the plan then puts and frees its own block as before). Once
    per default-folds plan."""
    if resident_active() == MEMBER_SCOPE_NONE:
        return -1
    if codes.address == 0 or not msel_default_folds_stored(n, k, codes, coded, sabotage):
        return -1
    var block = List[Int]()
    if resident_scope_block(codes.address, codes.n, block) == 0:
        return -1
    var put = msel_scope_codes_put(block[0], route.helpers, msel_helper_store_ops(), String(MSEL_HELPER_CODES_PREFIX),
                                   codes.address, codes.n, codes.address, codes.n, block[1])
    _ = len(block)  # its scope and pin words are read above
    return put.store_id
