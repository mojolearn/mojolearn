# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KEPT INPUTS OF THE METRIC FUNCTION ENTRIES (2026-12-17): what a metric called through the C functions keeps in
the calling thread's caller-held resident scope (core/resident_scope.mojo), so that a second call on the same
buffers uploads nothing. The old Python package's `resident()` block kept every metric's inputs on the device (e8b04101e1^
bindings/metrics_slot_door.mojo); through C, label codes, narrowed labels and the cluster and ranking metrics' inputs
were uploaded on every call.

  `fn_kept_open`    once per call: whether anything can be kept (an image with the resident store and a scope open on
                    the calling thread). False on the CPU column at compile time; on a host image one compare;
                    otherwise one named-slot probe and one atomic load. Every helper below is called only after it
                    answered True, so a call outside every scope pays that one test and nothing else (no allocation,
                    no lock).
  `fn_kept_codes`   a label vector's codes over its own classes (metrics/metrics_fn_labels.mojo `fn_lab`: a fixed
                    function of the caller's label words), kept under the caller's label buffer
                    (`resident_codes_slot`); the program or the table entry maps them through the call's class table
                    (core/arena_prog_run.mojo MetricKeptInputs).
  `fn_kept_raw`     a label vector's int32 words (`fn_i32_labels`): the caller's own int32 buffer in the scope's x_prep
                    cache, or int64 labels' narrowed copy kept under the caller's buffer.
  `fn_kept_signed`  int32 labels' signed codes (core/labels_score_encode.mojo `score_encode_signed`), kept under the
                    caller's label buffer.
  `fn_kept_input`   a buffer the admission hands the entry as is (the caller's own, or the scope's kept conversion of
                    it: core/resident_scope.mojo `resident_conversion`), in the scope's x_prep cache.
  `fn_kept_lab`     a side's codes: a lent side's own slot (lane w911), else `fn_kept_codes`.
  `fn_kept_buffer`  `fn_kept_input` entered in the call's MetricKeptInputs (core/arena_prog_run.mojo).
  `fn_code_input`   the address a program or table entry reads as a label vector's codes through a class table: the
                    side's own codes kept (the table applied first by the program, or on the device by the cluster
                    table's CLUSTER_OP_SLOTS), else the host map as before.
The entries hand their MetricKeptInputs to a program run on the route (`MetricRoute.with_kept`) or to the cluster
table's device-input form (metrics/metrics_cluster_table.mojo `cluster_slots_run`).
Each answers the slot, or -1 (the words stay on the host and the run uploads them as before). The same words reach the
kernels either way: the same bits.
"""
from core.arena_prog_run import MetricRoute, MetricKeptInputs
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from core.abi.abi_core import MEMBER_SCOPE_NONE
from core.fold_x_word import fold_x_slot
from metrics.metrics_fn_labels import FnLab, fn_mapped
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.resident_scope import (
    resident_active, resident_codes_slot, resident_input_slot, resident_kept_slot, RESIDENT_NARROW_I32_PREFIX,
    RESIDENT_SIGNED_I32_PREFIX, RESIDENT_SIGNED_I64_PREFIX,
)


def fn_kept_open(route: MetricRoute) -> Bool:
    """Whether this call can keep inputs (module note). Once per call."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    if not route.store:
        return False
    return resident_active() != MEMBER_SCOPE_NONE


def fn_kept_codes(route: MetricRoute, key_address: Int, dtype: Int, codes: List[Int32], n: Int) raises -> Int:
    """The slot of one side's `n` codes over its own classes, kept under the caller's label buffer at `key_address`
    (int32 or int64 labels; TEXT labels and float labels are not kept: -1)."""
    if dtype != MEMBER_I32 and dtype != MEMBER_I64:
        return -1
    var wide = dtype == MEMBER_I64
    return resident_codes_slot(route.program, key_address, 2 * n if wide else n, wide, Int(codes.unsafe_ptr()), n)


def fn_kept_raw(route: MetricRoute, key_address: Int, dtype: Int, words_address: Int, n: Int) raises -> Int:
    """The slot of a label vector's `n` int32 words at `words_address` (`fn_i32_labels`' answer): int32 labels are the
    caller's buffer itself (the x_prep cache), int64 labels' narrowed copy is kept under the caller's buffer at
    `key_address`; -1 otherwise."""
    if dtype == MEMBER_I32:
        return resident_input_slot(route.program, key_address, n)
    if dtype == MEMBER_I64:
        return resident_kept_slot(route.program, String(RESIDENT_NARROW_I32_PREFIX), key_address, 2 * n,
                                  words_address, n)
    return -1


def fn_kept_signed(route: MetricRoute, key_address: Int, dtype: Int, codes_address: Int, n: Int) raises -> Int:
    """The slot of the `n` signed codes at `codes_address` of the caller's int32 or int64 labels at `key_address`
    (`score_encode_signed` over the int32 words), kept under that buffer; -1 otherwise."""
    if dtype == MEMBER_I32:
        return resident_kept_slot(route.program, String(RESIDENT_SIGNED_I32_PREFIX), key_address, n, codes_address, n)
    if dtype == MEMBER_I64:
        return resident_kept_slot(route.program, String(RESIDENT_SIGNED_I64_PREFIX), key_address, 2 * n,
                                  codes_address, n)
    return -1


def fn_kept_input(route: MetricRoute, address: Int, words: Int) raises -> Int:
    """The slot of the `words` 4-byte words the admission handed the entry at `address` (a float32 array, weights),
    in the scope's x_prep cache; -1 for none (0) or below the floor. A hand-off word (an array lent on the device, lane
    w911) is its own slot."""
    if address == 0:
        return -1
    if address < 0:
        return fold_x_slot(address)
    return resident_input_slot(route.program, address, words)


def fn_kept_lab(route: MetricRoute, key_address: Int, dtype: Int, lab: FnLab) raises -> Int:
    """The slot of one side's codes: a lent side's own (`FnLab.slot`), else `fn_kept_codes`' (-1 outside a scope)."""
    if lab.slot >= 0:
        return lab.slot
    return fn_kept_codes(route, key_address, dtype, lab.codes, lab.n)


def fn_kept_buffer(route: MetricRoute, keeping: Bool, address: Int, words: Int, mut kept: MetricKeptInputs) raises:
    """`fn_kept_input` entered in `kept` (`keeping`: `fn_kept_open`'s answer; nothing when False or for address 0). An
    array lent on the device (a hand-off word: below 0) is entered in every call: its slot is where its words are."""
    if address == 0 or (not keeping and address > 0):
        return
    kept.add(address, fn_kept_input(route, address, words), List[Int32]())


def fn_code_input(route: MetricRoute, keeping: Bool, key_address: Int, dtype: Int, lab: FnLab,
                  var table: List[Int32], mut kept: MetricKeptInputs, mut mapped: List[Int32]) raises -> Int:
    """THE CODE INPUT of a program or table entry: the address to hand it as a label vector's codes through `table`
    (its class -> code table: the flags of a positive label, the indices in an order). Inside a caller-held scope
    (`keeping`) with the side kept (`fn_kept_codes`): the side's own codes, entered in `kept` with `table`, which the
    program or the table entry applies first (the same codes reach the kernel). Otherwise the host map
    (`fn_mapped`) into `mapped`, as before. A side lent on the device (lane w911: `FnLab.slot`) is entered as a kept one
    is, in every call: its codes never cross. Once per code vector per call."""
    var slot = lab.slot
    if keeping and slot < 0:
        slot = fn_kept_codes(route, key_address, dtype, lab.codes, lab.n)
    if slot >= 0:
        kept.add(Int(lab.codes.unsafe_ptr()), slot, table^)
        return Int(lab.codes.unsafe_ptr())
    mapped = fn_mapped(lab.codes, table)
    return Int(mapped.unsafe_ptr())
