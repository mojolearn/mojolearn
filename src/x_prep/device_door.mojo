# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE DOOR: the device work of core/io that takes several steps of the store, done in one call of the store's entry
(core/transport_abi.mojo XP_DEV_DOOR; the numbers and layouts are core/io/door_numbers.mojo). Compiled by the library that
owns the store and by no other, so an edit here rebuilds that one.

Each body ran before in the caller's library as two or more calls through the same entry. A slot made here belongs to the
caller; one made by a body that then fails is freed before the error leaves. A caller's List is filled in place: its
library and this one share one allocator (core/split_unit.mojo, the lists a unit extends)."""
from core.io.door_numbers import (
    DOOR_LABEL_CODES, DOOR_RECODED, DOOR_LABELLED, DOOR_WIDENED, DOOR_SHUFFLES, DOOR_ENTRIES,
)
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE
from x_prep.answer_labels_device import answer_labels_device
from x_prep.dense_entries_device import dense_entries_device
from x_prep.fit_words_device import codes_mapped_device
from x_prep.inspection_device import shuffles_device
from x_prep.label_codes_device import label_codes_device
from x_prep.placed_device import widened_device


def _made(words: Int) raises -> Int:
    """A fresh slot of `words` four-byte words."""
    return X_PREP_STORE.get_or_create_ptr()[].create(x_prep_ctx(), max(words, 1))


def _freed(slot: Int) raises:
    X_PREP_STORE.get_or_create_ptr()[].free(x_prep_ctx(), slot)


def _label_codes(src: Int, n: Int, integer: Int, classes_at: Int) raises -> Int:
    """A fit's labels as int32 class codes in a fresh slot; the distinct labels' 64-bit words, ascending, into the caller's
    list. The words are the fit's own answer, not a step's input: no crossing is counted."""
    var said = List[Int64](length=2, fill=Int64(0))
    var slot = label_codes_device(src, n, integer, Int(said.unsafe_ptr()))
    if slot < 0:
        return -1
    var count = Int(said[0])  # (written through its address above)
    var words = Int(said[1])
    var found = List[UInt64](length=count, fill=UInt64(0))
    try:
        X_PREP_STORE.get_or_create_ptr()[].read(x_prep_ctx(), words, Int(found.unsafe_ptr()), 2 * count)
        _freed(words)
    except error:
        # (audit w1185a) as the caller's three calls did it: the words' slot freed if it can be, the codes' slot freed, the
        # first refusal raised. A free that fails here no longer hides it, nor leaves the codes' slot behind
        try:
            _freed(words)
        except:
            pass  # (freed above, or it cannot be: the refusal below stands)
        _freed(slot)
        raise error^
    MutPointer[List[UInt64], MutUntrackedOrigin](unsafe_from_address=classes_at)[] = found^
    return slot


def _recoded(codes: Int, n: Int, k: Int, table_at: Int) raises -> Int:
    """The codes of slot `codes` through the table, in a fresh slot; the old one is freed where that was done. A code
    outside the table: -1, and the old slot stays its caller's."""
    var slot = codes_mapped_device(codes, n, k, table_at)
    if slot >= 0:
        try:
            _freed(codes)
        except error:
            # (audit w1185a) the caller still names the old slot and never learns of the new one: it is freed here
            _freed(slot)
            raise error^
    return slot


def _labelled(src: Int, n: Int, width: Int, k: Int, words: Int, table_at: Int) raises -> Int:
    """The table's element of the class each row names, in a fresh slot."""
    if n * words < 1:
        # (audit w1185a) XP_DEV_CREATE's own refusal, which the caller's first call raised for an answer of no row
        raise Error("x_prep: a hand-off slot holds at least one word")
    var slot = _made(n * words)
    try:
        if answer_labels_device(src, n, 1, width, k, words, slot, table_at) == 0:
            return slot
    except error:
        _freed(slot)
        raise error^
    _freed(slot)
    return -1


def _widened(src: Int, n: Int) raises -> Int:
    var slot = _made(2 * n)
    try:
        widened_device(src, n, slot)
    except error:
        _freed(slot)
        raise error^
    return slot


def _shuffles(m: Int, repeats: Int, seed: Int, stream: Int) raises -> Int:
    var slot = _made(repeats * m)
    try:
        shuffles_device(slot, m, repeats, seed, stream)
    except error:
        _freed(slot)
        raise error^
    return slot


def _entries(src: Int, n: Int, d: Int, starts_at: Int, columns_at: Int, values_at: Int) raises -> Int:
    """The CSR of the slot's rows into the caller's three lists: the starts first, then the entries they count."""
    var starts = List[Int32](length=n + 1, fill=Int32(0))
    var count = dense_entries_device(src, n, d, Int(starts.unsafe_ptr()), 0, 0)
    var columns = List[Int32](length=count, fill=Int32(0))
    var values = List[Float32](length=count, fill=Float32(0.0))
    if count > 0:
        _ = dense_entries_device(src, n, d, Int(starts.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr()))
    MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=starts_at)[] = starts^
    MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=columns_at)[] = columns^
    MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=values_at)[] = values^
    return count


def _shape(work: Int, a: List[Int], p: List[Int], addresses: Int, integers: Int) raises:
    if len(a) != addresses or len(p) != 1 + integers:
        raise Error("mojolearn: internal error (please report it): device door " + String(work) + " takes "
                    + String(addresses) + " addresses and " + String(integers) + " integers")


def device_door(a: List[Int], p: List[Int]) raises -> Int:
    """One piece of work, named by p[0]."""
    var work = p[0]
    if work == DOOR_LABEL_CODES:
        _shape(work, a, p, 1, 3)
        return _label_codes(p[1], p[2], p[3], a[0])
    if work == DOOR_RECODED:
        _shape(work, a, p, 1, 3)
        return _recoded(p[1], p[2], p[3], a[0])
    if work == DOOR_LABELLED:
        _shape(work, a, p, 1, 5)
        return _labelled(p[1], p[2], p[3], p[4], p[5], a[0])
    if work == DOOR_WIDENED:
        _shape(work, a, p, 0, 2)
        return _widened(p[1], p[2])
    if work == DOOR_SHUFFLES:
        _shape(work, a, p, 0, 4)
        return _shuffles(p[1], p[2], p[3], p[4])
    if work == DOOR_ENTRIES:
        _shape(work, a, p, 3, 3)
        return _entries(p[1], p[2], p[3], a[0], a[1], a[2])
    raise Error("mojolearn: internal error (please report it): no device door " + String(work))
