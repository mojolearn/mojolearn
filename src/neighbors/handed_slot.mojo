# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SLOT OF THE DEVICE THAT A MEMBER MAKES FOR A NEIGHBOUR SEARCH'S ANSWER, AND ITS OWNER (lane w997, 2026-12-28;
OPEN_WORK E2 (1): "a tree's answer for another stage ... comes to host words and goes up again").

A fit that takes its neighbours from a tree (HDBSCAN, OPTICS, LocalOutlierFactor, Isomap, LocallyLinearEmbedding)
reads them on the device again. On a GPU library the member makes one slot per part of the answer (the distances,
the row numbers), hands the search the slot's word where it handed a host address (cluster/neighbor_search.mojo AN
ANSWER ANOTHER STAGE READS STAYS ON THE DEVICE), and hands the stage that reads the answer the same word. The slot
is core/member_device_io.mojo's hand-off slot (`member_handoff_new`: the one store every family's context reaches),
so nothing here is a new mechanism; what this file adds is the OWNER.

THE LIFETIME RULE. Mojo frees a local at its last named use, and a word passed on as a number is not a use the
compiler sees. `HandedSlot` frees its slot when the value ends, so the function that makes it NAMES IT AGAIN AFTER
the stage that reads the slot has returned (`_ = slot^`): the value then covers the search's write and the stage's
read, and it frees the slot on the error path too (a raise ends the value). A stage's copy out of the slot is queued
on the stage's own context and is done at the stage's wait, before the stage returns; the store's free waits for its
own context and drops its reference (core/device_store.mojo `free`).

No device import: a member file compiled into a CPU-only library imports this as it imports
core/member_device_io.mojo. Cost: per answer part one slot made and one freed (two store calls), once a fit or a
query call; nothing per row. Unsafe operations: the one address `handed_words` gives the store."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.fold_x_word import fold_x_slot
from core.member_device_io import (
    MemberHandoff, member_handoff_free, member_handoff_new, member_handoff_read, member_x_word,
)
from core.member_predict_dst import member_handoff_zeros
from core.prep_entry_table import xp_transport_call
from core.store_entry_table import xp_store_ref
from core.transport_abi import XP_DEV_READ
from core.xp_dev_codes import XP_DEV_LABELS


@always_inline
def handed_words(store: EntryRef, slot: Int, rows: Int, cols: Int) raises -> List[Float32]:
    """The rows x cols float32 words of a hand-off slot its owner keeps, as a list: one download, counted. The one place a
    member's read of such a slot names an address (the store's read takes one); the list is returned after it."""
    var held = MemberHandoff()
    held.store = store
    held.slot = slot  # (a name for the read: a MemberHandoff that ends frees nothing)
    held.rows = rows
    held.cols = cols
    var words = List[Float32](length=rows * cols, fill=Float32(0.0))
    member_handoff_read(held, Int(words.unsafe_ptr()))
    return words^


def handed_attribute_home(route: DeviceRoute, word: Int, words: Int, address: Int) raises:
    """The `words` 4-byte words a fit left in the slot `word` names, into the host memory at `address`: a fitted ATTRIBUTE of
    the state (labels_, embedding_), as the fit's entry downloads it where it is given host memory. No step of a fit or of a
    composition reads it, so it is no crossing and is not counted (`handed_words` is). One wait."""
    if words <= 0:
        return
    var at: List[Int] = [address]
    _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_READ, at, [fold_x_slot(word), words])


struct HandedSlot(Movable):
    """One hand-off slot this value owns (module note): empty until `make`, freed when the value ends."""

    var slot: MemberHandoff

    def __init__(out self):
        self.slot = MemberHandoff()

    def make(mut self, route: DeviceRoute, rows: Int, cols: Int) raises -> Int:
        """A fresh slot of rows x cols 4-byte words on `route`'s device, owned by this value from here; THE FOLD X
        WORD that names it (negative: core/fold_x_word.mojo), which a search writes at and a stage reads at. A
        slot this value already held is freed first (one owner, one slot)."""
        var fresh = member_handoff_new(route, rows, cols)
        swap(self.slot, fresh)
        member_handoff_free(fresh)  # the slot held before (none: one compare)
        return member_x_word(self.slot.view())

    def given(self) -> Bool:
        return self.slot.given()

    def word(self) -> Int:
        """The slot's word (below 0), or 0 when no slot was made."""
        return member_x_word(self.slot.view()) if self.slot.given() else 0

    def __deinit__(deinit self):
        try:
            member_handoff_free(self.slot)
        except:
            pass  # (the call's own answer or refusal stands; the store keeps the slot)


def handed_constant(route: DeviceRoute, word: Int, rows: Int, value: Int32) raises:
    """`rows` int32 words `value` in the slot `word` names, made on the device (zeros, then a table of one entry read through
    them): the labels of a query that no search runs for (a DBSCAN with no core sample, an AffinityPropagation with no
    exemplar). Two launches; no row crosses."""
    var zeros = HandedSlot()
    member_handoff_zeros(route, zeros.make(route, rows, 1), rows, 1)
    var table: List[Int32] = [value]
    var at: List[Int] = [Int(table.unsafe_ptr())]
    _ = xp_transport_call(zeros.slot.store, XP_DEV_LABELS, at, [zeros.slot.slot, rows, 1, 0, 1, 1, fold_x_slot(word)])
    _ = len(table)  # read through its address above
    _ = zeros.given()  # read by the launch above
