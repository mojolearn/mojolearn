# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INDEX, KEPT FOR THE PROCESS: the package's own index.tsv and facets.tsv are read at the first question and never again. A
directory a call names is read each time (its files are the caller's to change).

STATE: the process slot `MojolearnCatalogIndexV1` (core/shared_slot.mojo), written once under its lock and read with one acquire load
afterwards. Every library of the process that asks shares it: the GPU library's and the CPU library's catalogs are one package's."""
from core.shared_slot import (
    SharedSlot, shared_slot_publish, shared_slot_published, shared_slot_unlock, shared_slot_wait_lock,
)
from catalog.place import CATALOG_INDEX_FILE, catalog_directory
from catalog.table import TsvTable, tsv_read

comptime CATALOG_FACETS_FILE = "facets.tsv"


struct CatalogIndex(Defaultable, Movable):
    """The operations (index.tsv) and the names of their facets' bits (facets.tsv) of the catalog in `directory`."""

    var directory: String
    var index: TsvTable
    var facets: TsvTable

    def __init__(out self):
        self.directory = String("")
        self.index = TsvTable()
        self.facets = TsvTable()


struct _Kept(Defaultable, Movable):
    """`words[0]` the lock word, `words[1]` 1 once `held` is whole (never changed after)."""

    var words: List[Int64]
    var held: CatalogIndex

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.words = List[Int64](length=2, fill=Int64(0))
        self.held = CatalogIndex()


comptime _SLOT = SharedSlot[_Kept, "MojolearnCatalogIndexV1", 1]
comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]
comptime CatalogIndexPtr = Pointer[CatalogIndex, MutUntrackedOrigin]


def catalog_index_read(directory: String) raises -> CatalogIndex:
    """The index of the catalog in `directory`, read now."""
    var known: List[String] = ["path", "kind", "domain", "facets", "shard", "offset", "length", "summary", "keywords"]
    var bits: List[String] = ["bit", "name", "meaning"]
    var held = CatalogIndex()
    held.index = tsv_read(directory + "/" + CATALOG_INDEX_FILE, known)
    held.facets = tsv_read(directory + "/" + CATALOG_FACETS_FILE, bits)
    held.directory = directory.copy()
    return held^


def catalog_index_kept(directory: String) raises -> CatalogIndexPtr:
    """The process's kept index, that of the first package catalog asked about: the caller compares its `directory` with the one it
    asks about (another one is read by `catalog_index_read`). The files are read before the lock is taken: two threads at the first
    question may both read them, and one copy is kept."""
    var slot = _SLOT.get_or_create_ptr()
    var words = rebind[_WordPtr](slot[].words.unsafe_ptr())
    if not shared_slot_published(words, len(slot[].words)):
        var held = catalog_index_read(directory)
        shared_slot_wait_lock(words)
        if not shared_slot_published(words, len(slot[].words)):
            slot[].held = held^
            shared_slot_publish(words, len(slot[].words))
        shared_slot_unlock(words)
    return Pointer(to=slot[].held).unsafe_origin_cast[MutUntrackedOrigin]()
