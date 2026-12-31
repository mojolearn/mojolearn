# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INDEX, KEPT FOR THE PROCESS: the package's own index.tsv and facets.tsv are read at the first question and never again. A
directory a call names is read each time (its files are the caller's to change).

STATE: the process slot `MojolearnCatalogIndexV2` (core/shared_slot.mojo), written once under its lock and read with one acquire load
afterwards. Every library of the process that asks shares it: the GPU library's and the CPU library's catalogs are one package's."""
from std.os.path import exists
from core.host_file_read import host_file_bytes
from core.native_json_value import JSON_NUMBER, JsonDoc, json_kind, json_member, json_number_int, json_parse
from core.shared_slot import (
    SharedSlot, shared_slot_publish, shared_slot_published, shared_slot_unlock, shared_slot_wait_lock,
)
from catalog.place import CATALOG_INDEX_FILE
from catalog.table import TsvTable, tsv_read

comptime CATALOG_FACETS_FILE = "facets.tsv"
comptime CATALOG_INSTALLED_FILE = "installed.json"
#: the catalog's own format that this reader knows (tools/ops/gen_catalog.py FORMAT, which installed.json states as "format")
comptime CATALOG_FORMAT = 1


struct CatalogIndex(Defaultable, Movable):
    """The operations (index.tsv) and the names of their facets' bits (facets.tsv) of the catalog in `directory`."""

    var directory: String
    var index: TsvTable
    var facets: TsvTable

    def __init__(out self):
        self.directory = String("")
        self.index = TsvTable()
        self.facets = TsvTable()


struct _KeptIndex(Defaultable, Movable):
    """`words[0]` the lock word, `words[1]` 1 once `held` is whole (never changed after)."""
    # (a name no other file has: tools/ops/check_hand_numbers.py reads a slot's layout by its struct's name, and two other files
    # have a `_Kept`, whose fields were counted as this one's)

    var words: List[Int64]
    var held: CatalogIndex

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.words = List[Int64](length=2, fill=Int64(0))
        self.held = CatalogIndex()


comptime _SLOT = SharedSlot[_KeptIndex, "MojolearnCatalogIndexV2", 2]
comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]
comptime CatalogIndexPtr = Pointer[CatalogIndex, MutUntrackedOrigin]


def _format_known(directory: String) raises:
    """Refuses a catalog of a format this library does not read, before anything of it is read. One without an installed.json
    states none and is read by its columns' names."""
    var path = directory + "/" + CATALOG_INSTALLED_FILE
    if not exists(path):
        return
    var doc = JsonDoc()
    var bytes = host_file_bytes(path)
    var node = -1
    try:
        var root = json_parse(doc, bytes)
        node = json_member(doc, root, "format")
    except problem:
        raise Error("ValueError: mojolearn.catalog: " + path + ": " + String(problem))
    if node < 0:
        return
    if json_kind(doc, node) != JSON_NUMBER or json_number_int(doc, node) != CATALOG_FORMAT:
        raise Error("RuntimeError: mojolearn.catalog: the catalog in " + directory + " is of format " + doc.text[node]
                    + " and this library reads format " + String(CATALOG_FORMAT) + ": it is another version's; reinstall the package, "
                    + "or name the catalog of this version (directory, or MOJOLEARN_CATALOG_DIR)")


def catalog_index_read(directory: String) raises -> CatalogIndex:
    """The index of the catalog in `directory`, read now."""
    _format_known(directory)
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
