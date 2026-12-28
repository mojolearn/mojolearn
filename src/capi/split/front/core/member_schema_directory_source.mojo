# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/member_schema_directory_source.mojo IN A SPLIT BUILD (lane w622-untangle-hubs, 2026-12-21; staged over it by
tools/ops/capi_split.py, tools/ops/capi_units.json front.overlay).

WHY. The LIST of estimators (the count, the names, families and kinds; which unit holds each family's rows) is compiled
into ONE library of a split build, the `index` unit (capi/split/unit_index.mojo, which imports the generated
core/member_schema_directory.mojo). Every other image, the front and every family unit, asks that unit for the
directory's five words (core/seam_ids_schema.mojo SEAM_SCHEMA_DIRECTORY) once per column of the process and keeps
them in the process slot below, so no family unit compiles the list and one estimator added, removed or renamed
rebuilds the index unit (and the front's own table, core/member_schema_table.mojo), never the 19 units that read the
schema (2026-12-21: core/member_schema_index.mojo, generated, was in 19 of 29 libraries).

WHAT CROSSES. Five plain words: the count and the addresses and size of the index unit's string constants, alive while
that unit is loaded (a unit is never closed: core/split_unit.mojo). Every reader reads them through the one body,
core/member_schema_directory_read.mojo `SchemaDirectory`.

COST (Care). The FIRST question of a column opens the index unit (one dlopen and its HELLO, under core/split_unit.mojo's
lock) and asks it once (one seam call), under this slot's lock. Every later `schema_directory()` is one slot lookup
(core/shared_slot.mojo) and one acquire load, and its caller takes it ONCE before the scan it serves (a construction's
name search, a load's family search, an estimator's first decode, the schema cache's section): nothing is asked or
looked up inside any loop. The index unit's answer holds no state of its own: these words are this slot's, process-wide
by name, one row per column section (core/split_unit.mojo SPLIT_SECTION), so the CPU and a GPU library of one process
each read their own column's index unit."""
from std.atomic import Atomic, Ordering
from core.member_schema_directory_read import SchemaDirectory
from core.shared_slot import SharedSlot, shared_slot_wait_lock, shared_slot_unlock
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_INDEX
from core.seam_ids_schema import SEAM_SCHEMA_DIRECTORY

#: per section: word 0 published (0 / 1, release store), words 1-5 the directory (count, directory, names, owners,
#: families)
comptime _ROW = 6
comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]


struct SchemaDirectoryWords(Defaultable, Movable):
    """`lock[0]` the lock word; `words[section * 6 ..]` each column section's published flag and five words."""
    var lock: List[Int64]
    var words: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.words = List[Int64](length=SPLIT_SECTIONS * _ROW, fill=Int64(0))


comptime _SLOT = SharedSlot[SchemaDirectoryWords, "MojolearnSchemaDirectoryV1", 1]


def _ask_index_unit(row: _WordPtr) raises:
    """The index unit's five words into `row[1..5]` (under the slot's lock, once per column per process); refused in
    words when the unit answers no directory."""
    var got = List[Int](length=5, fill=0)
    var addresses: List[Int] = [Int(got.unsafe_ptr())]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_INDEX, SEAM_SCHEMA_DIRECTORY, addresses, ints^)
    if got[0] < 0 or got[1] == 0 or got[2] == 0 or got[3] == 0:
        raise Error("RuntimeError: mojolearn core: the index unit answered no estimator directory (count "
            + String(got[0]) + "): install the library's units built together")
    for k in range(5):  # small-loop(five words, once per column per process)
        row[unsafe_offset=1 + k] = Int64(got[k])
    _ = len(got)  # the unit wrote through its address above


def schema_directory() raises -> SchemaDirectory:
    """The directory of this column's estimator table: the index unit's words, asked once per column per process
    (module note); afterwards one slot lookup and one acquire load. Take it once before a scan."""
    var slot = _SLOT.get_or_create_ptr()
    var row = rebind[_WordPtr](slot[].words.unsafe_ptr()).unsafe_offset(SPLIT_SECTION * _ROW)
    if Atomic.load[ordering=Ordering.ACQUIRE](row) == 0:
        var lock = rebind[_WordPtr](slot[].lock.unsafe_ptr())
        shared_slot_wait_lock(lock)
        try:
            if Atomic.load[ordering=Ordering.ACQUIRE](row) == 0:
                _ask_index_unit(row)  # a refusal here publishes nothing (the next question asks again)
                Atomic.store[ordering=Ordering.RELEASE](row, Int64(1))
        finally:
            shared_slot_unlock(lock)
    return SchemaDirectory(Int(row[unsafe_offset=1]), Int(row[unsafe_offset=2]), Int(row[unsafe_offset=3]), Int(row[unsafe_offset=4]), Int(row[unsafe_offset=5]))


def schema_unit_of_family(family: Int) raises -> Int:
    """The library unit that holds `family`'s schema rows, -1 when none does (the front's own rows): the directory's
    owners' byte, so no image compiles the family map for this question (core/split_unit_map_families.mojo). Once per
    estimator per binary (the asker of a row)."""
    return schema_directory().unit_of_family(family)
