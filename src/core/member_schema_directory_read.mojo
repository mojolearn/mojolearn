# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR DIRECTORY'S ONE READER (lane w622-untangle-hubs, 2026-12-21; AGENTS.md part 5 "Compilation and
verification are untangled").

WHAT. The schema's whole LIST of estimators (how many, each one's name, member family and kind) and which library unit
holds each member family's rows: four plain words over the generated constants of core/member_schema_directory.mojo
(tools/ops/gen_member_schema.py `directory_text`). The words are the addresses and sizes of string constants: one
fixed-width directory (16 digits an estimator: its name's byte offset in the names text, 6; its byte count, 3; its
family, 3; its kind, 4), the names text, and one byte per family naming the unit that holds its rows ("0" + the unit's
index of tools/ops/capi_units.json, "." for none).

WHY A READER OF WORDS. Before, every library unit that read the schema compiled the generated index
(core/member_schema_index.mojo, 19 of 29 libraries): one estimator added, removed or renamed anywhere moved its
directory constant, the count and every SCHEMA_INDEX_* word, and rebuilt all 19. Now the single library (and every
program that compiles the core in) builds a `SchemaDirectory` from the constants it compiles (core/member_schema_index.mojo
`schema_directory`: comptime addresses, no lookup), and a SPLIT library's front and units build it from the words the
`index` unit answers once per column (capi/split/front/core/member_schema_index.mojo): only that unit compiles the
list. This module is the one body both forms read through: no second copy of the digit reading.

COST. A `SchemaDirectory` is five Ints, taken ONCE before a loop that reads it (a scan of the table: once per
construction, per load, per name resolved) and passed by value; each read is what the generated index's functions
did: the same digits read from the same constant bytes (a pointer plus an offset), no call that is not inlined, no
lock. No state: a second binary compiling this module holds none. Imports nothing (a leaf)."""

comptime _ByteP = MutPointer[UInt8, MutUntrackedOrigin]
#: one estimator's slot in the directory: offset 6 digits, byte count 3, family 3, kind 4
comptime SCHEMA_DIRECTORY_SLOT = 16
#: the owners byte of a family no unit holds (its rows are the front's, core/member_schema_rows_front.mojo)
comptime SCHEMA_DIRECTORY_NO_UNIT = 46  # "."


struct SchemaDirectory(ImplicitlyCopyable, Movable):
    """The estimator directory as words (module note): `count` estimators; `directory` / `names` / `owners` the
    addresses of the digits, the names' bytes and the owners' bytes; `families` the number of owners' bytes (one per
    member family number from 0)."""
    var count: Int
    var directory: Int
    var names: Int
    var owners: Int
    var families: Int

    def __init__(out self, count: Int, directory: Int, names: Int, owners: Int, families: Int):
        self.count = count
        self.directory = directory
        self.names = names
        self.owners = owners
        self.families = families

    @always_inline
    def _digits(self, at: Int, width: Int) -> Int:
        """`width` decimal digits of the directory from byte `at` (the generator wrote them: digits only)."""
        var p = _ByteP(unsafe_from_address=self.directory)
        var value = 0
        for k in range(width):  # small-loop(at most six digits)
            value = value * 10 + (Int(p[unsafe_offset=at + k]) - 48)
        return value

    def name_at(self, index: Int) -> String:
        """The public class name of estimator `index` ("" outside the table)."""
        if index < 0 or index >= self.count:
            return String("")
        var start = self._digits(index * SCHEMA_DIRECTORY_SLOT, 6)
        var length = self._digits(index * SCHEMA_DIRECTORY_SLOT + 6, 3)
        var src = _ByteP(unsafe_from_address=self.names)
        return String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=src.unsafe_offset(start), length=length)))

    @always_inline
    def family_at(self, index: Int) -> Int:
        """The member family of estimator `index` (-1 outside the table)."""
        if index < 0 or index >= self.count:
            return -1
        return self._digits(index * SCHEMA_DIRECTORY_SLOT + 9, 3)

    @always_inline
    def kind_at(self, index: Int) -> Int:
        """The member kind of estimator `index` (SchemaEstimator.kind; -1 outside the table)."""
        if index < 0 or index >= self.count:
            return -1
        return self._digits(index * SCHEMA_DIRECTORY_SLOT + 12, 4)

    @always_inline
    def unit_of_family(self, family: Int) -> Int:
        """The index of the library unit that holds `family`'s schema rows (tools/ops/capi_units.json's order), -1
        when no unit holds it (the front's rows) or `family` is outside the owners' bytes."""
        if family < 0 or family >= self.families:
            return -1
        var byte = Int(_ByteP(unsafe_from_address=self.owners)[unsafe_offset=family])
        if byte == SCHEMA_DIRECTORY_NO_UNIT:
            return -1
        return byte - 48
