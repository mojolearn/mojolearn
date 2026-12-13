# SPDX-License-Identifier: Apache-2.0
"""THE ARCHIVE UNICODE TABLE'S PROCESS SLOT (lane w55-layers, 2026-12-13): the one value every reader of archive
literals looks names and digits up in, apart from the module that holds the table's text.

WHY. The table is 1.2 MB of generated text (core/archive_unicode_names_generated.mojo, 40,500 lines). The struct below
was built from it in its `__init__`, in core/native_archive_unicode_names.mojo, so every module that looks a name or a
digit up imported the table: the front and 17 of the 25 family units of the split C library each compiled and carried
their own copy (tools/ops/core_reach.py hubs.tsv: the largest edge of the library, 688,500 lines x units), though the
value was already ONE per process (a named SharedSlot).

NOW. The slot's value starts EMPTY and is FILLED ONCE per process by the one image that holds the table
(core/native_archive_unicode_names.mojo `archive_unicode_table_fill`, reached through core/seam_unicode.mojo: a direct
call in the single library, the formats unit's entry in a split build). The readers (core/archive_unicode_lookup.mojo)
import this leaf and the seam, never the table. `lock[0]` is the lock word of the fill, `lock[1]` the published word
(core/shared_slot.mojo THE PUBLISHED WORD): a reader pays one acquire load once the table is in. The strings are
written before the word is published and never replaced after.

The layout changed (the lock words and the name count joined the struct), so the name and version moved to V2
(core/shared_slot.mojo THE RULE).
"""
from core.shared_slot import SharedSlot


struct ArchiveUnicodeData(Defaultable, Movable):
    """The table of one process: `count` name records in `names` (`offsets` their starts), the digit, CJK and Tangut
    records, and Unicode's fixed Hangul vocabulary. Empty until `lock[1]` is published."""
    var lock: List[Int64]
    var count: Int
    var names: String
    var offsets: String
    var digits: String
    var cjk: String
    var tangut: String
    var leading: List[String]
    var vowels: List[String]
    var trailing: List[String]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo FIRST CREATION: it may run more than once)
        self.lock = List[Int64](length=2, fill=Int64(0))
        self.count = 0
        self.names = String("")
        self.offsets = String("")
        self.digits = String("")
        self.cjk = String("")
        self.tangut = String("")
        # Unicode's fixed Hangul composition vocabulary, in L/V/T index order.
        self.leading = ["G", "GG", "N", "D", "DD", "R", "M", "B", "BB", "S", "SS", "", "J", "JJ", "C", "K", "T", "P", "H"]
        self.vowels = ["A", "AE", "YA", "YAE", "EO", "E", "YEO", "YE", "O", "WA", "WAE", "OE", "YO", "U", "WEO", "WE", "WI", "YU", "EU", "YI", "I"]
        self.trailing = ["", "G", "GG", "GS", "N", "NJ", "NH", "D", "L", "LG", "LM", "LB", "LS", "LT", "LP", "LH", "M", "B", "BS", "S", "SS", "NG", "J", "C", "K", "T", "P", "H"]


comptime ARCHIVE_UNICODE_DATA = SharedSlot[ArchiveUnicodeData, "MojolearnArchiveUnicodeDataV2", 2]
comptime ArchiveUnicodeDataPtr = UnsafePointer[ArchiveUnicodeData, MutUntrackedOrigin]
comptime ArchiveUnicodeWord = MutPointer[Int64, MutUntrackedOrigin]


@always_inline
def archive_unicode_lock_word(data: ArchiveUnicodeDataPtr) -> ArchiveUnicodeWord:
    """The slot's lock word (`lock[0]`; the published word is the next one)."""
    return ArchiveUnicodeWord(unsafe_from_address=Int(data[].lock.unsafe_ptr()))
