# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE VERIFY'S TABLES, READ AT RUN TIME (lane w591-verify-untangle, 2026-12-21; AGENTS.md part 5 "Compilation and
verification are untangled"). Verify is started and judged through the exported C functions (`mojolearn_verify_count`,
`mojolearn_verify_run` in capi/mojolearn_core_capi.mojo); this module is the FRONT's reader of the verify's index and
unit tables, which tools/ops/gen_verify_table.py writes as DATA beside the packaged models (tools/ops/verify_data.py:
the format and the one Python reader). Before, every family unit compiled its table (core/verify_table_<unit>.mojo) and
the front the index (core/verify_table.mojo) and the fixtures (core/verify_fixtures.mojo), so one verify test added
rebuilt a unit and the front and made their native checks stale. Now no table is compiled into any library: a test
added, edited or recorded changes a data file only.

WHERE. `verify_index.rows` and `verify_table_<unit>.rows` are found as the packaged models are
(core/verify_scratch.mojo `verify_models_path`: $MOJOLEARN_MODELS_DIR, <the library's directory>/../models, a
checkout's python_capi/mojolearn_capi/models), the tables in the directory the index was found in.

WHEN. ONCE PER PROCESS, at the first verify question (a lane count, a name, a run): every file read whole, its sha256
checked against its header, each table's against the one the index lists, each table's layout against this library's
decoder (core/verify_lane_decode.mojo VERIFY_LANE_LAYOUT), its lane count against the index; then published
(core/shared_slot.mojo: written once under the slot's lock, afterwards one acquire load). A missing, cut or altered
file is refused in words and nothing is published (the next question tries again). The rows stay in this process's
memory for its life: a lane's PackedText points into them (`verify_table_row`), decoded by the one decoder.

COST. Nothing on any product path: only the verify's own functions call this module (about 5 MB read once per
process that runs a verify). The schema check stays core/core_verify.mojo `verify_ready`'s (in words, as before)."""
from std.memory import bitcast
from core.host_file_read import host_file_bytes
from core.sha256 import sha256_hex_addr
from core.packed_rows import PackedText
from core.shared_slot import (
    SharedSlot, shared_slot_wait_lock, shared_slot_unlock, shared_slot_published, shared_slot_publish,
)
from core.verify_scratch import verify_models_path
from core.verify_lane_decode import VERIFY_LANE_LAYOUT
from core.verify_types import VerifyFixture

comptime _WORDS = "mojolearn core verify: "
comptime _MAGIC = "MOJOLEARN-VERIFY-DATA"
comptime _VERSION = "1"
#: the index's file name (tools/ops/verify_data.py INDEX_NAME) and a table's (TABLE_NAME)
comptime VERIFY_INDEX_FILE = "verify_index.rows"
comptime _TABLE_PREFIX = "verify_table_"
comptime _TABLE_SUFFIX = ".rows"
#: the index words' widths (tools/ops/gen_verify_table.py PLACE_WIDTH, REFERENCE_WIDTH, FAMILY_WIDTH, OWNER_WIDTH)
comptime _PLACE = 7
comptime _REFERENCE = 64
comptime _FAMILY = 3
comptime _OWNER = 5

comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]


struct VerifyTables(Defaultable, Movable):
    """The loaded files: the index's bytes and its entries (tags, starts, sizes into `index`), the lanes' names split
    once, the words read once, and per table its bytes and its rows and pools (offsets into its bytes; the flat row
    lists hold every table's rows, table t's from `row_first[t]`). Never changed after it is published."""
    var index: List[UInt8]
    var tags: List[String]
    var starts: List[Int]
    var sizes: List[Int]
    var names: List[String]
    var lanes: Int
    var estimators: Int
    var schema: Int
    var places: Int
    var references: Int
    var families: Int
    var owners: Int
    var quick: Int
    var fixtures: List[Int]
    var units: List[String]
    var bytes: List[List[UInt8]]
    var row_first: List[Int]
    var row_count: List[Int]
    var row_start: List[Int]
    var row_size: List[Int]
    var row_pool: List[Int]
    var pool_start: List[Int]
    var pool_size: List[Int]

    def __init__(out self):
        self.index = List[UInt8]()
        self.tags = List[String]()
        self.starts = List[Int]()
        self.sizes = List[Int]()
        self.names = List[String]()
        self.lanes = 0
        self.estimators = 0
        self.schema = 0
        self.places = 0
        self.references = 0
        self.families = 0
        self.owners = 0
        self.quick = 0
        self.fixtures = List[Int]()
        self.units = List[String]()
        self.bytes = List[List[UInt8]]()
        self.row_first = List[Int]()
        self.row_count = List[Int]()
        self.row_start = List[Int]()
        self.row_size = List[Int]()
        self.row_pool = List[Int]()
        self.pool_start = List[Int]()
        self.pool_size = List[Int]()


struct _VerifySlot(Defaultable, Movable):
    """The process's one copy: the lock and published words (core/shared_slot.mojo) and the tables."""
    var lock: List[Int64]
    var tables: VerifyTables

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=2, fill=Int64(0))
        self.tables = VerifyTables()


comptime _SLOT = SharedSlot[_VerifySlot, "MojolearnVerifyTablesV1", 1]


def _bad(where: String, what: String) -> Error:
    return Error("RuntimeError: " + _WORDS + "the verify table " + where + " " + what + " (reinstall the package; in "
        + "a checkout run python3 tools/ops/gen_verify_table.py)")


def _text(bytes: List[UInt8], start: Int, size: Int) -> String:
    """Bytes start .. start + size - 1 of a file as a String (once per entry read)."""
    var out = List[UInt8](capacity=size)
    for i in range(size):  # small-loop(the bytes of one entry, once per load or per question)
        out.append(bytes[start + i])
    var text = String(StringSlice(unsafe_from_utf8=Span(out)))
    _ = len(out)
    return text^


def _number(bytes: List[UInt8], start: Int, size: Int, where: String) raises -> Int:
    """The decimal number (an optional leading '-') of bytes start .. start + size - 1."""
    var at = start
    var negative = False
    if size > 0 and bytes[at] == UInt8(ord("-")):
        negative = True
        at += 1
    if at >= start + size:
        raise _bad(where, "holds an empty number")
    var value = 0
    while at < start + size:  # small-loop(the digits of one number)
        var b = Int(bytes[at])
        if b < 48 or b > 57:
            raise _bad(where, "holds a number that does not read")
        value = value * 10 + (b - 48)
        at += 1
    return -value if negative else value


def _lines(text: String) -> List[String]:
    """The "\\n"-separated values of an entry (none for an empty one)."""
    var out = List[String]()
    if text.byte_length() == 0:
        return out^
    var parts = text.split("\n")
    for k in range(len(parts)):  # small-loop(the values of one entry, once per load or per question)
        out.append(String(parts[k]))
    _ = text.byte_length()
    return out^


def _parse(bytes: List[UInt8], where: String, kind: StaticString, name: String, mut tags: List[String],
           mut starts: List[Int], mut sizes: List[Int]) raises -> String:
    """A file's header checked (format, kind, name, its body's sha256) and its entries into TAGS, STARTS, SIZES
    (tools/ops/verify_data.py THE FORMAT); returns the body's sha256. Once per file per process."""
    var n = len(bytes)
    var nl = -1
    for i in range(min(n, 512)):  # small-loop(the header line's bytes)
        if bytes[i] == UInt8(10):
            nl = i
            break
    if nl < 0:
        raise _bad(where, "has no header line")
    var head = _text(bytes, 0, nl)
    var words = head.split(" ")
    if (len(words) != 5 or String(words[0]) != String(_MAGIC) or String(words[1]) != String(_VERSION)
            or String(words[2]) != String(kind) or String(words[3]) != name):
        raise _bad(where, "is not a " + String(kind) + " file of version " + String(_VERSION) + " for " + name
            + " (its header: " + head + ")")
    var sha = String(words[4])
    _ = head.byte_length()
    if sha256_hex_addr(Int(bytes.unsafe_ptr()) + nl + 1, n - nl - 1) != sha:
        raise _bad(where, "was altered or cut short: its body's sha256 is not the one its header states")
    var at = nl + 1
    while at < n:  # small-loop(the file's entries, once per file per process)
        var sp = at
        while sp < n and bytes[sp] != UInt8(32):  # small-loop(the bytes of one tag)
            sp += 1
        var e = sp + 1
        var size = 0
        while e < n and bytes[e] >= UInt8(48) and bytes[e] <= UInt8(57):  # small-loop(the digits of one size)
            size = size * 10 + (Int(bytes[e]) - 48)
            e += 1
        if sp == at or sp >= n or e >= n or e == sp + 1 or bytes[e] != UInt8(10):
            raise _bad(where, "has an entry header at byte " + String(at) + " that does not read")
        var start = e + 1
        if start + size >= n or bytes[start + size] != UInt8(10):
            raise _bad(where, "has an entry at byte " + String(at) + " that runs past the file")
        tags.append(_text(bytes, at, sp - at))
        starts.append(start)
        sizes.append(size)
        at = start + size + 1
    return sha^


def _find(tags: List[String], tag: StaticString, where: String) raises -> Int:
    """The one entry of `tag`, refused in words when there is none or more than one."""
    var found = -1
    var want = String(tag)  # the tree's compiled form of a String against a StaticString (core/identity_trace.mojo)
    for k in range(len(tags)):  # small-loop(the entries of one file, about twenty)
        if tags[k] == want:
            if found >= 0:
                raise _bad(where, "holds two '" + String(tag) + "' entries")
            found = k
    if found < 0:
        raise _bad(where, "holds no '" + String(tag) + "' entry")
    return found


def _index_word(index: List[UInt8], tags: List[String], starts: List[Int], sizes: List[Int],
                tag: StaticString) raises -> Int:
    var k = _find(tags, tag, String(VERIFY_INDEX_FILE))
    return _number(index, starts[k], sizes[k], String(VERIFY_INDEX_FILE))


def _index_entry(index: List[UInt8], tags: List[String], starts: List[Int], sizes: List[Int],
                 tag: StaticString) raises -> String:
    var k = _find(tags, tag, String(VERIFY_INDEX_FILE))
    return _text(index, starts[k], sizes[k])


def _index_start(tags: List[String], starts: List[Int], sizes: List[Int], tag: StaticString, width: Int,
                 lanes: Int) raises -> Int:
    """Where a per-lane entry of `width` bytes a lane starts, refused when it is not that long."""
    var k = _find(tags, tag, String(VERIFY_INDEX_FILE))
    if sizes[k] != width * lanes:
        raise _bad(String(VERIFY_INDEX_FILE), "'" + String(tag) + "' holds " + String(sizes[k]) + " bytes, not "
            + String(width) + " for each of " + String(lanes) + " lanes")
    return starts[k]


def _directory(path: String) -> String:
    var slash = path.rfind("/")
    return String(path[byte=0:slash]) if slash > 0 else String(".")


def _load(mut t: VerifyTables) raises:
    """Every file read and checked into T (module note, WHEN). Under the slot's lock, once per process."""
    # initialized before the try (no deferred initialization through try / except: no form of it compiles in the tree)
    var path = String("")
    try:
        path = verify_models_path(String(VERIFY_INDEX_FILE))
    except problem:
        raise Error("RuntimeError: " + _WORDS + "this package's verify tables were not found: " + String(problem))
    var where = String(VERIFY_INDEX_FILE)
    var index = host_file_bytes(path)
    var itags = List[String]()
    var istarts = List[Int]()
    var isizes = List[Int]()
    _ = _parse(index, where, "index", String("index"), itags, istarts, isizes)
    t.lanes = _index_word(index, itags, istarts, isizes, "lanes")
    t.estimators = _index_word(index, itags, istarts, isizes, "estimators")
    t.schema = _index_word(index, itags, istarts, isizes, "schema")
    var layout = _index_word(index, itags, istarts, isizes, "layout")
    if layout != VERIFY_LANE_LAYOUT:
        raise _bad(where, "is of the lane layout " + String(layout) + ", this library's decoder of "
            + String(VERIFY_LANE_LAYOUT) + ": install the package's own verify tables")
    t.names = _lines(_index_entry(index, itags, istarts, isizes, "names"))
    if len(t.names) != t.lanes:
        raise _bad(where, "names " + String(len(t.names)) + " lanes of " + String(t.lanes))
    t.places = _index_start(itags, istarts, isizes, "places", _PLACE, t.lanes)
    t.references = _index_start(itags, istarts, isizes, "references", _REFERENCE, t.lanes)
    t.families = _index_start(itags, istarts, isizes, "families", _FAMILY, t.lanes)
    t.owners = _index_start(itags, istarts, isizes, "owners", _OWNER, t.lanes)
    t.quick = _index_start(itags, istarts, isizes, "quick", 1, t.lanes)
    for k in range(len(itags)):  # small-loop(the index's entries): the fixtures, in code order
        if itags[k] == "fixture":
            t.fixtures.append(k)
    if len(t.fixtures) != _index_word(index, itags, istarts, isizes, "fixture_count"):
        raise _bad(where, "holds " + String(len(t.fixtures)) + " fixtures, not its count")
    t.units = _lines(_index_entry(index, itags, istarts, isizes, "tables"))
    var shas = _lines(_index_entry(index, itags, istarts, isizes, "table_sha"))
    t.index = index^
    t.tags = itags^
    t.starts = istarts^
    t.sizes = isizes^
    if len(shas) != len(t.units):
        raise _bad(where, "lists " + String(len(shas)) + " table digests for " + String(len(t.units)) + " tables")
    var per_table = List[Int](length=len(t.units), fill=0)
    for k in range(t.lanes):  # small-loop(the lanes, once per load): each table's lane count
        var table = _number(t.index, t.places + _PLACE * k, 2, where)
        if table < 0 or table >= len(t.units):
            raise _bad(where, "places lane " + String(k) + " in table " + String(table) + " of "
                + String(len(t.units)))
        per_table[table] += 1
    var directory = _directory(path)
    for u in range(len(t.units)):  # driver-loop: over the verify's tables (about twenty files, once per process)
        var name = t.units[u].copy()
        var file = String(_TABLE_PREFIX) + name + String(_TABLE_SUFFIX)
        if not shas[u].startswith(name + " ") or shas[u].byte_length() != name.byte_length() + 65:
            raise _bad(where, "lists table " + String(u) + " as '" + shas[u] + "', not " + name)
        var listed = String(shas[u][byte=name.byte_length() + 1 : shas[u].byte_length()])
        var bytes = List[UInt8]()
        try:
            bytes = host_file_bytes(directory + "/" + file)
        except problem:
            raise _bad(file, "could not be read beside " + path + ": " + String(problem))
        var tags = List[String]()
        var starts = List[Int]()
        var sizes = List[Int]()
        if _parse(bytes, file, "table", name, tags, starts, sizes) != listed:
            raise _bad(file, "is not the table the index lists (its sha256 differs): install the package's own files")
        var lk = _find(tags, "layout", file)
        if _number(bytes, starts[lk], sizes[lk], file) != VERIFY_LANE_LAYOUT:
            raise _bad(file, "is of another lane layout than this library's decoder")
        t.row_first.append(len(t.row_start))
        var first_pool = len(t.pool_start)
        for k in range(len(tags)):  # small-loop(the table's entries, once per load)
            if tags[k] == "pool":
                t.pool_start.append(starts[k])
                t.pool_size.append(sizes[k])
        var rows = 0
        for k in range(len(tags)):  # small-loop(the table's entries, once per load)
            if tags[k] != "row":
                continue
            var nl = starts[k]
            while nl < starts[k] + sizes[k] and bytes[nl] != UInt8(10):  # small-loop(the digits of a row's group)
                nl += 1
            if nl >= starts[k] + sizes[k]:
                raise _bad(file, "has a row with no group line")
            var group = _number(bytes, starts[k], nl - starts[k], file)
            if group < 0 or first_pool + group >= len(t.pool_start):
                raise _bad(file, "has a row of group " + String(group) + ", which has no pool")
            t.row_start.append(nl + 1)
            t.row_size.append(starts[k] + sizes[k] - nl - 1)
            t.row_pool.append(first_pool + group)
            rows += 1
        var ck = _find(tags, "lanes", file)
        if rows != _number(bytes, starts[ck], sizes[ck], file) or rows != per_table[u]:
            raise _bad(file, "holds " + String(rows) + " rows; the index places " + String(per_table[u])
                + " lanes in it")
        t.row_count.append(rows)
        t.bytes.append(bytes^)  # its buffer never moves again: the rows' addresses are taken from it
    _ = len(per_table)


def verify_tables() raises -> UnsafePointer[VerifyTables, MutUntrackedOrigin]:
    """The process's verify tables: loaded and checked at the first call (`_load`, under the slot's lock), afterwards
    one acquire load. Refused in words when a file is missing or altered (nothing is published then)."""
    var slot = _SLOT.get_or_create_ptr()
    var lock = rebind[_WordPtr](slot[].lock.unsafe_ptr())
    if not shared_slot_published(lock, len(slot[].lock)):
        shared_slot_wait_lock(lock)
        try:
            if not shared_slot_published(lock, len(slot[].lock)):
                var fresh = VerifyTables()
                _load(fresh)  # a refusal here publishes nothing
                slot[].tables = fresh^
                shared_slot_publish(lock, len(slot[].lock))
        finally:
            shared_slot_unlock(lock)
    return UnsafePointer(to=slot[].tables).unsafe_origin_cast[MutUntrackedOrigin]()


# ---- the index's words (were the constants and readers of the generated core/verify_table.mojo)


def _digits(t: UnsafePointer[VerifyTables, MutUntrackedOrigin], start: Int, width: Int) -> Int:
    """The decimal number of `width` digits at byte `start` of the index; -1 when it holds a '-'."""
    var value = 0
    for i in range(width):  # small-loop(the digits of one index word)
        var b = Int(t[].index[start + i])
        if b < 48 or b > 57:
            return -1
        value = value * 10 + (b - 48)
    return value


def _lane(t: UnsafePointer[VerifyTables, MutUntrackedOrigin], which: Int) raises:
    if which < 0 or which >= t[].lanes:
        raise Error("ValueError: " + _WORDS + "lane " + String(which) + " is not 0 .. " + String(t[].lanes - 1))


def verify_table_schema_hash() raises -> Int:
    """The schema the lanes were generated from (core/member_schema_table.mojo SCHEMA_HASH must equal it)."""
    return verify_tables()[].schema


def verify_index_lane_count() raises -> Int:
    """The number of lanes (estimator lanes first, then function lanes)."""
    return verify_tables()[].lanes


def verify_index_estimator_lanes() raises -> Int:
    """Lanes 0 .. this - 1 are estimator lanes, the rest function lanes."""
    return verify_tables()[].estimators


def verify_index_names() raises -> List[String]:
    """Every lane's name, in lane order (split once at the load; a copy, once per question)."""
    return verify_tables()[].names.copy()


def verify_index_text(tag: StaticString) raises -> String:
    """A text entry of the index: "tables", "library", "coverage_names", "coverage_flags", "coverage_why",
    "coverage_by" (once per question)."""
    var t = verify_tables()
    var k = _find(t[].tags, tag, String(VERIFY_INDEX_FILE))
    return _text(t[].index, t[].starts[k], t[].sizes[k])


def verify_index_number(tag: StaticString) raises -> Int:
    """A number entry of the index ("coverage_count")."""
    var t = verify_tables()
    var k = _find(t[].tags, tag, String(VERIFY_INDEX_FILE))
    return _number(t[].index, t[].starts[k], t[].sizes[k], String(VERIFY_INDEX_FILE))


def verify_lane_table(which: Int) raises -> Int:
    """The table holding lane `which` (checked 0 .. count - 1)."""
    var t = verify_tables()
    _lane(t, which)
    return _digits(t, t[].places + _PLACE * which, 2)


def verify_lane_at(which: Int) raises -> Int:
    """Lane `which`'s number in its table."""
    var t = verify_tables()
    _lane(t, which)
    return _digits(t, t[].places + _PLACE * which + 2, 5)


def verify_lane_family(which: Int) raises -> Int:
    """An estimator lane's family (the schema estimator it makes), -1 none."""
    var t = verify_tables()
    _lane(t, which)
    return _digits(t, t[].families + _FAMILY * which, _FAMILY)


def verify_lane_owner(which: Int) raises -> Int:
    """Lane w520-v1 (B3): a rider lane's owner (the lane whose fit its digested call reads), -1 none."""
    var t = verify_tables()
    _lane(t, which)
    return _digits(t, t[].owners + _OWNER * which, _OWNER)


def verify_lane_quick(which: Int) raises -> Bool:
    """Lane w526: whether `verify --quick` runs lane `which` besides the first lane of each family."""
    var t = verify_tables()
    _lane(t, which)
    return _digits(t, t[].quick + which, 1) == 1


def verify_lane_expected(which: Int) raises -> String:
    """Lane `which`'s recorded reference ("": OWED). One small String a call (once per lane per run)."""
    var t = verify_tables()
    _lane(t, which)
    var start = t[].references + _REFERENCE * which
    if t[].index[start] == UInt8(ord("-")):
        return String("")
    return _text(t[].index, start, _REFERENCE)


def verify_table_row(table: Int, at: Int) raises -> PackedText:
    """Row `at` of table `table`: the addresses and byte counts of its packed row and its pool, in the loaded bytes
    (kept for the process), for the one decoder (core/verify_lane_decode.mojo). Once per lane per run; was asked of
    the unit holding the table (SPLIT_OP_VERIFY, retired by lane w591)."""
    var t = verify_tables()
    if table < 0 or table >= len(t[].units):
        raise Error("RuntimeError: " + _WORDS + "no verify table " + String(table)
            + " (an internal error: the tables of this package disagree; please report it)")
    if at < 0 or at >= t[].row_count[table]:
        raise Error("ValueError: " + _WORDS + "lane " + String(at) + " is not one of the " + String(t[].row_count[table])
            + " lanes of the " + t[].units[table] + " table")
    var r = t[].row_first[table] + at
    var base = Int(t[].bytes[table].unsafe_ptr())
    var p = t[].row_pool[r]
    return PackedText(base + t[].row_start[r], t[].row_size[r], base + t[].pool_start[p], t[].pool_size[p])


# ---- the conformance fixtures (were the generated core/verify_fixtures.mojo)


def verify_fixture_count() raises -> Int:
    return len(verify_tables()[].fixtures)


def _hex_word(bytes: List[UInt8], at: Int) raises -> UInt32:
    var v: UInt32 = 0
    for i in range(8):  # small-loop(the hex digits of one word)
        var b = Int(bytes[at + i])
        var d: Int
        if b >= 48 and b <= 57:
            d = b - 48
        elif b >= 97 and b <= 102:
            d = b - 87
        else:
            raise _bad(String(VERIFY_INDEX_FILE), "holds a fixture word that does not read")
        v = v * 16 + UInt32(d)
    return v


def _line_ends(bytes: List[UInt8], start: Int, size: Int) -> List[Int]:
    """The end (exclusive) of each line of an entry, the last line's at start + size."""
    var out = List[Int]()
    for i in range(start, start + size):  # small-loop(the bytes of one fixture entry)
        if bytes[i] == UInt8(10):
            out.append(i)
    out.append(start + size)
    return out^


def verify_fixture(which: Int) raises -> VerifyFixture:
    """Conformance fixture `which` (tools/ops/gen_member_schema.py FIXTURES codes; tools/ops/verify_data.py
    `fixture_entry`): its name, rows, cols and classes, X and y from their float32 bit words, the class codes. Once per
    lane run that fits one (a few dozen values)."""
    var t = verify_tables()
    if which < 0 or which >= len(t[].fixtures):
        raise Error("RuntimeError: mojolearn core verify: no fixture " + String(which))
    var where = String(VERIFY_INDEX_FILE)
    var k = t[].fixtures[which]
    var s = t[].starts[k]
    var ends = _line_ends(t[].index, s, t[].sizes[k])
    if len(ends) != 5:
        raise _bad(where, "holds fixture " + String(which) + " of " + String(len(ends)) + " lines, not 5")
    var name = _text(t[].index, s, ends[0] - s)
    var dims = List[Int]()
    var at = ends[0] + 1
    var w = at
    while w <= ends[1]:  # small-loop(the three numbers of the dimensions line)
        if w == ends[1] or t[].index[w] == UInt8(32):
            dims.append(_number(t[].index, at, w - at, where))
            at = w + 1
        w += 1
    if len(dims) != 3:
        raise _bad(where, "holds fixture " + String(which) + " without its rows, cols and classes")
    var x = List[Float32]()
    var y = List[Float32]()
    for part in range(2):  # small-loop(X then y)
        var lo = ends[1 + part] + 1
        var hi = ends[2 + part]
        var p = lo
        while p + 8 <= hi:  # small-loop(the words of one fixture array)
            var v = bitcast[DType.float32](_hex_word(t[].index, p))
            if part == 0:
                x.append(v)
            else:
                y.append(v)
            p += 9
    var codes = List[Int32]()
    at = ends[3] + 1
    w = at
    while w <= ends[4] and at < ends[4]:  # small-loop(the class codes)
        if w == ends[4] or t[].index[w] == UInt8(32):
            codes.append(Int32(_number(t[].index, at, w - at, where)))
            at = w + 1
        w += 1
    return VerifyFixture(name^, dims[0], dims[1], x^, y^, codes^, dims[2])
