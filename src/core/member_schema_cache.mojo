# SPDX-License-Identifier: Apache-2.0
"""THE SCHEMA ESTIMATORS, BUILT ONCE PER BINARY (lane LOOP-SPINE, 2026-12-06).

WHY. Building an estimator from the table is hundreds of `String` and `List` builds for a large one: every parameter,
method, attribute and refusal text appended into a new `SchemaEstimator` (until lane w55-schema-tables, 2026-12-13,
by a generated builder function, `schema_estimator(index)`; since then by core/member_schema_decode.mojo reading the
estimator's PACKED ROW, core/member_schema_rows.mojo: the same structure, the same once). Since the C library (lanes CAPI,
CAPI-STATE, R1 READER-3) that build ran on the per-call path of a state: once per C attribute read (twice in the
two-call sizing protocol), per fit AND per partial_fit step (`_fit_steps`), per nested estimator per fit stage of a
META (`_nested_stage`), per call given keywords, per get_param / set_params, per sizing question of a RESULT method;
and `schema_find(name)` (one `schema_estimator_name` if-chain and String per candidate, a quadratic walk of the
table) ran once per C attribute read and per method / attribute description. The estimators never change while
the process runs, so each is built ONCE here, at its first use, and every later use reads it by index:

  schema_estimator_ref(index)    the estimator `index`, built at its first use in this binary and kept for the
                                 process: one named-slot lookup, a scan of the section keys (one compare in a
                                 process with one binary using it) and one acquire load per use
  schema_find_cached(name)       the index of the estimator named `name` (-1 none): a compare per kept name (no
                                 String build, no if-chain), the names built once with the section
  schema_method_view_ref(i, m)   the keyword view of method m of estimator i (`schema_method_view`, the one body
                                 of core/member_schema.mojo `schema_method_estimator`), kept the same way: a call or
                                 a fit given keywords copied the method's params and every cond per call

THE SECTIONS (one per BINARY, never shared across binaries). The slot is process-wide by name (core/shared_slot.mojo)
and every binary that imports this module (the C library, each Python wheel unit that reads the schema, a Mojo API
program) reads it. A built estimator holds Strings that may point into the read-only data of the binary that built
it (a String made from a literal), so a binary reads ONLY the section it built: its key is the address of this
module's key literal in that binary (`_binary_key`), distinct per loaded binary. Two binaries therefore never read
each other's estimators, whatever their schema or compiler, and two copies of this code are safe: each owns its
section's words, written under the slot's one lock word and published with a release store (a reader that sees the
address sees the whole estimator). Nothing is ever freed (process lifetime, as the function plans of
core/function_route.mojo). A key left by a binary that was unloaded stays unused (its address is not that of any
live binary's literal unless the same library is loaded again at the same address, which builds the same table).

Serial by nature: one build per estimator per binary, under the slot's lock.
"""
from std.atomic import Atomic, Ordering
from std.memory.alloc import unsafe_alloc
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.member_schema_types import SchemaEstimator
# lane w55-schema-tables (2026-12-13): the table is packed data (core/member_schema_rows*.mojo). A build is two
# steps: the ROW (`schema_packed_row`: four words; in a split library one ask of the unit that owns the estimator's
# family, core/member_schema_seam.mojo) and its DECODING (`schema_decode_estimator`), still once per estimator per
# binary, here. The index gives the count, the names and the families (no hash in this module's closure).
# lane w622-untangle-hubs (2026-12-21): the count, the names and the families are the DIRECTORY's
# (core/member_schema_directory_read.mojo), taken once per binary when its section is made and kept in the section:
# this module compiles no list (in a split build the index unit answers it), and an estimator's use reads the same
# words it read before (the section's count where the generated count was a constant: one field load).
from core.member_schema_directory_read import SchemaDirectory
from core.member_schema_directory_source import schema_directory
from core.member_schema_rows import schema_packed_row
from core.member_schema_decode import schema_decode_estimator

#: Sections: binaries of one process that read the schema (each Python wheel unit that reads it is one).
comptime _SECTIONS = 1024
comptime _KEY_TEXT = "MojolearnSchemaEstimatorCacheKey"

comptime SchemaEstimatorPtr = MutPointer[SchemaEstimator, MutUntrackedOrigin]
comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]


struct _Section(Movable):
    """One binary's estimators: `estimators[i]` the address of estimator i (0 until its first use), written once
    under the slot's lock and read with an acquire load; `names` the table's names, made with the section. Sized
    once to the binary's table and never grown, so a reader indexes it with no lock."""
    var estimators: List[Int64]
    var names: List[String]
    #: per estimator, the address of its method views' address words (one per method; 0 until the first view of
    #: that estimator is asked), each view written once under the lock (`schema_method_view_ref`)
    var views: List[Int64]
    #: the binary's directory (lane w622), taken once when the section is made: `count` bounds every index
    var directory: SchemaDirectory

    def __init__(out self, directory: SchemaDirectory):
        self.directory = directory
        self.estimators = List[Int64](length=max(directory.count, 1), fill=Int64(0))
        self.views = List[Int64](length=max(directory.count, 1), fill=Int64(0))
        self.names = List[String](capacity=directory.count)
        for i in range(directory.count):  # driver-loop: over the table's names, once per binary
            self.names.append(directory.name_at(i))  # nine digits of the directory and one String each


struct SchemaEstimatorCache(Defaultable, Movable):
    """`keys[s]`: the binary key of section s (0: free); `bases[s]` the address of its `_Section`, stored before
    its key (release), so a reader that finds its key reads a published section. Sized at creation, never grown."""
    var lock: List[Int64]
    var keys: List[Int64]
    var bases: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.keys = List[Int64](length=_SECTIONS, fill=Int64(0))
        self.bases = List[Int64](length=_SECTIONS, fill=Int64(0))


# V2 (lane parity-wiring, 2026-12-08): SchemaAttribute gained `present_bits`, `rank3_at`, `rank3_kind` (the sections
# hold SchemaEstimator values); name and version move together
# V3 (lane parity-wiring round 2, 2026-12-08): SchemaAttribute gained `when2_at` / `when2_in`; name and version move
# together
# V4 (lane wiring-core, 2026-12-08): SchemaMethod gained `fit_keywords_of` (and SchemaAttribute the wiring-core fields
# below, when added); name and version move together
# V5 (lane w1113, 2026-12-29): SchemaEstimator gained `schema_word`; name and version move together
comptime _CACHE = SharedSlot[SchemaEstimatorCache, "MojolearnSchemaEstimatorCacheV5", 5]
comptime _SectionPtr = MutPointer[_Section, MutUntrackedOrigin]


@no_inline
def _binary_key() -> Int64:
    """This binary's key: the address of the key literal in its read-only data (module note, THE SECTIONS)."""
    return Int64(Int(StaticString(_KEY_TEXT).unsafe_ptr()))


def _section() raises -> _SectionPtr:
    """This binary's section, made at its first use (under the slot's lock) and kept for the process."""
    var cache = _CACHE.get_or_create_ptr()
    var key = _binary_key()
    var keys = rebind[_WordPtr](cache[].keys.unsafe_ptr())
    var bases = rebind[_WordPtr](cache[].bases.unsafe_ptr())
    for s in range(_SECTIONS):  # small-loop(the binaries of the process that read the schema: a handful)
        var k = Atomic.load[ordering=Ordering.ACQUIRE](keys.unsafe_offset(s))
        if k == key:
            return _SectionPtr(unsafe_from_address=Int(Atomic.load[ordering=Ordering.ACQUIRE](bases.unsafe_offset(s))))
        if k == 0:
            break
    # lane w622: the directory BEFORE this spin lock (in a split library its first question opens the index unit:
    # a dlopen under core/split_unit.mojo's own lock), once per binary: the fast path above never takes it
    var directory = schema_directory()
    var lock = rebind[_WordPtr](cache[].lock.unsafe_ptr())
    var address = 0
    shared_slot_lock(lock)
    try:
        var free = -1
        for s in range(_SECTIONS):  # small-loop(the sections, once per binary under the lock)
            var k = Atomic.load[ordering=Ordering.ACQUIRE](keys.unsafe_offset(s))
            if k == key:
                address = Int(Atomic.load[ordering=Ordering.ACQUIRE](bases.unsafe_offset(s)))
                break
            if k == 0:
                free = s
                break
        if address == 0:
            if free < 0:
                raise Error("RuntimeError: mojolearn core: more than " + String(_SECTIONS)
                    + " binaries of this process read the estimator schema")
            var made = unsafe_alloc[_Section](1)
            made.unsafe_write(_Section(directory))
            address = Int(made)
            # the section is whole before its address, and its address before its key (release): a reader that
            # finds the key reads a published section
            Atomic.store[ordering=Ordering.RELEASE](bases.unsafe_offset(free), Int64(address))
            Atomic.store[ordering=Ordering.RELEASE](keys.unsafe_offset(free), key)
    finally:
        shared_slot_unlock(lock)
    return _SectionPtr(unsafe_from_address=address)


def schema_estimator_ref(index: Int) raises -> SchemaEstimatorPtr:
    """Estimator `index` of the schema table, built at its first use in this binary and kept for the process (module
    note): its packed row decoded once, never on a later use. Read it in place
    (`ref e = schema_estimator_ref(i)[]`); it is never written after its publication. An index outside the table is
    refused in the table's own words."""
    # lane w622: the section first, then the bound (its directory's count: one field load where the generated count
    # was a constant; `_section()` was the next call before, so a use does the same work)
    return _estimator_in(_section(), index)


def schema_kind_ref(family: Int, kind: Int, plain: Bool, mut found: Int) raises -> SchemaEstimatorPtr:
    """The first schema estimator of member `family` and `kind` (with `plain`, the first that is no named constructor,
    C56), read as `schema_estimator_ref` reads it; `found` its table index, -1 when none (the pointer is then the table's
    first estimator and is never read). Audit w622a (Care, "No refactor adds cost on a hot path"): ONE section lookup serves the scan and
    the estimator. The scanners of (family, kind) (core/member_host_door.mojo `member_host_attribute_state`, once per
    state-valued attribute read; core/member_state_ops.mojo `member_state_schema_of`, once per function state output)
    read the generated count and digits at no lookup and then took the estimator (one lookup); lane w622 made them
    ask the directory first (a second lookup per call in a split library). Here they pay the one lookup they paid,
    and the scan reads the section's directory digits as the generated index's were read: nothing in the loop but
    the digits (and, with `plain`, the matching estimators' kept words, as the old loop's `schema_estimator_ref`)."""
    var section = _section()
    var d = section[].directory
    found = -1
    for i in range(d.count):  # small-loop(the schema's estimators, once per question)
        if d.family_at(i) != family or d.kind_at(i) != kind:  # the directory's digits: nothing is decoded
            continue
        var e = _estimator_in(section, i)
        if not plain or e[].constructs < 0:
            found = i
            return e
    # none: `found` stays -1 and the callers read nothing through the answer. A Pointer cannot be null (Mojo 1.2:
    # "Pointer is non-nullable"; first local compile, 2026-12-23), so the answer is the table's first estimator,
    # a valid address that is not read (the table always holds estimators)
    return _estimator_in(section, 0)


def _estimator_in(section: _SectionPtr, index: Int) raises -> SchemaEstimatorPtr:
    """`schema_estimator_ref`'s body over a section the caller already holds (no second lookup)."""
    if index < 0 or index >= section[].directory.count:
        raise Error("mojolearn core: no estimator " + String(index) + " in the schema table")  # the table's words
    var word = rebind[_WordPtr](section[].estimators.unsafe_ptr()).unsafe_offset(index)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if address != 0:
        return SchemaEstimatorPtr(unsafe_from_address=address)
    # FIRST USE in this binary. The row is asked for BEFORE the lock (lane w55-schema-tables): in a split library the
    # ask may open the owning unit (a dlopen and its HELLO under core/split_unit.mojo's own lock, milliseconds), and
    # this lock is a spin lock every other first use waits on. Two threads at one first use both ask (four words
    # each); one decodes, under the lock, as the builder ran under it before.
    var text = schema_packed_row(index, section[].directory.family_at(index))
    var cache = _CACHE.get_or_create_ptr()
    var lock = rebind[_WordPtr](cache[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
        if address == 0:
            var built = schema_decode_estimator(text)
            var kept = unsafe_alloc[SchemaEstimator](1)
            kept.unsafe_write(built^)
            address = Int(kept)
            # everything the estimator holds is written before this release
            Atomic.store[ordering=Ordering.RELEASE](word, Int64(address))
    finally:
        shared_slot_unlock(lock)
    return SchemaEstimatorPtr(unsafe_from_address=address)


def schema_find_cached(name: String) raises -> Int:
    """The table index of the estimator named `name` (its Python class name), -1 when none: one compare per kept
    name (module note)."""
    var section = _section()
    ref names = section[].names
    for i in range(len(names)):  # small-loop(the table's names, once per name resolved)
        if names[i] == name:
            return i
    return -1


def schema_method_view(e: SchemaEstimator, which: Int) raises -> SchemaEstimator:
    """THE ONE BODY of a method's keyword view (core/member_schema.mojo `schema_method_estimator` is its public name;
    moved here so the kept views below build it without an import cycle): an estimator named as `e` whose parameters
    are method `which`'s keyword parameters, whose `function` is the method's name and whose NEW words are the
    method's option words; it keeps `e`'s conditions (a method param's cond indexes the estimator's table)."""
    if which < 0 or which >= len(e.methods):
        raise Error("ValueError: mojolearn core: " + e.name + " has no method " + String(which))
    # the view is named by the estimator the caller made, also for an inherited method: its argument refusals say
    # "CrostonClassic.predict() missing ..." (2026-12-16; they once named the defining class, "_Croston.predict()",
    # a name no caller writes). Built once per binary
    var view = SchemaEstimator(e.name.copy(), e.family, e.kind, e.methods[which].options)
    view.function = e.methods[which].name.copy()
    view.unknown_text = e.methods[which].unknown_text.copy()  # lane core9: the method's own unknown-keyword words
    for k in range(len(e.methods[which].params)):  # small-loop(the method's keyword parameters)
        view.params.append(e.methods[which].params[k].copy())
    for k in range(len(e.conds)):  # small-loop(the estimator's cond nodes)
        view.conds.append(e.conds[k].copy())
    view.role = e.role
    return view^


def schema_method_view_ref(index: Int, which: Int) raises -> SchemaEstimatorPtr:
    """The keyword view of method `which` of estimator `index` (`schema_method_view`), built at its first use in this
    binary and kept for the process, read in place: a call or a fit given keywords read it per call (lane
    LOOP-SPINE: it copied the method's params and every cond of the estimator per call)."""
    var e = schema_estimator_ref(index)
    if which < 0 or which >= len(e[].methods):
        raise Error("ValueError: mojolearn core: " + e[].name + " has no method " + String(which))
    var section = _section()
    var head = rebind[_WordPtr](section[].views.unsafe_ptr()).unsafe_offset(index)
    var words = Int(Atomic.load[ordering=Ordering.ACQUIRE](head))
    if words != 0:
        var found = Int(Atomic.load[ordering=Ordering.ACQUIRE](_WordPtr(unsafe_from_address=words).unsafe_offset(which)))
        if found != 0:
            return SchemaEstimatorPtr(unsafe_from_address=found)
    var cache = _CACHE.get_or_create_ptr()
    var lock = rebind[_WordPtr](cache[].lock.unsafe_ptr())
    var address = 0
    shared_slot_lock(lock)
    try:
        words = Int(Atomic.load[ordering=Ordering.ACQUIRE](head))
        if words == 0:
            var count = len(e[].methods)
            var made = unsafe_alloc[Int64](count)
            for m in range(count):  # driver-loop: over one estimator's methods, once per binary
                made[unsafe_offset=m] = Int64(0)
            words = Int(made)
            Atomic.store[ordering=Ordering.RELEASE](head, Int64(words))
        var slot = _WordPtr(unsafe_from_address=words).unsafe_offset(which)
        address = Int(Atomic.load[ordering=Ordering.ACQUIRE](slot))
        if address == 0:
            var built = schema_method_view(e[], which)
            var kept = unsafe_alloc[SchemaEstimator](1)
            kept.unsafe_write(built^)
            address = Int(kept)
            Atomic.store[ordering=Ordering.RELEASE](slot, Int64(address))
    finally:
        shared_slot_unlock(lock)
    return SchemaEstimatorPtr(unsafe_from_address=address)
