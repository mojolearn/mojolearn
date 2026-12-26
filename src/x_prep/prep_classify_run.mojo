# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the classifier x_prep program (lane entangled-programs, 2026-11-12), the run half of
x_prep/prep_classify_prog_run.mojo, moved here unchanged by lane untangle2-map (2026-12-09; the orchestrator's decision
on untangle-classical-AUDIT A's doubt: the module was listed as a leaf but carried a whole program run compiled into
several units). The program model and its builders stay there (a leaf: words and stage builders only); this module is
the prep stack's, reached by the NaiveBayes / Discriminant members and the covariance functions through
x_prep/seam_cls_run.mojo `seam_cls_borrowed_run_at` (x_prep/cls_run_seam.mojo `cls_borrowed_run`: once per program run),
so the prep unit compiles the run and a family unit only its programs.

`cls_prog_execute` is the run the shared arena runner made for this program
(bindings/arena_prog_native.mojo `_prep_run_impl` with native stage words and
no device output), on the image's x_prep transport (`EntryRef`,
x_prep/transport_abi.mojo) instead of the Python `x_prep_run*` /
`x_prep_dev_*` entries: the same executors (x_prep/transport_*.mojo call the
bodies the Python entries called), the same arena layout, input copies,
direct and gathered device inputs, range descriptors and stage words, the same
route choice. No bit moves.
"""
from std.memory import unsafe_memcpy, ArcPointer
from core.entry_table import EntryRef
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_RUN, XP_RUN_SCRATCH, XP_RUN_OUT, XP_RUN_RANGES, XP_DEV_PUT, XP_DEV_FREE, XP_DEV_TAKE_ROWS
from core.arena_prog_run import _add_input, _merge_pairs, _pad
from core.entry_table import entry_ref_unresolved
from core.arena_state import ARENA_CACHES, ARENA_HANDLE_NONE, DeviceCacheState, arena_handle
from core.fold_x_word import fold_x_slot
from core.arena_cache_run import (
    ArenaCachePut, arena_cache_upload, arena_cache_drop, arena_scope_cache, arena_scope_cache_found,
    arena_scope_floor,
)
from x_prep.prep_classify_prog_run import (
    CLS_F32P, CLS_STAGE_WORDS, CLS_IN_BUFFER, ClsInput, ClsProgram, ClsRunPlan, ClsArena, ClsBorrowed, ClsBorrowedDone,
)


@fieldwise_init
struct ClsRunInput(ImplicitlyCopyable, Movable):
    """One input as the door resolved it. `source`: a resident slot the
    door's cache holds (-1: none). `direct`: put from its own buffer into a
    slot this run owns. `gather`: a DeviceRows selection taken on the device
    out of its base (the base's resident slot `base_slot`, or put from
    `base_address` / `base_words` into a slot this run owns)."""
    var offset: Int
    var words: Int
    var address: Int
    var source: Int
    var direct: Bool
    var gather: Bool
    var base_slot: Int
    var base_address: Int
    var base_words: Int
    var indices: Int
    var n_indices: Int
    var row_words: Int


@fieldwise_init
struct ClsRoute(ImplicitlyCopyable, Movable):
    """The run's route words, read by the door from the selected image:
    device scratch, the `x_prep_run_out` entry, the range runner."""
    var dev_scratch: Bool
    var has_out: Bool
    var ranges: Bool


def _without(pairs: List[Int], lo: Int, hi: Int) -> List[Int]:
    """The [start, end) pairs less the words [lo, hi)."""
    var rest = List[Int](capacity=len(pairs) + 2)
    for i in range(len(pairs) // 2):  # small-loop(a program's output ranges: a handful)
        var start = pairs[2 * i]
        var end = pairs[2 * i + 1]
        if hi <= start or lo >= end:
            rest.append(start)
            rest.append(end)
            continue
        if lo > start:
            rest.append(start)
            rest.append(lo)
        if hi < end:
            rest.append(hi)
            rest.append(end)
    return rest^


def cls_prog_execute(key: EntryRef, program: ClsProgram, inputs: List[ClsRunInput], arena: Int,
                     route: ClsRoute, mut owned: List[Int]) raises:
    """RUN: the inputs into the arena (or onto the device), then one program
    run. Every slot this run acquires is appended to `owned` (the door
    releases them, `cls_prog_release`). The door keeps every addressed
    buffer alive and has released the GIL."""
    var ha = program.size
    var sc = program.scratch_size
    var host_words = ha + (0 if route.dev_scratch else sc)
    var ins = List[Int32]()
    for k in range(len(inputs)):  # driver-loop: over the program's input buffers
        var r = inputs[k]
        if r.words == 0:
            continue
        var src = r.source
        if r.gather:
            var base_slot = r.base_slot
            if base_slot < 0:
                var put_src: List[Int] = [r.base_address]
                base_slot = xp_transport_call(key, XP_DEV_PUT, put_src, [r.base_words])
                owned.append(base_slot)
            var idx: List[Int] = [r.indices]
            src = xp_transport_call(key, XP_DEV_TAKE_ROWS, idx, [base_slot, r.row_words, r.n_indices])
            owned.append(src)
        elif r.direct:
            var put_src: List[Int] = [r.address]
            src = xp_transport_call(key, XP_DEV_PUT, put_src, [r.words])
            owned.append(src)
        if src < 0:
            unsafe_memcpy(dest=CLS_F32P(unsafe_from_address=arena + 4 * r.offset),
                          src=CLS_F32P(unsafe_from_address=r.address), count=r.words)
        _add_input(ins, r.offset, r.offset + r.words, src)
    var stages = program.stage_words()
    var nst = len(program.stages) // CLS_STAGE_WORDS
    var pa = Int(stages.unsafe_ptr())
    if route.ranges:
        # the shared ranges runner (x_prep/arena_io.mojo): the inputs go up,
        # the rest of the host arena starts zero on the device, and
        # everything but the inputs (and the in-out inputs) comes back
        var pairs = List[Int]()
        var at = 0
        for i in range(len(ins) // 3):  # driver-loop: complement of the input ranges over the host arena
            var lo = Int(ins[3 * i])
            if lo > at:
                pairs.append(at)
                pairs.append(lo)
            at = max(at, Int(ins[3 * i + 1]))
        if at < ha:
            pairs.append(at)
            pairs.append(ha)
        for j in range(len(program.inout)):  # driver-loop: the in-out input ranges come back too
            pairs.append(program.inout[j])
        for k in range(len(program.kept) // 3):  # small-loop(the words that stay: none in an ordinary run)
            pairs = _without(pairs, program.kept[3 * k], program.kept[3 * k] + program.kept[3 * k + 1])
        var outs = _merge_pairs(pairs^)
        for k in range(len(program.kept) // 3):  # small-loop(the same: x_prep/arena_io.mojo's slot quads)
            outs.append(Int32(program.kept[3 * k]))
            outs.append(Int32(program.kept[3 * k] + program.kept[3 * k + 1]))
            outs.append(Int32(-program.kept[3 * k + 2] - 2))
            outs.append(Int32(1))
        var n_in = len(ins) // 3
        var n_out = len(outs) // 4
        var ia = _pad(ins^, [Int32(0), Int32(0), Int32(-1)])  # moved in, not copied (its last use)
        var oa = _pad(outs^, [Int32(0), Int32(0), Int32(-1), Int32(1)])
        var addresses: List[Int] = [arena, pa, 0, Int(ia.unsafe_ptr()), Int(oa.unsafe_ptr())]
        _ = xp_transport_call(key, XP_RUN_RANGES, addresses, [ha, sc if route.dev_scratch else 0, 0, nst, n_in, n_out])
        # The address words are not owners: keep both descriptor lists live.
        _ = ia^
        _ = oa^
    elif len(program.kept) > 0:
        raise Error("RuntimeError: x_prep: this image keeps no answer in its device store")
    elif route.dev_scratch:
        if route.has_out:
            var addresses: List[Int] = [arena, pa, 0]
            _ = xp_transport_call(key, XP_RUN_OUT, addresses, [ha, sc, 0, nst])
        else:
            var addresses: List[Int] = [arena, pa]
            _ = xp_transport_call(key, XP_RUN_SCRATCH, addresses, [ha, sc, nst])
    else:
        var addresses: List[Int] = [arena, pa]
        _ = xp_transport_call(key, XP_RUN, addresses, [host_words, nst])
    _ = stages^


def cls_prog_release(key: EntryRef, owned: List[Int]) -> String:
    """Free every slot one run acquired, newest first, even when one fails;
    the failures as text (empty on success)."""
    var failures = String()
    for i in range(len(owned)):  # driver-loop: over the device slots one program run acquired
        var slot = owned[len(owned) - 1 - i]
        try:
            _ = xp_transport_call(key, XP_DEV_FREE, List[Int](), [slot])
        except error:
            failures += ("" if failures.byte_length() == 0 else "; ") + "slot " + String(slot) + ": " + String(error)
    return failures


# ---------------------------------------------------------------- the typed run
# Lane ma-pub-kernel round 5 (2026-11-21): the run policy of one classifier
# program (the image's route words, the Int32 bound, which input stays
# resident, goes up directly or is copied, the release of the run's slots
# and the drop of stale resident copies) was written in the door over Python
# objects (`ClsProg.run`). It is typed here so the door (UNPACK: addresses,
# the thread's scope word, the store) and a member (core/naive_bayes_member.mojo:
# borrowed views, the caller's scope word) run the SAME policy. Same route
# choice, same input choices, same executor calls in the same order.
comptime CLS_INT32_MAX = 2147483647
# An input of at least this many words goes up from its own buffer into a
# slot freed after the run (`_expansion_prep._DIRECT_MIN_WORDS`).
comptime CLS_DIRECT_MIN_WORDS = 1048576

#: `cls_input_choice` answers
comptime CLS_INPUT_HOST = 0      # copied into the host arena
comptime CLS_INPUT_RESIDENT = 1  # the scope's cache holds (or takes) its device copy
comptime CLS_INPUT_DIRECT = 2    # put from its own buffer into a slot this run owns


def cls_run_route(plan: ClsRunPlan, program: ClsProgram) raises -> ClsRoute:
    """The run's route words for `program` on the image of `plan`, and the
    refusal of a program past the native Int32 indexing bound."""
    var sc = program.scratch_size
    var has_scratch_entry = sc > 0 and not plan.has_out and plan.has_scratch
    var dev_scratch = sc > 0 and (plan.has_out or has_scratch_entry)
    if program.size + sc > CLS_INT32_MAX:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    # TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    var ranges = (dev_scratch or sc == 0) and plan.has_ranges
    return ClsRoute(dev_scratch, plan.has_out, ranges)


def cls_host_words(program: ClsProgram, route: ClsRoute) -> Int:
    """The words of the host arena of one run (the scratch region too when
    the image keeps no device scratch)."""
    return program.size + (0 if route.dev_scratch else program.scratch_size)


def _cls_cache_find(lease: ArcPointer[DeviceCacheState], address: Int, words: Int) raises -> Int:
    return lease[].find(address, words, True)


struct ClsResident(Movable):
    """The caller's `resident()` scope for ONE program run: the scope's handle
    word (`ARENA_HANDLE_NONE` outside a scope, or when the image has no device
    store), its size floor and the image's transport entry. The scope's cache
    on that entry is created and leased at the first input the run keeps
    resident (one scope acquire, one lease per run; a hit is one typed lookup)."""
    var scope: Int
    var min_words: Int
    var store: EntryRef
    var cache: Int
    var lease: Optional[ArcPointer[DeviceCacheState]]

    def __init__(out self):
        self.scope = ARENA_HANDLE_NONE
        self.min_words = 0
        self.store = entry_ref_unresolved()
        self.cache = ARENA_HANDLE_NONE
        self.lease = Optional[ArcPointer[DeviceCacheState]]()

    def __init__(out self, scope: Int, min_words: Int, store: EntryRef):
        self.scope = scope
        self.min_words = min_words
        self.store = store
        self.cache = ARENA_HANDLE_NONE
        self.lease = Optional[ArcPointer[DeviceCacheState]]()

    def active(self) -> Bool:
        return self.scope >= 0

    def keeps(self, rows: Bool, words: Int) -> Bool:
        """Whether the run keeps an input of `words` words resident (a
        DeviceRows base at any size)."""
        return self.scope >= 0 and (rows or words >= self.min_words)

    def find(mut self, address: Int, words: Int) raises -> Int:
        """The store id of the resident copy of (`address`, `words`), counted
        as a hit, or -1."""
        if not self.lease:
            self.cache = arena_scope_cache(self.scope, self.store, "x_prep")
            self.lease = Optional[ArcPointer[DeviceCacheState]](ARENA_CACHES.acquire(arena_handle(self.cache)))
        return _cls_cache_find(self.lease.value(), address, words)

    def put(self, address: Int, words: Int, pin: Int) raises -> ArenaCachePut:
        """After a `find` miss: upload the buffer and publish it with the pin
        token `pin` (a reference the caller took for the cache; `pinned`
        False in the answer hands it back). No Python is touched: the door
        releases the GIL around this call."""
        return arena_cache_upload(self.cache, self.store, address, words, pin)


def cls_input_choice(record: ClsInput, route: ClsRoute, plan: ClsRunPlan, resident: ClsResident) -> Int:
    """Where one caller buffer (not a device gather) goes: the scope's cache,
    a direct put, or the host arena. An in-out input and a run without the
    range runner always copy."""
    if not route.ranges or record.in_out:
        return CLS_INPUT_HOST
    if resident.keeps(False, record.words):
        return CLS_INPUT_RESIDENT
    if plan.dev_store and record.words >= CLS_DIRECT_MIN_WORDS:
        return CLS_INPUT_DIRECT
    return CLS_INPUT_HOST


struct ClsRunDone(Movable):
    """What one run hands back to its boundary: the run's own failure
    (`failed`, `error`), the failures of the cleanup after it (`cleanup`,
    empty: none) and the pin tokens of resident copies the run dropped (the
    boundary unpins them last, with the interpreter held)."""
    var failed: Bool
    var error: String
    var cleanup: String
    var pins: List[Int]

    def __init__(out self):
        self.failed = False
        self.error = String("")
        self.cleanup = String("")
        self.pins = List[Int]()

    def keep_cleanup(mut self, text: String):
        if text.byte_length() > 0:
            self.cleanup += ("" if self.cleanup.byte_length() == 0 else "; ") + text


def cls_prog_run(plan: ClsRunPlan, program: ClsProgram, records: List[ClsRunInput], arena: Int, route: ClsRoute,
                 resident: ClsResident, inout_addresses: List[Int], inout_words: List[Int]) -> ClsRunDone:
    """RUN of one program: the inputs and the stages (`cls_prog_execute`),
    then, whether or not it failed, the release of every slot the run
    acquired and the drop of the resident copies of its in-out inputs (a
    stage rewrote their host words; `inout_addresses` / `inout_words` are
    their buffers' identities, empty when the caller has none that could be
    resident). Never raises: the boundary reports from the answer. The
    caller keeps every addressed buffer alive and holds no interpreter lock."""
    var done = ClsRunDone()
    var owned = List[Int](capacity=2 * len(records))
    try:
        cls_prog_execute(plan.key, program, records, arena, route, owned)
    except error:
        done.failed = True
        done.error = String(error)
    done.keep_cleanup(cls_prog_release(plan.key, owned))
    if resident.active() and len(inout_addresses) > 0:
        try:
            var cache = arena_scope_cache_found(resident.scope, resident.store, "x_prep")
            if cache >= 0:
                var released = arena_cache_drop(cache, resident.store, inout_addresses, inout_words)
                for i in range(len(released.pins)):  # driver-loop: over the pins of the dropped in-out copies
                    done.pins.append(released.pins[i])
                done.keep_cleanup(released.failure)
        except drop_error:
            done.keep_cleanup("resident in-out drop: " + String(drop_error))
    return done^


def _cls_borrowed_slot(mut resident: ClsResident, source: ClsBorrowed, mut kept: Int) raises -> Int:
    # The resident copy of a pinned buffer: found, or put once and published.
    var found = resident.find(source.address, source.words)
    if found >= 0:
        return found
    var put = resident.put(source.address, source.words, source.pin)
    if put.pinned:
        kept = source.pin
    return put.store_id


def cls_borrowed_run_body(plan: ClsRunPlan, program: ClsProgram, sources: List[ClsBorrowed], scope: Int,
                          mut kept: Int) raises -> ClsBorrowedDone:
    """UNPACK-free run of one program for a typed caller: the route words,
    the arena, the door's input choices (`cls_input_choice`; a pinned buffer
    in an active scope stays resident there, a gathered record takes its
    rows on the device out of that resident base) and `cls_prog_run`.
    `scope`: the caller's scope handle word, negative outside a scope.
    `kept`: written with the pin token at the moment the scope's cache takes
    a source's pin reference (left as given otherwise), so the caller knows
    it whether this run returns or raises (the member ABI's pin rule).
    Raises the run's failure in the door's words. (Was `cls_borrowed_run`; the name went to the members' entry,
    x_prep/cls_run_seam.mojo, which reaches this body through the prep stack's seam: lane untangle2-map.)"""
    var route = cls_run_route(plan, program)
    var resident = ClsResident()
    if scope >= 0 and plan.dev_store and route.ranges:
        resident = ClsResident(scope, arena_scope_floor(scope), plan.key)
    var arena = ClsArena(cls_host_words(program, route))
    var records = List[ClsRunInput](capacity=len(program.inputs))
    var next_source = 0
    for k in range(len(program.inputs)):  # driver-loop: over the program's input records
        var record = program.inputs[k]
        if record.kind != CLS_IN_BUFFER:
            if record.words > 0:
                records.append(ClsRunInput(record.offset, record.words, program.const_address(record), -1,
                                           False, False, -1, 0, 0, 0, 0, 0))
            continue
        if next_source >= len(sources):
            raise Error("RuntimeError: x_prep program: a caller buffer record has no source")
        var source = sources[next_source]
        next_source += 1
        if record.words == 0:
            continue
        if source.address < 0:
            # A HAND-OFF X (lane w833; THE FOLD X WORD, core/fold_x_word.mojo): a slot of this program's own store, read as
            # a resident input is and not this run's to free
            if not (route.ranges and plan.dev_store):
                raise Error("RuntimeError: x_prep: this image reads no input from its device store")
            records.append(ClsRunInput(record.offset, record.words, 0, fold_x_slot(source.address), False, False, -1, 0, 0,
                                       0, 0, 0))
            continue
        if source.index != 0:
            if not (route.ranges and plan.take_rows):
                raise Error("RuntimeError: x_prep: this image gathers no rows on the device")
            var base_slot = -1
            if resident.active() and source.pin != 0:
                base_slot = _cls_borrowed_slot(resident, source, kept)
            records.append(ClsRunInput(record.offset, record.words, 0, -1, False, True, base_slot, source.address,
                                       source.words, source.index, source.n_index, source.row_words))
            continue
        var choice = cls_input_choice(record, route, plan, resident)
        var slot = -1
        var direct = choice == CLS_INPUT_DIRECT
        if choice == CLS_INPUT_RESIDENT:
            if source.pin != 0:
                slot = _cls_borrowed_slot(resident, source, kept)
            else:
                # nothing pins the words: this run's own slot, as outside a scope
                direct = plan.dev_store and record.words >= CLS_DIRECT_MIN_WORDS
        records.append(ClsRunInput(record.offset, record.words, 0 if slot >= 0 else source.address, slot, direct,
                                   False, -1, 0, 0, 0, 0, 0))
    var done = cls_prog_run(plan, program, records, arena.address, route, resident, List[Int](), List[Int]())
    if done.failed:
        if done.cleanup.byte_length() > 0:
            raise Error("RuntimeError: x_prep operation failed: " + done.error + "; cleanup also failed: " + done.cleanup)
        raise Error(done.error)
    if done.cleanup.byte_length() > 0:
        raise Error("RuntimeError: x_prep slot cleanup failed: " + done.cleanup)
    _ = records^
    return ClsBorrowedDone(arena^, kept)
