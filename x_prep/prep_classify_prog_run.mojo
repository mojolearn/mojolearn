# SPDX-License-Identifier: Apache-2.0
"""RUN of the classifier x_prep program (lane entangled-programs, 2026-11-12).

`ClsProgram` is the typed program of the native classifier owner
(bindings/prep_classify_native.mojo): `_expansion_prep._Prog`'s layout rules
(alloc, work, put, put_list, put_codes, put_words, put_ints, stage) on native
words. Constant inputs (`put_list`, `put_scalar`, `put_ints`) are program-owned
native words (were a Python array each); a caller buffer is an input record
whose owner the door (bindings/prep_classify_prog.mojo `ClsProg`) keeps alive.

`cls_prog_execute` is the run the shared arena runner made for this program
(bindings/arena_prog_native.mojo `_prep_run_impl` with native stage words and
no device output), on the image's x_prep transport (`EntryRef`,
x_prep/transport_abi.mojo) instead of the Python `x_prep_run*` /
`x_prep_dev_*` entries: the same executors (x_prep/transport_*.mojo call the
bodies the Python entries called), the same arena layout, input copies,
direct and gathered device inputs, range descriptors and stage words, the same
route choice. The door resolves the Python-held parts (the selected image, its
entry presence words, the resident cache slots, DeviceRows fields) in UNPACK
and releases the GIL around this call. No bit moves.
"""
from std.memory import unsafe_memcpy, ArcPointer
from core.entry_table import EntryRef
from x_prep.host_zero_arena import HostZeroArena
from x_prep.prep_entry_table import xp_transport_call
from x_prep.transport_abi import XP_RUN, XP_RUN_SCRATCH, XP_RUN_OUT, XP_RUN_RANGES, XP_DEV_PUT, XP_DEV_FREE, XP_DEV_TAKE_ROWS
from core.arena_prog_run import _add_input, _merge_pairs, _pad
from core.entry_table import entry_ref_unresolved
from core.arena_state import ARENA_CACHES, ARENA_HANDLE_NONE, DeviceCacheState, arena_handle
from core.arena_cache_run import (
    ArenaCachePut, arena_cache_upload, arena_cache_drop, arena_scope_cache, arena_scope_cache_found,
    arena_scope_floor,
)

comptime CLS_F32P = MutPointer[Float32, MutUntrackedOrigin]
# Words of one stage record: op, total and the fourteen parameters.
comptime CLS_STAGE_WORDS = 16
comptime CLS_PARAMS = 14
# `_expansion_prep._NONE`: an absent stage operand.
comptime CLS_NONE = -1

#: input record kinds
comptime CLS_IN_BUFFER = 0   # a door-held buffer (float32 or int32 words), or a DeviceRows
comptime CLS_IN_CONST_F = 1  # program-owned float32 words (`put_list`)
comptime CLS_IN_CONST_I = 2  # program-owned int32 words (`put_ints`)


@fieldwise_init
struct ClsInput(ImplicitlyCopyable, Movable):
    """One input record: its arena offset and word count, its kind, the
    constant's index (constants) and whether a stage rewrites it and the
    caller reads it back (`in_out`)."""
    var offset: Int
    var words: Int
    var kind: Int
    var index: Int
    var in_out: Bool


struct ClsProgram(Movable):
    """One x_prep program: its host words, its device scratch words, the
    input records, the native constants and the stage words (a scratch word
    s is the stage word -(s + 2) until the run)."""
    var size: Int
    var scratch_size: Int
    var work_on: Bool
    var inputs: List[ClsInput]
    var inout: List[Int]
    var stages: List[Int]
    var consts_f: List[List[Float32]]
    var consts_i: List[List[Int32]]

    def __init__(out self, work_on: Bool):
        self.size = 0
        self.scratch_size = 0
        self.work_on = work_on
        self.inputs = List[ClsInput]()
        self.inout = List[Int]()
        self.stages = List[Int]()
        self.consts_f = List[List[Float32]]()
        self.consts_i = List[List[Int32]]()

    def alloc(mut self, n: Int) -> Int:
        var offset = self.size
        self.size += max(n, 0)
        return offset

    def scratch(mut self, n: Int) -> Int:
        var offset = self.scratch_size
        self.scratch_size += max(n, 0)
        return -(offset + 2)

    def work(mut self, n: Int) -> Int:
        """`_Prog.work`: device scratch under the prep-apple3 `work` change,
        else arena words."""
        if not self.work_on:
            return self.alloc(n)
        return self.scratch(n)

    def input(mut self, words: Int, kind: Int, index: Int, in_out: Bool) -> Int:
        """`_Prog.put`'s layout: `words` arena words for one input record."""
        var offset = self.alloc(words)
        self.inputs.append(ClsInput(offset, words, kind, index, in_out))
        if in_out and words > 0:
            self.inout.append(offset)
            self.inout.append(offset + words)
        return offset

    def put_list(mut self, values: List[Float64], in_out: Bool = False) -> Int:
        """`_Prog.put_list`: float32 words of a parameter list ([0.0] when empty)."""
        var words = List[Float32](length=max(len(values), 1), fill=0.0)
        for i in range(len(values)):  # driver-loop: over a parameter list (priors, scalars, model-structure words)
            words[i] = Float32(values[i])
        var count = len(words)
        self.consts_f.append(words^)
        return self.input(count, CLS_IN_CONST_F, len(self.consts_f) - 1, in_out)

    def put_ints(mut self, values: List[Int]) -> Int:
        """`_Prog.put_ints`: int32 words read by `ldi` ([0] when empty)."""
        var words = List[Int32](length=max(len(values), 1), fill=0)
        for i in range(len(values)):  # driver-loop: over a parameter list of int words
            words[i] = Int32(values[i])
        var count = len(words)
        self.consts_i.append(words^)
        return self.input(count, CLS_IN_CONST_I, len(self.consts_i) - 1, False)

    def stage(mut self, op: Int, total: Int, params: List[Int]):
        """`_Prog.stage`: op, total, the parameters, zero padding."""
        self.stages.append(op)
        self.stages.append(total)
        for i in range(len(params)):  # driver-loop: over at most fourteen stage parameters
            self.stages.append(params[i])
        for _ in range(CLS_PARAMS - len(params)):  # driver-loop: over the padding of the fixed fourteen-word stage ABI
            self.stages.append(0)

    def const_address(self, record: ClsInput) -> Int:
        if record.kind == CLS_IN_CONST_F:
            return Int(self.consts_f[record.index].unsafe_ptr())
        return Int(self.consts_i[record.index].unsafe_ptr())

    def stage_words(self) -> List[Int32]:
        """The stage records as the runner's Int32 words; a scratch word s
        sits past the host arena (no device output region)."""
        var host = self.size
        var words = List[Int32](capacity=max(len(self.stages), 1))
        for i in range(len(self.stages) // CLS_STAGE_WORDS):  # driver-loop: over the program's stages
            for k in range(CLS_STAGE_WORDS):  # small-loop(params: the fixed sixteen-word stage record)
                var word = self.stages[i * CLS_STAGE_WORDS + k]
                if k >= 2 and word < -1:
                    word = host - word - 2
                words.append(Int32(word))
        if len(words) == 0:
            words.append(0)  # the runner always receives a valid pointer
        return words^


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
        var outs = _merge_pairs(pairs^)
        var n_in = len(ins) // 3
        var n_out = len(outs) // 4
        var ia = _pad(ins^, [Int32(0), Int32(0), Int32(-1)])  # moved in, not copied (its last use)
        var oa = _pad(outs^, [Int32(0), Int32(0), Int32(-1), Int32(1)])
        var addresses: List[Int] = [arena, pa, 0, Int(ia.unsafe_ptr()), Int(oa.unsafe_ptr())]
        _ = xp_transport_call(key, XP_RUN_RANGES, addresses, [ha, sc if route.dev_scratch else 0, 0, nst, n_in, n_out])
        # The address words are not owners: keep both descriptor lists live.
        _ = ia^
        _ = oa^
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


@fieldwise_init
struct ClsRunPlan(ImplicitlyCopyable, Movable):
    """The selected image as one run reads it: its x_prep transport entry and
    its capabilities (`has_ranges` is the `x_prep_run_ranges` entry).
    `dev_store`:
    both `x_prep_dev_put` and `x_prep_dev_free`. `take_rows`: those two and
    `x_prep_dev_take_rows`."""
    var key: EntryRef
    var has_out: Bool
    var has_scratch: Bool
    var has_ranges: Bool
    var dev_store: Bool
    var take_rows: Bool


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


# ---------------------------------------------------------------- a typed caller's run
# A caller without Python owners (a member): its buffers are borrowed
# addresses in record order, the arena is native, the resident scope is the
# handle word its own caller read at UNPACK.
# The typed caller's arena is the members' one (core/host_zero_arena.mojo).
comptime ClsArena = HostZeroArena


@fieldwise_init
struct ClsBorrowed(ImplicitlyCopyable, Movable):
    """One caller buffer of a typed caller, in record order. `words`: the
    words of the whole buffer at `address` (its identity in a resident
    cache). `pin`: the pin token of the object that owns those words, 0 when
    nothing pins them (the buffer is then never kept resident: a later
    buffer could reuse its address). `index` nonzero: the record is the
    rows `index[0 .. n_index)` (int64) of the buffer, `row_words` words
    each, gathered on the device."""
    var address: Int
    var words: Int
    var pin: Int
    var index: Int
    var n_index: Int
    var row_words: Int


struct ClsBorrowedDone(Movable):
    """The arena after a typed caller's run, and the pin token the scope's
    cache took (0: none; the caller's reference now belongs to the cache)."""
    var arena: ClsArena
    var kept_pin: Int

    def __init__(out self, var arena: ClsArena, kept_pin: Int):
        self.arena = arena^
        self.kept_pin = kept_pin


def _cls_borrowed_slot(mut resident: ClsResident, source: ClsBorrowed, mut kept: Int) raises -> Int:
    # The resident copy of a pinned buffer: found, or put once and published.
    var found = resident.find(source.address, source.words)
    if found >= 0:
        return found
    var put = resident.put(source.address, source.words, source.pin)
    if put.pinned:
        kept = source.pin
    return put.store_id


def cls_borrowed_run(plan: ClsRunPlan, program: ClsProgram, sources: List[ClsBorrowed], scope: Int,
                     mut kept: Int) raises -> ClsBorrowedDone:
    """UNPACK-free run of one program for a typed caller: the route words,
    the arena, the door's input choices (`cls_input_choice`; a pinned buffer
    in an active scope stays resident there, a gathered record takes its
    rows on the device out of that resident base) and `cls_prog_run`.
    `scope`: the caller's scope handle word, negative outside a scope.
    `kept`: written with the pin token at the moment the scope's cache takes
    a source's pin reference (left as given otherwise), so the caller knows
    it whether this run returns or raises (the member ABI's pin rule).
    Raises the run's failure in the door's words."""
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


# ---------------------------------------------------------------- typed programs
# Lane ma-pub-kernel round 5 (2026-11-21): the statistics groups, the
# GaussianNB fit and the scoring program of the seven classifiers were staged
# by the door over its Python-holding `ClsProg` with the mode read from
# Python objects inside each group. They are typed here: sizes and the
# image's mode bits arrive as words read once at UNPACK, a caller buffer is an
# input record the caller owns in record order. The door
# (bindings/prep_classify_native_door.mojo) and the members
# (core/naive_bayes_member.mojo) build through these: same allocations, same
# stage words, same order as the door's builders, so no bit moves.
comptime CLS_OP_I2F = 10
comptime CLS_OP_BINARIZE = 12
comptime CLS_OP_MATMUL = 13
comptime CLS_OP_ROW_SOFTMAX = 14
comptime CLS_OP_ROW_ARGMAX = 15
comptime CLS_OP_COL_STATS = 1
comptime CLS_OP_CLASS_STATS = 16
comptime CLS_OP_GNB_EPS = 27
comptime CLS_OP_GNB_PARAMS = 28
comptime CLS_OP_GNB_JLL = 29
comptime CLS_OP_CAT_JLL = 35
comptime CLS_OP_LDA_PREP = 36
comptime CLS_OP_QDA_DEC = 42
comptime CLS_OP_GATHER_COLS = 61
comptime CLS_OP_CLASS_STATS_W = 86
comptime CLS_OP_COLB_PART = 124
comptime CLS_OP_COLB_FOLD = 125
comptime CLS_OP_COLB_SS = 126
comptime CLS_OP_COLB_VAR = 127
comptime CLS_OP_CSB_PART = 129
comptime CLS_OP_CSB_FOLD = 130
comptime CLS_OP_CSB_SS = 131
comptime CLS_OP_CSB_VAR = 132
comptime CLS_OP_CSB1_PART = 162
comptime CLS_OP_CSB1_SS = 165
comptime CLS_OP_Q64_SOFTMAX = 213
# x_prep/blocked.mojo XB: the rows a block unit folds.
comptime CLS_XB = 2048

#: classifier kinds of the scoring program
comptime CLS_KIND_GNB = 0
comptime CLS_KIND_MNB = 1
comptime CLS_KIND_BNB = 2
comptime CLS_KIND_CNB = 3
comptime CLS_KIND_CAT = 4
comptime CLS_KIND_LDA = 5
comptime CLS_KIND_QDA = 6

#: what a scoring program reads back
comptime CLS_W_PREDICT = 1
comptime CLS_W_PROBA = 2
comptime CLS_W_LOG = 4


def cls_buffer(mut program: ClsProgram, words: Int) -> Int:
    """One caller buffer of `words` words as an input record (the caller
    owns its words through the run, in record order)."""
    return program.input(words, CLS_IN_BUFFER, -1, False)


def cls_scalar(mut program: ClsProgram, value: Float64) -> Int:
    var one: List[Float64] = [value]
    return program.put_list(one)


def cls_col_stats(mut program: ClsProgram, xo: Int, n: Int, d: Int, out_buf: Int, variance: Bool, blocked: Bool):
    """`_col_stats`: six rows of d (count, mean, variance, min, max, max |x|),
    in the blocked order when `blocked`."""
    if not blocked:
        var plain: List[Int] = [xo, n, d, out_buf]
        program.stage(CLS_OP_COL_STATS, d, plain)
        return
    var nb = (n + CLS_XB - 1) // CLS_XB
    var part = program.work(5 * nb * d)
    var part_words: List[Int] = [xo, n, d, part, nb]
    program.stage(CLS_OP_COLB_PART, nb * d, part_words)
    var fold_words: List[Int] = [part, nb, d, out_buf]
    program.stage(CLS_OP_COLB_FOLD, d, fold_words)
    if variance:
        var ss = program.work(nb * d)
        var ss_words: List[Int] = [xo, n, d, out_buf, ss, nb]
        program.stage(CLS_OP_COLB_SS, nb * d, ss_words)
        var var_words: List[Int] = [ss, nb, d, out_buf]
        program.stage(CLS_OP_COLB_VAR, d, var_words)


def cls_class_stats(mut program: ClsProgram, wo: Int, total: Int, xo: Int, n: Int, d: Int, yo: Int, K: Int,
                    cnt: Int, mean_in: Int, var_: Int, sums: Int, blocked: Bool, onepass: Bool):
    """`_class_stats` (wo CLS_NONE: unweighted). `onepass`: the image's
    IDN_CLASS_ONEPASS bit, asked only for a blocked group given its mode."""
    var mean = mean_in
    if blocked:
        var nb = (n + CLS_XB - 1) // CLS_XB
        var ps = program.work(nb * K * d)
        var pc = program.work(nb * K * d)
        var cn = program.work(K * d)
        if var_ != CLS_NONE and mean == CLS_NONE:
            mean = program.work(K * d)
        if onepass:
            var part1: List[Int] = [xo, n, d, yo, K, ps, pc, nb, wo, CLS_NONE, CLS_NONE]
            program.stage(CLS_OP_CSB1_PART, nb * d, part1)
        else:
            var part: List[Int] = [xo, n, d, yo, K, ps, pc, nb, wo]
            program.stage(CLS_OP_CSB_PART, nb * K * d, part)
        var fold: List[Int] = [ps, pc, nb, K, d, cn, cnt, mean, sums, wo]
        program.stage(CLS_OP_CSB_FOLD, K * d, fold)
        if var_ != CLS_NONE:
            var ss: List[Int] = [xo, n, d, yo, K, mean, cn, ps, nb, wo]
            if onepass:
                program.stage(CLS_OP_CSB1_SS, nb * d, ss)
            else:
                program.stage(CLS_OP_CSB_SS, nb * K * d, ss)
            var vw: List[Int] = [ps, nb, K, d, cn, var_]
            program.stage(CLS_OP_CSB_VAR, K * d, vw)
        return
    if wo == CLS_NONE:
        var plain: List[Int] = [xo, n, d, yo, K, cnt, mean, var_, sums]
        program.stage(CLS_OP_CLASS_STATS, total, plain)
    else:
        var weighted: List[Int] = [xo, n, d, yo, K, cnt, mean, var_, sums, wo]
        program.stage(CLS_OP_CLASS_STATS_W, total, weighted)


def cls_codes(mut program: ClsProgram, n: Int) -> Int:
    """`_Prog.put_codes`: a buffer record of n int32 class codes -> the
    offset of their float values (i2f)."""
    var bits = cls_buffer(program, n)
    var dst = program.alloc(n)
    var words: List[Int] = [bits, dst]
    program.stage(CLS_OP_I2F, n, words)
    return dst


def cls_copy_block(mut program: ClsProgram, src: Int, rows: Int, cols: Int) -> Int:
    """`_copy_block`: a bit-for-bit copy (gather_cols over every column)."""
    var dst = program.alloc(rows * cols)
    var index = List[Float64](capacity=cols)
    for j in range(cols):  # driver-loop: over the feature indices (model structure)
        index.append(Float64(j))
    var io = program.put_list(index)
    var words: List[Int] = [src, rows, cols, io, cols, dst]
    program.stage(CLS_OP_GATHER_COLS, rows * cols, words)
    return dst


def cls_binary_difference(mut program: ClsProgram, src: Int, rows: Int, K: Int, d_cols: Int, out_buf: Int):
    """`_binary_difference`: the second minus the first column (or row)."""
    var pm: List[Float64] = [-1.0, 1.0]
    var w = program.put_list(pm)
    if rows == 1:
        var row_words: List[Int] = [w, 0, 1, src, d_cols, 1, out_buf, d_cols, 2, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, d_cols, row_words)
    else:
        var col_words: List[Int] = [src, K, 1, w, 1, 0, out_buf, 1, 2, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, rows, col_words)


@fieldwise_init
struct ClsGnbFit(ImplicitlyCopyable, Movable):
    """The offsets a GaussianNB fit program answers at."""
    var theta: Int
    var var_: Int
    var cnt: Int
    var prior: Int
    var eps: Int
    var cst: Int
    var raw: Int


def cls_gnb_fit_program(mut program: ClsProgram, n: Int, d: Int, K: Int, weighted: Bool, var_smoothing: Float64,
                        has_priors: Bool, priors: List[Float64], onepass: Bool) -> ClsGnbFit:
    """The GaussianNB fit program. Buffer records, in order: X (n * d
    float32), the class codes (n int32), then the sample weights
    (max(n, 1) float32) when `weighted`. `priors`: the checked `priors`
    parameter when `has_priors`. The statistics take the blocked order (the
    only order; lane dead-ops, 2026-12-02); `onepass`: the image's
    IDN_CLASS_ONEPASS bit."""
    var xo = cls_buffer(program, n * d)
    var yo = cls_codes(program, n)
    var vs = cls_scalar(program, var_smoothing)
    var eps = program.alloc(1)
    var cnt = program.alloc(K)
    var theta = program.alloc(K * d)
    var var_ = program.alloc(K * d)
    var prior = program.alloc(K)
    var cst = program.alloc(K)
    var wo = cls_buffer(program, max(n, 1)) if weighted else CLS_NONE
    # `_gnb_stats`: epsilon and the class counts, means and variances
    var st = program.alloc(6 * d)
    cls_col_stats(program, xo, n, d, st, True, True)
    var eps_words: List[Int] = [st + 2 * d, d, eps, vs]
    program.stage(CLS_OP_GNB_EPS, 1, eps_words)
    cls_class_stats(program, wo, K * d, xo, n, d, yo, K, cnt, theta, var_, CLS_NONE, True, onepass)
    var raw = cls_copy_block(program, var_, K, d)
    var given = CLS_NONE
    if has_priors:
        given = program.put_list(priors)
    elif wo != CLS_NONE:
        # class_count_ / class_count_.sum() over the weighted counts
        given = program.alloc(K)
        var scratch = program.alloc(d)
        var prep_words: List[Int] = [cnt, theta, K, d, n, given, scratch, 2, cnt]
        program.stage(CLS_OP_LDA_PREP, 1, prep_words)
    var params: List[Int] = [cnt, var_, K, d, n, eps, prior, cst, 1 if given != CLS_NONE else 0,
                             given if given != CLS_NONE else 0]
    program.stage(CLS_OP_GNB_PARAMS, K, params)
    return ClsGnbFit(theta, var_, cnt, prior, eps, cst, raw)


@fieldwise_init
struct ClsScore(ImplicitlyCopyable, Movable):
    """The offsets a scoring program answers at (CLS_NONE: not asked).
    `chk`: CategoricalNB's column statistics of X (its range refusals)."""
    var n: Int
    var d: Int
    var K: Int
    var jll: Int
    var lp: Int
    var pp: Int
    var am: Int
    var p64: Bool
    var chk: Int


def cls_jll_stages(mut program: ClsProgram, kind: Int, xo_in: Int, n: Int, d: Int, K: Int, out_buf: Int,
                   a_words: Int, b_words: Int, c_words: Int, has_threshold: Bool, threshold: Float64, cmax: Int,
                   relative: Bool):
    """The class's joint log likelihood stages over X at `xo_in`. The fitted
    blocks are buffer records created here, in this order (word counts
    `a_words`, `b_words`, `c_words`): GaussianNB theta_, var_, _const;
    MultinomialNB feature_log_prob_, class_log_prior_; BernoulliNB _w, _bias
    (after the binarize stage when `has_threshold`); ComplementNB
    feature_log_prob_, then class_log_prior_ only when K == 1; CategoricalNB
    _flp, class_log_prior_ (`cmax`: its category bound); LDA _coef, _inter;
    QDA means_, _rot, _logc. `relative` (the scores feed the softmax or the
    argmax, not the answer itself): GaussianNB leaves out the features whose
    theta and var are the same in every class (naive_bayes/nb.mojo
    `gnb_jll_unit`), from two col_stats stages over theta and var (d units
    of K rows each, once per call)."""
    var xo = xo_in
    if kind == CLS_KIND_GNB:
        var th = cls_buffer(program, a_words)
        var va = cls_buffer(program, b_words)
        var co = cls_buffer(program, c_words)
        var ts = CLS_NONE
        var vs = CLS_NONE
        if relative:
            ts = program.work(6 * d)
            vs = program.work(6 * d)
            cls_col_stats(program, th, K, d, ts, False, False)
            cls_col_stats(program, va, K, d, vs, False, False)
        var words: List[Int] = [xo, n, d, th, va, co, K, out_buf, ts, vs]
        program.stage(CLS_OP_GNB_JLL, n * K, words)
    elif kind == CLS_KIND_CAT:
        var fo = cls_buffer(program, a_words)
        var co = cls_buffer(program, b_words)
        var words: List[Int] = [xo, n, d, fo, K, cmax, co, out_buf]
        program.stage(CLS_OP_CAT_JLL, n * K, words)
    elif kind == CLS_KIND_QDA:
        var m = cls_buffer(program, a_words)
        var r = cls_buffer(program, b_words)
        var lc = cls_buffer(program, c_words)
        var words: List[Int] = [xo, n, d, m, r, lc, K, out_buf]
        program.stage(CLS_OP_QDA_DEC, n * K, words)
    else:
        # the linear kinds: one matmul with a bias row
        if kind == CLS_KIND_BNB and has_threshold:
            var thr = cls_scalar(program, threshold)
            var xb = program.work(n * d)
            var bin_words: List[Int] = [xo, n * d, thr, xb]
            program.stage(CLS_OP_BINARIZE, n * d, bin_words)
            xo = xb
        var w = cls_buffer(program, a_words)
        var b = CLS_NONE
        if kind != CLS_KIND_CNB or K == 1:
            b = cls_buffer(program, b_words)
        var words: List[Int] = [xo, d, 1, w, 1, d, out_buf, K, d, b, CLS_NONE]
        program.stage(CLS_OP_MATMUL, n * K, words)


def cls_tail_stages(mut program: ClsProgram, n: Int, d: Int, K: Int, jll: Int, want: Int, p64: Bool, pair: Bool,
                    chk: Int) -> ClsScore:
    """`_score_tail`'s stages: softmax and argmax over the scores at `jll`.
    `p64`: the float64 probabilities (asked with CLS_W_PROBA on an image
    that exports x_prep_proba64). `pair`: the second score minus the first,
    its n words at `am`."""
    var lp = program.alloc(n * K) if (want & CLS_W_LOG) != 0 else CLS_NONE
    var pp = program.alloc((2 if p64 else 1) * n * K) if (want & CLS_W_PROBA) != 0 else CLS_NONE
    var am = program.alloc(n) if (want & CLS_W_PREDICT) != 0 else CLS_NONE
    if p64:
        var q: List[Int] = [jll, n, K, pp]
        program.stage(CLS_OP_Q64_SOFTMAX, n, q)
        if lp != CLS_NONE:
            var log_words: List[Int] = [jll, n, K, lp, CLS_NONE]
            program.stage(CLS_OP_ROW_SOFTMAX, n, log_words)
    elif lp != CLS_NONE or pp != CLS_NONE:
        var soft: List[Int] = [jll, n, K, lp, pp]
        program.stage(CLS_OP_ROW_SOFTMAX, n, soft)
    if am != CLS_NONE:
        var arg: List[Int] = [jll, n, K, am]
        program.stage(CLS_OP_ROW_ARGMAX, n, arg)
    if pair:
        am = program.alloc(n)
        cls_binary_difference(program, jll, n, K, 1, am)
    return ClsScore(n, d, K, jll, lp, pp, am, p64, chk)


def cls_score_program(mut program: ClsProgram, kind: Int, xo_in: Int, n: Int, d: Int, K: Int, a_words: Int,
                      b_words: Int, c_words: Int, want: Int, p64: Bool, pair: Bool,
                      has_threshold: Bool, threshold: Float64, cmax: Int) -> ClsScore:
    """`_Classifier._scores`: X (a buffer record of n * d float32 created
    here when `xo_in` is CLS_NONE, else the offset the caller staged), the
    class's joint log likelihood (`cls_jll_stages`, whose records follow
    X), the tail. `want` 0: the scores themselves are the answer."""
    var xo = xo_in
    if xo == CLS_NONE:
        xo = cls_buffer(program, n * d)
    var chk = CLS_NONE
    if kind == CLS_KIND_CAT:
        chk = program.alloc(6 * d)
        # the range refusals' column statistics in the blocked order (the only order; lane dead-ops, 2026-12-02)
        cls_col_stats(program, xo, n, d, chk, False, True)
    # the joint log likelihood stays on the device unless it is the answer
    var jll = program.work(n * K) if want != 0 else program.alloc(n * K)
    cls_jll_stages(program, kind, xo, n, d, K, jll, a_words, b_words, c_words, has_threshold, threshold, cmax,
                   want != 0)
    return cls_tail_stages(program, n, d, K, jll, want, p64, pair, chk)


# ---------------------------------------------------------------- typed discrete naive Bayes fit
# Lane ma-pub-kernel round 6 (2026-11-21): the fit program of MultinomialNB,
# BernoulliNB and ComplementNB (`_DiscreteNB._fit_counts`, `_prior_stages`,
# the subclass's `_params`) was staged by the door over its Python-holding
# `ClsProg`, the parameters read from Python objects between the stages. It
# is typed here; the door reads the parameters once at UNPACK and builds
# through these, as a member does. Same allocations, same stage words, same
# order: no bit moves.
comptime CLS_OP_CLASS_LOG_PRIOR = 30
comptime CLS_OP_MNB_PARAMS = 31
comptime CLS_OP_BNB_PARAMS = 32
comptime CLS_OP_CNB_PARAMS = 33
comptime CLS_OP_LOG = 72
comptime CLS_OP_CSB1_NEG = 163

#: the class log prior of a discrete naive Bayes fit
comptime CLS_PRIOR_GIVEN = 0    # the checked `class_prior` list
comptime CLS_PRIOR_FIT = 1      # `fit_prior=True`: from the class counts
comptime CLS_PRIOR_UNIFORM = 2  # `fit_prior=False`


def cls_nb_counts(mut program: ClsProgram, wo: Int, xo: Int, n: Int, d: Int, yo: Int, K: Int, cnt: Int, sums: Int,
                  thr: Int, neg: Int):
    """`_nb_counts`: the discrete naive Bayes count pass, one unit per
    (block, column); `thr` the binarize threshold's offset and `neg` the
    per-column minimum row (CLS_NONE: not asked)."""
    var nb = (n + CLS_XB - 1) // CLS_XB
    var ps = program.work(nb * K * d)
    var pc = program.work(nb * K * d)
    var cn = program.work(K * d)
    var ng = program.work(nb * d) if neg != CLS_NONE else CLS_NONE
    var part: List[Int] = [xo, n, d, yo, K, ps, pc, nb, wo, thr, ng]
    program.stage(CLS_OP_CSB1_PART, nb * d, part)
    var fold: List[Int] = [ps, pc, nb, K, d, cn, cnt, CLS_NONE, sums, wo]
    program.stage(CLS_OP_CSB_FOLD, K * d, fold)
    if neg != CLS_NONE:
        var neg_words: List[Int] = [ng, nb, d, neg]
        program.stage(CLS_OP_CSB1_NEG, d, neg_words)


def cls_prior_stages(mut program: ClsProgram, prior: Int, priors: List[Float64], K: Int, cnt: Int, clp: Int):
    """`_DiscreteNB._prior_stages`: class_log_prior_ at `clp` (`priors`: the
    checked `class_prior` with CLS_PRIOR_GIVEN)."""
    if prior == CLS_PRIOR_GIVEN:
        var po = program.put_list(priors)
        var log_words: List[Int] = [po, clp]
        program.stage(CLS_OP_LOG, K, log_words)
    elif prior == CLS_PRIOR_FIT:
        var fit_words: List[Int] = [cnt, K, clp]
        program.stage(CLS_OP_CLASS_LOG_PRIOR, K, fit_words)
    else:
        var ones = program.put_list(List[Float64](length=K, fill=1.0))
        var uniform_words: List[Int] = [ones, K, clp]
        program.stage(CLS_OP_CLASS_LOG_PRIOR, K, uniform_words)


@fieldwise_init
struct ClsCounts(ImplicitlyCopyable, Movable):
    """The offsets of a discrete naive Bayes count program: the column
    statistics of X (`st`, six rows of d; row 3 the per-column minimum that
    MultinomialNB and ComplementNB refuse a negative word from),
    class_count_, feature_count_, class_log_prior_."""
    var n: Int
    var d: Int
    var K: Int
    var st: Int
    var cnt: Int
    var fc: Int
    var clp: Int


def cls_dnb_counts(mut program: ClsProgram, kind: Int, xo_in: Int, n: Int, d: Int, K: Int, weighted: Bool,
                   has_threshold: Bool, threshold: Float64, nb_onepass: Bool, prior: Int,
                   priors: List[Float64]) -> ClsCounts:
    """`_DiscreteNB._fit_counts`. Buffer records created here, in order: X
    (n * d float32; none when the caller staged X at `xo_in`), the sample
    weights (max(n, 1) float32) when `weighted`, the class codes (n int32).
    `has_threshold`: BernoulliNB's `binarize`. `nb_onepass`: the image's
    IDN_NB_ONEPASS bit (the statistics take the blocked order)."""
    var xo = xo_in
    if xo == CLS_NONE:
        xo = cls_buffer(program, n * d)
    var wo = cls_buffer(program, max(n, 1)) if weighted else CLS_NONE
    var needs_min = kind == CLS_KIND_MNB or kind == CLS_KIND_CNB
    if nb_onepass:
        # lane idn-int-prep: one unit per (block, column) counts every class,
        # binarizes (BernoulliNB) and flags a negative word
        var yo1 = cls_codes(program, n)
        var st1 = program.alloc(6 * d)
        var cnt1 = program.alloc(K)
        var fc1 = program.alloc(K * d)
        var clp1 = program.alloc(K)
        var thr = cls_scalar(program, threshold) if has_threshold else CLS_NONE
        cls_nb_counts(program, wo, xo, n, d, yo1, K, cnt1, fc1, thr, st1 + 3 * d if needs_min else CLS_NONE)
        cls_prior_stages(program, prior, priors, K, cnt1, clp1)
        return ClsCounts(n, d, K, st1, cnt1, fc1, clp1)
    if has_threshold:
        var thr = cls_scalar(program, threshold)
        var xb = program.work(n * d)
        var bin_words: List[Int] = [xo, n * d, thr, xb]
        program.stage(CLS_OP_BINARIZE, n * d, bin_words)
        xo = xb
    var yo = cls_codes(program, n)
    var st = program.alloc(6 * d)
    var cnt = program.alloc(K)
    var fc = program.alloc(K * d)
    var clp = program.alloc(K)
    cls_col_stats(program, xo, n, d, st, False, True)
    cls_class_stats(program, wo, K * d, xo, n, d, yo, K, cnt, CLS_NONE, CLS_NONE, fc, True, False)
    cls_prior_stages(program, prior, priors, K, cnt, clp)
    return ClsCounts(n, d, K, st, cnt, fc, clp)


@fieldwise_init
struct ClsDnbParams(ImplicitlyCopyable, Movable):
    """The offsets of a discrete naive Bayes parameter stage:
    feature_log_prob_ and, BernoulliNB only, `_w` and `_bias` (else
    CLS_NONE)."""
    var flp: Int
    var w: Int
    var bias: Int


def cls_dnb_params(mut program: ClsProgram, kind: Int, c: ClsCounts, alpha: Float64, norm: Bool) -> ClsDnbParams:
    """The subclass's `_params` stage over the counts `c` (`norm`:
    ComplementNB's)."""
    var K = c.K
    var d = c.d
    var a = cls_scalar(program, alpha)
    var flp = program.alloc(K * d)
    var w = CLS_NONE
    var bias = CLS_NONE
    if kind == CLS_KIND_MNB:
        var words: List[Int] = [c.fc, K, d, a, flp]
        program.stage(CLS_OP_MNB_PARAMS, K, words)
    elif kind == CLS_KIND_BNB:
        w = program.alloc(K * d)
        bias = program.alloc(K)
        var words: List[Int] = [c.fc, c.cnt, K, d, a, c.clp, flp, w, bias]
        program.stage(CLS_OP_BNB_PARAMS, K, words)
    else:
        var words: List[Int] = [c.fc, K, d, a, 1 if norm else 0, flp]
        program.stage(CLS_OP_CNB_PARAMS, K, words)
    return ClsDnbParams(flp, w, bias)


# ---------------------------------------------------------------- typed discriminant analysis
# Lane ma-pub-kernel round 7 (2026-11-21): the fit programs of
# LinearDiscriminantAnalysis (`_lda_fit`, `_lda_cov_solver`) and
# QuadraticDiscriminantAnalysis (`_qda_fit`), LDA's transform and its
# two-class decision were staged by the door over its Python-holding
# `ClsProg`, the image's mode words read from Python objects inside each
# statistics group (`cs`, `cls_stats`, `gram`, `qda_cov` of
# bindings/prep_classify_common_door.mojo). They are typed here: the door
# reads the parameters and the mode words once at UNPACK (`ClsDaMode`) and
# builds through these, as a member does (core/discriminant_member.mojo).
# Same allocations, same stage words, same order: no bit moves.
comptime CLS_OP_CENTER_ROWS = 17
comptime CLS_OP_EIGH = 18
comptime CLS_OP_LDA_W = 37
comptime CLS_OP_LDA_STAGE2 = 38
comptime CLS_OP_LDA_STAGE3 = 39
comptime CLS_OP_QDA_COV = 40
comptime CLS_OP_QDA_PREP = 41
#: x_prep op 108 (te_bucket's retired id, reused by lane audit-num): naive_bayes/da.mojo `qda_rotate_unit`
comptime CLS_OP_QDA_ROTATE = 108
comptime CLS_OP_DA_SHRINK = 81
comptime CLS_OP_DA_POOL = 82
comptime CLS_OP_SYM_FN = 83
comptime CLS_OP_DA_INTERCEPT = 84
comptime CLS_OP_EVR = 85
comptime CLS_OP_GB_PART = 236
comptime CLS_OP_GB_PART_ROW = 237
comptime CLS_OP_GB_FOLD = 238
comptime CLS_OP_QCB_PART = 239
comptime CLS_OP_QCB_FOLD = 240
# The words the blocked class statistics' partials may take (a function of
# the shape: past it the group is one class_stats stage).
comptime CLS_BLOCK_WORDS = 67108864
# The words a blocked Gram's partials may take.
comptime CLS_GRAM_WORDS = 67108864
# `x_prep_idn_fam2` bits: the blocked Gram, its row-tile partial.
comptime CLS_F2_GRAM = 16
comptime CLS_F2_GRAM_ROWTILE = 32

#: LDA solvers
comptime CLS_LDA_SVD = 0
comptime CLS_LDA_LSQR = 1
comptime CLS_LDA_EIGEN = 2


@fieldwise_init
struct ClsDaMode(ImplicitlyCopyable, Movable):
    """The image's mode words a discriminant program is laid out from, read
    once per operation. `stats_blocked`: the IDN_STATS_BLOCKED bit of
    `x_prep_idn_fam`; `class_onepass`: its IDN_CLASS_ONEPASS bit; `gram`:
    the `x_prep_idn_fam2` word (0 for an image without it)."""
    var stats_blocked: Bool
    var class_onepass: Bool
    var gram: Int


def cls_da_stats(mut program: ClsProgram, mode: ClsDaMode, xo: Int, n: Int, d: Int, yo: Int, K: Int, cnt: Int,
                 mean: Int, var_: Int, sums: Int, tail: Int):
    """`_cls`: the blocked class statistics while their partials fit, else
    one class_stats stage (`tail` -2: no trailing parameter; else the one
    trailing word QuadraticDiscriminantAnalysis passes)."""
    var nb = (n + CLS_XB - 1) // CLS_XB
    if mode.stats_blocked and nb * K * d <= CLS_BLOCK_WORDS:
        cls_class_stats(program, CLS_NONE, K * d, xo, n, d, yo, K, cnt, mean, var_, sums, True, mode.class_onepass)
    elif tail == -2:
        var plain: List[Int] = [xo, n, d, yo, K, cnt, mean, var_, sums]
        program.stage(CLS_OP_CLASS_STATS, K * d, plain)
    else:
        var tailed: List[Int] = [xo, n, d, yo, K, cnt, mean, var_, sums, tail]
        program.stage(CLS_OP_CLASS_STATS, K * d, tailed)


def cls_gram_rows(v: Int, n: Int, cells: Int) -> Int:
    """`_gram_rows`: the rows of one Gram block (0: no blocked Gram)."""
    if (v & CLS_F2_GRAM) == 0:
        return 0
    var rows = (v >> 16) if (v >> 16) != 0 else CLS_XB
    while ((n + rows - 1) // rows) * cells > CLS_GRAM_WORDS and rows < 4194304:  # driver-loop: the block length doubles (a function of the shape only)
        rows *= 2
    return rows if ((n + rows - 1) // rows) * cells <= CLS_GRAM_WORDS else 0


def cls_gram(mut program: ClsProgram, mode: ClsDaMode, z: Int, n: Int, d: Int, g: Int):
    """`_gram`: G = Z'Z."""
    var rows = cls_gram_rows(mode.gram, n, d * d)
    if rows == 0:
        var plain: List[Int] = [z, 1, d, z, d, 1, g, d, n, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, d * d, plain)
        return
    var nb = (n + rows - 1) // rows
    var part = program.work(nb * d * d)
    var part_words: List[Int] = [z, n, d, part, nb, rows]
    if (mode.gram & CLS_F2_GRAM_ROWTILE) != 0:
        program.stage(CLS_OP_GB_PART_ROW, nb * d, part_words)
    else:
        program.stage(CLS_OP_GB_PART, nb * d * d, part_words)
    var fold: List[Int] = [part, nb, d, g]
    program.stage(CLS_OP_GB_FOLD, d * d, fold)


def cls_qda_cov(mut program: ClsProgram, mode: ClsDaMode, xo: Int, n: Int, d: Int, yo: Int, K: Int, mean: Int,
                cnt: Int, cov: Int):
    """`_qda_cov`: the K class covariances (divisor the class count)."""
    var rows = cls_gram_rows(mode.gram, n, K * d * d)
    if rows == 0:
        var plain: List[Int] = [xo, n, d, yo, mean, cnt, cov]
        program.stage(CLS_OP_QDA_COV, K * d * d, plain)
        return
    var nb = (n + rows - 1) // rows
    var part = program.work(nb * K * d * d)
    var part_words: List[Int] = [xo, n, d, yo, K, mean, part, nb, rows]
    program.stage(CLS_OP_QCB_PART, nb * d * d, part_words)
    var fold: List[Int] = [part, nb, K, d, cnt, cov]
    program.stage(CLS_OP_QCB_FOLD, K * d * d, fold)


def cls_da_cov(mut program: ClsProgram, mode: ClsDaMode, xo: Int, n: Int, d: Int, yo: Int, K: Int, mean: Int,
               var_: Int, cnt: Int, has_shrinkage: Bool, shrinkage: Float64) -> Int:
    """`_lda_cov_blocks`: the K class covariances, shrunk when asked
    (`shrinkage` -1.0: 'auto')."""
    var cov = program.alloc(K * d * d)
    cls_qda_cov(program, mode, xo, n, d, yo, K, mean, cnt, cov)
    if has_shrinkage:
        var so = cls_scalar(program, shrinkage)
        var scratch = program.alloc(K)
        var words: List[Int] = [xo, n, d, yo, mean, var_, cnt, cov, so, scratch]
        program.stage(CLS_OP_DA_SHRINK, K, words)
    return cov


def _cls_lda_prep(mut program: ClsProgram, priors_given: List[Float64], cnt: Int, mean: Int, K: Int, d: Int, n: Int,
                  priors: Int, xbar: Int):
    # `_lda_priors` and the lda_prep stage: the user priors are renormalized
    # by the stage (flag 2) when their binary64 left-to-right sum is off one.
    var flag = 0
    var given = 0
    if len(priors_given) != 0:
        var total = 0.0
        for i in range(len(priors_given)):  # driver-loop: over the user prior list (class-count sized)
            total += priors_given[i]
        flag = 2 if abs(total - 1.0) > 1e-5 else 1
        given = program.put_list(priors_given)
    var words: List[Int] = [cnt, mean, K, d, n, priors, xbar, flag, given]
    program.stage(CLS_OP_LDA_PREP, 1, words)


@fieldwise_init
struct ClsLdaFit(ImplicitlyCopyable, Movable):
    """The offsets an LDA fit program answers at (CLS_NONE: not produced by
    this solver). `scal`: the (d, d) scalings; `evr`: d words of explained
    variance ratio; `sw`: the (d, d) covariance; `cd`, `ci`: the two-class
    coefficient difference (d words) and intercept difference (staged only
    with two classes); `meta`: [tol, rank1, rank2] (svd); `e`: the
    within-class covariance eigenvalues (the covariance solvers)."""
    var cnt: Int
    var mean: Int
    var priors: Int
    var xbar: Int
    var coef: Int
    var inter: Int
    var cd: Int
    var ci: Int
    var scal: Int
    var evr: Int
    var sw: Int
    var meta: Int
    var e: Int


def _cls_lda_binary(mut program: ClsProgram, coef: Int, inter: Int, K: Int, d: Int, mut cd: Int, mut ci: Int):
    # `_lda_binary`: with two classes the second minus the first row of the
    # coefficients and of the intercepts.
    cd = program.alloc(d)
    ci = program.alloc(1)
    if K == 2:
        cls_binary_difference(program, coef, 1, K, d, cd)
        var pm: List[Float64] = [-1.0, 1.0]
        var w = program.put_list(pm)
        var words: List[Int] = [w, 0, 1, inter, 1, 0, ci, 1, 2, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, 1, words)


#: the eigh stage's q[5] word: the round-robin with the pair-relative convergence test (x_prep/device.mojo
#: EIGH_RR_RELATIVE, x_decomp/rr.mojo `rr_row_off_rel`); 0 (the Frobenius test) and 1 (cyclic) are the others
comptime CLS_EIGH_RR_RELATIVE = 2


def cls_svd_refine(mut program: ClsProgram, mode: ClsDaMode, a: Int, rows: Int, d: Int, v: Int, pbuf: Int,
                   e_out: Int, v_out: Int):
    """The singular values and right vectors of A (rows x d) from its float32
    Gram's eigenvectors V (d x d, columns): P = A V into `pbuf` (rows * d
    words), H = P'P, eigh(H) = (E, W), and V W into `v_out`; `e_out` holds E
    = S^2, descending.

    Why (lane numfix, 2026-12-05; the accuracy argument and the eigh's test,
    lane audit-num): the float32 Gram G = A'A carries an absolute error of
    about c eps32 ||A||^2 in every entry (c the summation's growth), so its
    eigenvalues are off by that much and sqrt(e) resolves nothing below
    about sqrt(c eps32) S_max (3e-4 S_max at c = 1), above scikit-learn's
    `tol` 1e-4 (oracle_classify svd_rank_deficient kept the null direction
    of x4 = x0 + x1). G's eigenvectors are still good directions: each
    leans on the others by about c eps32 S_max^2 / (gap), so P's columns are
    nearly orthogonal and P = A V is formed with an absolute error of about
    eps32 sqrt(d) ||A||_F (each entry a d-term float32 sum), the backward
    error an SVD of A in float32 itself has. The Gram of P is exact RELATIVE
    to its columns' norms (|dH_ij| <= c eps32 ||p_i|| ||p_j||), so a
    singular value of A comes out of H with an absolute error of about
    eps32 sqrt(d) ||A||_F (at most eps32 d S_max, 1.2e-5 S_max at d = 100,
    typically far less as the roundings do not add up): the accuracy of a
    float32 SVD of A. The rank by tol is then wrong only for a singular
    value within that distance of tol, and an exact null direction reads
    about that much, far below tol, for any data (nothing here knows the
    fixture). That holds only if the eigensolver keeps
    H's relative accuracy: the cyclic eigh_unit (d < 24) skips a rotation
    only below eps32 / 128 of its pair's diagonals, but the round-robin
    (IDENTICAL d >= 24, FAST every size) stops on ||off||_F <= 1e-7 ||H||_F,
    which can leave a coupling of 1e-7 S_max^2 between two diagonals of 1e-8
    S_max^2 (two singular values near 1e-4 S_max that G mixed) and move them
    by more than themselves. So this eigh asks for the pair-relative test
    (q[5] = CLS_EIGH_RR_RELATIVE, Demmel and Veselic's criterion, 1e-5).

    Designs weighed (lane audit-num): TSQR of A is one pass and backward
    stable but x_decomp's caps at 512 columns, needs rows >= columns and runs
    in another image (x_decomp/tsqr_core.mojo:69, 204); a Gram accumulated in
    double-word float32 in the same single pass is exact enough, but every
    multiply-add becomes an error-free product and sum (about 6x the flops of
    the pass where FMA may be used, 15x where it may not) and the eigensolver
    would have to run in double-word too, on every column; one-sided Jacobi
    needs a factor first (one of the two above) or a pass over A per sweep.
    This refinement uses the program's own stages (matmul, Gram, eigh) on
    every column with the same words.

    Cost: two passes over A (the product, the Gram), 2 rows d^2
    multiply-adds, one d x d eigh of a nearly diagonal matrix (a few sweeps)
    and one d^3 product; once per fit."""
    var prod: List[Int] = [a, d, 1, v, d, 1, pbuf, d, d, CLS_NONE, CLS_NONE]
    program.stage(CLS_OP_MATMUL, rows * d, prod)
    var h = program.alloc(d * d)
    cls_gram(program, mode, pbuf, rows, d, h)
    var w = program.alloc(d * d)
    var eig: List[Int] = [h, d, 0, e_out, w, CLS_EIGH_RR_RELATIVE]
    program.stage(CLS_OP_EIGH, 1, eig)
    var rot: List[Int] = [v, d, 1, w, d, 1, v_out, d, d, CLS_NONE, CLS_NONE]
    program.stage(CLS_OP_MATMUL, d * d, rot)


def cls_lda_svd_program(mut program: ClsProgram, mode: ClsDaMode, n: Int, d: Int, K: Int, tol: Float64,
                        priors_given: List[Float64], store_covariance: Bool) -> ClsLdaFit:
    """LinearDiscriminantAnalysis.fit, solver 'svd'. Buffer records, in
    order: X (n * d float32), the class codes (n int32). `priors_given`:
    the checked `priors` parameter (empty: None). scikit-learn 1.9's
    `_solve_svd` step by step: the within-class scaled data Z (Z2 here), its
    SVD (the Gram's eigenpairs refined on Z, `cls_svd_refine`), the rank by
    `tol`, the scaled class means, their SVD (refined the same way), the
    rank by `tol * S[0]`."""
    var xo = cls_buffer(program, n * d)
    var yo = cls_codes(program, n)
    var cnt = program.alloc(K)
    var mean = program.alloc(K * d)
    var priors = program.alloc(K)
    var xbar = program.alloc(d)
    var std = program.alloc(d)
    var w = program.alloc(d)
    var z2 = program.work(n * d)
    var g = program.alloc(d * d)
    var e1 = program.alloc(d)
    var v1 = program.alloc(d * d)
    # lda_stage2 writes the ranks into it
    var meta_words: List[Float64] = [tol, 0.0, 0.0]
    var meta = program.put_list(meta_words, True)
    var scal1 = program.alloc(d * d)
    var g2 = program.alloc(d * d)
    var ms = program.alloc(K * d)
    var e2 = program.alloc(d)
    var v2 = program.alloc(d * d)
    var scal = program.alloc(d * d)
    var coef = program.alloc(K * d)
    var inter = program.alloc(K)
    var evr = program.alloc(d)
    var tmp = program.alloc(K * d)
    cls_da_stats(program, mode, xo, n, d, yo, K, cnt, mean, CLS_NONE, CLS_NONE, -2)
    _cls_lda_prep(program, priors_given, cnt, mean, K, d, n, priors, xbar)
    var z = program.work(n * d)
    var stz = program.alloc(6 * d)
    var center: List[Int] = [xo, n, d, mean, yo, CLS_NONE, z]
    program.stage(CLS_OP_CENTER_ROWS, n * d, center)
    cls_col_stats(program, z, n, d, stz, True, mode.stats_blocked)
    var w_words: List[Int] = [stz + 2 * d, d, n, K, std, w]
    program.stage(CLS_OP_LDA_W, d, w_words)
    var scaled: List[Int] = [xo, n, d, mean, yo, w, z2]
    program.stage(CLS_OP_CENTER_ROWS, n * d, scaled)
    cls_gram(program, mode, z2, n, d, g)
    var eigh1: List[Int] = [g, d, 0, e1, v1]
    program.stage(CLS_OP_EIGH, 1, eigh1)
    # S and V of Z2 itself: P = Z2 V1 goes into `z` (n * d work words; its
    # last reader, the column statistics above, is done)
    var e1r = program.alloc(d)
    var v1r = program.alloc(d * d)
    cls_svd_refine(program, mode, z2, n, d, v1, z, e1r, v1r)
    var stage2: List[Int] = [e1r, v1r, std, mean, xbar, priors, K, d, n, meta, scal1, g2, ms]
    program.stage(CLS_OP_LDA_STAGE2, 1, stage2)
    var eigh2: List[Int] = [g2, d, 0, e2, v2]
    program.stage(CLS_OP_EIGH, 1, eigh2)
    # the second SVD (of the K x d scaled class means MS), refined the same way
    var p2 = program.alloc(K * d)
    var e2r = program.alloc(d)
    var v2r = program.alloc(d * d)
    cls_svd_refine(program, mode, ms, K, d, v2, p2, e2r, v2r)
    var stage3: List[Int] = [e2r, v2r, scal1, mean, xbar, priors, K, d, meta, scal, coef, inter, evr, tmp]
    program.stage(CLS_OP_LDA_STAGE3, 1, stage3)
    var cd = CLS_NONE
    var ci = CLS_NONE
    _cls_lda_binary(program, coef, inter, K, d, cd, ci)
    var sw = CLS_NONE
    if store_covariance:
        var cov = cls_da_cov(program, mode, xo, n, d, yo, K, mean, CLS_NONE, cnt, False, 0.0)
        sw = program.alloc(d * d)
        var pool: List[Int] = [cov, K, d, priors, sw, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_DA_POOL, d * d, pool)
    return ClsLdaFit(cnt, mean, priors, xbar, coef, inter, cd, ci, scal, evr, sw, meta, CLS_NONE)


def cls_lda_cov_program(mut program: ClsProgram, mode: ClsDaMode, n: Int, d: Int, K: Int, eigen: Bool,
                        has_shrinkage: Bool, shrinkage: Float64, priors_given: List[Float64]) -> ClsLdaFit:
    """LinearDiscriminantAnalysis.fit, solver 'lsqr' or 'eigen'
    (`_fit_cov_solver`). Buffer records, in order: X (n * d float32), the
    class codes (n int32) and, with `eigen`, n zero float32 words (the
    one-class code vector of the total covariance)."""
    var xo = cls_buffer(program, n * d)
    var yo = cls_codes(program, n)
    var cnt = program.alloc(K)
    var mean = program.alloc(K * d)
    var priors = program.alloc(K)
    var xbar = program.alloc(d)
    var var_ = program.alloc(K * d) if has_shrinkage else CLS_NONE
    cls_da_stats(program, mode, xo, n, d, yo, K, cnt, mean, var_, CLS_NONE, -2)
    _cls_lda_prep(program, priors_given, cnt, mean, K, d, n, priors, xbar)
    var tot = CLS_NONE
    if eigen:
        var y0 = cls_buffer(program, n)
        var c1 = program.alloc(1)
        var m1 = program.alloc(d)
        var v1 = program.alloc(d) if has_shrinkage else CLS_NONE
        cls_da_stats(program, mode, xo, n, d, y0, 1, c1, m1, v1, CLS_NONE, -2)
        tot = cls_da_cov(program, mode, xo, n, d, y0, 1, m1, v1, c1, has_shrinkage, shrinkage)
    var cov = cls_da_cov(program, mode, xo, n, d, yo, K, mean, var_, cnt, has_shrinkage, shrinkage)
    var sw = program.alloc(d * d)
    var pool: List[Int] = [cov, K, d, priors, sw, CLS_NONE, CLS_NONE]
    program.stage(CLS_OP_DA_POOL, d * d, pool)
    var sb = CLS_NONE
    if eigen:
        sb = program.alloc(d * d)
        var one = cls_scalar(program, 1.0)
        var scratch = program.alloc(d * d)
        var between: List[Int] = [sw, 1, d, one, scratch, tot, sb]
        program.stage(CLS_OP_DA_POOL, d * d, between)
    var swc = program.alloc(d * d)
    var one2 = cls_scalar(program, 1.0)
    var copy_words: List[Int] = [sw, 1, d, one2, swc, CLS_NONE, CLS_NONE]
    program.stage(CLS_OP_DA_POOL, d * d, copy_words)
    var e = program.alloc(d)
    var v = program.alloc(d * d)
    var eigh: List[Int] = [swc, d, 0, e, v]
    program.stage(CLS_OP_EIGH, 1, eigh)
    var coef = program.alloc(K * d)
    var inter = program.alloc(K)
    var ev = CLS_NONE
    var evr = CLS_NONE
    if not eigen:
        var P = program.alloc(d * d)
        var inverse: List[Int] = [e, v, d, 0, P]
        program.stage(CLS_OP_SYM_FN, d * d, inverse)
        var solve: List[Int] = [mean, d, 1, P, 1, d, coef, d, d, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, K * d, solve)
    else:
        var W = program.alloc(d * d)
        var T = program.alloc(d * d)
        var C = program.alloc(d * d)
        var whiten: List[Int] = [e, v, d, 1, W]
        program.stage(CLS_OP_SYM_FN, d * d, whiten)
        var m1w: List[Int] = [W, d, 1, sb, d, 1, T, d, d, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, d * d, m1w)
        var m2w: List[Int] = [T, d, 1, W, d, 1, C, d, d, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, d * d, m2w)
        var e2 = program.alloc(d)
        var y2 = program.alloc(d * d)
        ev = program.alloc(d * d)
        evr = program.alloc(d)
        var eigh2: List[Int] = [C, d, 0, e2, y2]
        program.stage(CLS_OP_EIGH, 1, eigh2)
        var m3w: List[Int] = [W, d, 1, y2, d, 1, ev, d, d, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, d * d, m3w)
        var evr_words: List[Int] = [e2, d, evr]
        program.stage(CLS_OP_EVR, 1, evr_words)
        var t1 = program.alloc(K * d)
        var m4w: List[Int] = [mean, d, 1, ev, d, 1, t1, d, d, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, K * d, m4w)
        var m5w: List[Int] = [t1, d, 1, ev, 1, d, coef, d, d, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_MATMUL, K * d, m5w)
    var icpt: List[Int] = [mean, coef, priors, d, inter]
    program.stage(CLS_OP_DA_INTERCEPT, K, icpt)
    var cd = CLS_NONE
    var ci = CLS_NONE
    _cls_lda_binary(program, coef, inter, K, d, cd, ci)
    return ClsLdaFit(cnt, mean, priors, xbar, coef, inter, cd, ci, ev, evr, sw, CLS_NONE, e)


def cls_lda_transform_program(mut program: ClsProgram, n: Int, d: Int, mc: Int, eigen: Bool) -> Int:
    """LinearDiscriminantAnalysis.transform -> the offset of its n x mc
    answer. Buffer records, in order: X (n * d float32), xbar_ (d), the
    (d, d) scalings."""
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C04_LDA (opt-in arm, EXP:1532 DROPPED-serial) deleted 2026-11-15 by
    # lane/expdel2-02-base; its leftover `centered` argument and CLS_OP_CENTERED_MATMUL stage (op 178, whose kernel
    # went with the arm: x_prep/units.mojo) removed 2026-12-06 by lane fam2-b (1c5a987ff2); recoverable at 1c5a987ff2^.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CLASSICAL_C04_LDA.expdel2-02-base.patch
    var xo = cls_buffer(program, n * d)
    var xb = cls_buffer(program, d)
    var sc = cls_buffer(program, d * d)
    var dst = program.alloc(n * max(mc, 1))
    var cen = xo
    if not eigen:
        cen = program.alloc(n * d)
        var center: List[Int] = [xo, n, d, xb, CLS_NONE, CLS_NONE, cen]
        program.stage(CLS_OP_CENTER_ROWS, n * d, center)
    var project: List[Int] = [cen, d, 1, sc, d, 1, dst, mc, d, CLS_NONE, CLS_NONE]
    program.stage(CLS_OP_MATMUL, n * mc, project)
    return dst


def cls_lda_pair_program(mut program: ClsProgram, n: Int, d: Int) -> Int:
    """LinearDiscriminantAnalysis' two-class decision function -> the
    offset of its n words. Buffer records, in order: X (n * d float32),
    coef_ (d), intercept_ (1)."""
    var xo = cls_buffer(program, n * d)
    var coef = cls_buffer(program, d)
    var inter = cls_buffer(program, 1)
    var dst = program.alloc(n)
    var words: List[Int] = [xo, d, 1, coef, 1, 0, dst, 1, d, inter, CLS_NONE]
    program.stage(CLS_OP_MATMUL, n, words)
    return dst


@fieldwise_init
struct ClsQdaFit(ImplicitlyCopyable, Movable):
    """The offsets a QDA fit program answers at. `evec`: K (d, d)
    rotations; `s2`: K x d scalings; `rot`: the K (d, d) scoring rotations;
    `keep`: the K (d, d) covariances (CLS_NONE unless stored)."""
    var cnt: Int
    var mean: Int
    var priors: Int
    var evec: Int
    var s2: Int
    var rot: Int
    var logc: Int
    var keep: Int


def cls_qda_fit_program(mut program: ClsProgram, mode: ClsDaMode, n: Int, d: Int, K: Int, eigen: Bool,
                        reg_param: Float64, has_shrinkage: Bool, shrinkage: Float64, priors_given: List[Float64],
                        store_covariance: Bool) -> ClsQdaFit:
    """QuadraticDiscriminantAnalysis.fit. Buffer records, in order: X
    (n * d float32), the class codes (n int32). `reg_param` is read by
    solver 'svd' only; `priors_given`: the checked `priors` (empty: None)."""
    var xo = cls_buffer(program, n * d)
    var yo = cls_codes(program, n)
    var cnt = program.alloc(K)
    var mean = program.alloc(K * d)
    var priors = program.alloc(K)
    var xbar = program.alloc(d)
    var cov = program.alloc(K * d * d)
    var ev = program.alloc(K * d)
    var evec = program.alloc(K * d * d)
    var reg = cls_scalar(program, 0.0 if eigen else reg_param)
    var rot = program.alloc(K * d * d)
    var logc = program.alloc(K)
    var s2 = program.alloc(K * d)
    var var_ = program.alloc(K * d) if has_shrinkage else CLS_NONE
    # the trailing 1: FAST keeps row-order class sums here
    cls_da_stats(program, mode, xo, n, d, yo, K, cnt, mean, var_, CLS_NONE, 1)
    var gflag = 0
    var gofs = 0
    if len(priors_given) != 0:
        gflag = 1
        gofs = program.put_list(priors_given)
    var prep: List[Int] = [cnt, mean, K, d, n, priors, xbar, gflag, gofs]
    program.stage(CLS_OP_LDA_PREP, 1, prep)
    cls_qda_cov(program, mode, xo, n, d, yo, K, mean, cnt, cov)
    if has_shrinkage:
        var so = cls_scalar(program, shrinkage)
        var scratch = program.alloc(K)
        var shrink: List[Int] = [xo, n, d, yo, mean, var_, cnt, cov, so, scratch]
        program.stage(CLS_OP_DA_SHRINK, K, shrink)
    var keep = CLS_NONE
    if store_covariance and eigen:
        keep = program.alloc(K * d * d)
        var one = cls_scalar(program, 1.0)
        for k in range(K):  # driver-loop: stages one pooled covariance copy per class (class count)
            var copy_words: List[Int] = [cov + k * d * d, 1, d, one, keep + k * d * d, CLS_NONE, CLS_NONE]
            program.stage(CLS_OP_DA_POOL, d * d, copy_words)
    var eigh: List[Int] = [cov, d, d * d, ev, evec]
    program.stage(CLS_OP_EIGH, K, eigh)
    if not eigen:
        # solver 'svd' (scikit-learn: the SVD of each class's centred rows, S^2 / count against `tol`, an ABSOLUTE
        # threshold on a variance): the float32 covariance's eigenvalues are off by about eps32 max(S^2), past tol
        # once the data's variance passes about 1e3, so a singular class was kept. Refined on the rows as
        # `cls_svd_refine` refines LDA's (lane audit-num, 2026-12-05): P = (x - mean of its class) V of its class
        # (`qda_rotate_unit`, op 108), H_k = the class covariance of P (the same stage and divisor as `cov`), whose
        # eigenvalues keep each variance to about eps32 of its own size, eigh(H_k) with the pair-relative test, then
        # V_k W_k. Two more passes over the rows (n d^2 each) and K small eighs, once per fit. 'eigen' takes the
        # covariance's eigh as the reference's `_solve_eigen` does.
        var z = program.work(n * d)
        var center: List[Int] = [xo, n, d, mean, yo, CLS_NONE, z]
        program.stage(CLS_OP_CENTER_ROWS, n * d, center)
        var rows = program.work(n * d)
        var rotate: List[Int] = [z, n, d, yo, evec, rows]
        program.stage(CLS_OP_QDA_ROTATE, n * d, rotate)
        var zeros = program.put_list(List[Float64](length=K * d, fill=0.0))
        var h = program.alloc(K * d * d)
        cls_qda_cov(program, mode, rows, n, d, yo, K, zeros, cnt, h)
        var ev2 = program.alloc(K * d)
        var w2 = program.alloc(K * d * d)
        var eigh2: List[Int] = [h, d, d * d, ev2, w2, CLS_EIGH_RR_RELATIVE]
        program.stage(CLS_OP_EIGH, K, eigh2)
        var evec2 = program.alloc(K * d * d)
        for k in range(K):  # driver-loop: one rotation V_k W_k per class (class count)
            var turn: List[Int] = [evec + k * d * d, d, 1, w2 + k * d * d, d, 1, evec2 + k * d * d, d, d, CLS_NONE,
                                   CLS_NONE]
            program.stage(CLS_OP_MATMUL, d * d, turn)
        ev = ev2
        evec = evec2
    var qprep: List[Int] = [ev, evec, K, d, reg, cnt, n, rot, logc, s2, gflag, gofs]
    program.stage(CLS_OP_QDA_PREP, K, qprep)
    if store_covariance and not eigen:
        keep = program.alloc(K * d * d)
        var sym: List[Int] = [s2, evec, d, 2, keep]
        program.stage(CLS_OP_SYM_FN, K * d * d, sym)
    return ClsQdaFit(cnt, mean, priors, evec, s2, rot, logc, keep)


# ---------------------------------------------------------------- typed naive Bayes partial_fit and CategoricalNB fit
# Lane bm-rest-nb (2026-11-23): the partial_fit programs of GaussianNB and the
# discrete kinds (`_gnb_partial_fit`, `_dnb_partial_fit`), their device-coded
# labels (`_stage_partial_codes`) and CategoricalNB's two fit programs
# (`_cat_fit_programs`) were staged by the door over its Python-holding
# `ClsProg`, the parameters and the fitted state read from Python objects
# between the stages. They are typed here: the door reads every parameter and
# the previous fitted state's word counts once at UNPACK, builds through these
# and hands the owners over in record order. Same allocations, same stage
# words, same order: no bit moves.
comptime CLS_OP_LOOKUP = 7
comptime CLS_OP_COUNT_NEG = 8
comptime CLS_OP_ADD_ARRAYS = 90
comptime CLS_OP_GNB_MERGE = 91
comptime CLS_OP_CAT_FLP = 93
comptime CLS_OP_LAB_LOAD = 119
comptime CLS_OP_CAT_HPART = 133
comptime CLS_OP_CAT_HFOLD = 134
comptime CLS_OP_COLBLOCK = 141
comptime CLS_OP_F2_CLAMP0 = 235
# CategoricalNB's block histograms hold at most this many words (_CAT_HIST_WORDS).
comptime CLS_CAT_HIST_WORDS = 67108864
# The largest histogram block CategoricalNB doubles to.
comptime CLS_CAT_MAX_ROWS = 4194304


@fieldwise_init
struct ClsLabels(ImplicitlyCopyable, Movable):
    """`_partial_codes`' answer as words (UNPACK). `dev`: the raw label words
    (`label_words` int32 words of lab_load kind `label_kind`) looked up among
    the `K` exact ascending float32 class words on the device; else the
    walk's `code_words` int32 class codes. `n`: the batch's rows."""
    var dev: Bool
    var n: Int
    var code_words: Int
    var label_words: Int
    var label_kind: Int
    var K: Int


@fieldwise_init
struct ClsCoded(ImplicitlyCopyable, Movable):
    """The float class codes' offset and the unknown label count's offset
    (CLS_NONE for the walk's codes)."""
    var yo: Int
    var neg: Int


def cls_partial_codes(mut program: ClsProgram, labels: ClsLabels) -> ClsCoded:
    """`_stage_partial_codes`. Buffer records, in order: the walk's codes;
    or the raw label words, then the class words."""
    if not labels.dev:
        return ClsCoded(cls_codes(program, labels.code_words), CLS_NONE)
    var n = labels.n
    var x = program.work(n)
    var w = cls_buffer(program, labels.label_words)
    var load: List[Int] = [w, labels.label_kind, x]
    program.stage(CLS_OP_LAB_LOAD, n, load)
    var c = program.work(n)
    var neg = program.alloc(1)
    var yo = program.alloc(n)
    var co = cls_buffer(program, labels.K)
    var ko = cls_scalar(program, Float64(labels.K))
    var look: List[Int] = [x, n, 1, co, labels.K, ko, c]
    program.stage(CLS_OP_LOOKUP, n, look)
    var count: List[Int] = [c, n, 1, neg]
    program.stage(CLS_OP_COUNT_NEG, 1, count)
    var clamp: List[Int] = [c, yo]
    program.stage(CLS_OP_F2_CLAMP0, n, clamp)
    return ClsCoded(yo, neg)


@fieldwise_init
struct ClsGnbPartial(ImplicitlyCopyable, Movable):
    """The offsets a GaussianNB partial_fit program answers at, and the
    unknown label count's offset (CLS_NONE: the walk's codes)."""
    var fit: ClsGnbFit
    var neg: Int


def cls_gnb_partial_program(mut program: ClsProgram, n: Int, d: Int, K: Int, labels: ClsLabels,
                            var_smoothing: Float64, weighted: Bool, prev: List[Int], has_priors: Bool,
                            priors: List[Float64], onepass: Bool) -> ClsGnbPartial:
    """GaussianNB.partial_fit: the batch's statistics merged into the
    previous ones. Buffer records, in order: X (n * d float32), the labels
    (`cls_partial_codes`), the sample weights (max(n, 1) float32) when
    `weighted`, then the previous class_count_, theta_ and `_raw_var` (their
    word counts in `prev`; empty `prev`: the first call, which merges into
    zeros). `priors`: the checked `priors` when `has_priors`. `onepass`: the
    image's IDN_CLASS_ONEPASS bit (the statistics take the blocked order)."""
    var xo = cls_buffer(program, n * d)
    var coded = cls_partial_codes(program, labels)
    var vs = cls_scalar(program, var_smoothing)
    var eps = program.alloc(1)
    var bc = program.alloc(K)
    var bm = program.alloc(K * d)
    var bv = program.alloc(K * d)
    var wo = cls_buffer(program, max(n, 1)) if weighted else CLS_NONE
    # `_gnb_stats`: epsilon and the batch's class counts, means and variances
    var st = program.alloc(6 * d)
    cls_col_stats(program, xo, n, d, st, True, True)
    var eps_words: List[Int] = [st + 2 * d, d, eps, vs]
    program.stage(CLS_OP_GNB_EPS, 1, eps_words)
    cls_class_stats(program, wo, K * d, xo, n, d, coded.yo, K, bc, bm, bv, CLS_NONE, True, onepass)
    var oc = CLS_NONE
    var om = CLS_NONE
    var ov = CLS_NONE
    if len(prev) == 0:
        # the first call merges into zeros
        oc = program.put_list(List[Float64](length=K, fill=0.0))
        om = program.put_list(List[Float64](length=K * d, fill=0.0))
        ov = program.put_list(List[Float64](length=K * d, fill=0.0))
    else:
        oc = cls_buffer(program, prev[0])
        om = cls_buffer(program, prev[1])
        ov = cls_buffer(program, prev[2])
    var cnt = program.alloc(K)
    var theta = program.alloc(K * d)
    var raw = program.alloc(K * d)
    var merge: List[Int] = [oc, om, ov, bc, bm, bv, K, d, cnt, theta, raw]
    program.stage(CLS_OP_GNB_MERGE, K * d, merge)
    var var_ = cls_copy_block(program, raw, K, d)
    var given = CLS_NONE
    if has_priors:
        given = program.put_list(priors)
    else:
        given = program.alloc(K)
        var scratch = program.alloc(d)
        var prep_words: List[Int] = [cnt, theta, K, d, n, given, scratch, 2, cnt]
        program.stage(CLS_OP_LDA_PREP, 1, prep_words)
    var prior = program.alloc(K)
    var cst = program.alloc(K)
    var params: List[Int] = [cnt, var_, K, d, 1, eps, prior, cst, 1, given]
    program.stage(CLS_OP_GNB_PARAMS, K, params)
    return ClsGnbPartial(ClsGnbFit(theta, var_, cnt, prior, eps, cst, raw), coded.neg)


@fieldwise_init
struct ClsDnbPartial(ImplicitlyCopyable, Movable):
    """The counts of a discrete naive Bayes partial_fit program (the input
    of `cls_dnb_params`) and the unknown label count's offset."""
    var counts: ClsCounts
    var neg: Int


def cls_dnb_partial_program(mut program: ClsProgram, kind: Int, n: Int, d: Int, K: Int, labels: ClsLabels,
                            weighted: Bool, has_threshold: Bool, threshold: Float64, nb_onepass: Bool,
                            prev: List[Int], prior: Int, priors: List[Float64]) -> ClsDnbPartial:
    """`_DiscreteNB.partial_fit`'s counts: the batch's counts added to the
    previous ones and the class log prior. Buffer records, in order: X
    (n * d float32), the sample weights (max(n, 1) float32) when `weighted`,
    the labels (`cls_partial_codes`), then the previous class_count_ and
    feature_count_ (their word counts in `prev`; empty: the first call).
    `has_threshold`: BernoulliNB's `binarize`; `nb_onepass`: the image's
    IDN_NB_ONEPASS bit (the statistics take the blocked order)."""
    var xo = cls_buffer(program, n * d)
    var wo = cls_buffer(program, max(n, 1)) if weighted else CLS_NONE
    var thr = CLS_NONE
    if has_threshold:
        if nb_onepass:
            thr = cls_scalar(program, threshold)
        else:
            var xb = program.work(n * d)
            var tw = cls_scalar(program, threshold)
            var bin_words: List[Int] = [xo, n * d, tw, xb]
            program.stage(CLS_OP_BINARIZE, n * d, bin_words)
            xo = xb
    var coded = cls_partial_codes(program, labels)
    var st = program.alloc(6 * d)
    var cnt = program.alloc(K)
    var fc = program.alloc(K * d)
    var clp = program.alloc(K)
    if not nb_onepass:
        cls_col_stats(program, xo, n, d, st, False, True)
    var first = len(prev) == 0
    var bc = cnt
    var bf = fc
    if not first:
        bc = program.alloc(K)
        bf = program.alloc(K * d)
    if nb_onepass:
        var needs_min = kind == CLS_KIND_MNB or kind == CLS_KIND_CNB
        cls_nb_counts(program, wo, xo, n, d, coded.yo, K, bc, bf, thr, st + 3 * d if needs_min else CLS_NONE)
    else:
        cls_class_stats(program, wo, K * d, xo, n, d, coded.yo, K, bc, CLS_NONE, CLS_NONE, bf, True, False)
    if not first:
        var oc = cls_buffer(program, prev[0])
        var add_counts: List[Int] = [oc, bc, cnt]
        program.stage(CLS_OP_ADD_ARRAYS, K, add_counts)
        var ofc = cls_buffer(program, prev[1])
        var add_features: List[Int] = [ofc, bf, fc]
        program.stage(CLS_OP_ADD_ARRAYS, K * d, add_features)
    cls_prior_stages(program, prior, priors, K, cnt, clp)
    return ClsDnbPartial(ClsCounts(n, d, K, st, cnt, fc, clp), coded.neg)


@fieldwise_init
struct ClsCatCounts(ImplicitlyCopyable, Movable):
    """The offsets of CategoricalNB's first program: the column statistics of
    X (six rows of d; row 3 the minimum, row 4 the maximum), class_count_,
    class_log_prior_, and the unknown label count's offset."""
    var st: Int
    var cnt: Int
    var clp: Int
    var neg: Int


def cls_cat_count_program(mut program: ClsProgram, n: Int, d: Int, K: Int, labels: ClsLabels, weighted: Bool,
                          prev_count_words: Int, merge: Bool, prior: Int, priors: List[Float64]) -> ClsCatCounts:
    """CategoricalNB's first program: the column range of X, the class counts
    (added to the previous class_count_ when `merge`) and the class log
    prior. Buffer records, in order: X (n * d float32), the labels
    (`cls_partial_codes`), the sample weights (max(n, 1) float32) when
    `weighted`, then the previous class_count_ (`prev_count_words` words)
    when `merge`."""
    var xo = cls_buffer(program, n * d)
    var coded = cls_partial_codes(program, labels)
    var st = program.alloc(6 * d)
    var cnt = program.alloc(K)
    var clp = program.alloc(K)
    var wo = cls_buffer(program, max(n, 1)) if weighted else CLS_NONE
    cls_col_stats(program, xo, n, d, st, False, True)
    if merge:
        var bc = program.alloc(K)
        cls_class_stats(program, wo, K, xo, n, 1, coded.yo, K, bc, CLS_NONE, CLS_NONE, CLS_NONE, True, False)
        var oc = cls_buffer(program, prev_count_words)
        var add_counts: List[Int] = [oc, bc, cnt]
        program.stage(CLS_OP_ADD_ARRAYS, K, add_counts)
    else:
        cls_class_stats(program, wo, K, xo, n, 1, coded.yo, K, cnt, CLS_NONE, CLS_NONE, CLS_NONE, True, False)
    cls_prior_stages(program, prior, priors, K, cnt, clp)
    return ClsCatCounts(st, cnt, clp, coded.neg)


def cls_cat_categories(arena: Int, st: Int, d: Int) raises -> List[Int]:
    """After the first program (its arena at `arena`): the refusal of a
    negative category index, then each feature's category count (its
    maximum index plus one)."""
    var words = CLS_F32P(unsafe_from_address=arena)
    for j in range(d):  # driver-loop: over the per-column minimum statistics (feature count)
        if Float64(words[st + 3 * d + j]) < 0:
            raise Error("mojolearn: Negative values in data passed to CategoricalNB (input X)")
    var ncat = List[Int](capacity=d)
    for j in range(d):  # driver-loop: over the per-column maximum statistics (feature count)
        ncat.append(Int(Float64(words[st + 4 * d + j])) + 1)
    return ncat^


def cls_cat_bounds(mut ncat: List[Int], has_min: Bool, mins: List[Int], prev: List[Int]) raises -> Int:
    """The category counts raised to `min_categories` (`mins`, when
    `has_min`; refused unless one per feature) and, partial_fit after the
    first call, to the previous n_categories_ (`prev`; empty: none). Answers
    the largest count (the table's category bound)."""
    var d = len(ncat)
    if has_min:
        if len(mins) != d:
            raise Error("mojolearn: 'min_categories' should have shape (" + String(d)
                        + ",) when an array-like is provided. Got " + String(len(mins)) + " entries instead.")
        for j in range(d):  # driver-loop: over the feature columns (model structure)
            ncat[j] = max(ncat[j], mins[j])
    for j in range(len(prev)):  # driver-loop: over the feature columns (model structure)
        ncat[j] = max(ncat[j], prev[j])
    var cmax = 0
    for j in range(d):  # driver-loop: over the feature columns (model structure)
        cmax = max(cmax, ncat[j])
    return cmax


@fieldwise_init
struct ClsCatTable(ImplicitlyCopyable, Movable):
    """The offsets of CategoricalNB's second program: the (d, K, cmax)
    category counts and log probabilities, and the unknown label count's
    offset."""
    var cc: Int
    var flp: Int
    var neg: Int


def cls_cat_table_program(mut program: ClsProgram, n: Int, d: Int, K: Int, labels: ClsLabels, ncat: List[Int],
                          cmax: Int, alpha: Float64, weighted: Bool, merge: Bool, prev_cmax: Int,
                          prev_table_words: Int) -> ClsCatTable:
    """CategoricalNB's second program: the category counts (added to the
    previous `_cc`, padded from `prev_cmax` to `cmax`, when `merge`) and the
    feature log probabilities. Buffer records, in order: X (n * d float32),
    the labels (`cls_partial_codes`), the first program's class_count_
    (K float32 words), the sample weights (max(n, 1) float32) when
    `weighted`, then the previous `_cc` (`prev_table_words` words) when
    `merge` and `prev_cmax` > 0."""
    var xq = cls_buffer(program, n * d)
    var coded = cls_partial_codes(program, labels)
    var yq = coded.yo
    var nlist = List[Float64](capacity=d)
    for j in range(d):  # driver-loop: over the feature columns (model structure)
        nlist.append(Float64(ncat[j]))
    var no = program.put_list(nlist)
    var co = cls_buffer(program, K)
    var a = cls_scalar(program, alpha)
    var wq = cls_buffer(program, max(n, 1)) if weighted else CLS_NONE
    var words = d * K * cmax
    var cc = program.alloc(words)
    # TOMBSTONE: the unblocked category counts (one x_prep op 92 stage; kept only for the native checks after
    # MOJOLEARN_XPREP_BLOCKED went) deleted 2026-12-02 by lane/dead-ops; recoverable at 784e476c5c.
    var rows = CLS_XB
    while ((n + rows - 1) // rows) * words > CLS_CAT_HIST_WORDS and rows < CLS_CAT_MAX_ROWS:  # driver-loop: the histogram block doubles (a function of the shape only)
        rows *= 2
    var nbh = (n + rows - 1) // rows
    var hist = program.work(nbh * words)
    var part: List[Int] = [xq, n, d, yq, K, no, cmax, wq, hist, rows]
    program.stage(CLS_OP_CAT_HPART, nbh * d, part)
    var fold: List[Int] = [hist, nbh, d, K, no, cmax, wq, cc]
    program.stage(CLS_OP_CAT_HFOLD, words, fold)
    if merge:
        var pad = program.alloc(words)
        var src = cc
        cc = program.alloc(words)
        if prev_cmax > 0:
            var old_cc = cls_buffer(program, prev_table_words)
            var widen: List[Int] = [old_cc, prev_cmax, pad, cmax, 0]
            program.stage(CLS_OP_COLBLOCK, d * K * prev_cmax, widen)
        var add_words: List[Int] = [pad, src, cc]
        program.stage(CLS_OP_ADD_ARRAYS, words, add_words)
    var flp = program.alloc(words)
    var flp_words: List[Int] = [cc, K, no, cmax, co, a, flp]
    program.stage(CLS_OP_CAT_FLP, words, flp_words)
    return ClsCatTable(cc, flp, coded.neg)
