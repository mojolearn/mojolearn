# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DEVICE-WORK LOCK: one re-entrant lock per GPU device of the process,
held by every public operation for the whole of its device work (lane
device-lock, 2026-12-06; Andrew: "do it"; the lock is the CORE's, taken inside
the core entry bodies every adapter calls, never by an adapter).

WHY. Every GPU image runs ONE process-lifetime DeviceContext per binding slot
name (core/neural_context.mojo `process_ctx`), and an operation's device work
spans several of them (a search: the base binding's fold check, the member
image's fits; SHAP: the glue image and the forest image). Two host threads
that enqueue on, wait on or read back from one context at the same time crash
Metal (a resource list of one command queue released twice:
test_msel_search_repeat_threads, AGX `useResource` in the fold check,
test_causal_dr / test_causal_uplift in `process_ctx` of the linear image).
Nothing in our context use is thread-safe across threads: the context's queue,
the per-binding buffer rings and plan caches, the resident caches.

WHY ONE LOCK PER DEVICE, NOT PER SLOT NAME. One operation's work spans the
contexts of several images on the same GPU, so per-name locks would be taken
nested, in an order that differs between operations (A then B in a search, B
then A elsewhere), which can deadlock. One lock per device, re-entrant on its
owning thread, cannot. Two GPUs never block each other (the device index is
the calling thread's device-plan root, 0 without a plan); unrelated families on
the same GPU wait for each other's operation (the price of the rule; each
operation is short next to a device's queue depth). CPU routes take nothing.

THE RULES
  * WHERE: at the core entry of a public operation (core/member_abi.mojo
    `member_call` for a member whose plan carries a work address,
    core/function_call.mojo `function_call_body`, the published GPU entry of the
    base helper image core/base_helpers_device.mojo `base_helpers_device_v1`,
    core/neural_descriptor_run.mojo `neural_descriptor_record_call` for a
    record of a GPU provider). An adapter never takes it, except where a door
    still drives device work that has no core entry yet (each such door names
    this module; they move to core with the Python pass).
  * THE GIL. A holder never changes its GIL state while it holds the lock: the
    core touches no Python, so a core holder cannot; a door holder takes it
    after its release of the GIL and gives it back before the GIL is taken
    again. Then a waiter that holds the GIL never blocks a holder (the holder
    never needs the GIL), and no lock order with the GIL exists. A member kind
    whose entries may release the GIL inside (neither MEMBER_GIL_FREE nor
    MEMBER_GIL_DOOR) is not given a work address by the Python door's
    resolution (core/member_abi.mojo `member_resolve`), so it never holds.
  * RE-ENTRANT on the owning thread with a depth count: a META fit's member
    fits, a search's candidates and folds, SHAP's member predicts take it again
    as one more level (no atomic read-modify-write, no wait).
  * HOST WORKERS of a holder (item 5 of the brief). Every host split goes
    through core/host_parallel.mojo `host_parallelize`; a split opened by a
    thread that holds a device's lock LENDS it (`device_work_lend_at`): while
    it is lent, the device work of the split's own tasks (on its workers, and
    on the holder running a task inline) goes through the record's GUEST word,
    one at a time on the device, never a second owner. The split's host work
    stays parallel. The lend ends before the holder continues (the split
    joined first, then `device_work_lend_end` waits for the last guest).
    WHO IS A GUEST (audit-device-lock, 2026-12-06): only a thread running a
    task of the lending split. The split's task wrapper marks its thread with
    the record (`device_work_task_enter` / `_leave`: one pthread key, created
    once per process at the first split); a thread that is not running such a
    task (another Python thread's operation) waits for the owner as before and
    never interleaves with the holder's operation (before this audit any
    thread entered as a guest while the lock was lent, so an unrelated
    operation could reuse a binding's resident ring between two entries of the
    holder's). The mark also names the DEVICE: a worker with no bound plan
    works on the lender's device record (before: device 0's, so a multi-GPU
    holder's workers were not its guests); a worker that binds its own plan
    (a rank of a multi-GPU driver) takes its plan root's lock as an owner, so
    ranks on different GPUs never serialize on one lock.
  * COST. A CPU route: one compare. A GPU route, outermost: the record
    selection (one load; a getspecific call once the process ran its first
    host split; a scan of the bound plans only while a multi-GPU driver
    has a plan bound somewhere), one `pthread_self`, one load and one
    uncontended compare-exchange; the release one store. A nested take: the
    same without the compare-exchange (one load, one plain add). The work
    address (this table) is resolved ONCE where a state or plan exists
    (`MemberRef.work`, `FunctionPlan.work`, `NeuralDescriptorRecord.work`);
    `device_work_at` is a named-slot lookup, so a site with no state pays it
    once per public operation (the published GPU entries, the doors).
    WHY THE STATELESS SITES CANNOT CARRY THE ADDRESS (audit-device-lock): a
    published entry's arguments are the descriptor ABI's spans plus the
    result and error-context words (core/native_descriptor_call.mojo:49):
    there is no state word; every per-image table the tree publishes at import
    (entry tables, route rows) is itself a named slot, so reading the address
    from one is the same lookup; Mojo has no module-level variable. The ways
    out are an ABI change (a work word in every request) or the ask for
    Modular (a module global). Every caller with a state (member_call,
    function_call_body, the provider record) already holds the lock, so the
    entry's own take there is a nested level plus that one lookup.
  * HOST SPLITS share this table's key (core/host_parallel.mojo NESTED
    REGIONS): every task of a split marks its thread with the SAME pthread key
    the guests use, value DEVICE_WORK_IN_TASK (1) for a split that lent no
    lock, the lent record for one that did (lane leftovers-a, concurrency item
    11: the open-region count was process-wide, so a split opened by one C
    caller made every other caller's top-level split run serially). A thread's
    own mark says whether it runs a pool task; `_record` and `_take` read a
    mark above 1 as a record. The table's former REGION word is now the SPLIT
    BUDGET (`_BUSY_AT`, lane host-par), since lane fix-locks' audit THE POOL
    GATE: the threads of the one host split on the runtime's pool (0: none),
    taken and given back by `device_work_split_claim` / `_release` (same
    place, so the slot keeps its layout, name and version).

Serial by nature: the device's queue is the resource it guards.
"""
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from core.shared_slot import SharedSlot
from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU

#: Devices with their own lock (a root beyond this folds onto `root % 64`,
#: which only makes two devices share a lock).
comptime DEVICE_WORK_DEVICES = 64
#: Words per device record (a cache line): owner, depth, lent, guest, guest depth.
comptime _REC = 8
comptime _OWNER = 0
comptime _DEPTH = 1
comptime _LENT = 2
comptime _GUEST = 3
comptime _GUEST_DEPTH = 4
#: the record's own device index (constant, written when the table is built)
comptime _INDEX = 7
#: Bound device plans: (thread, root) pairs after the records, then the counts.
comptime _PLAN_SLOTS = 64
comptime _PLANS_AT = DEVICE_WORK_DEVICES * _REC
comptime _BOUND_AT = _PLANS_AT + 2 * _PLAN_SLOTS
#: How many records have an owner (host splits read it before any scan).
comptime _HELD_AT = _BOUND_AT + 1
#: THE SPLIT BUDGET, NOW THE POOL GATE (lane host-par, 2026-12-08; gate: lane fix-locks audit, 2026-12-10): 0 while
#: no host split is on the runtime's pool, else the threads of the ONE split that is (its caller and its workers;
#: core/host_parallel.mojo `host_parallelize`). A split takes the word from 0 with one compare-exchange before it
#: starts and gives it back after its join; a split that finds it held runs on its own caller
#: (`device_work_split_claim`: several outside threads inside `sync_parallelize` at once hung the process on the CPU
#: box). So N callers side by side never put more threads to work than the ceiling plus N - 1. The word was core/host_parallel.mojo's
#: process-wide count of open splits until lane leftovers-a and has been unused since; it keeps its place, so the
#: table keeps its layout, name and version. A module built before leftovers-a stepped it by +1 / -1 around each
#: split: in a mixed process that only makes this one's budget look one thread fuller while such a split runs.
comptime _BUSY_AT = _HELD_AT + 1
#: the guests' (and every host task's) pthread key plus one (0: no split has run yet)
comptime _KEY_AT = _BUSY_AT + 1
#: a host task's mark when its split lent no device lock (core/host_parallel.mojo NESTED REGIONS); a lent split's
#: tasks carry the lent record's address (never 0 or 1)
comptime DEVICE_WORK_IN_TASK = 1
comptime _WORDS = _KEY_AT + 1


struct DeviceWorkTable(Defaultable, Movable):
    #: every word of the table (module note); sized once, never resized, so
    #: its address is stable for the process
    var words: List[Int64]
    #: THE COUNTS OF A DEVICE'S HOLDER (below), of a process that has bound no device plan: every operation of it works for
    #: device 0, so one word each, beside the test, and a note is one load and one atomic add
    var planned: Int64  # 1 from the first device plan the process binds (`device_work_plan_bind`), never cleared
    var crossings: Int64
    var host_blocks: Int64

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.planned = 0
        self.crossings = 0
        self.host_blocks = 0
        self.words = List[Int64](length=_WORDS, fill=Int64(0))
        for d in range(DEVICE_WORK_DEVICES):  # driver-loop: over the device records, once per process
            self.words[d * _REC + _INDEX] = Int64(d)

    @always_inline
    def at(mut self) -> MutPointer[Int64, MutUntrackedOrigin]:
        """The first word (the list never grows, and the slot lives as long as the process)."""
        return self.words.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


# V2: per-device re-entrant records replaced the one process word of V1
# ("MojolearnDeviceWorkLockV1", lanes tfix3-c / TFIX4). V3 (audit-device-lock):
# the host-split region word and the guests' key joined the table. V4: the
# counts of a process with no device plan (`planned`, `crossings`, `host_blocks`).
comptime _DEVICE_WORK = SharedSlot[DeviceWorkTable, "MojolearnDeviceWorkV4", 4]

comptime _Words = MutPointer[Int64, MutUntrackedOrigin]


def device_work_at(vendor: Int) raises -> Int:
    """The work address for an operation on `vendor`'s image (0 CPU, 1 Metal,
    2 CUDA, 3 HIP): 0 for the CPU (host work takes nothing), else the
    process's device-work table (one named-slot lookup: resolve it once, where
    the state or plan is built, and keep it)."""
    if vendor == 0:
        return 0
    var slot = _DEVICE_WORK.get_or_create_ptr()
    return Int(slot[].words.unsafe_ptr())


def device_work_at_host() raises -> Int:
    """THE CPU COLUMN'S CONTEXT LOCK (lane fix-locks, 2026-12-10): the work address of a member whose CPU-column code
    runs device sources on a process-lifetime CPU context (core/neural_context.mojo `process_ctx` opens
    `DeviceContext(api="cpu")` on the host column; core/host_column.mojo), chosen per family by
    core/member_work_address.mojo. `device_work_at(0)` answers 0 ("CPU routes take nothing"), which is right for host
    kernels that touch no context, but such a family's member calls then used ONE shared CPU context (its queue, its
    buffer frees, the per-slot rings) from several threads at once with no lock, while each of those families is
    MEMBER_GIL_FREE on the strength of "the contexts are used under the device-work lock" (mamba/nn_block_member.mojo,
    the neural members). Here the CPU context is device 0 of the table: the member's calls hold device 0's record as on
    a GPU column (re-entrant, lent to its host splits' tasks), so calls of these families serialise on the CPU context
    as they do on one GPU; every other CPU-column family still takes nothing. One named-slot lookup, once per state."""
    # lane fix-locks audit: the table's address is `device_work_at`'s for any accelerator vendor (one body, not a copy)
    return device_work_at(1)


#: THE ROOT-0 WORK ADDRESS (lane final-core, lock-fix2 item 2(b)): bit 1 of a work address (the table is 8-byte
#: aligned) says the operation's device work runs on DEVICE 0's context whatever plan the calling thread has bound:
#: the families whose context is fixed at root 0 (x_decomp `xd_ctx`, x_neighbors `xn_ctx`, the single-context slots:
#: x_linear, sequence / x_cnn, x_cluster, x_prep, xtrees SHAP). Their unlocked per-context caches rely on the lock of
#: the device their context is on; before, a thread bound to a plan rooted at device r took device r's lock and raced
#: a thread on device 0 over device 0's context. `_take` then selects device 0's record (ROOT-0 NESTING in `_record`).
#: Lane pin-rest: a raw `device_work_take` of such an address takes device 0's record only; every holder goes through
#: `DeviceWorkHold`, which takes the caller's own record first (its note: such families also run on plan-root
#: contexts), so the families listed in core/member_families.mojo `member_family_root0_context` and the published
#: entries that take `device_work_entry_root0()` hold both.
comptime DEVICE_WORK_ROOT0 = 2


def device_work_at_root0(vendor: Int) raises -> Int:
    """`device_work_at` for a family whose device work runs on device 0's context (DEVICE_WORK_ROOT0): 0 for the CPU.
    Resolved once where the state or plan is built (core/member_route_resolve.mojo `member_route`)."""
    var at = device_work_at(vendor)
    return at | DEVICE_WORK_ROOT0 if at != 0 else 0


def device_work_entry_root0() -> Int:
    """`device_work_entry` for a published GPU entry of such a family (DEVICE_WORK_ROOT0)."""
    var at = device_work_entry()
    return at | DEVICE_WORK_ROOT0 if at != 0 else 0


def device_work_entry() -> Int:
    """The work address for a GPU image's published C entry (lane device-lock:
    the entry holds the lock around its body, for every adapter): the table in
    a binary compiled for an accelerator, 0 in one compiled for none (a host
    column's device sources run on a CPU context and take nothing). One
    named-slot read per call: such an entry has no state to carry the address
    (the ask for Modular: a module-level global would make it a load)."""
    comptime if not (TARGET_HAS_AMD_GPU or TARGET_HAS_NVIDIA_GPU or TARGET_HAS_APPLE_GPU):
        return 0
    try:
        return device_work_at(1)
    except:
        return 0


@always_inline
def _me() -> Int64:
    # pthread_t is an unsigned long on Linux and a pointer on macOS: a nonzero
    # word that identifies the live calling thread (core/device_plan.mojo).
    return Int64(Int(external_call["pthread_self", UInt]()))


@always_inline
def _wait_word(word: _Words, me: Int64):
    """Take `word` (0 free, else its holder's thread) for `me`, giving the CPU
    away between attempts."""
    while True:  # driver-loop: wait for the holder's operation to end
        var expected = Int64(0)
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.RELAXED,
        ](word, expected, me):
            return
        _ = external_call["sched_yield", c_int]()


@always_inline
def _guest_mark(words: _Words) -> Int:
    """The record the calling thread is a guest of (the lending split's task
    it runs), 0 when none; one load before any split ever lent a lock."""
    var key = Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_KEY_AT))
    if key == 0:
        return 0
    return external_call["pthread_getspecific", Int](Int(key - 1))


def _record(words: _Words, me: Int64, mark: Int, pinned: Bool) -> _Words:
    """The calling thread's device record: device 0's for a ROOT-0 work address (`pinned`, DEVICE_WORK_ROOT0), else
    its bound plan's root while any plan is bound in the process, else the lending record's device when it runs a
    task of a lending split (`mark`), else device 0. ROOT-0 NESTING (lane final-core): a thread that already owns
    device 0's record (a pinned operation's inner entries, which take `device_work_entry()`) stays on it, so a holder
    of device 0's record never waits for another record (every wait across records goes toward device 0: no cycle).
    Kept with lane pin-rest's two-record hold: it also stops a device-0 holder that binds another plan inside its
    operation from waiting on that plan's record, and makes a raw ROOT-0 take safe."""
    var device = 0
    if pinned:
        return words
    if mark > DEVICE_WORK_IN_TASK:  # 1: a task of a split that lent nothing (no record)
        device = Int(_Words(unsafe_from_address=mark)[unsafe_offset=_INDEX])
    if Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_BOUND_AT)) != 0:
        if Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_OWNER)) == me:
            return words  # (device 0's record, held by this thread: ROOT-0 NESTING above)
        device = _bound_device(words, me, device)
    return words.unsafe_offset(device * _REC)


@always_inline
def _bound_device(words: _Words, me: Int64, unbound: Int) -> Int:
    """The device of the plan the thread `me` has bound, `unbound` when it bound none."""
    for s in range(_PLAN_SLOTS):  # driver-loop: over the bound device plans (multi-GPU drivers only)
        if Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_PLANS_AT).unsafe_offset(2 * s)) == me:
            return Int(words[unsafe_offset=_PLANS_AT + 2 * s + 1]) % DEVICE_WORK_DEVICES
    return unbound


#: THE COUNTS OF A DEVICE'S HOLDER (lane w1073; core/resident_upload_count.mojo the hand-off's crossings and host
#: blocks): two words of each record that the lock itself does not use. An operation holds its device's record from its
#: first level to its last (module note), and its host tasks are the holder's guests, so what is added to these words
#: between two reads of one operation is that operation's own: another thread's fit on this device waits, and one on
#: another device has another record. Before: one count for the process, which fits on two devices shared.
#: WHOSE COUNT IT IS IS DECIDED WHEN A PLAN IS BOUND, NOT AT A CROSSING (audit w1073a: each asked the thread's mark): until
#: the first bind of the process there is one device, 0, and its count is the table's own field; the bind says once that
#: there may be others (`planned`). Device 0's count is the sum of its field and its record's word, both of which only
#: grow, so a plan bound elsewhere between two reads of one fit loses nothing of it.
comptime DEVICE_WORK_CROSSINGS = 5
comptime DEVICE_WORK_HOST_BLOCKS = 6


def _counted_device(words: _Words) -> Int:
    """The device the calling thread works for, in a process that has bound a plan: the lending record's in a host task of
    a holder, else its bound plan's root, else 0. (Not `_record`: a ROOT-0 step inside an operation of another device is
    that operation's.)"""
    var mark = _guest_mark(words)
    var device = 0
    if mark > DEVICE_WORK_IN_TASK:  # (the lending record's address: its place in the table is its device)
        device = (mark - Int(words)) // (_REC * 8)
    if Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_BOUND_AT)) != 0:
        device = _bound_device(words, _me(), device)
    return device


def _planned_count_add(which: Int, words: _Words):
    _ = Atomic[Int64].fetch_add(words.unsafe_offset(_counted_device(words) * _REC + which), Int64(1))


@always_inline
def device_work_count_add[which: Int]() raises:
    """One more of count `which` (DEVICE_WORK_*): one named-slot read, one load and one atomic add; the thread is asked
    which device it works for only in a process that has bound a device plan (a multi-GPU driver's).
    READS, beside the process-wide count of before (lane w1073): that one read the slot, then the address of its list of
    counts, then added there; this one reads the slot, then `planned`, then adds to the field beside it (one cache line
    for the old form's two). The load is a plain one: a thread that works for a bound plan bound it itself, or runs a
    task its binder opened, and both come after the store."""
    _count_add[which](_DEVICE_WORK.get_or_create_ptr())


@always_inline
def _count_add[which: Int](table: Pointer[DeviceWorkTable, MutUntrackedOrigin]):
    """`device_work_count_add` on the table itself: one load of `planned` and one atomic add."""
    if Atomic.load[ordering=Ordering.RELAXED](MutPointer(to=table[].planned)) != 0:
        _planned_count_add(which, table[].at())
        return
    comptime if which == DEVICE_WORK_CROSSINGS:
        _ = Atomic[Int64].fetch_add(MutPointer(to=table[].crossings), Int64(1))
    else:
        _ = Atomic[Int64].fetch_add(MutPointer(to=table[].host_blocks), Int64(1))


def device_work_counts() -> Int:
    """THE COUNTS' ADDRESS, RESOLVED ONCE (lane w1086a2): the process's table as a word a state keeps (one named-slot read,
    where a state that counts is made: core/member_chain.mojo `member_chain_resolve`), so a count beside a block is
    `device_work_count_add_at`'s load and add and a fit's reads look nothing up. 0 when the slot cannot be made: then
    `device_work_count_add_at` and `device_work_count_at` read the slot themselves, as before. The slot lives as long as
    the process and is one for every library of it (core/shared_slot.mojo), so the word is good in any of them."""
    try:
        return Int(_DEVICE_WORK.get_or_create_ptr())
    except:
        return 0


@always_inline
def device_work_count_add_at[which: Int](counts: Int) raises:
    """`device_work_count_add` by a state that kept `device_work_counts`: no named-slot read, one compare for it."""
    if counts == 0:
        device_work_count_add[which]()
        return
    _count_add[which](Pointer[DeviceWorkTable, MutUntrackedOrigin](unsafe_from_address=counts))


def device_work_count_at[which: Int](counts: Int) raises -> Int:
    """`device_work_count` by a state that kept `device_work_counts`: no named-slot read."""
    if counts == 0:
        return device_work_count[which]()
    return _count_read[which](Pointer[DeviceWorkTable, MutUntrackedOrigin](unsafe_from_address=counts))


def device_work_count[which: Int]() raises -> Int:
    """Count `which` (DEVICE_WORK_*) of the calling thread's device since the process started."""
    return _count_read[which](_DEVICE_WORK.get_or_create_ptr())


def _count_read[which: Int](table: Pointer[DeviceWorkTable, MutUntrackedOrigin]) -> Int:
    var home = Int64(0)
    comptime if which == DEVICE_WORK_CROSSINGS:
        home = Atomic.load[ordering=Ordering.ACQUIRE](MutPointer(to=table[].crossings))
    else:
        home = Atomic.load[ordering=Ordering.ACQUIRE](MutPointer(to=table[].host_blocks))
    if Atomic.load[ordering=Ordering.ACQUIRE](MutPointer(to=table[].planned)) == 0:
        return Int(home)
    var words = table[].at()
    var device = _counted_device(words)
    var there = Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(device * _REC + which))
    return Int(there + home) if device == 0 else Int(there)


def _guest_take(rec: _Words, me: Int64) -> Bool:
    """Enter a lent record as a guest (one at a time on the device). False when
    the lend ended meanwhile: the caller takes the record as an owner."""
    if Atomic.load[ordering=Ordering.ACQUIRE](rec.unsafe_offset(_GUEST)) == me:
        rec[unsafe_offset=_GUEST_DEPTH] = rec[unsafe_offset=_GUEST_DEPTH] + 1
        return True
    _wait_word(rec.unsafe_offset(_GUEST), me)
    # the lend may have ended between the test and the take: the lender waits
    # for the guest word after it clears `lent`, so one of the two sees the
    # other (both sequentially consistent)
    if Atomic.load[ordering=Ordering.SEQUENTIAL](rec.unsafe_offset(_LENT)) != 0:
        return True
    Atomic.store[ordering=Ordering.RELEASE](rec.unsafe_offset(_GUEST), Int64(0))
    return False


@always_inline
def device_work_take(at: Int) -> Int:
    """Take the calling thread's device lock of the table at `at` (0: nothing,
    a CPU route: one compare, inlined) and answer the token `device_work_give`
    takes (0: nothing taken). Re-entrant on the owning thread; a guest of a
    lent lock while the owner's host split runs (module note)."""
    if at == 0:
        return 0
    return _take(at)


def _take(at: Int) -> Int:
    var pinned = (at & DEVICE_WORK_ROOT0) != 0
    var words = _Words(unsafe_from_address=at - (at & DEVICE_WORK_ROOT0))
    var me = _me()
    var mark = _guest_mark(words)
    var rec = _record(words, me, mark, pinned)
    while True:  # driver-loop: at most twice (a lend that ended while a guest entered)
        var owner = Atomic.load[ordering=Ordering.ACQUIRE](rec.unsafe_offset(_OWNER))
        if owner == me:
            if Atomic.load[ordering=Ordering.ACQUIRE](rec.unsafe_offset(_LENT)) == 0:
                rec[unsafe_offset=_DEPTH] = rec[unsafe_offset=_DEPTH] + 1
                return Int(rec)
            # the owner running a task of its own lent split: a guest like its workers
            if _guest_take(rec, me):
                return Int(rec) + 1
            continue
        # only a task of the lending split is a guest (module note, WHO IS A
        # GUEST); any other thread waits for the owner
        if owner != 0 and mark == Int(rec) and Atomic.load[ordering=Ordering.ACQUIRE](rec.unsafe_offset(_LENT)) != 0:
            if _guest_take(rec, me):
                return Int(rec) + 1
            continue
        _wait_word(rec.unsafe_offset(_OWNER), me)
        _ = Atomic[Int64].fetch_add(words.unsafe_offset(_HELD_AT), Int64(1))
        return Int(rec)


@always_inline
def device_work_give(token: Int):
    """Give back what `device_work_take` answered (0: nothing, one compare,
    inlined). The last level of an owner frees the record; a guest's last
    level frees the guest word."""
    if token == 0:
        return
    _give(token)


def _give(token: Int):
    if (token & 1) != 0:
        var rec = _Words(unsafe_from_address=token - 1)
        if rec[unsafe_offset=_GUEST_DEPTH] > 0:
            rec[unsafe_offset=_GUEST_DEPTH] = rec[unsafe_offset=_GUEST_DEPTH] - 1
            return
        Atomic.store[ordering=Ordering.RELEASE](rec.unsafe_offset(_GUEST), Int64(0))
        return
    var rec = _Words(unsafe_from_address=token)
    if rec[unsafe_offset=_DEPTH] > 0:
        rec[unsafe_offset=_DEPTH] = rec[unsafe_offset=_DEPTH] - 1
        return
    # the table's HELD word: the record of device d sits at table + d records
    # (its index is the record's `_INDEX` word, written once at creation)
    var words = _Words(unsafe_from_address=token - Int(rec[unsafe_offset=_INDEX]) * _REC * 8)
    _ = Atomic[Int64].fetch_add(words.unsafe_offset(_HELD_AT), Int64(-1))
    Atomic.store[ordering=Ordering.RELEASE](rec.unsafe_offset(_OWNER), Int64(0))


struct DeviceWorkHold(Movable):
    """The device lock held from construction to `give()` (or to its
    destruction on a raising path). Name it again AFTER the device work
    (`hold.give()`): Mojo destroys a value at its last named use, so a hold
    never named again would be given back at once.

    A ROOT-0 address (DEVICE_WORK_ROOT0) holds TWO records (lane pin-rest): the calling thread's own record first
    (its plan root's: the record a plain take of the same table selects), then device 0's. A ROOT-0 family's entry
    may also run on a plan-root context (x_linear's fold fit on `msel_fold_entry_context`, x_decomp's public
    linalg on `process_ctx`, x_prep's member store), so holding device 0's record alone left that device-r work
    unguarded. Order: own record, then device 0's; a holder of device 0's record takes no other record (ROOT-0
    NESTING in `_record`), so every wait across records goes toward device 0 and no cycle exists. Unbound (or bound
    to root 0) both takes select device 0's record: the second is one nested level. Given back in reverse."""

    var token: Int
    #: the calling thread's own record, taken before device 0's for a ROOT-0 address (0: none)
    var own: Int

    @always_inline
    def __init__(out self, at: Int):
        self.own = 0
        if (at & DEVICE_WORK_ROOT0) != 0:
            self.own = device_work_take(at - DEVICE_WORK_ROOT0)
        self.token = device_work_take(at)

    @always_inline
    def give(mut self):
        device_work_give(self.token)
        device_work_give(self.own)
        self.token = 0
        self.own = 0

    @always_inline
    def __deinit__(deinit self):
        device_work_give(self.token)
        device_work_give(self.own)


def device_work_words() -> Int:
    """The process's device-work table (one named-slot lookup), 0 when the slot
    could not be made. core/host_parallel.mojo reads it ONCE per split for both
    the region word and the lend."""
    try:
        var slot = _DEVICE_WORK.get_or_create_ptr()
        return Int(slot[].words.unsafe_ptr())
    except:
        return 0


def device_work_held_device() -> Int:
    """The device of the record the calling thread's device work takes now (`_record` with no ROOT-0 address, the
    selection `_take` makes: device 0's when this thread owns it, else its bound plan's root while any plan is bound,
    else the lending record's device in a lent split's task, else 0). 0 when the table cannot be made (then nothing is
    locked). One named-slot read (the table), then `device_work_held_device_at`."""
    return device_work_held_device_at(device_work_words())


def device_work_held_device_at(words: Int) -> Int:
    """`device_work_held_device` on the table at `words` (`device_work_words`, resolved once by the caller; 0: device
    0). Cost: one load of the guests' key word (one getspecific once the process ran a host split), one load of the
    bound-plan count and, while a plan is bound in the process, one owner load and a scan of at most 64 words."""
    if words == 0:
        return 0
    var table = _Words(unsafe_from_address=words)
    return Int(_record(table, _me(), _guest_mark(table), False)[unsafe_offset=_INDEX])


# lane leftovers-a: device_work_region_word removed (the region count is no longer kept: each host task marks its
# own thread, module note HOST SPLITS)


def device_work_split_claim(words: Int, want: Int, limit: Int) -> Int:
    """THE POOL GATE (lane fix-locks audit, 2026-12-10). Try to take the runtime's pool for one host split of up to
    `want` threads (the caller included, at most `limit`, the host's worker ceiling), from the SPLIT BUDGET word of the
    table at `words` (`device_work_words`). Answers the threads claimed, at least 2, when NO other split holds the pool
    (the word read 0); else 1, and then nothing was claimed and the split runs every item IN ITS OWN THREAD. Also 1
    when `want` or `limit` is below 2 or there is no table.

    WHY ALL OR NOTHING (measured on the CPU box, split CPU library at 4ae9bdc9ee, rust/mojolearn/tests/abi10.rs
    `the_one_process_lock_lets_every_family_run_from_many_threads`: four outside threads, KMeans and StandardScaler
    fits side by side): with the budget SHARED between callers (before: each caller took what was free), several
    outside threads were inside `sync_parallelize` at once and the process hung, 3 runs of 3, every thread asleep on a
    futex at 0% CPU; with MOJOLEARN_CPU_THREADS=1 (no split reaches the pool) it passed 3 of 3. Concurrent entry of
    the runtime's pool from several OS threads is not something we can rely on (the ask for Modular:
    ~/mojolearn-evidence/briefs-20261210/modular-ask-sync_parallelize.md). So the pool has ONE outside caller at a
    time: the word is 0 (free) or the holder's thread count. A caller that finds it held never waits: its items run
    one after another on its own thread, in the same environment and order a one-thread split uses, so N outside
    threads keep N cores busy (one of them with the pool's workers too). A task of the holder's split never claims
    (core/host_parallel.mojo NESTED REGIONS: its thread is marked and its inner splits run inline).

    COST: one compare-exchange on one process-wide word per split (the same count as the shared budget had; its
    retry loop is gone, a lost exchange IS the answer). No lock, no wait, nothing per item. The word lives in the
    named slot `MojolearnDeviceWorkV4`, so the front and every unit image of the split library share one gate. Give
    the claim back with `device_work_split_release` after the join: the two pool entries (`host_parallelize`,
    `host_parallelize_pool_env`) are non-raising and their tasks cannot raise, so the release after the join runs on
    every path."""
    if words == 0 or want < 2 or limit < 2:
        return 1
    var take = min(want, limit)
    var w = _Words(unsafe_from_address=words).unsafe_offset(_BUSY_AT)
    var expected = Int64(0)
    if Atomic.compare_exchange[
        success_ordering=Ordering.SEQUENTIAL,
        failure_ordering=Ordering.RELAXED,
    ](w, expected, Int64(take)):
        return take
    return 1


def device_work_split_busy(words: Int) -> Int:
    """The threads the process's open host splits hold right now (0 with no table). For the checks: after every
    split joined it must read 0 (no claim leaked)."""
    if words == 0:
        return 0
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](_Words(unsafe_from_address=words) + _BUSY_AT))


@always_inline
def device_work_split_release(words: Int, taken: Int):
    """Give back what `device_work_split_claim` answered (1: nothing was claimed)."""
    if words == 0 or taken < 2:
        return
    _ = Atomic[Int64].fetch_add(_Words(unsafe_from_address=words).unsafe_offset(_BUSY_AT), Int64(-taken))


def _guest_key(words: _Words) -> Int:
    """The guests' pthread key, created at the first lend of the process (a
    racing creator that loses deletes its own key)."""
    var key = Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_KEY_AT))
    if key != 0:
        return Int(key - 1)
    var made = List[Int64](length=1, fill=Int64(0))
    if external_call["pthread_key_create", c_int](Int(made.unsafe_ptr()), 0) != 0:
        return -1
    var mine = Int64(made[0]) + 1
    var expected = Int64(0)
    if Atomic.compare_exchange[
        success_ordering=Ordering.SEQUENTIAL,
        failure_ordering=Ordering.ACQUIRE,
    ](words.unsafe_offset(_KEY_AT), expected, mine):
        return Int(mine - 1)
    _ = external_call["pthread_key_delete", c_int](Int(mine - 1))
    return Int(expected - 1)


def device_work_lend_at(words: Int) -> Int:
    """Called by a host split (the table from `device_work_words`) before it
    starts its workers: when the calling thread holds a device's lock, lend it
    to the split (module note, HOST WORKERS) and answer the record; else 0.
    One load and one branch when no thread of the process holds a device
    lock. A key that cannot be made (never expected) lends nothing: the
    split's workers then wait for the holder, so the split runs its tasks on
    the holder's thread instead (`device_work_task_key` answers -1)."""
    if words == 0:
        return 0
    var w = _Words(unsafe_from_address=words)
    if Atomic.load[ordering=Ordering.ACQUIRE](w.unsafe_offset(_HELD_AT)) == 0:
        return 0
    var me = _me()
    for d in range(DEVICE_WORK_DEVICES):  # driver-loop: over the device records (only while some thread holds one)
        var rec = w.unsafe_offset(d * _REC)
        if Atomic.load[ordering=Ordering.ACQUIRE](rec.unsafe_offset(_OWNER)) == me:
            Atomic.store[ordering=Ordering.SEQUENTIAL](rec.unsafe_offset(_LENT), Int64(1))
            return Int(rec)
    return 0


# lane leftovers-a: device_work_lend_key / device_work_guest_enter / device_work_guest_leave removed: every host task
# now marks its thread (device_work_task_enter / _leave, the lent record as the mark of a lending split's task)


def device_work_task_key(words: Int) -> Int:
    """The key every host task marks its thread with (the guests' key, created at the first split of the process);
    -1 when the table or the key could not be made (core/host_parallel.mojo then runs the split's tasks on the calling
    thread). One load once the key exists."""
    if words == 0:
        return -1
    return _guest_key(_Words(unsafe_from_address=words))


@always_inline
def device_work_task_mark(words: Int) -> Int:
    """The calling thread's mark (0: it runs no host task; DEVICE_WORK_IN_TASK or a lent record: it does). One load
    before the process's first split, then one getspecific."""
    if words == 0:
        return 0
    return _guest_mark(_Words(unsafe_from_address=words))


@always_inline
def device_work_task_enter(key: Int, mark: Int) -> Int:
    """Mark the calling thread as running a host task (`mark`: DEVICE_WORK_IN_TASK, or the lent record) and answer
    the mark it had, which `device_work_task_leave` puts back. Once per task of a split."""
    var saved = external_call["pthread_getspecific", Int](key)
    _ = external_call["pthread_setspecific", c_int](key, mark)
    return saved


@always_inline
def device_work_task_leave(key: Int, saved: Int):
    """Put back the mark `device_work_task_enter` answered, after the task."""
    _ = external_call["pthread_setspecific", c_int](key, saved)


def device_work_lend_end(lent: Int):
    """End `device_work_lend_at`'s lend after the split joined (0: nothing): no
    guest enters after this returns, and the last guest has left."""
    if lent == 0:
        return
    var rec = _Words(unsafe_from_address=lent)
    Atomic.store[ordering=Ordering.SEQUENTIAL](rec.unsafe_offset(_LENT), Int64(0))
    while Atomic.load[ordering=Ordering.SEQUENTIAL](rec.unsafe_offset(_GUEST)) != 0:  # driver-loop: wait for a guest that entered before the lend ended
        _ = external_call["sched_yield", c_int]()


def device_work_plan_bind(root: Int):
    """A multi-GPU driver bound a device plan whose root is `root` to the
    calling thread (core/device_plan.mojo `device_plan_enter`, first level):
    its device work takes device `root`'s lock until `device_work_plan_unbind`. The process's counts are by device from
    here on (THE COUNTS OF A DEVICE'S HOLDER)."""
    var at: Int
    try:
        at = device_work_at(1)
        var table = _DEVICE_WORK.get_or_create_ptr()
        Atomic.store[ordering=Ordering.SEQUENTIAL](MutPointer(to=table[].planned), Int64(1))
    except:
        return
    var words = _Words(unsafe_from_address=at)
    var me = _me()
    for s in range(_PLAN_SLOTS):  # driver-loop: over the bound-plan slots
        var expected = Int64(0)
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.RELAXED,
        ](words.unsafe_offset(_PLANS_AT).unsafe_offset(2 * s), expected, me):
            words[unsafe_offset=_PLANS_AT + 2 * s + 1] = Int64(max(root, 0))
            _ = Atomic[Int64].fetch_add(words.unsafe_offset(_BOUND_AT), Int64(1))
            return
    # more than 64 bound plans at once: this one's work takes device 0's lock
    # (one lock for two devices: slower, never unsafe)


def device_work_plan_slot() -> Int:
    """The address of the calling thread's bound-plan root word (the word `device_work_plan_bind` wrote), 0 when the
    thread has none or no device-work table exists. Read once where a held plan is built (core/device_plan.mojo
    `device_plan_hold`), so a retarget stores one word and looks nothing up (leftovers2, 2026-12-07)."""
    var at: Int
    try:
        at = device_work_at(1)
    except:
        return 0
    var words = _Words(unsafe_from_address=at)
    var me = _me()
    for s in range(_PLAN_SLOTS):  # driver-loop: over the bound-plan slots (once per held plan)
        if Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_PLANS_AT).unsafe_offset(2 * s)) == me:
            return Int(words.unsafe_offset(_PLANS_AT).unsafe_offset(2 * s).unsafe_offset(1))
    return 0


@always_inline
def device_work_plan_root_set(root_word: Int, root: Int):
    """The calling thread's bound plan now roots at `root` (`root_word` from `device_work_plan_slot`; 0: nothing).
    Only the owning thread reads its slot's root (`_record`), between its device-work calls, so a plain store."""
    if root_word != 0:
        _Words(unsafe_from_address=root_word)[unsafe_offset=0] = Int64(max(root, 0))


def device_work_plan_unbind():
    """The calling thread's plan was released (`device_plan_exit`, last level)."""
    var at: Int
    try:
        at = device_work_at(1)
    except:
        return
    var words = _Words(unsafe_from_address=at)
    var me = _me()
    for s in range(_PLAN_SLOTS):  # driver-loop: over the bound-plan slots
        if Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_PLANS_AT).unsafe_offset(2 * s)) == me:
            _ = Atomic[Int64].fetch_add(words.unsafe_offset(_BOUND_AT), Int64(-1))
            Atomic.store[ordering=Ordering.RELEASE](words.unsafe_offset(_PLANS_AT).unsafe_offset(2 * s), Int64(0))
            return
