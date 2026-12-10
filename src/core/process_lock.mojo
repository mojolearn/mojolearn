# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PROCESS LOCK: one re-entrant lock for the whole process, taken by the
CORE inside its public entries, never by an adapter (lane lock-core,
2026-12-09; Andrew's decision 5 of wave 6: "the process lock moves into the
core", once, for every language).

WHY. A member kind WITHOUT MEMBER_GIL_FREE (capi/mojolearn_core.h THREADS:
"traced: its host state has its own locks" is what the bit says) touches
host registries and arena state that are process-wide, not per family and
not per state. Calls of such kinds, and every function call (no function
answers MOJOLEARN_GIL_FREE yet), must run one at a time per process. Until
this lane every adapter kept its own copy of that one lock: Python
`_PROCESS_LOCK` (an RLock), Rust `PROCESS_LOCK`, Go `adapterLock`, C++
`detail::process_lock()`, Julia `_PROCESS_LOCK` (a ReentrantLock), Lean
`g_core_lock` (a recursive pthread mutex); R and MATLAB relied on their one
interpreter thread and the Mojo API left it to the caller. Each copy decided
per call whether to take it (the kind's GIL_FREE bit, a function's describe
flags, "a load takes it", "the verify takes it"), which is a decision, and
decisions are the core's (wave 6 decided item 1). Two adapters in one process
(Python and a C++ extension, say) also each held a DIFFERENT lock, so their
calls were not serialised against each other at all; one lock in the core is
one lock for every caller of the process.

WHAT IT IS. One record in a process-wide named slot
(`MojolearnProcessLockV1`, core/shared_slot.mojo; shared by NAME across every
core library loaded in the process, as the state table is): an owner word
(the holder's pthread_self, 0 free), a depth word (the owner's nested levels)
and a POSIX mutex in the same heap buffer (initialised once when the slot is
built; the buffer never moves). A waiter BLOCKS in pthread_mutex_lock: it
burns no core while a long fit holds the lock (a spin with sched_yield, as
core/device_work_lock.mojo does for the short device sections, would take a
core per waiter from the holder's own host split for the whole of a fit).

RE-ENTRANT on the owning thread: a take by the thread that already owns the
lock adds one level (one relaxed load, one plain add; no atomic
read-modify-write, no wait). Nesting happens when one core entry runs another
public body on the same thread: the core verify (`mojolearn_verify_run`
holds it) runs its function lanes through `function_run`; an exported entry
that calls another exported entry's body. A meta-estimator's nested member
calls do NOT re-take it: they run through core/member_abi.mojo `member_call`,
below every take site, inside the one hold of the public call.

THE RULE PER ENTRY CLASS (the C root and the Mojo API take it; see "FOR
orchestrator" in ~/mojolearn-evidence/briefs-20261209/lock-core-RESULT.md for
the exact lines):
  * SCHEMA READS, version, hash, citation, column, last error, route check,
    model format, device word, result reads (get / shape / count / name /
    form / notice / digest) and result free: NOTHING (they read tables built
    into the library or a result's own record).
  * CONSTRUCTION (mojolearn_member_new, _estimator_new_named /
    _new_with_handles) and FREE (mojolearn_member_free): nothing (the state
    table takes its own lock word to mint and release a handle), EXCEPT a
    construction that runs other kinds' member code: a META construction
    (family MOJOLEARN_FAMILY_ENSEMBLE: its nested and default estimators'
    NEW / CAPABILITIES / FREE, a Stacking's LogisticRegression) takes it
    (`process_lock_if`), once per such construction. Any other
    construction given ESTIMATOR handles only copies their settings words
    (the header: "its settings cloned"), so it takes nothing, EXCEPT that a
    construction naming a state of a MEMBER_STATE_LOCKED kind takes the process
    lock and those states' own locks before it reads them (lane core-audit2).
    (Before:
    Python, Go, C++ and Rust took nothing there,
    which the header's SHARED NEED G already called a race; Lean took it for
    every construction.)
  * A CALL THAT NAMES A STATE (fit, call, call_named, outputs, output_form,
    list_counts, export, import, labels_restore, model_save, state_save,
    shape, digest, training_digest, used, attribute*, result, get_param*,
    param_names, grid, folds, notice, class, method_for, clone):
    taken when the state's kind lacks MEMBER_GIL_FREE (its record's mask,
    read live: a set_params that changes the kind changes the answer), else
    nothing: `with ProcessLockScope(entry[].process_lock,
    entry[].record.mask):`. Not taken: member_capabilities and
    estimator_index_base (a mask read and a record word), member_defaults (a
    table).
    The address is resolved ONCE per state, at its mint
    (core/member_state_table.mojo `member_state_mint`); a call pays one AND
    and one compare for a GIL_FREE kind, one uncontended mutex take
    otherwise.
  * set_params: as a call that names its state, and always for a
    meta-estimator's state (it is made again: its admission runs the nested
    kinds' NEW, whatever its mask said before) and for a MEMBER_STATE_LOCKED
    state (process lock first, then its own lock and every named one's); taken
    BEFORE the values are decoded (lane core-audit2), as a grid entry's.
  * construct-and-fit (mojolearn_estimator_new_with_block): the construction
    as above, then the delivered methods and the constructing fit under the
    new state's rule (a call that names it).
  * A LOAD (mojolearn_model_load / _model_load_as / _state_load): taken,
    always (the kind is known only after the file is read; it runs the
    member's NEW and IMPORT). Once per load.
  * A FUNCTION CALL (core/function_route.mojo `function_run`): taken unless
    the function answers MOJOLEARN_GIL_FREE (none does yet); the address is
    resolved ONCE per function plan (`FunctionPlan.process_lock`,
    core/function_call.mojo `function_plan_make`), beside the plan's
    device-work address. Taking it there, not in the C root, covers the Mojo
    API's function calls too. Its SIZING (`function_sizes`,
    mojolearn_function_outputs) reads no data and calls nothing: nothing
    (the adapters held one lock over sizing and call only because they took
    it per operation).
  * THE VERIFY (mojolearn_verify_run / _coverage): taken, always, for the
    whole run (it makes, fits and frees states of kinds without GIL_FREE and
    calls functions on the calling thread; its GIL_FREE lanes run on pool
    threads, which take nothing). mojolearn_verify_multi_gpu (the internal
    evidence tool) takes nothing, as no adapter did.
  * mojolearn_member_capabilities: nothing (a metadata read; every adapter
    asks it once per construction to learn the mask).

WHAT RUNS IN PARALLEL, unchanged from the adapters' rule: calls of GIL_FREE
kinds on different states (they take nothing here; only the device-work lock
on a GPU column), constructions and frees, schema and result reads, and the
core's own host splits inside a held call (their tasks never reach a take
site). What is serialised: calls of kinds without GIL_FREE (whatever their
family), every function call, loads, meta constructions and the verify,
against each other, now across ALL adapters of the process (before, two
adapters in one process each held their own lock).

ONE STATE, ONE THREAD stays the caller's rule (the header): two threads on one
state at once, and multi-call operations of one state (a save's sizing and
copy call, an output_form read then the call it sizes) are guarded by the
adapter's PER-STATE lock, which stays in every adapter that has threads.
What leaves the adapters is only the process-wide lock and its per-call
choice.

LOCK ORDER (no deadlock): adapter per-state lock (outermost, before the C
call) -> this process lock (at the core entry) -> the states' own locks of a
MEMBER_STATE_LOCKED kind ("TWO-STATE CALLS" below: one alone, or several in
ascending handle order after the process lock; a set_params of such a state
takes the process lock first, since a move to another library loads there
under it; lane core-audit2) -> the device-work lock
(core/device_work_lock.mojo, inside member_call / function_call_body) -> a
family registry lock (core/registry_lock.mojo, a leaf). The
core never takes this lock below a device-work take, and never on a host
split's task: the take sites are only the public entries, which no member
code and no split task calls. A holder never changes its GIL state (the core
touches no Python; ctypes released the GIL before the C call), so a Python
waiter never blocks a holder.

COST (AGENTS.md "No refactor adds cost on a hot path"):
  * nothing per element, per row, per iteration or inside any kernel: one
    take and one give per public call, at its entry;
  * a GIL_FREE kind's call: one AND and one compare, inlined (the adapters
    paid the same bit test, once at construction, then a None test per call);
  * an uncontended take: one relaxed load (the owner word: re-entry), one
    `pthread_self`, ONE atomic operation (the uncontended pthread_mutex_lock
    compare-exchange), one relaxed store; the give: one relaxed store and the
    mutex release. No lookup: the address was resolved once per state or per
    function plan; only the once-per-load, once-per-verify and
    once-per-meta-construction sites look the slot up (one named-slot fetch,
    as every construction already pays for the state table);
  * no lock is held where the adapters released one: every site above held
    the adapter's process lock for exactly the same C call before (the meta
    construction and construct-fit sites are the header's own rule, which
    the adapters had not applied).

Serial by nature: what it guards is the untraced process-wide host state of
the kinds without MEMBER_GIL_FREE; each such kind leaves this lock when its
trace earns the bit.
"""
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from core.shared_slot import SharedSlot

#: MOJOLEARN_GIL_FREE (capi/mojolearn_core.h; core/member_abi.mojo MEMBER_GIL_FREE, 2^28): a kind or function whose
#: calls may run on several threads at once takes nothing here. Mirrored, not imported, so this module stays a leaf
#: (core/member_state_table.mojo and core/function_call.mojo import it); the native check asserts the two agree.
comptime PROCESS_LOCK_GIL_FREE = 268435456
#: MEMBER_STATE_LOCKED (core/member_abi.mojo, 2^37; lane core10, wave 6 item 5): a kind whose calls run OFF the process
#: lock under its STATE'S OWN core lock (`MemberStateEntry.state_lock`), with MEMBER_GIL_FREE: a kind whose calls may
#: read or write another state NAMED in the call (two-state calls: a Sequential container given another Sequential, a
#: fit given a BatchSource, a Generator given a Session's tensors). Module note "TWO-STATE CALLS". Mirrored, not imported
comptime PROCESS_LOCK_STATE_LOCKED = 137438953472
#: the words of one STATE lock (`state_lock_init`): the same record as the process lock (owner, depth, mutex)
comptime STATE_LOCK_WORDS = 24

# TWO-STATE CALLS (lane core10, wave 6 item 5; the design is in ~/mojolearn-evidence/briefs-20261209/core10-RESULT.md
# "Item 5"). A kind with MEMBER_GIL_FREE | MEMBER_STATE_LOCKED takes, at its public C entry:
#   * a call that names NO other state: its own state's lock only (`ProcessLockHold(at, mask, state_at)`); two such
#     calls on two states run at once, two on one state are serialised (the adapter's per-state lock already does it);
#   * a call that names other states (ESTIMATOR / ESTIMATOR_LIST / TENSORS / TREE values): the PROCESS lock first,
#     then every named state's own lock (its receiver's included) in ascending handle order (`StateLocksHold`).
# DEADLOCK-FREE: a one-state call holds exactly one state lock and waits for nothing after it but the device-work lock
# (level 3, below every state lock); every multi-lock holder holds the process lock first, so at most one thread holds
# more than one state lock at a time, and it takes them in one order. A state reached INDIRECTLY (a handle kept inside
# another state: a LayerNorm's session, an optimizer's schedule) is never locked by its reader, so a kind that is read
# that way, or reads that way, keeps the process lock (no STATE_LOCKED bit): the design's list.

#: The record's words: the owner (pthread_self of the holder, 0 free) and the owner's nested levels, a cache line
#: apart from the mutex, which takes the next 16 words (128 bytes: pthread_mutex_t is 40 bytes on Linux x86_64, 48 on
#: Linux aarch64, 64 on macOS; 8-byte alignment suffices on all three).
comptime _OWNER = 0
comptime _DEPTH = 1
comptime _MUTEX_AT = 8
comptime _MUTEX_WORDS = 16
comptime _WORDS = _MUTEX_AT + _MUTEX_WORDS

comptime _Words = MutPointer[Int64, MutUntrackedOrigin]


struct ProcessLockTable(Defaultable, Movable):
    #: every word of the record (module note); sized once, never resized, so its address (and the mutex inside it)
    #: never moves for the life of the process
    var words: List[Int64]

    def __init__(out self):
        # core/shared_slot.mojo FIRST CREATION: this may run more than once, concurrently, and a loser's value is
        # destroyed. It builds only its own value: a zeroed buffer and the default mutex inside it (a loser's mutex was
        # never locked and holds no resource on Linux or macOS, so dropping its buffer leaks nothing).
        self.words = List[Int64](length=_WORDS, fill=Int64(0))
        _ = external_call["pthread_mutex_init", c_int](Int(self.words.unsafe_ptr()) + _MUTEX_AT * 8, 0)


# V1 (lane lock-core, 2026-12-09). Bump the name's V<n> and the version together on any change of the record's words.
comptime _PROCESS_LOCK = SharedSlot[ProcessLockTable, "MojolearnProcessLockV1", 1]


def process_lock_at() raises -> Int:
    """The address of the process lock (one named-slot fetch): resolve it ONCE where a state or a function plan is
    made and keep it (`MemberStateEntry.process_lock`, `FunctionPlan.process_lock`); the once-per-load,
    once-per-verify and once-per-meta-construction sites call it directly."""
    var slot = _PROCESS_LOCK.get_or_create_ptr()
    return Int(slot[].words.unsafe_ptr())


def process_lock_for(mask: Int) raises -> Int:
    """The address a state or function keeps for its calls: 0 when `mask` carries MOJOLEARN_GIL_FREE (its calls take
    nothing), else `process_lock_at()`. For a value fixed for the holder's life (a function plan's flags). A state
    keeps the address whatever its mask (`process_lock_at`) and passes its LIVE mask to `ProcessLockHold`, because
    set_params may change its kind."""
    if (mask & PROCESS_LOCK_GIL_FREE) != 0:
        return 0
    return process_lock_at()


@always_inline
def _me() -> Int64:
    # pthread_t is an unsigned long on Linux and a pointer on macOS: a nonzero word that identifies the live calling
    # thread (core/device_work_lock.mojo, core/device_plan.mojo)
    return Int64(Int(external_call["pthread_self", UInt]()))


@always_inline
def process_lock_take(at: Int) -> Int:
    """Take the process lock at `at` (0: nothing, one compare, inlined) and answer the token `process_lock_give`
    takes (0: nothing taken). Re-entrant on the owning thread. Blocks (no spin) while another thread holds it."""
    if at == 0:
        return 0
    return _take(at)


@always_inline
def process_lock_state(at: Int, mask: Int) -> Int:
    """`process_lock_take` for a call that names a state: nothing when the state's kind carries MOJOLEARN_GIL_FREE
    (`mask`: its record's live capability mask) or `at` is 0; else the lock. One AND and one compare, inlined."""
    if at == 0 or (mask & PROCESS_LOCK_GIL_FREE) != 0:
        return 0
    return _take(at)


@always_inline
def process_lock_state_own(at: Int, mask: Int, state_at: Int) -> Int:
    """`process_lock_state` for a state that has its own core lock `state_at` (lane core10, item 5): the process lock for
    a kind without MOJOLEARN_GIL_FREE; the STATE's lock for a GIL_FREE kind with MEMBER_STATE_LOCKED (a call naming no
    other state); nothing for any other GIL_FREE kind. One more AND for a GIL_FREE kind, inlined."""
    if at != 0 and (mask & PROCESS_LOCK_GIL_FREE) == 0:
        return _take(at)
    if state_at != 0 and (mask & PROCESS_LOCK_STATE_LOCKED) != 0:
        return _take(state_at)
    return 0


def state_lock_init(words: List[Int64]):
    """One state's own lock (lane core10, item 5): `words` STATE_LOCK_WORDS zeroed words whose buffer never moves
    (the state table slot keeps it for the slot's life); its mutex initialised here. Once per table slot."""
    comptime assert STATE_LOCK_WORDS == _WORDS, "a state lock is the process lock's record"
    _ = external_call["pthread_mutex_init", c_int](Int(words.unsafe_ptr()) + _MUTEX_AT * 8, 0)


def _take(at: Int) -> Int:
    var words = _Words(unsafe_from_address=at)
    var me = _me()
    # only this thread ever stores `me` into the owner word (and clears it before it unlocks), so reading `me` here
    # means this thread holds the lock: one more level, no atomic read-modify-write
    if Atomic.load[ordering=Ordering.RELAXED](words + _OWNER) == me:
        words[_DEPTH] = words[_DEPTH] + 1
        return at + 1  # an odd token: a nested level (the record is 8-byte aligned)
    _ = external_call["pthread_mutex_lock", c_int](at + _MUTEX_AT * 8)
    Atomic.store[ordering=Ordering.RELAXED](words + _OWNER, me)
    return at


@always_inline
def process_lock_give(token: Int):
    """Give back what `process_lock_take` / `process_lock_state` answered (0: nothing, one compare, inlined). A nested
    level drops one level; the outermost frees the lock."""
    if token == 0:
        return
    _give(token)


def _give(token: Int):
    if (token & 1) != 0:
        var nested = _Words(unsafe_from_address=token - 1)
        nested[_DEPTH] = nested[_DEPTH] - 1
        return
    var words = _Words(unsafe_from_address=token)
    Atomic.store[ordering=Ordering.RELAXED](words + _OWNER, Int64(0))
    _ = external_call["pthread_mutex_unlock", c_int](token + _MUTEX_AT * 8)


def process_lock_owned(at: Int) -> Bool:
    """True when the calling thread holds the process lock at `at` (for the checks; 0: False)."""
    if at == 0:
        return False
    return Atomic.load[ordering=Ordering.RELAXED](_Words(unsafe_from_address=at) + _OWNER) == _me()


def process_lock_depth(at: Int) -> Int:
    """The owner's nested levels beyond the first (for the checks: 0 after every give of a balanced call; read it only
    on the owning thread)."""
    if at == 0:
        return 0
    return Int(_Words(unsafe_from_address=at)[_DEPTH])


def process_lock_if(needed: Bool) raises -> Int:
    """The address for a `ProcessLockHold` / `ProcessLockScope` at a site that decides by one test (module note: a
    META construction): `process_lock_at()` when `needed`, else 0 (nothing looked up, nothing taken). Once per such
    call."""
    if not needed:
        return 0
    return process_lock_at()


struct ProcessLockHold(Movable):
    """The process lock held from construction to `give()` (or to its destruction on a raising path). Name it again
    AFTER the work (`hold.give()`): Mojo destroys a value at its last named use, so a hold never named again would be
    given back at once (AGENTS.md part 6)."""

    var token: Int
    #: lane core10 (item 5, TWO-STATE CALLS): the state locks a call naming several states took after the process lock,
    #: in ascending handle order (`add_state`); empty (no heap) for every other call
    var extra: List[Int]

    @always_inline
    def __init__(out self, at: Int):
        """Take the lock at `at` (0: nothing): a load, a function call, the verify."""
        self.token = process_lock_take(at)
        self.extra = List[Int]()

    @always_inline
    def __init__(out self, at: Int, mask: Int):
        """Take the lock at `at` for a call that names a state whose live capability mask is `mask` (nothing for a
        MOJOLEARN_GIL_FREE kind)."""
        self.token = process_lock_state(at, mask)
        self.extra = List[Int]()

    @always_inline
    def __init__(out self, at: Int, mask: Int, state_at: Int):
        """Take the lock a call naming ONE state needs (lane core10, item 5: `process_lock_state_own`): the process lock,
        or that state's own lock (`state_at`) for a MEMBER_STATE_LOCKED kind, or nothing."""
        self.token = process_lock_state_own(at, mask, state_at)
        self.extra = List[Int]()

    def add_state(mut self, state_at: Int):
        """One more state's own lock (lane core10, item 5), taken AFTER the process lock this hold took and after the
        states of lower handles (the caller's order). 0: nothing. Re-entrant for a state named twice."""
        if state_at != 0:
            self.extra.append(_take(state_at))

    @always_inline
    def give(mut self):
        for k in range(len(self.extra) - 1, -1, -1):  # small-loop(the state locks of a two-state call: a few)
            process_lock_give(self.extra[k])
        self.extra = List[Int]()
        process_lock_give(self.token)
        self.token = 0

    @always_inline
    def __del__(deinit self):
        for k in range(len(self.extra) - 1, -1, -1):  # small-loop(the state locks of a two-state call: a few)
            process_lock_give(self.extra[k])
        process_lock_give(self.token)


struct ProcessLockScope(Movable):
    """The process lock held for a `with` block: `with ProcessLockScope(entry[].process_lock, entry[].record.mask):`
    around the rest of an entry's body. Every exit of the block gives it back (a `return` inside it, the end of the
    block, a raise), so an entry with several returns needs no `give()` before each one (a `ProcessLockHold` that is
    not named again on a path is given back at that path's branch point, before the work on it: Mojo's ASAP
    destruction). The form of the old package's `DeviceWorkReleased` (both `__exit__` forms and a `__del__` for a path
    that left without `__exit__`)."""

    var at: Int
    var mask: Int
    #: what the take answered (0: nothing taken, or not entered yet / already left)
    var token: Int
    #: lane core10 (item 5): the state's own core lock (0 none)
    var state_at: Int

    @always_inline
    def __init__(out self, at: Int):
        """A scope that takes the lock at `at` (0: nothing): a load, the verify, a META construction."""
        self.at = at
        self.mask = 0
        self.token = 0
        self.state_at = 0

    @always_inline
    def __init__(out self, at: Int, mask: Int):
        """A scope for a call that names a state whose live capability mask is `mask` (nothing for a GIL_FREE kind)."""
        self.at = at
        self.mask = mask
        self.token = 0
        self.state_at = 0

    @always_inline
    def __init__(out self, at: Int, mask: Int, state_at: Int):
        """A scope for a call that names ONE state with its own core lock `state_at` (lane core10, item 5)."""
        self.at = at
        self.mask = mask
        self.token = 0
        self.state_at = state_at

    @always_inline
    def __enter__(mut self):
        self.token = process_lock_state_own(self.at, self.mask, self.state_at)

    @always_inline
    def _leave(mut self):
        process_lock_give(self.token)
        self.token = 0

    @always_inline
    def __exit__(mut self):
        self._leave()

    def __exit__(mut self, error: Error) raises -> Bool:
        self._leave()
        return False

    @always_inline
    def __del__(deinit self):
        process_lock_give(self.token)
