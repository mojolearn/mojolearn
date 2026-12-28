# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MEMBER STATE STORE, written once (lane dedup-core, 2026-12-10).

Every `*_member.mojo` carried its own copy of one process: a process-wide store (a `SharedSlot`) of chunked slots,
a free list, a lock word, `_mint` (a new handle), `_lookup` (the live slot of a handle, or its release) and
`_slot_address`. The copies differed in the state type, the slot's name and version and the refusal words' family
name only (design: ~/mojolearn-evidence/briefs-20261210/dedup-core-STORE-DESIGN.md). This is that process once,
generic over the state:

    comptime _STORE = <this struct> of (the state type, "Mojolearn<Family>MemberStoreV<n>", n, "<family word>")
    call[].state = _STORE.mint(state^)          # NEW: the state is built by the family, outside the lock
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    _ = _STORE.release(call[].state)            # FREE: the state comes back and is dropped after the unlock

THE CELL. A slot is `MemberStoreCell[S]`: the store's own words (`generation`, `live`) and the family's state. The
family's state struct carries no store words; `lookup` hands out the address of the cell's `state`. A chunk is a
List of `chunk` cells allocated once and never grown, so an address stays valid after the lock is released (as
before).

THE HANDLE. `generation * span + index + 1` (as before): a released handle, a handle of another store or a
made-up integer is refused with the NotFittedError words every member used; a reused index carries a raised
generation, so a stale handle never reads its successor.

THE LOCK. `synchronization` word 0, `shared_slot_lock` (as before). `mint` and `release` take it for the
bookkeeping only. `release` swaps the state out under the lock and returns it, so its lists, heap records and
leases are freed by the caller AFTER the unlock (core lane concurrency's rule for the LM store, now every store's).

COST. `lookup` is what each member's `_lookup` was: one `get_or_create_ptr`, the lock, three compares, the
address arithmetic; once per member call, never per row, step, tree or token. The struct is generic (monomorphized
per family): no indirection, no table, no new seam.

THE SLOT RULE. The `SharedSlot` is declared here, but its name and version are the family's parameters: a change
of the family's state type (or of the cell / table below) bumps that family's name `V<n>` and version together.
tools/ops/check_hand_numbers.py hashes such a slot per instantiation site (the family's file, the table's layout
and the state's), so each family keeps its own row.

TWO BINARIES. A family compiled into a host and a device image instantiates this per image; the stores are
distinct process slots only if the names differ (each family's name says its column where it did before).
"""
from std.sys.info import size_of
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

#: the cells per chunk and the handle's index span most stores used (a family that used others passes its own)
comptime MEMBER_STORE_CHUNK = 256
comptime MEMBER_STORE_INDEX_SPAN = 16777216
comptime _GONE = "NotFittedError: this estimator's handle was freed or never created"
#: the store's refusal of a released, foreign or made-up handle (lookup / release), for a family that skips only that
#: refusal (a FREE that looked its handle up and lost a race to a concurrent FREE of it) and lets any other error out
comptime MEMBER_STORE_GONE = _GONE


struct MemberStoreCell[S: Movable & Defaultable & Deinitable](Movable, Defaultable):
    """One slot: the store's words and the family's state. Movable only (lane stores-rest, 2026-12-11): a state need
    not be copyable (training/optim_member.mojo's holds a List of non-copyable step calls); a chunk is filled by
    building each cell (`_new_chunk`), never by copying one."""

    var generation: Int
    var live: Bool
    var state: Self.S

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.state = Self.S()


def _new_chunk[S: Movable & Defaultable & Deinitable](chunk: Int) -> List[MemberStoreCell[S]]:
    """A chunk of `chunk` empty cells, allocated once at its full size and never grown (so a cell's address outlives
    the lock). Once per `chunk` states."""
    var cells = List[MemberStoreCell[S]](capacity=chunk)
    for _ in range(chunk):  # small-loop(one chunk's empty cells, once per chunk of states)
        cells.append(MemberStoreCell[S]())
    return cells^


struct MemberStoreTable[S: Movable & Defaultable & Deinitable](Defaultable, Movable):
    """The process slot's value: the lock words, the chunks, the free list and the cells handed out."""

    var synchronization: List[Int64]
    var chunks: List[List[MemberStoreCell[Self.S]]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[MemberStoreCell[Self.S]]]()
        self.free = List[Int]()
        self.count = 0


@fieldwise_init
struct MemberStoreHold(ImplicitlyCopyable, Movable):
    """A handle tested under its store's lock, the lock still held (`MemberStore.hold`): `state` the live state's
    address, 0 when the handle names none. The holder calls `unlock()` once, in a `finally`."""

    var state: Int
    var lock: MutPointer[Int64, MutUntrackedOrigin]

    def unlock(self):
        shared_slot_unlock(self.lock)


struct MemberStore[S: Movable & Defaultable & Deinitable, name: StaticString, version: Int,
                   what: StaticString, chunk: Int = MEMBER_STORE_CHUNK, span: Int = MEMBER_STORE_INDEX_SPAN,
                   gone: StaticString = _GONE]:
    """A family's member state store: `S` its state, `name` / `version` its process slot (THE SLOT RULE), `what`
    the family word of the too-many refusal, `chunk` / `span` the chunk size and handle span, `gone` the refusal
    of a released, foreign or made-up handle (the shared NotFittedError words; a family whose public refusal is
    pinned in its own words passes them: xtrees/import_member.mojo, "this ImportedTreeModel has been closed")."""

    comptime SLOT = SharedSlot[MemberStoreTable[Self.S], Self.name, Self.version]
    comptime _CellPtr = MutPointer[MemberStoreCell[Self.S], MutUntrackedOrigin]

    @staticmethod
    @always_inline
    def _cell_address(chunk_address: Int, index: Int) -> Int:
        return chunk_address + (index % Self.chunk) * size_of[MemberStoreCell[Self.S]]()

    @staticmethod
    def mint(var state: Self.S) raises -> Int:
        """A new handle holding `state` (built by the caller, outside the lock)."""
        var store = Self.SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var index = -1
            if len(store[].free) > 0:
                index = store[].free.pop()
            else:
                if store[].count >= Self.span - 1:
                    raise Error(String("RuntimeError: mojolearn: too many live ") + String(Self.what)
                                + String(" member states"))
                if store[].count == len(store[].chunks) * Self.chunk:
                    store[].chunks.append(_new_chunk[Self.S](Self.chunk))
                index = store[].count
                store[].count += 1
            var cell = Self._CellPtr(unsafe_from_address=Self._cell_address(
                Int(store[].chunks[index // Self.chunk].unsafe_ptr()), index))
            cell[].generation += 1
            cell[].live = True
            cell[].state = state^
            return cell[].generation * Self.span + index + 1
        finally:
            shared_slot_unlock(lock)

    @staticmethod
    def lookup(handle: Int) raises -> Int:
        """The address of a live handle's state. A released handle, a handle of another store or a made-up integer
        is refused: never a stale read. Once per member call."""
        var store = Self.SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var index = handle % Self.span - 1
            if handle <= 0 or index < 0 or index >= store[].count:
                raise Error(String(Self.gone))
            var cell = Self._CellPtr(unsafe_from_address=Self._cell_address(
                Int(store[].chunks[index // Self.chunk].unsafe_ptr()), index))
            if not cell[].live or cell[].generation != handle // Self.span:
                raise Error(String(Self.gone))
            return Int(Pointer(to=cell[].state))
        finally:
            shared_slot_unlock(lock)

    @staticmethod
    @always_inline
    def state(handle: Int) raises -> MutPointer[Self.S, MutUntrackedOrigin]:
        """`lookup` as the state's own pointer: the one place its address becomes one, for a caller that would otherwise
        write the cast itself. The cell never moves; the state is live until `release`."""
        return MutPointer[Self.S, MutUntrackedOrigin](unsafe_from_address=Self.lookup(handle))

    @staticmethod
    def release(handle: Int) raises -> Self.S:
        """Release a live handle (refused as `lookup` refuses): its state is swapped out under the lock and returned,
        so the caller frees it (lists, heap records, leases) after the unlock. The cell keeps its generation."""
        var dropped = Self.S()
        var store = Self.SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var index = handle % Self.span - 1
            if handle <= 0 or index < 0 or index >= store[].count:
                raise Error(String(Self.gone))
            var cell = Self._CellPtr(unsafe_from_address=Self._cell_address(
                Int(store[].chunks[index // Self.chunk].unsafe_ptr()), index))
            if not cell[].live or cell[].generation != handle // Self.span:
                raise Error(String(Self.gone))
            cell[].live = False
            swap(cell[].state, dropped)
            store[].free.append(index)
        finally:
            shared_slot_unlock(lock)
        return dropped^

    @staticmethod
    def hold(handle: Int) raises -> MemberStoreHold:
        """`lookup` that KEEPS the store's lock (lane stores-rest): for a family step that must read or write its
        state under the same lock as the handle test (a call counted in flight, an adoption's pending flag). The
        answer's `state` is the live state's address, or 0 when `handle` names none (released, foreign, made up: the
        caller refuses in its own words); the lock is held either way and the caller ends with `unlock()` in a
        `finally`. Same cost as `lookup`: one slot fetch, one lock, the same compares."""
        var store = Self.SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        var index = handle % Self.span - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            return MemberStoreHold(0, lock)
        var cell = Self._CellPtr(unsafe_from_address=Self._cell_address(
            Int(store[].chunks[index // Self.chunk].unsafe_ptr()), index))
        if not cell[].live or cell[].generation != handle // Self.span:
            return MemberStoreHold(0, lock)
        return MemberStoreHold(Int(Pointer(to=cell[].state)), lock)

    @staticmethod
    def lock_word() raises -> MutPointer[Int64, MutUntrackedOrigin]:
        """The store's lock word, for a family step that must hold the store's lock (a first-transform race)."""
        var store = Self.SLOT.get_or_create_ptr()
        return rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())

    @staticmethod
    def store_address() raises -> Int:
        """A stable nonzero address of the store (a publisher word)."""
        return Int(Self.SLOT.get_or_create_ptr())

    @staticmethod
    def held_count() raises -> Int:
        """The cells handed out so far (live or free), read under the caller's `lock_word()` lock."""
        return Self.SLOT.get_or_create_ptr()[].count

    @staticmethod
    def live_state_at(index: Int) raises -> Int:
        """The state address of cell `index` when it is live, else 0; under the caller's `lock_word()` lock, for a
        walk over the store's states (index below `held_count()`)."""
        var store = Self.SLOT.get_or_create_ptr()
        var cell = Self._CellPtr(unsafe_from_address=Self._cell_address(
            Int(store[].chunks[index // Self.chunk].unsafe_ptr()), index))
        if not cell[].live:
            return 0
        return Int(Pointer(to=cell[].state))


# ---------------------------------------------------------------- THE LOCK-FREE FORM (lane stores-rest, 2026-12-11)
#
# A family whose every call (a decode step's session lookup, a block forward) must not take the store's lock reads its
# state through a table of chunk addresses sized ONCE at the store's creation and never grown: the slot index picks
# the chunk word, the cell is compared by generation, no lock (core/member_state_table.mojo's form, the C states'
# table). The price is a fixed bound, `chunk_limit * chunk` live states at once. `mint` and `release` take the lock as
# the locked form's do (release refuses under it, swaps the state out and the caller frees it after the unlock).
# `generations` > 0 wraps a cell's generation to 1 at that count, so a handle stays below `generations * span` (the
# NN block's 2^28 * 2^24 = 2^52: exact as a float64 option word). Using a state concurrently with its free stays the
# caller's contract, as in the locked form.


struct MemberStoreFixedTable[S: Movable & Defaultable & Deinitable, chunk_limit: Int](Defaultable, Movable):
    """The lock-free form's process slot value: the lock words, the chunks, the chunk address table (sized once), the
    free list and the cells handed out."""

    var synchronization: List[Int64]
    var chunks: List[List[MemberStoreCell[Self.S]]]
    var addresses: List[Int]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race; `addresses` is sized here once and never
        # grows, so a reader indexes it with no lock.
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[MemberStoreCell[Self.S]]]()
        self.addresses = List[Int](length=Self.chunk_limit, fill=0)
        self.free = List[Int]()
        self.count = 0


struct MemberStoreFixed[S: Movable & Defaultable & Deinitable, name: StaticString, version: Int,
                        what: StaticString, chunk_limit: Int, chunk: Int = MEMBER_STORE_CHUNK,
                        span: Int = MEMBER_STORE_INDEX_SPAN, generations: Int = 0, gone: StaticString = _GONE]:
    """A family's member state store read with NO lock (section note): `S`, `name` / `version` (THE SLOT RULE),
    `what`, `chunk`, `span` and `gone` as `MemberStore`'s; `chunk_limit` the chunk words fixed at creation;
    `generations` the generation wrap (0: none)."""

    comptime SLOT = SharedSlot[MemberStoreFixedTable[Self.S, Self.chunk_limit], Self.name, Self.version]
    comptime _CellPtr = MutPointer[MemberStoreCell[Self.S], MutUntrackedOrigin]

    @staticmethod
    @always_inline
    def _cell_address(chunk_address: Int, index: Int) -> Int:
        return chunk_address + (index % Self.chunk) * size_of[MemberStoreCell[Self.S]]()

    @staticmethod
    def mint(var state: Self.S) raises -> Int:
        """A new handle holding `state` (built by the caller, outside the lock). Once per construction (locked)."""
        var store = Self.SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var index = -1
            if len(store[].free) > 0:
                index = store[].free.pop()
            else:
                if store[].count >= Self.chunk_limit * Self.chunk or store[].count >= Self.span - 1:
                    raise Error(String("RuntimeError: mojolearn: too many live ") + String(Self.what)
                                + String(" member states"))
                if store[].count == len(store[].chunks) * Self.chunk:
                    store[].chunks.append(_new_chunk[Self.S](Self.chunk))
                    # the new chunk's buffer never moves (never grown); its address is published here
                    var last = len(store[].chunks) - 1
                    store[].addresses[last] = Int(store[].chunks[last].unsafe_ptr())
                index = store[].count
                store[].count += 1
            var cell = Self._CellPtr(unsafe_from_address=Self._cell_address(store[].addresses[index // Self.chunk],
                                                                            index))
            var generation = cell[].generation + 1
            comptime if Self.generations > 0:
                if generation >= Self.generations:
                    generation = 1
            cell[].generation = generation
            cell[].live = True
            cell[].state = state^
            return generation * Self.span + index + 1
        finally:
            shared_slot_unlock(lock)

    @staticmethod
    def lookup(handle: Int) raises -> Int:
        """The address of a live handle's state, with NO lock (the chunk words never move); a released, foreign or
        made-up handle is refused, never a stale read. Every call."""
        var index = handle % Self.span - 1
        if handle <= 0 or index < 0 or index >= Self.chunk_limit * Self.chunk:
            raise Error(String(Self.gone))
        var store = Self.SLOT.get_or_create_ptr()
        var base = store[].addresses.unsafe_ptr()[unsafe_offset=index // Self.chunk]
        if base == 0:
            raise Error(String(Self.gone))
        var cell = Self._CellPtr(unsafe_from_address=Self._cell_address(base, index))
        if not cell[].live or cell[].generation != handle // Self.span:
            raise Error(String(Self.gone))
        return Int(Pointer(to=cell[].state))

    @staticmethod
    @always_inline
    def state(handle: Int) raises -> MutPointer[Self.S, MutUntrackedOrigin]:
        """`lookup` as the state's own pointer (`MemberStore.state`)."""
        return MutPointer[Self.S, MutUntrackedOrigin](unsafe_from_address=Self.lookup(handle))

    @staticmethod
    def release(handle: Int) raises -> Self.S:
        """Release a live handle, tested again UNDER the lock (two frees of one handle never both free it; the
        second is refused as `lookup` refuses): its state is swapped out and returned, freed by the caller after the
        unlock. The cell keeps its generation."""
        var dropped = Self.S()
        var store = Self.SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var index = handle % Self.span - 1
            if handle <= 0 or index < 0 or index >= store[].count:
                raise Error(String(Self.gone))
            var cell = Self._CellPtr(unsafe_from_address=Self._cell_address(store[].addresses[index // Self.chunk],
                                                                            index))
            if not cell[].live or cell[].generation != handle // Self.span:
                raise Error(String(Self.gone))
            cell[].live = False
            swap(cell[].state, dropped)
            store[].free.append(index)
        finally:
            shared_slot_unlock(lock)
        return dropped^
