# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""splu's RESULT AS THE FACTORIZATION A CALLER HOLDS (lane w1437). splu_solve orders the rows of both triangles by level at every call:
a pass over the entries on the host, rounds of launches with their waits on a GPU. A caller who solves many times says so: splu_solve's
`factor` is the RESULT handle splu, spilu or factorized answered (as linalg.lu_solve's lu_and_piv is lu_factor's). The first solve given
it makes the plan (decomposition/sparse_square_run.mojo `FactorPlan`) and leaves it in the RESULT; the next ones use it.

WHAT IS KEPT, AND WHEN: nothing until a caller gives the handle. The RESULT owns one empty holder from its mint (`factor_attached`: a few
words), and the plans in it, one for A and one for its transpose, each from the first solve that asks for it, go when the RESULT does
(mojolearn_result_free; in Python when the SuperLU object and its arrays are gone). No plan is a process's: two factorizations have two
holders, and a call without the handle reads and writes none.

WHAT IS TESTED A CALL: the order of L and U and how many entries each has (`FactorHolder.of`), a few integers. Not their numbers: the
caller who passes the handle says these are its fields.

TWO THREADS: a plan is taken OUT of its holder while a call uses it (`taken`, `given`, under the holder's lock word, never across device
work), so none is shared: the second finds none, makes its own, and the last to finish leaves its own. Freeing the RESULT while a call
uses it is the caller's error, as for every RESULT.

A RESULT of another library (the other column, or the other numeric mode) has no holder of this name: refused in words."""
from std.memory.alloc import unsafe_alloc

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.entry_table import EntryRef
from core.fn_entry_kit import FnIntPtr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import result_at, result_device, result_field, result_hold_device
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from decomposition.sparse_square_run import FactorPlan
from decomposition.structured_run import st_wait

#: the one operation of `factor_free_v1` (no function table names it: a RESULT's release alone calls it)
comptime FACTOR_FREE = 0


struct FactorHolder[DEVICE: Bool](Movable):
    """What a factorization's RESULT owns: its counts, and the plans of the solves given it."""
    var lock: List[Int64]
    var n: Int
    var low_entries: Int
    var up_entries: Int
    #: of A, and of its transpose: none or one
    var plain: List[FactorPlan[Self.DEVICE]]
    var turned: List[FactorPlan[Self.DEVICE]]

    def __init__(out self, n: Int, low_entries: Int, up_entries: Int):
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.n = n
        self.low_entries = low_entries
        self.up_entries = up_entries
        self.plain = List[FactorPlan[Self.DEVICE]]()
        self.turned = List[FactorPlan[Self.DEVICE]]()

    def of(self, n: Int, low_entries: Int, up_entries: Int) -> Bool:
        """L and U may be this factorization's: their order, and the entries they hold (-1: a dense array, which does not say)."""
        return (self.n == n and (low_entries < 0 or low_entries == self.low_entries)
                and (up_entries < 0 or up_entries == self.up_entries))

    def exchanged(mut self, turned: Bool, mut held: List[FactorPlan[Self.DEVICE]]):
        """`held` and the holder's plan for this direction change places, under the lock."""
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](self.lock.unsafe_ptr())
        shared_slot_lock(word)
        if turned:
            swap(self.turned, held)
        else:
            swap(self.plain, held)
        shared_slot_unlock(word)


comptime _HolderPtr[DEVICE: Bool] = MutPointer[FactorHolder[DEVICE], MutUntrackedOrigin]


def _holder_name[DEVICE: Bool]() -> String:
    """The name a RESULT knows its holder by: this column's and this numeric mode's."""
    return (String("splu plan, GPU, ") if DEVICE else String("splu plan, CPU, ")) + (
        "identical" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "fast")


def factor_attached[DEVICE: Bool](handle: Int) raises:
    """The RESULT `handle` of splu, spilu or factorized, just minted, owns an empty holder, which `factor_free_v1` frees."""
    var r = result_at(handle)
    var made = FactorHolder[DEVICE](r[].arrays[result_field(r, "perm_r")].rows, r[].arrays[result_field(r, "L.indices")].rows,
                                    r[].arrays[result_field(r, "U.indices")].rows)
    # (nothing below raises: `handle` is live and has just been read, so the memory taken here always has an owner)
    var owner = unsafe_alloc[FactorHolder[DEVICE]](1)
    owner.unsafe_write(made^)
    result_hold_device(handle, _holder_name[DEVICE](), EntryRef(factor_free_v1[DEVICE], 0), FACTOR_FREE, Int(owner))


def factor_freed[DEVICE: Bool](address: Int) raises:
    """The holder at `address` and its plans, as the RESULT that owns it ends. Every call waited for its launches before it gave its
    plan back; the wait here is for one that failed."""
    var owner = _HolderPtr[DEVICE](unsafe_from_address=address)
    var hold = DeviceWorkHold(device_work_entry() if DEVICE else 0)  # (a RESULT is freed on any thread)
    try:
        if len(owner[].plain) + len(owner[].turned) > 0:
            st_wait[DEVICE]()
    finally:
        owner.unsafe_deinit_pointee()
        owner.unsafe_free()
    hold.give()


def factor_free_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                 result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """What a RESULT calls once as it ends (core/result_store.mojo `result_drop`), with the holder's address as its one integer. A
    function of its own: the entry that mints the RESULT can not name itself (the compiler refuses a generic function that does)."""
    try:
        if operation != FACTOR_FREE or np != 1 or pp == 0:
            raise Error("RuntimeError: mojolearn.sparse.linalg factorization release: the request layout differs")
        factor_freed[DEVICE](FnIntPtr(unsafe_from_address=pp)[])
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def factor_holder[DEVICE: Bool](handle: Int, n: Int, low_entries: Int, up_entries: Int) raises -> Int:
    """The address of the holder in the factorization `handle`, for factors of this order and these entries. Once a call."""
    var address = -1
    try:
        address = result_device(result_at(handle), _holder_name[DEVICE]())
    except:
        pass  # (a handle that is no live RESULT: the words below)
    if address == -1:
        raise Error("TypeError: mojolearn.sparse.linalg.splu_solve: factor is not what splu, spilu or factorized of this library answered")
    if not _HolderPtr[DEVICE](unsafe_from_address=address)[].of(n, low_entries, up_entries):
        raise Error("ValueError: mojolearn.sparse.linalg.splu_solve: L and U are not the ones of factor: their shape or their count of "
            + "entries differs")
    return address


def factor_taken[DEVICE: Bool](address: Int, turned: Bool) -> List[FactorPlan[DEVICE]]:
    """The holder's plan for this direction, out of its place; none when no solve made it yet, or another thread has it."""
    var held = List[FactorPlan[DEVICE]]()
    _HolderPtr[DEVICE](unsafe_from_address=address)[].exchanged(turned, held)
    return held^


def factor_given[DEVICE: Bool](address: Int, turned: Bool, var held: List[FactorPlan[DEVICE]]):
    """The plan back in its place; the caller has waited for its launches. (One another thread left there meanwhile goes here.)"""
    _HolderPtr[DEVICE](unsafe_from_address=address)[].exchanged(turned, held)
