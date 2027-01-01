# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LAST FACTORIZATION splu_solve WAS GIVEN, KEPT FOR THE NEXT CALL (lane w1437). splu answers its factors as arrays, and every
splu_solve orders the rows of both triangles by level again: a pass over the entries on the host, rounds of launches with their
waits on a GPU. A program that factors once and solves many times gives the same arrays each time. So the plan of the last call
(decomposition/sparse_square_run.mojo `FactorPlan`) stays, with the very arrays it was made of.

WHEN IT SERVES: L, U, perm_r, perm_c, every word of them, and the direction ('N', or 'T' and 'H') are the last call's, and on a GPU
the context is. The words are compared, all of them, and never a hash or an address: an array the caller changed in place, or a new
one at an old address, is another factorization. The compare stops at the first difference of a task, and at once for another order
or count of entries; it is one parallel pass over arrays the admission has just read, where the plan takes many. What it saves
besides: the test that L and U are triangles, which these words have passed.

WHY NOT A HANDLE among splu's outputs and splu_solve's parameters (the other design, ~ linalg.lu_solve's): every language's record of
the factorization would have to own it, and factors made elsewhere, or read from a file, would have none.

WHAT IT HOLDS, and no more: one factorization a column of the library (the host's and the GPU's), of at most KEPT_ENTRIES entries;
a larger one is not kept. It is taken OUT of its place while a call uses it, so two threads never share one: the second finds none and
makes its own, and the last to finish leaves its own behind. Nothing of a caller's memory is referenced: the arrays are this file's
copies, the admitted matrices moved here.

STATE: the named slot below. The libraries of one process that have the same column and numeric mode share it; each word of it is
plain host memory or a buffer of the process' one context, which the key names."""
from core.ctx_key import ctx_cache_key
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.neural_context import process_ctx
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from decomposition.sparse_matrix64 import SpCsr, SpI32, sp_tasks
from decomposition.sparse_square_run import FactorPlan
from decomposition.structured_run import StWords
from decomposition.tridiag_fn_run import TD_CTX_SLOT

#: the entries of L and U together that are kept between calls: 8 M, 96 MB of host memory and as much of the device's. A cost of
#: memory a caller did not ask for, so it is small beside what factoring such a matrix took; past it every call makes its plan, as before
comptime KEPT_ENTRIES = 1 << 23


struct KeptFactor[DEVICE: Bool](Movable):
    """One factorization and its plan."""
    var low: SpCsr
    var up: SpCsr
    var perm_r: SpI32
    var perm_c: SpI32
    var turned: Bool
    var key: Int  # the context of the plan's buffers (0: the host)
    var plan: FactorPlan[Self.DEVICE]

    def __init__(out self, var low: SpCsr, var up: SpCsr, var perm_r: SpI32, var perm_c: SpI32, turned: Bool) raises:
        """Of triangles that are right. Waits."""
        self.plan = FactorPlan[Self.DEVICE](low, up, perm_r, perm_c, turned)
        self.low = low^
        self.up = up^
        self.perm_r = perm_r^
        self.perm_c = perm_c^
        self.turned = turned
        self.key = _context_key[Self.DEVICE]()

    def of(self, low: SpCsr, up: SpCsr, perm_r: SpI32, perm_c: SpI32, turned: Bool) raises -> Bool:
        """This is the factorization, word for word, for this direction and context."""
        var n = low.rows
        if (self.turned != turned or self.low.rows != n or self.low.nnz() != low.nnz() or self.up.nnz() != up.nnz()
                or self.key != _context_key[Self.DEVICE]()):
            return False
        return (_same(self.perm_r, perm_r, n) and _same(self.perm_c, perm_c, n) and _same(self.low.ptr, low.ptr, n + 1)
            and _same(self.up.ptr, up.ptr, n + 1) and _same(self.low.idx, low.idx, low.nnz())
            and _same(self.up.idx, up.idx, up.nnz()) and _same(self.low.val, low.val, low.nnz())
            and _same(self.up.val, up.val, up.nnz()))


def _context_key[DEVICE: Bool]() raises -> Int:
    comptime if DEVICE:
        return ctx_cache_key(process_ctx[TD_CTX_SLOT]())
    return 0


def _same[T: DType](a: StWords[T, False], b: StWords[T, False], count: Int) -> Bool:
    """The first `count` words of two lists are the same, as whole numbers."""
    var tasks = sp_tasks(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var other = List[Bool](length=tasks, fill=False)

    def part(t: Int) {mut other, imm a, imm b, imm count, imm chunk}:
        for k in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's words
            if a.host[k] != b.host[k]:
                other[t] = True
                return

    host_parallelize(part, tasks)
    for t in range(tasks):  # small-loop(the tasks' answers)
        if other[t]:
            return False
    return True


struct _KeptCell[DEVICE: Bool](Defaultable, Movable):
    """The slot's value: its lock word, and the factorization kept, one or none."""
    var lock: List[Int64]
    var held: List[KeptFactor[Self.DEVICE]]

    def __init__(out self):
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.held = List[KeptFactor[Self.DEVICE]]()


comptime _HOST_NAME = (
    "MojolearnSparseKeptFactorHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnSparseKeptFactorHostFastV1"
)
comptime _DEVICE_NAME = (
    "MojolearnSparseKeptFactorDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnSparseKeptFactorDeviceFastV1"
)


struct _Keeper[DEVICE: Bool, name: StaticString]:
    """The named slot of one column."""
    comptime SLOT = SharedSlot[_KeptCell[Self.DEVICE], Self.name, 1]

    @staticmethod
    def exchanged(mut held: List[KeptFactor[Self.DEVICE]]) raises:
        """The slot's list and `held` change places, under the lock."""
        var cell = Self.SLOT.get_or_create_ptr()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](cell[].lock.unsafe_ptr())
        shared_slot_lock(word)
        swap(cell[].held, held)
        shared_slot_unlock(word)


def _exchanged[DEVICE: Bool](mut held: List[KeptFactor[DEVICE]]) raises:
    comptime if DEVICE:
        _Keeper[DEVICE, _DEVICE_NAME].exchanged(held)
    else:
        _Keeper[DEVICE, _HOST_NAME].exchanged(held)


def kept_factor_taken[DEVICE: Bool](low: SpCsr, up: SpCsr, perm_r: SpI32, perm_c: SpI32, turned: Bool) raises -> List[
    KeptFactor[DEVICE]
]:
    """The factorization kept, out of its place, where it is this one; else none, and what was kept goes (the caller's takes its
    place). Once a call."""
    var held = List[KeptFactor[DEVICE]]()
    _exchanged[DEVICE](held)
    if len(held) > 0 and not held[0].of(low, up, perm_r, perm_c, turned):
        held.clear()  # (its last call waited for its launches before it gave it back)
    return held^


def kept_factor_given[DEVICE: Bool](var used: List[KeptFactor[DEVICE]]) raises:
    """One factorization kept for the next call, unless it is large. The caller has waited for its launches. A wide block's room is
    let go, so that what stays is the factorization."""
    if len(used) != 1 or used[0].low.nnz() + used[0].up.nnz() > KEPT_ENTRIES:
        return
    if used[0].plan.z.count > KEPT_ENTRIES:
        used[0].plan.let_room_go()
    _exchanged[DEVICE](used)  # (another thread's, if it left one meanwhile, goes here, outside the lock)
