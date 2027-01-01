# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN X THAT IS NO DENSE BLOCK, BETWEEN MEMBERS (lane w1095, audit w1095a): how a composition hands a sparse matrix, or a
list of documents, on to a member that reads one, never as rows x columns words. Its FORM is the dtype word of its view,
with the sparse layout bit, so every dense-only step (a cast, a finite scan, `dense_host`) passes it by:

  FORM_CSR         core/member_abi.mojo MEMBER_CAN_X_CSR: `x.data` the address of the block [starts, columns, values,
                   entries], each row's columns ascending and no place twice (`SummedRows` where X is admitted). The three
                   arrays are host words (int32, int32, float32), or, below 0, THE FOLD X WORDS of three hand-off slots
                   (`CsrSlots`), for a member that reads that operation's X on the device (MEMBER_DEVICE_X_FIT, _PREDICT).
  FORM_DOCUMENTS   MEMBER_X_DOCUMENTS: one text a row, `x.data` the address of the block [addresses, byte counts], two
                   lists of Int words; the texts are UTF-8 bytes where the caller has them. x.cols is 1.

  member_csr_view, member_csr_mark, member_documents_view, member_laid_view    the views and MEMBER_X_CSR
  CsrRows          THE ROW GATHER of a sparse operand on the host
  CsrSlots         a block in slots: put there once, its rows gathered there, or left there by the step that made it
  DocumentRows     a list of documents, or the documents a fold takes: their addresses, never their bytes
  LaidSide         one fold side of either form, gathered once and lent to every candidate
  CsrStep          a step's sparse answer as the next step's block

COST: a call of a dense X pays one bit test where a mark is asked. The host gather is two passes over the drawn rows, both
split across the host's cores; the device one sends the row numbers."""
from core.decomp_csr_impl import csr_rows_ascending
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.fold_x_word import fold_x_slot, fold_x_word
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.hostptr import f32_ptr, i32_ptr
from core.abi.abi_core import MemberCall, MemberMatrix, MEMBER_HOME_HANDOFF, MEMBER_HOME_HOST
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_U8
from core.abi.abi_sparse import MEMBER_X_CSR
from core.io.io_core import MemberHandoff, member_handoff_free, member_handoff_input, member_handoff_new
from core.io.io_inspection import member_handoff_part
from core.prep_entry_table import xp_transport_call
from core.request_words import request_int
from core.result_array import ResultArray
from core.sparse_admit import SparseCsr32, SparseDesc, SPARSE_CSR, SPARSE_LAYOUT_BIT, sparse_admit_csr32, sparse_given
from core.sparse_coo_csr_impl import sparse_coo_to_csr_summed, sparse_expand_major
from core.store_entry_table import xp_store_ref
from core.xp_dev_sparse import XP_DEV_CSR_ROWS
from std.memory import bitcast

comptime FORM_CSR = SPARSE_LAYOUT_BIT | MEMBER_F32
comptime FORM_DOCUMENTS = SPARSE_LAYOUT_BIT | MEMBER_U8
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


@always_inline
def member_laid_view(form: Int, block: Int, rows: Int, cols: Int) -> MemberMatrix:
    """The rows x cols X of the form `form` (FORM_*) whose block is at `block`."""
    return MemberMatrix(block, rows, cols, form)


@always_inline
def member_csr_view(block: Int, rows: Int, cols: Int) -> MemberMatrix:
    """The rows x cols matrix whose CSR block is at `block`."""
    return MemberMatrix(block, rows, cols, FORM_CSR)


@always_inline
def member_documents_view(block: Int, count: Int) -> MemberMatrix:
    """The `count` documents whose block is at `block`."""
    return MemberMatrix(block, count, 1, FORM_DOCUMENTS)


@always_inline
def member_documents_given(view: MemberMatrix) -> Bool:
    """`view` is a list of documents. One compare."""
    return view.dtype == FORM_DOCUMENTS


@always_inline
def member_csr_mark(mut call: MemberCall):
    """MEMBER_X_CSR on a call whose X is a CSR view; nothing for any other. One bit test."""
    if sparse_given(call.x) and not member_documents_given(call.x):
        call.flags |= MEMBER_X_CSR


struct SummedRows(Movable):
    """A CSR block with each row's columns ascending and no place stored twice, made from one that is not: so one matrix has
    one answer however it was stored (its entries in any order, a value in parts). Made once, where X is admitted
    (core/member_host_sparse.mojo), and never again by a fold, a candidate or a step. No heap for a matrix that has the form."""

    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]
    var block: List[Int]

    def __init__(out self):
        self.ptr = List[Int32]()
        self.idx = List[Int32]()
        self.val = List[Float32]()
        self.block = List[Int]()

    def of(mut self, block: Int, rows: Int, cols: Int) raises -> Int:
        """The address of the block for the host one at `block`: itself where every row's columns ascend (one parallel pass
        over the columns), else a copy whose repeated entries are added in stored order. Read while this value is alive."""
        var ptr = request_int(block, 0)
        var idx = request_int(block, 1)
        var nnz = request_int(block, 3)
        if rows < 1 or cols < 1 or nnz < 1 or csr_rows_ascending(ptr, idx, rows):
            return block
        var row_of = List[Int32](length=nnz, fill=0)
        sparse_expand_major(rows, nnz, ptr, Int(row_of.unsafe_ptr()))
        self.ptr = List[Int32](length=rows + 1, fill=0)
        self.idx = List[Int32](length=nnz, fill=0)
        self.val = List[Float32](length=nnz, fill=0)
        var kept = sparse_coo_to_csr_summed(rows, cols, nnz, Int(row_of.unsafe_ptr()), idx, request_int(block, 2),
                                            Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()),
                                            Int(self.val.unsafe_ptr()))
        _ = len(row_of)  # read through its address above
        if kept < 0:
            raise Error("mojolearn: internal error (please report it): an admitted sparse X has an entry outside its shape")
        self.block = [Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()), Int(self.val.unsafe_ptr()), kept]
        return Int(self.block.unsafe_ptr())


struct CsrRows(Movable):
    """The drawn rows of a CSR, as a CSR block of their own (none until `take`: no heap)."""

    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]
    var block: List[Int]

    def __init__(out self):
        self.ptr = List[Int32]()
        self.idx = List[Int32]()
        self.val = List[Float32]()
        self.block = List[Int]()

    def take(mut self, source: Int, index: Int, count: Int) raises -> Int:
        """The address of the block of the `count` rows of the host block at `source` that the int32 row numbers at `index`
        name, in their order, repeats allowed; each row's entries stay in stored order. Read while this value is alive."""
        self.ptr = List[Int32](length=count + 1, fill=0)
        self.idx = List[Int32](length=1, fill=0)
        self.val = List[Float32](length=1, fill=0)
        self.block = [Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()), Int(self.val.unsafe_ptr()), 0]
        if count < 1:
            return Int(self.block.unsafe_ptr())
        var rows = i32_ptr(index)
        var sp = i32_ptr(request_int(source, 0))
        var tasks = host_predict_task_count_work(count, 4 * (count + request_int(source, 3)))
        var chunk = (count + tasks - 1) // tasks
        var starts = List[Int](length=tasks, fill=0)  # each task's entries, then where its first one goes
        var at_starts = _IntP(unsafe_from_address=Int(starts.unsafe_ptr()))

        def sized(t: Int) {imm rows, imm sp, imm at_starts, imm chunk, imm count}:
            var held = 0
            for i in range(t * chunk, min(count, t * chunk + chunk)):  # this task's drawn rows
                var r = Int(rows.unsafe_load(i))
                held += Int(sp.unsafe_load(r + 1)) - Int(sp.unsafe_load(r))
            at_starts.unsafe_store(t, held)

        host_parallelize(sized, tasks)
        var total = 0
        for t in range(tasks):  # small-loop(one word a task)
            var held = starts[t]
            starts[t] = total
            total += held
        if total > 2147483647:
            raise Error("ValueError: the drawn rows of a sparse X store more than 2^31 - 1 entries (int32 offsets)")
        if total > 0:
            # (unfilled: the drawn rows' entries lie side by side from 0 to `total`, and the pass below writes each once)
            self.idx = List[Int32](unsafe_uninit_length=total)
            self.val = List[Float32](unsafe_uninit_length=total)
        var si = i32_ptr(request_int(source, 1))
        var sv = f32_ptr(request_int(source, 2))
        var dp = i32_ptr(Int(self.ptr.unsafe_ptr()))
        var di = i32_ptr(Int(self.idx.unsafe_ptr()))
        var dv = f32_ptr(Int(self.val.unsafe_ptr()))

        def copy(t: Int) {imm rows, imm sp, imm si, imm sv, imm dp, imm di, imm dv, imm at_starts, imm chunk, imm count}:
            var at = at_starts.unsafe_load(t)
            for i in range(t * chunk, min(count, t * chunk + chunk)):  # this task's drawn rows
                var r = Int(rows.unsafe_load(i))
                var begin = Int(sp.unsafe_load(r))
                var held = Int(sp.unsafe_load(r + 1)) - begin
                for e in range(held):
                    di.unsafe_store(at + e, si.unsafe_load(begin + e))
                    dv.unsafe_store(at + e, sv.unsafe_load(begin + e))
                at += held
                dp.unsafe_store(i + 1, Int32(at))

        host_parallelize(copy, tasks)
        _ = len(starts)  # read through its address by the tasks above
        self.block = [Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()), Int(self.val.unsafe_ptr()), total]
        return Int(self.block.unsafe_ptr())


@always_inline
def csr_in_slots(block: Int) -> Bool:
    """The arrays of the CSR block at `block` are in hand-off slots. One load."""
    return request_int(block, 0) < 0


def csr_slot_view(block: Int) -> MemberMatrix:
    """The stored values of a block in slots, as a hand-off view of one row (a finite test on the device reads it)."""
    var view = MemberMatrix(fold_x_slot(request_int(block, 2)), 1, request_int(block, 3), MEMBER_F32)
    view.home = MEMBER_HOME_HANDOFF
    return view


struct CsrSlots(Movable):
    """A CSR block whose three arrays are slots of the hand-off store of `route`'s image, freed when this value ends, returned
    or raised, after every call that read them (THE LIFETIME RULE: no FIT keeps a CSR). `block`: its four words, which the
    step that leaves its answer there writes (`dst`); they do not move with this value."""

    var store: EntryRef
    var route: DeviceRoute
    var block: List[Int]

    def __init__(out self, route: DeviceRoute) raises:
        self.store = xp_store_ref(route.mode, route.vendor)
        self.route = route
        self.block = List[Int](length=4, fill=0)

    def __deinit__(deinit self):
        for k in range(3):  # small-loop(the three slots)
            if self.block[k] < 0:
                var held = MemberHandoff()
                held.store = self.store
                held.slot = fold_x_slot(self.block[k])
                try:
                    member_handoff_free(held)
                except:
                    pass  # (the call's own answer or refusal stands; the store keeps the slot)

    @always_inline
    def address(self) -> Int:
        return Int(self.block.unsafe_ptr())

    def dst(self) -> MemberMatrix:
        """The dst of a TRANSFORM asked to leave its CSR in slots (core/member_abi.mojo MEMBER_DEVICE_DST_CSR): no rows, so
        it is no dense dst, and the address of this block."""
        var asked = MemberMatrix()
        asked.data = self.address()
        asked.home = MEMBER_HOME_HANDOFF
        return asked

    def given_to(mut self, dst: MemberMatrix):
        """These slots become the asker's: their words go into the block `dst` names (`CsrSlots.dst`'s of another value,
        which frees them), and this value keeps none. Four words (lane w1108: a union that joins its entries' blocks)."""
        var words = _IntP(unsafe_from_address=dst.data)
        for k in range(4):  # small-loop(the block's words)
            words[unsafe_offset=k] = self.block[k]
            self.block[k] = 0

    def put(mut self, source: Int, rows: Int) raises:
        """The host block of `rows` rows at `source`: three uploads, once a search given a sparse X (or a union's entry that
        made its block on the host)."""
        var nnz = request_int(source, 3)
        self.block[3] = nnz
        self.block[0] = fold_x_word(member_handoff_input(self.route, request_int(source, 0), 1, rows + 1).slot)
        if nnz > 0:
            self.block[1] = fold_x_word(member_handoff_input(self.route, request_int(source, 1), 1, nnz).slot)
            self.block[2] = fold_x_word(member_handoff_input(self.route, request_int(source, 2), 1, nnz).slot)
        else:
            self.block[1] = fold_x_word(member_handoff_new(self.route, 1, 1).slot)
            self.block[2] = fold_x_word(member_handoff_new(self.route, 1, 1).slot)

    def take(mut self, source: Int, rows: Int, index: Int, count: Int) raises:
        """The `count` rows that the int32 numbers at `index` name, of the block in slots of `rows` rows at `source`,
        gathered on the device (x_prep/csr_rows_device.mojo): the words of `CsrRows.take`."""
        var made = List[Int64](length=3, fill=Int64(-1))
        var at: List[Int] = [index, Int(made.unsafe_ptr())]
        self.block[3] = xp_transport_call(self.store, XP_DEV_CSR_ROWS, at, [
            fold_x_slot(request_int(source, 0)), fold_x_slot(request_int(source, 1)), fold_x_slot(request_int(source, 2)),
            rows, count])
        for k in range(3):  # small-loop(the three slots)
            self.block[k] = fold_x_word(Int(made[k]))


@always_inline
def csr_slots_asked(dst: MemberMatrix) -> Bool:
    """`dst` is `CsrSlots.dst`'s: the answer stays in slots. Three compares, once a transform that answers a CSR."""
    return dst.home == MEMBER_HOME_HANDOFF and dst.rows == 0 and dst.data > 0


# A CSR ASKED OF A COMPOSITION IN HOST MEMORY (audit w1108a): a dst of no rows and no address beside a result list, whose
# dtype word says the values' type. FORM_CSR: float32, for a step that reads one; `csr_own_dst`: the answer's own type, for a
# caller. A TRANSFORM given neither answers float32 values; a FIT (`fit_output` TRANSFORM) given neither, one dense field.


def csr_step_dst() -> MemberMatrix:
    """The dst of a composition's fit_transform whose answer a next step reads as a CSR in host memory."""
    var asked = MemberMatrix()
    asked.dtype = FORM_CSR
    return asked


def csr_own_dst() -> MemberMatrix:
    """The dst of a composition's transform or fit_transform whose CSR is a caller's, its values in the answer's own type.
    (The plain dtype word: the door hands a member that much of a dst it was not given, `_out_open`.)"""
    var asked = MemberMatrix()
    asked.dtype = MEMBER_F64
    return asked


@always_inline
def csr_own_asked(dst: MemberMatrix) -> Bool:
    """`dst` is `csr_own_dst`'s. Three compares, once a call of a composition with a sparse answer."""
    return dst.home == MEMBER_HOME_HOST and not dst.given() and dst.dtype == MEMBER_F64


@always_inline
def csr_answer_asked(dst: MemberMatrix) -> Bool:
    """A composition's FIT is asked its fit_transform's CSR, in slots or in host memory. A few compares, once such a fit."""
    return csr_slots_asked(dst) or csr_own_asked(dst) or (not dst.given() and dst.dtype == FORM_CSR)


def csr_slots_made(route: DeviceRoute, dst: MemberMatrix, rows: Int, most: Int) raises -> List[Int]:
    """Three slots for the answer `dst` asks (`rows` rows, at most `most` entries), named in the asker's block at once, so
    they are the asker's to free whatever happens next: their ids."""
    var words = _IntP(unsafe_from_address=dst.data)
    var ids = List[Int]()
    for k in range(3):  # small-loop(the starts, the columns, the values)
        var slot = member_handoff_new(route, 1, rows + 1 if k == 0 else max(most, 1)).slot
        words[unsafe_offset=k] = fold_x_word(slot)
        ids.append(slot)
    return ids^


def csr_slots_counted(route: DeviceRoute, dst: MemberMatrix, rows: Int) raises:
    """The number of entries of the answer the device left in the slots `dst` names, into the asker's block: the last row
    start, one word home."""
    var words = _IntP(unsafe_from_address=dst.data)
    var starts = MemberHandoff()
    starts.store = xp_store_ref(route.mode, route.vendor)
    starts.slot = fold_x_slot(words[unsafe_offset=0])
    var last = member_handoff_part(starts, rows, 1)
    starts.slot = -1  # not this value's to free
    words[unsafe_offset=3] = Int(bitcast[DType.int32](last[0]))


struct DocumentRows(Movable):
    """A list of documents as the block a view names (module note): where each text starts and its bytes. `owned`: the bytes
    of texts the caller has in no form a pointer can name (empty otherwise)."""

    var starts: List[Int]
    var sizes: List[Int]
    var owned: List[UInt8]
    var block: List[Int]

    def __init__(out self):
        self.starts = List[Int]()
        self.sizes = List[Int]()
        self.owned = List[UInt8]()
        self.block = List[Int]()

    def laid(mut self) -> Int:
        """The address of the block of `starts` and `sizes` as they stand. Read while this value is alive."""
        self.block = [Int(self.starts.unsafe_ptr()), Int(self.sizes.unsafe_ptr())]
        return Int(self.block.unsafe_ptr())

    def of_values(mut self, base: Int, count: Int, bytes: Int) raises:
        """The `count` texts of a function's TEXT array (core/function_call.mojo: UTF-8 values one behind another, a NUL after
        each, in the `bytes` bytes at `base`), each named where it lies (lane w1108; none is copied). Two passes over the
        bytes, split across the host's cores: the NULs of each part counted, then each one's place."""
        self.starts = List[Int](length=max(count, 1), fill=0)
        self.sizes = List[Int](length=max(count, 1), fill=0)
        if count < 1:
            return
        var parts = max(1, min(host_predict_task_count_work(bytes, bytes), max(bytes, 1)))
        var chunk = (max(bytes, 1) + parts - 1) // parts
        var texts = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base)
        var before = List[Int](length=parts, fill=0)  # each part's NULs, then those of the parts before it

        def counted(t: Int) {mut before, imm texts, imm chunk, imm bytes}:
            var held = 0
            for b in range(t * chunk, min(bytes, t * chunk + chunk)):
                if texts.unsafe_load(b) == 0:
                    held += 1
            before[t] = held

        host_parallelize(counted, parts)
        var total = 0
        for t in range(parts):  # small-loop(one word a part)
            var held = before[t]
            before[t] = total
            total += held
        if total < count:
            raise Error("ValueError: mojolearn: X names " + String(count) + " texts and holds " + String(total))
        var ends = List[Int](length=count, fill=0)

        def placed(t: Int) {mut ends, imm before, imm texts, imm chunk, imm bytes, imm count}:
            var k = before[t]
            for b in range(t * chunk, min(bytes, t * chunk + chunk)):
                if k < count and texts.unsafe_load(b) == 0:
                    ends[k] = b
                    k += 1

        host_parallelize(placed, parts)
        var at = 0
        for k in range(count):  # small-loop(two words a text, as `take`)
            self.starts[k] = base + at
            self.sizes[k] = ends[k] - at
            at = ends[k] + 1

    def take(mut self, source: Int, index: Int, count: Int) raises -> Int:
        """The address of the block of the `count` documents of the block at `source` that the int32 numbers at `index` name,
        in their order: two words a document, and no text is copied."""
        self.starts = List[Int](length=max(count, 1), fill=0)
        self.sizes = List[Int](length=max(count, 1), fill=0)
        if count > 0:
            var numbers = i32_ptr(index)
            var from_starts = _IntP(unsafe_from_address=request_int(source, 0))
            var from_sizes = _IntP(unsafe_from_address=request_int(source, 1))
            for i in range(count):  # small-loop(the fold's documents: two words each)
                var r = Int(numbers.unsafe_load(i))
                self.starts[i] = from_starts.unsafe_load(r)
                self.sizes[i] = from_sizes.unsafe_load(r)
        return self.laid()


struct LaidSide(Movable):
    """One fold side of an X of the form `form`, gathered once a search and lent to every candidate (nothing until `take`).
    `block`: its address (0: none taken)."""

    var csr: CsrRows
    var slots: List[CsrSlots]
    var documents: DocumentRows
    var block: Int

    def __init__(out self):
        self.csr = CsrRows()
        self.slots = List[CsrSlots]()
        self.documents = DocumentRows()
        self.block = 0

    def take(mut self, form: Int, route: DeviceRoute, source: Int, there: Int, rows: Int, index: Int, count: Int) raises:
        """The `count` rows of the X of `rows` rows whose block is at `source`, that the int32 numbers at `index` name.
        `there`: the address of the same CSR in slots (0: none), whose rows are then gathered on the device; a device with
        no room for them has them gathered here, and each fit uploads them, as before. (A `source` in slots itself has no
        rows here.)"""
        if form == FORM_DOCUMENTS:
            self.block = self.documents.take(source, index, count)
            return
        if csr_in_slots(source):
            var made = CsrSlots(route)
            made.take(source, rows, index, count)
            self.slots.append(made^)
            self.block = self.slots[0].address()
            return
        if there != 0 and count > 0:
            try:
                var made = CsrSlots(route)
                made.take(there, rows, index, count)
                self.slots.append(made^)
                self.block = self.slots[0].address()
                return
            except:
                pass
        self.block = self.csr.take(source, index, count)


struct CsrStep(Movable):
    """A step's sparse answer, held for the step that reads it: three slots, or the four fields, whose values the block
    borrows, and the block's int32 offsets and columns."""

    var fields: List[ResultArray]
    var csr: SparseCsr32
    var slots: List[CsrSlots]
    var rows: Int
    var cols: Int

    def __init__(out self, var fields: List[ResultArray], rows: Int, cols: Int) raises:
        """`fields`: data, indices, indptr and shape, as core/sparse_result.mojo `sparse_csr_fields` appends them."""
        if len(fields) != 4 or fields[2].rows != rows + 1:
            raise Error("mojolearn: internal error (please report it): a step's sparse answer is not a CSR of its rows")
        var d = SparseDesc()
        d.layout = SPARSE_CSR
        d.rows = rows
        d.cols = cols
        d.nnz = fields[0].rows
        d.data = Int(fields[0].data.unsafe_ptr()) if d.nnz > 0 else 0
        d.data_dtype = fields[0].dtype
        d.indices = Int(fields[1].data.unsafe_ptr())
        d.index_dtype = fields[1].dtype
        d.pointers = Int(fields[2].data.unsafe_ptr())
        d.pointer_dtype = fields[2].dtype
        self.csr = sparse_admit_csr32(d, "a Pipeline's step", True, False, False)
        self.fields = fields^  # (their words do not move with the list)
        self.slots = List[CsrSlots]()
        self.rows = rows
        self.cols = cols

    def __init__(out self, var slots: CsrSlots, rows: Int, cols: Int):
        """The answer a step left in `slots`."""
        self.csr = SparseCsr32()
        self.fields = List[ResultArray]()
        self.slots = List[CsrSlots]()
        self.slots.append(slots^)
        self.rows = rows
        self.cols = cols

    def view(self) -> MemberMatrix:
        """The next step's X."""
        var block = self.slots[0].address() if len(self.slots) > 0 else Int(self.csr.block.unsafe_ptr())
        return member_csr_view(block, self.rows, self.cols)
