# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BLOCKS OF ONE ROW COUNT PUT SIDE BY SIDE AS ONE CSR (lane w1108): the sparse answer of a FeatureUnion or a
ColumnTransformer (ensemble/meta_union_run.mojo `union_transform_csr`), whose entries answer CSR blocks and dense ones.
Row i is row i of each part in turn, a part's columns moved right by the columns before it, so each row's columns ascend
where each part's do. A CSR part's stored values stay stored; a dense part's words that are not zero are its entries, as
SciPy's `hstack` makes them. A part's weight is one product a value, in float32, or in float64 for a part of a float64
answer that is float64 itself (audit w1108a; a caller's answer alone, made on the host: what a next step reads is float32).

  csr_join_host    the parts in host memory: the answer as the four fields of a result list
  csr_join_slots   the parts in hand-off slots, joined on the device (x_prep/csr_join_device.mojo): the answer in three
                   slots, named in a block (core/member_csr_x.mojo `CsrSlots`); no word of a part comes home
  csr_slots_fields a block in slots as the four fields: its entries alone come home

COST: two passes over the parts' entries, the rows split across the host's cores (or a launch a part and pass on the
device), and a running sum over the rows. Never rows x columns words."""
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_slot, fold_x_word
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.hostptr import i32_ptr
from core.io.io_core import MemberHandoff
from core.io.io_inspection import member_handoff_part
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.prep_entry_table import xp_transport_call
from core.request_words import request_int
from core.sparse_result import sparse_csr_result
from core.store_entry_table import xp_store_ref
from core.xp_dev_sparse import CSR_JOIN_DENSE, CSR_JOIN_ROWS, XP_DEV_CSR_JOIN
from std.memory import bitcast


@fieldwise_init
struct CsrPart(ImplicitlyCopyable, Movable):
    """One block of a join."""

    #: CSR_JOIN_ROWS: a CSR's row starts, columns and values; CSR_JOIN_DENSE: `starts` alone, the rows. Host addresses, or
    #: the ids of slots
    var kind: Int
    var starts: Int
    var columns: Int
    var values: Int
    var cols: Int
    #: a CSR's entries (0 for dense rows, whose entries are counted by the join)
    var stored: Int
    var weight: Float64
    #: the type of the values, or of the dense words (MEMBER_F32, or MEMBER_F64 in a float64 join), and the type the weight
    #: multiplies them in (MEMBER_F64 beside float32 values: the entries of a float64 block whose member writes them so)
    var word: Int
    var own: Int


def csr_part(block: Int, cols: Int, weight: Float64) -> CsrPart:
    """The part of the CSR block at `block` (core/member_csr_x.mojo FORM_CSR), host words or slots."""
    var stored = request_int(block, 3)
    if request_int(block, 0) < 0:
        return CsrPart(CSR_JOIN_ROWS, fold_x_slot(request_int(block, 0)), fold_x_slot(request_int(block, 1)),
                       fold_x_slot(request_int(block, 2)), cols, stored, weight, MEMBER_F32, MEMBER_F32)
    return CsrPart(CSR_JOIN_ROWS, request_int(block, 0), request_int(block, 1), request_int(block, 2), cols, stored, weight,
                   MEMBER_F32, MEMBER_F32)


@always_inline
def csr_dense_part(rows: Int, cols: Int, weight: Float64, word: Int = MEMBER_F32) -> CsrPart:
    """The part of the dense rows of `word` at the host address, or of the float32 ones in the slot, `rows`."""
    return CsrPart(CSR_JOIN_DENSE, rows, 0, 0, cols, 0, weight, word, word)


def _count_dense[S: DType](part: CsrPart, rows: Int, tasks: Int, mut starts: List[Int32]) raises:
    """`_count_part` of a dense part, its words of the type `S`."""
    var chunk = (rows + tasks - 1) // tasks
    var words = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=part.starts)
    var cols = part.cols
    var weight = Scalar[S](part.weight)

    def count_dense(t: Int) {imm words, mut starts, imm chunk, imm rows, imm cols, imm weight}:
        for r in range(t * chunk, min(rows, t * chunk + chunk)):
            var held = Int32(0)
            for c in range(cols):
                if words.unsafe_load(r * cols + c) * weight != Scalar[S](0):
                    held += 1
            starts[r + 1] += held

    host_parallelize(count_dense, tasks)


def _count_part(part: CsrPart, rows: Int, tasks: Int, mut starts: List[Int32]) raises:
    """Each row's entries of `part` added to starts[row + 1], the rows split over `tasks` host tasks."""
    if part.kind == CSR_JOIN_DENSE:
        if part.cols < 1:
            return
        if part.word == MEMBER_F64:
            _count_dense[DType.float64](part, rows, tasks, starts)
        else:
            _count_dense[DType.float32](part, rows, tasks, starts)
        return
    var chunk = (rows + tasks - 1) // tasks
    var sp = i32_ptr(part.starts)

    def count(t: Int) {imm sp, mut starts, imm chunk, imm rows}:
        for r in range(t * chunk, min(rows, t * chunk + chunk)):
            starts[r + 1] += sp.unsafe_load(r + 1) - sp.unsafe_load(r)

    host_parallelize(count, tasks)


def _place_rows[S: DType, P: DType, D: DType](part: CsrPart, rows: Int, offset: Int, tasks: Int, mut places: List[Int32],
                                              mut columns: List[Int32], mut values: List[Scalar[D]]) raises:
    """`_place_part` of a CSR part whose values are `S` words, multiplied by its weight in `P`."""
    var chunk = (rows + tasks - 1) // tasks
    var weight = Scalar[P](part.weight)
    var scale = part.weight != 1.0
    var sp = i32_ptr(part.starts)
    var si = i32_ptr(part.columns)
    var sv = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=part.values)

    def place(t: Int) {imm sp, imm si, imm sv, mut places, mut columns, mut values, imm chunk, imm rows, imm offset,
                       imm weight, imm scale}:
        for r in range(t * chunk, min(rows, t * chunk + chunk)):
            var at = Int(places[r])
            for e in range(Int(sp.unsafe_load(r)), Int(sp.unsafe_load(r + 1))):
                var value = sv.unsafe_load(e).cast[P]()
                columns[at] = si.unsafe_load(e) + Int32(offset)
                values[at] = (value * weight if scale else value).cast[D]()
                at += 1
            places[r] = Int32(at)

    host_parallelize(place, tasks)


def _place_dense[S: DType, D: DType](part: CsrPart, rows: Int, offset: Int, tasks: Int, mut places: List[Int32],
                                     mut columns: List[Int32], mut values: List[Scalar[D]]) raises:
    """`_place_part` of a dense part, its words of the type `S`, in which its weight multiplies them."""
    var chunk = (rows + tasks - 1) // tasks
    var weight = Scalar[S](part.weight)
    var scale = part.weight != 1.0
    var words = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=part.starts)
    var cols = part.cols

    def place_dense(t: Int) {imm words, mut places, mut columns, mut values, imm chunk, imm rows, imm cols, imm offset,
                             imm weight, imm scale}:
        for r in range(t * chunk, min(rows, t * chunk + chunk)):
            var at = Int(places[r])
            for c in range(cols):
                var value = words.unsafe_load(r * cols + c)
                if scale:
                    value = value * weight
                if value != Scalar[S](0):
                    columns[at] = Int32(c + offset)
                    values[at] = value.cast[D]()
                    at += 1
            places[r] = Int32(at)

    host_parallelize(place_dense, tasks)


def _place_part[D: DType](part: CsrPart, rows: Int, offset: Int, tasks: Int, mut places: List[Int32],
                          mut columns: List[Int32], mut values: List[Scalar[D]]) raises:
    """Each row's entries of `part` from places[row] on, which moves past them. The types are chosen here, once a part."""
    if part.kind == CSR_JOIN_DENSE:
        if part.cols < 1:
            return
        if part.word == MEMBER_F64:
            _place_dense[DType.float64, D](part, rows, offset, tasks, places, columns, values)
        else:
            _place_dense[DType.float32, D](part, rows, offset, tasks, places, columns, values)
        return
    if part.stored < 1:
        return
    if part.word == MEMBER_F64:
        _place_rows[DType.float64, DType.float64, D](part, rows, offset, tasks, places, columns, values)
    elif part.own == MEMBER_F64:
        _place_rows[DType.float32, DType.float64, D](part, rows, offset, tasks, places, columns, values)
    else:
        _place_rows[DType.float32, DType.float32, D](part, rows, offset, tasks, places, columns, values)


def csr_join_host[D: DType = DType.float32](parts: List[CsrPart], rows: Int, sink: Int) raises:
    """The parts, in host memory, side by side as one CSR of `rows` rows, its values of the type `D` (float32, or float64: the
    only join a part of MEMBER_F64 is in): its four fields appended to the result list at `sink`. No part: a matrix of no
    column."""
    var cols = 0
    var most = 0
    for j in range(len(parts)):  # small-loop(the parts: a handful)
        cols += parts[j].cols
        most += parts[j].stored if parts[j].kind == CSR_JOIN_ROWS else rows * parts[j].cols
    var starts = List[Int32](length=max(rows, 0) + 1, fill=0)
    var columns = List[Int32]()
    var values = List[Scalar[D]]()
    if rows > 0:
        var tasks = max(1, min(host_predict_task_count_work(rows, 4 * (rows * len(parts) + most)), rows))
        for j in range(len(parts)):  # driver-loop: over the parts (each one's rows on every core)
            _count_part(parts[j], rows, tasks, starts)
        var total = 0
        for r in range(rows):  # small-loop(the row starts: a running sum of the counts, serial by nature)
            total += Int(starts[r + 1])
            if total > 2147483647:
                raise Error("ValueError: the blocks of a sparse answer store more than 2^31 - 1 entries together (int32 offsets)")
            starts[r + 1] = Int32(total)
        if total > 0:
            # (unfilled: the rows' entries lie side by side from 0 to `total`, and the passes below write each once)
            columns = List[Int32](unsafe_uninit_length=total)
            values = List[Scalar[D]](unsafe_uninit_length=total)
            var places = starts.copy()  # where each row's next part goes
            var offset = 0
            for j in range(len(parts)):  # driver-loop: over the parts, in their order
                _place_part[D](parts[j], rows, offset, tasks, places, columns, values)
                offset += parts[j].cols
    var word = MEMBER_F32
    comptime if D == DType.float64:
        word = MEMBER_F64
    sparse_csr_result(sink, max(rows, 0), cols, Int(starts.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr()),
                      word)
    _ = len(starts) + len(columns) + len(values)  # read through their addresses above


def csr_join_slots(route: DeviceRoute, parts: List[CsrPart], rows: Int, mut block: List[Int]) raises:
    """The parts, in slots of the hand-off store of `route`'s image, side by side as one CSR of `rows` rows (one or more),
    on the device: three fresh slots named in the four words of `block`, which is then their owner's
    (core/member_csr_x.mojo `CsrSlots.block`). One or more parts."""
    var made = List[Int64](length=3, fill=Int64(-1))
    var ints = List[Int](capacity=2 + 7 * len(parts))
    ints.append(rows)
    ints.append(len(parts))
    for j in range(len(parts)):  # small-loop(seven integers a part: a handful, once a call)
        ref part = parts[j]
        ints.append(part.kind)
        ints.append(part.starts)
        ints.append(part.columns)
        ints.append(part.values)
        ints.append(part.cols)
        ints.append(part.stored)
        ints.append(Int(bitcast[DType.uint32](Float32(part.weight))))
    var at: List[Int] = [Int(made.unsafe_ptr())]
    block[3] = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_CSR_JOIN, at, ints)
    for k in range(3):  # small-loop(the three slots)
        block[k] = fold_x_word(Int(made[k]))


def csr_slots_fields(route: DeviceRoute, block: List[Int], rows: Int, cols: Int, sink: Int) raises:
    """The CSR of `rows` rows whose arrays are the slots `block` names, as the four fields of the result list at `sink`:
    its row starts, its columns and its values come home, once."""
    var stored = block[3]
    var held = MemberHandoff()
    held.store = xp_store_ref(route.mode, route.vendor)
    held.slot = fold_x_slot(block[0])
    var starts = member_handoff_part(held, 0, rows + 1)
    var columns = List[Float32]()  # (int32 words in both: the slots' own, read by their addresses)
    var values = List[Float32]()
    if stored > 0:
        held.slot = fold_x_slot(block[1])
        columns = member_handoff_part(held, 0, stored)
        held.slot = fold_x_slot(block[2])
        values = member_handoff_part(held, 0, stored)
    held.slot = -1  # not this value's to free
    sparse_csr_result(sink, rows, cols, Int(starts.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr()))
    _ = len(starts) + len(columns) + len(values)  # read through their addresses above
