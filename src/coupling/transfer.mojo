# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""coupling.transfer_matrix AND ITS WAY BACK: the steps of coupling/transfer_cells.mojo over one call's arena, which is the sparse constructors'
(formats/sparse_make_run.mojo `SparseMaker`: its sort, its scan, the merge of entries that share a place, the csr answer). A GPU runs an item a thread; the CPU column the
same items over its cores.

LINEAR: a row a target point, the source cell's functions there. PROJECTION: the matrix of the integrals of a target function times a source function over the common
parts of the cells, and `lumped` each row over its target function's own integral. Pairs of cells are clipped _PART at a time, which bounds the room.

CARE: once a call; the host reads three counts (the pairs, the distinct entries, the flags) and the answer, which stays on the device where an array of the call lies
there. No state."""
from core.device_write import on_device
from core.fn_entry_kit import FN_F32, field_i64
from core.fn_f5_shared import F5IntPtr, f5_count, f5_lent, f5_rank_shape, f5_shape_text, f5_text_field
from core.result_store import ResultArray
from core.result_words import result_words
from core.step_run import StepInts
from formats.sparse_lent import LP_INDICES, LP_INDPTR
from formats.sparse_make_body import KEEP_NONZERO, scan_room
from formats.sparse_make_run import SP_CSR, SparseMaker, _At
from formats.sparse_matrix import data_field, numbers_field, place_field
from coupling.ask import coupling_refused
from coupling.transfer_cells import (
    TB_COUNT, TB_FLAT, TB_INDEX, TB_NUMBER, TB_OUTSIDE, TD_BAD, TD_CELLS, TD_CELLS_N, TD_D, TD_HIGH, TD_LOW, TD_ORDER, TD_POINTS, TD_TO, TD_TO_CELLS,
    TD_WIDTH, TD_WORDS, TR_BOX, TR_CHECK_INDEX, TR_CHECK_NUMBERS, TR_CLIP, TR_DENSE, TR_FIRST, TR_LOCATE, TR_MASS, TR_PAIR_COUNT, TR_PAIR_FILL,
    TR_PULL, TR_ROOM, TR_SCALE, TransferBody,
)
from coupling.words import A_CELLS, A_GRAD, A_POINTS, A_TO_CELLS, A_TO_POINTS, I_LUMPED, I_OUTSIDE, I_TRANSFER, TRANSFER_PROJECTION

comptime _PART = 32768  # pairs of cells clipped in one launch
comptime _MOST = 2147483646


struct _Mesh(Copyable, Movable):
    """An argument of the call: its address, its extents, whether it lies on the device."""

    var address: Int
    var shape: List[Int]
    var there: Bool

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, k: Int) raises:
        self.address = a[unsafe_offset=k]
        self.shape = f5_rank_shape(q, 10 * k + 1, 10 * k + 2) if self.address != 0 else List[Int]()
        self.there = on_device(q[unsafe_offset=10 * k])


struct TransferRun(Movable):
    var m: SparseMaker[TransferBody]
    var where: String
    var spec: List[Int32]
    var s: Int  # where the description stands
    var d: Int
    var cells: Int
    var vertices: Int
    var targets: Int  # the target points
    var to_cells: Int
    var linear: Bool

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, var where: String) raises:
        """The meshes read and checked, the source's cells put in the order of their low ends."""
        var points = _Mesh(a, q, A_POINTS)
        var cells = _Mesh(a, q, A_CELLS)
        var to_points = _Mesh(a, q, A_TO_POINTS)
        var to_cells = _Mesh(a, q, A_TO_CELLS)
        self.where = where^
        if points.address == 0 or cells.address == 0 or to_points.address == 0:
            raise Error("TypeError: " + self.where + ": points, cells and to_points are required")
        self.linear = q[unsafe_offset=I_TRANSFER] != TRANSFER_PROJECTION
        self.d = _axes(points, "points", self.where)
        if _axes(to_points, "to_points", self.where) != self.d:
            raise coupling_refused(self.where, "points and to_points have another count of coordinates")
        self.vertices = points.shape[0]
        self.targets = to_points.shape[0]
        self.cells = _simplices(cells, self.d, "cells", self.where)
        self.to_cells = 0
        if self.linear:
            if to_cells.address != 0:
                raise coupling_refused(self.where, "method 'linear' takes the target's points alone; to_cells belongs to 'projection'")
        else:
            if to_cells.address == 0:
                raise coupling_refused(self.where, "method 'projection' needs to_cells, the target's cells")
            self.to_cells = _simplices(to_cells, self.d, "to_cells", self.where)
        # the host's arrays go up with the arena, the device's are copied into it there
        var ints = List[Int32](length=TB_COUNT + 1, fill=Int32(0))  # the flags, then the greatest width
        var places = List[Int]()
        var given: List[_Mesh] = [points^, cells^, to_points^, to_cells^]
        var there = False
        for k in range(4):  # small-loop(the four arrays)
            places.append(len(ints))
            if given[k].there:
                there = True
            elif given[k].address != 0:
                ints.extend(f5_lent[DType.int32](given[k].address, f5_count(given[k].shape)))
        self.m = SparseMaker[TransferBody](ints^, List[UInt64](length=1, fill=UInt64(0)), 0, 0, True)
        self.m.stays = there
        self.m.dtype = FN_F32
        for k in range(4):  # small-loop(as above)
            if given[k].there and given[k].address != 0:
                places[k] = self.m.lend_ints(given[k].address, f5_count(given[k].shape))
        self.spec = List[Int32](length=TD_WORDS, fill=Int32(0))
        self.s = 0
        self.spec[TD_D] = Int32(self.d)
        self.spec[TD_POINTS] = Int32(places[0])
        self.spec[TD_CELLS] = Int32(places[1])
        self.spec[TD_CELLS_N] = Int32(self.cells)
        self.spec[TD_TO] = Int32(places[2])
        self.spec[TD_TO_CELLS] = Int32(places[3])
        self.spec[TD_WIDTH] = Int32(TB_COUNT)
        var d = self.d
        var low = self.m.take_ints(2 * self.cells * d)
        var high = low + self.cells * d
        self.spec[TD_LOW] = Int32(low)
        self.spec[TD_HIGH] = Int32(high)
        self._tell()
        self.step[TR_CHECK_NUMBERS](self.vertices * d, 2, places[0])
        self.step[TR_CHECK_NUMBERS](self.targets * d, 2, places[2])
        self.step[TR_CHECK_INDEX](self.cells * (d + 1), 2, places[1], self.vertices)
        if not self.linear:
            self.step[TR_CHECK_INDEX](self.to_cells * (d + 1), 2, places[3], self.targets)
        var keys = self.m.take_words(self.cells)
        self.step[TR_BOX](self.cells, 400, places[0], places[1], low, high, keys, TB_COUNT)
        self.spec[TD_ORDER] = Int32(self.m.order(keys, self.cells))
        self._tell()

    def _tell(mut self) raises:
        """The description as it is now, where the steps read it."""
        if self.m.ints > _MOST or self.m.words > _MOST:
            raise self.large()
        self.s = self.m.put_ints(self.spec)

    def large(self) -> Error:
        return coupling_refused(self.where, "the meshes and their matrix are more than one call's 32-bit places hold; cut the target in parts")

    def step[STEP: Int](mut self, count: Int, each: Int, a1: Int = 0, a2: Int = 0, a3: Int = 0, a4: Int = 0, a5: Int = 0, a6: Int = 0,
                        a7: Int = 0) raises:
        """Items 0 .. count - 1 of a step, each of about `each` operations."""
        self.m.run.run[STEP + TR_FIRST](count, count * each, StepInts(self.s, a1, a2, a3, a4, a5, a6, a7))

    def _looked(self) -> Int:
        """About the operations of one look for a cell: the run of an order along x holds about the count's d-th root part."""
        return 64 * (64 + self.cells // (1 if self.d == 1 else 4))

    def located(mut self) raises -> Tuple[_At, Int]:
        """(the entries of the linear transfer, d + 1 a target; where each target's cell stands)."""
        var n = self.targets * (self.d + 1)
        self._fits(n)
        var at = self.m.take_ints(self.targets + 2 * n)
        var rows = at + self.targets
        var values = self.m.take_words(n)
        self.step[TR_LOCATE](self.targets, self._looked(), at, values, rows, rows + n)
        return (_At(n, rows, rows + n, values), at)

    def _fits(self, n: Int) raises:
        if 4 * n > _MOST:
            raise self.large()

    def projected(mut self, lumped: Bool) raises -> _At:
        """The entries of the projection, (d + 1)^2 a pair of cells that meet."""
        var d = self.d
        var boxes = self.m.take_ints(2 * self.to_cells * d)
        var high = boxes + self.to_cells * d
        self.step[TR_BOX](self.to_cells, 400, Int(self.spec[TD_TO]), Int(self.spec[TD_TO_CELLS]), boxes, high, -1, 0)
        var counts = self.m.take_ints(scan_room(self.to_cells))
        self.step[TR_PAIR_COUNT](self.to_cells, self._looked(), boxes, high, counts)
        var pairs = self.m.scan(counts, self.to_cells)
        if pairs == 0:
            return _At(0, 0, 0, 0)
        var n = pairs * (d + 1) * (d + 1)
        self._fits(n)
        var both = self.m.take_ints(2 * pairs)
        self.step[TR_PAIR_FILL](self.to_cells, self._looked(), boxes, high, counts, both, both + pairs)
        var rows = self.m.take_ints(2 * n)
        var room = self.m.take_words(min(pairs, _PART) * TR_ROOM)
        var values = self.m.take_words(n)
        var first = 0
        while first < pairs:  # driver-loop: over the parts of the pairs
            var count = min(_PART, pairs - first)
            self.step[TR_CLIP](count, 20000, both, both + pairs, first, rows, rows + n, values, room)
            first += count
        var found = self.m.kept(_At(n, rows, rows + n, values), KEEP_NONZERO)
        if lumped and found.count > 0:
            var many = self.to_cells * (d + 1)
            var at = self.m.take_ints(2 * many)
            var shares = self.m.take_words(many)
            self.step[TR_MASS](self.to_cells, 400, at, at + many, shares)
            var mass = self.m.lines(_At(many, at, at + many, shares), self.targets, 1, False)
            self.step[TR_SCALE](found.count, 40, found.row, found.value, mass[1], mass[0].value)
        return found

    def checked(mut self, outside_refused: Bool) raises:
        """The flags read, in the order of what they break."""
        var found = self.m.run.ints(0, TB_COUNT)
        if found[TB_NUMBER] != 0:
            raise coupling_refused(self.where, "the points of both meshes must be finite")
        if found[TB_INDEX] != 0:
            raise Error("IndexError: " + self.where + ": a cell names a point that does not exist")
        if found[TB_FLAT] != 0:
            raise coupling_refused(self.where, "a cell has no volume")
        if outside_refused and found[TB_OUTSIDE] != 0:
            raise coupling_refused(self.where, "a target point lies outside every source cell; outside='nearest' takes the field at the mesh's closest point")


def _axes(x: _Mesh, name: String, where: String) raises -> Int:
    """The coordinates of a point: of (n,) one."""
    var rank = len(x.shape)
    var d = 1 if rank == 1 else (x.shape[1] if rank == 2 else 0)
    if d < 1 or d > 3 or x.shape[0] < 1:
        raise coupling_refused(where, name + " holds a point a row, of one, two or three coordinates, got shape " + f5_shape_text(x.shape))
    return d


def _simplices(x: _Mesh, d: Int, name: String, where: String) raises -> Int:
    if len(x.shape) != 2 or x.shape[0] < 1 or x.shape[1] != d + 1:
        raise coupling_refused(where, name + " holds " + String(d + 1) + " vertices a row, the cells being "
                               + ("intervals" if d == 1 else ("triangles" if d == 2 else "tetrahedra")) + ", got shape " + f5_shape_text(x.shape)
                               + ("; cut a quadrilateral or a hexahedron in them, or take sparse.kron of one-dimensional matrices for a grid" if d > 1 else ""))
    return x.shape[0]


def transfer_fields(a: F5IntPtr, q: F5IntPtr) raises -> List[ResultArray]:
    """transfer_matrix' answer, a csr matrix."""
    var r = TransferRun(a, q, String("mojolearn.coupling.transfer_matrix"))
    var refused = q[unsafe_offset=I_OUTSIDE] != 0
    if refused and not r.linear:
        raise coupling_refused(r.where, "outside belongs to 'linear'; 'projection' integrates over the part that both meshes cover")
    if r.linear and q[unsafe_offset=I_LUMPED] == 0:
        raise coupling_refused(r.where, "lumped belongs to 'projection'; 'linear' takes the field's values and divides nothing")
    var given: _At
    if r.linear:
        given = r.located()[0]
    else:
        given = r.projected(q[unsafe_offset=I_LUMPED] != 0)
    r.checked(refused)
    var made = r.m.answer(given, r.targets, r.vertices, SP_CSR)
    var fields = List[ResultArray]()
    fields.append(f5_text_field(String("format"), List[String](length=1, fill=String("csr")), 0))
    var shape: List[Int64] = [Int64(r.targets), Int64(r.vertices)]
    fields.append(result_words("shape", shape))
    fields.append(field_i64("nnz", made.numbers()))
    fields.append(data_field(made, FN_F32, "data"))
    fields.append(place_field(made, LP_INDICES, "indices"))
    fields.append(place_field(made, LP_INDPTR, "indptr"))
    return fields^


def transfer_back_fields(a: F5IntPtr, q: F5IntPtr) raises -> List[ResultArray]:
    """transfer_matrix_vjp's answer: the gradients in points and in to_points."""
    var r = TransferRun(a, q, String("mojolearn.coupling.transfer_matrix_vjp"))  # (the call names no method: the linear one)
    var d = r.d
    var nv = d + 1
    var grad = _Mesh(a, q, A_GRAD)
    if grad.address == 0 or f5_count(grad.shape) != r.targets * nv:
        raise coupling_refused(r.where, "grad holds one number for each of the " + String(r.targets * nv) + " stored entries of the matrix")
    var given: Int
    if grad.there:
        given = r.m.lend_ints(grad.address, r.targets * nv)
        r.m.stays = True
    else:
        given = r.m.put_ints(f5_lent[DType.int32](grad.address, r.targets * nv))
    var cells = r.located()[1]
    var n = r.targets * nv * d
    r._fits(n)
    var to_points = r.m.take_words(r.targets * d)
    var rows = r.m.take_ints(2 * n)
    var values = r.m.take_words(n)
    r.step[TR_PULL](r.targets, 1200, cells, given, to_points, rows, rows + n, values)
    var count = r.vertices * d
    var merged = r.m.lines(_At(n, rows, rows + n, values), count, 1, False)
    var points = r.m.take_words(count)
    r.step[TR_DENSE](count, 2, merged[1], merged[0].value, points)
    r.checked(False)
    var fields = List[ResultArray]()
    fields.append(numbers_field(r.m.give_numbers(points, count, FN_F32), _Mesh(a, q, A_POINTS).shape, FN_F32, "points"))
    fields.append(numbers_field(r.m.give_numbers(to_points, r.targets * d, FN_F32), _Mesh(a, q, A_TO_POINTS).shape, FN_F32, "to_points"))
    r.m.settled()
    return fields^
