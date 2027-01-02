# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF A FINITE ELEMENT CALL (lane w1234, 2026-12-31): `FemRun`, one call's arena on this library's column and the
plans over it. The arena, its growth, the stable sort of keys, the scan of counts and the merge of the entries that share a place
are the sparse constructors' own (formats/sparse_make_run.mojo `SparseMaker`: nothing of them is written here). The arena is
made over this family's body (`SparseMaker[FemBody]`, as the matrix types make theirs over sparse/array_body.mojo): fem/cells.mojo
`FemBody` hands a step below FE_FIRST to the constructors' body and runs its own from there on, so one run (core/step_run.mojo)
launches both over the same two buffers, a thread an item on a GPU and the items over the host's cores on the CPU column.

A CALL: the description and the element's tables go up once with the arena; the caller's arrays are copied in where they lie
(a lent device array by a device copy); the steps are queued; the host reads the counts it needs to size what follows (the
distinct edges, the stored entries), the flags, and at the end the answer, or leaves it in device words where the call was
lent an array (core/device_lent.mojo).

THE ORDER OF EVERY SUM IS FIXED: a cell adds its points in the rule's order; the entries that meet in one place of a matrix
or a vector are added in the order of the cells and, in a cell, of its local unknowns (the merge follows a stable sort); a sum
over all cells is added in runs of FE_RUN, the runs' sums again. So a matrix, a vector and a gradient are the same words on the
host and on every GPU.

THE WORD W of the call's numbers (lane S10b): float32, or a float64 as its 64 bits, two int32 words of the same arena
(fem/words.mojo A FLOAT64 CALL; `numbers` makes room for either and answers a place among them). The operator's
factors are float32's.

CARE: once per call. Host loops here are over the rounds of a fold, the arguments of a program and the element's small tables.
LIFETIMES: the arena owns every buffer a launch reads; a view made for a copy or a launch is named after the wait that ends
it. No state: a second binary compiling this file holds nothing."""
from core.device_lent import answer_land, answer_words, device_view
from core.device_write import on_device
from core.fn_entry_kit import FnArray, fn_lent
from core.host_column import host_items
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.step_run import StepInts
from formats.sparse_make_body import MK_KEY_LINE, scan_room
from formats.sparse_make_run import SparseMaker, _At
from fem.cells import FemBody
from fem.evaluate_cells import FV_FIRST
from fem.form_words import form_has_numbers
from fem.program import fem_program_item, fem_program_kernel
from fem.reference import (
    FemElement, fem_cell_shape, fem_facet_shape, fem_facet_table, fem_gauss_count, fem_rule, fem_table, fr_words,
)
from fem.refine_cells import fr_has_numbers
from fem.words import (
    FB_COUNT, FE_BC_MARK, FE_BC_MATRIX, FE_BC_VECTOR, FE_CELL_FACET_KEY, FE_CHECK_INDEX, FE_CHECK_NUMBERS, FE_CHILD,
    FE_CHILD_FACET, FE_DOFMAP, FE_EDGE_KEY, FE_EMIT_NODE, FE_FACE_KEY, FE_FIRST, FE_FOLD, FE_GATHER_MAP, FE_GIVEN_FACET_KEY,
    FE_HITS,
    FE_ALL_USED, FE_MARK_DOFS, FE_MARK_USED, FE_NARROW, FE_NODE_EDGE, FE_NODE_FACE, FE_NODE_INNER, FE_NODE_VERTEX, FE_OPEN_MATRIX,
    FE_ONES, FE_PLACES, FE_PROGRAM_PLACE, FE_QPOINTS, FE_RANK, FE_RUN, FE_SINGLE, FE_SPREAD, FE_TAKE_DOFS, FE_TAKE_FACET, FE_TPB, FE_WIDE_SUM,
    FE_WIDE, FE_ZERO_INTS, FE_ZERO_WORDS, FM_CONSTANT, FM_NONE, FM_VERTEX, FQ_BAD, FQ_BS, FQ_CBAR, FQ_CELLS, FQ_CELLS_N, FQ_COEF,
    FQ_COEF_COMPS, FQ_COEF_MODE, FQ_COLS, FQ_D, FQ_DEGREE, FQ_DOFMAP, FQ_ECOUNT, FQ_EDGES, FQ_EKEY, FQ_EORDER, FQ_EPREFIX,
    FQ_ERANK, FQ_EUNIQUE, FQ_FACES, FQ_FACETS, FQ_FACETS_N, FQ_FCOUNT, FQ_FDOFS, FQ_FKEY, FQ_FORDER, FQ_FPREFIX, FQ_FRANK,
    FQ_FTABLE, FQ_FUNIQUE, FQ_FVERTS, FQ_GEOTAB, FQ_GRAD, FQ_INNER, FQ_KIND, FQ_LAM_MODE, FQ_LBAR, FQ_NB, FQ_NE,
    FQ_NF, FQ_NFC, FQ_NFD, FQ_NFQ, FQ_NFV, FQ_NODES_N, FQ_NODETAB, FQ_NQ, FQ_NV, FQ_PBAR, FQ_PER_EDGE, FQ_PGRAD, FQ_PLACE, FQ_POINTS,
    FQ_PROGRAM, FQ_PROWS, FQ_PVAL, FQ_ROW, FQ_ROWS, FQ_SCRATCH, FQ_SCRATCH_WORDS, FQ_TABLE, FQ_TAG, FQ_TAG_ANY, FQ_TAGS,
    FQ_TCOUNT, FQ_THITS, FQ_TKEY, FQ_TKEY1, FQ_TORDER, FQ_TORDER1, FQ_TPREFIX1, FQ_VALUES, FQ_VBAR, FQ_VEL_MODE,
    FQ_VERTS_N, FQ_WORDS, FQ_XBAR, FQ_XQ, fe_has_numbers, fem_scratch_words,
)
from operators.words import held_numbers
from optimize.ivp_lent import StepperGiven
from optimize.stepper_call import stepper_bytes, stepper_words
from usermodel.arith import word_int
from usermodel.words import UH_SLOTS

comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST
comptime _MOST = 2147483646


@always_inline
def fem_step_number(step: Int, wide: Bool) -> Int:
    """The number a launch names a finite element step by (fem/words.mojo FE_FIRST, FE_WIDE), in a call of float64 numbers (`wide`) or float32 ones."""
    var own = fe_has_numbers(step) or form_has_numbers(step) or fr_has_numbers(step) or step >= FV_FIRST
    return step + (FE_WIDE if wide and own else FE_FIRST)


def fem_sized(who: String, count: Int) raises:
    """A count of words that one call's 32-bit places hold, or the refusal."""
    if count < 0 or count > _MOST:
        raise Error("ValueError: mojolearn.fem." + who + ": " + String(count) + " numbers are more than one call's 32-bit "
                    + "places hold; cut the mesh in parts")


def fem_describe(mut m: SparseMaker[FemBody], spec: List[Int], at: Int) raises:
    """A description's numbers to the int32 words at `at` of the arena, where a step reads them (`FemRun.flush`). Waits."""
    var count = len(spec)
    for k in range(count):  # small-loop(the description's numbers)
        if spec[k] > _MOST + 1:
            raise Error("ValueError: mojolearn.fem: the entries of this mesh, with the keys that sort them, are more than one "
                        + "call's 32-bit places hold; cut the mesh in parts")
    comptime if _DEVICE:
        var words = List[Int32](capacity=count)
        for k in range(count):  # small-loop(the description's numbers)
            words.append(Int32(spec[k]))
        var own = m.run.on_i[0].create_sub_buffer[DType.int32](at, count)
        m.run.ctx[0].enqueue_copy(dst_buf=own, src_ptr=MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(words.unsafe_ptr())))
        m.run.ctx[0].synchronize()
        _ = own^  # a view, read by the copy the wait ended
        _ = len(words)
    else:
        for k in range(count):  # small-loop(the description's numbers)
            m.run.i[at + k] = Int32(spec[k])


struct FemMatrix(ImplicitlyCopyable, Movable):
    """An assembled matrix in the arena: its offsets, columns and values (all at), its stored entries and its order."""
    var indptr: Int
    var indices: Int
    var data: Int
    var nnz: Int
    var n: Int

    def __init__(out self, indptr: Int, indices: Int, data: Int, nnz: Int, n: Int):
        self.indptr = indptr
        self.indices = indices
        self.data = data
        self.nnz = nnz
        self.n = n


struct FemPart(ImplicitlyCopyable, Movable):
    """Numbers of the call, or int32 ones, in the arena: where they stand and how many there are."""
    var at: Int
    var count: Int

    def __init__(out self, at: Int, count: Int):
        self.at = at
        self.count = count


#: of a float32 call
comptime FemRun = FemRunOf[DType.float32]


struct FemRunOf[W: DType](Movable):
    """One call's arena, description and steps (module note)."""
    comptime WIDE = Self.W == DType.uint64

    var m: SparseMaker[FemBody]
    var spec: List[Int]
    var stale: Bool   # the description on the column is behind the host's
    var nfv: Int
    var nb: Int
    #: a program's plan and scratch in the arena (places among the call's numbers), and its other inputs' numbers
    var plan_at: Int
    var plan_slots: Int
    var scratch_at: Int
    var args_at: Int
    var args_count: Int
    #: an array of the call was lent where it lies on the device: the answers stay there
    var lent: Bool

    def __init__(out self, el: FemElement, geo: FemElement, bs: Int, qdegree: Int) raises:
        """The element `el` over the cell whose degree 1 element is `geo`, `bs` unknowns a node, rules exact to `qdegree`."""
        var spec = List[Int](length=FQ_WORDS, fill=0)
        var ints = List[Int32](length=FQ_WORDS + FB_COUNT, fill=Int32(0))
        spec[FQ_KIND] = el.kind
        spec[FQ_D] = el.d
        spec[FQ_NV] = el.nv
        spec[FQ_NB] = el.nb
        spec[FQ_BS] = bs
        spec[FQ_DEGREE] = el.degree
        spec[FQ_BAD] = FQ_WORDS
        spec[FQ_NE] = el.ne
        spec[FQ_NFC] = el.nfc
        spec[FQ_INNER] = el.inner
        spec[FQ_PER_EDGE] = el.per
        spec[FQ_NF] = el.nf
        spec[FQ_NFV] = el.nfv
        spec[FQ_NFD] = el.nfd
        spec[FQ_NODETAB] = len(ints)
        ints.extend(Span(el.nodes))
        spec[FQ_GEOTAB] = len(ints)
        ints.extend(Span(geo.nodes))
        spec[FQ_EDGES] = len(ints)
        ints.extend(Span(el.edges))
        spec[FQ_FACES] = len(ints)
        ints.extend(Span(el.faces))
        spec[FQ_FVERTS] = len(ints)
        ints.extend(Span(el.fverts))
        spec[FQ_FDOFS] = len(ints)
        ints.extend(Span(el.fdofs))
        var shape = fem_cell_shape(el.kind)
        var rule = fem_rule(shape, fem_gauss_count(shape, qdegree))
        var words = fem_table(el, geo, rule)
        spec[FQ_TABLE] = 0
        spec[FQ_NQ] = rule.count()
        spec[FQ_ROW] = fr_words(el.nv, el.nb)
        var side = fem_facet_shape(el.kind)
        var facet_rule = fem_rule(side, fem_gauss_count(side, qdegree))
        var facet_rows = fem_facet_table(el, geo, facet_rule)
        spec[FQ_FTABLE] = len(words)
        spec[FQ_NFQ] = facet_rule.count()
        words.extend(Span(facet_rows))
        for k in range(FQ_WORDS):  # small-loop(the description's numbers)
            ints[k] = Int32(spec[k])
        self.nfv = el.nfv
        self.nb = el.nb
        self.plan_at = 0
        self.plan_slots = 0
        self.scratch_at = 0
        self.args_at = 0
        self.args_count = 0
        self.lent = False
        self.spec = spec^
        self.stale = False
        self.m = SparseMaker[FemBody](ints^, words^, 0, 0, True)

    # ---- the description

    def set(mut self, k: Int, v: Int):
        self.spec[k] = v
        self.stale = True

    def get(self, k: Int) -> Int:
        return self.spec[k]

    def flush(mut self) raises:
        """The host's description to the column, where a step reads it. Waits: the words sent are this call's own list. Every
        place in it is an int32 word: a call whose arena has grown past them is refused here, before a step reads one."""
        if not self.stale:
            return
        self.stale = False
        fem_describe(self.m, self.spec, 0)

    # ---- the steps

    def step[STEP: Int](mut self, count: Int, work: Int, a1: Int = 0, a2: Int = 0, a3: Int = 0, a4: Int = 0, a5: Int = 0,
                        a6: Int = 0, a7: Int = 0) raises:
        """Items 0 .. count - 1 of a finite element step; `work` its scalar operations in all, about (they size the host's
        split)."""
        if count < 1:
            return
        self.flush()
        self.m.run.run[fem_step_number(STEP, Self.WIDE)](count, work, StepInts(0, a1, a2, a3, a4, a5, a6, a7))

    def take(mut self, address: Int, count: Int, lent: Bool) raises -> Int:
        """`count` 32-bit words of the caller's, their bits as they are, into the arena: where they stand. `lent`: they lie
        on the device. Waits."""
        var at = self.m.take_ints(count)
        if count < 1 or address == 0:
            return at
        if lent:
            self.lent = True
        self._copied(address, at, count, lent)
        return at

    def _copied(mut self, address: Int, at: Int, count: Int, lent: Bool) raises:
        """`count` 32-bit words from `address` (`lent`: on the device) to the arena's from `at` on. Waits."""
        comptime if _DEVICE:
            var own = self.m.run.on_i[0].create_sub_buffer[DType.int32](at, count)
            if lent:
                var theirs = device_view[DType.int32](self.m.run.ctx[0], address, count)
                self.m.run.ctx[0].enqueue_copy(dst_buf=own, src_buf=theirs)
                self.m.run.ctx[0].synchronize()
                _ = theirs^  # views, read by the copy the wait ended
            else:
                self.m.run.ctx[0].enqueue_copy(dst_buf=own, src_ptr=MutPointer[Int32, MutAnyOrigin](unsafe_from_address=address))
                self.m.run.ctx[0].synchronize()
            _ = own^
        else:
            fn_lent[DType.int32](Int(self.m.run.i.unsafe_ptr()) + 4 * at, count).copy_from(fn_lent[DType.int32](address, count))

    def numbers(mut self, count: Int) raises -> Int:
        """Room for `count` more numbers of the call: their place among the arena's words W (uncleared)."""
        comptime if Self.WIDE:
            return (self.m.take_ints(2 * count + 1) + 1) // 2  # (the next even int32 word)
        else:
            return self.m.take_ints(count)

    def take_numbers(mut self, address: Int, count: Int, dtype_word: Int) raises -> Int:
        """`count` float32 or float64 numbers of the caller's (`dtype_word`: their dtype in the request, with its device bit) as
        numbers of the call in the arena: their place. Waits."""
        var at = self.numbers(count)
        if count < 1 or address == 0:
            return at
        var there = on_device(dtype_word)
        if there:
            self.lent = True
        var given = StepperGiven[Self.W](address, count, dtype_word)
        comptime EACH = stepper_bytes[Self.W]() // 4
        self._copied(given.address, EACH * at, EACH * count, there)
        _ = given^  # its copy, where it made one, is read by the copy the wait ended
        return at

    def taken(mut self, x: FnArray) raises -> Int:
        """`take_numbers` of an array of the request, as `fn_array` reads it (its dtype with the device bit)."""
        return self.take_numbers(x.address, x.count(), x.dtype)

    def put_words(mut self, var values: List[UInt64]) raises -> Int:
        """A few 64-bit words of the host's into the arena: their word at. Waits."""
        var count = len(values)
        var at = self.m.take_words(count)
        if count < 1:
            return at
        comptime if _DEVICE:
            var own = self.m.run.on_u[0].create_sub_buffer[DType.uint64](at, count)
            self.m.run.ctx[0].enqueue_copy(dst_buf=own, src_ptr=MutPointer[UInt64, MutAnyOrigin](
                unsafe_from_address=Int(values.unsafe_ptr())))
            self.m.run.ctx[0].synchronize()
            _ = own^  # a view, read by the copy the wait ended
            _ = len(values)
        else:
            for k in range(count):  # small-loop(a few numbers of the host's)
                self.m.run.u[at + k] = values[k]
        return at

    def put_ints(mut self, var values: List[Int32]) raises -> Int:
        """A small table of the host's into the arena: where it stands. Waits."""
        var at = self.take(Int(values.unsafe_ptr()), len(values), False)
        _ = len(values)  # read through its address above
        return at

    def give(mut self, part: FemPart, address: Int, there: Bool, dtype: Int) raises:
        """The numbers of `part`, of MEMBER dtype `dtype`, to the answer at `address`: its own device words, published (`there`),
        or host memory. Waits."""
        if part.count < 1:
            return
        var each = 2 if dtype == MEMBER_F64 else 1  # the int32 words of one
        comptime if _DEVICE:
            if there:
                var words = answer_words[DType.int32](self.m.run.ctx[0], address, each * part.count, True)
                var own = self.m.run.on_i[0].create_sub_buffer[DType.int32](each * part.at, each * part.count)
                self.m.run.ctx[0].enqueue_copy(dst_buf=words, src_buf=own)
                answer_land(self.m.run.ctx[0], words, address, part.count, True, dtype)
                self.m.run.ctx[0].synchronize()
                _ = own^  # views, read by the copy the wait ended
                _ = words^
                return
        var made = self.m.run.ints(each * part.at, each * part.count)
        fn_lent[DType.int32](address, each * part.count).copy_from(Span(made))

    def place(self, part: FemPart) -> Int:
        """The address of `part` on this library's column, until the arena grows: read by the caller while it holds the run."""
        comptime if _DEVICE:
            return Int(self.m.run.on_i[0].unsafe_ptr()) + 4 * part.at
        else:
            return Int(self.m.run.i.unsafe_ptr()) + 4 * part.at

    def flags(mut self) raises -> List[Int32]:
        """The call's flags (fem/words.mojo FB_*). Waits."""
        self.flush()
        return self.m.run.ints(self.spec[FQ_BAD], FB_COUNT)

    def zeros(mut self, count: Int) raises -> Int:
        """`count` int32 words of 0: where they stand."""
        var at = self.m.take_ints(count)
        self.step[FE_ZERO_INTS](count, count, at)
        return at

    def zero_numbers(mut self, count: Int) raises -> Int:
        """`count` numbers of the call, 0: their place."""
        comptime EACH = stepper_bytes[Self.W]() // 4
        var at = self.numbers(count)
        self.step[FE_ZERO_INTS](EACH * count, EACH * count, EACH * at)
        return at

    def zero_words(mut self, count: Int) raises -> Int:
        var at = self.m.take_words(count)
        self.step[FE_ZERO_WORDS](count, count, at)
        return at

    def narrow(mut self, at: Int, count: Int) raises -> FemPart:
        """The `count` 64-bit numbers from word `at` on as numbers of the call."""
        var to = self.numbers(count)
        self.step[FE_NARROW](count, 4 * count, at, to)
        return FemPart(to, count)

    def sorted(mut self, key: Int, n: Int) raises -> Tuple[Int, Int, Int]:
        """(the stable order of the n keys, the offsets of the distinct ones, how many those are)."""
        var order = self.m.order(key, n)
        if n == 0:
            var none = self.zeros(1)
            return (order, none, 0)
        var head = self.m.heads(key, order, n)
        return (order, head[0], head[1])

    def ranks(mut self, order: Int, offsets: Int, n: Int) raises -> Int:
        """Of each of the n items the number of its key among the distinct ones."""
        var at = self.m.take_ints(n)
        self.step[FE_RANK](n, 2 * n, order, offsets, at)
        return at

    # ---- the mesh

    def mesh(mut self, points: Int, vertices: Int, cells: Int, count: Int) raises:
        """The mesh's arrays in the arena: checked on the column (an index out of range, a number that is none)."""
        self.set(FQ_POINTS, points)
        self.set(FQ_VERTS_N, vertices)
        self.set(FQ_CELLS, cells)
        self.set(FQ_CELLS_N, count)
        self.set(FQ_DOFMAP, cells)
        self.set(FQ_NODES_N, vertices)
        var d = self.spec[FQ_D]
        var nv = self.spec[FQ_NV]
        self.step[FE_CHECK_INDEX](count, 2 * count * nv, cells, nv, vertices)
        self.step[FE_CHECK_NUMBERS](vertices * d, vertices * d, points)

    def all_used(mut self) raises:
        """A point that is no cell's vertex raises a flag."""
        var vertices = self.spec[FQ_VERTS_N]
        var count = self.spec[FQ_CELLS_N] * self.spec[FQ_NV]
        var marks = self.zeros(vertices)
        self.step[FE_MARK_USED](count, 2 * count, self.spec[FQ_CELLS], marks)
        self.step[FE_ALL_USED](vertices, vertices, marks)

    def number(mut self) raises:
        """The numbers of the mesh's edges and, where the element has a node on them, its faces: the sorted keys, each
        item's rank, and how many there are."""
        var cells = self.spec[FQ_CELLS_N]
        var n = cells * self.spec[FQ_NE]
        fem_sized("function_space", n)
        var key = self.m.take_words(n)
        self.set(FQ_EKEY, key)
        self.step[FE_EDGE_KEY](n, 8 * n)
        var found = self.sorted(key, n)
        self.set(FQ_EORDER, found[0])
        self.set(FQ_EPREFIX, found[1])
        self.set(FQ_ECOUNT, n)
        self.set(FQ_EUNIQUE, found[2])
        var edge_rank = self.ranks(found[0], found[1], n)
        self.set(FQ_ERANK, edge_rank)
        var faces = cells * self.spec[FQ_NFC]
        self.set(FQ_FCOUNT, faces)
        if faces > 0 and self.nfv == 3:  # (a tetrahedron's faces are its facets, sorted as `boundary` sorts them)
            fem_sized("function_space", faces)
            var held = self._twice[FE_CELL_FACET_KEY](faces)
            self.set(FQ_FORDER, held[1])
            self.set(FQ_FPREFIX, held[2])
            self.set(FQ_FUNIQUE, held[3])
            var face_rank = self.ranks(held[1], held[2], faces)
            self.set(FQ_FRANK, face_rank)
        elif faces > 0:
            var face_key = self.m.take_words(faces)
            self.set(FQ_FKEY, face_key)
            self.step[FE_FACE_KEY](faces, 16 * faces)
            var held = self.sorted(face_key, faces)
            self.set(FQ_FORDER, held[0])
            self.set(FQ_FPREFIX, held[1])
            self.set(FQ_FUNIQUE, held[2])
            var face_rank = self.ranks(held[0], held[1], faces)
            self.set(FQ_FRANK, face_rank)

    def nodes(mut self) raises -> Int:
        """The nodes of the element of degree 2 or 3 on every cell (after `number`); how many the mesh has."""
        var cells = self.spec[FQ_CELLS_N]
        var to = self.m.take_ints(cells * self.nb)
        self.set(FQ_DOFMAP, to)
        self.step[FE_DOFMAP](cells, 4 * cells * self.nb)
        var count = (self.spec[FQ_VERTS_N] + self.spec[FQ_PER_EDGE] * self.spec[FQ_EUNIQUE]
                     + (self.spec[FQ_FUNIQUE] if self.spec[FQ_NFC] != 0 else 0) + self.spec[FQ_INNER] * cells)
        fem_sized("function_space", count * 3)
        self.set(FQ_NODES_N, count)
        return count

    def map_of(mut self, el: FemElement) raises -> Tuple[Int, Int]:
        """(where the nodes of the element `el` of degree 2 or 3 stand, a row a cell; how many the mesh has), the edges and faces of the run's own
        element, of as high a degree, being numbered (`number`). For a run of several elements on one mesh."""
        self.set(FQ_NB, el.nb)
        self.set(FQ_NFC, el.nfc)
        self.set(FQ_INNER, el.inner)
        self.set(FQ_PER_EDGE, el.per)
        self.nb = el.nb
        var count = self.nodes()
        return (self.spec[FQ_DOFMAP], count)

    def node_points(mut self) raises -> FemPart:
        """The coordinates of every node: a vertex's own, the middle (of degree 3 the thirds) of an edge, the middle of a face, of a cell."""
        var d = self.spec[FQ_D]
        var count = self.spec[FQ_NODES_N]
        var to = self.numbers(count * d)
        self.step[FE_NODE_VERTEX](self.spec[FQ_VERTS_N], self.spec[FQ_VERTS_N] * d, to)
        if self.spec[FQ_DEGREE] >= 2:
            self.step[FE_NODE_EDGE](self.spec[FQ_ECOUNT], 8 * self.spec[FQ_ECOUNT], to)
            self.step[FE_NODE_FACE](self.spec[FQ_FCOUNT], 16 * self.spec[FQ_FCOUNT], to)
            if self.spec[FQ_INNER] != 0:
                self.step[FE_NODE_INNER](self.spec[FQ_CELLS_N], 32 * self.spec[FQ_CELLS_N], to)
        return FemPart(to, count * d)

    def _twice[STEP: Int](mut self, n: Int) raises -> Tuple[Int, Int, Int, Int]:
        """The n facets of step STEP's keys sorted: (the keys' word at, their order, the offsets of the distinct ones, how
        many those are). A triangle is sorted by its two least vertices and then by their rank and its third; the first
        stage's keys, order and offsets stay in the description for the lookups."""
        var key = self.m.take_words(n)
        self.step[STEP](n, 16 * n, key, 0, 0)
        if self.nfv != 3:
            var found = self.sorted(key, n)
            return (key, found[0], found[1], found[2])
        var first = self.sorted(key, n)
        var rank = self.ranks(first[0], first[1], n)
        self.set(FQ_TKEY1, key)
        self.set(FQ_TORDER1, first[0])
        self.set(FQ_TPREFIX1, first[1])
        var second = self.m.take_words(n)
        self.step[STEP](n, 16 * n, second, 1, rank)
        var found = self.sorted(second, n)
        return (second, found[0], found[1], found[2])

    def tagged(mut self, facets: Int, count: Int, tags: Int, tag: Int, every: Bool) raises:
        """The caller's facets that carry `tag` (`every`: all of them), sorted, for the cells to find theirs among."""
        self.set(FQ_FACETS, facets)
        self.set(FQ_FACETS_N, count)
        self.set(FQ_TAGS, tags)
        self.set(FQ_TAG, tag)
        self.set(FQ_TAG_ANY, 1 if every else 0)
        self.step[FE_CHECK_INDEX](count, 2 * count * self.nfv, facets, self.nfv, self.spec[FQ_VERTS_N])
        var found = self._twice[FE_GIVEN_FACET_KEY](count)
        self.set(FQ_TKEY, found[0])
        self.set(FQ_TORDER, found[1])
        self.set(FQ_TCOUNT, count)
        var hits = self.zeros(max(count, 1))
        self.set(FQ_THITS, hits)

    def tagged_none(mut self) raises:
        """No facet carries a tag: a form over a cell's volume reads none."""
        self.set(FQ_TCOUNT, 0)

    def hits(mut self) raises:
        """Every tagged facet was found by one cell, or a flag is raised."""
        self.step[FE_HITS](self.spec[FQ_TCOUNT], 2 * self.spec[FQ_TCOUNT])

    def boundary(mut self, grid: Bool) raises -> Tuple[FemPart, FemPart]:
        """(the facets that one cell alone has, their tags): 1, or (`grid`) the side of the box they lie on."""
        var n = self.spec[FQ_CELLS_N] * self.spec[FQ_NF]
        fem_sized("create_mesh", n)
        var found = self._twice[FE_CELL_FACET_KEY](n)
        var flags = self.m.take_ints(scan_room(n))
        self.step[FE_SINGLE](n, 4 * n, found[2], flags, n)
        var count = self.m.scan(flags, n) if n > 0 else 0
        var facets = self.m.take_ints(count * self.nfv)
        var tags = self.m.take_ints(count)
        self.step[FE_TAKE_FACET](n, 8 * n, found[1], flags, facets, tags, 1 if grid else 0)
        return (FemPart(facets, count * self.nfv), FemPart(tags, count))

    def children(mut self, per: Int) raises -> FemPart:
        """The cells every cell is cut in (the description's table), by the nodes of the degree 2 element."""
        var nv = self.spec[FQ_NV]
        var count = self.spec[FQ_CELLS_N] * per
        fem_sized("refine", count * nv)
        var to = self.m.take_ints(count * nv)
        self.step[FE_CHILD](count, 2 * count * nv, self.spec[FQ_DOFMAP], to)
        return FemPart(to, count * nv)

    def facet_children(mut self, per: Int) raises -> Tuple[FemPart, FemPart]:
        """(the facets every given facet is cut in, their tags, the parent's)."""
        var count = self.spec[FQ_FACETS_N] * per
        var to = self.m.take_ints(count * self.nfv)
        var tags = self.m.take_ints(count)
        self.step[FE_CHILD_FACET](count, 64 * count * self.nfv, to, tags)
        return (FemPart(to, count * self.nfv), FemPart(tags, count))

    def marked(mut self, bs: Int, component: Int) raises -> FemPart:
        """The unknowns of the nodes on the tagged facets, ascending: every component, or one."""
        var count = self.spec[FQ_NODES_N]
        var marks = self.m.take_ints(scan_room(count))
        self.step[FE_ZERO_INTS](count, count, marks)
        self.step[FE_MARK_DOFS](self.spec[FQ_CELLS_N], 64 * self.spec[FQ_CELLS_N] * self.spec[FQ_NF], marks)
        self.hits()
        var kept = self.m.scan(marks, count) if count > 0 else 0
        var each = bs if component < 0 else 1
        var to = self.m.take_ints(kept * each)
        self.step[FE_TAKE_DOFS](count, 2 * count, marks, to, bs, component)
        return FemPart(to, kept * each)

    # ---- a program's values

    def program(mut self, var plan: List[Scalar[Self.W]], args: Int, count: Int, facets: Bool) raises:
        """The caller's program asked at every point of every cell (of every facet of every cell): its plan and its other
        inputs' numbers (`count` of them at `args`) go into the arena, its values where the forms read them."""
        comptime EACH = stepper_bytes[Self.W]() // 4
        var d = self.spec[FQ_D]
        var cells = self.spec[FQ_CELLS_N]
        var rows = self.spec[FQ_NF] * self.spec[FQ_NFQ] if facets else self.spec[FQ_NQ]
        var table = self.spec[FQ_FTABLE] if facets else self.spec[FQ_TABLE]
        fem_sized("assemble", cells * rows * d)
        var at = self.numbers(cells * rows * d)
        self.set(FQ_XQ, at)
        self.set(FQ_PROWS, rows)
        self.step[FE_QPOINTS](cells, 4 * cells * rows * d * self.spec[FQ_NV], table, rows)
        var values = self.numbers(cells * rows)
        self.set(FQ_PVAL, values)
        self.set(FQ_PROGRAM, 1)
        self.plan_at = self.numbers(len(plan))
        self._copied(Int(plan.unsafe_ptr()), EACH * self.plan_at, EACH * len(plan), False)
        self.plan_slots = word_int(plan[UH_SLOTS])  # (and the plan was read through its address above)
        self.args_at = args
        self.args_count = count
        self.scratch_at = self.numbers(cells * 2 * self.plan_slots)
        self._program[False](0, 0)

    def _program[BACK: Bool](mut self, to_place: Int, to_args: Int) raises:
        """The program's launch, a thread a cell: its values, or (BACK) its gradient in the place and in its other inputs'
        numbers at every point, times what reached its value there."""
        self.flush()
        var cells = self.spec[FQ_CELLS_N]
        var rows = self.spec[FQ_PROWS]
        var d = self.spec[FQ_D]
        var q = StepInts(self.plan_at, self.scratch_at, self.spec[FQ_XQ], self.args_at, self.args_count,
                         self.spec[FQ_PBAR] if BACK else self.spec[FQ_PVAL], to_place, to_args)
        var work = cells * rows * 16 * self.plan_slots
        comptime if _DEVICE:
            var view = self.m.run.on_i[0].create_sub_buffer[Self.W](0, self.m.room_ints // (stepper_bytes[Self.W]() // 4))
            self.m.run.ctx[0].enqueue_function[fem_program_kernel[BACK, Self.W]](
                Int64(cells), Int64(rows), Int64(d), Int64(self.plan_slots), Int64(q.a0), Int64(q.a1), Int64(q.a2),
                Int64(q.a3), Int64(q.a4), Int64(q.a5), Int64(q.a6), Int64(q.a7), view.unsafe_ptr(),
                grid_dim=(cells + FE_TPB - 1) // FE_TPB, block_dim=FE_TPB)
            self.m.run.ctx[0].synchronize()
            _ = view^  # a view, read by the launch the wait ended
        else:
            var w = stepper_words[Self.W](Int(self.m.run.i.unsafe_ptr())).unsafe_origin_cast[MutAnyOrigin]()
            var slots = self.plan_slots

            def one(t: Int) {imm w, imm q, imm rows, imm d, imm slots}:
                fem_program_item[BACK, Self.W](t, rows, d, slots, q, w)

            host_items(one, cells, work)

    # ---- the forms

    def coefficient(mut self, mode: Int, at: Int, comps: Int):
        self.set(FQ_COEF_MODE, mode)
        self.set(FQ_COEF, at)
        self.set(FQ_COEF_COMPS, comps)

    def _work(self) -> Int:
        """The scalar operations of a form over every cell, about."""
        var n = self.nb * self.spec[FQ_BS]
        var points = max(self.spec[FQ_NQ], self.spec[FQ_NF] * self.spec[FQ_NFQ])
        return self.spec[FQ_CELLS_N] * points * (8 * n * n + 64 * self.nb + 256)

    def _scratch(mut self) raises:
        var each = fem_scratch_words(self.nb)
        self.set(FQ_SCRATCH_WORDS, each)
        var at = self.m.take_words(self.spec[FQ_CELLS_N] * each)
        self.set(FQ_SCRATCH, at)

    def entries[FORM: Int](mut self) raises -> _At:
        """The entries every cell gives to the matrix of FORM, cell by cell: unmerged."""
        var n = self.nb * self.spec[FQ_BS]
        var count = self.spec[FQ_CELLS_N] * n * n
        fem_sized("assemble_matrix", count)
        var rows = self.m.take_ints(2 * count)
        var values = self.m.take_words(count)
        self.set(FQ_ROWS, rows)
        self.set(FQ_COLS, rows + count)
        self.set(FQ_VALUES, values)
        self._scratch()
        self.step[FORM](self.spec[FQ_CELLS_N], self._work())
        return _At(count, rows, rows + count, values)

    def matrix[FORM: Int](mut self) raises -> FemMatrix:
        """The matrix of FORM in CSR: the entries that share a place added in the cells' order (module note)."""
        var order = self.spec[FQ_NODES_N] * self.spec[FQ_BS]
        var given = self.entries[FORM]()
        if given.count == 0:
            var offsets = self.zeros(order + 1)
            var nothing = self.m.take_ints(0)
            return FemMatrix(offsets, nothing, nothing, 0, order)
        var merged = self.m.lines(given, order, order, False)
        var data = self.narrow(merged[0].value, merged[0].count)
        return FemMatrix(merged[1], merged[0].col, data.at, merged[0].count, order)

    def _dense(mut self, given: _At, order: Int) raises -> Int:
        """The entries of a matrix of one column as a table of `order` 64-bit numbers, those of one row added in their
        order: its word at."""
        var table = self.zero_words(order)
        if given.count > 0:
            var merged = self.m.lines(given, order, 1, False)
            self.step[FE_SPREAD](merged[0].count, 2 * merged[0].count, merged[0].row, merged[0].value, table)
        return table

    def vector[FORM: Int](mut self) raises -> FemPart:
        """The vector of FORM."""
        var order = self.spec[FQ_NODES_N] * self.spec[FQ_BS]
        var n = self.nb * self.spec[FQ_BS]
        var count = self.spec[FQ_CELLS_N] * n
        fem_sized("assemble_vector", count)
        var rows = self.m.take_ints(2 * count)
        var values = self.m.take_words(count)
        self.set(FQ_ROWS, rows)
        self.set(FQ_COLS, rows + count)
        self.set(FQ_VALUES, values)
        self._scratch()
        self.step[FORM](self.spec[FQ_CELLS_N], self._work())
        return self.narrow(self._dense(_At(count, rows, rows + count, values), order), order)

    def factors(mut self, given: _At) raises -> FemPart:
        """The two factors of a form as a product, G^T B G, in CSR, each its offsets, columns and values, numbers of the call, one behind
        another: G (the cells' unknowns x the mesh's, one 1 a row) takes the unknowns to every cell's own, B holds the cells'
        matrices `given` (`entries`) side by side on the diagonal. Every word is made by a step. Where the values begin is operators/words.mojo
        `held_numbers`, and B stands `factors_first` words behind G."""
        comptime EACH = stepper_bytes[Self.W]() // 4
        var n = self.nb * self.spec[FQ_BS]
        var rows = self.spec[FQ_CELLS_N] * n
        var g = self.factors_first(rows)
        var behind = held_numbers(rows, rows * n, Self.WIDE)
        var total = g + behind + EACH * rows * n
        fem_sized("assemble_operator", total)
        var at = self.m.take_ints(total + EACH - 1)
        at += at % EACH  # (a float64 number begins at an even word)
        self.step[FE_PLACES](rows + 1, 4 * (rows + 1), at, 1, 1, 1)
        self.step[FE_GATHER_MAP](rows, 4 * rows, at + rows + 1)
        self.step[FE_ONES](rows, 4 * rows, (at + held_numbers(rows, rows, Self.WIDE)) // EACH)
        var b = at + g
        self.step[FE_PLACES](rows + 1, 4 * (rows + 1), b, 1, n, 1)
        self.step[FE_PLACES](rows * n, 4 * rows * n, b + rows + 1, n * n, n, n)
        self.step[FE_NARROW](rows * n, 4 * rows * n, given.value, (b + behind) // EACH)
        return FemPart(at, total)

    def factors_first(self, rows: Int) -> Int:
        """The 32-bit words of `factors`' G, of so many rows."""
        return held_numbers(rows, rows, Self.WIDE) + stepper_bytes[Self.W]() // 4 * rows

    # ---- the way back

    def places(mut self) raises -> Int:
        """Of every entry a cell gives to a matrix, the stored entry it is added to; how many stored entries there are."""
        var n = self.nb * self.spec[FQ_BS]
        var order = self.spec[FQ_NODES_N] * self.spec[FQ_BS]
        var count = self.spec[FQ_CELLS_N] * n * n
        fem_sized("assemble_vjp", count)
        var rows = self.m.take_ints(2 * count)
        var values = self.m.take_words(count)
        self.set(FQ_ROWS, rows)
        self.set(FQ_COLS, rows + count)
        self.set(FQ_VALUES, values)
        self.step[FE_OPEN_MATRIX](self.spec[FQ_CELLS_N], 4 * count)
        var key = self.m.take_words(count)
        self.flush()
        self.m.run.run[MK_KEY_LINE](count, 2 * count, StepInts(rows, rows + count, order, key))
        var found = self.sorted(key, count)
        var place = self.ranks(found[0], found[1], count)
        self.set(FQ_PLACE, place)
        return found[2]

    def pull[FORM: Int](mut self, grad: Int) raises:
        """The gradient at `grad` (numbers of the call: of the stored entries, after `places`, or of the vector's numbers) back to every
        cell's partial gradients, and through the program where there is one."""
        var cells = self.spec[FQ_CELLS_N]
        var nv = self.spec[FQ_NV]
        var d = self.spec[FQ_D]
        self.set(FQ_GRAD, grad)
        self._scratch()
        var to_points = self.m.take_words(cells * nv * d)
        var to_coefficient = self.m.take_words(cells * self._width(self.spec[FQ_COEF_MODE], self.spec[FQ_COEF_COMPS]))
        var to_lambda = self.m.take_words(cells * self._width(self.spec[FQ_LAM_MODE], 1))
        var to_velocity = self.m.take_words(cells * self._width(self.spec[FQ_VEL_MODE], d))
        self.set(FQ_XBAR, to_points)
        self.set(FQ_CBAR, to_coefficient)
        self.set(FQ_LBAR, to_lambda)
        self.set(FQ_VBAR, to_velocity)
        if self.spec[FQ_PROGRAM] != 0:
            var to_program = self.numbers(cells * self.spec[FQ_PROWS])
            self.set(FQ_PBAR, to_program)
        var work = 3 * self._work()
        self.step[FORM](cells, work)

    def _width(self, mode: Int, comps: Int) -> Int:
        if mode == FM_NONE:
            return 0
        return (self.spec[FQ_NV] if mode == FM_VERTEX else 1) * comps

    def program_back(mut self, facets: Bool) raises -> FemPart:
        """What reached the program's values, back through it (after `pull`): to the vertices by its gradient in the place,
        and the gradient in its other inputs' numbers."""
        var cells = self.spec[FQ_CELLS_N]
        var rows = self.spec[FQ_PROWS]
        var d = self.spec[FQ_D]
        var to_place = self.numbers(cells * rows * d)
        var to_args = self.numbers(cells * rows * max(self.args_count, 1))
        self.set(FQ_PGRAD, to_place)
        self._program[True](to_place, to_args)
        self.step[FE_PROGRAM_PLACE](cells, 4 * cells * rows * d * self.spec[FQ_NV],
                                    self.spec[FQ_FTABLE] if facets else self.spec[FQ_TABLE], rows)
        if self.args_count == 0:
            return FemPart(self.m.take_ints(0), 0)
        var sums = self.m.take_words(cells * self.args_count)
        self.step[FE_WIDE_SUM](cells, 2 * cells * rows * self.args_count, to_args, rows, self.args_count, sums)
        var totals = self.m.take_words(self.args_count)
        for j in range(self.args_count):  # driver-loop: over the program's numbers
            self._fold(sums, cells, self.args_count, j, totals + j)
        return self.narrow(totals, self.args_count)

    def _fold(mut self, at: Int, count: Int, stride: Int, offset: Int, to: Int) raises:
        """The sum of `count` numbers, `stride` apart from word `at` + `offset` on, to word `to`: in runs of FE_RUN, the runs'
        sums again."""
        var source = at
        var many = count
        var apart = stride
        var first = offset
        while many > FE_RUN:  # driver-loop: over the rounds of the fold
            var runs = (many + FE_RUN - 1) // FE_RUN
            var sums = self.m.take_words(runs)
            self.step[FE_FOLD](runs, 2 * many, source, many, sums, apart, first)
            source = sums
            many = runs
            apart = 1
            first = 0
        self.step[FE_FOLD](1, 2 * many, source, many, to, apart, first)

    def field_back(mut self, mode: Int, bar: Int, comps: Int) raises -> FemPart:
        """The cells' partial gradients in a coefficient (word at `bar`) as the gradient of what was given: one number a
        component, a cell's, or a vertex's (the cells' parts added in their order)."""
        var cells = self.spec[FQ_CELLS_N]
        if mode == FM_NONE:
            return FemPart(self.m.take_ints(0), 0)
        if mode == FM_CONSTANT:
            var totals = self.m.take_words(comps)
            for j in range(comps):  # driver-loop: over the components
                self._fold(bar, cells, comps, j, totals + j)
            return self.narrow(totals, comps)
        if mode != FM_VERTEX:
            return self.narrow(bar, cells * comps)
        return self._to_vertices(bar, comps)

    def _to_vertices(mut self, bar: Int, comps: Int) raises -> FemPart:
        var nv = self.spec[FQ_NV]
        var count = self.spec[FQ_CELLS_N] * nv * comps
        var order = self.spec[FQ_VERTS_N] * comps
        var rows = self.m.take_ints(2 * count)
        self.step[FE_EMIT_NODE](count, 4 * count, comps, rows, rows + count)
        return self.narrow(self._dense(_At(count, rows, rows + count, bar), order), order)

    def points_back(mut self) raises -> FemPart:
        """The cells' partial gradients in their vertices as the gradient in the mesh's points."""
        return self._to_vertices(self.spec[FQ_XBAR], self.spec[FQ_D])

    # ---- a constrained system

    def constrained(mut self, a: FemMatrix, b: Int, dofs: FemPart, values: Int, given: Int) raises -> Tuple[FemPart, FemPart]:
        """(the values of A, b) with the unknowns `dofs` held at `values` (`given` 0: at 0, 1: all at one number, 2: one
        each): the rows and columns of those unknowns are those of the identity, the columns' parts are taken to b, and b
        holds the values there. A's pattern stays."""
        var marks = self.zeros(a.n)
        var table = self.numbers(a.n)  # (read where `marks` says an unknown is held alone)
        self.step[FE_BC_MARK](dofs.count, 4 * dofs.count, dofs.at, values, given, marks, table, a.n)
        var b_to = self.numbers(a.n)
        var data_to = self.numbers(a.nnz)
        self.step[FE_BC_VECTOR](a.n, 4 * (a.nnz + a.n), a.indptr, a.indices, a.data, b, marks, table, b_to)
        self.step[FE_BC_MATRIX](a.n, 4 * (a.nnz + a.n), a.indptr, a.indices, a.data, b, marks, table, data_to)
        return (FemPart(data_to, a.nnz), FemPart(b_to, a.n))
