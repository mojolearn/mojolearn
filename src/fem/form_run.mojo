# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FORM GIVEN AS PROGRAMS, ON A MESH (lane S12, 2027-01-01): `FormRunOf`, one call's spaces, programs and lists of items over the arena of a
finite element call (fem/run.mojo `FemRun`), and what is made of them: the residual, its derivative along a direction, its transposed
product, its matrix, the gradients in everything it was made from. The steps are fem/form_cells.mojo's, the program's sweeps
fem/form_program.mojo's.

AN EVALUATION of a part (the cells, the tagged facets, the facets between cells): the inputs of every point are made (FM_INPUTS), the program
runs on them, the answers are summed into the item's numbers (FM_SUM). The items of all parts stand in one list, whose numbers are added into
the unknowns by one step (`gather`): a thread an unknown adds its entries in the order of the items.

MADE ONCE A CALL: the spaces' nodes; the order of the entries by unknown (`open_vector`), and of a matrix by row and column (`open_matrix`). Newton's
iteration and a Krylov solve run their evaluations over that; an evaluation allocates nothing and waits for nothing.

THE ORDER OF EVERY SUM is fixed: points in the rule's order, entries in the items' (cells, boundary facets in the order of their sorted keys, facets
between cells in the order of theirs). So every number is the same word on the host and on every GPU.

LIFETIMES: the arena owns every buffer a launch reads. No state: a second binary compiling this file holds nothing."""
from core.d64_words import dsqrt, dv
from core.fn_entry_kit import fn_lent
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.step_run import StepInts
from fem.form_program import PV_ALONG, PV_BACK, PV_BACK_ALONG, PV_SLOPES, PV_VALUES, FormAsk, form_program_item, form_program_kernel
from fem.form_words import (
    FF_BASE, FF_BS, FF_COMP, FF_LOCAL, FF_MAP, FF_NB, FF_NODE, FF_ROW, FF_TAB, FF_WORDS, FG_BAD, FG_CELLS_N, FG_COMPS, FG_CORNERS, FG_FIELD,
    FG_FIELDS_N, FG_FVERTS, FG_GD, FG_GIVEN, FG_GIVEN_MODE, FG_GIVEN_N, FG_GMAP, FG_GPTS, FG_GTAB, FG_LOCALS, FG_NF, FG_NFV, FG_NG, FG_NODES,
    FG_NORMALS, FG_NV, FG_PART, FG_ROW, FG_SCR, FG_SCRW, FG_SIDE, FG_TD, FG_VERTS, FG_WORDS, FM_BACK, FM_COTANGENT, FM_DIAGONAL, FM_GATHER,
    FM_GIVEN_BACK, FM_GIVEN_ROWS, FM_HAS_TAG, FM_HOLD, FM_INPUTS, FM_MATRIX, FM_MATRIX_ROWS, FM_OWNER, FM_PAIR, FM_PLACE,
    FM_PLACE_ROWS, FM_ROWS, FM_SQUARE, FM_STARTS, FM_SUM, FM_TAKE_PAIR, FM_TAKE_TAG, FORM_PARTS, FP_BETWEEN, FP_BOUNDARY, FP_CELLS, FT_COLS,
    FT_IN, FT_ITEMS, FT_NQ, FT_OUT, FT_OWN, FT_TABLE, FT_WORDS, form_inputs, form_scratch_words, form_side_words, form_sides, form_slopes,
)
from fem.reference import (
    FemElement, fem_cell_shape, fem_element, fem_facet_points, fem_facet_shape, fem_gauss_count, fem_rule, form_corners, form_normals,
    form_row_words, form_table,
)
from fem.run import FemPart, FemRunOf, fem_describe, fem_sized, fem_step_number
from fem.words import (
    FE_CELL_FACET_KEY, FE_PLACES, FE_TPB, FE_WIDE_SUM, FE_ZERO_WORDS, FM_CELL, FM_CONSTANT, FM_NONE, FQ_BAD, FQ_CELLS, FQ_CELLS_N, FQ_ECOUNT, FQ_FACETS,
    FQ_FACETS_N, FQ_FVERTS, FQ_KIND, FQ_NF, FQ_NFV, FQ_POINTS, FQ_TAG, FQ_TAGS, FQ_VERTS_N,
)
from formats.sparse_lent import words_copy
from formats.sparse_make_body import MK_HEAD, MK_KEY_LINE, MK_MERGE, MK_POINTERS, scan_room
from formats.sparse_make_run import _At
from optimize.stepper_call import stepper_bytes, stepper_words
from usermodel.arith import word_int
from usermodel.words import UH_SLOTS

comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST


struct FormPart(Copyable, Movable):
    """A part of the residual: its program in the arena and where its numbers stand there (all at, but `values`)."""
    var asked: Bool
    var items: Int
    var nq: Int
    var sides: Int
    var width: Int     # a point's inputs before args
    var outs: Int
    var slopes: Int    # of them u and grad u
    var plan: Int
    var slots: Int
    var scratch: Int
    var inputs: Int    # of the last state
    var answers: Int
    var along: Int     # the inputs of a direction
    var moved: Int     # the answers' derivative along it, or what reaches the answers
    var back: Int      # what reaches the inputs
    var steep: Int     # the slopes
    var first: Int     # its entries begin here among all parts'
    var entries: Int   # and are this many (0: the part has none in the list)
    var first_item: Int
    var first_entry: Int  # of a matrix

    def __init__(out self):
        self.asked = False
        self.items = 0
        self.nq = 0
        self.sides = 1
        self.width = 0
        self.outs = 0
        self.slopes = 0
        self.plan = 0
        self.slots = 0
        self.scratch = 0
        self.inputs = 0
        self.answers = 0
        self.along = -1
        self.moved = 0
        self.back = -1
        self.steep = -1
        self.first = 0
        self.entries = 0
        self.first_item = 0
        self.first_entry = 0


struct FormMatrix(ImplicitlyCopyable, Movable):
    """The structure of an assembled matrix and where its numbers go: `entries` numbers of the items, merged into `nnz` stored ones."""
    var entries: Int
    var rows: Int      # at: of every entry; its column `entries` behind
    var values: Int    # word at
    var order: Int
    var heads: Int     # at: the offsets of the distinct places
    var nnz: Int
    var line: Int      # at: the stored entries' rows, their columns `entries` behind
    var stored: Int    # word at
    var indptr: Int

    def __init__(out self):
        self.entries = 0
        self.rows = 0
        self.values = 0
        self.order = 0
        self.heads = 0
        self.nnz = 0
        self.line = 0
        self.stored = 0
        self.indptr = 0


struct FormRunOf[W: DType](Movable):
    """One call's form (module note). W: the word of the call's numbers (fem/run.mojo `FemRunOf`)."""
    comptime EACH = stepper_bytes[Self.W]() // 4  # the int32 words of a number

    var r: FemRunOf[Self.W]
    var at: Int               # the form's description
    var spec: List[Int]
    var stale: Bool
    var degrees: List[Int]    # a field
    var nodes: List[Int]      # of each field
    var parts: List[FormPart]
    var unknowns: Int
    var locals: Int
    var args: Int
    var args_n: Int
    var args_back: Int        # at: what reaches args, args_n an item of all parts
    var items: Int            # of all parts
    var entries: Int          # the items' numbers of all parts
    var order: Int            # of the entries, by unknown
    var starts: Int
    var values: Int           # word at
    var geometry_nodes: Int
    var second: FormPart      # the preconditioner's program (`beside`)
    var first_cols: Int
    var second_cols: Int
    var others: List[Bool]    # whether the facets' programs are asked now, and in the other turn
    var held: List[Bool]

    def __init__(out self, var r: FemRunOf[Self.W], kind: Int, gd: Int, degrees: List[Int], comps: List[Int], qdegree: Int, geometry_degree: Int) raises:
        """The form over the mesh of `r` (its points and cells, `mesh`ed), a field of each degree and number of components, rules exact to
        `qdegree`. The fields' nodes are set by `space`."""
        var geo = fem_element(kind, geometry_degree)
        var spec = List[Int](length=FG_WORDS, fill=0)
        spec[FG_GD] = gd
        spec[FG_TD] = geo.d
        spec[FG_NG] = geo.nb
        spec[FG_GPTS] = r.get(FQ_POINTS)
        spec[FG_GMAP] = r.get(FQ_CELLS)
        spec[FG_CELLS_N] = r.get(FQ_CELLS_N)
        spec[FG_NF] = geo.nf
        spec[FG_NFV] = geo.nfv
        spec[FG_FVERTS] = r.get(FQ_FVERTS)
        spec[FG_FIELDS_N] = len(degrees)
        spec[FG_BAD] = r.get(FQ_BAD)
        spec[FG_VERTS] = r.get(FQ_CELLS)
        spec[FG_NV] = geo.nv
        var tables = List[Int32]()
        tables.extend(Span(geo.nodes))
        var comp = 0
        var local = 0
        var node = 0
        var row = 1 + 4 * geo.nb
        for f in range(len(degrees)):  # small-loop(the fields)
            var el = fem_element(kind, degrees[f])
            var at = FG_FIELD + f * FF_WORDS
            spec[at + FF_NB] = el.nb
            spec[at + FF_BS] = comps[f]
            spec[at + FF_LOCAL] = local
            spec[at + FF_ROW] = row
            spec[at + FF_COMP] = comp
            spec[at + FF_NODE] = node
            spec[at + FF_TAB] = len(tables)
            tables.extend(Span(el.nodes))
            comp += comps[f]
            local += comps[f] * el.nb
            node += el.nb
            row += 4 * el.nb
        spec[FG_COMPS] = comp
        spec[FG_LOCALS] = local
        spec[FG_NODES] = node
        spec[FG_ROW] = form_row_words(geo, degrees, kind)
        spec[FG_SIDE] = form_side_words(node)
        spec[FG_SCRW] = form_scratch_words(node, spec[FG_ROW], gd)
        var tables_at = r.put_ints(tables^)
        spec[FG_GTAB] = tables_at
        for f in range(len(degrees)):  # small-loop(the fields)
            spec[FG_FIELD + f * FF_WORDS + FF_TAB] += tables_at
        # the rules' rows, the normals and the corners of the reference cell
        var shape = fem_cell_shape(kind)
        var rule = fem_rule(shape, fem_gauss_count(shape, qdegree))
        var words = List[UInt64]()
        form_table(geo, degrees, rule.points, rule.weights, words)
        var facet_rows = len(words)
        var side = fem_facet_shape(kind)
        var facet_rule = fem_rule(side, fem_gauss_count(side, qdegree))
        for f in range(geo.nf):  # small-loop(the facets)
            var tangents = List[UInt64](length=6, fill=UInt64(0))
            var points = fem_facet_points(geo, f, facet_rule, tangents)
            form_table(geo, degrees, points, facet_rule.weights, words)
        var normals = len(words)
        words.extend(Span(form_normals(geo)))
        var corners = len(words)
        words.extend(Span(form_corners(geo)))
        var words_at = r.put_words(words^)
        spec[FG_NORMALS] = words_at + normals
        spec[FG_CORNERS] = words_at + corners
        self.parts = List[FormPart]()
        for p in range(FORM_PARTS):  # small-loop(the parts)
            var one = FormPart()
            one.sides = form_sides(p)
            one.nq = rule.count() if p == FP_CELLS else facet_rule.count()
            one.items = r.get(FQ_CELLS_N) if p == FP_CELLS else 0
            spec[FG_PART + p * FT_WORDS + FT_TABLE] = words_at if p == FP_CELLS else words_at + facet_rows
            spec[FG_PART + p * FT_WORDS + FT_NQ] = one.nq
            self.parts.append(one^)
        self.degrees = degrees.copy()
        self.nodes = List[Int](length=len(degrees), fill=0)
        self.unknowns = 0
        self.locals = local
        self.args = 0
        self.args_n = 0
        self.args_back = 0
        self.items = 0
        self.entries = 0
        self.order = 0
        self.starts = 0
        self.values = 0
        self.geometry_nodes = r.get(FQ_VERTS_N)
        self.second = FormPart()
        self.first_cols = 1
        self.second_cols = 1
        self.others = [False, False]
        self.held = [False, False]
        self.at = r.m.take_ints(FG_WORDS)
        self.spec = spec^
        self.stale = True
        self.r = r^

    # ---- the description and the steps

    def set(mut self, k: Int, v: Int):
        self.spec[k] = v
        self.stale = True

    def set_field(mut self, f: Int, k: Int, v: Int):
        self.set(FG_FIELD + f * FF_WORDS + k, v)

    def set_part(mut self, p: Int, k: Int, v: Int):
        self.set(FG_PART + p * FT_WORDS + k, v)

    def step[STEP: Int](mut self, count: Int, work: Int, a1: Int = 0, a2: Int = 0, a3: Int = 0, a4: Int = 0, a5: Int = 0, a6: Int = 0,
                        a7: Int = 0) raises:
        """Items 0 .. count - 1 of a step of the form (fem/form_words.mojo FM_*), `work` its scalar operations in all, about."""
        if count < 1:
            return
        self.r.flush()
        if self.stale:
            self.stale = False
            fem_describe(self.r.m, self.spec, self.at)
        self.r.m.run.run[fem_step_number(STEP, Self.W == DType.uint64)](count, work, StepInts(self.at, a1, a2, a3, a4, a5, a6, a7))

    def _work(self, p: Int) -> Int:
        """The scalar operations of an item of part p, about."""
        return self.parts[p].nq * self.parts[p].sides * (64 * self.spec[FG_NODES] + 256)

    # ---- the spaces

    def space(mut self, dofmap: Int, count: Int, apart: Bool) raises:
        """Every field's nodes: a cell's vertices (degree 1), the caller's `dofmap` of `count` nodes (at; the fields of the highest degree;
        below 0: none), or numbered here. `apart`: every cell has nodes of its own (a discontinuous space)."""
        var cells = self.r.get(FQ_CELLS_N)
        var most = 1
        for f in range(len(self.degrees)):  # small-loop(the fields)
            most = max(most, self.degrees[f])
        var made_at = List[Int](length=4, fill=-1)  # a degree
        var made_count = List[Int](length=4, fill=0)
        made_at[1] = self.r.get(FQ_CELLS)
        made_count[1] = self.r.get(FQ_VERTS_N)
        if dofmap >= 0:
            made_at[most] = dofmap
            made_count[most] = count
        var base = 0
        for f in range(len(self.degrees)):  # small-loop(the fields)
            var k = self.degrees[f]
            var nb = self.spec[FG_FIELD + f * FF_WORDS + FF_NB]
            if apart:
                var own = self.r.m.take_ints(cells * nb)
                self.r.step[FE_PLACES](cells * nb, cells * nb, own, 1, 1, 1)  # (node k of cell e is e nb + k: the places in a row)
                self.set_field(f, FF_MAP, own)
                self.nodes[f] = cells * nb
            else:
                if made_at[k] < 0:
                    var found = self.numbered(k)
                    made_at[k] = found[0]
                    made_count[k] = found[1]
                self.set_field(f, FF_MAP, made_at[k])
                self.nodes[f] = made_count[k]
            self.set_field(f, FF_BASE, base)
            base += self.nodes[f] * self.spec[FG_FIELD + f * FF_WORDS + FF_BS]
            fem_sized("form", base)
        self.unknowns = base

    def numbered(mut self, degree: Int) raises -> Tuple[Int, Int]:
        """(where the nodes of the element of `degree` stand, how many there are)."""
        if self.r.get(FQ_ECOUNT) == 0:
            self.r.number()
        return self.r.map_of(fem_element(self.r.get(FQ_KIND), degree))

    def curved(mut self, points: Int, map: Int, nodes: Int):
        """The geometry's own nodes: their coordinates, the cells' lists of them, their count."""
        self.set(FG_GPTS, points)
        self.set(FG_GMAP, map)
        self.geometry_nodes = nodes

    def given(mut self, mode: Int, at: Int, numbers: Int):
        """The given fields: `numbers` a place."""
        self.set(FG_GIVEN_MODE, mode)
        self.set(FG_GIVEN, at)
        self.set(FG_GIVEN_N, numbers)

    def given_n(self) -> Int:
        return self.spec[FG_GIVEN_N]

    # ---- the items

    def tagged(mut self, tag: Int, every: Bool) raises:
        """The boundary's items: the caller's facets that carry `tag` (`every`: all), in the arena, each with the one cell that has it."""
        var facets = self.r.get(FQ_FACETS)
        var count = self.r.get(FQ_FACETS_N)
        var nfv = self.r.get(FQ_NFV)
        if not every and count > 0:
            self.r.set(FQ_TAG, tag)
            var flags = self.r.m.take_ints(scan_room(count))
            self.step[FM_HAS_TAG](count, count, flags)
            var kept = self.r.m.scan(flags, count)
            var to = self.r.m.take_ints(kept * nfv)
            self.step[FM_TAKE_TAG](count, 2 * count * nfv, flags, to)
            facets = to
            count = kept
        self.r.tagged(facets, count, self.r.get(FQ_TAGS), 0, True)
        var own = self.r.zeros(max(count, 1))
        self.step[FM_OWNER](self.r.get(FQ_CELLS_N), 64 * self.r.get(FQ_CELLS_N) * self.r.get(FQ_NF), own)
        self.r.hits()
        self.parts[FP_BOUNDARY].items = count
        self.set_part(FP_BOUNDARY, FT_OWN, own)

    def pairs(mut self) raises:
        """The facets between two cells, the cell listed first the + side."""
        var n = self.r.get(FQ_CELLS_N) * self.r.get(FQ_NF)
        fem_sized("form", 2 * n)
        var found = self.r._twice[FE_CELL_FACET_KEY](n)
        var flags = self.r.m.take_ints(scan_room(n))
        self.step[FM_PAIR](n, 4 * n, found[2], flags, n, self.r.get(FQ_BAD))
        var count = self.r.m.scan(flags, n)
        var own = self.r.m.take_ints(max(2 * count, 1))
        self.step[FM_TAKE_PAIR](n, 4 * n, found[1], flags, own)
        self.parts[FP_BETWEEN].items = count
        self.set_part(FP_BETWEEN, FT_OWN, own)

    # ---- the programs

    def program(mut self, p: Int, var plan: List[Scalar[Self.W]], outs: Int, cols: Int) raises:
        """Part p's program: its plan to the arena, and room for its items' numbers. `outs` its answers, `cols` a component's."""
        var items = self.parts[p].items
        var nq = self.parts[p].nq
        var gd = self.spec[FG_GD]
        var comps = self.spec[FG_COMPS]
        var width = form_inputs(gd, comps, self.spec[FG_GIVEN_N], p)
        var slots = word_int(plan[UH_SLOTS])
        fem_sized("form", Self.EACH * items * nq * max(width, outs))
        fem_sized("form", Self.EACH * items * 2 * slots)
        var plan_at = self.r.numbers(len(plan))
        self.r._copied(Int(plan.unsafe_ptr()), Self.EACH * plan_at, Self.EACH * len(plan), False)
        _ = len(plan)  # read through its address above
        var scratch = self.r.numbers(items * 2 * slots)
        var inputs = self.r.numbers(items * nq * width)
        var answers = self.r.numbers(items * nq * outs)
        self.parts[p].asked = True
        self.parts[p].width = width
        self.parts[p].outs = outs
        self.parts[p].slopes = form_slopes(gd, comps, p)
        self.parts[p].plan = plan_at
        self.parts[p].slots = slots
        self.parts[p].scratch = scratch
        self.parts[p].inputs = inputs
        self.parts[p].answers = answers
        self.set_part(p, FT_ITEMS, items)
        self.set_part(p, FT_IN, width)
        self.set_part(p, FT_OUT, outs)
        self.set_part(p, FT_COLS, cols)

    def _program[MODE: Int](mut self, p: Int, to: Int, other: Int = 0, to_args: Int = 0) raises:
        """Part p's program over its items (fem/form_program.mojo)."""
        self.sweep[MODE](self.parts[p].copy(), to, other, to_args)

    def sweep[MODE: Int](mut self, one: FormPart, to: Int, other: Int = 0, to_args: Int = 0, to_inputs: Int = 0) raises:
        """The program of `one` over its items: a part of the residual, or the cells' program at other points (fem/estimate.mojo). `to_inputs`: of
        PV_BACK_ALONG alone, whose scratch `one` brings along, 4 S words an item."""
        if one.items < 1:
            return
        var ask = FormAsk(one.nq, one.width, self.args_n, one.outs, to_inputs if MODE == PV_BACK_ALONG else self.spec[FG_GD], one.slopes)
        var q = StepInts(one.plan, one.scratch, one.inputs, self.args, to, other, to_args)
        var items = one.items
        comptime if _DEVICE:
            var view = self.r.m.run.on_i[0].create_sub_buffer[Self.W](0, self.r.m.room_ints // Self.EACH)
            self.r.m.run.ctx[0].enqueue_function[form_program_kernel[MODE, Self.W]](
                Int64(items), Int64(ask.nq), Int64(ask.width), Int64(ask.args), Int64(ask.outs), Int64(ask.first), Int64(ask.slopes),
                Int64(q.a0), Int64(q.a1), Int64(q.a2), Int64(q.a3), Int64(q.a4), Int64(q.a5), Int64(q.a6), view.unsafe_ptr(),
                grid_dim=(items + FE_TPB - 1) // FE_TPB, block_dim=FE_TPB)
            _ = view^  # (a view: the words are the arena's, which outlives the launch)
        else:
            var w = stepper_words[Self.W](Int(self.r.m.run.i.unsafe_ptr())).unsafe_origin_cast[MutAnyOrigin]()

            def each(t: Int) {imm w, imm q, imm ask}:
                form_program_item[MODE, Self.W](t, ask, q, w)

            var sweeps = one.slopes if MODE == PV_SLOPES else (3 if MODE == PV_BACK_ALONG else 1)
            host_items(each, items, items * one.nq * 16 * one.slots * (1 + sweeps))

    # ---- a vector of the unknowns

    def open_vector(mut self) raises:
        """The order in which the items' numbers are added into the unknowns. After the programs; once a call."""
        var count = 0
        var items = 0
        var most = 1
        for p in range(FORM_PARTS):  # small-loop(the parts)
            if not self.parts[p].asked:
                continue
            self.parts[p].first = count
            self.parts[p].first_item = items
            self.parts[p].entries = self.parts[p].items * self.parts[p].sides * self.locals
            count += self.parts[p].entries
            items += self.parts[p].items
            most = max(most, self.parts[p].items)
        fem_sized("form", 2 * count)
        self.entries = count
        self.items = items
        var scratch = self.r.m.take_words(most * self.spec[FG_SCRW])
        self.set(FG_SCR, scratch)
        self.values = self.r.m.take_words(count)
        var rows = self.r.m.take_ints(2 * max(count, 1))
        self._rows[FP_CELLS](rows, count)
        self._rows[FP_BOUNDARY](rows, count)
        self._rows[FP_BETWEEN](rows, count)
        var key = self.r.m.take_words(count)
        self.r.flush()
        self.r.m.run.run[MK_KEY_LINE](count, 2 * count, StepInts(rows, rows + count, 1, key))
        self.order = self.r.m.order(key, count)
        self.starts = self.r.m.take_ints(self.unknowns + 1)
        self.step[FM_STARTS](self.unknowns + 1, 32 * (self.unknowns + 1), key, self.order, count, self.starts)

    def room_for(mut self, items: Int) raises:
        """The items' own words for steps over `items` of them, in the place of those `open_vector` took."""
        var scratch = self.r.m.take_words(max(items, 1) * self.spec[FG_SCRW])
        self.set(FG_SCR, scratch)

    def _rows[P: Int](mut self, rows: Int, count: Int) raises:
        if not self.parts[P].asked:
            return
        var first = self.parts[P].first
        self.step[FM_ROWS + P](self.parts[P].items, 8 * self.parts[P].items * self.parts[P].sides * self.locals, rows + first,
                               rows + count + first)

    def gather(mut self, to: Int, marks: Int = -1, held: Int = -1) raises:
        """The items' numbers added into the unknowns, numbers of the call at `to`; an unknown marked at `marks` takes its number at `held` (-1: 0)."""
        self.step[FM_GATHER](self.unknowns, 4 * (self.entries + self.unknowns), self.starts, self.order, self.values, to, marks, held)

    def evaluate(mut self, state: Int) raises:
        """Every part's program at the state (at `state`): its inputs and its answers stay in the arena."""
        self._inputs[FP_CELLS](state)
        self._inputs[FP_BOUNDARY](state)
        self._inputs[FP_BETWEEN](state)

    def _inputs[P: Int](mut self, state: Int) raises:
        if not self.parts[P].asked:
            return
        self.step[FM_INPUTS + P](self.parts[P].items, 4 * self.parts[P].items * self._work(P), state, self.parts[P].inputs, 0)
        self._program[PV_VALUES](P, self.parts[P].answers)

    def residual(mut self, state: Int, to: Int, marks: Int = -1, held: Int = -1) raises:
        """R at the state, to `to`. Nothing waits."""
        self.evaluate(state)
        self._sum[FP_CELLS](False)
        self._sum[FP_BOUNDARY](False)
        self._sum[FP_BETWEEN](False)
        self.gather(to, marks, held)

    def _sum[P: Int](mut self, moved: Bool) raises:
        if not self.parts[P].asked:
            return
        self.step[FM_SUM + P](self.parts[P].items, 2 * self.parts[P].items * self._work(P), self.parts[P].moved if moved else self.parts[P].answers,
                              self.values + self.parts[P].first)

    def open_along(mut self) raises:
        """Room for a direction's inputs and what it moves, or for what goes back. Once a call, before the first `along` or `back`."""
        for p in range(FORM_PARTS):  # small-loop(the parts)
            if not self.parts[p].asked or self.parts[p].along >= 0:
                continue
            var points = self.parts[p].items * self.parts[p].nq
            var along = self.r.numbers(points * self.parts[p].width)
            var moved = self.r.numbers(points * self.parts[p].outs)
            self.parts[p].along = along
            self.parts[p].moved = moved

    def open_back(mut self) raises:
        """Room for what reaches the inputs and args. Once a call, after `open_along`."""
        for p in range(FORM_PARTS):  # small-loop(the parts)
            if not self.parts[p].asked or self.parts[p].back >= 0:
                continue
            var back = self.r.numbers(self.parts[p].items * self.parts[p].nq * self.parts[p].width)
            self.parts[p].back = back
        if self.args_back == 0:
            self.args_back = self.r.numbers(self.items * max(self.args_n, 1))

    def along(mut self, v: Int, to: Int, marks: Int = -1, held: Int = -1) raises:
        """J v at the state last `evaluate`d, by the programs' tangent sweeps: no matrix. Nothing waits."""
        self._along[FP_CELLS](v)
        self._along[FP_BOUNDARY](v)
        self._along[FP_BETWEEN](v)
        self.gather(to, marks, held)

    def _along[P: Int](mut self, v: Int) raises:
        if not self.parts[P].asked:
            return
        self.step[FM_INPUTS + P](self.parts[P].items, 4 * self.parts[P].items * self._work(P), v, self.parts[P].along, 1)
        self._program[PV_ALONG](P, self.parts[P].moved, self.parts[P].along)
        self._sum[P](True)

    def back(mut self, w: Int, to: Int, marks: Int = -1, held: Int = -1) raises:
        """J^T w at that state, by one reverse sweep of the programs a point; what reaches every other input stays in the arena for
        `args_gradient`, `given_gradient` and `place_gradient`. Nothing waits."""
        self._back[FP_CELLS](w)
        self._back[FP_BOUNDARY](w)
        self._back[FP_BETWEEN](w)
        self.gather(to, marks, held)

    def _back[P: Int](mut self, w: Int) raises:
        if not self.parts[P].asked:
            return
        var items = self.parts[P].items
        self.step[FM_INPUTS + P](items, 4 * items * self._work(P), w, self.parts[P].along, 1)
        self.step[FM_COTANGENT + P](items, 2 * items * self._work(P), self.parts[P].along, self.parts[P].moved)
        self._program[PV_BACK](P, self.parts[P].moved, self.parts[P].back, self.args_back + self.parts[P].first_item * self.args_n)
        self.step[FM_BACK + P](items, 2 * items * self._work(P), self.parts[P].back, self.values + self.parts[P].first)

    # ---- the matrix

    def open_matrix(mut self, turned: Bool) raises -> FormMatrix:
        """The places of the Jacobian, or of its transpose, and the order of its entries. After `open_vector`; once a call."""
        var a = FormMatrix()
        for p in range(FORM_PARTS):  # small-loop(the parts)
            if self.parts[p].asked:
                var n = self.parts[p].sides * self.locals
                self.parts[p].first_entry = a.entries
                a.entries += self.parts[p].items * n * n
                var points = self.parts[p].items * self.parts[p].nq
                fem_sized("form", Self.EACH * points * self.parts[p].slopes * self.parts[p].outs)
                if self.parts[p].steep < 0:
                    var steep = self.r.numbers(points * self.parts[p].slopes * self.parts[p].outs)
                    self.parts[p].steep = steep
        fem_sized("form", 2 * a.entries)
        a.rows = self.r.m.take_ints(2 * a.entries)
        self._places[FP_CELLS](a, turned)
        self._places[FP_BOUNDARY](a, turned)
        self._places[FP_BETWEEN](a, turned)
        a.values = self.r.m.take_words(a.entries)
        var key = self.r.m.take_words(a.entries)
        self.r.m.run.run[MK_KEY_LINE](a.entries, 2 * a.entries, StepInts(a.rows, a.rows + a.entries, self.unknowns, key))
        a.order = self.r.m.order(key, a.entries)
        var head = self.r.m.heads(key, a.order, a.entries)
        a.heads = head[0]
        a.nnz = head[1]
        a.line = self.r.m.take_ints(2 * a.entries)
        a.stored = self.r.m.take_words(a.entries)
        a.indptr = self.r.m.take_ints(self.unknowns + 1)
        self.r.m.run.run[MK_POINTERS](self.unknowns + 1, 64 * (self.unknowns + 1),
                                      StepInts(key, a.order, a.heads, self.unknowns, a.indptr, a.entries))
        return a

    def _places[P: Int](mut self, a: FormMatrix, turned: Bool) raises:
        if not self.parts[P].asked:
            return
        var n = self.parts[P].sides * self.locals
        var first = a.rows + self.parts[P].first_entry
        self.step[FM_MATRIX_ROWS + P](self.parts[P].items, 4 * self.parts[P].items * n * n, first, first + a.entries, 1 if turned else 0)

    def matrix(mut self, a: FormMatrix, marks: Int = -1) raises:
        """The Jacobian's numbers at the state last `evaluate`d, 64-bit words at a.stored; the rows and columns of the unknowns marked at `marks`
        those of the identity. Nothing waits."""
        self._matrix[FP_CELLS](a)
        self._matrix[FP_BOUNDARY](a)
        self._matrix[FP_BETWEEN](a)
        self.r.m.run.run[MK_MERGE](a.entries, 8 * a.entries,
                                   StepInts(a.order, a.heads, a.rows, a.rows + a.entries, a.values, a.line, a.entries, a.stored))
        if marks >= 0:
            self.step[FM_HOLD](a.nnz, 4 * a.nnz, a.line, a.line + a.entries, a.stored, marks)

    def _matrix[P: Int](mut self, a: FormMatrix) raises:
        if not self.parts[P].asked:
            return
        self._program[PV_SLOPES](P, self.parts[P].steep)
        var n = self.parts[P].sides * self.locals
        self.step[FM_MATRIX + P](self.parts[P].items, self.parts[P].items * (4 * self._work(P) + 8 * n * n * self.parts[P].nq), self.parts[P].steep,
                                 a.values + self.parts[P].first_entry)

    def diagonal(mut self, to: Int, marks: Int, ones: Int) raises:
        """The Jacobian's diagonal at that state, at `to`; an unknown marked takes its number at `ones` (-1: 0). After `open_slopes`."""
        self._diagonal[FP_CELLS]()
        self._diagonal[FP_BOUNDARY]()
        self._diagonal[FP_BETWEEN]()
        self.gather(to, marks, ones)

    def _diagonal[P: Int](mut self) raises:
        if not self.parts[P].asked:
            # (a facets' program left out by `turn_to_beside`: its entries stand in the list and hold the last residual's numbers)
            self.r.step[FE_ZERO_WORDS](self.parts[P].entries, self.parts[P].entries, self.values + self.parts[P].first)
            return
        self._program[PV_SLOPES](P, self.parts[P].steep)
        self.step[FM_DIAGONAL + P](self.parts[P].items, 4 * self.parts[P].items * self._work(P), self.parts[P].steep,
                                   self.values + self.parts[P].first)

    def open_slopes(mut self) raises:
        """Room for the programs' slopes where no matrix is made."""
        for p in range(FORM_PARTS):  # small-loop(the parts)
            if self.parts[p].asked and self.parts[p].steep < 0:
                var size = self.parts[p].items * self.parts[p].nq * self.parts[p].slopes * self.parts[p].outs
                fem_sized("form", Self.EACH * size)
                var steep = self.r.numbers(size)
                self.parts[p].steep = steep

    # ---- a second program over the cells, whose Jacobian preconditions the first's

    def beside(mut self, var plan: List[Scalar[Self.W]], outs: Int, cols: Int) raises:
        """The second program; `turn_to_beside` puts it in the first one's place and back. After the programs of the form."""
        var first = self.parts[FP_CELLS].copy()
        self.first_cols = self.spec[FG_PART + FP_CELLS * FT_WORDS + FT_COLS]
        self.program(FP_CELLS, plan^, outs, cols)
        self.second = self.parts[FP_CELLS].copy()
        self.second_cols = cols
        self.parts[FP_CELLS] = first^
        self.others = [self.parts[FP_BOUNDARY].asked, self.parts[FP_BETWEEN].asked]
        self.held = [False, False]
        self.restore_cells()

    def restore_cells(mut self):
        """The description's numbers of the cells' program, `first_cols` a component's answers."""
        self.set_part(FP_CELLS, FT_OUT, self.parts[FP_CELLS].outs)
        self.set_part(FP_CELLS, FT_COLS, self.first_cols)

    def turn_to_beside(mut self):
        """The two programs change places, and the facets' programs are left out or taken in again."""
        swap(self.parts[FP_CELLS], self.second)
        swap(self.first_cols, self.second_cols)
        swap(self.others, self.held)
        self.parts[FP_BOUNDARY].asked = self.others[0]
        self.parts[FP_BETWEEN].asked = self.others[1]
        self.restore_cells()

    # ---- numbers for the host to decide by

    def norms(mut self, x: Int, y: Int, marks: Int) raises -> Tuple[Float64, Float64]:
        """(|x|, |y|) in the 2-norm over the unknowns that `marks` does not mark (-1: all). One read; the words it takes are given back."""
        var words = self.r.m.words
        var squares = self.r.m.take_words(2 * self.unknowns)
        var sums = self.r.m.take_words(2)
        self.step[FM_SQUARE](self.unknowns, 2 * self.unknowns, x, squares, marks)
        self.step[FM_SQUARE](self.unknowns, 2 * self.unknowns, y, squares + self.unknowns, marks)
        self.r._fold(squares, self.unknowns, 1, 0, sums)
        self.r._fold(squares, self.unknowns, 1, self.unknowns, sums + 1)
        var found = self.r.m.run.words(sums, 2)
        self.r.m.words = words
        return (dv(dsqrt(found[0])), dv(dsqrt(found[1])))

    # ---- the gradients of w . R in what R was made from, after `back`

    def args_gradient(mut self) raises -> FemPart:
        """In args' numbers: each item's sums, added over the items of all parts in runs (fem/run.mojo `_fold`)."""
        return self.args_gradient_of(self.args_back, self.items)

    def args_gradient_of(mut self, back: Int, items: Int) raises -> FemPart:
        """The same of `items` rows of args' numbers at `back`."""
        if self.args_n == 0:
            return FemPart(self.r.numbers(0), 0)
        var sums = self.r.m.take_words(items * self.args_n)
        self.r.step[FE_WIDE_SUM](items, 2 * items * self.args_n, back, 1, self.args_n, sums)
        var totals = self.r.m.take_words(self.args_n)
        for j in range(self.args_n):  # driver-loop: over the programs' numbers
            self.r._fold(sums, items, self.args_n, j, totals + j)
        return self.r.narrow(totals, self.args_n)

    def given_gradient(mut self, places: Int) raises -> FemPart:
        """In the given fields' numbers, `places` rows of them (one: a number for all the mesh)."""
        var n = self.spec[FG_GIVEN_N]
        var mode = self.spec[FG_GIVEN_MODE]
        if mode == FM_NONE:
            return FemPart(self.r.numbers(0), 0)
        if mode == FM_CONSTANT:
            var values = self.r.m.take_words(self.items * n)
            self._given[FP_CELLS](values, n)
            self._given[FP_BOUNDARY](values, n)
            self._given[FP_BETWEEN](values, n)
            var totals = self.r.m.take_words(n)
            for j in range(n):  # driver-loop: over the given fields
                self.r._fold(values, self.items, n, j, totals + j)
            return self.r.narrow(totals, n)
        return self.given_closed(self.given_opened(), places)

    def given_opened(mut self) raises -> _At:
        """What reached the given fields' numbers (a row a cell or a node), an entry a number of an item: a part's entries begin at its `first_entry`."""
        var n = self.spec[FG_GIVEN_N]
        var each = n * (1 if self.spec[FG_GIVEN_MODE] == FM_CELL else self.spec[FG_FIELD + FF_NB])
        var count = 0
        for p in range(FORM_PARTS):  # small-loop(the parts)
            if self.parts[p].asked:
                self.parts[p].first_entry = count
                count += self.parts[p].items * self.parts[p].sides * each
        fem_sized("form", 2 * count)
        var values = self.r.m.take_words(count)
        var rows = self.r.m.take_ints(2 * count)
        self._given_rows[FP_CELLS](values, rows, count)
        self._given_rows[FP_BOUNDARY](values, rows, count)
        self._given_rows[FP_BETWEEN](values, rows, count)
        return _At(count, rows, rows + count, values)

    def given_closed(mut self, entries: _At, places: Int) raises -> FemPart:
        """The entries added into the fields' numbers, `places` rows of them."""
        var order = places * self.spec[FG_GIVEN_N]
        return self.r.narrow(self.r._dense(entries, order), order)

    def _given[P: Int](mut self, values: Int, n: Int) raises:
        if self.parts[P].asked:
            self.step[FM_GIVEN_BACK + P](self.parts[P].items, self.parts[P].items * self._work(P), self.parts[P].back,
                                         values + self.parts[P].first_item * n)

    def _given_rows[P: Int](mut self, values: Int, rows: Int, count: Int) raises:
        if self.parts[P].asked:
            var first = self.parts[P].first_entry
            self.step[FM_GIVEN_BACK + P](self.parts[P].items, self.parts[P].items * self._work(P), self.parts[P].back, values + first)
            self.step[FM_GIVEN_ROWS + P](self.parts[P].items, self.parts[P].items * self._work(P), rows + first, rows + count + first)

    def place_gradient(mut self) raises -> FemPart:
        """In the coordinates of the geometry's nodes."""
        var entries = self.place_opened()
        self.place_steps(entries.value)
        return self.place_closed(entries)

    def place_opened(mut self) raises -> _At:
        """The entries of a gradient in the geometry's nodes, a number a coordinate of an item's nodes: their places; their values are not made yet. A
        part's begin at its `first_entry`."""
        var gd = self.spec[FG_GD]
        var each = self.spec[FG_NG] * gd
        var count = 0
        for p in range(FORM_PARTS):  # small-loop(the parts)
            if self.parts[p].asked:
                self.parts[p].first_entry = count
                count += self.parts[p].items * self.parts[p].sides * each
        fem_sized("form", 2 * count)
        var values = self.r.m.take_words(count)
        var rows = self.r.m.take_ints(2 * count)
        self._place_rows[FP_CELLS](rows, count)
        self._place_rows[FP_BOUNDARY](rows, count)
        self._place_rows[FP_BETWEEN](rows, count)
        return _At(count, rows, rows + count, values)

    def place_steps(mut self, values: Int) raises:
        """Their values, from what reached the programs' inputs."""
        self._place[FP_CELLS](values)
        self._place[FP_BOUNDARY](values)
        self._place[FP_BETWEEN](values)

    def place_closed(mut self, entries: _At) raises -> FemPart:
        """The entries added into the nodes' coordinates."""
        var order = self.geometry_nodes * self.spec[FG_GD]
        return self.r.narrow(self.r._dense(entries, order), order)

    def _place_rows[P: Int](mut self, rows: Int, count: Int) raises:
        if self.parts[P].asked:
            var first = self.parts[P].first_entry
            self.step[FM_PLACE_ROWS + P](self.parts[P].items, 4 * self.parts[P].items * self.parts[P].sides * self.spec[FG_NG] * self.spec[FG_GD],
                                         rows + first, rows + count + first)

    def _place[P: Int](mut self, values: Int) raises:
        if self.parts[P].asked:
            self.step[FM_PLACE + P](self.parts[P].items, 4 * self.parts[P].items * self._work(P), self.parts[P].back, self.parts[P].answers,
                                    self.parts[P].along, self.parts[P].inputs, values + self.parts[P].first_entry)

    # ---- numbers between the arena and a place outside it, on its queue

    def bring(mut self, address: Int, at: Int, count: Int) raises:
        """`count` float32 words at `address` of this library's column to the int32 words from `at` on. Nothing waits."""
        comptime if _DEVICE:
            words_copy[DType.int32](self.r.m.run.ctx[0], Int(self.r.m.run.on_i[0].unsafe_ptr()) + 4 * at, address, count)
        else:
            fn_lent[DType.int32](Int(self.r.m.run.i.unsafe_ptr()) + 4 * at, count).copy_from(fn_lent[DType.int32](address, count))

    def send(mut self, at: Int, address: Int, count: Int) raises:
        """The other way."""
        comptime if _DEVICE:
            words_copy[DType.int32](self.r.m.run.ctx[0], address, Int(self.r.m.run.on_i[0].unsafe_ptr()) + 4 * at, count)
        else:
            fn_lent[DType.int32](address, count).copy_from(fn_lent[DType.int32](Int(self.r.m.run.i.unsafe_ptr()) + 4 * at, count))
