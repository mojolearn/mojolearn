# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A FORM GIVEN AS A PROGRAM (lane S12, 2027-01-01), a leaf: the steps' numbers, the form's description (FG_*) and the order of
a program's inputs and answers. fem/form_run.mojo writes the description once a call behind the mesh's own (fem/words.mojo FQ_*); every
item of every step (fem/form_cells.mojo) reads it at the place its launch names (a0).

THE PROGRAM. A residual R(u; v) is linear in the test function v, so at a point it is a sum of coefficients times v and grad v: the program
answers those coefficients, and no test function stands in it. With gd coordinates, C components (all fields', one field after another):

  over cells          takes x [gd], u [C], grad u [C gd: a row a component], the given fields [m], args
  over the boundary   takes x, u, grad u, the outward normal n [gd], the height h [1], the given fields, args
  between cells       takes x, u+, grad u+, u-, grad u-, n (out of the + side), h, the given fields + and -, args
  answers             a row a component, [the coefficient of v, those of grad v]: C rows of 1 + gd numbers, or C numbers, the first
                      column alone; between cells 2 C rows, the + side's components and then the - side's

h is det J / ds at the point: of a simplex its height over the facet, of a box its side across it; between cells the lesser of the two.

THE PARTS of a residual (FP_*) are the cells, the tagged facets of the boundary and the facets between two cells. One body serves
them over three lists of items. No state."""
from core.step_words import StepInt32s

#: the parts
comptime FP_CELLS = 0
comptime FP_BOUNDARY = 1
comptime FP_BETWEEN = 2
comptime FORM_PARTS = 3

#: the most fields of a mixed space, and components of all of them together
comptime FORM_FIELDS = 4
comptime FORM_COMPONENTS = 8

# ---------------------------------------------------------------- the description (int32 words from a0 on)
comptime FG_GD = 0          # the points' coordinates
comptime FG_TD = 1          # the cell's own dimension: less for a surface
comptime FG_NG = 2          # the geometry's nodes of a cell
comptime FG_GPTS = 3        # at: float32, gd a geometry node
comptime FG_GMAP = 4        # at: ng a cell
comptime FG_CELLS_N = 5
comptime FG_NF = 6
comptime FG_NFV = 7
comptime FG_FVERTS = 8      # at
comptime FG_FIELDS_N = 9
comptime FG_COMPS = 10      # C
comptime FG_LOCALS = 11     # the unknowns of a cell
comptime FG_NODES = 12      # the nodes of all fields of a cell
comptime FG_ROW = 13        # a table row's words
comptime FG_SCR = 14        # word at
comptime FG_SCRW = 15       # the words of one item
comptime FG_SIDE = 16       # the words of one side of an item
comptime FG_GIVEN_N = 17    # the given fields' numbers a place
comptime FG_GIVEN_MODE = 18  # FM_NONE, FM_CONSTANT, FM_CELL, or FM_VERTEX: a row a node of the first field
comptime FG_GIVEN = 19      # at: float32
comptime FG_NORMALS = 20    # word at: three a local facet, the outward normal of the reference cell times the facet's measure
comptime FG_CORNERS = 21    # word at: three a vertex of the reference cell
comptime FG_GTAB = 22       # at: twelve numbers a node of the geometry (fem/reference.mojo `fe_basis`)
comptime FG_BAD = 23        # at: the call's flags (fem/words.mojo FB_*)
comptime FG_VERTS = 24      # at: the cells' vertices, nv a cell (the geometry's first nodes)
comptime FG_NV = 25
comptime FG_FIELD = 26      # FF_WORDS a field
comptime FF_NB = 0          # its nodes of a cell
comptime FF_BS = 1          # its components
comptime FF_MAP = 2         # at: its nodes, nb a cell
comptime FF_BASE = 3        # its first unknown
comptime FF_LOCAL = 4       # its first unknown of a cell
comptime FF_ROW = 5         # its functions in a row, their gradients behind them
comptime FF_COMP = 6        # its first component
comptime FF_NODE = 7        # its first node among the cell's nodes of all fields
comptime FF_TAB = 8         # at: twelve numbers a node
comptime FF_WORDS = 9
comptime FG_PART = FG_FIELD + FORM_FIELDS * FF_WORDS  # FT_WORDS a part
comptime FT_TABLE = 0       # word at: the part's rows (over facets, facet after facet)
comptime FT_NQ = 1          # the points of an item
comptime FT_ITEMS = 2
comptime FT_OWN = 3         # at: of a boundary item its cell nf + its facet there; of one between cells two of them
comptime FT_IN = 4          # a point's numbers before args
comptime FT_OUT = 5         # a point's answers
comptime FT_COLS = 6        # 1 or 1 + gd: a component's answers
comptime FT_WORDS = 7
comptime FG_WORDS = FG_PART + FORM_PARTS * FT_WORDS

# ---------------------------------------------------------------- the steps
#: A launch names one of these by FE_FIRST + its number (fem/words.mojo); FM_FIRST is above every step of the mesh. A step over a part has
#: the number + the part (FP_*).
comptime FM_FIRST = 200
comptime FM_ROWS = 200        # a1 the rows at, a2 the columns at (0 each): an item's unknowns
comptime FM_INPUTS = 203      # a1 the unknowns' numbers at (float32), a2 the inputs at, a3 1: a direction (the places, normals, given fields are 0)
comptime FM_SUM = 206         # a1 the answers at, a2 the values word at: the item's numbers of the residual
comptime FM_MATRIX = 209      # a1 the slopes at, a2 the values word at
comptime FM_DIAGONAL = 212    # the same, an item's diagonal alone
comptime FM_MATRIX_ROWS = 215  # a1 the rows at, a2 the columns at, a3 1: the transpose's
comptime FM_COTANGENT = 218   # a1 the test function's inputs at (FM_INPUTS of a direction), a2 out at: w det times it, as the answers lie
comptime FM_BACK = 221        # a1 what reached the inputs at, a2 the values word at: to the item's unknowns
comptime FM_PLACE = 224       # a1 what reached the inputs at, a2 the answers at, a3 the test function's inputs at, a4 the inputs at, a5 word at: gd a
# geometry node of the item's cells
comptime FM_PLACE_ROWS = 227  # a1 the rows at, a2 the columns at: the geometry nodes' coordinates
comptime FM_GIVEN_BACK = 230  # a1 what reached the inputs at, a2 word at: to the item's given numbers
comptime FM_GIVEN_ROWS = 233  # a1 the rows at, a2 the columns at
comptime FM_STARTS = 236      # a1 the key word at, a2 the order at, a3 the entries, a4 the starts at: where the entries of row t begin
comptime FM_GATHER = 237      # a1 the starts at, a2 the order at, a3 the values word at, a4 out at, a5 the held unknowns' marks at (-1: none),
# a6 what a held one is given at (-1: 0)
comptime FM_HOLD = 238        # a1 the rows at, a2 the columns at, a3 the values word at, a4 the marks at: a held row and column are the identity's
comptime FM_AXPY = 240        # a1 x at, a2 y at, a3 out at, a4 the float64 factor's bits: y + a x
comptime FM_SQUARE = 241      # a1 at, a2 word at, a3 the marks at (-1: none): a held one counts 0
comptime FM_MASK = 242        # a1 x at, a2 the marks at, a3 out at, a4 the sides kept: 0 the free unknowns', 1 the held ones'
comptime FM_OWNER = 243       # a1 out at: of the cell t its tagged facets
comptime FM_TAKE_TAG = 244    # a1 the offsets at, a2 out at: the facets that carry the tag
comptime FM_HAS_TAG = 245     # a1 the flags at
comptime FM_PAIR = 246        # a1 the offsets of the sorted facets' distinct keys at, a2 the flags at, a3 the facets, a4 the call's flags at: one that
# two cells have
comptime FM_TAKE_PAIR = 247   # a1 the order at, a2 the flags' offsets at, a3 out at
comptime FM_TURN_BACK = 249   # a1 the gradient in the unknowns at, a2 the transposed product at, a3 the unknowns at, a4 out at
comptime FM_DIVIDE = 251      # a1 x at, a2 y at, a3 out at: x / y, x where y is 0
#: of a float64 call, between its numbers and the float32 vectors of a Krylov iteration (fem/solve.mojo)
comptime FM_TO_SINGLE = 252   # a1 at, a2 float32 at, a3 the float64 factor's bits
comptime FM_FROM_SINGLE = 253  # a1 float32 at, a2 at, a3 the same

#: the steps of an error estimate (fem/error_cells.mojo, which states what each reads of its launch)
comptime FX_FIRST = 300
comptime FX_TRACE = 300          # + FP_BOUNDARY or FP_BETWEEN: a1 the unknowns' numbers at, a2 the inputs at
comptime FX_BOUNDARY_JUMP = 303
comptime FX_JUMP = 304
comptime FX_ALONG_AXIS = 305
comptime FX_CELL_SUM = 306
comptime FX_NODE_SLOPES = 307
comptime FX_DIVIDE = 308
comptime FX_RECOVERED = 309
comptime FX_ROOT = 310
comptime FX_MARK = 311
comptime FX_KEY = 312
comptime FX_SQUARES = 313

#: the steps backward, of an error estimate and of a mesh's made points (fem/adjoint_cells.mojo, which states what each reads of its launch)
comptime FA_FIRST = 320
comptime FA_WEIGHT = 320
comptime FA_CELL_SEED = 321
comptime FA_AXIS_BACK = 322
comptime FA_CELL_PLACE = 323
comptime FA_FACET_SEED = 324     # + FP_BOUNDARY or FP_BETWEEN, as the next two
comptime FA_FACET_TURN = 327
comptime FA_FACET_PLACE = 330
comptime FA_RECOVERED = 333
comptime FA_SLOPES = 334
comptime FA_OWN_POINT = 335
comptime FA_MIDDLE = 336
comptime FA_SHARES = 337
comptime FA_DIVIDE = 338         # (the last: it reads 64-bit words alone)


@always_inline
def form_has_numbers(step: Int) -> Bool:
    """Whether a step from FM_FIRST on that a float64 call takes reads or writes the call's numbers (fem/words.mojo `fe_has_numbers`)."""
    return ((step >= FM_INPUTS and step < FM_MATRIX_ROWS) or (step >= FM_COTANGENT and step < FM_PLACE_ROWS)
            or (step >= FM_GIVEN_BACK and step < FM_GIVEN_ROWS) or step == FM_GATHER or (step >= FM_AXPY and step <= FM_MASK)
            or (step >= FM_TURN_BACK and step < FX_DIVIDE) or step == FX_RECOVERED or step == FX_ROOT or step == FX_SQUARES
            or (step >= FA_FIRST and step < FA_DIVIDE))


@always_inline
def fg(i: StepInt32s, g: Int, k: Int) -> Int:
    """Number k of the form's description at g."""
    return Int(i.load(g + k))


@always_inline
def ff(i: StepInt32s, g: Int, f: Int, k: Int) -> Int:
    """Number k (FF_*) of field f."""
    return Int(i.load(g + FG_FIELD + f * FF_WORDS + k))


@always_inline
def ft(i: StepInt32s, g: Int, part: Int, k: Int) -> Int:
    """Number k (FT_*) of a part."""
    return Int(i.load(g + FG_PART + part * FT_WORDS + k))


@always_inline
def form_sides(part: Int) -> Int:
    """The cells of an item."""
    return 2 if part == FP_BETWEEN else 1


@always_inline
def form_first_u(gd: Int, comps: Int, side: Int) -> Int:
    """Where a side's u stands among a point's inputs; its gradient `comps` behind it."""
    return gd + side * comps * (1 + gd)


@always_inline
def form_slopes(gd: Int, comps: Int, part: Int) -> Int:
    """The inputs of a point that are u or grad u."""
    return form_sides(part) * comps * (1 + gd)


@always_inline
def form_inputs(gd: Int, comps: Int, given: Int, part: Int) -> Int:
    """A point's numbers before args (module note)."""
    return gd + form_slopes(gd, comps, part) + (gd + 1 if part != FP_CELLS else 0) + form_sides(part) * given


@always_inline
def form_side_words(nodes: Int) -> Int:
    """The 64-bit words of one side of an item: J and its inverse (9 each), the gradients of its functions (3 each)."""
    return 18 + 3 * nodes


@always_inline
def form_scratch_words(nodes: Int, row: Int, gd: Int) -> Int:
    """An item's words: its two sides, a row made at the - side's point, a column of the answers' slopes (both sides'), and nine numbers."""
    return 2 * form_side_words(nodes) + row + 2 * FORM_COMPONENTS * (1 + gd) + 9
