# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A FINITE ELEMENT CALL (lane w1234, 2026-12-31), a leaf: the steps' numbers, the call's description (FQ_*) and
how a step reads a word. fem/run.mojo writes the description once a call into the arena's int32 words; every item of every
step (fem/cells.mojo) reads what it needs of it at the place its launch names (a0), so a launch carries eight numbers whatever
the step needs.

"at" is a place in the int32 words, "word at" one in the 64-bit words. A float32 array of the caller stands in the int32 words
with its own bits; a step widens a number exactly where it reads it (`f32w`) and rounds once where it answers one (`put32`).

A FLOAT64 CALL (WIDE, a compile-time word; lane S10b): the caller's numbers, the nodes' coordinates, a program's words and the answers are
float64, two int32 words each, the lower half first, and "at" counts such pairs for every one of them (each place marked float32 below):
`numw` and `putw` read and write either kind, so a step is written once, the gradients' too (lane S10c).

No state."""
from std.memory import bitcast
from core.d64_words import D64, dfrom_f32, dto_f32
from core.step_words import StepInt32s

# ---------------------------------------------------------------- the description (int32 words from a0 on)
comptime FQ_KIND = 0
comptime FQ_D = 1
comptime FQ_NV = 2           # a cell's vertices
comptime FQ_NB = 3           # a cell's nodes
comptime FQ_BS = 4           # unknowns a node
comptime FQ_NQ = 5           # the cell rule's points
comptime FQ_CELLS_N = 6
comptime FQ_VERTS_N = 7
comptime FQ_NODES_N = 8
comptime FQ_POINTS = 9       # at: float32, d a vertex
comptime FQ_CELLS = 10       # at: nv a cell
comptime FQ_DOFMAP = 11      # at: nb a cell
comptime FQ_TABLE = 12       # word at: the cell rule's rows
comptime FQ_ROW = 13         # a row's words
comptime FQ_COEF_MODE = 14   # FM_*
comptime FQ_COEF = 15        # at: float32
comptime FQ_COEF_COMPS = 16
comptime FQ_LAM_MODE = 17
comptime FQ_LAM = 18
comptime FQ_VEL_MODE = 19
comptime FQ_VEL = 20
comptime FQ_PROGRAM = 21     # 1: a program's values multiply the form
comptime FQ_PVAL = 22        # at: float32, one a point of a cell
comptime FQ_ROWS = 23        # at: the row of every entry a cell gives
comptime FQ_COLS = 24
comptime FQ_VALUES = 25      # word at
comptime FQ_SCRATCH = 26     # word at: FQ_SCRATCH_WORDS a cell
comptime FQ_SCRATCH_WORDS = 27
comptime FQ_BAD = 28         # at: FB_COUNT flags
comptime FQ_NODETAB = 29     # at: twelve numbers a node of the element
comptime FQ_GEOTAB = 30      # at: of the geometry
comptime FQ_EDGES = 31       # at: two local vertices an edge
comptime FQ_NE = 32
comptime FQ_FACES = 33       # at: four a face
comptime FQ_NFC = 34
comptime FQ_INNER = 35
comptime FQ_NF = 36
comptime FQ_NFV = 37
comptime FQ_NFD = 38
comptime FQ_FVERTS = 39      # at
comptime FQ_FDOFS = 40       # at
comptime FQ_FTABLE = 41      # word at: the facet rule's rows, facet by facet
comptime FQ_NFQ = 42
comptime FQ_TKEY = 43        # word at: the keys of the tagged facets (of the last stage)
comptime FQ_TORDER = 44      # at
comptime FQ_TCOUNT = 45
comptime FQ_TKEY1 = 46       # word at: the first stage's (triangles)
comptime FQ_TORDER1 = 47
comptime FQ_TPREFIX1 = 48
comptime FQ_THITS = 49       # at: how many cells found each tagged facet, by its sorted place
comptime FQ_GRAD = 50        # at: float32, the gradient that came in
comptime FQ_PLACE = 51       # at: the stored entry of each entry a cell gives
comptime FQ_XBAR = 52        # word at: nv d a cell
comptime FQ_CBAR = 53        # word at
comptime FQ_LBAR = 54
comptime FQ_VBAR = 55
comptime FQ_PBAR = 56        # at: float32, one a point of a cell
comptime FQ_EKEY = 57        # word at: the edges' keys, one an edge of a cell
comptime FQ_EORDER = 58
comptime FQ_EPREFIX = 59
comptime FQ_ECOUNT = 60
comptime FQ_ERANK = 61
comptime FQ_EUNIQUE = 62
comptime FQ_FKEY = 63        # the same of a hexahedron's faces
comptime FQ_FORDER = 64
comptime FQ_FPREFIX = 65
comptime FQ_FCOUNT = 66
comptime FQ_FRANK = 67
comptime FQ_FUNIQUE = 68
comptime FQ_NX = 69
comptime FQ_NY = 70
comptime FQ_NZ = 71
comptime FQ_BOX = 72         # word at: the low corner (3), the high one (3)
comptime FQ_SHAPE = 73       # at: the cells of one box
comptime FQ_PER = 74
comptime FQ_CHILD = 75       # at; of tetrahedra the inner four for each of the octahedron's other two diagonals follow the eight
comptime FQ_NCHILD = 76
comptime FQ_FCHILD = 77      # at
comptime FQ_NFCHILD = 78
comptime FQ_FACETS = 79      # at: the caller's facets, nfv each
comptime FQ_FACETS_N = 80
comptime FQ_TAGS = 81        # at
comptime FQ_TAG = 82
comptime FQ_TAG_ANY = 83     # 1: every facet given counts
comptime FQ_XQ = 84          # at: float32, d a point of a cell: where a program is asked
comptime FQ_PROWS = 85       # the points of a cell a program is asked at
comptime FQ_PGRAD = 86       # at: float32, d a point: the program's gradient in the place, times what reached its value
comptime FQ_DOFPTS = 87      # at: float32, d a node
comptime FQ_DEGREE = 88
comptime FQ_PER_EDGE = 89     # the element's nodes inside an edge
comptime FQ_WORDS = 90

#: how a coefficient is given
comptime FM_NONE = 0     # 1
comptime FM_CONSTANT = 1
comptime FM_CELL = 2
comptime FM_VERTEX = 3

#: the flags of FQ_BAD
comptime FB_INDEX = 0        # an index outside its range
comptime FB_NUMBER = 1       # a NaN or an infinity
comptime FB_VOLUME = 2       # a cell of no or of negative volume
comptime FB_LOOKUP = 3       # an edge or face that no cell has
comptime FB_FACET_TWICE = 4  # a tagged facet that two cells have, or that is given twice
comptime FB_FACET_NONE = 5   # a tagged facet no cell has
comptime FB_DIAGONAL = 6     # a constrained row without its diagonal entry
comptime FB_REPEATED = 7     # an unknown constrained twice
comptime FB_UNUSED = 8       # a point that is no cell's vertex
comptime FB_MATRIX = 9       # a csr matrix lent on the device whose offsets or columns do not describe one
comptime FB_FOLDED = 10       # a facet that more than two cells have, where a form lies between cells
comptime FB_PLACE = 11        # a place that Newton's method does not find in the map of the cell named for it
comptime FB_COUNT = 12

# ---------------------------------------------------------------- the steps
#: A launch names a finite element step by FE_FIRST + its number below; under FE_FIRST the steps are the sparse constructors'
#: own (formats/sparse_make_body.mojo MK_*), which the arena's sort, scan and merge run over the same words.
comptime FE_FIRST = 1000
#: and, of a float64 call, by FE_WIDE + its number where the step reads or writes a number of the call (`fe_has_numbers`, form_words.mojo's
#: `form_has_numbers`, refine_cells.mojo's `fr_has_numbers`): the steps over whole numbers and 64-bit words alone are one kernel for both
comptime FE_WIDE = 2000
comptime FE_CHECK_INDEX = 0    # a1 at, a2 the numbers an item, a3 the bound: a number outside it is flagged and becomes 0, so no
# step after this one reads or writes outside the arena before the host has read the flags
comptime FE_CHECK_NUMBERS = 1  # a1 at
comptime FE_ORIENT = 2         # a1 the cells at: a simplex of negative volume has its last two vertices exchanged; a quadrilateral or
# hexahedron whose map turns over at one of its corners is flagged
comptime FE_GRID_POINTS = 3
comptime FE_GRID_CELLS = 4
comptime FE_EDGE_KEY = 5
comptime FE_FACE_KEY = 6
comptime FE_RANK = 7           # a1 the order at, a2 the offsets at, a3 the ranks at: of the item at each sorted place
comptime FE_DOFMAP = 8
comptime FE_NODE_VERTEX = 9    # a1 the nodes' coordinates at
comptime FE_NODE_EDGE = 10     # a1 as above; an item a sorted place of the edges
comptime FE_NODE_FACE = 11
comptime FE_NODE_INNER = 12
comptime FE_CELL_FACET_KEY = 13  # a1 the key word at, a2 the stage, a3 the first stage's ranks at
comptime FE_GIVEN_FACET_KEY = 14  # the same of the caller's facets
comptime FE_SINGLE = 15        # a1 the offsets at, a2 the flags at, a3 the facets
comptime FE_TAKE_FACET = 16    # a1 the order at, a2 the flags' offsets at, a3 the facets out at, a4 the tags out at, a5 1: tags of a grid
comptime FE_CHILD = 17         # a1 the degree 2 nodes of the cells at, a2 the cells out at
comptime FE_CHILD_FACET = 18   # a1 the facets out at, a2 the tags out at
comptime FE_MARK_DOFS = 19     # a1 the marks at
comptime FE_TAKE_DOFS = 20     # a1 the marks' offsets at, a2 out at, a3 unknowns a node, a4 the component (-1: all)
comptime FE_HITS = 21
comptime FE_QPOINTS = 22       # a1 the table word at, a2 the rows a cell
comptime FE_MASS = 23
comptime FE_STIFFNESS = 24
comptime FE_ADVECTION = 25
comptime FE_ELASTICITY = 26
comptime FE_ROBIN = 27
comptime FE_SOURCE = 28
comptime FE_NEUMANN = 29
comptime FE_MASS_PULL = 30
comptime FE_STIFFNESS_PULL = 31
comptime FE_ADVECTION_PULL = 32
comptime FE_ELASTICITY_PULL = 33
comptime FE_ROBIN_PULL = 34
comptime FE_SOURCE_PULL = 35
comptime FE_NEUMANN_PULL = 36
comptime FE_PROGRAM_PLACE = 37  # a1 the table word at, a2 the rows a cell: a program's gradient in the place, to the vertices
comptime FE_EMIT_NODE = 38     # a1 the numbers a vertex, a2 the rows out at, a3 the columns out at
comptime FE_FOLD = 39          # a1 the word at, a2 how many, a3 the sums' word at, a4 the stride, a5 the offset
comptime FE_NARROW = 40        # a1 the word at, a2 at: float32 of each
comptime FE_ZERO_INTS = 41     # a1 at
comptime FE_ZERO_WORDS = 42    # a1 word at
comptime FE_SPREAD = 43        # a1 the rows at, a2 the values word at, a3 the table's word at
comptime FE_BC_MARK = 44       # a1 the unknowns at, a2 the values at, a3 how they are given, a4 the marks at, a5 the table at, a6 N
comptime FE_BC_VECTOR = 45     # a1 offsets at, a2 columns at, a3 values at, a4 b at, a5 the marks at, a6 the table at, a7 out at
comptime FE_BC_MATRIX = 46     # the same, a7 the values out at
comptime FE_MOST = 47          # a1 at, a2 the word that takes the greatest
comptime FE_TABULATE = 48      # a1 the points at, a2 the values out at, a3 the gradients out at
comptime FE_GATHER_MAP = 49    # a1 out at: the unknown of every local one
comptime FE_OPEN_MATRIX = 50   # the rows and columns of a cell's entries, their values 0
comptime FE_WIDE_SUM = 51      # a1 at (float32), a2 the rows a cell, a3 the numbers a row, a4 the sums' word at: a cell's sums
comptime FE_MARK_USED = 52     # a1 the indices at, a2 the marks at
comptime FE_ALL_USED = 53      # a1 the marks at
comptime FE_CSR_RANGE = 54     # a1 at, a2 the bound: a place of a csr matrix outside [0, bound) is flagged (FB_MATRIX) and becomes 0,
# so no step after this one reads outside the arena before the host has read the flags
comptime FE_CSR_ORDER = 55     # a1 the offsets at, a2 the rows, a3 the stored entries: offsets that do not start at 0, end at the
# entries or that decrease are flagged (after FE_CSR_RANGE over them: a row whose offsets decrease is then read as empty)
comptime FE_PLACES = 56        # a1 out at: item t is t // a2 a3 + t % a4 + a5 (a2 and a4 at least 1): the offsets and the columns of a
# matrix of equal rows, or one number
comptime FE_ONES = 57          # a1 at: the number 1

#: the terms one thread adds (FE_FOLD)
comptime FE_RUN = 256
#: the threads of a block of a launch
comptime FE_TPB = 256


@always_inline
def fe_has_numbers(step: Int) -> Bool:
    """Whether a step that a float64 call takes reads or writes the call's numbers (fem/cells.mojo: where it names WIDE)."""
    return (step == FE_CHECK_NUMBERS or step == FE_ORIENT or step == FE_GRID_POINTS or step == FE_CHILD or step == FE_NARROW
            or step == FE_TABULATE or (step >= FE_NODE_VERTEX and step <= FE_NODE_INNER) or (step >= FE_QPOINTS and step <= FE_PROGRAM_PLACE)
            or step == FE_WIDE_SUM or step == FE_ONES or (step >= FE_BC_MARK and step <= FE_BC_MATRIX))


@always_inline
def sp(i: StepInt32s, s: Int, k: Int) -> Int:
    """Number k of the description at s."""
    return Int(i.load(s + k))


@always_inline
def f32w(i: StepInt32s, at: Int) -> D64:
    """The float32 at `at`, exactly."""
    return dfrom_f32(bitcast[DType.float32](i.load(at)))


@always_inline
def put32(i: StepInt32s, at: Int, x: D64):
    """x rounded to the nearest float32, to `at`."""
    i.store(at, bitcast[DType.int32](dto_f32(x)))


@always_inline
def numw[WIDE: Bool](i: StepInt32s, at: Int) -> D64:
    """Number `at` of the call, exactly (module note, A FLOAT64 CALL)."""
    comptime if WIDE:
        return (UInt64(bitcast[DType.uint32](i.load(2 * at + 1))) << 32) | UInt64(bitcast[DType.uint32](i.load(2 * at)))
    else:
        return f32w(i, at)


@always_inline
def putw[WIDE: Bool](i: StepInt32s, at: Int, x: D64):
    """x as number `at` of the call."""
    comptime if WIDE:
        i.store(2 * at, bitcast[DType.int32](UInt32(x & 0xFFFFFFFF)))
        i.store(2 * at + 1, bitcast[DType.int32](UInt32(x >> 32)))
    else:
        put32(i, at, x)


@always_inline
def copyw[WIDE: Bool](i: StepInt32s, src: Int, dst: Int):
    """Number `src` of the call as number `dst`, its bits as they are."""
    comptime if WIDE:
        i.store(2 * dst, i.load(2 * src))
        i.store(2 * dst + 1, i.load(2 * src + 1))
    else:
        i.store(dst, i.load(src))


@always_inline
def zerow[WIDE: Bool](i: StepInt32s, at: Int):
    """0 as number `at` of the call."""
    comptime if WIDE:
        i.store(2 * at, Int32(0))
        i.store(2 * at + 1, Int32(0))
    else:
        i.store(at, Int32(0))


@always_inline
def fem_scratch_words(nb: Int) -> Int:
    """A cell's own 64-bit words: J, its inverse (9 each), the gradients of its functions (3 each), what reached them (3 each;
    of a form over facets the images of a facet's two tangents), the velocity at the point (3), a row of three numbers."""
    return 24 + 6 * nb
