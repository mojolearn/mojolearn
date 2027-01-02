# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A LINEAR OPERATOR AS ONE ARRAY OF WORDS (lane w1188, 2026-12-30): what sparse.linalg's LinearOperator holds, what every
iterative solver and eigensolver takes where it takes a matrix, and the ONE place that says how one is laid out, made,
combined and checked. operators/steps.mojo turns the words into the launches of a product.

THE WORDS are 32-bit (a uint32 array of one axis: no matrix argument has that dtype and that shape, so a solver tells an
operator from a matrix by the dtype word of its request). A whole number is its int32 pattern, a float32 its own.

THE NUMBERS are float32, or float64 in all of an operator (lane S10d): the head's second word says which (OW_VERSION, OW_DOUBLE). A float64
one is two words, its low half first; a program's plan is then the 64-bit evaluation's, each word of it two (usermodel/lower.mojo
`um_widen_plan`). "Words" below is then twice as many where a number, or a plan's word, stands. Two operators joined have one dtype: a float32
one beside a float64 one is widened (`operator_widened`). A multigrid cycle is float32's.

    head   OW_MAGIC, OW_VERSION, how many words there are, rows, columns, ways
    tree   one NODE: its kind (ON_*), its words with its children's, rows, columns, ways, then what the kind holds

      ON_MATRIX     nnz, rows + 1 offsets, nnz columns, nnz values: a CSR matrix (a dense one's nonzeros)
      ON_DIAGONAL   the diagonal
      ON_IDENTITY   nothing
      ON_PROGRAM    the count of args' numbers, the words of the plan of A x (0: none), of the plan of A^T y (0: none) and of
                    the plan of the gradient in args' numbers (0: there are none), three words that say where args' numbers
                    lie (0, 0, 0: here; `operator_with_args`), args' numbers, the three plans (usermodel/words.mojo): the
                    saved programs of the caller, whose first input is the vector and whose others are args' numbers, and the
                    pullback of the first (usermodel/lower.mojo `um_pull_plan`), whose last input is a cotangent
      ON_SCALED     a number, a node: a A
      ON_SUM        two nodes: A + B
      ON_PRODUCT    two nodes: A B
      ON_POWER      a whole number p >= 0, a node: A^p
      ON_TURNED     a node: A^T (the words are real, so the adjoint is the transpose)
      ON_BLOCKS     how many, the nodes: the block diagonal matrix of them
      ON_KRON       two nodes: the Kronecker product of A and B
      ON_AUGMENTED  a node: [[0, A], [A^T, 0]], whose eigenvalues are A's singular values and their negatives (svds)
      ON_CYCLE      one cycle of a multigrid hierarchy (multigrid/setup.mojo makes it): the levels, the cycle's form (CYCLE_*), 1
                    where the cycle is a symmetric operator (-1: another form of it is, 0: none), the sweeps before and after the coarse correction, 1 where the
                    coarsest level is solved, the factor of each sweep, level by level; then the nodes: of every level but the
                    coarsest its matrix A, the diagonal W its sweeps x += factor W (b - A x) take, P from the next level and R
                    to it; of the coarsest A, and A's inverse where it is solved, else W. All of them ON_MATRIX and ON_DIAGONAL, or
                    all ON_HELD (multigrid/hierarchy_held.mojo)
      ON_BANDED     how many diagonals, the offset of each, the table's width, the table by rows (float32): entry c of its row j
                    stands in column c of diagonal offsets[j], a cell outside the matrix is read by nothing (scipy's dia form)
      ON_BLOCKED    a block's rows and columns, how many blocks, the offsets of the rows of blocks, the column of blocks of each, the
                    blocks one after another by rows (float32): scipy's bsr form
      ON_HELD       a form (HELD_*), a slot of the resident store, the device address of its words (low, high), a CSR matrix' count
                    of entries, how many words of the slot stand before its own, and a word made of all of these and the shape
                    (`_held_seal`): a dense matrix by rows, or a diagonal, of a call that was lent it on the device; or a CSR
                    matrix, its offsets, columns and values one after another, of a multigrid hierarchy, whose matrices and
                    diagonals lie in one slot. The words name it, and none of its numbers is among them. The RESULT that answered the operator keeps the slot (operators/held.mojo); once that is gone, or
                    in another library, the operator is refused in words, never read (`operator_held_live`)

WAYS says which products an operator has: OW_FORWARD (A x), OW_ADJOINT (A^T y). A node's are its children's: a program
without an adjoint one makes every sum, product and power that holds it one without, and the transpose of it one that has
A^T y alone. `operator_needs` refuses, in words, before a solve begins.

A TREE IS CHECKED ONCE A CALL (`operator_admit`), because the words are an array anyone may write: every node's extent and
shape, how deep the nodes stand (OW_NESTED: the walks of a tree call themselves), a matrix's structure (across the host's
cores), and of a plan that every instruction writes the words after the last one's and reads words written before it or
constants, as the lowering makes them (`_plan_whole`). What is checked here is read without a test in every product.

Host code, once a call, never in an iteration. A LEAF: the words of a plan and of a CSR's structure, and the resident store
that an ON_HELD node names. State: none."""
from std.memory import bitcast
from core.csr_structure_check import CSR_STRUCTURE_OK, csr_structure_code, csr_structure_words
from core.d64_words import dv, dw
from core.fn_entry_kit import fn_lent
from core.fold_x_device import FOLD_X_STORE
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.sparse_admit import SparseCsr32, sparse_csr_descriptor
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_MAGIC, UH_NCONST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_SLOTS, UH_VERSION, UH_WORDS, UI_A,
    UI_B, UI_C, UI_DST, UI_K, UI_OP, UI_R, UI_SAC, UI_SAR, UI_SBC, UI_SBR, UI_WORDS, UM_MAGIC, UM_VERSION, UO_MATMUL,
    UO_REDUCE, uh_in_size, uh_in_slot, um_is_binary, um_is_unary,
)

comptime OW_MAGIC = 0x4C4F5031  # "LOP1"
comptime OW_VERSION = 1  # the head's second word, and what an operator of float32 numbers has there
comptime OW_DOUBLE = 2   # one of float64 numbers
comptime OW_WORDS = 2
comptime OW_ROWS = 3
comptime OW_COLS = 4
comptime OW_WAYS = 5
comptime OW_HEAD = 6

comptime OW_FORWARD = 1
comptime OW_ADJOINT = 2
comptime OW_BOTH = 3

comptime ON_KIND = 0
comptime ON_WORDS = 1
comptime ON_ROWS = 2
comptime ON_COLS = 3
comptime ON_WAYS = 4
comptime ON_HEAD = 5

comptime ON_MATRIX = 1
comptime ON_DIAGONAL = 2
comptime ON_IDENTITY = 3
comptime ON_PROGRAM = 4
comptime ON_SCALED = 5
comptime ON_SUM = 6
comptime ON_PRODUCT = 7
comptime ON_POWER = 8
comptime ON_TURNED = 9
comptime ON_BLOCKS = 10
comptime ON_KRON = 11
comptime ON_AUGMENTED = 12
comptime ON_CYCLE = 13
comptime ON_BANDED = 14
comptime ON_BLOCKED = 15
comptime ON_HELD = 16

# what an ON_HELD node holds, from its body on
comptime OH_FORM = 0
comptime OH_SLOT = 1
comptime OH_LOW = 2
comptime OH_HIGH = 3
comptime OH_ENTRIES = 4
comptime OH_SKIP = 5
comptime OH_SEAL = 6
comptime OH_HEAD = 7

comptime HELD_DENSE = 1
comptime HELD_DIAGONAL = 2
comptime HELD_SPARSE = 3

# what an ON_CYCLE node holds, from its body on
comptime OC_LEVELS = 0
comptime OC_FORM = 1
comptime OC_SYMMETRIC = 2
comptime OC_BEFORE = 3
comptime OC_AFTER = 4
comptime OC_SOLVED = 5
comptime OC_HEAD = 6

comptime CYCLE_V = 0
comptime CYCLE_W = 1
comptime CYCLE_F = 2

# what an ON_PROGRAM node holds, from its body on
comptime OG_ARGS = 0
comptime OG_FORWARD = 1
comptime OG_ADJOINT = 2
comptime OG_PULL = 3
comptime OG_THERE = 4  # 1: args' numbers lie on the device, at the address of the next two words (low, high)
comptime OG_LOW = 5
comptime OG_HIGH = 6
comptime OG_HEAD = 7

comptime _MOST = 2147483647
#: the deepest a node stands: the walks of a tree (here, operators/steps.mojo, operators/pull.mojo) call themselves once a level
comptime OW_NESTED = 256
#: the most launches of one product, and so the largest power: a step of the plan is a hundred bytes of the host's
comptime OW_LAUNCHES = 1 << 20

comptime OpWords = MutPointer[UInt32, MutUntrackedOrigin]


@always_inline
def op_words(address: Int) -> OpWords:
    """The words at a host address: the one cast of this file's reading."""
    return OpWords(unsafe_from_address=address)


@always_inline
def op_int(p: OpWords, at: Int) -> Int:
    return Int(bitcast[DType.int32](p[unsafe_offset=at]))


@always_inline
def op_float(p: OpWords, at: Int) -> Float32:
    return bitcast[DType.float32](p[unsafe_offset=at])


@always_inline
def op_wide(p: OpWords) -> Bool:
    """Whether the operator whose words begin at p holds float64 numbers."""
    return op_int(p, OW_VERSION) == OW_DOUBLE


@always_inline
def op_double(p: OpWords, at: Int) -> UInt64:
    """The 64-bit word at p[at], p[at + 1]."""
    return UInt64(p[unsafe_offset=at]) | (UInt64(p[unsafe_offset=at + 1]) << 32)


@always_inline
def _each(wide: Bool) -> Int:
    """The words of one number."""
    return 2 if wide else 1


@always_inline
def _plan_int(p: OpWords, at: Int, each: Int) -> Int:
    """Whole number `at` of a plan whose words are `each` of these."""
    return op_int(p, at) if each == 1 else Int(bitcast[DType.int64](op_double(p, 2 * at)))


@always_inline
def _int_word(v: Int) -> UInt32:
    return bitcast[DType.uint32](Int32(v))


@always_inline
def _float_word(v: Float32) -> UInt32:
    return bitcast[DType.uint32](v)


# ---------------------------------------------------------------- making one


struct OperatorView(ImplicitlyCopyable, Movable):
    """An operator's words where they lie, admitted (`operator_admit`): borrowed, the caller keeps them past the call."""
    var address: Int
    var count: Int
    var rows: Int
    var cols: Int
    var ways: Int
    var wide: Bool  # its numbers are float64

    def __init__(out self, address: Int, count: Int):
        self.address = address
        self.count = count
        var p = op_words(address)
        self.wide = op_wide(p)
        self.rows = op_int(p, OW_ROWS)
        self.cols = op_int(p, OW_COLS)
        self.ways = op_int(p, OW_WAYS)

    def kind(self) -> Int:
        """The root's kind."""
        return op_int(op_words(self.address), OW_HEAD + ON_KIND)


def _shape_text(rows: Int, cols: Int) -> String:
    return "(" + String(rows) + ", " + String(cols) + ")"


def _opened(kind: Int, rows: Int, cols: Int, ways: Int, payload: Int, wide: Bool) raises -> List[UInt32]:
    """The head of an operator and of its root node, room for `payload` words behind them."""
    var total = OW_HEAD + ON_HEAD + payload
    if rows > _MOST - 1 or cols > _MOST - 1 or total > _MOST:
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: an operator of shape " + _shape_text(rows, cols)
            + " held in " + String(total) + " words passes the 2^31 - 1 a 32-bit index reaches")
    var w = List[UInt32](capacity=total)
    w.append(UInt32(OW_MAGIC))
    w.append(_int_word(OW_DOUBLE if wide else OW_VERSION))
    w.append(_int_word(total))
    w.append(_int_word(rows))
    w.append(_int_word(cols))
    w.append(_int_word(ways))
    w.append(_int_word(kind))
    w.append(_int_word(total - OW_HEAD))
    w.append(_int_word(rows))
    w.append(_int_word(cols))
    w.append(_int_word(ways))
    return w^


def _behind(mut w: List[UInt32], address: Int, count: Int):
    """`count` words at a host address behind those of `w`, their bits as they are."""
    if count > 0:
        w.extend(fn_lent[DType.uint32](address, count))


def _child(mut w: List[UInt32], a: OperatorView):
    """The tree of `a` behind the words of `w`."""
    _behind(w, a.address + 4 * OW_HEAD, a.count - OW_HEAD)


def operator_matrix(rows: Int, cols: Int, entries: Int, offsets: Int, columns: Int, values: Int, wide: Bool = False) raises -> List[UInt32]:
    """The operator of a CSR matrix at three host addresses (int32, int32, float32 or, `wide`, float64)."""
    var w = _opened(ON_MATRIX, rows, cols, OW_BOTH, 1 + rows + 1 + (1 + _each(wide)) * entries, wide)
    w.append(_int_word(entries))
    _behind(w, offsets, rows + 1)
    _behind(w, columns, entries)
    _behind(w, values, _each(wide) * entries)
    return w^


def operator_banded(rows: Int, cols: Int, diagonals: Int, width: Int, offsets: Int, table: Int, wide: Bool = False) raises -> List[UInt32]:
    """The operator of a table of diagonals at two host addresses (int32; float32 or, `wide`, float64, diagonals x width)."""
    var w = _opened(ON_BANDED, rows, cols, OW_BOTH, 2 + diagonals + _each(wide) * diagonals * width, wide)
    w.append(_int_word(diagonals))
    _behind(w, offsets, diagonals)
    w.append(_int_word(width))
    _behind(w, table, _each(wide) * diagonals * width)
    return w^


def operator_blocked(rows: Int, cols: Int, height: Int, width: Int, blocks: Int, offsets: Int, columns: Int, values: Int,
                     wide: Bool = False) raises -> List[UInt32]:
    """The operator of a matrix of height x width blocks at three host addresses (int32, int32, float32 or, `wide`, float64)."""
    var w = _opened(ON_BLOCKED, rows, cols, OW_BOTH, 3 + rows // height + 1 + blocks + _each(wide) * blocks * height * width, wide)
    w.append(_int_word(height))
    w.append(_int_word(width))
    w.append(_int_word(blocks))
    _behind(w, offsets, rows // height + 1)
    _behind(w, columns, blocks)
    _behind(w, values, _each(wide) * blocks * height * width)
    return w^


def operator_diagonal(values: Int, n: Int, wide: Bool = False) raises -> List[UInt32]:
    """diag(d) of the n float32 (`wide`: float64) numbers at host address `values`."""
    var w = _opened(ON_DIAGONAL, n, n, OW_BOTH, _each(wide) * n, wide)
    _behind(w, values, _each(wide) * n)
    return w^


def operator_held(form: Int, rows: Int, cols: Int, slot: Int, address: Int, entries: Int = 0, skip: Int = 0,
                  wide: Bool = False) raises -> List[UInt32]:
    """The operator of the matrix (HELD_DENSE, or HELD_SPARSE of `entries` entries) or the diagonal in slot `slot` of the resident
    store, whose words begin at device `address`, `skip` 32-bit words into the slot. `wide`: its numbers are float64 (a HELD_SPARSE one's begin
    at the first multiple of 8 bytes behind its columns, counted from `address`: `held_numbers`)."""
    var w = _opened(ON_HELD, rows, cols, OW_BOTH, OH_HEAD, wide)
    w.append(_int_word(form))
    w.append(_int_word(slot))
    w.append(UInt32(address & 0xFFFFFFFF))
    w.append(UInt32((address >> 32) & 0xFFFFFFFF))
    w.append(_int_word(entries))
    w.append(_int_word(skip))
    var seal = _held_seal(op_words(Int(w.unsafe_ptr())), OW_HEAD)
    w.append(seal)
    return w^


def _held_seal(p: OpWords, at: Int) -> UInt32:
    """A word of the shape and the other words of the ON_HELD node at word `at` (FNV-1a over them). What a slot holds is not read
    when an operator is checked, so a CSR matrix' words that were changed after they were made are known by this word alone."""
    var seal = UInt32(2166136260 if op_wide(p) else 2166136261)
    for k in range(2 + OH_SEAL):  # small-loop(the node's words)
        var word = p[unsafe_offset=at + ON_ROWS + k if k < 2 else at + ON_HEAD + k - 2]
        seal = (seal ^ word) * UInt32(16777619)
        seal = seal ^ (seal >> 15)
    return seal


@always_inline
def held_as(p: OpWords, at: Int, form: Int) -> Bool:
    """Whether the node at word `at` is an ON_HELD one of this form."""
    return op_int(p, at + ON_KIND) == ON_HELD and op_int(p, at + ON_HEAD + OH_FORM) == form


@always_inline
def node_entries(p: OpWords, at: Int) -> Int:
    """The entries of the CSR matrix (ON_MATRIX, or ON_HELD's HELD_SPARSE) at word `at`."""
    return op_int(p, at + ON_HEAD + (OH_ENTRIES if op_int(p, at + ON_KIND) == ON_HELD else 0))


def held_words(p: OpWords, at: Int) -> Int:
    """How many 32-bit words of its slot the ON_HELD node at word `at` is."""
    var rows = op_int(p, at + ON_ROWS)
    var each = _each(op_wide(p))
    if held_as(p, at, HELD_SPARSE):
        return held_numbers(rows, node_entries(p, at), each == 2) + each * node_entries(p, at)
    return each * (rows * op_int(p, at + ON_COLS) if held_as(p, at, HELD_DENSE) else rows)


@always_inline
def held_numbers(rows: Int, entries: Int, wide: Bool) -> Int:
    """Behind how many 32-bit words of a CSR matrix held on the device its numbers begin: its offsets and columns, and of float64 numbers one
    word more where those are an odd count, so that each stands at a multiple of its size."""
    var places = rows + 1 + entries
    return places + places % 2 if wide else places


@always_inline
def held_address(p: OpWords, at: Int) -> Int:
    """The device address of the numbers of the ON_HELD node at word `at`."""
    var body = at + ON_HEAD
    return Int(p[unsafe_offset=body + OH_LOW]) | (Int(p[unsafe_offset=body + OH_HIGH]) << 32)


def operator_held_live(p: OpWords, at: Int, who: String, what: String) raises:
    """Refuses an ON_HELD node whose slot is gone, too short, or not where the words say: a slot's number holds how often it was
    handed out (core/device_store.mojo), and its address is asked beside it. Host words alone; once a call."""
    var body = at + ON_HEAD
    var skip = op_int(p, body + OH_SKIP)
    var live = False
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        try:
            live = Int(FOLD_X_STORE.get_or_create_ptr()[].ptr(op_int(p, body + OH_SLOT), skip + held_words(p, at))) + 4 * skip == (
                held_address(p, at))
        except:
            pass  # (a slot already freed: refused below, in this function's words)
    if not live:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": the linear operator given as " + what + " was made of a "
            + "matrix on the device, which went with the session, or the library, it was made in: make it again there")


def operator_held_dense(a: OperatorView) -> Int:
    """The device address of the dense float32 matrix, by rows, that the operator is and no more; 0: it is another. A
    function then reads it as it reads any matrix on the device, bit for bit (`operator_as_matrix`'s twin)."""
    var p = op_words(a.address)
    if a.kind() != ON_HELD or op_int(p, OW_HEAD + ON_HEAD + OH_FORM) != HELD_DENSE:
        return 0
    return held_address(p, OW_HEAD)


def operator_identity(n: Int, wide: Bool = False) raises -> List[UInt32]:
    return _opened(ON_IDENTITY, n, n, OW_BOTH, 0, wide)


def _plan_side[W: DType](plan: List[Scalar[W]], n_in: Int, n_out: Int, n_args: Int, name: String) raises:
    """Whether a program is one of this shape: its first input the vector, its others args' numbers, its output the
    product."""
    if len(plan) == 0:
        return
    comptime EACH = 2 if W == DType.uint64 else 1
    var p = op_words(Int(plan.unsafe_ptr()))
    var first = _plan_int(p, uh_in_size(0), EACH)
    var others = _plan_int(p, UH_D, EACH) - first
    var gives = _plan_int(p, UH_OUTN, EACH)
    _ = len(plan)  # read through its address above
    if first != n_in:
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: the program of " + name + " takes a vector of "
            + String(first) + " values; with this shape it is given one of " + String(n_in))
    if gives != n_out:
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: the program of " + name + " answers "
            + String(gives) + " values; with this shape it must answer " + String(n_out))
    if others != n_args:
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: the program of " + name + " takes "
            + String(others) + " numbers after the vector; args holds " + String(n_args))


def operator_program[W: DType = DType.float32](rows: Int, cols: Int, forward: List[Scalar[W]], adjoint: List[Scalar[W]], pull: List[Scalar[W]],
                                               args: List[Scalar[W]]) raises -> List[UInt32]:
    """The operator of a saved program's plan for A x and, when it is not empty, one for A^T y; `pull`: the plan of the
    first's gradient in args' numbers (empty: there are none). W uint64: of float64 numbers, the plans the 64-bit evaluation's."""
    comptime EACH = 2 if W == DType.uint64 else 1
    _plan_side[W](forward, cols, rows, len(args), String("matvec"))
    _plan_side[W](adjoint, rows, cols, len(args), String("rmatvec"))
    var ways = (OW_FORWARD if len(forward) > 0 else 0) | (OW_ADJOINT if len(adjoint) > 0 else 0)
    var w = _opened(ON_PROGRAM, rows, cols, ways, OG_HEAD + EACH * (len(args) + len(forward) + len(adjoint) + len(pull)), EACH == 2)
    w.append(_int_word(len(args)))
    w.append(_int_word(len(forward)))
    w.append(_int_word(len(adjoint)))
    w.append(_int_word(len(pull)))
    for _ in range(OG_THERE, OG_HEAD):  # small-loop(args' numbers lie here: three zeros)
        w.append(UInt32(0))
    _behind(w, Int(args.unsafe_ptr()), EACH * len(args))
    _behind(w, Int(forward.unsafe_ptr()), EACH * len(forward))
    _behind(w, Int(adjoint.unsafe_ptr()), EACH * len(adjoint))
    _behind(w, Int(pull.unsafe_ptr()), EACH * len(pull))
    _ = len(args)  # read through their addresses above
    _ = len(forward)
    _ = len(adjoint)
    _ = len(pull)
    return w^


@always_inline
def first_child(p: OpWords, at: Int) -> Int:
    """The word the first child begins at of an ON_SCALED, ON_POWER or ON_BLOCKS node at word `at`: behind its number, or its count."""
    return at + ON_HEAD + (_each(op_wide(p)) if op_int(p, at + ON_KIND) == ON_SCALED else 1)


def operator_programs(p: OpWords, count: Int) -> List[Int]:
    """The word each program node begins at, in the order of the tree."""
    var found = List[Int]()
    var at = OW_HEAD
    while at < count:  # small-loop(the operator's nodes)
        var kind = op_int(p, at + ON_KIND)
        if kind == ON_PROGRAM:
            found.append(at)
        if kind == ON_SCALED or kind == ON_POWER or kind == ON_BLOCKS:
            at = first_child(p, at)
        elif kind <= ON_PROGRAM or kind >= ON_CYCLE:  # (a cycle holds matrices and diagonals alone; the last three hold no node)
            at += op_int(p, at + ON_WORDS)
        else:
            at += ON_HEAD
    return found^


def operator_args_count(a: OperatorView) -> Int:
    """How many numbers the operator's programs take in all: args' extent for a solver."""
    var p = op_words(a.address)
    var nodes = operator_programs(p, a.count)
    var total = 0
    for k in range(len(nodes)):  # small-loop(the operator's programs)
        total += op_int(p, nodes[k] + ON_HEAD + OG_ARGS)
    return total


def operator_with_args(a: OperatorView, args: Int, given: Int, there: Bool, who: String) raises -> List[UInt32]:
    """The operator `a` with the `given` numbers, of its dtype, at address `args` in the place of its programs' own, in the order of
    the tree: copied in from host memory, or (`there`) read where they lie on the device when a product's runner is made
    (operators/device.mojo), so none of them crosses. The caller keeps them past the solve."""
    var each = _each(a.wide)
    var words = List[UInt32](capacity=a.count)
    _behind(words, a.address, a.count)
    var p = op_words(Int(words.unsafe_ptr()))
    var nodes = operator_programs(p, a.count)
    var used = 0
    for k in range(len(nodes)):  # small-loop(the operator's programs)
        var body = nodes[k] + ON_HEAD
        var count = op_int(p, body + OG_ARGS)
        if used + count <= given and count > 0:
            var address = args + 4 * each * used
            if there:
                p[unsafe_offset=body + OG_THERE] = UInt32(1)
                p[unsafe_offset=body + OG_LOW] = UInt32(address & 0xFFFFFFFF)
                p[unsafe_offset=body + OG_HIGH] = UInt32((address >> 32) & 0xFFFFFFFF)
            else:
                var from_ = op_words(address)
                for e in range(each * count):  # admission: args' numbers, once a call
                    p[unsafe_offset=body + OG_HEAD + e] = from_[unsafe_offset=e]
        used += count
    if used != given:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": args holds " + String(given) + " numbers; the operator's "
            + "programs take " + String(used))
    _ = len(words)  # written through its address above
    return words^


def _mismatch(what: String, a: OperatorView, b: OperatorView) -> Error:
    """SciPy's words (scipy/sparse/linalg/_interface.py)."""
    return Error("ValueError: cannot " + what + " " + _shape_text(a.rows, a.cols) + " and " + _shape_text(b.rows, b.cols)
        + ": shape mismatch")


def operator_scaled(a: OperatorView, alpha: Float32) raises -> List[UInt32]:
    """alpha A, of an operator of either dtype."""
    return operator_scaled_by(a, Float64(alpha))


def operator_scaled_by(a: OperatorView, alpha: Float64) raises -> List[UInt32]:
    """alpha A, the number as the operator's dtype holds it."""
    if not (abs(alpha) <= (Float64.MAX if a.wide else Float64(Float32.MAX))):
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: the factor must be a finite "
            + ("float64" if a.wide else "float32") + " number")
    var w = _opened(ON_SCALED, a.rows, a.cols, a.ways, _each(a.wide) + a.count - OW_HEAD, a.wide)
    if a.wide:
        _append_double(w, dw(alpha))
    else:
        w.append(_float_word(Float32(alpha)))
    _child(w, a)
    return w^


def _append_double(mut w: List[UInt32], v: UInt64):
    w.append(UInt32(v & 0xFFFFFFFF))
    w.append(UInt32(v >> 32))


def _pair(kind: Int, rows: Int, cols: Int, a: OperatorView, b: OperatorView) raises -> List[UInt32]:
    if a.wide != b.wide:  # (the float32 one's numbers are float64 numbers as they are)
        var made = operator_widened(b if a.wide else a)
        var other = OperatorView(Int(made.unsafe_ptr()), len(made))
        var words = _pair(kind, rows, cols, a if a.wide else other, other if a.wide else b)
        _ = len(made)  # read through its address above
        return words^
    var w = _opened(kind, rows, cols, a.ways & b.ways, a.count + b.count - 2 * OW_HEAD, a.wide)
    _child(w, a)
    _child(w, b)
    return w^


def operator_widened(a: OperatorView) raises -> List[UInt32]:
    """The operator `a` of float32 numbers with each of them as a float64 one. Refused, in words, where a program's constants, a hierarchy's
    or a device array's numbers stand in it: those are made in float64 from what they were made of."""
    var p = op_words(a.address)
    var w = List[UInt32](capacity=2 * a.count)
    for k in range(OW_HEAD):  # small-loop(the head)
        w.append(p[unsafe_offset=k])
    w[1] = _int_word(OW_DOUBLE)
    _widen(w, p, OW_HEAD)
    if len(w) > _MOST:
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: the operator in float64 passes the 2^31 - 1 words a 32-bit index reaches")
    w[OW_WORDS] = _int_word(len(w))
    return w^


def _widen(mut w: List[UInt32], p: OpWords, at: Int) raises:
    """The node at word `at` and its children behind the words of `w`, their numbers as float64."""
    var kind = op_int(p, at + ON_KIND)
    var stop = at + op_int(p, at + ON_WORDS)
    var body = at + ON_HEAD
    if kind == ON_PROGRAM or kind == ON_CYCLE or kind == ON_HELD:
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: an operator of float64 numbers is joined with one that holds "
            + ("a program" if kind == ON_PROGRAM else ("a multigrid cycle" if kind == ON_CYCLE else "an array on the device"))
            + " in float32: " + ("a cycle has no float64 form" if kind == ON_CYCLE else "make that one with dtype='float64' too"))
    var mark = len(w)
    for k in range(ON_HEAD):  # small-loop(the node's head)
        w.append(p[unsafe_offset=at + k])
    # the whole numbers before the first number, and how many numbers there are
    var places = 0
    var numbers = 0
    if kind == ON_MATRIX:
        numbers = op_int(p, body)
        places = 1 + op_int(p, at + ON_ROWS) + 1 + numbers
    elif kind == ON_DIAGONAL:
        numbers = op_int(p, at + ON_ROWS)
    elif kind == ON_BANDED:
        places = 2 + op_int(p, body)
        numbers = stop - body - places
    elif kind == ON_BLOCKED:
        numbers = op_int(p, body) * op_int(p, body + 1) * op_int(p, body + 2)
        places = stop - body - numbers
    elif kind == ON_SCALED:
        numbers = 1
    elif kind == ON_POWER or kind == ON_BLOCKS:
        places = 1
    _behind(w, Int(p) + 4 * body, places)
    var first = len(w)
    w.resize(first + 2 * numbers, UInt32(0))
    var to = op_words(Int(w.unsafe_ptr()) + 4 * first)
    var given = body + places

    def one(k: Int) {imm p, imm to, imm given}:
        var v = dw(Float64(op_float(p, given + k)))
        to[unsafe_offset=2 * k] = UInt32(v & 0xFFFFFFFF)
        to[unsafe_offset=2 * k + 1] = UInt32(v >> 32)

    if numbers > 0:
        host_items(one, numbers, numbers)
    _ = len(w)  # written through its address above
    var child = body + places + numbers
    while child < stop:  # small-loop(the node's children)
        _widen(w, p, child)
        child += op_int(p, child + ON_WORDS)
    w[mark + ON_WORDS] = _int_word(len(w) - mark)


def operator_sum(a: OperatorView, b: OperatorView) raises -> List[UInt32]:
    if a.rows != b.rows or a.cols != b.cols:
        raise _mismatch(String("add"), a, b)
    return _pair(ON_SUM, a.rows, a.cols, a, b)


def operator_product(a: OperatorView, b: OperatorView) raises -> List[UInt32]:
    """A B: B is applied first."""
    if a.cols != b.rows:
        raise _mismatch(String("multiply"), a, b)
    return _pair(ON_PRODUCT, a.rows, b.cols, a, b)


def operator_kronecker(a: OperatorView, b: OperatorView) raises -> List[UInt32]:
    return _pair(ON_KRON, a.rows * b.rows, a.cols * b.cols, a, b)


def operator_power(a: OperatorView, p: Int) raises -> List[UInt32]:
    if a.rows != a.cols:
        raise Error("ValueError: square LinearOperator expected, got " + _shape_text(a.rows, a.cols))
    if p < 0:
        raise Error("ValueError: non-negative integer expected as `p`")
    if p > OW_LAUNCHES:
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: p = " + String(p) + " passes the "
            + String(OW_LAUNCHES) + " products one call may make")
    var w = _opened(ON_POWER, a.rows, a.cols, a.ways, 1 + a.count - OW_HEAD, a.wide)
    w.append(_int_word(p))
    _child(w, a)
    return w^


@always_inline
def _ways_turned(ways: Int) -> Int:
    return (OW_ADJOINT if ways & OW_FORWARD != 0 else 0) | (OW_FORWARD if ways & OW_ADJOINT != 0 else 0)


def operator_turned(a: OperatorView) raises -> List[UInt32]:
    """A^T. The transpose of a transpose is the operator itself."""
    if a.kind() == ON_TURNED:
        var inner = OW_HEAD + ON_HEAD
        var p = op_words(a.address)
        var w = List[UInt32](capacity=a.count - ON_HEAD)
        w.append(UInt32(OW_MAGIC))
        w.append(p[unsafe_offset=OW_VERSION])
        w.append(_int_word(a.count - ON_HEAD))
        w.append(p[unsafe_offset=inner + ON_ROWS])
        w.append(p[unsafe_offset=inner + ON_COLS])
        w.append(p[unsafe_offset=inner + ON_WAYS])
        _behind(w, a.address + 4 * inner, a.count - inner)
        return w^
    var w = _opened(ON_TURNED, a.cols, a.rows, _ways_turned(a.ways), a.count - OW_HEAD, a.wide)
    _child(w, a)
    return w^


def operator_blocks(a: OperatorView, b: OperatorView) raises -> List[UInt32]:
    """The block diagonal operator [[A, 0], [0, B]]. One that is a block diagonal already gives its blocks, so a chain of
    calls is one node with all of them."""
    if a.wide != b.wide:  # (as `_pair`)
        var made = operator_widened(b if a.wide else a)
        var other = OperatorView(Int(made.unsafe_ptr()), len(made))
        var words = operator_blocks(a if a.wide else other, other if a.wide else b)
        _ = len(made)  # read through its address above
        return words^
    var pa = op_words(a.address)
    var pb = op_words(b.address)
    var first = op_int(pa, OW_HEAD + ON_HEAD) if a.kind() == ON_BLOCKS else 1
    var second = op_int(pb, OW_HEAD + ON_HEAD) if b.kind() == ON_BLOCKS else 1
    var a_from = OW_HEAD + (ON_HEAD + 1 if a.kind() == ON_BLOCKS else 0)
    var b_from = OW_HEAD + (ON_HEAD + 1 if b.kind() == ON_BLOCKS else 0)
    var w = _opened(ON_BLOCKS, a.rows + b.rows, a.cols + b.cols, a.ways & b.ways, 1 + a.count - a_from + b.count - b_from, a.wide)
    w.append(_int_word(first + second))
    _behind(w, a.address + 4 * a_from, a.count - a_from)
    _behind(w, b.address + 4 * b_from, b.count - b_from)
    return w^


def operator_augmented(a: OperatorView) raises -> List[UInt32]:
    """[[0, A], [A^T, 0]] of an A with both products."""
    var w = _opened(ON_AUGMENTED, a.rows + a.cols, a.rows + a.cols, OW_BOTH if a.ways == OW_BOTH else 0, a.count - OW_HEAD, a.wide)
    _child(w, a)
    return w^


def operator_cycle(form: Int, symmetric: Bool, before: Int, after: Int, solved: Bool, factors: List[Float32],
                   nodes: List[List[UInt32]]) raises -> List[UInt32]:
    """One cycle of a hierarchy: `nodes` are the operators of ON_CYCLE's nodes in their order (each made by `operator_matrix`
    or `operator_diagonal`), so 4 (levels - 1) + 2 of them."""
    var payload = OC_HEAD + len(factors)
    for k in range(len(nodes)):  # small-loop(the hierarchy's matrices)
        payload += len(nodes[k]) - OW_HEAD
    var n = op_int(op_words(Int(nodes[0].unsafe_ptr())), OW_ROWS)
    var w = _opened(ON_CYCLE, n, n, OW_BOTH, payload, False)
    w.append(_int_word((len(nodes) + 2) // 4))
    w.append(_int_word(form))
    w.append(_int_word(1 if symmetric else 0))
    w.append(_int_word(before))
    w.append(_int_word(after))
    w.append(_int_word(1 if solved else 0))
    for k in range(len(factors)):  # small-loop(the sweeps' factors)
        w.append(_float_word(factors[k]))
    for k in range(len(nodes)):  # small-loop(the hierarchy's matrices)
        _child(w, OperatorView(Int(nodes[k].unsafe_ptr()), len(nodes[k])))
    return w^


def cycle_at(a: OperatorView) -> Int:
    """The word a hierarchy's cycle node begins at, in the cycle itself or in its transpose; -1: the operator is neither."""
    var p = op_words(a.address)
    if a.kind() == ON_CYCLE:
        return OW_HEAD
    var inner = OW_HEAD + ON_HEAD
    if a.kind() == ON_TURNED and op_int(p, inner + ON_KIND) == ON_CYCLE:
        return inner
    return -1


def cycle_nodes(p: OpWords, at: Int) -> List[Int]:
    """The words the nodes of the cycle at word `at` begin at, in their order."""
    var body = at + ON_HEAD
    var levels = op_int(p, body + OC_LEVELS)
    var child = body + OC_HEAD + levels * (op_int(p, body + OC_BEFORE) + op_int(p, body + OC_AFTER))
    var found = List[Int]()
    for _ in range(4 * (levels - 1) + 2):  # small-loop(the hierarchy's matrices)
        found.append(child)
        child += op_int(p, child + ON_WORDS)
    return found^


def cycle_with_form(a: OperatorView, form: Int) raises -> List[UInt32]:
    """The hierarchy `a` whose product is a cycle of another form. An F cycle is not symmetric: it is an F visit of the next
    level and then a V one, and its transpose has them the other way round. V and W are symmetric where the sweeps before
    and after are alike and A is, which the sign of the word says once a cycle of form F has cleared it (-1)."""
    var at = cycle_at(a)
    var words = List[UInt32](capacity=a.count)
    _behind(words, a.address, a.count)
    var p = op_words(Int(words.unsafe_ptr()))
    var body = at + ON_HEAD
    var could = op_int(p, body + OC_SYMMETRIC) != 0
    p[unsafe_offset=body + OC_FORM] = _int_word(form)
    p[unsafe_offset=body + OC_SYMMETRIC] = _int_word(0 if not could else (-1 if form == CYCLE_F else 1))
    _ = len(words)  # written through its address above
    return words^


def operator_unsymmetric(a: OperatorView) -> Bool:
    """Whether the operator says of itself that it is not symmetric: a multigrid cycle whose sweeps, form or matrix make it so,
    or a multiple or the transpose of one. Nothing is known of the others."""
    var p = op_words(a.address)
    var at = OW_HEAD
    while True:  # small-loop(the multiples and transposes around it)
        var kind = op_int(p, at + ON_KIND)
        if kind == ON_CYCLE:
            return op_int(p, at + ON_HEAD + OC_SYMMETRIC) != 1
        if kind == ON_SCALED:
            at = first_child(p, at)
        elif kind == ON_TURNED:
            at += ON_HEAD
        else:
            return False


# ---------------------------------------------------------------- checking one


def _damaged(who: String, what: String) -> Error:
    return Error("ValueError: mojolearn.sparse.linalg." + who + ": the uint32 array given as " + what
        + " is no linear operator of this library: make one with LinearOperator or aslinearoperator")


def _reaches(r: Int, last: Int, slots: Int, constants: Int) -> Bool:
    """Whether the words r .. r + last of a plan's reference (usermodel/words.mojo A VALUE REFERENCE) are its own."""
    if last < 0:
        return False
    if r >= 0:
        return r + last < slots
    return -r - 1 + last < constants


def _plan_whole(p: OpWords, count: Int, n_in: Int, n_out: Int, n_args: Int, each: Int) -> Bool:
    """Whether the `count` words at p (`each` of the operator's: `_each`) are a plan as the lowering writes one: the inputs the evaluation's first
    words, each instruction's result the words after the last one's, every operand among the words written before it or the constants.
    So no read or write leaves the evaluation, none is of a word nobody wrote, and args' numbers stay where they were
    loaded."""

    def whole(k: Int) {imm p, imm each} -> Int:
        return _plan_int(p, k, each)

    if count < UH_WORDS or whole(UH_MAGIC) != UM_MAGIC or whole(UH_VERSION) != UM_VERSION:
        return False
    var inputs = whole(UH_NIN)
    var steps = whole(UH_NINST)
    var slots = whole(UH_SLOTS)
    var constants = whole(UH_NCONST)
    if inputs < 1 or steps < 0 or slots < 1 or constants < 0 or inputs > count or steps > count:
        return False
    var at = UH_WORDS + 2 * inputs
    if whole(UH_INST) != at or whole(UH_CONST) != at + steps * UI_WORDS or at + steps * UI_WORDS + constants != count:
        return False
    var taken = 0
    for k in range(inputs):  # small-loop(the program's inputs)
        var size = whole(uh_in_size(k))
        var slot = whole(uh_in_slot(k))
        # (the lowering gives the inputs the evaluation's first words, one after another: operators/steps.mojo loads args'
        # numbers as one run)
        if size < 0 or slot != taken or slot + size > slots or (k == 0 and size != n_in):
            return False
        taken += size
    if taken != whole(UH_D) or taken != n_in + n_args or whole(UH_OUTN) != n_out:
        return False
    for s in range(steps):  # small-loop(the program's instructions)
        var w = at + s * UI_WORDS
        var op = whole(w + UI_OP)
        var rows = whole(w + UI_R)
        var cols = whole(w + UI_C)
        var terms = whole(w + UI_K)
        var a_row = whole(w + UI_SAR)
        var a_col = whole(w + UI_SAC)
        var b_row = whole(w + UI_SBR)
        var b_col = whole(w + UI_SBC)
        if rows < 1 or cols < 1 or a_row < 0 or a_col < 0 or b_row < 0 or b_col < 0:
            return False
        # (`taken`: the words written so far)
        if whole(w + UI_DST) != taken or rows * cols > slots - taken:
            return False
        var sums = op == UO_REDUCE or op == UO_MATMUL
        if not sums and not um_is_binary(op) and not um_is_unary(op):
            return False
        # (a count of terms cuts an instruction in runs, usermodel/stages.mojo: a sum's alone; a reduction writes one column)
        if (terms < 1 if sums else terms != 0) or (op == UO_REDUCE and cols != 1):
            return False
        var along = terms if sums else cols
        if not _reaches(whole(w + UI_A), (rows - 1) * a_row + (along - 1) * a_col, taken, constants):
            return False
        if op == UO_MATMUL and not _reaches(whole(w + UI_B), (terms - 1) * b_row + (cols - 1) * b_col, taken, constants):
            return False
        if um_is_binary(op) and not _reaches(whole(w + UI_B), (rows - 1) * b_row + (cols - 1) * b_col, taken, constants):
            return False
        taken += rows * cols
    return _reaches(whole(UH_OUT), n_out - 1, taken, constants)


def _node_whole(p: OpWords, at: Int, end: Int, depth: Int, who: String, what: String) raises:
    """The node at word `at`, `depth` levels down, whose words end by `end`, and its children (module note A TREE IS
    CHECKED)."""
    if at + ON_HEAD > end:
        raise _damaged(who, what)
    if depth > OW_NESTED:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": the linear operator given as " + what
            + " is made of operators inside one another more than " + String(OW_NESTED) + " deep; put a long sum or product "
            + "together in halves, (A + B) + (C + D)")
    var kind = op_int(p, at + ON_KIND)
    var size = op_int(p, at + ON_WORDS)
    var rows = op_int(p, at + ON_ROWS)
    var cols = op_int(p, at + ON_COLS)
    var ways = op_int(p, at + ON_WAYS)
    var body = at + ON_HEAD
    if size < ON_HEAD or size > end - at or rows < 1 or cols < 1:
        raise _damaged(who, what)
    var stop = at + size
    var each = _each(op_wide(p))
    var fine = False
    if kind == ON_MATRIX:
        var entries = op_int(p, body) if body < stop else -1
        fine = entries >= 0 and size == ON_HEAD + 1 + rows + 1 + (1 + each) * entries and ways == OW_BOTH
        if fine:
            var first = Int(p) + 4 * (body + 1)
            var code = csr_structure_code(first, first + 4 * (rows + 1), rows, cols, entries)
            if code != CSR_STRUCTURE_OK:
                raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + what + ": "
                    + csr_structure_words(code, rows, cols, entries))
    elif kind == ON_DIAGONAL:
        fine = rows == cols and size == ON_HEAD + each * rows and ways == OW_BOTH
    elif kind == ON_IDENTITY:
        fine = rows == cols and size == ON_HEAD and ways == OW_BOTH
    elif kind == ON_HELD:
        var form = op_int(p, body) if body < stop else 0
        fine = size == ON_HEAD + OH_HEAD and ways == OW_BOTH and (form == HELD_DENSE or form == HELD_SPARSE
                                                                  or (form == HELD_DIAGONAL and rows == cols))
        fine = fine and op_int(p, body + OH_ENTRIES) >= 0 and op_int(p, body + OH_SKIP) >= 0 and (
            p[unsafe_offset=body + OH_SEAL] == _held_seal(p, at))
        if fine:
            operator_held_live(p, at, who, what)
    elif kind == ON_BANDED:
        # (an offset may be any number: the product asks each place whether it is inside)
        var diagonals = op_int(p, body) if body < stop else -1
        var width = op_int(p, body + 1 + diagonals) if diagonals >= 1 and body + 1 + diagonals < stop else -1
        fine = width >= 1 and size - ON_HEAD - 2 - diagonals == each * diagonals * width and ways == OW_BOTH
        for j in range(diagonals if fine else 0):  # small-loop(the diagonals)
            var offset = op_int(p, body + 1 + j)
            for i in range(j):  # small-loop(the diagonals before it)
                if op_int(p, body + 1 + i) == offset:
                    raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + what + ": offset array contains duplicate values")
    elif kind == ON_BLOCKED:
        var height = op_int(p, body) if body + 3 <= stop else 0
        var width = op_int(p, body + 1) if height >= 1 else 0
        var blocks = op_int(p, body + 2) if width >= 1 else -1
        if blocks >= 0 and rows % height == 0 and cols % width == 0:
            var lines = rows // height
            # (each count below the node's words, so that no product of them leaves an Int)
            fine = blocks <= size and height * width <= size and ways == OW_BOTH and (
                size == ON_HEAD + 3 + lines + 1 + blocks + each * blocks * height * width)
            if fine:
                var first = Int(p) + 4 * (body + 3)
                var code = csr_structure_code(first, first + 4 * (lines + 1), lines, cols // width, blocks)
                if code != CSR_STRUCTURE_OK:
                    raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + what + ": "
                        + csr_structure_words(code, lines, cols // width, blocks))
    elif kind == ON_PROGRAM:
        if body + OG_HEAD <= stop:
            var n_args = op_int(p, body + OG_ARGS)
            var forward = op_int(p, body + OG_FORWARD)
            var adjoint = op_int(p, body + OG_ADJOINT)
            var pull = op_int(p, body + OG_PULL)
            # (an address among the words of a caller is no operator: `operator_with_args` writes one after this check)
            var here = (p[unsafe_offset=body + OG_THERE] | p[unsafe_offset=body + OG_LOW] | p[unsafe_offset=body + OG_HIGH]) == 0
            if (here and n_args >= 0 and forward >= 0 and adjoint >= 0 and pull >= 0
                    and size == ON_HEAD + OG_HEAD + each * (n_args + forward + adjoint + pull)):
                var first = Int(p) + 4 * (body + OG_HEAD + each * n_args)
                fine = ways == ((OW_FORWARD if forward > 0 else 0) | (OW_ADJOINT if adjoint > 0 else 0))
                if fine and forward > 0:
                    fine = _plan_whole(op_words(first), forward, cols, rows, n_args, each)
                if fine and adjoint > 0:
                    fine = _plan_whole(op_words(first + 4 * each * forward), adjoint, rows, cols, n_args, each)
                if fine and pull > 0:
                    fine = n_args > 0 and _plan_whole(op_words(first + 4 * each * (forward + adjoint)), pull, cols, n_args, n_args + rows, each)
    else:
        # the kinds with children: how many there are and where the first begins
        var count = 1
        var first = body
        if kind == ON_SUM or kind == ON_PRODUCT or kind == ON_KRON:
            count = 2
        elif kind == ON_SCALED or kind == ON_POWER:
            first = first_child(p, at)
        elif kind == ON_BLOCKS:
            count = op_int(p, body) if body < stop else 0
            first = body + 1
        elif kind == ON_CYCLE and each == 2:  # (a hierarchy is float32's)
            count = 0
        elif kind == ON_CYCLE:
            count = 0
            if body + OC_HEAD <= stop:
                var levels = op_int(p, body + OC_LEVELS)
                var before = op_int(p, body + OC_BEFORE)
                var after = op_int(p, body + OC_AFTER)
                var form = op_int(p, body + OC_FORM)
                var solved = op_int(p, body + OC_SOLVED)
                var alike = op_int(p, body + OC_SYMMETRIC)
                # (the sweeps below the node's words, so that no product of them leaves an Int; the levels as a tree's, since
                # operators/steps.mojo `_visit` calls itself once a level)
                if (levels >= 1 and levels <= OW_NESTED and before >= 0 and before <= size and after >= 0 and after <= size
                        and form >= CYCLE_V and form <= CYCLE_F and alike >= -1 and alike <= 1
                        and (solved == 1 or (solved == 0 and before + after > 0))):
                    count = 4 * (levels - 1) + 2
                    first = body + OC_HEAD + levels * (before + after)
        elif kind != ON_TURNED and kind != ON_AUGMENTED:
            count = 0
        if count < 1 or count > size or first > stop:
            raise _damaged(who, what)
        var child = first
        var m = List[Int]()  # the first two children's shapes, or the blocks' sums
        var both = OW_BOTH
        for _ in range(count):  # small-loop(a node's children: two, or a block diagonal's)
            _node_whole(p, child, stop, depth + 1, who, what)
            m.append(op_int(p, child + ON_ROWS))
            m.append(op_int(p, child + ON_COLS))
            both = both & op_int(p, child + ON_WAYS)
            child += op_int(p, child + ON_WORDS)
        fine = child == stop
        if kind == ON_SCALED:
            fine = fine and m[0] == rows and m[1] == cols and ways == both
        elif kind == ON_POWER:
            fine = fine and op_int(p, body) >= 0 and m[0] == rows and m[1] == cols and rows == cols and ways == both
        elif kind == ON_TURNED:
            fine = fine and m[0] == cols and m[1] == rows and ways == _ways_turned(both)
        elif kind == ON_AUGMENTED:
            fine = fine and rows == m[0] + m[1] and cols == rows and ways == (OW_BOTH if both == OW_BOTH else 0)
        elif kind == ON_SUM:
            fine = fine and m[0] == rows and m[1] == cols and m[2] == rows and m[3] == cols and ways == both
        elif kind == ON_PRODUCT:
            fine = fine and m[0] == rows and m[1] == m[2] and m[3] == cols and ways == both
        elif kind == ON_KRON:
            fine = fine and rows == m[0] * m[2] and cols == m[1] * m[3] and ways == both
        elif kind == ON_CYCLE:
            fine = fine and rows == cols and m[0] == rows and ways == OW_BOTH
            if fine:
                var nodes = cycle_nodes(p, at)
                var last = count - 2
                for k in range(count):  # small-loop(the hierarchy's matrices: their kinds, and that each level fits the next)
                    var of_level = k % 4
                    var node_kind = op_int(p, nodes[k] + ON_KIND)
                    var n = m[2 * (k - of_level)]  # the level's order, its matrix' rows
                    if of_level == 1 and (k < last or op_int(p, body + OC_SOLVED) == 0):
                        fine = fine and (node_kind == ON_DIAGONAL or held_as(p, nodes[k], HELD_DIAGONAL))
                    else:
                        fine = fine and (node_kind == ON_MATRIX or held_as(p, nodes[k], HELD_SPARSE))
                    if of_level < 2:
                        fine = fine and m[2 * k] == n and m[2 * k + 1] == n
                    elif of_level == 2:
                        fine = fine and m[2 * k] == n and m[2 * k + 1] == m[2 * (k + 2)]
                    else:
                        fine = fine and m[2 * k] == m[2 * (k + 1)] and m[2 * k + 1] == n
        else:
            var down = 0
            var across = 0
            for k in range(count):  # small-loop(the blocks)
                down += m[2 * k]
                across += m[2 * k + 1]
            fine = fine and down == rows and across == cols and ways == both
    if not fine:
        raise _damaged(who, what)


def operator_admit(address: Int, count: Int, who: String, what: String, wide: Bool = False) raises -> OperatorView:
    """The operator in the `count` uint32 words at host `address`, checked; `what` names the argument. `wide`: the caller multiplies by one
    of float64 numbers too; every other caller computes in float32, and such an operator is refused in words."""
    var p = op_words(address)
    if (count < OW_HEAD + ON_HEAD or op_int(p, 0) != OW_MAGIC or (op_int(p, OW_VERSION) != OW_VERSION and not op_wide(p))
            or op_int(p, OW_WORDS) != count):
        raise _damaged(who, what)
    if op_wide(p) and not wide:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": the linear operator given as " + what + " holds float64 numbers, and "
            + "this call computes in float32: make the operator with dtype='float32'")
    _node_whole(p, OW_HEAD, count, 1, who, what)
    var root = OW_HEAD
    if (op_int(p, root + ON_WORDS) != count - OW_HEAD or op_int(p, root + ON_ROWS) != op_int(p, OW_ROWS)
            or op_int(p, root + ON_COLS) != op_int(p, OW_COLS) or op_int(p, root + ON_WAYS) != op_int(p, OW_WAYS)):
        raise _damaged(who, what)
    return OperatorView(address, count)


def operator_as_matrix(a: OperatorView, mut desc: List[Int64]) -> Bool:
    """Whether the operator, of float32 numbers, is a matrix and no more (aslinearoperator's): then `desc` is the sparse descriptor of that
    matrix, whose arrays stand among the operator's words, and a function reads it as it reads any sparse matrix, bit for bit."""
    if a.kind() != ON_MATRIX:
        return False
    var body = OW_HEAD + ON_HEAD
    var held = SparseCsr32()
    held.rows = a.rows
    held.cols = a.cols
    held.nnz = op_int(op_words(a.address), body)
    var first = a.address + 4 * (body + 1)
    held.block = [first, first + 4 * (a.rows + 1), first + 4 * (a.rows + 1 + held.nnz)]
    sparse_csr_descriptor(held, desc)
    return True


def operator_needs(a: OperatorView, ways: Int, who: String, what: String) raises:
    """Refuses an operator that lacks one of the products `ways` a solver takes."""
    if ways & OW_FORWARD != 0 and a.ways & OW_FORWARD == 0:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + " multiplies by " + what + ", and this operator has no "
            + "matvec: it is the adjoint of one made without rmatvec. Give that LinearOperator an rmatvec")
    if ways & OW_ADJOINT != 0 and a.ways & OW_ADJOINT == 0:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + " multiplies by the transpose of " + what
            + ", and this operator has no rmatvec: make it with LinearOperator(shape, matvec, rmatvec), whose rmatvec is a "
            + "saved program of the transpose's product")
