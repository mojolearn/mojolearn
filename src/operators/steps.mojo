# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PRODUCT OF AN OPERATOR AS A LIST OF LAUNCHES (lane w1188, 2026-12-30): the tree of operators/words.mojo walked once,
on the host, into steps, and the one driver that runs them on either column (operators/host_run.mojo, operators/device.mojo).

MANY VECTORS AT ONCE. A product takes k vectors side by side, a row a vector: a solver's one, a block method's block, a
probe's. Every step is a launch over all of them, so a block costs the launches of one vector.

WHAT A NODE COSTS A PRODUCT, in launches:
  a matrix, a diagonal, an identity, a table of diagonals, blocks   1
  a program     1 for its input, 1 a stage of the program (usermodel/stages.mojo), 1 for its answer
  a A           A's and 1
  A + B         A's, B's and 1
  A B           A's and B's
  A^p           p times A's
  block diag    its blocks'
  A kron B      A's, B's and 2 (x as a matrix X: X B^T, turned, times A^T, turned back)
  a cycle       1 a sweep, and at a visit of a level 3 more: the residual, its restriction, the coarse correction added; 1 on
                the coarsest level, where it is solved (`cycle_steps`)

WHERE A VECTOR STANDS (`OpPlace`): word `at` of the caller's source, the caller's answer, or the runner's own words, each
vector `step` words after the last. The runner's words are laid out once for the most vectors a product will have.

A PROGRAM'S ARGUMENTS are loaded once, when a runner is made, into every evaluation's own words (no instruction writes an
input's), so a product loads the vector alone.

THE ORDER OF EVERY SUM is a function of the operator alone: a matrix row's is spectral/spmv_order.mojo's, a program's
usermodel/stages.mojo's, a sum of operators is left plus right. So every column has the same bits.

Host code, once a call but for `operator_run`, whose loop is over the operator's structure. State: none."""
from core.host_column import host_items
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.sparse_admit import SPARSE_CSC, SparseCsr32, SparseDesc, sparse_admit_csr32
from operators.words import (
    ON_AUGMENTED, ON_BLOCKS, ON_COLS, ON_DIAGONAL, ON_HEAD, ON_IDENTITY, ON_KIND, ON_KRON, ON_MATRIX, ON_POWER, ON_PRODUCT,
    OG_ADJOINT, OG_ARGS, OG_FORWARD, OG_HEAD, OG_HIGH, OG_LOW, OG_PULL, OG_THERE, ON_PROGRAM, ON_ROWS, ON_SCALED, ON_SUM,
    ON_TURNED, ON_WORDS, OW_HEAD, OW_LAUNCHES, OperatorView, OpWords, op_float, op_int, op_words,
    CYCLE_F, CYCLE_V, OC_AFTER, OC_BEFORE, OC_FORM, OC_HEAD, OC_LEVELS, OC_SOLVED, OC_SYMMETRIC, ON_CYCLE, cycle_nodes,
    ON_BANDED, ON_BLOCKED, HELD_DIAGONAL, HELD_SPARSE, OH_FORM, ON_HELD, held_address, held_as, node_entries,
)
from usermodel.arith import UF32P
from usermodel.stages import UM_RUN, um_runs, um_spare, um_stages
from usermodel.words import UH_CONST, UH_OUT, UH_SLOTS

# ---- the steps
comptime ST_COPY = 0       # d = s
comptime ST_SCALE = 1      # d = alpha s
comptime ST_DIAGONAL = 2   # d = v s, v the leaf's values
comptime ST_ADD = 3        # d = d + s
comptime ST_TURN = 4       # each vector of s a `first` x `many` matrix, d its transpose
comptime ST_MATRIX = 5     # d = the leaf's matrix times s
comptime ST_STAGE = 6      # one stage of the leaf's program: `many` instructions from `first` on
comptime ST_TERMS = 7      # the runs of a long sum of `terms`, instruction `first`
comptime ST_MEET = 8       # the runs' sums of a level, `terms` an element, summed in runs
comptime ST_CONSTANT = 9   # d = the program's constants from word `first` on: an answer the vector does not reach
comptime ST_WEIGH = 10     # d = alpha (w s), w the leaf's values: a sweep from zero
# a row of the leaf's matrix A joined with vectors that stand there (`OperatorColumn.join`): one launch in place of two
comptime ST_RELAX = 11     # d = s + alpha w (o - A s), w the values of the leaf `beside`: a sweep
comptime ST_RESIDUAL = 12  # d = o - A s
comptime ST_GAIN = 13      # d = d + A s
# a matrix in a form of its own (`OperatorColumn.formed`)
comptime ST_BANDED = 14         # d = the leaf's table of diagonals times s: `first` the table's width, `many` the columns it reaches
comptime ST_BANDED_TURNED = 15  # its transpose times s: `many` the matrix' rows
comptime ST_BLOCKED = 16        # d = the leaf's blocks, `first` x `many` each, times s

# ---- which of a node's forms a leaf is
comptime OF_ITSELF = 0
comptime OF_TURNED = 1
comptime OF_PULL = 2  # a program's gradient in its arguments

# ---- where a vector stands
comptime IN_SOURCE = 0
comptime IN_ANSWER = 1
comptime IN_WORDS = 2


@fieldwise_init
struct OpPlace(ImplicitlyCopyable, Movable):
    """Word `at` of what `of` (IN_*) names, vector b `step` words after vector b - 1."""
    var of: Int
    var at: Int
    var step: Int

    def moved(self, by: Int) -> OpPlace:
        return OpPlace(self.of, self.at + by, self.step)


@fieldwise_init
struct OpStep(ImplicitlyCopyable, Movable):
    """One launch: `vectors` k vectors of `count` elements each. `work`: the operations of an element, for the host's
    split."""
    var what: Int
    var leaf: Int
    var vectors: Int
    var count: Int
    var src: OpPlace
    var dst: OpPlace
    var first: Int
    var many: Int
    var terms: Int
    var work: Int
    var alpha: Float32
    var other: OpPlace  # o of a join
    var beside: Int  # the leaf of its w, -1: none


struct OpLeaf(ImplicitlyCopyable, Movable):
    """What a step reads that is no vector, at host addresses: a CSR matrix, a diagonal (`values`), a program's plan
    (`values`, `entries` words), a table of diagonals (`rows` of them, their `offsets` and one word more) or blocks (`rows` rows of
    `entries` blocks). `there`: the values lie on the device (a caller's whose array a session has there); `places_there`: the
    offsets and the columns do. `dense_cols`, where it is not 0: the leaf is the CSR, `rows` by `dense_cols`, of the nonzeros of
    the dense matrix at device `values`, or (`dense_turned`) of its transpose's, made when a runner is (operators/held.mojo).
    `turned_from`, where it is not 0: the three device arrays are those of a CSR of so many rows, and the leaf is its transpose,
    made when a runner is."""
    var rows: Int
    var entries: Int
    var offsets: Int
    var columns: Int
    var values: Int
    var value_words: Int
    var there: Bool
    var places_there: Bool
    var dense_cols: Int
    var dense_turned: Bool
    var turned_from: Int

    def __init__(out self, rows: Int, entries: Int, offsets: Int, columns: Int, values: Int, value_words: Int, there: Bool = False,
                 places_there: Bool = False, dense_cols: Int = 0, dense_turned: Bool = False, turned_from: Int = 0):
        self.turned_from = turned_from
        self.dense_cols = dense_cols
        self.dense_turned = dense_turned
        self.there = there
        self.places_there = places_there
        self.rows = rows
        self.entries = entries
        self.offsets = offsets
        self.columns = columns
        self.values = values
        self.value_words = value_words


@fieldwise_init
struct OpLoad(ImplicitlyCopyable, Movable):
    """A program's arguments: `count` numbers at `address` (`there`: of the device), to word `at` of each of the `vectors`
    evaluations, `step` words apart (once, when a runner is made)."""
    var there: Bool
    var address: Int
    var count: Int
    var at: Int
    var step: Int
    var vectors: Int


struct OperatorPlan(Movable):
    """The steps of A x, or of A^T y, for at most `most` vectors at once. Borrows the operator's words (its leaves name
    them); `held` owns the transposes made of its matrices."""
    var rows: Int  # of the product's answer
    var cols: Int  # of the vector it takes
    var most: Int
    var words: Int  # the runner's own words
    var steps: List[OpStep]
    var leaves: List[OpLeaf]
    var loads: List[OpLoad]
    var held: List[SparseCsr32]
    var known: List[Int]  # (node, which of its forms, leaf) of every leaf: what meets a node again reads one
    var formed: Bool  # whether a step is a matrix' in a form of its own (ST_BANDED ..): the driver of the others asks for none

    def __init__(out self, a: OperatorView, turned: Bool, most: Int, who: String) raises:
        self = Self(a.cols if turned else a.rows, a.rows if turned else a.cols, max(most, 1))
        node_steps(self, op_words(a.address), OW_HEAD, turned, 1, OpPlace(IN_SOURCE, 0, self.cols), OpPlace(IN_ANSWER, 0, self.rows),
              who)

    def __init__(out self, rows: Int, cols: Int, most: Int):
        """No step yet."""
        self.rows = rows
        self.cols = cols
        self.most = most
        self.words = 0
        self.steps = List[OpStep]()
        self.leaves = List[OpLeaf]()
        self.loads = List[OpLoad]()
        self.held = List[SparseCsr32]()
        self.known = List[Int]()
        self.formed = False

    def room(mut self, vectors: Int, words: Int) -> OpPlace:
        """`words` of the runner's for each of `vectors` k vectors, k at most `most`."""
        var place = OpPlace(IN_WORDS, self.words, words)
        self.words += vectors * self.most * words
        return place

    def leaf_of(self, at: Int, form: Int) -> Int:
        """The leaf the node at word `at` has already for `form` (OF_*), or -1."""
        for k in range(0, len(self.known), 3):  # small-loop(the operator's leaves)
            if self.known[k] == at and self.known[k + 1] == form:
                return self.known[k + 2]
        return -1

    def add_leaf(mut self, at: Int, form: Int, leaf: OpLeaf) -> Int:
        self.leaves.append(leaf)
        self.known.append(at)
        self.known.append(form)
        self.known.append(len(self.leaves) - 1)
        return len(self.leaves) - 1

    def load(mut self, g: OpLoad):
        """One more load, unless it is one there is (a further factor of a power evaluates in the same words)."""
        for k in range(len(self.loads)):  # small-loop(the operator's programs)
            if self.loads[k].at == g.at and self.loads[k].address == g.address:
                return
        self.loads.append(g)

    def bounded(self, who: String) raises:
        """Whether the steps so far are a list one product may run: asked where a power repeats its factor's and where a cycle
        visits a level (admission, once a factor or a visit: a W cycle's visits double with each level)."""
        if len(self.steps) > OW_LAUNCHES:
            raise Error("ValueError: mojolearn.sparse.linalg." + who + ": one product of this linear operator is more than "
                + String(OW_LAUNCHES) + " launches: take a smaller power, or a matrix of the repeated factor, and of a multigrid "
                + "hierarchy of many levels cycle='V' or 'F'")

    def put(mut self, what: Int, vectors: Int, count: Int, src: OpPlace, dst: OpPlace, leaf: Int = -1,
            alpha: Float32 = 1.0, first: Int = 0, many: Int = 0, terms: Int = 0, work: Int = 1):
        self.steps.append(OpStep(what, leaf, vectors, count, src, dst, first, many, terms, work, alpha, src, -1))

    def join(mut self, what: Int, vectors: Int, count: Int, src: OpPlace, other: OpPlace, dst: OpPlace, leaf: Int,
             beside: Int = -1, alpha: Float32 = 1.0):
        """ST_RELAX, ST_RESIDUAL, ST_GAIN."""
        var work = 3 + self.leaves[leaf].entries // max(count, 1)
        self.steps.append(OpStep(what, leaf, vectors, count, src, dst, 0, 0, 0, work, alpha, other, beside))


def _matrix_leaf(mut plan: OperatorPlan, p: OpWords, at: Int, turned: Bool, who: String) raises -> Int:
    """The CSR of a matrix node, or of its transpose (the core's one admission turns it: entries of a row in the order of
    their columns, as sparse.linalg's own transpose of a matrix stands). One that lies on the device (HELD_SPARSE) is read there,
    and turned there when a runner is made, into the same words."""
    var known = plan.leaf_of(at, OF_TURNED if turned else OF_ITSELF)
    if known >= 0:
        return known
    var rows = op_int(p, at + ON_ROWS)
    var cols = op_int(p, at + ON_COLS)
    if op_int(p, at + ON_KIND) == ON_HELD:
        var many = node_entries(p, at)
        var first = held_address(p, at)
        var across = first + 4 * (rows + 1)
        if turned:
            return plan.add_leaf(at, OF_TURNED, OpLeaf(cols, many, first, across, across + 4 * many, many, True, True, turned_from=rows))
        return plan.add_leaf(at, OF_ITSELF, OpLeaf(rows, many, first, across, across + 4 * many, many, True, True))
    var entries = op_int(p, at + ON_HEAD)
    var offsets = Int(p) + 4 * (at + ON_HEAD + 1)
    var columns = offsets + 4 * (rows + 1)
    var values = columns + 4 * entries
    if turned:
        var d = SparseDesc()
        d.layout = SPARSE_CSC
        d.rows = cols
        d.cols = rows
        d.nnz = entries
        d.data = values
        d.data_dtype = MEMBER_F32
        d.indices = columns
        d.index_dtype = MEMBER_I32
        d.pointers = offsets
        d.pointer_dtype = MEMBER_I32
        var made = sparse_admit_csr32(d, who, True, False, False)
        var leaf = plan.add_leaf(at, OF_TURNED, OpLeaf(cols, made.nnz, made.block[0], made.block[1], made.block[2], made.nnz))
        plan.held.append(made^)  # (the arrays' addresses are their lists' own: a move keeps them)
        return leaf
    return plan.add_leaf(at, OF_ITSELF, OpLeaf(rows, entries, offsets, columns, values, entries))


def banded_step(mut plan: OperatorPlan, leaf: Int, turned: Bool, rows: Int, cols: Int, width: Int, vectors: Int, src: OpPlace,
                dst: OpPlace):
    """The product of a rows x cols table of diagonals `width` wide, or of its transpose. One launch."""
    plan.formed = True
    if turned:
        plan.put(ST_BANDED_TURNED, vectors, cols, src, dst, leaf=leaf, first=width, many=rows, work=1 + 2 * plan.leaves[leaf].rows)
    else:
        plan.put(ST_BANDED, vectors, rows, src, dst, leaf=leaf, first=width, many=min(width, cols), work=1 + 2 * plan.leaves[leaf].rows)


def blocked_step(mut plan: OperatorPlan, leaf: Int, rows: Int, height: Int, width: Int, vectors: Int, src: OpPlace, dst: OpPlace):
    """The product of a matrix of height x width blocks. One launch."""
    plan.formed = True
    var entries = plan.leaves[leaf].entries * height * width
    plan.put(ST_BLOCKED, vectors, rows, src, dst, leaf=leaf, first=height, many=width, work=1 + entries // max(rows, 1))


def _blocked_turned(mut plan: OperatorPlan, p: OpWords, at: Int, who: String) raises -> Int:
    """The transpose of a matrix of blocks as a CSR leaf: its cells by rows, read as a CSC matrix' by the core's one admission."""
    var known = plan.leaf_of(at, OF_TURNED)
    if known >= 0:
        return known
    var body = at + ON_HEAD
    var rows = op_int(p, at + ON_ROWS)
    var height = op_int(p, body)
    var width = op_int(p, body + 1)
    var blocks = op_int(p, body + 2)
    var lines = body + 3
    var columns_at = lines + rows // height + 1
    var values_at = columns_at + blocks
    var entries = blocks * height * width
    var offsets = List[Int32](length=rows + 1, fill=Int32(0))
    var columns = List[Int32](unsafe_uninit_length=max(entries, 1))
    var values = List[Float32](unsafe_uninit_length=max(entries, 1))

    def row(r: Int) {mut offsets, mut columns, mut values, imm p, imm height, imm width, imm lines, imm columns_at, imm values_at}:
        var line = r // height
        var down = r - line * height
        var lo = op_int(p, lines + line)
        var hi = op_int(p, lines + line + 1)
        var to = (lo * height + down * (hi - lo)) * width
        offsets[r + 1] = Int32(to + (hi - lo) * width)
        for b in range(lo, hi):  # this row's blocks
            for c in range(width):  # the block's row
                columns[to] = Int32(op_int(p, columns_at + b) * width + c)
                values[to] = op_float(p, values_at + (b * height + down) * width + c)
                to += 1

    host_items(row, rows, 3 * entries + rows)
    var d = SparseDesc()
    d.layout = SPARSE_CSC
    d.rows = op_int(p, at + ON_COLS)
    d.cols = rows
    d.nnz = entries
    d.data = Int(values.unsafe_ptr())
    d.data_dtype = MEMBER_F32
    d.indices = Int(columns.unsafe_ptr())
    d.index_dtype = MEMBER_I32
    d.pointers = Int(offsets.unsafe_ptr())
    d.pointer_dtype = MEMBER_I32
    var made = sparse_admit_csr32(d, who, True, False, False)
    _ = len(offsets)  # read through their addresses above
    _ = len(columns)
    _ = len(values)
    var leaf = plan.add_leaf(at, OF_TURNED, OpLeaf(d.rows, made.nnz, made.block[0], made.block[1], made.block[2], made.nnz))
    plan.held.append(made^)
    return leaf


def program_steps(mut plan: OperatorPlan, p: OpWords, at: Int, form: Int, vectors: Int, src: OpPlace, other: OpPlace,
                  dst: OpPlace) raises:
    """One evaluation a vector of the program of the node at word `at`, in one of its forms: the vector into each evaluation's
    first words, the stages, the answer. `other`: the cotangents, the last input of the pullback (OF_PULL alone reads it)."""
    var body = at + ON_HEAD
    var n_args = op_int(p, body + OG_ARGS)
    var plan_at = body + OG_HEAD + n_args
    var count = op_int(p, body + OG_FORWARD)
    if form != OF_ITSELF:
        plan_at += count
        count = op_int(p, body + OG_ADJOINT)
    if form == OF_PULL:
        plan_at += count
        count = op_int(p, body + OG_PULL)
    if count == 0:  # (refused before a solve begins: operators/words.mojo `operator_needs`)
        raise Error("RuntimeError: mojolearn core: a linear operator was asked for a product it does not have")
    var n_in = op_int(p, at + (ON_ROWS if form == OF_TURNED else ON_COLS))
    var n_out = op_int(p, at + (ON_COLS if form == OF_TURNED else ON_ROWS))
    var address = Int(p) + 4 * plan_at
    var leaf = plan.leaf_of(at, form)
    if leaf < 0:
        leaf = plan.add_leaf(at, form, OpLeaf(0, 0, 0, 0, address, count))
    var words = List[Float32](capacity=count)  # the plan as its analysis reads it
    var q = op_words(address)
    for k in range(count):  # admission: the plan's words, once a call (its constants the caller's data)
        words.append(op_float(q, k))
    var stages = um_stages[DType.float32](words, 0)
    var spare = um_spare(stages)
    var slots = op_int(q, UH_SLOTS)
    var own = plan.room(vectors, slots)
    var runs_at = plan.room(vectors, spare) if spare > 0 else own
    if n_args > 0:
        var there = p[unsafe_offset=body + OG_THERE] != 0
        var args_at = Int(p) + 4 * (body + OG_HEAD)
        if there:  # (operators/words.mojo `operator_with_args`)
            args_at = Int(p[unsafe_offset=body + OG_LOW]) | (Int(p[unsafe_offset=body + OG_HIGH]) << 32)
        plan.load(OpLoad(there, args_at, n_args, own.at + n_in, slots, vectors))
    plan.put(ST_COPY, vectors, n_in, src, own)
    if form == OF_PULL:
        plan.put(ST_COPY, vectors, n_out, other, own.moved(n_in + n_args))
        n_out = n_args
    for s in range(len(stages)):  # driver-loop: over the program's stages
        var g = stages[s]
        if g.terms == 0:
            plan.put(ST_STAGE, vectors, g.elements, own, own, leaf=leaf, first=g.first, many=g.count, work=g.work)
            continue
        var runs = um_runs(g.terms)
        var from_ = OpPlace(IN_WORDS, runs_at.at, g.elements * runs)
        plan.put(ST_TERMS, vectors, g.elements * runs, own, from_, leaf=leaf, first=g.first, many=runs, terms=g.terms,
                 work=2 * min(UM_RUN, g.terms))
        var used = vectors * plan.most * g.elements * runs
        while runs > 1:  # driver-loop: over the levels of a long sum, the last one's answer the instruction's
            var terms = runs
            runs = um_runs(terms)
            var to = own.moved(g.into) if runs == 1 else OpPlace(IN_WORDS, runs_at.at + used, g.elements * runs)
            plan.put(ST_MEET, vectors, g.elements * runs, from_, to, many=runs, terms=terms, work=2 * min(UM_RUN, terms))
            used += vectors * plan.most * g.elements * runs
            from_ = to
    var answer = op_int(q, UH_OUT)
    if answer >= 0:
        plan.put(ST_COPY, vectors, n_out, own.moved(answer), dst)
    else:
        plan.put(ST_CONSTANT, vectors, n_out, own, dst, leaf=leaf, first=op_int(q, UH_CONST) - answer - 1)


# ---------------------------------------------------------------- a cycle of a multigrid hierarchy


struct _Cycle(Copyable, Movable):
    """What the visits of one cycle read (operators/words.mojo ON_CYCLE), and the places of its vectors, level by level: two
    for the solution, which a sweep reads in one and writes in the other, one for the right side, one for the residual."""
    var levels: Int
    var turned: Bool
    var solved: Bool
    var vectors: Int
    var orders: List[Int]
    var matrix: List[Int]  # the leaf of each level's A, and of W, P, R (or their transposes); of the coarsest level's inverse
    var weight: List[Int]
    var up: List[Int]
    var down: List[Int]
    var inverse: Int
    var before: List[List[Float32]]  # each level's factors of the sweeps before the coarse correction, and after it
    var after: List[List[Float32]]
    var solution: List[List[OpPlace]]
    var right: List[OpPlace]
    var rest: List[OpPlace]

    def __init__(out self, levels: Int, turned: Bool, solved: Bool, vectors: Int):
        self.levels = levels
        self.turned = turned
        self.solved = solved
        self.vectors = vectors
        self.orders = List[Int]()
        self.matrix = List[Int]()
        self.weight = List[Int]()
        self.up = List[Int]()
        self.down = List[Int]()
        self.inverse = -1
        self.before = List[List[Float32]]()
        self.after = List[List[Float32]]()
        self.solution = List[List[OpPlace]]()
        self.right = List[OpPlace]()
        self.rest = List[OpPlace]()


def _sweeps(mut plan: OperatorPlan, c: _Cycle, l: Int, factors: List[Float32], mut which: Int, mut zero: Bool):
    """The sweeps x += factor W (b - A x) of level l, x in place `which` of its two (`zero`: x is 0 and stands nowhere)."""
    for k in range(len(factors)):  # driver-loop: over the sweeps
        if zero:
            plan.put(ST_WEIGH, c.vectors, c.orders[l], c.right[l], c.solution[l][which], leaf=c.weight[l], alpha=factors[k])
            zero = False
            continue
        plan.join(ST_RELAX, c.vectors, c.orders[l], c.solution[l][which], c.right[l], c.solution[l][1 - which], c.matrix[l],
                  c.weight[l], factors[k])
        which = 1 - which


def _visit(mut plan: OperatorPlan, c: _Cycle, l: Int, form: Int, start: Int, begins_at_zero: Bool, who: String) raises -> Int:
    """One visit of level l for the right side that stands there: in which of the level's two places its answer is. The visit
    parts from the solution in place `start`, or from zero."""
    plan.bounded(who)
    var n = c.orders[l]
    var which = start
    if l == c.levels - 1 and c.solved:
        plan.put(ST_MATRIX, c.vectors, n, c.right[l], c.solution[l][which], leaf=c.inverse, work=1 + n)
        return which
    var zero = begins_at_zero
    _sweeps(plan, c, l, c.before[l], which, zero)
    if l < c.levels - 1:
        var rest = c.right[l]  # (from zero without a sweep: the right side itself)
        if not zero:
            rest = c.rest[l]
            plan.join(ST_RESIDUAL, c.vectors, n, c.solution[l][which], c.right[l], rest, c.matrix[l])
        var entries = plan.leaves[c.down[l]].entries
        plan.put(ST_MATRIX, c.vectors, c.orders[l + 1], rest, c.right[l + 1], leaf=c.down[l],
                 work=1 + entries // max(c.orders[l + 1], 1))
        # THE FORM: V one visit of the next level, W two, F an F visit and then a V one, whose transpose is the V one first.
        # The coarsest level is visited once: a second solve of it adds nothing
        var first = form
        if form == CYCLE_F and c.turned:
            first = CYCLE_V
        var there = _visit(plan, c, l + 1, first, 0, True, who)
        if form != CYCLE_V and l + 1 < c.levels - 1:
            var second = form
            if form == CYCLE_F and not c.turned:
                second = CYCLE_V
            there = _visit(plan, c, l + 1, second, there, False, who)
        if zero:
            plan.put(ST_MATRIX, c.vectors, n, c.solution[l + 1][there], c.solution[l][which], leaf=c.up[l],
                     work=1 + plan.leaves[c.up[l]].entries // n)
            zero = False
        else:
            plan.join(ST_GAIN, c.vectors, n, c.solution[l + 1][there], c.right[l], c.solution[l][which], c.up[l])
    _sweeps(plan, c, l, c.after[l], which, zero)
    return which


def cycle_steps(mut plan: OperatorPlan, p: OpWords, at: Int, turned_asked: Bool, vectors: Int, src: OpPlace, dst: OpPlace,
                who: String) raises:
    """The steps of one cycle from zero for the right side at `src` (`turned_asked`: of its transpose). THE TRANSPOSE of a
    visit has the sweeps after first, in the other order, then those before, A^T for A, R^T for P and P^T for R, the coarsest
    inverse turned. A symmetric cycle is its own, and is not turned: no matrix of it is."""
    var body = at + ON_HEAD
    var turned = turned_asked and op_int(p, body + OC_SYMMETRIC) != 1
    var levels = op_int(p, body + OC_LEVELS)
    var before = op_int(p, body + OC_BEFORE)
    var after = op_int(p, body + OC_AFTER)
    var nodes = cycle_nodes(p, at)
    var c = _Cycle(levels, turned, op_int(p, body + OC_SOLVED) == 1, vectors)
    var factor_at = body + OC_HEAD
    for l in range(levels):  # driver-loop: over the levels
        var node = 4 * l
        c.orders.append(op_int(p, nodes[node] + ON_ROWS))
        var one = List[Float32]()
        var two = List[Float32]()
        for k in range(before + after):  # small-loop(the sweeps, the transpose's from the last)
            var factor = op_float(p, factor_at + (before + after - 1 - k if turned else k))
            if k < (after if turned else before):
                one.append(factor)
            else:
                two.append(factor)
        factor_at += before + after
        c.before.append(one^)
        c.after.append(two^)
        if l == levels - 1 and c.solved:
            c.inverse = _matrix_leaf(plan, p, nodes[node + 1], turned, who)
            c.matrix.append(-1)
            c.weight.append(-1)
        else:
            c.matrix.append(_matrix_leaf(plan, p, nodes[node], turned, who))
            var weights = plan.leaf_of(nodes[node + 1], OF_ITSELF)  # (a further factor of a power meets it again)
            if weights < 0:
                var there = op_int(p, nodes[node + 1] + ON_KIND) == ON_HELD
                var values = held_address(p, nodes[node + 1]) if there else Int(p) + 4 * (nodes[node + 1] + ON_HEAD)
                weights = plan.add_leaf(nodes[node + 1], OF_ITSELF, OpLeaf(0, 0, 0, 0, values, c.orders[l], there))
            c.weight.append(weights)
        if l < levels - 1:
            c.up.append(_matrix_leaf(plan, p, nodes[node + 3 if turned else node + 2], turned, who))
            c.down.append(_matrix_leaf(plan, p, nodes[node + 2 if turned else node + 3], turned, who))
    # the finest level's answer stands in `dst` after its last sweep: it begins in the other place when a count of sweeps
    # that change places is odd
    var changes = max(len(c.before[0]) - 1, 0) + len(c.after[0])
    if levels == 1:
        changes = 0 if c.solved else before + after - 1
    for l in range(levels):  # driver-loop: over the levels
        var n = c.orders[l]
        var two = List[OpPlace]()
        two.append(dst if l == 0 else plan.room(vectors, n))
        two.append(plan.room(vectors, n) if l > 0 or changes > 0 else dst)
        c.solution.append(two^)
        c.right.append(src if l == 0 else plan.room(vectors, n))
        c.rest.append(plan.room(vectors, n) if l < levels - 1 else src)
    _ = _visit(plan, c, 0, op_int(p, body + OC_FORM), changes % 2, True, who)


def node_steps(mut plan: OperatorPlan, p: OpWords, at: Int, turned: Bool, vectors: Int, src: OpPlace, dst: OpPlace,
               who: String) raises:
    """The steps that put the node at word `at` (`turned`: its transpose) times `vectors` k vectors at `src` into `dst`.
    `src` is only read; no step reads `dst` before this node wrote it."""
    var kind = op_int(p, at + ON_KIND)
    var body = at + ON_HEAD
    var rows = op_int(p, at + (ON_COLS if turned else ON_ROWS))
    var cols = op_int(p, at + (ON_ROWS if turned else ON_COLS))
    if kind == ON_MATRIX:
        var leaf = _matrix_leaf(plan, p, at, turned, who)
        var entries = plan.leaves[leaf].entries
        plan.put(ST_MATRIX, vectors, rows, src, dst, leaf=leaf, work=1 + entries // rows)
    elif kind == ON_DIAGONAL:
        var leaf = plan.leaf_of(at, OF_ITSELF)  # (its own transpose)
        if leaf < 0:
            leaf = plan.add_leaf(at, OF_ITSELF, OpLeaf(0, 0, 0, 0, Int(p) + 4 * body, rows))
        plan.put(ST_DIAGONAL, vectors, rows, src, dst, leaf=leaf)
    elif kind == ON_IDENTITY:
        plan.put(ST_COPY, vectors, rows, src, dst)
    elif kind == ON_PROGRAM:
        program_steps(plan, p, at, OF_TURNED if turned else OF_ITSELF, vectors, src, src, dst)
    elif kind == ON_SCALED:
        node_steps(plan, p, body + 1, turned, vectors, src, dst, who)
        plan.put(ST_SCALE, vectors, rows, dst, dst, alpha=op_float(p, body))
    elif kind == ON_TURNED:
        node_steps(plan, p, body, not turned, vectors, src, dst, who)
    elif kind == ON_SUM:
        var second = body + op_int(p, body + ON_WORDS)
        node_steps(plan, p, body, turned, vectors, src, dst, who)
        var other = plan.room(vectors, rows)
        node_steps(plan, p, second, turned, vectors, src, other, who)
        plan.put(ST_ADD, vectors, rows, other, dst)
    elif kind == ON_PRODUCT:
        # A B x: B first; its transpose is B^T A^T y: A^T first
        var second = body + op_int(p, body + ON_WORDS)
        var inner = body if turned else second
        var outer = second if turned else body
        var between = plan.room(vectors, op_int(p, inner + (ON_COLS if turned else ON_ROWS)))
        node_steps(plan, p, inner, turned, vectors, src, between, who)
        node_steps(plan, p, outer, turned, vectors, between, dst, who)
    elif kind == ON_POWER:
        var times = op_int(p, body)
        if times == 0:
            plan.put(ST_COPY, vectors, rows, src, dst)
            return
        var now = src
        # the vectors between two factors stand in two places in turn: a factor's answer is never where it reads
        var one = plan.room(vectors, rows) if times > 1 else dst
        var two = plan.room(vectors, rows) if times > 2 else dst
        # every factor lays its own words out alike, so they are the same words: a factor is over when the next begins
        var mark = plan.words
        for t in range(times):  # driver-loop: over the factors of a power
            var to = dst if t == times - 1 else (one if t % 2 == 0 else two)
            plan.words = mark
            plan.bounded(who)
            node_steps(plan, p, body + 1, turned, vectors, now, to, who)
            now = to
    elif kind == ON_BLOCKS:
        var child = body + 1
        var down = 0
        var across = 0
        for _ in range(op_int(p, body)):  # driver-loop: over the blocks
            node_steps(plan, p, child, turned, vectors, src.moved(across), dst.moved(down), who)
            down += op_int(p, child + (ON_COLS if turned else ON_ROWS))
            across += op_int(p, child + (ON_ROWS if turned else ON_COLS))
            child += op_int(p, child + ON_WORDS)
    elif kind == ON_KRON:
        # x is a matrix X, A's columns by B's, and the product A X B^T: B times each of X's rows, turned, A times each of
        # those rows, turned back
        var second = body + op_int(p, body + ON_WORDS)
        var a_out = op_int(p, body + (ON_COLS if turned else ON_ROWS))
        var a_in = op_int(p, body + (ON_ROWS if turned else ON_COLS))
        var b_out = op_int(p, second + (ON_COLS if turned else ON_ROWS))
        var b_in = op_int(p, second + (ON_ROWS if turned else ON_COLS))
        var x = src
        # (the room is laid out either way: a node's words do not depend on where its vector stands, ON_POWER's condition)
        var lined = plan.room(vectors, cols)
        if x.step != cols:  # the rows of X one after another for every vector
            x = lined
            plan.put(ST_COPY, vectors, cols, src, x)
        var z = plan.room(vectors, a_in * b_out)
        node_steps(plan, p, second, turned, vectors * a_in, OpPlace(x.of, x.at, b_in), OpPlace(z.of, z.at, b_out), who)
        var zt = plan.room(vectors, b_out * a_in)
        plan.put(ST_TURN, vectors, a_in * b_out, z, zt, first=a_in, many=b_out)
        var y = plan.room(vectors, b_out * a_out)
        node_steps(plan, p, body, turned, vectors * b_out, OpPlace(zt.of, zt.at, a_in), OpPlace(y.of, y.at, a_out), who)
        plan.put(ST_TURN, vectors, b_out * a_out, y, dst, first=b_out, many=a_out)
    elif kind == ON_AUGMENTED:
        # (its own transpose) x = (u, v): (A v, A^T u)
        var a_rows = op_int(p, body + ON_ROWS)
        node_steps(plan, p, body, False, vectors, src.moved(a_rows), dst, who)
        node_steps(plan, p, body, True, vectors, src, dst.moved(a_rows), who)
    elif kind == ON_CYCLE:
        cycle_steps(plan, p, at, turned, vectors, src, dst, who)
    elif kind == ON_BANDED:
        var diagonals = op_int(p, body)
        var width = op_int(p, body + 1 + diagonals)
        var leaf = plan.leaf_of(at, OF_ITSELF)  # (its transpose reads the same table)
        if leaf < 0:
            leaf = plan.add_leaf(at, OF_ITSELF, OpLeaf(diagonals, 0, Int(p) + 4 * (body + 1), 0, Int(p) + 4 * (body + 2 + diagonals),
                                                       diagonals * width))
        banded_step(plan, leaf, turned, op_int(p, at + ON_ROWS), op_int(p, at + ON_COLS), width, vectors, src, dst)
    elif kind == ON_BLOCKED:
        if turned:
            var csr = _blocked_turned(plan, p, at, who)
            plan.put(ST_MATRIX, vectors, rows, src, dst, leaf=csr, work=1 + plan.leaves[csr].entries // rows)
            return
        var height = op_int(p, body)
        var width = op_int(p, body + 1)
        var blocks = op_int(p, body + 2)
        var leaf = plan.leaf_of(at, OF_ITSELF)
        if leaf < 0:
            var first = Int(p) + 4 * (body + 3)
            var columns = first + 4 * (rows // height + 1)
            leaf = plan.add_leaf(at, OF_ITSELF, OpLeaf(rows // height, blocks, first, columns, columns + 4 * blocks,
                                                       blocks * height * width))
        blocked_step(plan, leaf, rows, height, width, vectors, src, dst)
    elif held_as(p, at, HELD_SPARSE):
        var leaf = _matrix_leaf(plan, p, at, turned, who)
        plan.put(ST_MATRIX, vectors, rows, src, dst, leaf=leaf, work=1 + plan.leaves[leaf].entries // rows)
    elif kind == ON_HELD:
        var address = held_address(p, at)
        if op_int(p, body + OH_FORM) == HELD_DIAGONAL:
            var leaf = plan.leaf_of(at, OF_ITSELF)  # (its own transpose)
            if leaf < 0:
                leaf = plan.add_leaf(at, OF_ITSELF, OpLeaf(0, 0, 0, 0, address, rows, True))
            plan.put(ST_DIAGONAL, vectors, rows, src, dst, leaf=leaf)
            return
        var form = OF_TURNED if turned else OF_ITSELF
        var leaf = plan.leaf_of(at, form)
        if leaf < 0:
            leaf = plan.add_leaf(at, form, OpLeaf(rows, 0, 0, 0, address, 0, True, True, cols, turned))
        plan.put(ST_MATRIX, vectors, rows, src, dst, leaf=leaf, work=1 + cols)
    else:
        raise Error("RuntimeError: mojolearn core: a linear operator of kind " + String(kind))


trait OperatorColumn:
    """A column that runs the steps of one plan: it holds the plan's leaves and the runner's words. `s` and `d` are where the
    step's vectors begin (`operator_run`); operations run in the order they are asked for."""

    def own(mut self, at: Int) -> UF32P:
        """Word `at` of the runner's own."""
        ...

    def move[KIND: Int](mut self, g: OpStep, k: Int, s: UF32P, d: UF32P) raises:
        """ST_COPY, ST_SCALE, ST_DIAGONAL, ST_ADD, ST_TURN, ST_CONSTANT."""
        ...

    def matrix(mut self, g: OpStep, k: Int, s: UF32P, d: UF32P) raises:
        ...

    def program[KIND: Int](mut self, g: OpStep, k: Int, s: UF32P, d: UF32P) raises:
        """ST_STAGE, ST_TERMS, ST_MEET."""
        ...

    def join[KIND: Int](mut self, g: OpStep, k: Int, s: UF32P, o: UF32P, d: UF32P) raises:
        """ST_RELAX, ST_RESIDUAL, ST_GAIN: `o` is where the vectors at `g.other` begin."""
        ...

    def formed[KIND: Int](mut self, g: OpStep, k: Int, s: UF32P, d: UF32P) raises:
        """ST_BANDED, ST_BANDED_TURNED, ST_BLOCKED."""
        ...


def operator_run[FORMED: Bool, C: OperatorColumn](mut c: C, steps: List[OpStep], k: Int, source: UF32P, answer: UF32P) raises:
    """The k rows at `answer` are the operator times the k rows at `source` (k at most the plan's `most`; two places that do
    not overlap). FORMED: the plan's `formed`; the loop of a plan without such a step holds no test for one."""
    for i in range(len(steps)):  # driver-loop: over the operator's structure, one launch a step
        ref g = steps[i]
        var s = source.unsafe_offset(g.src.at) if g.src.of == IN_SOURCE else (
            answer.unsafe_offset(g.src.at) if g.src.of == IN_ANSWER else c.own(g.src.at))
        var d = answer.unsafe_offset(g.dst.at) if g.dst.of == IN_ANSWER else c.own(g.dst.at)
        comptime if FORMED:
            if g.what >= ST_BANDED:
                if g.what == ST_BANDED:
                    c.formed[ST_BANDED](g, k, s, d)
                elif g.what == ST_BANDED_TURNED:
                    c.formed[ST_BANDED_TURNED](g, k, s, d)
                else:
                    c.formed[ST_BLOCKED](g, k, s, d)
                continue
        if g.what == ST_MATRIX:
            c.matrix(g, k, s, d)
        elif g.what == ST_STAGE:
            c.program[ST_STAGE](g, k, s, d)
        elif g.what == ST_COPY:
            c.move[ST_COPY](g, k, s, d)
        elif g.what == ST_DIAGONAL:
            c.move[ST_DIAGONAL](g, k, s, d)
        elif g.what == ST_ADD:
            c.move[ST_ADD](g, k, s, d)
        elif g.what == ST_SCALE:
            c.move[ST_SCALE](g, k, s, d)
        elif g.what == ST_TURN:
            c.move[ST_TURN](g, k, s, d)
        elif g.what == ST_TERMS:
            c.program[ST_TERMS](g, k, s, d)
        elif g.what == ST_MEET:
            c.program[ST_MEET](g, k, s, d)
        elif g.what >= ST_RELAX:
            var o = source.unsafe_offset(g.other.at) if g.other.of == IN_SOURCE else (
                answer.unsafe_offset(g.other.at) if g.other.of == IN_ANSWER else c.own(g.other.at))
            if g.what == ST_RELAX:
                c.join[ST_RELAX](g, k, s, o, d)
            elif g.what == ST_RESIDUAL:
                c.join[ST_RESIDUAL](g, k, s, o, d)
            else:
                c.join[ST_GAIN](g, k, s, o, d)
        elif g.what == ST_WEIGH:
            c.move[ST_WEIGH](g, k, s, d)
        else:
            c.move[ST_CONSTANT](g, k, s, d)
