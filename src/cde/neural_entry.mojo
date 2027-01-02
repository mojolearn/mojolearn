# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The ready model behind the C interface: its first weights, its fit, its answers and their gradient (cde/neural_cells.mojo has the
mathematics; the solve is cdeint's own).

THE FIT is batches in the series' order, each one step of AdamW on the batch's mean loss: the starts, the solve with its steps kept, the
answers and the loss, the solve backward, the weights' gradient summed over the batch in one order, the step. On the device nothing crosses
to the host between two steps: the steps of a solve are counted before the first launch (the method has a fixed step), every number a step
of AdamW needs is sent up once, and the losses come home after the last.

THE WORD W (dtype; cde/request.mojo): chosen once a call. An array of the other width is converted once, before the first launch. A column counts
32-bit words (cde/column.mojo), so every size here passes by `_rent`, `_part` and `_answer`, which count words W.

Once a call each; no state."""
from std.memory import bitcast
from autograd.program_literals import ProgramLiterals
from cde.adam_words import adamw_fixed, adamw_of_step
from cde.column import CdeArgs, CdeColumn, Words, word_singles
from cde.neural_cells import (
    AdamCell, AnswerCell, FirstWeightCell, GivenCell, LOSS_CROSS_ENTROPY, LossCell, NA_BETA1, NA_BETA2, NA_C1, NA_C2, NA_DECAY, NA_DECAY_MUL,
    NA_EPS, NA_LEN, NP_ALL, NP_BATCH, NP_C, NP_FIELD, NP_LEN, NP_LOSS, NP_N, NP_O, NP_ROW, NP_SEED, NP_WIDTH, NP_X_BAR, StartBackCell, StartCell,
    ZeroCell, all_weights, field_plan, field_weights,
)
from cde.neural_pair import AdamBackCell, AddCell, PairArgsCell, PairLossCell, PairStartBackCell, PairStartCell, pair_plan
from cde.request import (
    A_ARGS, A_GIVEN, A_TARGETS, A_X, Answers, F_DECAY, F_RATE, Given, I_ANSWERS_THERE, I_BATCH, I_BATCH_GIVEN, I_CHANNELS, I_EPOCHS, I_HIDDEN, I_LINEAR,
    I_LOSS, I_OUTPUTS, I_SEED, I_SEED_GIVEN, I_WIDTH, I_WITH_X, KnotGrid, PathShape, asks_wide, same_shape,
)
from cde.row_sums import fold_room, fold_rows
from cde.run import CdeArrays, CdeSolving, cde_backward, cde_forward, copy_words
from cde.solve_entry import METHOD_EULER, Stepping, solver_of, solver_pulls
from cde.words import CP_KEEP, CP_X_EACH, CP_Z_EACH
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seed_none import SEED_NONE_MODEL, seed_of_none
from core.width_words import uabs, uge, ugt, ult, upos_inf
from optimize.asked_stepper import AskedSteps
from optimize.fn_shared import opt_shape
from optimize.stepper_call import stepper_dtype, stepper_words
from pkpd.width_steps import oint, onum, oq, osqrt, oword

comptime _MOST_SIZE = 1 << 20


struct _Model(Copyable, Movable):
    """The model's sizes."""

    var channels: Int
    var hidden: Int
    var outputs: Int
    var width: Int

    def __init__(out self, q: F5IntPtr, where: String) raises:
        self.channels = q[unsafe_offset=I_CHANNELS]
        self.hidden = q[unsafe_offset=I_HIDDEN]
        self.outputs = q[unsafe_offset=I_OUTPUTS]
        self.width = q[unsafe_offset=I_WIDTH]
        var sizes: List[Int] = [self.channels, self.hidden, self.outputs, self.width]
        var names: List[String] = ["input_channels", "hidden_channels", "output_channels", "hidden_width"]
        for k in range(4):  # small-loop(the sizes)
            if sizes[k] < 1 or sizes[k] > _MOST_SIZE:
                raise Error("ValueError: " + where + ": " + names[k] + " must be in [1, 1048576], got " + String(sizes[k]))
        if self.weights() > 2147483647:
            raise Error("ValueError: " + where + ": the model has more than 2147483647 weights")

    def field(self) -> Int:
        return field_weights(self.hidden, self.channels, self.width)

    def weights(self) -> Int:
        return all_weights(self.hidden, self.channels, self.width, self.outputs)

    def ints(self) -> List[Int]:
        var p = List[Int](length=NP_LEN, fill=0)
        p[NP_N] = self.hidden
        p[NP_C] = self.channels
        p[NP_O] = self.outputs
        p[NP_WIDTH] = self.width
        p[NP_FIELD] = self.field()
        p[NP_ALL] = self.weights()
        return p^


# ---------------------------------------------------------------- arrays counted in words W
def _rent[W: DType, E: CdeColumn](mut col: E, count: Int) raises -> Words:
    return col.rent(count * word_singles[W]())


def _part[W: DType](words: Words, first: Int, count: Int) -> Words:
    return words.part(first * word_singles[W](), count * word_singles[W]())


def _answer[W: DType, E: CdeColumn](mut col: E, address: Int, count: Int, there: Bool) raises -> Words:
    var words = col.answer(address, count * word_singles[W](), there)
    words.wide = W == DType.uint64
    return words


struct _Lent[W: DType](Movable):
    """The call's arrays in the word W. The value owns what a conversion made: it is named again after the run that reads it."""

    var x: Given[Self.W]
    var weights: Given[Self.W]
    var given: Given[Self.W]
    var targets: Given[Self.W]

    def __init__(out self, a: F5IntPtr, q: F5IntPtr) raises:
        self.x = Given[Self.W](a, q, A_X)
        self.weights = Given[Self.W](a, q, A_ARGS)
        self.given = Given[Self.W](a, q, A_GIVEN)
        self.targets = Given[Self.W](a, q, A_TARGETS)

    def there(self) -> Bool:
        """Whether one of them lies on the device (one that is not given does not)."""
        return self.x.there or self.weights.there or self.given.there or self.targets.there


# ---------------------------------------------------------------- the first weights
def neural_first[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """neural_cde_init."""
    if asks_wide(q):
        _first[DType.uint64](col, q, result)
    else:
        _first[DType.float32](col, q, result)


def _first[W: DType, E: CdeColumn](mut col: E, q: F5IntPtr, result: Int) raises:
    var where = String("mojolearn.cde.neural_cde_init")
    var model = _Model(q, where)
    var seed = seed_of_none(SEED_NONE_MODEL, where)
    if q[unsafe_offset=I_SEED_GIVEN] != 0:
        if q[unsafe_offset=I_SEED] < 0:
            raise Error("ValueError: " + where + ": random_state must be None or a non-negative int")
        seed = UInt64(q[unsafe_offset=I_SEED])
    var p = model.ints()
    p[NP_SEED] = Int(bitcast[DType.int32](UInt32(seed & 0xFFFFFFFF)))
    p[NP_SEED + 1] = Int(bitcast[DType.int32](UInt32((seed >> 32) & 0xFFFFFFFF)))
    var inputs: List[Int] = [model.hidden, model.width, model.channels, model.hidden]
    var reach = List[Scalar[W]]()
    for k in range(4):  # small-loop(the layers)
        reach.append(oq(onum[W, 1.0](), osqrt(oint[W](inputs[k]))))
    # a session on a device keeps the weights where they are drawn (the schema's device_answers)
    var there = False
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        there = q[unsafe_offset=I_ANSWERS_THERE] != 0
    var answers = Answers(there)
    var count = model.weights()
    var at = answers.place[W]("weights", List[Int](length=1, fill=count))
    _ = answers.numbers("losses", stepper_dtype[W](), List[Int](length=1, fill=0))  # (what a model holds before its first step)
    var args = CdeArgs()
    args.d = col.put_words(reach)
    args.p = col.put_ints(p)
    args.h = _answer[W](col, at, count, there)
    col.word_cells[FirstWeightCell[W]](count, 0, 0, args, 100 * count)
    col.land(args.h, at, there)
    col.finish()
    answers.mint(result)


# ---------------------------------------------------------------- the model over a set of paths
def _solver[W: DType, //](path: PathShape, grid: KnotGrid[W], by: Stepping, n: Int, k: Int, plan: List[Float32], numbers: ProgramLiterals,
                          where: String) raises -> CdeSolving[W]:
    """A solve from the paths' first knot to their last, a path and a start a trajectory and one set of args."""
    var times: List[Float64] = [grid.times[0], grid.times[path.knots - 1]]
    var notices = List[String]()  # (of an rtol: the steps are fixed ones, which read none)
    var solver = solver_of(n, k, path, grid, times, by, plan, numbers, AskedSteps(), notices, where)
    solver.p[CP_X_EACH] = 1
    solver.p[CP_Z_EACH] = 1
    return solver^


struct _Bench[W: DType](Movable):
    """The model over a set of paths, laid out: the solve's words, and the arrays of a batch of `batch` trajectories."""

    var model: _Model
    var path: PathShape
    var grid: KnotGrid[Self.W]
    var by: Stepping
    var solver: CdeSolving[Self.W]
    var series: Int
    var batch: Int
    var w: CdeArrays
    var weights: Words
    var paths: Words
    var outs: Words   # the answers, then the gradient in them

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, lent: _Lent[Self.W], where: String) raises:
        self.model = _Model(q, where)
        if a[unsafe_offset=A_X] == 0 or a[unsafe_offset=A_ARGS] == 0:
            raise Error("TypeError: " + where + ": coeffs and weights are required")
        var shape = opt_shape(q, A_X)
        self.path = PathShape(shape, q[unsafe_offset=I_LINEAR] != 0, "coeffs", where)
        if len(shape) != 3 or shape[0] < 1 or self.path.channels != self.model.channels:
            raise Error("ValueError: " + where + ": coeffs must be a set of paths in " + String(self.model.channels) + " channels, (series, rows, .), got shape "
                        + f5_shape_text(shape))
        self.series = shape[0]
        self.batch = self.series
        var given = opt_shape(q, A_ARGS)
        if len(given) != 1 or given[0] != self.model.weights():
            raise Error("ValueError: " + where + ": weights must hold the model's " + String(self.model.weights()) + " numbers, as neural_cde_init answers "
                        + "them, got shape " + f5_shape_text(given))
        self.grid = KnotGrid[Self.W](a, q, self.path.knots, where)
        self.by = Stepping(q, f, where)
        if self.by.method < METHOD_EULER:
            raise Error("ValueError: " + where + ": the model steps by 'euler', 'midpoint' or 'rk4'")
        var plan = field_plan(self.model.hidden, self.model.channels, self.model.width)
        self.solver = _solver(self.path, self.grid, self.by, self.model.hidden, self.model.field(), plan, ProgramLiterals(), where)
        self.w = CdeArrays()
        self.weights = Words()
        self.paths = Words()
        self.outs = Words()
        if not lent.x.finite() or not lent.weights.finite():
            raise Error("ValueError: " + where + ": coeffs and weights must be finite")

    def rows(self) -> Int:
        """The words of all the paths."""
        return self.series * self.path.words

    def begin[E: CdeColumn](mut self, mut col: E, batch: Int, pulls: Bool, with_x: Bool, where: String) raises:
        """The arrays of a batch; `pulls`: and what its gradient needs."""
        self.batch = batch
        var n = self.model.hidden
        if pulls:
            self.solver.p[CP_KEEP] = self.solver.steps
            solver_pulls(self.solver, with_x, where)
        self.solver.begin(col, batch)
        self.w.args = _part[Self.W](self.weights, 0, self.model.field())
        self.w.z0 = _rent[Self.W](col, batch * n)
        self.w.zs = _rent[Self.W](col, 2 * batch * n)
        if pulls:
            self.w.given = _rent[Self.W](col, 2 * batch * n)
            self.w.z0_bar = _rent[Self.W](col, batch * n)
            self.w.args_bar = _rent[Self.W](col, batch * self.model.field())

    def forward[E: CdeColumn](mut self, mut col: E, first: Int, count: Int, spec: Words) raises:
        """Trajectories first .. of the batch from their paths to their answers."""
        var n = self.model.hidden
        var o = self.model.outputs
        var args = CdeArgs()
        args.a = self.weights
        args.b = self.w.zs
        args.c = self.w.x
        args.h = self.w.z0
        args.p = spec
        col.word_cells[StartCell[Self.W]](count * n, first * n, 0, args, 4 * count * n * self.model.channels)
        _ = cde_forward(col, self.solver, self.w, first, count)
        args.h = self.outs
        col.word_cells[AnswerCell[Self.W]](count * o, first * o, 0, args, 4 * count * n * o)


# ---------------------------------------------------------------- the calls
def neural_model[E: CdeColumn](mut col: E, operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """neural_cde_fit (13), neural_cde_predict (14), neural_cde_predict_vjp (15), neural_cde_fit_vjp (17)."""
    if asks_wide(q):
        _model[DType.uint64](col, operation, a, q, f, result)
    else:
        _model[DType.float32](col, operation, a, q, f, result)


def _model[W: DType, E: CdeColumn](mut col: E, operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var lent = _Lent[W](a, q)
    try:
        if operation == 13:
            _fit[False](col, a, q, f, lent, result)
        elif operation == 17:
            _fit[True](col, a, q, f, lent, result)
        else:
            _answers(col, a, q, f, lent, operation == 15, result)
    except problem:
        col.finish()  # (a launch that is under way reads the converted arrays)
        _ = lent^
        raise problem^
    _ = lent^  # (what the launches read: a converted array is theirs to hold)


def _answers[W: DType, //, E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, lent: _Lent[W], back: Bool, result: Int) raises:
    """neural_cde_predict; `back`: the gradient in the weights and the paths from that in the answers."""
    var where = String("mojolearn.cde.neural_cde_predict_vjp") if back else String("mojolearn.cde.neural_cde_predict")
    var bench = _Bench[W](a, q, f, lent, where)
    var shape: List[Int] = [bench.series, bench.model.outputs]
    var there = lent.there()
    bench.weights = lent.weights.lent(col)
    bench.paths = lent.x.lent(col)
    bench.w.x = bench.paths
    var p = bench.model.ints()
    p[NP_ROW] = bench.path.words
    if not back:
        var answers = Answers(there)
        var at = answers.place[W]("outputs", shape)
        bench.outs = _answer[W](col, at, f5_count(shape), there)
        bench.begin(col, bench.series, False, False, where)
        var spec = col.put_ints(p)
        var first = 0
        while first < bench.series:  # driver-loop: over the ranges of a call (one unless it is huge)
            var count = min(bench.solver.most, bench.series - first)
            bench.forward(col, first, count, spec)
            first += count
        bench.solver.end()
        col.land(bench.outs, at, there)
        col.finish()
        answers.mint(result)
        return
    var given = opt_shape(q, A_GIVEN)
    if a[unsafe_offset=A_GIVEN] == 0 or not same_shape(given, shape):
        raise Error("ValueError: " + where + ": grad_outputs has the shape of neural_cde_predict's answer, " + f5_shape_text(shape) + ", got "
                    + f5_shape_text(given))
    var with_x = q[unsafe_offset=I_WITH_X] != 0
    var all = bench.model.weights()
    var answers = Answers(there)
    var weights_at = answers.place[W]("grad_weights", List[Int](length=1, fill=all))
    var grad = _answer[W](col, weights_at, all, there)
    var paths_at = 0
    if with_x:
        paths_at = answers.place[W]("grad_coeffs", opt_shape(q, A_X))
        bench.w.x_bar = _answer[W](col, paths_at, bench.rows(), there)
        p[NP_X_BAR] = 1
    bench.outs = _rent[W](col, f5_count(shape))
    bench.begin(col, bench.series, True, with_x, where)
    var spec = col.put_ints(p)
    var rows = _rent[W](col, bench.series * all)
    var sent = CdeArgs()
    sent.a = bench.weights
    sent.b = bench.w.zs
    sent.c = lent.given.lent(col)
    sent.f = bench.w.given
    sent.h = rows
    sent.p = spec
    var first = 0
    while first < bench.series:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(bench.solver.most, bench.series - first)
        bench.forward(col, first, count, spec)
        col.word_cells[GivenCell[W]](count, first, 0, sent, 4 * count * bench.model.hidden * bench.model.outputs)
        cde_backward(col, bench.solver, bench.w, first, count)
        _starts_back(col, bench, rows, first, count, spec)
        first += count
    bench.solver.end()
    fold_rows[E, W](col, rows, bench.series, all, grad, _rent[W](col, fold_room(bench.series, all)))
    col.land(grad, weights_at, there)
    if with_x:
        col.land(bench.w.x_bar, paths_at, there)
    col.finish()
    answers.mint(result)


def _starts_back[W: DType, //, E: CdeColumn](mut col: E, bench: _Bench[W], rows: Words, first: Int, count: Int, spec: Words) raises:
    """The weights' gradient of each trajectory of a range, its last parts."""
    var args = CdeArgs()
    args.a = bench.weights
    args.b = bench.w.z0_bar
    args.c = bench.w.x
    args.f = bench.w.x_bar
    args.g = bench.w.args_bar
    args.h = rows
    args.p = spec
    col.word_cells[StartBackCell[W]](count, first, 0, args, 2 * count * bench.model.weights())


struct _Pair[W: DType](Movable):
    """A fit's way back (cde/neural_pair.mojo): the pair's solver, the arrays of a batch of it, and the gradients as they gather."""

    var solver: CdeSolving[Self.W]
    var w: CdeArrays
    var weights: Words     # the gradient in the weights, m and v before the step that comes next
    var moments: Words
    var in_paths: Words    # none: not asked for
    var in_targets: Words
    var y_bar: Words
    var through: Words     # u, the gradient in the step's gradient
    var scratch: Words

    def __init__[E: CdeColumn](out self, mut col: E, bench: _Bench[Self.W], batch: Int, with_x: Bool, where: String) raises:
        var n = bench.model.hidden
        var field = bench.model.field()
        var numbers = ProgramLiterals()
        var plan = pair_plan(n, bench.model.channels, bench.model.width, numbers)
        self.solver = _solver(bench.path, bench.grid, bench.by, 2 * n, 2 * field, plan, numbers, where)
        self.solver.p[CP_KEEP] = self.solver.steps
        solver_pulls(self.solver, with_x, where)
        self.solver.begin(col, batch)
        # (a nested field self.w.<name> cannot be replaced in place: the arrays are made as a local and moved in whole)
        var w = CdeArrays()
        w.args = _rent[Self.W](col, 2 * field)
        w.z0 = _rent[Self.W](col, batch * 2 * n)
        w.zs = _rent[Self.W](col, 2 * batch * 2 * n)
        w.given = _rent[Self.W](col, 2 * batch * 2 * n)
        w.z0_bar = _rent[Self.W](col, batch * 2 * n)
        w.args_bar = _rent[Self.W](col, batch * 2 * field)
        if with_x:
            w.x_bar = _rent[Self.W](col, batch * bench.path.words)
        self.w = w^
        self.weights = Words()
        self.moments = Words()
        self.in_paths = Words()
        self.in_targets = Words()
        self.y_bar = Words()
        self.through = _rent[Self.W](col, bench.model.weights())
        self.scratch = _rent[Self.W](col, self.solver.most * 2 * bench.model.outputs)

    def step_back[E: CdeColumn](mut self, mut col: E, bench: _Bench[Self.W], past: Words, numbers: Words, t: Int, at: Int, own: Int, y: Words,
                                spec: Words, rows: Words, grad: Words, room: Words) raises:
        """Step t backward: `past` its w, its gradient and its m' and v'; its batch the `own` series from `at` on, whose targets are y."""
        var n = bench.model.hidden
        var o = bench.model.outputs
        var field = bench.model.field()
        var all = bench.model.weights()
        var held = _part[Self.W](past, 0, all)
        var step = CdeArgs()
        step.a = self.weights
        step.b = _part[Self.W](past, all, all)
        step.c = _part[Self.W](self.moments, 0, all)
        step.d = numbers
        step.e = _part[Self.W](self.moments, all, all)
        step.f = _part[Self.W](past, 2 * all, all)
        step.g = _part[Self.W](past, 3 * all, all)
        step.h = self.through
        col.word_cells[AdamBackCell[Self.W]](all, 0, t, step, 60 * all)
        var both = CdeArgs()
        both.a = held
        both.b = self.through
        both.h = self.w.args
        col.word_cells[PairArgsCell[Self.W]](2 * field, 0, field, both, 2 * field)
        self.w.x = _part[Self.W](bench.paths, at * bench.path.words, own * bench.path.words)
        var starts = CdeArgs()
        starts.a = held
        starts.b = self.through
        starts.c = self.w.x
        starts.h = self.w.z0
        starts.p = spec
        var sent = CdeArgs()
        sent.a = held
        sent.b = self.w.zs
        sent.c = self.through
        sent.d = y
        sent.e = self.y_bar
        sent.f = self.w.given
        sent.g = self.scratch
        sent.h = rows
        sent.p = spec
        var ends = CdeArgs()
        ends.a = held
        ends.b = self.w.z0_bar
        ends.c = self.w.x
        ends.d = self.through
        ends.f = self.w.x_bar
        ends.g = self.w.args_bar
        ends.h = rows
        ends.p = spec
        var first = 0
        while first < own:  # driver-loop: over the ranges of a batch (one unless it is huge)
            var count = min(self.solver.most, own - first)
            col.word_cells[PairStartCell[Self.W]](count * 2 * n, first * 2 * n, 0, starts, 8 * count * n * bench.model.channels)
            _ = cde_forward(col, self.solver, self.w, first, count)
            col.word_cells[PairLossCell[Self.W]](count, first, 0, sent, 60 * count * (n + 1) * o)
            cde_backward(col, self.solver, self.w, first, count)
            col.word_cells[PairStartBackCell[Self.W]](count, first, 0, ends, 4 * count * all)
            first += count
        fold_rows[E, Self.W](col, rows, own, all, grad, room)
        _added[Self.W](col, grad, self.weights, all)
        if self.in_paths.count > 0:
            var words = own * bench.path.words
            _added[Self.W](col, self.w.x_bar, _part[Self.W](self.in_paths, at * bench.path.words, words), words)
        if self.in_targets.count > 0:
            _added[Self.W](col, self.y_bar, _part[Self.W](self.in_targets, at * o, own * o), own * o)


def _added[W: DType, E: CdeColumn](mut col: E, src: Words, dst: Words, count: Int) raises:
    """`count` words W of src added to dst's."""
    var args = CdeArgs()
    args.a = src
    args.h = dst
    col.word_cells[AddCell[W]](count, 0, 0, args, count)


def _cleared[W: DType, E: CdeColumn](mut col: E, words: Words, count: Int) raises:
    """`count` words W of 0."""
    var clear = CdeArgs()
    clear.h = words
    col.word_cells[ZeroCell[W]](count, 0, 0, clear, count)


def _fit[W: DType, //, BACK: Bool, E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, lent: _Lent[W], result: Int) raises:
    """neural_cde_fit; BACK: neural_cde_fit_vjp, the same fit with what each step of AdamW read and left kept (4 numbers a weight: w, the
    gradient, and m and v after it), then its steps backward (cde/neural_pair.mojo)."""
    var where = String("mojolearn.cde.neural_cde_fit_vjp") if BACK else String("mojolearn.cde.neural_cde_fit")
    var bench = _Bench[W](a, q, f, lent, where)
    var classes = q[unsafe_offset=I_LOSS] == LOSS_CROSS_ENTROPY
    var o = bench.model.outputs
    var n = bench.model.hidden
    var wanted: List[Int] = [bench.series]
    if not classes:
        wanted.append(o)
    var given = opt_shape(q, A_TARGETS)
    if a[unsafe_offset=A_TARGETS] == 0 or not (same_shape(given, wanted) or (not classes and o == 1 and same_shape(given, [bench.series]))):
        raise Error("ValueError: " + where + ": y must hold " + ("a class, 0 .. output_channels - 1, for each series, " if classes
                    else "the outputs wanted of each series, ") + f5_shape_text(wanted) + ", got shape " + f5_shape_text(given))
    if classes and o < 2:
        raise Error("ValueError: " + where + ": loss='cross_entropy' needs an output for each class: output_channels must be at least 2")
    if not lent.targets.finite():
        raise Error("ValueError: " + where + ": y must be finite")
    var epochs = q[unsafe_offset=I_EPOCHS]
    var batch = bench.series
    if epochs < 1:
        raise Error("ValueError: " + where + ": epochs must be at least 1, got " + String(epochs))
    if q[unsafe_offset=I_BATCH_GIVEN] != 0:
        if q[unsafe_offset=I_BATCH] < 1:
            raise Error("ValueError: " + where + ": batch_size must be None or at least 1, got " + String(q[unsafe_offset=I_BATCH]))
        batch = min(q[unsafe_offset=I_BATCH], bench.series)
    var zero = Scalar[W](0)
    var rate = oword[W](f[unsafe_offset=F_RATE])
    var decay = oword[W](f[unsafe_offset=F_DECAY])
    if not ugt(rate, zero) or not ult(rate, upos_inf[W]()) or not uge(decay, zero) or not ult(decay, upos_inf[W]()):
        raise Error("ValueError: " + where + ": learning_rate must be positive, weight_decay not negative, both finite")
    var batches = (bench.series + batch - 1) // batch
    if epochs > 2147483647 // batches:
        raise Error("ValueError: " + where + ": epochs makes more than 2147483647 steps")
    var steps = epochs * batches
    var there = lent.there()
    var all = bench.model.weights()
    var with_x = BACK and q[unsafe_offset=I_WITH_X] != 0
    var with_y = BACK and not classes
    comptime if BACK:
        var sent_back = opt_shape(q, A_GIVEN)
        if a[unsafe_offset=A_GIVEN] == 0 or len(sent_back) != 1 or sent_back[0] != all:
            raise Error("ValueError: " + where + ": grad_weights has the shape of neural_cde_fit's weights, (" + String(all) + ",), got "
                        + f5_shape_text(sent_back))
    var answers = Answers(there)
    var weights_at = answers.place[W](String("grad_weights") if BACK else String("weights"),List[Int](length=1, fill=all))
    var paths_at = answers.place[W]("grad_coeffs", opt_shape(q, A_X)) if with_x else 0
    var targets_at = answers.place[W]("grad_y", given) if with_y else 0
    var seen = List[Scalar[W]](length=steps if BACK else 0, fill=zero)  # (the losses of a fit that answers none)
    var losses_at = Int(seen.unsafe_ptr()) if BACK else answers.numbers("losses", stepper_dtype[W](), List[Int](length=1, fill=steps))
    # the weights are the answer's own from the start: the caller's are only read
    var landing = _answer[W](col, weights_at, all, there)
    bench.weights = _rent[W](col, all) if BACK else landing
    copy_words[E, W](col, lent.weights.lent(col), bench.weights)
    bench.paths = lent.x.lent(col)
    var y = lent.targets.lent(col)
    bench.outs = _rent[W](col, batch * o)
    bench.begin(col, batch, True, False, where)
    var p = bench.model.ints()
    p[NP_ROW] = bench.path.words
    p[NP_LOSS] = q[unsafe_offset=I_LOSS]
    p[NP_BATCH] = batch
    var spec = col.put_ints(p)
    p[NP_BATCH] = bench.series - (batches - 1) * batch
    var last_spec = col.put_ints(p)
    # what every step of AdamW reads
    var beta1 = onum[W, 0.9]()
    var beta2 = onum[W, 0.999]()
    var numbers = List[Scalar[W]](length=NA_LEN, fill=zero)
    var fixed = adamw_fixed(rate, decay, beta1, beta2)  # (1 - rate decay, 1 - beta1, 1 - beta2: AdamW's own)
    numbers[NA_DECAY] = decay
    numbers[NA_DECAY_MUL] = fixed[0]
    numbers[NA_BETA1] = beta1
    numbers[NA_C1] = fixed[1]
    numbers[NA_BETA2] = beta2
    numbers[NA_C2] = fixed[2]
    numbers[NA_EPS] = onum[W, 1e-8]()
    for t in range(steps):  # admission: the two corrections of each step
        var s = adamw_of_step(rate, beta1, beta2, t + 1)
        numbers.append(s[0])
        numbers.append(s[1])
    var rows = _rent[W](col, batch * all)
    var grad = _rent[W](col, all)
    var past = _rent[W](col, 4 * all * steps) if BACK else Words()
    var each = _rent[W](col, batch)
    var losses = _answer[W](col, losses_at, steps, False)
    var room = _rent[W](col, fold_room(batch, all))
    var moments = _rent[W](col, 2 * all)
    _cleared[W](col, moments, 2 * all)
    var step = CdeArgs()
    step.a = bench.weights
    step.b = grad
    step.c = _part[W](moments, 0, all)
    step.d = col.put_words(numbers)
    step.e = _part[W](moments, all, all)
    var sent = CdeArgs()
    sent.a = bench.weights
    sent.b = bench.w.zs
    sent.c = bench.outs
    sent.e = each
    sent.f = bench.w.given
    sent.h = rows
    for t in range(steps):  # driver-loop: over the steps of the fit
        var b = t % batches
        var own = batch if b < batches - 1 else bench.series - b * batch
        var now = spec if b < batches - 1 else last_spec
        bench.w.x = _part[W](bench.paths, b * batch * bench.path.words, own * bench.path.words)
        var wide = 1 if classes else o
        sent.d = _part[W](y, b * batch * wide, own * wide)
        sent.p = now
        comptime if BACK:
            copy_words[E, W](col, bench.weights, _part[W](past, 4 * t * all, all))
            step.b = _part[W](past, (4 * t + 1) * all, all)
        var first = 0
        while first < own:  # driver-loop: over the ranges of a batch (one unless it is huge)
            var count = min(bench.solver.most, own - first)
            bench.forward(col, first, count, now)
            col.word_cells[LossCell[W]](count, first, 0, sent, 40 * count * (n + 1) * o)
            cde_backward(col, bench.solver, bench.w, first, count)
            _starts_back(col, bench, rows, first, count, now)
            first += count
        fold_rows[E, W](col, rows, own, all, step.b, room)
        fold_rows[E, W](col, each, own, 1, _part[W](losses, t, 1), room)
        col.word_cells[AdamCell[W]](all, 0, t, step, 40 * all)
        comptime if BACK:
            copy_words[E, W](col, moments, _part[W](past, (4 * t + 2) * all, 2 * all))
    bench.solver.end()
    comptime if BACK:
        var pair = _Pair[W](col, bench, batch, with_x, where)
        pair.weights = landing
        copy_words[E, W](col, lent.given.lent(col), landing)
        _cleared[W](col, moments, 2 * all)
        pair.moments = moments
        if with_x:
            pair.in_paths = _answer[W](col, paths_at, bench.rows(), there)
            _cleared[W](col, pair.in_paths, bench.rows())
        if with_y:
            pair.in_targets = _answer[W](col, targets_at, bench.series * o, there)
            _cleared[W](col, pair.in_targets, bench.series * o)
            pair.y_bar = _rent[W](col, batch * o)
        p[NP_X_BAR] = 1 if with_x else 0
        last_spec = col.put_ints(p)
        p[NP_BATCH] = batch
        spec = col.put_ints(p)
        for turn in range(steps):  # driver-loop: over the steps of the fit, the last first
            var t = steps - 1 - turn
            var b = t % batches
            var own = batch if b < batches - 1 else bench.series - b * batch
            var wide = 1 if classes else o
            pair.step_back(col, bench, _part[W](past, 4 * t * all, 4 * all), step.d, t, b * batch, own, _part[W](y, b * batch * wide, own * wide),
                           spec if b < batches - 1 else last_spec, rows, grad, room)
        pair.solver.end()
        col.land(landing, weights_at, there)
        if with_x:
            col.land(pair.in_paths, paths_at, there)
        if with_y:
            col.land(pair.in_targets, targets_at, there)
    else:
        col.land(landing, weights_at, there)
    col.land(losses, losses_at, False)
    col.finish()
    for t in range(steps):  # PACK: whether the fit stayed finite
        if not ult(uabs(stepper_words[W](losses_at)[unsafe_offset=t]), upos_inf[W]()):
            var why = String("the learning rate is too large")
            if classes:
                why = "a target is no class in 0 .. " + String(o - 1) + ", or " + why
            raise Error("ValueError: " + where + ": the loss is not finite at step " + String(t) + ": " + why)
    _ = len(seen)  # (its words are read above by their address)
    answers.mint(result)
