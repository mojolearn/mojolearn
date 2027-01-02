# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The ready model behind the C interface: its first weights, its fit, its answers and their gradient (cde/neural_cells.mojo has the
mathematics; the solve is cdeint's own).

THE FIT is batches in the series' order, each one step of AdamW on the batch's mean loss: the starts, the solve with its steps kept, the
answers and the loss, the solve backward, the weights' gradient summed over the batch in one order, the step. On the device nothing crosses
to the host between two steps: the steps of a solve are counted before the first launch (the method has a fixed step), every number a step
of AdamW needs is sent up once, and the losses come home after the last.

Once a call each; no state."""
from std.memory import bitcast
from autograd.program_literals import ProgramLiterals
from cde.column import CdeArgs, CdeColumn, Words
from cde.neural_cells import (
    AdamCell, AnswerCell, FirstWeightCell, GivenCell, LOSS_CROSS_ENTROPY, LossCell, NA_BETA1, NA_BETA2, NA_C1, NA_C2, NA_DECAY, NA_DECAY_MUL,
    NA_EPS, NA_LEN, NP_ALL, NP_BATCH, NP_C, NP_FIELD, NP_LEN, NP_LOSS, NP_N, NP_O, NP_ROW, NP_SEED, NP_WIDTH, NP_X_BAR, StartBackCell, StartCell,
    ZeroCell, all_weights, field_plan, field_weights,
)
from cde.neural_pair import AdamBackCell, AddCell, PairArgsCell, PairLossCell, PairStartBackCell, PairStartCell, pair_plan
from cde.request import (
    A_ARGS, A_GIVEN, A_TARGETS, A_X, Answers, F_DECAY, F_RATE, Grid, I_ANSWERS_THERE, I_BATCH, I_BATCH_GIVEN, I_CHANNELS, I_EPOCHS, I_HIDDEN, I_LINEAR,
    I_LOSS, I_OUTPUTS, I_SEED, I_SEED_GIVEN, I_WIDTH, I_WITH_X, PathShape, all_finite, given_there, same_shape,
)
from cde.row_sums import fold_room, fold_rows
from cde.run import CdeArrays, CdeSolver, cde_backward, cde_forward, copy_words
from cde.solve_entry import METHOD_EULER, Stepping, solver_of, solver_pulls
from cde.words import CP_KEEP, CP_X_EACH, CP_Z_EACH
from checks.numerics import _nd_inf, identical_sqrt
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text, f5_singles
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seed_none import SEED_NONE_MODEL, seed_of_none
from optimize.asked_stepper import AskedSteps
from optimize.fn_shared import opt_shape
from pkpd.bodies import pk_q
from sequence.opt_torch_body import amsgrad_element_scalars, torch_adam_scalars

comptime _BETA1 = Float32(0.9)
comptime _BETA2 = Float32(0.999)
comptime _EPS = Float32(1e-8)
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


def neural_first[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """neural_cde_init."""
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
    var reach = List[Float32]()
    for k in range(4):  # small-loop(the layers)
        reach.append(pk_q(Float32(1), identical_sqrt(Float32(inputs[k]))))
    # a session on a device keeps the weights where they are drawn (the schema's device_answers)
    var there = False
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        there = q[unsafe_offset=I_ANSWERS_THERE] != 0
    var answers = Answers(there)
    var count = model.weights()
    var at = answers.place("weights", List[Int](length=1, fill=count))
    _ = answers.numbers("losses", MEMBER_F32, List[Int](length=1, fill=0))  # (what a model holds before its first step)
    var args = CdeArgs()
    args.d = col.put(reach)
    args.p = col.put_ints(p)
    args.h = col.answer(at, count, there)
    col.cells[FirstWeightCell](count, 0, 0, args, 100 * count)
    col.land(args.h, at, there)
    col.finish()
    answers.mint(result)


def _solver(path: PathShape, grid: Grid, by: Stepping, n: Int, k: Int, plan: List[Float32], where: String) raises -> CdeSolver:
    """A solve from the paths' first knot to their last, a path and a start a trajectory and one set of args."""
    var times: List[Float64] = [grid.times[0], grid.times[path.knots - 1]]
    var notices = List[String]()  # (of an rtol: the steps are fixed ones, which read none)
    var solver = solver_of(n, k, path, grid, times, by, plan, ProgramLiterals(), AskedSteps(), notices, where)
    solver.p[CP_X_EACH] = 1
    solver.p[CP_Z_EACH] = 1
    return solver^


struct _Bench(Movable):
    """The model over a set of paths, laid out: the solve's words, and the arrays of a batch of `batch` trajectories."""

    var model: _Model
    var path: PathShape
    var grid: Grid
    var by: Stepping
    var solver: CdeSolver
    var series: Int
    var batch: Int
    var w: CdeArrays
    var weights: Words
    var paths: Words
    var outs: Words   # the answers, then the gradient in them

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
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
        self.grid = Grid(a, q, self.path.knots, where)
        self.by = Stepping(q, f, where)
        if self.by.method < METHOD_EULER:
            raise Error("ValueError: " + where + ": the model steps by 'euler', 'midpoint' or 'rk4'")
        var plan = field_plan(self.model.hidden, self.model.channels, self.model.width)
        self.solver = _solver(self.path, self.grid, self.by, self.model.hidden, self.model.field(), plan, where)
        self.w = CdeArrays()
        self.weights = Words()
        self.paths = Words()
        self.outs = Words()
        for k in range(2):  # small-loop(the paths, the weights)
            var j = A_X if k == 0 else A_ARGS
            if not all_finite(a[unsafe_offset=j], f5_count(opt_shape(q, j)), given_there(a, q, j)):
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
        self.w.args = self.weights.part(0, self.model.field())
        self.w.z0 = col.rent(batch * n)
        self.w.zs = col.rent(2 * batch * n)
        if pulls:
            self.w.given = col.rent(2 * batch * n)
            self.w.z0_bar = col.rent(batch * n)
            self.w.args_bar = col.rent(batch * self.model.field())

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
        col.cells[StartCell](count * n, first * n, 0, args, 4 * count * n * self.model.channels)
        _ = cde_forward(col, self.solver, self.w, first, count)
        args.h = self.outs
        col.cells[AnswerCell](count * o, first * o, 0, args, 4 * count * n * o)


def neural_answers[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, back: Bool, result: Int) raises:
    """neural_cde_predict; `back`: the gradient in the weights and the paths from that in the answers."""
    var where = String("mojolearn.cde.neural_cde_predict_vjp") if back else String("mojolearn.cde.neural_cde_predict")
    var bench = _Bench(a, q, f, where)
    var shape: List[Int] = [bench.series, bench.model.outputs]
    var there = given_there(a, q, A_X) or given_there(a, q, A_ARGS)
    bench.weights = col.lend(a[unsafe_offset=A_ARGS], bench.model.weights(), given_there(a, q, A_ARGS))
    bench.paths = col.lend(a[unsafe_offset=A_X], bench.rows(), given_there(a, q, A_X))
    bench.w.x = bench.paths
    var p = bench.model.ints()
    p[NP_ROW] = bench.path.words
    if not back:
        var answers = Answers(there)
        var at = answers.place("outputs", shape)
        bench.outs = col.answer(at, f5_count(shape), there)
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
    there = there or given_there(a, q, A_GIVEN)
    var with_x = q[unsafe_offset=I_WITH_X] != 0
    var all = bench.model.weights()
    var answers = Answers(there)
    var weights_at = answers.place("grad_weights", List[Int](length=1, fill=all))
    var grad = col.answer(weights_at, all, there)
    var paths_at = 0
    if with_x:
        paths_at = answers.place("grad_coeffs", opt_shape(q, A_X))
        bench.w.x_bar = col.answer(paths_at, bench.rows(), there)
        p[NP_X_BAR] = 1
    bench.outs = col.rent(f5_count(shape))
    bench.begin(col, bench.series, True, with_x, where)
    var spec = col.put_ints(p)
    var rows = col.rent(bench.series * all)
    var sent = CdeArgs()
    sent.a = bench.weights
    sent.b = bench.w.zs
    sent.c = col.lend(a[unsafe_offset=A_GIVEN], f5_count(shape), given_there(a, q, A_GIVEN))
    sent.f = bench.w.given
    sent.h = rows
    sent.p = spec
    var first = 0
    while first < bench.series:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(bench.solver.most, bench.series - first)
        bench.forward(col, first, count, spec)
        col.cells[GivenCell](count, first, 0, sent, 4 * count * bench.model.hidden * bench.model.outputs)
        cde_backward(col, bench.solver, bench.w, first, count)
        _starts_back(col, bench, rows, first, count, spec)
        first += count
    bench.solver.end()
    fold_rows(col, rows, bench.series, all, grad, col.rent(fold_room(bench.series, all)))
    col.land(grad, weights_at, there)
    if with_x:
        col.land(bench.w.x_bar, paths_at, there)
    col.finish()
    answers.mint(result)


def _starts_back[E: CdeColumn](mut col: E, bench: _Bench, rows: Words, first: Int, count: Int, spec: Words) raises:
    """The weights' gradient of each trajectory of a range, its last parts."""
    var args = CdeArgs()
    args.a = bench.weights
    args.b = bench.w.z0_bar
    args.c = bench.w.x
    args.f = bench.w.x_bar
    args.g = bench.w.args_bar
    args.h = rows
    args.p = spec
    col.cells[StartBackCell](count, first, 0, args, 2 * count * bench.model.weights())


struct _Pair(Movable):
    """A fit's way back (cde/neural_pair.mojo): the pair's solver, the arrays of a batch of it, and the gradients as they gather."""

    var solver: CdeSolver
    var w: CdeArrays
    var weights: Words     # the gradient in the weights, m and v before the step that comes next
    var moments: Words
    var in_paths: Words    # none: not asked for
    var in_targets: Words
    var y_bar: Words
    var through: Words     # u, the gradient in the step's gradient
    var scratch: Words

    def __init__[E: CdeColumn](out self, mut col: E, bench: _Bench, batch: Int, with_x: Bool, where: String) raises:
        var n = bench.model.hidden
        var field = bench.model.field()
        var plan = pair_plan(n, bench.model.channels, bench.model.width)
        self.solver = _solver(bench.path, bench.grid, bench.by, 2 * n, 2 * field, plan, where)
        self.solver.p[CP_KEEP] = self.solver.steps
        solver_pulls(self.solver, with_x, where)
        self.solver.begin(col, batch)
        # (a nested field self.w.<name> cannot be replaced in place: the arrays are made as a local and moved in whole)
        var w = CdeArrays()
        w.args = col.rent(2 * field)
        w.z0 = col.rent(batch * 2 * n)
        w.zs = col.rent(2 * batch * 2 * n)
        w.given = col.rent(2 * batch * 2 * n)
        w.z0_bar = col.rent(batch * 2 * n)
        w.args_bar = col.rent(batch * 2 * field)
        if with_x:
            w.x_bar = col.rent(batch * bench.path.words)
        self.w = w^
        self.weights = Words()
        self.moments = Words()
        self.in_paths = Words()
        self.in_targets = Words()
        self.y_bar = Words()
        self.through = col.rent(bench.model.weights())
        self.scratch = col.rent(self.solver.most * 2 * bench.model.outputs)

    def step_back[E: CdeColumn](mut self, mut col: E, bench: _Bench, past: Words, numbers: Words, t: Int, at: Int, own: Int, y: Words, spec: Words,
                                rows: Words, grad: Words, room: Words) raises:
        """Step t backward: `past` its w, its gradient and its m' and v'; its batch the `own` series from `at` on, whose targets are y."""
        var n = bench.model.hidden
        var o = bench.model.outputs
        var field = bench.model.field()
        var all = bench.model.weights()
        var held = past.part(0, all)
        var step = CdeArgs()
        step.a = self.weights
        step.b = past.part(all, all)
        step.c = self.moments.part(0, all)
        step.d = numbers
        step.e = self.moments.part(all, all)
        step.f = past.part(2 * all, all)
        step.g = past.part(3 * all, all)
        step.h = self.through
        col.cells[AdamBackCell](all, 0, t, step, 60 * all)
        var both = CdeArgs()
        both.a = held
        both.b = self.through
        both.h = self.w.args
        col.cells[PairArgsCell](2 * field, 0, field, both, 2 * field)
        self.w.x = bench.paths.part(at * bench.path.words, own * bench.path.words)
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
            col.cells[PairStartCell](count * 2 * n, first * 2 * n, 0, starts, 8 * count * n * bench.model.channels)
            _ = cde_forward(col, self.solver, self.w, first, count)
            col.cells[PairLossCell](count, first, 0, sent, 60 * count * (n + 1) * o)
            cde_backward(col, self.solver, self.w, first, count)
            col.cells[PairStartBackCell](count, first, 0, ends, 4 * count * all)
            first += count
        fold_rows(col, rows, own, all, grad, room)
        _added(col, grad, self.weights)
        if self.in_paths.count > 0:
            _added(col, self.w.x_bar.part(0, self.w.x.count), self.in_paths.part(at * bench.path.words, self.w.x.count))
        if self.in_targets.count > 0:
            _added(col, self.y_bar.part(0, own * o), self.in_targets.part(at * o, own * o))


def _added[E: CdeColumn](mut col: E, src: Words, dst: Words) raises:
    var args = CdeArgs()
    args.a = src
    args.h = dst
    col.cells[AddCell](dst.count, 0, 0, args, dst.count)


def neural_fit[BACK: Bool, E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """neural_cde_fit; BACK: neural_cde_fit_vjp, the same fit with what each step of AdamW read and left kept (4 numbers a weight: w, the
    gradient, and m and v after it), then its steps backward (cde/neural_pair.mojo)."""
    var where = String("mojolearn.cde.neural_cde_fit_vjp") if BACK else String("mojolearn.cde.neural_cde_fit")
    var bench = _Bench(a, q, f, where)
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
    var y_there = given_there(a, q, A_TARGETS)
    if not all_finite(a[unsafe_offset=A_TARGETS], f5_count(given), y_there):
        raise Error("ValueError: " + where + ": y must be finite")
    var epochs = q[unsafe_offset=I_EPOCHS]
    var batch = bench.series
    if epochs < 1:
        raise Error("ValueError: " + where + ": epochs must be at least 1, got " + String(epochs))
    if q[unsafe_offset=I_BATCH_GIVEN] != 0:
        if q[unsafe_offset=I_BATCH] < 1:
            raise Error("ValueError: " + where + ": batch_size must be None or at least 1, got " + String(q[unsafe_offset=I_BATCH]))
        batch = min(q[unsafe_offset=I_BATCH], bench.series)
    var rate = Float32(f[unsafe_offset=F_RATE])
    var decay = Float32(f[unsafe_offset=F_DECAY])
    if not (rate > Float32(0)) or not (rate < _nd_inf()) or not (decay >= Float32(0)) or not (decay < _nd_inf()):
        raise Error("ValueError: " + where + ": learning_rate must be positive, weight_decay not negative, both finite")
    var batches = (bench.series + batch - 1) // batch
    if epochs > 2147483647 // batches:
        raise Error("ValueError: " + where + ": epochs makes more than 2147483647 steps")
    var steps = epochs * batches
    var there = given_there(a, q, A_X) or given_there(a, q, A_ARGS) or y_there
    var all = bench.model.weights()
    var with_x = BACK and q[unsafe_offset=I_WITH_X] != 0
    var with_y = BACK and not classes
    comptime if BACK:
        var sent_back = opt_shape(q, A_GIVEN)
        if a[unsafe_offset=A_GIVEN] == 0 or len(sent_back) != 1 or sent_back[0] != all:
            raise Error("ValueError: " + where + ": grad_weights has the shape of neural_cde_fit's weights, (" + String(all) + ",), got "
                        + f5_shape_text(sent_back))
        there = there or given_there(a, q, A_GIVEN)
    var answers = Answers(there)
    var weights_at = answers.place(String("grad_weights") if BACK else String("weights"),List[Int](length=1, fill=all))
    var paths_at = answers.place("grad_coeffs", opt_shape(q, A_X)) if with_x else 0
    var targets_at = answers.place("grad_y", given) if with_y else 0
    var seen = List[Float32](length=steps if BACK else 0, fill=Float32(0))  # (the losses of a fit that answers none)
    var losses_at = Int(seen.unsafe_ptr()) if BACK else answers.numbers("losses", MEMBER_F32, List[Int](length=1, fill=steps))
    # the weights are the answer's own from the start: the caller's are only read
    var landing = col.answer(weights_at, all, there)
    bench.weights = col.rent(all) if BACK else landing
    copy_words(col, col.lend(a[unsafe_offset=A_ARGS], all, given_there(a, q, A_ARGS)), bench.weights)
    bench.paths = col.lend(a[unsafe_offset=A_X], bench.rows(), given_there(a, q, A_X))
    var y = col.lend(a[unsafe_offset=A_TARGETS], f5_count(given), y_there)
    bench.outs = col.rent(batch * o)
    bench.begin(col, batch, True, False, where)
    var p = bench.model.ints()
    p[NP_ROW] = bench.path.words
    p[NP_LOSS] = q[unsafe_offset=I_LOSS]
    p[NP_BATCH] = batch
    var spec = col.put_ints(p)
    p[NP_BATCH] = bench.series - (batches - 1) * batch
    var last_spec = col.put_ints(p)
    # what every step of AdamW reads
    var numbers = List[Float32](length=NA_LEN, fill=Float32(0))
    var fixed = amsgrad_element_scalars(rate, decay, _BETA1, _BETA2)  # (1 - rate decay, 1 - beta1, 1 - beta2: AdamW's own)
    numbers[NA_DECAY] = decay
    numbers[NA_DECAY_MUL] = fixed[0]
    numbers[NA_BETA1] = _BETA1
    numbers[NA_C1] = fixed[1]
    numbers[NA_BETA2] = _BETA2
    numbers[NA_C2] = fixed[2]
    numbers[NA_EPS] = _EPS
    for t in range(steps):  # admission: the two corrections of each step
        var s = torch_adam_scalars(rate, _BETA1, _BETA2, t + 1)
        numbers.append(s[4])
        numbers.append(s[5])
    var rows = col.rent(batch * all)
    var grad = col.rent(all)
    var past = col.rent(4 * all * steps) if BACK else Words()
    var each = col.rent(batch)
    var losses = col.answer(losses_at, steps, False)
    var room = col.rent(fold_room(batch, all))
    var clear = CdeArgs()
    clear.h = col.rent(2 * all)
    col.cells[ZeroCell](2 * all, 0, 0, clear, 2 * all)
    var step = CdeArgs()
    step.a = bench.weights
    step.b = grad
    step.c = clear.h.part(0, all)
    step.d = col.put(numbers)
    step.e = clear.h.part(all, all)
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
        bench.w.x = bench.paths.part(b * batch * bench.path.words, own * bench.path.words)
        var wide = 1 if classes else o
        sent.d = y.part(b * batch * wide, own * wide)
        sent.p = now
        comptime if BACK:
            copy_words(col, bench.weights, past.part(4 * t * all, all))
            step.b = past.part((4 * t + 1) * all, all)
        var first = 0
        while first < own:  # driver-loop: over the ranges of a batch (one unless it is huge)
            var count = min(bench.solver.most, own - first)
            bench.forward(col, first, count, now)
            col.cells[LossCell](count, first, 0, sent, 40 * count * (n + 1) * o)
            cde_backward(col, bench.solver, bench.w, first, count)
            _starts_back(col, bench, rows, first, count, now)
            first += count
        fold_rows(col, rows, own, all, step.b, room)
        fold_rows(col, each, own, 1, losses.part(t, 1), room)
        col.cells[AdamCell](all, 0, t, step, 40 * all)
        comptime if BACK:
            copy_words(col, clear.h, past.part((4 * t + 2) * all, 2 * all))
    bench.solver.end()
    comptime if BACK:
        var pair = _Pair(col, bench, batch, with_x, where)
        pair.weights = landing
        copy_words(col, col.lend(a[unsafe_offset=A_GIVEN], all, given_there(a, q, A_GIVEN)), landing)
        col.cells[ZeroCell](2 * all, 0, 0, clear, 2 * all)
        pair.moments = clear.h
        if with_x:
            clear.h = col.answer(paths_at, bench.rows(), there)
            col.cells[ZeroCell](bench.rows(), 0, 0, clear, bench.rows())
            pair.in_paths = clear.h
        if with_y:
            clear.h = col.answer(targets_at, bench.series * o, there)
            col.cells[ZeroCell](bench.series * o, 0, 0, clear, bench.series * o)
            pair.in_targets = clear.h
            pair.y_bar = col.rent(batch * o)
        p[NP_X_BAR] = 1 if with_x else 0
        last_spec = col.put_ints(p)
        p[NP_BATCH] = batch
        spec = col.put_ints(p)
        for turn in range(steps):  # driver-loop: over the steps of the fit, the last first
            var t = steps - 1 - turn
            var b = t % batches
            var own = batch if b < batches - 1 else bench.series - b * batch
            var wide = 1 if classes else o
            pair.step_back(col, bench, past.part(4 * t * all, 4 * all), step.d, t, b * batch, own, y.part(b * batch * wide, own * wide),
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
        var v = f5_singles(losses_at)[unsafe_offset=t]
        if not (abs(v) < _nd_inf()):
            var why = String("the learning rate is too large")
            if classes:
                why = "a target is no class in 0 .. " + String(o - 1) + ", or " + why
            raise Error("ValueError: " + where + ": the loss is not finite at step " + String(t) + ": " + why)
    _ = len(seen)  # (its words are read above by their address)
    answers.mint(result)
