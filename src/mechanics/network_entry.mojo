# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Hamiltonian and the Lagrangian network behind the C interface: the first weights, the answers and their gradient, the fit and its gradient
(mechanics/network_cells.mojo has the mathematics).

THE FIT is batches in the states' order, each one step of AdamW (cde/neural_cells.mojo `AdamCell`) on the batch's mean square error: a launch of the
states, the sum of their rows in one order, the step. Nothing crosses to the host between two steps; the losses come home after the last.
ITS GRADIENT is the same fit with four numbers a weight kept for each step (w, its gradient, m and v after it), then the steps backward: AdamW's
element transposed (cde/neural_pair.mojo `AdamBackCell`), then the gradient of what passes through the loss's gradient (`FitBackCell`).

Once a call each; no state."""
from std.memory import bitcast
from cde.column import CdeArgs, CdeCell, CdeColumn, Words
from cde.neural_cells import AdamCell, NA_BETA1, NA_BETA2, NA_C1, NA_C2, NA_DECAY, NA_DECAY_MUL, NA_EPS, NA_LEN, ZeroCell
from cde.neural_pair import AdamBackCell, AddCell
from cde.request import Answers, all_finite, given_there, same_shape
from cde.row_sums import fold_room, fold_rows
from cde.run import copy_words
from checks.numerics import _nd_inf, identical_sqrt
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text, f5_singles
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seed_none import SEED_NONE_MODEL, seed_of_none
from mechanics.network import Network, network_plan
from mechanics.network_cells import (
    FirstWeightCell, FitBackCell, FitCell, GatherCell, NN_ALL, NN_BATCH, NN_BY_ANSWER, NN_BY_ENERGY, NN_E, NN_E_SLOTS, NN_FIRST, NN_LEN, NN_N, NN_ONE,
    NN_S, NN_SEED, NN_S_SLOTS, NN_WORDS, PredictCell, PullCell, nn_layout,
)
from mechanics.request import (
    MA_ARGS, MA_GIVEN, MA_GIVEN_ENERGY, MA_TARGETS, MA_Y, MF_DECAY, MF_MASS, MF_RATE, MI_ANSWERS_THERE, MI_BATCH, MI_BATCH_GIVEN, MI_EPOCHS, MI_SEED,
    MI_SEED_GIVEN, MI_WITH_DATA, mech_there,
)
from optimize.fn_shared import opt_shape
from optimize.program_work import program_work
from optimize.words import opt_range
from pkpd.bodies import pk_q
from sequence.opt_torch_body import amsgrad_element_scalars, torch_adam_scalars
from usermodel.lower import um_plan_header
from usermodel.words import UH_SLOTS

comptime _BETA1 = Float32(0.9)
comptime _BETA2 = Float32(0.999)
comptime _EPS = Float32(1e-8)


def _ints(net: Network) -> List[Int]:
    var p = List[Int](length=NN_LEN, fill=0)
    p[NN_N] = net.n
    p[NN_ALL] = net.weights()
    p[NN_ONE] = net.one()
    p[NN_FIRST] = net.width * (net.inputs() + 1)
    return p^


def network_first[E: CdeColumn](mut col: E, q: F5IntPtr, lagrangian: Bool, result: Int) raises:
    """hamiltonian_nn_init; `lagrangian`: lagrangian_nn_init."""
    var where = String("mojolearn.mechanics.lagrangian_nn_init") if lagrangian else String("mojolearn.mechanics.hamiltonian_nn_init")
    var net = Network(q, Float32(0), where)  # (its sizes alone are read here)
    var seed = seed_of_none(SEED_NONE_MODEL, where)
    if q[unsafe_offset=MI_SEED_GIVEN] != 0:
        if q[unsafe_offset=MI_SEED] < 0:
            raise Error("ValueError: " + where + ": random_state must be None or a non-negative int")
        seed = UInt64(q[unsafe_offset=MI_SEED])
    var p = _ints(net)
    p[NN_SEED] = Int(bitcast[DType.int32](UInt32(seed & 0xFFFFFFFF)))
    p[NN_SEED + 1] = Int(bitcast[DType.int32](UInt32((seed >> 32) & 0xFFFFFFFF)))
    var reach = List[Float32]()
    reach.append(pk_q(Float32(1), identical_sqrt(Float32(net.inputs()))))
    reach.append(pk_q(Float32(1), identical_sqrt(Float32(net.width))))
    # a session on a device keeps the weights where they are drawn (the schema's device_answers)
    var there = False
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        there = q[unsafe_offset=MI_ANSWERS_THERE] != 0
    var answers = Answers(there)
    var count = net.weights()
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


struct _Bench(Movable):
    """A network over a set of states, laid out: the plans its cells read, the workspaces of a launch."""

    var net: Network
    var rows: Int
    var out_wide: Int      # the numbers of one answer
    var p: List[Int]
    var c: List[Float32]
    var work: Int          # one state's scalar operations, a sweep of each plan
    var most: Int          # the states of one launch
    var args: CdeArgs      # the weights, the states, the plans, the workspaces, the pivots
    var weights: Words
    var states: Words

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, lagrangian: Bool, by_energy: Bool, by_s: Bool, curved: Bool, where: String) raises:
        var mass = Float32(f[unsafe_offset=MF_MASS]) if lagrangian else Float32(0)
        if not (mass >= Float32(0)) or not (mass < _nd_inf()):
            raise Error("ValueError: " + where + ": mass must be a finite number, not negative, got " + String(f[unsafe_offset=MF_MASS]))
        self.net = Network(q, mass, where)
        var n = self.net.n
        if a[unsafe_offset=MA_Y] == 0 or a[unsafe_offset=MA_ARGS] == 0:
            raise Error("TypeError: " + where + ": y and weights are required")
        var shape = opt_shape(q, MA_Y)
        if len(shape) != 2 or shape[0] < 1 or shape[1] != 2 * n:
            raise Error("ValueError: " + where + ": y must hold a state a row, (states, " + String(2 * n) + "), got shape " + f5_shape_text(shape))
        self.rows = shape[0]
        self.out_wide = n if lagrangian else 2 * n
        var given = opt_shape(q, MA_ARGS)
        if len(given) != 1 or given[0] != self.net.weights():
            raise Error("ValueError: " + where + ": weights must hold the network's " + String(self.net.weights()) + " numbers, as its init answers them, "
                        + "got shape " + f5_shape_text(given))
        for k in range(2):  # small-loop(the states, the weights)
            if not all_finite(a[unsafe_offset=k], f5_count(opt_shape(q, k)), given_there(a, q, k)):
                raise Error("ValueError: " + where + ": y and weights must be finite")
        self.p = _ints(self.net)
        self.c = List[Float32]()
        self.work = 1
        if by_energy:
            var plan = network_plan(self.net, 0)
            self.p[NN_E_SLOTS] = um_plan_header(plan, UH_SLOTS)
            self.work += program_work(plan) * (3 + 4 * (n + 1) if lagrangian else 3)
            self.c.extend(plan^)
        if by_s:
            var plan = network_plan(self.net, 2 if lagrangian else 1)
            self.p[NN_S] = len(self.c)
            self.p[NN_S_SLOTS] = um_plan_header(plan, UH_SLOTS)
            self.work += program_work(plan) * (14 if curved else 6)
            self.c.extend(plan^)
        nn_layout(self.p, lagrangian, by_energy, by_s, curved)
        self.most = 1
        self.args = CdeArgs()
        self.weights = Words()
        self.states = Words()

    def begin[E: CdeColumn](mut self, mut col: E, batch: Int, lagrangian: Bool) raises:
        """The launches of `batch` states."""
        self.most = opt_range(self.p[NN_WORDS] + self.net.n, batch)
        self.args.a = self.weights
        self.args.c = self.states
        self.args.d = col.put(self.c)
        self.args.e = col.rent(self.most * self.p[NN_WORDS])
        if lagrangian:
            self.args.q = col.rent_ints(self.most * self.net.n)

    def run[F: CdeCell, E: CdeColumn](self, mut col: E, args: CdeArgs, count: Int) raises:
        """F at the states 0 .. count - 1 of `args`."""
        var first = 0
        while first < count:  # driver-loop: over the ranges of a batch (one unless it is huge)
            var own = min(self.most, count - first)
            col.cells[F](own, first, 0, args, own * self.work)
            first += own


def network_answers[LAGRANGIAN: Bool, E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, back: Bool, result: Int) raises:
    """hamiltonian_nn_predict, lagrangian_nn_predict; `back`: the gradient in the weights and the states from that in the answers."""
    var where = String("mojolearn.mechanics.") + String("lagrangian" if LAGRANGIAN else "hamiltonian") + String("_nn_predict_vjp" if back else "_nn_predict")
    var by_answer = a[unsafe_offset=MA_GIVEN] != 0
    var by_energy = not LAGRANGIAN and a[unsafe_offset=MA_GIVEN_ENERGY] != 0
    var bench = _Bench(a, q, f, LAGRANGIAN, LAGRANGIAN or not back or by_energy, back and by_answer, LAGRANGIAN, where)
    var there = mech_there(a, q)
    var shape: List[Int] = [bench.rows, bench.out_wide]
    var line = List[Int](length=1, fill=bench.rows)
    bench.weights = col.lend(a[unsafe_offset=MA_ARGS], bench.net.weights(), given_there(a, q, MA_ARGS))
    bench.states = col.lend(a[unsafe_offset=MA_Y], bench.rows * 2 * bench.net.n, given_there(a, q, MA_Y))
    bench.begin(col, bench.rows, LAGRANGIAN)
    var answers = Answers(there)
    if not back:
        var at = answers.place(String("accelerations" if LAGRANGIAN else "dy"), shape)
        bench.args.h = col.answer(at, f5_count(shape), there)
        var energy_at = 0
        comptime if not LAGRANGIAN:
            energy_at = answers.place("energy", line)
            bench.args.g = col.answer(energy_at, bench.rows, there)
        bench.args.p = col.put_ints(bench.p)
        bench.run[PredictCell[LAGRANGIAN]](col, bench.args, bench.rows)
        col.land(bench.args.h, at, there)
        comptime if not LAGRANGIAN:
            col.land(bench.args.g, energy_at, there)
        col.finish()
        answers.mint(result)
        return
    if not by_answer and not by_energy:
        raise Error("TypeError: " + where + ": give the gradient in the answer" + String("" if LAGRANGIAN else ", grad_dy, in the energies, grad_energy, or both"))
    if by_answer and not same_shape(opt_shape(q, MA_GIVEN), shape):
        raise Error("ValueError: " + where + ": the gradient given has the shape of the network's answer, " + f5_shape_text(shape) + ", got "
                    + f5_shape_text(opt_shape(q, MA_GIVEN)))
    if by_energy and not same_shape(opt_shape(q, MA_GIVEN_ENERGY), line):
        raise Error("ValueError: " + where + ": grad_energy holds a number a state, " + f5_shape_text(line) + ", got "
                    + f5_shape_text(opt_shape(q, MA_GIVEN_ENERGY)))
    var all = bench.net.weights()
    var weights_at = answers.place("grad_weights", List[Int](length=1, fill=all))
    var states_at = answers.place("grad_y", opt_shape(q, MA_Y))
    var grad = col.answer(weights_at, all, there)
    bench.p[NN_BY_ANSWER] = 1 if by_answer else 0
    bench.p[NN_BY_ENERGY] = 1 if by_energy else 0
    bench.args.p = col.put_ints(bench.p)
    if by_answer:
        bench.args.b = col.lend(a[unsafe_offset=MA_GIVEN], f5_count(shape), given_there(a, q, MA_GIVEN))
    if by_energy:
        bench.args.f = col.lend(a[unsafe_offset=MA_GIVEN_ENERGY], bench.rows, given_there(a, q, MA_GIVEN_ENERGY))
    bench.args.g = col.answer(states_at, bench.rows * 2 * bench.net.n, there)
    bench.args.h = col.rent(bench.rows * all)
    bench.run[PullCell[LAGRANGIAN]](col, bench.args, bench.rows)
    fold_rows(col, bench.args.h, bench.rows, all, grad, col.rent(fold_room(bench.rows, all)))
    col.land(grad, weights_at, there)
    col.land(bench.args.g, states_at, there)
    col.finish()
    answers.mint(result)


struct _Fit(Movable):
    """The settings of a fit, read: its batches and the numbers every step of AdamW needs."""

    var batch: Int
    var batches: Int
    var steps: Int
    var numbers: List[Float32]

    def __init__(out self, q: F5IntPtr, f: F5FloatPtr, rows: Int, where: String) raises:
        var epochs = q[unsafe_offset=MI_EPOCHS]
        self.batch = rows
        if epochs < 1:
            raise Error("ValueError: " + where + ": epochs must be at least 1, got " + String(epochs))
        if q[unsafe_offset=MI_BATCH_GIVEN] != 0:
            if q[unsafe_offset=MI_BATCH] < 1:
                raise Error("ValueError: " + where + ": batch_size must be None or at least 1, got " + String(q[unsafe_offset=MI_BATCH]))
            self.batch = min(q[unsafe_offset=MI_BATCH], rows)
        var rate = Float32(f[unsafe_offset=MF_RATE])
        var decay = Float32(f[unsafe_offset=MF_DECAY])
        if not (rate > Float32(0)) or not (rate < _nd_inf()) or not (decay >= Float32(0)) or not (decay < _nd_inf()):
            raise Error("ValueError: " + where + ": learning_rate must be positive, weight_decay not negative, both finite")
        self.batches = (rows + self.batch - 1) // self.batch
        if epochs > 2147483647 // self.batches:
            raise Error("ValueError: " + where + ": epochs makes more than 2147483647 steps")
        self.steps = epochs * self.batches
        self.numbers = List[Float32](length=NA_LEN, fill=Float32(0))
        var fixed = amsgrad_element_scalars(rate, decay, _BETA1, _BETA2)
        self.numbers[NA_DECAY] = decay
        self.numbers[NA_DECAY_MUL] = fixed[0]
        self.numbers[NA_BETA1] = _BETA1
        self.numbers[NA_C1] = fixed[1]
        self.numbers[NA_BETA2] = _BETA2
        self.numbers[NA_C2] = fixed[2]
        self.numbers[NA_EPS] = _EPS
        for t in range(self.steps):  # admission: the two corrections of each step
            var s = torch_adam_scalars(rate, _BETA1, _BETA2, t + 1)
            self.numbers.append(s[4])
            self.numbers.append(s[5])


def _zeroed[E: CdeColumn](mut col: E, words: Words) raises:
    var clear = CdeArgs()
    clear.h = words
    col.word_cells[ZeroCell[DType.float32]](words.count, 0, 0, clear, words.count)


def network_fit[LAGRANGIAN: Bool, BACK: Bool, E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """hamiltonian_nn_fit, lagrangian_nn_fit; BACK: their gradients (module note)."""
    var where = String("mojolearn.mechanics.") + String("lagrangian" if LAGRANGIAN else "hamiltonian") + String("_nn_fit_vjp" if BACK else "_nn_fit")
    var bench = _Bench(a, q, f, LAGRANGIAN, LAGRANGIAN, True, LAGRANGIAN or BACK, where)
    var both = 2 * bench.net.n
    var wide = bench.out_wide
    var all = bench.net.weights()
    var wanted: List[Int] = [bench.rows, wide]
    var given = opt_shape(q, MA_TARGETS)
    if a[unsafe_offset=MA_TARGETS] == 0 or not same_shape(given, wanted):
        raise Error("ValueError: " + where + ": " + String("accelerations" if LAGRANGIAN else "dy") + " must hold what is wanted of each state, "
                    + f5_shape_text(wanted) + ", got shape " + f5_shape_text(given))
    if not all_finite(a[unsafe_offset=MA_TARGETS], f5_count(given), given_there(a, q, MA_TARGETS)):
        raise Error("ValueError: " + where + ": " + String("accelerations" if LAGRANGIAN else "dy") + " must be finite")
    var fit = _Fit(q, f, bench.rows, where)
    var steps = fit.steps
    var batch = fit.batch
    var with_data = BACK and q[unsafe_offset=MI_WITH_DATA] != 0
    comptime if BACK:
        var sent = opt_shape(q, MA_GIVEN)
        if a[unsafe_offset=MA_GIVEN] == 0 or len(sent) != 1 or sent[0] != all:
            raise Error("ValueError: " + where + ": grad_weights has the shape of the fit's weights, (" + String(all) + ",), got " + f5_shape_text(sent))
    var there = mech_there(a, q)
    var answers = Answers(there)
    var weights_at = answers.place(String("grad_weights" if BACK else "weights"), List[Int](length=1, fill=all))
    var states_at = answers.place("grad_y", opt_shape(q, MA_Y)) if with_data else 0
    var targets_at = answers.place(String("grad_accelerations" if LAGRANGIAN else "grad_dy"), wanted) if with_data else 0
    var seen = List[Float32](length=steps if BACK else 0, fill=Float32(0))  # (the losses of a fit that answers none)
    var losses_at = Int(seen.unsafe_ptr()) if BACK else answers.numbers("losses", MEMBER_F32, List[Int](length=1, fill=steps))
    # the weights are the answer's own from the start: the caller's are only read
    var landing = col.answer(weights_at, all, there)
    bench.weights = col.rent(all) if BACK else landing
    copy_words(col, col.lend(a[unsafe_offset=MA_ARGS], all, given_there(a, q, MA_ARGS)), bench.weights)
    bench.states = col.lend(a[unsafe_offset=MA_Y], bench.rows * both, given_there(a, q, MA_Y))
    var targets = col.lend(a[unsafe_offset=MA_TARGETS], bench.rows * wide, given_there(a, q, MA_TARGETS))
    bench.begin(col, batch, LAGRANGIAN)
    bench.p[NN_BATCH] = batch
    var spec = col.put_ints(bench.p)
    var last_rows = bench.rows - (fit.batches - 1) * batch
    bench.p[NN_BATCH] = last_rows
    var last_spec = col.put_ints(bench.p)
    var rows = col.rent(batch * all)
    var grad = col.rent(all)
    var room = col.rent(fold_room(batch, all))
    var past = col.rent(4 * all * steps) if BACK else Words()
    var each = col.rent(batch)
    var losses = col.answer(losses_at, steps, False)
    var moments = col.rent(2 * all)
    _zeroed(col, moments)
    var step = CdeArgs()
    step.a = bench.weights
    step.b = grad
    step.c = moments.part(0, all)
    step.d = col.put(fit.numbers)
    step.e = moments.part(all, all)
    var now = bench.args
    now.g = each
    now.h = rows
    for t in range(steps):  # driver-loop: over the steps of the fit
        var b = t % fit.batches
        var own = batch if b < fit.batches - 1 else last_rows
        now.b = targets.part(b * batch * wide, own * wide)
        now.c = bench.states.part(b * batch * both, own * both)
        now.p = spec if b < fit.batches - 1 else last_spec
        comptime if BACK:
            copy_words(col, bench.weights, past.part(4 * t * all, all))
            step.b = past.part((4 * t + 1) * all, all)
        bench.run[FitCell[LAGRANGIAN]](col, now, own)
        fold_rows(col, rows, own, all, step.b, room)
        fold_rows(col, each, own, 1, losses.part(t, 1), room)
        col.word_cells[AdamCell[DType.float32]](all, 0, t, step, 40 * all)
        comptime if BACK:
            copy_words(col, moments, past.part((4 * t + 2) * all, 2 * all))
    comptime if BACK:
        var through = col.rent(all)  # u, the gradient in the step's gradient
        var data = col.rent(batch * (both + wide))
        var in_states = Words()
        var in_targets = Words()
        if with_data:
            in_states = col.answer(states_at, bench.rows * both, there)
            in_targets = col.answer(targets_at, bench.rows * wide, there)
            _zeroed(col, in_states)
            _zeroed(col, in_targets)
        copy_words(col, col.lend(a[unsafe_offset=MA_GIVEN], all, given_there(a, q, MA_GIVEN)), landing)
        _zeroed(col, moments)
        step.a = landing
        step.h = through
        now.f = through
        now.g = data
        var more = CdeArgs()
        more.a = grad
        more.h = landing
        var states_part = CdeArgs()
        states_part.a = data
        states_part.p = col.put_ints([0])
        var targets_part = CdeArgs()
        targets_part.a = data
        targets_part.p = col.put_ints([both])
        for turn in range(steps):  # driver-loop: over the steps of the fit, the last first
            var t = steps - 1 - turn
            var b = t % fit.batches
            var own = batch if b < fit.batches - 1 else last_rows
            step.b = past.part((4 * t + 1) * all, all)
            step.f = past.part((4 * t + 2) * all, all)
            step.g = past.part((4 * t + 3) * all, all)
            col.word_cells[AdamBackCell[DType.float32]](all, 0, t, step, 60 * all)
            now.a = past.part(4 * t * all, all)
            now.b = targets.part(b * batch * wide, own * wide)
            now.c = bench.states.part(b * batch * both, own * both)
            now.p = spec if b < fit.batches - 1 else last_spec
            bench.run[FitBackCell[LAGRANGIAN]](col, now, own)
            fold_rows(col, rows, own, all, grad, room)
            col.word_cells[AddCell[DType.float32]](all, 0, 0, more, all)
            if with_data:
                states_part.h = in_states.part(b * batch * both, own * both)
                col.cells[GatherCell](own * both, 0, ((both + wide) << 32) | both, states_part, own * both)
                targets_part.h = in_targets.part(b * batch * wide, own * wide)
                col.cells[GatherCell](own * wide, 0, ((both + wide) << 32) | wide, targets_part, own * wide)
        if with_data:
            col.land(in_states, states_at, there)
            col.land(in_targets, targets_at, there)
    col.land(landing, weights_at, there)
    col.land(losses, losses_at, False)
    col.finish()
    for t in range(steps):  # PACK: whether the fit stayed finite
        if not (abs(f5_singles(losses_at)[unsafe_offset=t]) < _nd_inf()):
            raise Error("ValueError: " + where + ": the loss is not finite at step " + String(t) + ": the learning rate is too large"
                        + String(", or a state's mass matrix has no inverse" if LAGRANGIAN else ""))
    _ = len(seen)  # (its words are read above by their address)
    answers.mint(result)
