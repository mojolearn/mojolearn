# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""neuralops.network_init / _fit / _evaluate / _evaluate_backward (lane S7, 2027-01-01): the calls behind PINN and DeepONet
(core/schema/functions/neuralops_network.json; the request: autograd/network_fit_words.mojo; the graphs: autograd/network_graph.mojo).

NO TRAINING LOOP HERE. A fit captures its loss as a program and hands it to Program.fit's own loop (autograd/program_runtime.mojo
`train_program_control`) with Adam, the session's optimizer. The loss is

  residual_weight mean(r^2) + condition_weight mean(w (c - y)^2)

r the equation's residual at the collocation points, c what the network answers at the points x: its value or, where y_derivative names
one, a derivative. A field's minibatches are of its collocation points, every condition in each step, the last of an epoch as short as it
comes out (network_fit_call, AN EPOCH WHOSE LAST BATCH IS SHORT); an operator's are of its functions with their rows of y, every point in
each step.

COLLOCATION. Points given, or drawn between lower and upper: 'uniform' from the initializer's stream under a key of its own, 'sobol' and
'latin_hypercube' from randstreams/qmc.mojo. REFINEMENT (Lu et al. 2021, DeepXDE's RAR): every refine_every epochs the residual is
computed at refine_candidates fresh points in one run, and the refine_count of the largest (sum of squares over the equations, or over the
functions; ties to the first drawn) join the collocation points. Adam goes on with its moments: they are kept by parameter.

A SESSION of the call's own holds everything (autograd/network_entry.mojo, the entry).

CARE (loops): over epochs, minibatches and operations: Program.fit's; here over the refinement rounds (a graph is built again only where the
batch changed its size, or first has a short last one), the weights' arrays, and the call's arguments. State: none. Unsafe memory operations: the addresses a call lends, read
through core/fn_entry_kit.mojo's views."""
from autograd.epoch_schedule import SCHED_CONSTANT
from autograd.model_ops import OP_AGM_INIT_UNIFORM
from autograd.network_fit_words import (
    F_CONDITION_WEIGHT, F_RATE, F_RESIDUAL_WEIGHT, I_ACTIVATION, I_BATCH, I_BATCH_GIVEN, I_EPOCHS, I_KEEPS, I_POINTS, I_QUANTITY,
    I_REFINE_CANDIDATES, I_REFINE_COUNT, I_REFINE_EVERY, I_SAMPLER, I_SEED, I_SEED_GIVEN, NETWORK_ADDRESSES, N_BRANCH, N_COEFFICIENTS, N_COLLOCATION,
    N_DERIVATIVES, N_FUNCTIONS, N_GRAD, N_LAYERS, N_LOWER, N_SAMPLE_WEIGHT, N_TRUNK, N_UPPER, N_WEIGHTS, N_X, N_Y, N_Y_DERIVATIVE,
)
from autograd.network_graph import (
    NetworkPlan, network_held, network_inlined, network_residual, network_residual_admit, network_row, network_square, network_values,
)
from autograd.ops_api import (
    OPS_ADD, OPS_COMPARE, OPS_CONCAT, OPS_DIV, OPS_MEAN, OPS_MUL, OPS_SUB, OPS_SUM, OPS_TAKE, OpsSession,
)
from autograd.program import OpsProgram
from autograd.program_derive import _vjp_by_pull, program_vjp
# lane w1446: the gradient of a fit (network_fit_backward): the steps' transpose is the engine's
from autograd.program_fit_back import FitAdjoint, FitRound, FitState, fit_mark, fit_restore, fit_row_zero, fit_transposed
from autograd.program_kept import fit_refused, keep_training
from autograd.program_runtime import train_program_control
from autograd.rankn import ShapeN
from autograd.scvi_model import _const, _dev_tensor, _op2, _scale
from autograd.session_ops_extra import OPS_TOPK_INDICES
from checks.numerics import identical_sqrt
from core.cast_in import CastIn
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, lent_marks, publish_words
from core.device_write import on_device
from core.fn_entry_kit import (
    FN_F32, FnArray, FnF32Ptr, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_shape_text,
)
from core.host_finite_scan import host_all_finite_f32, host_all_finite_list
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find
from core.seed_none import SEED_NONE_MODEL, seed_of_none
from core.session_context import sequence_ctx
from randstreams.qmc import QmcTable, latin_table, qmc_fill_device, qmc_fill_host, sobol_table
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_COPY, OP_FILL, OPT_ADAM

#: the keys that part the collocation points' draws and a round's minibatch order from the first weights' stream of the same seed
comptime _POINTS_KEY: UInt64 = 0x50494E4E00000001
comptime _ORDER_KEY: UInt64 = 0x50494E4E00000002


# ---------------------------------------------------------------- the request
def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    """Array k of the call; one of no element is not given (an object holds the empty collocation points of a model not fitted)."""
    var given = fn_array(a, q, k, 10 * k + 1, 10 * k)
    if given.given() and given.count() == 0:
        return FnArray(0, FN_F32, List[Int]())
    return given^


def _wrong(where: String, text: String) -> Error:
    return Error("ValueError: " + where + ": " + text)


def _whole(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> List[Int]:
    """The int64 numbers of array k."""
    var given = _array(a, q, k)
    var found = List[Int]()
    if not given.given():
        return found^
    var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=given.address)
    for j in range(given.count()):  # admission: a network's sizes, an equation's derivatives, a condition's kinds
        found.append(Int(src[unsafe_offset=j]))
    return found^


def _floats(a: FnIntPtr, q: FnIntPtr, k: Int, name: String, where: String) raises -> FnArray:
    """Array k, float32, its numbers finite."""
    var given = _array(a, q, k)
    if not given.given():
        return given^
    var fine = True
    var there = False
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if on_device(given.dtype):
            there = True
            fine = (lent_marks(sequence_ctx(), given.address, given.count()) & (LENT_NAN | LENT_INFINITE)) == 0
    if not there:
        fine = host_all_finite_f32(FnF32Ptr(unsafe_from_address=given.address), given.count())
    if not fine:
        raise _wrong(where, name + " contains NaN or infinity")
    return given^


def _matrix(given: FnArray, cols: Int, name: String, form: String, where: String) raises:
    """Whether `given` is a matrix of `cols` columns (0: any)."""
    if given.rank() != 2 or (cols > 0 and given.dims[1] != cols):
        raise _wrong(where, name + " must have shape " + form + ", got " + fn_shape_text(given.dims))


def _plan(a: FnIntPtr, q: FnIntPtr, where: String) raises -> NetworkPlan:
    """The network of the call: layer_sizes, or the branch's sizes and the trunk's."""
    var trunk = _whole(a, q, N_LAYERS)
    var branch = _whole(a, q, N_BRANCH)
    var of_trunk = _whole(a, q, N_TRUNK)
    var named = String("layer_sizes")
    if len(branch) > 0 or len(of_trunk) > 0:
        if len(trunk) > 0 or len(branch) == 0 or len(of_trunk) == 0:
            raise _wrong(where, "give layer_sizes for a function of the coordinates, or layer_sizes_branch and layer_sizes_trunk, both, "
                         + "for an operator")
        trunk = of_trunk.copy()
        named = String("layer_sizes_trunk")
        if len(branch) == 1:
            raise _wrong(where, "layer_sizes_branch must hold the sensors, the hidden layers' widths and the last width, two numbers or more")
    if len(trunk) < 2:
        raise _wrong(where, named + " must hold the coordinates, the hidden layers' widths and the last width, two numbers or more")
    for net in range(2):  # small-loop(the trunk, then the branch)
        for l in range(len(trunk) if net == 0 else len(branch)):  # small-loop(a net's layers)
            var size = trunk[l] if net == 0 else branch[l]
            if size < 1 or size > 1 << 20:
                raise _wrong(where, (named.copy() if net == 0 else String("layer_sizes_branch")) + " must hold numbers from 1 to 1048576, got "
                             + String(size))
    if len(branch) > 0 and branch[len(branch) - 1] != trunk[len(trunk) - 1]:
        raise _wrong(where, "the branch and the trunk must end in the same width, got " + String(branch[len(branch) - 1]) + " and "
                     + String(trunk[len(trunk) - 1]))
    var d = trunk[0]
    var orders = List[List[Int]]()
    var given = _array(a, q, N_DERIVATIVES)
    if given.given():
        if given.rank() > 2:
            raise _wrong(where, "derivatives must have shape (derivatives,) or (derivatives, order), got " + fn_shape_text(given.dims))
        var words = _whole(a, q, N_DERIVATIVES)
        var wide = given.dims[1] if given.rank() == 2 else 1
        for k in range(len(words) // wide):  # small-loop(the equation's derivatives)
            var order = List[Int]()
            for j in range(wide):  # small-loop(a derivative's order)
                var axis = words[k * wide + j]
                if axis == -1:
                    continue
                if axis < 0 or axis >= d:
                    raise _wrong(where, "derivatives names coordinate " + String(axis) + "; the network has " + String(d)
                                 + ", from 0 (-1 fills a shorter row)")
                order.append(axis)
            if len(order) == 0:
                raise _wrong(where, "row " + String(k) + " of derivatives names no coordinate")
            orders.append(order^)
    return NetworkPlan(trunk^, branch^, q[unsafe_offset=I_ACTIVATION], orders^)


def _weights_shape(mut plan: NetworkPlan, weights: FnArray, where: String) raises:
    """What the run of weights holds behind the network's own: the equation's coefficients."""
    if not weights.given() or weights.rank() != 1 or weights.dims[0] < plan.count:
        raise _wrong(where, "weights must hold the network's " + String(plan.count) + " numbers and then the equation's coefficients, got shape "
                     + fn_shape_text(weights.dims))
    plan.coefficients = weights.dims[0] - plan.count


def _seed(q: FnIntPtr, where: String) raises -> UInt64:
    if q[unsafe_offset=I_SEED_GIVEN] == 0:
        return seed_of_none(SEED_NONE_MODEL, where)
    if q[unsafe_offset=I_SEED] < 0:
        raise _wrong(where, "random_state must be None or a non-negative int, got " + String(q[unsafe_offset=I_SEED]))
    return UInt64(q[unsafe_offset=I_SEED])


def network_residual_path(handle: Int, where: String) raises -> String:
    """The file of the residual's program, of the UserObjective `handle`."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name != "UserObjective":
        raise Error("TypeError: " + where + ": residual must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program, got "
                    + record.name)
    for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
        if record.keys[k] == "program" and record.values[k].kind == SCHEMA_VALUE_TEXT and len(record.values[k].texts) == 0:
            return record.values[k].text.copy()
    raise _wrong(where, "the residual's UserObjective must name its program by the path it was saved to (Program.save)")


# ---------------------------------------------------------------- tensors
def _lent[E: Exec & Movable & Deinitable](mut s: OpsSession[E], given: FnArray, offset: Int, rows: Int, cols: Int) raises -> Int:
    """rows x cols numbers of a lent array, from element `offset` on, as a tensor of the session's own."""
    var address = given.address + 4 * offset
    if on_device(given.dtype):
        return _dev_tensor(s, FP(unsafe_from_address=address), rows, cols)
    return s.upload_nd(CastIn.f32_c(address, rows, cols), ShapeN.matrix(rows, cols), False)


def _leaves[E: Exec & Movable & Deinitable](mut s: OpsSession[E], plan: NetworkPlan, weights: FnArray) raises -> List[Int]:
    """The weights' arrays, then the coefficients as one row where there are any."""
    var ws = List[Int]()
    for k in range(len(plan.slots)):  # driver-loop: over the weights' arrays
        ws.append(_lent(s, weights, plan.slots[k].offset, plan.slots[k].rows, plan.slots[k].cols))
    if plan.coefficients > 0:
        ws.append(_lent(s, weights, plan.count, 1, plan.coefficients))
    return ws^


def _landed[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int, address: Int, there: Bool) raises:
    """The words of tensor h at an answer's address."""
    if not there:
        s.download(h, FP(unsafe_from_address=address))
        return
    var count = s.shape_nd(h).count()
    var t = s.tensor(h)
    var c = Args()
    c.p0 = s.tape.value_of(s.ex, t)
    c.p1 = FP(unsafe_from_address=address)
    s.ex.launch[OP_COPY](c, count)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        publish_words(sequence_ctx(), address, count, MEMBER_F32)


def landed_run[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], hs: List[Int], offsets: List[Int], address: Int, there: Bool,
) raises:
    """The words of the first len(offsets) tensors of `hs`, each at its offset of one answer: one wait for all where they come home."""
    var given = List[Int]()
    var dsts = List[FP]()
    for k in range(len(offsets)):  # driver-loop: over the weights' arrays
        if there:
            _landed(s, hs[k], address + 4 * offsets[k], True)
            continue
        given.append(hs[k])
        dsts.append(FP(unsafe_from_address=address + 4 * offsets[k]))
    if not there:
        s.download_all(given, dsts)


def _landed_weights[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], plan: NetworkPlan, hs: List[Int], address: Int, there: Bool,
) raises:
    """Arrays of the weights' shapes, and the coefficients where there are any, as their one run."""
    var offsets = List[Int]()
    for k in range(len(plan.slots)):  # driver-loop: over the weights' arrays
        offsets.append(plan.slots[k].offset)
    if plan.coefficients > 0:
        offsets.append(plan.count)
    landed_run(s, hs, offsets, address, there)


# ---------------------------------------------------------------- the collocation points
struct _Sampler(Movable):
    """The points between the bounds: one sequence of draws, gone on with at each refinement."""
    var kind: Int
    var seed: UInt64
    var d: Int
    var drawn: Int
    var wide: Int   # tensors: what a draw is multiplied by, and what is added
    var base: Int
    var table: Optional[QmcTable]

    def __init__(out self):
        self.kind = 0
        self.seed = 0
        self.d = 0
        self.drawn = 0
        self.wide = 0
        self.base = 0
        self.table = Optional[QmcTable]()

    def open[E: Exec & Movable & Deinitable](
        mut self, mut s: OpsSession[E], a: FnIntPtr, q: FnIntPtr, d: Int, seed: UInt64, where: String,
    ) raises:
        """The bounds of the call, and the sequence under `seed`."""
        self.kind = q[unsafe_offset=I_SAMPLER]
        self.seed = seed ^ _POINTS_KEY
        self.d = d
        var lower = _floats(a, q, N_LOWER, "lower", where)
        var upper = _floats(a, q, N_UPPER, "upper", where)
        if not lower.given() or not upper.given() or lower.count() != d or upper.count() != d:
            raise _wrong(where, "lower and upper must hold a number for each of the " + String(d)
                         + " coordinates: the collocation points are drawn between them")
        var lo = FnF32Ptr(unsafe_from_address=lower.address)
        var hi = FnF32Ptr(unsafe_from_address=upper.address)
        var wide = List[Float32]()
        var base = List[Float32]()
        for k in range(d):  # small-loop(the coordinates)
            var l = lo[unsafe_offset=k]
            var h = hi[unsafe_offset=k]
            if not (l < h):
                raise _wrong(where, "lower must be less than upper in every coordinate")
            if self.kind == 0:  # (the stream's draw lies in [-1, 1): about the middle)
                wide.append((h - l) * Float32(0.5))
                base.append(l + (h - l) * Float32(0.5))
            else:
                wide.append(h - l)
                base.append(l)
        self.wide = network_row(s, wide)
        self.base = network_row(s, base)
        if self.kind == 2:
            self.table = sobol_table(d, True, self.seed)

    def take[E: Exec & Movable & Deinitable](mut self, mut s: OpsSession[E], n: Int) raises -> Int:
        """The next n points, (n, d), a tensor of the session's own."""
        var buf = s.ex.alloc(n * self.d)
        if self.kind == 0:
            var u = Args()
            u.p0 = buf
            u.i2 = self.drawn * self.d
            _seed_words(u, self.seed)
            u.f0 = Float32(1)
            s.ex.launch[OP_AGM_INIT_UNIFORM](u, n * self.d)
        else:
            if self.kind == 1:
                self.table = latin_table(self.d, 1, True, self.seed, UInt64(self.drawn), n)
            var first = UInt64(self.drawn) if self.kind == 2 else UInt64(0)
            var table = self.table.value().copy()
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                qmc_fill_host(table, first, n, FnF32Ptr(unsafe_from_address=Int(buf)))
            else:
                qmc_fill_device(sequence_ctx(), table, first, n, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(buf)))
        self.drawn += n
        var t = s.tape.variable_nd(s.ex, buf, ShapeN.matrix(n, self.d), False)
        var unit = s._add(t, Int(buf), False, 0)
        var points = network_held(s, _op2(s, OPS_ADD, _op2(s, OPS_MUL, unit, self.wide), self.base))
        s.free(unit)
        return points


def _seed_words(mut a: Args, seed: UInt64):
    """The seed as the initializer reads it (autograd/model_ops.mojo `agm_seed_word`)."""
    a.i3 = Int(seed & UInt64(0xFFFF))
    a.i4 = Int((seed >> 16) & UInt64(0xFFFF))
    a.i5 = Int((seed >> 32) & UInt64(0xFFFF))
    a.i6 = Int((seed >> 48) & UInt64(0xFFFF))


# ---------------------------------------------------------------- network_init
def first_kept(a: FnIntPtr, q: FnIntPtr) -> Bool:
    """Whether the first weights stay on the device they are drawn on: for a session there (I_KEEPS), or beside coefficients that lie there."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        return q[unsafe_offset=I_KEEPS] != 0 or _given_there(a, q)


def first_landed[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], given: FnArray, count: Int, coefficients: Int, weights: Int, found: Int,
) raises:
    """The end of first weights that stay on the device (`first_kept`): `count` of them stand at address `weights`; the coefficients given
    go behind them, and to their own answer at `found`. Waits."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        publish_words(sequence_ctx(), weights, count, MEMBER_F32)
    if coefficients > 0:
        var h = _lent(s, given, 0, 1, coefficients)
        _landed(s, h, weights + 4 * count, True)
        _landed(s, h, found, True)
    s.ex.sync()


def network_init_call[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var where = String("mojolearn.neuralops.network_init")
    var plan = _plan(a, q, where)
    var given = _floats(a, q, N_COEFFICIENTS, "coefficients", where)
    plan.coefficients = given.count() if given.given() else 0
    var seed = _seed(q, where)
    var fields = _fields()
    var total = plan.count + plan.coefficients
    var there = first_kept(a, q)
    var answers = LentAnswers(there)
    var address = answers.alloc(fields, 0, [total])
    # (weights that stay are drawn where they stay)
    var run = FP(unsafe_from_address=address) if there else s.ex.alloc(total)
    try:
        for k in range(len(plan.slots)):  # driver-loop: over the weights' arrays
            ref slot = plan.slots[k]
            var u = Args()
            u.p0 = run.unsafe_offset(slot.offset)
            if slot.fan_in == 0:
                u.f0 = Float32(0)
                s.ex.launch[OP_FILL](u, slot.rows * slot.cols)
                continue
            u.i2 = slot.offset
            _seed_words(u, seed)
            u.f0 = Float32(1) / identical_sqrt(Float32(slot.fan_in))
            s.ex.launch[OP_AGM_INIT_UNIFORM](u, slot.rows * slot.cols)
        if not there:
            s.ex.download(FP(unsafe_from_address=address), run, plan.count)
    finally:
        if not there:
            s.ex.free(run)
    _ = fields.alloc(1, [0])
    _ = fields.alloc(2, [0, plan.coordinates()])
    var found = answers.alloc(fields, 3, [plan.coefficients])
    if there:
        first_landed(s, given, plan.count, plan.coefficients, address, found)
        answers.give(fields)
    else:
        for k in range(plan.coefficients):  # PACK: the equation's coefficients
            var one = FnF32Ptr(unsafe_from_address=given.address)[unsafe_offset=k]
            FnF32Ptr(unsafe_from_address=address)[unsafe_offset=plan.count + k] = one
            FnF32Ptr(unsafe_from_address=found)[unsafe_offset=k] = one
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def _fields() -> FnResult:
    """What network_init and network_fit answer."""
    return FnResult([String("weights"), String("losses"), String("collocation"), String("coefficients_")],
                    [FN_F32, FN_F32, FN_F32, FN_F32])


# ---------------------------------------------------------------- network_fit
struct _Conditions(Movable):
    """The points whose values are given: x, y, each one's weight, and which of the network's quantities y is."""
    var x: Int
    var y: Int
    var weight: Int
    var of: List[Int]      # a tensor of 0 and 1 a quantity, the value first, then the derivatives; 0: no condition is of it
    var asked: List[Bool]  # the derivatives among them
    var rows: Int

    def __init__(out self):
        self.x = 0
        self.y = 0
        self.weight = 0
        self.of = List[Int]()
        self.asked = List[Bool]()
        self.rows = 0


def _conditions[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], plan: NetworkPlan, a: FnIntPtr, q: FnIntPtr, functions: Int, where: String,
) raises -> _Conditions:
    var made = _Conditions()
    var x = _floats(a, q, N_X, "x", where)
    var y = _floats(a, q, N_Y, "y", where)
    if x.given() != y.given():
        raise _wrong(where, "x and y are given together: the points, and the values there")
    var weight = _floats(a, q, N_SAMPLE_WEIGHT, "sample_weight", where)
    var kinds = _whole(a, q, N_Y_DERIVATIVE)
    if not x.given():
        if weight.given() or len(kinds) > 0:
            raise _wrong(where, "sample_weight and y_derivative are of the points x, which are not given")
        return made^
    _matrix(x, plan.coordinates(), "x", "(points, " + String(plan.coordinates()) + ")", where)
    made.rows = x.dims[0]
    if plan.operator():
        if y.rank() != 2 or y.dims[0] != functions or y.dims[1] != made.rows:
            raise _wrong(where, "y must have shape (functions, points) = (" + String(functions) + ", " + String(made.rows) + "), got "
                         + fn_shape_text(y.dims))
    elif (y.rank() != 1 and y.rank() != 2) or y.dims[0] != made.rows or y.count() != made.rows * plan.outputs():
        raise _wrong(where, "y must have shape (points, outputs) = (" + String(made.rows) + ", " + String(plan.outputs()) + "), got "
                     + fn_shape_text(y.dims))
    made.x = _lent(s, x, 0, made.rows, plan.coordinates())
    made.y = _lent(s, y, 0, functions, made.rows) if plan.operator() else _lent(s, y, 0, made.rows, plan.outputs())
    # (a number a point: a column for a field's rows, a row for an operator's columns)
    var tall = 1 if plan.operator() else made.rows
    var wide = made.rows if plan.operator() else 1
    if weight.given():
        if weight.count() != made.rows:
            raise _wrong(where, "sample_weight must hold a number for each of the " + String(made.rows) + " points, got shape "
                         + fn_shape_text(weight.dims))
        made.weight = _lent(s, weight, 0, tall, wide)
    made.asked = List[Bool](length=len(plan.orders), fill=False)
    if len(kinds) == 0:
        return made^
    if len(kinds) != made.rows:
        raise _wrong(where, "y_derivative must hold a number for each of the " + String(made.rows) + " points, got " + String(len(kinds)))
    made.of = List[Int](length=len(plan.orders) + 1, fill=0)
    var any = List[Bool](length=len(plan.orders) + 1, fill=False)
    var words = List[Float32](capacity=made.rows)
    for k in range(made.rows):  # admission: a condition's kind
        if kinds[k] < -1 or kinds[k] >= len(plan.orders):
            raise _wrong(where, "y_derivative names derivative " + String(kinds[k]) + "; there are " + String(len(plan.orders))
                         + ", from 0 (-1 is the value itself)")
        any[kinds[k] + 1] = True
        words.append(Float32(kinds[k]))
    var named = s.upload_nd(CastIn.f32_c(Int(words.unsafe_ptr()), tall, wide), ShapeN.matrix(tall, wide), False)
    s.ex.sync()  # (the words are on the device before the list goes)
    _ = len(words)
    for j in range(len(any)):  # driver-loop: over the quantities the conditions are of
        if not any[j]:
            continue
        if j > 0:
            made.asked[j - 1] = True
        var this = _const(s, 1, 1, Float32(j - 1))
        var pair: List[Int] = [named, this]
        var equal: List[Int] = [0]
        made.of[j] = network_held(s, s.op(OPS_COMPARE, pair, equal, List[Float32]()))
        s.free(this)
    s.free(named)
    return made^


def _mean_square[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int, weight: Int, factor: Float32) raises -> Int:
    """factor * mean(weight h^2), one number."""
    var squares = network_square(s, h)
    if weight != 0:
        squares = _op2(s, OPS_MUL, weight, squares)
    var hs: List[Int] = [squares]
    var every: List[Int] = [-1]
    return _scale(s, s.op(OPS_MEAN, hs, every, List[Float32]()), factor)


def _mean_square_of[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int, marks: Int, factor: Float32) raises -> Int:
    """factor * the mean of h^2 over the rows that `marks`, a column of 1 and 0, has at 1: one of them at least."""
    var wide = s.shape_nd(h).d[1]
    var every: List[Int] = [-1]
    var squares: List[Int] = [_op2(s, OPS_MUL, marks, network_square(s, h))]
    var held: List[Int] = [marks]
    var total = s.op(OPS_SUM, squares, every, List[Float32]())
    return _scale(s, _op2(s, OPS_DIV, total, s.op(OPS_SUM, held, every, List[Float32]())), factor / Float32(wide))


struct _Loss(Movable):
    """A captured loss: its program, its batch's rows, whether it reads which of them are of an epoch's last, short batch (`marked`), the
    weights it reads (a loss of derivatives alone reads no last bias), and the tensors of its own."""
    var program: Int
    var rows: Int
    var marked: Bool
    var trained: List[Int]
    var temps: List[Int]

    def __init__(out self):
        self.program = 0
        self.rows = 0
        self.marked = False
        self.trained = List[Int]()
        self.temps = List[Int]()

    def drop[E: Exec & Movable & Deinitable](mut self, mut s: OpsSession[E]) raises:
        if self.program != 0:
            s.program_free(self.program)
        for k in range(len(self.temps)):  # small-loop(the unit vectors)
            s.free(self.temps[k])
        self.temps.clear()
        self.program = 0


def _first_rows[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int, rows: Int) raises -> Int:
    """The first `rows` rows of the matrix h, a tensor of the session's own: what a loss is captured on."""
    return _dev_tensor(s, FP(unsafe_from_address=s.owned[s._slot(h)]), rows, s.shape_nd(h).d[1])


def _captured[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], plan: NetworkPlan, equation: List[OpsProgram], ws: List[Int], functions: Int, points: Int, at: _Conditions,
    rows: Int, marked: Bool, residual_weight: Float32, condition_weight: Float32, where: String,
) raises -> _Loss:
    """The loss of one batch of `rows` rows as a program (module note); `marked`: a field's, with one input more, the rows that count."""
    var made = _Loss()
    made.rows = rows
    made.marked = marked
    var marks = 0
    var a = 0
    var x = points
    var y = at.y
    var ins = List[Int]()
    if plan.operator():
        a = _first_rows(s, functions, rows)
        ins.append(a)
        if at.rows > 0:
            y = _first_rows(s, at.y, rows)
            ins.append(y)
    else:
        x = _first_rows(s, points, rows)
        ins.append(x)
        if marked:
            marks = _const(s, rows, 1, Float32(1))
            ins.append(marks)
    made.temps.extend(ins.copy())
    var loss = 0
    if len(equation) > 0:
        var every = List[Bool](length=len(plan.orders), fill=True)
        var values = network_values(s, plan, ws, a, x, every, where)
        var r = network_residual(s, plan, equation[0], ws, a, x, values, where)
        loss = _mean_square_of(s, r, marks, residual_weight) if marked else _mean_square(s, r, 0, residual_weight)
        made.temps.extend(values.temps.copy())
    if at.rows > 0:
        var there = network_values(s, plan, ws, a, at.x, at.asked, where)
        var c = there.value
        if len(at.of) > 0:
            c = 0
            for j in range(len(at.of)):  # driver-loop: over the quantities the conditions are of
                if at.of[j] == 0:
                    continue
                var part = _op2(s, OPS_MUL, there.value if j == 0 else there.derivatives[j - 1], at.of[j])
                c = part if c == 0 else _op2(s, OPS_ADD, c, part)
        var second = _mean_square(s, _op2(s, OPS_SUB, c, y), at.weight, condition_weight)
        loss = second if loss == 0 else _op2(s, OPS_ADD, loss, second)
        made.temps.extend(there.temps.copy())
    var outs: List[Int] = [loss]
    made.program = s.capture(ins, outs)
    var held = s.program(made.program).params.copy()
    for k in range(len(ws)):  # driver-loop: over the weights' arrays
        if ws[k] in held:
            made.trained.append(ws[k])
    return made^


def _refined[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], plan: NetworkPlan, equation: OpsProgram, ws: List[Int], functions: Int, points: Int, mut sampler: _Sampler,
    candidates: Int, count: Int, where: String, keep_old: Bool = False,
) raises -> Int:
    """The collocation points with the `count` of `candidates` fresh ones whose residual is the largest behind them; `points` is given up
    (`keep_old`: it is not: a fit's gradient reads every round's points again)."""
    var pool = sampler.take(s, candidates)
    var every = List[Bool](length=len(plan.orders), fill=True)
    var values = network_values(s, plan, ws, functions, pool, every, where)
    var r = network_residual(s, plan, equation, ws, functions, pool, values, where)
    var squares: List[Int] = [network_square(s, r)]
    var over: List[Int] = [0 if plan.operator() else 1]
    var scores: List[Int] = [s.op(OPS_SUM, squares, over, List[Float32]())]
    var largest: List[Int] = [count, 1 if plan.operator() else 0, 1]
    var ids = s.op(OPS_TOPK_INDICES, scores, largest, List[Float32]())
    var picked: List[Int] = [pool, ids]
    var rows: List[Int] = [0]
    var new = s.op(OPS_TAKE, picked, rows, List[Float32]())
    var both: List[Int] = [points, new]
    var joined = network_held(s, s.op(OPS_CONCAT, both, rows, List[Float32]()))
    s.reset()
    if not keep_old:
        s.free(points)
    s.free(pool)
    for k in range(len(values.temps)):  # small-loop(the unit vectors)
        s.free(values.temps[k])
    return joined


def network_fit_call[E: Exec & Movable & Deinitable, BACK: Bool](
    mut s: OpsSession[E], loaded: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int,
) raises:
    """network_fit; `loaded`: the residual's program in the session (0: none).

    BACK (lane w1446): network_fit_backward, the gradient of a number in the fit's last weights, given as grad_out, in the first
    weights, in x, y, sample_weight, the functions and the learning rate: the fit's own arguments, and the fit's own statements up to
    each round's steps, which are then transposed, the last round first (autograd/program_fit_back.mojo). A round is run forward here
    only where a refinement follows it (the refinement reads the weights it leaves); the transpose runs each round's steps itself.
    Held, not differentiated: which points a refinement adds, the points that are drawn, the order of the batches. Every `comptime
    if BACK` below is this instance's only difference: the fit compiles to the statements it had."""
    var where = String("mojolearn.neuralops.network_fit_backward") if BACK else String("mojolearn.neuralops.network_fit")
    var plan = _plan(a, q, where)
    var weights = _floats(a, q, N_WEIGHTS, "weights", where)
    _weights_shape(plan, weights, where)
    var epochs = q[unsafe_offset=I_EPOCHS]
    var refine_every = q[unsafe_offset=I_REFINE_EVERY]
    var refine_count = q[unsafe_offset=I_REFINE_COUNT]
    var candidates = q[unsafe_offset=I_REFINE_CANDIDATES]
    var residual_weight = Float32(f[unsafe_offset=F_RESIDUAL_WEIGHT])
    var condition_weight = Float32(f[unsafe_offset=F_CONDITION_WEIGHT])
    var rate = Float32(f[unsafe_offset=F_RATE])
    if epochs < 1:
        raise _wrong(where, "epochs must be at least 1, got " + String(epochs))
    if not (rate > Float32(0)) or not (residual_weight >= Float32(0)) or not (condition_weight >= Float32(0)) or not host_all_finite_list(
            [rate, residual_weight, condition_weight]):
        raise _wrong(where, "learning_rate must be positive, residual_weight and condition_weight not negative, all finite")
    if refine_every < 0:
        raise _wrong(where, "refine_every must be 0, for none, or at least 1, got " + String(refine_every))
    if refine_every > 0 and (refine_count < 1 or candidates < refine_count):
        raise _wrong(where, "refine_count must be at least 1 and at most refine_candidates, got " + String(refine_count) + " and "
                     + String(candidates))
    var seed = _seed(q, where)
    # the equation
    var equation = List[OpsProgram]()
    if loaded != 0:
        equation.append(s.program(loaded))
        network_residual_admit(plan, equation[0], where)
    elif not plan.operator():
        raise _wrong(where, "a network of coordinates is fitted to an equation: residual must be given")
    elif plan.coefficients > 0:
        raise _wrong(where, "weights holds coefficients of an equation, and no residual is given")
    elif refine_every > 0:
        raise _wrong(where, "refine_every adds points where an equation's residual is large, and no residual is given")
    # the functions, the conditions, the collocation points
    var given = _floats(a, q, N_FUNCTIONS, "functions", where)
    if given.given() != plan.operator():
        raise _wrong(where, "functions, (functions, sensors), is given with layer_sizes_branch and not without")
    var functions = 0
    var n_functions = 0
    if plan.operator():
        _matrix(given, plan.branch[0], "functions", "(functions, " + String(plan.branch[0]) + ")", where)
        n_functions = given.dims[0]
        functions = _lent(s, given, 0, n_functions, plan.branch[0])
    var ws = _leaves(s, plan, weights)
    var at = _conditions(s, plan, a, q, n_functions, where)
    if len(equation) == 0 and at.rows == 0:
        raise _wrong(where, "there is nothing to fit to: give x and y, or a residual")
    var sampler = _Sampler()
    var points = 0
    var n_points = 0
    if len(equation) > 0:
        var start = _floats(a, q, N_COLLOCATION, "collocation", where)
        if start.given():
            _matrix(start, plan.coordinates(), "collocation", "(points, " + String(plan.coordinates()) + ")", where)
            n_points = start.dims[0]
            points = _lent(s, start, 0, n_points, plan.coordinates())
        if refine_every > 0 or not start.given():
            sampler.open(s, a, q, plan.coordinates(), seed, where)
        if not start.given():
            n_points = q[unsafe_offset=I_POINTS]
            if n_points < 1:
                raise _wrong(where, "n_collocation must be at least 1, got " + String(n_points))
            points = sampler.take(s, n_points)
    var asked = 0  # the batch asked for; 0: every row
    if q[unsafe_offset=I_BATCH_GIVEN] != 0:
        asked = q[unsafe_offset=I_BATCH]
        if asked < 1:
            raise _wrong(where, "batch_size must be None or at least 1, got " + String(asked))
    var ints: List[Int] = [OPT_ADAM, 0, SCHED_CONSTANT, 1]
    var floats: List[Float32] = [rate, Float32(0), Float32(0.9), Float32(0.999), Float32(1e-8), Float32(0), Float32(0), Float32(0)]
    var adam = s.optimizer(ints, floats)
    var losses = List[Float32](length=epochs, fill=Float32(0))
    var loss = _Loss()
    var done = 0
    var turn = 0
    # (lane w1446: the BACK instance's rounds and where each begins; two empty lists a fit)
    var back_marks = List[FitState]()
    var back_rounds = List[FitRound]()
    while done < epochs:  # driver-loop: over the rounds between two refinements
        var steps = min(refine_every if refine_every > 0 else epochs, epochs - done)
        var rows = n_functions if plan.operator() else n_points
        var batch = min(asked, rows) if asked > 0 else rows
        # AN EPOCH WHOSE LAST BATCH IS SHORT. An operator's batches are of functions, which its graph reads any number of. A field's graph is
        # of ONE number of points (program_jvp keeps the captured one), so the epoch is filled up to whole batches with the first points
        # again, under the mark 0: the order is drawn over all of them, each step's loss is the mean over its rows marked 1, and every
        # point counts once an epoch. Fewer than a batch are filled in, so no step is without a marked row.
        var filled = 0 if plan.operator() else (batch - rows % batch) % batch
        var fed = points
        var marks = 0
        if filled > 0:
            var again: List[Int] = [points, _first_rows(s, points, filled)]
            var down: List[Int] = [0]
            fed = network_held(s, s.op(OPS_CONCAT, again, down, List[Float32]()))
            var sides: List[Int] = [_const(s, rows, 1, Float32(1)), _const(s, filled, 1, Float32(0))]
            marks = network_held(s, s.op(OPS_CONCAT, sides, down, List[Float32]()))
            s.free(again[1])
            s.free(sides[0])
            s.free(sides[1])
            rows += filled
        # (an operator's loss reads the collocation points as they are; a field's graph is of a batch's size)
        comptime if BACK:
            # lane w1446: a loss of its own a round, and none dropped: each is read again when its round is transposed (the call's
            # session gives everything back when it closes)
            loss = _captured(s, plan, equation, ws, functions, points, at, batch, filled > 0, residual_weight, condition_weight, where)
            keep_training(s, loss.program, loss.trained)
        else:
            if loss.program == 0 or loss.rows != batch or loss.marked != (filled > 0) or plan.operator():
                loss.drop(s)
                loss = _captured(s, plan, equation, ws, functions, points, at, batch, filled > 0, residual_weight, condition_weight,
                                 where)
                keep_training(s, loss.program, loss.trained)
        var srcs = List[CastIn]()
        var shapes = List[ShapeN]()
        if plan.operator():
            srcs.append(CastIn.f32_c(s.owned[s._slot(functions)], rows, plan.branch[0]))
            shapes.append(ShapeN.matrix(rows, plan.branch[0]))
            if at.rows > 0:
                srcs.append(CastIn.f32_c(s.owned[s._slot(at.y)], rows, at.rows))
                shapes.append(ShapeN.matrix(rows, at.rows))
        else:
            srcs.append(CastIn.f32_c(s.owned[s._slot(fed)], rows, plan.coordinates()))
            shapes.append(ShapeN.matrix(rows, plan.coordinates()))
            if filled > 0:
                srcs.append(CastIn.f32_c(s.owned[s._slot(marks)], rows, 1))
                shapes.append(ShapeN.matrix(rows, 1))
        comptime if E.IS_DEVICE:
            fit_refused(s, loss.program, shapes, batch)
        comptime if BACK:
            # lane w1446: the round as its transpose will run it again, and where it begins; it is run here only where a refinement
            # follows, which reads the weights it leaves. Its points and marks are not given up
            back_marks.append(fit_mark(s, adam, loss.trained))
            back_rounds.append(FitRound(loss.program, srcs.copy(), shapes.copy(), adam, loss.trained.copy(), steps, batch, batch < rows,
                                        (seed ^ _ORDER_KEY) + UInt64(turn)))
            if done + steps < epochs:
                _ = train_program_control(
                    s, loss.program, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1), adam, loss.trained, steps, batch,
                    batch < rows, (seed ^ _ORDER_KEY) + UInt64(turn), FP(unsafe_from_address=Int(losses.unsafe_ptr()) + 4 * done),
                    0, 0, device_srcs=True)
        else:
            _ = train_program_control(
                s, loss.program, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1), adam, loss.trained, steps, batch, batch < rows,
                (seed ^ _ORDER_KEY) + UInt64(turn), FP(unsafe_from_address=Int(losses.unsafe_ptr()) + 4 * done), 0, 0,
                device_srcs=True)
            if filled > 0:
                s.free(fed)
                s.free(marks)
        s.reset()
        done += steps
        turn += 1
        if refine_every > 0 and done < epochs:
            points = _refined(s, plan, equation[0], ws, functions, points, sampler, candidates, refine_count, where, BACK)
            n_points += refine_count
    if not host_all_finite_list(losses):
        raise _wrong(where, "the loss is not finite: a smaller learning_rate, or an equation whose residual is finite at every point")
    var there = _given_there(a, q)
    var answers = LentAnswers(there)
    var total = plan.count + plan.coefficients
    comptime if BACK:
        # the gradient in the last weights, a row a weights' array; what else is asked; the rounds backward
        var up = _floats(a, q, N_GRAD, "grad_out", where)
        if not up.given() or up.rank() != 1 or up.dims[0] != total:
            raise _wrong(where, "grad_out has the shape of the weights network_fit answers, (" + String(total) + ",), got "
                         + fn_shape_text(up.dims))
        var adj = FitAdjoint()
        for k in range(len(ws)):  # driver-loop: over the weights' arrays
            adj.handles.append(ws[k])
            adj.lam.append(_lent(s, up, plan.slots[k].offset if k < len(plan.slots) else plan.count, 1, s.shape_nd(ws[k]).count()))
            adj.mu.append(0)
            adj.nu.append(0)
        var asked_of: List[Int] = [at.x, 0 if plan.operator() else at.y, at.weight]
        for k in range(3):  # small-loop(x, a field's y, sample_weight: the tensors a loss reads whole)
            if at.rows > 0 and asked_of[k] != 0:
                adj.others.append(asked_of[k])
                adj.bars.append(fit_row_zero(s, s.shape_nd(asked_of[k]).count()))
            else:
                asked_of[k] = 0
        adj.rate = fit_row_zero(s, 1)
        # (an operator's arrays are its functions and, where conditions are given, their rows of y: the gradient in each's rows)
        var inputs_bar = List[Int]()
        if plan.operator():
            inputs_bar.append(fit_row_zero(s, n_functions * plan.branch[0]))
            if at.rows > 0:
                inputs_bar.append(fit_row_zero(s, n_functions * at.rows))
        for back in range(len(back_rounds)):  # driver-loop: over the rounds, last first
            var turned = len(back_rounds) - 1 - back
            if back > 0:
                fit_restore(s, adam, back_rounds[turned].parameters, back_marks[turned])
            fit_transposed(s, back_rounds[turned], adj, inputs_bar, where)
        var fields = FnResult([String("grad_weights"), String("grad_x"), String("grad_y"), String("grad_sample_weight"),
                               String("grad_functions"), String("grad_learning_rate")],
                              [FN_F32, FN_F32, FN_F32, FN_F32, FN_F32, FN_F32])
        _landed_weights(s, plan, adj.lam, answers.alloc(fields, 0, [total]), there)
        var at_bar = 0  # (the next of `adj.bars`)
        for k in range(3):  # small-loop(x, a field's y, sample_weight)
            if asked_of[k] != 0:
                var given_k = _array(a, q, N_X if k == 0 else (N_Y if k == 1 else N_SAMPLE_WEIGHT))
                _landed(s, adj.bars[at_bar], answers.alloc(fields, 1 + k, given_k.dims), there)
                at_bar += 1
        if plan.operator():
            _landed(s, inputs_bar[0], answers.alloc(fields, 4, given.dims), there)
            if at.rows > 0:
                _landed(s, inputs_bar[1], answers.alloc(fields, 2, _array(a, q, N_Y).dims), there)
        _landed(s, adj.rate, answers.alloc(fields, 5, [1]), there)
        s.ex.sync()
        answers.give(fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
    else:
        # the answers
        var fields = _fields()
        _landed_weights(s, plan, ws, answers.alloc(fields, 0, [total]), there)
        var curve = FnF32Ptr(unsafe_from_address=fields.alloc(1, [epochs]))
        for k in range(epochs):  # PACK: the loss of each epoch
            curve[unsafe_offset=k] = losses[k]
        var points_at = answers.alloc(fields, 2, [n_points, plan.coordinates()])
        if n_points > 0:
            _landed(s, points, points_at, there)
        var found = answers.alloc(fields, 3, [plan.coefficients])
        if plan.coefficients > 0:
            _landed(s, ws[len(plan.slots)], found, there)
        s.ex.sync()
        answers.give(fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def _given_there(a: FnIntPtr, q: FnIntPtr) -> Bool:
    """Whether an array of the call lies on the device: its answers stay there then."""
    for k in range(NETWORK_ADDRESSES):  # small-loop(the call's arrays)
        if a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=10 * k]):
            return True
    return False


# ---------------------------------------------------------------- network_evaluate and its gradient
def network_pullback(forward: OpsProgram, where: String) raises -> OpsProgram:
    """The pullback of `forward` in every input. Of the operations autograd/program_derive.mojo has a rule for in nodes, and of a program that
    calls the library, by `program_vjp`; a program with any other of the session's operations by the form that function gives the latter, one
    operation that replays the program and pulls back through its graph (autograd/program_pull.mojo), which refuses by its name an operation
    that has no recorded rule."""
    try:
        return program_vjp(forward, List[Int](), False, where)
    except:
        var every = List[Int]()
        for k in range(forward.n_in):  # small-loop(the program's inputs)
            every.append(k)
        return _vjp_by_pull(forward, every, False, where)


def network_evaluate_call[E: Exec & Movable & Deinitable, BACK: Bool](
    mut s: OpsSession[E], loaded: Int, a: FnIntPtr, q: FnIntPtr, result: Int,
) raises:
    var where = String("mojolearn.neuralops.network_evaluate_backward") if BACK else String("mojolearn.neuralops.network_evaluate")
    var plan = _plan(a, q, where)
    var weights = _floats(a, q, N_WEIGHTS, "weights", where)
    _weights_shape(plan, weights, where)
    var x = _floats(a, q, N_X, "x", where)
    _matrix(x, plan.coordinates(), "x", "(points, " + String(plan.coordinates()) + ")", where)
    var given = _floats(a, q, N_FUNCTIONS, "functions", where)
    if given.given() != plan.operator():
        raise _wrong(where, "functions, (functions, sensors), is given with layer_sizes_branch and not without")
    var points = _lent(s, x, 0, x.dims[0], plan.coordinates())
    var functions = 0
    if plan.operator():
        _matrix(given, plan.branch[0], "functions", "(functions, " + String(plan.branch[0]) + ")", where)
        functions = _lent(s, given, 0, given.dims[0], plan.branch[0])
    var ws = _leaves(s, plan, weights)
    var of_residual = q[unsafe_offset=I_QUANTITY] == 1
    var values = network_values(s, plan, ws, functions, points, List[Bool](length=len(plan.orders), fill=of_residual), where)
    var h = values.value
    if of_residual:
        if loaded == 0:
            raise _wrong(where, "quantity='residual' needs the equation: residual must be given")
        var equation = s.program(loaded)
        network_residual_admit(plan, equation, where)
        h = network_residual(s, plan, equation, ws, functions, points, values, where)
    var shape = s.shape_nd(h)
    var there = _given_there(a, q)
    var answers = LentAnswers(there)
    comptime if BACK:
        var up = _floats(a, q, N_GRAD, "grad_out", where)
        if not up.given() or up.rank() != 2 or up.dims[0] != shape.d[0] or up.dims[1] != shape.d[1]:
            raise _wrong(where, "grad_out has the shape of network_evaluate's answer, (" + String(shape.d[0]) + ", " + String(shape.d[1])
                         + "), got " + fn_shape_text(up.dims))
        var ins = ws.copy()
        ins.append(points)
        if plan.operator():
            ins.append(functions)
        var outs: List[Int] = [h]
        var forward = s.program(s.capture(ins, outs))
        var back = network_pullback(forward, where)
        var feeds = ins.copy()
        feeds.append(_lent(s, up, 0, shape.d[0], shape.d[1]))
        var grads = network_inlined(s, back, feeds)
        var fields = FnResult([String("grad_weights"), String("grad_x"), String("grad_functions")], [FN_F32, FN_F32, FN_F32])
        _landed_weights(s, plan, grads, answers.alloc(fields, 0, [weights.dims[0]]), there)
        _landed(s, grads[len(ws)], answers.alloc(fields, 1, x.dims), there)
        if plan.operator():
            _landed(s, grads[len(ws) + 1], answers.alloc(fields, 2, given.dims), there)
        s.ex.sync()
        answers.give(fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
    else:
        var fields = FnResult([String("out")], [FN_F32])
        _landed(s, h, answers.alloc(fields, 0, [shape.d[0], shape.d[1]]), there)
        s.ex.sync()
        answers.give(fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()

