# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""neuralops.pino_init / _fit / _evaluate / _evaluate_backward (audit lane S7a, 2027-01-01): the calls behind PINO, a Fourier neural
operator fitted to an equation (Li et al. 2021, Physics-Informed Neural Operator for Learning Partial Differential Equations), by the same
pieces as PINN and DeepONet (autograd/network_fit.mojo): the loss is captured as a program and handed to Program.fit's loop with Adam,

  residual_weight mean(r^2) + condition_weight mean(w (u - y)^2)

u what the operator answers for the functions x on the grid, r what the residual's program answers of x and u, y the solutions that are known,
w a weight a function (0 where its solution is not known).

THE OPERATOR is nn.FNO's: its layers are autograd/fno_layers.mojo's list, each here as the session's own operation (a pointwise map a
convolution of width 1, the spectral convolution the public function neuralops.spectral_conv1d / 2d / 3d as a node, whose gradient is its
registered rule). No kernel and no rule is written here. THE WEIGHTS are one run of numbers in the order and the layouts of nn.FNO's own.

THE EQUATION takes the functions' values and the operator's on the whole grid, so its derivatives are the caller's to write, by
differences of neighbours or by the Fourier transform: nothing is derived in the coordinates, and the graph reads any number of functions.

CARE (loops): over epochs, minibatches and operations: Program.fit's; here over the layers and the weights' arrays, once a graph. State:
none. Unsafe memory operations: the addresses a call lends, as autograd/network_fit.mojo's."""
from autograd.epoch_schedule import SCHED_CONSTANT
from autograd.fno_layers import (
    FNO_ADD, FNO_FROM, FNO_GATE, FNO_GELU, FNO_MAP, FNO_SPECTRAL, FnoLayer, fno_kept, fno_layers, fno_mlp_channels,
)
from autograd.function_node import OPS_FUNCTION, fn_node_words
from autograd.model_ops import OP_AGM_INIT_UNIFORM
from autograd.network_fit import (
    _array, _floats, _given_there, _landed, _mean_square, _seed, _seed_words, _whole, _wrong, first_kept, first_landed, landed_run,
    network_pullback,
)
from autograd.network_fit_words import (
    F_CONDITION_WEIGHT, F_EXPANSION, F_LIFTING, F_PROJECTION, F_RATE, F_RESIDUAL_WEIGHT, I_BATCH, I_BATCH_GIVEN, I_BLOCKS, I_CHANNEL_MLP,
    I_EPOCHS, I_FNO_SKIP, I_HIDDEN, I_IN_CHANNELS, I_MLP_SKIP, I_OUT_CHANNELS, I_QUANTITY, N_COEFFICIENTS, N_GRAD, N_LAYERS,
    N_SAMPLE_WEIGHT, N_WEIGHTS, N_X, N_Y,
)
from autograd.network_graph import network_inlined
from autograd.ops_api import OPS_ADD, OPS_GELU, OPS_RESHAPE_N, OPS_SUB, OpsSession
from autograd.program import OpsProgram
# lane w1446: the gradient of a fit (pino_fit_backward): the steps' transpose is the engine's
from autograd.program_fit_back import FitAdjoint, FitRound, fit_row_zero, fit_transposed
from autograd.program_kept import fit_refused, keep_training
from autograd.program_runtime import train_program_control
from autograd.rankn import ShapeN
from autograd.scvi_model import _op2
from autograd.session_ops_conv import OPS_CONV1D, OPS_CONV2D_ND, OPS_CONV3D
from checks.numerics import identical_div, identical_sqrt
from core.cast_in import CastIn
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.fn_entry_kit import FN_F32, FnArray, FnF32Ptr, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from core.host_finite_scan import host_all_finite_list
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_COPY, OP_FILL, OPT_ADAM


struct _Slot(Copyable, Movable):
    """One array of the weights' run."""
    var offset: Int
    var dims: List[Int]
    var bound: Float32  # it starts uniform in (-bound, bound); 0: at 1

    def __init__(out self, offset: Int, var dims: List[Int], bound: Float32):
        self.offset = offset
        self.dims = dims^
        self.bound = bound


struct PinoPlan(Movable):
    """The operator of a call."""
    var layers: List[FnoLayer]
    var modes: List[Int]  # an axis each, kept of one sign
    var inputs: Int
    var outputs: Int
    var slots: List[_Slot]
    var count: Int         # of the operator's own weights
    var coefficients: Int

    def __init__(out self, var layers: List[FnoLayer], var modes: List[Int], inputs: Int, outputs: Int):
        self.layers = layers^
        self.modes = modes^
        self.inputs = inputs
        self.outputs = outputs
        self.slots = List[_Slot]()
        self.count = 0
        self.coefficients = 0

    def put(mut self, var dims: List[Int], bound: Float32):
        """One more array behind the others."""
        var words = 1
        for k in range(len(dims)):  # small-loop(an array's axes)
            words *= dims[k]
        self.slots.append(_Slot(self.count, dims^, bound))
        self.count += words


def _plan(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, where: String) raises -> PinoPlan:
    """The operator the call names, and where each of its weights lies."""
    var n_modes = _whole(a, q, N_LAYERS)
    var axes = len(n_modes)
    if axes < 1 or axes > 3:
        raise _wrong(where, "n_modes must hold 1 to 3 numbers, one for each axis of the grid, got " + String(axes))
    var modes = List[Int]()
    for k in range(axes):  # small-loop(at most three axes)
        var last = k == axes - 1
        if n_modes[k] < 1 or n_modes[k] > 1 << 20 or (not last and n_modes[k] % 2 != 0):
            raise _wrong(where, "n_modes must be at least 1, and even along every axis before the last, got " + String(n_modes[k]))
        modes.append(fno_kept(n_modes[k], last))
    var sizes: List[Int] = [q[unsafe_offset=I_IN_CHANNELS], q[unsafe_offset=I_OUT_CHANNELS], q[unsafe_offset=I_HIDDEN],
                            q[unsafe_offset=I_BLOCKS]]
    for k in range(4):  # small-loop(the four counts)
        if sizes[k] < 1 or sizes[k] > 1 << 20:
            raise _wrong(where, "in_channels, out_channels, hidden_channels and n_layers must be from 1 to 1048576, got " + String(sizes[k]))
    var hidden = sizes[2]
    var ratios: List[Float64] = [f[unsafe_offset=F_LIFTING], f[unsafe_offset=F_PROJECTION], f[unsafe_offset=F_EXPANSION]]
    for k in range(3):  # small-loop(the three ratios)
        if not (ratios[k] >= 0.0 and ratios[k] <= 1048576.0):
            raise _wrong(where, "lifting_channel_ratio, projection_channel_ratio and channel_mlp_expansion must be from 0 to 1048576")
    var mlp = 0
    if q[unsafe_offset=I_CHANNEL_MLP] != 0:
        if ratios[2] == 0.0:
            raise _wrong(where, "channel_mlp_expansion must be above 0")
        mlp = fno_mlp_channels(ratios[2], hidden)
    var plan = PinoPlan(
        fno_layers(sizes[0], sizes[1], hidden, sizes[3], Int(ratios[0] * Float64(hidden)), Int(ratios[1] * Float64(hidden)), mlp,
                   q[unsafe_offset=I_FNO_SKIP], q[unsafe_offset=I_MLP_SKIP]),
        modes^, sizes[0], sizes[1])
    for l in range(len(plan.layers)):  # driver-loop: over the layers (model structure, no data)
        var kind = plan.layers[l].kind
        var fin = plan.layers[l].inputs
        var fout = plan.layers[l].outputs
        if kind == FNO_MAP or kind == FNO_GATE:
            var dims: List[Int] = [fout, fin if kind == FNO_MAP else 1]
            for _ in range(axes):  # small-loop(at most three axes)
                dims.append(1)
            var bound = Float32(1) / identical_sqrt(Float32(fin))
            plan.put(dims^, bound if kind == FNO_MAP else Float32(0))
            if kind == FNO_MAP:
                var bias: List[Int] = [fout]
                plan.put(bias^, bound)
        elif kind == FNO_SPECTRAL:
            var dims: List[Int] = [fin, fout]
            for k in range(axes):  # small-loop(at most three axes)
                dims.append(plan.modes[k] if k == axes - 1 else 2 * plan.modes[k])
            dims.append(2)
            plan.put(dims^, identical_div(Float32(1), Float32(fin * fout)))
    return plan^


def _weighed(mut plan: PinoPlan, weights: FnArray, where: String) raises:
    """What the run of weights holds behind the operator's own: the equation's coefficients."""
    if not weights.given() or weights.rank() != 1 or weights.dims[0] < plan.count:
        raise _wrong(where, "weights must hold the operator's " + String(plan.count)
                     + " numbers and then the equation's coefficients, got shape " + fn_shape_text(weights.dims))
    plan.coefficients = weights.dims[0] - plan.count


# ---------------------------------------------------------------- tensors
def _placed[E: Exec & Movable & Deinitable](mut s: OpsSession[E], src: FP, shape: ShapeN) raises -> Int:
    """A tensor of the session's own with a copy of the executor's words at `src`."""
    var n = shape.count()
    var buf = s.ex.alloc(n)
    var c = Args()
    c.p0 = src
    c.p1 = buf
    s.ex.launch[OP_COPY](c, n)
    return s.own_words(buf, shape, False)


def _lent_nd[E: Exec & Movable & Deinitable](mut s: OpsSession[E], given: FnArray, offset: Int, dims: List[Int]) raises -> Int:
    """The words of a lent array from element `offset` on, in the shape `dims`, as a tensor of the session's own."""
    var shape = ShapeN.of(dims)
    var address = given.address + 4 * offset
    if on_device(given.dtype):
        return _placed(s, FP(unsafe_from_address=address), shape)
    return s.upload_nd(CastIn.f32_c(address, dims[0], shape.count() // dims[0]), shape, False)


def _leaves[E: Exec & Movable & Deinitable](mut s: OpsSession[E], plan: PinoPlan, weights: FnArray) raises -> List[Int]:
    """The weights' arrays, then the coefficients as one row where there are any."""
    var ws = List[Int]()
    for k in range(len(plan.slots)):  # driver-loop: over the weights' arrays
        ws.append(_lent_nd(s, weights, plan.slots[k].offset, plan.slots[k].dims))
    if plan.coefficients > 0:
        ws.append(_lent_nd(s, weights, plan.count, [1, plan.coefficients]))
    return ws^


def _landed_all[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], plan: PinoPlan, hs: List[Int], address: Int, there: Bool,
) raises:
    """Arrays of the weights' shapes, and the coefficients where there are any, as their one run."""
    var offsets = List[Int]()
    for k in range(len(plan.slots)):  # driver-loop: over the weights' arrays
        offsets.append(plan.slots[k].offset)
    if plan.coefficients > 0:
        offsets.append(plan.count)
    landed_run(s, hs, offsets, address, there)


# ---------------------------------------------------------------- the graph
def _answered[E: Exec & Movable & Deinitable](mut s: OpsSession[E], plan: PinoPlan, ws: List[Int], x: Int) raises -> Int:
    """What the operator answers for the functions x, (functions, in_channels, *grid)."""
    var axes = len(plan.modes)
    var code = OPS_CONV1D if axes == 1 else (OPS_CONV2D_ND if axes == 2 else OPS_CONV3D)
    var path = String("neuralops.spectral_conv") + String(axes) + "d"
    var none = List[Float32]()
    var made = List[Int](capacity=len(plan.layers))
    var h = x
    var at = 0  # the next of the weights' arrays
    for l in range(len(plan.layers)):  # driver-loop: over the layers (model structure, no data)
        var kind = plan.layers[l].kind
        if kind == FNO_MAP or kind == FNO_GATE:
            var ints = List[Int]()
            for word in range(3):  # small-loop(stride 1, padding 0, dilation 1 along every axis)
                for _ in range(axes):  # small-loop(at most three axes)
                    ints.append(0 if word == 1 else 1)
            ints.append(1 if kind == FNO_MAP else plan.layers[l].inputs)
            var hs: List[Int] = [h, ws[at]]
            at += 1
            if kind == FNO_MAP:
                hs.append(ws[at])
                at += 1
            h = s.op(code, hs, ints, none)
        elif kind == FNO_SPECTRAL:
            var hs: List[Int] = [h, ws[at]]
            at += 1
            h = s.op(OPS_FUNCTION, hs, fn_node_words(path, String("{\"x\": {\"@input\": 0}, \"weight\": {\"@input\": 1}}")), none)
        elif kind == FNO_GELU:
            var hs: List[Int] = [h]
            var erf: List[Int] = [0]
            h = s.op(OPS_GELU, hs, erf, none)
        elif kind == FNO_FROM:
            h = made[plan.layers[l].source]
        elif kind == FNO_ADD:
            h = _op2(s, OPS_ADD, h, made[plan.layers[l].source])
        made.append(h)
    return h


def _equation_admit(plan: PinoPlan, p: OpsProgram, where: String) raises:
    """Whether p is an equation of the plan's operator: its inputs, in order, and their channels."""
    var wanted = 3 if plan.coefficients > 0 else 2
    if p.n_in != wanted or len(p.outs) != 1:
        raise _wrong(where, "the residual's program must take " + String(wanted) + " inputs, the functions, the operator's answer"
                     + (" and the coefficients" if plan.coefficients > 0 else "") + ", and answer one array; it takes " + String(p.n_in)
                     + " and answers " + String(len(p.outs)))
    var rank = len(plan.modes) + 2
    for k in range(2):  # small-loop(the functions, the answer)
        var channels = plan.inputs if k == 0 else plan.outputs
        if p.in_shapes[k].ndim != rank or p.in_shapes[k].d[1] != channels:
            raise _wrong(where, "input " + String(k) + " of the residual's program must have shape (functions, " + String(channels)
                         + ", *grid), " + String(rank) + " axes")
    if wanted == 3 and (p.in_shapes[2].ndim != 2 or p.in_shapes[2].d[1] != plan.coefficients):
        raise _wrong(where, "input 2 of the residual's program must be a row of the " + String(plan.coefficients) + " coefficients")


def _residual[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], plan: PinoPlan, equation: OpsProgram, ws: List[Int], x: Int, u: Int, where: String,
) raises -> Int:
    """What the equation answers of the functions x and the operator's answer u."""
    var feeds: List[Int] = [x, u]
    if plan.coefficients > 0:
        feeds.append(ws[len(plan.slots)])
    var r = network_inlined(s, equation, feeds)[0]
    var shape = s.shape_nd(r)
    if shape.ndim < 2 or shape.d[0] != s.shape_nd(x).d[0]:
        raise _wrong(where, "the residual's program must answer an array with a row, of one axis or more, for each function")
    return r


def _rows_of[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int) raises -> Int:
    """h with every axis behind the first laid out as one."""
    var rank = s.shape_nd(h).ndim
    if rank == 2:
        return h
    var hs: List[Int] = [h]
    var ints: List[Int] = [1, 1, rank - 1]
    return s.op(OPS_RESHAPE_N, hs, ints, List[Float32]())


def _functions(plan: PinoPlan, given: FnArray, where: String) raises:
    """Whether `given` is functions on a grid that the kept frequencies fit."""
    var axes = len(plan.modes)
    if given.rank() != axes + 2 or given.dims[1] != plan.inputs or given.count() == 0:
        raise _wrong(where, "x must have shape (functions, " + String(plan.inputs) + ", *grid), " + String(axes + 2) + " axes, got "
                     + fn_shape_text(given.dims))
    for k in range(axes):  # small-loop(at most three axes)
        if plan.modes[k] > given.dims[2 + k] // 2:
            raise _wrong(where, "the grid must have at least " + String(2 * plan.modes[k]) + " points along axis " + String(k)
                         + " for n_modes, got " + String(given.dims[2 + k]))


# ---------------------------------------------------------------- pino_init
def pino_init_call[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var where = String("mojolearn.neuralops.pino_init")
    var plan = _plan(a, q, f, where)
    var given = _floats(a, q, N_COEFFICIENTS, "coefficients", where)
    plan.coefficients = given.count() if given.given() else 0
    var seed = _seed(q, where)
    var fields = FnResult([String("weights"), String("losses"), String("coefficients_")], [FN_F32, FN_F32, FN_F32])
    var there = first_kept(a, q)
    var answers = LentAnswers(there)
    var address = answers.alloc(fields, 0, [plan.count + plan.coefficients])
    # (weights that stay are drawn where they stay)
    var run = FP(unsafe_from_address=address) if there else s.ex.alloc(plan.count)
    try:
        for k in range(len(plan.slots)):  # driver-loop: over the weights' arrays
            var words = (plan.slots[k + 1].offset if k + 1 < len(plan.slots) else plan.count) - plan.slots[k].offset
            var u = Args()
            u.p0 = run.unsafe_offset(plan.slots[k].offset)
            if plan.slots[k].bound == Float32(0):
                u.f0 = Float32(1)
                s.ex.launch[OP_FILL](u, words)
                continue
            u.i2 = plan.slots[k].offset
            _seed_words(u, seed)
            u.f0 = plan.slots[k].bound
            s.ex.launch[OP_AGM_INIT_UNIFORM](u, words)
        if not there:
            s.ex.download(FP(unsafe_from_address=address), run, plan.count)
    finally:
        if not there:
            s.ex.free(run)
    _ = fields.alloc(1, [0])
    var found = answers.alloc(fields, 2, [plan.coefficients])
    if there:
        first_landed(s, given, plan.count, plan.coefficients, address, found)
        answers.give(fields)
    else:
        for k in range(plan.coefficients):  # PACK: the equation's coefficients
            var one = FnF32Ptr(unsafe_from_address=given.address)[unsafe_offset=k]
            FnF32Ptr(unsafe_from_address=address)[unsafe_offset=plan.count + k] = one
            FnF32Ptr(unsafe_from_address=found)[unsafe_offset=k] = one
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- pino_fit
def _first[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int, rows: Int) raises -> Int:
    """The first `rows` rows of the tensor h, a tensor of the session's own: what the loss is captured on."""
    var dims = s.shape_nd(h).dims()
    dims[0] = rows
    return _placed(s, FP(unsafe_from_address=s.owned[s._slot(h)]), ShapeN.of(dims))


def pino_fit_call[E: Exec & Movable & Deinitable, BACK: Bool](
    mut s: OpsSession[E], loaded: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int,
) raises:
    """pino_fit; `loaded`: the residual's program in the session.

    BACK (lane w1446): pino_fit_backward, the gradient of a number in the fit's last weights, given as grad_out, in the first weights,
    in x, y, sample_weight and the learning rate: the fit's own arguments and statements up to its steps, which the transpose runs and
    takes backward (autograd/program_fit_back.mojo). The one `comptime if BACK` below is this instance's only difference."""
    var where = String("mojolearn.neuralops.pino_fit_backward") if BACK else String("mojolearn.neuralops.pino_fit")
    var plan = _plan(a, q, f, where)
    var weights = _floats(a, q, N_WEIGHTS, "weights", where)
    _weighed(plan, weights, where)
    var epochs = q[unsafe_offset=I_EPOCHS]
    var residual_weight = Float32(f[unsafe_offset=F_RESIDUAL_WEIGHT])
    var condition_weight = Float32(f[unsafe_offset=F_CONDITION_WEIGHT])
    var rate = Float32(f[unsafe_offset=F_RATE])
    if epochs < 1:
        raise _wrong(where, "epochs must be at least 1, got " + String(epochs))
    if not (rate > Float32(0)) or not (residual_weight >= Float32(0)) or not (condition_weight >= Float32(0)) or not host_all_finite_list(
            [rate, residual_weight, condition_weight]):
        raise _wrong(where, "learning_rate must be positive, residual_weight and condition_weight not negative, all finite")
    if loaded == 0:
        raise _wrong(where, "residual must be given: an operator fitted to solutions alone is nn.FNO, configured and fitted to them")
    var equation = s.program(loaded)
    _equation_admit(plan, equation, where)
    var seed = _seed(q, where)
    # the functions, the solutions that are known, a weight a function
    var x = _floats(a, q, N_X, "x", where)
    _functions(plan, x, where)
    var n = x.dims[0]
    var y = _floats(a, q, N_Y, "y", where)
    var weight = _floats(a, q, N_SAMPLE_WEIGHT, "sample_weight", where)
    var ws = _leaves(s, plan, weights)
    var whole: List[Int] = [_lent_nd(s, x, 0, x.dims)]
    if y.given():
        var wanted = x.dims.copy()
        wanted[1] = plan.outputs
        var same = y.rank() == len(wanted)
        for k in range(len(wanted)):  # small-loop(an array's axes)
            same = same and y.dims[k] == wanted[k]
        if not same:
            raise _wrong(where, "y must have shape " + fn_shape_text(wanted) + ", the solution of each function on the grid, got "
                         + fn_shape_text(y.dims))
        whole.append(_lent_nd(s, y, 0, y.dims))
    if weight.given():
        if not y.given() or weight.count() != n:
            raise _wrong(where, "sample_weight must hold a number for each of the " + String(n) + " functions whose solutions y holds, got shape "
                         + fn_shape_text(weight.dims))
        whole.append(_lent_nd(s, weight, 0, [n, 1]))
    var batch = n
    if q[unsafe_offset=I_BATCH_GIVEN] != 0:
        batch = min(q[unsafe_offset=I_BATCH], n)
        if batch < 1:
            raise _wrong(where, "batch_size must be None or at least 1, got " + String(batch))
    # the loss of one batch, captured
    var ins = List[Int]()
    for k in range(len(whole)):  # small-loop(the functions, the solutions, the weights)
        ins.append(_first(s, whole[k], batch))
    var u = _answered(s, plan, ws, ins[0])
    var loss = _mean_square(s, _rows_of(s, _residual(s, plan, equation, ws, ins[0], u, where)), 0, residual_weight)
    if y.given():
        var missed = _rows_of(s, _op2(s, OPS_SUB, u, ins[1]))
        loss = _op2(s, OPS_ADD, loss, _mean_square(s, missed, ins[2] if weight.given() else 0, condition_weight))
    var outs: List[Int] = [loss]
    var program = s.capture(ins, outs)
    var held = s.program(program).params.copy()
    var trained = List[Int]()
    for k in range(len(ws)):  # driver-loop: over the weights' arrays
        if ws[k] in held:
            trained.append(ws[k])
    keep_training(s, program, trained)
    var srcs = List[CastIn]()
    var shapes = List[ShapeN]()
    for k in range(len(whole)):  # small-loop(the functions, the solutions, the weights)
        var shape = s.shape_nd(whole[k])
        srcs.append(CastIn.f32_c(s.owned[s._slot(whole[k])], n, shape.count() // n))
        shapes.append(shape)
    comptime if E.IS_DEVICE:
        fit_refused(s, program, shapes, batch)
    var ints: List[Int] = [OPT_ADAM, 0, SCHED_CONSTANT, 1]
    var floats: List[Float32] = [rate, Float32(0), Float32(0.9), Float32(0.999), Float32(1e-8), Float32(0), Float32(0), Float32(0)]
    var adam = s.optimizer(ints, floats)
    var there = _given_there(a, q)
    var answers = LentAnswers(there)
    comptime if BACK:
        # the gradient in the last weights, a row a weights' array; a row for each array's gradient; the steps, run and taken backward
        var up = _floats(a, q, N_GRAD, "grad_out", where)
        var every = plan.count + plan.coefficients
        if not up.given() or up.rank() != 1 or up.dims[0] != every:
            raise _wrong(where, "grad_out has the shape of the weights pino_fit answers, (" + String(every) + ",), got "
                         + fn_shape_text(up.dims))
        s.reset()  # (the captured graph's tensors: the transpose keeps none of the session's computed tensors)
        var adj = FitAdjoint()
        for k in range(len(ws)):  # driver-loop: over the weights' arrays
            var words = s.shape_nd(ws[k]).count()
            adj.handles.append(ws[k])
            adj.lam.append(_lent_nd(s, up, plan.slots[k].offset if k < len(plan.slots) else plan.count, [1, words]))
            adj.mu.append(0)
            adj.nu.append(0)
        adj.rate = fit_row_zero(s, 1)
        var inputs_bar = List[Int]()
        for k in range(len(whole)):  # small-loop(the functions, the solutions, the weights)
            inputs_bar.append(fit_row_zero(s, s.shape_nd(whole[k]).count()))
        var fitted = FitRound(program, srcs.copy(), shapes.copy(), adam, trained.copy(), epochs, batch, batch < n, seed)
        fit_transposed(s, fitted, adj, inputs_bar, where)
        var fields = FnResult([String("grad_weights"), String("grad_x"), String("grad_y"), String("grad_sample_weight"),
                               String("grad_learning_rate")], [FN_F32, FN_F32, FN_F32, FN_F32, FN_F32])
        _landed_all(s, plan, adj.lam, answers.alloc(fields, 0, [every]), there)
        _landed(s, inputs_bar[0], answers.alloc(fields, 1, x.dims), there)
        if y.given():
            _landed(s, inputs_bar[1], answers.alloc(fields, 2, y.dims), there)
        if weight.given():
            _landed(s, inputs_bar[2], answers.alloc(fields, 3, weight.dims), there)
        _landed(s, adj.rate, answers.alloc(fields, 4, [1]), there)
        s.ex.sync()
        answers.give(fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
    else:
        var losses = List[Float32](length=epochs, fill=Float32(0))
        _ = train_program_control(
            s, program, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1), adam, trained, epochs, batch, batch < n, seed,
            FP(unsafe_from_address=Int(losses.unsafe_ptr())), 0, 0, device_srcs=True)
        s.reset()
        if not host_all_finite_list(losses):
            raise _wrong(where, "the loss is not finite: a smaller learning_rate, or an equation whose residual is finite at every "
                         + "point")
        # the answers
        var fields = FnResult([String("weights"), String("losses"), String("coefficients_")], [FN_F32, FN_F32, FN_F32])
        _landed_all(s, plan, ws, answers.alloc(fields, 0, [plan.count + plan.coefficients]), there)
        var curve = FnF32Ptr(unsafe_from_address=fields.alloc(1, [epochs]))
        for k in range(epochs):  # PACK: the loss of each epoch
            curve[unsafe_offset=k] = losses[k]
        var found = answers.alloc(fields, 2, [plan.coefficients])
        if plan.coefficients > 0:
            _landed(s, ws[len(plan.slots)], found, there)
        s.ex.sync()
        answers.give(fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- pino_evaluate and its gradient
def pino_evaluate_call[E: Exec & Movable & Deinitable, BACK: Bool](
    mut s: OpsSession[E], loaded: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int,
) raises:
    var where = String("mojolearn.neuralops.pino_evaluate_backward") if BACK else String("mojolearn.neuralops.pino_evaluate")
    var plan = _plan(a, q, f, where)
    var weights = _floats(a, q, N_WEIGHTS, "weights", where)
    _weighed(plan, weights, where)
    var x = _floats(a, q, N_X, "x", where)
    _functions(plan, x, where)
    var ws = _leaves(s, plan, weights)
    var given = _lent_nd(s, x, 0, x.dims)
    var h = _answered(s, plan, ws, given)
    if q[unsafe_offset=I_QUANTITY] == 1:
        if loaded == 0:
            raise _wrong(where, "quantity='residual' needs the equation: residual must be given")
        var equation = s.program(loaded)
        _equation_admit(plan, equation, where)
        h = _residual(s, plan, equation, ws, given, h, where)
    var shape = s.shape_nd(h).dims()
    var there = _given_there(a, q)
    var answers = LentAnswers(there)
    comptime if BACK:
        var up = _array(a, q, N_GRAD)
        var same = up.given() and up.rank() == len(shape)
        for k in range(len(shape)):  # small-loop(an array's axes)
            same = same and up.dims[k] == shape[k]
        if not same:
            raise _wrong(where, "grad_out has the shape of pino_evaluate's answer, " + fn_shape_text(shape) + ", got "
                         + fn_shape_text(up.dims))
        up = _floats(a, q, N_GRAD, "grad_out", where)
        var ins = ws.copy()
        ins.append(given)
        var outs: List[Int] = [h]
        var back = network_pullback(s.program(s.capture(ins, outs)), where)
        var feeds = ins.copy()
        feeds.append(_lent_nd(s, up, 0, shape))
        var grads = network_inlined(s, back, feeds)
        var fields = FnResult([String("grad_weights"), String("grad_x")], [FN_F32, FN_F32])
        _landed_all(s, plan, grads, answers.alloc(fields, 0, [weights.dims[0]]), there)
        _landed(s, grads[len(ws)], answers.alloc(fields, 1, x.dims), there)
        s.ex.sync()
        answers.give(fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
    else:
        var fields = FnResult([String("out")], [FN_F32])
        _landed(s, h, answers.alloc(fields, 0, shape), there)
        s.ex.sync()
        answers.give(fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
