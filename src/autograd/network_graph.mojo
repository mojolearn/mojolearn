# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRAPHS OF neuralops.network_* (lane S7, 2027-01-01; autograd/network_fit.mojo has the calls): a network of coordinates, its
derivatives and an equation's residual, as operations of a Session.

  a field      u(x) = N(x): dense layers with an activation between them, x (points, coordinates), u (points, outputs)
  an operator  G(a)(x) = B(a) T(x)' + b (DeepONet, Lu et al. 2021): a (functions, sensors), G (functions, points); the branch B ends
               in a linear layer, the trunk T in an activation, b is one number

THE DERIVATIVES in the coordinates are taken of the network's captured program by autograd/program_derive.mojo `program_jvp`, one
pushforward an order, along the unit vector of its coordinate: a row of the answer depends on its own point alone, so one tangent serves
every point. An operator's are B(a) (d T(x))': the trunk alone is derived. No rule is written here.

THE RESIDUAL is a saved program over [a,] x, the values, the asked derivatives in their order [, the coefficients]; its nodes are run as
the session's own operations (`network_inlined`), so a capture holds one graph and the fit's graph passes see all of it.

THE WEIGHTS are one run of float32 numbers (`NetworkPlan.slots`): of each layer the weight, (inputs, outputs), then the bias; the
branch's layers, the trunk's, b; then the coefficients of the equation that are fitted with them.

CARE: everything here is done once a graph is built: once a call, and in a fit once again after a refinement whose batch has another
size. The loops are over layers, derivatives and a program's nodes. State: none. Unsafe memory operations: none."""
from autograd.ops_api import (
    OPS_ADD, OPS_LINEAR, OPS_MATMUL, OPS_MUL, OPS_SILU, OPS_SIN, OPS_TANH, OPS_TRANSPOSE, OpsSession,
)
from autograd.program import OpsProgram
from autograd.program_derive import program_jvp
from autograd.scvi_model import _const, _dev_tensor, _op1, _op2
from core.cast_in import CastIn
from autograd.rankn import ShapeN
from sequence.exec_trait import Exec


struct NetworkSlot(Copyable, Movable):
    """One array of the weights' run."""
    var offset: Int
    var rows: Int
    var cols: Int
    var fan_in: Int  # 0: it begins at 0

    def __init__(out self, offset: Int, rows: Int, cols: Int, fan_in: Int):
        self.offset = offset
        self.rows = rows
        self.cols = cols
        self.fan_in = fan_in


struct NetworkPlan(Movable):
    """The sizes of a network, its activation, and the derivatives its equation reads."""
    var trunk: List[Int]
    var branch: List[Int]  # empty: a field
    var activation: Int    # the session's operation
    var orders: List[List[Int]]
    var slots: List[NetworkSlot]
    var count: Int         # of the network's own weights
    var coefficients: Int

    def __init__(out self, var trunk: List[Int], var branch: List[Int], activation: Int, var orders: List[List[Int]]):
        self.trunk = trunk^
        self.branch = branch^
        self.activation = OPS_SIN if activation == 1 else (OPS_SILU if activation == 2 else OPS_TANH)
        self.orders = orders^
        self.slots = List[NetworkSlot]()
        self.count = 0
        self.coefficients = 0
        for net in range(2):  # small-loop(the branch, then the trunk)
            var layers = len(self.branch) - 1 if net == 0 else len(self.trunk) - 1
            for l in range(layers):  # small-loop(the net's layers)
                var fan_in = self.branch[l] if net == 0 else self.trunk[l]
                var wide = self.branch[l + 1] if net == 0 else self.trunk[l + 1]
                self.slots.append(NetworkSlot(self.count, fan_in, wide, fan_in))
                self.count += fan_in * wide
                self.slots.append(NetworkSlot(self.count, 1, wide, fan_in))
                self.count += wide
        if len(self.branch) > 0:
            self.slots.append(NetworkSlot(self.count, 1, 1, 0))
            self.count += 1

    def operator(self) -> Bool:
        return len(self.branch) > 0

    def coordinates(self) -> Int:
        return self.trunk[0]

    def outputs(self) -> Int:
        """The values at one point: of a field its outputs; an operator answers one number."""
        return 1 if self.operator() else self.trunk[len(self.trunk) - 1]


def network_held[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int) raises -> Int:
    """A tensor of the session's own with the words of the computed matrix `h`: it outlives the next reset."""
    var shape = s.shape_nd(h)
    var t = s.tensor(h)
    var at = s.tape.value_of(s.ex, t)
    return _dev_tensor(s, at, shape.d[0], shape.d[1])


def network_row[E: Exec & Movable & Deinitable](mut s: OpsSession[E], values: List[Float32]) raises -> Int:
    """(1, n) numbers of the host as a tensor."""
    var held = values.copy()
    var h = s.upload_nd(CastIn.f32_c(Int(held.unsafe_ptr()), 1, len(held)), ShapeN.matrix(1, len(held)), False)
    s.ex.sync()  # (the words are on the device before the list goes)
    _ = len(held)
    return h


def _layers[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], plan: NetworkPlan, sizes: List[Int], ws: List[Int], first: Int, x: Int, bent_last: Bool,
) raises -> Int:
    """The dense layers whose first weight is slot `first`, on x."""
    var h = x
    var layers = len(sizes) - 1
    for l in range(layers):  # driver-loop: over the net's layers
        var hs: List[Int] = [h, ws[first + 2 * l], ws[first + 2 * l + 1]]
        var ints: List[Int] = [0]
        h = s.op(OPS_LINEAR, hs, ints, List[Float32]())
        if bent_last or l < layers - 1:
            h = _op1(s, plan.activation, h)
    return h


def network_inlined[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, feeds: List[Int],
) raises -> List[Int]:
    """The outputs of program p, whose parameters are tensors of this session, on the tensors `feeds`: its nodes run as the session's own
    operations."""
    var made = List[Int](capacity=p.n_nodes())
    for k in range(p.n_nodes()):  # driver-loop: over the program's operations
        var hs = List[Int]()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a node's operands)
            var at = p.args[j]
            hs.append(p.params[-at - 1] if at < 0 else (feeds[at] if at < p.n_in else made[at - p.n_in]))
        var ints = List[Int]()
        for j in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(a node's integer words)
            ints.append(p.ints[j])
        var fs = List[Float32]()
        for j in range(p.f_at[k], p.f_at[k + 1]):  # small-loop(a node's float words)
            fs.append(p.fs[j])
        made.append(s.op(p.code[k], hs, ints, fs))
    var outs = List[Int]()
    for o in range(len(p.outs)):  # small-loop(the program's outputs)
        var at = p.outs[o]
        outs.append(p.params[-at - 1] if at < 0 else (feeds[at] if at < p.n_in else made[at - p.n_in]))
    return outs^


struct NetworkValues(Movable):
    """What a network answers at a set of points: its values and the plan's derivatives; `temps`: the unit vectors the graph reads, the
    session's own tensors, to be freed with the graph."""
    var value: Int
    var derivatives: List[Int]
    var temps: List[Int]

    def __init__(out self):
        self.value = 0
        self.derivatives = List[Int]()
        self.temps = List[Int]()


def network_values[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], plan: NetworkPlan, ws: List[Int], a: Int, x: Int, asked: List[Bool], where: String,
) raises -> NetworkValues:
    """The values at the points x (an uploaded tensor), of the functions `a` for an operator, and the derivatives `asked`, one Bool each
    of the plan's (0 in the place of one not asked)."""
    var made = NetworkValues()
    var first = 2 * (len(plan.branch) - 1) if plan.operator() else 0
    var net = _layers(s, plan, plan.trunk, ws, first, x, plan.operator())
    var branch = 0
    made.value = net
    if plan.operator():
        branch = _layers(s, plan, plan.branch, ws, 0, a, False)
        made.value = _op2(s, OPS_ADD, _op2(s, OPS_MATMUL, branch, _op1(s, OPS_TRANSPOSE, net)), ws[len(plan.slots) - 1])
    var any = False
    for k in range(len(asked)):  # small-loop(the derivatives)
        any = any or asked[k]
    if not any:
        made.derivatives = List[Int](length=len(asked), fill=0)
        return made^
    var ins: List[Int] = [x]
    var outs: List[Int] = [net]
    var pid = s.capture(ins, outs)
    var program = s.program(pid)
    s.program_free(pid)
    var points = s.shape_nd(x).d[0]
    var d = plan.coordinates()
    var units = List[Int](length=d, fill=0)
    var of: List[Int] = [0]
    for k in range(len(asked)):  # driver-loop: over the derivatives
        if not asked[k]:
            made.derivatives.append(0)
            continue
        var derived = program.copy()
        var feeds: List[Int] = [x]
        for j in range(len(plan.orders[k])):  # small-loop(the order of the derivative)
            var axis = plan.orders[k][j]
            if units[axis] == 0:
                var row = List[Float32](length=d, fill=Float32(0))
                row[axis] = Float32(1)
                var one = network_row(s, row)
                var flat = _const(s, points, d, Float32(0))
                units[axis] = network_held(s, _op2(s, OPS_ADD, flat, one))
                made.temps.append(one)
                made.temps.append(flat)
                made.temps.append(units[axis])
            derived = program_jvp(derived, of, where, False)
            feeds.append(units[axis])
        var slope = network_inlined(s, derived, feeds)[0]
        if plan.operator():
            slope = _op2(s, OPS_MATMUL, branch, _op1(s, OPS_TRANSPOSE, slope))
        made.derivatives.append(slope)
    return made^


def network_residual_admit(plan: NetworkPlan, p: OpsProgram, where: String) raises:
    """Whether p is an equation of the plan's network: its inputs, in the order of the module note, and their widths."""
    var wanted = (3 if plan.operator() else 2) + len(plan.orders) + (1 if plan.coefficients > 0 else 0)
    if p.n_in != wanted or len(p.outs) != 1:
        raise Error("ValueError: " + where + ": the residual's program must take " + String(wanted) + " inputs, "
                    + ("the functions, " if plan.operator() else "") + "the points, the values, the " + String(len(plan.orders))
                    + " derivatives" + (" and the coefficients" if plan.coefficients > 0 else "") + ", and answer one matrix; it takes "
                    + String(p.n_in) + " and answers " + String(len(p.outs)))
    for k in range(p.n_in):  # small-loop(the program's inputs)
        var width = plan.outputs()
        if plan.operator():
            # (the values and the derivatives have a column a point: any count)
            width = plan.branch[0] if k == 0 else (plan.coordinates() if k == 1 else 0)
        elif k == 0:
            width = plan.coordinates()
        if plan.coefficients > 0 and k == p.n_in - 1:
            width = plan.coefficients
        if p.in_shapes[k].ndim != 2 or (width > 0 and p.in_shapes[k].d[1] != width):
            raise Error("ValueError: " + where + ": input " + String(k) + " of the residual's program must be a matrix"
                        + (" of " + String(width) + " columns" if width > 0 else String("")))


def network_residual[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], plan: NetworkPlan, p: OpsProgram, ws: List[Int], a: Int, x: Int, values: NetworkValues, where: String,
) raises -> Int:
    """The residual at the points of `values`: a row a point of a field, (functions, points) of an operator."""
    var feeds = List[Int]()
    if plan.operator():
        feeds.append(a)
    feeds.append(x)
    feeds.append(values.value)
    for k in range(len(values.derivatives)):  # small-loop(the derivatives)
        feeds.append(values.derivatives[k])
    if plan.coefficients > 0:
        feeds.append(ws[len(plan.slots)])
    var r = network_inlined(s, p, feeds)[0]
    var given = s.shape_nd(r)
    var like = s.shape_nd(values.value)
    if given.ndim != 2 or given.d[0] != like.d[0] or (plan.operator() and given.d[1] != like.d[1]):
        raise Error("ValueError: " + where + ": the residual's program must answer "
                    + ("a number for each function and point, (functions, points)" if plan.operator() else "a row for each point"))
    return r


def network_square[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int) raises -> Int:
    return _op2(s, OPS_MUL, h, h)
