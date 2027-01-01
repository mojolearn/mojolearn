# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NETWORKS: an energy of the state x = [q, p] (or [q, v]) as a multilayer perceptron, N(x) = r . s(W_l s(.. s(W_1 x + b_1) ..) + b_l), and the
programs its training needs, each written here as a plan of the evaluator (usermodel/words.mojo), so that one evaluator serves a network and a
caller's own energy and no derivative of a layer is written twice.

  level 0   E(x; w)                         the energy
  level 1   S(x, d; w) = d . grad_x E       its derivative along d, by the chain rule carried through the layers
  level 2   T(x, d, e, g; w) = e . grad_x S + g . grad_d S = d . E_xx e + g . grad_x E

Their gradients and Hessian products in any of their inputs are the evaluator's sweeps: dS/dw = d/dw (d . grad_x E) is what a Hamiltonian
network's training reads, dT/dw a Lagrangian one's.

`separable`: two networks of half the inputs, V(q) + K(p), V's weights first. `kinetic`: |v|^2 / 2 is added, a unit mass that the network
corrects: the mass matrix of a Lagrangian's first weights is then near 1 and not near 0.

THE WEIGHTS of a network of m inputs, one run of words: W_1 (width, m), b_1, then (width, width) and width for each further layer, then r.

Host, once a call. No state."""
from cde.neural_cells import plan_step
from core.fn_f5_shared import F5IntPtr
from mechanics.request import MI_ACTIVATION, MI_DIMENSION, MI_LAYERS, MI_SEPARABLE, MI_WIDTH
from usermodel.packing import plan_begun, plan_ended
from usermodel.words import UO_ADD, UO_MATMUL, UO_MUL, UO_SCALE, UO_SIGMOID, UO_SOFTPLUS, UO_SUB, UO_TANH

comptime ACT_TANH = 0
comptime ACT_SOFTPLUS = 1

comptime _MOST_SIZE = 1 << 20
comptime _MOST_LAYERS = 64
comptime _MOST_WEIGHTS = 1 << 28


struct Network(Copyable, Movable):
    """A network's sizes."""

    var n: Int
    var width: Int
    var layers: Int
    var activation: Int
    var separable: Bool
    var kinetic: Bool

    def __init__(out self, q: F5IntPtr, kinetic: Bool, where: String) raises:
        self.n = q[unsafe_offset=MI_DIMENSION]
        self.width = q[unsafe_offset=MI_WIDTH]
        self.layers = q[unsafe_offset=MI_LAYERS]
        self.activation = q[unsafe_offset=MI_ACTIVATION]
        self.separable = q[unsafe_offset=MI_SEPARABLE] != 0
        self.kinetic = kinetic
        if self.n < 1 or self.n > _MOST_SIZE or self.width < 1 or self.width > _MOST_SIZE:
            raise Error("ValueError: " + where + ": dimension and hidden_width must be in [1, 1048576], got " + String(self.n) + " and "
                        + String(self.width))
        if self.layers < 1 or self.layers > _MOST_LAYERS:
            raise Error("ValueError: " + where + ": hidden_layers must be in [1, 64], got " + String(self.layers))
        if self.weights() > _MOST_WEIGHTS:
            raise Error("ValueError: " + where + ": the network has more than 268435456 weights")

    def nets(self) -> Int:
        return 2 if self.separable else 1

    def inputs(self) -> Int:
        """Of one network."""
        return self.n if self.separable else 2 * self.n

    def one(self) -> Int:
        """The weights of one network."""
        return self.width * (self.inputs() + 1) + (self.layers - 1) * self.width * (self.width + 1) + self.width

    def weights(self) -> Int:
        return self.nets() * self.one()


struct _Steps(Movable):
    """A plan being written: each step's values stand behind those of the one before."""

    var plan: List[Float32]
    var at: Int

    def __init__(out self, var plan: List[Float32], at: Int):
        self.plan = plan^
        self.at = at

    def step(mut self, op: Int, a: Int, b: Int, r: Int, k: Int = 1, sar: Int = 1, sac: Int = 0, sbr: Int = 1, f: Float32 = 0.0) -> Int:
        """r values of `op`; where they stand."""
        plan_step(self.plan, op, self.at, a, b, r, k, sar, sac, sbr, f)
        self.at += r
        return self.at - r

    def layer(mut self, w: Int, x: Int, h: Int, m: Int) -> Int:
        """W x, W (h, m)."""
        return self.step(UO_MATMUL, w, x, h, m, m, 1, 1)

    def dot(mut self, a: Int, b: Int, n: Int) -> Int:
        return self.step(UO_MATMUL, a, b, 1, n, 0, 1, 1)


def _net(mut made: _Steps, net: Network, level: Int, weights: Int, var x: List[Int]) -> Int:
    """One network's value (level 0), S or T; `x`: where its input and the directions stand, 2^level of them."""
    var h = net.width
    var m = net.inputs()
    var w = weights
    var tanh = net.activation == ACT_TANH
    for l in range(net.layers):  # admission: the layers
        var last = l == net.layers - 1
        var wx = made.layer(w, x[0], h, m)
        var z = made.step(UO_ADD, wx, w + h * m, h)
        var a = -1
        if tanh:
            a = made.step(UO_TANH, z, 0, h)
        elif level == 0 or not last:
            a = made.step(UO_SOFTPLUS, z, 0, h)
        if level == 0:
            x[0] = a
        else:
            var zd = made.layer(w, x[1], h, m)
            var slope: Int
            if tanh:  # 1 - a^2 (constant word 0, reference -1, holds 1)
                var square = made.step(UO_MUL, a, a, h)
                slope = made.step(UO_SUB, -1, square, h, 1, 0)
            else:
                slope = made.step(UO_SIGMOID, z, 0, h)
            if level == 2:
                var ze = made.layer(w, x[2], h, m)
                var zg = made.layer(w, x[3], h, m)
                var bend: Int
                if tanh:  # -2 a (1 - a^2)
                    var both = made.step(UO_MUL, a, slope, h)
                    bend = made.step(UO_SCALE, both, 0, h, 1, 1, 0, 0, Float32(-2.0))
                else:  # s (1 - s)
                    var rest = made.step(UO_SUB, -1, slope, h, 1, 0)
                    bend = made.step(UO_MUL, slope, rest, h)
                var pair = made.step(UO_MUL, zd, ze, h)
                var bent = made.step(UO_MUL, bend, pair, h)
                var straight = made.step(UO_MUL, slope, zg, h)
                x[3] = made.step(UO_ADD, bent, straight, h)
                if not last:
                    x[2] = made.step(UO_MUL, slope, ze, h)
            if level == 1 or not last:
                x[1] = made.step(UO_MUL, slope, zd, h)
            x[0] = a
        w += h * (m + 1)
        m = h
    return made.dot(w, x[len(x) - 1], h)


def network_plan(net: Network, level: Int) -> List[Float32]:
    """The plan of `level`. Its inputs: 0: the time (read by nothing), q, p and the weights, as a solve hands them; 1: x, d, the weights;
    2: x, d, e, g, the weights."""
    var n = net.n
    var sizes: List[Int]
    if level == 0:
        sizes = [1, n, n]
    else:
        sizes = List[Int](length=1 << level, fill=2 * n)
    sizes.append(net.weights())
    var slots = List[Int]()
    var begun = plan_begun(sizes, slots)
    var made = _Steps(begun^, slots[len(slots) - 1])
    var x = List[Int]()
    if level == 0:
        x.append(slots[1])
    else:
        for k in range(1 << level):  # small-loop(the input and the directions)
            x.append(slots[k])
    var weights = slots[len(slots) - 2]
    var total = _net(made, net, level, weights, x.copy())
    if net.separable:
        var moved = List[Int]()
        for k in range(len(x)):  # small-loop(as above)
            moved.append(x[k] + n)
        var other = _net(made, net, level, weights + net.one(), moved^)
        total = made.step(UO_ADD, total, other, 1)
    if net.kinetic:
        var part: Int
        if level == 0:
            var square = made.dot(x[0] + n, x[0] + n, n)
            part = made.step(UO_SCALE, square, 0, 1, 1, 1, 0, 0, Float32(0.5))
        elif level == 1:
            part = made.dot(x[0] + n, x[1] + n, n)
        else:
            var first = made.dot(x[2] + n, x[1] + n, n)
            var second = made.dot(x[0] + n, x[3] + n, n)
            part = made.step(UO_ADD, first, second, 1)
        total = made.step(UO_ADD, total, part, 1)
    var constants: List[Float32] = [1.0]
    var plan = List[Float32]()
    swap(plan, made.plan)
    plan_ended(plan, total, made.at, 1, 1, constants)
    return plan^
