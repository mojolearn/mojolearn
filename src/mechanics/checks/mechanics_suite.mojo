# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the mechanics' bodies on the host (suite bodies only, `run_checks`; the TestSuite entry is
checks/native_tests/mechanics_check.mojo), one coordinate and networks of two layers of two, so that every part of a derivative is there:

    the networks      the gradient of an answer, of a fit's loss and of a fit's gradient (`PullCell`, `FitCell`, `FitBackCell`), both kinds of
                      network, both activations, one network and two
    the solves        the gradient of a trajectory by every method, a composition of each kind and both adjoints, two steps a launch
    the area          the map from the first state to the last keeps it: its Jacobian's determinant is 1, for an energy that is not quadratic
    the two parts     a network of a separable energy is seen to be one, one network of both is not

A GRADIENT IS HELD AGAINST CENTRAL DIFFERENCES D(e) along a direction that moves every input. D(e) = G + c e^2 + .., so D(e / 2) is off by a third
of D(e) - D(e / 2): half of it is allowed, which leaves room for the next term, and 64 roundings of the value divided by e. The differences must
tell G from 0, or the check says so."""
from checks.native_tests.testsuite_cases import require
from autograd.program_literals import ProgramLiterals
from cde.column import CdeCell
from core.fn_f5_shared import F5IntPtr
from mechanics.network import ACT_SOFTPLUS, ACT_TANH, Network, network_plan
from mechanics.network_cells import (
    FitBackCell, FitCell, NN_ALL, NN_BATCH, NN_BY_ANSWER, NN_BY_ENERGY, NN_E_SLOTS, NN_LEN, NN_N, NN_S, NN_S_SLOTS, NN_WORDS, PredictCell, PullCell,
    nn_layout,
)
from mechanics.pull_body import mech_pull
from mechanics.request import (
    MECH_EULER, MECH_FN_INTS, MECH_LEAPFROG, MECH_MIDPOINT, MECH_RUTH3, MI_ACTIVATION, MI_DIMENSION, MI_LAYERS, MI_METHOD, MI_ORDER, MI_ORDER_GIVEN,
    MI_SEPARABLE, MI_WIDTH,
)
from mechanics.run import MechSolver
from mechanics.solve_entry import _Iteration, _Method, _solver
from mechanics.split_plan import OF_BOTH, OF_MIXED, split_classes
from mechanics.step_body import mech_solve
from mechanics.words import HD_DONE, HD_PULLED, HI_LEN, HI_STATE, HP_KEEP, HP_LAUNCH, HP_PULL, HP_REVERSIBLE, HP_STAGES, HP_WORDS, hp_layout
from pkpd.bodies import FPtr, IPtr
from usermodel.lower import um_plan_header
from usermodel.words import UH_SLOTS

comptime _ROUNDING = Float32(1.1920928955078125e-07)


def _at(mut x: List[Float32]) -> FPtr:
    return FPtr(unsafe_from_address=Int(x.unsafe_ptr()))


def _ints_at(mut x: List[Int32]) -> IPtr:
    return IPtr(unsafe_from_address=Int(x.unsafe_ptr()))


def _pattern(count: Int, by: Int) -> List[Float32]:
    """Numbers in [-5/8, 5/8], none of them 0."""
    var made = List[Float32](capacity=count)
    for i in range(count):
        var v = Float32((by * i + 3) % 11 - 5) / Float32(8)
        made.append(v if v != Float32(0) else Float32(0.3125))
    return made^


def _network(activation: Int, separable: Bool, kinetic: Bool) raises -> Network:
    var q = List[Int](length=MECH_FN_INTS, fill=0)
    return _network_of(q, activation, separable, kinetic)


def _network_of(mut q: List[Int], activation: Int, separable: Bool, kinetic: Bool) raises -> Network:
    """The network that the request `q`, zeros and the caller's through this call, says."""
    q[MI_DIMENSION] = 1
    q[MI_WIDTH] = 2
    q[MI_LAYERS] = 2
    q[MI_ACTIVATION] = activation
    q[MI_SEPARABLE] = 1 if separable else 0
    # (a mass of its own beside the network: what the program T leaves out of a fit's gradient would show here)
    return Network(F5IntPtr(unsafe_from_address=Int(q.unsafe_ptr())), Float32(1.5) if kinetic else Float32(0), "a check")


# ---------------------------------------------------------------- a value and its gradient, against differences
trait _Case:
    """A number that is a function of z, and its gradient in the first of z's words."""

    def value(mut self, mut z: List[Float32]) raises -> Float32:
        ...

    def gradient(mut self, mut z: List[Float32]) raises -> List[Float32]:
        ...


def _agrees[C: _Case](mut c: C, mut z: List[Float32], name: String) raises:
    var g = c.gradient(z)
    var along = _pattern(len(g), 7)
    var slope = Float32(0)
    for i in range(len(g)):
        slope += g[i] * along[i]
    var size = Float32(1) + abs(c.value(z))
    var made = List[Float32]()
    var e = Float32(0.0625)
    for _ in range(2):
        var high = z.copy()
        var low = z.copy()
        for i in range(len(g)):
            high[i] += e * along[i]
            low[i] -= e * along[i]
        made.append((c.value(high) - c.value(low)) / (2 * e))
        e /= 2
    var allowed = abs(made[0] - made[1]) / 2 + 64 * _ROUNDING * size / (2 * e)  # (e is half of the last one by now)
    require(abs(slope) > 2 * allowed, name + ": the differences do not tell the slope " + String(slope) + " from 0")
    require(abs(slope - made[1]) <= allowed, name + ": the slope is " + String(slope) + " for " + String(made[1]))


# ---------------------------------------------------------------- the networks
comptime _ANSWER = 0
comptime _LOSS = 1
comptime _SLOPES = 2


struct _NetCase[LAGRANGIAN: Bool](_Case):
    """z: the weights, the state, the targets. _ANSWER: the answers (and a Hamiltonian's energy) times fixed numbers; _LOSS: a fit's loss;
    _SLOPES: its gradient times fixed numbers."""

    var n: Int
    var all: Int
    var wide: Int
    var which: Int
    var p: List[Int32]
    var c: List[Float32]
    var given: List[Float32]

    def __init__(out self, net: Network, which: Int):
        self.n = net.n
        self.all = net.weights()
        self.wide = net.n if Self.LAGRANGIAN else 2 * net.n
        self.which = which
        self.c = network_plan(net, 0)
        var p = List[Int](length=NN_LEN, fill=0)
        p[NN_N] = self.n
        p[NN_ALL] = self.all
        p[NN_BATCH] = 1
        p[NN_BY_ANSWER] = 1
        p[NN_BY_ENERGY] = 1
        p[NN_E_SLOTS] = um_plan_header(self.c, UH_SLOTS)
        p[NN_S] = len(self.c)
        var plan = network_plan(net, 2 if Self.LAGRANGIAN else 1)
        p[NN_S_SLOTS] = um_plan_header(plan, UH_SLOTS)
        self.c.extend(plan^)
        nn_layout(p, Self.LAGRANGIAN, True, True, True)
        self.p = List[Int32](capacity=NN_LEN)
        for k in range(NN_LEN):
            self.p.append(Int32(p[k]))
        self.given = _pattern(self.all + self.wide + 1, 5)

    def _run[F: CdeCell](mut self, mut z: List[Float32], mut b: List[Float32], mut f: List[Float32], mut g: List[Float32], mut h: List[Float32]):
        """F at the one state of z."""
        var ws = List[Float32](length=Int(self.p[NN_WORDS]), fill=Float32(0))
        var piv = List[Int32](length=self.n, fill=Int32(0))
        var zp = _at(z)
        F.run(0, 0, 0, zp, _at(b), zp.unsafe_offset(self.all), _at(self.c), _at(ws), _at(f), _at(g), _at(h), _ints_at(self.p), _ints_at(piv))
        _ = len(z) + len(b) + len(f) + len(g) + len(h) + len(ws) + len(piv) + len(self.c) + len(self.p)

    def _targets(self, z: List[Float32]) -> List[Float32]:
        var made = List[Float32]()
        for i in range(self.wide):
            made.append(z[self.all + 2 * self.n + i])
        return made^

    def value(mut self, mut z: List[Float32]) raises -> Float32:
        var given = self.given.copy()
        var g = List[Float32](length=1, fill=Float32(0))
        var h = List[Float32](length=self.all + self.wide, fill=Float32(0))
        var total = Float32(0)
        if self.which == _ANSWER:
            var none = given.copy()
            self._run[PredictCell[Self.LAGRANGIAN]](z, none, given, g, h)
            for i in range(self.wide):
                total += given[i] * h[i]
            comptime if not Self.LAGRANGIAN:
                total += given[self.wide] * g[0]
            return total
        var targets = self._targets(z)
        self._run[FitCell[Self.LAGRANGIAN]](z, targets, given, g, h)
        if self.which == _LOSS:
            return g[0]
        for i in range(self.all):
            total += given[i] * h[i]
        return total

    def gradient(mut self, mut z: List[Float32]) raises -> List[Float32]:
        var given = self.given.copy()
        var h = List[Float32](length=self.all, fill=Float32(0))
        var g = List[Float32](length=2 * self.n + self.wide, fill=Float32(0))
        var parts = 2 * self.n
        if self.which == _ANSWER:
            var by_energy = List[Float32](length=1, fill=given[self.wide])
            self._run[PullCell[Self.LAGRANGIAN]](z, given, by_energy, g, h)
        else:
            var targets = self._targets(z)
            if self.which == _LOSS:
                self._run[FitCell[Self.LAGRANGIAN]](z, targets, given, g, h)
                parts = 0
            else:
                self._run[FitBackCell[Self.LAGRANGIAN]](z, targets, given, g, h)
                parts += self.wide
        for i in range(parts):
            h.append(g[i])
        return h^


def _networks[LAGRANGIAN: Bool](activation: Int, separable: Bool, name: String) raises:
    var net = _network(activation, separable, LAGRANGIAN)
    var z = _pattern(net.weights() + 4, 4)
    var names: List[String] = [": an answer", ": a fit's loss", ": a fit's gradient"]
    for which in range(3):
        var own = _NetCase[LAGRANGIAN](net, which)
        _agrees(own, z, name + names[which])


# ---------------------------------------------------------------- the solves
struct _SolveCase[IMPLICIT: Bool](_Case):
    """z: the first state, then the energy's weights. The states at three times times `given`."""

    var s: MechSolver
    var p: List[Int32]
    var given: List[Float32]

    def __init__(out self, net: Network, method: Int, order: Int, reversible: Bool) raises:
        var q = List[Int](length=MECH_FN_INTS, fill=0)
        q[MI_METHOD] = method
        q[MI_ORDER_GIVEN] = 1
        q[MI_ORDER] = order
        var table = _Method(F5IntPtr(unsafe_from_address=Int(q.unsafe_ptr())), "a check")
        var times: List[Float64] = [0.0, 0.5, 1.25]
        self.s = _solver(1, net.weights(), times, network_plan(net, 0), ProgramLiterals(), table, _Iteration(), 0.25, "a check")
        _ = len(q)
        self.s.p[HP_PULL] = 1
        self.s.p[HP_REVERSIBLE] = 1 if reversible else 0
        self.s.p[HP_KEEP] = 0 if reversible else self.s.steps * (self.s.p[HP_STAGES] if Self.IMPLICIT else 1)
        self.s.p[HP_LAUNCH] = 2
        hp_layout(self.s.p)
        self.p = List[Int32](capacity=len(self.s.p))
        for k in range(len(self.s.p)):
            self.p.append(Int32(self.s.p[k]))
        self.given = _pattern(6, 5)

    def _solved(mut self, mut z: List[Float32], pulls: Bool) raises -> List[Float32]:
        """The six numbers of the states; `pulls`: the gradient in z."""
        var ws = List[Float32](length=self.s.p[HP_WORDS], fill=Float32(0))
        var iw = List[Int32](length=HI_LEN + 2, fill=Int32(0))
        var kept = List[Float32](length=2 * self.s.p[HP_KEEP] + 2, fill=Float32(0))
        var ys = List[Float32](length=6, fill=Float32(0))
        var zp = _at(z)
        var launches = (self.s.steps + 1) // 2
        for k in range(launches):
            mech_solve[Self.IMPLICIT](zp, zp.unsafe_offset(2), _at(self.s.c), _ints_at(self.p), _at(ws), _ints_at(iw), _at(kept), _at(ys), k == 0)
        require(Int(iw[HI_STATE]) == HD_DONE, "the trajectory reaches its last time")
        if not pulls:
            _ = len(ws) + len(kept) + len(z)
            return ys^
        var back = List[Float32](length=len(z), fill=Float32(0))
        var past = _at(ys) if self.s.p[HP_KEEP] == 0 else _at(kept)
        for k in range(launches):
            mech_pull[Self.IMPLICIT](_at(self.given), _at(back), _at(back).unsafe_offset(2), _at(self.s.c), _ints_at(self.p), _at(ws), _ints_at(iw), past,
                                     k == 0)
        require(Int(iw[HI_STATE]) == HD_PULLED, "the gradient reaches the first time")
        _ = len(ws) + len(kept) + len(ys) + len(z) + len(self.given) + len(self.p) + len(self.s.c)
        return back^

    def value(mut self, mut z: List[Float32]) raises -> Float32:
        var ys = self._solved(z, False)
        var total = Float32(0)
        for i in range(6):
            total += self.given[i] * ys[i]
        return total

    def gradient(mut self, mut z: List[Float32]) raises -> List[Float32]:
        return self._solved(z, True)


def _solves[IMPLICIT: Bool](method: Int, order: Int, name: String) raises:
    var net = _network(ACT_TANH, not IMPLICIT, False)
    var z = _pattern(2 + net.weights(), 4)
    for reversible in range(2):
        var own = _SolveCase[IMPLICIT](net, method, order, reversible == 1)
        _agrees(own, z, name + String(", undone" if reversible == 1 else ", kept"))
    # the area: the last state's two rows of the Jacobian
    var own = _SolveCase[IMPLICIT](net, method, order, False)
    var rows = List[Float32]()
    for i in range(2):
        own.given = List[Float32](length=6, fill=Float32(0))
        own.given[4 + i] = Float32(1)
        var row = own.gradient(z)
        rows.append(row[0])
        rows.append(row[1])
    var one = rows[0] * rows[3]
    var other = rows[1] * rows[2]
    # (64 roundings of the two products: a stage's map has the determinant 1 but for its own)
    require(abs(one - other - 1) <= 64 * _ROUNDING * (abs(one) + abs(other) + 1), name + ": the area is " + String(one - other) + " times what it was")


def _parts() raises:
    var classes = List[Int]()
    require(split_classes(network_plan(_network(ACT_TANH, True, False), 0), 1, classes) == OF_BOTH, "two networks are V(q) + K(p)")
    var joined = List[Int]()
    require(split_classes(network_plan(_network(ACT_TANH, False, False), 0), 1, joined) == OF_MIXED, "one network of q and p is no sum")


def run_checks() raises:
    _networks[False](ACT_TANH, False, "Hamiltonian, tanh")
    _networks[False](ACT_SOFTPLUS, True, "Hamiltonian, softplus, separable")
    _networks[True](ACT_TANH, False, "Lagrangian, tanh")
    _networks[True](ACT_SOFTPLUS, False, "Lagrangian, softplus")
    _solves[False](MECH_EULER, 1, "symplectic_euler")
    _solves[False](MECH_LEAPFROG, 2, "leapfrog")
    _solves[False](MECH_LEAPFROG, 4, "leapfrog of order 4")
    _solves[False](MECH_RUTH3, 3, "ruth3")
    _solves[True](MECH_MIDPOINT, 2, "implicit_midpoint")
    _solves[True](MECH_MIDPOINT, 4, "implicit_midpoint of order 4")
    _parts()
