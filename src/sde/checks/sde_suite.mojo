# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the stochastic solvers' bodies on the host (suite bodies only, `run_checks`; the TestSuite entry is
checks/native_tests/sde_check.mojo):

    the financial models   a whole path of mcrisk/paths.mojo `sde_path_unit`, four steps, beside sde/step_body.mojo's steps on the SAME
                           normals: geometric Brownian motion by Euler and Milstein, the Ornstein-Uhlenbeck process and Heston's
                           model by Euler. The two families read other streams, so the check puts mcrisk's own increments where the
                           path's tree holds that of the whole interval, and each step is one of the whole interval. (Heston's
                           'milstein' in mcrisk corrects each component by itself: another scheme than the general one)
    the path is a function an interval asked after any other questions, by any route through the tree, is the same words
"""
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from mcrisk.arith import mc_m
from mcrisk.paths import (
    SDE_EULER as MC_EULER, SDE_GBM, SDE_HESTON, SDE_MILSTEIN as MC_MILSTEIN, SDE_OU, SdeParams, sde_dims, sde_params, sde_path_unit,
)
from mcrisk.streams import MC_PURPOSE_PATH, McSeed, mc_normal_pair
from sde.brownian import BM_TICKS, bm_interval, bm_open, bm_path, bm_table, bm_tree_words
from sde.step_body import sd_step
from sde.tableaus import SDE_EULER, SDE_MILSTEIN, sde_table
from sde.words import (
    IPtr, IS_LEN, PC_HEAD, PC_T0, PC_TICK, SP_BRIDGE, SP_D, SP_DIAGONAL, SP_F, SP_F_SLOTS, SP_G, SP_G_SLOTS, SP_HEAD, SP_ITO,
    SP_M, SP_MILSTEIN, SP_SEED_LO, SP_STAGES, SP_TAB, sd_place,
)
from usermodel.arith import UF32P
from usermodel.lower import um_lower_record, um_plan_header
from usermodel.words import UH_SLOTS

# a program record's operations (usermodel/lower.mojo THE LANGUAGE)
comptime _MATMUL = 1
comptime _ADD = 2
comptime _MUL = 4
comptime _RELU = 6
comptime _SQRT = 11
comptime _SCALE = 12
comptime _RESHAPE = 14

comptime _STEPS = 4
#: the path of mcrisk set beside the general steps, so that its number is seen to be in the draws
comptime _PATH = 2


def _line(slope: Float32, level: Float32) raises -> List[Float32]:
    """The plan of (t, y) -> slope y + level, one value each."""
    var xi: List[Int64] = [
        1,              # version
        2, 1, 1, 1, 1,  # two inputs, (1,) each
        1, 1, 1,        # one parameter, (1,)
        2,              # two nodes
        _SCALE, 1, 1, 0, 1,  # node 0 (ref 2): y times its float
        _ADD, 2, 2, -1, 0, 0,  # node 1 (ref 3): node 0 and the parameter
        1, 3, 1, 1,     # one output, node 1, (1,)
    ]
    var xf: List[Float32] = [slope]
    var held: List[Float32] = [level]
    return um_lower_record(xi, xf, held, "sde check")


def _heston_drift(mu: Float32, kappa: Float32, theta: Float32) raises -> List[Float32]:
    """The plan of (t, (s, v)) -> (mu s, kappa theta - kappa v+), v+ = max(v, 0); s is above 0."""
    var xi: List[Int64] = [
        1,                    # version
        2, 1, 1, 1, 2,        # two inputs, (1,) and (2,)
        2, 1, 2, 1, 2,        # two parameters, (2,) each
        3,                    # three nodes
        _RELU, 1, 1, 0, 0,    # node 0 (ref 2): (s, v+)
        _MUL, 2, 2, -1, 0, 0,  # node 1 (ref 3): times (mu, -kappa)
        _ADD, 2, 3, -2, 0, 0,  # node 2 (ref 4): plus (0, kappa theta)
        1, 4, 1, 2,           # one output, node 2, (2,)
    ]
    var xf = List[Float32]()
    var held: List[Float32] = [mu, -kappa, Float32(0), mc_m(kappa, theta)]
    return um_lower_record(xi, xf, held, "sde check")


def _heston_spread(xi_v: Float32, rho: Float32, rho_c: Float32) raises -> List[Float32]:
    """The plan of (t, (s, v)) -> sqrt(v+) ((s, 0), (xi rho, xi sqrt(1 - rho^2))), a row a component."""
    var xi: List[Int64] = [
        1,                         # version
        2, 1, 1, 1, 2,             # two inputs, (1,) and (2,)
        3, 2, 2, 4, 2, 1, 4, 2, 2, 1,  # three parameters, (2, 4), (1, 4) and (2, 1)
        7,                         # seven nodes
        _RELU, 1, 1, 0, 0,         # node 0 (ref 2): (s, v+)
        _RESHAPE, 1, 2, 2, 1, 2, 0,  # node 1 (ref 3): as a row
        _MATMUL, 2, 3, -1, 0, 0,   # node 2 (ref 4): (s, 0, 0, 0)
        _ADD, 2, 4, -2, 0, 0,      # node 3 (ref 5): (s, 0, xi rho, xi rho_c)
        _SQRT, 1, 3, 0, 0,         # node 4 (ref 6): (sqrt(s), sqrt(v+))
        _MATMUL, 2, 6, -3, 0, 0,   # node 5 (ref 7): sqrt(v+)
        _MUL, 2, 5, 7, 0, 0,       # node 6 (ref 8): the product
        1, 8, 2, 1, 4,             # one output, node 6, (1, 4)
    ]
    var xf = List[Float32]()
    var held: List[Float32] = [
        Float32(1), Float32(0), Float32(0), Float32(0), Float32(0), Float32(0), Float32(0), Float32(0),
        Float32(0), Float32(0), mc_m(xi_v, rho), mc_m(xi_v, rho_c),
        Float32(0), Float32(1),
    ]
    return um_lower_record(xi, xf, held, "sde check")


struct _One(Movable):
    """One path over [0, span], its words made for direct calls of the bodies: d components, m channels; diagonal noise where
    `diagonal`, else g's values are d m."""

    var p: List[Int32]
    var c: List[Float32]
    var ws: List[Float32]
    var iw: List[Int32]
    var m: Int

    def __init__(out self, var drift: List[Float32], var spread: List[Float32], method: Int, seed: Int, d: Int, m: Int, diagonal: Bool,
                 span: Float32) raises:
        var p = List[Int32](length=SP_HEAD, fill=Int32(0))
        var c = List[Float32](length=PC_HEAD, fill=Float32(0))
        c[PC_T0] = Float32(0)
        c[PC_TICK] = span / Float32(BM_TICKS)
        var table = sde_table(method, False)
        p[SP_D] = Int32(d)
        p[SP_M] = Int32(m)
        p[SP_DIAGONAL] = Int32(1 if diagonal else 0)
        p[SP_ITO] = Int32(1)
        p[SP_STAGES] = Int32(table.stages)
        p[SP_TAB] = Int32(len(c))
        c.extend(table.words.copy())
        p[SP_MILSTEIN] = Int32(1 if method == SDE_MILSTEIN else 0)
        p[SP_F_SLOTS] = Int32(um_plan_header(drift, UH_SLOTS))
        p[SP_G_SLOTS] = Int32(um_plan_header(spread, UH_SLOTS))
        p[SP_F] = Int32(len(c))
        c.extend(drift^)
        p[SP_G] = Int32(len(c))
        c.extend(spread^)
        p[SP_BRIDGE] = Int32(len(c))
        c.extend(bm_table(span))
        p[SP_SEED_LO] = Int32(seed)
        var words = sd_place(IPtr(unsafe_from_address=Int(p.unsafe_ptr())), bm_tree_words(m)).words
        self.p = p^
        self.c = c^
        self.ws = List[Float32](length=words, fill=Float32(0))
        self.iw = List[Int32](length=IS_LEN, fill=Int32(0))
        self.m = m

    def open(mut self):
        """The path's whole interval drawn; none of its halves is known."""
        var spec = IPtr(unsafe_from_address=Int(self.p.unsafe_ptr()))
        var prm = UF32P(unsafe_from_address=Int(self.c.unsafe_ptr()))
        var ws = UF32P(unsafe_from_address=Int(self.ws.unsafe_ptr()))
        var iw = IPtr(unsafe_from_address=Int(self.iw.unsafe_ptr()))
        bm_open(bm_path(spec, sd_place(spec, bm_tree_words(self.m)).tree, 0), prm, ws, iw)
        _ = len(self.p)
        _ = len(self.c)
        _ = len(self.ws)
        _ = len(self.iw)

    def step(mut self, y: List[Float32], moved: List[Float32]) -> List[Float32]:
        """The step over the whole interval from y, on a path whose increments over it are `moved`, one a channel."""
        self.open()
        var spec = IPtr(unsafe_from_address=Int(self.p.unsafe_ptr()))
        var prm = UF32P(unsafe_from_address=Int(self.c.unsafe_ptr()))
        var ws = UF32P(unsafe_from_address=Int(self.ws.unsafe_ptr()))
        var iw = IPtr(unsafe_from_address=Int(self.iw.unsafe_ptr()))
        var place = sd_place(spec, bm_tree_words(self.m))
        for j in range(len(moved)):  # small-loop(the channels)
            ws[unsafe_offset=place.tree + j] = moved[j]  # (sde/brownian.mojo `_node`: level 0's W stands first)
        for i in range(len(y)):  # small-loop(the components)
            ws[unsafe_offset=place.y + i] = y[i]
        sd_step(spec, prm, ws, iw, place, bm_path(spec, place.tree, 0), place.y, 0, BM_TICKS, place.whole)
        var end = List[Float32]()
        for i in range(len(y)):  # small-loop(the components)
            end.append(ws[unsafe_offset=place.whole + i])
        _ = len(self.p)
        _ = len(self.c)
        _ = len(self.ws)
        _ = len(self.iw)
        return end^


def _beside(name: String, drift: List[Float32], spread: List[Float32], method: Int, prm: SdeParams) raises:
    """Four seeds: every state of mcrisk's path _PATH and the general steps on its normals agree to a few roundings a step of
    values near 1."""
    var d = sde_dims(prm.model)
    for seed in range(4):  # small-loop(the seeds)
        var key = McSeed(UInt32(seed), UInt32(0))
        var tuned = List[Float32](length=(_PATH + 1) * (_STEPS + 1) * d, fill=Float32(0))
        sde_path_unit(UF32P(unsafe_from_address=Int(tuned.unsafe_ptr())), prm, key, _PATH)
        var one = _One(drift.copy(), spread.copy(), method, seed, d, d, d == 1, prm.dt)
        var y: List[Float32] = [prm.x0]
        if d == 2:
            y.append(prm.v0)
        for k in range(_STEPS):  # small-loop(the steps)
            var moved = List[Float32]()  # mcrisk's draws: one normal a step, a pair a block; Heston's two are a block's
            if d == 2:
                var pair = mc_normal_pair(key, MC_PURPOSE_PATH, _PATH, k)
                moved.append(mc_m(prm.sqdt, pair[0]))
                moved.append(mc_m(prm.sqdt, pair[1]))
            else:
                var pair = mc_normal_pair(key, MC_PURPOSE_PATH, _PATH, k // 2)
                moved.append(mc_m(prm.sqdt, pair[0] if (k & 1) == 0 else pair[1]))
            y = one.step(y, moved)
            for i in range(d):  # small-loop(the components)
                var beside = tuned[(_PATH * (_STEPS + 1) + k + 1) * d + i]
                var apart = y[i] - beside
                require(apart < Float32(4e-6) and apart > Float32(-4e-6), name + ", seed " + String(seed) + ", step " + String(k)
                        + ": the general step answers " + String(y[i]) + ", the tuned path " + String(beside))
        _ = len(tuned)


def _model(model: Int, method: Int, v0: Float32, mu: Float32, sigma: Float32, kappa: Float32, theta: Float32, xi: Float32,
           rho: Float32) -> SdeParams:
    """mcrisk's words of a path of steps of 0.25 from 1.25."""
    return sde_params(model, method, _STEPS, Float32(1.25), v0, mu, sigma, kappa, theta, xi, rho, Float32(0.25))


def check_financial_paths() raises:
    _beside("GBM, euler", _line(0.1, 0.0), _line(0.3, 0.0), SDE_EULER, _model(SDE_GBM, MC_EULER, 0.0, 0.1, 0.3, 0.0, 0.0, 0.0, 0.0))
    _beside("GBM, milstein", _line(0.1, 0.0), _line(0.3, 0.0), SDE_MILSTEIN,
            _model(SDE_GBM, MC_MILSTEIN, 0.0, 0.1, 0.3, 0.0, 0.0, 0.0, 0.0))
    # kappa (theta - y) = -2 y + 3, theta = 1.5
    _beside("OU, euler", _line(-2.0, 3.0), _line(0.0, 0.4), SDE_EULER, _model(SDE_OU, MC_EULER, 0.0, 0.0, 0.4, 2.0, 1.5, 0.0, 0.0))
    var heston = _model(SDE_HESTON, MC_EULER, 0.04, 0.05, 0.0, 2.0, 0.04, 0.3, -0.7)
    _beside("Heston, euler", _heston_drift(0.05, 2.0, 0.04), _heston_spread(0.3, -0.7, heston.rho_c), SDE_EULER, heston)


def _asked(mut one: _One, first: Int, last: Int) -> SIMD[DType.uint32, 2]:
    """The words of (W, U) over the ticks first .. last, the path's kept halves as the questions before left them."""
    var spec = IPtr(unsafe_from_address=Int(one.p.unsafe_ptr()))
    var prm = UF32P(unsafe_from_address=Int(one.c.unsafe_ptr()))
    var ws = UF32P(unsafe_from_address=Int(one.ws.unsafe_ptr()))
    var iw = IPtr(unsafe_from_address=Int(one.iw.unsafe_ptr()))
    var place = sd_place(spec, bm_tree_words(1))
    bm_interval(bm_path(spec, place.tree, 0), prm, ws, iw, first, last, place.parts, place.area)
    var words = SIMD[DType.uint32, 2](bitcast[DType.uint32](ws[unsafe_offset=place.parts]), bitcast[DType.uint32](ws[unsafe_offset=place.area]))
    _ = len(one.p)
    _ = len(one.c)
    _ = len(one.ws)
    _ = len(one.iw)
    return words


def check_path_is_a_function() raises:
    var one = _One(_line(0.0, 0.0), _line(0.0, 1.0), SDE_EULER, 9, 1, 1, True, Float32(1))
    one.open()
    var starts: List[Int] = [0, 5033165, 1, BM_TICKS // 2, BM_TICKS - 3, 5033164]
    var ends: List[Int] = [BM_TICKS, 5033166, BM_TICKS - 1, BM_TICKS // 2 + 4096, BM_TICKS, 11744051]
    var forward = List[SIMD[DType.uint32, 2]]()
    for k in range(len(starts)):  # small-loop(the questions)
        forward.append(_asked(one, starts[k], ends[k]))
    for back in range(len(starts)):  # small-loop(the questions, the last first)
        var k = len(starts) - 1 - back
        var again = _asked(one, starts[k], ends[k])
        require(again[0] == forward[k][0] and again[1] == forward[k][1], "the path over the ticks " + String(starts[k]) + " .. "
                + String(ends[k]) + " depends on what was asked before")


def run_checks() raises:
    check_financial_paths()
    check_path_is_a_function()
