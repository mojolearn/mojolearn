# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the stochastic solvers' bodies on the host (suite bodies only, `run_checks`; the TestSuite entry is
checks/native_tests/sde_check.mojo):

    the financial models   one step of sde/step_body.mojo beside the tuned step of mcrisk/paths.mojo (`sde_step_1d`) for the SAME
                           normal: geometric Brownian motion by Euler and Milstein, the Ornstein-Uhlenbeck process by Euler.
                           The two read other streams, so only a step can be set beside a step
    the path is a function an interval asked after any other questions, by any route through the tree, is the same words
"""
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from mcrisk.paths import SDE_EULER as MC_EULER, SDE_GBM, SDE_MILSTEIN as MC_MILSTEIN, SDE_OU, sde_params, sde_step_1d
from sde.brownian import BM_TICKS, bm_interval, bm_open, bm_path, bm_table, bm_tree_words
from sde.step_body import sd_step
from sde.tableaus import SDE_EULER, SDE_MILSTEIN, sde_table
from sde.words import (
    IPtr, IS_LEN, PC_HEAD, PC_T0, PC_TICK, SP_BRIDGE, SP_D, SP_DIAGONAL, SP_F, SP_F_SLOTS, SP_G, SP_G_SLOTS, SP_HEAD, SP_ITO,
    SP_M, SP_MILSTEIN, SP_SEED_LO, SP_STAGES, SP_TAB, sd_place,
)
from usermodel.arith import UF32P, udiv, usqrt
from usermodel.lower import um_lower_record, um_plan_header
from usermodel.words import UH_SLOTS

comptime _SCALE = 12
comptime _ADD = 2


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


struct _One(Movable):
    """One path of one component over [0, 1], its words made for direct calls of the bodies."""

    var p: List[Int32]
    var c: List[Float32]
    var ws: List[Float32]
    var iw: List[Int32]

    def __init__(out self, var drift: List[Float32], var spread: List[Float32], method: Int, seed: Int) raises:
        var p = List[Int32](length=SP_HEAD, fill=Int32(0))
        var c = List[Float32](length=PC_HEAD, fill=Float32(0))
        c[PC_T0] = Float32(0)
        c[PC_TICK] = Float32(1.0 / Float64(BM_TICKS))
        var table = sde_table(method, False)
        p[SP_D] = Int32(1)
        p[SP_M] = Int32(1)
        p[SP_DIAGONAL] = Int32(1)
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
        c.extend(bm_table(Float32(1)))
        p[SP_SEED_LO] = Int32(seed)
        var words = sd_place(IPtr(unsafe_from_address=Int(p.unsafe_ptr())), bm_tree_words(1)).words
        self.p = p^
        self.c = c^
        self.ws = List[Float32](length=words, fill=Float32(0))
        self.iw = List[Int32](length=IS_LEN, fill=Int32(0))

    def step(mut self, y: Float32, ticks: Int, mut normal: Float32) -> Float32:
        """The step of `ticks` from y at time 0, and the path's normal over it: W / sqrt(h)."""
        var spec = IPtr(unsafe_from_address=Int(self.p.unsafe_ptr()))
        var prm = UF32P(unsafe_from_address=Int(self.c.unsafe_ptr()))
        var ws = UF32P(unsafe_from_address=Int(self.ws.unsafe_ptr()))
        var iw = IPtr(unsafe_from_address=Int(self.iw.unsafe_ptr()))
        var place = sd_place(spec, bm_tree_words(1))
        var b = bm_path(spec, place.tree, 0)
        bm_open(b, prm, ws, iw)
        ws[unsafe_offset=place.y] = y
        sd_step(spec, prm, ws, iw, place, b, place.y, 0, ticks, place.whole)
        normal = udiv(ws[unsafe_offset=place.parts], usqrt(Float32(Float64(ticks) / Float64(BM_TICKS))))
        var end = ws[unsafe_offset=place.whole]
        _ = len(self.p)
        _ = len(self.c)
        _ = len(self.ws)
        _ = len(self.iw)
        return end


def _beside(name: String, var drift: List[Float32], var spread: List[Float32], method: Int, model: Int, mc_method: Int, mu: Float32,
            sigma: Float32, kappa: Float32, theta: Float32) raises:
    """Four seeds: the general step and the tuned one, for one normal, agree to a few roundings of a value near 1."""
    for seed in range(4):  # small-loop(the seeds)
        var one = _One(drift.copy(), spread.copy(), method, seed)
        var z = Float32(0)
        var general = one.step(Float32(1.25), BM_TICKS // 4, z)
        var prm = sde_params(model, mc_method, 4, Float32(1.25), Float32(0), mu, sigma, kappa, theta, Float32(0), Float32(0), Float32(0.25))
        var tuned = sde_step_1d(prm, Float32(1.25), z)
        var apart = general - tuned
        require(apart < Float32(1e-6) and apart > Float32(-1e-6), name + ": the general step answers " + String(general) + ", the tuned one "
                + String(tuned))


def check_financial_steps() raises:
    _beside("GBM, euler", _line(0.1, 0.0), _line(0.3, 0.0), SDE_EULER, SDE_GBM, MC_EULER, 0.1, 0.3, 0.0, 0.0)
    _beside("GBM, milstein", _line(0.1, 0.0), _line(0.3, 0.0), SDE_MILSTEIN, SDE_GBM, MC_MILSTEIN, 0.1, 0.3, 0.0, 0.0)
    # kappa (theta - y) = -2 y + 3, theta = 1.5
    _beside("OU, euler", _line(-2.0, 3.0), _line(0.0, 0.4), SDE_EULER, SDE_OU, MC_EULER, 0.0, 0.4, 2.0, 1.5)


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
    var one = _One(_line(0.0, 0.0), _line(0.0, 1.0), SDE_EULER, 9)
    var z = Float32(0)
    _ = one.step(Float32(0), BM_TICKS, z)  # (opens the path)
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
    check_financial_steps()
    check_path_is_a_function()
