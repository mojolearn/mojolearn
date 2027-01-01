# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GROUP-TIME EFFECTS GIVEN COVARIATES (Callaway and Sant'Anna 2021, section 2.3; the estimators of Sant'Anna and Zhao 2020 for a panel; lane
w1397). In a cell with the treated units D, the controls C and each unit's change dY, and Z = (1, the covariates at the earlier
of the cell's time and its base time):

  reg    the controls' least squares of dY on Z says what the treated would have done: ATT = mean over D of dY - Z b
  ipw    a logistic regression of D on Z over D and C gives each control the odds p / (1 - p): ATT = mean over D of dY less the controls'
         mean with those weights
  dr     both: ATT = mean over D of (dY - Z b) less the controls' weighted mean of the same; right where either of the two models is

Each unit's influence has the part of the means and, as the two regressions are estimated, one part for each of them:
    - C e Z (Z'CZ)^-1 (the mean of Z over D, for dr less its weighted mean over C)
    - (D - p) Z H^-1 (sum over C of its weight times (e - their mean) Z),   H = Z' p (1 - p) Z, e = dY - Z b.

THE GRADIENTS. An effect is linear in the changes, ATT = sum of w_i dY_i: w = (1 / n over D, less the controls' weights) less C Z t with
t = (Z'CZ)^-1 (the lever: the influence's own). In Z, with b the least squares' coefficients, l the logistic ones and v = H^-1 Z' own, own each
control's weight times (e - their mean), the implicit function theorem at both models' equations gives, a row a unit,
    - w b'  - C e t'  - (own - p (1 - p) (Z v)) l'  - (D - p) v'.
The covariates' mean and spread are taken as numbers: an effect is the same for any.

ALL CELLS WHOSE COVARIATES ARE OF ONE TIME ARE ONE BATCH, and where the covariates are the same at every time all cells are: each of their systems is a line
of one product, solved a thread a cell by geostat/items.mojo's small Cholesky factor. The logistic regressions are Newton's method from 0, at
most _ROUNDS steps, all cells together until the last has stopped moving. The covariates are taken about their mean and over their spread, which
changes no estimate. THE HOST reads one number a round. CARE: once a fit; loops are over base times, rounds and covariates. State: none."""
from core.device_lent import LentAnswers
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from causalx.steps import cx_ones, cx_refused
from decomposition.eig_general_run import GE_TPB, _dfp, _gid, _grid
from decomposition.planar_kit import KitPair, mx_address, mx_cols, mx_lend
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from dmd.steps import dm_joined, dm_matrix
from geostat.items import small_bwd, small_chol, small_fwd
from x_decomp.cells import F32Ptr, OP_EXP, OP_RECIP, OP_SQ, OP_SQRT
from x_decomp.eigh_tridiag_cells import tf_mul
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_ADD, OP_ADDS, OP_DIV, OP_MUL, OP_SCALE, OP_SUB

comptime CV_DOUBLY_ROBUST = 0
comptime CV_WEIGHTING = 1
comptime CV_REGRESSION = 2

#: the most steps of Newton's method, and the move of a coefficient below which it has ended
comptime _ROUNDS = 30
comptime _STILL = 1e-5
#: of a column of a system, the least share that the columns before it must leave
comptime _OWN_SHARE = Float32(1e-5)


@always_inline
def cv_solve_cell(b: Int, q: Int, grams: F32Ptr, sides: F32Ptr, work: F32Ptr):
    """System b of (.., q q) and (.., q): its solution in work's line b from place q q on, and behind it 1 where the system has one, else 0."""
    var line = work.unsafe_offset(b * (q * q + q + 1))
    for i in range(q * q):  # small-loop(one system)
        line.unsafe_store(i, grams.unsafe_load(b * q * q + i))
    for i in range(q):  # small-loop(one side)
        line.unsafe_store(q * q + i, sides.unsafe_load(b * q + i))
    var fine = small_chol(line, 0, q) == 0
    if fine:
        for i in range(q):  # small-loop(a column that is its own by less than this share is one of those before it, and rounding)
            var l = line.unsafe_load(i * q + i)
            fine = fine and tf_mul(l, l) > tf_mul(_OWN_SHARE, grams.unsafe_load(b * q * q + i * q + i))
    if not fine:
        line.unsafe_store(q * q + q, Float32(0.0))
        return
    small_fwd(line, 0, q, line, q * q, 1)
    small_bwd(line, 0, q, line, q * q, 1)
    line.unsafe_store(q * q + q, Float32(1.0))


def cvk_solve_kernel(grams: F32Ptr, sides: F32Ptr, work: F32Ptr, q: Int64, count: Int64):
    var b = _gid()
    if b < Int(count):
        cv_solve_cell(b, Int(q), grams, sides, work)


def _solved[DEVICE: Bool](mut kit: LinKit, grams: Int, sides: Int, who: String, what: String, mut held: List[Planar]) raises -> Int:
    """The solutions (b, q) of the b systems grams (b, q q) with the sides (b, q)."""
    var count = kit.r(sides)
    var q = kit.c(sides)
    var width = q * q + q + 1
    var rooms = LentAnswers(True)
    var gp = F32Ptr(unsafe_from_address=mx_address(kit, grams, rooms))
    var sp = F32Ptr(unsafe_from_address=mx_address(kit, sides, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, count, width, False, False)
        ctx.enqueue_function[cvk_solve_kernel](gp, sp, _dfp(made.there[0]), Int64(q), Int64(count), grid_dim=_grid(count), block_dim=GE_TPB)
        ctx.synchronize()
        held.append(made^)
    else:
        var made = Planar(count, width, False)
        var wp = F32Ptr(unsafe_from_address=made.at(0))

        def one(b: Int) {imm q, imm gp, imm sp, imm wp}:
            cv_solve_cell(b, q, gp, sp, wp)

        host_parallelize(one, count, count * q * q * q)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    var whole = KitPair(mx_lend(kit, held[len(held) - 1]).re, -1)
    var fine = mx_cols(kit, whole, width - 1, width).re
    if kit.max_word(kit.ew(OP_SCALE, fine, scalar=-1.0)) != Float32(-1.0):
        raise cx_refused(who, what)
    return mx_cols(kit, whole, q * q, q * q + q).re


struct CvCells(Movable):
    """What the cells of one batch answer: their effects (1, c) and each unit's influence over the number of units, (N, c). And given a gradient in
    the effects, those in the changes, (N, c), and in the covariates, (N, k); else -1."""
    var att: Int
    var influence: Int
    var in_moved: Int
    var in_x: Int

    def __init__(out self, att: Int, influence: Int):
        self.att = att
        self.influence = influence
        self.in_moved = -1
        self.in_x = -1


def _columns(mut kit: LinKit, x: Int, mut over: Int) raises -> Int:
    """(1, the covariates x (N, k) about their mean and over their spread); `over`: one over the spread, (1, k)."""
    var n = kit.r(x)
    var apart = kit.ew(OP_SUB, x, kit.ew(OP_SCALE, kit._sum(x, True), scalar=1.0 / Float64(n)))
    var spread = kit.ew(OP_SQRT, kit.ew(OP_SCALE, kit._sum(kit.ew(OP_SQ, apart), True), scalar=1.0 / Float64(n)))
    over = kit.ew(OP_RECIP, spread)
    return kit.hstack2(cx_ones(kit, n, 1), kit.ew(OP_MUL, apart, over))


def cv_cells[DEVICE: Bool](mut kit: LinKit, x: Int, member: Int, controls: Int, moved: Int, method: Int, who: String,
                           mut held: List[Planar], g: Int = -1) raises -> CvCells:
    """The cells of the module note: x (N, k) the covariates; member and controls (N, c) 1 and 0; moved (N, c) the changes. g (1, c): a gradient in
    the effects, whose gradients in the changes and the covariates are answered too (module note THE GRADIENTS); -1: none."""
    var over = -1
    var z = _columns(kit, x, over)
    var q = kit.c(z)
    var parts = List[KitPair](capacity=q)
    for j in range(q):  # small-loop(the covariates: the products of two columns of Z, q of them a turn)
        parts.append(KitPair(kit.ew(OP_MUL, z, mx_cols(kit, KitPair(z, -1), j, j + 1).re), -1))
    var pairs = dm_joined(kit, parts^, True).re
    var few = String("the covariates are not independent among the controls of a cohort and a time: leave one out, or take "
        + "control_group = 'not_yet_treated'")
    var e = moved
    var gram = -1
    var b = -1
    var in_z = -1  # what the gradients of the two models make of dATT / dZ, less its sign
    if method != CV_WEIGHTING:
        gram = kit.mm(controls, pairs, ta=True)
        b = _solved[DEVICE](kit, gram, kit.mm(kit.ew(OP_MUL, controls, moved), z, ta=True), who, few, held)
        e = kit.ew(OP_SUB, moved, kit.mm(z, b, tb=True))
    var ours = kit.ew(OP_DIV, member, kit._sum(member, True))
    var mean = kit._sum(kit.ew(OP_MUL, ours, e), True)
    var influence = kit.ew(OP_MUL, ours, kit.ew(OP_SUB, e, mean))
    var att = mean
    var weigh = ours  # what each unit's change counts in the effect
    var lever = kit.mm(ours, z, ta=True) if method != CV_WEIGHTING else -1
    if method != CV_REGRESSION:
        # the odds of being of the cohort, by Newton's method in every cell
        var apart = String("the covariates tell a cohort from its controls without an error: no control is like the treated; "
            + "take est_method = 'reg' or fewer covariates")
        var inside = kit.ew(OP_ADD, member, controls)
        var gamma = kit.zeros(kit.c(member), q)
        var bend = -1
        var left = -1
        var odds = -1
        var curve = -1
        var ended = False
        for _ in range(_ROUNDS):  # driver-loop: over the steps, each of all cells
            odds = kit.ew(OP_EXP, kit.mm(z, gamma, tb=True))
            var none = kit.ew(OP_RECIP, kit.ew(OP_ADDS, odds, scalar=1.0))  # 1 - p
            var share = kit.ew(OP_MUL, odds, none)
            left = kit.ew(OP_MUL, kit.ew(OP_SUB, member, share), inside)
            curve = kit.ew(OP_MUL, kit.ew(OP_MUL, share, none), inside)
            bend = kit.mm(curve, pairs, ta=True)
            if ended:
                break
            var step = _solved[DEVICE](kit, bend, kit.mm(left, z, ta=True), who, apart, held)
            gamma = kit.ew(OP_ADD, gamma, step)
            # (one round more, for the odds and the system at the coefficients that are answered)
            ended = Float64(kit.max_word(kit.ew(OP_ABS, step))) < _STILL
        if not ended:
            raise cx_refused(who, apart)
        var weights = kit.ew(OP_MUL, odds, controls)
        var theirs = kit.ew(OP_DIV, weights, kit._sum(weights, True))
        var other = kit._sum(kit.ew(OP_MUL, theirs, e), True)
        att = kit.ew(OP_SUB, att, other)
        var own = kit.ew(OP_MUL, theirs, kit.ew(OP_SUB, e, other))
        influence = kit.ew(OP_SUB, influence, own)
        var turn = _solved[DEVICE](kit, bend, kit.mm(own, z, ta=True), who, apart, held)
        influence = kit.ew(OP_SUB, influence, kit.ew(OP_MUL, left, kit.mm(z, turn, tb=True)))
        if g >= 0:
            weigh = kit.ew(OP_SUB, weigh, theirs)
            var bent = kit.ew(OP_SUB, own, kit.ew(OP_MUL, curve, kit.mm(z, turn, tb=True)))
            in_z = kit.ew(OP_ADD, kit.mm(kit.ew(OP_MUL, bent, g), gamma), kit.mm(kit.ew(OP_MUL, left, g), turn))
        if method == CV_DOUBLY_ROBUST:
            lever = kit.ew(OP_SUB, lever, kit.mm(theirs, z, ta=True))
    if method != CV_WEIGHTING:
        var turn = _solved[DEVICE](kit, gram, lever, who, few, held)
        influence = kit.ew(OP_SUB, influence, kit.ew(OP_MUL, kit.ew(OP_MUL, controls, e), kit.mm(z, turn, tb=True)))
        if g >= 0:
            weigh = kit.ew(OP_SUB, weigh, kit.ew(OP_MUL, controls, kit.mm(z, turn, tb=True)))
            var part = kit.ew(OP_ADD, kit.mm(kit.ew(OP_MUL, weigh, g), b), kit.mm(kit.ew(OP_MUL, kit.ew(OP_MUL, controls, e), g), turn))
            in_z = part if in_z < 0 else kit.ew(OP_ADD, in_z, part)
    var made = CvCells(att, influence)
    if g >= 0:
        made.in_moved = kit.ew(OP_MUL, weigh, g)
        made.in_x = kit.ew(OP_MUL, mx_cols(kit, KitPair(in_z, -1), 1, q).re, kit.ew(OP_SCALE, over, scalar=-1.0))
    return made^


def cv_all[DEVICE: Bool](mut kit: LinKit, x: Int, units: Int, count: Int, base: List[Float32], member: Int, controls: Int, moved: Int,
                         method: Int, who: String, mut held: List[Planar], g: Int = -1) raises -> CvCells:
    """`cv_cells` of every cell, each with the covariates of one time. x (units count, k): a unit's times together; `base`: the time whose
    covariates each cell reads, by its place. g (1, c): a gradient in the effects, whose gradient in the covariates lies as x does."""
    var c = len(base)
    var k = kit.c(x)
    var line = kit.reshape(x, units, count * k)
    var first = mx_cols(kit, KitPair(line, -1), 0, k).re
    var still = g < 0  # (a gradient goes to the time whose covariates a cell reads, whether another time has the same or not)
    if count > 1 and still:
        var same = List[KitPair](capacity=count)
        for _ in range(count):  # small-loop(the times)
            same.append(KitPair(first, -1))
        still = kit.max_word(kit.ew(OP_ABS, kit.ew(OP_SUB, line, dm_joined(kit, same^, True).re))) == Float32(0.0)
    if still:
        return cv_cells[DEVICE](kit, first, member, controls, moved, method, who, held)
    var atts = List[KitPair]()
    var influences = List[KitPair]()
    var in_moved = List[KitPair]()
    var in_x = List[KitPair]()
    var place = List[Float32](length=c, fill=Float32(0.0))  # where each cell's column stands among the joined ones
    var done = 0
    for t in range(count):  # driver-loop: over the base times, a batch of cells each
        var picks = List[Float32]()
        for i in range(c):  # small-loop(the cells)
            if Int(base[i]) == t:
                place[i] = Float32(done + len(picks))
                picks.append(Float32(i))
        var w = len(picks)
        if w == 0:
            if g >= 0:
                in_x.append(KitPair(kit.constant(Float32(0.0), units, k), -1))
            continue
        done += w
        var row = dm_matrix(kit, picks, 1, w)
        var one = cv_cells[DEVICE](kit, mx_cols(kit, KitPair(line, -1), t * k, (t + 1) * k).re, kit.take_cols_m(member, row, w),
                                   kit.take_cols_m(controls, row, w), kit.take_cols_m(moved, row, w), method, who, held,
                                   kit.take_cols_m(g, row, w) if g >= 0 else -1)
        atts.append(KitPair(one.att, -1))
        influences.append(KitPair(one.influence, -1))
        if g >= 0:
            in_moved.append(KitPair(one.in_moved, -1))
            in_x.append(KitPair(one.in_x, -1))
    var back = dm_matrix(kit, place, 1, c)
    var made = CvCells(kit.take_cols_m(dm_joined(kit, atts^, True).re, back, c), kit.take_cols_m(dm_joined(kit, influences^, True).re, back, c))
    if g >= 0:
        made.in_moved = kit.take_cols_m(dm_joined(kit, in_moved^, True).re, back, c)
        made.in_x = kit.reshape(dm_joined(kit, in_x^, True).re, units * count, k)
    return made^
