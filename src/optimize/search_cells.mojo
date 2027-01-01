# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The units optimize/search_run.mojo launches (lane w750, 2026-12-23): one operation code, a compile-time parameter, per
body, so a kernel holds one body. a: the call's floats; q: its ints; s: what its launches read and write; ws: the unit's
own scratch. Each body's file states its words."""
from optimize.asked_cells import asked_method_unit, asked_simplex_unit, matrix_times_unit  # lanes w1254, w1432
from optimize.cobyla_body import cobyla_unit
from optimize.cobyqa_body import cobyqa_unit
from optimize.dense_steps import dense_unit
from optimize.direct_body import (
    direct_choose_unit, direct_close_unit, direct_end_unit, direct_mark_unit, direct_open_unit, direct_place_unit,
    direct_plan_unit, direct_scan_unit, direct_split_unit, direct_value_unit, pool_rules_unit, pool_unit,
    pool_value_unit,
)
from optimize.evolve_body import (
    de_fold_unit, de_judge_unit, de_mean_unit, de_place_unit, de_score_unit, de_show_unit, de_spread_unit,
    de_trial_unit, de_walk_unit, grid_axis_unit, grid_fold_unit, grid_value_unit,
)
from optimize.evolve_body import grid_best_unit  # lane w1278
from optimize.asked_cells import AK_LEN  # lane w1318: SU_ASKED_FREE_START
from optimize.free_body import free_point_unit, free_start_unit
from optimize.hops_body import (
    HOP_BFGS, HOP_COBYLA, HOP_COBYQA, HOP_LBFGS, HOP_LINE, HOP_TRUST, anneal_unit, hop_unit,
)
from optimize.hops_asked_body import anneal_asked_unit, hop_asked_unit  # lane w1264
from optimize.linalg_body import PF, PI
from optimize.many_asked_cells import (  # lane w1264
    de_asked_copy_unit, de_asked_step_take_unit, de_asked_step_unit, de_asked_step_value_unit, de_asked_take_unit,
    de_asked_trial_unit, de_asked_value_unit, difference_ask_unit, difference_base_ask_unit, difference_base_take_unit,
    difference_take_unit, direct_open_ask_unit, direct_open_take_unit, direct_value_ask_unit, direct_value_take_unit,
    grid_ask_unit, grid_take_unit, line_asked_unit, pool_ask_unit, pool_rules_ask_unit, pool_rules_take_unit, pool_take_unit,
    simplicial_ask_unit, slope_take_unit,
)
from optimize.qap_body import (
    fq_gradient_unit, fq_move_unit, fq_random_unit, fq_score_unit, fq_spread_unit, fq_step_row_unit,
    fq_step_spread_unit, fq_step_unit, two_opt_unit,
)
from optimize.qap_body import (  # lane w996: the randomized start in units
    fq_random_mean_unit, fq_random_rows_unit, fq_sink_cols_unit, fq_sink_rows_unit, fq_sink_settle_unit,
)
from optimize.one_cells import one_load_unit, one_out_unit, one_seed_unit, one_tangent_unit, one_value_unit  # lane w996
from optimize.open_root_body import open_unit
from optimize.root_body import ROOT_HALLEY, ROOT_NEWTON, ROOT_SECANT
from optimize.roots_body import HELD_KEPT, HELD_SOLVED, ROOT_KRYLOV, root_asked_unit, root_unit
from optimize.free_asked_body import free_asked_unit  # lane w1254
from optimize.robust_body import (  # lane w1432
    robust_bin_sum_unit, robust_bin_unit, robust_cross_unit, robust_fold_unit, robust_member_unit, robust_near_unit, robust_part_unit,
    robust_scan_unit, robust_value_unit, robust_weigh_unit,
)
from optimize.rules_body import rules_asked_unit, rules_start_unit, rules_unit
from optimize.simplicial_body import complex_pool_unit, simplicial_pool_unit, simplicial_value_unit
from optimize.start_test_body import start_test_unit  # lane w1332
from optimize.tools_body import (
    bounded_unit, difference_base_unit, difference_unit, rosen_unit, search_line_unit, slope_unit,
)
from optimize.trf_linear_body import trf_linear_unit
from optimize.trust_rules_body import trust_asked_unit, trust_rules_unit

#: root_unit's method m is code SU_ROOT + m (optimize/roots_body.mojo ROOT_*, at most 15)
comptime SU_ROOT = 0
comptime SU_DE_PLACE = 16
comptime SU_DE_SCORE = 17
comptime SU_DE_TRIAL = 18
comptime SU_DE_FOLD = 19
comptime SU_DE_MEAN = 20
comptime SU_DE_SPREAD = 21
comptime SU_DE_JUDGE = 22
comptime SU_GRID_VALUE = 23
comptime SU_GRID_FOLD = 24
comptime SU_HOP_BFGS = 25
comptime SU_HOP_LBFGS = 26
comptime SU_ANNEAL = 27
comptime SU_DIRECT_OPEN = 28
comptime SU_POOL_VALUE = 29
comptime SU_POOL = 30
comptime SU_LINE = 31
comptime SU_DIFFERENCE = 32
comptime SU_SLOPE = 33
comptime SU_ROSEN = 34
comptime SU_BOUNDED = 35
comptime SU_FQ_SPREAD = 36
comptime SU_FQ_GRADIENT = 37
comptime SU_FQ_STEP_SPREAD = 38
comptime SU_FQ_STEP_ROW = 39
comptime SU_FQ_STEP = 40
comptime SU_FQ_MOVE = 41
comptime SU_FQ_RANDOM = 42
comptime SU_FQ_SCORE = 43
comptime SU_TWO_OPT = 44
comptime SU_RULES = 45
comptime SU_DE_SHOW = 46
comptime SU_GRID_AXIS = 47
#: root's krylov with the inner method RK_* is code SU_KRYLOV + RK_* (six of them: a kernel holds one inner solver)
comptime SU_KRYLOV = 48
comptime SU_KRYLOV_LAST = 53
comptime SU_TRF = 54
comptime SU_TRF_LSMR = 55
comptime SU_DE_WALK = 56
comptime SU_DIRECT_SCAN = 57
comptime SU_DIRECT_CHOOSE = 58
comptime SU_DIRECT_MARK = 59
comptime SU_DIRECT_PLAN = 60
comptime SU_DIRECT_PLACE = 61
comptime SU_DIRECT_VALUE = 62
comptime SU_DIRECT_SPLIT = 63
comptime SU_DIRECT_END = 64
comptime SU_DIRECT_CLOSE = 65
#: optimize.newton's three methods, a start a unit
comptime SU_OPEN_NEWTON = 66
comptime SU_OPEN_SECANT = 67
comptime SU_OPEN_HALLEY = 68
comptime SU_DIFFERENCE_BASE = 69
#: minimize's methods without derivatives (lane w787): a first interpolation point a unit, then a start a unit
comptime SU_FREE_POINT = 70
comptime SU_COBYLA = 71
comptime SU_COBYQA = 72
#: shgo's simplicial complex (lane w787), a vertex a unit
comptime SU_SIMPLICIAL_VALUE = 73
comptime SU_SIMPLICIAL_POOL = 74
#: basinhopping by minimize's other methods (lane w787), a walk a unit
comptime SU_HOP_LINE = 75
comptime SU_HOP_TRUST = 76
comptime SU_HOP_COBYLA = 77
comptime SU_HOP_COBYQA = 80
#: dual_annealing by minimize's other methods (lane w795), a walk a unit
comptime SU_ANNEAL_BFGS = 81
comptime SU_ANNEAL_LINE = 82
comptime SU_ANNEAL_TRUST = 83
comptime SU_ANNEAL_COBYLA = 84
comptime SU_ANNEAL_COBYQA = 85
#: shgo's constraints at the sampled points, and the pool of a complex given by its edges (lane w795), a point a unit
comptime SU_POOL_RULES = 78
comptime SU_COMPLEX_POOL = 79
#: trust-constr with constraints that are programs, and with a kept Hessian (lane w813), a problem a unit
comptime SU_TRUST_RULES = 86
comptime SU_TRUST_QUASI = 87
#: root's krylov under a preconditioner, SU_KRYLOV_HELD + RK_* (lane w813; no minres: root_fn_entry.mojo refuses it)
comptime SU_KRYLOV_HELD = 88
comptime SU_KRYLOV_HELD_LAST = 93
#: a time of an OdeSolution (lane w813)
comptime SU_DENSE = 94
#: root's krylov under the inverse of another KrylovJacobian, SU_KRYLOV_SOLVED + RK_* (no minres, likewise)
comptime SU_KRYLOV_SOLVED = 95
comptime SU_KRYLOV_SOLVED_LAST = 100
#: trust-constr and SLSQP with a derivative that is a finite difference (lane w829: optimize/difference_body.mojo)
comptime SU_TRUST_DIFF = 101
comptime SU_TRUST_QUASI_DIFF = 102
comptime SU_RULES_DIFF = 103
#: trust-constr with a constraint's Hessian kept by BFGS or SR1 (lane w835), without and with the objective's
comptime SU_TRUST_LEARN = 104
comptime SU_TRUST_QUASI_LEARN = 105
#: quadratic_assignment's randomized start in units (lane w996; optimize/qap_body.mojo `fq_random_unit`'s note):
#: SU_FQ_RANDOM is its first part, the random matrix
comptime SU_FQ_RANDOM_ROWS = 106
comptime SU_FQ_SINK_COLS = 107
comptime SU_FQ_SINK_ROWS = 108
comptime SU_FQ_SINK_SETTLE = 109
comptime SU_FQ_RANDOM_MEAN = 110
#: a program of one variable over its data, a thread a word of what an instruction makes (lane w996;
#: optimize/scalar_device.mojo)
comptime SU_ONE_LOAD = 111
comptime SU_ONE_VALUE = 112
comptime SU_ONE_SEED = 113
comptime SU_ONE_TANGENT = 114
comptime SU_ONE_OUT = 115
#: a run of a solve whose programs call the library (lane w1254; optimize/asked_cells.mojo), a problem a unit: operation 5's
#: method m is code SU_ASKED_METHOD + m (optimize/words.mojo MIN_*, under 48)
comptime SU_ASKED_METHOD = 128
comptime SU_ASKED_METHOD_LAST = 175
#: SLSQP's, and a constraint's rows at a start; COBYLA's and COBYQA's; trust-constr's: with the objective's kept Hessian, with
#: a constraint's, with both
comptime SU_ASKED_RULES = 176
comptime SU_ASKED_START = 177
comptime SU_ASKED_COBYLA = 178
comptime SU_ASKED_COBYQA = 179
comptime SU_ASKED_TRUST = 180
comptime SU_ASKED_TRUST_QUASI = 181
comptime SU_ASKED_TRUST_LEARN = 182
comptime SU_ASKED_TRUST_BOTH = 183
#: the searches over many points of a function that calls the library, a unit that asks and one that takes (lane w1264;
#: optimize/many_asked_cells.mojo): differential_evolution (deferred: 184 to 186; immediate: 187 to 190), brute, direct, shgo,
#: approx_fprime and check_grad; then the chains, solved in rounds: line_search, basinhopping, dual_annealing (optimize/hops_body.mojo),
#: and Nelder-Mead whose iterates are kept (optimize/asked_cells.mojo `asked_simplex_unit`)
comptime SU_DE_ASKED_TRIAL = 184
comptime SU_DE_ASKED_VALUE = 185
comptime SU_DE_ASKED_TAKE = 186
comptime SU_DE_ASKED_COPY = 187
comptime SU_DE_ASKED_STEP = 188
comptime SU_DE_ASKED_STEP_VALUE = 189
comptime SU_DE_ASKED_STEP_TAKE = 190
comptime SU_GRID_ASK = 191
comptime SU_GRID_TAKE = 192
comptime SU_DIRECT_OPEN_ASK = 193
comptime SU_DIRECT_OPEN_TAKE = 194
comptime SU_DIRECT_VALUE_ASK = 195
comptime SU_DIRECT_VALUE_TAKE = 196
comptime SU_POOL_ASK = 197
comptime SU_POOL_TAKE = 198
comptime SU_SIMPLICIAL_ASK = 199
comptime SU_POOL_RULES_ASK = 200
comptime SU_POOL_RULES_TAKE = 201
comptime SU_DIFFERENCE_BASE_ASK = 202
comptime SU_DIFFERENCE_BASE_TAKE = 203
comptime SU_DIFFERENCE_ASK = 204
comptime SU_DIFFERENCE_TAKE = 205
comptime SU_SLOPE_TAKE = 206
comptime SU_ASKED_LINE = 207
comptime SU_ASKED_HOP = 208
comptime SU_ASKED_ANNEAL = 209
comptime SU_ASKED_SIMPLEX = 210
#: lane w1278: brute's best point written where a session on a device keeps it (optimize/evolve_body.mojo `grid_best_unit`)
comptime SU_GRID_BEST = 211
#: lane w1318: COBYLA's and COBYQA's starts from the caller's own that lie on the device (optimize/free_body.mojo
#: `free_start_unit`), a problem a unit; and of a solve in rounds, whose ints begin with the AK_* ones
comptime SU_FREE_START = 212
comptime SU_ASKED_FREE_START = 213
#: lane w1332: a start that lies on the device against the linear rows it must meet and its bounds, a start a unit
comptime SU_START_TEST = 214
#: lane w1432: minimize_robust's scenarios at a solution: every one of them, and the ones named (optimize/robust_body.mojo)
comptime SU_ROBUST_SCAN = 215
comptime SU_ROBUST_MEMBER = 216
#: and the sums over all of them (a mean, a tail of more than a solve has rows for)
comptime SU_ROBUST_VALUE = 217
comptime SU_ROBUST_BIN = 218
comptime SU_ROBUST_BIN_SUM = 219
comptime SU_ROBUST_WEIGH = 220
comptime SU_ROBUST_NEAR = 221
comptime SU_ROBUST_CROSS = 222
comptime SU_ROBUST_PART = 223
comptime SU_ROBUST_FOLD = 224
#: lane w1432: a row of a matrix in `s` times the vector behind it (optimize/asked_cells.mojo `matrix_times_unit`)
comptime SU_MATRIX_TIMES = 225
#: the root finders' units whose program calls the library (lane w1255; optimize/roots_asked.mojo): code SU_ROOT_ASKED + the
#: code above of the same unit (SU_ROOT .., SU_KRYLOV .., SU_KRYLOV_HELD .., SU_KRYLOV_SOLVED ..), the last of all
comptime SU_ROOT_ASKED = 1024


@always_inline
def search_unit[OP: Int](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Unit t of OP."""
    comptime if OP < SU_DE_PLACE:
        root_unit[OP - SU_ROOT](t, a, q, s, ws)
    elif OP >= SU_KRYLOV and OP <= SU_KRYLOV_LAST:
        root_unit[ROOT_KRYLOV, OP - SU_KRYLOV](t, a, q, s, ws)
    elif OP == SU_TRF:
        trf_linear_unit[False](t, a, q, s, ws)
    elif OP == SU_TRF_LSMR:
        trf_linear_unit[True](t, a, q, s, ws)
    elif OP == SU_DE_PLACE:
        de_place_unit(t, a, q, s, ws)
    elif OP == SU_DE_SCORE:
        de_score_unit(t, a, q, s, ws)
    elif OP == SU_DE_TRIAL:
        de_trial_unit(t, a, q, s, ws)
    elif OP == SU_DE_WALK:
        de_walk_unit(t, a, q, s, ws)
    elif OP == SU_DE_FOLD:
        de_fold_unit(t, a, q, s, ws)
    elif OP == SU_DE_MEAN:
        de_mean_unit(t, a, q, s, ws)
    elif OP == SU_DE_SPREAD:
        de_spread_unit(t, a, q, s, ws)
    elif OP == SU_DE_JUDGE:
        de_judge_unit(t, a, q, s, ws)
    elif OP == SU_GRID_VALUE:
        grid_value_unit(t, a, q, s, ws)
    elif OP == SU_GRID_FOLD:
        grid_fold_unit(t, a, q, s, ws)
    elif OP == SU_HOP_BFGS:
        hop_unit[HOP_BFGS](t, a, q, s, ws)
    elif OP == SU_HOP_LBFGS:
        hop_unit[HOP_LBFGS](t, a, q, s, ws)
    elif OP == SU_HOP_LINE:
        hop_unit[HOP_LINE](t, a, q, s, ws)
    elif OP == SU_HOP_TRUST:
        hop_unit[HOP_TRUST](t, a, q, s, ws)
    elif OP == SU_HOP_COBYLA:
        hop_unit[HOP_COBYLA](t, a, q, s, ws)
    elif OP == SU_HOP_COBYQA:
        hop_unit[HOP_COBYQA](t, a, q, s, ws)
    elif OP == SU_ANNEAL:
        anneal_unit[HOP_LBFGS](t, a, q, s, ws)
    elif OP == SU_ANNEAL_BFGS:
        anneal_unit[HOP_BFGS](t, a, q, s, ws)
    elif OP == SU_ANNEAL_LINE:
        anneal_unit[HOP_LINE](t, a, q, s, ws)
    elif OP == SU_ANNEAL_TRUST:
        anneal_unit[HOP_TRUST](t, a, q, s, ws)
    elif OP == SU_ANNEAL_COBYLA:
        anneal_unit[HOP_COBYLA](t, a, q, s, ws)
    elif OP == SU_ANNEAL_COBYQA:
        anneal_unit[HOP_COBYQA](t, a, q, s, ws)
    elif OP == SU_DIRECT_OPEN:
        direct_open_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_SCAN:
        direct_scan_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_CHOOSE:
        direct_choose_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_MARK:
        direct_mark_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_PLAN:
        direct_plan_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_PLACE:
        direct_place_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_VALUE:
        direct_value_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_SPLIT:
        direct_split_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_END:
        direct_end_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_CLOSE:
        direct_close_unit(t, a, q, s, ws)
    elif OP == SU_POOL_VALUE:
        pool_value_unit(t, a, q, s, ws)
    elif OP == SU_POOL:
        pool_unit(t, a, q, s, ws)
    elif OP == SU_LINE:
        search_line_unit(t, a, q, s, ws)
    elif OP == SU_DIFFERENCE:
        difference_unit(t, a, q, s, ws)
    elif OP == SU_DIFFERENCE_BASE:
        difference_base_unit(t, a, q, s, ws)
    elif OP == SU_OPEN_NEWTON:
        open_unit[ROOT_NEWTON](t, a, q, s, ws)
    elif OP == SU_OPEN_SECANT:
        open_unit[ROOT_SECANT](t, a, q, s, ws)
    elif OP == SU_OPEN_HALLEY:
        open_unit[ROOT_HALLEY](t, a, q, s, ws)
    elif OP == SU_SLOPE:
        slope_unit(t, a, q, s, ws)
    elif OP == SU_ROSEN:
        rosen_unit(t, a, q, s, ws)
    elif OP == SU_BOUNDED:
        bounded_unit(t, a, q, s, ws)
    elif OP == SU_FQ_SPREAD:
        fq_spread_unit(t, a, q, s, ws)
    elif OP == SU_FQ_GRADIENT:
        fq_gradient_unit(t, a, q, s, ws)
    elif OP == SU_FQ_STEP_SPREAD:
        fq_step_spread_unit(t, a, q, s, ws)
    elif OP == SU_FQ_STEP_ROW:
        fq_step_row_unit(t, a, q, s, ws)
    elif OP == SU_FQ_STEP:
        fq_step_unit(t, a, q, s, ws)
    elif OP == SU_FQ_MOVE:
        fq_move_unit(t, a, q, s, ws)
    elif OP == SU_FQ_RANDOM:
        fq_random_unit(t, a, q, s, ws)
    elif OP == SU_FQ_RANDOM_ROWS:
        fq_random_rows_unit(t, a, q, s, ws)
    elif OP == SU_FQ_SINK_COLS:
        fq_sink_cols_unit(t, a, q, s, ws)
    elif OP == SU_FQ_SINK_ROWS:
        fq_sink_rows_unit(t, a, q, s, ws)
    elif OP == SU_FQ_SINK_SETTLE:
        fq_sink_settle_unit(t, a, q, s, ws)
    elif OP == SU_FQ_RANDOM_MEAN:
        fq_random_mean_unit(t, a, q, s, ws)
    elif OP == SU_ONE_LOAD:
        one_load_unit(t, a, q, s, ws)
    elif OP == SU_ONE_VALUE:
        one_value_unit(t, a, q, s, ws)
    elif OP == SU_ONE_SEED:
        one_seed_unit(t, a, q, s, ws)
    elif OP == SU_ONE_TANGENT:
        one_tangent_unit(t, a, q, s, ws)
    elif OP == SU_ONE_OUT:
        one_out_unit(t, a, q, s, ws)
    elif OP == SU_FQ_SCORE:
        fq_score_unit(t, a, q, s, ws)
    elif OP == SU_GRID_AXIS:
        grid_axis_unit(t, a, q, s, ws)
    elif OP == SU_DE_SHOW:
        de_show_unit(t, a, q, s, ws)
    elif OP == SU_TWO_OPT:
        two_opt_unit(t, a, q, s, ws)
    elif OP == SU_FREE_POINT:
        free_point_unit(t, a, q, s, ws)
    elif OP == SU_COBYLA:
        cobyla_unit(t, a, q, s, ws)
    elif OP == SU_COBYQA:
        cobyqa_unit(t, a, q, s, ws)
    elif OP == SU_SIMPLICIAL_VALUE:
        simplicial_value_unit(t, a, q, s, ws)
    elif OP == SU_SIMPLICIAL_POOL:
        simplicial_pool_unit(t, a, q, s, ws)
    elif OP == SU_POOL_RULES:
        pool_rules_unit(t, a, q, s, ws)
    elif OP == SU_COMPLEX_POOL:
        complex_pool_unit(t, a, q, s, ws)
    elif OP == SU_TRUST_RULES:
        trust_rules_unit[False](t, a, q, s, ws)
    elif OP == SU_TRUST_QUASI:
        trust_rules_unit[True](t, a, q, s, ws)
    elif OP >= SU_KRYLOV_HELD and OP <= SU_KRYLOV_HELD_LAST:
        root_unit[ROOT_KRYLOV, OP - SU_KRYLOV_HELD, HELD_KEPT](t, a, q, s, ws)
    elif OP >= SU_KRYLOV_SOLVED and OP <= SU_KRYLOV_SOLVED_LAST:
        root_unit[ROOT_KRYLOV, OP - SU_KRYLOV_SOLVED, HELD_SOLVED](t, a, q, s, ws)
    elif OP == SU_DENSE:
        dense_unit(t, a, q, s, ws)
    elif OP == SU_TRUST_DIFF:
        trust_rules_unit[False, True](t, a, q, s, ws)
    elif OP == SU_TRUST_QUASI_DIFF:
        trust_rules_unit[True, True](t, a, q, s, ws)
    elif OP == SU_RULES_DIFF:
        rules_unit[True](t, a, q, s, ws)
    elif OP == SU_TRUST_LEARN:
        trust_rules_unit[False, True, True](t, a, q, s, ws)
    elif OP == SU_TRUST_QUASI_LEARN:
        trust_rules_unit[True, True, True](t, a, q, s, ws)
    elif OP >= SU_ASKED_METHOD and OP <= SU_ASKED_METHOD_LAST:
        asked_method_unit[OP - SU_ASKED_METHOD](t, a, q, s, ws)
    elif OP == SU_ASKED_RULES:
        rules_asked_unit(t, a, q, s, ws)
    elif OP == SU_ASKED_START:
        rules_start_unit(t, a, q, s, ws)
    elif OP == SU_ASKED_COBYLA:
        free_asked_unit[True](t, a, q, s, ws)
    elif OP == SU_ASKED_COBYQA:
        free_asked_unit[False](t, a, q, s, ws)
    elif OP == SU_ASKED_TRUST:
        trust_asked_unit[False, False](t, a, q, s, ws)
    elif OP == SU_ASKED_TRUST_QUASI:
        trust_asked_unit[True, False](t, a, q, s, ws)
    elif OP == SU_ASKED_TRUST_LEARN:
        trust_asked_unit[False, True](t, a, q, s, ws)
    elif OP == SU_ASKED_TRUST_BOTH:
        trust_asked_unit[True, True](t, a, q, s, ws)
    elif OP == SU_DE_ASKED_TRIAL:
        de_asked_trial_unit(t, a, q, s, ws)
    elif OP == SU_DE_ASKED_VALUE:
        de_asked_value_unit(t, a, q, s, ws)
    elif OP == SU_DE_ASKED_TAKE:
        de_asked_take_unit(t, a, q, s, ws)
    elif OP == SU_DE_ASKED_COPY:
        de_asked_copy_unit(t, a, q, s, ws)
    elif OP == SU_DE_ASKED_STEP:
        de_asked_step_unit(t, a, q, s, ws)
    elif OP == SU_DE_ASKED_STEP_VALUE:
        de_asked_step_value_unit(t, a, q, s, ws)
    elif OP == SU_DE_ASKED_STEP_TAKE:
        de_asked_step_take_unit(t, a, q, s, ws)
    elif OP == SU_GRID_ASK:
        grid_ask_unit(t, a, q, s, ws)
    elif OP == SU_GRID_TAKE:
        grid_take_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_OPEN_ASK:
        direct_open_ask_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_OPEN_TAKE:
        direct_open_take_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_VALUE_ASK:
        direct_value_ask_unit(t, a, q, s, ws)
    elif OP == SU_DIRECT_VALUE_TAKE:
        direct_value_take_unit(t, a, q, s, ws)
    elif OP == SU_POOL_ASK:
        pool_ask_unit(t, a, q, s, ws)
    elif OP == SU_POOL_TAKE:
        pool_take_unit(t, a, q, s, ws)
    elif OP == SU_SIMPLICIAL_ASK:
        simplicial_ask_unit(t, a, q, s, ws)
    elif OP == SU_POOL_RULES_ASK:
        pool_rules_ask_unit(t, a, q, s, ws)
    elif OP == SU_POOL_RULES_TAKE:
        pool_rules_take_unit(t, a, q, s, ws)
    elif OP == SU_DIFFERENCE_BASE_ASK:
        difference_base_ask_unit(t, a, q, s, ws)
    elif OP == SU_DIFFERENCE_BASE_TAKE:
        difference_base_take_unit(t, a, q, s, ws)
    elif OP == SU_DIFFERENCE_ASK:
        difference_ask_unit(t, a, q, s, ws)
    elif OP == SU_DIFFERENCE_TAKE:
        difference_take_unit(t, a, q, s, ws)
    elif OP == SU_SLOPE_TAKE:
        slope_take_unit(t, a, q, s, ws)
    elif OP == SU_ASKED_LINE:
        line_asked_unit(t, a, q, s, ws)
    elif OP == SU_ASKED_HOP:
        hop_asked_unit(t, a, q, s, ws)
    elif OP == SU_ASKED_ANNEAL:
        anneal_asked_unit(t, a, q, s, ws)
    elif OP == SU_ASKED_SIMPLEX:
        asked_simplex_unit(t, a, q, s, ws)
    elif OP == SU_GRID_BEST:
        grid_best_unit(t, a, q, s, ws)
    elif OP == SU_FREE_START:
        free_start_unit[0](t, a, q, s, ws)
    elif OP == SU_ASKED_FREE_START:
        free_start_unit[AK_LEN](t, a, q, s, ws)
    elif OP == SU_START_TEST:
        start_test_unit(t, a, q, s, ws)
    elif OP == SU_ROBUST_SCAN:
        robust_scan_unit(t, a, q, s, ws)
    elif OP == SU_ROBUST_MEMBER:
        robust_member_unit(t, a, q, s, ws)
    elif OP == SU_ROBUST_VALUE:
        robust_value_unit(t, a, q, s, ws)
    elif OP == SU_ROBUST_BIN:
        robust_bin_unit(t, q, s)
    elif OP == SU_ROBUST_BIN_SUM:
        robust_bin_sum_unit(t, q, s)
    elif OP == SU_ROBUST_WEIGH:
        robust_weigh_unit(t, q, s)
    elif OP == SU_ROBUST_NEAR:
        robust_near_unit(t, q, s)
    elif OP == SU_ROBUST_CROSS:
        robust_cross_unit(t, q, s)
    elif OP == SU_ROBUST_PART:
        robust_part_unit(t, a, q, s, ws)
    elif OP == SU_ROBUST_FOLD:
        robust_fold_unit(t, q, s)
    elif OP == SU_MATRIX_TIMES:
        matrix_times_unit(t, q, s)
    elif OP >= SU_ROOT_ASKED + SU_KRYLOV_SOLVED:
        root_asked_unit[ROOT_KRYLOV, OP - SU_ROOT_ASKED - SU_KRYLOV_SOLVED, HELD_SOLVED](t, a, q, s)
    elif OP >= SU_ROOT_ASKED + SU_KRYLOV_HELD:
        root_asked_unit[ROOT_KRYLOV, OP - SU_ROOT_ASKED - SU_KRYLOV_HELD, HELD_KEPT](t, a, q, s)
    elif OP >= SU_ROOT_ASKED + SU_KRYLOV:
        root_asked_unit[ROOT_KRYLOV, OP - SU_ROOT_ASKED - SU_KRYLOV](t, a, q, s)
    elif OP >= SU_ROOT_ASKED:
        root_asked_unit[OP - SU_ROOT_ASKED - SU_ROOT](t, a, q, s)
    else:
        rules_unit(t, a, q, s, ws)
