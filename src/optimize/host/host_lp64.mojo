# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""linprog's and milp's FLOAT64 OPERATIONS ON THE HOST COLUMN (out of optimize/host/host.mojo unchanged, lane w1434, 2027-01-01): the
primal simplex, the dual simplex, the interior-point method and the branch and bound (operations 3, 7, 8 and 9), the device column's
file being optimize/lp_spread.mojo. A file of its own: the unit linprog of a split library holds it (optimize/seam_lp64.mojo), so an
edit of one of these methods does not rebuild minimize, the quadratic programs or the differential equations. HOST ONLY."""
from std.math import ceildiv

from core.d64_words import dw
from core.host_parallel import host_parallelize
from optimize.dual_simplex_body import (
    opt_dual_simplex_iscratch, opt_dual_simplex_one, opt_dual_simplex_problem, opt_dual_simplex_scratch,
)
from optimize.host.host_words import _tasks, _words32
from optimize.ipm_body import opt_ipm_iscratch, opt_ipm_one, opt_ipm_problem, opt_ipm_scratch
from optimize.linalg_body import PI
from optimize.milp_body import opt_milp_iscratch, opt_milp_one, opt_milp_problem, opt_milp_scratch
from optimize.primal_simplex_body import opt_simplex_iscratch, opt_simplex_one, opt_simplex_problem, opt_simplex_scratch
from optimize.simplex_body import PW
from optimize.words import (
    OPT_OP_DUAL_SIMPLEX, OPT_OP_IPM, OPT_OP_MILP, OPT_OP_SIMPLEX, SW_BATCH, SW_MAX_ITER, SW_MEQ, SW_MUB, SW_N, WW_DEPTH,
    opt_lp_spread,
)


def optimize_lp64_host(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operations 3, 7, 8 and 9 on the host (lane w747: was the primal simplex's alone): chunks of problems, each the
    operation's body, the one the device kernel runs (`opt_simplex_problem`, optimize/primal_simplex_body.mojo;
    `opt_dual_simplex_problem`, optimize/dual_simplex_body.mojo; `opt_ipm_problem`, optimize/ipm_body.mojo;
    `opt_milp_problem`, optimize/milp_body.mojo), over
    binary64 words (core/d64_words.mojo: native double here). The caller's float64 arrays are read and written in
    place as their words; each task owns one problem's workspace, reused across its chunk. `op` is read once per
    problem."""
    var n = p[SW_N]
    var mub = p[SW_MUB]
    var meq = p[SW_MEQ]
    var batch = p[SW_BATCH]
    var maxiter = p[SW_MAX_ITER]
    var m = mub + meq
    var words = _words32(p)
    var tolw = List[UInt64](capacity=len(f))
    for i in range(len(f)):  # small-loop(the operation's two or three tolerances, as their words)
        tolw.append(dw(f[i]))
    var per = opt_simplex_scratch(n, mub, meq)
    var iper = opt_simplex_iscratch(n, mub, meq)
    if op == OPT_OP_DUAL_SIMPLEX:
        per = opt_dual_simplex_scratch(n, mub, meq)
        iper = opt_dual_simplex_iscratch(n, mub, meq)
    elif op == OPT_OP_IPM:
        per = opt_ipm_scratch(n, mub, meq)
        iper = opt_ipm_iscratch(n, mub, meq)
    # operation 9 (the integer programs) has an eleventh address, the integrality words, and its path's depth
    var a10 = a[0]
    if op == OPT_OP_MILP:
        per = opt_milp_scratch(n, mub, meq, p[WW_DEPTH])
        iper = opt_milp_iscratch(n, mub, meq, p[WW_DEPTH])
        a10 = a[10]
    var tasks = _tasks(batch, (m + n) * (m + 2 * n) * max(min(maxiter, 64), 1))
    var chunk = ceildiv(batch, tasks)
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]
    var a6 = a[6]
    var a7 = a[7]
    var a8 = a[8]
    var a9 = a[9]
    var pi_addr = Int(words.unsafe_ptr())
    var pf_addr = Int(tolw.unsafe_ptr())
    if opt_lp_spread(op, n, mub, meq, batch):
        # lane w996, THE COST RULE (optimize/words.mojo `opt_lp_spread`; the device column takes the same branch,
        # optimize/lp_spread.mojo): problems this large run one after another, each stage of the method across the
        # host's workers (the bodies' `opt_*_one[True]`), where the tasks below give a problem one thread. The cells
        # and their order are the same, so the words are; one compare a call
        var one = List[UInt64](length=max(per, 1), fill=UInt64(0))
        var one_i = List[Int32](length=max(iper, 1), fill=Int32(0))
        var wp = PW(unsafe_from_address=Int(one.unsafe_ptr()))
        var wq = PI(unsafe_from_address=Int(one_i.unsafe_ptr()))
        var c = PW(unsafe_from_address=a0)
        var aub = PW(unsafe_from_address=a1)
        var bub = PW(unsafe_from_address=a2)
        var aeq = PW(unsafe_from_address=a3)
        var beq = PW(unsafe_from_address=a4)
        var lb = PW(unsafe_from_address=a5)
        var ub = PW(unsafe_from_address=a6)
        var xo = PW(unsafe_from_address=a7)
        var dual = PW(unsafe_from_address=a8)
        var info = PW(unsafe_from_address=a9)
        var pw = PI(unsafe_from_address=pi_addr)
        var pf = PW(unsafe_from_address=pf_addr)
        for b in range(batch):  # driver-loop: over the problems of the batch, one after another
            if op == OPT_OP_DUAL_SIMPLEX:
                opt_dual_simplex_one[True](b, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, wp, wq)
            elif op == OPT_OP_MILP:
                opt_milp_one[True](b, c, aub, bub, aeq, beq, lb, ub, PW(unsafe_from_address=a10), xo, dual, info, pw, pf,
                                   wp, wq)
            elif op == OPT_OP_SIMPLEX:
                opt_simplex_one[True](b, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, wp, wq)
            else:
                opt_ipm_one[True](b, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, wp, wq)
        _ = one^
        _ = one_i^
        _ = words^
        _ = tolw^
        return

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm a8, imm a9, imm pi_addr,
                      imm pf_addr, imm per, imm iper, imm chunk, imm batch, imm op, imm a10}:
        var ws = List[UInt64](length=max(per, 1), fill=UInt64(0))
        var wsi = List[Int32](length=max(iper, 1), fill=Int32(0))
        var wp = PW(unsafe_from_address=Int(ws.unsafe_ptr()))
        var wq = PI(unsafe_from_address=Int(wsi.unsafe_ptr()))
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's problems)
            if op == OPT_OP_DUAL_SIMPLEX:
                opt_dual_simplex_problem(b, PW(unsafe_from_address=a0), PW(unsafe_from_address=a1),
                                         PW(unsafe_from_address=a2), PW(unsafe_from_address=a3),
                                         PW(unsafe_from_address=a4), PW(unsafe_from_address=a5),
                                         PW(unsafe_from_address=a6), PW(unsafe_from_address=a7),
                                         PW(unsafe_from_address=a8), PW(unsafe_from_address=a9),
                                         PI(unsafe_from_address=pi_addr), PW(unsafe_from_address=pf_addr), wp, wq)
            elif op == OPT_OP_MILP:
                opt_milp_problem(b, PW(unsafe_from_address=a0), PW(unsafe_from_address=a1),
                                 PW(unsafe_from_address=a2), PW(unsafe_from_address=a3),
                                 PW(unsafe_from_address=a4), PW(unsafe_from_address=a5),
                                 PW(unsafe_from_address=a6), PW(unsafe_from_address=a10),
                                 PW(unsafe_from_address=a7), PW(unsafe_from_address=a8),
                                 PW(unsafe_from_address=a9), PI(unsafe_from_address=pi_addr),
                                 PW(unsafe_from_address=pf_addr), wp, wq)
            elif op == OPT_OP_IPM:
                opt_ipm_problem(b, PW(unsafe_from_address=a0), PW(unsafe_from_address=a1),
                                PW(unsafe_from_address=a2), PW(unsafe_from_address=a3),
                                PW(unsafe_from_address=a4), PW(unsafe_from_address=a5),
                                PW(unsafe_from_address=a6), PW(unsafe_from_address=a7),
                                PW(unsafe_from_address=a8), PW(unsafe_from_address=a9),
                                PI(unsafe_from_address=pi_addr), PW(unsafe_from_address=pf_addr), wp, wq)
            else:
                opt_simplex_problem(b, PW(unsafe_from_address=a0), PW(unsafe_from_address=a1),
                                    PW(unsafe_from_address=a2), PW(unsafe_from_address=a3),
                                    PW(unsafe_from_address=a4), PW(unsafe_from_address=a5),
                                    PW(unsafe_from_address=a6), PW(unsafe_from_address=a7),
                                    PW(unsafe_from_address=a8), PW(unsafe_from_address=a9),
                                    PI(unsafe_from_address=pi_addr), PW(unsafe_from_address=pf_addr), wp, wq)
        _ = ws^
        _ = wsi^

    host_parallelize(task, tasks)
    _ = words^
    _ = tolw^
