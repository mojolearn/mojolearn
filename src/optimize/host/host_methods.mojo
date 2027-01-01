# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""minimize's other methods on the host column (lane w730): operation 5 of the table (optimize/words.mojo), chunks of
problems over the host pool as optimize/host/host.mojo's operation 4, each problem
optimize/method_problem.mojo's body, the device kernel's. HOST ONLY: no GPU import. The task count decides which
thread solves a problem, never what it computes."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from optimize.host.host_words import _f, _words32, _floats32, _tasks
from optimize.linalg_body import PF, PI
from optimize.method_problem import opt_min_method_problem, opt_method_scratch
from optimize.words import (
    MW_EACH, MW_N, MW_M, MW_BATCH, MW_METHOD, MW_MAXITER, MW_MEQ, MW_MINEQ, MW_ROOM, MIN_BFGS, MIN_CG, MIN_NEWTON_CG, MIN_POWELL, MIN_TNC,
    MIN_DIFFERENCED, MIN_DOGLEG, MIN_KEPT, MIN_TRUST_NCG, MIN_TRUST_KRYLOV, MIN_TRUST_EXACT, MIN_TRUST_CONSTR,
)


def _run[METHOD: Int](a: List[Int], p: List[Int], f: List[Float64]) raises:
    var n = p[MW_N]
    var m = p[MW_M]
    var batch = p[MW_BATCH]
    var words = _words32(p)
    var floats = _floats32(f)
    var per = opt_method_scratch(METHOD, n, m, p[MW_MEQ], p[MW_MINEQ], p[MW_ROOM])
    var tasks = _tasks(batch, max(m * n, n * n) * max(p[MW_MAXITER] + batch * p[MW_EACH], 1))
    var chunk = ceildiv(batch, tasks)
    var pi_addr = Int(words.unsafe_ptr())
    var pf_addr = Int(floats.unsafe_ptr())
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]
    var a6 = a[6]
    var a7 = a[7]

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm pi_addr, imm pf_addr,
                      imm per, imm chunk, imm batch}:
        var ws = List[Float32](length=per, fill=Float32(0))
        var wp = PF(unsafe_from_address=Int(ws.unsafe_ptr()))
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's problems)
            opt_min_method_problem[METHOD](b, _f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), _f(a7),
                                           PI(unsafe_from_address=pi_addr), _f(pf_addr), wp, _f(a6))
        _ = ws^

    host_parallelize(task, tasks)
    _ = words^
    _ = floats^


def optimize_min_method_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 5 on the host by p[MW_METHOD] (`optimize_native_words` refused every other code)."""
    var method = p[MW_METHOD]
    if method == MIN_BFGS:
        _run[MIN_BFGS](a, p, f)
    elif method == MIN_CG:
        _run[MIN_CG](a, p, f)
    elif method == MIN_NEWTON_CG:
        _run[MIN_NEWTON_CG](a, p, f)
    elif method == MIN_POWELL:
        _run[MIN_POWELL](a, p, f)
    elif method == MIN_TNC:
        _run[MIN_TNC](a, p, f)
    elif method == MIN_DOGLEG:
        _run[MIN_DOGLEG](a, p, f)
    elif method == MIN_TRUST_NCG:
        _run[MIN_TRUST_NCG](a, p, f)
    elif method == MIN_TRUST_KRYLOV:
        _run[MIN_TRUST_KRYLOV](a, p, f)
    elif method == MIN_TRUST_EXACT:
        _run[MIN_TRUST_EXACT](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_NEWTON_CG:
        _run[MIN_DIFFERENCED + MIN_NEWTON_CG](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_TRUST_NCG:
        _run[MIN_DIFFERENCED + MIN_TRUST_NCG](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_TRUST_KRYLOV:
        _run[MIN_DIFFERENCED + MIN_TRUST_KRYLOV](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_DOGLEG:  # (lane w1432: the Hessian by the caller's program)
        _run[MIN_DIFFERENCED + MIN_DOGLEG](a, p, f)
    elif method == MIN_DIFFERENCED + MIN_TRUST_EXACT:
        _run[MIN_DIFFERENCED + MIN_TRUST_EXACT](a, p, f)
    elif method == MIN_KEPT + MIN_NEWTON_CG:
        _run[MIN_KEPT + MIN_NEWTON_CG](a, p, f)
    elif method == MIN_KEPT + MIN_TRUST_NCG:
        _run[MIN_KEPT + MIN_TRUST_NCG](a, p, f)
    elif method == MIN_KEPT + MIN_TRUST_KRYLOV:
        _run[MIN_KEPT + MIN_TRUST_KRYLOV](a, p, f)
    else:
        _run[MIN_TRUST_CONSTR](a, p, f)
