#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of `mojolearn.optimize.linprog` (the default revised simplex method) and the fields of its
`OptimizeResult` (lane oracle-G7, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_optimize.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/optimize/ differ from what it would write (exit 1
when any does); with --write it rewrites them. scipy.optimize.linprog (HiGHS, the version on the file's `reference`
line) is called here, offline, once per regeneration; nothing here is imported by a test or by the product.

What is pinned: the status (0 optimal, 2 infeasible, 3 unbounded: scipy's codes), the optimal objective `fun` and,
where the optimum is a unique vertex (every case here: random dense data in general position), `x`. The data are
float64 words (the door admits linprog's operands as float64). Cases: inequality-only, equality and inequality, free
and boxed variables (bounds with None), a negative lower bound, an infeasible and an unbounded
problem.

The fixture's words (checks/native_tests/oracle_optimize.mojo maps them onto optimize/host/native.mojo's
OPT_OP_SIMPLEX, the door's words): N, MUB, MEQ, MAXITER; float TOL; in64 slots c (n), A_ub (mub x n), b_ub (mub),
A_eq (meq x n), b_eq (meq), lb (n), ub (n) (an absent operand is one 0 word; an infinite bound is the float64
infinity); outputs x (n), then the status and fun.
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.optimize import linprog

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "optimize"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_optimize.py --write"
INF = float("inf")


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def lp_case(fix, name, c, aub, bub, aeq, beq, bounds):
    n = len(c)
    res = linprog(c, A_ub=aub, b_ub=bub, A_eq=aeq, b_eq=beq, bounds=bounds, method="highs")
    lb = np.array([-INF if b[0] is None else b[0] for b in bounds], dtype=float)
    ub = np.array([INF if b[1] is None else b[1] for b in bounds], dtype=float)
    mub = 0 if aub is None else len(bub)
    meq = 0 if aeq is None else len(beq)
    k = fix.case(name).op("OPT_LP").word("N", n).word("MUB", mub).word("MEQ", meq).word("MAXITER", 5000)
    k.float("TOL", 1e-9).items(n)
    k.input64(c, 0)
    k.input64(aub if mub else [0.0], 0).input64(bub if mub else [0.0], 0)
    k.input64(aeq if meq else [0.0], 0).input64(beq if meq else [0.0], 0)
    k.input64(lb, 0).input64(ub, 0)
    if res.status == 0:
        scale = max(1.0, float(np.max(np.abs(res.x))))
        k.output(res.x, 1, 0.0, 1e-7 * scale)
        k.output([0.0], 1, 0.0, 0.0)
        k.output([res.fun], 1, 1e-9, 1e-9 * scale * float(np.max(np.abs(c))))
        k.why("float64 simplex (Bland's rule, tol 1e-9) against HiGHS: the unique optimal vertex within 1e-7 of its"
              " scale; the objective within 1e-9 relative; the status exactly")
    else:
        k.outslot(n, 1)
        k.output([float(res.status)], 1, 0.0, 0.0)
        k.outslot(1, 1)
        k.why(f"scipy's status {res.status} ({res.message.split('.')[0]}): the status word exactly")
    return res


def gen_linprog():
    fix = Fixture(FAMILY, "mojolearn.optimize.linprog", f"scipy {scipy.__version__} scipy.optimize.linprog"
                  f"(method='highs')", "mojolearn.optimize.linprog(c, A_ub, b_ub, A_eq, b_eq, bounds)", REGEN)
    r = rng("linprog")
    # scipy's documentation LP
    lp_case(fix, "scipy_doc", [-1.0, 4.0], [[-3.0, 1.0], [1.0, 2.0]], [6.0, 4.0], None, None, [(None, None), (-3, None)])
    # random bounded problems: A x <= b with x in a box, a feasible interior point x0 = 0.5
    for name, n, m, meq in [("ineq_6x4", 6, 4, 0), ("ineq_10x15", 10, 15, 0), ("eq_and_ineq_8", 8, 6, 2),
                            ("eq_only_5", 5, 0, 2)]:
        c = r.normal(size=n)
        aub = r.normal(size=(m, n)) if m else None
        bub = (aub @ np.full(n, 0.5) + r.uniform(0.1, 1.0, m)) if m else None
        aeq = r.normal(size=(meq, n)) if meq else None
        beq = (aeq @ np.full(n, 0.5)) if meq else None
        bounds = [(0.0, 2.0)] * n
        lp_case(fix, name, c, aub, bub, aeq, beq, bounds)
    # free and negative-bounded variables
    n = 5
    c = r.normal(size=n)
    aub = np.vstack([np.eye(n), -np.eye(n), r.normal(size=(3, n))])
    bub = np.concatenate([np.full(n, 3.0), np.full(n, 3.0), r.uniform(1, 2, 3)])
    lp_case(fix, "free_variables", c, aub, bub, None, None, [(None, None), (-1.5, None), (None, 2.0), (-1, 1), (0, None)])
    # infeasible: x1 + x2 <= 1 and x1 + x2 >= 2
    lp_case(fix, "infeasible", [1.0, 1.0], [[1.0, 1.0], [-1.0, -1.0]], [1.0, -2.0], None, None, [(0, None)] * 2)
    # unbounded: minimize -x1 with x1 - x2 <= 1, x >= 0
    lp_case(fix, "unbounded", [-1.0, 0.0], [[1.0, -1.0]], [1.0], None, None, [(0, None)] * 2)
    return fix


BUILDERS = [gen_linprog]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit (one here): one process per unit
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(BUILDERS)))) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
