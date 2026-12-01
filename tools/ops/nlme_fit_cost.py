#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""tools/ops/nlme_fit_cost.py -- where a NonlinearMixedEffects GPU fit spends its seconds: first use or every fit.

Run on the box from the INSTALLED wheel (public API only; the designs and settings are those of the verify lane
tools/identity_lanes/nlme.py, 6 subjects, max_iter 2):

    python tools/ops/nlme_fit_cost.py > nlme_fit_cost.txt; echo rc=$?

THE QUESTION (FOLLOWUPS 2026-11-30, verify-speed-1): the `nlme` verify lane's 12 fits took 84.7 s on the L40S and
0.44 s on the CPU column, about 7 s per GPU fit. Reading the device column (lane nlme-audit-2) found nothing paid per
outer iteration beyond one phi upload, one objective launch, the fixed-tree reduction launches and one read of the
sums, and nothing paid per fit beyond the buffers of `NlmeDevice.__init__` (one upload of the records, the workspace
allocated once, not zeroed). So the seconds are either FIRST-USE costs (the driver loading or JIT-compiling the
unit's kernels from the PTX in the wheel, a context or local-memory resize the first time a large-frame kernel
launches) or a per-fit cost the reading missed. Each case below runs in a FRESH process: the same fit twice (fit 1
= first use + the fit, fit 2 = the fit alone), then a third fit at another seed, and the CPU column's fit once.

One line per case:  <case> | fit1 <s> fit2 <s> fit3 <s> | cpu <s> | first-use <fit1 - fit2> s

Decides: first-use >> fit2 -> the cost is per process per kernel (load / JIT / local-memory resize; the fix is in
packaging or a warm load, not in the fit); fit2 still seconds -> a per-fit device cost to find (then rerun under
`nsys profile --stats=true` on the fit2 call). The environment lines print CUDA_CACHE_* (the driver's JIT cache).

SERIAL BY NATURE (AGENTS.md part 1, stated): this is a timing; cases run one after another, each in its own process,
so no two processes share the GPU, the driver's JIT cache or the host cores while a fit is timed. Its total is a few
minutes; it is never the reason a box is rented.

Exit 0 when every case ran, 2 when a case raised (its message is printed).
"""
import os
import subprocess
import sys
import time

# (case, kwargs, design: (cmt,)) -- tools/identity_lanes/nlme.py's fits, one per (width, objective kernel)
CASES = (
    ("mk_focei", dict(model="one_compartment", method="focei", theta=[2.0, 20.0], omega=[0.09, 0.04],
                      sigma=[0.01]), 0.0),
    ("mk_laplace", dict(model="one_compartment", method="laplace", theta=[2.0, 20.0], omega=[0.09, 0.04],
                        sigma=[0.04, 0.01], error="combined1", covariance=False), 0.0),
    ("mk3_focei", dict(model="three_compartment", method="focei", theta=[2.0, 10.0, 3.0, 30.0, 0.5, 50.0],
                       omega=[0.09, 0.04], eta=["CL", "V1"], sigma=[0.01]), 0.0),
    ("mk3_laplace", dict(model="three_compartment_oral", method="laplace",
                         theta=[1.5, 2.0, 10.0, 3.0, 30.0, 0.5, 50.0], omega=[0.09, 0.04], eta=["CL", "V1"],
                         sigma=[0.01], covariance=False), 1.0),
    ("mkx_focei", dict(model="one_compartment_oral", method="focei", theta=[1.2, 2.0, 20.0, 0.3, 0.8],
                       omega=[0.09, 0.04], eta=["CL", "ALAG1"], sigma=[0.01], error="proportional",
                       dose_parameters=["ALAG1", "F1"], theta_bounds=[None, None, None, None, (0.0, 1.0)]), 1.0),
    ("mk_saem", dict(model="one_compartment", method="saem", theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01],
                     n_burn=2, n_exploratory=10, covariance=False), 0.0),
)
TIMES = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0)


def _design(np, n_sub, cmt):
    per = 1 + len(TIMES)
    ids = np.repeat(np.arange(1, n_sub + 1), per).astype(np.float32)
    t = np.tile(np.array((0.0,) + TIMES, np.float32), n_sub)
    dose = np.tile(np.array([1.0] + [0.0] * len(TIMES), np.float32), n_sub)
    return ids, t, dict(AMT=(100.0 * dose).astype(np.float32), EVID=dose, CMT=(cmt * dose).astype(np.float32))


def _one(name):
    """One case in this (fresh) process."""
    import numpy as np
    import mojolearn as ml
    kw, cmt = [(k, c) for (n, k, c) in CASES if n == name][0]
    ids, t, rest = _design(np, 6, cmt)
    dv = ml.NonlinearMixedEffects(max_iter=2, device="cpu", **kw).simulate(ids, t, seed=11, **rest)
    out = []
    for seed in (None, None, 7):
        m = ml.NonlinearMixedEffects(max_iter=2, **kw)
        y = dv if seed is None else ml.NonlinearMixedEffects(max_iter=2, device="cpu", **kw).simulate(
            ids, t, seed=seed, **rest)
        t0 = time.perf_counter()
        m.fit(ids, t, y, **rest)
        out.append(time.perf_counter() - t0)
    c = ml.NonlinearMixedEffects(max_iter=2, device="cpu", **kw)
    t0 = time.perf_counter()
    c.fit(ids, t, dv, **rest)
    cpu = time.perf_counter() - t0
    print("%-12s | fit1 %.3f fit2 %.3f fit3 %.3f | cpu %.3f | first-use %.3f s"
          % (name, out[0], out[1], out[2], cpu, out[0] - out[1]), flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        _one(sys.argv[2])
        return 0
    for k in sorted(os.environ):
        if k.startswith("CUDA_CACHE") or k in ("CUDA_VISIBLE_DEVICES",):
            print("env %s=%s" % (k, os.environ[k]), flush=True)
    worst = 0
    t0 = time.time()
    for name, _, _ in CASES:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", name], capture_output=True, text=True)
        if r.returncode != 0:
            worst = 2
            lines = (r.stderr or r.stdout).strip().splitlines()
            print("%-12s | RAISED rc=%d %s" % (name, r.returncode, lines[-1] if lines else ""), flush=True)
        else:
            sys.stdout.write(r.stdout)
    print("nlme_fit_cost: rc=%d in %.1f s" % (worst, time.time() - t0), flush=True)
    return worst


if __name__ == "__main__":
    sys.exit(main())
