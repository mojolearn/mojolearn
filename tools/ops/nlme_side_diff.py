#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""tools/ops/nlme_side_diff.py -- the NonlinearMixedEffects device column against the host column, word by word.

Run on the box from the INSTALLED wheel (public API only; the model and design builders are those of
python/mojolearn/tests/test_nlme_boundary.py):

    python tools/ops/nlme_side_diff.py [--workers N] > nlme_side_diff.txt; echo rc=$?

For every case (method fo / foce / focei; 1 and 5 subjects; the iteration knobs at their smallest, one
inner Newton step more, and at their defaults) it fits the same records with device=None and device='cpu' and prints
one line per case:

    <method> n=<subjects> <knobs> | theta_ <sha device> <sha cpu> <first diff> | eta_ ... | ipred_ ... | ofv_ ...

where <first diff> is `=` when the bytes agree, else `@<index> <device word> <cpu word>` (hex of the first float that
differs). Lane nlme-bits-1 (2026-11-30) uses it to place the first word where the columns part: FO's theta agrees and
its posthoc eta does not (the inner eta search, nlme/subject.mojo `inner_search`), so `fo ... min` (one outer
iteration, ONE inner Newton step from eta = 0 at the same theta) against `fo ... inner2` and `default` says whether
the first step already differs (the first inner_eval / Cholesky step) or only a later step or the stopping decision.

Exit 0 when every case agrees, 1 when any differs, 2 when a case raised (its message is printed).

PARALLEL PLAN (AGENTS.md part 1): the cases are independent units, run in a process pool (spawn: each worker its own
CUDA context); workers = min(cores, cases, --workers, default 8). The cap is the GPU's memory, not the cores: one
process per case holds a context, and the smoke of 2026-11-30 saw CUDA_ERROR_OUT_OF_MEMORY with 14 nlme workers on
one L40S. Each host fit itself splits its subjects across the cores (nlme/host_backend.mojo host_parallelize).
"""
import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

# lane laplace-defer-1 (2026-11-30): "laplace" returns with -D MOJOLEARN_NLME_LAPLACE (deferred; the door refuses it)
METHODS = ("fo", "foce", "focei")
SUBJECTS = (1, 5)
# knobs: (name, max_iter, max_inner_iter); max_iter and max_inner_iter must be at least 1 (nlme/settings.mojo)
KNOBS = (("min", 1, 1), ("inner2", 1, 2), ("default", 200, 50))


def _design(np, n_sub):
    # python/mojolearn/tests/test_nlme_boundary.py `_design`
    ids = np.repeat(np.arange(1, n_sub + 1), 5).astype(np.float32)
    t = np.tile(np.array([0, 1, 2, 4, 8], np.float32), n_sub)
    amt = np.where(t == 0, 100, 0).astype(np.float32)
    return ids, t, amt


def _model(ml, **kw):
    # python/mojolearn/tests/test_nlme_boundary.py `_model` (theta, omega, sigma); covariance off: the covariance
    # step moves no estimate and doubles the fit time
    args = dict(theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01], max_iter=5, covariance=False)
    args.update(kw)
    return ml.NonlinearMixedEffects(**args)


def _words(np, a):
    a = np.ascontiguousarray(np.asarray(a))
    if a.dtype == np.float64:
        return a.ravel().view(np.uint64), 16
    if a.dtype == np.float32:
        return a.ravel().view(np.uint32), 8
    a = a.astype(np.float64)
    return a.ravel().view(np.uint64), 16


def _part(np, name, a, b):
    wa, width = _words(np, a)
    wb, _ = _words(np, b)
    ha = hashlib.sha256(wa.tobytes()).hexdigest()[:12]
    hb = hashlib.sha256(wb.tobytes()).hexdigest()[:12]
    if wa.shape != wb.shape:
        return False, "%s %s %s shape %s %s" % (name, ha, hb, wa.shape, wb.shape)
    diff = np.nonzero(wa != wb)[0]
    if len(diff) == 0:
        return True, "%s %s %s =" % (name, ha, hb)
    i = int(diff[0])
    fmt = "%0" + str(width) + "x"
    return False, "%s %s %s @%d %s %s (%d words differ)" % (name, ha, hb, i, fmt % int(wa[i]), fmt % int(wb[i]),
                                                           len(diff))


def _case(spec):
    """One (method, subjects, knobs) case: both columns' fits on the same records."""
    method, n_sub, knob, max_iter, max_inner = spec
    import numpy as np
    import mojolearn as ml
    head = "%-7s n=%d %-7s" % (method, n_sub, knob)
    try:
        ids, t, amt = _design(np, n_sub)
        # the observations: the host column's simulation (test_device_parameter asserts the device's is the same)
        dv = _model(ml, device="cpu").simulate(ids, t, AMT=amt, seed=1)
        kw = dict(method=method, max_iter=max_iter, max_inner_iter=max_inner)
        a = _model(ml, **kw).fit(ids, t, dv, AMT=amt)
        c = _model(ml, device="cpu", **kw).fit(ids, t, dv, AMT=amt)
        same = True
        out = [head]
        for name in ("theta_", "eta_", "ipred_"):
            ok, line = _part(np, name, getattr(a, name), getattr(c, name))
            same = same and ok
            out.append(line)
        ok, line = _part(np, "ofv_", np.array([a.ofv_], np.float64), np.array([c.ofv_], np.float64))
        same = same and ok
        out.append(line)
        return (0 if same else 1), " | ".join(out)
    except Exception as exc:  # report and keep going: every other case still prints
        return 2, "%s | RAISED %s: %s" % (head, type(exc).__name__, str(exc).splitlines()[0] if str(exc) else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NLME_SIDE_DIFF_WORKERS", "8")),
                    help="process cap (GPU memory bound; default 8)")
    args = ap.parse_args(argv)
    cases = [(m, n, k, mi, mn) for m in METHODS for n in SUBJECTS for (k, mi, mn) in KNOBS]
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    workers = max(1, min(cores, len(cases), args.workers))
    t0 = time.time()
    print("nlme_side_diff: %d cases, %d workers of %d cores" % (len(cases), workers, cores), flush=True)
    worst = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for rc, line in pool.map(_case, cases):
            print(("SAME " if rc == 0 else ("DIFF " if rc == 1 else "ERROR ")) + line, flush=True)
            worst = max(worst, rc)
    print("nlme_side_diff: rc=%d in %.1f s" % (worst, time.time() - t0), flush=True)
    return worst


if __name__ == "__main__":
    sys.exit(main())
