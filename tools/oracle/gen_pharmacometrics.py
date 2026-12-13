#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the pharmacometrics matrix exponentials (`mojolearn.pharmacometrics.expm`, `expm_multiply`;
lane oracle-G1, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_pharmacometrics.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/pharmacometrics/ differ from what it would write
(exit 1 when any does); with --write it rewrites them. Nothing here is imported by a test or by the product.

References: scipy.linalg.expm and scipy.sparse.linalg.expm_multiply (the version on each file's `reference` line),
called in float64 on the float32 words the door admits; the input integral of `expm_multiply(..., u=)` is Van Loan's
augmented exponential exp([[t A, t u], [0, 0]]) taken with scipy.linalg.expm.

The fixture's words (the check checks/native_tests/oracle_pharmacometrics.mojo hands them to pkpd/pkpd_host_run.mojo
`pkpd_expm_host` / `pkpd_expm_affine_host`, the host column of the door's call): `op` PK_EXPM or PK_EXPM_AFFINE;
words B (matrices), N (order), M (times); input slots A (B row-major n x n matrices), then for the affine op x0 (B n),
u (B n), times (M); one output slot, B n n (or B M n) values.
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import scipy.linalg as sla
import scipy.sparse.linalg as ssla

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "pharmacometrics"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_pharmacometrics.py --write"
SCIPY = f"scipy {scipy.__version__}"
WHY = ("float32 Pade scaling and squaring against SciPy's float64: each entry within 2e-5 relative plus 2e-6 times the "
       "largest entry of its matrix (the squarings carry the float32 rounding of the scaled matrix)")


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def compartments(n, r):
    """A closed / open linear compartment system: non-negative off-diagonal flows, each column's outflow on its
    diagonal plus an elimination."""
    k = np.abs(r.normal(size=(n, n))) * 0.4
    np.fill_diagonal(k, 0.0)
    a = k.copy()
    np.fill_diagonal(a, -(k.sum(axis=0) + np.abs(r.normal(size=n)) * 0.2))
    return a


def matrices():
    r = rng("expm")
    return [("rotation_2", np.array([[0.0, 1.0], [-1.0, 0.0]])),
            ("nilpotent_3", np.array([[0.0, 2.0, -1.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])),
            ("small_norm_4", r.normal(size=(4, 4)) * 0.003),
            ("norm_6_4", r.normal(size=(4, 4)) * 1.5),
            ("compartments_3", compartments(3, r)),
            ("compartments_16", compartments(16, r)),
            ("scalar", np.array([[-0.7]])),
            ("diagonal_5", np.diag([-3.0, -1.0, 0.0, 0.5, 1.0]))]


def build_expm():
    f = Fixture(FAMILY, "mojolearn.pharmacometrics.expm", f"{SCIPY} scipy.linalg.expm (float64)",
                "pharmacometrics.expm(A)", REGEN)
    for name, a in matrices():
        a32 = f32(a)
        e = sla.expm(a32)
        c = f.case(name).items(1).op("PK_EXPM").word("B", 1).word("N", a.shape[0])
        c.input(a32.ravel(), 1)
        c.output(e.ravel(), 1, 2e-5, 2e-6 * float(np.max(np.abs(e))))
        c.why(WHY)
    # a batch: each matrix its own unit
    r = rng("batch")
    stack = np.stack([compartments(4, r) for _ in range(3)])
    s32 = f32(stack)
    e = np.stack([sla.expm(s32[i]) for i in range(3)])
    c = f.case("batch_of_three").items(3).op("PK_EXPM").word("B", 3).word("N", 4)
    c.input(s32.ravel(), 1)
    c.output(e.ravel(), 1, 2e-5, 2e-6 * float(np.max(np.abs(e))))
    c.why(WHY)
    return f


def affine_ref(a, x0, u, t):
    n = a.shape[0]
    big = np.zeros((n + 1, n + 1))
    big[:n, :n] = t * a
    big[:n, n] = t * u
    e = sla.expm(big)
    return e[:n, :n] @ x0 + e[:n, n]


def build_expm_multiply():
    f = Fixture(FAMILY, "mojolearn.pharmacometrics.expm_multiply", f"{SCIPY} scipy.sparse.linalg.expm_multiply "
                "(float64; with u, Van Loan's augmented scipy.linalg.expm)",
                "pharmacometrics.expm_multiply(A, B, t=..., u=...)", REGEN)
    r = rng("multiply")
    for name, n, b, times, with_u in [("one_time", 3, 1, [1.0], False), ("times_grid", 5, 1, [0.0, 0.5, 2.0, 7.5], False),
                                      ("infusion", 4, 1, [0.25, 1.0, 6.0], True), ("batch_two", 3, 2, [0.3, 3.0], True)]:
        a = f32(np.stack([compartments(n, r) for _ in range(b)]))
        x0 = f32(np.abs(r.normal(size=(b, n))) * 10.0)
        u = f32(np.abs(r.normal(size=(b, n))) * 2.0) if with_u else np.zeros((b, n))
        tt = f32(times)
        want = []
        for i in range(b):
            for t in tt:
                if with_u:
                    want.append(affine_ref(a[i], x0[i], u[i], t))
                else:
                    want.append(ssla.expm_multiply(a[i] * t, x0[i]) if t != 0 else x0[i].copy())
        want = np.array(want)
        c = f.case(name).items(b * len(tt)).op("PK_EXPM_AFFINE").word("B", b).word("N", n).word("M", len(tt))
        c.input(a.ravel(), 1).input(x0.ravel(), 1).input(u.ravel() if with_u else np.zeros(b * n), 1)
        c.input(tt, 1)
        c.output(want.ravel(), 1, 3e-5, 3e-6 * float(np.max(np.abs(want))))
        c.why(WHY + "; one exponential of the (n + 1) augmented matrix per (matrix, time)")
    return f


BUILDERS = ["expm", "expm_multiply"]


def build(name):
    return globals()["build_" + name]()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
