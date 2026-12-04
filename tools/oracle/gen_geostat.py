#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the geostatistics family (lane oracle-G2, 2026-12-04): `VariogramModel` (variogram and
covariance) and `vario_estimate` (the isotropic empirical variogram, Matheron and Cressie-Hawkins).

    python3 -I tools/oracle/gen_geostat.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/geostat/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Nothing here is imported by a test or by the product.

References. Neither PyKrige nor GSTools is in the reference environment, so the expectations are their documented
formulas written here in float64 numpy: PyKrige's variogram_models (spherical, exponential, Gaussian, nugget; the
docstring's parameterisation) and GSTools' Matern with nu 1/2, 3/2, 5/2 at length scale `range`; the covariance is
psill rho(h) for h > 0 and psill + nugget at 0; the empirical variogram is GSTools' `vario_estimate` estimators over
the pairs i < j with the half-open bin rule [e_k, e_{k+1}): Matheron's 0.5 mean (dz^2) and Cressie-Hawkins'
0.5 mean(|dz|^0.5)^4 / (0.457 + 0.494 / N + 0.045 / N^2), with the bins' mean distance and pair counts.

The fixture's words (checks/native_tests/oracle_geostat.mojo):
- op GEO_EVAL: KIND (geostat/items.mojo MODEL_*: 0 nugget, 1 spherical, 2 exponential, 3 gaussian, 4 matern), NU
  (0, 1, 2 for 1/2, 3/2, 5/2), WHICH (0 variogram, 1 covariance); floats PSILL, RANGE, NUGGET; input the distances;
  output the values.
- op GEO_VARIO: N, D, NB, CRESSIE; inputs positions (N x D), values, bin edges; outputs gamma, mean distance, counts.
"""
import math
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "geostat"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_geostat.py --write"


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def rho(kind, nu, h, r):
    s = h / r
    if kind == 0:
        return np.zeros_like(h)
    if kind == 1:
        return np.where(s < 1.0, 1.0 - (1.5 * s - 0.5 * s ** 3), 0.0)
    if kind == 2:
        return np.exp(-3.0 * s)
    if kind == 3:
        return np.exp(-(1.75 * s) ** 2)
    if nu == 0:
        return np.exp(-s)
    if nu == 1:
        return (1 + math.sqrt(3) * s) * np.exp(-math.sqrt(3) * s)
    return (1 + math.sqrt(5) * s + 5 * s ** 2 / 3) * np.exp(-math.sqrt(5) * s)


def gen_variogram_model():
    fix = fx("VariogramModel", "PyKrige 1.7 variogram_models (spherical, exponential, gaussian, nugget) and GSTools"
             " 1.5 Matern (nu 1/2, 3/2, 5/2), the docstring's parameterisation, in float64 numpy (neither package is"
             " in the reference environment)", "mojolearn.VariogramModel(model, psill, range, nugget, nu)"
             ".variogram(h) / .covariance(h)")
    h = f32(np.concatenate([[0.0, 1e-6, 0.25, 0.5, 1.0, 1.999, 2.0, 2.001, 3.0, 7.5, 40.0], np.linspace(0.1, 5, 9)]))
    for name, kind, nu, psill, r, nugget in [("spherical", 1, 1, 1.5, 2.0, 0.1), ("exponential", 2, 1, 2.0, 3.0, 0.0),
                                             ("gaussian", 3, 1, 0.7, 2.0, 0.25), ("nugget", 0, 1, 1.0, 1.0, 0.4),
                                             ("matern_half", 4, 0, 1.2, 1.5, 0.05), ("matern_3_2", 4, 1, 1.0, 2.0, 0.0),
                                             ("matern_5_2", 4, 2, 0.9, 0.8, 0.3),
                                             ("spherical_large_range", 1, 1, 3.0, 1e6, 0.0)]:
        p32, r32, n32 = (float(np.float32(v)) for v in (psill, r, nugget))
        for which in (0, 1):
            rh = rho(kind, nu, h, r32)
            if which == 0:
                want = n32 + p32 * (1.0 - rh)
            else:
                want = np.where(h == 0.0, p32 + n32, p32 * rh)
            c = fix.case(f"{name}_{'variogram' if which == 0 else 'covariance'}").op("GEO_EVAL").word("KIND", kind)
            c.word("NU", nu).word("WHICH", which).float("PSILL", psill).float("RANGE", r).float("NUGGET", nugget)
            c.items(h.size).input(h, 0).output(want, 1, 2e-6, 2e-7 * (p32 + n32))
            c.why("float32 products, quotient and exp against float64: within 2e-6 relative plus 2e-7 of the sill")
    return fix


def pairs_reference(pos, z, edges, cressie):
    n, nb = len(z), len(edges) - 1
    sq, hs, roots, cnt = np.zeros(nb), np.zeros(nb), np.zeros(nb), np.zeros(nb)
    margin = np.inf
    for i in range(n):
        for j in range(i + 1, n):
            h = math.sqrt(float(np.sum((pos[j] - pos[i]) ** 2)))
            margin = min(margin, float(np.min(np.abs(edges - h))))
            k = np.searchsorted(edges, h, side="right") - 1
            if k < 0 or k >= nb:
                continue
            dz = z[j] - z[i]
            sq[k] += 0.5 * dz * dz
            hs[k] += h
            roots[k] += math.sqrt(abs(dz))
            cnt[k] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_h = np.where(cnt > 0, hs / np.maximum(cnt, 1), 0.0)
        if cressie:
            m = roots / np.maximum(cnt, 1)
            gamma = np.where(cnt > 0, 0.5 * m ** 4 / (0.457 + 0.494 / np.maximum(cnt, 1)
                                                         + 0.045 / np.maximum(cnt, 1) ** 2), 0.0)
        else:
            gamma = np.where(cnt > 0, sq / np.maximum(cnt, 1), 0.0)
    return gamma, mean_h, cnt, margin


def gen_vario_estimate():
    fix = fx("vario_estimate", "GSTools 1.5 vario_estimate's isotropic estimators (Matheron, Cressie-Hawkins) over"
             " the pairs i < j with half-open bins, in float64 numpy (GSTools is not in the reference environment)",
             "mojolearn.vario_estimate(pos, field, bin_edges, estimator, return_counts=True)")
    r = rng("vario")
    for name, n, d, nb, cressie, scale in [("matheron_2d", 40, 2, 8, 0, 1.0), ("cressie_2d", 40, 2, 8, 1, 1.0),
                                           ("matheron_1d", 30, 1, 5, 0, 1.0), ("matheron_3d", 25, 3, 6, 0, 1.0),
                                           ("empty_bins", 12, 2, 10, 0, 1.0), ("large_values", 20, 2, 4, 0, 1e6)]:
        for attempt in range(50):
            pos = f32(r.uniform(0, 10, (n, d)))
            z = f32(r.normal(0, scale, n) + pos[:, 0] * 0.3 * scale)
            hi = 14.0 if name != "empty_bins" else 30.0
            edges = f32(np.linspace(0.0, hi, nb + 1))
            gamma, mean_h, cnt, margin = pairs_reference(pos, z, edges, cressie)
            if margin > 1e-4:
                break
        c = fix.case(name).op("GEO_VARIO").word("N", n).word("D", d).word("NB", nb).word("CRESSIE", cressie)
        c.items(nb).input(pos, 0).input(z, 0).input(edges, 0)
        c.output(gamma, 1, 2e-5, 1e-6 * scale * scale).output(mean_h, 1, 1e-5, 1e-6).output(cnt, 1, 0.0, 0.0)
        c.why("float32 pair distances and folded sums against float64 (no distance within 1e-4 of an edge, so the"
              " bins are the same): gamma within 2e-5 relative, mean distance 1e-5, the counts exact")
    return fix


BUILDERS = [gen_variogram_model, gen_vario_estimate]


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
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
