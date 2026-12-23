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

Lane oracle-G2b (2026-12-04) adds `standard_bins` and the four kriging classes:
- op GEO_BINS: N, D, NB (< 1: the default count), HAS_MAX; float MAX_DIST; input positions (N x D row-major; one
  zero word when N = 0); output the NB + 1 edges. Reference: GSTools 1.5 `standard_bins` (diam / 3 and
  `_sturges` = ceil(2 log2 n + 1), read from the GSTools v1.5.0 source; GSTools is not in the environment).
- op GEO_KRIGE: N, D, KIND (0 simple, 1 ordinary, 2 universal), VKIND, NU, EXACT, ANISO, LINEAR, NSPEC, K (0: global
  kriging, else n_closest_points), NT; floats PSILL, RANGE, NUGGET, MEAN, SCALING, ANGLE; inputs positions (N x D),
  values (N), targets (NT x D), the specified drifts at the data (NSPEC x N) and at the targets (NSPEC x NT) (one
  zero word each when NSPEC = 0); outputs the estimates and the kriging variances. The check runs the door's
  requests in the door's order (RUN_PREP of the data, RUN_PREP of the targets, RUN_FACTOR + RUN_PREDICT, or
  RUN_LOCAL). Reference: PyKrige 1.7's kriging systems written out in float64 numpy (PyKrige is not in the
  environment): ordinary and universal kriging in PyKrige's variogram form [[Gamma, F], [F^T, 0]] (Gamma's diagonal
  0; the target's row 0 at a datum when exact_values, PyKrige's `zero_index`; sigma^2 = sum w gamma0 + lambda f0),
  `_adjust_for_anisotropy` about the bounding box centre, regional_linear on the adjusted coordinates, the moving
  window of the k nearest data; simple kriging (GSTools `krige.Simple`) in covariance form, C(h) = sill - gamma(h)
  and C(0) = sill: mean + c0^T C^-1 (z - mean), sigma^2 = sill - c0^T C^-1 c0.
- op GEO_EXPVARIO: N, D, NLAGS, VKIND, NU, FIT; inputs positions, values; outputs PyKrige's lags and semivariances
  (the bins that hold pairs) and, with FIT, the relative excess of the fit's soft-L1 cost over SciPy's optimum
  (PyKrige `_calculate_variogram_model`: scipy.optimize.least_squares(loss='soft_l1') from PyKrige's x0 within its
  bounds), want 0.
"""
import functools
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


def gen_standard_bins():
    fix = fx("standard_bins", "GSTools 1.5 gstools.variogram.standard_bins (v1.5.0 source: max_dist = diam / 3 of the"
             " bounding box, bin_no = _sturges(n) = ceil(2 log2 n + 1), np.linspace(0, max_dist, bin_no + 1)) in"
             " float64 numpy (GSTools is not in the reference environment)",
             "mojolearn.standard_bins(pos, max_dist=..., bin_no=...)")
    r = rng("bins")
    for name, n, d, nb, md in [("defaults_2d", 50, 2, 0, None), ("defaults_3d", 33, 3, 0, None),
                               ("defaults_1d", 8, 1, 0, None), ("power_of_two_points", 64, 2, 0, None),
                               ("given_bin_no", 40, 2, 9, None), ("given_max_dist", 40, 2, 0, 3.5),
                               ("both_given", 0, 2, 5, 4.0), ("two_points", 2, 2, 0, None)]:
        pos = f32(r.uniform(-5, 12, (max(n, 1), d)))
        if n:
            diam = float(np.linalg.norm(pos.max(axis=0) - pos.min(axis=0)))
            bins = nb if nb else int(np.ceil(2 * np.log2(n) + 1))
            mdist = md if md is not None else diam / 3
        else:
            bins, mdist = nb, md
        edges = np.linspace(0.0, float(np.float32(mdist)) if md is not None else mdist, bins + 1)
        c = fix.case(name).op("GEO_BINS").word("N", n).word("D", d).word("NB", nb)
        c.word("HAS_MAX", 0 if md is None else 1).float("MAX_DIST", md if md is not None else -1.0)
        c.items(bins + 1).input(pos if n else np.zeros(1), 0)
        c.output(edges, 1, 4e-7, 1e-7)
        c.why("float32 box, norm, division and step k max_dist / nb against float64 linspace: a few float32 ulps;"
              " the edge count is exact")
    return fix


def _gamma64(kind, nu, p, r, ng, h):
    return ng + p * (1.0 - rho(kind, nu, h, r))


def _aniso(pos, centre, scaling, angle):
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(-a), -np.sin(-a)], [np.sin(-a), np.cos(-a)]])
    stretch = np.array([[1.0, 0.0], [0.0, scaling]])
    return (stretch @ rot @ (pos - centre).T).T + centre


def _krige_reference(kind, vk, nu, p, r, ng, exact, pos, z, tg, fdat, ftg, mean, k):
    """PyKrige's systems in float64 (see the module docstring); fdat / ftg the drift columns without the constant."""
    n, nt = len(z), len(tg)
    sill = p + ng
    est, var, conds = np.zeros(nt), np.zeros(nt), []
    for t in range(nt):
        d0 = np.sqrt(((pos - tg[t]) ** 2).sum(axis=1))
        idx = np.arange(n) if k == 0 else np.argsort(d0 * d0, kind="stable")[:k]
        P, Z, D0 = pos[idx], z[idx], d0[idx]
        H = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2))
        G = _gamma64(vk, nu, p, r, ng, H)
        np.fill_diagonal(G, 0.0)
        g0 = _gamma64(vk, nu, p, r, ng, D0)
        if exact:
            g0 = np.where(D0 <= 1e-10, 0.0, g0)
        C = sill - G
        conds.append(np.linalg.cond(C))
        if kind == 0:
            c0 = sill - g0
            w = np.linalg.solve(C, c0)
            est[t] = mean + w @ (Z - mean)
            var[t] = sill - w @ c0
            continue
        F = np.ones((len(idx), 1)) if fdat is None else np.column_stack([fdat[idx], np.ones(len(idx))])
        f0 = np.ones(1) if ftg is None else np.concatenate([ftg[t], [1.0]])
        m = F.shape[1]
        A = np.zeros((len(idx) + m, len(idx) + m))
        A[:len(idx), :len(idx)] = G
        A[:len(idx), len(idx):] = F
        A[len(idx):, :len(idx)] = F.T
        b = np.concatenate([g0, f0])
        conds.append(0.1 * np.linalg.cond(A))
        x = np.linalg.solve(A, b)
        est[t] = x[:len(idx)] @ Z
        var[t] = x @ b
    return est, np.maximum(var, 0.0), max(conds)


def gen_kriging(cls):
    kinds = {"SimpleKriging": 0, "OrdinaryKriging": 1, "UniversalKriging": 2, "OrdinaryKriging3D": 1}
    kind, d = kinds[cls], (3 if cls.endswith("3D") else 2)
    ref = ("PyKrige 1.7 %s's kriging system (variogram form, exact_values' zero_index, _adjust_for_anisotropy,"
           " regional_linear / specified drift, the n_closest_points moving window) in float64 numpy" % cls
           if kind else "GSTools 1.5 krige.Simple (simple kriging, covariance form C = sill - gamma) with PyKrige's"
           " OrdinaryKriging interface (exact_values, anisotropy), in float64 numpy")
    fix = fx(cls, ref + " (neither package is in the reference environment)",
             "mojolearn.%s(coords..., values, variogram_parameters=[psill + nugget, range, nugget], ...).execute('points',"
             " ...)" % cls)
    r = rng("krige" + cls)
    cases = [("spherical_global", 1, 1, 1.5, 6.0, 0.1, 1, 0.0, 1.0, 0.0, 0, False, 0),
             ("exponential_global", 2, 1, 1.0, 8.0, 0.05, 1, 0.0, 1.0, 0.0, 0, False, 0),
             ("gaussian_nugget", 3, 1, 1.0, 5.0, 0.3, 1, 0.0, 1.0, 0.0, 0, False, 0),
             ("matern_5_2", 4, 2, 2.0, 3.0, 0.1, 1, 0.0, 1.0, 0.0, 0, False, 0),
             ("not_exact", 1, 1, 1.5, 6.0, 0.2, 0, 0.0, 1.0, 0.0, 0, False, 0),
             ("moving_window", 2, 1, 1.0, 8.0, 0.05, 1, 0.0, 1.0, 0.0, 8, False, 0)]
    if d == 2:
        cases.append(("anisotropy", 1, 1, 1.5, 6.0, 0.1, 1, 0.0, 2.0, 30.0, 0, False, 0))
    if kind == 0:
        cases.append(("known_mean", 2, 1, 1.0, 8.0, 0.05, 1, 3.5, 1.0, 0.0, 0, False, 0))
    if kind == 2:
        cases += [("regional_linear", 2, 1, 0.5, 8.0, 0.05, 1, 0.0, 1.0, 0.0, 0, True, 0),
                  ("specified_drift", 1, 1, 1.0, 6.0, 0.1, 1, 0.0, 1.0, 0.0, 0, False, 1),
                  ("linear_and_specified", 2, 1, 0.5, 8.0, 0.05, 1, 0.0, 1.0, 0.0, 0, True, 1),
                  ("linear_moving_window", 2, 1, 0.5, 8.0, 0.05, 1, 0.0, 1.0, 0.0, 10, True, 0)]
    for (name, vk, nu, p, rr, ng, exact, mean, scaling, angle, k, linear, nspec) in cases:
        n, nt = 24, 9
        for attempt in range(200):
            pos = f32(r.uniform(0, 10, (n, d)))
            z = f32(np.sin(pos[:, 0] * 0.6) + 0.2 * pos[:, 1] + r.normal(0, 0.2, n) + (mean if kind == 0 else 0))
            tg = f32(np.vstack([r.uniform(0, 10, (nt - 3, d)), pos[3], pos[11], np.full(d, 30.0)]))
            spec = f32(r.normal(0, 1, (nspec, n))) if nspec else None
            spec_t = f32(r.normal(0, 1, (nspec, nt))) if nspec else None
            P, T = pos.copy(), tg.copy()
            if scaling != 1.0 or angle != 0.0:
                centre = 0.5 * (pos.max(axis=0) + pos.min(axis=0))
                P, T = _aniso(pos, centre, float(np.float32(scaling)), float(np.float32(angle))), \
                    _aniso(tg, centre, float(np.float32(scaling)), float(np.float32(angle)))
            cols, cols_t = [], []
            if linear:
                cols.append(P), cols_t.append(T)
            if nspec:
                cols.append(spec.T), cols_t.append(spec_t.T)
            fdat = np.column_stack(cols) if cols else None
            ftg = np.column_stack(cols_t) if cols_t else None
            # a moving window needs no tie at its k-th neighbour (Mojolearn: ties to the lower index)
            ok = True
            if k:
                for t in range(nt):
                    d2 = np.sort(((P - T[t]) ** 2).sum(axis=1))
                    if d2[k] - d2[k - 1] < 1e-3 * max(d2[k], 1e-6):
                        ok = False
            if ok:
                break
        est, var, cond = _krige_reference(kind, vk, nu, float(np.float32(p)), float(np.float32(rr)),
                                          float(np.float32(ng)), exact, P, z, T, fdat, ftg,
                                          float(np.float32(mean)), k)
        tol = max(1e-5, 2e-6 * cond)
        zs = float(np.max(np.abs(z)))
        c = fix.case(name).op("GEO_KRIGE").word("N", n).word("D", d).word("KIND", kind).word("VKIND", vk)
        c.word("NU", nu).word("EXACT", exact).word("ANISO", int(scaling != 1.0 or angle != 0.0))
        c.word("LINEAR", int(linear)).word("NSPEC", nspec).word("K", k).word("NT", nt)
        c.float("PSILL", p).float("RANGE", rr).float("NUGGET", ng).float("MEAN", mean).float("SCALING", scaling)
        c.float("ANGLE", angle)
        c.items(nt).input(pos, 0).input(z, 0).input(tg, 0)
        c.input(spec if nspec else np.zeros(1), 0).input(spec_t if nspec else np.zeros(1), 0)
        c.output(est, 1, tol, tol * zs).output(var, 1, tol, tol * (p + ng))
        c.why("float32 Cholesky (covariance form) against float64 PyKrige systems, condition number (data covariance, or a tenth of PyKrige's bordered system's)"
              " %.0f: within %.1e relative plus that times max|z| (estimate) and the sill (variance); the targets"
              " at data 3 and 11 return the datum and variance 0 when exact; the far target the (drift) mean"
              % (cond, tol))
    return fix


def _expvario_cases(fix):
    """PyKrige's experimental variogram of a kriging object and its fit (op GEO_EXPVARIO)."""
    from scipy.optimize import least_squares
    r = rng("expvario")
    for name, n, d, nlags, vk, fit in [("lags_2d", 30, 2, 6, 1, 0), ("lags_3d", 25, 3, 5, 1, 0),
                                       ("fit_spherical", 40, 2, 8, 1, 1), ("fit_exponential", 40, 2, 8, 2, 1)]:
        for attempt in range(200):
            pos = f32(r.uniform(0, 10, (n, d)))
            z = f32(np.sin(pos[:, 0] * 0.5) + r.normal(0, 0.3, n))
            iu = np.triu_indices(n, 1)
            dist = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2))[iu]
            g = 0.5 * (z[:, None] - z[None, :])[iu] ** 2
            dmin, dmax = dist.min(), dist.max()
            dd = (dmax - dmin) / nlags
            edges = np.array([dmin + k * dd for k in range(nlags)] + [dmax + 0.001])
            inner = edges[1:-1]
            if np.min(np.abs(dist[:, None] - inner[None, :])) > 1e-4:
                break
        lags, sv = [], []
        for k in range(nlags):
            sel = (dist >= edges[k]) & (dist < edges[k + 1])
            if sel.any():
                lags.append(dist[sel].mean())
                sv.append(g[sel].mean())
        lags, sv = np.array(lags), np.array(sv)
        c = fix.case(name).op("GEO_EXPVARIO").word("N", n).word("D", d).word("NLAGS", nlags).word("VKIND", vk)
        c.word("NU", 1).word("FIT", fit).items(len(lags)).input(pos, 0).input(z, 0)
        c.output(lags, 1, 1e-5, 1e-6).output(sv, 1, 2e-5, 1e-6)
        why = ("PyKrige's bins (nlags from the smallest pair distance, the last edge 0.001 past the largest; no pair"
               " within 1e-4 of an inner edge): float32 pair sums against float64, lags 1e-5, semivariance 2e-5")
        if fit:
            x0 = [np.amax(sv) - np.amin(sv), 0.25 * np.amax(lags), np.amin(sv)]
            bnds = ([0.0, 0.0, 0.0], [10.0 * np.amax(sv), np.amax(lags), np.amax(sv)])
            res = least_squares(lambda th: _gamma64(vk, 1, th[0], th[1], th[2], lags) - sv, x0, bounds=bnds,
                                loss="soft_l1")
            c.float("COST", float(res.cost)).output([0.0], 1, 0.0, 2e-3)
            why += ("; the fit: its soft-L1 cost sum(sqrt(1 + r^2) - 1) (float64, at the returned parameters) at most"
                    " 0.2%% above SciPy least_squares' optimum %.6g (the LM schedule is Mojolearn's own, so the"
                    " parameters themselves are not compared)" % res.cost)
        c.why(why)


def build_kriging(cls):
    fix = gen_kriging(cls)
    if cls == "OrdinaryKriging":
        _expvario_cases(fix)
    return fix


BUILDERS = [gen_variogram_model, gen_vario_estimate, gen_standard_bins] + [
    functools.partial(build_kriging, c) for c in
    ("SimpleKriging", "OrdinaryKriging", "UniversalKriging", "OrdinaryKriging3D")]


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
