#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the fitted decompositions (lane oracle-G3b, 2026-12-04): `PCA` and `TruncatedSVD` against
scikit-learn.

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_decomposition_fit.py [--write]

Without --write it reports which files under checks/oracle_fixtures/decomposition_fit/ differ (exit 1 when any
does); with --write it rewrites them. scikit-learn is called here, offline, ONCE per regeneration, in float64 on the
float32-rounded inputs; nothing here is imported by a test or the product. The check is
checks/native_tests/oracle_decomposition_fit.mojo (host column).

Data: rows drawn with a separated spectrum (column scales), so every component is unique up to sign; each component
(and its transform column) is multiplied by the sign of its largest-magnitude entry, on both sides (the generator
asserts that entry leads the next by 5 %). Tolerances: values within 64 max(n, p) eps32 of the largest, vectors within
that over the smallest relative gap, projections within the vectors' bound times max |X - mean| p.

PCA words: KEEP_MODE (0 an integer n_components, 1 a fraction, 2 'mle'), COUNT, FRACTION, DENSE (svd_solver='full',
the R-SVD; else 'covariance_eigh'), WHITEN. Outputs: n_components_, mean_, singular_values_, explained_variance_,
explained_variance_ratio_, components_, the fit's transform (fit_transform) and noise_variance_.
TruncatedSVD (algorithm='randomized', the default): the matrix is exactly of rank r <= n_components + n_oversamples,
so the range finder captures its whole range and the randomized result is the exact truncated SVD (reference: the
float64 SVD through scikit-learn's arpack algorithm, the same quantities). Outputs: components_, singular_values_,
explained_variance_ (the variance of the transformed columns, ddof 0) and explained_variance_ratio_.
"""
import sys
import pathlib

import numpy as np
import sklearn
from sklearn.decomposition import PCA, TruncatedSVD

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "decomposition_fit"
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_decomposition_fit.py --write"
EPS32 = float(np.finfo(np.float32).eps)
SK = f"scikit-learn {sklearn.__version__}"


def _rng(seed):
    return np.random.default_rng(seed)


def _signs(comps):
    """+-1 per row of comps: the sign of its largest-magnitude entry (asserted to lead the next by 5 %)."""
    out = np.ones(comps.shape[0])
    for i, row in enumerate(comps):
        order = np.argsort(-np.abs(row), kind="stable")
        if len(row) > 1:
            assert abs(row[order[1]]) < 0.95 * abs(row[order[0]]), "sign entry too close"
        out[i] = 1.0 if row[order[0]] >= 0 else -1.0
    return out


def _data(seed, rows, cols, scales, shift=3.0):
    """Rows with separated column variances under a random rotation, re-drawn until the component signs are clear."""
    s = seed
    while True:
        rng = _rng(s)
        q, _ = np.linalg.qr(rng.standard_normal((cols, cols)))
        x = f32(rng.standard_normal((rows, cols)) * np.asarray(scales) @ q.T + shift * rng.standard_normal(cols))
        try:
            p = PCA(svd_solver="full").fit(x)
            _signs(p.components_)
            return x
        except AssertionError:
            s += 1000


def gen_pca():
    f = Fixture(FAMILY, "mojolearn.PCA", f"{SK} sklearn.decomposition.PCA (float64)",
                "mojolearn.PCA(n_components, svd_solver, whiten).fit_transform(X): n_components_, mean_, "
                "singular_values_, explained_variance_, explained_variance_ratio_, components_, noise_variance_", REGEN)
    cases = [
        ("cov_k2_60x5", 60, 5, [6, 4, 2.5, 1.2, 0.5], 2, "covariance_eigh", False),
        ("cov_all_40x4", 40, 4, [5, 3, 1.5, 0.7], 4, "covariance_eigh", False),
        ("full_k3_50x6", 50, 6, [8, 5, 3, 1.6, 0.8, 0.3], 3, "full", False),
        ("full_whiten_k2_30x4", 30, 4, [4, 2.2, 1.1, 0.4], 2, "full", True),
        ("cov_frac_80x6", 80, 6, [9, 4, 2, 1, 0.5, 0.25], 0.9, "covariance_eigh", False),
        ("cov_mle_200x5", 200, 5, [6, 4, 0.3, 0.29, 0.28], "mle", "covariance_eigh", False),
        ("cov_whiten_k3_45x5", 45, 5, [5, 3.5, 2, 1, 0.4], 3, "covariance_eigh", True),
    ]
    for k, (name, rows, cols, scales, nc, solver, whiten) in enumerate(cases):
        x = _data(500 + k, rows, cols, scales)
        p = PCA(n_components=nc, svd_solver=solver if solver == "full" else "covariance_eigh", whiten=whiten)
        z = p.fit_transform(x)
        keep = p.n_components_
        sg = _signs(p.components_)
        comps = p.components_ * sg[:, None]
        z = z * sg[None, :]
        ev = p.explained_variance_
        all_ev = PCA(svd_solver="full").fit(x).explained_variance_
        gaps = [all_ev[i] - all_ev[i + 1] for i in range(len(all_ev) - 1)]
        gap = min(gaps[:keep]) if keep < len(all_ev) else min(gaps) if gaps else all_ev[0]
        vbound = 64.0 * max(rows, cols) * EPS32 * all_ev[0] / gap
        xc = np.abs(x - p.mean_).max()
        keep_mode = 2 if nc == "mle" else (1 if isinstance(nc, float) else 0)
        c = f.case(name).op("PCA").items(1).word("ROWS", rows).word("COLS", cols)
        c.word("COUNT", nc if keep_mode == 0 else min(rows, cols)).word("KEEP_MODE", keep_mode)
        c.float("FRACTION", nc if keep_mode == 1 else 0.0).word("DENSE", 1 if solver == "full" else 0)
        c.word("WHITEN", 1 if whiten else 0)
        c.input(x, rows * cols)
        c.output([keep], 1, 0.0, 0.0)
        c.output(p.mean_, cols, 0.0, 8.0 * EPS32 * max(1.0, np.abs(x).max()))
        c.output(p.singular_values_, keep, 0.0, 64.0 * max(rows, cols) * EPS32 * p.singular_values_[0])
        c.output(ev, keep, 0.0, 64.0 * max(rows, cols) * EPS32 * all_ev[0])
        c.output(p.explained_variance_ratio_, keep, 0.0, 64.0 * max(rows, cols) * EPS32)
        c.output(comps, keep * cols, 0.0, vbound)
        ztol = vbound * xc * cols * (1.0 / np.sqrt(ev[-1]) if whiten else 1.0)
        if keep_mode == 0:
            c.output(z, rows * keep, 0.0, ztol)
        else:
            c.outslot(rows * keep, keep)
        c.output([p.noise_variance_], 1, 0.0, 64.0 * max(rows, cols) * EPS32 * all_ev[0])
        c.why("float32 PCA, components signed by their largest entry: n_components_ exact, values within 64 max(n, p) "
              "eps32 of the largest variance, vectors within that over the smallest gap, the transform within the "
              "vectors' bound times p max |X - mean| (over sqrt(variance) when whitened).")
    return f


def gen_tsvd():
    f = Fixture(FAMILY, "mojolearn.TruncatedSVD",
                f"{SK} sklearn.decomposition.TruncatedSVD(algorithm='arpack') (float64): the exact truncated SVD",
                "mojolearn.TruncatedSVD(n_components, random_state=seed).fit(X): components_, singular_values_, "
                "explained_variance_, explained_variance_ratio_", REGEN)
    cases = [("rank4_k2_40x7", 40, 7, 4, 2, 0), ("rank3_k3_25x5", 25, 5, 3, 3, 1), ("rank6_k4_60x9", 60, 9, 6, 4, 7)]
    for k, (name, rows, cols, rank, nc, seed) in enumerate(cases):
        s = 600 + k
        while True:
            rng = _rng(s)
            u, _ = np.linalg.qr(rng.standard_normal((rows, rank)))
            v, _ = np.linalg.qr(rng.standard_normal((cols, rank)))
            sv = np.geomspace(20.0, 2.0, rank)
            x = f32((u * sv) @ v.T + 0.5)
            t = TruncatedSVD(n_components=nc, algorithm="arpack").fit(x)
            try:
                _signs(t.components_)
                break
            except AssertionError:
                s += 1000
        sg = _signs(t.components_)
        comps = t.components_ * sg[:, None]
        full = np.linalg.svd(x.astype(np.float64), compute_uv=False)
        gap = min(full[i] - full[i + 1] for i in range(nc))
        c = f.case(name).op("TSVD").items(1).word("ROWS", rows).word("COLS", cols).word("COUNT", nc)
        c.word("OVERSAMPLES", 10).word("ITERATIONS", 0).word("AUTO", 1).word("SEED", seed)
        c.input(x, rows * cols)
        c.output(comps, nc * cols, 0.0, 64.0 * max(rows, cols) * EPS32 * full[0] / gap)
        c.output(t.singular_values_, nc, 0.0, 64.0 * max(rows, cols) * EPS32 * full[0])
        c.output(t.explained_variance_, nc, 0.0, 64.0 * max(rows, cols) * EPS32 * full[0] ** 2 / rows)
        c.output(t.explained_variance_ratio_, nc, 0.0, 64.0 * max(rows, cols) * EPS32 * full[0] ** 2 / rows
                 / x.astype(np.float64).var(axis=0).sum())
        c.why(f"X of exact rank {rank} <= n_components + n_oversamples: the randomized range is the whole range, so the "
              "result is the truncated SVD; values within 64 max(n, p) eps32 s_max (variances s_max^2 / n), vectors "
              "within that over the gap, signed by their largest entry.")
    return f


def main():
    write = main_args(sys.argv[1:])
    differ = write_family(FAMILY, [gen_pca(), gen_tsvd()], write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
