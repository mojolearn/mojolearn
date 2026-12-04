#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the single-cell count transformers (`mojolearn.Log1pTransformer`, `ArcsinhTransformer`,
`TotalCountNormalizer`; lane oracle-G3, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_omics.py [--write]

Without --write it reports which files under checks/oracle_fixtures/omics/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Scanpy is not in the oracle environment, so each reference is the
documented formula of the function the class follows, evaluated here in float64 with numpy on the float32 inputs:
Scanpy's `pp.log1p` (np.log1p(X) / np.log(base)), the cytometry arcsinh (np.arcsinh(X / cofactor), its inverse
np.sinh(Y) * cofactor; flowCore's arcsinhTransform with a = 0, b = 1 / cofactor), and Scanpy's `pp.normalize_total`
(target_sum None: the median of the positive row totals; exclude_highly_expressed: a column above max_fraction of a
row's total in some row is left out of every total; a zero-total row unchanged). Nothing here is imported by a test.

Words: N, D (a dense C-order n x d matrix); BASE, HAS_BASE; COFACTOR (float), INVERSE; TARGET (float), HAS_TARGET,
RULE, MAX_FRACTION (float), COLS_COUNT and C0 .. (column indices; no COLS_COUNT word: every column). Outputs:
the transformed values; TotalCountNormalizer also target_sum_ and excluded_.
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "omics"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_omics.py --write"
EPS32 = float(np.finfo(np.float32).eps)
NP = f"numpy {np.__version__}"


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def counts(r, n, d, lam=3.0, zeros=0.4):
    x = r.poisson(lam, (n, d)).astype(np.float64)
    x[r.random((n, d)) < zeros] = 0.0
    return f32(x)


def gen_log1p():
    f = Fixture(FAMILY, "mojolearn.Log1pTransformer", f"Scanpy pp.log1p's formula, {NP} np.log1p(X) / np.log(base)",
                "mojolearn.Log1pTransformer(base=base).fit_transform(X)", REGEN)
    r = rng("log1p")
    edge = f32([[0.0, 1.0, 3.0, 1e-7, 0.4, -0.25, 1e6, 3e38],
                [-1.0, -2.0, np.inf, np.nan, 1e-30, -0.99, 0.414, 2.5]])
    for name, x, base in (("counts", counts(r, 6, 9), None), ("counts_base2", counts(r, 4, 5), 2.0),
                          ("counts_base10", counts(r, 3, 7, 50.0), 10.0), ("edges", edge, None),
                          ("edges_base_e", edge, math.e)):
        c = f.case(name).op("SC_LOG1P").items(x.size).word("N", x.shape[0]).word("D", x.shape[1])
        c.word("HAS_BASE", 0 if base is None else 1).float("BASE", 1.0 if base is None else base)
        c.input(x, 1)
        with np.errstate(all="ignore"):
            want = np.log1p(x)
            if base is not None:
                want = want / np.log(np.float32(base))
        c.output(want, 1, 8 * EPS32, 1e-37)
        c.why("float32 log1p (about 2 ulp) and one float32 division by the float32 word log(base): 8 eps32 relative; "
              "-1 gives -inf and below -1 NaN as numpy; the base is the float32 word the door forms (log(float32("
              "base))), so e and 10 are compared against np.log of that word.")
    return f


def gen_arcsinh():
    f = Fixture(FAMILY, "mojolearn.ArcsinhTransformer",
                f"the cytometry arcsinh, {NP} np.arcsinh(X / cofactor) and np.sinh(Y) * cofactor",
                "mojolearn.ArcsinhTransformer(cofactor=c).fit_transform(X) / inverse_transform(Y)", REGEN)
    r = rng("arcsinh")
    x = f32(r.standard_normal((5, 8)) * np.exp(r.uniform(-3, 9, (5, 8))))
    edge = f32([[0.0, -0.0, 1.0, -1.0, 4095.0 * 5, 4097.0 * 5, 1e30, -1e30, np.inf, -np.inf, np.nan, 1e-6]])
    for name, data, cof in (("random_cof5", x, 5.0), ("random_cof150", x, 150.0), ("edges_cof5", edge, 5.0)):
        c = f.case(name).op("SC_ASINH").items(data.size).word("N", data.shape[0]).word("D", data.shape[1])
        c.float("COFACTOR", cof).word("INVERSE", 0)
        c.input(data, 1)
        with np.errstate(all="ignore"):
            want = np.arcsinh(data / cof)
        c.output(want, 1, 8 * EPS32, 1e-37)
        c.why("float32 asinh through log1p / log of the float32 x / cofactor: 8 eps32 relative (the quotient's "
              "rounding moves asinh by at most its relative error).")
    y = f32(r.uniform(-12, 12, (4, 6)))
    yedge = f32([[0.0, -0.0, 1e-6, 21.9, 22.1, -40.0, 88.0, 90.0, np.inf, np.nan]])
    for name, data in (("inverse_random", y), ("inverse_edges", yedge)):
        c = f.case(name).op("SC_ASINH").items(data.size).word("N", data.shape[0]).word("D", data.shape[1])
        c.float("COFACTOR", 5.0).word("INVERSE", 1)
        c.input(data, 1)
        with np.errstate(all="ignore"):
            want = np.sinh(data) * 5.0
        want = np.where(np.abs(want) >= 2.0 ** 128, np.sign(want) * np.inf, want)
        c.output(want, 1, 16 * EPS32, 1e-37)
        c.why("float32 sinh from expm1 / exp and one product by the cofactor: 16 eps32 relative; float32 overflow "
              "(|y| above about 89.4 with the cofactor) is the infinity.")
    return f


def normalize_total(x, target, rule, frac, cols):
    x = np.asarray(x, dtype=np.float64)
    n, d = x.shape
    excl = np.zeros(d)
    if cols is not None:
        excl[:] = 1.0
        excl[list(cols)] = 0.0
    if rule:
        first = (x * (excl == 0)).sum(1)
        hot = (x > first[:, None] * frac).any(0)
        excl[hot] = 1.0
    sums = (x * (excl == 0)).sum(1)
    if target is None:
        target = float(np.median(sums[sums > 0]))
    out = x.copy()
    for i in range(n):
        if sums[i] > 0:
            out[i] = x[i] / sums[i] * target
    return out, target, excl


def gen_total_count():
    f = Fixture(FAMILY, "mojolearn.TotalCountNormalizer",
                f"Scanpy pp.normalize_total's formula in float64 ({NP})",
                "mojolearn.TotalCountNormalizer(target_sum, columns=, exclude_highly_expressed=, max_fraction=)"
                ".fit_transform(X)", REGEN)
    r = rng("total_count")
    base = counts(r, 7, 10)
    base[3] = 0.0  # a zero-total row: unchanged
    hot = counts(r, 6, 8)
    hot[1, 2] = 500.0
    hot[4, 6] = 300.0
    even = counts(r, 6, 5, 8.0, 0.0)
    for name, x, target, rule, frac, cols in (
            ("target_given", base, 1e4, False, 0.05, None),
            ("target_median", base, None, False, 0.05, None),
            ("median_even_rows", even, None, False, 0.05, None),
            ("columns_subset", base, None, False, 0.05, [0, 2, 3, 7]),
            ("exclude_rule", hot, None, True, 0.2, None),
            ("exclude_rule_columns", hot, 50.0, True, 0.3, [1, 2, 3, 4, 6]),
            ("one_row", f32([[1.0, 3.0, 0.0, 4.0]]), None, False, 0.05, None)):
        want, tgt, excl = normalize_total(x, target, rule, frac, cols)
        n, d = x.shape
        c = f.case(name).op("SC_ROWTOTAL").items(x.size).word("N", n).word("D", d)
        c.word("HAS_TARGET", 0 if target is None else 1).float("TARGET", 0.0 if target is None else target)
        c.word("RULE", 1 if rule else 0).float("MAX_FRACTION", frac)
        if cols is not None:
            c.word("COLS_COUNT", len(cols))
            for i, v in enumerate(cols):
                c.word(f"C{i}", v)
        c.input(x, 1)
        rt = 4 * (d + 4) * EPS32
        c.output(want, 1, rt, 1e-30).output([tgt], 1, rt, 0.0).output(excl, 1, 0.0, 0.0)
        c.why(f"float32 row totals of {d} values (d eps32), one division and one product: {4 * (d + 4)} eps32 "
              "relative; the median of float32 totals the same; the excluded mask exact.")
    return f


def main():
    write = main_args(sys.argv[1:])
    differ = write_family(FAMILY, [gen_log1p(), gen_arcsinh(), gen_total_count()], write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
