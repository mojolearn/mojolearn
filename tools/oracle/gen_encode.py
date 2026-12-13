#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the category encoders (lane oracle-G5b, 2026-12-04): `OrdinalEncoder`, `OneHotEncoder` and
`LabelEncoder` on numeric inputs.

    python3 -I tools/oracle/gen_encode.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/encode/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Run it with the oracle environment's interpreter
(~/mojolearn-evidence/oracle-venv/bin/python: scikit-learn 1.9.1); the reference is called here, offline, ONCE per
regeneration; nothing here is imported by a test or by the product. The format is tools/oracle/oracle_fixture.py's;
the check is checks/native_tests/oracle_encode.mojo. Everything is exact (categories, codes, indicators): the
inputs are float32 words and every expected value is one of them, an index, 0 / 1 or NaN.

The family's words (the check maps them onto the typed programs the encode and label doors build):
- ENC_OP_ORDINAL: N, D, M (held-out rows), USE_UNKNOWN (handle_unknown='use_encoded_value'), the floats
  UNKNOWN_VALUE and MISSING_VALUE (encoded_missing_value); slots X (N x D), the held-out rows (M x D). Outputs
  the category counts per column, the categories concatenated (NaN last), the transform of X, its
  inverse_transform, the transform of the held-out rows, then (USE_UNKNOWN) their inverse_transform. With
  handle_unknown='error' and an unknown held-out value the case is a refusal (the door's transform refusal).
- ENC_OP_ONEHOT: N, D, M, DROP 0 None, 1 'first', 2 'if_binary', IGNORE (handle_unknown='ignore'); slots as
  ENC_OP_ORDINAL. Outputs the category counts, the dense transform of X, its inverse_transform, then (IGNORE) the
  transform of the held-out rows and its inverse (None as NaN, as the Python boundary writes it).
- ENC_OP_LABEL: N, M; slots y (N float32 labels), the held-out labels (M). Outputs classes_, transform(y),
  inverse_transform(transform(y)); a held-out label outside classes_ is the transform refusal.
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sklearn
from sklearn import preprocessing as pp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "encode"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_encode.py --write"
SKLEARN = f"scikit-learn {sklearn.__version__}"
EXACT = ("categories, codes and indicators are float32 input words, indices, 0 / 1 or NaN: exact, NaN only against"
         " NaN")
UNKNOWN_REFUSAL = "found unknown categories in column"
DROPS = {None: 0, "first": 1, "if_binary": 2}


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def nan_none(a):
    """An inverse_transform as float64, scikit-learn's None (an unknown row) as NaN."""
    a = np.asarray(a, dtype=object)
    return np.array([[np.nan if v is None else float(v) for v in row] for row in a], float)


def table(r, n, cols):
    """n rows; column j drawn from its own small value set."""
    return f32(np.stack([r.choice(vals, n) for vals in cols], axis=1))


def cats_out(c, cats):
    c.output([len(k) for k in cats], 1, 0.0, 0.0)
    c.output(np.concatenate([np.asarray(k, float) for k in cats]), 1, 0.0, 0.0)


# ---------------------------------------------------------------------------------------------------- Ordinal


def ordinal_case(fix, name, x, xh, use_unknown=False, unknown_value=-1, missing=np.nan):
    kw = dict(encoded_missing_value=missing)
    if use_unknown:
        kw.update(handle_unknown="use_encoded_value", unknown_value=unknown_value)
    m = pp.OrdinalEncoder(**kw).fit(x)
    n, d = x.shape
    c = fix.case(name).op("ENC_OP_ORDINAL").items(d).word("N", n).word("D", d).word("M", len(xh))
    c.word("USE_UNKNOWN", int(use_unknown)).float("UNKNOWN_VALUE", unknown_value if use_unknown else 0.0)
    c.float("MISSING_VALUE", missing).input(x, 0).input(xh, 0)
    if not use_unknown:
        try:
            m.transform(xh)
        except ValueError as e:
            assert "unknown categories" in str(e)
            return c.refuse(UNKNOWN_REFUSAL)
    cats_out(c, m.categories_)
    t = m.transform(x)
    c.output(t, d, 0.0, 0.0).output(m.inverse_transform(t), d, 0.0, 0.0)
    th = m.transform(xh)
    c.output(th, d, 0.0, 0.0)
    if use_unknown:
        c.output(nan_none(m.inverse_transform(th)), d, 0.0, 0.0)
    return c.why(EXACT + "; an unknown row's inverse is None, stored as NaN")


def gen_ordinal():
    fix = fx("OrdinalEncoder", f"{SKLEARN} sklearn.preprocessing.OrdinalEncoder(handle_unknown, unknown_value,"
             " encoded_missing_value).fit(X)", "mojolearn.OrdinalEncoder(...).fit(X).transform(X)")
    r = rng("ordinal")
    cols = [[3.0, -1.0, 7.5, 0.0], [10.0, 20.0], [-0.5, 0.25, 1e6, -1e6, 2.0], [5.0]]
    x = table(r, 40, cols)
    xh = table(rng("ordinal-held"), 12, cols)
    ordinal_case(fix, "random_columns", x, xh)
    xu = xh.copy()
    xu[3, 0] = 99.0
    xu[7, 2] = -3.0
    ordinal_case(fix, "unknown_use_encoded_value", x, xu, use_unknown=True, unknown_value=-1)
    ordinal_case(fix, "unknown_value_large", x, xu, use_unknown=True, unknown_value=100)
    ordinal_case(fix, "unknown_error_refused", x, xu)
    xn = x.copy()
    xn[[2, 9, 30], 1] = np.nan
    xn[5, 2] = np.nan
    xnh = xh.copy()
    xnh[1, 1] = np.nan
    ordinal_case(fix, "nan_category_last", xn, xnh)
    ordinal_case(fix, "nan_encoded_missing_value", xn, xnh, missing=-2.0)
    signed = f32([[0.0], [-0.0], [1.0], [-0.0]])
    ordinal_case(fix, "signed_zero_one_category", signed, signed)
    return fix


# ---------------------------------------------------------------------------------------------------- OneHot


def onehot_case(fix, name, x, xh, drop=None, ignore=False):
    m = pp.OneHotEncoder(drop=drop, handle_unknown="ignore" if ignore else "error", sparse_output=False).fit(x)
    n, d = x.shape
    c = fix.case(name).op("ENC_OP_ONEHOT").items(d).word("N", n).word("D", d).word("M", len(xh))
    c.word("DROP", DROPS[drop]).word("IGNORE", int(ignore)).input(x, 0).input(xh, 0)
    if not ignore:
        try:
            m.transform(xh)
        except ValueError as e:
            assert "unknown categories" in str(e)
            return c.refuse(UNKNOWN_REFUSAL)
    c.output([len(k) for k in m.categories_], 1, 0.0, 0.0)
    t = m.transform(x)
    c.output(t, t.shape[1], 0.0, 0.0).output(m.inverse_transform(t).astype(float), d, 0.0, 0.0)
    if ignore:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            th = m.transform(xh)
            c.output(th, th.shape[1], 0.0, 0.0).output(nan_none(m.inverse_transform(th)), d, 0.0, 0.0)
    return c.why(EXACT + "; an all-zero block under handle_unknown='ignore' inverts to None, stored as NaN")


def gen_onehot():
    fix = fx("OneHotEncoder", f"{SKLEARN} sklearn.preprocessing.OneHotEncoder(drop, handle_unknown,"
             " sparse_output=False).fit(X)", "mojolearn.OneHotEncoder(...).fit(X).transform(X)")
    r = rng("onehot")
    cols = [[3.0, -1.0, 7.5], [10.0, 20.0], [-0.5, 0.25, 1e6, -1e6], [5.0]]
    x = table(r, 36, cols)
    xh = table(rng("onehot-held"), 10, cols)
    onehot_case(fix, "drop_none", x, xh)
    onehot_case(fix, "drop_first", x, xh, drop="first")
    onehot_case(fix, "drop_if_binary", x, xh, drop="if_binary")
    xu = xh.copy()
    xu[2, 0] = 55.0
    xu[6, 3] = 4.0
    onehot_case(fix, "unknown_ignore", x, xu, ignore=True)
    onehot_case(fix, "unknown_ignore_if_binary", x, xu, drop="if_binary", ignore=True)
    onehot_case(fix, "unknown_error_refused", x, xu)
    return fix


# ---------------------------------------------------------------------------------------------------- LabelEncoder


def label_case(fix, name, y, yh):
    m = pp.LabelEncoder().fit(y)
    c = fix.case(name).op("ENC_OP_LABEL").items(len(y)).word("N", len(y)).word("M", len(yh))
    c.input(y, 0).input(yh, 0)
    try:
        m.transform(yh)
    except ValueError as e:
        assert "unseen labels" in str(e)
        return c.refuse("previously unseen labels")
    t = m.transform(y)
    c.output(m.classes_, 1, 0.0, 0.0).output(t.astype(float), 1, 0.0, 0.0)
    c.output(m.inverse_transform(t), 1, 0.0, 0.0)
    return c.why(EXACT)


def gen_label():
    fix = fx("LabelEncoder", f"{SKLEARN} sklearn.preprocessing.LabelEncoder().fit(y)",
             "mojolearn.LabelEncoder().fit(y).transform(y)")
    r = rng("label")
    vals = f32([2.5, -1.0, 0.0, 1e7, -3e-5, 8.0])
    label_case(fix, "float_labels", f32(r.choice(vals, 50)), f32(r.choice(vals, 10)))
    label_case(fix, "integer_valued", f32(r.integers(-4, 5, 60)), f32([0.0, 1.0]))
    label_case(fix, "one_class", f32(np.full(7, 3.0)), f32([3.0]))
    label_case(fix, "unseen_refused", f32(r.choice(vals, 20)), f32([2.5, 4.0]))
    return fix


BUILDERS = [gen_ordinal, gen_onehot, gen_label]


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
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(BUILDERS)))) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
