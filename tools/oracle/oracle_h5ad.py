#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE OFFLINE ANNDATA CHECK OF write_h5ad AND read_h5ad (lane w631, 2026-12-23; plan
docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md item 5, task L8): the reference (anndata, with h5py) is called
here, offline, ONCE per regeneration or check, by the orchestrator; nothing here is imported by a test or by the
product, and no test runs it.

    # 1. the fixture AnnData writes, which our reader reads (checks/native_tests/h5ad_write_check.mojo
    #    test_anndata_written_fixture judges every element and value of it):
    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/oracle_h5ad.py fixture          # report only
    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/oracle_h5ad.py fixture --write  # (re)write it

    # 2. a file OUR writer wrote loads in real AnnData and equals the source (the native check keeps its round-trip
    #    file when MOJOLEARN_H5AD_KEEP names a path: test_round_trip_every_form):
    MOJOLEARN_H5AD_KEEP=$HOME/mojolearn-evidence/w631/ours.h5ad <the native check runner> h5ad_write_check
    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/oracle_h5ad.py check ~/mojolearn-evidence/w631/ours.h5ad

The interpreter needs anndata (0.14.0 was read for the format: anndata/_io/specs/methods.py), h5py, numpy, pandas and
scipy. Exit status 0: what was asked holds; 1: a difference (printed); 2: a usage error.

THE CONTAINER (`expected()`) is the native check's THE FIXTURE (checks/native_tests/h5ad_write_check.mojo `_fixture`),
value for value: X float32 (2, 3) 1..6; layers['counts'] CSR float32 [[1, 0, 2], [0, 3, 0]]; obs (index c0, c1):
cell_type categorical (B, T; codes 0, 1), n int32 (5, 7), flag bool (True, False), name strings (a, bb), score
nullable Int64 (3, NA); var (index g0, g1, g2) with no columns; obsm['X_pca'] float64 [[0.5, -1.5], [2.25, 1e300]];
obsp['distances'] CSR float64 [[0, 0.75], [0.75, 0]]; varm['PCs'] float32 (3, 1) 0.1, 0.2, 0.3; uns n = 5 (int64),
title 'hé', neighbors.params.k = 15; raw: X CSC float32 [[0, 0, 8], [9, 0, 0]], var (index g0, g1, g2).
"""
import pathlib
import sys

FIXTURE = pathlib.Path(__file__).resolve().parents[2] / "src/checks/native_tests/fixtures/h5ad/anndata_written.h5ad"


def expected():
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse

    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical.from_codes([0, 1], categories=["B", "T"]),
            "n": np.array([5, 7], dtype=np.int32),
            "flag": np.array([True, False]),
            "name": np.array(["a", "bb"], dtype=object),
            "score": pd.array([3, None], dtype="Int64"),
        },
        index=pd.Index(["c0", "c1"]),
    )
    var = pd.DataFrame(index=pd.Index(["g0", "g1", "g2"]))
    x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    counts = sparse.csr_matrix((np.array([1, 2, 3], dtype=np.float32), np.array([0, 2, 1]), np.array([0, 2, 3])),
                               shape=(2, 3))
    distances = sparse.csr_matrix((np.array([0.75, 0.75]), np.array([1, 0]), np.array([0, 1, 2])), shape=(2, 2))
    raw_x = sparse.csc_matrix((np.array([9, 8], dtype=np.float32), np.array([1, 0]), np.array([0, 1, 1, 2])),
                              shape=(2, 3))
    a = ad.AnnData(
        X=x,
        obs=obs,
        var=var,
        obsm={"X_pca": np.array([[0.5, -1.5], [2.25, 1e300]])},
        obsp={"distances": distances},
        varm={"PCs": np.array([[0.1], [0.2], [0.3]], dtype=np.float32)},
        layers={"counts": counts},
        uns={"n": np.int64(5), "title": "hé", "neighbors": {"params": {"k": np.int64(15)}}},
    )
    a.raw = ad.AnnData(X=raw_x, var=var.copy())
    return a


def _dense(m):
    from scipy import sparse

    return m.toarray() if sparse.issparse(m) else m


def differences(got, want):
    """Every difference between two AnnData objects in what the container holds (values, dtypes, kinds)."""
    import numpy as np
    import pandas as pd
    from scipy import sparse

    out = []

    def same_array(name, a, b):
        if sparse.issparse(a) != sparse.issparse(b) or (sparse.issparse(a) and a.format != b.format):
            out.append("%s: %s, want %s" % (name, type(a).__name__, type(b).__name__))
            return
        a, b = _dense(a), _dense(b)
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            out.append("%s: %s %s %r, want %s %s %r" % (name, a.dtype, a.shape, a, b.dtype, b.shape, b))

    def same_frame(name, a, b):
        if list(a.index) != list(b.index):
            out.append("%s.index: %r, want %r" % (name, list(a.index), list(b.index)))
        if list(a.columns) != list(b.columns):
            out.append("%s.columns: %r, want %r" % (name, list(a.columns), list(b.columns)))
            return
        for c in b.columns:
            x, y = a[c], b[c]
            if str(x.dtype) != str(y.dtype):
                out.append("%s[%r]: dtype %s, want %s" % (name, c, x.dtype, y.dtype))
            elif not x.equals(y):
                out.append("%s[%r]: %r, want %r" % (name, c, list(x), list(y)))

    def same_tree(name, a, b):
        if set(a) != set(b):
            out.append("%s: keys %r, want %r" % (name, sorted(a), sorted(b)))
            return
        for k in b:
            if isinstance(b[k], dict):
                same_tree("%s[%r]" % (name, k), a[k], b[k])
            elif isinstance(b[k], str):
                if a[k] != b[k]:
                    out.append("%s[%r]: %r, want %r" % (name, k, a[k], b[k]))
            else:
                same_array("%s[%r]" % (name, k), a[k], b[k])

    same_array("X", got.X, want.X)
    same_frame("obs", got.obs, want.obs)
    same_frame("var", got.var, want.var)
    for slot in ("obsm", "varm", "obsp", "varp", "layers"):
        g, w = getattr(got, slot), getattr(want, slot)
        if set(g.keys()) != set(w.keys()):
            out.append("%s: keys %r, want %r" % (slot, sorted(g.keys()), sorted(w.keys())))
            continue
        for k in w.keys():
            same_array("%s[%r]" % (slot, k), g[k], w[k])
    same_tree("uns", dict(got.uns), dict(want.uns))
    if (got.raw is None) != (want.raw is None):
        out.append("raw: %r, want %r" % (got.raw, want.raw))
    elif want.raw is not None:
        same_array("raw.X", got.raw.X, want.raw.X)
        same_frame("raw.var", got.raw.var, want.raw.var)
    _ = pd
    return out


def main(argv):
    import anndata as ad

    if len(argv) >= 1 and argv[0] == "fixture":
        write = "--write" in argv[1:]
        if write:
            FIXTURE.parent.mkdir(parents=True, exist_ok=True)
            expected().write_h5ad(FIXTURE, convert_strings_to_categoricals=False)
            print("wrote %s (anndata %s)" % (FIXTURE, ad.__version__ if hasattr(ad, "__version__") else "?"))
            return 0
        if not FIXTURE.exists():
            print("missing: %s (run with --write)" % FIXTURE)
            return 1
        diffs = differences(ad.read_h5ad(FIXTURE), expected())
        for d in diffs:
            print("DIFFERS " + d)
        return 1 if diffs else 0
    if len(argv) == 2 and argv[0] == "check":
        got = ad.read_h5ad(argv[1])
        diffs = differences(got, expected())
        for d in diffs:
            print("DIFFERS " + d)
        print("%s: %s" % (argv[1], "loads in anndata and equals the source" if not diffs else "%d differences" % len(diffs)))
        return 1 if diffs else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
