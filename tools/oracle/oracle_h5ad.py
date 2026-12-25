#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE OFFLINE ANNDATA CHECK OF write_h5ad (lane w631, 2026-12-23, completed by lane w631a; plan
docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md item 5, task L8): the references (anndata, with h5py and its
libhdf5) are called here, offline, ONCE per regeneration or check, by the orchestrator; nothing here is imported by a
test or by the product, and no test runs it (the form of tools/oracle/gen_prep.py: a reference called offline, its
answers pinned or compared, never a run-time dependency).

    # 1. the fixture AnnData writes, which our reader reads (checks/native_tests/h5ad_write_check.mojo
    #    test_anndata_written_fixture judges every element and value of it):
    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/oracle_h5ad.py fixture          # report only
    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/oracle_h5ad.py fixture --write  # (re)write it

    # 2. the files OUR writer wrote, opened by real libhdf5 (h5py) and real AnnData and compared field by field (the
    #    native check keeps them under the prefix MOJOLEARN_H5AD_KEEP names: PREFIX.h5ad and PREFIX.gzip.h5ad, THE
    #    FIXTURE without and with gzip; PREFIX.big-gzip.h5ad, 140000 rows: three global heap collections and a
    #    two-level chunk B-tree):
    MOJOLEARN_H5AD_KEEP=$HOME/mojolearn-evidence/w631/ours <the native check runner> h5ad_write_check
    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/oracle_h5ad.py check $HOME/mojolearn-evidence/w631/ours

THE CHECK, per file (exit 1 on any difference, each printed):
  a. anndata.read_h5ad loads it and every slot equals `expected()` (values, dtypes, frames' index and columns, uns);
  b. h5py walks it against a file AnnData itself writes from `expected()` (into a temporary directory): the same
     objects (groups and datasets) at the same paths, AnnData's extra empty dicts (varp, raw/varm) excepted; on each
     object the same attributes with the same values (encoding-type, encoding-version, _index, column-order, shape,
     ordered, na-value); on each dataset the same shape, values and dtype (integer widths may differ only for
     categorical codes and sparse indices / indptr, where the container keeps the dtype it was given and AnnData
     writes int8 / int32); string datasets variable-length UTF-8;
  c. the gzip file: every non-scalar, non-empty dataset chunked with the gzip filter (h5py's `compression`);
  d. the big file: X equals 0.5 * k and the index "k<k>" for k < 140000, obs/_index stored in more chunks than a
     B-tree node holds (64), and every chunk listed by libhdf5's own walk of the B-tree (`get_chunk_info`).

The interpreter needs anndata (0.14.0 was read for the format: anndata/_io/specs/methods.py), h5py, numpy, pandas and
scipy. Exit status 0: what was asked holds; 1: a difference (printed); 2: a usage error.

THE CONTAINER (`expected()`) is the native check's THE FIXTURE (checks/native_tests/h5ad_write_check.mojo `_fixture`),
value for value: X float32 (2, 3) 1..6; layers['counts'] CSR float32 [[1, 0, 2], [0, 3, 0]]; obs (index c0, c1):
cell_type categorical (B, T; codes 0, 1), n int32 (5, 7), flag bool (True, False), name strings (a, bb), score
nullable Int64 (3, NA); var (index g0, g1, g2) with no columns; obsm['X_pca'] float64 [[0.5, -1.5], [2.25, 1e300]];
obsp['distances'] CSR float64 [[0, 0.75], [0.75, 0]]; varm['PCs'] float32 (3, 1) 0.1, 0.2, 0.3; uns n = 5 (int64),
title 'hé', neighbors.params.k = 15; raw: X CSC float32 [[0, 0, 8], [9, 0, 0]], var (index g0, g1, g2).
TWO FIXTURES, ONE DIRECTORY (lane w855): anndata_written.h5ad lies beside the files of tests/native/fixtures/h5ad/
generate.py. This one holds what those do not (a nullable integer, a CSC raw matrix, an int32 column, a text that is not
ASCII) and is the very container the writer's check writes, so `expected()` serves both this fixture and THE CHECK.
"""
import pathlib
import sys
import tempfile

FIXTURE = pathlib.Path(__file__).resolve().parents[2] / "tests/native/fixtures/h5ad/anndata_written.h5ad"
BIG_ROWS = 140000
#: datasets whose integer width the container keeps as given (AnnData writes int8 codes and scipy's int32 indices)
WIDTH_FREE = ("codes", "indices", "indptr")
#: AnnData writes these empty dicts for every object; the container holds nothing there, so our file has none
ANNDATA_EXTRAS = ("varp", "raw/varm")


def expected():
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse

    # str arrays written as string-array whatever pandas makes of them: with pandas 3 anndata's default writes the
    # indexes and str columns as nullable-string-array groups (that form: hdf5_check.mojo test_h5ad_str_index)
    ad.settings.allow_write_nullable_strings = False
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
    return out


def _objects(f):
    """{path: h5py object} of every group and dataset below the root."""
    found = {}
    f.visititems(lambda name, obj: found.__setitem__(name, obj))
    return found


def _attr_value(v):
    import numpy as np

    if isinstance(v, bytes):
        return v.decode("utf-8")
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return ("empty", v.dtype.kind)
        return [x.decode("utf-8") if isinstance(x, bytes) else (x.item() if hasattr(x, "item") else x) for x in v]
    if hasattr(v, "item"):
        return v.item()
    return v


def structure_differences(ours_path, theirs_path):
    """THE CHECK b (module note): our file against AnnData's own, object by object, through libhdf5."""
    import h5py
    import numpy as np

    out = []
    with h5py.File(ours_path, "r") as ours, h5py.File(theirs_path, "r") as theirs:
        for label, f in (("ours", ours), ("anndata", theirs)):
            if f.attrs.get("encoding-type") is None:
                out.append("%s: the root has no encoding-type" % label)
        root = {k: _attr_value(v) for k, v in theirs.attrs.items()}
        mine = {k: _attr_value(v) for k, v in ours.attrs.items()}
        if root != mine:
            out.append("/: attributes %r, AnnData's %r" % (mine, root))
        a, b = _objects(ours), _objects(theirs)
        extra = sorted(set(a) - set(b))
        missing = sorted(p for p in set(b) - set(a) if not any(p == e or p.startswith(e + "/") for e in ANNDATA_EXTRAS))
        if extra:
            out.append("objects only in ours: %r" % extra)
        if missing:
            out.append("objects only in AnnData's: %r" % missing)
        for path in sorted(set(a) & set(b)):
            x, y = a[path], b[path]
            if isinstance(x, h5py.Group) != isinstance(y, h5py.Group):
                out.append("%s: %s, AnnData's %s" % (path, type(x).__name__, type(y).__name__))
                continue
            xa = {k: _attr_value(v) for k, v in x.attrs.items()}
            ya = {k: _attr_value(v) for k, v in y.attrs.items()}
            if xa != ya:
                out.append("%s: attributes %r, AnnData's %r" % (path, xa, ya))
            if isinstance(x, h5py.Group):
                continue
            if x.shape != y.shape:
                out.append("%s: shape %r, AnnData's %r" % (path, x.shape, y.shape))
                continue
            xs, ys = h5py.check_string_dtype(x.dtype), h5py.check_string_dtype(y.dtype)
            if (xs is None) != (ys is None):
                out.append("%s: dtype %s, AnnData's %s" % (path, x.dtype, y.dtype))
                continue
            if xs is not None:
                if xs.encoding != "utf-8" or xs.length is not None:
                    out.append("%s: strings %r, want variable-length UTF-8" % (path, xs))
                xv = [s.decode("utf-8") if isinstance(s, bytes) else s for s in np.asarray(x[()]).ravel()]
                yv = [s.decode("utf-8") if isinstance(s, bytes) else s for s in np.asarray(y[()]).ravel()]
                if xv != yv:
                    out.append("%s: %r, AnnData's %r" % (path, xv, yv))
                continue
            width_free = path.rsplit("/", 1)[-1] in WIDTH_FREE
            if x.dtype != y.dtype and not (width_free and x.dtype.kind in "iu" and y.dtype.kind in "iu"):
                out.append("%s: dtype %s, AnnData's %s" % (path, x.dtype, y.dtype))
                continue
            if not np.array_equal(np.asarray(x[()]), np.asarray(y[()])):
                out.append("%s: %r, AnnData's %r" % (path, x[()], y[()]))
    return out


def gzip_differences(path):
    """THE CHECK c: every non-scalar, non-empty dataset chunked with gzip."""
    import h5py

    out = []
    with h5py.File(path, "r") as f:
        for name, obj in _objects(f).items():
            if isinstance(obj, h5py.Dataset) and obj.shape not in ((), None) and obj.size > 0:
                if obj.compression != "gzip" or obj.chunks is None:
                    out.append("%s: compression %r chunks %r, want gzip" % (name, obj.compression, obj.chunks))
    return out


def big_differences(path):
    """THE CHECK d: the 140000-row file's values, and libhdf5's own walk of its two-level chunk B-tree."""
    import anndata as ad
    import h5py
    import numpy as np

    out = []
    a = ad.read_h5ad(path)
    want_x = (0.5 * np.arange(BIG_ROWS, dtype=np.float64)).reshape(BIG_ROWS, 1)
    if a.X.dtype != np.float64 or a.X.shape != want_x.shape or not np.array_equal(a.X, want_x):
        out.append("X: %s %s, want float64 (%d, 1) 0.5 * k" % (a.X.dtype, a.X.shape, BIG_ROWS))
    if list(a.obs_names) != ["k%d" % k for k in range(BIG_ROWS)]:
        out.append("obs_names differ from k0 .. k%d" % (BIG_ROWS - 1))
    with h5py.File(path, "r") as f:
        index = f["obs/_index"]
        n = index.id.get_num_chunks()
        if n <= 64:
            out.append("obs/_index: %d chunks, want more than a node's 64 (a two-level B-tree)" % n)
        for i in range(n):
            info = index.id.get_chunk_info(i)
            if info.size <= 0:
                out.append("obs/_index chunk %d: %r" % (i, info))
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
        prefix = argv[1]
        total = 0
        with tempfile.TemporaryDirectory() as scratch:
            theirs = pathlib.Path(scratch) / "anndata.h5ad"
            expected().write_h5ad(theirs, convert_strings_to_categoricals=False)
            for suffix, gz in ((".h5ad", False), (".gzip.h5ad", True)):
                path = prefix + suffix
                if not pathlib.Path(path).exists():
                    print("MISSING %s (the native check writes it when MOJOLEARN_H5AD_KEEP=%s)" % (path, prefix))
                    total += 1
                    continue
                diffs = differences(ad.read_h5ad(path), expected()) + structure_differences(path, theirs)
                if gz:
                    diffs += gzip_differences(path)
                for d in diffs:
                    print("DIFFERS %s: %s" % (path, d))
                print("%s: %s" % (path, "opened by h5py and anndata, equal to AnnData's own file" if not diffs
                                  else "%d differences" % len(diffs)))
                total += len(diffs)
        big = prefix + ".big-gzip.h5ad"
        if not pathlib.Path(big).exists():
            print("MISSING %s" % big)
            total += 1
        else:
            diffs = big_differences(big)
            for d in diffs:
                print("DIFFERS %s: %s" % (big, d))
            print("%s: %s" % (big, "loads, its two-level chunk B-tree walked by libhdf5" if not diffs
                              else "%d differences" % len(diffs)))
            total += len(diffs)
        return 1 if total else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
