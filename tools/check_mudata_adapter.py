#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The MuData front-end's smoke against an INSTALLED mojolearn wheel. A test controller, never product code.

    VENV/bin/python tools/check_mudata_adapter.py --out DIR

Run with the interpreter of the venv that holds the installed wheel and the `mojolearn[anndata]` extra (anndata and
mudata), from outside any checkout (the verify smoke's adapters step, tools/ops/wheel_verify_smoke.py ADAPTER_EXTRAS, does both). It imports `mojolearn.adapters.mudata` from the
installed package and, on a small two-modality MuData (RNA counts in a CSR X, dense protein counts, a joint embedding
in obsm), checks:

  - every function of the AnnData front-end is there with `mod`, plus pp.intersect_obs;
  - a call with mod= writes that modality's slots with the bytes of the AnnData front-end called on a copy of it;
  - the joint calls (pp.neighbors with use_rep=, tl.leiden, tl.umap) write the MuData object's own slots with the
    bytes of the estimator called directly, and the muon-only methods are refused by name;
  - pp.intersect_obs keeps the common cells in each modality's order; copy=True leaves the object untouched.

The front-end is an ordinary adapter with no identity lanes of its own (AGENTS.md "MAX, Torch, AnnData and MuData are
ordinary adapters").
Writes DIR/mudata-smoke.json {status PASSED|FAILED, checks, problems}; exit 0 for PASSED, 1 for FAILED.
"""
import argparse
import json
import pathlib
import sys
import traceback

SCHEMA = "mojolearn.mudata-smoke.v1"


def _data(n=120):
    import anndata
    import mudata
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(3), n // 3)
    names = [f"c{i}" for i in range(n)]
    centers = rng.normal(0, 3, (3, 30))
    rna_x = np.where(centers[group] + rng.normal(0, 1, (n, 30)) > 0, rng.poisson(3.0, (n, 30)), 0)
    obs = pd.DataFrame({"group": pd.Categorical(group.astype(str))}, index=names)
    rna = anndata.AnnData(X=sp.csr_matrix(rna_x.astype(np.float32)), obs=obs.copy(),
                          var=pd.DataFrame(index=[f"g{j}" for j in range(30)]))
    prot = anndata.AnnData(X=(rng.normal(0, 4, (3, 8))[group] + rng.normal(0, 1, (n, 8))).astype(np.float32),
                           obs=obs.copy(), var=pd.DataFrame(index=[f"p{j}" for j in range(8)]))
    mdata = mudata.MuData({"rna": rna, "prot": prot})
    mdata.obsm["X_joint"] = (rng.normal(0, 4, (3, 6))[group] + rng.normal(0, 1, (n, 6))).astype(np.float32)
    return mdata


def _same(a, b):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _front_end(name):
    """The data-format front-end `name` of the installed package: `mojolearn.adapters.<name>` (the package is written as
    python_capi/mojolearn_capi and INSTALLED as `mojolearn`; lane w483: the import of `mojolearn_capi` failed on every
    installed package)."""
    import importlib
    import mojolearn
    try:
        return importlib.import_module("mojolearn.adapters." + name)
    except ImportError:
        module = getattr(getattr(mojolearn, "adapters", None), name, None)
        if module is None:
            raise
        return module


def run_checks():
    """{name: 'ok' | 'FAILED: why'} for every check."""
    import anndata
    import mudata
    import numpy as np
    import mojolearn
    try:
        mla = _front_end("anndata")
        mlm = _front_end("mudata")
    except ImportError as exc:
        return {"front-end": "FAILED: %s" % exc}
    checks = {}

    def check(name, fn):
        try:
            fn()
            checks[name] = "ok"
        except Exception as exc:  # recorded, never hidden
            checks[name] = "FAILED: %s: %s" % (type(exc).__name__, exc)
            traceback.print_exc()

    def table():
        assert sorted(vars(mlm.pp)) == sorted(list(vars(mla.pp)) + ["intersect_obs"])
        assert sorted(vars(mlm.tl)) == sorted(vars(mla.tl))

    def modality():
        mdata = _data()
        reference = mdata.mod["rna"].copy()
        mlm.pp.normalize_total(mdata, mod="rna", target_sum=1e4)
        mlm.pp.log1p(mdata, mod="rna")
        mlm.pp.pca(mdata, 5, mod="rna")
        mlm.pp.neighbors(mdata, 10, mod="rna")
        mlm.tl.leiden(mdata, mod="rna")
        mla.pp.normalize_total(reference, target_sum=1e4)
        mla.pp.log1p(reference)
        mla.pp.pca(reference, 5)
        mla.pp.neighbors(reference, 10)
        mla.tl.leiden(reference)
        rna = mdata.mod["rna"]
        assert rna.X.format == "csr" and _same(rna.X.data, reference.X.data)
        assert _same(rna.obsm["X_pca"], reference.obsm["X_pca"])
        assert _same(rna.obsp["connectivities"].data, reference.obsp["connectivities"].data)
        assert _same(rna.obs["leiden"].cat.codes.to_numpy(), reference.obs["leiden"].cat.codes.to_numpy())
        assert "X_pca" not in mdata.mod["prot"].obsm

    def joint():
        mdata = _data()
        mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
        distances, connectivities = mojolearn.neighbors_graph(mdata.obsm["X_joint"], 10)
        graph = mdata.obsp["connectivities"]
        # a SparseOutput (data, indices, indptr, shape); was a (indptr, indices, data) tuple, so [2] now named indptr
        assert graph.format == "csr" and _same(graph.data, connectivities.data)
        mlm.tl.leiden(mdata)
        labels = mojolearn.Leiden(label_order="size").fit(graph).labels_
        assert _same(mdata.obs["leiden"].cat.codes.to_numpy().astype(np.int32), labels)
        # tl.umap lays out the joint graph (lane sc-umap-graph-1)
        mlm.tl.umap(mdata, maxiter=30)
        z = mojolearn.UMAP(n_neighbors=10, metric="euclidean", n_epochs=30, min_dist=0.5).fit_transform(
            None, graph=graph)
        assert _same(mdata.obsm["X_umap"], z)

    def refusals():
        for call, words in ((lambda: mlm.pp.neighbors(_data()), "weighted nearest neighbours"),
                            (lambda: mlm.tl.leiden(_data()), "multiplex"),
                            (lambda: mlm.pp.pca(_data(), 4), "mod=")):
            try:
                call()
            except ValueError as exc:
                assert words in str(exc), exc
            else:
                raise AssertionError(f"not refused: {words}")

    def intersect():
        whole = _data()
        rna, prot = whole.mod["rna"][10:].copy(), whole.mod["prot"][:100].copy()
        mdata = mudata.MuData({"rna": rna, "prot": prot})
        mlm.pp.intersect_obs(mdata)
        assert list(mdata.mod["rna"].obs_names) == [f"c{i}" for i in range(10, 100)]
        assert list(mdata.mod["prot"].obs_names) == [f"c{i}" for i in range(10, 100)]
        assert mdata.n_obs == 90 and isinstance(mdata.mod["prot"], anndata.AnnData)

    def copy():
        mdata = _data()
        out = mlm.pp.pca(mdata, 3, mod="prot", copy=True)
        assert "X_pca" in out.mod["prot"].obsm and "X_pca" not in mdata.mod["prot"].obsm

    for name, fn in (("table", table), ("modality", modality), ("joint", joint), ("refusals", refusals),
                     ("pp.intersect_obs", intersect), ("copy", copy)):
        check(name, fn)
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    import mojolearn
    here = pathlib.Path(__file__).resolve().parents[1]
    problems = []
    if pathlib.Path(mojolearn.__file__).resolve().is_relative_to(here):
        problems.append("mojolearn imported from this checkout, not from the installed wheel: " + mojolearn.__file__)
    checks = run_checks()
    problems += [f"{name}: {state}" for name, state in checks.items() if state != "ok"]
    report = dict(schema=SCHEMA, mojolearn=getattr(mojolearn, "__version__", None), module=mojolearn.__file__,
                  checks=checks, problems=problems, status="FAILED" if problems else "PASSED")
    (out / "mudata-smoke.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"mudata smoke: {report['status']} " + " ".join(f"{k}={v.split(':')[0]}" for k, v in checks.items()))
    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
