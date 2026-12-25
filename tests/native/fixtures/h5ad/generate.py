"""Write the pinned AnnData fixture anndata_small.h5ad beside this file, ONCE, offline, outside a Mojolearn run.

PROVENANCE (lane w630, task L7 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md). anndata_small.h5ad is an
OUTSIDE SOURCE: written by the real anndata package (the producer versions are recorded into cases.json by this
script), so the core's .h5ad reader and its native container (formats/single_cell_data.mojo) are judged on a file the
reference wrote, never on one we wrote. The check src/checks/native_tests/h5ad_anndata_fixture_check.mojo reads it through the
library's own read_h5ad body and compares every element with the values below, worked by hand from this script (the
file is the only input; anndata never runs in a test). Run this script only to change the fixture: it needs anndata,
numpy, pandas and scipy; the check needs none of them. The orchestrator runs it once from the checkout's root
(`pixi run -e test python3 -I tests/native/fixtures/h5ad/generate.py`: the test environment has anndata, h5py, pandas
and scipy) and commits anndata_small.h5ad, anndata_small_gzip.h5ad and the updated cases.json (a 4 x 3 AnnData: a
few kilobytes each). No test imports or runs this script.

THE FILE (4 cells x 3 genes; every slot AnnData has, each element kind the reader maps):
  X        CSR float32 [[1, 0, 2], [0, 0, 3], [4, 5, 0], [0, 6, 0]]
  obs      index c0..c3; cell_type categorical (B, T, B, NK; categories B, NK, T, unordered); n_counts int64
           [3, 3, 9, 6]; is_doublet bool [False, True, False, False]
  var      index g0..g2; gene_ids str (ENSG1, ENSG2, ENSG3); highly_variable bool [True, False, True]
  obsm     X_pca float32 (4, 2)    varm  PCs float64 (3, 2)    layers  counts = X (CSR)
  obsp     connectivities CSR float32, the pairs (0, 1) and (2, 3) both ways    varp  corr float64 eye(3)
  uns      neighbors = {params: {n_neighbors: 15, method: 'umap'}, connectivities_key: 'connectivities'};
           cell_type_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
  raw      X and var of the same object (adata.raw = adata)
Written uncompressed (compression=None) so the bytes are the reader's contiguous datasets, and chunked once more with
gzip as anndata_small_gzip.h5ad (the reader's chunked, deflated path: the same elements)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    import anndata
    import h5py
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp

    # str arrays written as string-array whatever pandas makes of them (lane w855): with pandas 3, which the test
    # environment has, anndata's default writes the indexes and gene_ids as nullable-string-array groups, and cases.json
    # and the check state string-array (the other form: hdf5_check.mojo test_h5ad_str_index)
    anndata.settings.allow_write_nullable_strings = False
    x = sp.csr_matrix(np.array([[1, 0, 2], [0, 0, 3], [4, 5, 0], [0, 6, 0]], dtype=np.float32))
    obs = pd.DataFrame({"cell_type": pd.Categorical(["B", "T", "B", "NK"], categories=["B", "NK", "T"]),
                        "n_counts": np.array([3, 3, 9, 6], dtype=np.int64),
                        "is_doublet": np.array([False, True, False, False])},
                       index=pd.Index(["c0", "c1", "c2", "c3"]))
    var = pd.DataFrame({"gene_ids": ["ENSG1", "ENSG2", "ENSG3"],
                        "highly_variable": np.array([True, False, True])},
                       index=pd.Index(["g0", "g1", "g2"]))
    adata = anndata.AnnData(X=x, obs=obs, var=var)
    adata.obsm["X_pca"] = np.array([[0.5, -1.0], [1.5, 2.0], [-0.5, 0.0], [2.5, 1.0]], dtype=np.float32)
    adata.varm["PCs"] = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float64)
    adata.layers["counts"] = x.copy()
    adata.obsp["connectivities"] = sp.csr_matrix(np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
                                                          dtype=np.float32))
    adata.varp["corr"] = np.eye(3, dtype=np.float64)
    adata.uns["neighbors"] = {"params": {"n_neighbors": 15, "method": "umap"},
                              "connectivities_key": "connectivities"}
    adata.uns["cell_type_colors"] = np.array(["#1f77b4", "#ff7f0e", "#2ca02c"], dtype=object)
    adata.raw = adata
    adata.write_h5ad(ROOT / "anndata_small.h5ad", compression=None)
    adata.write_h5ad(ROOT / "anndata_small_gzip.h5ad", compression="gzip")
    cases = json.loads((ROOT / "cases.json").read_text())
    cases["producers"] = {"anndata": anndata.__version__, "h5py": h5py.__version__, "numpy": np.__version__,
                          "pandas": pd.__version__, "scipy": __import__("scipy").__version__}
    # lane w675a: the dtypes the file really holds for the index, pointer and codes datasets (the check maps each
    # through read_h5ad's width rule to the dtype it must serve); read back once from the uncompressed file
    with h5py.File(ROOT / "anndata_small.h5ad", "r") as h5:
        cases["stored_dtypes"] = {key: str(h5[key.replace(".", "/")].dtype) for key in cases["stored_dtypes"]}
    (ROOT / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")


if __name__ == "__main__":
    main()
