# SPDX-License-Identifier: Apache-2.0
"""Write the model-file fixtures of the C library's save / load smoke (lane P3-S1 SAVE-LOAD; capi/tests/smoke_p3save.h).

A TESTING TOOL, run ONCE by the orchestrator on the CPU column (never by a lane, never inside the product): for every
estimator of the table below it fits the EXISTING PYTHON PACKAGE's class on a small fixed fixture, saves it with the
class's own `save` (the file the C library must load), and writes beside it the X and the saved model's own output for
one method (what the loaded C state must answer, exactly) and its `digest_`:

    capi/tests/fixtures/archives/<Estimator>.npz      the Python save
    capi/tests/fixtures/archives/<Estimator>.expect   "MLEXPCT1", int64 op, rows, x_cols, out_cols, X float64,
                                                      the expected output float64 (row-major, little-endian)
    capi/tests/fixtures/archives/<Estimator>.digest   the Python model's digest_ (or the refusal's class name)

The expected output is the Python model's prediction AFTER a save and a load in Python (the file's model, not the
in-memory fit), so the C state loaded from the same file must give the same bits on the same column.

Parallel by estimator (AGENTS.md hard rule "parallelize tests and experiments by default"): one process per
estimator, `--workers` processes at a time (default: the host's cores, bounded by the measured memory per worker:
each fit is a 12-row fixture, well under 200 MB a worker). Run from the repository root with the package importable:

    python3 tools/ops/gen_archive_fixtures.py --out capi/tests/fixtures/archives --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import struct
import sys

# MOJOLEARN_OP_* (capi/mojolearn_core.h)
OP_PREDICT = 4
OP_TRANSFORM = 9
OP_SCORE_SAMPLES = 13
OP_NONE = -1

# (estimator, constructor keywords, fit target: None / "cls" / "cls3" / "reg" / "spd", the method run on X, its op[,
# the fixture's file name when one class has two fixtures])
CASES = [
    ("KMeans", {"n_clusters": 2, "random_state": 7}, None, "predict", OP_PREDICT),
    ("StandardScaler", {}, None, "transform", OP_TRANSFORM),
    ("MinMaxScaler", {"feature_range": (-1.0, 2.0)}, None, "transform", OP_TRANSFORM),
    ("LinearRegression", {}, "reg", "predict", OP_PREDICT),
    ("Ridge", {"alpha": 0.5}, "reg", "predict", OP_PREDICT),
    ("ElasticNet", {"alpha": 0.1, "l1_ratio": 0.3}, "reg", "predict", OP_PREDICT),
    ("Lasso", {"alpha": 0.1}, "reg", "predict", OP_PREDICT),
    ("LogisticRegression", {}, "cls", "predict", OP_PREDICT),
    # Cholesky's query is `solve` (bindings/mojolearn/_cholesky_impl.py:186; core/schema/cholesky.json: op PREDICT)
    ("Cholesky", {}, "spd", "solve", OP_PREDICT),
    ("PCA", {"n_components": 2}, None, "transform", OP_TRANSFORM),
    ("TruncatedSVD", {"n_components": 2}, None, "transform", OP_TRANSFORM),
    ("KernelRidge", {"alpha": 0.5, "kernel": "rbf", "gamma": 0.1}, "reg", "predict", OP_PREDICT),
    ("Nystroem", {"n_components": 5, "random_state": 3}, None, "transform", OP_TRANSFORM),
    ("RBFSampler", {"n_components": 5, "random_state": 3}, None, "transform", OP_TRANSFORM),
    ("RandomForestClassifier", {"n_estimators": 5, "random_state": 1}, "cls", "predict", OP_PREDICT),
    ("RandomForestRegressor", {"n_estimators": 5, "random_state": 1}, "reg", "predict", OP_PREDICT),
    ("DecisionTreeClassifier", {"random_state": 1}, "cls", "predict", OP_PREDICT),
    ("DecisionTreeRegressor", {"random_state": 1}, "reg", "predict", OP_PREDICT),
    ("ExtraTreesClassifier", {"n_estimators": 5, "random_state": 1}, "cls", "predict", OP_PREDICT),
    ("ExtraTreesRegressor", {"n_estimators": 5, "random_state": 1}, "reg", "predict", OP_PREDICT),
    ("IsolationForest", {"n_estimators": 10, "random_state": 2}, None, "predict", OP_PREDICT),
    ("DBSCAN", {"eps": 3.0, "min_samples": 3, "prediction_data": True}, None, "predict", OP_PREDICT),
    ("KernelDensity", {"bandwidth": 1.5}, None, "score_samples", OP_SCORE_SAMPLES),
    ("GaussianMixture", {"n_components": 2, "random_state": 4}, None, "predict", OP_PREDICT),
    ("AgglomerativeClustering", {"n_clusters": 2, "linkage": "single", "prediction_data": True}, None, "predict",
     OP_PREDICT),
    ("SpectralClustering", {"n_clusters": 2, "n_neighbors": 5, "random_state": 5, "prediction_data": True}, None,
     "predict", OP_PREDICT),
    ("NearestNeighbors", {"n_neighbors": 3}, None, None, OP_NONE),
    ("KNeighborsClassifier", {"n_neighbors": 3}, "cls", "predict", OP_PREDICT),
    ("KNeighborsRegressor", {"n_neighbors": 3}, "reg", "predict", OP_PREDICT),
    # lane AUDIT-P3-S1: the kernel SVM and UMAP files are read and written through C (core/archive_member_svm.mojo,
    # core/archive_member_manifold.mojo); a binary SVC with its sigmoid words, a one-vs-one SVC (three classes: the
    # pair machines and the public layout), an SVR with a poly kernel (kernel_params), a UMAP
    ("SVC", {"probability": True, "random_state": 0}, "cls", "predict", OP_PREDICT),
    ("SVC", {"decision_function_shape": "ovo"}, "cls3", "predict", OP_PREDICT, "SVC_ovo"),
    ("SVR", {"kernel": "poly", "degree": 2, "coef0": 1.0}, "reg", "predict", OP_PREDICT),
    ("UMAP", {"n_neighbors": 5, "random_state": 6}, None, "transform", OP_TRANSFORM),
    # formats the C library refuses in words for now (their files, to check the refusal)
    ("GaussianProcessRegressor", {}, "reg", None, OP_NONE),
    ("GaussianProcessClassifier", {}, "cls", None, OP_NONE),
]


def _fixture():
    """The conformance fixture's shape (12 rows x 3: two groups of six around 0 and 10), float32 values; class labels
    3 and 7 (numeric labels the loaded C state must restore), regression targets the row numbers."""
    rows = []
    for i in range(12):
        base = 0.0 if i < 6 else 10.0
        rows.append([base + 0.25 * (i % 6), base - 0.5 * (i % 3), base + 0.125 * i])
    labels = [3] * 6 + [7] * 6
    values = [float(i) for i in range(12)]
    return rows, labels, values


def _labels3():
    """Three classes (2, 5, 9) over the fixture's rows, four each, interleaved so every class has rows of both
    groups (a one-vs-one SVC: three pair machines)."""
    return [(2, 5, 9)[i % 3] for i in range(12)]


def _run(case, out_dir):
    name, params, target, method, op = case[:5]
    file_name = case[5] if len(case) > 5 else name
    import mojolearn
    import numpy as np

    rows, labels, values = _fixture()
    x = np.asarray(rows, dtype=np.float32)
    cls = getattr(mojolearn, name)
    model = cls(**params)
    if target == "cls":
        model.fit(x, np.asarray(labels, dtype=np.int64))
    elif target == "cls3":
        model.fit(x, np.asarray(_labels3(), dtype=np.int64))
    elif target == "reg":
        model.fit(x, np.asarray(values, dtype=np.float32))
    elif target == "spd":
        a = x[:4, :3].astype(np.float64)
        spd = (a.T @ a + 4.0 * np.eye(3)).astype(np.float32)
        model.fit(spd)
        x = x[:3, :2].copy()
    else:
        model.fit(x)
    path = os.path.join(out_dir, file_name + ".npz")
    model.save(path)
    loaded = cls.load(path)
    expect = np.zeros((x.shape[0], 0))
    if method is not None:
        answer = np.asarray(getattr(loaded, method)(x), dtype=np.float64)
        expect = answer.reshape(x.shape[0], -1)
    with open(os.path.join(out_dir, file_name + ".expect"), "wb") as f:
        f.write(b"MLEXPCT1")
        f.write(struct.pack("<qqqq", op, x.shape[0], x.shape[1], expect.shape[1]))
        f.write(np.ascontiguousarray(x, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(expect, dtype="<f8").tobytes())
    try:
        digest = loaded.digest_
    except Exception as error:  # the refusal's class name: the C digest refuses the same estimators
        digest = "refused: " + type(error).__name__
    with open(os.path.join(out_dir, file_name + ".digest"), "w") as f:
        f.write(digest + "\n")
    return file_name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="capi/tests/fixtures/archives")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--only", default="", help="comma-separated estimator names")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    only = {n for n in args.only.split(",") if n}
    cases = [c for c in CASES if not only or (c[0] in only or (len(c) > 5 and c[5] in only))]
    failed = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(_run, case, args.out): (case[5] if len(case) > 5 else case[0]) for case in cases}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                future.result()
                print("gen_archive_fixtures: wrote", name)
            except Exception as error:
                failed.append(name)
                print("gen_archive_fixtures: FAILED", name, type(error).__name__, error, file=sys.stderr)
    if failed:
        print("gen_archive_fixtures: %d of %d failed: %s" % (len(failed), len(cases), ", ".join(sorted(failed))),
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
