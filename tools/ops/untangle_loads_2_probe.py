#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""RUN OWED probe of lane untangle-loads-2 (2026-12-02): the moved Mojo serves the same operations, and the
processes no longer load the other family's binding.

    python3 tools/ops/untangle_loads_2_probe.py        # from an installed wheel (or a built tree on PYTHONPATH)

Each check runs in its own fresh interpreter (what a process loads is decided from its first touch), all of them at
once across the host's cores (one process per check). One PASS/FAIL line per check; non-zero exit on any failure.
Nothing here times, records or compares bits against older code.

  host-infer      the explicit CPU host models of the kernel, decomposition and linear families fit, predict and
                  transform (the host saved-model block now on the composition door), and the process never loads
                  `_mojolearn_runtime_trees_host`
  host-density    HostKernelDensity and HostIsolationForest fit, score and hash (density operations moved too)
  host-archive    a saved HostRidge / HostKNeighborsClassifier answers `host_predict` (archive_infer_*,
                  archive_knn_*) without the tree host
  logistic-cw     LogisticRegression(class_weight='balanced') fits and predicts on the device and on device='cpu'
                  (label weights from the estimators binding); `_mojolearn_x_trees` never loads
  linear-svc-cw   LinearSVC(class_weight={0: 2.0, 1: 1.0}) fits and scores; neither `_mojolearn_x_trees` nor
                  `_mojolearn_svm` loads; `mojolearn.svm.SVC is mojolearn.SVC` once touched
  ols-tsqr        LinearRegression fits on the TSQR route (rows > cols, cols <= 511) with and without intercept,
                  weighted, and device='cpu'; HostLinearRegression fits; `_mojolearn_x_decomp` never loads
  forest-cw       RandomForestClassifier(class_weight='balanced') and AdaBoostClassifier still fit (the tree
                  family's own label-weights registration and the moved kernels)
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

_PRELUDE = r"""
import sys
import mojolearn as ml
def loaded(base):
    return sorted(n for n in sys.modules if n.rsplit('.', 1)[-1] == base or n.rsplit('.', 1)[-1].startswith(base + '_'))
def none_of(*bases):
    for base in bases:
        assert not loaded(base), base + ' loaded: ' + repr(loaded(base))
X = ml.Array.from_list([[float(i % 7), float((i * 3) % 5), float((i * 5) % 11)] for i in range(96)], '<f4')
yc = ml.Array.from_list([i % 2 for i in range(96)], '<i4')
yr = ml.Array.from_list([float((i * 7) % 13) / 3.0 for i in range(96)], '<f4')
"""

CHECKS = {
    "host-infer": r"""
from mojolearn import host_surface  # noqa: F401
from mojolearn._host_kernel import HostKernelRidge, HostSVC
from mojolearn._host_decomp import HostPCA
from mojolearn._host_linear import HostLogisticRegression
HostKernelRidge().fit(X, yr).predict(X)
HostSVC().fit(X, yc).decision_function(X)
HostPCA(n_components=2).fit(X).transform(X)
m = HostLogisticRegression().fit(X, yc); m.predict(X); m.predict_proba(X); m.model_sha256
none_of('_mojolearn_runtime_trees_host')
""",
    "host-density": r"""
from mojolearn._host_cluster import HostKernelDensity
from mojolearn._host_trees import HostIsolationForest
k = HostKernelDensity().fit(X); k.score_samples(X); k.model_sha256
f = HostIsolationForest(n_estimators=8, random_state=0).fit(X); f.score_samples(X); f.predict(X); f.model_sha256
""",
    "host-archive": r"""
import os, tempfile
d = tempfile.mkdtemp()
r = ml.Ridge().fit(X, yr); p = os.path.join(d, 'r.npz'); r.save(p)
ml.host_predict(p, X)
n = ml.KNeighborsClassifier(n_neighbors=3).fit(X, yc); q = os.path.join(d, 'n.npz'); n.save(q)
ml.host_predict(q, X)
none_of('_mojolearn_runtime_trees_host')
""",
    "logistic-cw": r"""
ml.LogisticRegression(class_weight='balanced').fit(X, yc).predict(X)
ml.LogisticRegression(class_weight='balanced', device='cpu').fit(X, yc).predict(X)
none_of('_mojolearn_x_trees')
""",
    "linear-svc-cw": r"""
from mojolearn.svm import LinearSVC
LinearSVC(class_weight={0: 2.0, 1: 1.0}).fit(X, yc).score(X, yc)
none_of('_mojolearn_x_trees', '_mojolearn_svm')
import mojolearn.svm as s
assert s.SVC is ml.SVC and s.SVR is ml.SVR
""",
    "ols-tsqr": r"""
w = ml.Array.from_list([1.0 + (i % 3) for i in range(96)], '<f4')
ml.LinearRegression().fit(X, yr).predict(X)
ml.LinearRegression(fit_intercept=False).fit(X, yr).predict(X)
ml.LinearRegression().fit(X, yr, sample_weight=w).predict(X)
ml.LinearRegression(device='cpu').fit(X, yr).predict(X)
from mojolearn._host_linear import HostLinearRegression
HostLinearRegression().fit(X, yr).predict(X)
none_of('_mojolearn_x_decomp')
""",
    "forest-cw": r"""
ml.RandomForestClassifier(n_estimators=4, class_weight='balanced', random_state=0).fit(X, yc).predict(X)
ml.AdaBoostClassifier(n_estimators=4, random_state=0).fit(X, yc).predict(X)
""",
}


def run(name):
    p = subprocess.run([sys.executable, "-c", _PRELUDE + CHECKS[name]], capture_output=True, text=True)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    return name, p.returncode, tail


def main():
    workers = min(len(CHECKS), os.cpu_count() or 1)
    print("untangle_loads_2_probe: %d checks on %d workers of %d cores" % (len(CHECKS), workers, os.cpu_count() or 1))
    bad = 0
    with ThreadPoolExecutor(workers) as pool:
        for name, rc, tail in pool.map(run, CHECKS):
            bad += rc != 0
            print("%s %s%s" % ("PASS" if rc == 0 else "FAIL", name, "" if rc == 0 else ": " + " | ".join(tail)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
