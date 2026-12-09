# SPDX-License-Identifier: Apache-2.0
"""The neighbors family at the Python boundary through the C library: `device=` on the exact k-NN search, classifier
and regressor, the radius search, LocalOutlierFactor, NearestCentroid, the approximate indexes (IVF flat, PQ, SQ,
RaBitQ, CAGRA), the kernel-feature, semi-supervised and imputation classes; and every x_neighbors entry point called
twice in one process with the second call's bits equal to the first's.

Moved from the old package's tests (audit parity-tests E chunk 2, 2026-12-09), at e8b04101e1^:
bindings/mojolearn/tests/test_neighbors_device_boundary.py and test_x_neighbors_repeat.py (same data, parameters and
assertions). The construction-level device rows of these classes (default None, refusals, clone, pickle, check) are
python_capi/tests/test_parity_neighbors.py's (chunk 5). Not moved: the old `_check_both.on_device` twin and the
`_mojolearn_device` class flag (old package internals: the borrow is exercised here through the public `check`), and
test_x_neighbors_repeat's GPU-column-equals-CPU-column hash, which is the release's one verification (the core
verify), not a development test (as python_capi/tests/test_parity_ann.py).

Two-device rows run where this library is a GPU column and `device="cpu"` constructs (the CPU column's library
loaded beside it); elsewhere they are skipped by name. PolynomialCountSketch took `device=` in the old package; the
generated class does not (python_capi/mojolearn_capi/_generated_estimators.py PolynomialCountSketch.__init__), so
its rows show that gap.

PARALLEL PLAN: every test is independent (its own estimators, no shared state), so `pytest -n <cores>` splits the
cases over every core; the repeat test is one subprocess whose calls are deliberately sequential (the property is
the second call after the first in one process).
"""
import gc
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()


def _cpu_beside():
    if COLUMN["device"] == "cpu":
        return False
    try:
        ml.NearestNeighbors(n_neighbors=5, device="cpu")
    except Exception:
        return False
    return True


TWO_DEVICES = _cpu_beside()
two_devices = pytest.mark.skipif(not TWO_DEVICES, reason="one device in this process (a CPU column, or a GPU "
                                                         "column without the CPU column's library beside it)")
cpu_runs = pytest.mark.skipif(COLUMN["device"] != "cpu" and not TWO_DEVICES,
                              reason="device='cpu' runs on the CPU column or beside it")


def blobs(rows=320, cols=6, centers=4, seed=11):
    rng = np.random.default_rng(seed)
    means = rng.normal(0.0, 6.0, size=(centers, cols)).astype(np.float32)
    x = means[np.arange(rows) % centers] + rng.normal(0.0, 1.0, size=(rows, cols)).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32), (np.arange(rows) % centers).astype(np.int64)


def _flat(value):
    if isinstance(value, (tuple, list)):
        return [np.asarray(item) for item in value]
    return [np.asarray(value)]


class Case:
    def __init__(self, name, build, query, supervised=False, target=None):
        self.name, self.build, self.query, self.supervised, self.target = name, build, query, supervised, target
        self.data = lambda x: x

    def __repr__(self):
        return self.name

    def fit(self, model, x, y):
        if self.supervised:
            return model.fit(self.data(x), y if self.target is None else self.target(y))
        return model.fit(self.data(x))

    def answers(self, model, x):
        return _flat(self.query(model, self.data(x)))

    def on(self, data):
        self.data = data
        return self


CASES = [
    Case("NearestNeighbors", lambda **kw: ml.NearestNeighbors(n_neighbors=5, **kw),
         lambda m, x: m.kneighbors(x[:64])),
    Case("KNeighborsClassifier", lambda **kw: ml.KNeighborsClassifier(n_neighbors=5, **kw),
         lambda m, x: (m.predict(x[:64]), m.predict_proba(x[:64])), supervised=True),
    Case("KNeighborsClassifier-kneighbors", lambda **kw: ml.KNeighborsClassifier(n_neighbors=5, **kw),
         lambda m, x: m.kneighbors(x[:64]), supervised=True),
    Case("KNeighborsRegressor", lambda **kw: ml.KNeighborsRegressor(n_neighbors=5, **kw),
         lambda m, x: m.predict(x[:64]), supervised=True, target=lambda y: y.astype(np.float32)),
    Case("LocalOutlierFactor", lambda **kw: ml.LocalOutlierFactor(n_neighbors=10, novelty=True, **kw),
         lambda m, x: m.score_samples(x[:64])),
    Case("NearestCentroid", lambda **kw: ml.NearestCentroid(**kw), lambda m, x: m.predict(x[:64]), supervised=True),
    Case("IVFIndex", lambda **kw: ml.IVFIndex(8, 4, n_neighbors=5, **kw), lambda m, x: m.search(x[:64])),
    Case("IVFPQIndex", lambda **kw: ml.IVFPQIndex(8, 4, pq_dim=3, n_neighbors=5, **kw),
         lambda m, x: m.search(x[:64])),
    Case("IVFSQIndex", lambda **kw: ml.IVFSQIndex(8, 4, n_neighbors=5, **kw), lambda m, x: m.search(x[:64])),
    Case("IVFRaBitQIndex", lambda **kw: ml.IVFRaBitQIndex(8, 4, n_neighbors=5, **kw),
         lambda m, x: m.search(x[:64])),
    Case("CagraIndex", lambda **kw: ml.CagraIndex(graph_degree=8, intermediate_graph_degree=16, n_neighbors=5, **kw),
         lambda m, x: m.search(x[:64])),
    Case("PolynomialCountSketch", lambda **kw: ml.PolynomialCountSketch(n_components=16, random_state=0, **kw),
         lambda m, x: m.transform(x[:64])),
    Case("AdditiveChi2Sampler", lambda **kw: ml.AdditiveChi2Sampler(**kw),
         lambda m, x: m.transform(x[:64])).on(np.abs),
    Case("SkewedChi2Sampler", lambda **kw: ml.SkewedChi2Sampler(n_components=16, random_state=0, **kw),
         lambda m, x: m.transform(x[:64])).on(np.abs),
    Case("LabelPropagation", lambda **kw: ml.LabelPropagation(kernel="knn", n_neighbors=7, **kw),
         lambda m, x: m.predict(x[:64]), supervised=True),
    Case("LabelSpreading", lambda **kw: ml.LabelSpreading(kernel="knn", n_neighbors=7, **kw),
         lambda m, x: m.predict(x[:64]), supervised=True),
    Case("KNNImputer", lambda **kw: ml.KNNImputer(n_neighbors=3, **kw), lambda m, x: m.transform(x[:64])),
]
ids = [case.name for case in CASES]


@cpu_runs
def test_radius_neighbors_takes_device_and_queries_on_it():
    x, _ = blobs()
    model = ml.RadiusNeighbors(radius=3.0, device="cpu").fit(x)
    assert model.get_params()["device"] == "cpu" and model.vendor_used() == "cpu"
    rows = model.radius_neighbors(x[:16], sort_results=True)
    assert len(rows[0]) == 16
    if TWO_DEVICES:
        other = ml.RadiusNeighbors(radius=3.0).fit(x).radius_neighbors(x[:16], sort_results=True)
        for mine, theirs in zip(rows[1], other[1]):
            assert np.asarray(mine).tobytes() == np.asarray(theirs).tobytes()


@pytest.mark.parametrize("case", CASES, ids=ids)
def test_the_class_declares_device_and_runs_on_its_device(case):
    x, y = blobs()
    cls = type(case.build())
    assert "device" in cls._get_param_names()
    device = "cpu" if (COLUMN["device"] == "cpu" or TWO_DEVICES) else COLUMN["device"]
    model = case.fit(case.build(device=device), x, y)
    assert model.vendor_used() == ("cpu" if device == "cpu" else ml.vendor())
    assert case.answers(model, x)[0].shape[0] == 64


@two_devices
@pytest.mark.parametrize("case", CASES, ids=ids)
def test_two_devices_keep_their_own_module_across_interleaved_fits_and_queries(case):
    x, y = blobs()
    cpu = case.fit(case.build(device="cpu"), x, y)
    gpu = case.fit(case.build(), x, y)
    for _ in range(2):
        assert gpu.vendor_used() == ml.vendor() != "cpu" and cpu.vendor_used() == "cpu"
        assert case.answers(gpu, x)[0].shape == case.answers(cpu, x)[0].shape
        case.fit(cpu, x, y)


_IDENTICAL_CASES = [case for case in CASES if case.name in ("LabelPropagation", "LabelSpreading")]


@two_devices
@pytest.mark.parametrize("case", _IDENTICAL_CASES, ids=[case.name for case in _IDENTICAL_CASES])
def test_identical_mode_cpu_device_returns_the_gpu_bits(case):
    if ml.numeric_mode() != "identical":
        pytest.skip("bits are promised in identical mode only")
    x, y = blobs()
    gpu = case.fit(case.build(numeric_mode="identical"), x, y)
    cpu = case.fit(case.build(numeric_mode="identical", device="cpu"), x, y)
    for got, expected in zip(case.answers(cpu, x), case.answers(gpu, x)):
        assert got.dtype == expected.dtype and got.tobytes() == expected.tobytes()


@two_devices
@pytest.mark.parametrize("case", CASES, ids=ids)
def test_the_other_columns_answer_never_releases_the_owners_fitted_index(case):
    # `check` has the other column's library answer the same fitted model; the owner's answers keep their bits after
    # it and after a collection
    x, y = blobs()
    gpu = case.fit(case.build(numeric_mode="identical"), x, y)
    before = case.answers(gpu, x)
    result = gpu.check(x[:64])
    assert isinstance(result, dict)
    for got, expected in zip(case.answers(gpu, x), before):
        assert got.tobytes() == expected.tobytes()
    del result
    gc.collect()
    for got, expected in zip(case.answers(gpu, x), before):
        assert got.tobytes() == expected.tobytes()


@cpu_runs
def test_a_cloned_ivf_index_runs_on_its_sources_device():
    x, _ = blobs()
    model = ml.IVFIndex(8, 4, n_neighbors=5, device="cpu").fit(x)
    clone = model.__sklearn_clone__()
    assert clone.get_params()["device"] == "cpu"
    assert clone.fit(x).vendor_used() == "cpu"


_SCRIPT = r'''
import hashlib
import importlib
import sys
import numpy as np
ml = importlib.import_module(sys.argv[1])

rng = np.random.default_rng(0)
X = rng.standard_normal((96, 5)).astype(np.float32)
Xh = rng.standard_normal((24, 5)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(np.int32)
A = ((np.floor(X[:48, 3] * 2)[:, None] == np.floor(X[:48, 3] * 2)[None, :])
     & ~np.eye(48, dtype=bool)).astype(np.float32)
H = X.copy(); H[::7, 2] = np.nan
lab = np.where(np.arange(96) % 3 == 0, y, -1)

NAMES = ["lof.score_samples", "lof.predict", "lof.fit_predict", "nc.predict", "nc.predict_proba",
         "nc.predict_log_proba", "ocsvm.decision_function", "ocsvm.predict", "kpca.transform",
         "pcs.transform", "achi2.transform", "schi2.transform", "lp.predict_proba", "ls.predict_proba",
         "knn_imputer.transform", "pagerank", "connected_components", "louvain", "svgp.mean", "svgp.var"]


def calls():
    out = []
    lof = ml.LocalOutlierFactor(n_neighbors=5, novelty=True).fit(X)
    out += [lof.score_samples(Xh), lof.predict(Xh)]
    out += [ml.LocalOutlierFactor(n_neighbors=5).fit_predict(X)]
    nc = ml.NearestCentroid(shrink_threshold=0.2).fit(X, y)
    out += [nc.predict(Xh), nc.predict_proba(Xh), nc.predict_log_proba(Xh)]
    oc = ml.OneClassSVM(nu=0.3).fit(X)
    out += [oc.decision_function(Xh), oc.predict(Xh)]
    out += [ml.KernelPCA(n_components=3, kernel="rbf").fit(X).transform(Xh)]
    out += [ml.PolynomialCountSketch(n_components=16, random_state=1).fit(X).transform(Xh)]
    out += [ml.AdditiveChi2Sampler().fit(np.abs(X)).transform(np.abs(Xh))]
    out += [ml.SkewedChi2Sampler(n_components=16, random_state=1).fit(np.abs(X)).transform(np.abs(Xh))]
    out += [ml.LabelPropagation().fit(X, lab).predict_proba(Xh)]
    out += [ml.LabelSpreading().fit(X, lab).predict_proba(Xh)]
    out += [ml.KNNImputer(n_neighbors=3).fit(H).transform(H)]
    out += [ml.PageRank().fit(A).pagerank_]
    out += [ml.connected_components(A, directed=False)[1]]
    out += [ml.Louvain().fit(A).labels_]
    sg = ml.SVGP(n_inducing=8).fit(X, X[:, 0])
    out += list(sg.predict_f(Xh))
    h = hashlib.sha256()
    parts = []
    for a in out:
        a = np.ascontiguousarray(np.asarray(a))
        word = str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()
        h.update(word)
        parts.append(hashlib.sha256(word).hexdigest()[:16])
    return h.hexdigest(), parts


first, first_parts = calls()
second, _ = calls()
print("FIRST", first)
print("SECOND", second)
assert len(first_parts) == len(NAMES), (len(first_parts), len(NAMES))
for name, part in zip(NAMES, first_parts):
    print("PART", name, part)
assert first == second, "a second call in the same process moved the bits"
'''


def test_every_x_neighbors_entry_point_twice_in_one_process():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    proc = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _SCRIPT, ml.__name__], env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert any(line.startswith("SECOND") for line in proc.stdout.splitlines())
