# SPDX-License-Identifier: Apache-2.0
"""The tree estimators' `device=` at the fit level, and every trees-family entry called twice in one process (audit
parity-tests E, chunk 2, 2026-12-09), as the old package's tests held them
(bindings/mojolearn/tests/test_trees_device_boundary.py and test_trees_repeat.py at e8b04101e1^).

The conformance replay (test_conformance.py test_digest_device_and_numeric_mode) holds the construction-time device
refusal of the column's other device and the device=True refusal; here: get_params of device, the fit's
vendor_used, device='cpu' beside a GPU column (the core's own words: "Load libmojolearn_core (the CPU column) beside
it for device='cpu'"), fast-mode refusal, clone and pickle, a saved forest independent of the device, 'tpu' refused at
construction and set_params, and set_params moving the next fit. The cross-column digest equality of the old repeat
test is the release's one core verify; the in-process second call is kept here.

Names used, all in python_capi/mojolearn_capi/_generated_estimators.py: RandomForest*/ExtraTrees*/DecisionTree*,
IsolationForest, GradientBoosting, OrderedRMSE, ExperimentalTwoLevelFeatureFreq, BaggingClassifier,
AdaBoostClassifier, AdaBoostRegressor, DARTRegressor, RandomTreesEmbedding, VotingRegressor, OneVsRestClassifier,
TreeExplainer; host_predict / host_predict_proba (_generated_functions.py); vendor, column; save, load, vendor_used,
set_params, get_params (_runtime.py _Estimator).

PARALLEL PLAN: every test is independent (its own estimators, its own tmp_path): `pytest -n <cores>`.
"""
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml

CLASSIFIERS = [ml.RandomForestClassifier, ml.ExtraTreesClassifier, ml.DecisionTreeClassifier]
REGRESSORS = [ml.RandomForestRegressor, ml.ExtraTreesRegressor, ml.DecisionTreeRegressor]
SUPERVISED = CLASSIFIERS + REGRESSORS
CLASSES = SUPERVISED + [ml.IsolationForest]
TWO_DEVICES = ml.vendor() != "cpu"
IDENTICAL = ml.column()["numeric_mode"] == "identical"
two_devices = pytest.mark.skipif(not TWO_DEVICES, reason="a CPU-only installation has one device")
identical_only = pytest.mark.skipif(not IDENTICAL, reason="device='cpu' runs identical only")


def _cpu_column_reachable():
    """device='cpu' runs here: the CPU column itself, or a GPU column with the CPU library loaded beside it (the core's
    refusal otherwise says "Load libmojolearn_core (the CPU column) beside it for device='cpu'")."""
    if not IDENTICAL:
        return False
    try:
        ml.RandomForestClassifier(device="cpu")
    except ValueError:
        return False
    return True


CPU_REACHABLE = _cpu_column_reachable()
cpu_reachable = pytest.mark.skipif(not CPU_REACHABLE, reason="the CPU column is not loaded in this process")
REFUSAL = "device must be 'gpu', 'cpu' or None, got"


def data(cls, rows=240, cols=6, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.random((rows, cols), dtype=np.float32)
    if cls in CLASSIFIERS:
        return x, (x[:, 0] + x[:, 1] > 1.0).astype(np.int64)
    return x, (x @ np.arange(1, cols + 1, dtype=np.float32)).astype(np.float32)   # input targets only


def build(cls, **params):
    if cls is ml.IsolationForest:
        return cls(n_estimators=8, **params)
    if cls in (ml.DecisionTreeClassifier, ml.DecisionTreeRegressor):
        return cls(max_depth=5, **params)
    return cls(n_estimators=8, max_depth=5, **params)


def fit(model, cls):
    x, y = data(cls)
    return (model.fit(x) if cls is ml.IsolationForest else model.fit(x, y)), x


def answer(model, cls, x):
    if cls is ml.IsolationForest:
        return np.asarray(model.score_samples(x))
    if cls in CLASSIFIERS:
        return np.asarray(model.predict_proba(x))
    return np.asarray(model.predict(x))


# ---------------------------------------------------------------- device= (test_trees_device_boundary.py)


@pytest.mark.parametrize("cls", CLASSES)
def test_device_is_a_constructor_parameter_with_default_none(cls):
    assert cls().get_params()["device"] is None
    assert cls(device=None).get_params()["device"] is None
    if CPU_REACHABLE:
        assert cls(device="cpu").get_params()["device"] == "cpu"
    if TWO_DEVICES:
        assert cls(device="gpu").get_params()["device"] == "gpu"


@pytest.mark.parametrize("cls", CLASSES)
def test_default_device_is_this_installations_device(cls):
    model, x = fit(build(cls), cls)
    assert model.vendor_used() == ml.vendor()
    assert model.get_params()["device"] is None
    assert len(answer(model, cls, x)) == len(x)


@two_devices
@pytest.mark.parametrize("cls", CLASSES)
def test_explicit_gpu_runs_on_a_gpu_installation(cls):
    # the CPU-only refusal in words is the conformance replay (device on_cpu text)
    fitted, x = fit(build(cls, device="gpu"), cls)
    assert fitted.vendor_used() == ml.vendor()


@cpu_reachable
@pytest.mark.parametrize("cls", CLASSES)
def test_cpu_device_runs_everywhere(cls):
    model, x = fit(build(cls, device="cpu"), cls)
    assert model.vendor_used() == "cpu"
    assert len(answer(model, cls, x)) == len(x)


@pytest.mark.skipif(IDENTICAL, reason="the fast library's refusal")
@pytest.mark.parametrize("cls", CLASSES)
def test_cpu_device_refuses_fast_mode_in_words(cls):
    with pytest.raises(ValueError, match="device='cpu' runs in identical mode only"):
        fit(build(cls, device="cpu", numeric_mode="fast"), cls)


@cpu_reachable
@pytest.mark.parametrize("cls", CLASSES)
def test_clone_and_pickle_carry_the_device(cls):
    model = build(cls, device="cpu")
    replica = cls(**model.get_params())
    assert replica.get_params()["device"] == "cpu"
    fitted, x = fit(replica, cls)
    restored = pickle.loads(pickle.dumps(fitted))
    assert restored.get_params()["device"] == "cpu"
    assert restored.vendor_used() == "cpu"
    assert answer(restored, cls, x).tobytes() == answer(fitted, cls, x).tobytes()


@cpu_reachable
@pytest.mark.parametrize("cls", [ml.RandomForestClassifier, ml.RandomForestRegressor, ml.ExtraTreesClassifier,
                                 ml.ExtraTreesRegressor])
def test_saved_file_does_not_depend_on_the_device_and_a_loaded_model_carries_none(cls, tmp_path):
    a, x = fit(build(cls, numeric_mode="identical"), cls)
    b, _ = fit(build(cls, numeric_mode="identical", device="cpu"), cls)
    a.save(str(tmp_path / "a.mlf"))
    b.save(str(tmp_path / "b.mlf"))
    assert (tmp_path / "a.mlf").read_bytes() == (tmp_path / "b.mlf").read_bytes()
    loaded = cls.load(str(tmp_path / "b.mlf"))
    assert loaded.get_params()["device"] is None and loaded.vendor_used() == ml.vendor()
    assert answer(loaded, cls, x).tobytes() == answer(a, cls, x).tobytes()


@pytest.mark.parametrize("cls", CLASSES)
def test_unknown_device_is_refused_in_words_at_construction_and_set_params(cls):
    with pytest.raises(ValueError, match=REFUSAL):
        build(cls, device="tpu")
    model = build(cls)
    with pytest.raises(ValueError, match=REFUSAL):
        model.set_params(device="tpu")
    assert model.get_params()["device"] is None


@two_devices
@cpu_reachable
@pytest.mark.parametrize("cls", CLASSES)
def test_set_params_moves_the_next_fit_to_the_other_device(cls):
    model, x = fit(build(cls, numeric_mode="identical"), cls)
    on_gpu = answer(model, cls, x)
    assert model.vendor_used() != "cpu"
    model.set_params(device="cpu")
    fit(model, cls)
    assert model.vendor_used() == "cpu"
    assert answer(model, cls, x).tobytes() == on_gpu.tobytes()
    model.set_params(device=None)
    fit(model, cls)
    assert model.vendor_used() != "cpu"
    assert answer(model, cls, x).tobytes() == on_gpu.tobytes()


# ---------------------------------------------------------------- every entry twice (test_trees_repeat.py)


def _repeat_inputs():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((240, 8)).astype(np.float32)
    Xh = rng.standard_normal((40, 8)).astype(np.float32)
    yc = ((X[:, 0] + X[:, 1] > 0).astype(np.int64) + (X[:, 2] > 0.5).astype(np.int64))
    yr = (X[:, 0] * 2.0 + X[:, 3] - X[:, 4] * X[:, 5]).astype(np.float32)
    Y3 = np.ascontiguousarray(np.stack([yr, X[:, 1], X[:, 2] - yr], axis=1).astype(np.float32))

    def cats(A):
        return np.ascontiguousarray(np.column_stack([
            (A[:, 4] > 0).astype(np.float32),
            (2 * (A[:, 5] > 0).astype(np.int32) + (A[:, 6] > 0).astype(np.int32)).astype(np.float32),
            A]).astype(np.float32))

    perm = np.argsort(rng.random(X.shape[0]), kind="stable")
    return X, Xh, yc, yr, Y3, cats(X), cats(Xh), perm


def _gb(**kw):
    kw.setdefault("learning_rate", 0.03)
    kw.setdefault("random_strength", 0.0)
    kw.setdefault("bootstrap_type", "No")
    return ml.GradientBoosting(**kw)


def _calls(tmp_path):
    X, Xh, yc, yr, Y3, C, Ch, perm = _repeat_inputs()
    yb = (yc > 0).astype(np.int64)
    out = []
    for cls, y in ((ml.RandomForestClassifier, yc), (ml.ExtraTreesClassifier, yc)):
        m = cls(n_estimators=4, max_depth=6, random_state=7).fit(X, y)
        out += [m.predict(Xh), m.predict_proba(Xh)]
    for cls in (ml.RandomForestRegressor, ml.ExtraTreesRegressor):
        out += [cls(n_estimators=4, max_depth=6, random_state=7).fit(X, yr).predict(Xh)]
    iso = ml.IsolationForest(n_estimators=8, random_state=5).fit(X)
    out += [iso.score_samples(Xh), iso.predict(Xh)]
    s = _gb(n_estimators=6, max_depth=4, loss="Logloss").fit(X, yb)
    out += [s.predict(Xh), s.predict_proba(Xh)]
    out += [_gb(n_estimators=6, max_depth=4, loss="RMSE").fit(X, yr).predict(Xh)]
    out += [_gb(n_estimators=6, max_depth=4, grow_policy="Depthwise", loss="Logloss").fit(X, yb).predict(Xh)]
    out += [_gb(n_estimators=6, max_leaves=16, grow_policy="Lossguide", loss="Logloss").fit(X, yb).predict(Xh)]
    out += [_gb(n_estimators=4, max_depth=4, loss="MultiRMSE").fit(X, Y3).predict(Xh)]
    out += [ml.OrderedRMSE(n_estimators=4, max_depth=4).fit(X, yr, permutation=perm).predict(Xh)]
    out += [ml.ExperimentalTwoLevelFeatureFreq(sources=[0, 1], random_state=7).fit(C, yr).predict(Ch)]
    ctr = _gb(n_estimators=4, max_depth=4, loss="Logloss", cat_features=[0, 1]).fit(C, yb)
    out += [ctr.predict(Ch), ctr.predict_proba(Ch)]
    rf = ml.RandomForestClassifier(n_estimators=4, max_depth=6, random_state=7).fit(X, yc)
    p = str(tmp_path / "rf.npz")
    rf.save(p)
    out += [ml.host_predict(p, Xh), ml.host_predict_proba(p, Xh)]
    g = str(tmp_path / "gb.npz")
    s.save(g)
    out += [ml.host_predict(g, Xh)]
    dt = ml.DecisionTreeClassifier(max_depth=6, criterion="entropy", random_state=7).fit(X, yc)
    out += [dt.predict(Xh), dt.predict_proba(Xh)]
    out += [ml.DecisionTreeRegressor(max_depth=6, min_samples_leaf=2, random_state=7).fit(X, yr).predict(Xh)]
    out += [ml.BaggingClassifier(ml.DecisionTreeClassifier(max_depth=4), n_estimators=3, max_samples=0.8,
                                 max_features=0.75, random_state=7).fit(X, yc).predict_proba(Xh)]
    out += [ml.AdaBoostClassifier(ml.DecisionTreeClassifier(max_depth=2), n_estimators=3, learning_rate=0.8,
                                  random_state=7).fit(X, yc).predict_proba(Xh)]
    out += [ml.AdaBoostRegressor(ml.DecisionTreeRegressor(max_depth=3), n_estimators=3, loss="square",
                                 random_state=7).fit(X, yr).predict(Xh)]
    dart = ml.DARTRegressor(n_estimators=4, num_leaves=15, max_depth=5, min_child_samples=5, drop_rate=0.5,
                            skip_drop=0.0, reg_lambda=1.0, drop_seed=3, random_state=7).fit(X, yr)
    out += [dart.predict(Xh)]
    out += [ml.RandomTreesEmbedding(n_estimators=3, max_depth=3, random_state=7).fit(X).transform(Xh)]
    out += [ml.VotingRegressor([("a", ml.DecisionTreeRegressor(max_depth=3)),
                                ("b", ml.DecisionTreeRegressor(max_depth=5))]).fit(X, yr).predict(Xh)]
    out += [ml.OneVsRestClassifier(ml.DecisionTreeClassifier(max_depth=3)).fit(X, yc).predict_proba(Xh)]
    out += [ml.TreeExplainer(dart, data=X[:64]).shap_values(Xh[:8])]
    words = []
    for a in out:
        a = np.ascontiguousarray(np.asarray(a.toarray() if hasattr(a, "toarray") else a))
        words.append((str(a.dtype), a.shape, a.tobytes()))
    return words


@identical_only
def test_every_entry_point_twice_in_one_process(tmp_path):
    (tmp_path / "1").mkdir()
    (tmp_path / "2").mkdir()
    first = _calls(tmp_path / "1")
    second = _calls(tmp_path / "2")
    assert len(first) == len(second)
    for k, (a, b) in enumerate(zip(first, second)):
        assert a == b, "entry %d: a second call in the same process moved the bits" % k
