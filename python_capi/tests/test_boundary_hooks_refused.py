# SPDX-License-Identifier: Apache-2.0
"""Python objects the adapter refuses WITHOUT running any of their Python (lane mrun-py, 2026-12-09; AGENTS.md part 5
"Python tests are for the Python adapter": hooks never invoked). A callable, an iterator, an object with protocol
hooks (`__array__`, `__iter__`, `__bool__`, `__float__`, `__int__`, `__eq__`, `__hash__`, `__repr__`, `__class__`,
`__fspath__`), a foreign estimator or splitter, a NumPy formatter: each given where the core takes a value is refused
(TypeError, or the refusal of the stage that comes first) and the hook's call list stays empty.

Successors of the old package's *_native_boundary.py / *_no_callbacks.py rows (checks-a 2, 5, 10, 11, 34, 37, 38, 42-43,
63, 67, 131, 145, 204, 206, 207, 212, 230, 236, 246, 247, 269, 272-274, 276, 278, 280-282; checks-fn 247, 258, 353,
684; checks-c 814, 818, 820, 990), as lane parity-tests ported them against this adapter (archive/python-tests-disaster-
20261209 test_parity_*.py). Refusal WORDS that every language has are the core's and are checked natively; a word is
matched here only where the old test named the class of the refusal by it.

PARALLEL PLAN: every test is independent and makes its own estimator (`pytest -n <cores>`)."""
from pathlib import PurePosixPath

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import core_text  # noqa: E402


def _poison(calls):
    """A callable that records its call (and fails if it is ever run)."""
    def fail(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Python callback executed")
    return fail


class _Protocol:
    """Every scalar / container hook recorded; any call is a failure of the boundary."""

    def __init__(self, calls):
        object.__setattr__(self, "_calls", calls)

    @property
    def __class__(self):
        self._calls.append("class")
        return int

    def __int__(self):
        self._calls.append("int")
        return 2

    def __index__(self):
        self._calls.append("index")
        return 2

    def __float__(self):
        self._calls.append("float")
        return 0.5

    def __bool__(self):
        self._calls.append("bool")
        return True

    def __eq__(self, other):
        self._calls.append("eq")
        return False

    def __hash__(self):
        self._calls.append("hash")
        return 0

    def __str__(self):
        self._calls.append("str")
        return "euclidean"

    def __repr__(self):
        self._calls.append("repr")
        return "native"

    def __iter__(self):
        self._calls.append("iter")
        raise AssertionError("Python iteration hook executed")

    def __array__(self, *args, **kwargs):
        self._calls.append("array")
        raise AssertionError("Python input protocol executed")


# ---- module functions (astro, image: checks-a 2, 131)

_Q = np.array([0.0, 0.0, 0.0, 1.0], np.float32)
_R0 = [7.0e6, 0, 0]
_V0 = [0, 7546.0, 0]
_T = [0.0, 1.0]


def test_astro_refuses_a_callable_as_an_array_and_as_a_method():
    with pytest.raises(TypeError):
        ml.astro.quaternion_multiply(lambda: _Q, _Q)
    with pytest.raises(TypeError):
        ml.astro.propagate_orbits(_R0, _V0, _T, method=len)


def test_image_zoom_refuses_a_callable_zoom():
    with pytest.raises(TypeError):
        ml.image.zoom(np.zeros((4, 4)), lambda: 2)


# ---- clustering (checks-a 37, 38, 63, 67, 206, 207, 212, 42-43)


@pytest.mark.parametrize("name", ["MiniBatchKMeans", "KMeans"])
def test_a_callback_initializer_is_refused_without_calling_it(name):
    calls = []
    # (w2-python: the core's words, which the adapter no longer writes: KMeans' C path "init is a name or an int code,
    # got <function ...>", MiniBatchKMeans' member schema "init takes str or array ..."; was this adapter's own
    # "explicit initial centers". What the test is for stays: the callable is never called)
    with pytest.raises(TypeError, match="init (is a name or an int code|takes str or array)"):
        getattr(ml, name)(n_clusters=2, init=_poison(calls), numeric_mode="identical").fit(
            np.ones((4, 2), dtype=np.float32))
    assert calls == []


@pytest.mark.parametrize("field,base,hook", [("damping", float, "__float__"), ("max_iter", int, "__int__"),
                                             ("random_state", int, "__lt__")])
def test_affinity_parameter_subclasses_with_hooks_are_refused_without_running_them(field, base, hook):
    calls = []
    hostile = type("Hostile", (base,), {hook: _poison(calls)})
    with pytest.raises(TypeError):
        ml.AffinityPropagation(numeric_mode="identical", **{field: hostile(1)}).fit(np.ones((4, 2), dtype=np.float32))
    assert calls == []


def _agglo_x():
    return np.array([[0, 0], [0.1, 0], [0, 0.1], [0.1, 0.1], [4, 4], [4.1, 4], [4, 4.1], [4.1, 4.1]],
                    dtype=np.float32)


def _agglo(**options):
    settings = dict(n_clusters=2, linkage="single", metric="euclidean", prediction_data=True)
    settings.update(options)
    return ml.AgglomerativeClustering(**settings)


@pytest.mark.parametrize("field", ["n_clusters", "linkage", "metric", "c", "compute_full_tree",
                                   "distance_threshold", "compute_distances", "prediction_data"])
def test_agglo_protocol_objects_are_refused_without_hooks(field):
    calls = []
    model = _agglo()
    with pytest.raises(TypeError):
        setattr(model, field, _Protocol(calls))
        model.fit(_agglo_x())
    assert calls == []


def test_agglo_connectivity_callable_is_refused_without_call():
    calls = []
    with pytest.raises(TypeError) as info:
        _agglo(connectivity=_poison(calls)).fit(_agglo_x())
    assert "connectivity" in core_text(info.value)
    assert calls == []


@pytest.mark.parametrize("value", [np.array(7), np.array([7])])
def test_agglo_c_refusal_does_not_call_numpy_formatters(value):
    calls = []
    with np.printoptions(formatter={"all": _poison(calls)}):
        # (w2-python: a one-element array for the int `c` is the core's TypeError "c takes int, not ... got (7.0,)"; a
        # 0-d one its NotImplementedError "c=... refused": both the core's words; no formatter runs for either)
        with pytest.raises((NotImplementedError, TypeError), match="c=.*refused|c takes int"):
            _agglo(c=value).fit(_agglo_x())
    assert calls == []


def _dbscan_x():
    return np.array([[0, 0], [0.1, 0], [2, 2], [2.1, 2], [10, 10]], dtype=np.float32)


def _dbscan(**options):
    settings = dict(eps=0.25, min_samples=2, algorithm="brute", prediction_data=True)
    settings.update(options)
    return ml.DBSCAN(**settings)


@pytest.mark.parametrize("field", ["eps", "min_samples", "metric", "algorithm", "max_mbytes_per_batch",
                                   "max_iterations", "prediction_data"])
def test_dbscan_rebound_parameter_protocols_are_refused_without_hooks(field):
    model = _dbscan().fit(_dbscan_x())
    calls = []
    with pytest.raises(TypeError):
        setattr(model, field, _Protocol(calls))
        model.fit(_dbscan_x())
    assert calls == []


def test_dbscan_an_array_metric_is_refused_without_numpy_formatters():
    calls = []
    with np.printoptions(formatter={"all": _poison(calls)}):
        with pytest.raises(ValueError, match="metric=.*refused"):
            _dbscan(metric=np.array(1.0)).fit(_dbscan_x())
    assert calls == []


def _kmeans_data():
    return np.array([[-1, 0], [0, 0], [1, 0], [9, 0], [10, 0], [11, 0]], dtype=np.float32)


def _kmeans(**over):
    kw = dict(n_clusters=2, init="array", init_centroids=np.array([[0, 0], [10, 0]], dtype=np.float32), n_init=1,
              max_iter=10, random_state=7, numeric_mode="identical")
    kw.update(over)
    return ml.KMeans(**kw)


def _hooked_scalar(kind, calls):
    def forbidden(self, *args, **kwargs):
        calls.append(kind)
        raise AssertionError("Python scalar hook executed")

    hooks = dict.fromkeys(("__int__", "__index__", "__float__", "__gt__", "__eq__", "__hash__", "__repr__"),
                          forbidden)
    hooks["__class__"] = property(forbidden)
    if kind == "metaclass":
        meta = type("HookedMeta", (type,), {"__name__": property(forbidden)})
        return meta("HookedObject", (), hooks)()
    if kind == "object_array":
        value = np.empty((), dtype=object)
        value[()] = type("HookedObject", (), hooks)()
        return value
    base, value = {"object": (object, None), "int": (int, 2), "float": (float, 0.01), "str": (str, "array"),
                   "np_str": (np.str_, "array")}[kind]
    cls = type("HookedScalar", (base,), hooks)
    return cls() if base is object else cls(value)


@pytest.mark.parametrize("field,kind", [
    ("n_clusters", "object"), ("n_clusters", "int"),
    ("metric", "object"), ("metric", "str"), ("metric", "np_str"), ("metric", "int"),
    ("init", "str"), ("init", "np_str"), ("init", "int"), ("init", "object"),
    ("oversampling_factor", "object"), ("oversampling_factor", "int"),
    ("oversampling_factor", "float"), ("oversampling_factor", "metaclass"),
    ("tol", "object"), ("tol", "float"), ("tol", "object_array"),
    ("random_state", "object"), ("random_state", "int"), ("random_state", "object_array"),
    ("max_iter", "object"), ("n_init", "object"),
])
def test_kmeans_a_hooked_parameter_is_refused_before_python_hooks(field, kind):
    calls = []
    with pytest.raises((TypeError, ValueError)):
        _kmeans(**{field: _hooked_scalar(kind, calls)}).fit(_kmeans_data())
    assert calls == []


def test_kmeans_callable_init_is_refused_without_calling_it():
    calls = []
    # (w2-python: the core's words; was this adapter's own "Python init callbacks are not accepted")
    with pytest.raises(TypeError, match="init is a name or an int code"):
        _kmeans(init=_poison(calls)).fit(_kmeans_data())
    assert calls == []


@pytest.mark.parametrize("stage,late_field,message", [
    ("init", "metric", "init must be one of"),
    ("metric", "oversampling_factor", "metric must be one of"),
    ("factor", "tol", "oversampling_factor must be a float"),
    # (w2-python: the core's order and words. X's rank refusal is the core's "Expected a 2D array"; an object the core
    # cannot read is refused at its parameter's stage, before any check of the fit's data (src/core/member_schema.mojo
    # `_kind_phase`, core-owed-a: "tol takes no <HookedScalar object> ..."), so a hooked tol now precedes the data
    # stages' refusals; was this adapter's own order. The hooks are never run either way)
    ("X", "n_clusters", "2-?D"),
    ("clusters", "tol", "tol takes no"),
    ("centers", "tol", "tol takes no"),
    ("weights", "tol", "tol takes no"),
    ("tol", "random_state", "could not convert string to float"),
    ("tol", "max_iter", "could not convert string to float"),
])
def test_kmeans_an_earlier_refusal_precedes_a_later_hooked_parameter(stage, late_field, message):
    calls = []
    over = {}
    source, weights = _kmeans_data(), None
    if stage in ("init", "metric"):
        over[stage] = "unknown"
    elif stage == "factor":
        over["oversampling_factor"] = "invalid"
    elif stage == "X":
        source = source[:, 0]
    elif stage == "clusters":
        over["n_clusters"] = 7
    elif stage == "centers":
        over["init_centroids"] = np.zeros((1, 2), dtype=np.float32)
    elif stage == "weights":
        weights = np.ones(5, dtype=np.float32)
    elif stage == "tol":
        over["tol"] = "invalid"
    over[late_field] = _hooked_scalar("object", calls)
    with pytest.raises((TypeError, ValueError), match=message):
        _kmeans(**over).fit(source, sample_weight=weights)
    assert calls == []


def test_kpca_callable_kernel_is_refused_without_calling_it():
    calls = []

    class Kernel:
        def __call__(self, *args):
            calls.append("call")
            raise AssertionError("Python kernel called")

    data = np.array([[1, 2, 1], [3, 1, 2], [1, 1, 4], [2, 3, 1], [1, 2, 2], [4, 1, 1]], dtype=np.float32)
    with pytest.raises((NotImplementedError, TypeError), match="callable|native kernel|kernel"):
        ml.KernelPCA(n_components=2, kernel=Kernel(), numeric_mode="identical").fit(data)
    assert calls == []


def test_affinity_preference_custom_iterable_is_refused_without_calling_it():
    called = []

    class Custom:
        def __iter__(self):
            called.append("iter")
            return iter([0, 1, 2])

        def __len__(self):
            called.append("len")
            return 3

    similarities = np.asarray([[0.0, -4.0, -36.0], [-4.0, 0.0, -16.0], [-36.0, -16.0, 0.0]], dtype=np.float32)
    with pytest.raises(TypeError):
        ml.AffinityPropagation(affinity="precomputed", preference=Custom(), damping=0.5, max_iter=1,
                               convergence_iter=1, random_state=13, numeric_mode="identical").fit(similarities)
    assert called == []


# ---- class weights (checks-a 34)


@pytest.mark.parametrize("family", ["rf", "et"])
def test_a_path_class_weight_key_is_refused_without_running_its_equality(family, monkeypatch):
    # a hash collision with an integer label, so that a membership test would run the key's __eq__
    key = PurePosixPath("class-weight-key")
    original_hash, original_equal = PurePosixPath.__hash__, PurePosixPath.__eq__
    calls = []

    def path_hash(self):
        return hash(1) if self is key else original_hash(self)

    def path_equal(self, other):
        if self is key:
            calls.append("eq")
            raise AssertionError("path equality executed")
        return original_equal(self, other)

    monkeypatch.setattr(PurePosixPath, "__hash__", path_hash)
    weight = {key: 0.5}
    monkeypatch.setattr(PurePosixPath, "__eq__", path_equal)
    x = np.array([[-2, 1], [-1, 2], [0, 0], [1, 0], [2, 1], [3, 0], [4, 2], [5, 1]], dtype="f4")
    y = np.array([1, 1, 7, 7, 7, 7, 7, 7], dtype="i8")
    cls = ml.RandomForestClassifier if family == "rf" else ml.ExtraTreesClassifier
    with pytest.raises(TypeError):
        cls(class_weight=weight, n_estimators=3, max_depth=2, bootstrap=False, random_state=7).fit(x, y)
    assert calls == []


# ---- user models, programs and batch sources (checks-a 5, 10, 11)


def _user_run(model):
    mcmc = ml.bayes.MCMC(ml.bayes.NUTS(model), num_warmup=20, num_samples=10, num_chains=2)
    mcmc.run(3)
    return mcmc


def test_a_python_callable_user_model_is_refused():
    calls = []
    # (w2-python: the core's words "... is a callable; the core reads no callable (... never called inside an
    # operation)"; was "never run")
    with pytest.raises(TypeError, match="the core reads no callable"):
        _user_run(ml.bayes.UserModel(_poison(calls)))
    assert calls == []


def test_a_foreign_program_object_is_refused():
    class FakeProgram:
        input_shapes = ((2,),)

        def save(self, path):
            raise AssertionError("never called")

    with pytest.raises(TypeError):
        _user_run(ml.bayes.UserModel(FakeProgram()))


def test_program_fit_refuses_a_python_iterable_and_an_unopened_batch_source():
    ops, F = ml.ops, 2
    with ops.Session() as s:
        w = s.tensor(np.full((F, 1), 0.25, np.float32))
        xs = s.tensor(np.zeros((2, 4, F), np.float32))
        xl = s.tensor(np.zeros((2, 1), np.float32))
        loss = s.add(s.sum(s.matmul(s.reshape(xs, (-1, F)), w)), s.sum(xl))
        prog = s.capture(inputs=[xs, xl], outputs=[loss])
        opt = s.optimizer("sgd", lr=0.1)
        batches = iter([(np.zeros((2, 4, F), np.float32), np.ones((2, 1), np.float32))])
        # (w2-python: a Python iterator is an object the core cannot read, refused at the parameter in the core's
        # words "Program: source takes no <list_iterator object> ..."; was this adapter's own BatchSource text)
        with pytest.raises(TypeError, match="source takes no"):
            prog.fit(source=batches, optimizer=opt, parameters=[w], loss="output")

        class Loader(ops.BatchSource):
            pass

        loader = Loader.__new__(Loader)
        with pytest.raises(TypeError, match="mojolearn.ops.BatchSource"):
            prog.fit(source=loader, optimizer=opt, parameters=[w], loss="output")


# ---- composition, selection, imputation, searches (checks-a 236, 246, 247, 272-274, 276, 278, 280-282)


def _classes(n=150, d=6, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = (rng.standard_normal((n, d)) + y[:, None] * np.linspace(0, 1.2, d)).astype(np.float32)
    return X, y


class _ForeignEstimator:
    """Not a Mojolearn estimator: every method records its call."""

    def __init__(self):
        self.calls = []

    def get_params(self, deep=True):
        self.calls.append("get_params")
        return {}

    def set_params(self, **params):
        self.calls.append("set_params")
        return self

    def fit(self, X, y=None):
        self.calls.append("fit")
        return self

    def predict(self, X):
        self.calls.append("predict")
        return np.zeros(len(X))


class LinearDiscriminantAnalysis(_ForeignEstimator):
    """A foreign estimator that shares a Mojolearn class's name."""


def test_rfe_refuses_a_foreign_estimator_without_calling_it():
    X, y = _classes(n=300, d=8)
    foreign = LinearDiscriminantAnalysis()
    with pytest.raises(TypeError, match="LinearDiscriminantAnalysis"):
        ml.RFE(foreign).fit(X, y)
    assert foreign.calls == []


def test_rfe_refuses_a_callable_importance_getter_without_calling_it():
    X, y = _classes(n=300, d=8)
    calls = []
    with pytest.raises(TypeError, match="callable"):
        ml.RFE(ml.LinearDiscriminantAnalysis(), importance_getter=_poison(calls)).fit(X, y)
    assert calls == []


def test_select_kbest_refuses_a_user_score_function_without_calling_it():
    X, y = _classes(n=150, d=6)
    calls = []
    with pytest.raises(TypeError, match="a user callable is not supported"):
        ml.SelectKBest(_poison(calls), k=2).fit(X, y)
    assert calls == []


def test_iterative_imputer_refuses_a_foreign_estimator_without_calling_it():
    plain = _ForeignEstimator()
    X = np.arange(40, dtype=np.float32).reshape(8, 5)
    X[1, 2] = np.nan
    with pytest.raises(TypeError, match="_ForeignEstimator"):
        ml.IterativeImputer(estimator=plain).fit(X)
    assert plain.calls == []


def test_target_encoder_refuses_a_foreign_splitter_without_calling_it():
    rng = np.random.default_rng(3)
    Xb = rng.integers(0, 6, (300, 7)).astype(np.float32)
    yr = (rng.random(300) * 2).astype(np.float32)
    pairs = list(ml.KFold(4).split(Xb, yr))
    calls = []

    class Splits:
        def split(self, X, y=None):
            calls.append(1)
            yield from pairs

    Splits.__module__ = "user_splitters"
    with pytest.raises(TypeError, match="Splits"):
        ml.TargetEncoder(cv=Splits()).fit_transform(Xb, yr)
    assert calls == []


def test_a_meta_estimator_refuses_a_member_posing_as_mojolearn_without_calling_it():
    calls = []

    class Fake:
        __module__ = "mojolearn"

        def get_params(self, **kwargs):
            calls.append("params")
            return {}

        def fit(self, *args, **kwargs):
            calls.append("fit")
            return self

        def predict(self, *args):
            calls.append("predict")
            return []

        def __repr__(self):
            calls.append("repr")
            return "Fake"

    X, labels = _classes(n=24, d=3)
    with pytest.raises(TypeError):
        ml.VotingRegressor([("fake", Fake())]).fit(X, labels.astype(np.float32))
    assert calls == []


def test_a_search_over_a_foreign_base_is_refused_without_calling_it():
    X, y = _classes(n=60, d=3)
    foreign = _ForeignEstimator()
    with pytest.raises(TypeError):
        ml.GridSearchCV(foreign, {"alpha": [0.5, 1.0]}, cv=3, scoring="r2").fit(X, y.astype(np.float32))
    assert foreign.calls == []


def test_a_callable_lr_schedule_is_refused_without_calling_it():
    calls = []
    x = np.arange(48, dtype=np.float32).reshape(8, 3, 2) / 48
    y = np.arange(8, dtype=np.float32) / 8
    est = ml.RNNRegressor(hidden_size=4, max_epochs=1, batch_size=4, random_state=7)
    est.lr_schedule = _poison(calls)
    # (w2-python: the core's words "lr_schedule=<function ...> is a callable; the core reads no callable"; was
    # "built-in native schedule")
    with pytest.raises(TypeError, match="lr_schedule=.* is a callable"):
        est.fit(x, y)
    assert calls == []


@pytest.mark.parametrize("argument", ["devices", "X", "sample_weight"])
def test_parallel_fit_kmeans_refuses_protocol_objects_without_executing_them(argument):
    estimator = ml.KMeans(n_clusters=2, numeric_mode="identical")
    x = np.zeros((4, 2), dtype=np.float32)
    kwargs = {"devices": (0,), "sample_weight": None}
    calls = []
    poison = _Protocol(calls)
    if argument == "X":
        x = poison
    else:
        kwargs[argument] = poison
    # (w2-python: on a CPU column the core refuses fit_kmeans first, NotImplementedError "has no kernel on this
    # library's column": the core's words. What the test is for stays: no hook of the object runs, on any column)
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        ml.parallel_classical.fit_kmeans(estimator, x, **kwargs)
    assert calls == []


@pytest.mark.parametrize("owner", ["rfe", "imputer"])
def test_composition_refuses_an_array_protocol_input_without_calling_it(owner):
    calls = []

    class Input:
        def __array__(self, *args, **kwargs):
            calls.append("array")
            return np.ones((4, 3), np.float32)

    model = ml.RFE(ml.Ridge()) if owner == "rfe" else ml.IterativeImputer(max_iter=1)
    with pytest.raises(TypeError):
        model.fit(Input(), np.arange(4, dtype=np.float32))
    assert calls == []


def test_get_support_refuses_an_object_flag_without_its_truth_hook():
    calls = []

    class Flag:
        def __bool__(self):
            calls.append("bool")
            return True

    x = np.arange(32, dtype=np.float32).reshape(8, 4) / 32
    model = ml.RFE(ml.Ridge(alpha=1), n_features_to_select=2).fit(x, x[:, 0])
    flag = np.empty(1, dtype=object)
    flag[0] = Flag()
    with pytest.raises(TypeError):
        model.get_support(indices=flag)
    assert calls == []


@pytest.mark.parametrize("name", ["Isomap", "LocallyLinearEmbedding"])
def test_transform_before_fit_is_not_fitted_before_the_input_protocol(name):
    calls = []

    class Input:
        def __array__(self, *args, **kwargs):
            calls.append("array")
            raise AssertionError("input protocol ran")

    with pytest.raises(ml.NotFittedError):
        getattr(ml, name)().transform(Input())
    assert calls == []


@pytest.mark.parametrize("field", ["path", "dimensions", "shape_pairs"])
def test_import_model_admission_does_not_execute_protocols(tmp_path, field):
    calls = []

    class Poison:
        def __fspath__(self):
            calls.append("path")
            raise AssertionError("path callback executed")

        def __iter__(self):
            calls.append("iter")
            raise AssertionError("iteration callback executed")

        def __int__(self):
            calls.append("int")
            raise AssertionError("scalar callback executed")

    source, shapes = str(tmp_path / "unused.onnx"), None
    if field == "path":
        source = Poison()
    elif field == "dimensions":
        shapes = {"x": (Poison(),)}
    else:
        shapes = [Poison()]
    with pytest.raises((TypeError, ValueError)):
        ml.import_model(source, shapes=shapes, numeric_mode=None)
    assert calls == []
