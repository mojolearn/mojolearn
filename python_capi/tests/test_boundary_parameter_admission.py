# SPDX-License-Identifier: Apache-2.0
"""Parameter and input admission of the Python objects that reach the core (lane mrun-py, 2026-12-09; AGENTS.md
part 5: buffer admission, dtype refusals and hooks never invoked are Python's). The checks-b "PYTHON-BOUNDARY ONLY"
files had no successor (checks-b RESULT REMAINDER item 1: test_ocsvm_native_transport_boundary, test_tsvd_native_boundary,
test_umap_native_constructor, test_pls_native_boundary, test_pcs_native_boundary 285 287 289,
test_spectral_native_boundary, test_spectral_no_dependencies, test_tokenizer_public_admission, test_list_input_float32,
test_prep_support_provider_boundary 416-418, test_neural_block_admission). Their rules, over each class they named:

  * a parameter object carrying Python hooks (`__class__`, `__int__`, `__index__`, `__float__`, `__bool__`, `__eq__`,
    `__hash__`, `__repr__`) is refused before any hook runs, at construction / fit / query, and for set_params;
  * an invalid 0-d NumPy text array is refused without NumPy's print callbacks;
  * a two-element object array where one value is taken is refused;
  * a 0-d NumPy array of a valid value answers as the plain value;
  * an integer SUBCLASS seed is refused before its hooks run; a Python int beyond 64 bits is admitted;
  * list rows and float64 buffers are converted once to the float32 the core computes in (one rounding): the answers
    are those of the float32 array;
  * a tokenizer refuses an input with iteration / length / buffer hooks before running them;
  * get_support of an unfitted selector is "not fitted"; a hooked `indices=` is refused uninvoked.

Every compared answer is the library's own for the plain form. PARALLEL PLAN: independent tests (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

from _boundary_models import as_bytes  # noqa: E402

_X = np.array([[((3 * i + j) % 11) / 10.0 + (2.0 if i >= 10 else 0.0) for j in range(3)] for i in range(20)],
              dtype=np.float32)
_Y = np.array([float(X0) * 2.0 - 0.5 for X0 in _X[:, 0]], dtype=np.float32)


class _Hooked:
    """Every conversion / comparison hook recorded; the boundary must run none."""

    def __init__(self, calls):
        object.__setattr__(self, "_calls", calls)

    def _hit(self, name):
        self._calls.append(name)
        raise AssertionError("Python hook %s executed" % name)

    @property
    def __class__(self):
        self._calls.append("class")
        return float

    def __int__(self):
        self._hit("int")

    def __index__(self):
        self._hit("index")

    def __float__(self):
        self._hit("float")

    def __bool__(self):
        self._hit("bool")

    def __eq__(self, other):
        self._hit("eq")

    def __hash__(self):
        self._hit("hash")

    def __repr__(self):
        self._hit("repr")

    def __str__(self):
        self._hit("str")


def _fit(name, model):
    if name in ("PLSRegression",):
        return model.fit(_X, _Y)
    return model.fit(_X)


# (class, constructor keywords, the parameters to poison, a query on the fitted model)
CLASSES = [
    ("OneClassSVM", {}, ["nu", "degree", "gamma", "coef0", "tol", "max_iter", "kernel"], "decision_function"),
    ("TruncatedSVD", {"n_components": 2}, ["n_components", "algorithm", "n_iter", "tol", "random_state"],
     "transform"),
    ("UMAP", {"n_neighbors": 5, "n_epochs": 5, "init": "random"}, ["n_neighbors", "min_dist", "spread", "metric",
                                                                   "random_state", "learning_rate"], None),
    ("PLSRegression", {"n_components": 1}, ["n_components", "max_iter", "tol", "scale"], "predict"),
    ("PolynomialCountSketch", {"n_components": 8, "random_state": 0}, ["gamma", "degree", "coef0", "n_components"],
     "transform"),
    ("SpectralEmbedding", {"n_components": 2, "n_neighbors": 5}, ["n_components", "n_neighbors", "gamma",
                                                                  "random_state"], None),
]
# Every parameter is admitted by its type whatever solver the fit takes (scikit-learn validates every parameter at fit,
# TruncatedSVD's n_iter and random_state under a solver that does not read them too): a hooked value is refused at fit
# on the default solver ('covariance_eigh'). The core owes it: src/core/schema/decomposition.json gives both a
# "read_when" algorithm='randomized', under which the core skips the value unread.
POISONED = [(name, kw, field) for name, kw, fields, _q in CLASSES for field in fields]


@pytest.mark.parametrize("name,kw,field", POISONED, ids=["%s.%s" % (p[0], p[2]) for p in POISONED])
def test_a_hooked_parameter_is_refused_before_any_hook_runs(name, kw, field):
    calls = []
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        _fit(name, getattr(ml, name)(**dict(kw, **{field: _Hooked(calls)})))
    assert calls == []


@pytest.mark.parametrize("name,kw,field", POISONED, ids=["%s.%s" % (p[0], p[2]) for p in POISONED])
def test_a_hooked_set_params_value_is_refused_and_leaves_the_params(name, kw, field):
    calls = []
    model = getattr(ml, name)(**kw)
    before = dict(model.get_params(deep=False))
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        model.set_params(**{field: _Hooked(calls)})
        _fit(name, model)
    assert calls == []
    if model.get_params(deep=False).get(field) is not before.get(field):
        # a set_params that stores the value refuses it at fit, as the constructor does; the rest is unchanged
        rest = {k: v for k, v in model.get_params(deep=False).items() if k != field}
        assert rest == {k: v for k, v in before.items() if k != field}


@pytest.mark.parametrize("name,field,text", [
    ("OneClassSVM", "kernel", "unsupported"),
    ("TruncatedSVD", "algorithm", "unsupported"),
    ("SpectralEmbedding", "eigen_solver", "unsupported"),
])
def test_an_invalid_zero_dimensional_text_is_refused_without_numpy_printing(name, field, text):
    calls = []

    def forbidden(value):
        calls.append(value)
        raise AssertionError("a NumPy formatter was called")

    kw = dict(CLASSES[[c[0] for c in CLASSES].index(name)][1])
    with np.printoptions(formatter={"all": forbidden}):
        with pytest.raises((ValueError, TypeError, NotImplementedError)):
            _fit(name, getattr(ml, name)(**dict(kw, **{field: np.array(text)})))
    assert calls == []


@pytest.mark.parametrize("field", ["nu", "degree", "coef0", "max_iter", "tol", "gamma"])
def test_a_two_element_object_array_is_refused_where_one_value_is_taken(field):
    value = np.array(["auto", "scale"], dtype=object) if field == "gamma" else np.array([1, 2], dtype=object)
    with pytest.raises((TypeError, ValueError)):
        ml.OneClassSVM(**{field: value}).fit(_X)


@pytest.mark.parametrize("name,field,plain", [
    ("OneClassSVM", "nu", 0.5), ("OneClassSVM", "gamma", 0.5), ("OneClassSVM", "gamma", "scale"),
    ("OneClassSVM", "degree", 3), ("OneClassSVM", "tol", 1e-3),
    ("TruncatedSVD", "n_components", 2), ("TruncatedSVD", "algorithm", "randomized"),
    ("PolynomialCountSketch", "gamma", 1.0), ("PolynomialCountSketch", "degree", 2),
    ("PLSRegression", "n_components", 1), ("PLSRegression", "max_iter", 500),
])
def test_a_zero_dimensional_array_answers_as_the_plain_value(name, field, plain):
    entry = CLASSES[[c[0] for c in CLASSES].index(name)]
    kw, query = entry[1], entry[3]
    want = getattr(_fit(name, getattr(ml, name)(**dict(kw, **{field: plain}))), query)(_X)
    got = getattr(_fit(name, getattr(ml, name)(**dict(kw, **{field: np.array(plain)}))), query)(_X)
    assert as_bytes(got) == as_bytes(want)


def test_an_integer_subclass_seed_is_refused_before_its_hooks():
    calls = []

    class Seed(int):
        def __int__(self):
            calls.append("int")
            return 0

        def __index__(self):
            calls.append("index")
            return 0

        def __and__(self, other):
            calls.append("and")
            return 0

    with pytest.raises(TypeError):
        ml.PolynomialCountSketch(n_components=8, random_state=Seed(3)).fit(_X)
    assert calls == []


@pytest.mark.parametrize("big", [2 ** 70 + 5, -(2 ** 70) + 5])
def test_a_python_int_seed_beyond_64_bits_is_admitted(big):
    model = ml.PolynomialCountSketch(n_components=8, random_state=big).fit(_X)
    assert model.get_params()["random_state"] == big
    a = model.transform(_X)
    b = ml.PolynomialCountSketch(n_components=8, random_state=5).fit(_X).transform(_X)
    assert as_bytes(a) == as_bytes(b)
    with pytest.raises(TypeError):
        ml.PolynomialCountSketch(n_components=8, random_state=str(big)).fit(_X)


# ---- one rounding to float32 (test_list_input_float32.py: checks-b 85-87)


def test_array_from_list_rounds_each_double_once():
    from array import array
    values = [0.1, 1.0 + 2.0 ** -24, 1e-45, 3]  # a tie, a subnormal, an int
    assert ml.Array.from_list(values, "<f4").tobytes() == array("f", values).tobytes()


@pytest.mark.parametrize("name", ["StandardScaler", "MinMaxScaler"])
def test_a_scaler_on_list_rows_or_float64_answers_as_on_the_float32_array(name):
    f32 = _X
    f64 = _X.astype(np.float64)
    rows = f64.tolist()
    want = getattr(ml, name)().fit(f32).transform(f32)
    for source in (f64, rows):
        assert as_bytes(getattr(ml, name)().fit(source).transform(source)) == as_bytes(want)
    if name == "StandardScaler":
        a, b = ml.StandardScaler().fit(f64), ml.StandardScaler().fit(f32)
        for attribute in ("mean_", "var_", "scale_"):
            assert as_bytes(getattr(a, attribute)) == as_bytes(getattr(b, attribute))


# ---- selectors' get_support (checks-b 416-418)


@pytest.mark.parametrize("make", [lambda: ml.VarianceThreshold(), lambda: ml.SelectKBest(k=2)],
                         ids=["VarianceThreshold", "SelectKBest"])
def test_get_support_of_an_unfitted_selector_is_not_fitted(make):
    with pytest.raises(Exception, match="not fitted"):
        make().get_support()


def test_get_support_refuses_a_hooked_indices_flag():
    calls = []
    labels = np.array([i % 2 for i in range(20)], dtype=np.int64)
    model = ml.SelectKBest(k=2).fit(_X, labels)
    with pytest.raises(TypeError):
        model.get_support(indices=_Hooked(calls))
    assert calls == []
    support = model.get_support()
    assert np.asarray(support).dtype == np.bool_ and np.asarray(support).shape == (3,)
    assert sorted(np.asarray(model.get_support(indices=True)).tolist()) == [
        i for i, flag in enumerate(np.asarray(support).tolist()) if flag]


# ---- the tokenizer's inputs (checks-b 787, 789)


def _tokenizer(tmp_path):
    path = tmp_path / "ranks.tsv"
    path.write_text("".join("%d\t%02x\n" % (i, i) for i in range(256)) + "256\t7468\n", encoding="utf-8")
    return ml.BpeTokenizer.from_ranks_file(str(path))


def test_the_tokenizer_refuses_an_input_with_protocol_hooks_before_running_them(tmp_path):
    tok = _tokenizer(tmp_path)
    calls = []

    class Text:
        def __iter__(self):
            calls.append("iter")
            return iter(["the"])

        def __len__(self):
            calls.append("len")
            return 1

        def __buffer__(self, flags):
            calls.append("buffer")
            return memoryview(b"the")

        def __str__(self):
            calls.append("str")
            return "the"

    for call in (lambda: tok.encode(Text()), lambda: tok.encode_batch(Text()), lambda: tok.decode(Text())):
        with pytest.raises(TypeError):
            call()
    assert calls == []


def test_the_tokenizer_never_reads_a_subclass_hook(tmp_path):
    tok = _tokenizer(tmp_path)
    calls = []

    class Id(int):
        def __index__(self):
            calls.append("index")
            return 0

        def __int__(self):
            calls.append("int")
            return 0

    class Ids(list):
        def __iter__(self):
            calls.append("iter")
            return super().__iter__()

    with pytest.raises(TypeError):
        tok.decode([Id(116)])
    with pytest.raises(TypeError):
        tok.decode(Ids([116, 104]))
    assert calls == []
    assert tok.decode(tok.encode("the")) == "the"
