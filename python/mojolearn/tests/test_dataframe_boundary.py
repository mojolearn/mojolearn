# SPDX-License-Identifier: Apache-2.0
"""DataFrame boundary: pyarrow and Polars tables and columns admitted where a
pandas frame is (bindings/arrow_table_unpack.mojo), and table output on
request, `set_output(transform=...)` (bindings/frame_output_pack.mojo).

Every reference is the SAME estimator called on the equivalent NumPy array:
an Arrow input must reach the kernels as the same words, and a table output
holds the array output's words, so the results are compared byte for byte.
No reference is computed with NumPy math.
"""
import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest

import mojolearn as ml


def _x(rows=40, cols=4, seed=7):
    return np.random.default_rng(seed).normal(size=(rows, cols)).astype(np.float32)


def _y(rows=40, seed=8):
    return np.random.default_rng(seed).normal(size=rows).astype(np.float32)


def _bits(value):
    return np.ascontiguousarray(np.asarray(value)).tobytes()


def _names(cols):
    return [f"f{j}" for j in range(cols)]


def _cols(x):
    """The columns of `x`, each contiguous (row j of the result is column j)."""
    return np.ascontiguousarray(x.T)


def _table(kind, x):
    """`x` as a table of `kind`, column j named f<j>."""
    names = _names(x.shape[1])
    cols = _cols(x)
    if kind == "pa_table":
        pa = pytest.importorskip("pyarrow")
        return pa.table({n: cols[j] for j, n in enumerate(names)})
    if kind == "pa_batch":
        pa = pytest.importorskip("pyarrow")
        return pa.record_batch([pa.array(cols[j]) for j in range(x.shape[1])], names=names)
    if kind == "pl_frame":
        pl = pytest.importorskip("polars")
        return pl.DataFrame({n: cols[j] for j, n in enumerate(names)})
    if kind == "pd_frame":
        pd = pytest.importorskip("pandas")
        return pd.DataFrame(x, columns=names)
    raise AssertionError(kind)


def _column(kind, y):
    if kind == "pa_chunked":
        pa = pytest.importorskip("pyarrow")
        return pa.chunked_array([y[:15], y[15:]])
    if kind == "pa_array":
        pa = pytest.importorskip("pyarrow")
        return pa.array(y)
    if kind == "pl_series":
        pl = pytest.importorskip("polars")
        return pl.Series("y", y)
    raise AssertionError(kind)


TABLES = ["pa_table", "pa_batch", "pl_frame"]
COLUMNS = ["pa_chunked", "pa_array", "pl_series"]


# ------------------------------------------------------------------ input


@pytest.mark.parametrize("kind", TABLES)
def test_a_table_x_reaches_the_kernels_as_its_array(kind):
    x, y = _x(), _y()
    frame = _table(kind, x)
    assert _bits(ml.StandardScaler().fit_transform(frame)) == _bits(ml.StandardScaler().fit_transform(x))
    model = ml.Ridge().fit(frame, y)
    reference = ml.Ridge().fit(x, y)
    assert _bits(model.coef_) == _bits(reference.coef_)
    assert _bits(model.predict(frame)) == _bits(reference.predict(x))
    assert model.n_features_in_ == x.shape[1]


@pytest.mark.parametrize("kind", COLUMNS)
def test_a_column_target_and_weight_read_as_their_arrays(kind):
    x, y = _x(), _y()
    w = np.random.default_rng(9).uniform(0.5, 2.0, size=x.shape[0]).astype(np.float32)
    model = ml.Ridge().fit(x, _column(kind, y), sample_weight=_column(kind, w))
    reference = ml.Ridge().fit(x, y, sample_weight=w)
    assert _bits(model.coef_) == _bits(reference.coef_)


@pytest.mark.parametrize("kind", ["pa_chunked", "pl_series"])
def test_a_column_of_class_labels_fits_a_classifier(kind):
    x = _x()
    labels = (np.arange(x.shape[0]) % 3).astype(np.int64)
    if kind == "pa_chunked":
        pa = pytest.importorskip("pyarrow")
        y = pa.chunked_array([labels[:15], labels[15:]])
    else:
        pl = pytest.importorskip("polars")
        y = pl.Series("y", labels)
    model = ml.LogisticRegression().fit(x, y)
    reference = ml.LogisticRegression().fit(x, labels)
    assert list(model.classes_) == list(reference.classes_)
    assert _bits(model.predict_proba(x)) == _bits(reference.predict_proba(x))


def test_chunks_batches_and_slices_keep_their_rows():
    pa = pytest.importorskip("pyarrow")
    x = _x(rows=50)
    names = _names(x.shape[1])
    cols = _cols(x)
    chunked = pa.Table.from_arrays([pa.chunked_array([cols[j, :7], cols[j, 7:31], cols[j, 31:]])
                                    for j in range(x.shape[1])], names=names)
    batches = pa.Table.from_batches([pa.record_batch([pa.array(cols[j, a:b]) for j in range(x.shape[1])], names=names)
                                     for a, b in ((0, 20), (20, 21), (21, 50))])
    reference = _bits(ml.StandardScaler().fit_transform(x))
    assert _bits(ml.StandardScaler().fit_transform(chunked)) == reference
    assert _bits(ml.StandardScaler().fit_transform(batches)) == reference
    # A slice is an offset into the same buffers, in each column and batch.
    assert _bits(ml.StandardScaler().fit_transform(chunked.slice(5, 30))) == _bits(
        ml.StandardScaler().fit_transform(x[5:35]))


@pytest.mark.parametrize("kind", ["pa_table", "pl_frame"])
def test_column_dtypes_are_promoted_as_an_array_of_them_is(kind):
    rng = np.random.default_rng(3)
    columns = {
        "i32": rng.integers(-50, 50, size=30).astype(np.int32),
        "f64": rng.normal(size=30),
        "b": rng.integers(0, 2, size=30).astype(bool),
        "u8": rng.integers(0, 200, size=30).astype(np.uint8),
    }
    if kind == "pa_table":
        pa = pytest.importorskip("pyarrow")
        frame = pa.table(columns)
    else:
        pl = pytest.importorskip("polars")
        frame = pl.DataFrame(columns)
    # NumPy assembles the same columns into one float64 matrix (data layout only).
    x = np.column_stack(list(columns.values()))
    assert x.dtype == np.float64
    assert _bits(ml.StandardScaler().fit_transform(frame)) == _bits(ml.StandardScaler().fit_transform(x))


def test_column_order_is_the_tables_order():
    pa = pytest.importorskip("pyarrow")
    x = _x()
    cols = _cols(x)
    frame = pa.table({"c": cols[2], "a": cols[0], "b": cols[1]})
    assert _bits(ml.StandardScaler().fit_transform(frame)) == _bits(
        ml.StandardScaler().fit_transform(np.ascontiguousarray(x[:, [2, 0, 1]])))


@pytest.mark.parametrize("kind", ["pa_table", "pl_frame"])
def test_a_float_null_is_a_nan(kind):
    x, y = _x(), _y()
    x[3, 1] = np.nan
    names = _names(x.shape[1])
    cols = _cols(x)
    if kind == "pa_table":
        pa = pytest.importorskip("pyarrow")
        arrays = [pa.array(cols[j], mask=np.isnan(cols[j])) for j in range(x.shape[1])]
        frame = pa.Table.from_arrays(arrays, names=names)
        assert frame.column(1).null_count == 1
    else:
        pl = pytest.importorskip("polars")
        frame = pl.DataFrame({n: cols[j] for j, n in enumerate(names)}).with_columns(
            pl.col("f1").fill_nan(None))
        assert frame["f1"].null_count() == 1
    # A NaN-refusing estimator refuses the null exactly as it refuses the NaN.
    with pytest.raises(Exception) as from_array:
        ml.Ridge().fit(x, y)
    with pytest.raises(type(from_array.value)) as from_table:
        ml.Ridge().fit(frame, y)
    assert str(from_table.value) == str(from_array.value)
    # A NaN-accepting estimator reads the null as the NaN.
    assert _bits(ml.SimpleImputer().fit_transform(frame)) == _bits(ml.SimpleImputer().fit_transform(x))


def test_an_integer_or_boolean_null_is_refused():
    pa = pytest.importorskip("pyarrow")
    frame = pa.table({"a": pa.array([1, None, 3, 4], type=pa.int64()), "b": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(TypeError, match="missing value in Arrow integer or boolean storage"):
        ml.StandardScaler().fit(frame)
    flags = pa.table({"a": pa.array([True, None, False, True]), "b": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(TypeError, match="missing value in Arrow integer or boolean storage"):
        ml.StandardScaler().fit(flags)


def test_categorical_text_and_lazy_inputs_are_refused_by_name():
    pa = pytest.importorskip("pyarrow")
    numbers = [1.0, 2.0, 3.0, 4.0]
    with pytest.raises(TypeError, match="dictionary"):
        ml.StandardScaler().fit(pa.table({"a": pa.array(["x", "y", "x", "z"]).dictionary_encode(), "b": numbers}))
    with pytest.raises(TypeError, match="Arrow format"):
        ml.StandardScaler().fit(pa.table({"a": ["x", "y", "x", "z"], "b": numbers}))
    pl = pytest.importorskip("polars")
    with pytest.raises(TypeError, match="dictionary"):
        ml.StandardScaler().fit(pl.DataFrame({"a": pl.Series(["x", "y", "x", "z"], dtype=pl.Categorical),
                                              "b": numbers}))
    with pytest.raises(TypeError, match="LazyFrame"):
        ml.StandardScaler().fit(pl.DataFrame({"a": numbers, "b": numbers}).lazy())


def test_the_callers_table_is_copied_and_left_unchanged():
    # Arrow is columnar: a row-major matrix is always ONE copy (no zero-copy is
    # claimed); the caller's buffers are read, never written.
    pa = pytest.importorskip("pyarrow")
    x = _x()
    frame = _table("pa_table", x)
    before = frame.to_pydict()
    out = ml.StandardScaler(copy=False).fit_transform(frame)
    assert frame.to_pydict() == before
    assert all(out.ctypes.data != c.chunk(0).buffers()[1].address for c in frame.columns)


def test_pandas_arrow_backed_numeric_columns():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    x = _x()
    cols = _cols(x)
    frame = pd.DataFrame({n: pd.array(cols[j], dtype="float32[pyarrow]") for j, n in enumerate(_names(x.shape[1]))})
    assert _bits(ml.StandardScaler().fit_transform(frame)) == _bits(ml.StandardScaler().fit_transform(x))


def test_numpy_and_pandas_inputs_are_unchanged():
    # The new containers are tested only where the old admission refused: an
    # ndarray, a list and a pandas frame take their old paths.
    x = _x()
    assert _bits(ml.StandardScaler().fit_transform(x.tolist())) == _bits(ml.StandardScaler().fit_transform(x))
    pd = pytest.importorskip("pandas")
    assert _bits(ml.StandardScaler().fit_transform(pd.DataFrame(x))) == _bits(ml.StandardScaler().fit_transform(x))
    with pytest.raises(TypeError):
        ml.StandardScaler().fit(object())


# ----------------------------------------------------------------- output


#: The transformers with `get_feature_names_out`, so with `set_output`; each
#: maker returns an unfitted instance with fixed settings.
NAMED = {
    "KNNImputer": lambda: ml.KNNImputer(n_neighbors=3),
    "KernelPCA": lambda: ml.KernelPCA(n_components=2),
    "PolynomialCountSketch": lambda: ml.PolynomialCountSketch(n_components=6, random_state=0),
    "AdditiveChi2Sampler": lambda: ml.AdditiveChi2Sampler(),
    "SkewedChi2Sampler": lambda: ml.SkewedChi2Sampler(n_components=5, random_state=0),
    # lane set-output-names-1: one transformer per names rule of bindings/feature_names_pack.mojo
    "StandardScaler": lambda: ml.StandardScaler(),
    "PCA": lambda: ml.PCA(n_components=2),
    "KMeans": lambda: ml.KMeans(n_clusters=3, n_init=1, random_state=0),
    "VarianceThreshold": lambda: ml.VarianceThreshold(),
    "PolynomialFeatures": lambda: ml.PolynomialFeatures(degree=2),
    "SplineTransformer": lambda: ml.SplineTransformer(n_knots=3, degree=2),
    "KBinsDiscretizer": lambda: ml.KBinsDiscretizer(n_bins=3, encode="onehot", strategy="uniform"),
    "SimpleImputer": lambda: ml.SimpleImputer(add_indicator=True),
}
OUTPUTS = ["pandas", "polars", "arrow"]
_LIBRARY = {"pandas": "pandas", "polars": "polars", "arrow": "pyarrow"}


def _positive(rows=30, cols=4, seed=5):
    # The chi2 samplers take non-negative X; the others take it too.
    return np.abs(_x(rows, cols, seed)) + np.float32(0.25)


def _values(kind, out):
    """The table's values as one float32 matrix (data layout only)."""
    if kind == "arrow":
        return np.column_stack([c.to_numpy() for c in out.columns]).astype(np.float32)
    return np.asarray(out.to_numpy(), dtype=np.float32)


def _columns(kind, out):
    return list(out.column_names) if kind == "arrow" else list(out.columns)


def _table_type(kind):
    lib = pytest.importorskip(_LIBRARY[kind])
    return lib.Table if kind == "arrow" else lib.DataFrame


def test_import_mojolearn_never_imports_a_frame_library():
    code = ("import sys; import mojolearn; "
            "assert not {m for m in ('pandas', 'polars', 'pyarrow') if m in sys.modules}; "
            "assert 'mojolearn.adapters.dataframe' not in sys.modules; "
            "t = mojolearn.KernelPCA(n_components=2); t.set_output(transform='default'); "
            "assert not {m for m in ('pandas', 'polars', 'pyarrow') if m in sys.modules}")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("name", sorted(NAMED))
@pytest.mark.parametrize("kind", OUTPUTS)
def test_set_output_returns_the_table_with_the_arrays_words_and_names(name, kind):
    table_type = _table_type(kind)
    x = _positive()
    reference = NAMED[name]().fit(x)
    expected = reference.transform(x)
    model = NAMED[name]()
    assert model.set_output(transform=kind) is model
    out = model.fit(x).transform(x)
    assert type(out) is table_type
    assert _columns(kind, out) == list(model.get_feature_names_out())
    assert _bits(_values(kind, out)) == _bits(expected)
    fitted = NAMED[name]().set_output(transform=kind).fit_transform(x)
    assert type(fitted) is table_type
    assert _bits(_values(kind, fitted)) == _bits(NAMED[name]().fit_transform(x))


def test_default_restores_arrays_and_none_changes_nothing():
    pytest.importorskip("pandas")
    x = _positive()
    model = ml.KNNImputer(n_neighbors=3).fit(x)
    expected = model.transform(x)
    # The default output is the estimator's documented array type (mojolearn's
    # Array, NUMPY_FREE_CONTRACT.md), never a table; "default" must restore
    # exactly that type.
    plain = type(expected)
    assert plain.__name__ != "DataFrame"
    assert "transform" not in vars(model) and "_sklearn_output_config" not in vars(model)
    model.set_output(transform="pandas")
    model.set_output()  # None: unchanged
    assert type(model.transform(x)).__name__ == "DataFrame"
    assert model._sklearn_output_config == {"transform": "pandas"}
    model.set_output(transform="default")
    assert "transform" not in vars(model) and "fit_transform" not in vars(model)
    assert model._sklearn_output_config == {"transform": "default"}
    out = model.transform(x)
    assert type(out) is plain and _bits(out) == _bits(expected)


def test_a_default_estimator_holds_nothing_new():
    # The zero-cost form: without set_output the instance dictionary has no
    # entry, so `transform` is the class method, as before.
    x = _positive()
    model = ml.KernelPCA(n_components=2).fit(x)
    assert "transform" not in vars(model) and "fit_transform" not in vars(model)
    assert model.transform.__func__ is type(model).transform


def test_pandas_output_keeps_the_input_index():
    pd = pytest.importorskip("pandas")
    x = _positive()
    frame = pd.DataFrame(x, columns=_names(x.shape[1]), index=np.arange(100, 100 + x.shape[0]))
    model = ml.KNNImputer(n_neighbors=3).set_output(transform="pandas")
    out = model.fit_transform(frame)
    assert out.index.equals(frame.index)
    assert list(out.columns) == list(model.get_feature_names_out())
    assert _bits(out.to_numpy()) == _bits(ml.KNNImputer(n_neighbors=3).fit_transform(x))
    # An array input: the default index.
    assert list(model.transform(x).index) == list(range(x.shape[0]))


def test_set_output_refuses_an_unknown_value_and_a_missing_library(monkeypatch):
    model = ml.KernelPCA(n_components=2)
    with pytest.raises(ValueError, match="transform must be"):
        model.set_output(transform="xarray")
    with pytest.raises(ValueError, match="transform must be"):
        model.set_output(transform=1)
    code = ("import sys; sys.modules['polars'] = None; import mojolearn; "
            "m = mojolearn.KernelPCA(n_components=2)\n"
            "try:\n    m.set_output(transform='polars')\nexcept ImportError as e:\n    assert 'polars' in str(e)\n"
            "else:\n    raise SystemExit('not refused')\n"
            "assert 'transform' not in vars(m)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_errors_of_the_wrapped_method_are_its_own():
    pytest.importorskip("pandas")
    model = ml.KernelPCA(n_components=2).set_output(transform="pandas")
    with pytest.raises(Exception) as configured:
        model.transform(_positive())
    with pytest.raises(type(configured.value)) as plain:
        ml.KernelPCA(n_components=2).transform(_positive())
    assert str(configured.value) == str(plain.value)


def test_pickle_and_deepcopy_keep_the_setting():
    pytest.importorskip("pandas")
    x = _positive()
    model = ml.KNNImputer(n_neighbors=3).set_output(transform="pandas").fit(x)
    for twin in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        out = twin.transform(x)
        assert type(out).__name__ == "DataFrame"
        assert _bits(out.to_numpy()) == _bits(model.transform(x).to_numpy())


def test_a_shallow_copy_transforms_with_its_own_fitted_state():
    # copy.copy of a configured estimator: the copy's stored methods name the
    # copy, so a refit copy's table follows the copy's own array, and the
    # original's follows the original's.
    pytest.importorskip("pandas")
    x, other = _positive(), _positive(seed=11)
    model = ml.KernelPCA(n_components=2).set_output(transform="pandas").fit(x)
    twin = copy.copy(model)
    assert vars(twin)["transform"][0] is twin and vars(model)["transform"][0] is model
    twin.fit(other)
    mine, theirs = model.transform(x), twin.transform(x)
    assert type(mine).__name__ == "DataFrame" and type(theirs).__name__ == "DataFrame"
    assert _bits(mine.to_numpy()) == _bits(ml.KernelPCA(n_components=2).fit(x).transform(x))
    assert _bits(theirs.to_numpy()) == _bits(ml.KernelPCA(n_components=2).fit(other).transform(x))
    assert _bits(mine.to_numpy()) != _bits(theirs.to_numpy())
    # "default" on the copy leaves the original configured.
    twin.set_output(transform="default")
    plain_type = type(ml.KernelPCA(n_components=2).fit(x).transform(x))
    assert type(twin.transform(x)) is plain_type and type(model.transform(x)).__name__ == "DataFrame"
    # An estimator that never called set_output holds no copy state: it
    # copies with object.__getstate__, as before.
    plain = ml.KernelPCA(n_components=2).fit(x)
    assert "__getstate__" not in vars(plain) and "__getstate__" not in vars(copy.copy(plain))


def test_set_params_returns_to_array_output():
    # set_params rebuilds the estimator from its parameters (fitted state and
    # the output setting included).
    pytest.importorskip("pandas")
    x = _positive()
    model = ml.KNNImputer(n_neighbors=3).set_output(transform="pandas")
    model.set_params(n_neighbors=2)
    assert "transform" not in vars(model)
    assert type(model.fit(x).transform(x)) is type(ml.KNNImputer(n_neighbors=2).fit(x).transform(x))


def test_scikit_learn_pipeline_and_column_transformer_pass_the_setting_on():
    pd = pytest.importorskip("pandas")
    sklearn = pytest.importorskip("sklearn")
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    x = _positive()
    frame = pd.DataFrame(x, columns=_names(x.shape[1]))
    pipe = make_pipeline(ml.KNNImputer(n_neighbors=3), ml.KernelPCA(n_components=2)).set_output(transform="pandas")
    out = pipe.fit_transform(frame)
    assert type(out) is pd.DataFrame and list(out.columns) == ["kernelpca0", "kernelpca1"]
    columns = ColumnTransformer([("a", ml.KNNImputer(n_neighbors=3), ["f0", "f1"]),
                                 ("b", ml.SkewedChi2Sampler(n_components=2, random_state=0), ["f2", "f3"])])
    out = columns.set_output(transform="pandas").fit_transform(frame)
    assert type(out) is pd.DataFrame and out.shape == (x.shape[0], 4)
    del sklearn


def test_transformers_without_output_names_have_no_set_output():
    # set_output exists where get_feature_names_out does, and only there. Before lane
    # set-output-names-1 StandardScaler and PCA were the examples here; every transformer of X now names
    # its columns, and the target transformers (scikit-learn gives them no names either) are the ones left.
    assert not hasattr(ml.LabelEncoder(), "set_output")
    assert not hasattr(ml.LabelBinarizer(), "set_output")
    for name in NAMED:
        assert hasattr(NAMED[name](), "set_output") and hasattr(NAMED[name](), "get_feature_names_out")
