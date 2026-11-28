# SPDX-License-Identifier: Apache-2.0
"""DataFrame boundary: pyarrow and Polars tables and columns admitted where a
pandas frame is (bindings/arrow_table_unpack.mojo), and the opt-in output
adapter (mojolearn.adapters.dataframe).

Every reference is the SAME estimator called on the equivalent NumPy array:
an Arrow input must reach the kernels as the same words, so the results are
compared byte for byte. No reference is computed with NumPy math.
"""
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


def test_import_mojolearn_never_imports_the_adapter_or_a_frame_library():
    code = ("import sys; import mojolearn; before = {m for m in ('pandas', 'polars', 'pyarrow') if m in sys.modules}; "
            "assert 'mojolearn.adapters.dataframe' not in sys.modules; "
            "import mojolearn.adapters.dataframe; "
            "after = {m for m in ('pandas', 'polars', 'pyarrow') if m in sys.modules}; "
            "assert after == before, (before, after)")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("kind", ["pd_frame", "pa_table", "pa_batch", "pl_frame"])
def test_transform_returns_the_callers_kind_with_its_names(kind):
    from mojolearn.adapters import dataframe
    x = _x()
    frame = _table(kind, x)
    scaler = ml.StandardScaler().fit(frame)
    out = dataframe.transform(scaler, frame)
    assert type(out) is type(frame)
    names = list(out.columns) if kind in ("pd_frame", "pl_frame") else list(out.column_names)
    assert names == _names(x.shape[1])
    values = out.to_numpy() if kind != "pa_batch" and kind != "pa_table" else np.column_stack(
        [c.to_numpy() for c in out.columns])
    assert _bits(values.astype(np.float32)) == _bits(scaler.transform(x))
    if kind == "pd_frame":
        assert out.index.equals(frame.index)


def test_output_names_follow_the_estimator():
    from mojolearn.adapters import dataframe
    pd = pytest.importorskip("pandas")
    x = _x(cols=5)
    frame = pd.DataFrame(x, columns=_names(5), index=np.arange(100, 100 + x.shape[0]))
    reduced = dataframe.fit_transform(ml.PCA(n_components=2), frame)
    assert list(reduced.columns) == ["pca0", "pca1"]
    assert list(reduced.index) == list(frame.index)
    named = dataframe.fit_transform(ml.PCA(n_components=2), frame, columns=["p", "q"])
    assert list(named.columns) == ["p", "q"]
    with pytest.raises(ValueError, match="column names"):
        dataframe.fit_transform(ml.PCA(n_components=2), frame, columns=["p"])


@pytest.mark.parametrize("kind", ["pd_frame", "pa_table", "pl_frame"])
def test_predictions_are_a_column_of_the_callers_kind(kind):
    from mojolearn.adapters import dataframe
    x, y = _x(), _y()
    frame = _table(kind, x)
    model = ml.Ridge().fit(frame, y)
    out = dataframe.predict(model, frame, name="target")
    reference = model.predict(x)
    if kind == "pd_frame":
        pd = sys.modules["pandas"]
        assert type(out) is pd.Series and out.name == "target" and out.index.equals(frame.index)
    elif kind == "pl_frame":
        pl = sys.modules["polars"]
        assert type(out) is pl.Series and out.name == "target"
    else:
        pa = sys.modules["pyarrow"]
        assert isinstance(out, pa.Array)
    assert _bits(out.to_numpy()) == _bits(reference)


def test_class_probabilities_name_their_classes():
    from mojolearn.adapters import dataframe
    pl = pytest.importorskip("polars")
    x = _x()
    labels = np.where(np.arange(x.shape[0]) % 2 == 0, 3, 7).astype(np.int64)
    frame = _table("pl_frame", x)
    model = ml.LogisticRegression().fit(frame, pl.Series("y", labels))
    out = dataframe.predict_proba(model, frame)
    assert out.columns == ["3", "7"]
    assert _bits(out.to_numpy()) == _bits(model.predict_proba(x))


def test_as_frame_refuses_what_is_not_a_frame():
    from mojolearn.adapters import dataframe
    with pytest.raises(TypeError, match="pandas, Polars or pyarrow"):
        dataframe.as_frame(np.zeros((2, 2), np.float32), np.zeros((2, 2), np.float32))
