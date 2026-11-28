# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Engineering notes (lane dataframe-1, 2026-11-28):
# - Input needs no adapter: the estimators admit pandas, Polars and pyarrow tables natively
#   (bindings/arrow_table_unpack.mojo, bindings/classical_pandas_door.mojo). This module only puts
#   a result back into the caller's container kind, on request.
# - Glue only (AGENTS.md "Framework adapters are the same API in another format"): it makes the
#   public call a user would make and hands the returned array to the library's own constructor
#   (pandas.DataFrame, polars.from_numpy, pyarrow.Table.from_arrays). No arithmetic, no loop over
#   values; the loops below are over column names (feature-sized).
# - Nothing is imported at import time: pandas, Polars and pyarrow are looked up in sys.modules
#   when an object of theirs is passed (it is loaded then). `import mojolearn` and verify never
#   import this module; no extra installs anything for it.
"""Results as DataFrames: pandas, Polars and pyarrow.

Mojolearn estimators accept a pandas ``DataFrame`` or ``Series``, a Polars
``DataFrame`` or ``Series``, and a pyarrow ``Table``, ``RecordBatch``,
``ChunkedArray`` or numeric ``Array`` wherever they accept an array. Their
results are arrays. The functions here call the estimator and return its
result as the same kind of container as the input, with column names:

- :func:`transform` and :func:`fit_transform` return a table;
- :func:`predict` returns a column (a pandas or Polars ``Series``, a pyarrow
  ``Array``), or a table for a multi-output estimator;
- :func:`predict_proba` returns a table with one column per class;
- :func:`as_frame` wraps any result.

A pandas result keeps the input's index. Column names are, in order of
preference: the ``columns`` you pass; the estimator's own
``get_feature_names_out()``; the input's column names, for an estimator
that maps each input column to one output column (the scalers, the
normalizer, the binarizer, the power and quantile transformers, the ordinal
encoder, the imputers) when the widths agree; otherwise ``<estimator>0``,
``<estimator>1``, ...

Example
-------
>>> import polars as pl
>>> import mojolearn as ml
>>> from mojolearn.adapters import dataframe
>>> X = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 6.0, 8.0]})
>>> scaled = dataframe.fit_transform(ml.StandardScaler(), X)
>>> scaled.columns
['a', 'b']
"""
import sys

__all__ = ["as_frame", "transform", "fit_transform", "predict", "predict_proba"]

#: Estimators whose output column j is a function of input column j alone:
#: their outputs take the input's column names when the widths agree.
_ONE_TO_ONE = frozenset((
    "StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler", "Normalizer", "Binarizer",
    "PowerTransformer", "QuantileTransformer", "OrdinalEncoder", "SimpleImputer", "KNNImputer",
))


def _library(X):
    """'pandas', 'polars' or 'pyarrow' for a container of that library,
    by its exact class (a library is consulted only when it is loaded)."""
    cls = type(X)
    pd = sys.modules.get("pandas")
    if pd is not None and cls in (pd.DataFrame, pd.Series):
        return "pandas"
    pl = sys.modules.get("polars")
    if pl is not None and cls in (pl.DataFrame, pl.Series):
        return "polars"
    pa = sys.modules.get("pyarrow")
    if pa is not None and (cls in (pa.Table, pa.RecordBatch, pa.ChunkedArray) or isinstance(X, pa.Array)):
        return "pyarrow"
    raise TypeError(f"mojolearn.adapters.dataframe: like must be a pandas, Polars or pyarrow table or column, "
                    f"not {cls.__module__}.{cls.__qualname__}")


def _input_names(X, library):
    """The column names of a table X (None for a column)."""
    if library == "pandas":
        return list(X.columns) if type(X) is sys.modules["pandas"].DataFrame else None
    if library == "polars":
        return list(X.columns) if type(X) is sys.modules["polars"].DataFrame else None
    pa = sys.modules["pyarrow"]
    return list(X.column_names) if type(X) in (pa.Table, pa.RecordBatch) else None


def _names(estimator, X, library, width, columns):
    """The output column names (see the module docstring)."""
    if columns is not None:
        names = list(columns)  # glue: the caller's column names (feature-sized)
        if len(names) != width:
            raise ValueError(f"mojolearn.adapters.dataframe: {len(names)} column names given for "
                             f"{width} output columns")
        return names
    given = _input_names(X, library) if X is not None else None
    named = given if given is not None and all(isinstance(n, str) for n in given) else None  # glue: feature-sized
    names_out = getattr(estimator, "get_feature_names_out", None)
    if callable(names_out):
        names = [str(n) for n in names_out(named)]  # glue: the estimator's output names (feature-sized)
        if len(names) == width:
            return names
    if given is not None and len(given) == width and _ONE_TO_ONE & {c.__name__ for c in type(estimator).__mro__}:
        return given
    prefix = type(estimator).__name__.lower()
    return [f"{prefix}{j}" for j in range(width)]  # glue: default output names (feature-sized)


def _array(values):
    """`values` as an ndarray (a mojolearn Array is exported as one)."""
    np = sys.modules.get("numpy")
    if np is None:
        raise TypeError("mojolearn.adapters.dataframe needs NumPy to build a DataFrame from a result")
    return values if type(values) is np.ndarray else np.asarray(values)


def as_frame(values, like, columns=None, name=None, estimator=None):
    """A result as the container kind of ``like``.

    Parameters
    ----------
    values : array
        A result of a Mojolearn estimator (1-D or 2-D).
    like : pandas, Polars or pyarrow table or column
        The input the result belongs to: its library, and for pandas its
        index, are used; its column names name a 2-D result whose width
        matches when ``estimator`` maps columns one to one.
    columns : list of str, optional
        The names of a 2-D result's columns.
    name : str, optional
        The name of a 1-D result (a pandas or Polars ``Series``).
    estimator : estimator, optional
        The estimator that made ``values``; its output names are used when
        ``columns`` is not given.

    Returns
    -------
    frame : pandas.DataFrame, pandas.Series, polars.DataFrame, polars.Series, pyarrow.Table, pyarrow.RecordBatch or pyarrow.Array
        A table for a 2-D result, a column for a 1-D result.

    Example
    -------
    >>> import pandas as pd
    >>> X = pd.DataFrame({"a": [0.0, 1.0], "b": [2.0, 3.0]})
    >>> as_frame(ml.StandardScaler().fit_transform(X), X, columns=["a", "b"]).columns.tolist()
    ['a', 'b']
    """
    library = _library(like)
    values = _array(values)
    if values.ndim == 1:
        if library == "pandas":
            index = like.index if hasattr(like, "index") else None
            return sys.modules["pandas"].Series(values, index=index, name=name)
        if library == "polars":
            return sys.modules["polars"].Series("" if name is None else name, values)
        return sys.modules["pyarrow"].array(values)
    if values.ndim != 2:
        raise ValueError(f"mojolearn.adapters.dataframe: a result of {values.ndim} dimensions is not a table")
    names = _names(estimator, like, library, values.shape[1], columns)
    if library == "pandas":
        return sys.modules["pandas"].DataFrame(values, columns=names, index=like.index)
    if library == "polars":
        return sys.modules["polars"].from_numpy(values, schema=[str(n) for n in names], orient="row")  # glue: feature-sized
    pa = sys.modules["pyarrow"]
    arrays = [pa.array(values[:, j]) for j in range(values.shape[1])]  # glue: one Arrow column per output column (feature-sized)
    build = pa.RecordBatch if type(like) is pa.RecordBatch else pa.Table
    return build.from_arrays(arrays, names=[str(n) for n in names])  # glue: feature-sized


def transform(estimator, X, columns=None):
    """``estimator.transform(X)`` as a table of the kind of ``X``.

    Parameters
    ----------
    estimator : fitted transformer
    X : pandas, Polars or pyarrow table
    columns : list of str, optional
        Output column names (see the module docstring for the default).

    Returns
    -------
    table : the container kind of ``X``

    Example
    -------
    >>> scaler = ml.StandardScaler().fit(X)
    >>> transform(scaler, X)
    """
    return as_frame(estimator.transform(X), X, columns=columns, estimator=estimator)


def fit_transform(estimator, X, y=None, columns=None, **fit_params):
    """``estimator.fit_transform(X, y)`` as a table of the kind of ``X``.

    Parameters
    ----------
    estimator : transformer
    X : pandas, Polars or pyarrow table
    y : array-like, optional
        The target, for a transformer that takes one.
    columns : list of str, optional
        Output column names (see the module docstring for the default).
    **fit_params
        Passed to ``fit_transform``.

    Returns
    -------
    table : the container kind of ``X``

    Example
    -------
    >>> fit_transform(ml.MinMaxScaler(), X)
    """
    out = estimator.fit_transform(X, **fit_params) if y is None else estimator.fit_transform(X, y, **fit_params)
    return as_frame(out, X, columns=columns, estimator=estimator)


def predict(estimator, X, name=None, columns=None):
    """``estimator.predict(X)`` as a column of the kind of ``X`` (a table for
    a multi-output estimator).

    Parameters
    ----------
    estimator : fitted predictor
    X : pandas, Polars or pyarrow table
    name : str, optional
        The name of the predicted column.
    columns : list of str, optional
        The names of a multi-output prediction's columns.

    Returns
    -------
    predictions : a pandas or Polars ``Series`` or a pyarrow ``Array``; a table for multi-output predictions

    Example
    -------
    >>> model = ml.LinearRegression().fit(X, y)
    >>> predict(model, X, name="price")
    """
    return as_frame(estimator.predict(X), X, columns=columns, name=name, estimator=estimator)


def predict_proba(estimator, X):
    """``estimator.predict_proba(X)`` as a table of the kind of ``X``, one
    column per class (named by ``str`` of the class label).

    Parameters
    ----------
    estimator : fitted classifier
    X : pandas, Polars or pyarrow table

    Returns
    -------
    table : the container kind of ``X``

    Example
    -------
    >>> clf = ml.LogisticRegression().fit(X, y)
    >>> predict_proba(clf, X)
    """
    labels = [str(c) for c in list(estimator.classes_)]  # glue: one name per class (classes-sized)
    return as_frame(estimator.predict_proba(X), X, columns=labels, estimator=estimator)
