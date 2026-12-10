# SPDX-License-Identifier: Apache-2.0
"""GradientBoosting's categorical-input forms at the Python boundary of the generated adapter (`mojolearn_capi`):
object, unicode and bytes arrays, pandas 2.x / 3.x object, category and string columns, Arrow string, large_string,
chunked, sliced and dictionary columns, and their refusals by name. Every accepted form of the same data gives the
same predictions as list rows.

Moved from the old package's test module (bindings/mojolearn/tests/test_gbdt_boundary.py:277-492, the section
"moved from tests/api/test_gbdt_category_inputs.py") with each test's inputs, assertions and expected values as they
were. The fixture helpers (_gci_*, gci_reference) are imported from their one home,
tests/proving/test_proving_categories.py. These are Python-boundary tests (AGENTS.md "Testing is in Mojo").

THE TABLE X (lane old-python-core r2 F8, 2026-12-08): these forms reach the core as one table of column pieces
(capi/mojolearn_core.h MOJOLEARN_X_TABLE; `_runtime._table_in` lays them out, UNPACK only), admitted in core
(core/admission_table.mojo: the keys, the refusals in the old door's words) and read by GradientBoosting's
cat_features (gbdt/gbdt_member.mojo `_table_keys`: the category map fitted, stored with the model, applied at
predict). The xfail marks of lane F6 are gone: every test here passes by design.

PARALLEL PLAN: every test is independent (each fits its own estimators; the module-scope reference is read only), so
`pytest -n <cores>` splits them over every core.
"""
import os
import sys

import pytest

np = pytest.importorskip("numpy")

_PROVING = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests",
                        "proving")
if _PROVING not in sys.path:
    sys.path.insert(0, _PROVING)

from test_proving_categories import (  # noqa: E402,F401  (the _gci helpers' one home; gci_reference a fixture)
    _GCI_CATS, _GCI_N, _gci_data, _gci_fit_predict, _gci_model, gci_reference)

try:
    import pandas as _gci_pd
except ImportError:  # the pandas and Arrow input forms below skip without it
    _gci_pd = None
_gci_needs_pandas = pytest.mark.skipif(_gci_pd is None, reason="pandas is not installed")

def test_object_array_matches_list_rows(gci_reference):
    cat, num, y = _gci_data()
    X = np.empty((_GCI_N, 2), dtype=object)
    X[:, 0] = cat
    X[:, 1] = num
    np.testing.assert_array_equal(_gci_fit_predict(X, y), gci_reference)
    # a strided object view is read through its own strides
    wide = np.empty((_GCI_N, 4), dtype=object)
    wide[:, 0] = cat
    wide[:, 2] = num
    np.testing.assert_array_equal(_gci_fit_predict(wide[:, ::2], y), gci_reference)


def test_unicode_and_bytes_arrays_with_numeric_text(gci_reference):
    cat, num, y = _gci_data()
    # repr round-trips a float64, so the parsed column holds the same values
    U = np.array([[cat[i], repr(float(num[i]))] for i in range(_GCI_N)])
    assert U.dtype.kind == "U"
    np.testing.assert_array_equal(_gci_fit_predict(U, y), gci_reference)
    S = U.astype("S")
    np.testing.assert_array_equal(_gci_fit_predict(S, y), gci_reference)


def test_unicode_array_numeric_column_refused_in_words():
    cat, num, y = _gci_data()
    U = np.array([[cat[i], "x" if i == 7 else "1.0"] for i in range(_GCI_N)])
    with pytest.raises(ValueError, match=r"X\[7\]\[1\] is not a number"):
        _gci_model().fit(U, y)


def _gci_frame(cat, num, dtype):
    df = _gci_pd.DataFrame({"c": _gci_pd.Series(cat, dtype=dtype), "x": num})
    return df


@_gci_needs_pandas
@pytest.mark.parametrize("dtype", [object, "category"])
def test_pandas_columns_match_list_rows(gci_reference, dtype):
    cat, num, y = _gci_data()
    np.testing.assert_array_equal(_gci_fit_predict(_gci_frame(cat, num, dtype), y), gci_reference)


@_gci_needs_pandas
def test_pandas_python_string_column(gci_reference):
    cat, num, y = _gci_data()
    try:
        dtype = _gci_pd.StringDtype("python")
    except TypeError:
        pytest.skip("this pandas has no Python-backed string dtype")
    np.testing.assert_array_equal(_gci_fit_predict(_gci_frame(cat, num, dtype), y), gci_reference)


@_gci_needs_pandas
def test_pandas_category_codes_are_not_the_categories(gci_reference):
    # the same values with categories in another order: other codes, same categories
    cat, num, y = _gci_data()
    df = _gci_frame(cat, num, _gci_pd.CategoricalDtype(categories=list(reversed(_GCI_CATS))))
    np.testing.assert_array_equal(_gci_fit_predict(df, y), gci_reference)


@_gci_needs_pandas
def test_pandas_missing_is_one_category():
    cat, num, y = _gci_data()
    with_missing = [None if i % 9 == 0 else cat[i] for i in range(_GCI_N)]
    rows = [[with_missing[i], float(num[i])] for i in range(_GCI_N)]
    expected = _gci_fit_predict(rows, y)
    as_category = _gci_frame(with_missing, num, "category")  # None -> code -1
    np.testing.assert_array_equal(_gci_fit_predict(as_category, y), expected)
    as_na = _gci_frame([_gci_pd.NA if v is None else v for v in with_missing], num, object)
    np.testing.assert_array_equal(_gci_fit_predict(as_na, y), expected)


@_gci_needs_pandas
def test_predict_maps_unseen_values_through_the_stored_map():
    cat, num, y = _gci_data()
    model = _gci_model().fit(_gci_frame(cat, num, "category"), y)
    test = _gci_frame(["red", "violet", "blue"], num[:3], "category")
    got = model.predict(test)
    rows = model.predict([["red", float(num[0])], ["violet", float(num[1])], ["blue", float(num[2])]])
    np.testing.assert_array_equal(got, rows)


# Not marked: every column here is numeric (integer values in a category column). Lane caps2-adapt (item 2): the
# category columns reach the core as CODES pieces (their codes and numeric categories), which the core reads as the
# numbers they are for every family; was a numeric matrix laid out by numpy.asarray of the frame here.
@_gci_needs_pandas
def test_numeric_category_column_and_numeric_feature():
    cat, num, y = _gci_data()
    codes = [i % 4 for i in range(_GCI_N)]
    plain = _gci_pd.DataFrame({"c": codes, "x": num, "z": np.arange(_GCI_N, dtype=np.int64) % 5})
    as_category = plain.astype({"c": "category", "z": "category"})  # z is a numeric feature
    np.testing.assert_array_equal(_gci_fit_predict(as_category, y), _gci_fit_predict(plain, y))


def _gci_arrow_dtype(storage):
    pytest.importorskip("pyarrow")
    try:
        return _gci_pd.StringDtype(storage)
    except (TypeError, ImportError):
        pytest.skip("this pandas has no " + storage + " string dtype")


@_gci_needs_pandas
def test_arrow_string_column_matches_list_rows(gci_reference):
    # pandas 2 ``string[pyarrow]``; pandas 3's default ``str`` with pyarrow
    cat, num, y = _gci_data()
    df = _gci_frame(cat, num, _gci_arrow_dtype("pyarrow"))
    np.testing.assert_array_equal(_gci_fit_predict(df, y), gci_reference)


@_gci_needs_pandas
def test_arrow_large_string_and_chunked(gci_reference):
    pa = pytest.importorskip("pyarrow")
    cat, num, y = _gci_data()
    half = _GCI_N // 2
    for typ in (pa.string(), pa.large_string()):
        chunked = pa.chunked_array([pa.array(cat[:half], type=typ), pa.array(cat[half:], type=typ)])
        column = _gci_pd.Series(_gci_pd.arrays.ArrowExtensionArray(chunked))
        df = _gci_pd.DataFrame({"c": column, "x": num})
        np.testing.assert_array_equal(_gci_fit_predict(df, y), gci_reference)


@_gci_needs_pandas
def test_arrow_sliced_chunk_offsets(gci_reference):
    # a chunk that is a slice of a larger array: its offset is not 0
    pa = pytest.importorskip("pyarrow")
    cat, num, y = _gci_data()
    padded = pa.array(["pad"] * 7 + cat + ["pad"] * 3).slice(7, _GCI_N)
    column = _gci_pd.Series(_gci_pd.arrays.ArrowExtensionArray(pa.chunked_array([padded])))
    np.testing.assert_array_equal(_gci_fit_predict(_gci_pd.DataFrame({"c": column, "x": num}), y), gci_reference)


@_gci_needs_pandas
def test_arrow_dictionary_column(gci_reference):
    pa = pytest.importorskip("pyarrow")
    cat, num, y = _gci_data()
    encoded = pa.array(cat).dictionary_encode()
    column = _gci_pd.Series(_gci_pd.arrays.ArrowExtensionArray(pa.chunked_array([encoded])))
    np.testing.assert_array_equal(_gci_fit_predict(_gci_pd.DataFrame({"c": column, "x": num}), y), gci_reference)


@_gci_needs_pandas
def test_arrow_missing_is_one_category():
    cat, num, y = _gci_data()
    with_missing = [None if i % 9 == 0 else cat[i] for i in range(_GCI_N)]
    rows = [[with_missing[i], float(num[i])] for i in range(_GCI_N)]
    expected = _gci_fit_predict(rows, y)
    df = _gci_frame(with_missing, num, _gci_arrow_dtype("pyarrow"))
    np.testing.assert_array_equal(_gci_fit_predict(df, y), expected)


@_gci_needs_pandas
def test_arrow_categories_of_a_categorical(gci_reference):
    # pandas 3 keeps str categories in an Arrow-backed Index
    cat, num, y = _gci_data()
    dtype = _gci_pd.CategoricalDtype(_gci_pd.Index(_GCI_CATS, dtype=_gci_arrow_dtype("pyarrow")))
    np.testing.assert_array_equal(_gci_fit_predict(_gci_frame(cat, num, dtype), y), gci_reference)


@_gci_needs_pandas
def test_arrow_fit_object_predict_agree(gci_reference):
    # the same text is the same category whatever storage predict receives
    cat, num, y = _gci_data()
    model = _gci_model().fit(_gci_frame(cat, num, _gci_arrow_dtype("pyarrow")), y)
    np.testing.assert_array_equal(model.predict(_gci_frame(cat, num, object)), gci_reference)


@_gci_needs_pandas
def test_arrow_column_outside_cat_features_refused():
    cat, num, y = _gci_data()
    df = _gci_pd.DataFrame({"c": _gci_pd.Series(cat, dtype=object),
                            "t": _gci_pd.Series(cat, dtype=_gci_arrow_dtype("pyarrow")), "x": num})
    with pytest.raises(TypeError, match="outside cat_features"):
        _gci_model().fit(df, y)


@_gci_needs_pandas
def test_arrow_numeric_type_refused_by_name():
    pa = pytest.importorskip("pyarrow")
    cat, num, y = _gci_data()
    column = _gci_pd.Series(_gci_pd.arrays.ArrowExtensionArray(pa.chunked_array([pa.array(list(range(_GCI_N)))])))
    with pytest.raises(TypeError, match="Int64Array"):
        _gci_model().fit(_gci_pd.DataFrame({"c": column, "x": num}), y)


@_gci_needs_pandas
def test_text_in_numeric_pandas_column_refused():
    cat, num, y = _gci_data()
    df = _gci_pd.DataFrame({"c": cat, "x": [str(v) for v in num]}, dtype=object)
    with pytest.raises(TypeError, match="only the cat_features columns may hold text"):
        _gci_model().fit(df, y)


# lane old-python-core r2 F8: the held-out X of eval_set in the same text forms as X (the table form; the old fit
# door read it through the same admission, naming it "eval_set X")
@_gci_needs_pandas
def test_eval_set_text_forms_agree():
    cat, num, y = _gci_data()
    rows = [[cat[i], float(num[i])] for i in range(_GCI_N)]
    half = _GCI_N // 2
    as_rows = _gci_model().fit(rows, y, eval_set=(rows[half:], y[half:])).predict(rows)
    frame = _gci_frame(cat[half:], num[half:], "category")
    as_frame = _gci_model().fit(rows, y, eval_set=(frame, y[half:])).predict(rows)
    np.testing.assert_array_equal(as_frame, as_rows)


@_gci_needs_pandas
def test_eval_set_text_outside_cat_features_refused():
    cat, num, y = _gci_data()
    rows = [[cat[i], float(num[i])] for i in range(_GCI_N)]
    bad = [[cat[i], cat[i]] for i in range(8)]
    with pytest.raises(TypeError, match=r"eval_set X\[0\]\[1\] is not a number"):
        _gci_model().fit(rows, y, eval_set=(bad, y[:8]))
