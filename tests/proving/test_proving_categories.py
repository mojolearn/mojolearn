# SPDX-License-Identifier: Apache-2.0
"""Categorical inputs of GradientBoosting at the boundary of the shipped adapter (`mojolearn_capi`; lanes cat-ctr
round 11, arrow-strings).

NumPy scalar and bytes cells in list rows, one category for a value given as str and as bytes, and S / U arrays with
every column categorical. The fixture helpers (_gci_*) are moved here from the old package's test module
(bindings/mojolearn/tests/test_gbdt_boundary.py), which nothing may import.

The categorical-input tests this file used to re-export from that old module (object / U / S arrays, pandas 2.x /
3.x, Arrow string / large-string / chunked / sliced / dictionary columns, refusals by name) were in
python_capi/tests/test_gbdt_categorical_inputs.py (in git history); the Python forms test's section J
(python_capi/tests/test_stub_forms.py) holds which table piece each form becomes, and src/checks/native_tests/
interchange_check.mojo and src/capi/tests/member_cases_old_python.json (py_gbdt_table_*) what the core keys, fits and
refuses from them. The _gci helpers and gci_reference stay here for this file's own cases. The HostGBDT category-map tests went with the host twins (old package only).
"""
import numpy as np
import pytest

from _proving import assert_same, mojolearn

_GCI_N = 240
_GCI_CATS = ["red", "green", "blue", "teal"]


def _gci_data():
    rng = np.random.default_rng(3)
    cat = [_GCI_CATS[i % 4] for i in range(_GCI_N)]
    num = rng.normal(size=_GCI_N).astype(np.float64)
    y = np.array([float(i % 4) + 0.1 * num[i] for i in range(_GCI_N)], dtype=np.float32)
    return cat, num, y


def _gci_model():
    return mojolearn.GradientBoosting(n_estimators=8, max_depth=3, cat_features=[0], device="cpu")


def _gci_fit_predict(X, y, X_test=None):
    model = _gci_model().fit(X, y)
    return model.predict(X if X_test is None else X_test)


@pytest.fixture(scope="module")
def gci_reference():
    cat, num, y = _gci_data()
    rows = [[cat[i], float(num[i])] for i in range(_GCI_N)]
    return _gci_fit_predict(rows, y)


def test_proving_numpy_scalar_and_bytes_cells_match_python_cells(gci_reference):
    cat, num, y = _gci_data()
    as_numpy = [[np.str_(cat[i]), float(num[i])] for i in range(_GCI_N)]
    assert_same(_gci_fit_predict(as_numpy, y), gci_reference, "numpy.str_ cells")
    as_bytes = [[cat[i].encode(), float(num[i])] for i in range(_GCI_N)]
    assert_same(_gci_fit_predict(as_bytes, y), gci_reference, "bytes cells")


def test_proving_numpy_float32_numeric_cells():
    cat, num, y = _gci_data()
    python_rows = [[cat[i], float(np.float32(num[i]))] for i in range(_GCI_N)]
    numpy_rows = [[cat[i], np.float32(num[i])] for i in range(_GCI_N)]
    assert_same(_gci_fit_predict(numpy_rows, y), _gci_fit_predict(python_rows, y), "numpy.float32 cells")


def test_proving_numpy_int64_category_cells_match_python_ints():
    _, num, y = _gci_data()
    python_rows = [[i % 4, float(num[i])] for i in range(_GCI_N)]
    numpy_rows = [[np.int64(i % 4), float(num[i])] for i in range(_GCI_N)]
    assert_same(_gci_fit_predict(numpy_rows, y), _gci_fit_predict(python_rows, y), "numpy.int64 cells")


def test_proving_str_and_bytes_of_one_value_are_one_category(gci_reference):
    cat, num, y = _gci_data()
    mixed = [[cat[i] if i % 2 else cat[i].encode(), float(num[i])] for i in range(_GCI_N)]
    assert_same(_gci_fit_predict(mixed, y), gci_reference, "str and bytes mixed")


def test_proving_every_column_categorical_s_and_u_arrays():
    _, _, y = _gci_data()
    cells = [["a", "x"], ["b", "y"], ["c", "x"], ["a", "z"]] * (_GCI_N // 4)
    U = np.array(cells)
    S = U.astype("S")

    def fit_predict(X):
        model = mojolearn.GradientBoosting(n_estimators=8, max_depth=3, cat_features=[0, 1], device="cpu")
        return model.fit(X, y).predict(X)

    assert_same(fit_predict(S), fit_predict(U), "S vs U, every column categorical")
    assert_same(fit_predict(cells), fit_predict(U), "list rows vs U")

# (Deleted: test_proving_cpu_ctr_predict_connects_the_host_owner_on_first_use, a test of the old package's lazy
# import of its CPU tree owner `mojolearn._forest_host`; the adapter has no host module.)
