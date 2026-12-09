# SPDX-License-Identifier: Apache-2.0
"""Nested lists and float64 input reaching the float32 scalers at the Python boundary: what the old package's
bindings/mojolearn/tests/test_list_input_float32.py (last at e8b04101e1^) checked and no current file did (audit
parity-tests E, chunk 8): the float32 Array of a list rounds each double once (round to nearest even, the bytes of
`array('f', ...)`), a float64 X fits the same scaler state as its float32 form, and list rows give the bytes of the
float32 Array of the same rows. The values are chosen at the edges (a tie between two float32 neighbours, a float32
subnormal, a value that is not a float32, a plain int). No NumPy. PARALLEL PLAN: every test is independent."""
import array
import struct

import pytest

import mojolearn_capi as ml

# A tie between two float32 neighbours (round-to-nearest-even and round-half-away disagree), a float32 subnormal, a
# value that is not a float32, and a plain int.
_TIE = struct.unpack("<d", struct.pack("<Q", 0x3FF0000010000000))[0]
_ROWS = [[0.1, 1.0 / 3.0, _TIE], [2.5, 1e-40, 7]]
_TARGET = [0.1, 1.0 / 3.0, _TIE, -2.0, 3]


def _bytes(value):
    return value.tobytes() if hasattr(value, "tobytes") else bytes(memoryview(value))


def test_float32_list_rows_are_one_rounding():
    assert ml.Array.from_list(_TARGET, dtype="<f4").tobytes() == array.array("f", _TARGET).tobytes()


def test_float64_buffer_is_converted_once():
    wide = ml.StandardScaler().fit(ml.Array.from_list(_ROWS, dtype="<f8"))
    narrow = ml.StandardScaler().fit(ml.Array.from_list(_ROWS, dtype="<f4"))
    for name in ("mean_", "var_", "scale_"):
        assert _bytes(getattr(wide, name)) == _bytes(getattr(narrow, name)), name


@pytest.mark.parametrize("scaler", ["StandardScaler", "MinMaxScaler"])
def test_scaler_input_accepts_lists(scaler):
    pytest.importorskip("numpy")  # a list is laid out by numpy once (test_runtime.py test_without_numpy)
    cls = getattr(ml, scaler)
    from_list = cls().fit(_ROWS).transform(_ROWS)
    rows = ml.Array.from_list(_ROWS, dtype="<f4")
    from_array = cls().fit(rows).transform(rows)
    assert _bytes(from_list) == _bytes(from_array)
