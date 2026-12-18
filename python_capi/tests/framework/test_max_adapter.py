# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.adapters.max at the Python boundary, in the same form as the PyTorch helper's test
(test_torch_program_module_admission.py): every case runs a child interpreter on the INSTALLED package (no PYTHONPATH,
an empty working directory; _adapter_support.child). What the helper itself does:

- a host max.driver.Buffer given to an estimator is read where it lies (its DLPack export, described by the core) and
  a call whose first array is a Buffer answers Buffers (Buffer.from_dlpack over the core's output);
- to_array is a NumPy view of a host buffer's memory (no copy) and refuses anything that is no Buffer or MAX Tensor by
  its type's name; to_buffer is a host Buffer over a result's memory (no copy);
- a MAX without one of the entries the helper calls (max.driver.CPU here) is refused at import, naming the entry.

Needs the `max` Python package (MAX), as the PyTorch helper's test needs torch: skipped where it is absent, as that
test is. The values a call answers are the core's (verify); here only where they come from and what they are."""
import pytest

np = pytest.importorskip("numpy")
# every case runs a child that imports max
pytest.importorskip("max")

from _adapter_support import child  # noqa: E402

_HEAD = """
import pathlib, sys
import numpy as np
import max.driver
import mojolearn
assert pathlib.Path(mojolearn.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix)), mojolearn.__file__
"""


def run_case(body, tmp_path):
    result = child(_HEAD + body, tmp_path, env={"MOJOLEARN_NUMERIC_MODE": "identical"})
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_host_buffer_is_read_where_it_lies_and_the_answer_is_a_buffer(tmp_path):
    run_case("""
from mojolearn.adapters import max as ml_max
X = np.array([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]], dtype=np.float32)
buffer = max.driver.Buffer.from_dlpack(X)
keep = X.tobytes()
got = mojolearn.StandardScaler().fit(buffer).transform(buffer)
assert type(got) is max.driver.Buffer, type(got)
want = mojolearn.StandardScaler().fit(X).transform(X)
assert ml_max.to_array(got).tobytes() == np.asarray(want).tobytes()
assert X.tobytes() == keep
# the buffer's memory is X's: read where it lies
assert ml_max.to_array(buffer).ctypes.data == X.ctypes.data
""", tmp_path)


def test_to_array_and_to_buffer_view_the_same_memory_and_to_array_refuses_by_name(tmp_path):
    run_case("""
from mojolearn.adapters import max as ml_max
a = np.arange(6, dtype=np.float32).reshape(2, 3)
b = ml_max.to_buffer(a)
assert type(b) is max.driver.Buffer
view = ml_max.to_array(b)
assert view.ctypes.data == a.ctypes.data and view.dtype == np.float32 and view.shape == (2, 3)
assert view.tobytes() == a.tobytes()
try:
    ml_max.to_array(a)
except TypeError as exc:
    assert "max.driver.Buffer" in str(exc) and "ndarray" in str(exc), exc
else:
    raise AssertionError("to_array took a NumPy array")
""", tmp_path)


def test_a_missing_max_entry_is_refused_by_name_at_import(tmp_path):
    run_case("""
del max.driver.CPU
try:
    import mojolearn.adapters.max
except ImportError as exc:
    assert "max.driver.CPU" in str(exc) and "CPU" in str(exc).split("this MAX has no ", 1)[1], exc
else:
    raise AssertionError("a MAX without max.driver.CPU was taken")
""", tmp_path)
