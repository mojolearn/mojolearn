# SPDX-License-Identifier: Apache-2.0
"""resample on a pandas DataFrame at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09): the frame arm
of the old package's bindings/mojolearn/tests/test_ne2_rounds_pointer_forms.py (last at e8b04101e1^). The index,
bootstrap and permutation batch invariants are native (src/checks/native_tests/core_ne2_rounds.mojo, whose docstring
leaves "the frame, sequence and dtype arms" to Python); the old RFE-inside-a-resident-scope test is gone with the
old package's `_arena_io.resident` scope.

Ported: a DataFrame of mixed integer, unsigned, float and bool columns resampled twice under one seed gives the same
rows. Names called: python_capi/mojolearn_capi/_generated_functions.py `resample` (FUNCTIONS['resample']).

PARALLEL PLAN: one independent test: `pytest -n <cores>`.
"""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")


def _frame(pd, n=120):
    return pd.DataFrame({
        "i8": np.arange(n, dtype=np.int8),
        "i32": np.arange(n, dtype=np.int32) * 3,
        "u16": np.arange(n, dtype=np.uint16),
        "f32": np.linspace(-1, 1, n, dtype=np.float32),
        "f64": np.linspace(0, 5, n),
        "b": (np.arange(n) % 3 == 0),
    })


def test_resample_frame_twice_is_the_same():
    pd = pytest.importorskip("pandas")
    df = _frame(pd, 60)
    a = np.asarray(ml.resample.resample(df, n_samples=30, random_state=1))
    b = np.asarray(ml.resample.resample(df, n_samples=30, random_state=1))
    assert np.array_equal(a, b)
