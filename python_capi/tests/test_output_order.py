# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""order='F' of PolynomialFeatures and SplineTransformer: the memory order of the NumPy array transform and
fit_transform return (scikit-learn's parameter). The values do not depend on it; before, the array was row-major whatever
the parameter said. The core presents the order (capi/mojolearn_core.h MOJOLEARN_CALL_DST_ORDER)."""
import numpy as np
import pytest

import mojolearn_capi as mojolearn

X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
# 1, a, b, a^2, a b, b^2 of each row (a, b)
POLY = [[1, 1, 2, 1, 2, 4], [1, 3, 4, 9, 12, 16], [1, 5, 6, 25, 30, 36]]


@pytest.mark.parametrize("order", ["C", "F"])
def test_polynomial_features(order):
    model = mojolearn.PolynomialFeatures(degree=2, order=order)
    for out in (model.fit_transform(X), model.transform(X), model.transform(X)):
        assert out.flags.f_contiguous == (order == "F") and out.flags.c_contiguous == (order == "C")
        assert out.tolist() == POLY


def test_order_follows_set_params():
    model = mojolearn.PolynomialFeatures(degree=2).fit(X)
    assert model.transform(X).flags.c_contiguous
    model.set_params(order="F").fit(X)
    out = model.transform(X)
    assert out.flags.f_contiguous and out.tolist() == POLY


def test_spline_transformer():
    rows, columns = (mojolearn.SplineTransformer(n_knots=3, degree=1, order=o).fit(X).transform(X) for o in "CF")
    assert rows.flags.c_contiguous and columns.flags.f_contiguous
    assert rows.tolist() == columns.tolist()
