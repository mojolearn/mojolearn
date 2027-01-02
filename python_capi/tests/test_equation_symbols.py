# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The names of an equation system as Python objects: their operators write the text that the core reads, and nothing else."""
import pytest

from mojolearn_capi import _runtime as rt


def test_operators_write_the_text_of_an_equation():
    x, v, m, k = (rt._Symbol(name) for name in ("x", "v", "m", "k"))
    assert str(rt._rate_of(x) == v) == "D(x) == v"
    assert str(m * rt._rate_of(v) == -k * x - 2 * v) == "(m * D(v)) == (((-k) * x) - (2.0 * v))"
    assert str(x ** -1 + 1 / v) == "((x ** (-1.0)) + (1.0 / v))"
    assert str((x - 1).exp() == abs(+v)) == "exp((x - 1.0)) == abs(v)"
    assert str(x.minimum(3) == x.maximum(v)) == "minimum(x, 3.0) == maximum(x, v)"


def test_a_call_takes_equations_one_behind_another_or_in_a_list():
    x = rt._Symbol("x")
    assert rt._statements((x == 1, "D(x) == v")) == ["x == 1.0", "D(x) == v"]
    assert rt._statements(([x == 1, "D(x) == v"],)) == ["x == 1.0", "D(x) == v"]
    assert rt._statements(("x == 1",)) == ["x == 1"]


def test_an_equation_has_no_truth_value():
    x = rt._Symbol("x")
    with pytest.raises(TypeError, match="hand x == 1.0 to EquationSystem.equations"):
        if x == 1:
            pass
    assert len({x, rt._Symbol("y")}) == 2
