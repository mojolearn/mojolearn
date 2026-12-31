# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The arguments of a polynomial's call, one a variable, by place or by the variable's name: p(1, q1=x) (lane w1338)."""
import pytest

from mojolearn_capi import _runtime as rt


def test_every_variable_goes_to_its_place():
    x = [0, 1, 2]
    assert rt._by_place_or_name((1, x), {}, "q") == (1, x)
    assert rt._by_place_or_name((1,), {"q1": x}, "q") == (1, x)
    assert rt._by_place_or_name((), {"q1": x, "q0": 1}, "q") == (1, x)
    names = {"q%d" % k: k for k in reversed(range(11))}
    assert rt._by_place_or_name((), names, "q") == tuple(range(11))  # (by the number, not by the text)


@pytest.mark.parametrize("args, named, words", [
    ((1,), {"q0": 2}, "multiple values for argument 'q0'"),
    ((1,), {"q2": 2}, "missing a value for 'q1'"),
    ((), {"x": 2}, "unexpected keyword argument 'x'"),
    ((), {"q": 2}, "unexpected keyword argument 'q'"),
    ((), {"q00": 2}, "unexpected keyword argument 'q00'"),
])
def test_a_name_that_places_nothing_is_refused(args, named, words):
    with pytest.raises(TypeError, match=words):
        rt._by_place_or_name(args, named, "q")
