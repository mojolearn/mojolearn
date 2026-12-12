# SPDX-License-Identifier: Apache-2.0
"""Python predict admission and retry at the C boundary. Tests run independently under pytest-xdist."""

import pytest

np = pytest.importorskip("numpy")
import mojolearn_capi as ml
from mojolearn_capi import _runtime as rt


def _regression():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float64)
    return ml.LinearRegression().fit(x, np.array([0., 1., 2., 3.])), x


def test_columns_are_packed_once_for_sizing_and_execution(monkeypatch):
    model, x = _regression()
    expected = model.predict(x)
    packed = []
    pack = rt._Named.c

    def count(named):
        if b"X.0" in named.keys:
            packed.append(tuple(named.keys))
        return pack(named)

    monkeypatch.setattr(rt._Named, "c", count)
    columns = rt._Columns((x[:, 0], x[:, 1]))
    np.testing.assert_array_equal(model.predict(columns), expected)
    assert packed == [(b"X.0", b"X.1")]


def test_array_keyword_sized_and_passed_to_a_result(monkeypatch):
    # Exercise the public method and its real array pack. Substitute a RESULT form to cover
    # branches whose choice depends on model state, without training a sequence network.
    model = ml.Sequential()
    called = []

    def size(*args):
        assert args[-2] == 1
        args[-1][7] = rt._W["CALL_FORM_RESULT"]
        return 0

    def call(*args):
        # (w10-python: mojolearn_member_call_named's handles argument is at 21, so the keyword array count is 22, its
        # keys 23 and the dst count 28; the indices were the entry's before `handles`, so the test read handles=None)
        assert args[22] == 1 and args[23][0] == b"lengths"
        assert args[28] == 0 and args[-1] is not None
        called.append(True)
        return 0

    monkeypatch.setattr(rt, "_member_call_form", size)
    monkeypatch.setattr(rt, "_member_call_named", call)
    model.predict(np.ones((2, 1), np.float32), lengths=np.array([2], np.int64))
    assert called == [True]


def test_cached_call_retries_only_a_prewrite_stale_form(monkeypatch):
    model, x = _regression()
    expected = model.predict(x)
    calls = []
    size, call = rt._member_call_form, rt._member_call_named

    def sized(*args):
        calls.append("size")
        return size(*args)

    def called(*args):
        calls.append("call")
        return call(*args)

    monkeypatch.setattr(rt, "_member_call_form", sized)
    monkeypatch.setattr(rt, "_member_call_named", called)
    np.testing.assert_array_equal(model.predict(x), expected)
    assert calls == ["call"]

    # A larger stale buffer is safe even if the guard regresses. The real core must
    # refuse its destination, the adapter must size again, and one retry must succeed.
    calls.clear()
    _, form = next(iter(model.__dict__["_forms"].values()))
    form[0] += 1
    form[4] += 1
    form[9] += 1
    np.testing.assert_array_equal(model.predict(x), expected)
    assert calls == ["call", "size", "call"]

    def refused(*args):
        calls.append("call")
        return 1

    monkeypatch.setattr(rt, "_member_call_named", refused)
    monkeypatch.setattr(rt, "_text_of_error", lambda *args: rt._python_words("ValueError: input refused"))
    calls.clear()
    with pytest.raises(ValueError, match="input refused"):
        model.predict(x)
    assert calls == ["call"]
