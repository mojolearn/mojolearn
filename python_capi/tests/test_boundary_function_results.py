# SPDX-License-Identifier: Apache-2.0
"""What module functions return in Python, and the Python values they refuse (lane mrun-py, 2026-12-09; AGENTS.md
part 5: returned objects and dtypes, hooks never invoked, buffer admission are Python's).

  * a complex FFT answer is a complex64 ndarray for complex64 input: copy / deepcopy / pickle keep its bytes, .real /
    .imag are float32; a strided complex64 view is read as its logical values;
  * linprog answers an OptimizeResult: a dict with attribute access to the same objects, x float64, nit a Python int;
  * solve_qp answers a QPResult (x float32 (n,), y (m,), info a QPInfo) and leaves the caller's P and q;
  * a portfolio answer is a PortfolioResult object; a KS or Mann-Whitney answer unpacks as (statistic, pvalue) and
    reads them by name;
  * a Python callable given as an objective, a budget or a detrend is refused and never called.

Successor rows: checks-fn 33, 43, 244, 247, 253, 254, 258, 353, 355, 473, 684, oR541, oR548. Literals are the
documented problems' inputs; every answer compared is the library's own.

PARALLEL PLAN: independent tests (`pytest -n <cores>`)."""
import copy
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _poison(calls):
    def fail(*args, **kwargs):
        calls.append(args)
        raise AssertionError("Python callback executed")
    return fail


# ---- the FFT's complex answer (checks-fn 33, 43)


def test_a_complex_fft_answer_behaves_as_a_numpy_complex64_array():
    a = (np.arange(8, dtype=np.float32) + 1j * np.arange(8, 0, -1, dtype=np.float32)).astype(np.complex64)
    out = ml.fft.fft(a)
    assert isinstance(out, np.ndarray) and out.dtype == np.complex64 and out.shape == (8,)
    assert out.nbytes == 64
    for twin in (copy.copy(out), copy.deepcopy(out), pickle.loads(pickle.dumps(out))):
        assert twin.dtype == np.complex64 and twin.tobytes() == out.tobytes()
    assert out.real.dtype == np.float32 and out.imag.dtype == np.float32


def test_a_strided_complex64_view_is_read_as_its_logical_values():
    whole = (np.arange(16, dtype=np.float32) - 1j * np.arange(16, dtype=np.float32)).astype(np.complex64)
    view = whole[::2]
    assert not view.flags["C_CONTIGUOUS"]
    assert ml.fft.fft(view).tobytes() == ml.fft.fft(np.ascontiguousarray(view)).tobytes()


# ---- optimize (checks-fn 244, 247, 253, 254, 258)


def test_linprog_answers_an_optimize_result_dict_with_attribute_access():
    res = ml.optimize.linprog([-1.0, -2.0], A_ub=[[1.0, 1.0]], b_ub=[4.0], bounds=[(0, 3), (0, 3)])
    assert isinstance(res, dict) and type(res).__name__ == "OptimizeResult"
    assert res["x"] is res.x
    assert np.asarray(res.x).dtype == np.float64 and np.asarray(res.x).shape == (2,)
    assert type(res.nit) is int
    assert isinstance(res.message, str)


def test_solve_qp_answers_its_result_objects_and_leaves_the_inputs():
    P = np.array([[4.0, 1.0], [1.0, 2.0]], dtype=np.float32)
    q = np.array([1.0, 1.0], dtype=np.float32)
    A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    l = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u = np.array([1.0, 0.7, 0.7], dtype=np.float32)
    keep = [a.tobytes() for a in (P, q, A, l, u)]
    res = ml.optimize.solve_qp(P, q, A, l, u)
    assert type(res).__name__ == "QPResult" and type(res.info).__name__ == "QPInfo"
    assert np.asarray(res.x).dtype == np.float32 and np.asarray(res.x).shape == (2,)
    assert np.asarray(res.y).shape == (3,)
    assert isinstance(res.info.status, str)
    assert [a.tobytes() for a in (P, q, A, l, u)] == keep


def _is_digest(text):
    return isinstance(text, str) and len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def test_optimize_results_carry_the_core_s_digests():
    # lane core11 item 2: digest_ / training_digest_ are the core's TEXT outputs, read as fields of the result class
    res = ml.optimize.linprog([-1.0, -2.0], A_ub=[[1.0, 1.0]], b_ub=[4.0], bounds=[(0, 3), (0, 3)])
    assert _is_digest(res.digest_) and _is_digest(res.training_digest_) and res["digest_"] is res.digest_
    P = np.array([[4.0, 1.0], [1.0, 2.0]], dtype=np.float32)
    A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    qp = ml.optimize.solve_qp(P, np.ones(2, np.float32), A, np.array([1.0, 0.0, 0.0], np.float32),
                              np.array([1.0, 0.7, 0.7], np.float32))
    assert _is_digest(qp.digest_) and _is_digest(qp.training_digest_)
    assert _is_digest(qp.info.digest_) and _is_digest(qp.info.training_digest_)


def test_a_none_item_of_an_array_list_is_refused_by_the_core_in_its_words():
    # lane core11 R7: the None item travels as no array (NULL data); the core refuses it in the list's words
    with pytest.raises(ValueError, match="detail coefficient of None"):
        ml.signal.waverec([np.ones(4), None], "haar")


def test_solve_qp_refuses_a_list_of_text():
    P = np.eye(2, dtype=np.float32)
    with pytest.raises((TypeError, ValueError)):
        ml.optimize.solve_qp(P, ["a", "b"])


def test_minimize_refuses_a_python_callable_without_calling_it():
    calls = []
    with pytest.raises(TypeError):
        ml.optimize.minimize(_poison(calls), np.zeros(2, dtype=np.float32))
    assert calls == []


def test_a_user_objective_of_a_callable_is_refused_without_calling_it():
    calls = []
    # (w10-python: UserObjective holds its argument and minimize reads it, the schema's stage "fit" and the old class's
    # `self.program = program` (e8b04101e1^ bindings/mojolearn/_optimize_usermodel.py); the callable is refused there,
    # never called. The expectation of a refusal at construction was no behaviour the class had)
    with pytest.raises(TypeError):
        ml.optimize.minimize(ml.UserObjective(_poison(calls)), np.zeros(2, dtype=np.float32))
    assert calls == []


# ---- portfolio, statistics, signal (checks-fn 353, 355, 473, 684, oR541, oR548)

_COV = np.array([[0.04, 0.006], [0.006, 0.09]], dtype=np.float32)


def test_a_portfolio_answer_is_a_result_object():
    res = ml.portfolio.min_variance(_COV)
    assert type(res).__name__ == "PortfolioResult"
    weights = np.asarray(res.weights)
    assert weights.shape == (2,) and weights.dtype == np.float32


def test_a_callable_budget_is_refused_without_calling_it():
    calls = []
    with pytest.raises(TypeError):
        ml.portfolio.min_variance(_COV, budget=_poison(calls))
    assert calls == []


@pytest.mark.parametrize("name", ["ks_2samp", "mannwhitneyu"])
def test_a_test_result_unpacks_and_reads_by_name(name):
    x = np.array([0.1, 0.5, 0.9, 1.3, 2.0, 2.2], dtype=np.float32)
    y = np.array([0.3, 1.1, 1.9, 2.5, 3.0, 3.4], dtype=np.float32)
    res = getattr(ml, name)(x, y)
    statistic, pvalue = res
    assert statistic == res.statistic and pvalue == res.pvalue
    assert isinstance(res.statistic, float) and isinstance(res.pvalue, float)
    if hasattr(res, "_asdict"):
        assert list(res._asdict())[:2] == ["statistic", "pvalue"]


def test_welch_refuses_a_callable_detrend_without_calling_it():
    calls = []
    with pytest.raises(TypeError):
        ml.signal.welch(np.arange(64, dtype=np.float32), detrend=_poison(calls))
    assert calls == []
