# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): `mojolearn.resample` at the Python boundary as the old test_resample_boundary.py and
test_resample_surface.py checked it (bindings/mojolearn/tests/ at e8b04101e1^): `resample` returns NumPy indexing's
rows, dtypes and container types (strided, Fortran, text, list, pandas frames and extension cells, datetime64 and
timedelta64); permutation_test names a non-finite value by its pooled position; the bootstrap / permutation /
Monte Carlo result fields and their relations; every refusal with its class; the public module names. The host
relations (determinism, r_first slices of the bootstrap, p in (0, 1], the constant integrand) are
src/checks/native_tests/parity_resample.mojo and the function conformance replay. No reference is computed here: the
expected rows are NumPy / pandas indexing of the returned indices (selection, not arithmetic).

PARALLEL PLAN: independent tests (own inputs): `pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

rs = ml.resample


def _x(n=96, seed=0):
    return (np.random.default_rng(seed).random(n, dtype=np.float32) * 2.0 - 1.0).astype(np.float32)


def _rows(idx):
    return np.asarray(idx).astype(np.int64)


def _bits_same(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


# ---- test_resample_boundary.py


def test_permutation_refuses_nonfinite_in_second_sample_by_pooled_position():
    x, y = _x(10, 1), _x(10, 2)
    y[3] = np.nan
    with pytest.raises(Exception, match="position 13"):
        rs.permutation_test(x, y, n_resamples=50, random_state=0)


@pytest.mark.parametrize("make", [
    lambda: np.arange(600, dtype=np.int64).reshape(200, 3),
    lambda: np.arange(2400, dtype=np.float64).reshape(200, 3, 4),
    lambda: np.arange(1200, dtype=np.int16).reshape(400, 3)[::2],
    lambda: np.asfortranarray(np.arange(600, dtype=np.int32).reshape(200, 3)),
    lambda: np.array(["a%d" % i for i in range(200)]),
])
@pytest.mark.parametrize("replace", [True, False])
def test_resample_rows_equal_numpy_take(make, replace):
    x = make()
    out, idx = rs.resample(x, np.arange(len(x), dtype=np.int64), replace=replace, n_samples=150, random_state=11)
    assert np.array_equal(np.asarray(out), x[_rows(idx)])
    assert np.asarray(out).dtype == x.dtype


def test_resample_sequence_builds_list():
    seq = [("item", i) for i in range(50)]
    out, idx = rs.resample(seq, np.arange(50, dtype=np.int64), n_samples=40, random_state=2)
    assert type(out) is list
    rows = _rows(idx)
    assert out == [seq[int(r)] for r in rows]
    assert all(out[i] is seq[int(r)] for i, r in enumerate(rows))


def test_resample_frame_mixed_dtypes_equal_iloc():
    pd = pytest.importorskip("pandas")
    n = 120
    df = pd.DataFrame({"i8": np.arange(n, dtype=np.int8), "i32": np.arange(n, dtype=np.int32) * 3,
                       "u16": np.arange(n, dtype=np.uint16), "f32": np.linspace(-1, 1, n, dtype=np.float32),
                       "f64": np.linspace(0, 5, n), "b": (np.arange(n) % 3 == 0)})
    out, idx = rs.resample(df, np.arange(n, dtype=np.int64), n_samples=90, random_state=4)
    expect = df.iloc[_rows(idx)].to_numpy()
    got = np.asarray(out)
    assert got.dtype == expect.dtype and got.shape == expect.shape
    for g, e in zip(got.ravel(), expect.ravel()):
        assert type(g) is type(e) and g == e


def test_resample_tz_period_interval_cells():
    pd = pytest.importorskip("pandas")
    n = 40
    s_tz = pd.Series(pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"))
    s_tz.iloc[5] = pd.NaT
    s_td = pd.Series(pd.to_timedelta(np.arange(n), unit="s"))
    s_p = pd.Series(pd.period_range("2024-01", periods=n, freq="M"))
    s_p.iloc[7] = pd.NaT
    s_iv = pd.Series(pd.arrays.IntervalArray.from_breaks(np.arange(n + 1)))
    for s in (s_tz, s_td, s_p, s_iv):
        out, idx = rs.resample(s, np.arange(n, dtype=np.int64), n_samples=n, random_state=8, replace=False)
        expect = s.iloc[_rows(idx)].to_numpy(dtype=object)
        got = np.asarray(out)
        assert len(got) == n
        for g, e in zip(got, expect):
            assert (pd.isna(g) and pd.isna(e)) or g == e


@pytest.mark.parametrize("dtype", ["datetime64[s]", "timedelta64[ns]"])
def test_resample_datetime_and_timedelta_arrays_without_pandas(dtype):
    n = 12
    x = np.arange(n).astype(dtype)
    out, idx = rs.resample(x, np.arange(n, dtype=np.int64), n_samples=n, random_state=8, replace=False)
    assert np.asarray(out).dtype == x.dtype
    assert np.asarray(out).tobytes() == x[_rows(idx)].tobytes()


# ---- test_resample_surface.py (its arms)


def test_bootstrap_fields_and_relations():
    x = _x()
    b = rs.bootstrap(x, statistic="mean", n_resamples=128, random_state=3)
    d = np.asarray(b.distribution)
    assert d.shape == (128,) and np.asarray(b.sorted_distribution).shape == (128,)
    assert _bits_same(np.sort(d), np.asarray(b.sorted_distribution))
    lo, hi = b.confidence_interval
    assert lo <= b.point_estimate <= hi and 0 <= b.order_low <= b.order_high < 128
    assert b.standard_error > 0.0
    two = np.ascontiguousarray(np.stack([x, x * np.float32(0.5) + np.float32(0.1)], 1))
    for stat in ("std", "pearson", "diff_means"):
        r = rs.bootstrap(two, statistic=stat, n_resamples=32, random_state=1, method="basic")
        assert np.isfinite(r.point_estimate) and np.isfinite(np.asarray(r.distribution)).all(), stat
    q = rs.bootstrap(x, statistic="quantile", q_or_prop=0.25, n_resamples=32, random_state=1)
    t = rs.bootstrap(x, statistic="trimmed_mean", q_or_prop=0.1, n_resamples=32, random_state=1, alternative="less")
    assert np.isfinite(q.point_estimate) and np.isfinite(t.point_estimate)


def test_permutation_fields_and_r_first():
    x, y = _x(64, 0), (_x(48, 1) + np.float32(0.5)).astype(np.float32)
    p = rs.permutation_test(x, y, statistic="diff_means", n_resamples=128, random_state=3)
    assert np.asarray(p.null_distribution).shape == (128,)
    assert 0.0 < p.pvalue <= 1.0
    assert 0 <= p.count_less <= 128 and 0 <= p.count_greater <= 128
    whole = np.asarray(rs.permutation_test(x, y, n_resamples=64, random_state=3).null_distribution)
    part = np.asarray(rs.permutation_test(x, y, n_resamples=32, random_state=3, r_first=16).null_distribution)
    assert _bits_same(part, whole[16:48])
    g = rs.permutation_test(x, y, statistic="diff_means", n_resamples=32, random_state=3, alternative="greater")
    assert 0.0 < g.pvalue <= 1.0


def test_monte_carlo_fields_and_same_seed():
    c = rs.monte_carlo_integrate("const", [0.0, 0.0], [1.0, 2.0], 512, random_state=1)
    assert c.volume == 2.0 and c.mean == 1.0 and c.integral == 2.0 and c.closed_form == 2.0
    for f in ("sum", "product"):
        r = rs.monte_carlo_integrate(f, [0.0, 0.0], [1.0, 2.0], 4096, random_state=1)
        assert abs(r.integral - r.closed_form) < 0.05 * abs(r.closed_form), f
    a = rs.monte_carlo_integrate("sum", [0.0, 0.0], [1.0, 2.0], 4096, random_state=1)
    b = rs.monte_carlo_integrate("sum", [0.0, 0.0], [1.0, 2.0], 4096, random_state=1)
    if ml.column()["numeric_mode"] == "identical":
        assert a.integral == b.integral


@pytest.mark.parametrize("call,exc,words", [
    (lambda x: rs.bootstrap(x, method="BCa", statistic="quantile", q_or_prop=0.5, n_resamples=8), Exception, "BCa"),
    (lambda x: rs.bootstrap(x, statistic="median", n_resamples=8), ValueError, "statistic"),
    (lambda x: rs.bootstrap(x, alternative="both", n_resamples=8), ValueError, "alternative"),
    (lambda x: rs.bootstrap(np.zeros((2, 2, 2), np.float32), n_resamples=8), ValueError, "1-D or 2-D"),
    (lambda x: rs.bootstrap(x, n_resamples=0), Exception, ""),
    (lambda x: rs.bootstrap(x, statistic="pearson", n_resamples=8), Exception, ""),
    (lambda x: rs.bootstrap(np.where(np.arange(len(x)) == 7, np.float32("nan"), x), n_resamples=8), Exception, ""),
    (lambda x: rs.bootstrap(x, n_resamples=8, confidence_level=1.5), Exception, ""),
    (lambda x: rs.monte_carlo_integrate("cube", [0.0, 0.0], [1.0, 1.0], 8), ValueError, "integrand"),
    (lambda x: rs.monte_carlo_integrate("sum", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 8), ValueError, "2 values"),
    (lambda x: rs.monte_carlo_integrate("sum", [0.0, 0.0], [1.0, 1.0], 0), Exception, ""),
    (lambda x: rs.permutation_test(x, x, n_resamples=8.0), TypeError, "n_resamples"),
])
def test_refusals(call, exc, words):
    with pytest.raises(exc, match=words):
        call(_x(32))


def test_public_names():
    assert "resample" in ml.__all__ or hasattr(ml, "resample")
    for name in ("bootstrap", "permutation_test", "monte_carlo_integrate"):
        assert callable(getattr(rs, name))
