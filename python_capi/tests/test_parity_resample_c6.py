# SPDX-License-Identifier: Apache-2.0
"""mojolearn.resample options at the Python boundary, through the shipped adapter over the C library (audit
parity-tests E, chunk 6, 2026-12-09).

Moved from the old package's bindings/mojolearn/tests/test_resample_options.py (a script, last held at e8b04101e1^):
permutation_type='samples' against SciPy's p-values (stored: src/checks/native_tests/fixtures/parity_resample_c6/
reference.json, written by tools/oracle/gen_parity_resample_c6.py; Monte Carlo with other draws, the old 0.02), the
paired and sign-flip nulls of one spread, paired=True on two columns being another construction than paired=False,
the unpaired 'pearson' refusal, resample_indices and resample's invariants and refusals. The unpaired bootstrap's
construction (the one-sample map, the spread, the BCa interval) is native
(src/checks/native_tests/parity_resample_unpaired.mojo); the unpaired 'mean' and the 'pairings' refusals are in the C
conformance (function_conformance_f6a.json:93, function_conformance.json:47363). Independent tests (pytest -n <cores>).
"""
import json
import os
import statistics

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

rs = ml.resample

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "src", "checks",
                        "native_tests", "fixtures", "parity_resample_c6", "reference.json")


def _ref():
    if not os.path.exists(_FIXTURE):
        pytest.skip("run tools/oracle/gen_parity_resample_c6.py --write first")
    with open(_FIXTURE) as f:
        return json.load(f)


def _xy():
    rng = np.random.default_rng(11)
    x = rng.gamma(2.0, 1.0, 700).astype(np.float32)
    y = rng.normal(1.0, 2.0, 450).astype(np.float32)
    return x, y


def test_paired_true_on_two_columns_is_another_construction():
    x, y = _xy()
    unpaired = rs.bootstrap((x, y), statistic="diff_means", paired=False, n_resamples=3000, random_state=4)
    paired = rs.bootstrap(np.stack([x[:450], y], 1), statistic="diff_means", n_resamples=3000, random_state=4)
    assert np.asarray(paired.distribution).tobytes() != np.asarray(unpaired.distribution).tobytes()


@pytest.mark.parametrize("stat", ["mean", "pearson"])
def test_unpaired_refuses_a_one_sample_statistic_by_name(stat):
    x, y = _xy()
    with pytest.raises(ValueError):
        rs.bootstrap((x, y), statistic=stat, paired=False, n_resamples=16)


def test_samples_permutation_against_scipy():
    ref = _ref()
    a = np.asarray(ref["a"], dtype=np.float32)
    b = np.asarray(ref["b"], dtype=np.float32)
    d = np.asarray(ref["d"], dtype=np.float32)
    ours = rs.permutation_test(a, b, statistic="diff_means", permutation_type="samples", n_resamples=9999,
                               random_state=3)
    assert abs(ours.pvalue - ref["paired_pvalue"]) < 0.02
    assert abs(ours.statistic - ref["paired_statistic"]) < 1e-5
    ours1 = rs.permutation_test(d, statistic="mean", permutation_type="samples", n_resamples=9999, random_state=3)
    assert abs(ours1.pvalue - ref["flip_pvalue"]) < 0.02
    # the paired null and the sign-flip null of the differences have one spread (an invariant of the two routes)
    s = statistics.pstdev(float(v) for v in np.asarray(ours.null_distribution).ravel())
    s1 = statistics.pstdev(float(v) for v in np.asarray(ours1.null_distribution).ravel())
    assert abs(s - s1) < 0.05 * s1


def test_resample_indices_without_replacement_is_a_permutation_and_keeps_its_prefix():
    n = 5000
    i1 = np.asarray(rs.resample_indices(n, replace=False, random_state=1))
    assert sorted(i1.tolist()) == list(range(n))
    i2 = np.asarray(rs.resample_indices(n, 1200, replace=False, random_state=1))
    assert len(set(i2.tolist())) == 1200 and i2.tolist() == i1[:1200].tolist()


def test_resample_indices_with_replacement_stay_in_range():
    n = 5000
    i3 = np.asarray(rs.resample_indices(n, 20000, replace=True, random_state=1))
    assert i3.min() >= 0 and i3.max() < n and len(i3) == 20000
    counts = [0] * n
    for v in i3.tolist():  # driver-loop: over the drawn indices (the counts are the test's invariant)
        counts[v] += 1
    assert statistics.pstdev(counts) < 2.3  # Poisson(4): sd 2.0; the mean is exactly 20000 / 5000


def test_resample_gathers_every_array_by_the_same_rows():
    xa, ya = rs.resample(np.arange(10.0), list("abcdefghij"), random_state=4)
    assert [chr(ord("a") + int(v)) for v in xa] == list(ya)


@pytest.mark.parametrize("kw", [dict(stratify=[0] * 10), dict(sample_weight=[1.0] * 10),
                                dict(replace=False, n_samples=11)], ids=["stratify", "sample_weight", "n_samples"])
def test_resample_refusals(kw):
    with pytest.raises(Exception):
        rs.resample(np.arange(10.0), **kw)
