# SPDX-License-Identifier: Apache-2.0
"""IVFIndex (IVF-Flat) at the Python boundary of the generated adapter: the returned arrays' shapes and dtypes, the
euclidean metric by name and by code, a short index's (m, k) outputs, every refusal by name and class, the export
and the numeric mode an index runs in.

Moved from the old package's test (audit parity-tests E, 2026-12-09): bindings/mojolearn/tests/test_ivf_boundary.py
at e8b04101e1^ (its arms SEARCH, EUCLIDEAN, SHORT, REFUSE, PROVENANCE, one test each here), inputs and expected
words as they were. The arithmetic, list layout, brute force at full probe, rooted metric, short-fill values and
repeat build are the native checks src/ivf/checks/ivf_check.mojo and src/checks/native_tests/ann_ivf_surface.mojo.
Not moved: `_NOT_YET` (the old package's table of named absences).

IVFIndex has GPU kernels only: on a CPU column every test skips by name.

PARALLEL PLAN: every test builds its own index on fixed seeded data; nothing is shared, so `pytest -n <cores>` splits
them.
"""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")


@pytest.fixture(autouse=True)
def _gpu_column():
    if ml.column().get("device") != "gpu":
        pytest.skip("IVFIndex has GPU kernels only; this column is %r" % ml.column().get("device"))


def _data(seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((1024, 8)).astype(np.float32), rng.standard_normal((32, 8)).astype(np.float32)


def test_ivf_search_outputs():
    x, q = _data()
    m = ml.IVFIndex(n_lists=8, n_probes=2, n_neighbors=5, random_state=1).fit(x)
    d, i = (np.asarray(a) for a in m.search(q))
    assert d.shape == (32, 5) and d.dtype == np.float32
    assert i.shape == (32, 5) and i.dtype == np.int32
    assert np.asarray(m.n_candidates_).shape == (32,)


def test_ivf_euclidean_by_name_and_code():
    x, q = _data()
    m = ml.IVFIndex(n_lists=8, n_probes=8, n_neighbors=5, metric="euclidean", random_state=1).fit(x)
    ed, ei = (np.asarray(a) for a in m.search(q))
    assert ed.shape == (32, 5) and ed.dtype == np.float32 and ei.dtype == np.int32
    coded = ml.IVFIndex(n_lists=8, n_probes=2, n_neighbors=5, metric=1, random_state=1).fit(x)
    assert np.asarray(coded.search(q)[0]).shape == (32, 5)


@pytest.mark.parametrize("metric", ["sqeuclidean", "euclidean"])
def test_ivf_short_index_publishes_m_by_k(metric):
    x, q = _data()
    small = np.ascontiguousarray(x[:16])
    m = ml.IVFIndex(n_lists=2, n_probes=2, n_neighbors=20, metric=metric, random_state=1).fit(small)
    d, i = (np.asarray(a) for a in m.search(q))
    assert d.shape == (32, 20) and i.shape == (32, 20)


@pytest.mark.parametrize("make,cls,words", [
    (lambda x, q: ml.IVFIndex(n_lists=4, n_probes=1, metric="cosine").fit(x).search(q), ValueError, "metric"),
    (lambda x, q: ml.IVFIndex(n_lists=4, n_probes=1, metric=7).fit(x).search(q), ValueError, "metric code"),
    (lambda x, q: ml.IVFIndex(n_lists=4, n_probes=1, metric=2).fit(x).search(q), ValueError, "metric codes"),
    (lambda x, q: ml.IVFIndex(n_lists=4.0, n_probes=1).fit(x).search(q), TypeError, "n_lists"),
    (lambda x, q: ml.IVFIndex(n_lists=4, n_probes=1).search(q), ValueError, "call fit"),
    (lambda x, q: ml.IVFIndex(n_lists=4, n_probes=1).fit(x).search(q[:, :4]), ValueError, "features"),
    (lambda x, q: ml.IVFIndex(n_lists=4, n_probes=5).fit(x).search(q), Exception, ""),
], ids=["cosine", "code7", "code2", "float_n_lists", "before_fit", "width", "probes_over_lists"])
def test_ivf_refusals(make, cls, words):
    x, q = _data()
    with pytest.raises(cls) as info:
        make(x, q)
    assert words in ml.core_text(info.value)


def test_ivf_provenance():
    assert hasattr(ml, "IVFIndex")
    assert ml.IVFIndex(n_lists=4, n_probes=1).numeric_mode_used() == ml.column()["numeric_mode"]
