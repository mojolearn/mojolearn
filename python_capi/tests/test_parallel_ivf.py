# SPDX-License-Identifier: Apache-2.0
# oracle-invariant: mojolearn.DistributedIVFIndex
"""DistributedIVFIndex against the plain IVFIndex, through the shipped adapter over the C library.

`DistributedIVFIndex.from_index(index, devices=...)` gives every device its contiguous part of the index's stored
rows and every search merges the parts' candidates, so the answer is the index's own: distances and ids byte for
byte, and the index it was made from is left as it was. Moved from the old package's tests
(bindings/mojolearn/tests/test_distributed_ivf.py, last held at 838ad63a2e) by old-python-core r4 F (2026-12-08):
the same fixture and assertions. The plan's refusals (a repeated id, corrupt offsets) are checked natively in
checks/native_tests/parallel_plans_run.mojo unit 8; the old test built its corrupt index by setting private arrays,
which the adapter's fitted state does not take.

Devices come from MOJOLEARN_PAR_DEVICES (comma-separated indices, default "0"); set it to "0,1" on a two-GPU box
for the physical multi-device run. Independent tests, no shared state (pytest -n <cores>).
"""
import os

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi.parallel_ivf import DistributedIVFIndex  # noqa: E402

# audit adopt-py (round 8: three ImportError "building the index needs a GPU" on the CPU column): IVFIndex.fit is the
# GPU library's (the CPU library refuses it by design, as the byte-LM session); these run on a GPU column only
pytestmark = pytest.mark.skipif(ml.column()["device"] != "gpu",
                                reason="IVFIndex builds its index on a GPU; the CPU library refuses it by design")


def _devices():
    raw = os.environ.get("MOJOLEARN_PAR_DEVICES", "0")
    return [int(v) for v in raw.split(",") if v.strip()]


def _fitted(metric, rows=33, features=3):
    x = np.random.default_rng(rows + features).normal(size=(rows, features)).astype(np.float32)
    x[1] = x[0]  # a tie: the merge must order equal distances by the original id, as the plain index does
    return ml.IVFIndex(4, 4, 5, kmeans_n_iters=3, metric=metric).fit(x), x


@pytest.mark.parametrize("metric", ["sqeuclidean", "euclidean"])
def test_disjoint_storage_matches_the_plain_index(metric):
    index, x = _fitted(metric)
    before = np.asarray(index.list_data_).tobytes()
    expected = index.search(x[:7])
    with DistributedIVFIndex.from_index(index, devices=_devices()) as model:
        got = model.search(x[:7])
        assert len(got) == len(expected) == 2
        for g, e, name in zip(got, expected, ("distances", "indices")):
            g, e = np.asarray(g), np.asarray(e)
            assert g.shape == e.shape, (name, g.shape, e.shape)
            assert g.tobytes() == e.tobytes(), name
        assert np.asarray(index.list_data_).tobytes() == before, "from_index changed the index it was made from"
        assert list(np.asarray(model.devices).reshape(-1)) == _devices()


def test_a_closed_index_refuses_every_later_search():
    # the old test's closed refusal (bindings/mojolearn/tests/test_distributed_ivf.py: a search after the `with` block
    # is refused naming the closed model). The adapter ties the core's free to close() and refuses every later call
    # by name, before any C call (lane leftovers-tools, 2026-12-09: the invariant row's uncovered part)
    index, x = _fitted("sqeuclidean")
    with DistributedIVFIndex.from_index(index, devices=_devices()) as model:
        model.search(x[:2])
    with pytest.raises(RuntimeError, match="this DistributedIVFIndex has been closed"):  # the core's words (core12)
        model.search(x[:2])
    model.close()   # a second close is safe
    with pytest.raises(ValueError, match="closed"):
        model.search(x[:2])
    # the index it was made from is not closed with it
    assert len(index.search(x[:2])) == 2
