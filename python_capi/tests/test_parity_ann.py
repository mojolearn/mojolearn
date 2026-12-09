# SPDX-License-Identifier: Apache-2.0
"""Every ANN-family public operation called TWICE in one process through the C library: the second call returns
the same bits as the first and does not hang (the regression: a device context made per call whose buffers outlived
it hung the second GPU call of a process).

Moved from the old package's test (audit parity-tests E, 2026-12-09): bindings/mojolearn/tests/test_x_ann_repeat.py
at e8b04101e1^ (same entries, data, parameters and hash). Not moved: its GPU-column-equals-host-column comparison,
which is the release's one verification (the core verify), not a development test. IVF-PQ's host-column two-fit
agreement is also the native check src/checks/native_tests/ann_ivfpq_host_filter.mojo.

The operations run in a subprocess with a timeout, so a hang fails the test instead of stalling the run. The
subprocess imports the very package this process imported (`ml.__name__`, on this process's sys.path).

PARALLEL PLAN: one subprocess; the operations inside it are deliberately sequential (the property tested is the
second call after the first in one process), so this file is one unit of `pytest -n <cores>`.
"""
import os
import subprocess
import sys

import pytest

import mojolearn_capi as ml

pytest.importorskip("numpy")

_SCRIPT = r'''
import hashlib
import importlib
import sys
import numpy as np
ml = importlib.import_module(sys.argv[1])

rng = np.random.default_rng(0)
X = rng.standard_normal((1024, 16)).astype(np.float32)
Q = rng.standard_normal((32, 16)).astype(np.float32)
keep = (np.arange(1024) % 3) != 0
cand = ((np.arange(32 * 16, dtype=np.int64).reshape(32, 16) * 7919 + 13) % 1024).astype(np.int32)
cand[:, 5] = -1


def calls():
    out = []
    pq = ml.IVFPQIndex(n_lists=8, n_probes=3, pq_dim=4, pq_bits=4, n_neighbors=5,
                       pq_kmeans_n_iters=5, random_state=3).fit(X)
    out += [pq.codes_, *pq.search(Q), *pq.search(Q, filter=keep)]
    sq = ml.IVFSQIndex(n_lists=8, n_probes=3, n_neighbors=5, random_state=3).fit(X)
    out += [sq.codes_, *sq.search(Q), *sq.search(Q, filter=keep)]
    rq = ml.IVFRaBitQIndex(n_lists=8, n_probes=3, n_neighbors=5, random_state=3).fit(X)
    out += [rq.codes_, *rq.search(Q), *rq.search(Q, filter=keep)]
    out += list(ml.refine(X, Q, cand, 5))
    cg = ml.CagraIndex(graph_degree=8, intermediate_graph_degree=16, n_neighbors=5, itopk_size=16,
                       n_seeds=8).fit(X[:512])
    out += [cg.graph_, *cg.search(Q)]
    ts = ml.TSNE(perplexity=5.0, max_iter=60, random_state=5).fit(X[:120])
    out += [ts.embedding_, np.float32(ts.kl_divergence_)]
    iv = ml.IVFIndex(n_lists=8, n_probes=3, n_neighbors=5, random_state=3).fit(X[:768])
    out += [*iv.search(Q), iv.n_candidates_]
    iv.extend(X[768:])
    out += [iv.list_indices_, *iv.search(Q)]
    h = hashlib.sha256()
    for a in out:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


first = calls()
second = calls()
print("FIRST", first)
print("SECOND", second)
assert first == second, "a second call in the same process moved the bits"
'''


def test_every_ann_entry_point_twice_in_one_process():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    proc = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _SCRIPT, ml.__name__], env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert any(line.startswith("SECOND") for line in proc.stdout.splitlines())
