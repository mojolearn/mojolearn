# SPDX-License-Identifier: Apache-2.0
"""Lane verify-fix (2026-12-04) probe: the two causes reading could not settle on the CPU verify smoke of e548b8bab7.

Testing tool, never product execution. Run from an installed wheel (the CPU wheel is enough), each part in its own
process so a crash names its part:

    python -I tools/ops/verify_fix_probe.py rsf  > rsf.txt  2>&1; echo rc=$?
    python -I tools/ops/verify_fix_probe.py moe  > moe.txt  2>&1; echo rc=$?

rsf: RandomSurvivalForest.predict SIGSEGV in survx/rsf_host.mojo `rsf_predict_host` (lanes fn-survx-rsf,
generic-pickle-survx, generic-digest-survx; test_survx_rsf_boundary.py::test_refit_is_reproducible_and_cpu_matches).
Depth 4 predicted, max_depth=None crashed. For each fit the fitted node arrays are checked against the walk's
invariants BEFORE any predict (offsets [0, ..., nodes], monotone; every internal node's left child and left + 1 inside
its tree; colid in [0, d); curves nodes * 2 * slots words), printed, then predict runs (faulthandler on).

moe: MoEBlock's deepcopy answers differently from the original (generic-pickle-sequence) while its pickle copy does
not. Prints, for the original, the pickle copy and the deepcopy, every instance field's type and bytes digest, and the
digest_ and forward hash, so the field that differs is named.
"""
import faulthandler
import hashlib
import sys

import numpy as np

faulthandler.enable()


def _rsf_check(rsf, d):
    off = np.asarray(rsf._offsets).astype(np.int64)
    colid = np.asarray(rsf._colid).astype(np.int64)
    left = np.asarray(rsf._left).astype(np.int64)
    curves = np.asarray(rsf._curves)
    slots = int(rsf._slots)
    nodes = len(colid)
    problems = []
    if off[0] != 0 or off[-1] != nodes or np.any(np.diff(off) <= 0):
        problems.append(f"offsets {off.tolist()} vs nodes {nodes}")
    if len(left) != nodes or curves.size != nodes * 2 * slots:
        problems.append(f"sizes: left {len(left)} curves {curves.size} want {nodes} / {nodes * 2 * slots}")
    for t in range(len(off) - 1):
        lo, hi = int(off[t]), int(off[t + 1])
        size = hi - lo
        for node in range(size):
            child = int(left[lo + node])
            if child == -1:
                continue
            if child < 1 or child + 1 >= size:
                problems.append(f"tree {t} node {node}: left {child} outside the tree of {size} nodes")
            if not 0 <= int(colid[lo + node]) < d:
                problems.append(f"tree {t} node {node}: colid {int(colid[lo + node])} outside [0, {d})")
    print(f"  nodes {nodes} trees {len(off) - 1} slots {slots} problems {len(problems)}", flush=True)
    for p in problems[:20]:
        print("   ", p, flush=True)


def rsf():
    from mojolearn._survx_rsf import RandomSurvivalForest
    rng = np.random.default_rng(0)
    n = 80
    X = rng.standard_normal((n, 3)).astype(np.float32)
    y = np.zeros(n, dtype=[("event", "?"), ("time", "<f8")])
    y["time"] = np.round(1.0 + 9.0 * rng.random(n) / (1.5 + X[:, 0]), 1).clip(0.1)
    y["event"] = rng.random(n) < 0.7
    for kw in (dict(n_estimators=5, max_depth=4), dict(n_estimators=4, max_depth=6), dict(n_estimators=4),
               dict(n_estimators=4, bootstrap=False, max_features=None, min_samples_leaf=5),
               dict(n_estimators=4, max_leaf_nodes=6, max_features=2, max_samples=0.75)):
        print("fit", kw, flush=True)
        m = RandomSurvivalForest(n_bins=16, random_state=3, device="cpu", **kw).fit(X, y)
        _rsf_check(m, 3)
        print("  predict ...", flush=True)
        r = np.asarray(m.predict(X))
        print("  predict ok", hashlib.sha256(r.tobytes()).hexdigest()[:16], flush=True)


def _fields(obj):
    rows = {}
    for k, v in sorted(object.__getattribute__(obj, "__dict__").items()):
        try:
            b = np.ascontiguousarray(np.asarray(v)).tobytes() if not isinstance(v, (str, int, float, bool)) else repr(v).encode()
            rows[k] = f"{type(v).__name__} {hashlib.sha256(b).hexdigest()[:12]}"
        except Exception as exc:  # noqa: BLE001 -- the probe prints what it cannot hash
            rows[k] = f"{type(v).__name__} <{type(exc).__name__}>"
    return rows


def moe():
    import copy
    import pickle
    import mojolearn as ml
    x = np.ascontiguousarray(np.random.default_rng(1).standard_normal((64, 4)).astype(np.float32))
    est = ml.MoEBlock(hidden_size=4, intermediate_size=8, num_experts=4, top_k=2, random_state=0, device="cpu")
    pk = pickle.loads(pickle.dumps(est, protocol=pickle.HIGHEST_PROTOCOL))
    dc = copy.deepcopy(est)
    for name, m in (("original", est), ("pickle", pk), ("deepcopy", dc)):
        print(name, flush=True)
        for k, v in _fields(m).items():
            print(f"  {k:24s} {v}", flush=True)
    for name, m in (("original", est), ("pickle", pk), ("deepcopy", dc)):
        y = np.asarray(m.forward(x))
        print(name, "digest_", m.digest_[:16], "forward", hashlib.sha256(y.tobytes()).hexdigest()[:16], flush=True)


if __name__ == "__main__":
    {"rsf": rsf, "moe": moe}[sys.argv[1]]()
