# SPDX-License-Identifier: Apache-2.0
"""Diagnostic (r17 probes, 2026-12-01): does the x-cnn-trainer recipe on the `wide` fixture produce NaN
probabilities, and with which 32-bit words? Lane r17-session-cnn inferred vendor NaN words (NVIDIA 0x7fffffff,
Apple 0x7fc00000, AMD / x86 host 0xffc00000) from the record hashes alone; this counts them on one box.

    python -I tools/ops/cnn_wide_nan_probe.py <out_dir>

Fits the recipe of tools/identity_lanes/cnn.py `x-cnn-trainer` on device gpu and cpu (one process each) and
writes per device: the count of NaN words in predict_proba and m.losses_, a histogram of the NaN bit patterns,
and the first eight NaN positions. Testing tool on an installed wheel, not product execution.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

CHILD = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[2])
from identity_break import fixture
import mojolearn as ml
X, yc = fixture("wide")[0], fixture("wide")[1]
x = np.ascontiguousarray(X[:256, :16])
kw = dict(input_shape=(1, 4, 4), conv_channels=(4,), kernel_size=3, pool_size=2, learning_rate=0.05,
          momentum=0.9, weight_decay=1e-4, batch_size=64, max_iter=2, random_state=0)
dev = sys.argv[1]
try:
    m = ml.CNNClassifier(device=dev, **kw).fit(x, yc[:256])
except TypeError:
    m = ml.CNNClassifier(**kw).fit(x, yc[:256]) if dev == "default" else None
out = {"device": dev}
if m is None:
    out["error"] = "no device= argument"
else:
    def nan_words(a):
        a = np.ascontiguousarray(np.asarray(a))
        w = a.view(np.uint32 if a.dtype.itemsize == 4 else np.uint64).ravel()
        isn = np.isnan(a.ravel())
        hist = {}
        for v in w[isn]:
            hist[hex(int(v))] = hist.get(hex(int(v)), 0) + 1
        return {"dtype": str(a.dtype), "n": int(a.size), "nan": int(isn.sum()), "words": hist,
                "first": [int(i) for i in np.flatnonzero(isn)[:8]]}
    out["proba"] = nan_words(m.predict_proba(x))
    out["losses"] = nan_words(np.asarray(m.losses_))
    out["weights_nan"] = [int(np.isnan(np.asarray(w)).sum()) for w in m.weights()]
print(json.dumps(out))
'''


def one(dev, tools):
    r = subprocess.run([sys.executable, "-I", "-c", CHILD, dev, tools], capture_output=True, text=True,
                       timeout=1200)
    return dev, r.returncode, r.stdout.strip().splitlines()[-1:] or [""], r.stderr[-2000:]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    # independent units in parallel (one process per device)
    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(lambda d: one(d, tools), ["gpu", "cpu", "default"]))
    rows = {}
    for dev, rc, last, err in res:
        try:
            rows[dev] = json.loads(last[0])
        except Exception:
            rows[dev] = {"rc": rc, "stderr": err}
    with open(os.path.join(out, "cnn_wide_nan.json"), "w") as f:
        json.dump(rows, f, indent=1)
    for dev, r in rows.items():
        p = r.get("proba", {})
        print(f"cnn-wide {dev}: proba nan={p.get('nan')} of {p.get('n')} words={p.get('words')} "
              f"losses nan={r.get('losses', {}).get('nan')} weights_nan={r.get('weights_nan')} "
              f"{r.get('error') or r.get('stderr', '')[-300:]}")


if __name__ == "__main__":
    main()
