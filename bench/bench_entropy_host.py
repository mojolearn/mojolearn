#!/usr/bin/env python3
"""Large-label host entropy benchmark (the public `mojolearn.metrics.entropy`
on the CPU; the host image's old `entropy(address, [rows, min, max])` export
was removed in wave 4f)."""
import argparse
import hashlib
import json
import resource
import time

import numpy as np

from mojolearn import metrics

parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=10_000_000)
parser.add_argument("--repeats", type=int, default=7)
args = parser.parse_args()
rng = np.random.default_rng(20260920)
labels = rng.integers(0, 64, size=args.rows, dtype=np.int32)
h = hashlib.sha256()
h.update(memoryview(labels).cast("B"))
times, values = [], []
for _ in range(args.repeats):
    start = time.perf_counter()
    values.append(float(metrics.entropy(labels, device="cpu")))
    times.append(time.perf_counter() - start)
errors = []
# The refusals the old export was probed with, through the public call: no
# rows, and labels that do not fit in int32.
for refused in (labels[:0], np.array([0, 2**40], dtype=np.int64)):
    try:
        metrics.entropy(refused, device="cpu")
    except Exception as exc:
        errors.append(str(exc))
print(json.dumps({"rows": args.rows, "seed": 20260920,
                  "input_sha256": h.hexdigest(), "seconds": times,
                  "values": values, "errors": errors,
                  "maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
