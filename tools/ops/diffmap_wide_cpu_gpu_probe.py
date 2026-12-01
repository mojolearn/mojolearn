# SPDX-License-Identifier: Apache-2.0
"""DiffusionMap on the generic `wide` affinity: the CPU route against the GPU route on ONE box (lane r17-cpu-side,
2026-12-01). At f2929bd12ddd check-generic-cluster, generic-attrs-cluster, generic-digest-cluster and
generic-pickle-cluster differ on `wide` with Apple = NVIDIA = AMD and the CPU column alone different; reading
spectral/host/spectral_oracle.mojo `host_spectral_diffmap_coo` against spectral/estimator.mojo
`spectral_diffmap_graph_host` found no arithmetic that differs, so this decides where it splits.

Run on a GPU box with the measured wheel installed (testing tool, not product execution):
    MOJOLEARN_IDENTITY_TRACE=$OUT/gpu_trace.txt python -I tools/ops/diffmap_wide_cpu_gpu_probe.py $OUT

It prints, for DiffusionMap (density step + Lanczos + Jacobi) and for SpectralEmbedding on the same affinity
(the same Lanczos + Jacobi with no density step), whether the CPU and GPU words agree and, when not, the first
differing eigenvalue and vector word with its ulp distance. DiffusionMap equal there and different in the
record points at the recipe input; SpectralEmbedding equal and DiffusionMap different points at the density /
K-Laplacian step (spectral/impl/preprocessing/detail/diffmap.mojo against host_spectral_diffmap_coo); both
different points at the shared solver (Lanczos clamps or the Jacobi's rotation words). The GPU trace
(`diffmap.L.vals`, per-step alpha/beta, per-restart Ritz values) is written to the trace file for the next step.
"""
import os
import sys

import numpy as np


def _affinity():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from identity_break import fixture  # the harness's own fixture builder (bytes equal to the record's)
    X = fixture("wide")[0]
    Xp = np.ascontiguousarray(np.abs(np.asarray(X[:64, :4], dtype=np.float32)))
    rows = Xp.shape[0]
    d = np.zeros((rows, rows), dtype=np.float32)
    for j in range(Xp.shape[1]):  # the recipe's fixed order (tools/identity_lanes/generic.py affinity())
        diff = (Xp[:, j][:, None] - Xp[:, j][None, :]).astype(np.float32)
        d = (d + diff * diff).astype(np.float32)
    one = np.float32(1.0)
    return np.ascontiguousarray((one / (one + d)).astype(np.float32))


def _first_diff(name, a, b):
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32)).ravel()
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float32)).ravel()
    if a.shape != b.shape:
        print(f"{name}: shapes differ {a.shape} {b.shape}")
        return
    ia, ib = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64)
    bad = np.nonzero(ia != ib)[0]
    if bad.size == 0:
        print(f"{name}: EQUAL ({a.size} words)")
        return
    k = int(bad[0])
    print(f"{name}: DIFFER at {bad.size} of {a.size} words; first index {k}: cpu {a[k]!r} gpu {b[k]!r} "
          f"ulp {abs(int(ia[k]) - int(ib[k]))}; max ulp {int(np.max(np.abs(ia[bad] - ib[bad])))}")


def main(out):
    os.makedirs(out, exist_ok=True)
    import mojolearn as ml
    from mojolearn._check_both import on_device
    A = _affinity()
    np.save(os.path.join(out, "affinity_wide.npy"), A)
    print("affinity: min", float(A.min()), "max offdiag", float((A - np.eye(64, dtype=np.float32)).max()),
          "exactly-one offdiag", int(((A == 1) & ~np.eye(64, dtype=bool)).sum()))
    for label, make, fields in (
        ("DiffusionMap", lambda: ml.manifold.DiffusionMap(), ("eigenvalues_", "embedding_")),
        ("SpectralEmbedding", lambda: ml.SpectralEmbedding(n_components=15, affinity="precomputed",
                                                           random_state=0), ("embedding_",)),
    ):
        try:
            gpu = on_device(make(), "gpu", fitted=False).fit(A)
            cpu = on_device(make(), "cpu", fitted=False).fit(A)
        except Exception as error:  # a testing probe: report and go on to the next estimator
            print(f"{label}: REFUSED {type(error).__name__}: {error}")
            continue
        for f in fields:
            if hasattr(gpu, f):
                np.save(os.path.join(out, f"{label}_{f}_gpu.npy"), np.asarray(getattr(gpu, f)))
                np.save(os.path.join(out, f"{label}_{f}_cpu.npy"), np.asarray(getattr(cpu, f)))
                _first_diff(f"{label}.{f}", getattr(cpu, f), getattr(gpu, f))
        print(f"{label}: digest cpu {cpu.digest_} gpu {gpu.digest_}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "diffmap_wide_probe")
