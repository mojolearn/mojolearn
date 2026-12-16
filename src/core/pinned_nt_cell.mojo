# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pinned NT GEMM cell, one body for every column (lane one-body-2, 2026-12-02).

    acc = 0
    for p in 0..k-1:  acc = rtf(ftz(x[x_off + p]) * ftz(y[y_off + p]) + acc)
    z = ftz(0 + ftz(acc))

`rtf` is the contract's round-then-flush step `ftz(fma_rn(a, b, acc))`, spelled `rtf_mul_add`
(`checks/rtf_seam.mojo`). That is the ONE rule: the host's `ftz(identical_mul_add(...))` was the same step on a CPU
(a CPU FMA rounds before the software flush), and the Apple GPU's flush-before-round FMA is repaired inside
`rtf_fix` (compiled for the Apple GPU only, so the host and NVIDIA / AMD columns compile the unchanged spelling).
The final `0 + acc` turns a `-0.0` accumulator into `+0.0`.

Callers: `core/gemm.mojo::pinned_gemm_nt_kernel` (x, y), `core/gram_multi_gpu.mojo::pinned_gemm_nt_gram_kernel`
(x, x; also its row-sharded owners) and the host column `core/classical_host_predict.mojo::host_pinned_cell_ptr`
(every `host_gemm_nt*` entry, the GLM gram included). Nothing here imports a GPU module.
"""
from checks.numerics import ftz
from checks.rtf_seam import rtf_mul_add


@always_inline
def pinned_nt_cell[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Float32, xo], x_off: Int, y: MutPointer[Float32, yo], y_off: Int, k: Int,
) -> Float32:
    """One cell `z[i, j]` of `x[m x k] . y[n x k]^T`: `x_off = i * k`, `y_off = j * k`, `p` ascending."""
    var acc = Float32(0.0)
    for p in range(k):
        acc = rtf_mul_add(ftz(x.unsafe_load(x_off + p)), ftz(y.unsafe_load(y_off + p)), acc)
    return ftz(Float32(0.0) + ftz(acc))
