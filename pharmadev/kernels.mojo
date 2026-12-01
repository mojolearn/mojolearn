# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device kernels of the drug-development family (lane nf-pharmadev, 2026-12-01): one thread per unit of
pharmadev/units.mojo (a subject), each over its own span of one workspace buffer. Only the GPU binding imports this
file."""
from max.gpu import block_dim, block_idx, thread_idx
from pkpd.bodies import FPtr, IPtr
from pharmadev.units import pd_nca_unit


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def pd_nca_kernel(t: FPtr, c: FPtr, off: IPtr, dose: FPtr, dur: FPtr, ws: FPtr, dst: FPtr, ist: IPtr,
                  subjects: Int32, rows: Int32, auc_method: Int32, route: Int32, min_points: Int32,
                  allow_tmax: Int32, first_tmax: Int32, adj_factor: Float32):
    var s = _tid()
    if s < Int(subjects):
        pd_nca_unit(Int(auc_method), Int(route), Int(min_points), allow_tmax != Int32(0), first_tmax != Int32(0),
                    adj_factor, t, c, off, dose, dur, ws, dst, ist, Int(rows), Int(subjects), s)
