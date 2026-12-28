# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Monte Carlo operation's request (resample/resample_native.mojo operation 5), read and refused once a call: one
body for both columns (lane w1078, 2026-12-28); each column hands the words to its own run."""
from core.hostptr import f64_ptr, read_f32
from resample.resample_statistics import MC_DIMS


struct MonteCarloRequest(Movable):
    """addrs [lower, upper, scalars_out], params [f_id, n_samples, seed, i_first]."""

    var f_id: Int
    var n_samples: Int
    var seed: UInt64
    var i_first: Int
    var lower: List[Float32]
    var upper: List[Float32]
    var scalars_out: MutPointer[Float64, MutUntrackedOrigin]

    def __init__(out self, a: List[Int], p: List[Int], f: List[Float64]) raises:
        if len(a) != 3:
            raise Error(
                "monte_carlo_integrate: addrs must contain 3 addresses (lower,"
                + " upper, scalars_out), got "
                + String(len(a))
            )
        if len(p) != 4 or len(f) != 0:
            raise Error(
                "monte_carlo_integrate: params must contain 4 values (f_id,"
                + " n_samples, seed, i_first), got "
                + String(len(p) + len(f))
            )
        self.f_id = p[0]
        self.n_samples = p[1]
        self.seed = UInt64(p[2])
        self.i_first = p[3]
        self.lower = read_f32(a[0], MC_DIMS)
        self.upper = read_f32(a[1], MC_DIMS)
        self.scalars_out = f64_ptr(a[2])
