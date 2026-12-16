# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed requests shared by the device (pmx/device.mojo) and host (pmx/host.mojo) runs of the pharmacometric
diagnostics: no kernels and no Python here."""
from checks.numerics import _nd_div, _nd_inf

#: Status words of one run (one per PMX_ERR_* code of pmx/words.mojo).
comptime PMX_FLAGS = 8


struct PmxVpcArgs(Copyable, Movable):
    """The typed request of one `vpc` call (pmx/native_device.mojo unpacks the table words into it)."""
    var x: Int
    var y: Int
    var sim: Int
    var pred: Int
    var strata: Int
    var edges_in: Int
    var pi: Int
    var ci: Int
    var n: Int
    var n_rep: Int
    var n_strata: Int
    var n_bins: Int
    var n_pi: Int
    var n_ci: Int
    var explicit_edges: Bool
    var correct: Bool
    var mid_mode: Int
    var lower: Float32
    var lloq: Float32
    var uloq: Float32
    # outputs
    var edges_out: Int
    var count_out: Int
    var mid_out: Int
    var obs_q_out: Int
    var sim_q_out: Int
    var ci_q_out: Int
    var obs_blq_out: Int
    var blq_ci_out: Int
    var pred_bin_out: Int

    def __init__(out self):
        self.x = 0
        self.y = 0
        self.sim = 0
        self.pred = 0
        self.strata = 0
        self.edges_in = 0
        self.pi = 0
        self.ci = 0
        self.n = 0
        self.n_rep = 0
        self.n_strata = 1
        self.n_bins = 0
        self.n_pi = 0
        self.n_ci = 0
        self.explicit_edges = False
        self.correct = False
        self.mid_mode = 0
        self.lower = Float32(0)
        self.lloq = -_nd_inf()
        self.uloq = _nd_inf()
        self.edges_out = 0
        self.count_out = 0
        self.mid_out = 0
        self.obs_q_out = 0
        self.sim_q_out = 0
        self.ci_q_out = 0
        self.obs_blq_out = 0
        self.blq_ci_out = 0
        self.pred_bin_out = 0


def pmx_count_probs(n_bins: Int) -> List[Float32]:
    """k / n_bins, k = 0 .. n_bins: the equal-count bin edges' probabilities (one division each)."""
    var probs = List[Float32](capacity=n_bins + 1)
    for kk in range(n_bins + 1):  # driver-loop: over the bin edges (a parameter, not the data)
        probs.append(_nd_div(Float32(kk), Float32(n_bins)))
    return probs^
