# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The word layout of the pharmacometrics operations table ("mojolearn.pmx.v1"), shared by the device image
(pmx/native_device.mojo) and the host image (pmx/native_host.mojo): the count checks and the unpacking of the
table's addresses, integer words and Float64 scalars into typed requests. No kernels, no Python.

    op  operation        addresses                                         ints                                  floats
    0   draws            omega, sigma, eta_out, eps_out                    k, m, n_subjects, n_obs, n_rep, seed
    1   strata           codes                                             n                                     -> n_strata, -1 negative
    2   vpc              x, y, sim, pred, strata, edges_in, pi, ci,        n, n_rep, n_strata, n_bins, n_pi,     lower, lloq,
                         edges, count, bin_mid, obs_q, sim_q, ci_q,        n_ci, explicit_edges, pred_corr,      uloq
                         obs_blq, blq_ci, pred_bin (outputs)               bin_mid mode
    3   npde             y, sim, ids, pd, pde, npd, npde, tests            n, n_sim, method                      lloq
    4   numeric mode     (none)                                            (none)                                -> NUMERIC_* code

Every operation but 1 and 4 returns 0 or a PMX_ERR_* code of pmx/words.mojo; the door raises its text.
A null output address is refused here (the door always allocates every output).
"""
from pmx.request import PmxVpcArgs

comptime PMX_NATIVE_ABI_NAME = "mojolearn.pmx.v1"
comptime PMX_NATIVE_OPERATION_COUNT = 5
comptime PMX_OP_DRAWS = 0
comptime PMX_OP_STRATA = 1
comptime PMX_OP_VPC = 2
comptime PMX_OP_NPDE = 3
comptime PMX_OP_NUMERIC_MODE = 4
#: The most Float64 scalars one call carries (vpc's three).
comptime PMX_NATIVE_MAX_FLOATS = 3


def pmx_counts(name: String, a: List[Int], na: Int, p: List[Int], np: Int, f: List[Float64], nf: Int) raises:
    if len(a) != na or len(p) != np or len(f) != nf:
        raise Error("pmx native ABI: " + name + " takes " + String(na) + " addresses, " + String(np)
                    + " integer words and " + String(nf) + " scalars, got " + String(len(a)) + ", "
                    + String(len(p)) + " and " + String(len(f)))


def pmx_vpc_request(a: List[Int], p: List[Int], f: List[Float64]) raises -> PmxVpcArgs:
    pmx_counts("vpc", a, 17, p, 9, f, 3)
    var r = PmxVpcArgs()
    r.x = a[0]
    r.y = a[1]
    r.sim = a[2]
    r.pred = a[3]
    r.strata = a[4]
    r.edges_in = a[5]
    r.pi = a[6]
    r.ci = a[7]
    r.edges_out = a[8]
    r.count_out = a[9]
    r.mid_out = a[10]
    r.obs_q_out = a[11]
    r.sim_q_out = a[12]
    r.ci_q_out = a[13]
    r.obs_blq_out = a[14]
    r.blq_ci_out = a[15]
    r.pred_bin_out = a[16]
    r.n = p[0]
    r.n_rep = p[1]
    r.n_strata = p[2]
    r.n_bins = p[3]
    r.n_pi = p[4]
    r.n_ci = p[5]
    r.explicit_edges = p[6] != 0
    r.correct = p[7] != 0
    r.mid_mode = p[8]
    r.lower = Float32(f[0])
    r.lloq = Float32(f[1])
    r.uloq = Float32(f[2])
    if r.n < 1 or r.n_rep < 1 or r.n_strata < 1 or r.n_bins < 1 or r.n_pi < 1 or r.n_ci < 1:
        raise Error("pmx native ABI: vpc sizes must be positive")
    for i in range(8, 17):  # small-loop(over the fixed output addresses)
        if a[i] == 0:
            raise Error("pmx native ABI: vpc output " + String(i) + " is null")
    return r^
