# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MCMC.run's admission checks and its init-point copy on typed words (lane typed-core-L9, wave 6): the loops over
data values bindings/bayes_mcmc_door.mojo ran in its UNPACK, MOVED UNCHANGED here (the same loops, the same refusal
words, at the same points of the door). Python-free: addresses and counts only.

    bayes_check_labels(y, n)              LogisticRegressionModel: every label 0 or 1
    bayes_check_sigma(s, nj)              HierarchicalNormalModel: every standard error positive
    bayes_init_points(ip, d, chains, one) init_params as the call's chains x d words (one point to every chain, or
                                          one per chain)
"""


def bayes_check_labels(y_address: Int, n: Int) raises:
    """Every float32 label at `y_address` is 0 or 1."""
    var yp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y_address)
    for i in range(n):  # admission: every label 0 or 1
        if yp[unsafe_offset=i] != Float32(0.0) and yp[unsafe_offset=i] != Float32(1.0):
            raise Error("ValueError: LogisticRegressionModel: y must hold 0 and 1 (or False and True)")


def bayes_check_sigma(s_address: Int, nj: Int) raises:
    """Every float32 standard error at `s_address` is positive (NaN refused)."""
    var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=s_address)
    for j in range(nj):  # admission: every standard error positive
        if not (sp[unsafe_offset=j] > Float32(0.0)):
            raise Error("ValueError: HierarchicalNormalModel: sigma must be positive")


def bayes_init_points(ip_address: Int, d: Int, chains: Int, one_point: Bool) -> List[Float32]:
    """The chains x d init words: the one point (d words) given to every chain, or the chains x d words copied once."""
    var ip = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ip_address)
    var init_list = List[Float32](length=chains * d, fill=Float32(0.0))
    if one_point:
        for c in range(chains):  # admission: the one point given to every chain
            for i in range(d):
                init_list[c * d + i] = ip[unsafe_offset=i]
    else:
        for i in range(chains * d):  # admission: one copy into the call's own words
            init_list[i] = ip[unsafe_offset=i]
    return init_list^
