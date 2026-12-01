# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The user-defined target of the Bayesian sampling family (lane nf-usermodels, 2026-12-01): MODEL_USER, a log
density the caller states as a program (usermodel/words.mojo), sampled by the same random-walk Metropolis, HMC and
NUTS bodies as the built-in models (bayes/samplers.mojo). The hook in bayes/models.mojo `model_logp_grad` calls
`user_logp_grad` (bayes/usermodel_hooks.patch); the gradient is the plan's reverse sweep (usermodel/eval.mojo).

THE MODEL'S WORDS (bayes/models.mojo `ModelView`; the plan words PL_N and PL_P of bayes/samplers.mojo):
    kind   MODEL_USER
    a      the address of the plan (host words, or its one device copy)
    b      the address of THIS chain's scratch: 2 S float32 words after the sampler's own words in the chain's
           workspace (bayes/usermodel_view.mojo `plan_model_at`), so one chain's evaluations never touch another's
    n      the plan's word count (the words uploaded for `a`)
    p, d   the unknowns' word count (the sum of the program's inputs)
The program's inputs are the model's named sites, in order (at most four); the draws of site t are its words, as
the sampler moves them (the program states the density on the unconstrained space: a scale written as its log adds
its log-Jacobian in the program). Module state: none.
"""
from bayes.common import F32P, fp
from usermodel.eval import um_value_grad, um_header, um_scratch_words
from usermodel.words import UH_NIN, UH_IN_SIZE

comptime MODEL_USER = 5


@always_inline
def user_logp_grad(plan_addr: Int, scr_addr: Int, th: F32P, g: F32P) -> Float32:
    """THE log density of a user model at th (d words) and its gradient into g: the plan's one body."""
    return um_value_grad(fp(plan_addr), fp(scr_addr), th, g)


@always_inline
def user_constrain(plan_addr: Int, u: F32P, draw: Int, s0: F32P, s1: F32P, s2: F32P, s3: F32P):
    """One draw's unknowns into the named sites: input t's word j of draw `draw` to s_t[draw * size_t + j] (each site
    array is (draws, size_t), C order). The words leave as the sampler moved them."""
    var plan = fp(plan_addr)
    var n_in = um_header(plan, UH_NIN)
    var at = 0
    for t in range(n_in):  # the program's inputs (at most four)
        var size = um_header(plan, UH_IN_SIZE + t)
        # the address is chosen as an Int, then one pointer is made (no conditional between two pointers)
        var addr: Int
        if t == 0:
            addr = Int(s0)
        elif t == 1:
            addr = Int(s1)
        elif t == 2:
            addr = Int(s2)
        else:
            addr = Int(s3)
        var dst = fp(addr)
        for j in range(size):  # the site's words
            dst[draw * size + j] = u[at + j]
        at += size


def user_scratch_words(plan_addr: Int) -> Int:
    """The float32 words a chain's scratch holds for the plan at a HOST address (the door's stride)."""
    return um_scratch_words(fp(plan_addr))


def user_site_size(plan_addr: Int, t: Int) -> Int:
    """The word count of site t (0 when the program has fewer inputs) of the plan at a HOST address."""
    var plan = fp(plan_addr)
    if t >= um_header(plan, UH_NIN):
        return 0
    return um_header(plan, UH_IN_SIZE + t)
