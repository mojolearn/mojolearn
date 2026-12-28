# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The user-defined target of the Bayesian sampling family (lane nf-usermodels, 2026-12-01): MODEL_USER, a log
density the caller states as a program (usermodel/words.mojo), sampled by the same random-walk Metropolis, HMC and
NUTS bodies as the built-in models (bayes/samplers.mojo). The hook in bayes/models.mojo `model_logp_grad` calls
`user_logp_grad`; the gradient is the plan's reverse sweep (usermodel/eval.mojo).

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
from usermodel.words import UH_NIN, uh_in_size

comptime MODEL_USER = 5


@always_inline
def user_logp_grad(plan: F32P, scr: F32P, th: F32P, g: F32P) -> Float32:
    """THE log density of a user model at th (d words) and its gradient into g: the plan's one body. `plan` and `scr`
    are the view's pointers (bayes/models.mojo `ModelView`: never rebuilt from an Int in a kernel, which on Metal
    reads the wrong address space)."""
    return um_value_grad(plan, scr, th, g)


@always_inline
def _site_copy(dst: F32P, u: F32P, at: Int, draw: Int, size: Int):
    """Input t's `size` words (from u[at]) into its site array's row `draw`."""
    for j in range(size):  # the site's words
        dst[unsafe_offset=draw * size + j] = u[unsafe_offset=at + j]


@always_inline
def user_constrain(plan: F32P, u: F32P, draw: Int, s0: F32P, s1: F32P, s2: F32P, s3: F32P):
    """One draw's unknowns into the named sites: input t's word j of draw `draw` to s_t[draw * size_t + j] (each site
    array is (draws, size_t), C order). The words leave as the sampler moved them."""
    var n_in = um_header(plan, UH_NIN)
    var at = 0
    for t in range(n_in):  # the program's inputs (at most four)
        var size = um_header(plan, uh_in_size(t))
        # One call per site pointer (no conditional between two pointers, and no pointer rebuilt from an Int: in a
        # kernel that is an inttoptr into the generic address space, which Metal's AIR does not have; lane tfix3-a).
        if t == 0:
            _site_copy(s0, u, at, draw, size)
        elif t == 1:
            _site_copy(s1, u, at, draw, size)
        elif t == 2:
            _site_copy(s2, u, at, draw, size)
        else:
            _site_copy(s3, u, at, draw, size)
        at += size


def user_scratch_words(plan_addr: Int) -> Int:
    """The float32 words a chain's scratch holds for the plan at a HOST address (the door's stride)."""
    return um_scratch_words(fp(plan_addr))


def user_site_size(plan_addr: Int, t: Int) -> Int:
    """The word count of site t (0 when the program has fewer inputs) of the plan at a HOST address."""
    var plan = fp(plan_addr)
    if t >= um_header(plan, UH_NIN):
        return 0
    return um_header(plan, uh_in_size(t))
