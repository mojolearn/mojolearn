# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The model view of ONE chain (lane nf-usermodels, 2026-12-01): `plan_model_at` is bayes/samplers.mojo
`plan_model` for every built-in model, and for MODEL_USER points `b` at the chain's own scratch, which follows the
sampler's words in the chain's workspace: the request widens PL_STRIDE by the plan's 2 S scratch words
(bayes/bayes_member.mojo, `user_scratch_words`), so chain c's workspace is [w, w + stride) with the sampler's words first.

The drivers call it once per chain per launch (device: k_init, k_segment; host: the start and segment tasks), where
they called `plan_model`: one compare per chain and launch, nothing inside a loop (AGENTS.md "Care"). A built-in
model gets the view `plan_model` gives, word for word. Module state: none.
"""
from bayes.common import F32P
from bayes.models import ModelView, model_ptr
from bayes.samplers import Plan, plan_model, workspace_stride
from bayes.usermodel_body import MODEL_USER


@always_inline
def plan_model_at(pl: Plan, a: F32P, b: F32P, w: F32P) -> ModelView:
    """The model of a run for the chain whose workspace starts at `w` (host or device). Pointers throughout: the
    scratch is `w` plus the sampler's words, pointer arithmetic that keeps a kernel argument's device address space
    (an Int address rebuilt into a pointer does not, on Metal: bayes/models.mojo `ModelView`)."""
    if pl.kind == MODEL_USER:
        var scratch = w.unsafe_offset(workspace_stride(pl.d, pl.depth, pl.dense))
        return ModelView(pl.kind, model_ptr(a), model_ptr(scratch), pl.n, pl.p, pl.d, pl.intercept, pl.s0, pl.s1,
                         pl.s2)
    return plan_model(pl, a, b)
