# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The model view of ONE chain (lane nf-usermodels, 2026-12-01): `plan_model_at` is bayes/samplers.mojo
`plan_model` for every built-in model, and for MODEL_USER points `b` at the chain's own scratch, which follows the
sampler's words in the chain's workspace: the door widens PL_STRIDE by the plan's 2 S scratch words
(bayes/usermodel_hooks.patch), so chain c's workspace is [w, w + stride) with the sampler's words first.

The drivers call it once per chain per launch (device: k_init, k_segment; host: the start and segment tasks), where
they called `plan_model`: one compare per chain and launch, nothing inside a loop (AGENTS.md "Care"). A built-in
model gets the view `plan_model` gives, word for word. Module state: none.
"""
from bayes.models import ModelView
from bayes.samplers import Plan, plan_model, workspace_stride
from bayes.usermodel_body import MODEL_USER


@always_inline
def plan_model_at(pl: Plan, a: Int, b: Int, w: Int) -> ModelView:
    """The model of a run for the chain whose workspace starts at address `w` (host or device)."""
    if pl.kind == MODEL_USER:
        var scratch = w + 4 * workspace_stride(pl.d, pl.depth)
        return ModelView(pl.kind, a, scratch, pl.n, pl.p, pl.d, pl.intercept, pl.s0, pl.s1, pl.s2)
    return plan_model(pl, a, b)
