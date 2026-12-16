# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCVI'S CALLS INTO THE NEURAL STACK (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): the SCVI member
(autograd/scvi_member.mojo, the nnscvi unit) runs a whole fit and a whole inference method on the stack's programs. In
the single library these are the direct calls, inlined (@always_inline: the same code as before, no call added). A
split build stages capi/split/front/autograd/seam_nnrt_scvi.mojo over this file: the same names, each made through
the stack unit (capi/split/unit_nnrt.mojo, SEAM_NNRT_SCVI_FIT / SEAM_NNRT_SCVI_INFER), so the nnscvi unit compiles no
tape, session or kernel. COARSE: once per fit, once per inference call; the epochs, minibatches and chunks all run
inside, on the stack's side."""
from core.cast_in import CastIn
from core.scvi_types import ScviConfig, ScviFitOptions, ScviInferOptions, ScviFitResult, ScviCounts
from autograd.scvi_run import scvi_fit_run, scvi_infer_run


@always_inline
def seam_scvi_fit(cfg_ints: List[Int], cfg_floats: List[Float64], opt: ScviFitOptions, x: ScviCounts, batch: CastIn,
                  labels: CastIn, warm_addr: Int, warm_count: Int, curve: Int, val_curve: Int) raises -> ScviFitResult:
    """autograd/scvi_run.mojo `scvi_fit_run` (once per fit)."""
    return scvi_fit_run(cfg_ints, cfg_floats, opt, x, batch, labels, warm_addr, warm_count, curve, val_curve)


@always_inline
def seam_scvi_infer(cfg: ScviConfig, io: ScviInferOptions, x: ScviCounts, batch: CastIn, labels: CastIn,
                    params_addr: Int, dst: Int) raises:
    """autograd/scvi_run.mojo `scvi_infer_run` (once per inference call)."""
    scvi_infer_run(cfg, io, x, batch, labels, params_addr, dst)
