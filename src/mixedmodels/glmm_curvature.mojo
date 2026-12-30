# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The gradient and the Hessian of MixedGLM's Laplace objective in (beta, theta) at a fit's answer, on the host column
(lane w1116): mixedmodels/curvature.mojo's schedule over mixedmodels/glmm.mojo's own evaluation, each value on every
core. The device column is mixedmodels/glmm_curvature_device.mojo. Reached only by the operation
MM_NATIVE_OP_GLMM_CURVATURE, which the member calls at the first read of `objective_hessian` or
`objective_gradient`; no fit comes here. SERIAL BY NATURE: the sequence of the 2 K^2 + 1 evaluations (each is the
whole machine's work; their values are told in order)."""
from mixedmodels.common import F64P, MmLayout
from mixedmodels.glmm import GlmmData, glmm_eval
from mixedmodels.curvature import MmCurvature


def glmm_curvature_text() -> String:
    return String("ValueError: MixedGLM: the Laplace objective is not finite beside the fitted values, so its "
                  + "derivatives there are not defined")


def glmm_curvature_host(y: F64P, x: F64P, z: F64P, n: Int, p: Int, q: Int, layout: MmLayout, family: Int,
                        point: List[Float64], step: Float64, dst: Int) raises:
    """K + K K float64 words into the caller's buffer at `dst` (K = p + q (q + 1) / 2): the objective's gradient at
    `point` = (beta, theta), then its Hessian row-major (mixedmodels/curvature.mojo THE POINTS, ACCURACY)."""
    var d = GlmmData(y, x, z, n, p, q, layout)
    var differences = MmCurvature(point, step, True)
    while not differences.done():  # driver-loop: over the schedule's evaluations (serial by nature; each on every core)
        var trial = differences.trial.copy()
        differences.tell(glmm_eval(d, family, trial))
    if not differences.finite:
        raise Error(glmm_curvature_text())
    differences.publish(dst)
