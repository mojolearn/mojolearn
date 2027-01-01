# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CAUSAL FAMILY'S WORDS (lane layer-rest, 2026-12-10): the nuisance models' fit arguments (`LogitSpec`,
`LinearSpec` and the regressor kinds), the propensity trimming rules and the IPW estimand / weighting words, moved
unchanged out of causal/nuisance.mojo, causal/propensity.mojo and causal/ipw.mojo so the meta admission
(ensemble/meta_admit_causal.mojo) and the plan store (causal/causal_plans.mojo) read them without linking the
causal bodies. Pure types and constants; imports only core/member_abi.mojo."""
from core.abi.abi_core import MemberPlan

#: The regressor kinds of `LinearSpec.kind` (the linear member's kind words).
comptime REG_OLS = 0
comptime REG_RIDGE = 1


struct LogitSpec(Copyable, Movable):
    """A LogisticRegression's fit arguments as the door read them (l2 = 1 / C, 0 for penalty=None; tol; max_iter;
    fit_intercept) and its admitted member (`plan`; `parallel`: the member may run on host workers, MEMBER_GIL_FREE on the CPU route only;
    `release`: its calls run with the GIL released, MEMBER_GIL_FREE or MEMBER_GIL_DOOR)."""
    var l2: Float64
    var tol: Float64
    var max_iter: Int
    var intercept: Bool
    var plan: MemberPlan
    var parallel: Bool
    var release: Bool

    def __init__(out self, l2: Float64, tol: Float64, max_iter: Int, intercept: Bool):
        self.l2 = l2
        self.tol = tol
        self.max_iter = max_iter
        self.intercept = intercept
        self.plan = MemberPlan()
        self.parallel = False
        self.release = False


struct LinearSpec(Copyable, Movable):
    """A LinearRegression (kind REG_OLS) or Ridge (kind REG_RIDGE, `alpha`), its fit_intercept and its admitted
    member."""
    var kind: Int
    var alpha: Float64
    var intercept: Bool
    var plan: MemberPlan
    var parallel: Bool
    var release: Bool

    def __init__(out self, kind: Int, alpha: Float64, intercept: Bool):
        self.kind = kind
        self.alpha = alpha
        self.intercept = intercept
        self.plan = MemberPlan()
        self.parallel = False
        self.release = False


#: The propensity trimming rules (was causal/propensity.mojo).
comptime TRIM_NONE = 0
comptime TRIM_BOUNDS = 1
comptime TRIM_CRUMP = 2

#: The IPW estimand and weighting words (was causal/ipw.mojo).
comptime EST_ATE = 0
comptime EST_ATT = 1
comptime W_HORVITZ_THOMPSON = 0
comptime W_HAJEK = 1
comptime W_STABILIZED = 2
